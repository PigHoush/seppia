#include "models/muse_glimmer/internal.h"

#include "core/check.h"
#include "core/cuda_check.h"
#include "core/perf.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/common/tree_spec.h"
#include "kernels/head/head.h"
#include "models/common/hybrid.h"
#include "models/common/spec/draft_io.h"
#include "models/common/spec/policy.h"
#include "models/common/spec/round.h"
#include "nn/embedding.h"
#include "nn/head.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <span>

namespace seppia::models::muse_glimmer {
namespace {

int32_t sample_one_from_logits(const models::BitmaskBuf& bm_buf, cuda::Arena& scratch,
                               float* scratch_logits, int32_t* dev_argmax,
                               int32_t* host_out_pinned, int vocab_size, Stream stream,
                               const nn::Sampler& sampler, kernels::head::SamplerRng& rng,
                               const kernels::head::Workspace& hws, const float* logits_dev,
                               const models::LogitModifier& modifier, TokenConstraint* constraint) {
    const float* modified =
        modifier.apply(logits_dev, scratch_logits, nullptr, 1, vocab_size, stream);
    const float* masked = models::apply_single_bitmask(bm_buf, modified, scratch_logits, vocab_size,
                                                       vocab_size, constraint, stream);
    nn::Ctx c = nn::Ctx::over(scratch.data(), scratch.capacity_bytes(), stream);
    if (sampler.params.temperature <= 0.0f) {
        sampler.argmax(c, {masked, 1, vocab_size}, dev_argmax, vocab_size, hws);
    } else {
        sampler.sample(c, {masked, 1, vocab_size}, rng, dev_argmax, vocab_size, hws);
    }
    CUDA_CHECK(cudaMemcpyAsync(host_out_pinned, dev_argmax, sizeof(int32_t), cudaMemcpyDeviceToHost,
                               stream));
    cuda::sync_download(stream);
    return *host_out_pinned;
}

}  // namespace

SpecStats Model::run_spec_decode(const float* first_logits_dev, int start_pos, int max_new_tokens,
                                 const Sampling& sampling, std::span<const int32_t> stop_ids,
                                 draft::Drafter& drafter,
                                 const std::function<bool(std::span<const int32_t>)>& on_tokens,
                                 CancelToken cancel, std::span<const int32_t> prompt_ids,
                                 const SpecRoundHook* hook) {
    SpecStats stats{};
    if (max_new_tokens <= 0) {
        stats.finish = FinishReason::length;
        return stats;
    }

    Stream s = stream_.get();
    const int vocab = arch_.vocab_size;
    const models::BitmaskBuf bm_buf{host_bitmask_pinned_, dev_bitmask_, bitmask_words_,
                                    bitmask_stride_words_};

    const kernels::head::Workspace hws{head_scratch_, head_scratch_bytes_, head_counters_,
                                       head_counter_bytes_};
    kernels::head::SamplerRng rng{resolve_seed(sampling.seed), 0};
    kernels::head::SamplingParams sp = to_sampling_params(sampling);
    sp.softcap = 0.0f;
    nn::Sampler sampler{sp};
    models::LogitModifier modifier;
    modifier.begin(penalty_buf_, sampling, prompt_ids, s);
    TokenConstraint* constraint = sampling.constraint.get();
    const bool forced_mode = !sampling.forced.empty();

    const int32_t first_tok =
        forced_mode ? sampling.forced[0]
                    : sample_one_from_logits(bm_buf, decode_scratch_, dev_logits_, dev_argmax_,
                                             host_out_token_pinned_, vocab, s, sampler, rng, hws,
                                             first_logits_dev, modifier, constraint);
    validate_sampled_token(first_tok, vocab);
    if (constraint != nullptr) {
        constraint->accept(first_tok);
        constraint->commit();
    }
    modifier.commit(std::span<const int32_t>(&first_tok, 1), s);
    stats.generated_tokens = 1;

    if (on_tokens && !on_tokens(std::span<const int32_t>(&first_tok, 1))) {
        stats.finish = FinishReason::cancelled;
        return stats;
    }
    if (is_stop_token(first_tok, stop_ids)) {
        stats.finish = FinishReason::stop;
        return stats;
    }
    if (stats.generated_tokens >= max_new_tokens ||
        (forced_mode &&
         static_cast<std::size_t>(stats.generated_tokens) >= sampling.forced.size())) {
        stats.finish = FinishReason::length;
        return stats;
    }
    if (start_pos >= kv_.max_ctx) {
        stats.finish = FinishReason::ctx_limit;
        return stats;
    }

    int pos = start_pos;
    int32_t anchor = first_tok;
    std::array<int32_t, k_max_step_rows> batch_toks{};
    std::array<int32_t, k_max_step_rows> draft_host{};
    std::array<int32_t, k_max_step_rows> wide_probe{};
    int32_t host_count_tmp = 0;
    draft::SpecGate* const spec_policy = hook != nullptr ? hook->spec_policy : nullptr;
    draft::DraftCostModel draft_policy(false);
    auto clock_now = [&]() {
        return (hook != nullptr && hook->clock) ? hook->clock() : std::chrono::steady_clock::now();
    };

    const bool use_taps = (num_taps_ > 0 && dev_taps_ != nullptr);
    const TreeHwConfig tree_hw_cfg{
        .base_hw_ready = use_taps && drafter.supports_tree_mode() && sampling.temperature <= 0.0f &&
                         pruned_unembed_.ready && !embed_on_host_ && dev_tree_spec_ != nullptr &&
                         dev_tree_commit_ != nullptr && dev_tree_emitted_ != nullptr,
        .has_modifiers = modifier.is_active(),
        .has_forced = forced_mode,
        .min_tree_nodes = 8,
    };
    struct TreeModeResetGuard {
        draft::Drafter& d;
        bool active = false;
        ~TreeModeResetGuard() noexcept {
            if (active) d.set_tree_config(draft::TreeConfig{.enabled = false});
        }
    } tree_mode_guard{drafter, use_taps};
    auto target_tree_nodes_for = [&](const SoloConstraintGate& gate, int rem_ctx_tokens,
                                     int verify_nodes) noexcept -> int {
        if (!eval_tree_hw_ready(tree_hw_cfg, gate, rem_ctx_tokens)) return 0;
        const int cap = std::min({k_max_decode_m, verify_nodes, gate.rem_spec, rem_ctx_tokens});
        if (cap >= 16) return 16;
        if (cap >= 12) return 12;
        if (cap >= 8) return 8;
        return 0;
    };
    bool tree_configured = false;
    bool tree_enabled = false;
    int configured_tree_nodes = 0;
    auto sync_tree_mode = [&](int target_nodes) noexcept {
        const bool want = target_nodes >= 8;
        const int next_nodes = want ? target_nodes : 0;
        if (tree_configured && want == tree_enabled && next_nodes == configured_tree_nodes) return;
        tree_configured = true;
        tree_enabled = want;
        configured_tree_nodes = next_nodes;
        drafter.set_tree_config(draft::TreeConfig{
            .enabled = want,
            .target_nodes = configured_tree_nodes,
            .evict_nodes = 0,
            .temp = want ? 1.0f : 0.0f,
            .depth_decay = 1.0f,
            .max_width = 4,
        });
    };
    if (use_taps) {
        const int budget0 = drafter.max_verify_nodes();
        const int cap0 = budget0 > 0 ? std::min(k_max_decode_m, budget0) : k_max_decode_m;
        const SoloConstraintGate gate0 = eval_solo_constraint_gate(
            constraint, max_new_tokens - stats.generated_tokens, cap0, 15, k_max_decode_m);
        sync_tree_mode(target_tree_nodes_for(gate0, kv_.max_ctx - pos, cap0));
        drafter.set_sampling(sampler.params.top_k, sampler.params.top_p);
    }

    bool have_pending_prop = false;
    int pending_tree_nodes = 0;
    draft::Proposal pending_prop{};
    bool drafter_in_sync = true;
    if (!use_taps && pos < kv_.max_ctx &&
        (spec_policy == nullptr || spec_policy->should_speculate())) {
        pending_prop = drafter.propose(anchor, pos, sampling.temperature, rng.seed + rng.counter, s);
        have_pending_prop = true;
    }

    while (stats.generated_tokens < max_new_tokens && pos < kv_.max_ctx) {
        if (cancel.is_requested()) {
            stats.drafter_synced = false;
            stats.finish = FinishReason::cancelled;
            break;
        }
        int rem_gen = max_new_tokens - stats.generated_tokens;
        if (forced_mode) {
            rem_gen = std::min(rem_gen, static_cast<int>(sampling.forced.size()) -
                                            stats.generated_tokens);
        }
        const int rem_ctx = kv_.max_ctx - pos;
        const int budget_nodes = drafter.max_verify_nodes();
        const int verify_cap =
            budget_nodes > 0 ? std::min(k_max_decode_m, budget_nodes) : k_max_decode_m;
        const SoloConstraintGate gate =
            eval_solo_constraint_gate(constraint, rem_gen, verify_cap, 15, k_max_decode_m);
        const bool tree_hw_ready = eval_tree_hw_ready(tree_hw_cfg, gate, rem_ctx);

        if (!forced_mode && gate.has_pending_forced) {
            const int take = std::min(
                {static_cast<int>(constraint->pending_forced_tokens().size()), rem_gen, rem_ctx});
            if (take > 0) {
                if (hook != nullptr && hook->before_round && !hook->before_round(pos, take)) {
                    stats.drafter_synced = false;
                    stats.finish = FinishReason::cancelled;
                    break;
                }
                flush_pending_swa_if_needed(s);
                const PendingForcedStep pf =
                    take_pending_forced_tokens(constraint, anchor, rem_gen, rem_ctx, stop_ids);
                const int n_f = static_cast<int>(pf.emitted.size());
                std::vector<int32_t> pages_copy;
                if (batch_pool_initialized_ && !slots_.host_slot_pages.empty()) {
                    pages_copy = slots_.host_slot_pages[0];
                }
                (void)prefill(PrefillRequest{.tokens = pf.feed,
                                             .start_pos = pos,
                                             .record_taps = drafter.has_taps(),
                                             .cancel = cancel,
                                             .slot_id = 0,
                                             .page_ids = pages_copy,
                                             .total_seq_tokens = pos + n_f,
                                             .wants_logits = false},
                              &drafter);
                have_pending_prop = false;
                pending_tree_nodes = 0;
                drafter_in_sync = true;
                modifier.commit(pf.emitted, s);
                pos += n_f;
                cur_pos_ = pos;
                if (!slots_.host_slot_pos.empty()) slots_.host_slot_pos[0] = pos;
                anchor = pf.emitted.back();
                stats.generated_tokens += n_f;
                ++stats.rounds;
                if (on_tokens && !on_tokens(pf.emitted)) {
                    stats.drafter_synced = false;
                    stats.finish = FinishReason::cancelled;
                    break;
                }
                if (pf.hit_stop) {
                    stats.finish = FinishReason::stop;
                    break;
                }
                if (stats.generated_tokens >= max_new_tokens) {
                    stats.finish = FinishReason::length;
                    break;
                }
                if (pos >= kv_.max_ctx) {
                    stats.finish = FinishReason::ctx_limit;
                    break;
                }
                if (hook != nullptr && hook->after_round && !hook->after_round(pos, pf.emitted)) {
                    stats.drafter_synced = false;
                    stats.finish = FinishReason::cancelled;
                    break;
                }
                continue;
            }
        }

        int max_verify = forced_mode ? 1 : std::min({verify_cap, gate.rem_spec, rem_ctx});
        if (max_verify <= 0) break;

        const bool is_nvfp4 =
            !blocks_.empty() && blocks_[0].mlp.fc2.w.format == weights::DenseFormat::nvfp4;
        const int max_wide_rows =
            kv::is_sealed(kv_.format)
                ? k_max_decode_m
                : ((!is_nvfp4 || cfg_.facts.has_block_scaled_mma || cfg_.facts.has_fp8)
                       ? k_max_step_rows
                       : 64);
        const int page_reserve_rows =
            std::min({std::max(max_verify, max_wide_rows), rem_gen, rem_ctx});

        if (hook != nullptr && hook->before_round && !hook->before_round(pos, page_reserve_rows)) {
            stats.drafter_synced = false;
            stats.finish = FinishReason::cancelled;
            break;
        }

        if (pos >= 8192 && max_verify > 2) {
            max_verify = draft_policy.choose_solo_verify_width(pos, max_verify);
        }

        const bool policy_allows_spec =
            !forced_mode && ((spec_policy == nullptr) || spec_policy->should_speculate());
        int max_draft = policy_allows_spec ? std::min(max_verify - 1, drafter.max_tokens()) : 0;
        if (max_draft > 0 && spec_policy != nullptr) {
            max_draft = spec_policy->choose_draft_depth(max_draft, false);
        }

        const uint64_t captures_before = step_graph_captures_;
        const auto round_t0 = clock_now();

        int k_draft = 0;
        bool used_wide_suffix = false;
        bool used_device_handoff = false;
        bool is_tree = false;
        draft::Proposal prop{};

        const bool fast_greedy_eligible =
            (sampling.temperature <= 0.0f) && !modifier.is_active() && !gate.constrain_round &&
            !forced_mode && pruned_unembed_.ready;
        const int max_linear_draft =
            fast_greedy_eligible ? (max_verify - 1)
                                 : std::min(max_verify - 1, kernels::head::k_fast_max_rows - 1);

        if (max_draft > 0 && fast_greedy_eligible && gate.allow_wide &&
            !kv::is_sealed(kv_.format)) {
            constexpr int k_min_wide_draft_tokens = 15;
            const WideVerifyConfig wide_policy{
                .max_decode_m = k_max_decode_m,
                .min_wide_draft_tokens = k_min_wide_draft_tokens,
                .max_wide_draft_tokens = max_wide_rows - 1,
                .allow_sampled = false,
            };
            const int wide_k = wide_policy.plan(drafter, wide_probe, max_wide_rows, rem_ctx,
                                                gate.rem_spec, sampling.temperature, constraint);
            if (wide_k >= k_min_wide_draft_tokens) {
                k_draft = wide_k;
                std::copy_n(wide_probe.data(), k_draft, draft_host.data());
                used_wide_suffix = true;
                perf::state().record_wide_suffix(true);
            }
        }

        if (!used_wide_suffix && max_draft > 0) {
            int prop_tree_nodes = 0;
            if (have_pending_prop) {
                prop = pending_prop;
                prop_tree_nodes = pending_tree_nodes;
                have_pending_prop = false;
                pending_tree_nodes = 0;
            } else {
                if (use_taps) {
                    sync_tree_mode(target_tree_nodes_for(gate, rem_ctx, max_verify));
                }
                prop = drafter.propose(anchor, pos, sampling.temperature, rng.seed + rng.counter, s);
                prop_tree_nodes = configured_tree_nodes;
            }
            if (tree_hw_ready && prop.tree_spec_dev != nullptr && prop_tree_nodes >= 8 &&
                max_verify >= prop_tree_nodes) {
                is_tree = true;
                k_draft = prop_tree_nodes - 1;
            } else if (max_linear_draft > 0) {
                const bool may_act_dev =
                    constraint != nullptr &&
                    constraint->may_activate_within(std::max(1, prop.host_count));
                const bool can_device_handoff =
                    fast_greedy_eligible && !may_act_dev && !embed_on_host_ &&
                    prop.tokens_dev != nullptr && prop.host_count > 0 &&
                    prop.host_count <= max_linear_draft;
                if (can_device_handoff) {
                    k_draft = prop.host_count;
                    used_device_handoff = true;
                } else {
                    k_draft = models::download_draft_tokens(prop, max_linear_draft, &host_count_tmp,
                                                            draft_host.data(), s);
                    const bool may_act_linear =
                        constraint != nullptr && constraint->may_activate_within(k_draft);
                    if (constraint != nullptr && (gate.constrain_round || may_act_linear) &&
                        k_draft > 0) {
                        k_draft = clip_constrained_draft(
                            constraint,
                            std::span<const int32_t>(draft_host.data(),
                                                     static_cast<std::size_t>(k_draft)));
                    }
                }
            }
        } else {
            have_pending_prop = false;
            pending_tree_nodes = 0;
        }

        const int m = 1 + k_draft;
        SEPPIA_CHECK(!kv::is_sealed(kv_.format) || m <= k_max_decode_m,
                     "muse_glimmer::run_spec_decode: sealed KV solo verify width exceeds "
                     "k_max_decode_m");
        batch_toks[0] = anchor;
        if (!used_device_handoff && !is_tree) {
            for (int i = 0; i < k_draft; ++i) {
                batch_toks[static_cast<std::size_t>(1 + i)] =
                    draft_host[static_cast<std::size_t>(i)];
            }
        }

        flush_pending_swa_if_needed(s);
        ensure_mapped_ctx(pos + m);
        if (is_tree) {
            CUDA_CHECK(cudaMemcpyAsync(dev_tree_spec_, prop.tree_spec_dev,
                                       sizeof(kernels::TreeSpec), cudaMemcpyDeviceToDevice, s));
            set_inputs(std::span<const int32_t>(&anchor, 1), pos);
            step_io_.in_host()->active_rows = m;
            stage_step_in(s);
            CUDA_CHECK(cudaMemcpyAsync(step_in_dev_->tokens, dev_tree_spec_->tokens,
                                       static_cast<std::size_t>(m) * sizeof(int32_t),
                                       cudaMemcpyDeviceToDevice, s));
        } else if (used_device_handoff) {
            set_inputs(std::span<const int32_t>(&anchor, 1), pos);
            step_io_.in_host()->active_rows = m;
            stage_step_in(s);
            CUDA_CHECK(cudaMemcpyAsync(step_in_dev_->tokens + 1, prop.tokens_dev,
                                       static_cast<std::size_t>(k_draft) * sizeof(int32_t),
                                       cudaMemcpyDeviceToDevice, s));
        } else {
            set_inputs(std::span<const int32_t>(batch_toks.data(), static_cast<std::size_t>(m)),
                       pos);
            if (embed_on_host_) {
                nn::Ctx ec =
                    nn::Ctx::over(decode_scratch_.data(), decode_scratch_.capacity_bytes(), s);
                nn::Embedding{embed_, nullptr, &paths(), arch_.rms_norm_eps}.forward_host(
                    ec, std::span<const int32_t>(batch_toks.data(), static_cast<std::size_t>(m)),
                    nn::Tensor<__nv_bfloat16>{dev_embed_stage_, m, model_.hidden});
            }
            stage_step_in(s);
        }

        const int32_t* const bt = slot0_block_table();
        const bool defer_swa = (m > 1);
        const bool fast_greedy_verify = fast_greedy_eligible;
        const HeadPath head_path =
            fast_greedy_verify ? HeadPath::pruned_argmax : HeadPath::dense_logits;
        const uint8_t flags =
            (bt != nullptr ? static_cast<uint8_t>(k_step_paged_kv) : uint8_t{0}) |
            (edit_plan_.is_active() ? static_cast<uint8_t>(k_step_has_edit) : uint8_t{0}) |
            (defer_swa ? static_cast<uint8_t>(k_step_defer_swa | k_step_swa_staged) : uint8_t{0}) |
            (use_taps ? static_cast<uint8_t>(k_step_record_taps) : uint8_t{0}) |
            (is_tree ? static_cast<uint8_t>(k_step_tree_verify) : uint8_t{0});
        const model::StepKey key = make_step_key(
            m, 1, head_path,
            m > 1 ? model::StepKind::wide_verify : model::StepKind::linear_decode, flags);
        const LmHeadEmitArgs head_args{
            .path = head_path,
            .top_k = 1,
            .pruned = pruned_unembed_.ready ? &pruned_unembed_ : nullptr,
            .logits_dev = dev_logits_,
            .solo_ids_out = dev_argmax_,
        };

        (void)run_or_replay_step(key, true, [&](nn::Ctx& c) {
            forward_step(c, flags, m, pos, step_in_dev_->pos, step_in_dev_->tokens,
                         embed_on_host_ ? dev_embed_stage_ : nullptr, nullptr, 1, false, defer_swa,
                         bt, bt != nullptr ? slots_.max_pages_per_slot : 0, false, false, head_args,
                         dev_y_final_, 0, use_taps ? dev_taps_ : nullptr,
                         is_tree ? dev_tree_spec_ : nullptr);
        });

        int accepted_drafts = 0;
        int32_t bonus_tok = 0;
        kernels::TreeCommit round_swa_commit{};
        if (is_tree) {
            kernels::head::verify_accept_tree_greedy(dev_argmax_, dev_tree_spec_, dev_accept_,
                                                     dev_tree_commit_, dev_tree_emitted_, s);
            if (kv_.num_layers > 0) {
                kernels::attn::GqaCompactKv ck{
                    .format = kv_.format,
                    .pos0 = static_cast<int64_t>(pos),
                    .pos_dev = nullptr,
                    .layers = kv_.num_layers,
                    .block_table = bt,
                    .max_pages = bt != nullptr ? slots_.max_pages_per_slot : 0,
                    .shape = kernels::attn::GqaShape{arch_.q_heads, arch_.kv_heads, arch_.head_dim},
                };
                std::copy_n(kv_.k_ptrs.data(), kv_.num_layers, ck.k_cache);
                std::copy_n(kv_.v_ptrs.data(), kv_.num_layers, ck.v_cache);
                std::copy_n(kv_.aux_ptrs.data(), kv_.num_layers, ck.aux_cache);
                std::copy_n(kv_.k_sink_ptrs.data(), kv_.num_layers, ck.k_sink);
                std::copy_n(kv_.v_sink_ptrs.data(), kv_.num_layers, ck.v_sink);
                std::copy_n(kv_.k_win_ptrs.data(), kv_.num_layers, ck.k_win);
                std::copy_n(kv_.v_win_ptrs.data(), kv_.num_layers, ck.v_win);
                kernels::attn::gqa_compact_kv(ck, dev_tree_commit_, s);
            }
            if (use_taps) {
                hybrid_ops::compact_rows_u16(reinterpret_cast<uint16_t*>(dev_taps_),
                                             num_taps_ * model_.hidden, dev_tree_commit_, s);
            }
            CUDA_CHECK(cudaMemcpyAsync(host_accept_pinned_, dev_accept_,
                                       sizeof(kernels::head::AcceptResult), cudaMemcpyDeviceToHost,
                                       s));
            CUDA_CHECK(cudaMemcpyAsync(host_tree_commit_pinned_, dev_tree_commit_,
                                       sizeof(kernels::TreeCommit), cudaMemcpyDeviceToHost, s));
            CUDA_CHECK(cudaMemcpyAsync(host_tree_emitted_pinned_, dev_tree_emitted_,
                                       static_cast<std::size_t>(m) * sizeof(int32_t),
                                       cudaMemcpyDeviceToHost, s));
            cuda::sync_download(s);
            accepted_drafts = std::clamp(host_accept_pinned_->accepted, 0, m - 1);
            bonus_tok = host_accept_pinned_->next;
            round_swa_commit = *host_tree_commit_pinned_;
            for (int i = 0; i < accepted_drafts; ++i) {
                const int32_t dt = host_tree_emitted_pinned_[i];
                draft_host[static_cast<std::size_t>(i)] = dt;
                batch_toks[static_cast<std::size_t>(1 + i)] = dt;
            }
        } else if (fast_greedy_verify) {
            if (k_draft == 0) {
                CUDA_CHECK(cudaMemcpyAsync(host_out_token_pinned_, dev_argmax_, sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, s));
                cuda::sync_download(s);
                bonus_tok = *host_out_token_pinned_;
            } else if (m > kernels::head::k_fast_max_rows) {
                CUDA_CHECK(cudaMemcpyAsync(host_out_token_pinned_, dev_argmax_,
                                           static_cast<std::size_t>(m) * sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, s));
                if (used_device_handoff) {
                    CUDA_CHECK(cudaMemcpyAsync(host_batch_tokens_pinned_, prop.tokens_dev,
                                               static_cast<std::size_t>(k_draft) * sizeof(int32_t),
                                               cudaMemcpyDeviceToHost, s));
                }
                cuda::sync_download(s);
                if (used_device_handoff) {
                    for (int i = 0; i < k_draft; ++i) {
                        const int32_t dt = host_batch_tokens_pinned_[i];
                        draft_host[static_cast<std::size_t>(i)] = dt;
                        batch_toks[static_cast<std::size_t>(1 + i)] = dt;
                    }
                }
                accepted_drafts = 0;
                while (accepted_drafts < k_draft &&
                       host_out_token_pinned_[accepted_drafts] ==
                           draft_host[static_cast<std::size_t>(accepted_drafts)]) {
                    ++accepted_drafts;
                }
                bonus_tok = host_out_token_pinned_[accepted_drafts];
            } else if (used_device_handoff) {
                draft::Proposal ver_prop{};
                ver_prop.tokens_dev = prop.tokens_dev;
                ver_prop.max_tokens = k_draft;
                ver_prop.host_count = k_draft;
                kernels::head::verify_accept_greedy(dev_argmax_, m, ver_prop, dev_accept_, s);
                CUDA_CHECK(cudaMemcpyAsync(host_accept_pinned_, dev_accept_,
                                           sizeof(kernels::head::AcceptResult),
                                           cudaMemcpyDeviceToHost, s));
                CUDA_CHECK(cudaMemcpyAsync(host_batch_tokens_pinned_, prop.tokens_dev,
                                           static_cast<std::size_t>(k_draft) * sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, s));
                cuda::sync_download(s);
                accepted_drafts = std::clamp(host_accept_pinned_->accepted, 0, k_draft);
                bonus_tok = host_accept_pinned_->next;
                for (int i = 0; i < k_draft; ++i) {
                    const int32_t dt = host_batch_tokens_pinned_[i];
                    draft_host[static_cast<std::size_t>(i)] = dt;
                    batch_toks[static_cast<std::size_t>(1 + i)] = dt;
                }
            } else {
                std::copy_n(draft_host.data(), k_draft, host_batch_tokens_pinned_);
                CUDA_CHECK(cudaMemcpyAsync(dev_prop_tokens_, host_batch_tokens_pinned_,
                                           static_cast<std::size_t>(k_draft) * sizeof(int32_t),
                                           cudaMemcpyHostToDevice, s));
                draft::Proposal ver_prop{};
                ver_prop.tokens_dev = dev_prop_tokens_;
                ver_prop.max_tokens = k_draft;
                ver_prop.host_count = k_draft;
                kernels::head::verify_accept_greedy(dev_argmax_, m, ver_prop, dev_accept_, s);
                CUDA_CHECK(cudaMemcpyAsync(host_accept_pinned_, dev_accept_,
                                           sizeof(kernels::head::AcceptResult),
                                           cudaMemcpyDeviceToHost, s));
                cuda::sync_download(s);
                accepted_drafts = std::clamp(host_accept_pinned_->accepted, 0, k_draft);
                bonus_tok = host_accept_pinned_->next;
            }
        } else if (k_draft == 0) {
            if (forced_mode) {
                bonus_tok = sampling.forced[static_cast<std::size_t>(stats.generated_tokens)];
            } else {
                bonus_tok = sample_one_from_logits(bm_buf, decode_scratch_, dev_logits_,
                                                   dev_argmax_, host_out_token_pinned_, vocab, s,
                                                   sampler, rng, hws, dev_logits_, modifier,
                                                   constraint);
            }
        } else {
            std::copy_n(draft_host.data(), k_draft, host_batch_tokens_pinned_);
            CUDA_CHECK(cudaMemcpyAsync(dev_prop_tokens_, host_batch_tokens_pinned_,
                                       static_cast<std::size_t>(k_draft) * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, s));
            const float* mod_logits =
                modifier.apply(dev_logits_, dev_logits_, dev_prop_tokens_, m, vocab, s);
            if (constraint != nullptr && constraint->is_active()) {
                models::apply_batch_bitmask(
                    bm_buf, const_cast<float*>(mod_logits), vocab, vocab,
                    std::span<const int32_t>(draft_host.data(), static_cast<std::size_t>(k_draft)),
                    constraint, s);
            }
            draft::Proposal ver_prop{};
            ver_prop.tokens_dev = dev_prop_tokens_;
            ver_prop.max_tokens = k_draft;
            ver_prop.host_count = k_draft;
            const kernels::head::VerifyScratch vsc{verify_probs_, verify_resid_, nullptr, nullptr};
            nn::Ctx c = nn::Ctx::over(decode_scratch_.data(), decode_scratch_.capacity_bytes(), s);
            sampler.verify(c, {mod_logits, m, vocab}, ver_prop, rng, dev_accept_, vocab, vsc, hws);
            CUDA_CHECK(cudaMemcpyAsync(host_accept_pinned_, dev_accept_,
                                       sizeof(kernels::head::AcceptResult), cudaMemcpyDeviceToHost,
                                       s));
            cuda::sync_download(s);
            accepted_drafts = std::clamp(host_accept_pinned_->accepted, 0, k_draft);
            bonus_tok = host_accept_pinned_->next;
        }

        validate_sampled_token(bonus_tok, vocab);
        const int raw_committed = accepted_drafts + 1;

        std::array<int32_t, k_max_step_rows> emitted{};
        for (int i = 0; i < accepted_drafts; ++i) {
            emitted[static_cast<std::size_t>(i)] = draft_host[static_cast<std::size_t>(i)];
        }
        emitted[static_cast<std::size_t>(accepted_drafts)] = bonus_tok;

        const SpecRoundCommit rc = commit_spec_round_tokens(
            std::span<const int32_t>(emitted.data(), static_cast<std::size_t>(raw_committed)),
            rem_gen, stop_ids, constraint, gate.constrain_round);
        const int kept = rc.emit_tokens;
        const bool hit_stop = rc.hit_stop;
        const int committed = rc.round_tokens;
        const int round_acc = std::max(0, committed - 1);
        const bool forced_done =
            forced_mode &&
            static_cast<std::size_t>(stats.generated_tokens + kept) >= sampling.forced.size();
        const bool will_terminate = hit_stop || forced_done ||
                                    (stats.generated_tokens + kept >= max_new_tokens) ||
                                    (pos + kept >= kv_.max_ctx);
        const int keep_acc = will_terminate ? std::max(0, kept - 1) : round_acc;

        if (defer_swa) {
            pending_swa_.solo_active = true;
            pending_swa_.solo_pos0 = static_cast<int64_t>(pos);
            pending_swa_.solo_count = keep_acc + 1;
            if (is_tree) {
                round_swa_commit.count = keep_acc + 1;
                pending_swa_.solo_commit = round_swa_commit;
            } else {
                pending_swa_.solo_commit = {};
            }
            flush_pending_swa_if_needed(s);
        }

        if ((defer_swa || is_tree) && kv::is_sealed(kv_.format) && kv_.num_layers > 0) {
            kernels::attn::GqaSealStep st_seal{
                .format = kv_.format,
                .pos = step_in_dev_->pos,
                .m = keep_acc + 1,
                .layers = kv_.num_layers,
                .block_table = bt,
                .max_pages = bt != nullptr ? slots_.max_pages_per_slot : 0,
                .shape = kernels::attn::GqaShape{arch_.q_heads, arch_.kv_heads, arch_.head_dim},
            };
            std::copy_n(kv_.k_ptrs.data(), kv_.num_layers, st_seal.k_cache);
            std::copy_n(kv_.v_ptrs.data(), kv_.num_layers, st_seal.v_cache);
            std::copy_n(kv_.aux_ptrs.data(), kv_.num_layers, st_seal.aux_cache);
            std::copy_n(kv_.k_win_ptrs.data(), kv_.num_layers, st_seal.k_win);
            std::copy_n(kv_.v_win_ptrs.data(), kv_.num_layers, st_seal.v_win);
            kernels::attn::gqa_seal_step(st_seal, s);
        }

        const std::span<const int32_t> kept_span(emitted.data(), static_cast<std::size_t>(kept));
        modifier.commit(kept_span, s);

        const auto round_t1 = clock_now();
        const bool was_graph_capture = (step_graph_captures_ != captures_before);
        const double raw_round_ms =
            std::chrono::duration<double, std::milli>(round_t1 - round_t0).count();
        constexpr double k_min_gate_timing_ms = 0.05;
        const double round_ms =
            (!was_graph_capture && raw_round_ms >= k_min_gate_timing_ms) ? raw_round_ms : 0.0;
        if (round_ms > 0.0) {
            draft_policy.observe_cost(m, round_ms);
        }

        if (spec_policy != nullptr) {
            if (k_draft > 0) {
                spec_policy->observe_spec_round(k_draft, accepted_drafts, round_ms);
            } else if (!(was_graph_capture && spec_policy->is_probing_plain())) {
                spec_policy->observe_plain_round(committed, round_ms);
            }
        }
        if (used_wide_suffix) {
            drafter.on_wide_round(k_draft, accepted_drafts);
        }

        const int round_pos = pos;
        const uint16_t* const round_taps_dev =
            use_taps ? reinterpret_cast<const uint16_t*>(dev_taps_) : nullptr;
        const bool next_wants_spec = (spec_policy == nullptr) || spec_policy->should_speculate();
        if (use_taps) {
            if (will_terminate || !next_wants_spec) {
                drafter.finish_round(
                    std::span<const int32_t>(emitted.data(), static_cast<std::size_t>(keep_acc)),
                    nullptr, round_taps_dev, round_pos + 1, s);
                have_pending_prop = false;
                pending_tree_nodes = 0;
            } else {
                const int next_pos = round_pos + committed;
                const int next_rem_gen = max_new_tokens - (stats.generated_tokens + kept);
                const int next_rem_ctx = kv_.max_ctx - next_pos;
                const SoloConstraintGate next_gate = eval_solo_constraint_gate(
                    constraint, next_rem_gen, verify_cap, 15, k_max_decode_m);
                int next_verify = std::min({verify_cap, next_gate.rem_spec, next_rem_ctx});
                if (next_pos >= 8192 && next_verify > 2) {
                    next_verify = draft_policy.choose_solo_verify_width(next_pos, next_verify);
                }
                sync_tree_mode(target_tree_nodes_for(next_gate, next_rem_ctx, next_verify));
                pending_prop = drafter.advance(
                    std::span<const int32_t>(emitted.data(), static_cast<std::size_t>(committed)),
                    nullptr, round_taps_dev, round_pos + 1, sampling.temperature,
                    rng.seed + rng.counter, s);
                have_pending_prop = true;
                pending_tree_nodes = configured_tree_nodes;
            }
            drafter_in_sync = true;
        } else if (next_wants_spec) {
            if (will_terminate) {
                drafter.finish_round(
                    std::span<const int32_t>(emitted.data(), static_cast<std::size_t>(kept)),
                    nullptr, reinterpret_cast<const uint16_t*>(dev_y_final_), round_pos + 1, s);
                have_pending_prop = false;
            } else {
                pending_prop = drafter.advance(
                    std::span<const int32_t>(emitted.data(), static_cast<std::size_t>(committed)),
                    nullptr, reinterpret_cast<const uint16_t*>(dev_y_final_), round_pos + 1,
                    sampling.temperature, rng.seed + rng.counter, s);
                have_pending_prop = true;
            }
            drafter_in_sync = true;
        } else {
            have_pending_prop = false;
            drafter_in_sync = false;
        }
        stats.drafter_synced = drafter_in_sync && (kept == committed);

        pos = round_pos + (will_terminate ? (keep_acc + 1) : committed);
        cur_pos_ = pos;
        if (!slots_.host_slot_pos.empty()) slots_.host_slot_pos[0] = pos;
        anchor = emitted[static_cast<std::size_t>(kept - 1)];

        if (k_draft > 0) {
            ++stats.rounds;
            stats.draft_tokens += k_draft;
            stats.accepted_tokens += round_acc;
        }
        stats.generated_tokens += kept;

        if (on_tokens && !on_tokens(kept_span)) {
            stats.drafter_synced = false;
            stats.finish = FinishReason::cancelled;
            break;
        }
        if (hit_stop) {
            stats.finish = FinishReason::stop;
            break;
        }
        if (forced_done || stats.generated_tokens >= max_new_tokens) {
            stats.finish = FinishReason::length;
            break;
        }
        if (pos >= kv_.max_ctx) {
            stats.finish = FinishReason::ctx_limit;
            break;
        }
        if (hook != nullptr && hook->after_round && !hook->after_round(pos, kept_span)) {
            stats.drafter_synced = false;
            stats.finish = FinishReason::cancelled;
            break;
        }
    }

    return stats;
}

}  // namespace seppia::models::muse_glimmer
