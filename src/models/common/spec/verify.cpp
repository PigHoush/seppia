#include "models/common/spec/verify.h"

#include "core/check.h"
#include "core/perf.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace seppia::models::spec {
namespace {

int query_max_ctx(const Target& target) noexcept {
    return target.live_max_ctx_tokens != nullptr ? target.live_max_ctx_tokens(target.self)
                                                 : target.max_ctx_tokens;
}

HeadPath pick_tree_head_path(VerifyCaps caps, float temperature) noexcept {
    if (temperature <= 0.0f && has_cap(caps, VerifyCaps::tree_greedy)) {
        return HeadPath::pruned_argmax;
    }
    if (temperature > 0.0f && has_cap(caps, VerifyCaps::tree_topk)) {
        return HeadPath::pruned_topk;
    }
    return HeadPath::dense_logits;
}

}  // namespace

BatchStepPlan plan_batch_step(const BatchRequest& req, int max_slots, int max_logits_rows,
                              bool supports_batch_trees, bool supports_device_drafts,
                              std::span<const uint8_t> row_buckets) noexcept {
    const int req_rows =
        req.verify_bucket_rows > 0
            ? req.verify_bucket_rows
            : std::max({req.total_rows, req.active_slots, req.bucket_slots, 1});
    const int clamped = std::max(1, req_rows);
    int exec_rows = 0;
    if (!row_buckets.empty()) {
        exec_rows = static_cast<int>(row_buckets.back());
        for (uint8_t br : row_buckets) {
            if (static_cast<int>(br) >= clamped) {
                exec_rows = static_cast<int>(br);
                break;
            }
        }
    } else {
        exec_rows = models::pick_verify_bucket_rows(clamped);
    }
    if (max_logits_rows > 0) exec_rows = std::min(exec_rows, max_logits_rows);
    const int req_slots = std::max({1, req.active_slots, req.bucket_slots});
    const int capture_slots =
        std::min(exec_rows, models::pick_slot_bucket(req_slots, std::max(1, max_slots)));
    const bool use_batch_tree = req.has_batch_trees() && supports_batch_trees &&
                                capture_slots <= kernels::k_max_batch_tree_slots;
    const bool use_device_trees =
        use_batch_tree && req.dev_drafts.use_trees && req.dev_drafts.slot_trees_dev != nullptr;
    const bool use_device_drafts = !use_batch_tree && supports_device_drafts &&
                                   req.dev_drafts.tokens_dev != nullptr &&
                                   req.dev_drafts.stride_tokens > 0;

    BatchStepPlan plan{};
    plan.exec_rows = exec_rows;
    plan.capture_slots = capture_slots;
    plan.use_batch_tree = use_batch_tree;
    plan.use_device_trees = use_device_trees;
    plan.use_device_drafts = use_device_drafts;
    plan.effective_req = req;
    plan.effective_req.bucket_slots = capture_slots;
    plan.effective_req.verify_bucket_rows = req.is_spec_verify() ? exec_rows : 0;
    return plan;
}

bool fill_batch_step_host_inputs(const BatchStepPlan& plan, int32_t* host_tokens,
                                 kernels::TreeSpec* host_trees, int max_tree_nodes) noexcept {
    const BatchRequest& req = plan.effective_req;
    if (host_tokens != nullptr && plan.exec_rows > 0) {
        std::fill_n(host_tokens, plan.exec_rows, 0);
        for (int b = 0; b < req.active_slots; ++b) {
            const SlotInput& sl = req.slots[static_cast<std::size_t>(b)];
            const int off = sl.offset_rows;
            if (sl.slot_id < 0 || off < 0 || off >= plan.exec_rows) continue;
            host_tokens[off] = sl.token_id;
            const int draft_base = off - b;
            if (plan.use_batch_tree && static_cast<std::size_t>(b) < req.slot_trees.size()) {
                const kernels::TreeSpec& ts = req.slot_trees[static_cast<std::size_t>(b)];
                const int n_nodes = std::min(ts.num_nodes, 1 + std::max(0, sl.draft_tokens));
                for (int j = 1; j < n_nodes && off + j < plan.exec_rows; ++j) {
                    host_tokens[off + j] = ts.tokens[j];
                }
            } else if (!plan.use_device_drafts && !req.draft_token_ids.empty() &&
                       sl.draft_tokens > 0) {
                for (int d = 0; d < sl.draft_tokens; ++d) {
                    const int row = off + 1 + d;
                    const int src = draft_base + d;
                    if (row >= 0 && row < plan.exec_rows && src >= 0 &&
                        static_cast<std::size_t>(src) < req.draft_token_ids.size()) {
                        host_tokens[row] = req.draft_token_ids[static_cast<std::size_t>(src)];
                    }
                }
            }
        }
    }

    if (!plan.use_batch_tree || host_trees == nullptr) return false;
    bool any_missing_dev = false;
    if (plan.use_device_trees) {
        for (int b = 0; b < plan.capture_slots; ++b) {
            if (req.dev_drafts.slot_src_idx[static_cast<std::size_t>(b)] < 0) {
                any_missing_dev = true;
                break;
            }
        }
    }
    if (plan.use_device_trees && req.slot_trees.empty() && !any_missing_dev) return false;

    const int tree_cap = std::clamp(max_tree_nodes, 1, kernels::k_max_tree_nodes);
    for (int b = 0; b < plan.capture_slots; ++b) {
        if (b < req.active_slots && static_cast<std::size_t>(b) < req.slot_trees.size()) {
            kernels::TreeSpec ts = req.slot_trees[static_cast<std::size_t>(b)];
            ts.tokens[0] = req.slots[static_cast<std::size_t>(b)].token_id;
            host_trees[b] = ts;
        } else if (b < req.active_slots) {
            const SlotInput& sl = req.slots[static_cast<std::size_t>(b)];
            const int nodes = std::clamp(1 + std::max(0, sl.draft_tokens), 1, tree_cap);
            kernels::TreeSpec linear = kernels::make_linear_tree_spec(nodes);
            linear.tokens[0] = sl.token_id;
            const int draft_base = sl.offset_rows - b;
            for (int j = 1; j < nodes; ++j) {
                const int src = draft_base + j - 1;
                linear.tokens[j] =
                    (src >= 0 && static_cast<std::size_t>(src) < req.draft_token_ids.size())
                        ? req.draft_token_ids[static_cast<std::size_t>(src)]
                        : 0;
            }
            host_trees[b] = linear;
        } else {
            host_trees[b] = kernels::make_linear_tree_spec(1);
        }
    }
    return true;
}

SpecStats Verify::run(const Target& target, const float* first_logits_dev, int start_pos,
                      int max_new_tokens, const Sampling& sampling,
                      std::span<const int32_t> stop_ids, draft::Drafter& drafter,
                      const std::function<bool(std::span<const int32_t>)>& on_tokens,
                      CancelToken cancel, std::span<const int32_t> prompt_ids,
                      const SpecRoundHook* hook) {
    SEPPIA_CHECK(target.vocab_size > 0 && target.max_decode_m >= 1 &&
                     target.verify_caps != nullptr && target.sample_single != nullptr &&
                     target.verify_step != nullptr && target.commit_or_rollback != nullptr,
                 "spec::Verify::run: missing required target hooks");

    struct ExitScope {
        const Target& tgt;
        ~ExitScope() noexcept {
            if (tgt.on_spec_exit != nullptr) tgt.on_spec_exit(tgt.self);
        }
    } exit_scope{target};

    if (target.on_spec_enter != nullptr) {
        target.on_spec_enter(target.self, start_pos, drafter);
    }

    draft::DraftCostModel* const cost_model =
        target.solo_draft_cost != nullptr ? target.solo_draft_cost(target.self) : nullptr;
    if (cost_model != nullptr &&
        (!cost_model->is_configured() ||
         cost_model->has_offloaded_experts() != target.has_offloaded_experts)) {
        cost_model->configure(target.has_offloaded_experts);
    }
    if (target.update_slot0_pos != nullptr) {
        target.update_slot0_pos(target.self, start_pos);
    }

    SpecStats stats{};
    if (max_new_tokens <= 0) {
        stats.finish = FinishReason::length;
        return stats;
    }

    const bool forced_mode = !sampling.forced.empty();
    kernels::head::SamplingParams sp = to_sampling_params(sampling);
    kernels::head::SamplerRng rng{resolve_seed(sampling.seed), 0ULL};
    if (target.begin_modifiers != nullptr) {
        target.begin_modifiers(target, sampling, prompt_ids);
    }
    const bool has_modifiers =
        target.has_active_modifiers != nullptr ? target.has_active_modifiers(target) : false;

    TokenConstraint* const constraint = sampling.constraint.get();
    int32_t anchor = 0;
    if (forced_mode) {
        anchor = sampling.forced[0];
    } else {
        anchor = target.sample_single(target, first_logits_dev, sp, rng, constraint, has_modifiers);
    }
    validate_sampled_token(anchor, target.vocab_size);
    if (constraint != nullptr) {
        constraint->accept(anchor);
        constraint->commit();
    }
    if (target.commit_modifiers != nullptr &&
        (forced_mode || !target.sample_single_commits_modifiers)) {
        target.commit_modifiers(target, std::span<const int32_t>(&anchor, 1));
    }
    stats.generated_tokens = 1;

    const bool go_initial = !on_tokens || on_tokens(std::span<const int32_t>(&anchor, 1));
    if (target.sync_draft_prompt != nullptr) target.sync_draft_prompt(target.self);

    const bool hit_stop0 = is_stop_token(anchor, stop_ids);
    const bool hit_forced_done0 = forced_mode && sampling.forced.size() <= 1u;
    const bool hit_len0 = stats.generated_tokens >= max_new_tokens || hit_forced_done0;
    const bool hit_ctx0 = start_pos >= query_max_ctx(target);
    const bool hit_cancel0 = !go_initial || cancel.is_requested();
    if (hit_stop0 || hit_len0 || hit_ctx0 || hit_cancel0) {
        stats.finish = finish_reason_of(hit_cancel0, hit_stop0, hit_len0, hit_ctx0);
        return stats;
    }

    int pos = start_pos;
    uint64_t draft_seed = rng.seed;
    auto next_draft_seed = [&]() noexcept { return draft_seed++; };
    auto clock_now = [&]() {
        return (hook != nullptr && hook->clock) ? hook->clock() : std::chrono::steady_clock::now();
    };
    draft::SpecGate* const spec_gate = hook != nullptr ? hook->spec_policy : nullptr;

    const VerifyCaps caps = target.verify_caps(target.self, sampling, has_modifiers, drafter);
    const bool greedy_det = (sp.temperature <= 0.0f);
    const bool supports_tree =
        drafter.supports_tree_mode() &&
        (has_cap(caps, VerifyCaps::tree_greedy) || has_cap(caps, VerifyCaps::tree_topk) ||
         has_cap(caps, VerifyCaps::tree_dense));
    const int full_tree_nodes =
        target.max_tree_nodes > 0 ? target.max_tree_nodes : target.max_decode_m;
    const int evict_tree_nodes = target.evict_tree_nodes;
    const float tree_temp = greedy_det ? target.tree_temp_greedy : target.tree_temp_sampled;

    const TreeModeGuard tree_guard{drafter};
    bool tree_mode_enabled = false;
    auto sync_tree_mode = [&](int next_pos) noexcept {
        bool want = supports_tree && !(constraint != nullptr && constraint->is_active());
        if (want && target.allow_branching_tree != nullptr) {
            want = target.allow_branching_tree(target.self, next_pos);
        }
        if (want == tree_mode_enabled) return;
        drafter.set_tree_config(draft::TreeConfig{
            .enabled = want,
            .target_nodes = want ? full_tree_nodes : 0,
            .evict_nodes = want ? evict_tree_nodes : 0,
            .temp = want ? tree_temp : 0.0f,
            .depth_decay = target.tree_depth_decay,
            .max_width = target.tree_max_width,
        });
        tree_mode_enabled = want;
    };

    sync_tree_mode(pos);
    drafter.set_sampling(sp.top_k, sp.top_p);
    if (target.before_propose != nullptr) target.before_propose(target.self, pos);
    draft::Proposal prop =
        drafter.propose(anchor, pos, sp.temperature, next_draft_seed(), target.stream);
    bool tree_meta_queued = false;
    auto queue_proposal_sidecars = [&](const draft::Proposal& p) {
        tree_meta_queued = false;
        if (supports_tree && p.tree_meta_dev != nullptr && target.queue_tree_meta != nullptr) {
            target.queue_tree_meta(target.self, p);
            tree_meta_queued = true;
        }
        if (target.on_proposal_ready != nullptr) target.on_proposal_ready(target.self, p);
    };
    queue_proposal_sidecars(prop);

    TreeMetaEma tree_meta{};
    int high_accept_streak = 0;
    const int max_before_round_tokens = std::max(target.max_wide_rows, target.max_decode_m);
    std::array<int32_t, k_max_spec_step_rows + 1> batch_tokens{};
    std::array<int32_t, k_max_spec_step_rows> draft_host{};
    std::array<int32_t, k_max_spec_step_rows + 1> committed{};

    while (stats.generated_tokens < max_new_tokens) {
        if (cancel.is_requested()) {
            stats.finish = FinishReason::cancelled;
            break;
        }
        const int live_max_ctx = query_max_ctx(target);
        if (pos >= live_max_ctx) {
            stats.finish = FinishReason::ctx_limit;
            break;
        }

        int rem_gen = max_new_tokens - stats.generated_tokens;
        if (forced_mode) {
            rem_gen = std::min(rem_gen, static_cast<int>(sampling.forced.size()) -
                                            stats.generated_tokens);
            if (rem_gen <= 0) {
                stats.finish = FinishReason::length;
                break;
            }
        }
        const int rem_ctx = live_max_ctx - pos;
        const int round_pos = pos;

        if (!forced_mode && constraint != nullptr && !constraint->pending_forced_tokens().empty()) {
            const int take = std::min({static_cast<int>(constraint->pending_forced_tokens().size()),
                                       rem_gen, rem_ctx});
            if (take > 0) {
                if (hook != nullptr && hook->before_round && !hook->before_round(round_pos, take)) {
                    stats.drafter_synced = false;
                    stats.finish = FinishReason::cancelled;
                    break;
                }
                const PendingForcedStep pf =
                    take_pending_forced_tokens(constraint, anchor, rem_gen, rem_ctx, stop_ids);
                if (!pf.emitted.empty()) {
                    const int n_f = static_cast<int>(pf.emitted.size());
                    SEPPIA_CHECK(target.prefill_forced != nullptr,
                                 "spec::Verify::run: prefill_forced hook required for forced tokens");
                    const PrefillResult pr =
                        target.prefill_forced(target.self, pf.feed, round_pos, target.has_taps,
                                              false, cancel, &drafter);
                    if (pr.cancelled) {
                        stats.drafter_synced = false;
                        stats.finish = FinishReason::cancelled;
                        break;
                    }
                    if (target.sync_draft_prompt != nullptr) target.sync_draft_prompt(target.self);
                    if (target.commit_modifiers != nullptr) {
                        target.commit_modifiers(target, pf.emitted);
                    }
                    pos = round_pos + n_f;
                    if (target.update_slot0_pos != nullptr) {
                        target.update_slot0_pos(target.self, pos);
                    }
                    anchor = pf.emitted.back();
                    stats.generated_tokens += n_f;
                    ++stats.rounds;
                    const bool hit_len = stats.generated_tokens >= max_new_tokens;
                    const bool hit_ctx = pos >= query_max_ctx(target);
                    const bool hit_cancel =
                        cancel.is_requested() || (on_tokens && !on_tokens(pf.emitted));
                    if (pf.hit_stop || hit_len || hit_ctx || hit_cancel) {
                        stats.drafter_synced = !hit_cancel;
                        stats.finish = finish_reason_of(hit_cancel, pf.hit_stop, hit_len, hit_ctx);
                        break;
                    }
                    if (hook != nullptr && hook->after_round &&
                        !hook->after_round(pos, pf.emitted)) {
                        stats.drafter_synced = false;
                        stats.finish = FinishReason::cancelled;
                        break;
                    }
                    sync_tree_mode(pos);
                    if (target.before_propose != nullptr) target.before_propose(target.self, pos);
                    prop = drafter.propose(anchor, pos, sp.temperature, next_draft_seed(),
                                           target.stream);
                    queue_proposal_sidecars(prop);
                    high_accept_streak = 0;
                    continue;
                }
            }
        }

        if (hook != nullptr && hook->before_round &&
            !hook->before_round(round_pos, max_before_round_tokens)) {
            stats.drafter_synced = false;
            stats.finish = FinishReason::cancelled;
            break;
        }

        const int post_hook_rem_ctx = query_max_ctx(target) - round_pos;
        if (post_hook_rem_ctx <= 0) {
            stats.finish = FinishReason::ctx_limit;
            break;
        }

        const int budget_nodes = drafter.max_verify_nodes();
        constexpr int k_cascade_bucket = draft::DraftCostModel::k_cascade_bucket_rows;
        const int cascade_cap =
            (budget_nodes > target.max_decode_m) ? std::min(budget_nodes, k_cascade_bucket) : 0;
        const SoloConstraintGate pre_gate = eval_solo_constraint_gate(
            constraint, rem_gen, full_tree_nodes, k_min_wide_draft_tokens, k_cascade_bucket);
        const bool constrain_round = pre_gate.constrain_round;
        const bool gate_spec = (spec_gate == nullptr) || spec_gate->should_speculate();

        int wide_k = 0;
        int wide_proposed = 0;
        int max_wide_rows = target.max_wide_rows;
        const bool can_wide =
            gate_spec && !forced_mode && has_cap(caps, VerifyCaps::wide_linear_verify) &&
            pre_gate.allow_wide && target.seal_wide_ready && max_wide_rows > target.max_decode_m;
        if (can_wide) {
            const WideVerifyConfig wide_cfg{
                .max_decode_m = target.max_decode_m,
                .min_wide_draft_tokens = k_min_wide_draft_tokens,
                .max_wide_draft_tokens = std::min(max_wide_rows - 1, k_max_spec_step_rows - 1),
                .allow_sampled = has_cap(caps, VerifyCaps::wide_sampled),
            };
            wide_k = wide_cfg.plan(drafter, draft_host, max_wide_rows, post_hook_rem_ctx,
                                   pre_gate.rem_spec, sp.temperature, constraint);
            if (wide_k >= k_min_wide_draft_tokens && target.prepare_wide_verify != nullptr) {
                const int prepared_rows = target.prepare_wide_verify(target.self, wide_k + 1);
                if (prepared_rows > target.max_decode_m) {
                    wide_k = wide_cfg.bucket_draft_tokens(std::min(wide_k, prepared_rows - 1));
                } else {
                    wide_k = 0;
                }
            }
        }
        const bool is_wide = (wide_k >= k_min_wide_draft_tokens);
        if (is_wide) wide_proposed = wide_k;

        bool is_tree = gate_spec && !forced_mode && !is_wide && !constrain_round && supports_tree &&
                       prop.tree_spec_dev != nullptr && post_hook_rem_ctx >= full_tree_nodes &&
                       (pre_gate.rem_force < 0 || pre_gate.rem_force >= 2);
        int tree_m = full_tree_nodes;
        if (is_tree && prop.tree_spec_evict_dev != nullptr && evict_tree_nodes > 0 &&
            tree_meta.has_meta && cost_model != nullptr) {
            tree_m = cost_model->choose_solo_tree_rows(tree_meta.ema_exp_5, tree_meta.ema_exp_8,
                                                       greedy_det);
        }

        bool is_cascade = false;
        int cascade_k = 0;
        const bool want_cascade_probe =
            is_tree && has_cap(caps, VerifyCaps::cascade_two_pass) && cascade_cap >= 12 &&
            pre_gate.allow_cascade && target.seal_wide_ready && max_wide_rows >= cascade_cap &&
            post_hook_rem_ctx >= cascade_cap && prop.tree_meta_dev != nullptr &&
            target.sync_and_read_tree_meta != nullptr && cost_model != nullptr &&
            high_accept_streak >= 2 && tree_meta.has_meta && tree_meta.last.deep_prob >= 0.45f &&
            cost_model->should_try_solo_cascade(tree_meta.ema_depth7, tree_meta.ema_exp_8,
                                                greedy_det);
        if (want_cascade_probe) {
            draft::TreeDraftMeta fresh{};
            if (target.sync_and_read_tree_meta(target.self, fresh)) {
                tree_meta_queued = false;
                tree_meta.harvest(fresh);
            }
            const draft::TreeDraftMeta& meta = tree_meta.last;
            const float meta_full = TreeMetaEma::meta_full_exp(meta);
            const int pass1_depth = meta.spine_len - 1;
            if (meta.spine_len >= 6 && meta.spine_len <= target.max_decode_m &&
                cost_model->should_try_solo_cascade(meta.deep_prob, meta_full, greedy_det)) {
                std::array<int32_t, 16> pass2_toks{};
                std::array<float, 16> pass2_confs{};
                const int pass2_cap =
                    std::min<int>(static_cast<int>(pass2_toks.size()), target.max_decode_m);
                const int k2 = drafter.cascade_draft_tokens(
                    meta.spine_tokens[pass1_depth], round_pos, pass1_depth, sp.temperature,
                    next_draft_seed(),
                    std::span<int32_t>(pass2_toks.data(), static_cast<std::size_t>(pass2_cap)),
                    std::span<float>(pass2_confs.data(), static_cast<std::size_t>(pass2_cap)),
                    target.stream);
                const int max_k2 = std::min({k2, cascade_cap - meta.spine_len,
                                             post_hook_rem_ctx - meta.spine_len,
                                             pre_gate.rem_spec - meta.spine_len});
                const int total_draft_k = pass1_depth + max_k2;
                if (max_k2 >= 2 && total_draft_k >= target.max_decode_m) {
                    float cum_p2 = 1.0f;
                    float sum_p2 = 0.0f;
                    for (int i = 0; i < max_k2; ++i) {
                        cum_p2 *= k_cascade_pass2_discount *
                                  std::clamp(pass2_confs[static_cast<std::size_t>(i)], 0.0f, 1.0f);
                        sum_p2 += cum_p2;
                    }
                    const float base_spine_e = meta.exp_spine > 0.0f ? meta.exp_spine : meta_full;
                    const float exp_cascade = base_spine_e + meta.deep_prob * sum_p2;
                    if (cost_model->should_commit_solo_cascade(meta_full, exp_cascade,
                                                               k_cascade_bucket, greedy_det)) {
                        is_tree = false;
                        is_cascade = true;
                        cascade_k = total_draft_k;
                        for (int i = 0; i < pass1_depth; ++i) {
                            draft_host[static_cast<std::size_t>(i)] =
                                meta.spine_tokens[static_cast<std::size_t>(i + 1)];
                        }
                        for (int i = 0; i < max_k2; ++i) {
                            draft_host[static_cast<std::size_t>(pass1_depth + i)] =
                                pass2_toks[static_cast<std::size_t>(i)];
                        }
                    }
                }
            }
        }

        const SoloConstraintGate mega_gate =
            (tree_m == full_tree_nodes)
                ? pre_gate
                : eval_solo_constraint_gate(constraint, rem_gen, tree_m, k_min_wide_draft_tokens,
                                            k_cascade_bucket);
        const bool use_mega = is_tree && has_cap(caps, VerifyCaps::solo_mega_graph) &&
                              mega_gate.allow_mega && rem_gen >= tree_m &&
                              post_hook_rem_ctx >= tree_m;
        const bool snap_mega_rollback = use_mega && (!stop_ids.empty() || constraint != nullptr);

        int k_draft = 0;
        bool use_device_handoff = false;
        const bool use_device_overlap =
            gate_spec && !is_wide && !is_cascade && !is_tree && !constrain_round && !forced_mode &&
            has_cap(caps, VerifyCaps::device_overlap) && constraint == nullptr &&
            prop.host_count < 0 && post_hook_rem_ctx >= target.max_decode_m &&
            pre_gate.rem_spec >= target.max_decode_m;

        if (is_tree) {
            k_draft = std::max(0, tree_m - 1);
        } else if (is_wide) {
            k_draft = wide_k;
        } else if (is_cascade) {
            k_draft = cascade_k;
        } else if (gate_spec && !use_device_overlap) {
            const int max_k_bound =
                std::min({target.max_decode_m - 1, post_hook_rem_ctx - 1, pre_gate.rem_spec - 1});
            const int max_k = std::min(prop.max_tokens, max_k_bound);
            if (max_k > 0 && prop.tree_spec_dev == nullptr && prop.tokens_dev != nullptr) {
                if (has_cap(caps, VerifyCaps::device_draft_handoff) && !constrain_round &&
                    !has_modifiers && constraint == nullptr && prop.host_count > 0 &&
                    prop.host_count <= max_k) {
                    k_draft = prop.host_count;
                    use_device_handoff = true;
                } else if (target.download_draft != nullptr) {
                    k_draft = target.download_draft(target.self, prop, max_k, draft_host);
                    const bool may_activate_linear =
                        constraint != nullptr && constraint->may_activate_within(k_draft);
                    if (constraint != nullptr && (constrain_round || may_activate_linear) &&
                        k_draft > 0) {
                        k_draft = clip_constrained_draft(
                            constraint,
                            std::span<const int32_t>(draft_host.data(),
                                                     static_cast<std::size_t>(k_draft)));
                    }
                }
            }
        }

        const auto round_t0 = clock_now();
        if (!is_tree && !is_wide && !is_cascade && !use_device_overlap && k_draft == 0 &&
            target.decode_single_logits != nullptr) {
            const float* logits = target.decode_single_logits(target.self, anchor, round_pos);
            int32_t single_tok = 0;
            if (forced_mode) {
                single_tok = sampling.forced[static_cast<std::size_t>(stats.generated_tokens)];
            } else {
                single_tok = target.sample_single(target, logits, sp, rng, constraint,
                                                  has_modifiers);
            }
            validate_sampled_token(single_tok, target.vocab_size);
            if (constraint != nullptr) {
                constraint->accept(single_tok);
                constraint->commit();
            }
            if (target.commit_modifiers != nullptr &&
                (forced_mode || !target.sample_single_commits_modifiers)) {
                target.commit_modifiers(target, std::span<const int32_t>(&single_tok, 1));
            }
            const auto round_t1 = clock_now();
            const double raw_ms =
                std::chrono::duration<double, std::milli>(round_t1 - round_t0).count();
            const double plain_ms = raw_ms >= k_min_gate_timing_ms ? raw_ms : 0.0;
            if (plain_ms > 0.0 && cost_model != nullptr) cost_model->observe_cost(1, plain_ms);
            if (spec_gate != nullptr) spec_gate->observe_plain_round(1, plain_ms);

            pos = round_pos + 1;
            if (target.update_slot0_pos != nullptr) target.update_slot0_pos(target.self, pos);
            ++stats.generated_tokens;
            ++stats.rounds;

            const std::array<int32_t, 1> verified{single_tok};
            const bool hit_stop = is_stop_token(single_tok, stop_ids);
            const bool forced_done =
                forced_mode &&
                static_cast<std::size_t>(stats.generated_tokens) >= sampling.forced.size();
            const bool hit_len = stats.generated_tokens >= max_new_tokens || forced_done;
            const bool hit_ctx = pos >= query_max_ctx(target);
            const bool pre_cancel = cancel.is_requested();
            const uint16_t* const taps =
                target.taps_dev != nullptr ? target.taps_dev(target.self) : nullptr;
            if (pre_cancel || hit_stop || hit_len || hit_ctx) {
                drafter.finish_round({}, nullptr, taps, round_pos + 1, target.stream);
                const bool hit_cancel = pre_cancel || (on_tokens && !on_tokens(verified));
                stats.drafter_synced = !hit_cancel;
                stats.finish = finish_reason_of(hit_cancel, hit_stop, hit_len, hit_ctx);
                break;
            }
            anchor = single_tok;
            sync_tree_mode(pos);
            if (target.before_propose != nullptr) target.before_propose(target.self, pos);
            prop = drafter.advance(verified, nullptr, taps, round_pos + 1, sp.temperature,
                                   next_draft_seed(), target.stream);
            queue_proposal_sidecars(prop);
            high_accept_streak = 0;
            if ((on_tokens && !on_tokens(verified)) ||
                (hook != nullptr && hook->after_round && !hook->after_round(pos, verified))) {
                stats.drafter_synced = false;
                stats.finish = FinishReason::cancelled;
                break;
            }
            continue;
        }

        const int m = is_tree ? tree_m : (k_draft + 1);
        const int exec_rows = is_tree ? tree_m : models::pick_verify_bucket_rows(m);
        batch_tokens[0] = anchor;
        if (!is_tree && !use_device_handoff && !use_device_overlap) {
            for (int i = 0; i < k_draft; ++i) {
                batch_tokens[static_cast<std::size_t>(i + 1)] =
                    draft_host[static_cast<std::size_t>(i)];
            }
        }

        VerifyStepRequest req{};
        req.pos = round_pos;
        req.m = m;
        req.exec_rows = exec_rows;
        req.generated_tokens = stats.generated_tokens;
        req.tokens =
            (!is_tree && !use_device_handoff && !use_device_overlap)
                ? std::span<const int32_t>(batch_tokens.data(), static_cast<std::size_t>(m))
                : std::span<const int32_t>(&anchor, 1);
        req.dev_draft_tokens = prop.tokens_dev;
        req.tree_spec_dev = is_tree ? ((tree_m == evict_tree_nodes &&
                                        prop.tree_spec_evict_dev != nullptr)
                                           ? prop.tree_spec_evict_dev
                                           : prop.tree_spec_dev)
                                    : nullptr;
        req.proposal = &prop;
        req.is_tree = is_tree;
        req.is_mega = use_mega;
        req.is_wide = is_wide;
        req.is_cascade = is_cascade;
        req.is_forced = forced_mode;
        req.is_device_handoff = use_device_handoff;
        req.is_device_overlap = use_device_overlap;
        req.record_taps = target.has_taps;
        req.allow_bg_ctx_proj = target.has_taps;
        req.snap_mega_rollback = snap_mega_rollback;
        req.constrain_round = constrain_round;
        req.has_modifiers = has_modifiers;
        req.head_path = is_tree ? pick_tree_head_path(caps, sp.temperature)
                                : HeadPath::dense_logits;
        req.sampling = sp;
        req.rng = rng;
        req.constraint = constraint;
        req.forced_tokens = sampling.forced;

        const auto verify_t0 = clock_now();
        const VerifyStepOutcome out = target.verify_step(target.self, req, drafter);
        const auto verify_t1 = clock_now();

        if (out.tree_meta_ready) {
            tree_meta_queued = false;
            tree_meta.harvest(out.tree_meta);
        } else if (tree_meta_queued && target.sync_and_read_tree_meta != nullptr) {
            draft::TreeDraftMeta fresh{};
            if (target.sync_and_read_tree_meta(target.self, fresh)) {
                tree_meta.harvest(fresh);
            }
            tree_meta_queued = false;
        }

        const int verified_rows = out.verified_rows > 0 ? out.verified_rows : m;
        const int accepted = std::clamp(out.accepted, 0, std::max(0, verified_rows - 1));
        const int raw_acc_rows = accepted + 1;

        if (out.emitted_filled) {
            for (int i = 0; i < raw_acc_rows; ++i) {
                committed[static_cast<std::size_t>(i)] = out.emitted[static_cast<std::size_t>(i)];
            }
            for (int i = 0; i < accepted; ++i) {
                batch_tokens[static_cast<std::size_t>(i + 1)] =
                    out.emitted[static_cast<std::size_t>(i)];
            }
        } else {
            for (int i = 0; i < accepted; ++i) {
                committed[static_cast<std::size_t>(i)] =
                    batch_tokens[static_cast<std::size_t>(i + 1)];
            }
            committed[static_cast<std::size_t>(accepted)] = out.next_token;
        }
        validate_sampled_tokens(
            std::span<const int32_t>(committed.data(), static_cast<std::size_t>(raw_acc_rows)),
            target.vocab_size);

        if (out.rng_counter_after > rng.counter) {
            rng.counter = out.rng_counter_after;
        }

        const SpecRoundCommit rc = commit_spec_round_tokens(
            std::span<const int32_t>(committed.data(), static_cast<std::size_t>(raw_acc_rows)),
            rem_gen, stop_ids, constraint, constrain_round);
        const int kept = rc.emit_tokens;
        const int committed_rows = rc.round_tokens;
        const bool forced_done =
            forced_mode &&
            static_cast<std::size_t>(stats.generated_tokens + kept) >= sampling.forced.size();
        const bool will_terminate =
            rc.hit_stop || forced_done || (stats.generated_tokens + kept >= max_new_tokens) ||
            (round_pos + kept >= query_max_ctx(target));
        const int keep_rows =
            will_terminate ? std::max(1, kept) : std::max(1, committed_rows);
        const bool truncated = (keep_rows < raw_acc_rows);
        if (truncated && sp.temperature > 0.0f &&
            rng.counter >= static_cast<uint64_t>(raw_acc_rows - keep_rows)) {
            rng.counter -= static_cast<uint64_t>(raw_acc_rows - keep_rows);
        }

        kernels::TreeCommit sc_commit = out.commit;
        if (sc_commit.count <= 0) {
            sc_commit = {};
            const int lim = std::min(keep_rows, static_cast<int>(std::size(sc_commit.path)));
            for (int i = 0; i < lim; ++i) sc_commit.path[i] = static_cast<int16_t>(i);
        }
        sc_commit.count = keep_rows;

        const StateCommit sc{
            .round_pos = round_pos,
            .verified_rows = verified_rows,
            .raw_accepted_rows = raw_acc_rows,
            .keep_rows = keep_rows,
            .keep_emitted = kept,
            .is_tree = is_tree || out.is_tree_actual,
            .is_mega = use_mega,
            .is_wide = is_wide,
            .is_cascade = is_cascade,
            .is_terminal = will_terminate,
            .record_taps = req.record_taps,
            .truncated = truncated,
            .used_device_overlap = out.used_device_overlap,
            .tree_commit = sc_commit,
            .batch_tokens =
                std::span<const int32_t>(batch_tokens.data(), static_cast<std::size_t>(keep_rows)),
            .committed_tokens =
                std::span<const int32_t>(committed.data(), static_cast<std::size_t>(keep_rows)),
        };
        target.commit_or_rollback(target.self, sc);

        const std::span<const int32_t> emit_span(committed.data(), static_cast<std::size_t>(kept));
        if (target.commit_modifiers != nullptr && kept > 0) {
            target.commit_modifiers(target, emit_span);
        }

        if (target.observe_spill_miss_rate != nullptr) {
            const float miss_ema = target.observe_spill_miss_rate(target.self, raw_acc_rows);
            if (miss_ema >= 0.0f) {
                if (cost_model != nullptr) cost_model->observe_spill_miss_rate(miss_ema);
                if (spec_gate != nullptr) spec_gate->observe_spill_miss_rate(miss_ema);
            }
        }

        const double raw_round_ms =
            std::chrono::duration<double, std::milli>(verify_t1 - round_t0).count();
        const double raw_verify_ms =
            std::chrono::duration<double, std::milli>(verify_t1 - verify_t0).count();
        const double round_ms =
            (!out.was_graph_capture && raw_round_ms >= k_min_gate_timing_ms) ? raw_round_ms : 0.0;
        const double verify_ms =
            (!out.was_graph_capture && raw_verify_ms >= k_min_gate_timing_ms) ? raw_verify_ms : 0.0;
        if (verify_ms > 0.0 && cost_model != nullptr) {
            cost_model->observe_cost(exec_rows, verify_ms);
        }
        const int round_draft_tokens = std::max(0, verified_rows - 1);
        if (spec_gate != nullptr) {
            if (round_draft_tokens > 0) {
                spec_gate->observe_spec_round(round_draft_tokens, accepted, round_ms);
            } else if (!(out.was_graph_capture && spec_gate->is_probing_plain())) {
                spec_gate->observe_plain_round(keep_rows, round_ms);
            }
        }
        if (is_wide) {
            drafter.on_wide_round(wide_proposed, accepted);
        }

        pos = round_pos + keep_rows;
        if (target.update_slot0_pos != nullptr) target.update_slot0_pos(target.self, pos);
        stats.generated_tokens += kept;
        ++stats.rounds;
        stats.draft_tokens += round_draft_tokens;
        stats.accepted_tokens += std::min(accepted, std::max(0, committed_rows - 1));
        high_accept_streak = (accepted >= std::max(1, target.max_decode_m - 2))
                                 ? (high_accept_streak + 1)
                                 : 0;

        const bool pre_cancel = cancel.is_requested();
        const uint16_t* const taps =
            out.taps_dev != nullptr
                ? out.taps_dev
                : (target.taps_dev != nullptr ? target.taps_dev(target.self) : nullptr);

        if (pre_cancel || will_terminate) {
            if (!out.used_device_overlap) {
                const int fin_acc = std::max(0, keep_rows - 1);
                drafter.finish_round(
                    std::span<const int32_t>(committed.data(), static_cast<std::size_t>(fin_acc)),
                    nullptr, taps, round_pos + 1, target.stream);
            }
            const bool hit_cancel = pre_cancel || (on_tokens && !on_tokens(emit_span));
            const bool hit_len = stats.generated_tokens >= max_new_tokens || forced_done;
            const bool hit_ctx = pos >= query_max_ctx(target);
            stats.drafter_synced = !hit_cancel;
            stats.finish = finish_reason_of(hit_cancel, rc.hit_stop, hit_len, hit_ctx);
            break;
        }

        anchor = committed[static_cast<std::size_t>(keep_rows - 1)];
        sync_tree_mode(pos);
        if (out.used_device_overlap) {
            prop = out.overlapped_prop;
        } else {
            if (target.before_propose != nullptr) target.before_propose(target.self, pos);
            prop = drafter.advance(
                std::span<const int32_t>(committed.data(), static_cast<std::size_t>(keep_rows)),
                nullptr, taps, round_pos + 1, sp.temperature, next_draft_seed(), target.stream);
        }
        queue_proposal_sidecars(prop);

        if ((on_tokens && !on_tokens(emit_span)) ||
            (hook != nullptr && hook->after_round && !hook->after_round(pos, emit_span))) {
            stats.drafter_synced = false;
            stats.finish = FinishReason::cancelled;
            break;
        }
    }

    return stats;
}

}  // namespace seppia::models::spec
