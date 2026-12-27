#include "models/muse_glimmer/internal.h"

#include "core/check.h"
#include "core/cuda_check.h"
#include "core/perf.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/dense/dense.h"
#include "kernels/head/pruned_unembed.h"
#include "models/common/head_policy.h"
#include "models/common/hybrid.h"
#include "nn/embedding.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace seppia::models::muse_glimmer {
namespace {

constexpr int k_graph_top_k = kernels::head::pruned::k_max_top_k;

void record_slot_new_page(model::KvSlots& slots, int slot_id, int logical_page, int phys_page) {
    if (slot_id < 0 || slot_id >= slots.max_slots || logical_page < 0 ||
        logical_page >= slots.max_pages_per_slot || phys_page < 0) {
        return;
    }
    auto& pages = slots.host_slot_pages[static_cast<std::size_t>(slot_id)];
    if (static_cast<int>(pages.size()) <= logical_page) {
        pages.resize(static_cast<std::size_t>(logical_page + 1), 0);
    }
    pages[static_cast<std::size_t>(logical_page)] = phys_page;
}

}  // namespace

SlotSampleResult Model::sample_slot_logits(int32_t slot_id, const SlotSampling& sampling,
                                           const uint32_t* bitmask_host,
                                           int bitmask_stride_words) {
    SEPPIA_CHECK(batch_pool_initialized_,
                 "muse_glimmer::sample_slot_logits: init_batch_pool not called");
    return model::sample_slot_logits(batch_sampler_, slot_id, slots_.max_slots, dev_batch_logits_,
                                     batch_logits_rows_, dev_logits_, model_.vocab_size, sampling,
                                     bitmask_host, bitmask_stride_words, stream_.get());
}

SlotSampleResult Model::sample_logits_row(int32_t slot_id, const float* logits_dev,
                                          int64_t logits_stride_elems, int row_idx,
                                          const SlotSampling& sampling,
                                          const uint32_t* bitmask_host, int bitmask_stride_words) {
    SEPPIA_CHECK(batch_pool_initialized_,
                 "muse_glimmer::sample_logits_row: init_batch_pool not called");
    flush_pending_swa_if_needed(stream_.get());
    return model::sample_logits_row(batch_sampler_, slot_id, slots_.max_slots, logits_dev,
                                    dev_batch_logits_, logits_stride_elems, model_.vocab_size,
                                    row_idx, sampling, bitmask_host, bitmask_stride_words,
                                    stream_.get());
}

BatchResult Model::step_batch(const BatchRequest& req) {
    SEPPIA_CHECK(batch_pool_initialized_, "muse_glimmer::step_batch: init_batch_pool not called");
    Stream stream = stream_.get();
    flush_pending_swa_if_needed(stream);

    if (req.active_slots <= 0) {
        return BatchResult{};
    }

    const int req_rows =
        req.verify_bucket_rows > 0
            ? req.verify_bucket_rows
            : std::max({req.total_rows, req.active_slots, req.bucket_slots, 1});
    const uint8_t bucket_rows = pick_step_row_bucket(req_rows);
    const int exec_rows = static_cast<int>(bucket_rows);
    const int capture_slots = std::min(
        exec_rows, models::pick_slot_bucket(std::max(1, req.active_slots), slots_.max_slots));
    SEPPIA_CHECK(req.active_slots <= capture_slots && capture_slots >= 1 &&
                     exec_rows <= batch_logits_rows_,
                 "muse_glimmer::step_batch: bucket dimensions out of range");

    bool any_draft = false;
    for (int i = 0; i < req.active_slots; ++i) {
        const SlotInput& si = req.slots[static_cast<std::size_t>(i)];
        if (si.slot_id < 0) continue;
        if (si.new_page_id >= 0 && si.new_logical_page >= 0) {
            record_slot_new_page(slots_, si.slot_id, si.new_logical_page, si.new_page_id);
        }
        if (si.draft_tokens > 0) any_draft = true;
    }

    const bool use_batch_tree = req.has_batch_trees() && batch_spec().supports_batch_trees &&
                                dev_batch_slot_trees_ != nullptr &&
                                capture_slots <= kernels::k_max_batch_tree_slots;
    const bool use_dev_draft_trees = use_batch_tree && req.dev_drafts.use_trees &&
                                     req.dev_drafts.slot_trees_dev != nullptr;
    const bool use_dev_draft_linear = !use_batch_tree && !embed_on_host_ &&
                                      req.dev_drafts.tokens_dev != nullptr &&
                                      req.dev_drafts.stride_tokens > 0;

    BatchRequest effective_req = req;
    effective_req.bucket_slots = capture_slots;
    effective_req.verify_bucket_rows = req.is_spec_verify() ? exec_rows : 0;
    effective_req.total_rows = exec_rows;

    const bool has_pruned = pruned_unembed_.ready && exec_rows <= k_max_step_rows;
    const bool has_s8tc_q6k = kernels::dense::supports_s8tc_q6k_topk(lm_head_, exec_rows, 1);
    const models::SamplerGraphKey sk =
        batch_sampler_.select_graph_key(effective_req, has_pruned, has_s8tc_q6k);
    const HeadPath head_path = sk.head_path;
    const bool is_fast_argmax =
        head_path == HeadPath::pruned_argmax ||
        (head_path != HeadPath::dense_logits && head_path != HeadPath::pruned_topk &&
         sk.pruned_top_k <= 1);
    const int head_top_k =
        head_path == HeadPath::dense_logits ? 0 : (is_fast_argmax ? 1 : k_graph_top_k);

    batch_sampler_.stage_request(effective_req, stream);
    kernels::attn::patch_block_tables(slots_.dev_block_tables, slots_.max_pages_per_slot,
                                      batch_sampler_.slot_inputs_dev(), capture_slots, stream);

    int32_t* const host_toks = host_batch_tokens_pinned_;
    std::fill_n(host_toks, exec_rows, 0);
    for (int slot_idx = 0; slot_idx < req.active_slots; ++slot_idx) {
        const SlotInput& si = req.slots[static_cast<std::size_t>(slot_idx)];
        if (si.slot_id < 0 || si.offset_rows < 0 || si.offset_rows >= exec_rows) continue;
        host_toks[si.offset_rows] = si.token_id;
        const int draft_base = si.offset_rows - slot_idx;
        if (use_batch_tree && !req.slot_trees.empty() &&
            slot_idx < static_cast<int>(req.slot_trees.size())) {
            const kernels::TreeSpec& ts = req.slot_trees[static_cast<std::size_t>(slot_idx)];
            const int n_nodes = std::min(ts.num_nodes, 1 + si.draft_tokens);
            for (int j = 1; j < n_nodes; ++j) {
                if (si.offset_rows + j < exec_rows) {
                    host_toks[si.offset_rows + j] = ts.tokens[j];
                }
            }
        } else if (!req.draft_token_ids.empty()) {
            for (int d = 0; d < si.draft_tokens; ++d) {
                const int r = si.offset_rows + 1 + d;
                if (r < exec_rows && draft_base + d >= 0 &&
                    draft_base + d < static_cast<int>(req.draft_token_ids.size())) {
                    host_toks[r] = req.draft_token_ids[static_cast<std::size_t>(draft_base + d)];
                }
            }
        }
    }
    CUDA_CHECK(cudaMemcpyAsync(dev_batch_tokens_, host_toks,
                               static_cast<std::size_t>(exec_rows) * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream));

    if (use_batch_tree && (!req.slot_trees.empty() || !req.dev_drafts.use_trees)) {
        for (int slot_idx = 0; slot_idx < capture_slots; ++slot_idx) {
            if (slot_idx < req.active_slots &&
                slot_idx < static_cast<int>(req.slot_trees.size())) {
                kernels::TreeSpec ts = req.slot_trees[static_cast<std::size_t>(slot_idx)];
                ts.tokens[0] = req.slots[static_cast<std::size_t>(slot_idx)].token_id;
                host_batch_slot_trees_pinned_[slot_idx] = ts;
            } else if (slot_idx < req.active_slots) {
                const SlotInput& si = req.slots[static_cast<std::size_t>(slot_idx)];
                kernels::TreeSpec ts = kernels::make_linear_tree_spec(
                    std::min(1 + std::max(0, si.draft_tokens), kernels::k_max_tree_nodes));
                ts.tokens[0] = si.token_id;
                const int draft_base = si.offset_rows - slot_idx;
                for (int j = 1; j < ts.num_nodes; ++j) {
                    if (draft_base + j - 1 >= 0 &&
                        draft_base + j - 1 < static_cast<int>(req.draft_token_ids.size())) {
                        ts.tokens[j] =
                            req.draft_token_ids[static_cast<std::size_t>(draft_base + j - 1)];
                    }
                }
                host_batch_slot_trees_pinned_[slot_idx] = ts;
            } else {
                host_batch_slot_trees_pinned_[slot_idx] = kernels::make_linear_tree_spec(1);
            }
        }
        CUDA_CHECK(cudaMemcpyAsync(
            dev_batch_slot_trees_, host_batch_slot_trees_pinned_,
            static_cast<std::size_t>(capture_slots) * sizeof(kernels::TreeSpec),
            cudaMemcpyHostToDevice, stream));
    }

    if (use_dev_draft_trees || use_dev_draft_linear) {
        step_io_.wait_in_consumed();
        StepInDev& in = *step_io_.in_host();
        in = {};
        in.active_rows = exec_rows;
        in.active_slots = req.active_slots;
        if (use_dev_draft_trees) {
            in.dev_draft_slot_trees = req.dev_drafts.slot_trees_dev;
        } else {
            in.dev_draft_tokens = req.dev_drafts.tokens_dev;
            in.dev_draft_stride = req.dev_drafts.stride_tokens;
        }
        for (int b = 0; b < k_max_active_slots; ++b) {
            in.draft_src_idx[b] = req.dev_drafts.slot_src_idx[static_cast<std::size_t>(b)];
        }
        stage_step_in(stream);
        if (use_dev_draft_trees) {
            hybrid_ops::patch_batch_tree_specs(
                dev_batch_tokens_, dev_batch_slot_trees_, batch_sampler_.slot_inputs_dev(),
                capture_slots, &step_in_dev_->dev_draft_slot_trees, step_in_dev_->draft_src_idx,
                exec_rows, stream);
        } else {
            hybrid_ops::patch_batch_draft_tokens(
                dev_batch_tokens_, batch_sampler_.draft_token_ids_dev_mut(),
                batch_sampler_.slot_inputs_dev(), capture_slots, &step_in_dev_->dev_draft_tokens,
                &step_in_dev_->dev_draft_stride, step_in_dev_->draft_src_idx, exec_rows, stream);
        }
    }

    if (embed_on_host_) {
        nn::Ctx c =
            nn::Ctx::over(decode_scratch_.data(), decode_scratch_.capacity_bytes(), stream);
        nn::Embedding emb{embed_, nullptr, &paths(), arch_.rms_norm_eps};
        emb.forward_host(
            c, std::span<const int32_t>(host_toks, static_cast<std::size_t>(exec_rows)),
            nn::Tensor<__nv_bfloat16>{dev_embed_stage_, exec_rows, model_.hidden});
    }

    const bool defer_swa = any_draft;
    const bool record_dflash_taps = req.record_taps && num_taps_ > 0 && dev_taps_ != nullptr;
    const kernels::TreeSpec* const trees_dev = use_batch_tree ? dev_batch_slot_trees_ : nullptr;

    const uint8_t flags =
        static_cast<uint8_t>(k_step_paged_kv) |
        (edit_plan_.is_active() ? static_cast<uint8_t>(k_step_has_edit) : uint8_t{0}) |
        (defer_swa ? static_cast<uint8_t>(k_step_defer_swa) : uint8_t{0}) |
        (record_dflash_taps ? static_cast<uint8_t>(k_step_record_taps) : uint8_t{0}) |
        (use_batch_tree ? static_cast<uint8_t>(k_step_batch_tree) : uint8_t{0});
    const uint64_t family_bits = (head_top_k > 1 ? uint64_t{1} : uint64_t{0});
    const model::StepKey key = make_step_key(exec_rows, capture_slots, head_path,
                                             model::StepKind::batch_verify, flags, family_bits);

    if (!req.allow_graph && graphs_enabled_) {
        perf::state().note("batch_graph_bypass", "muse_glimmer: disabled by batch request");
    }

    const LmHeadEmitArgs head_args{
        .path = head_path,
        .prefill_last = false,
        .top_k = std::max(1, head_top_k),
        .slots_dev = batch_sampler_.slot_inputs_dev(),
        .capture_slots = capture_slots,
        .pruned = pruned_unembed_.ready ? &pruned_unembed_ : nullptr,
        .round_bf16_out = false,
        .logits_dev = dev_batch_logits_,
        .solo_ids_out = head_top_k > 1 ? dev_topk_ids_ : dev_argmax_,
        .solo_vals_out = head_top_k > 1 ? dev_topk_vals_ : nullptr,
    };

    const model::GraphCaptureResult replay = run_or_replay_step(key, req.allow_graph, [&](nn::Ctx& c) {
        forward_step(c, flags, exec_rows, 0, nullptr, dev_batch_tokens_,
                     embed_on_host_ ? dev_embed_stage_ : nullptr, batch_sampler_.slot_inputs_dev(),
                     capture_slots, false, defer_swa, slots_.dev_block_tables,
                     slots_.max_pages_per_slot, false, false, head_args, dev_y_final_, 0,
                     record_dflash_taps ? dev_taps_ : nullptr, trees_dev);
    });
    const bool was_capture = (replay.status == model::GraphReplay::captured);

    if (head_path == HeadPath::dense_logits) {
        batch_sampler_.emit_apply_and_sample(dev_batch_logits_, model_.vocab_size, effective_req,
                                             stream, sk.has_modifiers, trees_dev);
    } else if (is_fast_argmax) {
        batch_sampler_.emit_sample_argmax(dev_argmax_, effective_req, stream, trees_dev);
    } else {
        batch_sampler_.emit_sample_topk(dev_topk_ids_, dev_topk_vals_, k_graph_top_k, effective_req,
                                        stream, trees_dev);
    }

    if (kv_.num_layers > 0) {
        const kernels::attn::GqaShape gshape{arch_.q_heads, arch_.kv_heads, arch_.head_dim};
        if (!kv::is_sealed(kv_.format)) {
            if (use_batch_tree) {
                kernels::attn::GqaCompactKvSlots cargs{
                    .format = kv_.format,
                    .layers = kv_.num_layers,
                    .slots_dev = batch_sampler_.slot_inputs_dev(),
                    .slot_commits_dev = batch_sampler_.slot_tree_commits_dev(),
                    .bucket_slots = capture_slots,
                    .block_tables = slots_.dev_block_tables,
                    .max_pages_per_slot = slots_.max_pages_per_slot,
                    .k_page_stride_bytes = static_cast<int64_t>(kv_.k_page_bytes),
                    .v_page_stride_bytes = static_cast<int64_t>(kv_.v_page_bytes),
                    .aux_page_stride_bytes = static_cast<int64_t>(kv_.aux_page_bytes),
                    .shape = gshape,
                };
                std::copy_n(kv_.k_ptrs.data(), kv_.num_layers, cargs.k_cache);
                std::copy_n(kv_.v_ptrs.data(), kv_.num_layers, cargs.v_cache);
                std::copy_n(kv_.aux_ptrs.data(), kv_.num_layers, cargs.aux_cache);
                kernels::attn::gqa_compact_kv_slots(cargs, stream);
            }
        } else {
            static_assert(k_max_spec_verify_rows <=
                          kv::k_seal_eff_tail_tokens - kv::k_seal_block_tokens + 1);
            kernels::attn::GqaSealStepSlots seal{
                .format = kv_.format,
                .layers = kv_.num_layers,
                .slots_dev = batch_sampler_.slot_inputs_dev(),
                .slot_accepted_dev = batch_sampler_.slot_accepted_tokens_dev(),
                .bucket_slots = capture_slots,
                .block_tables = slots_.dev_block_tables,
                .max_pages_per_slot = slots_.max_pages_per_slot,
                .k_page_stride_bytes = static_cast<int64_t>(kv_.k_page_bytes),
                .v_page_stride_bytes = static_cast<int64_t>(kv_.v_page_bytes),
                .aux_page_stride_bytes = static_cast<int64_t>(kv_.aux_page_bytes),
                .win_slot_stride_bytes = static_cast<int64_t>(kv_.win_slot_stride_bytes),
                .shape = gshape,
            };
            std::copy_n(kv_.k_ptrs.data(), kv_.num_layers, seal.k_cache);
            std::copy_n(kv_.v_ptrs.data(), kv_.num_layers, seal.v_cache);
            std::copy_n(kv_.aux_ptrs.data(), kv_.num_layers, seal.aux_cache);
            std::copy_n(kv_.k_win_ptrs.data(), kv_.num_layers, seal.k_win_base);
            std::copy_n(kv_.v_win_ptrs.data(), kv_.num_layers, seal.v_win_base);
            kernels::attn::gqa_seal_step_slots(seal, stream);

            kernels::attn::GqaSealCommitSlots commit{
                .layers = kv_.num_layers,
                .slots_dev = batch_sampler_.slot_inputs_dev(),
                .slot_accepted_dev = batch_sampler_.slot_accepted_tokens_dev(),
                .slot_commits_dev =
                    use_batch_tree ? batch_sampler_.slot_tree_commits_dev() : nullptr,
                .bucket_slots = capture_slots,
                .sink_slot_stride_bytes = static_cast<int64_t>(kv_.sink_slot_stride_bytes),
                .win_slot_stride_bytes = static_cast<int64_t>(kv_.win_slot_stride_bytes),
                .shape = gshape,
            };
            std::copy_n(seal_kv_stash_.data(), kv_.num_layers, commit.seal_kv_stash);
            std::copy_n(kv_.k_sink_ptrs.data(), kv_.num_layers, commit.k_sink_base);
            std::copy_n(kv_.v_sink_ptrs.data(), kv_.num_layers, commit.v_sink_base);
            std::copy_n(kv_.k_win_ptrs.data(), kv_.num_layers, commit.k_win_base);
            std::copy_n(kv_.v_win_ptrs.data(), kv_.num_layers, commit.v_win_base);
            kernels::attn::gqa_seal_commit_slots(commit, stream);
        }
    }

    const float* const logits_for_logprobs =
        (head_path == HeadPath::dense_logits) ? dev_batch_logits_ : nullptr;
    BatchResult res = batch_sampler_.download_and_commit(effective_req, stream, logits_for_logprobs,
                                                         model_.vocab_size);
    res.was_graph_capture = was_capture;
    if (record_dflash_taps) {
        res.verified_taps_bf16_dev = reinterpret_cast<const uint16_t*>(dev_taps_);
        res.tap_row_stride_elems = num_taps_ * model_.hidden;
    } else if (req.record_taps && dev_y_final_ != nullptr) {
        res.verified_taps_bf16_dev = reinterpret_cast<const uint16_t*>(dev_y_final_);
        res.tap_row_stride_elems = model_.hidden;
    }

    if (defer_swa) {
        pending_swa_.batch_active = true;
        pending_swa_.batch_bucket_slots = capture_slots;
        pending_swa_.batch_max_rows = exec_rows;
        for (int i = 0; i < capture_slots; ++i) {
            if (i < req.active_slots) {
                pending_swa_.batch_slots[static_cast<std::size_t>(i)] =
                    req.slots[static_cast<std::size_t>(i)];
                const int32_t acc =
                    i < static_cast<int>(res.slot_accepted_tokens.size())
                        ? res.slot_accepted_tokens[static_cast<std::size_t>(i)]
                        : 0;
                pending_swa_.batch_accepted[static_cast<std::size_t>(i)] = acc;
                if (i < static_cast<int>(res.slot_tree_commits.size()) &&
                    res.slot_tree_commits[static_cast<std::size_t>(i)].count > 0) {
                    pending_swa_.batch_commits[static_cast<std::size_t>(i)] =
                        res.slot_tree_commits[static_cast<std::size_t>(i)];
                } else {
                    pending_swa_.batch_commits[static_cast<std::size_t>(i)] = {};
                }
            } else {
                pending_swa_.batch_slots[static_cast<std::size_t>(i)] = {};
                pending_swa_.batch_accepted[static_cast<std::size_t>(i)] = 0;
                pending_swa_.batch_commits[static_cast<std::size_t>(i)] = {};
            }
        }
    }

    for (int i = 0; i < req.active_slots; ++i) {
        const SlotInput& si = req.slots[static_cast<std::size_t>(i)];
        if (si.slot_id < 0 || si.slot_id >= slots_.max_slots) continue;
        const int32_t acc = i < static_cast<int>(res.slot_accepted_tokens.size())
                                ? res.slot_accepted_tokens[static_cast<std::size_t>(i)]
                                : 0;
        if (acc > 0) {
            slots_.host_slot_pos[static_cast<std::size_t>(si.slot_id)] = si.seq_tokens + acc;
            if (si.slot_id == 0) cur_pos_ = si.seq_tokens + acc;
        }
    }
    return res;
}

}  // namespace seppia::models::muse_glimmer
