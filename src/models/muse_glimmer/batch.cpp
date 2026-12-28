#include "models/muse_glimmer/internal.h"

#include "core/check.h"
#include "core/cuda_check.h"
#include "core/perf.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/dense/dense.h"
#include "kernels/head/pruned_unembed.h"
#include "models/common/head_policy.h"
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
constexpr std::array<uint8_t, 12> k_row_buckets{1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128};

void stage_host_batch_drafts(const spec::BatchStepPlan& plan, const spec::BatchStepStage& stage) {
    const BatchRequest& req = plan.effective_req;
    auto s = static_cast<cudaStream_t>(stage.stream);
    std::fill_n(stage.host_tokens_pinned, plan.exec_rows, 0);
    for (int b = 0; b < req.active_slots; ++b) {
        const SlotInput& si = req.slots[static_cast<std::size_t>(b)];
        if (si.slot_id < 0 || si.offset_rows < 0 || si.offset_rows >= plan.exec_rows) continue;
        stage.host_tokens_pinned[si.offset_rows] = si.token_id;
        const int draft_base = si.offset_rows - b;
        if (plan.use_batch_tree && static_cast<std::size_t>(b) < req.slot_trees.size()) {
            const kernels::TreeSpec& ts = req.slot_trees[static_cast<std::size_t>(b)];
            const int n_nodes = std::min(ts.num_nodes, 1 + si.draft_tokens);
            for (int j = 1; j < n_nodes; ++j) {
                if (si.offset_rows + j < plan.exec_rows) {
                    stage.host_tokens_pinned[si.offset_rows + j] = ts.tokens[j];
                }
            }
        } else if (!req.draft_token_ids.empty()) {
            for (int d = 0; d < si.draft_tokens; ++d) {
                const int r = si.offset_rows + 1 + d;
                if (r < plan.exec_rows && draft_base + d >= 0 &&
                    static_cast<std::size_t>(draft_base + d) < req.draft_token_ids.size()) {
                    stage.host_tokens_pinned[r] =
                        req.draft_token_ids[static_cast<std::size_t>(draft_base + d)];
                }
            }
        }
    }
    CUDA_CHECK(cudaMemcpyAsync(stage.dev_tokens, stage.host_tokens_pinned,
                               static_cast<std::size_t>(plan.exec_rows) * sizeof(int32_t),
                               cudaMemcpyHostToDevice, s));
    if (!plan.use_batch_tree || plan.use_device_trees || stage.host_trees_pinned == nullptr ||
        stage.dev_trees == nullptr) {
        return;
    }
    for (int b = 0; b < plan.capture_slots; ++b) {
        if (b < req.active_slots && static_cast<std::size_t>(b) < req.slot_trees.size()) {
            kernels::TreeSpec ts = req.slot_trees[static_cast<std::size_t>(b)];
            ts.tokens[0] = req.slots[static_cast<std::size_t>(b)].token_id;
            stage.host_trees_pinned[b] = ts;
        } else if (b < req.active_slots) {
            const SlotInput& si = req.slots[static_cast<std::size_t>(b)];
            kernels::TreeSpec ts = kernels::make_linear_tree_spec(
                std::min(1 + std::max(0, si.draft_tokens), stage.max_tree_nodes));
            ts.tokens[0] = si.token_id;
            const int draft_base = si.offset_rows - b;
            for (int j = 1; j < ts.num_nodes; ++j) {
                if (draft_base + j - 1 >= 0 &&
                    static_cast<std::size_t>(draft_base + j - 1) < req.draft_token_ids.size()) {
                    ts.tokens[j] =
                        req.draft_token_ids[static_cast<std::size_t>(draft_base + j - 1)];
                }
            }
            stage.host_trees_pinned[b] = ts;
        } else {
            stage.host_trees_pinned[b] = kernels::make_linear_tree_spec(1);
        }
    }
    CUDA_CHECK(cudaMemcpyAsync(
        stage.dev_trees, stage.host_trees_pinned,
        static_cast<std::size_t>(plan.capture_slots) * sizeof(kernels::TreeSpec),
        cudaMemcpyHostToDevice, s));
}

void emit_seal_commit_slots(const ArchParams& arch, const model::PagedKv& kv,
                            const std::array<void*, kv::k_max_full_visits>& seal_stash,
                            const models::Sampler& sampler, int capture_slots, bool use_batch_tree,
                            Stream stream) {
    static_assert(k_max_spec_verify_rows <=
                  kv::k_seal_eff_tail_tokens - kv::k_seal_block_tokens + 1);
    kernels::attn::GqaSealCommitSlots commit{
        .layers = kv.num_layers,
        .slots_dev = sampler.slot_inputs_dev(),
        .slot_accepted_dev = sampler.slot_accepted_tokens_dev(),
        .slot_commits_dev = use_batch_tree ? sampler.slot_tree_commits_dev() : nullptr,
        .bucket_slots = capture_slots,
        .sink_slot_stride_bytes = static_cast<int64_t>(kv.sink_slot_stride_bytes),
        .win_slot_stride_bytes = static_cast<int64_t>(kv.win_slot_stride_bytes),
        .shape = kernels::attn::GqaShape{arch.q_heads, arch.kv_heads, arch.head_dim},
    };
    std::copy_n(seal_stash.data(), kv.num_layers, commit.seal_kv_stash);
    std::copy_n(kv.k_sink_ptrs.data(), kv.num_layers, commit.k_sink_base);
    std::copy_n(kv.v_sink_ptrs.data(), kv.num_layers, commit.v_sink_base);
    std::copy_n(kv.k_win_ptrs.data(), kv.num_layers, commit.k_win_base);
    std::copy_n(kv.v_win_ptrs.data(), kv.num_layers, commit.v_win_base);
    kernels::attn::gqa_seal_commit_slots(commit, stream);
}

bool record_batch_pages(model::KvSlots& slots, const BatchRequest& req) {
    bool any_draft = false;
    for (int i = 0; i < req.active_slots; ++i) {
        const SlotInput& si = req.slots[static_cast<std::size_t>(i)];
        if (si.slot_id < 0) continue;
        if (si.new_page_id >= 0 && si.new_logical_page >= 0) {
            slots.record_page(si.slot_id, si.new_logical_page, si.new_page_id);
        }
        if (si.draft_tokens > 0) any_draft = true;
    }
    return any_draft;
}

void fill_device_draft_step_in(StepInDev& in, const spec::BatchStepPlan& plan,
                               const BatchRequest& req) noexcept {
    in = {};
    in.active_rows = plan.exec_rows;
    in.active_slots = req.active_slots;
    if (plan.use_device_trees) {
        in.dev_draft_slot_trees = req.dev_drafts.slot_trees_dev;
    } else {
        in.dev_draft_tokens = req.dev_drafts.tokens_dev;
        in.dev_draft_stride = req.dev_drafts.stride_tokens;
    }
    std::copy_n(req.dev_drafts.slot_src_idx.data(), k_max_active_slots, in.draft_src_idx);
}

void advance_batch_slot_positions(model::KvSlots& slots, int& cur_pos, const BatchRequest& req,
                                  const BatchResult& res) noexcept {
    for (int i = 0; i < req.active_slots; ++i) {
        const SlotInput& si = req.slots[static_cast<std::size_t>(i)];
        if (si.slot_id < 0 || si.slot_id >= slots.max_slots) continue;
        const int32_t acc = i < static_cast<int>(res.slot_accepted_tokens.size())
                                ? res.slot_accepted_tokens[static_cast<std::size_t>(i)]
                                : 0;
        if (acc > 0) {
            slots.host_slot_pos[static_cast<std::size_t>(si.slot_id)] = si.seq_tokens + acc;
            if (si.slot_id == 0) cur_pos = si.seq_tokens + acc;
        }
    }
}

void attach_batch_taps(BatchResult& res, const BatchRequest& req, bool record_dflash_taps,
                       const __nv_bfloat16* dev_taps, const __nv_bfloat16* dev_y_final,
                       int num_taps, int hidden) noexcept {
    if (record_dflash_taps) {
        res.verified_taps_bf16_dev = reinterpret_cast<const uint16_t*>(dev_taps);
        res.tap_row_stride_elems = num_taps * hidden;
    } else if (req.record_taps && dev_y_final != nullptr) {
        res.verified_taps_bf16_dev = reinterpret_cast<const uint16_t*>(dev_y_final);
        res.tap_row_stride_elems = hidden;
    }
}

constexpr uint8_t make_batch_step_flags(bool has_edit, bool defer_swa, bool record_taps,
                                        bool use_batch_tree) noexcept {
    return static_cast<uint8_t>(k_step_paged_kv) |
           (has_edit ? static_cast<uint8_t>(k_step_has_edit) : uint8_t{0}) |
           (defer_swa ? static_cast<uint8_t>(k_step_defer_swa) : uint8_t{0}) |
           (record_taps ? static_cast<uint8_t>(k_step_record_taps) : uint8_t{0}) |
           (use_batch_tree ? static_cast<uint8_t>(k_step_batch_tree) : uint8_t{0});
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
    if (req.active_slots <= 0) return BatchResult{};

    const spec::BatchStepPlan plan = spec::plan_batch_step(
        req, slots_.max_slots, batch_logits_rows_, batch_spec().supports_batch_trees,
        !embed_on_host_, k_row_buckets);
    SEPPIA_CHECK(req.active_slots <= plan.capture_slots && plan.capture_slots >= 1 &&
                     plan.exec_rows <= batch_logits_rows_,
                 "muse_glimmer::step_batch: bucket dimensions out of range");

    const bool any_draft = record_batch_pages(slots_, req);
    const bool has_pruned = pruned_unembed_.ready && plan.exec_rows <= k_max_step_rows;
    const bool has_s8tc_q6k = kernels::dense::supports_s8tc_q6k_topk(lm_head_, plan.exec_rows, 1);
    const models::SamplerGraphKey sk =
        batch_sampler_.select_graph_key(plan.effective_req, has_pruned, has_s8tc_q6k);
    const HeadPath head_path = sk.head_path;
    const int head_top_k =
        head_path == HeadPath::dense_logits ? 0
                                            : (head_path == HeadPath::pruned_argmax ? 1
                                                                                    : k_graph_top_k);

    batch_sampler_.stage_request(plan.effective_req, stream);
    kernels::attn::patch_block_tables(slots_.dev_block_tables, slots_.max_pages_per_slot,
                                      batch_sampler_.slot_inputs_dev(), plan.capture_slots, stream);

    const spec::BatchStepStage stage{
        .sampler = &batch_sampler_,
        .stream = stream,
        .host_tokens_pinned = host_batch_tokens_pinned_,
        .dev_tokens = dev_batch_tokens_,
        .host_trees_pinned = host_batch_slot_trees_pinned_,
        .dev_trees = dev_batch_slot_trees_,
        .dev_src_tokens_ptr = &step_in_dev_->dev_draft_tokens,
        .dev_src_stride = &step_in_dev_->dev_draft_stride,
        .dev_src_trees_ptr = &step_in_dev_->dev_draft_slot_trees,
        .dev_src_slot_idx = step_in_dev_->draft_src_idx,
        .max_tree_nodes = kernels::k_max_tree_nodes,
    };
    if (!plan.use_device_drafts && !plan.use_device_trees && (any_draft || plan.use_batch_tree)) {
        stage_host_batch_drafts(plan, stage);
    } else {
        spec::stage_batch_step_inputs(plan, stage);
    }
    if (plan.use_device_trees || plan.use_device_drafts) {
        step_io_.wait_in_consumed();
        fill_device_draft_step_in(*step_io_.in_host(), plan, req);
        stage_step_in(stream);
        spec::emit_batch_step_patch(plan, stage);
    }
    if (embed_on_host_) {
        nn::Ctx c = nn::Ctx::over(decode_scratch_.data(), decode_scratch_.capacity_bytes(), stream);
        nn::Embedding{embed_, nullptr, &paths(), arch_.rms_norm_eps}.forward_host(
            c, {host_batch_tokens_pinned_, static_cast<std::size_t>(plan.exec_rows)},
            nn::Tensor<__nv_bfloat16>{dev_embed_stage_, plan.exec_rows, model_.hidden});
    }

    const bool defer_swa = any_draft;
    const bool record_dflash_taps = req.record_taps && num_taps_ > 0 && dev_taps_ != nullptr;
    const kernels::TreeSpec* const trees_dev = plan.use_batch_tree ? dev_batch_slot_trees_ : nullptr;
    const uint8_t flags = make_batch_step_flags(edit_plan_.is_active(), defer_swa,
                                                record_dflash_taps, plan.use_batch_tree);
    const model::StepKey key = make_step_key(
        plan.exec_rows, plan.capture_slots, head_path, model::StepKind::batch_verify, flags,
        head_top_k > 1 ? uint64_t{1} : uint64_t{0});
    if (!req.allow_graph && graphs_enabled_) {
        perf::state().note("batch_graph_bypass", "muse_glimmer: disabled by batch request");
    }

    const LmHeadEmitArgs head_args{
        .path = head_path,
        .top_k = std::max(1, head_top_k),
        .slots_dev = batch_sampler_.slot_inputs_dev(),
        .capture_slots = plan.capture_slots,
        .pruned = pruned_unembed_.ready ? &pruned_unembed_ : nullptr,
        .logits_dev = dev_batch_logits_,
        .solo_ids_out = head_top_k > 1 ? dev_topk_ids_ : dev_argmax_,
        .solo_vals_out = head_top_k > 1 ? dev_topk_vals_ : nullptr,
    };
    const model::GraphCaptureResult replay =
        run_or_replay_step(key, req.allow_graph, [&](nn::Ctx& c) {
            forward_step(c, flags, plan.exec_rows, 0, nullptr, dev_batch_tokens_,
                         embed_on_host_ ? dev_embed_stage_ : nullptr,
                         batch_sampler_.slot_inputs_dev(), plan.capture_slots, false, defer_swa,
                         slots_.dev_block_tables, slots_.max_pages_per_slot, false, false,
                         head_args, dev_y_final_, 0, record_dflash_taps ? dev_taps_ : nullptr,
                         trees_dev);
        });

    BatchResult res = spec::finalize_batch_step(
        plan, batch_sampler_, head_path, dev_argmax_, dev_topk_ids_, dev_topk_vals_, k_graph_top_k,
        dev_batch_logits_, model_.vocab_size, sk.has_modifiers, dev_batch_slot_trees_, stream);
    res.was_graph_capture = (replay.status == model::GraphReplay::captured);

    if (kv_.num_layers > 0) {
        spec::commit_gqa_batch(make_gqa_commit_target(), batch_sampler_.slot_inputs_dev(),
                               batch_sampler_.slot_accepted_tokens_dev(),
                               batch_sampler_.slot_tree_commits_dev(), plan.capture_slots,
                               plan.use_batch_tree && !kv::is_sealed(kv_.format),
                               slots_.dev_block_tables, slots_.max_pages_per_slot, stream);
        if (kv::is_sealed(kv_.format)) {
            emit_seal_commit_slots(arch_, kv_, seal_kv_stash_, batch_sampler_, plan.capture_slots,
                                   plan.use_batch_tree, stream);
        }
    }
    attach_batch_taps(res, req, record_dflash_taps, dev_taps_, dev_y_final_, num_taps_,
                      model_.hidden);
    if (defer_swa) {
        pending_swa_.arm_batch(
            0, plan.capture_slots, req.active_slots,
            plan.use_batch_tree && !res.slot_tree_commits.empty(), plan.exec_rows,
            req.slots.first(static_cast<std::size_t>(req.active_slots)), res.slot_accepted_tokens,
            res.slot_tree_commits);
    }
    advance_batch_slot_positions(slots_, cur_pos_, req, res);
    return res;
}

}  // namespace seppia::models::muse_glimmer
