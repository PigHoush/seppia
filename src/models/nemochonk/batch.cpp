#include "models/nemochonk/internal.h"

#include "core/check.h"
#include "core/cuda_check.h"
#include "core/perf.h"
#include "kernels/attn/gqa_qsa.h"
#include "kernels/head/pruned_unembed.h"
#include "models/common/head_policy.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <vector>

namespace seppia::models::nemochonk {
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
    SEPPIA_CHECK(state_->batch_pool_initialized,
                 "nemochonk::sample_slot_logits: init_batch_pool not called");
    return model::sample_slot_logits(sampler_, slot_id, slots_.max_slots, state_->dev_batch_logits,
                                     state_->batch_logits_rows, state_->dev_logits,
                                     model_.vocab_size, sampling, bitmask_host,
                                     bitmask_stride_words, stream_.get());
}

SlotSampleResult Model::sample_logits_row(int32_t slot_id, const float* logits_dev,
                                          int64_t logits_stride_elems, int row_idx,
                                          const SlotSampling& sampling,
                                          const uint32_t* bitmask_host, int bitmask_stride_words) {
    SEPPIA_CHECK(state_->batch_pool_initialized,
                 "nemochonk::sample_logits_row: init_batch_pool not called");
    flush_pending_gdp_if_needed(stream_.get());
    return model::sample_logits_row(sampler_, slot_id, slots_.max_slots, logits_dev,
                                    state_->dev_batch_logits, logits_stride_elems,
                                    model_.vocab_size, row_idx, sampling, bitmask_host,
                                    bitmask_stride_words, stream_.get());
}

BatchResult Model::step_batch(const BatchRequest& req) {
    SEPPIA_CHECK(state_->batch_pool_initialized,
                 "nemochonk::step_batch: init_batch_pool not called");
    Stream stream = stream_.get();
    flush_pending_gdp_if_needed(stream);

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
                     exec_rows <= state_->batch_logits_rows,
                 "nemochonk::step_batch: bucket dimensions out of range");

    bool any_sparse = false;
    bool any_draft = false;
    for (int i = 0; i < req.active_slots; ++i) {
        const SlotInput& si = req.slots[static_cast<std::size_t>(i)];
        if (si.slot_id < 0) continue;
        if (si.new_page_id >= 0 && si.new_logical_page >= 0) {
            record_slot_new_page(slots_, si.slot_id, si.new_logical_page, si.new_page_id);
        }
        const int next_len = si.seq_tokens + 1 + std::max(0, si.draft_tokens);
        if (next_len > model_.indexer_budget) any_sparse = true;
        if (si.draft_tokens > 0) any_draft = true;
    }

    BatchRequest effective_req = req;
    effective_req.bucket_slots = capture_slots;
    effective_req.verify_bucket_rows = req.is_spec_verify() ? exec_rows : 0;
    effective_req.total_rows = exec_rows;

    const bool has_pruned =
        pruned_head_.ready && exec_rows <= kernels::head::pruned::k_max_rows;
    const SamplerGraphKey sk = sampler_.select_graph_key(effective_req, has_pruned, false);
    const HeadPath head_path = sk.head_path;

    sampler_.stage_request(effective_req, stream);
    kernels::attn::patch_block_tables(slots_.dev_block_tables, slots_.max_pages_per_slot,
                                      sampler_.slot_inputs_dev(), capture_slots, stream);

    int32_t* const host_toks = state_->host_batch_tokens_pinned;
    std::fill_n(host_toks, exec_rows, 0);
    for (int slot_idx = 0; slot_idx < req.active_slots; ++slot_idx) {
        const SlotInput& si = req.slots[static_cast<std::size_t>(slot_idx)];
        if (si.slot_id < 0 || si.offset_rows < 0 || si.offset_rows >= exec_rows) continue;
        host_toks[si.offset_rows] = si.token_id;
        const int draft_base = si.offset_rows - slot_idx;
        if (!req.draft_token_ids.empty()) {
            for (int d = 0; d < si.draft_tokens; ++d) {
                const int r = si.offset_rows + 1 + d;
                if (r < exec_rows && draft_base + d >= 0 &&
                    draft_base + d < static_cast<int>(req.draft_token_ids.size())) {
                    host_toks[r] = req.draft_token_ids[static_cast<std::size_t>(draft_base + d)];
                }
            }
        }
    }
    CUDA_CHECK(cudaMemcpyAsync(state_->dev_batch_tokens, host_toks,
                               static_cast<std::size_t>(exec_rows) * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream));

    if (weights_->embed_on_host) {
        nn::Ctx c = nn::Ctx::over(state_->decode_scratch.data(),
                                  state_->decode_scratch.capacity_bytes(), stream);
        nn::Embedding emb{weights_->embed, nullptr, &paths(), model_.rms_norm_eps};
        emb.forward_host(
            c, std::span<const int32_t>(host_toks, static_cast<std::size_t>(exec_rows)),
            nn::Tensor<__nv_bfloat16>{state_->dev_embed_stage, exec_rows, model_.hidden});
    }

    const bool defer_gdp = any_draft;
    const bool record_dflash_taps =
        req.record_taps && num_taps_ > 0 && state_->dev_taps != nullptr;
    const uint8_t flags =
        static_cast<uint8_t>(k_step_paged_kv) |
        (any_sparse ? static_cast<uint8_t>(k_step_sparse_dsa) : uint8_t{0}) |
        (edit_plan_.is_active() ? static_cast<uint8_t>(k_step_has_edit) : uint8_t{0}) |
        (defer_gdp ? static_cast<uint8_t>(k_step_defer_gdp) : uint8_t{0}) |
        (record_dflash_taps ? static_cast<uint8_t>(k_step_record_taps) : uint8_t{0});
    const model::StepKey key = make_step_key(
        bucket_rows, capture_slots, static_cast<uint8_t>(head_path),
        static_cast<uint8_t>(model::StepKind::batch_verify), flags);

    const bool prev_graphs = graphs_enabled_;
    if (!req.allow_graph) {
        if (graphs_enabled_) {
            perf::state().note("batch_graph_bypass", "nemochonk: disabled by batch request");
        }
        graphs_enabled_ = false;
    }
    struct RestoreGraphs {
        bool& dst;
        bool val;
        ~RestoreGraphs() noexcept { dst = val; }
    } restore_graphs{graphs_enabled_, prev_graphs};

    std::optional<cuda::L2PersistSuspendGuard> l2_suspend;
    if (capture_slots > 1) {
        l2_suspend.emplace(stream);
    }

    const bool had_graph = step_graphs_.contains(key);
    run_or_replay_step(key, [&](nn::Ctx& c) {
        emit_step_body(c, key, exec_rows, 0, nullptr, state_->dev_batch_tokens,
                       weights_->embed_on_host ? state_->dev_embed_stage : nullptr,
                       sampler_.slot_inputs_dev(), capture_slots, false, defer_gdp,
                       slots_.dev_block_tables, slots_.max_pages_per_slot,
                       state_->dev_batch_logits, state_->dev_y_final, 0,
                       record_dflash_taps ? state_->dev_taps : nullptr, nullptr);
    });
    const bool was_capture = graphs_enabled_ && !had_graph && step_graphs_.contains(key);

    if (head_path == HeadPath::pruned_argmax) {
        sampler_.emit_sample_argmax(state_->dev_argmax, effective_req, stream);
    } else if (head_path == HeadPath::pruned_topk) {
        sampler_.emit_sample_topk(state_->dev_topk_ids, state_->dev_topk_vals, k_graph_top_k,
                                  effective_req, stream);
    } else {
        sampler_.emit_apply_and_sample(state_->dev_batch_logits, model_.vocab_size, effective_req,
                                       stream, sk.has_modifiers);
    }

    if (kv::is_sealed(kv_.format) && state_->num_dsa > 0) {
        kernels::attn::GqaSealStepSlots seal{
            .format = kv_.format,
            .layers = state_->num_dsa,
            .slots_dev = sampler_.slot_inputs_dev(),
            .slot_accepted_dev = sampler_.slot_accepted_tokens_dev(),
            .bucket_slots = capture_slots,
            .block_tables = slots_.dev_block_tables,
            .max_pages_per_slot = slots_.max_pages_per_slot,
            .k_page_stride_bytes = static_cast<int64_t>(kv_.k_page_bytes),
            .v_page_stride_bytes = static_cast<int64_t>(kv_.v_page_bytes),
            .aux_page_stride_bytes = static_cast<int64_t>(kv_.aux_page_bytes),
            .win_slot_stride_bytes = static_cast<int64_t>(kv_.win_slot_stride_bytes),
            .shape = kernels::attn::GqaShape{model_.q_heads, model_.kv_heads, model_.head_dim},
        };
        std::copy_n(kv_.k_ptrs.data(), state_->num_dsa, seal.k_cache);
        std::copy_n(kv_.v_ptrs.data(), state_->num_dsa, seal.v_cache);
        std::copy_n(kv_.aux_ptrs.data(), state_->num_dsa, seal.aux_cache);
        std::copy_n(kv_.k_win_ptrs.data(), state_->num_dsa, seal.k_win_base);
        std::copy_n(kv_.v_win_ptrs.data(), state_->num_dsa, seal.v_win_base);
        kernels::attn::gqa_seal_step_slots(seal, stream);
    }

    const float* const logits_for_logprobs =
        (head_path == HeadPath::dense_logits) ? state_->dev_batch_logits : nullptr;
    BatchResult res =
        sampler_.download_and_commit(effective_req, stream, logits_for_logprobs, model_.vocab_size);
    if (weights_->spill_moe != nullptr && state_->pending_spill_settle_rows > 0) {
        int total_acc = 0;
        for (int i = 0; i < req.active_slots; ++i) {
            if (i < static_cast<int>(res.slot_accepted_tokens.size())) {
                total_acc +=
                    std::max<int>(0, res.slot_accepted_tokens[static_cast<std::size_t>(i)]);
            }
        }
        weights_->spill_moe->settle_accepted(
            total_acc > 0 ? total_acc : state_->pending_spill_settle_rows);
        state_->pending_spill_settle_rows = 0;
    }
    res.was_graph_capture = was_capture;
    if (record_dflash_taps) {
        res.verified_taps_bf16_dev = reinterpret_cast<const uint16_t*>(state_->dev_taps);
        res.tap_row_stride_elems = num_taps_ * model_.hidden;
    } else if (req.record_taps && state_->dev_y_final != nullptr) {
        res.verified_taps_bf16_dev = reinterpret_cast<const uint16_t*>(state_->dev_y_final);
        res.tap_row_stride_elems = model_.hidden;
    }

    if (defer_gdp) {
        state_->pending_gdp.batch_active = true;
        state_->pending_gdp.batch_bucket_slots = capture_slots;
        for (int i = 0; i < capture_slots; ++i) {
            if (i < req.active_slots) {
                state_->pending_gdp.batch_slots[static_cast<std::size_t>(i)] =
                    req.slots[static_cast<std::size_t>(i)];
                const int32_t acc =
                    i < static_cast<int>(res.slot_accepted_tokens.size())
                        ? res.slot_accepted_tokens[static_cast<std::size_t>(i)]
                        : 0;
                state_->pending_gdp.batch_accepted[static_cast<std::size_t>(i)] = acc;
                if (i < static_cast<int>(res.slot_tree_commits.size()) &&
                    res.slot_tree_commits[static_cast<std::size_t>(i)].count > 0) {
                    state_->pending_gdp.batch_commits[static_cast<std::size_t>(i)] =
                        res.slot_tree_commits[static_cast<std::size_t>(i)];
                } else {
                    kernels::SlotTreeCommit lin{};
                    lin.count =
                        static_cast<int8_t>(std::clamp(acc, 0, k_nemochonk_max_tree_nodes));
                    for (int j = 0; j < static_cast<int>(lin.count); ++j) {
                        lin.path[j] = static_cast<int8_t>(j);
                    }
                    state_->pending_gdp.batch_commits[static_cast<std::size_t>(i)] = lin;
                }
            } else {
                state_->pending_gdp.batch_slots[static_cast<std::size_t>(i)] = {};
                state_->pending_gdp.batch_accepted[static_cast<std::size_t>(i)] = 0;
                state_->pending_gdp.batch_commits[static_cast<std::size_t>(i)] = {};
            }
        }
    }

    for (int i = 0; i < req.active_slots; ++i) {
        const SlotInput& si = req.slots[static_cast<std::size_t>(i)];
        if (si.slot_id < 0 || si.slot_id >= slots_.max_slots) continue;
        const int32_t acc =
            i < static_cast<int>(res.slot_accepted_tokens.size())
                ? res.slot_accepted_tokens[static_cast<std::size_t>(i)]
                : 0;
        if (acc > 0) {
            slots_.host_slot_pos[static_cast<std::size_t>(si.slot_id)] = si.seq_tokens + acc;
            if (si.slot_id == 0) state_->cur_pos = si.seq_tokens + acc;
        }
    }
    if (kv_.resident.is_active()) kv_.resident.poll_stats(stream);
    return res;
}

void Model::warm_batch_graphs(std::span<const int> slot_buckets,
                              std::span<const int> verify_row_buckets,
                              std::size_t vram_floor_bytes) {
    if (!graphs_enabled_ || layer_dump_cb_ || !state_->batch_pool_initialized) return;

    const bool fast = pruned_head_.ready;
    const bool taps = drafter_ && num_taps_ > 0 && state_->dev_taps;
    const Stream stream = stream_.get();
    const model::WarmGraphPlan plan{
        .graphs_enabled = graphs_enabled_,
        .pool_initialized = state_->batch_pool_initialized,
        .fast_head = fast,
        .record_taps = taps,
        .supports_batch_trees = false,
        .warm_second_slot_decode = false,
        .warm_topk_verify = true,
        .warm_dense_verify_when_slow = false,
        .use_extended_decode_flags = true,
        .max_slots = slots_.max_slots,
        .max_verify_rows = state_->batch_logits_rows,
        .max_decode_m = k_max_decode_m,
        .vram_floor_bytes = vram_floor_bytes,
        .seal_after_warm = true,
    };
    const bool warm_sparse_dsa =
        model_.indexer_budget > 0 && kv_.max_ctx > model_.indexer_budget;
    model::warm_runtime_graphs(*this, step_graphs_, plan, slot_buckets, verify_row_buckets, [&] {
        const auto warm_sparse_batch = [&](int slots, int rows, models::WarmHead head,
                                           bool rec_taps) {
            if (!warm_sparse_dsa || slots < 1 || slots > slots_.max_slots) return;
            const int seq_tokens = model_.indexer_budget;
            const int max_count = rows / slots + (rows % slots != 0 ? 1 : 0);
            const int shared_pages = seq_tokens / kv_.page_tokens;
            const int total_need = math::ceil_div(seq_tokens + max_count, kv_.page_tokens);
            const int tail_pages = std::max(1, total_need - shared_pages);
            if (shared_pages + slots * tail_pages > kv_.mapped_pages) return;
            if (seq_tokens + max_count > kv_.max_ctx) return;

            const auto clear = [&] {
                for (int i = 0; i < slots; ++i) reset_slot(i);
            };
            try {
                std::vector<SlotInput> inputs(static_cast<std::size_t>(slots));
                int offset = 0;
                for (int i = 0; i < slots; ++i) {
                    const int count = rows / slots + (i < rows % slots ? 1 : 0);
                    const int slot_pages_n = math::ceil_div(seq_tokens + count, kv_.page_tokens);
                    std::vector<int32_t> pages(static_cast<std::size_t>(slot_pages_n));
                    for (int p = 0; p < std::min(shared_pages, slot_pages_n); ++p) {
                        pages[static_cast<std::size_t>(p)] = p;
                    }
                    for (int p = shared_pages; p < slot_pages_n; ++p) {
                        pages[static_cast<std::size_t>(p)] =
                            shared_pages + i * tail_pages + (p - shared_pages);
                    }
                    reset_slot(i);
                    set_slot_pages(i, pages);
                    inputs[static_cast<std::size_t>(i)] = {
                        .slot_id = i,
                        .seq_tokens = seq_tokens,
                        .draft_tokens = count - 1,
                        .offset_rows = offset,
                    };
                    offset += count;
                }
                const bool masked = (head == models::WarmHead::masked);
                const int stride = masked ? math::ceil_div(model_.vocab_size, 32) : 0;
                std::vector<uint32_t> masks(
                    static_cast<std::size_t>(slots) * static_cast<std::size_t>(stride),
                    ~uint32_t{0});
                std::vector<SlotSampling> sampling(static_cast<std::size_t>(slots));
                const std::vector<int32_t> drafts(static_cast<std::size_t>(rows - slots), 0);
                for (int i = 0; i < slots; ++i) {
                    if (head == models::WarmHead::greedy || masked) {
                        sampling[static_cast<std::size_t>(i)].params.temperature = 0.0f;
                    }
                    if (head == models::WarmHead::topk) {
                        sampling[static_cast<std::size_t>(i)].params.top_k =
                            kernels::head::pruned::k_max_top_k;
                    }
                    sampling[static_cast<std::size_t>(i)].has_bitmask = masked;
                }
                const BatchResult result = step_batch({
                    .bucket_slots = slots,
                    .verify_bucket_rows = rows > slots ? rows : 0,
                    .active_slots = slots,
                    .total_rows = rows,
                    .slots = inputs,
                    .sampling = sampling,
                    .draft_token_ids = drafts,
                    .bitmasks_host = masked ? masks.data() : nullptr,
                    .bitmask_stride_words = stride,
                    .record_taps = rec_taps,
                    .allow_graph = true,
                });
                if (std::ranges::any_of(result.slot_errors,
                                        [](auto e) { return e != SlotError::none; })) {
                    throw std::runtime_error("invalid sparse decode result during graph warmup");
                }
            } catch (...) {
                clear();
                throw;
            }
            clear();
        };

        if (warm_sparse_dsa) {
            for (int slots : slot_buckets) {
                if (slots < 1 || slots > slots_.max_slots) continue;
                warm_sparse_batch(slots, slots, models::WarmHead::greedy, false);
                if (slots == 1) warm_sparse_batch(1, 1, models::WarmHead::masked, false);
                if (fast) {
                    warm_sparse_batch(slots, slots, models::WarmHead::dense, false);
                    warm_sparse_batch(slots, slots, models::WarmHead::topk, false);
                }
                if (taps) {
                    warm_sparse_batch(slots, slots, models::WarmHead::greedy, true);
                    if (fast) warm_sparse_batch(slots, slots, models::WarmHead::dense, true);
                }
                for (int rows : verify_row_buckets) {
                    if (rows <= slots || rows > state_->batch_logits_rows) continue;
                    if (rows > slots * k_max_decode_m) continue;
                    warm_sparse_batch(slots, rows, models::WarmHead::greedy, taps);
                    if (fast) {
                        warm_sparse_batch(slots, rows, models::WarmHead::topk, taps);
                        warm_sparse_batch(slots, rows, models::WarmHead::dense, taps);
                    }
                }
            }
        }

        const auto warm_solo = [&](int rows, HeadPath head_path, bool sparse_dsa, bool rec_taps) {
            if (rows < 1 || rows > kv_.max_ctx) return;
            const int pos = sparse_dsa ? model_.indexer_budget : 0;
            if (pos + rows > kv_.max_ctx) return;
            const int need_pages = math::ceil_div(pos + rows, kv_.page_tokens);
            if (need_pages > kv_.mapped_pages) return;
            uint8_t flags = k_step_paged_kv;
            if (sparse_dsa) flags |= k_step_sparse_dsa;
            if (edit_plan_.is_active()) flags |= k_step_has_edit;
            if (rows > 1) flags |= k_step_defer_gdp;
            if (rec_taps) flags |= k_step_record_taps;
            const model::StepKey key = make_step_key(
                rows, 1, static_cast<uint8_t>(head_path),
                static_cast<uint8_t>(rows > 1 ? model::StepKind::wide_verify
                                              : model::StepKind::linear_decode),
                flags);
            if (step_graphs_.contains(key)) return;
            const auto clear = [&] { reset_slot(0); };
            try {
                reset_slot(0);
                std::vector<int32_t> pages(static_cast<std::size_t>(need_pages));
                for (int p = 0; p < need_pages; ++p) pages[static_cast<std::size_t>(p)] = p;
                set_slot_pages(0, pages);
                const std::vector<int32_t> tokens(static_cast<std::size_t>(rows), 0);
                set_inputs(tokens, pos);
                stage_step_in(stream);
                if (weights_->embed_on_host) {
                    auto c = nn::Ctx::over(state_->decode_scratch.data(),
                                           state_->decode_scratch.capacity_bytes(), stream);
                    nn::Embedding{weights_->embed, nullptr, &paths(), model_.rms_norm_eps}
                        .forward_host(c, tokens, {state_->dev_embed_stage, rows, model_.hidden});
                }
                run_or_replay_step(key, [&](nn::Ctx& c) {
                    emit_step_body(c, key, rows, pos, state_->step_in_dev->pos,
                                   state_->step_in_dev->tokens,
                                   weights_->embed_on_host ? state_->dev_embed_stage : nullptr,
                                   nullptr, 1, false, rows > 1, slots_.dev_block_tables,
                                   slots_.max_pages_per_slot, state_->dev_logits,
                                   state_->dev_y_final, 0, rec_taps ? state_->dev_taps : nullptr,
                                   nullptr);
                });
            } catch (...) {
                clear();
                throw;
            }
            clear();
        };

        const auto warm_solo_for_row = [&](int rows, bool rec_taps) {
            warm_solo(rows, HeadPath::dense_logits, false, rec_taps);
            if (warm_sparse_dsa) warm_solo(rows, HeadPath::dense_logits, true, rec_taps);
            if (fast) {
                const HeadPath hp = select_head_path(HeadQuery{
                    .m = rows,
                    .top_k = 1,
                    .pruned_max_m = kernels::head::pruned::k_max_rows,
                    .pruned_max_k = kernels::head::pruned::k_max_top_k,
                    .has_pruned = true,
                });
                if (hp != HeadPath::dense_logits) {
                    warm_solo(rows, hp, false, rec_taps);
                    if (warm_sparse_dsa) warm_solo(rows, hp, true, rec_taps);
                }
            }
        };

        warm_solo_for_row(1, false);
        if (taps) warm_solo_for_row(1, true);
        if (!verify_row_buckets.empty()) {
            const int cap =
                std::min(kv_.max_ctx, *std::ranges::max_element(verify_row_buckets));
            for (int rows : verify_widths_) {
                if (rows <= 1 || rows > cap) continue;
                warm_solo_for_row(rows, false);
                if (taps) warm_solo_for_row(rows, true);
            }
        }
    });
}

}  // namespace seppia::models::nemochonk
