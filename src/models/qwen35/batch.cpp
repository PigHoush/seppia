#include "models/qwen35/internal.h"

#include "core/check.h"
#include "core/cuda_check.h"
#include "core/perf.h"
#include "kernels/common/tree_spec.h"
#include "models/common/head_policy.h"
#include "models/common/spec/draft_io.h"
#include "models/common/spec/round.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <vector>

namespace seppia::models::qwen35 {
namespace {

model::StepHeadKind head_kind_from_sampler(const SamplerGraphKey& sk) noexcept {
    if (sk.head_path == models::HeadPath::pruned_argmax) return model::StepHeadKind::pruned_argmax;
    if (sk.head_path == models::HeadPath::pruned_topk) return model::StepHeadKind::pruned_topk;
    if (sk.head_path == models::HeadPath::s8tc_q6k_topk ||
        sk.head_path == models::HeadPath::exl3_gemv_topk ||
        sk.head_path == models::HeadPath::gemv_topk) {
        return sk.pruned_top_k == 1 ? model::StepHeadKind::pruned_argmax
                                    : model::StepHeadKind::pruned_topk;
    }
    return model::StepHeadKind::dense_logits;
}

kernels::gdn::HeadMap first_gdn_head_map(const Weights& w) noexcept {
    for (const LayerWeights& lw : w.layers) {
        if (!lw.full_attn) return lw.gdn.head_map;
    }
    return kernels::gdn::HeadMap::grouped;
}

SlotSampling make_slot_sampling(const Sampling& s, uint64_t seed, uint64_t counter,
                                bool has_modifiers, bool has_bitmask) noexcept {
    SlotSampling out{};
    out.params = to_sampling_params(s);
    out.penalties = kernels::head::PenaltyParams{
        s.presence_penalty,
        s.frequency_penalty,
        s.repeat_penalty,
    };
    out.rng_seed = seed;
    out.rng_counter = counter;
    out.forced_token_id = -1;
    out.logprobs_top_k = 0;
    out.has_bitmask = has_bitmask;
    out.has_modifiers = has_modifiers;
    out.has_gumbel_coupling = (out.params.temperature > 0.0f);
    return out;
}

void record_slot_page_update(model::KvSlots& slots, int32_t slot_id, int32_t logical_page,
                             int32_t page_id) {
    auto& bt = slots.host_slot_pages[static_cast<std::size_t>(slot_id)];
    const auto idx = static_cast<std::size_t>(logical_page);
    if (bt.size() <= idx) bt.resize(idx + 1u, -1);
    bt[idx] = page_id;
}

}  // namespace

void Model::warm_batch_graphs(std::span<const int> slot_buckets,
                              std::span<const int> verify_row_buckets,
                              std::size_t vram_floor_bytes) {
    if (!graphs_enabled_ || !batch_pool_initialized_) return;

    const bool fast =
        pruned_head_.ready || kernels::dense::supports_s8tc_q6k_topk(weights_->lm_head, 1, 1);
    const bool taps = drafter_ && drafter_->has_taps();
    const bool trees =
        fast && batch_spec().supports_batch_trees && drafter_ && drafter_->supports_tree_mode();
    const Stream stream = stream_.get();
    const model::WarmGraphPlan plan{
        .graphs_enabled = graphs_enabled_,
        .pool_initialized = batch_pool_initialized_,
        .fast_head = fast,
        .record_taps = taps,
        .supports_batch_trees = trees,
        .warm_second_slot_decode = true,
        .warm_topk_verify = true,
        .use_extended_decode_flags = true,
        .max_slots = slots_.max_slots,
        .max_verify_rows = batch_logits_rows_,
        .max_decode_m = k_max_decode_m,
        .vram_floor_bytes = vram_floor_bytes,
        .seal_after_warm = true,
    };
    model::warm_runtime_graphs(*this, step_graphs_, plan, slot_buckets, verify_row_buckets, [&] {
        if (!fast) {
            for (int slots : slot_buckets) {
                if (slots < 1 || slots > slots_.max_slots) continue;
                models::prepare_batch(*this, {slots, slots, models::WarmHead::dense, taps});
            }
        }
        if (!drafter_ || std::ranges::find(slot_buckets, 1) == slot_buckets.end()) return;
        const int linear_limit =
            std::min({drafter_->max_tokens() + 1, k_max_decode_m, batch_logits_rows_});
        for (int rows = 2; rows <= linear_limit; ++rows) {
            if (std::ranges::find(verify_row_buckets, rows) == verify_row_buckets.end()) {
                models::prepare_verify(*this, 1, rows, fast, taps, false);
            }
        }
        if (weights_->embed_on_host || kv::is_sealed(kv_.format)) return;
        const int bucket_max =
            verify_row_buckets.empty()
                ? k_max_decode_m
                : std::max(k_max_decode_m, *std::ranges::max_element(verify_row_buckets));
        const int cap =
            std::min({batch_logits_rows_, gdn_stash_max_rows_, kv_.max_ctx, bucket_max});
        const auto solo = [&](int rows, model::StepKind mode, model::StepHeadKind head,
                              bool with_solo_tree) {
            if (rows > cap) return;
            uint8_t solo_flags = current_step_flags(true, can_overlap_draft_ctx_proj(rows));
            if (with_solo_tree) solo_flags |= k_step_flag_solo_tree;
            const model::StepKey key =
                make_step_key(static_cast<uint16_t>(rows), 1u, head, mode, solo_flags);
            prepare_solo(*this, rows, [&](std::span<const int32_t>) {
                step_io_.wait_in_consumed();
                StepInDev in{};
                in.active_rows = rows;
                in.cur_gdn_bank = pending_gdn_.cur_bank ^ 1;
                in.solo_args.top_k =
                    head == model::StepHeadKind::pruned_argmax ? 1 : k_graph_top_k;
                in.solo_args.top_p = 1.0f;
                std::ranges::fill(in.draft_src_idx, -1);
                *step_io_.in_host() = in;
                const auto proposal = kernels::make_linear_tree_spec(rows);
                if (with_solo_tree) {
                    CUDA_CHECK(cudaMemcpyAsync(dev_tree_spec_, &proposal, sizeof(proposal),
                                               cudaMemcpyHostToDevice, stream));
                }
                (void)run_step_graph(key, true, nullptr, nullptr);
                cuda::sync_setup(stream);
                step_io_.in_flight = false;
            });
        };
        const std::array<model::StepHeadKind, 2> fast_heads = {
            model::StepHeadKind::pruned_argmax, model::StepHeadKind::pruned_topk};
        const std::array<model::StepHeadKind, 1> dense_heads = {model::StepHeadKind::dense_logits};
        const std::span<const model::StepHeadKind> heads =
            fast ? std::span<const model::StepHeadKind>(fast_heads)
                 : std::span<const model::StepHeadKind>(dense_heads);
        for (model::StepHeadKind head : heads) {
            if (drafter_->supports_tree_mode()) {
                for (int rows : {k_evict_tree_m, k_max_decode_m}) {
                    if (head != model::StepHeadKind::dense_logits) {
                        solo(rows, model::StepKind::solo_drafter_mega, head, true);
                    }
                    solo(rows, model::StepKind::solo_verify_only, head, true);
                }
            } else {
                for (int rows = 2; rows <= linear_limit; ++rows) {
                    solo(rows, model::StepKind::solo_verify_only, head, false);
                }
            }
            for (int rows : {draft::DraftCostModel::k_cascade_bucket_rows, 32}) {
                solo(rows, model::StepKind::solo_verify_only, head, false);
            }
        }
    });
}

SlotSampleResult Model::sample_slot_logits(int32_t slot_id, const SlotSampling& sampling,
                                           const uint32_t* bitmask_host,
                                           int bitmask_stride_words) {
    SEPPIA_CHECK(batch_pool_initialized_, "qwen35::sample_slot_logits: pool not initialized");
    return model::sample_slot_logits(sampler_, slot_id, slots_.max_slots, dev_batch_logits_,
                                     batch_logits_rows_, dev_batch_logits_, model_.vocab_size,
                                     sampling, bitmask_host, bitmask_stride_words, stream_.get());
}

SlotSampleResult Model::sample_logits_row(int32_t slot_id, const float* logits_dev,
                                          int64_t logits_stride_elems, int row_idx,
                                          const SlotSampling& sampling,
                                          const uint32_t* bitmask_host,
                                          int bitmask_stride_words) {
    SEPPIA_CHECK(batch_pool_initialized_, "qwen35::sample_logits_row: pool not initialized");
    flush_pending_gdn_if_needed(stream_.get());
    step_io_.wait_in_consumed();
    return model::sample_logits_row(sampler_, slot_id, slots_.max_slots, logits_dev,
                                    dev_batch_logits_, logits_stride_elems, model_.vocab_size,
                                    row_idx, sampling, bitmask_host, bitmask_stride_words,
                                    stream_.get());
}

BatchResult Model::step_batch(const BatchRequest& req) {
    SEPPIA_CHECK(batch_pool_initialized_, "qwen35::step_batch: init_batch_pool not called");

    Stream stream = stream_.get();
    const bool is_solo_linear_t1 =
        (req.active_slots == 1 && !req.is_spec_verify() && !req.slots.empty() &&
         !req.sampling.empty() && req.slots[0].slot_id == 0 && req.slots[0].draft_tokens == 0 &&
         req.slots[0].offset_rows == 0);

    if (is_solo_linear_t1) {
        const SlotInput& slot0 = req.slots[0];
        if (pending_gdn_.solo_active || pending_gdn_.batch_active) {
            flush_pending_gdn_if_needed(stream);
        }
        step_io_.wait_in_consumed();

        if (slot0.new_page_id >= 0 && slot0.new_logical_page >= 0 &&
            slot0.new_logical_page < slots_.max_pages_per_slot) {
            record_slot_page_update(slots_, 0, slot0.new_logical_page, slot0.new_page_id);
            host_page_updates_[0] = slot0.new_page_id;
            CUDA_CHECK(cudaMemcpyAsync(dev_block_tables_ + slot0.new_logical_page,
                                       host_page_updates_, sizeof(int32_t), cudaMemcpyHostToDevice,
                                       stream));
        }

        StepInDev in{};
        in.tokens[0] = slot0.token_id;
        in.pos[0] = static_cast<int64_t>(slot0.seq_tokens);
        in.pos[1] = static_cast<int64_t>(slot0.seq_tokens) + rope_pos_delta_[0];
        in.cur_gdn_bank = pending_gdn_.cur_bank & 1;
        in.active_rows = 1;
        in.active_slots = 1;
        for (int i = 0; i < k_max_active_slots; ++i) in.draft_src_idx[i] = -1;
        *step_io_.in_host() = in;

        const std::array<int32_t, 1> tok_arr{slot0.token_id};
        stage_embed_if_host(tok_arr, stream);

        BatchRequest effective_req = req;
        effective_req.bucket_slots = 1;
        effective_req.verify_bucket_rows = 0;
        effective_req.total_rows = 1;

        const bool supports_s8tc = kernels::dense::supports_s8tc_q6k_topk(weights_->lm_head, 1, 1);
        const SamplerGraphKey sk =
            sampler_.select_graph_key(effective_req, pruned_head_.ready, supports_s8tc);
        const model::StepHeadKind head_kind = head_kind_from_sampler(sk);
        const model::StepKey key = make_step_key(1u, 1u, head_kind, model::StepKind::linear_decode,
                                                 current_step_flags(true));
        if (head_kind != model::StepHeadKind::pruned_argmax) {
            sampler_.stage_request(effective_req, stream);
        }

        const model::GraphCaptureResult replay = run_step_graph(
            key, effective_req.allow_graph, nullptr,
            head_kind == model::StepHeadKind::pruned_argmax ? nullptr : &effective_req);

        BatchResult result{};
        if (head_kind == model::StepHeadKind::pruned_argmax) {
            cuda::sync_download(stream);
            step_io_.in_flight = false;
            const int32_t tok = (req.sampling[0].forced_token_id >= 0)
                                    ? req.sampling[0].forced_token_id
                                    : step_io_.out_host()->argmax_tokens[0];
            const bool valid = (tok >= 0 && tok < model_.vocab_size);
            solo_linear_token_ = valid ? tok : 0;
            solo_linear_accepted_ = valid ? 1 : 0;
            solo_linear_error_ = valid ? SlotError::none : SlotError::invalid_logits;
            result.sampled_tokens = std::span<const int32_t>(&solo_linear_token_, 1);
            result.slot_accepted_tokens = std::span<const int32_t>(&solo_linear_accepted_, 1);
            result.slot_errors = std::span<const SlotError>(&solo_linear_error_, 1);
        } else {
            if (head_kind == model::StepHeadKind::pruned_topk) {
                sampler_.emit_sample_topk(dev_topk_ids_, dev_topk_vals_, k_graph_top_k,
                                          effective_req, stream);
            } else {
                sampler_.emit_apply_and_sample(dev_batch_logits_, model_.vocab_size, effective_req,
                                               stream, sk.has_modifiers);
            }
            const float* const lp_logits =
                (head_kind == model::StepHeadKind::dense_logits) ? dev_batch_logits_ : nullptr;
            result = sampler_.download_and_commit(effective_req, stream, lp_logits,
                                                  model_.vocab_size);
            step_io_.in_flight = false;
        }
        if (weights_->spill_moe != nullptr && pending_spill_settle_rows_ > 0) {
            weights_->spill_moe->settle_accepted(1);
            pending_spill_settle_rows_ = 0;
        }
        result.was_graph_capture = (replay.status == model::GraphReplay::captured);
        if (req.record_taps) {
            if (num_taps_ > 0 && dev_taps_ != nullptr) {
                result.verified_taps_bf16_dev = dev_taps_;
                result.tap_row_stride_elems = num_taps_ * model_.hidden;
            } else if (wants_final_h_ && dev_final_h_ != nullptr) {
                result.verified_taps_bf16_dev = reinterpret_cast<const uint16_t*>(dev_final_h_);
                result.tap_row_stride_elems = model_.hidden;
            }
        }
        return result;
    }

    const int req_rows =
        req.verify_bucket_rows > 0
            ? req.verify_bucket_rows
            : std::max({req.total_rows, req.active_slots, req.bucket_slots, 1});
    const uint8_t bucket_rows = step_row_bucket_for(req_rows);
    const int exec_rows = static_cast<int>(bucket_rows);
    const int capture_slots = std::min(
        exec_rows, models::pick_slot_bucket(std::max(1, req.active_slots), slots_.max_slots));
    SEPPIA_CHECK(req.active_slots >= 0 && req.active_slots <= capture_slots && capture_slots >= 1 &&
                     exec_rows <= batch_logits_rows_,
                 "qwen35::step_batch: bucket dimensions out of range");

    const bool use_batch_tree = req.has_batch_trees() && batch_spec().supports_batch_trees &&
                                dev_batch_trees_ != nullptr &&
                                capture_slots <= kernels::k_max_batch_tree_slots;
    BatchRequest effective_req = req;
    effective_req.bucket_slots = capture_slots;
    effective_req.verify_bucket_rows = req.is_spec_verify() ? exec_rows : 0;

    if (pending_gdn_.solo_active) flush_pending_gdn_if_needed(stream);
    if (pending_gdn_.batch_active) {
        bool can_fold = !(pending_gdn_.batch_has_trees && !use_batch_tree);
        for (int pi = 0; can_fold && pi < pending_gdn_.batch_bucket_slots; ++pi) {
            const int32_t slot_id =
                pending_gdn_.batch_slots[static_cast<std::size_t>(pi)].slot_id;
            const int32_t acc = pending_gdn_.batch_accepted[static_cast<std::size_t>(pi)];
            if (slot_id < 0 || acc <= 0) continue;
            if (use_batch_tree && acc > k_qwen35_max_tree_nodes) {
                can_fold = false;
                break;
            }
            bool found = false;
            for (int bi = 0; bi < req.active_slots; ++bi) {
                if (req.slots[static_cast<std::size_t>(bi)].slot_id == slot_id) {
                    found = true;
                    break;
                }
            }
            if (!found) can_fold = false;
        }
        if (can_fold && pending_gdn_.cur_bank == 1) {
            for (int bi = 0; can_fold && bi < req.active_slots; ++bi) {
                const int32_t slot_id = req.slots[static_cast<std::size_t>(bi)].slot_id;
                if (slot_id < 0) continue;
                bool was_present = false;
                for (int pi = 0; pi < pending_gdn_.batch_bucket_slots; ++pi) {
                    if (pending_gdn_.batch_slots[static_cast<std::size_t>(pi)].slot_id == slot_id) {
                        was_present = true;
                        break;
                    }
                }
                if (!was_present) can_fold = false;
            }
        }
        if (!can_fold) flush_pending_gdn_if_needed(stream);
    }

    const int next_gdn_bank = pending_gdn_.cur_bank ^ 1;
    step_io_.wait_in_consumed();

    for (int i = 0; i < req.active_slots; ++i) {
        const SlotInput& slot = req.slots[static_cast<std::size_t>(i)];
        if (slot.slot_id >= 0 && slot.slot_id < slots_.max_slots && slot.new_page_id >= 0 &&
            slot.new_logical_page >= 0 && slot.new_logical_page < slots_.max_pages_per_slot) {
            record_slot_page_update(slots_, slot.slot_id, slot.new_logical_page, slot.new_page_id);
            host_page_updates_[i] = slot.new_page_id;
            CUDA_CHECK(cudaMemcpyAsync(
                dev_block_tables_ +
                    static_cast<std::size_t>(slot.slot_id) * slots_.max_pages_per_slot +
                    slot.new_logical_page,
                host_page_updates_ + i, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        }
    }

    StepInDev in{};
    in.cur_gdn_bank = next_gdn_bank;
    in.active_rows = req.total_rows > 0 ? req.total_rows : exec_rows;
    in.active_slots = req.active_slots;
    if (use_batch_tree && req.dev_drafts.use_trees && req.dev_drafts.slot_trees_dev != nullptr) {
        in.dev_draft_slot_trees = req.dev_drafts.slot_trees_dev;
        for (int b = 0; b < k_max_active_slots; ++b) {
            in.draft_src_idx[b] = req.dev_drafts.slot_src_idx[static_cast<std::size_t>(b)];
        }
    } else if (!use_batch_tree && !weights_->embed_on_host &&
               req.dev_drafts.tokens_dev != nullptr && req.dev_drafts.stride_tokens > 0) {
        in.dev_draft_tokens = req.dev_drafts.tokens_dev;
        in.dev_draft_stride = req.dev_drafts.stride_tokens;
        for (int b = 0; b < k_max_active_slots; ++b) {
            in.draft_src_idx[b] = req.dev_drafts.slot_src_idx[static_cast<std::size_t>(b)];
        }
    } else {
        for (int b = 0; b < k_max_active_slots; ++b) in.draft_src_idx[b] = -1;
    }

    if (pending_gdn_.batch_active) {
        for (int pi = 0; pi < pending_gdn_.batch_bucket_slots; ++pi) {
            const auto piu = static_cast<std::size_t>(pi);
            const kernels::SlotInput& ps = pending_gdn_.batch_slots[piu];
            const int32_t acc = pending_gdn_.batch_accepted[piu];
            if (ps.slot_id >= 0 && ps.slot_id < k_max_active_slots && acc > 0) {
                in.prev_slot_offsets[ps.slot_id] = ps.offset_rows;
                in.prev_slot_accepted[ps.slot_id] = acc;
                if (pending_gdn_.batch_has_trees) {
                    in.prev_slot_commits[ps.slot_id] = pending_gdn_.batch_commits[piu];
                } else {
                    kernels::SlotTreeCommit lin{};
                    lin.count = static_cast<int8_t>(std::min(acc, k_qwen35_max_tree_nodes));
                    for (int j = 0; j < static_cast<int>(lin.count); ++j) {
                        lin.path[j] = static_cast<int8_t>(j);
                    }
                    in.prev_slot_commits[ps.slot_id] = lin;
                }
            }
        }
    }

    for (int slot_idx = 0; slot_idx < req.active_slots; ++slot_idx) {
        const SlotInput& slot = req.slots[static_cast<std::size_t>(slot_idx)];
        if (slot.slot_id >= 0 && slot.slot_id < k_max_active_slots) {
            in.slot_rope_deltas[slot.slot_id] =
                rope_pos_delta_[static_cast<std::size_t>(slot.slot_id)];
        }
        if (slot.slot_id < 0 || slot.offset_rows < 0 || slot.offset_rows >= exec_rows) continue;
        in.tokens[slot.offset_rows] = slot.token_id;
        const int draft_base = slot.offset_rows - slot_idx;
        if (use_batch_tree && slot_idx < static_cast<int>(req.slot_trees.size())) {
            const kernels::TreeSpec& ts = req.slot_trees[static_cast<std::size_t>(slot_idx)];
            const int n_nodes = std::min(ts.num_nodes, 1 + slot.draft_tokens);
            for (int j = 1; j < n_nodes && slot.offset_rows + j < exec_rows; ++j) {
                in.tokens[slot.offset_rows + j] = ts.tokens[j];
            }
        } else if (!req.draft_token_ids.empty()) {
            for (int j = 0; j < slot.draft_tokens && slot.offset_rows + 1 + j < exec_rows; ++j) {
                if (draft_base + j < static_cast<int>(req.draft_token_ids.size())) {
                    in.tokens[slot.offset_rows + 1 + j] =
                        req.draft_token_ids[static_cast<std::size_t>(draft_base + j)];
                }
            }
        }
    }
    *step_io_.in_host() = in;

    bool any_missing_dev_tree = false;
    if (use_batch_tree) {
        for (int s = 0; s < capture_slots; ++s) {
            if (in.draft_src_idx[s] < 0) {
                any_missing_dev_tree = true;
                break;
            }
        }
    }
    if (use_batch_tree &&
        (!req.slot_trees.empty() || !req.dev_drafts.use_trees || any_missing_dev_tree)) {
        for (int s = 0; s < capture_slots; ++s) {
            if (s < req.active_slots && s < static_cast<int>(req.slot_trees.size())) {
                kernels::TreeSpec ts = req.slot_trees[static_cast<std::size_t>(s)];
                ts.tokens[0] = req.slots[static_cast<std::size_t>(s)].token_id;
                host_batch_trees_[s] = ts;
            } else if (s < req.active_slots) {
                const SlotInput& slot = req.slots[static_cast<std::size_t>(s)];
                kernels::TreeSpec ts = kernels::make_linear_tree_spec(
                    std::min(1 + std::max(0, slot.draft_tokens), k_qwen35_max_tree_nodes));
                ts.tokens[0] = slot.token_id;
                const int draft_base = slot.offset_rows - s;
                for (int j = 1; j < ts.num_nodes; ++j) {
                    if (draft_base + j - 1 < static_cast<int>(req.draft_token_ids.size())) {
                        ts.tokens[j] =
                            req.draft_token_ids[static_cast<std::size_t>(draft_base + j - 1)];
                    }
                }
                host_batch_trees_[s] = ts;
            } else {
                host_batch_trees_[s] = kernels::make_linear_tree_spec(1);
            }
        }
        CUDA_CHECK(cudaMemcpyAsync(
            dev_batch_trees_, host_batch_trees_,
            static_cast<std::size_t>(capture_slots) * sizeof(kernels::TreeSpec),
            cudaMemcpyHostToDevice, stream));
    }

    stage_embed_if_host(std::span<const int32_t>(in.tokens, static_cast<std::size_t>(exec_rows)),
                        stream);
    sampler_.stage_request(effective_req, stream);

    const bool supports_s8tc =
        kernels::dense::supports_s8tc_q6k_topk(weights_->lm_head, exec_rows, 1);
    const SamplerGraphKey sk =
        sampler_.select_graph_key(effective_req, pruned_head_.ready, supports_s8tc);
    const model::StepHeadKind head_kind = head_kind_from_sampler(sk);
    const bool overlap_ctx_proj =
        req.record_taps && num_taps_ > 0 && can_overlap_draft_ctx_proj(exec_rows);
    uint8_t step_flags = current_step_flags(true, overlap_ctx_proj);
    if (use_batch_tree) step_flags |= k_step_flag_batch_tree;

    const model::StepKey key =
        make_step_key(bucket_rows, static_cast<uint16_t>(capture_slots), head_kind,
                      model::StepKind::batch_verify, step_flags);
    const BatchStepSlots bs{
        .slots_dev = sampler_.slot_inputs_dev(),
        .bucket_slots = capture_slots,
        .slot_trees_dev = use_batch_tree ? dev_batch_trees_ : nullptr,
        .slot_rope_deltas_dev = dev_step_in_->slot_rope_deltas,
    };

    const model::GraphCaptureResult replay =
        run_step_graph(key, effective_req.allow_graph, &bs, &effective_req);
    if (overlap_ctx_proj && drafter_ != nullptr && dev_taps_ != nullptr) {
        drafter_->note_context_preprojected(dev_taps_, exec_rows);
    }

    const float* const lp_logits =
        (head_kind == model::StepHeadKind::dense_logits) ? dev_batch_logits_ : nullptr;
    BatchResult result =
        sampler_.download_and_commit(effective_req, stream, lp_logits, model_.vocab_size);
    step_io_.in_flight = false;
    if (weights_->spill_moe != nullptr && pending_spill_settle_rows_ > 0) {
        weights_->spill_moe->settle_accepted(pending_spill_settle_rows_);
        pending_spill_settle_rows_ = 0;
    }
    result.was_graph_capture = (replay.status == model::GraphReplay::captured);
    if (req.record_taps) {
        if (num_taps_ > 0 && dev_taps_ != nullptr) {
            result.verified_taps_bf16_dev = dev_taps_;
            result.tap_row_stride_elems = num_taps_ * model_.hidden;
        } else if (wants_final_h_ && dev_final_h_ != nullptr) {
            result.verified_taps_bf16_dev = reinterpret_cast<const uint16_t*>(dev_final_h_);
            result.tap_row_stride_elems = model_.hidden;
        }
    }

    if (num_gdn_ > 0) {
        PendingGdnState next_pending{};
        next_pending.cur_bank = next_gdn_bank;
        next_pending.batch_has_trees = use_batch_tree;
        next_pending.batch_bucket_slots = capture_slots;
        next_pending.batch_active_count = req.active_slots;
        next_pending.head_map = first_gdn_head_map(*weights_);
        bool any_accepted = false;
        for (int b = 0; b < capture_slots; ++b) {
            const auto bu = static_cast<std::size_t>(b);
            if (b < req.active_slots) {
                next_pending.batch_slots[bu] = req.slots[bu];
                const int32_t acc = b < static_cast<int>(result.slot_accepted_tokens.size())
                                        ? result.slot_accepted_tokens[bu]
                                        : 0;
                next_pending.batch_accepted[bu] = acc;
                if (use_batch_tree && b < static_cast<int>(result.slot_tree_commits.size())) {
                    next_pending.batch_commits[bu] = result.slot_tree_commits[bu];
                } else {
                    kernels::SlotTreeCommit lin{};
                    lin.count = static_cast<int8_t>(std::min(acc, k_qwen35_max_tree_nodes));
                    for (int j = 0; j < static_cast<int>(lin.count); ++j) {
                        lin.path[j] = static_cast<int8_t>(j);
                    }
                    next_pending.batch_commits[bu] = lin;
                }
                if (next_pending.batch_slots[bu].slot_id >= 0 && acc > 0) any_accepted = true;
            } else {
                next_pending.batch_slots[bu] = SlotInput{};
                next_pending.batch_slots[bu].slot_id = -1;
            }
        }
        if (any_accepted) {
            next_pending.batch_active = true;
            pending_gdn_ = next_pending;
        } else {
            if (next_gdn_bank == 1) {
                const std::size_t conv_b = gdn_conv_elems(model_) * sizeof(float);
                for (int b = 0; b < req.active_slots; ++b) {
                    const int32_t slot_id = req.slots[static_cast<std::size_t>(b)].slot_id;
                    if (slot_id < 0) continue;
                    const std::size_t off =
                        static_cast<std::size_t>(slot_id) *
                        static_cast<std::size_t>(gdn_conv_slot_stride_elems_);
                    for (int g = 0; g < num_gdn_; ++g) {
                        const auto gi = static_cast<std::size_t>(g);
                        CUDA_CHECK(cudaMemcpyAsync(gdn_conv_[0][gi] + off, gdn_conv_[1][gi] + off,
                                                   conv_b, cudaMemcpyDeviceToDevice, stream));
                    }
                }
            }
            pending_gdn_ = {};
        }
    }
    return result;
}

std::vector<PrefillResult> Model::prefill_batch(std::span<const PrefillRequest> reqs,
                                                draft::Drafter* drafter) {
    if (reqs.empty()) return {};
    if (reqs.size() == 1) return {prefill(reqs[0], drafter)};
    if (weights_->spill_moe != nullptr) return models::Model::prefill_batch(reqs, drafter);
    ensure_pool_initialized();

    bool any_short_prompt = false;
    for (const PrefillRequest& req : reqs) {
        if (static_cast<int>(req.tokens.size()) <= 64) {
            any_short_prompt = true;
            break;
        }
    }
    if (any_short_prompt) {
        std::vector<PrefillResult> results;
        results.reserve(reqs.size());
        for (const PrefillRequest& req : reqs) results.push_back(prefill(req, drafter));
        return results;
    }

    const int eff_cap = batch_spec().packed_prefill_cap_tokens;
    const char* fallback_reason = eff_cap > 0 ? nullptr : "packed prefill pool not ready";
    int total_tokens = 0;
    for (const PrefillRequest& req : reqs) {
        if (fallback_reason != nullptr) break;
        if (!req.images.empty()) {
            fallback_reason = "multimodal request in batch";
        } else if (req.page_ids.empty()) {
            fallback_reason = "unpaged request in batch";
        } else if (req.cancel.is_requested()) {
            fallback_reason = "cancelled request in batch";
        } else if ((total_tokens += static_cast<int>(req.tokens.size())) > eff_cap) {
            fallback_reason = "packed token count exceeds chunk cap";
        }
    }
    if (fallback_reason != nullptr) {
        perf::state().note("packed_prefill_fallback", fallback_reason);
        return models::Model::prefill_batch(reqs, drafter);
    }

    flush_pending_gdn_if_needed(stream_.get());

    std::array<bool, k_max_active_slots> seen{};
    std::vector<int32_t> packed_tokens;
    packed_tokens.reserve(static_cast<std::size_t>(total_tokens));
    std::vector<PrefillSlotSlice> slices;
    slices.reserve(reqs.size());
    std::vector<PrefillResult> results(reqs.size());
    bool any_logits = false;
    bool any_taps = false;

    for (std::size_t i = 0; i < reqs.size(); ++i) {
        const PrefillRequest& req = reqs[i];
        const int n = static_cast<int>(req.tokens.size());
        SEPPIA_CHECK(n > 0 && req.slot_id >= 0 && req.slot_id < slots_.max_slots &&
                         !seen[static_cast<std::size_t>(req.slot_id)],
                     "qwen35::prefill_batch: invalid or duplicate slot_id");
        seen[static_cast<std::size_t>(req.slot_id)] = true;
        if (req.start_pos == 0) reset_slot(req.slot_id);
        set_slot_pages(req.slot_id, req.page_ids);
        const int32_t* bt = dev_block_tables_ +
                            static_cast<std::size_t>(req.slot_id) * slots_.max_pages_per_slot;
        slices.push_back(PrefillSlotSlice{
            .slot_id = req.slot_id,
            .offset = static_cast<int>(packed_tokens.size()),
            .tokens = n,
            .start_pos = req.start_pos,
            .block_table = bt,
        });
        packed_tokens.insert(packed_tokens.end(), req.tokens.begin(), req.tokens.end());
        any_logits = any_logits || req.wants_logits;
        any_taps = any_taps || req.record_taps;
        results[i] = PrefillResult{
            .last_logits_dev = req.wants_logits
                                   ? (dev_batch_logits_ +
                                      static_cast<std::size_t>(req.slot_id) * model_.vocab_size)
                                   : nullptr,
            .processed_tokens = n,
            .cancelled = false,
        };
    }

    draft::Drafter* const active_drafter = drafter;
    run_prefill_chunk(packed_tokens, slices, nullptr, {}, nullptr, any_logits, any_taps,
                      active_drafter);
    return results;
}

SpecStats Model::run_spec_decode(const float* first_logits_dev, int start_pos, int max_new_tokens,
                                 const Sampling& sampling, std::span<const int32_t> stop_ids,
                                 draft::Drafter& drafter,
                                 const std::function<bool(std::span<const int32_t>)>& on_tokens,
                                 CancelToken cancel, std::span<const int32_t> prompt_ids,
                                 const SpecRoundHook* hook) {
    ensure_pool_initialized();
    Stream stream = stream_.get();
    flush_pending_gdn_if_needed(stream);

    struct SpecExitGuard {
        Model* rt;
        ~SpecExitGuard() noexcept { rt->flush_pending_gdn_if_needed(rt->stream_.get()); }
    } exit_guard{this};

    SpecStats stats{};
    if (max_new_tokens <= 0) {
        stats.finish = FinishReason::length;
        return stats;
    }

    const bool has_mods = sampling.has_penalties() || !sampling.logit_bias.empty();
    set_slot_modifiers(0, sampling, prompt_ids);
    TokenConstraint* constraint = sampling.constraint.get();
    const uint64_t seed = resolve_seed(sampling.seed);
    uint64_t rng_counter = 0;
    uint64_t draft_seed = seed;
    auto next_draft_seed = [&]() noexcept { return draft_seed++; };

    const int bm_words = sampler_.bitmask_words();
    const int bm_stride = sampler_.bitmask_stride_words();
    if (constraint != nullptr &&
        host_spec_bitmask_.size() <
            static_cast<std::size_t>(k_max_decode_m) * static_cast<std::size_t>(bm_stride)) {
        host_spec_bitmask_.assign(
            static_cast<std::size_t>(k_max_decode_m) * static_cast<std::size_t>(bm_stride), 0u);
    }

    const bool mask0 = constraint != nullptr && constraint->is_active() &&
                       constraint->fill_bitmask(host_spec_bitmask_.data(), bm_words);
    const SlotSampling ss0 = make_slot_sampling(sampling, seed, rng_counter++, has_mods, mask0);
    const SlotSampleResult first_res = sampler_.sample_single_logits(
        0, first_logits_dev, model_.vocab_size, ss0, mask0 ? host_spec_bitmask_.data() : nullptr,
        bm_stride, stream);
    const int32_t anchor0 = first_res.token_id;
    validate_sampled_token(anchor0, model_.vocab_size);
    if (constraint != nullptr) {
        constraint->accept(anchor0);
        constraint->commit();
    }
    ++stats.generated_tokens;

    const bool go_init = !on_tokens || on_tokens(std::span<const int32_t>(&anchor0, 1));
    const bool hit_stop0 = is_stop_token(anchor0, stop_ids);
    const bool hit_len0 = stats.generated_tokens >= max_new_tokens;
    const bool hit_ctx0 = start_pos >= kv_.max_ctx;
    const bool hit_cancel0 = !go_init || cancel.is_requested();
    if (hit_stop0 || hit_len0 || hit_ctx0 || hit_cancel0) {
        stats.finish = finish_reason_of(hit_cancel0, hit_stop0, hit_len0, hit_ctx0);
        return stats;
    }

    int32_t anchor = anchor0;
    int pos = start_pos;
    const bool need_taps = drafter.has_taps();
    const bool need_dflash_taps = need_taps && num_taps_ > 0;
    const kernels::head::SamplingParams sp = to_sampling_params(sampling);
    const bool supports_fast_greedy =
        (pruned_head_.ready ||
         kernels::dense::supports_s8tc_q6k_topk(weights_->lm_head, k_max_decode_m, 1)) &&
        !has_mods && sp.temperature <= 0.0f;
    const bool supports_fast_topk =
        (pruned_head_.ready ||
         kernels::dense::supports_s8tc_q6k_topk(weights_->lm_head, k_max_decode_m, k_graph_top_k)) &&
        !has_mods && sp.temperature > 0.0f && sp.top_k >= 1 && sp.top_k <= k_graph_top_k;
    const bool supports_dense_tree =
        !has_mods && dev_batch_logits_ != nullptr && sampler_.head_workspace().scratch != nullptr;
    const int tree_top_k = (sp.temperature <= 0.0f) ? 1 : sp.top_k;
    const models::HeadQuery tree_head_query{
        .m = k_max_decode_m,
        .top_k = tree_top_k,
        .pruned_max_m = kernels::head::pruned::k_max_batch_rows,
        .pruned_max_k = k_graph_top_k,
        .has_pruned = pruned_head_.ready,
        .has_s8tc_q6k =
            kernels::dense::supports_s8tc_q6k_topk(weights_->lm_head, k_max_decode_m, tree_top_k),
    };
    const bool supports_tree_verify =
        drafter.supports_tree_mode() && !weights_->embed_on_host && !kv::is_sealed(kv_.format) &&
        !has_mods && dev_tree_spec_ != nullptr &&
        models::supports_graphed_tree_verify(tree_head_query, supports_dense_tree);
    const float tree_temp = (sp.temperature <= 0.0f) ? 1.25f : 1.60f;
    const TreeModeGuard tree_guard{drafter};
    bool tree_mode_enabled = false;
    auto sync_tree_mode = [&](bool want) noexcept {
        if (want == tree_mode_enabled) return;
        drafter.set_tree_config(draft::TreeConfig{
            .enabled = want,
            .target_nodes = want ? k_qwen35_max_tree_nodes : 0,
            .evict_nodes = want ? k_evict_tree_m : 0,
            .temp = want ? tree_temp : 0.0f,
            .depth_decay = 0.95f,
            .max_width = 4,
        });
        tree_mode_enabled = want;
    };
    sync_tree_mode(supports_tree_verify && !(constraint != nullptr && constraint->is_active()));

    drafter.set_sampling(sampling.top_k.value_or(0), sampling.top_p);
    bool tree_meta_queued = false;
    auto queue_tree_meta = [&](const draft::Proposal& p) {
        tree_meta_queued = false;
        if (supports_tree_verify && p.tree_meta_dev != nullptr && host_tree_meta_ != nullptr) {
            CUDA_CHECK(cudaMemcpyAsync(host_tree_meta_, p.tree_meta_dev,
                                       sizeof(draft::TreeDraftMeta), cudaMemcpyDeviceToHost,
                                       stream));
            tree_meta_queued = true;
        }
    };
    draft::Proposal prop =
        drafter.propose(anchor, pos, sampling.temperature, next_draft_seed(), stream);
    queue_tree_meta(prop);

    bool have_prev_tree_meta = false;
    draft::TreeDraftMeta prev_tree_meta{};
    float ema_exp_5 = 0.0f;
    float ema_exp_8 = 0.0f;
    float ema_depth7 = 0.0f;
    int high_accept_streak = 0;
    bool has_prev_sync_time = false;
    std::chrono::steady_clock::time_point prev_sync_end{};
    auto meta_evict_exp = [](const draft::TreeDraftMeta& m) noexcept {
        return m.probe_count > 0 ? m.probe_exp_tokens[0] : 0.0f;
    };
    auto meta_full_exp = [](const draft::TreeDraftMeta& m) noexcept {
        return (m.probe_count > 0 && m.probe_count <= draft::k_max_tree_probes)
                   ? m.probe_exp_tokens[m.probe_count - 1]
                   : 0.0f;
    };
    auto harvest_tree_meta_after_sync = [&]() noexcept {
        if (!tree_meta_queued || host_tree_meta_ == nullptr) return;
        const draft::TreeDraftMeta meta = *host_tree_meta_;
        tree_meta_queued = false;
        const float exp_evict = meta_evict_exp(meta);
        const float exp_full = meta_full_exp(meta);
        if (exp_evict <= 0.0f || exp_full <= 0.0f) return;
        prev_tree_meta = meta;
        if (!have_prev_tree_meta) {
            ema_exp_5 = exp_evict;
            ema_exp_8 = exp_full;
            ema_depth7 = meta.deep_prob;
            have_prev_tree_meta = true;
        } else {
            constexpr float k_meta_alpha = 0.35f;
            ema_exp_5 += k_meta_alpha * (exp_evict - ema_exp_5);
            ema_exp_8 += k_meta_alpha * (exp_full - ema_exp_8);
            ema_depth7 += k_meta_alpha * (meta.deep_prob - ema_depth7);
        }
    };
    const kernels::gdn::HeadMap gdn_hm = first_gdn_head_map(*weights_);
    const int max_wide_rows =
        kv::is_sealed(kv_.format)
            ? k_max_decode_m
            : std::min({gdn_stash_max_rows_, batch_logits_rows_,
                        kernels::head::pruned::k_max_batch_rows, k_max_step_rows});
    const uint16_t* const solo_taps_dev =
        need_dflash_taps
            ? dev_taps_
            : (wants_final_h_ ? reinterpret_cast<const uint16_t*>(dev_final_h_) : nullptr);

    std::array<int32_t, k_max_step_rows> committed{};
    while (stats.generated_tokens < max_new_tokens) {
        if (cancel.is_requested()) {
            stats.finish = FinishReason::cancelled;
            break;
        }
        if (pos >= kv_.max_ctx) {
            stats.finish = FinishReason::ctx_limit;
            break;
        }
        const int max_verify = std::min({k_max_decode_m, batch_logits_rows_, kv_.max_ctx - pos});
        if (hook != nullptr && hook->before_round && !hook->before_round(pos, max_wide_rows)) {
            stats.finish = FinishReason::cancelled;
            break;
        }

        const int remaining_ctx_tokens = kv_.max_ctx - pos;
        const int remaining_gen_tokens = max_new_tokens - stats.generated_tokens;
        const int round_pos = pos;

        constexpr int k_min_wide_draft_tokens = 15;
        const int budget_nodes = drafter.max_verify_nodes();
        const int cascade_cap =
            (budget_nodes > k_max_decode_m)
                ? std::min(budget_nodes, draft::DraftCostModel::k_cascade_bucket_rows)
                : 0;
        constexpr int k_cascade_bucket = draft::DraftCostModel::k_cascade_bucket_rows;
        const bool greedy_det = (sp.temperature <= 0.0f);
        int tree_m = k_max_decode_m;
        if (supports_tree_verify && prop.tree_spec_evict_dev != nullptr && have_prev_tree_meta) {
            tree_m = solo_draft_policy_.choose_solo_tree_rows(ema_exp_5, ema_exp_8, greedy_det);
        }
        const SoloConstraintGate pre_gate = eval_solo_constraint_gate(
            constraint, remaining_gen_tokens, tree_m, k_min_wide_draft_tokens, k_cascade_bucket);
        if (pre_gate.has_pending_forced) {
            const int take = std::min({static_cast<int>(constraint->pending_forced_tokens().size()),
                                       remaining_gen_tokens, remaining_ctx_tokens});
            if (take > 0) {
                const PendingForcedStep pf = take_pending_forced_tokens(
                    constraint, anchor, remaining_gen_tokens, remaining_ctx_tokens, stop_ids);
                const int forced_tokens = static_cast<int>(pf.emitted.size());
                const bool sample_post = !pf.hit_stop && forced_tokens < remaining_gen_tokens &&
                                         (round_pos + forced_tokens) < kv_.max_ctx;
                const int prefill_rows = sample_post ? (forced_tokens + 1) : forced_tokens;
                if (hook != nullptr && hook->before_round && prefill_rows > max_wide_rows &&
                    !hook->before_round(round_pos, prefill_rows)) {
                    stats.drafter_synced = false;
                    stats.finish = FinishReason::cancelled;
                    break;
                }
                flush_pending_gdn_if_needed(stream);
                if (hook == nullptr || !hook->before_round) {
                    ensure_unpaged_kv_pages(round_pos + prefill_rows);
                }
                std::vector<int32_t> pages_copy;
                if (batch_pool_initialized_ && !slots_.host_slot_pages.empty()) {
                    pages_copy = slots_.host_slot_pages[0];
                }
                std::vector<int32_t> prefill_toks;
                if (sample_post) {
                    prefill_toks.reserve(static_cast<std::size_t>(forced_tokens + 1));
                    prefill_toks.push_back(anchor);
                    prefill_toks.insert(prefill_toks.end(), pf.emitted.begin(), pf.emitted.end());
                }
                const PrefillResult pr = prefill(
                    PrefillRequest{.tokens = sample_post ? std::span<const int32_t>(prefill_toks)
                                                         : std::span<const int32_t>(pf.feed),
                                   .start_pos = round_pos,
                                   .record_taps = need_taps,
                                   .cancel = cancel,
                                   .slot_id = 0,
                                   .page_ids = pages_copy,
                                   .total_seq_tokens = round_pos + prefill_rows,
                                   .wants_logits = sample_post},
                    &drafter);
                if (pr.cancelled) {
                    stats.drafter_synced = false;
                    stats.finish = FinishReason::cancelled;
                    break;
                }
                sampler_.commit_slot_tokens(0, pf.emitted, stream);
                if (!sample_post) {
                    pos = round_pos + forced_tokens;
                    anchor = pf.emitted.back();
                    stats.generated_tokens += forced_tokens;
                    ++stats.rounds;
                    const bool hit_len_f = stats.generated_tokens >= max_new_tokens;
                    const bool hit_ctx_f = pos >= kv_.max_ctx;
                    const bool hit_cancel_f =
                        cancel.is_requested() || (on_tokens && !on_tokens(pf.emitted));
                    stats.drafter_synced = !hit_cancel_f;
                    stats.finish =
                        finish_reason_of(hit_cancel_f, pf.hit_stop, hit_len_f, hit_ctx_f);
                    break;
                }

                const bool mask_post =
                    constraint != nullptr && constraint->is_active() &&
                    constraint->fill_bitmask(host_spec_bitmask_.data(), bm_words);
                const SlotSampling ss_post =
                    make_slot_sampling(sampling, seed, rng_counter++, has_mods, mask_post);
                const SlotSampleResult post_res = sampler_.sample_single_logits(
                    0, pr.last_logits_dev, model_.vocab_size, ss_post,
                    mask_post ? host_spec_bitmask_.data() : nullptr, bm_stride, stream);
                const int32_t post_tok = post_res.token_id;
                validate_sampled_token(post_tok, model_.vocab_size);
                if (constraint != nullptr) {
                    constraint->accept(post_tok);
                    constraint->commit();
                }

                std::vector<int32_t> emitted;
                emitted.reserve(static_cast<std::size_t>(forced_tokens + 1));
                emitted.insert(emitted.end(), pf.emitted.begin(), pf.emitted.end());
                emitted.push_back(post_tok);

                pos = round_pos + forced_tokens + 1;
                anchor = post_tok;
                stats.generated_tokens += forced_tokens + 1;
                ++stats.rounds;
                const bool hit_stop_post = is_stop_token(post_tok, stop_ids);
                const bool hit_len_post = stats.generated_tokens >= max_new_tokens;
                const bool hit_ctx_post = pos >= kv_.max_ctx;
                const bool pre_cancel_post = cancel.is_requested();
                if (pre_cancel_post || hit_stop_post || hit_len_post || hit_ctx_post) {
                    const bool hit_cancel_post =
                        pre_cancel_post || (on_tokens && !on_tokens(emitted));
                    stats.drafter_synced = !hit_cancel_post;
                    stats.finish = finish_reason_of(hit_cancel_post, hit_stop_post, hit_len_post,
                                                    hit_ctx_post);
                    break;
                }
                if ((on_tokens && !on_tokens(emitted)) ||
                    (hook != nullptr && hook->after_round && !hook->after_round(pos, emitted))) {
                    stats.drafter_synced = false;
                    stats.finish = FinishReason::cancelled;
                    break;
                }
                sync_tree_mode(supports_tree_verify &&
                               !(constraint != nullptr && constraint->is_active()));
                prop =
                    drafter.propose(anchor, pos, sampling.temperature, next_draft_seed(), stream);
                queue_tree_meta(prop);
                high_accept_streak = 0;
                has_prev_sync_time = false;
                continue;
            }
        }
        const WideVerifyConfig wide_policy{
            .max_decode_m = k_max_decode_m,
            .min_wide_draft_tokens = k_min_wide_draft_tokens,
            .max_wide_draft_tokens = std::min(max_wide_rows - 1, k_max_step_rows - 1),
            .allow_sampled = supports_fast_topk || supports_dense_tree,
        };
        std::array<int32_t, k_max_step_rows> wide_draft{};
        const bool can_wide = pre_gate.allow_wide &&
                              (supports_fast_greedy || supports_fast_topk || supports_dense_tree) &&
                              !weights_->embed_on_host && !kv::is_sealed(kv_.format) &&
                              max_wide_rows > k_max_decode_m;
        const int wide_k =
            can_wide ? wide_policy.plan(drafter, wide_draft, max_wide_rows, remaining_ctx_tokens,
                                        pre_gate.rem_spec, sp.temperature, constraint)
                     : 0;
        const bool is_wide = (wide_k >= wide_policy.min_wide_draft_tokens);
        if (is_wide) {
            perf::state().record_wide_suffix(true);
        }
        bool is_cascade = false;
        int cascade_k = 0;
        bool tree_spec_staged = false;
        const bool base_tree_ok =
            !is_wide && supports_tree_verify && prop.tree_spec_dev != nullptr &&
            !pre_gate.constrain_round && !pre_gate.may_activate_mega &&
            remaining_ctx_tokens >= tree_m &&
            (pre_gate.rem_force < 0 || pre_gate.rem_force >= tree_m);
        const bool want_cascade_probe =
            base_tree_ok && cascade_cap >= 12 && pre_gate.allow_cascade &&
            !kv::is_sealed(kv_.format) && max_wide_rows >= cascade_cap &&
            remaining_ctx_tokens >= cascade_cap && prop.tree_meta_dev != nullptr &&
            host_tree_meta_ != nullptr && high_accept_streak >= 2 && have_prev_tree_meta &&
            prev_tree_meta.deep_prob >= 0.45f &&
            solo_draft_policy_.should_try_solo_cascade(ema_depth7, ema_exp_8, greedy_det);
        if (want_cascade_probe) {
            if (!tree_meta_queued) {
                CUDA_CHECK(cudaMemcpyAsync(host_tree_meta_, prop.tree_meta_dev,
                                           sizeof(draft::TreeDraftMeta), cudaMemcpyDeviceToHost,
                                           stream));
                tree_meta_queued = true;
            }
            cuda::sync_download(stream);
            harvest_tree_meta_after_sync();
            const draft::TreeDraftMeta& meta = prev_tree_meta;
            const float meta_full = meta_full_exp(meta);
            const int pass1_depth = meta.spine_len - 1;
            const bool can_cascade =
                meta.spine_len >= 6 && meta.spine_len <= k_max_decode_m &&
                solo_draft_policy_.should_try_solo_cascade(meta.deep_prob, meta_full, greedy_det);
            if (can_cascade) {
                const void* const src_spec =
                    (tree_m == k_evict_tree_m && prop.tree_spec_evict_dev != nullptr)
                        ? prop.tree_spec_evict_dev
                        : prop.tree_spec_dev;
                CUDA_CHECK(cudaMemcpyAsync(dev_tree_spec_, src_spec, sizeof(kernels::TreeSpec),
                                           cudaMemcpyDeviceToDevice, stream));
                tree_spec_staged = true;
                std::array<int32_t, k_max_decode_m> pass2_toks{};
                std::array<float, k_max_decode_m> pass2_confs{};
                const int k2 = drafter.cascade_draft_tokens(
                    meta.spine_tokens[pass1_depth], round_pos, pass1_depth, sp.temperature,
                    next_draft_seed(), pass2_toks, pass2_confs, stream);
                const int max_k2 = std::min({k2, cascade_cap - meta.spine_len,
                                             remaining_ctx_tokens - meta.spine_len,
                                             pre_gate.rem_spec - meta.spine_len});
                const int total_draft_k = pass1_depth + max_k2;
                if (max_k2 >= 2 && total_draft_k >= k_max_decode_m) {
                    constexpr float k_cascade_pass2_discount = 0.78f;
                    float cum_p2 = 1.0f;
                    float sum_p2 = 0.0f;
                    for (int i = 0; i < max_k2; ++i) {
                        cum_p2 *= k_cascade_pass2_discount *
                                  std::clamp(pass2_confs[static_cast<std::size_t>(i)], 0.0f, 1.0f);
                        sum_p2 += cum_p2;
                    }
                    const float base_spine_e = meta.exp_spine > 0.0f ? meta.exp_spine : meta_full;
                    const float exp_cascade = base_spine_e + meta.deep_prob * sum_p2;
                    if (solo_draft_policy_.should_commit_solo_cascade(
                            meta_full, exp_cascade, k_cascade_bucket, greedy_det)) {
                        is_cascade = true;
                        cascade_k = total_draft_k;
                        for (int i = 0; i < pass1_depth; ++i) {
                            wide_draft[static_cast<std::size_t>(i)] =
                                meta.spine_tokens[static_cast<std::size_t>(i + 1)];
                        }
                        for (int i = 0; i < max_k2; ++i) {
                            wide_draft[static_cast<std::size_t>(pass1_depth + i)] =
                                pass2_toks[static_cast<std::size_t>(i)];
                        }
                    }
                }
            }
        }
        const bool use_wide_verify = is_wide || is_cascade;
        const bool use_mega = base_tree_ok && !is_cascade;
        const int wide_proposed = is_wide ? wide_k : 0;
        if (hook == nullptr || !hook->before_round) {
            const int round_rows =
                use_mega ? tree_m
                         : (is_wide ? (wide_k + 1) : (is_cascade ? (cascade_k + 1) : max_verify));
            ensure_unpaged_kv_pages(round_pos + std::min(remaining_ctx_tokens, round_rows));
        }

        int raw_acc = 1;
        int round_draft_tokens = 0;
        bool used_solo_deferred = false;
        bool used_mega_topk_rng = false;
        bool tree_ctx_preproj = false;
        int ctx_preproj_rows = tree_m;
        kernels::TreeCommit round_gdn_commit{};
        const uint16_t* taps_dev = solo_taps_dev;

        if (use_mega) {
            round_draft_tokens = std::max(0, tree_m - 1);
            if (pending_gdn_.batch_active) flush_pending_gdn_if_needed(stream);
            const int next_gdn_bank = pending_gdn_.cur_bank ^ 1;
            step_io_.wait_in_consumed();

            StepInDev in{};
            in.pos[0] = static_cast<int64_t>(round_pos);
            in.pos[1] = static_cast<int64_t>(round_pos) + rope_pos_delta_[0];
            in.cur_gdn_bank = next_gdn_bank;
            in.active_rows = tree_m;
            in.active_slots = 1;
            for (int b = 0; b < k_max_active_slots; ++b) in.draft_src_idx[b] = -1;
            if (pending_gdn_.solo_active) {
                in.prev_tree_commit = pending_gdn_.solo_commit;
            }
            in.solo_args.verify_pos[0] = in.pos[0];
            in.solo_args.verify_pos[1] = in.pos[1];
            in.solo_args.commit_pos0 = static_cast<int64_t>(round_pos);
            in.solo_args.rng_seed = seed;
            in.solo_args.rng_counter = rng_counter;
            in.solo_args.temperature = sp.temperature;
            in.solo_args.top_p = sp.top_p;
            in.solo_args.min_p = sp.min_p;
            in.solo_args.softcap = sp.softcap;
            in.solo_args.top_k = sp.top_k;
            *step_io_.in_host() = in;

            if (!tree_spec_staged) {
                const void* const src_spec =
                    (tree_m == k_evict_tree_m && prop.tree_spec_evict_dev != nullptr)
                        ? prop.tree_spec_evict_dev
                        : prop.tree_spec_dev;
                CUDA_CHECK(cudaMemcpyAsync(dev_tree_spec_, src_spec, sizeof(kernels::TreeSpec),
                                           cudaMemcpyDeviceToDevice, stream));
            }

            const model::StepHeadKind tree_head =
                supports_fast_greedy ? model::StepHeadKind::pruned_argmax
                                     : (supports_fast_topk ? model::StepHeadKind::pruned_topk
                                                           : model::StepHeadKind::dense_logits);
            const bool run_mega_graph = (tree_head != model::StepHeadKind::dense_logits) &&
                                        remaining_gen_tokens >= tree_m &&
                                        remaining_ctx_tokens >= tree_m;
            tree_ctx_preproj = need_dflash_taps && can_overlap_draft_ctx_proj(tree_m);
            ctx_preproj_rows = tree_m;
            const uint8_t tree_flags = static_cast<uint8_t>(
                current_step_flags(true, tree_ctx_preproj) | k_step_flag_solo_tree);
            const model::StepKey key = make_step_key(
                static_cast<uint16_t>(tree_m), 1u, tree_head,
                run_mega_graph ? model::StepKind::solo_drafter_mega
                               : model::StepKind::solo_verify_only,
                tree_flags);
            const auto verify_t0 = std::chrono::steady_clock::now();
            const model::GraphCaptureResult replay =
                run_step_graph(key, graphs_enabled_, nullptr, nullptr);
            if (!run_mega_graph) {
                kernels::head::SamplerRng rng{seed, rng_counter};
                kernels::head::sample(dev_batch_logits_, tree_m, model_.vocab_size,
                                      model_.vocab_size, sp, rng, dev_step_out_->argmax_tokens,
                                      sampler_.head_workspace(), stream);
                rng_counter = rng.counter;
                kernels::head::verify_accept_tree_greedy(
                    dev_step_out_->argmax_tokens, dev_tree_spec_, &dev_step_out_->solo_out.accept,
                    &dev_step_out_->tree_commit, dev_step_out_->solo_out.emitted, stream);
                if (num_taps_ > 0 && dev_taps_ != nullptr) {
                    hybrid_ops::compact_rows_u16(dev_taps_, num_taps_ * model_.hidden,
                                                 &dev_step_out_->tree_commit, stream);
                }
                if (num_full_ > 0 && !kv::is_sealed(kv_.format)) {
                    const int n_full = num_full_;
                    kernels::attn::GqaCompactKv ckv{
                        .format = kv_.format,
                        .pos0 = 0,
                        .pos_dev = &dev_step_in_->solo_args.commit_pos0,
                        .layers = n_full,
                        .block_table = dev_block_tables_,
                        .max_pages = slots_.max_pages_per_slot,
                        .shape = kernels::attn::GqaShape{model_.q_heads, model_.kv_heads,
                                                         model_.head_dim},
                    };
                    std::copy_n(kv_.k_ptrs.data(), n_full, ckv.k_cache);
                    std::copy_n(kv_.v_ptrs.data(), n_full, ckv.v_cache);
                    std::copy_n(kv_.aux_ptrs.data(), n_full, ckv.aux_cache);
                    kernels::attn::gqa_compact_kv(ckv, &dev_step_out_->tree_commit, stream);
                }
                CUDA_CHECK(cudaMemcpyAsync(step_io_.out_host(), dev_step_out_, sizeof(StepOutDev),
                                           cudaMemcpyDeviceToHost, stream));
            }
            cuda::sync_download(stream);
            const auto sync_now = std::chrono::steady_clock::now();
            harvest_tree_meta_after_sync();
            if (replay.status == model::GraphReplay::hit) {
                const double verify_ms =
                    std::chrono::duration<double, std::milli>(sync_now - verify_t0).count();
                double round_ms = verify_ms;
                if (has_prev_sync_time) {
                    const double full_ms =
                        std::chrono::duration<double, std::milli>(sync_now - prev_sync_end).count();
                    if (full_ms >= verify_ms && full_ms <= verify_ms + 20.0) round_ms = full_ms;
                }
                solo_draft_policy_.observe_cost(tree_m, round_ms);
            }
            prev_sync_end = sync_now;
            has_prev_sync_time = true;
            step_io_.in_flight = false;

            const StepOutDev& out = *step_io_.out_host();
            const int accepted = std::clamp(out.solo_out.accept.accepted, 0, tree_m - 1);
            const int32_t next_tok = out.solo_out.accept.next;
            round_gdn_commit = out.tree_commit;
            raw_acc = accepted + 1;
            if (weights_->spill_moe != nullptr) {
                weights_->spill_moe->settle_accepted(raw_acc);
                pending_spill_settle_rows_ = 0;
                solo_draft_policy_.observe_spill_miss_rate(
                    weights_->spill_moe->stats().miss_frac_ema);
            }
            if (tree_head == model::StepHeadKind::pruned_topk) {
                rng_counter += static_cast<uint64_t>(raw_acc);
                used_mega_topk_rng = true;
            }
            for (int i = 0; i < accepted; ++i) {
                committed[static_cast<std::size_t>(i)] = out.solo_out.emitted[i];
            }
            committed[static_cast<std::size_t>(accepted)] = next_tok;

            pending_gdn_ = {};
            pending_gdn_.solo_active = (num_gdn_ > 0);
            pending_gdn_.cur_bank = next_gdn_bank;
            pending_gdn_.solo_commit = round_gdn_commit;
            pending_gdn_.head_map = gdn_hm;
            used_solo_deferred = true;
        } else if (use_wide_verify) {
            const int k_draft = is_wide ? wide_k : cascade_k;
            round_draft_tokens = std::max(0, k_draft);
            const int m = k_draft + 1;
            const uint8_t bucket_rows = step_row_bucket_for(m);
            const int exec_rows = static_cast<int>(bucket_rows);
            if (pending_gdn_.batch_active) flush_pending_gdn_if_needed(stream);
            const int next_gdn_bank = pending_gdn_.cur_bank ^ 1;
            step_io_.wait_in_consumed();

            StepInDev in{};
            in.tokens[0] = anchor;
            for (int i = 0; i < k_draft; ++i) {
                in.tokens[i + 1] = wide_draft[static_cast<std::size_t>(i)];
            }
            in.pos[0] = static_cast<int64_t>(round_pos);
            in.pos[1] = static_cast<int64_t>(round_pos) + rope_pos_delta_[0];
            in.cur_gdn_bank = next_gdn_bank;
            in.active_rows = m;
            in.active_slots = 1;
            for (int b = 0; b < k_max_active_slots; ++b) in.draft_src_idx[b] = -1;
            if (pending_gdn_.solo_active) {
                in.prev_tree_commit = pending_gdn_.solo_commit;
            }
            *step_io_.in_host() = in;

            tree_ctx_preproj = need_dflash_taps && can_overlap_draft_ctx_proj(exec_rows);
            ctx_preproj_rows = exec_rows;
            const model::StepHeadKind wide_head =
                supports_fast_greedy ? model::StepHeadKind::pruned_argmax
                                     : (supports_fast_topk ? model::StepHeadKind::pruned_topk
                                                           : model::StepHeadKind::dense_logits);
            const model::StepKey key = make_step_key(
                bucket_rows, 1u, wide_head, model::StepKind::solo_verify_only,
                current_step_flags(true, tree_ctx_preproj));
            const auto verify_t0 = std::chrono::steady_clock::now();
            const model::GraphCaptureResult replay =
                run_step_graph(key, graphs_enabled_, nullptr, nullptr);
            if (wide_head == model::StepHeadKind::pruned_topk) {
                kernels::head::SamplerRng rng{seed, rng_counter};
                kernels::head::sample_topk(dev_topk_ids_, dev_topk_vals_, m, k_graph_top_k, sp, rng,
                                           dev_step_out_->argmax_tokens, stream);
            } else if (wide_head == model::StepHeadKind::dense_logits) {
                kernels::head::SamplerRng rng{seed, rng_counter};
                kernels::head::sample(dev_batch_logits_, m, model_.vocab_size, model_.vocab_size,
                                      sp, rng, dev_step_out_->argmax_tokens,
                                      sampler_.head_workspace(), stream);
            }
            if (!supports_fast_greedy) {
                CUDA_CHECK(cudaMemcpyAsync(step_io_.out_host()->argmax_tokens,
                                           dev_step_out_->argmax_tokens,
                                           static_cast<std::size_t>(m) * sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, stream));
            }
            cuda::sync_download(stream);
            const auto sync_now = std::chrono::steady_clock::now();
            harvest_tree_meta_after_sync();
            if (replay.status == model::GraphReplay::hit) {
                const double verify_ms =
                    std::chrono::duration<double, std::milli>(sync_now - verify_t0).count();
                double round_ms = verify_ms;
                if (has_prev_sync_time) {
                    const double full_ms =
                        std::chrono::duration<double, std::milli>(sync_now - prev_sync_end).count();
                    if (full_ms >= verify_ms && full_ms <= verify_ms + 20.0) round_ms = full_ms;
                }
                solo_draft_policy_.observe_cost(exec_rows, round_ms);
            }
            prev_sync_end = sync_now;
            has_prev_sync_time = true;
            step_io_.in_flight = false;

            const StepOutDev& out = *step_io_.out_host();
            int accepted = 0;
            int32_t next_tok = out.argmax_tokens[0];
            (void)match_wide_slice(
                std::span<const int32_t>(out.argmax_tokens, static_cast<std::size_t>(m)),
                std::span<const int32_t>(in.tokens, static_cast<std::size_t>(m)), 0, accepted,
                next_tok);
            raw_acc = accepted + 1;
            if (weights_->spill_moe != nullptr) {
                weights_->spill_moe->settle_accepted(raw_acc);
                pending_spill_settle_rows_ = 0;
                solo_draft_policy_.observe_spill_miss_rate(
                    weights_->spill_moe->stats().miss_frac_ema);
            }
            if (!supports_fast_greedy) rng_counter += static_cast<uint64_t>(raw_acc);
            for (int i = 0; i < accepted; ++i) {
                committed[static_cast<std::size_t>(i)] = in.tokens[i + 1];
            }
            committed[static_cast<std::size_t>(accepted)] = next_tok;

            round_gdn_commit = {};
            round_gdn_commit.count = raw_acc;
            for (int i = 0; i < raw_acc; ++i) round_gdn_commit.path[i] = static_cast<int16_t>(i);
            pending_gdn_ = {};
            pending_gdn_.solo_active = (num_gdn_ > 0);
            pending_gdn_.cur_bank = next_gdn_bank;
            pending_gdn_.solo_commit = round_gdn_commit;
            pending_gdn_.head_map = gdn_hm;
            used_solo_deferred = true;
        } else {
            const bool force_single_step =
                constraint != nullptr &&
                (!constraint->pending_forced_tokens().empty() ||
                 (constraint->is_active() && kv::is_sealed(kv_.format)));
            const int max_k = force_single_step
                                  ? 0
                                  : std::min({prop.max_tokens, max_verify - 1,
                                              remaining_ctx_tokens - 1, pre_gate.rem_spec - 1});
            int k_draft =
                (prop.tree_spec_dev == nullptr && max_k > 0)
                    ? download_draft_tokens(prop, max_k, host_draft_count_, host_draft_tokens_,
                                            stream)
                    : 0;
            if (constraint != nullptr && k_draft > 0) {
                k_draft = clip_constrained_draft(
                    constraint,
                    std::span<const int32_t>(host_draft_tokens_, static_cast<std::size_t>(k_draft)));
            }

            const int m = k_draft + 1;
            round_draft_tokens = std::max(0, k_draft);
            const std::span<const int32_t> draft_span(host_draft_tokens_,
                                                      static_cast<std::size_t>(k_draft));
            const bool masked = constraint != nullptr && constraint->is_active() &&
                                constraint->fill_bitmask(host_spec_bitmask_.data(), bm_words);
            const bool use_solo_linear_verify =
                k_draft > 0 && supports_fast_greedy && !has_mods && !masked &&
                !weights_->embed_on_host && !kv::is_sealed(kv_.format) && m <= gdn_stash_max_rows_ &&
                m <= batch_logits_rows_;

            if (use_solo_linear_verify) {
                const uint8_t bucket_rows = step_row_bucket_for(m);
                const int exec_rows = static_cast<int>(bucket_rows);
                if (pending_gdn_.batch_active) flush_pending_gdn_if_needed(stream);
                const int next_gdn_bank = pending_gdn_.cur_bank ^ 1;
                step_io_.wait_in_consumed();

                StepInDev in{};
                in.tokens[0] = anchor;
                for (int i = 0; i < k_draft; ++i) in.tokens[i + 1] = host_draft_tokens_[i];
                in.pos[0] = static_cast<int64_t>(round_pos);
                in.pos[1] = static_cast<int64_t>(round_pos) + rope_pos_delta_[0];
                in.cur_gdn_bank = next_gdn_bank;
                in.active_rows = m;
                in.active_slots = 1;
                for (int b = 0; b < k_max_active_slots; ++b) in.draft_src_idx[b] = -1;
                if (pending_gdn_.solo_active) {
                    in.prev_tree_commit = pending_gdn_.solo_commit;
                }
                *step_io_.in_host() = in;

                tree_ctx_preproj = need_dflash_taps && can_overlap_draft_ctx_proj(exec_rows);
                ctx_preproj_rows = exec_rows;
                const model::StepKey key = make_step_key(
                    bucket_rows, 1u, model::StepHeadKind::pruned_argmax,
                    model::StepKind::solo_verify_only,
                    current_step_flags(true, tree_ctx_preproj));
                (void)run_step_graph(key, graphs_enabled_, nullptr, nullptr);
                cuda::sync_download(stream);
                harvest_tree_meta_after_sync();
                has_prev_sync_time = false;
                step_io_.in_flight = false;

                const StepOutDev& out = *step_io_.out_host();
                int accepted = 0;
                int32_t next_tok = out.argmax_tokens[0];
                (void)match_wide_slice(
                    std::span<const int32_t>(out.argmax_tokens, static_cast<std::size_t>(m)),
                    std::span<const int32_t>(in.tokens, static_cast<std::size_t>(m)), 0, accepted,
                    next_tok);
                raw_acc = accepted + 1;
                if (weights_->spill_moe != nullptr) {
                    weights_->spill_moe->settle_accepted(raw_acc);
                    pending_spill_settle_rows_ = 0;
                    solo_draft_policy_.observe_spill_miss_rate(
                        weights_->spill_moe->stats().miss_frac_ema);
                }
                for (int i = 0; i < accepted; ++i) {
                    committed[static_cast<std::size_t>(i)] = in.tokens[i + 1];
                }
                committed[static_cast<std::size_t>(accepted)] = next_tok;

                round_gdn_commit = {};
                round_gdn_commit.count = raw_acc;
                for (int i = 0; i < raw_acc; ++i) {
                    round_gdn_commit.path[i] = static_cast<int16_t>(i);
                }
                pending_gdn_ = {};
                pending_gdn_.solo_active = (num_gdn_ > 0);
                pending_gdn_.cur_bank = next_gdn_bank;
                pending_gdn_.solo_commit = round_gdn_commit;
                pending_gdn_.head_map = gdn_hm;
                used_solo_deferred = true;
            } else {
                const SlotInput slot{
                    .slot_id = 0,
                    .token_id = anchor,
                    .seq_tokens = pos,
                    .new_page_id = -1,
                    .new_logical_page = -1,
                    .draft_tokens = k_draft,
                    .offset_rows = 0,
                };
                const SlotSampling ss =
                    make_slot_sampling(sampling, seed, rng_counter, has_mods, masked);
                const BatchRequest breq{
                    .bucket_slots = 1,
                    .verify_bucket_rows = k_draft > 0 ? static_cast<int>(step_row_bucket_for(m)) : 0,
                    .active_slots = 1,
                    .total_rows = m,
                    .slots = std::span<const SlotInput>(&slot, 1),
                    .sampling = std::span<const SlotSampling>(&ss, 1),
                    .draft_token_ids = draft_span,
                    .bitmasks_host = masked ? host_spec_bitmask_.data() : nullptr,
                    .bitmask_stride_words = masked ? bm_stride : 0,
                    .record_taps = need_taps,
                    .allow_graph = graphs_enabled_,
                };
                const BatchResult br = step_batch(breq);
                harvest_tree_meta_after_sync();
                has_prev_sync_time = false;

                raw_acc = !br.slot_accepted_tokens.empty()
                              ? std::clamp(br.slot_accepted_tokens[0], 1, m)
                              : 1;
                rng_counter += static_cast<uint64_t>(raw_acc);
                for (int i = 0; i < raw_acc; ++i) {
                    committed[static_cast<std::size_t>(i)] =
                        br.sampled_tokens[static_cast<std::size_t>(i)];
                }
                taps_dev = br.verified_taps_bf16_dev;
            }
        }

        validate_sampled_tokens(
            std::span<const int32_t>(committed.data(), static_cast<std::size_t>(raw_acc)),
            model_.vocab_size);

        const SpecRoundCommit rc = commit_spec_round_tokens(
            std::span<const int32_t>(committed.data(), static_cast<std::size_t>(raw_acc)),
            remaining_gen_tokens, stop_ids, constraint, false);
        const int emit_n = rc.emit_tokens;
        const bool hit_stop = rc.hit_stop;
        const int round_len = rc.round_tokens;
        const int keep_round_acc = std::max(0, round_len - 1);
        stats.rounds += 1;
        stats.draft_tokens += round_draft_tokens;
        stats.accepted_tokens += keep_round_acc;
        stats.generated_tokens += emit_n;

        const std::span<const int32_t> emit_span(committed.data(), static_cast<std::size_t>(emit_n));
        const bool pre_cancel = cancel.is_requested();
        const bool hit_len = stats.generated_tokens >= max_new_tokens;
        const bool hit_ctx = (round_pos + emit_n) >= kv_.max_ctx;
        const bool pre_terminal = pre_cancel || hit_stop || hit_len || hit_ctx;
        const int keep_acc = pre_terminal ? std::max(0, emit_n - 1) : keep_round_acc;
        const int kept_tokens = pre_terminal ? (keep_acc + 1) : round_len;
        if (kept_tokens < raw_acc && sp.temperature > 0.0f) {
            if (used_mega_topk_rng ||
                (rc.constraint_truncated && (!used_solo_deferred || supports_fast_topk))) {
                rng_counter -= static_cast<uint64_t>(raw_acc - kept_tokens);
            }
        }
        pos = round_pos + keep_acc + 1;
        round_gdn_commit.count = keep_acc + 1;
        if (used_solo_deferred && pending_gdn_.solo_active) {
            pending_gdn_.solo_commit.count = keep_acc + 1;
        } else if (!used_solo_deferred && pending_gdn_.batch_active) {
            pending_gdn_.batch_accepted[0] = keep_acc + 1;
            pending_gdn_.batch_commits[0].count =
                static_cast<int8_t>(std::min(keep_acc + 1, k_qwen35_max_tree_nodes));
        }
        if (wide_proposed > 0) drafter.on_wide_round(wide_proposed, keep_round_acc);
        high_accept_streak = (keep_round_acc >= 6) ? (high_accept_streak + 1) : 0;

        if (pre_terminal) {
            flush_pending_gdn_if_needed(stream);
            if (tree_ctx_preproj && taps_dev != nullptr) {
                drafter.note_context_preprojected(
                    taps_dev, ctx_preproj_rows,
                    std::span<const int16_t>(round_gdn_commit.path,
                                             static_cast<std::size_t>(keep_acc + 1)));
            }
            drafter.finish_round(
                std::span<const int32_t>(committed.data(), static_cast<std::size_t>(keep_acc)),
                nullptr, taps_dev, round_pos + 1, stream);
            const bool hit_cancel =
                pre_cancel || (on_tokens && !emit_span.empty() && !on_tokens(emit_span));
            stats.finish = finish_reason_of(hit_cancel, hit_stop, hit_len, hit_ctx);
            break;
        }

        anchor = committed[static_cast<std::size_t>(round_len - 1)];
        sync_tree_mode(supports_tree_verify &&
                       !(constraint != nullptr && constraint->is_active()));
        if (tree_ctx_preproj && taps_dev != nullptr) {
            drafter.note_context_preprojected(
                taps_dev, ctx_preproj_rows,
                std::span<const int16_t>(round_gdn_commit.path,
                                         static_cast<std::size_t>(round_len)));
        }
        prop = drafter.advance(
            std::span<const int32_t>(committed.data(), static_cast<std::size_t>(round_len)),
            nullptr, taps_dev, round_pos + 1, sampling.temperature, next_draft_seed(), stream);
        queue_tree_meta(prop);

        if ((on_tokens && !on_tokens(emit_span)) ||
            (hook != nullptr && hook->after_round && !hook->after_round(pos, emit_span))) {
            stats.drafter_synced = false;
            stats.finish = FinishReason::cancelled;
            break;
        }
    }
    return stats;
}

}  // namespace seppia::models::qwen35
