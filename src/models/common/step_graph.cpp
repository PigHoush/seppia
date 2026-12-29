#include "models/common/step_graph.h"

#include "models/common/model.h"

#include <algorithm>
#include <numeric>
#include <stdexcept>

namespace seppia::models {

SpillWindow::SpillWindow(SpillMoe* spill, Stream stream, int* pending_settle_rows)
    : spill_(spill),
      stream_(stream),
      pending_settle_rows_(pending_settle_rows),
      uncaught_on_enter_(std::uncaught_exceptions()) {
    if (spill_ == nullptr) return;
    if (pending_settle_rows_ != nullptr && *pending_settle_rows_ > 0) {
        spill_->settle_accepted(*pending_settle_rows_);
        *pending_settle_rows_ = 0;
    }
    spill_->start_window(stream_);
}

SpillWindow::~SpillWindow() noexcept {
    if (spill_ == nullptr || committed_) return;
    if (std::uncaught_exceptions() > uncaught_on_enter_) {
        try {
            spill_->recover(stream_);
        } catch (...) {
            spill_->abort();
        }
        return;
    }
    try {
        spill_->after_graph_launch(stream_);
    } catch (...) {
        spill_->abort();
    }
}

void SpillWindow::commit(int next_pending_settle_rows) {
    if (spill_ == nullptr || committed_) return;
    spill_->after_graph_launch(stream_);
    committed_ = true;
    if (pending_settle_rows_ != nullptr && next_pending_settle_rows > 0) {
        *pending_settle_rows_ = next_pending_settle_rows;
    }
}

}  // namespace seppia::models

namespace seppia::models::detail {

void record_step_io_event(cuda::Event& ev, Stream stream) {
    if (!ev) return;
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(stream, &cap_status));
    if (cap_status == cudaStreamCaptureStatusActive) {
        CUDA_CHECK(cudaEventRecordWithFlags(ev.get(), stream, cudaEventRecordExternal));
    } else {
        ev.record(stream);
    }
}

void wait_step_io_event(cuda::Event& ev, bool& in_flight) noexcept {
    if (!in_flight) return;
    if (ev) cuda::sync_stage(ev);
    in_flight = false;
}

void drain_step_io_event(cuda::Event& ev, bool& in_flight) noexcept {
    if (!in_flight) return;
    if (ev) cuda::drain_teardown(ev);
    in_flight = false;
}

void memcpy_step_io_async(void* dst, const void* src, std::size_t bytes, cudaMemcpyKind kind,
                          Stream stream) {
    CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, kind, stream));
}

}  // namespace seppia::models::detail

namespace seppia::models {

namespace {

template <class Fn>
void prepare_slots(Model& runtime, int first_slot, int slots, int rows, Fn&& dispatch) {
    const auto spec = runtime.batch_spec();
    if (first_slot < 0 || first_slot >= spec.max_slots || slots < 1 ||
        slots > std::min(spec.max_slots - first_slot, nn::k_max_active_slots) || rows < slots ||
        rows > nn::k_max_spec_verify_rows || spec.page_tokens < 1) {
        throw std::invalid_argument("invalid preparation batch");
    }
    std::vector<nn::SlotInput> inputs(slots);
    std::vector<int32_t> pages(rows);
    std::iota(pages.begin(), pages.end(), 0);
    const auto clear = [&] {
        cuda::sync_setup(runtime.stream());
        for (int i = 0; i < slots; ++i) {
            runtime.reset_slot(first_slot + i);
            runtime.set_slot_pages(first_slot + i, {});
        }
        cuda::sync_setup(runtime.stream());
    };
    try {
        int offset = 0;
        int page = 0;
        for (int i = 0; i < slots; ++i) {
            const int count = rows / slots + (i < rows % slots);
            const int need = math::ceil_div(count, spec.page_tokens);
            if (page + need > spec.mapped_kv_pages) {
                throw std::logic_error("preparation batch exceeds mapped KV pages");
            }
            runtime.reset_slot(first_slot + i);
            runtime.set_slot_pages(first_slot + i, std::span(pages).subspan(page, need));
            inputs[i] = {.slot_id = first_slot + i, .draft_tokens = count - 1, .offset_rows = offset};
            offset += count;
            page += need;
        }
        dispatch(inputs);
    } catch (...) {
        clear();
        throw;
    }
    clear();
}

nn::FastHeadMode to_fast_head_mode(nn::HeadSamplePath path) noexcept {
    switch (path) {
        case nn::HeadSamplePath::pruned_argmax: return nn::FastHeadMode::pruned_argmax;
        case nn::HeadSamplePath::pruned_topk: return nn::FastHeadMode::pruned_topk;
        case nn::HeadSamplePath::s8tc_q6k_topk: return nn::FastHeadMode::s8tc_q6k_topk;
        case nn::HeadSamplePath::exl3_gemv_topk: return nn::FastHeadMode::exl3_gemv_topk;
        case nn::HeadSamplePath::gemv_topk: return nn::FastHeadMode::gemv_topk;
        case nn::HeadSamplePath::dense_logits: return nn::FastHeadMode::pruned_argmax;
    }
    return nn::FastHeadMode::pruned_argmax;
}

}  // namespace

void prepare_solo(Model& runtime, int rows, FunctionRef<void(std::span<const int32_t>)> dispatch) {
    prepare_slots(runtime, 0, 1, rows, [&](const auto&) {
        const std::vector<int32_t> tokens(rows);
        dispatch(tokens);
    });
}

void prepare_batch(Model& runtime, WarmBatch batch) {
    const auto [slots, rows, head, record_taps, use_tree, allow_graph, first_slot] = batch;
    prepare_slots(runtime, first_slot, slots, rows, [&](std::span<const nn::SlotInput> inputs) {
        const bool masked = head == WarmHead::masked;
        const int stride = masked ? math::ceil_div(runtime.vocab_size(), 32) : 0;
        std::vector<uint32_t> masks(checked::mul(slots, stride), ~uint32_t{0});
        std::vector<kernels::TreeSpec> trees(use_tree ? slots : 0);
        std::vector<nn::SlotSampling> sampling(slots);
        const std::vector<int32_t> drafts(rows - slots);
        for (int i = 0; i < slots; ++i) {
            if (use_tree) trees[i] = kernels::make_linear_tree_spec(1 + inputs[i].draft_tokens);
            if (head == WarmHead::greedy || masked) sampling[i].params.temperature = 0.0f;
            if (head == WarmHead::topk) sampling[i].params.top_k = kernels::head::pruned::k_max_top_k;
            sampling[i].has_bitmask = masked;
        }
        const auto result = runtime.step_batch({
            .bucket_slots = slots,
            .verify_bucket_rows = rows > slots ? rows : 0,
            .active_slots = slots,
            .total_rows = rows,
            .slots = inputs,
            .sampling = sampling,
            .draft_token_ids = drafts,
            .slot_trees = trees,
            .bitmasks_host = masked ? masks.data() : nullptr,
            .bitmask_stride_words = stride,
            .record_taps = record_taps,
            .allow_graph = allow_graph,
        });
        if (std::ranges::any_of(result.slot_errors,
                                [](auto e) { return e != nn::SlotError::none; })) {
            throw std::runtime_error("invalid decode result during graph preparation");
        }
    });
}

void prepare_decode(Model& runtime, int slots, bool fast_head, bool record_taps,
                    int first_slot, bool warm_dense) {
    WarmBatch batch{.slots = slots, .rows = slots, .first_slot = first_slot};
    prepare_batch(runtime, batch);
    if (slots == 1 && first_slot == 0) {
        batch.head = WarmHead::masked;
        prepare_batch(runtime, batch);
    }
    if (fast_head) {
        if ((slots == 1 && first_slot == 0) || warm_dense) {
            batch.head = WarmHead::dense;
            prepare_batch(runtime, batch);
        }
        batch.head = WarmHead::topk;
        prepare_batch(runtime, batch);
    }
    if (record_taps) {
        batch.head = WarmHead::greedy;
        batch.record_taps = true;
        prepare_batch(runtime, batch);
        if (fast_head && warm_dense) {
            batch.head = WarmHead::dense;
            prepare_batch(runtime, batch);
        }
    }
}

void prepare_verify(Model& runtime, int slots, int rows, bool fast_head, bool record_taps,
                    bool use_tree, bool warm_dense) {
    prepare_batch(runtime, {slots, rows, WarmHead::greedy, record_taps});
    if (fast_head) {
        prepare_batch(runtime, {slots, rows, WarmHead::topk, record_taps});
        if (warm_dense) {
            prepare_batch(runtime, {slots, rows, WarmHead::dense, record_taps});
        }
    }
    if (use_tree) {
        prepare_batch(runtime, {slots, rows, WarmHead::greedy, record_taps, true});
        if (fast_head) prepare_batch(runtime, {slots, rows, WarmHead::topk, record_taps, true});
    }
}

void emit_lm_head(nn::Ctx& c, const nn::LmHead& head, nn::Tensor<__nv_bfloat16> final_h,
                  const LmHeadEmitArgs& args) {
    const int rows = final_h.rows;
    const int hidden = final_h.cols;
    const int vocab = head.vocab_size();
    const nn::Tensor<const __nv_bfloat16> x_const{final_h.data, rows, hidden};

    if (args.prefill_last) {
        auto sc = c.scope();
        auto last_h = c.alloc<__nv_bfloat16>(1, hidden);
        if (!c.is_measuring()) {
            kernels::norm::select_last_row_bf16(final_h.data, args.active_rows_dev, rows, hidden,
                                             last_h.data, c.stream);
        }
        head.forward(c, {last_h.data, 1, hidden}, {args.logits_dev, 1, vocab});
        return;
    }

    if (args.path == nn::HeadSamplePath::dense_logits) {
        head.forward(c, x_const, {args.logits_dev, rows, vocab});
        if (!c.is_measuring() && args.sampler != nullptr && args.batch_req != nullptr) {
            args.sampler->emit_apply_and_sample(args.logits_dev, vocab, *args.batch_req, c.stream,
                                                args.apply_logit_modifiers,
                                                args.batch_slot_trees_dev);
        }
        return;
    }

    auto sc = c.scope();
    const int top_k = std::max(1, args.top_k);
    const bool uses_pruned = args.path == nn::HeadSamplePath::pruned_argmax ||
                             args.path == nn::HeadSamplePath::pruned_topk;
    if (!c.is_measuring() && uses_pruned && rows > 1 && args.slots_dev != nullptr &&
        args.capture_slots > 0) {
        kernels::norm::zero_inactive_rows_bf16(final_h.data, args.slots_dev, args.capture_slots, rows,
                                            hidden, c.stream);
    }

    const kernels::head::pruned::Handle pruned_handle =
        args.pruned != nullptr ? args.pruned->handle() : kernels::head::pruned::Handle{};
    const bool is_batch = args.sampler != nullptr && args.batch_req != nullptr;

    std::int32_t* ids_dst = args.solo_ids_out;
    float* vals_dst = args.solo_vals_out;
    nn::Tensor<std::int32_t> batch_ids{};
    nn::Tensor<float> batch_vals{};
    if (is_batch) {
        batch_ids = c.alloc<std::int32_t>(rows, top_k);
        ids_dst = batch_ids.data;
        if (top_k > 1) {
            batch_vals = c.alloc<float>(rows, top_k);
            vals_dst = batch_vals.data;
        } else {
            vals_dst = nullptr;
        }
    }

    head.topk(c, x_const,
              nn::HeadTopkArgs{
                  .mode = to_fast_head_mode(args.path),
                  .top_k = top_k,
                  .ids_out = ids_dst,
                  .vals_out = vals_dst,
                  .pruned = args.pruned != nullptr ? &pruned_handle : nullptr,
                  .active_k_dev = args.active_k_dev,
                  .round_bf16_out = args.round_bf16_out,
              });

    if (!c.is_measuring() && is_batch) {
        if (top_k == 1) {
            args.sampler->emit_sample_argmax(ids_dst, *args.batch_req, c.stream,
                                             args.batch_slot_trees_dev);
        } else {
            args.sampler->emit_sample_topk(ids_dst, vals_dst, top_k, *args.batch_req, c.stream,
                                           args.batch_slot_trees_dev);
        }
    }
}

int ModelVerify::max_ctx_tokens() const noexcept { return model_.max_ctx_tokens(); }

void ModelVerify::sync_pending_draft_prompt() { model_.sync_pending_draft_prompt(); }

bool ModelVerify::prefill_forced(std::span<const int32_t> tokens, int start_pos, bool record_taps,
                                 CancelToken cancel, spec::Drafter& drafter,
                                 const float** last_logits_dev_out) {
    const std::vector<int32_t> slot0_pages_copy =
        slot0_pages_ != nullptr ? *slot0_pages_ : std::vector<int32_t>{};
    const PrefillOut pr = model_.prefill(
        PrefillRequest{
            .tokens = tokens,
            .start_pos = start_pos,
            .record_taps = record_taps,
            .cancel = cancel,
            .slot_id = 0,
            .page_ids = slot0_pages_copy,
            .total_seq_tokens = start_pos + static_cast<int>(tokens.size()),
            .wants_logits = last_logits_dev_out != nullptr,
        },
        &drafter);
    if (last_logits_dev_out != nullptr) *last_logits_dev_out = pr.last_logits_dev;
    return !pr.cancelled;
}

const float* ModelVerify::decode_logits(int32_t token, int pos) {
    return model_.decode_logits(token, pos);
}

float ModelVerify::settle_spill_accepted(int raw_acc_rows) {
    if (spill_moe_ == nullptr) return -1.0f;
    spill_moe_->settle_accepted(raw_acc_rows);
    if (pending_spill_settle_rows_ != nullptr) *pending_spill_settle_rows_ = 0;
    return spill_moe_->stats().miss_frac_ema;
}

}  // namespace seppia::models
