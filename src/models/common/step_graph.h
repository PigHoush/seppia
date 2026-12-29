#pragma once

#include "core/perf.h"
#include "cuda/buffer.h"
#include "cuda/check.h"
#include "cuda/graph_cache.h"
#include "cuda/stream.h"
#include "kernels/common/tree_spec.h"
#include "kernels/control/spec.h"
#include "kernels/dense/dense.h"
#include "kernels/norm/norm.h"
#include "models/common/kv_resident.h"
#include "models/common/spill_moe.h"
#include "nn/dispatch.h"
#include "nn/head.h"
#include "nn/pruned_head.h"
#include "nn/sampler.h"
#include "nn/step_graph_cache.h"
#include "seppia/function_ref.h"
#include "spec/verify.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <exception>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

namespace seppia::models {

class Model;

enum class WarmHead { greedy, dense, topk, masked };

struct WarmBatch {
    int slots;
    int rows;
    WarmHead head = WarmHead::greedy;
    bool record_taps = false;
    bool use_tree = false;
    bool allow_graph = true;
    int first_slot = 0;
};

void prepare_batch(Model& runtime, WarmBatch batch);
void prepare_decode(Model& runtime, int slots, bool fast_head, bool record_taps,
                    int first_slot = 0, bool warm_dense = false);
void prepare_verify(Model& runtime, int slots, int rows, bool fast_head, bool record_taps,
                    bool use_tree, bool warm_dense = false);
void prepare_solo(Model& runtime, int rows, FunctionRef<void(std::span<const int32_t>)> dispatch);

class SpillWindow {
  public:
    SpillWindow(SpillMoe* spill, Stream stream, int* pending_settle_rows = nullptr);
    ~SpillWindow() noexcept;
    SpillWindow(const SpillWindow&) = delete;
    SpillWindow& operator=(const SpillWindow&) = delete;

    void commit(int next_pending_settle_rows = 0);

  private:
    SpillMoe* spill_ = nullptr;
    Stream stream_ = nullptr;
    int* pending_settle_rows_ = nullptr;
    int uncaught_on_enter_ = 0;
    bool committed_ = false;
};

namespace detail {

void record_step_io_event(cuda::Event& ev, Stream stream);
void wait_step_io_event(cuda::Event& ev, bool& in_flight) noexcept;
void drain_step_io_event(cuda::Event& ev, bool& in_flight) noexcept;
void memcpy_step_io_async(void* dst, const void* src, std::size_t bytes, cudaMemcpyKind kind,
                          Stream stream);

}  // namespace detail

template <class In, class Out>
struct StepIo {
    static_assert(std::is_trivially_copyable_v<In>);
    static_assert(std::is_trivially_copyable_v<Out>);

    struct HostBlock {
        In in{};
        Out out{};
    };
    static_assert(std::is_trivially_copyable_v<HostBlock>);

    cuda::MappedHost mapped;
    std::vector<std::byte> pageable;
    HostBlock* host_block = nullptr;
    HostBlock* mapped_dev_block = nullptr;
    cuda::Event ev_in_consumed;
    cuda::Event ev_out_done;
    bool is_mapped = false;
    bool in_flight = false;
    bool out_in_flight = false;

    StepIo() = default;
    ~StepIo() noexcept {
        detail::drain_step_io_event(ev_in_consumed, in_flight);
        detail::drain_step_io_event(ev_out_done, out_in_flight);
    }
    StepIo(const StepIo&) = delete;
    StepIo& operator=(const StepIo&) = delete;
    StepIo(StepIo&& other) noexcept
        : mapped(std::move(other.mapped)),
          pageable(std::move(other.pageable)),
          host_block(std::exchange(other.host_block, nullptr)),
          mapped_dev_block(std::exchange(other.mapped_dev_block, nullptr)),
          ev_in_consumed(std::move(other.ev_in_consumed)),
          ev_out_done(std::move(other.ev_out_done)),
          is_mapped(std::exchange(other.is_mapped, false)),
          in_flight(std::exchange(other.in_flight, false)),
          out_in_flight(std::exchange(other.out_in_flight, false)) {}
    StepIo& operator=(StepIo&& other) noexcept {
        if (this == &other) return *this;
        detail::drain_step_io_event(ev_in_consumed, in_flight);
        detail::drain_step_io_event(ev_out_done, out_in_flight);
        mapped = std::move(other.mapped);
        pageable = std::move(other.pageable);
        host_block = std::exchange(other.host_block, nullptr);
        mapped_dev_block = std::exchange(other.mapped_dev_block, nullptr);
        ev_in_consumed = std::move(other.ev_in_consumed);
        ev_out_done = std::move(other.ev_out_done);
        is_mapped = std::exchange(other.is_mapped, false);
        in_flight = std::exchange(other.in_flight, false);
        out_in_flight = std::exchange(other.out_in_flight, false);
        return *this;
    }

    void allocate(bool force_fallback = false,
                  const char* fallback_note = "StepIn/StepOut fell back to pageable host memory") {
        detail::drain_step_io_event(ev_in_consumed, in_flight);
        detail::drain_step_io_event(ev_out_done, out_in_flight);
        mapped.reset();
        pageable.clear();
        host_block = nullptr;
        mapped_dev_block = nullptr;
        is_mapped = false;
        if (!ev_in_consumed) ev_in_consumed = cuda::Event::create();
        if (!ev_out_done) ev_out_done = cuda::Event::create();
        if (!force_fallback) {
            if (auto m = cuda::try_map(sizeof(HostBlock))) {
                mapped = std::move(*m);
                host_block = static_cast<HostBlock*>(mapped.data());
                mapped_dev_block = static_cast<HostBlock*>(mapped.device_ptr());
                *host_block = {};
                is_mapped = (host_block != nullptr && mapped_dev_block != nullptr);
                if (is_mapped) return;
                mapped.reset();
                host_block = nullptr;
                mapped_dev_block = nullptr;
            }
        }
        perf::state().note("mapped_io_fallback", fallback_note);
        pageable.assign(sizeof(HostBlock), std::byte{0});
        host_block = reinterpret_cast<HostBlock*>(pageable.data());
    }

    void wait_in_consumed() noexcept { detail::wait_step_io_event(ev_in_consumed, in_flight); }

    void stage_in(In* in_dev, Stream stream) {
        if (!is_mapped && in_dev != nullptr && in_host() != nullptr) {
            detail::memcpy_step_io_async(in_dev, in_host(), sizeof(In), cudaMemcpyHostToDevice,
                                         stream);
            ev_in_consumed.record(stream);
            in_flight = true;
        }
    }

    void emit_mapped_in(In* in_dev, Stream stream) {
        if (is_mapped && in_dev != nullptr && in_mapped_dev() != nullptr) {
            detail::memcpy_step_io_async(in_dev, in_mapped_dev(), sizeof(In), cudaMemcpyDefault,
                                         stream);
            detail::record_step_io_event(ev_in_consumed, stream);
            in_flight = true;
        }
    }

    void emit_mapped_out(const Out* out_dev, Stream stream) {
        if (is_mapped && out_dev != nullptr && out_mapped_dev() != nullptr) {
            detail::memcpy_step_io_async(out_mapped_dev(), out_dev, sizeof(Out), cudaMemcpyDefault,
                                         stream);
            detail::record_step_io_event(ev_out_done, stream);
            out_in_flight = true;
        }
    }

    void stage_out(const Out* out_dev, Stream stream) {
        if (!is_mapped && out_dev != nullptr && out_host() != nullptr) {
            detail::memcpy_step_io_async(out_host(), out_dev, sizeof(Out), cudaMemcpyDeviceToHost,
                                         stream);
            ev_out_done.record(stream);
            out_in_flight = true;
            return;
        }
        if (is_mapped) {
            in_flight = true;
            if (out_dev != nullptr) out_in_flight = true;
        }
    }

    In* in_host() noexcept { return host_block ? &host_block->in : nullptr; }
    Out* out_host() noexcept { return host_block ? &host_block->out : nullptr; }
    const In* in_host() const noexcept { return host_block ? &host_block->in : nullptr; }
    const Out* out_host() const noexcept { return host_block ? &host_block->out : nullptr; }
    const In* in_mapped_dev() const noexcept {
        return mapped_dev_block ? &mapped_dev_block->in : nullptr;
    }
    Out* out_mapped_dev() noexcept {
        return mapped_dev_block ? &mapped_dev_block->out : nullptr;
    }
    const Out* out_mapped_dev() const noexcept {
        return mapped_dev_block ? &mapped_dev_block->out : nullptr;
    }
};

struct StepRunConfig {
    Stream stream = nullptr;
    bool allow_graph = true;
    bool graphs_enabled = true;
    bool is_spec_metric = false;
    bool is_mega_graph = false;
    bool is_batch_tree = false;
    void* q8_workspace = nullptr;
    std::size_t q8_workspace_bytes = 0;
    KvResident* kv_resident = nullptr;
    SpillMoe* spill_moe = nullptr;
    int* pending_spill_settle_rows = nullptr;
    int next_spill_settle_rows = 0;
    const char* fallback_note_tag = "decode_graph_fallback";
    const char* fallback_reason = "capture_fallback";
};

namespace detail {

template <class Cache, class Key, class EmitFn>
cuda::GraphOutcome dispatch_step_graph(Cache& cache, const Key& key, const StepRunConfig& cfg,
                                       EmitFn&& emit_body) {
    auto& metric = cfg.is_spec_metric ? perf::state().spec_graph() : perf::state().decode_graph();
    cuda::GraphOutcome replay{};
    if (cfg.allow_graph && cfg.graphs_enabled) {
        replay = capture_or_replay(cache, key, cfg.stream, emit_body);
        const bool is_fallback = (replay.status == cuda::GraphReplay::fallback);
        const char* const fb_reason = replay.error ? replay.error : cfg.fallback_reason;
        if (is_fallback) {
            perf::state().note(cfg.fallback_note_tag, fb_reason);
            emit_body();
        }
        cuda::record_graph_outcome(metric, replay, fb_reason);
        if (cfg.is_mega_graph) {
            perf::state().record_mega_graph(!is_fallback, is_fallback ? fb_reason : nullptr,
                                            is_fallback);
        }
        if (cfg.is_batch_tree) {
            perf::state().record_batch_tree(!is_fallback, is_fallback ? fb_reason : nullptr,
                                            is_fallback);
        }
    } else {
        if (!cfg.graphs_enabled) metric.hit(false, "disabled by config", false);
        const char* const off_reason = cfg.graphs_enabled ? "eager" : "disabled by config";
        if (cfg.is_mega_graph) perf::state().record_mega_graph(false, off_reason, false);
        if (cfg.is_batch_tree) perf::state().record_batch_tree(false, off_reason, false);
        emit_body();
    }
    return replay;
}

}  // namespace detail

template <class Cache, class Key, class EmitFn>
cuda::GraphOutcome run_step_graph(Cache& cache, const Key& key, const StepRunConfig& cfg,
                                  EmitFn&& emit_body) {
    if (cfg.kv_resident != nullptr && cfg.kv_resident->is_active()) {
        cfg.kv_resident->wait_d2h_on_compute(cfg.stream);
    }
    SpillWindow spill_window(cfg.spill_moe, cfg.stream, cfg.pending_spill_settle_rows);
    const cuda::GraphOutcome replay =
        detail::dispatch_step_graph(cache, key, cfg, std::forward<EmitFn>(emit_body));
    spill_window.commit(cfg.next_spill_settle_rows);
    return replay;
}

template <class In, class Out, class Cache, class Key, class EmitFn>
cuda::GraphOutcome run_step_graph(Cache& cache, const Key& key, const StepRunConfig& cfg,
                                  StepIo<In, Out>& step_io, In* in_dev, const Out* out_dev,
                                  EmitFn&& emit_body) {
    if (cfg.kv_resident != nullptr && cfg.kv_resident->is_active()) {
        cfg.kv_resident->wait_d2h_on_compute(cfg.stream);
    }
    SpillWindow spill_window(cfg.spill_moe, cfg.stream, cfg.pending_spill_settle_rows);
    step_io.stage_in(in_dev, cfg.stream);
    const cuda::GraphOutcome replay =
        detail::dispatch_step_graph(cache, key, cfg, std::forward<EmitFn>(emit_body));
    step_io.stage_out(out_dev, cfg.stream);
    spill_window.commit(cfg.next_spill_settle_rows);
    return replay;
}

struct WarmGraphPlan {
    bool graphs_enabled = false;
    bool pool_initialized = false;
    bool fast_head = false;
    bool record_taps = false;
    bool supports_batch_trees = false;
    bool warm_second_slot_decode = false;
    bool warm_topk_verify = true;
    bool warm_dense_verify_when_slow = false;
    bool use_extended_decode_flags = false;
    int max_slots = 0;
    int max_verify_rows = 0;
    int max_decode_m = 0;
    std::size_t vram_floor_bytes = 0;
    bool seal_after_warm = true;
};

template <class Derived, class Cache, class ExtraWarmFn = std::nullptr_t>
void warm_runtime_graphs(Derived& model, Cache& cache, const WarmGraphPlan& plan,
                         std::span<const int> slot_buckets,
                         std::span<const int> verify_row_buckets,
                         ExtraWarmFn&& extra_warm = nullptr) {
    if (!plan.graphs_enabled || !plan.pool_initialized) return;
    cache.prepare(plan.vram_floor_bytes, [&] {
        for (int slots : slot_buckets) {
            if (slots < 1 || slots > plan.max_slots) continue;
            prepare_decode(model, slots, plan.fast_head, plan.record_taps, 0,
                           plan.use_extended_decode_flags);
            if (slots == 1 && plan.warm_second_slot_decode && plan.max_slots > 1) {
                prepare_decode(model, 1, plan.fast_head, plan.record_taps, 1,
                               plan.use_extended_decode_flags);
            }
            for (int rows : verify_row_buckets) {
                if (rows <= slots || rows > plan.max_verify_rows) continue;
                if (plan.max_decode_m > 0 && rows > slots * plan.max_decode_m) continue;
                const bool tree = plan.supports_batch_trees && slots >= 2 &&
                                  slots <= kernels::k_max_batch_tree_slots && rows >= slots * 4;
                if (plan.warm_topk_verify) {
                    prepare_verify(model, slots, rows, plan.fast_head, plan.record_taps, tree,
                                   plan.use_extended_decode_flags);
                } else {
                    prepare_batch(model, {slots, rows, WarmHead::greedy, plan.record_taps});
                    if (!plan.fast_head && plan.warm_dense_verify_when_slow) {
                        prepare_batch(model, {slots, rows, WarmHead::dense, plan.record_taps});
                    }
                    if (tree) {
                        prepare_batch(model,
                                      {slots, rows, WarmHead::greedy, plan.record_taps, true});
                    }
                }
            }
        }
        if constexpr (!std::is_same_v<std::decay_t<ExtraWarmFn>, std::nullptr_t>) {
            extra_warm();
        }
    });
    if (plan.seal_after_warm) cache.seal();
}

struct LmHeadEmitArgs {
    nn::HeadSamplePath path = nn::HeadSamplePath::dense_logits;
    bool prefill_last = false;
    int top_k = 1;
    const std::int32_t* active_rows_dev = nullptr;
    const kernels::SlotInput* slots_dev = nullptr;
    int capture_slots = 0;
    const nn::PrunedHead* pruned = nullptr;
    const std::int32_t* active_k_dev = nullptr;
    bool round_bf16_out = false;
    float* logits_dev = nullptr;
    std::int32_t* solo_ids_out = nullptr;
    float* solo_vals_out = nullptr;
    nn::SlotSampler* sampler = nullptr;
    const nn::BatchRequest* batch_req = nullptr;
    const kernels::TreeSpec* batch_slot_trees_dev = nullptr;
    bool apply_logit_modifiers = true;
};

void emit_lm_head(nn::Ctx& c, const nn::LmHead& head, nn::Tensor<__nv_bfloat16> final_h,
                  const LmHeadEmitArgs& args);

class ModelVerify : public spec::VerifyModel {
  public:
    explicit ModelVerify(Model& model, const std::vector<int32_t>* slot0_pages = nullptr,
                         SpillMoe* spill_moe = nullptr,
                         int* pending_spill_settle_rows = nullptr) noexcept
        : model_(model),
          slot0_pages_(slot0_pages),
          spill_moe_(spill_moe),
          pending_spill_settle_rows_(pending_spill_settle_rows) {}

    int max_ctx_tokens() const noexcept override;
    void sync_pending_draft_prompt() override;
    bool prefill_forced(std::span<const int32_t> tokens, int start_pos, bool record_taps,
                        CancelToken cancel, spec::Drafter& drafter,
                        const float** last_logits_dev_out = nullptr) override;
    const float* decode_logits(int32_t token, int pos) override;
    float settle_spill_accepted(int raw_acc_rows) override;

  private:
    Model& model_;
    const std::vector<int32_t>* slot0_pages_ = nullptr;
    SpillMoe* spill_moe_ = nullptr;
    int* pending_spill_settle_rows_ = nullptr;
};

}  // namespace seppia::models
