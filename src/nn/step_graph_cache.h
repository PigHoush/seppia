#pragma once

#include "cuda/graph_cache.h"
#include "nn/step_key.h"

#include <cstddef>
#include <utility>
#include <variant>
#include <vector>

namespace seppia::nn {

template <class Payload = std::monostate>
struct StepGraphCache {
    using Base = cuda::GraphCache<StepKey, Payload>;
    using Entry = cuda::GraphCacheEntry<StepKey, Payload>;

    Base cache;
    bool direct_experts = false;

    explicit StepGraphCache(std::size_t max_entries = k_max_step_graph_entries)
        : cache(max_entries) {}
    StepGraphCache(const StepGraphCache&) = delete;
    StepGraphCache& operator=(const StepGraphCache&) = delete;

    std::vector<Entry>& entries() noexcept { return cache.entries; }
    const std::vector<Entry>& entries() const noexcept { return cache.entries; }

    void seal() noexcept { cache.seal(); }
    bool is_sealed() const noexcept { return cache.is_sealed(); }

    StepKey bind_key(StepKey key) const noexcept {
        key.direct_experts = direct_experts;
        return key;
    }

    template <class Fn>
    void prepare(std::size_t floor_bytes, Fn&& dispatch) {
        cache.prepare(floor_bytes, std::forward<Fn>(dispatch));
    }

    bool contains(const StepKey& key) const { return cache.contains(bind_key(key)); }
    Entry* find(const StepKey& key) { return cache.find(bind_key(key)); }
    bool prepared(const StepKey& key) { return cache.prepared(bind_key(key)); }

    template <class Pred>
    void trim_where(Pred&& pred, Stream stream) {
        cache.trim_where(std::forward<Pred>(pred), stream);
    }

    void bind_experts(bool direct, Stream stream, bool trim_inactive = false) {
        direct_experts = direct;
        if (trim_inactive) {
            cache.trim_where(
                [direct](const Entry& entry) { return entry.key.direct_experts != direct; },
                stream);
        }
    }

    std::size_t size() const noexcept { return cache.entries.size(); }
    bool is_preparing() const noexcept { return cache.preparing; }
    void clear(Stream stream) noexcept { cache.clear(stream); }
};

template <cuda::GraphUse mode = cuda::GraphUse::prepare, class Payload, class RunFn,
          class MakePayload = std::nullptr_t>
cuda::GraphOutcome prepare_graph(StepGraphCache<Payload>& sc, const StepKey& key, Stream stream,
                                 RunFn&& run_capture, MakePayload&& make_payload = nullptr,
                                 cuda::GraphCacheEntry<StepKey, Payload>** out_entry = nullptr) {
    return cuda::prepare_graph<mode>(sc.cache, sc.bind_key(key), stream,
                                     std::forward<RunFn>(run_capture),
                                     std::forward<MakePayload>(make_payload), out_entry);
}

template <class Payload, class RunFn, class MakePayload = std::nullptr_t>
cuda::GraphOutcome capture_or_replay(
    StepGraphCache<Payload>& sc, const StepKey& key, Stream stream, RunFn&& run_capture,
    MakePayload&& make_payload = nullptr,
    cuda::GraphCacheEntry<StepKey, Payload>** out_entry = nullptr) {
    return cuda::capture_or_replay(sc.cache, sc.bind_key(key), stream,
                                   std::forward<RunFn>(run_capture),
                                   std::forward<MakePayload>(make_payload), out_entry);
}

template <class Payload, class RunFn>
cuda::GraphOutcome replay_or_emit(StepGraphCache<Payload>& sc, const StepKey& key, Stream stream,
                                  perf::GraphStats& metric, const char* fallback_note_tag,
                                  const char* fallback_reason, RunFn&& emit_body) {
    return cuda::replay_or_emit(sc.cache, sc.bind_key(key), stream, metric, fallback_note_tag,
                                fallback_reason, std::forward<RunFn>(emit_body));
}

}  // namespace seppia::nn
