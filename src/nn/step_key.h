#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::nn {

inline constexpr std::size_t k_max_step_graph_entries = 4;

enum class StepHeadKind : std::uint8_t { dense_logits = 0, pruned_argmax = 1, pruned_topk = 2 };

enum class StepKind : std::uint8_t {
    linear_decode = 0,
    wide_verify = 1,
    batch_verify = 2,
    solo_verify_only = 3,
    solo_drafter_mega = 4,
};

struct StepKey {
    std::uint16_t bucket_rows = 0;
    std::uint16_t bucket_slots = 0;
    std::uint8_t head_kind = 0;
    std::uint8_t step_kind = 0;
    std::uint8_t kv_format = 0;
    std::uint8_t flags = 0;
    std::uint32_t kv_generation = 0;
    std::int32_t device_index = 0;
    std::uint64_t active_lora_hash = 0;
    std::uint64_t edit_plan_hash = 0;
    std::uint64_t family_bits = 0;
    bool direct_experts = false;

    bool operator==(const StepKey&) const noexcept = default;
};
static_assert(std::is_trivially_copyable_v<StepKey>);

template <class K>
concept StepKeyLike = std::is_trivially_copyable_v<K> && requires(const K& k) {
    k.bucket_rows;
    k.bucket_slots;
    k.head_kind;
    k.step_kind;
    k.kv_format;
    k.flags;
    k.kv_generation;
    k.active_lora_hash;
    k.edit_plan_hash;
    k.device_index;
    k.family_bits;
    { k == k } -> std::convertible_to<bool>;
};
static_assert(StepKeyLike<StepKey>);

}  // namespace seppia::nn
