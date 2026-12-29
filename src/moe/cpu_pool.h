#pragma once

#include "moe/isa.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <type_traits>
#include <vector>

namespace seppia::moe {

enum class SlotState : uint8_t {
    empty = 0,
    resident = 1,
    in_flight = 2,
};

struct LruConfig {
    int admit_uses = 2;
    int use_half_life_tokens = 128;
    int victim_half_life_tokens = 256;
    int admit_margin = 2;
    int max_claims_per_row = 128;
    int look_cap = 15;
};
static_assert(std::is_trivially_copyable_v<LruConfig>);

struct PromoClaim {
    int layer = 0;
    int new_expert = -1;
    int evicted_expert = -1;
    int dst_slot = -1;
};
static_assert(std::is_trivially_copyable_v<PromoClaim>);

class LayerLru {
  public:
    LayerLru() = default;
    LayerLru(int experts, int slots, LruConfig cfg = {});

    void reset(int experts, int slots, LruConfig cfg = {});
    void seed_initial(int live_slots);
    void seed_experts(std::span<const int32_t> experts);
    void warm_slot(int slot, int32_t expert);
    void resize_live_slots(int new_live_slots);

    void start_spec_window();
    // dead-wiring-ok: moved from models/common; unit-tested
    void observe_window(int rows, int top_k, std::span<const int32_t> ids, int layer_id,
                        std::vector<PromoClaim>& claims_out);
    void land_claim(const PromoClaim& claim);
    void cancel_in_flight();
    void settle_accepted(int accepted_rows, int top_k, std::span<const int32_t> ids,
                         int layer_id = 0, std::vector<PromoClaim>* claims_out = nullptr);

    std::span<const int32_t> expert_to_slot() const noexcept { return expert_to_slot_; }
    SlotState slot_state(int slot) const noexcept;
    int slot_to_expert(int slot) const noexcept;
    uint64_t slot_stamp(int slot) const noexcept;
    // dead-wiring-ok: moved from models/common; unit-tested
    int slot_looks(int slot) const noexcept;
    // dead-wiring-ok: moved from models/common; unit-tested
    int use_count(int expert) const noexcept;

    bool is_dirty() const noexcept { return is_dirty_; }
    void clear_dirty() noexcept { is_dirty_ = false; }
    // dead-wiring-ok: moved from models/common; unit-tested
    bool has_promo_in_flight() const noexcept { return promo_in_flight_; }
    int live_slots() const noexcept { return live_slots_; }
    int experts() const noexcept { return experts_; }

  private:
    void advance_decay_and_stamp(int rows, int top_k, std::span<const int32_t> ids,
                                 bool allow_claims, int layer_id,
                                 std::vector<PromoClaim>* claims_out);

    int experts_ = 0;
    int capacity_slots_ = 0;
    int live_slots_ = 0;
    LruConfig cfg_{};
    uint64_t stamp_clock_ = 0;
    uint64_t tokens_seen_ = 0;
    uint64_t next_use_decay_tokens_ = 0;
    uint64_t next_victim_decay_tokens_ = 0;
    bool is_dirty_ = false;
    bool promo_in_flight_ = false;

    std::vector<int32_t> expert_to_slot_;
    std::vector<int32_t> slot_to_expert_;
    std::vector<SlotState> slot_state_;
    std::vector<uint64_t> slot_stamp_;
    std::vector<int> slot_looks_;
    std::vector<int> use_count_;
    std::vector<uint8_t> scratch_in_window_;

    bool has_spec_snapshot_ = false;
    uint64_t snap_stamp_clock_ = 0;
    uint64_t snap_tokens_seen_ = 0;
    uint64_t snap_next_use_decay_tokens_ = 0;
    uint64_t snap_next_victim_decay_tokens_ = 0;
    std::vector<uint64_t> snap_slot_stamp_;
    std::vector<int> snap_slot_looks_;
    std::vector<int> snap_use_count_;
};

void compute_pe128_scores(int experts, int tokens, int top_k, std::span<const int32_t> ids,
                          std::vector<float>& scores_out);
std::vector<int32_t> rank_experts_pe128(std::span<const float> scores, int limit);

class ExpertPool {
  public:
    ExpertPool(const ExpertPoolPlan& plan, int max_hidden, int max_inter,
               int max_decode_rows = k_spill_max_decode_rows, int max_top_k = 16,
               std::optional<CpuMoeIsa> forced_isa = std::nullopt);
    ~ExpertPool() noexcept;

    ExpertPool(const ExpertPool&) = delete;
    ExpertPool& operator=(const ExpertPool&) = delete;
    ExpertPool(ExpertPool&&) = delete;
    ExpertPool& operator=(ExpertPool&&) = delete;

    void run_layer(const weights::Expert& host_expert, const weights::MoeShape& shape,
                   const std::array<std::size_t, k_spill_planes>& plane_strides, int rows,
                   std::span<const int32_t> ids_host, std::span<const float> x_host,
                   std::span<float> out_host);
    void run_layer(const weights::Expert& host_expert, const weights::MoeShape& shape,
                   std::size_t w13_stride_bytes, std::size_t w2_stride_bytes, int rows,
                   std::span<const int32_t> ids_host, std::span<const float> x_host,
                   std::span<float> out_host);

    int worker_count() const noexcept;
    // dead-wiring-ok: moved from models/common; unit-tested
    CpuMoeIsa active_isa(int rows = 1) const noexcept;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace seppia::moe
