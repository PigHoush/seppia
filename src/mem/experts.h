#pragma once

#include "mem/plan.h"

#include <cstddef>
#include <span>
#include <vector>

namespace seppia::mem {

struct Inventory {
    std::vector<LayerExpertPlan> layers;
    std::vector<std::size_t> resident_bytes;
    std::vector<int> device_slots;
    std::size_t reserve_bytes = 0;
    std::size_t host_bytes = 0;
    std::size_t mapped_bytes = 0;
    std::size_t disjoint_bytes = 0;
    std::size_t stage_bytes = 0;
    std::size_t pinned_stage_bytes = 0;
    Capacity capacity{.is_fully_resident = true};
};

struct ExpertPlacement {
    Inventory fixed;
    std::vector<CacheLayer> cache_layers;
    std::vector<std::size_t> cache_indices;
    ExpertBacking backing = ExpertBacking::none;
    SpillMode mode = SpillMode::gpu;
    std::size_t granularity_bytes = 0;
    bool is_elastic = false;
    bool uses_tier = false;
    bool is_valid = true;
    bool moe_host_budget_exceeded = false;
    std::size_t host_pin_deficit_bytes = 0;
};

struct AdjustedExperts {
    ExpertPlacement placement{};
    std::size_t promoted_layers = 0;
    bool ok = false;
};

const Account& find_account(const Snapshot& snapshot, Resource resource);

ExpertPlacement place_experts(const Snapshot& snapshot, std::span<const DeviceSnapshot> devices,
                              const HostSnapshot& host, const ModelFootprint& footprint,
                              const PlanRequest& request, SpillMode mode, ExpertBacking backing,
                              bool use_peers, std::size_t promoted_layers,
                              std::size_t reserved_pin_bytes = 0);

Inventory measure_inventory(const ExpertPlacement& placement, const ModelFootprint& footprint,
                            std::span<const int> prefix_counts, std::size_t page_bytes);

AdjustedExperts fit_spilled_experts_with_pin_reserve(
    const Snapshot& snapshot, std::span<const DeviceSnapshot> devices, const HostSnapshot& host,
    const ModelFootprint& footprint, const PlanRequest& request,
    const ExpertPlacement& base_placement, bool use_peers, std::size_t promoted_layers,
    std::size_t reserved_pin_bytes);

std::size_t choose_pin_headroom_promoted(
    const Snapshot& snapshot, std::span<const DeviceSnapshot> devices, const HostSnapshot& host,
    const ModelFootprint& footprint, const PlanRequest& request, const ExpertPlacement& base,
    SpillMode mode, bool use_peers, std::size_t reserved_pin_bytes, std::size_t pin_free_bytes);

int recommended_batch_slots(const ModelFootprint& footprint,
                            std::span<const LayerExpertPlan> layers,
                            int max_batch_slots) noexcept;

}  // namespace seppia::mem
