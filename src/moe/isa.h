#pragma once

#include "core/checked.h"
#include "core/os.h"
#include "kernels/cpu/moe/quant.h"
#include "mem/plan.h"
#include "seppia/weights.h"
#include "weights/repack.h"
#include "weights/tile_layout.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace seppia::moe {

inline constexpr int k_max_pool_workers = 32;
inline constexpr int k_spill_max_decode_rows = 32;
inline constexpr int k_spill_prefill_stage_wave_slots = 48;
inline constexpr std::size_t k_spill_pe128_tail_tokens = 256;
inline constexpr std::size_t k_spill_planes = 8;

constexpr int spill_decode_wave_rows(int total_rows, int row_offset) noexcept {
    if (row_offset < 0 || row_offset >= total_rows) return 0;
    const int rem = total_rows - row_offset;
    return rem < k_spill_max_decode_rows ? rem : k_spill_max_decode_rows;
}

constexpr const void* expert_plane_ptr(const weights::Expert& ex, std::size_t plane) noexcept {
    switch (plane) {
        case 0: return ex.w13;
        case 1: return ex.w13_scale;
        case 2: return ex.w13_factor;
        case 3: return ex.w2;
        case 4: return ex.w2_scale;
        case 5: return ex.w2_factor;
        case 6: return ex.w13_svh;
        case 7: return ex.w2_svh;
        default: return nullptr;
    }
}

constexpr void set_expert_plane_ptr(weights::Expert& ex, std::size_t plane,
                                    const void* ptr) noexcept {
    switch (plane) {
        case 0: ex.w13 = ptr; break;
        case 1: ex.w13_scale = ptr; break;
        case 2: ex.w13_factor = static_cast<const float*>(ptr); break;
        case 3: ex.w2 = ptr; break;
        case 4: ex.w2_scale = ptr; break;
        case 5: ex.w2_factor = static_cast<const float*>(ptr); break;
        case 6: ex.w13_svh = ptr; break;
        case 7: ex.w2_svh = ptr; break;
        default: break;
    }
}

constexpr bool is_shared_exl3_w13_suh(const weights::Expert& ex) noexcept {
    return ex.w13_format == weights::QuantFormat::exl3 &&
           (ex.exl3_flags & weights::k_exl3_flag_shared_w13_suh) != 0u;
}

constexpr bool supports_cpu_miss_compute_format(weights::QuantFormat fmt,
                                                weights::ExpertLayout layout) noexcept {
    switch (fmt) {
        case weights::QuantFormat::mxfp4:
            return layout == weights::ExpertLayout::row_major ||
                   layout == weights::ExpertLayout::mxfp4_col_g32;
        case weights::QuantFormat::nvfp4:
        case weights::QuantFormat::mxfp8:
        case weights::QuantFormat::bf16:
        case weights::QuantFormat::fp8:
        case weights::QuantFormat::fp8_block:
        case weights::QuantFormat::int8:
        case weights::QuantFormat::q4_0:
        case weights::QuantFormat::q5_0:
        case weights::QuantFormat::q8_0:
        case weights::QuantFormat::q2_k:
        case weights::QuantFormat::q3_k:
        case weights::QuantFormat::q4_k:
        case weights::QuantFormat::q5_k:
        case weights::QuantFormat::q6_k:
        case weights::QuantFormat::iq4_nl:
        case weights::QuantFormat::iq4_xs:
        case weights::QuantFormat::exl3:
        case weights::QuantFormat::q4_1:
        case weights::QuantFormat::q5_1:
        case weights::QuantFormat::q2_0:
        case weights::QuantFormat::iq1_s:
        case weights::QuantFormat::iq1_m:
        case weights::QuantFormat::iq2_xxs:
        case weights::QuantFormat::iq2_xs:
        case weights::QuantFormat::iq2_s:
        case weights::QuantFormat::iq3_xxs:
        case weights::QuantFormat::iq3_s:
        case weights::QuantFormat::mxfp8_block32:
            return layout == weights::ExpertLayout::row_major;
        case weights::QuantFormat::f32:
        case weights::QuantFormat::f16:
        case weights::QuantFormat::fp8_e5m2:
        case weights::QuantFormat::mxfp6_e3m2:
        case weights::QuantFormat::mxfp6_e2m3:
        case weights::QuantFormat::int4:
        case weights::QuantFormat::aqlm:
        case weights::QuantFormat::tq1_0:
        case weights::QuantFormat::tq2_0:
        case weights::QuantFormat::q8_1:
        case weights::QuantFormat::q8_k:
            return false;
    }
    return false;
}

constexpr bool supports_cpu_miss_compute_layer(weights::QuantFormat w13_fmt,
                                               weights::ExpertLayout w13_layout,
                                               weights::QuantFormat w2_fmt,
                                               weights::ExpertLayout w2_layout,
                                               weights::GateUpLayout gate_up, int hidden,
                                               int inter, uint8_t exl3_w13_bits = 0,
                                               uint8_t exl3_w2_bits = 0,
                                               uint8_t exl3_codebook = 0,
                                               uint8_t exl3_flags = 0,
                                               bool require_shared_w13_suh = true) noexcept {
    if (hidden <= 0 || inter <= 0) return false;
    if (!supports_cpu_miss_compute_format(w13_fmt, w13_layout) ||
        !supports_cpu_miss_compute_format(w2_fmt, w2_layout)) {
        return false;
    }
    if (w13_layout == weights::ExpertLayout::mxfp4_col_g32) return false;
    if (w2_layout == weights::ExpertLayout::mxfp4_col_g32 &&
        (w13_fmt != weights::QuantFormat::mxfp4 || (hidden % 64) != 0 || (inter % 32) != 0)) {
        return false;
    }
    const uint8_t exl3_req_flags =
        require_shared_w13_suh
            ? static_cast<uint8_t>(weights::k_exl3_flag_moe_strips |
                                   weights::k_exl3_flag_shared_w13_suh)
            : weights::k_exl3_flag_moe_strips;
    const auto check_matrix = [&](weights::QuantFormat fmt, bool is_w13, int rows, int cols,
                                  uint8_t exl3_bits) noexcept -> bool {
        const weights::FormatSpec spec = weights::format_spec(fmt);
        if (spec.qk <= 0 || spec.group_rows <= 0) return false;
        if ((cols % spec.qk) != 0 || (rows % spec.group_rows) != 0) return false;
        if (fmt == weights::QuantFormat::fp8_block ||
            fmt == weights::QuantFormat::mxfp8_block32) {
            if ((hidden % spec.group_rows) != 0 || (inter % spec.group_rows) != 0) return false;
            if (is_w13 && gate_up != weights::GateUpLayout::split) return false;
        }
        if (fmt == weights::QuantFormat::exl3) {
            if ((hidden % 128) != 0 || (inter % 128) != 0) return false;
            if (exl3_bits != 2u && exl3_bits != 3u && exl3_bits != 4u) return false;
            if (exl3_codebook != static_cast<uint8_t>(weights::Exl3Codebook::mcg)) return false;
            if ((exl3_flags & exl3_req_flags) != exl3_req_flags) return false;
        }
        return true;
    };
    const int up_rows = weights::w13_rows(gate_up, inter);
    return check_matrix(w13_fmt, true, up_rows, hidden, exl3_w13_bits) &&
           check_matrix(w2_fmt, false, hidden, inter, exl3_w2_bits);
}

inline std::size_t measure_spill_hybrid_stage_bytes(
    std::span<const mem::LayerExpertFootprint> layers, std::span<const int> offloaded_slots) {
    if (layers.size() != offloaded_slots.size()) {
        throw std::invalid_argument("spill: layer and offloaded slot counts differ");
    }
    std::array<std::size_t, k_spill_planes> max_miss_plane_bytes{};
    std::size_t table_bytes = 0;
    bool has_offloaded = false;
    for (std::size_t idx = 0; idx < layers.size(); ++idx) {
        const mem::LayerExpertFootprint& layer = layers[idx];
        const int offloaded = std::min(offloaded_slots[idx], k_spill_prefill_stage_wave_slots);
        if (offloaded <= 0) continue;
        has_offloaded = true;
        const std::size_t plane_count =
            std::min(max_miss_plane_bytes.size(), layer.plane_strides.size());
        bool has_plane_stride = false;
        for (std::size_t plane_idx = 0; plane_idx < plane_count; ++plane_idx) {
            if (layer.plane_strides[plane_idx] == 0u) continue;
            has_plane_stride = true;
            max_miss_plane_bytes[plane_idx] = std::max(
                max_miss_plane_bytes[plane_idx],
                checked::mul(offloaded, layer.plane_strides[plane_idx]));
        }
        if (!has_plane_stride && layer.expert_slab_bytes > 0u) {
            max_miss_plane_bytes[0] = std::max(
                max_miss_plane_bytes[0],
                checked::mul(offloaded, layer.expert_slab_bytes));
        }
        const std::size_t tab_elems = checked::mul(std::size_t{2}, layer.experts);
        const std::size_t pe128_elems = checked::mul(k_spill_pe128_tail_tokens, layer.top_k);
        const std::size_t log_elems = checked::mul(k_spill_max_decode_rows, layer.top_k);
        const std::size_t map_elems =
            checked::add(tab_elems, checked::add(pe128_elems, log_elems));
        table_bytes = checked::add(table_bytes, checked::mul(map_elems, sizeof(std::int32_t)));
    }
    if (!has_offloaded) return 0;
    std::size_t total_bytes = checked::add(table_bytes, std::size_t{2} * sizeof(std::uint32_t));
    for (const std::size_t plane_bytes : max_miss_plane_bytes) {
        total_bytes = checked::add(total_bytes, checked::mul(2u, plane_bytes));
    }
    return total_bytes;
}

struct PrefillSpanPlan {
    int span_tokens = 0;
    int chunk_tokens = 0;
    int chunks_per_span = 0;
    std::size_t state_bytes = 0;
};
static_assert(std::is_trivially_copyable_v<PrefillSpanPlan>);

struct ContiguousRun {
    std::size_t dst_offset = 0;
    std::size_t src_offset = 0;
    std::size_t count = 0;
};
static_assert(std::is_trivially_copyable_v<ContiguousRun>);

constexpr PrefillSpanPlan plan_prefill_span(int prompt_tokens, int chunk_tokens,
                                            std::size_t per_token_state_bytes,
                                            std::size_t available_span_bytes) noexcept {
    PrefillSpanPlan plan{};
    if (prompt_tokens <= 0 || chunk_tokens <= 0) return plan;
    const int base_chunk = std::min(prompt_tokens, chunk_tokens);
    plan.chunk_tokens = base_chunk;
    if (prompt_tokens <= base_chunk || per_token_state_bytes == 0 || available_span_bytes == 0) {
        plan.span_tokens = base_chunk;
        plan.chunks_per_span = 1;
        return plan;
    }
    const std::size_t fit_raw = available_span_bytes / per_token_state_bytes;
    const int fit_tokens =
        fit_raw >= static_cast<std::size_t>(prompt_tokens) ? prompt_tokens
                                                           : static_cast<int>(fit_raw);
    if (fit_tokens <= base_chunk) {
        plan.span_tokens = base_chunk;
        plan.chunks_per_span = 1;
        return plan;
    }
    const int passes = (prompt_tokens + fit_tokens - 1) / fit_tokens;
    const int balanced = (prompt_tokens + passes - 1) / passes;
    const int aligned_up = ((balanced + base_chunk - 1) / base_chunk) * base_chunk;
    const int chosen =
        (aligned_up <= fit_tokens) ? std::min(prompt_tokens, aligned_up) : balanced;
    plan.span_tokens = std::clamp(chosen, base_chunk, prompt_tokens);
    plan.chunks_per_span = (plan.span_tokens + base_chunk - 1) / base_chunk;
    plan.state_bytes = (plan.chunks_per_span >= 2)
                           ? (static_cast<std::size_t>(plan.span_tokens) * per_token_state_bytes)
                           : std::size_t{0};
    return plan;
}

struct PrefillBorrowInput {
    int prompt_tokens = 0;
    int chunk_tokens = 0;
    std::size_t per_token_state_bytes = 0;
    std::size_t free_span_bytes = 0;
    std::size_t net_borrowable_vmm_bytes = 0;
    std::size_t off_gpu_pass_bytes = 0;
    std::size_t layer_count = 0;
};
static_assert(std::is_trivially_copyable_v<PrefillBorrowInput>);

constexpr PrefillSpanPlan plan_prefill_span_with_vmm_borrow(
    const PrefillBorrowInput& in) noexcept {
    const PrefillSpanPlan base = plan_prefill_span(
        in.prompt_tokens, in.chunk_tokens, in.per_token_state_bytes, in.free_span_bytes);
    if (base.span_tokens <= 0 || in.prompt_tokens <= base.chunk_tokens ||
        in.per_token_state_bytes == 0 || in.net_borrowable_vmm_bytes == 0 ||
        in.layer_count <= 2u) {
        return base;
    }
    const int base_passes = (in.prompt_tokens + base.span_tokens - 1) / base.span_tokens;
    if (base_passes <= 1) return base;

    const std::size_t max_budget_bytes =
        in.free_span_bytes <=
                (std::numeric_limits<std::size_t>::max() - in.net_borrowable_vmm_bytes)
            ? (in.free_span_bytes + in.net_borrowable_vmm_bytes)
            : std::numeric_limits<std::size_t>::max();
    const std::size_t max_fit_raw = max_budget_bytes / in.per_token_state_bytes;
    const int max_fit_tokens =
        max_fit_raw >= static_cast<std::size_t>(in.prompt_tokens)
            ? in.prompt_tokens
            : static_cast<int>(max_fit_raw);
    if (max_fit_tokens <= base.span_tokens) return base;

    PrefillSpanPlan best = base;
    double best_cost =
        static_cast<double>(base_passes) * static_cast<double>(in.off_gpu_pass_bytes);

    for (int passes = base_passes - 1; passes >= 1; --passes) {
        const int balanced = (in.prompt_tokens + passes - 1) / passes;
        if (balanced > max_fit_tokens) break;
        const int aligned_up =
            ((balanced + base.chunk_tokens - 1) / base.chunk_tokens) * base.chunk_tokens;
        const int chosen =
            (aligned_up <= max_fit_tokens) ? std::min(in.prompt_tokens, aligned_up) : balanced;
        const int span_tokens = std::clamp(chosen, base.chunk_tokens, in.prompt_tokens);
        const int chunks_per_span = (span_tokens + base.chunk_tokens - 1) / base.chunk_tokens;
        const std::size_t state_bytes =
            (chunks_per_span >= 2)
                ? (static_cast<std::size_t>(span_tokens) * in.per_token_state_bytes)
                : std::size_t{0};
        const std::size_t net_borrow_bytes =
            state_bytes > in.free_span_bytes ? (state_bytes - in.free_span_bytes) : std::size_t{0};
        const double gross_borrow_bytes =
            (static_cast<double>(net_borrow_bytes) * static_cast<double>(in.layer_count)) /
            static_cast<double>(in.layer_count - 2u);
        const double cost =
            static_cast<double>(passes) *
                (static_cast<double>(in.off_gpu_pass_bytes) + gross_borrow_bytes) +
            gross_borrow_bytes;
        if (cost < best_cost) {
            best_cost = cost;
            best.span_tokens = span_tokens;
            best.chunk_tokens = base.chunk_tokens;
            best.chunks_per_span = chunks_per_span;
            best.state_bytes = state_bytes;
        }
    }
    return best;
}

constexpr int compute_spilled_prefill_split_tokens(std::size_t off_gpu_expert_bytes,
                                                   double pcie_gbps) noexcept {
    if (off_gpu_expert_bytes == 0) return 0;
    const double bw = (pcie_gbps > 0.5 && pcie_gbps < 1e6) ? pcie_gbps : 12.0;
    const double stream_ms = static_cast<double>(off_gpu_expert_bytes) / (bw * 1e6);
    constexpr double k_tokens_per_stream_ms = 24.0;
    constexpr int k_min_split_tokens = 4096;
    constexpr int k_max_split_tokens = 65536;
    const double raw = stream_ms * k_tokens_per_stream_ms;
    if (raw <= static_cast<double>(k_min_split_tokens)) return k_min_split_tokens;
    int stride = k_min_split_tokens;
    while (stride < k_max_split_tokens && static_cast<double>(stride) < raw) {
        stride <<= 1;
    }
    return stride;
}

constexpr std::size_t prefill_span_borrow_cap_bytes(std::size_t lendable_vmm_bytes,
                                                    std::size_t current_mapped_bytes,
                                                    std::size_t off_gpu_bytes) noexcept {
    if (lendable_vmm_bytes == 0) return 0;
    const std::size_t divisor = (off_gpu_bytes > current_mapped_bytes) ? std::size_t{4}
                                                                       : std::size_t{8};
    return lendable_vmm_bytes / divisor;
}

template <class Fn>
void for_each_contiguous_run(std::span<const int32_t> ids, Fn&& fn) {
    std::size_t i = 0;
    while (i < ids.size()) {
        const int32_t start_id = ids[i];
        std::size_t run = 1;
        while (i + run < ids.size() &&
               static_cast<int64_t>(ids[i + run]) ==
                   static_cast<int64_t>(start_id) + static_cast<int64_t>(run)) {
            ++run;
        }
        fn(ContiguousRun{
            .dst_offset = i,
            .src_offset = static_cast<std::size_t>(start_id),
            .count = run,
        });
        i += run;
    }
}

enum class CpuMoeIsa : uint8_t {
    scalar = 0,
    avx2 = 1,
    avx2_vnni = 2,
    avx512_vnni = 3,
    avx512_bf16 = 4,
};

struct ExpertPoolPlan {
    int worker_count = 1;
    int pinned_numa_node = -1;
    bool is_numa_pinned = false;
    std::vector<std::vector<int>> worker_cpu_sets;
};

struct HostComputeProbe {
    double dram_gbps = 0.0;
    double cpu_gflops = 0.0;
};
static_assert(std::is_trivially_copyable_v<HostComputeProbe>);

struct CrossoverInput {
    double dram_gbps = 0.0;
    double pcie_h2d_gbps = 0.0;
    double hbm_gbps = 0.0;
    double cpu_gflops = 0.0;
    double hit_rate = 0.5;
    int experts = 128;
    int top_k = 8;
    int hidden = 2048;
    std::size_t expert_slab_bytes = 0;
    double eff_bytes_per_weight = 17.0 / 32.0;
};
static_assert(std::is_trivially_copyable_v<CrossoverInput>);

struct HostSpanMapping {
    const void* device_ptr = nullptr;
    const void* host_ptr = nullptr;
    std::size_t bytes = 0;
};
static_assert(std::is_trivially_copyable_v<HostSpanMapping>);

ExpertPoolPlan plan_expert_pool(const os::CpuTopology& topo, int gpu_numa_node,
                                std::size_t host_expert_bytes, std::size_t gpu_numa_free_bytes,
                                bool is_gpu_numa_allowed) noexcept;
HostComputeProbe probe_host_compute(int worker_count);
int compute_crossover_tokens(const CrossoverInput& in) noexcept;
bool should_stage_spill_prefill(int prompt_tokens, int crossover_tokens) noexcept;
bool is_pinned_hybrid_spill_profitable(const CrossoverInput& in) noexcept;

CpuMoeIsa pick_cpu_moe_isa(const os::CpuFeatures& features) noexcept;
bool is_cpu_moe_isa_supported(const os::CpuFeatures& features, CpuMoeIsa isa) noexcept;
std::pair<int, int> partition_rows_quarter_tail(int total_rows, int parts, int part_idx,
                                                int row_align = 1) noexcept;
void convert_row_bf16(const float* src, int cols, uint16_t* dst) noexcept;

std::size_t required_expert_plane_bytes(const weights::Expert& ex, const weights::MoeShape& shape,
                                        std::size_t plane) noexcept;
void validate_expert_planes(const weights::Expert& ex, const weights::MoeShape& shape,
                            const std::array<std::size_t, k_spill_planes>& plane_strides,
                            bool require_shared_w13_suh);
bool resolve_host_expert_planes(std::span<const HostSpanMapping> mappings,
                                const weights::Expert& dev_expert, const weights::MoeShape& shape,
                                weights::Expert& host_expert_out,
                                std::array<std::size_t, k_spill_planes>& plane_strides_out);

bool warm_down_until_ready(const uint8_t* ptr, std::size_t bytes,
                           const std::atomic<uint8_t>& ready,
                           const std::atomic<uint8_t>& epoch_abort) noexcept;

}  // namespace seppia::moe
