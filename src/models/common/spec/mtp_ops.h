#pragma once

#include "kernels/common/slot_input.h"
#include "models/common/spec/window.h"
#include "nn/ctx.h"
#include "seppia/draft.h"
#include "seppia/types.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <ranges>
#include <span>
#include <string_view>
#include <type_traits>

namespace seppia::models {
class MtpSlotPool;
class SpillMoe;
}

namespace seppia::models::spec {

using models::mtp_kv_scratch_probe_tokens;

struct MtpConfig {
    int hidden_row_elems = 0;
    int max_steps = 4;
    int kv_chunk_tokens = 64;
    int max_decode_m = 8;
    int32_t sanitize_placeholder_id = -1;
    int32_t vocab_size = 0;
    bool zero_kv_on_reset = false;
    bool embed_on_host = false;
    bool graphs_enabled = true;
    bool has_taps = true;
    float default_confidence = 0.75f;
    std::string_view display_name{};
    std::string_view family_tag{};
    uint64_t fingerprint_hash = 0;
    std::span<const int> requested_tap_layers{};
};
static_assert(!std::is_polymorphic_v<MtpConfig>);

struct MtpOps {
    void* self = nullptr;

    MtpConfig (*config)(const void* self) noexcept = nullptr;
    MtpSlotPoolSpec (*make_pool_spec)(const void* self, int ctx_tokens,
                                      std::size_t usable_vram_bytes, int target_slots) = nullptr;
    std::size_t (*vram_floor_bytes)(const void* self) noexcept = nullptr;
    std::span<const int64_t> (*slot_rope_deltas)(const void* self) noexcept = nullptr;
    const uint16_t* (*prev_chunk_last_h)(const void* self, int32_t slot_id,
                                         int expected_pos) noexcept = nullptr;
    void (*on_pool_rebuilt)(void* self, const MtpSlotPool& pool) = nullptr;
    void (*observe_tokens_hook)(void* self, std::span<const int32_t> tokens) noexcept = nullptr;
    bool (*can_batch_observe)(const void* self) noexcept = nullptr;
    uint64_t (*graph_flags_for)(void* self, int steps, bool stochastic, int max_end_cell,
                                int& out_draft_vocab, uint8_t& out_extra_bucket) = nullptr;
    void (*emit_kv_only_slot)(void* self, nn::Ctx& c, int32_t slot_id, int tokens,
                              const int32_t* tok_dev, std::span<const int32_t> host_tokens,
                              nn::Tensor<const nn::TapScalar> h_in, int cell0, int rope_pos0,
                              const int64_t* pos_dev) = nullptr;
    void (*emit_kv_only_slots)(void* self, nn::Ctx& c, int total_rows, int bucket_slots,
                               const int32_t* tok_dev, nn::Tensor<const nn::TapScalar> h_in,
                               const kernels::SlotInput* slots_dev,
                               const int64_t* rope_off_dev) = nullptr;
    void (*emit_step)(void* self, nn::Ctx& c, int exec_slots, int step_idx, const int32_t* tok_dev,
                      const nn::TapScalar* host_embed_dev, nn::Tensor<const nn::TapScalar> h_in,
                      const int64_t* solo_pos_dev, const kernels::SlotInput* slots_dev,
                      const int64_t* rope_off_dev, int draft_vocab, bool stochastic,
                      uint64_t graph_flags) = nullptr;
    nn::Ctx (*scratch_ctx)(void* self, Stream s) = nullptr;
    void (*stage_host_embed)(void* self, nn::Ctx& c, std::span<const int32_t> toks,
                             nn::TapScalar* dst_dev) = nullptr;

    int32_t* (*dev_draft_tokens)(void* self) noexcept = nullptr;
    nn::TapScalar* (*dev_h_cur)(void* self) noexcept = nullptr;
    nn::TapScalar* (*dev_embed_stage)(void* self) noexcept = nullptr;
    const void* (*stable_taps_ptr)(const void* self) noexcept = nullptr;
    draft::Proposal (*make_proposal)(const void* self, int count, bool stochastic,
                                     int draft_vocab) noexcept = nullptr;
    void (*stage_solo_sampling)(void* self, float temperature, uint64_t seed, int steps,
                                Stream s) = nullptr;
    void (*set_sampling)(void* self, int32_t top_k, float top_p) noexcept = nullptr;
    std::size_t (*extra_workspace_bytes)(const void* self) noexcept = nullptr;
    void (*on_reset)(void* self, Stream s) noexcept = nullptr;
    void (*on_clear_caches)(void* self) noexcept = nullptr;
    void (*destroy_self)(void* self) noexcept = nullptr;
    models::SpillMoe* (*spill_moe)(void* self) noexcept = nullptr;
};
static_assert(!std::is_polymorphic_v<MtpOps>);

}  // namespace seppia::models::spec
