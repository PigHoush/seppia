#pragma once

#include "kernels/common/slot_input.h"
#include "kernels/common/tree_spec.h"
#include "kernels/gdn/gdn.h"
#include "nn/batch.h"
#include "nn/ctx.h"
#include "nn/linear.h"
#include "nn/tensor.h"
#include "seppia/gpu_facts.h"
#include "seppia/weights.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace seppia::nn {

enum class GdnMode : std::uint8_t { decode, solo_deferred, prefill };

struct GdnLayerWeights {
    weights::Dense qkv{};
    weights::Dense z{};
    weights::Dense qkv_z{};
    weights::Dense b{};
    weights::Dense a{};
    weights::Dense ba{};
    const float* conv_w = nullptr;
    const float* a_log = nullptr;
    const float* dt_bias = nullptr;
    const float* norm_w = nullptr;
    weights::Dense out{};
    bool qkv_z_has_ba = false;
    bool a_is_neg_exp = false;
    kernels::gdn::HeadMap head_map = kernels::gdn::HeadMap::grouped;
};

struct GdnLayerArgs {
    const gpu::Facts* facts = nullptr;
    const gpu::Paths* paths = nullptr;
    kernels::gdn::Shape shape{};
    float rms_norm_eps = 1e-6f;
    std::size_t conv_elems = 0;

    Tensor<const Bf16> x_norm{};
    Tensor<Bf16> h{};
    const float* post_norm_w = nullptr;
    Tensor<Bf16> post_norm_out{};

    GdnMode mode = GdnMode::decode;
    Q8Input q8_in = Q8Input::prepare;
    bool want_post_q8 = false;
    bool* post_q8_ready_out = nullptr;

    const kernels::SlotInput* slots_dev = nullptr;
    int bucket_slots = 0;
    const kernels::TreeSpec* slot_trees_dev = nullptr;
    const kernels::TreeSpec* solo_tree_spec = nullptr;
    std::span<const PrefillSlotSlice> pf_slices{};

    std::array<float*, 2> conv_state{nullptr, nullptr};
    float* rec_state = nullptr;
    std::int64_t conv_slot_stride_elems = 0;
    std::int64_t rec_slot_stride_elems = 0;

    std::array<Bf16*, 2> qkv_conv_stash{nullptr, nullptr};
    std::array<Bf16*, 2> conv_in_stash{nullptr, nullptr};
    std::array<Bf16*, 2> a_stash{nullptr, nullptr};
    std::array<Bf16*, 2> b_stash{nullptr, nullptr};

    int cur_bank_host = 0;
    const std::int32_t* cur_bank_dev = nullptr;
    const std::int32_t* prev_slot_offsets = nullptr;
    const std::int32_t* prev_slot_accepted = nullptr;
    const kernels::SlotTreeCommit* prev_slot_commits = nullptr;
    const kernels::TreeCommit* prev_tree_commit = nullptr;
    std::int32_t* head_counters_dev = nullptr;
};

void run_gdn_layer(Ctx& c, const GdnLayerWeights& gw, const GdnLayerArgs& args);

}  // namespace seppia::nn
