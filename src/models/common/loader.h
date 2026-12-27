#pragma once

#include "core/checkpoint.h"
#include "core/heap.h"
#include "core/memory.h"
#include "core/uploader.h"
#include "kernels/moe/moe.h"
#include "lora/fold_arena.h"
#include "lora/lora.h"
#include "models/common/nvfp4_reorder.h"
#include "models/common/stage.h"
#include "models/common/weight_layout.h"
#include "seppia/types.h"
#include "seppia/weights.h"
#include "weights/repack_moe.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <initializer_list>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_set>
#include <utility>
#include <vector>

namespace seppia::models {

std::string detect_hf_prefix(const checkpoint::Bundle& bundle);

std::uint64_t compute_model_hash(
    const checkpoint::Bundle& bundle, const weights::Policy& resolved,
    std::span<const std::pair<std::filesystem::path, float>> loras = {},
    std::span<const std::filesystem::path> extra_weights = {}, std::uint64_t seed = 0) noexcept;

void repack_moe_s8tc_layer(weights::Expert& ex, std::vector<cuda::PinnedHost>* moe_pinned,
                           std::vector<weights::MoeS8tcHostJob>* host_jobs, int experts, int inter,
                           int hidden, Stream stream);

struct DenseLoadConfig {
    std::optional<weights::DenseFormat> force_fmt = std::nullopt;
    bool allow_s8tc = true;
    bool allow_fp8_repack = true;
    bool repack_nvfp4_to_fp8 = false;
    bool allow_nvfp4_swizzle = true;
    bool allow_exl3 = true;
    bool allow_raw = true;
};
static_assert(!std::is_polymorphic_v<DenseLoadConfig>);

struct StackedPart {
    std::string_view name;
    int rows = 0;
};
static_assert(std::is_trivially_copyable_v<StackedPart>);

struct MoeLoadSpec {
    int layer = 0;
    int num_experts = 0;
    int inter = 0;
    int hidden = 0;
    std::string_view hf_layer_prefix{};
    std::vector<cuda::PinnedHost>* moe_pinned = nullptr;
    const void** out_w13_host = nullptr;
    const void** out_w2_host = nullptr;
    bool allow_exl3 = true;
};
static_assert(!std::is_polymorphic_v<MoeLoadSpec>);

class Loader {
    friend struct model::QuantizedProjection;

  public:
    static constexpr std::size_t k_quant_stage_cap_bytes = std::size_t{96} << 20;
    static constexpr std::size_t k_nvfp4_chunk_bytes = std::size_t{32} << 20;
    static constexpr std::size_t k_lora_fold_scratch_bytes = std::size_t{32} << 20;

    Loader(const checkpoint::Bundle& bundle, cuda::Uploader& uploader, cuda::Heap& heap,
           Stream stream, weights::DenseFormat target_dense, bool dense_fp8_repack = false,
           bool allow_nvfp4_lt = false, const lora::Stack* lora_stack = nullptr);
    ~Loader() noexcept;

    Loader(const Loader&) = delete;
    Loader& operator=(const Loader&) = delete;

    bool is_gguf() const noexcept { return is_gguf_; }
    const std::string& hf_prefix() const noexcept { return hf_prefix_; }
    const checkpoint::Bundle& bundle() const noexcept { return bundle_; }
    cuda::Heap& heap() noexcept { return heap_; }
    cuda::Uploader& uploader() noexcept { return uploader_; }
    Stream stream() const noexcept { return stream_; }

    const std::unordered_set<std::string>& lora_applied_targets() const noexcept {
        return lora_applied_;
    }
    int lora_tensors() const noexcept { return lora_tensors_; }
    std::size_t lora_bytes() const noexcept { return lora_bytes_; }

    bool has_lora(std::string_view name) const noexcept {
        return lora_stack_ != nullptr && lora::has_entries(*lora_stack_, lora::Apply::fold, name);
    }

    void flush();
    void release_scratch();

    void queue_slice(const checkpoint::TensorInfo& t, void* dst, std::size_t off = 0,
                     std::size_t len = 0);
    void queue_host_slice(const checkpoint::TensorInfo& t, void* dst, std::size_t off = 0,
                          std::size_t len = 0);
    void* raw_upload(const checkpoint::TensorInfo& t);

    const float* upload_f32(std::span<const float> vals);
    const std::uint16_t* upload_bf16_from_f32(std::span<const float> vals);
    const float* load_norm_f32(std::string_view name, std::size_t expect_numel, bool add_one_hf);
    const std::uint16_t* load_bf16_matrix(std::string_view name, int rows, int cols);

    bool can_stack_float(std::span<const StackedPart> parts) const;
    weights::Dense load_dense(std::string_view name, int rows, int cols,
                              const DenseLoadConfig& cfg = {});
    weights::Dense load_dense_stacked(std::span<const StackedPart> parts, int cols,
                                      const DenseLoadConfig& cfg = {});
    weights::Dense load_dense_stacked(std::initializer_list<StackedPart> parts, int cols,
                                      const DenseLoadConfig& cfg = {}) {
        return load_dense_stacked(std::span<const StackedPart>(parts.begin(), parts.size()), cols,
                                  cfg);
    }

    weights::Expert load_moe_experts(const MoeLoadSpec& spec);
    kernels::moe::ExpertLora load_experts_lora(int layer_idx, int moe_inter, int hidden);

  private:
    bool any_staging_allocated() const noexcept;
    void* acquire_stage(cuda::DeviceBuffer& retained, std::size_t need_bytes, std::size_t cap_bytes,
                        cuda::DeviceBuffer& temp_out);
    void append_fp8_row_scales(std::string_view sc_name, int rows, std::string_view tag,
                               std::vector<float>& out);
    weights::Dense load_stacked_float(std::span<const StackedPart> parts, int cols,
                                      std::optional<weights::DenseFormat> force_fmt);
    weights::Dense try_load_fp8(std::span<const StackedPart> parts, int cols,
                                std::optional<weights::DenseFormat> force_fmt,
                                bool block_only = false);
    weights::Dense upload_fp8_to_mxfp8(std::span<const StackedPart> parts, int total_rows, int cols,
                                       std::span<const float> scales, weights::DenseFormat src_fmt,
                                       model::DensePlanes::Buffers dst);
    weights::Dense stage_nvfp4_dense(const checkpoint::TensorInfo& tp,
                                     const checkpoint::TensorInfo& ts, int rows, int cols,
                                     float global_scale,
                                     const std::function<void*(std::size_t)>& acquire);
    weights::Dense load_nvfp4_dense(const model::Nvfp4DenseNames& nv, int rows, int cols,
                                    bool repack_to_fp8, bool allow_swizzle);
    void dequant_nvfp4_to_bf16(const model::Nvfp4DenseNames& nv, int rows, int cols, void* wbf_ptr,
                               const lora::FoldLayout::Buffers& buffers);
    void dequant_fp8_to_bf16(const checkpoint::TensorInfo& tw, int rows, int cols,
                             std::span<const float> scales, weights::DenseFormat src_fmt,
                             std::string_view tag, void* wbf_ptr,
                             const lora::FoldLayout::Buffers& buffers);
    weights::Dense load_dense_lora(std::string_view name, int rows, int cols,
                                   std::optional<weights::DenseFormat> force_fmt);

    weights::Dense upload_s8tc(std::span<const model::QuantizedProjection::Part> parts,
                               const model::QuantizedProjection& layout);
    weights::Dense upload_q8_split(std::span<const model::QuantizedProjection::Part> parts,
                                   const model::QuantizedProjection& layout);
    weights::Dense upload_fp8_repack(std::span<const model::QuantizedProjection::Part> parts,
                                     const model::QuantizedProjection& layout);

    const checkpoint::Bundle& bundle_;
    cuda::Uploader& uploader_;
    cuda::Heap& heap_;
    Stream stream_;
    weights::DenseFormat target_dense_;
    bool dense_fp8_repack_ = false;
    bool allow_nvfp4_lt_ = false;
    bool is_gguf_ = false;
    std::string hf_prefix_;
    const lora::Stack* lora_stack_ = nullptr;

    std::vector<cuda::UploadSlice> pending_slices_;
    std::vector<cuda::HostReadSlice> pending_host_;
    std::vector<model::Nvfp4SwizzleJob> pending_nvfp4_swizzle_;
    model::HostStage host_stage_;

    cuda::DeviceBuffer quant_stage_;
    cuda::DeviceBuffer s8tc_stage_;
    cuda::DeviceBuffer exl3_stage_;
    lora::FoldArena fold_arena_;

    std::vector<std::byte> nvfp4_raw_;
    std::vector<std::uint8_t> nvfp4_codes_;
    std::vector<std::uint8_t> nvfp4_scales_;

    std::unordered_set<std::string> lora_applied_;
    int lora_tensors_ = 0;
    std::size_t lora_bytes_ = 0;
    bool staging_ever_allocated_ = false;
};
static_assert(!std::is_polymorphic_v<Loader>);

}  // namespace seppia::models
