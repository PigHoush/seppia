#pragma once

#include "lora/fold_layout.h"
#include "lora/lora.h"
#include "models/common/exl3_host.h"
#include "models/common/nvfp4_reorder.h"
#include "models/common/weight_layout.h"

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace seppia::lora {

struct GlobalAliasRule {
    std::string alias;
    std::string canonical;
    int row_offset = 0;
    bool transpose = false;
};

struct LayerAliasRule {
    std::string alias;
    std::string gguf_name;
    std::string hf_name;
    std::string fused_name;
    int fused_row_offset = 0;
    bool fuse_on_gguf = true;
    bool fuse_on_hf = false;
    std::uint32_t layer_mask_bit = 0;
};

struct AliasTable {
    const checkpoint::Bundle* bundle = nullptr;
    bool is_gguf = false;
    std::string hf_prefix;
    int num_layers = 0;
    std::vector<GlobalAliasRule> globals;
    std::vector<LayerAliasRule> layer_rules;
    std::function<std::uint32_t(int)> layer_kind_bit{};

    std::optional<Alias> resolve(std::string_view raw_key) const {
        const std::string_view key = strip_prefixes(strip_weight_suffix(raw_key));
        for (const GlobalAliasRule& g : globals) {
            if (key == g.alias) return Alias{g.canonical, g.row_offset, g.transpose};
        }
        int il = 0;
        std::string_view part;
        if (!parse_layer_key(key, num_layers, il, part)) return std::nullopt;
        const std::uint32_t kind_bit = layer_kind_bit ? layer_kind_bit(il) : 0u;
        const std::string gp = "blk." + std::to_string(il) + ".";
        const std::string hp = hf_prefix + "layers." + std::to_string(il) + ".";
        for (const LayerAliasRule& r : layer_rules) {
            if (part != r.alias) continue;
            if (r.layer_mask_bit != 0u && (r.layer_mask_bit & kind_bit) == 0u) continue;
            const bool try_fuse =
                !r.fused_name.empty() && ((is_gguf && r.fuse_on_gguf) || (!is_gguf && r.fuse_on_hf));
            if (try_fuse && bundle != nullptr) {
                const std::string fused_full = (is_gguf ? gp : hp) + r.fused_name;
                if (bundle->contains(fused_full)) {
                    return Alias{fused_full, r.fused_row_offset, false};
                }
            }
            const std::string& leaf = is_gguf ? r.gguf_name : r.hf_name;
            if (leaf.empty()) return std::nullopt;
            return Alias{(is_gguf ? gp : hp) + leaf, 0, false};
        }
        return std::nullopt;
    }

    static std::optional<Alias> resolve_cb(const void* ctx, std::string_view raw_key) {
        if (ctx == nullptr) return std::nullopt;
        return static_cast<const AliasTable*>(ctx)->resolve(raw_key);
    }
};
static_assert(!std::is_polymorphic_v<AliasTable>);

}  // namespace seppia::lora

namespace seppia::model {

inline std::size_t quantized_fold_source(const checkpoint::TensorInfo& src, int rows, int cols) {
    using S = weights::Storage;
    if (src.storage == S::nvfp4_ggml) {
        const auto chunk = nvfp4_chunk(rows, cols);
        return DensePlanes{chunk.codes, chunk.scales}.reserved_bytes();
    }
    const auto bytes = weights::storage_bytes(src.storage, checked::narrow<std::size_t>(cols),
                                               checked::narrow<std::size_t>(rows));
    SEPPIA_CHECK(bytes && *bytes && storage_to_dense(src.storage),
                 "unsupported LoRA base " + src.name);
    const auto split = src.storage == S::q8_0 ? split_q8_planes(rows, cols).payload_bytes() : 0;
    return DensePlanes{*bytes, split}.reserved_bytes();
}

inline lora::FoldLayout projection_fold_stage(const checkpoint::Bundle& bundle,
                                               const lora::Stack& stack, std::string_view key,
                                               int rows, int cols, std::size_t scratch) {
    using S = weights::Storage;
    const auto* target = lora::active_linear(stack, lora::Apply::fold, key);
    SEPPIA_CHECK(target && target->rows == rows && target->cols == cols && cols % 32 == 0,
                 "invalid LoRA projection shape for " + std::string(key));
    auto layout = lora::fold_layout(stack, lora::Apply::fold, key, scratch);
    layout.bf16_bytes = checked::mul(matrix_elements(rows, cols), sizeof(uint16_t));
    const auto stem = lora::strip_weight_suffix(key);
    const auto* src = bundle.find(key);
    if (!src || src->storage == S::u8) {
        if (const auto nv = detect_nvfp4_dense(bundle, stem)) {
            const auto payload = read_nvfp4_dense_source(bundle, *nv, rows, cols);
            layout.raw_bytes = DensePlanes{payload.packed.bytes, payload.scales.bytes}.reserved_bytes();
        } else {
            const std::string s(stem);
            exl3_dense_layout(bundle, stem, rows, cols);
            const DensePlanes packed{bundle.require(s + ".trellis").bytes,
                                     bundle.require(s + ".suh").bytes,
                                     bundle.require(s + ".svh").bytes};
            layout.raw_bytes = packed.reserved_bytes();
        }
    } else if (src->storage == S::fp8_e4m3) {
        const auto fp8 = detect_fp8_dense(bundle, *src, rows, cols);
        SEPPIA_CHECK(fp8, "missing FP8 LoRA scales for " + src->name);
        const auto scales = checked::mul(fp8_scale_count(fp8->format, rows, cols), sizeof(float));
        layout.raw_bytes = DensePlanes{src->bytes, scales}.reserved_bytes();
    } else {
        check_tensor(*src, {rows, cols});
        if (!weights::is_float_storage(src->storage)) {
            layout.raw_bytes = quantized_fold_source(*src, rows, cols);
        }
    }
    return layout;
}

}  // namespace seppia::model
