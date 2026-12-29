#pragma once

#include "cuda/stream.h"
#include "models/common/kv_lifecycle.h"
#include "models/common/model.h"
#include "nn/sampler.h"
#include "models/common/step.h"
#include "models/common/warm.h"
#include "models/deepseek/arch.h"
#include "models/deepseek/deepseek.h"
#include "models/deepseek/dspark.h"
#include "models/deepseek/load.h"
#include "models/deepseek/probe.h"
#include "models/deepseek/state.h"
#include "models/deepseek/vision.h"
#include "seppia/edit.h"
#include "spec/verify.h"
#include "vision/encode.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <variant>
#include <vector>

namespace seppia::models::deepseek {

class DeepseekVerify;

class Model final : public models::Model {
  public:
    Model(const RuntimeConfig& cfg, weights::edit::Plan edit_plan);
    ~Model() noexcept override;

    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;

    std::size_t vision_encode_scratch_bytes(std::span<const PromptImage> images) const override;
    std::unique_ptr<spec::Drafter> make_native_drafter(spec::Kind kind,
                                                       const spec::Settings& settings,
                                                       int max_ctx_tokens) override;
    void bind_drafter(spec::Drafter* drafter) override {
        drafter_ = drafter;
        sync_model_info();
    }
    void init_batch_pool(const mem::PoolConfig& cfg) override;
    void warm_graphs(std::span<const int> slot_buckets, std::span<const int> verify_row_buckets,
                     std::size_t vram_floor_bytes = 0) override;
    int resize_kv(const KvResizeRequest& req) override;
    void reset_slot(int32_t slot_id) override;
    void set_slot_modifiers(int32_t slot_id, const Sampling& sampling,
                            std::span<const int32_t> history_tokens) override;
    void copy_slot(nn::SlotRef dst, nn::SlotRef src) override;
    void update_kv_pages(const KvPageOp& op) override;
    nn::SlotSample sample_logits(const SampleRequest& req) override;
    nn::BatchOut step_batch(const nn::BatchRequest& req) override;
    bool describe_state_bundle(std::span<const int32_t> page_ids,
                               std::optional<nn::SlotRef> state_slot, StateBundle& out_bundle,
                               Stream prepare_stream = nullptr) override;
    bool restore_slot_state(nn::SlotRef state_slot, std::span<const int32_t> metadata,
                            Stream unpack_stream = nullptr) override;
    const float* step_logits(std::span<const int32_t> tokens, int pos) override;
    void prefill(std::span<const PrefillRequest> reqs, std::span<PrefillOut> out,
                 spec::Drafter* drafter = nullptr) override;
    using models::Model::prefill;
    spec::Stats run_spec_decode(const SpecRequest& req,
                                FunctionRef<bool(std::span<const int32_t>)> on_tokens) override;
    void clear_caches(bool graphs_only = false) override;

    std::size_t graph_cache_size() const noexcept {  // dead-wiring-ok: test-hook
        return step_graphs_.size();
    }

  private:
    friend class DeepseekVerify;

    void sync_model_info() noexcept;
    nn::BatchSpec build_batch_spec() const noexcept;
    KvMemoryStats compute_kv_memory_stats() const noexcept;
    void reset_all_state();
    PrefillOut prefill_one(const PrefillRequest& req, spec::Drafter* drafter);
    void set_inputs(std::span<const int32_t> tokens, int position);
    const float* run_step(int m);
    const float* run_step_eager(int m);
    const float* run_step_impl(int m, bool allow_graph, bool record_verify_history = false);
    bool prepare_batch_step_state(const spec::BatchStepPlan& plan, Stream s);
    spec::VerifyStepOutcome spec_verify_step(const spec::VerifyStepRequest& req);
    PrefillOut prefill_layer_major(const PrefillRequest& req,
                                      const std::vector<vision::EncodedImage>& img_embs);
    nn::StepKey make_step_key(int m, bool record_taps, bool record_verify_history,
                                  int island = -1, int batch_bucket_slots = 1, bool is_paged = true,
                                  bool is_multi_slot = false) const noexcept;
    int max_compress_ratio() const noexcept;
    std::size_t estimate_slot_state_bytes(bool bf16_kv) const noexcept;
    std::size_t estimate_checkpoint_slot_bytes(bool bf16_kv) const noexcept;
    void reserve_state_engram_stages();
    void ensure_state();
    void ensure_spec_buffers();

    RuntimeConfig cfg_{};
    weights::edit::Plan edit_plan_{};
    Schedule schedule_{};
    cuda::OwnedStream stream_;
    std::unique_ptr<LoadedWeights> weights_;
    std::unique_ptr<RuntimeState> state_;
    std::unique_ptr<VisionEncoder> vision_;
    spec::Drafter* drafter_ = nullptr;
    kv::Format kv_format_ = kv::Format::fp8;
    int max_ctx_ = 0;
    uint64_t model_hash_ = 0;
    std::vector<int> verify_widths_{1, 2, 3, 4, 5};
    std::vector<int32_t> pending_tokens_;
    int pending_pos_ = 0;
    std::vector<int32_t> h_comp_len_stage_;
    std::vector<int32_t> h_post_comp_len_stage_;
    std::array<int64_t, 8> h_comp_pos64_stage_{};
    std::vector<int32_t> h_prefill_safe_toks_;
    std::vector<uint8_t> h_prefill_mask_;
    cuda::DeviceBuffer q8_workspace_;
    mutable nn::SlotSampler sampler_;
    cuda::GraphCache<nn::StepKey> step_graphs_{128};
    spec::DraftCostModel solo_draft_cost_{};
    spec::DraftHostIo draft_host_io_;
    cuda::Arena spec_buf_dev_;
    cuda::PinnedHost spec_buf_host_;
    std::vector<std::byte> spec_buf_pageable_;
    nn::BitmaskBuf bitmask_buf_{};
    int32_t* spec_out_tokens_host_ = nullptr;
    int32_t* spec_out_accepted_host_ = nullptr;
    nn::SlotError* spec_out_error_host_ = nullptr;
    int max_slots_ = 1;
    int checkpoint_slots_ = 1;
    int reserved_kv_pages_ = 0;
    int init_kv_pages_ = 0;
    int mapped_kv_pages_ = 0;
    int device_index_ = 0;
    bool batch_pool_initialized_ = false;
};

}  // namespace seppia::models::deepseek
