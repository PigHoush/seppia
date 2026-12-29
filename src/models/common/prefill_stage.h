#pragma once

#include "cuda/buffer.h"
#include "cuda/stream.h"
#include "nn/batch.h"
#include "seppia/spec.h"

#include <array>
#include <cstdint>
#include <span>

namespace seppia::models {

class PinnedTokenRing {
  public:
    PinnedTokenRing() = default;
    ~PinnedTokenRing() noexcept;

    PinnedTokenRing(const PinnedTokenRing&) = delete;
    PinnedTokenRing& operator=(const PinnedTokenRing&) = delete;
    PinnedTokenRing(PinnedTokenRing&& other) noexcept;
    PinnedTokenRing& operator=(PinnedTokenRing&& other) noexcept;

    void init(int cap_tokens, const char* fallback_note);
    void upload(std::int32_t* dst_dev, std::span<const std::int32_t> tokens, Stream stream,
                const char* fallback_note);
    void upload_slices(std::int32_t* dst_dev,
                       std::span<const std::span<const std::int32_t>> slices, Stream stream,
                       const char* fallback_note);
    void drain();
    void teardown() noexcept;

    bool is_ready() const noexcept {
        return cap_tokens_ > 0 && slots_[0] != nullptr && slots_[1] != nullptr;
    }
    int capacity_tokens() const noexcept { return cap_tokens_; }

  private:
    cuda::PinnedHost buf_;
    std::array<std::int32_t*, 2> slots_{nullptr, nullptr};
    std::array<cuda::Event, 2> done_;
    std::array<bool, 2> in_flight_{false, false};
    int next_slot_ = 0;
    int cap_tokens_ = 0;
};

struct DrafterPrefillArgs {
    spec::Drafter* drafter = nullptr;
    std::span<const std::int32_t> tokens{};
    std::span<const nn::PrefillSlotSlice> slices{};
    const std::uint16_t* taps_dev = nullptr;
    int tap_row_elems = 0;
    int slot_id = 0;
    int pos0 = 0;
    int tail_begin = 0;
    bool force_slot_api = false;
    Stream stream = nullptr;
};

void notify_drafter_prefill(const DrafterPrefillArgs& args);

}  // namespace seppia::models
