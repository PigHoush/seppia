#pragma once

#include "kernels/common/slot_input.h"
#include "kernels/common/tree_spec.h"
#include "models/common/batch.h"
#include "seppia/types.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>
#include <utility>

namespace seppia::models::spec {

struct PendingCommitStaging;

struct PendingSoloUpload {
    const kernels::TreeCommit* commit_dev = nullptr;
    int bank = 0;
    int64_t pos0 = 0;
    int count = 0;
};
static_assert(std::is_trivially_copyable_v<PendingSoloUpload>);
static_assert(!std::is_polymorphic_v<PendingSoloUpload>);

struct PendingBatchUpload {
    const kernels::SlotInput* slots_dev = nullptr;
    const int32_t* accepted_dev = nullptr;
    const kernels::SlotTreeCommit* commits_dev = nullptr;
    int bank = 0;
    int bucket_slots = 0;
    int active_count = 0;
    int max_rows = 0;
    bool has_trees = false;
    std::span<const kernels::SlotInput> host_slots{};
    std::span<const int32_t> host_accepted{};
};
static_assert(!std::is_polymorphic_v<PendingBatchUpload>);

class PendingCommits {
  public:
    PendingCommits() noexcept = default;
    ~PendingCommits() noexcept;

    PendingCommits(const PendingCommits&) = delete;
    PendingCommits& operator=(const PendingCommits&) = delete;
    PendingCommits(PendingCommits&& other) noexcept;
    PendingCommits& operator=(PendingCommits&& other) noexcept;

    void init(int max_slots, Stream stream);
    void wait_h2d_done();
    void reset() noexcept;

    bool is_initialized() const noexcept { return staging_ != nullptr; }
    bool has_pending() const noexcept { return solo_active_ || batch_active_; }
    bool solo_active() const noexcept { return solo_active_; }
    bool batch_active() const noexcept { return batch_active_; }
    bool batch_has_trees() const noexcept { return batch_has_trees_; }
    int cur_bank() const noexcept { return cur_bank_; }
    int next_bank() const noexcept { return cur_bank_ ^ 1; }
    int batch_bucket_slots() const noexcept { return batch_bucket_slots_; }
    int batch_active_count() const noexcept { return batch_active_count_; }
    int batch_max_rows() const noexcept { return batch_max_rows_; }
    int64_t solo_pos0() const noexcept { return solo_pos0_; }
    const kernels::TreeCommit& solo_commit() const noexcept { return solo_commit_; }

    std::span<const kernels::SlotInput> batch_slots() const noexcept {
        return {batch_slots_.data(), static_cast<std::size_t>(batch_bucket_slots_)};
    }
    std::span<const int32_t> batch_accepted() const noexcept {
        return {batch_accepted_.data(), static_cast<std::size_t>(batch_bucket_slots_)};
    }
    std::span<const kernels::SlotTreeCommit> batch_commits() const noexcept {
        return {batch_commits_.data(), static_cast<std::size_t>(batch_bucket_slots_)};
    }

    bool can_fold_batch(std::span<const kernels::SlotInput> next_slots, bool next_has_trees,
                        int max_tree_nodes) const noexcept;

    void arm_solo(int bank, const kernels::TreeCommit& commit, int64_t pos0 = 0) noexcept;
    void arm_batch(int bank, int bucket_slots, int active_count, bool has_trees, int max_rows,
                   std::span<const kernels::SlotInput> slots, std::span<const int32_t> accepted,
                   std::span<const kernels::SlotTreeCommit> commits) noexcept;

    void fill_folded_batch_inputs(int32_t* prev_offsets, int32_t* prev_accepted,
                                  kernels::SlotTreeCommit* prev_commits,
                                  int max_tree_nodes) const noexcept;

    template <class SoloKernelFn, class BatchKernelFn>
    void flush(Stream stream, SoloKernelFn&& solo_fn, BatchKernelFn&& batch_fn) {
        if (!solo_active_ && !batch_active_) return;
        const bool was_solo = solo_active_;
        const bool was_batch = batch_active_;
        const bool was_trees = batch_has_trees_;
        const int bank = cur_bank_ & 1;
        const int bucket_slots = batch_bucket_slots_;
        const int active_count = batch_active_count_;
        const int max_rows = batch_max_rows_;
        const int64_t pos0 = solo_pos0_;
        const kernels::TreeCommit commit = solo_commit_;
        std::array<kernels::SlotInput, k_max_active_slots> slots{};
        std::array<int32_t, k_max_active_slots> accepted{};
        std::array<kernels::SlotTreeCommit, k_max_active_slots> commits{};
        if (was_batch && bucket_slots > 0) {
            const auto n = static_cast<std::size_t>(bucket_slots);
            for (std::size_t i = 0; i < n; ++i) {
                slots[i] = batch_slots_[i];
                accepted[i] = batch_accepted_[i];
                if (was_trees) commits[i] = batch_commits_[i];
            }
        }
        reset();

        if (was_solo && commit.count > 0) {
            const PendingSoloUpload upload = upload_solo(stream, bank, commit, pos0);
            solo_fn(upload);
        } else if (was_batch && bucket_slots > 0) {
            const auto n = static_cast<std::size_t>(bucket_slots);
            const PendingBatchUpload upload = upload_batch(
                stream, bank, bucket_slots, active_count, max_rows, was_trees,
                std::span<const kernels::SlotInput>(slots.data(), n),
                std::span<const int32_t>(accepted.data(), n),
                was_trees ? std::span<const kernels::SlotTreeCommit>(commits.data(), n)
                          : std::span<const kernels::SlotTreeCommit>{});
            batch_fn(upload);
        }
    }

  private:
    PendingSoloUpload upload_solo(Stream stream, int bank, const kernels::TreeCommit& commit,
                                  int64_t pos0);
    PendingBatchUpload upload_batch(Stream stream, int bank, int bucket_slots, int active_count,
                                    int max_rows, bool has_trees,
                                    std::span<const kernels::SlotInput> slots,
                                    std::span<const int32_t> accepted,
                                    std::span<const kernels::SlotTreeCommit> commits);
    void release_staging() noexcept;

    PendingCommitStaging* staging_ = nullptr;
    void (*destroy_staging_)(PendingCommitStaging*) noexcept = nullptr;
    bool solo_active_ = false;
    bool batch_active_ = false;
    bool batch_has_trees_ = false;
    int cur_bank_ = 0;
    int batch_bucket_slots_ = 0;
    int batch_active_count_ = 0;
    int batch_max_rows_ = 0;
    int64_t solo_pos0_ = 0;
    kernels::TreeCommit solo_commit_{};
    std::array<kernels::SlotInput, k_max_active_slots> batch_slots_{};
    std::array<int32_t, k_max_active_slots> batch_accepted_{};
    std::array<kernels::SlotTreeCommit, k_max_active_slots> batch_commits_{};
};

static_assert(!std::is_polymorphic_v<PendingCommits>);

}  // namespace seppia::models::spec
