#include "models/common/spec/pending_commits.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>

namespace seppia::models::spec {

PendingCommits::~PendingCommits() noexcept { release_staging(); }

PendingCommits::PendingCommits(PendingCommits&& other) noexcept
    : staging_(std::exchange(other.staging_, nullptr)),
      destroy_staging_(std::exchange(other.destroy_staging_, nullptr)),
      solo_active_(std::exchange(other.solo_active_, false)),
      batch_active_(std::exchange(other.batch_active_, false)),
      batch_has_trees_(std::exchange(other.batch_has_trees_, false)),
      cur_bank_(std::exchange(other.cur_bank_, 0)),
      batch_bucket_slots_(std::exchange(other.batch_bucket_slots_, 0)),
      batch_active_count_(std::exchange(other.batch_active_count_, 0)),
      batch_max_rows_(std::exchange(other.batch_max_rows_, 0)),
      solo_pos0_(std::exchange(other.solo_pos0_, 0)),
      solo_commit_(std::exchange(other.solo_commit_, kernels::TreeCommit{})),
      batch_slots_(other.batch_slots_),
      batch_accepted_(other.batch_accepted_),
      batch_commits_(other.batch_commits_) {}

PendingCommits& PendingCommits::operator=(PendingCommits&& other) noexcept {
    if (this == &other) return *this;
    release_staging();
    staging_ = std::exchange(other.staging_, nullptr);
    destroy_staging_ = std::exchange(other.destroy_staging_, nullptr);
    solo_active_ = std::exchange(other.solo_active_, false);
    batch_active_ = std::exchange(other.batch_active_, false);
    batch_has_trees_ = std::exchange(other.batch_has_trees_, false);
    cur_bank_ = std::exchange(other.cur_bank_, 0);
    batch_bucket_slots_ = std::exchange(other.batch_bucket_slots_, 0);
    batch_active_count_ = std::exchange(other.batch_active_count_, 0);
    batch_max_rows_ = std::exchange(other.batch_max_rows_, 0);
    solo_pos0_ = std::exchange(other.solo_pos0_, 0);
    solo_commit_ = std::exchange(other.solo_commit_, kernels::TreeCommit{});
    batch_slots_ = other.batch_slots_;
    batch_accepted_ = other.batch_accepted_;
    batch_commits_ = other.batch_commits_;
    return *this;
}

void PendingCommits::release_staging() noexcept {
    if (staging_ != nullptr && destroy_staging_ != nullptr) {
        destroy_staging_(staging_);
    }
    staging_ = nullptr;
    destroy_staging_ = nullptr;
}

void PendingCommits::reset() noexcept {
    solo_active_ = false;
    batch_active_ = false;
    batch_has_trees_ = false;
    cur_bank_ = 0;
    batch_bucket_slots_ = 0;
    batch_active_count_ = 0;
    batch_max_rows_ = 0;
    solo_pos0_ = 0;
    solo_commit_ = {};
}

bool PendingCommits::can_fold_batch(std::span<const kernels::SlotInput> next_slots,  // dead-wiring-ok: stage2-family-api
                                    bool next_has_trees, int max_tree_nodes) const noexcept {
    if (!batch_active_) return true;
    if (batch_has_trees_ && !next_has_trees) return false;
    for (int pi = 0; pi < batch_bucket_slots_; ++pi) {
        const int32_t slot_id = batch_slots_[static_cast<std::size_t>(pi)].slot_id;
        const int32_t acc = batch_accepted_[static_cast<std::size_t>(pi)];
        if (slot_id < 0 || acc <= 0) continue;
        if (next_has_trees && max_tree_nodes > 0 && acc > max_tree_nodes) return false;
        bool found = false;
        for (const auto& ns : next_slots) {
            if (ns.slot_id == slot_id) {
                found = true;
                break;
            }
        }
        if (!found) return false;
    }
    if ((cur_bank_ & 1) == 1) {
        for (const auto& ns : next_slots) {
            if (ns.slot_id < 0) continue;
            bool was_present = false;
            for (int pi = 0; pi < batch_bucket_slots_; ++pi) {
                if (batch_slots_[static_cast<std::size_t>(pi)].slot_id == ns.slot_id) {
                    was_present = true;
                    break;
                }
            }
            if (!was_present) return false;
        }
    }
    return true;
}

void PendingCommits::arm_solo(int bank, const kernels::TreeCommit& commit, int64_t pos0) noexcept {  // dead-wiring-ok: stage2-family-api
    solo_active_ = commit.count > 0;
    batch_active_ = false;
    batch_has_trees_ = false;
    cur_bank_ = bank & 1;
    batch_bucket_slots_ = 0;
    batch_active_count_ = 0;
    batch_max_rows_ = 0;
    solo_pos0_ = pos0;
    solo_commit_ = commit;
}

void PendingCommits::arm_batch(int bank, int bucket_slots, int active_count, bool has_trees,  // dead-wiring-ok: stage2-family-api
                               int max_rows, std::span<const kernels::SlotInput> slots,
                               std::span<const int32_t> accepted,
                               std::span<const kernels::SlotTreeCommit> commits) noexcept {
    solo_active_ = false;
    const int n = std::clamp(bucket_slots, 0, k_max_active_slots);
    batch_active_ = (n > 0);
    batch_has_trees_ = has_trees && !commits.empty();
    cur_bank_ = bank & 1;
    batch_bucket_slots_ = n;
    batch_active_count_ = std::max(0, active_count);
    batch_max_rows_ = std::max(0, max_rows);
    solo_pos0_ = 0;
    solo_commit_ = {};
    for (int i = 0; i < n; ++i) {
        const auto idx = static_cast<std::size_t>(i);
        batch_slots_[idx] = idx < slots.size() ? slots[idx] : kernels::SlotInput{};
        batch_accepted_[idx] = idx < accepted.size() ? accepted[idx] : 0;
        batch_commits_[idx] =
            (batch_has_trees_ && idx < commits.size()) ? commits[idx] : kernels::SlotTreeCommit{};
    }
}

void PendingCommits::fill_folded_batch_inputs(int32_t* prev_offsets, int32_t* prev_accepted,  // dead-wiring-ok: stage2-family-api
                                              kernels::SlotTreeCommit* prev_commits,
                                              int max_tree_nodes) const noexcept {
    if (!batch_active_) return;
    for (int pi = 0; pi < batch_bucket_slots_; ++pi) {
        const auto idx = static_cast<std::size_t>(pi);
        const kernels::SlotInput& ps = batch_slots_[idx];
        const int32_t acc = batch_accepted_[idx];
        if (ps.slot_id < 0 || ps.slot_id >= k_max_active_slots || acc <= 0) continue;
        const auto sid = static_cast<std::size_t>(ps.slot_id);
        if (prev_offsets != nullptr) prev_offsets[sid] = ps.offset_rows;
        if (prev_accepted != nullptr) prev_accepted[sid] = acc;
        if (prev_commits != nullptr) {
            if (batch_has_trees_) {
                prev_commits[sid] = batch_commits_[idx];
            } else {
                kernels::SlotTreeCommit linear{};
                const int cap =
                    max_tree_nodes > 0
                        ? std::min({acc, max_tree_nodes, kernels::k_max_tree_nodes})
                        : std::min(acc, kernels::k_max_tree_nodes);
                linear.count = static_cast<int32_t>(cap);
                for (int k = 0; k < cap; ++k) linear.path[k] = static_cast<int8_t>(k);
                prev_commits[sid] = linear;
            }
        }
    }
}

}  // namespace seppia::models::spec
