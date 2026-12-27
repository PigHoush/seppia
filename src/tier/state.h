#pragma once

#include <cstddef>
#include <cstdint>

namespace seppia::tier {

enum class BlockState : uint8_t {
    Empty = 0,
    Staging = 1,
    ResidentL1 = 2,
    SpillingL2 = 3,
    ResidentL2 = 4,
    SpillingL3 = 5,
    ResidentL3 = 6,
    Restoring = 7,
    Tombstoned = 8,
    Poisoned = 9,
};

inline constexpr std::size_t k_block_state_count = 10;
static_assert(static_cast<uint8_t>(BlockState::Empty) == 0);
static_assert(static_cast<uint8_t>(BlockState::Poisoned) + 1 == k_block_state_count);

constexpr bool is_restorable_block(BlockState state) noexcept {
    switch (state) {
        case BlockState::ResidentL1:
        case BlockState::ResidentL2:
        case BlockState::ResidentL3:
            return true;
        case BlockState::Empty:
        case BlockState::Staging:
        case BlockState::SpillingL2:
        case BlockState::SpillingL3:
        case BlockState::Restoring:
        case BlockState::Tombstoned:
        case BlockState::Poisoned:
            return false;
    }
    return false;
}

}  // namespace seppia::tier
