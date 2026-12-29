#pragma once

#include <type_traits>
#include <utility>

namespace seppia::core {

template <class T>
class ScopedRestore {
  public:
    ScopedRestore(T& target, T next)
        : target_(target), saved_(std::exchange(target, std::move(next))) {}
    explicit ScopedRestore(T& target) : target_(target), saved_(target) {}

    ScopedRestore(const ScopedRestore&) = delete;
    ScopedRestore& operator=(const ScopedRestore&) = delete;
    ScopedRestore(ScopedRestore&&) = delete;
    ScopedRestore& operator=(ScopedRestore&&) = delete;

    ~ScopedRestore() noexcept { target_ = std::move(saved_); }

  private:
    T& target_;
    T saved_;
};

template <class T>
ScopedRestore(T&, T) -> ScopedRestore<T>;
template <class T>
ScopedRestore(T&) -> ScopedRestore<T>;

template <class Fn>
class [[nodiscard]] ScopeExit {
  public:
    explicit ScopeExit(Fn&& fn, bool active = true) noexcept(
        std::is_nothrow_move_constructible_v<Fn>)
        : fn_(std::move(fn)), active_(active) {}

    ScopeExit(const ScopeExit&) = delete;
    ScopeExit& operator=(const ScopeExit&) = delete;
    ScopeExit(ScopeExit&& other) noexcept(std::is_nothrow_move_constructible_v<Fn>)
        : fn_(std::move(other.fn_)), active_(std::exchange(other.active_, false)) {}
    ScopeExit& operator=(ScopeExit&&) = delete;

    ~ScopeExit() noexcept {
        if (!active_) return;
        try {
            fn_();
        } catch (...) {
        }
    }

    void arm() noexcept { active_ = true; }
    void dismiss() noexcept { active_ = false; }
    bool is_active() const noexcept { return active_; }

  private:
    Fn fn_;
    bool active_ = true;
};

template <class Fn>
ScopeExit(Fn&&, bool = true) -> ScopeExit<std::decay_t<Fn>>;

}  // namespace seppia::core
