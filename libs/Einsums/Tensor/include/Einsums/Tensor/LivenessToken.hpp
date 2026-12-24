//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#pragma once

#include <Einsums/Config/Namespace.hpp>

#include <atomic>
#include <memory>

EINSUMS_NAMESPACE_BEGIN(detail)

/**
 * @brief A token that lives as long as the object holding it, created on first request.
 *
 * A graph keeps a std::weak_ptr to the token of every tensor it captures, and so learns that the
 * tensor is gone without touching its memory. Threads capturing one const tensor into graphs of
 * their own ask for its token at the same time, so the first request publishes it atomically and
 * every caller gets the same one.
 *
 * The token names one object, not its contents: a copy or a move starts without one, and an
 * assignment keeps the destination's own.
 */
class LivenessToken {
  public:
    LivenessToken() noexcept = default;
    LivenessToken(LivenessToken const & /*other*/) noexcept {}
    LivenessToken(LivenessToken && /*other*/) noexcept {}
    LivenessToken &operator=(LivenessToken const & /*other*/) noexcept { return *this; } // NOLINT(bugprone-unhandled-self-assignment)
    LivenessToken &operator=(LivenessToken && /*other*/) noexcept { return *this; }
    ~LivenessToken() { delete _token.load(std::memory_order_acquire); }

    /// The token, created if this is the first request. Safe to call from several threads at once.
    [[nodiscard]] std::weak_ptr<void> get() const {
        std::shared_ptr<void> const *token = _token.load(std::memory_order_acquire);
        if (token == nullptr) {
            auto fresh = std::make_unique<std::shared_ptr<void> const>(std::make_shared<char>());
            // On failure `token` is the one another thread published, and ours is dropped.
            if (_token.compare_exchange_strong(token, fresh.get(), std::memory_order_acq_rel, std::memory_order_acquire)) {
                token = fresh.release();
            }
        }
        return *token;
    }

  private:
    /// Behind a pointer because libc++ has no std::atomic<std::shared_ptr>.
    mutable std::atomic<std::shared_ptr<void> const *> _token{nullptr};
};

EINSUMS_NAMESPACE_END(detail)
