//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#pragma once

/// @file HostRead.hpp
/// @brief The check a graph capture places on reads of tensor memory from outside the graph.
///
/// While a graph is captured its operations are recorded, not run, so a tensor a recorded node
/// writes does not hold its values yet. Code that leaves the library (NumPy, through the buffer
/// protocol) is not recorded and would read whatever the storage holds. The capture belongs to the
/// ComputeGraph module and the tensors sit below it, so the capture installs its check here.

#include <Einsums/Config/ExportDefinitions.hpp>
#include <Einsums/Config/Namespace.hpp>

#include <cstddef>
#include <memory>
#include <span>
#include <string>

EINSUMS_NAMESPACE_BEGIN(detail)

struct StorageBase;

/// @brief One read of a tensor's memory by code outside the library, as the check sees it.
struct HostRead {
    void const                  *tensor{nullptr};  ///< The tensor or view object being read.
    std::weak_ptr<void>          token;            ///< Its liveness token.
    StorageBase const           *storage{nullptr}; ///< The storage block it reads, or null when it has none.
    void const                  *data{nullptr};    ///< Its first element.
    std::span<std::size_t const> dims;             ///< Extents, one per axis.
    std::span<std::size_t const> strides;          ///< Strides in elements, one per axis.
    std::size_t                  element_size{0};  ///< Size of one element in bytes.
    char const                  *what{""};         ///< What is being done, for the message.
    std::string const           *name{nullptr};    ///< The tensor's name, for the message.
};

/// @brief A check on host reads and the state it is called with. Empty outside a capture.
struct HostReadGuard {
    void (*check)(void *state, HostRead const &read){nullptr}; ///< Throws to refuse the read.
    void *state{nullptr};                                      ///< Passed to @ref check.
};

/// @brief The calling thread's guard. A capture is per thread, so the guard is too.
[[nodiscard]] EINSUMS_EXPORT HostReadGuard const &host_read_guard() noexcept;

/// @brief Replace the calling thread's guard; a default-constructed one removes it.
/// @param[in] guard The guard to install.
EINSUMS_EXPORT void set_host_read_guard(HostReadGuard guard) noexcept;

/**
 * @brief Throws when the graph this thread is capturing writes the memory @p tensor reads.
 *
 * Costs one null test outside a capture.
 *
 * @param[in] tensor The runtime tensor or view to read.
 * @param[in] what What is being done, for the message.
 */
template <typename Tensor>
void refuse_if_pending(Tensor const &tensor, char const *what) {
    HostReadGuard const &guard = host_read_guard();
    if (guard.check == nullptr) [[likely]] {
        return;
    }
    auto const &impl = tensor.impl();
    guard.check(guard.state, HostRead{.tensor       = &tensor,
                                      .token        = tensor.liveness_token(),
                                      .storage      = tensor.storage().get(),
                                      .data         = tensor.data(),
                                      .dims         = {impl.dims().data(), impl.dims().size()},
                                      .strides      = {impl.strides().data(), impl.strides().size()},
                                      .element_size = sizeof(typename Tensor::ValueType),
                                      .what         = what,
                                      .name         = &tensor.name()});
}

EINSUMS_NAMESPACE_END(detail)
