//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#pragma once

#include <Einsums/Config/ExportDefinitions.hpp>
#include <Einsums/Config/Namespace.hpp>
#include <Einsums/PackedGemm/ContractionKey.hpp>

#include <cstddef>
#include <functional>
#include <memory>
#include <string>
#include <vector>

EINSUMS_NAMESPACE_BEGIN(compute_graph)

/**
 * @brief Scratch storage for a convergence accelerator's history, outside memory.
 *
 * It holds a fixed number of slots, each with one vector of every length it was opened for, and a slot is written again as often as its
 * snapshot is replaced. What it holds goes with the object: a store is no checkpoint, and it removes its file when it is destroyed.
 *
 * The module that knows the storage implements it and hands a factory to @ref register_history_store, as ``TensorIO`` does for ``.etn``
 * files.
 * @versionadded{2.0.0}
 */
class HistoryStore {
  public:
    HistoryStore()                                = default;
    HistoryStore(HistoryStore const &)            = delete;
    HistoryStore &operator=(HistoryStore const &) = delete;
    HistoryStore(HistoryStore &&)                 = delete;
    HistoryStore &operator=(HistoryStore &&)      = delete;
    virtual ~HistoryStore()                       = default;

    /// Read @p count elements of a slot's vector, from element @p first on.
    virtual void read(std::size_t slot, std::size_t vector, std::size_t first, std::size_t count, void *into) const = 0;

    /// Write @p count elements of a slot's vector, from element @p first on.
    virtual void write(std::size_t slot, std::size_t vector, std::size_t first, std::size_t count, void const *from) = 0;

    /// Where the history is, for messages.
    [[nodiscard]] virtual std::string const &path() const = 0;
};

/// Opens a store of @p slots slots, each with a vector of every length in @p lengths, in elements of @p dtype.
using HistoryStoreFactory =
    std::function<std::unique_ptr<HistoryStore>(packed_gemm::ScalarType dtype, std::size_t slots, std::vector<std::size_t> const &lengths)>;

/// Name the factory @ref open_history_store calls. Do it once, from a namespace-scope initializer.
/// @throws std::invalid_argument When @p factory is empty or one is registered already.
/// @versionadded{2.0.0}
EINSUMS_EXPORT void register_history_store(HistoryStoreFactory factory);

/// Open a store through the registered factory.
/// @throws std::logic_error When there is none.
/// @versionadded{2.0.0}
[[nodiscard]] EINSUMS_EXPORT std::unique_ptr<HistoryStore> open_history_store(packed_gemm::ScalarType dtype, std::size_t slots,
                                                                              std::vector<std::size_t> const &lengths);

EINSUMS_NAMESPACE_END(compute_graph)
