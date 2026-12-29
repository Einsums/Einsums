//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#include <Einsums/ComputeGraph/HistoryStore.hpp>
#include <Einsums/Config/Namespace.hpp>
#include <Einsums/Errors/ThrowException.hpp>

#include <cstddef>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

EINSUMS_NAMESPACE_BEGIN(compute_graph)

namespace {
/// Set while the library loads and only read after that. A function's static, so that it exists before the initializer that sets it runs.
HistoryStoreFactory &registered_factory() {
    static HistoryStoreFactory factory;
    return factory;
}
} // namespace

void register_history_store(HistoryStoreFactory factory) {
    if (!factory) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "register_history_store: the factory is empty");
    }
    if (registered_factory()) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "register_history_store: a factory is already registered");
    }
    registered_factory() = std::move(factory);
}

std::unique_ptr<HistoryStore> open_history_store(packed_gemm::ScalarType dtype, std::size_t slots,
                                                 std::vector<std::size_t> const &lengths) {
    if (!registered_factory()) {
        EINSUMS_THROW_EXCEPTION(std::logic_error, "open_history_store: no module that can keep a history on disk is loaded");
    }
    return registered_factory()(dtype, slots, lengths);
}

EINSUMS_NAMESPACE_END(compute_graph)
