//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#pragma once

/// @file OperandOverlap.hpp
/// @brief The library's overlap rule under the names the graph operations use, and its form for several results.

#include <Einsums/Config/Namespace.hpp>
#include <Einsums/Errors/ThrowException.hpp>
#include <Einsums/TensorImpl/OperandOverlap.hpp>

#include <stdexcept>

EINSUMS_NAMESPACE_BEGIN(compute_graph::detail)

using einsums::detail::provably_overlap;
using einsums::detail::refuse_overlap;
using einsums::detail::refuse_partial_overlap;
using einsums::detail::same_layout;

/// @brief Throw when two results of one operation provably share an element.
/// @param[in] operation What to name in the message.
/// @param[in] first One result.
/// @param[in] rest The others.
/// @throws std::invalid_argument when any two overlap.
template <typename First, typename... Rest>
void refuse_shared_results(char const *operation, First const &first, Rest const &...rest) {
    if ((provably_overlap(first, rest) || ...)) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "{}: two of the results share storage.", operation);
    }
    if constexpr (sizeof...(Rest) > 1) {
        refuse_shared_results(operation, rest...);
    }
}

EINSUMS_NAMESPACE_END(compute_graph::detail)
