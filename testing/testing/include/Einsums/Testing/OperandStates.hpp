//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#pragma once

#include <Einsums/Config/Namespace.hpp>
#include <Einsums/Tensor/Tensor.hpp>

#include <array>
#include <cstddef>
#include <string>
#include <utility>

EINSUMS_NAMESPACE_BEGIN(testing)

/// Calls @p f(state, tensor) with a tensor of extents @p dims in each state that has no elements to use:
/// deferred, released, moved from, and default-constructed.
///
/// An operation has to refuse every one of them. None is a valid empty tensor, which has storage for the
/// elements it does not have; see @ref layout_shapes for one of those.
template <typename T, std::size_t Rank, typename F>
void for_each_state_without_elements(std::array<std::size_t, Rank> const &dims, F &&f) {
    using TensorType = Tensor<T, Rank>;
    auto const make  = [&](auto &&...tag) {
        return std::apply([&](auto... dim) { return TensorType(std::forward<decltype(tag)>(tag)..., "operand", dim...); }, dims);
    };

    TensorType deferred = make(typename TensorType::DeferredAlloc{});
    f(std::string("deferred"), deferred);

    TensorType released = make();
    released.release();
    f(std::string("released"), released);

    TensorType       moved = make();
    TensorType const taken = std::move(moved);
    f(std::string("moved from"), moved); // NOLINT(bugprone-use-after-move): the state under test

    TensorType unset;
    f(std::string("default-constructed"), unset);
}

EINSUMS_NAMESPACE_END(testing)
