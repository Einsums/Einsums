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

#include <concepts>
#include <cstddef>
#include <initializer_list>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <vector>

EINSUMS_NAMESPACE_BEGIN(compute_graph::detail)

using einsums::detail::byte_region_of;
using einsums::detail::ByteRegion;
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

/// One operand role of an operation that runs many members at once: what to call it, and its region in every member.
struct MemberInputs {
    char const                 *role;
    std::span<ByteRegion const> regions;
};

/// What a member may do with an input of its own that its output overlaps.
enum class OwnInput {
    Refused, ///< It reads elements it has written, so the overlap is refused.
    Judged,  ///< The kernel each member calls allows or refuses it, as it does for a single call.
};

/**
 * @brief Refuse a run of members in which an output provably overlaps another output or an input.
 *
 * The members run at once and in no order, so an output has to stay clear of every other output and of the inputs of
 * every other member. Provable means what it means for a single operation: see @ref einsums::detail::provably_overlap.
 *
 * Takes n log n steps for n members, because comparing every pair is too slow for runs of tens of thousands.
 *
 * @param[in] op      The operation's name, for the message.
 * @param[in] outputs The output of every member.
 * @param[in] inputs  The inputs, by role.
 * @param[in] own     Whether a member's own inputs count.
 * @throws std::invalid_argument When two of them provably share an element.
 */
EINSUMS_EXPORT void refuse_member_overlap(char const *op, std::span<ByteRegion const> outputs, std::initializer_list<MemberInputs> inputs,
                                          OwnInput own);

/// The region of each of @p count members' operands. @p operand takes a member's index and returns the operand, or its
/// region where the member does not read all of it.
template <typename F>
[[nodiscard]] std::vector<ByteRegion> member_regions(std::size_t count, F const &operand) {
    std::vector<ByteRegion> regions;
    regions.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        if constexpr (std::same_as<std::remove_cvref_t<decltype(operand(i))>, ByteRegion>) {
            regions.push_back(operand(i));
        } else {
            regions.push_back(byte_region_of(operand(i)));
        }
    }
    return regions;
}

/// @ref refuse_member_overlap for members that each run a single operation's kernel, which judges their own inputs.
/// @param[in] op    The operation's name, for the message.
/// @param[in] count How many members there are.
/// @param[in] c_of  From a member's index to its output.
/// @param[in] in_of From a member's index to each of its inputs, called A and B in this order.
template <typename COf, typename... InOf>
void refuse_overlap_among_members(char const *op, std::size_t count, COf const &c_of, InOf const &...in_of) {
    static_assert(sizeof...(InOf) == 1 || sizeof...(InOf) == 2);
    if (count < 2) {
        return; // a run of one is the single operation
    }
    auto const refuse = [&](std::vector<ByteRegion> const &c, auto const &...in) {
        char const *const names[] = {"A", "B"};
        std::size_t       at      = 0;
        refuse_member_overlap(op, c, {MemberInputs{.role = names[at++], .regions = in}...}, OwnInput::Judged);
    };
    refuse(member_regions(count, c_of), member_regions(count, in_of)...);
}

EINSUMS_NAMESPACE_END(compute_graph::detail)
