//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#pragma once

/// @file OperandOverlap.hpp
/// @brief Whether two operands provably share elements, and the refusals built on it.
///
/// One rule for every operation that writes while it reads. Operands are anything with ``data()``, ``dim(d)`` and
/// ``stride(d)``: a TensorImpl, a dense tensor or a view.

#include <Einsums/Config/Namespace.hpp>
#include <Einsums/Errors/ThrowException.hpp>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

EINSUMS_NAMESPACE_BEGIN(detail)

/// The rank of @p t: its own at run time, or the one its type names.
template <typename X>
[[nodiscard]] constexpr std::size_t operand_rank(X const &t) {
    if constexpr (requires { t.rank(); }) {
        return t.rank();
    } else {
        return X::Rank;
    }
}

/// The bytes an operand's elements span, and whether they fill that span without gaps.
struct ByteRegion {
    unsigned char const *lo{nullptr};  ///< The first byte of the first element.
    unsigned char const *hi{nullptr};  ///< One past the last byte of the last element.
    bool                 contiguous{}; ///< Whether every element in the span belongs to the operand.
    bool                 empty{};      ///< Whether the operand has no elements.
    bool                 placed{};     ///< Whether the operand has storage, so that its address means something.
};

/// The region of @p n adjacent elements starting at @p data.
template <typename T>
[[nodiscard]] ByteRegion byte_region_of(T const *data, std::size_t n) {
    auto const *lo = reinterpret_cast<unsigned char const *>(data);
    return {.lo = lo, .hi = lo + n * sizeof(T), .contiguous = true, .empty = n == 0, .placed = true};
}

/// @brief The byte region of @p t.
/// @param[in] t A dense tensor, view or TensorImpl.
/// @return Its span in bytes; empty when any extent is zero.
template <typename X>
[[nodiscard]] ByteRegion byte_region_of(X const &t) {
    using T            = std::remove_cvref_t<decltype(*t.data())>;
    auto const *lo     = reinterpret_cast<unsigned char const *>(t.data());
    std::size_t last   = 0;
    std::size_t nelems = 1;
    // A tensor with no storage yet points at address 1, and a view of one at a whole number of elements past it. No
    // element lies at such an address.
    bool const placed = lo != nullptr && reinterpret_cast<std::uintptr_t>(lo) % alignof(T) == 0;
    for (std::size_t d = 0; d < operand_rank(t); d++) {
        std::size_t const extent = t.dim(d);
        if (extent == 0) {
            return {.lo = lo, .hi = lo, .contiguous = true, .empty = true, .placed = placed};
        }
        last += (extent - 1) * t.stride(d);
        nelems *= extent;
    }
    return {.lo = lo, .hi = lo + (last + 1) * sizeof(T), .contiguous = last + 1 == nelems, .empty = false, .placed = placed};
}

/**
 * @brief Whether two regions provably share an element.
 *
 * Interval overlap alone is not proof: disjoint column-major slices of one parent interleave in
 * memory without sharing an element. So only two shapes count as overlap: both regions are
 * contiguous and intersect, or both start at the same byte. Regions are compared in bytes, so
 * operands of different element types are handled alike.
 */
[[nodiscard]] inline bool provably_overlap(ByteRegion const &a, ByteRegion const &b) {
    if (a.empty || b.empty || !(a.lo < b.hi && b.lo < a.hi)) {
        return false;
    }
    return (a.contiguous && b.contiguous) || a.lo == b.lo;
}

/**
 * @brief Whether @p x and @p y provably share an element.
 *
 * A tensor declared on a graph has no storage until a replay gives it some. Nothing about its elements is provable
 * before that but that one operand is the other, so the check has to run again where the storage exists.
 *
 * @param[in] x One operand.
 * @param[in] y The other.
 * @return True when they provably share storage.
 */
template <typename X, typename Y>
[[nodiscard]] bool provably_overlap(X const &x, Y const &y) {
    ByteRegion const a = byte_region_of(x);
    ByteRegion const b = byte_region_of(y);
    if (!a.placed || !b.placed) {
        return !a.empty && static_cast<void const *>(&x) == static_cast<void const *>(&y);
    }
    return provably_overlap(a, b);
}

/**
 * @brief Whether @p x and @p y are the same elements in the same order.
 *
 * The one aliasing an element-wise kernel can tolerate: each element is read immediately before
 * its own write and never again.
 *
 * @param[in] x One operand.
 * @param[in] y The other.
 * @return True when they start at the same byte with the same element size, rank, extents and
 *         strides. The stride of an axis holding one element does not count: nothing steps along it.
 */
template <typename X, typename Y>
[[nodiscard]] bool same_layout(X const &x, Y const &y) {
    if (static_cast<void const *>(x.data()) != static_cast<void const *>(y.data()) || sizeof(*x.data()) != sizeof(*y.data()) ||
        operand_rank(x) != operand_rank(y)) {
        return false;
    }
    for (std::size_t d = 0; d < operand_rank(x); d++) {
        if (x.dim(d) != y.dim(d) || (x.dim(d) != 1 && x.stride(d) != y.stride(d))) {
            return false;
        }
    }
    return true;
}

/**
 * @brief Refuses an output that provably overlaps an input, for an operation that reads elements it has already written.
 *
 * @param[in] op   The operation's name, for the message.
 * @param[in] role Which input, for the message.
 * @param[in] out  The output.
 * @param[in] in   The input.
 * @throws std::invalid_argument When they provably share an element.
 */
template <typename Out, typename In>
void refuse_overlap(char const *op, char const *role, Out const &out, In const &in) {
    if (provably_overlap(out, in)) [[unlikely]] {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument,
                                "{}: the output overlaps {}, which would be read after parts of it were overwritten; pass a separate "
                                "output, or copy the input first",
                                op, role);
    }
}

/**
 * @brief Refuses an output that provably overlaps an input without being it, for an element-wise operation.
 *
 * @param[in] op   The operation's name, for the message.
 * @param[in] role Which input, for the message.
 * @param[in] out  The output.
 * @param[in] in   The input.
 * @throws std::invalid_argument When they provably share an element and are not the same elements in the same order.
 */
template <typename Out, typename In>
void refuse_partial_overlap(char const *op, char const *role, Out const &out, In const &in) {
    if (provably_overlap(out, in) && !same_layout(out, in)) [[unlikely]] {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument,
                                "{}: the output overlaps {} without being the same tensor; an in-place call must pass the very same "
                                "tensor or view, and anything else needs a separate output",
                                op, role);
    }
}

EINSUMS_NAMESPACE_END(detail)
