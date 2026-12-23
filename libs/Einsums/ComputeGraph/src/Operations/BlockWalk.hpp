//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#pragma once

/// @file BlockWalk.hpp
/// @brief A walk over an index space in blocks small enough to stay in cache.
///
/// An element-wise kernel that does more than one thing to an element runs each of them as a plain
/// loop over one block, which the compiler can vectorize, before it goes on to the next block.

#include <Einsums/Config/Namespace.hpp>
#include <Einsums/TensorImpl/TensorImpl.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <numeric>
#include <utility>
#include <vector>

#include "StridedWalk.hpp"

EINSUMS_NAMESPACE_BEGIN(compute_graph::detail)

/// How many elements a block holds. A double-precision formula with a handful of values alive at once
/// stays within a 64 KiB first-level cache.
inline constexpr std::size_t kBlockElements = 1024;

/**
 * @brief The order in which a block walk visits the axes: by @p strides, smallest first.
 *
 * Every operand of one walk is read in the same order, so position n is the same element of each. The
 * output's strides choose it, since an output is written in full.
 */
[[nodiscard]] inline std::vector<std::size_t> block_axis_order(std::vector<std::size_t> const &strides) {
    std::vector<std::size_t> order(strides.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::ranges::stable_sort(order, {}, [&](std::size_t axis) { return strides[axis]; });
    return order;
}

/**
 * @brief One operand's way through the index space, as few strided axes as describe it.
 *
 * Two axes the operand steps through as one are joined, whatever the other operands do, so a tensor
 * that is adjacent in memory is one run however many axes it has. A stride of zero repeats the
 * operand along that axis.
 */
class BlockAccess {
  public:
    /// @param[in] order   The visiting order, from @ref block_axis_order.
    /// @param[in] extents The index space.
    /// @param[in] strides The operand's stride along each axis of it.
    BlockAccess(std::vector<std::size_t> const &order, std::vector<std::size_t> const &extents, std::vector<std::size_t> const &strides) {
        for (std::size_t const axis : order) {
            if (extents[axis] == 1) {
                continue;
            }
            if (!_dims.empty() && strides[axis] == _strides.back() * _dims.back()) {
                _dims.back() *= extents[axis];
                continue;
            }
            _dims.push_back(extents[axis]);
            _strides.push_back(strides[axis]);
        }
        if (_dims.empty()) {
            _dims.push_back(1);
            _strides.push_back(1);
        }
    }

    /// The elements ``[begin, begin + count)`` of @p data when they lie one after another, or null.
    template <typename T>
    [[nodiscard]] T *direct(T *data, std::size_t begin, std::size_t count) const {
        if (_strides[0] != 1 || begin % _dims[0] + count > _dims[0]) {
            return nullptr;
        }
        T *found = nullptr;
        runs(begin, count, [&](std::size_t offset, std::size_t, std::size_t) { found = data + offset; });
        return found;
    }

    /// Copy the elements ``[begin, begin + count)`` of @p data into @p block.
    template <typename T>
    void gather(T const *data, std::size_t begin, std::size_t count, T *block) const {
        std::size_t const step = _strides[0];
        runs(begin, count, [&](std::size_t offset, std::size_t position, std::size_t length) {
            // A repeated value and adjacent ones each get a loop the compiler can vectorize.
            if (step == 0) {
                std::fill_n(block + position, length, data[offset]);
            } else if (step == 1) {
                std::copy_n(data + offset, length, block + position);
            } else {
                for (std::size_t i = 0; i < length; ++i) {
                    block[position + i] = data[offset + i * step];
                }
            }
        });
    }

    /// Copy @p block to the elements ``[begin, begin + count)`` of @p data.
    template <typename T>
    void scatter(T *data, std::size_t begin, std::size_t count, T const *block) const {
        std::size_t const step = _strides[0];
        runs(begin, count, [&](std::size_t offset, std::size_t position, std::size_t length) {
            for (std::size_t i = 0; i < length; ++i) {
                data[offset + i * step] = block[position + i];
            }
        });
    }

  private:
    /// Visit the elements one run along the first axis at a time, as ``visit(offset, position, length)``
    /// with the position counted from @p begin.
    template <typename Visit>
    void runs(std::size_t begin, std::size_t count, Visit &&visit) const {
        std::vector<std::size_t> index(_dims.size());
        std::size_t              offset = 0;
        for (std::size_t a = 0; a < _dims.size(); ++a) {
            index[a] = begin % _dims[a];
            begin /= _dims[a];
            offset += index[a] * _strides[a];
        }
        std::size_t position = 0;
        while (true) {
            std::size_t const length = std::min(count - position, _dims[0] - index[0]);
            visit(offset, position, length);
            position += length;
            if (position == count) {
                return;
            }
            // The run ended at the end of the first axis: back to its start, and one step along the next.
            offset -= index[0] * _strides[0];
            index[0] = 0;
            for (std::size_t a = 1; a < _dims.size(); ++a) {
                offset += _strides[a];
                if (++index[a] < _dims[a]) {
                    break;
                }
                offset -= _dims[a] * _strides[a];
                index[a] = 0;
            }
        }
    }

    std::vector<std::size_t> _dims;    ///< Extents, fastest first. Never empty.
    std::vector<std::size_t> _strides; ///< As long as @ref _dims.
};

/**
 * @brief Run @p body over ``[0, total)`` a block at a time, in parallel when it is worth a fork.
 *
 * @param[in] total How many elements there are.
 * @param[in] floor The smallest count worth a fork.
 * @param[in] state Makes one thread's scratch.
 * @param[in] body  Called as ``body(scratch, begin, count)``, possibly at once for different blocks.
 *
 * The blocks are the same whatever the team, and threads take whole ones. An exception from either
 * callable is thrown to the caller, after the other blocks have run.
 */
template <typename State, typename Body>
void for_each_block(std::size_t total, std::size_t floor, State &&state, Body &&body) {
    if (total == 0) {
        return;
    }
    auto const run = [&](std::size_t first, std::size_t last) {
        auto scratch = state();
        for (std::size_t begin = first * kBlockElements; begin < std::min(total, last * kBlockElements); begin += kBlockElements) {
            body(scratch, begin, std::min(kBlockElements, total - begin));
        }
    };
    std::size_t const blocks = (total + kBlockElements - 1) / kBlockElements;
#ifdef _OPENMP
    if (blocks > 1 && walk_wants_threads(total, floor)) {
        std::exception_ptr failure;
        EINSUMS_OMP_PARALLEL {
            auto const team = static_cast<std::size_t>(omp_get_num_threads());
            auto const me   = static_cast<std::size_t>(omp_get_thread_num());
            try {
                run(blocks * me / team, blocks * (me + 1) / team);
            } catch (...) {
#    pragma omp critical(einsums_block_walk)
                failure = std::current_exception();
            }
        }
        if (failure) {
            std::rethrow_exception(failure);
        }
        return;
    }
#else
    (void)floor;
#endif
    run(0, blocks);
}

/// @brief Apply an element-op kernel to every element of @p C, in place.
/// @param[in]     kernel Maps ``n`` adjacent elements in place.
/// @param[in,out] C      The tensor. An empty one is left alone.
template <typename T>
void apply_block_kernel(std::function<void(T *, std::size_t)> const &kernel, ::einsums::detail::TensorImpl<T> &C) {
    T *data = C.data();
    if (data == nullptr || C.size() == 0) {
        return;
    }
    StridedGeometry const geometry = geometry_of(C);
    BlockAccess const     access(block_axis_order(geometry.strides), geometry.dims, geometry.strides);
    for_each_block(
        C.size(), elementwise_fork_floor(), [] { return std::vector<T>{}; },
        [&](std::vector<T> &scratch, std::size_t begin, std::size_t count) {
            if (T *direct = access.direct(data, begin, count); direct != nullptr) {
                kernel(direct, count);
                return;
            }
            scratch.resize(kBlockElements);
            access.gather(data, begin, count, scratch.data());
            kernel(scratch.data(), count);
            access.scatter(data, begin, count, scratch.data());
        });
}

EINSUMS_NAMESPACE_END(compute_graph::detail)
