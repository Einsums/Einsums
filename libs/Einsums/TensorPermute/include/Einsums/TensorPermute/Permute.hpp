//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#pragma once

/// @file Permute.hpp
/// @brief Tensor permutation with the axes named by characters, on rank-erased tensors.
///
/// The axes of each operand are spelled as a string, one character per axis: ``"ji"`` for the
/// output and ``"ij"`` for the input is a matrix transpose. Nothing here is templated on the
/// index letters, so a permutation can be built at run time and rewritten as data, which is what
/// the ComputeGraph string specs need. The kernel is HPTT, through a per-thread plan cache.

#include <Einsums/Config.hpp>

#include <Einsums/BufferAllocator/BufferAllocator.hpp>
#include <Einsums/Errors/Error.hpp>
#include <Einsums/Errors/ThrowException.hpp>
#include <Einsums/HPTT/HPTT.hpp>
#include <Einsums/HPTT/HPTTTypes.hpp>
#include <Einsums/HPTT/Transpose.hpp>
#include <Einsums/Profile.hpp>
#include <Einsums/StringUtil/StringOps.hpp>
#include <Einsums/TensorImpl/OperandOverlap.hpp>
#include <Einsums/TensorImpl/StridedForEach.hpp>
#include <Einsums/TensorImpl/TensorImpl.hpp>
#include <Einsums/TensorImpl/TensorImplOperations.hpp>
#include <Einsums/TensorPermute/Detail/HpttPlanCache.hpp>

#include <algorithm>
#include <cctype>
#include <complex>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

EINSUMS_NAMESPACE_BEGIN(tensor_permute)

namespace detail {

/// One operand as HPTT describes it: its axes from fastest to slowest, and what the allocation spans along each.
struct NestedLayout {
    std::vector<int>    order;    ///< The tensor's axes, by stride. The ones of extent 1 come last.
    std::vector<size_t> outer;    ///< The outer size of each axis in @ref order.
    size_t              inner{1}; ///< The stride of the fastest axis.
};

/// How HPTT would describe @p t, or nothing when it cannot.
///
/// HPTT puts an axis at the inner stride times the outer sizes of the faster axes, so every stride has to be a
/// multiple of the next faster one that clears it. One that is not, as in every second row of a matrix of nine,
/// has no description. An extent-1 axis never moves, so its stride, which a view keeps from its parent, is ignored.
template <typename T>
std::optional<NestedLayout> nested_layout(einsums::detail::TensorImpl<T> const &t) {
    auto const   rank = static_cast<int>(t.rank());
    NestedLayout out;
    out.order.reserve(t.rank());
    for (int axis = 0; axis < rank; ++axis) {
        if (t.dim(axis) > 1) {
            out.order.push_back(axis);
        }
    }
    std::ranges::stable_sort(out.order, {}, [&](int axis) { return t.stride(axis); });
    std::size_t const stepped = out.order.size();
    out.outer.assign(t.rank(), 1);
    for (std::size_t i = 0; i < stepped; ++i) {
        size_t const stride = t.stride(out.order[i]);
        size_t const extent = t.dim(out.order[i]);
        if (stride == 0) {
            return std::nullopt;
        }
        if (i + 1 == stepped) {
            out.outer[i] = extent;
            break;
        }
        size_t const next = t.stride(out.order[i + 1]);
        if (next % stride != 0 || next / stride < extent) {
            return std::nullopt;
        }
        out.outer[i] = next / stride;
    }
    if (stepped > 0) {
        out.inner = t.stride(out.order[0]);
    }
    for (int axis = 0; axis < rank; ++axis) {
        if (t.dim(axis) <= 1) {
            out.order.push_back(axis);
        }
    }
    return out;
}

/// Throws unless C has A's extents, axis for axis. HPTT takes its sizes from A alone and C's only from its
/// strides, so a C of any other shape is written wrong or out of bounds rather than refused.
template <typename T>
void check_permute_extents(std::span<int const> c_to_a, einsums::detail::TensorImpl<T> const &C, einsums::detail::TensorImpl<T> const &A) {
    for (std::size_t i = 0; i < c_to_a.size(); ++i) {
        if (C.dim(static_cast<int>(i)) != A.dim(c_to_a[i])) {
            EINSUMS_THROW_EXCEPTION(DimensionError, "permute: output axis {} has extent {}, but the input axis it takes has extent {}", i,
                                    C.dim(static_cast<int>(i)), A.dim(c_to_a[i]));
        }
    }
}

/// Throws when C provably overlaps A, unless the permutation leaves every element where it is.
template <typename T>
void refuse_permute_overlap(std::span<int const> c_to_a, einsums::detail::TensorImpl<T> const &C, einsums::detail::TensorImpl<T> const &A) {
    if (einsums::detail::provably_overlap(C, A)) [[unlikely]] {
        // A with its axes in C's order: in place, an element is then its own source.
        einsums::detail::refuse_partial_overlap("permute", "the input", C,
                                                A.permute_view(std::vector<std::size_t>(c_to_a.begin(), c_to_a.end())));
    }
}

/// Whether HPTT can run a permute between these operands. When it cannot, there is no plan to build and
/// @ref permute_by_loop does the work.
template <typename T>
[[nodiscard]] bool has_permute_plan(einsums::detail::TensorImpl<T> const &C, einsums::detail::TensorImpl<T> const &A) {
    return A.rank() > 0 && (C.size() == 0 || A.size() == 0 || (nested_layout(C).has_value() && nested_layout(A).has_value()));
}

/// The plan for C = beta * C + alpha * permute(A), where C's axis @c i is A's axis
/// ``c_to_a[i]``. Every public form ends here once it knows that permutation; the caller has
/// already checked that it is one. Null when an operand is empty.
template <bool ConjA, typename T>
std::shared_ptr<hptt::Transpose<T>> build_permute_plan(T beta, std::span<int const> c_to_a, einsums::detail::TensorImpl<T> *C, T alpha,
                                                       einsums::detail::TensorImpl<T> const &A) {
    // Checked before the empty return, so an empty operand against a non-empty one still throws.
    check_permute_extents(c_to_a, *C, A);

    // An empty operand has nothing to permute, and HPTT rejects a zero extent. There is no plan.
    if (A.size() == 0 || C->size() == 0) {
        return nullptr;
    }

    auto const a = nested_layout(A);
    auto const c = nested_layout(*C);
    if (!a || !c) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument,
                                "permute: no plan can describe strides [{}] and [{}], which are not multiples of each other; permute the "
                                "tensors without compiling a plan",
                                fmt::join(C->strides(), ", "), fmt::join(A.strides(), ", "));
    }

    // Each operand's axes are named in its own memory order, fastest first, so any order of either is the same case.
    std::size_t const   rank = A.rank();
    BufferVector<int>   perms(rank);
    std::vector<size_t> size(rank);
    std::vector<size_t> offsets(rank, 0);
    std::vector<int>    position(rank);
    for (std::size_t i = 0; i < rank; ++i) {
        size[i]                                    = A.dim(a->order[i]);
        position[static_cast<size_t>(a->order[i])] = static_cast<int>(i);
    }
    for (std::size_t i = 0; i < rank; ++i) {
        perms[i] = position[static_cast<size_t>(c_to_a[static_cast<size_t>(c->order[i])])];
    }

    auto plan = detail::get_or_create_hptt_plan<T>(perms.data(), static_cast<int>(rank), alpha, A.data(), size.data(), a->outer.data(),
                                                   offsets.data(), a->inner, beta, C->data(), c->outer.data(), offsets.data(), c->inner,
                                                   /*row_major=*/false);
    plan->set_conj_a(ConjA);
    return plan;
}

/// C = beta * C + alpha * permute(A) over any strides, for operands @ref has_permute_plan refuses.
template <bool ConjA, typename T>
void permute_by_loop(T beta, std::span<int const> c_to_a, einsums::detail::TensorImpl<T> *C, T alpha,
                     einsums::detail::TensorImpl<T> const &A) {
    check_permute_extents(c_to_a, *C, A);
    auto const value = [](T x) {
        if constexpr (ConjA && IsComplexV<T>) {
            return std::conj(x);
        } else {
            return x;
        }
    };
    // A with its axes in C's order.
    auto const                         from = A.permute_view(std::vector<size_t>(c_to_a.begin(), c_to_a.end()));
    einsums::detail::ParallelThreshold parallel_min;
    auto const                         run = [&](auto const &update) {
        einsums::detail::strided_for_each_run(
            C->dims(),
            [&](std::size_t n, auto const &out, auto const &in) { einsums::detail::run_elements(n, parallel_min, update, out, in); },
            einsums::detail::strided(*C), einsums::detail::strided(from));
    };
    // A zero beta assigns, so what C held, a NaN included, does not matter.
    if (beta == T{0}) {
        run([&](T &out, T const &in) { out = alpha * value(in); });
    } else {
        run([&](T &out, T const &in) { out = beta * out + alpha * value(in); });
    }
}

/// The permutation two index strings name: C's axis @c i is A's axis @c result[i].
template <typename T>
std::vector<int> axis_map(std::string const &C_indices, einsums::detail::TensorImpl<T> const &C, std::string const &A_indices,
                          einsums::detail::TensorImpl<T> const &A) {
    // One letter per axis, and the same letters on both sides. Checked in both directions: a letter
    // on either side alone would reach HPTT as an invalid permutation.
    if (C_indices.size() != C.rank() || A_indices.size() != A.rank()) {
        EINSUMS_THROW_EXCEPTION(RankError, "permute: '{}' names {} axes of a rank-{} output and '{}' names {} axes of a rank-{} input",
                                C_indices, C_indices.size(), C.rank(), A_indices, A_indices.size(), A.rank());
    }
    if (!difference(A_indices, C_indices).empty() || !difference(C_indices, A_indices).empty()) {
        EINSUMS_THROW_EXCEPTION(RankError, "permute: '{}' and '{}' do not name the same axes", C_indices, A_indices);
    }

    std::vector<int> c_to_a(C_indices.size());
    for (std::size_t i = 0; i < C_indices.size(); ++i) {
        c_to_a[i] = static_cast<int>(A_indices.find(C_indices[i]));
    }
    return c_to_a;
}

/// The kernel behind compile_permute: each operand's axes named by one character per axis. The
/// public forms parse a spec into these.
template <bool ConjA = false, typename T>
std::shared_ptr<hptt::Transpose<T>> compile_permute(T beta, std::string const &C_indices, einsums::detail::TensorImpl<T> *C, T alpha,
                                                    std::string const &A_indices, einsums::detail::TensorImpl<T> const &A) {
    WAGGLE_ZONE("permute: {} <- {}", C_indices, A_indices);
    return build_permute_plan<ConjA, T>(beta, axis_map(C_indices, *C, A_indices, A), C, alpha, A);
}

/// Throws unless @p c_to_a maps the axes of @p C onto those of @p A.
template <typename T>
void check_axis_map(std::span<int const> c_to_a, einsums::detail::TensorImpl<T> const &C, einsums::detail::TensorImpl<T> const &A) {
    std::size_t const rank = A.rank();
    if (c_to_a.size() != rank || C.rank() != rank) {
        EINSUMS_THROW_EXCEPTION(RankError, "permute: a permutation of {} axes between a rank-{} output and a rank-{} input", c_to_a.size(),
                                C.rank(), rank);
    }
    std::vector<bool> used(rank, false);
    for (int const axis : c_to_a) {
        if (axis < 0 || static_cast<std::size_t>(axis) >= rank || used[static_cast<std::size_t>(axis)]) {
            EINSUMS_THROW_EXCEPTION(RankError, "permute: the axis map is not a permutation of {} axes", rank);
        }
        used[static_cast<std::size_t>(axis)] = true;
    }
}

/// As the character form, with the permutation given directly: C's axis @c i is A's axis
/// ``c_to_a[i]``. For a caller that already holds the permutation, which the character form would
/// only encode for HPTT to decode again.
template <bool ConjA = false, typename T>
std::shared_ptr<hptt::Transpose<T>> compile_permute(T beta, std::span<int const> c_to_a, einsums::detail::TensorImpl<T> *C, T alpha,
                                                    einsums::detail::TensorImpl<T> const &A) {
    WAGGLE_ZONE("permute");
    check_axis_map(c_to_a, *C, A);
    return build_permute_plan<ConjA, T>(beta, c_to_a, C, alpha, A);
}

/// C = beta * C + alpha * permute(A), with C's axis @c i being A's axis ``c_to_a[i]``.
template <bool ConjA = false, typename T>
void permute(T beta, std::span<int const> c_to_a, einsums::detail::TensorImpl<T> *C, T alpha, einsums::detail::TensorImpl<T> const &A) {
    WAGGLE_ZONE("permute");
    check_axis_map(c_to_a, *C, A);
    refuse_permute_overlap(c_to_a, *C, A);
    if (!has_permute_plan(*C, A)) {
        permute_by_loop<ConjA>(beta, c_to_a, C, alpha, A);
        return;
    }
    if (auto const plan = build_permute_plan<ConjA, T>(beta, c_to_a, C, alpha, A); plan != nullptr) {
        plan->execute();
    }
}

/// As the axis-map form, with the axes named by characters.
template <bool ConjA = false, typename T>
void permute(T beta, std::string const &C_indices, einsums::detail::TensorImpl<T> *C, T alpha, std::string const &A_indices,
             einsums::detail::TensorImpl<T> const &A) {
    auto const c_to_a = axis_map(C_indices, *C, A_indices, A);
    permute<ConjA>(beta, std::span<int const>{c_to_a}, C, alpha, A);
}

/// Parse a permute spec, ``"ji <- ij"`` or ``"ij -> ji"``, into one character per axis for each side.
/// Names are single characters, or comma-separated for multi-character names (``"nu,mu <- mu,nu"``),
/// which are re-encoded onto characters. The kernel checks that the two sides name the same axes.
inline std::pair<std::string, std::string> parse_permute_spec(std::string_view spec) {
    std::string_view c_text, a_text;
    if (auto const at = spec.find("<-"); at != std::string_view::npos) {
        c_text = spec.substr(0, at);
        a_text = spec.substr(at + 2);
    } else if (auto const at2 = spec.find("->"); at2 != std::string_view::npos) {
        a_text = spec.substr(0, at2);
        c_text = spec.substr(at2 + 2);
    } else {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "permute: '{}' has no '<-' or '->'", spec);
    }
    auto names_of = [&](std::string_view text) {
        std::vector<std::string> names;
        bool const               commas = text.find(',') != std::string_view::npos;
        std::string              current;
        auto                     flush = [&] {
            if (!current.empty()) {
                names.push_back(current);
                current.clear();
            } else if (commas) {
                EINSUMS_THROW_EXCEPTION(std::invalid_argument, "permute: empty index name in '{}'", spec);
            }
        };
        for (char const ch : text) {
            if (ch == ' ' || ch == '\t') {
                continue;
            }
            if (ch == ',') {
                flush();
            } else if (std::isalnum(static_cast<unsigned char>(ch)) || ch == '_') {
                current.push_back(ch);
                if (!commas) {
                    flush();
                }
            } else {
                EINSUMS_THROW_EXCEPTION(std::invalid_argument, "permute: '{}' in '{}' is not an index name", ch, spec);
            }
        }
        if (commas) {
            flush();
        }
        return names;
    };
    auto const c_names = names_of(c_text);
    auto const a_names = names_of(a_text);

    std::vector<std::string> seen;
    auto                     encode = [&](std::vector<std::string> const &names) {
        std::string chars;
        for (auto const &name : names) {
            auto it = std::find(seen.begin(), seen.end(), name);
            if (it == seen.end()) {
                seen.push_back(name);
                it = seen.end() - 1;
            }
            chars.push_back(static_cast<char>('a' + (it - seen.begin())));
        }
        return chars;
    };
    std::string a_chars = encode(a_names);
    std::string c_chars = encode(c_names);
    if (seen.size() > 26) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "permute: '{}' names more than 26 axes", spec);
    }
    return {std::move(c_chars), std::move(a_chars)};
}

} // namespace detail

/**
 * @brief Build the HPTT plan for @f$ C = \beta C + \alpha\,\mathrm{permute}(A) @f$ without running it.
 *
 * The spec names each operand's axes, output first: ``"ji <- ij"`` (or ``"ij -> ji"``) transposes a
 * matrix. The same letters must appear on both sides. The plan comes from a per-thread cache keyed
 * on the shapes, so building the same permutation again is cheap. Run it with the plan's own
 * ``execute()``, or rebind it to new data of the same shapes with the three-argument ``permute``.
 *
 * @tparam ConjA If true, conjugate the elements of @p A as they are permuted.
 * @tparam T The element type of both tensors.
 * @param spec The axes of @p C and of @p A.
 * @param beta The scale applied to the existing contents of @p C.
 * @param C The output tensor.
 * @param alpha The scale applied to the permuted @p A.
 * @param A The input tensor. It must not share storage with @p C.
 * @return The plan, or null when either operand is empty: there is nothing to permute, and running
 *         the null plan through the three-argument ``permute`` does nothing.
 * @throws RankError when a side does not have one letter per axis of its operand, or the two sides
 *         do not name the same axes.
 * @throws DimensionError when an axis of @p C does not have the extent of the axis of @p A it takes.
 * @throws std::invalid_argument when a stride of either operand is not a multiple of its next smaller one, as in every
 *         second row of a matrix with nine. No plan can describe that; ``permute`` handles it without one.
 *
 * @versionadded{2.0.0}
 */
template <bool ConjA = false, typename T>
std::shared_ptr<hptt::Transpose<T>> compile_permute(std::string_view spec, T beta, einsums::detail::TensorImpl<T> *C, T alpha,
                                                    einsums::detail::TensorImpl<T> const &A) {
    auto const [c_chars, a_chars] = detail::parse_permute_spec(spec);
    return detail::compile_permute<ConjA>(beta, c_chars, C, alpha, a_chars, A);
}

/**
 * @brief Run a plan from @ref compile_permute on new data of the same shapes. A null plan, which
 * compile_permute returns for empty operands, does nothing.
 *
 * @throws std::invalid_argument when @p C provably overlaps @p A, whatever the plan: a plan does not say which permutation it is.
 *
 * @versionadded{2.0.0}
 */
template <typename T>
void permute(einsums::detail::TensorImpl<T> *C, einsums::detail::TensorImpl<T> const &A, std::shared_ptr<hptt::Transpose<T>> plan) {
    if (plan == nullptr) {
        return; // compile_permute's answer for empty operands
    }
    einsums::detail::refuse_overlap("permute", "the input", *C, A);
    plan->set_input_ptr(A.data());
    plan->set_output_ptr(C->data());

    plan->execute();
}

/**
 * @brief Compute @f$ C = \beta C + \alpha\,\mathrm{permute}(A) @f$, the axes named by a spec.
 *
 * @code
 * tensor_permute::permute("kij <- ijk", 0.0, &C, 1.0, A);  // C(k, i, j) = A(i, j, k)
 * @endcode
 *
 * Empty operands are valid and leave @p C as it is.
 *
 * @tparam ConjA If true, conjugate the elements of @p A as they are permuted.
 * @tparam T The element type of both tensors.
 * @throws RankError when a side does not have one letter per axis of its operand, or the two sides
 *         do not name the same axes.
 * @throws DimensionError when an axis of @p C does not have the extent of the axis of @p A it takes.
 * @throws std::invalid_argument when @p C provably overlaps @p A, unless they are one tensor and no element moves.
 *
 * @versionadded{2.0.0}
 */
template <bool ConjA = false, typename T>
void permute(std::string_view spec, T beta, einsums::detail::TensorImpl<T> *C, T alpha, einsums::detail::TensorImpl<T> const &A) {
    auto const [c_chars, a_chars] = detail::parse_permute_spec(spec);
    detail::permute<ConjA>(beta, c_chars, C, alpha, a_chars, A);
}

/**
 * @brief Compute @f$ C = A^T @f$ for rank-2 tensors.
 *
 * @throws RankError when either operand is not rank 2.
 * @throws DimensionError when @p C does not have the extents of the transposed @p A.
 * @throws std::invalid_argument when @p C provably overlaps @p A.
 *
 * @versionadded{2.0.0}
 */
template <bool ConjA = false, typename T>
void transpose(einsums::detail::TensorImpl<T> *C, einsums::detail::TensorImpl<T> const &A) {
    if (C->rank() != 2 || A.rank() != 2) {
        EINSUMS_THROW_EXCEPTION(RankError, "transpose needs rank-2 tensors, got output rank {} and input rank {}", C->rank(), A.rank());
    }
    if (C->dim(0) != A.dim(1) || C->dim(1) != A.dim(0)) {
        EINSUMS_THROW_EXCEPTION(DimensionError, "transpose: the output tensor does not have the extents of the transposed input");
    }
    detail::permute<ConjA>(T{0}, "ij", C, T{1}, "ji", A);
}

/**
 * @brief A tensor type that exposes the TensorImpl it wraps, as every dense tensor, view and
 *        RuntimeTensor does.
 *
 * The overloads below take such tensors directly, so callers never reach for ``impl()``, while
 * this module still depends on nothing above TensorImpl.
 *
 * @versionadded{2.0.0}
 */
template <typename T>
concept HasTensorImpl = requires(T &t, T const &ct) {
    typename T::ValueType;
    t.impl();
    ct.impl();
};

/**
 * @brief Compute @f$ C = \beta C + \alpha\,\mathrm{permute}(A) @f$ on tensors, the axes named by a
 *        spec. The same signature as ``compute_graph::permute``.
 *
 * @code
 * tensor_permute::permute("kij <- ijk", 0.0, &C, 1.0, A);  // C(k, i, j) = A(i, j, k)
 * @endcode
 *
 * @throws RankError when a side does not have one letter per axis of its operand, or the two sides
 *         do not name the same axes.
 * @throws DimensionError when an axis of @p C does not have the extent of the axis of @p A it takes.
 * @throws std::invalid_argument when @p C provably overlaps @p A, unless they are one tensor and no element moves.
 *
 * @versionadded{2.0.0}
 */
template <bool ConjA = false, HasTensorImpl CType, HasTensorImpl AType>
    requires std::is_same_v<typename CType::ValueType, typename AType::ValueType>
void permute(std::string_view spec, typename AType::ValueType beta, CType *C, typename AType::ValueType alpha, AType const &A) {
    permute<ConjA>(spec, beta, &C->impl(), alpha, A.impl());
}

/**
 * @brief Compute @f$ C = \mathrm{permute}(A) @f$ on tensors, overwriting @p C.
 *
 * @versionadded{2.0.0}
 */
template <bool ConjA = false, HasTensorImpl CType, HasTensorImpl AType>
    requires std::is_same_v<typename CType::ValueType, typename AType::ValueType>
void permute(std::string_view spec, CType *C, AType const &A) {
    using T = typename AType::ValueType;
    permute<ConjA>(spec, T{0}, &C->impl(), T{1}, A.impl());
}

/**
 * @brief Compute @f$ C = A^T @f$ for rank-2 tensors.
 *
 * @throws RankError when either operand is not rank 2.
 * @throws DimensionError when @p C does not have the extents of the transposed @p A.
 * @throws std::invalid_argument when @p C provably overlaps @p A.
 *
 * @versionadded{2.0.0}
 */
template <bool ConjA = false, HasTensorImpl CType, HasTensorImpl AType>
    requires std::is_same_v<typename CType::ValueType, typename AType::ValueType>
void transpose(CType *C, AType const &A) {
    transpose<ConjA>(&C->impl(), A.impl());
}

EINSUMS_NAMESPACE_END(tensor_permute)
