//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#pragma once

/// @file ErasedTiledOperations.hpp
/// @brief The library halves of the tiled ``cg::`` operations: declared here, compiled once in src/Operations/Tiled.cpp.
///
/// The tiled counterpart of ErasedOperations.hpp. Each entry is declared without a body and explicitly
/// instantiated for float, double, complex<float> and complex<double>, so a caller compiles neither the
/// tile walks nor the LinearAlgebra kernels under them.

#include <Einsums/Concepts/Complex.hpp>
#include <Einsums/Concepts/TensorConcepts.hpp>
#include <Einsums/Config/ExportDefinitions.hpp>
#include <Einsums/Config/Namespace.hpp>
#include <Einsums/LinearAlgebra/Enums.hpp>
#include <Einsums/Tensor/TensorForward.hpp>
#include <Einsums/Tensor/TiledRuntimeTensor.hpp>
#include <Einsums/TensorImpl/TensorImpl.hpp>

#include <cstddef>
#include <cstdint>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

EINSUMS_NAMESPACE_BEGIN(compute_graph)

struct ParsedEinsumSpec;
struct ParsedPermuteSpec;
struct ParsedUnaryEinsumSpec;

EINSUMS_NAMESPACE_END(compute_graph)

EINSUMS_NAMESPACE_BEGIN(compute_graph::detail)

/// True when any of the three operand types is a tiled tensor.
template <typename AType, typename BType, typename CType>
inline constexpr bool any_tiled_v = TiledTensorConcept<AType> || TiledTensorConcept<BType> || TiledTensorConcept<CType>;

/**
 * @brief Apply a dense per-tile operation to every populated tile.
 *
 * The building block for elementwise tiled ops (scale / element_transform /
 * axpy): walk the populated tiles of a `TiledRuntimeTensor`, materialize each,
 * and hand the underlying dense `RuntimeTensor` tile to @p op. Absent tiles are
 * rigorously zero and are skipped, which is correct for any op that maps zero to
 * zero (true for scale and y+=a*x; element_transform on a sparse tile set
 * transforms only stored tiles, see its wrapper).
 *
 * Serial over tiles; each dense op is itself BLAS/threaded.
 */
template <typename T, typename Op>
void tiled_for_each_tile(TiledRuntimeTensor<T> *A, Op &&op) {
    for (auto &kv : A->tiles()) {
        kv.second.materialize();
        op(&kv.second);
    }
}

/// Tiled in-place unary map `A[i] = op(A[i])` over every stored tile. Walks the
/// tile's contiguous storage directly (a RuntimeTensor tile has runtime rank, so
/// the RankTensorConcept-constrained detail::dense_element_transform doesn't
/// apply), the same approach as the element_transform_python wrapper.
template <typename T, typename UnaryOp>
void tiled_element_transform(TiledRuntimeTensor<T> *A, UnaryOp unary_op) {
    tiled_for_each_tile(A, [&unary_op](RuntimeTensor<T> *tile) {
        T           *d = tile->data();
        size_t const n = tile->size();
        for (size_t i = 0; i < n; ++i) {
            d[i] = unary_op(d[i]);
        }
    });
}

// ── element-wise ──────────────────────────────────────────────────────────────

/// ``A := factor * A`` over every stored tile.
template <typename T>
EINSUMS_EXPORT void tiled_scale(T factor, TiledRuntimeTensor<T> *A);

/// ``A := conj(A)`` over every stored tile.
template <typename T>
EINSUMS_EXPORT void tiled_conj(TiledRuntimeTensor<T> *A);

/// ``Out := Re(In)``, tile by tile.
template <typename TOut, typename TIn>
EINSUMS_EXPORT void tiled_real(TiledRuntimeTensor<TIn> const &In, TiledRuntimeTensor<TOut> *Out);

/// ``Out := Im(In)``, tile by tile.
template <typename TOut, typename TIn>
EINSUMS_EXPORT void tiled_imag(TiledRuntimeTensor<TIn> const &In, TiledRuntimeTensor<TOut> *Out);

/// ``Out := |In|``, tile by tile.
template <typename TOut, typename TIn>
EINSUMS_EXPORT void tiled_abs(TiledRuntimeTensor<TIn> const &In, TiledRuntimeTensor<TOut> *Out);

/// ``Y := alpha * X + Y`` over X's stored tiles, creating a tile Y lacks.
template <typename T>
EINSUMS_EXPORT void tiled_axpy(T alpha, TiledRuntimeTensor<T> const &X, TiledRuntimeTensor<T> *Y);

/// ``C := alpha * A / B + beta * C`` over A's stored tiles; C's other tiles are scaled by @p beta.
template <typename T>
EINSUMS_EXPORT void tiled_direct_division(T alpha, TiledRuntimeTensor<T> const &A, TiledRuntimeTensor<T> const &B, T beta,
                                          TiledRuntimeTensor<T> *C);

/// ``C := beta * C + alpha * P(A)``, permuting the tile grid and each tile alike.
template <typename T>
EINSUMS_EXPORT void tiled_permute(ParsedPermuteSpec const &parsed, T beta, TiledRuntimeTensor<T> *C, T alpha,
                                  TiledRuntimeTensor<T> const &A);

// ── reductions and eigenvalues ────────────────────────────────────────────────

/// The dot product over the tiles both operands store, conjugating A's elements when @p Conj.
template <bool Conj, typename T>
EINSUMS_EXPORT T tiled_dot(TiledRuntimeTensor<T> const &A, TiledRuntimeTensor<T> const &B);

/// The sum of the diagonal of a square grid's diagonal tiles.
template <typename T>
EINSUMS_EXPORT T tiled_trace(TiledRuntimeTensor<T> const &A);

/// The Frobenius norm or the largest absolute value; the other norms throw.
template <typename T>
EINSUMS_EXPORT RemoveComplexT<T> tiled_norm(linear_algebra::Norm norm_type, TiledRuntimeTensor<T> const &A);

/// Diagonalize each diagonal tile of a real symmetric block-diagonal A in place, its eigenvalues into W.
template <bool ComputeEigenvectors, typename T>
EINSUMS_EXPORT void tiled_syev(TiledRuntimeTensor<T> *A, TiledRuntimeTensor<T> *W);

/// Diagonalize each diagonal tile of a Hermitian block-diagonal A in place, its real eigenvalues into W.
template <bool ComputeEigenvectors, typename T>
EINSUMS_EXPORT void tiled_heev(TiledRuntimeTensor<T> *A, TiledRuntimeTensor<RemoveComplexT<T>> *W);

// ── returning forms ───────────────────────────────────────────────────────────

/// What ``linear_algebra::dot`` returns for two tiled tensors with run-time rank.
template <typename T>
EINSUMS_EXPORT T tiled_returning_dot(TiledRuntimeTensor<T> const &A, TiledRuntimeTensor<T> const &B);

/// What ``linear_algebra::pow`` returns for a block-diagonal tiled matrix with compile-time rank, or a view of one.
template <typename AType>
EINSUMS_EXPORT RemoveViewT<AType> tiled_returning_pow(AType const &A, RemoveComplexT<typename AType::ValueType> alpha,
                                                      RemoveComplexT<typename AType::ValueType> cutoff);

/// What ``linear_algebra::syev`` returns for a real block-diagonal tiled matrix with compile-time rank.
template <bool ComputeEigenvectors, typename AType>
EINSUMS_EXPORT auto tiled_returning_syev(AType const &A)
    -> std::tuple<RemoveViewT<AType>, BasicTensorLike<AType, typename AType::ValueType, 1>>;

// ── einsum ────────────────────────────────────────────────────────────────────

/// How an eager tiled einsum runs its pairs of tiles. @c Auto prices both with the machine's cost
/// model, as TiledExpansion does for a captured one; the others force a lowering, for tests.
enum class TiledLowering : std::uint8_t {
    Auto,
    PerTile, ///< One dense contraction per pair of stored tiles.
    Densify, ///< Gather A and B into dense buffers, contract once, add the result into C's tiles.
};

/// ``C := c_pf * C + ab_pf * contract(A, B)``. Each operand is a TiledRuntimeTensor or a TiledRuntimeTensorView.
template <typename T, typename CType, typename AType, typename BType>
EINSUMS_EXPORT void tiled_runtime_einsum(ParsedEinsumSpec const &parsed, T c_pf, CType *C, T ab_pf, AType const &A, BType const &B,
                                         TiledLowering lowering = TiledLowering::Auto);

/// The same with no output letters, into the one element of a dense @p C.
template <typename T, typename AType, typename BType>
EINSUMS_EXPORT void tiled_runtime_reduction(ParsedEinsumSpec const &parsed, T c_pf, einsums::detail::TensorImpl<T> *C, T ab_pf,
                                            AType const &A, BType const &B);

/// ``C := c_pf * C + a_pf * einsum(A)``. C is tiled, a tiled view, or a dense tensor's TensorImpl when the
/// spec has no output letters.
template <typename T, typename CType, typename AType>
EINSUMS_EXPORT void tiled_runtime_unary_einsum(ParsedUnaryEinsumSpec const &parsed, T c_pf, CType *C, T a_pf, AType const &A);

/// What the tiled one-operand einsum writes into: a tiled output itself, or a dense one's TensorImpl.
template <typename CType>
[[nodiscard]] auto *tiled_einsum_output(CType *C) {
    if constexpr (TiledTensorConcept<CType>) {
        return C;
    } else {
        return &C->impl();
    }
}

// ── view copies ───────────────────────────────────────────────────────────────

/// The view's slices of every tile its parent stores, copied into @p copy.
template <typename T>
EINSUMS_EXPORT void tiled_view_copy_in(TiledRuntimeTensorView<T> const &view, TiledRuntimeTensor<T> &copy);

/// Every tile of @p copy written into the view's slices of its parent.
template <typename T>
EINSUMS_EXPORT void tiled_view_copy_out(TiledRuntimeTensor<T> const &copy, TiledRuntimeTensorView<T> &view);

/// The index spaces a view's recorded per-irrep ranges describe, one per axis.
[[nodiscard]] EINSUMS_EXPORT std::vector<::einsums::IndexSpace>
index_spaces_of(std::vector<std::vector<std::pair<int, int>>> const &ranges);

/// The per-irrep ranges a view selects, one list per axis: what a captured copy records to rebuild it.
template <typename T>
[[nodiscard]] EINSUMS_EXPORT std::vector<std::vector<std::pair<int, int>>> ranges_of(TiledRuntimeTensorView<T> const &view);

/**
 * @brief Whether a full reduction's operands can be paired tile by tile: every letter carries one tile
 *        partition wherever it appears, in A, in B, or twice in one operand.
 *
 * @param aidx,bidx The operands' index letters.
 * @param a_sizes,b_sizes Their tile partitions, one list of tile extents per axis.
 * @return The first letter whose partitions disagree, or an empty string when all agree.
 */
[[nodiscard]] EINSUMS_EXPORT std::string misaligned_reduction_letter(std::vector<std::string> const      &aidx,
                                                                     std::vector<std::vector<int>> const &a_sizes,
                                                                     std::vector<std::string> const      &bidx,
                                                                     std::vector<std::vector<int>> const &b_sizes);

EINSUMS_NAMESPACE_END(compute_graph::detail)
