//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#pragma once

#include <Einsums/Config.hpp>

#include <Einsums/BLAS.hpp>
#include <Einsums/Concepts/TensorConcepts.hpp>
#include <Einsums/Errors/ThrowException.hpp>
#include <Einsums/Hardware/CpuInfo.hpp>
#include <Einsums/LinearAlgebra/Base.hpp>
#include <Einsums/Print.hpp>
#include <Einsums/Tensor/Tensor.hpp>
#include <Einsums/Tensor/TiledRuntimeTensor.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <exception>
#include <limits>
#include <vector>

EINSUMS_NAMESPACE_BEGIN(linear_algebra::detail)

template <TiledTensorConcept AType, typename T = RemoveComplexT<typename AType::ValueType>>
void sum_square(AType const &A, T *scale, T *sumsq) {

    for (auto const &[key, tile] : A.tiles()) {
        sum_square(tile, scale, sumsq);
    }
}

/// ``dot`` over a runtime-rank tiled tensor.
///
/// Walks the filled tiles, so a sparse grid costs its occupancy, not its extent.
template <typename T>
[[nodiscard]] T dot(TiledRuntimeTensor<T> const &A, TiledRuntimeTensor<T> const &B) {
    if (A.dims() != B.dims()) {
        EINSUMS_THROW_EXCEPTION(DimensionError, "dot: tiled tensors have different dimensions");
    }

    T out{0};
    for (auto const &[position, tile] : A.tiles()) {
        auto const found = B.tiles().find(position);
        if (found == B.tiles().end()) {
            continue;
        }
        out += dot(tile, found->second);
    }
    return out;
}

template <TiledTensorConcept AType, TiledTensorConcept BType>
    requires(SameRank<AType, BType>)
auto dot(AType const &A, BType const &B) -> BiggestTypeT<typename AType::ValueType, typename BType::ValueType> {
    constexpr size_t Rank = AType::Rank;
    using T               = BiggestTypeT<typename AType::ValueType, typename BType::ValueType>;
    std::array<size_t, Rank> strides;

    size_t prod = 1;

    for (int i = 0; i < Rank; i++) {
        if (A.grid_size(i) != B.grid_size(i)) {
            EINSUMS_THROW_EXCEPTION(TensorCompatError, "Tiled tensors have incompatible tiles.");
        }

        strides[Rank - 1 - i] = prod;
        prod *= A.grid_size(i);
    }
    T out = 0;

#pragma omp parallel for reduction(+ : out) if (A.size() >= hardware::omp_min_parallel_elements())
    for (size_t index = 0; index < A.grid_size(); index++) {
        std::array<size_t, Rank> index_arr;
        size_t                   temp_index = index;

        for (int i = 0; i < Rank; i++) {
            index_arr[i] = temp_index / strides[i];
            temp_index %= strides[i];
        }

        if (!A.has_tile(index_arr) || !B.has_tile(index_arr) || A.has_zero_size(index_arr) || B.has_zero_size(index_arr)) {
            continue;
        }
        out += dot(A.tile(index_arr), B.tile(index_arr));
    }

    return out;
}

template <TiledTensorConcept AType, TiledTensorConcept BType>
    requires(SameRank<AType, BType>)
auto true_dot(AType const &A, BType const &B) -> BiggestTypeT<typename AType::ValueType, typename BType::ValueType> {
    constexpr size_t Rank = AType::Rank;
    using T               = BiggestTypeT<typename AType::ValueType, typename BType::ValueType>;
    std::array<size_t, Rank> strides;

    size_t prod = 1;

    for (int i = 0; i < Rank; i++) {
        if (A.grid_size(i) != B.grid_size(i)) {
            EINSUMS_THROW_EXCEPTION(TensorCompatError, "Tiled tensors have incompatible tiles.");
        }

        strides[Rank - 1 - i] = prod;
        prod *= A.grid_size(i);
    }
    T out = 0;

#pragma omp parallel for reduction(+ : out) if (A.size() >= hardware::omp_min_parallel_elements())
    for (size_t index = 0; index < A.grid_size(); index++) {
        std::array<size_t, Rank> index_arr;
        size_t                   temp_index = index;

        for (int i = 0; i < Rank; i++) {
            index_arr[i] = temp_index / strides[i];
            temp_index %= A.grid_size(i);
        }

        if (!A.has_tile(index_arr) || !B.has_tile(index_arr) || A.has_zero_size(index_arr) || B.has_zero_size(index_arr)) {
            continue;
        }
        out += true_dot(A.tile(index_arr), B.tile(index_arr));
    }

    return out;
}

template <TiledTensorConcept AType, TiledTensorConcept BType, TiledTensorConcept CType, typename U>
    requires requires {
        requires MatrixConcept<AType>;
        requires SameUnderlyingAndRank<AType, BType, CType>;
        requires std::convertible_to<U, typename AType::ValueType>;
    }
void gemm(char transA, char transB, U const alpha, AType const &A, BType const &B, U const beta, CType *C) {
    bool tA = std::tolower(transA) != 'n', tB = std::tolower(transB) != 'n';

    if (!strchr("CNTcnt", transA) || !strchr("CNTcnt", transB)) {
        EINSUMS_THROW_EXCEPTION(
            std::invalid_argument,
            "The transpose arguments were invalid! Expected c, n, or t, case insensitive. Got transA: {} and transB: {}.", transA, transB);
    }
    // Check for compatibility.
    if (C->grid_size(0) != A.grid_size(tA ? 1 : 0) || C->grid_size(1) != B.grid_size(tB ? 0 : 1)) {
        EINSUMS_THROW_CODED_EXCEPTION(TensorCompatError, 0, "Output tensor needs to have a compatible tile grid with the inputs.");
    }
    if (A.grid_size(tA ? 0 : 1) != B.grid_size(tB ? 1 : 0)) {
        EINSUMS_THROW_CODED_EXCEPTION(TensorCompatError, 1, "Input tensors need to have compatible tile grids.");
    }
    for (int i = 0; i < C->grid_size(0); i++) {
        if (C->tile_size(0)[i] != A.tile_size(tA ? 1 : 0)[i]) {
            EINSUMS_THROW_EXCEPTION(DimensionError, "Tile sizes need to match between all three tensors.");
        }
    }
    for (int i = 0; i < C->grid_size(1); i++) {
        if (C->tile_size(1)[i] != B.tile_size(tB ? 0 : 1)[i]) {
            EINSUMS_THROW_EXCEPTION(DimensionError, "Tile sizes need to match between all three tensors.");
        }
    }
    for (int i = 0; i < A.grid_size(tA ? 0 : 1); i++) {
        if (A.tile_size(tA ? 0 : 1)[i] != B.tile_size(tB ? 1 : 0)[i]) {
            EINSUMS_THROW_EXCEPTION(DimensionError, "Tile sizes need to match between all three tensors.");
        }
    }
    int x_size = C->grid_size(0), y_size = C->grid_size(1), z_size = A.grid_size(tA ? 0 : 1);

    // For every block in C, do matrix multiplication.
    // #pragma omp parallel for collapse(2)
    for (int i = 0; i < x_size; i++) {
        for (int j = 0; j < y_size; j++) {
            if (C->has_zero_size(i, j)) {
                continue;
            }
            // Check to see if C will be modified.
            bool modified = false;
            for (int k = 0; k < z_size; k++) {
                if (tA && tB) {
                    modified |= A.has_tile(k, i) && B.has_tile(j, k) && !A.has_zero_size(k, i) && !B.has_zero_size(j, k);
                } else if (!tA && tB) {
                    modified |= A.has_tile(i, k) && B.has_tile(j, k) && !A.has_zero_size(i, k) && !B.has_zero_size(j, k);
                } else if (tA && !tB) {
                    modified |= A.has_tile(k, i) && B.has_tile(k, j) && !A.has_zero_size(k, i) && !B.has_zero_size(k, j);
                } else {
                    modified |= A.has_tile(i, k) && B.has_tile(k, j) && !A.has_zero_size(i, k) && !B.has_zero_size(k, j);
                }
            }

            // If C is modified, then loop through and matrix multiply. Otherwise, scale or delete depending on beta.
            if (modified) {
                C->lock();
                bool  created = !C->has_tile(i, j);
                auto &C_tile  = C->tile(i, j);
                C->unlock();
                if (beta == U{0.0} || created) {
                    C_tile.zero();
                } else {
                    C_tile *= beta;
                }

                for (int k = 0; k < z_size; k++) {
                    if (tA && tB) {
                        if (A.has_tile(k, i) && B.has_tile(j, k) && !A.has_zero_size(k, i) && !B.has_zero_size(j, k)) {
                            gemm(transA, transB, alpha, A.tile(k, i), B.tile(j, k), U{1.0}, &C_tile);
                        }
                    } else if (tA && !tB) {
                        if (A.has_tile(k, i) && B.has_tile(k, j) && !A.has_zero_size(k, i) && !B.has_zero_size(k, j)) {
                            gemm(transA, transB, alpha, A.tile(k, i), B.tile(k, j), U{1.0}, &C_tile);
                        }
                    } else if (!tA && tB) {
                        if (A.has_tile(i, k) && B.has_tile(j, k) && !A.has_zero_size(i, k) && !B.has_zero_size(j, k)) {
                            gemm(transA, transB, alpha, A.tile(i, k), B.tile(j, k), U{1.0}, &C_tile);
                        }
                    } else {
                        if (A.has_tile(i, k) && B.has_tile(k, j) && !A.has_zero_size(i, k) && !B.has_zero_size(k, j)) {
                            gemm(transA, transB, alpha, A.tile(i, k), B.tile(k, j), U{1.0}, &C_tile);
                        }
                    }
                }
            } else {
                C->lock();
                if (C->has_tile(i, j) && !C->has_zero_size(i, j)) {
                    if (beta == U{0.0}) {
                        // C->tiles().erase(std::array<int, 2>{i, j});
                        C->tile(i, j).zero();
                    } else {
                        C->tile(i, j) *= beta;
                    }
                }
                C->unlock();
            }
        }
    }
}

template <bool TransA, bool TransB, TiledTensorConcept AType, TiledTensorConcept BType, TiledTensorConcept CType, typename U>
    requires requires {
        requires MatrixConcept<AType>;
        requires SameUnderlyingAndRank<AType, BType, CType>;
        requires std::convertible_to<U, typename AType::ValueType>;
    }
void gemm(U const alpha, AType const &A, BType const &B, U const beta, CType *C) {
    gemm((TransA) ? 't' : 'n', (TransB) ? 't' : 'n', alpha, A, B, beta, C);
}

template <TiledTensorConcept AType, VectorConcept XType, VectorConcept YType, typename U>
    requires requires {
        requires MatrixConcept<AType>;
        requires SameUnderlying<AType, XType, YType>;
        requires std::convertible_to<U, typename AType::ValueType>;
    }
void gemv(char transA, U const alpha, AType const &A, XType const &z, U const beta, YType *y) {
    char tA    = std::tolower(transA);
    bool trans = tA != 'n';

    if (!strchr("ntc", tA)) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "The transA parameter was invalid! Expected n, t, or c, case insensitive, got {}.",
                                transA);
    }

    if constexpr (IsTiledTensorV<XType>) {
        if (transA) {
            if (A.tile_sizes(0) != z.tile_sizes(0)) {
                EINSUMS_THROW_CODED_EXCEPTION(TensorCompatError, 0, "Tiled tensors need to have compatible tile sizes.");
            }
        } else {
            if (A.tile_sizes(1) != z.tile_sizes(0)) {
                EINSUMS_THROW_CODED_EXCEPTION(TensorCompatError, 0, "Tiled tensors need to have compatible tile sizes.");
            }
        }
    }
    if constexpr (IsTiledTensorV<YType>) {
        if (trans) {
            if (A.tile_sizes(1) != y->tile_sizes(0)) {
                EINSUMS_THROW_CODED_EXCEPTION(TensorCompatError, 1, "Tiled tensors need to have compatible tile sizes.");
            }
        } else {
            if (A.tile_sizes(0) != y->tile_sizes(0)) {
                EINSUMS_THROW_CODED_EXCEPTION(TensorCompatError, 1, "Tiled tensors need to have compatible tile sizes.");
            }
        }
    }

    if (beta == U(0.0)) {
        y->zero();
    } else {
        *y *= beta;
    }

    int loop_bound = (trans) ? A.grid_size(1) : A.grid_size(0);
    EINSUMS_OMP_PARALLEL_FOR
    for (int i = 0; i < loop_bound; i++) {
        if (A.tile_size((trans) ? 1 : 0)[i] == 0) {
            continue;
        }
        if constexpr (IsTiledTensorV<YType>) {
            y->lock();
            auto &y_tile = y->tile(i);
            y->unlock();
            for (int j = 0; j < A.grid_size((trans) ? 0 : 1); j++) {
                if (trans) {
                    if (!A.has_tile(j, i) || A.has_zero_size(j, i)) {
                        continue;
                    }
                } else {
                    if (!A.has_tile(i, j) || A.has_zero_size(i, j)) {
                        continue;
                    }
                }
                if constexpr (IsTiledTensorV<XType>) {
                    if (trans) {
                        gemv(transA, alpha, A.tile(j, i), z.tile(j), U(1.0), &y_tile);
                    } else {
                        gemv(transA, alpha, A.tile(i, j), z.tile(j), U(1.0), &y_tile);
                    }
                } else {
                    if (trans) {
                        gemv(transA, alpha, A.tile(j, i),
                             z(Range{A.tile_offset((trans) ? 0 : 1)[j],
                                     A.tile_offset((trans) ? 0 : 1)[j] + A.tile_size((trans) ? 0 : 1)[j]}),
                             U(1.0), &y_tile);
                    } else {
                        gemv(transA, alpha, A.tile(i, j),
                             z(Range{A.tile_offset((trans) ? 0 : 1)[j],
                                     A.tile_offset((trans) ? 0 : 1)[j] + A.tile_size((trans) ? 0 : 1)[j]}),
                             U(1.0), &y_tile);
                    }
                }
            }
        } else {
            auto y_tile =
                (*y)(Range{A.tile_offset((trans) ? 1 : 0)[i], A.tile_offset((trans) ? 1 : 0)[i] + A.tile_size((trans) ? 1 : 0)[i]});
            for (int j = 0; j < A.grid_size((trans) ? 0 : 1); j++) {
                if (trans) {
                    if (!A.has_tile(j, i) || A.has_zero_size(j, i)) {
                        continue;
                    }
                } else {
                    if (!A.has_tile(i, j) || A.has_zero_size(i, j)) {
                        continue;
                    }
                }
                if constexpr (IsTiledTensorV<XType>) {
                    if (trans) {
                        gemv(transA, alpha, A.tile(j, i), z.tile(j), U(1.0), &y_tile);
                    } else {
                        gemv(transA, alpha, A.tile(i, j), z.tile(j), U(1.0), &y_tile);
                    }
                } else {
                    if (trans) {
                        gemv(transA, alpha, A.tile(j, i),
                             z(Range{A.tile_offset((trans) ? 0 : 1)[j],
                                     A.tile_offset((trans) ? 0 : 1)[j] + A.tile_size((trans) ? 0 : 1)[j]}),
                             U(1.0), &y_tile);
                    } else {
                        gemv(transA, alpha, A.tile(i, j),
                             z(Range{A.tile_offset((trans) ? 0 : 1)[j],
                                     A.tile_offset((trans) ? 0 : 1)[j] + A.tile_size((trans) ? 0 : 1)[j]}),
                             U(1.0), &y_tile);
                    }
                }
            }
        }
    }
}

template <bool TransA, TiledTensorConcept AType, VectorConcept XType, VectorConcept YType, typename U>
    requires requires {
        requires MatrixConcept<AType>;
        requires SameUnderlying<AType, XType, YType>;
        requires std::convertible_to<U, typename AType::ValueType>;
    }
void gemv(U const alpha, AType const &A, XType const &z, U const beta, YType *y) {
    gemv((TransA) ? 't' : 'n', alpha, A, z, beta, y);
}

template <TiledTensorConcept AType>
void scale(typename AType::ValueType alpha, AType *A) {
    EINSUMS_OMP_PARALLEL_FOR
    for (auto it = A->tiles().begin(); it != A->tiles().end(); it++) {
        scale(alpha, &(it->second));
    }
}

/// Throw unless two tiled tensors are cut into the same tiles.
template <TiledTensorConcept AType, TiledTensorConcept BType>
void require_same_tiles(AType const &A, BType const &B, char const *what) {
    if (A.tile_sizes() != B.tile_sizes()) {
        EINSUMS_THROW_EXCEPTION(TensorCompatError, "{}: the tiled tensors need to have the same tile sizes.", what);
    }
}

template <TiledTensorConcept AType, TiledTensorConcept BType, TiledTensorConcept CType>
    requires SameUnderlyingAndRank<AType, BType, CType>
void direct_product(typename AType::ValueType alpha, AType const &A, BType const &B, typename AType::ValueType beta, CType *C) {
    using T = typename AType::ValueType;
    require_same_tiles(A, B, "direct_product");
    require_same_tiles(A, *C, "direct_product");

    // Tiles are created before the loop below, which may neither insert into the map nor throw.
    std::vector<std::array<int, AType::Rank>> products;
    for (auto const &[position, tile] : A.tiles()) {
        if (B.has_tile(position) && !A.has_zero_size(position)) {
            products.push_back(position);
            (void)C->tile(position);
        }
    }
    // Where a factor has no tile the product is zero, and beta still applies to what C holds.
    for (auto &[position, tile] : C->tiles()) {
        if (C->has_zero_size(position) || (A.has_tile(position) && B.has_tile(position))) {
            continue;
        }
        if (beta == T{0}) {
            tile.zero();
        } else {
            scale(beta, &tile);
        }
    }

    EINSUMS_OMP_PARALLEL_FOR
    for (size_t i = 0; i < products.size(); i++) {
        direct_product(alpha, A.tile(products[i]), B.tile(products[i]), beta, &C->tiles().at(products[i]));
    }
}

template <TiledTensorConcept XType, TiledTensorConcept YType>
    requires SameUnderlyingAndRank<XType, YType>
void axpy(typename XType::ValueType alpha, XType const &X, YType *Y) {
    require_same_tiles(X, *Y, "axpy");
    for (auto const &[position, tile] : X.tiles()) {
        if (!X.has_zero_size(position)) {
            axpy(alpha, tile, &Y->tile(position));
        }
    }
}

template <TiledTensorConcept XType, TiledTensorConcept YType>
    requires SameUnderlyingAndRank<XType, YType>
void axpby(typename XType::ValueType alpha, XType const &X, typename YType::ValueType beta, YType *Y) {
    using T = typename YType::ValueType;
    require_same_tiles(X, *Y, "axpby");
    for (auto &[position, tile] : Y->tiles()) {
        if (Y->has_zero_size(position) || X.has_tile(position)) {
            continue;
        }
        if (beta == T{0}) {
            tile.zero();
        } else {
            scale(beta, &tile);
        }
    }
    for (auto const &[position, tile] : X.tiles()) {
        if (!X.has_zero_size(position)) {
            axpby(alpha, tile, beta, &Y->tile(position));
        }
    }
}

/**
 * @brief Throw unless @p A is a square matrix whose stored tiles all lie on the diagonal.
 *
 * A decomposition done tile by tile sees only the diagonal tiles, so any other would be left out of
 * the answer. A tile counts by being stored, whatever it holds.
 */
template <TiledTensorConcept AType>
    requires MatrixConcept<AType>
void require_block_diagonal(AType const &A, char const *what) {
    if (A.tile_size(0) != A.tile_size(1)) {
        EINSUMS_THROW_EXCEPTION(DimensionError, "{}: the rows and columns of a tiled matrix need to be cut into the same tiles.", what);
    }
    for (auto const &[position, tile] : A.tiles()) {
        if (position[0] != position[1] && !A.has_zero_size(position)) {
            EINSUMS_THROW_EXCEPTION(TensorCompatError,
                                    "{}: a tiled matrix needs to be block diagonal, but tile ({}, {}) is stored. Reading an element of a "
                                    "tensor that is not const stores its tile; at() does not.",
                                    what, position[0], position[1]);
        }
    }
}

/**
 * @brief Run @p body on each position from zero to @p count, in parallel.
 *
 * An exception may not leave a parallel region: one that does ends the process. So each is caught
 * where it is thrown, and the one from the lowest position is thrown again from here.
 */
template <typename F>
void for_each_diagonal_tile(int count, F &&body) {
    int                first = count;
    std::exception_ptr failure;

    EINSUMS_OMP_PARALLEL_FOR
    for (int i = 0; i < count; i++) {
        try {
            body(i);
        } catch (...) {
#pragma omp critical(einsums_for_each_diagonal_tile)
            if (i < first) {
                first   = i;
                failure = std::current_exception();
            }
        }
    }
    if (failure) {
        std::rethrow_exception(failure);
    }
}

/// Diagonalize each diagonal tile of @p A, putting its eigenvalues where its rows are in @p W.
template <bool ComputeEigenvectors, TiledTensorConcept AType, VectorConcept WType>
void diagonalize_tiles(AType *A, WType *W, char const *what) {
    require_block_diagonal(*A, what);
    if (W->dim(0) < A->dim(0)) {
        EINSUMS_THROW_EXCEPTION(DimensionError, "{}: {} eigenvalues do not fit in a vector of {}.", what, A->dim(0), W->dim(0));
    }

    // A tile that is not stored is zero, with zero eigenvalues and the identity for eigenvectors.
    int const count = static_cast<int>(A->grid_size(0));
    for (int i = 0; i < count; i++) {
        if (!A->has_zero_size(i, i)) {
            (void)A->tile(i, i);
        }
    }

    for_each_diagonal_tile(count, [&](int i) {
        if (A->has_zero_size(i, i)) {
            return;
        }
        auto &tile   = A->tiles().at(std::array<int, 2>{i, i});
        int   start  = A->tile_offset(0)[i];
        auto  values = (*W)(Range{start, start + A->tile_size(0)[i]});
        if constexpr (IsComplexV<typename AType::ValueType>) {
            heev<ComputeEigenvectors>(&tile, &values);
        } else {
            syev<ComputeEigenvectors>(&tile, &values);
        }
    });
}

template <bool ComputeEigenvectors = true, TiledTensorConcept AType, VectorConcept WType>
    requires requires {
        requires SameUnderlying<AType, WType>;
        requires NotComplex<AType>;
        requires MatrixConcept<AType>;
    }
void syev(AType *A, WType *W) {
    diagonalize_tiles<ComputeEigenvectors>(A, W, "syev");
}

template <bool ComputeEigenvectors = true, TiledTensorConcept AType, VectorConcept WType>
    requires requires {
        requires MatrixConcept<AType>;
        requires Complex<AType>;
        requires std::is_same_v<RemoveComplexT<typename AType::ValueType>, typename WType::ValueType>;
    }
void heev(AType *A, WType *W) {
    diagonalize_tiles<ComputeEigenvectors>(A, W, "heev");
}

template <TiledTensorConcept AType>
    requires MatrixConcept<AType>
[[nodiscard]] auto
pow(AType const &a, RemoveComplexT<typename AType::ValueType> alpha,
    RemoveComplexT<typename AType::ValueType> cutoff = std::numeric_limits<RemoveComplexT<typename AType::ValueType>>::epsilon())
    -> RemoveViewT<AType> {
    using T    = typename AType::ValueType;
    using Real = RemoveComplexT<T>;

    require_block_diagonal(a, "pow");
    RemoveViewT<AType> out{"pow result", a.tile_sizes()};
    if (a.dim(0) == 0) {
        return out;
    }

    RemoveViewT<AType> vectors{"eigenvectors", a.tile_sizes()};
    for (auto const &[position, tile] : a.tiles()) {
        if (!a.has_zero_size(position)) {
            vectors.tile(position) = tile;
        }
    }
    Tensor<Real, 1> values{"eigenvalues", a.dim(0)};
    diagonalize_tiles<true>(&vectors, &values, "pow");

    // The cutoff is a fraction of the largest eigenvalue of the whole matrix, not of each tile.
    Real largest{0};
    for (size_t i = 0; i < values.dim(0); i++) {
        largest = std::max(largest, std::abs(values(i)));
    }
    for (size_t i = 0; i < values.dim(0); i++) {
        Real const power = alpha < Real{0} && std::abs(values(i)) < cutoff * largest ? Real{0} : std::pow(values(i), alpha);
        values(i)        = std::isfinite(power) ? power : Real{0};
    }

    int const         count = static_cast<int>(a.grid_size(0));
    std::vector<bool> stored(count, false);
    for (int i = 0; i < count; i++) {
        int const start = a.tile_offset(0)[i];
        for (int k = start; k < start + a.tile_size(0)[i] && !stored[i]; k++) {
            stored[i] = values(k) != Real{0};
        }
        if (stored[i]) {
            (void)out.tile(i, i);
        }
    }
    for_each_diagonal_tile(count, [&](int i) {
        if (!stored[i]) {
            return;
        }
        std::array<int, 2> const position{i, i};
        auto const              &basis  = vectors.tiles().at(position);
        Tensor<T, 2>             scaled = basis;
        for (int k = 0; k < a.tile_size(0)[i]; k++) {
            scale_column(k, T{values(a.tile_offset(0)[i] + k)}, &scaled);
        }
        gemm('n', 'c', T{1}, scaled, basis, T{0}, &out.tiles().at(position));
    });
    return out;
}

/// Run @p update on each pair of stored tiles of @p X and @p Y and the tile of @p A it adds to, creating that one if needed.
template <TiledTensorConcept AType, TiledTensorConcept XYType, typename F>
void for_each_outer_tile(XYType const &X, XYType const &Y, AType *A, char const *what, F &&update) {
    auto const sizes = A->tile_sizes();
    if (sizes[0] != X.tile_sizes()[0] || sizes[1] != Y.tile_sizes()[0]) {
        EINSUMS_THROW_EXCEPTION(TensorCompatError, "{}: the rows of the matrix need the tiles of X, and its columns the tiles of Y.", what);
    }

    // Tiles are created before the loop below, which may neither insert into the map nor throw.
    std::vector<std::array<int, 2>> positions;
    for (int i = 0; i < X.grid_size(0); i++) {
        for (int j = 0; j < Y.grid_size(0); j++) {
            if (!X.has_zero_size(i) && !Y.has_zero_size(j) && X.has_tile(i) && Y.has_tile(j)) {
                positions.push_back({i, j});
                (void)A->tile(i, j);
            }
        }
    }

    EINSUMS_OMP_PARALLEL_FOR
    for (size_t k = 0; k < positions.size(); k++) {
        auto const [i, j] = positions[k];
        update(X.tile(i), Y.tile(j), &A->tiles().at(positions[k]));
    }
}

template <TiledTensorConcept AType, TiledTensorConcept XYType>
    requires requires {
        requires MatrixConcept<AType>;
        requires VectorConcept<XYType>;
        requires SameUnderlying<AType, XYType>;
    }
void ger(typename AType::ValueType alpha, XYType const &X, XYType const &Y, AType *A) {
    for_each_outer_tile(X, Y, A, "ger", [alpha](auto const &x, auto const &y, auto *a) { ger(alpha, x, y, a); });
}

template <TiledTensorConcept AType, TiledTensorConcept XYType>
    requires requires {
        requires MatrixConcept<AType>;
        requires VectorConcept<XYType>;
        requires SameUnderlying<AType, XYType>;
    }
void gerc(typename AType::ValueType alpha, XYType const &X, XYType const &Y, AType *A) {
    for_each_outer_tile(X, Y, A, "gerc", [alpha](auto const &x, auto const &y, auto *a) { gerc(alpha, x, y, a); });
}

EINSUMS_NAMESPACE_END(linear_algebra::detail)
