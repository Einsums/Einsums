//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#pragma once

#include <Einsums/Config.hpp>

#include <Einsums/BLAS.hpp>
#include <Einsums/Concepts/TensorConcepts.hpp>
#include <Einsums/Errors/Error.hpp>
#include <Einsums/Errors/ThrowException.hpp>
#include <Einsums/Hardware/CpuInfo.hpp>
#include <Einsums/LinearAlgebra/Base.hpp>
#include <Einsums/Print.hpp>

#include <exception>
#include <stdexcept>

EINSUMS_NAMESPACE_BEGIN(linear_algebra::detail)

/**
 * @brief Run @p body on every block of @p A that has elements, in parallel.
 *
 * An exception may not leave a parallel region: one that does ends the process. So each is caught
 * where it is thrown, and the one from the lowest block is thrown again from here.
 *
 * @param[in] A The tensor whose blocks are walked.
 * @param[in] body What to do with one, taking its position.
 */
template <BlockTensorConcept AType, typename F>
void for_each_block(AType const &A, F &&body) {
    int const          count = static_cast<int>(A.num_blocks());
    int                first = count;
    std::exception_ptr failure;

    EINSUMS_OMP_PARALLEL_FOR
    for (int i = 0; i < count; i++) {
        if (A.block_dim(i) == 0) {
            continue;
        }
        try {
            body(i);
        } catch (...) {
            EINSUMS_OMP_PRAGMA(critical(einsums_block_failure))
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

template <BlockTensorConcept AType, typename T = RemoveComplexT<typename AType::ValueType>>
void sum_square(AType const &A, T *scale, T *sumsq) {

    for (size_t i = 0; i < A.num_blocks(); i++) {
        if (A.block_dim(i) == 0) {
            continue;
        }

        sum_square(A.block(i), scale, sumsq);
    }
}

template <BlockTensorConcept AType, BlockTensorConcept BType, BlockTensorConcept CType, typename U>
    requires requires {
        requires SameUnderlyingAndRank<AType, BType, CType>;
        requires MatrixConcept<AType>;
        requires std::convertible_to<U, typename AType::ValueType>;
    }
void gemm(char transA, char transB, U const alpha, AType const &A, BType const &B, U const beta, CType *C) {
    if (A.num_blocks() != B.num_blocks() || A.num_blocks() != C->num_blocks() || B.num_blocks() != C->num_blocks()) {
        EINSUMS_THROW_EXCEPTION(TensorCompatError, "gemm: Tensors need the same number of blocks.");
    }

    using T = typename AType::ValueType;

    bool tA = std::tolower(transA) != 'n', tB = std::tolower(transB) != 'n';

    if (!strchr("CNTcnt", transA) || !strchr("CNTcnt", transB)) {
        EINSUMS_THROW_EXCEPTION(
            std::invalid_argument,
            "The transposition parameters were invalid! They must be either n, c, or t, case insensitive. Got transA: {} and transB: {}.",
            transA, transB);
    }

    EINSUMS_OMP_PARALLEL_FOR
    for (int i = 0; i < A.num_blocks(); i++) {
        if (A.block_dim(i) == 0) {
            continue;
        }
        gemm(transA, transB, static_cast<T>(alpha), A.block(i), B.block(i), static_cast<T>(beta), &(C->block(i)));
    }
}

template <bool TransA, bool TransB, BlockTensorConcept AType, BlockTensorConcept BType, BlockTensorConcept CType, typename U>
    requires requires {
        requires SameUnderlyingAndRank<AType, BType, CType>;
        requires MatrixConcept<AType>;
        requires std::convertible_to<U, typename AType::ValueType>;
    }
void gemm(U const alpha, AType const &A, BType const &B, U const beta, CType *C) {
    gemm((TransA) ? 't' : 'n', (TransB) ? 't' : 'n', alpha, A, B, beta, C);
}

template <bool ComputeEigenvectors = true, BlockTensorConcept AType, VectorConcept WType>
    requires requires {
        requires SameUnderlying<AType, WType>;
        requires NotComplex<AType>;
        requires MatrixConcept<AType>;
    }
void syev(AType *A, WType *W) {
    for_each_block(*A, [&](int i) {
        auto out_block = (*W)(A->block_range(i));
        syev<ComputeEigenvectors>(&(A->block(i)), &out_block);
    });
}

template <bool ComputeEigenvectors = true, BlockTensorConcept AType, VectorConcept WType>
    requires requires {
        requires MatrixConcept<AType>;
        requires Complex<AType>;
        requires std::is_same_v<RemoveComplexT<typename AType::ValueType>, typename WType::ValueType>;
    }
void heev(AType *A, WType *W) {
    for_each_block(*A, [&](int i) {
        auto out_block = (*W)(A->block_range(i));
        heev<ComputeEigenvectors>(&(A->block(i)), &out_block);
    });
}

template <BlockTensorConcept AType>
void scale(typename AType::ValueType alpha, AType *A) {
    EINSUMS_OMP_PARALLEL_FOR
    for (int i = 0; i < A->num_blocks(); i++) {
        if (A->block_dim(i) == 0) {
            continue;
        }
        scale(alpha, &(A->block(i)));
    }
}

template <BlockTensorConcept AType>
    requires MatrixConcept<AType>
void scale_row(size_t row, typename AType::ValueType alpha, AType *A) {
    int  block_ind = A->block_of(row);
    auto temp      = A->block(block_ind)(row - A->block_range(block_ind)[0], All);
    scale(alpha, &temp);
}

template <BlockTensorConcept AType>
    requires MatrixConcept<AType>
void scale_column(size_t column, typename AType::ValueType alpha, AType *A) {
    int  block_ind = A->block_of(column);
    auto temp      = A->block(block_ind)(All, column - A->block_range(block_ind)[0]);
    scale(alpha, &temp);
}

/// Elements a block-structured reduction will actually touch.
///
/// The region is gated on total elements (@ref einsums::hardware::omp_min_parallel_elements), not
/// block count: a threaded block dot cost a flat ~60 us against 0.5 us serial for two 8x8 blocks.
template <typename AType>
size_t block_reduction_elements(AType const &A) {
    size_t elements = 0;
    for (int i = 0; i < A.num_blocks(); i++) {
        size_t const dim = A.block_dim(i);
        elements += dim * dim;
    }
    return elements;
}

template <BlockTensorConcept AType, BlockTensorConcept BType>
    requires SameRank<AType, BType>
auto dot(AType const &A, BType const &B) -> BiggestTypeT<typename AType::ValueType, typename BType::ValueType> {
    if (A.num_blocks() != B.num_blocks()) {
        return dot(typename AType::StoredType(A), typename BType::StoredType(B));
    }

    if (A.ranges() != B.ranges()) {
        return dot(typename AType::StoredType(A), typename BType::StoredType(B));
    }

    using T = BiggestTypeT<typename AType::ValueType, typename BType::ValueType>;

    T out{0};

#pragma omp parallel for reduction(+ : out) if (block_reduction_elements(A) >= hardware::omp_min_parallel_elements())
    for (int i = 0; i < A.num_blocks(); i++) {
        if (A.block_dim(i) == 0) {
            continue;
        }
        out += dot(A.block(i), B.block(i));
    }

    return out;
}

template <BlockTensorConcept AType, BlockTensorConcept BType>
    requires SameRank<AType, BType>
auto true_dot(AType const &A, BType const &B) -> BiggestTypeT<typename AType::ValueType, typename BType::ValueType> {
    if (A.num_blocks() != B.num_blocks()) {
        return true_dot(typename AType::StoredType(A), typename BType::StoredType(B));
    }

    if (A.ranges() != B.ranges()) {
        return true_dot(typename AType::StoredType(A), typename BType::StoredType(B));
    }

    using T = BiggestTypeT<typename AType::ValueType, typename BType::ValueType>;

    T out{0};

#pragma omp parallel for reduction(+ : out) if (block_reduction_elements(A) >= hardware::omp_min_parallel_elements())
    for (int i = 0; i < A.num_blocks(); i++) {
        if (A.block_dim(i) == 0) {
            continue;
        }
        out += true_dot(A.block(i), B.block(i));
    }

    return out;
}

template <BlockTensorConcept AType, BlockTensorConcept BType, BlockTensorConcept CType>
    requires SameRank<AType, BType, CType>
auto dot(AType const &A, BType const &B, CType const &C)
    -> BiggestTypeT<typename AType::ValueType, typename BType::ValueType, typename CType::ValueType> {
    if (A.num_blocks() != B.num_blocks() || A.num_blocks() != C.num_blocks() || B.num_blocks() != C.num_blocks()) {
        return dot(AType::StoredType(A), BType::StoredType(B), CType::StoredType(C));
    }

    if (A.ranges() != B.ranges() || A.ranges() != C.ranges() || B.ranges() != C.ranges()) {
        return dot(AType::StoredType(A), BType::StoredType(B), CType::StoredType(C));
    }

    using T = BiggestTypeT<typename AType::ValueType, typename BType::ValueType, typename CType::ValueType>;

    T out{0};

#pragma omp parallel for reduction(+ : out) if (block_reduction_elements(A) >= hardware::omp_min_parallel_elements())
    for (int i = 0; i < A.num_blocks(); i++) {
        if (A.block_dim(i) == 0) {
            continue;
        }
        out += dot(A.block(i), B.block(i), C.block(i));
    }

    return out;
}

template <BlockTensorConcept XType, BlockTensorConcept YType>
    requires SameUnderlyingAndRank<XType, YType>
void axpy(typename XType::ValueType alpha, XType const &X, YType *Y) {

    if (X.num_blocks() != Y->num_blocks()) {
        EINSUMS_THROW_EXCEPTION(TensorCompatError, "axpy: Tensors need to have the same number of blocks.");
    }

    if (X.ranges() != Y->ranges()) {
        EINSUMS_THROW_EXCEPTION(DimensionError, "axpy: Tensor blocks need to be compatible.");
    }

    EINSUMS_OMP_PARALLEL_FOR
    for (int i = 0; i < X.num_blocks(); i++) {
        if (X.block_dim(i) == 0) {
            continue;
        }

        axpy(alpha, X[i], &(Y->block(i)));
    }
}

template <BlockTensorConcept XType, BlockTensorConcept YType>
    requires SameUnderlyingAndRank<XType, YType>
void axpby(typename XType::ValueType alpha, XType const &X, typename YType::ValueType beta, YType *Y) {

    if (X.num_blocks() != Y->num_blocks()) {
        EINSUMS_THROW_EXCEPTION(TensorCompatError, "axpby: Tensors need to have the same number of blocks.");
    }

    if (X.ranges() != Y->ranges()) {
        EINSUMS_THROW_EXCEPTION(DimensionError, "axpby: Tensor blocks need to be compatible.");
    }

    EINSUMS_OMP_PARALLEL_FOR
    for (int i = 0; i < X.num_blocks(); i++) {
        if (X.block_dim(i) == 0) {
            continue;
        }
        axpby(alpha, X[i], beta, &(Y->block(i)));
    }
}

template <BlockTensorConcept AType, BlockTensorConcept BType, BlockTensorConcept CType>
    requires SameUnderlyingAndRank<AType, BType, CType>
void direct_product(typename AType::ValueType alpha, AType const &A, BType const &B, typename CType::ValueType beta, CType *C) {
    EINSUMS_OMP_PARALLEL_FOR
    for (int i = 0; i < A.num_blocks(); i++) {
        if (A.block_dim(i) == 0) {
            continue;
        }
        direct_product(alpha, A.block(i), B.block(i), beta, &(C->block(i)));
    }
}

template <BlockTensorConcept AType>
    requires MatrixConcept<AType>
auto pow(AType const &a, typename AType::ValueType alpha,
         typename AType::ValueType cutoff = std::numeric_limits<typename AType::ValueType>::epsilon()) -> RemoveViewT<AType> {
    RemoveViewT<AType> out{"pow result", a.vector_dims()};

    for_each_block(a, [&](int i) { out[i] = pow(a[i], alpha, cutoff); });

    return out;
}

EINSUMS_NAMESPACE_END(linear_algebra::detail)
