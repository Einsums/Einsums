//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#pragma once

#include <Einsums/BLAS.hpp>
#include <Einsums/BufferAllocator/BufferAllocator.hpp>
#include <Einsums/Config/Namespace.hpp>
#include <Einsums/Errors/Error.hpp>
#include <Einsums/Print.hpp>
#include <Einsums/TensorImpl/TensorImpl.hpp>

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <stdexcept>

EINSUMS_NAMESPACE_BEGIN(linear_algebra::detail)

/**
 * @brief Whether LAPACK can address a rank-1 or rank-2 tensor where it lies.
 *
 * LAPACK takes a leading dimension and no row increment, so the elements of a column have to be
 * adjacent. That rules out a row-major matrix, and a vector that is a row of a column-major one.
 */
template <typename T>
[[nodiscard]] bool lapack_addressable(einsums::detail::TensorImpl<T> const &X) {
    auto const rows = static_cast<std::ptrdiff_t>(X.dim(0));
    if (rows > 1 && static_cast<std::ptrdiff_t>(X.stride(0)) != 1) {
        return false;
    }
    return X.rank() == 1 || X.dim(1) <= 1 || static_cast<std::ptrdiff_t>(X.stride(1)) >= std::max<std::ptrdiff_t>(rows, 1);
}

/// The leading dimension of @p X where it lies, or of the packed copy that stands in for it.
template <typename T>
[[nodiscard]] blas::int_t lapack_leading_dimension(einsums::detail::TensorImpl<T> const &X) {
    if (X.rank() == 2 && X.dim(1) > 1 && lapack_addressable(X)) {
        return static_cast<blas::int_t>(X.stride(1));
    }
    return static_cast<blas::int_t>(std::max<std::size_t>(X.dim(0), 1));
}

/// Fill @p work with a column-major copy of @p X.
template <typename T>
void lapack_pack(einsums::detail::TensorImpl<T> const &X, BufferVector<T> &work) {
    std::size_t const rows = X.dim(0);
    std::size_t const cols = X.rank() == 1 ? 1 : X.dim(1);
    work.resize(rows * cols);
    for (std::size_t j = 0; j < cols; ++j) {
        for (std::size_t i = 0; i < rows; ++i) {
            work[i + j * rows] = X.rank() == 1 ? X.subscript_no_check(i) : X.subscript_no_check(i, j);
        }
    }
}

/// Copy @p work, a column-major image of @p X, back over it.
template <typename T>
void lapack_unpack(BufferVector<T> const &work, einsums::detail::TensorImpl<T> &X) {
    std::size_t const rows = X.dim(0);
    std::size_t const cols = X.rank() == 1 ? 1 : X.dim(1);
    for (std::size_t j = 0; j < cols; ++j) {
        for (std::size_t i = 0; i < rows; ++i) {
            if (X.rank() == 1) {
                X.subscript_no_check(i) = work[i];
            } else {
                X.subscript_no_check(i, j) = work[i + j * rows];
            }
        }
    }
}

/// A square coefficient matrix and a right-hand side with as many rows, or a throw that names @p routine.
template <typename T>
void check_solve_operands(char const *routine, einsums::detail::TensorImpl<T> const &A, einsums::detail::TensorImpl<T> const &B) {
    if (A.rank() != 2 || (B.rank() != 1 && B.rank() != 2)) {
        EINSUMS_THROW_EXCEPTION(RankError,
                                "{}: the coefficient matrix needs to be rank-2 and the right-hand side rank-1 or rank-2; got {}, {}.",
                                routine, A.rank(), B.rank());
    }
    if (A.dim(0) != A.dim(1) || A.dim(0) != B.dim(0)) {
        EINSUMS_THROW_EXCEPTION(
            TensorCompatError,
            "{}: the coefficient matrix needs to be square and the right-hand side needs as many rows; A dims: ({}, {}), "
            "B dim: {}.",
            routine, A.dim(0), A.dim(1), B.dim(0));
    }
    if (A.data() != nullptr && A.data() == B.data()) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "{}: the right-hand side is the coefficient matrix's own storage.", routine);
    }
}

/// Throw when LAPACK rejected an argument, which is a bug in the caller rather than a property of the matrix.
inline void check_lapack_arguments(char const *routine, blas::int_t info) {
    if (info < 0) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "{}: argument {} has an invalid value!", routine, print::ordinal(-info));
    }
}

/**
 * @brief The Cholesky factorization @f$A = L L^H@f$ of a positive-definite matrix, in place.
 *
 * Only the lower triangle of @p A is read. On success @p A holds @f$L@f$ with its strict upper
 * triangle set to zero, so the result is the factor itself and not LAPACK's packing of it, which
 * leaves the old elements there for a later product to pick up.
 *
 * @param[in,out] A The matrix. Its contents are unspecified after a failure.
 * @return 0, or the order of the first leading minor that is not positive.
 */
template <typename T>
[[nodiscard]] int potrf(einsums::detail::TensorImpl<T> *A) {
    if (A->rank() != 2) {
        EINSUMS_THROW_EXCEPTION(RankError, "potrf: the matrix needs to be rank-2; got rank {}.", A->rank());
    }
    if (A->dim(0) != A->dim(1)) {
        EINSUMS_THROW_EXCEPTION(TensorCompatError, "potrf: the matrix needs to be square; got dims ({}, {}).", A->dim(0), A->dim(1));
    }

    std::size_t const n = A->dim(0);
    if (n == 0) {
        return 0;
    }

    BufferVector<T> work;
    bool const      in_place = lapack_addressable(*A);
    if (!in_place) {
        lapack_pack(*A, work);
    }
    T                *a    = in_place ? A->data() : work.data();
    blas::int_t const lda  = lapack_leading_dimension(*A);
    blas::int_t const info = blas::potrf<T>('L', static_cast<blas::int_t>(n), a, lda);
    check_lapack_arguments("potrf", info);
    if (info > 0) {
        return static_cast<int>(info);
    }

    for (std::size_t j = 1; j < n; ++j) {
        std::fill_n(a + j * static_cast<std::size_t>(lda), j, T{0});
    }
    if (!in_place) {
        lapack_unpack(work, *A);
    }
    return 0;
}

/**
 * @brief Solve @f$A X = B@f$ in place against the factor ::potrf left in @p L.
 *
 * @param[in]     L The lower Cholesky factor; only its lower triangle is read.
 * @param[in,out] B The right-hand sides, one per column or a single vector; the solutions on return.
 */
template <typename T>
void potrs(einsums::detail::TensorImpl<T> const &L, einsums::detail::TensorImpl<T> *B) {
    check_solve_operands("potrs", L, *B);
    std::size_t const n    = L.dim(0);
    std::size_t const nrhs = B->rank() == 1 ? 1 : B->dim(1);
    if (n == 0 || nrhs == 0) {
        return;
    }

    BufferVector<T> l_work, b_work;
    bool const      l_in_place = lapack_addressable(L), b_in_place = lapack_addressable(*B);
    if (!l_in_place) {
        lapack_pack(L, l_work);
    }
    if (!b_in_place) {
        lapack_pack(*B, b_work);
    }
    blas::int_t const info =
        blas::potrs<T>('L', static_cast<blas::int_t>(n), static_cast<blas::int_t>(nrhs), l_in_place ? L.data() : l_work.data(),
                       lapack_leading_dimension(L), b_in_place ? B->data() : b_work.data(), lapack_leading_dimension(*B));
    check_lapack_arguments("potrs", info);
    if (!b_in_place) {
        lapack_unpack(b_work, *B);
    }
}

/**
 * @brief Solve @f$A X = B@f$ in place for a positive-definite @p A.
 *
 * @param[in,out] A The matrix, of which only the lower triangle is read; its Cholesky factor on return, as ::potrf leaves it.
 * @param[in,out] B The right-hand sides; the solutions on return, or untouched when the factorization fails.
 * @return 0, or the order of the first leading minor that is not positive.
 */
template <typename T>
[[nodiscard]] int posv(einsums::detail::TensorImpl<T> *A, einsums::detail::TensorImpl<T> *B) {
    check_solve_operands("posv", *A, *B);
    int const info = potrf(A);
    if (info == 0) {
        potrs(*A, B);
    }
    return info;
}

/**
 * @brief Solve @f$op(A) X = B@f$ in place for a triangular @p A.
 *
 * @param[in]     lower Whether @p A is lower triangular; the other triangle is not read.
 * @param[in]     trans @c 'n', @c 't' or @c 'c', in either case: @f$op(A)@f$ is @f$A@f$, @f$A^T@f$ or @f$A^H@f$.
 * @param[in]     unit  Whether the diagonal is taken to be one and not read.
 * @param[in]     A     The triangular matrix.
 * @param[in,out] B     The right-hand sides; the solutions on return, or untouched when @p A is singular.
 * @return 0, or the one-based position of the first diagonal element that is exactly zero.
 */
template <typename T>
[[nodiscard]] int trtrs(bool lower, char trans, bool unit, einsums::detail::TensorImpl<T> const &A, einsums::detail::TensorImpl<T> *B) {
    check_solve_operands("trtrs", A, *B);
    if (trans == '\0' || std::strchr("ntcNTC", trans) == nullptr) {
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "trtrs: the transpose flag needs to be 'n', 't' or 'c'.");
    }
    std::size_t const n    = A.dim(0);
    std::size_t const nrhs = B->rank() == 1 ? 1 : B->dim(1);
    if (n == 0 || nrhs == 0) {
        return 0;
    }

    BufferVector<T> a_work, b_work;
    bool const      a_in_place = lapack_addressable(A), b_in_place = lapack_addressable(*B);
    if (!a_in_place) {
        lapack_pack(A, a_work);
    }
    if (!b_in_place) {
        lapack_pack(*B, b_work);
    }
    blas::int_t const info =
        blas::trtrs<T>(lower ? 'L' : 'U', trans, unit ? 'U' : 'N', static_cast<blas::int_t>(n), static_cast<blas::int_t>(nrhs),
                       a_in_place ? A.data() : a_work.data(), lapack_leading_dimension(A), b_in_place ? B->data() : b_work.data(),
                       lapack_leading_dimension(*B));
    check_lapack_arguments("trtrs", info);
    if (info == 0 && !b_in_place) {
        lapack_unpack(b_work, *B);
    }
    return static_cast<int>(info);
}

EINSUMS_NAMESPACE_END(linear_algebra::detail)
