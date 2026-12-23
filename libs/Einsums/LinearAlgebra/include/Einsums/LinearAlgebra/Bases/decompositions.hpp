//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#pragma once

// Decompositions that write their results into tensors the caller already has, the generalized
// eigenproblem and the least-squares solve. Base.hpp includes this
// at its end, after the kernels they are built on, so including either header gives both.

#include <Einsums/BLAS.hpp>
#include <Einsums/LinearAlgebra/Base.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string_view>

EINSUMS_NAMESPACE_BEGIN(linear_algebra::detail)

/// Where LAPACK writes an output matrix or vector: the tensor itself, or @p work when it cannot be addressed.
template <typename T>
[[nodiscard]] T *lapack_target(einsums::detail::TensorImpl<T> &X, BufferVector<T> &work) {
    if (lapack_addressable(X)) {
        return X.data();
    }
    work.resize(X.dim(0) * (X.rank() == 1 ? 1 : X.dim(1)));
    return work.data();
}

/// Bring back an output LAPACK wrote through @ref lapack_target.
template <typename T>
void lapack_finish(einsums::detail::TensorImpl<T> &X, BufferVector<T> const &work) {
    if (!work.empty()) {
        lapack_unpack(work, X);
    }
}

/// Overwrite a matrix with ones on its diagonal and zeros elsewhere.
template <typename T>
void set_identity(einsums::detail::TensorImpl<T> &X) {
    for (std::size_t j = 0; j < X.dim(1); ++j) {
        for (std::size_t i = 0; i < X.dim(0); ++i) {
            X.subscript_no_check(i, j) = i == j ? T{1} : T{0};
        }
    }
}

/// Throw unless every tensor of a decomposition is a matrix.
template <typename... Impls>
void require_matrices(char const *routine, Impls const &...operands) {
    if (((operands.rank() != 2) || ...)) {
        EINSUMS_THROW_EXCEPTION(RankError, "{}: every matrix operand needs to be rank-2.", routine);
    }
}

/**
 * @brief @f$out = A^{alpha}@f$ for a symmetric or Hermitian @p A, through its eigendecomposition.
 *
 * With a negative @p alpha an eigenvalue smaller in magnitude than @p cutoff times the largest one
 * contributes nothing. So does one whose power is not a finite real number, such as the root of a
 * negative eigenvalue.
 *
 * @param[out] out A square matrix of @p A's order; it may be @p A itself.
 */
template <typename T>
void pow_into(einsums::detail::TensorImpl<T> const &A, RemoveComplexT<T> alpha, RemoveComplexT<T> cutoff,
              einsums::detail::TensorImpl<T> *out) {
    using Real = RemoveComplexT<T>;
    require_matrices("pow", A, *out);
    if (A.dim(0) != A.dim(1) || out->dim(0) != A.dim(0) || out->dim(1) != A.dim(0)) {
        EINSUMS_THROW_EXCEPTION(TensorCompatError,
                                "pow: the matrix needs to be square and the result the same shape; got ({}, {}) and ({}, {}).", A.dim(0),
                                A.dim(1), out->dim(0), out->dim(1));
    }
    std::size_t const n = A.dim(0);
    if (n == 0) {
        return;
    }

    BufferVector<T>    vectors;
    BufferVector<Real> values(n);
    lapack_pack(A, vectors);
    einsums::detail::TensorImpl<T>    V(vectors.data(), {n, n}, false);
    einsums::detail::TensorImpl<Real> w(values.data(), {n}, false);
    syev<true>(&V, &w);

    Real largest{0};
    for (Real const value : values) {
        largest = std::max(largest, std::abs(value));
    }

    BufferVector<T> scaled(vectors);
    for (std::size_t j = 0; j < n; ++j) {
        Real power = alpha < Real{0} && std::abs(values[j]) < cutoff * largest ? Real{0} : std::pow(values[j], alpha);
        if (!std::isfinite(power)) {
            power = Real{0};
        }
        for (std::size_t i = 0; i < n; ++i) {
            scaled[i + j * n] *= power;
        }
    }
    einsums::detail::TensorImpl<T> const S(scaled.data(), {n, n}, false);
    gemm('n', 'c', T{1}, S, V, T{0}, out);
}

/**
 * @brief The QR decomposition @f$A = QR@f$ into @p Q and @p R.
 *
 * For an m by n matrix, @p Q has m rows and either min(m, n) columns, the thin form, or m, the full
 * one. @p R has as many rows as @p Q has columns, and n columns.
 */
template <typename T>
void qr_into(einsums::detail::TensorImpl<T> const &A, einsums::detail::TensorImpl<T> *Q, einsums::detail::TensorImpl<T> *R) {
    require_matrices("qr", A, *Q, *R);
    std::size_t const m = A.dim(0), n = A.dim(1), k = std::min(m, n), columns = Q->dim(1);
    if (Q->dim(0) != m || (columns != k && columns != m) || R->dim(0) != columns || R->dim(1) != n) {
        EINSUMS_THROW_EXCEPTION(
            TensorCompatError,
            "qr: a ({0}, {1}) matrix needs Q ({0}, {2}) and R ({2}, {1}), or Q ({0}, {0}) and R ({0}, {1}); got Q ({3}, {4}) "
            "and R ({5}, {6}).",
            m, n, k, Q->dim(0), Q->dim(1), R->dim(0), R->dim(1));
    }
    if (k == 0) {
        set_identity(*Q);
        return; // R has no elements: a thin one has no rows, and a full one no rows or no columns.
    }

    BufferVector<T> factors, tau(k), reflectors(m * columns);
    lapack_pack(A, factors);
    auto const rows = static_cast<blas::int_t>(m);
    check_lapack_arguments("qr", blas::geqrf<T>(rows, static_cast<blas::int_t>(n), factors.data(), rows, tau.data()));

    std::copy_n(factors.data(), m * k, reflectors.data());
    for (std::size_t j = 0; j < n; ++j) {
        for (std::size_t i = 0; i < columns; ++i) {
            R->subscript_no_check(i, j) = i <= j ? factors[i + j * m] : T{0};
        }
    }

    blas::int_t info;
    if constexpr (IsComplexV<T>) {
        info = blas::ungqr<T>(rows, static_cast<blas::int_t>(columns), static_cast<blas::int_t>(k), reflectors.data(), rows, tau.data());
    } else {
        info = blas::orgqr<T>(rows, static_cast<blas::int_t>(columns), static_cast<blas::int_t>(k), reflectors.data(), rows, tau.data());
    }
    check_lapack_arguments("qr", info);
    lapack_unpack(reflectors, *Q);
}

/**
 * @brief The singular value decomposition @f$A = U\,diag(S)\,V^H@f$ into @p U, @p S and @p Vt.
 *
 * For an m by n matrix, @p S holds min(m, n) values in descending order. @p U has m rows and
 * min(m, n) or m columns; @p Vt has min(m, n) or n rows and n columns. Each is thin or full
 * independently of the other.
 */
template <typename T>
void svd_into(einsums::detail::TensorImpl<T> const &A, einsums::detail::TensorImpl<T> *U, einsums::detail::TensorImpl<RemoveComplexT<T>> *S,
              einsums::detail::TensorImpl<T> *Vt) {
    require_matrices("svd", A, *U, *Vt);
    std::size_t const m = A.dim(0), n = A.dim(1), k = std::min(m, n);
    if (S->rank() != 1 || S->dim(0) != k || U->dim(0) != m || (U->dim(1) != k && U->dim(1) != m) || Vt->dim(1) != n ||
        (Vt->dim(0) != k && Vt->dim(0) != n)) {
        EINSUMS_THROW_EXCEPTION(
            TensorCompatError,
            "svd: a ({0}, {1}) matrix needs U ({0}, {2}) or ({0}, {0}), S ({2}) and Vt ({2}, {1}) or ({1}, {1}); got U ({3}, "
            "{4}) and Vt ({5}, {6}).",
            m, n, k, U->dim(0), U->dim(1), Vt->dim(0), Vt->dim(1));
    }
    if (k == 0) {
        set_identity(*U);
        set_identity(*Vt);
        return;
    }

    BufferVector<T>                 a_work, u_work, vt_work, superb(k);
    BufferVector<RemoveComplexT<T>> s_work;
    lapack_pack(A, a_work);
    T   *u  = lapack_target(*U, u_work);
    auto s  = lapack_target(*S, s_work);
    T   *vt = lapack_target(*Vt, vt_work);

    blas::int_t const info = blas::gesvd(U->dim(1) == m ? 'A' : 'S', Vt->dim(0) == n ? 'A' : 'S', static_cast<blas::int_t>(m),
                                         static_cast<blas::int_t>(n), a_work.data(), static_cast<blas::int_t>(m), s, u,
                                         lapack_leading_dimension(*U), vt, lapack_leading_dimension(*Vt), superb.data());
    check_lapack_arguments("svd", info);
    if (info > 0) {
        EINSUMS_THROW_EXCEPTION(std::runtime_error, "svd: the algorithm did not converge; {} superdiagonals are not zero.", info);
    }
    lapack_finish(*U, u_work);
    lapack_finish(*S, s_work);
    lapack_finish(*Vt, vt_work);
}

/// The determinant of a square matrix, through its LU factorization; one for an empty matrix.
template <typename T>
[[nodiscard]] T determinant(einsums::detail::TensorImpl<T> const &A) {
    require_matrices("det", A);
    if (A.dim(0) != A.dim(1)) {
        EINSUMS_THROW_EXCEPTION(DimensionError, "det: the matrix needs to be square; got dims ({}, {}).", A.dim(0), A.dim(1));
    }
    std::size_t const n = A.dim(0);
    if (n == 0) {
        return T{1};
    }

    BufferVector<T>           factors;
    BufferVector<blas::int_t> pivots(n);
    lapack_pack(A, factors);
    auto const        order = static_cast<blas::int_t>(n);
    blas::int_t const info  = blas::getrf<T>(order, order, factors.data(), order, pivots.data());
    check_lapack_arguments("det", info);
    if (info > 0) {
        return T{0};
    }

    T value{1};
    for (std::size_t i = 0; i < n; ++i) {
        value *= factors[i + i * n];
        // Each interchange flips the sign. Pivots count from one.
        if (pivots[i] != static_cast<blas::int_t>(i + 1)) {
            value = -value;
        }
    }
    return value;
}

/**
 * @brief The generalized eigenproblem @f$A V = B V diag(W)@f$ for a symmetric or Hermitian @p A and a
 *        positive-definite @p B, both read from their lower triangles.
 *
 * @param[in]     vectors Whether to compute the eigenvectors.
 * @param[in,out] A       The matrix; on return its columns are the eigenvectors, normalized so that
 *                        @f$V^H B V = 1@f$, or unspecified without them.
 * @param[in,out] B       The metric; on return its lower Cholesky factor, as ::potrf leaves it.
 * @param[out]    W       The eigenvalues, in ascending order.
 * @param[in]     b_name  What to call @p B in an error.
 * @throws std::runtime_error If @p B is not positive definite or the algorithm does not converge.
 */
template <typename T>
void sygv(bool vectors, einsums::detail::TensorImpl<T> *A, einsums::detail::TensorImpl<T> *B,
          einsums::detail::TensorImpl<RemoveComplexT<T>> *W, std::string_view b_name) {
    require_matrices("sygv", *A, *B);
    std::size_t const n = A->dim(0);
    if (W->rank() != 1) {
        EINSUMS_THROW_EXCEPTION(RankError, "sygv: the eigenvalues need a rank-1 tensor; got rank {}.", W->rank());
    }
    if (A->dim(1) != n || B->dim(0) != n || B->dim(1) != n || W->dim(0) != n) {
        EINSUMS_THROW_EXCEPTION(TensorCompatError,
                                "sygv: two square matrices of one order and as many eigenvalues are needed; got ({}, {}), ({}, {}) and {}.",
                                A->dim(0), A->dim(1), B->dim(0), B->dim(1), W->dim(0));
    }
    if (n == 0) {
        return;
    }

    BufferVector<T>                 a_work, b_work;
    BufferVector<RemoveComplexT<T>> w_work;
    if (!lapack_addressable(*A)) {
        lapack_pack(*A, a_work);
    }
    if (!lapack_addressable(*B)) {
        lapack_pack(*B, b_work);
    }
    T                *a     = a_work.empty() ? A->data() : a_work.data();
    T                *b     = b_work.empty() ? B->data() : b_work.data();
    auto             *w     = lapack_target(*W, w_work);
    char const        job   = vectors ? 'V' : 'N';
    auto const        order = static_cast<blas::int_t>(n);
    blas::int_t const lda = lapack_leading_dimension(*A), ldb = lapack_leading_dimension(*B);
    blas::int_t       info;
    if constexpr (IsComplexV<T>) {
        info = blas::hegv<RemoveComplexT<T>>(1, job, 'L', order, a, lda, b, ldb, w);
    } else {
        info = blas::sygv<T>(1, job, 'L', order, a, lda, b, ldb, w);
    }
    check_lapack_arguments("sygv", info);
    if (info > order) {
        EINSUMS_THROW_EXCEPTION(std::runtime_error, "sygv: '{}' is not positive definite; its leading minor of order {} is not positive",
                                b_name, info - order);
    }
    if (info > 0) {
        EINSUMS_THROW_EXCEPTION(std::runtime_error, "sygv: the algorithm did not converge; {} off-diagonal elements are not zero.", info);
    }

    for (std::size_t j = 1; j < n; ++j) {
        std::fill_n(b + j * static_cast<std::size_t>(ldb), j, T{0});
    }
    lapack_finish(*A, a_work);
    lapack_finish(*B, b_work);
    lapack_finish(*W, w_work);
}

/**
 * @brief Solve @f$A X = B@f$ for an m by n @p A of full rank: in the least-squares sense when m >= n,
 *        and with the solution of smallest norm when m < n.
 *
 * @param[in,out] A      The matrix; its QR or LQ factorization on return.
 * @param[in,out] B      A matrix of max(m, n) rows, or a vector of that length. The first m rows are the
 *                       right-hand sides, and on return the first n rows are the solutions. When m > n the
 *                       squares of the remaining rows sum, column by column, to the squared residual.
 * @param[in]     a_name What to call @p A in an error.
 * @throws std::runtime_error If @p A is rank deficient.
 */
template <typename T>
void gels(einsums::detail::TensorImpl<T> *A, einsums::detail::TensorImpl<T> *B, std::string_view a_name) {
    require_matrices("gels", *A);
    if (B->rank() != 1 && B->rank() != 2) {
        EINSUMS_THROW_EXCEPTION(RankError, "gels: the right-hand side needs to be rank-1 or rank-2; got rank {}.", B->rank());
    }
    std::size_t const m = A->dim(0), n = A->dim(1), rows = std::max(m, n), nrhs = B->rank() == 1 ? 1 : B->dim(1);
    if (B->dim(0) != rows) {
        EINSUMS_THROW_EXCEPTION(TensorCompatError,
                                "gels: a ({}, {}) matrix needs a right-hand side of {} rows, room for both it and the solution; got {}.", m,
                                n, rows, B->dim(0));
    }
    if (rows == 0 || nrhs == 0) {
        return;
    }

    BufferVector<T> a_work, b_work;
    lapack_pack(*B, b_work);
    if (m == 0 || n == 0) {
        // No equations or no unknowns: the smallest solution is zero, and with no unknowns the
        // right-hand side is the residual already.
        if (m == 0) {
            std::fill(b_work.begin(), b_work.end(), T{0});
            lapack_unpack(b_work, *B);
        }
        return;
    }
    if (!lapack_addressable(*A)) {
        lapack_pack(*A, a_work);
    }
    // B is solved in a copy, so a rank-deficient matrix leaves it as it was.
    blas::int_t const info = blas::gels<T>('N', static_cast<blas::int_t>(m), static_cast<blas::int_t>(n), static_cast<blas::int_t>(nrhs),
                                           a_work.empty() ? A->data() : a_work.data(), lapack_leading_dimension(*A), b_work.data(),
                                           static_cast<blas::int_t>(rows));
    check_lapack_arguments("gels", info);
    if (info > 0) {
        EINSUMS_THROW_EXCEPTION(std::runtime_error,
                                "gels: '{}' does not have full rank; diagonal element {} of its triangular factor is zero", a_name, info);
    }
    lapack_finish(*A, a_work);
    lapack_unpack(b_work, *B);
}

EINSUMS_NAMESPACE_END(linear_algebra::detail)
