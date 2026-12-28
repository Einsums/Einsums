//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#pragma once

// The enumerations that select how a linear algebra routine runs, apart from the routines, so a
// header can take one in a signature without including any implementation.

#include <Einsums/Config/Namespace.hpp>
#include <Einsums/Python/Annotations.hpp>

EINSUMS_NAMESPACE_BEGIN(linear_algebra)

/**
 * @brief Indicates the type of norm to compute.
 */
enum class APIARY_EXPOSE APIARY_MODULE("linalg") Norm : char{
    MAXABS    = 'M', /**< \f$val = max(abs(Aij))\f$, largest absolute value of the matrix A. */
    ONE       = '1', /**< \f$val = norm1(A)\f$, 1-norm of the matrix A (maximum column sum) */
    INFTY     = 'I', /**< \f$val = normI(A)\f$, infinity norm of the matrix A (maximum row sum) */
    FROBENIUS = 'F', /**< \f$val = normF(A)\f$, Frobenius norm of the matrix A (square root of sum of squares). */
    TWO       = '2'  /**< @f$val = \sqrt{max(\lambda(A^H A))}@f$, norm induced by the 2-norm of a vector. Also called the spectral norm. */
};

/// Transpose mode for a matrix operand, mapping 1:1 onto the BLAS op flag.
/// Enumerators are the BLAS letters. ``None`` is avoided because it is a Python
/// keyword.
enum class APIARY_EXPOSE APIARY_MODULE("linalg") Transpose : char{
    N = 'N', /**< op(A) = A (no transpose). */
    T = 'T', /**< op(A) = A^T (transpose, no conjugation). */
    C = 'C'  /**< op(A) = A^H = conj(A)^T (conjugate transpose). */
};

/**
 * Compute modes for the singular value decomposition.
 *
 * @versionadded{1.0.0}
 * @versionchangeddesc{2.0.0}
 *      The enum member names are now all caps to match the recommended style. The overwrite option is also removed since the
 *      input should be const and should not be overwritten.
 * @endversion
 */
enum class APIARY_EXPOSE APIARY_MODULE("linalg") Vectors : char{
    ALL  = 'A' /**< Compute all vectors. */,
    SOME = 'S' /**< Compute some of the vectors. The number is the smaller of the number of rows and columns. */,
    // Unused since the A tensor should be const.
    // OVERWRITE = 'O', /**< Put the output of U into the A tensor. */
    NONE = 'N' /**< Don't compute any vectors. */
};

EINSUMS_NAMESPACE_END(linear_algebra)
