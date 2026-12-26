//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#include <Einsums/LinearAlgebra.hpp>
#include <Einsums/Tensor/Tensor.hpp>
#include <Einsums/TensorUtilities/CreateRandomDefinite.hpp>
#include <Einsums/TensorUtilities/CreateRandomSemidefinite.hpp>

#include <complex>
#include <limits>

#include <Einsums/Testing.hpp>

using namespace einsums;

namespace {

template <typename T>
Tensor<RemoveComplexT<T>, 1> eigenvalues(Tensor<T, 2> matrix) {
    Tensor<RemoveComplexT<T>, 1> values("w", matrix.dim(0));
    if constexpr (IsComplexV<T>) {
        linear_algebra::heev<false>(&matrix, &values);
    } else {
        linear_algebra::syev<false>(&matrix, &values);
    }
    return values;
}

template <typename T>
void check_hermitian(Tensor<T, 2> const &matrix) {
    auto const bound = 100 * std::numeric_limits<RemoveComplexT<T>>::epsilon();
    for (int i = 0; i < matrix.dim(0); i++) {
        for (int j = 0; j < matrix.dim(1); j++) {
            T mirrored = matrix(j, i);
            if constexpr (IsComplexV<T>) {
                mirrored = std::conj(mirrored);
            }
            CAPTURE(i, j);
            CHECK(std::abs(matrix(i, j) - mirrored) <= bound);
        }
    }
}

} // namespace

// The complex ones multiplied by the transpose of the eigenvectors instead of the conjugate transpose, which gave a
// matrix that was symmetric, not Hermitian, and so not definite either.
TEMPLATE_TEST_CASE("random definite matrices are Hermitian with eigenvalues of one sign", "[tensor-utilities]", float, double,
                   std::complex<float>, std::complex<double>) {
    using Real       = RemoveComplexT<TestType>;
    Real const bound = 100 * std::numeric_limits<Real>::epsilon();

    for (Real const mean : {Real(1), Real(-1)}) {
        CAPTURE(mean);
        auto const definite = create_random_definite<TestType>("A", 6, 6, mean);
        check_hermitian(definite);
        auto const values = eigenvalues(definite);
        for (int i = 0; i < 6; i++) {
            CHECK(values(i) * mean > Real(0));
        }

        auto const semidefinite = create_random_semidefinite<TestType>("A", 6, 6, mean, 2);
        check_hermitian(semidefinite);
        auto const with_zeros = eigenvalues(semidefinite);
        int        zeros      = 0;
        for (int i = 0; i < 6; i++) {
            CHECK(with_zeros(i) * mean >= -bound);
            zeros += std::abs(with_zeros(i)) <= bound ? 1 : 0;
        }
        CHECK(zeros == 2);
    }
}
