//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#pragma once

/// @file DenseReference.hpp
/// Column-major matrices and the plain loops the BLAS tests compare against. Nothing here calls BLAS.

#include <Einsums/BLAS.hpp>
#include <Einsums/Concepts/Complex.hpp>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdlib>
#include <limits>
#include <random>
#include <type_traits>
#include <vector>

#include <Einsums/Testing.hpp>

namespace dense_reference {

using einsums::blas::int_t;

template <typename T>
using Real = einsums::RemoveComplexT<T>;

/// The type the loops compute in: double, or complex double.
template <typename T>
using Wide = std::conditional_t<einsums::IsComplexV<T>, std::complex<double>, double>;

template <typename T>
T conj(T value) {
    if constexpr (einsums::IsComplexV<T>) {
        return std::conj(value);
    } else {
        return value;
    }
}

/// A value with the given parts; a real type drops the imaginary one.
template <typename T>
T scalar(double re, double im = 0.0) {
    if constexpr (einsums::IsComplexV<T>) {
        return T(static_cast<Real<T>>(re), static_cast<Real<T>>(im));
    } else {
        return static_cast<T>(re);
    }
}

template <typename T>
T nan_value() {
    double const nan = std::numeric_limits<double>::quiet_NaN();
    return scalar<T>(nan, nan);
}

/// Uniform in [-1, 1], the same on every run.
template <typename T>
T random_value() {
    static std::mt19937                    gen(20261224);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    double const                           re = dist(gen);
    return scalar<T>(re, einsums::IsComplexV<T> ? dist(gen) : 0.0);
}

template <typename T>
std::vector<T> random_vector(std::size_t n) {
    std::vector<T> x(n);
    std::ranges::generate(x, random_value<T>);
    return x;
}

/// Where element @p i of an @p n vector with increment @p inc sits: a negative increment starts at the
/// far end.
inline std::size_t at(int_t n, int_t i, int_t inc) {
    return static_cast<std::size_t>(inc < 0 ? (n - 1 - i) * -inc : i * inc);
}

template <typename T>
double tolerance(double scale) {
    return 64.0 * std::numeric_limits<Real<T>>::epsilon() * (1.0 + scale);
}

template <typename T>
void check_close(std::vector<T> const &got, std::vector<Wide<T>> const &want, double scale = 1.0) {
    REQUIRE(got.size() == want.size());
    double worst = 0.0;
    for (std::size_t i = 0; i < got.size(); i++) {
        double const error = std::abs(Wide<T>(got[i]) - want[i]);
        // Not std::max, which drops a NaN.
        worst = error <= worst ? worst : error;
    }
    CHECK(worst <= tolerance<T>(scale));
}

template <typename T>
std::vector<Wide<T>> widen(std::vector<T> const &x) {
    return {x.begin(), x.end()};
}

/// A column-major matrix whose leading dimension leaves two rows of padding. The padding holds a marker,
/// so padding_intact() tells a routine that wrote where it had no business to.
template <typename T>
struct Matrix {
    static constexpr double marker = 777.0;

    Matrix(int_t rows, int_t cols)
        : m(rows), n(cols), ld(rows + 2), data(static_cast<std::size_t>(ld * std::max<int_t>(cols, 1)), scalar<T>(marker)) {
        for (int_t j = 0; j < n; j++) {
            for (int_t i = 0; i < m; i++) {
                (*this)(i, j) = T{0};
            }
        }
    }

    static Matrix random(int_t rows, int_t cols) {
        Matrix a(rows, cols);
        a.fill([](int_t, int_t) { return random_value<T>(); });
        return a;
    }

    static Matrix identity(int_t n) {
        Matrix a(n, n);
        a.fill([](int_t i, int_t j) { return scalar<T>(i == j ? 1.0 : 0.0); });
        return a;
    }

    /// Hermitian, or symmetric when @p symmetric is set, which differ only for complex types.
    static Matrix hermitian(int_t n, bool symmetric = false) {
        Matrix a = random(n, n);
        for (int_t j = 0; j < n; j++) {
            for (int_t i = 0; i < j; i++) {
                a(j, i) = symmetric ? a(i, j) : conj(a(i, j));
            }
            if (!symmetric) {
                a(j, j) = scalar<T>(std::real(a(j, j)));
            }
        }
        return a;
    }

    /// Hermitian with eigenvalues well above zero.
    static Matrix positive_definite(int_t n) {
        Matrix a = hermitian(n);
        for (int_t i = 0; i < n; i++) {
            a(i, i) += scalar<T>(2.0 * static_cast<double>(n));
        }
        return a;
    }

    template <typename F>
    void fill(F const &f) {
        for (int_t j = 0; j < n; j++) {
            for (int_t i = 0; i < m; i++) {
                (*this)(i, j) = f(i, j);
            }
        }
    }

    T       &operator()(int_t i, int_t j) { return data[static_cast<std::size_t>(i + j * ld)]; }
    T const &operator()(int_t i, int_t j) const { return data[static_cast<std::size_t>(i + j * ld)]; }

    [[nodiscard]] bool padding_intact() const {
        for (int_t j = 0; j < n; j++) {
            for (int_t i = m; i < ld; i++) {
                if (data[static_cast<std::size_t>(i + j * ld)] != scalar<T>(marker)) {
                    return false;
                }
            }
        }
        return true;
    }

    int_t          m, n, ld;
    std::vector<T> data;
};

/// op(a) for a BLAS transpose character.
template <typename T>
Matrix<T> op(char trans, Matrix<T> const &a) {
    if (trans == 'n') {
        return a;
    }
    Matrix<T> b(a.n, a.m);
    b.fill([&](int_t i, int_t j) { return trans == 'c' ? conj(a(j, i)) : a(j, i); });
    return b;
}

/// The triangle of @p a that @p uplo names, the rest zero, with a unit diagonal when @p diag is 'u'.
template <typename T>
Matrix<T> triangle(char uplo, char diag, Matrix<T> const &a) {
    Matrix<T> b(a.m, a.n);
    b.fill([&](int_t i, int_t j) {
        if (i == j) {
            return diag == 'u' ? scalar<T>(1.0) : a(i, j);
        }
        return (uplo == 'u') == (i < j) ? a(i, j) : T{0};
    });
    return b;
}

/// @p a with NaN in the triangle @p uplo does not name, for a routine that must read only the other.
template <typename T>
Matrix<T> poison_other_triangle(char uplo, Matrix<T> a) {
    for (int_t j = 0; j < a.n; j++) {
        for (int_t i = 0; i < a.m; i++) {
            if (i != j && (uplo == 'u') != (i < j)) {
                a(i, j) = nan_value<T>();
            }
        }
    }
    return a;
}

template <typename T>
Matrix<T> multiply(Matrix<T> const &a, Matrix<T> const &b) {
    REQUIRE(a.n == b.m);
    Matrix<T> c(a.m, b.n);
    c.fill([&](int_t i, int_t j) {
        Wide<T> sum{0};
        for (int_t k = 0; k < a.n; k++) {
            sum += Wide<T>(a(i, k)) * Wide<T>(b(k, j));
        }
        return static_cast<T>(sum);
    });
    return c;
}

/// alpha a + beta b, without reading b when beta is zero.
template <typename T>
Matrix<T> combine(T alpha, Matrix<T> const &a, T beta, Matrix<T> const &b) {
    Matrix<T> c(a.m, a.n);
    c.fill([&](int_t i, int_t j) { return alpha * a(i, j) + (beta == T{0} ? T{0} : beta * b(i, j)); });
    return c;
}

template <typename T>
void check_close(Matrix<T> const &got, Matrix<T> const &want, double scale = 1.0) {
    REQUIRE(got.m == want.m);
    REQUIRE(got.n == want.n);
    double worst = 0.0;
    for (int_t j = 0; j < got.n; j++) {
        for (int_t i = 0; i < got.m; i++) {
            double const error = std::abs(Wide<T>(got(i, j)) - Wide<T>(want(i, j)));
            worst              = error <= worst ? worst : error; // not std::max, which drops a NaN
        }
    }
    CHECK(worst <= tolerance<T>(scale * static_cast<double>(1 + got.m + got.n)));
    CHECK(got.padding_intact());
}

/// The first @p cols columns.
template <typename T>
Matrix<T> columns(Matrix<T> const &a, int_t cols) {
    Matrix<T> b(a.m, cols);
    b.fill([&](int_t i, int_t j) { return a(i, j); });
    return b;
}

/// The first @p rows rows.
template <typename T>
Matrix<T> rows(Matrix<T> const &a, int_t rows) {
    Matrix<T> b(rows, a.n);
    b.fill([&](int_t i, int_t j) { return a(i, j); });
    return b;
}

/// Checks that the columns of @p q are orthonormal.
template <typename T>
void check_orthonormal(Matrix<T> const &q) {
    check_close(multiply(op('c', q), q), Matrix<T>::identity(q.n));
}

} // namespace dense_reference

/// Runs a case in every type BLAS has.
#define BLAS_TEST_CASE(NAME, TAGS)         TEMPLATE_TEST_CASE(NAME, TAGS, float, double, std::complex<float>, std::complex<double>)
#define COMPLEX_BLAS_TEST_CASE(NAME, TAGS) TEMPLATE_TEST_CASE(NAME, TAGS, std::complex<float>, std::complex<double>)
#define REAL_BLAS_TEST_CASE(NAME, TAGS)    TEMPLATE_TEST_CASE(NAME, TAGS, float, double)
