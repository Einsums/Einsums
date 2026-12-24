//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

// The matrix-vector and matrix-matrix routines against plain loops. Every matrix has padding below its
// rows, and a routine that names one triangle gets NaN in the other.

#include "DenseReference.hpp"

using namespace dense_reference;
namespace blas = einsums::blas;

namespace {

template <typename T>
Matrix<T> filled(int_t m, int_t n, T value) {
    Matrix<T> a(m, n);
    a.fill([&](int_t, int_t) { return value; });
    return a;
}

/// c where @p uplo names it, and @p before elsewhere.
template <typename T>
Matrix<T> only_triangle(char uplo, Matrix<T> const &c, Matrix<T> const &before) {
    Matrix<T> out = before;
    out.fill([&](int_t i, int_t j) { return (uplo == 'u' ? i <= j : i >= j) ? c(i, j) : before(i, j); });
    return out;
}

} // namespace

BLAS_TEST_CASE("gemv multiplies a matrix and a vector", "[blas][gemv]") {
    using T           = TestType;
    int_t const m     = 7;
    int_t const n     = 5;
    T const     alpha = scalar<T>(1.5, -0.5);
    auto const  a     = Matrix<T>::random(m, n);
    for (char const trans : {'n', 't', 'c'}) {
        auto const b = op(trans, a);
        for (int_t const incx : {1, 2, -1}) {
            for (int_t const incy : {1, 3, -2}) {
                for (T const beta : {T{0}, scalar<T>(0.5, 0.25)}) {
                    CAPTURE(trans, incx, incy, beta);
                    auto const x = random_vector<T>(3 * m);
                    auto       y = random_vector<T>(3 * m);
                    auto       w = widen(y);
                    for (int_t i = 0; i < b.m; i++) {
                        Wide<T> sum{0};
                        for (int_t j = 0; j < b.n; j++) {
                            sum += Wide<T>(b(i, j)) * Wide<T>(x[at(b.n, j, incx)]);
                        }
                        auto &out = w[at(b.m, i, incy)];
                        out       = Wide<T>(alpha) * sum + Wide<T>(beta) * out;
                        if (beta == T{0}) {
                            y[at(b.m, i, incy)] = nan_value<T>(); // must not be read
                        }
                    }
                    blas::gemv(trans, m, n, alpha, a.data.data(), a.ld, x.data(), incx, beta, y.data(), incy);
                    check_close(y, w, n);
                }
            }
        }
    }
}

BLAS_TEST_CASE("ger and gerc add an outer product", "[blas][ger]") {
    using T           = TestType;
    int_t const m     = 6;
    int_t const n     = 4;
    T const     alpha = scalar<T>(1.5, -0.5);
    for (int_t const incx : {1, 2, -1}) {
        for (int_t const incy : {1, 3, -2}) {
            CAPTURE(incx, incy);
            auto const a = Matrix<T>::random(m, n);
            auto const x = random_vector<T>(3 * m), y = random_vector<T>(3 * m);
            auto       want = a, want_conj = a, got = a;
            want.fill([&](int_t i, int_t j) { return a(i, j) + alpha * x[at(m, i, incx)] * y[at(n, j, incy)]; });
            want_conj.fill([&](int_t i, int_t j) { return a(i, j) + alpha * x[at(m, i, incx)] * conj(y[at(n, j, incy)]); });
            blas::ger(m, n, alpha, x.data(), incx, y.data(), incy, got.data.data(), got.ld);
            check_close(got, want);
            if constexpr (einsums::IsComplexV<T>) {
                got = a;
                blas::gerc(m, n, alpha, x.data(), incx, y.data(), incy, got.data.data(), got.ld);
                check_close(got, want_conj);
            }
        }
    }
}

BLAS_TEST_CASE("gemm multiplies with every pair of transposes", "[blas][gemm]") {
    using T           = TestType;
    int_t const m     = 5;
    int_t const n     = 4;
    int_t const k     = 6;
    T const     alpha = scalar<T>(1.5, -0.5);
    for (char const ta : {'n', 't', 'c'}) {
        for (char const tb : {'n', 't', 'c'}) {
            for (T const beta : {T{0}, scalar<T>(0.5, 0.25)}) {
                CAPTURE(ta, tb, beta);
                auto const a    = ta == 'n' ? Matrix<T>::random(m, k) : Matrix<T>::random(k, m);
                auto const b    = tb == 'n' ? Matrix<T>::random(k, n) : Matrix<T>::random(n, k);
                auto       c    = beta == T{0} ? filled(m, n, nan_value<T>()) : Matrix<T>::random(m, n);
                auto const want = combine(alpha, multiply(op(ta, a), op(tb, b)), beta, c);
                blas::gemm(ta, tb, m, n, k, alpha, a.data.data(), a.ld, b.data.data(), b.ld, beta, c.data.data(), c.ld);
                check_close(c, want, k);
            }
        }
    }
}

// A product over nothing still scales gemm's output.
BLAS_TEST_CASE("gemm and gemv with a zero extent", "[blas][gemm][gemv]") {
    using T         = TestType;
    auto       c    = Matrix<T>::random(3, 4);
    auto const want = combine(scalar<T>(2.0), c, T{0}, c);
    T const    none = T{0};
    blas::gemm('n', 'n', int_t{3}, int_t{4}, int_t{0}, scalar<T>(1.0), &none, 3, &none, 1, scalar<T>(2.0), c.data.data(), c.ld);
    check_close(c, want);

    auto const before = c;
    blas::gemm('n', 'n', int_t{0}, int_t{4}, int_t{2}, scalar<T>(1.0), &none, 1, &none, 2, T{0}, c.data.data(), c.ld);
    blas::gemm('n', 'n', int_t{3}, int_t{0}, int_t{2}, scalar<T>(1.0), &none, 3, &none, 2, T{0}, c.data.data(), c.ld);
    CHECK(c.data == before.data);

    // BLAS defines gemv otherwise: with either extent zero it returns, and y keeps its values. The layers
    // above scale y themselves.
    std::vector<T> y{scalar<T>(1.0), scalar<T>(2.0)};
    blas::gemv('n', int_t{2}, int_t{0}, scalar<T>(1.0), &none, 2, &none, 1, scalar<T>(3.0), y.data(), 1);
    CHECK(y == std::vector<T>{scalar<T>(1.0), scalar<T>(2.0)});
}

BLAS_TEST_CASE("symm and hemm read one triangle", "[blas][symm][hemm]") {
    using T           = TestType;
    int_t const m     = 5;
    int_t const n     = 4;
    T const     alpha = scalar<T>(1.5, -0.5);
    for (char const side : {'l', 'r'}) {
        for (char const uplo : {'u', 'l'}) {
            for (T const beta : {T{0}, scalar<T>(0.5, 0.25)}) {
                CAPTURE(side, uplo, beta);
                auto const b     = Matrix<T>::random(m, n);
                auto const c     = beta == T{0} ? filled(m, n, nan_value<T>()) : Matrix<T>::random(m, n);
                auto const check = [&](bool symmetric, auto const &routine) {
                    auto const a     = Matrix<T>::hermitian(side == 'l' ? m : n, symmetric);
                    auto const input = poison_other_triangle(uplo, a);
                    auto       got   = c;
                    routine(side, uplo, m, n, alpha, input.data.data(), input.ld, b.data.data(), b.ld, beta, got.data.data(), got.ld);
                    check_close(got, combine(alpha, side == 'l' ? multiply(a, b) : multiply(b, a), beta, c), m);
                };
                check(true, [](auto... args) { blas::symm(args...); });
                if constexpr (einsums::IsComplexV<T>) {
                    check(false, [](auto... args) { blas::hemm(args...); });
                }
            }
        }
    }
}

BLAS_TEST_CASE("syrk and syr2k update one triangle", "[blas][syrk][syr2k]") {
    using T           = TestType;
    int_t const n     = 5;
    int_t const k     = 3;
    T const     alpha = scalar<T>(1.5, -0.5);
    for (char const uplo : {'u', 'l'}) {
        for (char const trans : {'n', 't'}) {
            for (T const beta : {T{0}, scalar<T>(0.5, 0.25)}) {
                CAPTURE(uplo, trans, beta);
                auto const a  = trans == 'n' ? Matrix<T>::random(n, k) : Matrix<T>::random(k, n);
                auto const b  = trans == 'n' ? Matrix<T>::random(n, k) : Matrix<T>::random(k, n);
                auto const c  = Matrix<T>::random(n, n);
                auto const oa = op(trans, a), ob = op(trans, b);

                auto got = c;
                blas::syrk(uplo, trans, n, k, alpha, a.data.data(), a.ld, beta, got.data.data(), got.ld);
                check_close(got, only_triangle(uplo, combine(alpha, multiply(oa, op('t', oa)), beta, c), c), k);

                auto const both = combine(scalar<T>(1.0), multiply(oa, op('t', ob)), scalar<T>(1.0), multiply(ob, op('t', oa)));
                got             = c;
                blas::syr2k(uplo, trans, n, k, alpha, a.data.data(), a.ld, b.data.data(), b.ld, beta, got.data.data(), got.ld);
                check_close(got, only_triangle(uplo, combine(alpha, both, beta, c), c), 2 * k);
            }
        }
    }
}

COMPLEX_BLAS_TEST_CASE("herk and her2k update one triangle", "[blas][herk][her2k]") {
    using T              = TestType;
    int_t const   n      = 5;
    int_t const   k      = 3;
    Real<T> const alpha  = Real<T>(1.5);
    T const       calpha = scalar<T>(1.5, -0.5);
    for (char const uplo : {'u', 'l'}) {
        for (char const trans : {'n', 'c'}) {
            for (Real<T> const beta : {Real<T>(0.0), Real<T>(0.5)}) {
                CAPTURE(uplo, trans, beta);
                auto const a  = trans == 'n' ? Matrix<T>::random(n, k) : Matrix<T>::random(k, n);
                auto const b  = trans == 'n' ? Matrix<T>::random(n, k) : Matrix<T>::random(k, n);
                auto const c  = Matrix<T>::hermitian(n); // herk takes the diagonal as real
                auto const oa = op(trans, a), ob = op(trans, b);

                auto got = c;
                blas::herk(uplo, trans, n, k, alpha, a.data.data(), a.ld, beta, got.data.data(), got.ld);
                check_close(got, only_triangle(uplo, combine(T(alpha), multiply(oa, op('c', oa)), T(beta), c), c), k);

                auto const both = combine(calpha, multiply(oa, op('c', ob)), std::conj(calpha), multiply(ob, op('c', oa)));
                got             = c;
                blas::her2k(uplo, trans, n, k, calpha, a.data.data(), a.ld, b.data.data(), b.ld, beta, got.data.data(), got.ld);
                check_close(got, only_triangle(uplo, combine(scalar<T>(1.0), both, T(beta), c), c), 2 * k);
            }
        }
    }
}

// trsm, trtrs and trsv each solve with a triangle; the right side is built by multiplying with it.
BLAS_TEST_CASE("the triangular solves undo a triangular product", "[blas][trsm][trtrs][trsv]") {
    using T       = TestType;
    int_t const m = 5;
    int_t const n = 3;
    for (char const uplo : {'u', 'l'}) {
        for (char const trans : {'n', 't', 'c'}) {
            for (char const diag : {'n', 'u'}) {
                CAPTURE(uplo, trans, diag);
                // A dominant diagonal, or small off-diagonal elements where the diagonal is taken as one.
                auto const system = [&](int_t order) {
                    auto a = Matrix<T>::random(order, order);
                    a.fill([&](int_t i, int_t j) { return i == j ? a(i, j) + scalar<T>(4.0) : a(i, j) * scalar<T>(0.25); });
                    return a;
                };
                auto const left = system(m), right = system(n);
                auto const x = Matrix<T>::random(m, n);

                auto poisoned = [&](Matrix<T> const &a) {
                    auto p = poison_other_triangle(uplo, a);
                    if (diag == 'u') {
                        for (int_t i = 0; i < p.m; i++) {
                            p(i, i) = nan_value<T>(); // a unit diagonal is not read
                        }
                    }
                    return p;
                };
                auto const lp = poisoned(left), rp = poisoned(right);
                auto const lt = op(trans, triangle(uplo, diag, left)), rt = op(trans, triangle(uplo, diag, right));

                auto b = multiply(lt, x);
                blas::trsm('l', uplo, trans, diag, m, n, scalar<T>(2.0), lp.data.data(), lp.ld, b.data.data(), b.ld);
                check_close(b, combine(scalar<T>(2.0), x, T{0}, x), m);

                b = multiply(x, rt);
                blas::trsm('r', uplo, trans, diag, m, n, scalar<T>(2.0), rp.data.data(), rp.ld, b.data.data(), b.ld);
                check_close(b, combine(scalar<T>(2.0), x, T{0}, x), m);

                b = multiply(lt, x);
                CHECK(blas::trtrs(uplo, trans, diag, m, n, lp.data.data(), lp.ld, b.data.data(), b.ld) == 0);
                check_close(b, x, m);

                b = multiply(lt, x);
                for (int_t const inc : {1, 2, -1}) {
                    std::vector<T>       v(2 * m, scalar<T>(5.0));
                    std::vector<Wide<T>> want(2 * m, 5.0);
                    for (int_t i = 0; i < m; i++) {
                        v[at(m, i, inc)]    = b(i, 0);
                        want[at(m, i, inc)] = x(i, 0);
                    }
                    blas::trsv(uplo, trans, diag, m, lp.data.data(), lp.ld, v.data(), inc);
                    check_close(v, want, m);
                }
            }
        }
    }
}
