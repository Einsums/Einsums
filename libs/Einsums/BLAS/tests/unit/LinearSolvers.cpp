//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

// Factorizations and the solves built on them, checked by multiplying the factors back together.

#include "DenseReference.hpp"

using namespace dense_reference;
namespace blas = einsums::blas;

namespace {

/// A general matrix far from singular, but one whose LU still pivots.
template <typename T>
Matrix<T> well_conditioned(int_t n) {
    auto a = Matrix<T>::random(n, n);
    for (int_t i = 0; i < n; i++) {
        a(i, (i + 1) % n) += scalar<T>(4.0);
    }
    return a;
}

/// Rows of @p a swapped as an LU's one-based pivots say.
template <typename T>
Matrix<T> permute_rows(Matrix<T> a, std::vector<int_t> const &pivots) {
    for (std::size_t i = 0; i < pivots.size(); i++) {
        for (int_t j = 0; j < a.n; j++) {
            std::swap(a(static_cast<int_t>(i), j), a(pivots[i] - 1, j));
        }
    }
    return a;
}

template <typename T>
auto generate_q(int_t m, int_t n, int_t k, Matrix<T> &a, std::vector<T> const &tau) {
    if constexpr (einsums::IsComplexV<T>) {
        return blas::ungqr(m, n, k, a.data.data(), a.ld, tau.data());
    } else {
        return blas::orgqr(m, n, k, a.data.data(), a.ld, tau.data());
    }
}

} // namespace

BLAS_TEST_CASE("getrf factors, and getrs, getri and gesv solve with it", "[blas][lu]") {
    using T = TestType;
    for (auto const [m, n] : {std::pair<int_t, int_t>{6, 6}, {7, 4}, {4, 7}}) {
        CAPTURE(m, n);
        int_t const        k  = std::min(m, n);
        auto const         a  = Matrix<T>::random(m, n);
        auto               lu = a;
        std::vector<int_t> pivots(k);
        REQUIRE(blas::getrf(m, n, lu.data.data(), lu.ld, pivots.data()) == 0);
        check_close(multiply(columns(triangle('l', 'u', lu), k), rows(triangle('u', 'n', lu), k)), permute_rows(a, pivots), k);
    }

    int_t const        n = 6;
    auto const         a = well_conditioned<T>(n);
    auto const         x = Matrix<T>::random(n, 3);
    std::vector<int_t> pivots(n);
    auto               lu = a;
    REQUIRE(blas::getrf(n, n, lu.data.data(), lu.ld, pivots.data()) == 0);
    for (char const trans : {'n', 't', 'c'}) {
        CAPTURE(trans);
        auto b = multiply(op(trans, a), x);
        REQUIRE(blas::getrs(trans, n, int_t{3}, lu.data.data(), lu.ld, pivots.data(), b.data.data(), b.ld) == 0);
        check_close(b, x, 10 * n);
    }

    auto inverse = lu;
    REQUIRE(blas::getri(n, inverse.data.data(), inverse.ld, pivots.data()) == 0);
    check_close(multiply(a, inverse), Matrix<T>::identity(n), 10 * n);

    auto factors = a, b = multiply(a, x);
    REQUIRE(blas::gesv(n, int_t{3}, factors.data.data(), factors.ld, pivots.data(), b.data.data(), b.ld) == 0);
    check_close(b, x, 10 * n);
}

BLAS_TEST_CASE("a singular matrix is reported by its pivot", "[blas][lu]") {
    using T = TestType;
    Matrix<T> a(3, 3);
    a(0, 0) = a(1, 1) = scalar<T>(2.0);
    std::vector<int_t> pivots(3);
    auto               lu = a;
    CHECK(blas::getrf(int_t{3}, int_t{3}, lu.data.data(), lu.ld, pivots.data()) == 3);
    auto b = Matrix<T>::random(3, 1);
    lu     = a;
    CHECK(blas::gesv(int_t{3}, int_t{1}, lu.data.data(), lu.ld, pivots.data(), b.data.data(), b.ld) == 3);
}

BLAS_TEST_CASE("potrf factors, and potrs and potri solve with it", "[blas][cholesky]") {
    using T       = TestType;
    int_t const n = 6;
    for (char const uplo : {'u', 'l'}) {
        CAPTURE(uplo);
        auto const a      = Matrix<T>::positive_definite(n);
        auto       factor = poison_other_triangle(uplo, a);
        REQUIRE(blas::potrf(uplo, n, factor.data.data(), factor.ld) == 0);
        auto const r = triangle(uplo, 'n', factor);
        check_close(uplo == 'u' ? multiply(op('c', r), r) : multiply(r, op('c', r)), a, 2 * n);

        auto const x = Matrix<T>::random(n, 2);
        auto       b = multiply(a, x);
        REQUIRE(blas::potrs(uplo, n, int_t{2}, factor.data.data(), factor.ld, b.data.data(), b.ld) == 0);
        check_close(b, x, n);

        REQUIRE(blas::potri(uplo, n, factor.data.data(), factor.ld) == 0);
        auto inverse = triangle(uplo, 'n', factor);
        for (int_t j = 0; j < n; j++) {
            for (int_t i = 0; i < n; i++) {
                if (i != j && (uplo == 'u') != (i < j)) {
                    inverse(i, j) = conj(factor(j, i));
                }
            }
        }
        check_close(multiply(a, inverse), Matrix<T>::identity(n), 2 * n);
    }
    Matrix<T> indefinite = Matrix<T>::identity(3);
    indefinite(1, 1)     = scalar<T>(-1.0);
    CHECK(blas::potrf('u', int_t{3}, indefinite.data.data(), indefinite.ld) == 2);
}

BLAS_TEST_CASE("geqrf factors, and Q is formed or applied", "[blas][qr]") {
    using T = TestType;
    for (auto const [m, n] : {std::pair<int_t, int_t>{7, 4}, {5, 5}, {4, 7}}) {
        CAPTURE(m, n);
        int_t const    k = std::min(m, n);
        auto const     a = Matrix<T>::random(m, n);
        auto           f = a;
        std::vector<T> tau(k);
        REQUIRE(blas::geqrf(m, n, f.data.data(), f.ld, tau.data()) == 0);
        auto const r = rows(triangle('u', 'n', f), k);

        auto q = columns(f, k);
        REQUIRE(generate_q(m, k, k, q, tau) == 0);
        check_orthonormal(q);
        check_close(multiply(q, r), a, k);

        // The full Q, from the same reflectors.
        Matrix<T> full(m, m);
        for (int_t j = 0; j < k; j++) {
            for (int_t i = 0; i < m; i++) {
                full(i, j) = f(i, j);
            }
        }
        REQUIRE(generate_q(m, m, k, full, tau) == 0);
        check_orthonormal(full);

        // Applied without being formed.
        for (char const side : {'l', 'r'}) {
            for (char const trans : {'n', einsums::IsComplexV<T> ? 'c' : 't'}) {
                CAPTURE(side, trans);
                auto const c   = side == 'l' ? Matrix<T>::random(m, 3) : Matrix<T>::random(3, m);
                auto       got = c;
                int_t      info;
                if constexpr (einsums::IsComplexV<T>) {
                    info = blas::unmqr(side, trans, c.m, c.n, k, f.data.data(), f.ld, tau.data(), got.data.data(), got.ld);
                } else {
                    info = blas::ormqr(side, trans, c.m, c.n, k, f.data.data(), f.ld, tau.data(), got.data.data(), got.ld);
                }
                REQUIRE(info == 0);
                check_close(got, side == 'l' ? multiply(op(trans, full), c) : multiply(c, op(trans, full)), m);
            }
        }
    }
}

BLAS_TEST_CASE("gelqf factors, and Q has orthonormal rows", "[blas][lq]") {
    using T = TestType;
    for (auto const [m, n] : {std::pair<int_t, int_t>{4, 7}, {5, 5}, {7, 4}}) {
        CAPTURE(m, n);
        int_t const    k = std::min(m, n);
        auto const     a = Matrix<T>::random(m, n);
        auto           f = a;
        std::vector<T> tau(k);
        REQUIRE(blas::gelqf(m, n, f.data.data(), f.ld, tau.data()) == 0);
        auto  q = rows(f, k);
        int_t info;
        if constexpr (einsums::IsComplexV<T>) {
            info = blas::unglq(k, n, k, q.data.data(), q.ld, tau.data());
        } else {
            info = blas::orglq(k, n, k, q.data.data(), q.ld, tau.data());
        }
        REQUIRE(info == 0);
        check_orthonormal(op('c', q));
        check_close(multiply(columns(triangle('l', 'n', f), k), q), a, k);
    }
}

// Four systems: overdetermined and underdetermined, with the matrix and with its adjoint.
BLAS_TEST_CASE("gels solves in the least-squares and minimum-norm senses", "[blas][gels]") {
    using T            = TestType;
    char const adjoint = einsums::IsComplexV<T> ? 'c' : 't';
    for (auto const [m, n] : {std::pair<int_t, int_t>{7, 4}, {4, 7}}) {
        for (char const trans : {'n', adjoint}) {
            CAPTURE(m, n, trans);
            auto const a    = Matrix<T>::random(m, n);
            auto const oa   = op(trans, a); // the system solved is oa x = b
            auto const b    = Matrix<T>::random(oa.m, 2);
            Matrix<T>  work = Matrix<T>(std::max(m, n), 2);
            work.fill([&](int_t i, int_t j) { return i < b.m ? b(i, j) : T{0}; });
            auto f = a;
            REQUIRE(blas::gels(trans, m, n, int_t{2}, f.data.data(), f.ld, work.data.data(), work.ld) == 0);
            CHECK(work.padding_intact());
            auto const x        = rows(work, oa.n);
            auto const residual = combine(scalar<T>(1.0), multiply(oa, x), scalar<T>(-1.0), b);
            if (oa.m > oa.n) {
                // Least squares: the residual is orthogonal to the range.
                check_close(multiply(op('c', oa), residual), Matrix<T>(oa.n, 2), 20 * m);
            } else {
                // Minimum norm: the equations hold, and x lies in the range of the adjoint.
                check_close(residual, Matrix<T>(oa.m, 2), 20 * n);
                auto           basis = op('c', oa);
                std::vector<T> tau(basis.n);
                REQUIRE(blas::geqrf(basis.m, basis.n, basis.data.data(), basis.ld, tau.data()) == 0);
                REQUIRE(generate_q(basis.m, basis.n, basis.n, basis, tau) == 0);
                check_close(multiply(basis, multiply(op('c', basis), x)), x, 20 * n);
            }
        }
    }
}

BLAS_TEST_CASE("trtri inverts a triangle", "[blas][trtri]") {
    using T       = TestType;
    int_t const n = 5;
    for (char const uplo : {'u', 'l'}) {
        for (char const diag : {'n', 'u'}) {
            CAPTURE(uplo, diag);
            auto a = Matrix<T>::random(n, n);
            for (int_t i = 0; i < n; i++) {
                a(i, i) += scalar<T>(3.0);
            }
            auto inverse = poison_other_triangle(uplo, a);
            REQUIRE(blas::trtri(uplo, diag, n, inverse.data.data(), inverse.ld) == 0);
            check_close(multiply(triangle(uplo, diag, a), triangle(uplo, diag, inverse)), Matrix<T>::identity(n), 10 * n);
        }
    }
    Matrix<T> singular = Matrix<T>::identity(3);
    singular(1, 1)     = T{0};
    CHECK(blas::trtri('u', 'n', int_t{3}, singular.data.data(), singular.ld) == 2);
    auto b = Matrix<T>::random(3, 1);
    CHECK(blas::trtrs('u', 'n', 'n', int_t{3}, int_t{1}, singular.data.data(), singular.ld, b.data.data(), b.ld) == 2);
}

BLAS_TEST_CASE("lange computes each norm", "[blas][lange]") {
    using T             = TestType;
    int_t const m       = 5;
    int_t const n       = 4;
    auto const  a       = Matrix<T>::random(m, n);
    double      largest = 0.0, squares = 0.0, column = 0.0, row = 0.0;
    for (int_t j = 0; j < n; j++) {
        double sum = 0.0;
        for (int_t i = 0; i < m; i++) {
            sum += std::abs(a(i, j));
            squares += std::norm(a(i, j));
            largest = std::max<double>(largest, std::abs(a(i, j)));
        }
        column = std::max(column, sum);
    }
    for (int_t i = 0; i < m; i++) {
        double sum = 0.0;
        for (int_t j = 0; j < n; j++) {
            sum += std::abs(a(i, j));
        }
        row = std::max(row, sum);
    }
    std::vector<Real<T>> work(m);
    auto const           norm = [&](char type) { return static_cast<double>(blas::lange(type, m, n, a.data.data(), a.ld, work.data())); };
    CHECK(std::abs(norm('m') - largest) <= tolerance<T>(1.0));
    CHECK(std::abs(norm('1') - column) <= tolerance<T>(m));
    CHECK(std::abs(norm('i') - row) <= tolerance<T>(n));
    CHECK(std::abs(norm('f') - std::sqrt(squares)) <= tolerance<T>(m));
    CHECK(std::abs(norm('e') - std::sqrt(squares)) <= tolerance<T>(m));
    // Some of the rows of a longer matrix.
    double part = 0.0;
    for (int_t j = 0; j < n; j++) {
        part += std::norm(a(1, j)) + std::norm(a(2, j));
    }
    CHECK(std::abs(static_cast<double>(blas::lange('f', int_t{2}, n, a.data.data() + 1, a.ld, work.data())) - std::sqrt(part)) <=
          tolerance<T>(m));
}

REAL_BLAS_TEST_CASE("lascl scales a matrix by a ratio", "[blas][lascl]") {
    using T      = TestType;
    auto const a = Matrix<T>::random(5, 4);
    for (char const type : {'g', 'u', 'l'}) {
        CAPTURE(type);
        auto got = a;
        REQUIRE(blas::lascl(type, int_t{0}, int_t{0}, T(4.0), T(3.0), int_t{5}, int_t{4}, got.data.data(), got.ld) == 0);
        auto want = a;
        want.fill([&](int_t i, int_t j) { return type == 'g' || (type == 'u' ? i <= j : i >= j) ? a(i, j) * T(0.75) : a(i, j); });
        check_close(got, want);
    }
    // The ratio is representable where neither the product nor the quotient taken first would be.
    T const        huge = std::numeric_limits<T>::max() / T(2);
    std::vector<T> x{huge};
    REQUIRE(blas::lascl('g', int_t{0}, int_t{0}, huge, T(1.0), int_t{1}, int_t{1}, x.data(), int_t{1}) == 0);
    CHECK(std::abs(x[0] - T(1.0)) <= tolerance<T>(1.0));
}

// An empty problem is a success that touches nothing.
BLAS_TEST_CASE("factorizations of an empty matrix succeed", "[blas][empty]") {
    using T = TestType;
    std::vector<T>     a(4, scalar<T>(7.0)), tau(4);
    std::vector<int_t> pivots(4);
    auto const         before = a;
    CHECK(blas::getrf(int_t{0}, int_t{0}, a.data(), int_t{1}, pivots.data()) == 0);
    CHECK(blas::getri(int_t{0}, a.data(), int_t{1}, pivots.data()) == 0);
    CHECK(blas::gesv(int_t{0}, int_t{1}, a.data(), int_t{1}, pivots.data(), a.data(), int_t{1}) == 0);
    CHECK(blas::potrf('u', int_t{0}, a.data(), int_t{1}) == 0);
    CHECK(blas::potri('u', int_t{0}, a.data(), int_t{1}) == 0);
    CHECK(blas::geqrf(int_t{3}, int_t{0}, a.data(), int_t{3}, tau.data()) == 0);
    CHECK(blas::geqrf(int_t{0}, int_t{3}, a.data(), int_t{1}, tau.data()) == 0);
    // The workspace query of some LAPACKs answers 0 here, which was then passed on as the length of the work array.
    CHECK(blas::gelqf(int_t{0}, int_t{3}, a.data(), int_t{1}, tau.data()) == 0);
    CHECK(blas::gelqf(int_t{3}, int_t{0}, a.data(), int_t{3}, tau.data()) == 0);
    if constexpr (std::is_floating_point_v<T>) {
        CHECK(blas::orgqr(int_t{3}, int_t{0}, int_t{0}, a.data(), int_t{3}, tau.data()) == 0);
        CHECK(blas::orglq(int_t{0}, int_t{3}, int_t{0}, a.data(), int_t{1}, tau.data()) == 0);
        CHECK(blas::ormqr('l', 'n', int_t{0}, int_t{3}, int_t{0}, a.data(), int_t{1}, tau.data(), a.data(), int_t{1}) == 0);
    } else {
        CHECK(blas::ungqr(int_t{3}, int_t{0}, int_t{0}, a.data(), int_t{3}, tau.data()) == 0);
        CHECK(blas::unglq(int_t{0}, int_t{3}, int_t{0}, a.data(), int_t{1}, tau.data()) == 0);
        CHECK(blas::unmqr('l', 'n', int_t{0}, int_t{3}, int_t{0}, a.data(), int_t{1}, tau.data(), a.data(), int_t{1}) == 0);
    }
    CHECK(blas::trtri('u', 'n', int_t{0}, a.data(), int_t{1}) == 0);
    CHECK(blas::trtrs('u', 'n', 'n', int_t{0}, int_t{1}, a.data(), int_t{1}, a.data(), int_t{1}) == 0);
    CHECK(blas::gels('n', int_t{0}, int_t{0}, int_t{1}, a.data(), int_t{1}, a.data(), int_t{1}) == 0);
    CHECK(a == before);
}
