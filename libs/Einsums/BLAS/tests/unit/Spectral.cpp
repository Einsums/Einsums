//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

// Eigenvalue, Schur and singular value decompositions, checked against what defines them.

#include "DenseReference.hpp"

using namespace dense_reference;
namespace blas = einsums::blas;

namespace {

/// A diagonal matrix of @p values, @p rows by @p cols.
template <typename T, typename Value>
Matrix<T> diagonal(int_t rows, int_t cols, std::vector<Value> const &values) {
    Matrix<T> d(rows, cols);
    for (std::size_t i = 0; i < values.size(); i++) {
        d(static_cast<int_t>(i), static_cast<int_t>(i)) = T(values[i]);
    }
    return d;
}

template <typename T>
int_t diagonalize(char job, char uplo, Matrix<T> &a, std::vector<Real<T>> &w) {
    int_t const n = a.n;
    T           query{0};
    if constexpr (einsums::IsComplexV<T>) {
        std::vector<Real<T>> rwork(std::max<int_t>(1, 3 * n));
        blas::heev(job, uplo, n, a.data.data(), a.ld, w.data(), &query, int_t{-1}, rwork.data());
        std::vector<T> work(static_cast<std::size_t>(std::real(query)));
        return blas::heev(job, uplo, n, a.data.data(), a.ld, w.data(), work.data(), static_cast<int_t>(work.size()), rwork.data());
    } else {
        blas::syev(job, uplo, n, a.data.data(), a.ld, w.data(), &query, int_t{-1});
        std::vector<T> work(static_cast<std::size_t>(query));
        return blas::syev(job, uplo, n, a.data.data(), a.ld, w.data(), work.data(), static_cast<int_t>(work.size()));
    }
}

template <typename T>
int_t divide_and_conquer(char job, char uplo, Matrix<T> &a, std::vector<Real<T>> &w) {
    if constexpr (einsums::IsComplexV<T>) {
        return blas::heevd(job, uplo, a.n, a.data.data(), a.ld, w.data());
    } else {
        return blas::syevd(job, uplo, a.n, a.data.data(), a.ld, w.data());
    }
}

} // namespace

BLAS_TEST_CASE("the Hermitian eigensolvers diagonalize from either triangle", "[blas][syev][heev]") {
    using T       = TestType;
    int_t const n = 9;
    for (char const uplo : {'u', 'l'}) {
        CAPTURE(uplo);
        auto const           a = Matrix<T>::hermitian(n);
        std::vector<Real<T>> reference;
        for (auto const solve : {diagonalize<T>, divide_and_conquer<T>}) {
            auto                 v = poison_other_triangle(uplo, a);
            std::vector<Real<T>> w(n);
            REQUIRE(solve('v', uplo, v, w) == 0);
            check_orthonormal(v);
            check_close(multiply(a, v), multiply(v, diagonal<T>(n, n, w)), n);
            CHECK(std::ranges::is_sorted(w));

            // The values alone, which take another path.
            auto                 b = poison_other_triangle(uplo, a);
            std::vector<Real<T>> only(n);
            REQUIRE(solve('n', uplo, b, only) == 0);
            check_close(only, std::vector<double>(w.begin(), w.end()), n);
        }
    }
}

REAL_BLAS_TEST_CASE("sterf finds a tridiagonal matrix's eigenvalues", "[blas][sterf]") {
    using T       = TestType;
    int_t const n = 8;
    // The second-difference matrix, whose eigenvalues are known.
    std::vector<T>      d(n, T(2.0)), e(n - 1, T(-1.0));
    std::vector<double> want(n);
    for (int_t i = 0; i < n; i++) {
        want[i] = 2.0 - 2.0 * std::cos(std::acos(-1.0) * static_cast<double>(i + 1) / static_cast<double>(n + 1));
    }
    REQUIRE(blas::sterf(n, d.data(), e.data()) == 0);
    check_close(d, want, 4.0);
}

BLAS_TEST_CASE("the generalized eigensolvers handle all three problems", "[blas][sygv][hegv]") {
    using T       = TestType;
    int_t const n = 6;
    for (int_t const itype : {1, 2, 3}) {
        for (char const uplo : {'u', 'l'}) {
            CAPTURE(itype, uplo);
            auto const           a = Matrix<T>::hermitian(n), b = Matrix<T>::positive_definite(n);
            auto                 v = poison_other_triangle(uplo, a), factor = poison_other_triangle(uplo, b);
            std::vector<Real<T>> w(n);
            int_t                info;
            if constexpr (einsums::IsComplexV<T>) {
                info = blas::hegv(itype, 'v', uplo, n, v.data.data(), v.ld, factor.data.data(), factor.ld, w.data());
            } else {
                info = blas::sygv(itype, 'v', uplo, n, v.data.data(), v.ld, factor.data.data(), factor.ld, w.data());
            }
            REQUIRE(info == 0);
            CHECK(std::ranges::is_sorted(w));
            auto const vw = multiply(v, diagonal<T>(n, n, w));
            if (itype == 1) { // A v = w B v
                check_close(multiply(a, v), multiply(b, vw), 10 * n);
            } else if (itype == 2) { // A B v = w v
                check_close(multiply(a, multiply(b, v)), vw, 100 * n);
            } else { // B A v = w v
                check_close(multiply(b, multiply(a, v)), vw, 100 * n);
            }
        }
    }
}

// geev packs a real matrix's complex eigenvectors as pairs of real columns.
BLAS_TEST_CASE("geev finds right and left eigenvectors", "[blas][geev]") {
    using T       = TestType;
    using C       = einsums::AddComplexT<T>;
    int_t const n = 7;

    auto const     a = Matrix<T>::random(n, n);
    auto           f = a;
    Matrix<T>      left(n, n), right(n, n);
    std::vector<C> w(n);
    REQUIRE(blas::geev('v', 'v', n, f.data.data(), f.ld, w.data(), left.data.data(), left.ld, right.data.data(), right.ld) == 0);

    auto const unpack = [&](Matrix<T> const &v) {
        Matrix<C> out(n, n);
        for (int_t j = 0; j < n; j++) {
            for (int_t i = 0; i < n; i++) {
                if constexpr (einsums::IsComplexV<T>) {
                    out(i, j) = v(i, j);
                } else if (w[j].imag() == T{0}) {
                    out(i, j) = C(v(i, j), T{0});
                } else if (w[j].imag() > T{0}) {
                    out(i, j) = C(v(i, j), v(i, j + 1));
                } else {
                    out(i, j) = C(v(i, j - 1), -v(i, j));
                }
            }
        }
        return out;
    };
    Matrix<C> wide(n, n);
    wide.fill([&](int_t i, int_t j) { return C(a(i, j)); });
    auto const r = unpack(right), l = unpack(left), d = diagonal<C>(n, n, w);
    check_close(multiply(wide, r), multiply(r, d), n);
    check_close(multiply(op('c', l), wide), multiply(d, op('c', l)), n);

    // The values alone, with no storage for vectors.
    f = a;
    std::vector<C> only(n);
    REQUIRE(blas::geev('n', 'n', n, f.data.data(), f.ld, only.data(), static_cast<T *>(nullptr), int_t{1}, static_cast<T *>(nullptr),
                       int_t{1}) == 0);
    auto const order = [](C const &x, C const &y) {
        return std::abs(x.real() - y.real()) > 1e-3 ? x.real() < y.real() : x.imag() < y.imag();
    };
    std::ranges::sort(w, order);
    std::ranges::sort(only, order);
    check_close(only, widen(w), 10 * n);
}

BLAS_TEST_CASE("gees reduces to a Schur form", "[blas][gees]") {
    using T       = TestType;
    int_t const n = 7;
    auto const  a = Matrix<T>::random(n, n);
    auto        t = a;
    Matrix<T>   z(n, n);
    int_t       sdim = 0;
    if constexpr (einsums::IsComplexV<T>) {
        std::vector<T> w(n);
        REQUIRE(blas::gees('v', n, t.data.data(), t.ld, &sdim, w.data(), z.data.data(), z.ld) == 0);
        for (int_t i = 0; i < n; i++) {
            CHECK(t(i, i) == w[i]);
        }
    } else {
        std::vector<T> re(n), im(n);
        REQUIRE(blas::gees('v', n, t.data.data(), t.ld, &sdim, re.data(), im.data(), z.data.data(), z.ld) == 0);
        for (int_t i = 0; i + 1 < n; i++) {
            // A subdiagonal element belongs to a pair of complex eigenvalues.
            CHECK((t(i + 1, i) != T{0}) == (im[i] > T{0}));
        }
    }
    for (int_t j = 0; j < n; j++) {
        for (int_t i = j + 2; i < n; i++) {
            CHECK(t(i, j) == T{0});
        }
    }
    check_orthonormal(z);
    check_close(multiply(multiply(z, t), op('c', z)), a, n);
}

BLAS_TEST_CASE("gesvd and gesdd decompose thin, full and values only", "[blas][svd]") {
    using T = TestType;
    for (auto const [m, n] : {std::pair<int_t, int_t>{7, 4}, {5, 5}, {4, 7}}) {
        for (bool const divide : {false, true}) {
            int_t const          k = std::min(m, n);
            auto const           a = Matrix<T>::random(m, n);
            std::vector<Real<T>> values;
            for (char const job : {'a', 's', 'n'}) {
                CAPTURE(m, n, divide, job);
                auto                 f = a;
                Matrix<T>            u(m, job == 'a' ? m : k), vt(job == 'a' ? n : k, n);
                std::vector<Real<T>> s(k);
                std::vector<T>       superb(k);
                int_t                info;
                if (divide) {
                    info = blas::gesdd(job, m, n, f.data.data(), f.ld, s.data(), u.data.data(), u.ld, vt.data.data(), vt.ld);
                } else {
                    info = blas::gesvd(job, job, m, n, f.data.data(), f.ld, s.data(), u.data.data(), u.ld, vt.data.data(), vt.ld,
                                       superb.data());
                }
                REQUIRE(info == 0);
                CHECK(std::ranges::is_sorted(s, std::greater{}));
                CHECK(s.back() >= Real<T>{0});
                if (job == 'n') {
                    check_close(s, std::vector<double>(values.begin(), values.end()), k);
                    continue;
                }
                values = s;
                check_orthonormal(u);
                check_orthonormal(op('c', vt));
                check_close(multiply(multiply(u, diagonal<T>(u.n, vt.m, s)), vt), a, m + n);
            }
        }
    }
}

BLAS_TEST_CASE("decompositions of an empty matrix succeed", "[blas][empty]") {
    using T = TestType;
    std::vector<T>                       a(4, scalar<T>(7.0));
    std::vector<Real<T>>                 w(4, Real<T>(7.0));
    std::vector<einsums::AddComplexT<T>> ew(4);
    auto const                           before = a;
    auto                                 empty  = Matrix<T>(0, 0);
    std::vector<Real<T>>                 none(1);
    CHECK(diagonalize('v', 'u', empty, none) == 0);
    CHECK(divide_and_conquer('v', 'u', empty, none) == 0);
    CHECK(blas::geev('n', 'n', int_t{0}, a.data(), int_t{1}, ew.data(), a.data(), int_t{1}, a.data(), int_t{1}) == 0);
    CHECK(blas::gesdd('n', int_t{0}, int_t{3}, a.data(), int_t{1}, w.data(), a.data(), int_t{1}, a.data(), int_t{1}) == 0);
    CHECK(blas::gesvd('n', 'n', int_t{0}, int_t{3}, a.data(), int_t{1}, w.data(), a.data(), int_t{1}, a.data(), int_t{1}, a.data()) == 0);
    CHECK(a == before);
}
