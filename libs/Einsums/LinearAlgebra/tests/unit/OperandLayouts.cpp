//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

// Each matrix routine against what defines its result, with the operands laid out every way a view can be:
// column-major, row-major, a block of a larger matrix, and a slice whose smallest stride is not one. LAPACK takes
// only some of these, so each layout is a different path through the library.

#include <Einsums/LinearAlgebra.hpp>
#include <Einsums/Tensor.hpp>
#include <Einsums/TensorUtilities/CreateRandomTensor.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <limits>
#include <type_traits>
#include <vector>

#include <Einsums/Testing.hpp>

using namespace einsums;
namespace la = einsums::linear_algebra;

namespace {

enum class Layout { ColumnMajor, RowMajor, Block, Strided };
constexpr std::array layouts{Layout::ColumnMajor, Layout::RowMajor, Layout::Block, Layout::Strided};

template <typename T>
T conjugate(T value) {
    if constexpr (IsComplexV<T>) {
        return std::conj(value);
    } else {
        return value;
    }
}

/// A matrix and the storage it is laid out in. Its elements around the matrix hold a marker.
template <typename T>
struct Laid {
    Laid(Layout layout, Tensor<T, 2> const &a)
        : parent(layout == Layout::RowMajor, "parent", layout == Layout::Strided ? 2 : 1, a.dim(0) + pad(layout), a.dim(1) + pad(layout)),
          view(parent(layout == Layout::Strided ? 1 : 0, Range{0, a.dim(0)}, Range{0, a.dim(1)})) {
        parent.set_all(T{99});
        view = a;
    }

    static size_t pad(Layout layout) { return layout == Layout::Block || layout == Layout::Strided ? 2 : 0; }

    /// Whether nothing outside the matrix was written.
    bool intact() {
        size_t markers = 0;
        for (auto const &value : parent.vector_data()) {
            markers += value == T{99} ? 1 : 0;
        }
        return markers == parent.size() - view.size();
    }

    Tensor<T, 3>     parent;
    TensorView<T, 2> view;
};

template <typename T>
struct LaidVector {
    LaidVector(Layout layout, size_t n)
        : parent("parent", layout == Layout::Strided ? 2 : 1, n), view(parent(layout == Layout::Strided ? 1 : 0, Range{0, n})) {
        parent.set_all(T{99});
    }
    Tensor<T, 2>     parent;
    TensorView<T, 1> view;
};

template <typename T>
Tensor<T, 2> random_matrix(size_t m, size_t n) {
    return create_random_tensor<T>("a", m, n);
}

template <typename T>
Tensor<T, 2> hermitian_matrix(size_t n) {
    auto a = random_matrix<T>(n, n);
    for (size_t j = 0; j < n; j++) {
        for (size_t i = 0; i < j; i++) {
            a(j, i) = conjugate(a(i, j));
        }
        a(j, j) = std::real(a(j, j));
    }
    return a;
}

template <typename A, typename B>
auto product(A const &a, B const &b) {
    using T = std::conditional_t<IsComplexV<typename A::ValueType>, typename A::ValueType, typename B::ValueType>;
    Tensor<T, 2> c("c", a.dim(0), b.dim(1));
    for (size_t j = 0; j < c.dim(1); j++) {
        for (size_t i = 0; i < c.dim(0); i++) {
            T sum{0};
            for (size_t k = 0; k < a.dim(1); k++) {
                sum += T(a(i, k)) * T(b(k, j));
            }
            c(i, j) = sum;
        }
    }
    return c;
}

template <typename A>
auto adjoint(A const &a) {
    Tensor<typename A::ValueType, 2> b("b", a.dim(1), a.dim(0));
    for (size_t j = 0; j < b.dim(1); j++) {
        for (size_t i = 0; i < b.dim(0); i++) {
            b(i, j) = conjugate(a(j, i));
        }
    }
    return b;
}

template <typename T>
Tensor<T, 2> identity(size_t n) {
    Tensor<T, 2> a("i", n, n);
    a.zero();
    for (size_t i = 0; i < n; i++) {
        a(i, i) = T{1};
    }
    return a;
}

/// @p a with column j scaled by @p d(j).
template <typename A, typename D>
auto scale_columns(A const &a, D const &d) {
    using T = typename A::ValueType;
    Tensor<T, 2> b("b", a.dim(0), a.dim(1));
    for (size_t j = 0; j < b.dim(1); j++) {
        for (size_t i = 0; i < b.dim(0); i++) {
            b(i, j) = a(i, j) * T(d(j));
        }
    }
    return b;
}

template <typename A, typename B>
void check_close(A const &got, B const &want, double scale = 1.0) {
    using Real = RemoveComplexT<typename A::ValueType>;
    REQUIRE(got.dim(0) == want.dim(0));
    REQUIRE(got.dim(1) == want.dim(1));
    double worst = 0.0;
    for (size_t j = 0; j < got.dim(1); j++) {
        for (size_t i = 0; i < got.dim(0); i++) {
            double const error = std::abs(got(i, j) - want(i, j));
            worst              = error <= worst ? worst : error; // not std::max, which drops a NaN
        }
    }
    CHECK(worst <= 500.0 * scale * std::numeric_limits<Real>::epsilon());
}

} // namespace

#define EVERY_TYPE float, double, std::complex<float>, std::complex<double>

TEMPLATE_TEST_CASE("norms of every layout", "[linear-algebra][layout]", EVERY_TYPE) {
    using Real         = RemoveComplexT<TestType>;
    auto const a       = random_matrix<TestType>(5, 4);
    double     largest = 0.0, squares = 0.0, column = 0.0, row = 0.0;
    for (size_t j = 0; j < 4; j++) {
        double sum = 0.0;
        for (size_t i = 0; i < 5; i++) {
            largest = std::max<double>(largest, std::abs(a(i, j)));
            squares += std::norm(a(i, j));
            sum += std::abs(a(i, j));
        }
        column = std::max(column, sum);
    }
    for (size_t i = 0; i < 5; i++) {
        double sum = 0.0;
        for (size_t j = 0; j < 4; j++) {
            sum += std::abs(a(i, j));
        }
        row = std::max(row, sum);
    }
    double const tolerance = 100.0 * std::numeric_limits<Real>::epsilon();
    for (auto const layout : layouts) {
        CAPTURE(static_cast<int>(layout));
        Laid<TestType> const laid(layout, a);
        CHECK(std::abs(la::norm(la::Norm::MAXABS, laid.view) - largest) <= tolerance);
        CHECK(std::abs(la::norm(la::Norm::ONE, laid.view) - column) <= tolerance);
        CHECK(std::abs(la::norm(la::Norm::INFTY, laid.view) - row) <= tolerance);
        CHECK(std::abs(la::norm(la::Norm::FROBENIUS, laid.view) - std::sqrt(squares)) <= tolerance);
        // The two-norm is the largest singular value.
        auto const s = std::get<1>(la::svd_dd(a));
        CHECK(std::abs(la::norm(la::Norm::TWO, laid.view) - s(0)) <= 5.0 * tolerance);
    }
    for (auto const layout : {Layout::ColumnMajor, Layout::Strided}) {
        CAPTURE(static_cast<int>(layout));
        LaidVector<TestType> x(layout, 5);
        double               sum = 0.0, square = 0.0, most = 0.0;
        for (size_t i = 0; i < 5; i++) {
            x.view(i) = a(i, 0);
            sum += std::abs(a(i, 0));
            square += std::norm(a(i, 0));
            most = std::max<double>(most, std::abs(a(i, 0)));
        }
        CHECK(std::abs(la::norm(la::Norm::MAXABS, RuntimeTensorView<TestType>(x.view)) - most) <= tolerance);
        CHECK(std::abs(la::norm(la::Norm::ONE, RuntimeTensorView<TestType>(x.view)) - sum) <= tolerance);
        CHECK(std::abs(la::norm(la::Norm::FROBENIUS, RuntimeTensorView<TestType>(x.view)) - std::sqrt(square)) <= tolerance);
        CHECK(std::abs(la::vec_norm(x.view) - std::sqrt(square)) <= tolerance);
    }
}

TEMPLATE_TEST_CASE("gemm and gemv of every layout", "[linear-algebra][layout]", EVERY_TYPE) {
    auto const a = random_matrix<TestType>(4, 3), b = random_matrix<TestType>(3, 5), c0 = random_matrix<TestType>(4, 5);
    auto       want = product(a, b);
    for (size_t j = 0; j < 5; j++) {
        for (size_t i = 0; i < 4; i++) {
            want(i, j) = TestType{2} * want(i, j) + TestType{0.5} * c0(i, j);
        }
    }
    for (auto const la_a : layouts) {
        for (auto const la_b : layouts) {
            for (auto const la_c : layouts) {
                CAPTURE(static_cast<int>(la_a), static_cast<int>(la_b), static_cast<int>(la_c));
                Laid<TestType> const x(la_a, a), y(la_b, b);
                Laid<TestType>       z(la_c, c0);
                la::gemm<false, false>(TestType{2}, x.view, y.view, TestType{0.5}, &z.view);
                check_close(z.view, want, 10);
                CHECK(z.intact());

                Laid<TestType>       t(la_c, c0);
                Laid<TestType> const xt(la_a, adjoint(a)), yt(la_b, adjoint(b));
                la::gemm(IsComplexV<TestType> ? 'c' : 't', IsComplexV<TestType> ? 'c' : 't', TestType{2}, xt.view, yt.view, TestType{0.5},
                         &t.view);
                check_close(t.view, want, 10);
            }
        }
        for (auto const la_x : {Layout::ColumnMajor, Layout::Strided}) {
            CAPTURE(static_cast<int>(la_a), static_cast<int>(la_x));
            Laid<TestType> const m(la_a, a);
            LaidVector<TestType> x(la_x, 3), y(la_x, 4);
            for (size_t i = 0; i < 3; i++) {
                x.view(i) = b(i, 0);
            }
            for (size_t i = 0; i < 4; i++) {
                y.view(i) = c0(i, 0);
            }
            la::gemv<false>(TestType{2}, m.view, x.view, TestType{0.5}, &y.view);
            for (size_t i = 0; i < 4; i++) {
                CHECK(std::abs(y.view(i) - want(i, 0)) <= 5000.0 * std::numeric_limits<RemoveComplexT<TestType>>::epsilon());
            }
        }
    }
}

// beta was converted through alpha's type, so an integer alpha made a fractional beta zero.
TEST_CASE("gemm and gemv convert alpha and beta separately", "[linear-algebra]") {
    Tensor<double, 2> a("a", 2, 2), c("c", 2, 2);
    Tensor<double, 1> x("x", 2), y("y", 2);
    a.set_all(1.0);
    x.set_all(1.0);
    c.set_all(4.0);
    y.set_all(4.0);
    la::detail::gemm('n', 'n', 1, a.impl(), a.impl(), 0.5, &c.impl());
    la::detail::gemv('n', 1, a.impl(), x.impl(), 0.5, &y.impl());
    CHECK(c(0, 0) == 4.0);
    CHECK(y(0) == 4.0);
}

// A strided matrix went to a separate solver, which gave wrong vectors, and for a complex 2x2 a wrong value.
TEMPLATE_TEST_CASE("the Hermitian eigensolver on every layout", "[linear-algebra][layout]", EVERY_TYPE) {
    using Real = RemoveComplexT<TestType>;
    for (size_t const n : {1, 2, 3, 8}) {
        auto const a = hermitian_matrix<TestType>(n);
        for (auto const layout : layouts) {
            for (auto const values : {Layout::ColumnMajor, Layout::Strided}) {
                CAPTURE(n, static_cast<int>(layout), static_cast<int>(values));
                Laid<TestType>   v(layout, a), only(layout, a);
                LaidVector<Real> w(values, n), w_only(values, n);
                if constexpr (IsComplexV<TestType>) {
                    la::heev<true>(&v.view, &w.view);
                    la::heev<false>(&only.view, &w_only.view);
                } else {
                    la::syev<true>(&v.view, &w.view);
                    la::syev<false>(&only.view, &w_only.view);
                }
                check_close(product(adjoint(v.view), v.view), identity<TestType>(n));
                check_close(product(a, v.view), scale_columns(v.view, w.view), 5);
                for (size_t i = 0; i < n; i++) {
                    CHECK(std::abs(w.view(i) - w_only.view(i)) <= 2500.0 * std::numeric_limits<Real>::epsilon());
                    CHECK((i == 0 || w.view(i - 1) <= w.view(i)));
                }
                CHECK(v.intact());
            }
        }
    }
}

// The eigenvalues were written next to each other whatever the stride of their vector.
TEMPLATE_TEST_CASE("the general eigensolver on every layout", "[linear-algebra][layout]", EVERY_TYPE) {
    using C        = AddComplexT<TestType>;
    size_t const n = 6;
    auto const   a = random_matrix<TestType>(n, n);
    for (auto const layout : layouts) {
        for (auto const values : {Layout::ColumnMajor, Layout::Strided}) {
            CAPTURE(static_cast<int>(layout), static_cast<int>(values));
            Laid<TestType>     m(layout, a);
            Tensor<C, 2> const blank = identity<C>(n);
            Laid<C>            left(layout, blank), right(layout, blank);
            LaidVector<C>      w(values, n);
            la::geev(&m.view, &w.view, &left.view, &right.view);
            check_close(product(a, right.view), scale_columns(right.view, w.view), 20);
            // The left vectors are the right ones of the adjoint, with conjugate values.
            LaidVector<C> conj_w(values, n);
            for (size_t i = 0; i < n; i++) {
                conj_w.view(i) = std::conj(w.view(i));
            }
            check_close(product(adjoint(a), left.view), scale_columns(left.view, conj_w.view), 20);
            CHECK(left.intact());
            CHECK(right.intact());
            for (size_t i = 0; i < n; i++) {
                CHECK((values == Layout::ColumnMajor || w.parent(0, i) == C{99}));
            }
        }
    }
}

TEMPLATE_TEST_CASE("the LU routines on every layout", "[linear-algebra][layout]", EVERY_TYPE) {
    size_t const n = 5;
    auto         a = random_matrix<TestType>(n, n);
    for (size_t i = 0; i < n; i++) {
        a(i, (i + 1) % n) += TestType{4}; // well conditioned, and needing pivots
    }
    auto const x = random_matrix<TestType>(n, 3), b = product(a, x);
    for (auto const layout : layouts) {
        Laid<TestType> inverse(layout, a);
        la::invert(&inverse.view);
        check_close(product(a, inverse.view), identity<TestType>(n), 10);
        CHECK(inverse.intact());

        Laid<TestType>            lu(layout, a);
        BufferVector<blas::int_t> pivots(n);
        REQUIRE(la::getrf(&lu.view, &pivots) == 0);
        for (auto const layout_b : layouts) {
            CAPTURE(static_cast<int>(layout), static_cast<int>(layout_b));
            Laid<TestType> solution(layout_b, b);
            REQUIRE(la::getrs(lu.view, pivots, &solution.view) == 0);
            check_close(solution.view, x, 10);
            CHECK(solution.intact());

            Laid<TestType> matrix(layout, a), rhs(layout_b, b);
            REQUIRE(la::gesv(&matrix.view, &rhs.view) == 0);
            check_close(rhs.view, x, 10);
            CHECK(rhs.intact());
        }
        la::getri(&lu.view, pivots);
        check_close(product(a, lu.view), identity<TestType>(n), 10);
    }
}

TEMPLATE_TEST_CASE("qr and svd on every layout", "[linear-algebra][layout]", EVERY_TYPE) {
    for (auto const &[m, n] : {std::pair<size_t, size_t>{6, 4}, {4, 4}, {4, 6}}) {
        auto const a = random_matrix<TestType>(m, n);
        for (auto const layout : layouts) {
            CAPTURE(m, n, static_cast<int>(layout));
            Laid<TestType> const laid(layout, a);

            auto const [q, r] = la::qr(laid.view);
            check_close(product(adjoint(q), q), identity<TestType>(m));
            check_close(product(q, r), a, 5);

            for (bool const divide : {false, true}) {
                auto const [u, s, vt] = divide ? la::svd_dd(laid.view) : la::svd(laid.view);
                REQUIRE(u.has_value());
                REQUIRE(vt.has_value());
                check_close(product(adjoint(*u), *u), identity<TestType>(m), 5);
                Tensor<TestType, 2> middle("s", m, n);
                middle.zero();
                for (size_t i = 0; i < std::min(m, n); i++) {
                    middle(i, i) = s(i);
                }
                check_close(product(product(*u, middle), *vt), a, 10);
            }
        }
    }
}

// The full-rank case kept no singular values and gave zeros, and the result was the adjoint of the pseudoinverse.
TEMPLATE_TEST_CASE("the pseudoinverse meets the Penrose conditions", "[linear-algebra]", EVERY_TYPE) {
    using Real = RemoveComplexT<TestType>;
    for (auto const &[m, n] : {std::pair<size_t, size_t>{6, 4}, {4, 4}, {4, 6}}) {
        for (size_t const rank : {4, 2}) {
            CAPTURE(m, n, rank);
            auto const a      = product(random_matrix<TestType>(m, rank), random_matrix<TestType>(rank, n));
            auto const pseudo = la::pseudoinverse(a, static_cast<Real>(std::is_same_v<Real, float> ? 1e-4 : 1e-10));
            REQUIRE(pseudo.dim(0) == n);
            REQUIRE(pseudo.dim(1) == m);
            double const scale = 1e3; // a random product may be badly conditioned
            auto const   ap = product(a, pseudo), pa = product(pseudo, a);
            check_close(product(ap, a), a, scale);
            check_close(product(pa, pseudo), pseudo, scale * scale);
            check_close(adjoint(ap), ap, scale);
            check_close(adjoint(pa), pa, scale);
        }
    }
}

// Singular values were compared with an absolute 1e-12, below which rounding never leaves a float's.
TEMPLATE_TEST_CASE("svd_nullspace spans the null space", "[linear-algebra]", EVERY_TYPE) {
    for (auto const &[m, n, rank] : {std::array<size_t, 3>{6, 4, 2}, {4, 6, 4}, {3, 6, 2}, {5, 5, 3}, {5, 4, 4}}) {
        CAPTURE(m, n, rank);
        auto const a    = product(random_matrix<TestType>(m, rank), random_matrix<TestType>(rank, n));
        auto const null = la::svd_nullspace(a);
        REQUIRE(null.dim(0) == n);
        REQUIRE(null.dim(1) == n - rank);
        Tensor<TestType, 2> zero("zero", m, n - rank);
        zero.zero();
        check_close(product(a, null), zero, 10);
        check_close(product(adjoint(null), null), identity<TestType>(n - rank), 5);
    }
}

// The second factor was not transposed, which a symmetric matrix does not show.
TEMPLATE_TEST_CASE("the Lyapunov solver takes a nonsymmetric matrix", "[linear-algebra]", float, double) {
    size_t const n = 5;
    auto         a = random_matrix<TestType>(n, n), q = random_matrix<TestType>(n, n);
    for (size_t i = 0; i < n; i++) {
        a(i, i) += TestType{8}; // keeps the eigenvalues away from the negatives of each other
    }
    auto const          x    = la::solve_continuous_lyapunov(a, q);
    auto const          left = product(a, x), right = product(x, adjoint(a));
    Tensor<TestType, 2> sum("sum", n, n);
    for (size_t j = 0; j < n; j++) {
        for (size_t i = 0; i < n; i++) {
            sum(i, j) = left(i, j) + right(i, j);
        }
    }
    check_close(sum, q, 10);
}

// These returned the oversampled k + 5. A matrix of rank k is recovered whole from its k leading triples.
TEMPLATE_TEST_CASE("truncated_svd returns the k leading triples", "[linear-algebra]", EVERY_TYPE) {
    for (auto const &[m, n] : {std::pair<size_t, size_t>{12, 9}, {9, 12}, {12, 4}}) {
        for (size_t const k : {1, 3, 4}) {
            CAPTURE(m, n, k);
            auto const a          = product(random_matrix<TestType>(m, k), random_matrix<TestType>(k, n));
            auto const [u, s, vh] = la::truncated_svd(a, k);
            REQUIRE(s.dim(0) == k);
            check_close(product(adjoint(u), u), identity<TestType>(k));
            check_close(product(vh, adjoint(vh)), identity<TestType>(k));
            check_close(product(scale_columns(u, s), vh), a, 10);
        }
    }
    // Fewer columns than asked for: all there are.
    auto const [u, s, vh] = la::truncated_svd(random_matrix<TestType>(9, 2), 4);
    CHECK(u.dim(1) == 2);
    CHECK(s.dim(0) == 2);
    CHECK(vh.dim(0) == 2);
}

TEMPLATE_TEST_CASE("truncated_syev returns the k pairs of largest magnitude", "[linear-algebra]", float, double) {
    size_t const                n = 14;
    Tensor<TestType, 2>         v = hermitian_matrix<TestType>(n);
    Tensor<TestType, 1>         ignored("w", n), spectrum("w", n);
    std::vector<TestType> const leading{-7, -4, 3, 5, 6};
    la::syev<true>(&v, &ignored);
    spectrum.zero();
    for (size_t i = 0; i < leading.size(); i++) {
        spectrum(2 * i) = leading[i];
    }
    auto const a = product(scale_columns(v, spectrum), adjoint(v));
    for (auto const &want : {std::vector<TestType>{-7}, {-7, 6}, {-7, -4, 5, 6}, {-7, -4, 3, 5, 6}}) {
        size_t const k = want.size();
        CAPTURE(k);
        auto const [vectors, values] = la::truncated_syev(a, k);
        REQUIRE(values.dim(0) == k);
        for (size_t i = 0; i < k; i++) {
            CHECK(std::abs(values(i) - want[i]) <= 5000.0 * std::numeric_limits<TestType>::epsilon());
        }
        check_close(product(adjoint(vectors), vectors), identity<TestType>(k), 5);
        check_close(product(a, vectors), scale_columns(vectors, values), 10);
    }
}

TEMPLATE_TEST_CASE("the determinant matches an expansion", "[linear-algebra]", EVERY_TYPE) {
    auto const a    = random_matrix<TestType>(3, 3);
    auto const want = a(0, 0) * (a(1, 1) * a(2, 2) - a(1, 2) * a(2, 1)) - a(0, 1) * (a(1, 0) * a(2, 2) - a(1, 2) * a(2, 0)) +
                      a(0, 2) * (a(1, 0) * a(2, 1) - a(1, 1) * a(2, 0));
    for (auto const layout : layouts) {
        CAPTURE(static_cast<int>(layout));
        CHECK(std::abs(la::det(Laid<TestType>(layout, a).view) - want) <= 500.0 * std::numeric_limits<RemoveComplexT<TestType>>::epsilon());
    }
    auto singular  = identity<TestType>(3);
    singular(1, 1) = TestType{0};
    CHECK(la::det(singular) == TestType{0});
}

TEMPLATE_TEST_CASE("the matrix routines refuse operands that do not fit", "[linear-algebra]", double, std::complex<double>) {
    using C                  = AddComplexT<TestType>;
    auto                wide = random_matrix<TestType>(3, 4), square = random_matrix<TestType>(3, 3), other = random_matrix<TestType>(4, 4);
    Tensor<TestType, 1> x3("x", 3), x4("x", 4);
    BufferVector<blas::int_t> pivots(3);

    CHECK_THROWS(la::gemm<false, false>(TestType{1}, wide, square, TestType{0}, &other));
    CHECK_THROWS_AS(la::gemv<false>(TestType{1}, wide, x3, TestType{0}, &x3), TensorCompatError);
    CHECK_THROWS_AS(la::gemv<false>(TestType{1}, wide, x4, TestType{0}, &x4), TensorCompatError);
    CHECK_THROWS_AS(la::gemv('q', TestType{1}, wide, x4, TestType{0}, &x3), std::invalid_argument);
    CHECK_THROWS_AS(la::invert(&wide), DimensionError);
    CHECK_THROWS_AS(la::getri(&wide, pivots), DimensionError);
    CHECK_THROWS_AS(la::det(wide), DimensionError);
    CHECK_THROWS_AS(la::gesv(&square, &other), TensorCompatError);
    CHECK_THROWS_AS(la::getrs(square, pivots, &other), TensorCompatError);

    Tensor<C, 1> w("w", 3);
    CHECK_THROWS_AS(la::geev(&wide, &w, nullptr, nullptr), DimensionError);
    CHECK_THROWS_AS(la::geev(&other, &w, nullptr, nullptr), TensorCompatError);
    Tensor<C, 2> vectors("v", 4, 4);
    CHECK_THROWS_AS(la::geev(&square, &w, &vectors, nullptr), DimensionError);
    CHECK_THROWS_AS(la::geev(&square, &w, nullptr, &vectors), DimensionError);

    Tensor<TestType, 2> singular = identity<TestType>(3);
    singular(1, 1)               = TestType{0};
    Tensor<TestType, 2> copy     = singular;
    CHECK_THROWS_AS(la::invert(&copy), std::runtime_error);
    copy = singular;
    CHECK_THROWS_AS(la::gesv(&copy, &x3), std::runtime_error);
}

// The rank-erased entries take a tensor of any rank, so a wrong rank reaches them at run time.
TEMPLATE_TEST_CASE("the rank-erased matrix routines refuse the wrong rank", "[linear-algebra][runtime]", double, std::complex<double>) {
    using T    = TestType;
    using Real = RemoveComplexT<T>;
    using C    = AddComplexT<T>;
    RuntimeTensor<T> vector("v", {3}), square("a", {3, 3}), other("b", {4, 4}), cube("c", {3, 3, 3});
    vector.zero();
    square.zero();
    other.zero();
    cube.zero();
    Tensor<Real, 1>           w3("w", 3), w4("w", 4);
    Tensor<Real, 2>           w33("w", 3, 3);
    Tensor<C, 1>              eigenvalues("w", 3);
    Tensor<C, 2>              eigenvalue_matrix("w", 3, 3), wide("v", 3, 4);
    Tensor<C, 1>              flat("v", 3);
    BufferVector<blas::int_t> pivots(3);

    CHECK_THROWS_AS(la::detail::syev(&vector.impl(), &w3.impl()), RankError);
    CHECK_THROWS_AS(la::detail::syev(&square.impl(), &w33.impl()), RankError);
    CHECK_THROWS_AS(la::detail::syev(&square.impl(), &w4.impl()), TensorCompatError);
    CHECK_THROWS_AS(la::detail::syev(&RuntimeTensor<T>("r", {3, 4}).impl(), &w3.impl()), DimensionError);

    einsums::detail::TensorImpl<C> *const none = nullptr;
    CHECK_THROWS_AS(la::detail::geev(&vector.impl(), &eigenvalues.impl(), none, none), RankError);
    CHECK_THROWS_AS(la::detail::geev(&square.impl(), &eigenvalue_matrix.impl(), none, none), RankError);
    CHECK_THROWS_AS(la::detail::geev(&square.impl(), &eigenvalues.impl(), &flat.impl(), none), RankError);
    CHECK_THROWS_AS(la::detail::geev(&square.impl(), &eigenvalues.impl(), none, &flat.impl()), RankError);
    CHECK_THROWS_AS(la::detail::geev(&square.impl(), &eigenvalues.impl(), &wide.impl(), none), DimensionError);
    CHECK_THROWS_AS(la::detail::geev(&square.impl(), &eigenvalues.impl(), none, &wide.impl()), DimensionError);

    CHECK_THROWS_AS(la::detail::gesv(&vector.impl(), &vector.impl()), RankError);
    CHECK_THROWS_AS(la::detail::gesv(&square.impl(), &cube.impl()), RankError);
    CHECK_THROWS_AS(la::detail::getrf(&vector.impl(), &pivots), RankError);
    CHECK_THROWS_AS(la::detail::getrs(vector.impl(), pivots, &vector.impl()), RankError);
    CHECK_THROWS_AS(la::detail::getrs(square.impl(), pivots, &cube.impl()), RankError);
    CHECK_THROWS_AS(la::detail::getri(&vector.impl(), pivots), RankError);
    CHECK_THROWS_AS(la::detail::invert(&vector.impl()), RankError);
    CHECK_THROWS_AS(la::detail::svd(vector.impl(), 'a', 'a'), RankError);
    CHECK_THROWS_AS(la::detail::svd_dd(vector.impl(), 'a'), RankError);
    CHECK_THROWS_AS(la::detail::norm('f', cube.impl()), RankError);
    CHECK_THROWS_AS(la::detail::norm('q', square.impl()), EnumError);
    CHECK_THROWS_AS(la::detail::dot(vector.impl(), square.impl()), RankError);
    CHECK_THROWS_AS(la::detail::dot(square.impl(), other.impl()), DimensionError);
    CHECK_THROWS_AS(la::detail::true_dot(vector.impl(), square.impl()), RankError);
    CHECK_THROWS_AS(la::detail::true_dot(square.impl(), other.impl()), DimensionError);
    CHECK_THROWS_AS(la::detail::symm_gemm('n', 'n', false, square.impl(), vector.impl(), &square.impl()), RankError);
    CHECK_THROWS_AS(la::detail::symm_gemm('n', 'n', false, square.impl(), other.impl(), &square.impl()), TensorCompatError);
}

// Each extent of op(A) op(B) = C, off by one in turn, for each pair of transposes.
TEMPLATE_TEST_CASE("gemm refuses each extent that does not fit", "[linear-algebra]", double, std::complex<double>) {
    using T = TestType;
    for (char const ta : {'n', 't', 'c'}) {
        for (char const tb : {'n', 't', 'c'}) {
            CAPTURE(ta, tb);
            auto run = [&](size_t a_row, size_t a_link, size_t b_link, size_t b_col, size_t c_row, size_t c_col) {
                Tensor<T, 2> a("a", ta == 'n' ? a_row : a_link, ta == 'n' ? a_link : a_row);
                Tensor<T, 2> b("b", tb == 'n' ? b_link : b_col, tb == 'n' ? b_col : b_link);
                Tensor<T, 2> c("c", c_row, c_col);
                a.zero();
                b.zero();
                c.zero();
                la::gemm(ta, tb, T{1}, a, b, T{0}, &c);
            };
            CHECK_NOTHROW(run(2, 3, 3, 4, 2, 4));
            CHECK_NOTHROW(run(0, 3, 3, 4, 0, 4));
            CHECK_THROWS_AS(run(2, 3, 5, 4, 2, 4), TensorCompatError);
            CHECK_THROWS_AS(run(2, 3, 3, 4, 5, 4), TensorCompatError);
            CHECK_THROWS_AS(run(2, 3, 3, 4, 2, 5), TensorCompatError);
        }
    }
    auto         a = random_matrix<T>(2, 2);
    Tensor<T, 2> c("c", 2, 2);
    CHECK_THROWS_AS(la::gemm('q', 'n', T{1}, a, a, T{0}, &c), std::invalid_argument);
}

TEMPLATE_TEST_CASE("the matrix routines take the smallest shapes", "[linear-algebra]", EVERY_TYPE) {
    using T    = TestType;
    using Real = RemoveComplexT<T>;

    SECTION("empty") {
        Tensor<T, 2>    a("a", 0, 0);
        Tensor<Real, 1> w("w", 0);
        CHECK_NOTHROW(la::detail::syev(&a.impl(), &w.impl()));
        CHECK(la::pow(a, Real{2}).size() == 0);
    }
    SECTION("one equation, one right-hand side as a vector") {
        Tensor<T, 2> a("a", 1, 1);
        Tensor<T, 1> b("b", 1);
        a(0, 0) = T{4};
        b(0)    = T{2};
        CHECK(la::gesv(&a, &b) == 0);
        CHECK(b(0) == T{0.5});
    }
    SECTION("one equation that has no solution") {
        // It used to divide by the zero and report success, where every larger singular matrix throws.
        Tensor<T, 2> a("a", 1, 1);
        Tensor<T, 1> b("b", 1);
        Tensor<T, 2> several("several", 1, 3);
        Tensor<T, 2> none("none", 1, 0);
        a(0, 0) = T{0};
        b(0)    = T{2};
        for (int i = 0; i < 3; i++) {
            several(0, i) = static_cast<Real>(i);
        }
        CHECK_THROWS_AS(la::gesv(&a, &b), std::runtime_error);
        CHECK_THROWS_AS(la::gesv(&a, &several), std::runtime_error);
        CHECK_THROWS_AS(la::gesv(&a, &none), std::runtime_error);
        // The right-hand sides are as they were.
        CHECK(b(0) == T{2});
        for (int i = 0; i < 3; i++) {
            CHECK(several(0, i) == T{static_cast<Real>(i)});
        }
        // Small is not singular.
        a(0, 0) = std::numeric_limits<Real>::min();
        b(0)    = std::numeric_limits<Real>::min();
        CHECK(la::gesv(&a, &b) == 0);
        CHECK(b(0) == T{1});
    }
    SECTION("no right-hand sides, in the layout LAPACK is not given") {
        auto const values = random_matrix<T>(3, 3);
        Laid<T>    a(Layout::RowMajor, values);
        Laid<T>    none(Layout::RowMajor, Tensor<T, 2>("b", 3, 0));
        CHECK(la::gesv(&a.view, &none.view) == 0);
    }
    SECTION("a singular matrix in every layout") {
        auto singular  = identity<T>(3);
        singular(1, 1) = T{0};
        for (auto const layout : layouts) {
            CAPTURE(static_cast<int>(layout));
            Laid<T> a(layout, singular);
            Laid<T> b(layout, identity<T>(3));
            CHECK_THROWS_AS(la::gesv(&a.view, &b.view), std::runtime_error);
        }
    }
    SECTION("norms of a vector") {
        RuntimeTensor<T> v("v", {3});
        v(0) = T{3};
        v(1) = T{-4};
        v(2) = T{0};
        CHECK(la::detail::norm('i', v.impl()) == Real{4});
        CHECK(std::abs(la::detail::norm('2', v.impl()) - Real{5}) <= 10 * std::numeric_limits<Real>::epsilon());
    }
}

// A power the eigenvalue has no finite value for is dropped, which makes pow(A, -1) of a singular matrix its
// pseudoinverse.
TEMPLATE_TEST_CASE("a negative power of a singular matrix skips its null space", "[linear-algebra]", float, double) {
    using T = TestType;
    Tensor<T, 2> a("a", 3, 3);
    a.zero();
    a(0, 0)              = T{2};
    a(2, 2)              = T{4};
    auto const   inverse = la::pow(a, T{-1});
    Tensor<T, 2> want("want", 3, 3);
    want.zero();
    want(0, 0) = T{0.5};
    want(2, 2) = T{0.25};
    check_close(inverse, want);

    // A negative eigenvalue has no real square root.
    a(1, 1)         = T{-9};
    auto const root = la::pow(a, T{0.5});
    want(0, 0)      = std::sqrt(T{2});
    want(2, 2)      = T{2};
    check_close(root, want);
}

TEMPLATE_TEST_CASE("powers of a Hermitian matrix", "[linear-algebra]", EVERY_TYPE) {
    using Real   = RemoveComplexT<TestType>;
    auto const a = hermitian_matrix<TestType>(4);
    // The square of a Hermitian matrix has a real square root, and its inverse is its power of minus one.
    auto const square = product(a, a);
    check_close(la::pow(a, Real{2}), square, 10.0);
    auto const root = la::pow(square, Real{0.5});
    check_close(product(root, root), square, 10.0);

    auto shifted = square;
    for (size_t i = 0; i < 4; i++) {
        shifted(i, i) += TestType{1};
    }
    check_close(product(la::pow(shifted, Real{-1}), shifted), identity<TestType>(4), 10.0);
}

// The blocks are decomposed in a parallel loop, and an exception that left the loop ended the process.
TEMPLATE_TEST_CASE("an error in one block of a block tensor can be caught", "[linear-algebra]", double, std::complex<double>) {
    using Real = RemoveComplexT<TestType>;

    BlockTensor<TestType, 2> a("a", 3, 0, 3, 3);
    a.zero();
    for (int i = 0; i < 9; i++) {
        a(i, i) = static_cast<Real>(9 - i);
    }
    auto const decompose = [](auto *matrix, auto *values) {
        if constexpr (IsComplexV<TestType>) {
            linear_algebra::heev(matrix, values);
        } else {
            linear_algebra::syev(matrix, values);
        }
    };

    Tensor<Real, 1> too_short("w", 4);
    CHECK_THROWS_AS(decompose(&a, &too_short), std::out_of_range);

    // And without one, every block is still done. The blocks that succeeded above hold their eigenvectors by now.
    a.zero();
    for (int i = 0; i < 9; i++) {
        a(i, i) = static_cast<Real>(9 - i);
    }
    Tensor<Real, 1> values("w", 9);
    decompose(&a, &values);
    for (int i = 0; i < 9; i++) {
        CHECK_THAT(values(i), Catch::Matchers::WithinAbs((3 * (2 - (i / 3))) + (i % 3) + 1, 1e-12));
    }
}
