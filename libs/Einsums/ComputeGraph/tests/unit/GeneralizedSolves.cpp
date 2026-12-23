//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

// sygv, hegv and gels. Each result is put back into the equations that define it, multiplied out by hand,
// which shares no code with LAPACK or with the graph.

#include <Einsums/ComputeGraph.hpp>
#include <Einsums/ComputeGraph/GraphIR.hpp>
#include <Einsums/Tensor/Tensor.hpp>
#include <Einsums/TensorUtilities/CreateRandomTensor.hpp>
#include <Einsums/TensorUtilities/CreateZeroTensor.hpp>

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <Einsums/Testing.hpp>

using namespace einsums;
namespace cg = einsums::compute_graph;

namespace {

constexpr size_t N = 4;

template <typename T>
T conjugated(T value) {
    if constexpr (IsComplexV<T>) {
        return std::conj(value);
    } else {
        return value;
    }
}

/// Within 2000 epsilon of @p want: the roundoff of these small well-conditioned problems.
template <typename T>
bool near(T got, T want) {
    return std::abs(got - want) <= 2000.0 * std::numeric_limits<RemoveComplexT<T>>::epsilon() * (1.0 + std::abs(want));
}

/// Element (i, j) of a Hermitian matrix whose diagonal is @p diagonal(i).
template <typename T, typename Diagonal>
T hermitian_element(size_t i, size_t j, Diagonal const &diagonal) {
    if (i == j) {
        return T{static_cast<RemoveComplexT<T>>(diagonal(i))};
    }
    double const scale = 1.0 / static_cast<double>(1 + i + j);
    return testing::prefactor<T>(scale, i > j ? 0.4 * scale : -0.4 * scale);
}

/// The matrix of the problem, indefinite.
template <typename T>
T a_element(size_t i, size_t j) {
    return hermitian_element<T>(i, j, [](size_t k) { return k % 2 == 0 ? 2.0 + k : -1.0 - k; });
}

/// The metric, positive definite.
template <typename T>
T b_element(size_t i, size_t j) {
    return hermitian_element<T>(i, j, [](size_t k) { return 6.0 + k; });
}

/// The lower triangle of a matrix, with 99 where a routine that reads only that never looks.
template <typename T, typename Tensor, typename Element>
void fill_lower(Tensor &out, Element const &element) {
    for (size_t i = 0; i < out.dim(0); ++i) {
        for (size_t j = 0; j < out.dim(1); ++j) {
            out(i, j) = i >= j ? element(i, j) : T{99};
        }
    }
}

/// sygv or hegv, whichever the element type of @p A calls for.
template <typename A, typename B, typename W>
void solve_pair(A *a, B *b, W *w, bool vectors = true) {
    if constexpr (IsComplexV<typename A::ValueType>) {
        cg::hegv(a, b, w, vectors);
    } else {
        cg::sygv(a, b, w, vectors);
    }
}

template <typename Body>
void run(bool captured, Body const &body) {
    if (!captured) {
        body();
        return;
    }
    cg::Graph graph("generalized");
    {
        cg::CaptureGuard const guard(graph);
        body();
    }
    REQUIRE(graph.num_nodes() == 1);
    graph.execute();
}

/// A V = B V diag(W), V^H B V = 1, and L L^H = B with L's upper triangle zero.
template <typename T, typename V, typename L, typename W>
void check_eigen(V const &v, L const &l, W const &w) {
    for (size_t p = 0; p < N; ++p) {
        CHECK((p == 0 || w(p) >= w(p - 1)));
        for (size_t i = 0; i < N; ++i) {
            T av{0}, bv{0}, overlap{0}, factor{0};
            for (size_t k = 0; k < N; ++k) {
                av += a_element<T>(i, k) * v(k, p);
                bv += b_element<T>(i, k) * v(k, p);
                factor += l(i, k) * conjugated<T>(l(p, k));
                for (size_t q = 0; q < N; ++q) {
                    overlap += conjugated<T>(v(k, i)) * b_element<T>(k, q) * v(q, p);
                }
            }
            CHECK(near<T>(av, bv * w(p)));
            CHECK(near<T>(overlap, i == p ? T{1} : T{0}));
            CHECK(near<T>(factor, b_element<T>(i, p)));
            if (p > i) {
                CHECK(l(i, p) == T{0});
            }
        }
    }
}

/// The conditions that single out the solution: the residual is orthogonal to the columns of @p a when it has
/// no fewer rows than columns, and otherwise the equations hold exactly.
template <typename T, typename A, typename X, typename B>
void check_least_squares(A const &a, X const &x, B const &b, size_t nrhs) {
    size_t const m = a.dim(0), n = a.dim(1);
    for (size_t j = 0; j < nrhs; ++j) {
        std::vector<T> residual(m);
        for (size_t i = 0; i < m; ++i) {
            residual[i] = -b(i, j);
            for (size_t k = 0; k < n; ++k) {
                residual[i] += a(i, k) * x(k, j);
            }
            if (m <= n) {
                CHECK(near<T>(residual[i], T{0}));
            }
        }
        for (size_t k = 0; k < n && m > n; ++k) {
            T projection{0};
            for (size_t i = 0; i < m; ++i) {
                projection += conjugated<T>(a(i, k)) * residual[i];
            }
            CHECK(near<T>(projection, T{0}));
        }
        if (m > n) {
            // The rows below the solution hold the residual's norm.
            RemoveComplexT<T> below{0}, direct{0};
            for (size_t i = n; i < m; ++i) {
                below += std::norm(x(i, j));
            }
            for (T const value : residual) {
                direct += std::norm(value);
            }
            CHECK(near(below, direct));
        }
    }
}

/// A random matrix with a dominant diagonal, so it has full rank at any shape.
template <typename T>
Tensor<T, 2> full_rank(size_t m, size_t n) {
    auto out = create_random_tensor<T>("M", m, n);
    for (size_t i = 0; i < std::min(m, n); ++i) {
        out(i, i) += T{4};
    }
    return out;
}

} // namespace

TEMPLATE_LIST_TEST_CASE("Generalized - the eigenproblem with a metric", "[ComputeGraph][Generalized]", testing::AllScalarTypes) {
    using T = TestType;

    bool const captured = GENERATE(false, true);
    auto       A        = create_zero_tensor<T>("A", N, N);
    auto       B        = create_zero_tensor<T>("B", N, N);
    auto       W        = create_zero_tensor<RemoveComplexT<T>>("W", N);
    fill_lower<T>(A, a_element<T>);
    fill_lower<T>(B, b_element<T>);
    run(captured, [&] { solve_pair(&A, &B, &W); });
    check_eigen<T>(A, B, W);

    // The values alone agree with the values that come with vectors.
    auto A2 = create_zero_tensor<T>("A2", N, N);
    auto B2 = create_zero_tensor<T>("B2", N, N);
    auto W2 = create_zero_tensor<RemoveComplexT<T>>("W2", N);
    fill_lower<T>(A2, a_element<T>);
    fill_lower<T>(B2, b_element<T>);
    run(captured, [&] { solve_pair(&A2, &B2, &W2, false); });
    for (size_t p = 0; p < N; ++p) {
        CHECK(near(W2(p), W(p)));
    }
}

TEMPLATE_LIST_TEST_CASE("Generalized - operands LAPACK cannot address are solved in place", "[ComputeGraph][Generalized]",
                        testing::AllScalarTypes) {
    using T = TestType;
    using R = RemoveComplexT<T>;

    bool const captured = GENERATE(false, true);
    SECTION("the eigenproblem") {
        RuntimeTensor<T> A("A", {N, N}, /*row_major=*/true), B("B", {N, N}, true);
        fill_lower<T>(A, a_element<T>);
        fill_lower<T>(B, b_element<T>);
        auto       values = create_random_tensor<R>("values", 2, N);
        auto const before = Tensor<R, 2>(values);
        auto       W      = values(1, All);
        run(captured, [&] { solve_pair(&A, &B, &W); });
        check_eigen<T>(A, B, W);
        for (size_t p = 0; p < N; ++p) {
            CHECK(values(0, p) == before(0, p));
        }
    }
    SECTION("the least-squares solve") {
        auto const       A0 = full_rank<T>(5, 3);
        RuntimeTensor<T> A("A", {5, 3}, true);
        for (size_t i = 0; i < 5; ++i) {
            for (size_t j = 0; j < 3; ++j) {
                A(i, j) = A0(i, j);
            }
        }
        auto       rows = create_random_tensor<T>("rows", 2, 5);
        auto const kept = Tensor<T, 2>(rows);
        auto       b    = rows(1, All);
        run(captured, [&] { cg::gels(&A, &b); });
        check_least_squares<T>(A0, [&](size_t i, size_t) { return rows(1, i); }, [&](size_t i, size_t) { return kept(1, i); }, 1);
        for (size_t i = 0; i < 5; ++i) {
            CHECK(rows(0, i) == kept(0, i));
        }
    }
}

TEMPLATE_LIST_TEST_CASE("Generalized - gels at every shape", "[ComputeGraph][Generalized]", testing::AllScalarTypes) {
    using T = TestType;

    bool const captured = GENERATE(false, true);
    auto const [m, n]   = GENERATE(std::pair<size_t, size_t>{5, 3}, std::pair<size_t, size_t>{3, 5}, std::pair<size_t, size_t>{4, 4},
                                   std::pair<size_t, size_t>{4, 1});
    auto const A0       = full_rank<T>(m, n);
    auto       A        = Tensor<T, 2>(A0);
    auto       B        = create_random_tensor<T>("B", std::max(m, n), 2);
    auto const B0       = Tensor<T, 2>(B);
    run(captured, [&] { cg::gels(&A, &B); });
    check_least_squares<T>(A0, B, B0, 2);

    if (m < n) {
        // The smallest solution is orthogonal to the null space, so it is A^H y for y = (A A^H)^-1 b.
        auto gram = create_zero_tensor<T>("gram", m, m);
        auto y    = create_zero_tensor<T>("y", m, 2);
        for (size_t i = 0; i < m; ++i) {
            for (size_t j = 0; j < m; ++j) {
                for (size_t k = 0; k < n; ++k) {
                    gram(i, j) += A0(i, k) * conjugated<T>(A0(j, k));
                }
            }
            y(i, 0) = B0(i, 0);
            y(i, 1) = B0(i, 1);
        }
        cg::gesv(&gram, &y);
        for (size_t k = 0; k < n; ++k) {
            T want{0};
            for (size_t i = 0; i < m; ++i) {
                want += conjugated<T>(A0(i, k)) * y(i, 0);
            }
            CHECK(near<T>(B(k, 0), want));
        }
    }
}

TEST_CASE("Generalized - what cannot be solved is reported by name", "[ComputeGraph][Generalized]") {
    bool const captured = GENERATE(false, true);
    SECTION("a metric that is not positive definite") {
        auto A = create_zero_tensor<double>("A", N, N);
        auto S = create_zero_tensor<double>("metric", N, N);
        auto W = create_zero_tensor<double>("W", N);
        for (size_t i = 0; i < N; ++i) {
            A(i, i) = 1.0;
            S(i, i) = i == 2 ? -1.0 : 2.0;
        }
        CHECK_THROWS_WITH(run(captured, [&] { cg::sygv(&A, &S, &W); }),
                          Catch::Matchers::ContainsSubstring("'metric' is not positive definite; its leading minor of order 3"));
    }
    SECTION("a matrix without full rank, which leaves the right-hand side alone") {
        auto       M  = create_zero_tensor<double>("design", 4, 2);
        auto       B  = create_random_tensor<double>("B", 4, 1);
        auto const B0 = Tensor<double, 2>(B);
        M(0, 0)       = 1.0;
        CHECK_THROWS_WITH(run(captured, [&] { cg::gels(&M, &B); }), Catch::Matchers::ContainsSubstring("'design' does not have full rank"));
        for (size_t i = 0; i < 4; ++i) {
            CHECK(B(i, 0) == B0(i, 0));
        }
    }
}

TEST_CASE("Generalized - neither result keeps the symmetry its matrix declared", "[ComputeGraph][Generalized]") {
    auto A = create_zero_tensor<double>("A", N, N);
    auto B = create_zero_tensor<double>("B", N, N);
    auto W = create_zero_tensor<double>("W", N);
    for (size_t i = 0; i < N; ++i) {
        for (size_t j = 0; j < N; ++j) {
            A(i, j) = a_element<double>(i, j);
            B(i, j) = b_element<double>(i, j);
        }
    }
    A.set_symmetry(SymmetryDescriptor::symmetric_pair(0, 1));
    B.set_symmetry(SymmetryDescriptor::symmetric_pair(0, 1));
    run(GENERATE(false, true), [&] { cg::sygv(&A, &B, &W); });
    CHECK(A.symmetry() == nullptr);
    CHECK(B.symmetry() == nullptr);
    check_eigen<double>(A, B, W);
}

TEST_CASE("Generalized - empty problems are a quick return", "[ComputeGraph][Generalized]") {
    auto E  = create_zero_tensor<double>("E", 0, 0);
    auto E2 = create_zero_tensor<double>("E2", 0, 0);
    auto w  = create_zero_tensor<double>("w", 0);
    CHECK_NOTHROW(cg::sygv(&E, &E2, &w));

    auto A = create_zero_tensor<double>("A", 3, 2);
    auto Z = create_zero_tensor<double>("Z", 3, 0);
    CHECK_NOTHROW(cg::gels(&A, &Z));

    // No equations: the smallest solution is zero.
    auto none = create_zero_tensor<double>("none", 0, 3);
    auto X    = create_random_tensor<double>("X", 3, 1);
    cg::gels(&none, &X);
    for (size_t i = 0; i < 3; ++i) {
        CHECK(X(i, 0) == 0.0);
    }
}

TEST_CASE("Generalized - operands that do not fit are refused", "[ComputeGraph][Generalized]") {
    auto A         = create_zero_tensor<double>("A", N, N);
    auto B         = create_zero_tensor<double>("B", N, N);
    auto wide      = create_zero_tensor<double>("wide", 3, 5);
    auto short_rhs = create_zero_tensor<double>("short", 3, 2);
    auto w         = create_zero_tensor<double>("w", N + 1);
    auto W         = create_zero_tensor<double>("W", N);

    CHECK_THROWS_AS(cg::sygv(&A, &B, &w), TensorCompatError);
    CHECK_THROWS_AS(cg::sygv(&A, &wide, &W), TensorCompatError);
    CHECK_THROWS_AS(cg::sygv(&A, &A, &W), std::invalid_argument);
    CHECK_THROWS_AS(cg::gels(&wide, &short_rhs), TensorCompatError); // No room for the five rows of the solution.
    CHECK_THROWS_AS(cg::gels(&A, &A), std::invalid_argument);
}

TEMPLATE_LIST_TEST_CASE("Generalized - a saved graph loads and solves the bound problems", "[ComputeGraph][Generalized][SaveLoad]",
                        testing::AllScalarTypes) {
    using T = TestType;

    RuntimeTensor<T>                 A("A", {N, N}), B("B", {N, N}), M(full_rank<T>(5, 3)), X(create_random_tensor<T>("X", 5, 2));
    RuntimeTensor<RemoveComplexT<T>> W("W", {N});
    RuntimeTensor<T> const           M0(M), X0(X);
    fill_lower<T>(A, a_element<T>);
    fill_lower<T>(B, b_element<T>);

    cg::Graph graph("saved");
    {
        cg::CaptureGuard const guard(graph);
        solve_pair(&A, &B, &W);
        cg::gels(&M, &X);
    }
    auto const text = cg::save_graph_string(graph);
    REQUIRE(text.has_value());
    auto loaded = cg::load_graph_string(*text);
    REQUIRE(loaded.has_value());

    loaded->bind("A", A, "B", B, "W", W, "M", M, "X", X);
    loaded->execute();
    check_eigen<T>(A, B, W);
    check_least_squares<T>(M0, X, X0, 2);
}
