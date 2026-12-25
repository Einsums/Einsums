//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

// pow, qr, svd and det into tensors the caller has. Each result is checked by the identity that defines
// it, multiplied out by hand, which shares no code with LAPACK or with the graph.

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

#include <Einsums/Testing.hpp>

using namespace einsums;
namespace cg = einsums::compute_graph;

namespace {

template <typename T>
T conjugated(T value) {
    if constexpr (IsComplexV<T>) {
        return std::conj(value);
    } else {
        return value;
    }
}

/// Within 1000 epsilon of @p want: the roundoff of a decomposition of these small matrices.
template <typename T>
bool near(T got, T want) {
    return std::abs(got - want) <= 1000.0 * std::numeric_limits<RemoveComplexT<T>>::epsilon() * (1.0 + std::abs(want));
}

/// A Hermitian matrix with a dominant diagonal, so it is positive definite.
template <typename T>
Tensor<T, 2> definite(std::string const &name, size_t n) {
    auto out = create_zero_tensor<T>(name, n, n);
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < n; ++j) {
            double const scale = 1.0 / static_cast<double>(1 + i + j);
            out(i, j) =
                i == j ? T{static_cast<RemoveComplexT<T>>(6 + i)} : testing::prefactor<T>(scale, i > j ? 0.4 * scale : -0.4 * scale);
        }
    }
    return out;
}

/// Run @p body eagerly, or capture it into a graph and execute that.
template <typename Body>
void run(bool captured, size_t nodes, Body const &body) {
    if (!captured) {
        body();
        return;
    }
    cg::Graph graph("decompositions");
    {
        cg::CaptureGuard const guard(graph);
        body();
    }
    REQUIRE(graph.num_nodes() == nodes);
    graph.execute();
}

template <typename T, typename X, typename Y, typename Z>
void check_product(X const &x, Y const &y, Z const &want) {
    for (size_t i = 0; i < want.dim(0); ++i) {
        for (size_t j = 0; j < want.dim(1); ++j) {
            T sum{0};
            for (size_t k = 0; k < x.dim(1); ++k) {
                sum += x(i, k) * y(k, j);
            }
            CHECK(near<T>(sum, want(i, j)));
        }
    }
}

/// Whether the columns of @p x, or its rows, are orthonormal.
template <typename T, typename X>
void check_orthonormal(X const &x, bool columns) {
    size_t const count = x.dim(columns ? 1 : 0), length = x.dim(columns ? 0 : 1);
    for (size_t p = 0; p < count; ++p) {
        for (size_t q = 0; q < count; ++q) {
            T sum{0};
            for (size_t k = 0; k < length; ++k) {
                sum += columns ? conjugated<T>(x(k, p)) * x(k, q) : x(p, k) * conjugated<T>(x(q, k));
            }
            CHECK(near<T>(sum, p == q ? T{1} : T{0}));
        }
    }
}

template <typename T, typename Q, typename R, typename A>
void check_qr(Q const &q, R const &r, A const &a) {
    check_product<T>(q, r, a);
    check_orthonormal<T>(q, true);
    for (size_t j = 0; j < r.dim(1); ++j) {
        for (size_t i = j + 1; i < r.dim(0); ++i) {
            CHECK(r(i, j) == T{0});
        }
    }
}

template <typename T, typename U, typename S, typename Vt, typename A>
void check_svd(U const &u, S const &s, Vt const &vt, A const &a) {
    for (size_t i = 0; i < a.dim(0); ++i) {
        for (size_t j = 0; j < a.dim(1); ++j) {
            T sum{0};
            for (size_t k = 0; k < s.dim(0); ++k) {
                sum += u(i, k) * s(k) * vt(k, j);
            }
            CHECK(near<T>(sum, a(i, j)));
        }
    }
    check_orthonormal<T>(u, true);
    check_orthonormal<T>(vt, false);
    for (size_t k = 0; k < s.dim(0); ++k) {
        CHECK(s(k) >= 0);
        CHECK((k == 0 || s(k) <= s(k - 1)));
    }
}

} // namespace

TEMPLATE_LIST_TEST_CASE("Decompositions - powers of a matrix multiply out", "[ComputeGraph][Decompositions]", testing::AllScalarTypes) {
    using T = TestType;

    bool const   captured = GENERATE(false, true);
    size_t const n        = GENERATE(1, 5);
    auto const   A        = definite<T>("A", n);
    auto         half     = create_zero_tensor<T>("half", n, n);
    auto         inverse  = create_zero_tensor<T>("inverse", n, n);
    auto         identity = create_zero_tensor<T>("identity", n, n);
    for (size_t i = 0; i < n; ++i) {
        identity(i, i) = T{1};
    }

    run(captured, 2, [&] {
        cg::pow(&half, A, 0.5);
        cg::pow(&inverse, A, -1.0);
    });
    check_product<T>(half, half, A);
    check_product<T>(inverse, A, identity);
}

TEMPLATE_LIST_TEST_CASE("Decompositions - a matrix can be raised to a power in place", "[ComputeGraph][Decompositions]",
                        testing::AllScalarTypes) {
    using T = TestType;

    auto const A0 = definite<T>("A", 4);
    auto       A  = Tensor<T, 2>(A0);
    run(GENERATE(false, true), 1, [&] { cg::pow(&A, A, 0.5); });
    check_product<T>(A, A, A0);
}

TEST_CASE("Decompositions - pow leaves out what the cutoff and the reals exclude", "[ComputeGraph][Decompositions]") {
    auto A   = create_zero_tensor<double>("A", 3, 3);
    auto out = create_zero_tensor<double>("out", 3, 3);
    A(0, 0)  = 4.0;
    A(1, 1)  = 1.0e-9;
    A(2, 2)  = -1.0;

    cg::pow(&out, A, -1.0, 1.0e-6);
    CHECK(near(out(0, 0), 0.25));
    CHECK(near(out(1, 1), 0.0));
    CHECK(near(out(2, 2), -1.0));

    cg::pow(&out, A, 0.5);
    CHECK(near(out(0, 0), 2.0));
    CHECK(near(out(2, 2), 0.0));

    // Order one takes the same path as any other.
    auto one    = create_zero_tensor<double>("one", 1, 1);
    auto result = create_zero_tensor<double>("result", 1, 1);
    one(0, 0)   = -1.0;
    cg::pow(&result, one, 0.5);
    CHECK(result(0, 0) == 0.0);
}

TEMPLATE_LIST_TEST_CASE("Decompositions - qr and svd, thin and full", "[ComputeGraph][Decompositions]", testing::AllScalarTypes) {
    using T = TestType;

    bool const captured = GENERATE(false, true);
    bool const full     = GENERATE(false, true);
    auto const [m, n]   = GENERATE(std::pair<size_t, size_t>{5, 3}, std::pair<size_t, size_t>{3, 5}, std::pair<size_t, size_t>{4, 4},
                                   std::pair<size_t, size_t>{1, 3});
    size_t const k      = std::min(m, n);

    auto const A  = create_random_tensor<T>("A", m, n);
    auto       Q  = create_zero_tensor<T>("Q", m, full ? m : k);
    auto       R  = create_zero_tensor<T>("R", full ? m : k, n);
    auto       U  = create_zero_tensor<T>("U", m, full ? m : k);
    auto       S  = create_zero_tensor<RemoveComplexT<T>>("S", k);
    auto       Vt = create_zero_tensor<T>("Vt", full ? n : k, n);

    run(captured, 2, [&] {
        cg::qr(&Q, &R, A);
        cg::svd(&U, &S, &Vt, A);
    });
    check_qr<T>(Q, R, A);
    check_svd<T>(U, S, Vt, A);
}

TEMPLATE_LIST_TEST_CASE("Decompositions - results LAPACK cannot address are written in place", "[ComputeGraph][Decompositions]",
                        testing::AllScalarTypes) {
    using T = TestType;
    using R = RemoveComplexT<T>;

    RuntimeTensor<T> const A0(create_random_tensor<T>("A", 4, 3));
    RuntimeTensor<T>       A("A", {4, 3}, /*row_major=*/true);
    for (size_t i = 0; i < 4; ++i) {
        for (size_t j = 0; j < 3; ++j) {
            A(i, j) = A0(i, j);
        }
    }
    RuntimeTensor<T> U("U", {4, 4}, true), Vt("Vt", {3, 3}, true), Q("Q", {4, 3}, true), Rf("R", {3, 3}, true);
    auto             values = create_random_tensor<R>("values", 2, 3);
    auto const       before = Tensor<R, 2>(values);
    auto             S      = values(1, All);

    run(GENERATE(false, true), 2, [&] {
        cg::svd(&U, &S, &Vt, A);
        cg::qr(&Q, &Rf, A);
    });
    check_svd<T>(U, S, Vt, A0);
    check_qr<T>(Q, Rf, A0);
    for (size_t j = 0; j < 3; ++j) {
        CHECK(values(0, j) == before(0, j));
    }
}

TEMPLATE_LIST_TEST_CASE("Decompositions - det carries the sign of the permutation", "[ComputeGraph][Decompositions]",
                        testing::AllScalarTypes) {
    // Exact by hand: a row-permuted diagonal matrix, whose determinant is the product times the parity.
    using T = TestType;

    bool const captured = GENERATE(false, true);
    auto       A        = create_zero_tensor<T>("A", 3, 3);
    T          want{0};
    SECTION("no interchange") {
        A(0, 0) = T{2}, A(1, 1) = T{3}, A(2, 2) = T{5};
        want = T{30};
    }
    SECTION("one interchange") {
        A(1, 0) = T{2}, A(0, 1) = T{3}, A(2, 2) = T{5};
        want = T{-30};
    }
    SECTION("two interchanges") {
        A(1, 0) = T{2}, A(2, 1) = T{3}, A(0, 2) = T{5};
        want = T{30};
    }
    SECTION("singular") {
        A(0, 0) = T{2}, A(1, 1) = T{3};
    }

    T    scalar{7};
    auto tensor = create_zero_tensor<T>("d", 1);
    run(captured, 2, [&] {
        cg::det(&scalar, A);
        cg::det(&tensor, A);
    });
    CHECK(near<T>(scalar, want));
    CHECK(near<T>(tensor(0), want));
}

TEST_CASE("Decompositions - two powers of one matrix stay two nodes", "[ComputeGraph][Decompositions]") {
    auto const A        = definite<double>("A", 4);
    auto       product  = create_zero_tensor<double>("product", 4, 4);
    auto       identity = create_zero_tensor<double>("identity", 4, 4);
    for (size_t i = 0; i < 4; ++i) {
        identity(i, i) = 1.0;
    }

    cg::Graph graph("powers");
    auto     &up   = graph.create_zero_tensor<double, 2>("up", 4, 4);
    auto     &down = graph.create_zero_tensor<double, 2>("down", 4, 4);
    {
        cg::CaptureGuard const guard(graph);
        cg::pow(&up, A, 0.5);
        cg::pow(&down, A, -0.5);
        cg::einsum("ij <- ik ; kj", 0.0, &product, 1.0, up, down);
    }
    graph.optimize();
    graph.execute();
    for (size_t i = 0; i < 4; ++i) {
        for (size_t j = 0; j < 4; ++j) {
            CHECK(near(product(i, j), identity(i, j)));
        }
    }
}

TEST_CASE("Decompositions - empty matrices are a quick return", "[ComputeGraph][Decompositions]") {
    auto E = create_zero_tensor<double>("E", 0, 0);
    auto F = create_zero_tensor<double>("F", 0, 0);
    auto A = create_zero_tensor<double>("A", 3, 0);
    auto Q = create_random_tensor<double>("Q", 3, 3);
    auto R = create_zero_tensor<double>("R", 3, 0);
    auto S = create_zero_tensor<double>("S", 0);
    auto V = create_zero_tensor<double>("V", 0, 0);

    double d = 0.0;
    cg::pow(&F, E, 0.5);
    cg::det(&d, E);
    CHECK(d == 1.0);
    cg::qr(&Q, &R, A);
    check_orthonormal<double>(Q, true);
    Q.zero();
    cg::svd(&Q, &S, &V, A);
    check_orthonormal<double>(Q, true);
}

TEST_CASE("Decompositions - tensors that do not fit are refused", "[ComputeGraph][Decompositions]") {
    auto   A = create_random_tensor<double>("A", 4, 3);
    auto   B = create_zero_tensor<double>("B", 4, 4);
    auto   C = create_zero_tensor<double>("C", 3, 3);
    auto   S = create_zero_tensor<double>("S", 4);
    auto   s = create_zero_tensor<double>("s", 3);
    double d = 0.0;

    CHECK_THROWS_AS(cg::pow(&B, A, 0.5), TensorCompatError);
    CHECK_THROWS_AS(cg::pow(&C, B, 0.5), TensorCompatError);
    CHECK_THROWS_AS(cg::qr(&B, &C, A), TensorCompatError); // A full Q with a thin R.
    CHECK_THROWS_AS(cg::svd(&B, &S, &C, A), TensorCompatError);
    CHECK_THROWS_AS(cg::det(&d, A), DimensionError);

    // Two results in one buffer would overwrite each other.
    auto square = create_random_tensor<double>("square", 3, 3);
    CHECK_THROWS_AS(cg::qr(&C, &C, square), std::invalid_argument);
    CHECK_THROWS_AS(cg::svd(&C, &s, &C, square), std::invalid_argument);
}

TEMPLATE_LIST_TEST_CASE("Decompositions - a saved graph loads and runs on the bound matrix", "[ComputeGraph][Decompositions][SaveLoad]",
                        testing::AllScalarTypes) {
    using T = TestType;
    using R = RemoveComplexT<T>;

    RuntimeTensor<T> A(definite<T>("A", 4)), P("P", {4, 4}), Q("Q", {4, 4}), Rf("R", {4, 4}), U("U", {4, 4}), Vt("Vt", {4, 4}), d("d", {1});
    RuntimeTensor<R> S("S", {4});

    cg::Graph graph("saved");
    {
        cg::CaptureGuard const guard(graph);
        cg::pow(&P, A, 0.5);
        cg::qr(&Q, &Rf, A);
        cg::svd(&U, &S, &Vt, A);
        cg::det(&d, A);
    }
    auto const text = cg::save_graph_string(graph);
    REQUIRE(text.has_value());
    auto loaded = cg::load_graph_string(*text);
    REQUIRE(loaded.has_value());

    loaded->bind("A", A, "P", P, "Q", Q, "R", Rf, "U", U, "S", S, "Vt", Vt, "d", d);
    loaded->execute();
    check_product<T>(P, P, A);
    check_qr<T>(Q, Rf, A);
    check_svd<T>(U, S, Vt, A);
    // The matrix is positive definite, so its determinant is the product of its singular values.
    R product{1};
    for (size_t k = 0; k < 4; ++k) {
        product *= S(k);
    }
    CHECK(near<T>(d(0), T{product}));
}

TEMPLATE_TEST_CASE("pow of a fixed-rank tensor takes a real power of any type", "[ComputeGraph][pow]", float, double, std::complex<float>,
                   std::complex<double>) {
    using Real = RemoveComplexT<TestType>;
    Tensor<TestType, 2> A("a", 2, 2);
    A.zero();
    A(0, 0)         = TestType{4};
    A(1, 1)         = TestType{9};
    auto const root = cg::pow(A, Real{0.5});
    auto const tiny = 100 * std::numeric_limits<Real>::epsilon();
    CHECK(std::abs(root(0, 0) - TestType{2}) <= tiny);
    CHECK(std::abs(root(1, 1) - TestType{3}) <= tiny);
    CHECK(std::abs(root(0, 1)) <= tiny);
    CHECK(std::abs(root(1, 0)) <= tiny);
}
