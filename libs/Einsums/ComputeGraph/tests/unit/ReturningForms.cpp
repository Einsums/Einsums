//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

// The cg:: calls that return their result, on the operands the headers hand to the library in a
// form of their own: two element types, and tiled tensors with compile-time rank.

#include <Einsums/ComputeGraph.hpp>
#include <Einsums/Tensor/TiledTensor.hpp>

#include <array>
#include <complex>
#include <limits>
#include <stdexcept>
#include <vector>

#include <Einsums/Testing.hpp>

using namespace einsums;
namespace cg = einsums::compute_graph;

namespace {

/// Whole numbers, so every sum below is exact in every element type.
template <typename T>
Tensor<T, 2> counting(int first) {
    Tensor<T, 2> out("counting", 3, 4);
    for (int j = 0; j < 4; j++) {
        for (int i = 0; i < 3; i++) {
            out(i, j) = static_cast<T>(static_cast<RemoveComplexT<T>>(first + i + 3 * j));
        }
    }
    return out;
}

template <typename TA, typename TB>
void check_mixed_dot() {
    // sum over k = 0..11 of (1 + k)(2 + k)
    double const expected = 728;
    auto const   a        = counting<TA>(1);
    auto const   b        = counting<TB>(2);
    using R               = BiggestTypeT<TA, TB>;
    CHECK(cg::dot(a, b) == R{static_cast<RemoveComplexT<R>>(expected)});

    R eager{};
    cg::dot(&eager, a, b);
    CHECK(eager == R{static_cast<RemoveComplexT<R>>(expected)});

    R         captured{};
    cg::Graph graph("mixed dot");
    {
        cg::CaptureGuard const guard(graph);
        cg::dot(&captured, a, b);
    }
    graph.execute();
    CHECK(captured == R{static_cast<RemoveComplexT<R>>(expected)});
}

/// Symmetric, with the tile at (1, 1) empty and the one at (2, 2) absent.
template <typename T>
TiledTensor<T, 2> block_diagonal() {
    TiledTensor<T, 2> out("A", std::vector<int>{2, 0, 1, 3});
    auto             &first = out.tile(0, 0);
    first(0, 0) = T{2}, first(0, 1) = T{1}, first(1, 0) = T{1}, first(1, 1) = T{3};
    auto &last = out.tile(3, 3);
    last.zero();
    last(0, 0) = T{4}, last(1, 1) = T{9}, last(2, 2) = T{16};
    last(0, 1) = T{1}, last(1, 0) = T{1};
    return out;
}

/// ``left * diag(middle) * right^H`` for an n by n product, element by element.
template <typename Left, typename Middle, typename Right>
auto product(Left const &left, Middle const &middle, Right const &right, int i, int j, int n) {
    auto sum = left(i, 0) * middle(0) * right(j, 0);
    for (int k = 1; k < n; k++) {
        sum += left(i, k) * middle(k) * right(j, k);
    }
    return sum;
}

template <typename A, typename B>
concept DotTakes = requires(double *r, A const &a, B const &b) { cg::dot(r, a, b); };
template <typename A>
concept NormTakes = requires(double *r, A const &a) { cg::norm(r, linear_algebra::Norm::FROBENIUS, a); };
template <typename A>
concept DetTakes = requires(A const &a) { cg::det(a); };

// An element type the library has no kernel for is refused by the compiler, not by the linker.
static_assert(DotTakes<Tensor<double, 2>, Tensor<double, 2>>);
static_assert(!DotTakes<Tensor<long double, 2>, Tensor<long double, 2>>);
static_assert(NormTakes<Tensor<double, 2>> && !NormTakes<Tensor<int, 2>>);
static_assert(DetTakes<Tensor<double, 2>> && !DetTakes<Tensor<long double, 2>>);

} // namespace

TEST_CASE("dot of two element types is summed in the wider one", "[ComputeGraph][returning-forms]") {
    check_mixed_dot<float, double>();
    check_mixed_dot<double, float>();
    check_mixed_dot<float, std::complex<float>>();
    check_mixed_dot<std::complex<float>, float>();
    check_mixed_dot<double, std::complex<double>>();
    check_mixed_dot<std::complex<double>, double>();
}

TEMPLATE_TEST_CASE("dot of tiled tensors sums the tiles both store", "[ComputeGraph][returning-forms]", float, double, std::complex<float>,
                   std::complex<double>) {
    using T = TestType;
    using R = RemoveComplexT<T>;
    // Grids longer in one axis than the other, both ways round, so a mistaken tile index cannot go unseen.
    auto const [rows, cols] = GENERATE(std::pair{std::vector<int>{2, 1}, std::vector<int>{1, 0, 3}},
                                       std::pair{std::vector<int>{1, 0, 3}, std::vector<int>{2, 1}});
    TiledTensor<T, 2> a("a", rows, cols), b("b", rows, cols);
    int               value = 0;
    double            expected{0};
    for (int i = 0; i < static_cast<int>(rows.size()); i++) {
        for (int j = 0; j < static_cast<int>(cols.size()); j++) {
            bool const in_a = i + j != 1, in_b = i + j != 0;
            for (int p = 0; p < rows[i]; p++) {
                for (int q = 0; q < cols[j]; q++) {
                    ++value;
                    if (in_a) {
                        a.tile(i, j)(p, q) = static_cast<T>(static_cast<R>(value));
                    }
                    if (in_b) {
                        b.tile(i, j)(p, q) = static_cast<T>(static_cast<R>(2 * value));
                    }
                    expected += in_a && in_b ? 2.0 * value * value : 0.0;
                }
            }
        }
    }
    REQUIRE(expected > 0);
    CHECK(cg::dot(a, b) == T{static_cast<R>(expected)});

    TiledTensor<T, 2> const other("other", rows, std::vector<int>{4});
    CHECK_THROWS_AS(cg::dot(a, other), TensorCompatError);
}

TEMPLATE_TEST_CASE("pow of a block-diagonal tiled matrix", "[ComputeGraph][returning-forms]", float, double, std::complex<float>,
                   std::complex<double>) {
    using T            = TestType;
    auto const a       = block_diagonal<T>();
    auto const root    = cg::pow(a, RemoveComplexT<T>{0.5});
    auto const rounded = 200 * std::numeric_limits<RemoveComplexT<T>>::epsilon();
    for (int i = 0; i < 6; i++) {
        for (int j = 0; j < 6; j++) {
            CAPTURE(i, j);
            T square{0};
            for (int k = 0; k < 6; k++) {
                square += T{root(i, k)} * T{root(k, j)};
            }
            CHECK(std::abs(square - T{a(i, j)}) <= rounded);
        }
    }
}

TEMPLATE_TEST_CASE("the returning syev on a dense and on a tiled matrix", "[ComputeGraph][returning-forms]", float, double) {
    using T            = TestType;
    auto const tiled   = block_diagonal<T>();
    auto const rounded = 200 * std::numeric_limits<T>::epsilon();

    Tensor<T, 2> dense("dense", 6, 6);
    for (int i = 0; i < 6; i++) {
        for (int j = 0; j < 6; j++) {
            dense(i, j) = tiled(i, j);
        }
    }
    auto const [dense_vectors, dense_values] = cg::syev(dense);
    auto const [tiled_vectors, tiled_values] = cg::syev(tiled);
    for (int i = 0; i < 6; i++) {
        for (int j = 0; j < 6; j++) {
            CAPTURE(i, j);
            CHECK(std::abs(product(dense_vectors, dense_values, dense_vectors, i, j, 6) - dense(i, j)) <= rounded);
            CHECK(std::abs(product(tiled_vectors, tiled_values, tiled_vectors, i, j, 6) - dense(i, j)) <= rounded);
        }
    }
    CHECK(dense(0, 0) == T{2}); // the operand is left as it was
}
