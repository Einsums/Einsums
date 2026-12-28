//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

// Linear algebra on tiled tensors, each result against the same operation on the dense tensor of the same elements.

#include <Einsums/LinearAlgebra.hpp>
#include <Einsums/Tensor/Tensor.hpp>
#include <Einsums/Tensor/TiledTensor.hpp>
#include <Einsums/TensorUtilities/CreateRandomDefinite.hpp>
#include <Einsums/TensorUtilities/CreateRandomTensor.hpp>

#include <algorithm>
#include <array>
#include <complex>
#include <limits>
#include <stdexcept>
#include <vector>

#include <Einsums/Testing.hpp>

using namespace einsums;
namespace la = einsums::linear_algebra;

namespace {

/// One tile is empty, as a symmetry with no orbitals is.
std::vector<int> const kTiles{4, 0, 1, 2};
constexpr int          kSize = 7;

template <typename T>
RemoveComplexT<T> rounding() {
    return 2000 * std::numeric_limits<RemoveComplexT<T>>::epsilon();
}

/// Read through a const reference, since reading an element of any other tiled tensor stores its tile.
template <typename T, typename Got, typename Want>
void check_same(Got const &got, Want const &want, RemoveComplexT<T> margin) {
    for (int i = 0; i < kSize; i++) {
        for (int j = 0; j < kSize; j++) {
            CAPTURE(i, j);
            CHECK(std::abs(T{got(i, j)} - T{want(i, j)}) <= margin);
        }
    }
}

/// A positive definite matrix with the given diagonal tiles stored, and no others.
template <typename T>
TiledTensor<T, 2> block_diagonal(std::vector<int> const &stored) {
    TiledTensor<T, 2> out("A", kTiles);
    for (int const i : stored) {
        out.tile(i, i) = create_random_definite<T>("tile", kTiles[i], kTiles[i]);
    }
    return out;
}

template <typename T>
TiledTensor<T, 2> with_tiles(std::vector<std::array<int, 2>> const &stored) {
    TiledTensor<T, 2> out("A", kTiles);
    for (auto const &position : stored) {
        out.tile(position) = create_random_tensor<T>("tile", kTiles[position[0]], kTiles[position[1]]);
    }
    return out;
}

template <typename Matrix, typename Values>
void decompose(Matrix *matrix, Values *values) {
    if constexpr (IsComplexV<typename Matrix::ValueType>) {
        la::heev(matrix, values);
    } else {
        la::syev(matrix, values);
    }
}

} // namespace

TEMPLATE_TEST_CASE("a block diagonal tiled matrix is diagonalized tile by tile", "[linear-algebra][tiled]", float, double,
                   std::complex<float>, std::complex<double>) {
    using Real = RemoveComplexT<TestType>;
    // The second leaves a tile out, which is a tile of zeros.
    for (auto const &stored : {std::vector<int>{0, 2, 3}, std::vector<int>{0, 2}}) {
        CAPTURE(stored);
        auto const                start   = block_diagonal<TestType>(stored);
        auto                      vectors = start;
        Tensor<Real, 1>           values("w", kSize);
        Tensor<TestType, 2> const matrix = start;
        decompose(&vectors, &values);

        Tensor<TestType, 2> whole = start;
        Tensor<Real, 1>     want("w", kSize);
        decompose(&whole, &want);
        std::vector<Real> sorted;
        for (int i = 0; i < kSize; i++) {
            sorted.push_back(values(i));
        }
        std::sort(sorted.begin(), sorted.end());
        for (int i = 0; i < kSize; i++) {
            CHECK_THAT(sorted[i], Catch::Matchers::WithinAbs(want(i), rounding<TestType>() * std::max(Real{1}, want(kSize - 1))));
        }

        // A V = V w and V^H V = 1.
        Tensor<TestType, 2> const v = vectors;
        for (int i = 0; i < kSize; i++) {
            for (int j = 0; j < kSize; j++) {
                TestType left{0}, overlap{0};
                for (int k = 0; k < kSize; k++) {
                    left += matrix(i, k) * v(k, j);
                    if constexpr (IsComplexV<TestType>) {
                        overlap += std::conj(v(k, i)) * v(k, j);
                    } else {
                        overlap += v(k, i) * v(k, j);
                    }
                }
                CHECK(std::abs(left - v(i, j) * values(j)) <= rounding<TestType>() * std::max(Real{1}, want(kSize - 1)));
                CHECK(std::abs(overlap - TestType{i == j ? Real{1} : Real{0}}) <= rounding<TestType>());
            }
        }
    }
}

TEMPLATE_TEST_CASE("a tiled matrix power is the power of the whole matrix", "[linear-algebra][tiled]", float, double, std::complex<float>,
                   std::complex<double>) {
    using Real = RemoveComplexT<TestType>;
    for (auto const &stored : {std::vector<int>{0, 2, 3}, std::vector<int>{0, 2}, std::vector<int>{}}) {
        auto const                start = block_diagonal<TestType>(stored);
        Tensor<TestType, 2> const whole = start;
        for (Real const alpha : {Real(2), Real(1), Real(0.5), Real(0), Real(-0.5)}) {
            CAPTURE(stored, alpha);
            TiledTensor<TestType, 2> const got  = la::pow(start, alpha);
            Tensor<TestType, 2> const      want = la::pow(whole, alpha);
            Real                           size{1};
            for (int i = 0; i < kSize; i++) {
                size = std::max(size, std::abs(want(i, i)));
            }
            check_same<TestType>(got, want, rounding<TestType>() * size);
        }
    }

    // The cutoff is a fraction of the largest eigenvalue anywhere, so a tile of tiny ones is left out of an inverse
    // however alike they are. Taking each tile's own largest instead would invert it to something enormous.
    TiledTensor<TestType, 2> mixed("mixed", kTiles);
    for (int i = 0; i < 4; i++) {
        mixed(i, i) = TestType{1};
    }
    mixed(4, 4)                            = TestType{Real(1e-20)};
    TiledTensor<TestType, 2> const inverse = la::pow(mixed, Real(-1));
    CHECK(inverse(0, 0) == TestType{1});
    CHECK(inverse(4, 4) == TestType{0});
}

TEMPLATE_TEST_CASE("a tiled matrix that is not block diagonal is refused", "[linear-algebra][tiled]", double, std::complex<double>) {
    using Real = RemoveComplexT<TestType>;
    Tensor<Real, 1> values("w", kSize);

    auto coupled                     = block_diagonal<TestType>({0, 2, 3});
    coupled.tile(0, 3)               = create_random_tensor<TestType>("tile", 4, 2);
    Tensor<TestType, 2> const before = coupled;
    CHECK_THROWS_AS(decompose(&coupled, &values), TensorCompatError);
    CHECK_THROWS_AS(la::pow(coupled, Real(2)), TensorCompatError);
    check_same<TestType>(std::as_const(coupled), before, 0);

    // An off-diagonal tile with no elements couples nothing.
    auto fine = block_diagonal<TestType>({0, 2, 3});
    (void)fine.tile(0, 1);
    CHECK_NOTHROW(decompose(&fine, &values));

    TiledTensor<TestType, 2> uneven("uneven", std::vector<int>{4, 3}, std::vector<int>{3, 4});
    CHECK_THROWS_AS(decompose(&uneven, &values), DimensionError);
    CHECK_THROWS_AS(la::pow(uneven, Real(2)), DimensionError);

    Tensor<Real, 1> too_short("w", kSize - 1);
    auto            good = block_diagonal<TestType>({0, 2, 3});
    CHECK_THROWS_AS(decompose(&good, &too_short), DimensionError);
}

// The tiles are decomposed in a parallel loop, and an exception that leaves one ends the process.
TEST_CASE("an error in one tile of several can be caught", "[linear-algebra][tiled]") {
    std::array<int, 16> done{};
    CHECK_THROWS_WITH(la::detail::for_each_diagonal_tile(16,
                                                         [&](int i) {
                                                             if (i == 3 || i == 12) {
                                                                 throw std::runtime_error(i == 3 ? "three" : "twelve");
                                                             }
                                                             done[i] = 1;
                                                         }),
                      "three");
    CHECK(std::count(done.begin(), done.end(), 1) == 14);
}

TEMPLATE_TEST_CASE("tiled tensors with different tiles stored are added and multiplied", "[linear-algebra][tiled]", float, double,
                   std::complex<float>, std::complex<double>) {
    using Real = RemoveComplexT<TestType>;
    // Between them, a tile only in each, in every pair, and in all three.
    auto const x = with_tiles<TestType>({{0, 0}, {0, 2}, {2, 0}, {3, 3}});
    auto const y = with_tiles<TestType>({{0, 0}, {0, 2}, {3, 0}, {2, 2}});
    auto const z = with_tiles<TestType>({{0, 0}, {2, 0}, {3, 0}, {2, 3}});

    TestType const alpha{Real(2)};
    for (Real const beta : {Real(0), Real(1), Real(-0.5)}) {
        CAPTURE(beta);
        auto sum = z;
        la::axpby(alpha, x, TestType{beta}, &sum);
        auto product = z;
        la::direct_product(alpha, x, y, TestType{beta}, &product);
        for (int i = 0; i < kSize; i++) {
            for (int j = 0; j < kSize; j++) {
                CAPTURE(i, j);
                CHECK(std::abs(sum.at(i, j) - (alpha * x(i, j) + beta * z(i, j))) <= rounding<TestType>());
                // Where a factor had no tile, what was there kept its old value whatever beta was.
                CHECK(std::abs(product.at(i, j) - (alpha * x(i, j) * y(i, j) + beta * z(i, j))) <= rounding<TestType>());
            }
        }
    }

    auto added = z;
    la::axpy(alpha, x, &added);
    auto twice = x;
    la::axpby(alpha, twice, TestType{Real(3)}, &twice);
    for (int i = 0; i < kSize; i++) {
        for (int j = 0; j < kSize; j++) {
            CAPTURE(i, j);
            CHECK(std::abs(added.at(i, j) - (alpha * x(i, j) + z(i, j))) <= rounding<TestType>());
            CHECK(std::abs(twice.at(i, j) - Real(5) * x(i, j)) <= rounding<TestType>());
        }
    }

    // beta zero overwrites, even what is not a number.
    auto stale = z;
    stale.set_all_existing(TestType{std::numeric_limits<Real>::quiet_NaN()});
    auto stale_product = stale;
    la::axpby(alpha, x, TestType{0}, &stale);
    la::direct_product(alpha, x, y, TestType{0}, &stale_product);
    for (int i = 0; i < kSize; i++) {
        for (int j = 0; j < kSize; j++) {
            CAPTURE(i, j);
            CHECK(std::abs(stale.at(i, j) - alpha * x(i, j)) <= rounding<TestType>());
            CHECK(std::abs(stale_product.at(i, j) - alpha * x(i, j) * y(i, j)) <= rounding<TestType>());
        }
    }

    TiledTensor<TestType, 2> other("other", std::vector<int>{3, 4});
    CHECK_THROWS_AS(la::axpy(alpha, x, &other), TensorCompatError);
    CHECK_THROWS_AS(la::axpby(alpha, x, alpha, &other), TensorCompatError);
    CHECK_THROWS_AS(la::direct_product(alpha, x, y, alpha, &other), TensorCompatError);
}

// Neither could be compiled for any operands.
TEMPLATE_TEST_CASE("the outer product of tiled vectors is added to a tiled matrix", "[linear-algebra][tiled]", float, double,
                   std::complex<float>, std::complex<double>) {
    using Real = RemoveComplexT<TestType>;
    // Each vector leaves out a different tile, and the vectors are cut differently.
    std::vector<int> const   columns{3, 2, 2};
    TiledTensor<TestType, 1> x("x", kTiles), y("y", columns);
    x.tile(0) = create_random_tensor<TestType>("tile", 4);
    x.tile(3) = create_random_tensor<TestType>("tile", 2);
    y.tile(1) = create_random_tensor<TestType>("tile", 2);
    y.tile(2) = create_random_tensor<TestType>("tile", 2);

    // One tile that is added to, one that is not, and the rest made by the product.
    TiledTensor<TestType, 2> start("A", kTiles, columns);
    start.tile(0, 1) = create_random_tensor<TestType>("tile", 4, 2);
    start.tile(2, 0) = create_random_tensor<TestType>("tile", 1, 3);

    TestType alpha{Real(2)};
    if constexpr (IsComplexV<TestType>) {
        alpha = TestType{Real(2), Real(-1)};
    }
    auto plain = start, conjugated = start;
    la::ger(alpha, x, y, &plain);
    la::gerc(alpha, x, y, &conjugated);
    for (int i = 0; i < kSize; i++) {
        for (int j = 0; j < kSize; j++) {
            CAPTURE(i, j);
            TestType const right      = y.at(j);
            TestType       right_conj = right;
            if constexpr (IsComplexV<TestType>) {
                right_conj = std::conj(right);
            }
            CHECK(std::abs(plain.at(i, j) - (start.at(i, j) + alpha * x.at(i) * right)) <= rounding<TestType>());
            CHECK(std::abs(conjugated.at(i, j) - (start.at(i, j) + alpha * x.at(i) * right_conj)) <= rounding<TestType>());
        }
    }
    CHECK_FALSE(plain.has_tile(0, 0));
    CHECK_FALSE(plain.has_tile(2, 1));

    // Either side alone is enough to refuse, and so are as many tiles of other sizes.
    TiledTensor<TestType, 2> wrong_rows("A", std::vector<int>{4, 3}, columns), wrong_columns("A", kTiles, std::vector<int>{3, 4}),
        other_sizes("A", kTiles, std::vector<int>{2, 3, 2});
    for (auto *wrong : {&wrong_rows, &wrong_columns, &other_sizes}) {
        CHECK_THROWS_AS(la::ger(alpha, x, y, wrong), TensorCompatError);
        CHECK_THROWS_AS(la::gerc(alpha, x, y, wrong), TensorCompatError);
        CHECK(wrong->num_filled() == 0);
    }
}

// The walk over the grid once took the number of rows for the number of columns, so on any grid that was not
// square it read some tiles twice and others never. Every other grid in this file is square.
TEMPLATE_TEST_CASE("dot and true_dot on tile grids that are not square", "[linear-algebra][tiled]", float, double, std::complex<float>,
                   std::complex<double>) {
    using T                    = TestType;
    using R                    = RemoveComplexT<T>;
    auto const [rows, columns] = GENERATE(std::pair{std::vector<int>{2, 1}, std::vector<int>{1, 0, 3}},
                                          std::pair{std::vector<int>{1, 0, 3}, std::vector<int>{2, 1}});
    TiledTensor<T, 2> a("a", rows, columns), b("b", rows, columns);

    // Small whole numbers, so both sums are exact.
    T   plain{0}, conjugated{0};
    int value = 0;
    for (int i = 0; i < static_cast<int>(rows.size()); i++) {
        for (int j = 0; j < static_cast<int>(columns.size()); j++) {
            for (int p = 0; p < rows[i]; p++) {
                for (int q = 0; q < columns[j]; q++) {
                    ++value;
                    T x = static_cast<T>(static_cast<R>(value)), y = static_cast<T>(static_cast<R>(2 * value));
                    T x_conj = x;
                    if constexpr (IsComplexV<T>) {
                        x      = T{static_cast<R>(value), R{1}};
                        x_conj = T{static_cast<R>(value), R{-1}};
                        y      = T{R{3}, static_cast<R>(value)};
                    }
                    a.tile(i, j)(p, q) = x;
                    // One tile is left out of b, and contributes nothing.
                    if (i + j != 1) {
                        b.tile(i, j)(p, q) = y;
                        plain += x * y;
                        conjugated += x_conj * y;
                    }
                }
            }
        }
    }
    REQUIRE(plain != T{0});
    CHECK(la::dot(a, b) == plain);
    CHECK(la::true_dot(a, b) == conjugated);
}
