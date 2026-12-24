//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#include <Einsums/Tensor/FunctionTensor.hpp>
#include <Einsums/TensorAlgebra/TensorAlgebra.hpp>

#include <Einsums/Testing.hpp>

double prod(std::array<ptrdiff_t, 2> const &vals) {
    return (vals[0] + 1) * (vals[1] + 1);
}

TEST_CASE("Function Tensor") {
    auto A = einsums::FuncPointerTensor<double, 2>("A", prod, 10, 10);

    for (int i = 0; i < 10; i++) {
        for (int j = 0; j < 10; j++) {
            CHECK_THAT(A(i, j), Catch::Matchers::WithinAbs((i + 1) * (j + 1), 1e-7));
        }
    }

    auto B = A(einsums::All, einsums::Range{5, 10});

    for (int i = 0; i < 10; i++) {
        for (int j = 0; j < 5; j++) {
            CHECK_THAT(B(i, j), Catch::Matchers::WithinAbs(A(i, j + 5), 1e-7));
        }
    }
}

TEST_CASE("Function Tensor Mixed Einsum") {
    using namespace einsums;
    using namespace einsums::tensor_algebra;
    auto A = einsums::FuncPointerTensor<double, 2>("A", prod, 10, 10);
    auto B = einsums::create_random_tensor("A", 10, 10);

    auto C = einsums::Tensor<double, 2>("C", 10, 10);

    REQUIRE_NOTHROW(einsum(Indices{index::i, index::j}, &C, Indices{index::i, index::j}, A, Indices{index::i, index::j}, B));

    for (int i = 0; i < 10; i++) {
        for (int j = 0; j < 10; j++) {
            REQUIRE_THAT(C(i, j), Catch::Matchers::WithinAbs(prod({i, j}) * B(i, j), 1e-10));
        }
    }
}

namespace {
double digits(std::array<std::ptrdiff_t, 3> const &index) {
    return 100.0 * index[0] + 10.0 * index[1] + index[2];
}
} // namespace

// An axis fixed after the view's last free one was never filled in, so the function was called with whatever
// was on the stack.
TEST_CASE("Function tensor views fix any axis") {
    using namespace einsums;
    auto const f = FuncPointerTensor<double, 3>("f", digits, 4, 4, 4);

    auto const first = f(All, 2, 3), middle = f(1, All, 3), last = f(1, 2, All);
    for (int i = 0; i < 4; i++) {
        CHECK(first(i) == 100 * i + 23);
        CHECK(middle(i) == 103 + 10 * i);
        CHECK(last(i) == 120 + i);
        CHECK(first(i - 4) == first(i));
    }

    auto const ranged = f(Range{1, 3}, -1, Range{2, 4});
    CHECK(ranged(0, 0) == 132);
    CHECK(ranged(1, 1) == 233);

    CHECK_THROWS_AS(first(4), std::out_of_range);
    CHECK_THROWS_AS(first(-5), std::out_of_range);
    CHECK_THROWS_AS(f(All, 4, 0), std::out_of_range);
    CHECK_THROWS_AS(f(All, -5, 0), std::out_of_range);
    CHECK_THROWS_AS(f(4, 0, 0), std::out_of_range);
}
