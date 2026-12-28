//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

// Every public function of the module, with each operand in turn having no elements to use. They read a deferred
// tensor through a pointer that is not one.

#include <Einsums/LinearAlgebra.hpp>
#include <Einsums/Tensor/RuntimeTensor.hpp>
#include <Einsums/TensorUtilities/CreateRandomTensor.hpp>
#include <Einsums/Testing/OperandStates.hpp>

#include <algorithm>
#include <complex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <Einsums/Testing.hpp>

using namespace einsums;
namespace la = einsums::linear_algebra;

namespace {

using Matrix = Tensor<double, 2>;
using Vector = Tensor<double, 1>;

Matrix matrix() {
    return create_random_tensor<double>("good", 3, 3);
}
Vector vector() {
    return create_random_tensor<double>("good", 3);
}

template <typename T, size_t Rank, typename F>
void refuses(char const *call, F &&f) {
    std::array<size_t, Rank> dims{};
    dims.fill(3);
    testing::for_each_state_without_elements<T, Rank>(dims, [&](std::string const &state, Tensor<T, Rank> &bad) {
        CAPTURE(call, state);
        CHECK_THROWS_AS(f(bad), std::logic_error);
    });
}

#define REFUSES_MATRIX(...) refuses<double, 2>(#__VA_ARGS__, [&](Matrix &bad) { (void)(__VA_ARGS__); })
#define REFUSES_VECTOR(...) refuses<double, 1>(#__VA_ARGS__, [&](Vector &bad) { (void)(__VA_ARGS__); })

} // namespace

TEST_CASE("scale refuses a tensor with no elements to use", "[linear_algebra][storage]") {
    REFUSES_MATRIX(la::scale(2.0, &bad));
    REFUSES_MATRIX(la::scale_row(0, 2.0, &bad));
    REFUSES_MATRIX(la::scale_column(0, 2.0, &bad));
}

TEST_CASE("products refuse a tensor with no elements to use", "[linear_algebra][storage]") {
    auto       M = matrix(), C = matrix();
    auto       v = vector(), y = vector();
    auto const C0 = C;
    auto const y0 = y;

    REFUSES_MATRIX(la::gemm<false, false>(1.0, bad, M, 0.5, &C));
    REFUSES_MATRIX(la::gemm<false, false>(1.0, M, bad, 0.5, &C));
    REFUSES_MATRIX(la::gemm<false, false>(1.0, M, M, 0.0, &bad));
    REFUSES_MATRIX(la::gemm('n', 't', 1.0, bad, M, 0.5, &C));
    REFUSES_MATRIX(la::gemm('n', 't', 1.0, M, M, 0.0, &bad));
    REFUSES_MATRIX(la::gemm<false, false>(1.0, bad, M));
    REFUSES_MATRIX(la::symm_gemm<false, false>(bad, M, &C));
    REFUSES_MATRIX(la::symm_gemm<false, false>(M, bad, &C));
    REFUSES_MATRIX(la::symm_gemm<false, false>(M, M, &bad));
    REFUSES_MATRIX(la::hermitian_symm_gemm<false, false>(bad, M, &C));
    REFUSES_MATRIX(la::gemv<false>(1.0, bad, v, 0.5, &y));
    REFUSES_VECTOR(la::gemv<false>(1.0, M, bad, 0.5, &y));
    REFUSES_VECTOR(la::gemv<false>(1.0, M, v, 0.0, &bad));
    REFUSES_MATRIX(la::gemv('n', 1.0, bad, v, 0.5, &y));
    REFUSES_MATRIX(la::ger(1.0, v, v, &bad));
    REFUSES_VECTOR(la::ger(1.0, bad, v, &C));
    REFUSES_VECTOR(la::ger(1.0, v, bad, &C));
    REFUSES_MATRIX(la::gerc(1.0, v, v, &bad));
    REFUSES_VECTOR(la::gerc(1.0, bad, v, &C));
    REFUSES_MATRIX(la::direct_product(1.0, bad, M, 0.5, &C));
    REFUSES_MATRIX(la::direct_product(1.0, M, bad, 0.5, &C));
    REFUSES_MATRIX(la::direct_product(1.0, M, M, 0.0, &bad));
    REFUSES_MATRIX(la::direct_division(1.0, bad, M, 0.5, &C));
    REFUSES_MATRIX(la::direct_division(1.0, M, M, 0.0, &bad));

    // A refused call leaves its other operands alone.
    CHECK(std::equal(C.data(), C.data() + C.size(), C0.data()));
    CHECK(std::equal(y.data(), y.data() + y.size(), y0.data()));
}

TEST_CASE("sums and norms refuse a tensor with no elements to use", "[linear_algebra][storage]") {
    auto   M = matrix(), C = matrix();
    double scale = 1.0, sumsq = 0.0;

    REFUSES_MATRIX(la::axpy(1.0, bad, &C));
    REFUSES_MATRIX(la::axpy(1.0, M, &bad));
    REFUSES_MATRIX(la::axpby(1.0, bad, 0.5, &C));
    REFUSES_MATRIX(la::axpby(1.0, M, 0.0, &bad));
    REFUSES_MATRIX(la::dot(bad, M));
    REFUSES_MATRIX(la::dot(M, bad));
    REFUSES_MATRIX(la::dot(M, M, bad));
    REFUSES_MATRIX(la::true_dot(bad, M));
    REFUSES_MATRIX(la::norm(la::Norm::FROBENIUS, bad));
    REFUSES_VECTOR(la::vec_norm(bad));
    // This one was noexcept, so throwing from it would have ended the program.
    REFUSES_MATRIX(la::sum_square(bad, &scale, &sumsq));
    CHECK(scale == 1.0);
    CHECK(sumsq == 0.0);
}

TEST_CASE("decompositions and solvers refuse a tensor with no elements to use", "[linear_algebra][storage]") {
    using Complex               = std::complex<double>;
    auto                      M = matrix();
    auto                      w = vector();
    std::vector<blas::int_t>  pivot(3, 1);
    Tensor<Complex, 1>        cw("cw", 3);
    Tensor<Complex, 2>        cm         = create_random_tensor<Complex>("cm", 3, 3);
    Tensor<Complex, 2> *const no_vectors = nullptr;

    REFUSES_MATRIX(la::syev(&bad, &w));
    REFUSES_VECTOR(la::syev(&M, &bad));
    REFUSES_MATRIX(la::syev(bad));
    REFUSES_MATRIX(la::geev(&bad, &cw, no_vectors, no_vectors));
    refuses<Complex, 1>("geev W", [&](auto &bad) { la::geev(&M, &bad, no_vectors, no_vectors); });
    refuses<Complex, 2>("geev left", [&](auto &bad) { la::geev(&M, &cw, &bad, nullptr); });
    refuses<Complex, 2>("geev right", [&](auto &bad) { la::geev(&M, &cw, nullptr, &bad); });
    refuses<Complex, 2>("heev", [&](auto &bad) { la::heev(&bad, &w); });
    refuses<double, 1>("heev W", [&](auto &bad) { la::heev(&cm, &bad); });
    REFUSES_MATRIX(la::gesv(&bad, &M));
    REFUSES_MATRIX(la::gesv(&M, &bad));
    REFUSES_MATRIX(la::getrf(&bad, &pivot));
    REFUSES_MATRIX(la::getrs(bad, pivot, &M));
    REFUSES_MATRIX(la::getrs(M, pivot, &bad));
    REFUSES_MATRIX(la::getri(&bad, pivot));
    REFUSES_MATRIX(la::invert(&bad));
    REFUSES_MATRIX(la::pow(bad, 0.5));
    REFUSES_MATRIX(la::svd(bad));
    REFUSES_MATRIX(la::svd_nullspace(bad));
    REFUSES_MATRIX(la::svd_dd(bad));
    REFUSES_MATRIX(la::truncated_svd(bad, 1));
    REFUSES_MATRIX(la::truncated_syev(bad, 1));
    REFUSES_MATRIX(la::pseudoinverse(bad, 1e-10));
    REFUSES_MATRIX(la::solve_continuous_lyapunov(bad, M));
    REFUSES_MATRIX(la::solve_continuous_lyapunov(M, bad));
    REFUSES_MATRIX(la::qr(bad));
    REFUSES_MATRIX(la::det(bad));
}

TEST_CASE("the run-time rank forms refuse a tensor with no elements to use", "[linear_algebra][storage]") {
    RuntimeTensor<double> good("good", {3, 3}), out("out", {3, 3});
    good.set_all(1.0);
    out.set_all(2.0);
    RuntimeTensor<double>       deferred(RuntimeTensor<double>::DeferredAlloc{}, "deferred", std::vector<size_t>{3, 3});
    RuntimeTensor<double>       moved("moved", {3, 3});
    RuntimeTensor<double> const taken = std::move(moved);
    for (auto *bad : {&deferred, &moved}) { // NOLINT(bugprone-use-after-move): the state under test
        CAPTURE(bad == &deferred);
        CHECK_THROWS_AS((la::gemm<false, false>(1.0, *bad, good, 0.5, &out)), std::logic_error);
        CHECK_THROWS_AS((la::gemm<false, false>(1.0, good, good, 0.0, bad)), std::logic_error);
        CHECK_THROWS_AS(la::scale(2.0, bad), std::logic_error);
        CHECK_THROWS_AS(la::norm(la::Norm::FROBENIUS, *bad), std::logic_error);
        CHECK_THROWS_AS(la::invert(bad), std::logic_error);
    }
    CHECK(out(0, 0) == 2.0);
}

// Zero extents are valid operands and must not be taken for a missing tensor.
TEST_CASE("an empty tensor is not one without storage", "[linear_algebra][storage]") {
    Matrix A("A", 3, 0), B("B", 0, 3), E("E", 0, 0);
    auto   C = matrix();
    la::gemm<false, false>(1.0, A, B, 0.0, &C);
    CHECK(la::norm(la::Norm::FROBENIUS, C) == 0.0);
    CHECK_NOTHROW(la::scale(2.0, &A));
    CHECK(la::dot(E, E) == 0.0);
    RuntimeTensor<double> none("none", {0, 3});
    CHECK_NOTHROW(la::scale(2.0, &none));
}

// BLAS forbids an output that overlaps an input, and returned wrong numbers for one.
TEST_CASE("An output that is also an input", "[linear-algebra]") {
    Matrix       a = matrix(), other = matrix();
    Vector       x        = vector();
    Matrix const a_before = a;
    Vector const x_before = x;

    CHECK_THROWS_AS(la::gemm('n', 'n', 1.0, a, other, 0.0, &a), std::invalid_argument);
    CHECK_THROWS_AS(la::gemm('n', 't', 1.0, other, a, 0.5, &a), std::invalid_argument);
    CHECK_THROWS_AS(la::gemv('n', 1.0, a, x, 0.0, &x), std::invalid_argument);
    // ger takes two vectors of one type.
    auto const column = a(All, 1), apart = other(All, 1);
    CHECK_THROWS_AS(la::ger(1.0, column, apart, &a), std::invalid_argument);
    CHECK_THROWS_AS(la::ger(1.0, apart, column, &a), std::invalid_argument);
    CHECK_THROWS_AS((la::symm_gemm<false, false>(a, other, &a)), std::invalid_argument);
    CHECK_THROWS_AS((la::symm_gemm<false, false>(other, a, &a)), std::invalid_argument);
    CHECK_THROWS_AS((la::hermitian_symm_gemm<false, false>(other, a, &a)), std::invalid_argument);
    CHECK(std::equal(a.data(), a.data() + a.size(), a_before.data()));
    CHECK(std::equal(x.data(), x.data() + x.size(), x_before.data()));
}
