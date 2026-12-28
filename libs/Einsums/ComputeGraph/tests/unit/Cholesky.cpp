//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

// posv, potrf, potrs and trtrs. Every solution is checked by multiplying it back into the matrix as it
// was before the call, which shares no code with LAPACK or with the graph.

#include <Einsums/ComputeGraph.hpp>
#include <Einsums/ComputeGraph/GraphIR.hpp>
#include <Einsums/LinearAlgebra.hpp>
#include <Einsums/Tensor/Tensor.hpp>
#include <Einsums/TensorUtilities/CreateRandomTensor.hpp>
#include <Einsums/TensorUtilities/CreateZeroTensor.hpp>

#include <array>
#include <cmath>
#include <complex>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include <Einsums/Testing.hpp>

using namespace einsums;
namespace cg = einsums::compute_graph;
using linear_algebra::Transpose;

namespace {

constexpr size_t N = 5;

template <typename T>
T conjugated(T value) {
    if constexpr (IsComplexV<T>) {
        return std::conj(value);
    } else {
        return value;
    }
}

/// Within 1000 epsilon of @p want: a solve's roundoff on these small well-conditioned systems.
template <typename T>
bool near(T got, T want) {
    return std::abs(got - want) <= 1000.0 * std::numeric_limits<RemoveComplexT<T>>::epsilon() * (1.0 + std::abs(want));
}

/// Element (i, j) of a Hermitian matrix with a dominant diagonal, so it is positive definite.
template <typename T>
T definite_element(size_t i, size_t j) {
    if (i == j) {
        return T{static_cast<RemoveComplexT<T>>(6 + i)};
    }
    double const scale = 1.0 / static_cast<double>(1 + i + j);
    return testing::prefactor<T>(scale, i > j ? 0.4 * scale : -0.4 * scale);
}

/// The matrix with 99 in its strict upper triangle, which a routine that reads only the lower one never sees.
template <typename T>
Tensor<T, 2> lower_only(std::string const &name) {
    auto out = create_zero_tensor<T>(name, N, N);
    for (size_t i = 0; i < N; ++i) {
        for (size_t j = 0; j < N; ++j) {
            out(i, j) = i >= j ? definite_element<T>(i, j) : T{99};
        }
    }
    return out;
}

/// Whether A X = B for the definite matrix, column by column.
template <typename T, typename X, typename B>
void check_solution(X const &x, B const &b, size_t columns) {
    for (size_t j = 0; j < columns; ++j) {
        for (size_t i = 0; i < N; ++i) {
            T product{0};
            for (size_t k = 0; k < N; ++k) {
                product += definite_element<T>(i, k) * x(k, j);
            }
            CHECK(near<T>(product, b(i, j)));
        }
    }
}

/// A symmetric matrix whose leading minor of order three is the first that is not positive.
Tensor<double, 2> indefinite(std::string const &name) {
    auto out = create_zero_tensor<double>(name, N, N);
    for (size_t i = 0; i < N; ++i) {
        out(i, i) = i == 2 ? -1.0 : 2.0;
    }
    return out;
}

} // namespace

TEMPLATE_LIST_TEST_CASE("Cholesky - potrf leaves the factor itself", "[ComputeGraph][Cholesky]", testing::AllScalarTypes) {
    using T = TestType;

    auto       A        = lower_only<T>("A");
    bool const captured = GENERATE(false, true);
    if (captured) {
        cg::Graph graph("potrf");
        {
            cg::CaptureGuard const guard(graph);
            REQUIRE(cg::potrf(&A) == 0);
        }
        graph.execute();
    } else {
        REQUIRE(cg::potrf(&A) == 0);
    }

    for (size_t i = 0; i < N; ++i) {
        for (size_t j = 0; j < N; ++j) {
            if (j > i) {
                CHECK(A(i, j) == T{0});
            }
            T product{0};
            for (size_t k = 0; k < N; ++k) {
                product += A(i, k) * conjugated(A(j, k));
            }
            CHECK(near<T>(product, definite_element<T>(i, j)));
        }
    }
}

TEMPLATE_LIST_TEST_CASE("Cholesky - posv and potrs solve, eagerly and captured", "[ComputeGraph][Cholesky]", testing::AllScalarTypes) {
    using T = TestType;

    auto       A  = lower_only<T>("A");
    auto       L  = lower_only<T>("L");
    auto       B  = create_random_tensor<T>("B", N, 3);
    auto       C  = create_random_tensor<T>("C", N, 2);
    auto const B0 = Tensor<T, 2>(B);
    auto const C0 = Tensor<T, 2>(C);

    auto const body = [&] {
        cg::posv(&A, &B);
        cg::potrf(&L);
        cg::potrs(L, &C);
    };
    if (GENERATE(false, true)) {
        cg::Graph graph("solves");
        {
            cg::CaptureGuard const guard(graph);
            body();
        }
        REQUIRE(graph.num_nodes() == 3);
        graph.execute();
    } else {
        body();
    }
    check_solution<T>(B, B0, 3);
    check_solution<T>(C, C0, 2);
}

TEMPLATE_LIST_TEST_CASE("Cholesky - a factor serves a replay with new right-hand sides", "[ComputeGraph][Cholesky]",
                        testing::AllScalarTypes) {
    using T = TestType;

    auto L = lower_only<T>("L");
    auto B = create_random_tensor<T>("B", N, 2);
    REQUIRE(cg::potrf(&L) == 0);

    cg::Graph graph("resolve");
    {
        cg::CaptureGuard const guard(graph);
        cg::potrs(L, &B);
    }
    for (int round = 0; round < 2; ++round) {
        // Copied in, not moved: the graph holds B's storage, and a move would give B another one.
        auto const B0 = create_random_tensor<T>("B", N, 2);
        B             = B0;
        graph.execute();
        check_solution<T>(B, B0, 2);
    }
}

TEMPLATE_LIST_TEST_CASE("Cholesky - trtrs honours the triangle, the transpose and the diagonal", "[ComputeGraph][Cholesky]",
                        testing::AllScalarTypes) {
    using T = TestType;

    bool const lower    = GENERATE(true, false);
    bool const unit     = GENERATE(true, false);
    auto const trans    = GENERATE(Transpose::N, Transpose::T, Transpose::C);
    bool const captured = GENERATE(true, false);

    // A full matrix, so that reading the wrong triangle or a unit diagonal changes the answer.
    auto A = create_random_tensor<T>("A", N, N);
    for (size_t i = 0; i < N; ++i) {
        A(i, i) = T{static_cast<RemoveComplexT<T>>(5 + i)};
    }
    auto       B  = create_random_tensor<T>("B", N, 2);
    auto const B0 = Tensor<T, 2>(B);

    if (captured) {
        cg::Graph graph("trtrs");
        {
            cg::CaptureGuard const guard(graph);
            cg::trtrs(A, &B, lower, trans, unit);
        }
        graph.execute();
    } else {
        cg::trtrs(A, &B, lower, trans, unit);
    }

    auto const element = [&](size_t i, size_t j) -> T {
        if (i == j) {
            return unit ? T{1} : A(i, i);
        }
        return (i > j) == lower ? A(i, j) : T{0};
    };
    for (size_t j = 0; j < 2; ++j) {
        for (size_t i = 0; i < N; ++i) {
            T product{0};
            for (size_t k = 0; k < N; ++k) {
                T const op = trans == Transpose::N ? element(i, k) : trans == Transpose::T ? element(k, i) : conjugated(element(k, i));
                product += op * B(k, j);
            }
            CHECK(near<T>(product, B0(i, j)));
        }
    }
}

TEMPLATE_LIST_TEST_CASE("Cholesky - operands LAPACK cannot address are solved in place", "[ComputeGraph][Cholesky]",
                        testing::AllScalarTypes) {
    // A row-major matrix, and a right-hand side that is a row of a column-major one: neither has adjacent
    // column elements. The other rows have to come back untouched.
    using T = TestType;

    RuntimeTensor<T> A("A", {N, N}, /*row_major=*/true);
    for (size_t i = 0; i < N; ++i) {
        for (size_t j = 0; j < N; ++j) {
            A(i, j) = i >= j ? definite_element<T>(i, j) : T{99};
        }
    }
    auto       M   = create_random_tensor<T>("M", 3, N);
    auto const M0  = Tensor<T, 2>(M);
    auto       row = M(1, All);

    SECTION("posv") {
        REQUIRE(cg::posv(&A, &row) == 0);
    }
    SECTION("potrf and potrs") {
        REQUIRE(cg::potrf(&A) == 0);
        REQUIRE(cg::potrs(A, &row) == 0);
    }
    SECTION("two triangular solves") {
        REQUIRE(cg::potrf(&A) == 0);
        cg::trtrs(A, &row);
        cg::trtrs(A, &row, true, Transpose::C);
    }

    for (size_t i = 0; i < N; ++i) {
        T product{0};
        for (size_t k = 0; k < N; ++k) {
            product += definite_element<T>(i, k) * M(1, k);
        }
        CHECK(near<T>(product, M0(1, i)));
        CHECK(M(0, i) == M0(0, i));
        CHECK(M(2, i) == M0(2, i));
    }
}

namespace {

/// How the elements of an operand lie: columns adjacent, rows adjacent, or neither.
enum class Layout { Column, Row, Gapped };

/// An n by m operand in one of the layouts, inside a buffer whose other elements must not change.
template <typename T>
struct Laid {
    size_t         rows, cols;
    Layout         layout;
    std::vector<T> buffer;

    Laid(size_t n, size_t m, Layout how) : rows(n), cols(m), layout(how), buffer(4 * (n + 1) * (m + 1), T{77}) {}

    [[nodiscard]] size_t                offset(size_t i, size_t j) const { return i * strides()[0] + j * strides()[1]; }
    [[nodiscard]] std::array<size_t, 2> strides() const {
        switch (layout) {
        case Layout::Column:
            return {1, rows + 1};
        case Layout::Row:
            return {cols + 1, 1};
        case Layout::Gapped:
            break;
        }
        return {2, 2 * (rows + 1)};
    }

    T               &operator()(size_t i, size_t j) { return buffer[offset(i, j)]; }
    T const         &operator()(size_t i, size_t j) const { return buffer[offset(i, j)]; }
    TensorView<T, 2> view() { return TensorView<T, 2>(buffer.data(), Dim<2>{rows, cols}, Stride<2>{strides()[0], strides()[1]}); }

    /// Whether every element that is not the operand's still holds its filler.
    [[nodiscard]] bool gaps_untouched() const {
        std::vector<bool> mine(buffer.size(), false);
        for (size_t i = 0; i < rows; ++i) {
            for (size_t j = 0; j < cols; ++j) {
                mine[offset(i, j)] = true;
            }
        }
        for (size_t k = 0; k < buffer.size(); ++k) {
            if (!mine[k] && buffer[k] != T{77}) {
                return false;
            }
        }
        return true;
    }
};

} // namespace

TEMPLATE_LIST_TEST_CASE("Cholesky - every pair of layouts solves the same system", "[ComputeGraph][Cholesky]", testing::AllScalarTypes) {
    // A row-major operand is handed to LAPACK where it lies, as the transposed problem. Each operand's
    // layout decides its own flag, and the conjugate transpose in mixed layouts has no flag at all.
    using T = TestType;

    auto const a_layout = GENERATE(Layout::Column, Layout::Row, Layout::Gapped);
    auto const b_layout = GENERATE(Layout::Column, Layout::Row, Layout::Gapped);

    SECTION("potrf and potrs") {
        Laid<T>    A(N, N, a_layout), B(N, 3, b_layout);
        auto const B0 = create_random_tensor<T>("B0", N, 3);
        for (size_t i = 0; i < N; ++i) {
            for (size_t j = 0; j < N; ++j) {
                A(i, j) = i >= j ? definite_element<T>(i, j) : T{99};
            }
            for (size_t j = 0; j < 3; ++j) {
                B(i, j) = B0(i, j);
            }
        }
        auto a = A.view(), b = B.view();
        REQUIRE(cg::potrf(&a) == 0);
        for (size_t i = 0; i < N; ++i) {
            for (size_t j = i + 1; j < N; ++j) {
                CHECK(A(i, j) == T{0});
            }
        }
        REQUIRE(cg::potrs(a, &b) == 0);
        check_solution<T>(B, B0, 3);
        CHECK(A.gaps_untouched());
        CHECK(B.gaps_untouched());
    }

    SECTION("trtrs") {
        bool const lower = GENERATE(true, false);
        bool const unit  = GENERATE(true, false);
        auto const trans = GENERATE(Transpose::N, Transpose::T, Transpose::C);

        Laid<T>    A(N, N, a_layout), B(N, 2, b_layout);
        auto const A0 = create_random_tensor<T>("A0", N, N);
        auto const B0 = create_random_tensor<T>("B0", N, 2);
        for (size_t i = 0; i < N; ++i) {
            for (size_t j = 0; j < N; ++j) {
                A(i, j) = i == j ? T{static_cast<RemoveComplexT<T>>(5 + i)} : A0(i, j);
            }
            for (size_t j = 0; j < 2; ++j) {
                B(i, j) = B0(i, j);
            }
        }
        auto a = A.view(), b = B.view();
        cg::trtrs(a, &b, lower, trans, unit);

        auto const element = [&](size_t i, size_t j) -> T {
            if (i == j) {
                return unit ? T{1} : A(i, i);
            }
            return (i > j) == lower ? A(i, j) : T{0};
        };
        for (size_t j = 0; j < 2; ++j) {
            for (size_t i = 0; i < N; ++i) {
                T product{0};
                for (size_t k = 0; k < N; ++k) {
                    T const op = trans == Transpose::N ? element(i, k) : trans == Transpose::T ? element(k, i) : conjugated(element(k, i));
                    product += op * B(k, j);
                }
                CHECK(near<T>(product, B0(i, j)));
            }
        }
        CHECK(A.gaps_untouched());
        CHECK(B.gaps_untouched());
    }
}

TEST_CASE("Cholesky - a row-major operand is not copied", "[ComputeGraph][Cholesky]") {
    // Copying it to columns and back cost more than the solve on the small fits of a local correlation method.
    Laid<double> column(N, 3, Layout::Column), row(N, 3, Layout::Row), gapped(N, 3, Layout::Gapped);
    auto         column_view = column.view(), row_view = row.view(), gapped_view = gapped.view();

    linear_algebra::detail::LapackOperand<double> const as_column(column_view.impl()), as_row(row_view.impl()), as_copy(gapped_view.impl());
    CHECK((as_column.data == column.buffer.data() && !as_column.transposed));
    CHECK((as_row.data == row.buffer.data() && as_row.transposed));
    CHECK((as_copy.data != gapped.buffer.data() && !as_copy.transposed));
}

TEST_CASE("Cholesky - a matrix that is not positive definite is reported", "[ComputeGraph][Cholesky]") {
    auto       A  = indefinite("metric");
    auto       B  = create_random_tensor<double>("B", N, 2);
    auto const B0 = Tensor<double, 2>(B);

    SECTION("potrf returns the order of the leading minor") {
        CHECK(cg::potrf(&A) == 3);
    }
    SECTION("posv throws, names the matrix and leaves the right-hand side alone") {
        CHECK_THROWS_WITH(cg::posv(&A, &B), Catch::Matchers::ContainsSubstring("'metric' is not positive definite"));
        for (size_t i = 0; i < N; ++i) {
            CHECK(B(i, 0) == B0(i, 0));
            CHECK(B(i, 1) == B0(i, 1));
        }
    }
    SECTION("a replay throws and names the matrix, for either") {
        cg::Graph graph("indefinite");
        {
            cg::CaptureGuard const guard(graph);
            if (GENERATE(true, false)) {
                cg::potrf(&A);
            } else {
                cg::posv(&A, &B);
            }
        }
        CHECK_THROWS_WITH(graph.execute(), Catch::Matchers::ContainsSubstring("'metric' is not positive definite"));
    }
}

TEST_CASE("Cholesky - a singular triangle is reported", "[ComputeGraph][Cholesky]") {
    auto A  = indefinite("triangle");
    A(3, 3) = 0.0;
    auto B  = create_random_tensor<double>("B", N, 1);

    CHECK_THROWS_WITH(cg::trtrs(A, &B), Catch::Matchers::ContainsSubstring("'triangle' is singular"));
    CHECK_NOTHROW(cg::trtrs(A, &B, true, Transpose::N, /*unit=*/true));

    cg::Graph graph("singular");
    {
        cg::CaptureGuard const guard(graph);
        cg::trtrs(A, &B);
    }
    CHECK_THROWS_WITH(graph.execute(), Catch::Matchers::ContainsSubstring("'triangle' is singular"));
}

TEST_CASE("Cholesky - a factor does not keep the symmetry its matrix declared", "[ComputeGraph][Cholesky]") {
    // An eager gemm hands an operand that declares a symmetry to symm, which reads one triangle and mirrors it.
    auto A = lower_only<double>("A");
    for (size_t i = 0; i < N; ++i) {
        for (size_t j = i + 1; j < N; ++j) {
            A(i, j) = A(j, i);
        }
    }
    A.set_symmetry(SymmetryDescriptor::symmetric_pair(0, 1));

    if (GENERATE(true, false)) {
        cg::Graph graph("factor");
        {
            cg::CaptureGuard const guard(graph);
            cg::potrf(&A);
        }
        graph.execute();
    } else {
        REQUIRE(cg::potrf(&A) == 0);
    }

    auto LLt = create_zero_tensor<double>("LLt", N, N);
    cg::gemm<false, true>(1.0, A, A, 0.0, &LLt);
    for (size_t i = 0; i < N; ++i) {
        for (size_t j = 0; j < N; ++j) {
            CHECK(near(LLt(i, j), definite_element<double>(i, j)));
        }
    }
}

TEST_CASE("Cholesky - empty systems are a quick return", "[ComputeGraph][Cholesky]") {
    auto E  = create_zero_tensor<double>("E", 0, 0);
    auto E2 = create_zero_tensor<double>("E2", 0, 0);
    auto Z  = create_zero_tensor<double>("Z", 0, 3);
    auto A  = lower_only<double>("A");
    auto W  = create_zero_tensor<double>("W", N, 0);

    CHECK(cg::potrf(&E) == 0);
    CHECK(cg::posv(&E2, &Z) == 0);
    CHECK(cg::potrs(E, &Z) == 0);
    CHECK(cg::trtrs(E, &Z) == 0);
    CHECK(cg::posv(&A, &W) == 0);
    CHECK(cg::potrs(A, &W) == 0);
    CHECK(cg::trtrs(A, &W) == 0);
}

TEST_CASE("Cholesky - operands that do not fit are refused", "[ComputeGraph][Cholesky]") {
    auto A    = lower_only<double>("A");
    auto wide = create_zero_tensor<double>("wide", N, N + 1);
    auto B    = create_zero_tensor<double>("B", N + 1, 2);

    CHECK_THROWS_AS(cg::potrf(&wide), TensorCompatError);
    CHECK_THROWS_AS(cg::posv(&A, &B), TensorCompatError);
    CHECK_THROWS_AS(cg::potrs(A, &B), TensorCompatError);
    CHECK_THROWS_AS(cg::trtrs(A, &B), TensorCompatError);
    CHECK_THROWS_AS(cg::trtrs(A, &A), std::invalid_argument);
}

TEMPLATE_LIST_TEST_CASE("Cholesky - a saved graph loads and solves the bound system", "[ComputeGraph][Cholesky][SaveLoad]",
                        testing::AllScalarTypes) {
    using T = TestType;

    RuntimeTensor<T> A(lower_only<T>("A")), L(lower_only<T>("L"));
    RuntimeTensor<T> B(create_random_tensor<T>("B", N, 2)), C(create_random_tensor<T>("C", N, 2)), D(create_random_tensor<T>("D", N, 2));
    RuntimeTensor<T> const B0(B), C0(C), D0(D);

    cg::Graph graph("saved");
    {
        cg::CaptureGuard const guard(graph);
        cg::posv(&A, &B);
        cg::potrf(&L);
        cg::potrs(L, &C);
        cg::trtrs(L, &D);
        cg::trtrs(L, &D, true, Transpose::C);
    }
    auto const text = cg::save_graph_string(graph);
    REQUIRE(text.has_value());
    auto loaded = cg::load_graph_string(*text);
    REQUIRE(loaded.has_value());

    loaded->bind("A", A, "B", B, "L", L, "C", C, "D", D);
    loaded->execute();
    check_solution<T>(B, B0, 2);
    check_solution<T>(C, C0, 2);
    check_solution<T>(D, D0, 2);
}
