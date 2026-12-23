//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

// Element-wise formulas over several tensors. Expected values come from loops written out here with
// the standard library, which share nothing with the parser or the kernel. Each case runs eagerly and
// captured, and a captured graph replays twice.

#include <Einsums/ComputeGraph.hpp>
#include <Einsums/ComputeGraph/DestinationRead.hpp>
#include <Einsums/ComputeGraph/ElementExpr.hpp>
#include <Einsums/ComputeGraph/GraphIR.hpp>
#include <Einsums/Tensor/RuntimeTensor.hpp>
#include <Einsums/Tensor/Tensor.hpp>
#include <Einsums/TensorUtilities/CreateRandomTensor.hpp>
#include <Einsums/TensorUtilities/CreateZeroTensor.hpp>

#include <array>
#include <cmath>
#include <complex>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _OPENMP
#    include <omp.h>
#endif

#include <Einsums/Testing.hpp>

using namespace einsums;
namespace cg = einsums::compute_graph;
using Catch::Matchers::ContainsSubstring;

namespace {

template <typename T>
constexpr double tolerance() {
    return 64 * static_cast<double>(std::numeric_limits<RemoveComplexT<T>>::epsilon());
}

template <typename T>
void check_close(T got, T expected) {
    CHECK(static_cast<double>(std::abs(got - expected)) <= tolerance<T>() * (1.0 + static_cast<double>(std::abs(expected))));
}

/// Values of magnitude between 1 and 2, so no quotient or logarithm here is near a singular point.
template <typename T>
RuntimeTensor<T> values(std::string const &name, std::vector<size_t> const &dims, size_t seed) {
    RuntimeTensor<T> out(name, dims);
    for (size_t i = 0; i < out.size(); ++i) {
        double const x = 1.0 + static_cast<double>((i * 37 + seed * 11) % 101) / 101.0;
        if constexpr (IsComplexV<T>) {
            out.data()[i] = T(static_cast<RemoveComplexT<T>>(x), static_cast<RemoveComplexT<T>>(0.5 - x / 4));
        } else {
            out.data()[i] = static_cast<T>(x);
        }
    }
    return out;
}

/// Run @p body now, or capture it and replay the graph twice, optimized on request.
template <typename Body>
void run(int mode, Body &&body) {
    if (mode == 0) {
        body();
        return;
    }
    cg::Graph graph("elementwise");
    {
        cg::CaptureGuard const guard(graph);
        body();
    }
    REQUIRE(graph.num_nodes() == 1);
    CHECK(graph.nodes().front().kind == cg::OpKind::Elementwise);
    if (mode == 2) {
        graph.optimize();
    }
    graph.execute();
    graph.execute();
}

/// The value of a formula in x, y and s, for one element.
double scalar_value(std::string const &formula, double x = 0.0, double y = 0.0) {
    RuntimeTensor<double> X("X", std::vector<size_t>{1}), Y("Y", std::vector<size_t>{1}), out("out", std::vector<size_t>{1});
    X.data()[0] = x;
    Y.data()[0] = y;
    std::vector<cg::ElementwiseOperand<double>> operands;
    if (formula.find('x') != std::string::npos) {
        operands.emplace_back("x", X);
    }
    if (formula.find('y') != std::string::npos) {
        operands.emplace_back("y", Y);
    }
    cg::elementwise("i <- " + formula, &out, operands);
    return out.data()[0];
}

} // namespace

// ── The grammar ──────────────────────────────────────────────────────────────

TEST_CASE("ElementExpr - operators bind as in ordinary arithmetic", "[ComputeGraph][ElementExpr]") {
    CHECK(scalar_value("x + y * 2", 3, 5) == 13);
    CHECK(scalar_value("(x + y) * 2", 3, 5) == 16);
    CHECK(scalar_value("x - y - 1", 3, 5) == -3);
    CHECK(scalar_value("x / y / 2", 8, 2) == 2);
    CHECK(scalar_value("-x^2", 3) == -9);
    CHECK(scalar_value("(-x)^2", 3) == 9);
    CHECK(scalar_value("x^-1", 4) == 0.25);
    CHECK(scalar_value("2 * -x", 3) == -6);
    CHECK(scalar_value("x - -y", 3, 5) == 8);
    CHECK(scalar_value("x^2^3", 2) == 256);
    CHECK(std::abs(scalar_value("x^(4/3)", 8) - 16) < 1e-13);
    CHECK(scalar_value("1.5e1 + .5 + 2.", 0) == 17.5);
    CHECK(scalar_value("x + 1 < y * 2", 3, 2.5) == 1);
    // The arrow's characters again, as a comparison with a negative number.
    CHECK(scalar_value("x<-1", -2) == 1);
    CHECK(scalar_value("x<-1", 0) == 0);
    CHECK(scalar_value("x >= y", 2, 2) == 1);
    CHECK(scalar_value("x != y", 2, 2) == 0);
    CHECK(scalar_value("2^3 * 2 - 1") == 15);
    CHECK(scalar_value("x", 7) == 7);
    CHECK(scalar_value("clip_min(x, 1/2)", 0.25) == 0.5);
    CHECK(scalar_value("inv_sqrt_or_zero(x)", 4) == 0.5);
    CHECK(scalar_value("inv_sqrt_or_zero(x, 5)", 4) == 0);
}

TEST_CASE("ElementExpr - a malformed formula is refused with the column", "[ComputeGraph][ElementExpr]") {
    std::array<std::string, 2> const           tensors{"x", "y"};
    std::array<cg::ElementwiseScalar, 1> const scalars{{{"s", 2.0}}};
    auto const refusal = [&](std::string const &spec) { return [&, spec] { (void)cg::parse_elementwise(spec, tensors, scalars); }; };
    auto const check   = [&](std::string const &spec, std::string const &message) {
        INFO(spec);
        CHECK_THROWS_WITH(refusal(spec)(), ContainsSubstring(message));
    };
    check("x + y", "expected '<output indices> <- <formula>'");
    check("i <- ", "column 6: expected a value, found the end");
    check("i <- x + ", "found the end");
    check("i <- (x + y", "expected ')', found the end");
    check("i <- x y", "column 8: unexpected 'y'");
    check("i <- x ** 2", "a power is written '^'");
    check("i <- x ^ y", "column 10: an exponent must be a real constant");
    check("i <- x + z * y", "column 10: 'z' is not the name of an operand");
    check("i <- x[j] + y", "index 'j' is not one of the output's");
    check("i <- x[i + y", "expected ']'");
    check("i,i <- x + y", "output index 'i' appears more than once");
    check("i,,j <- x + y", "expected an index");
    check("i <- sinh(x) + y", "no function 'sinh'");
    check("i <- add(x, y)", "no function 'add'");
    check("i <- min(x)", "'min' takes 2 arguments, not 1");
    check("i <- exp(x, y)", "'exp' takes one value");
    check("i <- power(x)", "'power' takes a value and a constant");
    check("i <- power(x, y)", "must be a real constant");
    check("i <- x < y < s", "comparisons do not chain");
    check("i <- 1e999 * x * y", "out of range");
    check("i <- 2x + y", "unexpected 'x' after a number");
    check("i <- x + y", "the number 's' is not used");
    check("i <- s * x", "the tensor 'y' is not used");
    check("i <- " + std::string(5000, '(') + "x", "nested too deeply");

    std::array<std::string, 2> const twice{"x", "x"};
    CHECK_THROWS_WITH((void)cg::parse_elementwise("i <- x", twice, {}), ContainsSubstring("given twice"));
    std::array<std::string, 1> const spaced{"a b"};
    CHECK_THROWS_WITH((void)cg::parse_elementwise("i <- 1", spaced, {}), ContainsSubstring("not a name"));
}

TEST_CASE("ElementExpr - equal subexpressions are computed once", "[ComputeGraph][ElementExpr]") {
    std::array<std::string, 2> const tensors{"x", "y"};
    // x, y, x*y, its square, and the sum.
    CHECK(cg::parse_elementwise("i,j <- x*y + (x*y)^2", tensors, {}).expr.steps.size() == 5);
    // One tensor read with two index lists is two operands, and with one list twice is one.
    CHECK(cg::parse_elementwise("i,j <- x[i,j] - x[j,i] + x + y", tensors, {}).accesses.size() == 3);
}

// ── Values ───────────────────────────────────────────────────────────────────

TEMPLATE_LIST_TEST_CASE("ElementExpr - a formula with spread vectors matches a loop", "[ComputeGraph][ElementExpr]",
                        testing::AllScalarTypes) {
    using T        = TestType;
    int const mode = GENERATE(0, 1, 2);
    // 5005 elements: several blocks, none of whose edges falls on an axis boundary.
    std::vector<size_t> const dims{7, 5, 11, 13};
    auto const                g = values<T>("g", dims, 1);
    auto const       e = values<T>("e", {7}, 2), f = values<T>("f", {5}, 3), u = values<T>("u", {11}, 4), v = values<T>("v", {13}, 5);
    RuntimeTensor<T> t("t", dims);
    run(mode, [&] {
        cg::elementwise("i,j,a,b <- s * g / (e[i] + f[j] + u[a] + v[b]) + g^2", &t, {{"g", g}, {"e", e}, {"f", f}, {"u", u}, {"v", v}},
                        {{"s", 0.5}});
    });
    size_t at = 0;
    for (size_t b = 0; b < 13; ++b) {
        for (size_t a = 0; a < 11; ++a) {
            for (size_t j = 0; j < 5; ++j) {
                for (size_t i = 0; i < 7; ++i, ++at) {
                    T const x = g.data()[at];
                    check_close(t.data()[at], T{0.5} * x / (e.data()[i] + f.data()[j] + u.data()[a] + v.data()[b]) + x * x);
                }
            }
        }
    }
}

TEMPLATE_LIST_TEST_CASE("ElementExpr - views, transposes and diagonals are read by index", "[ComputeGraph][ElementExpr]",
                        testing::AllScalarTypes) {
    using T         = TestType;
    int const  mode = GENERATE(0, 1, 2);
    auto       A = create_random_tensor<T>("A", 40, 40), parent = create_random_tensor<T>("parent", 43, 45);
    auto const before = parent;
    auto       out    = parent(Range{2, 42}, Range{3, 43});
    run(mode, [&] { cg::elementwise("i,j <- A[i,j] - conj(A[j,i]) + A[i,i] * 2", &out, {{"A", A}}); });
    for (size_t j = 0; j < 45; ++j) {
        for (size_t i = 0; i < 43; ++i) {
            if (i < 2 || i >= 42 || j < 3 || j >= 43) {
                CHECK(parent(i, j) == before(i, j));
                continue;
            }
            T flipped = A(j - 3, i - 2);
            if constexpr (IsComplexV<T>) {
                flipped = std::conj(flipped);
            }
            check_close(T(parent(i, j)), A(i - 2, j - 3) - flipped + A(i - 2, i - 2) * T{2});
        }
    }
}

TEMPLATE_TEST_CASE("ElementExpr - conditions, extrema and NaN", "[ComputeGraph][ElementExpr]", float, double) {
    using T         = TestType;
    int const  mode = GENERATE(0, 1, 2);
    T const    nan  = std::numeric_limits<T>::quiet_NaN();
    auto const x    = [&] {
        RuntimeTensor<T>       t("x", std::vector<size_t>{5});
        std::array<T, 5> const v{T{-2}, T{-0.5}, T{0}, T{3}, nan};
        std::copy(v.begin(), v.end(), t.data());
        return t;
    }();
    RuntimeTensor<T> chosen("chosen", std::vector<size_t>{5}), bounded("bounded", std::vector<size_t>{5}),
        both("both", std::vector<size_t>{5});
    run(mode, [&] { cg::elementwise("i <- where(x > 0, log(x), -1)", &chosen, {{"x", x}}); });
    run(mode, [&] { cg::elementwise("i <- max(min(x, 1), -1)", &bounded, {{"x", x}}); });
    run(mode, [&] { cg::elementwise("i <- (x > -1) * (x < 1)", &both, {{"x", x}}); });

    std::array<T, 5> const expect_chosen{T{-1}, T{-1}, T{-1}, std::log(T{3}), T{-1}};
    std::array<T, 4> const expect_bounded{T{-1}, T{-0.5}, T{0}, T{1}};
    std::array<T, 5> const expect_both{T{0}, T{1}, T{1}, T{0}, T{0}};
    for (size_t i = 0; i < 5; ++i) {
        INFO(i);
        CHECK(chosen.data()[i] == expect_chosen[i]);
        CHECK(both.data()[i] == expect_both[i]);
        if (i < 4) {
            CHECK(bounded.data()[i] == expect_bounded[i]);
        }
    }
    CHECK(std::isnan(bounded.data()[4]));
}

TEST_CASE("ElementExpr - a complex number needs a complex output, and order needs a real one", "[ComputeGraph][ElementExpr]") {
    using C             = std::complex<double>;
    bool const captured = GENERATE(false, true);
    auto       X        = values<double>("X", {3}, 1);
    auto       Z        = values<C>("Z", {3}, 2);
    auto       phase    = Z;
    cg::elementwise("i <- exp(w * z)", &phase, {{"z", Z}}, {{"w", C{0.0, -1.0}}});
    for (size_t i = 0; i < 3; ++i) {
        check_close(phase.data()[i], std::exp(C{0.0, -1.0} * Z.data()[i]));
    }

    auto const refused = [&](auto &out, std::string const &spec, auto const &in, std::vector<cg::ElementwiseScalar> const &scalars) {
        INFO(spec);
        if (!captured) {
            CHECK_THROWS_AS(cg::elementwise(spec, &out, {{"x", in}}, scalars), std::invalid_argument);
            return;
        }
        cg::Graph graph("refused");
        {
            cg::CaptureGuard const guard(graph);
            CHECK_THROWS_AS(cg::elementwise(spec, &out, {{"x", in}}, scalars), std::invalid_argument);
        }
        CHECK(graph.num_nodes() == 0);
    };
    refused(X, "i <- w * x", X, {{"w", C{0.0, 1.0}}});
    for (auto const *spec : {"i <- x < 1", "i <- max(x, 1)", "i <- where(x, 1, 2)", "i <- abs(x)", "i <- erf(x)"}) {
        refused(Z, spec, Z, {});
    }
}

// ── Shapes and storage ───────────────────────────────────────────────────────

TEST_CASE("ElementExpr - the output may be read in place and not otherwise", "[ComputeGraph][ElementExpr]") {
    bool const captured = GENERATE(false, true);
    auto       A        = create_random_tensor<double>("A", 50, 50);
    auto const start    = A;
    auto       B        = create_random_tensor<double>("B", 50, 50);

    auto const update = [&] { cg::elementwise("i,j <- 0.5*a + b*a - 1", &A, {{"a", A}, {"b", B}}); };
    if (captured) {
        cg::Graph graph("in_place");
        {
            cg::CaptureGuard const guard(graph);
            update();
        }
        auto const &node = graph.nodes().front();
        CHECK(node.inputs.size() == 2);
        CHECK(cg::destination_operand_count(node) == 2);
        graph.execute();
    } else {
        update();
    }
    for (size_t j = 0; j < 50; ++j) {
        for (size_t i = 0; i < 50; ++i) {
            check_close(double(A(i, j)), 0.5 * start(i, j) + B(i, j) * start(i, j) - 1);
        }
    }

    CHECK_THROWS_WITH(cg::elementwise("i,j <- a[j,i]", &A, {{"a", A}}), ContainsSubstring("overlaps 'a'"));
    auto row = A(0, All);
    CHECK_THROWS_WITH(cg::elementwise("i,j <- r[j] + 1", &A, {{"r", row}}), ContainsSubstring("overlaps 'r'"));
}

TEST_CASE("ElementExpr - shapes are checked by name", "[ComputeGraph][ElementExpr]") {
    auto A = create_zero_tensor<double>("A", 3, 4), B = create_zero_tensor<double>("B", 4, 3);
    auto v = create_zero_tensor<double>("v", 3);
    CHECK_THROWS_AS(cg::elementwise("i,j <- b", &A, {{"b", B}}), DimensionError);
    CHECK_NOTHROW(cg::elementwise("i,j <- b[j,i]", &A, {{"b", B}}));
    CHECK_THROWS_AS(cg::elementwise("i,j <- v[j]", &A, {{"v", v}}), DimensionError);
    CHECK_THROWS_AS(cg::elementwise("i,j <- v", &A, {{"v", v}}), RankError);
    CHECK_THROWS_WITH(cg::elementwise("i,j <- v", &A, {{"v", v}}), ContainsSubstring("'v' has rank 1") && ContainsSubstring("e[i]"));
    CHECK_THROWS_AS(cg::elementwise("i <- 1", &A, {}), RankError);
}

TEST_CASE("ElementExpr - rank zero and zero extents", "[ComputeGraph][ElementExpr]") {
    int const             mode = GENERATE(0, 1);
    RuntimeTensor<double> scale("scale", std::vector<size_t>{}), total("total", std::vector<size_t>{});
    scale.data()[0] = 3.0;
    auto x          = values<double>("x", {4}, 1);
    auto y          = x;
    run(mode, [&] { cg::elementwise("i <- k[] * x", &y, {{"k", scale}, {"x", x}}); });
    for (size_t i = 0; i < 4; ++i) {
        CHECK(y.data()[i] == 3.0 * x.data()[i]);
    }
    run(mode, [&] { cg::elementwise(" <- k + 1", &total, {{"k", scale}}); });
    CHECK(total.data()[0] == 4.0);

    RuntimeTensor<double> none("none", std::vector<size_t>{0, 3}), empty("empty", std::vector<size_t>{0, 3});
    CHECK_NOTHROW(run(mode, [&] { cg::elementwise("i,j <- 1 / x", &none, {{"x", empty}}); }));
}

TEST_CASE("ElementExpr - a rank-0 operand is read again by each replay", "[ComputeGraph][ElementExpr]") {
    RuntimeTensor<double> k("k", std::vector<size_t>{});
    auto                  x = values<double>("x", {4}, 1);
    auto                  y = x;
    cg::Graph             graph("live_number");
    {
        cg::CaptureGuard const guard(graph);
        cg::elementwise("i <- k[] * x", &y, {{"k", k}, {"x", x}});
    }
    for (double const value : {2.0, -5.0}) {
        k.data()[0] = value;
        graph.execute();
        for (size_t i = 0; i < 4; ++i) {
            CHECK(y.data()[i] == value * x.data()[i]);
        }
    }
}

// ── Threads and registered kernels ───────────────────────────────────────────

TEST_CASE("ElementExpr - the result does not depend on the thread count", "[ComputeGraph][ElementExpr]") {
#ifdef _OPENMP
    std::vector<size_t> const dims{211, 197, 7};
    auto const                x = values<double>("x", dims, 1);
    auto const                e = values<double>("e", {197}, 2);
    RuntimeTensor<double>     one("one", dims), many("many", dims);
    auto const                compute = [&](RuntimeTensor<double> &out) {
        cg::elementwise("i,j,k <- sin(x) / e[j] + x*x*e[j]", &out, {{"x", x}, {"e", e}});
    };
    int const threads = omp_get_max_threads();
    omp_set_num_threads(1);
    compute(one);
    omp_set_num_threads(4);
    compute(many);
    omp_set_num_threads(threads);
    CHECK(std::memcmp(one.data(), many.data(), one.size() * sizeof(double)) == 0);
#endif
}

TEST_CASE("ElementExpr - a registered kernel is callable, and its exception reaches the caller", "[ComputeGraph][ElementExpr]") {
    cg::element_ops::register_op(
        "test_cube_or_throw",
        []<std::floating_point T>(T x) {
            if (x < T{0}) {
                throw std::domain_error("negative");
            }
            return x * x * x;
        },
        cg::element_ops::ElementOpSignature{.domain = cg::element_ops::ElementOpDomain::RealOnly});
    auto x = values<double>("x", {200, 300}, 1);
    auto y = x;
    cg::elementwise("i,j <- 2 * test_cube_or_throw(x)", &y, {{"x", x}});
    double const v = x.data()[59999];
    check_close(y.data()[59999], 2 * v * v * v);

    x.data()[59999] = -1.0;
    CHECK_THROWS_AS(cg::elementwise("i,j <- 2 * test_cube_or_throw(x)", &y, {{"x", x}}), std::domain_error);
    CHECK_THROWS_AS(cg::element_transform(&x, "test_cube_or_throw"), std::domain_error);
}

TEMPLATE_LIST_TEST_CASE("ElementExpr - a named element_transform covers a large strided view", "[ComputeGraph][ElementExpr]",
                        testing::AllScalarTypes) {
    using T           = TestType;
    auto       parent = create_random_tensor<T>("parent", 260, 250);
    auto const before = parent;
    auto       block  = parent(Range{1, 259}, Range{0, 250});
    cg::element_transform(&block, "square");
    for (size_t j = 0; j < 250; ++j) {
        for (size_t i = 0; i < 260; ++i) {
            T const x = before(i, j);
            check_close(T(parent(i, j)), i == 0 || i == 259 ? x : x * x);
        }
    }
}
