//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

// The iterative solve node. The operator is a dense matrix the test builds from known eigenvalues, or
// one LAPACK diagonalizes, so nothing expected comes from the solver itself.

#include <Einsums/ComputeGraph.hpp>
#include <Einsums/ComputeGraph/Detail/BackedWrites.hpp>
#include <Einsums/ComputeGraph/ExecutorBuilder.hpp>
#include <Einsums/ComputeGraph/Passes/LoopInvariantHoisting.hpp>
#include <Einsums/ComputeGraph/Solve.hpp>
#include <Einsums/Tensor/RuntimeTensor.hpp>

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include <Einsums/Testing.hpp>

using namespace einsums;
namespace cg = einsums::compute_graph;
using Catch::Matchers::ContainsSubstring;

namespace {

template <typename T>
using Real = RemoveComplexT<T>;

template <typename T>
RuntimeTensor<T> zeros(std::string const &name, std::vector<size_t> const &dims) {
    RuntimeTensor<T> out(name, dims);
    std::fill_n(out.data(), out.size(), T{0});
    return out;
}

template <typename T>
T conj_of(T x) {
    if constexpr (IsComplexV<T>) {
        return std::conj(x);
    } else {
        return x;
    }
}

/// A Hermitian matrix with a dominant, spread diagonal and small random couplings.
template <typename T>
RuntimeTensor<T> hermitian(size_t n, double coupling, unsigned seed) {
    std::mt19937                           engine(seed);
    std::uniform_real_distribution<double> uniform(-1.0, 1.0);
    auto                                   a = zeros<T>("A", {n, n});
    for (size_t j = 0; j < n; ++j) {
        a.data()[j + j * n] = static_cast<Real<T>>(static_cast<double>(j) * 0.3 + uniform(engine));
        for (size_t i = 0; i < j; ++i) {
            T x;
            if constexpr (IsComplexV<T>) {
                double const re = uniform(engine);
                x               = T{static_cast<Real<T>>(coupling * re), static_cast<Real<T>>(coupling * uniform(engine))};
            } else {
                x = static_cast<T>(coupling * uniform(engine));
            }
            a.data()[i + j * n] = x;
            a.data()[j + i * n] = conj_of(x);
        }
    }
    return a;
}

template <typename T>
RuntimeTensor<Real<T>> diagonal_of(RuntimeTensor<T> const &a) {
    size_t const n = a.dim(0);
    auto         d = zeros<Real<T>>("d", {n});
    for (size_t i = 0; i < n; ++i) {
        d.data()[i] = std::real(a.data()[i + i * n]);
    }
    return d;
}

template <typename T>
std::vector<double> exact(RuntimeTensor<T> const &a) {
    auto copy = a;
    auto w    = zeros<Real<T>>("w", {a.dim(0)});
    linear_algebra::detail::syev<true>(&copy.impl(), &w.impl());
    return {w.data(), w.data() + w.size()};
}

/// The largest element of A X - X w, and of X^H X - 1.
template <typename T>
double defect(RuntimeTensor<T> const &a, RuntimeTensor<T> const &x, RuntimeTensor<Real<T>> const &w) {
    size_t const n = a.dim(0), k = w.dim(0);
    double       worst = 0.0;
    for (size_t j = 0; j < k; ++j) {
        for (size_t i = 0; i < n; ++i) {
            T sum = -x.data()[i + j * n] * w.data()[j];
            for (size_t l = 0; l < n; ++l) {
                sum += a.data()[i + l * n] * x.data()[l + j * n];
            }
            worst = std::max(worst, static_cast<double>(std::abs(sum)));
        }
        for (size_t i = 0; i < k; ++i) {
            T sum = i == j ? T{-1} : T{0};
            for (size_t l = 0; l < n; ++l) {
                sum += conj_of(x.data()[l + i * n]) * x.data()[l + j * n];
            }
            worst = std::max(worst, static_cast<double>(std::abs(sum)));
        }
    }
    return worst;
}

/// A solve for the lowest roots of a dense matrix, with every tensor it needs. @p block 0 leaves the
/// trial tensors without an axis for several vectors.
template <typename T>
struct Dense {
    RuntimeTensor<T>       a;
    RuntimeTensor<Real<T>> d, w;
    RuntimeTensor<T>       r, s, x;
    cg::Graph              graph{"davidson"};
    cg::IterativeSolve     solve;

    static std::vector<size_t> shape(size_t n, size_t block) { return block == 0 ? std::vector<size_t>{n} : std::vector<size_t>{n, block}; }

    Dense(RuntimeTensor<T> matrix, size_t roots, size_t block = 0, cg::DavidsonOptions options = {}, bool diagonal = true)
        : a(std::move(matrix)), d(diagonal_of(a)), w(zeros<Real<T>>("w", {roots})), r(zeros<T>("r", shape(a.dim(0), block))),
          s(zeros<T>("s", shape(a.dim(0), block))), x(zeros<T>("x", {a.dim(0), roots})),
          solve(cg::add_davidson(graph, "roots",
                                 {.trials   = {r},
                                  .images   = {s},
                                  .values   = w,
                                  .vectors  = {x},
                                  .diagonal = diagonal ? std::vector<cg::SolveTensor>{d} : std::vector<cg::SolveTensor>{}},
                                 options)) {
        cg::CaptureGuard const guard(solve.body());
        if (block == 0) {
            cg::einsum("i <- i,j ; j", &s, a, r);
        } else {
            cg::einsum("i,b <- i,j ; j,b", &s, a, r);
        }
    }
};

template <typename T>
double reachable() {
    return std::is_same_v<Real<T>, float> ? 2e-4 : 1e-8;
}

} // namespace

TEMPLATE_LIST_TEST_CASE("Solve - Davidson finds the lowest eigenpairs", "[ComputeGraph][Solve]", testing::AllScalarTypes) {
    using T               = TestType;
    size_t const block    = GENERATE(0, 1, 3);
    size_t const roots    = GENERATE(1, 4);
    bool const   optimize = GENERATE(false, true);
    double const goal     = reachable<T>();
    Dense<T>     p(hermitian<T>(120, 0.05, 7), roots, block, {.tolerance = goal});
    REQUIRE(p.graph.num_nodes() == 1);
    if (optimize) {
        p.graph.optimize();
    }
    CHECK(p.graph.verify().empty());
    auto const w = exact(p.a);
    for (int replay = 0; replay < 2; ++replay) {
        p.graph.execute();
        CHECK(p.solve.converged());
        CHECK(p.solve.residuals().size() == roots);
        CHECK(p.solve.products() < 120);
        for (size_t j = 0; j < roots; ++j) {
            CHECK(std::abs(static_cast<double>(p.w.data()[j]) - w[j]) < goal);
        }
        CHECK(defect(p.a, p.x, p.w) < 4 * goal);
    }
    // A replay solves again: the operator may have changed.
    for (size_t i = 0; i < 120; ++i) {
        p.a.data()[i + i * 120] += Real<T>{2};
        p.d.data()[i] += Real<T>{2};
    }
    p.graph.execute();
    CHECK(std::abs(static_cast<double>(p.w.data()[0]) - w[0] - 2) < 2 * goal);
}

TEST_CASE("Solve - a restarted basis still converges, and without a diagonal too", "[ComputeGraph][Solve]") {
    bool const    diagonal = GENERATE(true, false);
    Dense<double> p(hermitian<double>(150, 0.1, 3), 3, 0, {.tolerance = 1e-9, .max_space = 12, .max_iterations = 600}, diagonal);
    p.graph.execute();
    // More products than the basis holds, so it did restart.
    CHECK(p.solve.products() > 12);
    auto const w = exact(p.a);
    for (size_t j = 0; j < 3; ++j) {
        CHECK(std::abs(p.w.data()[j] - w[j]) < 1e-9);
    }
    CHECK(defect(p.a, p.x, p.w) < 1e-8);
}

// Two blocks the operator never couples. The lowest diagonal entries are all in the first and the
// lowest eigenvalue is in the second, where the couplings are strong. A basis grown from unit vectors
// alone stays in the first and converges to the wrong state without a sign of it.
TEST_CASE("Solve - a symmetry nobody named does not hide the lowest state", "[ComputeGraph][Solve]") {
    size_t const n = 40;
    auto         a = zeros<double>("A", {n, n});
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < n; ++j) {
            bool const second = i >= 20;
            if (second != (j >= 20)) {
                continue;
            }
            a.data()[i + j * n] = second ? (i == j ? 1.0 : -0.5) : (i == j ? 0.1 * static_cast<double>(i) : 0.001);
        }
    }
    auto const w = exact(a);
    REQUIRE(w[0] < -5);
    Dense<double> p(a, 1);
    p.graph.execute();
    CHECK(std::abs(p.w.data()[0] - w[0]) < 1e-8);
}

TEST_CASE("Solve - a correction body keeps the search in one symmetry", "[ComputeGraph][Solve]") {
    size_t const          n = 30;
    auto                  a = hermitian<double>(n, 0.2, 11);
    RuntimeTensor<double> keep("keep", std::vector<size_t>{n});
    for (size_t i = 0; i < n; ++i) {
        keep.data()[i] = i % 2 == 1 ? 1.0 : 0.0;
        for (size_t j = 0; j < n; ++j) {
            if (i % 2 != j % 2) {
                a.data()[i + j * n] = 0.0;
            }
        }
    }
    auto odd = zeros<double>("odd", {n / 2, n / 2});
    for (size_t i = 0; i < n / 2; ++i) {
        for (size_t j = 0; j < n / 2; ++j) {
            odd.data()[i + j * n / 2] = a.data()[2 * i + 1 + (2 * j + 1) * n];
        }
    }
    Dense<double> p(a, 2, GENERATE(0, 2), {.correction = true});
    {
        cg::CaptureGuard const guard(p.solve.correction());
        cg::elementwise(p.r.rank() == 1 ? "i <- r * k[i]" : "i,b <- r * k[i]", &p.r, {{"r", p.r}, {"k", keep}});
    }
    p.graph.execute();
    auto const w = exact(odd);
    CHECK(std::abs(p.w.data()[0] - w[0]) < 1e-8);
    CHECK(std::abs(p.w.data()[1] - w[1]) < 1e-8);
    for (size_t i = 0; i < n; i += 2) {
        CHECK(std::abs(p.x.data()[i]) < 1e-12);
    }
}

TEST_CASE("Solve - degenerate roots, and a space no larger than the basis", "[ComputeGraph][Solve]") {
    // Three equal lowest eigenvalues: 1 - (projector onto three vectors), rotated by a reflection.
    size_t const n = 12;
    auto         a = zeros<double>("A", {n, n});
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < n; ++j) {
            double sum = 0.0;
            for (size_t l = 0; l < n; ++l) {
                double const u = (i == l ? 1.0 : 0.0) - 2.0 / static_cast<double>(n);
                double const v = (j == l ? 1.0 : 0.0) - 2.0 / static_cast<double>(n);
                sum += u * v * (l < 3 ? -1.0 : 1.0 + static_cast<double>(l));
            }
            a.data()[i + j * n] = sum;
        }
    }
    size_t const  roots = GENERATE(3, 5, 12);
    Dense<double> p(a, roots);
    p.graph.execute();
    std::vector<double> const w{-1, -1, -1, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    for (size_t j = 0; j < roots; ++j) {
        CHECK(std::abs(p.w.data()[j] - w[j]) < 1e-8);
    }
    CHECK(defect(p.a, p.x, p.w) < 1e-7);
}

// A correction body leaves three or four directions, no more than the basis holds, so the search space is
// exhausted long before the full one would be.
TEST_CASE("Solve - a search that runs out of directions returns eigenvectors of the space it had", "[ComputeGraph][Solve]") {
    size_t const          n    = 20;
    size_t const          free = GENERATE(3, 4);
    auto                  a    = hermitian<double>(n, 0.2, 13);
    RuntimeTensor<double> keep("keep", std::vector<size_t>{n});
    for (size_t i = 0; i < n; ++i) {
        keep.data()[i] = i < free ? 1.0 : 0.0;
        for (size_t j = 0; j < n; ++j) {
            if ((i < free) != (j < free)) {
                a.data()[i + j * n] = 0.0;
            }
        }
    }
    auto corner = zeros<double>("corner", {free, free});
    for (size_t i = 0; i < free; ++i) {
        for (size_t j = 0; j < free; ++j) {
            corner.data()[i + j * free] = a.data()[i + j * n];
        }
    }
    Dense<double> p(a, 2, 0, {.tolerance = 0.0, .max_space = 4, .correction = true});
    {
        cg::CaptureGuard const guard(p.solve.correction());
        cg::elementwise("i <- r * k", &p.r, {{"r", p.r}, {"k", keep}});
    }
    p.graph.execute();
    CHECK(p.solve.converged());
    CHECK(std::abs(p.w.data()[0] - exact(corner)[0]) < 1e-12);
    CHECK(std::abs(p.w.data()[1] - exact(corner)[1]) < 1e-12);
    CHECK(defect(a, p.x, p.w) < 1e-12);
}

TEST_CASE("Solve - an unreachable tolerance ends at the product's round-off", "[ComputeGraph][Solve]") {
    Dense<double> p(hermitian<double>(80, 0.05, 5), 2, 0, {.tolerance = 0.0});
    p.graph.execute();
    CHECK(p.solve.converged());
    CHECK(p.solve.iterations() < 60);
}

TEST_CASE("Solve - a solve that does not converge throws and leaves its best vectors", "[ComputeGraph][Solve]") {
    bool const    allow = GENERATE(false, true);
    Dense<double> p(hermitian<double>(100, 0.3, 2), 2, 0, {.tolerance = 1e-10, .max_iterations = 3, .allow_unconverged = allow});
    if (allow) {
        p.graph.execute();
    } else {
        CHECK_THROWS_WITH(p.graph.execute(),
                          ContainsSubstring("not converged after 3 iteration(s)") && ContainsSubstring("residual norms"));
    }
    CHECK_FALSE(p.solve.converged());
    CHECK(p.solve.iterations() == 3);
    double norm = 0.0;
    for (size_t i = 0; i < 100; ++i) {
        norm += p.x.data()[i] * p.x.data()[i];
    }
    CHECK(std::abs(norm - 1.0) < 1e-12);
    CHECK(p.w.data()[0] >= exact(p.a)[0] - 1e-12);
}

TEST_CASE("Solve - a guess shortens the solve", "[ComputeGraph][Solve]") {
    Dense<double> cold(hermitian<double>(200, 0.05, 9), 2);
    cold.graph.execute();
    Dense<double> warm(cold.a, 2, 0, {.guess = true});
    std::copy_n(cold.x.data(), cold.x.size(), warm.x.data());
    warm.graph.execute();
    CHECK(warm.solve.products() < cold.solve.products() / 2);
    CHECK(std::abs(warm.w.data()[0] - cold.w.data()[0]) < 1e-10);
}

TEST_CASE("Solve - a vector of two parts, one of them a view", "[ComputeGraph][Solve]") {
    // The operator over (r1[3], r2[4,5]) is one 23 by 23 matrix cut into blocks.
    size_t const n    = 23;
    auto         full = hermitian<double>(n, 0.1, 21);
    auto         a11 = zeros<double>("a11", {3, 3}), a12 = zeros<double>("a12", {3, 4, 5}), a22 = zeros<double>("a22", {4, 5, 4, 5});
    auto         d1 = zeros<double>("d1", {3}), d2 = zeros<double>("d2", {4, 5});
    for (size_t j = 0; j < n; ++j) {
        for (size_t i = 0; i < n; ++i) {
            double const v = full.data()[i + j * n];
            if (i < 3 && j < 3) {
                a11.data()[i + 3 * j] = v;
            } else if (i < 3) {
                a12.data()[i + 3 * (j - 3)] = v;
            } else if (j >= 3) {
                a22.data()[i - 3 + 20 * (j - 3)] = v;
            }
        }
        (j < 3 ? d1.data()[j] : d2.data()[j - 3]) = full.data()[j + j * n];
    }
    auto r1 = zeros<double>("r1", {3}), s1 = zeros<double>("s1", {3}), s2 = zeros<double>("s2", {4, 5}), w = zeros<double>("w", {3});
    auto x1 = zeros<double>("x1", {3, 3}), x2 = zeros<double>("x2", {4, 5, 3});
    auto store = zeros<double>("store", {6, 5});
    auto r2    = store(Range{1, 5}, All);

    cg::Graph graph("two_parts");
    auto      solve =
        cg::add_davidson(graph, "roots", {.trials = {r1, r2}, .images = {s1, s2}, .values = w, .vectors = {x1, x2}, .diagonal = {d1, d2}});
    {
        cg::CaptureGuard const guard(solve.body());
        cg::einsum("i <- i,j ; j", &s1, a11, r1);
        cg::einsum("i <- i,a,b ; a,b", 1.0, &s1, 1.0, a12, r2);
        cg::einsum("a,b <- a,b,c,d ; c,d", &s2, a22, r2);
        cg::einsum("a,b <- i,a,b ; i", 1.0, &s2, 1.0, a12, r1);
    }
    if (GENERATE(false, true)) {
        graph.optimize();
    }
    graph.execute();
    auto const expected = exact(full);
    for (size_t j = 0; j < 3; ++j) {
        CHECK(std::abs(w.data()[j] - expected[j]) < 1e-9);
    }
    for (size_t j = 0; j < 5; ++j) {
        CHECK(store.data()[6 * j] == 0.0);
        CHECK(store.data()[5 + 6 * j] == 0.0);
    }
}

// ── Lanczos ─────────────────────────────────────────────────────────────────

namespace {

template <typename T>
RuntimeTensor<T> start_vectors(size_t n, size_t count, bool several) {
    auto                                   out = zeros<T>("c", several ? std::vector<size_t>{n, count} : std::vector<size_t>{n});
    std::mt19937                           engine(17);
    std::uniform_real_distribution<double> uniform(-1.0, 1.0);
    for (size_t i = 0; i < out.size(); ++i) {
        if constexpr (IsComplexV<T>) {
            double const re = uniform(engine);
            out.data()[i]   = T{static_cast<Real<T>>(re), static_cast<Real<T>>(uniform(engine))};
        } else {
            out.data()[i] = static_cast<T>(uniform(engine));
        }
    }
    return out;
}

/// exp(factor A) x by diagonalizing A, one column after another.
template <typename T>
std::vector<std::complex<double>> dense_exponential(RuntimeTensor<T> const &a, RuntimeTensor<T> const &x, std::complex<double> factor) {
    size_t const n = a.dim(0);
    auto         u = a;
    auto         w = zeros<Real<T>>("w", {n});
    linear_algebra::detail::syev<true>(&u.impl(), &w.impl());
    std::vector<std::complex<double>> out(x.size(), 0.0);
    for (size_t c = 0; c < x.size() / n; ++c) {
        for (size_t k = 0; k < n; ++k) {
            std::complex<double> in = 0.0;
            for (size_t i = 0; i < n; ++i) {
                in += std::conj(std::complex<double>(u.data()[i + k * n])) * std::complex<double>(x.data()[i + c * n]);
            }
            in *= std::exp(factor * static_cast<double>(w.data()[k]));
            for (size_t i = 0; i < n; ++i) {
                out[i + c * n] += std::complex<double>(u.data()[i + k * n]) * in;
            }
        }
    }
    return out;
}

template <typename T>
double distance(RuntimeTensor<T> const &got, std::vector<std::complex<double>> const &expected) {
    double above = 0.0, below = 0.0;
    for (size_t i = 0; i < expected.size(); ++i) {
        above += std::norm(std::complex<double>(got.data()[i]) - expected[i]);
        below += std::norm(expected[i]);
    }
    return std::sqrt(above / below);
}

template <typename T>
void capture_dense(cg::Graph &body, RuntimeTensor<T> const &a, RuntimeTensor<T> const &r, RuntimeTensor<T> &s) {
    cg::CaptureGuard const guard(body);
    if (r.rank() == 1) {
        cg::einsum("i <- i,j ; j", &s, a, r);
    } else {
        cg::einsum("i,b <- i,j ; j,b", &s, a, r);
    }
}

} // namespace

TEMPLATE_LIST_TEST_CASE("Solve - a Lanczos exponential matches the diagonalized one", "[ComputeGraph][Solve]", testing::AllScalarTypes) {
    using T              = TestType;
    size_t const n       = 60;
    bool const   several = GENERATE(false, true);
    double const length  = GENERATE(0.05, 0.5, 20.0); // The last needs more than one basis.
    auto const   a       = hermitian<T>(n, 0.05, 31);
    auto const   c       = start_vectors<T>(n, 3, several);
    auto         r = zeros<T>("r", c.dims()), s = zeros<T>("s", c.dims()), y = zeros<T>("y", c.dims());

    std::complex<double> const factor = IsComplexV<T> ? std::complex<double>{0.0, -length} : std::complex<double>{-length, 0.0};
    cg::Graph                  graph("exponential");
    auto                       step = cg::add_lanczos_exp(graph, "step", {.trials = {r}, .images = {s}, .start = {c}}, {y}, factor,
                                                          {.max_space = 24, .several = several});
    capture_dense(step.body(), a, r, s);
    if (GENERATE(false, true)) {
        graph.optimize();
    }
    CHECK(graph.verify().empty());
    graph.execute();
    double const goal = std::is_same_v<Real<T>, float> ? 1e-3 : 1e-10;
    CHECK(step.converged());
    CHECK(distance(y, dense_exponential(a, c, factor)) < goal);
    CHECK(step.residuals().size() == (several ? 3 : 1));
    // A long decay settles into the lowest state and may fit one basis; a long oscillation does not.
    if (length < 1.0) {
        CHECK(step.iterations() == 1);
    } else if (IsComplexV<T>) {
        CHECK(step.iterations() > 1);
    }
}

// One replay is one step of propagation, and a Hermitian operator keeps the norm.
TEST_CASE("Solve - a Lanczos step advances its vector in place", "[ComputeGraph][Solve]") {
    using T         = std::complex<double>;
    size_t const n  = 40;
    auto const   a  = hermitian<T>(n, 0.2, 3);
    auto         c  = start_vectors<T>(n, 1, false);
    auto const   c0 = c;
    auto         r = zeros<T>("r", {n}), s = zeros<T>("s", {n});
    cg::Graph    graph("propagate");
    auto         step = cg::add_lanczos_exp(graph, "step", {.trials = {r}, .images = {s}, .start = {c}}, {c}, {0.0, -0.1});
    capture_dense(step.body(), a, r, s);
    graph.optimize();
    for (int i = 0; i < 10; ++i) {
        graph.execute();
    }
    CHECK(distance(c, dense_exponential(a, c0, {0.0, -1.0})) < 1e-10);
}

// A start inside an invariant subspace ends the basis early, beside a vector that is zero and one that
// needs the whole basis. None may disturb another.
TEST_CASE("Solve - vectors that end early propagate beside ones that do not", "[ComputeGraph][Solve]") {
    using T        = std::complex<double>;
    size_t const n = 30;
    auto         a = hermitian<T>(n, 0.3, 8);
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < n; ++j) {
            if ((i < 2) != (j < 2)) {
                a.data()[i + j * n] = 0.0;
            }
        }
    }
    auto c = start_vectors<T>(n, 3, true);
    for (size_t i = 0; i < n; ++i) {
        c.data()[i] = 0.0;
        if (i >= 2) {
            c.data()[i + n] = 0.0;
        }
    }
    auto      r = zeros<T>("r", {n, 3}), s = zeros<T>("s", {n, 3}), y = zeros<T>("y", {n, 3});
    cg::Graph graph("mixed");
    auto      step = cg::add_lanczos_exp(graph, "step", {.trials = {r}, .images = {s}, .start = {c}}, {y}, {0.0, -1.0}, {.several = true});
    capture_dense(step.body(), a, r, s);
    graph.execute();
    CHECK(distance(y, dense_exponential(a, c, {0.0, -1.0})) < 1e-10);
    for (size_t i = 0; i < n; ++i) {
        CHECK(y.data()[i] == T{0.0});
    }
}

TEST_CASE("Solve - an unfinished exponential throws, and a wrong factor is refused", "[ComputeGraph][Solve]") {
    using T        = std::complex<double>;
    size_t const n = 40;
    auto const   a = hermitian<T>(n, 0.2, 3);
    auto const   c = start_vectors<T>(n, 1, false);
    auto         r = zeros<T>("r", {n}), s = zeros<T>("s", {n}), y = zeros<T>("y", {n});
    bool const   allow = GENERATE(false, true);
    cg::Graph    graph("unfinished");
    auto         step = cg::add_lanczos_exp(graph, "step", {.trials = {r}, .images = {s}, .start = {c}}, {y}, {0.0, -50.0},
                                            {.max_space = 6, .max_iterations = 2, .allow_unconverged = allow});
    capture_dense(step.body(), a, r, s);
    if (allow) {
        graph.execute();
    } else {
        CHECK_THROWS_WITH(graph.execute(), ContainsSubstring("not finished after 2 step(s) with 6 basis"));
    }
    CHECK_FALSE(step.converged());

    auto x = zeros<double>("x", {n}), rx = zeros<double>("rx", {n}), sx = zeros<double>("sx", {n}), small = zeros<double>("small", {5});
    cg::Graph refused("refused");
    CHECK_THROWS_WITH(cg::add_lanczos_exp(refused, "e", {.trials = {rx}, .images = {sx}, .start = {x}}, {x}, {0.0, 1.0}),
                      ContainsSubstring("needs complex vectors"));
    CHECK_THROWS_WITH(cg::add_lanczos_exp(refused, "e", {.trials = {rx}, .images = {sx}, .start = {small}}, {x}, 1.0),
                      ContainsSubstring("starting tensor 'small'"));
    CHECK_THROWS_WITH(cg::add_lanczos(refused, "c", {.trials = {rx}, .images = {sx}, .start = {x}}, small, x),
                      ContainsSubstring("number of steps"));
    CHECK(refused.num_nodes() == 0);
}

TEMPLATE_LIST_TEST_CASE("Solve - Lanczos coefficients hold the spectrum of the start", "[ComputeGraph][Solve]", testing::AllScalarTypes) {
    using T                 = TestType;
    size_t const n          = 12;
    bool const   orthogonal = GENERATE(false, true);
    bool const   several    = GENERATE(false, true);
    size_t const count      = several ? 2 : 1;
    size_t const steps      = 6;
    auto const   a          = hermitian<T>(n, 0.4, 19);
    auto const   c          = start_vectors<T>(n, count, several);
    auto         r = zeros<T>("r", c.dims()), s = zeros<T>("s", c.dims());
    auto const   shape  = several ? std::vector<size_t>{steps, count} : std::vector<size_t>{steps};
    auto         alphas = zeros<Real<T>>("alphas", shape), betas = zeros<Real<T>>("betas", shape);
    cg::Graph    graph("coefficients");
    auto         solve = cg::add_lanczos(graph, "spectrum", {.trials = {r}, .images = {s}, .start = {c}}, alphas, betas,
                                         {.orthogonalize = orthogonal, .several = several});
    capture_dense(solve.body(), a, r, s);
    graph.optimize();
    graph.execute();
    CHECK(solve.products() == steps * count);
    // The defining property: m steps reproduce the first 2m moments <c|A^p|c>.
    for (size_t v = 0; v < count; ++v) {
        std::vector<std::complex<double>> left(n), right(n);
        for (size_t i = 0; i < n; ++i) {
            left[i] = right[i] = c.data()[i + v * n];
        }
        std::vector<double> e(steps, 0.0);
        e[0] = 1.0;
        for (int p = 0; p < 6; ++p) {
            std::complex<double> moment = 0.0;
            for (size_t i = 0; i < n; ++i) {
                moment += std::conj(left[i]) * right[i];
            }
            double const got = static_cast<double>(betas.data()[v * steps]) * static_cast<double>(betas.data()[v * steps]) * e[0];
            CHECK(std::abs(got - moment.real()) < (std::is_same_v<Real<T>, float> ? 2e-4 : 1e-11) * std::pow(5.0, p) * 10);
            std::vector<std::complex<double>> next(n, 0.0);
            for (size_t j = 0; j < n; ++j) {
                for (size_t i = 0; i < n; ++i) {
                    next[i] += std::complex<double>(a.data()[i + j * n]) * right[j];
                }
            }
            right = next;
            std::vector<double> te(steps, 0.0);
            for (size_t j = 0; j < steps; ++j) {
                te[j] += alphas.data()[j + v * steps] * e[j];
                if (j + 1 < steps) {
                    te[j] += betas.data()[j + 1 + v * steps] * e[j + 1];
                    te[j + 1] += betas.data()[j + 1 + v * steps] * e[j];
                }
            }
            e = te;
        }
    }
}

TEST_CASE("Solve - a Lanczos node counts its storage, and only two vectors without the whole basis", "[ComputeGraph][Solve]") {
    size_t const n = 50;
    auto c = zeros<double>("c", {n, 2}), r = zeros<double>("r", {n, 2}), s = zeros<double>("s", {n, 2}), y = zeros<double>("y", {n, 2});
    auto al = zeros<double>("al", {20, 2}), be = zeros<double>("be", {20, 2});
    cg::Graph graph("bytes");
    cg::add_lanczos_exp(graph, "e", {.trials = {r}, .images = {s}, .start = {c}}, {y}, -1.0, {.max_space = 10, .several = true});
    cg::add_lanczos(graph, "short", {.trials = {r}, .images = {s}, .start = {c}}, al, be, {.several = true});
    cg::add_lanczos(graph, "full", {.trials = {r}, .images = {s}, .start = {c}}, al, be, {.orthogonalize = true, .several = true});
    std::vector<size_t> held;
    for (auto const &node : graph.nodes()) {
        held.push_back(cg::detail::solve_workspace_bytes(graph, node) / (n * 2 * sizeof(double)));
    }
    CHECK(held == std::vector<size_t>{13, 5, 23});
}

// ── In a graph ───────────────────────────────────────────────────────────────

TEST_CASE("Solve - nodes before and after it are ordered around it", "[ComputeGraph][Solve]") {
    bool const   dataflow = GENERATE(false, true);
    size_t const n        = 40;
    auto         half     = hermitian<double>(n, 0.05, 4);
    auto         a = zeros<double>("A", {n, n}), d = diagonal_of(half);
    auto         r = zeros<double>("r", {n}), s = zeros<double>("s", {n}), w = zeros<double>("w", {1}), x = zeros<double>("x", {n, 1});
    auto         doubled = zeros<double>("doubled", {n, 1});
    cg::Graph    graph("around");
    {
        cg::CaptureGuard const guard(graph);
        cg::elementwise("i,j <- h", &a, {{"h", half}});
    }
    auto solve = cg::add_davidson(graph, "root", {.trials = {r}, .images = {s}, .values = w, .vectors = {x}, .diagonal = {d}});
    {
        cg::CaptureGuard const guard(solve.body());
        cg::einsum("i <- i,j ; j", &s, a, r);
    }
    {
        cg::CaptureGuard const guard(graph);
        cg::elementwise("i,j <- 2 * x", &doubled, {{"x", x}});
    }
    graph.optimize();
    if (dataflow) {
        cg::DataflowExecutor executor;
        graph.execute(executor);
    } else {
        graph.execute();
    }
    CHECK(std::abs(w.data()[0] - exact(half)[0]) < 1e-9);
    for (size_t i = 0; i < n; ++i) {
        CHECK(doubled.data()[i] == 2 * x.data()[i]);
    }
}

// Inside the body nothing writes the trial tensor, since the solver does. A pass that took it for a
// constant would lift the product out and every iteration would see the first one's.
TEST_CASE("Solve - work that does not depend on the trial moves out of the body, and the product stays", "[ComputeGraph][Solve]") {
    size_t const n    = 30;
    auto         half = hermitian<double>(n, 0.05, 6);
    auto         d    = diagonal_of(half);
    auto         r = zeros<double>("r", {n}), s = zeros<double>("s", {n}), w = zeros<double>("w", {1}), x = zeros<double>("x", {n, 1});
    cg::Graph    graph("hoist");
    auto         solve = cg::add_davidson(graph, "root", {.trials = {r}, .images = {s}, .values = w, .vectors = {x}, .diagonal = {d}});
    auto         a     = zeros<double>("A", {n, n});
    {
        cg::CaptureGuard const guard(solve.body());
        cg::elementwise("i,j <- h", &a, {{"h", half}});
        cg::einsum("i <- i,j ; j", &s, a, r);
    }
    cg::passes::LoopInvariantHoisting pass;
    pass.run(graph);
    CHECK(pass.num_hoisted() == 1);
    CHECK(solve.body().num_nodes() == 1);
    CHECK(solve.body().nodes().front().kind == cg::OpKind::Einsum);
    CHECK(graph.verify().empty());
    graph.execute();
    CHECK(std::abs(w.data()[0] - exact(half)[0]) < 1e-9);
}

// The same through a view made outside the capture, which names the trial's memory and not the trial,
// and with a step that writes into the trial itself.
TEST_CASE("Solve - a body that reaches the trial through a view keeps its product", "[ComputeGraph][Solve]") {
    size_t const n    = 30;
    auto         half = hermitian<double>(n, 0.05, 6);
    auto      r = zeros<double>("r", {n, 1}), s = zeros<double>("s", {n, 1}), w = zeros<double>("w", {1}), x = zeros<double>("x", {n, 1});
    auto      part = r(All, 0), into = s(All, 0);
    cg::Graph graph("view");
    auto      solve = cg::add_davidson(graph, "root", {.trials = {r}, .images = {s}, .values = w, .vectors = {x}});
    {
        cg::CaptureGuard const guard(solve.body());
        cg::einsum("i <- i,j ; j", &into, half, part);
    }
    cg::passes::LoopInvariantHoisting pass;
    pass.run(graph);
    CHECK(pass.num_hoisted() == 0);
    if (GENERATE(false, true)) {
        graph.optimize();
    }
    graph.execute();
    CHECK(std::abs(w.data()[0] - exact(half)[0]) < 1e-9);

    auto      fixed = hermitian<double>(n, 0.1, 5);
    auto      seed  = zeros<double>("seed", {n, 1});
    cg::Graph writes("writes_trial");
    auto      other = cg::add_davidson(writes, "root", {.trials = {r}, .images = {s}, .values = w, .vectors = {x}});
    {
        cg::CaptureGuard const guard(other.body());
        cg::einsum("i,b <- i,j ; j,b", &r, fixed, seed);
        cg::einsum("i,b <- i,j ; j,b", &s, half, r);
    }
    pass.run(writes);
    CHECK(pass.num_hoisted() == 0);
}

TEST_CASE("Solve - trial and image tensors the graph owns", "[ComputeGraph][Solve]") {
    size_t const n = 50;
    auto         a = hermitian<double>(n, 0.05, 8);
    auto         d = diagonal_of(a), w = zeros<double>("w", {2}), x = zeros<double>("x", {n, 2});
    cg::Graph    graph("owned");
    auto        &r     = graph.create_zero_runtime_tensor<double>("r", std::vector<size_t>{n});
    auto        &s     = graph.create_zero_runtime_tensor<double>("s", std::vector<size_t>{n});
    auto         solve = cg::add_davidson(graph, "roots", {.trials = {r}, .images = {s}, .values = w, .vectors = {x}, .diagonal = {d}});
    {
        cg::CaptureGuard const guard(solve.body());
        cg::einsum("i <- i,j ; j", &s, a, r);
    }
    if (GENERATE(false, true)) {
        graph.optimize();
    }
    graph.execute();
    graph.execute();
    CHECK(std::abs(w.data()[1] - exact(a)[1]) < 1e-9);
}

TEST_CASE("Solve - memory planning counts the basis", "[ComputeGraph][Solve]") {
    Dense<double> p(hermitian<double>(500, 0.01, 1), 2, 0, {.max_space = 10});
    size_t const  basis = 500 * (2 * 10 + 2) * sizeof(double);
    CHECK(cg::detail::solve_workspace_bytes(p.graph, p.graph.nodes().front()) == basis);
    // The matrix, and the vectors, beside it.
    CHECK(p.graph.resident_bytes() >= basis + 500 * 500 * sizeof(double) + 5 * 500 * sizeof(double));
    CHECK(p.graph.resident_bytes() < basis + 500 * 500 * sizeof(double) + 6 * 500 * sizeof(double));
}

// A loop's outputs restate its body's, so a search for writers skips them. A solver's are its own.
TEST_CASE("Solve - the solver counts as a writer of its results and trials", "[ComputeGraph][Solve]") {
    Dense<double> p(hermitian<double>(10, 0.1, 1), 2);
    auto const   &node   = p.graph.nodes().front();
    auto const    object = [&](cg::TensorId id) { return p.graph.find_tensor(id)->tensor_ptr; };
    REQUIRE(node.outputs.size() == 3);
    for (cg::TensorId const id : node.outputs) {
        CHECK(cg::detail::written_in_memory(p.graph, object(id)));
        CHECK(cg::detail::memory_writers(p.graph, object(id)).size() == 1);
    }
    CHECK(cg::detail::written_in_memory(p.graph, object(node.inputs[0])));       // The image, by the body.
    CHECK_FALSE(cg::detail::written_in_memory(p.graph, object(node.inputs[1]))); // The diagonal.
}

// ── Refusals ─────────────────────────────────────────────────────────────────

TEST_CASE("Solve - a mistake is refused where it is made", "[ComputeGraph][Solve]") {
    auto       r = zeros<double>("r", {6}), s = zeros<double>("s", {6}), w = zeros<double>("w", {2}), x = zeros<double>("x", {6, 2});
    auto       d = zeros<double>("d", {6}), small = zeros<double>("small", {5}), many = zeros<double>("many", {9}),
               x9      = zeros<double>("x9", {6, 9});
    auto       single  = zeros<float>("single", {6});
    auto const refused = [&](cg::DavidsonTensors const &tensors, cg::DavidsonOptions const &options, std::string const &message) {
        INFO(message);
        cg::Graph graph("refused");
        CHECK_THROWS_WITH(cg::add_davidson(graph, "roots", tensors, options), ContainsSubstring(message));
        CHECK(graph.num_nodes() == 0);
    };
    refused({.trials = {r}, .images = {small}, .values = w, .vectors = {x}}, {}, "image 'small' [5]");
    refused({.trials = {small}, .images = {small}, .values = w, .vectors = {x}}, {}, "must be a vector's shape [6]");
    refused({.trials = {r}, .images = {r}, .values = w, .vectors = {x}}, {}, "both a trial and an image");
    refused({.trials = {r}, .images = {s}, .values = many, .vectors = {x}}, {}, "must be the 9 root(s)");
    refused({.trials = {r}, .images = {s}, .values = many, .vectors = {x9}}, {}, "9 root(s) of an operator on vectors of length 6");
    refused({.trials = {single}, .images = {s}, .values = w, .vectors = {x}}, {}, "'single' does not have the eigenvectors' element type");
    refused({.trials = {r}, .images = {s}, .values = w, .vectors = {x}, .diagonal = {small}}, {}, "diagonal tensor 'small'");
    refused({.trials = {r, r}, .images = {s}, .values = w, .vectors = {x}}, {}, "2 trial, 1 image");
    refused({.trials = {r}, .images = {s}, .values = w, .vectors = {x}}, {.max_space = 3}, "needs at least 4");
    refused({.trials = {r}, .images = {s}, .values = w, .vectors = {x}}, {.max_iterations = 0}, "at least one iteration");

    cg::Graph graph("empty");
    auto      solve = cg::add_davidson(graph, "roots", {.trials = {r}, .images = {s}, .values = w, .vectors = {x}});
    CHECK_THROWS_WITH(graph.execute(), ContainsSubstring("nothing was captured"));
    CHECK_THROWS_AS(solve.correction(), std::logic_error);
}

TEST_CASE("Solve - a product that is not finite is reported", "[ComputeGraph][Solve]") {
    auto a                = hermitian<double>(20, 0.1, 1);
    auto broken           = a;
    broken.data()[3 + 60] = std::numeric_limits<double>::quiet_NaN();
    Dense<double> p(broken, 1);
    CHECK_THROWS_WITH(p.graph.execute(), ContainsSubstring("not finite"));
}
