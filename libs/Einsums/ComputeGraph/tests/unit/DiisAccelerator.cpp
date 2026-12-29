//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#include <Einsums/ComputeGraph.hpp>
#include <Einsums/LinearAlgebra.hpp>
#include <Einsums/Tensor/RuntimeTensor.hpp>
#include <Einsums/Tensor/TiledRuntimeTensor.hpp>

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#ifdef _OPENMP
#    include <omp.h>
#endif

#include <Einsums/Testing.hpp>

using namespace einsums;
namespace cg = einsums::compute_graph;

namespace {

/// The fixed point ``t = a * t + b``, whose plain iteration converges at the rate ``a``.
struct FixedPoint {
    double              a{0.93};
    std::vector<double> b;

    [[nodiscard]] std::vector<double> exact() const {
        std::vector<double> x(b.size());
        for (size_t i = 0; i < b.size(); i++) {
            x[i] = b[i] / (1.0 - a);
        }
        return x;
    }
};

FixedPoint make_problem(size_t n) {
    FixedPoint p;
    p.b.resize(n);
    for (size_t i = 0; i < n; i++) {
        p.b[i] = 0.5 + 0.25 * static_cast<double>(i % 7);
    }
    return p;
}

double max_error(RuntimeTensor<double> const &t, std::vector<double> const &exact) {
    double worst = 0.0;
    for (size_t i = 0; i < exact.size(); i++) {
        worst = std::max(worst, std::abs(t.data()[i] - exact[i]));
    }
    return worst;
}

} // namespace

TEST_CASE("DiisAccelerator - eager stepping beats the plain fixed point", "[ComputeGraph][DIIS]") {
    constexpr size_t n     = 24;
    auto const       prob  = make_problem(n);
    auto const       exact = prob.exact();

    auto run = [&](bool accelerate, size_t iterations) {
        RuntimeTensor<double> t("t", std::vector<size_t>{n});
        RuntimeTensor<double> s("s", std::vector<size_t>{n});
        t.zero();
        s.zero();

        auto acc = std::make_shared<cg::DiisAccelerator<double>>(6);
        cg::accelerator_add_pair(acc.get(), &t, &s);

        for (size_t it = 0; it < iterations; it++) {
            for (size_t i = 0; i < n; i++) {
                s.data()[i] = prob.a * t.data()[i] + prob.b[i] - t.data()[i];
            }
            linear_algebra::axpby(1.0, s, 1.0, &t);
            if (accelerate) {
                acc->step();
            }
        }
        return max_error(t, exact);
    };

    // 12 plain passes of a rate-0.93 iteration are nowhere near converged; DIIS
    // over the same 12 steps is, which is the whole claim.
    CHECK(run(false, 12) > 1e-2);
    CHECK(run(true, 12) < 1e-8);
}

TEST_CASE("DiisAccelerator - the history ramps to k and then evicts", "[ComputeGraph][DIIS]") {
    constexpr size_t      n = 5;
    RuntimeTensor<double> t("t", std::vector<size_t>{n});
    RuntimeTensor<double> s("s", std::vector<size_t>{n});
    t.zero();
    s.zero();

    auto acc = std::make_shared<cg::DiisAccelerator<double>>(3);
    cg::accelerator_add_pair(acc.get(), &t, &s);
    CHECK(acc->num_pairs() == 1);
    CHECK(acc->max_history() == 3);

    // Distinct steps, so the subspace stays non-singular and nothing is dropped
    // for that reason: what the history does here is ramp and then cap.
    std::vector<size_t> sizes;
    for (size_t it = 0; it < 6; it++) {
        for (size_t i = 0; i < n; i++) {
            s.data()[i] = 1.0 / static_cast<double>(it + 1) + 0.125 * static_cast<double>(i);
        }
        linear_algebra::axpby(1.0, s, 1.0, &t);
        acc->step();
        sizes.push_back(acc->history_size());
    }
    CHECK(sizes == std::vector<size_t>{1, 2, 3, 3, 3, 3});

    acc->reset();
    CHECK(acc->history_size() == 0);
}

TEST_CASE("DiisAccelerator - argument validation", "[ComputeGraph][DIIS]") {
    CHECK_THROWS_AS(cg::DiisAccelerator<double>(1), std::invalid_argument);

    RuntimeTensor<double> t("t", std::vector<size_t>{3});
    RuntimeTensor<double> s("s", std::vector<size_t>{3});
    t.zero();
    s.zero();

    auto acc = std::make_shared<cg::DiisAccelerator<double>>(4);
    CHECK_THROWS_AS(acc->step(), std::invalid_argument); // no pairs yet
    cg::accelerator_add_pair(acc.get(), &t, &s);
    acc->step();
    // The snapshots are shaped for the pair list that produced them.
    CHECK_THROWS_AS(cg::accelerator_add_pair(acc.get(), &t, &s), std::logic_error);
}

TEST_CASE("DiisAccelerator - a singular subspace drops the oldest pair", "[ComputeGraph][DIIS]") {
    constexpr size_t      n = 6;
    RuntimeTensor<double> t("t", std::vector<size_t>{n});
    RuntimeTensor<double> s("s", std::vector<size_t>{n});
    t.zero();
    s.zero();
    for (size_t i = 0; i < n; i++) {
        s.data()[i] = 1e-3; // identical steps every pass -> rank-1 B
    }

    auto acc = std::make_shared<cg::DiisAccelerator<double>>(4);
    cg::accelerator_add_pair(acc.get(), &t, &s);

    for (size_t it = 0; it < 5; it++) {
        acc->step();
        for (size_t i = 0; i < n; i++) {
            CHECK(std::isfinite(t.data()[i]));
        }
        CHECK(acc->history_size() >= 1);
        CHECK(acc->history_size() <= 4);
    }
}

TEST_CASE("DiisAccelerator - capture records one node ordered on the amplitudes", "[ComputeGraph][DIIS]") {
    constexpr size_t n     = 16;
    auto const       prob  = make_problem(n);
    auto const       exact = prob.exact();

    RuntimeTensor<double> b("b", std::vector<size_t>{n});
    for (size_t i = 0; i < n; i++) {
        b.data()[i] = prob.b[i];
    }

    RuntimeTensor<double> t("t", std::vector<size_t>{n});
    RuntimeTensor<double> s("s", std::vector<size_t>{n});
    RuntimeTensor<double> out("out", std::vector<size_t>{n});
    t.zero();
    s.zero();
    out.zero();

    auto acc = std::make_shared<cg::DiisAccelerator<double>>(6);
    cg::accelerator_add_pair(acc.get(), &t, &s);

    cg::Graph graph("diis body");
    {
        cg::CaptureGuard const guard(graph);
        cg::axpby(prob.a, t, 0.0, &s); // s = a t
        cg::axpby(1.0, b, 1.0, &s);    // s = a t + b
        cg::axpby(-1.0, t, 1.0, &s);   // s = (a t + b) - t, the update step
        cg::axpby(1.0, s, 1.0, &t);    // t += s
        cg::accelerator_step(acc);     // extrapolate in place
        cg::axpby(1.0, t, 0.0, &out);  // a consumer of the extrapolated amplitudes
    }

    REQUIRE(graph.num_nodes() == 6);
    REQUIRE(graph.nodes()[4].kind == cg::OpKind::AcceleratorStep);
    // Every node reads what the one before it wrote, and the DIIS node is no
    // exception: it takes the amplitudes and the step as inputs and writes the
    // amplitudes, so the consumer cannot be scheduled beside it.
    CHECK(graph.schedule_level_sizes().size() == 6);

    for (size_t it = 0; it < 12; it++) {
        graph.execute();
    }
    CHECK(max_error(t, exact) < 1e-8);
    // The consumer ran after the extrapolation, so it holds the same values.
    for (size_t i = 0; i < n; i++) {
        CHECK(out.data()[i] == t.data()[i]);
    }
}

TEST_CASE("DiisAccelerator - a replayed node matches the same steps taken eagerly", "[ComputeGraph][DIIS]") {
    constexpr size_t n    = 10;
    auto const       prob = make_problem(n);

    RuntimeTensor<double> b("b", std::vector<size_t>{n});
    for (size_t i = 0; i < n; i++) {
        b.data()[i] = prob.b[i];
    }

    // Graph side.
    RuntimeTensor<double> tg("tg", std::vector<size_t>{n});
    RuntimeTensor<double> sg("sg", std::vector<size_t>{n});
    tg.zero();
    sg.zero();
    auto acc_g = std::make_shared<cg::DiisAccelerator<double>>(5);
    cg::accelerator_add_pair(acc_g.get(), &tg, &sg);

    cg::Graph graph("diis replay");
    {
        cg::CaptureGuard const guard(graph);
        cg::axpby(prob.a, tg, 0.0, &sg);
        cg::axpby(1.0, b, 1.0, &sg);
        cg::axpby(-1.0, tg, 1.0, &sg);
        cg::axpby(1.0, sg, 1.0, &tg);
        cg::accelerator_step(acc_g);
    }

    // Eager side: the identical op sequence, outside any capture.
    RuntimeTensor<double> te("te", std::vector<size_t>{n});
    RuntimeTensor<double> se("se", std::vector<size_t>{n});
    te.zero();
    se.zero();
    auto acc_e = std::make_shared<cg::DiisAccelerator<double>>(5);
    cg::accelerator_add_pair(acc_e.get(), &te, &se);

    for (size_t it = 0; it < 15; it++) {
        graph.execute();

        cg::axpby(prob.a, te, 0.0, &se);
        cg::axpby(1.0, b, 1.0, &se);
        cg::axpby(-1.0, te, 1.0, &se);
        cg::axpby(1.0, se, 1.0, &te);
        cg::accelerator_step(acc_e);

        // Same operations in the same order: the replay owes bit equality.
        for (size_t i = 0; i < n; i++) {
            REQUIRE(tg.data()[i] == te.data()[i]);
        }
        REQUIRE(acc_g->history_size() == acc_e->history_size());
    }
}

TEMPLATE_TEST_CASE("DiisAccelerator - complex amplitudes extrapolate with real coefficients", "[ComputeGraph][DIIS]", std::complex<float>,
                   std::complex<double>) {
    using T = TestType;
    using R = RemoveComplexT<T>;

    constexpr size_t n = 8;
    RuntimeTensor<T> t("t", std::vector<size_t>{n});
    RuntimeTensor<T> s("s", std::vector<size_t>{n});
    t.zero();
    s.zero();

    std::vector<T> rhs(n);
    for (size_t i = 0; i < n; i++) {
        rhs[i] = T{static_cast<R>(0.5 + 0.1 * static_cast<double>(i)), static_cast<R>(-0.25 + 0.05 * static_cast<double>(i))};
    }
    R const a = static_cast<R>(0.9);

    auto acc = std::make_shared<cg::DiisAccelerator<T>>(5);
    cg::accelerator_add_pair(acc.get(), &t, &s);

    for (size_t it = 0; it < 12; it++) {
        for (size_t i = 0; i < n; i++) {
            s.data()[i] = a * t.data()[i] + rhs[i] - t.data()[i];
        }
        linear_algebra::axpby(T{1.0}, s, T{1.0}, &t);
        acc->step();
    }

    auto const tol = static_cast<double>(std::is_same_v<R, float> ? 1e-3 : 1e-9);
    for (size_t i = 0; i < n; i++) {
        T const exact = rhs[i] / (T{1.0} - T{a});
        CHECK_THAT(static_cast<double>(t.data()[i].real()), Catch::Matchers::WithinAbs(static_cast<double>(exact.real()), tol));
        CHECK_THAT(static_cast<double>(t.data()[i].imag()), Catch::Matchers::WithinAbs(static_cast<double>(exact.imag()), tol));
    }
}

TEST_CASE("DiisAccelerator - the optimizer keeps the node and its place", "[ComputeGraph][DIIS]") {
    // A new OpKind is opaque to every pass, which is what it has to be: the node
    // owns state no pass can see, so eliminating it, folding it or moving it
    // across the writes it reads would all be wrong. This pins that the default
    // pipeline leaves it where capture put it, and that the optimized graph
    // computes what the unoptimized one does.
    constexpr size_t n     = 12;
    auto const       prob  = make_problem(n);
    auto const       exact = prob.exact();

    RuntimeTensor<double> b("b", std::vector<size_t>{n});
    for (size_t i = 0; i < n; i++) {
        b.data()[i] = prob.b[i];
    }

    auto build = [&](RuntimeTensor<double> &t, RuntimeTensor<double> &s, std::shared_ptr<cg::DiisAccelerator<double>> const &acc,
                     cg::Graph &graph) {
        cg::CaptureGuard const guard(graph);
        cg::axpby(prob.a, t, 0.0, &s);
        cg::axpby(1.0, b, 1.0, &s);
        cg::axpby(-1.0, t, 1.0, &s);
        cg::axpby(1.0, s, 1.0, &t);
        cg::accelerator_step(acc);
    };

    RuntimeTensor<double> t_opt("t", std::vector<size_t>{n});
    RuntimeTensor<double> s_opt("s", std::vector<size_t>{n});
    t_opt.zero();
    s_opt.zero();
    auto      acc_opt = std::make_shared<cg::DiisAccelerator<double>>(6);
    cg::Graph optimized("diis optimized");
    cg::accelerator_add_pair(acc_opt.get(), &t_opt, &s_opt);
    build(t_opt, s_opt, acc_opt, optimized);
    optimized.optimize();

    size_t diis_nodes = 0, diis_index = 0;
    for (size_t i = 0; i < optimized.nodes().size(); i++) {
        if (optimized.nodes()[i].kind == cg::OpKind::AcceleratorStep) {
            diis_nodes++;
            diis_index = i;
        }
    }
    REQUIRE(diis_nodes == 1);
    // Still last: it reads the step the body just wrote and writes the amplitudes.
    CHECK(diis_index == optimized.nodes().size() - 1);

    RuntimeTensor<double> t_plain("t", std::vector<size_t>{n});
    RuntimeTensor<double> s_plain("s", std::vector<size_t>{n});
    t_plain.zero();
    s_plain.zero();
    auto      acc_plain = std::make_shared<cg::DiisAccelerator<double>>(6);
    cg::Graph plain("diis unoptimized");
    cg::accelerator_add_pair(acc_plain.get(), &t_plain, &s_plain);
    build(t_plain, s_plain, acc_plain, plain);

    for (size_t it = 0; it < 15; it++) {
        optimized.execute();
        plain.execute();
    }
    CHECK(max_error(t_opt, exact) < 1e-8);
    for (size_t i = 0; i < n; i++) {
        CHECK(t_opt.data()[i] == t_plain.data()[i]);
    }
}

namespace {

/// Feed three error vectors whose two differences are nearly parallel: ``w + v``, ``(1 + delta) w + 2 v`` and ``w + 3 v`` for unit
/// vectors w and v. The angle between the differences is about delta, and the least-squares coefficients are exactly
/// ``(50 + 1.5, -100, 50 - 0.5)`` for delta = 0.01, where the combination vanishes.
template <typename T>
void feed_nearly_dependent(cg::DiisAccelerator<T> &acc, RuntimeTensor<T> &t, RuntimeTensor<T> &s, double delta) {
    using R                = RemoveComplexT<T>;
    double const errors[3] = {1.0, 1.0 + delta, 1.0};
    for (size_t it = 0; it < 3; it++) {
        s.zero();
        s.data()[0] = T{static_cast<R>(errors[it])};
        s.data()[1] = T{static_cast<R>(it + 1)};
        linear_algebra::axpby(T{1.0}, s, T{1.0}, &t);
        acc.step();
    }
}

} // namespace

TEST_CASE("DiisAccelerator - diagnostics describe the last step", "[ComputeGraph][DIIS]") {
    RuntimeTensor<double> t("t", std::vector<size_t>{4});
    RuntimeTensor<double> s("s", std::vector<size_t>{4});
    t.zero();
    s.zero();
    auto acc = std::make_shared<cg::DiisAccelerator<double>>(2);
    cg::accelerator_add_pair(acc.get(), &t, &s);
    CHECK(acc->diagnostics().coefficients.empty());

    // Orthogonal errors of lengths 3 and 4, for which the coefficients are 16/25 and 9/25.
    s.data()[0] = 3.0;
    acc->step();
    auto d = acc->diagnostics();
    CHECK(d.coefficients == std::vector<double>{1.0});
    CHECK(d.error_norm == 3.0);
    CHECK(d.rcond == 1.0);
    CHECK(d.history_size == 1);
    CHECK_FALSE(d.evicted);

    s.zero();
    s.data()[1] = 4.0;
    acc->step();
    d = acc->diagnostics();
    REQUIRE(d.coefficients.size() == 2);
    CHECK_THAT(d.coefficients[0], Catch::Matchers::WithinAbs(16.0 / 25.0, 1e-14));
    CHECK_THAT(d.coefficients[1], Catch::Matchers::WithinAbs(9.0 / 25.0, 1e-14));
    CHECK(d.error_norm == 4.0);
    CHECK(d.history_size == 2);
    CHECK_FALSE(d.evicted);

    // The history is full, so this one evicts.
    s.zero();
    s.data()[2] = 1.0;
    acc->step();
    d = acc->diagnostics();
    CHECK(d.evicted);
    CHECK(d.dropped_singular == 0);
    CHECK(d.dropped_ill_conditioned == 0);

    // The same error again: the pair of equal vectors is exactly singular, with the guard off.
    acc->step();
    d = acc->diagnostics();
    CHECK(d.dropped_singular == 1);
    CHECK(d.dropped_ill_conditioned == 0);
    CHECK(d.history_size == 1);
    CHECK(d.coefficients == std::vector<double>{1.0});

    acc->reset();
    CHECK(acc->diagnostics().coefficients.empty());
    CHECK(acc->diagnostics().error_norm == 0.0);
}

TEMPLATE_TEST_CASE("DiisAccelerator - the guard drops a nearly dependent history", "[ComputeGraph][DIIS]", float, double,
                   std::complex<float>, std::complex<double>) {
    using T                = TestType;
    constexpr double delta = 0.01;
    // For two unit vectors with cosine c, the reciprocal condition number of their Gram matrix is (1 - c) / (1 + c).
    double const cosine   = 1.0 / std::sqrt(1.0 + delta * delta);
    double const expected = (1.0 - cosine) / (1.0 + cosine);
    double const tol      = std::is_same_v<RemoveComplexT<T>, float> ? 0.1 : 1e-8;

    auto run = [&](double rcond) {
        RuntimeTensor<T> t("t", std::vector<size_t>{6});
        RuntimeTensor<T> s("s", std::vector<size_t>{6});
        t.zero();
        auto acc = std::make_shared<cg::DiisAccelerator<T>>(cg::AcceleratorOptions{.k = 4, .rcond = rcond});
        cg::accelerator_add_pair(acc.get(), &t, &s);
        feed_nearly_dependent(*acc, t, s, delta);
        return acc->diagnostics();
    };

    // Off: the solve goes through, and the coefficients are what the guard is for.
    auto const off = run(0.0);
    CHECK(off.dropped_ill_conditioned == 0);
    REQUIRE(off.coefficients.size() == 3);
    CHECK_THAT(off.coefficients[1], Catch::Matchers::WithinRel(-100.0, tol));
    CHECK_THAT(off.rcond, Catch::Matchers::WithinRel(expected, tol));

    // A threshold the history clears changes nothing, to the last bit.
    auto const clear = run(expected / 2.0);
    CHECK(clear.dropped_ill_conditioned == 0);
    CHECK(clear.coefficients == off.coefficients);

    // One it does not clear drops the oldest, which leaves one difference.
    auto const on = run(1e-3);
    CHECK(on.dropped_ill_conditioned == 1);
    CHECK(on.dropped_singular == 0);
    CHECK(on.history_size == 2);
    REQUIRE(on.coefficients.size() == 2);
    CHECK_THAT(on.coefficients[0], Catch::Matchers::WithinRel((3.0 - delta) / (1.0 + delta * delta), 1e-5));
    CHECK_THAT(on.rcond, Catch::Matchers::WithinAbs(1.0, 1e-12));
}

TEST_CASE("DiisAccelerator - converging well does not read as ill conditioned", "[ComputeGraph][DIIS]") {
    // Orthogonal errors that shrink a thousandfold a step. B spans twelve orders of magnitude, so its own condition number would condemn
    // this history; its directions could not be more independent.
    RuntimeTensor<double> t("t", std::vector<size_t>{4});
    RuntimeTensor<double> s("s", std::vector<size_t>{4});
    t.zero();
    auto acc = std::make_shared<cg::DiisAccelerator<double>>(cg::AcceleratorOptions{.k = 4, .rcond = 0.1});
    cg::accelerator_add_pair(acc.get(), &t, &s);
    for (size_t it = 0; it < 3; it++) {
        s.zero();
        s.data()[it] = std::pow(1e-3, static_cast<double>(it));
        acc->step();
        CHECK(acc->diagnostics().dropped_ill_conditioned == 0);
        CHECK(acc->history_size() == it + 1);
    }
    CHECK(acc->diagnostics().rcond > 0.99);
}

TEST_CASE("DiisAccelerator - the guard's threshold is validated", "[ComputeGraph][DIIS]") {
    CHECK_THROWS_AS(cg::DiisAccelerator<double>(cg::AcceleratorOptions{.k = 4, .rcond = -0.1}), std::invalid_argument);
    CHECK_THROWS_AS(cg::DiisAccelerator<double>(cg::AcceleratorOptions{.k = 4, .rcond = 1.0}), std::invalid_argument);
    CHECK_THROWS_AS(cg::DiisAccelerator<double>(cg::AcceleratorOptions{.k = 4, .rcond = std::nan("")}), std::invalid_argument);
    CHECK(cg::DiisAccelerator<double>(4).rcond() == 0.0);
    CHECK(cg::DiisAccelerator<double>(cg::AcceleratorOptions{.k = 4, .rcond = 1e-6}).rcond() == 1e-6);
}

namespace {

/// One pair whose errors a test writes by hand. Each step's error lies along its own axis, so the errors are orthogonal and the
/// least-squares coefficient of a snapshot is exactly proportional to one over its error's squared length.
template <typename T>
struct ScriptedPair {
    using R = RemoveComplexT<T>;

    explicit ScriptedPair(cg::AcceleratorOptions const &options) : acc{std::make_shared<cg::DiisAccelerator<T>>(options)} {
        t.zero();
        s.zero();
        cg::accelerator_add_pair(acc.get(), &t, &s);
    }

    /// Take a step whose error has the given length, from amplitudes that all hold @p amplitude.
    cg::AcceleratorDiagnostics step(double length, double amplitude = 0.0) {
        s.zero();
        s.data()[taken++] = T{static_cast<R>(length)};
        for (size_t i = 0; i < t.size(); i++) {
            t.data()[i] = T{static_cast<R>(amplitude)};
        }
        acc->step();
        return acc->diagnostics();
    }

    RuntimeTensor<T>                        t{"t", std::vector<size_t>{8}};
    RuntimeTensor<T>                        s{"s", std::vector<size_t>{8}};
    std::shared_ptr<cg::DiisAccelerator<T>> acc;
    size_t                                  taken{0};
};

void check_coefficients(std::vector<double> const &got, std::vector<double> const &want) {
    REQUIRE(got.size() == want.size());
    for (size_t i = 0; i < want.size(); i++) {
        CHECK_THAT(got[i], Catch::Matchers::WithinAbs(want[i], 1e-13));
    }
}

} // namespace

TEST_CASE("DiisAccelerator - a delayed start collects before it extrapolates", "[ComputeGraph][DIIS]") {
    ScriptedPair<double> pair({.k = 4, .start = 3});
    for (size_t it = 0; it < 3; it++) {
        auto const d = pair.step(1.0, 5.0 + static_cast<double>(it));
        CHECK(d.coefficients == std::vector<double>{1.0});
        CHECK(d.history_size == it + 1);
        CHECK(pair.t.data()[0] == 5.0 + static_cast<double>(it));
    }
    // The first extrapolation has everything collected so far to work with.
    check_coefficients(pair.step(1.0).coefficients, {0.25, 0.25, 0.25, 0.25});

    // A reset starts the count over.
    pair.acc->reset();
    pair.taken = 0;
    pair.step(1.0);
    CHECK(pair.step(1.0).coefficients == std::vector<double>{1.0});
}

TEST_CASE("DiisAccelerator - a full history lets go of what the eviction rule names", "[ComputeGraph][DIIS]") {
    auto run = [](cg::AcceleratorEviction evict, std::vector<double> const &lengths) {
        ScriptedPair<double> pair({.k = 3, .evict = evict});
        for (size_t it = 0; it + 1 < lengths.size(); it++) {
            CHECK_FALSE(pair.step(lengths[it]).evicted);
        }
        auto const d = pair.step(lengths.back());
        CHECK(d.evicted);
        CHECK(d.history_size == 3);
        return d.coefficients;
    };
    // Lengths 4, 2, 3 are left, and then 1, 2, 3.
    check_coefficients(run(cg::AcceleratorEviction::Oldest, {1.0, 4.0, 2.0, 3.0}), {9.0 / 61.0, 36.0 / 61.0, 16.0 / 61.0});
    check_coefficients(run(cg::AcceleratorEviction::LargestError, {1.0, 4.0, 2.0, 3.0}), {36.0 / 49.0, 9.0 / 49.0, 4.0 / 49.0});
    // The newest is never the one to go, however large its error; the largest already held is, here the last of the three.
    check_coefficients(run(cg::AcceleratorEviction::LargestError, {1.0, 1.0, 2.0, 10.0}), {100.0 / 201.0, 100.0 / 201.0, 1.0 / 201.0});

    // Two of the held errors tie for the largest, and the older goes. The amplitudes tell the two apart, since their errors cannot.
    ScriptedPair<double> tie({.k = 3, .evict = cg::AcceleratorEviction::LargestError});
    tie.step(2.0, 1.0);
    tie.step(2.0, 3.0);
    tie.step(1.0, 2.0);
    tie.step(1.0, 3.0);
    CHECK_THAT(tie.t.data()[0], Catch::Matchers::WithinAbs((1.0 * 3.0 + 4.0 * 2.0 + 4.0 * 3.0) / 9.0, 1e-13));
}

TEST_CASE("DiisAccelerator - the history restarts when the error grows", "[ComputeGraph][DIIS]") {
    ScriptedPair<double> pair({.k = 4, .restart = 2.0});
    CHECK_FALSE(pair.step(1.0).restarted);
    CHECK_FALSE(pair.step(0.5).restarted);
    // Larger, but not by the factor.
    CHECK_FALSE(pair.step(0.9).restarted);
    auto d = pair.step(1.1, 7.0);
    CHECK(d.restarted);
    CHECK(d.history_size == 1);
    CHECK(d.coefficients == std::vector<double>{1.0});
    CHECK(pair.t.data()[0] == 7.0);
    // Growth is measured from the restart on, and the next step extrapolates again.
    d = pair.step(2.0);
    CHECK_FALSE(d.restarted);
    check_coefficients(d.coefficients, {4.0 / 5.21, 1.21 / 5.21});

    // An error that creeps up evicts the snapshot it should be compared with, so the smallest one has to be remembered.
    ScriptedPair<double> creeping({.k = 2, .restart = 1.5});
    CHECK_FALSE(creeping.step(1.0).restarted);
    CHECK_FALSE(creeping.step(1.2).restarted);
    CHECK_FALSE(creeping.step(1.44).restarted);
    CHECK(creeping.step(1.728).restarted);

    // Off by default.
    ScriptedPair<double> off({.k = 4});
    off.step(1.0);
    CHECK_FALSE(off.step(1e6).restarted);
}

TEMPLATE_TEST_CASE("DiisAccelerator - beta mixes in the extrapolated error", "[ComputeGraph][DIIS]", float, double, std::complex<float>,
                   std::complex<double>) {
    using T          = TestType;
    double const tol = std::is_same_v<RemoveComplexT<T>, float> ? 1e-5 : 1e-13;
    auto         at  = [](RuntimeTensor<T> const &t, size_t i) { return std::complex<double>(t.data()[i]); };
    auto         is  = [&](std::complex<double> got, double want) { return std::abs(got - want) < tol; };

    // The first step has one snapshot, so it is the plain update damped: 10 + beta * 3 along its error.
    ScriptedPair<T> pair({.k = 4, .beta = -0.5});
    pair.step(3.0, 10.0);
    CHECK(is(at(pair.t, 0), 8.5));
    CHECK(is(at(pair.t, 1), 10.0));

    // Coefficients 16/25 and 9/25 for lengths 3 and 4, over amplitudes 10 and 20.
    auto const d = pair.step(4.0, 20.0);
    REQUIRE(d.coefficients.size() == 2);
    double const mean = (16.0 * 10.0 + 9.0 * 20.0) / 25.0;
    CHECK(is(at(pair.t, 0), mean - 0.5 * 3.0 * 16.0 / 25.0));
    CHECK(is(at(pair.t, 1), mean - 0.5 * 4.0 * 9.0 / 25.0));
    CHECK(is(at(pair.t, 2), mean));

    // A history of one never extrapolates, which leaves plain damping by 1 + beta.
    ScriptedPair<T> damped({.k = 1, .beta = -0.75});
    for (size_t it = 0; it < 3; it++) {
        auto const report = damped.step(4.0, 10.0);
        CHECK(report.coefficients == std::vector<double>{1.0});
        CHECK(is(at(damped.t, it), 7.0));
        CHECK(is(at(damped.t, 7), 10.0));
    }

    // Before the start the newest snapshot is mixed, not the oldest one held.
    ScriptedPair<T> waiting({.k = 4, .start = 3, .beta = 1.0});
    waiting.step(1.0, 0.0);
    waiting.step(2.0, 0.0);
    CHECK(is(at(waiting.t, 0), 0.0));
    CHECK(is(at(waiting.t, 1), 2.0));
}

TEMPLATE_TEST_CASE("DiisAccelerator - weights and carried pairs", "[ComputeGraph][DIIS]", float, double, std::complex<float>,
                   std::complex<double>) {
    using T          = TestType;
    using R          = RemoveComplexT<T>;
    double const tol = std::is_same_v<R, float> ? 1e-5 : 1e-13;
    auto         is  = [&](T got, double want) { return std::abs(std::complex<double>(got) - want) < tol; };

    auto run = [&](double beta) {
        std::vector<RuntimeTensor<T>> ts, ss;
        for (size_t p = 0; p < 3; p++) {
            ts.emplace_back("t", std::vector<size_t>{2});
            ss.emplace_back("s", std::vector<size_t>{2});
        }
        auto acc = std::make_shared<cg::DiisAccelerator<T>>(cg::AcceleratorOptions{.k = 2, .beta = beta});
        cg::accelerator_add_pair(acc.get(), &ts[0], &ss[0], 4.0);
        cg::accelerator_add_pair(acc.get(), &ts[1], &ss[1]);
        cg::accelerator_add_pair(acc.get(), &ts[2], &ss[2], 0.0);

        // The first step's error is all in the first pair and the second's all in the second, so the two are orthogonal, of squared
        // lengths 4 * 1 and 9. The carried pair's is far larger, and would decide the coefficients if it were counted.
        auto step = [&](double first, double second, double carried, double amplitude) {
            double const errors[3] = {first, second, carried};
            for (size_t p = 0; p < 3; p++) {
                for (size_t i = 0; i < 2; i++) {
                    ss[p].data()[i] = T{static_cast<R>(i == 0 ? errors[p] : 0.0)};
                    ts[p].data()[i] = T{static_cast<R>(amplitude)};
                }
            }
            acc->step();
            return acc->diagnostics();
        };
        // Twice, so that the second round recycles what the first evicts.
        for (size_t round = 0; round < 2; round++) {
            CHECK_THAT(step(1.0, 0.0, 50.0, 13.0).error_norm, Catch::Matchers::WithinAbs(2.0, tol));
            auto const d = step(0.0, 3.0, 20.0, 26.0);
            CHECK_THAT(d.error_norm, Catch::Matchers::WithinAbs(3.0, tol));
            REQUIRE(d.coefficients.size() == 2);
            CHECK_THAT(d.coefficients[0], Catch::Matchers::WithinAbs(9.0 / 13.0, tol));
            CHECK_THAT(d.coefficients[1], Catch::Matchers::WithinAbs(4.0 / 13.0, tol));

            double const mean = 9.0 + 8.0;
            CHECK(is(ts[0].data()[0], mean + beta * 1.0 * 9.0 / 13.0));
            CHECK(is(ts[1].data()[0], mean + beta * 3.0 * 4.0 / 13.0));
            CHECK(is(ts[2].data()[0], mean + beta * (50.0 * 9.0 + 20.0 * 4.0) / 13.0));
            CHECK(is(ts[2].data()[1], mean));
        }
    };
    run(0.0);
    run(-0.5);
}

TEST_CASE("DiisAccelerator - a pair's weight is validated", "[ComputeGraph][DIIS]") {
    RuntimeTensor<double> t("t", std::vector<size_t>{2});
    RuntimeTensor<double> s("s", std::vector<size_t>{2});
    t.zero();
    s.zero();
    auto acc = std::make_shared<cg::DiisAccelerator<double>>(4);
    for (double const weight : {-1.0, std::nan(""), std::numeric_limits<double>::infinity()}) {
        CHECK_THROWS_AS(cg::accelerator_add_pair(acc.get(), &t, &s, weight), std::invalid_argument);
    }
    CHECK(acc->num_pairs() == 0);
    // Carried pairs alone leave nothing to minimize.
    cg::accelerator_add_pair(acc.get(), &t, &s, 0.0);
    CHECK_THROWS_AS(acc->step(), std::invalid_argument);
}

TEST_CASE("DiisAccelerator - the node reads a carried step only when it mixes", "[ComputeGraph][DIIS]") {
    RuntimeTensor<double> t("t", std::vector<size_t>{2}), s("s", std::vector<size_t>{2});
    RuntimeTensor<double> u("u", std::vector<size_t>{2}), v("v", std::vector<size_t>{2});
    for (auto *x : {&t, &s, &u, &v}) {
        x->zero();
    }
    for (double const beta : {0.0, 0.5}) {
        auto acc = std::make_shared<cg::DiisAccelerator<double>>(cg::AcceleratorOptions{.k = 4, .beta = beta});
        cg::accelerator_add_pair(acc.get(), &t, &s);
        cg::accelerator_add_pair(acc.get(), &u, &v, 0.0);
        cg::Graph graph("carried");
        {
            cg::CaptureGuard const guard(graph);
            cg::accelerator_step(acc);
        }
        REQUIRE(graph.num_nodes() == 1);
        // Both amplitudes and the first step, and the carried step when it is mixed.
        CHECK(graph.nodes()[0].inputs.size() == (beta == 0.0 ? 3 : 4));
        CHECK(graph.nodes()[0].outputs.size() == 2);
    }
}

TEMPLATE_TEST_CASE("DiisAccelerator - operands are matched by element whatever their layout", "[ComputeGraph][DIIS]", float, double,
                   std::complex<float>, std::complex<double>) {
    // A transposed view is one unit-stride run, as its snapshot is, but in another order. Taking it for a flat array mixed each error
    // element into the wrong amplitude.
    using T = TestType;
    using R = RemoveComplexT<T>;
    std::vector<size_t> const dims{3, 2}, across{2, 1};
    std::vector<T>            t_data(6), s_data(6);
    RuntimeTensorView<T>      t_view(detail::TensorImpl<T>(t_data.data(), dims, across)),
        s_view(detail::TensorImpl<T>(s_data.data(), dims, across));
    RuntimeTensor<T> t("t", dims), s("s", dims);

    // The transposed operand on either side, and on both.
    for (int which = 1; which < 4; which++) {
        cg::AcceleratorOptions const options{.k = 3, .beta = -0.5};
        auto                         plain = std::make_shared<cg::DiisAccelerator<T>>(options);
        auto                         mixed = std::make_shared<cg::DiisAccelerator<T>>(options);
        RuntimeTensor<T>             t_dense("t", dims), s_dense("s", dims);
        cg::accelerator_add_pair(plain.get(), &t, &s);
        if (which == 1) {
            cg::accelerator_add_pair(mixed.get(), &t_view, &s_dense);
        } else if (which == 2) {
            cg::accelerator_add_pair(mixed.get(), &t_dense, &s_view);
        } else {
            cg::accelerator_add_pair(mixed.get(), &t_view, &s_view);
        }
        for (size_t it = 0; it < 5; it++) {
            for (size_t i = 0; i < 3; i++) {
                for (size_t j = 0; j < 2; j++) {
                    T const amplitude = static_cast<R>(1 + i + 10 * j + it), error = static_cast<R>(1.0 / (1.0 + i + 3.0 * j + it * it));
                    t(i, j) = t_view(i, j) = t_dense(i, j) = amplitude;
                    s(i, j) = s_view(i, j) = s_dense(i, j) = error;
                }
            }
            plain->step();
            mixed->step();
            for (size_t i = 0; i < 3; i++) {
                for (size_t j = 0; j < 2; j++) {
                    T const got = which == 2 ? t_dense(i, j) : t_view(i, j);
                    CHECK(std::abs(got - t(i, j)) <= 1e-4 * std::abs(t(i, j)));
                }
            }
        }
    }
}

TEST_CASE("DiisAccelerator - a captured step follows a rebind and shares its history", "[ComputeGraph][DIIS]") {
    std::vector<size_t> const dims{4};
    RuntimeTensor<double>     t("t", dims), s("s", dims), t2("t2", dims), s2("s2", dims), want("want", dims), error("error", dims);
    auto acc = std::make_shared<cg::DiisAccelerator<double>>(3), reference = std::make_shared<cg::DiisAccelerator<double>>(3);
    cg::accelerator_add_pair(acc.get(), &t, &s);
    cg::accelerator_add_pair(reference.get(), &want, &error);
    cg::Graph graph("rebound");
    {
        cg::CaptureGuard const guard(graph);
        cg::accelerator_step(acc);
    }
    auto const fill = [&](size_t it, RuntimeTensor<double> &amplitude, RuntimeTensor<double> &step) {
        for (size_t i = 0; i < 4; i++) {
            amplitude.data()[i] = want.data()[i] = static_cast<double>(10 * it + i);
            step.data()[i] = error.data()[i] = 1.0 / static_cast<double>(1 + i + it * it);
        }
        reference->step();
    };
    auto const same = [&](RuntimeTensor<double> const &amplitude) {
        for (size_t i = 0; i < 4; i++) {
            CHECK(amplitude.data()[i] == want.data()[i]);
        }
    };
    fill(0, t, s);
    graph.execute();
    same(t);
    // The caller's own step goes into the history the node uses.
    fill(1, t, s);
    acc->step();
    same(t);
    fill(2, t, s);
    graph.execute();
    same(t);
    CHECK(acc->history_size() == 3);

    graph.rebind(t, t2);
    graph.rebind(s, s2);
    RuntimeTensor<double> const before(t);
    fill(3, t2, s2);
    graph.execute();
    same(t2);
    for (size_t i = 0; i < 4; i++) {
        CHECK(t.data()[i] == before.data()[i]);
    }
}

TEST_CASE("DiisAccelerator - a tensor that changes shape needs a reset", "[ComputeGraph][DIIS]") {
    std::vector<double>         data(12, 1.0);
    cg::DiisAccelerator<double> acc(cg::AcceleratorOptions{.k = 3}, {1.0});
    auto const                  step = [&](size_t n) {
        std::vector<size_t> const       dims{n};
        cg::AcceleratorOperands<double> operands;
        operands.add_pair(RuntimeTensorView<double>(detail::TensorImpl<double>(data.data(), dims)),
                          RuntimeTensorView<double>(detail::TensorImpl<double>(data.data() + 6, dims)));
        acc.step_over(operands);
    };
    step(4);
    CHECK_THROWS_AS(step(5), std::logic_error);
    CHECK(acc.history_size() == 1);
    acc.reset();
    step(5);
    CHECK(acc.history_size() == 1);
    // It has no tensors of its own, so only a graph can step it, and it takes no more pairs.
    CHECK_THROWS_AS(acc.step(), std::logic_error);
    acc.reset();
    RuntimeTensor<double> t("t", std::vector<size_t>{2}), s("s", std::vector<size_t>{2});
    CHECK_THROWS_AS(cg::accelerator_add_pair(&acc, &t, &s), std::logic_error);
}

TEMPLATE_TEST_CASE("Accelerator - tiled pairs step as the dense tensors they stand for", "[ComputeGraph][DIIS][TiledRuntime]", float,
                   double, std::complex<float>, std::complex<double>) {
    using T = TestType;
    using R = RemoveComplexT<T>;
    std::vector<std::vector<int>> const grid{{2, 1}, {2, 3}};
    std::vector<int> const              starts[2] = {{0, 2}, {0, 2}};
    double const                        tol       = std::is_same_v<R, float> ? 1e-4 : 1e-11;

    auto const method = GENERATE(cg::AcceleratorMethod::Diis, cg::AcceleratorMethod::Crop);
    CAPTURE(cg::accelerator_method_name(method));
    for (double const beta : {0.0, -0.4}) {
        TiledRuntimeTensor<T> tt("tt", grid), ts("ts", grid);
        RuntimeTensor<T> dt("dt", std::vector<size_t>{3, 5}), ds("ds", std::vector<size_t>{3, 5}), carried("c", std::vector<size_t>{2}),
            carried_too("c2", std::vector<size_t>{2}), carried_step("cs", std::vector<size_t>{2});
        dt.zero();
        // The step lacks a tile the amplitude has, and both gain one part of the way through.
        for (auto const &tile : {std::vector<int>{0, 0}, std::vector<int>{1, 1}}) {
            tt.add_tile(tile);
        }
        ts.add_tile({0, 0});
        tt.materialize();
        ts.materialize();
        tt.zero();
        ts.zero();
        cg::AcceleratorOptions const options{.k = 3, .beta = beta};
        auto                         tiled = cg::make_accelerator<T>(method, options), dense = cg::make_accelerator<T>(method, options);
        // A dense pair beside the tiled one.
        cg::accelerator_add_pair(tiled.get(), &tt, &ts, 2.0);
        cg::accelerator_add_pair(tiled.get(), &carried, &carried_step, 0.0);
        cg::accelerator_add_pair(dense.get(), &dt, &ds, 2.0);
        cg::accelerator_add_pair(dense.get(), &carried_too, &carried_step, 0.0);
        CHECK(tiled->has_tiled());
        CHECK_FALSE(dense->has_tiled());

        for (int it = 0; it < 7; it++) {
            if (it == 4) {
                for (auto *tensor : {&tt, &ts}) {
                    tensor->add_tile({0, 1});
                    tensor->materialize();
                    tensor->tile({0, 1}).zero();
                }
            }
            // Errors that point in different directions, so that the coefficients do not magnify round-off.
            for (auto *tensor : {&tt, &ts}) {
                RuntimeTensor<T> &whole = tensor == &tt ? dt : ds;
                whole.zero();
                for (auto &[at, tile] : tensor->tiles()) {
                    for (int i = 0; i < grid[0][at[0]]; i++) {
                        for (int j = 0; j < grid[1][at[1]]; j++) {
                            int const row = starts[0][at[0]] + i, column = starts[1][at[1]] + j;
                            T const   value =
                                static_cast<R>(tensor == &tt ? row + 3 * column + it : std::cos(1.7 * (1 + row + 3 * column) * (it + 1)));
                            tile(i, j) = whole(row, column) = value;
                        }
                    }
                }
            }
            for (size_t i = 0; i < 2; i++) {
                carried.data()[i] = carried_too.data()[i] = static_cast<R>(it + 5 * static_cast<int>(i));
                carried_step.data()[i]                    = static_cast<R>(1 + it);
            }
            tiled->step();
            dense->step();
            CHECK_THAT(tiled->diagnostics().error_norm, Catch::Matchers::WithinRel(dense->diagnostics().error_norm, tol));
            for (auto &[at, tile] : tt.tiles()) {
                for (int i = 0; i < grid[0][at[0]]; i++) {
                    for (int j = 0; j < grid[1][at[1]]; j++) {
                        T const want = dt(starts[0][at[0]] + i, starts[1][at[1]] + j);
                        CHECK(std::abs(tile(i, j) - want) <= tol * (1.0 + std::abs(want)));
                    }
                }
            }
            for (size_t i = 0; i < 2; i++) {
                CHECK(std::abs(carried.data()[i] - carried_too.data()[i]) <= tol * (1.0 + std::abs(carried_too.data()[i])));
            }
        }
        CHECK(tt.num_filled_tiles() == 3);
    }

    // A tile only the step holds has no amplitude to be mixed into, and no matching grid is no pair at all.
    TiledRuntimeTensor<T> t("t", grid), s("s", grid), other("other", {{3}, {5}});
    t.add_tile({0, 0});
    s.add_tile({1, 1});
    t.materialize();
    s.materialize();
    cg::DiisAccelerator<T> mixing(cg::AcceleratorOptions{.k = 3, .beta = 0.5});
    CHECK_THROWS_AS(cg::accelerator_add_pair(&mixing, &t, &other), std::invalid_argument);
    cg::accelerator_add_pair(&mixing, &t, &s);
    CHECK_THROWS_AS(mixing.step(), std::invalid_argument);
}

TEST_CASE("DiisAccelerator - a captured tiled step survives the optimizer", "[ComputeGraph][DIIS][TiledRuntime]") {
    // The step names the tiled tensors whole, so what feeds it must stay whole too. Were the update expanded into its tiles, nothing would
    // order the step after it.
    std::vector<std::vector<int>> const grid{{2, 2}};
    double                              got[2][4];
    for (int const optimize : {0, 1}) {
        TiledRuntimeTensor<double> t("t", grid), s("s", grid), b("b", grid);
        for (auto *tensor : {&t, &s, &b}) {
            tensor->add_tile({0});
            tensor->add_tile({1});
            tensor->materialize();
            tensor->zero();
        }
        for (int i = 0; i < 4; i++) {
            b.tile({i / 2})(i % 2) = 1.0 + i;
        }
        auto acc = std::make_shared<cg::DiisAccelerator<double>>(3);
        cg::accelerator_add_pair(acc.get(), &t, &s);
        cg::Graph graph("tiled step");
        {
            cg::CaptureGuard const guard(graph);
            cg::scale(0.0, &s);
            cg::axpy(1.0, b, &s);
            cg::axpy(-0.1, t, &s); // s = b - t / 10
            cg::axpy(1.0, s, &t);
            cg::accelerator_step(acc);
        }
        CHECK(cg::reconstruction_blocker(graph.nodes().back()).find("tiled") != std::string::npos);
        if (optimize != 0) {
            graph.optimize();
        }
        for (int it = 0; it < 4; it++) {
            graph.execute();
        }
        CHECK(acc->history_size() >= 1);
        for (int i = 0; i < 4; i++) {
            got[optimize][i] = t.tile({i / 2})(i % 2);
            CHECK_THAT(got[optimize][i], Catch::Matchers::WithinRel(10.0 * (1.0 + i), 1e-8));
        }
    }
    for (int i = 0; i < 4; i++) {
        CHECK(got[0][i] == got[1][i]);
    }
}

TEMPLATE_TEST_CASE("Accelerator - the history's bytes are reported and planned for", "[ComputeGraph][DIIS]", float, double,
                   std::complex<float>, std::complex<double>) {
    using T           = TestType;
    double const beta = GENERATE(0.0, 0.5);
    auto const   kind = GENERATE(cg::AcceleratorMethod::Diis, cg::AcceleratorMethod::Crop);
    CAPTURE(beta, cg::accelerator_method_name(kind));
    RuntimeTensor<T> t("t", std::vector<size_t>{3, 4}), s("s", std::vector<size_t>{3, 4});
    RuntimeTensor<T> u("u", std::vector<size_t>{5}), v("v", std::vector<size_t>{5});
    auto             acc = cg::make_accelerator<T>(kind, cg::AcceleratorOptions{.k = 3, .beta = beta});
    cg::accelerator_add_pair(acc.get(), &t, &s);
    cg::accelerator_add_pair(acc.get(), &u, &v, 0.0);
    // Two copies of the first pair's 12 elements and one of the carried 5, whose step is kept only to be mixed in.
    size_t const snapshot = (12 + 12 + 5 + (beta != 0.0 ? 5 : 0)) * sizeof(T);

    cg::Graph graph("history");
    {
        // Two nodes over one history, and a third in a body.
        cg::CaptureGuard const guard(graph);
        cg::accelerator_step(acc);
        cg::accelerator_step(acc);
    }
    auto &body = graph.add_loop("loop", 1, [](size_t) { return true; });
    {
        cg::CaptureGuard const guard(body);
        cg::accelerator_step(acc);
    }
    CHECK(acc->history_bytes() == 0);
    CHECK(cg::detail::node_workspace_bytes(graph, graph.nodes()[0]) == 3 * snapshot);
    // The full history before the first step, once, beside the tensors the nodes name.
    size_t const operands = snapshot;
    CHECK(graph.resident_bytes() == 3 * snapshot + operands);
    cg::passes::MemoryPlanning planning;
    planning.run(graph);
    CHECK(planning.resident_memory() == 3 * snapshot + operands);

    for (size_t it = 0; it < 5; it++) {
        for (auto *x : {&t, &s, &u, &v}) {
            for (size_t i = 0; i < x->size(); i++) {
                x->data()[i] = static_cast<RemoveComplexT<T>>(std::cos(1.7 * static_cast<double>((i + 1) * (it + 1))));
            }
        }
        acc->step();
        CHECK(acc->history_bytes() == std::min<size_t>(it + 1, 3) * snapshot);
    }
    acc->reset();
    CHECK(acc->history_bytes() == 0);
}

TEST_CASE("Accelerator - a tiled history reports the tiles it holds", "[ComputeGraph][DIIS][TiledRuntime]") {
    std::vector<std::vector<int>> const grid{{2, 1}, {2, 3}};
    TiledRuntimeTensor<double>          t("t", grid), s("s", grid);
    for (auto *tensor : {&t, &s}) {
        tensor->add_tile({0, 0});
        tensor->materialize();
        tensor->zero();
    }
    s.tile({0, 0}).data()[0] = 1.0;
    cg::DiisAccelerator<double> acc(3);
    cg::accelerator_add_pair(&acc, &t, &s);
    acc.step();
    CHECK(acc.history_bytes() == 2 * 4 * sizeof(double));
    // A tile that appears later is in the newer snapshots alone.
    t.add_tile({1, 1});
    t.materialize();
    t.tile({1, 1}).zero();
    s.tile({0, 0}).data()[1] = 1.0;
    acc.step();
    CHECK(acc.history_bytes() == (4 * 4 + 3) * sizeof(double));
}

TEST_CASE("DiisAccelerator - a graph gives back the accelerators its nodes step", "[ComputeGraph][DIIS]") {
    RuntimeTensor<double> t("t", std::vector<size_t>{2}), s("s", std::vector<size_t>{2});
    RuntimeTensor<float>  u("u", std::vector<size_t>{2}), v("v", std::vector<size_t>{2});
    auto outer = std::make_shared<cg::DiisAccelerator<double>>(3), inner = std::make_shared<cg::DiisAccelerator<double>>(4);
    auto single = std::make_shared<cg::DiisAccelerator<float>>(5);
    cg::accelerator_add_pair(outer.get(), &t, &s);
    cg::accelerator_add_pair(inner.get(), &t, &s);
    cg::accelerator_add_pair(single.get(), &u, &v);
    cg::Graph graph("held");
    {
        cg::CaptureGuard const guard(graph);
        cg::accelerator_step(outer);
        cg::accelerator_step(outer);
    }
    auto &body = graph.add_loop("loop", 2, [](size_t) { return true; });
    {
        cg::CaptureGuard const guard(body);
        cg::accelerator_step(inner);
        cg::accelerator_step(single);
    }
    CHECK(cg::accelerators<double>(graph) == std::vector<std::shared_ptr<cg::Accelerator<double>>>{outer, inner});
    CHECK(cg::accelerators<float>(graph) == std::vector<std::shared_ptr<cg::Accelerator<float>>>{single});
    CHECK(cg::accelerators<std::complex<double>>(graph).empty());
}

TEST_CASE("DiisAccelerator - options are validated", "[ComputeGraph][DIIS]") {
    using Diis       = cg::DiisAccelerator<double>;
    double const nan = std::nan(""), inf = std::numeric_limits<double>::infinity();
    CHECK_THROWS_AS(Diis(cg::AcceleratorOptions{.k = 1}), std::invalid_argument);
    CHECK_THROWS_AS(Diis(cg::AcceleratorOptions{.k = 0, .beta = -0.5}), std::invalid_argument);
    CHECK_THROWS_AS(Diis(cg::AcceleratorOptions{.start = 0}), std::invalid_argument);
    for (double const restart : {-2.0, 0.5, 1.0, nan, inf}) {
        CHECK_THROWS_AS(Diis(cg::AcceleratorOptions{.restart = restart}), std::invalid_argument);
    }
    for (double const beta : {nan, inf, -inf}) {
        CHECK_THROWS_AS(Diis(cg::AcceleratorOptions{.beta = beta}), std::invalid_argument);
    }
    CHECK(Diis(cg::AcceleratorOptions{.k = 1, .beta = -0.5}).max_history() == 1);
}

#ifdef _OPENMP
TEST_CASE("DiisAccelerator - the step does not depend on the thread count", "[ComputeGraph][DIIS]") {
    // A threaded vendor `dot` sums per-thread partials, so its last bits move
    // with the thread count; the accelerator pins the vendor to one thread for
    // the duration of a step so its coefficients are a function of the inputs
    // alone. The components here are past the width at which the vendor starts
    // threading a dot, which is the only size where this can be observed.
    int const available = omp_get_max_threads();
    if (available < 2) {
        SUCCEED("one thread available, nothing to compare against");
        return;
    }

    constexpr size_t n = 40000, pairs = 3, steps = 6;

    auto run = [&](int width) {
        int const prior = omp_get_max_threads();
        omp_set_num_threads(width);

        std::vector<RuntimeTensor<double>> ts, ss;
        for (size_t p = 0; p < pairs; p++) {
            ts.emplace_back("t", std::vector<size_t>{n});
            ss.emplace_back("s", std::vector<size_t>{n});
            for (size_t i = 0; i < n; i++) {
                ts.back().data()[i] = 0.001 * static_cast<double>((i + 7 * p) % 101) - 0.05;
                ss.back().data()[i] = 1e-4 * static_cast<double>((i * 13 + p) % 97) - 5e-3;
            }
        }

        auto acc = std::make_shared<cg::DiisAccelerator<double>>(4);
        for (size_t p = 0; p < pairs; p++) {
            cg::accelerator_add_pair(acc.get(), &ts[p], &ss[p]);
        }

        for (size_t it = 0; it < steps; it++) {
            for (size_t p = 0; p < pairs; p++) {
                for (size_t i = 0; i < n; i++) {
                    ss[p].data()[i] *= 0.5 + 0.4 * static_cast<double>((i + p) % 17) / 17.0;
                    ts[p].data()[i] += ss[p].data()[i];
                }
            }
            acc->step();
        }

        std::vector<double> out;
        out.reserve(pairs * n);
        for (size_t p = 0; p < pairs; p++) {
            out.insert(out.end(), ts[p].data(), ts[p].data() + n);
        }
        omp_set_num_threads(prior);
        return out;
    };

    auto const serial = run(1);
    auto const wide   = run(available);
    REQUIRE(serial.size() == wide.size());
    for (size_t i = 0; i < serial.size(); i++) {
        REQUIRE(serial[i] == wide[i]);
    }
}
#endif
