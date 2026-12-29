//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

// What the operations refuse. Each refusal is checked eagerly and under capture, where it must also leave the graph
// as it was: a node recorded before the check would run at every replay.

#include <Einsums/ComputeGraph.hpp>
#include <Einsums/Tensor/RuntimeTensor.hpp>
#include <Einsums/Tensor/TiledRuntimeTensor.hpp>

#include <cmath>
#include <complex>
#include <functional>
#include <memory>
#include <stdexcept>
#include <vector>

#include <Einsums/Testing.hpp>

using namespace einsums;
namespace cg = einsums::compute_graph;
namespace la = einsums::linear_algebra;

namespace {

using RT    = RuntimeTensor<double>;
using Ins   = std::vector<RT const *>;
using Outs  = std::vector<RT *>;
using Sizes = std::vector<size_t>;

template <typename Error>
void refuses(char const *what, std::function<void()> const &call) {
    CAPTURE(what);
    CHECK_THROWS_AS(call(), Error);
    cg::Graph graph("refusals");
    {
        cg::CaptureGuard const guard(graph);
        CHECK_THROWS_AS(call(), Error);
    }
    CHECK(graph.nodes().empty());
}

RT zeros(Sizes const &dims) {
    RT tensor("t", dims);
    tensor.zero();
    return tensor;
}

} // namespace

TEST_CASE("Operand checks - ranks and extents", "[ComputeGraph][OperandChecks]") {
    RT v2 = zeros({2}), v3 = zeros({3}), m22 = zeros({2, 2}), n22 = zeros({2, 2}), m23 = zeros({2, 3}), cube = zeros({2, 2, 2});
    RT none = zeros({0}), one = zeros({1});

    refuses<RankError>("sqrt rank", [&] { cg::sqrt(&v2, m22); });
    refuses<DimensionError>("sqrt extent", [&] { cg::sqrt(&m22, m23); });
    refuses<RankError>("diagonal of a vector", [&] { cg::diagonal(&v2, v3); });
    refuses<RankError>("diagonal into a matrix", [&] { cg::diagonal(&m22, n22); });
    refuses<DimensionError>("diagonal extent", [&] { cg::diagonal(&v3, m22); });
    refuses<RankError>("gemm", [&] { cg::gemm(1.0, m22, v2, 0.0, &n22); });
    refuses<RankError>("gemv", [&] { cg::gemv(1.0, v2, v2, 0.0, &v3); });
    refuses<RankError>("gerc", [&] { cg::gerc(1.0, v2, m22, &n22); });

    refuses<std::invalid_argument>("sum into nothing", [&] { cg::sum_python(&none, v2); });
    refuses<std::invalid_argument>("max into nothing", [&] { cg::max_python(&none, v2); });
    refuses<std::invalid_argument>("max of nothing", [&] { cg::max_python(&one, none); });
    refuses<std::invalid_argument>("min into nothing", [&] { cg::min_python(&none, v2); });
    refuses<std::invalid_argument>("norm into nothing", [&] { cg::norm_python(&none, la::Norm::FROBENIUS, m22); });
    refuses<std::invalid_argument>("trace into nothing", [&] { cg::trace_python(&none, m22); });
    refuses<RankError>("trace of a vector", [&] { cg::trace_python(&one, v2); });
    refuses<std::invalid_argument>("trace of a rectangle", [&] { cg::trace_python(&one, m23); });
    refuses<std::invalid_argument>("det into nothing", [&] { cg::det(&none, m22); });
    refuses<RankError>("det of a vector", [&] { cg::det(&one, v2); });
    refuses<std::invalid_argument>("a null vector", [&] { cg::outer_sum(&m22, Ins{&v2, nullptr}, {1.0, 1.0}); });
}

TEST_CASE("Operand checks - decompositions and solves", "[ComputeGraph][OperandChecks]") {
    RT           v = zeros({2}), w = zeros({2}), a = zeros({2, 2}), b = zeros({2, 2}), c = zeros({2, 2}), cube = zeros({2, 2, 2});
    cg::LuPivots pivots;

    refuses<RankError>("syev", [&] { cg::syev(&v, &w); });
    refuses<RankError>("sygv", [&] { cg::sygv(&a, &v, &w); });
    refuses<RankError>("getrs", [&] { (void)cg::getrs(a, pivots, &cube); });
    refuses<RankError>("posv", [&] { (void)cg::posv(&a, &cube); });
    refuses<RankError>("potrf", [&] { (void)cg::potrf(&v); });
    refuses<RankError>("potrs", [&] { (void)cg::potrs(v, &a); });
    refuses<RankError>("trtrs", [&] { (void)cg::trtrs(a, &cube); });
    refuses<RankError>("gels", [&] { cg::gels(&a, &cube); });
    refuses<RankError>("pow", [&] { cg::pow(&a, v, 2.0); });
    refuses<RankError>("qr", [&] { cg::qr(&a, &v, b); });
    refuses<RankError>("svd", [&] { cg::svd(&a, &b, &c, a); });

    // These return their result, so capture refuses them before it looks at the operand.
    CHECK_THROWS_AS(cg::syev_eig(v), RankError);
    CHECK_THROWS_AS(cg::svd(v), RankError);
    CHECK_THROWS_AS(cg::svd_dd(v), RankError);
    CHECK_THROWS_AS(cg::truncated_svd(v, 1), RankError);
    CHECK_THROWS_AS(cg::truncated_syev(v, 1), RankError);
    CHECK_THROWS_AS(cg::qr(v), RankError);
    CHECK_THROWS_AS(cg::pow(v, 2.0), RankError);
    CHECK_THROWS_AS(cg::det(v), RankError);
    CHECK_THROWS_AS(cg::trace(v), RankError);

    refuses<std::invalid_argument>("a DIIS step with no accelerator",
                                   [&] { cg::accelerator_step(std::shared_ptr<cg::DiisAccelerator<double>>{}); });
    refuses<std::invalid_argument>("a DIIS pair with no accelerator",
                                   [&] { cg::accelerator_add_pair(static_cast<cg::DiisAccelerator<double> *>(nullptr), &a, &b); });
}

TEST_CASE("Operand checks - batches", "[ComputeGraph][OperandChecks]") {
    RT v = zeros({2}), a = zeros({2, 2}), b = zeros({2, 2}), c = zeros({2, 2}), wide = zeros({2, 4}), one = zeros({1}), none = zeros({0});
    using Bad = std::invalid_argument;

    refuses<Bad>("batched_gemm lengths", [&] { cg::batched_gemm(1.0, Ins{&a}, Ins{&b, &b}, 0.0, Outs{&c}); });
    refuses<Bad>("batched_gemm null", [&] { cg::batched_gemm(1.0, Ins{&a}, Ins{nullptr}, 0.0, Outs{&c}); });
    refuses<RankError>("batched_gemm rank", [&] { cg::batched_gemm(1.0, Ins{&a}, Ins{&v}, 0.0, Outs{&c}); });

    refuses<Bad>("blocked empty", [&] { cg::batched_gemm_blocked(1.0, Ins{}, Ins{}, 0.0, &wide, Sizes{}, 2, 2); });
    refuses<Bad>("blocked null base",
                 [&] { cg::batched_gemm_blocked(1.0, Ins{&a}, Ins{&b}, 0.0, static_cast<RT *>(nullptr), Sizes{0}, 2, 2); });
    refuses<RankError>("blocked base rank", [&] { cg::batched_gemm_blocked(1.0, Ins{&a}, Ins{&b}, 0.0, &v, Sizes{0}, 2, 2); });
    refuses<Bad>("blocked zero block", [&] { cg::batched_gemm_blocked(1.0, Ins{&a}, Ins{&b}, 0.0, &wide, Sizes{0}, 0, 2); });
    refuses<Bad>("blocked null", [&] { cg::batched_gemm_blocked(1.0, Ins{nullptr}, Ins{&b}, 0.0, &wide, Sizes{0}, 2, 2); });
    refuses<RankError>("blocked rank", [&] { cg::batched_gemm_blocked(1.0, Ins{&v}, Ins{&b}, 0.0, &wide, Sizes{0}, 2, 2); });

    refuses<RankError>("grouped gemm rank", [&] { cg::grouped_batched_gemm(1.0, Ins{&a}, Ins{&v}, 0.0, Outs{&c}); });
    refuses<Bad>("grouped blocked empty", [&] { cg::grouped_batched_gemm_blocked(1.0, Ins{}, Ins{}, 0.0, Outs{}, Sizes{}); });
    refuses<Bad>("grouped blocked lengths", [&] { cg::grouped_batched_gemm_blocked(1.0, Ins{&a}, Ins{&b}, 0.0, Outs{&wide}, Sizes{}); });
    refuses<Bad>("grouped blocked null", [&] { cg::grouped_batched_gemm_blocked(1.0, Ins{&a}, Ins{&b}, 0.0, Outs{nullptr}, Sizes{0}); });
    refuses<RankError>("grouped blocked rank", [&] { cg::grouped_batched_gemm_blocked(1.0, Ins{&a}, Ins{&b}, 0.0, Outs{&v}, Sizes{0}); });
    refuses<Bad>("grouped blocked link", [&] { cg::grouped_batched_gemm_blocked(1.0, Ins{&wide}, Ins{&b}, 0.0, Outs{&wide}, Sizes{0}); });

    refuses<Bad>("grouped dot result", [&] { cg::grouped_dot(Outs{&none}, Ins{&a}, Ins{&b}); });
    refuses<RankError>("grouped dot rank", [&] { cg::grouped_dot(Outs{&one}, Ins{&a}, Ins{&v}); });
    refuses<RankError>("grouped axpby rank", [&] { cg::grouped_axpby({1.0}, Ins{&v}, {1.0}, Outs{&a}); });
    refuses<Bad>("grouped permute null", [&] { cg::grouped_permute("ij <- ji", Outs{&c}, Ins{nullptr}, {0.0}, {1.0}); });
    refuses<RankError>("grouped permute rank", [&] { cg::grouped_permute("ij <- ji", Outs{&c}, Ins{&v}, {0.0}, {1.0}); });

    std::vector<double> const once{1.0}, never{};
    refuses<Bad>("grouped product empty", [&] { cg::grouped_direct_product(never, Ins{}, Ins{}, never, Outs{}); });
    refuses<Bad>("grouped product lengths", [&] { cg::grouped_direct_product(once, Ins{&a}, Ins{}, once, Outs{&c}); });
    refuses<Bad>("grouped product null", [&] { cg::grouped_direct_product(once, Ins{&a}, Ins{nullptr}, once, Outs{&c}); });
    refuses<RankError>("grouped product rank", [&] { cg::grouped_direct_product(once, Ins{&a}, Ins{&v}, once, Outs{&c}); });

    RT t = zeros({2, 2, 3}), m = zeros({2, 2, 3}), p = zeros({3, 2}), s = zeros({2, 2});
    refuses<Bad>("sandwich empty", [&] { cg::grouped_sandwich(Outs{}, Ins{}, Ins{}, Ins{}, Ins{}); });
    refuses<Bad>("sandwich lengths", [&] { cg::grouped_sandwich(Outs{&c}, Ins{&t}, Ins{&m}, Ins{&p}, Ins{}); });
    refuses<Bad>("sandwich null", [&] { cg::grouped_sandwich(Outs{&c}, Ins{&t}, Ins{&m}, Ins{nullptr}, Ins{&s}); });
    refuses<RankError>("sandwich rank", [&] { cg::grouped_sandwich(Outs{&c}, Ins{&a}, Ins{&m}, Ins{&p}, Ins{&s}); });

    std::vector<Sizes> const picks{{0}};
    refuses<Bad>("gather null", [&] { cg::grouped_gather_rotate(Outs{nullptr}, t, picks, picks, Ins{&a}); });
    refuses<RankError>("gather rank", [&] { cg::grouped_gather_rotate(Outs{&a}, t, picks, picks, Ins{&a}); });
}

TEST_CASE("Operand checks - einsum outputs and shapes", "[ComputeGraph][OperandChecks]") {
    RT a = zeros({2, 2}), b = zeros({2, 2}), v = zeros({2});
    refuses<std::invalid_argument>("the output's rank", [&] { cg::einsum("ij <- ik ; kj", &v, a, b); });

    // More letters than the check keeps inline, with the last one of the two operands in disagreement.
    RT many = zeros(Sizes(10, 1)), other = zeros({1, 2}), out = zeros(Sizes(9, 1));
    refuses<std::invalid_argument>("a shape past the inline letters",
                                   [&] { cg::einsum("abcdefghj <- abcdefghik ; ikj", &out, many, zeros({1, 2, 1})); });
}

// The three below write through a plain pointer or a tiled operand, which take their own path.
TEST_CASE("Operand checks - reductions to a scalar match eager and captured", "[ComputeGraph][OperandChecks]") {
    Tensor<double, 2> a("a", 2, 2);
    a.zero();
    a(0, 0) = 3.0;
    a(1, 0) = 4.0;
    a(1, 1) = -5.0;

    TiledRuntimeTensor<double> tiled("tiled", std::vector<std::vector<int>>{{1, 1}, {1, 1}});
    for (int i = 0; i < 2; i++) {
        for (int j = 0; j < 2; j++) {
            auto &tile = tiled.tile(std::vector<int>{i, j});
            tile.materialize();
            tile.set_all(a(i, j));
        }
    }

    double norm = 0.0, trace = 0.0;
    RT     tiled_norm = zeros({1}), tiled_trace = zeros({1});
    int    calls = 0;
    auto   body  = [&] {
        cg::norm(&norm, la::Norm::FROBENIUS, a);
        cg::trace(&trace, a);
        cg::norm_python(&tiled_norm, la::Norm::FROBENIUS, tiled);
        cg::trace_python(&tiled_trace, tiled);
        cg::custom("count", std::function<void()>([&] { ++calls; }));
        cg::custom("count and touch", std::function<void()>([&] { ++calls; }), &tiled_norm);
    };
    auto check = [&](double scale) {
        CHECK(std::abs(norm - scale * std::sqrt(50.0)) < 1e-14 * 50);
        CHECK(trace == scale * -2.0);
        CHECK(std::abs(tiled_norm(0) - scale * std::sqrt(50.0)) < 1e-14 * 50);
        CHECK(tiled_trace(0) == scale * -2.0);
    };

    body();
    check(1.0);
    CHECK(calls == 2);

    cg::Graph graph("reductions");
    {
        cg::CaptureGuard const guard(graph);
        body();
    }
    CHECK(calls == 2);
    // The replay reads what the operands hold then.
    a *= 2.0;
    for (auto &[coordinate, tile] : tiled.tiles()) {
        tile *= 2.0;
    }
    graph.execute();
    check(2.0);
    CHECK(calls == 4);
}

TEST_CASE("Operand checks - sqrt and diagonal replay", "[ComputeGraph][OperandChecks]") {
    RT        a = zeros({2, 3}), root = zeros({2, 3}), diagonal = zeros({2});
    cg::Graph graph("sqrt and diagonal");
    {
        cg::CaptureGuard const guard(graph);
        cg::sqrt(&root, a);
        cg::diagonal(&diagonal, root);
    }
    a(0, 0) = 4.0;
    a(1, 1) = 9.0;
    a(0, 2) = 25.0;
    graph.execute();
    CHECK(root(0, 2) == 5.0);
    CHECK(diagonal(0) == 2.0);
    CHECK(diagonal(1) == 3.0);
}

// A tensor a graph declared has no storage until the graph runs, and a tile add_tile() made has none until it is
// materialized. Reading either faulted.
TEST_CASE("Operand checks - operands with no storage", "[ComputeGraph][OperandChecks]") {
    cg::Graph graph("declares");
    RT       &declared = graph.declare_runtime_tensor<double>("declared", Sizes{2, 2});
    RT        b = zeros({2, 2}), c = zeros({2, 2}), one = zeros({1});
    c.set_all(7.0);

    CHECK_THROWS_AS(cg::norm_python(&one, la::Norm::FROBENIUS, declared), std::logic_error);
    CHECK_THROWS_AS(cg::trace_python(&one, declared), std::logic_error);
    CHECK_THROWS_AS(cg::axpy(1.0, declared, &c), std::logic_error);
    CHECK_THROWS_AS(cg::permute("ij <- ji", &c, declared), std::logic_error);
    CHECK_THROWS_AS(cg::einsum("ij <- ik ; kj", 0.0, &c, 1.0, declared, b), std::logic_error);
    CHECK_THROWS_AS(cg::einsum("ij <- ik ; kj", 0.0, &declared, 1.0, b, b), std::logic_error);
    CHECK_THROWS_AS(cg::potrf(&declared), std::logic_error);

    using Tiled = TiledRuntimeTensor<double>;
    std::vector<std::vector<int>> const grid{{1, 1}, {1, 1}};
    Tiled                               added("added", grid), filled("filled", grid), out("out", grid);
    for (int i = 0; i < 2; i++) {
        added.add_tile({i, i});
        filled.add_tile({i, i});
        out.add_tile({i, i});
    }
    filled.materialize();
    filled.set_all(1.0);
    out.materialize();
    out.set_all(7.0);

    CHECK_THROWS_AS(cg::norm_python(&one, la::Norm::FROBENIUS, added), std::logic_error);
    CHECK_THROWS_AS(cg::norm_python(&one, la::Norm::MAXABS, added), std::logic_error);
    CHECK_THROWS_AS(cg::trace_python(&one, added), std::logic_error);
    CHECK_THROWS_AS(cg::detail::tiled_dot<false>(added, filled), std::logic_error);
    CHECK_THROWS_AS(cg::detail::tiled_dot<true>(filled, added), std::logic_error);
    CHECK_THROWS_AS(cg::detail::tiled_abs(added, &out), std::logic_error);
    CHECK_THROWS_AS(cg::detail::tiled_axpy(1.0, added, &out), std::logic_error);
    CHECK_THROWS_AS(cg::detail::tiled_direct_division(1.0, added, filled, 0.0, &out), std::logic_error);
    CHECK_THROWS_AS(cg::detail::tiled_direct_division(1.0, filled, added, 0.0, &out), std::logic_error);
    CHECK_THROWS_AS(cg::permute("ij <- ji", 0.0, &out, 1.0, added), std::logic_error);
    CHECK_THROWS_AS(cg::einsum("ij <- ik ; kj", 0.0, &out, 1.0, added, filled), std::logic_error);
    CHECK_THROWS_AS(cg::einsum("ij <- ik ; kj", 0.0, &out, 1.0, filled, added), std::logic_error);
    CHECK_THROWS_AS(cg::einsum("ij <- ji", 0.0, &out, 1.0, added), std::logic_error);
    CHECK_THROWS_AS(cg::einsum(" <- ij ; ij", 0.0, &one, 1.0, added, filled), std::logic_error);

    // None of them wrote anything first.
    CHECK(c(0, 0) == 7.0);
    CHECK(out.tile({0, 0})(0, 0) == 7.0);
    CHECK(out.num_filled_tiles() == 2);

    // An output tile with no storage gets it from the write.
    cg::einsum("ij <- ik ; kj", 0.0, &added, 1.0, filled, filled);
    CHECK(added.tile({1, 1})(0, 0) == 1.0);
}

namespace {

/// Calls @p f(state, tensor) with a 3 by 3 runtime-rank matrix in each state that has no elements to use.
template <typename F>
void for_each_unusable_matrix(F &&f) {
    RT deferred(RT::DeferredAlloc{}, "deferred", Sizes{3, 3});
    f("deferred", deferred);
    RT released = zeros({3, 3});
    released.release();
    f("released", released);
    RT       moved = zeros({3, 3});
    RT const taken = std::move(moved);
    f("moved from", moved); // NOLINT(bugprone-use-after-move): the state under test
}

} // namespace

// A tensor moved from has no extents, so it passed for an empty one: an operation on it did nothing and said nothing.
TEST_CASE("Operand checks - every state without elements", "[ComputeGraph][OperandChecks]") {
    RT m = zeros({3, 3}), c = zeros({3, 3}), v = zeros({3}), one = zeros({1});
    m.set_all(1.0);
    c.set_all(7.0);
    double value = 7.0;

    for_each_unusable_matrix([&](char const *state, RT &bad) {
        CAPTURE(state);
#define REFUSES(...) CHECK_THROWS_AS([&] { (void)(__VA_ARGS__); }(), std::logic_error)
        REFUSES(cg::scale(2.0, &bad));
        REFUSES(cg::conj(&bad));
        REFUSES(cg::abs(&c, bad));
        REFUSES(cg::abs(&bad, m));
        REFUSES(cg::shift(1.0, &bad));
        REFUSES(cg::clip(&bad, 0.0, 1.0));
        REFUSES(cg::element_transform_python(&bad, [](double x) { return x + 1.0; }));
        REFUSES(cg::element_transform(&bad, "exp"));
        REFUSES(cg::sqrt(&c, bad));
        REFUSES(cg::permute("ij <- ji", &c, bad));
        REFUSES(cg::permute("ij <- ji", &bad, m));
        REFUSES(cg::transpose(&c, bad));
        REFUSES(cg::block_copy(&c, bad, Sizes{0, 0}, Sizes{0, 0}, Sizes{1, 1}));
        REFUSES(cg::reshape(&c, bad, false));
        REFUSES(cg::diagonal(&v, bad));
        REFUSES(cg::sum_axes(&v, bad, Sizes{0}));
        REFUSES(cg::max_axes(&v, bad, Sizes{0}));
        REFUSES(cg::axpy(2.0, bad, &c));
        REFUSES(cg::axpy(2.0, m, &bad));
        REFUSES(cg::axpby(2.0, bad, 0.5, &c));
        REFUSES(cg::axpby(2.0, m, 0.0, &bad));
        REFUSES(cg::gemm<false, false>(1.0, bad, m, 0.5, &c));
        REFUSES(cg::gemm<false, false>(1.0, m, m, 0.0, &bad));
        REFUSES(cg::gemv<false>(1.0, bad, v, 0.5, &v));
        REFUSES(cg::ger(1.0, v, v, &bad));
        REFUSES(cg::dot(bad, m));
        REFUSES(cg::dot(&value, bad, bad));
        REFUSES(cg::dot(&value, m, bad));
        REFUSES(cg::sum_python(&one, bad));
        REFUSES(cg::max_python(&one, bad));
        REFUSES(cg::min_python(&one, bad));
        REFUSES(cg::norm(la::Norm::FROBENIUS, bad));
        REFUSES(cg::norm(&value, la::Norm::MAXABS, bad));
        REFUSES(cg::trace(bad));
        REFUSES(cg::trace_python(&one, bad));
        REFUSES(cg::maximum(&c, bad, m));
        REFUSES(cg::compare(&c, bad, m, "<"));
        REFUSES(cg::compare(&c, bad, 1.0, "<"));
        REFUSES(cg::where(&c, bad, m, m));
        REFUSES(cg::cumsum(&c, bad, 0));
        REFUSES(cg::direct_product(1.0, bad, m, 0.5, &c));
        REFUSES(cg::direct_product(1.0, m, m, 0.0, &bad));
        REFUSES(cg::direct_product(1.0, bad, bad, 0.0, &bad));
        REFUSES(cg::direct_division(1.0, bad, m, 0.5, &c));
        REFUSES(cg::symm_gemm<false, false>(bad, m, &c));
        REFUSES(cg::syev(&bad, &v));
        REFUSES(cg::gesv(&bad, &c));
        REFUSES(cg::posv(&bad, &c));
        REFUSES(cg::potrf(&bad));
        REFUSES(cg::potrs(bad, &c));
        REFUSES(cg::trtrs(bad, &c));
        REFUSES(cg::invert(&bad));
        REFUSES(cg::gels(&bad, &c));
        REFUSES(cg::pow(&c, bad, 0.5));
        REFUSES(cg::pow(bad, 0.5));
        REFUSES(cg::svd(bad));
        REFUSES(cg::qr(bad));
        REFUSES(cg::det(bad));
        REFUSES(cg::det(&value, bad));
        REFUSES(cg::einsum("ij <- ik ; kj", 0.5, &c, 1.0, bad, m));
        REFUSES(cg::einsum("ij <- ik ; kj", 0.0, &bad, 1.0, m, m));
        REFUSES(cg::einsum("ij <- ji", 0.5, &c, 1.0, bad));
#undef REFUSES
    });

    // None of them wrote anything.
    CHECK(value == 7.0);
    CHECK(one(0) == 0.0);
    for (double const element : c) {
        CHECK(element == 7.0);
    }
}

TEST_CASE("Operand checks - capturing around a move", "[ComputeGraph][OperandChecks]") {
    RT moved = zeros({3, 3});
    SECTION("moved from before the capture") {
        RT const  taken = std::move(moved);
        cg::Graph graph("before");
        CHECK_THROWS_AS(
            [&] {
                {
                    cg::CaptureGuard const guard(graph);
                    cg::scale(2.0, &moved); // NOLINT(bugprone-use-after-move): the state under test
                }
                graph.execute();
            }(),
            std::logic_error);
    }
    // The graph shares the storage it captured, so a replay reaches the elements wherever they were moved.
    SECTION("moved from before the replay") {
        cg::Graph graph("after");
        {
            cg::CaptureGuard const guard(graph);
            cg::scale(2.0, &moved);
        }
        moved.set_all(3.0);
        RT const taken = std::move(moved);
        graph.execute();
        CHECK(taken(0, 0) == 6.0);
        CHECK(taken(2, 2) == 6.0);
        CHECK(moved.size() == 0);
    }
}
