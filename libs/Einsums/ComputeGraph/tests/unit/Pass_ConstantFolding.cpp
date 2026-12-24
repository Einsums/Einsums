//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

/// @file Pass_ConstantFolding.cpp
/// @brief Unit tests for the ConstantFolding optimization pass.

#include <Einsums/ComputeGraph.hpp>
#include <Einsums/Tensor/Tensor.hpp>
#include <Einsums/TensorUtilities/CreateRandomTensor.hpp>
#include <Einsums/TensorUtilities/CreateZeroTensor.hpp>
#include <Einsums/Testing/ReferenceEinsum.hpp>
#include <Einsums/Testing/TensorCompare.hpp>

#include <Einsums/Testing.hpp>

using einsums::testing::reference_einsum;

using namespace einsums;
namespace cg = einsums::compute_graph;

TEST_CASE("ConstantFolding - user-owned tensors are not assumed constant", "[ComputeGraph][Passes]") {
    auto A = create_random_tensor<double>("A", 3, 3);
    auto B = create_random_tensor<double>("B", 3, 3);
    auto C = create_zero_tensor<double>("C", 3, 3);

    cg::Graph graph("cf_user_owned");
    {
        cg::CaptureGuard const guard(graph);
        cg::einsum("ik;kj->ij", &C, A, B);
    }

    auto [modified, pass] = graph.apply<cg::passes::ConstantFolding>();

    CHECK_FALSE(modified);
    CHECK(pass.num_folded() == 0);
}

TEST_CASE("ConstantFolding - written intermediate is not constant", "[ComputeGraph][Passes]") {
    cg::Graph graph("cf_intermediate");
    auto     &T = graph.create_zero_tensor<double, 2>("T", 3, 3);
    for (size_t ii = 0; ii < 3; ii++)
        T(ii, ii) = 1.0;

    {
        cg::CaptureGuard const guard(graph);
        cg::scale(2.0, &T);
    }

    // T is written by scale, so it's not constant.
    auto [modified, pass] = graph.apply<cg::passes::ConstantFolding>();
    CHECK_FALSE(modified);
}

TEST_CASE("ConstantFolding - an intermediate written through a view is not constant", "[ComputeGraph][Passes]") {
    // Defends the writer test against aliases. The written set was keyed on each node's own
    // output ids, so an intermediate written only through a view of it looked unwritten, and a
    // later reader was folded at pass time, baking in the buffer as it was before the write.
    auto X = create_random_tensor<double>("X", 3, 3);
    auto C = create_zero_tensor<double>("C", 3, 3);

    cg::Graph graph("cf_view_write");
    auto     &T = graph.create_zero_tensor<double, 2>("T", 3, 3);
    auto     &B = graph.create_zero_tensor<double, 2>("B", 3, 3);
    for (size_t ii = 0; ii < 3; ii++) {
        for (size_t jj = 0; jj < 3; jj++) {
            B(ii, jj) = 1.0 + static_cast<double>(ii) - 0.5 * static_cast<double>(jj);
        }
    }
    {
        cg::CaptureGuard const guard(graph);
        auto                  &slice = cg::view<double, 2>(T, cg::ViewAxis::full(), cg::ViewAxis::full());
        cg::axpy(1.0, X, &slice); // T += X, through the view
        cg::einsum("ik;kj->ij", &C, T, B);
    }

    graph.apply<cg::passes::ConstantFolding>();
    graph.execute();

    auto B_copy = create_zero_tensor<double>("Bc", 3, 3);
    for (size_t ii = 0; ii < 3; ii++) {
        for (size_t jj = 0; jj < 3; jj++) {
            B_copy(ii, jj) = B(ii, jj);
        }
    }
    einsums::testing::require_tensors_close(C, reference_einsum("ij <- ik ; kj", X, B_copy));
}

TEST_CASE("ConstantFolding - empty graph", "[ComputeGraph][Passes]") {
    cg::Graph graph("cf_empty");

    auto [modified, pass] = graph.apply<cg::passes::ConstantFolding>();

    CHECK_FALSE(modified);
    CHECK(pass.num_folded() == 0);
}

TEST_CASE("ConstantFolding - skips control flow nodes", "[ComputeGraph][Passes]") {
    auto A = create_random_tensor<double>("A", 3, 3);

    cg::Graph graph("cf_loop");
    auto     &body = graph.add_loop("loop", 3, [](size_t iter) { return iter < 2; });
    {
        cg::CaptureGuard const guard(body);
        cg::scale(0.5, &A);
    }

    auto [modified, pass] = graph.apply<cg::passes::ConstantFolding>();
    CHECK(pass.num_folded() == 0);
}

TEST_CASE("ConstantFolding - safe with Pipeline loop body", "[ComputeGraph][Passes]") {
    auto A = create_random_tensor<double>("A", 4, 4);
    auto B = create_random_tensor<double>("B", 4, 4);
    auto C = create_zero_tensor<double>("C", 4, 4);

    // Each iteration overwrites C, so three of them leave what one does.
    auto const C_ref = reference_einsum("ij <- ik ; kj", 0.9, A, B);

    cg::Pipeline pipeline("cf_pipeline");
    {
        auto                  &loop = pipeline.add_loop("iter", 3, [](size_t it) { return it < 2; });
        cg::CaptureGuard const guard(loop);
        cg::einsum("ik;kj->ij", 0.0, &C, 1.0, A, B);
        cg::scale(0.9, &C);
    }

    auto pm = cg::PassManager::create_default();
    pipeline.apply(pm);
    pipeline.execute();

    CHECK_THAT(C, einsums::testing::close_to(C_ref));
}

TEST_CASE("ConstantFolding - rank-3 user-owned tensors are not folded", "[ComputeGraph][Passes][HigherRank]") {
    // Strided-batched pattern (col-major default): batch axis at the LAST
    // position, so the einsum takes the strided-batch route. Shapes: A(I,K,B),
    // B(K,J,B), C(I,J,B). All inputs user-owned → nothing folds.
    auto A = create_random_tensor<double>("A", 3, 5, 4);
    auto B = create_random_tensor<double>("B", 5, 6, 4);
    auto C = create_zero_tensor<double>("C", 3, 6, 4);

    cg::Graph graph("cf_rank3");
    {
        cg::CaptureGuard const guard(graph);
        cg::einsum("ikb;kjb->ijb", &C, A, B);
    }

    REQUIRE(graph.nodes()[0].kind == cg::OpKind::Einsum);

    auto [modified, pass] = graph.apply<cg::passes::ConstantFolding>();

    CHECK_FALSE(modified);
    CHECK(pass.num_folded() == 0);
}

// ── Loop-aware behavior (pass-ordering / materialization guard) ──────────

TEST_CASE("ConstantFolding - safe no-op on a loop body with deferred tensors", "[ComputeGraph][Passes][Loop]") {
    // CF runs before Materialization, and a loop body's workspace tensors
    // are deferred (no data at pass time). With CF now recursing, the
    // materialization guard must prevent it from executing body nodes
    // against unallocated storage, it should fold nothing and not crash,
    // and the graph must still compute the right answer.
    constexpr size_t N = 3;
    auto             A = create_random_tensor<double>("A", 4, 4);

    cg::Workspace ws("ws");
    auto         &tmp = ws.declare_zero_tensor<double, 2>("tmp", 4, 4);
    auto         &acc = ws.declare_zero_tensor<double, 2>("acc", 4, 4);

    cg::Graph g("cf_loop");
    auto     &body = g.add_loop("iter", N, [](size_t it) { return it + 1 < N; });
    {
        cg::CaptureGuard const guard(body);
        cg::einsum("ik;kj->ij", 0.0, &tmp, 1.0, A, A); // tmp = A*A
        cg::axpy(1.0, tmp, &acc);                      // acc += tmp
    }

    // Run CF in isolation, recursing into the body. Must be a safe no-op.
    cg::passes::ConstantFolding cf;
    cf.run(g);
    CHECK(cf.num_folded() == 0);

    // The full pipeline must still produce the correct result.
    auto pm = cg::PassManager::create_default();
    g.apply(pm);
    ws.materialize_all();
    g.execute();

    // acc gains A*A once per iteration, so the reference accumulates it the same number of times.
    auto const AA   = reference_einsum("ij <- ik ; kj", A, A);
    auto       want = einsums::testing::reference_of(create_zero_tensor<double>("zero", 4, 4));
    for (size_t iter = 0; iter < N; ++iter) {
        want = einsums::testing::reference_permute("ij <- ij", 1.0, want, 1.0, AA);
    }
    CHECK_THAT(acc, einsums::testing::close_to(want));
}

// A folded node never writes its output again, so the storage must not be freed, reused or
// reallocated by a later pass. Freeing it left every replay reading whatever the new storage held.
TEST_CASE("ConstantFolding - a folded constant outlives every replay", "[ComputeGraph][Passes][Replay]") {
    constexpr size_t N = 160; // over FreeInsertion's size floor
    auto const       B = create_random_tensor<double>("B", N, N);
    auto const       W = create_random_tensor<double>("W", N, N);
    auto             C = create_zero_tensor<double>("C", N, N);

    cg::Graph graph("folded");
    auto     &K = graph.create_tensor<double, 2>("K", N, N);
    auto     &V = graph.create_tensor<double, 2>("V", N, N);
    auto     &D = graph.create_tensor<double, 2>("D", N, N);
    for (size_t j = 0; j < N; ++j) {
        for (size_t i = 0; i < N; ++i) {
            K(i, j) = W(i, j);
        }
    }
    {
        cg::CaptureGuard const guard(graph);
        cg::permute("ji <- ij", 0.0, &V, 1.0, K); // folded: K is never written
        cg::direct_product(1.0, V, B, 0.0, &D);   // V dies here, and D could take its storage
        cg::axpby(1.0, D, 0.0, &C);
    }

    auto            fold = std::make_shared<cg::passes::ConstantFolding>();
    cg::PassManager pm;
    pm.add(fold);
    SECTION("FreeInsertion keeps it") {
        pm.add(std::make_shared<cg::passes::FreeInsertion>());
    }
    SECTION("InplaceOptimization leaves its storage alone") {
        pm.add(std::make_shared<cg::passes::InplaceOptimization>());
    }
    graph.apply(pm);
    REQUIRE(fold->num_folded() == 1);

    for (int replay = 0; replay < 3; ++replay) {
        CAPTURE(replay);
        C.zero();
        graph.execute();
        double worst = 0.0;
        for (size_t j = 0; j < N; ++j) {
            for (size_t i = 0; i < N; ++i) {
                worst = std::max(worst, std::abs(C(i, j) - W(j, i) * B(i, j)));
            }
        }
        CHECK(worst < 1e-14);
    }
}
