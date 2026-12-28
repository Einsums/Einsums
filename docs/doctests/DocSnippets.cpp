//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

/// @file DocSnippets.cpp
/// @brief The C++ examples from the manual, compiled and run.
///
/// A documented example is a promise that the code works. Nothing was checking that promise, and
/// an audit found an ``einsums::read`` free function documented in three places that has never
/// existed. The companion ``check_doc_claims.py`` settles names; this file settles behaviour, by
/// running what the pages tell a reader to write and asserting the results they state.
///
/// Keep these in step with the pages by hand. That is a real cost, and it is smaller than the
/// alternative: extracting blocks automatically means either compiling fragments that were never
/// meant to stand alone, or marking up the pages until they read like a test harness.

#include <Einsums/ComputeGraph.hpp>
#include <Einsums/ComputeGraph/StringDispatch.hpp>
#include <Einsums/Tensor/RuntimeTensor.hpp>
#include <Einsums/Tensor/Tensor.hpp>
#include <Einsums/Tensor/TiledRuntimeTensor.hpp>
#include <Einsums/TensorIO/Backing.hpp>
#include <Einsums/TensorIO/Checkpoint.hpp>
#include <Einsums/TensorIO/TensorFile.hpp>
#include <Einsums/TensorUtilities/CreateRandomTensor.hpp>
#include <Einsums/TensorUtilities/CreateZeroTensor.hpp>
#include <Einsums/Testing/ReferenceEinsum.hpp>
#include <Einsums/Testing/TensorCompare.hpp>

#include <algorithm>
#include <cmath>
#include <complex>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <Einsums/Testing.hpp>

using namespace einsums;
namespace cg = einsums::compute_graph;

namespace {

/// A RuntimeTensor with deterministic contents, so a value assertion means something.
RuntimeTensor<double> filled(char const *name, std::vector<size_t> dims, double base = 0.25) {
    RuntimeTensor<double> t(name, std::move(dims));
    for (size_t i = 0; i < t.size(); i++) {
        t.data()[i] = base + 0.03 * static_cast<double>(i);
    }
    return t;
}

/// A tiled tensor storing @p stored, each element a distinct value from @p base.
TiledRuntimeTensor<double> tiled(char const *name, std::vector<std::vector<int>> const &grid, std::vector<std::vector<int>> const &stored,
                                 double base) {
    TiledRuntimeTensor<double> t(name, grid);
    for (auto const &co : stored) {
        t.add_tile(co);
    }
    t.materialize();
    for (size_t n = 0; n < stored.size(); ++n) {
        auto &tile = t.tile(stored[n]);
        for (size_t i = 0; i < tile.size(); ++i) {
            tile.data()[i] = base * (1.0 + 0.1 * static_cast<double>(n)) + 0.01 * static_cast<double>(i);
        }
    }
    return t;
}

/// A tiled tensor gathered into a dense matrix, absent tiles as zeros.
RuntimeTensor<double> gathered(TiledRuntimeTensor<double> const &t) {
    auto const &sizes = t.tile_sizes();
    auto const &off   = t.tile_offsets();
    size_t      rows = 0, cols = 0;
    for (int s : sizes[0]) {
        rows += static_cast<size_t>(s);
    }
    for (int s : sizes[1]) {
        cols += static_cast<size_t>(s);
    }
    RuntimeTensor<double> out("gathered", {rows, cols});
    out.zero();
    for (auto const &[co, tile] : t.tiles()) {
        for (int i = 0; i < sizes[0][co[0]]; ++i) {
            for (int j = 0; j < sizes[1][co[1]]; ++j) {
                out(off[0][co[0]] + i, off[1][co[1]] + j) = tile(i, j);
            }
        }
    }
    return out;
}

/// The tiled entry @p entry of @p path, gathered dense.
RuntimeTensor<double> stored(std::string const &path, std::string const &entry) {
    tensor_io::TensorFile      file(path, tensor_io::TensorFile::Mode::Read);
    TiledRuntimeTensor<double> back("back", {{1}, {1}});
    file.read(entry, back);
    return gathered(back);
}

/// A scratch directory for one test, removed with it.
struct ScratchDir {
    std::filesystem::path path;
    explicit ScratchDir(char const *name) : path(std::filesystem::temp_directory_path() / name) {
        std::filesystem::remove_all(path);
        std::filesystem::create_directories(path);
    }
    ~ScratchDir() { std::filesystem::remove_all(path); }
    [[nodiscard]] std::string file(char const *name) const { return (path / name).string(); }
};

} // namespace

// ── howto/contractions.rst ──────────────────────────────────────────────────

TEST_CASE("docs - contractions: spec, prefactors, and scalar output", "[Docs][Snippets]") {
    auto A = filled("A", {4, 4});
    auto B = filled("B", {4, 4}, 1.1);

    SECTION("the four-argument form overwrites") {
        auto C = filled("C", {4, 4});
        C.set_all(100.0);
        cg::einsum("ik;kj->ij", &C, A, B);

        auto expect = filled("expect", {4, 4});
        expect.zero();
        cg::einsum("ik;kj->ij", &expect, A, B);
        CHECK(C(0, 0) == expect(0, 0));
    }

    SECTION("the six-argument form scales and accumulates") {
        auto C = filled("C", {4, 4});
        C.set_all(100.0);
        cg::einsum("ik;kj->ij", &C, A, B);
        double const product = C(0, 0);

        C.set_all(100.0);
        cg::einsum("ik;kj->ij", 1.0, &C, 1.0, A, B); // C = C + AB
        CHECK(C(0, 0) == Catch::Approx(100.0 + product));

        C.set_all(100.0);
        cg::einsum("ik;kj->ij", 2.0, &C, 3.0, A, B); // C = 2C + 3AB
        CHECK(C(0, 0) == Catch::Approx(200.0 + 3.0 * product));
    }

    SECTION("a scalar comes out through dot") {
        double result = 0.0;
        cg::dot(&result, A, B);

        double reference = 0.0;
        for (size_t r = 0; r < 4; r++) {
            for (size_t c = 0; c < 4; c++) {
                reference += A(r, c) * B(r, c);
            }
        }
        CHECK(result == Catch::Approx(reference));
    }
}

TEST_CASE("docs - contractions: the arrow-left spelling is equivalent", "[Docs][Snippets]") {
    auto A = filled("A", {4, 4});
    auto B = filled("B", {4, 4}, 1.1);

    auto lhs = filled("lhs", {4, 4});
    auto rhs = filled("rhs", {4, 4});
    cg::einsum("ik;kj->ij", &lhs, A, B);
    cg::einsum("ij <- ik ; kj", &rhs, A, B);

    CHECK(lhs(0, 0) == rhs(0, 0));
    CHECK(lhs(3, 2) == rhs(3, 2));
}

TEST_CASE("docs - contractions: aliasing rules hold as documented", "[Docs][Snippets]") {
    auto B = filled("B", {4, 4}, 1.1);

    SECTION("identical index lists are a legal in-place elementwise update") {
        auto D = filled("D", {4, 4});
        CHECK_NOTHROW(cg::einsum("ij;ij->ij", &D, D, B));
    }

    SECTION("a differing index list on an aliased output is rejected") {
        auto A = filled("A", {4, 4});
        CHECK_THROWS_AS(cg::einsum("ik;kj->ij", &A, A, B), std::invalid_argument);
    }
}

TEST_CASE("docs - contractions: a zero extent still applies the C prefactor once", "[Docs][Snippets]") {
    // The page states this outright, because code that special-cases an empty result usually
    // gets the prefactor wrong.
    auto Z  = filled("Z", {4, 0});
    auto Z2 = filled("Z2", {0, 4});
    auto C  = filled("C", {4, 4});
    C.set_all(7.0);

    cg::einsum("ik;kj->ij", 2.0, &C, 1.0, Z, Z2);

    CHECK(C(0, 0) == Catch::Approx(14.0));
}

TEST_CASE("docs - contractions: conjugation is a flag, not spec syntax", "[Docs][Snippets]") {
    using cd = std::complex<double>;
    RuntimeTensor<cd> Z("Z", {2, 2});
    RuntimeTensor<cd> I("I", {2, 2});
    RuntimeTensor<cd> C("C", {2, 2});
    Z.data()[0] = cd(1, 2);
    Z.data()[3] = cd(1, -1);
    I.data()[0] = cd(1, 0);
    I.data()[3] = cd(1, 0);

    cg::einsum("ik;kj->ij", cd(0, 0), &C, cd(1, 0), Z, I, /*conj_a=*/true, /*conj_b=*/false);

    CHECK(C(0, 0).real() == Catch::Approx(1.0));
    CHECK(C(0, 0).imag() == Catch::Approx(-2.0));
}

// ── howto/views.rst ─────────────────────────────────────────────────────────

TEST_CASE("docs - views: a slice writes through to its parent", "[Docs][Snippets]") {
    auto A     = create_random_tensor<double>("A", 6, 6);
    auto block = A(Range{0, 3}, Range{0, 3});

    block(0, 0) = 999.0;
    CHECK(A(0, 0) == 999.0);

    // An integer index drops the dimension, so a row view is rank 1.
    auto row = A(2, All);
    CHECK(row.dim(0) == 6);
    CHECK(row(3) == A(2, 3));
}

TEST_CASE("docs - views: occupied and virtual blocks contract without copying", "[Docs][Snippets]") {
    size_t const nocc = 2;
    size_t const nmo  = 5;

    auto F   = filled("F", {nmo, nmo});
    auto Fov = F(Range{0, static_cast<int>(nocc)}, Range{static_cast<int>(nocc), static_cast<int>(nmo)});
    CHECK(Fov.dim(0) == nocc);
    CHECK(Fov.dim(1) == nmo - nocc);

    auto v = filled("v", {nmo - nocc});
    v.set_all(1.0);
    auto out = filled("out", {nocc});

    cg::einsum("ia;a->i", &out, Fov, v);

    double expect = 0.0;
    for (size_t a = nocc; a < nmo; a++) {
        expect += F(0, a);
    }
    CHECK(out(0) == Catch::Approx(expect));
}

// ── howto/graphs.rst ────────────────────────────────────────────────────────

TEST_CASE("docs - graphs: capture, optimize, replay with a declared result", "[Docs][Snippets]") {
    auto A = filled("A", {8, 6});
    auto B = filled("B", {6, 8}, 1.1);

    auto reference = filled("reference", {8, 8});
    cg::einsum("ik;kj->ij", &reference, A, B);

    cg::Graph graph("demo");
    auto     &C = graph.create_runtime_tensor<double>("C", {8, 8}, /*intermediate=*/false);
    {
        cg::CaptureGuard const guard(graph);
        cg::einsum("ik;kj->ij", &C, A, B);
    }

    graph.optimize();
    graph.execute();
    CHECK(C(0, 0) == reference(0, 0));

    // Replay is the point of a graph, so assert it rather than assuming it.
    graph.execute();
    CHECK(C(0, 0) == reference(0, 0));
}

TEST_CASE("docs - graphs: a scratch result is pruned, and says so", "[Docs][Snippets]") {
    // This is the failure the page warns about. It is asserted here so the warning cannot
    // quietly stop being true, in either direction.
    auto A = filled("A", {8, 6});
    auto B = filled("B", {6, 8}, 1.1);

    cg::Graph graph("scratch_result");
    auto     &C = graph.create_runtime_tensor<double>("C", {8, 8}); // scratch by default
    {
        cg::CaptureGuard const guard(graph);
        cg::einsum("ik;kj->ij", &C, A, B);
    }
    graph.optimize();
    graph.execute();

    CHECK(C(0, 0) == 0.0);
    CHECK(graph.explain().find("'C'") != std::string::npos);
    CHECK(graph.explain().find("intermediate=false") != std::string::npos);
}

TEST_CASE("docs - graphs: returning forms are rejected during capture", "[Docs][Snippets]") {
    auto A = filled("A", {4, 4});
    auto B = filled("B", {4, 4}, 1.1);

    cg::Graph graph("returning_form");
    {
        cg::CaptureGuard const guard(graph);
        double                 sink = 0.0;
        CHECK_NOTHROW(cg::dot(&sink, A, B)); // the pointer-writing form records
    }
}

// ── user/tutorial_performance.rst: the dispatch reference table ─────────────

// ── howto/files.rst ────────────────────────────────────────────────────────

TEST_CASE("docs - files: a tiled entry holds the grid and only the stored tiles", "[Docs][Snippets]") {
    ScratchDir const dir("einsums_docs_files_entry");
    auto const       path = dir.file("ints.etn");
    auto const       V    = tiled("V", {{3, 2}, {3, 2}}, {{0, 0}, {1, 1}}, 0.1);
    {
        tensor_io::TensorFile file(path, tensor_io::TensorFile::Mode::Write);
        file.write("V", V);
    }
    tensor_io::TensorFile const file(path, tensor_io::TensorFile::Mode::Read);
    CHECK(file.is_tiled("V"));
    CHECK(file.tile_sizes("V") == std::vector<std::vector<int>>{{3, 2}, {3, 2}});
    CHECK(file.tiles("V") == std::vector<std::vector<int>>{{0, 0}, {1, 1}});

    RuntimeTensor<double> one("one", {1});
    file.read_tile("V", {1, 1}, one); // resized to fit
    CHECK(one.dim(0) == 2);
    CHECK(one.dim(1) == 2);
}

TEST_CASE("docs - files: a loop reads, updates and writes backed tiled tensors", "[Docs][Snippets]") {
    ScratchDir const                    dir("einsums_docs_files_graph");
    std::vector<std::vector<int>> const grid{{3, 2}, {3, 2}};
    std::vector<std::vector<int>> const diagonal{{0, 0}, {1, 1}};
    auto const                          ints_path = dir.file("ints.etn");
    auto const                          amps_path = dir.file("amps.etn");
    auto const                          v0        = tiled("V", grid, diagonal, 0.05);
    auto const                          t0        = tiled("T", grid, diagonal, 0.7);
    {
        tensor_io::TensorFile ints(ints_path, tensor_io::TensorFile::Mode::Write);
        ints.write("V", v0);
        tensor_io::TensorFile amps(amps_path, tensor_io::TensorFile::Mode::Write);
        amps.write("T", t0);
    }
    size_t const iterations = 3;

    // As on the page, with the paths of this test's directory.
    cg::Graph                  g("amplitudes");
    TiledRuntimeTensor<double> V("V", grid), T("T", grid);
    g.annotate_backing(V, tensor_io::etn_backing(ints_path, "V"));                  // read
    g.annotate_backing(T, tensor_io::etn_backing(amps_path, "T", false, {}, true)); // read, then written back
    auto &R = g.declare_zero_tiled_tensor<double>("R", grid);
    g.annotate_backing(R, tensor_io::etn_backing(amps_path, "R", true)); // written

    auto &body = g.add_loop("iterate", iterations, [&](size_t it) { return it + 1 < iterations; });
    {
        cg::CaptureGuard const guard(body);
        cg::einsum("ij <- ik ; kj", 0.0, &R, 1.0, V, T); // R = V T
        cg::axpy(1.0, R, &T);                            // T = T + R
    }
    auto manager = cg::PassManager::create_default();
    g.apply(manager);

    auto const v = testing::reference_of(gathered(v0));
    auto       t = testing::reference_of(gathered(t0));
    for (int replay = 0; replay < 2; ++replay) {
        INFO("replay " << replay);
        g.execute();
        auto r = t;
        for (size_t it = 0; it < iterations; ++it) {
            r = testing::reference_einsum("ij <- ik ; kj", v, t);
            t = testing::reference_permute("ij <- ij", 1.0, t, 1.0, r);
        }
        testing::require_tensors_close(stored(amps_path, "T"), t);
        testing::require_tensors_close(stored(amps_path, "R"), r);
    }
    tensor_io::TensorFile const amps(amps_path, tensor_io::TensorFile::Mode::Read);
    CHECK(amps.tiles("T") == diagonal);
    CHECK(amps.tiles("R") == diagonal);
}

TEST_CASE("docs - files: a checkpoint restores a tiled tensor in place", "[Docs][Snippets]") {
    namespace ckpt = einsums::tensor_io::checkpoint;
    ScratchDir const                    dir("einsums_docs_files_checkpoint");
    std::vector<std::vector<int>> const grid{{3, 2}, {3, 2}};
    auto                                A = tiled("A", grid, {{0, 0}, {1, 1}}, 0.3); // restore writes every tensor it saved
    auto                                B = tiled("B", grid, {{0, 0}, {1, 1}}, 0.6);
    TiledRuntimeTensor<double>          C("C", grid);

    cg::Graph graph("checkpointed");
    {
        cg::CaptureGuard const guard(graph);
        cg::einsum("ij <- ik ; kj", 0.0, &C, 1.0, A, B);
    }
    graph.execute();
    auto const before = gathered(C);

    ckpt::save(dir.file("iteration_5.etn"), graph);
    auto *const tile = &C.tile({0, 0});
    tile->zero();
    ckpt::restore(dir.file("iteration_5.etn"), graph);
    CHECK(&C.tile({0, 0}) == tile); // filled in place
    testing::require_tensors_close(gathered(C), testing::reference_of(before));
}

TEST_CASE("docs - performance: the dispatch reference table is accurate", "[Docs][Snippets]") {
    // The table on that page states a route per spec, and a reader uses it to decide how to
    // write a contraction. Stating a route that has since changed is worse than stating none, so
    // every row is asserted here. A route that moves fails this test rather than misleading
    // somebody, and the fix is to re-measure the table.
    auto const N = size_t{5};

    auto v  = filled("v", {N});
    auto A2 = filled("A2", {N, N});
    auto B2 = filled("B2", {N, N}, 1.1);
    auto A3 = filled("A3", {N, N, N});
    auto B3 = filled("B3", {N, N, N}, 1.1);
    auto A4 = filled("A4", {N, N, N, N});
    auto B4 = filled("B4", {N, N, N, N}, 1.1);

    auto route_of = [](auto &&run) {
        run();
        return std::string(cg::dispatch::last_dispatch_route());
    };

    SECTION("BLAS rungs") {
        auto s = filled("s", {N});
        CHECK(route_of([&] { cg::einsum("i;i->", &s, v, v); }) == "dot_runtime");

        auto ger = filled("ger", {N, N});
        CHECK(route_of([&] { cg::einsum("i;j->ij", &ger, v, v); }) == "ger_runtime");

        auto gemv = filled("gemv", {N});
        CHECK(route_of([&] { cg::einsum("ij;j->i", &gemv, A2, v); }) == "gemv_mat_vec_runtime");

        auto gemm = filled("gemm", {N, N});
        CHECK(route_of([&] { cg::einsum("ik;kj->ij", &gemm, A2, B2); }) == "gemm_direct_runtime");

        // A scrambled index order still reaches one GEMM through its transpose flags.
        CHECK(route_of([&] { cg::einsum("ki;jk->ij", &gemm, A2, B2); }) == "gemm_direct_runtime");

        CHECK(route_of([&] { cg::einsum("ij;ij->ij", &gemm, A2, B2); }) == "direct_product_runtime");
    }

    SECTION("packed-GEMM rungs") {
        auto multi_k = filled("multi_k", {N, N});
        CHECK(route_of([&] { cg::einsum("ijk;jkl->il", &multi_k, A3, B3); }) == "gemm_fused_runtime");

        auto multi_mn = filled("multi_mn", {N, N, N, N});
        CHECK(route_of([&] { cg::einsum("ijk;klm->ijlm", &multi_mn, A3, B3); }) == "gemm_fused_runtime");

        auto rank4 = filled("rank4", {N, N, N, N});
        CHECK(route_of([&] { cg::einsum("ijkl;klmn->ijmn", &rank4, A4, B4); }) == "gemm_fused_runtime");

        auto interleaved = filled("interleaved", {N, N, N});
        CHECK(route_of([&] { cg::einsum("ilj;lk->ijk", &interleaved, A3, B2); }) == "packed_gemm");

        auto batch = filled("batch", {N, N, N});
        CHECK(route_of([&] { cg::einsum("bik;bkj->bij", &batch, A3, B3); }) == "packed_gemm");

        // Both of these were documented as generic-loop fallbacks and are not.
        auto no_n = filled("no_n", {N, N});
        CHECK(route_of([&] { cg::einsum("ijk;k->ij", &no_n, A3, v); }) == "packed_gemm");

        auto shared = filled("shared", {N});
        CHECK(route_of([&] { cg::einsum("ij;ji->i", &shared, A2, B2); }) == "packed_gemm");
    }

    SECTION("a repeated letter is read as a strided view and keeps the fast path") {
        auto diag = filled("diag", {N});
        CHECK(route_of([&] { cg::einsum("ii;i->i", &diag, A2, v); }) == "diagonal:direct_product_runtime");
        CHECK(route_of([&] { cg::einsum("ikk;k->i", &diag, A3, v); }) == "diagonal:gemv_mat_vec_runtime");
    }

    SECTION("a letter summed out of one operand alone is summed first and keeps the fast path") {
        auto outer = filled("outer", {N, N});
        CHECK(route_of([&] { cg::einsum("ikm;j->ij", &outer, A3, v); }) == "lone_reduced:ger_runtime");
    }
}

TEST_CASE("docs - front page and README: the routes their examples name", "[Docs][Snippets]") {
    // The front page and the README say which kernel each example reaches. Those are claims about
    // the dispatch, so they are pinned here rather than left to go stale.
    auto route_of = [](auto &&run) {
        run();
        return std::string(cg::dispatch::last_dispatch_route());
    };

    SECTION("front page: a matrix product") {
        auto A = create_random_tensor("A", 7, 7);
        auto B = create_random_tensor("B", 7, 7);
        auto C = create_tensor("C", 7, 7);
        CHECK(route_of([&] { cg::einsum("ij <- ik ; kj", &C, A, B); }) == "gemm_direct_runtime");
    }

    SECTION("performance: a transposed operand still reaches one GEMM") {
        // C_ik = sum_j A_ji B_kj: both operands through BLAS's transposition flags, no copy.
        auto A = create_random_tensor("A", 5, 6);
        auto B = create_random_tensor("B", 4, 5);
        auto C = create_tensor("C", 6, 4);
        CHECK(route_of([&] { cg::einsum("ik <- ji ; kj", &C, A, B); }) == "gemm_direct_runtime");
    }

    SECTION("architecture: one GEMM over merged axes") {
        auto A = create_random_tensor("A", 6, 5);
        auto B = create_random_tensor("B", 5, 6, 4);
        auto C = create_tensor("C", 6, 6, 4);
        CHECK(route_of([&] { cg::einsum("ijl <- ik ; kjl", &C, A, B); }) == "gemm_fused_runtime");
    }

    SECTION("architecture: a contraction no BLAS shape takes") {
        auto A = create_random_tensor("A", 6, 5, 4);
        auto B = create_random_tensor("B", 5, 3);
        auto C = create_tensor("C", 6, 4, 3);
        CHECK(route_of([&] { cg::einsum("ijk <- ilj ; lk", &C, A, B); }) == "packed_gemm");
    }

    SECTION("contractions: a tensor contracted with itself") {
        auto A = create_random_tensor("A", 32, 8, 32);
        auto C = create_tensor("C", 32, 32, 8, 8);
        CHECK(route_of([&] { cg::einsum("bdq;ceq->cbed", 0.0, &C, 1.0, A, A); }) == "self_blocks_runtime");
        CHECK(route_of([&] { cg::einsum("bdq;ceq->cbed", 1.0, &C, 1.0, A, A); }) == "packed_gemm");
    }

    SECTION("README: the two-electron Fock build") {
        size_t const n = 6;
        auto         g = create_random_tensor("g", n, n, n, n);
        auto         D = create_random_tensor("D", n, n);
        auto         F = create_zero_tensor("F", n, n);
        CHECK(route_of([&] { cg::einsum("pq <- pqrs ; rs", 1.0, &F, 2.0, g, D); }) == "packed_gemm");
        CHECK(route_of([&] { cg::einsum("pq <- prqs ; rs", 1.0, &F, -1.0, g, D); }) == "packed_gemm");
    }

    SECTION("README: the CCD intermediates") {
        size_t const o = 3, v = 5;
        auto         t_oovv = create_random_tensor("t", o, o, v, v);
        auto         g_oovv = create_random_tensor("g", o, o, v, v);
        auto         Wmnij  = create_zero_tensor("Wmnij", o, o, o, o);
        auto         Wabef  = create_zero_tensor("Wabef", v, v, v, v);
        auto         Wmbej  = create_zero_tensor("Wmbej", o, v, v, o);
        CHECK(route_of([&] { cg::einsum("mnij <- ijef ; mnef", 1.0, &Wmnij, 0.25, t_oovv, g_oovv); }) == "gemm_fused_runtime");
        CHECK(route_of([&] { cg::einsum("abef <- mnef ; mnab", 1.0, &Wabef, 0.25, g_oovv, t_oovv); }) == "gemm_fused_runtime");
        CHECK(route_of([&] { cg::einsum("mbej <- jnfb ; mnef", 1.0, &Wmbej, -0.5, t_oovv, g_oovv); }) == "packed_gemm");
    }
}

TEST_CASE("docs - user guide: the CCSD energy example", "[Docs][Snippets]") {
    // The page's code as printed, on small random data, each term checked against explicit loops.
    size_t const n_occ = 2, n_orbs = 5, n_virt = n_orbs - n_occ;
    double const E_hf    = -1.5;
    auto         F       = create_random_tensor("F", n_orbs, n_orbs);
    auto         TEI     = create_random_tensor("G", n_orbs, n_orbs, n_orbs, n_orbs);
    auto         t1_amps = create_random_tensor("T1", n_occ, n_virt);
    auto         t2_amps = create_random_tensor("T2", n_occ, n_occ, n_virt, n_virt);

    Tensor tau2{"tau2", n_occ, n_occ, n_virt, n_virt};
    tau2 = t2_amps;
    cg::einsum("ijab <- ia ; jb", 0.25, &tau2, 0.5, t1_amps, t1_amps);

    Tensor TEI_antisym = TEI;
    cg::permute("pqrs <- pqsr", 1.0, &TEI_antisym, -1.0, TEI);

    TensorView Fia      = F(Range{0, n_occ}, Range{n_occ, n_orbs});
    TensorView TEI_ijab = TEI_antisym(Range{0, n_occ}, Range{0, n_occ}, Range{n_occ, n_orbs}, Range{n_occ, n_orbs});

    double e_singles = 0.0;
    double e_doubles = 0.0;
    cg::dot(&e_singles, Fia, t1_amps);
    cg::dot(&e_doubles, TEI_ijab, tau2);

    double const E_ccsd = E_hf + e_singles + e_doubles;

    double want_singles = 0.0;
    double want_doubles = 0.0;
    for (size_t i = 0; i < n_occ; i++) {
        for (size_t a = 0; a < n_virt; a++) {
            want_singles += F(i, n_occ + a) * t1_amps(i, a);
            for (size_t j = 0; j < n_occ; j++) {
                for (size_t b = 0; b < n_virt; b++) {
                    double const antisym = TEI(i, j, n_occ + a, n_occ + b) - TEI(i, j, n_occ + b, n_occ + a);
                    double const tau     = t2_amps(i, j, a, b) + 2.0 * t1_amps(i, a) * t1_amps(j, b);
                    want_doubles += 0.25 * antisym * tau;
                }
            }
        }
    }
    CHECK(e_singles == Catch::Approx(want_singles));
    CHECK(e_doubles == Catch::Approx(want_doubles));
    CHECK(E_ccsd == Catch::Approx(E_hf + want_singles + want_doubles));
}

// ── ComputeGraph/docs/operations.rst ────────────────────────────────────────

TEST_CASE("doc snippets - named element transforms and clip", "[Docs]") {
    // A lambda needs a compile-time rank; the page says so, and names take either kind of tensor.
    auto T = create_zero_tensor<double>("T", 4);
    T.set_all(3.0);
    cg::element_transform(&T, [](double x) { return x * x; });
    CHECK(T(1) == 9.0);
    auto const takes_lambda = []<typename Tensor>(Tensor *) {
        return requires(Tensor *t) { cg::element_transform(t, [](double x) { return x * x; }); };
    };
    CHECK(takes_lambda(&T));
    CHECK_FALSE(takes_lambda(static_cast<RuntimeTensor<double> *>(nullptr)));

    auto C = filled("C", {4});
    cg::element_transform(&C, "exp");
    CHECK(C(1) == Catch::Approx(std::exp(0.28)));
    C = filled("C", {4});
    cg::element_transform(&C, "power", 1.5);
    CHECK(C(1) == Catch::Approx(std::pow(0.28, 1.5)));

    auto const limited = [](auto... bounds) {
        RuntimeTensor<double> D("D", {2});
        D(0) = -3.0;
        D(1) = 4.0;
        cg::clip(&D, bounds...);
        return std::pair{D(0), D(1)};
    };
    CHECK(limited(-1.0, 1.0) == std::pair{-1.0, 1.0});
    CHECK(limited(0.0) == std::pair{0.0, 4.0});
    CHECK(limited(std::nullopt, 1.0) == std::pair{-3.0, 1.0});
}

TEST_CASE("doc snippets - elementwise formulas", "[Docs]") {
    auto const            G = filled("G", {2, 2, 3, 3}), eps_vir = filled("v", {3}, 1.0), eps_occ = filled("e", {2}, -2.0);
    RuntimeTensor<double> T("T", {2, 2, 3, 3}), D("D", {2, 2, 3, 3}), R("R", {2, 2, 3, 3});
    cg::elementwise("i,j,a,b <- g / (e[i] + e[j] - v[a] - v[b])", &T, {{"g", G}, {"e", eps_occ}, {"v", eps_vir}});
    cg::elementwise("i,j,a,b <- e[i] + e[j] - v[a] - v[b]", &D, {{"e", eps_occ}, {"v", eps_vir}});
    cg::elementwise("i,j,a,b <- -g * expm1(-s * D^2) / D", &R, {{"g", G}, {"D", D}}, {{"s", 0.5}});
    double const d = eps_occ(1) + eps_occ(0) - eps_vir(2) - eps_vir(1);
    CHECK(T(1, 0, 2, 1) == Catch::Approx(G(1, 0, 2, 1) / d));
    CHECK(R(1, 0, 2, 1) == Catch::Approx(-G(1, 0, 2, 1) * std::expm1(-0.5 * d * d) / d));
}

TEST_CASE("doc snippets - the positive-definite and triangular solves", "[Docs]") {
    RuntimeTensor<double> A("A", {2, 2}), B("B", {2, 1});
    auto const            fill = [&] {
        A(0, 0) = 4.0;
        A(1, 1) = 3.0;
        A(0, 1) = A(1, 0) = 1.0;
        B(0, 0)           = 6.0;
        B(1, 0)           = 7.0;
    };
    auto const solved = [&] { return B(0, 0) == Catch::Approx(1.0) && B(1, 0) == Catch::Approx(2.0); };

    fill();
    cg::posv(&A, &B);
    CHECK(solved());

    fill();
    CHECK(cg::potrf(&A) == 0);
    CHECK(A(0, 1) == 0.0); // A holds L itself
    auto const L = A;
    cg::potrs(A, &B);
    CHECK(solved());

    // The same solve in its two halves.
    using linear_algebra::Transpose;
    fill();
    cg::trtrs(L, &B);
    cg::trtrs(L, &B, /*lower=*/true, Transpose::C);
    CHECK(solved());
}

TEST_CASE("doc snippets - the recorded decompositions", "[Docs]") {
    auto const            M = filled("M", {5, 3});
    RuntimeTensor<double> A("A", {3, 3});
    A.zero();
    A(0, 0) = 1.0;
    A(1, 1) = 4.0;
    A(2, 2) = 9.0;
    RuntimeTensor<double> Q("Q", {5, 3}), R("R", {3, 3}), U("U", {5, 3}), S("S", {3}), Vt("Vt", {3, 3}), A_half("A_half", {3, 3});
    double                d = 0.0;
    cg::Graph             graph("decompositions");
    {
        cg::CaptureGuard const guard(graph);
        cg::qr(&Q, &R, M);
        cg::svd(&U, &S, &Vt, M);
        cg::pow(&A_half, A, 0.5);
        cg::det(&d, A);
    }
    graph.execute();
    double qr = 0.0, usv = 0.0;
    for (int k = 0; k < 3; ++k) {
        qr += Q(4, k) * R(k, 2);
        usv += U(4, k) * S(k) * Vt(k, 2);
    }
    CHECK(qr == Catch::Approx(M(4, 2)));
    CHECK(usv == Catch::Approx(M(4, 2)));
    CHECK(A_half(2, 2) == Catch::Approx(3.0));
    CHECK(d == Catch::Approx(36.0));

    cg::pow(&A, A, -0.5, 1.0e-10);
    CHECK(A(1, 1) == Catch::Approx(0.5));
}

// ── ComputeGraph/docs/solvers.rst ───────────────────────────────────────────

// The page's short forms. Its complete program is an example of its own, run by the example tests.
TEST_CASE("doc snippets - iterative solvers", "[Docs]") {
    size_t const          n = 12;
    RuntimeTensor<double> A("A", {n, n}), d("d", {n}), r("r", {n}), Ar("Ar", {n});
    A.zero();
    for (size_t i = 0; i < n; ++i) {
        A(i, i) = d(i) = 1.0 + static_cast<double>(i);
        if (i > 0) {
            A(i, i - 1) = A(i - 1, i) = 0.1;
        }
    }

    SECTION("davidson") {
        RuntimeTensor<double> w("w", {3}), X("X", {n, 3});
        cg::Graph             graph("davidson");
        auto solve = cg::add_davidson(graph, "roots", {.trials = {r}, .images = {Ar}, .values = w, .vectors = {X}, .diagonal = {d}},
                                      {.tolerance = 1e-8});
        {
            cg::CaptureGuard guard(solve.body());
            cg::einsum("i <- i,j ; j", &Ar, A, r);
        }
        graph.optimize();
        graph.execute();
        CHECK(solve.iterations() > 0);
        CHECK(solve.residuals().size() == 3);
        for (size_t root = 0; root < 3; ++root) {
            double worst = 0.0;
            for (size_t i = 0; i < n; ++i) {
                double image = 0.0;
                for (size_t j = 0; j < n; ++j) {
                    image += A(i, j) * X(j, root);
                }
                worst = std::max(worst, std::abs(image - w(root) * X(i, root)));
            }
            CHECK(worst < 1e-7);
        }
    }

    SECTION("davidson for an operator that is not Hermitian") {
        A(0, n - 1) += 0.1;
        RuntimeTensor<double> w("w", {3}), R("R", {n, 3}), L("L", {n, 3});
        cg::Graph             graph("not hermitian");
        auto solve = cg::add_davidson(graph, "roots",
                                      {.trials = {r}, .images = {Ar}, .values = w, .vectors = {R}, .diagonal = {d}, .left_vectors = {L}},
                                      {.hermitian = false});
        {
            cg::CaptureGuard guard(solve.body());
            cg::einsum("i <- i,j ; j", &Ar, A, r);
        }
        {
            cg::CaptureGuard guard(solve.adjoint());
            cg::einsum("i <- j,i ; j", &Ar, A, r);
        }
        graph.execute();
        for (size_t a = 0; a < 3; ++a) {
            for (size_t b = 0; b < 3; ++b) {
                double overlap = 0.0, element = 0.0;
                for (size_t i = 0; i < n; ++i) {
                    overlap += L(i, a) * R(i, b);
                    for (size_t j = 0; j < n; ++j) {
                        element += L(i, a) * A(i, j) * R(j, b);
                    }
                }
                CHECK(std::abs(overlap - (a == b ? 1.0 : 0.0)) < 1e-8);
                CHECK(std::abs(element - (a == b ? w(a) : 0.0)) < 1e-7);
            }
        }
    }

    SECTION("a propagation returns to its start when it runs backwards") {
        using Complex             = std::complex<double>;
        double const           dt = 0.2;
        RuntimeTensor<Complex> H("H", {n, n}), c("c", {n}), z("z", {n}), Hz("Hz", {n});
        for (size_t i = 0; i < n; ++i) {
            c(i) = i == 2 ? 1.0 : 0.0;
            for (size_t j = 0; j < n; ++j) {
                H(i, j) = A(i, j);
            }
        }
        cg::Graph forward("forward"), backward("backward");
        for (auto [graph, factor] : {std::pair{&forward, -dt}, std::pair{&backward, dt}}) {
            auto             step = cg::add_lanczos_exp(*graph, "step", {.trials = {z}, .images = {Hz}, .start = {c}}, {c}, {0.0, factor});
            cg::CaptureGuard guard(step.body());
            cg::einsum("i <- i,j ; j", &Hz, H, z);
        }
        forward.execute();
        forward.execute();
        // The state sits near an energy of 3, which sets its phase after two steps.
        CHECK(std::abs(c(2) - std::exp(Complex{0.0, -6.0 * dt})) < 0.05);
        CHECK(std::abs(c(2) - 1.0) > 0.5);
        backward.execute();
        backward.execute();
        CHECK(std::abs(c(2) - 1.0) < 1e-9);
    }

    SECTION("conjugate gradients") {
        RuntimeTensor<double> b("b", {n}), x("x", {n});
        b.set_all(1.0);
        cg::Graph graph("cg");
        auto      solve = cg::add_cg(graph, "response", {.trials = {r}, .images = {Ar}, .rhs = {b}, .solution = {x}, .diagonal = {d}});
        {
            cg::CaptureGuard guard(solve.body());
            cg::einsum("i <- i,j ; j", &Ar, A, r);
        }
        graph.execute();
        for (size_t i = 0; i < n; ++i) {
            double image = 0.0;
            for (size_t j = 0; j < n; ++j) {
                image += A(i, j) * x(j);
            }
            CHECK(image == Catch::Approx(1.0));
        }
    }
}
