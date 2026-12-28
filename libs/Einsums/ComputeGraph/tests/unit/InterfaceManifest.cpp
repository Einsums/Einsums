//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

/// @file InterfaceManifest.cpp
/// @brief The graph's named interface: what it declares, and what binding to it enforces.
///
/// ``is_intermediate`` already partitions a graph's handles into "storage the graph made
/// for itself" and everything else. @ref einsums::compute_graph::Graph::manifest turns the
/// second half into a contract with names, types, spaces, and ownership scopes, and
/// @ref einsums::compute_graph::Graph::bind is what a caller satisfies it with.
///
/// The manifest is a TOP-LEVEL feature. A Loop body and a Conditional branch hold
/// deliberately fresh, default handles (see MetadataBoundary.cpp), so they have no
/// interface of their own and nothing here descends into one.

#include <Einsums/ComputeGraph.hpp>
#include <Einsums/ComputeGraph/GraphIR.hpp>
#include <Einsums/Tensor/RuntimeTensor.hpp>
#include <Einsums/Tensor/Tensor.hpp>
#include <Einsums/TensorUtilities/CreateRandomTensor.hpp>
#include <Einsums/TensorUtilities/CreateZeroTensor.hpp>
#include <Einsums/Testing/ReferenceEinsum.hpp>
#include <Einsums/Testing/TensorCompare.hpp>

#include <algorithm>
#include <cmath>
#include <deque>
#include <memory>
#include <random>
#include <string>
#include <tuple>
#include <vector>

#include "GraphBackdoor.hpp"

#include <Einsums/Testing.hpp>

using namespace einsums;
namespace cg = einsums::compute_graph;

namespace {

/// The entry named @p name, or a failed REQUIRE naming what the manifest does hold.
cg::ManifestEntry const &entry_named(cg::InterfaceManifest const &contract, std::string const &name) {
    cg::ManifestEntry const *entry = contract.find(name);
    if (entry == nullptr) {
        std::string known;
        for (auto const &n : contract.names()) {
            known += (known.empty() ? "" : ", ") + n;
        }
        INFO("manifest holds: [" << known << "]");
        FAIL("no manifest entry named '" << name << "'");
    }
    return *entry;
}

/// Whether the manifest holds an entry of that name at all.
bool has_entry(cg::InterfaceManifest const &contract, std::string const &name) {
    return contract.find(name) != nullptr;
}

} // namespace

// ── The interface a captured graph declares ────────────────────────────────

TEST_CASE("Manifest - a captured graph names its operands and hides its intermediates", "[ComputeGraph][Manifest]") {
    auto A = create_random_tensor<double>("A", 4, 3);
    auto B = create_random_tensor<double>("B", 3, 5);
    auto C = create_zero_tensor<double>("C", 4, 5);

    cg::Graph graph("manifest_basic");
    auto     &tmp = graph.create_tensor<double, 2>("tmp", 4, 5);
    {
        cg::CaptureGuard const guard(graph);
        cg::einsum("ik;kj->ij", &tmp, A, B);
        cg::permute("ij <- ij", 0.0, &C, 1.0, tmp);
    }

    auto const contract = graph.manifest();

    REQUIRE(has_entry(contract, "A"));
    REQUIRE(has_entry(contract, "B"));
    REQUIRE(has_entry(contract, "C"));

    // The graph made ``tmp`` for itself. It is not part of anybody's contract.
    REQUIRE_FALSE(has_entry(contract, "tmp"));

    auto const &a = entry_named(contract, "A");
    REQUIRE(a.direction == cg::ManifestDirection::Input);
    REQUIRE(a.dtype == packed_gemm::ScalarType::Float64);
    REQUIRE(a.rank == 2);
    REQUIRE(a.dims == std::vector<std::size_t>{4, 3});
    REQUIRE(a.scope == cg::TensorOwnership::Graph);
    REQUIRE(a.spaces.empty());
    REQUIRE_FALSE(a.spaces_inferred);

    REQUIRE(entry_named(contract, "C").direction == cg::ManifestDirection::Output);

    // Inputs and outputs are the two halves of one set, and an Output is not in
    // the input half.
    REQUIRE(contract.size() == 3);
    REQUIRE_FALSE(std::ranges::any_of(contract.inputs, [](auto const &e) { return e.name == "C"; }));
}

TEST_CASE("Manifest - a slot both read and written is InOut and appears in both halves", "[ComputeGraph][Manifest]") {
    auto A = create_random_tensor<double>("A", 4, 4);
    auto C = create_zero_tensor<double>("C", 4, 4);

    cg::Graph graph("manifest_inout");
    {
        cg::CaptureGuard const guard(graph);
        cg::permute("ij <- ij", 0.0, &C, 1.0, A);
        cg::scale(2.0, &C); // reads C and writes it back
    }

    auto const  contract = graph.manifest();
    auto const &c        = entry_named(contract, "C");
    REQUIRE(c.direction == cg::ManifestDirection::InOut);

    REQUIRE(std::ranges::any_of(contract.inputs, [](auto const &e) { return e.name == "C"; }));
    REQUIRE(std::ranges::any_of(contract.outputs, [](auto const &e) { return e.name == "C"; }));

    // An InOut slot is one slot, however many halves hold a copy of it.
    REQUIRE(contract.size() == 2);
    REQUIRE(contract.entries().size() == 2);
}

TEST_CASE("Manifest - a registered tensor no node touches is not part of the interface", "[ComputeGraph][Manifest]") {
    auto A         = create_random_tensor<double>("A", 4, 4);
    auto C         = create_zero_tensor<double>("C", 4, 4);
    auto spectator = create_random_tensor<double>("spectator", 4, 4);

    cg::Graph graph("manifest_spectator");
    // Registering a handle is not using it: this is how a caller attaches
    // metadata (spaces) before any op exists, and it must not manufacture a
    // contract entry out of nothing.
    (void)graph.register_operand(spectator);
    {
        cg::CaptureGuard const guard(graph);
        cg::permute("ij <- ij", 0.0, &C, 1.0, A);
    }

    auto const contract = graph.manifest();
    REQUIRE(has_entry(contract, "A"));
    REQUIRE_FALSE(has_entry(contract, "spectator"));
}

TEST_CASE("Manifest - entries come back in a deterministic name order", "[ComputeGraph][Manifest]") {
    auto zulu  = create_random_tensor<double>("zulu", 4, 4);
    auto alpha = create_random_tensor<double>("alpha", 4, 4);
    auto mike  = create_zero_tensor<double>("mike", 4, 4);

    cg::Graph graph("manifest_order");
    {
        cg::CaptureGuard const guard(graph);
        cg::einsum("ik;kj->ij", &mike, zulu, alpha);
    }

    // Capture order was zulu, alpha, mike; the manifest is by name regardless,
    // because a serializer and a test both need one answer and not an
    // id-numbering artifact.
    REQUIRE(graph.manifest().names() == std::vector<std::string>{"alpha", "mike", "zulu"});

    // And it is stable across calls.
    REQUIRE(graph.manifest().names() == graph.manifest().names());
}

TEST_CASE("Manifest - two interface tensors of one name is an error at manifest time", "[ComputeGraph][Manifest]") {
    auto first  = create_random_tensor<double>("A", 4, 4);
    auto second = create_random_tensor<double>("A", 4, 4);
    auto C      = create_zero_tensor<double>("C", 4, 4);

    cg::Graph graph("manifest_dupes");
    {
        cg::CaptureGuard const guard(graph);
        cg::einsum("ik;kj->ij", &C, first, second);
    }

    // Binding is by name. An ambiguity has to be reported where it is
    // diagnosable, not silently resolved to whichever entry a lookup reaches.
    REQUIRE_THROWS_WITH(graph.manifest(), Catch::Matchers::ContainsSubstring("both named 'A'"));
}

// ── Ownership scope ────────────────────────────────────────────────────────

TEST_CASE("Manifest - a workspace tensor is workspace-scoped in a stage's manifest", "[ComputeGraph][Manifest]") {
    cg::Workspace ws("scopes");
    auto         &eri = ws.declare_zero_tensor<double, 2>("eri", 4, 4);
    auto         &out = ws.declare_zero_tensor<double, 2>("out", 4, 4);

    // The declaring scope stamps its own canonical handle...
    REQUIRE(ws.tensor_handles().front().ownership == cg::TensorOwnership::Workspace);

    cg::Pipeline pipe("scoped");
    pipe.set_workspace(ws);
    auto &carried = pipe.declare_zero_tensor<double, 2>("carried", 4, 4);

    cg::Graph *stage = nullptr;
    {
        stage = &pipe.add_stage("s");
        cg::CaptureGuard const guard(*stage);
        cg::einsum("ik;kj->ij", &out, eri, carried);
    }
    ws.materialize_all();

    auto const contract = stage->manifest();
    // ... and the scope survives the boundary where the stage graph builds its
    // OWN handle for the same tensor, which is the only reason a scope table exists.
    REQUIRE(entry_named(contract, "eri").scope == cg::TensorOwnership::Workspace);
    REQUIRE(entry_named(contract, "out").scope == cg::TensorOwnership::Workspace);
    REQUIRE(entry_named(contract, "carried").scope == cg::TensorOwnership::Pipeline);
}

TEST_CASE("Manifest - a workspace associated after the stage was added still reaches it", "[ComputeGraph][Manifest]") {
    cg::Workspace ws("late");
    auto         &eri = ws.declare_zero_tensor<double, 2>("eri", 4, 4);
    auto         &out = ws.declare_zero_tensor<double, 2>("out", 4, 4);

    cg::Pipeline pipe("late_pipe");

    cg::Graph *stage = nullptr;
    {
        stage = &pipe.add_stage("s");
        cg::CaptureGuard const guard(*stage);
        cg::permute("ij <- ij", 0.0, &out, 1.0, eri);
    }

    // Order of setup calls is not something a caller should have to get right.
    pipe.set_workspace(ws);
    ws.materialize_all();

    REQUIRE(stage->manifest().find("eri")->scope == cg::TensorOwnership::Workspace);
}

TEST_CASE("Manifest - a graph-declared tensor is graph-scoped and an intermediate is absent", "[ComputeGraph][Manifest]") {
    auto A = create_random_tensor<double>("A", 4, 4);

    cg::Graph graph("graph_scope");
    auto     &result  = graph.declare_tensor<double, 2>("result", 4, 4);
    auto     &scratch = graph.scratch<double, 2>("scratch", 4, 4);
    {
        cg::CaptureGuard const guard(graph);
        cg::permute("ij <- ij", 0.0, &scratch, 1.0, A);
        cg::permute("ij <- ij", 0.0, &result, 1.0, scratch);
    }

    auto const contract = graph.manifest();
    REQUIRE(entry_named(contract, "result").scope == cg::TensorOwnership::Graph);
    REQUIRE_FALSE(has_entry(contract, "scratch"));
}

// ── Index spaces ───────────────────────────────────────────────────────────

TEST_CASE("Manifest - spaces round-trip as names, with the inferred flag", "[ComputeGraph][Manifest][Spaces]") {
    cg::SpaceRegistry registry;
    auto const        occ  = registry.register_space(cg::make_index_space("occ", "no", 8.0));
    auto const        virt = registry.register_space(cg::make_index_space("virt", "nv", 40.0));

    auto A = create_random_tensor<double>("A", 4, 3);
    auto B = create_random_tensor<double>("B", 3, 5);
    auto C = create_zero_tensor<double>("C", 4, 5);

    cg::Graph graph("manifest_spaces");
    graph.set_space_registry(registry);
    {
        cg::CaptureGuard const guard(graph);
        cg::einsum("ik;kj->ij", &C, A, B);
    }
    graph.annotate_spaces(A, {occ, virt});

    // An inference is only as good as the declarations it came from, and the
    // manifest has to carry that distinction across a save.
    cg::TensorId const b_id = graph.live_tensor_id_by_ptr(&B, {});
    // On a manifest entry, which infer_spaces refuses: the state a saved inference reloads as.
    cg::detail::GraphBackdoor::tensor(graph, b_id).spaces          = {virt, occ};
    cg::detail::GraphBackdoor::tensor(graph, b_id).spaces_inferred = true;

    auto const contract = graph.manifest();

    auto const &a = entry_named(contract, "A");
    // NAMES, not SpaceIds: an id is a handle into the registry that issued it.
    REQUIRE(a.spaces == std::vector<std::string>{"occ", "virt"});
    REQUIRE_FALSE(a.spaces_inferred);

    auto const &b = entry_named(contract, "B");
    REQUIRE(b.spaces == std::vector<std::string>{"virt", "occ"});
    REQUIRE(b.spaces_inferred);

    // Unannotated is a legal state and reads as empty, not as an error.
    REQUIRE(entry_named(contract, "C").spaces.empty());
}

TEST_CASE("Manifest - an unnamed axis is a hole and a foreign SpaceId is an error naming the tensor", "[ComputeGraph][Manifest][Spaces]") {
    cg::SpaceRegistry registry;
    auto const        occ = registry.register_space(cg::make_index_space("occ", "no", 8.0));

    auto A = create_random_tensor<double>("A", 4, 4);
    auto C = create_zero_tensor<double>("C", 4, 4);

    cg::Graph graph("manifest_bad_space");
    graph.set_space_registry(registry);
    {
        cg::CaptureGuard const guard(graph);
        cg::permute("ij <- ij", 0.0, &C, 1.0, A);
    }
    graph.annotate_spaces(A, {occ, occ});

    // A default-constructed SpaceId in a populated annotation is an axis NOBODY HAS NAMED, and
    // the premise this case was written on is the one that had to be narrowed. It read such a
    // slot as a corrupted annotation, on the argument that a caller handing over a whole vector
    // has said something about every axis. That argument is about the vector a caller passes to
    // annotate_spaces, which still refuses a hole; it is not about the handle, where
    // annotate_space_axis makes a hole on purpose, for a tensor mixing axes over a space with
    // axes whose extent means nothing chemically. The manifest cannot tell the two apart from
    // the id alone, so it reports the hole as the empty name rather than refusing a graph the
    // public API can build.
    cg::TensorId const a_id                                  = graph.live_tensor_id_by_ptr(&A, {});
    cg::detail::GraphBackdoor::tensor(graph, a_id).spaces[1] = cg::SpaceId{};

    auto const  contract = graph.manifest();
    auto const *entry    = contract.find("A");
    REQUIRE(entry != nullptr);
    REQUIRE(entry->spaces == std::vector<std::string>{"occ", ""});

    // A VALID id past the end of this graph's registry is the other thing entirely: a graph
    // carrying somebody else's ids, which nothing can resolve and which no tolerant lookup
    // should quietly report as an unannotated axis.
    cg::SpaceRegistry elsewhere;
    elsewhere.register_space(cg::make_index_space("other_a", "a", 1.0));
    elsewhere.register_space(cg::make_index_space("other_b", "b", 1.0));
    elsewhere.register_space(cg::make_index_space("other_c", "c", 1.0));
    cg::detail::GraphBackdoor::tensor(graph, a_id).spaces[1] = elsewhere.ids().back();
    REQUIRE_THROWS_WITH(graph.manifest(), Catch::Matchers::ContainsSubstring("'A'"));
}

// ── bind ───────────────────────────────────────────────────────────────────

TEST_CASE("Manifest - bind repoints the graph at fresh storage and it replays the same numbers", "[ComputeGraph][Manifest][Bind]") {
    auto A = create_random_tensor<double>("A", 4, 3);
    auto B = create_random_tensor<double>("B", 3, 5);
    auto C = create_zero_tensor<double>("C", 4, 5);

    cg::Graph graph("bind_replay");
    {
        cg::CaptureGuard const guard(graph);
        cg::einsum("ik;kj->ij", &C, A, B);
    }
    graph.execute();

    auto A2 = create_zero_tensor<double>("A", 4, 3);
    auto B2 = create_zero_tensor<double>("B", 3, 5);
    auto C2 = create_zero_tensor<double>("C", 4, 5);
    A2      = A;
    B2      = B;

    graph.bind("A", A2, "B", B2, "C", C2);
    graph.execute();

    for (std::size_t i = 0; i < 4; ++i) {
        for (std::size_t j = 0; j < 5; ++j) {
            REQUIRE(std::abs(C2(i, j) - C(i, j)) < 1e-14);
        }
    }
}

TEST_CASE("Manifest - bind rejects a name the interface does not hold, and lists what it does", "[ComputeGraph][Manifest][Bind]") {
    auto A = create_random_tensor<double>("A", 4, 4);
    auto C = create_zero_tensor<double>("C", 4, 4);

    cg::Graph graph("bind_unknown");
    {
        cg::CaptureGuard const guard(graph);
        cg::permute("ij <- ij", 0.0, &C, 1.0, A);
    }

    auto other = create_random_tensor<double>("other", 4, 4);
    REQUIRE_THROWS_WITH(graph.bind("nope", other), Catch::Matchers::ContainsSubstring("Known names:") &&
                                                       Catch::Matchers::ContainsSubstring("A") && Catch::Matchers::ContainsSubstring("C"));
}

TEST_CASE("Manifest - bind rejects a dtype, rank, or dim the interface does not declare", "[ComputeGraph][Manifest][Bind]") {
    auto A = create_random_tensor<double>("A", 4, 3);
    auto B = create_random_tensor<double>("B", 3, 5);
    auto C = create_zero_tensor<double>("C", 4, 5);

    cg::Graph graph("bind_shape");
    {
        cg::CaptureGuard const guard(graph);
        cg::einsum("ik;kj->ij", &C, A, B);
    }

    SECTION("dtype") {
        auto wrong = create_random_tensor<float>("A", 4, 3);
        REQUIRE_THROWS_WITH(graph.bind("A", wrong), Catch::Matchers::ContainsSubstring("dtype mismatch") &&
                                                        Catch::Matchers::ContainsSubstring("float32") &&
                                                        Catch::Matchers::ContainsSubstring("float64"));
    }
    SECTION("rank") {
        auto wrong = create_random_tensor<double>("A", 4, 3, 2);
        REQUIRE_THROWS_WITH(graph.bind("A", wrong), Catch::Matchers::ContainsSubstring("rank mismatch"));
    }
    SECTION("dim") {
        auto wrong = create_random_tensor<double>("A", 4, 7);
        REQUIRE_THROWS_WITH(graph.bind("A", wrong), Catch::Matchers::ContainsSubstring("dim 1 mismatch"));
    }
}

TEST_CASE("Manifest - bind rejects an index-space annotation the interface disagrees with", "[ComputeGraph][Manifest][Bind][Spaces]") {
    cg::SpaceRegistry registry;
    auto const        occ  = registry.register_space(cg::make_index_space("occ", "no", 8.0));
    auto const        virt = registry.register_space(cg::make_index_space("virt", "nv", 40.0));

    auto A = create_random_tensor<double>("A", 4, 4);
    auto C = create_zero_tensor<double>("C", 4, 4);

    cg::Graph graph("bind_spaces");
    graph.set_space_registry(registry);
    {
        cg::CaptureGuard const guard(graph);
        cg::permute("ij <- ij", 0.0, &C, 1.0, A);
    }
    graph.annotate_spaces(A, {occ, virt});

    auto wrong = create_random_tensor<double>("A", 4, 4);
    graph.annotate_spaces(wrong, {virt, occ});
    REQUIRE_THROWS_WITH(graph.bind("A", wrong), Catch::Matchers::ContainsSubstring("index-space mismatch"));

    // A tensor the graph has never annotated has nothing to check: annotations
    // live on handles, not on tensors, and silence is the documented behaviour.
    auto unannotated = create_random_tensor<double>("A", 4, 4);
    REQUIRE_NOTHROW(graph.bind("A", unannotated));
}

TEST_CASE("Manifest - bind may be partial and reports what is still unbound", "[ComputeGraph][Manifest][Bind]") {
    auto A = create_random_tensor<double>("A", 4, 3);
    auto B = create_random_tensor<double>("B", 3, 5);
    auto C = create_zero_tensor<double>("C", 4, 5);

    cg::Graph graph("bind_partial");
    {
        cg::CaptureGuard const guard(graph);
        cg::einsum("ik;kj->ij", &C, A, B);
    }

    REQUIRE(graph.unbound_manifest_entries() == std::vector<std::string>{"A", "B", "C"});

    auto A2 = create_random_tensor<double>("A", 4, 3);
    graph.bind("A", A2);
    REQUIRE(graph.unbound_manifest_entries() == std::vector<std::string>{"B", "C"});

    // Partial rebinding is a supported thing to do to a live graph, so bind
    // does not insist; a loader is the component that will.
    REQUIRE_NOTHROW(graph.execute());

    graph.clear_bindings();
    REQUIRE(graph.unbound_manifest_entries().size() == 3);
}

TEST_CASE("Manifest - a bound slot keeps its interface name, not the bound tensor's", "[ComputeGraph][Manifest][Bind]") {
    auto A = create_random_tensor<double>("A", 4, 4);
    auto C = create_zero_tensor<double>("C", 4, 4);

    cg::Graph graph("bind_names");
    {
        cg::CaptureGuard const guard(graph);
        cg::permute("ij <- ij", 0.0, &C, 1.0, A);
    }

    // rebind renames the HANDLE after the tensor it now points at, which is
    // right for a handle and wrong for a contract: a replay loop that binds the
    // same slot twice would find the name gone after the first pass.
    auto first = create_random_tensor<double>("something_else", 4, 4);
    graph.bind("A", first);
    REQUIRE(graph.manifest().names() == std::vector<std::string>{"A", "C"});

    auto second = create_random_tensor<double>("yet_another", 4, 4);
    REQUIRE_NOTHROW(graph.bind("A", second));
    graph.execute();

    for (std::size_t i = 0; i < 4; ++i) {
        for (std::size_t j = 0; j < 4; ++j) {
            REQUIRE(std::abs(C(i, j) - second(i, j)) < 1e-14);
        }
    }
}

// ── Aliasing across a bind ─────────────────────────────────────────────────

TEST_CASE("Manifest - binding one tensor to two input slots is rejected as undeclared aliasing", "[ComputeGraph][Manifest][Bind]") {
    auto A = create_random_tensor<double>("A", 4, 4);
    auto B = create_random_tensor<double>("B", 4, 4);
    auto C = create_zero_tensor<double>("C", 4, 4);

    cg::Graph graph("bind_alias_undeclared");
    {
        cg::CaptureGuard const guard(graph);
        cg::einsum("ik;kj->ij", &C, A, B);
    }

    auto const contract = graph.manifest();
    REQUIRE(entry_named(contract, "A").aliases_input == 0);
    REQUIRE(entry_named(contract, "B").aliases_input == 0);

    auto shared = create_random_tensor<double>("shared", 4, 4);
    graph.bind("A", shared);
    // Accepting this silently is exactly how a hazard edge between two slots
    // goes missing, which is the failure mode the full-cover alias bug had.
    REQUIRE_THROWS_WITH(graph.bind("B", shared), Catch::Matchers::ContainsSubstring("overlaps the storage") &&
                                                     Catch::Matchers::ContainsSubstring("declares no alias"));
}

TEST_CASE("Manifest - one bind may trade the tensors of two slots", "[ComputeGraph][Manifest][Bind]") {
    // Each slot was compared with what the other held before the bind, so handing both their new
    // tensors at once was refused as an undeclared alias.
    auto A = create_random_tensor<double>("A", 4, 4);
    auto B = create_random_tensor<double>("B", 4, 4);
    auto C = create_zero_tensor<double>("C", 4, 4);

    cg::Graph graph("bind_trade");
    {
        cg::CaptureGuard const guard(graph);
        cg::einsum("ik;kj->ij", &C, A, B);
    }

    auto first  = create_random_tensor<double>("first", 4, 4);
    auto second = create_random_tensor<double>("second", 4, 4);
    graph.bind("A", first, "B", second);
    graph.bind("A", second, "B", first);
    graph.execute();
    testing::require_tensors_close(C, testing::reference_einsum("i,j <- i,k ; k,j", second, first));

    // One slot at a time, the other still holds the tensor.
    CHECK_THROWS_WITH(graph.bind("A", first), Catch::Matchers::ContainsSubstring("name both in one bind"));

    // One tensor for both is still an alias nobody declared, and a refusal repoints nothing.
    auto third = create_random_tensor<double>("third", 4, 4);
    CHECK_THROWS_WITH(graph.bind("A", third, "B", third), Catch::Matchers::ContainsSubstring("declares no alias"));
    graph.execute();
    testing::require_tensors_close(C, testing::reference_einsum("i,j <- i,k ; k,j", second, first));
}

TEST_CASE("Manifest - a bind ignores the address of a destroyed tensor", "[ComputeGraph][Manifest][Bind]") {
    // A loop that makes its tensors afresh gets freed addresses back from malloc. The arena stands in
    // for malloc, so the reuse happens every time.
    auto A = create_random_tensor<double>("A", 4, 4);
    auto B = create_random_tensor<double>("B", 4, 4);
    auto C = create_zero_tensor<double>("C", 4, 4);

    cg::Graph graph("bind_reused_address");
    {
        cg::CaptureGuard const guard(graph);
        cg::einsum("ik;kj->ij", &C, A, B);
    }

    std::vector<double> arena(32);
    for (std::size_t i = 0; i < arena.size(); ++i) {
        arena[i] = 1.0 + static_cast<double>(i);
    }
    for (int pass = 0; pass < 3; ++pass) {
        bool const            odd = pass % 2 == 1;
        TensorView<double, 2> a_elements(arena.data() + (odd ? 16 : 0), Dim<2>{4, 4}, Stride<2>{1, 4});
        TensorView<double, 2> b_elements(arena.data() + (odd ? 0 : 16), Dim<2>{4, 4}, Stride<2>{1, 4});
        // The runtime view, because a TensorView cannot tell the graph it was destroyed.
        RuntimeTensorView<double> a(a_elements), b(b_elements);
        REQUIRE_NOTHROW(graph.bind("A", a));
        REQUIRE_NOTHROW(graph.bind("B", b));
        graph.execute();
        testing::require_tensors_close(C, testing::reference_einsum("i,j <- i,k ; k,j", a_elements, b_elements));
    }
}

TEST_CASE("Manifest - scalar results of one kind get names of their own", "[ComputeGraph][Manifest][Bind]") {
    // Every cg::dot called its result "dot_result", so a graph with two of them had no manifest and
    // refused every bind, even of an operand neither dot read.
    auto A = create_random_tensor<double>("A", 4, 4);
    auto B = create_random_tensor<double>("B", 4, 4);

    double    first = 0.0, second = 0.0, norm_a = 0.0, norm_b = 0.0;
    cg::Graph graph("two_dots");
    {
        cg::CaptureGuard const guard(graph);
        cg::dot(&first, A, A);
        cg::dot(&second, A, B);
        cg::norm(&norm_a, linear_algebra::Norm::FROBENIUS, A);
        cg::norm(&norm_b, linear_algebra::Norm::FROBENIUS, B);
    }
    {
        // The same scalar captured again is the same slot.
        cg::CaptureGuard const guard(graph);
        cg::dot(&second, A, B);
    }
    REQUIRE(graph.manifest().names() == std::vector<std::string>{"A", "B", "dot_result", "dot_result_2", "norm_result", "norm_result_2"});

    auto   A2    = create_random_tensor<double>("A2", 4, 4);
    double moved = 0.0;
    graph.bind("A", A2);
    graph.bind_scalar("dot_result_2", &moved);
    graph.execute();

    double want = 0.0;
    for (std::size_t i = 0; i < 4; ++i) {
        for (std::size_t j = 0; j < 4; ++j) {
            want += A2(i, j) * B(i, j);
        }
    }
    CHECK(std::abs(moved - want) < 1e-12);
}

TEST_CASE("Manifest - numbered scalar results survive a save, and a loop body's gets its own", "[ComputeGraph][Manifest][Bind]") {
    auto A = create_random_tensor<double>("A", 4, 4);
    auto B = create_random_tensor<double>("B", 4, 4);

    double first = 0.0, second = 0.0;
    SECTION("saved and loaded") {
        cg::Graph graph("saved_dots");
        {
            cg::CaptureGuard const guard(graph);
            cg::dot(&first, A, A);
            cg::dot(&second, A, B);
        }
        graph.execute();

        auto const text = cg::save_graph_string(graph);
        REQUIRE(text.has_value());
        auto loaded = cg::load_graph_string(*text);
        REQUIRE(loaded.has_value());

        double first_again = 0.0, second_again = 0.0;
        loaded->bind("A", A, "B", B);
        loaded->bind_scalar("dot_result", &first_again);
        loaded->bind_scalar("dot_result_2", &second_again);
        loaded->execute();
        CHECK(first_again == first);
        CHECK(second_again == second);
        CHECK(first != second);
    }
    SECTION("one in a loop body") {
        cg::Graph graph("body_dot");
        {
            cg::CaptureGuard const guard(graph);
            cg::dot(&first, A, A);
        }
        auto &body = graph.add_loop("once", 1, [](std::size_t) { return false; });
        {
            cg::CaptureGuard const guard(body);
            cg::dot(&second, A, B);
        }
        auto const names = graph.manifest().names();
        CHECK(std::ranges::count(names, "dot_result") == 1);

        auto A2 = create_random_tensor<double>("A2", 4, 4);
        graph.bind("A", A2);
        graph.execute();
        double want = 0.0;
        for (std::size_t i = 0; i < 4; ++i) {
            for (std::size_t j = 0; j < 4; ++j) {
                want += A2(i, j) * B(i, j);
            }
        }
        CHECK(std::abs(second - want) < 1e-12);
    }
}

TEST_CASE("Manifest - a declared alias between two interface slots survives a bind", "[ComputeGraph][Manifest][Bind]") {
    // A view sliced OUTSIDE a capture reaches the graph as an ordinary operand
    // and is linked to its parent by link_alias_storage. Both ends are
    // caller-supplied, so both are manifest entries and the relation between
    // them is declarable.
    auto parent = create_random_tensor<double>("parent", 4, 4);
    auto slice  = parent(AllT{}, Range{0, 2});
    auto out    = create_zero_tensor<double>("out", 4, 2);

    cg::Graph graph("bind_alias_declared");
    {
        cg::CaptureGuard const guard(graph);
        cg::permute("ij <- ij", 0.0, &out, 1.0, slice);
        cg::scale(1.0, &parent);
    }

    auto const  contract   = graph.manifest();
    auto const &slice_name = slice.name();
    REQUIRE(has_entry(contract, slice_name));
    auto const &slice_entry  = entry_named(contract, slice_name);
    auto const &parent_entry = entry_named(contract, "parent");
    REQUIRE(slice_entry.aliases_input == parent_entry.id);

    auto parent2 = create_random_tensor<double>("parent", 4, 4);
    auto slice2  = parent2(AllT{}, Range{0, 2});
    // The two share a base address, and the manifest says they are allowed to.
    REQUIRE(static_cast<void const *>(slice2.data()) == static_cast<void const *>(parent2.data()));
    REQUIRE_NOTHROW(graph.bind("parent", parent2));
    REQUIRE_NOTHROW(graph.bind(slice_name, slice2));

    // Span OVERLAP, not base-address identity, is what the check now tests; two
    // overlapping slices with different bases are caught too. See
    // AliasStructural.cpp for that case and for the link the acceptance installs.
}

// ── Control flow: the manifest stops at the body boundary ──────────────────

TEST_CASE("Manifest - a loop body's own intermediates do not leak into the parent's interface", "[ComputeGraph][Manifest]") {
    auto A = create_random_tensor<double>("A", 4, 4);
    auto C = create_zero_tensor<double>("C", 4, 4);

    cg::Graph graph("manifest_loop");
    {
        cg::CaptureGuard const guard(graph);
        cg::permute("ij <- ij", 0.0, &C, 1.0, A);
    }

    auto &body       = graph.add_loop("halve", 2, cg::PredExpr::iteration(cg::CmpOp::Lt, cg::BoundExpr{1}));
    auto &body_local = body.create_tensor<double, 2>("body_local", 4, 4);
    {
        cg::CaptureGuard const guard(body);
        cg::permute("ij <- ij", 0.0, &body_local, 1.0, C);
        cg::scale(0.5, &C);
    }

    auto const contract = graph.manifest();

    // The parent hands C to the body, so C stays part of the parent's contract...
    REQUIRE(has_entry(contract, "C"));
    REQUIRE(entry_named(contract, "C").direction == cg::ManifestDirection::InOut);

    // ... but storage the body made for itself is the body's business. The
    // handle effective-IO registers for it in the parent is a copy of the
    // body's, is_intermediate and all.
    REQUIRE_FALSE(has_entry(contract, "body_local"));

    graph.execute();
}

TEST_CASE("Manifest - a bind reaches the slots inside a loop body", "[ComputeGraph][Manifest][Bind]") {
    auto A = create_random_tensor<double>("A", 4, 4);
    auto C = create_zero_tensor<double>("C", 4, 4);

    cg::Graph graph("bind_into_body");
    // Every operation lives in the BODY, so a bind that does not reach through the boundary
    // repoints the parent's slots and changes nothing about what actually runs.
    auto &body = graph.add_loop("once", 1, cg::PredExpr::iteration(cg::CmpOp::Lt, cg::BoundExpr{0}));
    {
        cg::CaptureGuard const guard(body);
        cg::permute("ij <- ij", 0.0, &C, 1.0, A);
    }
    graph.execute();

    auto A2 = create_random_tensor<double>("A", 4, 4);
    auto C2 = create_zero_tensor<double>("C", 4, 4);

    graph.bind("A", A2, "C", C2);
    graph.execute();

    // C2 holds the new problem's answer, and C still holds the old one. Before the identity
    // fix in rebind_impl this wrote the OLD C on every replay: capture ADOPTS an operand, so
    // the parent and the body hold two different stand-ins for one caller tensor, and the
    // descent compared stand-in addresses that can never be equal across the boundary.
    for (std::size_t i = 0; i < 4; ++i) {
        for (std::size_t j = 0; j < 4; ++j) {
            REQUIRE(std::abs(C2(i, j) - A2(i, j)) < 1e-14);
            REQUIRE(std::abs(C(i, j) - A(i, j)) < 1e-14);
        }
    }
}

// ── serializability_report descends into bodies ────────────────────────────

TEST_CASE("Manifest - serializability_report reports a blocker inside a loop body", "[ComputeGraph][ExecutorBuilder]") {
    auto A = create_random_tensor<double>("A", 4, 4);
    auto C = create_zero_tensor<double>("C", 4, 4);

    cg::Graph graph("report_recursive");
    {
        cg::CaptureGuard const guard(graph);
        cg::permute("ij <- ij", 0.0, &C, 1.0, A);
    }

    // A data-shaped condition, so the Loop node itself reports clean. Under the
    // flat report that made the body unreachable AND unreported, which is the
    // thing this recursion exists to fix.
    auto &body = graph.add_loop("inner", 1, cg::PredExpr::always(false));
    {
        cg::CaptureGuard const guard(body);
        cg::element_transform(&C, [](double v) { return v + 1.0; });
    }

    auto const report = graph.serializability_report();
    REQUIRE(report.size() == 1);
    REQUIRE(report.front().kind_name == "ElementTransform");
    REQUIRE_THAT(report.front().subgraph_path, Catch::Matchers::ContainsSubstring("loop(") && Catch::Matchers::ContainsSubstring("inner"));
}

TEST_CASE("Manifest - serializability_report reports a blocker inside a conditional branch", "[ComputeGraph][ExecutorBuilder]") {
    auto A = create_random_tensor<double>("A", 4, 4);
    auto C = create_zero_tensor<double>("C", 4, 4);

    cg::Graph graph("report_branch");
    {
        cg::CaptureGuard const guard(graph);
        cg::permute("ij <- ij", 0.0, &C, 1.0, A);
    }

    auto [then_g, else_g] = graph.add_conditional("branch", cg::PredExpr::always(true));
    {
        cg::CaptureGuard const guard(then_g);
        cg::scale(2.0, &C);
    }
    {
        cg::CaptureGuard const guard(else_g);
        cg::element_transform(&C, [](double v) { return v * 3.0; });
    }

    auto const report = graph.serializability_report();
    REQUIRE(report.size() == 1);
    REQUIRE(report.front().kind_name == "ElementTransform");
    REQUIRE_THAT(report.front().subgraph_path, Catch::Matchers::ContainsSubstring("else("));

    // A node of the graph itself carries no path, which is what makes the field
    // readable as "where, relative to what I asked about".
    cg::Graph flat("report_flat");
    {
        cg::CaptureGuard const guard(flat);
        cg::element_transform(&C, [](double v) { return v; });
    }
    REQUIRE(flat.serializability_report().front().subgraph_path.empty());
}

TEST_CASE("Manifest - one name over two handles of one buffer is one slot a bind supplies once", "[ComputeGraph][Manifest][Bind]") {
    // A capture identity is the tensor OBJECT's address, so two views of one buffer captured
    // into two different sub-graphs are two handles, and they carry the tensor's name twice.
    // Two factorization providers handed one collocation matrix are exactly that, and the
    // manifest used to refuse the graph, which made the caller give each provider a matrix of
    // its own and bind the same numbers twice.
    //
    // A NAME IS A SLOT. The entries fold, and the bind repoints every handle behind the name.
    auto M = create_random_tensor<double>("M", 4, 4);
    auto C = create_zero_tensor<double>("C", 4, 4);
    auto D = create_zero_tensor<double>("D", 4, 4);

    RuntimeTensorView<double> first{M};
    RuntimeTensorView<double> second{M};
    first.set_name("M");
    second.set_name("M");

    cg::Graph graph("two_handles_one_buffer");
    {
        auto                  &body = graph.add_setup("fit_a");
        cg::CaptureGuard const guard(body);
        cg::permute("ij <- ij", 0.0, &C, 1.0, first);
    }
    {
        auto                  &body = graph.add_setup("fit_b");
        cg::CaptureGuard const guard(body);
        cg::permute("ij <- ij", 0.0, &D, 1.0, second);
    }
    graph.topological_sort();

    // Two handles, one name, one buffer.
    cg::TensorId const id_first  = graph.find_tensor_id_by_ptr(&first);
    cg::TensorId const id_second = graph.find_tensor_id_by_ptr(&second);
    REQUIRE(id_first != 0);
    REQUIRE(id_second != 0);
    REQUIRE(id_first != id_second);

    auto const  contract = graph.manifest();
    auto const *entry    = contract.find("M");
    REQUIRE(entry != nullptr);
    REQUIRE(entry->also.size() == 1);
    REQUIRE(std::ranges::count(contract.names(), "M") == 1);

    // The payoff: the caller supplies it ONCE and both fits read what was supplied.
    auto N = create_random_tensor<double>("N", 4, 4);
    graph.bind("M", N, "C", C, "D", D);
    graph.execute();
    for (std::size_t i = 0; i < 4; ++i) {
        for (std::size_t j = 0; j < 4; ++j) {
            REQUIRE(C(i, j) == Catch::Approx(N(i, j)));
            REQUIRE(D(i, j) == Catch::Approx(N(i, j)));
        }
    }
}

TEST_CASE("Manifest - a handle nobody annotated folds into the slot rather than contradicting it",
          "[ComputeGraph][Manifest][Spaces][Bind]") {
    // The shape a pass produces, and the one that took the fold apart. A caller's vector is an
    // operand of the captured program AND the input of a setup body the pass emits, and the
    // pass hands it to the body wrapped in a view of its own, so the body's capture identity
    // is an object the parent has never seen and the parent mints a SECOND handle for it.
    //
    // Only one of the two is the handle the caller annotated, and the fold used to require
    // that the two say the same thing about spaces. Saying nothing is not saying something
    // different: an axis nobody has named is the hole annotate_space_axis exists to make, so
    // the slot takes the annotation the caller did write and the graph stays one slot.
    cg::SpaceRegistry registry;
    auto const        occ = registry.register_space(cg::make_index_space("occ", "no", 8.0));

    auto eps    = create_random_tensor<double>("eps", 4);
    auto scaled = create_zero_tensor<double>("scaled", 4);
    auto fitted = create_zero_tensor<double>("fitted", 4);

    cg::Graph graph("a_body_view_of_an_annotated_operand");
    graph.set_space_registry(registry);
    {
        cg::CaptureGuard const guard(graph);
        cg::permute("i <- i", 0.0, &scaled, 2.0, eps);
    }
    graph.annotate_spaces(eps, {occ});
    graph.annotate_dims(eps, {"no"});

    // What a pass holds: a view of the caller's vector, at an address the pass owns.
    RuntimeTensorView<double> held{eps};
    held.set_name("eps");
    {
        auto                  &body = graph.add_setup("quadrature");
        cg::CaptureGuard const guard(body);
        cg::permute("i <- i", 0.0, &fitted, 1.0, held);
    }
    graph.topological_sort();

    cg::TensorId const annotated = graph.find_tensor_id_by_ptr(&eps);
    cg::TensorId const minted    = graph.find_tensor_id_by_ptr(&held);
    REQUIRE(annotated != 0);
    REQUIRE(minted != 0);
    REQUIRE(annotated != minted);
    REQUIRE(graph.tensor_spaces(minted).empty());

    auto const contract = graph.manifest();
    REQUIRE(std::ranges::count(contract.names(), "eps") == 1);
    auto const &entry = entry_named(contract, "eps");
    REQUIRE(entry.also == std::vector<cg::TensorId>{minted});
    // The slot carries what the caller said, from whichever handle said it.
    REQUIRE(entry.spaces == std::vector<std::string>{"occ"});
    REQUIRE(entry.dim_symbols == std::vector<std::string>{"no"});

    // And the bind still reaches the body, which is what a slot standing over two handles is
    // for: it repoints both, so the fit reads what was supplied rather than what was captured.
    auto other = create_random_tensor<double>("other", 4);
    graph.bind("eps", other, "scaled", scaled, "fitted", fitted);
    graph.execute();
    for (std::size_t i = 0; i < 4; ++i) {
        REQUIRE(fitted(i) == Catch::Approx(other(i)));
    }
}

TEST_CASE("Manifest - a fold still refuses two different answers for one axis", "[ComputeGraph][Manifest][Spaces]") {
    // The relaxation above is about SILENCE, not about disagreement. Two handles over one
    // buffer whose annotations name different spaces on one axis have no answer a bind could
    // give, and the refusal is the same one two live buffers get.
    cg::SpaceRegistry registry;
    auto const        occ  = registry.register_space(cg::make_index_space("occ", "no", 8.0));
    auto const        virt = registry.register_space(cg::make_index_space("virt", "nv", 40.0));

    auto M = create_random_tensor<double>("M", 4);
    auto C = create_zero_tensor<double>("C", 4);
    auto D = create_zero_tensor<double>("D", 4);

    RuntimeTensorView<double> first{M};
    RuntimeTensorView<double> second{M};
    first.set_name("M");
    second.set_name("M");

    cg::Graph graph("two_answers_one_axis");
    graph.set_space_registry(registry);
    {
        auto                  &body = graph.add_setup("fit_a");
        cg::CaptureGuard const guard(body);
        cg::permute("i <- i", 0.0, &C, 1.0, first);
    }
    {
        auto                  &body = graph.add_setup("fit_b");
        cg::CaptureGuard const guard(body);
        cg::permute("i <- i", 0.0, &D, 1.0, second);
    }
    graph.topological_sort();

    graph.annotate_spaces(graph.find_tensor_id_by_ptr(&first), {occ});
    graph.annotate_spaces(graph.find_tensor_id_by_ptr(&second), {virt});

    REQUIRE_THROWS_WITH(graph.manifest(), Catch::Matchers::ContainsSubstring("'M'"));
}

TEST_CASE("Manifest - one name over two different buffers is still the ambiguity it was", "[ComputeGraph][Manifest]") {
    // The fold is about one slot standing over more than one handle, not about letting a name
    // mean two things. Two live buffers under one name have no answer a bind could give, so the
    // refusal stays and it says which two ids it is talking about.
    auto A = create_random_tensor<double>("shared", 4, 4);
    auto B = create_random_tensor<double>("shared", 4, 4);
    auto C = create_zero_tensor<double>("C", 4, 4);

    cg::Graph graph("two_buffers_one_name");
    {
        cg::CaptureGuard const guard(graph);
        cg::einsum("ij <- ik ; kj", 0.0, &C, 1.0, A, B);
    }

    REQUIRE_THROWS_WITH(graph.manifest(), Catch::Matchers::ContainsSubstring("'shared'"));
}

// Neither is allocated, so there is no storage to tell them apart by. They were folded into one slot,
// and one bind put both results in one buffer.
TEST_CASE("Manifest - two unallocated interface tensors of one name are not one slot", "[ComputeGraph][Manifest]") {
    auto const A = create_random_tensor<double>("A", 4, 4);
    cg::Graph  graph("manifest_deferred_dupes");
    auto      &X = graph.declare_tensor<double, 2>("tmp", 4, 4);
    auto      &Y = graph.declare_tensor<double, 2>("tmp", 4, 4);
    {
        cg::CaptureGuard const guard(graph);
        cg::axpby(1.0, A, 0.0, &X);
        cg::axpby(2.0, A, 0.0, &Y);
    }
    REQUIRE_THROWS_WITH(graph.manifest(), Catch::Matchers::ContainsSubstring("both named 'tmp'"));
}

// ── Reuse: a bind does not rebuild a manifest that has not changed ─────────

namespace {

/// Every field of a manifest, in order, for an exact comparison.
auto fields_of(cg::InterfaceManifest const &contract) {
    auto const row = [](cg::ManifestEntry const &e) {
        return std::tuple{e.name,        e.id,     e.direction,       e.dtype, e.rank,          e.dims,
                          e.dim_symbols, e.spaces, e.spaces_inferred, e.scope, e.aliases_input, e.also};
    };
    std::vector<decltype(row(contract.inputs.front()))> inputs, outputs;
    for (auto const &entry : contract.inputs) {
        inputs.push_back(row(entry));
    }
    for (auto const &entry : contract.outputs) {
        outputs.push_back(row(entry));
    }
    return std::pair{inputs, outputs};
}

} // namespace

TEST_CASE("Manifest - binding fresh storage reuses the manifest", "[ComputeGraph][Manifest][Bind]") {
    // A replay loop binds the same slots to new tensors of the same shape, which changes nothing the
    // manifest says; rebuilding it was half the cost of the bind.
    using cg::detail::GraphBackdoor;
    auto A = create_random_tensor<double>("A", 4, 3);
    auto B = create_random_tensor<double>("B", 3, 5);
    auto C = create_zero_tensor<double>("C", 4, 5);

    cg::Graph graph("manifest_reuse");
    {
        cg::CaptureGuard const guard(graph);
        cg::einsum("ik;kj->ij", &C, A, B);
    }

    auto const first = GraphBackdoor::interface_contract(graph);
    for (int problem = 0; problem < 3; ++problem) {
        auto A2 = create_random_tensor<double>("a tensor of another name", 4, 3);
        auto B2 = create_random_tensor<double>("and another", 3, 5);
        auto C2 = create_zero_tensor<double>("and a third", 4, 5);
        graph.clear_bindings();
        graph.bind("A", A2, "B", B2, "C", C2);
        CHECK(GraphBackdoor::interface_contract(graph) == first);
        graph.execute();
        einsums::testing::require_tensors_close(C2, einsums::testing::reference_einsum("ij <- ik ; kj", A2, B2));
    }
}

TEST_CASE("Manifest - a kept manifest is never one the graph has outgrown", "[ComputeGraph][Manifest][Bind]") {
    // Random edits, bound storage and extents among them, some made straight to a handle with no
    // version counter told. After each the manifest a bind would get equals one built afresh.
    using cg::detail::GraphBackdoor;
    auto const   seed = GENERATE(range(0U, 24U));
    std::mt19937 rng(seed);
    auto const   pick = [&](std::size_t n) { return std::uniform_int_distribution<std::size_t>(0, n - 1)(rng); };

    cg::SpaceRegistry                 registry;
    cg::SpaceId const                 virt = registry.register_space(cg::make_index_space("virt", "nv", 40.0));
    std::deque<RuntimeTensor<double>> pool; // Every tensor handed out, at a stable address.
    auto const                        fresh = [&](std::size_t rows, std::size_t cols) -> RuntimeTensor<double>                        &{
        auto &t = pool.emplace_back("t" + std::to_string(pool.size()), std::vector<std::size_t>{rows, cols});
        t.zero();
        return t;
    };

    std::size_t extent = 4;
    auto       &A      = fresh(extent, extent);
    auto       &B      = fresh(extent, extent);
    auto       &C      = fresh(extent, extent);
    cg::Graph   graph("manifest_fuzz");
    graph.set_space_registry(registry);
    {
        cg::CaptureGuard const guard(graph);
        cg::einsum("ik;kj->ij", &C, A, B);
        cg::scale(2.0, &C);
    }
    std::vector<cg::TensorId> const ids{graph.find_tensor_id_by_ptr(&A), graph.find_tensor_id_by_ptr(&B), graph.find_tensor_id_by_ptr(&C)};
    for (auto const id : ids) {
        REQUIRE(id != 0);
        graph.annotate_dims(id, {"n", "n"});
    }

    // By the names the slots have now: a slot no bind has pinned takes the name of what it is rebound to.
    auto const bind_all = [&] {
        auto const contract = GraphBackdoor::build_manifest(graph);
        auto const name     = [&](std::size_t slot) {
            auto const *entry = contract.find_by_id(ids[slot]);
            REQUIRE(entry != nullptr);
            return entry->name;
        };
        graph.bind(name(0), fresh(extent, extent), name(1), fresh(extent, extent), name(2), fresh(extent, extent));
    };

    std::size_t reused = 0;
    auto        before = GraphBackdoor::interface_contract(graph);
    for (int step = 0; step < 60; ++step) {
        std::size_t const what = pick(12);
        std::size_t const slot = pick(3);
        auto             &h    = GraphBackdoor::tensor(graph, ids[slot]);
        CAPTURE(seed, step, what, slot);
        switch (what) {
        case 0:
        case 1:
        case 2: // Fresh storage of the same shape.
            graph.clear_bindings();
            bind_all();
            break;
        case 3: // Another problem size.
            extent = 2 + pick(4);
            graph.clear_bindings();
            bind_all();
            break;
        case 4: // One slot, by id, which renames the handle.
            graph.rebind(ids[slot], fresh(extent, extent));
            break;
        case 5:
            graph.annotate_spaces(ids[slot], pick(2) == 0 ? std::vector<cg::SpaceId>{virt, virt} : std::vector<cg::SpaceId>{});
            break;
        case 6:
            h.spaces_inferred = !h.spaces_inferred;
            break;
        case 7: // One more node, over a tensor new to the graph.
        {
            auto                  &extra = fresh(extent, extent);
            cg::CaptureGuard const guard(graph);
            cg::scale(1.0, &extra);
            break;
        }
        case 8:
            h.ownership = h.ownership == cg::TensorOwnership::Graph ? cg::TensorOwnership::Workspace : cg::TensorOwnership::Graph;
            break;
        case 9: // Hidden for this step only, so that every slot can be bound again.
            h.is_intermediate = true;
            break;
        case 10: // The node's own lists: the operand is read where it was not.
        {
            auto &inputs = GraphBackdoor::nodes(graph).back().inputs;
            if (inputs.empty()) {
                inputs.push_back(ids[slot]);
            } else {
                inputs.pop_back();
            }
            graph.mark_sorted();
            break;
        }
        default: // Nothing at all.
            break;
        }

        auto const now = GraphBackdoor::interface_contract(graph);
        REQUIRE(fields_of(*now) == fields_of(GraphBackdoor::build_manifest(graph)));
        reused += now == before ? 1 : 0;
        before            = now;
        h.is_intermediate = false;
    }
    CHECK(reused > 0); // Or the comparison above only ever compared two fresh builds.
}

TEST_CASE("Manifest - a rebind that moves an alias is not answered from the kept manifest", "[ComputeGraph][Manifest][Bind]") {
    using cg::detail::GraphBackdoor;
    auto parent = create_random_tensor<double>("parent", 4, 4);
    auto slice  = parent(AllT{}, Range{0, 2});
    auto out    = create_zero_tensor<double>("out", 4, 2);

    cg::Graph graph("manifest_alias_moves");
    {
        cg::CaptureGuard const guard(graph);
        cg::permute("ij <- ij", 0.0, &out, 1.0, slice);
        cg::scale(1.0, &parent);
    }
    std::string const slice_name = slice.name();
    REQUIRE(entry_named(graph.manifest(), slice_name).aliases_input != 0);

    // A slice of another tensor, which shares nothing with the parent.
    auto other       = create_random_tensor<double>("other", 4, 4);
    auto other_slice = other(AllT{}, Range{0, 2});
    graph.bind(slice_name, other_slice);
    CHECK(entry_named(graph.manifest(), slice_name).aliases_input == 0);
    CHECK(fields_of(graph.manifest()) == fields_of(GraphBackdoor::build_manifest(graph)));
}
