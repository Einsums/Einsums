//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

// The compile-time-rank half of the truncation's interface, which only C++ can call; what the pass
// computes is checked against numpy in the Python tests.

#include <Einsums/ComputeGraph.hpp>
#include <Einsums/ComputeGraph/Passes/BasisTruncation.hpp>
#include <Einsums/Tensor/RuntimeTensor.hpp>
#include <Einsums/Tensor/Tensor.hpp>

#include <stdexcept>
#include <string>

#include <Einsums/Testing.hpp>

using namespace einsums;
namespace cg = einsums::compute_graph;

using cg::passes::BasisTruncation;

namespace {

constexpr std::size_t kOcc = 2;
constexpr std::size_t kVir = 5;

} // namespace

TEST_CASE("BasisTruncation - fixed-rank tensors give what runtime-rank ones do", "[ComputeGraph][BasisTruncation]") {
    // Extents that differ and an unsymmetric tensor, so a copy read in the wrong order would show. The diagonal
    // dominates, which keeps the occupations positive and apart.
    Tensor<double, 4> t("t2", kOcc, kVir, kOcc, kVir);
    for (std::size_t i = 0; i < kOcc; ++i) {
        for (std::size_t a = 0; a < kVir; ++a) {
            for (std::size_t j = 0; j < kOcc; ++j) {
                for (std::size_t b = 0; b < kVir; ++b) {
                    t(i, a, j, b) =
                        (i == j && a == b ? static_cast<double>(a + 1) : 0.0) + 0.01 * static_cast<double>(i + 2 * a + 3 * j + 5 * b);
                }
            }
        }
    }
    Tensor<double, 2> fock("F_vv", kVir, kVir);
    fock.zero();
    for (std::size_t a = 0; a < kVir; ++a) {
        fock(a, a) = 1.0 + static_cast<double>(a);
    }
    Tensor<double, 1> eps("eps_occ", kOcc);
    eps(0) = -2.0;
    eps(1) = -1.0;

    RuntimeTensor<double> const t_rt(t), fock_rt(fock), eps_rt(eps);

    auto const apply = [](cg::Graph &graph, BasisTruncation &pass, double cutoff) {
        graph.space_registry().register_space(cg::make_index_space("vir", "v", 100.0, cg::GrowthClass::linear(), "nvir"));
        BasisTruncation::register_fno_space(graph);
        pass.set_occupation(cutoff);
        return cg::apply_single_pass(pass, graph);
    };

    // A cutoff between the third occupation and the fourth.
    double cutoff = 0.0;
    {
        cg::Graph       graph("probe");
        BasisTruncation probe;
        probe.set_amplitudes(t_rt);
        probe.set_fock(fock_rt);
        apply(graph, probe, 1e-300);
        auto const occupations = probe.occupations();
        REQUIRE(occupations.size() == kVir);
        cutoff = 0.5 * (occupations[2] + occupations[3]);
    }

    cg::Graph       fixed_graph("fixed"), runtime_graph("runtime");
    BasisTruncation fixed, runtime;
    fixed.set_amplitudes(t);
    fixed.set_fock(fock);
    fixed.set_occupied_energies(eps);
    runtime.set_amplitudes(t_rt);
    runtime.set_fock(fock_rt);
    runtime.set_occupied_energies(eps_rt);
    REQUIRE(fixed.explain().empty());
    REQUIRE(apply(fixed_graph, fixed, cutoff));
    REQUIRE(apply(runtime_graph, runtime, cutoff));

    // The setup reads the caller's tensors at every bind, so it is run and not only planned.
    for (cg::Graph *graph : {&fixed_graph, &runtime_graph}) {
        auto manager = cg::PassManager::create_default();
        graph->apply(manager);
        graph->execute();
    }
    REQUIRE(fixed.transformation().dim(0) == kVir);
    REQUIRE(fixed.transformation().dim(1) == 3);
    for (std::size_t y = 0; y < 3; ++y) {
        CHECK(fixed.energies()(y) == runtime.energies()(y));
        for (std::size_t a = 0; a < kVir; ++a) {
            CHECK(fixed.transformation()(a, y) == runtime.transformation()(a, y));
        }
    }

    auto const lines = fixed.explain();
    REQUIRE(lines.size() == 1); // Nothing in the graph ran over the space, so nothing was projected.
    CHECK(lines[0].find("kept 3 of 5") != std::string::npos);
}

TEST_CASE("BasisTruncation - what the setters refuse", "[ComputeGraph][BasisTruncation]") {
    BasisTruncation pass;
    CHECK_THROWS_AS(pass.set_amplitudes(Tensor<double, 4>("t2", 2, 5, 2, 4)), std::invalid_argument);
    CHECK_THROWS_AS(pass.set_amplitudes(Tensor<double, 4>("t2", 2, 5, 3, 5)), std::invalid_argument);
    CHECK_THROWS_AS(pass.set_amplitudes(RuntimeTensor<double>("t2", {2, 5, 2})), std::invalid_argument);
    CHECK_THROWS_AS(pass.set_fock(Tensor<double, 2>("F_vv", 5, 4)), std::invalid_argument);
    CHECK_THROWS_AS(pass.set_occupied_energies(RuntimeTensor<double>("eps", {2, 2})), std::invalid_argument);

    Tensor<double, 4> const amplitudes("t2", 2, 5, 2, 5);
    pass.set_amplitudes(amplitudes);
    CHECK_THROWS_AS(pass.set_occupied_energies(Tensor<double, 1>("eps", 3)), std::invalid_argument);

    cg::Graph graph("refusals");
    CHECK_THROWS_AS(BasisTruncation::register_fno_space(graph, "vir", 1.0), std::invalid_argument);
    CHECK_THROWS_AS(BasisTruncation::register_fno_space(graph, "vir", 0.0), std::invalid_argument);
}

TEST_CASE("BasisTruncation - a space the graph has not registered is declined", "[ComputeGraph][BasisTruncation]") {
    Tensor<double, 4> amplitudes("t2", kOcc, kVir, kOcc, kVir);
    Tensor<double, 2> fock("F_vv", kVir, kVir);
    amplitudes.zero();
    fock.zero();
    BasisTruncation pass;
    pass.set_amplitudes(amplitudes);
    pass.set_fock(fock);
    pass.set_virtual_space("no_such_space");
    cg::Graph graph("unregistered");
    CHECK_FALSE(cg::apply_single_pass(pass, graph));
    REQUIRE(pass.skip_reasons().size() == 1);
    CHECK(pass.skip_reasons().begin()->first.find("not registered") != std::string::npos);
}
