//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#include <Einsums/ComputeGraph.hpp>
#include <Einsums/LinearAlgebra.hpp>
#include <Einsums/Tensor/RuntimeTensor.hpp>
#include <Einsums/Tensor/TiledRuntimeTensor.hpp>

#include <complex>
#include <memory>
#include <stdexcept>
#include <vector>

#include <Einsums/Testing.hpp>

using namespace einsums;
namespace cg = einsums::compute_graph;

namespace {
void check_values(std::vector<double> const &got, std::vector<double> const &want) {
    REQUIRE(got.size() == want.size());
    for (size_t i = 0; i < want.size(); i++) {
        CHECK_THAT(got[i], Catch::Matchers::WithinAbs(want[i], 1e-13));
    }
}
} // namespace

// Errors along separate axes are orthogonal, and then each coefficient is proportional to one over its error's squared length. With two
// snapshots held and errors of length 1, CROP weighs the third error against the mean of the first two, whose squared length is 1/2. DIIS
// has forgotten the first and weighs it against the second.
TEMPLATE_TEST_CASE("CropAccelerator - the extrapolant replaces the newest snapshot", "[ComputeGraph][CROP]", float, double,
                   std::complex<float>, std::complex<double>) {
    using T           = TestType;
    using R           = RemoveComplexT<T>;
    double const beta = GENERATE(0.0, 0.5);
    auto const   run  = [&](cg::AcceleratorMethod method) {
        RuntimeTensor<T> t("t", std::vector<size_t>{3}), s("s", std::vector<size_t>{3});
        auto             acc = cg::make_accelerator<T>(method, cg::AcceleratorOptions{.k = 2, .beta = beta});
        cg::accelerator_add_pair(acc.get(), &t, &s);
        for (size_t it = 0; it < 3; it++) {
            s.zero();
            s.data()[it] = T{1};
            for (size_t i = 0; i < 3; i++) {
                t.data()[i] = T{static_cast<R>(it == i ? 6 : 0)};
            }
            acc->step();
            CHECK(acc->diagnostics().error_norm == 1.0);
            CHECK(acc->history_size() == std::min<size_t>(it + 1, 2));
        }
        std::vector<double> out;
        for (size_t i = 0; i < 3; i++) {
            out.push_back(std::real(t.data()[i]));
        }
        return std::pair{acc->diagnostics().coefficients, out};
    };
    double const tol  = std::is_same_v<R, float> ? 1e-5 : 1e-13;
    auto const   near = [&](std::vector<double> const &got, std::vector<double> const &want) {
        REQUIRE(got.size() == want.size());
        for (size_t i = 0; i < want.size(); i++) {
            CHECK_THAT(got[i], Catch::Matchers::WithinAbs(want[i], tol));
        }
    };
    auto const [crop, crop_t] = run(cg::AcceleratorMethod::Crop);
    near(crop, {2.0 / 3.0, 1.0 / 3.0});
    // Every axis then holds a third of its amplitude 6 and, mixed in once, beta times a third of its error 1.
    near(crop_t, std::vector<double>(3, 2.0 + beta / 3.0));
    auto const [diis, diis_t] = run(cg::AcceleratorMethod::Diis);
    near(diis, {0.5, 0.5});
    near(diis_t, {0.0, 3.0 + beta / 2.0, 3.0 + beta / 2.0});
}

TEST_CASE("CropAccelerator - a step that does not extrapolate keeps its snapshot", "[ComputeGraph][CROP]") {
    RuntimeTensor<double> t("t", std::vector<size_t>{3}), s("s", std::vector<size_t>{3});
    auto                  acc = std::make_shared<cg::CropAccelerator<double>>(cg::AcceleratorOptions{.k = 3, .start = 2});
    cg::accelerator_add_pair(acc.get(), &t, &s);
    for (size_t it = 0; it < 3; it++) {
        s.zero();
        s.data()[it] = 1.0;
        t.zero();
        cg::accelerator_step(acc);
    }
    check_values(acc->diagnostics().coefficients, {1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0});
}

TEST_CASE("CropAccelerator - a tile the newest amplitudes lack counts as zero", "[ComputeGraph][CROP][TiledRuntime]") {
    std::vector<std::vector<int>> const grid{{2, 1}, {2, 3}};
    auto                                make = [&](std::vector<std::vector<int>> const &tiles) {
        auto tensor = std::make_unique<TiledRuntimeTensor<double>>("t", grid);
        for (auto const &tile : tiles) {
            tensor->add_tile(tile);
        }
        tensor->materialize();
        tensor->zero();
        return tensor;
    };
    cg::CropAccelerator<double> acc(cg::AcceleratorOptions{.k = 2}, {1.0});
    double                      value = 0.0;
    // As above, with the first axis in a tile that the second step's tensors do not have.
    for (int it = 0; it < 3; it++) {
        auto t = make(it == 1 ? std::vector<std::vector<int>>{{1, 1}} : std::vector<std::vector<int>>{{0, 0}, {1, 1}});
        auto s = make(it == 1 ? std::vector<std::vector<int>>{{1, 1}} : std::vector<std::vector<int>>{{0, 0}, {1, 1}});
        if (it == 0) {
            t->tile({0, 0}).data()[0] = 6.0;
            s->tile({0, 0}).data()[0] = 1.0;
        } else {
            s->tile({1, 1}).data()[it] = 1.0;
        }
        cg::AcceleratorOperands<double> operands;
        operands.add_pair(*t, s.get());
        acc.step_over(operands);
        value = it == 2 ? t->tile({0, 0}).data()[0] : 0.0;
    }
    check_values(acc.diagnostics().coefficients, {2.0 / 3.0, 1.0 / 3.0});
    check_values({value}, {2.0});
}

TEST_CASE("CropAccelerator - a captured step is one node that replays as the eager one", "[ComputeGraph][CROP]") {
    std::vector<size_t> const shape{6};
    auto const                run = [&](bool captured) {
        RuntimeTensor<double> a("a", shape), b("b", shape), t("t", shape), s("s", shape);
        for (size_t i = 0; i < 6; i++) {
            a.data()[i] = 0.95 - 0.15 * static_cast<double>(i);
            b.data()[i] = 1.0 + static_cast<double>(i);
        }
        t.zero();
        auto acc = std::make_shared<cg::CropAccelerator<double>>();
        CHECK(acc->max_history() == 3);
        cg::accelerator_add_pair(acc.get(), &t, &s);
        auto const body = [&] {
            cg::direct_product(1.0, a, t, 0.0, &s);
            cg::axpy(1.0, b, &s);
            cg::axpy(-1.0, t, &s);
            cg::axpy(1.0, s, &t);
            cg::accelerator_step(acc);
        };
        cg::Graph graph("crop");
        if (captured) {
            cg::CaptureGuard const guard(graph);
            body();
        }
        for (int it = 0; it < 8; it++) {
            if (captured) {
                graph.execute();
            } else {
                body();
            }
        }
        if (captured) {
            size_t found = 0;
            for (auto const &node : graph.nodes()) {
                if (auto const *desc = node.op_data.get_if<cg::AcceleratorDescriptor>(); desc != nullptr) {
                    found++;
                    CHECK(desc->method == cg::AcceleratorMethod::Crop);
                    CHECK(node.label == "crop x1");
                }
            }
            CHECK(found == 1);
        }
        CHECK(acc->history_size() == 3);
        return std::vector<double>(t.data(), t.data() + 6);
    };
    CHECK(run(true) == run(false));
}

TEST_CASE("CropAccelerator - options are validated as for any method", "[ComputeGraph][CROP]") {
    CHECK_THROWS_AS(cg::CropAccelerator<double>(1), std::invalid_argument);
    CHECK_THROWS_AS(cg::make_accelerator<double>(cg::AcceleratorMethod::Crop, cg::AcceleratorOptions{.k = 0}), std::invalid_argument);
    CHECK(cg::accelerator_method_from_name("crop") == cg::AcceleratorMethod::Crop);
    CHECK_FALSE(cg::accelerator_method_from_name("broyden").has_value());
}
