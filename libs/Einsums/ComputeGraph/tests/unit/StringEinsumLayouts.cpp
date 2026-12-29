//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

// Every shape of contraction with every mix of operand layouts, against the reference loops. A route that flattens
// a group of indices reads it in memory order, which is the right order only if the operands that share the group
// lay it out the same way.

#include <Einsums/ComputeGraph.hpp>
#include <Einsums/ComputeGraph/StringDispatch.hpp>
#include <Einsums/Tensor/RuntimeTensor.hpp>
#include <Einsums/Testing/Layouts.hpp>
#include <Einsums/Testing/ReferenceEinsum.hpp>
#include <Einsums/Testing/TensorCompare.hpp>

#include <complex>
#include <string>
#include <string_view>
#include <vector>

#include <Einsums/Testing.hpp>

using namespace einsums;
namespace cg = einsums::compute_graph;

namespace {

std::vector<size_t> extents(std::string_view letters) {
    static std::vector<size_t> const by_letter{3, 4, 2, 5, 3};
    std::vector<size_t>              dims;
    for (char const letter : letters) {
        dims.push_back(by_letter[static_cast<size_t>(letter - 'i')]);
    }
    return dims;
}

template <typename T>
RuntimeTensorView<T> view_of(testing::Layout<T> &layout) {
    return RuntimeTensorView<T>(layout.impl());
}

struct Case {
    std::string c, a, b;
};

} // namespace

TEMPLATE_TEST_CASE("string einsums of every layout", "[ComputeGraph][einsum][layout]", double, std::complex<float>) {
    using T              = TestType;
    bool const  captured = GENERATE(false, true);
    auto const &test     = GENERATE(
        // outer products
        Case{"ij", "i", "j"}, Case{"ijk", "ij", "k"}, Case{"ijk", "k", "ij"}, Case{"ijkl", "ij", "kl"}, Case{"ijkl", "ji", "kl"},
        // matrix-vector products
        Case{"i", "ij", "j"}, Case{"i", "ji", "j"}, Case{"ij", "ijkl", "kl"}, Case{"ij", "klij", "kl"}, Case{"ij", "kl", "ijkl"},
        // matrix products
        Case{"ij", "ik", "kj"}, Case{"ij", "ikl", "klj"}, Case{"ij", "kli", "jkl"}, Case{"ijkl", "ijm", "mkl"}, Case{"klij", "ijm", "klm"},
        Case{"ij", "kil", "lkj"},
        // with a batch index
        Case{"ijm", "ikm", "kjm"}, Case{"mijk", "mijl", "mkl"}, Case{"mkij", "mijl", "mlk"},
        // element-wise
        Case{"ij", "ij", "ij"}, Case{"ijk", "ijk", "ijk"}, Case{"ij", "ij", "ji"}, Case{"ij", "ijk", "ijk"},
        // interleaved outer product, swapped output, traces, a letter summed in one operand alone
        Case{"ijkl", "ik", "jl"}, Case{"ji", "ik", "kj"}, Case{"ij", "iik", "kj"}, Case{"ii", "ik", "ki"}, Case{"ij", "ijk", "ij"});
    auto const spec = fmt::format("{} <- {} ; {}", test.c, test.a, test.b);

    auto const c_layouts = testing::layouts<T>(extents(test.c), 1);
    auto       a_layouts = testing::layouts<T>(extents(test.a), 2);
    auto       b_layouts = testing::layouts<T>(extents(test.b), 3);

    // The operands hold the same values in every layout, so one reference serves them all.
    auto       start = c_layouts.front();
    auto const want = testing::reference_einsum(spec, T{2}, view_of(start), T{0.5}, view_of(a_layouts.front()), view_of(b_layouts.front()));
    for (auto const &c_layout : c_layouts) {
        for (auto &a_layout : a_layouts) {
            for (auto &b_layout : b_layouts) {
                CAPTURE(spec, captured, c_layout.name, a_layout.name, b_layout.name);
                auto       c_operand = c_layout;
                auto       C         = view_of(c_operand);
                auto const A = view_of(a_layout), B = view_of(b_layout);
                if (captured) {
                    cg::Graph graph("layouts");
                    {
                        cg::CaptureGuard const guard(graph);
                        cg::einsum(std::string_view(spec), T{2}, &C, T{0.5}, A, B);
                    }
                    graph.execute();
                } else {
                    cg::einsum(std::string_view(spec), T{2}, &C, T{0.5}, A, B);
                }
                CHECK_THAT(C, testing::close_to(want));
                CHECK(c_operand.gaps_untouched());
            }
        }
    }
}

TEMPLATE_TEST_CASE("string permutes and transposes of every layout", "[ComputeGraph][layout]", double, std::complex<float>) {
    using T = TestType;
    for (std::string const letters : {"ijk", "jki", "kji", "ikj"}) {
        std::string const spec      = letters + " <- ijk";
        auto              a_layouts = testing::layouts<T>(extents("ijk"), 2);
        auto const        c_layouts = testing::layouts<T>(extents(letters), 1);
        auto              start     = c_layouts.front();
        auto const        want      = testing::reference_permute(spec, T{2}, view_of(start), T{0.5}, view_of(a_layouts.front()));
        for (auto const &c_layout : c_layouts) {
            for (auto &a_layout : a_layouts) {
                CAPTURE(spec, c_layout.name, a_layout.name);
                auto c_operand = c_layout;
                auto C         = view_of(c_operand);
                cg::permute(cg::PermuteFormatString(std::string_view(spec)), T{2}, &C, T{0.5}, view_of(a_layout));
                CHECK_THAT(C, testing::close_to(want));
                CHECK(c_operand.gaps_untouched());
            }
        }
    }

    // transpose() goes to HPTT by itself, and took a stride of 9 past one of 2 for a stride of 8.
    auto       matrices = testing::layouts<T>({3, 4}, 2);
    auto const want     = testing::reference_permute("ji <- ij", view_of(matrices.front()));
    for (auto const &c_layout : testing::layouts<T>({4, 3}, 1)) {
        for (auto &a_layout : matrices) {
            CAPTURE(c_layout.name, a_layout.name);
            auto c_operand = c_layout;
            auto C         = view_of(c_operand);
            cg::transpose(&C, view_of(a_layout));
            CHECK_THAT(C, testing::close_to(want));
            CHECK(c_operand.gaps_untouched());
        }
    }
}

// The setup every element type of the generic loop shares. Values alone would not show an axis left
// unmerged, or summed axes put in another order, which changes the last bits.
TEST_CASE("generic loop plan", "[ComputeGraph][einsum][layout]") {
    namespace cgd   = cg::dispatch;
    auto const plan = [](std::string_view spec, cgd::LoopOperand const &a, cgd::LoopOperand const &b, cgd::LoopOperand const &c) {
        auto const parsed = cg::parse_einsum_spec(spec);
        REQUIRE(parsed);
        return cgd::plan_generic_loop(*parsed, parsed->link_indices(), a, b, c);
    };
    auto const same = [](cgd::LoopAxis const &axis, cgd::LoopAxis const &want) {
        return axis.extent == want.extent && axis.a_step == want.a_step && axis.b_step == want.b_step && axis.c_step == want.c_step;
    };

    SECTION("axes that compose in every operand merge into one") {
        cgd::LoopOperand const x{{3, 4}, {1, 3}};
        auto const             p = plan("ij <- ij ; ij", x, x, x);
        REQUIRE(p.targets.size() == 1);
        CHECK(same(p.targets[0], {.extent = 12, .a_step = 1, .b_step = 1, .c_step = 1}));
        CHECK(p.links.empty());
        CHECK(p.target_total == 12);
        CHECK(p.link_total == 1);
    }
    SECTION("output axes run fastest along the narrowest stride of C") {
        auto const p = plan("ij <- i ; j", {{3}, {1}}, {{4}, {1}}, {{3, 4}, {1, 3}});
        REQUIRE(p.targets.size() == 2);
        CHECK(same(p.targets[0], {.extent = 4, .a_step = 0, .b_step = 1, .c_step = 3}));
        CHECK(same(p.targets[1], {.extent = 3, .a_step = 1, .b_step = 0, .c_step = 1}));
    }
    SECTION("a repeated letter steps by the sum of its strides, and follows the links") {
        auto const p = plan("j <- iik ; kj", {{3, 3, 2}, {1, 3, 9}}, {{2, 4}, {1, 2}}, {{4}, {1}});
        REQUIRE(p.links.size() == 2);
        CHECK(same(p.links[0], {.extent = 2, .a_step = 9, .b_step = 1, .c_step = 0}));
        CHECK(same(p.links[1], {.extent = 3, .a_step = 4, .b_step = 0, .c_step = 0}));
        CHECK(p.target_total == 4);
        CHECK(p.link_total == 6);
    }
}
