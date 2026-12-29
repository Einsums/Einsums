//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#include <Einsums/ComputeGraph/StringDispatch.hpp>
#include <Einsums/Config/Namespace.hpp>

#include <algorithm>
#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

EINSUMS_NAMESPACE_BEGIN(compute_graph::dispatch)

// One slot per thread for the whole PROCESS, which is why this is not inline.
// See the declaration in StringDispatch.hpp for why that matters.
char const *&last_dispatch_route() {
    thread_local char const *route = "none";
    return route;
}

std::string last_dispatch_route_name() {
    return last_dispatch_route();
}

LoopPlan plan_generic_loop(ParsedEinsumSpec const &parsed, std::vector<std::string> const &links, LoopOperand const &a,
                           LoopOperand const &b, LoopOperand const &c) {
    auto const &a_idx = parsed.a_indices;
    auto const &b_idx = parsed.b_indices;
    auto const &c_idx = parsed.c_indices;

    LoopPlan                      plan;
    std::vector<std::string_view> seen;

    // An index's step in an operand is the SUM of its strides there. A letter repeated within one
    // operand ('ii <- ...') means a diagonal: all its occurrences advance together.
    auto const step_in = [](std::vector<std::string> const &idx, LoopOperand const &operand, std::string const &name) {
        size_t step = 0;
        for (size_t p = 0; p < idx.size(); p++) {
            if (idx[p] == name) {
                step += operand.strides[p];
            }
        }
        return step;
    };
    // The extent comes from whichever operand has the index, A first.
    auto const extent_of = [&](std::string const &name) -> size_t {
        if (auto const at = std::ranges::find(a_idx, name); at != a_idx.end()) {
            return a.dims[static_cast<size_t>(at - a_idx.begin())];
        }
        if (auto const at = std::ranges::find(b_idx, name); at != b_idx.end()) {
            return b.dims[static_cast<size_t>(at - b_idx.begin())];
        }
        if (auto const at = std::ranges::find(c_idx, name); at != c_idx.end()) {
            return c.dims[static_cast<size_t>(at - c_idx.begin())];
        }
        return 0;
    };
    auto const add_index = [&](std::string const &name, std::vector<LoopAxis> &axes, size_t &total) {
        if (std::ranges::find(seen, std::string_view{name}) != seen.end()) {
            return;
        }
        seen.emplace_back(name);
        axes.push_back({.extent = extent_of(name),
                        .a_step = step_in(a_idx, a, name),
                        .b_step = step_in(b_idx, b, name),
                        .c_step = step_in(c_idx, c, name)});
        total *= axes.back().extent;
    };

    // Named, because `seen` views its strings.
    std::vector<std::string> const targets = parsed.target_indices();
    for (auto const &name : targets) {
        add_index(name, plan.targets, plan.target_total);
    }
    // Letters appearing in only ONE input and not in C (trace letters, e.g. the doubled i of
    // "j <- iik ; kj") are in neither `targets` nor `links` (which holds A-and-B letters only).
    // Einsum semantics sum them, so they follow the links as summed indices.
    for (auto const *names : {&links, &a_idx, &b_idx}) {
        for (auto const &name : *names) {
            add_index(name, plan.links, plan.link_total);
        }
    }

    // Order the TARGET axes for the layout, then merge the ones that compose.
    //
    // The loop runs its LAST axis fastest. In C's spelled order that is the widest stride of a
    // column-major tensor, a step the prefetcher cannot follow. Sorting by C's step is layout
    // agnostic; C decides because a scattered store also pays read-for-ownership.
    //
    // Merging then folds any adjacent pair whose steps compose in A, B and C alike. An elementwise
    // contraction collapses to a single axis, which also takes the carry chain out of the
    // per-element path.
    //
    // Only the TARGET axes move. The link axes keep the caller's order, so the sum's accumulation
    // order, and so the result bits, do not depend on it.
    auto &axes = plan.targets;
    std::ranges::stable_sort(axes, [](LoopAxis const &l, LoopAxis const &r) { return l.c_step > r.c_step; });
    while (axes.size() >= 2) {
        LoopAxis const inner = axes.back();
        LoopAxis const outer = axes[axes.size() - 2];
        if (outer.a_step != inner.a_step * inner.extent || outer.b_step != inner.b_step * inner.extent ||
            outer.c_step != inner.c_step * inner.extent) {
            break;
        }
        axes.pop_back();
        axes.back() =
            LoopAxis{.extent = inner.extent * outer.extent, .a_step = inner.a_step, .b_step = inner.b_step, .c_step = inner.c_step};
    }
    return plan;
}

EINSUMS_NAMESPACE_END(compute_graph::dispatch)
