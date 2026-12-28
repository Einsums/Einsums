//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

// An output that shares elements with an input. Every operand of a call is a window on one buffer, and the output's
// window slides over the input's one element at a time. At each position the call must either compute what it computes
// from separate operands or refuse, eagerly and in a graph alike, and it must not refuse windows that share nothing.

#include <Einsums/ComputeGraph.hpp>
#include <Einsums/LinearAlgebra.hpp>
#include <Einsums/Tensor/RuntimeTensor.hpp>
#include <Einsums/TensorPermute/Permute.hpp>

#include <algorithm>
#include <complex>
#include <functional>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <Einsums/Testing.hpp>

using namespace einsums;
namespace cg = einsums::compute_graph;
namespace la = einsums::linear_algebra;

namespace {

using RT    = RuntimeTensor<double>;
using View  = RuntimeTensorView<double>;
using Sizes = std::vector<size_t>;
using Lists = std::vector<std::vector<size_t>>;

/// The extents and strides of one operand's window.
struct Shape {
    Sizes dims, strides;

    [[nodiscard]] std::vector<size_t> offsets() const {
        std::vector<size_t> all{0};
        for (size_t axis = 0; axis < dims.size(); axis++) {
            std::vector<size_t> next;
            for (size_t i = 0; i < dims[axis]; i++) {
                for (size_t const offset : all) {
                    next.push_back(offset + i * strides[axis]);
                }
            }
            all = std::move(next);
        }
        return all;
    }
    [[nodiscard]] size_t span() const { return std::ranges::max(offsets()) + 1; }
    [[nodiscard]] bool   packed() const { return span() == offsets().size(); }
};

using Call = std::function<void(View *out, View const &in)>;

/// What became of one call.
enum class Outcome { Right, Wrong, Refused };

constexpr size_t kBuffer = 160;

RT filled_buffer() {
    RT buffer("buffer", Sizes{kBuffer});
    for (size_t i = 0; i < kBuffer; i++) {
        buffer(i) = 1.0 + static_cast<double>((i * 37) % 101) / 8.0;
    }
    return buffer;
}

/// How many positions refused, over a sweep.
struct Tally {
    int right = 0, refused = 0;
};

/// Slides @p out over @p in and checks @p call at every position.
Tally sweep(char const *what, Shape const &out, Shape const &in, Call const &call) {
    Tally        tally;
    size_t const in_at = out.span();
    for (size_t out_at = 0; out_at <= in_at + in.span(); out_at++) {
        CAPTURE(what, in_at, out_at);
        RT const start = filled_buffer();

        // What separate operands give.
        RT expected = start, source = start;
        {
            View result(expected, out.dims, out.strides, Sizes{out_at});
            View input(source, in.dims, in.strides, Sizes{in_at});
            call(&result, input);
        }

        std::set<size_t> read;
        for (size_t const offset : in.offsets()) {
            read.insert(in_at + offset);
        }
        bool shares = false;
        for (size_t const offset : out.offsets()) {
            shares = shares || read.contains(out_at + offset);
        }

        auto const judge = [&](std::function<void(View *, View const &)> const &run) {
            RT   buffer = start;
            View result(buffer, out.dims, out.strides, Sizes{out_at});
            View input(buffer, in.dims, in.strides, Sizes{in_at});
            try {
                run(&result, input);
            } catch (std::invalid_argument const &) {
                // A refusal writes nothing.
                bool const untouched = std::equal(buffer.begin(), buffer.end(), start.begin());
                CHECK(untouched);
                return Outcome::Refused;
            }
            // The output's own elements: an operand's others are not the operation's to change.
            for (size_t const offset : out.offsets()) {
                if (std::abs(buffer(out_at + offset) - expected(out_at + offset)) > 1e-10 * (1.0 + std::abs(expected(out_at + offset)))) {
                    return Outcome::Wrong;
                }
            }
            return Outcome::Right;
        };

        Outcome const eager    = judge(call);
        Outcome const captured = judge([&](View *result, View const &input) {
            cg::Graph graph("overlap");
            {
                cg::CaptureGuard const guard(graph);
                call(result, input);
            }
            // The addresses are settled at the replay, so that is where a captured call is refused.
            graph.execute();
        });
        CHECK((eager == Outcome::Refused) == (captured == Outcome::Refused));

        if (!shares) {
            CHECK(eager == Outcome::Right);
            CHECK(captured == Outcome::Right);
        } else if ((out.packed() && in.packed()) || out_at == in_at) {
            // Provable. Two windows with gaps that share an element somewhere are not, and are the caller's to avoid. What
            // those compute depends on the buffer's address: a vectorized copy first writes up to an aligned element, and
            // later reads see what that wrote. The two buffers here may be aligned differently, so the two runs may differ.
            CHECK(eager != Outcome::Wrong);
            CHECK(captured != Outcome::Wrong);
        }
        tally.right += eager == Outcome::Right ? 1 : 0;
        tally.refused += eager == Outcome::Refused ? 1 : 0;
    }
    return tally;
}

Shape const column_major{{4, 4}, {1, 4}}, row_major{{4, 4}, {4, 1}}, padded{{4, 4}, {1, 6}}, vec{{4}, {1}}, strided{{4}, {3}};

RT square(double seed) {
    RT m("m", Sizes{4, 4});
    for (size_t j = 0; j < 4; j++) {
        for (size_t i = 0; i < 4; i++) {
            m(i, j) = seed + static_cast<double>(3 * i + 7 * j) / 4.0;
        }
    }
    return m;
}

RT ramp() {
    RT v("v", Sizes{4});
    for (size_t i = 0; i < 4; i++) {
        v(i) = 0.5 + static_cast<double>(i);
    }
    return v;
}

} // namespace

// Each of these returned wrong numbers for some overlapping output, and said nothing.
TEST_CASE("Operand overlap - matrix products", "[ComputeGraph][OperandOverlap]") {
    RT const other = square(1.0), x = ramp();
    for (Shape const &c : {column_major, row_major, padded}) {
        for (Shape const &a : {column_major, row_major, padded}) {
            sweep("gemm, A", c, a, [&](View *out, View const &in) { cg::gemm<false, false>(1.0, in, other, 0.5, out); });
            sweep("gemm, B", c, a, [&](View *out, View const &in) { cg::gemm<true, false>(1.0, other, in, 0.0, out); });
            sweep("gemm, flags", c, a,
                  [&](View *out, View const &in) { cg::gemm(1.0, in, other, 0.0, out, la::Transpose::N, la::Transpose::T); });
            sweep("symm_gemm, A", c, a, [&](View *out, View const &in) { cg::symm_gemm<false, false>(in, other, out); });
            sweep("symm_gemm, B", c, a, [&](View *out, View const &in) { cg::symm_gemm<false, false>(other, in, out); });
        }
        for (Shape const &v : {vec, strided}) {
            sweep("ger, x", c, v, [&](View *out, View const &in) { cg::ger(2.0, in, x, out); });
            sweep("ger, y", c, v, [&](View *out, View const &in) { cg::ger(2.0, x, in, out); });
            sweep("gemv, A", v, c, [&](View *out, View const &in) { cg::gemv<false>(1.0, in, x, 0.5, out); });
        }
    }
    for (Shape const &y : {vec, strided}) {
        for (Shape const &z : {vec, strided}) {
            sweep("gemv, x", y, z, [&](View *out, View const &in) { cg::gemv<false>(1.0, other, in, 0.0, out); });
            sweep("gemv, flag", y, z, [&](View *out, View const &in) { cg::gemv(1.0, other, in, 0.0, out, la::Transpose::T); });
        }
    }
}

// The members of a batch run at once, so an output must stay clear of every member's inputs and not only its own.
TEST_CASE("Operand overlap - batched matrix products", "[ComputeGraph][OperandOverlap]") {
    using Ins   = std::vector<View const *>;
    using Outs  = std::vector<View *>;
    using Batch = std::function<void(Ins, Ins, double, Outs)>;

    RT         p_store = square(1.0), q_store = square(2.0), d_store = square(3.0);
    View const p(p_store, Sizes{4, 4}, Sizes{1, 4}, Sizes{0, 0}), q(q_store, Sizes{4, 4}, Sizes{1, 4}, Sizes{0, 0});
    View       apart(d_store, Sizes{4, 4}, Sizes{1, 4}, Sizes{0, 0});

    std::vector<std::pair<char const *, Batch>> const forms{
        {"batched", [](Ins a, Ins b, double beta, Outs c) { cg::batched_gemm(1.0, a, b, beta, c); }},
        {"grouped", [](Ins a, Ins b, double beta, Outs c) { cg::grouped_batched_gemm(1.0, a, b, beta, c); }},
        {"grouped, flags", [](Ins a, Ins b, double beta, Outs c) { cg::grouped_batched_gemm(1.0, a, b, beta, c, true, true); }},
    };
    for (auto const &[name, batch] : forms) {
        CAPTURE(name);
        for (Shape const &c : {column_major, row_major, padded}) {
            for (Shape const &in_shape : {column_major, row_major, padded}) {
                Tally const own = sweep("its own A", c, in_shape, [&](View *out, View const &in) { batch({&in}, {&q}, 0.5, {out}); });
                CHECK(own.right > 0);
                CHECK(own.refused > 0);
                sweep("its own B", c, in_shape, [&](View *out, View const &in) { batch({&q}, {&in}, 0.0, {out}); });
                // A uniform batch takes one layout for all its members, and the other operands here are column-major.
                if (c.strides != column_major.strides || in_shape.strides != column_major.strides) {
                    continue;
                }
                Tally const later = sweep("a later member's A", c, in_shape,
                                          [&](View *out, View const &in) { batch({&p, &in}, {&q, &q}, 0.0, {out, &apart}); });
                CHECK(later.refused > 0);
                sweep("an earlier member's B", c, in_shape,
                      [&](View *out, View const &in) { batch({&p, &p}, {&in, &q}, 0.0, {&apart, out}); });
            }
        }
    }
    for (Shape const &c : {column_major, row_major, padded}) {
        for (Shape const &in_shape : {column_major, row_major, padded}) {
            Tally const other = sweep("another shape group's A", c, in_shape, [&](View *out, View const &in) {
                cg::grouped_batched_gemm(1.0, Ins{&p, &in}, Ins{&q, &q}, 0.0, Outs{out, &apart});
            });
            CHECK(other.refused > 0);
        }
    }
}

// The blocked forms write parts of one tensor, and only the parts they write count.
TEST_CASE("Operand overlap - batches writing blocks", "[ComputeGraph][OperandOverlap]") {
    auto const store = [] {
        RT t("store", Sizes{4, 8});
        for (size_t i = 0; i < 32; i++) {
            t.data()[i] = 1.0 + static_cast<double>((i * 37) % 101) / 8.0;
        }
        return t;
    };
    RT const   start = store();
    RT         right = square(2.0);
    View const b(right, Sizes{4, 2}, Sizes{1, 4}, Sizes{0, 0}), a_apart(right, Sizes{4, 4}, Sizes{1, 4}, Sizes{0, 0});

    // The first member reads columns 2 to 5; the second one's block starts at each column in turn.
    for (bool const grouped : {false, true}) {
        for (bool const captured : {false, true}) {
            for (size_t column = 2; column <= 6; column++) {
                CAPTURE(grouped, captured, column);
                RT         base = store();
                View const a(base, Sizes{4, 4}, Sizes{1, 4}, Sizes{0, 2});
                auto const call = [&] {
                    std::vector<View const *> const as{&a, &a_apart}, bs{&b, &b};
                    if (grouped) {
                        cg::grouped_batched_gemm_blocked(1.0, as, bs, 0.0, std::vector<RT *>{&base, &base}, Sizes{0, 4 * column});
                    } else {
                        cg::batched_gemm_blocked(1.0, as, bs, 0.0, &base, Sizes{0, 4 * column}, 4, 2);
                    }
                };
                auto const run = [&] {
                    if (!captured) {
                        call();
                        return;
                    }
                    cg::Graph graph("blocks");
                    {
                        cg::CaptureGuard const guard(graph);
                        call();
                    }
                    graph.execute();
                };
                if (column < 6) {
                    CHECK_THROWS_AS(run(), std::invalid_argument);
                    CHECK(std::equal(base.begin(), base.end(), start.begin()));
                    continue;
                }
                run();
                for (size_t j = 0; j < 2; j++) {
                    for (size_t i = 0; i < 4; i++) {
                        double own = 0.0, apart = 0.0;
                        for (size_t k = 0; k < 4; k++) {
                            own += start(i, 2 + k) * right(k, j);
                            apart += right(i, k) * right(k, j);
                        }
                        CHECK_THAT(base(i, j), Catch::Matchers::WithinRel(own, 1e-12));
                        CHECK_THAT(base(i, column + j), Catch::Matchers::WithinRel(apart, 1e-12));
                    }
                }
            }
        }
    }
}

/// Slides one member's output over another's, both windows of @p shape on one buffer. @p beta alternates between
/// assigning and accumulating.
void slide_outputs(std::string const &name, Shape const &shape, double &beta, std::function<void(View *, View *)> const &call) {
    size_t const     at = shape.span();
    std::set<size_t> written;
    for (size_t const offset : shape.offsets()) {
        written.insert(at + offset);
    }
    for (size_t other_at = 0; other_at <= 2 * at; other_at++) {
        bool shares = false;
        for (size_t const offset : shape.offsets()) {
            shares = shares || written.contains(other_at + offset);
        }
        for (bool const captured : {false, true}) {
            beta = other_at % 2 == 0 ? 0.0 : 1.0;
            CAPTURE(name, at, other_at, captured, beta);
            RT const   start  = filled_buffer();
            RT         buffer = start;
            View       x(buffer, shape.dims, shape.strides, Sizes{at}), y(buffer, shape.dims, shape.strides, Sizes{other_at});
            auto const run = [&] {
                if (!captured) {
                    call(&x, &y);
                    return;
                }
                cg::Graph graph("shared");
                {
                    cg::CaptureGuard const guard(graph);
                    call(&x, &y);
                }
                graph.execute();
            };
            if (!shares) {
                CHECK_NOTHROW(run());
            } else if (shape.packed() || other_at == at) {
                CHECK_THROWS_AS(run(), std::invalid_argument);
                CHECK(std::equal(buffer.begin(), buffer.end(), start.begin()));
            }
        }
    }
}

// Two members writing one element race, and which of them wins, or whether both accumulate, was a matter of timing.
TEST_CASE("Operand overlap - batch members sharing an output", "[ComputeGraph][OperandOverlap]") {
    using Ins          = std::vector<View const *>;
    using Outs         = std::vector<View *>;
    RT         p_store = square(1.0), q_store = square(2.0), blocks("blocks", Sizes{4, 8});
    View const p(p_store, Sizes{4, 4}, Sizes{1, 4}, Sizes{0, 0}), q(q_store, Sizes{4, 4}, Sizes{1, 4}, Sizes{0, 0});
    double     beta = 0.0;

    for (Shape const &shape : {column_major, row_major, padded}) {
        slide_outputs("batched", shape, beta, [&](View *x, View *y) { cg::batched_gemm(1.0, Ins{&p, &q}, Ins{&q, &p}, beta, Outs{x, y}); });
        slide_outputs("grouped", shape, beta,
                      [&](View *x, View *y) { cg::grouped_batched_gemm(1.0, Ins{&p, &q}, Ins{&q, &p}, beta, Outs{x, y}); });
    }

    blocks.zero();
    CHECK_THROWS_AS(cg::batched_gemm_blocked(1.0, Ins{&p, &q}, Ins{&q, &p}, 1.0, &blocks, Sizes{0, 12}, 4, 4), std::invalid_argument);
    CHECK_NOTHROW(cg::batched_gemm_blocked(1.0, Ins{&p, &q}, Ins{&q, &p}, 1.0, &blocks, Sizes{0, 16}, 4, 4));
}

// The other operations that run many members at once: they looked only for one tensor passed twice, or for nothing.
TEST_CASE("Operand overlap - grouped element by element", "[ComputeGraph][OperandOverlap]") {
    using Ins          = std::vector<View const *>;
    using Outs         = std::vector<View *>;
    using Reals        = std::vector<double>;
    RT         p_store = square(1.0), q_store = square(2.0), d_store = square(3.0);
    View const p(p_store, Sizes{4, 4}, Sizes{1, 4}, Sizes{0, 0}), q(q_store, Sizes{4, 4}, Sizes{1, 4}, Sizes{0, 0});
    View       apart(d_store, Sizes{4, 4}, Sizes{1, 4}, Sizes{0, 0});
    double     beta = 0.0;

    // C_i from one operand that may move and one that stays apart.
    using Run = std::function<void(Outs, Ins, Ins, double)>;
    std::vector<std::pair<char const *, Run>> const forms{
        {"permute, same letters",
         [](Outs c, Ins a, Ins, double b) { cg::grouped_permute("ij <- ij", c, a, Reals(c.size(), b), Reals(c.size(), 2.0)); }},
        {"permute, turned",
         [](Outs c, Ins a, Ins, double b) { cg::grouped_permute("ij <- ji", c, a, Reals(c.size(), b), Reals(c.size(), 2.0)); }},
        {"product, A",
         [](Outs c, Ins a, Ins o, double b) { cg::grouped_direct_product(Reals(c.size(), 2.0), a, o, Reals(c.size(), b), c); }},
        {"product, B",
         [](Outs c, Ins a, Ins o, double b) { cg::grouped_direct_product(Reals(c.size(), 2.0), o, a, Reals(c.size(), b), c); }},
        {"division, A",
         [](Outs c, Ins a, Ins o, double b) { cg::grouped_direct_division(Reals(c.size(), 2.0), a, o, Reals(c.size(), b), c); }},
        {"division, B",
         [](Outs c, Ins a, Ins o, double b) { cg::grouped_direct_division(Reals(c.size(), 2.0), o, a, Reals(c.size(), b), c); }},
    };
    for (auto const &[name, run] : forms) {
        CAPTURE(name);
        for (Shape const &c : {column_major, row_major, padded}) {
            slide_outputs(name, c, beta, [&](View *x, View *y) { run({x, y}, {&p, &q}, {&q, &p}, beta); });
            for (Shape const &in_shape : {column_major, row_major, padded}) {
                // Its own input is judged as the single operation judges it, and in place stays allowed.
                Tally const own = sweep("its own input", c, in_shape, [&](View *out, View const &in) { run({out}, {&in}, {&q}, 0.5); });
                CHECK(own.right > 0);
                sweep("its own input, among others", c, in_shape,
                      [&](View *out, View const &in) { run({&apart, out}, {&p, &in}, {&q, &q}, 0.5); });
                for (double const b : {0.0, 0.5}) {
                    Tally const later = sweep("a later member's input", c, in_shape,
                                              [&](View *out, View const &in) { run({out, &apart}, {&p, &in}, {&q, &q}, b); });
                    CHECK(later.refused > 0);
                    Tally const earlier = sweep("an earlier member's input", c, in_shape,
                                                [&](View *out, View const &in) { run({&apart, out}, {&in, &p}, {&q, &q}, b); });
                    CHECK(earlier.refused > 0);
                }
            }
        }
    }
}

TEST_CASE("Operand overlap - grouped sandwich", "[ComputeGraph][OperandOverlap]") {
    using Ins  = std::vector<View const *>;
    using Outs = std::vector<View *>;
    Shape const three_a{{3, 4, 4}, {1, 3, 12}}, three_m{{3, 2, 4}, {1, 3, 6}}, two{{2, 4}, {1, 2}};
    RT          store = filled_buffer(), other = filled_buffer();
    auto const  window = [&](RT &from, Shape const &shape, size_t at) { return View(from, shape.dims, shape.strides, Sizes{at}); };
    View const  a = window(store, three_a, 0), m = window(store, three_m, 48), p = window(store, two, 80),
                s     = window(store, column_major, 100);
    View        apart = window(other, column_major, 0);
    double      beta  = 0.0;

    for (Shape const &c : {column_major, row_major, padded}) {
        slide_outputs("sandwich", c, beta,
                      [&](View *x, View *y) { cg::grouped_sandwich(Outs{x, y}, Ins{&a, &a}, Ins{&m, &m}, Ins{&p, &p}, Ins{&s, &s}); });
        struct Role {
            char const                             *name;
            Shape                                   shape;
            std::function<void(Outs, View const &)> run;
        };
        // Each run has its last member read @c in as the operand it names.
        std::vector<Role> const roles{
            {"A", three_a,
             [&](Outs out, View const &in) {
                 Ins as(out.size(), &a);
                 as.back() = &in;
                 cg::grouped_sandwich(out, as, Ins(out.size(), &m), Ins(out.size(), &p), Ins(out.size(), &s));
             }},
            {"M", three_m,
             [&](Outs out, View const &in) {
                 Ins ms(out.size(), &m);
                 ms.back() = &in;
                 cg::grouped_sandwich(out, Ins(out.size(), &a), ms, Ins(out.size(), &p), Ins(out.size(), &s));
             }},
            {"P", two,
             [&](Outs out, View const &in) {
                 Ins ps(out.size(), &p);
                 ps.back() = &in;
                 cg::grouped_sandwich(out, Ins(out.size(), &a), Ins(out.size(), &m), ps, Ins(out.size(), &s));
             }},
            {"S", column_major,
             [&](Outs out, View const &in) {
                 Ins ss(out.size(), &s);
                 ss.back() = &in;
                 cg::grouped_sandwich(out, Ins(out.size(), &a), Ins(out.size(), &m), Ins(out.size(), &p), ss);
             }},
        };
        for (Role const &role : roles) {
            CAPTURE(role.name);
            Tally const own = sweep("its own", c, role.shape, [&](View *out, View const &in) { role.run({out}, in); });
            CHECK(own.right > 0);
            CHECK(own.refused > 0);
            CHECK(sweep("another member's", c, role.shape, [&](View *out, View const &in) { role.run({out, &apart}, in); }).refused > 0);
        }
    }
}

TEST_CASE("Operand overlap - grouped gather and rotate", "[ComputeGraph][OperandOverlap]") {
    using Ins   = std::vector<View const *>;
    using Outs  = std::vector<View *>;
    using Lists = std::vector<Sizes>;
    Shape const source{{2, 3, 3}, {1, 2, 6}}, turn{{3, 2}, {1, 3}}, out_shape{{2, 2, 2}, {1, 2, 4}}, out_padded{{2, 2, 2}, {1, 3, 7}};
    RT          store = filled_buffer(), other = filled_buffer();
    View const  src(store, source.dims, source.strides, Sizes{0}), x(store, turn.dims, turn.strides, Sizes{40});
    View        apart(other, out_shape.dims, out_shape.strides, Sizes{0});
    Lists const q2{{0, 1}, {1, 0}}, u2{{0, 1, 2}, {2, 0, 1}}, q1{{0, 1}}, u1{{0, 1, 2}};
    double      beta = 0.0;

    for (Shape const &c : {out_shape, out_padded}) {
        slide_outputs("gather_rotate", c, beta, [&](View *y, View *z) { cg::grouped_gather_rotate(Outs{y, z}, src, q2, u2, Ins{&x, &x}); });
        CHECK(sweep("the source, alone", c, source, [&](View *out, View const &in) {
                  cg::grouped_gather_rotate(Outs{out}, in, q1, u1, Ins{&x});
              }).refused > 0);
        CHECK(sweep("the source", c, source, [&](View *out, View const &in) {
                  cg::grouped_gather_rotate(Outs{out, &apart}, in, q2, u2, Ins{&x, &x});
              }).refused > 0);
        CHECK(sweep("its own X", c, turn, [&](View *out, View const &in) {
                  cg::grouped_gather_rotate(Outs{out}, src, q1, u1, Ins{&in});
              }).refused > 0);
        CHECK(sweep("a later member's X", c, turn, [&](View *out, View const &in) {
                  cg::grouped_gather_rotate(Outs{out, &apart}, src, q2, u2, Ins{&x, &in});
              }).refused > 0);
    }

    // An output inside the source is fine where no index list selects its elements.
    Shape const wide{{2, 4, 4}, {1, 2, 8}};
    Lists const pair{{0, 1}};
    View const  rotation(store, Sizes{2, 2}, Sizes{1, 2}, Sizes{50});
    for (bool const selected : {false, true}) {
        CAPTURE(selected);
        RT         buffer = filled_buffer(), expected("expected", Sizes{2, 2, 2});
        View const whole(buffer, wide.dims, wide.strides, Sizes{0});
        View       inside(buffer, out_shape.dims, out_shape.strides, Sizes{size_t{selected ? 8U : 16U}});
        cg::grouped_gather_rotate(std::vector<RT *>{&expected}, whole, pair, pair, Ins{&rotation});
        if (selected) {
            CHECK_THROWS_AS(cg::grouped_gather_rotate(Outs{&inside}, whole, pair, pair, Ins{&rotation}), std::invalid_argument);
            continue;
        }
        cg::grouped_gather_rotate(Outs{&inside}, whole, pair, pair, Ins{&rotation});
        for (size_t i = 0; i < 8; i++) {
            CHECK_THAT(buffer(16 + i), Catch::Matchers::WithinRel(expected.data()[i], 1e-12));
        }
    }
}

TEST_CASE("Operand overlap - rearranging elements", "[ComputeGraph][OperandOverlap]") {
    Shape const cube{{2, 3, 4}, {1, 2, 6}}, turned{{4, 2, 3}, {1, 4, 8}}, flat{{16}, {1}}, wide{{2, 8}, {1, 2}}, wide_rows{{2, 8}, {8, 1}};
    for (Shape const &c : {column_major, row_major, padded}) {
        for (Shape const &a : {column_major, row_major, padded}) {
            sweep("permute", c, a, [](View *out, View const &in) { cg::permute("ij <- ji", 0.5, out, 2.0, in); });
            sweep("permute, same letters", c, a, [](View *out, View const &in) { cg::permute("ij <- ij", 0.5, out, 2.0, in); });
            sweep("permute, same letters, overwriting", c, a, [](View *out, View const &in) { cg::permute("ij <- ij", out, in); });
            sweep("permute, operator", c, a, [](View *out, View const &in) { cg::permute("ij <- P(i/j) ij", 0.5, out, 2.0, in); });
            sweep("transpose", c, a, [](View *out, View const &in) { cg::transpose(out, in); });
        }
        sweep("reshape", wide, c, [](View *out, View const &in) { cg::reshape(out, in, false); });
        sweep("reshape", flat, c, [](View *out, View const &in) { cg::reshape(out, in, false); });
        sweep("reshape, row-major", wide_rows, c, [](View *out, View const &in) { cg::reshape(out, in, true); });
        sweep("reshape, row-major", c, flat, [](View *out, View const &in) { cg::reshape(out, in, true); });
    }
    sweep("permute, rank 3", turned, cube, [](View *out, View const &in) { cg::permute("kij <- ijk", out, in); });

    // In place is still allowed where the elements stay put.
    auto const in_place = [](char const *what, Shape const &shape, Call const &call) {
        CAPTURE(what);
        RT   buffer = filled_buffer();
        View both(buffer, shape.dims, shape.strides, Sizes{8});
        CHECK_NOTHROW(call(&both, both));
    };
    in_place("permute", padded, [](View *out, View const &in) { cg::permute("ij <- ij", 0.0, out, 2.0, in); });
    in_place("sqrt", padded, [](View *out, View const &in) { cg::sqrt(out, in); });
    in_place("abs", padded, [](View *out, View const &in) { cg::abs(out, in); });
    in_place("reshape", padded, [](View *out, View const &in) { cg::reshape(out, in, true); });
    in_place("one column turned into one row", {{4, 1}, {1, 4}}, [](View *out, View const &in) {
        View row(*out, Sizes{1, 4}, Sizes{4, 1}, Sizes{0, 0});
        cg::permute("ij <- ji", &row, in);
    });
    RT   buffer = filled_buffer();
    View matrix(buffer, column_major.dims, column_major.strides, Sizes{8}), line(buffer, flat.dims, flat.strides, Sizes{8});
    View rows(buffer, wide_rows.dims, wide_rows.strides, Sizes{8}), row_matrix(buffer, row_major.dims, row_major.strides, Sizes{8});
    CHECK_NOTHROW(cg::reshape(&line, matrix, false));
    CHECK_THROWS_AS(cg::reshape(&line, matrix, true), std::invalid_argument);
    CHECK_NOTHROW(cg::reshape(&rows, row_matrix, true));
    CHECK_THROWS_AS(cg::reshape(&rows, row_matrix, false), std::invalid_argument);
}

TEST_CASE("Operand overlap - element by element and reductions", "[ComputeGraph][OperandOverlap]") {
    RT const other = square(1.0);
    for (Shape const &c : {column_major, row_major, padded}) {
        for (Shape const &a : {column_major, row_major, padded}) {
            sweep("sqrt", c, a, [](View *out, View const &in) { cg::sqrt(out, in); });
            sweep("abs", c, a, [](View *out, View const &in) { cg::abs(out, in); });
            // These read the input through a copy, and refuse nothing.
            Tally const by_a =
                sweep("direct_division, A", c, a, [&](View *out, View const &in) { cg::direct_division(2.0, in, other, 0.5, out); });
            Tally const by_b =
                sweep("direct_division, B", c, a, [&](View *out, View const &in) { cg::direct_division(2.0, other, in, 0.0, out); });
            Tally const product =
                sweep("direct_product", c, a, [&](View *out, View const &in) { cg::direct_product(2.0, in, other, 0.5, out); });
            Tally const real = sweep("real of a real", c, a, [](View *out, View const &in) { cg::real(out, in); });
            Tally const imag = sweep("imag of a real", c, a, [](View *out, View const &in) { cg::imag(out, in); });
            CHECK(by_a.refused + by_b.refused + product.refused + real.refused + imag.refused == 0);
        }
        for (Shape const &v : {vec, strided}) {
            sweep("sum_axes 0", v, c, [](View *out, View const &in) { cg::sum_axes(out, in, Sizes{0}); });
            sweep("sum_axes 1", v, c, [](View *out, View const &in) { cg::sum_axes(out, in, Sizes{1}); });
            CHECK(sweep("diagonal", v, c, [](View *out, View const &in) { cg::diagonal(out, in); }).refused == 0);
        }
    }
    RT const   ones = ramp();
    View const second(ones);
    for (Shape const &c : {column_major, row_major, padded}) {
        sweep("outer_sum", c, vec,
              [&](View *out, View const &in) { cg::outer_sum(out, std::vector<View const *>{&in, &second}, {1.0, -1.0}); });
    }
}

TEST_CASE("Operand overlap - blocks and selections", "[ComputeGraph][OperandOverlap]") {
    Shape const small{{2, 2}, {1, 2}}, small_padded{{2, 2}, {1, 4}};
    for (Shape const &c : {column_major, row_major, padded}) {
        for (Shape const &a : {column_major, row_major, padded}) {
            sweep("block_copy", c, a, [](View *out, View const &in) { cg::block_copy(out, in, Sizes{0, 0}, Sizes{0, 0}, Sizes{4, 4}); });
            sweep("gather", c, a, [](View *out, View const &in) { cg::gather(out, in, Lists{{3, 1, 0, 2}, {0, 1, 3, 2}}); });
            sweep("gather, turned", c, a,
                  [](View *out, View const &in) { cg::gather(out, in, Lists{{0, 1, 2, 3}, {0, 1, 2, 3}}, Sizes{1, 0}); });
            sweep("scatter", c, a, [](View *out, View const &in) { cg::scatter(out, in, Lists{{3, 1, 0, 2}, {0, 1, 3, 2}}); });
            sweep("scatter_add", c, a, [](View *out, View const &in) { cg::scatter_add(out, in, Lists{{3, 1, 1, 2}, {0, 1, 3, 2}}); });
        }
    }
    sweep("gather a part", small, column_major, [](View *out, View const &in) { cg::gather(out, in, Lists{{1, 2}, {0, 3}}); });
    sweep("scatter a part", column_major, small, [](View *out, View const &in) { cg::scatter(out, in, Lists{{1, 2}, {0, 3}}); });

    // Two parts of one tensor that share nothing are a copy like any other.
    RT const   start = filled_buffer();
    RT         t("t", Sizes{6, 6});
    auto const reset = [&] { std::copy_n(start.begin(), t.size(), t.begin()); };
    reset();
    RT const before = t;
    cg::block_copy(&t, t, Sizes{0, 0}, Sizes{3, 0}, Sizes{3, 6});
    CHECK(t(0, 0) == before(3, 0));
    CHECK(t(2, 5) == before(5, 5));
    CHECK(t(4, 5) == before(4, 5));
    CHECK_NOTHROW(cg::block_copy(&t, t, Sizes{1, 1}, Sizes{1, 1}, Sizes{3, 3}));
    CHECK_THROWS_AS(cg::block_copy(&t, t, Sizes{0, 0}, Sizes{1, 0}, Sizes{3, 6}), std::invalid_argument);
    CHECK_THROWS_AS(cg::block_copy(&t, t, Sizes{0, 0}, Sizes{1, 1}, Sizes{3, 3}), std::invalid_argument);

    reset();
    View columns(t, Sizes{6, 2}, Sizes{1, 6}, Sizes{0, 0}); // columns 0 and 1
    cg::gather(&columns, t, Lists{{0, 1, 2, 3, 4, 5}, {5, 3}});
    CHECK(t(2, 0) == before(2, 5));
    CHECK(t(2, 1) == before(2, 3));
    CHECK_THROWS_AS(cg::gather(&columns, t, Lists{{0, 1, 2, 3, 4, 5}, {1, 3}}), std::invalid_argument);

    reset();
    cg::scatter(&t, columns, Lists{{0, 1, 2, 3, 4, 5}, {5, 3}});
    CHECK(t(2, 5) == before(2, 0));
    CHECK(t(2, 3) == before(2, 1));
    CHECK_THROWS_AS(cg::scatter(&t, columns, Lists{{0, 1, 2, 3, 4, 5}, {1, 3}}), std::invalid_argument);

    Sizes const all{0, 1, 2, 3, 4, 5};
    CHECK_NOTHROW(cg::gather(&t, t, Lists{all, all}));
    CHECK_NOTHROW(cg::scatter(&t, t, Lists{all, all}));
}

// Tensors a graph declared all hold one placeholder address until it runs, which is not an overlap.
TEST_CASE("Operand overlap - operands declared in a graph", "[ComputeGraph][OperandOverlap]") {
    cg::Graph graph("declared");
    RT       &a = graph.declare_runtime_tensor<double>("a", Sizes{4, 4}), &b = graph.declare_runtime_tensor<double>("b", Sizes{4, 4});
    RT       &c = graph.declare_runtime_tensor<double>("c", Sizes{4, 4}), &v = graph.declare_runtime_tensor<double>("v", Sizes{4});
    RT       &w = graph.declare_runtime_tensor<double>("w", Sizes{4});

    std::optional<cg::CaptureGuard> guard(std::in_place, graph);
    CHECK_NOTHROW(cg::max_axes(&v, a, Sizes{0}));
    CHECK_NOTHROW(cg::maximum(&c, a, b));
    CHECK_NOTHROW(cg::sum_axes(&w, a, Sizes{0}));
    CHECK_NOTHROW(cg::gemm<false, false>(1.0, a, b, 0.0, &c));
    CHECK_NOTHROW(cg::gemv<false>(1.0, a, v, 0.0, &w));
    CHECK_NOTHROW(cg::ger(1.0, v, w, &c));
    CHECK_NOTHROW(cg::symm_gemm<false, false>(a, b, &c));
    CHECK_NOTHROW(cg::permute("ij <- ji", &c, a));
    CHECK_NOTHROW(cg::transpose(&c, a));
    CHECK_NOTHROW(cg::gather(&c, a, Lists{{3, 2, 1, 0}, {0, 1, 2, 3}}));

    guard.reset();

    cg::Graph in_place("in place");
    RT       &d = in_place.declare_runtime_tensor<double>("d", Sizes{4, 4});
    {
        cg::CaptureGuard const capture(in_place);
        cg::scale(0.0, &d);
        cg::transpose(&d, d);
    }
    auto passes = cg::PassManager::create_default();
    in_place.apply(passes);
    CHECK_THROWS_AS(in_place.execute(), std::invalid_argument);
}

// Rebinding can bring two operands together that were apart when the graph was captured.
TEST_CASE("Operand overlap - checked again at each replay", "[ComputeGraph][OperandOverlap]") {
    RT        a = square(1.0), b = square(2.0), c = square(3.0);
    cg::Graph graph("bound");
    {
        cg::CaptureGuard const guard(graph);
        cg::gemm<false, false>(1.0, a, b, 0.0, &c);
    }
    CHECK_NOTHROW(graph.execute());
    RT const before = c;
    graph.rebind(a, c);
    CHECK_THROWS_AS(graph.execute(), std::invalid_argument);
    CHECK(std::equal(c.begin(), c.end(), before.begin()));
}

TEST_CASE("Operand overlap - a batch is checked again at each replay", "[ComputeGraph][OperandOverlap]") {
    RT        a0 = square(1.0), a1 = square(1.5), b = square(2.0), c0 = square(3.0), c1 = square(4.0);
    cg::Graph graph("bound");
    {
        cg::CaptureGuard const guard(graph);
        cg::batched_gemm(1.0, std::vector<RT const *>{&a0, &a1}, std::vector<RT const *>{&b, &b}, 0.0, std::vector<RT *>{&c0, &c1});
    }
    CHECK_NOTHROW(graph.execute());
    RT const before = c1;
    graph.rebind(a0, c1);
    CHECK_THROWS_AS(graph.execute(), std::invalid_argument);
    CHECK(std::equal(c1.begin(), c1.end(), before.begin()));

    RT        d0 = square(3.0), d1 = square(4.0);
    cg::Graph outputs("bound outputs");
    {
        cg::CaptureGuard const guard(outputs);
        cg::batched_gemm(1.0, std::vector<RT const *>{&a0, &a1}, std::vector<RT const *>{&b, &b}, 0.0, std::vector<RT *>{&d0, &d1});
    }
    CHECK_NOTHROW(outputs.execute());
    outputs.rebind(d0, d1);
    CHECK_THROWS_AS(outputs.execute(), std::invalid_argument);
}

TEST_CASE("Operand overlap - complex parts and declared symmetry", "[ComputeGraph][OperandOverlap]") {
    using C         = std::complex<double>;
    RT       buffer = filled_buffer();
    RT const other  = square(1.0);

    // The parts of a complex tensor written over the tensor itself.
    RuntimeTensor<C> z("z", Sizes{4, 4});
    z.set_all(C{3.0, 4.0});
    View over(einsums::detail::TensorImpl<double>(reinterpret_cast<double *>(z.data()), Sizes{4, 4}, false));
    CHECK_THROWS_AS(cg::real(&over, z), std::invalid_argument);
    CHECK_THROWS_AS(cg::imag(&over, z), std::invalid_argument);
    CHECK_THROWS_AS(cg::abs(&over, z), std::invalid_argument);
    CHECK(z(1, 0) == C{3.0, 4.0});

    // A declared symmetry takes another kernel, symm, which forbids the overlap too.
    Tensor<double, 2> s("s", 4, 4), t("t", 4, 4);
    s.set_all(1.0);
    t.set_all(2.0);
    s.set_symmetry(SymmetryDescriptor::symmetric_pair(0, 1));
    CHECK_THROWS_AS(la::gemm('n', 'n', 1.0, s, t, 0.0, &t), std::invalid_argument);
    CHECK_THROWS_AS(la::gemm('n', 'n', 1.0, s, t, 0.0, &s), std::invalid_argument);
    CHECK(t(0, 0) == 2.0);
}
