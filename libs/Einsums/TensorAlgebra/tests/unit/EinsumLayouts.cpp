//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

// Every shape of contraction with every mix of operand layouts, against the reference loops. A route that flattens
// a group of indices reads it in memory order, which is the right order only if the operands that share the group
// lay it out the same way.

#include <Einsums/Hardware/Options.hpp>
#include <Einsums/Options/Get.hpp>
#include <Einsums/TensorAlgebra/TensorAlgebra.hpp>
#include <Einsums/TensorUtilities/CreateRandomTensor.hpp>
#include <Einsums/Testing/Layouts.hpp>
#include <Einsums/Testing/OperandStates.hpp>
#include <Einsums/Testing/ReferenceEinsum.hpp>
#include <Einsums/Testing/TensorCompare.hpp>

#include <algorithm>
#include <array>
#include <complex>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <Einsums/Testing.hpp>

using namespace einsums;
using namespace einsums::tensor_algebra;
using namespace einsums::index;

namespace {

#if defined(EINSUMS_HAVE_THREAD_SANITIZER) || defined(__SANITIZE_THREAD__)
constexpr bool thread_sanitizer = true;
#else
constexpr bool thread_sanitizer = false;
#endif

/// Which combinations of layouts to check: every one, or a few that between them use each order and a gap.
enum class Mixes : std::uint8_t { Every, Few };

/// The extents of the letters i, j, k, l and m.
using LetterExtents = std::array<size_t, 5>;
constexpr LetterExtents small{3, 4, 2, 5, 3};

std::vector<size_t> extents(std::string_view letters, LetterExtents const &by_letter) {
    std::vector<size_t> dims;
    for (char const letter : letters) {
        dims.push_back(by_letter[static_cast<size_t>(letter - 'i')]);
    }
    return dims;
}

template <typename T, typename... Cs, typename... As, typename... Bs>
void check_every_layout(std::string_view c, std::tuple<Cs...> const &c_indices, std::string_view a, std::tuple<As...> const &a_indices,
                        std::string_view b, std::tuple<Bs...> const &b_indices, LetterExtents const &by_letter = small,
                        Mixes mixes = Mixes::Every) {
    auto const spec      = fmt::format("{} <- {} ; {}", c, a, b);
    auto const c_layouts = testing::layouts<T>(extents(c, by_letter), 1);
    auto       a_layouts = testing::layouts<T>(extents(a, by_letter), 2);
    auto       b_layouts = testing::layouts<T>(extents(b, by_letter), 3);

    // The operands hold the same values in every layout, so one reference serves them all.
    auto                         start = c_layouts.front();
    TensorView<T, sizeof...(Cs)> C0(start.impl());
    auto const want  = testing::reference_einsum(spec, T{2}, C0, T{0.5}, TensorView<T, sizeof...(As)>(a_layouts.front().impl()),
                                                 TensorView<T, sizeof...(Bs)>(b_layouts.front().impl()));
    auto const check = [&](auto const &c_layout, auto &a_layout, auto &b_layout) {
        CAPTURE(spec, c_layout.name, a_layout.name, b_layout.name);
        auto                         c_operand = c_layout;
        TensorView<T, sizeof...(Cs)> C(c_operand.impl());
        TensorView<T, sizeof...(As)> A(a_layout.impl());
        TensorView<T, sizeof...(Bs)> B(b_layout.impl());

        einsum(T{2}, c_indices, &C, T{0.5}, a_indices, A, b_indices, B);
        CHECK_THAT(C, testing::close_to(want));
        CHECK(c_operand.gaps_untouched());
    };
    if (mixes == Mixes::Few) {
        // The first is column-major throughout; the others mix layouts.
        for (size_t n = 0; n < 4; n++) {
            check(c_layouts[n % c_layouts.size()], a_layouts[2 * n % a_layouts.size()], b_layouts[3 * n % b_layouts.size()]);
        }
        return;
    }
    for (auto const &c_layout : c_layouts) {
        for (auto &a_layout : a_layouts) {
            for (auto &b_layout : b_layouts) {
                check(c_layout, a_layout, b_layout);
            }
        }
    }
}

} // namespace

TEMPLATE_TEST_CASE("einsum outer products of every layout", "[tensor_algebra][layout]", double, std::complex<float>) {
    using T = TestType;
    check_every_layout<T>("ij", Indices{i, j}, "i", Indices{i}, "j", Indices{j});
    check_every_layout<T>("ijk", Indices{i, j, k}, "ij", Indices{i, j}, "k", Indices{k});
    check_every_layout<T>("ijk", Indices{i, j, k}, "k", Indices{k}, "ij", Indices{i, j});
    check_every_layout<T>("ijkl", Indices{i, j, k, l}, "ij", Indices{i, j}, "kl", Indices{k, l});
    check_every_layout<T>("ijkl", Indices{i, j, k, l}, "kl", Indices{k, l}, "ij", Indices{i, j});
    check_every_layout<T>("ijkl", Indices{i, j, k, l}, "ji", Indices{j, i}, "kl", Indices{k, l});
}

TEMPLATE_TEST_CASE("einsum matrix-vector products of every layout", "[tensor_algebra][layout]", double, std::complex<float>) {
    using T = TestType;
    check_every_layout<T>("i", Indices{i}, "ij", Indices{i, j}, "j", Indices{j});
    check_every_layout<T>("i", Indices{i}, "ji", Indices{j, i}, "j", Indices{j});
    check_every_layout<T>("ij", Indices{i, j}, "ijkl", Indices{i, j, k, l}, "kl", Indices{k, l});
    check_every_layout<T>("ij", Indices{i, j}, "klij", Indices{k, l, i, j}, "kl", Indices{k, l});
    check_every_layout<T>("ij", Indices{i, j}, "kl", Indices{k, l}, "ijkl", Indices{i, j, k, l});
}

TEMPLATE_TEST_CASE("einsum matrix products of every layout", "[tensor_algebra][layout]", double, std::complex<float>) {
    using T = TestType;
    check_every_layout<T>("ij", Indices{i, j}, "ik", Indices{i, k}, "kj", Indices{k, j});
    check_every_layout<T>("ij", Indices{i, j}, "ikl", Indices{i, k, l}, "klj", Indices{k, l, j});
    check_every_layout<T>("ij", Indices{i, j}, "kli", Indices{k, l, i}, "jkl", Indices{j, k, l});
    check_every_layout<T>("ijkl", Indices{i, j, k, l}, "ijm", Indices{i, j, m}, "mkl", Indices{m, k, l});
    check_every_layout<T>("klij", Indices{k, l, i, j}, "ijm", Indices{i, j, m}, "klm", Indices{k, l, m});
    check_every_layout<T>("ij", Indices{i, j}, "kil", Indices{k, i, l}, "lkj", Indices{l, k, j});
}

TEMPLATE_TEST_CASE("einsum batched products of every layout", "[tensor_algebra][layout]", double, std::complex<float>) {
    using T = TestType;
    check_every_layout<T>("ijm", Indices{i, j, m}, "ikm", Indices{i, k, m}, "kjm", Indices{k, j, m});
    check_every_layout<T>("mijk", Indices{m, i, j, k}, "mijl", Indices{m, i, j, l}, "mkl", Indices{m, k, l});
    check_every_layout<T>("mkij", Indices{m, k, i, j}, "mijl", Indices{m, i, j, l}, "mlk", Indices{m, l, k});
}

// Each shape is longer than one block of the packed engine along a different axis, or than the tiles of the
// transposes that gather an operand, so the later blocks start at offsets the small shapes never use.
TEMPLATE_TEST_CASE("einsum products larger than a block, of every layout", "[tensor_algebra][layout]", double, std::complex<float>) {
    using T = TestType;
    // The thread sanitizer takes seconds for each of these products, hours for them all. It looks
    // for races, which the threaded loops decide more than the layouts do, so under it only the run with threading
    // forced on makes these products, on a few layouts.
    if (thread_sanitizer && config::get(option::HardwareOmpMinParallelFlops) != 0) {
        SKIP("under the thread sanitizer only the threaded rerun makes the large products");
    }
    constexpr Mixes mixes = thread_sanitizer ? Mixes::Few : Mixes::Every;
    check_every_layout<T>("ij", Indices{i, j}, "ik", Indices{i, k}, "kj", Indices{k, j}, {21, 19, 4500, 1, 1}, mixes);
    check_every_layout<T>("ij", Indices{i, j}, "ik", Indices{i, k}, "kj", Indices{k, j}, {1100, 19, 23, 1, 1}, mixes);
    check_every_layout<T>("ij", Indices{i, j}, "ik", Indices{i, k}, "kj", Indices{k, j}, {19, 2100, 23, 1, 1}, mixes);
    check_every_layout<T>("ij", Indices{i, j}, "kil", Indices{k, i, l}, "lkj", Indices{l, k, j}, {21, 19, 67, 71, 1}, mixes);
    check_every_layout<T>("ikj", Indices{i, k, j}, "ijm", Indices{i, j, m}, "mk", Indices{m, k}, {35, 37, 19, 1, 300}, mixes);
    check_every_layout<T>("i", Indices{i}, "ij", Indices{i, j}, "j", Indices{j}, {300, 310, 1, 1, 1}, mixes);
    check_every_layout<T>("ij", Indices{i, j}, "i", Indices{i}, "j", Indices{j}, {300, 310, 1, 1, 1}, mixes);
    check_every_layout<T>("ij", Indices{i, j}, "ij", Indices{i, j}, "ji", Indices{j, i}, {131, 137, 1, 1, 1}, mixes);
}

TEMPLATE_TEST_CASE("einsum element-wise products of every layout", "[tensor_algebra][layout]", double, std::complex<float>) {
    using T = TestType;
    check_every_layout<T>("ij", Indices{i, j}, "ij", Indices{i, j}, "ij", Indices{i, j});
    check_every_layout<T>("ijk", Indices{i, j, k}, "ijk", Indices{i, j, k}, "ijk", Indices{i, j, k});
    check_every_layout<T>("ij", Indices{i, j}, "ij", Indices{i, j}, "ji", Indices{j, i});
    check_every_layout<T>("ij", Indices{i, j}, "ijk", Indices{i, j, k}, "ijk", Indices{i, j, k});
}

TEMPLATE_TEST_CASE("einsum over an operand that is also the output, in every layout", "[tensor_algebra][layout]", double,
                   std::complex<float>) {
    using T        = TestType;
    auto const all = testing::layouts<T>({3, 4}, 1);
    auto       b   = testing::layouts<T>({3, 4}, 2);
    auto       row = testing::layouts<T>({4}, 3);
    for (auto const &layout : all) {
        CAPTURE(layout.name);
        auto             first = layout, second = layout, third = layout;
        TensorView<T, 2> C(first.impl()), D(second.impl()), E(third.impl());
        TensorView<T, 2> B(b.front().impl());
        TensorView<T, 1> v(row.front().impl());
        auto const       product = testing::reference_einsum("ij <- ij ; ij", T{2}, C, T{0.5}, C, B);
        auto const       scaled  = testing::reference_einsum("ij <- ij ; j", T{2}, D, T{0.5}, D, v);

        einsum(T{2}, Indices{i, j}, &C, T{0.5}, Indices{i, j}, C, Indices{i, j}, B);
        CHECK_THAT(C, testing::close_to(product));
        einsum(T{2}, Indices{i, j}, &D, T{0.5}, Indices{i, j}, D, Indices{j}, v);
        CHECK_THAT(D, testing::close_to(scaled));
        CHECK(first.gaps_untouched());
        CHECK(second.gaps_untouched());

        // Any other use of the output is refused, and leaves it alone.
        CHECK_THROWS_AS(einsum(T{0}, Indices{i, j}, &E, T{1}, Indices{i, k}, B, Indices{k, j}, E), std::invalid_argument);
        CHECK(third.buffer == layout.buffer);
    }
}

// The letters match, so this is allowed, but an element is written before another one reads it.
TEST_CASE("an element-wise einsum over an operand that overlaps the output", "[tensor_algebra][layout]") {
    for (size_t const n : {5U, 100U, 5000U}) {
        for (ptrdiff_t const shift : {1, -1, 3}) {
            CAPTURE(n, shift);
            std::vector<double> data(n + 8), factor(n, 2.0);
            for (size_t x = 0; x < data.size(); x++) {
                data[x] = static_cast<double>(x % 97) + 1.0;
            }
            auto const                  before = data;
            TensorView<double, 1>       A(data.data() + 4, Dim<1>{n}), C(data.data() + 4 + shift, Dim<1>{n});
            TensorView<double, 1> const B(factor.data(), Dim<1>{n});
            einsum(0.5, Indices{i}, &C, 1.0, Indices{i}, A, Indices{i}, B);
            size_t wrong = 0;
            for (size_t x = 0; x < n; x++) {
                size_t const at = x + 4 + static_cast<size_t>(shift);
                wrong += data[at] != 0.5 * before[at] + 2.0 * before[x + 4] ? 1 : 0;
            }
            CHECK(wrong == 0);
        }
    }
}

// These read through a pointer that is not one, or took a tensor moved from for an empty one and only scaled C.
TEST_CASE("typed operations refuse a tensor with no elements to use", "[tensor_algebra][layout]") {
    auto const              A      = create_random_tensor<double>("A", 3, 3);
    auto const              B      = create_random_tensor<double>("B", 3, 3);
    auto                    C      = create_random_tensor<double>("C", 3, 3);
    Tensor<double, 2> const before = C;

    testing::for_each_state_without_elements<double, 2>({3, 3}, [&](std::string const &state, Tensor<double, 2> &bad) {
        CAPTURE(state);
        CHECK_THROWS_AS(einsum(0.5, Indices{i, j}, &C, 1.0, Indices{i, k}, bad, Indices{k, j}, B), std::logic_error);
        CHECK_THROWS_AS(einsum(0.5, Indices{i, j}, &C, 1.0, Indices{i, k}, A, Indices{k, j}, bad), std::logic_error);
        CHECK_THROWS_AS(einsum(0.0, Indices{i, j}, &bad, 1.0, Indices{i, k}, A, Indices{k, j}, B), std::logic_error);
        double trace = 7.0;
        CHECK_THROWS_AS(einsum(0.5, Indices{}, &trace, 1.0, Indices{i, j}, bad, Indices{i, j}, B), std::logic_error);
        CHECK(trace == 7.0);

        CHECK_THROWS_AS(permute(0.5, Indices{i, j}, &C, 1.0, Indices{j, i}, bad), std::logic_error);
        CHECK_THROWS_AS(permute(0.0, Indices{i, j}, &bad, 1.0, Indices{j, i}, A), std::logic_error);
        CHECK_THROWS_AS(element_transform(&bad, [](double x) { return x + 1.0; }), std::logic_error);
        CHECK_THROWS_AS(element([](double x, double y) { return x + y; }, &C, bad), std::logic_error);
        CHECK_THROWS_AS(element([](double x, double y) { return x + y; }, &bad, C), std::logic_error);
    });
    CHECK(std::equal(C.data(), C.data() + C.size(), before.data()));
}
