//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

// Every shape of contraction with every mix of operand layouts, against the reference loops. A route that flattens
// a group of indices reads it in memory order, which is the right order only if the operands that share the group
// lay it out the same way.

#include <Einsums/TensorAlgebra/TensorAlgebra.hpp>
#include <Einsums/TensorUtilities/CreateRandomTensor.hpp>
#include <Einsums/Testing/ReferenceEinsum.hpp>
#include <Einsums/Testing/TensorCompare.hpp>

#include <array>
#include <complex>
#include <string_view>

#include <Einsums/Testing.hpp>

using namespace einsums;
using namespace einsums::tensor_algebra;
using namespace einsums::index;

namespace {

enum class Layout { ColumnMajor, RowMajor, Strided };
constexpr std::array layouts{Layout::ColumnMajor, Layout::RowMajor, Layout::Strided};

/// A tensor of @p dims in the given layout. The strided one is every second element of a larger tensor.
template <typename T, size_t Rank>
struct Laid {
    Laid(Layout layout, std::array<size_t, Rank> const &dims)
        : parent(std::apply(
              [&](auto... dim) {
                  return Tensor<T, Rank + 1>(layout == Layout::RowMajor, "parent", size_t{layout == Layout::Strided ? 2U : 1U}, dim...);
              },
              dims)),
          view(std::apply([&](auto... dim) { return TensorView<T, Rank>(parent(0, Range{0, static_cast<ptrdiff_t>(dim)}...)); }, dims)) {
        auto const values = std::apply([](auto... dim) { return create_random_tensor<T>("values", dim...); }, dims);
        parent.set_all(T{99});
        view = values;
    }

    Tensor<T, Rank + 1> parent;
    TensorView<T, Rank> view;
};

constexpr size_t extent(char letter) {
    constexpr std::array<size_t, 5> extents{3, 4, 2, 5, 3};
    return extents[static_cast<size_t>(letter - 'i')];
}

template <size_t N>
std::array<size_t, N> extents(std::string_view letters) {
    REQUIRE(letters.size() == N);
    std::array<size_t, N> dims{};
    for (size_t axis = 0; axis < N; axis++) {
        dims[axis] = extent(letters[axis]);
    }
    return dims;
}

template <typename T, typename... Cs, typename... As, typename... Bs>
void check_every_layout(std::string_view c, std::tuple<Cs...> const &c_indices, std::string_view a, std::tuple<As...> const &a_indices,
                        std::string_view b, std::tuple<Bs...> const &b_indices) {
    auto const spec = fmt::format("{} <- {} ; {}", c, a, b);
    for (auto const c_layout : layouts) {
        for (auto const a_layout : layouts) {
            for (auto const b_layout : layouts) {
                CAPTURE(spec, static_cast<int>(c_layout), static_cast<int>(a_layout), static_cast<int>(b_layout));
                Laid<T, sizeof...(Cs)> C(c_layout, extents<sizeof...(Cs)>(c));
                Laid<T, sizeof...(As)> A(a_layout, extents<sizeof...(As)>(a));
                Laid<T, sizeof...(Bs)> B(b_layout, extents<sizeof...(Bs)>(b));

                auto const want = testing::reference_einsum(spec, T{2}, C.view, T{0.5}, A.view, B.view);
                einsum(T{2}, c_indices, &C.view, T{0.5}, a_indices, A.view, b_indices, B.view);
                CHECK_THAT(C.view, testing::close_to(want));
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

TEMPLATE_TEST_CASE("einsum element-wise products of every layout", "[tensor_algebra][layout]", double, std::complex<float>) {
    using T = TestType;
    check_every_layout<T>("ij", Indices{i, j}, "ij", Indices{i, j}, "ij", Indices{i, j});
    check_every_layout<T>("ijk", Indices{i, j, k}, "ijk", Indices{i, j, k}, "ijk", Indices{i, j, k});
    check_every_layout<T>("ij", Indices{i, j}, "ij", Indices{i, j}, "ji", Indices{j, i});
    check_every_layout<T>("ij", Indices{i, j}, "ijk", Indices{i, j, k}, "ijk", Indices{i, j, k});
}
