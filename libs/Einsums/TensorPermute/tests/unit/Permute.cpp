//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

// The character-index permute on rank-erased tensors. Every expected value here comes from index
// arithmetic over the raw storage, so nothing above this module is used to check it.

#include <Einsums/Errors/Error.hpp>
#include <Einsums/TensorImpl/TensorImpl.hpp>
#include <Einsums/TensorPermute/Permute.hpp>
#include <Einsums/Testing/Layouts.hpp>

#include <array>
#include <complex>
#include <cstddef>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <Einsums/Testing.hpp>

using einsums::detail::TensorImpl;
namespace tp = einsums::tensor_permute;

namespace {

template <typename T>
struct is_complex : std::false_type {};
template <typename T>
struct is_complex<std::complex<T>> : std::true_type {};

/// A distinct value for each flat position, with a nonzero imaginary part for complex types so
/// that conjugation is visible.
template <typename T>
T value_for(size_t n) {
    if constexpr (is_complex<T>::value) {
        return T{static_cast<typename T::value_type>(n + 1), static_cast<typename T::value_type>(0.5 * static_cast<double>(n) - 3.0)};
    } else {
        return static_cast<T>(n + 1);
    }
}

template <typename T>
void check_close(T got, T want) {
    if constexpr (is_complex<T>::value) {
        CHECK(got.real() == Catch::Approx(want.real()));
        CHECK(got.imag() == Catch::Approx(want.imag()));
    } else {
        CHECK(got == Catch::Approx(want));
    }
}

/// Storage for one operand plus a TensorImpl over it. @p pad adds unused elements to the leading
/// dimension, so the operand is a strided view into its buffer rather than contiguous. @p inner
/// spaces the elements of the fastest axis that far apart, as a slice C(1, :, :) of a tensor whose
/// first axis has extent @p inner is laid out: no axis then has a unit stride.
template <typename T, size_t Rank>
struct Operand {
    std::vector<T>           storage;
    std::array<size_t, Rank> dims;
    std::array<size_t, Rank> strides;
    TensorImpl<T>            impl;

    Operand(std::array<size_t, Rank> d, bool row_major, size_t pad = 0, size_t inner = 1) : dims(d), strides{}, impl() {
        size_t running = inner;
        if (row_major) {
            for (size_t k = Rank; k-- > 0;) {
                strides[k] = running;
                running *= dims[k] + (k == Rank - 1 ? pad : 0);
            }
        } else {
            for (size_t k = 0; k < Rank; ++k) {
                strides[k] = running;
                running *= dims[k] + (k == 0 ? pad : 0);
            }
        }
        storage.assign(running, T{0});
        impl = TensorImpl<T>(storage.data(), dims, strides);
    }

    T &at(std::array<size_t, Rank> const &index) {
        size_t offset = 0;
        for (size_t k = 0; k < Rank; ++k)
            offset += index[k] * strides[k];
        return storage[offset];
    }

    /// Visit every index of the operand in lexicographic order.
    template <typename F>
    void for_each(F &&f) {
        std::array<size_t, Rank> index{};
        size_t                   total = 1;
        for (size_t k = 0; k < Rank; ++k)
            total *= dims[k];
        for (size_t n = 0; n < total; ++n) {
            size_t rest = n;
            for (size_t k = Rank; k-- > 0;) {
                index[k] = rest % dims[k];
                rest /= dims[k];
            }
            f(index, n);
        }
    }
};

/// A(i, j, k) with distinct values, and C laid out for C(k, i, j).
template <typename T>
void check_cyclic(bool a_row_major, bool c_row_major, size_t a_pad, size_t c_pad) {
    Operand<T, 3> A({2, 3, 4}, a_row_major, a_pad);
    Operand<T, 3> C({4, 2, 3}, c_row_major, c_pad);
    A.for_each([&](auto const &idx, size_t n) { A.at(idx) = value_for<T>(n); });

    // "kij" <- "ijk" is a 3-cycle, so it differs from its own inverse ("jki" <- "ijk"). A kernel
    // that built the inverse permutation passed every transpose and failed here.
    tp::permute("kij <- ijk", T{0}, &C.impl, T{1}, A.impl);

    A.for_each([&](auto const &idx, size_t) { CHECK(C.at({idx[2], idx[0], idx[1]}) == A.at(idx)); });
}

} // namespace

TEMPLATE_TEST_CASE("TensorPermute - a cyclic permutation in every storage order", "[TensorPermute]", float, double, std::complex<float>,
                   std::complex<double>) {
    // Each pair takes a different branch of compile_permute.
    SECTION("column-major to column-major") {
        check_cyclic<TestType>(false, false, 0, 0);
    }
    SECTION("row-major to row-major") {
        check_cyclic<TestType>(true, true, 0, 0);
    }
    SECTION("row-major to column-major") {
        check_cyclic<TestType>(true, false, 0, 0);
    }
    SECTION("column-major to row-major") {
        check_cyclic<TestType>(false, true, 0, 0);
    }
}

TEMPLATE_TEST_CASE("TensorPermute - an axis map runs the same plan as the index string", "[TensorPermute]", float, double) {
    // The entry a caller already holding the permutation uses, so nothing encodes it into
    // characters for HPTT to decode again. C(k, i, j) reads A's axes 2, 0, 1.
    for (bool const a_row_major : {false, true}) {
        for (bool const c_row_major : {false, true}) {
            CAPTURE(a_row_major, c_row_major);
            Operand<TestType, 3> A({2, 3, 4}, a_row_major);
            Operand<TestType, 3> C({4, 2, 3}, c_row_major);
            A.for_each([&](auto const &idx, size_t n) { A.at(idx) = value_for<TestType>(n); });

            std::array<int, 3> const c_to_a{2, 0, 1};
            tp::detail::permute<false, TestType>(TestType{0}, std::span<int const>{c_to_a}, &C.impl, TestType{1}, A.impl);

            A.for_each([&](auto const &idx, size_t) { CHECK(C.at({idx[2], idx[0], idx[1]}) == A.at(idx)); });
        }
    }

    Operand<TestType, 3>     A({2, 3, 4}, false);
    Operand<TestType, 3>     C({4, 2, 3}, false);
    std::array<int, 3> const repeated{2, 2, 1};
    CHECK_THROWS(tp::detail::compile_permute<false, TestType>(TestType{0}, std::span<int const>{repeated}, &C.impl, TestType{1}, A.impl));
}

TEMPLATE_TEST_CASE("TensorPermute - padded operands", "[TensorPermute]", float, double, std::complex<float>, std::complex<double>) {
    // A leading dimension wider than the extent makes each operand a view into its buffer.
    SECTION("column-major") {
        check_cyclic<TestType>(false, false, 3, 2);
    }
    SECTION("row-major") {
        check_cyclic<TestType>(true, true, 1, 5);
    }
}

// A fastest axis whose stride is not 1, on either side. HPTT takes that stride as the inner stride
// and places axis i at the inner stride times the outer sizes of the faster axes, so an axis's
// outer size is the ratio of neighbouring strides. The plan once divided that ratio by the inner
// stride a second time: a slice C(1, :, :) of a 3 x 17 x 19 tensor came out as outer size 5 for an
// axis of extent 17 and was rejected ("HPTT: outerSizeB invalid"), and Sort+GEMM, which writes its
// result through this permute, threw on an einsum into such a slice (float on a rung without SME,
// where PackedGemm declines it). HPTT's own half, a scalar remainder that wrote past such a C, is
// pinned in HPTT's InnerStride test.
TEMPLATE_TEST_CASE("TensorPermute - a fastest axis with a non-unit stride", "[TensorPermute]", float, double, std::complex<float>,
                   std::complex<double>) {
    for (bool const row_major : {false, true}) {
        for (auto [a_inner, c_inner] :
             {std::pair{size_t{1}, size_t{3}}, std::pair{size_t{2}, size_t{1}}, std::pair{size_t{3}, size_t{2}}}) {
            CAPTURE(row_major, a_inner, c_inner);
            Operand<TestType, 3> A({2, 3, 4}, row_major, 0, a_inner);
            Operand<TestType, 3> C({4, 2, 3}, row_major, 1, c_inner);
            A.for_each([&](auto const &idx, size_t n) { A.at(idx) = value_for<TestType>(n); });

            tp::permute("kij <- ijk", TestType{0}, &C.impl, TestType{1}, A.impl);

            A.for_each([&](auto const &idx, size_t) { CHECK(C.at({idx[2], idx[0], idx[1]}) == A.at(idx)); });
        }
    }
}

TEMPLATE_TEST_CASE("TensorPermute - prefactors scale the output and the input", "[TensorPermute]", float, double, std::complex<float>,
                   std::complex<double>) {
    Operand<TestType, 2> A({3, 5}, false);
    Operand<TestType, 2> C({5, 3}, false);
    A.for_each([&](auto const &idx, size_t n) { A.at(idx) = value_for<TestType>(n); });
    C.for_each([&](auto const &idx, size_t n) { C.at(idx) = value_for<TestType>(100 + n); });
    auto const before = C.storage;

    TestType const beta{0.5};
    TestType const alpha{2};
    tp::permute("ji <- ij", beta, &C.impl, alpha, A.impl);

    C.for_each([&](auto const &idx, size_t) {
        size_t const flat = idx[0] * C.strides[0] + idx[1] * C.strides[1];
        check_close(C.at(idx), beta * before[flat] + alpha * A.at({idx[1], idx[0]}));
    });
}

TEMPLATE_TEST_CASE("TensorPermute - conjugating the input", "[TensorPermute]", std::complex<float>, std::complex<double>) {
    Operand<TestType, 2> A({3, 4}, false);
    Operand<TestType, 2> C({4, 3}, false);
    A.for_each([&](auto const &idx, size_t n) { A.at(idx) = value_for<TestType>(n); });

    tp::permute<true>("ji <- ij", TestType{0}, &C.impl, TestType{1}, A.impl);

    A.for_each([&](auto const &idx, size_t) { CHECK(C.at({idx[1], idx[0]}) == std::conj(A.at(idx))); });
}

TEMPLATE_TEST_CASE("TensorPermute - a compiled plan runs again on new data", "[TensorPermute]", float, double) {
    Operand<TestType, 2> A({3, 4}, false);
    Operand<TestType, 2> C({4, 3}, false);
    auto                 plan = tp::compile_permute("ji <- ij", TestType{0}, &C.impl, TestType{1}, A.impl);

    // Compiling does not run it.
    C.for_each([&](auto const &idx, size_t) { CHECK(C.at(idx) == TestType{0}); });

    Operand<TestType, 2> A2({3, 4}, false);
    Operand<TestType, 2> C2({4, 3}, false);
    A2.for_each([&](auto const &idx, size_t n) { A2.at(idx) = value_for<TestType>(n); });
    tp::permute(&C2.impl, A2.impl, plan);

    A2.for_each([&](auto const &idx, size_t) { CHECK(C2.at({idx[1], idx[0]}) == A2.at(idx)); });
}

TEMPLATE_TEST_CASE("TensorPermute - transpose", "[TensorPermute]", float, double, std::complex<float>, std::complex<double>) {
    Operand<TestType, 2> A({3, 5}, false);
    A.for_each([&](auto const &idx, size_t n) { A.at(idx) = value_for<TestType>(n); });

    SECTION("computes the transpose") {
        Operand<TestType, 2> C({5, 3}, false);
        tp::transpose(&C.impl, A.impl);
        A.for_each([&](auto const &idx, size_t) { CHECK(C.at({idx[1], idx[0]}) == A.at(idx)); });
    }

    SECTION("rejects an output too small for the transposed input") {
        Operand<TestType, 2> C({3, 5}, false);
        CHECK_THROWS_AS(tp::transpose(&C.impl, A.impl), einsums::DimensionError);
    }

    SECTION("rejects operands that are not matrices") {
        Operand<TestType, 3> T3({3, 5, 2}, false);
        Operand<TestType, 2> C({5, 3}, false);
        CHECK_THROWS_AS(tp::transpose(&C.impl, T3.impl), einsums::RankError);
    }
}

TEST_CASE("TensorPermute - the index strings are checked before HPTT sees them", "[TensorPermute]") {
    // These used to get past the check: difference() erased from the first match to the end of the
    // string, so "ij" less "ki" came out empty and the mismatch reached HPTT as a permutation with a
    // -1 in it, which HPTT answered by ending the process.
    Operand<double, 2> A({3, 4}, false);
    Operand<double, 2> C({4, 3}, false);

    SECTION("a letter only in the input") {
        CHECK_THROWS_AS(tp::permute("ki <- ij", 0.0, &C.impl, 1.0, A.impl), einsums::RankError);
    }
    SECTION("a letter only in the output") {
        CHECK_THROWS_AS(tp::permute("ji <- ik", 0.0, &C.impl, 1.0, A.impl), einsums::RankError);
    }
    SECTION("more letters than axes") {
        CHECK_THROWS_AS(tp::permute("jik <- ijk", 0.0, &C.impl, 1.0, A.impl), einsums::RankError);
    }
    SECTION("fewer letters than axes") {
        CHECK_THROWS_AS(tp::permute("j <- i", 0.0, &C.impl, 1.0, A.impl), einsums::RankError);
    }
}

TEMPLATE_TEST_CASE("TensorPermute - empty operands", "[TensorPermute]", float, double, std::complex<float>, std::complex<double>) {
    // Zero extents are valid tensors. HPTT rejects them, so the kernel must not hand them over.
    Operand<TestType, 3> A({2, 0, 4}, false);
    Operand<TestType, 3> C({4, 2, 0}, false);

    SECTION("permute does nothing") {
        CHECK_NOTHROW(tp::permute("kij <- ijk", TestType{0}, &C.impl, TestType{1}, A.impl));
    }

    SECTION("compile_permute has no plan, and running it does nothing") {
        auto plan = tp::compile_permute("kij <- ijk", TestType{0}, &C.impl, TestType{1}, A.impl);
        CHECK(plan == nullptr);
        CHECK_NOTHROW(tp::permute(&C.impl, A.impl, plan));
    }

    SECTION("transpose does nothing") {
        Operand<TestType, 2> M({0, 3}, false);
        Operand<TestType, 2> MT({3, 0}, false);
        CHECK_NOTHROW(tp::transpose(&MT.impl, M.impl));
    }
}

namespace {

/// The smallest thing that counts as a tensor here: a ValueType and an impl(). Real tensors come
/// from a module above this one, which these tests do not use.
template <typename T, size_t Rank>
struct FakeTensor {
    using ValueType = T;
    Operand<T, Rank> operand;

    explicit FakeTensor(std::array<size_t, Rank> dims) : operand(dims, false) {}
    TensorImpl<T>       &impl() { return operand.impl; }
    TensorImpl<T> const &impl() const { return operand.impl; }
};

} // namespace

TEMPLATE_TEST_CASE("TensorPermute - tensors are taken as they are, without impl() at the call site", "[TensorPermute]", float, double,
                   std::complex<float>, std::complex<double>) {
    static_assert(tp::HasTensorImpl<FakeTensor<TestType, 2>>);
    static_assert(!tp::HasTensorImpl<TensorImpl<TestType>>);

    FakeTensor<TestType, 3> A({2, 3, 4});
    A.operand.for_each([&](auto const &idx, size_t n) { A.operand.at(idx) = value_for<TestType>(n); });

    SECTION("permute") {
        FakeTensor<TestType, 3> C({4, 2, 3});
        tp::permute("kij <- ijk", TestType{0}, &C, TestType{1}, A);
        A.operand.for_each([&](auto const &idx, size_t) { CHECK(C.operand.at({idx[2], idx[0], idx[1]}) == A.operand.at(idx)); });
    }

    SECTION("transpose") {
        FakeTensor<TestType, 2> M({3, 5}), MT({5, 3});
        M.operand.for_each([&](auto const &idx, size_t n) { M.operand.at(idx) = value_for<TestType>(n); });
        tp::transpose(&MT, M);
        M.operand.for_each([&](auto const &idx, size_t) { CHECK(MT.operand.at({idx[1], idx[0]}) == M.operand.at(idx)); });
    }
}

TEST_CASE("TensorPermute - the spec grammar", "[TensorPermute]") {
    using einsums::tensor_permute::detail::parse_permute_spec;
    // Each side becomes one character per axis; names are re-encoded in order of appearance in A.
    CHECK(parse_permute_spec("ji <- ij") == std::pair<std::string, std::string>{"ba", "ab"});
    CHECK(parse_permute_spec("ij -> ji") == std::pair<std::string, std::string>{"ba", "ab"});
    CHECK(parse_permute_spec("nu,mu <- mu,nu") == std::pair<std::string, std::string>{"ba", "ab"});
    CHECK(parse_permute_spec(" k i j<-i j k ") == std::pair<std::string, std::string>{"cab", "abc"});

    CHECK_THROWS_AS(parse_permute_spec("ji ij"), std::invalid_argument);           // no arrow
    CHECK_THROWS_AS(parse_permute_spec("j(i) <- ij"), std::invalid_argument);      // not a name
    CHECK_THROWS_AS(parse_permute_spec("mu,,nu <- mu,nu"), std::invalid_argument); // empty name

    // The spec forms reach the same kernel; the multi-character spelling transposes too.
    Operand<double, 2> A({3, 4}, false);
    Operand<double, 2> C({4, 3}, false);
    A.for_each([&](auto const &idx, size_t n) { A.at(idx) = value_for<double>(n); });
    tp::permute("nu,mu <- mu,nu", 0.0, &C.impl, 1.0, A.impl);
    A.for_each([&](auto const &idx, size_t) { CHECK(C.at({idx[1], idx[0]}) == A.at(idx)); });
}

TEMPLATE_TEST_CASE("TensorPermute - the overwrite shorthand", "[TensorPermute]", float, double) {
    FakeTensor<TestType, 2> M({3, 5}), MT({5, 3});
    M.operand.for_each([&](auto const &idx, size_t n) { M.operand.at(idx) = value_for<TestType>(n); });
    MT.operand.for_each([&](auto const &idx, size_t) { MT.operand.at(idx) = TestType{99}; });
    tp::permute("ji <- ij", &MT, M);
    M.operand.for_each([&](auto const &idx, size_t) { CHECK(MT.operand.at({idx[1], idx[0]}) == M.operand.at(idx)); });
}

TEMPLATE_TEST_CASE("TensorPermute - an extent-1 axis whatever its stride says", "[TensorPermute]", float, double, std::complex<float>,
                   std::complex<double>) {
    // An extent-1 axis is never stepped along, so its stride carries no information, and a
    // permute_view hands over whatever stride the axis had in its parent. The outer sizes HPTT is
    // given used to be read off every stride, so such a stride made one of them smaller than its
    // extent and the plan was rejected: A(i, j, k) with extents (2, 1, 3) and j's stride 6 gave
    // i an outer size of 2/6 = 0. The fuzzer reached it through "ikj <- ijk ; ijk" on a view.
    struct Layout {
        char const           *name;
        std::array<size_t, 3> dims;
        std::array<size_t, 3> strides;
    };
    // Every case is the 6 elements of a column-major (2, 3) block, with the extent-1 axis put in
    // a different place and given a stride larger, smaller, or equal to what a packed tensor has.
    std::array<Layout, 7> const layouts{{
        {"middle axis, stride past the end", {2, 1, 3}, {1, 6, 2}},
        {"middle axis, stride of one", {2, 1, 3}, {1, 1, 2}},
        {"fastest axis", {1, 2, 3}, {2, 1, 2}},
        {"slowest axis", {2, 3, 1}, {1, 2, 5}},
        {"two of them", {1, 6, 1}, {5, 1, 7}},
        // A leading or trailing extent-1 stride used to decide the layout flag as well.
        {"fastest axis, stride past the end", {1, 2, 3}, {6, 1, 2}},
        {"slowest axis, stride of one", {2, 3, 1}, {1, 2, 1}},
    }};
    for (auto const &layout : layouts) {
        CAPTURE(layout.name);
        std::vector<TestType> a_data(6);
        for (size_t n = 0; n < a_data.size(); ++n) {
            a_data[n] = value_for<TestType>(n);
        }
        TensorImpl<TestType> const A(a_data.data(), layout.dims, layout.strides);

        // C(i, k, j) = A(i, j, k), packed column-major.
        std::array<size_t, 3> const c_dims{layout.dims[0], layout.dims[2], layout.dims[1]};
        std::array<size_t, 3> const c_strides{1, c_dims[0], c_dims[0] * c_dims[1]};
        std::vector<TestType>       c_data(6, TestType{0});
        TensorImpl<TestType>        C(c_data.data(), c_dims, c_strides);

        tp::permute("ikj <- ijk", TestType{0}, &C, TestType{1}, A);

        for (size_t i = 0; i < layout.dims[0]; ++i) {
            for (size_t j = 0; j < layout.dims[1]; ++j) {
                for (size_t k = 0; k < layout.dims[2]; ++k) {
                    size_t const a_at = i * layout.strides[0] + j * layout.strides[1] + k * layout.strides[2];
                    size_t const c_at = i * c_strides[0] + k * c_strides[1] + j * c_strides[2];
                    CHECK(c_data[c_at] == a_data[a_at]);
                }
            }
        }
    }
}

TEMPLATE_TEST_CASE("TensorPermute - mismatched extents", "[TensorPermute]", float, double) {
    // The output must have the input's extents, axis for axis. A larger output used to be accepted
    // and only its leading block written, while the typed engine's generic loop walked the larger
    // index space and read the input out of bounds. Both engines now reject it here.
    Operand<TestType, 2> A({3, 4}, false);

    SECTION("a larger output") {
        Operand<TestType, 2> C({5, 3}, false);
        CHECK_THROWS_AS(tp::permute("ji <- ij", TestType{0}, &C.impl, TestType{1}, A.impl), einsums::DimensionError);
    }
    SECTION("the extents of the unpermuted layout") {
        Operand<TestType, 2> C({3, 4}, false);
        CHECK_THROWS_AS(tp::permute("ji <- ij", TestType{0}, &C.impl, TestType{1}, A.impl), einsums::DimensionError);
    }
    SECTION("an empty output against a non-empty input") {
        Operand<TestType, 2> C({0, 3}, false);
        CHECK_THROWS_AS(tp::permute("ji <- ij", TestType{0}, &C.impl, TestType{1}, A.impl), einsums::DimensionError);
    }
    SECTION("transpose into a larger output") {
        Operand<TestType, 2> C({5, 4}, false);
        CHECK_THROWS_AS(tp::transpose(&C.impl, A.impl), einsums::DimensionError);
    }
}

// HPTT takes its outer sizes from ratios of neighbouring strides, so axes stored in another order than they are
// numbered were refused, and a stride that is no multiple of the one before it was rounded to one that is.
TEMPLATE_TEST_CASE("TensorPermute - every memory layout of both operands", "[TensorPermute][layout]", float, std::complex<double>) {
    using T = TestType;
    for (auto const &spec : {"ijk <- ijk", "jki <- ijk", "kji <- ijk", "ikj <- ijk"}) {
        std::string const letters = std::string(spec).substr(0, 3);
        for (auto const &a_dims : {std::vector<size_t>{3, 4, 5}, std::vector<size_t>{1, 4, 5}, std::vector<size_t>{3, 1, 5}}) {
            std::vector<size_t> c_dims;
            for (char const letter : letters) {
                c_dims.push_back(a_dims[static_cast<size_t>(letter - 'i')]);
            }
            auto a_layouts = einsums::testing::layouts<T>(a_dims, 1);
            for (auto const &c_layout : einsums::testing::layouts<T>(c_dims, 2)) {
                for (auto &a : a_layouts) {
                    auto c = c_layout;
                    CAPTURE(spec, a.name, c.name, einsums::testing::shape_name(a_dims));
                    auto       C = c.impl();
                    auto const A = a.impl();
                    REQUIRE_NOTHROW(einsums::tensor_permute::permute(spec, T{2}, &C, T{3}, A));
                    size_t wrong = 0;
                    einsums::testing::for_each_index(c_dims, [&](std::vector<size_t> const &index) {
                        std::vector<size_t> from(3);
                        for (size_t axis = 0; axis < 3; axis++) {
                            from[static_cast<size_t>(letters[axis] - 'i')] = index[axis];
                        }
                        auto const want = T{2} * const_cast<einsums::testing::Layout<T> &>(c_layout).at(index) + T{3} * a.at(from);
                        wrong += einsums::testing::layout_close(c.at(index), want, 8.0) ? 0 : 1;
                    });
                    CHECK(wrong == 0);
                    CHECK(c.gaps_untouched());
                }
            }
        }
    }
}

// Every second row of a nine-row matrix, and every second element of a slice whose rows are nine apart.
TEST_CASE("TensorPermute - strides that are no multiple of each other", "[TensorPermute][layout]") {
    std::array<size_t, 2> const dims{3, 4}, back{4, 3};
    for (auto const &strides : {std::array<size_t, 2>{2, 9}, std::array<size_t, 2>{9, 2}, std::array<size_t, 2>{3, 10}}) {
        CAPTURE(strides[0], strides[1]);
        std::vector<double> a(64), c(64, -1.0);
        for (size_t n = 0; n < a.size(); n++) {
            a[n] = static_cast<double>(n);
        }
        TensorImpl<double> const A(a.data(), dims, strides);
        TensorImpl<double>       C(c.data(), back, std::array<size_t, 2>{1, 4});
        einsums::tensor_permute::permute("ji <- ij", 0.0, &C, 1.0, A);
        std::vector<double> d(64, -1.0);
        TensorImpl<double>  D(d.data(), dims, strides);
        einsums::tensor_permute::permute("ij <- ji", 0.0, &D, 1.0, C);
        for (size_t row = 0; row < 3; row++) {
            for (size_t col = 0; col < 4; col++) {
                CAPTURE(row, col);
                CHECK(C.subscript(col, row) == A.subscript(row, col));
                CHECK(D.subscript(row, col) == A.subscript(row, col));
            }
        }
        CHECK(std::count(d.begin(), d.end(), -1.0) == 64 - 12);
    }
}

// No plan describes these strides, so a plan is refused, and permute walks the elements instead.
TEST_CASE("TensorPermute - a permute without a plan", "[TensorPermute][layout]") {
    using T                         = std::complex<double>;
    double const                nan = std::numeric_limits<double>::quiet_NaN();
    std::array<size_t, 2> const dims{3, 4}, back{4, 3}, odd{2, 9}, packed{1, 4};
    std::vector<T>              a(40), c(12, T{nan, nan}), one{T{2, 3}}, other{T{5, 7}};
    for (size_t n = 0; n < a.size(); n++) {
        a[n] = value_for<T>(n);
    }
    TensorImpl<T> const A(a.data(), dims, odd);
    TensorImpl<T>       C(c.data(), back, packed);
    CHECK_THROWS_AS(tp::compile_permute("ji <- ij", T{0}, &C, T{1}, A), std::invalid_argument);

    // A zero beta assigns over what C held, and the conjugate is the input's.
    tp::permute<true>("ji <- ij", T{0}, &C, T{0, 2}, A);
    for (size_t row = 0; row < 3; row++) {
        for (size_t col = 0; col < 4; col++) {
            check_close(C.subscript(col, row), T{0, 2} * std::conj(A.subscript(row, col)));
        }
    }

    // Wrong extents are still refused.
    TensorImpl<T> wrong(c.data(), dims, std::array<size_t, 2>{1, 3});
    CHECK_THROWS_AS(tp::permute("ji <- ij", T{0}, &wrong, T{1}, A), einsums::DimensionError);

    // A scalar has no axis for HPTT to walk.
    std::vector<size_t> const none;
    TensorImpl<T> const       from(one.data(), none, none);
    TensorImpl<T>             into(other.data(), none, none);
    tp::detail::permute(T{2}, std::span<int const>{}, &into, T{1}, from);
    check_close(other[0], T{12, 17});
}

// Transposing a matrix onto itself returned numbers from neither matrix.
TEST_CASE("permute refuses an output that overlaps its input", "[tensor_permute]") {
    std::vector<double> buffer(32);
    for (size_t n = 0; n < buffer.size(); n++) {
        buffer[n] = static_cast<double>(n);
    }
    std::vector<double> const   before = buffer;
    std::array<size_t, 2> const dims{4, 4}, strides{1, 4};
    TensorImpl<double>          matrix(buffer.data(), dims, strides), shifted(buffer.data() + 4, dims, strides);

    CHECK_THROWS_AS(tp::permute("ji <- ij", 0.0, &matrix, 1.0, matrix), std::invalid_argument);
    CHECK_THROWS_AS(tp::permute("ij <- ij", 0.0, &matrix, 1.0, shifted), std::invalid_argument);
    CHECK_THROWS_AS(tp::transpose(&shifted, matrix), std::invalid_argument);

    std::vector<double> apart(16);
    TensorImpl<double>  other(apart.data(), dims, strides);
    auto const          plan = tp::compile_permute("ji <- ij", 0.0, &other, 1.0, matrix);
    CHECK_THROWS_AS(tp::permute(&matrix, matrix, plan), std::invalid_argument);
    CHECK(buffer == before);

    // No element moves here, whatever the letters say of the second.
    tp::permute("ij <- ij", 1.0, &matrix, 1.0, matrix);
    CHECK(buffer[5] == 10.0);
    std::array<size_t, 2> const column{4, 1}, row{1, 4}, row_strides{4, 1};
    TensorImpl<double>          tall(buffer.data(), column, strides), wide(buffer.data(), row, row_strides);
    tp::permute("ji <- ij", 0.0, &wide, 0.5, tall);
    CHECK(buffer[3] == 3.0);
}
