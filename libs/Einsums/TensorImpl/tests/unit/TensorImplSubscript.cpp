//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#include <Einsums/TensorImpl/TensorImpl.hpp>

#include <array>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <cstddef>
#include <cstdlib>
#include <new>
#include <stdexcept>
#include <utility>
#include <vector>

#include <Einsums/Testing.hpp>

using namespace einsums;

namespace {
// Per thread: the runtime's own threads allocate whenever they like, and one of them doing so during
// a counted stretch is not that stretch allocating.
thread_local constinit std::size_t t_allocations = 0;
} // namespace

// Counts every plain allocation the calling thread makes, so a test can assert that a stretch of code
// makes none. The array and nothrow forms forward here by default.
void *operator new(std::size_t size) {
    ++t_allocations;
    if (void *ptr = std::malloc(size == 0 ? 1 : size)) {
        return ptr;
    }
    throw std::bad_alloc();
}
void operator delete(void *ptr) noexcept {
    std::free(ptr);
}
void operator delete(void *ptr, std::size_t) noexcept {
    std::free(ptr);
}

TEMPLATE_TEST_CASE("Tensor impl subscripting.", "[tensor]", float, double, int) {
    std::vector<TestType> vector_data(27);

    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            for (int k = 0; k < 3; k++) {
                vector_data[i * 9 + j * 3 + k] = i * 9 + j * 3 + k;
            }
        }
    }

    SECTION("Row major") {
        detail::TensorImpl<TestType> impl(vector_data.data(), {3, 3, 3}, true);

        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 3; j++) {
                for (int k = 0; k < 3; k++) {
                    REQUIRE_THAT(impl.subscript(i, j, k), Catch::Matchers::WithinAbs(9 * i + 3 * j + k, 1e-6));
                    REQUIRE_THAT(impl.subscript({i, j, k}), Catch::Matchers::WithinAbs(9 * i + 3 * j + k, 1e-6));
                    REQUIRE_THAT(impl.subscript(BufferVector<int>{i, j, k}), Catch::Matchers::WithinAbs(9 * i + 3 * j + k, 1e-6));
                    REQUIRE_THAT(impl.subscript_no_check(i, j, k), Catch::Matchers::WithinAbs(9 * i + 3 * j + k, 1e-6));
                    REQUIRE_THAT(impl.subscript_no_check({i, j, k}), Catch::Matchers::WithinAbs(9 * i + 3 * j + k, 1e-6));
                    REQUIRE_THAT(impl.subscript_no_check(BufferVector<int>{i, j, k}), Catch::Matchers::WithinAbs(9 * i + 3 * j + k, 1e-6));
                }
            }
        }

        if constexpr (!std::is_const_v<TestType>) {
            impl.subscript_no_check(1, 1, 1) = TestType{10};
            REQUIRE_THAT(impl.subscript_no_check(1, 1, 1), Catch::Matchers::WithinAbsMatcher(10, 1e-6));
            REQUIRE_THAT(impl.subscript_no_check({1, 1, 1}), Catch::Matchers::WithinAbsMatcher(10, 1e-6));
            REQUIRE_THAT(impl.subscript_no_check(BufferVector<int>{1, 1, 1}), Catch::Matchers::WithinAbsMatcher(10, 1e-6));
            impl.subscript_no_check({1, 1, 1}) = TestType{11};
            REQUIRE_THAT(impl.subscript_no_check(1, 1, 1), Catch::Matchers::WithinAbsMatcher(11, 1e-6));
            REQUIRE_THAT(impl.subscript_no_check({1, 1, 1}), Catch::Matchers::WithinAbsMatcher(11, 1e-6));
            REQUIRE_THAT(impl.subscript_no_check(BufferVector<int>{1, 1, 1}), Catch::Matchers::WithinAbsMatcher(11, 1e-6));
            impl.subscript_no_check(BufferVector<int>{1, 1, 1}) = TestType{12};
            REQUIRE_THAT(impl.subscript_no_check(1, 1, 1), Catch::Matchers::WithinAbsMatcher(12, 1e-6));
            REQUIRE_THAT(impl.subscript_no_check({1, 1, 1}), Catch::Matchers::WithinAbsMatcher(12, 1e-6));
            REQUIRE_THAT(impl.subscript_no_check(BufferVector<int>{1, 1, 1}), Catch::Matchers::WithinAbsMatcher(12, 1e-6));
            impl.subscript(1, 1, 1) = TestType{10};
            REQUIRE_THAT(impl.subscript(1, 1, 1), Catch::Matchers::WithinAbsMatcher(10, 1e-6));
            REQUIRE_THAT(impl.subscript({1, 1, 1}), Catch::Matchers::WithinAbsMatcher(10, 1e-6));
            REQUIRE_THAT(impl.subscript(BufferVector<int>{1, 1, 1}), Catch::Matchers::WithinAbsMatcher(10, 1e-6));
            impl.subscript({1, 1, 1}) = TestType{11};
            REQUIRE_THAT(impl.subscript(1, 1, 1), Catch::Matchers::WithinAbsMatcher(11, 1e-6));
            REQUIRE_THAT(impl.subscript({1, 1, 1}), Catch::Matchers::WithinAbsMatcher(11, 1e-6));
            REQUIRE_THAT(impl.subscript(BufferVector<int>{1, 1, 1}), Catch::Matchers::WithinAbsMatcher(11, 1e-6));
            impl.subscript(BufferVector<int>{1, 1, 1}) = TestType{12};
            REQUIRE_THAT(impl.subscript(1, 1, 1), Catch::Matchers::WithinAbsMatcher(12, 1e-6));
            REQUIRE_THAT(impl.subscript({1, 1, 1}), Catch::Matchers::WithinAbsMatcher(12, 1e-6));
            REQUIRE_THAT(impl.subscript(BufferVector<int>{1, 1, 1}), Catch::Matchers::WithinAbsMatcher(12, 1e-6));
        }
    }

    SECTION("Column major") {
        detail::TensorImpl<TestType> impl(vector_data.data(), {3, 3, 3}, false);

        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 3; j++) {
                for (int k = 0; k < 3; k++) {
                    REQUIRE_THAT(impl.subscript(k, j, i), Catch::Matchers::WithinAbs(9 * i + 3 * j + k, 1e-6));
                    REQUIRE_THAT(impl.subscript({k, j, i}), Catch::Matchers::WithinAbs(9 * i + 3 * j + k, 1e-6));
                    REQUIRE_THAT(impl.subscript(BufferVector<int>{k, j, i}), Catch::Matchers::WithinAbs(9 * i + 3 * j + k, 1e-6));
                    REQUIRE_THAT(impl.subscript_no_check(k, j, i), Catch::Matchers::WithinAbs(9 * i + 3 * j + k, 1e-6));
                    REQUIRE_THAT(impl.subscript_no_check({k, j, i}), Catch::Matchers::WithinAbs(9 * i + 3 * j + k, 1e-6));
                    REQUIRE_THAT(impl.subscript_no_check(BufferVector<int>{k, j, i}), Catch::Matchers::WithinAbs(9 * i + 3 * j + k, 1e-6));
                }
            }
        }

        if constexpr (!std::is_const_v<TestType>) {
            impl.subscript_no_check(1, 1, 1) = TestType{10};
            REQUIRE_THAT(impl.subscript_no_check(1, 1, 1), Catch::Matchers::WithinAbsMatcher(10, 1e-6));
            REQUIRE_THAT(impl.subscript_no_check({1, 1, 1}), Catch::Matchers::WithinAbsMatcher(10, 1e-6));
            REQUIRE_THAT(impl.subscript_no_check(BufferVector<int>{1, 1, 1}), Catch::Matchers::WithinAbsMatcher(10, 1e-6));
            impl.subscript_no_check({1, 1, 1}) = TestType{11};
            REQUIRE_THAT(impl.subscript_no_check(1, 1, 1), Catch::Matchers::WithinAbsMatcher(11, 1e-6));
            REQUIRE_THAT(impl.subscript_no_check({1, 1, 1}), Catch::Matchers::WithinAbsMatcher(11, 1e-6));
            REQUIRE_THAT(impl.subscript_no_check(BufferVector<int>{1, 1, 1}), Catch::Matchers::WithinAbsMatcher(11, 1e-6));
            impl.subscript_no_check(BufferVector<int>{1, 1, 1}) = TestType{12};
            REQUIRE_THAT(impl.subscript_no_check(1, 1, 1), Catch::Matchers::WithinAbsMatcher(12, 1e-6));
            REQUIRE_THAT(impl.subscript_no_check({1, 1, 1}), Catch::Matchers::WithinAbsMatcher(12, 1e-6));
            REQUIRE_THAT(impl.subscript_no_check(BufferVector<int>{1, 1, 1}), Catch::Matchers::WithinAbsMatcher(12, 1e-6));
            impl.subscript(1, 1, 1) = TestType{10};
            REQUIRE_THAT(impl.subscript(1, 1, 1), Catch::Matchers::WithinAbsMatcher(10, 1e-6));
            REQUIRE_THAT(impl.subscript({1, 1, 1}), Catch::Matchers::WithinAbsMatcher(10, 1e-6));
            REQUIRE_THAT(impl.subscript(BufferVector<int>{1, 1, 1}), Catch::Matchers::WithinAbsMatcher(10, 1e-6));
            impl.subscript({1, 1, 1}) = TestType{11};
            REQUIRE_THAT(impl.subscript(1, 1, 1), Catch::Matchers::WithinAbsMatcher(11, 1e-6));
            REQUIRE_THAT(impl.subscript({1, 1, 1}), Catch::Matchers::WithinAbsMatcher(11, 1e-6));
            REQUIRE_THAT(impl.subscript(BufferVector<int>{1, 1, 1}), Catch::Matchers::WithinAbsMatcher(11, 1e-6));
            impl.subscript(BufferVector<int>{1, 1, 1}) = TestType{12};
            REQUIRE_THAT(impl.subscript(1, 1, 1), Catch::Matchers::WithinAbsMatcher(12, 1e-6));
            REQUIRE_THAT(impl.subscript({1, 1, 1}), Catch::Matchers::WithinAbsMatcher(12, 1e-6));
            REQUIRE_THAT(impl.subscript(BufferVector<int>{1, 1, 1}), Catch::Matchers::WithinAbsMatcher(12, 1e-6));
        }
    }
}

TEMPLATE_TEST_CASE("Tensor impl const subscripting.", "[tensor]", float, double, int) {
    std::vector<TestType> vector_data(27);

    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            for (int k = 0; k < 3; k++) {
                vector_data[i * 9 + j * 3 + k] = i * 9 + j * 3 + k;
            }
        }
    }

    SECTION("Row major") {
        detail::TensorImpl<TestType> const impl(vector_data.data(), {3, 3, 3}, true);

        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 3; j++) {
                for (int k = 0; k < 3; k++) {
                    REQUIRE_THAT(impl.subscript(i, j, k), Catch::Matchers::WithinAbs(9 * i + 3 * j + k, 1e-6));
                    REQUIRE_THAT(impl.subscript({i, j, k}), Catch::Matchers::WithinAbs(9 * i + 3 * j + k, 1e-6));
                    REQUIRE_THAT(impl.subscript(BufferVector<int>{i, j, k}), Catch::Matchers::WithinAbs(9 * i + 3 * j + k, 1e-6));
                    REQUIRE_THAT(impl.subscript_no_check(i, j, k), Catch::Matchers::WithinAbs(9 * i + 3 * j + k, 1e-6));
                    REQUIRE_THAT(impl.subscript_no_check({i, j, k}), Catch::Matchers::WithinAbs(9 * i + 3 * j + k, 1e-6));
                    REQUIRE_THAT(impl.subscript_no_check(BufferVector<int>{i, j, k}), Catch::Matchers::WithinAbs(9 * i + 3 * j + k, 1e-6));
                }
            }
        }
    }

    SECTION("Column major") {
        detail::TensorImpl<TestType> const impl(vector_data.data(), {3, 3, 3}, false);

        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 3; j++) {
                for (int k = 0; k < 3; k++) {
                    REQUIRE_THAT(impl.subscript(k, j, i), Catch::Matchers::WithinAbs(9 * i + 3 * j + k, 1e-6));
                    REQUIRE_THAT(impl.subscript({k, j, i}), Catch::Matchers::WithinAbs(9 * i + 3 * j + k, 1e-6));
                    REQUIRE_THAT(impl.subscript(BufferVector<int>{k, j, i}), Catch::Matchers::WithinAbs(9 * i + 3 * j + k, 1e-6));
                    REQUIRE_THAT(impl.subscript_no_check(k, j, i), Catch::Matchers::WithinAbs(9 * i + 3 * j + k, 1e-6));
                    REQUIRE_THAT(impl.subscript_no_check({k, j, i}), Catch::Matchers::WithinAbs(9 * i + 3 * j + k, 1e-6));
                    REQUIRE_THAT(impl.subscript_no_check(BufferVector<int>{k, j, i}), Catch::Matchers::WithinAbs(9 * i + 3 * j + k, 1e-6));
                }
            }
        }
    }
}

TEMPLATE_TEST_CASE("TensorImpl view subscript", "[tensor]", float, double, int) {
    std::vector<TestType> test_data(27);

    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            for (int k = 0; k < 3; k++) {
                test_data[i * 9 + j * 3 + k] = i * 9 + j * 3 + k;
            }
        }
    }

    SECTION("Row major") {
        detail::TensorImpl<TestType> base(test_data.data(), {3, 3, 3}, true);

        auto view = base.subscript(Range{0, 2}, 1, All);

        for (int i = 0; i < 2; i++) {
            for (int k = 0; k < 3; k++) {
                REQUIRE_THAT(view.subscript(i, k), Catch::Matchers::WithinAbsMatcher(9 * i + 3 + k, 1e-6));
            }
        }

        if constexpr (!std::is_const_v<TestType>) {
            view.subscript(1, 1) = TestType{10};

            REQUIRE_THAT(base.subscript(1, 1, 1), Catch::Matchers::WithinAbsMatcher(10, 1e-6));
        }
    }

    SECTION("Column major") {
        detail::TensorImpl<TestType> base(test_data.data(), {3, 3, 3}, false);

        auto view = base.subscript(Range{0, 2}, 1, All);

        for (int i = 0; i < 3; i++) {
            for (int k = 0; k < 2; k++) {
                REQUIRE_THAT(view.subscript(k, i), Catch::Matchers::WithinAbsMatcher(9 * i + 3 + k, 1e-6));
            }
        }

        if constexpr (!std::is_const_v<TestType>) {
            view.subscript(1, 1) = TestType{10};

            REQUIRE_THAT(base.subscript(1, 1, 1), Catch::Matchers::WithinAbsMatcher(10, 1e-6));
        }
    }
}

TEMPLATE_TEST_CASE("TensorImpl tied view subscript", "[tensor]", float, double, int) {
    std::vector<TestType> test_data(27);

    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            for (int k = 0; k < 3; k++) {
                test_data[i * 9 + j * 3 + k] = i * 9 + j * 3 + k;
            }
        }
    }

    SECTION("Row major") {
        detail::TensorImpl<TestType> base(test_data.data(), {3, 3, 3}, true);

        auto view = base.tie_indices(0, 2);

        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 3; j++) {
                REQUIRE_THAT(view.subscript(i, j), Catch::Matchers::WithinAbsMatcher(9 * i + 3 * j + i, 1e-6));
            }
        }

        if constexpr (!std::is_const_v<TestType>) {
            view.subscript(1, 1) = TestType{10};

            REQUIRE_THAT(base.subscript(1, 1, 1), Catch::Matchers::WithinAbsMatcher(10, 1e-6));
        }
    }

    SECTION("Column major") {
        detail::TensorImpl<TestType> base(test_data.data(), {3, 3, 3}, false);

        auto view = base.tie_indices(0, 2);

        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 3; j++) {
                REQUIRE_THAT(view.subscript(j, i), Catch::Matchers::WithinAbsMatcher(9 * i + 3 * j + i, 1e-6));
            }
        }

        if constexpr (!std::is_const_v<TestType>) {
            view.subscript(1, 1) = TestType{10};

            REQUIRE_THAT(base.subscript(1, 1, 1), Catch::Matchers::WithinAbsMatcher(10, 1e-6));
        }
    }
}

TEMPLATE_TEST_CASE("TensorImpl const tied view subscript", "[tensor]", float, double, int) {
    std::vector<TestType> test_data(27);

    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            for (int k = 0; k < 3; k++) {
                test_data[i * 9 + j * 3 + k] = i * 9 + j * 3 + k;
            }
        }
    }

    SECTION("Row major") {
        detail::TensorImpl<TestType> const base(test_data.data(), {3, 3, 3}, true);

        auto view = base.tie_indices(0, 2);

        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 3; j++) {
                REQUIRE_THAT(view.subscript(i, j), Catch::Matchers::WithinAbsMatcher(9 * i + 3 * j + i, 1e-6));
            }
        }
    }

    SECTION("Column major") {
        detail::TensorImpl<TestType> const base(test_data.data(), {3, 3, 3}, false);

        auto view = base.tie_indices(0, 2);

        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 3; j++) {
                REQUIRE_THAT(view.subscript(j, i), Catch::Matchers::WithinAbsMatcher(9 * i + 3 * j + i, 1e-6));
            }
        }
    }
}

// The tied axis against the definition: element (.., i, ..) of the view is element (i, .., i) of the tensor. The
// shapes hold an extent of one, where every stride ties with its neighbour's and a search by stride finds no place
// for the new axis: it then overwrote the last axis, tied or not.
TEST_CASE("TensorImpl ties any two axes of any shape", "[tensor]") {
    for (auto const &dims : std::vector<std::vector<size_t>>{{3, 3, 3}, {2, 3, 4}, {1, 1, 3}, {1, 3, 4}, {3, 1, 4}, {2, 2, 1}}) {
        for (bool const row_major : {false, true}) {
            std::vector<double> data(64);
            for (size_t n = 0; n < data.size(); n++) {
                data[n] = static_cast<double>(n);
            }
            detail::TensorImpl<double> base(data.data(), dims, row_major);
            for (int first = 0; first < 3; first++) {
                for (int second = first + 1; second < 3; second++) {
                    int const other = 3 - first - second;
                    CAPTURE(dims, row_major, first, second);
                    auto const view = base.tie_indices(first, second);
                    // Negative positions count from the end, and naming an axis twice ties it once.
                    auto const from_end = std::as_const(base).tie_indices(first - 3, second - 3);
                    auto const repeated = base.tie_indices(first, second, first);
                    REQUIRE(view.rank() == 2);
                    CHECK(from_end.dims() == view.dims());
                    CHECK(from_end.strides() == view.strides());
                    CHECK(repeated.dims() == view.dims());
                    CHECK(repeated.strides() == view.strides());

                    // The axis left alone keeps its place among the axes; find it from the side it stayed on.
                    size_t const tied       = std::min(dims[first], dims[second]);
                    size_t const kept       = dims[other];
                    bool const   tied_first = other > first && (other > second || row_major);
                    REQUIRE(view.dim(tied_first ? 0 : 1) == tied);
                    REQUIRE(view.dim(tied_first ? 1 : 0) == kept);
                    for (size_t t = 0; t < tied; t++) {
                        for (size_t o = 0; o < kept; o++) {
                            std::array<size_t, 3> at{};
                            at[first] = at[second] = t;
                            at[other]              = o;
                            CHECK((tied_first ? view.subscript(t, o) : view.subscript(o, t)) == base.subscript(at[0], at[1], at[2]));
                        }
                    }
                }
            }
            CHECK_THROWS_AS(base.tie_indices(0, 3), std::out_of_range);
            CHECK_THROWS_AS(base.tie_indices(-4, 0), std::out_of_range);
        }
    }
}

TEST_CASE("TensorImpl ties axes of an empty tensor", "[tensor]") {
    // Every stride past an extent of zero is zero, which must not read as an axis already tied.
    std::vector<double>        data(1);
    detail::TensorImpl<double> base(data.data(), {2, 0, 3}, false);
    for (int first = 0; first < 3; first++) {
        for (int second = first + 1; second < 3; second++) {
            CAPTURE(first, second);
            auto const view = base.tie_indices(first, second);
            CHECK(view.rank() == 2);
            CHECK(view.size() == 0);
        }
    }
}

TEST_CASE("TensorImpl refuses the wrong number of indices", "[tensor]") {
    std::vector<double>              data(6);
    detail::TensorImpl<double>       matrix(data.data(), {2, 3});
    detail::TensorImpl<double> const fixed(data.data(), {2, 3});
    std::vector<size_t> const        few{1}, many{1, 1, 1};

    auto check = [&](auto &impl) {
        CHECK_THROWS_AS(impl.data(1), NotEnoughArgs);
        CHECK_THROWS_AS(impl.data(1, 1, 1), TooManyArgs);
        CHECK_THROWS_AS(impl.data_no_check(1), NotEnoughArgs);
        CHECK_THROWS_AS(impl.data_no_check(1, 1, 1), TooManyArgs);
        CHECK_THROWS_AS(impl.data(few), NotEnoughArgs);
        CHECK_THROWS_AS(impl.data(many), TooManyArgs);
        CHECK_THROWS_AS(impl.data_no_check(few), NotEnoughArgs);
        CHECK_THROWS_AS(impl.data_no_check(many), TooManyArgs);
        CHECK_THROWS_AS(impl.data({1}), NotEnoughArgs);
        CHECK_THROWS_AS(impl.data({1, 1, 1}), TooManyArgs);
        CHECK_THROWS_AS(impl.stride(2), std::out_of_range);
        CHECK_THROWS_AS(impl.stride(-3), std::out_of_range);
        CHECK(impl.stride(-1) == impl.stride(1));
    };
    check(matrix);
    check(fixed);
}

TEST_CASE("TensorImpl ranges wrap and are bounded", "[tensor]") {
    std::vector<double>        data(12);
    detail::TensorImpl<double> matrix(data.data(), {3, 4});

    auto const block = matrix.subscript(Range{-2, -1}, Range{1, 4});
    CHECK(block.data() == matrix.data(1, 1));
    CHECK(block.dim(0) == 1);
    CHECK(block.dim(1) == 3);

    CHECK_THROWS_AS(matrix.subscript(Range{-4, 2}, All), std::out_of_range);
    CHECK_THROWS_AS(matrix.subscript(Range{4, 4}, All), std::out_of_range);
    CHECK_THROWS_AS(matrix.subscript(Range{0, 4}, All), std::out_of_range);
    CHECK_THROWS_AS(matrix.subscript(Range{2, 1}, All), std::out_of_range);
    CHECK_THROWS_AS(matrix.subscript(3, All), std::out_of_range);

    // A tensor with no storage yet slices to shapes with none either.
    detail::TensorImpl<double> const shape(nullptr, {3, 4});
    auto const                       part = shape.subscript(Range{1, 3}, All);
    CHECK(part.data() == nullptr);
    CHECK(part.dims()[0] == 2); // dim() reports 0 until there is storage
    CHECK(part.dims()[1] == 4);
}

TEST_CASE("Reading one element allocates nothing", "[tensor]") {
    // The indices used to be packed into a std::vector, which put a heap allocation behind every
    // A(i, j) and made an element loop more than ten times slower than one over data().
    std::vector<double> data(24);
    for (size_t n = 0; n < data.size(); ++n) {
        data[n] = static_cast<double>(n);
    }
    bool const                        row_major = GENERATE(false, true);
    detail::TensorImpl<double>        impl(data.data(), {2, 3, 4}, row_major);
    detail::TensorImpl<double> const &view = impl;

    double            checked = 0.0, unchecked = 0.0, negative = 0.0;
    std::size_t const before = t_allocations;
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 3; ++j) {
            for (int k = 0; k < 4; ++k) {
                impl.subscript(i, j, k) += 1.0;
                impl.subscript_no_check(i, j, k) += 1.0;
                checked += view.subscript(i, j, k);
                unchecked += view.subscript_no_check(i, j, k);
                negative += view.subscript(i - 2, j - 3, k - 4);
            }
        }
    }
    std::size_t const after = t_allocations;

    CHECK(after == before);
    CHECK(checked == 324.0); // 0 + ... + 23, and 2 added to each of 24
    CHECK(unchecked == 324.0);
    CHECK(negative == 324.0);

    CHECK(impl.data(1, 2, 3) == impl.data(-1, -1, -1));
    CHECK_THROWS_AS(view.subscript(2, 0, 0), std::out_of_range);
    CHECK_THROWS_AS(view.subscript(0, -4, 0), std::out_of_range);
    CHECK_THROWS_AS(view.subscript(0, 0), NotEnoughArgs);
    CHECK_THROWS_AS(view.subscript(0, 0, 0, 0), TooManyArgs);
}
