//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#include <Einsums/Tensor/BlockTensor.hpp>
#include <Einsums/Tensor/Tensor.hpp>
#include <Einsums/TensorUtilities/CreateRandomTensor.hpp>

#include <array>
#include <complex>
#include <cstdint>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include <Einsums/Testing.hpp>

TEMPLATE_TEST_CASE("Subset TensorView", "[tensor]", float, double, std::complex<float>, std::complex<double>) {
    using namespace einsums;

    SECTION("Subset View 7x7[1,:] -> 1x7") {
        size_t const size = 7;
        size_t const row  = 1;

        auto I_original = create_random_tensor<TestType>("Original", size, size);
        auto I_view     = I_original(row, All);

        for (size_t i = 0; i < size; i++) {
            REQUIRE(I_original(row, i) == I_view(i));
        }
    }

    SECTION("Subset View 7x7x7[4,:,:] -> 7x7") {
        size_t const size = 7;
        size_t const d1   = 4;

        auto I_original = create_random_tensor<TestType>("Original", size, size, size);
        auto I_view     = I_original(d1, All, All);

        for (size_t i = 0; i < size; i++) {
            for (size_t j = 0; j < size; j++) {
                REQUIRE(I_original.subscript(d1, i, j) == I_view.subscript(i, j));
            }
        }
    }

    SECTION("Subset View 7x7x7[4,3,:] -> 7") {
        size_t const size = 7;
        size_t const d1   = 4;
        size_t const d2   = 3;

        auto I_original = create_random_tensor<TestType>("Original", size, size, size);
        auto I_view     = I_original(d1, d2, All);

        for (size_t i = 0; i < size; i++) {
            REQUIRE(I_original(d1, d2, i) == I_view(i));
        }
    }
}

TEMPLATE_TEST_CASE("Block tensor views", "[tensor]", float, double, std::complex<float>, std::complex<double>) {
    using namespace einsums;

    BlockTensor<TestType, 2> test("Test", 3, 4, 5);

    test[0] = create_random_tensor<TestType>("1", 3, 3);
    test[1] = create_random_tensor<TestType>("2", 4, 4);
    test[2] = create_random_tensor<TestType>("3", 5, 5);

    SECTION("non-const") {
        auto test_view = (TiledTensorView<TestType, 2>)test;

        for (int i = 0; i < 12; i++) {
            for (int j = 0; j < 12; j++) {
                REQUIRE(test(i, j) == test_view.at(i, j));
            }
        }
    }

    SECTION("const") {
        auto const test_view = (TiledTensorView<TestType, 2> const)test;

        for (int i = 0; i < 12; i++) {
            for (int j = 0; j < 12; j++) {
                REQUIRE(test(i, j) == test_view(i, j));
            }
        }
    }
}

// Views had no move constructor, so std::vector copied them on growth because the move was not noexcept.
TEST_CASE("TensorView move", "[tensor]") {
    using namespace einsums;

    static_assert(std::is_nothrow_move_constructible_v<TensorView<double, 2>>);
    static_assert(std::is_copy_assignable_v<TensorView<double, 2>>);

    auto A = create_random_tensor<double>("A", 4, 3);
    auto B = create_random_tensor<double>("B", 4, 3);

    SECTION("construction keeps viewing the same data") {
        TensorView<double, 2> view = A(All, Range{1, 3});
        double const         *data = view.data();
        TensorView<double, 2> moved(std::move(view));

        CHECK(moved.data() == data);
        CHECK(moved.dim(1) == 2);
        CHECK(moved(3, 1) == A(3, 2));
    }

    SECTION("assigning a temporary view writes into the viewed data") {
        TensorView<double, 2> view = B(All, All);
        view                       = A(All, All);

        CHECK(view.data() == B.data());
        CHECK(B(3, 2) == A(3, 2));
        CHECK(B.data() != A.data());
    }
}

namespace {

/// A tensor whose element (i, j, ...) spells its own indices: 100 i + 10 j + k.
template <typename T, size_t Rank>
einsums::Tensor<T, Rank> spelled(einsums::Dim<Rank> dims, bool row_major = false) {
    auto out = std::apply([&](auto... d) { return einsums::Tensor<T, Rank>(row_major, "spelled", d...); },
                          static_cast<std::array<std::int64_t, Rank>>(dims));
    if constexpr (Rank == 2) {
        for (int i = 0; i < dims[0]; i++) {
            for (int j = 0; j < dims[1]; j++) {
                out(i, j) = static_cast<T>(10 * i + j);
            }
        }
    } else {
        for (int i = 0; i < dims[0]; i++) {
            for (int j = 0; j < dims[1]; j++) {
                for (int k = 0; k < dims[2]; k++) {
                    out(i, j, k) = static_cast<T>(100 * i + 10 * j + k);
                }
            }
        }
    }
    return out;
}

} // namespace

TEMPLATE_TEST_CASE("a view wraps memory the caller owns", "[tensor][view]", float, std::complex<double>) {
    using namespace einsums;
    std::vector<TestType> data(6);
    for (size_t i = 0; i < data.size(); i++) {
        data[i] = static_cast<TestType>(i);
    }
    TestType const *read_only = data.data();

    auto check = [&](TensorView<TestType, 2> const &view, size_t row_step, size_t column_step) {
        REQUIRE(view.dims() == Dim{2, 3});
        CHECK(view.data() == data.data());
        CHECK(view.full_data() == data.data());
        CHECK(view.source_dims() == Dim{2, 3});
        CHECK(view.offsets() == Offset{0, 0});
        CHECK(view.storage() == nullptr);
        for (size_t i = 0; i < 2; i++) {
            for (size_t j = 0; j < 3; j++) {
                CHECK(view(i, j) == data[i * row_step + j * column_step]);
            }
        }
    };
    check(TensorView<TestType, 2>(data.data(), Dim{2, 3}, true), 3, 1);
    check(TensorView<TestType, 2>(read_only, Dim{2, 3}, true), 3, 1);
    check(TensorView<TestType, 2>(data.data(), Dim{2, 3}, false), 1, 2);
    check(TensorView<TestType, 2>(read_only, Dim{2, 3}, false), 1, 2);
    check(TensorView<TestType, 2>(data.data(), Dim{2, 3}), 1, 2);
    check(TensorView<TestType, 2>(read_only, Dim{2, 3}), 1, 2);
    check(TensorView<TestType, 2>(data.data(), Dim{2, 3}, Stride{3, 1}), 3, 1);
    check(TensorView<TestType, 2>(read_only, Dim{2, 3}, Stride{3, 1}), 3, 1);
    check(TensorView<TestType, 2>(TensorView<TestType, 2>(data.data(), Dim{2, 3}).impl(), read_only), 1, 2);
}

// A slice left these unset, so asking one where it came from read whatever was in memory.
TEST_CASE("a slice knows its source dimensions and offsets", "[tensor][view]") {
    using namespace einsums;
    auto A = spelled<double>(Dim{4, 5});
    // Fill the stack that the views below are built on, so an unset member cannot be zero by luck.
    [[maybe_unused]] std::array<std::int64_t volatile, 256> noise;
    for (auto &value : noise) {
        value = 77;
    }

    auto check = [](auto const &view) {
        CHECK(view.source_dims() == view.dims());
        CHECK(view.offsets() == Offset{0, 0});
        CHECK(view.source_dim(-1) == view.dim(-1));
        CHECK(view.offset(-1) == 0);
        CHECK_THROWS_AS(view.source_dim(2), std::out_of_range);
        CHECK_THROWS_AS(view.source_dim(-3), std::out_of_range);
        CHECK_THROWS_AS(view.offset(2), std::out_of_range);
        CHECK_THROWS_AS(view.offset(-3), std::out_of_range);
        CHECK_FALSE(view.has_symmetry());
        CHECK(view.symmetry() == nullptr);
    };
    check(A(Range{1, 3}, All));
    check(std::as_const(A)(Range{1, 3}, All));
    check(A.transpose_view());

    // One made with an offset reports it.
    TensorView<double, 2> const inner(A, Dim{2, 2}, Offset{1, 3});
    CHECK(inner.offsets() == Offset{1, 3});
    CHECK(inner.offset(0) == 1);
    CHECK(inner.offset(-1) == 3);
}

TEST_CASE("a transposed view shares the elements", "[tensor][view]") {
    using namespace einsums;
    auto A     = spelled<double>(Dim{2, 3});
    auto check = [](auto const &turned) {
        REQUIRE(turned.dims() == Dim{3, 2});
        for (int i = 0; i < 2; i++) {
            for (int j = 0; j < 3; j++) {
                CHECK(turned(j, i) == 10 * i + j);
            }
        }
    };
    check(A.transpose_view());
    check(std::as_const(A).transpose_view());
    auto view = A(All, All);
    check(view.transpose_view());
    check(std::as_const(view).transpose_view());
    view.transpose_view()(2, 1) = 50.0;
    CHECK(A(1, 2) == 50.0);

    // Asking for the order it does not have turns it round, and for the one it has does not.
    CHECK(A.to_row_major().dims() == Dim{3, 2});
    CHECK(std::as_const(A).to_row_major().dims() == Dim{3, 2});
    CHECK(view.to_row_major().dims() == Dim{3, 2});
    CHECK(std::as_const(view).to_row_major().dims() == Dim{3, 2});
    CHECK(A.to_column_major().dims() == Dim{2, 3});
    CHECK(std::as_const(A).to_column_major().dims() == Dim{2, 3});
    CHECK(view.to_column_major().dims() == Dim{2, 3});
    CHECK(std::as_const(view).to_column_major().dims() == Dim{2, 3});
}

// The part of an offset along a dimension the view leaves out was dropped, so every such view began at index 0 there.
TEMPLATE_TEST_CASE_SIG("a view of lower rank starts at its offset", "[tensor][view]", ((bool RowMajor), RowMajor), false, true) {
    using namespace einsums;
    auto A = spelled<double>(Dim{4, 5}, RowMajor);

    TensorView<double, 1> const column(A, Dim{4}, Offset{0, 3}, Stride{A.stride(0)});
    TensorView<double, 1> const row(A, Dim{5}, Offset{2, 0}, Stride{A.stride(1)});
    TensorView<double, 1> const both(A, Dim{2}, Offset{2, 3}, Stride{A.stride(0)});
    CHECK(both(0) == 23);
    CHECK(both(1) == 33);
    for (int i = 0; i < 4; i++) {
        CHECK(column(i) == 10 * i + 3);
    }
    for (int j = 0; j < 5; j++) {
        CHECK(row(j) == 20 + j);
    }

    auto                        B = spelled<double>(Dim{3, 4, 5}, RowMajor);
    TensorView<double, 2> const slab(B, Dim{2, 3}, Offset{1, 2, 1}, Stride{B.stride(0), B.stride(2)});
    for (int i = 0; i < 2; i++) {
        for (int k = 0; k < 3; k++) {
            CHECK(slab(i, k) == 100 * (i + 1) + 20 + k + 1);
        }
    }
    CHECK_THROWS(TensorView<double, 1>(A, Dim{2}, Offset{0, 0})); // the strides cannot be guessed
}

// A slice held only a pointer, so it dangled once the tensor was gone.
TEST_CASE("a slice keeps the storage of its tensor", "[tensor][view]") {
    using namespace einsums;
    auto make = [] {
        auto A     = spelled<double>(Dim{4, 5});
        auto outer = A(Range{1, 4}, All);
        CHECK(outer.full_data() == A.data());
        CHECK(outer(1, All).full_data() == A.data());
        return std::make_tuple(outer, std::as_const(A)(All, 1), outer(All, Range{2, 4}), std::as_const(outer)(1, All),
                               outer.subscript(All, 2), A.storage());
    };
    auto const [rows, first, block, row, column, storage] = make();
    CHECK(rows.storage() == storage);
    CHECK(first.storage() == storage);
    CHECK(rows(2, 4) == 34);
    CHECK(first(3) == 31);
    CHECK(block.storage() == storage);
    CHECK(row.storage() == storage);
    CHECK(column.storage() == storage);
    CHECK(block(2, 1) == 33);
    CHECK(row(4) == 24);
    CHECK(column(0) == 12);
}

TEST_CASE("a rank-1 view of a tensor works out its own length", "[tensor][view]") {
    using namespace einsums;
    Tensor<double, 1> a("a", 7);
    for (int i = 0; i < 7; i++) {
        a(i) = i;
    }
    TensorView<double, 1> const rest(a, Dim<1>{-1}, Offset<1>{2});
    REQUIRE(rest.dim(0) == 5);
    CHECK(rest(4) == 6);
    TensorView<double, 1> const odd(a, Dim<1>{-1}, Offset<1>{1}, Stride<1>{2});
    REQUIRE(odd.dim(0) == 3);
    CHECK(odd(2) == 5);
    TensorView<double, 1> const even(a, Dim<1>{-1}, Offset<1>{0}, Stride<1>{2});
    REQUIRE(even.dim(0) == 4);
    CHECK(even(3) == 6);

    auto A = spelled<double>(Dim{4, 4});
    CHECK_THROWS_AS((TensorView<double, 2>(A, Dim{-1, -1})), std::invalid_argument);
    CHECK_THROWS_AS((TensorView<double, 2>(A, Dim{-1, 2})), TodoError);
}

TEST_CASE("a tensor is narrowed to a part and put back", "[tensor][local-view]") {
    using namespace einsums;
    auto        A       = spelled<double>(Dim{4, 5});
    auto const *data    = A.data();
    auto const  strides = A.strides();

    auto const rows = A.begin_local_view(0, 1, 2);
    CHECK(A.dims() == Dim{2, 5});
    CHECK(A.strides() == strides);
    CHECK(A(1, 4) == 24);

    // A second one inside the first has to give back the first, whose strides are not those of its dimensions.
    auto const columns = A.begin_local_view(1, 3, 2);
    CHECK(A.dims() == Dim{2, 2});
    CHECK(A(0, 1) == 14);
    A.end_local_view(columns);
    CHECK(A.dims() == Dim{2, 5});
    CHECK(A.strides() == strides);
    CHECK(A(1, 4) == 24);

    A.end_local_view(rows);
    CHECK(A.dims() == Dim{4, 5});
    CHECK(A.strides() == strides);
    CHECK(A.data() == data);
    CHECK(A(3, 4) == 34);
    A.end_local_view({}); // never begun, so there is nothing to restore
    CHECK(A.dims() == Dim{4, 5});
}

TEST_CASE("a tensor that is part of a larger one", "[tensor][local-view]") {
    using namespace einsums;
    auto A = spelled<double>(Dim{2, 5});
    CHECK_FALSE(A.is_distributed_tensor());
    CHECK(A.range(0) == std::pair<size_t, size_t>{0, 2});
    CHECK(A.global_dim(0) == 2);
    CHECK(A.global(1, 4) == 14);
    CHECK(std::as_const(A).global(1, 4) == 14);

    A.set_distribution({8, 5}, {6, 0});
    auto check = [](auto &part) {
        CHECK(part.is_distributed_tensor());
        CHECK(part.range(0) == std::pair<size_t, size_t>{6, 8});
        CHECK(part.range(1) == std::pair<size_t, size_t>{0, 5});
        CHECK(part.global_dim(0) == 8);
        CHECK(part.global(7, 4) == 14);
        CHECK(std::as_const(part).global(6, 3) == 3);
    };
    check(A);
    auto copy = A;
    check(copy);
    auto moved = std::move(A);
    check(moved);
    Tensor<double, 2> taken("taken", 1, 1);
    taken = std::move(copy);
    check(taken);
    auto alias = taken.shallow_alias();
    check(alias);
}

TEST_CASE("tied and flattened views keep the storage of their tensor", "[tensor][view]") {
    using namespace einsums;
    Tensor<double, 2> tensor("a", 3, 3);
    for (size_t n = 0; n < tensor.size(); n++) {
        tensor.data()[n] = static_cast<double>(n);
    }
    TensorView<double, 2> whole = tensor(All, All);

    int const first = 0, second = 1; // positions held in variables, not only literals
    for (auto const &diagonal : {tensor.tie_indices(first, second), std::as_const(tensor).tie_indices(0, 1), whole.tie_indices(0, 1),
                                 std::as_const(whole).tie_indices(0, 1)}) {
        CHECK(diagonal.storage() == tensor.storage());
        CHECK(diagonal(0) == 0.0);
        CHECK(diagonal(1) == 4.0);
        CHECK(diagonal(2) == 8.0);
    }

    auto const flat = whole.to_rank_1_view();
    CHECK(flat.storage() == tensor.storage());
    REQUIRE(flat.dim(0) == 9);
    CHECK(flat(5) == 5.0);
}

TEST_CASE("a view flattens only what one increment reaches", "[tensor][view]") {
    using namespace einsums;
    Tensor<double, 2> tensor("a", 4, 3);
    for (size_t n = 0; n < tensor.size(); n++) {
        tensor.data()[n] = static_cast<double>(n);
    }

    auto const row = tensor(Range{1, 2}, All).to_rank_1_view();
    REQUIRE(row.dim(0) == 3);
    CHECK(row(0) == 1.0);
    CHECK(row(1) == 5.0);
    CHECK(row(2) == 9.0);

    // A block has gaps. Its smallest stride is one, which used to be the only thing checked, and the view then ran
    // over the elements between its columns.
    CHECK_THROWS_AS(tensor(Range{0, 2}, Range{0, 2}).to_rank_1_view(), TensorCompatError);
}
