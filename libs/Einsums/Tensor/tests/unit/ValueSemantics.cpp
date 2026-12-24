//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

// Every way to copy, move, fill and resize a tensor, for each kind of tensor, over the shapes that go wrong:
// default-constructed, empty, one element, and ordinary.

#include <Einsums/Tensor.hpp>

#include <array>
#include <complex>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <Einsums/Testing.hpp>

using namespace einsums;

namespace {

/// A tensor's extents and elements, to compare two of them by.
template <typename T>
struct Contents {
    size_t         rows, cols;
    std::vector<T> elements;

    bool operator==(Contents const &) const = default;
};

template <typename Tensor>
auto contents(Tensor const &a) {
    using T = typename Tensor::ValueType;
    // A default-constructed runtime tensor has rank 0.
    if constexpr (requires { a.rank(); }) {
        if (a.rank() != 2) {
            return Contents<T>{0, 0, {}};
        }
    }
    Contents<T> out{a.dim(0), a.dim(1), {}};
    for (size_t j = 0; j < out.cols; j++) {
        for (size_t i = 0; i < out.rows; i++) {
            out.elements.push_back(a(i, j));
        }
    }
    return out;
}

enum class Shape { Default, Empty, One, Normal };
constexpr std::array<Shape, 4> shapes{Shape::Default, Shape::Empty, Shape::One, Shape::Normal};

/// Distinct nonzero elements, so a transposed or shifted copy shows.
template <typename Tensor>
void number(Tensor &a) {
    using T   = typename Tensor::ValueType;
    auto next = T{1};
    for (size_t j = 0; j < a.dim(1); j++) {
        for (size_t i = 0; i < a.dim(0); i++) {
            a(i, j) = next;
            next += T{1};
        }
    }
}

template <typename Tensor>
struct Make;

template <typename T>
struct Make<Tensor<T, 2>> {
    static Tensor<T, 2> shape(Shape s) {
        if (s == Shape::Default) {
            return {};
        }
        auto a = s == Shape::Empty ? Tensor<T, 2>("a", 0, 3) : s == Shape::One ? Tensor<T, 2>("a", 1, 1) : Tensor<T, 2>("a", 2, 3);
        number(a);
        return a;
    }
};

template <typename T>
struct Make<RuntimeTensor<T>> {
    static RuntimeTensor<T> shape(Shape s) {
        if (s == Shape::Default) {
            return {};
        }
        std::vector<size_t> const dims = s == Shape::Empty ? std::vector<size_t>{0, 3}
                                         : s == Shape::One ? std::vector<size_t>{1, 1}
                                                           : std::vector<size_t>{2, 3};
        RuntimeTensor<T>          a("a", dims);
        number(a);
        return a;
    }
};

template <typename T>
struct Make<BlockTensor<T, 2>> {
    static BlockTensor<T, 2> shape(Shape s) {
        if (s == Shape::Default) {
            return {};
        }
        auto a = s == Shape::Empty ? BlockTensor<T, 2>("a", 0)
                 : s == Shape::One ? BlockTensor<T, 2>("a", 1)
                                   : BlockTensor<T, 2>("a", 1, 0, 2);
        for (size_t b = 0; b < a.num_blocks(); b++) {
            number(a[b]);
        }
        return a;
    }
};

template <typename T>
struct Make<TiledTensor<T, 2>> {
    static TiledTensor<T, 2> shape(Shape s) {
        using Sizes = std::vector<int>;
        if (s == Shape::Default) {
            return {};
        }
        if (s == Shape::Empty) {
            return TiledTensor<T, 2>("a", Sizes{0}, Sizes{3});
        }
        auto a = s == Shape::One ? TiledTensor<T, 2>("a", Sizes{1}, Sizes{1}) : TiledTensor<T, 2>("a", Sizes{1, 2}, Sizes{2, 1});
        number(a.tile(0, 0)); // the other tiles stay absent, and so zero
        return a;
    }
};

} // namespace

#define EVERY_TENSOR                                                                                                                       \
    (Tensor<double, 2>), (Tensor<std::complex<float>, 2>), (RuntimeTensor<double>), (RuntimeTensor<std::complex<float>>),                  \
        (BlockTensor<double, 2>), (TiledTensor<double, 2>)

TEMPLATE_TEST_CASE("a tensor copies to an equal and independent one", "[tensor][value]", EVERY_TENSOR) {
    for (auto const shape : shapes) {
        CAPTURE(static_cast<int>(shape));
        auto const source = Make<TestType>::shape(shape);
        auto const before = contents(source);

        TestType copy(source);
        CHECK(contents(copy) == before);
        CHECK(copy.name() == source.name());

        copy.set_all(typename TestType::ValueType{-1});
        CHECK(contents(source) == before);
    }
}

TEMPLATE_TEST_CASE("a tensor of any shape can be assigned one of any other", "[tensor][value]", EVERY_TENSOR) {
    for (auto const from : shapes) {
        for (auto const to : shapes) {
            CAPTURE(static_cast<int>(from), static_cast<int>(to));
            auto       source = Make<TestType>::shape(from);
            auto const before = contents(source);

            auto target = Make<TestType>::shape(to);
            target      = std::as_const(source);
            CHECK(contents(target) == before);
            target.set_all(typename TestType::ValueType{-1});
            CHECK(contents(source) == before);

            auto moved = Make<TestType>::shape(to);
            moved      = std::move(source);
            CHECK(contents(moved) == before);
        }
    }
}

TEMPLATE_TEST_CASE("a tensor moves with its contents", "[tensor][value]", EVERY_TENSOR) {
    for (auto const shape : shapes) {
        CAPTURE(static_cast<int>(shape));
        auto       source = Make<TestType>::shape(shape);
        auto const before = contents(source);
        auto const name   = source.name();

        TestType moved(std::move(source));
        CHECK(contents(moved) == before);
        CHECK(moved.name() == name);

        // What was moved from can be used again.
        source = moved;
        CHECK(contents(source) == before);
    }
}

// Tensor's move assignment took its own storage away and put an empty one in its place.
TEMPLATE_TEST_CASE("a tensor assigned to itself keeps its contents", "[tensor][value]", EVERY_TENSOR) {
    for (auto const shape : shapes) {
        CAPTURE(static_cast<int>(shape));
        auto       a      = Make<TestType>::shape(shape);
        auto const before = contents(a);
        auto      &same   = a; // through a reference, which the compiler does not warn about

        a = std::as_const(same);
        CHECK(contents(a) == before);
        a = std::move(same);
        CHECK(contents(a) == before);
    }
}

TEMPLATE_TEST_CASE("a tensor fills and zeroes", "[tensor][value]", EVERY_TENSOR) {
    using T = typename TestType::ValueType;
    for (auto const shape : shapes) {
        CAPTURE(static_cast<int>(shape));
        auto a = Make<TestType>::shape(shape);
        a.set_all(T{5});
        if constexpr (!std::is_same_v<TestType, BlockTensor<double, 2>>) { // whose off-diagonal stays zero
            for (auto const &value : contents(a).elements) {
                CHECK(value == T{5});
            }
        }
        a.zero();
        for (auto const &value : contents(a).elements) {
            CHECK(value == T{0});
        }
    }
}

TEMPLATE_TEST_CASE("a dense tensor resizes between shapes", "[tensor][value]", (Tensor<double, 2>), (RuntimeTensor<double>)) {
    auto a = Make<TestType>::shape(Shape::Normal);
    for (auto const &[rows, cols] : {std::pair<size_t, size_t>{0, 3}, {1, 1}, {4, 5}, {0, 0}, {2, 3}}) {
        CAPTURE(rows, cols);
        a.resize(Dim<2>{rows, cols});
        CHECK(a.dim(0) == rows);
        CHECK(a.dim(1) == cols);
        CHECK(a.size() == rows * cols);
        a.set_all(3.0);
        CHECK(contents(a).elements == std::vector<double>(rows * cols, 3.0));
    }
}

// A tensor placed in storage it does not own has an empty buffer of its own, which copying, filling and
// zeroing went to.
TEMPLATE_TEST_CASE("a tensor in external storage copies, fills and converts", "[tensor][value]", (Tensor<double, 2>),
                   (RuntimeTensor<double>)) {
    std::vector<double> buffer{1, 2, 3, 4, 5, 6};
    auto                a = Make<TestType>::shape(Shape::Normal);
    a.release();
    a.materialize_into(buffer.data());
    auto const before = contents(a);
    REQUIRE(before.elements == buffer);

    TestType copy(a);
    CHECK(copy.data() != buffer.data());
    CHECK(contents(copy) == before);

    a.set_all(7.0);
    CHECK(buffer == std::vector<double>(6, 7.0));
    CHECK(contents(copy) == before);
    a.zero();
    CHECK(buffer == std::vector<double>(6, 0.0));

    a = copy;
    CHECK(contents(a) == before);

    // A different shape does not fit there, so the tensor goes back to storage of its own.
    auto const one = Make<TestType>::shape(Shape::One);
    a              = one;
    CHECK(contents(a) == contents(one));
    CHECK(a.data() != buffer.data());
    a.set_all(9.0);
    CHECK(contents(a).elements == std::vector<double>{9.0});
}

TEST_CASE("a tensor in external storage moves into a runtime tensor", "[tensor][value]") {
    std::vector<double> buffer{1, 2, 3, 4, 5, 6};
    auto                a = Make<Tensor<double, 2>>::shape(Shape::Normal);
    a.release();
    a.materialize_into(buffer.data());

    RuntimeTensor<double> const moved(std::move(a));
    CHECK(contents(moved).elements == buffer);
    CHECK(moved.data() != buffer.data());
}

TEST_CASE("a block or tiled tensor assigned to a dense one fills in the zeros", "[tensor][value]") {
    auto const block = Make<BlockTensor<double, 2>>::shape(Shape::Normal);
    auto const tiled = Make<TiledTensor<double, 2>>::shape(Shape::Normal);

    Tensor<double, 2> dense("dense", 3, 3);
    dense.set_all(-1.0);
    dense = block;
    CHECK(contents(dense) == contents(block));
    CHECK(contents(static_cast<Tensor<double, 2>>(block)) == contents(block));

    dense.set_all(-1.0);
    dense = tiled;
    CHECK(contents(dense) == contents(tiled));

    Tensor<double, 2> wrong("wrong", 2, 2);
    CHECK_THROWS_AS(wrong = block, DimensionError);
}
