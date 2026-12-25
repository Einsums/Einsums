//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

// Membership in, and conversion between, arrays, tuples and containers. Several of these had no caller, and did not
// compile once given one.

#include <Einsums/Utilities/InCollection.hpp>
#include <Einsums/Utilities/Tuple.hpp>

#include <array>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include <Einsums/Testing.hpp>

using namespace einsums;

TEST_CASE("is_in and not_in agree on every kind of collection", "[Utilities]") {
    std::array<int, 3> const    array{1, 2, 3};
    std::vector<int> const      vector{1, 2, 3};
    std::tuple<int, long> const tuple{1, 3L};

    for (int const needle : {1, 3, 4}) {
        CAPTURE(needle);
        bool const present = needle != 4;
        CHECK(is_in(needle, array) == present);
        CHECK(not_in(needle, array) != present);
        CHECK(is_in(needle, vector) == present);
        CHECK(not_in(needle, vector) != present);
        CHECK(is_in(needle, tuple) == present);
        CHECK(not_in(needle, tuple) != present);
        CHECK(is_in(needle, {1, 2, 3}) == present);
        CHECK(not_in(needle, {1, 2, 3}) != present);
    }
    CHECK_FALSE(is_in(1, std::array<int, 0>{}));
    CHECK(not_in(1, std::array<int, 0>{}));
    CHECK(not_in(1, std::vector<int>{}));
}

TEST_CASE("slice_array keeps the first elements", "[Utilities]") {
    std::array<std::string, 3> words{"one", "two", "three"};
    CHECK(slice_array<2>(words) == std::array<std::string, 2>{"one", "two"});
    CHECK(slice_array<2>(std::move(words)) == std::array<std::string, 2>{"one", "two"});
}

TEST_CASE("Arrays are made from tuples and from arrays of another type", "[Utilities]") {
    std::tuple<int, float> const numbers{1, 2.5F};
    CHECK(create_array_from_tuple<double>(numbers) == std::array<double, 2>{1.0, 2.5});
    CHECK(create_array_from_tuple<double>(std::tuple<int, float>{1, 2.5F}) == std::array<double, 2>{1.0, 2.5});
    CHECK(create_array_from_tuple<std::string>(std::tuple<char const *, std::string>{"a", "b"}) == std::array<std::string, 2>{"a", "b"});

    auto const converted = convert_array<int>(std::array<double, 3>{1.5, 2.0, -3.9});
    static_assert(std::is_same_v<decltype(converted), std::array<int, 3> const>);
    CHECK(converted == std::array<int, 3>{1, 2, -3});
}
