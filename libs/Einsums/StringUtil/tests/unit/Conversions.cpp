//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#include <Einsums/StringUtil/BadLexicalCast.hpp>
#include <Einsums/StringUtil/FromString.hpp>
#include <Einsums/StringUtil/Trim.hpp>

#include <array>
#include <limits>
#include <string>

#include <Einsums/Testing.hpp>

using namespace einsums;
using namespace einsums::string_util;

TEMPLATE_TEST_CASE("from_string reads every integer type to its limits", "[StringUtil]", short, unsigned short, int, unsigned int, long,
                   unsigned long, long long, unsigned long long) {
    using Limits = std::numeric_limits<TestType>;
    for (TestType const value : {TestType{0}, TestType{42}, (Limits::min)(), (Limits::max)()}) {
        CHECK(from_string<TestType>(std::to_string(value)) == value);
    }
    CHECK(from_string<TestType>(std::string(" 7 \t")) == 7);

    for (std::string const bad : {"", "x", "7x", "7 8", "99999999999999999999999"}) {
        CAPTURE(bad);
        CHECK_THROWS_AS(from_string<TestType>(bad), bad_lexical_cast);
        CHECK(from_string<TestType>(bad, TestType{5}) == 5);
    }
}

TEST_CASE("from_string refuses a narrow integer out of range", "[StringUtil]") {
    CHECK_THROWS_AS(from_string<short>(std::string("32768")), bad_lexical_cast);
    CHECK_THROWS_AS(from_string<short>(std::string("-32769")), bad_lexical_cast);
    CHECK_THROWS_AS(from_string<unsigned short>(std::string("65536")), bad_lexical_cast);
}

TEMPLATE_TEST_CASE("from_string reads floating-point numbers", "[StringUtil]", float, double, long double) {
    CHECK(from_string<TestType>(std::string("1.5")) == TestType(1.5));
    CHECK(from_string<TestType>(std::string("-2.5e2 ")) == TestType(-250));
    CHECK_THROWS_AS(from_string<TestType>(std::string("1.5.2")), bad_lexical_cast);
    CHECK(from_string<TestType>(std::string("one"), TestType(3)) == TestType(3));
}

TEST_CASE("trimming removes spaces from the ends only", "[StringUtil]") {
    for (auto const &[text, left, right, both] : {std::array<std::string, 4>{"  a b \t\n", "a b \t\n", "  a b", "a b"},
                                                  {"ab", "ab", "ab", "ab"},
                                                  {" \t ", "", "", ""},
                                                  {"", "", "", ""}}) {
        CAPTURE(text);
        CHECK(ltrim_copy(text) == left);
        CHECK(rtrim_copy(text) == right);
        CHECK(trim_copy(text) == both);
        auto in_place = text;
        trim(in_place);
        CHECK(in_place == both);
    }
}
