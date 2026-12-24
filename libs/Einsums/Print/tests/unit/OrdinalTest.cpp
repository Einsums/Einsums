//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#include <Einsums/Print.hpp>

#include <utility>

#include <Einsums/Testing.hpp>

TEST_CASE("Formatting ordinals", "[print]") {
    using namespace einsums;

    // The teens take "th" whatever they end in, in every hundred.
    for (auto const &[value, expected] :
         {std::pair{0, "0th"}, {1, "1st"},   {2, "2nd"},     {3, "3rd"},     {4, "4th"},     {9, "9th"},      {10, "10th"},
          {11, "11th"},        {12, "12th"}, {13, "13th"},   {19, "19th"},   {20, "20th"},   {21, "21st"},    {22, "22nd"},
          {23, "23rd"},        {24, "24th"}, {101, "101st"}, {111, "111th"}, {112, "112th"}, {1213, "1213th"}}) {
        CHECK(fmt::format("{}", print::ordinal{value}) == expected);
    }

    using print::operator""_th;
    CHECK(fmt::format("{}", 42_th) == "42nd");
}
