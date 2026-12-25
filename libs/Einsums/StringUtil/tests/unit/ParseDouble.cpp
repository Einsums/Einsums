//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#include <Einsums/StringUtil/ParseDouble.hpp>

#include <limits>
#include <string>
#include <string_view>
#include <system_error>

#include <Einsums/Testing.hpp>

using namespace einsums;

namespace {

void check_parser(std::errc (*parse)(std::string_view, double &)) {
    double value = 0.0;

    CHECK(parse("0.1", value) == std::errc{});
    CHECK(value == 0.1);
    CHECK(parse("-2.5e-3", value) == std::errc{});
    CHECK(value == -2.5e-3);
    CHECK(parse("1.7976931348623157e308", value) == std::errc{});
    CHECK(value == std::numeric_limits<double>::max());
    CHECK(parse("5e-324", value) == std::errc{});
    CHECK(value == std::numeric_limits<double>::denorm_min());
    // A view into a longer string: what follows it is not the number's.
    CHECK(parse(std::string_view("12345").substr(1, 2), value) == std::errc{});
    CHECK(value == 23.0);

    CHECK(parse("1e400", value) == std::errc::result_out_of_range);
    CHECK(parse("1e-400", value) == std::errc::result_out_of_range);
    CHECK(parse("", value) == std::errc::invalid_argument);
    CHECK(parse("1.5x", value) == std::errc::invalid_argument);
    CHECK(parse("1,5", value) == std::errc::invalid_argument);
}

} // namespace

TEST_CASE("parse_double", "[StringUtil]") {
    check_parser(&string_util::parse_double);
}

#if !defined(EINSUMS_WINDOWS)
// What a libc++ older than 20 uses, where std::from_chars does not take a double and Json and
// ComputeGraph failed to compile.
TEST_CASE("parse_double - the strtod fallback agrees with from_chars", "[StringUtil]") {
    check_parser(&string_util::detail::parse_double_strtod);
}
#endif
