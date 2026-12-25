//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#include <Einsums/Config.hpp>

#include <Einsums/StringUtil/ParseDouble.hpp>

#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <string>

#if !defined(EINSUMS_WINDOWS)
#    include <locale.h>
#    if defined(__APPLE__)
#        include <xlocale.h>
#    endif
#endif

EINSUMS_NAMESPACE_BEGIN(string_util)

#if !defined(EINSUMS_WINDOWS)
std::errc detail::parse_double_strtod(std::string_view text, double &value) {
    static locale_t const c_locale = newlocale(LC_ALL_MASK, "C", nullptr);

    std::string const copy(text);
    char             *end = nullptr;
    errno                 = 0;
    value                 = strtod_l(copy.c_str(), &end, c_locale);
    if (copy.empty() || end != copy.c_str() + copy.size()) {
        return std::errc::invalid_argument;
    }
    // ERANGE is also raised for a subnormal, which is a number like any other.
    if (errno == ERANGE && (value == 0.0 || std::isinf(value))) {
        return std::errc::result_out_of_range;
    }
    return std::errc{};
}
#endif

std::errc parse_double(std::string_view text, double &value) {
#if defined(_LIBCPP_VERSION) && _LIBCPP_VERSION < 200000 && !defined(EINSUMS_WINDOWS)
    return detail::parse_double_strtod(text, value);
#else
    auto const [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc{}) {
        return error;
    }
    return end == text.data() + text.size() ? std::errc{} : std::errc::invalid_argument;
#endif
}

EINSUMS_NAMESPACE_END(string_util)
