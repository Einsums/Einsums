//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#pragma once

#include <Einsums/Config/ExportDefinitions.hpp>
#include <Einsums/Config/Namespace.hpp>

#include <string_view>
#include <system_error>

EINSUMS_NAMESPACE_BEGIN(string_util)

/**
 * @brief Read all of @p text as a double, whatever the locale.
 *
 * ``std::from_chars`` where the standard library has it for floating point. libc++ gained that in
 * version 20; before it, @ref detail::parse_double_strtod.
 *
 * @param[in]  text  A decimal number the caller has already scanned: no surrounding space, no leading '+', no hexadecimal.
 * @param[out] value The number; unspecified on failure.
 * @return ``std::errc{}``, ``result_out_of_range``, or ``invalid_argument`` when @p text is not one whole number.
 * @versionadded{2.0.0}
 */
[[nodiscard]] EINSUMS_EXPORT std::errc parse_double(std::string_view text, double &value);

#if !defined(EINSUMS_WINDOWS)
namespace detail {
/// @ref parse_double through ``strtod_l`` in the C locale. Built wherever POSIX is, so it is tested on
/// standard libraries that do not need it.
[[nodiscard]] EINSUMS_EXPORT std::errc parse_double_strtod(std::string_view text, double &value);
} // namespace detail
#endif

EINSUMS_NAMESPACE_END(string_util)
