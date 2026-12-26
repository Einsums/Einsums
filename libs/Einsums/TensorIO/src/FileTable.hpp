//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#pragma once

/// @file FileTable.hpp
/// @brief What TensorFile and DistributedTensorFile share: the calls that change a file, and opening one.

#include <Einsums/Config.hpp>

#include <Einsums/TensorIO/Format.hpp>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

EINSUMS_NAMESPACE_BEGIN(tensor_io::detail)

/// Whether the call @p call happens: always, unless a test's hook says otherwise.
[[nodiscard]] bool file_call(FileCall const &call);

/// The entries of an opened file.
struct FileTable {
    std::vector<TensorEntry> entries;
    /// Whether the file held older records of a name written again, which are left out.
    bool dropped{false};
};

/// Read the header of the file open as @p fd into @p header, and its entries, keeping the last record of each name and
/// owning rank.
///
/// @throws std::runtime_error naming @p who and @p path when it is not an .etn file, a checksum disagrees, the table or
///         an entry runs past the end of the file, or two of them share bytes.
[[nodiscard]] FileTable read_table(std::string_view who, std::string const &path, int fd,
                                   std::function<void(uint64_t, void *, size_t)> const &read_at, FileHeader &header);

EINSUMS_NAMESPACE_END(tensor_io::detail)
