//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

// What a TensorFile does when a call it makes fails, as on a full disk, and when the file it opens is damaged. The
// tests of a process that dies partway are in TensorFileCommit.cpp and TensorFileBasic.cpp; here the process goes on.

#include <Einsums/Config/Namespace.hpp>
#include <Einsums/Options/Get.hpp>
#include <Einsums/Tensor/RuntimeTensor.hpp>
#include <Einsums/Tensor/Tensor.hpp>
#include <Einsums/Tensor/TiledRuntimeTensor.hpp>
#include <Einsums/TensorIO/DistributedTensorFile.hpp>
#include <Einsums/TensorIO/Options.hpp>
#include <Einsums/TensorIO/TensorFile.hpp>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if !defined(EINSUMS_WINDOWS)
#    include <fcntl.h>
#    include <unistd.h>
#endif

#include "FileCalls.hpp"

#include <Einsums/Testing.hpp>

using namespace einsums;
using namespace einsums::tensor_io;
using Call = einsums::tensor_io::detail::FileCall;

namespace {

struct TempFile {
    std::string path;
    explicit TempFile(std::string const &name) : path((std::filesystem::temp_directory_path() / ("einsums_failures_" + name)).string()) {
        clear();
    }
    ~TempFile() { clear(); }
    TempFile(TempFile const &)            = delete;
    TempFile &operator=(TempFile const &) = delete;

    [[nodiscard]] std::string compacted() const { return path + ".compact"; }

  private:
    void clear() const {
        std::error_code ec;
        std::filesystem::remove(path, ec);
        std::filesystem::remove(compacted(), ec);
    }
};

RuntimeTensor<double> filled(std::string const &name, std::vector<size_t> const &dims, double seed) {
    RuntimeTensor<double> out(name, dims);
    for (size_t n = 0; n < out.size(); ++n) {
        out.data()[n] = seed + static_cast<double>(n);
    }
    return out;
}

/// Two dense entries, with unused space between and after them so that a compaction has something to do.
void write_start(std::string const &path) {
    TensorFile out(path, TensorFile::Mode::Write);
    out.write("a", filled("a", {4, 3}, 1.0));
    out.write("gone", filled("gone", {50}, 0.0));
    out.write("b", filled("b", {5}, 100.0));
    out.flush();
    out.remove("gone");
}

struct Operation {
    std::string                       name;
    std::function<void(TensorFile &)> run;
};

/// Every operation that changes the entries of a file, each through to its commit.
std::vector<Operation> operations() {
    return {
        {"write a new entry",
         [](TensorFile &f) {
             f.write("c", filled("c", {6}, 7.0));
             f.flush();
         }},
        {"write over an entry",
         [](TensorFile &f) {
             f.write("a", filled("a", {2, 2}, 7.0));
             f.flush();
         }},
        {"rename", [](TensorFile &f) { f.rename("a", "c"); }},
        {"swap", [](TensorFile &f) { f.swap("a", "b"); }},
        {"replace", [](TensorFile &f) { f.replace("a", "b"); }},
        {"remove", [](TensorFile &f) { f.remove("a"); }},
        {"copy", [](TensorFile &f) { f.copy(f, "a", "c"); }},
        {"restage", [](TensorFile &f) { f.restage("a", {1, 0}); }},
        {"compact", [](TensorFile &f) { f.compact(); }},
    };
}

/// Run @p operation with its @p n-th write or sync failing. Returns whether it threw. Nothing fails once a compacted
/// file has taken the other's place: all that is left is a sync of the directory, whose failure is not an error.
bool run_failing_at(size_t n, TensorFile &file, Operation const &operation) {
    size_t                         calls    = 0;
    bool                           replaced = false;
    file_calls::FileCallHook const hook([&](Call const &call) {
        replaced = replaced || call.kind == Call::Kind::Rename;
        if (!replaced && (call.kind == Call::Kind::Write || call.kind == Call::Kind::Sync) && calls++ == n) {
            throw std::runtime_error("no space left on device");
        }
        return true;
    });
    try {
        operation.run(file);
        return false;
    } catch (std::runtime_error const &e) {
        CHECK_THAT(e.what(), Catch::Matchers::ContainsSubstring("no space left on device"));
        return true;
    }
}

void check_failures_at_every_call() {
    TempFile const tmp("sweep.etn");
    write_start(tmp.path);
    auto const start  = file_calls::file_bytes(tmp.path);
    auto const before = file_calls::file_state(tmp.path);

    for (auto const &operation : operations()) {
        file_calls::put_file_bytes(tmp.path, start);
        {
            TensorFile file(tmp.path, TensorFile::Mode::ReadWrite);
            operation.run(file);
        }
        auto const after = file_calls::file_state(tmp.path);

        bool failed = true;
        for (size_t n = 0; failed; ++n) {
            CAPTURE(operation.name, n);
            REQUIRE(n < 100);
            file_calls::put_file_bytes(tmp.path, start);
            TensorFile file(tmp.path, TensorFile::Mode::ReadWrite);
            failed = run_failing_at(n, file, operation);
            if (!failed) {
                CHECK(n > 0);
                CHECK(file_calls::file_state(file) == after);
                break;
            }
            // Neither the file nor the handle holds part of the change, and the handle can still make it.
            if (operation.name != "write a new entry" && operation.name != "write over an entry") {
                CHECK(file_calls::file_state(file) == before);
            }
            CHECK(file_calls::file_state(tmp.path) == before);
            CHECK_FALSE(std::filesystem::exists(tmp.compacted()));
            try {
                operation.run(file);
            } catch (std::exception const &e) {
                FAIL_CHECK("the second attempt threw: " << e.what());
                continue;
            }
            CHECK(file_calls::file_state(file) == after);
            file.close();
            CHECK(file_calls::file_state(tmp.path) == after);
        }
    }
}

} // namespace

TEST_CASE("TensorFile - an operation that fails partway changes nothing and can be tried again", "[TensorIO][Failure]") {
    bool const saved = config::get(option::IoSync);
    SECTION("with syncs") {
        config::set(option::IoSync, true);
        check_failures_at_every_call();
    }
    SECTION("without syncs") {
        config::set(option::IoSync, false);
        check_failures_at_every_call();
    }
    config::set(option::IoSync, saved);
}

TEST_CASE("TensorFile - a damaged header is refused and the file left alone", "[TensorIO][Failure]") {
    TempFile const tmp("header.etn");
    write_start(tmp.path);
    auto       bytes = file_calls::file_bytes(tmp.path);
    FileHeader header{};
    std::memcpy(&header, bytes.data(), sizeof(header));
    std::string expected;

    // A checksum that agrees with the damage, so that what is checked is the field itself.
    auto const put_header = [&] {
        header.header_crc = tensor_io::detail::header_checksum(header);
        std::memcpy(bytes.data(), &header, sizeof(header));
    };
    auto const first_entry = [&] {
        TensorEntry entry{};
        std::memcpy(&entry, bytes.data() + header.entry_table_offset, sizeof(entry));
        return entry;
    };
    auto const put_first_entry = [&](TensorEntry const &entry) {
        std::memcpy(bytes.data() + header.entry_table_offset, &entry, sizeof(entry));
        header.table_crc = tensor_io::detail::crc32c(bytes.data() + header.entry_table_offset, header.num_tensors * sizeof(TensorEntry));
        put_header();
    };

    SECTION("shorter than a header") {
        bytes.resize(sizeof(FileHeader) - 1);
        expected = "shorter than an .etn header";
    }
    SECTION("not an .etn file") {
        bytes[0] = static_cast<char>(bytes[0] + 1);
        expected = "not a valid .etn file";
    }
    SECTION("a header that does not match its checksum") {
        header.num_tensors = 1;
        std::memcpy(bytes.data(), &header, sizeof(header));
        expected = "does not match the checksum";
    }
    SECTION("a table past the end") {
        header.num_tensors = 1000000;
        put_header();
        expected = "runs past the end of the file";
    }
    SECTION("a table inside the header") {
        header.entry_table_offset = 8;
        put_header();
        expected = "entry table";
    }
    SECTION("a table that does not match its checksum") {
        bytes[header.entry_table_offset] = static_cast<char>(bytes[header.entry_table_offset] + 1);
        expected                         = "entry table does not match the checksum";
    }
    SECTION("a rank above the maximum") {
        TensorEntry entry = first_entry();
        entry.rank        = ETN_MAX_RANK + 1;
        put_first_entry(entry);
        expected = "exceeds the maximum";
    }
    SECTION("extents whose product overflows") {
        TensorEntry entry = first_entry();
        entry.dims[0]     = uint64_t{1} << 40U;
        entry.dims[1]     = uint64_t{1} << 40U;
        put_first_entry(entry);
        expected = "its dims overflow";
    }
    SECTION("entries that share bytes") {
        TensorEntry second{};
        std::memcpy(&second, bytes.data() + header.entry_table_offset + sizeof(TensorEntry), sizeof(second));
        TensorEntry entry = first_entry();
        entry.data_offset = second.data_offset;
        put_first_entry(entry);
        expected = "share bytes";
    }

    REQUIRE_FALSE(expected.empty());
    file_calls::put_file_bytes(tmp.path, bytes);
    for (auto const mode : {TensorFile::Mode::Read, TensorFile::Mode::ReadWrite}) {
        CHECK_THROWS_WITH(TensorFile(tmp.path, mode), Catch::Matchers::ContainsSubstring(expected));
        CHECK(file_calls::file_bytes(tmp.path) == bytes);
    }
    // Writing the file anew needs nothing from the old one.
    CHECK_NOTHROW(write_start(tmp.path));
    CHECK(file_calls::file_state(tmp.path).size() == 2);
}

namespace {

void write_distributed(std::string const &path) {
    DistributedTensorFile out(path, DistributedTensorFile::Mode::Write);
    out.write("first", filled("first", {3, 2}, 1.0).impl());
    out.write_local("second", filled("second", {4}, 50.0).impl());
    out.close();
}

/// The descriptor the next file opened gets, which goes up for good when one is left open. Always 0 on Windows.
int next_descriptor() {
#if defined(EINSUMS_WINDOWS)
    return 0;
#else
    int const fd = ::open("/dev/null", O_RDONLY);
    ::close(fd);
    return fd;
#endif
}

} // namespace

TEST_CASE("DistributedTensorFile - lists what it holds, and the last tensor written under a name is read", "[TensorIO][Distributed]") {
    TempFile const tmp("distributed_names.etn");
    {
        DistributedTensorFile out(tmp.path, DistributedTensorFile::Mode::Write);
        out.write("twice", filled("twice", {3}, 1.0).impl());
        out.write("once", filled("once", {2}, 10.0).impl());
        out.write("twice", filled("twice", {5}, 100.0).impl());
    }

    DistributedTensorFile in(tmp.path, DistributedTensorFile::Mode::Read);
    CHECK(in.num_tensors() == 2);
    CHECK_THAT(in.tensor_names(), Catch::Matchers::UnorderedEquals(std::vector<std::string>{"once", "twice"}));
    CHECK(in.contains("once"));
    CHECK_FALSE(in.contains("never"));

    Tensor<double, 1> got("got", 1);
    in.read("twice", got);
    REQUIRE(got.dim(0) == 5);
    CHECK(got(4) == 104.0);
}

TEST_CASE("DistributedTensorFile - a file it cannot open is refused by name", "[TensorIO][Distributed][Failure]") {
    TempFile const tmp("distributed_missing.etn");
    using Mode = DistributedTensorFile::Mode;
    CHECK_THROWS_WITH(DistributedTensorFile(tmp.path, Mode::Read), Catch::Matchers::ContainsSubstring(tmp.path));
    std::string const nowhere = tmp.path + "/in/no/directory.etn";
    CHECK_THROWS_WITH(DistributedTensorFile(nowhere, Mode::Write), Catch::Matchers::ContainsSubstring(nowhere));
}

TEST_CASE("DistributedTensorFile - a damaged file is refused and let go of", "[TensorIO][Distributed][Failure]") {
    TempFile const tmp("distributed_damaged.etn");
    write_distributed(tmp.path);
    auto       bytes = file_calls::file_bytes(tmp.path);
    FileHeader header{};
    std::memcpy(&header, bytes.data(), sizeof(header));
    std::string expected;

    SECTION("shorter than a header") {
        bytes.resize(sizeof(FileHeader) - 1);
        expected = "shorter than an .etn header";
    }
    SECTION("not an .etn file") {
        bytes[0] = static_cast<char>(bytes[0] + 1);
        expected = "not a valid .etn file";
    }
    SECTION("a table past the end") {
        header.num_tensors = 100000;
        std::memcpy(bytes.data(), &header, sizeof(header));
        expected = "runs past the end of the file";
    }
    SECTION("an entry past the end") {
        TensorEntry entry{};
        std::memcpy(&entry, bytes.data() + header.entry_table_offset, sizeof(entry));
        entry.data_offset = uint64_t{1} << 40U;
        std::memcpy(bytes.data() + header.entry_table_offset, &entry, sizeof(entry));
        expected = "run past the end of the file";
    }

    REQUIRE_FALSE(expected.empty());
    file_calls::put_file_bytes(tmp.path, bytes);
    int const before = next_descriptor();
    CHECK_THROWS_WITH(DistributedTensorFile(tmp.path, DistributedTensorFile::Mode::Read), Catch::Matchers::ContainsSubstring(expected));
    CHECK(next_descriptor() == before);
}

TEST_CASE("DistributedTensorFile - a failed write reaches the caller, and never leaves the destructor",
          "[TensorIO][Distributed][Failure]") {
    TempFile const tmp("distributed_full.etn");
    size_t const   calls = file_calls::count_file_calls([&] { write_distributed(tmp.path); });
    REQUIRE(calls >= 4);

    for (size_t n = 0; n < calls; ++n) {
        CAPTURE(n);
        int const                      before = next_descriptor();
        size_t                         made   = 0;
        file_calls::FileCallHook const hook([&](Call const &) -> bool {
            if (made++ >= n) {
                throw std::runtime_error("the disk is full");
            }
            return true;
        });
        // By closing it, and by leaving that to the destructor, which has nobody to tell.
        CHECK_THROWS_WITH(write_distributed(tmp.path), Catch::Matchers::ContainsSubstring("the disk is full"));
        CHECK(next_descriptor() == before);
    }

    auto out = std::make_unique<DistributedTensorFile>(tmp.path, DistributedTensorFile::Mode::Write);
    out->write("first", filled("first", {3, 2}, 1.0).impl());
    {
        file_calls::FileCallHook const hook([](Call const &) -> bool { throw std::runtime_error("the disk is full"); });
        CHECK_NOTHROW(out.reset());
    }
}
