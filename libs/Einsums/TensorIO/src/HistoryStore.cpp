//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#include <Einsums/ComputeGraph/HistoryStore.hpp>
#include <Einsums/Config/Namespace.hpp>
#include <Einsums/Errors/ThrowException.hpp>
#include <Einsums/Logging.hpp>
#include <Einsums/Options/Get.hpp>
#include <Einsums/Tensor/Options.hpp>
#include <Einsums/TensorIO/TensorFile.hpp>

#include <fmt/format.h>

#include <complex>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

EINSUMS_NAMESPACE_BEGIN(tensor_io)

namespace {

/// A file no other accelerator uses, of this process or of one on another machine that shares the directory: the process id alone does not
/// tell those apart.
std::string scratch_path() {
    std::random_device  source;
    std::uint64_t const tag     = (static_cast<std::uint64_t>(source()) << 32U) | source();
    std::string const   process = std::filesystem::path(einsums::detail::default_hdf5_file_name()).stem().string();
    return (std::filesystem::path(config::get(option::ScratchDir)) / fmt::format("{}.history.{:016x}.etn", process, tag)).string();
}

void reserve(TensorFile &file, packed_gemm::ScalarType dtype, std::string const &name, std::size_t length) {
    std::vector<std::size_t> const dims{length};
    switch (dtype) {
    case packed_gemm::ScalarType::Float32:
        return file.reserve<float>(name, dims);
    case packed_gemm::ScalarType::Float64:
        return file.reserve<double>(name, dims);
    case packed_gemm::ScalarType::Complex64:
        return file.reserve<std::complex<float>>(name, dims);
    case packed_gemm::ScalarType::Complex128:
        return file.reserve<std::complex<double>>(name, dims);
    default:
        EINSUMS_THROW_EXCEPTION(std::invalid_argument, "a history on disk holds float32, float64, complex64 or complex128 elements");
    }
}

/// A history in an ``.etn`` file of its own, one entry per slot and vector. The entries are committed when it opens, so that a slab goes
/// straight to its place afterwards and nothing is ever synced again.
class EtnHistoryStore final : public compute_graph::HistoryStore {
  public:
    EtnHistoryStore(packed_gemm::ScalarType dtype, std::size_t slots, std::vector<std::size_t> const &lengths) : _path{scratch_path()} {
        try {
            _file.emplace(_path, TensorFile::Mode::ReadWrite);
            for (std::size_t slot = 0; slot < slots; ++slot) {
                std::vector<std::string> &names = _names.emplace_back();
                for (std::size_t v = 0; v < lengths.size(); ++v) {
                    reserve(*_file, dtype, names.emplace_back(fmt::format("slot{}.{}", slot, v)), lengths[v]);
                }
            }
            _file->flush();
        } catch (...) {
            remove();
            throw;
        }
    }

    EtnHistoryStore(EtnHistoryStore const &)            = delete;
    EtnHistoryStore &operator=(EtnHistoryStore const &) = delete;
    EtnHistoryStore(EtnHistoryStore &&)                 = delete;
    EtnHistoryStore &operator=(EtnHistoryStore &&)      = delete;
    ~EtnHistoryStore() override { remove(); }

    void read(std::size_t slot, std::size_t vector, std::size_t first, std::size_t count, void *into) const override {
        _file->read_slab(_names[slot][vector], into, {{first, first + count}});
    }

    void write(std::size_t slot, std::size_t vector, std::size_t first, std::size_t count, void const *from) override {
        _file->write_slab(_names[slot][vector], from, {{first, first + count}});
    }

    [[nodiscard]] std::string const &path() const override { return _path; }

  private:
    /// Close the file, which an open one could not be removed before on Windows, and delete it.
    void remove() noexcept {
        _file.reset();
        std::error_code failed;
        std::filesystem::remove(_path, failed);
        if (failed) {
            EINSUMS_LOG_WARN("the accelerator history '{}' could not be deleted: {}", _path, failed.message());
        }
    }

    std::string                           _path;
    std::optional<TensorFile>             _file;
    std::vector<std::vector<std::string>> _names; ///< By slot and vector.
};

// NOLINTNEXTLINE(bugprone-throwing-static-initialization): registering the one factory cannot throw.
[[maybe_unused]] bool const registered = [] {
    compute_graph::register_history_store([](packed_gemm::ScalarType dtype, std::size_t slots, std::vector<std::size_t> const &lengths) {
        return std::make_unique<EtnHistoryStore>(dtype, slots, lengths);
    });
    return true;
}();

} // namespace

EINSUMS_NAMESPACE_END(tensor_io)
