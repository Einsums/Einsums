//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#include <Einsums/Config.hpp>

#include <Einsums/GPU/DeviceVector.hpp>
#include <Einsums/Tensor/BlockTensor.hpp>
#include <Einsums/Tensor/DiskTensor.hpp>
#include <Einsums/Tensor/RuntimeTensor.hpp>
#include <Einsums/Tensor/Tensor.hpp>
#include <Einsums/Tensor/TensorForward.hpp>
#include <Einsums/Tensor/TiledRuntimeTensor.hpp>
#include <Einsums/Tensor/TiledTensor.hpp>

#include <H5Dpublic.h>
#include <H5Fpublic.h>
#include <H5Ipublic.h>
#include <H5Lpublic.h>
#include <H5Spublic.h>
#include <algorithm>
#include <complex>
#include <cstddef>
#include <cstring>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

EINSUMS_NAMESPACE_BEGIN()

TENSOR_DEFINE_RANK(BlockTensor, 2)
TENSOR_DEFINE_RANK(BlockTensor, 3)
TENSOR_DEFINE_RANK(BlockTensor, 4)

TENSOR_DEFINE(DiskTensor)
TENSOR_DEFINE(DiskView)

TENSOR_DEFINE_ALLOC_RANK(GeneralTensor, 0, std::allocator)
TENSOR_ALLOC_DEFINE(GeneralTensor, std::allocator)
TENSOR_ALLOC_DEFINE(GeneralTensor, BufferAllocator)
TENSOR_DEFINE(TensorView)

TENSOR_DEFINE(TiledTensor)
TENSOR_DEFINE(TiledTensorView)

#ifndef EINSUMS_WINDOWS
template struct GeneralRuntimeTensor<float, std::allocator<float>>;
template struct GeneralRuntimeTensor<double, std::allocator<double>>;
template struct GeneralRuntimeTensor<std::complex<float>, std::allocator<std::complex<float>>>;
template struct GeneralRuntimeTensor<std::complex<double>, std::allocator<std::complex<double>>>;

template struct GeneralRuntimeTensor<float, BufferAllocator<float>>;
template struct GeneralRuntimeTensor<double, BufferAllocator<double>>;
template struct GeneralRuntimeTensor<std::complex<float>, BufferAllocator<std::complex<float>>>;
template struct GeneralRuntimeTensor<std::complex<double>, BufferAllocator<std::complex<double>>>;

// No explicit instantiations for gpu::DeviceAllocator, whose host-only members would then fail.

template struct RuntimeTensorView<float>;
template struct RuntimeTensorView<double>;
template struct RuntimeTensorView<std::complex<float>>;
template struct RuntimeTensorView<std::complex<double>>;

template struct TiledRuntimeTensor<float>;
template struct TiledRuntimeTensor<double>;
template struct TiledRuntimeTensor<std::complex<float>>;
template struct TiledRuntimeTensor<std::complex<double>>;

template struct TiledRuntimeTensorView<float>;
template struct TiledRuntimeTensorView<double>;
template struct TiledRuntimeTensorView<std::complex<float>>;
template struct TiledRuntimeTensorView<std::complex<double>>;
#endif

namespace {
bool verify_path(std::string const &path) {
    if (path.size() == 0) {
        return true;
    }

    if (path[0] != '/' && path[0] != '.') {
        EINSUMS_THROW_EXCEPTION(std::runtime_error,
                                "The format of the disk tensor name \"{}\" was invalid! It must be formatted as a path.", path);
    }

    return true;
}
} // namespace

namespace detail {

hid_t select_on_disk(hid_t space, std::span<hsize_t const> start, std::span<hsize_t const> extent) {
    std::vector<hsize_t> const count(start.size(), 1);
    herr_t                     err = -1;
    if (space != H5I_INVALID_HID) {
        err = std::ranges::find(extent, hsize_t{0}) != extent.end()
                  ? H5Sselect_none(space)
                  : H5Sselect_hyperslab(space, H5S_SELECT_SET, start.data(), nullptr, count.data(), extent.data());
    }
    if (err < 0) {
        H5Sclose(space);
        EINSUMS_THROW_EXCEPTION(std::runtime_error, "Disk view creation failed!");
    }
    return space;
}

bool store_buffer(hid_t dataset, hid_t type, hid_t memory, hid_t space, void const *data, size_t bytes) {
    if (bytes == 0) {
        return true;
    }

    // HDF5 refuses any write to a file opened for reading, even one that would change nothing.
    unsigned    intent = H5F_ACC_RDWR;
    hid_t const file   = H5Iget_file_id(dataset);
    if (file != H5I_INVALID_HID) {
        H5Fget_intent(file, &intent);
        H5Fclose(file);
    }
    if ((intent & H5F_ACC_RDWR) != 0) {
        return H5Dwrite(dataset, type, memory, space, H5P_DEFAULT, data) >= 0;
    }

    std::vector<std::byte> stored(bytes);
    return H5Dread(dataset, type, memory, space, H5P_DEFAULT, stored.data()) >= 0 && std::memcmp(stored.data(), data, bytes) == 0;
}

bool verify_exists(hid_t loc_id, std::string const &path, hid_t lapl_id) {
    if (!verify_path(path)) {
        return false;
    }
    if (path.length() == 0) {
        return false;
    }

    std::string temp_path;

    temp_path.reserve(path.length());

    for (auto ch : path) {
        if (ch == '/' && temp_path.length() > 0) {
            auto res = H5Lexists(loc_id, temp_path.c_str(), lapl_id);

            if (res <= 0) {
                return false;
            }
        }
        temp_path.push_back(ch);
    }

    return H5Lexists(loc_id, temp_path.c_str(), lapl_id) > 0;
}
} // namespace detail

EINSUMS_NAMESPACE_END()
