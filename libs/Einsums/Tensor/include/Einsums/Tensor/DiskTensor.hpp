//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#pragma once

#include <Einsums/Concepts/TensorConcepts.hpp>
#include <Einsums/Config/Namespace.hpp>
#include <Einsums/Errors/Error.hpp>
#include <Einsums/Errors/ThrowException.hpp>
#include <Einsums/Print.hpp>
#include <Einsums/Tensor/ModuleVars.hpp>
#include <Einsums/Tensor/Tensor.hpp>
#include <Einsums/TensorBase/IndexUtilities.hpp>
#include <Einsums/TensorBase/TensorBase.hpp>
#include <Einsums/TypeSupport/AreAllConvertible.hpp>
#include <Einsums/TypeSupport/Arguments.hpp>
#include <Einsums/TypeSupport/CountOfType.hpp>
#include <Einsums/TypeSupport/Lockable.hpp>
#include <Einsums/Utilities.hpp>

#include <fmt/ranges.h>

#include <H5Dpublic.h>
#include <H5Ipublic.h>
#include <H5Ppublic.h>
#include <H5Spublic.h>
#include <H5Tpublic.h>
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

EINSUMS_NAMESPACE_BEGIN()

namespace detail {

EINSUMS_EXPORT bool verify_exists(hid_t loc_id, std::string const &path, hid_t lapl_id);

}

/**
 * @struct DiskTensor
 *
 * @brief Represents a tensor stored on disk.
 *
 * @tparam T The data type stored by the tensor.
 * @tparam Rank The rank of the tensor.
 */
template <typename T, size_t rank>
struct DiskTensor final : public tensor_base::DiskTensor, design_pats::Lockable<std::recursive_mutex> {

    /**
     * @typedef ValueType
     *
     * @brief The type of data stored by this tensor.
     */
    using ValueType = T;

    /**
     * @property Rank
     *
     * @brief The rank of this tensor.
     */
    constexpr static size_t Rank = rank;

    /**
     * Default constructor.
     */
    DiskTensor() = delete;

    /**
     * Copy constructor. The copy is a new dataset in the same file, with no name: it is deleted with the tensor
     * unless @ref set_name gives it one.
     */
    DiskTensor(DiskTensor const &other) { create_copy_of(other); }

    /**
     * Default move constructor.
     */
    DiskTensor(DiskTensor &&other) noexcept
        : _name(std::move(other._name)), _tensor(std::move(other._tensor)), _constructed(other._constructed),
          _creation_props(other._creation_props), _data_type(other._data_type), _dataset(other._dataset), _dataspace(other._dataspace),
          _dims(std::move(other._dims)), _existed(other._existed), _file(other._file), _size(other._size),
          _strides(std::move(other._strides)) {
        other._constructed    = false;
        other._creation_props = H5I_INVALID_HID;
        other._dataset        = H5I_INVALID_HID;
        other._dataspace      = H5I_INVALID_HID;
        other._existed        = false;
        other._file           = H5I_INVALID_HID;
        other._size           = 0;
    }

    /**
     * Default destructor.
     */
    ~DiskTensor() { // NOLINT(bugprone-exception-escape)
        if (_dataset != H5I_INVALID_HID) {
            put();
            H5Dclose(_dataset);
        }

        if (_dataspace != H5I_INVALID_HID) {
            H5Sclose(_dataspace);
        }

        if (_creation_props != H5I_INVALID_HID) {
            H5Pclose(_creation_props);
        }
    }

    /**
     * Create a new disk tensor bound to a file, or open the one already stored there under this name.
     *
     * @param file The file to use for the storage. Can also be a parent object.
     * @param name The name for the tensor.
     * @param dims The dimensions of the tensor. Those of a stored tensor have to match; resize() changes them.
     * @param deflate_level The gzip compression level for a newly created dataset, 0 for none. A negative value, the
     *                      default, compresses at level 1 only when the tensor has more than 2^32 - 1 elements.
     *
     * @throws DimensionError If the stored tensor has other dimensions.
     */
    explicit DiskTensor(hid_t file, std::string name, Dim<Rank> dims, int deflate_level = -1)
        : _file{file}, _name{std::move(name)}, _dims{dims} {

        _size = dims_to_strides(_dims, _strides, true);

        std::array<hsize_t, Rank> max_dims;
        max_dims.fill(H5S_UNLIMITED);

        _dataspace = H5Screate_simple(Rank, reinterpret_cast<hsize_t *>(_dims.data()), max_dims.data());

        if (_dataspace == H5I_INVALID_HID) {
            EINSUMS_THROW_EXCEPTION(std::runtime_error, "Dataspace creation failed!");
        }

        if constexpr (std::is_same_v<T, float>) {
            _data_type = H5T_NATIVE_FLOAT;
        } else if constexpr (std::is_same_v<T, double>) {
            _data_type = H5T_NATIVE_DOUBLE;
        } else if constexpr (std::is_same_v<T, std::complex<float>>) {
            _data_type = detail::Einsums_Tensor_vars::get_singleton().float_complex_type;
        } else if constexpr (std::is_same_v<T, std::complex<double>>) {
            _data_type = detail::Einsums_Tensor_vars::get_singleton().double_complex_type;
        }

        // Check to see if the data set exists
        if (detail::verify_exists(file, _name, H5P_DEFAULT)) {
            _existed = true;
            _dataset = H5Dopen(file, _name.c_str(), H5P_DEFAULT);
            check_stored_dims();
        } else {
            _existed        = false;
            _creation_props = H5Pcreate(H5P_DATASET_CREATE);

            if (_creation_props == H5I_INVALID_HID) {
                EINSUMS_THROW_EXCEPTION(std::runtime_error, "Could not create creation property list!");
            }

            auto err = H5Pset_layout(_creation_props, H5D_CHUNKED);

            if (err < 0) {
                EINSUMS_THROW_EXCEPTION(std::runtime_error, "Could not set layout to chunked!");
            }

            std::array<size_t, rank> chunk_dims;

            chunk_dims.fill(1);

            size_t prod = 1;

            // Maximum chunk size is 2^32 - 1, but chunks can not be bigger than the data set in any dimension.
            for (int i = rank - 1; i >= 0; i--) {
                if (prod * _dims[i] >= 0xffffffffUL / sizeof(T)) {
                    chunk_dims[i] = 0xffffffffUL / sizeof(T) / prod;
                    break;
                } else {
                    // A chunk needs an element in every dimension, even where the tensor has none yet.
                    chunk_dims[i] = std::max<size_t>(_dims[i], 1);
                    prod *= chunk_dims[i];
                }
            }

            err = H5Pset_chunk(_creation_props, rank, reinterpret_cast<hsize_t const *>(chunk_dims.data()));

            if (err < 0) {
                EINSUMS_THROW_EXCEPTION(std::runtime_error, "Could not set up the chunk properties!");
            }

            err = H5Pset_chunk_opts(_creation_props, H5D_CHUNK_DONT_FILTER_PARTIAL_CHUNKS);

            if (err < 0) {
                EINSUMS_THROW_EXCEPTION(std::runtime_error, "Could not set up the chunk options!");
            }

            if (deflate_level < 0 && _size > 0xffffffff) {
                deflate_level = 1;
            }

            if (deflate_level > 0) {
                err = H5Pset_deflate(_creation_props, deflate_level);

                if (err < 0) {
                    EINSUMS_THROW_EXCEPTION(std::runtime_error, "Could not set up compression options!");
                }
            }

            if (_name.size() > 0) {
                _dataset = H5Dcreate(_file, _name.c_str(), _data_type, _dataspace,
                                     detail::Einsums_Tensor_vars::get_singleton().link_property_list, _creation_props, H5P_DEFAULT);
            } else {
                _dataset = H5Dcreate_anon(_file, _data_type, _dataspace, _creation_props, H5P_DEFAULT);
            }
        }

        if (_dataset == H5I_INVALID_HID) {
            H5Sclose(_dataspace);
            EINSUMS_THROW_EXCEPTION(std::runtime_error, "Could not open data set!");
        }
    }

    /**
     * Create a new disk tensor bound to a file.
     *
     * @param file The file to use for the storage. Can also be a parent object.
     * @param name The name for the tensor.
     * @param dims The dimensions of the tensor.
     */
    template <std::integral... Dims>
    explicit DiskTensor(hid_t file, std::string const &name, Dims... dims) : DiskTensor(file, name, Dim{dims...}) {}

    /**
     * Create a new disk tensor in the process-wide HDF5 file.
     *
     * @param name The name for the tensor.
     * @param dims The dimensions of the tensor.
     */
    template <typename... Dims>
    explicit DiskTensor(std::string const &name, Dims &&...dims)
        : DiskTensor(detail::Einsums_Tensor_vars::get_singleton().hdf5_file, name, std::forward<Dims>(dims)...) {}

    // Provides ability to store another tensor to a part of a disk tensor.

    template <std::integral... Dims>
    void resize(Dims... dims) {
        resize(Dim<Rank>{dims...});
    }

    void resize(Dim<Rank> const &new_dims) {
        put();
        _constructed = false;
        H5Dflush(_dataset);
        auto err = H5Dset_extent(_dataset, reinterpret_cast<hsize_t const *>(new_dims.data()));
        if (err < 0) {
            EINSUMS_THROW_EXCEPTION(std::runtime_error, "Could not extend the disk tensor!");
        }
        H5Dflush(_dataset);
        H5Sclose(_dataspace);
        _dataspace = H5Dget_space(_dataset);
        _dims      = new_dims;
        _size      = dims_to_strides(_dims, _strides, true);

        err = H5Sselect_all(_dataspace);

        if (err < 0) {
            EINSUMS_THROW_EXCEPTION(std::runtime_error, "Could not select the extended dataspace!");
        }

        Dim<Rank> test_dims, max_dims;

        auto test_rank = H5Sget_simple_extent_dims(_dataspace, reinterpret_cast<hsize_t *>(test_dims.data()),
                                                   reinterpret_cast<hsize_t *>(max_dims.data()));

        if (std::cmp_not_equal(test_rank, Rank)) {
            EINSUMS_THROW_EXCEPTION(std::runtime_error, "Something went wrong when creating the resized data space!");
        }

        for (int i = 0; std::cmp_less(i, Rank); i++) {
            if (test_dims[i] != _dims[i]) {
                EINSUMS_THROW_EXCEPTION(std::runtime_error, "The new dimensions did not get set properly during resize!");
            }
        }
    }

    /**
     * Copy assignment. This tensor keeps its name and its place in the file, and takes the other's extents and
     * elements.
     */
    DiskTensor &operator=(DiskTensor const &other) {
        if (this == &other) {
            return *this;
        }

        if (_dataset == H5I_INVALID_HID) { // moved from
            create_copy_of(other);
            return *this;
        }

        _constructed = false; // what is buffered is about to be replaced, so there is no point in writing it
        if (_dims != other._dims) {
            resize(other._dims);
        }
        copy_elements_from(other);

        return *this;
    }

    /**
     * Get the dimension along a given axis.
     *
     * @param d The axis to query.
     */
    [[nodiscard]] size_t dim(int d) const { return _dims[d]; }

    /**
     * Get the dimensions.
     */
    [[nodiscard]] Dim<Rank> dims() const { return _dims; }

    /**
     * Check whether the data already existed on disk.
     */
    [[nodiscard]] auto existed() const -> bool { return _existed; }

    /**
     * Get the parent object/file.
     */
    [[nodiscard]] hid_t file() const { return _file; }

    /**
     * Get the dataspace.
     */
    [[nodiscard]] hid_t dataspace() const { return _dataspace; }

    /**
     * Get the dataset.
     */
    [[nodiscard]] hid_t dataset() const { return _dataset; }

    // void _write(Tensor<T, Rank> &data) { h5::write(disk(), data); }

    /**
     * Get the name of the tensor.
     */
    [[nodiscard]] std::string const &name() const { return _name; }

    /**
     * Set the name of the tensor.
     *
     * @versionchangeddesc{2.0.0}
     *      When changing the name of a tensor, links are now moved within the file.
     * @endversion
     */
    void set_name(std::string const &new_name) {
        herr_t err;
        if (_name.size() == 0) {
            err = H5Olink(_dataset, _file, new_name.c_str(), detail::Einsums_Tensor_vars::get_singleton().link_property_list, H5P_DEFAULT);
        } else {
            err = H5Lmove(_file, _name.c_str(), _file, new_name.c_str(), detail::Einsums_Tensor_vars::get_singleton().link_property_list,
                          H5P_DEFAULT);
        }

        if (err < 0) {
            EINSUMS_THROW_EXCEPTION(std::runtime_error, "Error when changing the name of a disk tensor! Could not create new link!");
        }
        _name = new_name;
    }

    /**
     * Get the stride along a given axis.
     */
    [[nodiscard]] size_t stride(int d) const { return _strides[d]; }

    /**
     * @brief Get the array of strides for this tensor.
     */
    [[nodiscard]] Stride<Rank> strides() const { return _strides; }

    /**
     * Get the size of the tensor.
     */
    [[nodiscard]] size_t size() const { return _size; }

    /**
     * @brief Returns whether this tensor is viewing the entirety of the data.
     *
     * For this kind of tensor, this will always return true.
     */
    [[nodiscard]] constexpr bool full_view_of_underlying() { return true; }

    /// This creates a Disk object with its Rank being equal to the number of All{} parameters
    /// Range is not inclusive. Range{10, 11} === size of 1
    template <typename... MultiIndex>
        requires(count_of_type<AllT, MultiIndex...>() + count_of_type<Range, MultiIndex...>() != 0)
    auto operator()(MultiIndex... index) -> DiskView<T, count_of_type<AllT, MultiIndex...>() + count_of_type<Range, MultiIndex...>()> {
        // Get positions of All
        auto all_positions = arguments::get_array_from_tuple<std::array<int, count_of_type<AllT, MultiIndex...>()>>(
            arguments::positions_of_type<AllT, MultiIndex...>());
        auto index_positions = arguments::get_array_from_tuple<std::array<int, count_of_type<size_t, MultiIndex...>()>>(
            arguments::positions_of_type<size_t, MultiIndex...>());
        auto range_positions = arguments::get_array_from_tuple<std::array<int, count_of_type<Range, MultiIndex...>()>>(
            arguments::positions_of_type<Range, MultiIndex...>());

        auto const &indices = std::forward_as_tuple(index...);

        // Need the offset and stride into the large tensor
        Offset<Rank> offsets{};
        Count<Rank>  counts{};
        Dim<Rank>    block{};

        std::fill(counts.begin(), counts.end(), 1);

        // Need the dim of the smaller tensor
        Dim<count_of_type<AllT, MultiIndex...>() + count_of_type<Range, MultiIndex...>()> dims_all{};

        for (auto [i, value] : enumerate(index_positions)) {
            // printf("i, value: %d %d\n", i, value);
            offsets[value] = arguments::get_from_tuple<size_t>(indices, value);
            block[value]   = 1;
        }
        for (auto [i, value] : enumerate(all_positions)) {
            // println("here");
            block[value] = _dims[value];
        }
        for (auto [i, value] : enumerate(range_positions)) {
            offsets[value] = arguments::get_from_tuple<Range>(indices, value)[0];
            block[value]   = arguments::get_from_tuple<Range>(indices, value)[1] - arguments::get_from_tuple<Range>(indices, value)[0];
        }

        // Go through counts and anything that isn't equal to 1 is copied to the dims_all
        int dims_index = 0;
        for (int i = 0; std::cmp_less(i, Rank); i++) {
            if (!is_in(i, index_positions)) {
                dims_all[dims_index] = block[i];
                dims_index++;
            }
        }

        hid_t dataspace = H5Dget_space(_dataset);

        if (dataspace == H5I_INVALID_HID) {
            EINSUMS_THROW_EXCEPTION(std::runtime_error, "Could not create a copy of the data space for view creation!");
        }

        auto err = H5Sselect_hyperslab(dataspace, H5S_SELECT_SET, reinterpret_cast<hsize_t const *>(offsets.data()), nullptr,
                                       reinterpret_cast<hsize_t const *>(counts.data()), reinterpret_cast<hsize_t const *>(block.data()));

        if (err < 0) {
            H5Sclose(dataspace);
            EINSUMS_THROW_EXCEPTION(std::runtime_error, "Disk view creation failed!");
        }

        return DiskView<T, count_of_type<AllT, MultiIndex...>() + count_of_type<Range, MultiIndex...>()>(*this, dims_all, _dataset,
                                                                                                         dataspace);
    }

    /// This creates a Disk object with its Rank being equal to the number of All{} parameters
    /// Range is not inclusive. Range{10, 11} === size of 1
    template <typename... MultiIndex>
        requires(count_of_type<AllT, MultiIndex...>() + count_of_type<Range, MultiIndex...>() != 0)
    auto operator()(MultiIndex... index) const
        -> DiskView<T, count_of_type<AllT, MultiIndex...>() + count_of_type<Range, MultiIndex...>()> const {
        auto all_positions = arguments::get_array_from_tuple<std::array<int, count_of_type<AllT, MultiIndex...>()>>(
            arguments::positions_of_type<AllT, MultiIndex...>());
        auto index_positions = arguments::get_array_from_tuple<std::array<int, count_of_type<size_t, MultiIndex...>()>>(
            arguments::positions_of_type<size_t, MultiIndex...>());
        auto range_positions = arguments::get_array_from_tuple<std::array<int, count_of_type<Range, MultiIndex...>()>>(
            arguments::positions_of_type<Range, MultiIndex...>());

        auto const &indices = std::forward_as_tuple(index...);

        // Need the offset and stride into the large tensor
        Offset<Rank> offsets{};
        Count<Rank>  counts{};
        Dim<Rank>    block{};

        std::fill(counts.begin(), counts.end(), 1);

        // Need the dim of the smaller tensor
        Dim<count_of_type<AllT, MultiIndex...>() + count_of_type<Range, MultiIndex...>()> dims_all{};

        for (auto [i, value] : enumerate(index_positions)) {
            // printf("i, value: %d %d\n", i, value);
            offsets[value] = arguments::get_from_tuple<size_t>(indices, value);
            block[value]   = 1;
        }
        for (auto [i, value] : enumerate(all_positions)) {
            // println("here");
            block[value] = _dims[value];
        }
        for (auto [i, value] : enumerate(range_positions)) {
            offsets[value] = arguments::get_from_tuple<Range>(indices, value)[0];
            block[value]   = arguments::get_from_tuple<Range>(indices, value)[1] - arguments::get_from_tuple<Range>(indices, value)[0];
        }

        // Go through counts and anything that isn't equal to 1 is copied to the dims_all
        int dims_index = 0;
        for (int i = 0; std::cmp_less(i, Rank); i++) {
            if (!is_in(i, index_positions)) {
                dims_all[dims_index] = block[i];
                dims_index++;
            }
        }

        hid_t dataspace = H5Dget_space(_dataset);

        if (dataspace == H5I_INVALID_HID) {
            EINSUMS_THROW_EXCEPTION(std::runtime_error, "Could not create a copy of the data space for view creation!");
        }

        auto err = H5Sselect_hyperslab(dataspace, H5S_SELECT_SET, reinterpret_cast<hsize_t const *>(offsets.data()), nullptr,
                                       reinterpret_cast<hsize_t const *>(counts.data()), reinterpret_cast<hsize_t const *>(block.data()));

        if (err < 0) {
            H5Sclose(dataspace);
            EINSUMS_THROW_EXCEPTION(std::runtime_error, "Disk view creation failed!");
        }

        return DiskView<T, count_of_type<AllT, MultiIndex...>() + count_of_type<Range, MultiIndex...>()>(*this, dims_all, _dataset,
                                                                                                         dataspace);
    }

    template <CoreBasicTensorConcept TensorType>
        requires(RankTensorConcept<TensorType, rank>)
    void write(TensorType const &tensor) {
        // HDF5 compares only the number of elements, so it would take a transposed shape.
        for (size_t i = 0; i < rank; i++) {
            if (_dims[i] != tensor.dim(i)) {
                EINSUMS_THROW_EXCEPTION(DimensionError, "dims do not match (i {} dim {} other {})", i, _dims[i], tensor.dim(i));
            }
        }

        hid_t mem_dataspace = H5Screate_simple(rank, reinterpret_cast<hsize_t const *>(tensor.dims().data()),
                                               reinterpret_cast<hsize_t const *>(tensor.dims().data()));

        if (mem_dataspace == H5I_INVALID_HID) {
            EINSUMS_THROW_EXCEPTION(std::runtime_error, "Could not create memory dataspace!");
        }

        herr_t err;

        auto lock = std::lock_guard(*this);
        if (tensor.is_row_major() && tensor.impl().is_contiguous()) {
            err = H5Dwrite(_dataset, _data_type, mem_dataspace, _dataspace, H5P_DEFAULT, tensor.data());
            // A buffer already read in would otherwise be returned by get(), and written back over this.
            if (_constructed) {
                _tensor = tensor;
            }
        } else {
            if (!_constructed) {
                _tensor      = BufferTensor<T, Rank>{true, _dims};
                _constructed = true;
            }

            _tensor = tensor;

            err = H5Dwrite(_dataset, _data_type, mem_dataspace, _dataspace, H5P_DEFAULT, _tensor.data());
        }

        H5Sclose(mem_dataspace);

        if (err < 0) {
            EINSUMS_THROW_EXCEPTION(std::runtime_error, "Could not write data to HDF5 file!");
        }
    }

    /**
     * Gets the underlying tensor holding the data.
     */
    [[nodiscard]] BufferTensor<T, rank> &get() {
        auto                     lock = std::lock_guard(*this);
        std::array<size_t, rank> counts;

        counts.fill(1);

        hid_t mem_dataspace =
            H5Screate_simple(rank, reinterpret_cast<hsize_t const *>(dims().data()), reinterpret_cast<hsize_t const *>(dims().data()));

        if (mem_dataspace == H5I_INVALID_HID) {
            EINSUMS_THROW_EXCEPTION(std::runtime_error, "Could not create memory dataspace!");
        }
        if (!_constructed) {
            _tensor      = BufferTensor<T, Rank>{true, _dims};
            _constructed = true;

            auto err = H5Dread(_dataset, _data_type, mem_dataspace, _dataspace, H5P_DEFAULT, _tensor.data());

            if (err < 0) {
                H5Sclose(mem_dataspace);
                EINSUMS_THROW_EXCEPTION(std::runtime_error, "Could not read tensor data!");
            }
        }

        H5Sclose(mem_dataspace);
        return _tensor;
    }

    /**
     * Gets the underlying tensor holding the data.
     */
    [[nodiscard]] BufferTensor<T, rank> const &get() const {
        auto                     lock = std::lock_guard(*this);
        std::array<size_t, rank> counts;

        counts.fill(1);

        hid_t mem_dataspace =
            H5Screate_simple(rank, reinterpret_cast<hsize_t const *>(dims().data()), reinterpret_cast<hsize_t const *>(dims().data()));

        if (mem_dataspace == H5I_INVALID_HID) {
            EINSUMS_THROW_EXCEPTION(std::runtime_error, "Could not create memory dataspace!");
        }
        if (!_constructed) {
            _tensor      = BufferTensor<T, Rank>{true, _dims};
            _constructed = true;

            auto err = H5Dread(_dataset, _data_type, mem_dataspace, _dataspace, H5P_DEFAULT, _tensor.data());

            if (err < 0) {
                H5Sclose(mem_dataspace);
                EINSUMS_THROW_EXCEPTION(std::runtime_error, "Could not read tensor data!");
            }
        }
        H5Sclose(mem_dataspace);
        return _tensor;
    }

    /**
     * Gets the underlying tensor holding the data. If the tensor has already been created,
     * update it with what is stored on disk.
     */
    [[nodiscard]] BufferTensor<T, rank> &get_update() {
        auto                     lock = std::lock_guard(*this);
        std::array<size_t, rank> counts;

        counts.fill(1);

        hid_t mem_dataspace =
            H5Screate_simple(rank, reinterpret_cast<hsize_t const *>(dims().data()), reinterpret_cast<hsize_t const *>(dims().data()));

        if (mem_dataspace == H5I_INVALID_HID) {
            EINSUMS_THROW_EXCEPTION(std::runtime_error, "Could not create memory dataspace!");
        }
        if (!_constructed) {
            _tensor      = BufferTensor<T, Rank>{true, _dims};
            _constructed = true;
        }
        auto err = H5Dread(_dataset, _data_type, mem_dataspace, _dataspace, H5P_DEFAULT, _tensor.data());

        if (err < 0) {
            H5Sclose(mem_dataspace);
            EINSUMS_THROW_EXCEPTION(std::runtime_error, "Could not read tensor data!");
        }

        H5Sclose(mem_dataspace);
        return _tensor;
    }

    /**
     * Gets the underlying tensor holding the data. If the tensor has already been created,
     * update it with what is stored on disk.
     */
    [[nodiscard]] BufferTensor<T, rank> const &get_update() const {
        auto                     lock = std::lock_guard(*this);
        std::array<size_t, rank> counts;

        counts.fill(1);

        hid_t mem_dataspace =
            H5Screate_simple(rank, reinterpret_cast<hsize_t const *>(dims().data()), reinterpret_cast<hsize_t const *>(dims().data()));

        if (mem_dataspace == H5I_INVALID_HID) {
            EINSUMS_THROW_EXCEPTION(std::runtime_error, "Could not create memory dataspace!");
        }
        if (!_constructed) {
            _tensor      = BufferTensor<T, Rank>{true, _dims};
            _constructed = true;
        }

        auto err = H5Dread(_dataset, _data_type, mem_dataspace, _dataspace, H5P_DEFAULT, _tensor.data());

        if (err < 0) {
            H5Sclose(mem_dataspace);
            EINSUMS_THROW_EXCEPTION(std::runtime_error, "Could not read tensor data!");
        }

        H5Sclose(mem_dataspace);
        return _tensor;
    }

    /**
     * Writes the buffered tensor's data to the disk then destroys the buffered tensor.
     * There is no const version.
     */
    void unget() {
        if (_constructed) {
            put();

            _tensor      = BufferTensor<T, rank>{};
            _constructed = false;
        }
    }

    /**
     * Push any changes to the view to the disk. There is no const version.
     */
    void put() {
        if (_constructed) {
            std::array<size_t, rank> counts;

            counts.fill(1);

            hid_t mem_dataspace =
                H5Screate_simple(rank, reinterpret_cast<hsize_t const *>(dims().data()), reinterpret_cast<hsize_t const *>(dims().data()));

            if (mem_dataspace == H5I_INVALID_HID) {
                EINSUMS_THROW_EXCEPTION(std::runtime_error, "Could not create memory dataspace!");
            }
            H5Dwrite(_dataset, _data_type, mem_dataspace, _dataspace, H5P_DEFAULT, _tensor.data());
            H5Sclose(mem_dataspace);
        }
    }

    void unlink() const { H5Ldelete(_file, _name.c_str(), H5P_DEFAULT); }

    /// Throws, with the handles closed, if the dataset just opened does not have this tensor's dimensions.
    void check_stored_dims() {
        if (_dataset == H5I_INVALID_HID) { // reported by the caller
            return;
        }
        hid_t const          space = H5Dget_space(_dataset);
        int const            axes  = H5Sget_simple_extent_ndims(space);
        std::vector<hsize_t> stored(std::max(axes, 0));
        H5Sget_simple_extent_dims(space, stored.data(), nullptr);
        H5Sclose(space);
        if (std::ranges::equal(stored, _dims, [](hsize_t a, auto b) { return std::cmp_equal(a, b); })) {
            return;
        }
        // The destructor does not run when a constructor throws.
        H5Dclose(_dataset);
        H5Sclose(_dataspace);
        EINSUMS_THROW_EXCEPTION(DimensionError, "The tensor \"{}\" is stored with dimensions ({}), and was opened with ({}).", _name,
                                fmt::join(stored, ", "), fmt::join(_dims, ", "));
    }

  private:
    /// Make this tensor, which holds no dataset, a nameless copy of @p other.
    void create_copy_of(DiskTensor const &other) {
        _name.clear();
        _file           = other._file;
        _dims           = other._dims;
        _strides        = other._strides;
        _size           = other._size;
        _data_type      = other._data_type;
        _existed        = false;
        _constructed    = false;
        _creation_props = H5Dget_create_plist(other._dataset);
        _dataspace      = H5Scopy(other._dataspace);
        _dataset        = H5Dcreate_anon(_file, _data_type, _dataspace, _creation_props, H5P_DEFAULT);

        if (_dataset == H5I_INVALID_HID) {
            EINSUMS_THROW_EXCEPTION(std::runtime_error, "Could not create a data set to copy a disk tensor into!");
        }

        copy_elements_from(other);
    }

    /// Copy the elements of @p other, whose extents are this tensor's. The changes it has buffered are included.
    /// What is not in memory goes through a buffer of bounded size, as a disk tensor may not fit.
    void copy_elements_from(DiskTensor const &other) {
        if (_size == 0) {
            return;
        }
        auto lock = std::lock_guard(other);

        std::array<hsize_t, Rank> start{}, count;
        std::ranges::copy(_dims, count.begin());

        size_t const   row  = _size / _dims[0];
        size_t const   rows = other._constructed ? _dims[0] : std::clamp<size_t>((size_t{64} << 20) / (row * sizeof(T)), 1, _dims[0]);
        std::vector<T> buffer(other._constructed ? 0 : rows * row);

        for (size_t first = 0; first < _dims[0]; first += rows) {
            start[0] = first;
            count[0] = std::min<size_t>(rows, _dims[0] - first);

            hid_t const memory = H5Screate_simple(Rank, count.data(), nullptr);
            hid_t const file   = H5Scopy(_dataspace);
            herr_t      err    = H5Sselect_hyperslab(file, H5S_SELECT_SET, start.data(), nullptr, count.data(), nullptr);
            T const    *source = other._tensor.data();
            if (err >= 0 && !other._constructed) {
                err    = H5Dread(other._dataset, _data_type, memory, file, H5P_DEFAULT, buffer.data());
                source = buffer.data();
            }
            if (err >= 0) {
                err = H5Dwrite(_dataset, _data_type, memory, file, H5P_DEFAULT, source);
            }
            H5Sclose(file);
            H5Sclose(memory);

            if (err < 0) {
                EINSUMS_THROW_EXCEPTION(std::runtime_error, "Something went wrong when copying disk tensors!");
            }
        }
    }

    /**
     * @var _name
     *
     * The name of the tensor used for printing.
     */
    std::string _name;

    /**
     * @var _dims
     *
     * Holds the dimensions of the tensor.
     */
    Dim<Rank> _dims;

    /**
     * @var _strides
     *
     * Holds the strides of the tensor.
     */
    Stride<Rank> _strides;

    hid_t _file{H5I_INVALID_HID}, _dataspace{H5I_INVALID_HID}, _dataset{H5I_INVALID_HID}, _data_type{H5I_INVALID_HID},
        _creation_props{H5I_INVALID_HID};

    /**
     * @var _size
     *
     * Holds the size of the tensor.
     */
    size_t _size;

    /** @var _existed
     *
     * Did the entry already exist on disk? Doesn't indicate validity of the data just the existence of the entry.
     */
    bool _existed{false};

    mutable bool _constructed{false};

    mutable BufferTensor<T, rank> _tensor;
};

/**
 * @struct DiskView
 *
 * @brief Represents a view of a DiskTensor.
 *
 * @tparam T The data type stored by the tensor.
 * @tparam Rank The rank of the view.
 */
template <typename T, size_t rank>
struct DiskView final : tensor_base::DiskTensor, design_pats::Lockable<std::recursive_mutex> {
    /**
     * @typedef ValueType
     *
     * @brief Holds the type of data stored by this tensor.
     */
    using ValueType = T;

    /**
     * @property Rank
     *
     * @brief The rank of the view.
     */
    constexpr static size_t Rank = rank;

    /**
     * @typedef underlying_type
     *
     * @brief Holds the tensor type that this object views. It will be a DiskTensor in this case.
     */
    using underlying_type = einsums::DiskTensor<T, rank>; // NOLINT(readability-identifier-naming)

    /**
     * Construct a view of a tensor with the given dimensions and with the given dataset and dataspace.
     */
    template <size_t BaseRank>
    DiskView(einsums::DiskTensor<T, BaseRank> &parent, Dim<rank> const &dims, hid_t dataset, hid_t dataspace)
        : _dims(dims), _dataset(dataset), _dataspace(dataspace) {

        _data_type = H5I_INVALID_HID;

        if constexpr (std::is_same_v<T, float>) {
            _data_type = H5T_NATIVE_FLOAT;
        } else if constexpr (std::is_same_v<T, double>) {
            _data_type = H5T_NATIVE_DOUBLE;
        } else if constexpr (std::is_same_v<T, std::complex<float>>) {
            _data_type = detail::Einsums_Tensor_vars::get_singleton().float_complex_type;
        } else if constexpr (std::is_same_v<T, std::complex<double>>) {
            _data_type = detail::Einsums_Tensor_vars::get_singleton().double_complex_type;
        }

        size_t prod = 1;
        for (int i = 0; i < rank; i++) {
            prod *= _dims[i];
        }

        size_t prod2 = 1;
        for (int i = 0; i < BaseRank; i++) {
            prod2 *= parent.dim(i);
        }

        _full_view = (prod == prod2);

        _mem_dataspace =
            H5Screate_simple(rank, reinterpret_cast<hsize_t const *>(dims.data()), reinterpret_cast<hsize_t const *>(dims.data()));

        if (_data_type == H5I_INVALID_HID || dataspace == H5I_INVALID_HID || dataset == H5I_INVALID_HID ||
            _mem_dataspace == H5I_INVALID_HID) {
            EINSUMS_THROW_EXCEPTION(std::runtime_error, "Could not initialize disk view!");
        }

        _size = prod;
    }

    /**
     * Construct a view of a tensor with the given dimensions and with the given dataset and dataspace.
     */
    template <size_t BaseRank>
    DiskView(einsums::DiskTensor<T, BaseRank> const &parent, Dim<rank> const &dims, hid_t dataset, hid_t dataspace)
        : _dims(dims), _dataset(dataset), _dataspace(dataspace) {

        _data_type = H5I_INVALID_HID;

        if constexpr (std::is_same_v<T, float>) {
            _data_type = H5T_NATIVE_FLOAT;
        } else if constexpr (std::is_same_v<T, double>) {
            _data_type = H5T_NATIVE_DOUBLE;
        } else if constexpr (std::is_same_v<T, std::complex<float>>) {
            _data_type = detail::Einsums_Tensor_vars::get_singleton().float_complex_type;
        } else if constexpr (std::is_same_v<T, std::complex<double>>) {
            _data_type = detail::Einsums_Tensor_vars::get_singleton().double_complex_type;
        }

        size_t prod = 1;
        for (int i = 0; i < rank; i++) {
            prod *= _dims[i];
        }

        size_t prod2 = 1;
        for (int i = 0; i < BaseRank; i++) {
            prod2 *= parent.dim(i);
        }

        _full_view = (prod == prod2);

        _mem_dataspace =
            H5Screate_simple(rank, reinterpret_cast<hsize_t const *>(dims.data()), reinterpret_cast<hsize_t const *>(dims.data()));

        if (_data_type == H5I_INVALID_HID || dataspace == H5I_INVALID_HID || dataset == H5I_INVALID_HID ||
            _mem_dataspace == H5I_INVALID_HID) {
            EINSUMS_THROW_EXCEPTION(std::runtime_error, "Could not initialize disk view!");
        }

        set_read_only(true);
        _size = prod;
    }

    /**
     * Construct a view of a tensor with the given dimensions and with the given dataset and dataspace.
     */
    template <size_t BaseRank>
    DiskView(einsums::DiskView<T, BaseRank> &parent, Dim<rank> const &dims, hid_t dataset, hid_t dataspace)
        : _dims(dims), _dataset(dataset), _dataspace(dataspace) {

        _data_type = H5I_INVALID_HID;

        if constexpr (std::is_same_v<T, float>) {
            _data_type = H5T_NATIVE_FLOAT;
        } else if constexpr (std::is_same_v<T, double>) {
            _data_type = H5T_NATIVE_DOUBLE;
        } else if constexpr (std::is_same_v<T, std::complex<float>>) {
            _data_type = detail::Einsums_Tensor_vars::get_singleton().float_complex_type;
        } else if constexpr (std::is_same_v<T, std::complex<double>>) {
            _data_type = detail::Einsums_Tensor_vars::get_singleton().double_complex_type;
        }

        size_t prod = 1;
        for (int i = 0; i < rank; i++) {
            prod *= _dims[i];
        }

        size_t prod2 = 1;
        for (int i = 0; i < BaseRank; i++) {
            prod2 *= parent.dim(i);
        }

        _full_view = (prod == prod2) && parent.full_view_of_underlying();

        _mem_dataspace =
            H5Screate_simple(rank, reinterpret_cast<hsize_t const *>(dims.data()), reinterpret_cast<hsize_t const *>(dims.data()));

        if (_data_type == H5I_INVALID_HID || dataspace == H5I_INVALID_HID || dataset == H5I_INVALID_HID ||
            _mem_dataspace == H5I_INVALID_HID) {
            EINSUMS_THROW_EXCEPTION(std::runtime_error, "Could not initialize disk view!");
        }
        _size = prod;
    }

    /**
     * Construct a view of a tensor with the given dimensions and with the given dataset and dataspace.
     */
    template <size_t BaseRank>
    DiskView(einsums::DiskView<T, BaseRank> const &parent, Dim<rank> const &dims, hid_t dataset, hid_t dataspace)
        : _dims(dims), _dataset(dataset), _dataspace(dataspace) {

        _data_type = H5I_INVALID_HID;

        if constexpr (std::is_same_v<T, float>) {
            _data_type = H5T_NATIVE_FLOAT;
        } else if constexpr (std::is_same_v<T, double>) {
            _data_type = H5T_NATIVE_DOUBLE;
        } else if constexpr (std::is_same_v<T, std::complex<float>>) {
            _data_type = detail::Einsums_Tensor_vars::get_singleton().float_complex_type;
        } else if constexpr (std::is_same_v<T, std::complex<double>>) {
            _data_type = detail::Einsums_Tensor_vars::get_singleton().double_complex_type;
        }

        size_t prod = 1;
        for (int i = 0; i < rank; i++) {
            prod *= _dims[i];
        }

        size_t prod2 = 1;
        for (int i = 0; i < BaseRank; i++) {
            prod2 *= parent.dim(i);
        }

        _full_view = (prod == prod2) && parent.full_view_of_underlying();

        _mem_dataspace =
            H5Screate_simple(rank, reinterpret_cast<hsize_t const *>(dims.data()), reinterpret_cast<hsize_t const *>(dims.data()));

        if (_data_type == H5I_INVALID_HID || dataspace == H5I_INVALID_HID || dataset == H5I_INVALID_HID ||
            _mem_dataspace == H5I_INVALID_HID) {
            EINSUMS_THROW_EXCEPTION(std::runtime_error, "Could not initialize disk view!");
        }

        set_read_only(true);

        _size = prod;
    }

    /**
     * Copy constructor. Each view closes its own dataspaces, so the copy gets its own.
     */
    DiskView(DiskView const &other)
        : _dataspace(H5Scopy(other._dataspace)),
          _mem_dataspace(other._mem_dataspace == H5S_ALL ? other._mem_dataspace : H5Scopy(other._mem_dataspace)), _dataset(other._dataset),
          _data_type(other._data_type), _dims(other._dims), _size(other._size), _tensor(other._tensor), _name(other._name),
          _readOnly(other._readOnly), _full_view(other._full_view), _constructed(other._constructed) {}

    /**
     * Move constructor. The moved-from view has nothing left to write or close.
     */
    DiskView(DiskView &&other) noexcept
        : _dataspace(std::exchange(other._dataspace, H5I_INVALID_HID)), _mem_dataspace(std::exchange(other._mem_dataspace, H5S_ALL)),
          _dataset(other._dataset), _data_type(other._data_type), _dims(other._dims), _size(other._size), _tensor(std::move(other._tensor)),
          _name(std::move(other._name)), _readOnly(other._readOnly), _full_view(other._full_view),
          _constructed(std::exchange(other._constructed, false)) {}

    /**
     * Destructor.
     */
    ~DiskView() {
        put();

        if (_dataspace != H5I_INVALID_HID) {
            H5Sclose(_dataspace);
            _dataspace = H5I_INVALID_HID;
        }

        if (_mem_dataspace != H5I_INVALID_HID && _mem_dataspace != H5S_ALL) {
            H5Sclose(_mem_dataspace);
            _mem_dataspace = H5S_ALL;
        }
    }

    /**
     * Make the tensor view read only.
     */
    void set_read_only(bool readOnly) { _readOnly = readOnly; }

    /**
     * Copy data from a pointer to the view.
     *
     * @attention This is an expert method only. If you are using this, then you must know what you are doing!
     */
    auto operator=(T const *other) -> DiskView & {
        if (_readOnly) {
            EINSUMS_THROW_EXCEPTION(AccessDenied, "Attempting to write data to a read only disk view.");
        }

        (void)get();

        std::memcpy(_tensor.data(), other, _tensor.size() * sizeof(T));

        return *this;
    }

    /**
     * Copy a tensor into disk.
     */
    template <TensorConcept TType>
        requires SameUnderlyingAndRank<TType, DiskView>
    auto operator=(TType const &other) -> DiskView & {
        if (_readOnly) {
            EINSUMS_THROW_EXCEPTION(AccessDenied, "Attempting to write data to a read only disk view.");
        }

        // Check dims
        for (int i = 0; i < rank; i++) {
            if (_dims[i] != other.dim(i)) {
                EINSUMS_THROW_EXCEPTION(DimensionError, "dims do not match (i {} dim {} other {})", i, _dims[i], other.dim(i));
            }
        }

        // No write here: the destructor saves to disk.
        get() = other;

        return *this;
    }

    /**
     * Gets the underlying tensor holding the data.
     */
    [[nodiscard]] auto get() -> BufferTensor<T, rank> & {
        auto lock = std::lock_guard(*this);
        if (!_constructed) {
            _tensor      = BufferTensor<T, Rank>{true, _dims};
            _constructed = true;

            auto err = H5Dread(_dataset, _data_type, _mem_dataspace, _dataspace, H5P_DEFAULT, _tensor.data());

            if (err < 0) {
                EINSUMS_THROW_EXCEPTION(std::runtime_error, "Could not read tensor data!");
            }
        }
        return _tensor;
    }

    /**
     * Gets the underlying tensor holding the data.
     */
    [[nodiscard]] auto get() const -> BufferTensor<T, rank> const & {
        auto lock = std::lock_guard(*this);
        if (!_constructed) {
            _tensor      = BufferTensor<T, Rank>{true, _dims};
            _constructed = true;

            auto err = H5Dread(_dataset, _data_type, _mem_dataspace, _dataspace, H5P_DEFAULT, _tensor.data());

            if (err < 0) {
                EINSUMS_THROW_EXCEPTION(std::runtime_error, "Could not read tensor data!");
            }
        }
        return _tensor;
    }

    /**
     * Gets the underlying tensor holding the data. If the tensor has already been created,
     * update it with what is stored on disk.
     */
    [[nodiscard]] auto get_update() -> BufferTensor<T, rank> & {
        auto lock = std::lock_guard(*this);
        if (!_constructed) {
            _tensor      = BufferTensor<T, Rank>{true, _dims};
            _constructed = true;
        }

        auto err = H5Dread(_dataset, _data_type, _mem_dataspace, _dataspace, H5P_DEFAULT, _tensor.data());

        if (err < 0) {
            EINSUMS_THROW_EXCEPTION(std::runtime_error, "Could not read tensor data!");
        }

        return _tensor;
    }

    /**
     * Gets the underlying tensor holding the data. If the tensor has already been created,
     * update it with what is stored on disk.
     */
    [[nodiscard]] auto get_update() const -> BufferTensor<T, rank> const & {
        auto lock = std::lock_guard(*this);
        if (!_constructed) {
            _tensor      = BufferTensor<T, Rank>{true, _dims};
            _constructed = true;
        }

        auto err = H5Dread(_dataset, _data_type, _mem_dataspace, _dataspace, H5P_DEFAULT, _tensor.data());

        if (err < 0) {
            EINSUMS_THROW_EXCEPTION(std::runtime_error, "Could not read tensor data!");
        }

        return _tensor;
    }

    /**
     * Writes the buffered tensor's data to the disk then destroys the buffered tensor.
     * There is no const version.
     */
    void unget() {
        if (_constructed) {
            put();

            _tensor      = BufferTensor<T, rank>{};
            _constructed = false;
        }
    }

    /**
     * Push any changes to the view to the disk.
     */
    void put() {
        if (!_readOnly && _constructed) {
            H5Dwrite(_dataset, _data_type, _mem_dataspace, _dataspace, H5P_DEFAULT, _tensor.data());
        }
    }

    /**
     * Subscript into the tensor.
     */
    template <typename... MultiIndex>
        requires(NoneOfType<AllT, MultiIndex...> && NoneOfType<Range, MultiIndex...>)
    auto operator()(MultiIndex &&...index) const -> T const & {
        return get()(std::forward<MultiIndex>(index)...);
    }

    /**
     * Subscript into the tensor.
     */
    template <typename... MultiIndex>
        requires(NoneOfType<AllT, MultiIndex...> && NoneOfType<Range, MultiIndex...>)
    auto operator()(MultiIndex &&...index) -> T & {
        return get()(std::forward<MultiIndex>(index)...);
    }

    template <typename... MultiIndex>
        requires(count_of_type<AllT, MultiIndex...>() + count_of_type<Range, MultiIndex...>() != 0)
    auto operator()(MultiIndex... index) -> DiskView<T, count_of_type<AllT, MultiIndex...>() + count_of_type<Range, MultiIndex...>()> {
        // Get positions of All
        auto all_positions = arguments::get_array_from_tuple<std::array<int, count_of_type<AllT, MultiIndex...>()>>(
            arguments::positions_of_type<AllT, MultiIndex...>());
        auto index_positions = arguments::get_array_from_tuple<std::array<int, count_of_type<size_t, MultiIndex...>()>>(
            arguments::positions_of_type<size_t, MultiIndex...>());
        auto range_positions = arguments::get_array_from_tuple<std::array<int, count_of_type<Range, MultiIndex...>()>>(
            arguments::positions_of_type<Range, MultiIndex...>());

        auto const &indices = std::forward_as_tuple(index...);

        // Need the offset and stride into the large tensor
        Offset<Rank> offsets{};
        Count<Rank>  counts{};
        Dim<Rank>    block{};

        std::fill(counts.begin(), counts.end(), 1);

        // Need the dim of the smaller tensor
        Dim<count_of_type<AllT, MultiIndex...>() + count_of_type<Range, MultiIndex...>()> dims_all{};

        for (auto [i, value] : enumerate(index_positions)) {
            // printf("i, value: %d %d\n", i, value);
            offsets[value] = arguments::get_from_tuple<size_t>(indices, value);
            block[value]   = 1;
        }
        for (auto [i, value] : enumerate(all_positions)) {
            // println("here");
            block[value] = _dims[value];
        }
        for (auto [i, value] : enumerate(range_positions)) {
            offsets[value] = arguments::get_from_tuple<Range>(indices, value)[0];
            block[value]   = arguments::get_from_tuple<Range>(indices, value)[1] - arguments::get_from_tuple<Range>(indices, value)[0];
        }

        // Go through counts and anything that isn't equal to 1 is copied to the dims_all
        int dims_index = 0;
        for (int i = 0; std::cmp_less(i, Rank); i++) {
            if (!is_in(i, index_positions)) {
                dims_all[dims_index] = block[i];
                dims_index++;
            }
        }

        hid_t dataspace = H5Scopy(_dataspace);

        if (dataspace == H5I_INVALID_HID) {
            EINSUMS_THROW_EXCEPTION(std::runtime_error, "Could not create a copy of the data space for view creation!");
        }

        int parent_rank = H5Sget_simple_extent_ndims(_dataspace);

        if (parent_rank < 0) {
            EINSUMS_THROW_EXCEPTION(std::runtime_error, "Could not query properties of the dataspace!");
        }

        std::vector<hsize_t> start_vec(parent_rank), count_vec(parent_rank), block_vec(parent_rank);

        auto err = H5Sget_regular_hyperslab(dataspace, start_vec.data(), nullptr, count_vec.data(), block_vec.data());

        if (err < 0) {
            EINSUMS_THROW_EXCEPTION(std::runtime_error, "Could not query properties of the dataspace!");
        }

        for (int i = 0, j = 0; i < parent_rank && j < rank; i++) {
            if (block_vec[i] != 1) {
                start_vec[i] += offsets[j];
                j++;
            }

            while (j < rank && block[j] == 1) {
                j++;
            }
        }

        err = H5Sselect_hyperslab(dataspace, H5S_SELECT_SET, reinterpret_cast<hsize_t const *>(offsets.data()), nullptr,
                                  reinterpret_cast<hsize_t const *>(counts.data()), reinterpret_cast<hsize_t const *>(block.data()));

        if (err < 0) {
            H5Sclose(dataspace);
            EINSUMS_THROW_EXCEPTION(std::runtime_error, "Disk view creation failed!");
        }

        return DiskView<T, count_of_type<AllT, MultiIndex...>() + count_of_type<Range, MultiIndex...>()>(*this, dims_all, _dataset,
                                                                                                         dataspace);
    }

    /// This creates a Disk object with its Rank being equal to the number of All{} parameters
    /// Range is not inclusive. Range{10, 11} === size of 1
    template <typename... MultiIndex>
        requires(count_of_type<AllT, MultiIndex...>() + count_of_type<Range, MultiIndex...>() != 0)
    auto operator()(MultiIndex... index) const
        -> DiskView<T, count_of_type<AllT, MultiIndex...>() + count_of_type<Range, MultiIndex...>()> const {
        // Get positions of All
        auto all_positions = arguments::get_array_from_tuple<std::array<int, count_of_type<AllT, MultiIndex...>()>>(
            arguments::positions_of_type<AllT, MultiIndex...>());
        auto index_positions = arguments::get_array_from_tuple<std::array<int, count_of_type<size_t, MultiIndex...>()>>(
            arguments::positions_of_type<size_t, MultiIndex...>());
        auto range_positions = arguments::get_array_from_tuple<std::array<int, count_of_type<Range, MultiIndex...>()>>(
            arguments::positions_of_type<Range, MultiIndex...>());

        auto const &indices = std::forward_as_tuple(index...);

        // Need the offset and stride into the large tensor
        Offset<Rank> offsets{};
        Count<Rank>  counts{};
        Dim<Rank>    block{};

        std::fill(counts.begin(), counts.end(), 1);

        // Need the dim of the smaller tensor
        Dim<count_of_type<AllT, MultiIndex...>() + count_of_type<Range, MultiIndex...>()> dims_all{};

        for (auto [i, value] : enumerate(index_positions)) {
            // printf("i, value: %d %d\n", i, value);
            offsets[value] = arguments::get_from_tuple<size_t>(indices, value);
            block[value]   = 1;
        }
        for (auto [i, value] : enumerate(all_positions)) {
            // println("here");
            block[value] = _dims[value];
        }
        for (auto [i, value] : enumerate(range_positions)) {
            offsets[value] = arguments::get_from_tuple<Range>(indices, value)[0];
            block[value]   = arguments::get_from_tuple<Range>(indices, value)[1] - arguments::get_from_tuple<Range>(indices, value)[0];
        }

        // Go through counts and anything that isn't equal to 1 is copied to the dims_all
        int dims_index = 0;
        for (int i = 0; std::cmp_less(i, Rank); i++) {
            if (!is_in(i, index_positions)) {
                dims_all[dims_index] = block[i];
                dims_index++;
            }
        }

        hid_t dataspace = H5Scopy(_dataspace);

        if (dataspace == H5I_INVALID_HID) {
            EINSUMS_THROW_EXCEPTION(std::runtime_error, "Could not create a copy of the data space for view creation!");
        }

        int parent_rank = H5Sget_simple_extent_ndims(_dataspace);

        if (parent_rank < 0) {
            EINSUMS_THROW_EXCEPTION(std::runtime_error, "Could not query properties of the dataspace!");
        }

        std::vector<hsize_t> start_vec(parent_rank), count_vec(parent_rank), block_vec(parent_rank);

        auto err = H5Sget_regular_hyperslab(dataspace, start_vec.data(), nullptr, count_vec.data(), block_vec.data());

        if (err < 0) {
            EINSUMS_THROW_EXCEPTION(std::runtime_error, "Could not query properties of the dataspace!");
        }

        for (int i = 0, j = 0; i < parent_rank && j < rank; i++) {
            if (block_vec[i] != 1) {
                start_vec[i] += offsets[j];
                j++;
            }

            while (j < rank && block[j] == 1) {
                j++;
            }
        }

        err = H5Sselect_hyperslab(dataspace, H5S_SELECT_SET, reinterpret_cast<hsize_t const *>(offsets.data()), nullptr,
                                  reinterpret_cast<hsize_t const *>(counts.data()), reinterpret_cast<hsize_t const *>(block.data()));

        if (err < 0) {
            H5Sclose(dataspace);
            EINSUMS_THROW_EXCEPTION(std::runtime_error, "Disk view creation failed!");
        }

        return DiskView<T, count_of_type<AllT, MultiIndex...>() + count_of_type<Range, MultiIndex...>()>(*this, dims_all, _dataset,
                                                                                                         dataspace);
    }

    /**
     * Get the dimension along a given axis.
     */
    [[nodiscard]] size_t dim(int d) const {
        if (d < 0) {
            d += rank;
        }
        return _dims.at(d);
    }

    /**
     * Get all the dimensions of the view.
     */
    [[nodiscard]] Dim<rank> dims() const { return _dims; }

    /**
     * Get the size of the view.
     */
    [[nodiscard]] size_t size() const { return _size; }

    /**
     * Get the name of the tensor.
     */
    [[nodiscard]] std::string const &name() const { return _name; }

    /**
     * Set the name of the tensor.
     */
    void set_name(std::string const &new_name) { _name = new_name; }

    /**
     * Cast the tensor to Tensor<T,ViewRank>.
     */
    operator BufferTensor<T, rank> &() { return get(); } // NOLINT

    /**
     * Cast the tensor to Tensor<T,ViewRank>.
     */
    operator BufferTensor<T, rank> const &() const { return get(); } // NOLINT

    /**
     * Set all of the values of the tensor to zero.
     */
    void zero() { set_all(T{0}); }

    /**
     * Set all of the values of the tensor to the passed value.
     */
    void set_all(T value) {
        if (_readOnly) {
            EINSUMS_THROW_EXCEPTION(AccessDenied, "Attempting to write data to a read only disk view.");
        }
        auto lock = std::lock_guard(*this);
        if (!_constructed) { // nothing to read first: every element is replaced
            _tensor      = BufferTensor<T, Rank>{true, _dims};
            _constructed = true;
        }
        _tensor.set_all(value);
    }

    /**
     * Gets whether the view is showing the whole tensor.
     */
    [[nodiscard]] bool full_view_of_underlying() const { return _full_view; }

  private:
    /**
     * @var _dataspace
     *
     * The dataspace that contains the parameters for the view.
     */
    hid_t _dataspace{H5I_INVALID_HID};

    /**
     * @var _mem_dataspace
     *
     * The dataspace that specifies the parameters for the core tensor.
     */
    hid_t _mem_dataspace{H5S_ALL};

    /**
     * @var _dataset
     *
     * The data set that this tensor is viewing.
     */
    hid_t _dataset{H5I_INVALID_HID};

    /**
     * @var _data_type
     *
     * The data type identifier.
     */
    hid_t _data_type{H5I_INVALID_HID};

    /**
     * @var _dims
     *
     * Holds the dimensions of the tensor.
     */
    Dim<rank> _dims;

    /**
     * @var _size
     *
     * The size of the tensor view.
     */
    size_t _size;

    /**
     * @var _tensor
     *
     * This is the in-core representation of the view.
     */
    mutable BufferTensor<T, rank> _tensor;

    /**
     * @var _name
     *
     * This is the name of the view used for printing.
     */
    std::string _name{"(unnamed)"};

    /**
     * @var _readOnly
     *
     * Indicates whether the view is read-only or read-write.
     */
    bool _readOnly{false};

    /**
     * @var _full_view
     *
     * Indicates whether this view sees the entire data space that it was built on.
     */
    bool _full_view{false};

    mutable bool _constructed{false};

    // std::unique_ptr<Tensor<ViewRank, T>> _tensor;
};

#ifdef __cpp_deduction_guides
template <typename... Dims>
DiskTensor(hid_t file, std::string name, Dims... dims) -> DiskTensor<double, sizeof...(Dims)>;

template <typename... Dims>
DiskTensor(std::string name, Dims... dims) -> DiskTensor<double, sizeof...(Dims)>;
#endif

/**
 * @brief Create a disk tensor object.
 *
 * Creates a new tensor that lives on disk. This function does not create any tensor in memory
 * but the tensor is "created" on the HDF5 @p file handle.
 *
 * @code
 * auto a = create_disk_tensor(handle, "a", 3, 3);           // auto -> DiskTensor<double, 2>
 * auto b = create_disk_tensor<float>(handle, "b", 4, 5, 6); // auto -> DiskTensor<float, 3>
 * @endcode
 *
 * @tparam Type The datatype of the underlying disk tensor. Defaults to double.
 * @tparam Args The datatypes of the calling parameters. In almost all cases you should not need to worry about this parameter.
 * @param file The HDF5 file descriptor
 * @param name The name of the tensor. Stored in the file under this name.
 * @param args The arguments needed to constructor the tensor
 * @return A new disk tensor.
 */
template <typename Type = double, typename... Args>
auto create_disk_tensor(hid_t file, std::string const &name, Args &&...args) -> DiskTensor<Type, sizeof...(Args)> {
    return DiskTensor<Type, sizeof...(Args)>{file, name, std::forward<Args>(args)...};
}

template <typename Type = double, typename... Args>
auto create_disk_tensor(std::string const &name, Args &&...args) -> DiskTensor<Type, sizeof...(Args)> {
    return DiskTensor<Type, sizeof...(Args)>{detail::Einsums_Tensor_vars::get_singleton().hdf5_file, name, std::forward<Args>(args)...};
}

/**
 * @brief Create a disk tensor object.
 *
 * Creates a new tensor that lives on disk. This function does not create any tensor in memory
 * but the tensor is "created" on the HDF5 @p file handle. Data from the provided tensor is NOT
 * saved.
 *
 * @code
 * auto mem_a = create_tensor("a", 3, 3);            // auto -> Tensor<double, 2>
 * auto a = create_disk_tensor_like(handle, mem_a);  // auto -> DiskTensor<double, 2>
 * @endcode
 *
 * @tparam T The datatype of the underlying disk tensor, taken from @p tensor.
 * @tparam Rank The rank of the tensor, taken from @p tensor.
 * @param file The HDF5 file descriptor
 * @param tensor The tensor to reference for size and name.
 * @return A new disk tensor.
 */
template <typename T, size_t Rank>
auto create_disk_tensor_like(hid_t file, Tensor<T, Rank> const &tensor) -> DiskTensor<T, Rank> {
    return DiskTensor(file, tensor.name(), tensor.dims());
}

template <typename T, size_t Rank>
auto create_disk_tensor_like(Tensor<T, Rank> const &tensor) -> DiskTensor<T, Rank> {
    return DiskTensor(detail::Einsums_Tensor_vars::get_singleton().hdf5_file, tensor.name(), tensor.dims());
}

TENSOR_EXPORT(DiskTensor)

TENSOR_EXPORT(DiskView)

EINSUMS_NAMESPACE_END()
