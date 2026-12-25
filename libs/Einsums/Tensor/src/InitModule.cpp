//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#include <Einsums/Config/Namespace.hpp>
#include <Einsums/Logging.hpp>
#include <Einsums/Options/Options.hpp>
#include <Einsums/Runtime.hpp>
#include <Einsums/Tensor/InitModule.hpp>
#include <Einsums/Tensor/ModuleVars.hpp>
#include <Einsums/Tensor/Options.hpp>

#include <H5Fpublic.h>
#include <H5Lpublic.h>
#include <H5Ppublic.h>
#include <H5Tdevelop.h>
#include <H5public.h>
#include <filesystem>
#include <mutex>
#include <string>

EINSUMS_NAMESPACE_BEGIN()

int setup_Einsums_Tensor() {
    static bool is_initialized = false;

    if (!is_initialized) {
        einsums::register_startup_function(einsums::initialize_Einsums_Tensor);
        einsums::register_shutdown_function(einsums::finalize_Einsums_Tensor);

        is_initialized = true;
    }

    return 0;
}

namespace detail {

std::string default_scratch_dir() {
    return std::filesystem::temp_directory_path().string();
}

std::string default_hdf5_file_name() {
    return fmt::format("einsums.{}.h5", current_process_id());
}

} // namespace detail

std::filesystem::path hdf5_scratch_path() {
    auto path = std::filesystem::path(config::get(option::ScratchDir));
    path /= config::get(option::Hdf5FileName);
    return path;
}

EINSUMS_EXPORT int register_Einsums_Tensor_options() {
    cl::register_option(option::ScratchDir);
    cl::register_option(option::Hdf5FileName);
    cl::register_option(option::DeleteHdf5Files);
    cl::register_option(option::TensorHugePages);
    return 0;
}

/// Creates the compound type of a complex number, members "x" and "y" of type @p real, and commits it to the open file as @p name.
static hid_t commit_complex_type(char const *name, hid_t real, std::size_t real_size) {
    auto &singleton = einsums::detail::Einsums_Tensor_vars::get_singleton();

    hid_t const type = H5Tcreate(H5T_COMPOUND, 2 * real_size);

    if (type == H5I_INVALID_HID || H5Tinsert(type, "x", 0, real) < 0 || H5Tinsert(type, "y", real_size, real) < 0 ||
        H5Tcommit(singleton.hdf5_file, name, type, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT) < 0) {
        EINSUMS_LOG_ERROR("Could not create the HDF5 data type '{}'!", name);
        if (type != H5I_INVALID_HID) {
            H5Tclose(type);
        }
        H5Pclose(singleton.link_property_list);
        H5Fclose(singleton.hdf5_file);
        std::terminate();
    }
    return type;
}

static void create_complex_types() {
    auto &singleton = einsums::detail::Einsums_Tensor_vars::get_singleton();

    singleton.double_complex_type = commit_complex_type("double-complex", H5T_NATIVE_DOUBLE, sizeof(double));
    singleton.float_complex_type  = commit_complex_type("float-complex", H5T_NATIVE_FLOAT, sizeof(float));
}

/// The types an existing file holds. One that Einsums did not write has neither, and gets them.
static void open_complex_types() {
    auto &singleton = einsums::detail::Einsums_Tensor_vars::get_singleton();

    auto const open_or_commit = [&singleton](char const *name, hid_t real, std::size_t real_size) {
        hid_t type = H5I_INVALID_HID;
        if (H5Lexists(singleton.hdf5_file, name, H5P_DEFAULT) > 0) {
            type = H5Topen(singleton.hdf5_file, name, H5P_DEFAULT);
        }
        return type != H5I_INVALID_HID ? type : commit_complex_type(name, real, real_size);
    };
    singleton.double_complex_type = open_or_commit("double-complex", H5T_NATIVE_DOUBLE, sizeof(double));
    singleton.float_complex_type  = open_or_commit("float-complex", H5T_NATIVE_FLOAT, sizeof(float));
}

bool open_hdf5_file(std::string const &fname) {
    auto &singleton = einsums::detail::Einsums_Tensor_vars::get_singleton();

    singleton.hdf5_file = H5Fopen(fname.c_str(), H5F_ACC_RDWR, H5P_DEFAULT);

    if (singleton.hdf5_file == H5I_INVALID_HID) {
        // Not a usable HDF5 file (e.g. a stale scratch file from a reused PID): the caller recreates it.
        EINSUMS_LOG_WARN("Existing HDF5 file '{}' could not be opened (stale or corrupt); it will be recreated.", fname);
        return false;
    }

    singleton.link_property_list = H5Pcreate(H5P_LINK_CREATE);

    if (singleton.link_property_list == H5I_INVALID_HID) {
        EINSUMS_LOG_ERROR("Could not create HDF5 link property list!");
        H5Fclose(singleton.hdf5_file);
        std::terminate();
    }

    int res = H5Pset_char_encoding(singleton.link_property_list, H5T_CSET_UTF8);

    if (res < 0) {
        EINSUMS_LOG_ERROR("Could not apply properties to the HDF5 link property list!");
        H5Fclose(singleton.hdf5_file);
        H5Pclose(singleton.link_property_list);
        std::terminate();
    }

    res = H5Pset_create_intermediate_group(singleton.link_property_list, 1);

    if (res < 0) {
        EINSUMS_LOG_ERROR("Could not apply properties to the HDF5 link property list!");
        H5Fclose(singleton.hdf5_file);
        H5Pclose(singleton.link_property_list);
        std::terminate();
    }

    open_complex_types();
    return true;
}

void create_hdf5_file(std::string const &fname) {
    auto &singleton = einsums::detail::Einsums_Tensor_vars::get_singleton();

    singleton.hdf5_file = H5Fcreate(fname.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);

    if (singleton.hdf5_file == H5I_INVALID_HID) {
        EINSUMS_LOG_ERROR("HDF5 file could not be opened!");
        std::terminate();
    }

    singleton.link_property_list = H5Pcreate(H5P_LINK_CREATE);

    if (singleton.link_property_list == H5I_INVALID_HID) {
        EINSUMS_LOG_ERROR("Could not create HDF5 link property list!");
        H5Fclose(singleton.hdf5_file);
        std::terminate();
    }

    int res = H5Pset_char_encoding(singleton.link_property_list, H5T_CSET_UTF8);

    if (res < 0) {
        EINSUMS_LOG_ERROR("Could not apply properties to the HDF5 link property list!");
        H5Fclose(singleton.hdf5_file);
        H5Pclose(singleton.link_property_list);
        std::terminate();
    }

    res = H5Pset_create_intermediate_group(singleton.link_property_list, 1);

    if (res < 0) {
        EINSUMS_LOG_ERROR("Could not apply properties to the HDF5 link property list!");
        H5Fclose(singleton.hdf5_file);
        H5Pclose(singleton.link_property_list);
        std::terminate();
    }

    create_complex_types();
}

void initialize_Einsums_Tensor() {
    auto const fname = hdf5_scratch_path();

    auto err = H5open();

    if (err < 0) {
        EINSUMS_LOG_ERROR("Could not initialize HDF5 library!");
        std::terminate();
    }

    // Open, or recreate a stale or corrupt file.
    if (!std::filesystem::exists(fname) || !open_hdf5_file(fname.string())) {
        create_hdf5_file(fname.string());
    }
}

void finalize_Einsums_Tensor() {
    auto      &singleton = einsums::detail::Einsums_Tensor_vars::get_singleton();
    auto const fname     = hdf5_scratch_path();

    H5Fclose(singleton.hdf5_file);

    if (singleton.hdf5_file != H5I_INVALID_HID && config::get(option::DeleteHdf5Files)) {
        H5Fdelete(fname.string().c_str(), H5P_DEFAULT); // .string(): path::c_str() is wchar_t* on Windows
    }

    if (singleton.link_property_list != H5I_INVALID_HID) {
        H5Pclose(singleton.link_property_list);
    }

    if (singleton.double_complex_type != H5I_INVALID_HID) {
        H5Tclose(singleton.double_complex_type);
    }

    if (singleton.float_complex_type != H5I_INVALID_HID) {
        H5Tclose(singleton.float_complex_type);
    }

    auto err = H5close();

    if (err < 0) {
        EINSUMS_LOG_ERROR("Error when closing the HDF5 library!");
    }
}

EINSUMS_NAMESPACE_END()
