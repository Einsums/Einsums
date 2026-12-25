//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#include <Einsums/Tensor/DiskTensor.hpp>
#include <Einsums/Tensor/InitModule.hpp>
#include <Einsums/Tensor/ModuleVars.hpp>
#include <Einsums/Tensor/Options.hpp>
#include <Einsums/TensorUtilities/CreateRandomTensor.hpp>

#include <H5Fpublic.h>
#include <H5Tpublic.h>
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <utility>

#include <catch2/catch_all.hpp>

TEST_CASE("File opening and closing") {
    using namespace einsums;

    auto &singleton = detail::Einsums_Tensor_vars::get_singleton();

    {
        DiskTensor<double, 2> A("/open-test", 3, 3);
    }

    H5Fclose(singleton.hdf5_file);

    if (singleton.link_property_list != H5I_INVALID_HID) {
        H5Pclose(singleton.link_property_list);
    }

    if (singleton.double_complex_type != H5I_INVALID_HID) {
        H5Tclose(singleton.double_complex_type);
    }

    if (singleton.float_complex_type != H5I_INVALID_HID) {
        H5Tclose(singleton.float_complex_type);
    }

    auto const fname = hdf5_scratch_path();

    open_hdf5_file(fname.string());

    REQUIRE(H5Tget_size(singleton.double_complex_type) == sizeof(std::complex<double>));
    REQUIRE(H5Tget_size(singleton.float_complex_type) == sizeof(std::complex<float>));

    REQUIRE_NOTHROW([]() { DiskTensor<double, 2> A("/open-test", 3, 3); }());
}

TEST_CASE("Opening a file Einsums did not write") {
    using namespace einsums;

    auto &singleton = detail::Einsums_Tensor_vars::get_singleton();

    // The rest of this program's tests use the scratch file, so it comes back at the end.
    hid_t const file = singleton.hdf5_file, links = singleton.link_property_list;
    hid_t const complex_double = singleton.double_complex_type, complex_float = singleton.float_complex_type;

    auto const path = hdf5_scratch_path().string() + ".bare.h5";

    // No complex types in it: they are committed, so complex tensors work, and a second opening finds them.
    H5Fclose(H5Fcreate(path.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT));
    for (int opening = 0; opening < 2; opening++) {
        CAPTURE(opening);
        REQUIRE(open_hdf5_file(path));
        CHECK(H5Tcommitted(singleton.double_complex_type) > 0);
        CHECK(H5Tcommitted(singleton.float_complex_type) > 0);
        CHECK(H5Tget_size(singleton.double_complex_type) == sizeof(std::complex<double>));
        CHECK(H5Tget_size(singleton.float_complex_type) == sizeof(std::complex<float>));
        {
            DiskTensor<std::complex<double>, 1> stored("/stored", 2);
            if (opening == 0) {
                Tensor<std::complex<double>, 1> values("values", 2);
                values(0) = {1.0, 2.0};
                values(1) = {3.0, -4.0};
                stored.write(values);
            } else {
                CHECK(stored.get()(1) == std::complex<double>{3.0, -4.0});
            }
        }
        H5Tclose(singleton.double_complex_type);
        H5Tclose(singleton.float_complex_type);
        H5Pclose(singleton.link_property_list);
        H5Fclose(singleton.hdf5_file);
    }

    // Not an HDF5 file at all: the caller is told, and recreates it.
    {
        std::ofstream(path, std::ios::trunc) << "not an HDF5 file";
    }
    CHECK_FALSE(open_hdf5_file(path));
    std::filesystem::remove(path);

    singleton.hdf5_file           = file;
    singleton.link_property_list  = links;
    singleton.double_complex_type = complex_double;
    singleton.float_complex_type  = complex_float;
}

TEMPLATE_TEST_CASE("disktensor-creation", "[disktensor]", float, double, std::complex<float>, std::complex<double>) {
    using namespace einsums;

    DiskTensor<TestType, 2> A(fmt::format("/A0/{}", type_name<TestType>()), 3, 3);
    DiskTensor<TestType, 2> B(fmt::format("/B0/{}", type_name<TestType>()), 3, 3);
    DiskTensor<TestType, 2> C(fmt::format("/C0/{}", type_name<TestType>()), 3, 3);

    REQUIRE((A.dim(0) == 3 && A.dim(1) == 3));
    REQUIRE((B.dim(0) == 3 && B.dim(1) == 3));
    REQUIRE((C.dim(0) == 3 && C.dim(1) == 3));
}

TEMPLATE_TEST_CASE("Write/Read", "[disktensor]", float, double, std::complex<float>, std::complex<double>) {
    using namespace einsums;

    DiskTensor<TestType, 2> A(fmt::format("/A1/{}", type_name<TestType>()), 3, 3);

    // Data must exist on disk before it can be read in.
    Tensor Ad = create_random_tensor<TestType>("A", 3, 3);

    {
        A(All, All) = Ad;
    }

    auto suba = A(0, All);
    // println(suba);
    REQUIRE(suba(0) == Ad(0, 0));
    REQUIRE(suba(1) == Ad(0, 1));
    REQUIRE(suba(2) == Ad(0, 2));

    auto subb = A(1, All);
    // println(subb);
    REQUIRE(subb(0) == Ad(1, 0));
    REQUIRE(subb(1) == Ad(1, 1));
    REQUIRE(subb(2) == Ad(1, 2));

    auto subc = A(All, 1);
    // println(subc);
    REQUIRE(subc(0) == Ad(0, 1));
    REQUIRE(subc(1) == Ad(1, 1));
    REQUIRE(subc(2) == Ad(2, 1));

    auto subd = A(Range{0, 2}, All);
    // println(subd);
    REQUIRE((subd.dim(0) == 2 && subd.dim(1) == 3));
    REQUIRE(subd(0, 0) == Ad(0, 0));
    REQUIRE(subd(0, 1) == Ad(0, 1));
    REQUIRE(subd(0, 2) == Ad(0, 2));
    REQUIRE(subd(1, 0) == Ad(1, 0));
    REQUIRE(subd(1, 1) == Ad(1, 1));
    REQUIRE(subd(1, 2) == Ad(1, 2));

    auto  tempe = A(All, Range{1, 3});
    auto &sube  = tempe.get();
    REQUIRE((sube.dim(0) == 3 && sube.dim(1) == 2));
    REQUIRE(sube(0, 0) == Ad(0, 1));
    REQUIRE(sube(0, 1) == Ad(0, 2));
    REQUIRE(sube(1, 0) == Ad(1, 1));
    REQUIRE(sube(1, 1) == Ad(1, 2));
    REQUIRE(sube(2, 0) == Ad(2, 1));
    REQUIRE(sube(2, 1) == Ad(2, 2));
}

TEMPLATE_TEST_CASE("Write/Read compressed", "[disktensor]", float, double, std::complex<float>, std::complex<double>) {
    using namespace einsums;

    DiskTensor<TestType, 2> A(fmt::format("/A2/{}", type_name<TestType>()), Dim{3, 3}, 9);

    // Data must exist on disk before it can be read in.
    Tensor Ad = create_random_tensor<TestType>("A", 3, 3);

    {
        A(All, All) = Ad;
    }

    auto suba = A(0, All);
    // println(suba);
    REQUIRE(suba(0) == Ad(0, 0));
    REQUIRE(suba(1) == Ad(0, 1));
    REQUIRE(suba(2) == Ad(0, 2));

    auto subb = A(1, All);
    // println(subb);
    REQUIRE(subb(0) == Ad(1, 0));
    REQUIRE(subb(1) == Ad(1, 1));
    REQUIRE(subb(2) == Ad(1, 2));

    auto subc = A(All, 1);
    // println(subc);
    REQUIRE(subc(0) == Ad(0, 1));
    REQUIRE(subc(1) == Ad(1, 1));
    REQUIRE(subc(2) == Ad(2, 1));

    auto subd = A(Range{0, 2}, All);
    // println(subd);
    REQUIRE((subd.dim(0) == 2 && subd.dim(1) == 3));
    REQUIRE(subd(0, 0) == Ad(0, 0));
    REQUIRE(subd(0, 1) == Ad(0, 1));
    REQUIRE(subd(0, 2) == Ad(0, 2));
    REQUIRE(subd(1, 0) == Ad(1, 0));
    REQUIRE(subd(1, 1) == Ad(1, 1));
    REQUIRE(subd(1, 2) == Ad(1, 2));

    auto  tempe = A(All, Range{1, 3});
    auto &sube  = tempe.get();
    REQUIRE((sube.dim(0) == 3 && sube.dim(1) == 2));
    REQUIRE(sube(0, 0) == Ad(0, 1));
    REQUIRE(sube(0, 1) == Ad(0, 2));
    REQUIRE(sube(1, 0) == Ad(1, 1));
    REQUIRE(sube(1, 1) == Ad(1, 2));
    REQUIRE(sube(2, 0) == Ad(2, 1));
    REQUIRE(sube(2, 1) == Ad(2, 2));
}

TEMPLATE_TEST_CASE("DiskView 3x3", "[disktensor]", float, double, std::complex<float>, std::complex<double>) {
    using namespace einsums;

    DiskTensor<TestType, 2> A(fmt::format("/A3/{}", type_name<TestType>()), 3, 3);

    // Data must exist on disk before it can be read in.
    Tensor Ad = create_random_tensor<TestType>("A", 3, 3);
    // println(Ad);
    A.write(Ad);

    {
        // Obtaining a DiskView does not automatically allocate memory.
        auto suba = A(2, All);

        Tensor<TestType, 1> tempa{"tempa", 3};
        tempa(0) = 1.0;
        tempa(1) = 2.0;
        tempa(2) = 3.0;

        // Perform a write setting the data on disk to tempa
        suba = tempa;

        // Perform a read
        auto &tempb = suba.get();

        // Test
        REQUIRE(tempb(0) == TestType{1.0});
        REQUIRE(tempb(1) == TestType{2.0});
        REQUIRE(tempb(2) == TestType{3.0});
    }

    {
        auto suba = A(2, Range{1, 3});

        Tensor<TestType, 1> tempa{"tempb", 2};
        tempa(0) = 4.0;
        tempa(1) = 5.0;

        suba = tempa;

        // Perform a read
        auto &tempb = suba.get();

        REQUIRE(tempb(0) == TestType{4.0});
        REQUIRE(tempb(1) == TestType{5.0});
    }

    {
        auto suba = A(Range{1, 3}, Range{0, 2});

        Tensor<TestType, 2> tempa{"tempa", 2, 2};
        tempa(0, 0) = 10.0;
        tempa(0, 1) = 11.0;
        tempa(1, 0) = 12.0;
        tempa(1, 1) = 13.0;

        suba = tempa;

        auto &tempb = suba.get();

        REQUIRE(tempb(0, 0) == TestType{10.0});
        REQUIRE(tempb(0, 1) == TestType{11.0});
        REQUIRE(tempb(1, 0) == TestType{12.0});
        REQUIRE(tempb(1, 1) == TestType{13.0});
    }

    {
        auto suba1 = A(Range{1, 3}, All);
        auto suba  = suba1(All, Range{0, 2});

        Tensor<TestType, 2> tempa{"tempa", 2, 2};
        tempa(0, 0) = 10.0;
        tempa(0, 1) = 11.0;
        tempa(1, 0) = 12.0;
        tempa(1, 1) = 13.0;

        suba = tempa;

        auto &tempb = suba.get();

        REQUIRE(tempb(0, 0) == TestType{10.0});
        REQUIRE(tempb(0, 1) == TestType{11.0});
        REQUIRE(tempb(1, 0) == TestType{12.0});
        REQUIRE(tempb(1, 1) == TestType{13.0});
    }
}

TEMPLATE_TEST_CASE("DiskView 7x7x7x7", "[disktensor]", float, double, std::complex<float>, std::complex<double>) {
    using namespace einsums;

    SECTION("Write [7,7] data to [:,2,4,:]") {
        DiskTensor<TestType, 4> g(fmt::format("/g0/{}", type_name<TestType>()), 7, 7, 7, 7);
        Tensor                  data = create_random_tensor<TestType>("data", 7, 7);
        g(All, 2, 4, All)            = data;
    }

    SECTION("Write [7,2,7] data to [:,4-5,2,:]") {
        DiskTensor<TestType, 4> g(fmt::format("/g1/{}", type_name<TestType>()), 7, 7, 7, 7);
        Tensor                  data2 = create_random_tensor<TestType>("data", 7, 2, 7);
        g(All, Range{4, 6}, 2, All)   = data2;
    }

    SECTION("Write/Read [7,7] data to/from [2,2,:,:]") {
        DiskTensor<TestType, 4> g(fmt::format("/g2/{}", type_name<TestType>()), 3, 3, 3, 3);
        Tensor                  data3 = create_random_tensor<TestType>("data", 3, 3);
        TestType                value = 0.0;

        for (size_t i = 0; i < 3; i++) {
            for (size_t j = 0; j < 3; j++) {

                for (size_t k = 0; k < 3; k++) {
                    for (size_t l = 0; l < 3; l++) {
                        data3(k, l) = value;
                        value += 1.0;
                    }
                }

                auto  diskView = g(i, j, All, All);
                auto &tensor   = diskView.get();

                tensor = data3;

                diskView.put();
            }
        }
    }
}

namespace {

template <typename T>
einsums::Tensor<T, 2> numbered(size_t rows, size_t cols, bool row_major = false) {
    einsums::Tensor<T, 2> a(row_major, "a", rows, cols);
    for (size_t i = 0; i < rows; i++) {
        for (size_t j = 0; j < cols; j++) {
            a(i, j) = static_cast<T>(10 * i + j + 1);
        }
    }
    return a;
}

template <typename T>
void check_equal(einsums::DiskTensor<T, 2> &disk, einsums::Tensor<T, 2> const &want) {
    REQUIRE(disk.dims() == want.dims());
    // From the file, not from what is buffered.
    auto const &got = disk.get_update();
    for (size_t i = 0; i < want.dim(0); i++) {
        for (size_t j = 0; j < want.dim(1); j++) {
            CAPTURE(i, j);
            CHECK(got(i, j) == want(i, j));
        }
    }
}

} // namespace

// Copying handed HDF5 a dataset's properties where it takes a copy's, which it refuses, and had nowhere kept the
// new dataset if it had not.
TEMPLATE_TEST_CASE("a disk tensor copies", "[disktensor]", float, std::complex<double>) {
    using namespace einsums;
    auto const        path = fmt::format("/copy/{}", type_name<TestType>());
    auto const        data = numbered<TestType>(2, 3);
    std::string const name = GENERATE(std::string("named"), std::string());
    CAPTURE(name);

    DiskTensor<TestType, 2> source(name.empty() ? name : fmt::format("{}/{}", path, name), 2, 3);
    source.write(data);

    DiskTensor<TestType, 2> copy(source);
    CHECK(copy.name().empty());
    check_equal(copy, data);

    // Changes a tensor has buffered are part of it.
    source.get()(1, 2) = TestType{50};
    DiskTensor<TestType, 2> changed(source);
    CHECK(changed.get()(1, 2) == TestType{50});
    check_equal(copy, data);

    // The copy can be kept under a name of its own, and the source's stays where it was.
    copy.set_name(fmt::format("{}/kept{}", path, name));
    CHECK(copy.name() == fmt::format("{}/kept{}", path, name));
    check_equal(copy, data);
}

TEST_CASE("a disk tensor is assigned", "[disktensor]") {
    using namespace einsums;
    auto const            data = numbered<double>(2, 3);
    DiskTensor<double, 2> source("/assign/source", 2, 3);
    source.write(data);

    for (auto const &[rows, cols] : {std::pair<size_t, size_t>{2, 3}, {4, 1}, {1, 5}}) {
        CAPTURE(rows, cols);
        auto const name = fmt::format("/assign/target{}{}", rows, cols);
        {
            DiskTensor<double, 2> target(name, rows, cols);
            target.write(numbered<double>(rows, cols));
            (void)target.get(); // a buffer that must not be written over what is assigned
            target = source;
            CHECK(target.name() == name);
            check_equal(target, data);
        }
        DiskTensor<double, 2> reopened(name, 2, 3);
        CHECK(reopened.existed());
        check_equal(reopened, data);
    }
    auto &same = source;
    source     = same;
    check_equal(source, data);
}

// The moved tensor lost its name, and with it the place in the file unlink and set_name act on.
TEST_CASE("a disk tensor moves with its name", "[disktensor]") {
    using namespace einsums;
    auto const            data = numbered<double>(2, 3);
    DiskTensor<double, 2> source("/move/source", 2, 3);
    source.write(data);

    DiskTensor<double, 2> moved(std::move(source));
    CHECK(moved.name() == "/move/source");
    check_equal(moved, data);

    source = moved;
    check_equal(source, data);
}

// unget destroyed the buffer in place, and the next use or the destructor went through what was left.
TEST_CASE("a disk tensor lets go of its buffer and reads again", "[disktensor]") {
    using namespace einsums;
    DiskTensor<double, 2> a("/unget/a", 2, 3);
    auto                  data = numbered<double>(2, 3);
    a.write(data);
    for (double const value : {7.0, 8.0}) {
        a.get()(1, 2) = data(1, 2) = value;
        a.unget();
        CHECK(a.get()(1, 2) == value);
    }
    a.unget();
    check_equal(a, data);

    {
        auto row     = a(1, All);
        row.get()(0) = data(1, 0) = 9.0;
        row.unget();
        CHECK(row.get()(0) == 9.0);
    }
    check_equal(a, data);
}

// A row-major write went to the file but left an earlier buffer in place, which get() then returned and the
// destructor wrote back over the new data.
TEST_CASE("a write replaces what a disk tensor has buffered", "[disktensor]") {
    using namespace einsums;
    for (bool const row_major : {false, true}) {
        CAPTURE(row_major);
        auto const name = fmt::format("/stale/{}", row_major);
        auto const data = numbered<double>(2, 3, row_major);
        {
            DiskTensor<double, 2> a(name, 2, 3);
            Tensor<double, 2>     old("old", 2, 3);
            old.set_all(-1.0);
            a.write(old);
            (void)a.get();
            a.write(data);
            CHECK(a.get()(1, 2) == data(1, 2));
        }
        DiskTensor<double, 2> reopened(name, 2, 3);
        check_equal(reopened, data);
    }
}

TEST_CASE("a disk tensor is written from a view, and only from its own shape", "[disktensor]") {
    using namespace einsums;
    for (bool const row_major : {false, true}) {
        CAPTURE(row_major);
        auto const            data = numbered<double>(4, 5, row_major);
        DiskTensor<double, 2> a(fmt::format("/view/{}", row_major), 2, 3);
        a.write(data(Range{1, 3}, Range{2, 5}));
        check_equal(a, Tensor<double, 2>(data(Range{1, 3}, Range{2, 5})));
        CHECK_THROWS_AS(a.write(numbered<double>(3, 2, row_major)), DimensionError);
    }
}

TEST_CASE("disk views copy, move and fill", "[disktensor]") {
    using namespace einsums;
    auto                  data = numbered<double>(2, 3);
    DiskTensor<double, 2> a("/viewcopy/a", 2, 3);
    a.write(data);
    {
        auto view  = a(1, All);
        auto copy  = view;
        auto moved = std::move(view);
        CHECK(copy(2) == data(1, 2));
        CHECK(moved(2) == data(1, 2));
        CHECK_FALSE(copy.full_view_of_underlying());
        CHECK(a(All, All).full_view_of_underlying());
    }
    check_equal(a, data);

    // Filled without having been read, which used to reach an empty buffer and change nothing.
    a(0, All).set_all(4.0);
    a(1, All).zero();
    for (size_t j = 0; j < 3; j++) {
        data(0, j) = 4.0;
        data(1, j) = 0.0;
    }
    check_equal(a, data);

    auto read_only = std::as_const(a)(0, All);
    CHECK_THROWS_AS(read_only.zero(), AccessDenied);
    check_equal(a, data);
}

TEST_CASE("a disk tensor grows, shrinks and may be empty", "[disktensor]") {
    using namespace einsums;
    auto const            data = numbered<double>(2, 3);
    DiskTensor<double, 2> a("/resize/a", 2, 3);
    a.write(data);
    a.resize(4, 5);
    CHECK(a.get()(1, 2) == data(1, 2));
    CHECK(a.get()(3, 4) == 0.0);
    a.resize(1, 2);
    CHECK(a.get().size() == 2);
    CHECK(a.get()(0, 1) == data(0, 1));

    DiskTensor<double, 2> empty("/resize/empty", 0, 3);
    CHECK(empty.get().size() == 0);
    DiskTensor<double, 2> const copy(empty);
    CHECK(copy.dim(1) == 3);
    empty = a;
    CHECK(empty.get()(0, 1) == data(0, 1));
}

// Any dimensions were accepted, and the elements then came back in the wrong places.
TEST_CASE("a stored disk tensor opens only with its own dimensions", "[disktensor]") {
    using namespace einsums;
    auto const data = numbered<double>(2, 3);
    {
        DiskTensor<double, 2> a("/reopen/a", 2, 3);
        a.write(data);
    }
    CHECK_THROWS_AS((DiskTensor<double, 2>("/reopen/a", 3, 3)), DimensionError);
    CHECK_THROWS_AS((DiskTensor<double, 2>("/reopen/a", 3, 2)), DimensionError);
    CHECK_THROWS_AS((DiskTensor<double, 1>("/reopen/a", 6)), DimensionError);

    DiskTensor<double, 2> a("/reopen/a", 2, 3);
    check_equal(a, data);
    a.resize(4, 3);
    a.put();
    DiskTensor<double, 2> grown("/reopen/a", 4, 3);
    CHECK(grown.get()(1, 2) == data(1, 2));
}

namespace {

/// Every element of a rank-3 tensor differs, and names its own indices.
template <typename T>
einsums::Tensor<T, 3> labelled(size_t d0, size_t d1, size_t d2) {
    einsums::Tensor<T, 3> a("a", d0, d1, d2);
    for (size_t i = 0; i < d0; i++) {
        for (size_t j = 0; j < d1; j++) {
            for (size_t k = 0; k < d2; k++) {
                a(i, j, k) = static_cast<T>(100 * i + 10 * j + k + 1);
            }
        }
    }
    return a;
}

} // namespace

// The part of the file a view of a view covered was chosen as if its parent were the whole tensor, so it read and wrote
// elsewhere. The expected values come from the tensor that was stored, as a view agrees with itself wherever it points.
TEMPLATE_TEST_CASE("a view of a disk view lies inside its parent", "[disktensor]", float, double, std::complex<float>,
                   std::complex<double>) {
    using namespace einsums;
    auto const              data = labelled<TestType>(3, 4, 5);
    DiskTensor<TestType, 3> a(fmt::format("/nested/{}", type_name<TestType>()), 3, 4, 5);
    a.write(data);

    SECTION("all axes kept") {
        auto parent = a(Range{1, 3}, All, Range{1, 5});
        auto view   = parent(Range{1, 2}, Range{2, 4}, Range{2, 4});
        REQUIRE(view.dims() == Dim{1, 2, 2});
        for (size_t j = 0; j < 2; j++) {
            for (size_t k = 0; k < 2; k++) {
                CHECK(view(0, j, k) == data(2, 2 + j, 3 + k));
            }
        }
    }

    SECTION("an axis fixed by the parent") {
        auto first  = a(1, All, All);
        auto middle = a(All, 2, All);
        auto last   = a(All, All, 3);
        for (size_t i = 0; i < 2; i++) {
            for (size_t j = 0; j < 2; j++) {
                CHECK(first(Range{1, 3}, Range{2, 4})(i, j) == data(1, 1 + i, 2 + j));
                CHECK(middle(Range{1, 3}, Range{2, 4})(i, j) == data(1 + i, 2, 2 + j));
                CHECK(last(Range{1, 3}, Range{2, 4})(i, j) == data(1 + i, 2 + j, 3));
            }
        }
    }

    SECTION("an axis fixed by the view, and one of each") {
        auto parent = a(1, Range{1, 4}, All);
        auto view   = parent(2, Range{1, 4});
        for (size_t k = 0; k < 3; k++) {
            CHECK(view(k) == data(1, 3, 1 + k));
        }
    }

    SECTION("axes of length one") {
        // The parent keeps one that the dataset does not tell from an axis fixed by an index.
        auto parent = a(1, Range{2, 3}, All);
        CHECK(parent(All, Range{3, 5})(0, 1) == data(1, 2, 4));
        CHECK(parent(0, Range{3, 5})(1) == data(1, 2, 4));
        auto other = a(Range{2, 3}, All, 4);
        CHECK(other(All, Range{1, 3})(0, 1) == data(2, 2, 4));
    }

    SECTION("three deep") {
        auto rows  = a(Range{1, 3}, All, All);
        auto plane = rows(1, Range{1, 4}, All);
        auto line  = plane(Range{1, 3}, 2);
        CHECK(line(0) == data(2, 2, 2));
        CHECK(line(1) == data(2, 3, 2));
    }

    SECTION("of a const view") {
        auto const parent = a(2, All, All);
        auto       view   = parent(Range{1, 3}, All);
        CHECK(view(1, 4) == data(2, 2, 4));
        CHECK(view.is_read_only());
        CHECK_THROWS_AS(view.set_all(TestType{0}), AccessDenied);
    }

    SECTION("written") {
        auto want = data;
        {
            auto                parent = a(1, All, All);
            auto                view   = parent(Range{2, 4}, Range{1, 3});
            Tensor<TestType, 2> block("block", 2, 2);
            for (size_t j = 0; j < 2; j++) {
                for (size_t k = 0; k < 2; k++) {
                    block(j, k) = want(1, 2 + j, 1 + k) = static_cast<TestType>(-1.0 - 2.0 * j - k);
                }
            }
            view = block;
        }
        auto const &got = a.get_update();
        for (size_t i = 0; i < 3; i++) {
            for (size_t j = 0; j < 4; j++) {
                for (size_t k = 0; k < 5; k++) {
                    CAPTURE(i, j, k);
                    CHECK(got(i, j, k) == want(i, j, k));
                }
            }
        }
    }
}

TEST_CASE("a disk view knows whether it shows the whole tensor", "[disktensor]") {
    using namespace einsums;
    DiskTensor<double, 3> a("/full/a", 3, 1, 5);
    auto                  whole = a(All, All, All);
    auto                  flat  = a(All, 0, All);
    auto                  part  = a(Range{0, 2}, All, All);
    CHECK(whole(All, All, All).full_view_of_underlying());
    CHECK(flat.full_view_of_underlying());
    CHECK(flat(All, All).full_view_of_underlying());
    CHECK_FALSE(part.full_view_of_underlying());
    CHECK_FALSE(part(All, All, All).full_view_of_underlying());
    CHECK_FALSE(whole(All, All, 0).full_view_of_underlying());
    CHECK(part.size() == 10);
    CHECK(part.dim(-1) == 5);
}

// A view reaching past the end failed only once it was read, and one that was filled without being read lost the data. A
// view of a view that ran past its parent's end returned what lay beyond.
TEST_CASE("a disk view stays inside what it views", "[disktensor]") {
    using namespace einsums;
    auto const            data = numbered<double>(4, 5);
    DiskTensor<double, 2> a("/bounds/a", 4, 5);
    a.write(data);
    auto view = a(Range{1, 3}, Range{1, 4});

    CHECK_THROWS_AS(a(Range{2, 5}, All), std::out_of_range);
    CHECK_THROWS_AS(a(4, All), std::out_of_range);
    CHECK_THROWS_AS(a(-5, All), std::out_of_range);
    CHECK_THROWS_AS(a(Range{3, 2}, All), std::out_of_range);
    CHECK_THROWS_AS(std::as_const(a)(All, Range{0, 6}), std::out_of_range);
    CHECK_THROWS_AS(view(Range{1, 3}, All), std::out_of_range);
    CHECK_THROWS_AS(view(2, All), std::out_of_range);
    CHECK_THROWS_AS(std::as_const(view)(All, 3), std::out_of_range);

    // From the end, as for a tensor in memory.
    CHECK(a(-1, All)(2) == data(3, 2));
    CHECK(a(Range{-2, 4}, Range{1, -1})(1, 2) == data(3, 3));
    CHECK(view(-1, All)(0) == data(2, 1));
}

TEST_CASE("an empty disk view reads and writes nothing", "[disktensor]") {
    using namespace einsums;
    auto const            data = numbered<double>(3, 4);
    DiskTensor<double, 2> a("/emptyview/a", 3, 4);
    a.write(data);
    {
        auto view = a(Range{1, 1}, All);
        CHECK(view.get().size() == 0);
        CHECK(view.dim(1) == 4);
        CHECK(view(All, Range{1, 3}).get().size() == 0);
        auto parent = a(Range{2, 3}, All);
        CHECK(parent(Range{0, 0}, All).get().size() == 0);
        view.set_all(-1.0);
    }
    check_equal(a, data);
}

TEST_CASE("a read-only disk view cannot be written, nor can a view of it", "[disktensor]") {
    using namespace einsums;
    auto const            data = numbered<double>(3, 4);
    DiskTensor<double, 2> a("/readonly/a", 3, 4);
    a.write(data);
    Tensor<double, 1> row("row", 4);
    row.zero();
    double const raw[4] = {0.0, 0.0, 0.0, 0.0};
    {
        auto view = std::as_const(a)(All, All);
        auto part = view(1, All); // the view object itself is not const
        CHECK(view.is_read_only());
        CHECK(part.is_read_only());
        CHECK_THROWS_AS(part = row, AccessDenied);
        CHECK_THROWS_AS(part = raw, AccessDenied);
        CHECK_THROWS_AS(part.zero(), AccessDenied);
        part.get()(2) = -1.0; // changes the buffer, and must not reach the file
    }
    {
        auto view = a(1, All);
        CHECK_FALSE(view.is_read_only());
        view.set_read_only(true);
        CHECK_THROWS_AS(view = row, AccessDenied);
    }
    check_equal(a, data);
}

TEST_CASE("a disk view takes a pointer or a tensor of its own shape", "[disktensor]") {
    using namespace einsums;
    auto                  data = numbered<double>(3, 4);
    DiskTensor<double, 2> a("/pointer/a", 3, 4);
    a.write(data);
    double const raw[4] = {-1.0, -2.0, -3.0, -4.0};
    {
        // Row major, so the two rows of the block follow each other.
        auto view = a(Range{1, 3}, Range{1, 3});
        view      = raw;
        CHECK_THROWS_AS(view = numbered<double>(3, 2), DimensionError);
    }
    data(1, 1) = -1.0;
    data(1, 2) = -2.0;
    data(2, 1) = -3.0;
    data(2, 2) = -4.0;
    check_equal(a, data);
}

// get() keeps what it read, and get_update() reads again.
TEST_CASE("a const disk tensor or view is read and updated", "[disktensor]") {
    using namespace einsums;
    auto const            data = numbered<double>(2, 3);
    DiskTensor<double, 2> writer("/update/a", 2, 3);
    writer.write(data);

    DiskTensor<double, 2> const reader("/update/a", 2, 3);
    auto const                  row         = std::as_const(writer)(1, All);
    auto                        mutable_row = writer(1, All);
    auto const                  unread      = std::as_const(writer)(1, All);
    CHECK(reader.existed());
    CHECK(reader.get()(1, 2) == data(1, 2));
    CHECK(row(2) == data(1, 2));
    CHECK(mutable_row(2) == data(1, 2));

    auto changed  = data;
    changed(1, 2) = 70.0;
    writer.write(changed);
    CHECK(reader.get()(1, 2) == data(1, 2));
    CHECK(row.get()(2) == data(1, 2));
    CHECK(reader.get_update()(1, 2) == 70.0);
    CHECK(row.get_update()(2) == 70.0);
    CHECK(mutable_row.get_update()(2) == 70.0);
    // Nothing was buffered before these.
    CHECK(unread.get_update()(2) == 70.0);
    CHECK(DiskTensor<double, 2>("/update/a", 2, 3).get_update()(1, 2) == 70.0);

    BufferTensor<double, 1> const &as_const_tensor = row;
    BufferTensor<double, 1>       &as_tensor       = mutable_row;
    CHECK(as_const_tensor(2) == 70.0);
    CHECK(as_tensor(2) == 70.0);

    mutable_row.set_name("row");
    CHECK(mutable_row.name() == "row");
}

// These named a tensor of doubles with one axis for the whole of the dimensions, and so never compiled.
TEMPLATE_TEST_CASE("a disk tensor is made like one in memory", "[disktensor]", float, std::complex<double>) {
    using namespace einsums;
    Tensor<TestType, 3> const like(fmt::format("/like/{}", type_name<TestType>()), 2, 3, 4);

    {
        auto made = create_disk_tensor_like(like);
        static_assert(std::is_same_v<decltype(made), DiskTensor<TestType, 3>>);
        CHECK(made.name() == like.name());
        CHECK(made.dims() == like.dims());
        CHECK_FALSE(made.existed());
        CHECK(made.file() == detail::Einsums_Tensor_vars::get_singleton().hdf5_file);
        CHECK(made.strides() == Stride{12, 4, 1});
        CHECK(made.stride(1) == 4);
    }
    auto again = create_disk_tensor_like(detail::Einsums_Tensor_vars::get_singleton().hdf5_file, like);
    static_assert(std::is_same_v<decltype(again), DiskTensor<TestType, 3>>);
    CHECK(again.existed());

    auto sized = create_disk_tensor<TestType>(fmt::format("/sized/{}", type_name<TestType>()), 2, 3);
    static_assert(std::is_same_v<decltype(sized), DiskTensor<TestType, 2>>);
    CHECK(sized.dims() == Dim{2, 3});
    sized.unlink();
    CHECK_FALSE((DiskTensor<TestType, 2>(sized.name(), 5, 6).existed()));
}

TEST_CASE("a disk tensor is renamed", "[disktensor]") {
    using namespace einsums;
    auto const            data = numbered<double>(2, 3);
    DiskTensor<double, 2> a("/rename/before", 2, 3);
    a.write(data);
    a.set_name("/rename/after");
    CHECK(a.name() == "/rename/after");
    DiskTensor<double, 2> moved("/rename/after", 2, 3);
    CHECK(moved.existed());
    check_equal(moved, data);
    CHECK_FALSE((DiskTensor<double, 2>("/rename/before", 4, 4).existed()));
    // The name is taken, and the tensor keeps the one it has.
    CHECK_THROWS_AS(a.set_name("/rename/before"), std::runtime_error);
    CHECK(a.name() == "/rename/after");
}

// A failed write was ignored, so a change to a tensor in a read-only file was lost without a word. Reading one and letting
// go of the buffer is no failure: the write that HDF5 refuses there would have changed nothing.
TEMPLATE_TEST_CASE("a disk tensor reports a change it cannot store", "[disktensor]", double, std::complex<float>) {
    using namespace einsums;
    auto const path = hdf5_scratch_path().string() + ".read-only.h5";
    auto const data = numbered<TestType>(2, 3);
    {
        hid_t const file = H5Fcreate(path.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
        REQUIRE(file != H5I_INVALID_HID);
        {
            DiskTensor<TestType, 2> a(file, "/a", 2, 3);
            a.write(data);
        }
        H5Fclose(file);
    }

    hid_t const file = H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    REQUIRE(file != H5I_INVALID_HID);
    {
        DiskTensor<TestType, 2> a(file, "/a", 2, 3);
        REQUIRE(a.existed());
        check_equal(a, data);
        CHECK_NOTHROW(a.put());
        CHECK_NOTHROW(a.unget());

        a.get()(1, 2) = TestType{50};
        CHECK_THROWS_AS(a.put(), std::runtime_error);
        CHECK_THROWS_AS(a.unget(), std::runtime_error);
        CHECK(a.get()(1, 2) == TestType{50}); // the change is still there to be saved elsewhere
        a.get()(1, 2) = data(1, 2);
        CHECK_NOTHROW(a.unget());

        auto row = a(1, All);
        CHECK(row.get()(2) == data(1, 2));
        CHECK_NOTHROW(row.unget());
        row.set_all(TestType{7});
        CHECK_THROWS_AS(row.put(), std::runtime_error);
        // Destroying it with the change still unsaved logs the loss, as a destructor cannot throw.
    }
    {
        DiskTensor<TestType, 2> a(file, "/a", 2, 3);
        check_equal(a, data);
    }
    H5Fclose(file);
    std::filesystem::remove(path);
}

// Reading through a const tensor leaves nothing to write, so letting go of it keeps what another handle stored meanwhile.
TEST_CASE("a disk tensor that was only read writes nothing back", "[disktensor]") {
    using namespace einsums;
    auto const            data = numbered<double>(2, 3);
    DiskTensor<double, 2> a("/onlyread/a", 2, 3);
    a.write(data);
    DiskTensor<double, 2> other("/onlyread/a", 2, 3);
    CHECK(std::as_const(other).get()(1, 2) == data(1, 2));

    Tensor<double, 2> later = data;
    later(1, 2)             = 50.0;
    a.write(later);
    other.unget();
    check_equal(a, later);
    CHECK(other.get()(1, 2) == 50.0);

    // A buffer handed out for writing is written each time, as the reference outlives the first put.
    auto &buffer = other.get();
    for (double const value : {60.0, 70.0}) {
        buffer(0, 0) = later(0, 0) = value;
        other.put();
        check_equal(a, later);
    }
}
