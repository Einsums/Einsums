//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#include <Einsums/Tensor/DiskTensor.hpp>
#include <Einsums/Tensor/InitModule.hpp>
#include <Einsums/Tensor/ModuleVars.hpp>
#include <Einsums/Tensor/Options.hpp>
#include <Einsums/TensorUtilities/CreateRandomTensor.hpp>

#include <H5Tpublic.h>
#include <algorithm>
#include <filesystem>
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
