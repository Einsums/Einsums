//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#include <Einsums/BufferAllocator/BufferAllocator.hpp>
#include <Einsums/BufferAllocator/ModuleVars.hpp>
#include <Einsums/BufferAllocator/Options.hpp>

#include <atomic>
#include <latch>
#include <thread>
#include <vector>

#include <Einsums/Testing.hpp>

TEMPLATE_TEST_CASE("Allocations", "[memory]", double, void, std::complex<double>) {
    using namespace einsums;

    config::set(option::BufferSize, std::string("32MB")); // A reasonable number of bytes.

    SECTION("Big allocations") {
        BufferAllocator<TestType> alloc;

        auto *ptr = alloc.allocate(0);

        REQUIRE(ptr == nullptr);

        REQUIRE_NOTHROW(ptr = alloc.allocate(1));

        REQUIRE(ptr != nullptr);

        REQUIRE_NOTHROW(alloc.deallocate(ptr, 1));

        REQUIRE_NOTHROW(ptr = alloc.allocate(101));

        REQUIRE(ptr != nullptr);

        REQUIRE_NOTHROW(alloc.deallocate(ptr, 101));

        // Try to allocate some absurd amount of memory.
        REQUIRE_THROWS(ptr = alloc.allocate(4194304000000 / alloc.type_size + 1));
    }

    SECTION("Small allocations") {
        auto const hold_str = config::get(option::BufferSize);

        config::set(option::BufferSize, std::string("1024")); // Some small number of bytes.

        BufferAllocator<TestType> alloc;

        auto *ptr = alloc.allocate(0);

        REQUIRE(ptr == nullptr);

        REQUIRE_NOTHROW(ptr = alloc.allocate(1));

        REQUIRE(ptr != nullptr);

        REQUIRE_NOTHROW(alloc.deallocate(ptr, 1));

        REQUIRE_THROWS(ptr = alloc.allocate(1025));

        config::set(option::BufferSize, hold_str);
    }
}

TEMPLATE_TEST_CASE("Vector", "[memory]", int, double, std::complex<double>) {
    using namespace einsums;

    auto const hold_str = config::get(option::BufferSize);

    config::set(option::BufferSize, std::string("1024")); // Some small number of bytes.

    // First, check for the new value of the buffer size.
    auto &vars = detail::Einsums_BufferAllocator_vars::get_singleton();
    REQUIRE(vars.get_max_size() == 1024);

    size_t start_size = vars.get_available();

    // Allocate stuff.
    std::vector<TestType, BufferAllocator<TestType>> vec1;

    REQUIRE_NOTHROW(vec1.resize(1));
    REQUIRE(vec1.size() == 1);
    REQUIRE(vars.get_available() == start_size - 1 * sizeof(TestType));
    REQUIRE_NOTHROW(vec1.at(0) = TestType{0});
    REQUIRE(vec1[0] == TestType{0});

    REQUIRE_NOTHROW(vec1.resize(20));
    REQUIRE(vec1.size() == 20);
    REQUIRE(vars.get_available() == start_size - 20 * sizeof(TestType));
    REQUIRE_NOTHROW(vec1.at(19) = TestType{0});
    REQUIRE(vec1[19] == TestType{0});

    vec1.clear();
    vec1.shrink_to_fit();

    REQUIRE(vars.get_available() == start_size);

    REQUIRE_THROWS(vec1.resize(start_size / sizeof(int) + 1));
}

// The count is updated without a lock, so the check against the limit and the addition have to be one
// step, and no update may be lost.
TEST_CASE("Byte count under concurrent requests", "[memory]") {
    using namespace einsums;

    auto        &vars     = detail::Einsums_BufferAllocator_vars::get_singleton();
    size_t const hold_max = vars.get_max_size();
    size_t const in_use   = hold_max - vars.get_available();

    constexpr int    threads = 8;
    constexpr size_t block   = 64;
    constexpr size_t each    = 20000; // long enough that the threads overlap
    constexpr size_t blocks  = threads * each;
    vars.set_max_size(in_use + block * blocks);

    auto const on_all_threads = [&](auto const &work) {
        std::latch               start(threads);
        std::vector<std::thread> pool;
        for (int t = 0; t < threads; ++t) {
            pool.emplace_back([&] {
                start.arrive_and_wait();
                work();
            });
        }
        for (auto &thread : pool) {
            thread.join();
        }
    };

    // Several rounds: a lost update needs two threads to collide, which one round can miss.
    for (int round = 0; round < 10; ++round) {
        INFO("round " << round);
        // Each thread asks for one more than its share, so as many requests are refused as there are threads.
        std::atomic<size_t> granted{0};
        on_all_threads([&] {
            size_t mine = 0;
            for (size_t i = 0; i < each + 1; ++i) {
                mine += vars.request_bytes(block) ? 1 : 0;
            }
            granted += mine;
        });
        CHECK(granted == blocks);
        CHECK(vars.get_available() == 0);

        on_all_threads([&] {
            for (size_t i = 0; i < each; ++i) {
                vars.release_bytes(block);
            }
        });
        CHECK(vars.get_available() == block * blocks);
    }

    // A request so large that adding it to the bytes in use wraps around is refused.
    REQUIRE(vars.request_bytes(block));
    CHECK_FALSE(vars.request_bytes(static_cast<size_t>(-1)));
    vars.release_bytes(block);

    // Releasing more than is in use leaves the count at zero, not wrapped around.
    vars.release_bytes(in_use + block);
    CHECK(vars.get_available() == vars.get_max_size());
    REQUIRE(vars.request_bytes(in_use));

    vars.set_max_size(hold_max);
}
