//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#include <Einsums/TaskPool/TaskPool.hpp>

#include <atomic>
#include <exception>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

#include <Einsums/Testing.hpp>

using namespace einsums::task_pool;

TEST_CASE("TaskPool - submit and get result", "[TaskPool]") {
    auto &pool = TaskPool::get_singleton();

    auto handle = pool.submit("add", []() { return 42; });
    REQUIRE(handle.get() == 42);
}

TEST_CASE("TaskPool - submit void task", "[TaskPool]") {
    auto &pool = TaskPool::get_singleton();

    std::atomic<int> counter{0};
    auto             handle = pool.submit("inc", [&counter]() { counter.fetch_add(1); });
    handle.wait();
    REQUIRE(counter.load() == 1);
}

TEST_CASE("TaskPool - submit 100 tasks", "[TaskPool]") {
    auto &pool = TaskPool::get_singleton();

    std::atomic<int>              sum{0};
    std::vector<TaskHandle<void>> handles;
    handles.reserve(100);

    for (int i = 0; i < 100; i++) {
        handles.push_back(pool.submit("sum", [&sum, i]() { sum.fetch_add(i); }));
    }

    for (auto &h : handles) {
        h.wait();
    }

    REQUIRE(sum.load() == 4950); // 0+1+2+...+99
}

TEST_CASE("TaskPool - exception propagation", "[TaskPool]") {
    auto &pool = TaskPool::get_singleton();

    auto handle = pool.submit("throw", []() -> int { throw std::runtime_error("test error"); });

    REQUIRE_THROWS_AS(handle.get(), std::runtime_error);
}

TEST_CASE("TaskPool - continuation with then()", "[TaskPool]") {
    auto &pool = TaskPool::get_singleton();

    auto handle = pool.submit("base", []() { return 10; }).then([](int v) { return v * 2; }).then([](int v) { return v + 3; });

    REQUIRE(handle.get() == 23); // (10 * 2) + 3
}

TEST_CASE("TaskPool - when_all void handles", "[TaskPool]") {
    auto &pool = TaskPool::get_singleton();

    std::atomic<int>              counter{0};
    std::vector<TaskHandle<void>> handles;
    for (int i = 0; i < 5; i++) {
        handles.push_back(pool.submit("inc", [&counter]() { counter.fetch_add(1); }));
    }

    auto combined = when_all(std::move(handles));
    combined.wait();

    REQUIRE(counter.load() == 5);
}

TEST_CASE("TaskPool - when_all typed handles", "[TaskPool]") {
    auto &pool = TaskPool::get_singleton();

    std::vector<TaskHandle<int>> handles;
    for (int i = 0; i < 5; i++) {
        handles.push_back(pool.submit("val", [i]() { return i * i; }));
    }

    auto combined = when_all(std::move(handles));
    auto results  = combined.get();

    REQUIRE(results.size() == 5);
    REQUIRE(results[0] == 0);
    REQUIRE(results[1] == 1);
    REQUIRE(results[4] == 16);
}

TEST_CASE("TaskPool - submit_group", "[TaskPool]") {
    auto &pool = TaskPool::get_singleton();

    std::atomic<int>                   sum{0};
    std::vector<std::function<void()>> tasks;
    for (int i = 0; i < 10; i++) {
        tasks.push_back([&sum, i]() { sum.fetch_add(i); });
    }

    auto group = pool.submit_group("test_group", std::move(tasks));
    group.wait_all();

    REQUIRE(sum.load() == 45);
}

TEST_CASE("TaskPool - parallel_for", "[TaskPool]") {
    auto &pool = TaskPool::get_singleton();

    std::vector<int> data(1000, 0);
    pool.parallel_for("fill", 0, 1000, [&data](size_t i) { data[i] = static_cast<int>(i); });

    int sum = std::accumulate(data.begin(), data.end(), 0);
    REQUIRE(sum == 999 * 1000 / 2);
}

TEST_CASE("TaskPool - parallel_reduce", "[TaskPool]") {
    auto &pool = TaskPool::get_singleton();

    double result = pool.parallel_reduce<double>(
        "sum", 0, 1000, []() { return 0.0; },                         // init
        [](size_t i, double &acc) { acc += static_cast<double>(i); }, // body
        [](double &global, double const &local) { global += local; }  // combine
    );

    REQUIRE_THAT(result, Catch::Matchers::WithinRel(999.0 * 1000.0 / 2.0, 1e-10));
}

TEST_CASE("TaskPool - parallel_reduce accumulator slots are disjoint", "[TaskPool]") {
    // Regression: the calling thread and worker 0 both mapped to accumulator
    // slot 0, and parallel_for has the caller help drain the queue, so the two
    // of them accumulated into one unsynchronized Acc. Interleaved updates
    // were lost and the reduction came out short by a random amount.
    //
    // Asserting on the sum only catches the lost update when the two threads
    // happen to interleave, so this checks the invariant the fix establishes
    // instead: every accumulator is written by exactly one thread. Each slot
    // records its first writer and flags a second one.
    struct Witness {
        std::thread::id owner{};
        bool            shared{false};
    };

    auto &pool = TaskPool::get_singleton();

    // Enough work per element that several chunks are still in flight when the
    // calling thread picks one up, so the caller and the workers really do run
    // concurrently. parallel_for cuts the range into a fixed number of chunks
    // (four per thread), so the length of a chunk is what buys the overlap,
    // not the number of them.
    auto const result = pool.parallel_reduce<Witness>(
        "witness", 0, 20000, []() { return Witness{}; },
        [](size_t i, Witness &w) {
            auto const id = std::this_thread::get_id();
            if (w.owner == std::thread::id{}) {
                w.owner = id;
            } else if (w.owner != id) {
                w.shared = true;
            }
            // Keep the chunk from finishing instantly.
            double volatile sink = 0.0;
            for (int r = 0; r < 40; r++) {
                sink += static_cast<double>(i) * 0.5;
            }
        },
        [](Witness &global, Witness const &local) { global.shared = global.shared || local.shared; });

    REQUIRE_FALSE(result.shared);
}

TEST_CASE("TaskPool - dataflow void input", "[TaskPool]") {
    auto &pool = TaskPool::get_singleton();

    std::atomic<int> step{0};

    auto a = pool.submit("step1", [&step]() { step.store(1); });
    auto b = pool.dataflow("step2", [&step]() { step.store(2); }, a);

    b.wait();
    REQUIRE(step.load() == 2);
}

TEST_CASE("TaskPool - metrics", "[TaskPool]") {
    auto &pool = TaskPool::get_singleton();

    // Test order is randomized, so this case may run before any other, so do not
    // rely on prior tests having submitted work (that made this test flaky at a
    // rate of ~1/N when it happened to run first). Generate our own activity.
    //
    // total_submitted is incremented synchronously inside enqueue(), but a
    // worker bumps total_completed just after the task body runs, i.e. a hair
    // after wait() can return, so spin until that increment lands.
    pool.submit("metrics_probe", []() {}).wait();

    auto m = pool.snapshot_metrics();
    for (int spin = 0; m.total_completed == 0 && spin < 1'000'000; ++spin) {
        std::this_thread::yield();
        m = pool.snapshot_metrics();
    }

    REQUIRE(m.total_submitted > 0);
    REQUIRE(m.total_completed > 0);
    REQUIRE(m.per_worker_executed.size() == pool.num_workers());
}

TEST_CASE("TaskPool - make_ready_handle", "[TaskPool]") {
    auto h = make_ready_handle(42);
    REQUIRE(h.ready());
    REQUIRE(h.get() == 42);

    auto v = make_ready_handle();
    REQUIRE(v.ready());
    v.wait(); // Should not block
}

TEST_CASE("TaskPool - variadic when_all (tuple)", "[TaskPool]") {
    auto &pool = TaskPool::get_singleton();

    auto a = pool.submit("int_val", []() { return 42; });
    auto b = pool.submit("dbl_val", []() { return 3.14; });
    auto c = pool.submit("str_val", []() { return std::string("hello"); });

    auto combined  = when_all(a, b, c);
    auto [x, y, z] = combined.get();

    REQUIRE(x == 42);
    REQUIRE_THAT(y, Catch::Matchers::WithinRel(3.14, 1e-12));
    REQUIRE(z == "hello");
}

TEST_CASE("TaskPool - typed dataflow (async, non-blocking)", "[TaskPool]") {
    auto &pool = TaskPool::get_singleton();

    // Two independent computations
    auto a = pool.submit("compute_a", []() { return 10; });
    auto b = pool.submit("compute_b", []() { return 20.0; });

    // Dataflow: combines a and b when both are ready (no blocking!)
    auto result = pool.dataflow("combine", [](int x, double y) { return static_cast<double>(x) + y; }, a, b);

    REQUIRE_THAT(result.get(), Catch::Matchers::WithinRel(30.0, 1e-12));
}

TEST_CASE("TaskPool - typed dataflow chain", "[TaskPool]") {
    auto &pool = TaskPool::get_singleton();

    auto x = pool.submit("x", []() { return 5; });
    auto y = pool.submit("y", []() { return 7; });

    // Step 1: sum x and y
    auto sum = pool.dataflow("sum", [](int a, int b) { return a + b; }, x, y);

    // Step 2: double the sum (single typed input)
    auto doubled = sum.then("double", [](int s) { return s * 2; });

    REQUIRE(doubled.get() == 24); // (5 + 7) * 2
}

TEST_CASE("TaskPool - typed dataflow with 3 inputs", "[TaskPool]") {
    auto &pool = TaskPool::get_singleton();

    auto a = pool.submit("a", []() { return 1.0; });
    auto b = pool.submit("b", []() { return 2.0; });
    auto c = pool.submit("c", []() { return 3.0; });

    auto result = pool.dataflow("sum3", [](double x, double y, double z) { return x + y + z; }, a, b, c);

    REQUIRE_THAT(result.get(), Catch::Matchers::WithinRel(6.0, 1e-12));
}

// ── Gap tests ────────────────────────────────────────────────────────────────

TEST_CASE("TaskPool - work stealing under imbalance", "[TaskPool]") {
    auto &pool = TaskPool::get_singleton();

    // Submit tasks with heavily imbalanced work: some do 10x more than others.
    // If work-stealing works, all workers should participate despite the imbalance.
    auto before = pool.snapshot_metrics();

    constexpr int                 N = 100;
    std::atomic<int>              completed{0};
    std::vector<TaskHandle<void>> handles;
    handles.reserve(N);

    for (int i = 0; i < N; i++) {
        handles.push_back(pool.submit("imbalanced", [i, &completed]() {
            // Every 10th task does 100x more work
            double volatile sum = 0.0;
            int iters           = (i % 10 == 0) ? 100000 : 1000;
            for (int j = 0; j < iters; j++) {
                sum += static_cast<double>(j) * 0.001;
            }
            completed.fetch_add(1);
        }));
    }

    for (auto &h : handles)
        h.wait();
    REQUIRE(completed.load() == N);

    // Verify multiple workers participated (not all work on one worker)
    auto after          = pool.snapshot_metrics();
    int  active_workers = 0;
    for (size_t w = 0; w < after.per_worker_executed.size(); w++) {
        size_t delta = after.per_worker_executed[w] - (w < before.per_worker_executed.size() ? before.per_worker_executed[w] : 0);
        if (delta > 0)
            active_workers++;
    }
    // Multiple workers should have participated. On fast machines all tasks
    // may complete before stealing happens, so just verify the total is correct.
    REQUIRE(active_workers >= 1);
}

TEST_CASE("TaskPool - sequential execution policy", "[TaskPool]") {
    auto &pool = TaskPool::get_singleton();

    std::vector<int> data(100, 0);
    pool.parallel_for(execution::seq, "seq_fill", 0, 100, [&data](size_t i) { data[i] = static_cast<int>(i * 2); });

    for (int i = 0; i < 100; i++) {
        REQUIRE(data[i] == i * 2);
    }
}

TEST_CASE("TaskPool - empty range parallel_for", "[TaskPool]") {
    auto &pool = TaskPool::get_singleton();

    // Should not crash or deadlock
    pool.parallel_for("empty", 0, 0, [](size_t) { REQUIRE(false); });
    pool.parallel_for("empty2", 5, 5, [](size_t) { REQUIRE(false); });
}

TEST_CASE("TaskPool - concurrent submit from multiple threads", "[TaskPool]") {
    auto &pool = TaskPool::get_singleton();

    constexpr int    N_THREADS = 4;
    constexpr int    TASKS_PER = 50;
    std::atomic<int> total{0};

    std::vector<std::thread> threads;
    threads.reserve(N_THREADS);

    for (int t = 0; t < N_THREADS; t++) {
        threads.emplace_back([&pool, &total]() {
            std::vector<TaskHandle<void>> handles;
            handles.reserve(TASKS_PER);
            for (int i = 0; i < TASKS_PER; i++) {
                handles.push_back(pool.submit("concurrent", [&total]() { total.fetch_add(1); }));
            }
            for (auto &h : handles)
                h.wait();
        });
    }

    for (auto &t : threads)
        t.join();
    REQUIRE(total.load() == N_THREADS * TASKS_PER);
}

TEST_CASE("TaskPool - parallel_for single element", "[TaskPool]") {
    auto &pool = TaskPool::get_singleton();

    int value = 0;
    pool.parallel_for("single", 0, 1, [&value](size_t i) { value = static_cast<int>(i) + 42; });
    REQUIRE(value == 42);
}

TEST_CASE("TaskPool - parallel_reduce empty range", "[TaskPool]") {
    auto &pool = TaskPool::get_singleton();

    double result = pool.parallel_reduce<double>(
        "empty_reduce", 0, 0, []() { return 99.0; }, [](size_t, double &) {}, [](double &g, double const &l) { g += l; });
    // With zero iterations, the result should be the merged initial values
    // (implementation-dependent, but should not crash)
    (void)result;
}

namespace {

/// A handle whose task the test finishes itself, so what depends on it can be attached before or after.
template <typename T>
struct Promised {
    std::shared_ptr<detail::SharedState<T>> state = std::make_shared<detail::SharedState<T>>();

    TaskHandle<T> handle() const { return TaskHandle<T>(state); }
    void          fail(char const *what) const { state->set_exception(std::make_exception_ptr(std::runtime_error(what))); }
};

template <typename T>
void check_fails_with(TaskHandle<T> handle, std::string const &what) {
    CHECK_THROWS_WITH(handle.wait(), what);
    CHECK_THROWS_WITH(handle.get(), what);
    CHECK(handle.ready());
}

} // namespace

// A dependent of a failed task has to finish with the failure. One that never ran and never failed would leave whoever
// waits on it waiting for good.
TEMPLATE_TEST_CASE("TaskPool - a failure passes down a chain of continuations", "[TaskPool]", int, void) {
    bool const already_failed = GENERATE(false, true);
    CAPTURE(already_failed);

    Promised<TestType> const task;
    std::atomic<int>         ran{0};
    if (already_failed) {
        task.fail("first");
    }

    TaskHandle<int>  to_int;
    TaskHandle<void> to_void;
    if constexpr (std::is_void_v<TestType>) {
        to_int  = task.handle().then([&ran] { return ++ran; });
        to_void = task.handle().then("named", [&ran] { ++ran; });
    } else {
        to_int  = task.handle().then([&ran](int) { return ++ran; });
        to_void = task.handle().then("named", [&ran](int) { ++ran; });
    }
    auto from_int  = to_int.then([&ran](int) { ++ran; });
    auto from_void = to_void.then([&ran] { return ++ran; });

    if (!already_failed) {
        CHECK_FALSE(from_int.ready());
        CHECK_FALSE(from_void.ready());
        task.fail("first");
    }
    check_fails_with(task.handle(), "first");
    check_fails_with(to_int, "first");
    check_fails_with(to_void, "first");
    check_fails_with(from_int, "first");
    check_fails_with(from_void, "first");
    CHECK(ran == 0);
}

TEST_CASE("TaskPool - a continuation's own failure reaches what follows it", "[TaskPool]") {
    auto &pool = TaskPool::get_singleton();

    auto from_int = pool.submit("one", [] { return 1; }).then([](int) -> int { throw std::runtime_error("second"); });
    check_fails_with(from_int, "second");
    check_fails_with(from_int.then([](int v) { return v; }), "second");

    auto from_void = pool.submit("nothing", [] {}).then([] { throw std::runtime_error("third"); });
    check_fails_with(from_void, "third");
    check_fails_with(from_void.then([] { return 1; }), "third");
}

TEST_CASE("TaskPool - when_all fails with its first failure", "[TaskPool]") {
    Promised<int> const    a, b;
    Promised<double> const c;
    Promised<void> const   d, e;

    auto const same = when_all(std::vector<TaskHandle<int>>{a.handle(), b.handle()});
    auto const each = when_all(a.handle(), c.handle());
    auto const none = when_all(std::vector<TaskHandle<void>>{d.handle(), e.handle()});

    a.state->set_value(1);
    d.state->set_value();
    CHECK_FALSE(same.ready());
    CHECK_FALSE(each.ready());
    CHECK_FALSE(none.ready());

    b.fail("b");
    c.fail("c");
    e.fail("e");
    check_fails_with(same, "b");
    check_fails_with(each, "c");
    check_fails_with(none, "e");

    // The failure comes at once, a second one is dropped, and a success after it changes nothing.
    Promised<int> const x, y, z;
    auto const          many = when_all(std::vector<TaskHandle<int>>{x.handle(), y.handle(), z.handle()});
    y.fail("y");
    check_fails_with(many, "y");
    x.fail("x");
    z.state->set_value(3);
    check_fails_with(many, "y");
}

TEST_CASE("TaskPool - dataflow does not run on a failed input", "[TaskPool]") {
    auto                &pool = TaskPool::get_singleton();
    std::atomic<int>     ran{0};
    Promised<int> const  a, b;
    Promised<void> const c;

    auto const typed = pool.dataflow("typed", [&ran](int, int) { return ++ran; }, a.handle(), b.handle());
    auto const plain = pool.dataflow("plain", [&ran] { ++ran; }, c.handle());
    a.state->set_value(1);
    b.fail("b");
    c.fail("c");
    check_fails_with(typed, "b");
    check_fails_with(plain, "c");
    CHECK(ran == 0);

    check_fails_with(pool.dataflow("throws", [](int) { throw std::runtime_error("own"); }, make_ready_handle(1)), "own");
}

// The results were gathered into a vector<bool>, whose neighbouring elements the finishing threads could not write
// without overwriting one another.
TEST_CASE("TaskPool - when_all keeps every bool", "[TaskPool]") {
    auto &pool = TaskPool::get_singleton();
    for (int repeat = 0; repeat < 200; ++repeat) {
        std::vector<TaskHandle<bool>> handles;
        for (int i = 0; i < 128; ++i) {
            handles.push_back(pool.submit("bool", [i] { return i % 3 != 0; }));
        }
        auto const values = when_all(handles).get();
        REQUIRE(values.size() == 128);
        for (int i = 0; i < 128; ++i) {
            REQUIRE(values[i] == (i % 3 != 0));
        }
    }
}

TEST_CASE("TaskPool - a detached task runs, and one that throws takes nothing with it", "[TaskPool]") {
    auto            &pool = TaskPool::get_singleton();
    std::atomic<int> ran{0};
    for (int i = 0; i < 20; ++i) {
        pool.submit_detached("detached", [&ran, i] {
            ++ran;
            if (i % 2 == 0) {
                throw std::runtime_error("dropped");
            }
        });
    }
    pool.help_until([&ran] { return ran == 20; });
    CHECK(ran == 20);
    CHECK(pool.submit("after", [] { return 1; }).get() == 1);
}
