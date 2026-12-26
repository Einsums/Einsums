//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

/// @file StartOverloads.cpp
/// @brief Every way to start the runtime, one after another in one process.
///
/// The Catch2 main starts the runtime itself, so this has its own main: each check needs the runtime stopped.

#include <Einsums/Runtime.hpp>

#include <cstdio>
#include <functional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using Args = std::vector<std::string>;

int failures = 0;

void check(bool ok, char const *what, int line) {
    if (!ok) {
        std::fprintf(stderr, "StartOverloads.cpp:%d: %s\n", line, what);
        ++failures;
    }
}
#define CHECK_TRUE(...) check(static_cast<bool>(__VA_ARGS__), #__VA_ARGS__, __LINE__)

/// What the entry point was given, and whether the runtime was running then.
struct Seen {
    int  calls{0};
    bool running{false};
    Args args;

    int record(Args given) {
        ++calls;
        running = einsums::is_running();
        args    = std::move(given);
        return 7;
    }
};

template <typename Char>
Args collect(int argc, Char argv) {
    return Args(argv, argv + argc);
}

/// Run @p start, which blocks: the entry point's result comes back and the runtime is stopped again.
template <typename Start>
void check_start(Args const &expected, int line, Start const &start) {
    Seen      seen;
    int const result = start(seen);
    check(result == 7, "start returns what the entry point returned", line);
    check(seen.calls == 1, "the entry point ran once", line);
    check(seen.running, "the runtime was running in the entry point", line);
    check(seen.args == expected, "the entry point got the arguments", line);
    check(!einsums::is_running(), "start stopped the runtime", line);
}

/// Run @p initialize, which leaves the runtime running until finalize.
template <typename Initialize>
void check_initialize(int calls, Args const &expected, int line, Initialize const &initialize) {
    Seen seen;
    initialize(seen);
    check(seen.calls == calls, "the entry point ran as often as it should", line);
    check(seen.args == expected, "the entry point got the arguments", line);
    check(einsums::is_running(), "initialize left the runtime running", line);
    check(einsums::finalize() == 0, "finalize succeeded", line);
    check(!einsums::is_running(), "finalize stopped the runtime", line);
}

void start_overloads(Args args, int argc, char **argv) {
    char const *const *const_argv = argv;
    Args const         none;

    check_start(none, __LINE__, [&](Seen &s) { return einsums::start([&] { return s.record({}); }, args); });
    check_start(args, __LINE__, [&](Seen &s) { return einsums::start([&](int c, char **v) { return s.record(collect(c, v)); }, args); });
    check_start(args, __LINE__, [&](Seen &s) {
        return einsums::start([&](int c, char const *const *v) { return s.record(collect(c, v)); }, std::as_const(args));
    });
    check_start(args, __LINE__, [&](Seen &s) { return einsums::start([&](Args &a) { return s.record(a); }, args); });
    check_start(args, __LINE__, [&](Seen &s) { return einsums::start([&](Args const &a) { return s.record(a); }, std::as_const(args)); });

    check_start(none, __LINE__, [&](Seen &s) { return einsums::start([&] { return s.record({}); }, argc, argv); });
    check_start(args, __LINE__,
                [&](Seen &s) { return einsums::start([&](int c, char **v) { return s.record(collect(c, v)); }, argc, argv); });
    check_start(args, __LINE__, [&](Seen &s) {
        return einsums::start([&](int c, char const *const *v) { return s.record(collect(c, v)); }, argc, const_argv);
    });
    check_start(args, __LINE__, [&](Seen &s) { return einsums::start([&](Args &a) { return s.record(a); }, argc, argv); });

    // The same through std::function, which picks the overloads that are not templates.
    check_start(args, __LINE__, [&](Seen &s) {
        std::function<int(int, char **)> const f = [&](int c, char **v) { return s.record(collect(c, v)); };
        return einsums::start(f, argc, argv);
    });
    check_start(args, __LINE__, [&](Seen &s) {
        std::function<int(int, char const *const *)> const f = [&](int c, char const *const *v) { return s.record(collect(c, v)); };
        return einsums::start(f, argc, const_argv);
    });

    // No entry point, and no arguments.
    CHECK_TRUE(einsums::start(nullptr, args) == 0);
    CHECK_TRUE(!einsums::is_running());
    check_start(none, __LINE__, [&](Seen &s) { return einsums::start([&] { return s.record({}); }, none); });
}

void initialize_overloads(Args args, int argc, char **argv) {
    char const *const *const_argv = argv;
    Args const         none;

    check_initialize(1, none, __LINE__, [&](Seen &s) { einsums::initialize([&] { return s.record({}); }, args); });
    check_initialize(1, args, __LINE__,
                     [&](Seen &s) { einsums::initialize([&](int c, char **v) { return s.record(collect(c, v)); }, args); });
    check_initialize(1, args, __LINE__, [&](Seen &s) {
        einsums::initialize([&](int c, char const *const *v) { return s.record(collect(c, v)); }, std::as_const(args));
    });
    check_initialize(1, args, __LINE__,
                     [&](Seen &s) { einsums::initialize([&](int c, char **v) { return s.record(collect(c, v)); }, argc, argv); });
    check_initialize(1, args, __LINE__, [&](Seen &s) {
        einsums::initialize([&](int c, char const *const *v) { return s.record(collect(c, v)); }, argc, const_argv);
    });
    check_initialize(1, args, __LINE__, [&](Seen &s) {
        std::function<int(int, char **)> const f = [&](int c, char **v) { return s.record(collect(c, v)); };
        einsums::initialize(f, argc, argv);
    });
    check_initialize(1, args, __LINE__, [&](Seen &s) {
        std::function<int(int, char const *const *)> const f = [&](int c, char const *const *v) { return s.record(collect(c, v)); };
        einsums::initialize(f, argc, const_argv);
    });
    check_initialize(0, none, __LINE__, [&](Seen &) { einsums::initialize(args); });
    check_initialize(0, none, __LINE__, [&](Seen &) { einsums::initialize(nullptr, args); });
    check_initialize(0, none, __LINE__, [&](Seen &) { einsums::initialize(argc, argv); });
    check_initialize(0, none, __LINE__, [&](Seen &) { einsums::initialize(nullptr, argc, const_argv); });
    check_initialize(0, none, __LINE__, [&](Seen &) { einsums::initialize(0, nullptr); });
}

/// An exception from the entry point leaves the runtime stopped, and able to start again.
void entry_point_throws(Args const &args) {
    bool caught = false;
    try {
        einsums::start(std::function<int()>([]() -> int { throw std::runtime_error("from the entry point"); }), args);
    } catch (std::runtime_error const &) {
        caught = true;
    }
    CHECK_TRUE(caught);
    CHECK_TRUE(!einsums::is_running());
    CHECK_TRUE(einsums::start([] { return 3; }, args) == 3);
}

void hooks_from_the_parameters(Args const &args) {
    Args                log;
    einsums::InitParams params;
    params.startup  = [&] { log.push_back("startup"); };
    params.shutdown = [&] { log.push_back("shutdown"); };
    CHECK_TRUE(einsums::start(
                   [&] {
                       log.push_back("entry point");
                       return 0;
                   },
                   args, params) == 0);
    CHECK_TRUE(log == Args{"startup", "entry point", "shutdown"});
}

} // namespace

int main(int argc, char **argv) {
    Args const args(argv, argv + argc);

    start_overloads(args, argc, argv);
    initialize_overloads(args, argc, argv);
    entry_point_throws(args);
    hooks_from_the_parameters(args);

    // Finalizing with nothing running is allowed.
    CHECK_TRUE(einsums::finalize() == 0);

    if (failures == 0) {
        std::puts("All overloads passed");
    }
    return failures == 0 ? 0 : 1;
}
