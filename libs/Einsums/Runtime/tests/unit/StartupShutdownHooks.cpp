//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#include <Einsums/Errors/Error.hpp>
#include <Einsums/Runtime/Runtime.hpp>
#include <Einsums/Runtime/ShutdownFunction.hpp>
#include <Einsums/Runtime/StartupFunction.hpp>

#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

#include <Einsums/Testing.hpp>

namespace {

using Log = std::vector<std::string>;

// Leaked, so that it outlives both the runtime and the exit handler that reads it.
Log &order() {
    static auto *log = new Log;
    return *log;
}

auto note(std::string what) {
    return [what = std::move(what)] { order().push_back(what); };
}

// Before main there is no runtime yet, and what is registered waits for one. Each pair is registered in the opposite
// order to the one it has to run in.
[[maybe_unused]] bool const registered_before_main = [] {
    einsums::register_startup_function(note("startup"));
    einsums::register_pre_startup_function(note("pre-startup"));
    einsums::register_shutdown_function([] {
        try {
            einsums::register_pre_shutdown_function(note("too late"));
        } catch (einsums::InvalidRuntimeState const &) {
            order().push_back("refused: pre-shutdown, from a shutdown function");
        }
        order().push_back("shutdown, from before main");
    });
    einsums::register_pre_shutdown_function(note("pre-shutdown, from before main"));
    return true;
}();

// The shutdown functions run after the last test case, when nothing can report a failed check. This exit handler
// compares what ran by then, and fails the process.
void check_shutdown_order() {
    Log const expected{"pre-shutdown, from before main",
                       "pre-shutdown, from the test",
                       "pre-shutdown, from a pre-shutdown function",
                       "refused: pre-shutdown, from a shutdown function",
                       "shutdown, from before main",
                       "shutdown, from the test"};
    if (order() == expected) {
        return;
    }
    std::fputs("the shutdown functions ran in the wrong order:\n", stderr);
    for (auto const &entry : order()) {
        std::fprintf(stderr, "  %s\n", entry.c_str());
    }
    std::fflush(stderr);
    std::_Exit(EXIT_FAILURE);
}

} // namespace

TEST_CASE("Startup and shutdown functions run in their phase", "[runtime]") {
    using namespace einsums;

    REQUIRE(order() == Log{"pre-startup", "startup"});

    // Both startup phases are over.
    CHECK_THROWS_AS(register_pre_startup_function(note("too late")), InvalidRuntimeState);
    CHECK_THROWS_AS(register_startup_function(note("too late")), InvalidRuntimeState);

    order().clear();
    REQUIRE(std::atexit(check_shutdown_order) == 0);

    // A shutdown function registered while the program runs used to be put among the pre-shutdown ones, so this one ran
    // before the pre-shutdown function registered after it.
    register_shutdown_function(note("shutdown, from the test"));
    register_pre_shutdown_function([] {
        order().push_back("pre-shutdown, from the test");
        register_pre_shutdown_function(note("pre-shutdown, from a pre-shutdown function"));
    });
}
