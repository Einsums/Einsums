//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#include <Einsums/Config.hpp>

#include <Einsums/Runtime/Runtime.hpp>

#include <Einsums/Testing.hpp>

#if !defined(EINSUMS_WINDOWS)
#    include <array>
#    include <cerrno>
#    include <csignal>
#    include <cstdint>
#    include <string>
#    include <sys/wait.h>
#    include <unistd.h>
#    if defined(__APPLE__)
#        include <sys/sysctl.h>
#    endif

/// A consumer that stops reading early is ordinary use, not a crash.
///
/// SIGPIPE used to be installed on the same handler as SIGSEGV. That handler
/// symbolizes a backtrace, and the write that raised the signal was inside
/// stdio holding the lock the symbolizer then waited for, so any Einsums
/// program piped into `head` hung forever rather than ending: no output, no
/// diagnostic, and immune to SIGTERM.
EINSUMS_TEST_CASE("SIGPIPE is ignored rather than handled", "[runtime][signals]") {
    struct sigaction current{};
    REQUIRE(sigaction(SIGPIPE, nullptr, &current) == 0);
    CHECK(current.sa_handler == SIG_IGN);
}

/// The behavior the disposition buys, and the half that would have caught the
/// original bug: on the old code this case did not fail, it took down the test
/// binary through the fatal handler.
EINSUMS_TEST_CASE("a write to a pipe with no reader returns EPIPE", "[runtime][signals]") {
    std::array<int, 2> fds{-1, -1};
    REQUIRE(pipe(fds.data()) == 0);

    // The consumer goes away, as `head` does once it has its lines.
    REQUIRE(close(fds[0]) == 0);

    errno              = 0;
    auto const written = write(fds[1], "x", 1);

    CHECK(written == -1);
    CHECK(errno == EPIPE);

    close(fds[1]);
}

#    if defined(__APPLE__) && defined(__aarch64__)
/// macOS enters a handler in SME streaming mode when the fault happened in it, as one inside an
/// Accelerate kernel does. NEON is illegal there, so the handler raised a second signal on its own
/// thread and waited forever for itself, having said nothing about the first.
EINSUMS_TEST_CASE("a fault in SME streaming mode is reported and ends the process", "[runtime][signals]") {
    int         has_sme = 0;
    std::size_t size    = sizeof(has_sme);
    if (sysctlbyname("hw.optional.arm.FEAT_SME", &has_sme, &size, nullptr, 0) != 0 || has_sme == 0) {
        SKIP("this processor has no SME");
    }

    std::array<int, 2> fds{-1, -1};
    REQUIRE(pipe(fds.data()) == 0);
    pid_t const child = fork();
    REQUIRE(child >= 0);
    if (child == 0) {
        dup2(fds[1], STDERR_FILENO);
        close(fds[0]);
        signal(SIGABRT, SIG_DFL); // the handler ends in abort, which the test framework would report
        einsums::detail::set_signal_handlers();
        // smstart sm, then a load from address zero.
        asm volatile(".inst 0xd503437f\n"
                     "mov x10, #0\n"
                     "ldr x11, [x10]\n" ::
                         : "x10", "x11", "memory");
        _exit(0);
    }
    close(fds[1]);

    // Bounded, so that a handler waiting for itself fails this test instead of hanging it.
    int   status = 0;
    pid_t done   = 0;
    for (int tenths = 0; tenths < 300 && done == 0; ++tenths) {
        done = waitpid(child, &status, WNOHANG);
        if (done == 0) {
            usleep(100000);
        }
    }
    if (done == 0) {
        kill(child, SIGKILL);
        waitpid(child, &status, 0);
    }
    std::string           report;
    std::array<char, 512> chunk{};
    for (ssize_t n = 0; (n = read(fds[0], chunk.data(), chunk.size())) > 0;) {
        report.append(chunk.data(), static_cast<std::size_t>(n));
    }
    close(fds[0]);

    CHECK(done == child);
    CHECK(report.find("SIGSEGV") != std::string::npos);
}
#    endif

#else

EINSUMS_TEST_CASE("SIGPIPE has no Windows equivalent", "[runtime][signals]") {
    SUCCEED("Windows has no SIGPIPE; a closed pipe surfaces as a failed write already.");
}

#endif
