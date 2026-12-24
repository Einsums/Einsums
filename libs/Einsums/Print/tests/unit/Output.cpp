//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#include <Einsums/Print.hpp>

#include <cstdio>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include <Einsums/Testing.hpp>

using namespace einsums;

namespace {

/// What a print function writes to a C stream.
template <typename F>
std::string file_output(F const &f) {
    std::unique_ptr<std::FILE, int (*)(std::FILE *)> const file(std::tmpfile(), &std::fclose);
    REQUIRE(file != nullptr);
    f(file.get());
    std::rewind(file.get());
    std::string text;
    for (int c = std::fgetc(file.get()); c != EOF; c = std::fgetc(file.get())) {
        text.push_back(static_cast<char>(c));
    }
    return text;
}

/// Passes every printed line to a vector while it lives.
struct Sink {
    Sink() {
        print::set_output_sink([this](std::string const &line) { lines.push_back(line); });
    }
    ~Sink() { print::clear_output_sink(); }
    std::vector<std::string> lines;
};

} // namespace

TEST_CASE("printing to a stream and to a file", "[print]") {
    std::ostringstream stream;
    fprintln(stream, "x = {}, y = {:.2f}", 3, 1.5);
    fprintln(stream, std::string("braces {} stay in a plain string"));
    fprintln(stream);
    CHECK(stream.str() == "x = 3, y = 1.50\nbraces {} stay in a plain string\n\n");

    auto const text = file_output([](std::FILE *file) {
        fprintln(file, "x = {}", 3);
        fprintln(file, std::string("{}"));
        fprintln(file);
        // A file is not a terminal, so it gets no color codes.
        fprintln(file, fg(color::red), "red");
        fprintln(file, fg(color::red), "red {}", 1);
    });
    CHECK(text == "x = 3\n{}\n\nred\nred 1\n");
}

TEST_CASE("indentation applies to every line", "[print]") {
    REQUIRE(print::current_indent_level() == 0);
    std::ostringstream stream;
    print::indent();
    CHECK(print::current_indent_level() == 4);
    fprintln(stream, "one\ntwo");
    print::indent();
    fprintln(stream, "three");
    print::deindent();
    print::deindent();
    print::deindent(); // one too many stays at zero
    CHECK(print::current_indent_level() == 0);
    fprintln(stream, "four");
    CHECK(stream.str() == "    one\n    two\n        three\nfour\n");
}

TEST_CASE("suppressed output is not printed", "[print]") {
    std::ostringstream stream;
    print::suppress_output(true);
    fprintln(stream, "hidden");
    auto const text = file_output([](std::FILE *file) { fprintln(file, "hidden"); });
    print::suppress_output(false);
    fprintln(stream, "shown");
    CHECK(stream.str() == "shown\n");
    CHECK(text.empty());
}

TEST_CASE("the output sink gets what goes to the terminal, without the color codes", "[print]") {
    Sink const sink;
    println("plain {}", 1);
    println();
    println(fg(color::red), "styled");
    println(fg(color::red), "styled {}", 2);
    println("\033]0;title\007after a title");
    println("\033]8;;http://x\033\\link\033]8;;\033\\");
    println("\033Mtwo-character");
    println("\033[38;5;9munterminated \033[3");
    fprintln(stdout, "to stdout");
    fprintln(std::cout, "to cout");
    std::ostringstream elsewhere;
    fprintln(elsewhere, "not to the terminal");
    CHECK(sink.lines == std::vector<std::string>{"plain 1", "", "styled", "styled 2", "after a title", "link", "two-character",
                                                 "unterminated ", "to stdout", "to cout"});
}
