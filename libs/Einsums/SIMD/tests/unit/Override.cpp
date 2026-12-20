//----------------------------------------------------------------------------------------------
// Copyright (c) The Einsums Developers. All rights reserved.
// Licensed under the MIT License. See LICENSE.txt in the project root for license information.
//----------------------------------------------------------------------------------------------

#include <Einsums/Hardware/CpuInfo.hpp>
#include <Einsums/Logging.hpp>
#include <Einsums/Options/Get.hpp>
#include <Einsums/SIMD/Options.hpp>

#include <Stripes/RuntimeFeatures.hpp>
#include <memory>
#include <spdlog/sinks/ostream_sink.h>
#include <sstream>
#include <string>

#include <Einsums/Testing.hpp>

using namespace einsums;

namespace {
// Collects what the Einsums logger writes, at a release build's default level (error), for the
// life of the object.
class CapturedLog {
  public:
    CapturedLog() : _saved_level(get_log_level()), _sink(std::make_shared<spdlog::sinks::ostream_sink_mt>(_text)) {
        _sink->set_pattern("%l: %v");
        detail::get_einsums_logger().sinks().push_back(_sink);
        set_log_level(4); // ERROR
    }
    ~CapturedLog() {
        auto &sinks = detail::get_einsums_logger().sinks();
        std::erase(sinks, _sink);
        set_log_level(_saved_level);
    }
    CapturedLog(CapturedLog const &)            = delete;
    CapturedLog &operator=(CapturedLog const &) = delete;

    std::string text() const { return _text.str(); }

  private:
    int                                             _saved_level;
    std::ostringstream                              _text;
    std::shared_ptr<spdlog::sinks::ostream_sink_mt> _sink;
};

} // namespace

// EINSUMS_SIMD_ARCH=v4 on an M4 stayed on the SME rung without a word: Stripes warned, but the
// warning went to EINSUMS_LOG_WARN, which a release build's default level (error) drops. A timing
// meant for the NEON rung measured SME instead.
//
// Stripes is linked statically into libEinsums, so only a dispatch inside the library reaches the
// copy Einsums gave its handler to; calling stripes:: from this file would reach this executable's
// own copy. This case therefore only has the library settle its rung, and the ctest registrations
// (tests/unit/CMakeLists.txt) run it under an override that cannot be honored, at the default log
// level, and match the error line in its output.
TEST_CASE("Dispatch under an unusable override", "[.dispatch]") {
    // Reads the selected rung inside libEinsums, as the first dispatch of any kernel would.
    CHECK(hardware::cpu_info().simd_width_f64 >= 2);
}

TEST_CASE("An override set after the rung was chosen is reported at the default log level", "[SIMD]") {
    (void)stripes::selected_arch();
    std::string const saved = config::get(option::SimdArch);
    config::set(option::SimdArch, std::string{"baseline"});
    {
        CapturedLog const log;
        apply_SIMD_options();
        CHECK_THAT(log.text(), Catch::Matchers::ContainsSubstring("error: ") && Catch::Matchers::ContainsSubstring("has no effect"));
    }
    config::set(option::SimdArch, saved);
}
