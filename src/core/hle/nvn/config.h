// SPDX-FileCopyrightText: Copyright 2026 Vortex727 (FUKKO)
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <cstdlib>
#include <filesystem>
#include <string>
#include <string_view>

#include "common/settings.h"

namespace Core::NvnHle {

struct Config {
    bool census{};
    bool hle{};
    bool thread_dump{};
    bool direct_calls{true};
    bool return_prediction{true};
    std::string output_dir;
    unsigned report_interval_seconds{10};

    [[nodiscard]] bool CountCalls() const {
        return census || thread_dump;
    }
    [[nodiscard]] bool AnyEnabled() const {
        return census || hle;
    }
};

[[nodiscard]] inline bool SwitchOn(const char* name) {
    const char* value = std::getenv(name);
    return value != nullptr && std::string_view{value} != "0";
}

[[nodiscard]] std::filesystem::path OutputDirectory();

[[nodiscard]] inline Config ConfigFromEnvironment() {
    Config config;
    config.census = SwitchOn("EDEN_NX2_NVN_CENSUS");
    config.hle = Settings::ResolveNvnHle().hle;
    config.thread_dump = SwitchOn("EDEN_NX2_NVN_THREADS");
    return config;
}

}
