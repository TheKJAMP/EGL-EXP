// SPDX-FileCopyrightText: Copyright 2026 Eglantine Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <cstring>
#include <string>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "core/hle/service/nx2_oot_time.h"

namespace {
using namespace std::chrono_literals;
using FrameDelta = Service::Nx2OotTime::FrameDelta;

float Run(FrameDelta& delta, FrameDelta::Clock::time_point& now, std::chrono::nanoseconds frame,
          int frames) {
    float result = 0.0f;
    for (int i = 0; i < frames; ++i) {
        now += frame;
        result = delta.Update(now);
    }
    return result;
}
}

TEST_CASE("NX2 Ocarina delta address follows the build id and the hook", "[core][nx2_oot_time]") {
    using namespace Service::Nx2OotTime;
    const std::string padding(24, '0');
    for (const HookSite& site : HookSites) {
        std::vector<u8> module(site.hook_offset + sizeof(u32));
        const std::string build_id = std::string{site.build_id} + padding;
        REQUIRE(FindDeltaOffset(module, build_id) == 0);

        std::memcpy(module.data() + site.hook_offset, &site.hook_instruction, sizeof(u32));
        REQUIRE(FindDeltaOffset(module, build_id) == site.delta_offset);
        REQUIRE(FindDeltaOffset(std::span{module}.first(site.hook_offset), build_id) == 0);
        REQUIRE(FindDeltaOffset(module, std::string(64, 'A')) == 0);
        for (const HookSite& other : HookSites) {
            if (other.build_id != site.build_id) {
                REQUIRE(FindDeltaOffset(module, std::string{other.build_id} + padding) == 0);
            }
        }
    }
}

TEST_CASE("NX2 Ocarina delta follows the measured frame time", "[core][nx2_oot_time]") {
    FrameDelta delta;
    FrameDelta::Clock::time_point now{1s};

    SECTION("The first present has no frame time yet") {
        REQUIRE(delta.Update(now) == 1.0f);
    }

    SECTION("60 fps keeps the game's fixed step") {
        REQUIRE(Run(delta, now, 16'666'666ns, 120) == 1.0f);
    }

    SECTION("Jitter that averages 60 fps keeps the game's fixed step") {
        for (int i = 0; i < 120; ++i) {
            REQUIRE(Run(delta, now, i % 2 == 0 ? 18'666'666ns : 14'666'666ns, 1) == 1.0f);
        }
    }

    SECTION("A steady 18 ms is not taken for 60 fps") {
        REQUIRE(Run(delta, now, 18ms, 120) == Catch::Approx(1.08f).margin(0.005f));
    }

    SECTION("30 fps is a delta of 2") {
        REQUIRE(Run(delta, now, 33'333'333ns, 120) == Catch::Approx(2.0f).margin(0.01f));
    }

    SECTION("20 fps is a delta of 3") {
        REQUIRE(Run(delta, now, 50ms, 120) == Catch::Approx(3.0f).margin(0.01f));
    }

    SECTION("25 fps still runs at real time (delta 2.4)") {
        REQUIRE(Run(delta, now, 40ms, 120) == Catch::Approx(2.4f).margin(0.01f));
    }

    SECTION("Below 20 fps the delta stays at the game's own maximum of 3") {
        REQUIRE(Run(delta, now, 90'909'091ns, 120) == 3.0f);
        REQUIRE(Run(delta, now, 500ms, 120) == 3.0f);
    }

    SECTION("The delta recovers from the cap when the frame rate does") {
        Run(delta, now, 100ms, 120);
        REQUIRE(Run(delta, now, 16'666'666ns, 120) == 1.0f);
    }

    SECTION("Anything slower than 2 seconds is a stall, not a frame") {
        Run(delta, now, 40ms, 120);
        now += 3s;
        REQUIRE(delta.Update(now) == Catch::Approx(2.4f).margin(0.01f));
    }

    SECTION("One stall doesn't jump the game forward") {
        Run(delta, now, 16'666'666ns, 120);
        now += 10s;
        REQUIRE(delta.Update(now) == 1.0f);
    }

    SECTION("A stall at low fps keeps the low fps rate, it does not skip ahead") {
        const float slow = Run(delta, now, 45ms, 120);
        now += 10s;
        REQUIRE(delta.Update(now) == Catch::Approx(slow).margin(0.01f));
    }
}
