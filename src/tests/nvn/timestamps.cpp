// SPDX-FileCopyrightText: Copyright 2026 Vortex727 (FUKKO)
// SPDX-License-Identifier: GPL-3.0-or-later

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <string_view>
#include <thread>

#include <catch2/catch_test_macros.hpp>

#include "common/settings.h"
#include "tests/nvn/hle_rig.h"
#include "video_core/nvn/timestamp_mode.h"

namespace {

using namespace VideoCommon::Nvn;
using NvnHleTest::Rig;

struct ModeGuard {
    ~ModeGuard() {
        SetTimestampModeOverride(std::nullopt);
        SetLegacyTickSource({});
        SetGuestClockSource({});
        Settings::SetCurrentProgramIsSwitch2(false);
    }
};

}

TEST_CASE("NVN timestamps: the mode names", "[nvn][timestamps]") {
    CHECK(ParseTimestampMode("legacy") == TimestampMode::Legacy);
    CHECK(ParseTimestampMode("real") == TimestampMode::Real);
    CHECK(ParseTimestampMode("REAL") == TimestampMode::Real);
    CHECK(ParseTimestampMode("Legacy") == TimestampMode::Legacy);
    CHECK_FALSE(ParseTimestampMode("").has_value());
    CHECK_FALSE(ParseTimestampMode("1").has_value());
    CHECK_FALSE(ParseTimestampMode("gpu").has_value());

    bool valid = false;
    static_assert(DefaultTimestampMode == TimestampMode::Real);
    CHECK(TimestampModeFromValue(nullptr, valid) == TimestampMode::Real);
    CHECK(valid);
    CHECK(TimestampModeFromValue("", valid) == TimestampMode::Real);
    CHECK(valid);
    CHECK(TimestampModeFromValue("legacy", valid) == TimestampMode::Legacy);
    CHECK(valid);
    CHECK(TimestampModeFromValue("fast", valid) == TimestampMode::Real);
    CHECK_FALSE(valid);
}

TEST_CASE("NVN timestamps: 614.4 MHz ticks convert to nanoseconds as 625/384", "[nvn][timestamps]") {
    static_assert(GpuTicksToNanoseconds(614'400'000) == 1'000'000'000);
    static_assert(GpuTicksToNanoseconds(384) == 625);
    static_assert(NanosecondsToGpuTicks(1'000'000'000) == 614'400'000);
    static_assert(NanosecondsToGpuTicks(625) == 384);
    CHECK(GpuTicksToNanoseconds(0) == 0);
    CHECK(GpuTicksToNanoseconds(1) == 1);
    const u64 big = u64{1} << 62;
    CHECK(GpuTicksToNanoseconds(big) == big / 384 * 625 + big % 384 * 625 / 384);
    CHECK(GpuTicksToNanoseconds(big) > big);
    for (const u64 ns : {u64{1'000}, u64{123'456'789'012}, u64{86'400'000'000'000}}) {
        const u64 back = GpuTicksToNanoseconds(NanosecondsToGpuTicks(ns));
        CHECK(back <= ns);
        CHECK(ns - back <= 2);
    }
}

TEST_CASE("NVN timestamps: what the report field means", "[nvn][timestamps]") {
    const u64 one_second_boosted = 614'400'000 / 256;
    CHECK(ReportFieldToNanoseconds(false, one_second_boosted) == 3'906'250);
    CHECK(ReportFieldToNanoseconds(true, 1'234'567'890) == 1'234'567'890);
}

TEST_CASE("NVN timestamps: the GPU emulation path writes a Switch 2 report on the guest clock",
          "[nvn][timestamps]") {
    constexpr u64 GuestNs = 293'036'000'000'000;
    int guest_reads = 0;
    int tick_reads = 0;
    const auto guest = [&] {
        ++guest_reads;
        return GuestNs;
    };
    const auto ticks = [&] {
        ++tick_reads;
        return NanosecondsToGpuTicks(GuestNs) / 256;
    };
    const u64 switch2_field = EmulatedReportField(true, guest, ticks);
    CHECK(switch2_field == GuestNs);
    CHECK(ReportFieldToNanoseconds(true, switch2_field) == GuestNs);
    CHECK((guest_reads == 1 && tick_reads == 0));
    const u64 switch1_field = EmulatedReportField(false, guest, ticks);
    CHECK(switch1_field == NanosecondsToGpuTicks(GuestNs) / 256);
    CHECK((guest_reads == 1 && tick_reads == 1));
}

TEST_CASE("NVN timestamps: a real report field is the guest clock in the title's unit",
          "[nvn][timestamps]") {
    struct SettingsGuard {
        Settings::GpuClock clock = Settings::values.gpu_clock.GetValue();
        ~SettingsGuard() {
            Settings::values.gpu_clock.SetValue(clock);
        }
    } settings_guard;
    ModeGuard guard;
    std::atomic<u64> now{5'000'000'000'000};
    SetGuestClockSource([&] { return now.load(); });
    CHECK(GuestClockNanoseconds() == 5'000'000'000'000);
    Settings::SetCurrentProgramIsSwitch2(true);
    Settings::values.gpu_clock.SetValue(Settings::GpuClock::Boost);
    CHECK(GuestNanosecondsToReportField(now) == 5'000'000'000'000);
    Settings::SetCurrentProgramIsSwitch2(false);
    Settings::values.gpu_clock.SetValue(Settings::GpuClock::Normal);
    CHECK(GuestNanosecondsToReportField(1'000'000'000) == 614'400'000);
    Settings::values.gpu_clock.SetValue(Settings::GpuClock::Boost);
    CHECK(GuestNanosecondsToReportField(1'000'000'000) == 614'400'000 / 256);
    Settings::SetCurrentProgramIsSwitch2(true);
    const u64 first = GuestNanosecondsToReportField(now);
    const u64 second = GuestNanosecondsToReportField(now + 12'500'000);
    CHECK(ReportFieldToNanoseconds(true, second) - ReportFieldToNanoseconds(true, first) ==
          12'500'000);
}

TEST_CASE("NVN timestamps: a Switch 2 program's report and the current timestamp share an epoch",
          "[nvn][timestamps]") {
    struct SettingsGuard {
        Settings::GpuClock clock = Settings::values.gpu_clock.GetValue();
        ~SettingsGuard() {
            Settings::values.gpu_clock.SetValue(clock);
            Settings::SetCurrentProgramIsSwitch2(false);
        }
    } settings_guard;
    ModeGuard guard;
    Rig rig;
    SetTimestampModeOverride(TimestampMode::Legacy);
    SetLegacyTickSource({});
    const u64 report = Rig::SCRATCH + 0x40;
    const auto report_vs_now_ms = [&] {
        rig.memory.Put<u64>(report, 0);
        rig.memory.Put<u64>(report + 8, LegacyReportField());
        const s64 reported = static_cast<s64>(
            rig.Call("nvnDeviceGetTimestampInNanoseconds", {Rig::I(Rig::Obj(1)), Rig::I(report)}));
        const s64 now = static_cast<s64>(
            rig.Call("nvnDeviceGetCurrentTimestampInNanoseconds", {Rig::I(Rig::Obj(1))}));
        return (now - reported) / 1'000'000;
    };
    for (const Settings::GpuClock clock :
         {Settings::GpuClock::Normal, Settings::GpuClock::Boost, Settings::GpuClock::Overclock}) {
        Settings::values.gpu_clock.SetValue(clock);
        Settings::SetCurrentProgramIsSwitch2(true);
        const s64 behind = report_vs_now_ms();
        CHECK(behind >= 0);
        CHECK(behind < 200);
        Settings::SetCurrentProgramIsSwitch2(false);
        if (clock != Settings::GpuClock::Normal) {
            CHECK(report_vs_now_ms() > 1000);
        }
    }
}

TEST_CASE("NVN timestamps: Switch 2 GPU clocks scale intervals within one presented frame",
          "[nvn][timestamps]") {
    using Settings::GpuClock;
    constexpr u64 start = 5'000'000'000'000;
    constexpr u64 elapsed = 20'000'000;
    for (const auto clock : {GpuClock::Normal, GpuClock::Boost, GpuClock::Overclock}) {
        FrameReportClock reports;
        const u64 duration = clock == GpuClock::Normal  ? elapsed
                             : clock == GpuClock::Boost ? 5'000'000
                                                        : 1'250'000;
        CHECK(reports.Map(start, clock) == start);
        CHECK(reports.Map(start + elapsed / 2, clock) == start + duration / 2);
        CHECK(reports.Map(start + elapsed, clock) == start + duration);
        reports.EndFrame();
        CHECK(reports.Map(start + 2 * elapsed, clock) == start + 2 * elapsed);
        CHECK(reports.Map(start + 3 * elapsed, clock) == start + 2 * elapsed + duration);
    }
}

TEST_CASE("NVN timestamps: boosted reports stay ordered across clock corrections and presents",
          "[nvn][timestamps]") {
    FrameReportClock reports;
    constexpr auto clock = Settings::GpuClock::Boost;
    CHECK(reports.Map(100, clock) == 100);
    CHECK(reports.Map(180, clock) == 120);
    CHECK(reports.Map(90, clock) == 120);
    reports.EndFrame();
    CHECK(reports.Map(115, clock) == 120);
    CHECK(reports.Map(155, clock) == 125);
    reports.EndFrame();
    CHECK(reports.Map(~u64{0} - 40, clock) == ~u64{0} - 40);
    CHECK(reports.Map(~u64{0}, clock) == ~u64{0} - 30);
}

TEST_CASE("NVN timestamps: time the host GPU sat idle is not GPU time", "[nvn][timestamps]") {
    using Settings::GpuClock;
    for (const auto clock : {GpuClock::Normal, GpuClock::Boost}) {
        const u64 divisor = clock == GpuClock::Boost ? 4 : 1;
        FrameReportClock reports;
        reports.NoteGpuSpan(10'000, 12'000);
        CHECK(reports.Map(50'000, clock, 10'000) == 50'000);
        reports.NoteGpuSpan(112'000, 114'000);
        CHECK(reports.Map(154'000, clock, 114'000) == 50'000 + 4'000 / divisor);
        reports.NoteGpuSpan(113'000, 118'000);
        CHECK(reports.Map(158'000, clock, 118'000) == 50'000 + 8'000 / divisor);
        const FrameReportSummary frame = reports.EndFrame();
        CHECK(frame.reports == 3);
        CHECK(frame.elapsed_ns == 108'000);
        CHECK(frame.idle_ns == 100'000);
        CHECK(frame.reported_ns == 8'000 / divisor);
        CHECK(reports.EndFrame().reports == 0);
        reports.NoteGpuSpan(200'000, 201'000);
        CHECK(reports.Map(240'000, clock, 200'000) == 240'000);
        CHECK(reports.Map(241'000, clock, 201'000) == 240'000 + 1'000 / divisor);
    }
}

TEST_CASE("NVN timestamps: a submission that ends later does not hide another one's idle time",
          "[nvn][timestamps]") {
    FrameReportClock reports;
    constexpr auto clock = Settings::GpuClock::Normal;
    reports.NoteGpuSpan(400'000, 401'000);
    reports.NoteGpuSpan(900'000, 901'000);
    reports.NoteGpuSpan(500'000, 505'000);
    reports.NoteGpuSpan(10'000, 12'000);
    CHECK(reports.Map(10'000, clock, 10'000) == 10'000);
    CHECK(reports.Map(505'000, clock, 505'000) == 18'000);
    CHECK(reports.Map(901'000, clock, 901'000) == 19'000);
}

TEST_CASE("NVN timestamps: busy intervals merge and only gaps between known ones are idle",
          "[nvn][timestamps]") {
    GpuBusyTimeline timeline;
    CHECK(timeline.IdleBetween(0, 1'000) == 0);
    timeline.Add(100, 200);
    CHECK(timeline.IdleBetween(0, 1'000) == 0);
    timeline.Add(300, 400);
    timeline.Add(600, 700);
    CHECK(timeline.IdleBetween(0, 1'000) == 300);
    CHECK(timeline.IdleBetween(250, 500) == 150);
    CHECK(timeline.IdleBetween(350, 390) == 0);
    timeline.Add(150, 350);
    CHECK(timeline.IdleBetween(0, 1'000) == 200);
    timeline.Add(50, 800);
    CHECK(timeline.IdleBetween(0, 1'000) == 0);
}

TEST_CASE("NVN timestamps: the legacy tick source", "[nvn][timestamps]") {
    ModeGuard guard;
    struct ProgramGuard {
        ~ProgramGuard() {
            Settings::SetCurrentProgramIsSwitch2(false);
        }
    } program_guard;
    std::atomic<u64> ticks{1000};
    SetLegacyTickSource([&] { return ticks.fetch_add(384); });
    CHECK(LegacyReportTicks() == 1000);
    CHECK(LegacyReportTicks() == 1384);
    Settings::SetCurrentProgramIsSwitch2(false);
    CHECK(LegacyReportField() == 1768);
    Settings::SetCurrentProgramIsSwitch2(true);
    CHECK(LegacyReportField() == GpuTicksToNanoseconds(2152));
    Settings::SetCurrentProgramIsSwitch2(false);
    SetLegacyTickSource({});
    const u64 first = LegacyReportTicks();
    std::this_thread::sleep_for(std::chrono::milliseconds{20});
    const u64 second = LegacyReportTicks();
    CHECK(second > first);
    CHECK(second - first < 1'000'000);
}

TEST_CASE("NVN timestamps: nvnDeviceGetTimestampInNanoseconds follows the title's unit", "[nvn][timestamps]") {
    ModeGuard guard;
    Rig rig;
    const u64 report = Rig::SCRATCH + 0x40;
    rig.memory.Put<u64>(report, 0);
    rig.memory.Put<u64>(report + 8, 2'400'000);

    SetTimestampModeOverride(TimestampMode::Legacy);
    CHECK(rig.Call("nvnDeviceGetTimestampInNanoseconds", {Rig::I(Rig::Obj(1)), Rig::I(report)}) ==
          GpuTicksToNanoseconds(2'400'000));
    CHECK(GpuTicksToNanoseconds(2'400'000) == 3'906'250);
    Settings::SetCurrentProgramIsSwitch2(true);
    CHECK(rig.Call("nvnDeviceGetTimestampInNanoseconds", {Rig::I(Rig::Obj(1)), Rig::I(report)}) ==
          2'400'000);
    Settings::SetCurrentProgramIsSwitch2(false);

    SetTimestampModeOverride(TimestampMode::Real);
    CHECK(rig.Call("nvnDeviceGetTimestampInNanoseconds", {Rig::I(Rig::Obj(1)), Rig::I(report)}) ==
          GpuTicksToNanoseconds(2'400'000));
    Settings::SetCurrentProgramIsSwitch2(true);
    CHECK(rig.Call("nvnDeviceGetTimestampInNanoseconds", {Rig::I(Rig::Obj(1)), Rig::I(report)}) ==
          2'400'000);
    Settings::SetCurrentProgramIsSwitch2(false);
}

TEST_CASE("NVN timestamps: nvnDeviceGetCurrentTimestampInNanoseconds is the guest clock", "[nvn][timestamps]") {
    ModeGuard guard;
    Rig rig;
    SetGuestClockSource([] { return u64{777'000'000'000}; });
    for (const TimestampMode mode : {TimestampMode::Legacy, TimestampMode::Real}) {
        SetTimestampModeOverride(mode);
        CHECK(rig.Call("nvnDeviceGetCurrentTimestampInNanoseconds", {Rig::I(Rig::Obj(1))}) ==
              777'000'000'000);
    }
    SetGuestClockSource({});
    for (const TimestampMode mode : {TimestampMode::Legacy, TimestampMode::Real}) {
        SetTimestampModeOverride(mode);
        const u64 a = rig.Call("nvnDeviceGetCurrentTimestampInNanoseconds", {Rig::I(Rig::Obj(1))});
        const u64 b = rig.Call("nvnDeviceGetCurrentTimestampInNanoseconds", {Rig::I(Rig::Obj(1))});
        CHECK(a != 0);
        CHECK(b >= a);
    }
}

namespace {

s64 MappedError(GpuClockMap& map, s64 t_ns, double ppm, s64 delay_ns) {
    const s64 gpu_ns = static_cast<s64>(static_cast<double>(t_ns) * (1.0 - ppm * 1e-6));
    return map.Map(gpu_ns, t_ns + delay_ns) - t_ns;
}

}

TEST_CASE("NVN timestamps: GpuClockMap follows a GPU clock that runs slow", "[nvn][timestamps]") {
    GpuClockMap window{GpuClockMap::Policy::Window};
    GpuClockMap global{GpuClockMap::Policy::Global};
    constexpr s64 Delay = 300'000;
    s64 window_error = 0;
    s64 global_error = 0;
    for (s64 t = 1'000'000'000; t <= 1'200'000'000'000; t += 16'000'000) {
        window_error = MappedError(window, t, 20.0, Delay);
        global_error = MappedError(global, t, 20.0, Delay);
    }
    CHECK(window_error > 0);
    CHECK(window_error <= Delay);
    CHECK(global_error < -20'000'000);
}

TEST_CASE("NVN timestamps: GpuClockMap follows a GPU clock that runs fast", "[nvn][timestamps]") {
    GpuClockMap window{GpuClockMap::Policy::Window};
    GpuClockMap global{GpuClockMap::Policy::Global};
    s64 window_error = 0;
    s64 global_error = 0;
    for (s64 t = 1'000'000'000; t <= 600'000'000'000; t += 16'000'000) {
        window_error = MappedError(window, t, -20.0, 300'000);
        global_error = MappedError(global, t, -20.0, 300'000);
    }
    CHECK(window_error > -100'000);
    CHECK(window_error <= 300'000);
    CHECK(global_error > -100'000);
    CHECK(global_error <= 300'000);
}

TEST_CASE("NVN timestamps: GpuClockMap never maps a report into the future", "[nvn][timestamps]") {
    GpuClockMap map;
    s64 t = 5'000'000'000;
    for (int i = 0; i < 5000; ++i) {
        t += 16'000'000;
        const s64 delay = static_cast<s64>((i * 7919) % 40) * 1'000'000;
        const s64 mapped = map.Map(t, t + delay);
        CHECK(mapped <= t + delay);
    }
}

TEST_CASE("NVN timestamps: GpuClockMap keeps the least delay of the window, not of one report",
          "[nvn][timestamps]") {
    GpuClockMap map;
    constexpr s64 Epoch = 10'000'000'000;
    s64 t = Epoch;
    for (int i = 0; i < 100; ++i, t += 16'000'000) {
        static_cast<void>(map.Map(t, t + 200'000));
    }
    const s64 mapped = map.Map(t, t + 30'000'000);
    CHECK(mapped - t == 200'000);
    CHECK(t + 30'000'000 - mapped >= 29'000'000);
}

TEST_CASE("NVN timestamps: GpuClockMap forgets a window nothing was read in", "[nvn][timestamps]") {
    GpuClockMap map;
    static_cast<void>(map.Map(1'000'000'000, 1'000'200'000));
    const s64 gpu = 500'000'000;
    const s64 now = 101'000'000'000;
    CHECK(map.Map(gpu, now + 200'000) == now + 200'000);
}

TEST_CASE("NVN timestamps: the mapping policy comes from EDEN_NX2_NVN_TS_OFFSET", "[nvn][timestamps]") {
    const char* const value = std::getenv("EDEN_NX2_NVN_TS_OFFSET");
    const auto expected = value != nullptr && std::string_view{value} == "global"
                              ? GpuClockMap::Policy::Global
                              : GpuClockMap::Policy::Window;
    CHECK(GpuClockMap::PolicyFromEnvironment() == expected);
}
