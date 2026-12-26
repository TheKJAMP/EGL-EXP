// SPDX-FileCopyrightText: Copyright 2026 Eglantine Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <chrono>
#include <string_view>
#include <thread>

#include <catch2/catch_test_macros.hpp>

#include "common/frame_stats.h"

using Common::FrameStats::Cause;
using Common::FrameStats::SlowFrameTracker;

TEST_CASE("Frame stats: a slow frame is one over 1.4 times the recent median",
          "[common][frame-stats]") {
    SlowFrameTracker tracker;
    u64 now = 10'000'000;
    CHECK_FALSE(tracker.Note(700'000, now));
    for (u32 i = 0; i < 64; ++i) {
        now += 16'667;
        CHECK_FALSE(tracker.Note(16'667, now));
    }
    CHECK_FALSE(tracker.Note(23'000, now += 23'000));
    const auto slow = tracker.Note(24'000, now += 24'000);
    REQUIRE(slow);
    CHECK(slow->median_us == 16'667);
    CHECK(slow->unlogged == 0);
}

TEST_CASE("Frame stats: short frames are never slow", "[common][frame-stats]") {
    SlowFrameTracker tracker;
    u64 now = 0;
    for (u32 i = 0; i < 64; ++i) {
        CHECK_FALSE(tracker.Note(4'000, now += 4'000));
    }
    CHECK_FALSE(tracker.Note(7'900, now += 7'900));
    CHECK(tracker.Note(8'100, now += 8'100));
}

TEST_CASE("Frame stats: slow frames past the line limit are counted", "[common][frame-stats]") {
    SlowFrameTracker tracker;
    u64 now = 0;
    for (u32 i = 0; i < 128; ++i) {
        CHECK_FALSE(tracker.Note(16'667, now += 16'667));
    }
    u32 logged = 0;
    for (u32 i = 0; i < 20; ++i) {
        logged += tracker.Note(30'000, now += 30'000).has_value();
    }
    CHECK(logged == 6);
    now += 1'000'000;
    const auto next = tracker.Note(30'000, now);
    REQUIRE(next);
    CHECK(next->unlogged == 14);
}

TEST_CASE("Frame stats: compiles, file reads and memory allocations are always counted",
          "[common][frame-stats]") {
    using Common::FrameStats::AlwaysCounted;
    using Common::FrameStats::CauseNames;
    const auto name = [](Cause cause) {
        return std::string_view{CauseNames[static_cast<size_t>(cause)]};
    };
    CHECK(AlwaysCounted(Cause::JitCompile));
    CHECK(AlwaysCounted(Cause::JitWait));
    CHECK(AlwaysCounted(Cause::FileRead));
    CHECK(AlwaysCounted(Cause::VramAllocate));
    CHECK(AlwaysCounted(Cause::VramFree));
    CHECK(name(Cause::JitCompile) == "jit_compile");
    CHECK(name(Cause::FileRead) == "file_read");
    CHECK(name(Cause::VramFree) == "vram_free");
    CHECK(name(Cause::GuestIdle0) == "guest_idle0");
    CHECK(name(Cause::GuestIdle5) == "guest_idle5");
}

TEST_CASE("Frame stats: idle time is split at each sample and counted once",
          "[common][frame-stats]") {
    Common::FrameStats::IdleClock idle;
    CHECK(idle.Sample(100) == 0);
    CHECK(idle.End(100) == 0);
    idle.Begin(1'000);
    CHECK(idle.Sample(1'400) == 400);
    CHECK(idle.Sample(1'500) == 100);
    CHECK(idle.Sample(1'450) == 0);
    CHECK(idle.End(1'700) == 200);
    CHECK(idle.Sample(2'000) == 0);
}

TEST_CASE("Frame stats: guest core idle time reaches the core's cause", "[common][frame-stats]") {
    const auto total = [](size_t core) {
        return Common::FrameStats::Detail::g_stall_ns[static_cast<size_t>(Cause::GuestIdle0) + core]
            .load();
    };
    const u64 before = total(5);
    const u64 other = total(4);
    {
        const Common::FrameStats::GuestIdleScope idle{5};
        const Common::FrameStats::GuestIdleScope ignored{Common::FrameStats::GuestCores};
        std::this_thread::sleep_for(std::chrono::milliseconds{5});
    }
    CHECK(total(5) - before >= 4'000'000);
    CHECK(total(4) == other);
    CHECK(std::string_view{Common::FrameStats::CauseNames[static_cast<size_t>(Cause::GuestIdle5)]} ==
          "guest_idle5");
}

TEST_CASE("Frame stats: CPU time is the running share of the elapsed time",
          "[common][frame-stats]") {
    using Common::CpuNanoseconds;
    using Common::ThreadClock;
    const ThreadClock begin{.cpu = 1'000, .reference = 10'000};
    CHECK(CpuNanoseconds(begin, {.cpu = 1'500, .reference = 12'000}, 8'000) == 2'000);
    CHECK(CpuNanoseconds(begin, {.cpu = 4'000, .reference = 12'000}, 8'000) == 8'000);
    CHECK(CpuNanoseconds(begin, begin, 8'000) == 0);
}

TEST_CASE("Frame stats: coarse causes are counted without the environment variable",
          "[common][frame-stats]") {
    const auto total = [](Cause cause) {
        return Common::FrameStats::Detail::g_stall_ns[static_cast<size_t>(cause)].load();
    };
    const u64 before = total(Cause::PoolBacking);
    Common::FrameStats::AddStall(Cause::PoolBacking, 5'000);
    CHECK(total(Cause::PoolBacking) == before + 5'000);
    for (const Cause cause : {Cause::UploadBind, Cause::UploadBuffers, Cause::UploadFill,
                              Cause::UploadGpuWait, Cause::UploadJoin}) {
        const u64 upload = total(cause);
        Common::FrameStats::AddStall(cause, 7'000);
        CHECK(total(cause) == upload + 7'000);
        CHECK(std::string_view{Common::FrameStats::CauseNames[static_cast<size_t>(cause)]}
                  .starts_with("upload_"));
    }
    if (!Common::FrameStats::Enabled()) {
        const u64 per_draw = total(Cause::DrawPipeline);
        Common::FrameStats::AddStall(Cause::DrawPipeline, 5'000);
        CHECK(total(Cause::DrawPipeline) == per_draw);
    }
}
