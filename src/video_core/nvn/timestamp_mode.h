// SPDX-FileCopyrightText: Copyright 2026 Vortex727 (FUKKO)
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <functional>
#include <iterator>
#include <map>
#include <optional>
#include <string_view>
#include <utility>

#include "common/common_types.h"
#include "common/settings_enums.h"
#include "video_core/gpu_timestamp.h"

namespace VideoCommon::Nvn {

enum class TimestampMode : u8 {
    Legacy,
    Real,
};

inline constexpr TimestampMode DefaultTimestampMode = TimestampMode::Real;

class GpuBusyTimeline {
public:
    static constexpr size_t MaxIntervals = 4096;

    void Add(u64 begin_ns, u64 end_ns) {
        end_ns = (std::max)(begin_ns, end_ns);
        auto it = intervals.upper_bound(begin_ns);
        if (it != intervals.begin() && std::prev(it)->second >= begin_ns) {
            --it;
            begin_ns = it->first;
        }
        while (it != intervals.end() && it->first <= end_ns) {
            end_ns = (std::max)(end_ns, it->second);
            it = intervals.erase(it);
        }
        intervals.emplace_hint(it, begin_ns, end_ns);
        if (intervals.size() > MaxIntervals) {
            intervals.erase(intervals.begin());
        }
    }

    [[nodiscard]] u64 IdleBetween(u64 from_ns, u64 to_ns) const {
        auto it = intervals.upper_bound(from_ns);
        if (it != intervals.begin()) {
            --it;
        }
        u64 idle = 0;
        while (it != intervals.end() && it->second < to_ns) {
            const u64 gap_begin = (std::max)(it->second, from_ns);
            if (++it == intervals.end()) {
                break;
            }
            const u64 gap_end = (std::min)(it->first, to_ns);
            idle += (std::max)(gap_end, gap_begin) - gap_begin;
        }
        return idle;
    }

private:
    std::map<u64, u64> intervals;
};

struct FrameReportSummary {
    u64 elapsed_ns{};
    u64 idle_ns{};
    u64 reported_ns{};
    u64 reports{};
};

class FrameReportClock {
public:
    [[nodiscard]] u64 Map(u64 guest_ns, Settings::GpuClock clock,
                          std::optional<u64> gpu_ns = std::nullopt) {
        if (!origin) {
            origin = guest_ns;
            gpu_origin = gpu_ns;
        }
        const u64 idle = gpu_origin && gpu_ns ? busy_spans.IdleBetween(*gpu_origin, *gpu_ns) : 0;
        const u64 elapsed = (std::max)(guest_ns, *origin) - *origin;
        const u64 busy = elapsed - (std::min)(elapsed, idle);
        if (clock == Settings::GpuClock::Normal) {
            return Note(idle == 0 ? guest_ns : *origin + busy, elapsed, elapsed - busy);
        }
        last = (std::max)(last, *origin + busy / Tegra::AmpereClockDivisor(clock));
        return Note(last, elapsed, elapsed - busy);
    }

    void NoteGpuSpan(u64 begin_ns, u64 end_ns) {
        busy_spans.Add(begin_ns, end_ns);
    }

    FrameReportSummary EndFrame() {
        origin.reset();
        gpu_origin.reset();
        return std::exchange(frame, {});
    }

private:
    u64 Note(u64 reported, u64 elapsed, u64 idle) {
        if (frame.reports++ == 0) {
            first_reported = reported;
        }
        frame.elapsed_ns = (std::max)(frame.elapsed_ns, elapsed);
        frame.idle_ns = (std::max)(frame.idle_ns, idle);
        frame.reported_ns =
            (std::max)(frame.reported_ns, (std::max)(reported, first_reported) - first_reported);
        return reported;
    }

    FrameReportSummary frame;
    u64 first_reported{};
    GpuBusyTimeline busy_spans;
    std::optional<u64> origin;
    std::optional<u64> gpu_origin;
    u64 last{};
};

[[nodiscard]] std::optional<TimestampMode> ParseTimestampMode(std::string_view text);

[[nodiscard]] TimestampMode TimestampModeFromValue(const char* value, bool& valid);

[[nodiscard]] TimestampMode CurrentTimestampMode();

void SetTimestampModeOverride(std::optional<TimestampMode> mode);

[[nodiscard]] constexpr u64 GpuTicksToNanoseconds(u64 ticks) {
    return ticks / 384 * 625 + ticks % 384 * 625 / 384;
}
[[nodiscard]] constexpr u64 NanosecondsToGpuTicks(u64 nanoseconds) {
    return nanoseconds / 625 * 384 + nanoseconds % 625 * 384 / 625;
}

[[nodiscard]] constexpr u64 GpuClockDivisor(Settings::GpuClock clock, bool switch2_title) {
    if (switch2_title) {
        return 1;
    }
    switch (clock) {
    case Settings::GpuClock::Boost:
        return 256;
    case Settings::GpuClock::Overclock:
        return 512;
    default:
        return 1;
    }
}

[[nodiscard]] u64 CurrentGpuClockDivisor();

[[nodiscard]] constexpr u64 ReportFieldToNanoseconds(bool switch2_title, u64 field) {
    return switch2_title ? field : GpuTicksToNanoseconds(field);
}

template <typename GuestNs, typename DividedTicks>
[[nodiscard]] u64 EmulatedReportField(bool switch2_title, GuestNs&& guest_ns,
                                      DividedTicks&& divided_gpu_ticks) {
    return switch2_title ? static_cast<u64>(guest_ns()) : static_cast<u64>(divided_gpu_ticks());
}

[[nodiscard]] u64 GuestNanosecondsToReportField(u64 guest_ns);

void SetGuestClockSource(std::function<u64()> source);

[[nodiscard]] u64 GuestClockNanoseconds();

void SetLegacyTickSource(std::function<u64()> source);

[[nodiscard]] u64 LegacyReportTicks();

[[nodiscard]] u64 LegacyReportField();

void SetDeterministicReportBase(u64 guest_ns);

[[nodiscard]] u64 NextDeterministicReportNanoseconds();

class GpuClockMap {
public:
    static constexpr s64 WindowNs = 4'000'000'000;

    enum class Policy : u8 {
        Window,
        Global,
    };

    explicit GpuClockMap(Policy selected = Policy::Window) : policy{selected} {}

    [[nodiscard]] s64 Map(s64 gpu_ns, s64 now_ns);

    [[nodiscard]] s64 Offset() const {
        return offset;
    }

    [[nodiscard]] static Policy PolicyFromEnvironment();

private:
    Policy policy;
    bool started{false};
    s64 bucket_start{};
    s64 current_min{};
    s64 previous_min{};
    bool has_previous{false};
    s64 offset{};
};

[[nodiscard]] bool TimestampTraceEnabled();

void TraceSamplesReport(u64 address, u64 value);

}
