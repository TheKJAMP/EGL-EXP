// SPDX-FileCopyrightText: Copyright 2026 Vortex727 (FUKKO)
// SPDX-License-Identifier: GPL-3.0-or-later

#include "common/frame_stats.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <fmt/format.h>

#include "common/logging.h"

namespace Common::FrameStats {

namespace {

const char* Env() {
    const char* value = std::getenv("EDEN_NX2_FRAME_STATS");
    return (value == nullptr || value[0] == '\0' || (value[0] == '0' && value[1] == '\0')) ? nullptr
                                                                                              : value;
}

double NanosecondsPerTick() {
#if defined(__x86_64__) || defined(_M_X64)
    if (Env() == nullptr) {
        return 0.0;
    }
    const auto begin = std::chrono::steady_clock::now();
    const u64 first = Detail::Ticks();
    auto now = begin;
    while (now - begin < std::chrono::milliseconds{20}) {
        now = std::chrono::steady_clock::now();
    }
    const u64 last = Detail::Ticks();
    return std::chrono::duration<double, std::nano>(now - begin).count() /
           static_cast<double>(last - first);
#else
    return 1.0;
#endif
}

constexpr size_t CauseCount = static_cast<size_t>(Cause::Count);
constexpr u32 WindowPresents = 600;

struct State {
    std::mutex mutex;
    bool started{};
    std::chrono::steady_clock::time_point first{};
    std::chrono::steady_clock::time_point last{};
    std::array<u64, CauseCount> last_stall{};
    u64 presents{};
    std::vector<u32> window;
    std::array<u64, CauseCount> slow_ns{};
    std::array<u32, CauseCount> slow_frames{};
    std::array<u64, CauseCount> window_ns{};
    u64 lost_33_us{};
    std::ofstream csv;
};

constexpr u32 AlwaysOnWindowPresents = 300;

struct AlwaysOnState {
    std::mutex mutex;
    bool started{};
    std::chrono::steady_clock::time_point last{};
    std::array<u64, CauseCount> last_stall{};
    std::array<u64, CauseCount> window_ns{};
    std::vector<u32> window;
    SlowFrameTracker tracker;
};

std::string FormatCauses(const std::array<u64, CauseCount>& ns, double divisor) {
    std::string text;
    for (size_t i = 0; i < CauseCount; ++i) {
        const double ms = static_cast<double>(ns[i]) / 1e6 / divisor;
        if (AlwaysCounted(static_cast<Cause>(i)) && ms >= 0.1) {
            text += fmt::format(" {}={:.1f}", CauseNames[i], ms);
        }
    }
    return text;
}

State& GetState() {
    static State state;
    return state;
}

u32 Percentile(const std::vector<u32>& sorted, double q) {
    if (sorted.empty()) {
        return 0;
    }
    const size_t index = std::min(sorted.size() - 1, static_cast<size_t>(q * (sorted.size() - 1) + 0.5));
    return sorted[index];
}

std::string Summarize(const State& state) {
    std::vector<u32> sorted = state.window;
    std::sort(sorted.begin(), sorted.end());
    u64 sum = 0;
    u32 over_17 = 0, over_33 = 0, over_50 = 0, over_100 = 0;
    for (const u32 dt : sorted) {
        sum += dt;
        over_17 += dt > 16'700;
        over_33 += dt > 33'400;
        over_50 += dt > 50'000;
        over_100 += dt > 100'000;
    }
    std::string causes;
    for (size_t i = 0; i < CauseCount; ++i) {
        if (state.slow_ns[i] >= 1'000'000) {
            causes += fmt::format(" {}={:.0f}ms/{}fr", CauseNames[i], state.slow_ns[i] / 1e6,
                                  state.slow_frames[i]);
        }
    }
    std::string totals;
    for (size_t i = 0; i < CauseCount; ++i) {
        if (state.window_ns[i] >= 1'000'000) {
            totals += fmt::format(" {}={:.0f}", CauseNames[i], state.window_ns[i] / 1e6);
        }
    }
    return fmt::format(
        "[framestats] presents={} window={}: mean {} us, p50 {}, p95 {}, p99 {}, max {} us; "
        ">16.7ms {}, >33ms {}, >50ms {}, >100ms {}; lost over 16.7ms in >33ms frames {:.0f} ms; "
        "cause ms (total in window):{}; cause ms inside >33ms frames (ms/frames):{}",
        state.presents, sorted.size(), sorted.empty() ? 0 : sum / sorted.size(),
        Percentile(sorted, 0.50), Percentile(sorted, 0.95), Percentile(sorted, 0.99),
        sorted.empty() ? 0 : sorted.back(), over_17, over_33, over_50, over_100,
        state.lost_33_us / 1000.0, totals, causes);
}

void FlushWindow(State& state) {
    LOG_INFO(Core, "{}", Summarize(state));
    state.window.clear();
    state.slow_ns.fill(0);
    state.slow_frames.fill(0);
    state.window_ns.fill(0);
    state.lost_33_us = 0;
    if (state.csv.is_open()) {
        state.csv.flush();
    }
}

}

namespace Detail {
std::atomic<u64> g_present_count{};
std::atomic<u64> g_last_present_ns{};
const bool g_enabled = Env() != nullptr;
const double g_ns_per_tick = NanosecondsPerTick();
std::array<std::atomic<u64>, CauseCount> g_stall_ns{};
std::atomic<u64> g_present_crop{};
}

namespace {

std::array<IdleClock, GuestCores> g_guest_idle{};

u64 SteadyNanoseconds() {
    return static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                std::chrono::steady_clock::now().time_since_epoch())
                                .count());
}

Cause GuestIdleCause(size_t core) {
    return static_cast<Cause>(static_cast<size_t>(Cause::GuestIdle0) + core);
}

void SampleGuest() {
    struct PresentThread {
        std::mutex mutex;
        std::thread::id id{};
        std::optional<ThreadClock> clock;
        u64 at_ns{};
    };
    static PresentThread last;
    std::scoped_lock lock{last.mutex};
    const u64 now = SteadyNanoseconds();
    for (size_t core = 0; core < GuestCores; ++core) {
        AddStall(GuestIdleCause(core), g_guest_idle[core].Sample(now));
    }
    const auto clock = ReadThreadClock();
    const auto id = std::this_thread::get_id();
    if (clock && last.clock && id == last.id) {
        AddStall(Cause::GuestPresentCpu, CpuNanoseconds(*last.clock, *clock, now - last.at_ns));
    }
    last.id = id;
    last.clock = clock;
    last.at_ns = now;
}

void NoteAlwaysOn(std::chrono::steady_clock::time_point now, u64 present) {
    static AlwaysOnState state;
    std::scoped_lock lock{state.mutex};
    std::array<u64, CauseCount> delta{};
    for (size_t i = 0; i < CauseCount; ++i) {
        const u64 total = Detail::g_stall_ns[i].load(std::memory_order_relaxed);
        delta[i] = total - std::exchange(state.last_stall[i], total);
    }
    const auto previous = std::exchange(state.last, now);
    if (!std::exchange(state.started, true)) {
        return;
    }
    const auto to_us = [](auto duration) {
        return std::chrono::duration_cast<std::chrono::microseconds>(duration).count();
    };
    const u32 frame_us = static_cast<u32>(std::clamp<s64>(to_us(now - previous), 0, 3'600'000'000));
    if (const auto slow =
            state.tracker.Note(frame_us, static_cast<u64>(to_us(now.time_since_epoch())))) {
        LOG_INFO(Core, "[frame] slow present {}: {:.1f} ms (median {:.1f}); ms by cause:{}; {} "
                       "slow frames not logged",
                 present, frame_us / 1000.0, slow->median_us / 1000.0, FormatCauses(delta, 1.0),
                 slow->unlogged);
    }
    for (size_t i = 0; i < CauseCount; ++i) {
        state.window_ns[i] += delta[i];
    }
    state.window.push_back(frame_us);
    if (state.window.size() < AlwaysOnWindowPresents) {
        return;
    }
    std::sort(state.window.begin(), state.window.end());
    LOG_INFO(Core, "[frame] last {} presents: p50 {:.1f}, p90 {:.1f}, max {:.1f} ms; mean ms per "
                   "frame by cause:{}",
             state.window.size(), Percentile(state.window, 0.50) / 1000.0,
             Percentile(state.window, 0.90) / 1000.0, state.window.back() / 1000.0,
             FormatCauses(state.window_ns, static_cast<double>(state.window.size())));
    state.window.clear();
    state.window_ns.fill(0);
}

}

GuestIdleScope::GuestIdleScope(size_t core_) : core{core_} {
    if (core < GuestCores) {
        g_guest_idle[core].Begin(SteadyNanoseconds());
    }
}

GuestIdleScope::~GuestIdleScope() {
    if (core < GuestCores) {
        AddStall(GuestIdleCause(core), g_guest_idle[core].End(SteadyNanoseconds()));
    }
}

std::optional<SlowFrameTracker::Slow> SlowFrameTracker::Note(u32 frame_us, u64 now_us) {
    const size_t filled = std::min(count, HISTORY);
    std::optional<Slow> result;
    if (filled >= MIN_HISTORY) {
        std::array<u32, HISTORY> sorted = history;
        const auto middle = sorted.begin() + filled / 2;
        std::nth_element(sorted.begin(), middle, sorted.begin() + filled);
        if (frame_us > MIN_SLOW_US && u64{frame_us} * 5 > u64{*middle} * 7) {
            if (now_us - second_start >= 1'000'000) {
                second_start = now_us;
                lines = 0;
            }
            if (lines < LINES_PER_SECOND) {
                ++lines;
                result = Slow{*middle, std::exchange(unlogged, 0)};
            } else {
                ++unlogged;
            }
        }
    }
    history[count++ % HISTORY] = frame_us;
    return result;
}

void NotePresentCrop(u32 width, u32 height) {
    if (Detail::g_enabled) {
        Detail::g_present_crop.store(u64{width} << 32 | height, std::memory_order_relaxed);
    }
}

u64 NoteGuestPresent(std::chrono::steady_clock::time_point now) {
    const u64 ns = static_cast<u64>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(now.time_since_epoch()).count());
    Detail::g_last_present_ns.store(ns, std::memory_order_relaxed);
    return Detail::g_present_count.fetch_add(1, std::memory_order_relaxed) + 1;
}

void OnPresent(std::chrono::steady_clock::time_point now) {
    const u64 present = NoteGuestPresent(now);
    SampleGuest();
    NoteAlwaysOn(now, present);
    if (!Detail::g_enabled) {
        return;
    }
    State& state = GetState();
    std::scoped_lock lock{state.mutex};
    std::array<u64, CauseCount> stall{};
    for (size_t i = 0; i < CauseCount; ++i) {
        stall[i] = Detail::g_stall_ns[i].load(std::memory_order_relaxed);
    }
    ++state.presents;
    if (!state.started) {
        state.started = true;
        state.first = now;
        state.last = now;
        state.last_stall = stall;
        const char* env = Env();
        if (env != nullptr && std::strcmp(env, "1") != 0) {
            state.csv.open(env, std::ios::trunc);
            if (state.csv) {
                state.csv << "present,t_ms,dt_us";
                for (const char* name : CauseNames) {
                    state.csv << ',' << name;
                }
                state.csv << ",crop_width,crop_height\n";
            } else {
                LOG_ERROR(Core, "[framestats] cannot open {}", env);
            }
        }
        LOG_INFO(Core, "[framestats] enabled{}", state.csv.is_open() ? fmt::format(", csv {}", env) : "");
        return;
    }
    const u32 dt_us = static_cast<u32>(
        std::chrono::duration_cast<std::chrono::microseconds>(now - state.last).count());
    std::array<u64, CauseCount> delta{};
    for (size_t i = 0; i < CauseCount; ++i) {
        delta[i] = stall[i] - state.last_stall[i];
        state.window_ns[i] += delta[i];
    }
    state.last = now;
    state.last_stall = stall;
    state.window.push_back(dt_us);
    if (dt_us > 33'400) {
        state.lost_33_us += dt_us - 16'700;
        for (size_t i = 0; i < CauseCount; ++i) {
            state.slow_ns[i] += delta[i];
            state.slow_frames[i] += delta[i] * 4 >= static_cast<u64>(dt_us) * 1000;
        }
    }
    if (state.csv.is_open()) {
        state.csv << state.presents << ','
                  << std::chrono::duration_cast<std::chrono::milliseconds>(now - state.first).count()
                  << ',' << dt_us;
        for (size_t i = 0; i < CauseCount; ++i) {
            state.csv << ',' << delta[i] / 1000;
        }
        const u64 crop = Detail::g_present_crop.load(std::memory_order_relaxed);
        state.csv << ',' << (crop >> 32) << ',' << static_cast<u32>(crop) << '\n';
        if (state.presents % 8 == 0 || dt_us > 33'333) {
            state.csv.flush();
        }
    }
    if (state.window.size() >= WindowPresents) {
        FlushWindow(state);
    }
}

u64 PresentCount() {
    return Detail::g_present_count.load(std::memory_order_relaxed);
}

u64 LastPresentNs() noexcept {
    return Detail::g_last_present_ns.load(std::memory_order_relaxed);
}



void DumpNow(const std::filesystem::path& directory) {
    if (!Detail::g_enabled) {
        return;
    }
    State& state = GetState();
    std::string text;
    {
        std::scoped_lock lock{state.mutex};
        text = Summarize(state);
        text += fmt::format("\npresents since start: {}, since start {:.1f} s\n", state.presents,
                            std::chrono::duration<double>(state.last - state.first).count());
        text += "stall time since start (ms):";
        for (size_t i = 0; i < CauseCount; ++i) {
            const u64 ns = Detail::g_stall_ns[i].load(std::memory_order_relaxed);
            text += fmt::format(" {}={:.0f}", CauseNames[i], ns / 1e6);
        }
        text += "\ncurrent window frame times (us), histogram bucket upper bound: count\n";
        constexpr std::array<u32, 8> bounds{8'000, 12'000, 16'700, 20'000, 25'000, 33'400, 50'000, 100'000};
        std::array<u32, bounds.size() + 1> counts{};
        for (const u32 dt : state.window) {
            size_t bucket = 0;
            while (bucket < bounds.size() && dt > bounds[bucket]) {
                ++bucket;
            }
            ++counts[bucket];
        }
        for (size_t i = 0; i < counts.size(); ++i) {
            text += i < bounds.size() ? fmt::format("  <= {}: {}\n", bounds[i], counts[i])
                                      : fmt::format("  > {}: {}\n", bounds.back(), counts[i]);
        }
    }
    LOG_INFO(Core, "[diag] stats:\n{}", text);
    const std::filesystem::path path = directory / "frame-stats.txt";
    std::ofstream out{path, std::ios::trunc};
    out << text;
    out.close();
    if (!out) {
        LOG_ERROR(Core, "[diag] cannot write stats to {}", path.string());
        return;
    }
    LOG_INFO(Core, "[diag] stats written to {}", path.string());
}

}
