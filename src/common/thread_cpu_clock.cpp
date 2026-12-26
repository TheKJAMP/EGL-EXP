// SPDX-FileCopyrightText: Copyright 2026 Eglantine Emulator Project
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
// Ported from https://github.com/zortos293/Lichii/pull/1016

#include "common/thread_cpu_clock.h"

#ifdef _WIN32
#include <windows.h>
#if defined(__x86_64__) || defined(_M_X64)
#ifdef _MSC_VER
#include <intrin.h>
#else
#include <x86intrin.h>
#endif
#endif
#elif defined(__linux__)
#include <time.h>
#endif

namespace Common {

std::optional<u64> CurrentThreadCpuTimeNs() {
#ifdef _WIN32
    FILETIME creation{}, exit{}, kernel{}, user{};
    if (!GetThreadTimes(GetCurrentThread(), &creation, &exit, &kernel, &user)) {
        return std::nullopt;
    }
    const u64 kernel_ticks = (u64{kernel.dwHighDateTime} << 32) | kernel.dwLowDateTime;
    const u64 user_ticks = (u64{user.dwHighDateTime} << 32) | user.dwLowDateTime;
    return (kernel_ticks + user_ticks) * 100;
#elif defined(__linux__)
    timespec time{};
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &time) != 0) {
        return std::nullopt;
    }
    return static_cast<u64>(time.tv_sec) * 1'000'000'000 + static_cast<u64>(time.tv_nsec);
#else
    return std::nullopt;
#endif
}

std::optional<ThreadClock> ReadThreadClock() {
#if defined(_WIN32) && (defined(__x86_64__) || defined(_M_X64))
    ULONG64 cycles{};
    if (!QueryThreadCycleTime(GetCurrentThread(), &cycles)) {
        return std::nullopt;
    }
    return ThreadClock{.cpu = cycles, .reference = __rdtsc()};
#elif defined(__linux__)
    const auto cpu = CurrentThreadCpuTimeNs();
    timespec time{};
    if (!cpu || clock_gettime(CLOCK_MONOTONIC, &time) != 0) {
        return std::nullopt;
    }
    return ThreadClock{
        .cpu = *cpu,
        .reference =
            static_cast<u64>(time.tv_sec) * 1'000'000'000 + static_cast<u64>(time.tv_nsec),
    };
#else
    return std::nullopt;
#endif
}

u64 CpuNanoseconds(const ThreadClock& before, const ThreadClock& after, u64 wall_ns) {
    if (after.cpu <= before.cpu || after.reference <= before.reference) {
        return 0;
    }
    const double share = static_cast<double>(after.cpu - before.cpu) /
                         static_cast<double>(after.reference - before.reference);
    return share >= 1.0 ? wall_ns : static_cast<u64>(static_cast<double>(wall_ns) * share);
}

}
