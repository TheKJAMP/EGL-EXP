// SPDX-FileCopyrightText: Copyright 2026 Vortex727 (FUKKO)
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <filesystem>
#include <optional>

#include "common/common_types.h"
#include "common/thread_cpu_clock.h"

#if defined(__x86_64__) || defined(_M_X64)
#ifdef _MSC_VER
#include <intrin.h>
#else
#include <x86intrin.h>
#endif
#endif

namespace Common::FrameStats {

enum class Cause : u32 {
    GuestAcquireWait,
    GuestSyncWait,
    GuestPace,
    LegacyFence,
    LegacyComposite,
    PipelineCompile,
    PoolBacking,
    RawTableRebuild,
    TextureUpload,
    CoherencyCheck,
    HeldBack,
    ReplayExecute,
    QueueSubmit,
    PresentBlit,
    PresentIdle,
    PresentAcquire,
    DrawPipeline,
    BuildDescriptors,
    PreparePass,
    MirrorWriteback,
    PresentHandOver,
    EncodeWait,
    EncodeInline,
    GuestSubmitCall,
    GuestExpand,
    GuestUniformCollect,
    GuestSnapshot,
    GuestSnapshotCopy,
    GuestSubmitRest,
    GuestRearm,
    ImageCreate,
    ImageTrim,
    UploadBind,
    UploadBuffers,
    UploadFill,
    UploadGpuWait,
    UploadJoin,
    ReplayCpu,
    ReplayDraw,
    ReplayDispatch,
    ReplayCopy,
    ReplaySync,
    ReplaySubmit,
    GuestPresentCpu,
    JitCompile,
    JitWait,
    FileRead,
    VramAllocate,
    VramFree,
    GuestIdle0,
    GuestIdle1,
    GuestIdle2,
    GuestIdle3,
    GuestIdle4,
    GuestIdle5,
    Count,
};

constexpr std::array<const char*, static_cast<size_t>(Cause::Count)> CauseNames{
    "guest_acquire", "guest_syncwait", "guest_pace",     "legacy_fence", "legacy_composite",
    "pipeline",      "pool_backing",   "raw_table",      "tex_upload",   "coherency",
    "held_back",     "replay_exec",    "queue_submit",   "present_blit", "present_idle",
    "present_acquire", "draw_pipeline", "descriptors", "prepare_pass", "mirror_writeback",
    "present_handover", "encode_wait", "encode_inline",
    "guest_submit_call", "guest_expand", "guest_uniform_collect", "guest_snapshot",
    "guest_snapshot_copy", "guest_submit_rest", "guest_rearm",
    "image_create", "image_trim", "upload_bind", "upload_buffers", "upload_fill",
    "upload_gpu_wait", "upload_join",
    "replay_cpu", "replay_draw", "replay_dispatch", "replay_copy", "replay_sync",
    "replay_submit", "guest_present_cpu", "jit_compile", "jit_wait", "file_read",
    "vram_alloc", "vram_free", "guest_idle0", "guest_idle1", "guest_idle2",
    "guest_idle3", "guest_idle4", "guest_idle5",
};

namespace Detail {
extern const bool g_enabled;
extern std::array<std::atomic<u64>, static_cast<size_t>(Cause::Count)> g_stall_ns;
extern const double g_ns_per_tick;

[[nodiscard]] inline u64 Ticks() {
#if defined(__x86_64__) || defined(_M_X64)
    return __rdtsc();
#else
    return static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                std::chrono::steady_clock::now().time_since_epoch())
                                .count());
#endif
}
}

[[nodiscard]] inline bool Enabled() {
    return Detail::g_enabled;
}

[[nodiscard]] constexpr bool AlwaysCounted(Cause cause) {
    switch (cause) {
    case Cause::GuestAcquireWait:
    case Cause::GuestSyncWait:
    case Cause::GuestPace:
    case Cause::GuestSubmitCall:
    case Cause::GuestSnapshot:
    case Cause::PipelineCompile:
    case Cause::PoolBacking:
    case Cause::RawTableRebuild:
    case Cause::TextureUpload:
    case Cause::ReplayExecute:
    case Cause::QueueSubmit:
    case Cause::PresentBlit:
    case Cause::PresentAcquire:
    case Cause::EncodeWait:
    case Cause::ImageCreate:
    case Cause::ImageTrim:
    case Cause::UploadBind:
    case Cause::UploadBuffers:
    case Cause::UploadFill:
    case Cause::UploadGpuWait:
    case Cause::UploadJoin:
    case Cause::ReplayCpu:
    case Cause::ReplayDraw:
    case Cause::ReplayDispatch:
    case Cause::ReplayCopy:
    case Cause::ReplaySync:
    case Cause::ReplaySubmit:
    case Cause::GuestPresentCpu:
    case Cause::JitCompile:
    case Cause::JitWait:
    case Cause::FileRead:
    case Cause::VramAllocate:
    case Cause::VramFree:
    case Cause::GuestIdle0:
    case Cause::GuestIdle1:
    case Cause::GuestIdle2:
    case Cause::GuestIdle3:
    case Cause::GuestIdle4:
    case Cause::GuestIdle5:
        return true;
    default:
        return false;
    }
}

inline void AddStall(Cause cause, u64 ns) {
    if (Detail::g_enabled || AlwaysCounted(cause)) {
        Detail::g_stall_ns[static_cast<size_t>(cause)].fetch_add(ns, std::memory_order_relaxed);
    }
}

class Scope {
public:
    explicit Scope(Cause cause_)
        : cause{cause_}, active{Detail::g_enabled || AlwaysCounted(cause_)} {
        if (active) {
            start = Now();
        }
    }
    ~Scope() {
        if (active) {
            const double scale = Detail::g_enabled ? Detail::g_ns_per_tick : 1.0;
            AddStall(cause, static_cast<u64>(static_cast<double>(Now() - start) * scale));
        }
    }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;

private:
    [[nodiscard]] static u64 Now() {
        return Detail::g_enabled
                   ? Detail::Ticks()
                   : static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                          std::chrono::steady_clock::now().time_since_epoch())
                                          .count());
    }

    Cause cause;
    bool active;
    u64 start{};
};

class AlwaysOnStall {
public:
    explicit AlwaysOnStall(Cause cause_) : cause{cause_} {}
    ~AlwaysOnStall() {
        if (!Detail::g_enabled) {
            AddStall(cause, static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                                 std::chrono::steady_clock::now() - start)
                                                 .count()));
        }
    }
    AlwaysOnStall(const AlwaysOnStall&) = delete;
    AlwaysOnStall& operator=(const AlwaysOnStall&) = delete;

private:
    Cause cause;
    std::chrono::steady_clock::time_point start{std::chrono::steady_clock::now()};
};

class CpuScope {
public:
    explicit CpuScope(Cause cause_) : cause{cause_}, before{ReadThreadClock()} {}
    ~CpuScope() {
        const auto after = ReadThreadClock();
        if (before && after) {
            AddStall(cause,
                     CpuNanoseconds(*before, *after,
                                    static_cast<u64>(
                                        std::chrono::duration_cast<std::chrono::nanoseconds>(
                                            std::chrono::steady_clock::now() - start)
                                            .count())));
        }
    }
    CpuScope(const CpuScope&) = delete;
    CpuScope& operator=(const CpuScope&) = delete;

private:
    Cause cause;
    std::chrono::steady_clock::time_point start{std::chrono::steady_clock::now()};
    std::optional<ThreadClock> before;
};

class IdleClock {
public:
    void Begin(u64 now_ns) {
        since.store(now_ns, std::memory_order_relaxed);
    }
    [[nodiscard]] u64 End(u64 now_ns) {
        return Elapsed(since.exchange(0, std::memory_order_relaxed), now_ns);
    }
    [[nodiscard]] u64 Sample(u64 now_ns) {
        u64 begin = since.load(std::memory_order_relaxed);
        if (begin == 0 || begin >= now_ns ||
            !since.compare_exchange_strong(begin, now_ns, std::memory_order_relaxed)) {
            return 0;
        }
        return now_ns - begin;
    }

private:
    [[nodiscard]] static u64 Elapsed(u64 begin, u64 now_ns) {
        return begin != 0 && now_ns > begin ? now_ns - begin : 0;
    }

    std::atomic<u64> since{};
};

constexpr size_t GuestCores = 6;

class GuestIdleScope {
public:
    explicit GuestIdleScope(size_t core_);
    ~GuestIdleScope();
    GuestIdleScope(const GuestIdleScope&) = delete;
    GuestIdleScope& operator=(const GuestIdleScope&) = delete;

private:
    size_t core;
};

class SlowFrameTracker {
public:
    struct Slow {
        u32 median_us;
        u32 unlogged;
    };

    [[nodiscard]] std::optional<Slow> Note(u32 frame_us, u64 now_us);

private:
    static constexpr size_t HISTORY = 128;
    static constexpr size_t MIN_HISTORY = 32;
    static constexpr u32 MIN_SLOW_US = 8'000;
    static constexpr u32 LINES_PER_SECOND = 6;

    std::array<u32, HISTORY> history{};
    size_t count{};
    u64 second_start{};
    u32 lines{};
    u32 unlogged{};
};

void NotePresentCrop(u32 width, u32 height);
void OnPresent(std::chrono::steady_clock::time_point now);
u64 NoteGuestPresent(std::chrono::steady_clock::time_point now);
[[nodiscard]] u64 PresentCount();
[[nodiscard]] u64 LastPresentNs() noexcept;

void DumpNow(const std::filesystem::path& directory);

}
