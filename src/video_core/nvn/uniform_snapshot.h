// SPDX-FileCopyrightText: Copyright (c) 2026 jhaizhou (d2r_gfx)
// SPDX-FileCopyrightText: Copyright (c) 2026 MacNativeGames contributors
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later AND MIT


#pragma once

#include <array>
#include <atomic>
#include <map>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

#include "common/common_types.h"
#include "common/container/unordered_map.h"
#include "video_core/nvn/guest_memory.h"
#include "video_core/nvn/sink.h"

namespace VideoCommon::Nvn {

enum class UniformSnapshotMode : u32 {
    Off = 0,
    Strict = 1,
    CpuOnly = 2,
};

struct UniformBindingRange {
    u64 begin;
    u64 end;
    u64 pool_begin{};
    u64 bindings{1};
};

class UniformSnapshotShared {
public:
    void Reset(UniformSnapshotMode mode);
    [[nodiscard]] UniformSnapshotMode Mode() const noexcept {
        return mode.load(std::memory_order_relaxed);
    }
    void NoteGpuWrite(u64 begin, u64 end);
    void Forget(u64 begin, u64 end);
    u64 ExcludeGpuWritten(std::vector<UniformBindingRange>& ranges) const;
    [[nodiscard]] size_t Runs() const;
    [[nodiscard]] u64 ForgetEpoch() const noexcept {
        return forget_epoch.load(std::memory_order_acquire);
    }

private:
    std::atomic<UniformSnapshotMode> mode{UniformSnapshotMode::Off};
    std::atomic<u64> forget_epoch{1};
    mutable std::mutex mutex;
    std::map<u64, u64> written;
};

[[nodiscard]] UniformSnapshotShared& SharedUniformSnapshot();

struct UniformSnapshotPool {
    u64 end{};
    u64 track_id{};
    bool track_tried{};
    std::shared_ptr<const std::atomic<u64>> write_epoch;
    u64 epoch_clean{};
};
using UniformSnapshotPools = std::map<u64, UniformSnapshotPool>;

struct UniformSnapshotPageState {
    u64 written{};
    u64 checked{};
    u64 armed_at{};
    u64 unwatched_until{};
    u32 quick_rewrites{};
};

inline constexpr u64 UNIFORM_SNAPSHOT_QUICK_REWRITE = 4;
inline constexpr u32 UNIFORM_SNAPSHOT_REWRITES_TO_UNWATCH = 4;
inline constexpr u64 UNIFORM_SNAPSHOT_UNWATCHED_PRESENTS = 48;
inline constexpr u64 UNIFORM_SNAPSHOT_PROBE_SLOTS = 64;

struct UniformSnapshotCpuPages {
    Common::unordered_map<u64, UniformSnapshotPageState> written;
    std::array<std::vector<u64>, UNIFORM_SNAPSHOT_PROBE_SLOTS> probes;
    std::vector<u64> rearm;
    u64 last_probe{};
    u64 presents{};
    u64 last_rearm_presents{};
};

struct UniformSnapshotScratch {
    std::vector<UniformBindingRange> ranges;
    std::vector<UniformBindingRange> sort_tmp;
    std::array<u32, 4096> recent{};
    std::vector<std::pair<u64, u64>> runs;
};

struct UniformSnapshotTotals {
    u64 bindings{};
    u64 not_cpu{};
    u64 gpu_written{};
    u64 ranges{};
    u64 bytes{};
};

struct RecordHeader;

class UniformBindingCollector {
public:
    UniformBindingCollector(UniformSnapshotScratch& scratch, UniformSnapshotTotals& totals);
    void Add(const RecordHeader* header);
    void AddStorage(const RecordHeader* header);
    bool storage{};

private:
    std::vector<UniformBindingRange>& ranges;
    u64& bindings;
    decltype(UniformSnapshotScratch::recent)& recent;
};

inline constexpr u64 UNIFORM_SNAPSHOT_MERGE_GAP = 256;
inline constexpr u64 UNIFORM_SNAPSHOT_MERGE_LIMIT = 64 * 1024;
inline constexpr u64 UNIFORM_SNAPSHOT_MAX_BINDING = 64 * 1024;
inline constexpr u64 STORAGE_SNAPSHOT_MAX_BINDING = 1024 * 1024;

void RearmUniformSnapshotPools(UniformSnapshotPools& pools, UniformSnapshotCpuPages& cpu,
                               GuestMemory& memory, std::vector<std::pair<u64, u64>>& runs,
                               u64 stamp_presents);

[[nodiscard]] std::shared_ptr<UniformSnapshot> CaptureUniformSnapshot(
    UniformSnapshotPools& pools, UniformSnapshotCpuPages& cpu, const UniformSnapshotShared& shared,
    GuestMemory& memory, u64 completed_seq, UniformSnapshotScratch& scratch,
    UniformSnapshotTotals& totals);

[[nodiscard]] std::shared_ptr<UniformSnapshot> CaptureUniformSnapshot(
    const std::vector<std::vector<u64>>& lists, UniformSnapshotPools& pools,
    UniformSnapshotCpuPages& cpu, const UniformSnapshotShared& shared, GuestMemory& memory,
    u64 completed_seq, UniformSnapshotScratch& scratch, UniformSnapshotTotals& totals);

}
