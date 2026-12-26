// SPDX-FileCopyrightText: Copyright (c) 2026 jhaizhou (d2r_gfx)
// SPDX-FileCopyrightText: Copyright (c) 2026 MacNativeGames contributors
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later AND MIT

#include <algorithm>
#include <array>
#include <mutex>
#include <span>

#include "common/frame_stats.h"
#include "video_core/nvn/record.h"
#include "video_core/nvn/uniform_snapshot.h"
#include "video_core/nvn_draw_probe.h"

namespace VideoCommon::Nvn {
namespace {

using Range = UniformBindingRange;

class SnapshotRecycler {
public:
    std::shared_ptr<UniformSnapshot> Acquire() {
        std::unique_ptr<UniformSnapshot> object;
        {
            std::scoped_lock lock{mutex};
            if (!free_list.empty()) {
                object = std::move(free_list.back());
                free_list.pop_back();
            }
        }
        if (!object) {
            object = std::make_unique<UniformSnapshot>();
        }
        object->ranges.clear();
        object->completed_seq = 0;
        return {object.release(), [this](UniformSnapshot* returned) { Release(returned); }};
    }

private:
    static constexpr size_t KEEP = 8;

    void Release(UniformSnapshot* returned) {
        std::unique_ptr<UniformSnapshot> object{returned};
        std::scoped_lock lock{mutex};
        if (free_list.size() < KEEP) {
            free_list.push_back(std::move(object));
        }
    }

    std::mutex mutex;
    std::vector<std::unique_ptr<UniformSnapshot>> free_list;
};

SnapshotRecycler& Recycler() {
    static auto* const recycler = new SnapshotRecycler;
    return *recycler;
}

void SortRanges(std::vector<Range>& ranges, std::vector<Range>& tmp) {
    const size_t n = ranges.size();
    if (n <= 32) {
        std::sort(ranges.begin(), ranges.end(),
                  [](const Range& a, const Range& b) { return a.begin < b.begin; });
        return;
    }
    u64 any = 0;
    u64 all = ~u64{0};
    for (const Range& range : ranges) {
        any |= range.begin;
        all &= range.begin;
    }
    const u64 vary = any ^ all;
    tmp.resize(n);
    Range* src = ranges.data();
    Range* dst = tmp.data();
    for (u32 shift = 0; shift < 64; shift += 8) {
        if (((vary >> shift) & 0xFF) == 0) {
            continue;
        }
        std::array<size_t, 257> count{};
        for (size_t i = 0; i < n; ++i) {
            ++count[((src[i].begin >> shift) & 0xFF) + 1];
        }
        for (size_t b = 0; b < 256; ++b) {
            count[b + 1] += count[b];
        }
        for (size_t i = 0; i < n; ++i) {
            dst[count[(src[i].begin >> shift) & 0xFF]++] = src[i];
        }
        std::swap(src, dst);
    }
    if (src != ranges.data()) {
        ranges.swap(tmp);
    }
}

constexpr u64 PAGE_BITS = 12;
constexpr u64 PAGE_SIZE = u64{1} << PAGE_BITS;

void AssignPools(std::vector<Range>& ranges, const UniformSnapshotPools& pools) {
    size_t kept = 0;
    u64 pool_begin = 1;
    u64 pool_end = 0;
    for (const Range& range : ranges) {
        if (range.begin < pool_begin || range.begin >= pool_end) {
            auto it = pools.upper_bound(range.begin);
            if (it == pools.begin()) {
                continue;
            }
            --it;
            if (range.begin >= it->second.end) {
                continue;
            }
            pool_begin = it->first;
            pool_end = it->second.end;
        }
        ranges[kept++] = {range.begin, (std::min)(range.end, pool_end), pool_begin, range.bindings};
    }
    ranges.resize(kept);
}

void MarkWrittenRuns(const std::vector<std::pair<u64, u64>>& runs, UniformSnapshotCpuPages& cpu,
                     u64 stamp) {
    for (const auto& [begin, end] : runs) {
        for (u64 page = begin >> PAGE_BITS; page < (end >> PAGE_BITS); ++page) {
            cpu.written[page].written = stamp;
        }
    }
}

void ArmPages(GuestMemory& memory, u64 track_id, std::span<const u64> pages) {
    size_t i = 0;
    while (i < pages.size()) {
        size_t j = i + 1;
        while (j < pages.size() && pages[j] == pages[j - 1] + 1) {
            ++j;
        }
        memory.Arm(track_id, pages[i] << PAGE_BITS, u64{j - i} << PAGE_BITS);
        i = j;
    }
}

void WatchExpiredPages(UniformSnapshotPools& pools, UniformSnapshotCpuPages& cpu,
                       GuestMemory& memory, u64 stamp) {
    if (stamp <= cpu.last_probe) {
        return;
    }
    const u64 first = stamp - (std::min)(stamp - cpu.last_probe, UNIFORM_SNAPSHOT_PROBE_SLOTS) + 1;
    cpu.last_probe = stamp;
    cpu.rearm.clear();
    for (u64 present = first; present <= stamp; ++present) {
        std::vector<u64>& slot = cpu.probes[present % UNIFORM_SNAPSHOT_PROBE_SLOTS];
        for (const u64 page : slot) {
            const auto it = cpu.written.find(page);
            if (it == cpu.written.end() || it->second.unwatched_until == 0 ||
                it->second.unwatched_until > stamp) {
                continue;
            }
            it->second.unwatched_until = 0;
            it->second.written = stamp;
            it->second.armed_at = stamp;
            cpu.rearm.push_back(page);
        }
        slot.clear();
    }
    std::ranges::sort(cpu.rearm);
    const std::span<const u64> pages{cpu.rearm};
    size_t i = 0;
    while (i < pages.size()) {
        auto pool = pools.upper_bound(pages[i] << PAGE_BITS);
        if (pool == pools.begin()) {
            ++i;
            continue;
        }
        --pool;
        size_t j = i;
        while (j < pages.size() && (pages[j] << PAGE_BITS) < pool->second.end) {
            ++j;
        }
        if (j == i) {
            ++i;
            continue;
        }
        if (pool->second.track_id != 0) {
            ArmPages(memory, pool->second.track_id, pages.subspan(i, j - i));
        }
        i = j;
    }
}

void SortWrittenPages(const std::vector<std::pair<u64, u64>>& runs, UniformSnapshotCpuPages& cpu,
                      u64 stamp) {
    cpu.rearm.clear();
    for (const auto& [begin, end] : runs) {
        for (u64 page = begin >> PAGE_BITS; page < (end >> PAGE_BITS); ++page) {
            UniformSnapshotPageState& state = cpu.written[page];
            state.written = stamp;
            if (stamp - state.armed_at > UNIFORM_SNAPSHOT_QUICK_REWRITE) {
                state.quick_rewrites = 0;
            } else if (state.quick_rewrites < UNIFORM_SNAPSHOT_REWRITES_TO_UNWATCH) {
                ++state.quick_rewrites;
            }
            if (state.quick_rewrites < UNIFORM_SNAPSHOT_REWRITES_TO_UNWATCH) {
                state.armed_at = stamp;
                cpu.rearm.push_back(page);
                continue;
            }
            state.unwatched_until = stamp + UNIFORM_SNAPSHOT_UNWATCHED_PRESENTS + page % 8;
            cpu.probes[state.unwatched_until % UNIFORM_SNAPSHOT_PROBE_SLOTS].push_back(page);
        }
    }
}

}

void RearmUniformSnapshotPools(UniformSnapshotPools& pools, UniformSnapshotCpuPages& cpu,
                               GuestMemory& memory, std::vector<std::pair<u64, u64>>& runs,
                               u64 stamp_presents) {
    const bool can_unwatch = memory.SupportsDisarmWritten();
    if (can_unwatch) {
        WatchExpiredPages(pools, cpu, memory, stamp_presents);
    }
    for (auto& [pool_begin, pool] : pools) {
        if (pool.track_id == 0) {
            continue;
        }
        u64 ep = 0;
        if (pool.write_epoch) {
            ep = pool.write_epoch->load(std::memory_order_acquire);
            if (ep == pool.epoch_clean) {
                continue;
            }
        }
        runs.clear();
        if (can_unwatch) {
            memory.DisarmWritten(pool.track_id, pool_begin, pool.end - pool_begin, runs);
            SortWrittenPages(runs, cpu, stamp_presents);
            ArmPages(memory, pool.track_id, cpu.rearm);
        } else {
            memory.TakeWritten(pool.track_id, pool_begin, pool.end - pool_begin, runs);
            MarkWrittenRuns(runs, cpu, stamp_presents);
        }
        if (pool.write_epoch) {
            pool.epoch_clean = ep;
        }
    }
}

namespace {

u64 KeepCpuWritten(std::vector<Range>& ranges, UniformSnapshotPools& pools,
                   UniformSnapshotCpuPages& cpu, GuestMemory& memory,
                   std::vector<std::pair<u64, u64>>& runs) {
    if (cpu.last_rearm_presents != cpu.presents) {
        RearmUniformSnapshotPools(pools, cpu, memory, runs, cpu.last_rearm_presents + 1);
        cpu.last_rearm_presents = cpu.presents;
    }
    const u64 current_present = cpu.presents + 1;
    const u64 recent = cpu.presents;
    size_t i = 0;
    while (i < ranges.size()) {
        const u64 pool_begin = ranges[i].pool_begin;
        UniformSnapshotPool& pool = pools.find(pool_begin)->second;
        if (!pool.track_tried) {
            pool.track_tried = true;
            pool.track_id = memory.Track(pool_begin, pool.end - pool_begin);
            if (pool.track_id != 0) {
                pool.write_epoch = memory.WriteEpoch(pool.track_id);
                pool.epoch_clean =
                    pool.write_epoch ? pool.write_epoch->load(std::memory_order_acquire) : 0;
            }
        }
        const u64 first = ranges[i].begin >> PAGE_BITS;
        u64 last = (ranges[i].end - 1) >> PAGE_BITS;
        size_t j = i + 1;
        while (j < ranges.size() && ranges[j].pool_begin == pool_begin &&
               (ranges[j].begin >> PAGE_BITS) <= last + 1) {
            last = (std::max)(last, (ranges[j].end - 1) >> PAGE_BITS);
            ++j;
        }
        if (pool.track_id != 0) {
            const u64 cur_epoch =
                pool.write_epoch ? pool.write_epoch->load(std::memory_order_acquire) : 0;
            const bool epoch_unchanged = pool.write_epoch && cur_epoch == pool.epoch_clean;
            u64 arm_from = 0;
            u64 arm_count = 0;
            u64 need_first = ~u64{0};
            u64 need_last = 0;
            const auto flush_arm = [&] {
                if (arm_count != 0) {
                    memory.Arm(pool.track_id, arm_from << PAGE_BITS, arm_count << PAGE_BITS);
                    arm_count = 0;
                }
            };
            for (u64 page = first; page <= last; ++page) {
                const auto [it, inserted] =
                    cpu.written.try_emplace(page, UniformSnapshotPageState{});
                if (inserted) {
                    it->second.armed_at = cpu.presents;
                    if (pool.write_epoch) {
                        it->second.checked = cur_epoch;
                    }
                    if (arm_count == 0 || arm_from + arm_count != page) {
                        flush_arm();
                        arm_from = page;
                    }
                    ++arm_count;
                } else if (it->second.unwatched_until == 0 &&
                           it->second.written < current_present && !epoch_unchanged &&
                           (!pool.write_epoch || it->second.checked != cur_epoch)) {
                    if (pool.write_epoch) {
                        it->second.checked = cur_epoch;
                    }
                    need_first = (std::min)(need_first, page);
                    need_last = page;
                }
            }
            flush_arm();
            if (need_first <= need_last) {
                runs.clear();
                memory.PeekWritten(pool.track_id, need_first << PAGE_BITS,
                                   (need_last - need_first + 1) << PAGE_BITS, runs);
                MarkWrittenRuns(runs, cpu, current_present);
            }
        }
        i = j;
    }
    size_t kept = 0;
    u64 last_pool_begin = ~u64{0};
    bool last_tracked = false;
    u64 checked_end = 0;
    bool blocked = false;
    u64 dropped = 0;
    for (const Range& range : ranges) {
        if (range.pool_begin != last_pool_begin) {
            last_pool_begin = range.pool_begin;
            last_tracked = pools.find(last_pool_begin)->second.track_id != 0;
            checked_end = 0;
            blocked = false;
        }
        if (last_tracked) {
            const u64 first = range.begin >> PAGE_BITS;
            const u64 last = (range.end - 1) >> PAGE_BITS;
            if (first > checked_end) {
                checked_end = first;
                blocked = false;
            }
            while (!blocked && checked_end <= last) {
                const auto it = cpu.written.find(checked_end);
                if (it == cpu.written.end() ||
                    (it->second.unwatched_until == 0 &&
                     (it->second.written == 0 || it->second.written < recent))) {
                    blocked = true;
                    break;
                }
                ++checked_end;
            }
            if (checked_end <= last) {
                dropped += range.bindings;
                continue;
            }
        }
        ranges[kept++] = range;
    }
    ranges.resize(kept);
    return dropped;
}

void MergeRanges(std::vector<Range>& ranges) {
    size_t kept = 0;
    for (size_t i = 0; i < ranges.size(); ++i) {
        const Range range = ranges[i];
        if (kept != 0) {
            Range& last = ranges[kept - 1];
            if (last.pool_begin == range.pool_begin &&
                range.begin <= last.end + UNIFORM_SNAPSHOT_MERGE_GAP) {
                if (range.end <= last.end) {
                    continue;
                }
                if (range.begin < last.end ||
                    range.end - last.begin <= UNIFORM_SNAPSHOT_MERGE_LIMIT) {
                    last.end = range.end;
                    continue;
                }
            }
        }
        ranges[kept++] = range;
    }
    ranges.resize(kept);
}

}


void UniformSnapshotShared::Reset(UniformSnapshotMode mode_) {
    std::scoped_lock lock{mutex};
    forget_epoch.fetch_add(1, std::memory_order_release);
    written.clear();
    mode.store(mode_, std::memory_order_relaxed);
}

void UniformSnapshotShared::NoteGpuWrite(u64 begin, u64 end) {
    if (end <= begin) {
        return;
    }
    begin &= ~(PAGE_SIZE - 1);
    end = (end + PAGE_SIZE - 1) & ~(PAGE_SIZE - 1);
    std::scoped_lock lock{mutex};
    auto it = written.upper_bound(begin);
    if (it != written.begin()) {
        const auto previous = std::prev(it);
        if (previous->second >= begin) {
            if (previous->second >= end) {
                return;
            }
            begin = previous->first;
            it = written.erase(previous);
        }
    }
    while (it != written.end() && it->first <= end) {
        end = (std::max)(end, it->second);
        it = written.erase(it);
    }
    written.emplace(begin, end);
}

void UniformSnapshotShared::Forget(u64 begin, u64 end) {
    std::scoped_lock lock{mutex};
    forget_epoch.fetch_add(1, std::memory_order_release);
    std::vector<std::pair<u64, u64>> keep;
    auto it = written.upper_bound(begin);
    if (it != written.begin()) {
        --it;
    }
    while (it != written.end() && it->first < end) {
        if (it->second <= begin) {
            ++it;
            continue;
        }
        if (it->first < begin) {
            keep.emplace_back(it->first, begin);
        }
        if (it->second > end) {
            keep.emplace_back(end, it->second);
        }
        it = written.erase(it);
    }
    written.insert(keep.begin(), keep.end());
}

u64 UniformSnapshotShared::ExcludeGpuWritten(std::vector<UniformBindingRange>& ranges) const {
    std::scoped_lock lock{mutex};
    if (written.empty()) {
        return 0;
    }
    auto next = written.begin();
    u64 dropped = 0;
    u64 previous_end = 0;
    size_t kept = 0;
    for (const Range& range : ranges) {
        const u64 begin = range.begin & ~(PAGE_SIZE - 1);
        const u64 end = (range.end + PAGE_SIZE - 1) & ~(PAGE_SIZE - 1);
        if (next != written.end() && next->first <= begin) {
            next = written.upper_bound(begin);
            previous_end = std::prev(next)->second;
        }
        if (begin >= previous_end && (next == written.end() || end <= next->first)) {
            ranges[kept++] = range;
        } else {
            dropped += range.bindings;
        }
    }
    ranges.resize(kept);
    return dropped;
}

size_t UniformSnapshotShared::Runs() const {
    std::scoped_lock lock{mutex};
    return written.size();
}

UniformSnapshotShared& SharedUniformSnapshot() {
    static auto* const shared = new UniformSnapshotShared;
    return *shared;
}


UniformBindingCollector::UniformBindingCollector(UniformSnapshotScratch& scratch,
                                                 UniformSnapshotTotals& totals)
    : ranges{scratch.ranges}, bindings{totals.bindings}, recent{scratch.recent} {
    ranges.clear();
}

void UniformBindingCollector::AddStorage(const RecordHeader* header) {
    if (RecordPayloadSize(header) < sizeof(BindBuffersPayload)) {
        return;
    }
    const auto* payload = RecordPayload<BindBuffersPayload>(header);
    const u32 available = static_cast<u32>(
        (RecordPayloadSize(header) - sizeof(BindBuffersPayload)) / sizeof(BufferRange));
    const BufferRange* bound = TrailingArray<BufferRange>(payload);
    const u32 count = (std::min)(payload->count, available);
    for (u32 i = 0; i < count; ++i) {
        const u64 begin = bound[i].address;
        const u64 size = bound[i].size;
        if (begin == 0 || size == 0 || size > STORAGE_SNAPSHOT_MAX_BINDING) {
            continue;
        }
        ranges.push_back({begin, begin + size});
    }
}

void UniformBindingCollector::Add(const RecordHeader* header) {
    if (RecordPayloadSize(header) < sizeof(BindBuffersPayload)) {
        return;
    }
    const auto* payload = RecordPayload<BindBuffersPayload>(header);
    const u32 available = static_cast<u32>(
        (RecordPayloadSize(header) - sizeof(BindBuffersPayload)) / sizeof(BufferRange));
    const BufferRange* bound = TrailingArray<BufferRange>(payload);
    const u32 count = (std::min)(payload->count, available);
    bindings += count;
    for (u32 i = 0; i < count; ++i) {
        const u64 size = (std::min)(bound[i].size, UNIFORM_SNAPSHOT_MAX_BINDING);
        const u64 begin = bound[i].address;
        if (begin == 0 || size == 0) {
            continue;
        }
        const u64 end = begin + size;
        const u64 block = begin >> 8;
        auto& slot = recent[(block ^ (block >> 12) ^ (block >> 24)) & (recent.size() - 1)];
        if (slot < ranges.size()) {
            Range& previous = ranges[slot];
            if (previous.begin == begin && previous.end == end) {
                ++previous.bindings;
                continue;
            }
        }
        slot = static_cast<u32>(ranges.size());
        ranges.push_back({begin, end});
    }
}

std::shared_ptr<UniformSnapshot> CaptureUniformSnapshot(
    const std::vector<std::vector<u64>>& lists, UniformSnapshotPools& pools,
    UniformSnapshotCpuPages& cpu, const UniformSnapshotShared& shared, GuestMemory& memory,
    u64 completed_seq, UniformSnapshotScratch& scratch, UniformSnapshotTotals& totals) {
    UniformBindingCollector collector{scratch, totals};
    collector.storage =
        NvnDrawProbe::GetSwitches()[static_cast<size_t>(NvnDrawProbe::Switch::StorageSnapshot)]
            .value_or(false);
    for (const auto& list : lists) {
        RecordReader reader{list.data(), list.size()};
        while (const auto* header = reader.Next()) {
            if (RecordOp(header) == Op::BindUniformBuffers) {
                collector.Add(header);
            } else if (collector.storage && RecordOp(header) == Op::BindStorageBuffers) {
                collector.AddStorage(header);
            }
        }
    }
    return CaptureUniformSnapshot(pools, cpu, shared, memory, completed_seq, scratch, totals);
}

std::shared_ptr<UniformSnapshot> CaptureUniformSnapshot(
    UniformSnapshotPools& pools, UniformSnapshotCpuPages& cpu, const UniformSnapshotShared& shared,
    GuestMemory& memory, u64 completed_seq, UniformSnapshotScratch& scratch,
    UniformSnapshotTotals& totals) {
    auto& ranges = scratch.ranges;
    if (ranges.empty() || pools.empty()) {
        return nullptr;
    }
    SortRanges(ranges, scratch.sort_tmp);
    AssignPools(ranges, pools);
    const bool keep_all =
        NvnDrawProbe::GetSwitches()[static_cast<size_t>(NvnDrawProbe::Switch::UboSnapshotAll)]
            .value_or(false);
    if (!keep_all) {
        totals.not_cpu += KeepCpuWritten(ranges, pools, cpu, memory, scratch.runs);
    }
    totals.gpu_written += shared.ExcludeGpuWritten(ranges);
    MergeRanges(ranges);
    if (ranges.empty()) {
        return nullptr;
    }
    const Common::FrameStats::Scope timing{Common::FrameStats::Cause::GuestSnapshotCopy};
    std::shared_ptr<UniformSnapshot> snapshot = Recycler().Acquire();
    snapshot->completed_seq = completed_seq;
    u64 total = 0;
    for (const Range& range : ranges) {
        total += range.end - range.begin;
    }
    snapshot->bytes.resize(total);
    snapshot->ranges.reserve(ranges.size());
    u64 offset = 0;
    for (const Range& range : ranges) {
        const u64 size = range.end - range.begin;
        if (memory.Read(range.begin, snapshot->bytes.data() + offset, size)) {
            snapshot->ranges.push_back({range.begin, range.end, offset});
            offset += size;
        }
    }
    snapshot->bytes.resize(offset);
    if (snapshot->ranges.empty()) {
        return nullptr;
    }
    totals.ranges += snapshot->ranges.size();
    totals.bytes += offset;
    return snapshot;
}

}
