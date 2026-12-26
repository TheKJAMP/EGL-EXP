// SPDX-FileCopyrightText: Copyright 2026 Vortex727 (FUKKO)
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <atomic>
#include <memory>
#include <span>
#include <utility>
#include <vector>

#include "common/common_types.h"
#include "video_core/renderer_vulkan/nvn/nvn_line_guard.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan::Nvn {

enum class MirrorWriteCoverage { None, Partial, Full };

struct MirrorWriteCursor {
    bool snapshot_ready{};
    std::pair<u64, u64> full_range{};
};

[[nodiscard]] inline MirrorWriteCoverage ClassifyMirrorWrites(
    u64 begin, u64 end, std::span<const std::pair<u64, u64>> pending,
    std::pair<u64, u64>& full_range) {
    if (begin >= end) {
        return MirrorWriteCoverage::None;
    }
    if (full_range.first <= begin && end <= full_range.second) {
        return MirrorWriteCoverage::Full;
    }
    auto coverage = MirrorWriteCoverage::None;
    for (const auto& [lo, hi] : pending) {
        if (lo >= end || hi <= begin) {
            continue;
        }
        if (lo <= begin && hi >= end) {
            full_range = {lo, hi};
            return MirrorWriteCoverage::Full;
        }
        coverage = MirrorWriteCoverage::Partial;
    }
    return coverage;
}

inline void MergePendingWrites(std::vector<std::pair<u64, u64>>& ranges) {
    std::erase_if(ranges, [](const auto& range) { return range.first >= range.second; });
    if (ranges.size() <= 1) {
        return;
    }
    std::ranges::sort(ranges);
    size_t out = 0;
    for (size_t i = 1; i < ranges.size(); ++i) {
        if (ranges[i].first <= ranges[out].second) {
            ranges[out].second = (std::max)(ranges[out].second, ranges[i].second);
        } else {
            ranges[++out] = ranges[i];
        }
    }
    ranges.resize(out + 1);
}

inline void SubtractSortedRanges(std::span<const std::pair<u64, u64>> parts,
                                 std::span<const std::pair<u64, u64>> subtract,
                                 std::vector<std::pair<u64, u64>>& out) {
    out.clear();
    size_t j = 0;
    for (const auto& [part_begin, part_end] : parts) {
        u64 cur = part_begin;
        if (cur >= part_end) {
            continue;
        }
        while (j < subtract.size() && subtract[j].second <= cur) {
            ++j;
        }
        while (j < subtract.size() && subtract[j].first < part_end) {
            if (subtract[j].first > cur) {
                out.emplace_back(cur, subtract[j].first);
            }
            if (subtract[j].second >= part_end) {
                cur = part_end;
                break;
            }
            cur = (std::max)(cur, subtract[j].second);
            ++j;
        }
        if (cur < part_end) {
            out.emplace_back(cur, part_end);
        }
    }
}

class MirrorPages {
public:
    static constexpr u64 PAGE = 4096;

    MirrorPages() = default;
    explicit MirrorPages(u64 pool_size);

    [[nodiscard]] u64 Size() const noexcept {
        return size;
    }
    [[nodiscard]] bool AllValid(u64 offset, u64 length) const;
    [[nodiscard]] bool CoversSingleWord(u64 offset, u64 length) const noexcept {
        if (length == 0 || offset >= size || length > size - offset) {
            return false;
        }
        const u64 first = offset / PAGE;
        const u64 last = (offset + length - 1) / PAGE;
        if (first / 64 != last / 64) {
            return false;
        }
        const u64 mask = (~u64{0} << (first % 64)) & (~u64{0} >> (63 - last % 64));
        return (valid[first / 64] & mask) == mask;
    }
    void Invalidate(u64 offset, u64 length);
    void InvalidateAll();
    bool Set(u64 offset, u64 length);
    void TakeInvalidWithin(MirrorPages& wanted, std::vector<std::pair<u64, u64>>& out,
                           bool consume = false);
    void TakeInvalid(u64 offset, u64 length, std::vector<std::pair<u64, u64>>& out);
    [[nodiscard]] u64 ValidPages() const;
    [[nodiscard]] bool MayHaveInvalid() const noexcept {
        return may_have_invalid;
    }

private:
    [[nodiscard]] bool PageSpan(u64 offset, u64 length, u64& first, u64& last) const;

    std::vector<u64> valid;
    u64 size{};
    u64 pages{};
    bool may_have_invalid{true};
};

[[nodiscard]] constexpr bool PreferExactMirrorWrites(bool mario_kart_world, bool cpu_cached,
                                                      u64 size) {
    return mario_kart_world && cpu_cached && size <= MirrorLineGuard::MAX_HOT_PAGES * MirrorPages::PAGE;
}

struct MirrorMonitor {
    u64 address{};
    u64 size{};
    u32 slot{0xFFFFFFFFu};
    std::atomic<u64> armed_pages{};
    std::atomic<u64> armed_runs{};
    std::atomic<u64> touched_pages{};
    std::atomic<u64> whole_entries{};
    std::atomic<u64> touch_events{};
    std::atomic<u64> entry_bytes{};
    std::atomic<u64> entries{};
    std::atomic<u64> copy_in_bytes{};
    std::atomic<u64> notify_calls{};
    std::atomic<u64> notify_pages{};
    std::atomic<u64> notify_dirty{};
    std::atomic<u64> notify_invalid{};
    std::atomic<u64> copy_in_runs{};
};

struct MirrorPrefetchMask {
    static constexpr size_t Capacity = 64;

    void Add(bool watching) {
        const u64 bit = u64{1} << next_slot++;
        occupied |= bit;
        replay |= bit;
        if (!watching) {
            unwatched |= bit;
        }
    }

    void Remove(size_t slot) {
        const u64 bit = u64{1} << slot;
        occupied &= ~bit;
        replay &= ~bit;
        unwatched &= ~bit;
    }

    void MarkReplayWrite(size_t slot) {
        replay |= u64{1} << slot;
    }

    [[nodiscard]] u64 Drain(bool tracker_current) {
        if (!tracker_current) {
            return occupied;
        }
        const u64 reported = guest->load(std::memory_order_acquire) != 0
                                 ? guest->exchange(0, std::memory_order_acquire)
                                 : 0;
        return occupied & (reported | std::exchange(replay, 0) | unwatched);
    }

    std::shared_ptr<std::atomic<u64>> guest{std::make_shared<std::atomic<u64>>(0)};
    size_t next_slot{};
    u64 occupied{};
    u64 replay{};
    u64 unwatched{};
};

struct PoolMirror {
    vk::Buffer buffer;
    MirrorPages pages;
    u64 track_id{};
    bool storage{true};
    bool written_through{false};
    bool prefetch{false};
    std::unique_ptr<MirrorPages> wanted;
    bool wanted_dirty{true};
    MirrorPrefetchMask* prefetch_mask{};
    size_t prefetch_slot{};
    bool ubo_dynamic{false};
    u64 ubo_thrash_present{~u64{0}};
    u64 ubo_thrash_epoch{0};
    u32 ubo_thrash_streak{0};

    void InvalidateWanted() {
        wanted_dirty = true;
        if (prefetch_mask) {
            prefetch_mask->MarkReplayWrite(prefetch_slot);
        }
    }

    void MarkWanted(u64 pool_size, u64 offset, u64 size, bool current = false) {
        prefetch = true;
        if (!wanted) {
            wanted = std::make_unique<MirrorPages>(pool_size);
        }
        if (wanted->Set(offset, size) || (!current && !pages.AllValid(offset, size))) {
            InvalidateWanted();
        }
    }
    std::shared_ptr<const std::atomic<u64>> write_epoch;
    u64 epoch_clean{~u64{0}};
    std::shared_ptr<MirrorMonitor> monitor;
    std::shared_ptr<MirrorLineGuard> line_guard;
};

}
