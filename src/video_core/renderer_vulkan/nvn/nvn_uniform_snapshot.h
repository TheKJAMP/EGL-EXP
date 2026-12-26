// SPDX-FileCopyrightText: Copyright (c) 2026 jhaizhou (d2r_gfx)
// SPDX-FileCopyrightText: Copyright (c) 2026 MacNativeGames contributors
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later AND MIT


#pragma once

#include <array>
#include <chrono>
#include <cstddef>
#include <map>
#include <set>
#include <span>
#include <utility>
#include <vector>

#include "common/common_types.h"
#include "video_core/nvn/sink.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan::Nvn {

namespace VC = VideoCommon::Nvn;

struct RawGlobalRange;

class UniformSnapshotView {
public:
    static constexpr size_t npos = ~size_t{0};

    struct Upload {
        VkBuffer buffer{};
        u64 offset{};
    };

    void Reset(VC::UniformSnapshot* snapshot, u64 seq = 0);
    u64 cpu_clock{};
    [[nodiscard]] bool Active() const noexcept {
        return snapshot != nullptr;
    }
    [[nodiscard]] u64 Seq() const noexcept {
        return seq;
    }
    [[nodiscard]] u64 CompletedSeq() const noexcept {
        return snapshot != nullptr ? snapshot->completed_seq : 0;
    }
    [[nodiscard]] size_t Find(u64 address, u64 size) const;
    [[nodiscard]] const VC::UniformSnapshot::Range& RangeAt(size_t index) const {
        return snapshot->ranges[index];
    }
    [[nodiscard]] const u8* Bytes(size_t index, u64 address) const {
        const VC::UniformSnapshot::Range& range = snapshot->ranges[index];
        return snapshot->bytes.data() + range.offset + (address - range.begin);
    }
    [[nodiscard]] const u8* CachedBytes(size_t index, u64 address, u64 size) const {
        if (!snapshot || index >= snapshot->ranges.size() || dropped[index]) {
            return nullptr;
        }
        const auto& range = RangeAt(index);
        if (address < range.begin || address >= range.end || size > range.end - address) {
            return nullptr;
        }
        return Bytes(index, address);
    }
    [[nodiscard]] Upload& UploadAt(size_t index) {
        return uploads[index];
    }
    [[nodiscard]] VkDescriptorBufferInfo Uploaded(size_t index, u64 address, u64 size) const {
        if (index >= uploads.size() || dropped[index] || !uploads[index].buffer) {
            return {};
        }
        const auto& range = RangeAt(index);
        if (address < range.begin || address >= range.end || size == 0 ||
            size > range.end - address) {
            return {};
        }
        const auto& upload = uploads[index];
        const u64 offset = upload.offset + (address - range.begin);
        if (offset % 256 != 0) {
            return {};
        }
        return {upload.buffer, offset, size};
    }
    u32 Drop(u64 begin, u64 end);
    u32 Layer(u64 address, const u8* data, u64 size);
    u32 DropAll();
    u32 DropOverlapping(const std::vector<std::pair<u64, u64>>& sorted);

private:
    [[nodiscard]] size_t First(u64 address) const;

    VC::UniformSnapshot* snapshot{};
    u64 seq{};
    size_t live_ranges{};
    std::vector<u8> dropped;
    std::vector<Upload> uploads;
    mutable std::array<size_t, 128> recent{};
};

class UniformSnapshotTracker {
public:
    void Arrive(u64 seq, u64 completed_seq);
    void Leave(u64 seq, u64 completed_seq);
    void NoteCompleted(u64 completed_seq) noexcept;
    void Activate(UniformSnapshotView& view);
    void Deactivate(UniformSnapshotView& view);
    void NoteWrite(u64 begin, u64 end, u64 seq);
    void NoteInlineWrite(u64 address, const u8* data, u64 size, u64 seq);
    void EndInlineWrite() noexcept {
        inline_write = {};
    }
    void NoteCpuEvent(u64 address);
    void OnEventWait(UniformSnapshotView& view, u64 address);
    void NoteRawWrite(u64 generation, std::span<const RawGlobalRange> ranges, u64 seq);
    [[nodiscard]] size_t TrackedWrites() const noexcept {
        return writes.size();
    }

    u64 drops{};
    u64 layers{};
    u64 refused{};
    u64 event_drops{};
    u64 raw_drops{};

private:
    struct Write {
        u64 begin;
        u64 end;
        u64 seq;
        std::vector<u8> data;
    };
    struct InlineWrite {
        u64 begin{};
        u64 end{};
        u64 seq{};
    };
    static constexpr size_t PRUNE_AT = 4096;

    void Apply(UniformSnapshotView& view, u64 begin, u64 end, u64 seq, const u8* data);
    void Append(u64 begin, u64 end, u64 seq, const u8* data);
    void Prune();
    void LogPerSecond();

    std::vector<Write> writes;
    size_t prune_at{PRUNE_AT};
    InlineWrite inline_write;
    std::multiset<u64> pending;
    u64 latest_completed{};
    u64 enabled_from{};
    std::vector<UniformSnapshotView*> active;
    u64 cpu_clock{};
    std::map<u64, u64> cpu_events;
    std::map<u64, u64> arrival_clock;
    void NoteHistory(u64 begin, u64 end);
    std::array<u64, 1024> history_pages{};
    u64 history_epoch{};
    std::vector<std::pair<u64, u64>> raw_ranges;
    u64 raw_generation{~u64{0}};
    u64 raw_seq{};
    u64 activated{};
    std::chrono::steady_clock::time_point log_time{};
};

}
