// SPDX-FileCopyrightText: Copyright (c) 2026 seedds (nxnative)
// SPDX-FileCopyrightText: Copyright 2026 Vortex727 (FUKKO)
// SPDX-License-Identifier: GPL-3.0-or-later AND MIT


#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <unordered_set>
#include <utility>
#include <vector>

#include "common/common_types.h"
#include "video_core/nvn/timestamp_mode.h"
#include "video_core/renderer_vulkan/nvn/nvn_condition_prefetch.h"
#include "video_core/vulkan_common/vulkan_device.h"
#include "video_core/vulkan_common/vulkan_memory_allocator.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace VideoCommon::Nvn {
class GuestMemory;
}

namespace Vulkan::Nvn {

namespace CounterType {
constexpr u32 Timestamp = 0x0;
constexpr u32 SamplesPassed = 0x1;
constexpr u32 TimestampTop = 0x10;
}

namespace ConditionMode {
constexpr u32 RenderIfEqual = 0;
constexpr u32 RenderIfNotEqual = 1;
}

struct QueryRef {
    u32 block{};
    u32 slot{};
};

struct CounterBatch {
    static constexpr u32 MAX_EVENTS = 4096;
    enum class Event : u8 { Query = 0, Reset = 1, Report = 2 };
    struct Report {
        VkBuffer buffer{};
        u64 offset{};
        const void* pool{};
    };
    std::vector<Event> events;
    std::vector<QueryRef> queries;
    std::vector<Report> reports;

    [[nodiscard]] bool Empty() const noexcept {
        return events.empty();
    }
    [[nodiscard]] bool HasReports() const noexcept {
        return !reports.empty();
    }
    [[nodiscard]] bool Room(u32 count) const noexcept {
        return events.size() + count <= MAX_EVENTS;
    }
    void AddQuery(QueryRef query) {
        events.push_back(Event::Query);
        queries.push_back(query);
    }
    void AddReset() {
        if (events.empty() || events.back() != Event::Reset) {
            events.push_back(Event::Reset);
        }
    }
    void AddReport(VkBuffer buffer, u64 offset, const void* pool) {
        events.push_back(Event::Report);
        reports.push_back({buffer, offset, pool});
        PoolBounds& bounds = PoolBoundsFor(pool);
        bounds.begin = (std::min)(bounds.begin, offset);
        bounds.end = (std::max)(bounds.end, offset + sizeof(u64));
        IndexReport(bounds, offset, static_cast<u32>(reports.size() - 1));
    }
    [[nodiscard]] bool Writes(const void* pool, u64 offset, u64 size,
                              size_t limit = ~size_t{0}) const noexcept {
        if (limit == 0) {
            return false;
        }
        const PoolBounds* bounds = nullptr;
        for (const PoolBounds& candidate : pool_bounds) {
            if (candidate.pool == pool) {
                bounds = &candidate;
                break;
            }
        }
        if (bounds == nullptr || offset >= bounds->end || offset + size <= bounds->begin) {
            return false;
        }
        const size_t count = (std::min)(limit, reports.size());
        if (bounds->indexed && size != 0 && offset + size > offset) {
            const u64 first = (std::max)(offset, bounds->begin) / CELL_BYTES;
            const u64 last = ((std::min)(offset + size, bounds->end) - 1) / CELL_BYTES;
            if (last - first < count / 2) {
                const u64 pool_key = PoolKey(*bounds);
                for (u64 cell = first; cell <= last; ++cell) {
                    const u32* const report = first_reports.Find(pool_key | cell);
                    if (report != nullptr && *report < count) {
                        return true;
                    }
                }
                return false;
            }
        }
        for (size_t i = 0; i < count; ++i) {
            const Report& report = reports[i];
            if (report.pool == pool && report.offset < offset + size &&
                offset < report.offset + sizeof(u64)) {
                return true;
            }
        }
        return false;
    }
    void Clear() noexcept {
        events.clear();
        queries.clear();
        reports.clear();
        pool_bounds.clear();
        first_reports.Clear();
    }

private:
    static constexpr u64 CELL_BYTES = 4;
    static constexpr u32 CELL_BITS = 48;
    static constexpr u64 MAX_INDEXED_POOLS = u64{1} << (64 - CELL_BITS);

    struct PoolBounds {
        const void* pool{};
        u64 begin{~u64{0}};
        u64 end{0};
        bool indexed{true};
    };
    struct CellHash {
        u64 operator()(u64 key) const noexcept {
            return (key ^ (key >> 32)) * 0x9E3779B97F4A7C15ULL;
        }
    };
    [[nodiscard]] u64 PoolKey(const PoolBounds& bounds) const noexcept {
        return static_cast<u64>(&bounds - pool_bounds.data()) << CELL_BITS;
    }
    void IndexReport(PoolBounds& bounds, u64 offset, u32 report) {
        const u64 cell = offset / CELL_BYTES;
        if (offset % CELL_BYTES != 0 || cell + 1 >= u64{1} << CELL_BITS ||
            pool_bounds.size() > MAX_INDEXED_POOLS) {
            bounds.indexed = false;
            return;
        }
        const u64 pool_key = PoolKey(bounds);
        first_reports.Obtain(pool_key | cell, report);
        first_reports.Obtain(pool_key | (cell + 1), report);
    }
    [[nodiscard]] PoolBounds& PoolBoundsFor(const void* pool) noexcept {
        for (PoolBounds& bounds : pool_bounds) {
            if (bounds.pool == pool) {
                return bounds;
            }
        }
        pool_bounds.push_back({.pool = pool});
        return pool_bounds.back();
    }
    std::vector<PoolBounds> pool_bounds;
    EpochMap<u64, u32, CellHash> first_reports;
};

class AreaRing {
public:
    explicit AreaRing(u32 size_) : size{size_} {}

    template <typename Wait>
    [[nodiscard]] u32 Allocate(u64 seq, u32 bytes, Wait&& wait) {
        bytes = (std::max)((bytes + 15u) & ~15u, 16u);
        if (head + bytes > size) {
            Reclaim(head, size, seq, wait);
            head = 0;
        }
        const u32 begin = head;
        Reclaim(begin, begin + bytes, seq, wait);
        head = begin + bytes;
        uses.push_back({begin, head, seq});
        return begin;
    }
    [[nodiscard]] size_t Live() const noexcept {
        return uses.size();
    }

private:
    struct Use {
        u32 begin;
        u32 end;
        u64 seq;
    };
    template <typename Wait>
    void Reclaim(u32 begin, u32 end, u64 seq, Wait& wait) {
        while (!uses.empty() && uses.front().begin < end && begin < uses.front().end) {
            const Use old = uses.front();
            uses.pop_front();
            if (old.seq != seq) {
                wait(old.seq, old.begin);
            }
        }
    }

    u32 size;
    u32 head{0};
    std::deque<Use> uses;
};

struct QueryBlock {
    vk::QueryPool occlusion;
    vk::QueryPool timestamp;
    u32 occlusion_used{};
    u32 timestamp_used{};
};

struct GpuSpan {
    QueryRef begin;
    QueryRef end;
};

struct TimestampReport {
    QueryRef query;
    u64 address{};
    u8* host{};
    std::shared_ptr<void> owner;
};

struct CounterFlight {
    std::vector<QueryBlock> blocks;
    std::vector<TimestampReport> timestamps;
    std::vector<TimestampReport> traced_samples;
};

struct GpuSpanFlight {
    CounterFlight queries;
    std::vector<GpuSpan> spans;
};

struct CounterEngineStats {
    std::atomic<u64> conditions_gpu{};
    std::atomic<u64> conditions_prefetched{};
    std::atomic<u64> conditions_cpu{};
    std::atomic<u64> conditions_unresolved{};
    std::atomic<u64> condition_batches{};
    std::atomic<u64> conditions_unused{};
    std::atomic<u64> conditions_cleared_raw{};
    std::atomic<u64> conditions_cleared_boundary{};
    std::atomic<u64> slot_waits{};
    std::atomic<u64> slot_wait_ns{};
    std::atomic<u64> timestamp_reads{};
    std::atomic<u64> conditions_false{};
    std::atomic<u64> ops_gated{};
    std::atomic<u64> ops_skipped{};
    std::atomic<u64> reports_timestamp{};
    std::atomic<u64> reports_samples{};
    std::atomic<u64> reports_value{};
    std::atomic<u64> reports_samples_uncounted{};
    std::atomic<u64> reports_unsupported_type{};
    std::atomic<u64> resets{};
    std::atomic<u64> occlusion_folds{};
};

class CounterEngine {
public:
    static constexpr u32 MAX_QUEUES = 64;
    static constexpr u32 ACCUMULATOR_STRIDE = 16;
    static constexpr u32 SLOT_SIZE = 64;
    static constexpr u32 SLOT_COUNT = 32768;
    static constexpr u32 BLOCK_QUERIES = 128;
    static constexpr u32 REPORT_PAIR_SPAN = 24;
    static constexpr u32 RESOLVE_RING_SIZE = 2u << 20;
    static constexpr u32 RESOLVE_CHUNK_EVENTS = 256;

    CounterEngine(const Device& device, MemoryAllocator& allocator,
                  std::function<void(const std::function<void(vk::CommandBuffer)>&)> immediate_submit,
                  std::function<bool(u64)> wait_completed, bool allow_conditional_rendering,
                  bool allow_in_pass_queries);
    ~CounterEngine();

    [[nodiscard]] bool GpuConditions() const noexcept {
        return gpu_conditions;
    }
    [[nodiscard]] bool TimestampInPass() const noexcept {
        return host_reset;
    }
    [[nodiscard]] bool InPassQueries() const noexcept {
        return in_pass_queries;
    }
    [[nodiscard]] VkBuffer Scratch() const noexcept {
        return *scratch;
    }
    [[nodiscard]] CounterEngineStats& Stats() noexcept {
        return stats;
    }

    [[nodiscard]] u32 AllocateSlot(u64 seq);
    [[nodiscard]] u32 AllocateSlots(u64 seq, u32 count);
    [[nodiscard]] u64 SlotsAllocated() const noexcept {
        return next_slot;
    }


    struct ConditionInput {
        VkBuffer a_buffer;
        u64 a_offset;
        VkBuffer b_buffer;
        u64 b_offset;
        u32 mode;
    };
    static void AppendConditionCopies(const ConditionInput& condition, u64 slot, std::vector<std::pair<VkBuffer, VkBufferCopy>>& copies);
    static constexpr u32 MAX_CONDITION_BATCH = 256;

    void RecordCondition(vk::CommandBuffer cmd, VkBuffer a_buffer, u64 a_offset, VkBuffer b_buffer,
                         u64 b_offset, u32 mode, u32 slot_offset);
    void RecordConditions(vk::CommandBuffer cmd, std::span<const ConditionInput> conditions,
                          u32 first_slot);

    void BeginConditional(vk::CommandBuffer cmd, u32 slot_offset) const;
    void EndConditional(vk::CommandBuffer cmd) const;


    [[nodiscard]] QueryRef BeginOcclusion(vk::CommandBuffer cmd, CounterFlight& flight);
    void EndOcclusion(vk::CommandBuffer cmd, CounterFlight& flight, QueryRef query);
    void FoldOcclusion(vk::CommandBuffer cmd, CounterFlight& flight, QueryRef query, u32 queue,
                       u64 seq);
    void ResetAccumulator(vk::CommandBuffer cmd, u32 queue);
    void CopyAccumulator(vk::CommandBuffer cmd, u32 queue, VkBuffer dst, u64 dst_offset);
    void ResolveBatch(vk::CommandBuffer cmd, CounterFlight& flight, CounterBatch& batch, u32 queue,
                      u64 seq, bool trailing_barrier = true);

    void WriteTimestamp(vk::CommandBuffer cmd, CounterFlight& flight, bool top_of_pipe,
                        TimestampReport report);

    [[nodiscard]] bool WantsGpuSpans() const noexcept {
        return wants_gpu_spans.load(std::memory_order_relaxed);
    }
    void BeginGpuSpan(vk::CommandBuffer cmd, GpuSpanFlight& flight, bool top_of_pipe);
    void EndGpuSpan(vk::CommandBuffer cmd, GpuSpanFlight& flight);

    void Complete(CounterFlight* flight, GpuSpanFlight* spans,
                  VideoCommon::Nvn::GuestMemory* memory,
                  VideoCommon::Nvn::FrameReportClock& report_clock);


private:
    void Sync(vk::CommandBuffer cmd) const;
    void Dispatch(vk::CommandBuffer cmd, u32 base_word, u32 mode, u32 accumulator_word) const;
    [[nodiscard]] u32 AllocateArea(u64 seq, u32 bytes);
    QueryBlock& BlockWithRoom(CounterFlight& flight, bool occlusion, u32& index);
    [[nodiscard]] QueryRef Stamp(vk::CommandBuffer cmd, CounterFlight& flight, bool top_of_pipe);
    [[nodiscard]] std::optional<u64> ReadTicks(const CounterFlight& flight, QueryRef query) const;
    [[nodiscard]] s64 GpuNanoseconds(u64 ticks);
    [[nodiscard]] std::optional<u64> ReadReportTicks(const CounterFlight& flight, QueryRef query);
    void WaitForSlot(u32 index);
    void ReleaseBlocks(CounterFlight& flight);
    void CompleteReports(CounterFlight& flight, VideoCommon::Nvn::GuestMemory* memory,
                         VideoCommon::Nvn::FrameReportClock& report_clock);
    QueryBlock NewBlock();
    void ResetBlock(QueryBlock& block);

    const Device& device;
    const vk::DeviceDispatch& dld;
    std::function<bool(u64)> wait_completed;
    bool gpu_conditions{};
    bool precise_occlusion{};
    bool host_reset{};
    bool in_pass_queries{};
    double timestamp_period{1.0};
    u64 timestamp_mask{~u64{0}};
    std::atomic<bool> wants_gpu_spans{false};

    vk::Buffer scratch;
    vk::DescriptorPool descriptor_pool;
    vk::DescriptorSetLayout set_layout;
    vk::DescriptorSets descriptor_sets;
    vk::PipelineLayout pipeline_layout;
    vk::ShaderModule module;
    vk::Pipeline pipeline;

    u64 next_slot{0};
    std::vector<u64> slot_seq;
    u64 slot_completed_seq{0};
    std::vector<std::pair<VkBuffer, VkBufferCopy>> condition_copies;
    std::vector<VkBufferCopy> condition_regions;
    AreaRing area_ring{RESOLVE_RING_SIZE};
    std::vector<VkBufferCopy> report_regions;
    GranuleSet region_offsets;

    std::array<u64, BLOCK_QUERIES> block_ticks{};
    std::optional<u32> block_ticks_index;

    std::mutex block_mutex;
    std::vector<QueryBlock> free_blocks;

    VideoCommon::Nvn::GpuClockMap clock_map{VideoCommon::Nvn::GpuClockMap::PolicyFromEnvironment()};
    u64 last_ticks{};
    u64 tick_epoch{};

    CounterEngineStats stats;
};

}
