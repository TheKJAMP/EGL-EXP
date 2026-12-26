// SPDX-FileCopyrightText: Copyright 2026 Vortex727 (FUKKO)
// SPDX-License-Identifier: GPL-3.0-or-later


#pragma once

#include <array>
#include <chrono>
#include <compare>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "common/common_types.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan {
class Device;
}

namespace Vulkan::Nvn::CostSplit {
class Recorder;
}

namespace Vulkan::Nvn::GpuProf {

inline constexpr u32 NONE = ~0u;

inline constexpr u32 MODE_FRAME = 3;

inline constexpr u32 MODE_OPS = 4;

[[nodiscard]] u32 ParseMode(const char* text) noexcept;

inline constexpr u64 SUB_FEEDBACK = 1;
inline constexpr u64 SUB_INLINE = 2;
inline constexpr u64 SUB_MIRROR = 3;
inline constexpr u64 SUB_STORAGE = 4;
inline constexpr u64 SUB_SHADOW = 5;
inline constexpr u64 SUB_VERTEX = 6;
inline constexpr u64 SUB_READBACK = 7;
inline constexpr u64 SUB_COUNTERS = 8;
inline constexpr u64 SUB_ALIAS_COPY = 9;
inline constexpr u64 SUB_ALIAS_BYTES = 10;
inline constexpr u64 SUB_UPSCALE_MOTION = 11;
inline constexpr u64 SUB_UPSCALE_INPUT = 12;
inline constexpr u64 SUB_UPSCALE_RUN = 13;
inline constexpr u64 SUB_UPSCALE_OUTPUT = 14;

enum class Kind : u8 {
    Segment,
    Pass,
    Draw,
    Dispatch,
    Copy,
    Clear,
    Present,
    Upload,
    Op,
    Count,
};

[[nodiscard]] const char* KindName(Kind kind) noexcept;

struct Tag {
    Kind kind{};
    bool zero_size{};
    u32 count{};
    u64 hash_a{};
    u64 hash_b{};
    s32 format{};
    u32 width{};
    u32 height{};
    u32 shape{};

    auto operator<=>(const Tag&) const = default;
};

[[nodiscard]] u32 PackShape(u32 colors, bool depth, u32 layers, u32 samples) noexcept;

class Profiler;

class Flight {
public:
    static constexpr u32 CAPACITY = 16384;
    static constexpr u32 OPS_CAPACITY = 262144;
    [[nodiscard]] static constexpr u32 Capacity(bool per_op) noexcept {
        return per_op ? OPS_CAPACITY : CAPACITY;
    }

    struct Interval {
        u32 begin;
        u32 end;
        u64 units;
        Tag tag;
        u32 split;
    };

    Flight(Profiler& owner, vk::QueryPool pool, bool present) noexcept;
    ~Flight();
    Flight(const Flight&) = delete;
    Flight& operator=(const Flight&) = delete;

    [[nodiscard]] u32 Stamp(vk::CommandBuffer cmd, bool inside_render_pass = false) noexcept;
    [[nodiscard]] u32 StampSegment(vk::CommandBuffer cmd, bool inside_render_pass = false) noexcept;
    void Add(u32 begin, u32 end, const Tag& tag, u64 units = 0, u32 split = 0);
    [[nodiscard]] bool PerDraw() const noexcept {
        return per_draw;
    }
    [[nodiscard]] u32 StampCapacity() const noexcept {
        return Capacity(per_op);
    }
    void MarkOp(vk::CommandBuffer cmd, u16 op, bool inside_render_pass = false);
    void EndOps(vk::CommandBuffer cmd);
    void NoteSubmitted(u64 cpu_us, u32 queue);

    u32 depth{0};
    u32 segment_epoch{0};
    u64 seq{0};
    s64 costsplit_slot{-1};
    bool costsplit_measured{false};

private:
    friend class Profiler;
    Profiler& owner;
    vk::QueryPool pool;
    bool is_present;
    bool per_draw;
    bool frame_only;
    bool per_op;
    u32 op_begin{NONE};
    u16 op_code{};
    u32 used{0};
    u32 dropped{0};
    std::vector<Interval> intervals;
    struct SegmentSubmit {
        u64 cpu_us;
        u32 queue;
    };
    std::vector<SegmentSubmit> segment_submits;
    size_t segments_added{0};
};

class Scope {
public:
    Scope() = default;
    Scope(Flight* flight, vk::CommandBuffer cmd, const Tag& tag, u64 units = 0,
          u32 split = 0) noexcept
        : flight_{flight} {
        if (flight_ != nullptr) {
            Begin(cmd, tag, units, split);
        }
    }
    ~Scope() {
        if (flight_ != nullptr) {
            End();
        }
    }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;

private:
    void Begin(vk::CommandBuffer cmd, const Tag& tag, u64 units, u32 split) noexcept;
    void End() noexcept;

    Flight* flight_{};
    vk::CommandBuffer cmd_{};
    u32 begin_{NONE};
    u32 segment_epoch_{0};
    bool outermost_{false};
    u64 units_{};
    u32 split_{};
    Tag tag_{};
};

class Profiler {
public:
    [[nodiscard]] static std::unique_ptr<Profiler> Create(const Device& device, u32 mode,
                                                          bool quiet = false,
                                                          CostSplit::Recorder* costsplit = nullptr);

    Profiler(const Device& device, u32 mode, double period_ns, u64 mask, bool quiet = false,
             CostSplit::Recorder* costsplit = nullptr);
    ~Profiler();

    [[nodiscard]] std::unique_ptr<Flight> NewFlight(bool present);
    void Complete(Flight& flight);
    void ReportTotals();
    [[nodiscard]] std::pair<u64, double> KindTotal(Kind kind) const noexcept {
        return {total.kind_n[static_cast<size_t>(kind)], total.kind_ns[static_cast<size_t>(kind)]};
    }

    [[nodiscard]] bool PerDraw() const noexcept {
        return mode == 2;
    }
    [[nodiscard]] bool FrameOnly() const noexcept {
        return mode == MODE_FRAME;
    }
    [[nodiscard]] bool PerOp() const noexcept {
        return mode == MODE_OPS;
    }
    [[nodiscard]] std::pair<u64, double> FrameSpanTotal() const noexcept {
        double sum = 0.0;
        for (const float ms : total.frame_span_ms) {
            sum += ms;
        }
        return {total.frame_span_ms.size(), sum};
    }

private:
    friend class Flight;

    struct Agg {
        double ns{};
        u64 n{};
        u64 units{};
    };
    struct Window {
        std::map<Tag, Agg> tags;
        std::array<double, static_cast<size_t>(Kind::Count)> kind_ns{};
        std::array<u64, static_cast<size_t>(Kind::Count)> kind_n{};
        double zero_ns{};
        u64 zero_n{};
        double other_ns{};
        u64 other_n{};
        u64 presents{};
        u64 flights{};
        u64 dropped{};
        u64 unavailable{};
        double idle_ns{};
        u64 idle_n{};
        std::array<double, 4> idle_bucket_ns{};
        std::array<u64, 4> idle_bucket_n{};
        double idle_frame_start_ns{};
        double depth_only_ns{};
        u64 depth_only_n{};
        u64 depth_only_draws{};
        u64 depth_only_units{};
        std::vector<float> frame_busy_ms;
        std::vector<float> frame_span_ms;
    };

    void Retire(vk::QueryPool&& pool);
    void AddIdle(Window& window, double ns, bool frame_start);
    void LogSegments(const Flight& flight) const;
    void Add(Window& window, const Tag& tag, double ns, u64 units);
    void Report(const Window& window, const char* label, double seconds,
                const std::vector<double>* busy_per_second);

    const Device& device;
    const u32 mode;
    const double period_ns;
    const u64 mask;
    const bool quiet;
    CostSplit::Recorder* const costsplit;

    std::mutex pool_mutex;
    std::vector<vk::QueryPool> free_pools;
    std::vector<vk::QueryPool> retired_pools;
    bool pool_failure_logged{false};

    std::vector<u64> results;
    Window window;
    Window total;
    std::chrono::steady_clock::time_point run_start;
    std::chrono::steady_clock::time_point window_start;
    std::vector<double> busy_ns_per_second;
    u64 last_segment_end{0};
    bool have_segment_end{false};
    bool previous_was_present{false};
    struct FlightLine {
        u64 seq{};
        bool present{};
        u64 first_begin{};
        u64 last_end{};
        double busy_ns{};
        std::array<u32, static_cast<size_t>(Kind::Count)> kind_n{};
        double biggest_ns{};
        Tag biggest;
    };
    std::vector<FlightLine> frame_flights;
    double frame_busy_carry_ns{0.0};
    u64 frame_first_begin{0};
    bool have_frame_first{false};
    void ReportFrame();
};

}
