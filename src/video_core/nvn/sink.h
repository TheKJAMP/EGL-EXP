// SPDX-FileCopyrightText: Copyright (c) 2026 seedds (nxnative)
// SPDX-FileCopyrightText: Copyright 2026 Vortex727 (FUKKO)
// SPDX-License-Identifier: GPL-3.0-or-later AND MIT

#pragma once

#include <array>
#include <chrono>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "common/common_types.h"
#include "video_core/nvn/gpu_contents.h"
#include "video_core/nvn/guest_memory.h"
#include "video_core/nvn/submit_hashes.h"

namespace VideoCommon::Nvn {

struct PoolDesc {
    u64 serial;
    u64 guest_address;
    u64 size;
    u32 flags;
    u32 pad;
};

struct TextureViewDesc {
    u8 set_levels;
    u8 set_layers;
    u8 set_format;
    u8 set_target;
    u8 set_swizzle;
    u8 set_dsmode;
    u8 dsmode;
    u8 target;
    u8 base_level;
    u8 nlevels;
    u16 format;
    u16 min_layer;
    u16 nlayers;
    u8 swizzle[4];
    u8 is_image;
    u8 pad[3];
};

struct TextureDesc {
    s32 target;
    s32 format;
    s32 flags;
    s32 samples;
    u32 width;
    u32 height;
    u32 depth;
    u32 levels;
    u32 stride;
    s32 pkg_block_h;
    u8 has_layout;
    u8 layout[8];
    u8 set_swizzle;
    u8 stencil;
    u8 maxwell_gob_layout;
    u16 swizzle;
    u64 pkg_data;
    u64 serial;
    u64 pool_serial;
    u64 pool_offset;
    u64 view_of;
    TextureViewDesc view;
};

struct SamplerDesc {
    u8 min_filter;
    u8 mag_filter;
    u8 wrap_s;
    u8 wrap_t;
    u8 wrap_r;
    u8 compare_mode;
    u8 compare_func;
    u8 reduction;
    f32 lod_min;
    f32 lod_max;
    f32 lod_bias;
    f32 max_anisotropy;
    f32 border[4];
    u64 serial;
    std::array<u32, 4> border_words{};
    f32 lod_snap{};
};

inline constexpr size_t PROGRAM_STAGES = 8;

struct ProgramDesc {
    u64 serial;
    std::vector<u8> control[PROGRAM_STAGES];
    std::vector<u8> code[PROGRAM_STAGES];
    u32 stage_mask;
};

class IdSnapshot {
public:
    IdSnapshot() = default;
    explicit IdSnapshot(std::shared_ptr<const std::vector<u64>> table_) : table{std::move(table_)} {}
    [[nodiscard]] size_t size() const noexcept {
        return table ? table->size() : 0;
    }
    [[nodiscard]] u64 operator[](size_t id) const {
        return (*table)[id];
    }
    [[nodiscard]] const std::vector<u64>& Values() const {
        static const std::vector<u64> empty;
        return table ? *table : empty;
    }

private:
    std::shared_ptr<const std::vector<u64>> table;
};

struct UniformSnapshot {
    struct Range {
        u64 begin;
        u64 end;
        u64 offset;
    };
    std::vector<Range> ranges;
    std::vector<u8> bytes;
    u64 completed_seq{};
};

class RecordedWordPool;

struct Submission {
    Submission() = default;
    Submission(Submission&&) noexcept = default;
    Submission& operator=(Submission&&) noexcept = default;
    Submission(const Submission&) = default;
    Submission& operator=(const Submission&) = default;
    ~Submission();

    u64 seq{};
    u64 completed_seq{};
    u32 queue{};
    bool may_wait_sync{true};
    std::vector<std::vector<u64>> lists;
    std::weak_ptr<RecordedWordPool> word_pool;
    std::vector<u64> retained_serials;
    IdSnapshot texture_pool_snapshot;
    IdSnapshot sampler_pool_snapshot;
    std::shared_ptr<UniformSnapshot> uniform_snapshot;
    std::shared_ptr<const SubmitHashList> submit_hashes;
};

struct PresentCrop {
    s32 x{};
    s32 y{};
    s32 width{};
    s32 height{};
};

struct PresentRequest {
    u64 seq;
    u32 queue;
    u64 texture_serial;
    u32 window_slot;
    u32 present_interval;
    PresentCrop crop{};
    u32 window_origin{};
};

enum class EventCpuChange : u32 {
    Forget = 0,
    Write = 1,
    Add = 2,
};

struct VirtualMapping {
    u64 virtual_offset;
    u64 physical_pool_serial;
    u64 physical_offset;
    u64 size;
};

struct VirtualPoolMapping {
    u64 pool_serial;
    VirtualMapping mapping;
};

struct SinkStat {
    std::string reason;
    u64 count;
};

struct GpuWriteState {
    bool replay_reached{true};
    u64 writer_seq{};
    u32 wait_limit_ms{};
};

enum class TextureHolder : u8 {
    Reinitialized = 0,
    SyntheticList = 1,
    GuestList = 2,
    Retiring = 3,
    Game = 4,
};
inline constexpr size_t TEXTURE_HOLDER_KINDS = 5;

struct TextureHolderReport {
    std::vector<std::pair<u64, TextureHolder>> serials;
};

class Sink {
public:
    virtual ~Sink() = default;

    virtual void CreatePool(const PoolDesc&) = 0;
    virtual void CreateTexture(const TextureDesc&) = 0;
    virtual void CreateSampler(const SamplerDesc&) = 0;
    virtual void CreateProgram(const ProgramDesc&) = 0;
    virtual void Destroy(u64 serial) = 0;
    virtual void Submit(Submission&&) = 0;
    virtual void Present(const PresentRequest&) = 0;
    virtual bool Wait(u64 seq, std::chrono::nanoseconds timeout) = 0;
    virtual void SetCompletionCallback(std::function<void(u64 seq)>) = 0;
    virtual void RequestQueueFinish(u64, u64) {}
    virtual void SetQueueFinishCallback(std::function<void(u64)>) {}

    virtual void SetFailureCallback(std::function<void(std::string reason)> callback) {
        static_cast<void>(callback);
    }

    virtual void SetGuestMemory(GuestMemory* memory) {
        static_cast<void>(memory);
    }

    virtual void SetDeviceModes(u32 window_origin, u32 depth_mode) {
        static_cast<void>(window_origin);
        static_cast<void>(depth_mode);
    }

    virtual void SetTitleId(u64 title_id, const std::array<u8, 32>& build_id = {}) {
        static_cast<void>(title_id);
        static_cast<void>(build_id);
    }

    virtual void CollectStats(std::vector<SinkStat>& out) const {
        static_cast<void>(out);
    }

    virtual void MapVirtual(u64 pool_serial, std::vector<VirtualMapping>&& mappings) {
        static_cast<void>(pool_serial);
        static_cast<void>(mappings);
    }

    virtual void NotifyCpuWrite(u64 guest_address, u64 size) {
        static_cast<void>(guest_address);
        static_cast<void>(size);
    }

    virtual void NotifyHostWrite(u64 guest_address, u64 size) {
        static_cast<void>(guest_address);
        static_cast<void>(size);
    }

    virtual void NotifyEventCpu(u64 address, EventCpuChange change, u32 value) = 0;

    virtual void NotifyTextureWritten(u64 texture_serial) {
        static_cast<void>(texture_serial);
    }

    virtual bool FlushTextureToGuest(u64 texture_serial) {
        static_cast<void>(texture_serial);
        return true;
    }

    [[nodiscard]] virtual u64 GpuWriteMarker() {
        return 0;
    }
    [[nodiscard]] virtual GpuWriteState PollGpuWrites(u64 marker, u64 guest_address, u64 size,
                                                      u64 max_seq) {
        static_cast<void>(marker);
        static_cast<void>(guest_address);
        static_cast<void>(size);
        static_cast<void>(max_seq);
        return {};
    }

    [[nodiscard]] virtual bool WaitsForGuest(std::chrono::nanoseconds timeout) {
        static_cast<void>(timeout);
        return false;
    }

    virtual bool WaitIdleForSaveState(std::chrono::nanoseconds timeout, std::string& reason) {
        static_cast<void>(timeout);
        static_cast<void>(reason);
        return true;
    }

    virtual bool CaptureVirtualMappings(std::vector<VirtualPoolMapping>& out) {
        static_cast<void>(out);
        return true;
    }

    virtual bool CaptureGpuContents(const GpuContentEmit& emit, GpuContentStats& stats) {
        static_cast<void>(emit);
        static_cast<void>(stats);
        return true;
    }

    [[nodiscard]] virtual bool ReloadCpuNoAccessPools() {
        return true;
    }

    [[nodiscard]] virtual GpuContentRestore RestoreGpuContents(const GpuContentHeader& header,
                                                               std::span<const u8> bytes,
                                                               std::string& reason) {
        static_cast<void>(header);
        static_cast<void>(bytes);
        reason = "this renderer can't restore GPU contents";
        return GpuContentRestore::Failed;
    }

    [[nodiscard]] virtual std::string DescribeState() const {
        return {};
    }

    [[nodiscard]] virtual std::string DescribeMemory() const {
        return {};
    }

    virtual void NoteTextureHolders(TextureHolderReport&& report) {
        static_cast<void>(report);
    }

    [[nodiscard]] virtual bool SupportsTextureFormat(s32 format) const {
        static_cast<void>(format);
        return true;
    }

    virtual void RestoreCompletedSync(u64 serial) {
        static_cast<void>(serial);
    }

    virtual void ClearSync(u64 serial) {
        static_cast<void>(serial);
    }
};

}
