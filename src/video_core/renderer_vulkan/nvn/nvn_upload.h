// SPDX-FileCopyrightText: Copyright 2026 Vortex727 (FUKKO)
// SPDX-License-Identifier: GPL-3.0-or-later


#pragma once

#include <atomic>
#include <functional>
#include <memory>
#include <span>
#include <vector>

#include "common/common_types.h"
#include "video_core/renderer_vulkan/nvn/nvn_impl.h"

namespace Vulkan::Nvn {

struct UploadPiece {
    u64 guest_offset;
    u64 staging_offset;
    u64 staging_size;
    u32 level;
    u32 layer;
    u32 cols;
    u32 rows;
    u32 slices;
    u32 width;
    u32 height;
    u32 depth;
    u32 tile_h;
    u32 tile_d;
};

struct UploadPlan {
    enum class Decode : u8 { None, Astc, Bcn };

    std::vector<UploadPiece> pieces;
    u64 staging_size{};
    bool linear{};
    Decode decode{Decode::None};
    VkImageAspectFlags aspect{VK_IMAGE_ASPECT_COLOR_BIT};
    const char* unsupported{nullptr};
};

struct UploadStats {
    u64 decode_ns{};
    u64 decode_bytes{};
};

[[nodiscard]] UploadPlan PlanStorageUpload(const Storage& s, u64 guest_size);

void FillStorageUpload(const Storage& s, const UploadPlan& plan, const u8* guest, u64 guest_size,
                       u8* staging, UploadStats* stats = nullptr, bool parallel = true);

[[nodiscard]] std::vector<VkBufferImageCopy> MakeUploadRegions(const Storage& s,
                                                                const UploadPlan& plan,
                                                                u64 staging_base);

[[nodiscard]] u32 DecodedTexelBytes(const HostFormat& host);

void DecodeBlocks(const HostFormat& host, const BlockInfo& block, std::span<const u8> blocks,
                  u32 width, u32 height, u32 slices, std::span<u8> out,
                  bool parallel = true);

void RunParallel(size_t count, const std::function<void(size_t)>& fn);

class ParallelTask {
public:
    ParallelTask() = default;
    ParallelTask(size_t count, std::function<void(size_t)> fn);
    ParallelTask(ParallelTask&&) noexcept = default;
    ParallelTask& operator=(ParallelTask&&) = delete;
    ParallelTask(const ParallelTask&) = delete;
    ParallelTask& operator=(const ParallelTask&) = delete;
    ~ParallelTask();

    void Wait();

private:
    std::shared_ptr<void> job;
};

void CopyUploadBytes(u8* destination, const u8* source, size_t size);

[[nodiscard]] bool ReadUploadBytes(VC::GuestMemory& memory, u64 address, u8* destination,
                                   size_t size);

[[nodiscard]] ParallelTask StartUploadRead(std::function<bool(u64, u8*, size_t)> read, u64 address,
                                           u8* destination, size_t size,
                                           std::shared_ptr<std::atomic<bool>> failed);

[[nodiscard]] u64 HashGuestBytes(const u8* data, u64 size);
[[nodiscard]] u64 HashGuestLevel(const Storage& s, const UploadPlan& plan, u32 level,
                                 const u8* data, u64 size);

[[nodiscard]] u64 SampleGuestBytes(const u8* data, u64 size, bool batch_lines = false);

[[nodiscard]] u64 SampleGuestBytesBy(
    u64 size, const std::function<void(u64 offset, u64 count, u8* destination)>& read,
    bool batch_lines = false);

}
