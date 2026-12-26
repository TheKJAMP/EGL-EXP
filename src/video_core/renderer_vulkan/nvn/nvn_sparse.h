// SPDX-FileCopyrightText: Copyright (c) 2026 seedds (nxnative)
// SPDX-FileCopyrightText: Copyright 2026 Vortex727 (FUKKO)
// SPDX-License-Identifier: GPL-3.0-or-later AND MIT


#pragma once

#include <algorithm>
#include <atomic>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "video_core/renderer_vulkan/nvn/nvn_impl.h"
#include "video_core/renderer_vulkan/nvn/nvn_sparse_layout.h"

namespace Vulkan::Nvn {

void CompactSparseImageBinds(std::vector<VkSparseImageMemoryBind>& binds, u32 granule_x,
                             u32 granule_y);

struct SparseAliasKey {
    u64 source{};
    u64 shape{};
    bool operator==(const SparseAliasKey&) const = default;
};
struct SparseAliasKeyHash {
    size_t operator()(const SparseAliasKey& key) const noexcept {
        u64 mixed = key.source * 0x9E3779B97F4A7C15ULL ^ key.shape;
        mixed ^= mixed >> 32;
        mixed *= 0xD6E8FEB86659FD93ULL;
        return static_cast<size_t>(mixed ^ (mixed >> 32));
    }
};

struct SparseTileSource {
    Pool* physical{};
    u64 offset{};
    u32 generation{};
};

void TrackSparseTiles(Context::Impl& impl, std::span<SparseTileSource> sources);

struct SparseGuestSnapshot {
    u64 hash{};
    u64 pool_serial{};
    u64 tracked_offset{};
    u32 generation{};
    bool has_hash{};

    void CaptureOverwrite(Context::Impl& impl, const SparseTileSource& source);
    [[nodiscard]] bool TrackedWrite(const Pool& pool) const;
};

enum class GpuContentLoss : u8 {
    None,
    GuestWrite,
    PoolGone,
    Budget,
    Superseded,
    Stale,
};

[[nodiscard]] std::string_view GpuContentLossName(GpuContentLoss loss) noexcept;

class SparsePagePool {
public:
    static constexpr u32 NoPage = ~0u;
    static constexpr u64 PageBytes = SPARSE_TILE_BYTES;
    static constexpr u32 PagesPerBlock = 64;
    static constexpr u32 CachedBlockLimit = 4;

    SparsePagePool(const MemoryAllocator& allocator, u64 budget_bytes);
    ~SparsePagePool();
    SparsePagePool(const SparsePagePool&) = delete;
    SparsePagePool& operator=(const SparsePagePool&) = delete;

    [[nodiscard]] u32 Allocate(u32 memory_type_bits);
    [[nodiscard]] u32 AcquireShared(const SparseAliasKey& key, u32 memory_type_bits, u64 epoch,
                                    bool& reused, bool allow_alloc = true);
    [[nodiscard]] bool IsShared(u32 page) const;
    [[nodiscard]] bool HoldsKey(u32 page, const SparseAliasKey& key) const;
    void MarkSharedStale(u32 page);
    void ClearSharedStale(u32 page);
    void NoteGpuWrite(u32 page);
    void DropParked(u64 address, u64 size, GpuContentLoss cause = GpuContentLoss::GuestWrite);
    [[nodiscard]] GpuContentLoss LastLoss(u64 source) const;
    [[nodiscard]] bool HoldGpuContents(std::span<const u32> pages) const;
    [[nodiscard]] u64 GpuContentLosses() const noexcept {
        return gpu_content_losses_.load(std::memory_order_acquire);
    }
    [[nodiscard]] u64 ParkedBytes() const;
    [[nodiscard]] SparseGuestSnapshot& GuestSnapshot(u32 page) {
        return snapshots_[page];
    }
    void Free(u32 page);
    [[nodiscard]] u64 SharedSavedBytes() const {
        std::scoped_lock lock{mutex_};
        return shared_extra_refs_ * PageBytes;
    }
    void TrimUnusedBlocks();
    [[nodiscard]] u64 FreeGeneration() const {
        std::scoped_lock lock{mutex_};
        return free_generation_;
    }
    struct Where {
        VkDeviceMemory memory{};
        VkDeviceSize offset{};
    };
    [[nodiscard]] Where Get(u32 page) const;
    [[nodiscard]] u64 UsedBytes() const;
    [[nodiscard]] u64 ReservedBytes() const;
    [[nodiscard]] u64 BudgetBytes() const noexcept {
        return budget_;
    }
    [[nodiscard]] bool HasRoom() const;
    struct BlockAllocationTotals {
        u64 count{};
        u64 nanoseconds{};
    };
    [[nodiscard]] BlockAllocationTotals BlockAllocations() const {
        std::scoped_lock lock{mutex_};
        return block_allocations_;
    }

private:
    struct Block {
        VmaAllocation allocation{};
        Where where;
        u32 type_bits{};
        u32 used_pages{};
    };

    u32 AllocateLocked(u32 memory_type_bits);
    void ReleaseLocked(u32 page);
    bool DropOneParkedLocked();

    const MemoryAllocator& allocator_;
    const u64 budget_;
    mutable std::mutex mutex_;
    std::vector<Block> blocks_;
    std::vector<u32> free_;
    std::vector<SparseGuestSnapshot> snapshots_;
    std::vector<u32> refs_;
    std::vector<u64> epoch_;
    std::vector<u8> stale_;
    std::vector<u8> gpu_written_;
    std::multimap<u64, u32> parked_;
    std::unordered_map<u64, GpuContentLoss> losses_;
    std::atomic<u64> gpu_content_losses_{0};
    std::unordered_map<SparseAliasKey, u32, SparseAliasKeyHash> by_key_;
    std::unordered_map<u32, SparseAliasKey> key_of_;
    u64 shared_extra_refs_{0};
    u64 used_{0};
    u64 free_generation_{0};
    BlockAllocationTotals block_allocations_;
    u32 empty_blocks_{0};
};

[[nodiscard]] bool UseAmdMkwAtlasTiles(const Device& device);

inline bool IsMkwTerrainMap(const Storage& s) {
    return s.layers == 1 && s.extent.width == s.extent.height &&
           ((s.desc.format == 1 && s.extent.width == 16384 && s.levels == 6) ||
            ((s.desc.format == 6 || s.desc.format == 18) && s.extent.width == 8192 && s.levels == 5));
}

class SparseBacking {
public:
    enum : u8 {
        Mapped = 1,
        Dirty = 2,
        Bound = 4,
        Queued = 8,
    };

    struct Uploads {
        std::vector<u32> tiles;
        std::vector<u32> tails;
        std::vector<u32> zero_tails;
    };

    [[nodiscard]] static std::shared_ptr<SparseBacking> Make(const Storage& s, const Device& device,
                                                             u64 pool_size, bool terrain_windows,
                                                             const char*& reason);
    [[nodiscard]] static std::shared_ptr<SparseBacking> FromLayout(SparseLayout layout);
    ~SparseBacking();

    [[nodiscard]] bool Attach(Context::Impl& impl, const Storage& s, const char*& reason);

    [[nodiscard]] const SparseLayout& Layout() const noexcept {
        return layout_;
    }
    [[nodiscard]] const UploadPlan& TailPlan() const noexcept {
        return tail_plan_;
    }

    template <typename MappedFn>
    void Remap(u64 begin, u64 end, MappedFn&& mapped) {
        layout_.ForEachUnit(
            begin, end,
            [&](u32 id) {
                SetMapped(tile_flags_[id], id, false,
                          mapped(layout_.TileOffset(id), SPARSE_TILE_BYTES));
            },
            [&](u32 layer) {
                SetMapped(tail_flags_[layer], layer, true,
                          mapped(static_cast<u64>(layer) * layout_.layer_size + layout_.tail_offset,
                                 layout_.TailSize()));
            });
    }
    void ContentChanged(u64 begin, u64 end);
    void NoteGpuWrite(std::optional<u32> level);
    struct GpuHoldings {
        u32 mapped{};
        u32 held{};

        [[nodiscard]] bool All() const noexcept {
            return mapped != 0 && held == mapped;
        }
        [[nodiscard]] bool Usable() const noexcept {
            return mapped != 0 && mapped - held <= mapped / 8;
        }
    };
    [[nodiscard]] GpuHoldings HeldGpuContents() const;
    [[nodiscard]] static bool MappedTilesBound(std::span<const u8> flags);
    void MarkAllDirty();

    [[nodiscard]] bool HasWork() const {
        if (pending_tiles_.empty() && pending_tails_.empty()) {
            return false;
        }
        return !starved_only_ || !pool_ || pool_->FreeGeneration() != starved_generation_;
    }

    [[nodiscard]] bool Prepare(Context::Impl& impl, const Storage& s, Uploads& uploads,
                               std::shared_ptr<const Storage> retain = {});

    [[nodiscard]] bool SharesPages() const noexcept {
        return share_;
    }
    void CaptureOverwrites(Context::Impl& impl, const Storage& s, std::span<const u32> tiles);

    [[nodiscard]] SparseGuestSnapshot& GuestSnapshot(u32 id) {
        const size_t first = static_cast<size_t>(id) * host_per_x_ * host_per_y_;
        return pool_->GuestSnapshot(tile_pages_[first]);
    }
    [[nodiscard]] u32 NextVerifyTile();
    void MarkTileDirty(u32 id);
    void MarkTailDirty(u32 layer);
    void CurrentUnits(std::vector<u32>& tiles, std::vector<u32>& tails) const;
    [[nodiscard]] bool TileBound(u32 id) const {
        return id < tile_flags_.size() && (tile_flags_[id] & Bound) != 0;
    }
    [[nodiscard]] bool TailBound(u32 layer) const {
        return layer < tail_flags_.size() && (tail_flags_[layer] & Bound) != 0;
    }

    [[nodiscard]] u64 BoundBytes() const noexcept {
        return bound_pages_ * SparsePagePool::PageBytes;
    }
    [[nodiscard]] u32 MappedTiles() const noexcept {
        return mapped_tiles_;
    }
    [[nodiscard]] u32 StarvedUnits() const noexcept {
        return starved_;
    }

private:
    SparseBacking() = default;

    struct HostTile {
        u32 level;
        u32 x;
        u32 y;
        u32 width;
        u32 height;
        u32 slot;
    };

    void SetMapped(u8& flags, u32 id, bool tail, bool mapped);
    void Queue(u8& flags, u32 id, bool tail);
    void HostTilesOfTile(u32 id, std::vector<HostTile>& out) const;
    std::vector<u32>& TilePages(u32 id);
    bool BindUnit(Context::Impl& impl, const Storage& s, bool tail, u32 id, bool bind,
                  std::vector<VkSparseImageMemoryBind>& image_binds,
                  std::vector<VkSparseMemoryBind>& opaque_binds, bool* reused = nullptr,
                  bool allow_alloc = true);
    Pool* TileSource(Context::Impl& impl, const Storage& s, u32 id, u64& source) const;
    [[nodiscard]] SparseAliasKey KeyOf(u64 source, u32 slot, u32 width, u32 height) const {
        u64 key_shape = shape_ ^ (static_cast<u64>(slot + 1) * 0xC2B2AE3D27D4EB4FULL);
        key_shape ^= ((static_cast<u64>(width) << 32) | height) * 0x9E3779B97F4A7C15ULL;
        return {source, key_shape};
    }
    void SetTilePagesStale(u32 id, bool stale);
    bool TilePagesCurrent(Context::Impl& impl, const Storage& s, u32 id);
    [[nodiscard]] std::span<const u32> PagesOfTile(u32 id) const {
        const size_t slots = static_cast<size_t>(host_per_x_) * host_per_y_;
        return std::span{tile_pages_}.subspan(id * slots, slots);
    }

    SparseLayout layout_;
    UploadPlan tail_plan_;
    std::shared_ptr<SparsePagePool> pool_;
    u32 granule_x_{};
    u32 granule_y_{};
    u32 host_per_x_{};
    u32 host_per_y_{};
    u32 tail_first_lod_{};
    u32 memory_type_bits_{};
    VkDeviceSize tail_size_{};
    VkDeviceSize tail_resource_offset_{};
    VkDeviceSize tail_stride_{};
    VkImageAspectFlags aspect_{VK_IMAGE_ASPECT_COLOR_BIT};
    std::vector<HostTile> tail_host_tiles_;
    std::vector<HostTile> tile_scratch_;
    std::vector<u8> tile_flags_;
    std::vector<u8> tail_flags_;
    std::vector<u32> tile_pages_;
    std::vector<std::vector<u32>> tail_pages_;
    std::vector<u32> pending_tiles_;
    std::vector<u32> pending_tails_;
    u64 bound_pages_{0};
    u32 mapped_tiles_{0};
    u32 starved_{0};
    u32 verify_cursor_{0};
    std::vector<u32> deferred_free_;
    bool starved_logged_{false};
    bool share_{false};
    u64 shape_{0};
    u64 gpu_noted_levels_{0};
    u64 gpu_noted_losses_{0};
    bool persistent_tails_{false};
    bool starved_only_{false};
    u64 starved_generation_{0};
};

}
