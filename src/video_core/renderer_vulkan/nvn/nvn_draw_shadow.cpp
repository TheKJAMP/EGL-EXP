// SPDX-FileCopyrightText: Copyright 2026 Vortex727 (FUKKO)
// SPDX-License-Identifier: GPL-3.0-or-later


#include <algorithm>
#include <bit>

#include <fmt/format.h>

#include "common/frame_stats.h"
#include "common/logging.h"
#include "video_core/renderer_vulkan/nvn/nvn_draw.h"
#include "video_core/renderer_vulkan/nvn/nvn_write_back.h"

namespace Vulkan::Nvn {
namespace {

constexpr size_t MAX_LIVE_COPY_SHADOWS = 32;
constexpr u64 SHADOW_ALIGNMENT = 256;
constexpr u64 MERGE_REACH = 256;
constexpr u32 MAX_LOGGED_SHADOWS = 96;
constexpr u64 MONITOR_MAX_ENTRY_BYTES = u64{32} << 20;

[[nodiscard]] constexpr bool Overlaps(u64 begin, u64 end, u64 other_begin, u64 other_end) {
    return begin < other_end && other_begin < end;
}

}

DrawContext::ShadowDecision DrawContext::ClassifyShadows(DrawPlan& plan) {
    plan.classified_revision = shadow_revision;
    ShadowDecision decision;
    decision.any =
        plan.shadow_candidates || (plan.raw_global && impl.try_storage_vram);
    if (shadows.empty()) {
        return decision;
    }
    if (plan.raw_global) {
        const bool keep_mirror_entries = impl.raw_keep_entries && impl.try_storage_vram;
        for (size_t i = 0; i < shadows.size(); ++i) {
            if (!keep_mirror_entries || !shadows[i].mirror) {
                decision.flush_mask.set(i);
                decision.flush_needed = true;
            }
        }
        decision.any = true;
        return decision;
    }
    static_assert(MAX_LIVE_SHADOWS < 0xFF);
    for (DrawPlan::RangeUse& use : plan.ranges) {
        if (!use.pool->SharesGuestMemory()) {
            continue;
        }
        use.shadow_index = NO_SHADOW;
        const u64 use_end = use.offset + use.size;
        for (u8 i = FirstShadow(*use.pool); i != NO_SHADOW; i = shadow_next[i]) {
            const Shadow& shadow = shadows[i];
            if (shadow.pool != use.pool || !Overlaps(use.offset, use_end, shadow.begin, shadow.end)) {
                continue;
            }
            decision.any = true;
            const bool served = use.pool->backing == Pool::Backing::Imported || use.shadowable ||
                                (use.direct_imported && impl.pool_mirror_mode == 0);
            const bool inside = served && use.info_index != DrawPlan::RangeUse::NO_INFO &&
                                use.offset >= shadow.begin && use_end <= shadow.end;
            if (inside) {
                if (use.shadow_index == NO_SHADOW) {
                    use.shadow_index = i;
                }
            } else {
                const bool mirror_ro =
                    shadow.mirror && use.shadowable && !use.write &&
                    use.info_index != DrawPlan::RangeUse::NO_INFO &&
                    (!plan.buffer_writes ||
                     std::ranges::none_of(plan.WriteSpan(), [&](const DrawPlan::RangeUse& other) {
                        return other.write && other.pool == use.pool &&
                               Overlaps(use.offset, use_end, other.offset,
                                        other.offset + other.size);
                    }));
                if (mirror_ro) {
                    if (pass_open && !impl.MirrorCurrent(*use.pool, use.offset, use.size)) {
                        decision.need_outside_pass = true;
                    }
                    continue;
                }
                decision.flush_mask.set(i);
                decision.flush_needed = true;
            }
        }
    }
    return decision;
}

void DrawContext::ApplyShadows(DrawPlan& plan, bool allow_create) {
    if (allow_create) {
        const ShadowDecision decision = ClassifyShadows(plan);
        if (!decision.any) {
            return;
        }
        if (decision.flush_needed) {
            const auto cause = plan.raw_global ? &DrawCounters::shadow_flush_raw
                                               : &DrawCounters::shadow_flush_conflict;
            const ShadowCopyBatch batch{*this};
            thread_local std::vector<Shadow> pending;
            pending.clear();
            for (size_t i = shadows.size(); i-- > 0;) {
                if (!decision.flush_mask.test(i)) {
                    continue;
                }
                if (!shadows[i].mirror) {
                    if (!pending.empty()) {
                        WriteBackMirrorEntries(pending, cause);
                        pending.clear();
                    }
                    FlushShadow(i, cause);
                    continue;
                }
                pending.push_back(shadows[i]);
                ++shadow_revision;
                indexed_shadows = 0;
                shadows.erase(shadows.begin() + static_cast<std::ptrdiff_t>(i));
            }
            WriteBackMirrorEntries(pending, cause);
        }
    }
    if (impl.pool_mirror_mode != 0) {
        ApplyMirrors(plan, allow_create);
        return;
    }
    bool snapshots_pending = false;
    if (plan.shadow_candidates) {
        const ShadowCopyBatch batch{*this};
        for (DrawPlan::RangeUse& use : plan.ranges) {
            if (!use.shadowable) {
                continue;
            }
            const u64 use_end = use.offset + use.size;
            if (FindShadow(*use.pool, use.offset, use_end) != shadows.size()) {
                continue;
            }
            if (!allow_create) {
                ++counters.shadow_skipped_open_pass;
                continue;
            }
            if (!ShadowIsAloneIn(plan, use)) {
                ++counters.shadow_skipped_alias;
                continue;
            }
            if (shadows.size() >= MAX_LIVE_COPY_SHADOWS || !CreateShadow(plan, use)) {
                ++counters.shadow_skipped_no_room;
                continue;
            }
            snapshots_pending |= shadows.back().snapshot_pending;
        }
    }
    if (snapshots_pending) {
        RecordShadowSnapshots();
    }
    if (shadows.empty()) {
        return;
    }
    for (DrawPlan::RangeUse& use : plan.ranges) {
        if (use.info_index == DrawPlan::RangeUse::NO_INFO ||
            !use.pool->SharesGuestMemory()) {
            continue;
        }
        const size_t index = FindShadow(*use.pool, use.offset, use.offset + use.size);
        if (index == shadows.size()) {
            continue;
        }
        const Shadow& shadow = shadows[index];
        scratch_buffers[use.info_index] = {shadow.buffer, shadow.offset + (use.offset - shadow.begin),
                                           use.size};
        use.redirected = true;
        ++counters.shadow_redirects;
    }
}

void DrawContext::ApplyMirrors(DrawPlan& plan, bool allow_create) {
    u32 served_bindings = 0;
    bool snapshots_pending = false;
    const auto serve = [&](DrawPlan::RangeUse& use, VkBuffer buffer) {
        scratch_buffers[use.info_index] = {buffer, use.offset, use.size};
        use.redirected = true;
        ++served_bindings;
    };
    const auto serve_entry = [&](DrawPlan::RangeUse& use, const Shadow& entry) {
        scratch_buffers[use.info_index] = {entry.buffer, entry.offset + (use.offset - entry.begin),
                                           use.size};
        use.redirected = true;
        ++served_bindings;
    };
    if (plan.raw_global) {
        for (Pool* const pool : impl.vram_storage_mirrored) {
            PoolMirror* const mirror = pool->vram_mirror.get();
            mirror_runs.clear();
            impl.MirrorTakeStale(*pool, 0, pool->size, mirror_runs);
            for (const auto& [begin, end] : mirror_runs) {
                mirror_copies.push_back({pool, begin, end});
            }
            if (!plan.raw_global_writes || FindShadow(*pool, 0, pool->size) != shadows.size()) {
                continue;
            }
            if (plan.raw_stores_written_through && mirror->written_through) {
                continue;
            }
            if (shadows.size() >= MAX_LIVE_SHADOWS) {
                const auto partial = std::ranges::find_if(shadows, [](const Shadow& entry) {
                    return entry.mirror && !entry.snapshot_pending &&
                           !(entry.begin == 0 && entry.end >= entry.pool->size);
                });
                if (partial == shadows.end()) {
                    ++counters.shadow_skipped_no_room;
                    continue;
                }
                FlushShadow(static_cast<size_t>(partial - shadows.begin()),
                            &DrawCounters::shadow_flush_conflict);
            }
            Shadow entry{pool, 0, pool->size, *mirror->buffer, 0, true};
            if (!MirrorSnapshot(0, pool->size, entry)) {
                ++counters.shadow_skipped_no_room;
                continue;
            }
            snapshots_pending = true;
            AddShadow(entry);
            ++counters.shadow_creates;
            counters.shadow_bytes_in += pool->size;
            impl.stats.vram_write_ranges.fetch_add(1, std::memory_order_relaxed);
            impl.stats.vram_write_bytes.fetch_add(pool->size, std::memory_order_relaxed);
        }
    }
    const auto matching_shadow = [&](const DrawPlan::RangeUse& use) {
        if (shadows.empty()) {
            return shadows.size();
        }
        if (plan.classified_revision == shadow_revision && !plan.raw_global &&
            use.shadow_index <= NO_SHADOW) {
            return use.shadow_index == NO_SHADOW ? shadows.size()
                                                 : static_cast<size_t>(use.shadow_index);
        }
        return FindShadow(*use.pool, use.offset, use.offset + use.size);
    };
    const auto host_write_overlaps = [&](const DrawPlan::RangeUse& use) {
        for (const DrawPlan::RangeUse& other : plan.WriteSpan()) {
            if (&other != &use && other.write && other.pool == use.pool && !other.redirected &&
                Overlaps(use.offset, use.offset + use.size, other.offset,
                         other.offset + other.size)) {
                return true;
            }
        }
        return false;
    };
    for (DrawPlan::RangeUse& use : plan.WriteSpan()) {
        if (!use.shadowable || !use.write) {
            continue;
        }
        const u64 use_end = use.offset + use.size;
        if (const size_t index = matching_shadow(use); index != shadows.size()) {
            serve_entry(use, shadows[index]);
            continue;
        }
        if (!allow_create) {
            ++counters.shadow_skipped_open_pass;
            impl.stats.vram_bindings_host.fetch_add(1, std::memory_order_relaxed);
            continue;
        }
        if (!ShadowIsAloneIn(plan, use)) {
            ++counters.shadow_skipped_alias;
            continue;
        }
        PoolMirror* const mirror = impl.VramMirror(*use.pool, true);
        if (mirror == nullptr) {
            const Debug::Config& debug = Debug::Get();
            const bool copy_shadow =
                impl.refused_shadow && !plan.raw_global && debug.shadow_storage &&
                use.size <= debug.refused_shadow_max_bytes && shadows.size() < MAX_LIVE_SHADOWS &&
                std::ranges::count_if(shadows, [](const Shadow& entry) { return !entry.mirror; }) <
                    static_cast<std::ptrdiff_t>(MAX_LIVE_COPY_SHADOWS);
            bool created = false;
            if (copy_shadow) {
                const ShadowCopyBatch batch{*this};
                created = CreateShadow(plan, use);
            }
            if (created) {
                serve_entry(use, shadows.back());
                snapshots_pending |= shadows.back().snapshot_pending;
                continue;
            }
            ++counters.shadow_skipped_no_room;
            if (debug.shadow_log && host_write_logged.size() < MAX_LOGGED_SHADOWS &&
                host_write_logged.emplace(use.pool->address, use.offset, use.size).second) {
                LOG_INFO(Render_Vulkan,
                         "[nvn] written storage range stays in host memory (pool has no mirror): "
                         "pool {:#x} ({:#x} bytes, flags {:#x}) range {:#x}+{:#x} for {} "
                         "vs={:016x} fs={:016x} cs={:016x}",
                         use.pool->address, use.pool->size, use.pool->flags, use.offset, use.size,
                         plan.graphics ? "a draw" : "a dispatch", ProfStageHash(0),
                         ProfStageHash(4), ProfStageHash(STAGE_COMPUTE));
            }
            continue;
        }
        if (shadows.size() >= MAX_LIVE_SHADOWS) {
            const Shadow& front = shadows.front();
            const bool served =
                std::ranges::any_of(plan.ranges, [&](const DrawPlan::RangeUse& other) {
                    return other.redirected && other.pool == front.pool &&
                           Overlaps(other.offset, other.offset + other.size, front.begin,
                                    front.end);
                });
            if (front.snapshot_pending || served) {
                ++counters.shadow_skipped_no_room;
                continue;
            }
            FlushShadow(0, &DrawCounters::shadow_flush_conflict);
        }
        Shadow entry{use.pool, use.offset, use_end, *mirror->buffer, use.offset, true};
        if (!MirrorSnapshot(use.offset, use.size, entry)) {
            ++counters.shadow_skipped_no_room;
            continue;
        }
        mirror_runs.clear();
        impl.MirrorTakeStale(*use.pool, use.offset, use.size, mirror_runs);
        for (const auto& [begin, end] : mirror_runs) {
            mirror_copies.push_back({use.pool, begin, end});
        }
        snapshots_pending = true;
        AddShadow(entry);
        ++counters.shadow_creates;
        counters.shadow_bytes_in += use.size;
        impl.stats.vram_write_ranges.fetch_add(1, std::memory_order_relaxed);
        impl.stats.vram_write_bytes.fetch_add(use.size, std::memory_order_relaxed);
        if (Debug::Get().shadow_log && shadow_logged.size() < MAX_LOGGED_SHADOWS &&
            shadow_logged.emplace(use.pool->address, use.offset, use.size).second) {
            LOG_INFO(Render_Vulkan,
                     "[nvn] pool mirror entry: pool {:#x} ({:#x} bytes, flags {:#x}) range "
                     "{:#x}+{:#x} for {} vs={:016x} fs={:016x} cs={:016x}",
                     use.pool->address, use.pool->size, use.pool->flags, use.offset, use.size,
                     plan.graphics ? "a draw" : "a dispatch", ProfStageHash(0), ProfStageHash(4),
                     ProfStageHash(STAGE_COMPUTE));
        }
        serve(use, *mirror->buffer);
    }
    u64 host_write_pools = 0;
    if (plan.buffer_writes) {
        for (const auto& use : plan.WriteSpan()) {
            if (use.write && !use.redirected) {
                host_write_pools |= u64{1} << (use.pool->serial & 63);
            }
        }
    }
    for (DrawPlan::RangeUse& use : plan.ranges) {
        if (!use.shadowable || use.write) {
            continue;
        }
        if (const size_t index = matching_shadow(use); index != shadows.size()) {
            serve_entry(use, shadows[index]);
            continue;
        }
        if ((host_write_pools & (u64{1} << (use.pool->serial & 63))) != 0 &&
            host_write_overlaps(use)) {
            continue;
        }
        const bool create = allow_create && (impl.pool_mirror_mode >= 2 || use.creates_mirror);
        PoolMirror* mirror = use.pool->vram_mirror.get();
        if (create && (!mirror || (!use.creates_mirror && !mirror->storage))) {
            mirror = impl.VramMirror(*use.pool, true, !use.creates_mirror);
        }
        if (mirror == nullptr) {
            continue;
        }
        if (!mirror->storage && plan.raw_global_writes) {
            impl.stats.vram_bindings_host.fetch_add(1, std::memory_order_relaxed);
            continue;
        }
        if ((!use.creates_mirror ||
             (mirror->prefetch && mirror->wanted && !mirror->ubo_dynamic &&
              (mirror->storage ||
               mirror->ubo_thrash_present == impl.stats.presents.load(std::memory_order_relaxed)) &&
              mirror->wanted->CoversSingleWord(use.offset, use.size))) &&
            mirror->write_epoch && mirror->pages.CoversSingleWord(use.offset, use.size) &&
            mirror->write_epoch->load(std::memory_order_acquire) == mirror->epoch_clean) {
            serve(use, *mirror->buffer);
            continue;
        }
        const bool reuse_prefetch = use.creates_mirror && mirror->prefetch && !allow_create;
        if (use.creates_mirror) {
            if (!mirror->storage) {
                if (mirror->ubo_dynamic) {
                    continue;
                }
                if (mirror->write_epoch) {
                    const u64 present = impl.stats.presents.load(std::memory_order_relaxed);
                    if (present != mirror->ubo_thrash_present) {
                        const u64 ep = mirror->write_epoch->load(std::memory_order_acquire);
                        if (mirror->ubo_thrash_present != ~u64{0} &&
                            ep - mirror->ubo_thrash_epoch > 64) {
                            if (++mirror->ubo_thrash_streak >= 4) {
                                mirror->ubo_dynamic = true;
                                if (mirror->wanted) {
                                    mirror->wanted->InvalidateAll();
                                }
                                mirror->wanted_dirty = false;
                                mirror->ubo_thrash_present = present;
                                mirror->ubo_thrash_epoch = ep;
                                LOG_INFO(
                                    Render_Vulkan,
                                    "[nvn] pool {:#x}: dynamic UBO writes detected, keeping in host memory",
                                    use.pool->address);
                                continue;
                            }
                        } else {
                            mirror->ubo_thrash_streak = 0;
                        }
                        mirror->ubo_thrash_present = present;
                        mirror->ubo_thrash_epoch = ep;
                    }
                }
            }
            if (!reuse_prefetch) {
                impl.MirrorMarkPrefetch(*use.pool, use.offset, use.size);
            }
        }
        if (!allow_create) {
            const bool current = impl.MirrorCurrent(*use.pool, use.offset, use.size);
            if (reuse_prefetch) {
                mirror->MarkWanted(use.pool->size, use.offset, use.size, current);
            }
            if (current) {
                serve(use, *mirror->buffer);
            } else {
                impl.stats.vram_bindings_host.fetch_add(1, std::memory_order_relaxed);
            }
            continue;
        }
        mirror_runs.clear();
        impl.MirrorTakeStale(*use.pool, use.offset, use.size, mirror_runs);
        for (const auto& [begin, end] : mirror_runs) {
            mirror_copies.push_back({use.pool, begin, end});
        }
        serve(use, *mirror->buffer);
    }
    if (served_bindings) {
        impl.stats.vram_bindings.fetch_add(served_bindings, std::memory_order_relaxed);
    }
    RecordMirrorCopies();
    if (snapshots_pending) {
        RecordShadowSnapshots();
    }
}

bool DrawContext::MirrorSnapshot(u64 begin, u64 size, Shadow& entry) {
    if (!AllocShadow(size, begin, entry.snapshot, entry.snapshot_offset)) {
        return false;
    }
    entry.snapshot_pending = true;
    return true;
}

void DrawContext::RecordShadowSnapshots() {
    GpuProf::Flight* const prof = ProfFlight();
    const GpuProf::Scope prof_scope{
        prof, prof ? host->HostCmd() : vk::CommandBuffer{},
        prof ? GpuProf::Tag{.kind = GpuProf::Kind::Copy, .hash_a = GpuProf::SUB_SHADOW}
             : GpuProf::Tag{}};
    thread_local std::vector<BufferAccess> accesses;
    accesses.clear();
    for (const Shadow& entry : shadows) {
        if (entry.snapshot_pending) {
            accesses.push_back({entry.buffer, entry.offset,
                                entry.offset + (entry.end - entry.begin), false});
            accesses.push_back({entry.snapshot, entry.snapshot_offset,
                                entry.snapshot_offset + (entry.end - entry.begin), true});
        }
    }
    host->HostBeginBufferOp(accesses);
    std::array<VkBufferCopy, MAX_LIVE_SHADOWS> regions;
    size_t count = 0;
    VkBuffer source{};
    VkBuffer destination{};
    const auto flush = [&] {
        if (count != 0) {
            host->HostCmd().CopyBuffer(source, destination, std::span{regions}.first(count));
            count = 0;
        }
    };
    for (Shadow& entry : shadows) {
        if (!entry.snapshot_pending) {
            continue;
        }
        entry.snapshot_pending = false;
        if (entry.buffer != source || entry.snapshot != destination) {
            flush();
            source = entry.buffer;
            destination = entry.snapshot;
        }
        regions[count++] = {.srcOffset = entry.offset,
                            .dstOffset = entry.snapshot_offset,
                            .size = entry.end - entry.begin};
    }
    flush();
    host->HostEndBufferOp();
}

void DrawContext::RecordMirrorCopies(bool before_vertex_input) {
    if (mirror_copies.empty()) {
        return;
    }
    for (size_t i = 0; i < mirror_copies.size(); ++i) {
        MirrorCopy copy = mirror_copies[i];
        for (u8 j = FirstShadow(*copy.pool); j != NO_SHADOW; j = shadow_next[j]) {
            const Shadow& entry = shadows[j];
            if (entry.pool != copy.pool || !entry.mirror || entry.snapshot_pending ||
                !Overlaps(copy.begin, copy.end, entry.begin, entry.end)) {
                continue;
            }
            impl.MirrorInvalidate(*copy.pool, copy.begin, copy.end - copy.begin);
            if (entry.end < copy.end) {
                mirror_copies.push_back({copy.pool, entry.end, copy.end});
            }
            copy.end = (std::max)(copy.begin, entry.begin);
            if (copy.end == copy.begin) {
                break;
            }
        }
        mirror_copies[i] = copy;
    }
    std::erase_if(mirror_copies, [](const MirrorCopy& copy) { return copy.end <= copy.begin; });
    if (mirror_copies.empty()) {
        return;
    }
    std::ranges::sort(mirror_copies, [](const MirrorCopy& a, const MirrorCopy& b) {
        return a.pool != b.pool ? a.pool < b.pool : a.begin < b.begin;
    });
    u64 bytes = 0;
    for (const MirrorCopy& copy : mirror_copies) {
        bytes += copy.end - copy.begin;
    }
    GpuProf::Flight* const prof = ProfFlight();
    const GpuProf::Scope prof_scope{
        prof, prof ? host->HostCmd() : vk::CommandBuffer{},
        prof ? GpuProf::Tag{.kind = GpuProf::Kind::Upload,
                            .count = static_cast<u32>((std::min<u64>)(bytes, ~u32{0})),
                            .hash_a = GpuProf::SUB_MIRROR}
             : GpuProf::Tag{}};
    thread_local std::vector<BufferAccess> accesses;
    accesses.clear();
    for (const MirrorCopy& copy : mirror_copies) {
        accesses.push_back({copy.pool->Handle(), copy.begin, copy.end, false});
        accesses.push_back({*copy.pool->vram_mirror->buffer, copy.begin, copy.end, true});
    }
    host->HostBeginBufferOp(accesses);
    for (size_t i = 0; i < mirror_copies.size();) {
        Pool* const pool = mirror_copies[i].pool;
        impl.NoteUse(*pool, host->HostFlight().seq);
        mirror_regions.clear();
        for (; i < mirror_copies.size() && mirror_copies[i].pool == pool; ++i) {
            const MirrorCopy& copy = mirror_copies[i];
            if (!mirror_regions.empty() &&
                mirror_regions.back().srcOffset + mirror_regions.back().size >= copy.begin) {
                const u64 end = (std::max)(mirror_regions.back().srcOffset +
                                               mirror_regions.back().size,
                                           copy.end);
                mirror_regions.back().size = end - mirror_regions.back().srcOffset;
                continue;
            }
            mirror_regions.push_back(
                {.srcOffset = copy.begin, .dstOffset = copy.begin, .size = copy.end - copy.begin});
        }
        host->HostCmd().CopyBuffer(pool->Handle(), *pool->vram_mirror->buffer, mirror_regions);
    }
    if (before_vertex_input) {
        const VkMemoryBarrier barrier{
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_INDEX_READ_BIT,
        };
        host->HostCmd().PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT,
                                        VK_PIPELINE_STAGE_VERTEX_INPUT_BIT, 0, barrier);
    }
    host->HostEndBufferOp();
    mirror_copies.clear();
}

void DrawContext::PrefetchMirrors() {
    if (!impl.ubo_mirror && (impl.vtxcov & (VTXCOV_INPASS | VTXCOV_SHADER_WRITES)) == 0) {
        return;
    }
    const auto* const memory = impl.guest.load(std::memory_order_acquire);
    for (const auto& group : impl.vram_prefetch_mirrors) {
        u64 pending = group->pending.Drain(group->tracker == memory);
        while (pending != 0) {
            Pool* const pool = group->pools[std::countr_zero(pending)];
            pending &= pending - 1;
            mirror_runs.clear();
            impl.MirrorTakeStaleWanted(*pool, mirror_runs);
            for (const auto& [begin, end] : mirror_runs) {
                mirror_copies.push_back({pool, begin, end});
            }
        }
    }
    RecordMirrorCopies();
}

u8 DrawContext::FirstShadow(const Pool& pool) const {
    if (shadows.empty()) {
        return NO_SHADOW;
    }
    if (shadows.size() == 1) {
        shadow_next[0] = NO_SHADOW;
        return shadows.front().pool == &pool ? 0 : NO_SHADOW;
    }
    if (indexed_shadows == 0) {
        occupied_shadow_buckets.fill(0);
    }
    while (indexed_shadows < shadows.size()) {
        const auto i = static_cast<u8>(indexed_shadows++);
        const auto slot = shadows[i].pool->serial % shadow_buckets.size();
        auto& bucket = shadow_buckets[slot];
        auto& occupied = occupied_shadow_buckets[slot / 64];
        const u64 bit = u64{1} << (slot % 64);
        if (!(occupied & bit)) {
            occupied |= bit;
            bucket.first = i;
        } else {
            shadow_next[bucket.last] = i;
        }
        bucket.last = i;
        shadow_next[i] = NO_SHADOW;
    }
    const auto slot = pool.serial % shadow_buckets.size();
    return occupied_shadow_buckets[slot / 64] & (u64{1} << (slot % 64))
               ? shadow_buckets[slot].first
               : NO_SHADOW;
}

size_t DrawContext::FindShadow(const Pool& pool, u64 begin, u64 end) const {
    for (u8 i = FirstShadow(pool); i != NO_SHADOW; i = shadow_next[i]) {
        if (shadows[i].pool == &pool && begin >= shadows[i].begin && end <= shadows[i].end) {
            return i;
        }
    }
    return shadows.size();
}

bool DrawContext::ShadowIsAloneIn(const DrawPlan& plan, const DrawPlan::RangeUse& candidate) const {
    const u64 end = candidate.offset + candidate.size;
    for (const DrawPlan::RangeUse& other : plan.ranges) {
        if (&other == &candidate || other.pool != candidate.pool ||
            !Overlaps(candidate.offset, end, other.offset, other.offset + other.size)) {
            continue;
        }
        const bool inside = other.info_index != DrawPlan::RangeUse::NO_INFO &&
                            other.offset >= candidate.offset && other.offset + other.size <= end;
        if (!inside) {
            return false;
        }
    }
    return true;
}

bool DrawContext::AllocShadow(u64 size, u64 begin, VkBuffer& buffer, u64& offset) {
    InFlight& flight = host->HostFlight();
    const u64 skew = begin % SHADOW_ALIGNMENT;
    const auto start_in = [&](const ShadowChunk& chunk) {
        return (chunk.used + SHADOW_ALIGNMENT - 1) / SHADOW_ALIGNMENT * SHADOW_ALIGNMENT + skew;
    };
    if (flight.shadow.empty() || start_in(*flight.shadow.back()) + size > flight.shadow.back()->size) {
        std::shared_ptr<ShadowChunk> chunk = resources.AcquireShadow(size + 2 * SHADOW_ALIGNMENT);
        if (!chunk) {
            return false;
        }
        flight.shadow.push_back(std::move(chunk));
    }
    ShadowChunk& chunk = *flight.shadow.back();
    offset = start_in(chunk);
    chunk.used = offset + size;
    buffer = *chunk.buffer;
    return true;
}

bool DrawContext::CreateShadow(DrawPlan& plan, const DrawPlan::RangeUse& use) {
    VkBuffer home = use.pool->Handle();
    u64 home_offset = use.offset;
    if (use.direct_imported) {
        const Pool::SplitRun* const run = use.pool->FindSplitRun(use.offset, use.size);
        if (run == nullptr) {
            return false;
        }
        home = *run->imported.buffer;
        home_offset = use.offset - run->offset;
    }
    VkBuffer buffer{};
    u64 offset = 0;
    if (!AllocShadow(use.size, use.offset, buffer, offset)) {
        return false;
    }
    VkBuffer snapshot{};
    u64 snapshot_offset = 0;
    if (impl.WriteBackMerger() != nullptr &&
        !AllocShadow(use.size, use.offset, snapshot, snapshot_offset)) {
        return false;
    }
    GpuProf::Flight* const prof = ProfFlight();
    const GpuProf::Scope prof_scope{
        prof, prof ? host->HostCmd() : vk::CommandBuffer{},
        prof ? GpuProf::Tag{.kind = GpuProf::Kind::Copy,
                            .count = static_cast<u32>(use.size),
                            .hash_a = GpuProf::SUB_SHADOW}
             : GpuProf::Tag{}};
    const std::array<BufferAccess, 2> accesses{{
        {home, home_offset, home_offset + use.size, false},
        {buffer, offset, offset + use.size, true},
    }};
    host->HostBeginBufferOp(accesses);
    const VkBufferCopy region{.srcOffset = home_offset, .dstOffset = offset, .size = use.size};
    host->HostCmd().CopyBuffer(home, buffer, region);
    EndShadowCopy();
    AddShadow({.pool = use.pool,
               .begin = use.offset,
               .end = use.offset + use.size,
               .buffer = buffer,
               .offset = offset,
               .snapshot = snapshot,
               .snapshot_offset = snapshot_offset,
               .snapshot_pending = snapshot != VK_NULL_HANDLE,
               .home = home,
               .home_offset = home_offset});
    ++counters.shadow_creates;
    counters.shadow_bytes_in += use.size;
    if (Debug::Get().shadow_log && shadow_logged.size() < MAX_LOGGED_SHADOWS &&
        shadow_logged.emplace(use.pool->address, use.offset, use.size).second) {
        LOG_INFO(Render_Vulkan,
                 "[nvn] storage shadow: pool {:#x} ({:#x} bytes, flags {:#x}) range {:#x}+{:#x} "
                 "for {} vs={:016x} fs={:016x} cs={:016x}",
                 use.pool->address, use.pool->size, use.pool->flags, use.offset, use.size,
                 plan.graphics ? "a draw" : "a dispatch", ProfStageHash(0), ProfStageHash(4),
                 ProfStageHash(STAGE_COMPUTE));
    }
    return true;
}

void DrawContext::OnCpuWrite(Pool& pool, u64 offset, u64 size) {
    InvalidateInlineUniformCopies(pool, offset, size);
    if (host == nullptr || size == 0 || offset >= pool.size) {
        return;
    }
    const u64 end = offset + (std::min)(size, pool.size - offset);
    if (!HasOverlappingShadow(pool, offset, end)) {
        return;
    }

    EndPass();
    host->HostFlushBarrier();
    for (u8 i = FirstShadow(pool); i != NO_SHADOW; i = shadow_next[i]) {
        const Shadow& shadow = shadows[i];
        if (shadow.pool != &pool || shadow.begin >= end || offset >= shadow.end) {
            continue;
        }
        const u64 begin = (std::max)(shadow.begin, offset);
        const u64 finish = (std::min)(shadow.end, end);
        const u64 copy_begin = begin & ~u64{3};
        const u64 copy_end = (finish + 3) & ~u64{3};
        if (copy_begin < shadow.begin || copy_end > shadow.end) {
            continue;
        }
        const u64 delta = copy_begin - shadow.begin;
        const u64 bytes = copy_end - copy_begin;
        const VkBufferCopy result{.srcOffset = shadow.mirror ? copy_begin
                                                             : shadow.home_offset + delta,
                                   .dstOffset = shadow.offset + delta,
                                   .size = bytes};
        host->HostCmd().CopyBuffer(shadow.mirror ? pool.Handle() : shadow.home, shadow.buffer,
                                   result);
        if (shadow.snapshot != VK_NULL_HANDLE) {
            const VkBufferCopy snapshot{.srcOffset = result.srcOffset,
                                        .dstOffset = shadow.snapshot_offset + delta,
                                        .size = bytes};
            host->HostCmd().CopyBuffer(shadow.mirror ? pool.Handle() : shadow.home,
                                       shadow.snapshot, snapshot);
        }
    }
    MarkShadowCopy();
}

void DrawContext::FlushShadow(size_t index, std::atomic<u64> DrawCounters::*cause) {
    const Shadow shadow = shadows[index];
    ++shadow_revision;
    indexed_shadows = 0;
    shadows.erase(shadows.begin() + static_cast<std::ptrdiff_t>(index));
    if (shadow.mirror) {
        WriteBackMirrorEntries({&shadow, 1}, cause);
        return;
    }
    const u64 size = shadow.end - shadow.begin;
    GpuProf::Flight* const prof = ProfFlight();
    const GpuProf::Scope prof_scope{
        prof, prof ? host->HostCmd() : vk::CommandBuffer{},
        prof ? GpuProf::Tag{.kind = GpuProf::Kind::Copy,
                            .count = static_cast<u32>(size),
                            .hash_a = GpuProf::SUB_SHADOW}
             : GpuProf::Tag{}};
    if (shadow.snapshot != VK_NULL_HANDLE) {
        const auto widened = [size](VkBuffer buffer, u64 begin, bool write) {
            return BufferAccess{buffer, begin > MERGE_REACH ? begin - MERGE_REACH : 0,
                                begin + size + MERGE_REACH, write};
        };
        const std::array<BufferAccess, 3> accesses{{
            widened(shadow.buffer, shadow.offset, false),
            widened(shadow.snapshot, shadow.snapshot_offset, false),
            widened(shadow.home, shadow.home_offset, true),
        }};
        host->HostBeginBufferOp(accesses);
        const MergeRange range{.result = shadow.buffer,
                               .result_off = shadow.offset,
                               .snapshot = shadow.snapshot,
                               .snapshot_off = shadow.snapshot_offset,
                               .guest = shadow.home,
                               .guest_off = shadow.home_offset,
                               .size = size};
        impl.WriteBackMerger()->Record(host->HostCmd(), {&range, 1});
    } else {
        const std::array<BufferAccess, 2> accesses{{
            {shadow.buffer, shadow.offset, shadow.offset + size, false},
            {shadow.home, shadow.home_offset, shadow.home_offset + size, true},
        }};
        host->HostBeginBufferOp(accesses);
        const VkBufferCopy region{
            .srcOffset = shadow.offset, .dstOffset = shadow.home_offset, .size = size};
        host->HostCmd().CopyBuffer(shadow.buffer, shadow.home, region);
    }
    if (shadow.pool->backing == Pool::Backing::Imported) {
        host->HostNotePoolWrite(*shadow.pool, shadow.begin, size);
    } else {
        host->HostNoteDirectPoolWrite(*shadow.pool, shadow.begin, size);
    }
    EndShadowCopy();
    (counters.*cause)++;
    counters.shadow_bytes_out += size;
}

void DrawContext::MarkShadowCopy() {
    if (shadow_batch_depth != 0) {
        shadow_batch_copied = true;
    } else {
        host->HostMarkWritten();
    }
}

void DrawContext::EndShadowCopy() {
    if ((host->HostBarrierMerge() & BARRIER_MERGE_BUFFERS) != 0) {
        host->HostEndBufferOp();
    } else {
        MarkShadowCopy();
    }
}

void DrawContext::WriteBackMirrorEntries(std::span<const Shadow> entries,
                                         std::atomic<u64> DrawCounters::*cause) {
    if (entries.empty()) {
        return;
    }
    u64 bytes = 0;
    const Common::FrameStats::Scope timing{Common::FrameStats::Cause::MirrorWriteback};
    for (const Shadow& entry : entries) {
        bytes += entry.end - entry.begin;
    }
    GpuProf::Flight* const prof = ProfFlight();
    const GpuProf::Scope prof_scope{
        prof, prof ? host->HostCmd() : vk::CommandBuffer{},
        prof ? GpuProf::Tag{.kind = GpuProf::Kind::Copy,
                            .count = static_cast<u32>((std::min<u64>)(bytes, ~u32{0})),
                            .hash_a = GpuProf::SUB_SHADOW}
             : GpuProf::Tag{}};
    thread_local std::vector<BufferAccess> accesses;
    accesses.clear();
    for (const Shadow& entry : entries) {
        const u64 length = entry.end - entry.begin;
        const auto widen = [&](VkBuffer buffer, u64 begin, u64 end, bool write) {
            accesses.push_back({buffer, begin > MERGE_REACH ? begin - MERGE_REACH : 0,
                                end + MERGE_REACH, write});
        };
        widen(entry.buffer, entry.begin, entry.end, false);
        widen(entry.snapshot, entry.snapshot_offset, entry.snapshot_offset + length, false);
        widen(entry.pool->Handle(), entry.begin, entry.end, true);
    }
    host->HostBeginBufferOp(accesses);
    WriteBackMerge* const merge = impl.WriteBackMerger();
    if (merge != nullptr) {
        thread_local std::vector<MergeRange> ranges;
        ranges.clear();
        VC::GuestMemory* const memory = impl.guest.load(std::memory_order_acquire);
        for (const Shadow& entry : entries) {
            PoolMirror& mirror = *entry.pool->vram_mirror;
            const u32 stat_slot = mirror.monitor ? mirror.monitor->slot : u32{0xFFFFFFFFu};
            const auto add_range = [&](u64 begin, u64 end, bool lines) {
                ranges.push_back({.result = entry.buffer,
                                  .result_off = begin,
                                  .snapshot = entry.snapshot,
                                  .snapshot_off = entry.snapshot_offset + (begin - entry.begin),
                                  .guest = entry.pool->Handle(),
                                  .guest_off = begin,
                                  .size = end - begin,
                                  .stat_slot = stat_slot,
                                  .lines = lines});
            };
            if (mirror.line_guard == nullptr || memory == nullptr) {
                add_range(entry.begin, entry.end, false);
                continue;
            }
            auto& plan = host->HostFlight().line_merges[mirror.line_guard.get()];
            mirror.line_guard->RecordInto(plan, entry.begin, entry.end);
            if (plan.disarm_all) {
                memory->DisarmAccessTrap(mirror.track_id, entry.pool->address, entry.pool->size);
            }
            for (const auto& [first, last] : plan.arm) {
                memory->ArmAccessTrap(mirror.track_id, entry.pool->address + first * MirrorPages::PAGE,
                                      (last - first + 1) * MirrorPages::PAGE);
                if (mirror.monitor) {
                    mirror.monitor->armed_pages.fetch_add(last - first + 1,
                                                          std::memory_order_relaxed);
                    mirror.monitor->armed_runs.fetch_add(1, std::memory_order_relaxed);
                }
            }
            for (const MirrorLineGuard::Run& run : plan.runs) {
                add_range(run.begin, run.end, run.lines);
            }
        }
        merge->Record(host->HostCmd(), ranges);
    } else {
        for (const Shadow& entry : entries) {
            const VkBufferCopy region{
                .srcOffset = entry.begin, .dstOffset = entry.begin, .size = entry.end - entry.begin};
            host->HostCmd().CopyBuffer(entry.buffer, entry.pool->Handle(), region);
        }
        impl.stats.vram_write_backs_plain.fetch_add(entries.size(), std::memory_order_relaxed);
    }
    for (const Shadow& entry : entries) {
        host->HostNoteMirrorWriteBack(*entry.pool, entry.begin, entry.end - entry.begin);
        (counters.*cause)++;
        counters.shadow_bytes_out += entry.end - entry.begin;
        if (const std::shared_ptr<MirrorMonitor>& monitor = entry.pool->vram_mirror->monitor;
            monitor) {
            const u64 length = entry.end - entry.begin;
            monitor->entries.fetch_add(1, std::memory_order_relaxed);
            monitor->entry_bytes.fetch_add(length, std::memory_order_relaxed);
            const bool whole_pool = entry.begin == 0 && entry.end >= entry.pool->size;
            if (whole_pool) {
                monitor->whole_entries.fetch_add(1, std::memory_order_relaxed);
            } else if (length <= MONITOR_MAX_ENTRY_BYTES && !entry.pool->vram_mirror->line_guard) {
                if (VC::GuestMemory* const memory = impl.guest.load(std::memory_order_acquire)) {
                    memory->ArmAccessTrap(entry.pool->vram_mirror->track_id,
                                          entry.pool->address + entry.begin, length);
                    monitor->armed_pages.fetch_add(
                        (length + MirrorPages::PAGE - 1) / MirrorPages::PAGE,
                        std::memory_order_relaxed);
                    monitor->armed_runs.fetch_add(1, std::memory_order_relaxed);
                }
            }
        }
    }
    host->HostEndBufferOp();
}

void DrawContext::FlushShadows() {
    if (shadows.empty()) {
        return;
    }
    if (pass_open) {
        EndPass(BreakCause::ShadowAlias);
    }
    thread_local std::vector<Shadow> entries;
    entries.clear();
    for (const Shadow& shadow : shadows) {
        if (shadow.mirror) {
            entries.push_back(shadow);
        }
    }
    ++shadow_revision;
    indexed_shadows = 0;
    std::erase_if(shadows, [](const Shadow& shadow) { return shadow.mirror; });
    WriteBackMirrorEntries(entries, &DrawCounters::shadow_flush_segment);
    const ShadowCopyBatch batch{*this};
    while (!shadows.empty()) {
        FlushShadow(0, &DrawCounters::shadow_flush_segment);
    }
}

void DrawContext::FlushShadowsOverlapping(const Pool& pool, u64 offset, u64 size) {
    if (!pool.SharesGuestMemory() || !MayHaveShadow(pool)) {
        return;
    }
    const u64 end = offset + size;
    const ShadowCopyBatch batch{*this};
    for (size_t i = shadows.size(); i-- > 0;) {
        if (shadows[i].pool != &pool || !Overlaps(offset, end, shadows[i].begin, shadows[i].end)) {
            continue;
        }
        if (pass_open) {
            EndPass(BreakCause::ShadowAlias);
        }
        FlushShadow(i, &DrawCounters::shadow_flush_conflict);
    }
}

bool DrawContext::HasOverlappingShadow(const Pool& pool, u64 begin, u64 end) const noexcept {
    for (u8 i = FirstShadow(pool); i != NO_SHADOW; i = shadow_next[i]) {
        const Shadow& shadow = shadows[i];
        if (shadow.pool == &pool && Overlaps(begin, end, shadow.begin, shadow.end)) {
            return true;
        }
    }
    return false;
}

void DrawContext::NoteExtraRead(const BufferRef& ref, u64 size) {
    if (ref.pool != nullptr && ref.pool->SharesGuestMemory() &&
        (Debug::Get().shadow_storage || impl.pool_mirror_mode != 0)) {
        extra_uses.push_back({ref.pool, ref.pool_offset, size});
    }
}

void DrawContext::ResolveIndirectSource(BufferRef& ref, u64 size) {
    if (ref.pool == nullptr || !ref.pool->SharesGuestMemory()) {
        return;
    }
    if (ref.pool->vram_mirror) {
        const u64 end = ref.pool_offset + size;
        const size_t covering = FindShadow(*ref.pool, ref.pool_offset, end);
        bool serve = covering != shadows.size() && shadows[covering].mirror;
        if (!serve && impl.MirrorCurrent(*ref.pool, ref.pool_offset, size)) {
            serve = true;
            for (u8 i = FirstShadow(*ref.pool); i != NO_SHADOW; i = shadow_next[i]) {
                const Shadow& entry = shadows[i];
                if (!entry.mirror && entry.pool == ref.pool &&
                    Overlaps(ref.pool_offset, end, entry.begin, entry.end)) {
                    serve = false;
                    break;
                }
            }
        }
        if (serve) {
            ref.buffer = *ref.pool->vram_mirror->buffer;
            ref.offset = ref.pool_offset;
            impl.stats.vram_bindings.fetch_add(1, std::memory_order_relaxed);
            return;
        }
    }
    if (!shadows.empty()) {
        FlushShadowsOverlapping(*ref.pool, ref.pool_offset, (std::max<u64>)(size, 1));
    }
    NoteExtraRead(ref, size);
}

}
