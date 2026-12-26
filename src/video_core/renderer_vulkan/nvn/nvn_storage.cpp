// SPDX-FileCopyrightText: Copyright (c) 2026 seedds (nxnative)
// SPDX-FileCopyrightText: Copyright 2026 Vortex727 (FUKKO)
// SPDX-License-Identifier: GPL-3.0-or-later AND MIT


#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <optional>
#include <unordered_set>
#include <utility>
#include <vector>

#include <fmt/format.h>

#include <algorithm>
#include <limits>
#include <vector>

#include "common/assert.h"
#include "common/boot_counter.h"
#include "common/cityhash.h"
#include "common/frame_stats.h"
#include "common/host_memory.h"
#include "common/logging.h"
#include "common/settings.h"
#include "video_core/nx2.h"
#include "video_core/renderer_vulkan/nvn/nvn_impl.h"
#include "video_core/renderer_vulkan/nvn/nvn_draw.h"
#include "video_core/renderer_vulkan/nvn/nvn_draw_resources.h"

#include "video_core/renderer_vulkan/nvn/nvn_sparse.h"
#include "video_core/renderer_vulkan/nvn/nvn_storage_pressure.h"
#include "video_core/renderer_vulkan/nvn/nvn_upload.h"
#include "video_core/textures/decoders.h"

namespace Vulkan::Nvn {
namespace {

u32 Mip(u32 size, u32 level) {
    return (std::max)(size >> level, 1u);
}

}

u64 Context::Impl::PollTick() {
    constexpr u64 IDLE_FRAME_TICKS = 4;
    const auto now = std::chrono::steady_clock::now();
    const u64 presents = stats.presents.load(std::memory_order_relaxed);
    if (poll_last_change == std::chrono::steady_clock::time_point{}) {
        poll_presents_seen = presents;
        poll_last_change = now;
        poll_tick = (std::max)(poll_tick, presents);
        poll_tick_at_change = poll_tick;
    } else if (presents != poll_presents_seen) {
        const u64 idle_ticks = poll_tick - poll_tick_at_change;
        const u64 advance = presents > poll_presents_seen ? presents - poll_presents_seen : 0;
        const u64 ordinary = (std::max)(IDLE_FRAME_TICKS, poll_frame_ticks_x8 / 4);
        const u64 frame_ms = static_cast<u64>(
            std::chrono::duration_cast<std::chrono::milliseconds>(now - poll_last_change).count());
        const u64 frame_x8 = (std::min)(frame_ms / 2 / (std::max)(advance, u64{1}), ordinary * 8);
        poll_frame_ticks_x8 = (poll_frame_ticks_x8 * 7 + frame_x8 + 4) / 8;
        poll_tick_at_change += advance + (idle_ticks > ordinary ? idle_ticks : 0);
        poll_tick = (std::max)(poll_tick, poll_tick_at_change);
        poll_presents_seen = presents;
        poll_last_change = now;
    }
    const u64 idle =
        static_cast<u64>(std::chrono::duration_cast<std::chrono::milliseconds>(now - poll_last_change)
                             .count()) /
        16;
    poll_tick = (std::max)(poll_tick, poll_tick_at_change + idle);
    return poll_tick;
}

bool Context::Impl::TakePoolCpuWrites(Pool& pool) {
    if (!mirror_hash_tracked) {
        return false;
    }
    VC::GuestMemory* const memory = guest.load(std::memory_order_acquire);
    if (memory == nullptr) {
        return false;
    }
    if (!pool.split_runs.empty()) {
        const u64 raw_epoch = split_raw_epoch.load(std::memory_order_acquire);
        const u64 unaliased_epoch = split_raw_epoch_unaliased.load(std::memory_order_acquire);
        const bool unaliased_changed = unaliased_epoch != pool.split_raw_epoch_unaliased_seen;
        pool.split_raw_epoch_unaliased_seen = unaliased_epoch;
        if (raw_epoch != pool.split_raw_epoch_seen) {
            pool.split_raw_epoch_seen = raw_epoch;
            if ((!mario_kart_world || !mkw_lazy_raw) &&
                (!pool.raw_written_through || unaliased_changed)) {
                pool.ClearAllMirrorTrusted();
            }
            pool.raw_write_gen = ++pool.cpu_write_gen;
        }
    }
    if (pool.has_landed_writebacks.load(std::memory_order_acquire)) {
        thread_local std::vector<std::pair<u64, u64>> writebacks;
        writebacks.clear();
        {
            std::scoped_lock lock{pool.dirty_mutex};
            writebacks.swap(pool.landed_writebacks);
            pool.has_landed_writebacks.store(false, std::memory_order_relaxed);
        }
        if (!writebacks.empty()) {
            ++pool.cpu_write_gen;
            for (const auto& [offset, end] : writebacks) {
                for (u64 page = offset / Pool::MIRROR_PAGE; page * Pool::MIRROR_PAGE < end;
                     ++page) {
                    const size_t index = static_cast<size_t>(page);
                    if (index < pool.page_write_gen.size()) {
                        pool.page_write_gen[index] = pool.cpu_write_gen;
                    }
                }
            }
        }
    }
    if (pool.mirror_track == 0) {
        if (pool.mirror_track_tried) {
            return false;
        }
        pool.mirror_track_tried = true;
        pool.mirror_track = memory->Track(pool.address, pool.size);
        if (pool.mirror_track == 0) {
            return false;
        }
        const size_t page_count =
            static_cast<size_t>((pool.size + Pool::MIRROR_PAGE - 1) / Pool::MIRROR_PAGE);
        pool.page_write_gen.assign(page_count, 0);
        pool.mirror_armed_bits.assign((page_count + 63) / 64, 0);
        pool.mirror_write_epoch = memory->WriteEpoch(pool.mirror_track);
        pool.mirror_epoch_clean = pool.mirror_write_epoch
                                      ? pool.mirror_write_epoch->load(std::memory_order_acquire)
                                      : 0;
        return true;
    }
    u64 epoch = 0;
    if (pool.mirror_write_epoch) {
        epoch = pool.mirror_write_epoch->load(std::memory_order_acquire);
        if (epoch == pool.mirror_epoch_clean) {
            return true;
        }
    }
    thread_local std::vector<std::pair<u64, u64>> written;
    written.clear();
    const bool disarmed = memory->SupportsDisarmWritten();
    memory->DisarmWritten(pool.mirror_track, pool.address, pool.size, written);
    if (!written.empty()) {
        ++pool.cpu_write_gen;
    }
    for (const auto& [begin, end] : written) {
        const u64 from = (std::max)(begin, pool.address) - pool.address;
        const u64 to = (std::min)(end - pool.address, pool.size);
        for (u64 page = from / Pool::MIRROR_PAGE; page * Pool::MIRROR_PAGE < to; ++page) {
            const size_t index = static_cast<size_t>(page);
            if (disarmed && (index >> 6) < pool.mirror_armed_bits.size()) {
                pool.mirror_armed_bits[index >> 6] &= ~(u64{1} << (index & 63));
            }
            if (index < pool.mirror_pages.size()) {
                pool.SetMirrorPageTrusted(index, false);
                if (pool.raw_written_through &&
                    pool.mirror_pages[index].raw_epoch != pool.split_raw_epoch_seen) {
                    pool.mirror_pages[index].valid = false;
                }
            }
            if (index < pool.page_write_gen.size()) {
                pool.page_write_gen[index] = pool.cpu_write_gen;
            }
        }
    }
    pool.mirror_epoch_clean = epoch;
    return true;
}

void Context::Impl::ArmPoolMirrorPages(Pool& pool, u64 first_page, u64 last_page) {
    if (pool.mirror_track == 0 || pool.page_write_gen.empty() || pool.mirror_armed_bits.empty() ||
        first_page > last_page) {
        return;
    }
    last_page = (std::min)(last_page, static_cast<u64>(pool.page_write_gen.size()) - 1);
    if (first_page > last_page) {
        return;
    }
    const size_t first_word = static_cast<size_t>(first_page >> 6);
    const size_t last_word = static_cast<size_t>(last_page >> 6);
    const u64 first_mask = ~u64{0} << (first_page & 63);
    const u64 last_mask = ~u64{0} >> (63u - (last_page & 63));
    bool all_armed = false;
    if (first_word == last_word) {
        const u64 mask = first_mask & last_mask;
        all_armed = (pool.mirror_armed_bits[first_word] & mask) == mask;
    } else if ((pool.mirror_armed_bits[first_word] & first_mask) == first_mask &&
               (pool.mirror_armed_bits[last_word] & last_mask) == last_mask) {
        all_armed = true;
        for (size_t w = first_word + 1; w < last_word; ++w) {
            if (pool.mirror_armed_bits[w] != ~u64{0}) {
                all_armed = false;
                break;
            }
        }
    }
    if (all_armed) {
        return;
    }
    VC::GuestMemory* const memory = guest.load(std::memory_order_acquire);
    if (memory == nullptr) {
        return;
    }
    u64 run_begin = 0;
    u64 run_count = 0;
    const auto flush_arm = [&] {
        if (run_count != 0) {
            const u64 byte_offset = run_begin * Pool::MIRROR_PAGE;
            const u64 byte_size = (std::min)(run_count * Pool::MIRROR_PAGE, pool.size - byte_offset);
            memory->Arm(pool.mirror_track, pool.address + byte_offset, byte_size);
            run_count = 0;
        }
    };
    for (u64 page = first_page; page <= last_page; ++page) {
        const size_t w = static_cast<size_t>(page >> 6);
        if ((page & 63) == 0 && page + 63 <= last_page && pool.mirror_armed_bits[w] == ~u64{0}) {
            flush_arm();
            page += 63;
            continue;
        }
        const u64 mask = u64{1} << (page & 63);
        if ((pool.mirror_armed_bits[w] & mask) != 0) {
            flush_arm();
            continue;
        }
        pool.mirror_armed_bits[w] |= mask;
        if (run_count == 0 || run_begin + run_count != page) {
            flush_arm();
            run_begin = page;
        }
        ++run_count;
    }
    flush_arm();
}

bool Context::Impl::PoolWrittenSince(const Pool& pool, u64 offset, u64 size, u32 gen) {
    if (size == 0) {
        return false;
    }
    const u64 first = offset / Pool::MIRROR_PAGE;
    const u64 last = (offset + size - 1) / Pool::MIRROR_PAGE;
    if (last >= pool.page_write_gen.size()) {
        return true;
    }
    for (u64 page = first; page <= last; ++page) {
        if (pool.page_write_gen[static_cast<size_t>(page)] > gen) {
            return true;
        }
    }
    return false;
}

void Context::Impl::ArmGpuTakeover(Storage& s) {
    s.gpu_guest_sig = 0;
    s.gpu_guest_sig_valid = false;
    s.gpu_takeover_armed = false;
    const auto pool_it = pools.find(s.pool_serial);
    if (pool_it != pools.end() && pool_it->second) {
        Pool& pool = *pool_it->second;
        if ((pool.flags & PoolFlag::CpuNoAccess) == 0 && !pool.IsVirtual() &&
            s.pool_offset < pool.size) {
            const u64 size = (std::min)(s.layout.size, pool.size - s.pool_offset);
            if (size != 0) {
                Common::ScratchBuffer<u8> scratch;
                if (const u8* const data = GuestBytes(pool, s.pool_offset, size, scratch)) {
                    s.gpu_guest_sig = SampleGuestBytes(data, size, mario_kart_world);
                    s.gpu_guest_sig_valid = true;
                }
                VC::GuestMemory* const memory = guest.load(std::memory_order_acquire);
                if (pool.takeover_track == 0 && !pool.takeover_track_tried) {
                    pool.takeover_track_tried = true;
                    if (memory != nullptr) {
                        pool.takeover_track = memory->Track(pool.address, pool.size);
                    }
                }
                if (pool.takeover_track != 0 && memory != nullptr) {
                    memory->Arm(pool.takeover_track, pool.address + s.pool_offset, size);
                    s.gpu_takeover_armed = true;
                }
            }
        }
    }
}

bool Context::Impl::SettleLinearWriteback(Storage& s) {
    if (s.linear_writeback_seq == 0) {
        return true;
    }
    if (completed_seq.load(std::memory_order_acquire) < s.linear_writeback_seq) {
        return false;
    }
    s.linear_writeback_seq = 0;
    s.watch_valid = false;
    if (s.origin == StorageOrigin::Gpu) {
        ArmGpuTakeover(s);
    }
    return true;
}

void Context::Impl::DetectGuestChange(Storage& s, u64 seq) {
    if (s.linear_writeback_seq != 0 && !SettleLinearWriteback(s)) {
        return;
    }
    if (s.sparse || s.force_upload || s.samples != VK_SAMPLE_COUNT_1_BIT ||
        s.origin == StorageOrigin::None || s.checked_seq == seq) {
        return;
    }
    s.checked_seq = seq;
    const u64 tick = PollTick();
    const auto pool_it = pools.find(s.pool_serial);
    if (pool_it == pools.end() || s.pool_offset >= pool_it->second->size) {
        return;
    }
    Pool& pool = *pool_it->second;
    const bool watching = s.origin == StorageOrigin::Gpu && !s.HasGuestLevels();
    if (watching && ((pool.flags & PoolFlag::CpuNoAccess) != 0 || pool.IsVirtual())) {
        return;
    }
    const u64 size = (std::min)(s.layout.size, pool.size - s.pool_offset);
    if (size == 0) {
        return;
    }
    Pool* check_pool = &pool;
    u64 check_offset = s.pool_offset;
    bool single_physical = !pool.IsVirtual();
    if (!single_physical) {
        single_physical =
            ResolveVirtualRange(pool, s.pool_offset, size, check_pool, check_offset) &&
            check_pool != nullptr;
    }
    if (!s.force_check && tick < s.next_check_tick) {
        bool written = false;
        if (tex_hash_tracked && !watching && single_physical &&
            (check_pool->flags & PoolFlag::CpuNoAccess) == 0 &&
            s.cpu_trusted_pool == check_pool->serial && s.cpu_trusted_gen != 0) {
            if (s.cpu_trusted_gen < check_pool->cpu_write_gen) {
                written = PoolWrittenSince(*check_pool, check_offset, size, s.cpu_trusted_gen);
            }
            if (!written && check_pool->mirror_track != 0 && check_pool->mirror_write_epoch) {
                const u64 epoch =
                    check_pool->mirror_write_epoch->load(std::memory_order_acquire);
                if (epoch != check_pool->mirror_epoch_clean && epoch != s.cpu_probe_epoch) {
                    VC::GuestMemory* const memory = guest.load(std::memory_order_acquire);
                    if (memory == nullptr ||
                        !memory->AnyWritten(check_pool->mirror_track,
                                            check_pool->address + check_offset, size)) {
                        s.cpu_probe_epoch = epoch;
                    } else {
                        written = true;
                    }
                }
            }
        }
        if (!written) {
            return;
        }
    }
    const bool forced = s.force_check;
    s.force_check = false;
    constexpr u64 SMALL_STORAGE = u64{16} << 20;
    const auto schedule_unchanged = [&](bool frequent) {
        ++s.unchanged_checks;
        u64 backoff = CheckBackoff((std::min)(s.unchanged_checks, 13u));
        if (mario_kart_world && !frequent && !s.dynamic && s.unchanged_checks >= 13) {
            backoff = 120;
        }
        if (frequent && size <= SMALL_STORAGE) {
            backoff = (std::min)(backoff, u64{3});
        }
        s.next_check_tick = tick + 1 + (s.dynamic ? (std::min)(backoff, u64{1}) : backoff);
    };
    const bool tracked = tex_hash_tracked && !watching && single_physical &&
                         (check_pool->flags & PoolFlag::CpuNoAccess) == 0 &&
                         TakePoolCpuWrites(*check_pool);
    if (tracked && s.cpu_trusted_pool != check_pool->serial) {
        s.cpu_trusted_pool = check_pool->serial;
        s.cpu_trusted_gen = 0;
        s.cpu_probe_epoch = 0;
        s.cpu_full_gen = 0;
        s.page_hashes.clear();
    }
    const u32 tracked_gen = check_pool->cpu_write_gen;
    const bool trusted = tracked && !forced && s.cpu_trusted_gen != 0;
    const bool raw_pending = trusted && check_pool->raw_write_gen > s.cpu_full_gen;
    const bool written =
        trusted && PoolWrittenSince(*check_pool, check_offset, size, s.cpu_trusted_gen);
    if (trusted && !written && !raw_pending) {
        stats.cpu_checks_trusted.fetch_add(1, std::memory_order_relaxed);
        schedule_unchanged(s.dynamic);
        return;
    }
    if (s.coherency_unhashed) {
        s.coherency_unhashed = false;
        s.cpu_trusted_gen = 0;
        s.page_hashes.clear();
        s.dynamic = true;
        s.force_upload = true;
        stats.cpu_changes.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    const u64 first_page = check_offset / Pool::MIRROR_PAGE;
    const u64 last_page = (check_offset + size - 1) / Pool::MIRROR_PAGE;
    const auto page_hash = [&](const u8* data, u64 page) {
        const u64 begin = (std::max)(page * Pool::MIRROR_PAGE, check_offset);
        const u64 end = (std::min)((page + 1) * Pool::MIRROR_PAGE, check_offset + size);
        return Common::CityHash64(reinterpret_cast<const char*>(data + (begin - check_offset)),
                                  static_cast<size_t>(end - begin));
    };
    if (written) {
        s.wants_page_hashes = true;
    }
    if (written && s.page_hashes.size() == last_page - first_page + 1 &&
        last_page < check_pool->page_write_gen.size()) {
        ArmPoolMirrorPages(*check_pool, first_page, last_page);
        Common::ScratchBuffer<u8> page_scratch;
        const auto page_begin = std::chrono::steady_clock::now();
        if (const u8* bytes = GuestBytes(pool, s.pool_offset, size, page_scratch)) {
            bool differs = false;
            u64 rehashed = 0;
            for (u64 page = first_page; page <= last_page; ++page) {
                if (check_pool->page_write_gen[static_cast<size_t>(page)] <= s.cpu_trusted_gen) {
                    continue;
                }
                ++rehashed;
                if (page_hash(bytes, page) != s.page_hashes[static_cast<size_t>(page - first_page)]) {
                    differs = true;
                    break;
                }
            }
            stats.hash_ns.fetch_add(static_cast<u64>(
                                        std::chrono::duration_cast<std::chrono::nanoseconds>(
                                            std::chrono::steady_clock::now() - page_begin)
                                            .count()),
                                    std::memory_order_relaxed);
            stats.hash_bytes.fetch_add(rehashed * Pool::MIRROR_PAGE, std::memory_order_relaxed);
            stats.cpu_pages_rehashed.fetch_add(rehashed, std::memory_order_relaxed);
            if (differs) {
                stats.cpu_changes.fetch_add(1, std::memory_order_relaxed);
                s.cpu_trusted_gen = 0;
                s.page_hashes.clear();
                s.dynamic = true;
                s.force_upload = true;
                return;
            }
            stats.cpu_checks_pages.fetch_add(1, std::memory_order_relaxed);
            s.cpu_trusted_gen = tracked_gen;
            if (!raw_pending) {
                schedule_unchanged(true);
                return;
            }
        }
    }
    const bool compressed = s.desc.format != 0 && FormatBlockInfo(s.desc.format).width > 1;
    const bool every_check =
        forced || s.dynamic || ((!trusted || written) && size <= SMALL_STORAGE && !compressed);
    bool full = every_check || tick >= s.next_full_tick;
    if (full && !every_check) {
        if (full_hash_tick != tick) {
            full_hash_tick = tick;
            full_hash_bytes = 0;
        }
        if (full_hash_bytes >= FULL_HASH_BYTES_PER_PRESENT) {
            full = false;
        } else {
            full_hash_bytes += size;
        }
    }
    const bool signature_only = watching || !full;
    const bool gathered_lines = pool.IsVirtual() && signature_only;
    if (tracked && full && !watching) {
        ArmPoolMirrorPages(*check_pool, first_page, last_page);
    }
    Common::ScratchBuffer<u8> scratch;
    const auto guest_begin = std::chrono::steady_clock::now();
    const u8* data = gathered_lines ? nullptr : GuestBytes(pool, s.pool_offset, size, scratch);
    if (!data && !gathered_lines) {
        return;
    }
    const auto begin = std::chrono::steady_clock::now();
    const u64 guest_ns = static_cast<u64>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(begin - guest_begin).count());
    const auto signature = [&]() -> u64 {
        if (data) {
            return SampleGuestBytes(data, size, mario_kart_world);
        }
        return SampleGuestBytesBy(size, [&](u64 offset, u64 count, u8* destination) {
            GatherVirtual(pool, s.pool_offset + offset, count, destination);
        }, mario_kart_world);
    };
    bool changed = false;
    u64 hashed = (std::min)(size, u64{16384});
    if (watching) {
        const u64 sample = signature();
        changed = s.watch_valid && sample != s.sample_hash;
        s.sample_hash = sample;
        s.watch_valid = true;
    } else {
        changed = signature() != s.sample_hash;
        if (!changed && full) {
            changed = HashGuestBytes(data, size) != s.guest_hash;
            hashed += size;
            s.next_full_tick = tick + FULL_VERIFY_PRESENTS;
            s.cpu_trusted_pool = (!changed && tracked) ? check_pool->serial : 0;
            s.cpu_trusted_gen = (!changed && tracked) ? tracked_gen : 0;
            s.cpu_full_gen = s.cpu_trusted_gen;
            const bool pages_current = s.cpu_trusted_gen != 0 &&
                                       s.page_hashes.size() == last_page - first_page + 1;
            if (!pages_current) {
                s.page_hashes.clear();
            }
            if (s.cpu_trusted_gen != 0 && tex_page_hash && s.wants_page_hashes && !pages_current) {
                s.page_hashes.resize(static_cast<size_t>(last_page - first_page + 1));
                for (u64 page = first_page; page <= last_page; ++page) {
                    s.page_hashes[static_cast<size_t>(page - first_page)] = page_hash(data, page);
                }
                hashed += size;
                TakePoolCpuWrites(*check_pool);
                if (PoolWrittenSince(*check_pool, check_offset, size, tracked_gen)) {
                    s.cpu_trusted_gen = 0;
                    s.page_hashes.clear();
                }
            }
        }
        if (changed) {
            s.cpu_trusted_gen = 0;
            s.page_hashes.clear();
        }
    }
    const u64 check_ns = static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                              std::chrono::steady_clock::now() - begin)
                                              .count());
    stats.hash_ns.fetch_add(check_ns, std::memory_order_relaxed);
    stats.hash_bytes.fetch_add(hashed, std::memory_order_relaxed);
    if (s.desc.format != 0 && FormatBlockInfo(s.desc.format).width > 1) {
        stats.hash_bytes_compressed.fetch_add(hashed, std::memory_order_relaxed);
    }
    if (s.dynamic) {
        stats.hash_bytes_dynamic.fetch_add(hashed, std::memory_order_relaxed);
    }
    stats.cpu_checks.fetch_add(1, std::memory_order_relaxed);
    if (Debug::Get().upload_log && check_ns + guest_ns > 1'000'000) {
        LOG_INFO(Render_Vulkan,
                 "[nvn] coherency check: present {} {}x{} fmt {:#x} size {:.2f} MB origin {} pool "
                 "{} full {} forced {} changed {}: hash {:.2f} ms, guest read {:.2f} ms",
                 stats.presents.load(std::memory_order_relaxed), s.extent.width, s.extent.height,
                 s.desc.format, size / 1048576.0, static_cast<int>(s.origin),
                 pool.IsVirtual() ? "virtual" : (pool.host ? "host" : "nohost"), full, forced,
                 changed, check_ns / 1e6, guest_ns / 1e6);
    }
    if (!changed) {
        schedule_unchanged(s.dynamic || written || !trusted);
        return;
    }
    stats.cpu_changes.fetch_add(1, std::memory_order_relaxed);
    s.dynamic = true;
    s.force_upload = true;
}

bool Context::Impl::StorageNeedsCommands(Storage& s, bool will_overwrite, u64 seq,
                                         bool scaled_ok) {
    if (!will_overwrite && StorageCurrent(s, seq, scaled_ok)) {
        return false;
    }
    const bool terrain = s.sparse && mario_kart_world && IsMkwTerrainMap(s);
    if (s.sparse && s.image && !will_overwrite && s.checked_seq == seq &&
        !s.sparse->HasWork() && (scaled_ok || !Rescale::NativeIsStale(s.scale_state))) {
        if (!terrain || (s.pool_index && s.pool_index_epoch == storage_index_epoch &&
                         static_cast<const PoolIndex*>(s.pool_index)->write_gen == s.pool_gen_seen)) {
            return false;
        }
    }
    if (!(scaled_ok && !will_overwrite && s.HasNewerTwin()) && !EnsureImage(s)) {
        return false;
    }
    if (s.scale_owner != nullptr) {
        return false;
    }
    if (will_overwrite) {
        return false;
    }
    if (!scaled_ok && Rescale::NativeIsStale(s.scale_state)) {
        return true;
    }
    if (s.sparse) {
        if (s.checked_seq != seq) {
            VerifySparse(s);
            s.checked_seq = seq;
        }
        if (terrain) {
            const auto it = storage_index.find(s.pool_serial);
            if (it != storage_index.end()) {
                s.pool_index = &it->second;
                s.pool_index_epoch = storage_index_epoch;
            }
            if (it != storage_index.end() && it->second.write_gen != s.pool_gen_seen) {
                const auto& index = it->second;
                const u64 end = s.pool_offset + s.layout.size;
                for (auto img = index.images.lower_bound(index.ScanFrom(s.pool_offset));
                     img != index.images.end() && img->first < end; ++img) {
                    const Storage& src = *img->second;
                    if (!src.sparse && src.image && src.gpu_write_gen > s.sync_gen &&
                        src.host.format == s.host.format && img->first + src.layout.size > s.pool_offset) {
                        return true;
                    }
                }
                s.pool_gen_seen = index.write_gen;
            }
        }
        return s.sparse->HasWork();
    }
    if (!s.contents_valid || s.force_upload) {
        return true;
    }
    DetectGuestChange(s, seq);
    if (s.force_upload) {
        return true;
    }
    const PoolIndex* index_ptr = static_cast<const PoolIndex*>(s.pool_index);
    if (index_ptr == nullptr || s.pool_index_epoch != storage_index_epoch) {
        const auto index_it = storage_index.find(s.pool_serial);
        if (index_it == storage_index.end()) {
            return false;
        }
        index_ptr = &index_it->second;
        s.pool_index = index_ptr;
        s.pool_index_epoch = storage_index_epoch;
    }
    const PoolIndex& index = *index_ptr;
    if (s.pool_gen_seen == index.write_gen) {
        return false;
    }
    const u64 begin = s.pool_offset;
    const u64 end = begin + s.layout.size;
    const u64 scan_from = index.ScanFrom(begin);
    for (auto it = index.spans.lower_bound(scan_from); it != index.spans.end() && it->first < end;
         ++it) {
        const Storage& other = *it->second;
        if (&other != &s && (other.image || Rescale::NativeIsStale(other.scale_state)) &&
            other.gpu_write_gen > s.sync_gen &&
            it->first + other.layout.size > begin) {
            return true;
        }
    }
    s.sync_gen = write_clock;
    s.pool_gen_seen = index.write_gen;
    return false;
}

Tegra::Texture::ASTC::Channels Context::Impl::ClassifyStandin(const Storage& s, const u8* data,
                                                              u64 size, bool& empty) {
    const BlockInfo block = FormatBlockInfo(s.desc.format);
    const auto begin = std::chrono::steady_clock::now();
    const Tegra::Texture::ASTC::Channels channels = Tegra::Texture::ASTC::ClassifyChannels(
        std::span<const u8>{data, static_cast<size_t>(size)}, block.width, block.height, &empty);
    const u64 ns = static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                        std::chrono::steady_clock::now() - begin)
                                        .count());
    const size_t bucket = empty ? 4 : static_cast<size_t>(channels);
    for (SmartBcCounts* counts : {&smart_total, &smart_window}) {
        counts->classes[bucket].fetch_add(1, std::memory_order_relaxed);
        counts->scan_bytes.fetch_add(size, std::memory_order_relaxed);
        counts->scan_ns.fetch_add(ns, std::memory_order_relaxed);
    }
    return channels;
}

void Context::Impl::ChooseSmartStandin(Storage& s) {
    s.standin_empty = false;
    s.standin_fresh = false;
    s.standin_class = Tegra::Texture::ASTC::Channels::Rgba;
    const auto pool_it = pools.find(s.pool_serial);
    if (pool_it == pools.end()) {
        return;
    }
    const Pool& pool = *pool_it->second;
    if ((!pool.pending.load(std::memory_order_acquire) && pool.backing == Pool::Backing::None) ||
        s.pool_offset >= pool.size) {
        return;
    }
    const u64 size = (std::min)(s.layout.size, pool.size - s.pool_offset);
    Common::ScratchBuffer<u8> scratch;
    const u8* data = GuestBytes(pool, s.pool_offset, size, scratch);
    if (data == nullptr) {
        return;
    }
    bool empty = false;
    const Tegra::Texture::ASTC::Channels channels = ClassifyStandin(s, data, size, empty);
    s.standin_fresh = true;
    if (empty) {
        s.standin_empty = true;
        return;
    }
    s.standin_class = channels;
    SetStandin(s, SmartFilterFor(s, SmartStandinFor(channels,
                                                    VideoCore::Surface::IsPixelFormatSRGB(
                                                        s.host.pixel_format) ||
                                                        s.standin_srgb_view,
                                                    smart_bc),
                                 smart_bc));
}

void Context::Impl::SetStandin(Storage& s, AstcStandin standin) {
    s.host = ToBcStandin(s.host, standin);
    const u32 block_bytes = BcStandinBlockBytes(s.host);
    u64 bytes = 0;
    for (u32 level = 0; level < s.levels; ++level) {
        bytes += BcBlocksSize((std::max)(s.extent.width >> level, 1u),
                              (std::max)(s.extent.height >> level, 1u), 1, block_bytes);
    }
    s.vram_bytes = bytes * s.layers;
    NoteBindlessStorageChanged(s);
}

vk::Image Context::Impl::TakeRecycledImage(const VkImageCreateInfo& info) {
    if (recycled_images.empty()) {
        return {};
    }
    u32 view_format_count = 0;
    std::array<VkFormat, 2> view_formats{};
    for (const auto* next = static_cast<const VkBaseInStructure*>(info.pNext); next != nullptr;
         next = next->pNext) {
        if (next->sType == VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO) {
            const auto* list = reinterpret_cast<const VkImageFormatListCreateInfo*>(next);
            if (list->viewFormatCount > view_formats.size()) {
                return {};
            }
            view_format_count = list->viewFormatCount;
            for (u32 i = 0; i < view_format_count; ++i) {
                view_formats[i] = list->pViewFormats[i];
            }
            break;
        }
    }
    const ImageRecycleKey key{
        .flags = info.flags,
        .type = info.imageType,
        .format = info.format,
        .width = info.extent.width,
        .height = info.extent.height,
        .depth = info.extent.depth,
        .levels = info.mipLevels,
        .layers = info.arrayLayers,
        .samples = info.samples,
        .usage = info.usage,
        .view_format_count = view_format_count,
        .view_formats = view_formats,
    };
    const auto it = image_recycle_pool.find(key);
    if (it == image_recycle_pool.end() || it->second.empty()) {
        return {};
    }
    const auto node = it->second.back();
    it->second.pop_back();
    if (it->second.empty()) {
        image_recycle_pool.erase(it);
    }
    auto image = std::move(node->image);
    image_recycle_bytes -= node->vram_bytes;
    stats.spare_image_bytes.store(image_recycle_bytes, std::memory_order_relaxed);
    recycled_images.erase(node);
    stats.storages_recycled.fetch_add(1, std::memory_order_relaxed);
    return image;
}

Context::Impl::ImageRecycleKey Context::Impl::RecycleKeyOf(const Storage& s) const {
    const u32 view_format_count =
        (s.view_format_count != 0 && device.IsKhrImageFormatListSupported()) ? s.view_format_count
                                                                             : 0;
    const std::array<VkFormat, 2> view_formats =
        view_format_count != 0 ? s.view_formats : std::array<VkFormat, 2>{};
    return {
        .flags = s.create_flags,
        .type = s.type,
        .format = s.host.format,
        .width = s.extent.width,
        .height = s.extent.height,
        .depth = s.extent.depth,
        .levels = s.levels,
        .layers = s.layers,
        .samples = s.samples,
        .usage = s.usage,
        .view_format_count = view_format_count,
        .view_formats = view_formats,
    };
}

vk::Image Context::Impl::TakeSupersededImage(const Storage& s) {
    constexpr u64 REFRESH_PRESENTS = 4;
    constexpr size_t MAX_TESTS = 8;
    if (trim_legacy || trim_device_excess == 0) {
        superseded_images.clear();
        superseded_images_next_present = 0;
        return {};
    }
    if (!s.cached || s.sparse || (s.usage & TARGET_USAGE) == 0) {
        return {};
    }
    const u64 presents = stats.presents.load(std::memory_order_relaxed);
    const u64 done_seq = completed_seq.load(std::memory_order_acquire);
    const auto unused = [&](const Storage& c) {
        return c.cached && c.image && c.device_local && !c.sparse && !c.scaled &&
               c.scale_owner == nullptr && c.origin == StorageOrigin::Gpu &&
               (c.usage & TARGET_USAGE) != 0 && c.bindless_active_count == 0 &&
               c.linear_writeback_seq == 0 && c.views.expired() && !c.InUseAfter(done_seq) &&
               presents >= c.last_used_present &&
               presents - c.last_used_present >= StorageTrimPlan::MIN_IDLE;
    };
    if (presents >= superseded_images_next_present) {
        superseded_images_next_present = presents + REFRESH_PRESENTS;
        superseded_images.clear();
        for (size_t i = 0; i < resident_count; ++i) {
            const auto& candidate = storage_entries[i]->second;
            if (candidate.use_count() == 1 && unused(*candidate)) {
                superseded_images[RecycleKeyOf(*candidate)].push_back(candidate);
            }
        }
    }
    const auto found = superseded_images.find(RecycleKeyOf(s));
    if (found == superseded_images.end()) {
        return {};
    }
    auto& candidates = found->second;
    for (size_t tests = 0; tests < MAX_TESTS && !candidates.empty();) {
        const auto candidate = candidates.back().lock();
        candidates.pop_back();
        if (!candidate || candidate.use_count() != 2 || !unused(*candidate)) {
            continue;
        }
        const auto index = storage_index.find(candidate->pool_serial);
        if (index == storage_index.end() ||
            candidate->trim_checked_gen == index->second.write_gen) {
            continue;
        }
        ++tests;
        if (!StorageSuperseded(*candidate)) {
            candidate->trim_checked_gen = index->second.write_gen;
            continue;
        }
        const auto entry = storage_entries[candidate->cache_slot];
        UncacheStorage(*candidate);
        RemoveStorageSpan(*candidate);
        auto image = std::move(candidate->image);
        storage_cache.erase(entry);
        stats.storages_evicted.fetch_add(1, std::memory_order_relaxed);
        stats.storages_superseded_evicted.fetch_add(1, std::memory_order_relaxed);
        stats.storages_taken_over.fetch_add(1, std::memory_order_relaxed);
        return image;
    }
    return {};
}

void Context::Impl::RemoveStorageSpan(const Storage& s) {
    const auto index = storage_index.find(s.pool_serial);
    if (index == storage_index.end()) {
        return;
    }
    const auto range = index->second.spans.equal_range(s.pool_offset);
    for (auto it = range.first; it != range.second; ++it) {
        if (it->second == &s) {
            index->second.spans.erase(it);
            break;
        }
    }
}

void Context::Impl::NoteNewTarget(const Storage& s) {
    constexpr size_t MAX_PLACES = 32768;
    if (!s.cached || s.sparse || (s.usage & TARGET_USAGE) == 0) {
        return;
    }
    if (target_place_count >= MAX_PLACES) {
        target_places.clear();
        target_place_count = 0;
    }
    const auto [shape, new_shape] = target_places.try_emplace(
        TargetShape{s.host.format, s.extent.width, s.extent.height, s.extent.depth, s.levels,
                    s.layers, s.samples});
    const bool new_place = shape->second.emplace(s.pool_serial, s.pool_offset).second;
    target_place_count += new_place ? 1 : 0;
    auto& counter = new_shape   ? stats.targets_new_shape
                    : new_place ? stats.targets_new_place
                                : stats.targets_same_place;
    counter.fetch_add(1, std::memory_order_relaxed);
}

void Context::Impl::RecycleImage(Storage& s, u64 capacity) {
    const bool target = (s.usage & TARGET_USAGE) != 0;
    const u64 limit = capacity >= StorageTrimPlan::FULL_RECYCLE_BUDGET ? capacity / 2
                      : target                                         ? capacity / 4
                                                                       : capacity / 32;
    if (!s.image || s.sparse || !s.vram_bytes) {
        return;
    }
    if (s.vram_bytes > limit) {
        stats.images_too_large_to_spare.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    if (!s.device_local && target) {
        return;
    }
    const u64 bytes = s.image.GetMemoryBlock().size;
    if (bytes == 0 || bytes > limit) {
        stats.images_too_large_to_spare.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    const ImageRecycleKey key = RecycleKeyOf(s);
    const u64 presents = stats.presents.load(std::memory_order_relaxed);
    const auto node = recycled_images.insert(recycled_images.end(), RecycledImage{
        .key = key,
        .image = std::move(s.image),
        .vram_bytes = bytes,
        .present = presents,
    });
    image_recycle_pool[key].push_back(node);
    image_recycle_bytes += bytes;
    TrimRecycledImages(capacity, presents);
}

void Context::Impl::TrimRecycledImages(u64 capacity, u64 presents) {
    const bool roomy = capacity >= StorageTrimPlan::FULL_RECYCLE_BUDGET;
    const size_t max_spares = roomy ? 1024 : 512;
    const u64 max_age = roomy ? 3600 : StorageTrimPlan::BUDGET_IDLE;
    while (!recycled_images.empty()) {
        const auto& oldest = recycled_images.front();
        if (image_recycle_bytes <= capacity && recycled_images.size() <= max_spares &&
            (presents < oldest.present || presents - oldest.present < max_age)) {
            break;
        }
        stats.spare_images_freed.fetch_add(1, std::memory_order_relaxed);
        auto it = image_recycle_pool.find(oldest.key);
        DEBUG_ASSERT(it != image_recycle_pool.end() && it->second.front() == recycled_images.begin());
        it->second.pop_front();
        if (it->second.empty()) {
            image_recycle_pool.erase(it);
        }
        image_recycle_bytes -= oldest.vram_bytes;
        recycled_images.pop_front();
    }
    stats.spare_image_bytes.store(image_recycle_bytes, std::memory_order_relaxed);
}

void Context::Impl::ClearRecycledImages() {
    image_recycle_pool.clear();
    recycled_images.clear();
    image_recycle_bytes = 0;
    stats.spare_image_bytes.store(0, std::memory_order_relaxed);
}

bool Context::Impl::EnsureImage(Storage& s) {
    if (s.image) {
        return true;
    }
    if (s.image_failed || (s.retry_image_present != 0 &&
                           stats.presents.load(std::memory_order_relaxed) < s.retry_image_present)) {
        return false;
    }
    if (s.smart_standin && !s.standin_pinned && s.origin == StorageOrigin::None) {
        ChooseSmartStandin(s);
    }
    std::optional<Common::FrameStats::Scope> create_stall;
    create_stall.emplace(Common::FrameStats::Cause::ImageCreate);
    try {
        const bool use_format_list =
            s.view_format_count != 0 && device.IsKhrImageFormatListSupported();
        const VkImageFormatListCreateInfo format_list{
            .sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO,
            .pNext = nullptr,
            .viewFormatCount = s.view_format_count,
            .pViewFormats = s.view_formats.data(),
        };
        const VkImageCreateInfo image_info{
            .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            .pNext = use_format_list ? &format_list : nullptr,
            .flags = s.create_flags,
            .imageType = s.type,
            .format = s.host.format,
            .extent = s.extent,
            .mipLevels = s.levels,
            .arrayLayers = s.layers,
            .samples = s.samples,
            .tiling = VK_IMAGE_TILING_OPTIMAL,
            .usage = s.usage,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
            .queueFamilyIndexCount = 0,
            .pQueueFamilyIndices = nullptr,
            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        };
        if (s.sparse) {
            const char* reason = "the device cannot create a sparse residency image";
            s.image = allocator->CreateUnbackedImage(image_info, SparseShareEnabled());
            ++s.image_gen;
            if (s.image && s.sparse->Attach(*this, s, reason)) {
                s.current_layout = VK_IMAGE_LAYOUT_UNDEFINED;
                NoteBindlessLayoutDirty(s);
                NoteBindlessStorageChanged(s);
                stats.storages_created.fetch_add(1, std::memory_order_relaxed);
                return true;
            }
            LOG_WARNING(Render_Vulkan,
                        "[nvn] sparse texture {}x{}x{} ({} levels, format {:#x}) is not tile "
                        "backed: {}; it is an ordinary image",
                        s.extent.width, s.extent.height, s.layers, s.levels, s.desc.format, reason);
            s.image = vk::Image{};
            if (s.cached) {
                storage_index.at(s.pool_serial).RemoveImage(s);
            }
            s.sparse.reset();
            s.contents_valid = false;
            s.origin = StorageOrigin::None;
            NoteBindlessStorageChanged(s);
        }
        s.image = TakeRecycledImage(image_info);
        if (!s.image) {
            s.image = TakeSupersededImage(s);
        }
        if (!s.image) {
            create_stall.reset();
            ReclaimForImage(s);
            create_stall.emplace(Common::FrameStats::Cause::ImageCreate);
            s.image = allocator->CreateImage(image_info, false, AllocationKind::StorageImage);
            stats.images_allocated.fetch_add(1, std::memory_order_relaxed);
        }
        ++s.image_gen;
    } catch (const vk::Exception& exception) {
        if (limited_amd_vram && exception.GetResult() == VK_ERROR_OUT_OF_DEVICE_MEMORY) {
            s.retry_image_present = stats.presents.load(std::memory_order_relaxed) + 1;
            ClearRecycledImages();
            trim_next_present = 0;
        } else {
            s.image_failed = true;
        }
        NoteBindlessStorageChanged(s);
        stats.textures_failed.fetch_add(1, std::memory_order_relaxed);
        LOG_ERROR(Render_Vulkan, "[nvn] texture storage ({}x{}x{}, {} levels, format {:#x}) image failed: {}",
                  s.extent.width, s.extent.height, s.extent.depth, s.levels, s.desc.format,
                  exception.what());
        return false;
    }
    create_stall.reset();
    s.current_layout = VK_IMAGE_LAYOUT_UNDEFINED;
    NoteBindlessLayoutDirty(s);
    NoteBindlessStorageChanged(s);
    s.last_used_present = stats.presents.load(std::memory_order_relaxed);
    stats.storages_created.fetch_add(1, std::memory_order_relaxed);
    NoteNewTarget(s);
    s.device_local = s.image.IsDeviceLocal();
    s.released_superseded = false;
    if (!s.sparse && s.image && s.image.IsUnbacked()) {
        s.vram_bytes = 0;
    }
    if (s.cached) {
        AccountImage(s);
        if (s.HasNewerTwin()) {
            trim_next_present = 0;
        } else {
            const Common::FrameStats::Scope trim_stall{Common::FrameStats::Cause::ImageTrim};
            TrimStorageCache();
        }
        stats.storage_cache_bytes.store(storage_cache_bytes, std::memory_order_relaxed);
    }
    return true;
}

const u8* Context::Impl::GuestBytes(const Pool& pool, u64 offset, u64 size,
                                    Common::ScratchBuffer<u8>& scratch) const {
    if (size == 0 || offset > pool.size || size > pool.size - offset) {
        return nullptr;
    }
    VC::GuestMemory* memory = guest.load(std::memory_order_acquire);
    if (!pool.IsVirtual()) {
        if (pool.host) {
            return pool.host + offset;
        }
        if (const u8* pointer = GuestPointer(pool.address + offset, size)) {
            return pointer;
        }
        scratch.resize_destructive(static_cast<size_t>(size));
        if (memory && ReadUploadBytes(*memory, pool.address + offset, scratch.data(), size)) {
            return scratch.data();
        }
        return nullptr;
    }
    Pool* source = nullptr;
    u64 at = 0;
    if (ResolveVirtualRange(pool, offset, size, source, at) && at <= source->size &&
        size <= source->size - at) {
        if (source->host) {
            return source->host + at;
        }
        if (const u8* pointer = GuestPointer(source->address + at, size)) {
            return pointer;
        }
    }
    scratch.resize_destructive(static_cast<size_t>(size));
    constexpr u64 slice = 1ULL << 20;
    if (size >= 4 * slice) {
        RunParallel(1 + (size - 1) / slice, [&](size_t i) {
            const u64 start = i * slice;
            GatherVirtual(pool, offset + start, (std::min)(slice, size - start),
                          scratch.data() + start);
        });
    } else {
        GatherVirtual(pool, offset, size, scratch.data());
    }
    return scratch.data();
}

void Context::Impl::GatherVirtual(const Pool& pool, u64 offset, u64 size, u8* out) const {
    VC::GuestMemory* memory = guest.load(std::memory_order_acquire);
    u64 cursor = offset;
    auto it = pool.virtual_runs.upper_bound(offset);
    if (it != pool.virtual_runs.begin()) {
        --it;
    }
    for (; it != pool.virtual_runs.end() && it->first < offset + size; ++it) {
        const u64 run_begin = it->first;
        const Pool::VirtualRun& run = it->second;
        const u64 begin = (std::max)(run_begin, offset);
        const u64 end = (std::min)(run_begin + run.size, offset + size);
        if (begin >= end) {
            continue;
        }
        const auto physical = pools.find(run.physical_serial);
        if (physical == pools.end()) {
            continue;
        }
        const Pool& source = *physical->second;
        const u64 source_offset = run.physical_offset + (begin - run_begin);
        if (source_offset > source.size || end - begin > source.size - source_offset) {
            continue;
        }
        if (cursor < begin) {
            std::memset(out + (cursor - offset), 0, begin - cursor);
        }
        cursor = end;
        u8* const target = out + (begin - offset);
        if (const u8* pointer = source.host ? source.host + source_offset
                                            : GuestPointer(source.address + source_offset,
                                                           end - begin)) {
            std::memcpy(target, pointer, static_cast<size_t>(end - begin));
        } else {
            std::memset(target, 0, end - begin);
            if (memory) {
                memory->Read(source.address + source_offset, target, end - begin);
            }
        }
    }
    if (cursor < offset + size) {
        std::memset(out + (cursor - offset), 0, offset + size - cursor);
    }
}

bool Context::Impl::ResolveVirtualRange(const Pool& virtual_pool, u64 offset, u64 size,
                                        Pool*& physical, u64& physical_offset) const {
    const auto& runs = virtual_pool.virtual_runs;
    auto it = runs.upper_bound(offset);
    if (it == runs.begin()) {
        return false;
    }
    --it;
    u64 cursor = offset;
    const u64 end = offset + (std::max)(size, u64{1});
    Pool* first = nullptr;
    u64 first_offset = 0;
    for (; it != runs.end() && cursor < end; ++it) {
        const u64 run_begin = it->first;
        const Pool::VirtualRun& run = it->second;
        if (cursor < run_begin || cursor >= run_begin + run.size) {
            return false;
        }
        const auto found = pools.find(run.physical_serial);
        if (found == pools.end()) {
            return false;
        }
        Pool* const pool = found->second.get();
        const u64 at = run.physical_offset + (cursor - run_begin);
        if (!first) {
            first = pool;
            first_offset = at;
        } else if (pool != first || at != first_offset + (cursor - offset)) {
            return false;
        }
        cursor = run_begin + run.size;
    }
    if (cursor < end || !first) {
        return false;
    }
    physical = first;
    physical_offset = first_offset;
    return true;
}

std::string Context::Impl::DescribeUnresolved(u64 address, u64 size) const {
    auto it = pools_by_address.upper_bound(address);
    if (it != pools_by_address.begin()) {
        --it;
        const Pool& pool = *it->second;
        if (address >= pool.address && address - pool.address <= pool.size) {
            if (pool.IsVirtual()) {
                return fmt::format("range {:#x}+{:#x} of virtual pool {:#x} is unmapped or is "
                                   "backed by scattered physical ranges",
                                   address - pool.address, size, pool.address);
            }
            return fmt::format("range {:#x}+{:#x} leaves pool {:#x} ({:#x} bytes)",
                               address - pool.address, size, pool.address, pool.size);
        }
    }
    return fmt::format("address {:#x} (+{:#x}) is not inside a memory pool", address, size);
}

namespace {

struct RunView {
    u64 start;
    u64 size;
    u64 serial;
    u64 physical;
    bool operator==(const RunView&) const = default;
};

std::vector<RunView> SnapshotRuns(
    const std::map<u64, Pool::VirtualRun>& runs, u64 begin, u64 end,
    const std::unordered_map<u64, std::shared_ptr<Pool>>* physical_pools) {
    std::vector<RunView> out;
    auto it = runs.upper_bound(begin);
    if (it != runs.begin()) {
        --it;
    }
    for (; it != runs.end() && it->first < end; ++it) {
        const u64 run_end = it->first + it->second.size;
        const u64 from = (std::max)(it->first, begin);
        const u64 to = (std::min)(run_end, end);
        if (from >= to) {
            continue;
        }
        RunView view{from, to - from, it->second.physical_serial,
                     it->second.physical_offset + (from - it->first)};
        if (physical_pools != nullptr) {
            const auto physical = physical_pools->find(view.serial);
            if (physical != physical_pools->end() && physical->second->address != 0 &&
                (physical->second->flags & PoolFlag::Virtual) == 0) {
                view.physical += physical->second->address;
                view.serial = 0;
            }
        }
        if (!out.empty() && out.back().start + out.back().size == view.start &&
            out.back().serial == view.serial &&
            out.back().physical + out.back().size == view.physical) {
            out.back().size += view.size;
        } else {
            out.push_back(view);
        }
    }
    return out;
}

}

bool Context::Impl::VirtualRangeMapped(const Pool& virtual_pool, u64 offset, u64 size) {
    const auto& runs = virtual_pool.virtual_runs;
    auto it = runs.upper_bound(offset);
    if (it != runs.begin()) {
        const auto previous = std::prev(it);
        if (previous->first + previous->second.size > offset) {
            return true;
        }
    }
    return it != runs.end() && it->first < offset + size;
}

void Context::Impl::MapVirtualNow(u64 pool_serial, const std::vector<VC::VirtualMapping>& mappings) {
    const auto found = pools.find(pool_serial);
    if (found == pools.end() || !found->second->IsVirtual()) {
        LOG_ERROR(Render_Vulkan, "[nvn] MapVirtual on {:#x}: not a virtual pool", pool_serial);
        return;
    }
    Pool& pool = *found->second;
    if (!mappings.empty()) {
        ++mkw_mapping_generation;
    }
    PoolIndex* const index = [&]() -> PoolIndex* {
        const auto it = storage_index.find(pool_serial);
        return it == storage_index.end() ? nullptr : &it->second;
    }();
    for (const VC::VirtualMapping& mapping : mappings) {
        if (mapping.size == 0 || mapping.virtual_offset > pool.size ||
            mapping.size > pool.size - mapping.virtual_offset) {
            continue;
        }
        const u64 begin = mapping.virtual_offset;
        const u64 end = begin + mapping.size;
        if (sparse_virtual_pools.contains(pool_serial)) {
            sparse_users_dirty = true;
        }
        auto& runs = pool.virtual_runs;
        const auto* physical_pools = mario_kart_world ? &pools : nullptr;
        const std::vector<RunView> before = SnapshotRuns(runs, begin, end, physical_pools);
        auto it = runs.lower_bound(begin);
        if (it != runs.begin()) {
            auto previous = std::prev(it);
            const u64 previous_end = previous->first + previous->second.size;
            if (previous_end > begin) {
                Pool::VirtualRun tail = previous->second;
                const u64 tail_begin = end;
                previous->second.size = begin - previous->first;
                if (previous_end > end) {
                    tail.physical_offset += tail_begin - previous->first;
                    tail.size = previous_end - tail_begin;
                    runs.emplace(tail_begin, tail);
                }
            }
        }
        it = runs.lower_bound(begin);
        while (it != runs.end() && it->first < end) {
            const u64 run_end = it->first + it->second.size;
            if (run_end > end) {
                Pool::VirtualRun tail = it->second;
                tail.physical_offset += end - it->first;
                tail.size = run_end - end;
                runs.emplace(end, tail);
            }
            it = runs.erase(it);
        }
        if (mapping.physical_pool_serial != 0) {
            runs.emplace(begin, Pool::VirtualRun{mapping.size, mapping.physical_pool_serial,
                                                 mapping.physical_offset});
        }
        if (!index || SnapshotRuns(runs, begin, end, physical_pools) == before) {
            continue;
        }
        const u64 scan_from = index->ScanFrom(begin);
        for (auto s = index->spans.lower_bound(scan_from);
             s != index->spans.end() && s->first < end; ++s) {
            Storage& storage = *s->second;
            if (s->first + storage.layout.size <= begin) {
                continue;
            }
            if (storage.sparse) {
                const u64 from = (std::max)(begin, s->first) - s->first;
                const u64 to = (std::min)(end, s->first + storage.layout.size) - s->first;
                storage.sparse->Remap(from, to, [&](u64 offset, u64 size) {
                    return VirtualRangeMapped(pool, s->first + offset, size);
                });
                continue;
            }
            if (std::exchange(storage.contents_valid, false)) {
                NoteBindlessStorageChanged(storage);
            }
            storage.origin = StorageOrigin::None;
            storage.gpu_write_gen = 0;
            storage.linear_writeback_seq = 0;
            storage.force_upload = false;
            storage.cpu_trusted_gen = 0;
            storage.cpu_probe_epoch = 0;
            storage.cpu_full_gen = 0;
            storage.page_hashes.clear();
        }
    }
    stats.virtual_maps.fetch_add(1, std::memory_order_relaxed);
    if (stats.virtual_maps.load(std::memory_order_relaxed) <= 4) {
        u64 mapped = 0;
        for (const auto& [offset, run] : pool.virtual_runs) {
            mapped += run.size;
        }
        LOG_INFO(Render_Vulkan,
                 "[nvn] MapVirtual: virtual pool {:#x} ({:#x} bytes): {} request(s), now {} run(s), "
                 "{:#x} bytes mapped",
                 pool.address, pool.size, mappings.size(), pool.virtual_runs.size(), mapped);
    }
}

bool Context::Impl::VerifySparseTile(Storage& s, const Pool& virtual_pool, u32 id) {
    SparseBacking& sparse = *s.sparse;
    auto& snapshot = sparse.GuestSnapshot(id);
    if (!snapshot.has_hash) {
        if (snapshot.generation != 0) {
            const auto source = pools.find(snapshot.pool_serial);
            if (source == pools.end() || !TakePoolCpuWrites(*source->second) ||
                snapshot.TrackedWrite(*source->second)) {
                sparse.MarkTileDirty(id);
            } else {
                snapshot.generation = source->second->cpu_write_gen;
            }
        }
        return false;
    }
    const u64 tile_offset = s.pool_offset + sparse.Layout().TileOffset(id);
    Pool* phys = nullptr;
    u64 phys_offset = 0;
    u32 before_gen = 0;
    if (tex_hash_tracked &&
        ResolveVirtualRange(virtual_pool, tile_offset, SPARSE_TILE_BYTES, phys, phys_offset) &&
        phys != nullptr && (phys->flags & PoolFlag::CpuNoAccess) == 0 && TakePoolCpuWrites(*phys)) {
        before_gen = phys->cpu_write_gen;
        const u32 verified_gen = snapshot.generation;
        const bool same_pool = snapshot.pool_serial == phys->serial;
        if (same_pool && verified_gen != 0 &&
            (before_gen == verified_gen ||
             (phys->raw_write_gen <= verified_gen &&
              !PoolWrittenSince(*phys, phys_offset, SPARSE_TILE_BYTES, verified_gen)))) {
            snapshot.generation = before_gen;
            return false;
        }
        const u64 first_page = phys_offset / Pool::MIRROR_PAGE;
        const u64 last_page = (phys_offset + SPARSE_TILE_BYTES - 1) / Pool::MIRROR_PAGE;
        ArmPoolMirrorPages(*phys, first_page, last_page);
    }
    thread_local std::vector<u8> bytes;
    bytes.resize(static_cast<size_t>(SPARSE_TILE_BYTES));
    GatherVirtual(virtual_pool, tile_offset, SPARSE_TILE_BYTES, bytes.data());
    const u64 hash = Common::CityHash64(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    if (hash != snapshot.hash) {
        sparse.MarkTileDirty(id);
    } else if (before_gen != 0 && phys != nullptr) {
        snapshot.pool_serial = phys->serial;
        snapshot.generation = before_gen;
    }
    return true;
}

void Context::Impl::VerifySparse(Storage& s) {
    if (s.origin == StorageOrigin::Gpu && !mario_kart_world) {
        return;
    }
    const auto pool_it = pools.find(s.pool_serial);
    if (pool_it == pools.end()) {
        return;
    }
    constexpr u32 TILES_PER_TICK = 64;
    constexpr u32 TILES_PER_CALL = 16;
    constexpr u32 TRACKED_SCAN_PER_CALL = 64;
    const u64 tick = PollTick();
    if (sparse_verify_tick != tick) {
        sparse_verify_tick = tick;
        sparse_verify_count = 0;
    }
    u32 hashed = 0;
    for (u32 n = 0; n < TRACKED_SCAN_PER_CALL && hashed < TILES_PER_CALL &&
                    sparse_verify_count < TILES_PER_TICK;
         ++n) {
        const u32 id = s.sparse->NextVerifyTile();
        if (id == ~0u) {
            break;
        }
        if (VerifySparseTile(s, *pool_it->second, id)) {
            ++hashed;
            ++sparse_verify_count;
        }
    }
}

void Context::Impl::FlushedRuns(Pool& pool, u64 begin, u64 size,
                                std::vector<std::pair<u64, u64>>& runs) {
    constexpr u64 PAGE = MirrorPages::PAGE;
    PoolMirror& mirror = *pool.vram_mirror;
    VC::GuestMemory* const memory = guest.load(std::memory_order_acquire);
    const u64 end = (std::min)(begin + size, pool.size);
    if (memory == nullptr) {
        runs.emplace_back(begin, end);
        return;
    }
    thread_local std::vector<std::pair<u64, u64>> written;
    written.clear();
    memory->TakeWritten(mirror.track_id, pool.address + begin, end - begin, written);
    size_t next = 0;
    u64 kept = 0;
    u64 taken = 0;
    const auto push = [&](u64 from, u64 to) {
        from = (std::max)(from, begin);
        to = (std::min)(to, end);
        if (from >= to) {
            return;
        }
        if (!runs.empty() && runs.back().second == from) {
            runs.back().second = to;
        } else {
            runs.emplace_back(from, to);
        }
    };
    for (u64 page = begin / PAGE; page * PAGE < end; ++page) {
        const u64 offset = page * PAGE;
        while (next < written.size() && written[next].second <= pool.address + offset) {
            ++next;
        }
        const bool was_written = next < written.size() && written[next].first < pool.address + offset + PAGE;
        if (was_written || !mirror.pages.AllValid(offset, PAGE)) {
            push(offset, offset + PAGE);
            ++taken;
        } else {
            ++kept;
        }
    }
    stats.vram_flush_pages_kept.fetch_add(kept, std::memory_order_relaxed);
    stats.vram_flush_pages_taken.fetch_add(taken, std::memory_order_relaxed);
}

bool Context::Impl::SparseShareEnabled() {
    if (!sparse_share_enabled) {
        const char* value = std::getenv("EDEN_NX2_NVN_SPARSE_SHARE");
        const char forced = value == nullptr ? '\0' : value[0];
        const bool wanted = forced == '1' || (forced != '0' && mario_kart_world);
        const bool supported = device.IsSparseResidencyAliasedSupported();
        sparse_share_enabled = wanted && supported;
        LOG_INFO(Render_Vulkan, "[nvn] sparse tiles of the same guest bytes share pages: {}",
                 *sparse_share_enabled ? "on"
                 : !wanted             ? "off"
                                       : "off (the device cannot alias sparse memory)");
    }
    return *sparse_share_enabled;
}

void Context::Impl::NotifySparseWrite(u64 address, u64 size) {
    if (size == 0 || size > ~u64{0} - address) {
        return;
    }
    if (sparse_pages) {
        sparse_pages->DropParked(address, size);
    }
    if (sparse_users_dirty) {
        sparse_physical_users.clear();
        for (const u64 serial : sparse_virtual_pools) {
            const auto found = pools.find(serial);
            if (found == pools.end()) {
                continue;
            }
            auto& user = sparse_physical_users.emplace_back(SparseUser{serial, {}});
            for (const auto& [offset, run] : found->second->virtual_runs) {
                const auto source = pools.find(run.physical_serial);
                if (source == pools.end() || source->second->IsVirtual()) {
                    continue;
                }
                const Pool& physical = *source->second;
                if (run.physical_offset > physical.size ||
                    run.size > physical.size - run.physical_offset ||
                    run.physical_offset > ~u64{0} - physical.address) {
                    continue;
                }
                user.ranges.Add(physical.address + run.physical_offset, run.size, offset);
            }
        }
        sparse_users_dirty = false;
    }
    for (auto& user : sparse_physical_users) {
        const PoolIndex* index = nullptr;
        user.ranges.ForEachOverlap(address, address + size, [&](u64 from, u64 to) {
            if (!index) {
                const auto found = storage_index.find(user.serial);
                if (found == storage_index.end()) {
                    return;
                }
                index = &found->second;
                stats.sparse_write_pool_checks.fetch_add(1, std::memory_order_relaxed);
            }
            auto it = index->images.lower_bound(index->ScanFrom(from));
            for (; it != index->images.end() && it->first < to; ++it) {
                Storage& storage = *it->second;
                const u64 image_end = it->first + storage.layout.size;
                if (storage.sparse && image_end > from) {
                    storage.sparse->ContentChanged((std::max)(from, it->first) - it->first,
                                                   (std::min)(to, image_end) - it->first);
                }
            }
        });
    }
}

void Context::Impl::NotifyCpuWriteNow(u64 address, u64 size, bool host_write) {
    if (!sparse_virtual_pools.empty()) {
        NotifySparseWrite(address, size);
    }
    auto pool_it = pools_by_address.upper_bound(address);
    if (pool_it == pools_by_address.begin()) {
        return;
    }
    --pool_it;
    Pool& pool = *pool_it->second;
    if (address < pool.address || address - pool.address >= pool.size) {
        return;
    }
    const u64 begin = address - pool.address;
    thread_local std::vector<std::pair<u64, u64>> runs;
    runs.clear();
    if (flush_tracked && !host_write && pool.vram_mirror) {
        FlushedRuns(pool, begin, size, runs);
    } else {
        runs.emplace_back(begin, begin + size);
    }
    InvalidatePendingInlineBytesOverlapping(address, size);
    for (const auto& [run_begin, run_end] : runs) {
        for (auto& [owner_queue, draw] : draw_contexts) {
            static_cast<void>(owner_queue);
            draw->OnCpuWrite(pool, run_begin, run_end - run_begin);
        }
    }
    const u64 end = begin + size;
    if (!pool.pending.load(std::memory_order_acquire) && !pool.mirror_pages.empty()) {
        const bool untrust = host_write || !flush_tracked;
        const u64 last = (std::min)(end, pool.size);
        for (u64 page = begin / Pool::MIRROR_PAGE; page * Pool::MIRROR_PAGE < last; ++page) {
            Pool::MirrorPage& mirror_page = pool.mirror_pages[static_cast<size_t>(page)];
            mirror_page.checked = 0;
            if (untrust) {
                pool.SetMirrorPageTrusted(static_cast<size_t>(page), false);
            }
        }
    }
    if (pool.vram_mirror && pool.vram_mirror->monitor) {
        MirrorMonitor& monitor = *pool.vram_mirror->monitor;
        VC::GuestMemory* const memory = guest.load(std::memory_order_acquire);
        const u64 last = (std::min)(end, pool.size);
        monitor.notify_calls.fetch_add(1, std::memory_order_relaxed);
        for (u64 page = begin / MirrorPages::PAGE; page * MirrorPages::PAGE < last; ++page) {
            const u64 offset = page * MirrorPages::PAGE;
            monitor.notify_pages.fetch_add(1, std::memory_order_relaxed);
            if (!pool.vram_mirror->pages.AllValid(offset, MirrorPages::PAGE)) {
                monitor.notify_invalid.fetch_add(1, std::memory_order_relaxed);
            } else if (memory != nullptr &&
                       memory->AnyWritten(pool.vram_mirror->track_id, pool.address + offset,
                                          MirrorPages::PAGE)) {
                monitor.notify_dirty.fetch_add(1, std::memory_order_relaxed);
            }
        }
    }
    if (runs.empty() && flush_tracked && !host_write && pool.vram_mirror &&
        pool.mirror_pages.empty()) {
        return;
    }
    for (const auto& [run_begin, run_end] : runs) {
        MirrorInvalidate(pool, run_begin, run_end - run_begin);
    }
    const auto index_it = storage_index.find(pool.serial);
    if (index_it == storage_index.end()) {
        return;
    }
    const PoolIndex& index = index_it->second;
    const u64 scan_from = index.ScanFrom(begin);
    for (auto it = index.images.lower_bound(scan_from); it != index.images.end() && it->first < end;
         ++it) {
        Storage& storage = *it->second;
        if (it->first + storage.layout.size <= begin) {
            continue;
        }
        if (storage.origin == StorageOrigin::Cpu) {
            if (flush_tracked && !host_write && tex_hash_tracked && tex_flush_trusted) {
                storage.next_check_tick = 0;
            } else {
                storage.force_check = true;
            }
        } else if (storage.origin == StorageOrigin::Gpu) {
            if (storage.linear_writeback_seq != 0 &&
                storage.linear_writeback_seq <= completed_seq.load(std::memory_order_acquire)) {
                storage.linear_writeback_seq = 0;
                storage.watch_valid = false;
                storage.force_upload = true;
            } else {
                storage.force_check = true;
            }
        }
    }
}

void Context::Impl::NotifyHostWriteNow(u64 address, u64 size) {
    NotifyCpuWriteNow(address, size, true);
    auto pool_it = pools_by_address.upper_bound(address);
    if (pool_it == pools_by_address.begin()) {
        return;
    }
    --pool_it;
    Pool& pool = *pool_it->second;
    if (address < pool.address || address - pool.address >= pool.size || pool.IsVirtual()) {
        return;
    }
    const u64 begin = (address - pool.address) & ~u64{3};
    const u64 end = (std::min)((address - pool.address + size + 3) & ~u64{3}, pool.size);
    const u64 exact_begin = address - pool.address;
    const u64 exact_end = (std::min)(exact_begin + size, pool.size);
    if (pool.backing == Pool::Backing::DeviceLocal && !pool.upload_pending &&
        !pool.pending.load(std::memory_order_acquire)) {
        const PoolUpload range{&pool, begin, end - begin};
        UploadPoolRanges({&range, 1}, true);
        stats.host_write_uploads.fetch_add(1, std::memory_order_relaxed);
    }
    const auto index_it = storage_index.find(pool.serial);
    if (index_it == storage_index.end()) {
        return;
    }
    const PoolIndex& index = index_it->second;
    for (auto it = index.spans.lower_bound(exact_begin);
         it != index.spans.end() && it->first < exact_end; ++it) {
        Storage& storage = *it->second;
        if (storage.sparse || it->first + storage.layout.size > exact_end) {
            continue;
        }
        storage.gpu_levels = 0;
        storage.force_upload = true;
        storage.force_check = true;
    }
}

void Context::Impl::NotifyTextureWrittenNow(u64 texture_serial) {
    const auto it = textures.find(texture_serial);
    if (it == textures.end() || !it->second->storage) {
        return;
    }
    Storage& storage = *it->second->storage;
    if (storage.sparse) {
        storage.sparse->MarkAllDirty();
        return;
    }
    storage.gpu_levels = 0;
    storage.force_upload = true;
    storage.force_check = true;
}

void Context::Impl::HintColdGuestSpan(const Pool& pool, u64 offset, u64 size) const {
    if (size == 0 || offset >= pool.size || pool.backing == Pool::Backing::Imported ||
        !pool.split_runs.empty()) {
        return;
    }
    const u64 clamped = (std::min)(size, pool.size - offset);
    if (clamped < (u64{64} << 10)) {
        return;
    }
    VC::GuestMemory* const mem = guest.load(std::memory_order_acquire);
    if (!mem) {
        return;
    }
    const auto emit_cold = [&](u64 va, u64 len) {
        if (va != 0 && len >= (u64{64} << 10) && !OverlapsImportedGuestRange(va, len)) {
            mem->HintCold(va, len);
        }
    };
    if (!pool.IsVirtual()) {
        emit_cold(pool.address + offset, clamped);
        return;
    }
    Pool* physical = nullptr;
    u64 phys_off = 0;
    if (ResolveVirtualRange(pool, offset, clamped, physical, phys_off)) {
        if (physical && physical->address != 0 && physical->backing != Pool::Backing::Imported &&
            physical->split_runs.empty()) {
            emit_cold(physical->address + phys_off, clamped);
        }
        return;
    }
    constexpr u64 kChunk = u64{64} << 10;
    u64 run_va = 0;
    u64 run_len = 0;
    const auto flush_run = [&] {
        emit_cold(run_va, run_len);
        run_va = 0;
        run_len = 0;
    };
    for (u64 pos = offset, end = offset + clamped; pos < end;) {
        const u64 step = (std::min)(kChunk, end - pos);
        if (ResolveVirtualRange(pool, pos, step, physical, phys_off) && physical &&
            physical->address != 0 && physical->backing != Pool::Backing::Imported &&
            physical->split_runs.empty()) {
            const u64 va = physical->address + phys_off;
            if (run_len != 0 && run_va + run_len == va) {
                run_len += step;
            } else {
                flush_run();
                run_va = va;
                run_len = step;
            }
        } else {
            flush_run();
        }
        pos += step;
    }
    flush_run();
}

void Context::Impl::HintColdUploadedGuestRanges(u64 presents) {
    if (presents < cold_hint_next_present) {
        return;
    }
    const auto mode = Common::ColdHintModeInEffect();
    if (mode == Settings::ColdHintMode::Off) {
        return;
    }
    if (mode != Settings::ColdHintMode::Always && !Common::MemoryIsLow()) {
        return;
    }
    VC::GuestMemory* const mem = guest.load(std::memory_order_acquire);
    if (!mem) {
        return;
    }

    struct ColdSpan {
        u64 va;
        u64 end;
    };
    std::vector<ColdSpan> spans;
    spans.reserve(storage_cache.size() + pools.size());
    const auto push_va = [&](u64 va, u64 size) {
        if (va == 0 || size == 0) {
            return;
        }
        const u64 end = (size <= (std::numeric_limits<u64>::max)() - va)
                            ? (va + size)
                            : (std::numeric_limits<u64>::max)();
        if (end > va) {
            spans.push_back({va, end});
        }
    };
    const auto push_pool_span = [&](const Pool& pool, u64 offset, u64 size) {
        if (size == 0 || offset >= pool.size) {
            return;
        }
        const u64 clamped = (std::min)(size, pool.size - offset);
        if (clamped < (u64{64} << 10)) {
            return;
        }
        if (!pool.IsVirtual()) {
            push_va(pool.address + offset, clamped);
            return;
        }
        Pool* physical = nullptr;
        u64 phys_off = 0;
        if (ResolveVirtualRange(pool, offset, clamped, physical, phys_off)) {
            if (physical) {
                push_va(physical->address + phys_off, clamped);
            }
            return;
        }
        constexpr u64 kChunk = u64{64} << 10;
        for (u64 pos = offset, end = offset + clamped; pos < end;) {
            const u64 step = (std::min)(kChunk, end - pos);
            if (ResolveVirtualRange(pool, pos, step, physical, phys_off) && physical &&
                physical->address != 0) {
                push_va(physical->address + phys_off, step);
            }
            pos += step;
        }
    };

    for (const auto& [serial, pool_ptr] : pools) {
        if (!pool_ptr || pool_ptr->IsVirtual() || pool_ptr->backing == Pool::Backing::None ||
            pool_ptr->backing == Pool::Backing::Imported || !pool_ptr->split_runs.empty() ||
            pool_ptr->size < (u64{64} << 10)) {
            continue;
        }
        if ((pool_ptr->flags &
             (PoolFlag::CpuNoAccess | PoolFlag::Compressible | PoolFlag::ShaderCode)) == 0) {
            continue;
        }
        push_va(pool_ptr->address, pool_ptr->size);
    }

    for (const auto& [key, s_ptr] : storage_cache) {
        if (!s_ptr) {
            continue;
        }
        const Storage& s = *s_ptr;
        if (s.sparse || s.dynamic || !s.image || !s.contents_valid ||
            s.layout.size < (u64{64} << 10)) {
            continue;
        }
        if (s.origin != StorageOrigin::Cpu &&
            (s.origin != StorageOrigin::Gpu || (s.desc.flags & TexFlag::Linear) != 0)) {
            continue;
        }
        const auto pool_it = pools.find(s.pool_serial);
        if (pool_it == pools.end() || !pool_it->second ||
            pool_it->second->backing == Pool::Backing::Imported ||
            !pool_it->second->split_runs.empty()) {
            continue;
        }
        push_pool_span(*pool_it->second, s.pool_offset, s.layout.size);
    }

    if (spans.empty()) {
        cold_hint_va_cursor = 0;
        cold_hint_next_present = presents + 300;
        return;
    }
    std::sort(spans.begin(), spans.end(),
              [](const ColdSpan& a, const ColdSpan& b) { return a.va < b.va; });
    size_t out = 0;
    for (const ColdSpan& span : spans) {
        if (out == 0 || span.va > spans[out - 1].end) {
            spans[out++] = span;
        } else {
            spans[out - 1].end = (std::max)(spans[out - 1].end, span.end);
        }
    }
    spans.resize(out);
    auto start_it = std::lower_bound(spans.begin(), spans.end(), cold_hint_va_cursor,
                                     [](const ColdSpan& s, u64 cursor) { return s.va < cursor; });
    size_t idx = static_cast<size_t>(start_it - spans.begin());
    if (idx == spans.size()) {
        idx = 0;
    }
    size_t emitted = 0;
    u64 emitted_bytes = 0;
    for (; idx < spans.size() && emitted < 64 && emitted_bytes < (u64{512} << 20); ++idx) {
        const u64 len = spans[idx].end - spans[idx].va;
        if (len >= (u64{64} << 10) && !OverlapsImportedGuestRange(spans[idx].va, len)) {
            mem->HintCold(spans[idx].va, len);
            ++emitted;
            emitted_bytes += len;
        }
    }
    if (idx < spans.size()) {
        cold_hint_va_cursor = spans[idx].va;
        cold_hint_next_present = presents + 30;
    } else {
        cold_hint_va_cursor = 0;
        cold_hint_next_present = presents + 300;
    }
}

void Context::Impl::PoolIndex::Insert(Storage& storage) {
    const u64 begin = storage.pool_offset;
    const u64 size = storage.layout.size;
    spans.emplace(begin, &storage);
    max_size = (std::max)(max_size, size);

    constexpr u64 LIMIT = MAX_PAGES * PAGE_SIZE;
    if (begin >= LIMIT || size == 0) {
        return;
    }
    const u64 first = begin / PAGE_SIZE + 1;
    const u64 last = (begin + (std::min)(size, LIMIT - begin) - 1) / PAGE_SIZE;
    if (first > last) {
        return;
    }
    if (last >= lookback.size()) {
        lookback.resize(last + 1);
    }
    for (u64 page = first; page <= last; ++page) {
        lookback[page] = (std::max)(lookback[page], page * PAGE_SIZE - begin);
    }
}

void Context::Impl::PoolIndex::AddImage(Storage& storage) {
    images.emplace(storage.pool_offset, &storage);
}

void Context::Impl::PoolIndex::RemoveImage(Storage& storage) {
    const auto [first, last] = images.equal_range(storage.pool_offset);
    const auto it = std::find_if(first, last, [&](const auto& span) {
        return span.second == &storage;
    });
    if (it != last) {
        images.erase(it);
    }
}

void Context::Impl::CacheStorage(const StorageKey& key, const std::shared_ptr<Storage>& storage) {
    const auto [entry, inserted] = storage_cache.emplace(key, storage);
    ASSERT(inserted);
    storage->cached = true;
    storage->cache_slot = storage_entries.size();
    storage_entries.push_back(entry);
    if (storage->sparse) {
        storage_index[storage->pool_serial].AddImage(*storage);
    } else if (storage->image) {
        AccountImage(*storage);
    }
}
void Context::Impl::SwapStorageSlots(size_t a, size_t b) {
    if (a != b) {
        std::swap(storage_entries[a], storage_entries[b]);
        storage_entries[a]->second->cache_slot = a;
        storage_entries[b]->second->cache_slot = b;
    }
}
void Context::Impl::AccountImage(Storage& storage) {
    DEBUG_ASSERT(storage.cached && storage.image && !storage.sparse);
    if (storage.cache_slot >= resident_count) {
        storage_index[storage.pool_serial].AddImage(storage);
        SwapStorageSlots(storage.cache_slot, resident_count++);
    }
    storage_cache_bytes += storage.vram_bytes;
}
void Context::Impl::UnaccountImage(Storage& storage) {
    if (!storage.cached || storage.cache_slot >= resident_count) {
        return;
    }
    if (!storage.HasNewerTwin()) {
        DropResident(storage);
    }
    storage_cache_bytes -= (std::min)(storage_cache_bytes, storage.vram_bytes);
}
void Context::Impl::DropResident(Storage& storage) {
    if (const auto index = storage_index.find(storage.pool_serial); index != storage_index.end()) {
        index->second.RemoveImage(storage);
    }
    SwapStorageSlots(storage.cache_slot, --resident_count);
}

void Context::Impl::UncacheStorage(Storage& storage) {
    if (storage.image) {
        UnaccountImage(storage);
    }
    if (storage.cache_slot < resident_count) {
        DropResident(storage);
    }
    SwapStorageSlots(storage.cache_slot, storage_entries.size() - 1);
    storage_entries.pop_back();
    storage.cached = false;
}
void Context::Impl::EvictPoolStorages(u64 pool_serial) {
    const auto index_it = storage_index.find(pool_serial);
    if (index_it == storage_index.end()) {
        return;
    }
    storage_index.erase(index_it);
    if (sparse_virtual_pools.erase(pool_serial) != 0) {
        sparse_users_dirty = true;
    }
    ++storage_index_epoch;
    StorageKey first{};
    first.pool_serial = pool_serial;
    const u64 done = completed_seq.load(std::memory_order_acquire);
    const u64 presents = stats.presents.load(std::memory_order_relaxed);
    const bool retain = !trim_legacy && !trim_device_excess &&
                        presents >= trim_slack_credit_resume_present && storage_cache_budget != 0;
    auto it = storage_cache.lower_bound(first);
    while (it != storage_cache.end() && it->first.pool_serial == pool_serial) {
        Storage& storage = *it->second;
        UncacheStorage(storage);
        stats.storages_evicted.fetch_add(1, std::memory_order_relaxed);
        if (retain && storage.image && storage.device_local && !storage.sparse &&
            storage.vram_bytes <= (u64{4} << 20) && !storage.InUseAfter(done) &&
            storage.views.expired() && it->second.use_count() == 1) {
            RecycleImage(storage, (std::min)(storage_cache_budget / 16,
                                             StorageTrimPlan::FULL_RECYCLE_BUDGET));
        }
        it = storage_cache.erase(it);
    }
    stats.storage_cache_bytes.store(storage_cache_bytes, std::memory_order_relaxed);
}

bool Context::Impl::StorageSuperseded(const Storage& s) const {
    if (s.origin != StorageOrigin::Gpu || s.gpu_write_gen == 0 ||
        (!s.image && !s.HasNewerTwin()) || s.sparse ||
        s.samples != VK_SAMPLE_COUNT_1_BIT || s.layout.size == 0) {
        return false;
    }
    const auto index_it = storage_index.find(s.pool_serial);
    if (index_it == storage_index.end()) {
        return false;
    }
    const PoolIndex& index = index_it->second;
    const u64 begin = s.pool_offset;
    const u64 end = begin + s.layout.size;
    const u64 scan_from = index.ScanFrom(begin);
    thread_local std::vector<std::pair<u64, u64>> covers;
    covers.clear();
    for (auto it = index.images.lower_bound(scan_from); it != index.images.end() && it->first < end;
         ++it) {
        const Storage& other = *it->second;
        const u64 other_end = it->first + other.layout.size;
        if (&other == &s || other_end <= begin || (!other.image && !other.HasNewerTwin()) ||
            other.sparse ||
            other.samples != VK_SAMPLE_COUNT_1_BIT || other.origin != StorageOrigin::Gpu ||
            other.gpu_write_gen <= s.gpu_write_gen) {
            continue;
        }
        if (alias_logged.contains({reinterpret_cast<u64>(&s), reinterpret_cast<u64>(&other)}) ||
            alias_logged.contains({reinterpret_cast<u64>(&other), reinterpret_cast<u64>(&s)})) {
            continue;
        }
        if (s.scaled) {
            if (it->first <= begin && other_end >= end && other.contents_valid &&
                !other.force_upload && CanRestoreFrom(other, s)) {
                return true;
            }
            continue;
        }
        covers.emplace_back((std::max)(begin, it->first), (std::min)(end, other_end));
    }
    return RangesCover(covers, begin, end);
}

bool Context::Impl::PinnedTargetReleasable(const Storage& s) const {
    if (s.origin != StorageOrigin::Gpu || s.scaled || s.scale_owner != nullptr || s.sparse ||
        s.linear_writeback_seq != 0) {
        return false;
    }
    const auto pool = pools.find(s.pool_serial);
    return pool != pools.end() && pool->second &&
           (pool->second->IsVirtual() || (pool->second->flags & PoolFlag::CpuNoAccess) != 0);
}

bool Context::Impl::PinnedTargetSuperseded(const Storage& s) const {
    thread_local std::vector<std::pair<u64, u64>> covers;
    covers.clear();
    const auto index_it = storage_index.find(s.pool_serial);
    if (s.origin != StorageOrigin::Gpu || s.gpu_write_gen == 0 || !s.image || s.sparse ||
        s.scaled || s.samples != VK_SAMPLE_COUNT_1_BIT || s.layout.size == 0 ||
        index_it == storage_index.end()) {
        return false;
    }
    const auto& index = index_it->second;
    const u64 begin = s.pool_offset;
    const u64 end = begin + s.layout.size;
    const u64 known_gen = (std::max)(s.gpu_write_gen, s.sync_gen);
    for (auto it = index.images.lower_bound(index.ScanFrom(begin));
         it != index.images.end() && it->first < end; ++it) {
        const Storage& other = *it->second;
        const u64 other_end = it->first + other.layout.size;
        if (&other == &s || other_end <= begin || (!other.image && !other.HasNewerTwin()) ||
            other.sparse || other.samples != VK_SAMPLE_COUNT_1_BIT ||
            other.origin != StorageOrigin::Gpu || other.gpu_write_gen <= known_gen) {
            continue;
        }
        const u64 reader = reinterpret_cast<u64>(&s);
        const u64 writer = reinterpret_cast<u64>(&other);
        if (alias_logged.contains({reader, writer}) ||
            alias_logged.contains({writer, reader})) {
            continue;
        }
        if (SharesTexels(other, s)) {
            return false;
        }
        covers.emplace_back((std::max)(begin, it->first), (std::min)(end, other_end));
    }
    return RangesCover(covers, begin, end);
}

bool Context::Impl::PinnedReadsDone(Storage& s, u64 received_seq) const {
    const u64 contents = (std::max)(s.gpu_write_gen, s.sync_gen);
    if (s.superseded_gen != contents) {
        s.superseded_gen = contents;
        s.superseded_seq = received_seq;
    }
    return s.superseded_seq <= completed_seq.load(std::memory_order_acquire);
}

bool Context::Impl::ShouldReturnToDevice(const Storage& s) const {
    if (s.device_local || !s.image || !s.cached || s.sparse || s.scaled ||
        s.scale_owner != nullptr || s.vram_bytes == 0 || s.vram_bytes > spill_return_credit ||
        stats.presents.load(std::memory_order_relaxed) < spill_return_present) {
        return false;
    }
    constexpr VkImageUsageFlags COPY_USAGE =
        VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    return !s.contents_valid || ((s.usage & COPY_USAGE) == COPY_USAGE &&
                                 s.current_layout != VK_IMAGE_LAYOUT_UNDEFINED);
}

void Context::Impl::NoteReturnedToDevice(const Storage& s) {
    constexpr u64 RETRY_PRESENTS = 600;
    if (s.image && s.device_local) {
        spill_return_credit -= (std::min)(spill_return_credit, s.vram_bytes);
        stats.storages_returned_to_device.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    spill_return_credit = 0;
    spill_return_present = stats.presents.load(std::memory_order_relaxed) + RETRY_PRESENTS;
}

void Context::Impl::NoteStorageUse() {
    u64 gpu_bytes = 0;
    u64 pinned_bytes = 0;
    u64 unnamed_bytes = 0;
    u64 spilled = 0;
    u64 spilled_bytes = 0;
    for (size_t i = 0; i < resident_count; ++i) {
        const auto& storage = storage_entries[i]->second;
        if (!storage->image || storage->sparse) {
            continue;
        }
        if (!storage->device_local) {
            ++spilled;
            spilled_bytes += storage->vram_bytes;
        }
        if (storage->origin != StorageOrigin::Gpu) {
            continue;
        }
        gpu_bytes += storage->vram_bytes;
        if (storage->bindless_active_count != 0) {
            pinned_bytes += storage->vram_bytes;
        }
        if (storage.use_count() == 1) {
            unnamed_bytes += storage->vram_bytes;
        }
    }
    stats.storage_gpu_bytes.store(gpu_bytes, std::memory_order_relaxed);
    stats.storage_gpu_pinned_bytes.store(pinned_bytes, std::memory_order_relaxed);
    stats.storage_gpu_unnamed_bytes.store(unnamed_bytes, std::memory_order_relaxed);
    stats.storage_spilled_count.store(spilled, std::memory_order_relaxed);
    stats.storage_spilled_bytes.store(spilled_bytes, std::memory_order_relaxed);
}

void Context::Impl::TrimStorageCache(bool at_present, u64 retire_seq) {
    constexpr u64 PASS_INTERVAL_PRESENTS = 120;
    constexpr u64 DEMOTE_INTERVAL_PRESENTS = 8;
    constexpr u64 HARD_PRESSURE_INTERVAL_PRESENTS = 2;
    constexpr u64 SOFT_PRESSURE_INTERVAL_PRESENTS = 4;
    constexpr u64 ALLOCATION_PRESSURE_CREDIT_COOLDOWN = 120;
    const u64 presents = stats.presents.load(std::memory_order_relaxed);
    const bool over_budget = storage_cache_bytes > storage_cache_budget;
    std::optional<Device::DeviceMemoryPressure> memory;
    bool superseded_only = false;
    const auto pressure = [&](const Device::DeviceMemoryPressure& snapshot) {
        const u64 slack = presents >= trim_slack_credit_resume_present
                              ? snapshot.replay_allocator_slack
                              : 0;
        const u64 reserve = limited_amd_vram ? (std::min)(snapshot.budget / 12, u64{512} << 20) : 0;
        return MeasureStoragePressure(snapshot.budget - reserve, snapshot.occupied, slack);
    };
    if (trim_legacy) {
        if (at_present || !over_budget ||
            (storage_cache_bytes < trim_floor_bytes && presents < trim_next_present)) {
            return;
        }
    } else if (at_present) {
        if (draw_resources) {
            draw_resources->TrimScratchImages(presents, trim_device_excess != 0
                                                           ? StorageTrimPlan::PRESSURE_IDLE
                                                           : StorageTrimPlan::BUDGET_IDLE);
        }
        HintColdUploadedGuestRanges(presents);
        if (presents >= storage_use_next_present) {
            storage_use_next_present = presents + PASS_INTERVAL_PRESENTS;
            NoteStorageUse();
        }
        const u64 strict_over_budget = spills.over_budget_count.load(std::memory_order_relaxed);
        const u32 allocator_pressure = allocator->MemoryPressureEvents();
        const bool allocation_pressure = allocator_pressure != trim_seen_allocator_pressure;
        const bool allocator_pressure_due = allocation_pressure &&
                                            presents >= trim_allocator_next_present;
        if (allocation_pressure) {
            trim_slack_credit_resume_present = presents + ALLOCATION_PRESSURE_CREDIT_COOLDOWN;
        }
        if (allocator_pressure_due) {
            trim_seen_allocator_pressure = allocator_pressure;
            trim_allocator_next_present = presents + SOFT_PRESSURE_INTERVAL_PRESENTS;
        }
        bool hard_pressure_due = false;
        if (presents >= trim_hard_next_present) {
            memory = device.GetDeviceMemoryPressure(vma);
            spill_return_credit =
                limited_amd_vram ? 0 : SpillReturnCredit(memory->budget, memory->occupied);
            if (memory->occupied > stats.device_peak_bytes.load(std::memory_order_relaxed)) {
                stats.device_peak_bytes.store(memory->occupied, std::memory_order_relaxed);
            }
            if (memory->budget != 0 && memory->occupied > memory->budget) {
                hard_pressure_due = true;
            } else {
                trim_hard_next_present = presents + HARD_PRESSURE_INTERVAL_PRESENTS;
            }
        }
        const bool demotion_due = over_budget && presents >= trim_demote_present;
        superseded_only = presents < trim_next_present &&
                          strict_over_budget == trim_seen_over_budget && !allocator_pressure_due &&
                          !hard_pressure_due && !demotion_due;
        if (superseded_only) {
            if (!memory || presents < trim_superseded_next_present ||
                pressure(*memory).excess == 0) {
                return;
            }
        } else {
            trim_demote_present = ~u64{0};
            trim_seen_over_budget = strict_over_budget;
        }
    } else if ((!over_budget && trim_device_excess == 0) ||
               (storage_cache_bytes < trim_floor_bytes && presents < trim_next_present)) {
        return;
    }
    trim_device_excess = 0;
    StoragePressure current_pressure{};
    if (!trim_legacy) {
        if (!memory) {
            memory = device.GetDeviceMemoryPressure(vma);
        }
        current_pressure = pressure(*memory);
    }
    trim_device_excess = current_pressure.excess;
    if (!at_present && !over_budget && !current_pressure.hard) {
        return;
    }
    if (current_pressure.excess != 0) {
        stats.storage_trim_pressure_passes.fetch_add(1, std::memory_order_relaxed);
        RetireCompleted();
        memory = device.GetDeviceMemoryPressure(vma);
        current_pressure = pressure(*memory);
        trim_device_excess = current_pressure.excess;
    }
    auto plan = PlanStorageTrim(storage_cache_bytes, storage_cache_budget,
                                memory ? memory->budget : 0, current_pressure);
    if (superseded_only && !plan.pressure) {
        return;
    }
    plan.superseded_only = superseded_only;
    if (!at_present && trim_budget_pending && !plan.pressure && presents < trim_next_present) {
        trim_floor_bytes = storage_cache_bytes + (std::max)(storage_cache_budget / 32, u64{1});
        return;
    }
    if (trim_budget_pending && !plan.pressure) {
        plan.target = (std::min)(plan.target, plan.budget_target);
    }
    if (presents < trim_slack_credit_resume_present) {
        plan.recycle_budget = 0;
    }
    TrimRecycledImages(plan.recycle_budget, presents);
    const bool incomplete = TrimResidentImages(plan, at_present, retire_seq);
    if (at_present) {
        trim_superseded_next_present =
            presents + (trim_superseded_pending || (superseded_only && incomplete)
                            ? SOFT_PRESSURE_INTERVAL_PRESENTS
                            : StorageTrimPlan::MIN_IDLE);
    }
    if (superseded_only) {
        stats.storage_cache_bytes.store(storage_cache_bytes, std::memory_order_relaxed);
        return;
    }
    if (!trim_legacy && !at_present && storage_cache_bytes > storage_cache_budget) {
        trim_demote_present = (std::min)(trim_demote_present, presents + DEMOTE_INTERVAL_PRESENTS);
    }
    trim_floor_bytes = storage_cache_bytes + (std::max)(storage_cache_budget / 32, u64{1});
    trim_budget_pending = incomplete && !plan.pressure;
    const u64 interval = trim_budget_pending ? 1
                         : incomplete        ? SOFT_PRESSURE_INTERVAL_PRESENTS
                                             : PASS_INTERVAL_PRESENTS;
    trim_next_present = presents + interval;
    if (plan.hard) {
        trim_hard_next_present = presents + HARD_PRESSURE_INTERVAL_PRESENTS;
        if (Debug::Get().storage_census && presents >= census_next_present) {
            LogStorageCensus();
            census_next_present = presents + 20;
        }
    }
    stats.storage_cache_bytes.store(storage_cache_bytes, std::memory_order_relaxed);
}

void Context::Impl::ReclaimForImage(const Storage& s) {
    constexpr u32 MAX_PASSES_PER_PRESENT = 4;
    if (trim_legacy || trim_device_excess == 0 || !s.cached || s.vram_bytes == 0 ||
        (s.usage & TARGET_USAGE) == 0 || s.HasNewerTwin()) {
        return;
    }
    const u64 presents = stats.presents.load(std::memory_order_relaxed);
    if (allocation_reclaim_present != presents) {
        allocation_reclaim_present = presents;
        allocation_reclaim_passes = 0;
    }
    if (allocation_reclaim_passes >= MAX_PASSES_PER_PRESENT) {
        return;
    }
    const Common::FrameStats::Scope trim_stall{Common::FrameStats::Cause::ImageTrim};
    const auto shortfall = [&] {
        const auto memory = device.GetDeviceMemoryPressure(vma);
        return AllocationShortfall(memory.budget, memory.occupied, s.vram_bytes);
    };
    if (shortfall() == 0) {
        return;
    }
    ++allocation_reclaim_passes;
    RetireCompleted();
    if (const u64 needed = shortfall(); needed != 0 && ReclaimSuperseded(needed) == 0) {
        allocation_reclaim_passes = MAX_PASSES_PER_PRESENT;
    }
}

u64 Context::Impl::ReclaimSuperseded(u64 needed) {
    const u64 spares = image_recycle_bytes;
    if (spares != 0) {
        TrimRecycledImages(spares - (std::min)(spares, needed),
                           stats.presents.load(std::memory_order_relaxed));
    }
    u64 freed = spares - image_recycle_bytes;
    if (freed < needed) {
        const u64 cached = storage_cache_bytes;
        TrimResidentImages({.target = cached - (std::min)(cached, needed - freed),
                            .budget_target = storage_cache_budget / 10 * 9,
                            .hard = true,
                            .pressure = true,
                            .superseded_only = true},
                           false, 0);
        freed += cached - storage_cache_bytes;
    }
    stats.allocation_reclaimed_bytes.fetch_add(freed, std::memory_order_relaxed);
    return freed;
}

bool Context::Impl::TrimResidentImages(const StorageTrimPlan& plan, bool at_present, u64 retire_seq) {
    constexpr size_t MAX_SUPERSEDED_TESTS = 1024;
    constexpr size_t NAMED_SUPERSEDED_TESTS = 256;
    constexpr u64 DEMOTE_INTERVAL_PRESENTS = 8;
    const u64 presents = stats.presents.load(std::memory_order_relaxed);
    const u64 target = plan.target;
    const u64 budget_target = plan.budget_target;
    constexpr size_t BUDGET_OPS = 128;
    const size_t max_ops = plan.pressure ? (plan.hard ? 192 : 48)
                           : trim_legacy ? std::numeric_limits<size_t>::max()
                                         : BUDGET_OPS;
    size_t operations = 0;
    const bool trim_for_budget = storage_cache_bytes > target;
    const bool trim_for_age = !trim_legacy && trim_age_presents != 0 && !plan.superseded_only;
    const auto aged = [&](const Storage& storage) {
        return presents >= storage.last_used_present &&
               presents - storage.last_used_present >= trim_age_presents;
    };
    constexpr u64 PRESSURE_KEEP_PRESENTS = 4;
    const u64 keep_gpu_presents = plan.SupersededTargetIdle();
    const bool can_demote = at_present && (trim_for_budget || plan.pressure);
    const u64 done_seq = completed_seq.load(std::memory_order_acquire);
    struct Candidate {
        u64 last_used;
        decltype(storage_cache)::iterator entry;
        u64 keep_below{};
    };
    std::vector<Candidate> gpu_written;
    std::vector<Candidate> from_guest;
    std::vector<Candidate> demotable;
    std::vector<Candidate> live_gpu_demotable;
    std::vector<Candidate> rebuilt_targets;
    std::vector<Candidate> cold_scaled;
    const auto idle_target = [&](const Storage& s) {
        return !s.InUseAfter(done_seq) && s.bindless_active_count == 0 &&
               presents >= s.last_used_present &&
               presents - s.last_used_present >= keep_gpu_presents;
    };
    if (plan.pressure || !trim_for_budget) {
        trim_candidates.clear();
    }
    const bool resume = !trim_candidates.empty();
    const size_t scan_count = resume ? (std::min)(trim_candidates.size(), max_ops) : resident_count;
    for (size_t i = 0; i < scan_count; ++i) {
        size_t slot = i;
        if (resume) {
            const auto candidate = std::move(trim_candidates.back());
            trim_candidates.pop_back();
            const auto image = candidate.storage.lock();
            if (!image || !image->cached || image->cache_slot >= resident_count ||
                image->last_used_seq != candidate.last_used || image->origin == StorageOrigin::Gpu) {
                continue;
            }
            slot = image->cache_slot;
        }
        const auto it = storage_entries[slot];
        const auto& storage = it->second;
        const bool live = storage.use_count() > 1;
        const bool pinned = storage->bindless_active_count != 0;
        if ((live && !can_demote) || storage->sparse || storage->InUseAfter(done_seq) ||
            (pinned && (!live || retire_seq == 0 || !PinnedTargetReleasable(*storage))) ||
            (!live && storage->scaled && (storage->scaled.use_count() > 1 ||
                                           storage->scaled->InUseAfter(done_seq)))) {
            continue;
        }
        const bool gpu = storage->origin == StorageOrigin::Gpu;
        if (plan.superseded_only && !gpu) {
            continue;
        }
        if (at_present && plan.pressure && gpu && storage->scaled && storage->scaled->image &&
            storage->contents_valid && !storage->force_upload && storage->linear_writeback_seq == 0 &&
            idle_target(*storage) && idle_target(*storage->scaled)) {
            cold_scaled.push_back({storage->last_used_seq, it});
            continue;
        }
        if (!storage->image) {
            continue;
        }
        if (live) {
            if (storage->touched_seq == ~u64{0} || presents < storage->last_used_present) {
                continue;
            }
            const u64 idle = presents - storage->last_used_present;
            if (storage->scaled) {
                continue;
            }
            if (storage->origin == StorageOrigin::Cpu) {
                const u64 keep_below =
                    plan.GuestImageTarget(idle, storage->device_local, storage->host.bc_standin);
                if (storage_cache_bytes > keep_below) {
                    demotable.push_back({storage->last_used_seq, it, keep_below});
                }
            } else if (gpu && idle >= keep_gpu_presents) {
                auto& candidates = plan.DeferRebuiltTarget(presents, storage->last_demoted_present,
                                                            idle)
                                       ? rebuilt_targets
                                       : live_gpu_demotable;
                candidates.push_back({storage->last_used_seq, it});
            }
            continue;
        }
        if (!trim_for_budget &&
            (!trim_for_age || !aged(*storage) || (!gpu && (storage->usage & TARGET_USAGE) == 0))) {
            continue;
        }
        (gpu ? gpu_written : from_guest).push_back({storage->last_used_seq, it});
    }
    const auto by_age = [](const Candidate& a, const Candidate& b) {
        return a.keep_below != b.keep_below ? a.keep_below < b.keep_below
                                            : a.last_used < b.last_used;
    };
    const auto defer = [&](std::span<const Candidate> pending) {
        if (plan.pressure || resume || storage_cache_bytes <= target) {
            return;
        }
        u64 remaining = storage_cache_bytes - target;
        for (const Candidate& candidate : pending) {
            const auto& storage = candidate.entry->second;
            trim_candidates.push_back({storage, candidate.last_used});
            if (storage->vram_bytes >= remaining) {
                break;
            }
            remaining -= storage->vram_bytes;
        }
        std::reverse(trim_candidates.begin(), trim_candidates.end());
    };
    enum class Reason { Budget, Superseded, Aged };
    const auto evict = [&](Candidate& candidate, Reason reason) {
        const auto it = std::exchange(candidate.entry, storage_cache.end());
        Storage& storage = *it->second;
        if (reason != Reason::Aged && storage_cache_bytes <= budget_target) {
            stats.storages_pressure_evicted.fetch_add(1, std::memory_order_relaxed);
        }
        UncacheStorage(storage);
        RemoveStorageSpan(storage);
        stats.storages_evicted.fetch_add(1, std::memory_order_relaxed);
        if (reason == Reason::Superseded) {
            stats.storages_superseded_evicted.fetch_add(1, std::memory_order_relaxed);
        } else if (reason == Reason::Aged) {
            stats.storages_aged_evicted.fetch_add(1, std::memory_order_relaxed);
        }
        if ((!plan.pressure || (reason == Reason::Superseded && !plan.hard)) &&
            !storage.sparse && storage.image &&
            it->second.use_count() == 1 &&
            !storage.InUseAfter(completed_seq.load(std::memory_order_acquire))) {
            RecycleImage(storage, plan.recycle_budget);
        }
        storage_cache.erase(it);
        ++operations;
    };
    size_t tests = 0;
    bool awaiting_reads = false;
    const auto superseded = [&](Storage& storage) -> std::optional<bool> {
        const auto index = storage_index.find(storage.pool_serial);
        const u64 gen = index != storage_index.end() ? index->second.write_gen : 0;
        if (storage.trim_checked_gen == gen || tests >= MAX_SUPERSEDED_TESTS) {
            return std::nullopt;
        }
        ++tests;
        if (storage.bindless_active_count != 0) {
            if (PinnedTargetSuperseded(storage)) {
                if (PinnedReadsDone(storage, retire_seq)) {
                    return true;
                }
                awaiting_reads = true;
                return std::nullopt;
            }
        } else if (StorageSuperseded(storage)) {
            return true;
        }
        storage.trim_checked_gen = gen;
        return false;
    };
    const auto kept_recently_used = [&](const Storage& storage) {
        return storage_cache_bytes <= budget_target &&
               presents >= storage.last_used_present &&
               presents - storage.last_used_present < PRESSURE_KEEP_PRESENTS;
    };
    bool capped = false;
    const auto sort_from = [&](std::vector<Candidate>& candidates, u64 cursor) {
        std::sort(candidates.begin(), candidates.end(), by_age);
        if (cursor != 0) {
            std::rotate(candidates.begin(),
                        std::find_if(candidates.begin(), candidates.end(),
                                     [&](const Candidate& c) { return c.last_used > cursor; }),
                        candidates.end());
        }
    };
    const size_t unnamed_tests = live_gpu_demotable.empty() && cold_scaled.empty()
                                     ? MAX_SUPERSEDED_TESTS
                                     : MAX_SUPERSEDED_TESTS - NAMED_SUPERSEDED_TESTS;
    sort_from(gpu_written, std::exchange(trim_unnamed_cursor, 0));
    u64 last_tested = 0;
    for (Candidate& candidate : gpu_written) {
        if (storage_cache_bytes <= target || operations >= max_ops) {
            break;
        }
        if (tests >= unnamed_tests) {
            trim_unnamed_cursor = last_tested;
            capped = true;
            break;
        }
        last_tested = candidate.last_used;
        const auto it = candidate.entry;
        if (!kept_recently_used(*it->second) && superseded(*it->second).value_or(false)) {
            evict(candidate, Reason::Superseded);
        }
    }
    std::sort(from_guest.begin(), from_guest.end(), by_age);
    for (size_t i = 0; i < from_guest.size() && storage_cache_bytes > target; ++i) {
        if (operations >= max_ops) {
            defer(std::span{from_guest}.subspan(i));
            break;
        }
        auto& candidate = from_guest[i];
        const auto it = candidate.entry;
        if (!kept_recently_used(*it->second)) {
            evict(candidate, Reason::Budget);
        }
    }
    if (can_demote && (storage_cache_bytes > target || !cold_scaled.empty()) &&
        operations < max_ops) {
        constexpr size_t demote_limit = 192;
        size_t demote_ops = 0;
        enum class Release { Guest, Superseded, StaleNative };
        const auto detach = [&](Storage& s, bool recycle) {
            const u64 fb_epoch_before =
                draw_resources ? draw_resources->framebuffer_views_epoch : 0;
            std::vector<vk::ImageView> views = draw_resources
                                                   ? draw_resources->TakeStorageViews(s)
                                                   : std::vector<vk::ImageView>{};
            const bool had_fb_view =
                draw_resources && draw_resources->framebuffer_views_epoch != fb_epoch_before;
            const bool pinned = s.bindless_active_count != 0;
            if (had_fb_view || pinned) {
                auto old_image = std::make_shared<vk::Image>(std::move(s.image));
                auto old_views = std::make_shared<std::vector<vk::ImageView>>(std::move(views));
                const u64 after_seq = pinned ? (std::max)(retire_seq, s.last_used_seq)
                                      : retire_seq != 0 ? retire_seq
                                                        : s.last_used_seq;
                retired.push_back({after_seq, [old_image, old_views]() mutable {
                                       old_views->clear();
                                       *old_image = vk::Image{};
                                   }});
            } else {
                views.clear();
                if (recycle) {
                    RecycleImage(s, plan.recycle_budget);
                }
            }
            s.image = vk::Image{};
            s.current_layout = VK_IMAGE_LAYOUT_UNDEFINED;
            ++s.image_gen;
            NoteBindlessStorageChanged(s);
        };
        const auto demote_storage = [&](Storage& s, Release reason) {
            const bool native = bool(s.image);
            if (reason == Release::Superseded && s.bindless_active_count != 0) {
                s.released_superseded = true;
                stats.storages_pinned_released.fetch_add(1, std::memory_order_relaxed);
            }
            if (reason == Release::Superseded && s.scaled) {
                detach(*s.scaled, false);
                s.scale_state = Rescale::State::Native;
            }
            if (native) {
                detach(s, reason == Release::Guest ||
                              (reason == Release::Superseded && !plan.hard));
            }
            if (reason != Release::StaleNative) {
                s.contents_valid = false;
                s.origin = StorageOrigin::None;
            }
            if (reason == Release::Superseded) {
                s.last_demoted_present = presents;
                s.gpu_write_gen = s.sync_gen = 0;
                s.pool_gen_seen = ~u64{0};
                s.gpu_guest_sig_valid = s.gpu_takeover_armed = false;
                s.watch_valid = false;
                NoteBindlessStorageChanged(s);
                stats.storages_superseded_evicted.fetch_add(1, std::memory_order_relaxed);
            }
            if (plan.pressure || storage_cache_bytes <= budget_target) {
                stats.storages_pressure_evicted.fetch_add(1, std::memory_order_relaxed);
            }
            if (native) {
                UnaccountImage(s);
            } else {
                DropResident(s);
            }
            stats.storages_evicted.fetch_add(1, std::memory_order_relaxed);
            ++operations;
            ++demote_ops;
        };
        std::sort(cold_scaled.begin(), cold_scaled.end(), by_age);
        for (Candidate& candidate : cold_scaled) {
            if (operations >= max_ops) {
                break;
            }
            const auto& storage = candidate.entry->second;
            if (superseded(*storage).value_or(false)) {
                if (storage.use_count() == 1 && storage->scaled.use_count() == 1) {
                    evict(candidate, Reason::Superseded);
                } else {
                    demote_storage(*storage, Release::Superseded);
                }
            } else if (!plan.superseded_only && storage_cache_bytes > target && storage->image &&
                       storage->HasNewerTwin()) {
                demote_storage(*storage, Release::StaleNative);
            }
        }
        const auto reclaim_targets = [&](std::vector<Candidate>& candidates, u64& cursor) {
            if (storage_cache_bytes <= target || operations >= max_ops) {
                return;
            }
            sort_from(candidates, std::exchange(cursor, 0));
            u64 last = 0;
            for (const Candidate& candidate : candidates) {
                if (storage_cache_bytes <= target || operations >= max_ops ||
                    demote_ops >= demote_limit) {
                    break;
                }
                if (tests >= MAX_SUPERSEDED_TESTS) {
                    cursor = last;
                    capped = true;
                    break;
                }
                last = candidate.last_used;
                Storage& storage = *candidate.entry->second;
                if (superseded(storage).value_or(false)) {
                    demote_storage(storage, Release::Superseded);
                }
            }
        };
        reclaim_targets(live_gpu_demotable, trim_named_cursor);
        std::sort(demotable.begin(), demotable.end(), by_age);
        for (size_t i = 0; i < demotable.size(); ++i) {
            const auto& candidate = demotable[i];
            if (storage_cache_bytes <= candidate.keep_below || demote_ops >= demote_limit) {
                break;
            }
            if (operations >= max_ops) {
                defer(std::span{demotable}.subspan(i));
                break;
            }
            demote_storage(*candidate.entry->second, Release::Guest);
        }
        if (!plan.superseded_only) {
            u64 rebuilt_cursor = 0;
            reclaim_targets(rebuilt_targets, rebuilt_cursor);
        }
        if (at_present && demote_ops >= demote_limit && storage_cache_bytes > storage_cache_budget) {
            trim_demote_present = presents + DEMOTE_INTERVAL_PRESENTS;
        }
    }
    if (trim_for_age) {
        for (Candidate& candidate : from_guest) {
            if (operations >= max_ops) {
                break;
            }
            const auto it = candidate.entry;
            if (it != storage_cache.end() && (it->second->usage & TARGET_USAGE) != 0 &&
                aged(*it->second)) {
                evict(candidate, Reason::Aged);
            }
        }
        for (Candidate& candidate : gpu_written) {
            if (tests >= MAX_SUPERSEDED_TESTS ||
                operations >= max_ops) {
                break;
            }
            const auto it = candidate.entry;
            if (it != storage_cache.end() && aged(*it->second) &&
                superseded(*it->second).value_or(false)) {
                stats.storages_superseded_evicted.fetch_add(1, std::memory_order_relaxed);
                evict(candidate, Reason::Aged);
            }
        }
    }
    if (capped) {
        stats.storage_trim_capped.fetch_add(1, std::memory_order_relaxed);
    }
    if (at_present) {
        trim_superseded_pending = (capped || awaiting_reads) && storage_cache_bytes > target;
    }
    if (storage_cache_bytes <= target) {
        trim_candidates.clear();
        return false;
    }
    return resume || operations >= max_ops;
}

std::unordered_map<const Storage*, VC::TextureHolder> Context::Impl::StorageHolders() const {
    std::unordered_map<const Storage*, VC::TextureHolder> holders;
    const auto holder_of = [&](u64 serial) {
        const auto it = texture_holders.find(serial);
        return it != texture_holders.end() ? it->second : VC::TextureHolder::Game;
    };
    const auto note = [&](const Storage* storage, VC::TextureHolder holder) {
        const auto [it, inserted] = holders.try_emplace(storage, holder);
        if (!inserted && holder > it->second) {
            it->second = holder;
        }
    };
    for (const auto& [serial, texture] : textures) {
        if (texture && texture->storage) {
            note(texture->storage.get(), holder_of(serial));
        }
    }
    for (const auto& [key, texture] : target_aliases) {
        if (texture && texture->storage) {
            note(texture->storage.get(), holder_of(std::get<0>(key)));
        }
    }
    return holders;
}

void Context::Impl::NoteTextureHoldersNow(VC::TextureHolderReport& report) {
    texture_holders.clear();
    texture_holders.reserve(report.serials.size());
    for (const auto& [serial, holder] : report.serials) {
        texture_holders.emplace(serial, holder);
    }
    texture_holders_present = stats.presents.load(std::memory_order_relaxed);
    std::array<u64, VC::TEXTURE_HOLDER_KINDS> count{};
    std::array<u64, VC::TEXTURE_HOLDER_KINDS> bytes{};
    for (const auto& [storage, holder] : StorageHolders()) {
        if (!storage->image && !storage->HasNewerTwin()) {
            continue;
        }
        const size_t i = static_cast<size_t>(holder);
        ++count[i];
        if (storage->image) {
            bytes[i] += storage->vram_bytes;
        }
        if (storage->scaled && storage->scaled->image) {
            bytes[i] += storage->scaled->vram_bytes;
        }
    }
    for (size_t i = 0; i < VC::TEXTURE_HOLDER_KINDS; ++i) {
        holder_storages[i].store(count[i], std::memory_order_relaxed);
        holder_storage_bytes[i].store(bytes[i], std::memory_order_relaxed);
    }
    holder_report_seen.store(true, std::memory_order_release);
}

void Context::Impl::LogStorageCensus() {
    std::unordered_set<const Storage*> seen;
    struct Kind {
        u64 count{};
        u64 bytes{};
    };
    Kind sparse, targets, depth, astc, other, gpu_written;
    std::array<Kind, ASTC_STANDIN_COUNT> held_by_format{};
    u64 sparse_bound = 0;
    std::vector<const Storage*> largest;
    const auto add = [&](const Storage& s) {
        if (!s.image || !seen.insert(&s).second) {
            return;
        }
        Kind& kind = s.sparse ? sparse
                     : s.host.depth ? depth
                     : (s.usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) != 0 ? targets
                     : s.host.needs_transcode ? astc
                                              : other;
        ++kind.count;
        kind.bytes += s.vram_bytes;
        if (s.host.bc_standin) {
            Kind& bc = held_by_format[static_cast<size_t>(BcStandinOf(s.host))];
            ++bc.count;
            bc.bytes += s.vram_bytes;
        }
        if (s.sparse) {
            sparse_bound += s.sparse->BoundBytes();
        }
        if (s.origin == StorageOrigin::Gpu) {
            ++gpu_written.count;
            gpu_written.bytes += s.vram_bytes;
        }
        largest.push_back(&s);
    };
    for (const auto& [serial, texture] : textures) {
        if (texture && texture->storage) {
            add(*texture->storage);
        }
    }
    for (const auto& [key, storage] : storage_cache) {
        add(*storage);
    }
    const size_t top = (std::min)(largest.size(), size_t{8});
    std::partial_sort(largest.begin(), largest.begin() + top, largest.end(),
                      [](const Storage* a, const Storage* b) { return a->vram_bytes > b->vram_bytes; });
    const auto mib = [](u64 bytes) { return bytes >> 20; };
    std::string as_bc;
    for (const AstcStandin bc : {AstcStandin::Bc1, AstcStandin::Bc3, AstcStandin::Bc4,
                                 AstcStandin::Bc5, AstcStandin::Bc7}) {
        const Kind& held = held_by_format[static_cast<size_t>(bc)];
        if (held.count != 0) {
            as_bc += fmt::format("{}as {} {} ({})", as_bc.empty() ? "" : ", ", AstcStandinName(bc),
                                 mib(held.bytes), held.count);
        }
    }
    if (as_bc.empty()) {
        as_bc = fmt::format("as {} 0 (0)", AstcStandinName(astc_standin));
    }
    LOG_INFO(Render_Vulkan,
             "[nvn] storage census: {} images, estimated MiB (count): sparse {} ({}, bound {}), depth {} "
             "({}), colour targets {} ({}), compressed stand-ins {} ({}; {}), other {} "
             "({}); GPU-written {} ({}); cache {} MiB; sparse pages bound/reserved {}/{} MiB",
             seen.size(), mib(sparse.bytes), sparse.count, mib(sparse_bound), mib(depth.bytes),
             depth.count, mib(targets.bytes), targets.count, mib(astc.bytes), astc.count, as_bc,
             mib(other.bytes), other.count, mib(gpu_written.bytes), gpu_written.count,
             mib(storage_cache_bytes), sparse_pages ? mib(sparse_pages->UsedBytes()) : 0,
             sparse_pages ? mib(sparse_pages->ReservedBytes()) : 0);
    if (smart_bc.enabled) {
        const auto total = [](const std::atomic<u64>& value) {
            return value.load(std::memory_order_relaxed);
        };
        LOG_INFO(Render_Vulkan,
                 "[nvn] smart BC so far: {} scans (L {}, LA {}, RGB {}, RGBA {}, all zero {}), "
                 "{:.1f} MiB of ASTC in {:.1f} ms; {} re-classified to BC3, {} kept at BC3 by "
                 "copies",
                 total(smart_total.classes[0]) + total(smart_total.classes[1]) +
                     total(smart_total.classes[2]) + total(smart_total.classes[3]) +
                     total(smart_total.classes[4]),
                 total(smart_total.classes[0]), total(smart_total.classes[1]),
                 total(smart_total.classes[2]), total(smart_total.classes[3]),
                 total(smart_total.classes[4]),
                 static_cast<double>(total(smart_total.scan_bytes)) / 1048576.0,
                 static_cast<double>(total(smart_total.scan_ns)) / 1e6, total(smart_total.refits),
                 total(smart_total.pinned));
    }
    {
        constexpr u64 TESTED_LIMIT = 1024;
        u64 idle = 0, idle_bytes = 0, tested = 0, superseded = 0, superseded_bytes = 0;
        for (const auto& [key, storage] : storage_cache) {
            if (storage.use_count() != 1 || storage->origin != StorageOrigin::Gpu ||
                !storage->image || storage->sparse) {
                continue;
            }
            ++idle;
            idle_bytes += storage->vram_bytes;
            if (tested < TESTED_LIMIT) {
                ++tested;
                if (StorageSuperseded(*storage)) {
                    ++superseded;
                    superseded_bytes += storage->vram_bytes;
                }
            }
        }
        size_t most_spans = 0;
        u64 widest = 0;
        for (const auto& [serial, index] : storage_index) {
            most_spans = (std::max)(most_spans, index.spans.size());
            widest = (std::max)(widest, index.max_size);
        }
        LOG_INFO(Render_Vulkan,
                 "[nvn] storage census: idle GPU-written {} ({} MiB), of the first {} tested {} "
                 "superseded ({} MiB); budget {} MiB, evicted {} ({} superseded); most storages in "
                 "one pool {}, widest {} MiB",
                 idle, mib(idle_bytes), tested, superseded, mib(superseded_bytes),
                 mib(storage_cache_budget), stats.storages_evicted.load(std::memory_order_relaxed),
                 stats.storages_superseded_evicted.load(std::memory_order_relaxed), most_spans,
                 mib(widest));
    }
    {
        std::unordered_set<const Storage*> live;
        for (const auto& [serial, texture] : textures) {
            if (texture && texture->storage) {
                live.insert(texture->storage.get());
            }
        }
        for (const auto& [key, texture] : target_aliases) {
            if (texture && texture->storage) {
                live.insert(texture->storage.get());
            }
        }
        Kind held_live, held_other, idle_gpu, idle_rebuild, twins;
        std::array<Kind, 3> origin{};
        constexpr std::array<u64, 3> AGE_LIMITS{60, 300, 1800};
        std::array<Kind, 4> target_age{};
        std::array<Kind, 4> live_target_age{};
        std::array<Kind, 4> idle_gpu_target_age{};
        const std::unordered_map<const Storage*, VC::TextureHolder> holders = StorageHolders();
        std::array<std::array<Kind, 4>, VC::TEXTURE_HOLDER_KINDS> holder_target_age{};
        const u64 presents = stats.presents.load(std::memory_order_relaxed);
        const auto age_bucket = [&](const Storage& s) {
            const u64 age = presents > s.last_used_present ? presents - s.last_used_present : 0;
            size_t bucket = 0;
            while (bucket < AGE_LIMITS.size() && age >= AGE_LIMITS[bucket]) {
                ++bucket;
            }
            return bucket;
        };
        const auto count = [](Kind& kind, const Storage& s) {
            ++kind.count;
            kind.bytes += s.vram_bytes;
        };
        for (const Storage* s : seen) {
            if (s->scaled && s->scaled->image) {
                count(twins, *s->scaled);
            }
        }
        for (const auto& [key, storage] : storage_cache) {
            const Storage& s = *storage;
            if (!s.image || s.sparse) {
                continue;
            }
            count(origin[static_cast<size_t>(s.origin)], s);
            const bool idle = storage.use_count() == 1;
            if (live.contains(&s)) {
                count(held_live, s);
            } else if (!idle) {
                count(held_other, s);
            } else if (s.origin == StorageOrigin::Gpu) {
                count(idle_gpu, s);
            } else {
                count(idle_rebuild, s);
            }
            if ((s.usage & (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                            VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT)) == 0) {
                continue;
            }
            const size_t bucket = age_bucket(s);
            count(target_age[bucket], s);
            if (live.contains(&s)) {
                count(live_target_age[bucket], s);
                const auto holder = holders.find(&s);
                count(holder_target_age[static_cast<size_t>(
                          holder != holders.end() ? holder->second : VC::TextureHolder::Game)]
                                       [bucket],
                      s);
            } else if (idle && s.origin == StorageOrigin::Gpu) {
                count(idle_gpu_target_age[bucket], s);
            }
        }
        const auto ages = [&](const std::array<Kind, 4>& kinds) {
            return fmt::format("<60 {} ({}), <300 {} ({}), <1800 {} ({}), older {} ({})",
                               mib(kinds[0].bytes), kinds[0].count, mib(kinds[1].bytes),
                               kinds[1].count, mib(kinds[2].bytes), kinds[2].count,
                               mib(kinds[3].bytes), kinds[3].count);
        };
        LOG_INFO(Render_Vulkan,
                 "[nvn] storage census: cache holders MiB (count): live textures {} ({}), other "
                 "holders {} ({}), idle GPU-written {} ({}), idle rebuildable {} ({}); origin "
                 "none/cpu/gpu {}/{}/{} MiB; scaled twins {} ({}); {} live textures",
                 mib(held_live.bytes), held_live.count, mib(held_other.bytes), held_other.count,
                 mib(idle_gpu.bytes), idle_gpu.count, mib(idle_rebuild.bytes), idle_rebuild.count,
                 mib(origin[0].bytes), mib(origin[1].bytes), mib(origin[2].bytes),
                 mib(twins.bytes), twins.count, textures.size());
        LOG_INFO(Render_Vulkan,
                 "[nvn] storage census: render targets by presents since use MiB (count): {}; of "
                 "them held by live textures: {}; idle GPU-written: {}; trim {} age {} evicted "
                 "aged {} pressure {}, device over budget at the last pass {} MiB ({} passes)",
                 ages(target_age), ages(live_target_age), ages(idle_gpu_target_age),
                 trim_legacy ? "legacy" : "current", trim_age_presents,
                 stats.storages_aged_evicted.load(std::memory_order_relaxed),
                 stats.storages_pressure_evicted.load(std::memory_order_relaxed),
                 mib(trim_device_excess),
                 stats.storage_trim_pressure_passes.load(std::memory_order_relaxed));
        const auto by_holder = [&](VC::TextureHolder holder) {
            return ages(holder_target_age[static_cast<size_t>(holder)]);
        };
        LOG_INFO(Render_Vulkan,
                 "[nvn] storage census: render targets held by textures, by holder ({}), MiB "
                 "(count): game textures: {}; retiring: {}; guest lists: {}; synthetic lists: {}; "
                 "re-initialised: {}",
                 holder_report_seen.load(std::memory_order_relaxed)
                     ? fmt::format("recorder report of present {}", texture_holders_present)
                     : std::string{"no recorder report: all counted as game textures"},
                 by_holder(VC::TextureHolder::Game), by_holder(VC::TextureHolder::Retiring),
                 by_holder(VC::TextureHolder::GuestList),
                 by_holder(VC::TextureHolder::SyntheticList),
                 by_holder(VC::TextureHolder::Reinitialized));
    }
    for (size_t i = 0; i < top; ++i) {
        const Storage& s = *largest[i];
        LOG_INFO(Render_Vulkan, "[nvn] storage census: #{} {}x{}x{} lv {} fmt {:#x} flags {:#x} {} MiB{}{}{}{}",
                 i + 1, s.extent.width, s.extent.height, s.layers, s.levels, s.desc.format,
                 s.desc.flags, mib(s.vram_bytes), s.sparse ? " sparse" : "",
                 s.host.needs_transcode ? " stand-in" : "",
                 s.host.bc_standin ? fmt::format(" {}", AstcStandinName(BcStandinOf(s.host)))
                                   : std::string{},
                 s.origin == StorageOrigin::Gpu ? " gpu-written" : "");
    }
}

void Context::Impl::FlushTextureNow(CmdFlushTexture& command) {
    const auto finish = [&](bool ok) { command.done->set_value(ok); };
    const auto texture_it = textures.find(command.serial);
    if (texture_it == textures.end() || !texture_it->second->storage) {
        finish(false);
        return;
    }
    Storage& s = *texture_it->second->storage;
    if (s.origin == StorageOrigin::Gpu && Rescale::NativeIsStale(s.scale_state) &&
        !DownscaleNow(s)) {
        finish(false);
        return;
    }
    if (s.origin != StorageOrigin::Gpu || !s.image) {
        finish(true);
        return;
    }
    const auto pool_it = pools.find(s.pool_serial);
    if (pool_it == pools.end() || (pool_it->second->flags & PoolFlag::CpuNoAccess) != 0 ||
        pool_it->second->IsVirtual()) {
        finish(false);
        return;
    }
    Pool& pool = *pool_it->second;
    const bool plain = !s.host.needs_transcode && !s.host.guest_layout_differs &&
                       s.samples == VK_SAMPLE_COUNT_1_BIT && !s.host.depth && !s.host.stencil;
    const BlockInfo block = FormatBlockInfo(s.desc.format);
    if (!plain || !block.bytes || s.current_layout == VK_IMAGE_LAYOUT_UNDEFINED) {
        static Common::BootCounter logged;
        if (logged.First()) {
            LOG_WARNING(Render_Vulkan,
                        "[nvn] ReadTexels of a GPU-written texture (format {:#x}): readback of "
                        "depth/stencil, multisampled or compressed storage is not supported",
                        s.desc.format);
        }
        finish(false);
        return;
    }
    const bool linear = IsLinearStorage(s.desc);
    struct Piece {
        u32 level;
        u32 layer;
        u32 cols, rows, slices;
        u32 width, height;
        u64 buffer_offset;
        u64 guest_offset;
        u32 tile_h, tile_d;
    };
    std::vector<Piece> pieces;
    u64 total = 0;
    const u32 layer_count = linear ? 1 : s.layers;
    const u32 level_count = linear ? 1 : s.levels;
    const u64 region_alignment = std::lcm(u64{64}, u64{block.bytes});
    const u32 gpu_levels = s.HasGuestLevels() ? s.gpu_levels : 0;
    for (u32 layer = 0; layer < layer_count; ++layer) {
        for (u32 level = 0; level < level_count; ++level) {
            if (gpu_levels != 0 && (gpu_levels >> level & 1) == 0) {
                continue;
            }
            Piece piece{};
            piece.level = level;
            piece.layer = layer;
            piece.width = Mip(s.extent.width, level);
            piece.height = Mip(s.extent.height, level);
            piece.slices = s.type == VK_IMAGE_TYPE_3D ? Mip(s.extent.depth, level) : 1u;
            piece.cols = (piece.width + block.width - 1) / block.width;
            piece.rows = (piece.height + block.height - 1) / block.height;
            piece.guest_offset = static_cast<u64>(layer) * s.layout.layer_size +
                                 (linear ? 0 : TextureLevelOffset(s.desc, level));
            TextureLevelTiles(s.desc, level, piece.tile_h, piece.tile_d);
            total = (total + region_alignment - 1) / region_alignment * region_alignment;
            piece.buffer_offset = total;
            total += static_cast<u64>(piece.cols) * piece.rows * piece.slices * block.bytes;
            pieces.push_back(piece);
        }
    }
    vk::Buffer download;
    try {
        download = CreateHostBuffer(total, VK_BUFFER_USAGE_TRANSFER_DST_BIT, MemoryUsage::Download);
    } catch (const vk::Exception& exception) {
        LOG_ERROR(Render_Vulkan, "[nvn] ReadTexels readback buffer failed: {}", exception.what());
        finish(false);
        return;
    }
    const VkImageLayout previous_layout = s.current_layout;
    try {
        ImmediateSubmit([&](vk::CommandBuffer cmd) {
            const auto barrier = [&](VkImageLayout from, VkImageLayout to) {
                const VkImageMemoryBarrier image_barrier{
                    .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                    .pNext = nullptr,
                    .srcAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
                    .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
                    .oldLayout = from,
                    .newLayout = to,
                    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                    .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                    .image = *s.image,
                    .subresourceRange{
                        .aspectMask = s.aspect,
                        .baseMipLevel = 0,
                        .levelCount = VK_REMAINING_MIP_LEVELS,
                        .baseArrayLayer = 0,
                        .layerCount = VK_REMAINING_ARRAY_LAYERS,
                    },
                };
                const VkMemoryBarrier memory{
                    .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                    .pNext = nullptr,
                    .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
                    .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
                };
                cmd.PipelineBarrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                    VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, memory, {},
                                    image_barrier);
            };
            barrier(previous_layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
            std::vector<VkBufferImageCopy> regions;
            for (const Piece& piece : pieces) {
                regions.push_back({
                    .bufferOffset = piece.buffer_offset,
                    .bufferRowLength = 0,
                    .bufferImageHeight = 0,
                    .imageSubresource{
                        .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                        .mipLevel = piece.level,
                        .baseArrayLayer = piece.layer,
                        .layerCount = 1,
                    },
                    .imageOffset = {0, 0, 0},
                    .imageExtent = {piece.width, piece.height, piece.slices},
                });
            }
            cmd.CopyImageToBuffer(*s.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, *download,
                                  regions);
            barrier(VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, previous_layout);
            const VkMemoryBarrier host{
                .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                .pNext = nullptr,
                .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
            };
            cmd.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0,
                                host, {}, {});
        });
    } catch (const vk::Exception& exception) {
        LOG_ERROR(Render_Vulkan, "[nvn] ReadTexels readback failed: {}", exception.what());
        finish(false);
        return;
    }
    if (s.pool_offset >= pool.size) {
        finish(false);
        return;
    }
    const u64 storage_size = (std::min)(s.layout.size, pool.size - s.pool_offset);
    VC::GuestMemory* memory = guest.load(std::memory_order_acquire);
    std::vector<u8> scratch;
    u8* storage_bytes = pool.host ? pool.host + s.pool_offset : nullptr;
    if (!storage_bytes) {
        scratch.resize(static_cast<size_t>(storage_size));
        if (!memory || !memory->Read(pool.address + s.pool_offset, scratch.data(), scratch.size())) {
            finish(false);
            return;
        }
        storage_bytes = scratch.data();
    }
    download.Invalidate();
    const std::span<const u8> mapped = download.Mapped();
    u32 rewritten_levels = 0;
    if (gpu_levels != 0) {
        const UploadPlan plan = PlanStorageUpload(s, storage_size);
        for (u32 levels = gpu_levels; levels != 0; levels &= levels - 1) {
            const u32 level = static_cast<u32>(std::countr_zero(levels));
            if (HashGuestLevel(s, plan, level, storage_bytes, storage_size) !=
                s.gpu_level_hashes[level]) {
                rewritten_levels |= u32{1} << level;
            }
        }
    }
    for (const Piece& piece : pieces) {
        if (gpu_levels != 0 && (rewritten_levels >> piece.level & 1) != 0) {
            continue;
        }
        const u64 linear_size = static_cast<u64>(piece.cols) * piece.rows * piece.slices * block.bytes;
        if (piece.guest_offset >= storage_size || piece.buffer_offset + linear_size > mapped.size()) {
            continue;
        }
        const std::span<const u8> source{mapped.data() + piece.buffer_offset,
                                         static_cast<size_t>(linear_size)};
        if (linear) {
            const u64 pitch = s.layout.layer_size / (std::max)(piece.height, 1u);
            const u64 row_bytes = static_cast<u64>(piece.cols) * block.bytes;
            for (u32 row = 0; row < piece.rows; ++row) {
                const u64 destination = piece.guest_offset + row * pitch;
                if (destination + row_bytes > storage_size) {
                    break;
                }
                std::memcpy(storage_bytes + destination, source.data() + row * row_bytes,
                            static_cast<size_t>(row_bytes));
            }
        } else {
            const u64 needed = Tegra::Texture::CalculateSize(true, block.bytes, piece.cols,
                                                             piece.rows, piece.slices,
                                                             piece.tile_h, piece.tile_d);
            const u64 available = storage_size - piece.guest_offset;
            std::vector<u8> padded;
            u8* target = storage_bytes + piece.guest_offset;
            if (available < needed) {
                padded.assign(static_cast<size_t>(needed), 0);
                std::memcpy(padded.data(), target, static_cast<size_t>(available));
                target = padded.data();
            }
            Tegra::Texture::SwizzleTexture(std::span<u8>{target, static_cast<size_t>(needed)},
                                           source, block.bytes, piece.cols, piece.rows,
                                           piece.slices, piece.tile_h, piece.tile_d, 0,
                                           !s.desc.maxwell_gob_layout);
            if (!padded.empty()) {
                std::memcpy(storage_bytes + piece.guest_offset, padded.data(),
                            static_cast<size_t>(available));
            }
        }
    }
    if (!scratch.empty() && memory &&
        !memory->Write(pool.address + s.pool_offset, scratch.data(), scratch.size())) {
        finish(false);
        return;
    }
    if (!pool.mirror_pages.empty()) {
        const u64 end = s.pool_offset + storage_size;
        for (u64 page = s.pool_offset / Pool::MIRROR_PAGE; page * Pool::MIRROR_PAGE < end; ++page) {
            Pool::MirrorPage& mirror_page = pool.mirror_pages[static_cast<size_t>(page)];
            pool.SetMirrorPageTrusted(static_cast<size_t>(page), false);
            mirror_page.checked = 0;
        }
    }
    if (gpu_levels != 0) {
        s.force_upload = true;
    }
    s.origin = StorageOrigin::Cpu;
    s.gpu_levels = 0;
    s.linear_writeback_seq = 0;
    s.guest_hash = HashGuestBytes(storage_bytes, storage_size);
    s.sample_hash = SampleGuestBytes(storage_bytes, storage_size, mario_kart_world);
    s.coherency_unhashed = false;
    s.cpu_trusted_gen = 0;
    s.page_hashes.clear();
    s.unchanged_checks = 0;
    s.next_check_tick = 0;
    s.next_full_tick = PollTick() + FULL_VERIFY_PRESENTS;
    stats.texels_flushed.fetch_add(1, std::memory_order_relaxed);
    finish(true);
}

}
