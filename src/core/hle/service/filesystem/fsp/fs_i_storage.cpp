// SPDX-FileCopyrightText: Copyright 2026 Eglantine Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2023 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <thread>

#include <openssl/evp.h>

#include "common/frame_stats.h"
#include "common/hex_util.h"
#include "core/core.h"
#include "core/det_mode.h"
#include "core/file_sys/errors.h"
#include "core/hle/kernel/k_process.h"
#include "core/hle/service/cmif_serialization.h"
#include "core/hle/service/filesystem/fsp/fs_i_storage.h"
#include "core/hle/service/filesystem/fsp/fs_read_timing.h"

namespace Service::FileSystem {

IStorage::IStorage(Core::System& system_, FileSys::VirtualFile backend_)
    : ServiceFramework{system_, "IStorage"}, backend(std::move(backend_)) {
    static const FunctionInfo functions[] = {
        {0, D<&IStorage::Read>, "Read"},
        {1, nullptr, "Write"},
        {2, nullptr, "Flush"},
        {3, nullptr, "SetSize"},
        {4, D<&IStorage::GetSize>, "GetSize"},
        {5, nullptr, "OperateRange"},
    };
    RegisterHandlers(functions);
}

Result IStorage::Read(
    OutBuffer<BufferAttr_HipcMapAlias | BufferAttr_HipcMapTransferAllowsNonSecure> out_bytes,
    s64 offset, s64 length) {
    LOG_DEBUG(Service_FS, "called, offset={:#x}, length={}", offset, length);

    R_UNLESS(length >= 0, FileSys::ResultInvalidSize);
    R_UNLESS(offset >= 0, FileSys::ResultInvalidOffset);

    const Common::FrameStats::Scope read_stall{Common::FrameStats::Cause::FileRead};
    static const s64 override_mbps = [] {
        const char* value = std::getenv("EDEN_NX2_FS_READ_MBPS");
        return value ? static_cast<s64>(std::strtoll(value, nullptr, 10)) : s64{-1};
    }();
    const Kernel::KProcess* const process = system.ApplicationProcess();
    const auto timing = StorageReadTiming::For(process && process->IsSwitch2(),
                                               process ? process->GetProgramId() : 0, override_mbps);
    if (timing.megabytes_per_second > 0) {
        const s64 requested = (std::min)(length, static_cast<s64>(out_bytes.size()));
        const auto delay = timing.Delay(requested);
        if (!Core::Det::ModeActive() ||
            !Core::Det::PaceCurrentReply(det_next_free_ns, delay.count())) {
            const auto now = std::chrono::steady_clock::now();
            if (now < next_read_tick) {
                std::this_thread::sleep_until(next_read_tick);
            }
            next_read_tick = std::chrono::steady_clock::now() + delay;
        }
    }

    const auto returned = backend->Read(out_bytes.data(), length, offset);
    static const s64 trace_size = [] {
        const char* value = std::getenv("EDEN_FS_TRACE_READ_SIZE");
        return value != nullptr ? std::strtoll(value, nullptr, 10) : s64{0};
    }();
    if (trace_size > 0) {
        if (returned != static_cast<u64>(length)) {
            static std::atomic<u32> short_reads{};
            if (short_reads.fetch_add(1, std::memory_order_relaxed) < 64) {
                LOG_INFO(Service_FS,
                         "IStorage short read: offset={:#x} requested={} returned={} buffer={} storage={}",
                         offset, length, returned, out_bytes.size(), backend->GetSize());
            }
        }
        if (length == trace_size) {
            static std::atomic<u32> matching_reads{};
            if (matching_reads.fetch_add(1, std::memory_order_relaxed) < 128) {
                std::array<u8, 32> digest{};
                unsigned int digest_size = 0;
                const auto bytes = std::min(returned, out_bytes.size());
                const bool hashed = EVP_Digest(out_bytes.data(), bytes, digest.data(), &digest_size,
                                               EVP_sha256(), nullptr) == 1;
                LOG_INFO(Service_FS,
                         "IStorage read trace: offset={:#x} requested={} returned={} buffer={} storage={} sha256={}",
                         offset, length, returned, out_bytes.size(), backend->GetSize(),
                         hashed ? Common::HexToString(digest, false) : "unavailable");
            }
        }
    }

    R_SUCCEED();
}

Result IStorage::GetSize(Out<u64> out_size) {
    *out_size = backend->GetSize();

    LOG_DEBUG(Service_FS, "called, size={}", *out_size);

    R_SUCCEED();
}

}
