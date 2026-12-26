// SPDX-FileCopyrightText: Copyright 2026 Vortex727 (FUKKO)
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <cstring>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <vector>

#include <fmt/format.h>

#include "common/boot_counter.h"
#include "common/frame_stats.h"
#include "common/game_presets.h"
#include "common/host_memory.h"
#include "common/logging.h"
#include "common/settings.h"
#include "common/thread_worker.h"
#include "core/core.h"
#include "core/core_timing.h"
#include "core/det_mode.h"
#include "core/device_memory.h"
#include "core/hle/kernel/k_hardware_timer.h"
#include "core/hle/kernel/k_scheduler.h"
#include "core/hle/kernel/k_scoped_scheduler_lock_and_sleep.h"
#include "core/hle/kernel/k_process.h"
#include "core/hle/kernel/k_thread.h"
#include "core/hle/kernel/k_thread_queue.h"
#include "core/hle/kernel/kernel.h"
#include "core/hle/nvn/bridge.h"
#include "core/hle/nvn/function_table.h"
#include "core/hle/nvn/hle_runtime.h"
#include "core/savestate/enabled.h"
#include "core/memory.h"
#include "core/memory/page_tracker.h"
#include "video_core/gpu.h"
#include "video_core/nvn/sink.h"
#include "video_core/nvn/timestamp_mode.h"
#include "video_core/renderer_base.h"

namespace Core::NvnHle::Hle {

namespace {

class NvnWaitQueue final : public Kernel::KThreadQueue {
public:
    explicit NvnWaitQueue(Kernel::KernelCore& kernel) : KThreadQueue(kernel) {}
};

bool DiagnosticEnabled(const char* name) {
    const char* value = std::getenv(name);
    return value != nullptr && *value != '\0' && std::strcmp(value, "0") != 0;
}

bool GpuProfileOn() {
    static const bool on = DiagnosticEnabled("EDEN_NX2_NVN_GPU_PROFILE");
    return on;
}

bool TimelineOn() {
    static const bool on = DiagnosticEnabled("EDEN_NX2_NVN_TIMELINE");
    return on;
}

}

class Runtime::ProcessMemory final : public VideoCommon::Nvn::GuestMemory {
public:
    ProcessMemory(Kernel::KernelCore& kernel_, Kernel::KProcess& process_,
                  Common::HostMemory& host_memory_, const std::atomic<bool>& stopped_)
        : kernel{kernel_}, process{process_}, memory{process_.GetMemory()},
          host_memory{host_memory_}, stopped{stopped_} {
        process.Open(kernel);
    }

    ~ProcessMemory() override {
        if (cold_worker) {
            cold_worker->ClearRequests();
            cold_worker.reset();
        }
        process.Close(kernel);
    }

    bool Read(u64 va, void* dst, size_t size) override {
        return !stopped.load(std::memory_order_relaxed) && memory.ReadBlockUnsafe(va, dst, size);
    }
    bool Write(u64 va, const void* src, size_t size) override {
        return !stopped.load(std::memory_order_relaxed) &&
               memory.WriteBlockUntracked(va, src, size);
    }
    u8* Pointer(u64 va) override {
        return stopped.load(std::memory_order_relaxed) ? nullptr : memory.GetPointerSilent(va);
    }
    Common::HostMemory* HostMemoryBacking() override {
        return &host_memory;
    }

    bool TryReadNormalPage(u64 va, void* dst, size_t size) override {
        return !stopped.load(std::memory_order_acquire) &&
               memory.TryReadNormalPage(va, dst, size);
    }

    u64 Track(u64 va, u64 size) override {
        return stopped.load(std::memory_order_relaxed) ? 0
                                                       : memory.PageTracker().Register(va, size, false);
    }
    void Untrack(u64 id) override {
        memory.PageTracker().Unregister(id);
    }
    void Arm(u64 id, u64 va, u64 size) override {
        memory.PageTracker().Arm(id, va, size);
    }
    void TakeWritten(u64 id, u64 va, u64 size, std::vector<std::pair<u64, u64>>& runs) override {
        memory.PageTracker().CollectDirty(id, va, size, runs);
    }
    void PeekWritten(u64 id, u64 va, u64 size, std::vector<std::pair<u64, u64>>& runs) override {
        memory.PageTracker().PeekDirty(id, va, size, runs);
    }
    bool SupportsDisarmWritten() const override {
        return true;
    }
    void DisarmWritten(u64 id, u64 va, u64 size, std::vector<std::pair<u64, u64>>& runs) override {
        memory.PageTracker().CollectDirtyAndDisarm(id, va, size, runs);
    }
    bool AnyWritten(u64 id, u64 va, u64 size) override {
        return memory.PageTracker().AnyDirty(id, va, size);
    }
    std::shared_ptr<const std::atomic<u64>> WriteEpoch(u64 id) override {
        return memory.PageTracker().WriteEpoch(id);
    }
    bool WatchWriteMask(u64 id, std::shared_ptr<std::atomic<u64>> mask, u64 bit) override {
        return memory.PageTracker().WatchWriteMask(id, std::move(mask), bit);
    }
    bool SupportsAccessTraps() const override {
        return true;
    }
    void SetAccessCallback(u64 id, std::function<void(u64 va, u64 size)> callback) override {
        memory.PageTracker().SetAccessCallback(id, std::move(callback));
    }
    void ArmAccessTrap(u64 id, u64 va, u64 size) override {
        memory.PageTracker().ArmAccessTrap(id, va, size);
    }
    void DisarmAccessTrap(u64 id, u64 va, u64 size) override {
        memory.PageTracker().DisarmAccessTrap(id, va, size);
    }

    void HintCold(u64 va, u64 size) override {
        constexpr u64 kPageSize = 4096;
        const auto mode = Common::ColdHintModeInEffect();
        if (size < kPageSize || stopped.load(std::memory_order_acquire) ||
            mode == Settings::ColdHintMode::Off) {
            return;
        }
#ifdef _WIN32
        if (mode != Settings::ColdHintMode::Always && !Common::MemoryIsLow()) {
            return;
        }
#endif
        const u8* const backing_base = host_memory.BackingBasePointer();
        const size_t backing_size = host_memory.BackingSize();
        if (!backing_base || backing_size < kPageSize) {
            return;
        }
        if (va > (std::numeric_limits<u64>::max)() - (kPageSize - 1)) {
            return;
        }
        const u64 va_end = (size <= (std::numeric_limits<u64>::max)() - va)
                               ? (va + size)
                               : (std::numeric_limits<u64>::max)();
        const u64 start = (va + kPageSize - 1) & ~(kPageSize - 1);
        const u64 end = va_end & ~(kPageSize - 1);
        if (end <= start) {
            return;
        }

        struct PhysicalRun {
            size_t offset;
            size_t length;
        };
        std::vector<PhysicalRun> runs;
        const uintptr_t base_addr = reinterpret_cast<uintptr_t>(backing_base);
        for (u64 cur = start; cur < end; cur += kPageSize) {
            if (stopped.load(std::memory_order_relaxed)) {
                return;
            }
            const u8* const ptr = memory.GetPointerSilent(cur);
            if (!ptr) {
                continue;
            }
            const uintptr_t ptr_addr = reinterpret_cast<uintptr_t>(ptr);
            if (ptr_addr < base_addr) {
                continue;
            }
            const size_t phys_off = static_cast<size_t>(ptr_addr - base_addr);
            if (phys_off >= backing_size || backing_size - phys_off < kPageSize) {
                continue;
            }
            if (!runs.empty() && runs.back().offset + runs.back().length == phys_off) {
                runs.back().length += kPageSize;
            } else {
                runs.push_back({phys_off, kPageSize});
            }
        }
        if (runs.empty()) {
            return;
        }

        const u32 prev = pending_cold_jobs.fetch_add(1, std::memory_order_relaxed);
        if (prev >= 128) {
            pending_cold_jobs.fetch_sub(1, std::memory_order_relaxed);
            return;
        }
        struct JobGuard {
            std::atomic<u32>& count;
            ~JobGuard() {
                count.fetch_sub(1, std::memory_order_relaxed);
            }
        };
        EnsureColdWorker().QueueWork(
            [this, runs = std::move(runs)]() mutable {
                JobGuard guard{pending_cold_jobs};
                for (const PhysicalRun& run : runs) {
                    if (stopped.load(std::memory_order_acquire)) {
                        return;
                    }
                    host_memory.HintCold(run.offset, run.length, std::nullopt);
                }
            });
    }

private:
    Common::ThreadWorker& EnsureColdWorker() {
        std::call_once(cold_worker_once, [this] {
            cold_worker.reset(
                new Common::ThreadWorker(1, "NvnColdHint", {}, Common::ThreadPlacement::Background));
        });
        return *cold_worker;
    }

    Kernel::KernelCore& kernel;
    Kernel::KProcess& process;
    Core::Memory::Memory& memory;
    Common::HostMemory& host_memory;
    const std::atomic<bool>& stopped;
    std::atomic<u32> pending_cold_jobs{0};
    std::once_flag cold_worker_once;
    std::unique_ptr<Common::ThreadWorker> cold_worker;
};

Call::Call(Runtime& runtime_, Core::System* system_, Kernel::Svc::ThreadContext& ctx_,
           VideoCommon::Nvn::GuestMemory& memory, VideoCommon::Nvn::Recorder& recorder)
    : runtime{runtime_}, system{system_}, ctx{ctx_}, mem{memory}, rec{recorder}, args{ctx_, memory},
      ret{ctx_, memory} {}

bool Call::Zero(u64 va, size_t size) {
    static constexpr std::array<u8, 256> zeros{};
    while (size != 0) {
        const size_t chunk = std::min(size, zeros.size());
        if (!mem.Write(va, zeros.data(), chunk)) {
            return false;
        }
        va += chunk;
        size -= chunk;
    }
    return true;
}

std::string Call::ReadString(u64 va, size_t max_length) {
    std::string text;
    for (size_t i = 0; i < max_length; ++i) {
        char c{};
        if (!mem.Read(va + i, &c, 1) || c == '\0') {
            break;
        }
        text.push_back(c);
    }
    return text;
}

u64 Call::CallNvn(std::string_view name, std::initializer_list<u64> int_args) {
    const Handler handler = Registry::Find(name);
    if (handler == nullptr) {
        return 0;
    }
    Kernel::Svc::ThreadContext nested_ctx = ctx;
    size_t index = 0;
    for (const u64 arg : int_args) {
        nested_ctx.r[index++] = arg;
    }
    Call nested{runtime, system, nested_ctx, mem, rec};
    handler(nested);
    return nested_ctx.r[0];
}

bool Call::WaitUntil(const std::function<bool()>& ready, std::chrono::nanoseconds timeout,
                     std::source_location where) {
    return runtime.WaitUntil(system, ready, timeout, where);
}

Runtime::Runtime() = default;

Runtime::~Runtime() {
    if (gate) {
        gate->Abandon();
    }
}

Runtime& Runtime::Instance() {
    static Runtime instance;
    return instance;
}

bool Runtime::Start(VideoCommon::Nvn::Sink& target,
                    std::unique_ptr<VideoCommon::Nvn::GuestMemory> guest_memory,
                    Kernel::KernelCore* kernel_) {
    if (recorder != nullptr || guest_memory == nullptr) {
        return false;
    }
    kernel = kernel_;
    memory = std::move(guest_memory);
    gate = std::make_unique<VideoCommon::Nvn::SinkGate>(target);
    recorder = std::make_unique<VideoCommon::Nvn::Recorder>(*memory, *gate);
    recorder->SetCompletionObserver([this](u64 seq) { WakeWaiters(seq); });
    recorder->SetQueueFinishObserver([this](u64 seq) { WakeQueueFinish(seq); });
    heartbeat = std::jthread{[this](std::stop_token token) { HeartbeatLoop(token); }};
    return true;
}

bool Runtime::EnsureRecorder(Core::System& system) {
    if (created.load(std::memory_order_acquire)) {
        return recorder != nullptr;
    }
    std::scoped_lock lock{create_mutex};
    if (created.load(std::memory_order_relaxed)) {
        return recorder != nullptr;
    }
    VideoCommon::Nvn::Sink* const sink = system.Renderer().NvnSink();
    if (sink == nullptr) {
        LOG_ERROR(Core, "[nvn] HLE call without a replay sink; nothing is recorded");
        created.store(true, std::memory_order_release);
        return false;
    }
    sink->SetTitleId(system.GetApplicationProcessProgramID(), system.GetApplicationProcessBuildID());
    if (!Start(*sink,
               std::make_unique<ProcessMemory>(system.Kernel(), *system.ApplicationProcess(),
                                               system.DeviceMemory().buffer, stopped),
               &system.Kernel())) {
        created.store(true, std::memory_order_release);
        return false;
    }
    gate->SetFailureCallback(
        [this, &system](std::string reason) { OnSinkFailure(system, std::move(reason)); });
    recorder->SetBindingQueues(Bridge::Instance().BindingQueues());
    recorder->SetCommandListBatching(true);
    LOG_INFO(Core, "[nvn] batching command-list copies at submit");
    {
        using VideoCommon::Nvn::UniformSnapshotMode;
        const char* const value = std::getenv("EDEN_NX2_NVN_UBO_SNAPSHOT");
        const bool forced = value != nullptr && *value != '\0';
        const u64 title = system.GetApplicationProcessProgramID();
        const char* default_reason = "default";
        UniformSnapshotMode mode = UniformSnapshotMode::Off;
        if (forced) {
            mode = std::strcmp(value, "0") == 0   ? UniformSnapshotMode::Off
                   : std::strcmp(value, "2") == 0 ? UniformSnapshotMode::CpuOnly
                                                  : UniformSnapshotMode::Strict;
        } else if (title == Settings::OcarinaOfTimeProgramId) {
            mode = UniformSnapshotMode::Strict;
            default_reason = "Ocarina of Time";
        } else if (title == Settings::MarioKartWorldProgramId) {
            mode = UniformSnapshotMode::Strict;
            default_reason = "Mario Kart World";
        }
        recorder->SetUniformSnapshot(mode);
        LOG_INFO(Core, "[nvn] uniform snapshot at submit: {} ({})",
                 mode == UniformSnapshotMode::Strict    ? "on, strict"
                 : mode == UniformSnapshotMode::CpuOnly ? "on, CPU-written test only"
                                                        : "off",
                 forced ? fmt::format("EDEN_NX2_NVN_UBO_SNAPSHOT={}", value)
                        : default_reason);
    }
    {
        const char* const value = std::getenv("EDEN_NX2_NVN_SYNTH_LIST_MIB");
        const u64 mib = value != nullptr ? std::strtoull(value, nullptr, 10) : 0;
        synth_list_cap_mib.store(mib);
        if (mib != 0) {
            recorder->SetSyntheticListCap(mib << 20);
            LOG_INFO(Core,
                     "[nvn] synthetic command lists: byte cap {} MiB (EDEN_NX2_NVN_SYNTH_LIST_MIB), "
                     "least recently used ones idle for {} presents and called by no list are "
                     "dropped",
                     mib, VideoCommon::Nvn::DEFAULT_SYNTHETIC_LIST_IDLE_PRESENTS);
        }
    }
    VideoCommon::Nvn::SetLegacyTickSource([&system] { return system.GPU().GetTicks(); });
    VideoCommon::Nvn::SetGuestClockSource(
        [&system] { return static_cast<u64>(system.CoreTiming().GetGlobalTimeNs().count()); });
    Bridge::Instance().SetUnsupportedProvider([this] {
        std::vector<Bridge::UnsupportedRow> rows;
        for (UnsupportedRow& row : UnsupportedRows()) {
            rows.push_back({std::move(row.where), std::move(row.reason), row.count});
        }
        return rows;
    });
    created.store(true, std::memory_order_release);
    LOG_INFO(Core, "[nvn] recorder created");
    return true;
}

void Runtime::OnSinkFailure(Core::System& system, std::string reason) {
    if (failed.exchange(true, std::memory_order_acq_rel)) {
        return;
    }
    LOG_CRITICAL(Core,
                 "[nvn] the host GPU failed ({}): the game's graphics work can no longer run; "
                 "stopping the emulation",
                 reason);
    system.Exit();
}

VideoCommon::Nvn::Recorder* Runtime::ReadyScalarRecorder(Core::System& system) {
    if (!created.load(std::memory_order_acquire) || IsStopped() || HasFailed() ||
        kernel != &system.Kernel()) {
        return nullptr;
    }
    return recorder.get();
}

void Runtime::Dispatch(Core::System& system, Kernel::Svc::ThreadContext& ctx, Handler handler,
                       bool observer) {
    if (stopped.load(std::memory_order_acquire) || !EnsureRecorder(system)) {
        if (!observer) {
            ctx.r[0] = 0;
            ctx.v[0] = {0, 0};
        }
        return;
    }
    if (Core::Det::ModeActive()) {
        VideoCommon::Nvn::SetDeterministicReportBase(
            static_cast<u64>(system.CoreTiming().GetGlobalTimeNs().count()));
    }
    Call call{*this, &system, ctx, *memory, *recorder};
    const bool count_call = Core::SaveState::Enabled();
    if (count_call) {
        calls_in_progress.fetch_add(1, std::memory_order_acq_rel);
    }
    handler(call);
    if (count_call) {
        calls_in_progress.fetch_sub(1, std::memory_order_acq_rel);
    }
    if (Core::Det::ModeActive()) {
        PublishSubmittedWork(system);
    }
}

void Runtime::PublishSubmittedWork(Core::System& system) {
    const u64 last = recorder->LastSeq();
    if (last == 0 || recorder->PublishedSeq() >= last ||
        publish_wait_abandoned.load(std::memory_order_acquire)) {
        return;
    }
    constexpr auto slice = std::chrono::milliseconds{100};
    constexpr auto report_every = std::chrono::seconds{5};
    const std::chrono::nanoseconds limit = Core::Det::StallTimeout();
    const std::chrono::nanoseconds paused_limit =
        std::min(limit, std::chrono::nanoseconds{std::chrono::seconds{5}});
    const auto start = std::chrono::steady_clock::now();
    auto next_report = start + report_every;
    while (!recorder->WaitPublished(last, slice)) {
        if (IsStopped() || HasFailed() || system.IsStopRequested() || system.IsShuttingDown()) {
            return;
        }
        const auto now = std::chrono::steady_clock::now();
        const auto waited = now - start;
        const bool pausing = system.CoreTiming().IsPaused();
        if (waited >= limit || (pausing && waited >= paused_limit)) {
            publish_wait_abandoned.store(true, std::memory_order_release);
            Core::Det::NoteBoundaryStall();
            LOG_ERROR(Core,
                      "[nvn] deterministic mode: the host GPU has not finished submission {} "
                      "({} published) after {} ms{}; NVN calls no longer wait for the GPU, so "
                      "the run is no longer reproducible from here",
                      last, recorder->PublishedSeq(),
                      std::chrono::duration_cast<std::chrono::milliseconds>(waited).count(),
                      pausing ? " and emulation is pausing" : "");
            return;
        }
        if (now >= next_report) {
            next_report += report_every;
            LOG_WARNING(Core,
                        "[nvn] deterministic mode: still waiting for the host GPU to finish "
                        "submission {} ({} published)",
                        last, recorder->PublishedSeq());
        }
    }
}

void Runtime::Run(Kernel::Svc::ThreadContext& ctx, VideoCommon::Nvn::GuestMemory& memory_,
                  VideoCommon::Nvn::Recorder& recorder_, Handler handler) {
    Call call{*this, nullptr, ctx, memory_, recorder_};
    handler(call);
}

void Runtime::RunWithCallForSaveState(Core::System& system, const std::function<void(Call&)>& fn) {
    if (recorder == nullptr || memory == nullptr) {
        return;
    }
    Kernel::Svc::ThreadContext ctx{};
    Call call{*this, &system, ctx, *memory, *recorder};
    fn(call);
}

std::unique_lock<std::mutex> Runtime::PauseHeartbeatForSaveState() {
    return std::unique_lock<std::mutex>{heartbeat_mutex};
}

void Runtime::Shutdown() {
    if (stopped.exchange(true, std::memory_order_acq_rel)) {
        return;
    }
    VideoCommon::Nvn::SetLegacyTickSource({});
    VideoCommon::Nvn::SetGuestClockSource({});
    Bridge::Instance().SetUnsupportedProvider({});
    if (recorder) {
        recorder->SetCompletionObserver({});
        recorder->SetQueueFinishObserver({});
        recorder->FlushDestroys();
        const VideoCommon::Nvn::RecorderStats stats = recorder->Stats();
        LOG_INFO(Core,
                 "[nvn] recorder: submissions={} presents={} lists={} records={} dropped={} "
                 "tag_mismatch={} stale_serial={} callbacks_skipped={} bad_argument={}",
                 stats.submissions, stats.presents, stats.lists_submitted, stats.records_recorded,
                 stats.records_dropped, stats.tag_mismatch, stats.stale_serial,
                 stats.callbacks_skipped, stats.bad_argument);
    }
    if (heartbeat.joinable()) {
        heartbeat.request_stop();
        heartbeat.join();
    }
    WakeWaiters();
    if (gate) {
        gate->Detach();
    }
}

void Runtime::Release() {
    Shutdown();
    std::scoped_lock lock{create_mutex};
    recorder.reset();
    gate.reset();
    memory.reset();
    kernel = nullptr;
    ClearPoolTable();
    ClearTextureBindings();
}

void Runtime::HeartbeatLoop(std::stop_token token) {
    u64 last_presents = ~0ull;
    const char* const memory_log_value = std::getenv("EDEN_NX2_NVN_MEMORY_LOG");
    const bool memory_log = memory_log_value == nullptr || std::strcmp(memory_log_value, "0") != 0;
    const bool report_holders = DiagnosticEnabled("EDEN_NX2_NVN_MEMORY_LOG") ||
                                DiagnosticEnabled("EDEN_NX2_NVN_STORAGE_CENSUS");
    std::map<std::string, std::pair<u64, u64>> last_waits;
    std::map<std::string, u64> last_calls;
    while (!token.stop_requested()) {
        for (int i = 0; i < 100 && !token.stop_requested(); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds{100});
        }
        if (token.stop_requested() || recorder == nullptr) {
            break;
        }
        std::unique_lock heartbeat_lock{heartbeat_mutex, std::try_to_lock};
        if (!heartbeat_lock.owns_lock()) {
            continue;
        }
        const VideoCommon::Nvn::RecorderStats s = recorder->Stats();
        u64 replay_ops_unsupported = 0;
        u64 replay_waits_unsatisfied = 0;
        if (gate != nullptr) {
            std::vector<VideoCommon::Nvn::SinkStat> stats;
            gate->CollectStats(stats);
            for (const auto& stat : stats) {
                if (stat.reason == "ops_unsupported") {
                    replay_ops_unsupported = stat.count;
                } else if (stat.reason == "waits_unsatisfied") {
                    replay_waits_unsatisfied = stat.count;
                }
            }
        }
        LOG_INFO(Core,
                 "[nvn] status: presents={}{} seq last={} completed={} submissions={} lists={} "
                 "dropped={} bad_argument={} tag_mismatch={} waits_unsatisfied={} waiters={} "
                 "waits={} wait_ms={} timeouts={} replay_ops_unsupported={}",
                 presents.load(), presents.load() == last_presents ? " (no progress)" : "",
                 recorder->LastSeq(), recorder->CompletedSeq(), s.submissions, s.lists_submitted,
                 s.records_dropped, s.bad_argument, s.tag_mismatch, replay_waits_unsatisfied,
                 waiter_count.load(), blocking_waits.load(), blocking_wait_ns.load() / 1'000'000,
                 wait_timeouts.load(), replay_ops_unsupported);
        if (GpuProfileOn()) {
            std::string line;
            std::scoped_lock lock{wait_by_mutex};
            for (const auto& [name, now] : wait_by_function) {
                auto& before = last_waits[name];
                if (now.first != before.first) {
                    line += fmt::format(" {}: {} waits {:.1f} ms;", name, now.first - before.first,
                                        static_cast<double>(now.second - before.second) / 1e6);
                }
                before = now;
            }
            LOG_INFO(Core, "[nvn] gpuprof guest waits since last status:{}", line);
            const u64 n = sync_wait_n.exchange(0);
            const u64 after = sync_after_fence_sum.exchange(0);
            const u64 behind = sync_behind_sum.exchange(0);
            if (n != 0) {
                LOG_INFO(Core,
                         "[nvn] gpuprof SyncWait: {} blocking waits; on average {:.2f} submissions "
                         "were already submitted after the waited fence, {:.2f} submissions up to "
                         "the fence were still to complete",
                         n, static_cast<double>(after) / static_cast<double>(n),
                         static_cast<double>(behind) / static_cast<double>(n));
            }
        }
        {
            std::string slots;
            std::scoped_lock window_lock{window_mutex};
            for (const auto& [va, state] : windows) {
                slots += fmt::format(" window {:#x}: acquired_mask={:#x}/{} presents={}", va,
                                     state.acquired_mask, state.count, state.presents);
            }
            LOG_INFO(Core, "[nvn] windows:{}", slots);
        }
        if (Bridge::Instance().GetConfig().thread_dump && kernel != nullptr) {
            std::string calls;
            for (const auto& row : Bridge::Instance().CensusRows()) {
                const u64 before = last_calls[row.name];
                last_calls[row.name] = row.calls;
                if (row.calls != before) {
                    calls += fmt::format(" {}={}", row.name, row.calls - before);
                }
            }
            LOG_INFO(Core, "[nvn] calls since last status:{}", calls);
        }
        if (gate != nullptr) {
            LOG_INFO(Core, "[nvn] {}", gate->DescribeState());
        }
        if (memory_log) {
            std::string detail;
            if (report_holders) {
                const auto holders = recorder->PublishTextureHolders();
                detail = fmt::format("finalized textures alive for synthetic lists {}, guest lists "
                                     "{}, retiring {}; re-initialised textures alive {} ",
                                     holders.synthetic_lists, holders.guest_lists, holders.retiring,
                                     holders.reinitialized);
            }
            LOG_INFO(Core,
                     "[nvn] memory: synthetic lists {} ({} MiB, cap {}, dropped by cap {} by "
                     "count {}); {}(reinitialized_objects {}); {}",
                     s.synthetic_lists, s.synthetic_list_bytes >> 20,
                     synth_list_cap_mib.load() != 0
                         ? fmt::format("{} MiB", synth_list_cap_mib.load())
                         : std::string{"none"},
                     s.synthetic_cap_evictions, s.synthetic_evictions, detail,
                     s.reinitialized_objects, gate != nullptr ? gate->DescribeMemory() : "");
        }
        last_presents = presents.load();
    }
}

void Runtime::ResetForNewProcess() {
    if (!stopped.load(std::memory_order_acquire)) {
        return;
    }
    std::scoped_lock lock{create_mutex};
    recorder.reset();
    gate.reset();
    memory.reset();
    kernel = nullptr;
    ClearPoolTable();
    ClearTextureBindings();
    created.store(false, std::memory_order_release);
    failed.store(false, std::memory_order_release);
    publish_wait_abandoned.store(false, std::memory_order_release);
    Common::BootCounter::ResetAll();
    {
        std::scoped_lock window_lock{window_mutex};
        windows.clear();
    }
    guest_request_producer = 0;
    next_debug_domain_id = 1;
    device.window_origin_mode = 0;
    device.depth_mode = 0;
    device.flags = 0;
    nv_initialized = false;
    nv_pool_size = 0;
    presents = 0;
    blocking_waits = 0;
    blocking_wait_ns = 0;
    acquire_wait_ns = 0;
    sync_wait_ns = 0;
    wait_timeouts = 0;
    sync_wait_n = 0;
    sync_after_fence_sum = 0;
    sync_behind_sum = 0;
    {
        std::scoped_lock wait_lock{wait_by_mutex};
        wait_by_function.clear();
    }
    waiter_count = 0;
    waiters.clear();
    calls_in_progress = 0;
    stopped.store(false, std::memory_order_release);
}

void Runtime::WakeWaiters(u64 completed) {
    if (kernel == nullptr || waiter_count.load(std::memory_order_seq_cst) == 0) {
        return;
    }
    Kernel::KScopedSchedulerLock lock{*kernel};
    std::erase_if(waiters, [&](const Waiter& waiter) {
        if (waiter.fence_seq > completed) {
            return false;
        }
        waiter.thread->EndWait(*kernel, ResultSuccess);
        return true;
    });
}

void Runtime::WakeQueueFinish(u64 seq) {
    if (kernel == nullptr || waiter_count.load(std::memory_order_seq_cst) == 0) {
        return;
    }
    Kernel::KScopedSchedulerLock lock{*kernel};
    std::erase_if(waiters, [&](const Waiter& waiter) {
        if (waiter.queue_finish_seq != seq) {
            return false;
        }
        waiter.thread->EndWait(*kernel, ResultSuccess);
        return true;
    });
}

bool Runtime::GpuProfileEnabled() {
    return GpuProfileOn();
}

bool Runtime::TimelineEnabled() {
    return TimelineOn();
}

void Runtime::TimelineNote(const char* event, u64 seq, std::string_view detail) {
    const auto us = std::chrono::duration_cast<std::chrono::microseconds>(
                        std::chrono::steady_clock::now().time_since_epoch())
                        .count();
    LOG_INFO(Core, "[nvn] tl {} {} {} {}", us, event, seq, detail);
}

void Runtime::NoteSyncWait(u64 fence, u64 last, u64 completed, std::chrono::nanoseconds waited) {
    sync_wait_n.fetch_add(1, std::memory_order_relaxed);
    sync_after_fence_sum.fetch_add(last > fence ? last - fence : 0, std::memory_order_relaxed);
    sync_behind_sum.fetch_add(fence > completed ? fence - completed : 0, std::memory_order_relaxed);
    if (const u64 present = presents.load(std::memory_order_relaxed); present % 200 == 99) {
        LOG_INFO(Core,
                 "[nvn] gpuprof SyncWait during frame {}: waited {:.2f} ms for fence seq {} (newest "
                 "submitted {}, completed {})",
                 present + 1, static_cast<double>(waited.count()) / 1e6, fence, last, completed);
    }
}

bool Runtime::WaitUntil(Core::System* system, const std::function<bool()>& ready,
                        std::chrono::nanoseconds timeout, const std::source_location& where,
                        u64 queue_finish_seq, u64 fence_seq) {
    if (wait_hook) {
        return wait_hook(ready, timeout);
    }
    if (system == nullptr || kernel == nullptr) {
        const auto deadline = std::chrono::steady_clock::now() + timeout;
        while (!ready()) {
            if (timeout.count() >= 0 && std::chrono::steady_clock::now() >= deadline) {
                return false;
            }
            std::this_thread::sleep_for(std::chrono::microseconds{100});
        }
        return true;
    }
    const auto begin = std::chrono::steady_clock::now();
    Kernel::KernelCore& kernel_ref = *kernel;
    Kernel::KThread* const thread = Kernel::GetCurrentThreadPointer(kernel_ref);
    const bool infinite = timeout.count() < 0;
    s64 deadline_tick = 0;
    if (!infinite) {
        const s64 now_tick = kernel_ref.HardwareTimer().GetTick();
        const s64 offset = std::max<s64>(timeout.count(), 1);
        deadline_tick = now_tick > std::numeric_limits<s64>::max() - offset - 2
                            ? std::numeric_limits<s64>::max()
                            : now_tick + offset + 2;
    }
    bool satisfied = false;
    constexpr s64 SliceTicks = 2'000'000'000;
    int reports = 0;
    while (true) {
        if (ready()) {
            satisfied = true;
            break;
        }
        if (infinite && std::chrono::steady_clock::now() - begin > std::chrono::seconds{5 * (reports + 1)}) {
            ++reports;
            const VideoCommon::Nvn::Recorder* rec = recorder.get();
            LOG_WARNING(Core, "[nvn] {} has waited {} s (last seq {}, completed {})",
                        where.function_name(), 5 * reports, rec ? rec->LastSeq() : 0,
                        rec ? rec->CompletedSeq() : 0);
        }
        if (stopped.load(std::memory_order_acquire)) {
            break;
        }
        if (!infinite && kernel_ref.HardwareTimer().GetTick() >= deadline_tick) {
            break;
        }
        NvnWaitQueue queue{kernel_ref};
        {
            Kernel::KHardwareTimer* timer{};
            Kernel::KScopedSchedulerLockAndSleep sleep{
                kernel_ref, &timer, thread,
                infinite ? kernel_ref.HardwareTimer().GetTick() + SliceTicks : deadline_tick};
            if (thread->IsTerminationRequested()) {
                sleep.CancelSleep();
                break;
            }
            waiter_count.fetch_add(1, std::memory_order_seq_cst);
            const bool ready_now = ready();
            if (ready_now || stopped.load(std::memory_order_acquire)) {
                waiter_count.fetch_sub(1, std::memory_order_seq_cst);
                sleep.CancelSleep();
                satisfied = ready_now;
                break;
            }
            waiters.push_back({thread, queue_finish_seq, fence_seq});
            queue.SetHardwareTimer(timer);
            thread->BeginWait(kernel_ref, std::addressof(queue));
            thread->SetWaitReasonForDebugging(Kernel::ThreadWaitReasonForDebugging::Sleep);
        }
        {
            Kernel::KScopedSchedulerLock lock{kernel_ref};
            if (const auto it = std::ranges::find(waiters, thread, &Waiter::thread); it != waiters.end()) {
                waiters.erase(it);
            }
            waiter_count.fetch_sub(1, std::memory_order_seq_cst);
        }
    }
    Common::FrameStats::AddStall(
        std::strstr(where.function_name(), "AcquireTexture") != nullptr
            ? Common::FrameStats::Cause::GuestAcquireWait
            : Common::FrameStats::Cause::GuestSyncWait,
        static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                             std::chrono::steady_clock::now() - begin)
                             .count()));
    blocking_waits.fetch_add(1, std::memory_order_relaxed);
    blocking_wait_ns.fetch_add(
        static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                             std::chrono::steady_clock::now() - begin)
                             .count()),
        std::memory_order_relaxed);
    (std::strstr(where.function_name(), "AcquireTexture") != nullptr ? acquire_wait_ns : sync_wait_ns)
        .fetch_add(static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                        std::chrono::steady_clock::now() - begin)
                                        .count()),
                   std::memory_order_relaxed);
    if (GpuProfileOn()) {
        std::scoped_lock lock{wait_by_mutex};
        auto& row = wait_by_function[where.function_name()];
        ++row.first;
        row.second += static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                           std::chrono::steady_clock::now() - begin)
                                           .count());
    }
    if (!satisfied) {
        wait_timeouts.fetch_add(1, std::memory_order_relaxed);
    }
    return satisfied;
}

std::vector<UnsupportedRow> Runtime::UnsupportedRows() {
    std::vector<UnsupportedRow> rows;
    if (recorder) {
        const VideoCommon::Nvn::RecorderStats s = recorder->Stats();
        const auto add = [&rows](const char* reason, u64 count) {
            rows.push_back({"recorder", reason, count});
        };
        add("tag_mismatch", s.tag_mismatch);
        add("stale_serial", s.stale_serial);
        add("bad_guest_read", s.bad_guest_read);
        add("bad_guest_write", s.bad_guest_write);
        add("bad_argument", s.bad_argument);
        add("callbacks_skipped", s.callbacks_skipped);
        add("unknown_call_handle", s.unknown_call_handle);
        add("call_depth_exceeded", s.call_depth_exceeded);
        add("deferred_read_failed", s.deferred_read_failed);
        add("program_code_unavailable", s.program_code_unavailable);
        add("stage_fallback", s.stage_fallback);
        add("reinitialized_objects", s.reinitialized_objects);
        add("records_dropped", s.records_dropped);
    }
    if (gate != nullptr) {
        std::vector<VideoCommon::Nvn::SinkStat> stats;
        gate->CollectStats(stats);
        for (auto& stat : stats) {
            rows.push_back({"replay", std::move(stat.reason), stat.count});
        }
    }
    return rows;
}

void Registry::Dispatch(Core::System& system, Kernel::Svc::ThreadContext& ctx, Handler handler,
                        bool observer) {
    Runtime::Instance().Dispatch(system, ctx, handler, observer);
}

namespace {
std::mutex process_handlers_mutex;
std::map<std::string, Handler, std::less<>> process_handlers;

void PublishHandler(std::string_view name, Handler handler) {
    std::scoped_lock lock{process_handlers_mutex};
    process_handlers.insert_or_assign(std::string{name}, handler);
}
}

Handler Registry::Find(std::string_view name) {
    std::scoped_lock lock{process_handlers_mutex};
    const auto it = process_handlers.find(name);
    return it != process_handlers.end() ? it->second : nullptr;
}

void Registry::AddImpl(std::string_view name, Handler handler, HleFn bridge_fn) {
    AddImpl(name, handler, bridge_fn, nullptr);
}

void Registry::AddImpl(std::string_view name, Handler handler, HleFn bridge_fn,
                       ScalarFn scalar, std::span<const u32> guest_code) {
    const auto names = FunctionNames();
    const auto it = std::ranges::find(names, name);
    if (it == names.end() || handlers.contains(name)) {
        ++rejected;
        LOG_ERROR(Core, "[nvn] HLE registration of {} rejected ({})", name,
                  it == names.end() ? "not an NVN function" : "registered twice");
        return;
    }
    handlers.emplace(std::string{name}, handler);
    PublishHandler(name, handler);
    if (bridge != nullptr) {
        bridge->RegisterHle(static_cast<u32>(it - names.begin()), bridge_fn, scalar, guest_code);
    }
}

void Registry::AddNvImpl(std::string_view name, Handler handler, HleFn bridge_fn, bool observer) {
    if (handlers.contains(name)) {
        ++rejected;
        LOG_ERROR(Core, "[nvn] HLE registration of {} rejected (registered twice)", name);
        return;
    }
    handlers.emplace(std::string{name}, handler);
    PublishHandler(name, handler);
    if (bridge != nullptr) {
        if (observer) {
            bridge->RegisterNvObserver(name, bridge_fn);
        } else {
            bridge->RegisterNvHook(name, bridge_fn);
        }
    }
}

void RegisterAll(Registry& registry) {
    RegisterDeviceFunctions(registry);
    RegisterQueueFunctions(registry);
    RegisterWindowFunctions(registry);
    RegisterNvFunctions(registry);
    RegisterNativeImageFunctions(registry);
    RegisterPoolFunctions(registry);
    RegisterBufferFunctions(registry);
    RegisterTextureFunctions(registry);
    RegisterSamplerFunctions(registry);
    RegisterProgramFunctions(registry);
    RegisterSyncFunctions(registry);
    RegisterEventFunctions(registry);
    RegisterDlssFunctions(registry);
    RegisterStateFunctions(registry);
    RegisterCommandBufferFunctions(registry);
    RegisterCommandBufferBindFunctions(registry);
}

void RegisterAll(Bridge& bridge) {
    Runtime::Instance().ResetForNewProcess();
    Registry registry{&bridge};
    RegisterAll(registry);
    LOG_INFO(Core, "[nvn] HLE bodies registered: {} ({} rejected)", registry.Count(),
             registry.Rejected());
}

}
