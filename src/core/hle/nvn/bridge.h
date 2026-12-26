// SPDX-FileCopyrightText: Copyright 2026 Vortex727 (FUKKO)
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <atomic>
#include <condition_variable>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <shared_mutex>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "common/common_types.h"
#include "common/slim_mutex.h"
#include "core/hardware_properties.h"
#include "core/hle/kernel/svc_types.h"
#include "core/hle/nvn/config.h"
#include "core/hle/nvn/thunk_encoding.h"

namespace Core {
class ArmInterface;
class System;
}

namespace Kernel {
class KProcess;
class KThread;
}

namespace VideoCommon::Nvn {
class Recorder;
}

namespace Core::NvnHle {

using HleFn = void (*)(Core::System&, Kernel::Svc::ThreadContext&);

using ScalarFn = bool (*)(VideoCommon::Nvn::Recorder&, u64& x0, const std::array<u64, 4>& args);

class GuestPort {
public:
    virtual ~GuestPort() = default;
    virtual void GetContext(Kernel::Svc::ThreadContext& ctx) const = 0;
    virtual void SetContext(const Kernel::Svc::ThreadContext& ctx) = 0;
    virtual bool ReadBlock(u64 address, void* destination, size_t size) = 0;
    virtual bool WriteBlock(u64 address, const void* source, size_t size) = 0;
    virtual std::string ReadCString(u64 address, size_t max_length) = 0;
};

enum class SlotKind : u8 {
    Free,
    Count,
    CountLog,
    WrapProc,
    Hle,
    HleBootstrap,
    HleProcAddress,
    Return,
};

struct StandaloneBootstrap {
    u32 entry;
    u32 target;
};

[[nodiscard]] std::optional<StandaloneBootstrap> FindStandaloneBootstrap(
    std::span<const u8> image, u32 text_offset, u32 text_size);

struct SdkImage {
    std::span<u8> image;
    u32 region_offset{};
    u64 load_base{};
    std::string_view build_id;
    std::optional<StandaloneBootstrap> standalone{};
};

struct SdkProcNames {
    std::vector<std::string> table;
    std::vector<std::string> extras;
};

[[nodiscard]] SdkProcNames FindSdkProcNames(std::span<const u8> image);

class Bridge {
public:
    Bridge(Config config, std::span<const std::string_view> function_names);
    ~Bridge();
    Bridge(const Bridge&) = delete;
    Bridge& operator=(const Bridge&) = delete;

    static Bridge& Instance();

    static bool Handle(Core::System& system, Kernel::KThread* thread, Core::ArmInterface& cpu,
                       u32 svc);

    [[nodiscard]] static Bridge* ScalarCandidate(u32 svc);
    [[nodiscard]] static Bridge* FastCandidate(u32 svc);
    [[nodiscard]] static bool CanRunScalar(Core::System& system, Core::ArmInterface& cpu,
                                           Kernel::KThread* thread, Kernel::KProcess* process,
                                           u32 core);
    [[nodiscard]] bool TryHandleScalar(Core::System& system, const void* process, u32 svc, u64 pc,
                                       u64& x0, const std::array<u64, 4>& values);
    [[nodiscard]] bool TryDispatchScalar(const void* process, u32 svc, u64 pc,
                                         VideoCommon::Nvn::Recorder& recorder, u64& x0,
                                         const std::array<u64, 4>& values, u32 core = 0);
    [[nodiscard]] bool TryHandleDirect(Core::System& system, const void* process, u32 svc,
                                       Kernel::Svc::ThreadContext& ctx);
    [[nodiscard]] bool TryDispatchDirect(Core::System& system, const void* process, u32 svc,
                                         Kernel::Svc::ThreadContext& ctx, u32 core = 0);
    [[nodiscard]] bool DirectCallsOn() const {
        return direct_calls;
    }
    [[nodiscard]] bool ReturnPredictionOn() const {
        return config.return_prediction;
    }

    static void Shutdown();

    using BackendProbe = bool (*)(Core::System*);
    void SetBackendProbe(BackendProbe probe);

    [[nodiscard]] const Config& GetConfig() const {
        return config;
    }

    void SetHle(bool on) {
        config.hle = on;
    }

    void SetFunctionNames(std::span<const std::string_view> names);

    void RegisterHle(u32 function_id, HleFn fn, ScalarFn scalar = nullptr,
                     std::span<const u32> guest_code = {});

    void RegisterNvHook(std::string_view mangled_name, HleFn fn);

    void RegisterNvObserver(std::string_view mangled_name, HleFn fn);

    size_t PrepareSdk(const SdkImage& sdk);

    void Activate(const void* owner, u64 region_base, u64 title_id);

    bool Dispatch(Core::System* system, GuestPort& port, const void* owner, u32 svc);

    bool WriteReports(u64 frames, bool final_report = false);

    void Stop();

    struct UnsupportedRow {
        std::string where;
        std::string reason;
        u64 count{};
    };
    using UnsupportedProvider = std::function<std::vector<UnsupportedRow>()>;
    void SetUnsupportedProvider(UnsupportedProvider provider);

    struct Row {
        std::string name;
        u64 calls{};
    };
    [[nodiscard]] std::vector<Row> CensusRows() const;
    [[nodiscard]] std::vector<Row> UnimplementedRows() const;
    [[nodiscard]] static std::string FormatTsv(const std::vector<Row>& rows, u64 frames);
    [[nodiscard]] bool IsActive() const {
        return active.load(std::memory_order_acquire);
    }
    [[nodiscard]] bool IsHleActive() const {
        return hle_active.load(std::memory_order_acquire);
    }
    [[nodiscard]] bool IsRenderEntryReady() const {
        return IsActive() && IsHleActive() && render_entry_hooked.load(std::memory_order_acquire);
    }
    [[nodiscard]] u64 SlotCalls(u32 slot) const;
    [[nodiscard]] SlotKind GetSlotKind(u32 slot) const;
    [[nodiscard]] std::array<u32, 4> SlotCode(u32 slot) const {
        return slots[slot].code;
    }
    [[nodiscard]] u32 SlotSpan(u32 slot) const {
        return slots[slot].span;
    }
    [[nodiscard]] std::string_view SlotName(u32 slot) const;
    [[nodiscard]] u32 AllocatedSlots() const {
        return next_slot.load(std::memory_order_acquire);
    }
    [[nodiscard]] u64 BindingQueues() const {
        return binding_queues ? region_base + Thunk::BindingOffset : 0;
    }
    [[nodiscard]] u64 RegionBase() const {
        return region_base;
    }
    [[nodiscard]] u32 SdkProcTableSize() const {
        return sdk_table_size;
    }

    struct SaveSlot {
        u32 index{};
        u8 kind{};
        u32 function_id{~0u};
        u32 span{1};
        std::string name;
    };
    struct SaveStateView {
        u64 region_base{};
        u64 title_id{};
        std::string build_id;
        u32 next_slot{};
        u8 hle_state{};
        bool binding_queues{};
        u32 sdk_table_size{};
        u64 open_wrapped_calls{};
        std::vector<SaveSlot> slots;
    };
    [[nodiscard]] SaveStateView CaptureSaveState();
    [[nodiscard]] std::string CheckFreshSaveState(u32 saved_next_slot,
                                                  std::span<const SaveSlot> saved,
                                                  bool saved_binding_queues);
    bool RestoreSaveState(Core::System* system, u32 saved_next_slot,
                          std::span<const SaveSlot> saved);
    [[nodiscard]] size_t OpenWrappedCalls() {
        std::scoped_lock lock{frame_mutex};
        return shadow_frames.size();
    }

private:
    struct Slot {
        std::atomic<u64> calls{0};
        std::atomic<bool> scalar_candidate{false};
        std::atomic<bool> direct_candidate{false};
        std::array<u32, 4> code{};
        u32 span{1};
        std::atomic<u8> kind{static_cast<u8>(SlotKind::Free)};
        u32 function_id{~0u};
        u8 name_arg{};
        HleFn hle{};
        bool observer{};
        std::string name;
    };

    struct Frame {
        u64 tpidr;
        u64 sp;
        u64 lr;
        u32 slot;
        std::string name;
    };

    void CountCall(Slot& slot) const {
        if (count_calls) {
            slot.calls.fetch_add(1, std::memory_order_relaxed);
        }
    }
    [[nodiscard]] std::filesystem::path ReportDirectory() const;
    s32 AllocateSlot(u32 count = 1);
    void Publish(u32 slot, SlotKind kind, std::string name, u32 function_id, u8 name_arg,
                 HleFn hle, bool observer = false);
    u64 CountThunkFor(GuestPort& port, const std::string& name, u64 target);
    u64 HleThunkFor(u32 function_id, u32 count = 1);
    u64 ResolveHleProc(const std::string& name);
    [[nodiscard]] u64 SlotAddress(u32 slot) const {
        return region_base + Thunk::SlotOffset(slot);
    }

    [[nodiscard]] std::optional<u32> FunctionId(std::string_view name) const;
    [[nodiscard]] std::string_view FunctionName(u32 function_id) const;
    bool ResolveHle(Core::System* system);
    void CallHle(Core::System* system, GuestPort& port, Kernel::Svc::ThreadContext& ctx, HleFn fn);
    void CallUnimplemented(GuestPort& port, Kernel::Svc::ThreadContext& ctx, u32 function_id);
    bool BeginWrappedProc(GuestPort& port, Kernel::Svc::ThreadContext& ctx, Slot& slot,
                          u32 slot_index);
    bool EndWrappedProc(GuestPort& port, Kernel::Svc::ThreadContext& ctx);
    void ReporterLoop(std::stop_token token);
    void LogReport(const std::vector<Row>& rows, u64 frames, bool everything) const;

    static constexpr size_t MaxFunctions = 4096;

    Config config;
    const bool count_calls;
    const bool direct_calls;
    std::span<const std::string_view> names;
    std::map<std::string, u32, std::less<>> name_ids;
    std::array<HleFn, MaxFunctions> hle_bodies{};
    std::array<ScalarFn, MaxFunctions> scalar_bodies{};
    std::array<bool, MaxFunctions> direct_bodies{};
    std::map<u32, std::span<const u32>> guest_bodies;
    struct alignas(64) ScalarCore {
        Common::SlimSharedMutex mutex;
    };
    using ScalarLocks =
        std::array<std::unique_lock<Common::SlimSharedMutex>, Hardware::NUM_CPU_CORES>;
    [[nodiscard]] ScalarLocks LockScalarCores();
    [[nodiscard]] const Slot* ReadyFastSlot(const void* process, u32 svc, u64 pc) const;
    void MarkFastSlot(u32 slot, u32 function_id);
    std::array<ScalarCore, Hardware::NUM_CPU_CORES> scalar_cores;
    bool scalar_active{};
    bool binding_queues{};
    std::map<std::string, HleFn, std::less<>> nv_hooks;
    std::map<std::string, HleFn, std::less<>> nv_observers;
    std::array<std::atomic<u64>, MaxFunctions> unimplemented_calls{};
    std::array<std::atomic<bool>, MaxFunctions> unimplemented_logged{};

    std::unique_ptr<Slot[]> slots;
    std::atomic<u32> next_slot{0};
    std::mutex alloc_mutex;
    std::mutex thunk_mutex;
    std::map<std::pair<u64, std::string>, u32> count_thunks;
    std::vector<s32> hle_slots;
    std::set<std::string, std::less<>> sdk_procs;
    u32 sdk_table_size{};
    std::mutex proc_log_mutex;
    std::set<std::string, std::less<>> proc_logged;

    std::mutex frame_mutex;
    std::vector<Frame> shadow_frames;

    std::atomic<bool> active{false};
    std::atomic<bool> shut_down{false};
    const void* owner{};
    u64 region_base{};
    u64 title_id{};
    std::string build_id;
    std::atomic<bool> hle_active{false};
    std::atomic<bool> render_entry_hooked{false};
    std::atomic<u8> hle_state{0};
    BackendProbe backend_probe;

    std::mutex report_mutex;
    std::mutex provider_mutex;
    UnsupportedProvider unsupported_provider;
    std::mutex stop_mutex;
    std::condition_variable_any stop_cv;
    std::jthread reporter;
    bool stopped{true};
    bool census_written{};
    std::atomic<bool> missing_frame_logged{false};
};

}
