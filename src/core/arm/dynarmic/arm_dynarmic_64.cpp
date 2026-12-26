// SPDX-FileCopyrightText: Copyright 2026 Eglantine Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2018 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <atomic>
#include <mutex>
#include <thread>
#if defined(_M_X64) || defined(__x86_64__)
#include <immintrin.h>
#endif
#include "common/cpu_features.h"
#include "common/frame_stats.h"
#include "common/settings.h"
#include "core/arm/dynarmic/arm_dynarmic.h"
#include "core/arm/dynarmic/arm_dynarmic_64.h"
#include "core/arm/dynarmic/dynarmic_exclusive_monitor.h"
#include "core/arm/dynarmic/jit_block_journal.h"
#include "core/arm/dynarmic/nvn_scalar_svc.h"
#include "core/core_timing.h"
#include "core/debugger/det_log.h"
#include "core/debugger/trace_hooks.h"
#include "core/det_mode.h"
#include "core/hle/kernel/k_process.h"
#include "core/hle/kernel/k_thread.h"
#include "core/hle/kernel/svc.h"
#include "core/hle/nvn/bridge.h"
#include "core/savestate/enabled.h"
#include "dynarmic/interface/A64/config.h"
#include "dynarmic/interface/jit_creation.h"
#include "dynarmic/interface/jit_stats.h"
#include "video_core/nx2_spikes.h"

namespace Core {

namespace {
bool JitCompileDiagnostics() {
    if (Settings::values.jit_compile_diagnostics.GetValue()) {
        return true;
    }
    const char* const value = std::getenv("EDEN_JIT_COMPILE_ORIGIN");
    return value != nullptr && value[0] != '\0' && value[0] != '0';
}

}

using namespace Common::Literals;

DynarmicCallbacks64::DynarmicCallbacks64(ArmDynarmic64& parent, Kernel::KProcess* process)
    : m_parent{parent}, m_memory(process->GetMemory())
    , m_process(process), m_debugger_enabled{parent.m_system.DebuggerEnabled()}
    , m_check_memory_access{m_debugger_enabled || !Settings::values.cpuopt_ignore_memory_aborts.GetValue()}
{}

u64 DynarmicCallbacks64::MemoryRead(u64 vaddr, size_t size) {
    CheckMemoryAccess(vaddr, size, Kernel::DebugWatchpointType::Read);
    u64 value{};
    switch (size) {
    case sizeof(u64): value = m_memory.Read64(vaddr); break;
    case sizeof(u32): value = m_memory.Read32(vaddr); break;
    case sizeof(u16): value = m_memory.Read16(vaddr); break;
    case sizeof(u8): value = m_memory.Read8(vaddr); break;
    default: UNREACHABLE();
    }
    if (auto& unmapped = Core::Memory::UnmappedReadFlag(); unmapped != 0) {
        unmapped = 0;
        static std::atomic<u32> logged{};
        if (logged.fetch_add(1) < 32) {
            LOG_ERROR(Core_ARM, "Unmapped read {:#x} ({} bytes) at pc {:#x} lr {:#x} sp {:#x}", vaddr, size,
                      m_parent.m_jit->GetPC(), m_parent.m_jit->GetRegister(30), m_parent.m_jit->GetSP());
        }
    }
    return value;
}
Dynarmic::A64::Vector DynarmicCallbacks64::MemoryRead128(u64 vaddr) {
    CheckMemoryAccess(vaddr, 16, Kernel::DebugWatchpointType::Read);
    return {m_memory.Read64(vaddr), m_memory.Read64(vaddr + 8)};
}

std::optional<u32> DynarmicCallbacks64::MemoryReadCode(u64 vaddr) {
    if (!m_memory.IsValidVirtualAddressRange(vaddr, sizeof(u32)))
        return std::nullopt;
    auto const aligned_vaddr = vaddr & ~Core::Memory::YUZU_PAGEMASK;
    if (last_code_addr != aligned_vaddr) {
        m_memory.ReadBlock(aligned_vaddr, &cached_code_page, sizeof(cached_code_page));
        last_code_addr = aligned_vaddr;
    }
    return cached_code_page.inst[(vaddr & Core::Memory::YUZU_PAGEMASK) / sizeof(u32)];
}

void DynarmicCallbacks64::MemoryWrite(Dynarmic::A64::VAddr vaddr, u64 value, std::size_t size) {
    if (CheckMemoryAccess(vaddr, size, Kernel::DebugWatchpointType::Write)) {
        switch (size) {
        case sizeof(u64): return m_memory.Write64(vaddr, u64(value));
        case sizeof(u32): return m_memory.Write32(vaddr, u32(value));
        case sizeof(u16): return m_memory.Write16(vaddr, u16(value));
        case sizeof(u8): return m_memory.Write8(vaddr, u8(value));
        default: UNREACHABLE();
        }
    }
}
void DynarmicCallbacks64::MemoryWrite128(u64 vaddr, Dynarmic::A64::Vector value) {
    if (CheckMemoryAccess(vaddr, 16, Kernel::DebugWatchpointType::Write)) {
        m_memory.Write64(vaddr, value[0]);
        m_memory.Write64(vaddr + 8, value[1]);
    }
}

bool DynarmicCallbacks64::MemoryWriteExclusive8(u64 vaddr, std::uint8_t value, std::uint8_t expected) {
    const bool ok = CheckMemoryAccess(vaddr, 1, Kernel::DebugWatchpointType::Write) &&
            m_memory.WriteExclusive8(vaddr, value, expected);
    Core::Det::NoteExclusiveResult(ok, vaddr);
    return ok;
}
bool DynarmicCallbacks64::MemoryWriteExclusive16(u64 vaddr, std::uint16_t value, std::uint16_t expected) {
    const bool ok = CheckMemoryAccess(vaddr, 2, Kernel::DebugWatchpointType::Write) &&
            m_memory.WriteExclusive16(vaddr, value, expected);
    Core::Det::NoteExclusiveResult(ok, vaddr);
    return ok;
}
bool DynarmicCallbacks64::MemoryWriteExclusive32(u64 vaddr, std::uint32_t value, std::uint32_t expected) {
    const bool ok = CheckMemoryAccess(vaddr, 4, Kernel::DebugWatchpointType::Write) &&
            m_memory.WriteExclusive32(vaddr, value, expected);
    Core::Det::NoteExclusiveResult(ok, vaddr);
    return ok;
}
bool DynarmicCallbacks64::MemoryWriteExclusive64(u64 vaddr, std::uint64_t value, std::uint64_t expected) {
    const bool ok = CheckMemoryAccess(vaddr, 8, Kernel::DebugWatchpointType::Write) &&
            m_memory.WriteExclusive64(vaddr, value, expected);
    Core::Det::NoteExclusiveResult(ok, vaddr);
    return ok;
}
bool DynarmicCallbacks64::MemoryWriteExclusive128(u64 vaddr, Dynarmic::A64::Vector value, Dynarmic::A64::Vector expected) {
    const bool ok = CheckMemoryAccess(vaddr, 16, Kernel::DebugWatchpointType::Write) &&
            m_memory.WriteExclusive128(vaddr, value, expected);
    Core::Det::NoteExclusiveResult(ok, vaddr);
    return ok;
}

void DynarmicCallbacks64::InstructionCacheOperationRaised(Dynarmic::A64::InstructionCacheOperation op, u64 value) {
    last_code_addr = u64(-1);
    switch (op) {
    case Dynarmic::A64::InstructionCacheOperation::InvalidateByVAToPoU: {
        static constexpr u64 ICACHE_LINE_SIZE = 64;
        const u64 cache_line_start = value & ~(ICACHE_LINE_SIZE - 1);
        m_parent.InvalidateCacheRange(cache_line_start, ICACHE_LINE_SIZE);
        break;
    }
    case Dynarmic::A64::InstructionCacheOperation::InvalidateAllToPoU:
        m_parent.ClearInstructionCache();
        break;
    case Dynarmic::A64::InstructionCacheOperation::InvalidateAllToPoUInnerSharable:
    default:
        LOG_DEBUG(Core_ARM, "Unprocesseed instruction cache operation: {}", op);
        break;
    }
    m_parent.m_jit->HaltExecution(Dynarmic::HaltReason::CacheInvalidation);
}

void DynarmicCallbacks64::ExceptionRaised(u64 pc, Dynarmic::A64::Exception exception) {
    switch (exception) {
    case Dynarmic::A64::Exception::WaitForInterrupt:
    case Dynarmic::A64::Exception::WaitForEvent:
    case Dynarmic::A64::Exception::SendEvent:
    case Dynarmic::A64::Exception::SendEventLocal:
    case Dynarmic::A64::Exception::Yield:
        LOG_TRACE(Core_ARM, "ExceptionRaised(exception = {}, pc = {:08X}, code = {:08X}, cached = {:08X})", std::size_t(exception), pc, m_memory.Read32(pc), MemoryReadCode(pc).value_or(0));
        return;
    case Dynarmic::A64::Exception::NoExecuteFault:
        LOG_CRITICAL(Core_ARM, "Cannot execute instruction at unmapped address {:#016x}", pc);
        ReturnException(pc, PrefetchAbort);
        return;
    default:
        if (m_debugger_enabled) {
            ReturnException(pc, InstructionBreakpoint);
        } else {
            m_parent.LogBacktrace(m_process);
            LOG_CRITICAL(Core_ARM, "ExceptionRaised(exception = {}, pc = {:08X}, code = {:08X})", static_cast<std::size_t>(exception), pc, m_memory.Read32(pc));
        }
    }
}

void DynarmicCallbacks64::CallSVC(u32 svc) {
#if defined(ARCHITECTURE_x86_64)
    if (m_parent.m_scalar_thread && svc >= NvnHle::Thunk::SvcBase &&
        m_parent.TryScalarSvc(svc)) {
        return;
    }
#endif
    if (svc == static_cast<u32>(Kernel::Svc::SvcId::SleepThread)) {
        const s64 ns = static_cast<s64>(m_parent.m_jit->GetRegister(0));
        if (ns <= 0 && !m_debugger_enabled && !Core::SaveState::Enabled() &&
            !Core::Det::Enabled() && !VideoCommon::Nx2Spikes::Counting() &&
            Core::Trace::g_svc_hook.load(std::memory_order_relaxed) == nullptr) {
            Kernel::KThread* const thread = m_parent.m_running_thread;
            Kernel::KProcess* const process = thread != nullptr ? thread->GetOwnerProcess()
                                                                : nullptr;
            if (process != nullptr &&
                thread->GetYieldScheduleCount() == process->GetScheduledCount()) {
                thread->SetEnteredKernel();
                return;
            }
        }
    }
    m_parent.m_svc = svc;
    m_parent.m_jit->HaltExecution(SupervisorCall);
}

#if defined(ARCHITECTURE_x86_64)
bool ArmDynarmic64::TryScalarSvc(u32 svc) {
    auto* const bridge = NvnHle::Bridge::FastCandidate(svc);
    if (!bridge) {
        return false;
    }
    auto* const process = m_cb->m_process;
    if (!NvnHle::Bridge::CanRunScalar(m_system, *this, m_scalar_thread, process, m_core_index)) {
        return false;
    }
    return TryNvnScalarSvc(
        *m_jit, svc,
        [&](u64 pc, auto& words) {
            return m_cb->m_memory.TryReadNormalPage(pc, words.data(), sizeof(words));
        },
        [&](u64 pc, u64& cmd_va, const auto& values) {
            return bridge->TryHandleScalar(m_system, process, svc, pc, cmd_va, values);
        },
        [&](u64 pc) {
            if (!bridge->DirectCallsOn()) {
                return false;
            }
            return RunNvnDirectCall(*m_jit, pc, m_host_mxcsr, [&](Kernel::Svc::ThreadContext& ctx) {
                ctx.tpidr = m_cb->m_tpidr_el0;
                return bridge->TryHandleDirect(m_system, process, svc, ctx);
            });
        },
        bridge->ReturnPredictionOn());
}
#endif

void DynarmicCallbacks64::AddTicks(u64 ticks) {
    ASSERT(!m_parent.m_uses_wall_clock && "Dynarmic ticking disabled");
    m_parent.m_system.CoreTiming().AddExecutedCycles(ticks);
}

u64 DynarmicCallbacks64::GetTicksRemaining() {
    ASSERT(!m_parent.m_uses_wall_clock && "Dynarmic ticking disabled");
    return std::max<s64>(m_parent.m_system.CoreTiming().downcount, 0);
}

u64 DynarmicCallbacks64::GetCNTPCT() {
    const u64 ticks = m_parent.m_system.CoreTiming().GetClockTicks();
    static const bool pause_spins = [] {
        if (const char* value = std::getenv("EDEN_NX2_CNTPCT_PAUSE")) {
            return value[0] != '0';
        }
        if (const auto physical_cores = Common::GetProcessorCount();
            physical_cores &&
            static_cast<unsigned int>(*physical_cores) >= std::thread::hardware_concurrency()) {
            return false;
        }
        return true;
    }();
    if (pause_spins && ticks - m_last_cntpct < m_spin_ticks) {
#if defined(_M_X64) || defined(__x86_64__)
        _mm_pause();
        _mm_pause();
#elif defined(__aarch64__)
        asm volatile("yield");
#endif
    }
    m_last_cntpct = ticks;
    return ticks;
}

bool DynarmicCallbacks64::CheckMemoryAccess(u64 addr, u64 size, Kernel::DebugWatchpointType type) {
    if (!m_check_memory_access) {
        return true;
    }

    if (!m_memory.IsValidVirtualAddressRange(addr, size)) {
        LOG_CRITICAL(Core_ARM, "Stopping execution due to unmapped memory access at {:#x}",
                        addr);
        m_parent.m_jit->HaltExecution(PrefetchAbort);
        return false;
    }

    if (!m_debugger_enabled) {
        return true;
    }

    const auto match{m_parent.MatchingWatchpoint(addr, size, type)};
    if (match) {
        m_parent.m_halted_watchpoint = match;
        m_parent.m_jit->HaltExecution(DataAbort);
        return false;
    }

    return true;
}

void DynarmicCallbacks64::ReturnException(u64 pc, Dynarmic::HaltReason hr) {
    m_parent.GetContext(m_parent.m_breakpoint_context);
    m_parent.m_breakpoint_context.pc = pc;
    m_parent.m_jit->HaltExecution(hr);
}

bool ArmDynarmic64::MakeJit(Common::PageTable* page_table, std::size_t address_space_bits) {
    Dynarmic::A64::UserConfig config;

    config.callbacks = std::addressof(*m_cb);

    if (page_table) {
        config.page_table = reinterpret_cast<void**>(
            const_cast<Common::PageTable::PageEntryData*>(page_table->entries.data()));
        config.page_table_address_space_bits = std::uint32_t(address_space_bits);
        config.page_table_pointer_mask = Common::PageTable::ATTRIBUTE_MASK;
        config.page_table_marked_bit = uint8_t(0);
        config.silently_mirror_page_table = false;
        config.absolute_offset_page_table = true;
        config.detect_misaligned_access_via_page_table = 16 | 32 | 64 | 128;
        config.only_detect_misalignment_via_page_table_on_page_boundary = true;

        config.fastmem_pointer = page_table->fastmem_arena ?
            std::optional<uintptr_t>{reinterpret_cast<uintptr_t>(page_table->fastmem_arena)} :
            std::nullopt;
        config.fastmem_address_space_bits = std::uint32_t(address_space_bits);
        config.silently_mirror_fastmem = false;

        config.fastmem_exclusive_access = config.fastmem_pointer != std::nullopt;
        config.recompile_on_exclusive_fastmem_failure = true;

        if (reinterpret_cast<u64>(m_system.DeviceMemory().buffer.BackingBasePointer() +
            Kernel::Board::Nintendo::Nx::KSystemControl::Init::GetIntendedMemorySize()) < (1ULL << 39)) {
            config.page_table_sign_extension = std::uint8_t(Common::PageTable::SIGN_BIT);
        }
    }

    config.processor_id = std::uint8_t(m_core_index);
    config.global_monitor = &m_exclusive_monitor.monitor;

    config.tpidrro_el0 = &m_cb->m_tpidrro_el0;
    config.tpidr_el0 = &m_cb->m_tpidr_el0;
    config.dczid_el0 = 4;
    config.ctr_el0 = 0x8444c004;
    config.cntfrq_el0 = static_cast<u32>(Common::g_wall_clock.GetGuestCNTFRQ());
    m_cb->m_spin_ticks = config.cntfrq_el0 / 600'000;

    config.define_unpredictable_behaviour = true;

    config.wall_clock_cntpct = m_uses_wall_clock;
    config.enable_cycle_counting = !m_uses_wall_clock;
#if defined(ARCHITECTURE_x86_64)
    if (m_uses_wall_clock && Common::g_wall_clock.IsNative() &&
        Settings::values.cpu_clock.GetValue() == Settings::CpuClock::Normal &&
        !Settings::values.sync_core_speed.GetValue()) {
        static const bool allow_inline = [] {
            const char* value = std::getenv("EDEN_NX2_INLINE_CNTPCT");
            return value == nullptr || value[0] != '0';
        }();
        if (allow_inline) {
            config.inline_cntpct_tsc_base = Common::g_wall_clock.base_rdtsc;
            static_assert(sizeof(std::atomic<u64>) == sizeof(u64) &&
                          std::atomic<u64>::is_always_lock_free);
            if (Core::SaveState::Enabled()) {
                config.inline_cntpct_tsc_base_ptr =
                    reinterpret_cast<const u64*>(&Common::g_wall_clock.base_rdtsc);
            }
            config.inline_cntpct_tsc_factor =
                Common::g_wall_clock.cntpct_rdtsc_factor.load(std::memory_order_relaxed);
        }
    }
#endif

    config.code_cache_size = static_cast<u32>(
        Settings::EffectiveJitCodeCacheSizeMiB(Settings::values.jit_code_cache_size.GetValue()) *
        1_MiB);

    config.compile_origin_diagnostics = JitCompileDiagnostics();

    if (m_system.DebuggerEnabled()) {
        config.check_halt_on_memory_access = true;
    }

    if (!page_table) {
        config.code_cache_size = std::uint32_t(8_MiB);
    }

    switch (Settings::values.cpu_accuracy.GetValue()) {
    case Settings::CpuAccuracy::Debugging:
        if (!Settings::values.cpuopt_page_tables) {
            config.page_table = nullptr;
        }
        if (!Settings::values.cpuopt_block_linking) {
            config.optimizations &= ~Dynarmic::OptimizationFlag::BlockLinking;
        }
        if (!Settings::values.cpuopt_return_stack_buffer) {
            config.optimizations &= ~Dynarmic::OptimizationFlag::ReturnStackBuffer;
        }
        if (!Settings::values.cpuopt_fast_dispatcher) {
            config.optimizations &= ~Dynarmic::OptimizationFlag::FastDispatch;
        }
        if (!Settings::values.cpuopt_context_elimination) {
            config.optimizations &= ~Dynarmic::OptimizationFlag::GetSetElimination;
        }
        if (!Settings::values.cpuopt_const_prop) {
            config.optimizations &= ~Dynarmic::OptimizationFlag::ConstProp;
        }
        if (!Settings::values.cpuopt_misc_ir) {
            config.optimizations &= ~Dynarmic::OptimizationFlag::MiscIROpt;
        }
        if (!Settings::values.cpuopt_reduce_misalign_checks) {
            config.only_detect_misalignment_via_page_table_on_page_boundary = false;
        }
        if (!Settings::values.cpuopt_fastmem) {
            config.fastmem_pointer = std::nullopt;
            config.fastmem_exclusive_access = false;
        }
        if (!Settings::values.cpuopt_fastmem_exclusives) {
            config.fastmem_exclusive_access = false;
        }
        if (!Settings::values.cpuopt_recompile_exclusives) {
            config.recompile_on_exclusive_fastmem_failure = false;
        }
        if (!Settings::values.cpuopt_ignore_memory_aborts) {
            config.check_halt_on_memory_access = true;
        }
        break;
    case Settings::CpuAccuracy::Unsafe:
        config.unsafe_optimizations = true;
        if (!Settings::values.cpuopt_unsafe_host_mmu) {
            config.fastmem_pointer = std::nullopt;
            config.fastmem_exclusive_access = false;
        }
#ifdef ARCHITECTURE_x86_64
        if (Settings::values.cpuopt_unsafe_unfuse_fma && !Common::g_cpu_caps.fma) {
            config.optimizations |= Dynarmic::OptimizationFlag::Unsafe_UnfuseFMA;
        }
#else
        if (Settings::values.cpuopt_unsafe_unfuse_fma) {
            config.optimizations |= Dynarmic::OptimizationFlag::Unsafe_UnfuseFMA;
        }
#endif
        if (Settings::values.cpuopt_unsafe_reduce_fp_error) {
            config.optimizations |= Dynarmic::OptimizationFlag::Unsafe_ReducedErrorFP |
                                    Dynarmic::OptimizationFlag::Unsafe_IgnoreStandardFPCRValue;
        }
        if (Settings::values.cpuopt_unsafe_inaccurate_nan) {
            config.optimizations |= Dynarmic::OptimizationFlag::Unsafe_InaccurateNaN;
        }
        if (Settings::values.cpuopt_unsafe_fastmem_check) {
            config.fastmem_address_space_bits = 64;
        }
        if (Settings::values.cpuopt_unsafe_ignore_global_monitor) {
            config.optimizations |= Dynarmic::OptimizationFlag::Unsafe_IgnoreGlobalMonitor;
        }
        config.optimizations |= Dynarmic::OptimizationFlag::CodeSpeed |
                                Dynarmic::OptimizationFlag::DisableVerification;
        break;
    case Settings::CpuAccuracy::Auto:
        config.unsafe_optimizations = true;
#ifdef ARCHITECTURE_x86_64
        if (!Common::g_cpu_caps.fma) {
            config.optimizations |= Dynarmic::OptimizationFlag::Unsafe_UnfuseFMA;
        }
#else
        config.optimizations |= Dynarmic::OptimizationFlag::Unsafe_UnfuseFMA;
#endif
        config.fastmem_address_space_bits = 64;
        config.optimizations |= Dynarmic::OptimizationFlag::Unsafe_IgnoreGlobalMonitor;
        break;
    case Settings::CpuAccuracy::Paranoid:
        config.unsafe_optimizations = false;
        config.optimizations = Dynarmic::no_optimizations;
        break;
    case Settings::CpuAccuracy::Accurate:
    default:
        break;
    }
    const bool deterministic = Core::Det::ModeEligible();
    if (!Settings::IsFastmemEnabled() || deterministic) {
        config.fastmem_pointer = std::nullopt;
        config.fastmem_exclusive_access = false;
    }
    return Dynarmic::TryCreateJit(config, m_jit);
}

HaltReason ArmDynarmic64::RunThread(Kernel::KThread* thread) {
    m_running_thread = thread;
    m_jit->ClearExclusiveState();
    const auto run = [this, thread] {
#if defined(ARCHITECTURE_x86_64)
        const bool use_scalar_svc =
            m_uses_wall_clock && !m_cb->m_debugger_enabled && m_cb->m_process->IsSwitch2();
        m_scalar_thread = use_scalar_svc ? thread : nullptr;
        m_host_mxcsr = _mm_getcsr();
        const auto reason = m_jit->Run();
        m_scalar_thread = nullptr;
        return reason;
#else
        return m_jit->Run();
#endif
    };
    if (m_gate == nullptr) {
        return TranslateHaltReason(run());
    }
    while (true) {
        if (m_gate->stalls.load(std::memory_order_acquire) != 0) {
            const Common::FrameStats::Scope stall{Common::FrameStats::Cause::JitWait};
            while (m_gate->stalls.load(std::memory_order_acquire) != 0) {
#if defined(__x86_64__) || defined(_M_X64)
                _mm_pause();
#endif
            }
        }
        const Dynarmic::HaltReason hr = run();
        if (hr != StallHalt) {
            return TranslateHaltReason(hr & ~StallHalt);
        }
    }
}

void DynarmicCallbacks64::CompileBegin() {
    m_parent.m_compile_start = std::chrono::steady_clock::now();
    StallGate* gate = m_parent.m_gate;
    if (gate == nullptr) {
        return;
    }
    gate->stalls.fetch_add(1, std::memory_order_acq_rel);
    for (std::size_t core = 0; core < Core::Hardware::NUM_CPU_CORES; ++core) {
        if (core != m_parent.m_core_index) {
            if (auto* arm = m_process->GetArmInterface(core)) {
                arm->RequestStallHalt();
            }
        }
    }
}

void DynarmicCallbacks64::CompileEnd() {
    Common::FrameStats::AddStall(
        Common::FrameStats::Cause::JitCompile,
        static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                             std::chrono::steady_clock::now() - m_parent.m_compile_start)
                             .count()));
    if (StallGate* gate = m_parent.m_gate) {
        gate->stalls.fetch_sub(1, std::memory_order_acq_rel);
    }
}

void DynarmicCallbacks64::BlockCompiled(u64 descriptor) {
    if (JitBlockJournal* journal = m_parent.m_journal.get()) {
        const u64 pc = descriptor & ((u64{1} << 56) - 1);
        if (const auto word = MemoryReadCode(pc)) {
            journal->Note(descriptor, *word);
        }
    }
}

bool ArmDynarmic64::CompileAhead() {
    if (m_journal == nullptr) {
        return false;
    }
    const auto block = m_journal->Next(m_journal_cursor);
    if (!block) {
        return false;
    }
    const auto word = m_cb->MemoryReadCode(block->descriptor & ((u64{1} << 56) - 1));
    if (word != block->first_word) {
        return true;
    }
    if (!m_jit->CompileAhead(block->descriptor)) {
        --m_journal_cursor;
        return false;
    }
    return true;
}

void ArmDynarmic64::RequestStallHalt() {
    if (m_gate != nullptr) {
        m_jit->HaltExecution(StallHalt);
    }
}

HaltReason ArmDynarmic64::StepThread(Kernel::KThread* thread) {
    m_running_thread = thread;
    m_jit->ClearExclusiveState();
    return TranslateHaltReason(m_jit->Step());
}

u32 ArmDynarmic64::GetSvcNumber() const {
    return m_svc;
}

void ArmDynarmic64::GetSvcArguments(std::span<uint64_t, 8> args) const {
    Dynarmic::A64::Jit const& j = *m_jit;
    for (size_t i = 0; i < 8; i++)
        args[i] = j.GetRegister(i);
}

void ArmDynarmic64::SetSvcArguments(std::span<const uint64_t, 8> args) {
    Dynarmic::A64::Jit& j = *m_jit;
    for (size_t i = 0; i < 8; i++)
        j.SetRegister(i, args[i]);
}

u64 ArmDynarmic64::GetSvcArgument(size_t index) const {
    return m_jit->GetRegister(index);
}

const Kernel::DebugWatchpoint* ArmDynarmic64::HaltedWatchpoint() const {
    return m_halted_watchpoint;
}

void ArmDynarmic64::RewindBreakpointInstruction() {
    this->SetContext(m_breakpoint_context);
}

ArmDynarmic64::ArmDynarmic64(System& system, bool uses_wall_clock, Kernel::KProcess* process, DynarmicExclusiveMonitor& exclusive_monitor, std::size_t core_index,
                             std::shared_ptr<JitBlockJournal> journal)
    : ArmInterface{uses_wall_clock}, m_system{system}, m_exclusive_monitor{exclusive_monitor}
    , m_cb(std::make_optional<DynarmicCallbacks64>(*this, process))
    , m_core_index{core_index}
    , m_journal{std::move(journal)}
{
    if (uses_wall_clock && process->IsApplication()) {
        m_gate = &process->GetStallGate();
    }
    auto& page_table = process->GetPageTable().GetBasePageTable();
    auto& page_table_impl = page_table.GetImpl();
    if (!MakeJit(&page_table_impl, page_table.GetAddressSpaceWidth())) {
        LOG_ERROR(Core_ARM, "Could not initialize A64 CPU core {}", m_core_index);
        return;
    }
    static std::once_flag polled;
    std::call_once(polled, [] {
        using VideoCommon::Nx2Spikes::Event;
        VideoCommon::Nx2Spikes::SetPolled(
            Event::JitCompile,
            [] { return u64{Dynarmic::g_jit_stats.blocks_compiled.load(std::memory_order_relaxed)}; },
            [] { return u64{Dynarmic::g_jit_stats.compile_ns.load(std::memory_order_relaxed)}; });
        VideoCommon::Nx2Spikes::SetPolled(
            Event::JitFastmemRecompile,
            [] { return u64{Dynarmic::g_jit_stats.fastmem_recompiles.load(std::memory_order_relaxed)}; },
            nullptr);
        VideoCommon::Nx2Spikes::SetPolled(
            Event::JitCacheFull,
            [] { return u64{Dynarmic::g_jit_stats.code_cache_full.load(std::memory_order_relaxed)}; },
            nullptr);
        VideoCommon::Nx2Spikes::SetPolled(
            Event::JitCompileOtherCore,
            [] { return u64{Dynarmic::g_jit_stats.compiled_on_other_core.load(std::memory_order_relaxed)}; },
            nullptr);
        VideoCommon::Nx2Spikes::SetPolled(
            Event::JitCompileSameCore,
            [] { return u64{Dynarmic::g_jit_stats.compiled_again_same_core.load(std::memory_order_relaxed)}; },
            nullptr);
        VideoCommon::Nx2Spikes::SetPolled(
            Event::JitCompileSameDescriptor,
            [] { return u64{Dynarmic::g_jit_stats.compiled_again_same_descriptor.load(std::memory_order_relaxed)}; },
            nullptr);
    });
}

ArmDynarmic64::~ArmDynarmic64() = default;

void ArmDynarmic64::SetTpidrroEl0(u64 value) {
    m_cb->m_tpidrro_el0 = value;
}

void ArmDynarmic64::GetContext(Kernel::Svc::ThreadContext& ctx) const {
    Dynarmic::A64::Jit const& j = *m_jit;
    auto gpr = j.GetRegisters();
    auto fpr = j.GetVectors();
    for (size_t i = 0; i < 29; i++)
        ctx.r[i] = gpr[i];
    ctx.fp = gpr[29];
    ctx.lr = gpr[30];
    ctx.sp = j.GetSP();
    ctx.pc = j.GetPC();
    ctx.pstate = j.GetPstate();
    ctx.v = fpr;
    ctx.fpcr = j.GetFpcr();
    ctx.fpsr = j.GetFpsr();
    ctx.tpidr = m_cb->m_tpidr_el0;
}

void ArmDynarmic64::SetContext(const Kernel::Svc::ThreadContext& ctx) {
    Dynarmic::A64::Jit& j = *m_jit;
    std::array<u64, 31> gpr;
    for (size_t i = 0; i < 29; i++)
        gpr[i] = ctx.r[i];
    gpr[29] = ctx.fp;
    gpr[30] = ctx.lr;
    j.SetRegisters(gpr);
    j.SetSP(ctx.sp);
    j.SetPC(ctx.pc);
    j.SetPstate(ctx.pstate);
    j.SetVectors(ctx.v);
    j.SetFpcr(ctx.fpcr);
    j.SetFpsr(ctx.fpsr);
    m_cb->m_tpidr_el0 = ctx.tpidr;
}

void ArmDynarmic64::SignalInterrupt(Kernel::KThread* thread) {
    m_jit->HaltExecution(BreakLoop);
}

namespace {
std::atomic<u32> logged_code_cache_drops{};
}

void ArmDynarmic64::ClearInstructionCache() {
    if (JitCompileDiagnostics() && logged_code_cache_drops.fetch_add(1) < 400) {
        LOG_INFO(Core_ARM, "JIT core {}: whole code cache cleared", m_core_index);
    }
    m_cb->last_code_addr = u64(-1);
    m_jit->ClearCache();
    VideoCommon::Nx2Spikes::Note(VideoCommon::Nx2Spikes::Event::JitClear);
}

void ArmDynarmic64::InvalidateCacheRange(u64 addr, std::size_t size) {
    if (JitCompileDiagnostics() && logged_code_cache_drops.fetch_add(1) < 400) {
        LOG_INFO(Core_ARM, "JIT core {}: code cache range invalidated [{:#x}, {:#x})", m_core_index,
                 addr, addr + size);
    }
    m_cb->last_code_addr = u64(-1);
    m_jit->InvalidateCacheRange(addr, size);
    VideoCommon::Nx2Spikes::Note(VideoCommon::Nx2Spikes::Event::JitInvalidate, {}, size);
}

}
