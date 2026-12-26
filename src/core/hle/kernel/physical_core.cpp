// SPDX-FileCopyrightText: Copyright 2026 Eglantine Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2020 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <chrono>
#include <cstdlib>
#include <thread>
#include "common/frame_stats.h"
#include "common/progress_counter.h"
#include "common/scope_exit.h"
#include "common/settings.h"
#include "core/core.h"
#include "core/core_timing.h"
#include "core/debugger/debugger.h"
#include "core/debugger/det_log.h"
#include "core/debugger/trace_hooks.h"
#include "core/det_mode.h"
#include "core/hle/kernel/k_process.h"
#include "core/hle/kernel/k_scheduler.h"
#include "core/hle/kernel/k_thread.h"
#include "core/hle/kernel/kernel.h"
#include "core/hle/kernel/physical_core.h"
#include "core/hle/kernel/svc.h"
#include "core/hle/nvn/bridge.h"
#include "core/hle/nvn/hle_running.h"
#include "core/savestate/enabled.h"
#include "video_core/nx2_spikes.h"

namespace Kernel {

PhysicalCore::PhysicalCore(KernelCore& kernel, std::size_t core_index)
    : m_core_index{core_index}
{
    m_is_single_core = !kernel.IsMulticore();
}
PhysicalCore::~PhysicalCore() = default;

void PhysicalCore::RunThread(KernelCore& kernel, Kernel::KThread* thread) {
    auto* process = thread->GetOwnerProcess();
    auto& system = kernel.System();
    auto* interface = process->GetArmInterface(m_core_index);

    interface->Initialize();

    const auto EnterContext = [&]() {
        std::scoped_lock lk{m_guard};

        if (m_is_interrupted) {
            return false;
        }

        m_arm_interface = interface;
        m_current_thread = thread;

        interface->LockThread(thread);

        return true;
    };

    const auto ExitContext = [&](Core::HaltReason hr) {
        if (system.DebuggerEnabled() ||
            (Core::SaveState::Enabled() && True(hr & Core::HaltReason::BreakLoop))) {
            interface->GetContext(thread->GetContext());
        }

        interface->UnlockThread(thread);

        std::scoped_lock lk{m_guard};

        m_arm_interface = nullptr;
        m_current_thread = nullptr;
    };

    while (true) {
        if (thread->HasDpc() && thread->IsTerminationRequested()) {
            thread->Exit(kernel);
        }

        if (thread->GetStepState() == StepState::StepPerformed) {
            system.GetDebugger().NotifyThreadStopped(thread);
            thread->RequestSuspend(kernel, SuspendType::Debug);
            return;
        }

        Core::HaltReason hr{};
        {
            if (!EnterContext()) {
                return;
            }

            if (thread->GetStepState() == StepState::StepPending) {
                hr = interface->StepThread(thread);

                if (True(hr & Core::HaltReason::StepThread)) {
                    thread->SetStepState(StepState::StepPerformed);
                }
            } else {
                const bool slice = Core::Det::g_slices_requested &&
                                   Core::Det::SliceTraceWanted(
                                       system.CoreTiming().GetGlobalTimeNs().count());
                const u64 cycles_before = slice ? system.CoreTiming().ExecutedCycles() : 0;
                const s64 downcount_before = system.CoreTiming().GetDowncount();
                hr = interface->RunThread(thread);
                if (slice) {
                    Kernel::Svc::ThreadContext context{};
                    interface->GetContext(context);
                    Core::Det::OnSlice(system, m_core_index, thread->GetThreadId(),
                                       system.CoreTiming().ExecutedCycles() - cycles_before,
                                       context.pc, context.lr, static_cast<u64>(hr),
                                       downcount_before);
                }
            }

            ExitContext(hr);
        }

        const bool step_completed = True(hr & Core::HaltReason::StepThread)
                                    && thread->GetStepState() == StepState::StepPerformed;
        const bool supervisor_call = !step_completed && True(hr & Core::HaltReason::SupervisorCall);
        const bool prefetch_abort = !step_completed && True(hr & Core::HaltReason::PrefetchAbort);
        const bool breakpoint = !step_completed && True(hr & Core::HaltReason::InstructionBreakpoint);
        const bool data_abort = !step_completed && True(hr & Core::HaltReason::DataAbort);
        const bool interrupt = !step_completed && True(hr & Core::HaltReason::BreakLoop);


        if (True(hr & Core::HaltReason::CodeCacheMiss)) {
            interface->ResolveCodeCacheMiss();
            return;
        }

        if (breakpoint || prefetch_abort || True(hr & Core::HaltReason::CodeGenerationFailure)) {
            if (breakpoint) {
                interface->RewindBreakpointInstruction();
                interface->GetContext(thread->GetContext());
            }
            if (system.DebuggerEnabled()) {
                system.GetDebugger().NotifyThreadStopped(thread);
            } else {
                interface->LogBacktrace(process);
            }
            if (prefetch_abort) {
                interface->ReportMemoryFault();
            }
            thread->RequestSuspend(kernel, SuspendType::Debug);
            return;
        }

        if (data_abort) {
            if (system.DebuggerEnabled()) {
                system.GetDebugger().NotifyThreadWatchpoint(thread, *interface->HaltedWatchpoint());
            }
            thread->RequestSuspend(kernel, SuspendType::Debug);
            return;
        }

        if (supervisor_call) {
            const u32 svc = interface->GetSvcNumber();
            if (svc >= Core::NvnHle::Thunk::SvcBase) {
                if (Core::NvnHle::Bridge::Handle(system, thread, *interface, svc)) {
                    return;
                }
            }
            if (svc == static_cast<u32>(Svc::SvcId::SleepThread) && process->Is64Bit()) {
                static const bool svc_trace = std::getenv("EDEN_NX2_SVC_TRACE") != nullptr;
                if (!svc_trace && !system.DebuggerEnabled() && !Core::SaveState::Enabled() &&
                    !Core::Det::Enabled() && !VideoCommon::Nx2Spikes::Counting() &&
                    Core::Trace::g_svc_hook.load(std::memory_order_relaxed) == nullptr) {
                    const s64 ns = static_cast<s64>(interface->GetSvcArgument(0));
                    if (ns <= 0) {
                        thread->SetEnteredKernel();
                        switch (static_cast<Svc::YieldType>(ns)) {
                        case Svc::YieldType::WithoutCoreMigration:
                            KScheduler::YieldWithoutCoreMigration(kernel);
                            break;
                        case Svc::YieldType::WithCoreMigration:
                            KScheduler::YieldWithCoreMigration(kernel);
                            break;
                        case Svc::YieldType::ToAnyThread:
                            KScheduler::YieldToAnyThread(kernel);
                            break;
                        default:
                            break;
                        }
                        return;
                    }
                }
            }
            Svc::Call(system, svc);
            return;
        }

        if (interrupt || m_is_single_core) {
            return;
        }
    }
}

void PhysicalCore::LoadContext(const KThread* thread) {
    auto* const process = thread->GetOwnerProcess();
    if (!process) {
        return;
    }

    auto* interface = process->GetArmInterface(m_core_index);
    if (interface) {
        interface->SetContext(thread->GetContext());
        interface->SetTpidrroEl0(GetInteger(thread->GetTlsAddress()));
        interface->SetWatchpointArray(&process->GetWatchpoints());
    }
}

void PhysicalCore::LoadSvcArguments(const KProcess& process, std::span<const uint64_t, 8> args) {
    process.GetArmInterface(m_core_index)->SetSvcArguments(args);
}

void PhysicalCore::SaveContext(KThread* thread) const {
    auto* const process = thread->GetOwnerProcess();
    if (!process) {
        return;
    }

    auto* interface = process->GetArmInterface(m_core_index);
    if (interface) {
        interface->GetContext(thread->GetContext());
    }
}

void PhysicalCore::SaveSvcArguments(KProcess& process, std::span<uint64_t, 8> args) const {
    process.GetArmInterface(m_core_index)->GetSvcArguments(args);
}

void PhysicalCore::CloneFpuStatus(KThread* dst) const {
    auto* process = dst->GetOwnerProcess();

    Svc::ThreadContext ctx{};
    process->GetArmInterface(m_core_index)->GetContext(ctx);

    dst->GetContext().fpcr = ctx.fpcr;
    dst->GetContext().fpsr = ctx.fpsr;
}

void PhysicalCore::LogBacktrace(KernelCore& kernel) {
    auto* process = GetCurrentProcessPointer(kernel);
    if (!process) {
        return;
    }

    auto* interface = process->GetArmInterface(m_core_index);
    if (interface) {
        interface->LogBacktrace(process);
    }
}

void PhysicalCore::Idle(KernelCore& kernel) {
    const Common::FrameStats::GuestIdleScope idle{m_core_index};
    static const long long spin_setting = [] {
        const char* text = std::getenv("EDEN_NX2_IDLE_SPIN_US");
        return text ? std::strtoll(text, nullptr, 10) : -1LL;
    }();
    long long spin_us = spin_setting;
    if (spin_us < 0) {
#ifdef __ANDROID__
        spin_us = 0;
#else
        const KProcess* process = kernel.ApplicationProcess();
        spin_us = 0;
        if (process != nullptr && process->IsSwitch2()) {
            spin_us = process->IsMkwDynamicFpsPatchApplied() && !Core::NvnHle::HleRunning() ? 20 : 100;
        }
#endif
    }
    if (KProcess* const process = kernel.ApplicationProcess()) {
        while (!m_is_interrupted.load(std::memory_order_acquire) &&
               process->CompileAhead(m_core_index)) {
        }
    }
    const auto spin = std::chrono::microseconds{spin_us};
    if (spin.count() > 0) {
        static constexpr bool idle_pause = true;
        const KProcess* process = kernel.ApplicationProcess();
        const bool pause = idle_pause && process != nullptr && process->IsSwitch2();
        const auto deadline = std::chrono::steady_clock::now() + spin;
        u32 spins = 0;
        while (!m_is_interrupted.load(std::memory_order_acquire)) {
            if ((spins++ & 31) == 0 && std::chrono::steady_clock::now() >= deadline) {
                break;
            }
            if (pause) {
                Common::CpuRelax();
            } else {
                std::this_thread::yield();
            }
        }
    }
    std::unique_lock lk{m_guard};
    m_is_sleeping_on_cv = true;
    m_on_interrupt.wait(lk, [this] { return m_is_interrupted.load(); });
    m_is_sleeping_on_cv = false;
}

bool PhysicalCore::IsInterrupted() const {
    return m_is_interrupted;
}

void PhysicalCore::Interrupt() {
    if (m_is_single_core && Core::Det::ModeActive() && !Core::Det::OnCpuThread()) {
        Core::Det::OnHostInterrupt(m_core_index);
        return;
    }

    bool notify;
    {
        std::scoped_lock lk{m_guard};

        auto* arm_interface = m_arm_interface;
        auto* thread = m_current_thread;

        m_is_interrupted = true;
        notify = m_is_sleeping_on_cv;

        if (arm_interface != nullptr) {
            arm_interface->SignalInterrupt(thread);
        }
    }

    if (notify) {
        m_on_interrupt.notify_one();
    }
}

void PhysicalCore::ClearInterrupt() {
    std::scoped_lock lk{m_guard};
    m_is_interrupted = false;
}

}
