// SPDX-FileCopyrightText: Copyright 2026 Eglantine Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>

#if defined(ARCHITECTURE_x86_64)
#include <xmmintrin.h>
#endif

#include "common/common_types.h"
#include "core/hle/kernel/svc_types.h"
#include "core/hle/nvn/thunk_encoding.h"
#include "dynarmic/interface/A64/a64.h"

namespace Core {

#if defined(ARCHITECTURE_x86_64)
class HostFloatScope {
public:
    explicit HostFloatScope(u32 host_mxcsr) : guest_mxcsr{_mm_getcsr()} {
        _mm_setcsr(host_mxcsr);
    }
    ~HostFloatScope() {
        _mm_setcsr(guest_mxcsr);
    }
    HostFloatScope(const HostFloatScope&) = delete;
    HostFloatScope& operator=(const HostFloatScope&) = delete;

private:
    const u32 guest_mxcsr;
};

template <typename Direct>
bool RunNvnDirectCall(Dynarmic::A64::Jit& jit, u64 pc, u32 host_mxcsr, Direct&& direct) {
    constexpr size_t IntegerRegisters = 9;
    constexpr size_t VectorRegisters = 8;
    const auto registers = jit.GetRegisters();
    std::array<Dynarmic::A64::Vector, VectorRegisters> vectors;
    Kernel::Svc::ThreadContext ctx{};
    std::copy_n(registers.begin(), ctx.r.size(), ctx.r.begin());
    ctx.fp = registers[29];
    ctx.lr = registers[30];
    ctx.sp = jit.GetSP();
    ctx.pc = pc;
    ctx.pstate = jit.GetPstate();
    ctx.fpcr = jit.GetFpcr();
    for (size_t i = 0; i < VectorRegisters; ++i) {
        vectors[i] = jit.GetVector(i);
        ctx.v[i] = vectors[i];
    }
    {
        const HostFloatScope host_float{host_mxcsr};
        if (!direct(ctx)) {
            return false;
        }
    }
    for (size_t i = 0; i < IntegerRegisters; ++i) {
        if (ctx.r[i] != registers[i]) {
            jit.SetRegister(i, ctx.r[i]);
        }
    }
    for (size_t i = 0; i < VectorRegisters; ++i) {
        if (ctx.v[i] != vectors[i]) {
            jit.SetVector(i, ctx.v[i]);
        }
    }
    return true;
}
#endif

struct NoNvnDirectCall {
    bool operator()(u64) const {
        return false;
    }
};

template <typename ReadCode, typename Dispatch, typename Direct = NoNvnDirectCall>
bool TryNvnScalarSvc(Dynarmic::A64::Jit& jit, u32 svc, ReadCode&& read_code, Dispatch&& dispatch,
                     Direct&& direct = {}, bool keep_return_prediction = false) {
    const u64 pc = jit.GetPC();
    const u64 lr = jit.GetRegister(30);
    if ((lr & 3) != 0 || (lr >> 48) != 0 || pc < sizeof(u32) ||
        svc < NvnHle::Thunk::SvcBase || svc >= NvnHle::Thunk::SvcBase + NvnHle::Thunk::SlotCount) {
        return false;
    }
    std::array<u32, 4> words{};
    if (!read_code(pc - sizeof(u32), words) ||
        (words != NvnHle::Thunk::DirectSlotWords(svc - NvnHle::Thunk::SvcBase) &&
         words != NvnHle::Thunk::SlotWords(svc - NvnHle::Thunk::SvcBase))) {
        return false;
    }
    std::array<u64, 4> values{};
    for (size_t i = 0; i < values.size(); ++i) {
        values[i] = jit.GetRegister(i + 1);
    }
    u64 x0 = jit.GetRegister(0);
    if (dispatch(pc, x0, values)) {
        jit.SetRegister(0, x0);
    } else if (!direct(pc)) {
        return false;
    }
    if (keep_return_prediction) {
        jit.DropPredictedReturn();
    }
    jit.SetPC(lr);
    return true;
}

}
