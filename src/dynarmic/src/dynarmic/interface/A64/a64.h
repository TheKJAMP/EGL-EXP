// SPDX-FileCopyrightText: Copyright 2025 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

/* This file is part of the dynarmic project.
 * Copyright (c) 2018 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "dynarmic/interface/A64/config.h"
#include "dynarmic/interface/halt_reason.h"

namespace Dynarmic {
namespace A64 {

class Jit final {
public:
    explicit Jit(UserConfig conf);
    ~Jit();

    HaltReason Run();

    HaltReason Step();

    void ClearCache();

    void InvalidateCacheRange(std::uint64_t start_address, std::size_t length);

    void Reset();

    void HaltExecution(HaltReason hr = HaltReason::UserDefined1);

    void ClearHalt(HaltReason hr = HaltReason::UserDefined1);

    std::uint64_t GetSP() const;
    void SetSP(std::uint64_t value);

    std::uint64_t GetPC() const;
    void SetPC(std::uint64_t value);

    std::uint64_t GetRegister(std::size_t index) const;
    void SetRegister(size_t index, std::uint64_t value);

    std::array<std::uint64_t, 31> GetRegisters() const;
    void SetRegisters(const std::array<std::uint64_t, 31>& value);

    Vector GetVector(std::size_t index) const;
    void SetVector(std::size_t index, Vector value);

    std::array<Vector, 32> GetVectors() const;
    void SetVectors(const std::array<Vector, 32>& value);

    std::uint32_t GetFpcr() const;
    void SetFpcr(std::uint32_t value);

    std::uint32_t GetFpsr() const;
    void SetFpsr(std::uint32_t value);

    std::uint32_t GetPstate() const;
    void SetPstate(std::uint32_t value);

    void ClearExclusiveState();

    bool DropPredictedReturn();

    bool IsExecuting() const;

    bool CompileAhead(std::uint64_t descriptor);

    std::string Disassemble() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

}
}
