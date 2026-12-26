// SPDX-FileCopyrightText: Copyright 2026 Eglantine Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <unordered_set>
#include <vector>

#include "common/common_types.h"

namespace Vulkan::Nvn {

[[nodiscard]] constexpr bool IsMovieNetworkProgram(const std::array<u32, 3>& thread_group,
                                                   bool uses_tensor) noexcept {
    return uses_tensor && thread_group[0] == 32;
}

class MovieNetwork {
public:
    static constexpr u64 GPU_BUDGET_NS = 8'000'000;
    static constexpr size_t GPU_SAMPLES = 9;

    [[nodiscard]] bool Runs(u64 program) const {
        return !too_slow.load(std::memory_order_relaxed) && ready.contains(program);
    }

    void Begin(u64 program, bool program_ready) {
        chain.clear();
        chain_ready = true;
        Note(program, program_ready);
    }

    void Note(u64 program, bool program_ready) {
        chain.push_back(program);
        chain_ready = chain_ready && program_ready;
    }

    [[nodiscard]] bool Finish(u64 program, bool program_ready) {
        if (chain.empty()) {
            return false;
        }
        Note(program, program_ready);
        const bool complete = chain_ready && !too_slow.load(std::memory_order_relaxed);
        if (complete) {
            first = chain.front();
            last = chain.back();
            ready.insert(chain.begin(), chain.end());
        }
        chain.clear();
        return complete;
    }

    [[nodiscard]] bool Starts(u64 program) const {
        return Runs(program) && program == first;
    }

    [[nodiscard]] bool Ends(u64 program) const {
        return Runs(program) && program == last;
    }

    void Reset() {
        ready.clear();
        chain.clear();
        first = 0;
        last = 0;
    }

    [[nodiscard]] u64 NoteGpuTime(u64 ns) {
        samples[sample_count++] = ns;
        if (sample_count < GPU_SAMPLES) {
            return 0;
        }
        sample_count = 0;
        const auto middle = samples.begin() + GPU_SAMPLES / 2;
        std::nth_element(samples.begin(), middle, samples.end());
        if (*middle > GPU_BUDGET_NS) {
            too_slow.store(true, std::memory_order_relaxed);
        }
        return *middle;
    }

    [[nodiscard]] bool TooSlow() const {
        return too_slow.load(std::memory_order_relaxed);
    }

private:
    std::unordered_set<u64> ready;
    std::vector<u64> chain;
    u64 first{};
    u64 last{};
    bool chain_ready{};
    std::array<u64, GPU_SAMPLES> samples{};
    size_t sample_count{};
    std::atomic<bool> too_slow{};
};

}
