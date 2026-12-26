// SPDX-FileCopyrightText: Copyright 2026 Eglantine Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <span>
#include <string_view>

#include "common/common_types.h"

namespace Service::Nx2OotTime {

struct HookSite {
    std::string_view build_id;
    u64 delta_offset;
    u64 hook_offset;
    u32 hook_instruction;
};

inline constexpr HookSite LaunchHook{
    .build_id = "E0F3CCFAF50065AE4EA01EB5AEB13B1A45DA3348",
    .delta_offset = 0x3C461E0,
    .hook_offset = 0x6E6CC4,
    .hook_instruction = 0x14D57D48,
};

inline constexpr HookSite Version113Hook{
    .build_id = "B28817987AEBB30DD74F48B5868D084771B9FCFA",
    .delta_offset = 0x3C276C0,
    .hook_offset = 0x6A4038,
    .hook_instruction = 0x14D60DA3,
};

inline constexpr std::array HookSites{LaunchHook, Version113Hook};

[[nodiscard]] inline u64 FindDeltaOffset(std::span<const u8> image, std::string_view build_id) {
    for (const HookSite& site : HookSites) {
        u32 word = 0;
        if (!build_id.starts_with(site.build_id) ||
            image.size() < site.hook_offset + sizeof(word)) {
            continue;
        }
        std::memcpy(&word, image.data() + site.hook_offset, sizeof(word));
        if (word == site.hook_instruction) {
            return site.delta_offset;
        }
    }
    return 0;
}

class FrameDelta {
public:
    using Clock = std::chrono::steady_clock;

    [[nodiscard]] float Update(Clock::time_point now) {
        if (last != Clock::time_point{}) {
            const float seconds = std::chrono::duration<float>(now - last).count();
            last = now;
            if (seconds > StallSeconds) {
                return delta;
            }
            average_seconds += (seconds - average_seconds) * Smoothing;
        }
        last = now;
        const float measured = std::clamp(average_seconds * 60.0f, 1.0f, MaxDelta);
        delta = measured < SnapBelow ? 1.0f : measured;
        return delta;
    }

private:
    static constexpr float StallSeconds = 2.0f;
    static constexpr float Smoothing = 0.125f;
    static constexpr float MaxDelta = 3.0f;
    static constexpr float SnapBelow = 1.03f;

    Clock::time_point last{};
    float average_seconds = 1.0f / 60.0f;
    float delta = 1.0f;
};

}
