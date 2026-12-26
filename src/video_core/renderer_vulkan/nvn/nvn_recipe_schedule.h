// SPDX-FileCopyrightText: Copyright 2026 Eglantine Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <optional>
#include <set>
#include <span>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "common/common_types.h"
#include "video_core/renderer_vulkan/nvn/nvn_pipeline_cache.h"

namespace Vulkan::Nvn::Detail {

class RecipeSchedule {
public:
    using Hashes = std::array<u64, STAGE_COUNT>;

    struct Pick {
        size_t index;
        bool loaded;
    };

    explicit RecipeSchedule(std::vector<Hashes> recipes);

    void OnProgramLoaded(u64 hash, u64 batch);

    [[nodiscard]] std::optional<Pick> Next();

    [[nodiscard]] bool LoadedDone() const {
        return urgent.empty();
    }

private:
    static constexpr size_t OLDEST_FIRST = 32;

    std::vector<Hashes> recipes;
    std::vector<bool> taken;
    std::unordered_map<u64, std::vector<size_t>> by_program;
    std::unordered_set<u64> loaded;
    std::set<std::pair<u64, size_t>> urgent;
    size_t first{};
    size_t last{};
    bool earlier{true};
};

}
