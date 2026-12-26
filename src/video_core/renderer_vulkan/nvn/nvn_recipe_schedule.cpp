// SPDX-FileCopyrightText: Copyright 2026 Eglantine Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <limits>
#include <utility>

#include "video_core/renderer_vulkan/nvn/nvn_recipe_schedule.h"

namespace Vulkan::Nvn::Detail {

RecipeSchedule::RecipeSchedule(std::vector<Hashes> recipes_)
    : recipes{std::move(recipes_)}, taken(recipes.size()), last{recipes.size()} {
    for (size_t index = 0; index < recipes.size(); ++index) {
        for (const u64 hash : recipes[index]) {
            if (hash != 0) {
                by_program[hash].push_back(index);
            }
        }
    }
}

void RecipeSchedule::OnProgramLoaded(u64 hash, u64 batch) {
    if (hash == 0 || !loaded.insert(hash).second) {
        return;
    }
    const auto it = by_program.find(hash);
    if (it == by_program.end()) {
        return;
    }
    for (const size_t index : it->second) {
        if (!taken[index] && std::ranges::all_of(recipes[index], [this](u64 stage) {
                return stage == 0 || loaded.contains(stage);
            })) {
            urgent.emplace((std::numeric_limits<u64>::max)() - batch, index);
        }
    }
}

std::optional<RecipeSchedule::Pick> RecipeSchedule::Next() {
    while (!urgent.empty()) {
        const size_t index = urgent.begin()->second;
        urgent.erase(urgent.begin());
        if (!taken[index]) {
            taken[index] = true;
            return Pick{index, true};
        }
    }
    while (first < last) {
        const size_t index = first < OLDEST_FIRST || earlier ? first++ : --last;
        earlier = !earlier;
        if (!taken[index]) {
            taken[index] = true;
            return Pick{index, false};
        }
    }
    return std::nullopt;
}

}
