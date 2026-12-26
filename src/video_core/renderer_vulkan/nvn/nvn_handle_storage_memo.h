// SPDX-FileCopyrightText: Copyright 2026 Eglantine Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <cstddef>

#include "common/common_types.h"

namespace Vulkan::Nvn {

template <typename Buffer, size_t Capacity = 8>
class HandleStorageMemo {
public:
    class Scope {
    public:
        Scope(HandleStorageMemo& memo_, const void* layout) : memo{memo_} {
            memo.owner = layout;
            memo.count = 0;
        }
        ~Scope() {
            memo.owner = nullptr;
            memo.count = 0;
        }
        Scope(const Scope&) = delete;
        Scope& operator=(const Scope&) = delete;

    private:
        HandleStorageMemo& memo;
    };

    template <typename Resolve>
    [[nodiscard]] Buffer Get(const void* layout, u32 stage, u32 index, Resolve&& resolve) {
        if (owner == nullptr || owner != layout) {
            return resolve();
        }
        for (size_t i = 0; i < count; ++i) {
            if (entries[i].stage == stage && entries[i].index == index) {
                return entries[i].buffer;
            }
        }
        const Buffer buffer = resolve();
        if (count < entries.size()) {
            entries[count++] = {stage, index, buffer};
        }
        return buffer;
    }

private:
    struct Entry {
        u32 stage{};
        u32 index{};
        Buffer buffer{};
    };

    std::array<Entry, Capacity> entries{};
    size_t count{};
    const void* owner{};
};

}
