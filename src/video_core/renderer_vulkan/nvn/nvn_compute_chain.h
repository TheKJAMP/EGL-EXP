// SPDX-FileCopyrightText: Copyright 2026 Eglantine Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <cstddef>
#include <span>

#include "common/common_types.h"
#include "video_core/nvn/shader/nvn_descriptor_layout.h"
#include "video_core/upscaler.h"

namespace Vulkan::Nvn {

template <typename Resolve>
[[nodiscard]] VideoCore::Upscaler::ComputeChainEntry ComputeChainEntryOf(
    std::span<const VideoCommon::Nvn::DescriptorBinding> bindings, Resolve&& resolve) {
    using VideoCommon::Nvn::DescriptorKind;
    VideoCore::Upscaler::ComputeChainEntry entry;
    const auto add = [](std::span<u64> list, u64 serial) {
        for (u64& known : list) {
            if (known == serial) {
                return;
            }
            if (known == 0) {
                known = serial;
                return;
            }
        }
    };
    for (const auto& binding : bindings) {
        const bool image = binding.kind == DescriptorKind::StorageImage;
        if (!image && binding.kind != DescriptorKind::CombinedImageSampler) {
            continue;
        }
        const bool written = image && binding.is_written;
        const size_t limit = written ? entry.written.size() : entry.sampled.size();
        const u32 count = static_cast<u32>((std::min<size_t>)(binding.count, limit));
        for (u32 i = 0; i < count; ++i) {
            const u64 serial = resolve(binding, i);
            if (serial == 0) {
                continue;
            }
            if (written) {
                add(entry.written, serial);
            } else {
                add(entry.sampled, serial);
            }
        }
    }
    return entry;
}

}
