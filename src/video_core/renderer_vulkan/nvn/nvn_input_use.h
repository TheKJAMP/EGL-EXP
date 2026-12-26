// SPDX-FileCopyrightText: Copyright 2026 Eglantine Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>

#include "common/common_types.h"
#include "video_core/renderer_vulkan/nvn/nvn_pipeline_cache.h"

namespace Shader::IR {
struct Program;
}

namespace Vulkan::Nvn {

struct InputUse {
    u32 integers{};
    u32 floats{};

    [[nodiscard]] static InputUse Of(const Shader::IR::Program& program);

    bool Correct(std::array<u8, MAX_VERTEX_ATTRIBUTES>& types) const;
    void FillMissing(std::array<u8, MAX_VERTEX_ATTRIBUTES>& types) const;
};

}
