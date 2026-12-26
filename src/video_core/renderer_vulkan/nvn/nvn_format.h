// SPDX-FileCopyrightText: Copyright 2026 Vortex727 (FUKKO)
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <optional>
#include <string>

#include "common/common_types.h"
#include "common/settings_enums.h"
#include "video_core/surface.h"
#include "video_core/textures/astc.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan {
class Device;
}

namespace Vulkan::Nvn {

[[nodiscard]] std::optional<VideoCore::Surface::PixelFormat> NvnToPixelFormat(s32 nvn_format);

[[nodiscard]] constexpr bool IsAstc8x8(VideoCore::Surface::PixelFormat format) {
    using VideoCore::Surface::PixelFormat;
    return format == PixelFormat::ASTC_2D_8X8_UNORM || format == PixelFormat::ASTC_2D_8X8_SRGB;
}

struct HostFormat {
    VkFormat format{VK_FORMAT_UNDEFINED};
    VideoCore::Surface::PixelFormat pixel_format{};
    bool attachable{};
    bool storage{};
    bool needs_transcode{};
    bool bc_standin{};
    bool depth{};
    bool stencil{};
    bool guest_layout_differs{};
    VkFormat storage_view{VK_FORMAT_UNDEFINED};
    bool storage_alias{};
};

[[nodiscard]] VkFormat SameSizeUintFormat(u32 bytes);

[[nodiscard]] VkFormat SrgbStorageViewFormat(VkFormat format);

[[nodiscard]] std::optional<HostFormat> ResolveHostFormat(const Device& device, s32 nvn_format);

enum class AstcStandin : u8 { Rgba8, Bc1, Bc3, Bc7, Bc4, Bc5 };
inline constexpr size_t ASTC_STANDIN_COUNT = 6;

[[nodiscard]] AstcStandin ChooseAstcStandin(const char* environment,
                                            Settings::AstcRecompression setting);

[[nodiscard]] const char* AstcStandinName(AstcStandin standin);

struct SmartBc {
    bool enabled{};
    bool bc1{};
    bool bc45{};
    bool refine{};
    bool bc7{};
};

[[nodiscard]] SmartBc ParseSmartBc(AstcStandin standin, bool setting, const char* smart,
                                   const char* bc1, const char* bc45, const char* refine);

[[nodiscard]] std::string SmartBcName(const SmartBc& smart);

[[nodiscard]] AstcStandin SmartStandinFor(Tegra::Texture::ASTC::Channels channels, bool srgb,
                                          const SmartBc& smart);

[[nodiscard]] bool StandinHolds(AstcStandin standin, Tegra::Texture::ASTC::Channels channels);

[[nodiscard]] HostFormat ToBcStandin(const HostFormat& host, AstcStandin standin);

[[nodiscard]] AstcStandin BcStandinOf(const HostFormat& host);

[[nodiscard]] u32 BcStandinBlockBytes(const HostFormat& host);

[[nodiscard]] bool ViewsBcStandin(VkFormat format, VkFormat standin);

[[nodiscard]] VkFormat StandinViewFormat(const HostFormat& texture, const HostFormat& storage);

[[nodiscard]] std::array<VkComponentSwizzle, 4> ComposeStandinSwizzle(
    const std::array<VkComponentSwizzle, 4>& guest, AstcStandin standin);

}
