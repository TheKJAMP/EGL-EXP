// SPDX-FileCopyrightText: Copyright 2026 Eglantine Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <chrono>
#include <memory>
#include <optional>
#include <vector>

#include "common/common_types.h"
#include "video_core/ocarina_upscale.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan {
class Device;
class MemoryAllocator;
}

namespace Vulkan::Nvn {

class CameraMotion {
public:
    using Clock = std::chrono::steady_clock;
    using Floats = std::array<f32, 16>;

    struct Viewport {
        f32 x{};
        f32 y{};
        f32 width{};
        f32 height{};
        f32 min_depth{};
        f32 max_depth{1.0f};

        [[nodiscard]] bool Covers(u32 target_width, u32 target_height) const noexcept;
        [[nodiscard]] bool operator==(const Viewport&) const noexcept = default;
    };

    struct Draw {
        u64 depth{};
        std::array<u32, 2> depth_size{};
        u64 camera{};
        Viewport viewport{};
        bool depth_minus_one{};
    };

    struct Evaluation {
        u64 depth{};
        Floats reprojection{};
        std::array<f32, 2> jitter{};
        bool reset{};
        u32 draws{};
    };

    [[nodiscard]] bool Armed() const noexcept {
        return armed;
    }
    void Arm() noexcept {
        armed = true;
    }
    void Disarm() noexcept;

    template <typename Read>
    [[nodiscard]] std::array<f32, 2> NoteDraw(const Draw& draw, Read&& read) {
        if (draw.depth == 0 || draw.camera == 0) {
            return {};
        }
        if (draw.camera != camera.address) {
            Floats projection;
            camera.address = draw.camera;
            camera.perspective =
                read(VideoCommon::OcarinaUpscale::ProjectionOffset, projection) &&
                VideoCommon::OcarinaUpscale::IsPerspective(projection) &&
                read(VideoCommon::OcarinaUpscale::ViewProjectionOffset, camera.view_projection);
        }
        return camera.perspective ? Record(draw) : std::array<f32, 2>{};
    }

    void NoteClear(u64 depth) noexcept;
    [[nodiscard]] u32 UnjitteredEvaluations() const noexcept {
        return unjittered_evaluations;
    }

    [[nodiscard]] std::optional<Evaluation> Begin(u32 width, u32 height, Clock::time_point now);
    void Finish(bool evaluated, u32 output_width);
    void OnPresent() noexcept;

private:
    struct Scene {
        Draw draw{};
        Floats view_projection{};
        std::array<f32, 2> jitter{};
        u32 draws{};
    };
    struct Camera {
        u64 address{};
        bool perspective{};
        Floats view_projection{};
    };

    [[nodiscard]] std::array<f32, 2> Record(const Draw& draw);
    void DropHistory() noexcept;

    static constexpr size_t MaxScenes = 16;

    bool armed{};
    bool evaluated_since_present{};
    bool jitter_ready{};
    bool jitter_active{};
    u32 phase{};
    u32 idle_presents{};
    u32 unjittered_evaluations{};
    std::array<f32, 2> jitter{};
    u64 jitter_depth{};
    std::array<u32, 2> jitter_depth_size{};
    std::vector<Scene> scenes;
    Camera camera{};
    std::optional<Scene> current;
    std::optional<Floats> previous_view_projection;
    Clock::time_point pending_time{};
    Clock::time_point last_evaluation{};
};

class CameraMotionPass {
public:
    static constexpr VkFormat Format = VK_FORMAT_R16G16_SFLOAT;

    struct Target {
        vk::Image image;
        vk::ImageView view;
        VkExtent2D extent{};
    };

    CameraMotionPass(const Device& device, MemoryAllocator& allocator);

    [[nodiscard]] std::shared_ptr<Target> Record(vk::CommandBuffer cmd, VkImageView depth,
                                                 VkExtent2D size,
                                                 const std::array<f32, 16>& reprojection,
                                                 std::vector<std::shared_ptr<void>>& keepalive);

private:
    const Device& device;
    MemoryAllocator& allocator;
    vk::ShaderModule shader;
    vk::Sampler sampler;
    vk::DescriptorSetLayout set_layout;
    vk::PipelineLayout layout;
    vk::Pipeline pipeline;
    std::shared_ptr<Target> target;
};

}
