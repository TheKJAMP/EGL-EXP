// SPDX-FileCopyrightText: Copyright 2026 Eglantine Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "video_core/host_shaders/camera_motion_vectors_comp_spv.h"
#include "video_core/renderer_vulkan/nvn/nvn_camera_motion.h"
#include "video_core/renderer_vulkan/vk_shader_util.h"
#include "video_core/vulkan_common/vulkan_device.h"
#include "video_core/vulkan_common/vulkan_memory_allocator.h"

namespace Vulkan::Nvn {

namespace {

namespace Ocarina = VideoCommon::OcarinaUpscale;

constexpr u32 GroupSize = 8;
constexpr u32 MaxIdlePresents = 120;
constexpr std::chrono::milliseconds HistoryLifetime{250};
constexpr f32 CutCosine = 0.7f;

constexpr std::array<f32, 16> Identity{1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f,
                                       0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f};

constexpr VkImageSubresourceRange ColorRange{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};

struct PushConstants {
    std::array<f32, 16> reprojection;
    std::array<s32, 2> size;
};
static_assert(sizeof(PushConstants) == 72);

[[nodiscard]] bool SameShot(const CameraMotion::Floats& previous,
                            const CameraMotion::Floats& current) {
    f32 dot = 0.0f;
    f32 previous_length = 0.0f;
    f32 current_length = 0.0f;
    for (size_t i = 12; i < 15; ++i) {
        dot += previous[i] * current[i];
        previous_length += previous[i] * previous[i];
        current_length += current[i] * current[i];
    }
    return dot >= CutCosine * std::sqrt(previous_length * current_length);
}

struct Descriptors {
    vk::DescriptorPool pool;
    vk::DescriptorSets sets;
};

[[nodiscard]] Ocarina::Matrix ScreenOf(const CameraMotion::Draw& draw,
                                       const CameraMotion::Floats& view_projection) {
    const CameraMotion::Viewport& v = draw.viewport;
    const f32 offset = draw.depth_minus_one ? (v.min_depth + v.max_depth) * 0.5f : v.min_depth;
    const f32 scale = (v.max_depth - v.min_depth) * (draw.depth_minus_one ? 0.5f : 1.0f);
    return Ocarina::ScreenMatrix(
        Ocarina::ViewportMatrix(v.x, v.y, v.width, v.height, 1.0f, offset, scale), view_projection);
}

}

bool CameraMotion::Viewport::Covers(u32 target_width, u32 target_height) const noexcept {
    return std::abs(x) <= 0.5f && std::abs((std::min)(y, y + height)) <= 0.5f &&
           std::abs(width - static_cast<f32>(target_width)) <= 0.5f &&
           std::abs(std::abs(height) - static_cast<f32>(target_height)) <= 0.5f;
}

void CameraMotion::DropHistory() noexcept {
    jitter_ready = false;
    jitter_active = false;
    jitter_depth = 0;
    previous_view_projection.reset();
}

void CameraMotion::Disarm() noexcept {
    DropHistory();
    armed = false;
    idle_presents = 0;
    scenes.clear();
    camera = {};
    current.reset();
}

std::array<f32, 2> CameraMotion::Record(const Draw& draw) {
    const std::array<f32, 2> applied = jitter_active && draw.depth_size == jitter_depth_size
                                           ? jitter
                                           : std::array<f32, 2>{};
    auto scene = std::ranges::find_if(scenes, [&](const Scene& candidate) {
        return candidate.draw.depth == draw.depth && candidate.draw.viewport == draw.viewport &&
               candidate.jitter == applied && candidate.view_projection == camera.view_projection;
    });
    if (scene == scenes.end()) {
        if (scenes.size() < MaxScenes) {
            scene = scenes.emplace(scenes.end());
        } else {
            scene = std::ranges::min_element(scenes, {}, &Scene::draws);
        }
        *scene = Scene{draw, camera.view_projection, applied, 0};
    }
    ++scene->draws;
    return applied;
}

void CameraMotion::NoteClear(u64 depth) noexcept {
    if (jitter_ready && depth != 0 && depth == jitter_depth) {
        jitter_ready = false;
        jitter_active = true;
    }
}

std::optional<CameraMotion::Evaluation> CameraMotion::Begin(u32 width, u32 height,
                                                            Clock::time_point now) {
    current.reset();
    for (const Scene& scene : scenes) {
        if (scene.draw.viewport.Covers(width, height) &&
            (!current || scene.draws > current->draws)) {
            current = scene;
        }
    }
    if (!current) {
        return std::nullopt;
    }
    pending_time = now;
    std::optional<Floats> reprojection;
    if (previous_view_projection && now - last_evaluation <= HistoryLifetime &&
        SameShot(*previous_view_projection, current->view_projection)) {
        reprojection = Ocarina::Reprojection(ScreenOf(current->draw, *previous_view_projection),
                                             ScreenOf(current->draw, current->view_projection));
    }
    return Evaluation{
        .depth = current->draw.depth,
        .reprojection = reprojection.value_or(Identity),
        .jitter = current->jitter,
        .reset = !reprojection,
        .draws = current->draws,
    };
}

void CameraMotion::Finish(bool evaluated, u32 output_width) {
    if (!evaluated || !current) {
        DropHistory();
        current.reset();
        return;
    }
    unjittered_evaluations =
        current->jitter == std::array<f32, 2>{} ? unjittered_evaluations + 1 : 0;
    previous_view_projection = current->view_projection;
    last_evaluation = pending_time;
    jitter_depth = current->draw.depth;
    jitter_depth_size = current->draw.depth_size;
    const f32 ratio =
        static_cast<f32>(output_width) / (std::max)(current->draw.viewport.width, 1.0f);
    jitter = Ocarina::Jitter(++phase, Ocarina::JitterPhaseCount(ratio));
    jitter_ready = true;
    jitter_active = false;
    evaluated_since_present = true;
    scenes.clear();
    camera = {};
    current.reset();
}

void CameraMotion::OnPresent() noexcept {
    if (!armed) {
        return;
    }
    if (evaluated_since_present) {
        idle_presents = 0;
    } else {
        DropHistory();
        if (++idle_presents > MaxIdlePresents) {
            Disarm();
        }
    }
    evaluated_since_present = false;
    scenes.clear();
    camera = {};
}

CameraMotionPass::CameraMotionPass(const Device& device_, MemoryAllocator& allocator_)
    : device{device_}, allocator{allocator_} {
    const vk::Device& logical = device.GetLogical();
    shader = BuildShader(device, CAMERA_MOTION_VECTORS_COMP_SPV);
    sampler = logical.CreateSampler(VkSamplerCreateInfo{
        .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .magFilter = VK_FILTER_NEAREST,
        .minFilter = VK_FILTER_NEAREST,
        .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
        .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .mipLodBias = 0.0f,
        .anisotropyEnable = VK_FALSE,
        .maxAnisotropy = 1.0f,
        .compareEnable = VK_FALSE,
        .compareOp = VK_COMPARE_OP_NEVER,
        .minLod = 0.0f,
        .maxLod = 0.0f,
        .borderColor = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK,
        .unnormalizedCoordinates = VK_FALSE,
    });
    const auto binding = [](u32 index, VkDescriptorType type) {
        return VkDescriptorSetLayoutBinding{
            .binding = index,
            .descriptorType = type,
            .descriptorCount = 1,
            .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
            .pImmutableSamplers = nullptr,
        };
    };
    const std::array bindings{binding(0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
                              binding(1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE)};
    set_layout = logical.CreateDescriptorSetLayout({
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .bindingCount = static_cast<u32>(bindings.size()),
        .pBindings = bindings.data(),
    });
    const VkPushConstantRange range{
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
        .offset = 0,
        .size = sizeof(PushConstants),
    };
    layout = logical.CreatePipelineLayout({
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .setLayoutCount = 1,
        .pSetLayouts = set_layout.address(),
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &range,
    });
    pipeline = logical.CreateComputePipeline({
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .stage{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .module = *shader,
            .pName = "main",
            .pSpecializationInfo = nullptr,
        },
        .layout = *layout,
        .basePipelineHandle = VK_NULL_HANDLE,
        .basePipelineIndex = 0,
    });
}

std::shared_ptr<CameraMotionPass::Target> CameraMotionPass::Record(
    vk::CommandBuffer cmd, VkImageView depth, VkExtent2D size,
    const std::array<f32, 16>& reprojection, std::vector<std::shared_ptr<void>>& keepalive) {
    const vk::Device& logical = device.GetLogical();
    if (!target || target->extent.width < size.width || target->extent.height < size.height) {
        auto created = std::make_shared<Target>();
        created->extent = {
            (std::max)(size.width, target ? target->extent.width : 0u),
            (std::max)(size.height, target ? target->extent.height : 0u),
        };
        created->image = allocator.CreateImage(VkImageCreateInfo{
            .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .imageType = VK_IMAGE_TYPE_2D,
            .format = Format,
            .extent = {created->extent.width, created->extent.height, 1},
            .mipLevels = 1,
            .arrayLayers = 1,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .tiling = VK_IMAGE_TILING_OPTIMAL,
            .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
            .queueFamilyIndexCount = 0,
            .pQueueFamilyIndices = nullptr,
            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        });
        created->view = logical.CreateImageView(VkImageViewCreateInfo{
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .image = *created->image,
            .viewType = VK_IMAGE_VIEW_TYPE_2D,
            .format = Format,
            .components{},
            .subresourceRange = ColorRange,
        });
        target = std::move(created);
    }
    const std::array pool_sizes{
        VkDescriptorPoolSize{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1},
        VkDescriptorPoolSize{VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1},
    };
    auto descriptors = std::make_shared<Descriptors>();
    descriptors->pool = logical.CreateDescriptorPool({
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .maxSets = 1,
        .poolSizeCount = static_cast<u32>(pool_sizes.size()),
        .pPoolSizes = pool_sizes.data(),
    });
    descriptors->sets = descriptors->pool.Allocate({
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .pNext = nullptr,
        .descriptorPool = *descriptors->pool,
        .descriptorSetCount = 1,
        .pSetLayouts = set_layout.address(),
    });
    const VkDescriptorSet set = descriptors->sets[0];
    const VkDescriptorImageInfo depth_info{*sampler, depth, VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo motion_info{VK_NULL_HANDLE, *target->view, VK_IMAGE_LAYOUT_GENERAL};
    const auto write = [set](u32 binding, VkDescriptorType type,
                             const VkDescriptorImageInfo& info) {
        return VkWriteDescriptorSet{
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .pNext = nullptr,
            .dstSet = set,
            .dstBinding = binding,
            .dstArrayElement = 0,
            .descriptorCount = 1,
            .descriptorType = type,
            .pImageInfo = &info,
            .pBufferInfo = nullptr,
            .pTexelBufferView = nullptr,
        };
    };
    const std::array writes{write(0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, depth_info),
                            write(1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, motion_info)};
    logical.UpdateDescriptorSets(writes, {});

    const auto barrier = [&](VkAccessFlags source, VkAccessFlags destination,
                             VkImageLayout old_layout) {
        return VkImageMemoryBarrier{
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = source,
            .dstAccessMask = destination,
            .oldLayout = old_layout,
            .newLayout = VK_IMAGE_LAYOUT_GENERAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = *target->image,
            .subresourceRange = ColorRange,
        };
    };
    cmd.PipelineBarrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                        barrier(0, VK_ACCESS_SHADER_WRITE_BIT, VK_IMAGE_LAYOUT_UNDEFINED));
    cmd.BindPipeline(VK_PIPELINE_BIND_POINT_COMPUTE, *pipeline);
    cmd.BindDescriptorSets(VK_PIPELINE_BIND_POINT_COMPUTE, *layout, 0, set, {});
    const PushConstants push{
        .reprojection = reprojection,
        .size = {static_cast<s32>(size.width), static_cast<s32>(size.height)},
    };
    cmd.PushConstants(*layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
    cmd.Dispatch((size.width + GroupSize - 1) / GroupSize, (size.height + GroupSize - 1) / GroupSize,
                 1);
    cmd.PipelineBarrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                        0,
                        barrier(VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                                VK_IMAGE_LAYOUT_GENERAL));
    keepalive.push_back(target);
    keepalive.push_back(std::move(descriptors));
    return target;
}

}
