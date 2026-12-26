// SPDX-FileCopyrightText: Copyright 2026 Vortex727 (FUKKO)
// SPDX-License-Identifier: GPL-3.0-or-later


#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <set>
#include <string>
#include <string_view>

#include <fmt/format.h>

#include "common/boot_counter.h"
#include "common/logging.h"
#include "common/settings.h"
#include "video_core/host_shaders/blit_color_srgb_to_linear_frag_spv.h"
#include "video_core/host_shaders/full_screen_triangle_vert_spv.h"
#include "video_core/renderer_vulkan/nvn/nvn_command_stream.h"
#include "video_core/renderer_vulkan/nvn/nvn_compute_chain.h"
#include "video_core/renderer_vulkan/nvn/nvn_draw.h"
#include "video_core/renderer_vulkan/nvn/nvn_format.h"
#ifdef EGLANTINE_STREAMLINE
#include "video_core/renderer_vulkan/nvn/nvn_game_dlss.h"
#endif
#include "video_core/legends_za_upscale.h"
#include "video_core/renderer_vulkan/present/fsr.h"
#include "video_core/renderer_vulkan/vk_shader_util.h"
#include "video_core/surface.h"
#include "video_core/upscaler.h"
#include "video_core/vulkan_common/cooperative_matrix.h"

namespace Vulkan::Nvn {

namespace {

constexpr u32 CameraMotionViewport = 0x4E445352;

void TimeUpscale(std::optional<GpuProf::Scope>& scope, GpuProf::Flight* flight, DrawHost& host,
                 u64 part, u32 width, u32 height) {
    scope.reset();
    if (flight != nullptr) {
        scope.emplace(flight, host.HostCmd(),
                      GpuProf::Tag{.kind = GpuProf::Kind::Copy,
                                   .count = 1,
                                   .hash_a = part,
                                   .width = width,
                                   .height = height});
    }
}

void LogUpscaleStage(std::string_view what, const char* stage) {
    static Common::BootCounter boot;
    static std::set<std::pair<std::string, std::string>> logged;
    if (boot.First()) {
        logged.clear();
    }
    if (logged.emplace(what, stage).second) {
        LOG_INFO(Render_Vulkan, "[nvn] {} replaced by {} stage", what, stage);
    }
}

void LogNetworkReplacement(const char* stage, const VideoCore::Upscaler::Rect& input,
                           const VideoCore::Upscaler::Rect& output, std::string_view basis,
                           bool decodes_srgb) {
    static Common::BootCounter boot;
    static std::set<std::string> logged;
    if (boot.First()) {
        logged.clear();
    }
    std::string line = fmt::format("NDSR upscale replaced by {} (input {}x{} -> {}x{} {}", stage,
                                   input.width, input.height, output.width, output.height, basis);
    if (decodes_srgb) {
        line += ", sRGB decode";
    }
    line += ')';
    if (logged.insert(line).second) {
        LOG_INFO(Render_Vulkan, "[nvn] {}", line);
    }
}

void LogMovieReplacement(const char* stage, const VideoCore::Upscaler::Rect& input,
                         const VideoCore::Upscaler::Rect& output, VkFormat in_fmt,
                         VkFormat out_fmt) {
    static Common::BootCounter boot;
    static std::set<std::string> logged;
    if (boot.First()) {
        logged.clear();
    }
    std::string line = fmt::format(
        "movie upscale network replaced by {} (input {}x{} fmt {} -> {}x{} fmt {})", stage,
        input.width, input.height, static_cast<u32>(in_fmt), output.width, output.height,
        static_cast<u32>(out_fmt));
    if (logged.insert(line).second) {
        LOG_INFO(Render_Vulkan, "[nvn] {}", line);
    }
}

[[nodiscard]] u32 LevelSize(u32 size, u32 level) {
    return (std::max)(size >> level, 1u);
}

void NoteUpscale(Context::Impl& impl, const auto& job, const char* stage) {
    using VideoCore::GameFrameSize::Stage;
    const bool keep_scene_stage = !impl.game_dlss_outputs.empty() && !job.game_dlss;
    impl.ndsr_upscaled_since_present = true;
    if (job.game_dlss) {
        impl.game_dlss_outputs.push_back(job.output_rect);
    }
    const std::string_view name{stage};
    if (!keep_scene_stage) {
        impl.dlss_upscaled_since_present = name.starts_with("DLSS") || name.starts_with("DLAA");
        impl.upscaled_stage = name.starts_with("DLSS") ? Stage::Dlss
                              : name.starts_with("DLAA") ? Stage::Dlaa
                              : name.starts_with("FSR 3") ? Stage::Fsr3
                              : name.starts_with("FSR1") ? Stage::Fsr1
                                                         : Stage::Bilinear;
        impl.upscaled_input_width = job.input_rect.width;
        impl.upscaled_input_height = job.input_rect.height;
        const u64 size = u64{job.input_rect.width} << 32 | job.input_rect.height;
        const u64 previous = impl.stats.render_size.exchange(size, std::memory_order_relaxed);
        if (previous != 0 && previous != size) {
            impl.stats.render_size_changes.fetch_add(1, std::memory_order_relaxed);
        }
    }
    impl.upscaled_output_width = job.output_rect.width;
    impl.upscaled_output_height = job.output_rect.height;
}

[[nodiscard]] VkFormat ViewFormat(const Texture& texture, VkFormat requested) {
    return requested != VK_FORMAT_UNDEFINED ? requested : texture.host.format;
}

struct UpscaleDecodePushConstants {
    std::array<f32, 2> tex_scale;
    std::array<f32, 2> tex_offset;
};
static_assert(sizeof(UpscaleDecodePushConstants) == 16);

struct UpscaleDecodeDescriptors {
    vk::DescriptorPool pool;
    vk::DescriptorSets sets;
};

}

UpscaleDecodePipelines::UpscaleDecodePipelines(const Device& device) {
    vert = BuildShader(device, FULL_SCREEN_TRIANGLE_VERT_SPV);
    frag = BuildShader(device, BLIT_COLOR_SRGB_TO_LINEAR_FRAG_SPV);
    const VkDescriptorSetLayoutBinding binding{
        .binding = 0,
        .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        .descriptorCount = 1,
        .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
        .pImmutableSamplers = nullptr,
    };
    set_layout = device.GetLogical().CreateDescriptorSetLayout({
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .bindingCount = 1,
        .pBindings = &binding,
    });
    const VkPushConstantRange range{
        .stageFlags = VK_SHADER_STAGE_VERTEX_BIT,
        .offset = 0,
        .size = sizeof(UpscaleDecodePushConstants),
    };
    layout = device.GetLogical().CreatePipelineLayout({
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .setLayoutCount = 1,
        .pSetLayouts = set_layout.address(),
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &range,
    });
}

VkPipeline UpscaleDecodePipelines::Get(const Device& device, VkRenderPass render_pass) {
    for (auto& [existing, pipeline] : pipelines) {
        if (existing == render_pass) {
            return *pipeline;
        }
    }
    const std::array<VkPipelineShaderStageCreateInfo, 2> stages{{
        {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .stage = VK_SHADER_STAGE_VERTEX_BIT,
            .module = *vert,
            .pName = "main",
            .pSpecializationInfo = nullptr,
        },
        {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
            .module = *frag,
            .pName = "main",
            .pSpecializationInfo = nullptr,
        },
    }};
    const VkPipelineVertexInputStateCreateInfo vertex_input{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .vertexBindingDescriptionCount = 0,
        .pVertexBindingDescriptions = nullptr,
        .vertexAttributeDescriptionCount = 0,
        .pVertexAttributeDescriptions = nullptr,
    };
    const VkPipelineInputAssemblyStateCreateInfo input_assembly{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
        .primitiveRestartEnable = VK_FALSE,
    };
    const VkPipelineViewportStateCreateInfo viewport{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .viewportCount = 1,
        .pViewports = nullptr,
        .scissorCount = 1,
        .pScissors = nullptr,
    };
    const VkPipelineRasterizationStateCreateInfo rasterization{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .depthClampEnable = VK_FALSE,
        .rasterizerDiscardEnable = VK_FALSE,
        .polygonMode = VK_POLYGON_MODE_FILL,
        .cullMode = VK_CULL_MODE_NONE,
        .frontFace = VK_FRONT_FACE_CLOCKWISE,
        .depthBiasEnable = VK_FALSE,
        .depthBiasConstantFactor = 0.0f,
        .depthBiasClamp = 0.0f,
        .depthBiasSlopeFactor = 0.0f,
        .lineWidth = 1.0f,
    };
    const VkPipelineMultisampleStateCreateInfo multisample{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
        .sampleShadingEnable = VK_FALSE,
        .minSampleShading = 0.0f,
        .pSampleMask = nullptr,
        .alphaToCoverageEnable = VK_FALSE,
        .alphaToOneEnable = VK_FALSE,
    };
    const VkPipelineColorBlendAttachmentState attachment{
        .blendEnable = VK_FALSE,
        .srcColorBlendFactor = VK_BLEND_FACTOR_ONE,
        .dstColorBlendFactor = VK_BLEND_FACTOR_ZERO,
        .colorBlendOp = VK_BLEND_OP_ADD,
        .srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE,
        .dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO,
        .alphaBlendOp = VK_BLEND_OP_ADD,
        .colorWriteMask = 0xf,
    };
    const VkPipelineColorBlendStateCreateInfo blend{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .logicOpEnable = VK_FALSE,
        .logicOp = VK_LOGIC_OP_COPY,
        .attachmentCount = 1,
        .pAttachments = &attachment,
        .blendConstants = {0.0f, 0.0f, 0.0f, 0.0f},
    };
    static constexpr std::array dynamic_states{VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    const VkPipelineDynamicStateCreateInfo dynamic{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .dynamicStateCount = static_cast<u32>(dynamic_states.size()),
        .pDynamicStates = dynamic_states.data(),
    };
    vk::Pipeline pipeline = device.GetLogical().CreateGraphicsPipeline({
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .stageCount = static_cast<u32>(stages.size()),
        .pStages = stages.data(),
        .pVertexInputState = &vertex_input,
        .pInputAssemblyState = &input_assembly,
        .pTessellationState = nullptr,
        .pViewportState = &viewport,
        .pRasterizationState = &rasterization,
        .pMultisampleState = &multisample,
        .pDepthStencilState = nullptr,
        .pColorBlendState = &blend,
        .pDynamicState = &dynamic,
        .layout = *layout,
        .renderPass = render_pass,
        .subpass = 0,
        .basePipelineHandle = VK_NULL_HANDLE,
        .basePipelineIndex = 0,
    });
    pipelines.emplace_back(render_pass, std::move(pipeline));
    return *pipelines.back().second;
}

bool DrawContext::EvaluateDlss(const UpscaleJob& job, bool dlaa,
                               const VideoCore::Upscaler::Rect* input_rect_override) {
#ifdef EGLANTINE_STREAMLINE
    if (impl.game_dlss_failed || (job.host_inputs && !job.camera_motion) ||
        job.depth.texture == nullptr ||
        (job.motion_vectors.texture == nullptr && !job.camera_motion) || !GameDlss::Available()) {
        return false;
    }
    const VideoCore::Upscaler::Rect input_rect =
        input_rect_override != nullptr ? *input_rect_override : job.input_rect;
    const VkExtent2D render{input_rect.width, input_rect.height};
    const VkExtent2D output{job.output_rect.width, job.output_rect.height};
    const auto image_of = [&](const UpscaleImage& image, u32 width, u32 height) {
        GameDlss::Image out{};
        if (image.texture == nullptr) {
            return out;
        }
        const Storage& storage = *image.texture->storage;
        const VkImageAspectFlags aspect =
            (storage.aspect & VK_IMAGE_ASPECT_DEPTH_BIT) != 0
                ? VkImageAspectFlags{VK_IMAGE_ASPECT_DEPTH_BIT}
                : VkImageAspectFlags{VK_IMAGE_ASPECT_COLOR_BIT};
        const ViewKey key{
            .format = ViewFormat(*image.texture, image.format),
            .type = VK_IMAGE_VIEW_TYPE_2D,
            .aspect = aspect,
            .base_level = image.level,
            .levels = 1,
            .base_layer = image.layer,
            .layers = 1,
        };
        if (!image.texture->storage->FormatListAllows(key.format) ||
            image.texture->storage->pending_unrestricted_formats) {
            host->HostUpgradeImageCaps(*image.texture->storage, false, true);
        }
        out.view = resources.GetView(*image.texture, key);
        if (!out.view) {
            return out;
        }
        out.image = *storage.image;
        out.format = key.format;
        out.width = LevelSize(image.texture->desc.width, image.level);
        out.height = LevelSize(image.texture->desc.height, image.level);
        out.x = image.x;
        out.y = image.y;
        out.rect_width = width;
        out.rect_height = height;
        return out;
    };
    GameDlss::Request request{};
    request.color = image_of(job.input, render.width, render.height);
    request.color.x = input_rect.x;
    request.color.y = input_rect.y;
    request.depth = image_of(job.depth, render.width, render.height);
    request.motion_vectors =
        image_of(job.motion_vectors, job.motion_width != 0 ? job.motion_width : render.width,
                 job.motion_height != 0 ? job.motion_height : render.height);
    if (job.camera_motion) {
        request.motion_vectors = {
            .image = *job.camera_motion->image,
            .view = *job.camera_motion->view,
            .format = CameraMotionPass::Format,
            .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT,
            .width = job.camera_motion->extent.width,
            .height = job.camera_motion->extent.height,
            .rect_width = render.width,
            .rect_height = render.height,
        };
    }
    request.exposure = image_of(job.exposure, 1, 1);
    request.bias = image_of(job.bias, render.width, render.height);
    if (request.color.image == VK_NULL_HANDLE || request.depth.image == VK_NULL_HANDLE ||
        request.motion_vectors.image == VK_NULL_HANDLE) {
        return false;
    }

    constexpr VkFormat TargetFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
    constexpr VkImageUsageFlags TargetUsage =
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
        VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    constexpr VkImageSubresourceRange TargetRange{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    Context::Impl::GameDlssViewport& state = impl.game_dlss[job.viewport];
    const u32 evaluation = impl.game_dlss_evaluations++;
    bool reset = job.reset;
    const bool new_target = !state.target || state.output.width != output.width ||
                            state.output.height != output.height;
    const bool new_render =
        state.render.width != render.width || state.render.height != render.height;
    if (new_target || (new_render && !job.camera_motion)) {
        LOG_INFO(Render_Vulkan,
                 "[nvn] game DLSS (Streamline) network {}: {}x{} -> {}x{}{}{}{}, motion vectors "
                 "{}x{}",
                 job.viewport, render.width, render.height, output.width, output.height,
                 dlaa ? " DLAA" : "", job.hdr_color ? " HDR" : " LDR",
                 job.depth_inverted ? " inverted depth" : "", request.motion_vectors.rect_width,
                 request.motion_vectors.rect_height);
        reset = true;
    }
    if (new_target) {
        auto target = std::make_shared<Context::Impl::GameDlssTarget>();
        target->image = impl.allocator->CreateImage(VkImageCreateInfo{
            .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .imageType = VK_IMAGE_TYPE_2D,
            .format = TargetFormat,
            .extent = {output.width, output.height, 1},
            .mipLevels = 1,
            .arrayLayers = 1,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .tiling = VK_IMAGE_TILING_OPTIMAL,
            .usage = TargetUsage,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
            .queueFamilyIndexCount = 0,
            .pQueueFamilyIndices = nullptr,
            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        });
        target->view = impl.device.GetLogical().CreateImageView(VkImageViewCreateInfo{
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .image = *target->image,
            .viewType = VK_IMAGE_VIEW_TYPE_2D,
            .format = TargetFormat,
            .components{},
            .subresourceRange = TargetRange,
        });
        state.target = std::move(target);
    }
    state.render = render;
    state.output = output;
    state.last_evaluation = evaluation;
    if (impl.game_dlss.size() > 8) {
        for (auto it = impl.game_dlss.begin(); it != impl.game_dlss.end();) {
            if (evaluation - it->second.last_evaluation > 600) {
                GameDlss::FreeViewport(it->first);
                it = impl.game_dlss.erase(it);
            } else {
                ++it;
            }
        }
    }
    const std::shared_ptr<Context::Impl::GameDlssTarget> target = impl.game_dlss[job.viewport].target;
    host->HostFlight().keepalive.push_back(target);

    const auto target_barrier = [&](VkAccessFlags src_access, VkAccessFlags dst_access,
                                    VkImageLayout old_layout) {
        return VkImageMemoryBarrier{
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = src_access,
            .dstAccessMask = dst_access,
            .oldLayout = old_layout,
            .newLayout = VK_IMAGE_LAYOUT_GENERAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = *target->image,
            .subresourceRange = TargetRange,
        };
    };
    std::optional<GpuProf::Scope> timed;
    TimeUpscale(timed, ProfFlight(), *host, GpuProf::SUB_UPSCALE_INPUT, render.width,
                render.height);
    for (const UpscaleImage* image :
         {&job.input, &job.depth, &job.motion_vectors, &job.exposure, &job.bias}) {
        if (image->texture != nullptr) {
            host->HostTransition(*image->texture->storage, VK_IMAGE_LAYOUT_GENERAL);
        }
    }
    host->HostFlushBarrier();
    const vk::CommandBuffer cmd = host->HostCmd();
    cmd.PipelineBarrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                        0,
                        target_barrier(0, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                                       VK_IMAGE_LAYOUT_UNDEFINED));

    request.output.image = *target->image;
    request.output.view = *target->view;
    request.output.format = TargetFormat;
    request.output.usage = TargetUsage;
    request.output.width = output.width;
    request.output.height = output.height;
    request.output.rect_width = output.width;
    request.output.rect_height = output.height;
    request.viewport = job.viewport;
    request.frame_index = evaluation;
    request.jitter[0] = job.jitter[0];
    request.jitter[1] = job.jitter[1];
    request.motion_scale[0] =
        job.camera_motion ? 1.0f / static_cast<f32>(render.width) : job.motion_scale[0];
    request.motion_scale[1] =
        job.camera_motion ? 1.0f / static_cast<f32>(render.height) : job.motion_scale[1];
    request.pre_exposure = job.pre_exposure;
    request.dlaa = dlaa;
    request.dynamic_resolution = job.camera_motion != nullptr;
    request.reset = reset;
    request.depth_inverted = job.depth_inverted;
    const auto colour = VideoCore::Upscaler::DescribeDlssColour(
        job.host_inputs ? VideoCore::Upscaler::REPLACEMENT_DLSS_COLOUR : 0, job.hdr_color, job.auto_exposure,
        request.exposure.image != VK_NULL_HANDLE);
    request.hdr_color = colour.hdr;
    request.auto_exposure = colour.auto_exposure;
    request.motion_vectors_jittered = job.motion_vectors_jittered;
    TimeUpscale(timed, ProfFlight(), *host, GpuProf::SUB_UPSCALE_RUN, output.width,
                output.height);
    CommandStream::Drain();
    const bool evaluated = GameDlss::Evaluate(*cmd, request);
    bound_pipeline = VK_NULL_HANDLE;
    if (!evaluated) {
        impl.game_dlss_failed = true;
        return false;
    }

    TimeUpscale(timed, ProfFlight(), *host, GpuProf::SUB_UPSCALE_OUTPUT, output.width,
                output.height);
    cmd.PipelineBarrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                        target_barrier(VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                                       VK_IMAGE_LAYOUT_GENERAL));
    Texture& output_texture = *job.output.texture;
    host->HostTransition(*output_texture.storage, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    host->HostFlushBarrier();
    const VkImageBlit region{
        .srcSubresource = VkImageSubresourceLayers{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
        .srcOffsets = {{0, 0, 0},
                       {static_cast<s32>(output.width), static_cast<s32>(output.height), 1}},
        .dstSubresource = VkImageSubresourceLayers{VK_IMAGE_ASPECT_COLOR_BIT, job.output.level,
                                                   job.output.layer, 1},
        .dstOffsets = {{static_cast<s32>(job.output_rect.x), static_cast<s32>(job.output_rect.y),
                        0},
                       {static_cast<s32>(job.output_rect.x + output.width),
                        static_cast<s32>(job.output_rect.y + output.height), 1}},
    };
    host->HostCmd().BlitImage(*target->image, VK_IMAGE_LAYOUT_GENERAL, *output_texture.storage->image,
                              VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, region, VK_FILTER_NEAREST);
    host->HostTransition(*output_texture.storage, VK_IMAGE_LAYOUT_GENERAL);
    host->HostNoteTouched(output_texture.storage);
    return true;
#else
    static_cast<void>(job);
    static_cast<void>(dlaa);
    static_cast<void>(input_rect_override);
    return false;
#endif
}

bool DrawContext::EvaluateFsr3(const UpscaleJob& job,
                               const VideoCore::Upscaler::Rect* input_rect_override) {
    if (impl.game_fsr3_failed || (!job.camera_motion && (!job.game_dlss || job.host_inputs)) ||
        job.depth.texture == nullptr ||
        (job.motion_vectors.texture == nullptr && !job.camera_motion) ||
        job.hdr_color != job.depth_inverted || job.motion_vectors_jittered) {
        return false;
    }
    const VideoCore::Upscaler::Rect input_rect =
        input_rect_override != nullptr ? *input_rect_override : job.input_rect;
    const u32 motion_width = job.motion_width != 0 ? job.motion_width : input_rect.width;
    const u32 motion_height = job.motion_height != 0 ? job.motion_height : input_rect.height;
    if (input_rect.x != 0 || input_rect.y != 0 || job.depth.x != 0 || job.depth.y != 0 ||
        job.motion_vectors.x != 0 || job.motion_vectors.y != 0 ||
        motion_width != input_rect.width || motion_height != input_rect.height) {
        return false;
    }
    const VkExtent2D render{input_rect.width, input_rect.height};
    const VkExtent2D output{job.output_rect.width, job.output_rect.height};
    if (!Fsr3Gpu::SupportsSize(render, output)) {
        return false;
    }
    if (!impl.fsr3_gpu) {
        if (!Fsr3Gpu::Supported(impl.device)) {
            impl.game_fsr3_failed = true;
            return false;
        }
        try {
            impl.fsr3_gpu = std::make_unique<Fsr3Gpu>(impl.device, *impl.allocator);
        } catch (const vk::Exception& exception) {
            LOG_ERROR(Render_Vulkan, "[nvn] FSR 3.1 setup failed ({}); falling back",
                      exception.what());
            impl.game_fsr3_failed = true;
            return false;
        }
    }
    const auto view_of = [&](const UpscaleImage& image) -> VkImageView {
        if (image.texture == nullptr) {
            return VK_NULL_HANDLE;
        }
        const Storage& storage = *image.texture->storage;
        const VkImageAspectFlags aspect =
            (storage.aspect & VK_IMAGE_ASPECT_DEPTH_BIT) != 0
                ? VkImageAspectFlags{VK_IMAGE_ASPECT_DEPTH_BIT}
                : VkImageAspectFlags{VK_IMAGE_ASPECT_COLOR_BIT};
        const ViewKey key{
            .format = ViewFormat(*image.texture, image.format),
            .type = VK_IMAGE_VIEW_TYPE_2D,
            .aspect = aspect,
            .base_level = image.level,
            .levels = 1,
            .base_layer = image.layer,
            .layers = 1,
        };
        if ((!storage.FormatListAllows(key.format) || storage.pending_unrestricted_formats) &&
            !host->HostUpgradeImageCaps(*image.texture->storage, false, true)) {
            return VK_NULL_HANDLE;
        }
        return resources.GetView(*image.texture, key);
    };
    const VkImageView color_view = view_of(job.input);
    const VkImageView depth_view = view_of(job.depth);
    const VkImageView motion_view =
        job.camera_motion ? *job.camera_motion->view : view_of(job.motion_vectors);
    if (color_view == VK_NULL_HANDLE || depth_view == VK_NULL_HANDLE ||
        motion_view == VK_NULL_HANDLE) {
        return false;
    }
    Fsr3Gpu::Viewport& state = impl.game_fsr3[job.viewport];
    const auto now = std::chrono::steady_clock::now();
    const f32 frame_time_ms =
        state.has_last_time
            ? std::chrono::duration<f32, std::milli>(now - state.last_time).count()
            : 1000.0f / 30.0f;
    const bool reset = job.reset || !state.has_last_time || frame_time_ms > 250.0f;

    static const char* const sharpen_override = std::getenv("EDEN_NX2_TEMPORAL_SHARPEN");
    const int slider = Settings::values.fsr_sharpening_slider.GetValue();
    bool sharpen = slider < 200 &&
                   Settings::GetCurrentProgramID() != VideoCommon::LegendsZA::ProgramId;
    f32 stops = static_cast<f32>(slider) / 100.0f;
    if (sharpen_override != nullptr && *sharpen_override != '\0') {
        sharpen = std::string_view{sharpen_override} != "off";
        stops = static_cast<f32>(std::strtod(sharpen_override, nullptr));
    }
    const Fsr3Gpu::Profile profile = job.hdr_color ? Fsr3Gpu::Profile::HdrReversedDepth
                                                   : Fsr3Gpu::Profile::LdrStandardDepth;
    const Fsr3Gpu::Inputs inputs{
        .color = color_view,
        .depth = depth_view,
        .motion_vectors = motion_view,
        .render_size = render,
        .upscale_size = output,
        .jitter = {job.jitter[0], job.jitter[1]},
        .motion_vector_uv_scale = {job.motion_scale[0], job.motion_scale[1]},
        .frame_time_ms = frame_time_ms,
        .pre_exposure = job.pre_exposure,
        .reset = reset,
        .sharpen = sharpen,
        .sharpness = 1.0f - stops / 2.0f,
    };
    std::optional<GpuProf::Scope> timed;
    TimeUpscale(timed, ProfFlight(), *host, GpuProf::SUB_UPSCALE_INPUT, render.width,
                render.height);
    for (const UpscaleImage* image : {&job.input, &job.depth, &job.motion_vectors}) {
        if (image->texture != nullptr) {
            host->HostTransition(*image->texture->storage, VK_IMAGE_LAYOUT_GENERAL);
        }
    }
    host->HostFlushBarrier();
    TimeUpscale(timed, ProfFlight(), *host, GpuProf::SUB_UPSCALE_RUN, output.width,
                output.height);
    vk::CommandBuffer cmd = host->HostCmd();
    VkImage output_image = VK_NULL_HANDLE;
    try {
        output_image = impl.fsr3_gpu->Record(cmd, profile, state, inputs,
                                             host->HostFlight().keepalive);
    } catch (const vk::Exception& exception) {
        LOG_ERROR(Render_Vulkan, "[nvn] FSR 3.1 evaluation failed ({}); falling back",
                  exception.what());
        impl.game_fsr3_failed = true;
        impl.game_fsr3.clear();
        cmd.ForgetComputePipeline();
        bound_pipeline = VK_NULL_HANDLE;
        return false;
    }
    cmd.ForgetComputePipeline();
    bound_pipeline = VK_NULL_HANDLE;
    if (output_image == VK_NULL_HANDLE) {
        return false;
    }
    state.last_time = now;
    state.has_last_time = true;
    state.last_present = impl.presents_recorded;

    TimeUpscale(timed, ProfFlight(), *host, GpuProf::SUB_UPSCALE_OUTPUT, output.width,
                output.height);
    Texture& output_texture = *job.output.texture;
    host->HostTransition(*output_texture.storage, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    host->HostFlushBarrier();
    const VkImageBlit region{
        .srcSubresource = VkImageSubresourceLayers{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
        .srcOffsets = {{0, 0, 0},
                       {static_cast<s32>(output.width), static_cast<s32>(output.height), 1}},
        .dstSubresource = VkImageSubresourceLayers{VK_IMAGE_ASPECT_COLOR_BIT, job.output.level,
                                                   job.output.layer, 1},
        .dstOffsets = {{static_cast<s32>(job.output_rect.x), static_cast<s32>(job.output_rect.y),
                        0},
                       {static_cast<s32>(job.output_rect.x + output.width),
                        static_cast<s32>(job.output_rect.y + output.height), 1}},
    };
    cmd.BlitImage(output_image, VK_IMAGE_LAYOUT_GENERAL, *output_texture.storage->image,
                  VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, region, VK_FILTER_NEAREST);
    host->HostTransition(*output_texture.storage, VK_IMAGE_LAYOUT_GENERAL);
    host->HostNoteTouched(output_texture.storage);
    return true;
}

bool DrawContext::UpscaleDecodeSrgb(const UpscaleJob& job, VkImageView source_view,
                                    const VideoCore::Upscaler::Rect& source_rect,
                                    VkExtent2D source_extent) {
    Texture& output = *job.output.texture;
    Storage& storage = *output.storage;
    if (source_view == VK_NULL_HANDLE || !output.host.attachable ||
        storage.type != VK_IMAGE_TYPE_2D || source_extent.width == 0 ||
        source_extent.height == 0) {
        return false;
    }
    const VkFormat output_format = ViewFormat(output, job.output.format);
    if (!storage.FormatListAllows(output_format) || storage.pending_unrestricted_formats) {
        if (!host->HostUpgradeImageCaps(storage, false, true)) {
            return false;
        }
    }
    const u32 output_width = LevelSize(output.desc.width, job.output.level);
    const u32 output_height = LevelSize(output.desc.height, job.output.level);
    if (job.output_rect.x > output_width || job.output_rect.y > output_height ||
        job.output_rect.width > output_width - job.output_rect.x ||
        job.output_rect.height > output_height - job.output_rect.y) {
        return false;
    }
    ViewKey output_key{
        .format = output_format,
        .type = VK_IMAGE_VIEW_TYPE_2D,
        .aspect = VK_IMAGE_ASPECT_COLOR_BIT,
        .base_level = job.output.level,
        .levels = 1,
        .base_layer = job.output.layer,
        .layers = 1,
    };
    const VkImageView output_view = resources.GetView(output, output_key, true);
    if (!output_view) {
        return false;
    }
    RenderPassKey pass_key{};
    pass_key.color[0] = static_cast<s32>(output_format);
    pass_key.samples = static_cast<u32>(VK_SAMPLE_COUNT_1_BIT);
    const VkRenderPass render_pass = resources.Cache().GetRenderPass(pass_key);
    if (!render_pass) {
        return false;
    }
    const VkPipeline decode_pipeline = resources.upscale_decode.Get(impl.device, render_pass);
    if (!decode_pipeline) {
        return false;
    }
    const VkPipelineLayout layout = *resources.upscale_decode.layout;
    auto descriptors = std::make_shared<UpscaleDecodeDescriptors>();
    auto framebuffer = std::make_shared<vk::Framebuffer>();
    try {
        const vk::Device& logical = impl.device.GetLogical();
        const VkDescriptorPoolSize pool_size{
            .type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            .descriptorCount = 1,
        };
        descriptors->pool = logical.CreateDescriptorPool({
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .maxSets = 1,
            .poolSizeCount = 1,
            .pPoolSizes = &pool_size,
        });
        const VkDescriptorSetLayout set_layout = *resources.upscale_decode.set_layout;
        descriptors->sets = descriptors->pool.Allocate({
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            .pNext = nullptr,
            .descriptorPool = *descriptors->pool,
            .descriptorSetCount = 1,
            .pSetLayouts = &set_layout,
        });
        const VkDescriptorImageInfo source_info{
            .sampler = *resources.fallback_sampler,
            .imageView = source_view,
            .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
        };
        const VkWriteDescriptorSet write{
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .pNext = nullptr,
            .dstSet = descriptors->sets[0],
            .dstBinding = 0,
            .dstArrayElement = 0,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            .pImageInfo = &source_info,
            .pBufferInfo = nullptr,
            .pTexelBufferView = nullptr,
        };
        logical.UpdateDescriptorSets(write, {});
        *framebuffer = logical.CreateFramebuffer({
            .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .renderPass = render_pass,
            .attachmentCount = 1,
            .pAttachments = &output_view,
            .width = output_width,
            .height = output_height,
            .layers = 1,
        });
    } catch (const vk::Exception& exception) {
        LOG_ERROR(Render_Vulkan, "[nvn] sRGB decode pass setup failed: {}", exception.what());
        return false;
    }
    host->HostTransition(storage, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
    host->HostFlushBarrier();
    const VkRect2D rect{
        .offset = {static_cast<s32>(job.output_rect.x), static_cast<s32>(job.output_rect.y)},
        .extent = {job.output_rect.width, job.output_rect.height},
    };
    const VkRenderPassBeginInfo begin{
        .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
        .pNext = nullptr,
        .renderPass = render_pass,
        .framebuffer = **framebuffer,
        .renderArea = rect,
        .clearValueCount = 0,
        .pClearValues = nullptr,
    };
    host->HostBarrierBeforePass();
    vk::CommandBuffer cmd = host->HostCmd();
    cmd.BeginRenderPass(begin, VK_SUBPASS_CONTENTS_INLINE);
    cmd.BindPipeline(VK_PIPELINE_BIND_POINT_GRAPHICS, decode_pipeline);
    const VkDescriptorSet descriptor_set = descriptors->sets[0];
    cmd.BindDescriptorSets(VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, descriptor_set, {});
    const VkViewport viewport{
        .x = static_cast<f32>(rect.offset.x),
        .y = static_cast<f32>(rect.offset.y),
        .width = static_cast<f32>(rect.extent.width),
        .height = static_cast<f32>(rect.extent.height),
        .minDepth = 0.0f,
        .maxDepth = 1.0f,
    };
    cmd.SetViewport(0, std::span{&viewport, 1});
    cmd.SetScissor(0, std::span{&rect, 1});
    const UpscaleDecodePushConstants push{
        .tex_scale = {static_cast<f32>(source_rect.width) / source_extent.width,
                      static_cast<f32>(source_rect.height) / source_extent.height},
        .tex_offset = {static_cast<f32>(source_rect.x) / source_extent.width,
                       static_cast<f32>(source_rect.y) / source_extent.height},
    };
    cmd.PushConstants(layout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(push), &push);
    cmd.Draw(3, 1, 0, 0);
    cmd.EndRenderPass();
    host->HostFlight().keepalive.push_back(std::move(descriptors));
    host->HostFlight().keepalive.push_back(std::move(framebuffer));
    host->HostMarkWritten();
    host->HostTransition(storage, VK_IMAGE_LAYOUT_GENERAL);
    host->HostNoteTouched(job.output.texture->storage);
    return true;
}

bool DrawContext::UpscaleWithoutDlss(const UpscaleJob& job, bool use_fsr) {
    Texture& input = *job.input.texture;
    Texture& output = *job.output.texture;
    if (!input.storage->image || !output.storage->image) {
        return false;
    }
    const VideoCore::Upscaler::Rect& input_rect = job.input_rect;
    const VideoCore::Upscaler::Rect& output_rect = job.output_rect;
    const VkImageSubresourceLayers input_layers{VK_IMAGE_ASPECT_COLOR_BIT, job.input.level,
                                                job.input.layer, 1};
    const VkImageSubresourceLayers output_layers{VK_IMAGE_ASPECT_COLOR_BIT, job.output.level,
                                                 job.output.layer, 1};
    if (!use_fsr && job.input.format != VK_FORMAT_UNDEFINED &&
        job.input.format != input.storage->host.format) {
        use_fsr = true;
    }
    const auto input_view_of = [&]() -> VkImageView {
        ViewKey key{
            .format = ViewFormat(input, job.input.format),
            .type = VK_IMAGE_VIEW_TYPE_2D,
            .aspect = input.storage->aspect,
            .base_level = job.input.level,
            .levels = 1,
            .base_layer = job.input.layer,
            .layers = 1,
        };
        if ((!input.storage->FormatListAllows(key.format) ||
             input.storage->pending_unrestricted_formats) &&
            !host->HostUpgradeImageCaps(*input.storage, false, true)) {
            return VK_NULL_HANDLE;
        }
        return resources.GetView(input, key);
    };
    std::optional<GpuProf::Scope> timed;
    if (use_fsr) {
        const VkExtent2D extent{output_rect.width, output_rect.height};
        if (!impl.upscaler_fsr || !impl.upscaler_fsr_extent ||
            impl.upscaler_fsr_extent->width != extent.width ||
            impl.upscaler_fsr_extent->height != extent.height) {
            impl.upscaler_fsr =
                std::make_shared<::Vulkan::FSR>(impl.device, *impl.allocator, 1, extent);
            impl.upscaler_fsr_extent = extent;
        }
        host->HostFlight().keepalive.push_back(impl.upscaler_fsr);
        const VkImageView input_view = input_view_of();
        if (!input_view) {
            return false;
        }
        TimeUpscale(timed, ProfFlight(), *host, GpuProf::SUB_UPSCALE_INPUT, input_rect.width,
                    input_rect.height);
        host->HostTransition(*input.storage, VK_IMAGE_LAYOUT_GENERAL);
        host->HostFlushBarrier();
        TimeUpscale(timed, ProfFlight(), *host, GpuProf::SUB_UPSCALE_RUN, extent.width,
                    extent.height);
        const u32 input_width = LevelSize(input.desc.width, job.input.level);
        const u32 input_height = LevelSize(input.desc.height, job.input.level);
        const Common::Rectangle<f32> crop{
            static_cast<f32>(input_rect.x) / input_width,
            static_cast<f32>(input_rect.y) / input_height,
            static_cast<f32>(input_rect.x + input_rect.width) / input_width,
            static_cast<f32>(input_rect.y + input_rect.height) / input_height,
        };
        const VkImageView result_view = impl.upscaler_fsr->Record(
            impl.device, host->HostCmd(), 0, *input.storage->image, input_view,
            {input_width, input_height}, crop);
        host->HostFlight().keepalive.push_back(impl.upscaler_fsr->TakeRecordResources());
        TimeUpscale(timed, ProfFlight(), *host, GpuProf::SUB_UPSCALE_OUTPUT, extent.width,
                    extent.height);
        if (job.decode_srgb &&
            UpscaleDecodeSrgb(job, result_view,
                              {0, 0, output_rect.width, output_rect.height}, extent)) {
            return true;
        }
        host->HostTransition(*output.storage, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        host->HostFlushBarrier();
        const VkImageBlit region{
            .srcSubresource = VkImageSubresourceLayers{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
            .srcOffsets = {{0, 0, 0},
                           {static_cast<s32>(output_rect.width),
                            static_cast<s32>(output_rect.height), 1}},
            .dstSubresource = output_layers,
            .dstOffsets = {{static_cast<s32>(output_rect.x), static_cast<s32>(output_rect.y), 0},
                           {static_cast<s32>(output_rect.x + output_rect.width),
                            static_cast<s32>(output_rect.y + output_rect.height), 1}},
        };
        host->HostCmd().BlitImage(impl.upscaler_fsr->ResultImage(0), VK_IMAGE_LAYOUT_GENERAL,
                                  *output.storage->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                  region, VK_FILTER_LINEAR);
    } else {
        VkImageView decode_view = VK_NULL_HANDLE;
        if (job.decode_srgb) {
            decode_view = input_view_of();
            if (!input.storage->image) {
                return false;
            }
        }
        TimeUpscale(timed, ProfFlight(), *host, GpuProf::SUB_UPSCALE_OUTPUT, output_rect.width,
                    output_rect.height);
        host->HostTransition(*input.storage, VK_IMAGE_LAYOUT_GENERAL);
        if (decode_view != VK_NULL_HANDLE) {
            host->HostFlushBarrier();
            const u32 input_width = LevelSize(input.desc.width, job.input.level);
            const u32 input_height = LevelSize(input.desc.height, job.input.level);
            if (UpscaleDecodeSrgb(job, decode_view, input_rect, {input_width, input_height})) {
                return true;
            }
        }
        host->HostTransition(*output.storage, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        host->HostFlushBarrier();
        const bool same_extent =
            input_rect.width == output_rect.width && input_rect.height == output_rect.height;
        const VkFilter filter = same_extent ? VK_FILTER_NEAREST : VK_FILTER_LINEAR;
        const VkImageBlit region{
            .srcSubresource = input_layers,
            .srcOffsets = {{static_cast<s32>(input_rect.x), static_cast<s32>(input_rect.y), 0},
                           {static_cast<s32>(input_rect.x + input_rect.width),
                            static_cast<s32>(input_rect.y + input_rect.height), 1}},
            .dstSubresource = output_layers,
            .dstOffsets = {{static_cast<s32>(output_rect.x), static_cast<s32>(output_rect.y), 0},
                           {static_cast<s32>(output_rect.x + output_rect.width),
                            static_cast<s32>(output_rect.y + output_rect.height), 1}},
        };
        host->HostCmd().BlitImage(*input.storage->image, VK_IMAGE_LAYOUT_GENERAL,
                                  *output.storage->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                  region, filter);
    }
    host->HostTransition(*output.storage, VK_IMAGE_LAYOUT_GENERAL);
    host->HostNoteTouched(job.output.texture->storage);
    return true;
}

bool DrawContext::RunUpscale(const UpscaleJob& job, const char*& stage) {
    const bool same_extent = job.input_rect.width == job.output_rect.width &&
                             job.input_rect.height == job.output_rect.height;
    const Settings::Upscaler setting = VideoCore::Upscaler::Effective();
    auto backend = VideoCore::Upscaler::SelectBackend(setting, false);
    if ((job.game_dlss || job.prefer_dlss) &&
        (setting == Settings::Upscaler::Auto || setting == Settings::Upscaler::Game)) {
        backend = same_extent ? VideoCore::Upscaler::Backend::Dlaa
                              : VideoCore::Upscaler::Backend::Dlss;
    }
    if (job.host_inputs) {
        backend = VideoCore::Upscaler::PromoteNearNativeToDlaa(
            backend, job.input_rect.width, job.input_rect.height, job.output_rect.width,
            job.output_rect.height);
    }
    const bool dlss_requested = backend == VideoCore::Upscaler::Backend::Dlss ||
                                backend == VideoCore::Upscaler::Backend::Dlaa;
    const bool temporal_inputs = job.game_dlss || job.camera_motion != nullptr;
    const bool fsr_replacement = setting == Settings::Upscaler::Fsr && temporal_inputs;
    static const char* const replacement_override = std::getenv("EDEN_NX2_DLSS_REPLACEMENT");
    const std::string_view replacement =
        replacement_override != nullptr ? std::string_view{replacement_override} : std::string_view{};
    const bool skip_dlss = replacement == "fsr" || replacement == "fsr1";
    const bool skip_fsr3 = replacement == "fsr1";
    bool dlaa_input_too_large = false;
    if (dlss_requested && !skip_dlss) {
        const bool dlaa = backend == VideoCore::Upscaler::Backend::Dlaa;
        if (dlaa) {
            const auto choice = VideoCore::Upscaler::SelectDlaaRequestStage(
                job.input_rect.width, job.input_rect.height, job.output_rect.width,
                job.output_rect.height);
            using VideoCore::Upscaler::DlaaRequestStage;
            if (choice == DlaaRequestStage::Dlaa) {
                if (EvaluateDlss(job, true)) {
                    stage = "DLAA";
                    return true;
                }
            } else if (choice == DlaaRequestStage::DlaaCrop) {
                VideoCore::Upscaler::Rect cropped = job.input_rect;
                cropped.width = job.output_rect.width;
                cropped.height = job.output_rect.height;
                if (EvaluateDlss(job, true, &cropped)) {
                    stage = "DLAA (output-size crop)";
                    return true;
                }
            } else if (choice == DlaaRequestStage::Dlss) {
                if (EvaluateDlss(job, false)) {
                    stage = "DLSS (DLAA requested)";
                    return true;
                }
            } else {
                dlaa_input_too_large = true;
            }
        } else if (EvaluateDlss(job, false)) {
            stage = "DLSS";
            return true;
        }
    }
    if ((dlss_requested || fsr_replacement) && !skip_fsr3 && temporal_inputs &&
        !dlaa_input_too_large) {
        if (EvaluateFsr3(job)) {
            stage = same_extent ? "FSR 3.1 (native AA)" : "FSR 3.1";
            return true;
        }
    }
    const bool reinterprets_input =
        job.input.format != VK_FORMAT_UNDEFINED &&
        job.input.format != job.input.texture->storage->host.format;
    const bool use_fsr =
        reinterprets_input ||
        (!job.prefer_bilinear && !same_extent &&
         (backend == VideoCore::Upscaler::Backend::Fsr || dlss_requested));
    stage = dlaa_input_too_large ? "FSR1 (DLAA requested, input larger than output)"
            : use_fsr            ? (dlss_requested ? "FSR1 (DLSS unavailable)" : "FSR1")
                                 : (same_extent ? "copy (1:1)" : "bilinear");
    if (UpscaleWithoutDlss(job, use_fsr)) {
        return true;
    }
    if (!use_fsr) {
        return false;
    }
    stage = "bilinear (FSR unavailable)";
    return UpscaleWithoutDlss(job, false);
}

bool DrawContext::UpscaleTwinOf(Texture& texture, u32 level, std::shared_ptr<Texture>& out,
                                const char** why) {
    const auto refuse = [&](const char* reason) {
        if (why != nullptr) {
            *why = reason;
        }
        return false;
    };
    Storage& storage = *texture.storage;
    if (!storage.scaled) {
        return refuse("the image was never drawn at the scaled size");
    }
    if (storage.scale_owner != nullptr) {
        return refuse("the image is itself a twin");
    }
    if (level != 0) {
        return refuse("mip level above 0");
    }
    if (!Rescale::TwinIsCurrent(storage.scale_state)) {
        return refuse("the twin is stale: the guest-sized image was written after it");
    }
    if (host->HostNeedsNativeUpdate(storage)) {
        return refuse("the twin lacks guest bytes written to the image");
    }
    out = impl.ScaledTextureOf(texture);
    if (out == nullptr || !impl.EnsureImage(*out->storage)) {
        return refuse("the twin image could not be created");
    }
    return true;
}

VideoCore::Upscaler::Backend DrawContext::SelectedUpscaleBackend(
    Settings::Upscaler requested) const {
    const bool setting_allows_tensor =
        requested == Settings::Upscaler::Auto || requested == Settings::Upscaler::Game;
    static_cast<void>(setting_allows_tensor);
    constexpr bool tensor_supported = false;
    return VideoCore::Upscaler::SelectBackend(requested, tensor_supported);
}

bool DrawContext::NetworkReplacementWanted() const {
    const Settings::Upscaler requested = VideoCore::Upscaler::Effective();
    return VideoCore::Upscaler::ReplacesGameNetwork(SelectedUpscaleBackend(requested), requested,
                                                    impl.RescaleFactor().Active());
}

void DrawContext::NoteComputeChain(const VC::DescriptorLayout& layout) {
    const auto entry = ComputeChainEntryOf(
        layout.bindings, [&](const VC::DescriptorBinding& binding, u32 element) -> u64 {
            const VC::HandleRef texture_ref = VC::HandleElement(binding.texture, element);
            const VC::HandleRef sampler_ref = VC::HandleElement(binding.sampler, element);
            const auto kind = binding.kind == VC::DescriptorKind::StorageImage
                                  ? VC::HandleWordKind::Image
                                  : VC::HandleWordKind::Texture;
            const std::optional<u32> word =
                IsUniformHandlePair(texture_ref, sampler_ref)
                    ? ReadUniformHandlePair(STAGE_COMPUTE, texture_ref, sampler_ref, kind)
                    : ReadBindingHandleWord(layout, binding, texture_ref, kind, element);
            const auto& texture = TextureOfId(VC::TextureIdOf(word.value_or(0)));
            return texture ? VideoCore::Upscaler::NetworkTextureSerial(texture->serial,
                                                                      texture->desc.view_of)
                           : 0;
        });
    impl.compute_chain[impl.compute_chain_next] = entry;
    impl.compute_chain_next = (impl.compute_chain_next + 1) % impl.compute_chain.size();
    impl.compute_chain_count =
        (std::min)(impl.compute_chain_count + 1, static_cast<u32>(impl.compute_chain.size()));
}

bool DrawContext::ComputeProgramUsesTensorMath(u64 hash, const std::vector<u8>& code,
                                               u32 instruction_bytes) {
    const auto [it, inserted] = impl.program_tensor_math.try_emplace(hash, false);
    if (inserted) {
        const size_t bytes = (std::min<size_t>)(code.size(), instruction_bytes);
        it->second = VideoCore::Upscaler::CodeUsesTensorMath({code.data(), bytes});
    }
    return it->second;
}

bool DrawContext::ComputeProgramDecodesSrgb(u64 hash, const std::vector<u8>& code,
                                            u32 instruction_bytes) {
    const auto [it, inserted] = impl.program_decodes_srgb.try_emplace(hash, false);
    if (inserted) {
        const size_t bytes = (std::min<size_t>)(code.size(), instruction_bytes);
        it->second = VideoCore::Upscaler::CodeDecodesSrgb({code.data(), bytes});
    }
    return it->second;
}

bool DrawContext::UpscaleNetwork(const VideoCore::Upscaler::Rect& input_rect,
                                 const VideoCore::Upscaler::Rect& output_rect, u32 output_id,
                                 bool decodes_srgb) {
    const StageBindings& bound = stages[STAGE_COMPUTE];
    if (bound.combined.empty()) {
        return false;
    }
    const u32 input_id = VideoCommon::Nvn::TextureIdOf(static_cast<u32>(bound.combined[0]));
    const std::shared_ptr<Texture> network_input = TextureOfId(input_id);
    const std::shared_ptr<Texture> output = TextureOfId(output_id);
    if (!network_input || !output || !network_input->storage || !output->storage) {
        static Common::BootCounter resource_logged;
        if (resource_logged.First()) {
            LOG_INFO(Render_Vulkan,
                     "[nvn] NDSR replacement skipped (resources): input={} output={} "
                     "input storage={} output storage={}",
                     network_input != nullptr, output != nullptr,
                     network_input && network_input->storage, output && output->storage);
        }
        return false;
    }
    const auto is_colour = [&](u64 serial) {
        const auto it = impl.textures.find(serial);
        if (it == impl.textures.end() || !it->second || !it->second->storage) {
            return false;
        }
        const Texture& texture = *it->second;
        const Storage& storage = *texture.storage;
        return (storage.aspect & VK_IMAGE_ASPECT_COLOR_BIT) != 0 && !texture.host.depth &&
               !VideoCore::Surface::IsPixelFormatInteger(texture.host.pixel_format) &&
               storage.type == VK_IMAGE_TYPE_2D && storage.samples == VK_SAMPLE_COUNT_1_BIT &&
               texture.desc.width >= input_rect.x + input_rect.width &&
               texture.desc.height >= input_rect.y + input_rect.height;
    };
    std::array<VideoCore::Upscaler::ComputeChainEntry, 16> chain;
    const u32 chain_size = static_cast<u32>(impl.compute_chain.size());
    for (u32 i = 0; i < impl.compute_chain_count; ++i) {
        chain[i] = impl.compute_chain[(impl.compute_chain_next + chain_size - 1 - i) % chain_size];
    }
    const u64 colour_serial = VideoCore::Upscaler::FindNetworkColour(
        {chain.data(), impl.compute_chain_count}, network_input->serial, is_colour);
    const auto colour_it = colour_serial != 0 ? impl.textures.find(colour_serial) : impl.textures.end();
    std::shared_ptr<Texture> colour = colour_it != impl.textures.end() ? colour_it->second : nullptr;
    if (!colour || !is_colour(colour_serial)) {
        static Common::BootCounter no_colour_logged;
        const u64 count = no_colour_logged.Next() + 1;
        if (std::has_single_bit(count)) {
            std::string seen;
            for (u32 i = 0; i < impl.compute_chain_count; ++i) {
                if (std::ranges::find(chain[i].written, network_input->serial) ==
                    chain[i].written.end()) {
                    continue;
                }
                for (const u64 serial : chain[i].sampled) {
                    if (serial == 0) {
                        continue;
                    }
                    const auto it = impl.textures.find(serial);
                    const Texture* texture =
                        it != impl.textures.end() ? it->second.get() : nullptr;
                    const auto writer = std::find_if(
                        chain.begin(), chain.begin() + impl.compute_chain_count,
                        [&](const auto& entry) {
                            return std::ranges::find(entry.written, serial) != entry.written.end();
                        });
                    seen += fmt::format(
                        " t{:x} {}x{} format {}{}{}", serial, texture ? texture->desc.width : 0,
                        texture ? texture->desc.height : 0,
                        texture ? static_cast<u32>(texture->host.format) : 0,
                        is_colour(serial) ? "" : " not a colour",
                        writer != chain.begin() + impl.compute_chain_count
                            ? fmt::format(" written {} dispatches ago", writer - chain.begin() + 1)
                            : std::string{});
                }
                break;
            }
            LOG_WARNING(Render_Vulkan,
                        "[nvn] NDSR upscale not replaced (#{}): no scene colour behind the "
                        "network's input t{:x} {}x{} (format {}); its writer samples:{}; the "
                        "game's own network runs",
                        count, network_input->serial, network_input->desc.width,
                        network_input->desc.height, static_cast<u32>(network_input->host.format),
                        seen.empty() ? " nothing" : seen);
        }
        return false;
    }
    std::shared_ptr<Texture> depth;
    if (const auto it = impl.pass_depth_of_color.find(colour->serial);
        it != impl.pass_depth_of_color.end()) {
        if (const auto texture = impl.textures.find(it->second);
            texture != impl.textures.end() && texture->second && texture->second->storage &&
            texture->second->host.depth &&
            (texture->second->storage->aspect & VK_IMAGE_ASPECT_DEPTH_BIT) != 0 &&
            texture->second->storage->type == VK_IMAGE_TYPE_2D &&
            texture->second->storage->samples == VK_SAMPLE_COUNT_1_BIT &&
            texture->second->desc.width == colour->desc.width &&
            texture->second->desc.height == colour->desc.height) {
            depth = texture->second;
        }
    }
    const bool covers_output = output_rect.x == 0 && output_rect.y == 0 &&
                               output->storage->levels == 1 && output->storage->layers == 1 &&
                               output_rect.width == output->desc.width &&
                               output_rect.height == output->desc.height;
    if (!host->HostEnsureContents(*colour->storage, false) ||
        !host->HostEnsureContents(*output->storage, covers_output) ||
        (depth && !host->HostEnsureContents(*depth->storage, false))) {
        return false;
    }
    const u64 seq = host->HostFlight().seq;
    impl.NoteUse(*colour, seq);
    impl.NoteUse(*output, seq);
    if (depth) {
        impl.NoteUse(*depth, seq);
    }

    UpscaleJob job;
    job.input.texture = colour.get();
    job.output.texture = output.get();
    job.depth.texture = depth.get();
    job.input_rect = input_rect;
    job.output_rect = output_rect;
    job.host_inputs = true;
    job.decode_srgb = decodes_srgb;
    const Rescale::Factor factor = impl.RescaleFactor();
    std::array<std::shared_ptr<Texture>, 2> twins;
    std::string basis = "native";
    if (factor.Active()) {
        const Rescale::Rect scaled = Rescale::ScaleRect(
            factor, {static_cast<s32>(input_rect.x), static_cast<s32>(input_rect.y),
                     input_rect.width, input_rect.height});
        const char* twin_refusal = nullptr;
        if (scaled.width == 0 || scaled.height == 0) {
            basis = "native: empty scaled input rectangle";
        } else if (!VideoCore::Upscaler::UpscaleInputFitsOutput(
                       scaled.width, scaled.height, output_rect.width, output_rect.height)) {
            basis = fmt::format("native: the scaled input {}x{} does not fit the {}x{} output",
                                scaled.width, scaled.height, output_rect.width,
                                output_rect.height);
        } else if (!UpscaleTwinOf(*colour, 0, twins[0], &twin_refusal) || twins[0] == nullptr) {
            basis = fmt::format("native: no usable colour twin ({})",
                                twin_refusal != nullptr ? twin_refusal : "none");
        } else {
            job.input.texture = twins[0].get();
            job.input_rect = {static_cast<u32>(scaled.x), static_cast<u32>(scaled.y), scaled.width,
                              scaled.height};
            const char* depth_refusal = nullptr;
            if (depth && UpscaleTwinOf(*depth, 0, twins[1], &depth_refusal) && twins[1] != nullptr) {
                job.depth.texture = twins[1].get();
                basis = "twin";
            } else {
                job.depth.texture = nullptr;
                basis = fmt::format("twin, far-plane depth ({})",
                                    depth ? (depth_refusal != nullptr ? depth_refusal : "none")
                                          : "no scene depth found");
            }
        }
    }
    job.input.x = job.input_rect.x;
    job.input.y = job.input_rect.y;
    job.depth.x = job.input_rect.x;
    job.depth.y = job.input_rect.y;
    job.output.x = job.output_rect.x;
    job.output.y = job.output_rect.y;
    job.prefer_bilinear =
        VideoCore::Upscaler::IsUpscaledSize(input_rect, impl.game_dlss_outputs);
    std::shared_ptr<Texture> camera_depth;
    const bool camera_motion = !job.prefer_bilinear && !job.decode_srgb && WantsCameraMotion() &&
                               PrepareCameraMotion(job, twins[0] != nullptr, camera_depth);
    job.prefer_dlss = !job.prefer_bilinear && (factor.Active() || camera_motion) &&
                      VideoCore::Upscaler::Effective() == Settings::Upscaler::Auto;
    const char* stage = nullptr;
    const bool upscaled = RunUpscale(job, stage);
    if (camera_motion) {
        const std::string_view name{upscaled ? stage : ""};
        impl.camera_motion.Finish(name.starts_with("DLSS") || name.starts_with("DLAA") ||
                                      name.starts_with("FSR 3"),
                                  job.output_rect.width);
    }
    if (!upscaled) {
        return false;
    }
    NoteUpscale(impl, job, stage);
    LogNetworkReplacement(stage, job.input_rect, job.output_rect, basis, job.decode_srgb);
    return true;
}

bool DrawContext::WantsCameraMotion() const {
    static const char* const replacement = std::getenv("EDEN_NX2_DLSS_REPLACEMENT");
    const Settings::Upscaler setting = VideoCore::Upscaler::Effective();
    if (impl.camera_motion_failed || setting == Settings::Upscaler::Bilinear ||
        setting == Settings::Upscaler::Game ||
        (replacement != nullptr && std::string_view{replacement} == "fsr1")) {
        return false;
    }
#ifdef EGLANTINE_STREAMLINE
    if (!impl.game_dlss_failed && GameDlss::Available()) {
        return true;
    }
#endif
    return !impl.game_fsr3_failed;
}

bool DrawContext::PrepareCameraMotion(UpscaleJob& job, bool scaled,
                                      std::shared_ptr<Texture>& depth) {
    impl.camera_motion.Arm();
    if (job.input_rect.x != 0 || job.input_rect.y != 0) {
        return false;
    }
    const VkExtent2D size{job.input_rect.width, job.input_rect.height};
    const auto evaluation =
        impl.camera_motion.Begin(size.width, size.height, CameraMotion::Clock::now());
    if (!evaluation) {
        return false;
    }
    const auto drop = [&] {
        impl.camera_motion.Finish(false, 0);
        return false;
    };
    const auto it = impl.textures.find(evaluation->depth);
    if (it == impl.textures.end() || !it->second || !it->second->storage) {
        return drop();
    }
    depth = it->second;
    impl.NoteUse(*depth, host->HostFlight().seq);
    if (scaled) {
        std::shared_ptr<Texture> twin;
        if (!UpscaleTwinOf(*depth, 0, twin)) {
            return drop();
        }
        depth = std::move(twin);
    } else if (!host->HostEnsureContents(*depth->storage, false)) {
        return drop();
    }
    const Storage& storage = *depth->storage;
    if (!storage.image || (storage.aspect & VK_IMAGE_ASPECT_DEPTH_BIT) == 0 ||
        storage.type != VK_IMAGE_TYPE_2D || storage.samples != VK_SAMPLE_COUNT_1_BIT ||
        depth->desc.width < size.width || depth->desc.height < size.height) {
        return drop();
    }
    const VkImageView depth_view =
        resources.GetView(*depth, {
                                      .format = ViewFormat(*depth, VK_FORMAT_UNDEFINED),
                                      .type = VK_IMAGE_VIEW_TYPE_2D,
                                      .aspect = VK_IMAGE_ASPECT_DEPTH_BIT,
                                      .base_level = 0,
                                      .levels = 1,
                                      .base_layer = 0,
                                      .layers = 1,
                                  });
    if (depth_view == VK_NULL_HANDLE) {
        return drop();
    }
    std::optional<GpuProf::Scope> timed;
    TimeUpscale(timed, ProfFlight(), *host, GpuProf::SUB_UPSCALE_MOTION, size.width,
                size.height);
    host->HostTransition(*depth->storage, VK_IMAGE_LAYOUT_GENERAL);
    host->HostFlushBarrier();
    vk::CommandBuffer cmd = host->HostCmd();
    try {
        if (!impl.camera_motion_pass) {
            impl.camera_motion_pass =
                std::make_unique<CameraMotionPass>(impl.device, *impl.allocator);
        }
        job.camera_motion = impl.camera_motion_pass->Record(
            cmd, depth_view, size, evaluation->reprojection, host->HostFlight().keepalive);
    } catch (const vk::Exception& exception) {
        LOG_ERROR(Render_Vulkan, "[nvn] camera motion pass failed: {}", exception.what());
        impl.camera_motion_failed = true;
        job.camera_motion.reset();
    }
    cmd.ForgetComputePipeline();
    bound_pipeline = VK_NULL_HANDLE;
    if (!job.camera_motion) {
        return drop();
    }
    static Common::BootCounter logged;
    if (logged.Next() < 4) {
        LOG_INFO(Render_Vulkan,
                 "[nvn] camera motion for the {}x{} upscale: {} draws, jitter {},{}{}", size.width,
                 size.height, evaluation->draws, evaluation->jitter[0], evaluation->jitter[1],
                 evaluation->reset ? ", reset" : "");
    }
    if (impl.camera_motion.UnjitteredEvaluations() == 120) {
        static Common::BootCounter unjittered_logged;
        if (unjittered_logged.First()) {
            LOG_WARNING(Render_Vulkan,
                        "[nvn] camera motion: 120 upscales in a row without jitter; the scene depth "
                        "{} was not cleared before its draws",
                        evaluation->depth);
        }
    }
    job.depth = {.texture = depth.get()};
    job.jitter[0] = evaluation->jitter[0];
    job.jitter[1] = evaluation->jitter[1];
    job.motion_scale[0] = 1.0f / static_cast<f32>(size.width);
    job.motion_scale[1] = 1.0f / static_cast<f32>(size.height);
    job.reset = evaluation->reset;
    job.viewport = CameraMotionViewport;
    return true;
}

bool DrawContext::UpscaleMovieNetwork(Texture& input, Texture& output) {
    if (!input.storage || !output.storage) {
        return false;
    }
    const bool covers_output = output.storage->levels == 1 && output.storage->layers == 1 &&
                               output.desc.width == output.storage->extent.width &&
                               output.desc.height == output.storage->extent.height;
    if (!host->HostEnsureContents(*input.storage, false) ||
        !host->HostEnsureContents(*output.storage, covers_output)) {
        return false;
    }
    const u64 seq = host->HostFlight().seq;
    impl.NoteUse(input, seq);
    impl.NoteUse(output, seq);

    UpscaleJob job;
    job.input.texture = &input;
    job.output.texture = &output;
    job.input_rect = {0, 0, input.desc.width, input.desc.height};
    job.output_rect = {0, 0, output.desc.width, output.desc.height};
    job.input.x = 0;
    job.input.y = 0;
    job.output.x = 0;
    job.output.y = 0;
    job.host_inputs = true;
    if (input.storage->host.format == VK_FORMAT_A8B8G8R8_UNORM_PACK32 &&
        output.storage->host.format == VK_FORMAT_A8B8G8R8_SRGB_PACK32) {
        job.input.format = VK_FORMAT_A8B8G8R8_SRGB_PACK32;
    }
    const char* stage = nullptr;
    if (!RunUpscale(job, stage)) {
        return false;
    }
    host->HostMarkWritten();
    NoteUpscale(impl, job, stage);
    LogMovieReplacement(stage, job.input_rect, job.output_rect,
                        ViewFormat(input, job.input.format), output.storage->host.format);
    return true;
}

void DrawContext::EvaluateDlssOp(const VC::EvaluateDlssPayload& p) {
    std::array<std::shared_ptr<Texture>, 6> held;
    std::array<std::shared_ptr<Texture>, 4> twins;
    const auto resolve = [&](size_t slot, const VC::RenderTargetRef& ref, UpscaleImage& image) {
        image = {};
        if (ref.texture.serial == 0) {
            return false;
        }
        const auto it = impl.textures.find(ref.texture.serial);
        if (it == impl.textures.end() || !it->second || !it->second->storage) {
            return false;
        }
        impl.NoteUse(*it->second, host->HostFlight().seq);
        held[slot] = it->second;
        image.texture = it->second.get();
        image.level = ref.texture.level;
        image.layer = ref.texture.layer;
        if (ref.view.set_format) {
            if (const auto format = ResolveHostFormat(impl.device, ref.view.format)) {
                image.format = format->format;
            }
        }
        return true;
    };
    UpscaleJob job;
    if (!resolve(0, p.input, job.input) || !resolve(1, p.output, job.output)) {
        host->HostFailed("EvaluateDlss", "the input or the output texture is not a live texture");
        return;
    }
    resolve(2, p.motion_vectors, job.motion_vectors);
    resolve(3, p.depth, job.depth);
    resolve(4, p.bias, job.bias);
    resolve(5, p.exposure, job.exposure);

    const auto usable = [](const UpscaleImage& image) {
        const Storage& storage = *image.texture->storage;
        return image.level < storage.levels && image.layer < storage.layers &&
               storage.type == VK_IMAGE_TYPE_2D && storage.samples == VK_SAMPLE_COUNT_1_BIT;
    };
    const auto level_width = [](const UpscaleImage& image) {
        return LevelSize(image.texture->desc.width, image.level);
    };
    const auto level_height = [](const UpscaleImage& image) {
        return LevelSize(image.texture->desc.height, image.level);
    };
    if (!usable(job.input) || !usable(job.output)) {
        host->HostFailed("EvaluateDlss",
                         fmt::format("the input (level {} layer {}) or the output (level {} layer "
                                     "{}) is not a single-sample 2D level of its texture",
                                     job.input.level, job.input.layer, job.output.level,
                                     job.output.layer));
        return;
    }
    const VideoCore::Upscaler::GameRect game_input{p.input_base.x, p.input_base.y, p.input_width,
                                                   p.input_height};
    const VideoCore::Upscaler::GameRect game_output{p.output_base.x, p.output_base.y,
                                                    p.output_width, p.output_height};
    const auto rects = VideoCore::Upscaler::ClipUpscaleRects(
        game_input, game_output, level_width(job.input), level_height(job.input),
        level_width(job.output), level_height(job.output));
    if (!rects) {
        host->HostFailed(
            "EvaluateDlss",
            fmt::format("input rectangle {},{} {}x{} or output rectangle {},{} {}x{} has no part "
                        "inside its texture level",
                        p.input_base.x, p.input_base.y, p.input_width, p.input_height,
                        p.output_base.x, p.output_base.y, p.output_width, p.output_height));
        return;
    }
    if (rects->clipped) {
        static Common::BootCounter clip_logged;
        if (clip_logged.First()) {
            LOG_WARNING(Render_Vulkan,
                        "[nvn] EvaluateDlss: input rectangle {},{} {}x{} -> output rectangle "
                        "{},{} {}x{} lies partly outside its texture level; upscaling {},{} {}x{} "
                        "-> {},{} {}x{}",
                        p.input_base.x, p.input_base.y, p.input_width, p.input_height,
                        p.output_base.x, p.output_base.y, p.output_width, p.output_height,
                        rects->input.x, rects->input.y, rects->input.width, rects->input.height,
                        rects->output.x, rects->output.y, rects->output.width,
                        rects->output.height);
        }
    }
    job.input_rect = rects->input;
    job.output_rect = rects->output;
    job.input.x = job.input_rect.x;
    job.input.y = job.input_rect.y;
    job.output.x = job.output_rect.x;
    job.output.y = job.output_rect.y;
    const bool motion_low_res = (p.flags & VC::DLSS_FLAG_MV_LOW_RES) != 0;
    const Rescale::Factor factor = impl.RescaleFactor();
    const VideoCore::Upscaler::Rect guest_input_rect = job.input_rect;
    bool dlss_scaled = false;
    if (factor.Active()) {
        const auto twin_of = [&](const UpscaleImage& image, std::shared_ptr<Texture>& out) {
            return image.texture == nullptr || UpscaleTwinOf(*image.texture, image.level, out);
        };
        const Rescale::Rect scaled_input = Rescale::ScaleRect(
            factor, {static_cast<s32>(guest_input_rect.x), static_cast<s32>(guest_input_rect.y),
                     guest_input_rect.width, guest_input_rect.height});
        dlss_scaled = scaled_input.width != 0 && scaled_input.height != 0 &&
                      scaled_input.width <= job.output_rect.width &&
                      scaled_input.height <= job.output_rect.height &&
                      job.input.texture != nullptr && twin_of(job.input, twins[0]) &&
                      twins[0] != nullptr && twin_of(job.depth, twins[1]) &&
                      (!motion_low_res || twin_of(job.motion_vectors, twins[2])) &&
                      twin_of(job.bias, twins[3]);
        if (dlss_scaled) {
            job.input.texture = twins[0].get();
            if (twins[1]) {
                job.depth.texture = twins[1].get();
            }
            if (twins[2]) {
                job.motion_vectors.texture = twins[2].get();
            }
            if (twins[3]) {
                job.bias.texture = twins[3].get();
            }
            job.input_rect = {static_cast<u32>(scaled_input.x), static_cast<u32>(scaled_input.y),
                              scaled_input.width, scaled_input.height};
            job.input.x = job.input_rect.x;
            job.input.y = job.input_rect.y;
        }
    }
    const auto scaled_at = [&](s64 value) -> s64 {
        return dlss_scaled ? factor.ScaleStart(static_cast<s32>(value)) : value;
    };

    if ((job.input.texture->storage->aspect & VK_IMAGE_ASPECT_COLOR_BIT) == 0 ||
        (job.output.texture->storage->aspect & VK_IMAGE_ASPECT_COLOR_BIT) == 0) {
        host->HostUnsupported("EvaluateDlss", "the input or the output texture is not a colour image");
        return;
    }
    if (job.input.texture->storage == job.output.texture->storage &&
        job.input.level == job.output.level && job.input.layer == job.output.layer) {
        host->HostFailed("EvaluateDlss", "the input and the output are the same image");
        return;
    }
    const auto optional = [&](UpscaleImage& image, s64 x, s64 y, u32 width, u32 height,
                              const char* name) {
        if (image.texture == nullptr) {
            return;
        }
        const bool placed = usable(image) && x >= 0 && y >= 0 && x <= UINT32_MAX &&
                            y <= UINT32_MAX &&
                            VideoCore::Upscaler::IsValidRect(
                                {static_cast<u32>(x), static_cast<u32>(y), width, height},
                                level_width(image), level_height(image));
        if (!placed || !host->HostEnsureContents(*image.texture->storage, false)) {
            host->HostUnsupported("EvaluateDlss",
                                  fmt::format("the {} image cannot be used at {},{} {}x{}; DLSS "
                                              "is evaluated without it",
                                              name, x, y, width, height));
            image = {};
            return;
        }
        image.x = static_cast<u32>(x);
        image.y = static_cast<u32>(y);
    };
    const s64 input_dx = s64{job.input_rect.x} - p.input_base.x;
    const s64 input_dy = s64{job.input_rect.y} - p.input_base.y;
    const s64 output_dx = s64{job.output_rect.x} - p.output_base.x;
    const s64 output_dy = s64{job.output_rect.y} - p.output_base.y;
    const VideoCore::Upscaler::Rect& motion_rect = motion_low_res ? job.input_rect : job.output_rect;
    job.motion_width = motion_rect.width;
    job.motion_height = motion_rect.height;
    const bool motion_scaled = dlss_scaled && motion_low_res;
    optional(job.motion_vectors,
             motion_scaled ? scaled_at(p.motion_vector_base.x + input_dx)
                           : p.motion_vector_base.x + (motion_low_res ? input_dx : output_dx),
             motion_scaled ? scaled_at(p.motion_vector_base.y + input_dy)
                           : p.motion_vector_base.y + (motion_low_res ? input_dy : output_dy),
             job.motion_width, job.motion_height, "motion vector");
    optional(job.depth, scaled_at(p.depth_base.x + input_dx), scaled_at(p.depth_base.y + input_dy),
             job.input_rect.width, job.input_rect.height, "depth");
    optional(job.bias, scaled_at(p.bias_base.x + input_dx), scaled_at(p.bias_base.y + input_dy),
             job.input_rect.width, job.input_rect.height, "bias mask");
    optional(job.exposure, 0, 0, 1, 1, "exposure");
    const Storage& output_storage = *job.output.texture->storage;
    const bool covers_output =
        job.output_rect.x == 0 && job.output_rect.y == 0 && output_storage.levels == 1 &&
        output_storage.layers == 1 && job.output_rect.width == level_width(job.output) &&
        job.output_rect.height == level_height(job.output);
    if (!host->HostEnsureContents(*job.input.texture->storage, false) ||
        !host->HostEnsureContents(*job.output.texture->storage, covers_output)) {
        host->HostFailed("EvaluateDlss", "the input or the output image could not be created");
        return;
    }

    const f32 input_pixels = dlss_scaled ? factor.UpFactor() : 1.0f;
    const f32 motion_pixels = motion_scaled ? factor.UpFactor() : 1.0f;
    job.jitter[0] = p.jitter[0] * input_pixels;
    job.jitter[1] = p.jitter[1] * input_pixels;
    job.motion_scale[0] = p.motion_scale[0] * motion_pixels / static_cast<f32>(job.motion_width);
    job.motion_scale[1] = p.motion_scale[1] * motion_pixels / static_cast<f32>(job.motion_height);
    if (Settings::GetCurrentProgramID() == VideoCommon::LegendsZA::ProgramId) {
        const auto scale =
            VideoCommon::LegendsZA::MotionScale(job.motion_width, job.motion_height);
        job.motion_scale[0] = scale[0] * motion_pixels;
        job.motion_scale[1] = scale[1] * motion_pixels;
    }
    job.pre_exposure = p.pre_exposure;
    job.reset = p.history_reset != 0;
    job.depth_inverted = (p.flags & VC::DLSS_FLAG_DEPTH_INVERTED) != 0;
    job.hdr_color = (p.flags & VC::DLSS_FLAG_LDR) == 0;
    job.auto_exposure = (p.flags & VC::DLSS_FLAG_AUTO_EXPOSURE) != 0;
    job.motion_vectors_jittered = (p.flags & VC::DLSS_FLAG_MV_JITTERED) != 0;
    job.game_dlss = true;
    job.viewport = p.network;
    job.game_method = p.method;
    job.game_preset = p.preset;

    const char* stage = nullptr;
    if (!RunUpscale(job, stage)) {
        host->HostFailed("EvaluateDlss", "no upscale could be recorded for the output");
        return;
    }
    host->HostMarkWritten();
    NoteUpscale(impl, job, stage);
    LogUpscaleStage("game DLSS evaluation", stage);
}

}
