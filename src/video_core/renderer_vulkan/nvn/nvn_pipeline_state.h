// SPDX-FileCopyrightText: Copyright (c) 2026 seedds (nxnative)
// SPDX-FileCopyrightText: Copyright 2026 Vortex727 (FUKKO)
// SPDX-License-Identifier: GPL-3.0-or-later AND MIT


#pragma once

#include <array>
#include <optional>
#include <span>
#include <string>
#include <type_traits>
#include <vector>

#include <boost/container/static_vector.hpp>

#include "common/common_types.h"
#include "shader_recompiler/host_translate_info.h"
#include "shader_recompiler/profile.h"
#include "shader_recompiler/runtime_info.h"
#include "video_core/renderer_vulkan/nvn/nvn_pipeline_cache.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan::Nvn {

[[nodiscard]] Shader::Profile MakeProfile(const Device& device);
[[nodiscard]] Shader::HostTranslateInfo MakeHostInfo(const Device& device,
                                                     const Shader::Profile& profile);
[[nodiscard]] bool CooperativeMatrixLoweringEnabled(bool device_cooperative_matrix,
                                                    const char* tensor_mode);

struct TranslationSwitches {
    bool loop_safety_checks_disabled{};
    bool resolution_scaling_active{};
    u32 resolution_up_scale{1};
    u32 resolution_down_shift{};
    u32 resolution_down_divisor{1};
    u32 resolution_up_factor_bits{};
    u32 resolution_down_factor_bits{};
    bool fp32_denorm_preserve{};
    char nan_outputs{};
    bool undef_is_zero{true};
    bool tensor_mode_set{};
    std::string tensor_mode;
    u8 tensor_lowering{};
    bool raw_coverage{};
    bool lean_global_memory{false};
    bool raw_global_fast{};
    bool direct_unused_atomics{};
    bool native_f32_atomics{};
    bool atomic_reserve{};
    bool ro_mirror_exact{};
    bool storage_raw_write_through{};
    bool strong_global_fence{};
    bool strict_fp_contraction{};
    [[nodiscard]] bool operator==(const TranslationSwitches&) const = default;
};
[[nodiscard]] u64 TrySwitchesHash();

[[nodiscard]] TranslationSwitches CurrentTranslationSwitches();
[[nodiscard]] u64 HashTranslationSwitches(const TranslationSwitches& switches);

struct VertexFormatInfo {
    Shader::AttributeType type{Shader::AttributeType::Disabled};
    VkFormat format{VK_FORMAT_UNDEFINED};
    bool scaled_without_support{};
};

[[nodiscard]] VertexFormatInfo ResolveVertexFormat(const Device& device, u32 nvn_format);
[[nodiscard]] VertexFormatInfo ResolveVertexFormat(bool must_emulate_scaled_formats,
                                                   u32 nvn_format);

void MakeKeyState(GraphicsFixedState& state, VertexInputMode mode,
                  bool must_emulate_scaled_formats);

[[nodiscard]] Shader::AttributeType VertexAttributeType(const GraphicsFixedState& key_state,
                                                        VertexInputMode mode,
                                                        bool must_emulate_scaled_formats,
                                                        u32 location);

void BuildVertexInput(const Device& device, const GraphicsFixedState& layout,
                      u32 attributes_read, u64 input_types, VertexInput& out,
                      std::vector<std::string>& issues);

[[nodiscard]] Shader::InputTopology ToInputTopology(u32 nvn_topology);
[[nodiscard]] std::optional<Shader::CompareFunction> ToAlphaTestFunction(u32 nvn_alpha_func);
[[nodiscard]] Shader::AttributeType ColorOutputType(VkFormat format);
[[nodiscard]] bool UsesDualSourceBlend(const GraphicsFixedState& state);

struct TranslationState {
    u32 input_topology;
    u32 point_size_bits;
    u32 alpha_func;
    u32 alpha_ref_bits;
    u8 convert_depth_mode;
    u8 dual_source_blend;
    std::array<u8, MAX_COLOR_TARGETS> color_output_types;
    std::array<u8, MAX_VERTEX_ATTRIBUTES> vertex_types;
    std::array<u8, 6> pad;
};
static_assert(sizeof(TranslationState) == 64, "TranslationState must have no padding");
static_assert(std::is_trivially_copyable_v<TranslationState>);

[[nodiscard]] constexpr u64 PackInputType(u32 location, Shader::AttributeType type) noexcept {
    const u64 value = static_cast<u64>(type) + 1;
    return value <= 3 ? value << (location * 2) : 0;
}

[[nodiscard]] constexpr std::optional<Shader::AttributeType> FeedableInputType(
    u64 input_types, u32 location) noexcept {
    const u64 value = (input_types >> (location * 2)) & 3;
    return value != 0 ? std::optional{static_cast<Shader::AttributeType>(value - 1)}
                      : std::nullopt;
}

void FeedMissingInputs(std::array<u8, MAX_VERTEX_ATTRIBUTES>& types, u64 input_types) noexcept;

struct TranslationReads {
    u64 input_types{};
    u32 vertex_types{~0U};
    u32 color_outputs{~0U};
    bool topology{true};
    bool point_size{true};
};

[[nodiscard]] TranslationState VisibleState(const TranslationState& state,
                                            const TranslationReads& reads) noexcept;

[[nodiscard]] TranslationState MakeTranslationState(const GraphicsFixedState& key_state,
                                                    const RenderPassKey& targets,
                                                    VertexInputMode mode,
                                                    bool must_emulate_scaled_formats);

[[nodiscard]] DynamicFixedState MakeDynamicFixedState(const GraphicsFixedState& state);

struct DynamicStateCaps {
    bool fixed{};
    bool polygon_mode{};
    bool depth_clamp{};
    bool provoking_vertex{};
    bool patch_control_points{};
    bool blend{};
    bool alpha_to_coverage{};
    [[nodiscard]] bool operator==(const DynamicStateCaps&) const = default;
};

[[nodiscard]] DynamicBlendState MakeDynamicBlendState(const GraphicsFixedState& state,
                                                      const RenderPassKey& targets);
void StripDynamicKeyState(GraphicsFixedState& state, const DynamicStateCaps& caps,
                          bool has_tessellation);

[[nodiscard]] bool FormatHasDepth(VkFormat format);
[[nodiscard]] bool FormatHasStencil(VkFormat format);

struct GraphicsPipelineParams {
    const GraphicsFixedState* state{};
    const RenderPassKey* targets{};
    VkRenderPass render_pass{};
    VkPipelineLayout layout{};
    std::span<const VkPipelineShaderStageCreateInfo> stages;
    u32 viewport_count{1};
    u32 attributes_read{};
    u32 color_outputs_written{};
    bool has_tessellation{};
    bool mesh{};
    VertexInputMode vertex_input{VertexInputMode::Static};
    bool dynamic_fixed{};
    bool dynamic_blend{};
    bool dynamic_alpha_to_coverage{};
};

struct GraphicsPipelineDescription {
    GraphicsPipelineDescription() = default;
    GraphicsPipelineDescription(const GraphicsPipelineDescription&) = delete;
    GraphicsPipelineDescription& operator=(const GraphicsPipelineDescription&) = delete;

    boost::container::static_vector<VkVertexInputBindingDescription, MAX_VERTEX_STREAMS>
        vertex_bindings;
    boost::container::static_vector<VkVertexInputBindingDivisorDescriptionEXT, MAX_VERTEX_STREAMS>
        divisors;
    boost::container::static_vector<VkVertexInputAttributeDescription, MAX_VERTEX_ATTRIBUTES>
        vertex_attributes;
    VkPipelineVertexInputStateCreateInfo vertex_input{};
    VkPipelineVertexInputDivisorStateCreateInfoEXT divisor{};
    VkPipelineInputAssemblyStateCreateInfo input_assembly{};
    VkPipelineTessellationStateCreateInfo tessellation{};
    VkPipelineViewportDepthClipControlCreateInfoEXT depth_clip_control{};
    VkPipelineViewportStateCreateInfo viewport{};
    VkPipelineRasterizationStateCreateInfo rasterization{};
    VkPipelineRasterizationProvokingVertexStateCreateInfoEXT provoking_vertex{};
    VkSampleMask sample_mask{};
    VkPipelineMultisampleStateCreateInfo multisample{};
    VkPipelineDepthStencilStateCreateInfo depth_stencil{};
    boost::container::static_vector<VkPipelineColorBlendAttachmentState, MAX_COLOR_TARGETS>
        blend_attachments;
    VkPipelineColorBlendStateCreateInfo color_blend{};
    boost::container::static_vector<VkDynamicState, 32> dynamic_states;
    VkPipelineDynamicStateCreateInfo dynamic_state{};
    VkGraphicsPipelineCreateInfo ci{};
};

void DescribeGraphicsPipeline(const Device& device, const GraphicsPipelineParams& params,
                              GraphicsPipelineDescription& out, std::vector<std::string>& issues);

[[nodiscard]] vk::Pipeline CreateGraphicsPipeline(const Device& device, VkPipelineCache cache,
                                                  const GraphicsPipelineParams& params,
                                                  std::vector<std::string>& issues);

}
