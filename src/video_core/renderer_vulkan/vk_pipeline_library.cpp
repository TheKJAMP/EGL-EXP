// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <span>
#include <string>
#include <type_traits>
#include <utility>

#include <boost/container/static_vector.hpp>
#include <fmt/format.h>

#include "common/cityhash.h"
#include "common/logging.h"
#include "video_core/renderer_vulkan/vk_pipeline_library.h"
#include "video_core/vulkan_common/vulkan_device.h"

namespace Vulkan {
namespace {

class KeyWriter {
public:
    explicit KeyWriter(std::vector<u32>& words_) : words{words_} {}

    void Add(u32 value) {
        words.push_back(value);
    }

    void AddFloat(f32 value) {
        Add(std::bit_cast<u32>(value));
    }

    template <typename Handle>
    void AddHandle(Handle handle) {
        static_assert(sizeof(Handle) == sizeof(u64));
        const u64 value = std::bit_cast<u64>(handle);
        Add(static_cast<u32>(value));
        Add(static_cast<u32>(value >> 32));
    }

    template <typename T>
    void AddArray(const T* data, u32 count) {
        static_assert(std::has_unique_object_representations_v<T>);
        static_assert(sizeof(T) % sizeof(u32) == 0);
        Add(count);
        if (count == 0) {
            return;
        }
        const size_t offset = words.size();
        words.resize(offset + count * sizeof(T) / sizeof(u32));
        std::memcpy(words.data() + offset, data, count * sizeof(T));
    }

private:
    std::vector<u32>& words;
};

template <typename Visit>
bool ForEachNext(const void* next, Visit&& visit) {
    for (auto* it = static_cast<const VkBaseInStructure*>(next); it != nullptr; it = it->pNext) {
        if (!visit(*it)) {
            return false;
        }
    }
    return true;
}

template <typename T>
const T& As(const VkBaseInStructure& base) {
    return *reinterpret_cast<const T*>(&base);
}


bool DescribeStages(KeyWriter& key, std::span<const VkPipelineShaderStageCreateInfo> stages) {
    key.Add(static_cast<u32>(stages.size()));
    for (const VkPipelineShaderStageCreateInfo& stage : stages) {
        if (stage.flags != 0 || stage.pSpecializationInfo != nullptr ||
            std::strcmp(stage.pName, "main") != 0) {
            return false;
        }
        key.Add(stage.stage);
        key.AddHandle(stage.module);
        u32 subgroup_size = 0;
        if (stage.pNext != nullptr) {
            const auto& next = *static_cast<const VkBaseInStructure*>(stage.pNext);
            if (next.sType != VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO_EXT ||
                next.pNext != nullptr) {
                return false;
            }
            subgroup_size = As<VkPipelineShaderStageRequiredSubgroupSizeCreateInfoEXT>(next)
                                .requiredSubgroupSize;
        }
        key.Add(subgroup_size);
    }
    return true;
}

bool DescribeVertexInput(KeyWriter& key, const VkPipelineVertexInputStateCreateInfo* ci) {
    key.Add(ci != nullptr);
    if (ci == nullptr) {
        return true;
    }
    key.Add(ci->flags);
    key.AddArray(ci->pVertexBindingDescriptions, ci->vertexBindingDescriptionCount);
    key.AddArray(ci->pVertexAttributeDescriptions, ci->vertexAttributeDescriptionCount);
    return ForEachNext(ci->pNext, [&](const VkBaseInStructure& next) {
        if (next.sType != VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_DIVISOR_STATE_CREATE_INFO_EXT) {
            return false;
        }
        const auto& divisors = As<VkPipelineVertexInputDivisorStateCreateInfoEXT>(next);
        key.Add(next.sType);
        key.AddArray(divisors.pVertexBindingDivisors, divisors.vertexBindingDivisorCount);
        return true;
    });
}

bool DescribeInputAssembly(KeyWriter& key, const VkPipelineInputAssemblyStateCreateInfo* ci) {
    key.Add(ci != nullptr);
    if (ci == nullptr) {
        return true;
    }
    key.Add(ci->flags);
    key.Add(ci->topology);
    key.Add(ci->primitiveRestartEnable);
    return ci->pNext == nullptr;
}

bool DescribeTessellation(KeyWriter& key, const VkPipelineTessellationStateCreateInfo* ci) {
    key.Add(ci != nullptr);
    if (ci == nullptr) {
        return true;
    }
    key.Add(ci->flags);
    key.Add(ci->patchControlPoints);
    return ci->pNext == nullptr;
}

bool DescribeViewport(KeyWriter& key, const VkPipelineViewportStateCreateInfo* ci) {
    key.Add(ci != nullptr);
    if (ci == nullptr) {
        return true;
    }
    key.Add(ci->flags);
    key.Add(ci->viewportCount);
    key.Add(ci->pViewports != nullptr);
    if (ci->pViewports != nullptr) {
        for (u32 index = 0; index < ci->viewportCount; ++index) {
            const VkViewport& viewport = ci->pViewports[index];
            for (const f32 value : {viewport.x, viewport.y, viewport.width, viewport.height,
                                    viewport.minDepth, viewport.maxDepth}) {
                key.AddFloat(value);
            }
        }
    }
    key.Add(ci->scissorCount);
    key.Add(ci->pScissors != nullptr);
    if (ci->pScissors != nullptr) {
        key.AddArray(ci->pScissors, ci->scissorCount);
    }
    return ForEachNext(ci->pNext, [&](const VkBaseInStructure& next) {
        key.Add(next.sType);
        switch (next.sType) {
        case VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_SWIZZLE_STATE_CREATE_INFO_NV: {
            const auto& swizzle = As<VkPipelineViewportSwizzleStateCreateInfoNV>(next);
            key.Add(swizzle.flags);
            key.AddArray(swizzle.pViewportSwizzles, swizzle.viewportCount);
            return true;
        }
        case VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_DEPTH_CLIP_CONTROL_CREATE_INFO_EXT:
            key.Add(As<VkPipelineViewportDepthClipControlCreateInfoEXT>(next).negativeOneToOne);
            return true;
        default:
            return false;
        }
    });
}

bool DescribeRasterization(KeyWriter& key, const VkPipelineRasterizationStateCreateInfo* ci) {
    key.Add(ci != nullptr);
    if (ci == nullptr) {
        return true;
    }
    key.Add(ci->flags);
    key.Add(ci->depthClampEnable);
    key.Add(ci->rasterizerDiscardEnable);
    key.Add(ci->polygonMode);
    key.Add(ci->cullMode);
    key.Add(ci->frontFace);
    key.Add(ci->depthBiasEnable);
    key.AddFloat(ci->depthBiasConstantFactor);
    key.AddFloat(ci->depthBiasClamp);
    key.AddFloat(ci->depthBiasSlopeFactor);
    key.AddFloat(ci->lineWidth);
    return ForEachNext(ci->pNext, [&](const VkBaseInStructure& next) {
        key.Add(next.sType);
        switch (next.sType) {
        case VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_LINE_STATE_CREATE_INFO_EXT: {
            const auto& line = As<VkPipelineRasterizationLineStateCreateInfoEXT>(next);
            key.Add(line.lineRasterizationMode);
            key.Add(line.stippledLineEnable);
            key.Add(line.lineStippleFactor);
            key.Add(line.lineStipplePattern);
            return true;
        }
        case VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_CONSERVATIVE_STATE_CREATE_INFO_EXT: {
            const auto& conservative =
                As<VkPipelineRasterizationConservativeStateCreateInfoEXT>(next);
            key.Add(conservative.flags);
            key.Add(conservative.conservativeRasterizationMode);
            key.AddFloat(conservative.extraPrimitiveOverestimationSize);
            return true;
        }
        case VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_PROVOKING_VERTEX_STATE_CREATE_INFO_EXT:
            key.Add(As<VkPipelineRasterizationProvokingVertexStateCreateInfoEXT>(next)
                        .provokingVertexMode);
            return true;
        case VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_DEPTH_CLIP_STATE_CREATE_INFO_EXT:
            key.Add(As<VkPipelineRasterizationDepthClipStateCreateInfoEXT>(next).depthClipEnable);
            return true;
        default:
            return false;
        }
    });
}

bool DescribeMultisample(KeyWriter& key, const VkPipelineMultisampleStateCreateInfo* ci) {
    key.Add(ci != nullptr);
    if (ci == nullptr) {
        return true;
    }
    key.Add(ci->flags);
    key.Add(ci->rasterizationSamples);
    key.Add(ci->sampleShadingEnable);
    key.AddFloat(ci->minSampleShading);
    key.Add(ci->pSampleMask != nullptr);
    if (ci->pSampleMask != nullptr) {
        key.AddArray(ci->pSampleMask, (static_cast<u32>(ci->rasterizationSamples) + 31) / 32);
    }
    key.Add(ci->alphaToCoverageEnable);
    key.Add(ci->alphaToOneEnable);
    return ForEachNext(ci->pNext, [&](const VkBaseInStructure& next) {
        key.Add(next.sType);
        switch (next.sType) {
        case VK_STRUCTURE_TYPE_PIPELINE_COVERAGE_TO_COLOR_STATE_CREATE_INFO_NV: {
            const auto& coverage = As<VkPipelineCoverageToColorStateCreateInfoNV>(next);
            key.Add(coverage.flags);
            key.Add(coverage.coverageToColorEnable);
            key.Add(coverage.coverageToColorLocation);
            return true;
        }
        case VK_STRUCTURE_TYPE_PIPELINE_COVERAGE_MODULATION_STATE_CREATE_INFO_NV: {
            const auto& modulation = As<VkPipelineCoverageModulationStateCreateInfoNV>(next);
            key.Add(modulation.flags);
            key.Add(modulation.coverageModulationMode);
            key.Add(modulation.coverageModulationTableEnable);
            key.Add(modulation.coverageModulationTableCount);
            for (u32 i = 0; i < modulation.coverageModulationTableCount; ++i) {
                key.AddFloat(modulation.pCoverageModulationTable[i]);
            }
            return true;
        }
        case VK_STRUCTURE_TYPE_PIPELINE_SAMPLE_LOCATIONS_STATE_CREATE_INFO_EXT: {
            const auto& state = As<VkPipelineSampleLocationsStateCreateInfoEXT>(next);
            const auto& locations = state.sampleLocationsInfo;
            key.Add(state.sampleLocationsEnable);
            key.Add(locations.sampleLocationsPerPixel);
            key.Add(locations.sampleLocationGridSize.width);
            key.Add(locations.sampleLocationGridSize.height);
            key.Add(locations.sampleLocationsCount);
            for (u32 i = 0; i < locations.sampleLocationsCount; ++i) {
                key.AddFloat(locations.pSampleLocations[i].x);
                key.AddFloat(locations.pSampleLocations[i].y);
            }
            return true;
        }
        default:
            return false;
        }
    });
}

bool DescribeDepthStencil(KeyWriter& key, const VkPipelineDepthStencilStateCreateInfo* ci) {
    key.Add(ci != nullptr);
    if (ci == nullptr) {
        return true;
    }
    key.Add(ci->flags);
    key.Add(ci->depthTestEnable);
    key.Add(ci->depthWriteEnable);
    key.Add(ci->depthCompareOp);
    key.Add(ci->depthBoundsTestEnable);
    key.Add(ci->stencilTestEnable);
    key.AddArray(&ci->front, 1);
    key.AddArray(&ci->back, 1);
    key.AddFloat(ci->minDepthBounds);
    key.AddFloat(ci->maxDepthBounds);
    return ci->pNext == nullptr;
}

bool DescribeColorBlend(KeyWriter& key, const VkPipelineColorBlendStateCreateInfo* ci) {
    key.Add(ci != nullptr);
    if (ci == nullptr) {
        return true;
    }
    key.Add(ci->flags);
    key.Add(ci->logicOpEnable);
    key.Add(ci->logicOp);
    key.AddArray(ci->pAttachments, ci->attachmentCount);
    for (const f32 constant : ci->blendConstants) {
        key.AddFloat(constant);
    }
    return ci->pNext == nullptr;
}

void DescribeDynamicState(KeyWriter& key, const VkPipelineDynamicStateCreateInfo* ci) {
    key.Add(ci != nullptr);
    if (ci != nullptr) {
        key.Add(ci->flags);
        key.AddArray(ci->pDynamicStates, ci->dynamicStateCount);
    }
}

bool DescribePart(KeyWriter& key, const VkGraphicsPipelineCreateInfo& part,
                  VkGraphicsPipelineLibraryFlagsEXT subset, const void* shaders) {
    key.Add(subset);
    if (part.layout != VK_NULL_HANDLE) {
        key.AddHandle(shaders);
    }
    key.Add(part.flags);
    key.AddHandle(part.renderPass);
    key.Add(part.subpass);
    DescribeDynamicState(key, part.pDynamicState);
    return DescribeStages(key, {part.pStages, part.stageCount}) &&
           DescribeVertexInput(key, part.pVertexInputState) &&
           DescribeInputAssembly(key, part.pInputAssemblyState) &&
           DescribeTessellation(key, part.pTessellationState) &&
           DescribeViewport(key, part.pViewportState) &&
           DescribeRasterization(key, part.pRasterizationState) &&
           DescribeMultisample(key, part.pMultisampleState) &&
           DescribeDepthStencil(key, part.pDepthStencilState) &&
           DescribeColorBlend(key, part.pColorBlendState);
}

bool HasDynamicState(const VkGraphicsPipelineCreateInfo& ci, VkDynamicState state) {
    if (ci.pDynamicState == nullptr) {
        return false;
    }
    const std::span states{ci.pDynamicState->pDynamicStates, ci.pDynamicState->dynamicStateCount};
    return std::ranges::find(states, state) != states.end();
}

}

VkGraphicsPipelineCreateInfo MakeLibraryPartCreateInfo(
    const VkGraphicsPipelineCreateInfo& ci,
    const VkGraphicsPipelineLibraryCreateInfoEXT& library_info,
    std::span<const VkPipelineShaderStageCreateInfo> stages) {
    static constexpr VkPipelineVertexInputStateCreateInfo EMPTY_VERTEX_INPUT{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .vertexBindingDescriptionCount = 0,
        .pVertexBindingDescriptions = nullptr,
        .vertexAttributeDescriptionCount = 0,
        .pVertexAttributeDescriptions = nullptr,
    };
    static constexpr VkPipelineInputAssemblyStateCreateInfo TRIANGLE_LIST_INPUT_ASSEMBLY{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
        .primitiveRestartEnable = VK_FALSE,
    };
    const VkGraphicsPipelineLibraryFlagsEXT subset = library_info.flags;
    const bool vertex_input = subset == VK_GRAPHICS_PIPELINE_LIBRARY_VERTEX_INPUT_INTERFACE_BIT_EXT;
    const bool pre_rasterization =
        subset == VK_GRAPHICS_PIPELINE_LIBRARY_PRE_RASTERIZATION_SHADERS_BIT_EXT;
    const bool fragment_shader = subset == VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_SHADER_BIT_EXT;
    const bool fragment_output =
        subset == VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_OUTPUT_INTERFACE_BIT_EXT;
    const VkPipelineVertexInputStateCreateInfo* vertex_input_state = nullptr;
    const VkPipelineInputAssemblyStateCreateInfo* input_assembly_state = nullptr;
    if (vertex_input) {
        vertex_input_state =
            ci.pVertexInputState != nullptr ? ci.pVertexInputState : &EMPTY_VERTEX_INPUT;
        input_assembly_state = ci.pInputAssemblyState != nullptr ? ci.pInputAssemblyState
                                                                 : &TRIANGLE_LIST_INPUT_ASSEMBLY;
    }
    return {
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .pNext = &library_info,
        .flags = ci.flags | VK_PIPELINE_CREATE_LIBRARY_BIT_KHR,
        .stageCount = static_cast<u32>(stages.size()),
        .pStages = stages.empty() ? nullptr : stages.data(),
        .pVertexInputState = vertex_input_state,
        .pInputAssemblyState = input_assembly_state,
        .pTessellationState = pre_rasterization ? ci.pTessellationState : nullptr,
        .pViewportState = pre_rasterization ? ci.pViewportState : nullptr,
        .pRasterizationState = pre_rasterization ? ci.pRasterizationState : nullptr,
        .pMultisampleState = vertex_input ? nullptr : ci.pMultisampleState,
        .pDepthStencilState = fragment_shader ? ci.pDepthStencilState : nullptr,
        .pColorBlendState = fragment_output ? ci.pColorBlendState : nullptr,
        .pDynamicState = ci.pDynamicState,
        .layout = pre_rasterization || fragment_shader ? ci.layout : VK_NULL_HANDLE,
        .renderPass = vertex_input ? VK_NULL_HANDLE : ci.renderPass,
        .subpass = vertex_input ? 0 : ci.subpass,
        .basePipelineHandle = VK_NULL_HANDLE,
        .basePipelineIndex = 0,
    };
}

constexpr u64 SLOW_PART_NS = 2'000'000;

struct GraphicsPipelineLibraryCache::Library {
    std::once_flag compiled;
    std::atomic_bool ready{false};
    std::atomic_bool warming{false};
    vk::Pipeline pipeline;
    std::shared_ptr<const void> shaders;
};

size_t GraphicsPipelineLibraryCache::KeyHash::operator()(const Key& key) const noexcept {
    return static_cast<size_t>(Common::CityHash64(reinterpret_cast<const char*>(key.words.data()),
                                                  key.words.size() * sizeof(u32)));
}

GraphicsPipelineLibraryCache::GraphicsPipelineLibraryCache(const Device& device_)
    : device{device_} {}

GraphicsPipelineLibraryCache::~GraphicsPipelineLibraryCache() = default;

void CompileLibraryParts(Common::ThreadWorker& workers, std::span<const size_t> missing,
                         std::function<void(size_t)> compile) {
    struct Batch {
        std::array<std::once_flag, 4> once;
        std::array<std::exception_ptr, 4> errors;
        std::function<void(size_t)> work;

        void Run(size_t index) {
            std::call_once(once[index], [this, index] {
                try {
                    work(index);
                } catch (...) {
                    errors[index] = std::current_exception();
                }
            });
        }
    };
    if (missing.empty()) {
        return;
    }
    auto batch = std::make_shared<Batch>();
    batch->work = std::move(compile);
    for (size_t index : missing.subspan(1)) {
        try {
            workers.QueueWork([batch, index] { batch->Run(index); });
        } catch (...) {
            break;
        }
    }
    batch->Run(missing.front());
    for (size_t i = missing.size(); i > 1; --i) {
        batch->Run(missing[i - 1]);
    }
    batch->work = nullptr;
    for (size_t index : missing) {
        if (batch->errors[index]) {
            std::rethrow_exception(batch->errors[index]);
        }
    }
}

bool GraphicsPipelineLibraryCache::PrepareParts(
    std::array<VkPipeline, 4>& handles, const VkGraphicsPipelineCreateInfo& ci,
    VkPipelineCache pipeline_cache, const std::shared_ptr<const void>& shaders,
    bool cached_parts_only, Common::ThreadWorker* part_workers, bool* all_cached, bool warming) {
    if (all_cached) {
        *all_cached = false;
    }
    if (ci.pNext != nullptr || (ci.flags & ~VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT) != 0) {
        return false;
    }
    boost::container::static_vector<VkPipelineShaderStageCreateInfo, 4> pre_rasterization_stages;
    const VkPipelineShaderStageCreateInfo* fragment_stage{};
    for (u32 index = 0; index < ci.stageCount; ++index) {
        if (ci.pStages[index].stage == VK_SHADER_STAGE_FRAGMENT_BIT) {
            fragment_stage = &ci.pStages[index];
        } else {
            pre_rasterization_stages.push_back(ci.pStages[index]);
        }
    }
    if (ci.pRasterizationState == nullptr || pre_rasterization_stages.empty() ||
        fragment_stage == nullptr) {
        return false;
    }
    if (ci.pRasterizationState->rasterizerDiscardEnable == VK_TRUE &&
        !HasDynamicState(ci, VK_DYNAMIC_STATE_RASTERIZER_DISCARD_ENABLE)) {
        return false;
    }

    struct Part {
        VkGraphicsPipelineLibraryCreateInfoEXT library_info;
        std::span<const VkPipelineShaderStageCreateInfo> stages;
        VkGraphicsPipelineCreateInfo ci;
        Key key;
    };
    const auto library_info = [](VkGraphicsPipelineLibraryFlagsEXT subset) {
        return VkGraphicsPipelineLibraryCreateInfoEXT{
            .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT,
            .pNext = nullptr,
            .flags = subset,
        };
    };
    std::array<Part, 4> parts{{
        {library_info(VK_GRAPHICS_PIPELINE_LIBRARY_VERTEX_INPUT_INTERFACE_BIT_EXT), {}, {}, {}},
        {library_info(VK_GRAPHICS_PIPELINE_LIBRARY_PRE_RASTERIZATION_SHADERS_BIT_EXT),
         {pre_rasterization_stages.data(), pre_rasterization_stages.size()}, {}, {}},
        {library_info(VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_SHADER_BIT_EXT),
         {fragment_stage, 1}, {}, {}},
        {library_info(VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_OUTPUT_INTERFACE_BIT_EXT), {}, {}, {}},
    }};
    for (Part& part : parts) {
        part.ci = MakeLibraryPartCreateInfo(ci, part.library_info, part.stages);
        KeyWriter writer{part.key.words};
        if (!DescribePart(writer, part.ci, part.library_info.flags, shaders.get())) {
            return false;
        }
    }
    boost::container::static_vector<size_t, 4> missing;
    for (size_t index = 0; index < parts.size(); ++index) {
        if (cached_parts_only || part_workers || all_cached) {
            handles[index] = FindLibrary(parts[index].key);
            if (handles[index] != VK_NULL_HANDLE) {
                if (all_cached) {
                    parts_ready[index].fetch_add(1, std::memory_order_relaxed);
                }
                continue;
            }
            if (cached_parts_only) {
                return false;
            }
        }
        if (all_cached) {
            parts_compiled[index].fetch_add(1, std::memory_order_relaxed);
        }
        missing.push_back(index);
    }
    if (all_cached) {
        *all_cached = missing.empty();
    }
    const auto compile = [&](size_t index) {
        handles[index] = GetLibrary(std::move(parts[index].key), parts[index].ci, pipeline_cache,
                                    shaders, warming);
    };
    if (part_workers && missing.size() > 1) {
        CompileLibraryParts(*part_workers, missing, compile);
    } else {
        for (size_t index : missing) {
            compile(index);
        }
    }
    return true;
}

std::array<GraphicsPipelineLibraryCache::PartCounts, 4>
GraphicsPipelineLibraryCache::LinkedParts() const {
    std::array<PartCounts, 4> counts{};
    for (size_t index = 0; index < counts.size(); ++index) {
        counts[index] = {parts_ready[index].load(std::memory_order_relaxed),
                         parts_compiled[index].load(std::memory_order_relaxed)};
    }
    return counts;
}

GraphicsPipelineLibraryCache::SharedWaits GraphicsPipelineLibraryCache::WaitsForWarmParts() const {
    return warm_waits.Read();
}

GraphicsPipelineLibraryCache::SharedWaits GraphicsPipelineLibraryCache::SlowDrawParts() const {
    return slow_draw_parts.Read();
}

void GraphicsPipelineLibraryCache::WaitCounter::Add(u64 ns) {
    count.fetch_add(1, std::memory_order_relaxed);
    total_ns.fetch_add(ns, std::memory_order_relaxed);
    u64 longest = longest_ns.load(std::memory_order_relaxed);
    while (longest < ns &&
           !longest_ns.compare_exchange_weak(longest, ns, std::memory_order_relaxed)) {
    }
}

GraphicsPipelineLibraryCache::SharedWaits GraphicsPipelineLibraryCache::WaitCounter::Read() const {
    return {count.load(std::memory_order_relaxed), total_ns.load(std::memory_order_relaxed),
            longest_ns.load(std::memory_order_relaxed)};
}

bool GraphicsPipelineLibraryCache::WarmParts(const VkGraphicsPipelineCreateInfo& ci,
                                             VkPipelineCache pipeline_cache,
                                             const std::shared_ptr<const void>& shaders) {
    std::array<VkPipeline, 4> handles{};
    return PrepareParts(handles, ci, pipeline_cache, shaders, false, nullptr, nullptr, true);
}

vk::Pipeline GraphicsPipelineLibraryCache::Link(const VkGraphicsPipelineCreateInfo& ci,
                                                VkPipelineCache pipeline_cache,
                                                const std::shared_ptr<const void>& shaders,
                                                bool cached_parts_only,
                                                Common::ThreadWorker* part_workers,
                                                bool* all_cached) {
    std::array<VkPipeline, 4> handles{};
    if (!PrepareParts(handles, ci, pipeline_cache, shaders, cached_parts_only, part_workers,
                      all_cached, false)) {
        return {};
    }
    const VkPipelineLibraryCreateInfoKHR libraries_info{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LIBRARY_CREATE_INFO_KHR,
        .pNext = nullptr,
        .libraryCount = static_cast<u32>(handles.size()),
        .pLibraries = handles.data(),
    };
    return device.GetLogical().CreateGraphicsPipeline(
        {
            .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
            .pNext = &libraries_info,
            .flags = ci.flags,
            .stageCount = 0,
            .pStages = nullptr,
            .pVertexInputState = nullptr,
            .pInputAssemblyState = nullptr,
            .pTessellationState = nullptr,
            .pViewportState = nullptr,
            .pRasterizationState = nullptr,
            .pMultisampleState = nullptr,
            .pDepthStencilState = nullptr,
            .pColorBlendState = nullptr,
            .pDynamicState = nullptr,
            .layout = ci.layout,
            .renderPass = ci.renderPass,
            .subpass = ci.subpass,
            .basePipelineHandle = VK_NULL_HANDLE,
            .basePipelineIndex = 0,
        },
        pipeline_cache);
}

VkPipeline GraphicsPipelineLibraryCache::GetLibrary(
    Key key, const VkGraphicsPipelineCreateInfo& part_ci, VkPipelineCache pipeline_cache,
    const std::shared_ptr<const void>& shaders, bool warming) {
    std::shared_ptr<Library> library;
    {
        std::scoped_lock lock{mutex};
        auto [it, inserted] = libraries.try_emplace(std::move(key));
        if (inserted) {
            it->second = std::make_shared<Library>();
        }
        library = it->second;
    }
    if (library->ready.load(std::memory_order_acquire)) {
        return *library->pipeline;
    }
    const auto start = std::chrono::steady_clock::now();
    bool built_here = false;
    std::call_once(library->compiled, [&] {
        built_here = true;
        library->warming.store(warming, std::memory_order_relaxed);
        library->pipeline = device.GetLogical().CreateGraphicsPipeline(part_ci, pipeline_cache);
        if (part_ci.layout != VK_NULL_HANDLE) {
            library->shaders = shaders;
        }
        library->ready.store(true, std::memory_order_release);
    });
    if (!warming && (built_here || library->warming.load(std::memory_order_relaxed))) {
        const u64 ns = static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                            std::chrono::steady_clock::now() - start)
                                            .count());
        if (!built_here) {
            warm_waits.Add(ns);
        } else if (ns >= SLOW_PART_NS) {
            slow_draw_parts.Add(ns);
        }
    }
    return *library->pipeline;
}

VkPipeline GraphicsPipelineLibraryCache::FindLibrary(const Key& key) {
    std::shared_ptr<Library> library;
    {
        std::scoped_lock lock{mutex};
        const auto it = libraries.find(key);
        if (it == libraries.end()) {
            return VK_NULL_HANDLE;
        }
        library = it->second;
    }
    if (!library->ready.load(std::memory_order_acquire)) {
        return VK_NULL_HANDLE;
    }
    return *library->pipeline;
}

}
