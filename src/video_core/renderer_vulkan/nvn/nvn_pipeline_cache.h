// SPDX-FileCopyrightText: Copyright (c) 2026 seedds (nxnative)
// SPDX-FileCopyrightText: Copyright 2026 Vortex727 (FUKKO)
// SPDX-License-Identifier: GPL-3.0-or-later AND MIT


#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstring>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "common/common_types.h"
#include "shader_recompiler/shader_info.h"
#include "video_core/nvn/shader/nvn_descriptor_layout.h"
#include "video_core/nvn/shader/nvn_program_map.h"
#include "video_core/renderer_vulkan/nvn/nvn_descriptor_template.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace VideoCore {
class ShaderNotify;
class LoadProgressSink;
}

namespace Vulkan {
class Device;
}

namespace Vulkan::Nvn {

namespace VC = VideoCommon::Nvn;

inline constexpr u32 MAX_COLOR_TARGETS = 8;
inline constexpr u32 MAX_VERTEX_ATTRIBUTES = 32;
inline constexpr u32 MAX_VERTEX_STREAMS = 16;
inline constexpr u32 MAX_VIEWPORTS = 16;
inline constexpr u32 STAGE_VERTEX = 0;
inline constexpr u32 STAGE_FRAGMENT = 1;
inline constexpr u32 STAGE_GEOMETRY = 2;
inline constexpr u32 STAGE_TESS_CONTROL = 3;
inline constexpr u32 STAGE_TESS_EVAL = 4;
inline constexpr u32 STAGE_COMPUTE = 5;
inline constexpr u32 STAGE_TASK = 6;
inline constexpr u32 STAGE_MESH = 7;
inline constexpr u32 GRAPHICS_STAGE_COUNT = 8;
inline constexpr u32 STAGE_COUNT = 8;
inline constexpr u32 LOG_MAX_CBUFS = static_cast<u32>(Shader::Info::MAX_CBUFS);

[[nodiscard]] u64 HashProgramStage(std::span<const u8> control, std::span<const u8> code);

enum class VertexInputMode : u32 {
    Static = 0,
    Dynamic = 1,
};

struct GraphicsFixedState {
    u32 topology;
    u32 patch_vertices;
    u32 polygon;
    u32 color;
    u32 channel_mask;
    u32 primitive_restart;
    u32 restart_index;
    u32 sample_mask;
    u32 depth_clamp;
    u32 rasterizer_discard;
    u32 depth_mode;
    u32 window_origin;
    u32 point_size_bits;
    u32 alpha_ref_bits;
    u32 provoking_first;
    u32 pad1;
    u64 depth_stencil;
    std::array<u64, MAX_COLOR_TARGETS> blend;
    std::array<u8, 16> multisample;
    std::array<u32, MAX_VERTEX_ATTRIBUTES> attributes;
    std::array<u32, MAX_VERTEX_STREAMS> stream_stride;
    std::array<u32, MAX_VERTEX_STREAMS> stream_divisor;
    std::array<u8, MAX_VERTEX_ATTRIBUTES> vertex_types;
};
static_assert(sizeof(GraphicsFixedState) % 8 == 0);
static_assert(std::is_trivially_copyable_v<GraphicsFixedState>);

inline constexpr u32 MISSING_INPUT_BINDING = MAX_VERTEX_STREAMS;
inline constexpr std::array<u32, 4> MISSING_INPUT_VALUE{0, 0, 0, 0x3F800000};

struct VertexInput {
    u32 binding_count{};
    u32 attribute_count{};
    u32 used_streams{};
    bool feeds_missing{};
    std::array<VkVertexInputBindingDescription2EXT, MAX_VERTEX_STREAMS + 1> bindings;
    std::array<VkVertexInputAttributeDescription2EXT, MAX_VERTEX_ATTRIBUTES> attributes;
};

struct RenderPassKey {
    std::array<s32, MAX_COLOR_TARGETS> color{};
    s32 depth{};
    u32 samples{1};
    [[nodiscard]] bool operator==(const RenderPassKey&) const = default;
};

struct GuestRenderPassKey {
    std::array<s32, MAX_COLOR_TARGETS> color{};
    s32 depth{};
    u32 samples{1};
};

[[nodiscard]] std::span<const VkSubpassDependency> RenderPassDependencies(bool sync_diet);

struct DynamicFixedState {
    struct StencilFace {
        VkStencilOp fail{VK_STENCIL_OP_KEEP};
        VkStencilOp pass{VK_STENCIL_OP_KEEP};
        VkStencilOp depth_fail{VK_STENCIL_OP_KEEP};
        VkCompareOp compare{VK_COMPARE_OP_ALWAYS};
        [[nodiscard]] bool operator==(const StencilFace&) const = default;
    };
    VkCullModeFlags cull_mode{VK_CULL_MODE_NONE};
    VkFrontFace front_face{VK_FRONT_FACE_COUNTER_CLOCKWISE};
    bool depth_bias_enable{};
    bool depth_test_enable{};
    bool depth_write_enable{};
    VkCompareOp depth_compare_op{VK_COMPARE_OP_ALWAYS};
    bool stencil_test_enable{};
    StencilFace front;
    StencilFace back;
    VkPolygonMode polygon_mode{VK_POLYGON_MODE_FILL};
    bool depth_clamp_enable{};
    VkProvokingVertexModeEXT provoking_vertex_mode{VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT};
    u32 patch_control_points{1};
    [[nodiscard]] bool operator==(const DynamicFixedState&) const = default;
};

struct DynamicBlendState {
    u32 attachment_count{};
    bool logic_op_enable{};
    VkLogicOp logic_op{VK_LOGIC_OP_COPY};
    std::array<VkBool32, MAX_COLOR_TARGETS> blend_enable{};
    std::array<VkColorBlendEquationEXT, MAX_COLOR_TARGETS> equations{};
    std::array<VkColorComponentFlags, MAX_COLOR_TARGETS> write_masks{};

    [[nodiscard]] bool operator==(const DynamicBlendState& o) const noexcept {
        if (attachment_count != o.attachment_count || logic_op_enable != o.logic_op_enable ||
            logic_op != o.logic_op) {
            return false;
        }
        for (u32 i = 0; i < attachment_count; ++i) {
            if (blend_enable[i] != o.blend_enable[i] || write_masks[i] != o.write_masks[i] ||
                std::memcmp(&equations[i], &o.equations[i], sizeof(VkColorBlendEquationEXT)) != 0) {
                return false;
            }
        }
        return true;
    }
};
struct PipelineBase;
namespace Disk {
struct ShaderRecord;
}

class InputsProvider {
public:
    virtual ~InputsProvider() = default;
    [[nodiscard]] virtual std::string DescribeInputs(const PipelineBase* pipeline) const = 0;
};

using TextureInfo = VC::NvnTextureInfo;

struct UncapturedTextureQuery {};

class TextureOracle {
public:
    virtual ~TextureOracle() = default;
    [[nodiscard]] virtual TextureInfo Query(u32 stage, const VC::NvnHandleRecord& record) const = 0;
    [[nodiscard]] virtual std::unique_ptr<TextureOracle> Freeze(u32 stage_mask) const {
        (void)stage_mask;
        return nullptr;
    }
};

struct StageProgram {
    u64 hash{};
    const std::vector<u8>* control{};
    const std::vector<u8>* code{};
};

struct GraphicsRequest {
    std::array<StageProgram, GRAPHICS_STAGE_COUNT> stages;
    GraphicsFixedState state{};
    RenderPassKey targets;
    const TextureOracle* oracle{};
    const InputsProvider* inputs{};
    const GuestRenderPassKey* guest_targets{};
};

[[nodiscard]] bool StoresGlobalMemory(const GraphicsRequest& request) noexcept;

[[nodiscard]] bool ShadesEarlierDepth(const GraphicsFixedState& state) noexcept;

[[nodiscard]] constexpr bool MaySkipUnbuiltDraw(bool stores_memory, bool depth_target,
                                                u32 element_count,
                                                bool shades_earlier_depth) noexcept {
    if (stores_memory || shades_earlier_depth) {
        return false;
    }
    return depth_target || element_count > 6;
}

struct TextureQuery {
    u32 stage{};
    VC::NvnHandleRecord record;
    TextureInfo info;
    u8 reads{VC::TextureRead::All};

    [[nodiscard]] bool Matches(const TextureInfo& current) const {
        return VC::VisibleTextureInfo(info, reads) == VC::VisibleTextureInfo(current, reads);
    }

    [[nodiscard]] bool IsCombined() const {
        return stage < STAGE_COUNT && !record.storage_image && record.bank == VC::HandleBank &&
               record.offset >= VC::CombinedHandleBase && record.offset < VC::CombinedHandleEnd &&
               record.offset % VC::HandleStride == 0;
    }
};

struct PipelineStage {
    bool present{};
    u32 stage{};
    std::shared_ptr<const std::vector<u32>> program_constants;
    std::array<u32, 3> workgroup_size{};
    u32 shared_memory_size{};
};
struct PipelineLogInfo {
    std::array<std::shared_ptr<const Disk::ShaderRecord>, STAGE_COUNT> records;
    std::array<std::array<u32, LOG_MAX_CBUFS>, STAGE_COUNT> cbuf_used{};
    u32 cbuf_known{};
    std::array<std::string, STAGE_COUNT> ir;
    double compile_ms{};
    u32 variant{};
    bool from_disk{};
};


struct SharedPipelineLayout {
    vk::DescriptorSetLayout set_layout;
    vk::DescriptorSetLayout bindless_layout;
    vk::PipelineLayout layout;
    vk::DescriptorUpdateTemplate update_template;
    bool push_descriptors{};
    u32 push_constant_size{};
    DescriptorTemplateLayout descriptor_scratch;
};

struct PipelineBase {
    std::shared_ptr<const SharedPipelineLayout> shared_layout;
    std::shared_ptr<const void> linked_library_cache;
    vk::Pipeline pipeline;
    VkPipelineLayout layout{VK_NULL_HANDLE};
    VkDescriptorSetLayout set_layout{VK_NULL_HANDLE};
    VkDescriptorSetLayout bindless_layout{VK_NULL_HANDLE};
    VkDescriptorUpdateTemplate update_template{VK_NULL_HANDLE};
    bool push_descriptors{};
    VC::DescriptorLayout descriptors;
    u32 push_constant_size{};
    VkShaderStageFlags push_constant_stages{};
    VC::ComputeDriverLayout compute_layout;
    std::vector<TextureQuery> queries;
    bool queries_handle_bank_only{true};
    bool queries_combined_only{};
    u32 query_stage_mask{0};
    std::shared_ptr<PipelineLogInfo> log;
    std::atomic<bool> logged{false};
    enum class Arrival : u8 { Live, Preloaded, Prefetched };
    Arrival arrival{Arrival::Live};
    std::atomic<bool> observed{};
    std::array<PipelineStage, STAGE_COUNT> stages;
    [[nodiscard]] bool QueriesMatch(const TextureOracle& oracle) const;
};

struct GraphicsPipeline : PipelineBase {
    VkRenderPass render_pass{VK_NULL_HANDLE};
    u32 viewport_count{1};
    u32 attributes_read{};
    u64 input_types{};
    u32 color_outputs_written{};
    bool dynamic_vertex_input{};
    bool mesh{};
    bool dynamic_fixed{};
    bool dynamic_polygon_mode{};
    bool dynamic_depth_clamp{};
    bool dynamic_provoking_vertex{};
    bool dynamic_patch_control_points{};
    bool dynamic_blend{};
    bool dynamic_alpha_to_coverage{};
    u32 color_attachment_count{};
    DynamicFixedState fixed_values;
    bool fast_linked{};
    std::atomic<bool> optimize_deferred{false};
    std::atomic<u64> optimize_last_present{0};
    u32 optimize_present_count{0};
    vk::Pipeline optimized;
    std::atomic<VkPipeline> optimized_handle{VK_NULL_HANDLE};

    [[nodiscard]] VkPipeline Handle() const noexcept {
        const VkPipeline best = optimized_handle.load(std::memory_order_acquire);
        return best != VK_NULL_HANDLE ? best : *pipeline;
    }
};

struct ComputeRequest {
    StageProgram program;
    const TextureOracle* oracle{};
    const InputsProvider* inputs{};
    VC::NvnEnvironmentOptions environment;
};

struct ComputePipeline : PipelineBase {
};

struct PipelineCacheOptions {
    std::array<u8, 32> game_build_id{};
    bool read_portable_discovery{};
    bool record_portable_discovery{};
    std::filesystem::path directory;
    bool driver_cache_file{true};
    std::string revision;
    std::string translation_epoch;
    u64 title_id{};
    bool preload{true};
    bool allow_dynamic_vertex_input{true};
    bool feed_missing_inputs{true};
    bool async_compile{false};
    bool prefetch_graphics{false};
    bool graphics_pipeline_library{false};
    u32 gpl_optimize_after_presents{0};
    bool sync_diet{false};
    VideoCore::ShaderNotify* shader_notify{};
    VideoCore::LoadProgressSink* load_progress{};
    bool raw_miss_reporting{false};
    bool dedup_dynamic_state{false};
};

struct PipelineCacheStats {
    u64 loaded{};
    u64 compiled_at_runtime{};
    u64 translation_failures{};
    u64 rejected_shaders{};
    u64 disk_entries_written{};
    u64 disk_rejected{};
    u64 variants_retranslated{};
    u64 async_queued{};
    u64 async_failed{};
    u64 async_not_ready{};
    u64 preload_promoted{};
    u64 preload_waits{};
    u64 preload_wait_ns{};
    u64 prefetch_queued{};
    u64 prefetch_used{};
    u64 gpl_fast_links{};
    u64 gpl_cached_links{};
    u64 gpl_translations_reused{};
    u64 stages_reused{};
    u64 gpl_modules_reused{};
    u64 gpl_whole{};
    u64 gpl_optimized{};
    u64 gpl_shader_sets_warmed{};
    u64 compute_programs_warmed{};
    u64 programs_prepared{};
    u64 graphics_pipelines{};
    u64 compute_pipelines{};
    u64 lowered_programs{};
};

inline constexpr u16 RENDER_PASS_CLEAR_DEPTH = 1u << 8;
inline constexpr u16 RENDER_PASS_CLEAR_STENCIL = 1u << 9;

class PipelineCache {
public:
    PipelineCache(const Device& device, PipelineCacheOptions options);
    ~PipelineCache();
    [[nodiscard]] bool RecordsPortableDiscovery() const;

    PipelineCache(const PipelineCache&) = delete;
    PipelineCache& operator=(const PipelineCache&) = delete;

    [[nodiscard]] std::shared_ptr<GraphicsPipeline> GetGraphics(const GraphicsRequest& request,
                                                                bool* not_ready = nullptr,
                const std::function<void(u64)>& look_ahead = {});
    [[nodiscard]] bool CanPrefetch() const;
    void PrefetchGraphics(const GraphicsRequest& request, u64 current_key);
    bool PrefetchCompute(const ComputeRequest& request, u64 skip_hash, bool movie = false);
    [[nodiscard]] std::shared_ptr<ComputePipeline> GetCompute(
        const ComputeRequest& request, bool* not_ready = nullptr,
        const std::function<void(u64)>& look_ahead = {});
    void LogComputeFallback(const ComputeRequest& request, std::string_view reason);

    void PrepareCompute(const StageProgram& program, const std::shared_ptr<const void>& owner,
                        bool first = false);
    void PrepareProgram(const std::array<StageProgram, STAGE_COUNT>& stages,
                        std::shared_ptr<const void> owner);
    void OnPresent();
    void NoteGraphicsUsed(GraphicsPipeline& pipeline);
    [[nodiscard]] bool UsesGraphicsPipelineLibrary() const noexcept;
    [[nodiscard]] bool SyncDiet() const noexcept;

    [[nodiscard]] VkRenderPass GetRenderPass(const RenderPassKey& key,
                                             bool read_only_depth = false,
                                             u16 clear_mask = 0);

    [[nodiscard]] const Shader::Profile& Profile() const noexcept;
    [[nodiscard]] VertexInputMode VertexInput() const noexcept;

    void NoteIssue(const std::string& reason);

    void Flush();

    void ClearShaders();
    [[nodiscard]] u64 ShaderGeneration() const noexcept;

    [[nodiscard]] PipelineCacheStats Stats() const;

    struct Row {
        std::string reason;
        u64 count;
    };
    void CollectRows(std::vector<Row>& out) const;

    struct Impl;

private:
    std::unique_ptr<Impl> impl;
};

}
