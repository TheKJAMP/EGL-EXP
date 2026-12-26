// SPDX-FileCopyrightText: Copyright (c) 2026 seedds (nxnative)
// SPDX-FileCopyrightText: Copyright 2026 Vortex727 (FUKKO)
// SPDX-License-Identifier: GPL-3.0-or-later AND MIT

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>

#include <fmt/format.h>

#include "common/boot_counter.h"
#include "common/cityhash.h"
#include "common/diag_request.h"
#include "common/frame_stats.h"
#include "common/logging.h"
#include "common/scope_exit.h"
#include "shader_recompiler/stage.h"
#include "video_core/nvn/state_layouts.h"
#include "video_core/nvn/timestamp_mode.h"
#include "video_core/nvn_draw_probe.h"
#include "video_core/shader_log.h"
#include "video_core/renderer_vulkan/nvn/nvn_barrier.h"
#include "video_core/renderer_vulkan/nvn/nvn_draw.h"
#include "video_core/renderer_vulkan/nvn/nvn_draw_plan.h"
#include "video_core/renderer_vulkan/nvn/nvn_format.h"
#include "video_core/renderer_vulkan/nvn/nvn_pipeline_state.h"
#include "video_core/renderer_vulkan/nvn/nvn_texture_layout.h"
#include "video_core/renderer_vulkan/nvn/nvn_viewport.h"

namespace Vulkan::Nvn {
namespace {

constexpr u32 DIRTY_VIEWPORT = 1u << 0;
constexpr u32 DIRTY_SCISSOR = 1u << 1;
constexpr u32 DIRTY_BLEND = 1u << 2;
constexpr u32 DIRTY_STENCIL = 1u << 3;
constexpr u32 DIRTY_BIAS = 1u << 4;
constexpr u32 DIRTY_LINE = 1u << 5;

constexpr u32 PATCHES = 14;
constexpr u32 NO_TARGET_SURFACE_CLIP = 32768;

u32 Mip(u32 size, u32 level) {
    return (std::max)(size >> level, 1u);
}

template <typename T>
bool ReplaceState(T& current, const T& value, bool elide) {
    if (elide && current == value) {
        return false;
    }
    current = value;
    return true;
}

template <typename Prefix, typename Element>
std::span<const Element> Array(const VC::RecordHeader* header, const Prefix* prefix, u32 count) {
    const u32 available =
        (header->size - static_cast<u32>(sizeof(VC::RecordHeader) + sizeof(Prefix))) /
        static_cast<u32>(sizeof(Element));
    return {VC::TrailingArray<Element>(prefix), (std::min)(count, available)};
}

struct AttachmentFormat {
    VkFormat format{VK_FORMAT_UNDEFINED};
    VkImageAspectFlags aspect{};
    bool attachable{};
    bool depth_or_stencil{};
};

}

DrawContext::DrawContext(Context::Impl& impl_, u32 queue_)
    : impl{impl_}, resources{*impl_.draw_resources}, queue{queue_},
      costsplit{impl_.costsplit.get()} {
    pipeline_memo.resize(2048 / PipelineSet::Ways);
    std::memset(&fixed, 0, sizeof(fixed));
    fixed.blend.fill(VC::BlendState::Defaults());
    fixed.color = VC::ColorState::Defaults();
    fixed.channel_mask = VC::ChannelMaskState::Defaults();
    fixed.polygon = VC::PolygonState::Defaults();
    fixed.depth_stencil = VC::DepthStencilState::Defaults();
    fixed.patch_vertices = 3;
    fixed.sample_mask = 0xFFFFFFFFu;
    for (u32 i = 0; i < MAX_VIEWPORTS; ++i) {
        depth_ranges[i] = {0.0f, 1.0f};
    }
}

DrawContext::~DrawContext() {
    impl.uniform_snapshots.Deactivate(usnap);
    for (const BindlessState::Entry& entry : bindless.entries) {
        if (const std::shared_ptr<Storage> s = entry.storage_ref.lock()) {
            --s->bindless_tracked_count;
            if (entry.any) {
                --s->bindless_active_count;
            }
        }
    }
    bindless.entries.clear();
    bindless.storage_slots.clear();
    bindless.serial_slots.clear();
}

void DrawContext::BeginSubmission(DrawHost& host_, const VC::Submission& submission_) {
    host = &host_;
    submission = &submission_;
    usnap.Reset(submission_.uniform_snapshot.get(), submission_.seq);
    impl.uniform_snapshots.Activate(usnap);
    pass_open = false;
    pipeline_dirty = true;
    vertex_dirty = true;
    dynamic_dirty = ~0u;
    bound_pipeline = VK_NULL_HANDLE;
    vertex_input_set = false;
    inline_updates.clear();
    ClearInlineUniformCopies();
    pending_clears.Reset();
    shadows.clear();
    ClearStagedVertex();
    extra_uses.clear();
    set_pool.reset();
    set_pool_used = 0;
    last_kept = nullptr;
    last_compute_kept = nullptr;
    movie_network_input.reset();
    movie_network_skip = 0;
    compute_groups = {};
    compute_thread_group = {};
    last_framebuffer.handle = VK_NULL_HANDLE;
    pass_key_valid = false;
    resources.RefreshSamplerSetting();

    auto& fresh = resources.unsubmitted_programs;
    if (!fresh.empty()) {
        const auto& retained = submission_.retained_serials;
        const auto count = std::count_if(retained.begin(), retained.end(),
                                         [&](u64 serial) { return fresh.contains(serial); });
        if (count != 0) {
            if (resources.Cache().CanPrefetch()) {
                try {
                    PrefetchUpcomingGraphics(last_mode, 0, 0, static_cast<size_t>(count));
                } catch (const std::exception& error) {
                    LOG_WARNING(Render_Vulkan, "[nvn] program lookahead: {}", error.what());
                }
            }
            for (u64 serial : retained) {
                fresh.erase(serial);
            }
        }
    }
}

void DrawContext::EndSubmission() {
    if (!capture_buffers.empty()) [[unlikely]] {
        CaptureDropBuffers();
    }
    host = nullptr;
    submission = nullptr;
    impl.uniform_snapshots.Deactivate(usnap);
    usnap.Reset(nullptr);
    pass_open = false;
    inline_updates.clear();
    ClearInlineUniformCopies();
    pending_clears.Reset();
    shadows.clear();
    ClearStagedVertex();
    extra_uses.clear();
    set_pool.reset();
    if (texture_slots_cleaned_epoch != impl.texture_epoch) {
        for (TextureSlot& slot : texture_slots) {
            if (slot.texture && !slot.texture->live) {
                slot = {};
            }
        }
        texture_slots_cleaned_epoch = impl.texture_epoch;
    }
}

void DrawContext::OnSegmentBegin(bool keep_shadows) {
    pass_open = false;
    pass_shader_writes = false;
    pass_buffer_writes = false;
    pass_reads.Clear();
    pass_has_color = false;
    pass_has_depth = false;
    pipeline_dirty = true;
    vertex_dirty = true;
    dynamic_dirty = ~0u;
    if (!keep_shadows) {
        shadows.clear();
    }
    ClearStagedVertex();
    ClearInlineUniformCopies();
    bound_pipeline = VK_NULL_HANDLE;
    bound_state.Reset();
    vertex_input_set = false;
    fixed_state_set = false;
    patch_control_points_set = false;
    blend_state_set = false;
    alpha_to_coverage_set = false;
}

void DrawContext::OnSegmentEnd() {
    EndPass(BreakCause::SegmentEnd);
}


bool DrawContext::Handle(const VC::RecordHeader* header) {
    using VC::Op;
    const auto op = static_cast<Op>(header->op);
    const size_t payload_size = header->size - sizeof(VC::RecordHeader);
    const auto fits = [&](size_t size) {
        if (payload_size < size) {
            host->HostFailed(fmt::format("op {}", header->op),
                             fmt::format("payload is {} bytes, expected {}", payload_size, size));
            return false;
        }
        return true;
    };
    switch (op) {
    case Op::SetRenderTargets:
        if (fits(sizeof(VC::SetRenderTargetsPayload))) {
            SetRenderTargets(header);
        }
        return true;
    case Op::ClearColor:
        if (fits(sizeof(VC::ClearColorPayload))) {
            ClearColor(*VC::RecordPayload<VC::ClearColorPayload>(header));
        }
        return true;
    case Op::ClearDepthStencil:
        if (fits(sizeof(VC::ClearDepthStencilPayload))) {
            ClearDepthStencil(*VC::RecordPayload<VC::ClearDepthStencilPayload>(header));
        }
        return true;
    case Op::SetViewports:
        if (fits(sizeof(VC::SetViewportsPayload))) {
            const auto* p = VC::RecordPayload<VC::SetViewportsPayload>(header);
            const auto values =
                Array<VC::SetViewportsPayload, VC::ViewportRect>(header, p, p->count);
            bool changed = false;
            for (u32 i = 0;
                 i < values.size() && p->first < MAX_VIEWPORTS && i < MAX_VIEWPORTS - p->first;
                 ++i) {
                const u32 slot = p->first + i;
                const u32 bit = 1u << slot;
                changed |= (viewports_set & bit) == 0;
                changed |=
                    ReplaceDynamicState(viewports[slot], values[i], !Debug::Get().no_state_elide);
                viewports_set |= bit;
            }
            if (changed) {
                dynamic_dirty |= DIRTY_VIEWPORT;
            }
        }
        return true;
    case Op::SetScissors:
        if (fits(sizeof(VC::SetScissorsPayload))) {
            const auto* p = VC::RecordPayload<VC::SetScissorsPayload>(header);
            const auto values = Array<VC::SetScissorsPayload, VC::ScissorRect>(header, p, p->count);
            bool changed = false;
            for (u32 i = 0;
                 i < values.size() && p->first < MAX_VIEWPORTS && i < MAX_VIEWPORTS - p->first;
                 ++i) {
                const u32 slot = p->first + i;
                const u32 bit = 1u << slot;
                changed |= (scissors_set & bit) == 0;
                changed |=
                    ReplaceDynamicState(scissors[slot], values[i], !Debug::Get().no_state_elide);
                scissors_set |= bit;
            }
            if (changed) {
                dynamic_dirty |= DIRTY_SCISSOR;
            }
        }
        return true;
    case Op::SetDepthRanges:
        if (fits(sizeof(VC::SetDepthRangesPayload))) {
            const auto* p = VC::RecordPayload<VC::SetDepthRangesPayload>(header);
            const auto values =
                Array<VC::SetDepthRangesPayload, VC::DepthRange>(header, p, p->count);
            bool changed = false;
            for (u32 i = 0;
                 i < values.size() && p->first < MAX_VIEWPORTS && i < MAX_VIEWPORTS - p->first;
                 ++i) {
                changed |= ReplaceDynamicState(depth_ranges[p->first + i], values[i],
                                               !Debug::Get().no_state_elide);
            }
            if (changed) {
                dynamic_dirty |= DIRTY_VIEWPORT;
            }
        }
        return true;
    case Op::BindProgram:
        if (fits(sizeof(VC::BindProgramPayload))) {
            SetProgram(*VC::RecordPayload<VC::BindProgramPayload>(header));
        }
        return true;
    case Op::BindState:
        if (fits(sizeof(VC::BindStatePayload))) {
            BindState(header);
        }
        return true;
    case Op::BindVertexAttribs:
        if (fits(sizeof(VC::BindVertexAttribsPayload))) {
            BindVertexAttribs(header);
        }
        return true;
    case Op::BindVertexStreams:
        if (fits(sizeof(VC::BindVertexStreamsPayload))) {
            BindVertexStreams(header);
        }
        return true;
    case Op::BindVertexBuffers:
        if (fits(sizeof(VC::BindVertexBuffersPayload))) {
            BindVertexBuffers(header);
        }
        return true;
    case Op::BindUniformBuffers:
    case Op::BindStorageBuffers:
        if (fits(sizeof(VC::BindBuffersPayload))) {
            BindBuffers(header, op == Op::BindUniformBuffers);
        }
        return true;
    case Op::BindTextures:
    case Op::BindSeparateTextures:
    case Op::BindSeparateSamplers:
    case Op::BindImages:
        if (fits(sizeof(VC::BindHandlesPayload))) {
            BindHandles(header, op);
        }
        return true;
    case Op::SetStencil:
        if (fits(sizeof(VC::SetStencilPayload))) {
            SetStencil(*VC::RecordPayload<VC::SetStencilPayload>(header));
        }
        return true;
    case Op::SetPolygonOffset:
        if (fits(sizeof(VC::SetPolygonOffsetPayload))) {
            const auto* p = VC::RecordPayload<VC::SetPolygonOffsetPayload>(header);
            const f32 values[]{p->factor, p->units, p->clamp};
            if (ReplaceDynamicState(polygon_offset, values, !Debug::Get().no_state_elide)) {
                dynamic_dirty |= DIRTY_BIAS;
            }
        }
        return true;
    case Op::Draw:
        if (fits(sizeof(VC::DrawPayload))) {
            Draw(*VC::RecordPayload<VC::DrawPayload>(header));
        }
        return true;
    case Op::DrawIndexed:
        if (fits(sizeof(VC::DrawIndexedPayload))) {
            DrawIndexed(*VC::RecordPayload<VC::DrawIndexedPayload>(header));
        }
        return true;
    case Op::DrawMeshTasks:
        if (fits(sizeof(VC::DrawMeshTasksPayload))) {
            DrawMeshTasks(*VC::RecordPayload<VC::DrawMeshTasksPayload>(header));
        }
        return true;
    case Op::Dispatch:
        if (fits(sizeof(VC::DispatchPayload))) {
            Dispatch(*VC::RecordPayload<VC::DispatchPayload>(header));
        }
        return true;
    case Op::EvaluateDlss:
        if (fits(sizeof(VC::EvaluateDlssPayload))) {
            EvaluateDlssOp(*VC::RecordPayload<VC::EvaluateDlssPayload>(header));
        }
        return true;
    case Op::Barrier:
        render_target_epoch.OnBarrier();
        if (fits(sizeof(VC::BarrierPayload))) {
            const u32 bits = VC::RecordPayload<VC::BarrierPayload>(header)->bits;
            if (pass_open) {
                if (pass_shader_writes && NvnBarrierOrders(bits)) {
                    EndPass(BreakCause::Barrier);
                    host->HostMarkWritten();
                } else {
                    if (NvnBarrierOrders(bits) && host->HostReportsPending()) {
                        host->HostMarkReportsOrdered();
                    }
                    if (NvnBarrierOrders(bits)) {
                        pass_reads.OnBarrier();
                    }
                    ++counters.barriers_kept;
                }
            } else if (NvnBarrierOrdersDispatches(bits) || !impl.dispatch_order_by_barriers) {
                if (host->HostReportsPending()) {
                    host->HostMarkReportsOrdered();
                }
                host->HostMarkWritten();
            } else {
                if (NvnBarrierOrders(bits) && host->HostReportsPending()) {
                    host->HostMarkReportsOrdered();
                }
                ++counters.barriers_without_wait;
            }
        }
        return true;
    case Op::SetTexturePool:
    case Op::SetSamplerPool:
        if (fits(sizeof(VC::SetPoolPayload))) {
            const u32 base = VC::RecordPayload<VC::SetPoolPayload>(header)->base;
            const bool texture = op == Op::SetTexturePool;
            (texture ? texture_pool_base : sampler_pool_base) = base;
            std::vector<u32>& seen = pool_bases_logged[texture ? 0 : 1];
            if (std::find(seen.begin(), seen.end(), base) == seen.end() && seen.size() < 64) {
                seen.push_back(base);
                LOG_INFO(Render_Vulkan, "[nvn] {} pool bound at base {} of the global id space",
                         texture ? "texture" : "sampler", base);
            }
        }
        return true;
    case Op::SetBlendColor:
        if (fits(sizeof(VC::SetBlendColorPayload))) {
            if (ReplaceDynamicState(blend_color,
                                    VC::RecordPayload<VC::SetBlendColorPayload>(header)->color,
                                    !Debug::Get().no_state_elide)) {
                dynamic_dirty |= DIRTY_BLEND;
            }
        }
        return true;
    case Op::SetDepthClamp:
        if (fits(sizeof(VC::EnablePayload))) {
            const u32 value = VC::RecordPayload<VC::EnablePayload>(header)->enable ? 1u : 0u;
            pipeline_dirty |= ReplaceState(fixed.depth_clamp, value, !Debug::Get().no_state_elide);
        }
        return true;
    case Op::SetAlphaRef:
        if (fits(sizeof(VC::SetAlphaRefPayload))) {
            const u32 value =
                std::bit_cast<u32>(VC::RecordPayload<VC::SetAlphaRefPayload>(header)->reference);
            pipeline_dirty |=
                ReplaceState(fixed.alpha_ref_bits, value, !Debug::Get().no_state_elide);
        }
        return true;
    case Op::PushConstants:
        if (fits(sizeof(VC::PushConstantsPayload))) {
            PushConstantsOp(header);
        }
        return true;
    case Op::UpdateUniformBuffer:
        if (fits(sizeof(VC::UpdateUniformBufferPayload))) {
            UpdateUniformBuffer(header);
        }
        return true;
    case Op::SetPrimitiveRestart:
        if (fits(sizeof(VC::SetPrimitiveRestartPayload))) {
            const auto* p = VC::RecordPayload<VC::SetPrimitiveRestartPayload>(header);
            const u32 enabled = p->enable ? 1u : 0u;
            const u32 index = p->enable ? p->index : 0u;
            pipeline_dirty |=
                ReplaceState(fixed.primitive_restart, enabled, !Debug::Get().no_state_elide);
            pipeline_dirty |=
                ReplaceState(fixed.restart_index, index, !Debug::Get().no_state_elide);
        }
        return true;
    case Op::SetViewportSwizzles:
        host->HostUnsupported("SetViewportSwizzles", "viewport swizzles are not applied");
        return true;
    case Op::BindTransformFeedbackBuffer:
    case Op::TransformFeedbackState:
    case Op::DrawTransformFeedback:
        host->HostUnsupported("TransformFeedback", "transform feedback is not supported");
        return true;
    case Op::SetRasterizerDiscard:
        if (fits(sizeof(VC::EnablePayload))) {
            const u32 value = VC::RecordPayload<VC::EnablePayload>(header)->enable ? 1u : 0u;
            pipeline_dirty |=
                ReplaceState(fixed.rasterizer_discard, value, !Debug::Get().no_state_elide);
        }
        return true;
    case Op::SetSampleMask:
        if (fits(sizeof(VC::U32Payload))) {
            const u32 value = VC::RecordPayload<VC::U32Payload>(header)->value;
            pipeline_dirty |= ReplaceState(fixed.sample_mask, value, !Debug::Get().no_state_elide);
        }
        return true;
    case Op::SetProvokingVertex:
        if (fits(sizeof(VC::U32Payload))) {
            const u32 last = VC::RecordPayload<VC::U32Payload>(header)->value & 1;
            const u32 value = last != 0 ? 0u : 1u;
            pipeline_dirty |=
                ReplaceState(fixed.provoking_first, value, !Debug::Get().no_state_elide);
        }
        return true;
    case Op::SetPatchSize:
        if (fits(sizeof(VC::U32Payload))) {
            const u32 vertices = VC::RecordPayload<VC::U32Payload>(header)->value;
            pipeline_dirty |=
                ReplaceState(fixed.patch_vertices, vertices, !Debug::Get().no_state_elide);
        }
        return true;
    case Op::SetPointSize:
        if (fits(sizeof(VC::F32Payload))) {
            const u32 value =
                std::bit_cast<u32>(VC::RecordPayload<VC::F32Payload>(header)->value);
            pipeline_dirty |=
                ReplaceState(fixed.point_size_bits, value, !Debug::Get().no_state_elide);
        }
        return true;
    case Op::SetLineWidth:
        if (fits(sizeof(VC::F32Payload))) {
            if (ReplaceDynamicState(line_width, VC::RecordPayload<VC::F32Payload>(header)->value,
                                    !Debug::Get().no_state_elide)) {
                dynamic_dirty |= DIRTY_LINE;
            }
        }
        return true;
    case Op::DrawTexture:
        host->HostUnsupported("DrawTexture", "DrawTexture is not implemented");
        return true;
    default:
        return false;
    }
}


void DrawContext::SetProgram(const VC::BindProgramPayload& p) {
    bool changed = false;
    for (u32 stage = 0; stage < BIND_STAGES; ++stage) {
        if ((p.stages >> stage) & 1) {
            changed |= stages[stage].program_serial != p.program_serial;
            stages[stage].program_serial = p.program_serial;
        }
    }
    pipeline_dirty |= Debug::Get().no_state_elide || changed;
}

void DrawContext::BindState(const VC::RecordHeader* header) {
    const auto* p = VC::RecordPayload<VC::BindStatePayload>(header);
    const u8* bytes = reinterpret_cast<const u8*>(p + 1);
    const u32 available = header->size - static_cast<u32>(sizeof(VC::RecordHeader) + sizeof(*p));
    if (p->kind >= 6 || p->size != VC::STATE_OBJECT_SIZES[p->kind] || available < p->size) {
        host->HostFailed("BindState",
                         fmt::format("bad state object (kind {}, size {})", p->kind, p->size));
        return;
    }
    const bool elide = !Debug::Get().no_state_elide;
    const auto assign = [&](auto& destination, const auto& value) {
        return ReplaceState(destination, value, elide);
    };
    bool changed = false;
    switch (static_cast<VC::StateKind>(p->kind)) {
    case VC::StateKind::Blend: {
        u64 word;
        std::memcpy(&word, bytes, sizeof(word));
        const u32 target = VC::BlendState::TargetIndex(word);
        changed = assign(fixed.blend[target], word);
        break;
    }
    case VC::StateKind::Color: {
        u32 word;
        std::memcpy(&word, bytes, sizeof(word));
        changed = assign(fixed.color, word);
        break;
    }
    case VC::StateKind::ChannelMask: {
        u32 word;
        std::memcpy(&word, bytes, sizeof(word));
        changed = assign(fixed.channel_mask, word);
        break;
    }
    case VC::StateKind::Multisample: {
        decltype(fixed.multisample) words{};
        std::memcpy(words.data(), bytes, VC::MultisampleState::SIZE);
        changed = assign(fixed.multisample, words);
        break;
    }
    case VC::StateKind::Polygon: {
        u32 word;
        std::memcpy(&word, bytes, sizeof(word));
        changed = assign(fixed.polygon, word);
        break;
    }
    case VC::StateKind::DepthStencil: {
        u64 word;
        std::memcpy(&word, bytes, sizeof(word));
        changed = assign(fixed.depth_stencil, word);
        break;
    }
    }
    pipeline_dirty |= changed;
}

void DrawContext::BindVertexAttribs(const VC::RecordHeader* header) {
    const auto* p = VC::RecordPayload<VC::BindVertexAttribsPayload>(header);
    const auto words = Array<VC::BindVertexAttribsPayload, u32>(header, p, p->count);
    decltype(fixed.attributes) attributes{};
    for (u32 i = 0; i < words.size() && i < MAX_VERTEX_ATTRIBUTES; ++i) {
        attributes[i] = words[i];
    }
    if (!Debug::Get().no_state_elide && fixed.attributes == attributes) {
        return;
    }
    fixed.attributes = attributes;
    vertex_layout_dirty = true;
    pipeline_dirty = true;
}

void DrawContext::BindVertexStreams(const VC::RecordHeader* header) {
    const auto* p = VC::RecordPayload<VC::BindVertexStreamsPayload>(header);
    const auto values =
        Array<VC::BindVertexStreamsPayload, VC::VertexStreamState>(header, p, p->count);
    decltype(fixed.stream_stride) strides{};
    decltype(fixed.stream_divisor) divisors{};
    for (u32 i = 0; i < values.size() && i < MAX_VERTEX_STREAMS; ++i) {
        strides[i] = values[i].stride;
        divisors[i] = values[i].divisor;
    }
    if (!Debug::Get().no_state_elide && fixed.stream_stride == strides &&
        fixed.stream_divisor == divisors) {
        return;
    }
    fixed.stream_stride = strides;
    fixed.stream_divisor = divisors;
    vertex_layout_dirty = true;
    pipeline_dirty = true;
}

void DrawContext::BindVertexBuffers(const VC::RecordHeader* header) {
    const auto* p = VC::RecordPayload<VC::BindVertexBuffersPayload>(header);
    const auto ranges = Array<VC::BindVertexBuffersPayload, VC::BufferRange>(header, p, p->count);
    for (u32 i = 0; i < ranges.size() && p->first + i < MAX_VERTEX_STREAMS; ++i) {
        vertex_buffers[p->first + i] = ranges[i];
    }
    vertex_dirty = true;
}

void DrawContext::BindBuffers(const VC::RecordHeader* header, bool uniform) {
    const auto* p = VC::RecordPayload<VC::BindBuffersPayload>(header);
    if (p->stage >= BIND_STAGES) {
        host->HostFailed("BindBuffers", fmt::format("stage {}", p->stage));
        return;
    }
    const auto ranges = Array<VC::BindBuffersPayload, VC::BufferRange>(header, p, p->count);
    auto& table = uniform ? stages[p->stage].uniform : stages[p->stage].storage;
    bool changed = false;
    for (u32 i = 0; i < ranges.size() && p->first + i < table.size(); ++i) {
        changed |= table[p->first + i].address != ranges[i].address ||
                   table[p->first + i].size != ranges[i].size;
        table[p->first + i] = {ranges[i].address, ranges[i].size};
    }
    if (uniform) {
        if (p->stage == STAGE_COMPUTE && (Debug::Get().no_state_elide || changed)) {
            compute_uniform_gen = ++bank_clock;
        }
    } else if (Debug::Get().no_state_elide || changed) {
        storage_gen[p->stage] = ++bank_clock;
    }
}

void DrawContext::BindHandles(const VC::RecordHeader* header, VC::Op op) {
    const auto* p = VC::RecordPayload<VC::BindHandlesPayload>(header);
    if (p->stage >= BIND_STAGES) {
        host->HostFailed("BindHandles", fmt::format("stage {}", p->stage));
        return;
    }
    const auto handles = Array<VC::BindHandlesPayload, u64>(header, p, p->count);
    StageBindings& stage = stages[p->stage];
    bool changed = false;
    for (u32 i = 0; i < handles.size(); ++i) {
        const u32 slot = p->first + i;
        switch (op) {
        case VC::Op::BindTextures:
            if (slot < stage.combined.size()) {
                changed |= stage.combined[slot] != handles[i];
                stage.combined[slot] = handles[i];
            }
            break;
        case VC::Op::BindSeparateTextures:
            if (slot < stage.separate_texture.size()) {
                changed |= stage.separate_texture[slot] != handles[i];
                stage.separate_texture[slot] = handles[i];
            }
            break;
        case VC::Op::BindSeparateSamplers:
            if (slot < stage.separate_sampler.size()) {
                changed |= stage.separate_sampler[slot] != handles[i];
                stage.separate_sampler[slot] = handles[i];
            }
            break;
        default:
            if (slot < stage.image.size()) {
                changed |= stage.image[slot] != handles[i];
                stage.image[slot] = handles[i];
            }
            break;
        }
    }
    if (Debug::Get().no_state_elide || changed) {
        handle_gen[p->stage] = ++bank_clock;
    }
}

void DrawContext::SetStencil(const VC::SetStencilPayload& p) {
    bool changed = false;
    for (u32 face = 0; face < 2; ++face) {
        if (((p.face >> face) & 1) == 0) {
            continue;
        }
        StencilFace& state = stencil[face];
        const u32 value = static_cast<u32>(p.value) & 0xFF;
        switch (p.which) {
        case 0:
            changed |= ReplaceDynamicState(state.value_mask, value, !Debug::Get().no_state_elide);
            break;
        case 1:
            changed |= ReplaceDynamicState(state.write_mask, value, !Debug::Get().no_state_elide);
            break;
        default:
            changed |= ReplaceDynamicState(state.reference, value, !Debug::Get().no_state_elide);
            break;
        }
    }
    if (changed) {
        dynamic_dirty |= DIRTY_STENCIL;
    }
}

void DrawContext::PushConstantsOp(const VC::RecordHeader* header) {
    const auto* p = VC::RecordPayload<VC::PushConstantsPayload>(header);
    const u32 available = header->size - static_cast<u32>(sizeof(VC::RecordHeader) + sizeof(*p));
    const u32 size = (std::min)(p->size, available);
    if (p->word >= VC::PushConstantTables || p->offset >= VC::PushConstantTableSize ||
        size > VC::PushConstantTableSize - p->offset) {
        host->HostUnsupported("PushConstants",
                              fmt::format("table {} range {:#x}+{:#x} is out of bounds",
                                          p->word, p->offset, size));
        return;
    }
    u8* const dest = push_constants[p->compute ? 1 : 0].data() +
                     p->word * VC::PushConstantTableSize + p->offset;
    if (!Debug::Get().no_state_elide &&
        std::memcmp(dest, p + 1, size) == 0) {
        return;
    }
    std::memcpy(dest, p + 1, size);
    push_gen[p->compute ? 1 : 0] = ++bank_clock;
}

void DrawContext::UpdateUniformBuffer(const VC::RecordHeader* header) {
    const auto* p = VC::RecordPayload<VC::UpdateUniformBufferPayload>(header);
    const u32 available = header->size - static_cast<u32>(sizeof(VC::RecordHeader) + sizeof(*p));
    const u64 size = (std::min<u64>)(p->size, available);
    if (size == 0) {
        return;
    }
    u8* pointer = nullptr;
    const BufferRef slice = AllocArena(size, 16, &pointer);
    if (!slice.buffer) {
        host->HostFailed("UpdateUniformBuffer", "no arena space");
        return;
    }
    std::memcpy(pointer, reinterpret_cast<const u8*>(p + 1), size);
    inline_begin = inline_updates.empty() ? p->address : (std::min)(inline_begin, p->address);
    inline_end = inline_updates.empty() ? p->address + size : (std::max)(inline_end, p->address + size);
    inline_updates.push_back({p->address, size, reinterpret_cast<const u8*>(p + 1), slice.buffer,
                              slice.offset});
    ++counters.inline_updates;
}

std::optional<VkDescriptorBufferInfo> DrawContext::CachedUniformCopy(u64 address, u64 size,
                                                                     u64 current_seq) {
    constexpr size_t MaxCopies = 64;
    const u64 pool_generation = impl.pool_generation.load(std::memory_order_acquire);
    const u64 mapping_generation = impl.mkw_mapping_generation;
    InlineUniformCopy* entry = nullptr;
    InlineUniformCopy* free_slot = nullptr;
    InlineUniformCopy* oldest = nullptr;
    for (InlineUniformCopy& candidate : inline_uniform_copies) {
        if (candidate.valid && candidate.address == address && candidate.size == size) {
            entry = &candidate;
            break;
        }
        if (!candidate.valid && free_slot == nullptr) {
            free_slot = &candidate;
        }
        if (oldest == nullptr || candidate.tick < oldest->tick) {
            oldest = &candidate;
        }
    }
    const auto initialize = [&](InlineUniformCopy& copy) {
        copy.valid = true;
        copy.address = address;
        copy.size = size;
        copy.applied = 0;
        copy.pool_generation = pool_generation;
        copy.mapping_generation = mapping_generation;
        copy.bytes.resize(static_cast<size_t>(size));
        if (const u8* source = impl.GuestPointer(address, size)) {
            std::memcpy(copy.bytes.data(), source, static_cast<size_t>(size));
        } else if (VC::GuestMemory* memory = impl.guest.load(std::memory_order_acquire);
                   !memory || !memory->Read(address, copy.bytes.data(), size)) {
            std::memset(copy.bytes.data(), 0, static_cast<size_t>(size));
        }
        impl.ApplyPendingInlineWrites(address, copy.bytes.data(), size, current_seq);
        copy.result = {};
    };
    if (entry == nullptr) {
        if (inline_uniform_copies.size() < MaxCopies) {
            inline_uniform_copies.emplace_back();
            entry = &inline_uniform_copies.back();
        } else if (free_slot != nullptr) {
            entry = free_slot;
        } else {
            entry = oldest;
        }
        initialize(*entry);
    } else if (entry->pool_generation != pool_generation ||
               entry->mapping_generation != mapping_generation ||
               entry->applied > inline_updates.size()) {
        initialize(*entry);
    }
    bool changed = !entry->result.buffer;
    for (size_t i = entry->applied; i < inline_updates.size(); ++i) {
        const InlineUpdate& update = inline_updates[i];
        const u64 begin = (std::max)(update.address, address);
        const u64 end = (std::min)(update.address + update.size, address + size);
        if (begin >= end) {
            continue;
        }
        std::memcpy(entry->bytes.data() + (begin - address),
                    update.data + (begin - update.address), static_cast<size_t>(end - begin));
        changed = true;
    }
    entry->applied = inline_updates.size();
    entry->tick = ++inline_uniform_copy_tick;
    if (changed) {
        u8* pointer = nullptr;
        const BufferRef copy = AllocArena(size, 256, &pointer);
        if (!copy.buffer) {
            entry->valid = false;
            entry->result = {};
            entry->applied = 0;
            return std::nullopt;
        }
        std::memcpy(pointer, entry->bytes.data(), static_cast<size_t>(size));
        entry->result = copy;
    }
    return VkDescriptorBufferInfo{entry->result.buffer, entry->result.offset, size};
}

void DrawContext::ClearInlineUniformCopies() noexcept {
    for (InlineUniformCopy& entry : inline_uniform_copies) {
        entry.valid = false;
        entry.applied = 0;
        entry.result = {};
    }
}

void DrawContext::InvalidateInlineUniformCopies(const Pool& pool, u64 offset, u64 size) noexcept {
    if (inline_uniform_copies.empty() || size == 0 || offset >= pool.size) {
        return;
    }
    const u64 begin = pool.address + offset;
    const u64 end = begin + (std::min)(size, pool.size - offset);
    for (InlineUniformCopy& entry : inline_uniform_copies) {
        if (!entry.valid) {
            continue;
        }
        if (entry.address < end && begin < entry.address + entry.size) {
            entry.valid = false;
            entry.applied = 0;
            entry.result = {};
        }
    }
}


void DrawContext::SetRenderTargets(const VC::RecordHeader* header) {
    const auto* p = VC::RecordPayload<VC::SetRenderTargetsPayload>(header);
    const u32 total = p->color_count + p->has_depth;
    const auto refs = Array<VC::SetRenderTargetsPayload, VC::RenderTargetRef>(header, p, total);
    if (p->color_count > MAX_COLOR_TARGETS || refs.size() < total) {
        host->HostFailed("SetRenderTargets", fmt::format("{} color targets", p->color_count));
        return;
    }
    ++counters.render_targets_ops;
    {
        bool same = p->color_count == color_target_count &&
                    (p->has_depth != 0) == (depth_target.ref.texture.serial != 0);
        for (u32 i = 0; same && i < total; ++i) {
            const TargetBinding& bound = i < p->color_count ? color_targets[i] : depth_target;
            same = std::memcmp(&bound.game_ref, &refs[i], sizeof(VC::RenderTargetRef)) == 0;
        }
        if (same) {
            ++counters.render_targets_same;
            return;
        }
    }
    render_target_epoch.OnTargetChange();
    EndPass(BreakCause::SetRenderTargets);
    const auto resolve = [&](const VC::RenderTargetRef& ref) {
        TargetBinding binding;
        binding.ref = ref;
        binding.game_ref = ref;
        if (ref.texture.serial != 0) {
            if (const auto it = impl.textures.find(ref.texture.serial); it != impl.textures.end()) {
                binding.texture = it->second;
                impl.NoteUse(*it->second, host->HostFlight().seq);
                if (std::shared_ptr<Texture> alias = impl.TargetAlias(*it->second, binding.ref)) {
                    binding.texture = std::move(alias);
                    binding.alias = true;
                }
            }
        }
        return binding;
    };
    color_target_count = p->color_count;
    for (u32 i = 0; i < MAX_COLOR_TARGETS; ++i) {
        color_targets[i] = i < p->color_count ? resolve(refs[i]) : TargetBinding{};
    }
    depth_target = p->has_depth ? resolve(refs[p->color_count]) : TargetBinding{};
    if (depth_target.texture && NetworkReplacementWanted()) {
        for (u32 i = 0; i < color_target_count; ++i) {
            if (color_targets[i].texture) {
                impl.pass_depth_of_color[color_targets[i].texture->serial] =
                    depth_target.texture->serial;
            }
        }
    }
    DecideTargetScale();
    pipeline_dirty = true;
    dynamic_dirty |= DIRTY_VIEWPORT | DIRTY_SCISSOR;
}

void DrawContext::DecideTargetScale() {
    pass_key_valid = false;
    targets_scaled = false;
    const Rescale::Factor factor = impl.RescaleFactor();
    if (!factor.Active()) {
        return;
    }
    std::array<Rescale::Shape, MAX_COLOR_TARGETS> colors;
    std::array<TargetBinding*, MAX_COLOR_TARGETS> color_bindings{};
    size_t color_count = 0;
    for (u32 i = 0; i < color_target_count; ++i) {
        TargetBinding& target = color_targets[i];
        if (!target.texture) {
            continue;
        }
        if (!target.texture->storage) {
            return;
        }
        colors[color_count] = impl.RescaleShapeOf(*target.texture->storage, target.alias);
        color_bindings[color_count++] = &target;
    }
    Rescale::Shape depth;
    const bool has_depth = depth_target.texture != nullptr;
    if (has_depth) {
        if (!depth_target.texture->storage) {
            return;
        }
        depth = impl.RescaleShapeOf(*depth_target.texture->storage, depth_target.alias);
    }
    if (color_count == 0 && !has_depth) {
        return;
    }
    if (!Rescale::PassScaled(factor, std::span<const Rescale::Shape>{colors.data(), color_count},
                             has_depth ? &depth : nullptr, impl.rescale_scene_sizes)) {
        ++impl.stats.rescale_native_passes;
        return;
    }
    std::array<std::shared_ptr<Texture>, MAX_COLOR_TARGETS + 1> twins;
    for (size_t i = 0; i < color_count; ++i) {
        twins[i] = impl.ScaledTextureOf(*color_bindings[i]->texture);
        if (!twins[i]) {
            return;
        }
    }
    if (has_depth) {
        twins[MAX_COLOR_TARGETS] = impl.ScaledTextureOf(*depth_target.texture);
        if (!twins[MAX_COLOR_TARGETS]) {
            return;
        }
    }
    for (size_t i = 0; i < color_count; ++i) {
        color_bindings[i]->native = std::move(color_bindings[i]->texture);
        color_bindings[i]->texture = std::move(twins[i]);
        impl.rescale_scene_sizes.Add(colors[i].width, colors[i].height);
    }
    if (has_depth) {
        depth_target.native = std::move(depth_target.texture);
        depth_target.texture = std::move(twins[MAX_COLOR_TARGETS]);
    }
    targets_scaled = true;
    target_scale = factor;
}

namespace {

AttachmentFormat FormatOf(const Device& device, const Texture& texture,
                          const VC::RenderTargetRef& ref) {
    AttachmentFormat result;
    HostFormat host = texture.host;
    if (ref.view.set_format) {
        if (const auto resolved = ResolveHostFormat(device, ref.view.format)) {
            host = *resolved;
        }
    }
    result.format = host.format;
    result.attachable = host.attachable;
    result.depth_or_stencil = host.depth || host.stencil;
    result.aspect =
        (host.depth ? static_cast<VkImageAspectFlags>(VK_IMAGE_ASPECT_DEPTH_BIT) : 0u) |
        (host.stencil ? static_cast<VkImageAspectFlags>(VK_IMAGE_ASPECT_STENCIL_BIT) : 0u);
    if (result.aspect == 0) {
        result.aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    }
    return result;
}

[[nodiscard]] Storage* CanonicalTargetStorage(const std::shared_ptr<Texture>& texture,
                                              const std::shared_ptr<Texture>& native) noexcept {
    const Texture* const tex = native ? native.get() : texture.get();
    if (!tex || !tex->storage) {
        return nullptr;
    }
    Storage* const st = tex->storage.get();
    return st->scale_owner != nullptr ? st->scale_owner : st;
}

}

bool DrawContext::NamesNoTarget() const {
    for (u32 i = 0; i < color_target_count; ++i) {
        if (color_targets[i].ref.texture.serial != 0) {
            return false;
        }
    }
    return depth_target.ref.texture.serial == 0;
}

bool DrawContext::TargetsUsable() const {
    bool any = false;
    for (u32 i = 0; i < color_target_count; ++i) {
        const TargetBinding& target = color_targets[i];
        if (!target.texture) {
            continue;
        }
        if (!target.texture->storage || target.texture->storage->image_failed) {
            return false;
        }
        any = true;
    }
    if (depth_target.texture) {
        if (!depth_target.texture->storage || depth_target.texture->storage->image_failed) {
            return false;
        }
        any = true;
    }
    return any || NamesNoTarget();
}

std::string DrawContext::DescribeUnusableTargets() const {
    const auto describe = [&](const TargetBinding& target, std::string_view slot) -> std::string {
        const u64 serial = target.ref.texture.serial;
        if (serial == 0) {
            return {};
        }
        if (!target.texture) {
            return fmt::format("{} texture {:#x} unknown; ", slot, serial);
        }
        const Texture& texture = *target.texture;
        const VC::TextureDesc& d = texture.desc;
        if (texture.storage && !texture.storage->image_failed) {
            return {};
        }
        std::string why;
        if (texture.storage) {
            why = "its image failed";
        } else if (d.view_of != 0) {
            why = fmt::format("view of {} texture {:#x}",
                              impl.textures.contains(d.view_of) ? "storage-less" : "unknown",
                              d.view_of);
        } else if (!ResolveHostFormat(impl.device, d.format)) {
            why = "format has no host counterpart";
        } else if (d.target == static_cast<s32>(TexTarget::Buffer)) {
            why = "texture buffer";
        } else {
            why = "not created";
        }
        return fmt::format("{} texture {:#x} (target {} format {:#x} {}x{}x{} levels {} samples {} "
                           "flags {:#x} view_of {:#x} view format {:#x}/{} layers {}+{}/{}) has no "
                           "storage: {}; ",
                           slot, serial, d.target, d.format, d.width, d.height, d.depth, d.levels,
                           d.samples, d.flags, d.view_of, d.view.format, d.view.set_format,
                           d.view.min_layer, d.view.nlayers, d.view.set_layers, why);
    };
    std::string out;
    for (u32 i = 0; i < color_target_count; ++i) {
        out += describe(color_targets[i], fmt::format("color {}", i));
    }
    out += describe(depth_target, "depth");
    if (out.empty()) {
        out = "no target resolved";
    }
    return out;
}

bool DrawContext::ShapeOf(const TargetBinding& target, bool is_depth, AttachmentShape& out) {
    const Texture& texture = *target.texture;
    const Storage& storage = *texture.storage;
    const AttachmentFormat format = FormatOf(impl.device, texture, target.ref);
    const bool is_3d = storage.type == VK_IMAGE_TYPE_3D;
    if (!format.attachable || is_depth != format.depth_or_stencil ||
        (is_3d && (storage.create_flags & VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT) == 0)) {
        host->HostUnsupported(
            "SetRenderTargets",
            fmt::format("texture {:#x} (format {} attachable={} type={} depth_or_stencil={}) "
                        "cannot be {} attachment",
                        texture.serial, static_cast<int>(format.format), format.attachable,
                        static_cast<int>(storage.type), format.depth_or_stencil,
                        is_depth ? "a depth" : "a color"));
        return false;
    }
    {
        const s32 view_format = RenderTargetFormat(texture, target.ref);
        const BlockInfo view_block = FormatBlockInfo(view_format);
        const BlockInfo storage_block = FormatBlockInfo(storage.desc.format);
        if (view_block.bytes != 0 && storage_block.bytes != 0 &&
            (view_block.bytes != storage_block.bytes || view_block.width != storage_block.width ||
             view_block.height != storage_block.height)) {
            const TextureLayoutDesc& d = storage.desc;
            host->HostUnsupported(
                "SetRenderTargets",
                fmt::format("texture {:#x} (format {:#x}, {}x{} blocks of {} bytes) level {} "
                            "layer {} through a view of format {:#x} ({}x{} blocks of {} bytes); "
                            "storage target {} {}x{}x{} levels {} flags {:#x} pkg_block_h {:#x} "
                            "samples {}, view layers {}+{} set {}",
                            texture.serial, storage.desc.format, storage_block.width,
                            storage_block.height, storage_block.bytes, target.ref.texture.level,
                            target.ref.texture.layer, view_format, view_block.width,
                            view_block.height, view_block.bytes, d.target, d.width, d.height,
                            d.depth, d.levels, d.flags, d.pkg_block_h, d.samples,
                            target.ref.view.min_layer, target.ref.view.nlayers,
                            target.ref.view.set_layers));
            return false;
        }
    }
    const u32 level = target.ref.texture.level;
    const u32 layer = target.ref.texture.layer;
    const u32 total = is_3d ? Mip(storage.extent.depth, level) : storage.layers;
    if (level >= storage.levels || layer >= total) {
        host->HostFailed("SetRenderTargets",
                         fmt::format("texture {:#x} level {} layer {} out of range", texture.serial,
                                     level, layer));
        return false;
    }
    const u32 count = RenderTargetLayerCount(target.ref.view.set_layers != 0,
                                             target.ref.view.nlayers, layer, total);
    out.format = format.format;
    out.layer_count = count;
    out.extent = {Mip(storage.extent.width, level), Mip(storage.extent.height, level)};
    out.key = ViewKey{
        .format = format.format,
        .type = count == 1 ? VK_IMAGE_VIEW_TYPE_2D : VK_IMAGE_VIEW_TYPE_2D_ARRAY,
        .aspect = format.aspect,
        .base_level = level,
        .levels = 1,
        .base_layer = layer,
        .layers = count,
        .swizzle = 0,
    };
    return true;
}

void DrawContext::NoteFlipTarget(const std::shared_ptr<Storage>& storage,
                                 VkImageLayout sampled_layout) {
    if (!storage->flip_layout) {
        storage->flip_layout = std::make_shared<VkImageLayout>(storage->current_layout);
    }
    if (flip_targets.Note(storage, sampled_layout, storage->flip_layout)) {
        ++counters.flip_targets_replaced;
    }
}

void DrawContext::RevertTargetScale() {
    for (u32 i = 0; i < color_target_count; ++i) {
        if (color_targets[i].native) {
            color_targets[i].texture = std::move(color_targets[i].native);
        }
    }
    if (depth_target.native) {
        depth_target.texture = std::move(depth_target.native);
    }
    targets_scaled = false;
    pass_key_valid = false;
}

bool DrawContext::BeginPass(bool read_only_depth) {
    movie_network_input.reset();
    movie_network_skip = 0;
    if (pass_open && pass_read_only_depth != read_only_depth) {
        EndPass(BreakCause::LayoutChange);
    }
    if (pass_open) {
        return true;
    }
    if (read_only_depth && (pending_clears.clear_depth || pending_clears.clear_stencil)) {
        FlushPendingClears(BreakCause::LayoutChange);
    }
    const PendingClears clears = pending_clears;
    pending_clears.Reset();
    if (targets_scaled) {
        bool made = true;
        for (u32 i = 0; i < color_target_count; ++i) {
            made = made && (!color_targets[i].native ||
                            impl.EnsureImage(*color_targets[i].texture->storage));
        }
        made = made && (!depth_target.native || impl.EnsureImage(*depth_target.texture->storage));
        if (!made) {
            RevertTargetScale();
            LOG_WARNING(
                Render_Vulkan,
                "[nvn] resolution scale: a scaled render target image could not be created; "
                "this target set draws at the guest size");
        }
    }
    RenderPassKey key{};
    struct Attachment {
        Texture* texture;
        Storage* storage;
        AttachmentShape shape;
        VkImageView view;
    };
    std::array<Attachment, MAX_COLOR_TARGETS + 1> attachments{};
    u32 attachment_count = 0;
    u16 clear_mask = 0;
    std::array<VkClearValue, MAX_COLOR_TARGETS + 1> clear_values{};
    VkExtent2D extent{~0u, ~0u};
    VkExtent2D native_extent{~0u, ~0u};
    u32 layers = ~0u;
    u32 samples = 1;
    const Device& device = impl.device;

    const auto add = [&](TargetBinding& target, bool is_depth, u32 slot) {
        AttachmentShape shape;
        if (!ShapeOf(target, is_depth, shape)) {
            return false;
        }
        Texture& texture = *target.texture;
        Storage& storage = *texture.storage;
        extent.width = (std::min)(extent.width, shape.extent.width);
        extent.height = (std::min)(extent.height, shape.extent.height);
        if (target.native) {
            const Storage& guest = *target.native->storage;
            const u32 level = target.ref.texture.level;
            native_extent.width = (std::min)(native_extent.width, Mip(guest.extent.width, level));
            native_extent.height =
                (std::min)(native_extent.height, Mip(guest.extent.height, level));
        } else {
            native_extent.width = (std::min)(native_extent.width, shape.extent.width);
            native_extent.height = (std::min)(native_extent.height, shape.extent.height);
        }
        layers = (std::min)(layers, shape.layer_count);
        samples = static_cast<u32>(storage.samples);
        (is_depth ? key.depth : key.color[slot]) = static_cast<s32>(shape.format);
        if (is_depth) {
            if (clears.clear_depth && storage.host.depth) {
                clear_mask |= RENDER_PASS_CLEAR_DEPTH;
            }
            if (clears.clear_stencil && storage.host.stencil) {
                clear_mask |= RENDER_PASS_CLEAR_STENCIL;
            }
            clear_values[attachment_count].depthStencil = {clears.depth, clears.stencil};
        } else if ((clears.color_mask & (1u << slot)) != 0) {
            clear_mask |= static_cast<u16>(1u << slot);
            clear_values[attachment_count].color = clears.color[slot];
        }
        attachments[attachment_count++] = {&texture, &storage, shape, VK_NULL_HANDLE};
        return true;
    };
    for (u32 slot = 0; slot < color_target_count; ++slot) {
        if (color_targets[slot].texture && !add(color_targets[slot], false, slot)) {
            return false;
        }
    }
    u32 render_pass_color_attachments = 0;
    for (u32 slot = 0; slot < MAX_COLOR_TARGETS; ++slot) {
        if (key.color[slot] != 0) {
            render_pass_color_attachments = slot + 1;
        }
    }
    if (depth_target.texture && !add(depth_target, true, 0)) {
        return false;
    }
    if (attachment_count == 0) {
        if (!NamesNoTarget()) {
            return false;
        }
        extent = {(std::min)(NO_TARGET_SURFACE_CLIP, device.GetMaxFramebufferWidth()),
                  (std::min)(NO_TARGET_SURFACE_CLIP, device.GetMaxFramebufferHeight())};
        native_extent = extent;
        layers = 1;
    }
    key.samples = samples;

    transition_scratch.clear();
    for (u32 i = 0; i < attachment_count; ++i) {
        Attachment& attachment = attachments[i];
        const bool is_depth = attachment.storage->host.depth || attachment.storage->host.stencil;
        host->HostNoteTouched(attachment.texture->storage);
        if (Storage* const owner = attachment.storage->scale_owner) {
            if (!host->HostPrepareScaledTarget(*owner)) {
                host->HostFailed("SetRenderTargets",
                                 fmt::format("no scaled image for render target {:#x}",
                                             attachment.texture->serial));
                return false;
            }
        } else if (attachment.storage->scaled) {
            host->HostMakeNativeCurrent(*attachment.storage);
        }
        if (attachment.storage->pending_unrestricted_formats ||
            !attachment.storage->FormatListAllows(attachment.shape.key.format)) {
            if (!host->HostUpgradeImageCaps(*attachment.storage, false, true)) {
                host->HostFailed("SetRenderTargets", fmt::format("no image for render target {:#x}",
                                                                 attachment.texture->serial));
                return false;
            }
        }
        if (!host->HostEnsureAttachmentContents(*attachment.storage)) {
            host->HostFailed("SetRenderTargets", fmt::format("no image for render target {:#x}",
                                                             attachment.texture->serial));
            return false;
        }
        const VkImageLayout depth_layout = read_only_depth
            ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL
            : VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        transition_scratch.emplace_back(attachment.storage,
                                        is_depth ? depth_layout
                                                 : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
    }
    for (size_t i = 0; i < flip_targets.Size();) {
        if (!flip_targets[i].MayNeedFlip() && !flip_targets[i].target.expired()) {
            ++i;
            continue;
        }
        const std::shared_ptr<Storage> flip = flip_targets[i].target.lock();
        if (!flip) {
            flip_targets.Erase(i);
            continue;
        }
        const size_t index = i++;
        if (!flip->image || !IsFlipTargetLayout(flip->current_layout)) {
            continue;
        }
        flip_targets.Touch(index);
        bool is_target_of_pass = false;
        for (u32 a = 0; a < attachment_count; ++a) {
            is_target_of_pass |= attachments[a].storage == flip.get();
        }
        if (!is_target_of_pass) {
            host->HostNoteTouched(flip);
            transition_scratch.emplace_back(flip.get(), flip_targets[index].sampled_layout);
            ++counters.flip_transitions;
        }
    }
    PrefetchMirrors();
    host->HostTransitionMany(transition_scratch);
    host->HostFlushBarrier();
    StageVertexRanges();

    for (u32 i = 0; i < attachment_count; ++i) {
        Attachment& attachment = attachments[i];
        attachment.view = resources.GetView(*attachment.texture, attachment.shape.key, true);
        if (!attachment.view) {
            host->HostFailed("SetRenderTargets",
                             fmt::format("no image view for {:#x}", attachment.texture->serial));
            return false;
        }
        if (attachment.storage->scale_owner == nullptr) {
            impl.NoteUse(*attachment.texture, host->HostFlight().seq);
        }
    }

    const VkRenderPass base_render_pass = resources.Cache().GetRenderPass(key, read_only_depth, 0);
    if (!base_render_pass) {
        host->HostFailed("SetRenderTargets", "render pass creation failed");
        return false;
    }
    const VkRenderPass render_pass =
        clear_mask != 0 ? resources.Cache().GetRenderPass(key, read_only_depth, clear_mask)
                        : base_render_pass;
    if (!render_pass) {
        host->HostFailed("SetRenderTargets", "clear render pass creation failed");
        return false;
    }
    std::array<VkImageView, MAX_COLOR_TARGETS + 1> views{};
    for (u32 i = 0; i < attachment_count; ++i) {
        views[i] = attachments[i].view;
    }
    try {
        const u64 fb_epoch = resources.framebuffer_views_epoch;
        if (framebuffer_cache_epoch != fb_epoch) {
            framebuffer_cache.clear();
            framebuffer_cache_epoch = fb_epoch;
            last_framebuffer.handle = VK_NULL_HANDLE;
        }
        const u64 seq = host->HostFlight().seq;
        VkFramebuffer framebuffer = last_framebuffer.handle;
        if (!framebuffer || last_framebuffer.epoch != fb_epoch ||
            last_framebuffer.retained_seq != seq || last_framebuffer.pass != base_render_pass ||
            last_framebuffer.extent.width != extent.width ||
            last_framebuffer.extent.height != extent.height || last_framebuffer.layers != layers ||
            last_framebuffer.count != attachment_count || last_framebuffer.views != views) {
            const FramebufferKey fb_key{base_render_pass, extent, layers, attachment_count, views};
            auto it = framebuffer_cache.find(fb_key);
            if (it != framebuffer_cache.end()) {
                CachedFramebuffer& cached = it->second;
                cached.last_used_seq = seq;
                if (cached.last_retained_seq != seq) {
                    host->HostFlight().keepalive.push_back(cached.fb);
                    cached.last_retained_seq = seq;
                }
                framebuffer = **cached.fb;
            } else {
                if (framebuffer_cache.size() >= FRAMEBUFFER_CACHE_MAX) {
                    auto victim = framebuffer_cache.begin();
                    for (auto iter = std::next(victim); iter != framebuffer_cache.end(); ++iter) {
                        if (iter->second.last_used_seq < victim->second.last_used_seq) {
                            victim = iter;
                        }
                    }
                    framebuffer_cache.erase(victim);
                }
                auto created =
                    std::make_shared<vk::Framebuffer>(device.GetLogical().CreateFramebuffer({
                        .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
                        .pNext = nullptr,
                        .flags = 0,
                        .renderPass = base_render_pass,
                        .attachmentCount = attachment_count,
                        .pAttachments = views.data(),
                        .width = extent.width,
                        .height = extent.height,
                        .layers = layers,
                    }));
                framebuffer = **created;
                host->HostFlight().keepalive.push_back(created);
                framebuffer_cache.emplace(fb_key, CachedFramebuffer{std::move(created), seq, seq});
            }
            last_framebuffer = {base_render_pass, framebuffer, extent,           layers,
                                views,            attachment_count, fb_epoch, seq};
        }
        const VkRenderPassBeginInfo begin{
            .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
            .pNext = nullptr,
            .renderPass = render_pass,
            .framebuffer = framebuffer,
            .renderArea = {{0, 0}, extent},
            .clearValueCount = clear_mask != 0 ? attachment_count : 0u,
            .pClearValues = clear_mask != 0 ? clear_values.data() : nullptr,
        };
        if (impl.gpu_profiler) {
            ProfBeginPass(key, extent, layers, samples);
        }
        host->HostCmd().BeginRenderPass(begin, VK_SUBPASS_CONTENTS_INLINE);
    } catch (const vk::Exception& exception) {
        host->HostFailed("SetRenderTargets", fmt::format("framebuffer: {}", exception.what()));
        return false;
    }
    pass_open = true;
    pass_render_pass = render_pass;
    pass_color_attachments = render_pass_color_attachments;
    pass_samples = static_cast<VkSampleCountFlagBits>(key.samples == 0 ? 1 : key.samples);
    pass_read_only_depth = read_only_depth;
    pass_has_color = false;
    pass_has_depth = false;
    const u64 rt_frame = impl.stats.presents.load(std::memory_order_relaxed) + 1;
    for (u32 i = 0; i < attachment_count; ++i) {
        Storage& raw_storage = *attachments[i].storage;
        Storage& storage = raw_storage.scale_owner != nullptr ? *raw_storage.scale_owner
                                                              : raw_storage;
        if (storage.last_rt_frame != rt_frame) {
            const u64 delta = storage.last_rt_frame != 0 && rt_frame >= storage.last_rt_frame
                                  ? (rt_frame - storage.last_rt_frame)
                                  : ~u64{0};
            storage.consecutive_rt_frames = delta <= 4 ? (storage.consecutive_rt_frames + 1) : 1u;
            storage.last_rt_frame = rt_frame;
        }
        const bool is_depth = raw_storage.host.depth || raw_storage.host.stencil;
        if (is_depth) {
            pass_has_depth = !read_only_depth;
        } else {
            pass_has_color = true;
        }
    }
    ++counters.pass_begins;
    if (VideoCommon::Nvn::TimestampTraceEnabled()) {
        resources.TracePass(extent.width, extent.height);
    }
    framebuffer_extent = native_extent;
    host_extent = extent;
    framebuffer_layers = layers;
    if (targets_scaled) {
        ++impl.stats.rescale_passes;
    }
    if (Debug::Tracing()) {
        DebugOnPassBegin();
    }
    if (impl.debug_capture) [[unlikely]] {
        CaptureOnPassBegin();
    }
    dynamic_dirty |= DIRTY_VIEWPORT | DIRTY_SCISSOR;
    bound_pipeline = VK_NULL_HANDLE;
    bound_state.Reset();
    if (costsplit) {
        CostSplitOnPass();
    }
    return true;
}

void DrawContext::EndPass(BreakCause cause) {
    if (!host) {
        return;
    }
    if (!pass_open && pending_clears.Any()) {
        if (impl.device_lost.load(std::memory_order_acquire) || !BeginPass(false)) {
            pending_clears.Reset();
        }
    }
    render_target_epoch.OnPassEnd(cause == BreakCause::FeedbackCopy);
    if (!staged_vertex.empty() && !StagedVertexSurvives(cause, pass_open && pass_shader_writes,
                                                        pass_open && host->HostReportsPending(),
                                                        Debug::Get().try_stage_span)) {
        ClearStagedVertex();
    }
    if (pass_open) {
        GpuProf::Flight* const prof = ProfFlight();
        if (prof) {
            ProfCloseDraw(*prof);
        }
        host->HostPassEnding();
        host->HostCmd().EndRenderPass();
        if (prof) {
            ProfAfterEndPass(*prof);
        }
        const bool had_color = pass_has_color;
        const bool had_depth = pass_has_depth;
        const bool had_shader = pass_shader_writes;
        pass_open = false;
        pass_render_pass = VK_NULL_HANDLE;
        pass_color_attachments = 0;
        pass_samples = VK_SAMPLE_COUNT_1_BIT;
        pass_buffer_writes = false;
        draw_plan.images_resolved = false;
        pass_shader_writes = false;
        pass_has_color = false;
        pass_has_depth = false;
        if (Debug::Tracing()) {
            DebugOnPassEnd();
        }
        if (!probe_images.empty()) [[unlikely]] {
            ProbeFlushImages();
        }
        ++counters.pass_breaks;
        ++counters.break_causes[static_cast<size_t>(cause)];
        host->HostMarkPassWritten(had_color, had_depth, had_shader);
        if (pass_reads.AnyOrdered()) {
            host->HostMarkWritten();
        }
        pass_reads.Clear();
        bound_pipeline = VK_NULL_HANDLE;
        bound_state.Reset();
        host->HostPassEnded();
    }
    if (!diag_textures.empty()) {
        DiagFlushTextures();
    }
    if (impl.debug_capture || capture_pass || !capture_sampled.empty() ||
        !capture_buffers.empty()) [[unlikely]] {
        CaptureOnPassEnd(cause);
    }
    FlushInlineUpdates();
}

void DrawContext::FlushInlineUpdates() {
    ClearInlineUniformCopies();
    if (inline_updates.empty()) {
        return;
    }
    GpuProf::Flight* const prof = ProfFlight();
    const GpuProf::Scope prof_scope{
        prof, prof ? host->HostCmd() : vk::CommandBuffer{},
        prof ? GpuProf::Tag{.kind = GpuProf::Kind::Copy,
                            .count = static_cast<u32>(inline_updates.size()),
                            .hash_a = GpuProf::SUB_INLINE}
             : GpuProf::Tag{}};
    thread_local std::vector<BufferRef> targets;
    thread_local std::vector<BufferRef> copied;
    targets.assign(inline_updates.size(), BufferRef{});
    for (size_t i = 0; i < inline_updates.size(); ++i) {
        const InlineUpdate& update = inline_updates[i];
        if (!ResolveBuffer(update.address, update.size, true, targets[i])) {
            targets[i].buffer = VK_NULL_HANDLE;
        }
        targets[i].range = update.size;
    }
    const auto superseded_at = [&](size_t i) {
        const BufferRef& target = targets[i];
        return std::any_of(targets.begin() + static_cast<std::ptrdiff_t>(i) + 1, targets.end(),
                           [&](const BufferRef& later) {
                               return later.buffer == target.buffer &&
                                      later.offset <= target.offset &&
                                      target.offset + target.range <= later.offset + later.range;
                           });
    };
    if ((host->HostBarrierMerge() & BARRIER_MERGE_INLINE) != 0) {
        u64 resolved = 0;
        bool any_copy = false;
        for (size_t i = 0; i < targets.size(); ++i) {
            if (targets[i].buffer) {
                ++resolved;
                any_copy = any_copy || !superseded_at(i);
            }
        }
        if (!any_copy) {
            counters.inline_updates_superseded += resolved;
            ++counters.inline_flushes_without_copy;
            inline_updates.clear();
            return;
        }
    }
    if (host->HostReportsPending()) {
        for (size_t i = 0; i < targets.size(); ++i) {
            const BufferRef& target = targets[i];
            if (target.pool && !superseded_at(i) &&
                host->HostReportPending(*target.pool, target.pool_offset, target.range)) {
                host->HostResolveCounterBatch();
                break;
            }
        }
    }
    host->HostMarkWritten();
    host->HostFlushBarrier();
    const auto overlaps = [](const BufferRef& a, const BufferRef& b) {
        return a.buffer == b.buffer && a.offset < b.offset + b.range &&
               b.offset < a.offset + a.range;
    };
    copied.clear();
    for (size_t i = 0; i < inline_updates.size(); ++i) {
        const InlineUpdate& update = inline_updates[i];
        const BufferRef& target = targets[i];
        if (!target.buffer) {
            continue;
        }
        if (superseded_at(i)) {
            ++counters.inline_updates_superseded;
            continue;
        }
        if (std::ranges::any_of(copied, [&](const BufferRef& c) { return overlaps(c, target); })) {
            const VkMemoryBarrier barrier{
                .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                .pNext = nullptr,
                .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
            };
            host->HostCmd().PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT,
                                            VK_PIPELINE_STAGE_TRANSFER_BIT, 0, barrier);
            ++counters.inline_update_barriers;
            copied.clear();
        }
        const VkBufferCopy region{
            .srcOffset = update.buffer_offset,
            .dstOffset = target.offset,
            .size = update.size,
        };
        host->HostCmd().CopyBuffer(update.buffer, target.buffer, region);
        copied.push_back(target);
        if (target.pool) {
            if (usnap.Active()) {
                ++counters.uniform_snapshot_layers;
            }
            const u64 seq = host->HostFlight().seq;
            impl.NoteFlushedInlinePoolWrite(update.address, update.data, update.size, seq);
            impl.uniform_snapshots.NoteInlineWrite(update.address, update.data, update.size, seq);
            impl.noting_inline_pool_write = true;
            if (target.direct_imported) {
                host->HostNoteDirectPoolWrite(*target.pool, target.pool_offset, update.size);
            } else {
                host->HostNotePoolWrite(*target.pool, target.pool_offset, update.size);
            }
            impl.noting_inline_pool_write = false;
            impl.uniform_snapshots.EndInlineWrite();
        }
    }
    inline_updates.clear();
    host->HostMarkTransferWritten();
}

void DrawContext::OnPoolWrite(const Pool& pool, u64 offset, u64 size) {
    InvalidateInlineUniformCopies(pool, offset, size);
    if (size != 0) {
        NoteGpuWrite(pool.address + offset, size);
    }
    if (staged_vertex.empty() || size == 0) {
        return;
    }
    if (pass_open && pass_shader_writes) {
        ClearStagedVertex();
        return;
    }
    const u64 begin = pool.address + offset;
    if (!staged_pages.MayOverlap(begin, size)) {
        return;
    }
    const u64 end = begin + size;
    const size_t before = staged_vertex.size();
    boost::unordered::erase_if(staged_vertex, [&](const auto& entry) {
        const StagedRange& staged = entry.second;
        return staged.source_address < end && begin < staged.source_address + staged.size;
    });
    if (staged_vertex.size() != before) {
        stage_covered_end = nullptr;
    }
}

bool DrawContext::StagedMirrorCurrent(const StagedRange& staged, Pool& pool, u64 offset, u64 size) {
    const PoolMirror* const mirror = pool.vram_mirror.get();
    return mirror && staged.buffer == *mirror->buffer && impl.MirrorCurrent(pool, offset, size);
}

void DrawContext::StageVertexRanges() {
    const Debug::Config& debug = Debug::Get();
    if (!debug.vertex_stage || pass_shader_writes) {
        return;
    }
    const std::span<const u64> ahead = host->HostRecordsAhead();
    if (debug.try_stage_span && stage_covered_end != nullptr &&
        ahead.data() >= stage_covered_begin && ahead.data() < stage_covered_end) {
        return;
    }
    const IndexStageFilter indices{.enabled = debug.index_stage,
                                   .uint8_indices = impl.device.IsExtIndexTypeUint8Supported()};
    if (debug.try_stage_span) {
        ScanPassVertexRanges(ahead, std::span<const VC::BufferRange>{vertex_buffers},
                             VERTEX_STAGE_LIMITS, indices,
                             SpanWindow{[](VC::Op op) { return OpKeepsPass(op); }}, stage_scan);
        stage_covered_begin = ahead.data();
        stage_covered_end = stage_scan.end;
    } else {
        ScanPassVertexRanges(
            ahead, std::span<const VC::BufferRange>{vertex_buffers}, VERTEX_STAGE_LIMITS, indices,
            [](VC::Op op) { return op != VC::Op::SetRenderTargets && OpKeepsPass(op); },
            stage_scan);
    }
    const bool diag = impl.vtxcov_diag;
    if (diag) {
        VtxCovNoteScan(ahead);
    }
    const auto outcome = [&](const VC::BufferRange& range, VtxCov reason) {
        if (diag) {
            stage_outcomes.insert_or_assign(range.address, StageOutcome{reason, range.size});
        }
    };
    const bool copy_worth = stage_scan.draws >= VERTEX_STAGE_LIMITS.min_draws;
    if (!copy_worth && !impl.vtx_mirror) {
        if (diag) {
            for (const VC::BufferRange& range : stage_scan.ranges) {
                outcome(range, VtxCov::FewDraws);
            }
        }
        return;
    }
    const u64 mirror_copy_bound =
        (impl.vtxcov & VTXCOV_BOUND) != 0 ? VTXCOV_COPY_BYTES : VTX_MIRROR_COPY_BYTES;
    stage_sources.clear();
    u64 mirror_copy_bytes = 0;
    u64 reused = 0;
    u64 reused_bytes = 0;
    for (const VC::BufferRange& range : stage_scan.ranges) {
        Pool* pool = nullptr;
        u64 offset = 0;
        if (!impl.ResolveBuffer(range.address, range.size, pool, offset)) {
            continue;
        }
        if (pool->pending.load(std::memory_order_acquire) ||
            pool->backing != Pool::Backing::Imported) {
            outcome(range,
                    pool->backing != Pool::Backing::Imported ? VtxCov::Device : VtxCov::Pending);
            continue;
        }
        const bool shadowed = HasOverlappingShadow(*pool, offset, offset + range.size);
        if (const auto it = staged_vertex.find(range.address); it != staged_vertex.end()) {
            const StagedRange& staged = it->second;
            if (!shadowed && staged.size >= range.size && staged.Matches(*pool, offset) &&
                (!staged.mirror || StagedMirrorCurrent(staged, *pool, offset, range.size))) {
                ++reused;
                reused_bytes += range.size;
                outcome(range, staged.mirror ? VtxCov::Mirror : VtxCov::Staged);
                continue;
            }
            staged_vertex.erase(it);
        }
        if (shadowed) {
            outcome(range, VtxCov::Shadowed);
            continue;
        }
        if (!pool->vram_mirror && impl.vtx_mirror) {
            impl.VramMirror(*pool, true, false);
        }
        PoolMirror* const mirror = pool->vram_mirror.get();
        if (mirror != nullptr && (impl.vtx_mirror || mirror->storage)) {
            if (impl.vtx_mirror && mirror_copy_bytes >= mirror_copy_bound) {
                impl.stats.vram_vertex_budget_skips.fetch_add(1, std::memory_order_relaxed);
                outcome(range, VtxCov::CopyBound);
                continue;
            }
            mirror_runs.clear();
            impl.MirrorTakeStale(*pool, offset, range.size, mirror_runs);
            for (const auto& [begin, end] : mirror_runs) {
                mirror_copies.push_back({pool, begin, end});
                mirror_copy_bytes += end - begin;
            }
            staged_pages.Note(pool->address + offset, range.size);
            staged_vertex.insert_or_assign(range.address,
                                           StagedRange{.size = range.size,
                                                       .buffer = *mirror->buffer,
                                                       .offset = offset,
                                                       .pool_serial = pool->serial,
                                                       .source_address = pool->address + offset,
                                                       .mirror = true});
            impl.stats.vram_bindings.fetch_add(1, std::memory_order_relaxed);
            impl.stats.vram_vertex_ranges.fetch_add(1, std::memory_order_relaxed);
            outcome(range, VtxCov::Mirror);
            continue;
        }
        if (!copy_worth) {
            outcome(range, diag ? impl.ReadOnlyMirrorMiss(*pool) : VtxCov::Other);
            continue;
        }
        outcome(range, VtxCov::Staged);
        stage_sources.push_back({.pool = std::bit_cast<u64>(pool),
                                 .offset = offset,
                                 .size = range.size,
                                 .address = range.address});
    }
    counters.vertex_stage_reused_ranges += reused;
    counters.vertex_stage_reused_bytes += reused_bytes;
    RecordMirrorCopies(true);
    if (stage_sources.empty()) {
        return;
    }
    CoalesceVertexStageSources(stage_sources, VERTEX_STAGE_LIMITS, stage_spans);
    stage_copies.clear();
    stage_span_dst.clear();
    u64 bytes = 0;
    for (const VertexStageSpan& span : stage_spans) {
        VkBuffer buffer{};
        u64 staged_offset = 0;
        if (!AllocShadow(span.end - span.begin, span.begin, buffer, staged_offset)) {
            break;
        }
        Pool* const source = std::bit_cast<Pool*>(span.pool);
        impl.NoteUse(*source, host->HostFlight().seq);
        stage_copies.push_back({source, buffer,
                                VkBufferCopy{.srcOffset = span.begin,
                                             .dstOffset = staged_offset,
                                             .size = span.end - span.begin}});
        stage_span_dst.push_back({buffer, staged_offset});
        bytes += span.end - span.begin;
    }
    if (diag) {
        for (const VertexStageSource& source : stage_sources) {
            if (source.span >= stage_span_dst.size()) {
                outcome({source.address, source.size}, VtxCov::NoDeviceMemory);
            }
        }
    }
    if (stage_copies.empty()) {
        return;
    }
    u64 ranges = 0;
    for (const VertexStageSource& source : stage_sources) {
        if (source.span >= stage_span_dst.size()) {
            continue;
        }
        const StagedSpan& span = stage_span_dst[source.span];
        const Pool& pool = *std::bit_cast<const Pool*>(source.pool);
        staged_pages.Note(pool.address + source.offset, source.size);
        staged_vertex.insert_or_assign(
            source.address,
            StagedRange{.size = source.size,
                        .buffer = span.buffer,
                        .offset = span.offset + (source.offset - stage_spans[source.span].begin),
                        .pool_serial = pool.serial,
                        .source_address = pool.address + source.offset});
        ++ranges;
    }
    GpuProf::Flight* const prof = ProfFlight();
    const GpuProf::Scope prof_scope{
        prof, prof ? host->HostCmd() : vk::CommandBuffer{},
        prof ? GpuProf::Tag{.kind = GpuProf::Kind::Copy,
                            .count = static_cast<u32>((std::min<u64>)(bytes, ~u32{0})),
                            .hash_a = GpuProf::SUB_VERTEX}
             : GpuProf::Tag{}};
    vk::CommandBuffer cmd = host->HostCmd();
    VertexStageGpu* const gpu = impl.VertexStage();
    stage_runs.clear();
    stage_tasks.clear();
    for (size_t i = 0; i < stage_copies.size();) {
        const StageCopy& first = stage_copies[i];
        size_t end = i;
        u64 high = 0;
        for (; end < stage_copies.size() && stage_copies[end].source == first.source &&
               stage_copies[end].destination == first.destination;
             ++end) {
            const VkBufferCopy& region = stage_copies[end].region;
            high = (std::max)(high, region.srcOffset + region.size);
        }
        StageRun run{.begin = i,
                     .end = end,
                     .shader = false,
                     .window_base = 0,
                     .window_range = 0,
                     .first_task = 0,
                     .task_count = 0};
        if (gpu) {
            const u64 alignment = gpu->SourceAlignment();
            const u64 base = first.region.srcOffset / alignment * alignment;
            const u64 top = (high + 15) / 16 * 16;
            if (top <= first.source->size && top - base <= gpu->MaxSourceRange()) {
                run.shader = true;
                run.window_base = base;
                run.window_range = top - base;
                run.first_task = static_cast<u32>(stage_tasks.size());
                for (size_t k = i; k < end; ++k) {
                    const VkBufferCopy& region = stage_copies[k].region;
                    AppendVertexStageTasks(region.srcOffset - base, region.dstOffset, region.size,
                                           stage_tasks);
                }
                run.task_count = static_cast<u32>(stage_tasks.size()) - run.first_task;
            }
        }
        stage_runs.push_back(run);
        i = end;
    }
    BufferRef table{};
    if (!stage_tasks.empty()) {
        u8* pointer = nullptr;
        table = AllocArena(stage_tasks.size() * sizeof(VertexStageTask), 256, &pointer);
        std::memcpy(pointer, stage_tasks.data(), table.range);
    }
    VkPipelineStageFlags src_stages = 0;
    VkAccessFlags src_access = 0;
    for (const StageRun& run : stage_runs) {
        const StageCopy& first = stage_copies[run.begin];
        if (run.shader) {
            gpu->Copy(cmd, first.source->Handle(), run.window_base, run.window_range,
                      first.destination, table.buffer, table.offset, table.range, run.first_task,
                      run.task_count);
            src_stages |= VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
            src_access |= VK_ACCESS_SHADER_WRITE_BIT;
            continue;
        }
        stage_regions.clear();
        for (size_t k = run.begin; k < run.end; ++k) {
            stage_regions.push_back(stage_copies[k].region);
        }
        cmd.CopyBuffer(first.source->Handle(), first.destination, stage_regions);
        src_stages |= VK_PIPELINE_STAGE_TRANSFER_BIT;
        src_access |= VK_ACCESS_TRANSFER_WRITE_BIT;
    }
    const VkMemoryBarrier barrier{
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .pNext = nullptr,
        .srcAccessMask = src_access,
        .dstAccessMask = VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_INDEX_READ_BIT,
    };
    cmd.PipelineBarrier(src_stages, VK_PIPELINE_STAGE_VERTEX_INPUT_BIT, 0, barrier);
    ++counters.vertex_stage_passes;
    counters.vertex_stage_ranges += ranges;
    counters.vertex_stage_regions += stage_copies.size();
    counters.vertex_stage_bytes += bytes;
}

void DrawContext::VtxCovNoteScan(std::span<const u64> ahead) {
    stage_outcomes.clear();
    stage_unscanned = VtxCov::NotScanned;
    if (stage_scan.capped) {
        stage_unscanned = VtxCov::TotalCap;
        return;
    }
    const u64* const end = stage_scan.end;
    if (end == nullptr || end < ahead.data() || end > ahead.data() + ahead.size()) {
        return;
    }
    VC::RecordReader reader{end, static_cast<size_t>(ahead.data() + ahead.size() - end)};
    const VC::RecordHeader* const header = reader.Next();
    if (header == nullptr) {
        stage_unscanned = VtxCov::NotScannedEnd;
        return;
    }
    switch (VC::RecordOp(header)) {
    case VC::Op::SetRenderTargets:
        stage_unscanned = VtxCov::NotScannedTargets;
        break;
    case VC::Op::CallList:
        stage_unscanned = VtxCov::NotScannedCall;
        break;
    default:
        break;
    }
}

VtxCov DrawContext::VtxCovServeOrMiss(BufferRef& ref, u64 address, u64 size, bool indirect_index,
                                      const DrawPlan& plan, VtxCov found) {
    Pool& pool = *ref.pool;
    const u32 bind_switch = pass_shader_writes ? VTXCOV_SHADER_WRITES : VTXCOV_INPASS;
    if ((impl.vtxcov & bind_switch) != 0 && size <= VTXCOV_BIND_MAX_BYTES &&
        !pool.pending.load(std::memory_order_acquire)) {
        PoolMirror* const mirror = impl.VramMirror(pool, true, false);
        if (mirror != nullptr) {
            if (!mirror->storage && plan.raw_global_writes) {
                return VtxCov::RawWrites;
            }
            if (impl.MirrorCurrent(pool, ref.pool_offset, size)) {
                if (mirror->prefetch && !mirror->storage) {
                    mirror->MarkWanted(pool.size, ref.pool_offset, size, true);
                }
                ref.buffer = *mirror->buffer;
                ref.offset = ref.pool_offset;
                impl.stats.vram_bindings.fetch_add(1, std::memory_order_relaxed);
                return VtxCov::MirrorBind;
            }
            impl.MirrorMarkPrefetch(pool, ref.pool_offset, size);
            return VtxCov::MirrorStale;
        }
    }
    if (!impl.vtxcov_diag) {
        return VtxCov::Other;
    }
    if (!Debug::Get().vertex_stage) {
        return VtxCov::StageOff;
    }
    if (pass_shader_writes) {
        return VtxCov::ShaderWrites;
    }
    if (found == VtxCov::SizeShort || found == VtxCov::MirrorStale) {
        return found;
    }
    if (indirect_index) {
        return VtxCov::IndexIndirect;
    }
    if (size > VERTEX_STAGE_LIMITS.max_range_bytes) {
        return VtxCov::TooLarge;
    }
    const auto it = stage_outcomes.find(address);
    if (it == stage_outcomes.end()) {
        return stage_unscanned;
    }
    if (it->second.size < size) {
        return VtxCov::SizeShort;
    }
    return VtxCovServed(it->second.reason) ? VtxCov::Dropped : it->second.reason;
}

VkRect2D DrawContext::ClearRect() const {
    VkRect2D rect{{0, 0}, framebuffer_extent};
    if (scissors_set & 1) {
        const VC::ScissorRect& s = scissors[0];
        const s32 x0 = std::clamp(s.x, 0, static_cast<s32>(framebuffer_extent.width));
        const s32 y0 = std::clamp(s.y, 0, static_cast<s32>(framebuffer_extent.height));
        const s32 x1 = std::clamp(s.x + s.width, x0, static_cast<s32>(framebuffer_extent.width));
        const s32 y1 = std::clamp(s.y + s.height, y0, static_cast<s32>(framebuffer_extent.height));
        rect = {{x0, y0}, {static_cast<u32>(x1 - x0), static_cast<u32>(y1 - y0)}};
    }
    return HostRect(rect);
}

VkRect2D DrawContext::HostRect(VkRect2D guest) const {
    const Rescale::Factor factor = PassFactor();
    if (!factor.Active()) {
        return guest;
    }
    const Rescale::Rect scaled = Rescale::ScaleRect(
        factor, {guest.offset.x, guest.offset.y, guest.extent.width, guest.extent.height});
    const s32 x0 = std::clamp(scaled.x, 0, static_cast<s32>(host_extent.width));
    const s32 y0 = std::clamp(scaled.y, 0, static_cast<s32>(host_extent.height));
    const s32 x1 = std::clamp(scaled.x + static_cast<s32>(scaled.width), x0,
                              static_cast<s32>(host_extent.width));
    const s32 y1 = std::clamp(scaled.y + static_cast<s32>(scaled.height), y0,
                              static_cast<s32>(host_extent.height));
    return {{x0, y0}, {static_cast<u32>(x1 - x0), static_cast<u32>(y1 - y0)}};
}

bool DrawContext::TargetNativeExtent(VkExtent2D& out) const {
    VkExtent2D extent{~0u, ~0u};
    bool any = false;
    const auto accumulate = [&](const TargetBinding& target) {
        if (!target.texture) {
            return true;
        }
        const Texture* const guest_tex = target.native ? target.native.get() : target.texture.get();
        if (!guest_tex->storage || guest_tex->storage->image_failed) {
            return false;
        }
        const Storage& guest = *guest_tex->storage;
        const u32 level = target.ref.texture.level;
        if (level >= guest.levels) {
            return false;
        }
        extent.width = (std::min)(extent.width, Mip(guest.extent.width, level));
        extent.height = (std::min)(extent.height, Mip(guest.extent.height, level));
        any = true;
        return true;
    };
    for (u32 slot = 0; slot < color_target_count; ++slot) {
        if (!accumulate(color_targets[slot])) {
            return false;
        }
    }
    if (!accumulate(depth_target)) {
        return false;
    }
    if (!any) {
        return false;
    }
    out = extent;
    return true;
}

bool DrawContext::ScissorCoversFullTarget(VkExtent2D native_extent) const {
    if (native_extent.width == 0 || native_extent.height == 0) {
        return false;
    }
    if ((scissors_set & 1) == 0) {
        return true;
    }
    const VC::ScissorRect& s = scissors[0];
    return s.x <= 0 && s.y <= 0 && s.width > 0 && s.height > 0 &&
           s64{s.x} + s64{s.width} >= static_cast<s64>(native_extent.width) &&
           s64{s.y} + s64{s.height} >= static_cast<s64>(native_extent.height);
}

void DrawContext::FlushPendingClears(BreakCause cause) {
    if (pass_open || !pending_clears.Any()) {
        return;
    }
    if (BeginPass(false)) {
        EndPass(cause);
    } else {
        pending_clears.Reset();
    }
}

void DrawContext::ClearColor(const VC::ClearColorPayload& p) {
    if (!host->HostBeginRenderCondition()) {
        return;
    }
    const auto finish = [&] { host->HostEndRenderCondition(); };
    if (p.index < 0 || static_cast<u32>(p.index) >= color_target_count ||
        !color_targets[p.index].texture) {
        host->HostFailed("ClearColor", fmt::format("no render target in slot {}", p.index));
        return finish();
    }
    if ((p.mask & 0xF) == 0) {
        return finish();
    }
    if (!pass_open && !host->HostConditional() && (p.mask & 0xF) == 0xF && TargetsUsable()) {
        VkExtent2D native_extent{};
        if (TargetNativeExtent(native_extent) && ScissorCoversFullTarget(native_extent)) {
            if (Storage* const st = CanonicalTargetStorage(color_targets[p.index].texture,
                                                           color_targets[p.index].native)) {
                st->last_full_clear_frame =
                    impl.stats.presents.load(std::memory_order_relaxed) + 1;
            }
            pending_clears.color_mask |= static_cast<u8>(1u << p.index);
            std::memcpy(pending_clears.color[p.index].uint32, p.color, sizeof(p.color));
            return finish();
        }
    }
    {
        const bool suspended = host->HostSuspendCondition();
        const bool ready = TargetsUsable() && BeginPass();
        if (suspended) {
            host->HostResumeCondition();
        }
        if (!ready) {
            ++counters.draws_skipped;
            return finish();
        }
    }
    u32 attachment = 0;
    for (s32 i = 0; i < p.index; ++i) {
        attachment += color_targets[i].texture ? 1 : 0;
    }
    const VkRect2D rect = ClearRect();
    if (rect.extent.width == 0 || rect.extent.height == 0) {
        return finish();
    }
    if ((p.mask & 0xF) != 0xF) {
        const bool gated = host->HostSuspendCondition();
        if (!MaskedColorClear(p, rect, gated)) {
            host->HostUnsupported("ClearColor", "masked clear failed");
            if (gated) {
                host->HostResumeCondition();
            }
        }
        return finish();
    }
    VkClearAttachment clear{};
    clear.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    clear.colorAttachment = attachment;
    std::memcpy(clear.clearValue.color.uint32, p.color, sizeof(p.color));
    const VkClearRect clear_rect{
        .rect = rect,
        .baseArrayLayer = 0,
        .layerCount = framebuffer_layers,
    };
    host->HostCmd().ClearAttachments(std::span{&clear, 1}, std::span{&clear_rect, 1});
    if (rect.offset.x == 0 && rect.offset.y == 0 && rect.extent.width == host_extent.width &&
        rect.extent.height == host_extent.height) {
        if (Storage* const st = CanonicalTargetStorage(color_targets[p.index].texture,
                                                       color_targets[p.index].native)) {
            st->last_full_clear_frame = impl.stats.presents.load(std::memory_order_relaxed) + 1;
        }
    }
    finish();
}

void DrawContext::ClearDepthStencil(const VC::ClearDepthStencilPayload& p) {
    if (p.depth_mask && depth_target.texture) {
        impl.camera_motion.NoteClear(depth_target.texture->serial);
    }
    if (!host->HostBeginRenderCondition()) {
        return;
    }
    const auto finish = [&] { host->HostEndRenderCondition(); };
    if (!depth_target.texture) {
        host->HostFailed("ClearDepthStencil", "no depth target");
        return finish();
    }
    const Storage* st = depth_target.texture->storage.get();
    const u32 stencil_bits = static_cast<u32>(p.stencil_mask) & 0xFF;
    if (!pass_open && !host->HostConditional() && st != nullptr && !st->image_failed &&
        TargetsUsable() && !(stencil_bits != 0 && stencil_bits != 0xFF && st->host.stencil)) {
        VkExtent2D native_extent{};
        if (TargetNativeExtent(native_extent) && ScissorCoversFullTarget(native_extent)) {
            if ((p.depth_mask && st->host.depth) || (stencil_bits == 0xFF && st->host.stencil)) {
                if (Storage* const canon =
                        CanonicalTargetStorage(depth_target.texture, depth_target.native)) {
                    canon->last_full_clear_frame =
                        impl.stats.presents.load(std::memory_order_relaxed) + 1;
                }
            }
            if (p.depth_mask && st->host.depth) {
                pending_clears.clear_depth = true;
                pending_clears.depth = p.depth;
            }
            if (stencil_bits == 0xFF && st->host.stencil) {
                pending_clears.clear_stencil = true;
                pending_clears.stencil = static_cast<u32>(p.stencil) & 0xFF;
            }
            return finish();
        }
    }
    {
        const bool suspended = host->HostSuspendCondition();
        const bool ready = TargetsUsable() && BeginPass();
        if (suspended) {
            host->HostResumeCondition();
        }
        if (!ready) {
            ++counters.draws_skipped;
            return finish();
        }
    }
    const Storage& storage = *depth_target.texture->storage;
    VkImageAspectFlags aspects = 0;
    if (p.depth_mask && storage.host.depth) {
        aspects |= VK_IMAGE_ASPECT_DEPTH_BIT;
    }
    if (stencil_bits == 0xFF && storage.host.stencil) {
        aspects |= VK_IMAGE_ASPECT_STENCIL_BIT;
    }
    const VkRect2D rect = ClearRect();
    if (rect.extent.width == 0 || rect.extent.height == 0) {
        return finish();
    }
    if (aspects != 0) {
        VkClearAttachment clear{};
        clear.aspectMask = aspects;
        clear.clearValue.depthStencil = {p.depth, static_cast<u32>(p.stencil) & 0xFF};
        const VkClearRect clear_rect{
            .rect = rect,
            .baseArrayLayer = 0,
            .layerCount = framebuffer_layers,
        };
        host->HostCmd().ClearAttachments(std::span{&clear, 1}, std::span{&clear_rect, 1});
        if (rect.offset.x == 0 && rect.offset.y == 0 && rect.extent.width == host_extent.width &&
            rect.extent.height == host_extent.height) {
            if (Storage* const canon =
                    CanonicalTargetStorage(depth_target.texture, depth_target.native)) {
                canon->last_full_clear_frame =
                    impl.stats.presents.load(std::memory_order_relaxed) + 1;
            }
        }
    }
    if (stencil_bits != 0 && stencil_bits != 0xFF && storage.host.stencil) {
        const bool gated = host->HostSuspendCondition();
        if (!MaskedStencilClear(p, rect, gated)) {
            host->HostUnsupported("ClearDepthStencil", "partial stencil mask clear failed");
            if (gated) {
                host->HostResumeCondition();
            }
        }
    }
    finish();
}


RenderPassKey DrawContext::MakePassKey() const {
    if (pass_key_valid) {
        return cached_pass_key;
    }
    RenderPassKey key{};
    const Device& device = impl.device;
    for (u32 slot = 0; slot < color_target_count; ++slot) {
        if (color_targets[slot].texture) {
            const auto& target = color_targets[slot];
            key.color[slot] = static_cast<s32>(FormatOf(device, *target.texture, target.ref).format);
            key.samples = static_cast<u32>(color_targets[slot].texture->storage->samples);
        }
    }
    if (depth_target.texture) {
        key.depth = static_cast<s32>(FormatOf(device, *depth_target.texture, depth_target.ref).format);
        key.samples = static_cast<u32>(depth_target.texture->storage->samples);
    }
    cached_pass_key = key;
    pass_key_valid = true;
    return key;
}

std::optional<RenderPassKey> DrawContext::LookaheadPassKey(const VC::RecordHeader* header) const {
    if (header->size < sizeof(*header) + sizeof(VC::SetRenderTargetsPayload)) {
        return std::nullopt;
    }
    const auto* p = VC::RecordPayload<VC::SetRenderTargetsPayload>(header);
    if (p->color_count > MAX_COLOR_TARGETS || p->has_depth > 1) {
        return std::nullopt;
    }
    const u32 total = p->color_count + p->has_depth;
    const auto refs = Array<VC::SetRenderTargetsPayload, VC::RenderTargetRef>(header, p, total);
    if (refs.size() != total) {
        return std::nullopt;
    }
    RenderPassKey key{};
    for (u32 slot = 0; slot < total; ++slot) {
        const auto& ref = refs[slot];
        if (ref.texture.serial == 0) {
            continue;
        }
        const auto it = impl.textures.find(ref.texture.serial);
        if (it == impl.textures.end() || !it->second->storage) {
            return std::nullopt;
        }
        const Texture& texture = *it->second;
        const Storage& storage = *texture.storage;
        if (storage.image_failed ||
            IsBlockView(storage.desc.format, RenderTargetFormat(texture, ref))) {
            return std::nullopt;
        }
        const bool depth = slot == p->color_count;
        const auto format = FormatOf(impl.device, texture, ref);
        if (!format.attachable || format.depth_or_stencil != depth) {
            return std::nullopt;
        }
        (depth ? key.depth : key.color[slot]) = static_cast<s32>(format.format);
        key.samples = static_cast<u32>(storage.samples);
    }
    return key;
}

bool DrawContext::QueriesValidFor(const GraphicsPipeline& candidate,
                                  const std::array<u64, BIND_STAGES>& cached_gen,
                                  u64 cached_sub_seq, u64 cached_tex_epoch) const noexcept {
    if (candidate.queries.empty()) {
        return true;
    }
    if (!candidate.queries_handle_bank_only || submission == nullptr ||
        cached_sub_seq != submission->seq || cached_tex_epoch != impl.texture_change_epoch) {
        return false;
    }
    u32 mask = candidate.query_stage_mask;
    while (mask != 0) {
        const u32 stage = static_cast<u32>(std::countr_zero(mask));
        mask &= mask - 1;
        if (cached_gen[stage] != handle_gen[stage]) {
            return false;
        }
    }
    return true;
}

void DrawContext::ResetPipelineCache(u64 generation) {
    pipeline.reset();
    for (auto& set : pipeline_memo) {
        set.used.fill(0);
        for (auto& memo : set.entries) {
            memo.pipeline.reset();
        }
    }
    query_cache = {};
    pipeline_dirty = true;
    bound_pipeline = VK_NULL_HANDLE;
    bound_state.Reset();
    last_kept = nullptr;
    compute_memo = {};
    last_compute_kept = nullptr;
    impl.movie_network.Reset();
    shader_generation = generation;
}

std::shared_ptr<GraphicsPipeline> DrawContext::ResolvePipeline(u32 mode, u32 element_count,
    bool& awaiting_async, const PipelineLookahead* lookahead) {
    const Common::FrameStats::Scope timing{Common::FrameStats::Cause::DrawPipeline};
    const u64 generation = resources.Cache().ShaderGeneration();
    if (!lookahead && shader_generation != generation) {
        ResetPipelineCache(generation);
    }
    const DrawOracle oracle{*this, {}, lookahead ? TextureSource::BindingsOnly : TextureSource::Live};
    const u64 sub_seq = submission != nullptr ? submission->seq : ~u64{0};
    const u64 tex_epoch = impl.texture_change_epoch;
    const auto queries_ok = [&](const GraphicsPipeline& candidate,
                                std::array<u64, BIND_STAGES>& cached_gen, u64& cached_sub_seq,
                                u64& cached_tex_epoch) {
        if (QueriesValidFor(candidate, cached_gen, cached_sub_seq, cached_tex_epoch)) {
            return true;
        }
        if (!MatchesTextures(candidate, oracle)) {
            return false;
        }
        if (!lookahead) {
            cached_gen = handle_gen;
            cached_sub_seq = sub_seq;
            cached_tex_epoch = tex_epoch;
        }
        return true;
    };
    if (!lookahead && !pipeline_dirty && pipeline && mode == last_mode &&
        queries_ok(*pipeline, query_cache.handle_gen, query_cache.sub_seq,
                   query_cache.tex_epoch)) {
        ++counters.pipeline_state_reuses;
        return pipeline;
    }
    const bool mesh = mode == MESH_DRAW_MODE;
    const bool patches = mode == PATCHES;
    if (patches && (!impl.device.IsTessellationSupported() || fixed.patch_vertices == 0 ||
                    fixed.patch_vertices > impl.device.GetMaxTessellationPatchSize())) {
        if (!lookahead) {
            host->HostUnsupported("Draw", "device lacks tessellation or patch size is out of range");
        }
        return nullptr;
    }
    constexpr u32 VERTEX_STAGE_MASK = 0x7;
    constexpr u32 TESS_STAGE_MASK = 1u << STAGE_TESS_CONTROL | 1u << STAGE_TESS_EVAL;
    constexpr u32 MESH_STAGE_MASK = 1u << STAGE_TASK | 1u << STAGE_MESH | 1u << 1;
    const u32 stage_mask = mesh ? MESH_STAGE_MASK
                                : VERTEX_STAGE_MASK | (patches ? TESS_STAGE_MASK : 0);
    GraphicsFixedState input = fixed;
    input.topology = mesh ? 0 : mode;
    if (!patches) {
        input.patch_vertices = 0;
    }
    if (mesh) {
        input.primitive_restart = 0;
        input.restart_index = 0;
        input.attributes.fill(0);
        input.stream_stride.fill(0);
        input.stream_divisor.fill(0);
        input.vertex_types.fill(0);
    }
    input.depth_mode = DepthMode();
    if (lookahead) {
        input.window_origin = impl.device_window_origin.load(std::memory_order_relaxed);
    }
    const RenderPassKey targets = lookahead ? lookahead->targets : MakePassKey();
    std::array<u64, GRAPHICS_STAGE_COUNT> programs;
    for (u32 stage = 0; stage < GRAPHICS_STAGE_COUNT; ++stage) {
        programs[stage] = ((stage_mask >> stage) & 1) != 0 ? stages[stage].program_serial : 0;
    }
    PipelineSet* memo_set = nullptr;
    size_t victim = 0;
    u64 memo_hash = 0;
    GraphicsFixedState memo_state;
    if (!lookahead) {
        memo_state = input;
        MakeKeyState(memo_state, resources.Cache().VertexInput(),
                     impl.device.MustEmulateScaledFormats());
        memo_hash =
            Common::CityHash64(reinterpret_cast<const char*>(&memo_state), sizeof(memo_state));
        memo_hash = Common::CityHash64WithSeed(reinterpret_cast<const char*>(programs.data()),
                                               sizeof(programs), memo_hash);
        memo_hash = Common::CityHash64WithSeed(reinterpret_cast<const char*>(&targets),
                                               sizeof(targets), memo_hash);
        memo_set = &pipeline_memo[static_cast<size_t>(memo_hash) & (pipeline_memo.size() - 1)];
        for (size_t i = 0; i < PipelineSet::Ways; ++i) {
            if (memo_set->used[i] < memo_set->used[victim]) {
                victim = i;
            }
            if (memo_set->tags[i] != memo_hash) {
                continue;
            }
            PipelineMemo& memo = memo_set->entries[i];
            if (!memo.pipeline || memo.programs != programs || memo.targets != targets ||
                std::memcmp(&memo.state, &memo_state, sizeof(memo_state)) != 0) {
                continue;
            }
            if (!queries_ok(*memo.pipeline, memo.query_handle_gen, memo.query_sub_seq,
                            memo.query_tex_epoch)) {
                victim = i;
                break;
            }
            memo_set->used[i] = ++memo_clock;
            pipeline = memo.pipeline;
            last_mode = mode;
            pipeline_dirty = false;
            query_cache = {memo.query_sub_seq, memo.query_tex_epoch, memo.query_handle_gen};
            return pipeline;
        }
    }
    GraphicsRequest request;
    bool memoizable = true;
    for (u32 stage = 0; stage < GRAPHICS_STAGE_COUNT; ++stage) {
        const u64 serial = programs[stage];
        if (serial == 0) {
            continue;
        }
        const auto hash_it = resources.program_hashes.find(serial);
        const auto program_it = impl.programs.find(serial);
        if (hash_it == resources.program_hashes.end() || program_it == impl.programs.end()) {
            memoizable = false;
            continue;
        }
        const u64 hash = hash_it->second[stage];
        if (hash == 0) {
            continue;
        }
        request.stages[stage] = {hash, &program_it->second->control[stage],
                                 &program_it->second->code[stage]};
    }
    if (mesh ? request.stages[STAGE_MESH].hash == 0 : request.stages[0].hash == 0) {
        if (!lookahead) {
            host->HostUnsupported(mesh ? "DrawMeshTasks" : "Draw",
                                  mesh ? "no mesh program bound" : "no vertex program bound");
        }
        return nullptr;
    }
    if (patches && (!request.stages[STAGE_TESS_CONTROL].hash ||
                    !request.stages[STAGE_TESS_EVAL].hash)) {
        if (!lookahead) {
            host->HostUnsupported("Draw", "patches require tessellation control and evaluation");
        }
        return nullptr;
    }
    request.state = input;
    const bool has_geometry = request.stages[2].hash != 0;
    if (mesh || (mode != 0 && !has_geometry)) {
        request.state.point_size_bits = 0;
    }
    if (VC::ColorState::AlphaFunc(fixed.color) == VC::STATE_ALPHA_FUNC_ALWAYS) {
        request.state.alpha_ref_bits = 0;
    }
    if (request.stages[1].hash == 0) {
        request.state.alpha_ref_bits = 0;
    }
    request.targets = targets;
    std::optional<GuestRenderPassKey> guest_targets;
    if (!lookahead && resources.Cache().RecordsPortableDiscovery()) {
        auto& guest = guest_targets.emplace();
        for (u32 slot = 0; slot < color_target_count; ++slot) {
            const auto& target = color_targets[slot];
            if (target.texture) {
                guest.color[slot] = RenderTargetFormat(*target.texture, target.ref);
            }
        }
        if (depth_target.texture) {
            guest.depth = RenderTargetFormat(*depth_target.texture, depth_target.ref);
        }
        guest.samples = targets.samples;
        request.guest_targets = &guest;
    }
    request.oracle = &oracle;
    request.inputs = &oracle;
    if (lookahead) {
        resources.Cache().PrefetchGraphics(request, lookahead->skip_key);
        return nullptr;
    }
    bool targets_per_frame = false;
    {
        bool has_target = false;
        const u64 rt_frame = impl.stats.presents.load(std::memory_order_relaxed) + 1;
        const auto check_target = [&](const TargetBinding& target) {
            Storage* const st = CanonicalTargetStorage(target.texture, target.native);
            if (!st) {
                return true;
            }
            has_target = true;
            if (st->last_rt_frame == 0 || rt_frame < st->last_rt_frame ||
                (rt_frame - st->last_rt_frame) > 4) {
                return false;
            }
            const bool cleared_this_frame = st->last_full_clear_frame == rt_frame;
            const u32 min_consecutive = cleared_this_frame ? 4u : 8u;
            return st->consecutive_rt_frames >= min_consecutive;
        };
        bool all_ok = check_target(depth_target);
        for (u32 i = 0; i < color_target_count && all_ok; ++i) {
            all_ok = check_target(color_targets[i]);
        }
        targets_per_frame = all_ok && has_target;
    }
    const bool may_skip = !impl.mario_kart_world && targets_per_frame &&
                          MaySkipUnbuiltDraw(StoresGlobalMemory(request),
                                             depth_target.texture != nullptr, element_count,
                                             ShadesEarlierDepth(request.state));
    std::shared_ptr<GraphicsPipeline> result;
    {
        const Common::FrameStats::AlwaysOnStall lookup{Common::FrameStats::Cause::PipelineCompile};
        result = resources.Cache().GetGraphics(
            request, may_skip ? &awaiting_async : nullptr,
            [this, mode](u64 key) { PrefetchUpcomingGraphics(mode, key); });
    }
    if (!result) {
        return nullptr;
    }
    pipeline = result;
    last_mode = mode;
    pipeline_dirty = false;
    query_cache = {sub_seq, tex_epoch, handle_gen};
    if (memoizable && memo_set) {
        memo_set->tags[victim] = memo_hash;
        memo_set->used[victim] = ++memo_clock;
        PipelineMemo& memo = memo_set->entries[victim];
        memo.programs = programs;
        memo.state = memo_state;
        memo.targets = targets;
        memo.pipeline = result;
        memo.query_handle_gen = handle_gen;
        memo.query_sub_seq = sub_seq;
        memo.query_tex_epoch = tex_epoch;
    }
    return result;
}

void DrawContext::PrefetchUpcomingGraphics(u32 current_mode, u64 current_key,
                                           u64 skip_compute_hash, size_t new_programs) {
    const bool first_bind = new_programs != 0;
    auto records = first_bind ? std::span<const u64>{} : host->HostRecordsAhead();
    auto following = first_bind ? std::span{submission->lists} : host->HostFollowingLists();
    if ((records.empty() && following.empty()) || VideoCommon::ShaderLog::Enabled()) {
        return;
    }

    const auto saved_fixed = fixed;
    const auto saved_stages = stages;
    const auto saved_handles = handle_gen;
    const u64 saved_clock = bank_clock;
    const bool saved_pipeline_dirty = pipeline_dirty;
    const bool saved_layout_dirty = vertex_layout_dirty;
    SCOPE_EXIT {
        fixed = saved_fixed;
        stages = saved_stages;
        handle_gen = saved_handles;
        bank_clock = saved_clock;
        pipeline_dirty = saved_pipeline_dirty;
        vertex_layout_dirty = saved_layout_dirty;
    };

    const bool amd = impl.mario_kart_world &&
                     impl.device.GetDriverID() == VK_DRIVER_ID_AMD_PROPRIETARY;
    const size_t max_commands = first_bind ? 8192 : (amd ? 2048 : 1024);
    const size_t max_draws = amd ? 96 : 48;
    size_t draws = 0;
    u32 fresh_stages = 0;
    constexpr u32 COMPUTE_BIT = 1u << STAGE_COMPUTE;
    bool targets_known = true;
    u32 previous_mode = current_mode;
    bool changed = false;
    PipelineLookahead lookahead{current_key, MakePassKey()};
    using VC::Op;
    for (size_t i = 0; i < max_commands && draws < max_draws; ++i) {
        if (first_bind && new_programs == 0 && fresh_stages == 0) {
            return;
        }
        if (records.empty()) {
            if (following.empty()) {
                return;
            }
            records = following.front();
            following = following.subspan(1);
            continue;
        }
        const auto* header = reinterpret_cast<const VC::RecordHeader*>(records.data());
        const size_t words = header->size / sizeof(u64);
        if (header->size < sizeof(*header) || header->size % sizeof(u64) != 0 ||
            words > records.size()) {
            return;
        }
        records = records.subspan(words);
        const size_t bytes = header->size - sizeof(*header);
        u32 mode{};
        switch (static_cast<Op>(header->op)) {
        case Op::End:
            records = {};
            continue;
        case Op::SetRenderTargets: {
            const auto targets = LookaheadPassKey(header);
            targets_known = targets.has_value();
            if (!targets_known) {
                continue;
            }
            changed |= lookahead.targets != *targets;
            lookahead.targets = *targets;
            continue;
        }
        case Op::BindProgram: {
            if (bytes < sizeof(VC::BindProgramPayload)) {
                return;
            }
            const auto& p = *VC::RecordPayload<VC::BindProgramPayload>(header);
            if (first_bind) {
                fresh_stages &= ~p.stages;
                if (new_programs != 0 && resources.unsubmitted_programs.erase(p.program_serial)) {
                    --new_programs;
                    fresh_stages |= p.stages;
                }
            }
            SetProgram(p);
            changed = true;
            continue;
        }
        case Op::BindState:
        case Op::BindVertexAttribs:
        case Op::BindVertexStreams:
        case Op::BindTextures:
        case Op::BindSeparateTextures:
        case Op::BindSeparateSamplers:
        case Op::BindImages:
        case Op::SetPrimitiveRestart:
        case Op::SetRasterizerDiscard:
        case Op::SetSampleMask:
        case Op::SetProvokingVertex:
        case Op::SetPatchSize:
        case Op::SetPointSize:
        case Op::SetDepthClamp:
        case Op::SetAlphaRef:
            Handle(header);
            changed = true;
            continue;
        case Op::SetTexturePool:
        case Op::SetSamplerPool:
        case Op::BindUniformBuffers:
        case Op::UpdateUniformBuffer:
        case Op::WaitSync:
        case Op::WaitEvent:
        case Op::SignalEvent:
        case Op::ClearBuffer:
        case Op::CopyBufferToBuffer:
        case Op::CopyTextureToBuffer:
        case Op::ReportValue:
        case Op::ReportCounter:
        case Op::DrawTexture:
        case Op::SetViewportSwizzles:
        case Op::BindTransformFeedbackBuffer:
        case Op::TransformFeedbackState:
        case Op::DrawTransformFeedback:
        case Op::EvaluateDlss:
        case Op::SetViewports:
        case Op::SetScissors:
        case Op::SetDepthRanges:
        case Op::SetStencil:
        case Op::SetPolygonOffset:
        case Op::SetLineWidth:
        case Op::SetBlendColor:
        case Op::PushConstants:
        case Op::BindVertexBuffers:
        case Op::BindStorageBuffers:
        case Op::ClearColor:
        case Op::ClearDepthStencil:
        case Op::Barrier:
        case Op::ClearTexture:
        case Op::CopyBufferToTexture:
        case Op::CopyTextureToTexture:
        case Op::ResetCounter:
        case Op::FenceSync:
        case Op::SetRenderCondition:
            continue;
        case Op::Draw:
            if (bytes < sizeof(VC::DrawPayload)) {
                return;
            }
            mode = VC::RecordPayload<VC::DrawPayload>(header)->mode;
            break;
        case Op::DrawIndexed:
            if (bytes < sizeof(VC::DrawIndexedPayload)) {
                return;
            }
            mode = VC::RecordPayload<VC::DrawIndexedPayload>(header)->mode;
            break;
        case Op::DrawMeshTasks:
            if (bytes < sizeof(VC::DrawMeshTasksPayload)) {
                return;
            }
            mode = MESH_DRAW_MODE;
            break;
        case Op::Dispatch:
            if (bytes < sizeof(VC::DispatchPayload)) {
                return;
            }
            if (first_bind && !(fresh_stages & COMPUTE_BIT)) {
                continue;
            }
            fresh_stages &= ~COMPUTE_BIT;
            PrefetchBoundCompute(skip_compute_hash);
            if (!resources.Cache().CanPrefetch()) {
                return;
            }
            ++draws;
            continue;
        default:
            return;
        }
        if (!targets_known || (first_bind && !(fresh_stages & ~COMPUTE_BIT))) {
            continue;
        }
        fresh_stages &= COMPUTE_BIT;
        ++draws;
        if (changed || mode != previous_mode) {
            bool unused = false;
            (void)ResolvePipeline(mode, 0, unused, &lookahead);
            if (!resources.Cache().CanPrefetch()) {
                return;
            }
            changed = false;
            previous_mode = mode;
        }
    }
}

VkViewport DrawContext::HostViewport(u32 index) const {
    const VC::DepthRange& depth = depth_ranges[index];
    ViewportRect rect{0.0f, 0.0f, static_cast<float>(framebuffer_extent.width),
                      static_cast<float>(framebuffer_extent.height)};
    if (viewports_set & (1u << index)) {
        const VC::ViewportRect& r = viewports[index];
        rect = {r.x, r.y, (std::max)(r.width, 1.0f), (std::max)(r.height, 1.0f)};
    }
    const ViewportRect placed =
        ToVulkanViewport(rect, fixed.window_origin == 0, Debug::Get().flip_viewport);
    const VkViewport viewport{
        .x = placed.x,
        .y = placed.y,
        .width = placed.width,
        .height = placed.height,
        .minDepth = depth.near_plane,
        .maxDepth = depth.far_plane,
    };
    const Rescale::Factor factor = PassFactor();
    return factor.Active() ? Rescale::ScaleViewport(factor, viewport) : viewport;
}

u32 DrawContext::DepthMode() const {
    const s32 forced = Debug::Get().depth_mode;
    return forced >= 0 ? static_cast<u32>(forced)
                       : impl.device_depth_mode.load(std::memory_order_relaxed);
}

void DrawContext::NoteCameraMotion(u32 mode) {
    std::array<f32, 2> jitter{};
    const auto& uniforms = stages[STAGE_VERTEX].uniform;
    if (impl.camera_motion.Armed() && mode != 0 && depth_target.texture && !uniforms.empty() &&
        uniforms[0].size >= VideoCommon::OcarinaUpscale::CameraBytes &&
        MakeDynamicFixedState(fixed).depth_test_enable) {
        const VkViewport viewport = HostViewport(0);
        const Texture& depth = *depth_target.texture;
        const CameraMotion::Draw draw{
            .depth = depth.serial,
            .depth_size = {depth.desc.width, depth.desc.height},
            .camera = uniforms[0].address,
            .viewport = {viewport.x, viewport.y, viewport.width, viewport.height,
                         viewport.minDepth, viewport.maxDepth},
            .depth_minus_one = DepthMode() == 0,
        };
        jitter = impl.camera_motion.NoteDraw(draw, [&](u32 offset, std::array<f32, 16>& out) {
            for (u32 i = 0; i < out.size(); ++i) {
                const auto word = ReadUniformWord(STAGE_VERTEX, 0, offset + i * sizeof(f32));
                if (!word) {
                    return false;
                }
                out[i] = std::bit_cast<f32>(*word);
            }
            return true;
        });
    }
    if (jitter != viewport_jitter) {
        viewport_jitter = jitter;
        dynamic_dirty |= DIRTY_VIEWPORT;
    }
}

void DrawContext::ApplyDynamicState(const GraphicsPipeline& active) {
    vk::CommandBuffer cmd = host->HostCmd();
    const u32 count = active.viewport_count;
    const bool lower_left = fixed.window_origin == 0;
    if (lower_left != last_viewport_lower_left) {
        dynamic_dirty |= DIRTY_VIEWPORT;
        last_viewport_lower_left = lower_left;
    }
    if (count != last_viewport_count) {
        dynamic_dirty |= DIRTY_VIEWPORT | DIRTY_SCISSOR;
        last_viewport_count = count;
    }
    if (dynamic_dirty & DIRTY_VIEWPORT) {
        std::array<VkViewport, MAX_VIEWPORTS> vp{};
        for (u32 i = 0; i < count; ++i) {
            vp[i] = HostViewport(i);
            vp[i].x += viewport_jitter[0];
            vp[i].y += viewport_jitter[1];
        }
        cmd.SetViewport(0, std::span{vp.data(), count});
    }
    if (dynamic_dirty & DIRTY_SCISSOR) {
        std::array<VkRect2D, MAX_VIEWPORTS> rects{};
        for (u32 i = 0; i < count; ++i) {
            if (scissors_set & (1u << i)) {
                const VC::ScissorRect& s = scissors[i];
                const s32 top = s.y;
                const s32 x0 = std::clamp(s.x, 0, static_cast<s32>(framebuffer_extent.width));
                const s32 y0 = std::clamp(top, 0, static_cast<s32>(framebuffer_extent.height));
                const s32 x1 = std::clamp(s.x + (std::max)(s.width, 0), x0,
                                          static_cast<s32>(framebuffer_extent.width));
                const s32 y1 = std::clamp(top + (std::max)(s.height, 0), y0,
                                          static_cast<s32>(framebuffer_extent.height));
                rects[i] =
                    HostRect({{x0, y0}, {static_cast<u32>(x1 - x0), static_cast<u32>(y1 - y0)}});
            } else {
                rects[i] = {{0, 0}, host_extent};
            }
        }
        cmd.SetScissor(0, std::span{rects.data(), count});
    }
    if (dynamic_dirty & DIRTY_BLEND) {
        cmd.SetBlendConstants(blend_color);
    }
    if (dynamic_dirty & DIRTY_STENCIL) {
        if (stencil[0].value_mask == stencil[1].value_mask) {
            cmd.SetStencilCompareMask(VK_STENCIL_FACE_FRONT_AND_BACK, stencil[0].value_mask);
        } else {
            cmd.SetStencilCompareMask(VK_STENCIL_FACE_FRONT_BIT, stencil[0].value_mask);
            cmd.SetStencilCompareMask(VK_STENCIL_FACE_BACK_BIT, stencil[1].value_mask);
        }
        if (stencil[0].write_mask == stencil[1].write_mask) {
            cmd.SetStencilWriteMask(VK_STENCIL_FACE_FRONT_AND_BACK, stencil[0].write_mask);
        } else {
            cmd.SetStencilWriteMask(VK_STENCIL_FACE_FRONT_BIT, stencil[0].write_mask);
            cmd.SetStencilWriteMask(VK_STENCIL_FACE_BACK_BIT, stencil[1].write_mask);
        }
        if (stencil[0].reference == stencil[1].reference) {
            cmd.SetStencilReference(VK_STENCIL_FACE_FRONT_AND_BACK, stencil[0].reference);
        } else {
            cmd.SetStencilReference(VK_STENCIL_FACE_FRONT_BIT, stencil[0].reference);
            cmd.SetStencilReference(VK_STENCIL_FACE_BACK_BIT, stencil[1].reference);
        }
    }
    if (dynamic_dirty & DIRTY_BIAS) {
        cmd.SetDepthBias(polygon_offset[1], polygon_offset[2], polygon_offset[0]);
    }
    if (dynamic_dirty & DIRTY_LINE) {
        cmd.SetLineWidth(line_width);
    }
    dynamic_dirty = 0;
}


BufferRef DrawContext::AllocArena(u64 size, u64 alignment, u8** pointer) {
    InFlight& flight = host->HostFlight();
    alignment = (std::max<u64>)(alignment, 16);
    if (flight.arena.empty() ||
        (flight.arena.back()->used + alignment - 1) / alignment * alignment + size >
            flight.arena.back()->size) {
        flight.arena.push_back(resources.AcquireArena(size + alignment));
    }
    ArenaChunk& chunk = *flight.arena.back();
    chunk.used = (chunk.used + alignment - 1) / alignment * alignment;
    BufferRef ref;
    ref.buffer = *chunk.buffer;
    ref.offset = chunk.used;
    ref.range = size;
    if (pointer) {
        *pointer = chunk.pointer + chunk.used;
    }
    chunk.used += size;
    return ref;
}

BufferRef DrawContext::TryCopyMirrorRangeToArena(Pool& pool, u64 pool_offset, u64 address, u64 size,
                                                u64 alignment) {
    constexpr u64 MAX_INPASS_MIRROR_ARENA_BYTES = 65536;
    if (!pass_open || size == 0 || size > MAX_INPASS_MIRROR_ARENA_BYTES ||
        pool.backing != Pool::Backing::Mirror) {
        return {};
    }
    const u64 current_seq = host->HostFlight().seq;
    if (InlineUpdatePending(address, size) ||
        HasOverlappingShadow(pool, pool_offset, pool_offset + size) ||
        impl.NeedsGpuFlushForUniform(address, address + size, current_seq) ||
        host->HostMirrorHasPendingGpuWrites(pool, pool_offset, size) ||
        !host->HostMirrorNeedsUpload(pool, pool_offset, size)) {
        return {};
    }
    u8* pointer = nullptr;
    const BufferRef copy = AllocArena(size, alignment, &pointer);
    if (!copy.buffer) {
        return {};
    }
    if (pool.host) {
        std::memcpy(pointer, pool.host + pool_offset, size);
    } else if (const u8* source = impl.GuestPointer(address, size)) {
        std::memcpy(pointer, source, size);
    } else if (VC::GuestMemory* memory = impl.guest.load(std::memory_order_acquire);
               !memory || !memory->Read(address, pointer, size)) {
        std::memset(pointer, 0, size);
    }
    impl.ApplyPendingInlineWrites(address, pointer, size, current_seq);
    return copy;
}

bool DrawContext::ResolveBuffer(u64 address, u64 size, bool write, BufferRef& out,
                                ShadowPolicy policy) {
    static_cast<void>(write);
    out = {};
    Pool* pool = nullptr;
    u64 offset = 0;
    if (address == 0 ||
        !host->HostResolvePoolRange(address, (std::max<u64>)(size, 1), pool, offset, "buffer")) {
        return false;
    }
    out.buffer = pool->Handle();
    out.offset = offset;
    out.range = size;
    out.pool = pool;
    out.pool_offset = offset;
    if (pool->backing == Pool::Backing::Mirror && size != 0 &&
        !pool->HasPendingMirrorWrite(offset, size)) {
        if (const Pool::SplitRun* run = pool->FindSplitRun(offset, size)) {
            out.buffer = *run->imported.buffer;
            out.offset = offset - run->offset;
            out.direct_imported = true;
        }
    }
    if (policy == ShadowPolicy::Flush && !shadows.empty()) {
        FlushShadowsOverlapping(*pool, offset, (std::max<u64>)(size, 1));
    }
    return out.buffer != VK_NULL_HANDLE;
}

std::optional<u32> DrawContext::ReadUniformWord(u32 stage, u32 slot, u32 byte_offset) const {
    if (stage >= BIND_STAGES || slot >= stages[stage].uniform.size()) {
        return std::nullopt;
    }
    const BufferBinding& binding = stages[stage].uniform[slot];
    if (binding.address == 0 || byte_offset + sizeof(u32) > binding.size) {
        return std::nullopt;
    }
    const u64 address = binding.address + byte_offset;
    if (!inline_updates.empty() && address < inline_end && address + sizeof(u32) > inline_begin) {
        for (auto it = inline_updates.rbegin(); it != inline_updates.rend(); ++it) {
            if (address >= it->address && address + sizeof(u32) <= it->address + it->size) {
                u32 value;
                std::memcpy(&value, it->data + (address - it->address), sizeof(value));
                return value;
            }
        }
    }
    u32 value = 0;
    const CachedBuffer& cached = uniform_cache[stage][slot];
    if (usnap.Active()) {
        if (const auto* bytes = usnap.CachedBytes(cached.snapshot_index, address, sizeof(value))) {
            std::memcpy(&value, bytes, sizeof(value));
            return value;
        }
        if (ReadSnapshotBytes(address, &value, sizeof(value))) {
            return value;
        }
    }
    bool read_ok = false;
    if (cached.ref.pool != nullptr && cached.address == binding.address &&
        cached.binding_size == binding.size && byte_offset + sizeof(u32) <= cached.ref.range &&
        cached.pool_gen == impl.pool_generation.load(std::memory_order_acquire) &&
        cached.mapping_gen == impl.mkw_mapping_generation) {
        const Pool* const pool = cached.ref.pool;
        if (!pool->pending.load(std::memory_order_acquire) && pool->host != nullptr &&
            cached.ref.pool_offset + byte_offset + sizeof(u32) <= pool->size) {
            std::memcpy(&value, pool->host + cached.ref.pool_offset + byte_offset, sizeof(value));
            read_ok = true;
        }
    }
    if (!read_ok) {
        VC::GuestMemory* memory = impl.guest.load(std::memory_order_acquire);
        if (!memory) {
            return std::nullopt;
        }
        if ((address & 0xFFFu) <= 0xFFCu) {
            if (const u8* ptr = memory->Pointer(address)) {
                std::memcpy(&value, ptr, sizeof(value));
            } else if (!memory->Read(address, &value, sizeof(value))) {
                return std::nullopt;
            }
        } else if (!memory->Read(address, &value, sizeof(value))) {
            return std::nullopt;
        }
    }
    if (host != nullptr) {
        impl.ApplyPendingInlineWrites(address, reinterpret_cast<u8*>(&value), sizeof(value),
                                      host->HostFlight().seq);
    }
    return value;
}


namespace {

u32 IndexSize(u32 type) {
    return type == 0 ? 1 : type == 1 ? 2 : 4;
}

}

bool DrawContext::PrepareDraw(u32 mode, u32 element_count, const IndexRange* index,
                              PreparedDraw& out, HostIndex& host_index) {
    movie_network_input.reset();
    movie_network_skip = 0;
    ++counters.draws;
    CostSplitWork cost_split{costsplit ? CostSplitBeginDraw() : nullptr, false};
    if (!TargetsUsable()) {
        ++counters.draws_skipped;
        host->HostUnsupported("Draw", "no usable render target");
        static Common::BootCounter logged;
        if (logged.Next() < 16) {
            LOG_WARNING(Render_Vulkan, "[nvn] draw without a usable render target: {}",
                        DescribeUnusableTargets());
        }
        return false;
    }
    struct DiagHoldRelease {
        size_t& hold;
        ~DiagHoldRelease() {
            hold = ~size_t{0};
        }
    } diag_hold_release{diag_hold};
    const u32 window_origin = impl.device_window_origin.load(std::memory_order_relaxed);
    if (fixed.window_origin != window_origin) {
        fixed.window_origin = window_origin;
        pipeline_dirty = true;
    }
    bool awaiting_async = false;
    std::shared_ptr<GraphicsPipeline> active = ResolvePipeline(mode, element_count, awaiting_async);
    if (!active) {
        if (awaiting_async) {
            ++counters.draws_skipped_async;
        } else {
            ++counters.draws_skipped;
        }
        return false;
    }
    if (active->optimize_deferred.load(std::memory_order_relaxed)) {
        resources.Cache().NoteGraphicsUsed(*active);
    }
    out = {};
    out.pipeline = active.get();
    out.host_topology = mode;
    out.quad_list = mode == 7;
    out.quad_strip = mode == 8;
    out.line_loop = mode == 2;
    if (last_kept != active.get()) {
        host->HostFlight().keepalive.push_back(active);
        last_kept = active.get();
    }

    DrawPlan& plan = draw_plan;
    plan.Clear();
    for (const auto& use : extra_uses) {
        plan.UseRange(use.pool, use.offset, use.size, use.write);
    }
    extra_uses.clear();
    dbg_notes.clear();
    const bool capture_sampled_now = impl.debug_capture && CaptureWantsSampled();
    diag_bindings = Common::DiagRequest::TextureBudget().Active() || capture_sampled_now;
    const bool descriptors_built = BuildDescriptors(*active, plan, true);
    if (diag_bindings) {
        diag_bindings = false;
        if (descriptors_built) {
            DiagNoteTextures();
            if (capture_sampled_now) {
                CaptureNoteSampled();
            }
        }
    }
    if (!descriptors_built) {
        ++counters.draws_skipped;
        return false;
    }
    const u32 bindless_mask = active->descriptors.bindless_types_mask != 0
                                  ? active->descriptors.bindless_types_mask
                                  : ~u32{0};
    if (active->descriptors.uses_bindless_table && !BindlessPrepare(plan, bindless_mask)) {
        ++counters.draws_skipped;
        host->HostUnsupported("Draw", "the bindless texture table cannot be created");
        return false;
    }
    if (!active->mesh && (vertex_layout_dirty || vertex_input_read != active->attributes_read ||
                          vertex_input_types != active->input_types)) {
        vertex_issues.clear();
        BuildVertexInput(impl.device, fixed, active->attributes_read, active->input_types,
                         vertex_input, vertex_issues);
        vertex_input_read = active->attributes_read;
        vertex_input_types = active->input_types;
        vertex_layout_dirty = false;
        vertex_input_set = false;
        if (active->dynamic_vertex_input) {
            for (const std::string& issue : vertex_issues) {
                resources.Cache().NoteIssue(issue);
            }
        }
    }
    const auto try_inpass_mirror_arena = [&](BufferRef& ref, u64 address, u64 size) -> bool {
        if (ref.pool == nullptr || ref.direct_imported ||
            ref.pool->backing != Pool::Backing::Mirror) {
            return false;
        }
        const BufferRef copy = TryCopyMirrorRangeToArena(*ref.pool, ref.pool_offset, address, size, 16);
        if (!copy.buffer) {
            return false;
        }
        ref = copy;
        return true;
    };
    const auto resolve_input = [&](u32 slot, u64 address, u64 size, BufferRef& result) {
        CachedBuffer& cached = vertex_cache[slot];
        const u64 generation = impl.pool_generation.load(std::memory_order_acquire);
        if (cached.address == address && cached.binding_size == size &&
            cached.pool_gen == generation && cached.mapping_gen == impl.mkw_mapping_generation &&
            cached.ref.pool && (pass_open || !host->HostHasLinearWritebacks()) &&
            cached.ref.pool->Handle() == cached.ref.buffer) {
            result = cached.ref;
            impl.NoteUse(*result.pool, plan.flight->seq);
            return true;
        }
        if (!ResolveBuffer(address, size, false, result, ShadowPolicy::Defer)) {
            return false;
        }
        if (result.pool->backing == Pool::Backing::Imported && !result.pool->upload_pending) {
            cached = {.ref = result,
                      .pool_gen = generation,
                      .mapping_gen = impl.mkw_mapping_generation,
                      .address = address,
                      .binding_size = size};
        }
        return true;
    };
    std::array<BufferRef, MAX_VERTEX_STREAMS> vertex{};
    const u32 used_streams = active->mesh ? 0u : vertex_input.used_streams;
    u32 inpass_arena_streams = 0;
    for (u32 mask = used_streams; mask != 0; mask &= mask - 1) {
        const u32 s = static_cast<u32>(std::countr_zero(mask));
        const VC::BufferRange& range = vertex_buffers[s];
        bool vertex_arena = false;
        if (!resolve_input(s, range.address, range.size, vertex[s])) {
            NoteFallback(true, DescReason::VertexUnresolved);
            vertex[s] = {resources.DummyBuffer(), 0, 0, nullptr, 0};
        } else if (try_inpass_mirror_arena(vertex[s], range.address, range.size)) {
            inpass_arena_streams |= 1u << s;
            vertex_arena = true;
        } else {
            plan.UseRange(vertex[s].pool, vertex[s].pool_offset, range.size, false,
                          DrawPlan::RangeUse::NO_INFO, false, false, vertex[s].direct_imported);
        }
        if (cs_mode != CostSplit::Mode::Count) [[unlikely]] {
            CostSplitNote(CostSplit::Data::Vertex, vertex[s], range.size, vertex_arena);
            CostSplitToRing(CostSplit::Data::Vertex, vertex[s], range.address, range.size);
        }
    }
    BufferRef index_ref;
    bool inpass_arena_index = false;
    if (index) {
        if (!resolve_input(MAX_VERTEX_STREAMS, index->address, index->bytes, index_ref)) {
            ++counters.draws_skipped;
            host->HostUnsupported(
                "Draw", fmt::format("index buffer {:#x} is not in a pool", index->address));
            return false;
        }
        bool index_arena = false;
        if (!index->uploaded) {
            if (try_inpass_mirror_arena(index_ref, index->address, index->bytes)) {
                inpass_arena_index = true;
                index_arena = true;
            } else {
                plan.UseRange(index_ref.pool, index_ref.pool_offset, index->bytes, false,
                              DrawPlan::RangeUse::NO_INFO, false, false, index_ref.direct_imported);
            }
        } else if (index_ref.pool->backing == Pool::Backing::Imported) {
            plan.UseRange(index_ref.pool, index_ref.pool_offset, index->bytes, false);
        }
        if (cs_mode != CostSplit::Mode::Count) [[unlikely]] {
            CostSplitNote(CostSplit::Data::Index, index_ref, index->bytes, index_arena);
            CostSplitToRing(CostSplit::Data::Index, index_ref, index->address, index->bytes);
        }
    }

    {
        const bool suspended = host->HostSuspendCondition();
        if (pass_open && pass_read_only_depth != plan.read_only_depth) {
            EndPass(BreakCause::LayoutChange);
        }
        const bool ready = PrepareOutsidePass(plan) && BeginPass(plan.read_only_depth);
        if (suspended) {
            host->HostResumeCondition();
        }
        if (!ready) {
            ++counters.draws_skipped;
            return false;
        }
    }
    host->HostBeforeDraw();
    const bool use_staged = !staged_vertex.empty() && !pass_shader_writes;
    const bool vtxcov = impl.vtxcov_diag || impl.vtxcov != 0;
    if (use_staged || vtxcov) {
        const auto take_staged = [&](BufferRef& ref, u64 address, u64 size, VtxCov& found) {
            found = VtxCov::Other;
            if (!use_staged) {
                return false;
            }
            const auto it = staged_vertex.find(address);
            if (it == staged_vertex.end()) {
                return false;
            }
            const StagedRange& staged = it->second;
            Pool& pool = *ref.pool;
            if (!staged.Matches(pool, ref.pool_offset)) {
                return false;
            }
            if (staged.size < size) {
                found = VtxCov::SizeShort;
                return false;
            }
            if (staged.mirror && !StagedMirrorCurrent(staged, pool, ref.pool_offset, size)) {
                found = VtxCov::MirrorStale;
                return false;
            }
            ref.buffer = staged.buffer;
            ref.offset = staged.offset;
            found = staged.mirror ? VtxCov::Mirror : VtxCov::Staged;
            return true;
        };
        for (u32 mask = used_streams; mask != 0; mask &= mask - 1) {
            const u32 s = static_cast<u32>(std::countr_zero(mask));
            const u64 size = vertex_buffers[s].size;
            if (vertex[s].pool == nullptr) {
                if (impl.vtxcov_diag && ((inpass_arena_streams >> s) & 1)) {
                    impl.NoteVtxCov(false, VtxCov::Device, size);
                }
                continue;
            }
            if (vertex[s].pool->backing != Pool::Backing::Imported) {
                if (impl.vtxcov_diag) {
                    impl.NoteVtxCov(false, VtxCov::Device, size);
                }
                continue;
            }
            VtxCov reason;
            if (take_staged(vertex[s], vertex_buffers[s].address, size, reason)) {
                ++counters.vertex_stage_binds;
            } else if (vtxcov) {
                reason = VtxCovServeOrMiss(vertex[s], vertex_buffers[s].address, size, false, plan,
                                           reason);
            }
            if (impl.vtxcov_diag) {
                impl.NoteVtxCov(false, reason, size);
            }
        }
        if (index) {
            if (index_ref.pool == nullptr) {
                if (impl.vtxcov_diag && inpass_arena_index) {
                    impl.NoteVtxCov(true, VtxCov::Device, index->bytes);
                }
            } else if (index_ref.pool->backing != Pool::Backing::Imported) {
                if (impl.vtxcov_diag) {
                    impl.NoteVtxCov(true, VtxCov::Device, index->bytes);
                }
            } else {
                VtxCov reason;
                if (take_staged(index_ref, index->address, index->bytes, reason)) {
                    ++counters.index_stage_binds;
                } else if (vtxcov) {
                    reason = VtxCovServeOrMiss(index_ref, index->address, index->bytes,
                                               element_count == 0, plan, reason);
                }
                if (impl.vtxcov_diag) {
                    impl.NoteVtxCov(true, reason, index->bytes);
                }
            }
        }
    }
    if (VideoCommon::NvnDrawProbe::Active()) [[unlikely]] {
        if (ProbeDraw(*active, mode, element_count, index, vertex, used_streams, active->mesh)) {
            ++counters.draws_skipped;
            return false;
        }
    }
    if (impl.gpu_profiler) {
        ProfOnDraw();
    }
    if (cs_mode == CostSplit::Mode::NoBind) [[unlikely]] {
        cs_draw_index = cs_pass_draws++;
    }
    vk::CommandBuffer cmd = host->HostCmd();
    const VkPipeline handle = active->Handle();
    if (bound_pipeline != handle) {
        cmd.BindPipeline(VK_PIPELINE_BIND_POINT_GRAPHICS, handle);
        const bool reset_raster = bound_pipeline == VK_NULL_HANDLE || fixed.rasterizer_discard;
        if (reset_raster) {
            dynamic_dirty = ~0u;
        }
        if (bound_pipeline == VK_NULL_HANDLE || active->mesh) {
            vertex_input_set = false;
        }
        if (reset_raster || !active->dynamic_fixed) {
            fixed_state_set = false;
        }
        if (bound_pipeline == VK_NULL_HANDLE || !active->dynamic_patch_control_points) {
            patch_control_points_set = false;
        }
        if (reset_raster || !active->dynamic_blend) {
            blend_state_set = false;
        }
        if (reset_raster || !active->dynamic_alpha_to_coverage) {
            alpha_to_coverage_set = false;
        }
        bound_pipeline = handle;
        vertex_dirty = true;
        bound_state.OnPipelineBind(active->layout, active->descriptors.UsesPushConstants());
    }
    const bool rasterize = !fixed.rasterizer_discard;
    if (rasterize && active->dynamic_fixed) {
        const DynamicFixedState v = MakeDynamicFixedState(fixed);
        if (!fixed_state_set || fixed_state != v) {
            const bool all = !fixed_state_set;
            if (all || fixed_state.cull_mode != v.cull_mode) {
                cmd.SetCullModeEXT(v.cull_mode);
            }
            if (all || fixed_state.front_face != v.front_face) {
                cmd.SetFrontFaceEXT(v.front_face);
            }
            if (all || fixed_state.depth_bias_enable != v.depth_bias_enable) {
                cmd.SetDepthBiasEnableEXT(v.depth_bias_enable);
            }
            if (all || fixed_state.depth_test_enable != v.depth_test_enable) {
                cmd.SetDepthTestEnableEXT(v.depth_test_enable);
            }
            if (all || fixed_state.depth_write_enable != v.depth_write_enable) {
                cmd.SetDepthWriteEnableEXT(v.depth_write_enable);
            }
            if (all || fixed_state.depth_compare_op != v.depth_compare_op) {
                cmd.SetDepthCompareOpEXT(v.depth_compare_op);
            }
            if (all || fixed_state.stencil_test_enable != v.stencil_test_enable) {
                cmd.SetStencilTestEnableEXT(v.stencil_test_enable);
            }
            if (active->dynamic_polygon_mode &&
                (all || fixed_state.polygon_mode != v.polygon_mode)) {
                cmd.SetPolygonModeEXT(v.polygon_mode);
            }
            if (active->dynamic_depth_clamp &&
                (all || fixed_state.depth_clamp_enable != v.depth_clamp_enable)) {
                cmd.SetDepthClampEnableEXT(v.depth_clamp_enable);
            }
            if (active->dynamic_provoking_vertex &&
                (all || fixed_state.provoking_vertex_mode != v.provoking_vertex_mode)) {
                cmd.SetProvokingVertexModeEXT(v.provoking_vertex_mode);
            }
            const bool front_changed = all || fixed_state.front != v.front;
            const bool back_changed = all || fixed_state.back != v.back;
            if (front_changed && back_changed && v.front == v.back) {
                cmd.SetStencilOpEXT(VK_STENCIL_FACE_FRONT_AND_BACK, v.front.fail, v.front.pass,
                                    v.front.depth_fail, v.front.compare);
            } else {
                if (front_changed) {
                    cmd.SetStencilOpEXT(VK_STENCIL_FACE_FRONT_BIT, v.front.fail, v.front.pass,
                                        v.front.depth_fail, v.front.compare);
                }
                if (back_changed) {
                    cmd.SetStencilOpEXT(VK_STENCIL_FACE_BACK_BIT, v.back.fail, v.back.pass,
                                        v.back.depth_fail, v.back.compare);
                }
            }
            fixed_state = v;
            fixed_state_set = true;
        }
    }
    if (active->dynamic_patch_control_points) {
        const u32 patch_points = fixed.patch_vertices != 0 ? fixed.patch_vertices : 1u;
        if (!patch_control_points_set || bound_patch_control_points != patch_points) {
            cmd.SetPatchControlPointsEXT(patch_points);
            bound_patch_control_points = patch_points;
            patch_control_points_set = true;
        }
    }
    if (rasterize && active->dynamic_alpha_to_coverage) {
        const bool a2c = (active->color_outputs_written & 1u) != 0 &&
                         VC::MultisampleState::AlphaToCoverage(fixed.multisample.data());
        if (!alpha_to_coverage_set || bound_alpha_to_coverage != a2c) {
            cmd.SetAlphaToCoverageEnableEXT(a2c);
            bound_alpha_to_coverage = a2c;
            alpha_to_coverage_set = true;
        }
    }
    if (rasterize && active->dynamic_blend && active->color_attachment_count > 0) {
        DynamicBlendState live_blend = MakeDynamicBlendState(fixed, MakePassKey());
        if (live_blend.attachment_count > 0 && (!blend_state_set || blend_state != live_blend)) {
            const bool all =
                !blend_state_set || blend_state.attachment_count != live_blend.attachment_count;
            if (all || blend_state.logic_op_enable != live_blend.logic_op_enable) {
                cmd.SetLogicOpEnableEXT(live_blend.logic_op_enable);
            }
            if (all || blend_state.logic_op != live_blend.logic_op) {
                cmd.SetLogicOpEXT(live_blend.logic_op);
            }
            bool enable_changed = all;
            bool eq_changed = all;
            bool mask_changed = all;
            for (u32 i = 0;
                 i < live_blend.attachment_count && !(enable_changed && eq_changed && mask_changed);
                 ++i) {
                enable_changed |= blend_state.blend_enable[i] != live_blend.blend_enable[i];
                mask_changed |= blend_state.write_masks[i] != live_blend.write_masks[i];
                eq_changed |= std::memcmp(&blend_state.equations[i], &live_blend.equations[i],
                                          sizeof(VkColorBlendEquationEXT)) != 0;
            }
            if (enable_changed) {
                cmd.SetColorBlendEnableEXT(0, vk::Span<VkBool32>{live_blend.blend_enable.data(),
                                                                 live_blend.attachment_count});
            }
            if (eq_changed) {
                cmd.SetColorBlendEquationEXT(
                    0, vk::Span<VkColorBlendEquationEXT>{live_blend.equations.data(),
                                                         live_blend.attachment_count});
            }
            if (mask_changed) {
                cmd.SetColorWriteMaskEXT(
                    0, vk::Span<VkColorComponentFlags>{live_blend.write_masks.data(),
                                                       live_blend.attachment_count});
            }
            blend_state = live_blend;
            blend_state_set = true;
        }
    }
    if (active->dynamic_vertex_input && !vertex_input_set) {
        cmd.SetVertexInputEXT(
            vk::Span<VkVertexInputBindingDescription2EXT>{vertex_input.bindings.data(),
                                                          vertex_input.binding_count},
            vk::Span<VkVertexInputAttributeDescription2EXT>{vertex_input.attributes.data(),
                                                            vertex_input.attribute_count});
        vertex_input_set = true;
    }
    if (rasterize) {
        NoteCameraMotion(mode);
        ApplyDynamicState(*active);
    }
    if (cs_mode == CostSplit::Mode::NoRaster) [[unlikely]] {
        std::array<VkRect2D, MAX_VIEWPORTS> empty{};
        cmd.SetScissor(0, std::span{empty.data(), (std::max)(active->viewport_count, 1u)});
        dynamic_dirty |= DIRTY_SCISSOR;
    }
    if (!PushPlan(*active, plan, VK_PIPELINE_BIND_POINT_GRAPHICS)) {
        ++counters.draws_skipped;
        return false;
    }
    const bool elide = !Debug::Get().no_state_elide;
    u32 stale_streams = 0;
    for (u32 mask = used_streams; mask != 0; mask &= mask - 1) {
        const u32 s = static_cast<u32>(std::countr_zero(mask));
        if (cs_mode == CostSplit::Mode::NoBind && cs_draw_index > 0 &&
            ((cs_bound_streams >> s) & 1) != 0) [[unlikely]] {
        } else if (elide && bound_state.TakeStream(s, vertex[s].buffer, vertex[s].offset)) {
            ++counters.elided_vertex_binds;
        } else {
            stale_streams |= 1u << s;
        }
    }
    for (u32 mask = stale_streams; mask != 0;) {
        const u32 s = static_cast<u32>(std::countr_zero(mask));
        u32 end = s;
        std::array<VkBuffer, MAX_VERTEX_STREAMS> buffers;
        std::array<VkDeviceSize, MAX_VERTEX_STREAMS> offsets;
        while (end < MAX_VERTEX_STREAMS && ((mask >> end) & 1)) {
            mask &= mask - 1;
            buffers[end - s] = vertex[end].buffer;
            offsets[end - s] = vertex[end].offset;
            ++end;
        }
        cmd.BindVertexBuffers(s, end - s, buffers.data(), offsets.data());
    }
    if (!active->mesh && vertex_input.feeds_missing) {
        const VkBuffer missing = resources.MissingInputBuffer();
        if (!elide || !bound_state.TakeStream(MISSING_INPUT_BINDING, missing, 0)) {
            const VkDeviceSize offset = 0;
            cmd.BindVertexBuffers(MISSING_INPUT_BINDING, 1, &missing, &offset);
        }
    }
    vertex_dirty = false;
    if (cs_mode == CostSplit::Mode::NoBind) [[unlikely]] {
        cs_bound_streams |= stale_streams;
    }
    if (index) {
        host_index.buffer = index_ref.buffer;
        host_index.offset = index_ref.offset;
        host_index.type = index->type == 0   ? VK_INDEX_TYPE_UINT8_EXT
                          : index->type == 1 ? VK_INDEX_TYPE_UINT16
                                             : VK_INDEX_TYPE_UINT32;
        if (cs_mode == CostSplit::Mode::NoBind && cs_draw_index > 0 && cs_index_bound)
            [[unlikely]] {
        } else if (elide && bound_state.TakeIndexBuffer(host_index.buffer, host_index.offset,
                                                        host_index.type)) {
            ++counters.elided_index_binds;
        } else {
            cmd.BindIndexBuffer(host_index.buffer, host_index.offset, host_index.type);
        }
        if (cs_mode == CostSplit::Mode::NoBind) [[unlikely]] {
            cs_index_bound = true;
        }
    }
    if (Debug::Tracing()) {
        if (stages[2].program_serial != 0 && stages[2].storage[0].address != 0) {
            watch_hint = stages[2].storage[0].address;
        }
        DebugOnDraw(mode);
        if (!DebugDrawAllowed()) {
            return false;
        }
    }
    if (impl.debug_capture) [[unlikely]] {
        CaptureOnDraw(*active, index, index_ref, vertex, used_streams);
    }
    cost_split.recorded = true;
    return true;
}

bool DrawContext::GenerateIndices(const PreparedDraw& prepared, const IndexRange* source, u32 first,
                                  u32 count, s32 base_vertex, HostIndex& out, u32& out_count) {
    const u8* indices = nullptr;
    u32 index_type = 2;
    if (source) {
        indices = impl.GuestPointer(source->address, source->bytes);
        index_type = source->type;
        if (!indices) {
            host->HostUnsupported("Draw", "index conversion needs CPU-readable index memory");
            return false;
        }
    }
    const auto fetch = [&](u32 i) -> u32 {
        if (!indices) {
            return first + i;
        }
        switch (index_type) {
        case 0:
            return indices[i];
        case 1: {
            u16 value;
            std::memcpy(&value, indices + i * 2, 2);
            return value;
        }
        default: {
            u32 value;
            std::memcpy(&value, indices + i * 4, 4);
            return value;
        }
        }
    };
    static_cast<void>(base_vertex);
    u32 total = 0;
    if (prepared.quad_list) {
        total = count / 4 * 6;
    } else if (prepared.quad_strip) {
        total = count >= 4 ? (count / 2 - 1) * 6 : 0;
    } else if (prepared.line_loop) {
        total = count + 1;
    } else if (source) {
        total = count;
    }
    if (total == 0) {
        out_count = 0;
        return true;
    }
    u8* pointer = nullptr;
    const BufferRef ref = AllocArena(static_cast<u64>(total) * 4, 4, &pointer);
    if (!ref.buffer) {
        host->HostFailed("Draw", "no arena space for generated indices");
        return false;
    }
    u32* out_indices = reinterpret_cast<u32*>(pointer);
    u32 n = 0;
    if (prepared.quad_list) {
        for (u32 q = 0; q + 3 < count; q += 4) {
            const u32 a = fetch(q), b = fetch(q + 1), c = fetch(q + 2), d = fetch(q + 3);
            out_indices[n++] = a;
            out_indices[n++] = b;
            out_indices[n++] = c;
            out_indices[n++] = a;
            out_indices[n++] = c;
            out_indices[n++] = d;
        }
    } else if (prepared.quad_strip) {
        for (u32 q = 0; q + 3 < count; q += 2) {
            const u32 a = fetch(q), b = fetch(q + 1), c = fetch(q + 2), d = fetch(q + 3);
            out_indices[n++] = a;
            out_indices[n++] = b;
            out_indices[n++] = d;
            out_indices[n++] = a;
            out_indices[n++] = d;
            out_indices[n++] = c;
        }
    } else if (prepared.line_loop) {
        for (u32 i = 0; i < count; ++i) {
            out_indices[n++] = fetch(i);
        }
        out_indices[n++] = fetch(0);
    } else {
        const bool restart_u8 = indices && index_type == 0 && fixed.primitive_restart != 0;
        for (u32 i = 0; i < count; ++i) {
            const u32 value = fetch(i);
            out_indices[n++] = restart_u8 && value == 0xFFu ? 0xFFFFFFFFu : value;
        }
    }
    out.buffer = ref.buffer;
    out.offset = ref.offset;
    out.type = VK_INDEX_TYPE_UINT32;
    out_count = n;
    host->HostCmd().BindIndexBuffer(out.buffer, out.offset, out.type);
    bound_state.ForgetIndexBuffer();
    return true;
}

void DrawContext::Draw(const VC::DrawPayload& p) {
    if (p.indirect != 0 || p.count_address != 0) {
        return DrawIndirect(p);
    }
    if (p.count == 0) {
        return;
    }
    if (!host->HostBeginRenderCondition()) {
        return;
    }
    PreparedDraw prepared;
    HostIndex host_index;
    dbg_call = {p.count, p.instance_count != 0 ? p.instance_count : 1, p.first, false};
    if (impl.debug_capture) [[unlikely]] {
        capture_call = {.mode = p.mode,
                        .first = p.first,
                        .count = p.count,
                        .base_instance = p.base_instance,
                        .instance_count = p.instance_count != 0 ? p.instance_count : 1};
    }
    if (impl.gpu_profiler) {
        prof_units = u64{p.count} * (p.instance_count != 0 ? p.instance_count : 1);
    }
    if (PrepareDraw(p.mode, p.count, nullptr, prepared, host_index)) {
        const u32 instances = CostSplitInstances(p.instance_count != 0 ? p.instance_count : 1);
        vk::CommandBuffer cmd = host->HostCmd();
        if (prepared.quad_list || prepared.quad_strip || prepared.line_loop) {
            u32 count = 0;
            if (GenerateIndices(prepared, nullptr, static_cast<u32>(p.first), p.count, 0,
                                host_index, count) &&
                count != 0) {
                cmd.DrawIndexed(CostSplitCount(count), instances, 0, 0, p.base_instance);
            }
        } else {
            cmd.Draw(CostSplitCount(p.count), instances, static_cast<u32>(p.first),
                     p.base_instance);
        }
    }
    host->HostEndRenderCondition();
}

void DrawContext::DrawIndexed(const VC::DrawIndexedPayload& p) {
    if (p.indirect != 0 || p.count_address != 0) {
        return DrawIndexedIndirect(p);
    }
    if (p.count == 0) {
        return;
    }
    if (!host->HostBeginRenderCondition()) {
        return;
    }
    const u32 size = IndexSize(p.index_type);
    const IndexRange range{p.index_address, static_cast<u64>(p.count) * size, p.index_type};
    const bool convert = p.mode == 7 || p.mode == 8 || p.mode == 2 ||
                         (p.index_type == 0 && !impl.device.IsExtIndexTypeUint8Supported());
    PreparedDraw prepared;
    HostIndex host_index;
    dbg_call = {p.count, p.instance_count != 0 ? p.instance_count : 1, p.base_vertex, true,
                p.index_address};
    if (impl.debug_capture) [[unlikely]] {
        capture_call = {.mode = p.mode,
                        .indexed = true,
                        .converted_indices = convert,
                        .count = p.count,
                        .base_vertex = p.base_vertex,
                        .base_instance = p.base_instance,
                        .instance_count = p.instance_count != 0 ? p.instance_count : 1,
                        .index_type = p.index_type,
                        .index_address = p.index_address};
    }
    if (impl.gpu_profiler) {
        prof_units = u64{p.count} * (p.instance_count != 0 ? p.instance_count : 1);
    }
    if (PrepareDraw(p.mode, p.count, convert ? nullptr : &range, prepared, host_index)) {
        const u32 instances = CostSplitInstances(p.instance_count != 0 ? p.instance_count : 1);
        vk::CommandBuffer cmd = host->HostCmd();
        if (convert) {
            u32 count = 0;
            if (GenerateIndices(prepared, &range, 0, p.count, p.base_vertex, host_index, count) &&
                count != 0) {
                cmd.DrawIndexed(CostSplitCount(count), instances, 0, p.base_vertex,
                                p.base_instance);
            }
        } else {
            cmd.DrawIndexed(CostSplitCount(p.count), instances, 0, p.base_vertex, p.base_instance);
        }
    }
    host->HostEndRenderCondition();
}

u64 DrawContext::ProfStageHash(u32 stage) const {
    const auto it = resources.program_hashes.find(stages[stage].program_serial);
    return it == resources.program_hashes.end() ? 0 : it->second[stage];
}

void DrawContext::ProfBeginPass(const RenderPassKey& key, VkExtent2D extent, u32 layers,
                                u32 samples) {
    prof_pass = {};
    GpuProf::Flight* const prof = ProfFlight();
    if (!prof) {
        return;
    }
    u32 colors = 0;
    s32 format = 0;
    for (const s32 color : key.color) {
        if (color != 0) {
            format = colors == 0 ? color : format;
            ++colors;
        }
    }
    prof_pass.tag =
        GpuProf::Tag{.kind = GpuProf::Kind::Pass,
                     .format = format != 0 ? format : key.depth,
                     .width = extent.width,
                     .height = extent.height,
                     .shape = GpuProf::PackShape(colors, key.depth != 0, layers, samples)};
    prof_pass.begin = prof->Stamp(host->HostCmd());
    prof_pass.last = prof_pass.begin;
}

void DrawContext::ProfOnDraw() {
    GpuProf::Flight* const prof = ProfFlight();
    const u64 units = std::exchange(prof_units, 0);
    ProfPass& pass = prof_pass;
    if (!prof || pass.begin == GpuProf::NONE) {
        return;
    }
    const u64 vertex = ProfStageHash(0);
    const u64 fragment = ProfStageHash(1);
    if (pass.draws++ == 0) {
        pass.tag.hash_a = vertex;
        pass.tag.hash_b = fragment;
    }
    pass.tag.zero_size |= prof_zero_size;
    if (cs_mode != CostSplit::Mode::Count) {
        ++pass.split;
    }
    pass.units += units;
    if (!prof->PerDraw()) {
        return;
    }
    ProfCloseDraw(*prof);
    pass.draw_open = true;
    pass.draw_units = units;
    pass.draw_tag = pass.tag;
    pass.draw_tag.kind = GpuProf::Kind::Draw;
    pass.draw_tag.count = 0;
    pass.draw_tag.zero_size = prof_zero_size;
    pass.draw_tag.hash_a = vertex;
    pass.draw_tag.hash_b = fragment;
}

void DrawContext::ProfCloseDraw(GpuProf::Flight& prof) {
    ProfPass& pass = prof_pass;
    if (!pass.draw_open) {
        return;
    }
    pass.draw_open = false;
    const u32 now = prof.Stamp(host->HostCmd(), true);
    prof.Add(pass.last, now, pass.draw_tag, pass.draw_units);
    if (now != GpuProf::NONE) {
        pass.last = now;
    }
}

void DrawContext::ProfAfterEndPass(GpuProf::Flight& prof) {
    ProfPass& pass = prof_pass;
    const u32 end = prof.Stamp(host->HostCmd());
    pass.tag.count = pass.draws;
    prof.Add(pass.begin, end, pass.tag, pass.units, pass.split);
    pass = {};
}

}
