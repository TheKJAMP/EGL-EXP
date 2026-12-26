// SPDX-FileCopyrightText: Copyright (c) 2026 seedds (nxnative)
// SPDX-FileCopyrightText: Copyright 2026 Vortex727 (FUKKO)
// SPDX-License-Identifier: GPL-3.0-or-later AND MIT

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <new>
#include <optional>
#include <span>
#include <tuple>
#include <unordered_set>
#include <utility>

#include <fmt/format.h>

#include "common/assert.h"
#include "common/boot_counter.h"
#include "common/cityhash.h"
#include "common/diag_request.h"
#include "common/frame_capture_list.h"
#include "common/frame_stats.h"
#include "common/logging.h"
#include "common/scope_exit.h"
#include "common/settings.h"
#include "core/perf_stats.h"
#include "video_core/game_frame_size.h"
#include "video_core/nvn/nvn_types.h"
#include "video_core/nvn/timestamp_mode.h"
#include "video_core/nvn_draw_probe.h"
#include "video_core/nx2.h"
#include "video_core/renderer_base.h"
#include "video_core/renderer_vulkan/nvn/nvn_command_stream.h"
#include "video_core/renderer_vulkan/nvn/nvn_condition_lookahead.h"
#include "video_core/renderer_vulkan/nvn/nvn_condition_prefetch.h"
#include "video_core/renderer_vulkan/nvn/nvn_draw.h"
#include "video_core/renderer_vulkan/nvn/nvn_impl.h"
#include "video_core/renderer_vulkan/nvn/nvn_settings_notice.h"
#include "video_core/renderer_vulkan/nvn/nvn_sparse.h"
#include "video_core/renderer_vulkan/nvn/nvn_submit_policy.h"
#include "video_core/renderer_vulkan/nvn/nvn_untile_staging.h"
#include "video_core/renderer_vulkan/nvn/nvn_upload.h"
#include "video_core/renderer_vulkan/maxwell_to_vk.h"
#include "video_core/renderer_vulkan/nvn/nvn_viewport.h"
#include "video_core/renderer_vulkan/present/filters.h"
#include "video_core/renderer_vulkan/present/fsr.h"
#include "video_core/renderer_vulkan/present/fsr3.h"
#include "video_core/renderer_vulkan/present/layer.h"
#include "video_core/renderer_vulkan/present/sgsr.h"
#include "video_core/renderer_vulkan/present/util.h"
#include "video_core/renderer_vulkan/present/window_adapt_pass.h"
#include "video_core/renderer_vulkan/vk_present_manager.h"
#include "video_core/shader_log.h"
#include "video_core/textures/decoders.h"
#include "video_core/upscaler.h"

namespace Vulkan::Nvn {
namespace {

constexpr VkPipelineStageFlags ALL_STAGES = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
constexpr VkAccessFlags ALL_WRITES = VK_ACCESS_MEMORY_WRITE_BIT;
constexpr VkAccessFlags ALL_ACCESS = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;

VkPipelineStageFlags ImageLayoutStages(VkImageLayout layout) noexcept {
    switch (layout) {
    case VK_IMAGE_LAYOUT_UNDEFINED:
        return VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
    case VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL:
        return VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    case VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL:
        return VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
               VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
    case VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL:
    case VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL:
        return VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    case VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL:
    case VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL:
        return VK_PIPELINE_STAGE_TRANSFER_BIT;
    default:
        return ALL_STAGES;
    }
}

VkAccessFlags ImageLayoutSrcAccess(VkImageLayout layout) noexcept {
    switch (layout) {
    case VK_IMAGE_LAYOUT_UNDEFINED:
    case VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL:
    case VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL:
    case VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL:
        return 0;
    case VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL:
        return VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    case VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL:
        return VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    case VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL:
        return VK_ACCESS_TRANSFER_WRITE_BIT;
    default:
        return ALL_WRITES;
    }
}

VkAccessFlags ImageLayoutDstAccess(VkImageLayout layout) noexcept {
    switch (layout) {
    case VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL:
        return VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    case VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL:
        return VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
               VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    case VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL:
        return VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_SHADER_READ_BIT;
    case VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL:
        return VK_ACCESS_SHADER_READ_BIT;
    case VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL:
        return VK_ACCESS_TRANSFER_READ_BIT;
    case VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL:
        return VK_ACCESS_TRANSFER_WRITE_BIT;
    default:
        return ALL_ACCESS;
    }
}

void ConsumerForSrc(VkPipelineStageFlags src_stages, VkAccessFlags src_access,
                    VkPipelineStageFlags& dst_stages, VkAccessFlags& dst_access) noexcept {
    constexpr VkPipelineStageFlags DEPTH_STAGES =
        VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
    if (src_stages == VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT &&
        src_access == VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT) {
        dst_stages = VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                     VK_PIPELINE_STAGE_TRANSFER_BIT;
        dst_access = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                     VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                     VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        return;
    }
    if ((src_stages & ~DEPTH_STAGES) == 0 && src_stages != 0 &&
        src_access == VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT) {
        dst_stages = VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                     VK_PIPELINE_STAGE_TRANSFER_BIT;
        dst_access = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                     VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT |
                     VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT |
                     VK_ACCESS_TRANSFER_WRITE_BIT;
        return;
    }
    constexpr VkPipelineStageFlags ATTACHMENT_STAGES =
        VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | DEPTH_STAGES;
    constexpr VkAccessFlags ATTACHMENT_WRITES =
        VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    if ((src_stages & ~ATTACHMENT_STAGES) == 0 && src_stages != 0 &&
        (src_access & ~ATTACHMENT_WRITES) == 0) {
        dst_stages = VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                     VK_PIPELINE_STAGE_TRANSFER_BIT;
        dst_access = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                     VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                     VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT |
                     VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT |
                     VK_ACCESS_TRANSFER_WRITE_BIT;
        return;
    }
    dst_stages = ALL_STAGES;
    dst_access = ALL_ACCESS;
}
constexpr u64 UNTILE_GPU_MIN_BYTES = u64{64} << 10;
constexpr size_t MaxPresentSignals = 15;

bool IsTimestampReport(const VC::ReportCounterPayload& p) {
    return p.counter_type == CounterType::Timestamp || p.counter_type == CounterType::TimestampTop;
}

u32 Mip(u32 size, u32 level) {
    return (std::max)(size >> level, 1u);
}

u32 CeilDiv(u32 value, u32 divisor) {
    return (value + divisor - 1) / divisor;
}

struct LevelExtent {
    u32 width;
    u32 height;
    u32 depth;
};

LevelExtent ExtentOfLevel(const Storage& s, u32 level) {
    return {
        Mip(s.extent.width, level),
        Mip(s.extent.height, level),
        s.type == VK_IMAGE_TYPE_3D ? Mip(s.extent.depth, level) : 1u,
    };
}

VkImageAspectFlags TransferAspect(const Storage& s) {
    if (s.host.depth) {
        return VK_IMAGE_ASPECT_DEPTH_BIT;
    }
    if (s.host.stencil) {
        return VK_IMAGE_ASPECT_STENCIL_BIT;
    }
    return VK_IMAGE_ASPECT_COLOR_BIT;
}

VkImageAspectFlags CopyAspect(const Storage& s) {
    if (s.host.depth && s.host.stencil) {
        return VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
    }
    return TransferAspect(s);
}

struct ClearHolder {
    vk::ImageView view;
    vk::Framebuffer framebuffer;
};

struct StagingRange {
    VkBuffer buffer;
    u64 offset;
    u8* pointer;
};

struct CopyGeometry {
    std::vector<VkBufferImageCopy> regions;
    u64 span{};
    bool padded{};
};

class Recorder final : public DrawHost {
public:
    Recorder(Context::Impl& impl_, u32 queue_index_, InFlight& flight_, bool present = false)
        : impl{impl_}, queue_index{queue_index_}, flight{flight_},
          queue{impl_.GetQueue(queue_index_)}, draw{impl_.GetDrawContext(queue_index_)},
          command_dispatch{present ? impl_.dld : CommandStream::Dispatch(impl_.dld)} {
        if (impl.gpu_profiler && !flight.gpu_prof) {
            flight.gpu_prof = impl.gpu_profiler->NewFlight(present);
            if (flight.gpu_prof) {
                flight.gpu_prof->seq = flight.seq;
                if (impl.costsplit) {
                    if (const auto& slot = impl.costsplit->Current()) {
                        flight.gpu_prof->costsplit_slot = static_cast<s64>(slot->index);
                        flight.gpu_prof->costsplit_measured = slot->measured;
                    }
                }
            }
        }
        BeginSegment();
        ApplyPendingStandins();
        draw.BeginSubmission(*this, EmptySubmission());
    }

    static const VC::Submission& EmptySubmission() {
        static const VC::Submission empty{};
        return empty;
    }

    void BindSubmission(const VC::Submission& submission) {
        draw.BeginSubmission(*this, submission);
    }

    ~Recorder() {
        FinishGuestCopies();
        if (!finished) {
            Abort();
        }
    }

    bool RecordList(std::span<const u64> list, size_t start, size_t& stop, bool& release);
    [[nodiscard]] u64 RecordsReplayed() const {
        return records_replayed;
    }
    void Suspend();
    void LogOp(VC::Op op, const void* payload, size_t payload_size);
    u32 op_log_count{0};
    std::filesystem::path gpu_capture_png;
    void WatchSnapshot(std::string tag, u64 peek_address = 0, u32 size_override = 0);
    [[nodiscard]] bool RecordPresent(Texture& texture, Frame& frame, std::vector<Frame*>& generated,
                                     const VideoCommon::Nvn::PresentCrop& window_crop,
                                     u32 window_origin);
    VkImage RawPresentCopy(Storage& s, VkFormat raw_format, bool sampled = false);
    void RecordDebugRawPresent(InFlight::Capture& capture, Storage& s, const Storage& guest,
                               const PixelRect& crop);
    struct PictureReadback {
        vk::Image image;
        vk::Buffer buffer;
        Picture picture;
    };
    PictureReadback CreatePictureReadback(const Frame& frame, u32 width, u32 height);
    void RecordPictureReadback(PictureReadback& readback, VkImage source,
                               VkImageLayout source_layout, const PixelRect& source_rect,
                               VkFilter filter, const PixelRect& target, bool flip_y = false);
    void Finish(std::span<const VkSemaphore> binary_signals);
    void SetLookahead(const VC::Submission& submission, size_t list) {
        lookahead_submission = &submission;
        lookahead_list = list;
    }

    Context::Impl& HostImpl() override {
        return impl;
    }
    InFlight& HostFlight() override {
        return flight;
    }
    vk::CommandBuffer HostCmd() override {
        return Cmd();
    }
    void HostFlushBarrier() override {
        FlushPending(true);
    }
    void HostBarrierBeforePass() override {
        if (impl.draw_resources->Cache().SyncDiet()) {
            FlushPending(true);
        }
    }
    void HostMarkWritten() override {
        MarkWritten(ALL_STAGES, ALL_WRITES);
    }
    void HostMarkPassWritten(bool has_color, bool has_depth, bool shader_writes) override {
        VkPipelineStageFlags stages = 0;
        VkAccessFlags access = 0;
        if (has_color) {
            stages |= VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
            access |= VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        }
        if (has_depth) {
            stages |= VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                      VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
            access |= VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        }
        if (shader_writes) {
            stages |= VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT;
            access |= VK_ACCESS_SHADER_WRITE_BIT;
        }
        if (stages != 0) {
            MarkWritten(stages, access);
        }
    }
    void HostMarkTransferWritten() override {
        MarkWritten(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
    }
    void HostMarkDispatchWritten() override {
        dispatch_writes_pending = true;
    }
    void HostFlushBarrierBeforeDispatch() override {
        if (barrier_pending || tracked_buffer_writes_pending || !buffer_ops.Empty()) {
            MemoryBarrier(true);
            return;
        }
        if (!dispatch_writes_pending) {
            return;
        }
        impl.stats.dispatch_barriers_left.fetch_add(1, std::memory_order_relaxed);
        if (!impl.dispatch_order_by_barriers) {
            MemoryBarrier(true);
        }
    }
    u32 HostBarrierMerge() const override {
        return impl.barrier_merge;
    }
    void HostBeginBufferOp(std::span<const BufferAccess> accesses) override {
        if ((impl.barrier_merge & BARRIER_MERGE_BUFFERS) == 0) {
            FlushPending(true);
            return;
        }
        if (barrier_pending || dispatch_writes_pending) {
            MemoryBarrier(true);
            impl.stats.barrier_merge_ops_unknown_writes.fetch_add(1, std::memory_order_relaxed);
        } else if (buffer_ops.Conflicts(accesses)) {
            if (deferred_barrier.pending) {
                MemoryBarrier(true);
            } else {
                const VkMemoryBarrier barrier{
                    .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                    .pNext = nullptr,
                    .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                    .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT |
                                     VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                };
                segments.back().cmd.PipelineBarrier(
                    VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                    barrier);
                buffer_ops.Clear();
                tracked_buffer_writes_pending = true;
            }
            impl.stats.barrier_merge_ops_hazard.fetch_add(1, std::memory_order_relaxed);
        } else if (buffer_ops.Empty()) {
            impl.stats.barrier_merge_ops_clean.fetch_add(1, std::memory_order_relaxed);
        } else {
            impl.stats.barrier_merge_ops_left_out.fetch_add(1, std::memory_order_relaxed);
        }
        buffer_ops.Note(accesses);
    }
    void HostEndBufferOp() override {
        if ((impl.barrier_merge & BARRIER_MERGE_BUFFERS) == 0) {
            MarkWritten(VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                        VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        }
    }
    void HostNeedHostReadBarrier() override {
        host_barrier_needed = true;
    }
    void HostTransition(Storage& storage, VkImageLayout layout) override {
        const std::pair<Storage*, VkImageLayout> image{&storage, layout};
        PrepareImagesSpan(std::span{&image, 1}, {}, true, true);
    }
    void HostTransitionMany(std::span<const std::pair<Storage*, VkImageLayout>> images,
                            bool note_writes) override {
        PrepareImagesSpan(images, {}, false, true, note_writes);
    }
    void HostNoteImageWrite(Storage& storage) override {
        NoteGpuWrite(storage);
    }
    void HostNoteTouched(const std::shared_ptr<Storage>& storage) override {
        NoteTouched(storage);
    }
    bool HostEnsureContents(Storage& storage, bool will_overwrite,
                            const char* caller = "DrawOrDispatch") override {
        return EnsureContentsAs(caller, storage, will_overwrite);
    }
    bool HostEnsureAttachmentContents(Storage& storage) override;
    bool HostUpgradeImageCaps(Storage& storage, bool need_storage,
                              bool need_unrestricted_formats) override {
        return UpgradeImageCaps(storage, need_storage, need_unrestricted_formats);
    }
    [[nodiscard]] bool HostIsCpuReadablePool(const Storage& storage) const override {
        return IsCpuReadablePool(storage);
    }
    bool HostNeedsCommands(Storage& storage, bool will_overwrite) override {
        storage.last_used_seq = flight.seq;
        storage.last_used_present = impl.stats.presents.load(std::memory_order_relaxed);
        return impl.StorageNeedsCommands(storage, will_overwrite, flight.seq);
    }
    bool HostNeedsNativeUpdate(Storage& storage) override {
        storage.last_used_seq = flight.seq;
        storage.last_used_present = impl.stats.presents.load(std::memory_order_relaxed);
        return impl.StorageNeedsCommands(storage, false, flight.seq, true);
    }
    bool HostPrepareScaledTarget(Storage& native) override {
        return PrepareScaledTarget(native);
    }
    void HostMakeNativeCurrent(Storage& storage) override {
        MakeNativeCurrent(storage);
    }
    bool HostResolvePoolRange(u64 address, u64 size, Pool*& pool, u64& offset,
                              std::string_view op) override {
        return ResolvePoolRange(address, size, pool, offset, op, false, false);
    }
    bool HostHasLinearWritebacks() const override {
        return !linear_writebacks.empty();
    }
    std::span<const u64> HostRecordsAhead() override {
        return next_record < current_list.size() ? current_list.subspan(next_record)
                                                 : std::span<const u64>{};
    }
    std::span<const std::vector<u64>> HostFollowingLists() override {
        if (lookahead_submission == nullptr) {
            return {};
        }
        return std::span{lookahead_submission->lists}.subspan(lookahead_list + 1);
    }
    void HostUploadRange(Pool& pool, u64 offset, u64 size) override {
        UploadRange(pool, offset, size);
    }
    void HostUploadRanges(std::span<const MirrorUploadSpan> ranges) override {
        UploadRanges(ranges);
    }
    bool HostMirrorNeedsUpload(Pool& pool, u64 offset, u64 size) override {
        return MirrorNeedsUpload(pool, offset, size);
    }
    bool HostMirrorHasPendingGpuWrites(Pool& pool, u64 offset, u64 size) override {
        return MirrorHasPendingGpuWrites(pool, offset, size);
    }
    void HostNotePoolWrite(Pool& pool, u64 offset, u64 size) override {
        NotePoolWrite(pool, offset, size);
    }
    void HostNoteDirectPoolWrite(Pool& pool, u64 offset, u64 size) override {
        NotePoolWrite(pool, offset, size, true, 0, 0, 0, false, true);
    }
    void HostNoteMirrorWriteBack(Pool& pool, u64 offset, u64 size) override {
        NotePoolWrite(pool, offset, size, false);
    }
    void HostNoteRawGlobalWrite(bool written_through) override {
        ClearPrefetchedConditions(true);
        host_barrier_needed = true;
        flight.raw_writes = true;
        if (!written_through) {
            flight.raw_writes_unaliased = true;
        }
        impl.uniform_snapshots.NoteRawWrite(impl.raw_table.generation, impl.raw_table.entries,
                                            flight.seq);
        if (!impl.raw_table.mirror_pools.empty()) {
            ++impl.mirror_raw_write_epoch;
        }
    }
    void HostNoteShadowedWrite(const Pool& pool, u64 offset, u64 size) override {
        impl.NoteNonInlinePoolWrite(pool.address + offset, size, flight.seq);
        condition_prefetch.Invalidate(pool, offset, size);
        impl.uniform_snapshots.NoteWrite(pool.address + offset, pool.address + offset + size,
                                         flight.seq);
    }
    void HostUnsupported(std::string_view op, const std::string& reason) override {
        Unsupported(op, reason);
    }
    void HostFailed(std::string_view op, const std::string& reason) override {
        Failed(op, reason);
    }
    bool HostBeginRenderCondition() override {
        return BeginRenderCondition();
    }
    void HostEndRenderCondition() override {
        EndRenderCondition();
    }
    bool HostConditional() const override {
        return render_state == RenderState::Conditional;
    }
    bool HostSuspendCondition() override {
        if (!condition_open) {
            return false;
        }
        impl.counters_engine->EndConditional(Cmd());
        condition_open = false;
        return true;
    }
    void HostResumeCondition() override {
        impl.counters_engine->BeginConditional(Cmd(), condition_slot);
        condition_open = true;
    }
    void HostBeforeDraw() override {
        if (queue.occlusion_counting && !occlusion && InPassCounters()) {
            occlusion = impl.counters_engine->BeginOcclusion(Cmd(), Counters());
        }
    }
    void HostPassEnding() override {
        if (occlusion && InPassCounters()) {
            impl.counters_engine->EndOcclusion(Cmd(), Counters(), *occlusion);
            counter_batch.AddQuery(*occlusion);
            occlusion.reset();
        }
    }
    void HostPassEnded() override {
        ordered_reports = counter_batch.reports.size();
        if (!counter_batch.Room(CounterBatch::MAX_EVENTS / 2)) {
            ResolveCounterBatch();
        }
    }
    void HostPauseCounting() override {
        if (!InPassCounters()) {
            FoldOcclusion();
        }
    }
    bool HostReportPending(const Pool& pool, u64 offset, u64 size,
                           bool ordered_only = false) override {
        return counter_batch.Writes(&pool, offset, size,
                                    ordered_only ? ordered_reports : ~size_t{0});
    }
    bool HostReportsPending() override {
        return counter_batch.HasReports();
    }
    bool HostOrderedReportsPending() override {
        return ordered_reports != 0;
    }
    void HostMarkReportsOrdered() override {
        ordered_reports = counter_batch.reports.size();
    }
    void HostResolveCounterBatch() override {
        ResolveCounterBatch();
    }
    void HostDumpImage(Storage& storage, u32 level, u32 layer, VkImageAspectFlags aspect,
                       Debug::PendingDump dump) override {
        const u32 bytes = Debug::PixelBytes(dump.format, aspect);
        if (!storage.image || bytes == 0) {
            return;
        }
        dump.width = (std::max)(storage.extent.width >> level, 1u);
        dump.height = (std::max)(storage.extent.height >> level, 1u);
        dump.aspect = aspect;
        InFlight::Dump entry;
        entry.buffer =
            impl.CreateHostBuffer(static_cast<VkDeviceSize>(dump.width) * dump.height * bytes,
                                  VK_BUFFER_USAGE_TRANSFER_DST_BIT, MemoryUsage::Download);
        PrepareImages({{&storage, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL}});
        FlushPending();
        const bool is_3d = storage.type == VK_IMAGE_TYPE_3D;
        const VkBufferImageCopy region{
            .bufferOffset = 0,
            .bufferRowLength = 0,
            .bufferImageHeight = 0,
            .imageSubresource = {aspect, level, is_3d ? 0u : layer, 1},
            .imageOffset = {0, 0, is_3d ? static_cast<s32>(layer) : 0},
            .imageExtent = {dump.width, dump.height, 1},
        };
        Cmd().CopyImageToBuffer(*storage.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, *entry.buffer,
                                region);
        MarkWritten(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
        host_barrier_needed = true;
        entry.info = std::move(dump);
        flight.dumps.push_back(std::move(entry));
    }
    void HostDebugCaptureImage(Storage& storage, u32 level, u32 layer, VkImageAspectFlags aspect,
                               std::shared_ptr<DebugCaptureFrame> frame, size_t index,
                               size_t bytes) override {
        if (!storage.image || !frame || bytes == 0) {
            if (frame) {
                frame->FailReadback(index);
            }
            return;
        }
        InFlight::DebugImage entry;
        entry.buffer = impl.CreateHostBuffer(bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                             MemoryUsage::Download);
        PrepareImages({{&storage, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL}});
        FlushPending();
        const bool is_3d = storage.type == VK_IMAGE_TYPE_3D;
        const VkBufferImageCopy region{
            .bufferOffset = 0,
            .bufferRowLength = 0,
            .bufferImageHeight = 0,
            .imageSubresource = {aspect, level, is_3d ? 0u : layer, 1},
            .imageOffset = {0, 0, is_3d ? static_cast<s32>(layer) : 0},
            .imageExtent = {(std::max)(storage.extent.width >> level, 1u),
                            (std::max)(storage.extent.height >> level, 1u), 1},
        };
        Cmd().CopyImageToBuffer(*storage.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                *entry.buffer, region);
        MarkWritten(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
        host_barrier_needed = true;
        entry.frame = std::move(frame);
        entry.index = index;
        entry.bytes = bytes;
        flight.debug_images.push_back(std::move(entry));
    }
    void HostDebugCaptureBuffers(std::span<const DebugBufferCopy> copies,
                                 std::shared_ptr<DebugCaptureFrame> frame) override {
        if (!frame || copies.empty()) {
            return;
        }
        u64 total = 0;
        InFlight::DebugBuffer entry;
        std::vector<VkBufferCopy> regions;
        std::vector<VkBuffer> sources;
        for (const DebugBufferCopy& copy : copies) {
            if (copy.buffer == VK_NULL_HANDLE || copy.size == 0) {
                frame->FailReadback(copy.index);
                continue;
            }
            entry.slices.emplace_back(copy.index, total, copy.size);
            regions.push_back({.srcOffset = copy.offset, .dstOffset = total, .size = copy.size});
            sources.push_back(copy.buffer);
            total += (copy.size + 15) & ~u64{15};
        }
        if (regions.empty()) {
            return;
        }
        entry.buffer =
            impl.CreateHostBuffer(total, VK_BUFFER_USAGE_TRANSFER_DST_BIT, MemoryUsage::Download);
        MarkWritten(ALL_STAGES, ALL_WRITES);
        FlushPending();
        for (size_t i = 0; i < regions.size(); ++i) {
            Cmd().CopyBuffer(sources[i], *entry.buffer, regions[i]);
        }
        MarkWritten(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
        FlushPending();
        host_barrier_needed = true;
        entry.frame = std::move(frame);
        flight.debug_buffers.push_back(std::move(entry));
    }
    void HostDumpTexture(Storage& storage, const DiagTextures::Job& job) override {
        constexpr u64 MaxFlightBytes = u64{256} << 20;
        if (!storage.image || !storage.contents_valid) {
            DiagTextures::Skip(job, "the texture had no contents when its pass ended");
            return;
        }
        if (storage.samples != VK_SAMPLE_COUNT_1_BIT) {
            DiagTextures::Skip(job, "multisampled: not captured");
            return;
        }
        const VkImageAspectFlags aspect = TransferAspect(storage);
        if (aspect == VK_IMAGE_ASPECT_STENCIL_BIT) {
            DiagTextures::Skip(job, "stencil-only: not captured");
            return;
        }
        const u32 width = storage.extent.width;
        const u32 height = storage.extent.height;
        DiagTextures::Readback readback{};
        readback.epoch = job.epoch;
        readback.slot = job.slot;
        readback.format = storage.host.format;
        readback.aspect = aspect;
        readback.width = width;
        readback.height = height;
        readback.pixel_format = storage.host.pixel_format;
        u64 size = 0;
        if (const u32 bytes = Debug::PixelBytes(storage.host.format, aspect); bytes != 0) {
            size = static_cast<u64>(width) * height * bytes;
        } else if (const u32 bc_bytes = BcStandinBlockBytes(storage.host); bc_bytes != 0) {
            const bool srgb = VideoCore::Surface::IsPixelFormatSRGB(storage.host.pixel_format);
            readback.bcn = true;
            using VideoCore::Surface::PixelFormat;
            switch (BcStandinOf(storage.host)) {
            case AstcStandin::Bc1:
                readback.pixel_format = srgb ? PixelFormat::BC1_RGBA_SRGB : PixelFormat::BC1_RGBA_UNORM;
                break;
            case AstcStandin::Bc7:
                readback.pixel_format = srgb ? PixelFormat::BC7_SRGB : PixelFormat::BC7_UNORM;
                break;
            case AstcStandin::Bc4:
                readback.pixel_format = PixelFormat::BC4_UNORM;
                readback.luminance = true;
                break;
            case AstcStandin::Bc5:
                readback.pixel_format = PixelFormat::BC5_UNORM;
                readback.luminance = true;
                break;
            default:
                readback.pixel_format = srgb ? PixelFormat::BC3_SRGB : PixelFormat::BC3_UNORM;
                break;
            }
            size = BcBlocksSize(width, height, 1, bc_bytes);
        } else if (VideoCore::Surface::IsPixelFormatBCn(storage.host.pixel_format)) {
            const BlockInfo block = FormatBlockInfo(storage.desc.format);
            if (block.bytes == 0) {
                DiagTextures::Skip(job, "block layout unknown: not captured");
                return;
            }
            readback.bcn = true;
            size = static_cast<u64>(CeilDiv(width, block.width)) * CeilDiv(height, block.height) *
                   block.bytes;
        } else {
            DiagTextures::Skip(job, fmt::format("host format {} cannot be converted: not captured",
                                                static_cast<s32>(storage.host.format)));
            return;
        }
        if (flight.texture_dump_bytes + size > MaxFlightBytes) {
            DiagTextures::Skip(job, "readback budget of the submission exceeded: not captured");
            return;
        }
        flight.texture_dump_bytes += size;
        InFlight::TextureDump entry;
        entry.buffer =
            impl.CreateHostBuffer(size, VK_BUFFER_USAGE_TRANSFER_DST_BIT, MemoryUsage::Download);
        PrepareImages({{&storage, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL}});
        FlushPending();
        const VkBufferImageCopy region{
            .bufferOffset = 0,
            .bufferRowLength = 0,
            .bufferImageHeight = 0,
            .imageSubresource = {aspect, 0, 0, 1},
            .imageOffset = {0, 0, 0},
            .imageExtent = {width, height, 1},
        };
        Cmd().CopyImageToBuffer(*storage.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, *entry.buffer,
                                region);
        MarkWritten(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
        host_barrier_needed = true;
        entry.info = readback;
        flight.texture_dumps.push_back(std::move(entry));
    }
    bool HostUploadEarlySubmitDue() const override {
        const Debug::Config& config = Debug::Get();
        if (config.early_interval_us == 0 || !impl.options.early_submit || finished ||
            condition_open || draw.PassOpen() || draw.HasShadows()) {
            return false;
        }
        const auto now = std::chrono::steady_clock::now();
        const u64 elapsed = static_cast<u64>(
            std::chrono::duration_cast<std::chrono::microseconds>(now - piece_start).count());
        return elapsed >= (std::max<u64>)(config.early_interval_us, 4000);
    }
    void HostSubmitUploadPiece() override {
        SubmitPiece(false);
        impl.FlushSubmitBatchAsync();
        ++early_pieces;
        impl.stats.early_submits.fetch_add(1, std::memory_order_relaxed);
        if (Debug::Timeline()) {
            Debug::TimelineEvent("piece", flight.seq);
        }
    }
    [[nodiscard]] bool BeginRenderCondition();
    void EndRenderCondition();

private:
    struct Segment {
        VkCommandBuffer raw{};
        std::unique_ptr<vk::CommandBuffer::ComputeBinding> compute_binding;
        vk::CommandBuffer cmd;
        bool ended{};
        bool has_gpu_work{false};
        bool has_gpu_span{false};
        std::vector<VkSemaphore> wait_semaphores;
        std::vector<u64> wait_values;
        u64 signal_value{};
        u32 prof_begin{GpuProf::NONE};
    };

    vk::CommandBuffer Cmd() {
        if (deferred_barrier.pending) {
            EmitDeferredBarrier();
        }
        if (!in_segment_end) {
            segments.back().has_gpu_work = true;
        }
        return segments.back().cmd;
    }

    void BeginSegment(bool keep_shadows = false);
    void EndSegment(bool flush_shadows = true);
    void Abort();

    void EndDrawPass(BreakCause cause = BreakCause::OtherOp) {
        draw.EndPass(cause);
        FlushDeferredReports();
    }
    void FlushDeferredReports();
    [[nodiscard]] bool SamplesReportFollows() const;
    void MarkWritten(VkPipelineStageFlags stages, VkAccessFlags access) noexcept {
        barrier_pending = true;
        pending_src_stages |= stages;
        pending_src_access |= access;
    }
    [[nodiscard]] bool DeferredCoversFullTransfer(VkAccessFlags dst_access) const noexcept {
        return deferred_barrier.pending && deferred_barrier.needs_memory &&
               (deferred_barrier.src_stages & ALL_STAGES) == ALL_STAGES &&
               (deferred_barrier.src_access & ALL_WRITES) == ALL_WRITES &&
               (deferred_barrier.dst_stages & (ALL_STAGES | VK_PIPELINE_STAGE_TRANSFER_BIT)) != 0 &&
               ((deferred_barrier.dst_access & dst_access) == dst_access ||
                (deferred_barrier.dst_access & ALL_ACCESS) == ALL_ACCESS);
    }
    void MemoryBarrier(bool defer = false);
    void FlushPending(bool defer = false) {
        if (barrier_pending || dispatch_writes_pending || tracked_buffer_writes_pending ||
            !buffer_ops.Empty()) {
            MemoryBarrier(defer);
        }
    }
    void EmitDeferredBarrier();
    void PrepareImages(std::initializer_list<std::pair<Storage*, VkImageLayout>> images,
                       std::span<const VkImageMemoryBarrier> extra = {}) {
        PrepareImagesSpan(std::span{images.begin(), images.size()}, extra);
    }
    void PrepareImagesSpan(std::span<const std::pair<Storage*, VkImageLayout>> images,
                           std::span<const VkImageMemoryBarrier> extra = {},
                           bool flush_if_none = true, bool defer = false, bool note_writes = true);

    StagingRange AllocStaging(u64 size, u64 alignment);
    void UploadRange(Pool& pool, u64 offset, u64 size);
    void UploadRanges(std::span<const MirrorUploadSpan> ranges);
    bool CollectMirrorUploadParts(Pool& pool, u64 offset, u64 size,
                                  std::vector<std::pair<u64, u64>>& parts);
    bool MirrorNeedsUpload(Pool& pool, u64 offset, u64 size);
    bool MirrorHasPendingGpuWrites(Pool& pool, u64 offset, u64 size);
    u64 GuestPageHash(const Pool& pool, u64 page) const;
    bool MirrorTakeCpuWrites(Pool& pool);
    MirrorWriteCoverage MirrorPageWrites(Pool& pool, u64 page, MirrorWriteCursor& writes);
    void NotePoolWrite(Pool& pool, u64 offset, u64 size, bool invalidate_mirror = true,
                       u64 row_bytes = 0, u64 row_stride = 0, u32 row_count = 0,
                       bool host_timestamp_write = false, bool direct_imported = false);
    void NoteTouched(const std::shared_ptr<Storage>& storage);
    [[nodiscard]] bool HasLinearWritebackOverlapping(const Pool& pool, u64 begin, u64 end) const;
    void FlushLinearWritebacks(const Pool* filter_pool = nullptr, u64 filter_begin = 0,
                               u64 filter_end = 0);
    void WriteReadbacks();

    void Unsupported(std::string_view op, const std::string& reason);
    void Failed(std::string_view op, const std::string& reason);
    void LogOnce(const std::string& message);

    [[nodiscard]] Texture* FindTexture(u64 serial) const;
    bool ResolveRef(const VC::TextureRef& ref, Storage*& storage, std::shared_ptr<Storage>& owner,
                    u32& level, u32& layer, std::string_view op);
    bool ResolvePoolRange(u64 address, u64 size, Pool*& pool, u64& offset, std::string_view op,
                          bool flush_shadows = true, bool resolve_reports = true);
    bool MakeCopyGeometry(const Storage& s, u32 level, u32 layer, const VC::CopyRegion& region,
                          u32 row_stride, u32 image_stride, u64 buffer_offset,
                          CopyGeometry& out, bool mirror_y = false) const;
    bool EnsureContents(Storage& s, bool will_overwrite, bool keep_scaled = false);
    bool EnsureContentsAs(const char* caller, Storage& s, bool will_overwrite,
                          bool keep_scaled = false) {
        const char* const prev = std::exchange(current_overlap_caller, caller);
        const bool ok = EnsureContents(s, will_overwrite, keep_scaled);
        current_overlap_caller = prev;
        return ok;
    }
    bool UpgradeImageCaps(Storage& s, bool need_storage, bool need_unrestricted_formats,
                          bool relocate = false);
    [[nodiscard]] bool IsCpuReadablePool(const Storage& s) const;
    void MakeNativeCurrent(Storage& s);
    bool PrepareScaledTarget(Storage& native);
    [[nodiscard]] Storage& PresentSource(Storage& guest);
    bool CopyTextureScaled(Storage& src, Storage& dst, u32 src_layer, u32 dst_layer, u32 layers,
                           const Rescale::CopyRegion& region, bool dst_covered);
    void NoteGpuWrite(Storage& s);
    void UploadStorage(Storage& s);
    void PauseGpuSpan();
    void ResumeGpuSpan();
    void SyncSparse(Storage& s, bool will_overwrite);
    void UploadSparseImported(Storage& s, const Pool& pool, std::vector<u32>& tiles,
                              const AstcBcTranscoder* transcoder,
                              const AstcGpuDecoder::Level& tile_level);
    bool UploadAstcOnGpu(Storage& s, const UploadPlan& plan, Pool& pool, const u8* data, u64 size);
    bool AstcGpuLevels(const Storage& s, const UploadPlan& plan, u64 input_offset,
                       const AstcGpuDecoder& decoder, std::vector<AstcGpuDecoder::Level>& levels);
    bool UploadAstcBcOnGpu(Storage& s, const UploadPlan& plan, Pool& pool, const u8* data,
                           u64 size);
    void UploadBcFromStaging(Storage& s, const UploadPlan& plan, const StagingRange& staging);
    BcUploadTimes* BcTimes();
    BcUploadTimes* BeginBcUpload(const Storage& s);
    void EndBcUpload(BcUploadTimes* times);
    bool RecordAstcBc(Storage& s, const AstcBcTranscoder& transcoder, VkDescriptorBufferInfo input,
                      std::span<const AstcGpuDecoder::Level> levels, std::span<const BcChunk> chunks);
    bool RecordBcUpload(Storage& s, std::span<const BcChunk> chunks, bool guest_contents,
                        const std::function<void(const BcChunk&, BcScratch&)>& fill);
    bool RefitStandin(Storage& s, const u8* data, u64 size);
    bool PinStandin(Storage& s, std::string_view op);
    bool Restandin(Storage& s, AstcStandin standin, bool deferred = false);
    void ApplyPendingStandins();
    bool UploadUntileOnGpu(Storage& s, const UploadPlan& plan, Pool& pool, const u8* data,
                           u64 size);
    void VerifyAstcGpu(Storage& s, const UploadPlan& plan, const u8* data, u64 size);
    void RefreshFromGuest(Storage& s);
    void ResolveOverlaps(Storage& s);
    bool TransferOverlap(Storage& source, Storage& destination);
    bool TransferOverlapBytes(Storage& source, Storage& destination, const char*& why);
    bool TransferOverlapBytesBatch(std::span<Storage* const> sources, Storage& destination,
                                   const char*& why);
    VkBuffer AcquireAliasScratch(u64 total, bool& needs_reuse_barrier);
    VkBuffer AcquireUntileScratch(u64 total);
    bool DecodeBufferToTexture(Storage& s, u32 level, u32 layer,
                               const VC::CopyBufferTexturePayload& p, Pool& pool, u64 offset);

    void ClearTexture(const VC::ClearTexturePayload& p);
    void ClearTexturePartial(Storage& s, u32 level, u32 layer, u32 layer_count, u32 x, u32 y,
                             u32 width, u32 height, const VC::ClearTexturePayload& p);
    void ClearBuffer(const VC::ClearBufferPayload& p);
    void CopyBufferToBuffer(const VC::CopyBufferToBufferPayload& p);
    void CopyBufferToTexture(const VC::CopyBufferTexturePayload& p);
    void CopyTextureToBuffer(const VC::CopyBufferTexturePayload& p);
    void CopyTextureToTexture(const VC::CopyTextureToTexturePayload& p);
    void FenceSync(const VC::FenceSyncPayload& p);
    void WaitSync(const VC::WaitSyncPayload& p);
    void SignalEvent(const VC::SignalEventPayload& p);
    [[nodiscard]] bool WaitEvent(const VC::WaitEventPayload& p, bool& release);
    void ReportValue(const VC::ReportValuePayload& p);
    void ReportCounter(const VC::ReportCounterPayload& p);
    void ResetCounter(const VC::ResetCounterPayload& p);
    void SetRenderCondition(const VC::SetRenderConditionPayload& p);
    void EvaluateConditionOnCpu(Pool& pool_a, u64 offset_a, Pool& pool_b, u64 offset_b, u32 mode);
    void ClearPrefetchedConditions(bool raw_write);
    void PrefetchConditions(u64 address, u32 mode, Pool& pool_a, u64 offset_a, Pool& pool_b,
                            u64 offset_b);
    [[nodiscard]] bool ResolveReportPairQuietly(u64 address, Pool*& pool_a, u64& offset_a,
                                                Pool*& pool_b, u64& offset_b);
    [[nodiscard]] CounterFlight& Counters();
    void FoldOcclusion();
    [[nodiscard]] bool InPassCounters() const noexcept {
        return impl.counters_engine && impl.counters_engine->InPassQueries();
    }
    void ResolveCounterBatch();
    void ResolveCounterBatchIfOverlapping(const Pool& pool, u64 offset, u64 size);
    void ReserveCounterEvents(BreakCause cause);
    [[nodiscard]] bool CounterOpKeepsPass(VC::Op op, const void* payload, size_t payload_size);
    void FlushAndWait();
    [[nodiscard]] u64 SubmitForWait();
    void WaitForSegment(u64 value);
    void SubmitSegments(std::span<const VkSemaphore> binary_signals);
    bool RecordWindowFilter(Texture& texture, VkFormat source_format, const Frame& frame,
                            const PixelRect& crop, const PixelRect& picture,
                            Settings::ScalingFilter filter, WindowKernel kernel, bool flip_y);
    [[nodiscard]] Context::Impl::WindowFilter* PrepareWindowFilter(const Frame& frame,
                                                                   const PixelRect& picture,
                                                                   Settings::ScalingFilter filter,
                                                                   WindowKernel kernel,
                                                                   VkFormat source_format);
    void DrawWindowFilter(Context::Impl::WindowFilter& cached, const Frame& frame, VkImage image,
                          VkImageView view, VkExtent2D extent, const PixelRect& crop,
                          const PixelRect& picture, bool flip_y);
    [[nodiscard]] std::optional<PresentPicture> RecordPresentChain(
        Storage& s, const PresentSettingsView& settings, VkFormat texture_format,
        const Frame& frame, const PixelRect& crop, const PixelRect& picture,
        Settings::ScalingFilter filter, WindowKernel kernel, bool flip_y);
    void WarnUnsupportedPresentPasses(PresentSettingsView settings, bool applied_filter,
                                      bool applied_passes);
    void GenerateFrames(size_t count, const PresentRecording& recording, const Frame& frame,
                        std::vector<Frame*>& generated);
    [[nodiscard]] GpuProf::Tag ProfTexture(GpuProf::Kind kind, u64 serial, u32 count = 0) const;
    [[nodiscard]] static GpuProf::Tag ProfStorage(GpuProf::Kind kind, const Storage& s,
                                                  u64 sub = 0);
    void MaybeSubmitEarly();
    void SubmitPiece(bool flush_shadows = true);

    Context::Impl& impl;
    u32 queue_index;
    InFlight& flight;
    QueueState& queue;
    DrawContext& draw;
    const vk::DeviceDispatch& command_dispatch;

    std::vector<Segment> segments;
    std::vector<std::pair<VkSemaphore, u64>> pending_waits;
    ConditionPrefetch condition_prefetch;
    std::vector<ConditionPrefetch::Entry> prefetch_batch;
    std::vector<CounterEngine::ConditionInput> prefetch_inputs;
    GranuleSet prefetch_written;
    GranuleSet prefetch_keys;
    ConditionLookahead condition_lookahead;
    bool barrier_pending{false};
    VkPipelineStageFlags pending_src_stages{0};
    VkAccessFlags pending_src_access{0};
    bool dispatch_writes_pending{false};
    bool tracked_buffer_writes_pending{false};
    BarrierTracker buffer_ops;
    struct DeferredBarrier {
        bool pending{false};
        bool needs_memory{false};
        VkPipelineStageFlags src_stages{0};
        VkAccessFlags src_access{0};
        VkPipelineStageFlags dst_stages{0};
        VkAccessFlags dst_access{0};
        std::vector<VkImageMemoryBarrier> images;
    } deferred_barrier;
    std::vector<VkImageMemoryBarrier> image_barriers;
    std::vector<std::pair<u64, u64>> mirror_parts_scratch;
    std::vector<std::pair<u64, u64>> mirror_next_parts_scratch;
    struct MirrorBatchPart {
        Pool* pool{};
        u64 begin{};
        u64 end{};
    };
    std::vector<MirrorBatchPart> mirror_batch_scratch;
    std::vector<MirrorUploadSpan> condition_upload_scratch;
    bool host_barrier_needed{false};
    bool segment_signaled{false};
    bool has_sync_fence{false};

    enum class RenderState { Enabled, Disabled, Conditional };
    RenderState render_state{RenderState::Enabled};
    u32 condition_slot{};
    bool condition_open{false};
    std::optional<QueryRef> occlusion;
    CounterBatch counter_batch;
    size_t ordered_reports{0};
    size_t submitted_segments{0};
    std::chrono::steady_clock::time_point piece_start{std::chrono::steady_clock::now()};
    u32 ops_since_check{0};
    u64 records_replayed{0};
    u64 records_at_piece{0};
    bool resumed_wait{false};
    std::vector<VC::SignalPoint> event_deps;
    bool wait_block_noted{false};
    u32 early_pieces{0};
    size_t flushed_arena{0};
    size_t flushed_staging{0};
    SparseStagingBudget sparse_staging_budget;
    struct GuestCopy {
        std::weak_ptr<Storage> storage;
        std::shared_ptr<std::atomic<bool>> failed;
        ParallelTask task;
    };
    std::vector<GuestCopy> guest_copies;
    [[nodiscard]] bool CopyGuestToStaging(Storage& s, u64 address, std::span<u8> staging,
                                          size_t size);
    void FinishGuestCopies();
    std::vector<std::pair<u64, u64>> mirror_pending_writes;
    std::vector<std::pair<VkBuffer, u64>> deferred_zero;
    const VC::Submission* lookahead_submission{};
    size_t lookahead_list{0};
    std::span<const u64> current_list;
    size_t next_record{0};
    bool finished{false};
    bool track_writes{true};
    std::optional<u32> write_level;

    u64 chunk_used{};
    u64 chunk_size{};
    u8* chunk_pointer{};

    u64 download_size{};
    std::vector<InFlight::Readback> readbacks;
    std::unordered_set<Pool*> dirty_pool_set;
    std::vector<std::shared_ptr<Storage>> linear_writebacks;
    std::unordered_set<Storage*> linear_writeback_set;
    std::shared_ptr<ShadowChunk> alias_scratch;
    bool alias_scratch_used{false};
    std::shared_ptr<ShadowChunk> untile_scratch;
    UntileFlightBudget untile_budget;
    bool in_segment_end{false};
    const char* current_overlap_caller{nullptr};
};

void Recorder::BeginSegment(bool keep_shadows) {
    in_segment_end = false;
    Segment segment;
    segment.raw = impl.AcquireCommandBuffer();
    flight.command_buffers.push_back(segment.raw);
    segment.compute_binding = std::make_unique<vk::CommandBuffer::ComputeBinding>();
    segment.cmd = vk::CommandBuffer{segment.raw, command_dispatch, segment.compute_binding.get()};
    segment.cmd.Begin({
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .pNext = nullptr,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
        .pInheritanceInfo = nullptr,
    });
    for (const auto& [semaphore, value] : pending_waits) {
        segment.wait_semaphores.push_back(semaphore);
        segment.wait_values.push_back(value);
    }
    pending_waits.clear();
    segment.signal_value = queue.next_value++;
    if (flight.gpu_prof) {
        segment.prof_begin = flight.gpu_prof->StampSegment(segment.cmd);
    }
    if (impl.counters_engine && impl.counters_engine->WantsGpuSpans()) {
        if (!flight.gpu_spans) {
            flight.gpu_spans = std::make_unique<GpuSpanFlight>();
        }
        impl.counters_engine->BeginGpuSpan(segment.cmd, *flight.gpu_spans, true);
        segment.has_gpu_span = true;
    }
    segments.push_back(std::move(segment));
    pending_src_stages = 0;
    pending_src_access = 0;
    MarkWritten(ALL_STAGES, ALL_WRITES);
    tracked_buffer_writes_pending = false;
    buffer_ops.Clear();
    ClearPrefetchedConditions(false);
    segment_signaled = false;
    draw.OnSegmentBegin(keep_shadows);
}

void Recorder::EndSegment(bool flush_shadows) {
    EndRenderCondition();
    EndDrawPass(BreakCause::SegmentEnd);
    if (flush_shadows || segment_signaled) {
        draw.FlushShadows();
    }
    FlushLinearWritebacks();
    FoldOcclusion();
    ResolveCounterBatch();
    ClearPrefetchedConditions(false);
    in_segment_end = true;
    if (deferred_barrier.pending) {
        EmitDeferredBarrier();
    }
    if (flight.gpu_prof) {
        flight.gpu_prof->EndOps(segments.back().cmd);
    }
    Segment& segment = segments.back();
    if (host_barrier_needed) {
        const VkMemoryBarrier barrier{
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = ALL_WRITES,
            .dstAccessMask = VK_ACCESS_HOST_READ_BIT | VK_ACCESS_HOST_WRITE_BIT,
        };
        segment.cmd.PipelineBarrier(ALL_STAGES, VK_PIPELINE_STAGE_HOST_BIT, 0, barrier);
        host_barrier_needed = false;
    }
    if (flight.gpu_prof) {
        const u32 end = flight.gpu_prof->StampSegment(segment.cmd);
        flight.gpu_prof->Add(segment.prof_begin, end, GpuProf::Tag{.kind = GpuProf::Kind::Segment});
    }
    if (segment.has_gpu_span) {
        impl.counters_engine->EndGpuSpan(segment.cmd, *flight.gpu_spans);
    }
    if (impl.async_submit && CommandStream::Active() && &command_dispatch != &impl.dld) {
        impl.DeferEndCommandBuffer(segment.raw);
    } else {
        CommandStream::Drain();
        segment.cmd.End();
    }
    segment.ended = true;
    in_segment_end = false;
}

void Recorder::Abort() {
    finished = true;
    deferred_barrier = {};
    try {
        EndRenderCondition();
        draw.DiscardPendingClears();
        draw.EndPass();
    } catch (...) {
    }
    draw.EndSubmission();
    if (!segments.empty() && !segments.back().ended) {
        if (condition_open) {
            impl.counters_engine->EndConditional(Cmd());
            condition_open = false;
        }
        if (occlusion) {
            impl.counters_engine->EndOcclusion(Cmd(), Counters(), *occlusion);
            occlusion.reset();
        }
        counter_batch.Clear();
        ordered_reports = 0;
    }
    for (Segment& segment : segments) {
        if (!segment.ended) {
            CommandStream::Drain();
            void(impl.dld.vkEndCommandBuffer(segment.raw));
            segment.ended = true;
        }
    }
    CommandStream::Drain();
    void(impl.SettleDeferredSubmits());
    std::erase_if(impl.submit_batch.entries,
                  [&](const Context::Impl::SubmitBatch::Entry& e) { return e.flight_seq == flight.seq; });
    if (std::ranges::none_of(impl.submit_batch.entries,
                             [](const auto& entry) { return entry.has_gpu_work; })) {
        impl.submit_batch.ready_since = {};
    }
    std::erase_if(impl.submit_batch.marks,
                  [&](const Context::Impl::SubmitBatch::Mark& m) { return m.flight == &flight; });
    if (flight.gpu_submitted_value != 0) {
        const VkSemaphore semaphore = *queue.timeline;
        const u64 value = flight.gpu_submitted_value;
        const VkSemaphoreWaitInfo wait_info{
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
            .pNext = nullptr,
            .flags = 0,
            .semaphoreCount = 1,
            .pSemaphores = &semaphore,
            .pValues = &value,
        };
        void(impl.dld.vkWaitSemaphores(impl.logical, &wait_info, 5'000'000'000ull));
    }
    for (const auto& storage : flight.touched) {
        storage->current_layout = VK_IMAGE_LAYOUT_UNDEFINED;
        impl.NoteBindlessLayoutDirty(*storage);
    }
    impl.ErasePendingPoolWritesForSeq(flight.seq);
    impl.MirrorInvalidateAll();
    for (Pool* pool : dirty_pool_set) {
        std::scoped_lock lock{pool->dirty_mutex};
        for (const Pool::Dirty& d : pool->gpu_dirty) {
            if (d.seq != flight.seq || pool->mirror_pages.empty() || d.begin >= pool->size) {
                continue;
            }
            const u64 end = (std::min)(d.end, pool->size);
            for (u64 page = d.begin / Pool::MIRROR_PAGE; page * Pool::MIRROR_PAGE < end; ++page) {
                Pool::MirrorPage& mp = pool->mirror_pages[static_cast<size_t>(page)];
                mp.valid = false;
                mp.hash_valid = false;
                pool->SetMirrorPageTrusted(static_cast<size_t>(page), false);
                mp.checked = 0;
            }
        }
        std::erase_if(pool->gpu_dirty, [&](const Pool::Dirty& d) { return d.seq == flight.seq; });
    }
    for (const std::shared_ptr<Storage>& storage : linear_writebacks) {
        if (storage->linear_writeback_seq == flight.seq) {
            storage->linear_writeback_seq = 0;
        }
    }
    linear_writebacks.clear();
    linear_writeback_set.clear();
    readbacks.clear();
}

void Recorder::MemoryBarrier(bool defer) {
    VkPipelineStageFlags src_stages = 0;
    VkAccessFlags src_access = 0;
    if (barrier_pending) {
        src_stages |= pending_src_stages;
        src_access |= pending_src_access;
    }
    if (dispatch_writes_pending) {
        src_stages |= VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        src_access |= VK_ACCESS_SHADER_WRITE_BIT;
    }
    if (tracked_buffer_writes_pending || !buffer_ops.Empty()) {
        src_stages |= VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        src_access |= VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    }
    if (src_stages == 0) {
        src_stages = ALL_STAGES;
        src_access = ALL_WRITES;
    }
    VkPipelineStageFlags dst_stages = 0;
    VkAccessFlags dst_access = 0;
    ConsumerForSrc(src_stages, src_access, dst_stages, dst_access);

    const bool adjacent = (impl.barrier_merge & BARRIER_MERGE_ADJACENT) != 0;
    if (adjacent && (defer || deferred_barrier.pending)) {
        if (deferred_barrier.pending) {
            impl.stats.barrier_merge_folded.fetch_add(1, std::memory_order_relaxed);
        }
        deferred_barrier.pending = true;
        deferred_barrier.needs_memory = true;
        deferred_barrier.src_stages |= src_stages;
        deferred_barrier.src_access |= src_access;
        deferred_barrier.dst_stages |= dst_stages;
        deferred_barrier.dst_access |= dst_access;
    } else {
        const VkMemoryBarrier barrier{
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = src_access,
            .dstAccessMask = dst_access,
        };
        Cmd().PipelineBarrier(src_stages, dst_stages, 0, barrier);
    }
    barrier_pending = false;
    pending_src_stages = 0;
    pending_src_access = 0;
    impl.stats.memory_barriers.fetch_add(1, std::memory_order_relaxed);
    dispatch_writes_pending = false;
    tracked_buffer_writes_pending = false;
    buffer_ops.Clear();
}

void Recorder::EmitDeferredBarrier() {
    const VkPipelineStageFlags src_stages =
        deferred_barrier.src_stages ? deferred_barrier.src_stages
                                    : VkPipelineStageFlags{VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT};
    const VkPipelineStageFlags dst_stages =
        deferred_barrier.dst_stages ? deferred_barrier.dst_stages
                                    : VkPipelineStageFlags{VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT};
    const bool needs_memory = deferred_barrier.needs_memory;
    const VkAccessFlags src_access = deferred_barrier.src_access;
    const VkAccessFlags dst_access = deferred_barrier.dst_access;
    deferred_barrier.pending = false;
    deferred_barrier.needs_memory = false;
    deferred_barrier.src_stages = 0;
    deferred_barrier.src_access = 0;
    deferred_barrier.dst_stages = 0;
    deferred_barrier.dst_access = 0;
    if (needs_memory) {
        const VkMemoryBarrier memory_barrier{
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = src_access,
            .dstAccessMask = dst_access,
        };
        segments.back().cmd.PipelineBarrier(src_stages, dst_stages, 0, memory_barrier, {},
                                            deferred_barrier.images);
    } else if (!deferred_barrier.images.empty()) {
        segments.back().cmd.PipelineBarrier(src_stages, dst_stages, 0, {}, {},
                                            deferred_barrier.images);
    }
    deferred_barrier.images.clear();
    impl.stats.barrier_merge_emitted.fetch_add(1, std::memory_order_relaxed);
}

void Recorder::NoteTouched(const std::shared_ptr<Storage>& storage) {
    flight.RetainStorage(storage);
}

void Recorder::PrepareImagesSpan(std::span<const std::pair<Storage*, VkImageLayout>> images,
                                 std::span<const VkImageMemoryBarrier> extra, bool flush_if_none,
                                 bool defer, bool note_writes) {
    std::vector<VkImageMemoryBarrier>& barriers = image_barriers;
    barriers.assign(extra.begin(), extra.end());
    VkPipelineStageFlags img_src_stages = 0;
    VkPipelineStageFlags img_dst_stages = 0;
    for (const VkImageMemoryBarrier& barrier : extra) {
        img_src_stages |= (barrier.srcAccessMask == ALL_ACCESS || barrier.srcAccessMask == ALL_WRITES)
                              ? ALL_STAGES
                              : ImageLayoutStages(barrier.oldLayout);
        img_dst_stages |=
            (barrier.dstAccessMask == ALL_ACCESS) ? ALL_STAGES : ImageLayoutStages(barrier.newLayout);
    }
    for (const auto& [storage, layout] : images) {
        if (note_writes && track_writes && (layout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL ||
                             layout == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL ||
                             layout == VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL ||
                             layout == VK_IMAGE_LAYOUT_GENERAL)) {
            NoteGpuWrite(*storage);
        }
        if (storage->current_layout == layout) {
            continue;
        }
        img_src_stages |= ImageLayoutStages(storage->current_layout);
        img_dst_stages |= ImageLayoutStages(layout);
        barriers.push_back(VkImageMemoryBarrier{
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = ImageLayoutSrcAccess(storage->current_layout),
            .dstAccessMask = ImageLayoutDstAccess(layout),
            .oldLayout = storage->current_layout,
            .newLayout = layout,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = *storage->image,
            .subresourceRange{
                .aspectMask = storage->aspect,
                .baseMipLevel = 0,
                .levelCount = VK_REMAINING_MIP_LEVELS,
                .baseArrayLayer = 0,
                .layerCount = VK_REMAINING_ARRAY_LAYERS,
            },
        });
        storage->current_layout = layout;
        if (storage->flip_layout) {
            *storage->flip_layout = layout;
        }
        impl.NoteBindlessLayoutDirty(*storage);
        impl.stats.image_transitions.fetch_add(1, std::memory_order_relaxed);
    }
    if (barriers.empty()) {
        if (flush_if_none) {
            FlushPending(defer);
        }
        return;
    }
    const bool consume_mem =
        flush_if_none &&
        (barrier_pending || dispatch_writes_pending || tracked_buffer_writes_pending ||
         !buffer_ops.Empty());
    VkPipelineStageFlags mem_src_stages = 0;
    VkAccessFlags mem_src_access = 0;
    VkPipelineStageFlags mem_dst_stages = 0;
    VkAccessFlags mem_dst_access = 0;
    if (consume_mem) {
        if (barrier_pending) {
            mem_src_stages |= pending_src_stages;
            mem_src_access |= pending_src_access;
        }
        if (dispatch_writes_pending) {
            mem_src_stages |= VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
            mem_src_access |= VK_ACCESS_SHADER_WRITE_BIT;
        }
        if (tracked_buffer_writes_pending || !buffer_ops.Empty()) {
            mem_src_stages |= VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
            mem_src_access |= VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        }
        if (mem_src_stages == 0) {
            mem_src_stages = ALL_STAGES;
            mem_src_access = ALL_WRITES;
        }
        ConsumerForSrc(mem_src_stages, mem_src_access, mem_dst_stages, mem_dst_access);
    }
    const bool adjacent = (impl.barrier_merge & BARRIER_MERGE_ADJACENT) != 0;
    if (adjacent && extra.empty() && (defer || deferred_barrier.pending)) {
        for (const VkImageMemoryBarrier& barrier : barriers) {
            const auto same = std::ranges::find(deferred_barrier.images, barrier.image,
                                                &VkImageMemoryBarrier::image);
            if (same != deferred_barrier.images.end()) {
                same->newLayout = barrier.newLayout;
                same->dstAccessMask = barrier.dstAccessMask;
            } else {
                deferred_barrier.images.push_back(barrier);
            }
        }
        if (deferred_barrier.pending) {
            impl.stats.barrier_merge_folded.fetch_add(1, std::memory_order_relaxed);
        }
        deferred_barrier.pending = true;
        deferred_barrier.src_stages |= img_src_stages;
        deferred_barrier.dst_stages |= img_dst_stages;
        if (consume_mem) {
            deferred_barrier.needs_memory = true;
            deferred_barrier.src_stages |= mem_src_stages;
            deferred_barrier.src_access |= mem_src_access;
            deferred_barrier.dst_stages |= mem_dst_stages;
            deferred_barrier.dst_access |= mem_dst_access;
        }
    } else {
        const VkPipelineStageFlags call_src =
            (img_src_stages | mem_src_stages)
                ? (img_src_stages | mem_src_stages)
                : VkPipelineStageFlags{VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT};
        const VkPipelineStageFlags call_dst =
            (img_dst_stages | mem_dst_stages)
                ? (img_dst_stages | mem_dst_stages)
                : VkPipelineStageFlags{VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT};
        if (consume_mem) {
            const VkMemoryBarrier memory_barrier{
                .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                .pNext = nullptr,
                .srcAccessMask = mem_src_access,
                .dstAccessMask = mem_dst_access,
            };
            Cmd().PipelineBarrier(call_src, call_dst, 0, memory_barrier, {}, barriers);
        } else {
            Cmd().PipelineBarrier(call_src, call_dst, 0, {}, {}, barriers);
        }
    }
    if (consume_mem) {
        barrier_pending = false;
        pending_src_stages = 0;
        pending_src_access = 0;
        dispatch_writes_pending = false;
        tracked_buffer_writes_pending = false;
        buffer_ops.Clear();
    }
    impl.stats.memory_barriers.fetch_add(1, std::memory_order_relaxed);
}

StagingRange Recorder::AllocStaging(u64 size, u64 alignment) {
    chunk_used = (chunk_used + alignment - 1) / alignment * alignment;
    if (flight.staging.empty() || chunk_used + size > chunk_size) {
        const Common::FrameStats::Scope buffers{Common::FrameStats::Cause::UploadBuffers};
        constexpr u64 CHUNK = Context::Impl::STAGING_CHUNK;
        const u64 new_size = (std::max)((size + CHUNK - 1) / CHUNK * CHUNK, CHUNK);
        flight.staging.push_back(impl.AcquireStaging(new_size));
        chunk_size = flight.staging.back().Mapped().size();
        chunk_pointer = flight.staging.back().Mapped().data();
        chunk_used = 0;
    }
    const StagingRange range{*flight.staging.back(), chunk_used, chunk_pointer + chunk_used};
    chunk_used += size;
    return range;
}

u64 Recorder::GuestPageHash(const Pool& pool, u64 page) const {
    constexpr u64 UNREADABLE = 0x9E3779B97F4A7C15ull;
    const u64 begin = page * Pool::MIRROR_PAGE;
    const u64 length = (std::min)(Pool::MIRROR_PAGE, pool.size - begin);
    const u8* bytes =
        pool.host ? pool.host + begin : impl.GuestPointer(pool.address + begin, length);
    std::array<u8, Pool::MIRROR_PAGE> local;
    if (bytes == nullptr) {
        VC::GuestMemory* memory = impl.guest.load(std::memory_order_acquire);
        if (!memory || !memory->Read(pool.address + begin, local.data(), length)) {
            return UNREADABLE;
        }
        bytes = local.data();
    }
    return Common::CityHash64(reinterpret_cast<const char*>(bytes), static_cast<size_t>(length));
}

bool Recorder::MirrorTakeCpuWrites(Pool& pool) {
    return impl.TakePoolCpuWrites(pool);
}

MirrorWriteCoverage Recorder::MirrorPageWrites(Pool& pool, u64 page, MirrorWriteCursor& writes) {
    if (!writes.snapshot_ready) {
        mirror_pending_writes.clear();
        {
            std::scoped_lock lock{pool.dirty_mutex};
            for (const Pool::Dirty& dirty : pool.gpu_dirty) {
                mirror_pending_writes.emplace_back(dirty.begin, dirty.end);
            }
        }
        MergePendingWrites(mirror_pending_writes);
        writes.snapshot_ready = true;
    }
    if (mirror_pending_writes.empty()) {
        return MirrorWriteCoverage::None;
    }
    const u64 begin = page * Pool::MIRROR_PAGE;
    const u64 end = (std::min)(begin + Pool::MIRROR_PAGE, pool.size);
    return ClassifyMirrorWrites(begin, end, mirror_pending_writes, writes.full_range);
}

bool Recorder::MirrorNeedsUpload(Pool& pool, u64 offset, u64 size) {
    if (pool.backing != Pool::Backing::Mirror || size == 0 || offset >= pool.size) {
        return false;
    }
    if (!pool.buffer || pool.mirror_pages.empty()) {
        impl.EnsureBacking(pool);
        if (!pool.buffer || pool.mirror_pages.empty()) {
            return false;
        }
    }
    const bool tracked = MirrorTakeCpuWrites(pool);
    MirrorWriteCursor writes;
    const u32 stamp = static_cast<u32>(flight.seq) + 1;
    const u64 first = offset / Pool::MIRROR_PAGE;
    const u64 last_page = ((std::min)(offset + size, pool.size) - 1) / Pool::MIRROR_PAGE;
    const bool no_epoch_check = !impl.mario_kart_world || pool.split_runs.empty();
    if (no_epoch_check && pool.MirrorRangeAllTrusted(first, last_page)) {
        impl.stats.mirror_pages_trusted.fetch_add(last_page - first + 1,
                                                  std::memory_order_relaxed);
        return false;
    }
    u64 hashed = 0;
    u64 trusted = 0;
    u64 gpu_owned = 0;
    bool dirty = false;
    u64 arm_first = ~u64{0};
    u64 arm_last = 0;
    const auto flush_arm = [&] {
        if (arm_first != ~u64{0}) {
            impl.ArmPoolMirrorPages(pool, arm_first, arm_last);
            arm_first = ~u64{0};
        }
    };
    for (u64 index = first; index <= last_page; ++index) {
        if (no_epoch_check && (index & 63) == 0 && index + 63 <= last_page &&
            pool.mirror_trusted_bits[static_cast<size_t>(index >> 6)] == ~u64{0}) {
            flush_arm();
            trusted += 64;
            index += 63;
            continue;
        }
        Pool::MirrorPage& page = pool.mirror_pages[static_cast<size_t>(index)];
        const bool current_epoch =
            no_epoch_check ||
            (pool.raw_written_through ? page.raw_epoch >= pool.split_raw_epoch_unaliased_seen
                                      : page.raw_epoch == pool.split_raw_epoch_seen);
        if (page.valid && page.checked == stamp && current_epoch) {
            flush_arm();
            continue;
        }
        if (page.valid && page.trusted && current_epoch) {
            flush_arm();
            ++trusted;
            continue;
        }
        const auto coverage = MirrorPageWrites(pool, index, writes);
        if (coverage == MirrorWriteCoverage::Full) {
            flush_arm();
            const u64 skip_last =
                writes.full_range.second >= pool.size
                    ? last_page
                    : (std::min)(last_page, writes.full_range.second / Pool::MIRROR_PAGE - 1);
            if (skip_last >= index) {
                gpu_owned += skip_last - index + 1;
                index = skip_last;
            } else {
                ++gpu_owned;
            }
            continue;
        }
        const bool settled = tracked && coverage == MirrorWriteCoverage::None;
        const bool hash_fresh =
            page.hash_valid && (!pool.raw_mirror_enabled || !pool.split_runs.empty() || !tracked ||
                                page.raw_epoch == impl.mirror_raw_write_epoch);
        if (page.valid && hash_fresh) {
            if (settled) {
                if (arm_first == ~u64{0}) {
                    arm_first = index;
                }
                arm_last = index;
            } else {
                flush_arm();
            }
            ++hashed;
            if (page.hash == GuestPageHash(pool, index)) {
                page.checked = stamp;
                page.raw_epoch = pool.split_runs.empty() ? impl.mirror_raw_write_epoch
                                                         : pool.split_raw_epoch_seen;
                pool.SetMirrorPageTrusted(static_cast<size_t>(index), settled);
                continue;
            }
        }
        dirty = true;
        break;
    }
    flush_arm();
    if (hashed != 0) {
        impl.stats.mirror_pages_hashed.fetch_add(hashed, std::memory_order_relaxed);
    }
    if (trusted != 0) {
        impl.stats.mirror_pages_trusted.fetch_add(trusted, std::memory_order_relaxed);
    }
    if (gpu_owned != 0) {
        impl.stats.mirror_pages_gpu_owned.fetch_add(gpu_owned, std::memory_order_relaxed);
    }
    return dirty;
}

bool Recorder::MirrorHasPendingGpuWrites(Pool& pool, u64 offset, u64 size) {
    if (size == 0 || offset >= pool.size) {
        return false;
    }
    const u64 end = offset + (std::min)(size, pool.size - offset);
    if (HasLinearWritebackOverlapping(pool, offset, end)) {
        return true;
    }
    std::scoped_lock lock{pool.dirty_mutex};
    return std::ranges::any_of(pool.gpu_dirty, [&](const Pool::Dirty& d) {
        return d.begin < end && offset < d.end;
    });
}

bool Recorder::CollectMirrorUploadParts(Pool& pool, u64 offset, u64 size,
                                        std::vector<std::pair<u64, u64>>& parts) {
    parts.clear();
    if (pool.backing != Pool::Backing::Mirror || size == 0 || offset >= pool.size) {
        return false;
    }
    if (!pool.buffer || pool.mirror_pages.empty()) {
        impl.EnsureBacking(pool);
        if (!pool.buffer || pool.mirror_pages.empty()) {
            return false;
        }
    }
    const bool tracked = MirrorTakeCpuWrites(pool);
    MirrorWriteCursor writes;
    const u32 stamp = static_cast<u32>(flight.seq) + 1;
    const u64 first = offset / Pool::MIRROR_PAGE;
    const u64 last_page = ((std::min)(offset + size, pool.size) - 1) / Pool::MIRROR_PAGE;
    const bool no_epoch_check = !impl.mario_kart_world || pool.split_runs.empty();
    if (no_epoch_check && pool.MirrorRangeAllTrusted(first, last_page)) {
        impl.stats.mirror_pages_trusted.fetch_add(last_page - first + 1,
                                                  std::memory_order_relaxed);
        impl.stats.mirror_ranges_clean.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    if (tracked) {
        impl.ArmPoolMirrorPages(pool, first, last_page);
    }
    u64 hashed = 0;
    u64 trusted = 0;
    u64 gpu_owned = 0;
    for (u64 index = first; index <= last_page; ++index) {
        if (no_epoch_check && (index & 63) == 0 && index + 63 <= last_page &&
            pool.mirror_trusted_bits[static_cast<size_t>(index >> 6)] == ~u64{0}) {
            trusted += 64;
            index += 63;
            continue;
        }
        Pool::MirrorPage& page = pool.mirror_pages[static_cast<size_t>(index)];
        const bool current_epoch =
            no_epoch_check ||
            (pool.raw_written_through ? page.raw_epoch >= pool.split_raw_epoch_unaliased_seen
                                      : page.raw_epoch == pool.split_raw_epoch_seen);
        if (page.valid && page.checked == stamp && current_epoch) {
            continue;
        }
        if (page.valid && page.trusted && current_epoch) {
            ++trusted;
            continue;
        }
        const auto coverage = MirrorPageWrites(pool, index, writes);
        if (coverage == MirrorWriteCoverage::Full) {
            const u64 skip_last =
                writes.full_range.second >= pool.size
                    ? last_page
                    : (std::min)(last_page, writes.full_range.second / Pool::MIRROR_PAGE - 1);
            if (skip_last >= index) {
                gpu_owned += skip_last - index + 1;
                index = skip_last;
            } else {
                ++gpu_owned;
            }
            continue;
        }
        const bool settled = tracked && coverage == MirrorWriteCoverage::None;
        const bool hash_fresh =
            page.hash_valid && (!pool.raw_mirror_enabled || !pool.split_runs.empty() || !tracked ||
                                page.raw_epoch == impl.mirror_raw_write_epoch);
        ++hashed;
        const u64 hash = GuestPageHash(pool, index);
        const bool changed = !page.valid || !hash_fresh || page.hash != hash;
        page.hash = hash;
        page.hash_valid = true;
        page.valid = true;
        page.checked = stamp;
        page.raw_epoch =
            pool.split_runs.empty() ? impl.mirror_raw_write_epoch : pool.split_raw_epoch_seen;
        pool.SetMirrorPageTrusted(static_cast<size_t>(index), settled);
        if (!changed) {
            continue;
        }
        const u64 begin = index * Pool::MIRROR_PAGE;
        const u64 end = (std::min)(begin + Pool::MIRROR_PAGE, pool.size);
        if (!parts.empty() && parts.back().second == begin) {
            parts.back().second = end;
        } else {
            parts.emplace_back(begin, end);
        }
    }
    if (hashed != 0) {
        impl.stats.mirror_pages_hashed.fetch_add(hashed, std::memory_order_relaxed);
    }
    if (trusted != 0) {
        impl.stats.mirror_pages_trusted.fetch_add(trusted, std::memory_order_relaxed);
    }
    if (gpu_owned != 0) {
        impl.stats.mirror_pages_gpu_owned.fetch_add(gpu_owned, std::memory_order_relaxed);
    }
    if (parts.empty()) {
        impl.stats.mirror_ranges_clean.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    if (writes.snapshot_ready && !mirror_pending_writes.empty()) {
        SubtractSortedRanges(parts, mirror_pending_writes, mirror_next_parts_scratch);
        parts.swap(mirror_next_parts_scratch);
        if (parts.empty()) {
            return false;
        }
    }
    return true;
}

void Recorder::UploadRanges(std::span<const MirrorUploadSpan> ranges) {
    if (ranges.empty()) {
        return;
    }
    mirror_batch_scratch.clear();
    u64 copied = 0;
    size_t dirty_spans = 0;
    for (const MirrorUploadSpan& span : ranges) {
        if (!span.pool || !CollectMirrorUploadParts(*span.pool, span.offset, span.size,
                                                    mirror_parts_scratch)) {
            continue;
        }
        ++dirty_spans;
        for (const auto& [begin, end] : mirror_parts_scratch) {
            copied += end - begin;
            mirror_batch_scratch.push_back({span.pool, begin, end});
        }
    }
    if (mirror_batch_scratch.empty()) {
        return;
    }
    std::ranges::sort(mirror_batch_scratch, [](const MirrorBatchPart& a, const MirrorBatchPart& b) {
        if (a.pool != b.pool) {
            return std::less<const Pool*>{}(a.pool, b.pool);
        }
        return a.begin < b.begin;
    });
    size_t merged_parts = 0;
    copied = 0;
    for (const MirrorBatchPart& part : mirror_batch_scratch) {
        if (merged_parts != 0) {
            MirrorBatchPart& back = mirror_batch_scratch[merged_parts - 1];
            if (back.pool == part.pool && part.begin <= back.end) {
                back.end = (std::max)(back.end, part.end);
                continue;
            }
        }
        mirror_batch_scratch[merged_parts++] = part;
    }
    mirror_batch_scratch.resize(merged_parts);
    for (const MirrorBatchPart& part : mirror_batch_scratch) {
        copied += part.end - part.begin;
    }
    const bool had_full_deferred = DeferredCoversFullTransfer(VK_ACCESS_TRANSFER_WRITE_BIT);
    bool gpu_source = false;
    for (const MirrorBatchPart& part : mirror_batch_scratch) {
        if (!part.pool->split_runs.empty()) {
            gpu_source = true;
            break;
        }
    }
    vk::CommandBuffer cmd = Cmd();
    GpuProf::Scope prof{flight.gpu_prof.get(), cmd,
                        flight.gpu_prof ? GpuProf::Tag{.kind = GpuProf::Kind::Upload,
                                                       .count = static_cast<u32>(copied),
                                                       .hash_a = GpuProf::SUB_MIRROR}
                                        : GpuProf::Tag{}};
    if (!had_full_deferred) {
        const VkAccessFlags dst_access =
            static_cast<VkAccessFlags>(VK_ACCESS_TRANSFER_WRITE_BIT) |
            (gpu_source ? static_cast<VkAccessFlags>(VK_ACCESS_TRANSFER_READ_BIT)
                        : VkAccessFlags{0});
        const VkMemoryBarrier pre_barrier{
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = ALL_WRITES,
            .dstAccessMask = dst_access,
        };
        cmd.PipelineBarrier(ALL_STAGES, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, pre_barrier);
    }
    VC::GuestMemory* memory = impl.guest.load(std::memory_order_acquire);
    for (const MirrorBatchPart& part : mirror_batch_scratch) {
        if (part.pool->split_runs.empty()) {
            const u64 length = part.end - part.begin;
            const StagingRange staging = AllocStaging(length, 64);
            if (part.pool->host) {
                std::memcpy(staging.pointer, part.pool->host + part.begin, length);
            } else if (!memory ||
                       !memory->Read(part.pool->address + part.begin, staging.pointer, length)) {
                std::memset(staging.pointer, 0, length);
            }
            const VkBufferCopy region{
                .srcOffset = staging.offset,
                .dstOffset = part.begin,
                .size = length,
            };
            cmd.CopyBuffer(staging.buffer, part.pool->Handle(), region);
        } else {
            u64 cursor = part.begin;
            for (const Pool::SplitRun& run : part.pool->split_runs) {
                const u64 run_end = run.offset + run.size;
                if (run_end <= cursor) {
                    continue;
                }
                if (run.offset >= part.end) {
                    break;
                }
                const u64 from = (std::max)(cursor, run.offset);
                const u64 to = (std::min)(part.end, run_end);
                if (from < to) {
                    const VkBufferCopy region{
                        .srcOffset = from - run.offset,
                        .dstOffset = from,
                        .size = to - from,
                    };
                    cmd.CopyBuffer(*run.imported.buffer, part.pool->Handle(), region);
                    cursor = to;
                }
                if (cursor >= part.end) {
                    break;
                }
            }
        }
        condition_prefetch.Invalidate(*part.pool, part.begin, part.end - part.begin);
    }
    impl.stats.mirror_uploads.fetch_add(dirty_spans, std::memory_order_relaxed);
    impl.stats.mirror_upload_runs.fetch_add(mirror_batch_scratch.size(), std::memory_order_relaxed);
    impl.stats.mirror_upload_bytes.fetch_add(copied, std::memory_order_relaxed);
    MarkWritten(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
}

void Recorder::UploadRange(Pool& pool, u64 offset, u64 size) {
    const MirrorUploadSpan span{&pool, offset, size};
    UploadRanges(std::span{&span, 1});
}

void Recorder::NotePoolWrite(Pool& pool, u64 offset, u64 size, bool invalidate_mirror,
                             u64 row_bytes, u64 row_stride, u32 row_count,
                             bool host_timestamp_write, bool direct_imported) {
    impl.NoteNonInlinePoolWrite(pool.address + offset, size, flight.seq);
    if (impl.mario_kart_world && (pool.flags & PoolFlag::Physical) != 0 &&
        !impl.sparse_virtual_pools.empty()) {
        impl.NotifySparseWrite(pool.address + offset, size);
    }
    if (impl.invalidate_wait_ms != 0) {
        impl.gpu_writes.Note(pool.address + offset, pool.address + offset + size, flight.seq,
                             impl.completed_seq.load(std::memory_order_acquire));
    }
    draw.OnPoolWrite(pool, offset, size);
    condition_prefetch.Invalidate(pool, offset, size);
    if (invalidate_mirror) {
        impl.uniform_snapshots.NoteWrite(pool.address + offset, pool.address + offset + size,
                                         flight.seq);
    }
    if (direct_imported) {
        host_barrier_needed = true;
        if (invalidate_mirror) {
            impl.MirrorInvalidate(pool, offset, size);
        }
        if (size != 0 && offset < pool.size && !pool.mirror_pages.empty()) {
            const u64 end = (std::min)(offset + size, pool.size);
            const size_t limit = pool.mirror_pages.size();
            for (u64 page = offset / Pool::MIRROR_PAGE;
                 page * Pool::MIRROR_PAGE < end && page < limit; ++page) {
                Pool::MirrorPage& mirror_page = pool.mirror_pages[static_cast<size_t>(page)];
                mirror_page.hash_valid = false;
                mirror_page.valid = false;
                mirror_page.checked = 0;
                pool.SetMirrorPageTrusted(static_cast<size_t>(page), false);
            }
        }
        return;
    }
    switch (pool.backing) {
    case Pool::Backing::Imported:
        host_barrier_needed = true;
        if (invalidate_mirror) {
            impl.MirrorInvalidate(pool, offset, size);
        }
        break;
    case Pool::Backing::Mirror: {
        if (size != 0) {
            std::scoped_lock lock{pool.dirty_mutex};
            u64 lo = offset;
            u64 hi = offset + size;
            size_t out = 0;
            for (size_t i = 0; i < pool.gpu_dirty.size(); ++i) {
                const Pool::Dirty& dirty = pool.gpu_dirty[i];
                if (dirty.seq == flight.seq && dirty.begin <= hi && lo <= dirty.end) {
                    lo = (std::min)(lo, dirty.begin);
                    hi = (std::max)(hi, dirty.end);
                    continue;
                }
                if (out != i) {
                    pool.gpu_dirty[out] = dirty;
                }
                ++out;
            }
            pool.gpu_dirty.resize(out);
            pool.gpu_dirty.push_back({lo, hi, flight.seq});
        }
        if (!host_timestamp_write && size != 0 && offset < pool.size && !pool.mirror_pages.empty()) {
            const bool tracked = MirrorTakeCpuWrites(pool);
            const u32 stamp = static_cast<u32>(flight.seq) + 1;
            const u64 end = (std::min)(offset + size, pool.size);
            if (tracked && row_count == 0) {
                const u64 first_full_page = (offset + Pool::MIRROR_PAGE - 1) / Pool::MIRROR_PAGE;
                const u64 last_full_page_excl =
                    (end == pool.size) ? ((end + Pool::MIRROR_PAGE - 1) / Pool::MIRROR_PAGE)
                                       : (end / Pool::MIRROR_PAGE);
                if (first_full_page < last_full_page_excl) {
                    impl.ArmPoolMirrorPages(pool, first_full_page, last_full_page_excl - 1);
                }
            }
            const size_t limit = pool.mirror_pages.size();
            for (u64 page = offset / Pool::MIRROR_PAGE;
                 page * Pool::MIRROR_PAGE < end && page < limit; ++page) {
                const u64 page_begin = page * Pool::MIRROR_PAGE;
                const u64 page_end = (std::min)(page_begin + Pool::MIRROR_PAGE, pool.size);
                const bool full_page = row_count == 0 && offset <= page_begin && page_end <= end;
                Pool::MirrorPage& mirror_page = pool.mirror_pages[static_cast<size_t>(page)];
                mirror_page.hash_valid = false;
                if (tracked && (full_page || (mirror_page.valid && mirror_page.trusted))) {
                    mirror_page.valid = true;
                    mirror_page.checked = stamp;
                    mirror_page.raw_epoch = pool.split_runs.empty() ? impl.mirror_raw_write_epoch
                                                                    : pool.split_raw_epoch_seen;
                    pool.SetMirrorPageTrusted(static_cast<size_t>(page), true);
                } else if (mirror_page.valid) {
                    pool.SetMirrorPageTrusted(static_cast<size_t>(page), false);
                } else {
                    mirror_page.valid = false;
                    mirror_page.checked = 0;
                    pool.SetMirrorPageTrusted(static_cast<size_t>(page), false);
                }
            }
        } else if (host_timestamp_write && size != 0 && offset < pool.size &&
                   !pool.mirror_pages.empty()) {
            const u64 report_end = (std::min)(offset + 2 * sizeof(u64), pool.size);
            const size_t limit = pool.mirror_pages.size();
            for (u64 page = offset / Pool::MIRROR_PAGE;
                 page * Pool::MIRROR_PAGE < report_end && page < limit; ++page) {
                pool.SetMirrorPageTrusted(static_cast<size_t>(page), false);
            }
        }
        dirty_pool_set.insert(&pool);
        if (row_count == 0) {
            if (size == 0) {
                break;
            }
            u64 merged_begin = offset;
            u64 merged_end = offset + size;
            size_t out = 0;
            for (size_t i = 0; i < readbacks.size(); ++i) {
                const InFlight::Readback& existing = readbacks[i];
                if (existing.pool.get() == &pool && existing.row_count == 0 &&
                    existing.pool_offset <= merged_end &&
                    merged_begin <= existing.pool_offset + existing.size) {
                    merged_begin = (std::min)(merged_begin, existing.pool_offset);
                    merged_end = (std::max)(merged_end, existing.pool_offset + existing.size);
                    continue;
                }
                if (out != i) {
                    readbacks[out] = std::move(readbacks[i]);
                }
                ++out;
            }
            readbacks.resize(out);
            readbacks.push_back({impl.pools.at(pool.serial), merged_begin,
                                 merged_end - merged_begin, 0, 0, 0, 0});
            break;
        }
        for (const InFlight::Readback& existing : readbacks) {
            if (existing.pool.get() == &pool && existing.pool_offset == offset &&
                existing.size == size && existing.row_bytes == row_bytes &&
                existing.row_stride == row_stride && existing.row_count == row_count) {
                return;
            }
        }
        readbacks.push_back({impl.pools.at(pool.serial), offset, size, 0, row_bytes, row_stride,
                             row_count});
        break;
    }
    default:
        break;
    }
}

void Recorder::WriteReadbacks() {
    if (readbacks.empty()) {
        return;
    }
    download_size = 0;
    for (InFlight::Readback& readback : readbacks) {
        readback.download_offset = download_size;
        download_size += (readback.size + 15) / 16 * 16;
    }
    if (download_size == 0) {
        return;
    }
    flight.download = impl.AcquireDownload(download_size);
    if (download_size >= (u64{1} << 20)) {
        static std::atomic<u32> large_readback_logs{0};
        if (large_readback_logs.fetch_add(1, std::memory_order_relaxed) < 8) {
            std::string summary;
            for (size_t i = 0; i < readbacks.size() && i < 6; ++i) {
                const InFlight::Readback& rb = readbacks[i];
                summary += fmt::format(
                    "{}(pool={:#x},off={:#x},sz={:#x},rows={},flags={:#x})",
                    i == 0 ? "" : ", ", rb.pool->serial, rb.pool_offset, rb.size, rb.row_count,
                    rb.pool->flags);
            }
            LOG_INFO(Render_Vulkan,
                     "[nvn] large mirror readback: seq {} total={} bytes ({:.2f} MiB) count={} [{}]",
                     flight.seq, download_size, download_size / 1048576.0, readbacks.size(),
                     summary);
        }
    }
    const bool had_full_deferred = DeferredCoversFullTransfer(VK_ACCESS_TRANSFER_READ_BIT);
    vk::CommandBuffer cmd = Cmd();
    GpuProf::Scope prof{flight.gpu_prof.get(), cmd,
                        flight.gpu_prof ? GpuProf::Tag{.kind = GpuProf::Kind::Copy,
                                                       .count = static_cast<u32>(download_size),
                                                       .hash_a = GpuProf::SUB_READBACK}
                                        : GpuProf::Tag{}};
    if (!had_full_deferred) {
        const VkMemoryBarrier pre_barrier{
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = ALL_WRITES,
            .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
        };
        cmd.PipelineBarrier(ALL_STAGES, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, pre_barrier);
    }
    std::vector<std::pair<VkBuffer, VkBufferCopy>> copies;
    copies.reserve(readbacks.size());
    for (const InFlight::Readback& readback : readbacks) {
        copies.emplace_back(readback.pool->Handle(),
                            VkBufferCopy{.srcOffset = readback.pool_offset,
                                         .dstOffset = readback.download_offset,
                                         .size = readback.size});
    }
    std::ranges::stable_sort(copies, {}, [](const auto& copy) { return copy.first; });
    std::vector<VkBufferCopy> regions;
    regions.reserve(copies.size());
    for (size_t i = 0; i < copies.size();) {
        const VkBuffer src = copies[i].first;
        regions.clear();
        for (; i < copies.size() && copies[i].first == src; ++i) {
            regions.push_back(copies[i].second);
        }
        cmd.CopyBuffer(src, *flight.download,
                       vk::Span<VkBufferCopy>(regions.data(), regions.size()));
    }
    host_barrier_needed = true;
    flight.readbacks = readbacks;
    for (Pool* pool : dirty_pool_set) {
        flight.dirty_pools.push_back(impl.pools.at(pool->serial));
    }
}

void Recorder::LogOnce(const std::string& message) {
    if (impl.logged_messages.insert(message).second) {
        LOG_WARNING(Render_Vulkan, "[nvn] {}", message);
    }
}

void Recorder::Unsupported(std::string_view op, const std::string& reason) {
    impl.stats.ops_unsupported.fetch_add(1, std::memory_order_relaxed);
    LogOnce(fmt::format("unsupported {}: {}", op, reason));
}

void Recorder::Failed(std::string_view op, const std::string& reason) {
    impl.stats.ops_failed.fetch_add(1, std::memory_order_relaxed);
    LogOnce(fmt::format("{} dropped: {}", op, reason));
}

Texture* Recorder::FindTexture(u64 serial) const {
    const auto it = impl.textures.find(serial);
    return it == impl.textures.end() ? nullptr : it->second.get();
}

bool Recorder::ResolveRef(const VC::TextureRef& ref, Storage*& storage,
                          std::shared_ptr<Storage>& owner, u32& level, u32& layer,
                          std::string_view op) {
    Texture* texture = FindTexture(ref.serial);
    if (!texture) {
        Failed(op, fmt::format("unknown texture {:#x}", ref.serial));
        return false;
    }
    if (!texture->storage) {
        Failed(op, fmt::format("texture {:#x} has no image", ref.serial));
        return false;
    }
    if (!impl.EnsureImage(*texture->storage)) {
        Failed(op, fmt::format("texture {:#x}: the image could not be created", ref.serial));
        return false;
    }
    owner = texture->storage;
    storage = owner.get();
    level = ref.level;
    layer = ref.layer;
    if (level >= storage->levels || layer >= storage->layers) {
        Failed(op, fmt::format("texture {:#x} level {} layer {} out of range", ref.serial, level,
                               layer));
        return false;
    }
    impl.NoteUse(*texture, flight.seq);
    NoteTouched(owner);
    return true;
}

bool Recorder::ResolvePoolRange(u64 address, u64 size, Pool*& pool, u64& offset,
                                std::string_view op, bool flush_shadows, bool resolve_reports) {
    if (!impl.ResolveBuffer(address, size, pool, offset)) {
        const std::string reason = impl.DescribeUnresolved(address, size);
        if (reason.find("virtual") != std::string::npos) {
            impl.stats.virtual_unresolved.fetch_add(1, std::memory_order_relaxed);
        }
        Failed(op, reason);
        return false;
    }
    impl.EnsureBacking(*pool);
    if (pool->backing == Pool::Backing::None) {
        Unsupported(op, fmt::format("pool {:#x} has no backing", pool->address));
        return false;
    }
    impl.NoteUse(*pool, flight.seq);
    if (!linear_writebacks.empty() && !draw.PassOpen()) {
        const u64 clamped = (std::min)(pool->size - offset, (std::max<u64>)(size, 1));
        FlushLinearWritebacks(pool, offset, offset + clamped);
    }
    if (resolve_reports && !draw.PassOpen()) {
        ResolveCounterBatchIfOverlapping(*pool, offset, (std::max<u64>)(size, 1));
    }
    if (flush_shadows && draw.HasShadows()) {
        draw.FlushShadowsOverlapping(*pool, offset, (std::max<u64>)(size, 1));
    }
    return true;
}

bool Recorder::MakeCopyGeometry(const Storage& s, u32 level, u32 layer,
                                const VC::CopyRegion& region, u32 row_stride, u32 image_stride,
                                u64 buffer_offset, CopyGeometry& out, bool mirror_y) const {
    const BlockInfo block = FormatBlockInfo(s.desc.format);
    if (!block.bytes || s.samples != VK_SAMPLE_COUNT_1_BIT || (mirror_y && block.height != 1)) {
        return false;
    }
    const LevelExtent extent = ExtentOfLevel(s, level);
    const u32 x = static_cast<u32>((std::max)(region.x, 0));
    const u32 y = static_cast<u32>((std::max)(region.y, 0));
    if (x >= extent.width || y >= extent.height) {
        return false;
    }
    const u32 width = region.width > 0
                          ? (std::min)(static_cast<u32>(region.width), extent.width - x)
                          : extent.width - x;
    const u32 height = region.height > 0
                           ? (std::min)(static_cast<u32>(region.height), extent.height - y)
                           : extent.height - y;
    const bool is_3d = s.type == VK_IMAGE_TYPE_3D;
    u32 z = static_cast<u32>((std::max)(region.z, 0));
    u32 depth_count = region.depth > 0 ? static_cast<u32>(region.depth) : 1u;
    u32 first_layer = layer;
    u32 layer_count = 1;
    u32 slices = 1;
    if (is_3d) {
        if (z >= extent.depth) {
            return false;
        }
        depth_count = (std::min)(depth_count, extent.depth - z);
        slices = depth_count;
    } else {
        first_layer = layer + z;
        if (first_layer >= s.layers) {
            return false;
        }
        layer_count = (std::min)(depth_count, s.layers - first_layer);
        slices = layer_count;
        z = 0;
    }
    if (x % block.width || y % block.height) {
        return false;
    }
    const u32 cols = CeilDiv(width, block.width);
    const u32 rows = CeilDiv(height, block.height);
    const u32 row_bytes = cols * block.bytes;
    const u32 rs = row_stride ? row_stride : row_bytes;
    if (rs < row_bytes) {
        return false;
    }
    const u32 is = image_stride ? image_stride : rs * rows;
    if (is < rs * rows && slices > 1) {
        return false;
    }
    out.span = static_cast<u64>(slices - 1) * is + static_cast<u64>(rows - 1) * rs + row_bytes;
    out.padded = rs != row_bytes || (slices > 1 && is != rs * rows);
    const VkImageSubresourceLayers subresource{
        .aspectMask = TransferAspect(s),
        .mipLevel = level,
        .baseArrayLayer = first_layer,
        .layerCount = layer_count,
    };
    out.regions.clear();
    if (!mirror_y && buffer_offset % 4 == 0 && buffer_offset % block.bytes == 0 && rs % block.bytes == 0 &&
        is % rs == 0) {
        out.regions.push_back({
            .bufferOffset = buffer_offset,
            .bufferRowLength = rs / block.bytes * block.width,
            .bufferImageHeight = is / rs * block.height,
            .imageSubresource = subresource,
            .imageOffset = {static_cast<s32>(x), static_cast<s32>(y), static_cast<s32>(z)},
            .imageExtent = {width, height, is_3d ? depth_count : 1u},
        });
        return true;
    }
    if (buffer_offset % 4 != 0) {
        return false;
    }
    for (u32 slice = 0; slice < slices; ++slice) {
        for (u32 row = 0; row < rows; ++row) {
            const u32 buffer_row = mirror_y ? rows - 1 - row : row;
            const u64 offset = buffer_offset + u64{slice} * is + u64{buffer_row} * rs;
            if (offset % 4 != 0 || offset % block.bytes != 0) {
                return false;
            }
            VkImageSubresourceLayers row_layers = subresource;
            row_layers.layerCount = 1;
            if (!is_3d) {
                row_layers.baseArrayLayer = first_layer + slice;
            }
            out.regions.push_back({
                .bufferOffset = offset,
                .bufferRowLength = 0,
                .bufferImageHeight = 0,
                .imageSubresource = row_layers,
                .imageOffset = {static_cast<s32>(x), static_cast<s32>(y + row * block.height),
                                static_cast<s32>(is_3d ? z + slice : 0)},
                .imageExtent = {width, (std::min)(block.height, height - row * block.height), 1u},
            });
        }
    }
    return true;
}

bool Recorder::EnsureContents(Storage& s, bool will_overwrite, bool keep_scaled) {
    if (keep_scaled && !will_overwrite && s.HasNewerTwin() &&
        !impl.StorageNeedsCommands(s, false, flight.seq, true)) {
        s.last_used_seq = flight.seq;
        s.last_used_present = impl.stats.presents.load(std::memory_order_relaxed);
        return true;
    }
    if (!impl.EnsureImage(s)) {
        return false;
    }
    s.last_used_seq = flight.seq;
    s.last_used_present = impl.stats.presents.load(std::memory_order_relaxed);
    if (s.scale_owner != nullptr) {
        return true;
    }
    if (!will_overwrite && Rescale::NativeIsStale(s.scale_state)) {
        MakeNativeCurrent(s);
    }
    if (s.sparse) {
        SyncSparse(s, will_overwrite);
        if (impl.mario_kart_world && IsMkwTerrainMap(s) && !will_overwrite && !s.sparse->HasWork()) {
            ResolveOverlaps(s);
        }
        return true;
    }
    if (!s.contents_valid) {
        s.contents_valid = true;
        s.gpu_levels = 0;
        impl.NoteBindlessStorageChanged(s);
        if (!will_overwrite) {
            UploadStorage(s);
        }
    } else if (!will_overwrite) {
        RefreshFromGuest(s);
    }
    if (will_overwrite) {
        s.force_upload = false;
        s.force_check = false;
    } else {
        ResolveOverlaps(s);
    }
    return true;
}

namespace {

Pool* CpuReadablePoolOf(Context::Impl& impl, const Storage& s) {
    const auto it = impl.pools.find(s.pool_serial);
    if (it == impl.pools.end() || !it->second) {
        return nullptr;
    }
    Pool& pool = *it->second;
    if ((pool.flags & PoolFlag::CpuNoAccess) != 0 || pool.IsVirtual() ||
        s.pool_offset >= pool.size) {
        return nullptr;
    }
    return &pool;
}

bool ShouldWriteBackLinear(Context::Impl& impl, const Storage& s) {
    if (!IsLinearStorage(s.desc) || s.sparse || s.scale_owner != nullptr ||
        s.host.needs_transcode || s.host.guest_layout_differs || s.host.depth ||
        s.host.stencil || s.aspect != VK_IMAGE_ASPECT_COLOR_BIT ||
        s.samples != VK_SAMPLE_COUNT_1_BIT || s.levels != 1 || s.layers != 1 ||
        s.type == VK_IMAGE_TYPE_3D || CpuReadablePoolOf(impl, s) == nullptr) {
        return false;
    }
    return FormatBlockInfo(s.desc.format).bytes != 0;
}

u64 TakeoverTrackOf(Context::Impl& impl, Pool& pool) {
    if (pool.takeover_track == 0 && !pool.takeover_track_tried) {
        pool.takeover_track_tried = true;
        if (VC::GuestMemory* const memory = impl.guest.load(std::memory_order_acquire)) {
            pool.takeover_track = memory->Track(pool.address, pool.size);
        }
    }
    return pool.takeover_track;
}

std::optional<u64> GuestSignatureOf(Context::Impl& impl, const Storage& s) {
    const Pool* const found = CpuReadablePoolOf(impl, s);
    if (found == nullptr) {
        return std::nullopt;
    }
    const Pool& pool = *found;
    const u64 size = (std::min)(s.layout.size, pool.size - s.pool_offset);
    if (size == 0) {
        return std::nullopt;
    }
    Common::ScratchBuffer<u8> scratch;
    const u8* const data = impl.GuestBytes(pool, s.pool_offset, size, scratch);
    if (data == nullptr) {
        return std::nullopt;
    }
    return SampleGuestBytes(data, size, impl.mario_kart_world);
}

bool LegacyFirstUpload() {
    static const bool legacy = [] {
        const char* value = std::getenv("EDEN_NX2_NVN_LEGACY_FIRST_UPLOAD");
        const bool on = value != nullptr && *value != 0 && value[0] != '0';
        if (on) {
            LOG_INFO(Render_Vulkan, "[nvn] EDEN_NX2_NVN_LEGACY_FIRST_UPLOAD: overlapping GPU "
                                    "contents replace CPU-rewritten uploads (legacy)");
        }
        return on;
    }();
    return legacy;
}

}

bool Recorder::IsCpuReadablePool(const Storage& s) const {
    return CpuReadablePoolOf(impl, s) != nullptr;
}

bool Recorder::UpgradeImageCaps(Storage& s, bool need_storage, bool need_unrestricted_formats,
                                bool relocate) {
    const bool upgrade_storage =
        need_storage && s.can_upgrade_storage && (s.usage & VK_IMAGE_USAGE_STORAGE_BIT) == 0;
    const bool upgrade_formats = (need_unrestricted_formats || upgrade_storage) &&
                                 (s.pending_unrestricted_formats || s.view_format_count != 0);
    if (!upgrade_storage && !upgrade_formats && !relocate) {
        return !(need_storage && (s.usage & VK_IMAGE_USAGE_STORAGE_BIT) == 0);
    }
    const auto apply_flags = [&] {
        if (upgrade_storage) {
            s.usage |= VK_IMAGE_USAGE_STORAGE_BIT;
            if (!s.host.storage &&
                (s.host.storage_view != VK_FORMAT_UNDEFINED || s.host.storage_alias)) {
                s.create_flags |= VK_IMAGE_CREATE_EXTENDED_USAGE_BIT;
            }
            s.can_upgrade_storage = false;
        }
        if (upgrade_formats) {
            s.view_format_count = 0;
            s.pending_unrestricted_formats = false;
        }
    };
    if (!s.image) {
        apply_flags();
        impl.NoteBindlessStorageChanged(s);
        return true;
    }
    const bool preserve = s.contents_valid && s.current_layout != VK_IMAGE_LAYOUT_UNDEFINED &&
                          !s.sparse && (s.usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) != 0 &&
                          (s.usage & VK_IMAGE_USAGE_TRANSFER_DST_BIT) != 0;
    if (preserve) {
        const bool saved = std::exchange(track_writes, false);
        PrepareImages({{&s, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL}});
        track_writes = saved;
    }
    if (s.sparse) {
        impl.WaitSparseImageBinds(s);
    }
    auto old_image = std::make_shared<vk::Image>(std::move(s.image));
    auto old_views = std::make_shared<std::vector<vk::ImageView>>(
        impl.draw_resources ? impl.draw_resources->TakeStorageViews(s)
                            : std::vector<vk::ImageView>{});
    s.image = vk::Image{};
    impl.UnaccountImage(s);
    apply_flags();
    s.current_layout = VK_IMAGE_LAYOUT_UNDEFINED;
    impl.NoteBindlessLayoutDirty(s);
    impl.NoteBindlessStorageChanged(s);
    NoteTouched(s.shared_from_this());
    const bool created = impl.EnsureImage(s);
    if (created && preserve) {
        const bool saved = std::exchange(track_writes, false);
        PrepareImages({{&s, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL}});
        track_writes = saved;
        std::vector<VkImageCopy> copies;
        copies.reserve(s.levels);
        const VkImageAspectFlags aspect = CopyAspect(s);
        for (u32 level = 0; level < s.levels; ++level) {
            const LevelExtent ext = ExtentOfLevel(s, level);
            copies.push_back({
                .srcSubresource = {aspect, level, 0, s.layers},
                .srcOffset = {0, 0, 0},
                .dstSubresource = {aspect, level, 0, s.layers},
                .dstOffset = {0, 0, 0},
                .extent = {ext.width, ext.height, ext.depth},
            });
        }
        Cmd().CopyImage(**old_image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, *s.image,
                        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, copies);
        MarkWritten(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
    } else if (!created) {
        s.contents_valid = false;
        impl.NoteBindlessStorageChanged(s);
    }
    impl.retired.push_back({flight.seq, [old_image, old_views]() mutable {
                                old_views->clear();
                                *old_image = vk::Image{};
                            }});
    if (relocate) {
        return created;
    }
    if (upgrade_storage) {
        impl.storage_image_upgrades.fetch_add(1, std::memory_order_relaxed);
    }
    if (need_unrestricted_formats && upgrade_formats) {
        impl.format_list_upgrades.fetch_add(1, std::memory_order_relaxed);
    }
    static std::atomic<u64> upgrade_logs{0};
    const u64 n = upgrade_logs.fetch_add(1, std::memory_order_relaxed) + 1;
    if (n <= 24 || n % 100 == 0) {
        LOG_INFO(Render_Vulkan,
                 "[nvn] lazy image upgrade #{}: pool {:#x} +{:#x} {}x{} lv{} ly{} fmt={:#x} "
                 "(storage={} formats={} preserve={} ok={})",
                 n, s.pool_serial, s.pool_offset, s.extent.width, s.extent.height, s.levels,
                 s.layers, s.desc.format, upgrade_storage ? 1 : 0, upgrade_formats ? 1 : 0,
                 preserve ? 1 : 0, created ? 1 : 0);
    }
    return created;
}

bool Recorder::HostEnsureAttachmentContents(Storage& s) {
    const bool fresh_color = impl.mario_kart_world && !s.contents_valid && !s.scale_owner &&
                             !s.sparse && s.aspect == VK_IMAGE_ASPECT_COLOR_BIT &&
                             (s.usage & VK_IMAGE_USAGE_TRANSFER_DST_BIT) != 0;
    if (impl.ShouldReturnToDevice(s)) {
        const bool moved = UpgradeImageCaps(s, false, false, true);
        impl.NoteReturnedToDevice(s);
        if (!moved) {
            return false;
        }
    }
    if (!EnsureContentsAs("Attachment", s, true)) {
        return false;
    }
    if (!fresh_color) {
        return true;
    }
    const auto block = FormatBlockInfo(s.desc.format);
    if (block.width != 1 || block.height != 1) {
        return true;
    }
    if (CpuReadablePoolOf(impl, s) != nullptr) {
        UploadStorage(s);
    }
    if (s.origin == StorageOrigin::None) {
        const bool saved = std::exchange(track_writes, false);
        PrepareImages({{&s, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL}});
        track_writes = saved;
        const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0,
                                            VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS};
        Cmd().ClearColorImage(*s.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, {}, range);
        MarkWritten(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
    }
    ResolveOverlaps(s);
    return true;
}

void Recorder::NoteGpuWrite(Storage& s) {
    if (Storage* const owner = s.scale_owner) {
        NoteGpuWrite(*owner);
        owner->scale_state = Rescale::AfterScaledWrite();
        return;
    }
    if (s.sparse) {
        s.sparse->NoteGpuWrite(write_level);
    }
    const bool linear_wb = ShouldWriteBackLinear(impl, s);
    const bool keeps_guest_levels =
        write_level.has_value() && s.levels > 1 && s.levels <= 32 && !linear_wb && !s.sparse &&
        !s.host.needs_transcode && !s.host.guest_layout_differs && s.contents_valid &&
        (s.origin == StorageOrigin::Cpu || s.HasGuestLevels()) &&
        CpuReadablePoolOf(impl, s) != nullptr;
    const u32 all_levels = ~u32{0} >> (32 - (std::min)(s.levels, 32u));
    u32 gpu_levels = 0;
    if (keeps_guest_levels) {
        gpu_levels = (s.HasGuestLevels() ? s.gpu_levels : 0) | (u32{1} << *write_level);
        if (gpu_levels == all_levels) {
            gpu_levels = 0;
        }
    }
    if (gpu_levels != 0) {
        const Pool& pool = *CpuReadablePoolOf(impl, s);
        const u64 size = (std::min)(s.layout.size, pool.size - s.pool_offset);
        Common::ScratchBuffer<u8> scratch;
        const u8* const data = impl.GuestBytes(pool, s.pool_offset, size, scratch);
        if (data) {
            s.gpu_level_hashes.resize(s.levels);
            s.gpu_level_hashes[*write_level] =
                HashGuestLevel(s, PlanStorageUpload(s, size), *write_level, data, size);
        } else {
            gpu_levels = 0;
        }
    }
    if (linear_wb) {
        s.gpu_guest_sig = 0;
        s.gpu_guest_sig_valid = false;
        s.gpu_takeover_armed = false;
        s.linear_writeback_seq = flight.seq;
        std::shared_ptr<Storage> owner = s.shared_from_this();
        NoteTouched(owner);
        if (linear_writeback_set.insert(&s).second) {
            linear_writebacks.push_back(std::move(owner));
        }
    } else if (s.origin != StorageOrigin::Gpu) {
        const std::optional<u64> signature = GuestSignatureOf(impl, s);
        s.gpu_guest_sig = signature.value_or(0);
        s.gpu_guest_sig_valid = signature.has_value();
        s.gpu_takeover_armed = false;
        if (Pool* const pool = CpuReadablePoolOf(impl, s)) {
            VC::GuestMemory* const memory = impl.guest.load(std::memory_order_acquire);
            if (const u64 track = TakeoverTrackOf(impl, *pool); track != 0 && memory != nullptr) {
                memory->Arm(track, pool->address + s.pool_offset,
                            (std::min)(s.layout.size, pool->size - s.pool_offset));
                s.gpu_takeover_armed = true;
            }
        }
    }
    s.origin = StorageOrigin::Gpu;
    s.gpu_levels = gpu_levels;
    if (gpu_levels == 0) {
        s.coherency_unhashed = false;
    }
    if (!std::exchange(s.contents_valid, true)) {
        impl.NoteBindlessStorageChanged(s);
    }
    s.watch_valid = false;
    s.gpu_write_gen = s.sync_gen = ++impl.write_clock;
    if (const auto it = impl.storage_index.find(s.pool_serial); it != impl.storage_index.end()) {
        s.pool_gen_seen = ++it->second.write_gen;
    }
    if (s.scaled) {
        s.scale_state = Rescale::AfterNativeWrite();
    }
}

bool Recorder::HasLinearWritebackOverlapping(const Pool& pool, u64 begin, u64 end) const {
    for (const std::shared_ptr<Storage>& owner : linear_writebacks) {
        const Storage& s = *owner;
        const u64 s_end = s.pool_offset + s.layout.size;
        if (s.pool_serial == pool.serial && s.pool_offset < end && begin < s_end) {
            return true;
        }
    }
    return false;
}

void Recorder::FlushLinearWritebacks(const Pool* filter_pool, u64 filter_begin, u64 filter_end) {
    if (linear_writebacks.empty()) {
        return;
    }
    std::vector<std::shared_ptr<Storage>> pending;
    if (filter_pool == nullptr) {
        pending.swap(linear_writebacks);
        linear_writeback_set.clear();
    } else {
        std::vector<std::shared_ptr<Storage>> remaining;
        remaining.reserve(linear_writebacks.size());
        for (std::shared_ptr<Storage>& owner : linear_writebacks) {
            const Storage& s = *owner;
            const u64 s_begin = s.pool_offset;
            const u64 s_end = s.pool_offset + s.layout.size;
            if (s.pool_serial == filter_pool->serial && s_begin < filter_end &&
                filter_begin < s_end) {
                linear_writeback_set.erase(owner.get());
                pending.push_back(std::move(owner));
            } else {
                remaining.push_back(std::move(owner));
            }
        }
        linear_writebacks = std::move(remaining);
    }
    if (pending.size() > 1) {
        std::ranges::stable_sort(pending, {}, [](const std::shared_ptr<Storage>& entry) {
            return entry->gpu_write_gen;
        });
    }
    for (std::shared_ptr<Storage>& owner : pending) {
        Storage& s = *owner;
        if (!s.image || s.origin != StorageOrigin::Gpu) {
            s.linear_writeback_seq = 0;
            continue;
        }
        if (s.scaled && Rescale::NativeIsStale(s.scale_state)) {
            MakeNativeCurrent(s);
        }
        Pool* const pool = CpuReadablePoolOf(impl, s);
        if (!pool) {
            s.linear_writeback_seq = 0;
            continue;
        }
        impl.EnsureBacking(*pool);
        if (pool->backing != Pool::Backing::Imported && pool->backing != Pool::Backing::Mirror) {
            s.linear_writeback_seq = 0;
            continue;
        }
        const BlockInfo block = FormatBlockInfo(s.desc.format);
        const u64 available = pool->size - s.pool_offset;
        const u64 row_bytes = static_cast<u64>(CeilDiv(s.extent.width, block.width)) * block.bytes;
        const u32 stride =
            s.desc.stride ? s.desc.stride
                          : static_cast<u32>(s.layout.layer_size / (std::max)(s.extent.height, 1u));
        if (block.bytes == 0 || row_bytes == 0 || available < row_bytes || stride < row_bytes) {
            s.linear_writeback_seq = 0;
            continue;
        }
        u32 copy_rows = s.extent.height;
        if (copy_rows > 1 && static_cast<u64>(copy_rows - 1) * stride + row_bytes > available) {
            copy_rows = static_cast<u32>((available - row_bytes) / stride + 1);
        }
        CopyGeometry geometry;
        const VC::CopyRegion region{0, 0, 0, static_cast<s32>(s.extent.width),
                                    static_cast<s32>(copy_rows), 1};
        if (!MakeCopyGeometry(s, 0, 0, region, stride, 0, s.pool_offset, geometry) ||
            s.pool_offset + geometry.span > pool->size) {
            s.linear_writeback_seq = 0;
            continue;
        }
        impl.NoteUse(*pool, flight.seq);
        if (draw.HasShadows()) {
            draw.FlushShadowsOverlapping(*pool, s.pool_offset, geometry.span);
        }
        if (geometry.padded) {
            UploadRange(*pool, s.pool_offset, geometry.span);
        }
        const bool saved = std::exchange(track_writes, false);
        PrepareImages({{&s, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL}});
        track_writes = saved;
        ResolveCounterBatchIfOverlapping(*pool, s.pool_offset, geometry.span);
        Cmd().CopyImageToBuffer(*s.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, pool->Handle(),
                                geometry.regions);
        if (geometry.padded) {
            NotePoolWrite(*pool, s.pool_offset, geometry.span, true, row_bytes, stride, copy_rows);
        } else {
            NotePoolWrite(*pool, s.pool_offset, geometry.span);
        }
        MarkWritten(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
    }
}

void Recorder::MakeNativeCurrent(Storage& s) {
    if (!s.scaled || !Rescale::NativeIsStale(s.scale_state)) {
        return;
    }
    Storage& twin = *s.scaled;
    if (!impl.EnsureImage(s) || !impl.EnsureImage(twin)) {
        LogOnce("resolution scale: the guest-sized image of a scaled texture could not be made; "
                "reads of it see stale pixels");
        return;
    }
    NoteTouched(s.shared_from_this());
    NoteTouched(s.scaled);
    const bool saved = track_writes;
    track_writes = false;
    PrepareImages({{&twin, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL},
                   {&s, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL}});
    track_writes = saved;
    impl.RecordScaleBlit(Cmd(), s, false);
    MarkWritten(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
    s.scale_state = Rescale::AfterBlit();
    impl.stats.rescale_downscales.fetch_add(1, std::memory_order_relaxed);
}

bool Recorder::PrepareScaledTarget(Storage& native) {
    Storage* const twin = native.scaled.get();
    if (twin == nullptr || !impl.EnsureImage(*twin)) {
        return false;
    }
    if (native.scale_state == Rescale::State::Native && native.image &&
        native.origin != StorageOrigin::None && native.contents_valid) {
        NoteTouched(native.shared_from_this());
        NoteTouched(native.scaled);
        const bool saved = track_writes;
        track_writes = false;
        PrepareImages({{&native, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL},
                       {twin, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL}});
        track_writes = saved;
        impl.RecordScaleBlit(Cmd(), native, true);
        MarkWritten(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
        native.scale_state = Rescale::AfterBlit();
        impl.stats.rescale_upscales.fetch_add(1, std::memory_order_relaxed);
    }
    return true;
}

Storage& Recorder::PresentSource(Storage& guest) {
    if (guest.scaled && Rescale::TwinIsCurrent(guest.scale_state) &&
        impl.EnsureImage(*guest.scaled)) {
        NoteTouched(guest.scaled);
        return *guest.scaled;
    }
    return guest;
}

bool Recorder::CopyTextureScaled(Storage& src, Storage& dst, u32 src_layer, u32 dst_layer,
                                 u32 layers, const Rescale::CopyRegion& region, bool dst_covered) {
    const Rescale::Factor factor = impl.RescaleFactor();
    if (&src == &dst || !src.scaled || !Rescale::TwinIsCurrent(src.scale_state) ||
        dst.scale_owner != nullptr ||
        Rescale::Classify(factor, impl.RescaleShapeOf(dst, false)) != Rescale::Reason::Eligible) {
        return false;
    }
    if (impl.StorageNeedsCommands(src, false, flight.seq, true)) {
        return false;
    }
    Storage* const dst_twin = impl.ScaledTwinOf(dst);
    if (dst_twin == nullptr) {
        return false;
    }
    Storage& src_twin = *src.scaled;
    if (!impl.EnsureImage(src_twin) || !impl.EnsureImage(*dst_twin)) {
        return false;
    }
    const Rescale::CopyRegion scaled =
        Rescale::ScaleCopy(factor, region, src_twin.extent.width, src_twin.extent.height,
                           dst_twin->extent.width, dst_twin->extent.height);
    if (scaled.width == 0 || scaled.height == 0) {
        return false;
    }
    if (!EnsureContentsAs("CopyTextureScaled", dst, dst_covered, true) ||
        (!dst_covered && !PrepareScaledTarget(dst))) {
        return false;
    }
    NoteTouched(src.scaled);
    NoteTouched(dst.scaled);
    PrepareImages({{&src_twin, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL},
                   {dst_twin, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL}});
    const VkImageCopy copy{
        .srcSubresource = {CopyAspect(src_twin), 0, src_layer, layers},
        .srcOffset = {scaled.src_x, scaled.src_y, 0},
        .dstSubresource = {CopyAspect(*dst_twin), 0, dst_layer, layers},
        .dstOffset = {scaled.dst_x, scaled.dst_y, 0},
        .extent = {scaled.width, scaled.height, 1},
    };
    Cmd().CopyImage(*src_twin.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, *dst_twin->image,
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, copy);
    MarkWritten(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
    impl.stats.rescale_copies.fetch_add(1, std::memory_order_relaxed);
    return true;
}

void Recorder::PauseGpuSpan() {
    EndDrawPass(BreakCause::ContentsUpload);
    impl.counters_engine->EndGpuSpan(Cmd(), *flight.gpu_spans);
    segments.back().has_gpu_span = false;
}

void Recorder::ResumeGpuSpan() {
    if (segments.back().has_gpu_span) {
        return;
    }
    impl.counters_engine->BeginGpuSpan(Cmd(), *flight.gpu_spans, false);
    segments.back().has_gpu_span = true;
}

void Recorder::UploadStorage(Storage& s) {
    const Common::FrameStats::Scope stall{Common::FrameStats::Cause::TextureUpload};
    const bool again = s.origin != StorageOrigin::None || s.force_upload;
    s.force_upload = false;
    s.force_check = false;
    s.coherency_unhashed = false;
    if (s.samples != VK_SAMPLE_COUNT_1_BIT) {
        return;
    }
    if (!s.sparse && s.image && s.image.IsUnbacked()) {
        if (!std::exchange(s.contents_valid, true)) {
            impl.NoteBindlessStorageChanged(s);
        }
        s.origin = StorageOrigin::Gpu;
        s.linear_writeback_seq = 0;
        s.watch_valid = false;
        s.unchanged_checks = 0;
        return;
    }
    const auto pool_it = impl.pools.find(s.pool_serial);
    if (pool_it == impl.pools.end()) {
        return;
    }
    Pool& pool = *pool_it->second;
    if (!pool.pending.load(std::memory_order_acquire) && pool.backing == Pool::Backing::None) {
        return;
    }
    if (s.pool_offset >= pool.size) {
        return;
    }
    const u64 size = (std::min)(s.layout.size, pool.size - s.pool_offset);
    GpuProf::Scope prof{flight.gpu_prof.get(), Cmd(),
                        flight.gpu_prof
                            ? ProfStorage(GpuProf::Kind::Upload, s, GpuProf::SUB_STORAGE)
                            : GpuProf::Tag{}};
    if (size == 0) {
        return;
    }
    const bool cpu_visible = pool.IsVirtual() || (pool.flags & PoolFlag::CpuNoAccess) == 0;
    u64 upload_tracked_pool = 0;
    u32 upload_tracked_gen = 0;
    if (cpu_visible && impl.tex_hash_tracked) {
        Pool* track_pool = &pool;
        u64 track_offset = s.pool_offset;
        const bool resolved =
            !pool.IsVirtual() ||
            (impl.ResolveVirtualRange(pool, track_offset, size, track_pool, track_offset) &&
             track_pool != nullptr);
        if (resolved && (track_pool->flags & PoolFlag::CpuNoAccess) == 0 &&
            impl.TakePoolCpuWrites(*track_pool)) {
            const u64 first_page = track_offset / Pool::MIRROR_PAGE;
            const u64 last_page = (track_offset + size - 1) / Pool::MIRROR_PAGE;
            impl.ArmPoolMirrorPages(*track_pool, first_page, last_page);
            upload_tracked_pool = track_pool->serial;
            upload_tracked_gen = track_pool->cpu_write_gen;
        }
    }
    const auto log_begin = std::chrono::steady_clock::now();
    Common::ScratchBuffer<u8> scratch;
    constexpr u64 MaxCachedUpload = u64{32} << 20;
    if (size <= MaxCachedUpload) {
        scratch.swap(impl.upload_scratch);
    }
    SCOPE_EXIT {
        if (scratch.capacity() <= MaxCachedUpload &&
            scratch.capacity() > impl.upload_scratch.capacity()) {
            scratch.swap(impl.upload_scratch);
        }
    };
    const bool stream_input = !cpu_visible && !s.sparse && !pool.host &&
                              size >= (u64{1} << 20) && size <= UntileFlightBudget::Chunk;
    const bool defer_bc = stream_input && s.host.bc_standin && impl.astc_gpu_enabled &&
                          (!s.smart_standin || s.standin_fresh || s.standin_pinned);
    const bool defer_untile = !cpu_visible && !s.sparse && !s.astc_gpu && !s.host.bc_standin &&
                              !s.host.needs_transcode && impl.untile_gpu_enabled &&
                              !IsLinearStorage(s.desc) &&
                              (stream_input || (size > UntileFlightBudget::Chunk &&
                                                size <= UntileFlightBudget::Limit &&
                                                !untile_budget.large_input));
    const bool defer_guest = defer_untile || defer_bc;
    const u8* data = defer_guest ? nullptr : impl.GuestBytes(pool, s.pool_offset, size, scratch);
    const auto log_guest = std::chrono::steady_clock::now();
    if (!defer_guest && !data) {
        return;
    }
    UploadPlan plan = PlanStorageUpload(s, size);
    u32 gpu_levels = s.HasGuestLevels() && s.contents_valid ? s.gpu_levels : 0;
    if (data) {
        for (u32 levels = gpu_levels; levels != 0; levels &= levels - 1) {
            const u32 level = static_cast<u32>(std::countr_zero(levels));
            if (HashGuestLevel(s, plan, level, data, size) != s.gpu_level_hashes[level]) {
                gpu_levels &= ~(u32{1} << level);
            }
        }
    }
    if (gpu_levels != 0) {
        std::erase_if(plan.pieces, [&](const UploadPiece& piece) {
            return (gpu_levels >> piece.level & 1) != 0;
        });
    }
    if (plan.unsupported) {
        if (s.host.guest_layout_differs) {
            impl.stats.depth_upload_unsupported.fetch_add(1, std::memory_order_relaxed);
        }
        LogOnce(fmt::format("storage upload skipped (format {:#x}): {}", s.desc.format,
                            plan.unsupported));
        return;
    }
    if (plan.pieces.empty() || plan.staging_size == 0) {
        return;
    }
    if (s.host.bc_standin && !RefitStandin(s, data, size)) {
        return;
    }
    if (!s.sparse && s.image && s.image.IsUnbacked()) {
        if (!std::exchange(s.contents_valid, true)) {
            impl.NoteBindlessStorageChanged(s);
        }
        s.origin = StorageOrigin::Gpu;
        s.linear_writeback_seq = 0;
        s.watch_valid = false;
        s.unchanged_checks = 0;
        return;
    }
    const auto log_planned = std::chrono::steady_clock::now();
    if (cpu_visible) {
        const auto begin = std::chrono::steady_clock::now();
        const bool tracked_upload = upload_tracked_pool != 0 && gpu_levels == 0;
        if (tracked_upload) {
            s.guest_hash = 0;
            s.sample_hash = 0;
            s.coherency_unhashed = true;
        } else {
            s.guest_hash = HashGuestBytes(data, size);
            s.sample_hash = SampleGuestBytes(data, size, impl.mario_kart_world);
            s.coherency_unhashed = false;
            impl.stats.hash_bytes.fetch_add(size, std::memory_order_relaxed);
        }
        s.cpu_trusted_pool = upload_tracked_pool;
        s.cpu_trusted_gen = upload_tracked_gen;
        s.cpu_full_gen = upload_tracked_gen;
        s.page_hashes.clear();
        impl.stats.hash_ns.fetch_add(
            static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                 std::chrono::steady_clock::now() - begin)
                                 .count()),
            std::memory_order_relaxed);
    }
    const auto log_hashed = std::chrono::steady_clock::now();
    auto log_staged = log_hashed;
    auto log_filled = log_hashed;
    UploadStats upload_stats;
    constexpr u64 MinUntimedUpload = u64{256} << 10;
    const bool untimed = size >= MinUntimedUpload && segments.back().has_gpu_span;
    if (untimed) {
        PauseGpuSpan();
    }
    const auto resume_gpu_span = [&] {
        if (untimed) {
            ResumeGpuSpan();
        }
    };
    bool on_gpu = false;
    if ((s.astc_gpu || s.host.bc_standin) && impl.astc_gpu_enabled &&
        plan.decode == UploadPlan::Decode::Astc) {
        on_gpu = s.host.bc_standin ? UploadAstcBcOnGpu(s, plan, pool, data, size)
                                   : UploadAstcOnGpu(s, plan, pool, data, size);
        if (on_gpu && Debug::Get().astc_verify && !s.host.bc_standin) {
            VerifyAstcGpu(s, plan, data, size);
        }
        if (!on_gpu) {
            impl.stats.astc_cpu_fallbacks.fetch_add(1, std::memory_order_relaxed);
        }
    }
    bool untiled_on_gpu = false;
    if (!on_gpu && !plan.linear && impl.untile_gpu_enabled &&
        plan.staging_size >= UNTILE_GPU_MIN_BYTES) {
        untiled_on_gpu = UploadUntileOnGpu(s, plan, pool, data, size);
        if (!untiled_on_gpu) {
            impl.stats.untile_cpu_fallbacks.fetch_add(1, std::memory_order_relaxed);
        }
    }
    StagingRange staging{};
    if (on_gpu) {
        impl.stats.astc_gpu_uploads.fetch_add(1, std::memory_order_relaxed);
        impl.stats.astc_gpu_bytes.fetch_add(size, std::memory_order_relaxed);
        log_staged = log_filled = std::chrono::steady_clock::now();
    } else if (untiled_on_gpu) {
        log_staged = log_filled = std::chrono::steady_clock::now();
    } else {
        if (defer_guest) {
            VC::GuestMemory* const memory = impl.guest.load(std::memory_order_acquire);
            scratch.resize_destructive(static_cast<size_t>(size));
            if (!memory || !ReadUploadBytes(*memory, pool.address + s.pool_offset, scratch.data(),
                                            static_cast<size_t>(size))) {
                resume_gpu_span();
                return;
            }
            data = scratch.data();
        }
        try {
            staging = AllocStaging(plan.staging_size, 64);
        } catch (const vk::Exception& exception) {
            if (exception.GetResult() != VK_ERROR_OUT_OF_DEVICE_MEMORY) {
                throw;
            }
            if (gpu_levels != 0) {
                s.force_upload = true;
            } else if (std::exchange(s.contents_valid, false)) {
                impl.NoteBindlessStorageChanged(s);
            }
            resume_gpu_span();
            LogOnce(fmt::format("storage staging ({}x{}x{}, format {:#x}, {} bytes) failed: {}",
                                s.extent.width, s.extent.height, s.layers, s.desc.format,
                                plan.staging_size, exception.what()));
            return;
        }
        log_staged = std::chrono::steady_clock::now();
        {
            const Common::FrameStats::Scope fill{Common::FrameStats::Cause::UploadFill};
            FillStorageUpload(s, plan, data, size, staging.pointer, &upload_stats);
        }
        log_filled = std::chrono::steady_clock::now();
        impl.stats.uploads.fetch_add(1, std::memory_order_relaxed);
        impl.stats.upload_bytes.fetch_add(plan.staging_size, std::memory_order_relaxed);
        impl.stats.decode_ns.fetch_add(upload_stats.decode_ns, std::memory_order_relaxed);
        impl.stats.decode_bytes.fetch_add(upload_stats.decode_bytes, std::memory_order_relaxed);
        if (s.host.bc_standin) {
            UploadBcFromStaging(s, plan, staging);
        } else {
            const std::vector<VkBufferImageCopy> regions =
                MakeUploadRegions(s, plan, staging.offset);
            const bool saved = track_writes;
            track_writes = false;
            PrepareImages({{&s, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL}});
            track_writes = saved;
            Cmd().CopyBufferToImage(staging.buffer, *s.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                    regions);
            MarkWritten(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
        }
    }
    resume_gpu_span();
    if (Debug::Get().upload_log ||
        (Common::FrameStats::Enabled() &&
         std::chrono::steady_clock::now() - log_begin >= std::chrono::milliseconds{1})) {
        const auto log_end = std::chrono::steady_clock::now();
        const auto ms = [](auto a, auto b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        LOG_INFO(
            Render_Vulkan,
            "[nvn] upload: present {} seq {} {}x{}x{} lv {} ly {} fmt {:#x} {} {} {} {:.2f} MB "
            "guest -> {:.2f} MB staged, pieces {}, pool flags {:#x} {} | ms: total {:.2f} "
            "guest {:.2f} plan {:.2f} hash {:.2f} staging {:.2f} fill {:.2f} record {:.2f} "
            "decode {:.2f}",
            impl.stats.presents.load(std::memory_order_relaxed), flight.seq, s.extent.width,
            s.extent.height, s.extent.depth, s.levels, s.layers, s.desc.format,
            on_gpu && s.host.bc_standin               ? "astcgpu-bc"
            : on_gpu                                  ? "astcgpu"
            : untiled_on_gpu                          ? "untilegpu"
            : plan.decode == UploadPlan::Decode::Astc ? "astc"
            : plan.decode == UploadPlan::Decode::Bcn  ? "bcn"
                                                      : "plain",
            plan.linear ? "linear" : "tiled", again ? "again" : "first", size / 1048576.0,
            plan.staging_size / 1048576.0, plan.pieces.size(), pool.flags,
            pool.IsVirtual() ? "virtual" : (pool.host ? "host" : "nohost"), ms(log_begin, log_end),
            ms(log_begin, log_guest), ms(log_guest, log_planned), ms(log_planned, log_hashed),
            ms(log_hashed, log_staged), ms(log_staged, log_filled), ms(log_filled, log_end),
            upload_stats.decode_ns / 1e6);
    }

    if (!std::exchange(s.contents_valid, true)) {
        impl.NoteBindlessStorageChanged(s);
    }
    s.origin = cpu_visible && gpu_levels == 0 ? StorageOrigin::Cpu : StorageOrigin::Gpu;
    s.gpu_levels = gpu_levels;
    s.linear_writeback_seq = 0;
    s.watch_valid = false;
    s.unchanged_checks = 0;
    const u64 now = impl.PollTick();
    s.next_check_tick = now + 1;
    s.next_full_tick = now + FULL_VERIFY_PRESENTS;
    s.sync_gen = again ? impl.write_clock : 0;
    s.pool_gen_seen = ~u64{0};
    if (s.scaled) {
        s.scale_state =
            Rescale::AfterNativeWrite();
    }
    if (size >= (u64{64} << 10) &&
        (!cpu_visible || s.host.needs_transcode || s.host.bc_standin ||
         (pool.flags & PoolFlag::Compressible) != 0 ||
         (!s.dynamic && size >= (u64{256} << 10)))) {
        impl.HintColdGuestSpan(pool, s.pool_offset, size);
    }
}

namespace {

struct ImportedRange {
    VkBuffer buffer{};
    u64 offset{};
    u64 size{};
};

std::optional<ImportedRange> FindImportedRange(Pool& pool, u64 offset, u64 size) {
    if (size == 0 || pool.pending.load(std::memory_order_acquire) || pool.upload_pending ||
        offset > pool.size || size > pool.size - offset) {
        return std::nullopt;
    }
    if (pool.backing == Pool::Backing::Imported) {
        return ImportedRange{pool.Handle(), offset, pool.size};
    }
    if (pool.backing != Pool::Backing::Mirror || pool.HasPendingMirrorWrite(offset, size)) {
        return std::nullopt;
    }
    if (const Pool::SplitRun* const run = pool.FindSplitRun(offset, size)) {
        return ImportedRange{*run->imported.buffer, offset - run->offset, run->size};
    }
    return std::nullopt;
}

}

void Recorder::UploadSparseImported(Storage& s, const Pool& pool, std::vector<u32>& tiles,
                                    const AstcBcTranscoder* transcoder,
                                    const AstcGpuDecoder::Level& tile_level) {
    if (tiles.empty() || !impl.tex_hash_tracked || s.aspect != VK_IMAGE_ASPECT_COLOR_BIT) {
        return;
    }
    SparseBacking& sparse = *s.sparse;
    const SparseLayout& layout = sparse.Layout();
    UntileGpu* untile = nullptr;
    const UntileGpu::Piece shape{
        .columns = layout.shape.tile_cols,
        .rows = layout.shape.tile_rows,
        .slices = 1,
        .bytes_per_block = layout.block.bytes,
        .tile_height = layout.shape.tile_h,
        .tile_depth = 0,
        .native_tiling = !s.desc.maxwell_gob_layout,
    };
    if (!transcoder) {
        if (s.host.bc_standin || s.host.needs_transcode || s.host.guest_layout_differs ||
            !impl.untile_gpu_enabled || !UntileGpu::Fits(shape) ||
            UntileGpu::InputSize(shape) != SPARSE_TILE_BYTES ||
            UntileGpu::OutputSize(shape) != SPARSE_TILE_BYTES) {
            return;
        }
        untile = impl.Untile();
        if (!untile || SPARSE_TILE_BYTES > untile->MaxRange()) {
            return;
        }
    }
    const u64 alignment = untile ? untile->OffsetAlignment()
                                 : (std::max)(u64{16}, impl.device.GetStorageBufferAlignment());
    const auto log_begin = std::chrono::steady_clock::now();
    std::vector<SparseTileSource> sources(tiles.size());
    for (size_t i = 0; i < tiles.size(); ++i) {
        auto& source = sources[i];
        if (!impl.ResolveVirtualRange(pool, s.pool_offset + layout.TileOffset(tiles[i]),
                                      SPARSE_TILE_BYTES, source.physical, source.offset)) {
            source = {};
        }
    }
    TrackSparseTiles(impl, sources);
    struct Batch {
        u64 size{};
        std::vector<size_t> tiles;
        std::vector<u64> offsets;
    };
    std::map<VkBuffer, Batch> batches;
    std::vector<bool> taken(tiles.size());
    size_t count = 0;
    size_t untracked = 0;
    size_t unimported = 0;
    Pool* refused = nullptr;
    for (size_t i = 0; i < tiles.size(); ++i) {
        const auto& source = sources[i];
        if (source.generation == 0) {
            ++untracked;
            refused = source.physical ? source.physical : refused;
            continue;
        }
        const auto range = FindImportedRange(*source.physical, source.offset, SPARSE_TILE_BYTES);
        if (!range || range->offset % alignment != 0) {
            ++unimported;
            refused = source.physical;
            continue;
        }
        if (draw.HasShadows()) {
            draw.FlushShadowsOverlapping(*source.physical, source.offset, SPARSE_TILE_BYTES);
        }
        impl.NoteUse(*source.physical, flight.seq);
        Batch& batch = batches[range->buffer];
        batch.size = range->size;
        batch.tiles.push_back(i);
        batch.offsets.push_back(range->offset);
        taken[i] = true;
        ++count;
    }
    if (refused && Common::FrameStats::Enabled() && untracked + unimported >= 64) {
        LOG_INFO(Render_Vulkan,
                 "[nvn] sparse upload: {}x{}x{} fmt {:#x}: {} of {} tiles staged ({} untracked, {} "
                 "outside imported memory), last from pool {:#x} ({:#x} bytes, flags {:#x}, backing "
                 "{}, {} runs, mirror writes {})",
                 s.extent.width, s.extent.height, layout.layers, s.desc.format,
                 untracked + unimported, tiles.size(), untracked, unimported, refused->address,
                 refused->size, refused->flags, static_cast<u32>(refused->backing),
                 refused->split_runs.size(), refused->HasPendingMirrorWrite(0, refused->size));
    }
    if (count == 0) {
        return;
    }
    FlushPending();
    const auto region_of = [&](size_t i, u64 buffer_offset) {
        const SparseTileRef ref = layout.Tile(tiles[i]);
        const SparseRect rect = layout.TileRect(ref);
        return VkBufferImageCopy{
            .bufferOffset = buffer_offset,
            .bufferRowLength = layout.tile_width,
            .bufferImageHeight = layout.tile_height,
            .imageSubresource = {s.aspect, ref.level, ref.layer, 1},
            .imageOffset = {static_cast<s32>(rect.x), static_cast<s32>(rect.y), 0},
            .imageExtent = {rect.width, rect.height, 1},
        };
    };
    constexpr size_t BATCH_TILES = static_cast<size_t>((u64{32} << 20) / SPARSE_TILE_BYTES);
    for (const auto& [buffer, batch] : batches) {
        for (size_t first = 0; first < batch.tiles.size(); first += BATCH_TILES) {
            const size_t part = (std::min)(BATCH_TILES, batch.tiles.size() - first);
            if (transcoder) {
                std::vector<AstcGpuDecoder::Level> levels;
                std::vector<BcChunk> chunks;
                levels.reserve(part);
                chunks.reserve(part);
                for (size_t j = first; j < first + part; ++j) {
                    levels.emplace_back(tile_level).offset = batch.offsets[j];
                    const auto region = region_of(batch.tiles[j], 0);
                    chunks.push_back({region.imageSubresource.mipLevel,
                                      region.imageSubresource.baseArrayLayer, 1,
                                      region.imageExtent.width, region.imageExtent.height,
                                      static_cast<u32>(region.imageOffset.x),
                                      static_cast<u32>(region.imageOffset.y)});
                }
                if (!RecordAstcBc(s, *transcoder, {buffer, 0, batch.size}, levels, chunks)) {
                    return;
                }
                MarkWritten(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
                continue;
            }
            const u64 bytes = part * SPARSE_TILE_BYTES;
            const VkBuffer scratch = AcquireUntileScratch(bytes);
            if (!scratch) {
                return;
            }
            const auto slice =
                PlanUntileSlice(untile_scratch->used, untile_scratch->size, bytes, alignment);
            std::vector<UntileGpu::Piece> pieces;
            std::vector<VkBufferImageCopy> regions;
            pieces.reserve(part);
            regions.reserve(part);
            for (size_t j = 0; j < part; ++j) {
                auto& piece = pieces.emplace_back(shape);
                piece.input_offset = batch.offsets[first + j];
                piece.output_offset = slice.offset + j * SPARSE_TILE_BYTES;
                regions.push_back(region_of(batch.tiles[first + j], piece.output_offset));
            }
            FlushPending();
            if (slice.reuse) {
                Cmd().PipelineBarrier(
                    VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                    VkMemoryBarrier{.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                                    .srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
                                    .dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT});
            }
            untile->Record(Cmd(), buffer, scratch, pieces);
            MarkWritten(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT);
            const bool saved = std::exchange(track_writes, false);
            PrepareImages({{&s, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL}});
            track_writes = saved;
            Cmd().CopyBufferToImage(scratch, *s.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                    regions);
            MarkWritten(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
            untile_scratch->used = slice.offset + bytes;
        }
    }
    std::vector<u32> rest;
    rest.reserve(tiles.size() - count);
    for (size_t i = 0; i < tiles.size(); ++i) {
        if (taken[i]) {
            sparse.GuestSnapshot(tiles[i]).CaptureOverwrite(impl, sources[i]);
        } else {
            rest.push_back(tiles[i]);
        }
    }
    tiles = std::move(rest);
    impl.stats.uploads.fetch_add(count, std::memory_order_relaxed);
    impl.stats.upload_bytes.fetch_add(count * SPARSE_TILE_BYTES, std::memory_order_relaxed);
    impl.stats.sparse_imported_tiles.fetch_add(count, std::memory_order_relaxed);
    const std::chrono::duration<double, std::milli> elapsed =
        std::chrono::steady_clock::now() - log_begin;
    if (Debug::Get().upload_log || (Common::FrameStats::Enabled() && elapsed.count() >= 1.0)) {
        LOG_INFO(Render_Vulkan,
                 "[nvn] sparse upload: present {} seq {} {}x{}x{} fmt {:#x}: {} tiles read from "
                 "guest memory by the GPU, {} left, {} buffers, {:.2f} ms",
                 impl.stats.presents.load(std::memory_order_relaxed), flight.seq, s.extent.width,
                 s.extent.height, layout.layers, s.desc.format, count, tiles.size(),
                 batches.size(), elapsed.count());
    }
}

void Recorder::SyncSparse(Storage& s, bool will_overwrite) {
    SparseBacking& sparse = *s.sparse;
    if (!std::exchange(s.contents_valid, true)) {
        impl.NoteBindlessStorageChanged(s);
    }
    if (!sparse.HasWork()) {
        return;
    }
    const Common::FrameStats::Scope stall{Common::FrameStats::Cause::TextureUpload};
    SparseBacking::Uploads uploads;
    {
        const Common::FrameStats::Scope bind{Common::FrameStats::Cause::UploadBind};
        if (!sparse.Prepare(impl, s, uploads, s.weak_from_this().lock())) {
            return;
        }
    }
    if (!uploads.zero_tails.empty() && s.aspect == VK_IMAGE_ASPECT_COLOR_BIT) {
        const auto& sparse_layout = sparse.Layout();
        const BlockInfo block = s.host.bc_standin ? BlockInfo{BcStandinBlockBytes(s.host), 4, 4}
                                : s.host.needs_transcode
                                    ? BlockInfo{DecodedTexelBytes(s.host), 1, 1}
                                    : sparse_layout.block;
        for (u32 layer : uploads.zero_tails) {
            u64 bytes = 0;
            std::vector<VkBufferImageCopy> regions;
            for (u32 level = static_cast<u32>(sparse_layout.level.size()); level < s.levels;
                 ++level) {
                const u32 width = (std::max)(s.extent.width >> level, 1u);
                const u32 height = (std::max)(s.extent.height >> level, 1u);
                bytes = (bytes + 15) / 16 * 16;
                regions.push_back({.bufferOffset = bytes,
                                   .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, level, layer, 1},
                                   .imageExtent = {width, height, 1}});
                bytes += u64{(width + block.width - 1) / block.width} *
                         ((height + block.height - 1) / block.height) * block.bytes;
            }
            if (bytes != 0) {
                const StagingRange staging = AllocStaging(bytes, 16);
                std::memset(staging.pointer, 0, static_cast<size_t>(bytes));
                for (auto& region : regions) {
                    region.bufferOffset += staging.offset;
                }
                const bool saved = track_writes;
                track_writes = false;
                PrepareImages({{&s, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL}});
                track_writes = saved;
                Cmd().CopyBufferToImage(staging.buffer, *s.image,
                                        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, regions);
                MarkWritten(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
            }
        }
    }
    if (will_overwrite) {
        if (sparse.SharesPages() || impl.mario_kart_world) {
            sparse.CaptureOverwrites(impl, s, uploads.tiles);
        }
        return;
    }
    if (uploads.tiles.empty() && uploads.tails.empty()) {
        return;
    }
    const auto pool_it = impl.pools.find(s.pool_serial);
    if (pool_it == impl.pools.end()) {
        return;
    }
    const Pool& pool = *pool_it->second;
    const SparseLayout& layout = sparse.Layout();
    const u64 alignment = (std::max)(u64{64}, impl.device.GetStorageBufferAlignment());
    const bool full_tiles = !uploads.tiles.empty() && s.host.bc_standin &&
                            BcStandinOf(s.host) != AstcStandin::Bc7 &&
                            VideoCore::Surface::IsPixelFormatASTC(s.host.pixel_format) &&
                            SPARSE_TILE_BYTES % alignment == 0 && layout.tile_width % 4 == 0 &&
                            layout.tile_height % 4 == 0 &&
                            std::ranges::all_of(layout.level, [&](const SparseLevel& level) {
                                return level.width % layout.tile_width == 0 &&
                                       level.height % layout.tile_height == 0;
                            });
    const AstcBcTranscoder* direct = full_tiles ? impl.AstcBc() : nullptr;
    const AstcGpuDecoder* const two_pass =
        full_tiles && impl.mario_kart_world &&
                impl.device.GetDriverID() == VK_DRIVER_ID_AMD_PROPRIETARY &&
                SPARSE_TILE_BYTES <= impl.device.GetMaxStorageBufferRange()
            ? impl.AstcDecoder()
            : nullptr;
    const bool srgb = VideoCore::Surface::IsPixelFormatSRGB(s.host.pixel_format);
    const AstcGpuDecoder::Level tile_level{
        .columns = layout.shape.tile_cols,
        .rows = layout.shape.tile_rows,
        .layer_stride = SPARSE_TILE_BYTES,
        .block_width = layout.block.width,
        .block_height = layout.block.height,
        .tile_height = layout.shape.tile_h,
        .srgb = srgb,
        .native_tiling = !s.desc.maxwell_gob_layout,
    };
    if (direct || !two_pass) {
        UploadSparseImported(s, pool, uploads.tiles, direct, tile_level);
    }
    const u64 decoded_bytes = SparseTileStagingBytes(s, layout);
    const UploadPlan& tail_plan = sparse.TailPlan();
    const u64 tail_bytes = layout.TailSize();
    const auto align = [](u64 value) { return (value + 63) / 64 * 64; };
    constexpr u64 STAGING_BUDGET = u64{32} << 20;
    const u64 estimated_tile_bytes = direct || two_pass ? SPARSE_TILE_BYTES : decoded_bytes;
    const u64 est_bytes = static_cast<u64>(uploads.tiles.size()) * align(estimated_tile_bytes) +
                          static_cast<u64>(uploads.tails.size()) * align(tail_plan.staging_size);
    const bool held = est_bytes > STAGING_BUDGET && sparse_staging_budget.Hold(est_bytes);
    const bool bulk_upload =
        est_bytes > STAGING_BUDGET && !held && !draw.PassOpen() && !condition_open;
    const bool overlap = (held || bulk_upload) && estimated_tile_bytes <= STAGING_BUDGET / 2 &&
                         tail_plan.staging_size <= STAGING_BUDGET / 2;
    const u64 chunk_bytes = overlap ? STAGING_BUDGET / 2 : STAGING_BUDGET;
    struct UploadSlot {
        vk::Buffer buffer;
        u64 capacity{};
        u64 in_use_until{};
    };
    std::shared_ptr<std::array<UploadSlot, 2>> slots;
    if (bulk_upload) {
        slots = std::make_shared<std::array<UploadSlot, 2>>();
        flight.keepalive.push_back(slots);
    }
    const auto drain = [&](UploadSlot& slot) {
        if (slot.in_use_until) {
            const Common::FrameStats::Scope wait{Common::FrameStats::Cause::UploadGpuWait};
            WaitForSegment(slot.in_use_until);
            slot.in_use_until = 0;
        }
    };
    size_t slot_index = 0;
    size_t next_tile = 0;
    size_t next_tail = 0;
    while (next_tile < uploads.tiles.size() || next_tail < uploads.tails.size()) {
        const bool compressed = (direct || two_pass) && next_tile < uploads.tiles.size();
        const u64 tile_bytes = compressed ? SPARSE_TILE_BYTES : decoded_bytes;
        if (bulk_upload) {
            drain((*slots)[slot_index]);
        }
        u64 total = 0;
        const size_t first_tile = next_tile;
        std::vector<u64> tile_offsets;
        while (next_tile < uploads.tiles.size() &&
               (total == 0 || total + tile_bytes <= chunk_bytes)) {
            total = align(total);
            tile_offsets.push_back(total);
            total += tile_bytes;
            ++next_tile;
        }
        const size_t first_tail = next_tail;
        std::vector<u64> tail_offsets;
        while (!compressed && next_tail < uploads.tails.size() &&
               (total == 0 || total + tail_plan.staging_size <= chunk_bytes)) {
            total = align(total);
            tail_offsets.push_back(total);
            total += tail_plan.staging_size;
            ++next_tail;
        }
        StagingRange staging{};
        if (bulk_upload) {
            auto& slot = (*slots)[slot_index];
            if (!slot.buffer || slot.capacity < total) {
                slot.capacity = (std::max)(total, chunk_bytes);
                const VkBufferUsageFlags usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                                  (compressed ? VK_BUFFER_USAGE_STORAGE_BUFFER_BIT : 0);
                const Common::FrameStats::Scope buffers{Common::FrameStats::Cause::UploadBuffers};
                slot.buffer = impl.CreateHostBuffer(slot.capacity, usage, MemoryUsage::Upload,
                                                    AllocationKind::Staging);
            }
            staging.buffer = *slot.buffer;
            staging.offset = 0;
            staging.pointer = slot.buffer.Mapped().data();
        } else {
            staging = AllocStaging(total, compressed ? alignment : 64);
        }
        const bool terrain = impl.mario_kart_world && IsMkwTerrainMap(s) && !compressed &&
                             tile_bytes == SPARSE_TILE_BYTES && impl.untile_gpu_enabled;
        std::vector<SparseTileSource> sources(tile_offsets.size());
        if (impl.tex_hash_tracked) {
            for (size_t i = 0; i < sources.size(); ++i) {
                const u32 id = uploads.tiles[first_tile + i];
                auto& source = sources[i];
                if (!impl.ResolveVirtualRange(pool, s.pool_offset + layout.TileOffset(id),
                                              SPARSE_TILE_BYTES, source.physical, source.offset)) {
                    source = {};
                }
            }
            TrackSparseTiles(impl, sources);
        }
        std::vector<u64> hashes(tile_offsets.size());
        const auto log_begin = std::chrono::steady_clock::now();
        const auto tracked_copy = [&](size_t i) {
            return compressed && sources[i].generation != 0 && sources[i].physical->host;
        };
        const auto fill_tile = [&](size_t i) {
            const u32 id = uploads.tiles[first_tile + i];
            const auto& source = sources[i];
            u8* const destination = staging.pointer + tile_offsets[i];
            if (tracked_copy(i)) {
                std::memcpy(destination, source.physical->host + source.offset, SPARSE_TILE_BYTES);
                return;
            }
            thread_local std::vector<u8> bytes;
            if (source.generation != 0 && source.physical->host) {
                const u8* const begin = source.physical->host + source.offset;
                bytes.assign(begin, begin + SPARSE_TILE_BYTES);
            } else {
                bytes.resize(static_cast<size_t>(SPARSE_TILE_BYTES));
                impl.GatherVirtual(pool, s.pool_offset + layout.TileOffset(id), SPARSE_TILE_BYTES,
                                   bytes.data());
            }
            hashes[i] =
                Common::CityHash64(reinterpret_cast<const char*>(bytes.data()), bytes.size());
            if (compressed) {
                std::memcpy(destination, bytes.data(), bytes.size());
            } else {
                DecodeSparseTile(s, layout, bytes, {destination, static_cast<size_t>(tile_bytes)},
                                 tile_offsets.size() < 4);
            }
        };
        {
            const Common::FrameStats::Scope fill{Common::FrameStats::Cause::UploadFill};
            if (compressed && tile_offsets.size() < 4) {
                for (size_t i = 0; i < tile_offsets.size(); ++i) {
                    fill_tile(i);
                }
            } else {
                RunParallel(tile_offsets.size(), fill_tile);
            }
        }
        std::vector<VkBufferImageCopy> regions;
        regions.reserve(tile_offsets.size() + tail_offsets.size() * tail_plan.pieces.size());
        for (size_t i = 0; i < tile_offsets.size(); ++i) {
            const u32 id = uploads.tiles[first_tile + i];
            const SparseTileRef ref = layout.Tile(id);
            const SparseRect rect = layout.TileRect(ref);
            regions.push_back({
                .bufferOffset = staging.offset + tile_offsets[i],
                .bufferRowLength = layout.tile_width,
                .bufferImageHeight = layout.tile_height,
                .imageSubresource{
                    .aspectMask = s.aspect,
                    .mipLevel = ref.level,
                    .baseArrayLayer = ref.layer,
                    .layerCount = 1,
                },
                .imageOffset = {static_cast<s32>(rect.x), static_cast<s32>(rect.y), 0},
                .imageExtent = {rect.width, rect.height, 1},
            });
            const auto& source = sources[i];
            if (tracked_copy(i)) {
                sparse.GuestSnapshot(id).CaptureOverwrite(impl, source);
                continue;
            }
            sparse.GuestSnapshot(id) = {.hash = hashes[i],
                                        .pool_serial = source.physical ? source.physical->serial : 0,
                                        .generation = source.generation,
                                        .has_hash = true};
        }
        const bool batch_tails = tail_offsets.size() >= 4;
        const auto fill_tail = [&](size_t i) {
            const u32 layer = uploads.tails[first_tail + i];
            thread_local std::vector<u8> bytes;
            bytes.resize(static_cast<size_t>(tail_bytes));
            impl.GatherVirtual(pool,
                               s.pool_offset + static_cast<u64>(layer) * layout.layer_size +
                                   layout.tail_offset,
                               tail_bytes, bytes.data());
            FillStorageUpload(s, tail_plan, bytes.data(), bytes.size(),
                              staging.pointer + tail_offsets[i], nullptr, !batch_tails);
        };
        if (batch_tails) {
            RunParallel(tail_offsets.size(), fill_tail);
        } else {
            for (size_t i = 0; i < tail_offsets.size(); ++i) {
                fill_tail(i);
            }
        }
        for (size_t i = 0; i < tail_offsets.size(); ++i) {
            const u32 layer = uploads.tails[first_tail + i];
            for (VkBufferImageCopy region :
                 MakeUploadRegions(s, tail_plan, staging.offset + tail_offsets[i])) {
                region.imageSubresource.baseArrayLayer = layer;
                regions.push_back(region);
            }
        }
        if (terrain && !tile_offsets.empty()) {
            static const u64 empty_hash = [] {
                static const std::array<char, SPARSE_TILE_BYTES> zero{};
                return Common::CityHash64(zero.data(), zero.size());
            }();
            std::map<VkBuffer, std::vector<UntileGpu::Piece>> batches;
            std::vector<VkBufferImageCopy> gpu_regions;
            auto* untile = impl.Untile();
            for (size_t i = 0; untile && i < tile_offsets.size(); ++i) {
                const u32 id = uploads.tiles[first_tile + i];
                Pool* source = nullptr;
                u64 offset = 0;
                if (!impl.ResolveVirtualRange(pool, s.pool_offset + layout.TileOffset(id),
                                              SPARSE_TILE_BYTES, source, offset) || !source ||
                    source->pending.load(std::memory_order_acquire) || source->upload_pending ||
                    offset > source->size || SPARSE_TILE_BYTES > source->size - offset) {
                    continue;
                }
                const bool dirty = source->HasPendingMirrorWrite(offset, SPARSE_TILE_BYTES);
                if (hashes[i] != empty_hash && !dirty) {
                    continue;
                }
                VkBuffer input{};
                if (source->backing == Pool::Backing::Imported ||
                    source->backing == Pool::Backing::DeviceLocal ||
                    (source->backing == Pool::Backing::Mirror && dirty && source->buffer)) {
                    input = source->Handle();
                } else if (const auto* run = source->FindSplitRun(offset, SPARSE_TILE_BYTES)) {
                    input = *run->imported.buffer;
                    offset -= run->offset;
                }
                if (!input || offset % untile->OffsetAlignment() != 0) {
                    continue;
                }
                const UntileGpu::Piece piece{
                    .input_offset = offset,
                    .output_offset = gpu_regions.size() * SPARSE_TILE_BYTES,
                    .columns = layout.shape.tile_cols, .rows = layout.shape.tile_rows,
                    .slices = 1, .bytes_per_block = layout.block.bytes,
                    .tile_height = layout.shape.tile_h, .tile_depth = 0};
                if (!UntileGpu::Fits(piece) || UntileGpu::InputSize(piece) != SPARSE_TILE_BYTES ||
                    UntileGpu::OutputSize(piece) != SPARSE_TILE_BYTES) {
                    continue;
                }
                impl.NoteUse(*source, flight.seq);
                batches[input].push_back(piece);
                auto region = regions[i];
                region.bufferOffset = piece.output_offset;
                gpu_regions.push_back(region);
            }
            const u64 bytes = gpu_regions.size() * SPARSE_TILE_BYTES;
            if (const VkBuffer out = bytes ? AcquireUntileScratch(bytes) : VK_NULL_HANDLE) {
                FlushPending();
                const VkMemoryBarrier ready{.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                    .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT,
                    .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
                Cmd().PipelineBarrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, ready);
                for (auto& [input, pieces] : batches) {
                    untile->Record(Cmd(), input, out, pieces);
                }
                MarkWritten(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT);
                const bool saved = std::exchange(track_writes, false);
                PrepareImages({{&s, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL}});
                track_writes = saved;
                Cmd().CopyBufferToImage(out, *s.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, gpu_regions);
                MarkWritten(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
                untile_scratch->used = bytes;
                size_t next = 0;
                std::erase_if(regions, [&](const VkBufferImageCopy& r) {
                    if (next == gpu_regions.size()) return false;
                    const auto& g = gpu_regions[next];
                    if (g.imageOffset.x != r.imageOffset.x || g.imageOffset.y != r.imageOffset.y ||
                        g.imageSubresource.mipLevel != r.imageSubresource.mipLevel) return false;
                    ++next;
                    return true;
                });
            }
        }
        if (Debug::Get().upload_log) {
            LOG_INFO(Render_Vulkan,
                     "[nvn] sparse upload: {}x{}x{} fmt {:#x}: {} tiles, {} tails, {:.2f} MB "
                     "staged in {:.2f} ms ({} tiles mapped, {:.0f} MiB bound)",
                     s.extent.width, s.extent.height, layout.layers, s.desc.format,
                     tile_offsets.size(), tail_offsets.size(), total / 1048576.0,
                     std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                               log_begin)
                         .count(),
                     sparse.MappedTiles(), sparse.BoundBytes() / 1048576.0);
        }
        if (bulk_upload) {
            (*slots)[slot_index].buffer.Flush();
        }
        if (regions.empty()) {
            continue;
        }
        if (s.host.bc_standin) {
            std::vector<BcChunk> chunks;
            chunks.reserve(regions.size());
            for (const auto& region : regions) {
                chunks.push_back({region.imageSubresource.mipLevel,
                                  region.imageSubresource.baseArrayLayer, 1,
                                  region.imageExtent.width, region.imageExtent.height,
                                  static_cast<u32>(region.imageOffset.x),
                                  static_cast<u32>(region.imageOffset.y)});
            }
            if (compressed && direct) {
                std::vector<AstcGpuDecoder::Level> levels;
                levels.reserve(chunks.size());
                for (u64 offset : tile_offsets) {
                    auto& level = levels.emplace_back(tile_level);
                    level.offset = offset;
                }
                const VkDescriptorBufferInfo input{staging.buffer, staging.offset, total};
                if (!RecordAstcBc(s, *direct, input, levels, chunks)) {
                    direct = nullptr;
                    next_tile = first_tile;
                    continue;
                }
            } else {
                size_t next = 0;
                if (!RecordBcUpload(s, chunks, true, [&](const BcChunk&, BcScratch& scratch) {
                        VkBufferImageCopy region = regions[next++];
                        if (compressed) {
                            two_pass->RecordWithView(Cmd(), staging.buffer, region.bufferOffset,
                                                     SPARSE_TILE_BYTES, *scratch.view, tile_level);
                            return;
                        }
                        region.imageSubresource.mipLevel = 0;
                        region.imageSubresource.baseArrayLayer = 0;
                        region.imageOffset = {0, 0, 0};
                        Cmd().CopyBufferToImage(staging.buffer, *scratch.image,
                                                VK_IMAGE_LAYOUT_GENERAL, region);
                    })) {
                    sparse.MarkAllDirty();
                    if (std::exchange(s.contents_valid, false)) {
                        impl.NoteBindlessStorageChanged(s);
                    }
                    return;
                }
                if (compressed) {
                    impl.stats.astc_gpu_uploads.fetch_add(1, std::memory_order_relaxed);
                }
            }
        } else {
            const bool saved = track_writes;
            track_writes = false;
            PrepareImages({{&s, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL}});
            track_writes = saved;
            Cmd().CopyBufferToImage(staging.buffer, *s.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                    regions);
        }
        impl.stats.uploads.fetch_add(tile_offsets.size() + tail_offsets.size(),
                                     std::memory_order_relaxed);
        impl.stats.upload_bytes.fetch_add(total, std::memory_order_relaxed);
        MarkWritten(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
        if (bulk_upload) {
            auto& slot = (*slots)[slot_index];
            slot.in_use_until = SubmitForWait();
            BeginSegment();
            if (overlap) {
                slot_index ^= 1;
            }
        }
    }
    if (bulk_upload) {
        drain((*slots)[overlap ? slot_index ^ 1 : slot_index]);
        *slots = {};
    }
    if (s.origin == StorageOrigin::None) {
        s.origin = StorageOrigin::Cpu;
    }
}

bool Recorder::AstcGpuLevels(const Storage& s, const UploadPlan& plan, u64 input_offset,
                             const AstcGpuDecoder& decoder,
                             std::vector<AstcGpuDecoder::Level>& levels) {
    if (plan.linear || s.type != VK_IMAGE_TYPE_2D || s.samples != VK_SAMPLE_COUNT_1_BIT ||
        s.layers == 0 || s.layout.layer_size > 0xFFFFFFFFull || (s.layout.layer_size & 15) != 0) {
        return false;
    }
    const BlockInfo block = FormatBlockInfo(s.desc.format);
    levels.clear();
    levels.reserve((std::min<size_t>)(s.levels, plan.pieces.size()));
    for (const UploadPiece& piece : plan.pieces) {
        if (piece.layer != 0) {
            continue;
        }
        if (piece.slices != 1 ||
            ((input_offset + piece.guest_offset) % decoder.OffsetAlignment()) != 0) {
            return false;
        }
        levels.push_back({
            .level = piece.level,
            .layers = s.layers,
            .columns = piece.cols,
            .rows = piece.rows,
            .offset = piece.guest_offset,
            .layer_stride = static_cast<u32>(s.layout.layer_size),
            .block_width = block.width,
            .block_height = block.height,
            .tile_height = piece.tile_h,
            .tile_depth = piece.tile_d,
            .srgb = VideoCore::Surface::IsPixelFormatSRGB(s.host.pixel_format),
            .native_tiling = !s.desc.maxwell_gob_layout,
        });
    }
    return !levels.empty() && plan.pieces.size() == levels.size() * s.layers;
}

bool Recorder::UploadAstcOnGpu(Storage& s, const UploadPlan& plan, Pool& pool, const u8* data,
                               u64 size) {
    AstcGpuDecoder* const decoder = impl.AstcDecoder();
    if (!decoder || size != s.layout.size) {
        return false;
    }
    std::vector<AstcGpuDecoder::Level> levels;
    VkBuffer input{};
    u64 input_offset{};
    u64 input_size = size;
    if (const auto range = FindImportedRange(pool, s.pool_offset, size);
        range && AstcGpuLevels(s, plan, range->offset, *decoder, levels)) {
        input = range->buffer;
        input_offset = range->offset;
        input_size = range->size - range->offset;
        if (draw.HasShadows()) {
            draw.FlushShadowsOverlapping(pool, s.pool_offset, s.layout.size);
        }
    } else {
        constexpr u64 MinStagedAstcBytes = u64{4} << 10;
        constexpr u64 MaxStagedAstcBytes = u64{128} << 20;
        if (s.sparse || size < MinStagedAstcBytes || size > MaxStagedAstcBytes ||
            size > impl.device.GetMaxStorageBufferRange() ||
            !AstcGpuLevels(s, plan, 0, *decoder, levels)) {
            return false;
        }
        try {
            const StagingRange staging = AllocStaging(size, decoder->OffsetAlignment());
            CopyUploadBytes(staging.pointer, data, static_cast<size_t>(size));
            input = staging.buffer;
            input_offset = staging.offset;
        } catch (const vk::Exception& exception) {
            if (exception.GetResult() == VK_ERROR_DEVICE_LOST) {
                throw;
            }
            LogOnce(fmt::format("ASTC staging allocation failed: {}", exception.what()));
            return false;
        }
    }
    const bool saved = track_writes;
    track_writes = false;
    PrepareImages({{&s, VK_IMAGE_LAYOUT_GENERAL}});
    track_writes = saved;
    auto views = std::make_shared<std::vector<vk::ImageView>>(
        decoder->Record(Cmd(), input, input_offset, input_size, *s.image, levels));
    flight.keepalive.push_back(std::move(views));
    MarkWritten(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT);
    return true;
}

bool Recorder::UploadAstcBcOnGpu(Storage& s, const UploadPlan& plan, Pool& pool, const u8* data,
                                 u64 size) {
    AstcGpuDecoder* const decoder = impl.AstcDecoder();
    std::vector<AstcGpuDecoder::Level> levels;
    if (!decoder || size != s.layout.size || s.layout.size > pool.size - s.pool_offset) {
        return false;
    }
    VkBuffer input{};
    u64 input_offset{};
    u64 input_size = size;
    bool from_pool = false;
    constexpr u64 MinStagedAstcBytes = u64{4} << 10;
    constexpr u64 MaxStagedAstcBytes = u64{128} << 20;
    if (const auto range = FindImportedRange(pool, s.pool_offset, size);
        range && AstcGpuLevels(s, plan, range->offset, *decoder, levels)) {
        input = range->buffer;
        input_offset = range->offset;
        input_size = range->size - range->offset;
        from_pool = true;
    } else {
        if (s.sparse || size < MinStagedAstcBytes || !AstcGpuLevels(s, plan, 0, *decoder, levels)) {
            return false;
        }
    }
    const u64 max_range = impl.device.GetMaxStorageBufferRange();
    const u64 max_chunk_staged = (std::min<u64>)(MaxStagedAstcBytes, max_range);
    const u64 align = decoder->OffsetAlignment();
    bool stage_whole = !from_pool && size <= max_chunk_staged;
    bool stage_per_chunk = !from_pool && !stage_whole;
    std::vector<BcChunk> chunks;
    std::vector<AstcGpuDecoder::Level> chunk_levels;
    std::vector<u64> chunk_bytes;
    chunks.reserve(levels.size());
    chunk_levels.reserve(levels.size());
    chunk_bytes.reserve(levels.size());
    for (const AstcGpuDecoder::Level& level : levels) {
        const u32 width = (std::max)(s.extent.width >> level.level, 1u);
        const u32 height = (std::max)(s.extent.height >> level.level, 1u);
        for (const BcChunk& chunk :
             SplitBcUpload(level.level, 0, s.layers, width, height, level.TileRowTexels())) {
            const auto part = level.Slice(chunk.first_layer, chunk.layers, chunk.y, chunk.height);
            if (part.offset >= size) {
                return false;
            }
            const u64 part_bytes = (std::min)(size - part.offset, part.InputBytes());
            if (part_bytes == 0 || part_bytes > max_range) {
                return false;
            }
            if (from_pool) {
                if ((input_offset + part.offset) % align != 0) {
                    return false;
                }
            } else {
                if (stage_whole && (part.offset % align) != 0) {
                    stage_whole = false;
                    stage_per_chunk = true;
                }
                if (stage_per_chunk && part_bytes > max_chunk_staged) {
                    return false;
                }
            }
            chunks.push_back(chunk);
            chunk_levels.push_back(part);
            chunk_bytes.push_back(part_bytes);
        }
    }
    if (stage_whole) {
        try {
            const StagingRange staging = AllocStaging(size, align);
            if (data) {
                const Common::FrameStats::Scope fill{Common::FrameStats::Cause::UploadFill};
                CopyUploadBytes(staging.pointer, data, static_cast<size_t>(size));
            } else if (!CopyGuestToStaging(s, pool.address + s.pool_offset,
                                           {staging.pointer, static_cast<size_t>(size)},
                                           static_cast<size_t>(size))) {
                return false;
            }
            input = staging.buffer;
            input_offset = staging.offset;
        } catch (const vk::Exception& exception) {
            if (exception.GetResult() == VK_ERROR_DEVICE_LOST) {
                throw;
            }
            const bool chunks_fit = std::ranges::all_of(chunk_bytes, [max_chunk_staged](u64 bytes) {
                return bytes != 0 && bytes <= max_chunk_staged;
            });
            if (chunks_fit) {
                stage_whole = false;
                stage_per_chunk = true;
            } else {
                LogOnce(fmt::format("ASTC BC staging allocation failed: {}", exception.what()));
                return false;
            }
        }
    } else if (from_pool) {
        if (draw.HasShadows()) {
            draw.FlushShadowsOverlapping(pool, s.pool_offset, s.layout.size);
        }
        FlushPending();
    }
    if (stage_per_chunk && !data) {
        return false;
    }
    if (!stage_per_chunk && BcStandinOf(s.host) != AstcStandin::Bc7) {
        if (const auto* direct = impl.AstcBc()) {
            const VkDescriptorBufferInfo source{input, input_offset, input_size};
            if (RecordAstcBc(s, *direct, source, chunk_levels, chunks)) {
                MarkWritten(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
                return true;
            }
        }
    }
    size_t next = 0;
    bool chunk_oom = false;
    const bool recorded = RecordBcUpload(s, chunks, true, [&](const BcChunk&, BcScratch& scratch) {
        const size_t idx = next++;
        if (stage_per_chunk) {
            if (chunk_oom) {
                return;
            }
            try {
                const StagingRange staging = AllocStaging(chunk_bytes[idx], align);
                CopyUploadBytes(staging.pointer, data + chunk_levels[idx].offset,
                                static_cast<size_t>(chunk_bytes[idx]));
                AstcGpuDecoder::Level local_part = chunk_levels[idx];
                local_part.offset = 0;
                decoder->RecordWithView(Cmd(), staging.buffer, staging.offset, chunk_bytes[idx],
                                        *scratch.view, local_part);
            } catch (const vk::Exception& exception) {
                if (exception.GetResult() == VK_ERROR_DEVICE_LOST) {
                    throw;
                }
                LogOnce(fmt::format("ASTC BC chunk staging failed ({} bytes): {}",
                                    chunk_bytes[idx], exception.what()));
                chunk_oom = true;
            }
        } else {
            decoder->RecordWithView(Cmd(), input, input_offset, input_size, *scratch.view,
                                    chunk_levels[idx]);
        }
    });
    return recorded && !chunk_oom;
}

void Recorder::UploadBcFromStaging(Storage& s, const UploadPlan& plan,
                                   const StagingRange& staging) {
    std::vector<const UploadPiece*> pieces;
    pieces.reserve(plan.pieces.size());
    for (const UploadPiece& piece : plan.pieces) {
        pieces.push_back(&piece);
    }
    std::ranges::stable_sort(pieces, [](const UploadPiece* a, const UploadPiece* b) {
        return a->level != b->level ? a->level < b->level : a->layer < b->layer;
    });
    std::vector<BcChunk> chunks;
    std::vector<size_t> chunk_first;
    for (size_t i = 0; i < pieces.size();) {
        size_t end = i + 1;
        while (end < pieces.size() && pieces[end]->level == pieces[i]->level &&
               pieces[end]->layer == pieces[end - 1]->layer + 1) {
            ++end;
        }
        for (const BcChunk& chunk :
             SplitBcUpload(pieces[i]->level, pieces[i]->layer, static_cast<u32>(end - i),
                           pieces[i]->width, pieces[i]->height, 4)) {
            chunks.push_back(chunk);
            chunk_first.push_back(i + (chunk.first_layer - pieces[i]->layer));
        }
        i = end;
    }
    size_t next = 0;
    const auto fill = [&](const BcChunk& chunk, BcScratch& scratch) {
        const size_t first = chunk_first[next++];
        std::vector<VkBufferImageCopy> regions;
        regions.reserve(chunk.layers);
        for (u32 i = 0; i < chunk.layers; ++i) {
            const UploadPiece& piece = *pieces[first + i];
            regions.push_back({
                .bufferOffset =
                    staging.offset + piece.staging_offset + u64{chunk.y} * piece.width * 4,
                .bufferRowLength = 0,
                .bufferImageHeight = 0,
                .imageSubresource{
                    .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                    .mipLevel = 0,
                    .baseArrayLayer = i,
                    .layerCount = 1,
                },
                .imageOffset = {0, 0, 0},
                .imageExtent = {chunk.width, chunk.height, 1},
            });
        }
        Cmd().CopyBufferToImage(staging.buffer, *scratch.image, VK_IMAGE_LAYOUT_GENERAL, regions);
    };
    if (!RecordBcUpload(s, chunks, true, fill)) {
        if (std::exchange(s.contents_valid, false)) {
            impl.NoteBindlessStorageChanged(s);
        }
        LogOnce(fmt::format("BC stand-in upload (format {:#x}) failed: retrying on next use",
                            s.desc.format));
    }
}

bool Recorder::Restandin(Storage& s, AstcStandin standin, bool deferred) {
    if (deferred) {
        s.pending_standin = standin;
        impl.pending_standins.push_back(s.shared_from_this());
        return true;
    }
    if (s.image) {
        if (s.sparse) {
            impl.WaitSparseImageBinds(s);
        }
        auto old_image = std::make_shared<vk::Image>(std::move(s.image));
        auto old_views = std::make_shared<std::vector<vk::ImageView>>(
            impl.draw_resources ? impl.draw_resources->TakeStorageViews(s)
                                : std::vector<vk::ImageView>{});
        impl.retired.push_back({flight.seq, [old_image, old_views]() mutable {
                                    old_views->clear();
                                    *old_image = vk::Image{};
                                }});
        s.image = vk::Image{};
        impl.UnaccountImage(s);
    }
    impl.SetStandin(s, standin);
    s.current_layout = VK_IMAGE_LAYOUT_UNDEFINED;
    s.contents_valid = false;
    impl.NoteBindlessLayoutDirty(s);
    impl.NoteBindlessStorageChanged(s);
    NoteTouched(s.shared_from_this());
    return impl.EnsureImage(s);
}

bool Recorder::RefitStandin(Storage& s, const u8* data, u64 size) {
    if (!s.smart_standin) {
        return true;
    }
    const AstcStandin current = BcStandinOf(s.host);
    if (s.standin_pinned) {
        return current == AstcStandin::Bc3 || Restandin(s, AstcStandin::Bc3);
    }
    const bool srgb =
        VideoCore::Surface::IsPixelFormatSRGB(s.host.pixel_format) || s.standin_srgb_view;
    if (s.standin_fresh) {
        s.standin_fresh = false;
    } else {
        bool empty = false;
        const auto channels = impl.ClassifyStandin(s, data, size, empty);
        if (!empty && s.standin_empty) {
            s.standin_empty = false;
            s.standin_class = channels;
            const AstcStandin chosen =
                SmartFilterFor(s, SmartStandinFor(channels, srgb, impl.smart_bc), impl.smart_bc);
            return chosen == current || Restandin(s, chosen, true);
        }
        if (!empty && !StandinHolds(current, channels)) {
            static constexpr std::array<const char*, 4> NAMES{"L", "LA", "RGB", "RGBA"};
            const u64 refits = impl.smart_total.refits.fetch_add(1, std::memory_order_relaxed);
            impl.smart_window.refits.fetch_add(1, std::memory_order_relaxed);
            if (refits < 64) {
                LOG_INFO(Render_Vulkan,
                         "[nvn] smart BC: {} stand-in {}x{}x{} ({} levels, format {:#x}, pool "
                         "{:#x} +{:#x}) was {}, new bytes are {}: recreated as BC3",
                         AstcStandinName(current), s.extent.width, s.extent.height, s.layers,
                         s.levels, s.desc.format, s.pool_serial, s.pool_offset,
                         NAMES[static_cast<size_t>(s.standin_class)],
                         NAMES[static_cast<size_t>(channels)]);
            }
            s.standin_pinned = true;
            s.standin_class = Tegra::Texture::ASTC::Channels::Rgba;
            return Restandin(s, AstcStandin::Bc3);
        }
    }
    if (s.standin_srgb_view && (current == AstcStandin::Bc4 || current == AstcStandin::Bc5)) {
        s.pending_standin.reset();
        return Restandin(s,
                         SmartFilterFor(s, SmartStandinFor(s.standin_class, true, impl.smart_bc),
                                        impl.smart_bc));
    }
    return true;
}

void Recorder::ApplyPendingStandins() {
    if (impl.pending_standins.empty()) {
        return;
    }
    std::vector<std::weak_ptr<Storage>> pending{std::move(impl.pending_standins)};
    impl.pending_standins.clear();
    for (const std::weak_ptr<Storage>& weak : pending) {
        const std::shared_ptr<Storage> storage = weak.lock();
        if (!storage || !storage->pending_standin) {
            continue;
        }
        const AstcStandin standin = *storage->pending_standin;
        storage->pending_standin.reset();
        Restandin(*storage, standin, false);
    }
}

bool Recorder::PinStandin(Storage& s, std::string_view op) {
    if (!s.smart_standin || s.standin_pinned) {
        return true;
    }
    s.standin_pinned = true;
    s.standin_empty = false;
    s.standin_fresh = false;
    s.standin_class = Tegra::Texture::ASTC::Channels::Rgba;
    impl.smart_total.pinned.fetch_add(1, std::memory_order_relaxed);
    impl.smart_window.pinned.fetch_add(1, std::memory_order_relaxed);
    if (BcStandinOf(s.host) == AstcStandin::Bc3) {
        return true;
    }
    LogOnce(fmt::format("smart BC: {} of a {} stand-in (format {:#x}) recreates it as BC3",
                        op, AstcStandinName(BcStandinOf(s.host)), s.desc.format));
    if (!s.image) {
        impl.SetStandin(s, AstcStandin::Bc3);
        return true;
    }
    return Restandin(s, AstcStandin::Bc3);
}

bool Recorder::RecordAstcBc(Storage& s, const AstcBcTranscoder& transcoder,
                            VkDescriptorBufferInfo input,
                            std::span<const AstcGpuDecoder::Level> levels,
                            std::span<const BcChunk> chunks) {
    const u32 block_bytes = BcStandinBlockBytes(s.host);
    const u64 capacity = transcoder.ScratchBytes(chunks, block_bytes);
    const VkBuffer scratch = capacity ? AcquireUntileScratch(capacity) : VK_NULL_HANDLE;
    if (!scratch) {
        return false;
    }
    const u64 alignment = (std::max)(u64{16}, impl.device.GetStorageBufferAlignment());
    const auto slice = PlanUntileSlice(untile_scratch->used, untile_scratch->size, capacity, alignment);
    const bool saved = track_writes;
    track_writes = false;
    PrepareImages({{&s, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL}});
    track_writes = saved;
    BcUploadTimes* const times = BeginBcUpload(s);
    const bool encoded = transcoder.Record(
        Cmd(), input, scratch, capacity, slice.reuse, *s.image,
        BcBlocksOf(BcStandinOf(s.host), s.smart_standin), block_bytes, levels, chunks, slice.offset);
    if (times && encoded) {
        for (const auto& chunk : chunks) {
            times->uploads.back().bytes +=
                BcBlocksSize(chunk.width, chunk.height, chunk.layers, block_bytes);
        }
    }
    EndBcUpload(times);
    if (encoded) {
        untile_scratch->used = slice.offset + capacity;
        impl.stats.astc_bc_encodes.fetch_add(1, std::memory_order_relaxed);
    }
    return encoded;
}

bool Recorder::RecordBcUpload(Storage& s, std::span<const BcChunk> chunks, bool guest_contents,
                              const std::function<void(const BcChunk&, BcScratch&)>& fill) {
    BcGpuEncoder* const encoder = impl.BcEncoder();
    if (!encoder || chunks.empty()) {
        return false;
    }
    const u32 block_bytes = BcStandinBlockBytes(s.host);
    const AstcStandin kind = BcStandinOf(s.host);
    if (kind == AstcStandin::Bc7 && !encoder->HasBc7()) {
        return false;
    }
    const bool saved = track_writes;
    track_writes = track_writes && !guest_contents;
    PrepareImages({{&s, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL}});
    track_writes = saved;
    BcUploadTimes* const times = BeginBcUpload(s);
    bool recorded = false;
    const bool bc7 = kind == AstcStandin::Bc7;
    const BcBlocks bc_blocks = BcBlocksOf(kind, s.smart_standin);
    const bool bc_refine = s.smart_standin && impl.smart_bc.refine;
    std::array<std::shared_ptr<BcScratch>, Context::Impl::BC_SMALL_SCRATCH_COUNT> batch_scratches;
    std::array<VkImageMemoryBarrier, Context::Impl::BC_SMALL_SCRATCH_COUNT> batch_barriers;
    const auto chunk_texel_bytes = [](const BcChunk& c) {
        return u64{c.width} * c.height * c.layers * 4;
    };
    for (size_t i = 0; i < chunks.size();) {
        size_t batch_count = 0;
        if (chunk_texel_bytes(chunks[i]) <= Context::Impl::BC_SMALL_SCRATCH_MAX_BYTES) {
            while (i + batch_count < chunks.size() &&
                   batch_count < Context::Impl::BC_SMALL_SCRATCH_COUNT &&
                   chunk_texel_bytes(chunks[i + batch_count]) <=
                       Context::Impl::BC_SMALL_SCRATCH_MAX_BYTES) {
                const BcChunk& chunk = chunks[i + batch_count];
                std::shared_ptr<BcScratch> scratch = impl.AcquireBcScratchSlot(
                    batch_count, chunk.width, chunk.height, chunk.layers);
                if (!scratch) {
                    EndBcUpload(times);
                    return false;
                }
                flight.keepalive.push_back(scratch);
                batch_scratches[batch_count] = std::move(scratch);
                ++batch_count;
            }
        } else {
            const BcChunk& chunk = chunks[i];
            std::shared_ptr<BcScratch> scratch =
                impl.AcquireBcScratch(chunk.width, chunk.height, chunk.layers);
            if (!scratch) {
                EndBcUpload(times);
                return false;
            }
            flight.keepalive.push_back(scratch);
            batch_scratches[0] = std::move(scratch);
            batch_count = 1;
        }
        const VkMemoryBarrier reuse{
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
        };
        for (size_t j = 0; j < batch_count; ++j) {
            batch_barriers[j] = VkImageMemoryBarrier{
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                .pNext = nullptr,
                .srcAccessMask = 0,
                .dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = *batch_scratches[j]->image,
                .subresourceRange{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, VK_REMAINING_ARRAY_LAYERS},
            };
        }
        Cmd().PipelineBarrier(
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, 0, reuse, {},
            {batch_barriers.data(), batch_count});
        for (size_t j = 0; j < batch_count; ++j) {
            fill(chunks[i + j], *batch_scratches[j]);
        }
        const VkMemoryBarrier texels_written{
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
        };
        Cmd().PipelineBarrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                              VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, texels_written);
        for (size_t j = 0; j < batch_count; ++j) {
            const BcChunk& chunk = chunks[i + j];
            const u64 blocks_size = BcBlocksSize(chunk.width, chunk.height, chunk.layers, block_bytes);
            if (bc7) {
                encoder->RecordBc7(Cmd(), *batch_scratches[j]->view, chunk.width, chunk.height,
                                   chunk.layers, impl.bc7_quality, *batch_scratches[j]->modes,
                                   BcBlocksSize(chunk.width, chunk.height, chunk.layers, 8),
                                   *batch_scratches[j]->blocks, blocks_size);
            } else {
                encoder->Record(Cmd(), *batch_scratches[j]->view, chunk.width, chunk.height,
                                chunk.layers, bc_blocks, bc_refine, *batch_scratches[j]->blocks,
                                blocks_size);
            }
        }
        const VkMemoryBarrier blocks_written{
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
        };
        Cmd().PipelineBarrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                              0, blocks_written);
        for (size_t j = 0; j < batch_count; ++j) {
            const BcChunk& chunk = chunks[i + j];
            const u32 blocks_x = (chunk.width + 3) / 4;
            const u32 blocks_y = (chunk.height + 3) / 4;
            const u64 blocks_size = BcBlocksSize(chunk.width, chunk.height, chunk.layers, block_bytes);
            const VkBufferImageCopy region{
                .bufferOffset = 0,
                .bufferRowLength = blocks_x * 4,
                .bufferImageHeight = blocks_y * 4,
                .imageSubresource{
                    .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                    .mipLevel = chunk.level,
                    .baseArrayLayer = chunk.first_layer,
                    .layerCount = chunk.layers,
                },
                .imageOffset = {static_cast<s32>(chunk.x), static_cast<s32>(chunk.y), 0},
                .imageExtent = {chunk.width, chunk.height, 1},
            };
            Cmd().CopyBufferToImage(*batch_scratches[j]->blocks, *s.image,
                                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, region);
            if (times) {
                times->uploads.back().bytes += blocks_size;
            }
            recorded = true;
        }
        for (size_t j = 0; j < batch_count; ++j) {
            batch_scratches[j].reset();
        }
        i += batch_count;
    }
    EndBcUpload(times);
    if (recorded) {
        MarkWritten(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
        impl.stats.astc_bc_encodes.fetch_add(1, std::memory_order_relaxed);
    }
    return recorded;
}

BcUploadTimes* Recorder::BeginBcUpload(const Storage& s) {
    BcUploadTimes* const times = BcTimes();
    if (times) {
        const u32 query = static_cast<u32>(times->uploads.size() * 2);
        times->uploads.push_back({
            .width = s.extent.width,
            .height = s.extent.height,
            .layers = s.layers,
            .levels = s.levels,
            .format = s.desc.format,
            .kind = AstcStandinName(BcStandinOf(s.host)),
        });
        Cmd().WriteTimestamp(VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, *times->pool, query);
    }
    return times;
}

void Recorder::EndBcUpload(BcUploadTimes* times) {
    if (times) {
        const u32 query = static_cast<u32>(times->uploads.size() * 2 - 1);
        Cmd().WriteTimestamp(VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, *times->pool, query);
    }
}

BcUploadTimes* Recorder::BcTimes() {
    if (!impl.bc_timing) {
        return nullptr;
    }
    if (!flight.bc_times) {
        auto times = std::make_unique<BcUploadTimes>();
        try {
            times->pool = impl.device.GetLogical().CreateQueryPool({
                .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
                .pNext = nullptr,
                .flags = 0,
                .queryType = VK_QUERY_TYPE_TIMESTAMP,
                .queryCount = BcUploadTimes::CAPACITY * 2,
                .pipelineStatistics = 0,
            });
        } catch (const vk::Exception&) {
            impl.bc_timing = false;
            return nullptr;
        }
        if (impl.device.IsHostQueryResetSupported()) {
            impl.device.GetLogical().ResetQueryPool(*times->pool, 0, BcUploadTimes::CAPACITY * 2);
        } else {
            Cmd().ResetQueryPool(*times->pool, 0, BcUploadTimes::CAPACITY * 2);
        }
        times->uploads.reserve(BcUploadTimes::CAPACITY);
        flight.bc_times = std::move(times);
    }
    if (flight.bc_times->uploads.size() >= BcUploadTimes::CAPACITY) {
        impl.bc_window.untimed.fetch_add(1, std::memory_order_relaxed);
        return nullptr;
    }
    return flight.bc_times.get();
}

bool Recorder::UploadUntileOnGpu(Storage& s, const UploadPlan& plan, Pool& pool, const u8* data,
                                 u64 size) {
    if (plan.decode != UploadPlan::Decode::None) {
        LogOnce(fmt::format("GPU untile: format {:#x} untiles on the CPU, which decodes its blocks",
                            s.desc.format));
        return false;
    }
    UntileGpu* const untile = impl.Untile();
    if (!untile) {
        return false;
    }
    const BlockInfo block = FormatBlockInfo(s.desc.format);
    const u64 alignment = (std::max)(untile->OffsetAlignment(), u64{64});
    const auto align = [alignment](u64 value) {
        return (value + alignment - 1) / alignment * alignment;
    };
    UploadPlan linear = plan;
    std::vector<UntileGpu::Piece> pieces;
    pieces.reserve(linear.pieces.size());
    bool direct =
        !pool.pending.load(std::memory_order_acquire) &&
        (pool.backing == Pool::Backing::Imported || pool.backing == Pool::Backing::DeviceLocal);
    if (direct && pool.backing == Pool::Backing::DeviceLocal && pool.upload_pending) {
        impl.EnsureBacking(pool);
        direct = pool.backing == Pool::Backing::DeviceLocal && !pool.upload_pending;
    }
    VkBuffer direct_buffer = direct ? pool.Handle() : VK_NULL_HANDLE;
    u64 direct_offset = s.pool_offset;
    if (!direct) {
        if (const auto range = FindImportedRange(pool, s.pool_offset, size)) {
            direct = true;
            direct_buffer = range->buffer;
            direct_offset = range->offset;
        }
    }
    for (const UploadPiece& piece : linear.pieces) {
        UntileGpu::Piece gpu{
            .input_offset = 0,
            .output_offset = 0,
            .columns = piece.cols,
            .rows = piece.rows,
            .slices = piece.slices,
            .bytes_per_block = block.bytes,
            .tile_height = piece.tile_h,
            .tile_depth = piece.tile_d,
            .native_tiling = !s.desc.maxwell_gob_layout,
        };
        const u64 needed = UntileGpu::InputSize(gpu);
        if (!UntileGpu::Fits(gpu) || needed > untile->MaxRange() ||
            UntileGpu::OutputSize(gpu) > untile->MaxRange()) {
            LogOnce(fmt::format("GPU untile: a {}x{}x{} level of format {:#x} is beyond the "
                                "shader's 32-bit addressing, untiled on the CPU",
                                piece.width, piece.height, piece.depth, s.desc.format));
            return false;
        }
        if (piece.guest_offset + needed > size ||
            (direct_offset + piece.guest_offset) % untile->OffsetAlignment() != 0) {
            direct = false;
        }
        pieces.push_back(gpu);
    }
    if (pieces.empty()) {
        return false;
    }
    StagingRange gathered{};
    if (!data) {
        VC::GuestMemory* const memory = impl.guest.load(std::memory_order_acquire);
        if (!memory) {
            return false;
        }
        const u64 address = pool.address + s.pool_offset;
        if (direct) {
            if (!UntileRangeMapped(address, size, [&](u64 va) { return memory->Pointer(va); })) {
                return false;
            }
        } else {
            UntileGuestSpan span{size};
            for (size_t i = 0; i < pieces.size(); ++i) {
                if (!span.Include(linear.pieces[i].guest_offset, UntileGpu::InputSize(pieces[i]),
                                  untile->OffsetAlignment())) {
                    return false;
                }
            }
            if (!untile_budget.Reserve(span.bytes, 0)) {
                return false;
            }
            try {
                gathered = AllocStaging(span.bytes, alignment);
            } catch (const vk::Exception& exception) {
                if (exception.GetResult() == VK_ERROR_DEVICE_LOST) {
                    throw;
                }
                LogOnce(fmt::format("GPU untile staging allocation ({} bytes) failed: {}",
                                    span.bytes, exception.what()));
                return false;
            }
            if (!CopyGuestToStaging(s, address,
                                    {gathered.pointer, static_cast<size_t>(span.bytes)},
                                    static_cast<size_t>(size))) {
                return false;
            }
        }
    }
    const bool shared_input = direct || gathered.buffer != VK_NULL_HANDLE;
    constexpr u64 CHUNK_LIMIT = UntileFlightBudget::Chunk;
    struct UntileChunk {
        size_t begin{};
        size_t end{};
        u64 output_size{};
        u64 input_size{};
    };
    std::vector<UntileChunk> chunks;
    for (size_t i = 0; i < pieces.size(); ++i) {
        const u64 out_bytes = linear.pieces[i].staging_size;
        const u64 in_bytes = UntileGpu::InputSize(pieces[i]);
        const bool need_new =
            chunks.empty() || align(chunks.back().output_size) + out_bytes > CHUNK_LIMIT ||
            (!shared_input && align(chunks.back().input_size) + in_bytes > CHUNK_LIMIT);
        if (need_new) {
            chunks.push_back(UntileChunk{.begin = i, .end = i});
        }
        UntileChunk& cur = chunks.back();
        cur.output_size = align(cur.output_size);
        linear.pieces[i].staging_offset = cur.output_size;
        pieces[i].output_offset = cur.output_size;
        cur.output_size += out_bytes;
        if (!shared_input) {
            cur.input_size = align(cur.input_size);
            pieces[i].input_offset = cur.input_size;
            cur.input_size += in_bytes;
        } else {
            pieces[i].input_offset =
                (direct ? direct_offset : gathered.offset) + linear.pieces[i].guest_offset;
        }
        cur.end = i + 1;
    }
    if (direct && draw.HasShadows()) {
        draw.FlushShadowsOverlapping(pool, s.pool_offset, size);
    }
    std::vector<VkBufferImageCopy> all_regions = MakeUploadRegions(s, linear, 0);
    u64 max_small_out = 0;
    for (const UntileChunk& chunk : chunks) {
        const u64 out_alloc = (chunk.output_size + 3) & ~u64{3};
        if (out_alloc <= CHUNK_LIMIT) {
            max_small_out = (std::max)(max_small_out, out_alloc);
        }
    }
    for (const UntileChunk& chunk : chunks) {
        const u64 out_alloc_size = (chunk.output_size + 3) & ~u64{3};
        const bool giant_output = out_alloc_size > CHUNK_LIMIT;
        const bool giant_input = chunk.input_size > CHUNK_LIMIT;
        const bool can_flush = !draw.PassOpen() && !condition_open && !in_segment_end;
        const bool retain = (giant_output || giant_input) &&
                            untile_budget.Reserve(chunk.input_size, out_alloc_size);
        const bool flush_giant = (giant_output || giant_input) && !retain && can_flush;

        VkBuffer output_handle = VK_NULL_HANDLE;
        std::shared_ptr<vk::Buffer> local_output;
        UntileScratchSlice slice;
        if (!giant_output || retain) {
            output_handle = AcquireUntileScratch((std::max)(max_small_out, out_alloc_size));
            if (output_handle == VK_NULL_HANDLE) {
                return false;
            }
            slice = PlanUntileSlice(untile_scratch->used, untile_scratch->size, out_alloc_size,
                                    alignment);
            for (size_t i = chunk.begin; i < chunk.end; ++i) {
                pieces[i].output_offset += slice.offset;
                all_regions[i].bufferOffset += slice.offset;
            }
        } else {
            try {
                local_output = std::make_shared<vk::Buffer>(impl.CreateHostBuffer(
                    out_alloc_size,
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                    MemoryUsage::DeviceLocal));
            } catch (const vk::Exception& exception) {
                if (exception.GetResult() == VK_ERROR_DEVICE_LOST) {
                    throw;
                }
                LogOnce(fmt::format("GPU untile: no device-local output buffer ({}), untiled on the CPU",
                                    exception.what()));
                return false;
            }
            output_handle = **local_output;
        }

        VkBuffer input = VK_NULL_HANDLE;
        vk::Buffer local_staging;
        if (shared_input) {
            input = direct ? direct_buffer : gathered.buffer;
        } else {
            constexpr u64 COPY_SLICE = u64{1} << 20;
            struct Slice {
                u8* destination;
                const u8* source;
                u64 copy;
                u64 zero;
            };
            u8* staging_ptr = nullptr;
            u64 staging_offset = 0;
            if (flush_giant) {
                try {
                    local_staging = impl.CreateHostBuffer(chunk.input_size,
                                                          VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                                              VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                                          MemoryUsage::Upload,
                                                          AllocationKind::Staging);
                } catch (const vk::Exception& exception) {
                    if (exception.GetResult() == VK_ERROR_DEVICE_LOST) {
                        throw;
                    }
                    LogOnce(fmt::format("GPU untile staging allocation ({} bytes) failed: {}",
                                        chunk.input_size, exception.what()));
                    return false;
                }
                input = *local_staging;
                staging_ptr = local_staging.Mapped().data();
            } else {
                try {
                    const StagingRange staging = AllocStaging(chunk.input_size, alignment);
                    input = staging.buffer;
                    staging_offset = staging.offset;
                    staging_ptr = staging.pointer;
                } catch (const vk::Exception& exception) {
                    if (exception.GetResult() == VK_ERROR_DEVICE_LOST) {
                        throw;
                    }
                    LogOnce(fmt::format("GPU untile staging allocation ({} bytes) failed: {}",
                                        chunk.input_size, exception.what()));
                    return false;
                }
            }
            std::vector<Slice> slices;
            for (size_t i = chunk.begin; i < chunk.end; ++i) {
                const u64 guest_offset = linear.pieces[i].guest_offset;
                const u64 needed = UntileGpu::InputSize(pieces[i]);
                const u64 available = (std::min)(needed, size - guest_offset);
                u8* const destination = staging_ptr + pieces[i].input_offset;
                for (u64 offset = 0; offset < needed; offset += COPY_SLICE) {
                    const u64 end = (std::min)(offset + COPY_SLICE, needed);
                    const u64 copy = offset < available ? (std::min)(end, available) - offset : 0;
                    slices.push_back({destination + offset,
                                      copy != 0 ? data + guest_offset + offset : nullptr, copy,
                                      end - offset - copy});
                }
                pieces[i].input_offset += staging_offset;
            }
            const auto fill = [&slices](size_t index) {
                const Slice& part = slices[index];
                if (part.copy != 0) {
                    std::memcpy(part.destination, part.source, static_cast<size_t>(part.copy));
                }
                if (part.zero != 0) {
                    std::memset(part.destination + part.copy, 0,
                                static_cast<size_t>(part.zero));
                }
            };
            if (chunk.input_size >= COPY_SLICE) {
                RunParallel(slices.size(), fill);
            } else {
                for (size_t i = 0; i < slices.size(); ++i) {
                    fill(i);
                }
            }
            if (flush_giant) {
                local_staging.Flush();
            }
        }

        FlushPending();
        if (slice.reuse) {
            const VkMemoryBarrier reuse_barrier{
                .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                .pNext = nullptr,
                .srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
                .dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
            };
            Cmd().PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT,
                                  VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, reuse_barrier);
        }
        untile->Record(Cmd(), input, output_handle,
                       std::span<const UntileGpu::Piece>{pieces.data() + chunk.begin,
                                                         chunk.end - chunk.begin});
        MarkWritten(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_ACCESS_SHADER_WRITE_BIT);
        const bool saved = track_writes;
        track_writes = false;
        PrepareImages({{&s, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL}});
        track_writes = saved;
        Cmd().CopyBufferToImage(output_handle, *s.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                vk::Span<VkBufferImageCopy>{all_regions.data() + chunk.begin,
                                                            chunk.end - chunk.begin});
        MarkWritten(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
        if (flush_giant) {
            FlushAndWait();
            if (untile_scratch) {
                untile_scratch->used = 0;
            }
        } else if (local_output) {
            flight.keepalive.push_back(std::move(local_output));
        } else {
            untile_scratch->used = slice.offset + out_alloc_size;
        }
    }
    impl.stats.untile_gpu_uploads.fetch_add(1, std::memory_order_relaxed);
    impl.stats.untile_gpu_bytes.fetch_add(linear.staging_size, std::memory_order_relaxed);
    if (direct) {
        impl.stats.untile_gpu_direct.fetch_add(1, std::memory_order_relaxed);
    }
    return true;
}

void Recorder::VerifyAstcGpu(Storage& s, const UploadPlan& plan, const u8* data, u64 size) {
    FlushAndWait();
    std::vector<u8> expected(static_cast<size_t>(plan.staging_size));
    FillStorageUpload(s, plan, data, size, expected.data(), nullptr);
    vk::Buffer download = impl.CreateHostBuffer(plan.staging_size, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                                MemoryUsage::Download);
    const std::vector<VkBufferImageCopy> regions = MakeUploadRegions(s, plan, 0);
    impl.ImmediateSubmit([&](vk::CommandBuffer cmd) {
        cmd.CopyImageToBuffer(*s.image, VK_IMAGE_LAYOUT_GENERAL, *download, regions);
    });
    download.Invalidate();
    const u8* const actual = download.Mapped().data();
    u64 bad_texels = 0;
    u32 max_diff = 0;
    std::string first;
    for (const UploadPiece& piece : plan.pieces) {
        const u8* a = actual + piece.staging_offset;
        const u8* e = expected.data() + piece.staging_offset;
        const u64 texels = piece.staging_size / 4;
        for (u64 i = 0; i < texels; ++i) {
            u32 diff = 0;
            for (u32 c = 0; c < 4; ++c) {
                const u32 x = a[i * 4 + c];
                const u32 y = e[i * 4 + c];
                diff = (std::max)(diff, x > y ? x - y : y - x);
            }
            if (diff != 0) {
                if (bad_texels == 0) {
                    first = fmt::format(
                        "level {} layer {} texel ({}, {}): gpu {:02x}{:02x}{:02x}{:02x} "
                        "cpu {:02x}{:02x}{:02x}{:02x}",
                        piece.level, piece.layer, i % piece.width, i / piece.width, a[i * 4],
                        a[i * 4 + 1], a[i * 4 + 2], a[i * 4 + 3], e[i * 4], e[i * 4 + 1],
                        e[i * 4 + 2], e[i * 4 + 3]);
                }
                ++bad_texels;
                max_diff = (std::max)(max_diff, diff);
            }
        }
    }
    static Common::BootCounter checked;
    static Common::BootCounter mismatched;
    const u64 n = checked.Next() + 1;
    if (bad_texels != 0) {
        const u64 m = mismatched.Next() + 1;
        if (m <= 40) {
            LOG_WARNING(
                Render_Vulkan,
                "[nvn] astc verify: storage {}x{}x{} lv {} ly {} fmt {:#x}: {} of {} texels "
                "differ, max channel difference {}; {}",
                s.extent.width, s.extent.height, s.extent.depth, s.levels, s.layers, s.desc.format,
                bad_texels, plan.staging_size / 4, max_diff, first);
        }
    }
    if (n % 50 == 0) {
        LOG_INFO(Render_Vulkan, "[nvn] astc verify: {} storages compared, {} differ", n,
                 mismatched.Count());
    }
}

void Recorder::RefreshFromGuest(Storage& s) {
    if (s.samples != VK_SAMPLE_COUNT_1_BIT) {
        return;
    }
    impl.DetectGuestChange(s, flight.seq);
    if (s.force_upload) {
        UploadStorage(s);
    }
}

namespace {

struct OverlapCopyPlan {
    enum class Kind : u8 { ImageCopy, BufferCopy };
    Kind kind{Kind::ImageCopy};
    bool covers_whole_destination{false};
    VkImageAspectFlags src_aspect{};
    VkImageAspectFlags dst_aspect{};
    std::vector<VkImageCopy> image_copies;
    struct BufferLevel {
        VkBufferImageCopy src_region;
        VkBufferImageCopy dst_region;
    };
    std::vector<BufferLevel> buffer_levels;
    u64 scratch_bytes{0};
};

bool PlanOverlapCopy(const Storage& source, const Storage& destination, OverlapCopyPlan& out) {
    if ((!source.image && !source.HasNewerTwin()) ||
        (!destination.image && !destination.HasNewerTwin()) || source.samples != VK_SAMPLE_COUNT_1_BIT ||
        destination.samples != VK_SAMPLE_COUNT_1_BIT) {
        return false;
    }
    const bool src_depth = source.host.depth || source.host.stencil;
    const bool dst_depth = destination.host.depth || destination.host.stencil;
    const BlockInfo block = FormatBlockInfo(source.desc.format);
    const BlockInfo other_block = FormatBlockInfo(destination.desc.format);
    if (!block.bytes || block.bytes != other_block.bytes || block.width != other_block.width ||
        block.height != other_block.height) {
        return false;
    }
    const bool linear = IsLinearStorage(source.desc);
    if (linear != IsLinearStorage(destination.desc) ||
        (linear && source.desc.stride != destination.desc.stride) ||
        (!linear && source.desc.maxwell_gob_layout != destination.desc.maxwell_gob_layout)) {
        return false;
    }
    if (src_depth != dst_depth) {
        if (source.host.needs_transcode || destination.host.needs_transcode ||
            source.host.guest_layout_differs || destination.host.guest_layout_differs ||
            std::popcount(static_cast<u32>(source.aspect)) != 1 ||
            std::popcount(static_cast<u32>(destination.aspect)) != 1 ||
            (block.bytes & (block.bytes - 1)) != 0 || block.bytes > 16 ||
            (source.type == VK_IMAGE_TYPE_3D && destination.type != VK_IMAGE_TYPE_3D) ||
            (destination.type == VK_IMAGE_TYPE_3D && source.type != VK_IMAGE_TYPE_3D)) {
            return false;
        }
        out.kind = OverlapCopyPlan::Kind::BufferCopy;
        out.src_aspect = source.aspect;
        out.dst_aspect = destination.aspect;
    } else {
        if (src_depth ? source.host.format != destination.host.format
                      : (source.host.format != destination.host.format &&
                         (source.host.needs_transcode || destination.host.needs_transcode ||
                          block.width != 1 || block.height != 1))) {
            return false;
        }
        out.kind = OverlapCopyPlan::Kind::ImageCopy;
        out.src_aspect = src_depth ? (source.aspect & destination.aspect)
                                   : static_cast<VkImageAspectFlags>(VK_IMAGE_ASPECT_COLOR_BIT);
        out.dst_aspect = out.src_aspect;
        if (out.src_aspect == 0) {
            return false;
        }
    }

    u32 src_base_layer = 0;
    u32 src_base_level = 0;
    u32 dst_base_layer = 0;
    u32 dst_base_level = 0;
    u32 layers = 1;
    u32 level_limit = 1;
    if (source.pool_offset == destination.pool_offset) {
        layers = source.layout.layer_size == destination.layout.layer_size
                     ? (std::min)(source.layers, destination.layers)
                     : 1u;
        level_limit = linear ? 1u : (std::min)(source.levels, destination.levels);
    } else if (!linear && source.type == destination.type && source.type != VK_IMAGE_TYPE_3D &&
               destination.pool_offset > source.pool_offset && source.layout.layer_size != 0) {
        const u64 delta = destination.pool_offset - source.pool_offset;
        const u64 layer_idx = delta / source.layout.layer_size;
        const u64 rem = delta % source.layout.layer_size;
        if (layer_idx >= source.layers) {
            return false;
        }
        src_base_layer = static_cast<u32>(layer_idx);
        if (rem == 0 && (destination.layers == 1 ||
                         source.layout.layer_size == destination.layout.layer_size)) {
            layers = (std::min)(source.layers - src_base_layer, destination.layers);
            level_limit = (std::min)(source.levels, destination.levels);
            const u64 src_end =
                source.pool_offset +
                static_cast<u64>(src_base_layer + layers) * source.layout.layer_size;
            if (destination.pool_offset + destination.layout.size > src_end &&
                source.pool_offset + source.layout.size > src_end) {
                return false;
            }
        } else if (destination.levels == 1 && destination.layers == 1) {
            bool found = false;
            for (u32 lvl = 1; lvl < source.levels; ++lvl) {
                if (TextureLevelOffset(source.desc, lvl) == rem) {
                    const u64 lvl_end = lvl + 1 < source.levels
                                            ? TextureLevelOffset(source.desc, lvl + 1)
                                            : source.layout.layer_size;
                    if (rem + destination.layout.size <= lvl_end) {
                        src_base_level = lvl;
                        layers = 1;
                        level_limit = 1;
                        found = true;
                    }
                    break;
                }
            }
            if (!found) {
                return false;
            }
        } else {
            return false;
        }
    } else if (!linear && source.type == destination.type && source.type != VK_IMAGE_TYPE_3D &&
               source.pool_offset > destination.pool_offset &&
               destination.layout.layer_size != 0) {
        const u64 delta = source.pool_offset - destination.pool_offset;
        const u64 layer_idx = delta / destination.layout.layer_size;
        const u64 rem = delta % destination.layout.layer_size;
        if (layer_idx >= destination.layers) {
            return false;
        }
        dst_base_layer = static_cast<u32>(layer_idx);
        if (rem == 0 && (source.layers == 1 ||
                         source.layout.layer_size == destination.layout.layer_size)) {
            layers = (std::min)(source.layers, destination.layers - dst_base_layer);
            level_limit = (std::min)(source.levels, destination.levels);
            const u64 dst_end =
                destination.pool_offset +
                static_cast<u64>(dst_base_layer + layers) * destination.layout.layer_size;
            if (source.pool_offset + source.layout.size > dst_end &&
                destination.pool_offset + destination.layout.size > dst_end) {
                return false;
            }
        } else if (source.levels == 1 && source.layers == 1) {
            bool found = false;
            for (u32 lvl = 1; lvl < destination.levels; ++lvl) {
                if (TextureLevelOffset(destination.desc, lvl) == rem) {
                    const u64 lvl_end = lvl + 1 < destination.levels
                                            ? TextureLevelOffset(destination.desc, lvl + 1)
                                            : destination.layout.layer_size;
                    if (rem + source.layout.size <= lvl_end) {
                        dst_base_level = lvl;
                        layers = 1;
                        level_limit = 1;
                        found = true;
                    }
                    break;
                }
            }
            if (!found) {
                return false;
            }
        } else {
            return false;
        }
    } else {
        return false;
    }

    if (out.kind == OverlapCopyPlan::Kind::BufferCopy &&
        (source.type == VK_IMAGE_TYPE_3D || destination.type == VK_IMAGE_TYPE_3D) && layers != 1) {
        return false;
    }

    const u64 src_base_off = linear ? 0 : TextureLevelOffset(source.desc, src_base_level);
    const u64 dst_base_off = linear ? 0 : TextureLevelOffset(destination.desc, dst_base_level);
    bool all_levels_full_dst = true;
    u32 levels_copied = 0;
    u64 cursor = 0;
    out.image_copies.clear();
    out.buffer_levels.clear();
    for (u32 k = 0; k < level_limit; ++k) {
        const u32 src_lvl = src_base_level + k;
        const u32 dst_lvl = dst_base_level + k;
        if (!linear) {
            u32 source_h, source_d, destination_h, destination_d;
            TextureLevelTiles(source.desc, src_lvl, source_h, source_d);
            TextureLevelTiles(destination.desc, dst_lvl, destination_h, destination_d);
            if (TextureLevelOffset(source.desc, src_lvl) - src_base_off !=
                    TextureLevelOffset(destination.desc, dst_lvl) - dst_base_off ||
                TextureLevelGobs(source.desc, src_lvl) !=
                    TextureLevelGobs(destination.desc, dst_lvl) ||
                source_h != destination_h || source_d != destination_d) {
                break;
            }
        }
        const LevelExtent from = ExtentOfLevel(source, src_lvl);
        const LevelExtent to = ExtentOfLevel(destination, dst_lvl);
        const u32 width = (std::min)(from.width, to.width);
        const u32 height = (std::min)(from.height, to.height);
        const u32 depth = (std::min)(from.depth, to.depth);
        if (source.host.bc_standin &&
            (!BcRegionAligned(0, 0, width, height, from.width, from.height) ||
             !BcRegionAligned(0, 0, width, height, to.width, to.height))) {
            break;
        }
        if ((block.width > 1 || block.height > 1) &&
            ((width != from.width && (width % block.width) != 0) ||
             (width != to.width && (width % block.width) != 0) ||
             (height != from.height && (height % block.height) != 0) ||
             (height != to.height && (height % block.height) != 0))) {
            break;
        }
        all_levels_full_dst &=
            width == to.width && height == to.height && depth == to.depth;
        ++levels_copied;
        if (out.kind == OverlapCopyPlan::Kind::ImageCopy) {
            out.image_copies.push_back({
                .srcSubresource{.aspectMask = out.src_aspect,
                                .mipLevel = src_lvl,
                                .baseArrayLayer = src_base_layer,
                                .layerCount = layers},
                .srcOffset = {0, 0, 0},
                .dstSubresource{.aspectMask = out.dst_aspect,
                                .mipLevel = dst_lvl,
                                .baseArrayLayer = dst_base_layer,
                                .layerCount = layers},
                .dstOffset = {0, 0, 0},
                .extent = {width, height, depth},
            });
        } else {
            cursor = (cursor + 255) / 256 * 256;
            const u64 bytes = static_cast<u64>(CeilDiv(width, block.width)) *
                              CeilDiv(height, block.height) * depth * layers * block.bytes;
            out.buffer_levels.push_back({
                .src_region{
                    .bufferOffset = cursor,
                    .bufferRowLength = 0,
                    .bufferImageHeight = 0,
                    .imageSubresource{.aspectMask = out.src_aspect,
                                      .mipLevel = src_lvl,
                                      .baseArrayLayer = src_base_layer,
                                      .layerCount = layers},
                    .imageOffset = {0, 0, 0},
                    .imageExtent = {width, height, depth},
                },
                .dst_region{
                    .bufferOffset = cursor,
                    .bufferRowLength = 0,
                    .bufferImageHeight = 0,
                    .imageSubresource{.aspectMask = out.dst_aspect,
                                      .mipLevel = dst_lvl,
                                      .baseArrayLayer = dst_base_layer,
                                      .layerCount = layers},
                    .imageOffset = {0, 0, 0},
                    .imageExtent = {width, height, depth},
                },
            });
            cursor += bytes;
        }
    }
    if (levels_copied == 0 ||
        (source.pool_offset != destination.pool_offset && levels_copied < level_limit)) {
        return false;
    }
    out.scratch_bytes = cursor;
    const VkImageAspectFlags needed_dst_aspect = CopyAspect(destination);
    out.covers_whole_destination =
        dst_base_layer == 0 && dst_base_level == 0 && layers == destination.layers &&
        levels_copied == destination.levels && all_levels_full_dst &&
        (out.dst_aspect & needed_dst_aspect) == needed_dst_aspect &&
        !(linear && destination.levels != 1);
    return true;
}

bool DenseStorageByteSpan(const Storage& s, u64& dense_begin, u64& dense_end) {
    if (s.samples != VK_SAMPLE_COUNT_1_BIT || s.host.needs_transcode || s.host.bc_standin ||
        std::popcount(static_cast<u32>(s.aspect)) != 1) {
        return false;
    }
    const UploadPlan plan = PlanStorageUpload(s, s.layout.size);
    if (plan.unsupported != nullptr || plan.decode != UploadPlan::Decode::None ||
        plan.pieces.size() != 1) {
        return false;
    }
    const BlockInfo block = FormatBlockInfo(s.desc.format);
    if (block.bytes == 0) {
        return false;
    }
    const UploadPiece& piece = plan.pieces[0];
    const u64 begin = s.pool_offset + piece.guest_offset;
    if (plan.linear) {
        const u64 row_bytes = s.layout.layer_size / (std::max)(piece.height, 1u);
        if (row_bytes == 0 || static_cast<u64>(piece.cols) * block.bytes != row_bytes) {
            return false;
        }
        dense_begin = begin;
        dense_end = begin + row_bytes * piece.rows;
        return dense_end > dense_begin;
    }
    const u64 gobs_in_x = (static_cast<u64>(piece.cols) * block.bytes + 63) / 64;
    const u64 row_bytes = gobs_in_x << (9 + piece.tile_h + piece.tile_d);
    if (row_bytes == 0 || static_cast<u64>(piece.cols) * block.bytes != gobs_in_x * 64) {
        return false;
    }
    const u32 rows_per_step = 8u << piece.tile_h;
    if (piece.slices == 1 && piece.tile_d == 0) {
        const u64 full_steps = piece.rows / rows_per_step;
        if (full_steps == 0) {
            return false;
        }
        dense_begin = begin;
        dense_end = begin + full_steps * row_bytes;
        return dense_end > dense_begin;
    }
    if ((piece.rows % rows_per_step) == 0 && (piece.slices % (1u << piece.tile_d)) == 0) {
        const u64 span = Tegra::Texture::CalculateSize(true, block.bytes, piece.cols, piece.rows,
                                                       piece.slices, piece.tile_h, piece.tile_d);
        dense_begin = begin;
        dense_end = begin + span;
        return dense_end > dense_begin;
    }
    return false;
}

}

VkBuffer Recorder::AcquireAliasScratch(u64 total, bool& needs_reuse_barrier) {
    needs_reuse_barrier = false;
    if (!alias_scratch || alias_scratch->size < total) {
        std::shared_ptr<ShadowChunk> chunk = impl.draw_resources->AcquireShadow(total);
        if (!chunk) {
            return VK_NULL_HANDLE;
        }
        chunk->used = chunk->size;
        alias_scratch = std::move(chunk);
        flight.scratch_shadows.push_back(alias_scratch);
        alias_scratch_used = false;
    } else if (alias_scratch_used) {
        needs_reuse_barrier = true;
    }
    alias_scratch_used = true;
    return *alias_scratch->buffer;
}

VkBuffer Recorder::AcquireUntileScratch(u64 total) {
    if (!impl.draw_resources) {
        return VK_NULL_HANDLE;
    }
    if (!untile_scratch || untile_scratch->size < total) {
        const Common::FrameStats::Scope buffers{Common::FrameStats::Cause::UploadBuffers};
        auto chunk = impl.draw_resources->AcquireShadow(total);
        if (!chunk) {
            return VK_NULL_HANDLE;
        }
        chunk->used = 0;
        untile_scratch = std::move(chunk);
        flight.scratch_shadows.push_back(untile_scratch);
    }
    return *untile_scratch->buffer;
}

void Recorder::ResolveOverlaps(Storage& s) {
    const auto index_it = impl.storage_index.find(s.pool_serial);
    if (index_it == impl.storage_index.end()) {
        return;
    }
    Context::Impl::PoolIndex& index = index_it->second;
    if (s.pool_gen_seen == index.write_gen) {
        return;
    }
    const u64 begin = s.pool_offset;
    const u64 end = begin + s.layout.size;
    std::vector<Storage*> sources;
    const u64 scan_from = index.ScanFrom(begin);
    for (auto it = index.spans.lower_bound(scan_from); it != index.spans.end() && it->first < end;
         ++it) {
        Storage* const other = it->second;
        if (s.sparse && (other->sparse || other->host.format != s.host.format || !other->image ||
                         other->HasNewerTwin())) {
            continue;
        }
        if (other == &s || (!other->image && !Rescale::NativeIsStale(other->scale_state)) ||
            other->gpu_write_gen <= s.sync_gen || it->first + other->layout.size <= begin) {
            continue;
        }
        sources.push_back(other);
    }
    std::sort(sources.begin(), sources.end(), [](const Storage* a, const Storage* b) {
        return a->gpu_write_gen < b->gpu_write_gen;
    });
    std::vector<Storage*> live_sources;
    live_sources.reserve(sources.size());
    for (Storage* const other : sources) {
        if (s.origin == StorageOrigin::Cpu && s.gpu_write_gen == 0) {
            bool rewritten = false;
            const char* how = "";
            const bool writeback_settled =
                other->linear_writeback_seq == 0 || impl.SettleLinearWriteback(*other);
            if (writeback_settled && !LegacyFirstUpload()) {
                rewritten = impl.GuestRewroteGpuImage(*other, begin, end, how);
            }
            static std::atomic<u64> overlap_copies{0};
            const u64 n = overlap_copies.fetch_add(1, std::memory_order_relaxed) + 1;
            if (n <= 16 || n % 1000 == 0) {
                LOG_INFO(Render_Vulkan,
                         "[nvn] overlap #{} into a texture uploaded from guest memory: dst {}x{} "
                         "format {:#x} pool {:#x}+{:#x} size {:#x} <- src {}x{} format {:#x} "
                         "+{:#x} size {:#x} gpu_write_gen {}: {}{}",
                         n, s.extent.width, s.extent.height, s.desc.format, s.pool_serial,
                         s.pool_offset, s.layout.size, other->extent.width, other->extent.height,
                         other->desc.format, other->pool_offset, other->layout.size,
                         other->gpu_write_gen,
                         rewritten ? "skipped, the CPU wrote the bytes after the GPU write"
                         : writeback_settled &&
                                 (other->gpu_takeover_armed || other->gpu_guest_sig_valid)
                             ? "copied, no CPU write since the GPU write"
                             : "copied, no CPU write tracking for the source",
                         how);
            }
            if (rewritten) {
                impl.stats.overlaps_skipped_cpu_rewrite.fetch_add(1, std::memory_order_relaxed);
                continue;
            }
        }
        live_sources.push_back(other);
    }
    OverlapCopyPlan plan;
    size_t start_index = 0;
    for (size_t i = live_sources.size(); i > 0; --i) {
        if (PlanOverlapCopy(*live_sources[i - 1], s, plan) && plan.covers_whole_destination) {
            start_index = i - 1;
            break;
        }
    }
    std::vector<Storage*> kept;
    kept.reserve(live_sources.size() - start_index);
    std::vector<std::pair<u64, u64>> covered_spans;
    for (size_t i = live_sources.size(); i > start_index; --i) {
        Storage* const other = live_sources[i - 1];
        const u64 ov_begin = (std::max)(other->pool_offset, begin);
        const u64 ov_end = (std::min)(other->pool_offset + other->layout.size, end);
        if (ov_end <= ov_begin) {
            continue;
        }
        if (!covered_spans.empty() && RangesCover(covered_spans, ov_begin, ov_end)) {
            continue;
        }
        bool superseded_by_layout = false;
        for (Storage* const newer : kept) {
            OverlapCopyPlan tmp;
            if (PlanOverlapCopy(*newer, *other, tmp) && tmp.covers_whole_destination) {
                superseded_by_layout = true;
                break;
            }
        }
        if (superseded_by_layout) {
            continue;
        }
        kept.push_back(other);
        u64 dense_begin = 0;
        u64 dense_end = 0;
        if (DenseStorageByteSpan(*other, dense_begin, dense_end)) {
            const u64 clip_lo = (std::max)(dense_begin, begin);
            const u64 clip_hi = (std::min)(dense_end, end);
            if (clip_hi > clip_lo) {
                covered_spans.emplace_back(clip_lo, clip_hi);
                std::ranges::sort(covered_spans);
                if (RangesCover(covered_spans, begin, end)) {
                    break;
                }
            }
        }
    }
    std::ranges::reverse(kept);
    for (Storage* const src : kept) {
        MakeNativeCurrent(*src);
    }
    const auto log_alias_failure = [&](Storage* other, const char* why) {
        const std::pair<u64, u64> pair{reinterpret_cast<u64>(other), reinterpret_cast<u64>(&s)};
        impl.stats.alias_events.fetch_add(1, std::memory_order_relaxed);
        const bool after_own_write = s.gpu_write_gen != 0;
        (after_own_write ? impl.stats.alias_events_stale : impl.stats.alias_events_initial)
            .fetch_add(1, std::memory_order_relaxed);
        if (impl.alias_logged.insert(pair).second) {
            impl.stats.alias_unsupported.fetch_add(1, std::memory_order_relaxed);
            LogOnce(fmt::format(
                "overlapping textures cannot exchange contents: pool {:#x} +{:#x} ({}x{}, format "
                "{:#x}) was written, +{:#x} ({}x{}, format {:#x}) reads it ({}): {}",
                s.pool_serial, other->pool_offset, other->extent.width, other->extent.height,
                other->desc.format, s.pool_offset, s.extent.width, s.extent.height, s.desc.format,
                after_own_write ? "the reader was written by the GPU before"
                                : "the reader holds the guest's initial bytes",
                why != nullptr ? why : "no reason recorded"));
        }
    };
    for (size_t i = 0; i < kept.size();) {
        Storage* const other = kept[i];
        if (TransferOverlap(*other, s)) {
            if (s.scaled) {
                s.scale_state = Rescale::AfterNativeWrite();
            }
            ++i;
            continue;
        }
        size_t j = i + 1;
        while (j < kept.size()) {
            OverlapCopyPlan tmp;
            if (PlanOverlapCopy(*kept[j], s, tmp)) {
                break;
            }
            ++j;
        }
        const char* batch_why = nullptr;
        if (j - i > 1 && TransferOverlapBytesBatch({kept.data() + i, j - i}, s, batch_why)) {
            if (s.scaled) {
                s.scale_state = Rescale::AfterNativeWrite();
            }
            i = j;
            continue;
        }
        for (size_t k = i; k < j; ++k) {
            Storage* const item = kept[k];
            const char* why = nullptr;
            if (TransferOverlap(*item, s) || TransferOverlapBytes(*item, s, why)) {
                if (s.scaled) {
                    s.scale_state = Rescale::AfterNativeWrite();
                }
                continue;
            }
            log_alias_failure(item, why);
        }
        i = j;
    }
    s.sync_gen = impl.write_clock;
    s.pool_gen_seen = index.write_gen;
}

bool Recorder::TransferOverlap(Storage& source, Storage& destination) {
    if (!source.image || !destination.image) {
        return false;
    }
    OverlapCopyPlan plan;
    if (!PlanOverlapCopy(source, destination, plan)) {
        return false;
    }
    if (plan.kind == OverlapCopyPlan::Kind::ImageCopy) {
        NoteTouched(source.shared_from_this());
        GpuProf::Flight* const prof = flight.gpu_prof.get();
        const GpuProf::Scope prof_scope{
            prof, prof ? Cmd() : vk::CommandBuffer{},
            prof ? GpuProf::Tag{.kind = GpuProf::Kind::Copy,
                                .count = static_cast<u32>(plan.image_copies.size()),
                                .hash_a = GpuProf::SUB_ALIAS_COPY,
                                .format = static_cast<s32>(destination.host.format),
                                .width = destination.extent.width,
                                .height = destination.extent.height}
                 : GpuProf::Tag{}};
        const bool saved = track_writes;
        track_writes = false;
        PrepareImages({{&source, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL},
                       {&destination, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL}});
        track_writes = saved;
        Cmd().CopyImage(*source.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, *destination.image,
                        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, plan.image_copies);
        MarkWritten(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
        impl.stats.alias_transfers.fetch_add(1, std::memory_order_relaxed);
        return true;
    }
    bool needs_reuse_barrier = false;
    const VkBuffer scratch = AcquireAliasScratch(plan.scratch_bytes, needs_reuse_barrier);
    if (scratch == VK_NULL_HANDLE) {
        return false;
    }
    NoteTouched(source.shared_from_this());
    GpuProf::Flight* const prof = flight.gpu_prof.get();
    const GpuProf::Scope prof_scope{
        prof, prof ? Cmd() : vk::CommandBuffer{},
        prof ? GpuProf::Tag{.kind = GpuProf::Kind::Copy,
                            .count = static_cast<u32>(plan.buffer_levels.size()),
                            .hash_a = GpuProf::SUB_ALIAS_COPY,
                            .format = static_cast<s32>(destination.host.format),
                            .width = destination.extent.width,
                            .height = destination.extent.height}
             : GpuProf::Tag{}};
    const bool saved = track_writes;
    track_writes = false;
    PrepareImages({{&source, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL},
                   {&destination, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL}});
    track_writes = saved;
    vk::CommandBuffer cmd = Cmd();
    if (needs_reuse_barrier) {
        const VkMemoryBarrier reuse_barrier{
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
            .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        };
        cmd.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                            reuse_barrier);
    }
    std::vector<VkBufferImageCopy> src_regions;
    std::vector<VkBufferImageCopy> dst_regions;
    src_regions.reserve(plan.buffer_levels.size());
    dst_regions.reserve(plan.buffer_levels.size());
    for (const OverlapCopyPlan::BufferLevel& lvl : plan.buffer_levels) {
        src_regions.push_back(lvl.src_region);
        dst_regions.push_back(lvl.dst_region);
    }
    cmd.CopyImageToBuffer(*source.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, scratch,
                          src_regions);
    const VkMemoryBarrier xfer_barrier{
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .pNext = nullptr,
        .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
    };
    cmd.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                        xfer_barrier);
    cmd.CopyBufferToImage(scratch, *destination.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                          dst_regions);
    MarkWritten(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
    impl.stats.alias_transfers.fetch_add(1, std::memory_order_relaxed);
    return true;
}

namespace {

struct AliasPiece {
    AliasTransferGpu::Piece gpu;
    VkBufferImageCopy region;
    u64 byte_begin{};
    u64 byte_end{};
    u64 dense_begin{};
    u64 dense_end{};
};

bool CollectAliasPieces(const Storage& s, const UploadPlan& plan, u64 window_begin, u64 window_end,
                        u64& tight, std::vector<AliasPiece>& pieces) {
    const BlockInfo block = FormatBlockInfo(s.desc.format);
    for (const UploadPiece& piece : plan.pieces) {
        const u64 begin = s.pool_offset + piece.guest_offset;
        u64 row_bytes = 0;
        u32 rows_per_step = 1;
        u64 span = 0;
        u32 pitch = 0;
        u64 gobs_in_x = 0;
        if (plan.linear) {
            row_bytes = s.layout.layer_size / (std::max)(piece.height, 1u);
            pitch = static_cast<u32>(row_bytes);
            span = row_bytes * piece.rows;
        } else {
            gobs_in_x = (static_cast<u64>(piece.cols) * block.bytes + 63) / 64;
            row_bytes = gobs_in_x << (9 + piece.tile_h + piece.tile_d);
            rows_per_step = 8u << piece.tile_h;
            span = Tegra::Texture::CalculateSize(true, block.bytes, piece.cols, piece.rows,
                                                 piece.slices, piece.tile_h, piece.tile_d);
        }
        const u64 end = begin + span;
        if (begin >= window_end || end <= window_begin || row_bytes == 0) {
            continue;
        }
        u32 first_row = 0;
        u32 rows = piece.rows;
        u64 piece_byte_begin = begin;
        u64 piece_byte_end = end;
        if (piece.slices == 1) {
            const u64 first_step = (begin < window_begin ? window_begin - begin : 0) / row_bytes;
            const u64 end_step = (window_end - begin + row_bytes - 1) / row_bytes;
            first_row = static_cast<u32>((std::min<u64>)(first_step * rows_per_step, piece.rows));
            rows =
                static_cast<u32>((std::min<u64>)(end_step * rows_per_step, piece.rows)) - first_row;
            if (rows == 0) {
                continue;
            }
            const u64 steps = (static_cast<u64>(rows) + rows_per_step - 1) / rows_per_step;
            piece_byte_begin = begin + first_step * row_bytes;
            piece_byte_end = piece_byte_begin + steps * row_bytes;
        }
        const s64 base = static_cast<s64>(piece_byte_begin) - static_cast<s64>(window_begin);
        if (base > (std::numeric_limits<s32>::max)() || base < (std::numeric_limits<s32>::min)()) {
            return false;
        }
        u64 dense_begin = 0;
        u64 dense_end = 0;
        if (plan.linear) {
            if (static_cast<u64>(piece.cols) * block.bytes == row_bytes) {
                dense_begin = piece_byte_begin;
                dense_end = piece_byte_end;
            }
        } else if (static_cast<u64>(piece.cols) * block.bytes == gobs_in_x * 64) {
            if (piece.slices == 1 && piece.tile_d == 0) {
                const u64 full_steps = rows / rows_per_step;
                if (full_steps != 0) {
                    dense_begin = piece_byte_begin;
                    dense_end = piece_byte_begin + full_steps * row_bytes;
                }
            } else if ((piece.rows % rows_per_step) == 0 &&
                       (piece.slices % (1u << piece.tile_d)) == 0) {
                dense_begin = piece_byte_begin;
                dense_end = piece_byte_end;
            }
        }
        tight = (tight + 255) / 256 * 256;
        const u32 first_texel_row = first_row * block.height;
        const u32 texel_rows =
            (std::min)(piece.height, (first_row + rows) * block.height) - first_texel_row;
        pieces.push_back({
            .gpu{
                .tight_offset = static_cast<u32>(tight),
                .piece_base = static_cast<s32>(base),
                .cols = piece.cols,
                .rows = rows,
                .slices = piece.slices,
                .bytes_per_texel = block.bytes,
                .tile_height = piece.tile_h,
                .tile_depth = piece.tile_d,
                .pitch = pitch,
                .native_tiling = !s.desc.maxwell_gob_layout,
            },
            .region{
                .bufferOffset = tight,
                .bufferRowLength = 0,
                .bufferImageHeight = 0,
                .imageSubresource{
                    .aspectMask = plan.aspect,
                    .mipLevel = piece.level,
                    .baseArrayLayer = piece.layer,
                    .layerCount = 1,
                },
                .imageOffset = {0, static_cast<s32>(first_texel_row), 0},
                .imageExtent = {piece.width, texel_rows, piece.depth},
            },
            .byte_begin = piece_byte_begin,
            .byte_end = piece_byte_end,
            .dense_begin = dense_begin,
            .dense_end = dense_end,
        });
        tight += static_cast<u64>(piece.cols) * rows * piece.slices * block.bytes;
    }
    return true;
}

}

bool Recorder::TransferOverlapBytes(Storage& source, Storage& destination, const char*& why) {
    Storage* const ptr = &source;
    return TransferOverlapBytesBatch(std::span{&ptr, 1}, destination, why);
}

bool Recorder::TransferOverlapBytesBatch(std::span<Storage* const> sources, Storage& destination,
                                         const char*& why) {
    if (sources.empty()) {
        return true;
    }
    if (!destination.image) {
        why = "a texture has no image";
        return false;
    }
    if (destination.samples != VK_SAMPLE_COUNT_1_BIT) {
        why = "multisampled texture";
        return false;
    }
    AliasTransferGpu* const gpu = impl.AliasGpu();
    if (gpu == nullptr) {
        why = "this device cannot run the alias transfer shader";
        return false;
    }
    const auto validate_plan = [&](const UploadPlan& plan) {
        if (plan.unsupported != nullptr) {
            why = plan.unsupported;
            return false;
        }
        if (plan.decode != UploadPlan::Decode::None) {
            why = "a compressed texture decoded to a stand-in format";
            return false;
        }
        if (plan.pieces.empty()) {
            why = "a texture with no level in its storage";
            return false;
        }
        if (std::popcount(static_cast<u32>(plan.aspect)) != 1) {
            why = "a texture with several aspects";
            return false;
        }
        return true;
    };
    const UploadPlan destination_plan = PlanStorageUpload(destination, destination.layout.size);
    if (!validate_plan(destination_plan)) {
        return false;
    }
    std::vector<UploadPlan> source_plans;
    source_plans.reserve(sources.size());
    for (Storage* const src : sources) {
        if (src == nullptr || !src->image) {
            why = "a texture has no image";
            return false;
        }
        if (src->samples != VK_SAMPLE_COUNT_1_BIT) {
            why = "multisampled texture";
            return false;
        }
        source_plans.push_back(PlanStorageUpload(*src, src->layout.size));
        if (!validate_plan(source_plans.back())) {
            return false;
        }
    }

    const u64 dst_begin = destination.pool_offset;
    const u64 dst_end = dst_begin + destination.layout.size;
    struct BuiltChunk {
        size_t begin{0};
        size_t end{0};
        u64 win_begin{0};
        u64 win_end{0};
        u64 sum_overlaps{0};
        std::vector<std::vector<AliasPiece>> per_source_pieces;
        std::vector<AliasPiece> destination_pieces;
        u64 window_offset{0};
        u64 window_size{0};
        u64 total{0};
        size_t first_src_idx{0};
    };
    const auto overlap_of = [&](const Storage& src, u64& lo, u64& hi) {
        lo = (std::max)(src.pool_offset, dst_begin);
        hi = (std::min)(src.pool_offset + src.layout.size, dst_end);
        return hi > lo;
    };
    const auto try_build = [&](size_t b, size_t e, BuiltChunk& out, const char*& err) {
        out = {};
        out.begin = b;
        out.end = e;
        out.win_begin = (std::numeric_limits<u64>::max)();
        out.win_end = 0;
        bool any_overlap = false;
        for (size_t k = b; k < e; ++k) {
            u64 lo = 0;
            u64 hi = 0;
            if (overlap_of(*sources[k], lo, hi)) {
                out.win_begin = (std::min)(out.win_begin, lo);
                out.win_end = (std::max)(out.win_end, hi);
                out.sum_overlaps += hi - lo;
                any_overlap = true;
            }
        }
        if (!any_overlap || out.win_end <= out.win_begin) {
            out.win_begin = 0;
            out.win_end = 0;
            return true;
        }
        out.per_source_pieces.resize(e - b);
        u64 cursor = 0;
        for (size_t k = b; k < e; ++k) {
            if (!CollectAliasPieces(*sources[k], source_plans[k], out.win_begin, out.win_end,
                                    cursor, out.per_source_pieces[k - b])) {
                err = "a piece lies too far from the shared bytes";
                return false;
            }
        }
        if (!CollectAliasPieces(destination, destination_plan, out.win_begin, out.win_end, cursor,
                                out.destination_pieces)) {
            err = "a piece lies too far from the shared bytes";
            return false;
        }
        cursor = (cursor + 255) / 256 * 256;
        out.window_offset = cursor;
        out.window_size = out.win_end - out.win_begin;
        out.total = out.window_offset + out.window_size;
        if (out.total > gpu->MaxScratchBytes() ||
            out.window_size > (std::numeric_limits<u32>::max)()) {
            err = "the shared bytes do not fit the transfer scratch buffer";
            return false;
        }
        return true;
    };

    std::vector<BuiltChunk> chunks;
    u64 max_total = 0;
    for (size_t chunk_begin = 0; chunk_begin < sources.size();) {
        u64 first_lo = 0;
        u64 first_hi = 0;
        if (!overlap_of(*sources[chunk_begin], first_lo, first_hi)) {
            ++chunk_begin;
            continue;
        }
        BuiltChunk chunk;
        if (!try_build(chunk_begin, chunk_begin + 1, chunk, why)) {
            return false;
        }
        while (chunk.end < sources.size()) {
            u64 next_lo = 0;
            u64 next_hi = 0;
            u64 cand_win_begin = chunk.win_begin;
            u64 cand_win_end = chunk.win_end;
            u64 cand_sum = chunk.sum_overlaps;
            if (overlap_of(*sources[chunk.end], next_lo, next_hi)) {
                cand_win_begin = (std::min)(cand_win_begin, next_lo);
                cand_win_end = (std::max)(cand_win_end, next_hi);
                cand_sum += next_hi - next_lo;
            }
            const u64 cand_win_size = cand_win_end - cand_win_begin;
            if (cand_win_size > cand_sum * 2 + (u64{256} << 10)) {
                break;
            }
            BuiltChunk cand;
            const char* cand_err = nullptr;
            if (!try_build(chunk_begin, chunk.end + 1, cand, cand_err)) {
                break;
            }
            if (impl.limited_amd_vram && cand.total > (u64{32} << 20)) {
                break;
            }
            chunk = std::move(cand);
        }
        chunk_begin = chunk.end;
        bool any_source_pieces = false;
        for (size_t k = 0; k < chunk.per_source_pieces.size(); ++k) {
            if (!chunk.per_source_pieces[k].empty()) {
                chunk.first_src_idx = chunk.begin + k;
                any_source_pieces = true;
                break;
            }
        }
        if (!any_source_pieces || chunk.destination_pieces.empty()) {
            continue;
        }
        max_total = (std::max)(max_total, chunk.total);
        chunks.push_back(std::move(chunk));
    }
    if (chunks.empty()) {
        return true;
    }

    bool needs_reuse_barrier = false;
    const VkBuffer buffer = AcquireAliasScratch(max_total, needs_reuse_barrier);
    if (buffer == VK_NULL_HANDLE) {
        why = "no scratch memory for the transfer";
        return false;
    }
    const auto regions = [](const std::vector<AliasPiece>& pieces) {
        std::vector<VkBufferImageCopy> out;
        out.reserve(pieces.size());
        for (const AliasPiece& piece : pieces) {
            out.push_back(piece.region);
        }
        return out;
    };
    for (size_t chunk_idx = 0; chunk_idx < chunks.size(); ++chunk_idx) {
        const BuiltChunk& chunk = chunks[chunk_idx];
        std::vector<std::pair<u64, u64>> dense_spans;
        for (const auto& pieces : chunk.per_source_pieces) {
            for (const AliasPiece& piece : pieces) {
                if (piece.dense_end <= piece.dense_begin) {
                    continue;
                }
                const u64 lo = (std::max)(piece.dense_begin, chunk.win_begin);
                const u64 hi = (std::min)(piece.dense_end, chunk.win_end);
                if (hi > lo) {
                    dense_spans.emplace_back(lo, hi);
                }
            }
        }
        bool sources_cover_window = false;
        if (!dense_spans.empty()) {
            std::ranges::sort(dense_spans);
            sources_cover_window = RangesCover(dense_spans, chunk.win_begin, chunk.win_end);
        }
        const bool dst_inside_window =
            std::ranges::all_of(chunk.destination_pieces, [&](const AliasPiece& p) {
                return p.byte_begin >= chunk.win_begin && p.byte_end <= chunk.win_end;
            });
        const bool need_dst_scatter = !sources_cover_window;
        const bool need_dst_copy = need_dst_scatter || !dst_inside_window;

        Storage& first_src = *sources[chunk.first_src_idx];
        {
            using AliasPairKey = std::tuple<u64, u32, u32, s32, u64, u32, u32, s32>;
            static std::mutex diag_mutex;
            static std::set<AliasPairKey> seen_pairs;
            const AliasPairKey pair_key{first_src.pool_offset,
                                      first_src.extent.width,
                                      first_src.extent.height,
                                      first_src.desc.format,
                                      destination.pool_offset,
                                      destination.extent.width,
                                      destination.extent.height,
                                      destination.desc.format};
            std::scoped_lock lock{diag_mutex};
            if (seen_pairs.size() < 24 && seen_pairs.insert(pair_key).second) {
                LOG_INFO(Render_Vulkan,
                         "[nvn] alias-bytes #{}: caller={} batch={} pool {:#x} src +{:#x} {}x{} "
                         "lv{} ly{} fmt={:#x} -> dst +{:#x} {}x{} lv{} ly{} fmt={:#x} win={}B "
                         "(dst_copy={} dst_scatter={})",
                         seen_pairs.size(),
                         current_overlap_caller ? current_overlap_caller : "unknown",
                         chunk.end - chunk.begin, first_src.pool_serial, first_src.pool_offset,
                         first_src.extent.width, first_src.extent.height, first_src.levels,
                         first_src.layers, first_src.desc.format, destination.pool_offset,
                         destination.extent.width, destination.extent.height, destination.levels,
                         destination.layers, destination.desc.format, chunk.window_size,
                         need_dst_copy ? 1 : 0, need_dst_scatter ? 1 : 0);
            }
        }

        std::vector<std::pair<Storage*, VkImageLayout>> prep;
        prep.reserve(chunk.per_source_pieces.size() + 1);
        for (size_t k = 0; k < chunk.per_source_pieces.size(); ++k) {
            if (!chunk.per_source_pieces[k].empty()) {
                Storage* const src = sources[chunk.begin + k];
                NoteTouched(src->shared_from_this());
                prep.emplace_back(src, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
            }
        }
        if (need_dst_copy) {
            prep.emplace_back(&destination, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
        }

        GpuProf::Flight* const prof = flight.gpu_prof.get();
        const GpuProf::Scope prof_scope{
            prof, prof ? Cmd() : vk::CommandBuffer{},
            prof ? GpuProf::Tag{.kind = GpuProf::Kind::Copy,
                                .count = static_cast<u32>((std::min<u64>)(chunk.window_size, ~u32{0})),
                                .hash_a = GpuProf::SUB_ALIAS_BYTES,
                                .format = static_cast<s32>(destination.host.format),
                                .width = destination.extent.width,
                                .height = destination.extent.height}
                 : GpuProf::Tag{}};
        const bool saved = track_writes;
        track_writes = false;
        PrepareImagesSpan(prep);
        track_writes = saved;
        vk::CommandBuffer cmd = Cmd();
        if (needs_reuse_barrier || chunk_idx > 0) {
            const VkMemoryBarrier reuse_barrier{
                .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                .pNext = nullptr,
                .srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
                .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
            };
            cmd.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                                reuse_barrier);
        }
        const std::vector<VkBufferImageCopy> destination_regions =
            regions(chunk.destination_pieces);
        for (size_t k = 0; k < chunk.per_source_pieces.size(); ++k) {
            if (chunk.per_source_pieces[k].empty()) {
                continue;
            }
            cmd.CopyImageToBuffer(*sources[chunk.begin + k]->image,
                                  VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, buffer,
                                  regions(chunk.per_source_pieces[k]));
        }
        if (need_dst_copy) {
            cmd.CopyImageToBuffer(*destination.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, buffer,
                                  destination_regions);
        }
        const auto barrier = [&cmd](VkPipelineStageFlags from, VkAccessFlags written,
                                    VkPipelineStageFlags to, VkAccessFlags used) {
            cmd.PipelineBarrier(from, to, 0,
                                VkMemoryBarrier{
                                    .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                                    .pNext = nullptr,
                                    .srcAccessMask = written,
                                    .dstAccessMask = used,
                                });
        };
        constexpr VkAccessFlags SHADER_ACCESS =
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        const auto to_shader = [&] {
            barrier(VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, SHADER_ACCESS);
        };
        to_shader();
        gpu->Begin(cmd, buffer, chunk.total);
        const auto run = [&](AliasTransferGpu::Mode mode, const std::vector<AliasPiece>& pieces) {
            for (const AliasPiece& piece : pieces) {
                gpu->Dispatch(cmd, mode, static_cast<u32>(chunk.window_offset),
                              static_cast<u32>(chunk.window_size), piece.gpu);
            }
        };
        if (need_dst_scatter) {
            run(AliasTransferGpu::Mode::Scatter, chunk.destination_pieces);
            to_shader();
        }
        std::vector<std::pair<u64, u64>> active_written;
        for (const std::vector<AliasPiece>& pieces : chunk.per_source_pieces) {
            if (pieces.empty()) {
                continue;
            }
            bool overlaps_active = false;
            for (const AliasPiece& piece : pieces) {
                const u64 lo = (std::max)(piece.byte_begin, chunk.win_begin);
                const u64 hi = (std::min)(piece.byte_end, chunk.win_end);
                if (hi <= lo) {
                    continue;
                }
                for (const auto& [wlo, whi] : active_written) {
                    if (wlo < hi && lo < whi) {
                        overlaps_active = true;
                        break;
                    }
                }
                if (overlaps_active) {
                    break;
                }
            }
            if (overlaps_active) {
                to_shader();
                active_written.clear();
            }
            run(AliasTransferGpu::Mode::Scatter, pieces);
            for (const AliasPiece& piece : pieces) {
                const u64 lo = (std::max)(piece.byte_begin, chunk.win_begin);
                const u64 hi = (std::min)(piece.byte_end, chunk.win_end);
                if (hi > lo) {
                    active_written.emplace_back(lo, hi);
                }
            }
        }
        to_shader();
        run(AliasTransferGpu::Mode::Gather, chunk.destination_pieces);
        barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
        track_writes = false;
        PrepareImages({{&destination, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL}});
        track_writes = saved;
        cmd = Cmd();
        cmd.CopyBufferToImage(buffer, *destination.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                              destination_regions);
        MarkWritten(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
        impl.stats.alias_byte_transfers.fetch_add(1, std::memory_order_relaxed);
        impl.stats.alias_byte_bytes.fetch_add(chunk.window_size, std::memory_order_relaxed);
    }
    return true;
}

void Recorder::ClearTexture(const VC::ClearTexturePayload& p) {
    Storage* storage{};
    std::shared_ptr<Storage> owner;
    u32 level{};
    u32 ref_layer{};
    if (!ResolveRef(p.texture, storage, owner, level, ref_layer, "ClearTexture")) {
        return;
    }
    Storage& s = *storage;
    if (s.host.depth || s.host.stencil) {
        Unsupported("ClearTexture", "depth/stencil textures are cleared by the draw path");
        return;
    }
    if (s.samples != VK_SAMPLE_COUNT_1_BIT) {
        Unsupported("ClearTexture", "multisampled texture");
        return;
    }
    if (s.host.bc_standin) {
        Unsupported("ClearTexture", "BC stand-in of an ASTC texture");
        return;
    }
    const LevelExtent extent = ExtentOfLevel(s, level);
    const u32 x = static_cast<u32>((std::max)(p.region.x, 0));
    const u32 y = static_cast<u32>((std::max)(p.region.y, 0));
    if (x >= extent.width || y >= extent.height) {
        Failed("ClearTexture", "region outside the texture");
        return;
    }
    const u32 width = p.region.width > 0
                          ? (std::min)(static_cast<u32>(p.region.width), extent.width - x)
                          : extent.width - x;
    const u32 height = p.region.height > 0
                           ? (std::min)(static_cast<u32>(p.region.height), extent.height - y)
                           : extent.height - y;
    const bool is_3d = s.type == VK_IMAGE_TYPE_3D;
    u32 first_layer = ref_layer;
    u32 layer_count = 1;
    u32 z = 0;
    u32 depth = 1;
    if (is_3d) {
        z = static_cast<u32>((std::max)(p.region.z, 0));
        if (z >= extent.depth) {
            Failed("ClearTexture", "slice outside the texture");
            return;
        }
        depth = p.region.depth > 0 ? (std::min)(static_cast<u32>(p.region.depth), extent.depth - z)
                                   : extent.depth - z;
    } else if (p.layer_count != 0) {
        layer_count = p.layer_count;
    } else {
        first_layer = ref_layer + static_cast<u32>((std::max)(p.region.z, 0));
        layer_count = p.region.depth > 0 ? static_cast<u32>(p.region.depth) : 1u;
    }
    if (first_layer >= s.layers) {
        Failed("ClearTexture", "layer out of range");
        return;
    }
    layer_count = (std::min)(layer_count, s.layers - first_layer);

    const bool full_level = x == 0 && y == 0 && width == extent.width && height == extent.height &&
                            (!is_3d || (z == 0 && depth == extent.depth));
    const bool everything = full_level && s.levels == 1 && layer_count == s.layers;
    EnsureContentsAs("ClearTexture", s, everything);
    if (full_level) {
        PrepareImages({{&s, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL}});
        VkClearColorValue color{};
        if (p.is_integer) {
            std::memcpy(color.uint32, p.color, sizeof(color.uint32));
        } else {
            std::memcpy(color.float32, p.color, sizeof(color.float32));
        }
        const VkImageSubresourceRange range{
            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
            .baseMipLevel = level,
            .levelCount = 1,
            .baseArrayLayer = is_3d ? 0u : first_layer,
            .layerCount = is_3d ? 1u : layer_count,
        };
        Cmd().ClearColorImage(*s.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, color, range);
        if (everything && s.scaled && impl.EnsureImage(*s.scaled)) {
            Storage& twin = *s.scaled;
            NoteTouched(s.scaled);
            const bool saved = track_writes;
            track_writes = false;
            PrepareImages({{&twin, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL}});
            track_writes = saved;
            Cmd().ClearColorImage(*twin.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, color, range);
            s.scale_state = Rescale::AfterBlit();
        }
        MarkWritten(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
        return;
    }
    if (is_3d) {
        Unsupported("ClearTexture", "partial clear of a 3D texture");
        return;
    }
    ClearTexturePartial(s, level, first_layer, layer_count, x, y, width, height, p);
}

void Recorder::ClearTexturePartial(Storage& s, u32 level, u32 layer, u32 layer_count, u32 x, u32 y,
                                   u32 width, u32 height, const VC::ClearTexturePayload& p) {
    if (!s.host.attachable) {
        Unsupported("ClearTexture", "partial clear of a texture that cannot be a render target");
        return;
    }
    if (s.pending_unrestricted_formats || !s.FormatListAllows(s.host.format)) {
        if (!UpgradeImageCaps(s, false, true)) {
            return;
        }
    }
    auto pass_it = impl.clear_render_passes.find(s.host.format);
    if (pass_it == impl.clear_render_passes.end()) {
        const VkAttachmentDescription attachment{
            .flags = 0,
            .format = s.host.format,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
            .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
            .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
            .initialLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            .finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        };
        const VkAttachmentReference reference{
            .attachment = 0,
            .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        };
        const VkSubpassDescription subpass{
            .flags = 0,
            .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
            .inputAttachmentCount = 0,
            .pInputAttachments = nullptr,
            .colorAttachmentCount = 1,
            .pColorAttachments = &reference,
            .pResolveAttachments = nullptr,
            .pDepthStencilAttachment = nullptr,
            .preserveAttachmentCount = 0,
            .pPreserveAttachments = nullptr,
        };
        pass_it =
            impl.clear_render_passes
                .emplace(s.host.format, impl.device.GetLogical().CreateRenderPass({
                                            .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
                                            .pNext = nullptr,
                                            .flags = 0,
                                            .attachmentCount = 1,
                                            .pAttachments = &attachment,
                                            .subpassCount = 1,
                                            .pSubpasses = &subpass,
                                            .dependencyCount = 0,
                                            .pDependencies = nullptr,
                                        }))
                .first;
    }
    const LevelExtent extent = ExtentOfLevel(s, level);
    auto holder = std::make_shared<ClearHolder>();
    const VkImageViewUsageCreateInfo attachment_usage{
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
        .pNext = nullptr,
        .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
    };
    holder->view = impl.device.GetLogical().CreateImageView({
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .pNext = &attachment_usage,
        .flags = 0,
        .image = *s.image,
        .viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY,
        .format = s.host.format,
        .components{},
        .subresourceRange{
            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
            .baseMipLevel = level,
            .levelCount = 1,
            .baseArrayLayer = layer,
            .layerCount = layer_count,
        },
    });
    const VkImageView view = *holder->view;
    holder->framebuffer = impl.device.GetLogical().CreateFramebuffer({
        .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .renderPass = *pass_it->second,
        .attachmentCount = 1,
        .pAttachments = &view,
        .width = extent.width,
        .height = extent.height,
        .layers = layer_count,
    });
    flight.keepalive.push_back(holder);

    PrepareImages({{&s, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL}});
    const VkRenderPassBeginInfo begin_info{
        .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
        .pNext = nullptr,
        .renderPass = *pass_it->second,
        .framebuffer = *holder->framebuffer,
        .renderArea = {{static_cast<s32>(x), static_cast<s32>(y)}, {width, height}},
        .clearValueCount = 0,
        .pClearValues = nullptr,
    };
    Cmd().BeginRenderPass(begin_info, VK_SUBPASS_CONTENTS_INLINE);
    VkClearAttachment attachment{
        .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
        .colorAttachment = 0,
        .clearValue = {},
    };
    if (p.is_integer) {
        std::memcpy(attachment.clearValue.color.uint32, p.color,
                    sizeof(attachment.clearValue.color.uint32));
    } else {
        std::memcpy(attachment.clearValue.color.float32, p.color,
                    sizeof(attachment.clearValue.color.float32));
    }
    const VkClearRect rect{
        .rect = {{static_cast<s32>(x), static_cast<s32>(y)}, {width, height}},
        .baseArrayLayer = 0,
        .layerCount = layer_count,
    };
    Cmd().ClearAttachments(attachment, rect);
    Cmd().EndRenderPass();
    MarkWritten(VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
}

void Recorder::ClearBuffer(const VC::ClearBufferPayload& p) {
    if (p.size == 0) {
        return;
    }
    Pool* pool{};
    u64 offset{};
    if (!ResolvePoolRange(p.address, p.size, pool, offset, "ClearBuffer")) {
        return;
    }
    if (offset % 4 != 0 || p.size % 4 != 0) {
        Failed("ClearBuffer",
               fmt::format("address {:#x} / size {:#x} not 4-byte aligned", p.address, p.size));
        return;
    }
    FlushPending();
    Cmd().FillBuffer(pool->Handle(), offset, p.size, p.value);
    NotePoolWrite(*pool, offset, p.size);
    MarkWritten(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
}

void Recorder::CopyBufferToBuffer(const VC::CopyBufferToBufferPayload& p) {
    if (p.size == 0) {
        return;
    }
    Pool* src{};
    Pool* dst{};
    u64 src_offset{};
    u64 dst_offset{};
    if (!ResolvePoolRange(p.src, p.size, src, src_offset, "CopyBufferToBuffer") ||
        !ResolvePoolRange(p.dst, p.size, dst, dst_offset, "CopyBufferToBuffer")) {
        return;
    }
    if (src == dst && src_offset < dst_offset + p.size && dst_offset < src_offset + p.size) {
        Unsupported("CopyBufferToBuffer", "overlapping source and destination");
        return;
    }
    UploadRange(*src, src_offset, p.size);
    FlushPending();
    const VkBufferCopy region{.srcOffset = src_offset, .dstOffset = dst_offset, .size = p.size};
    Cmd().CopyBuffer(src->Handle(), dst->Handle(), region);
    NotePoolWrite(*dst, dst_offset, p.size);
    MarkWritten(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
}

void Recorder::CopyBufferToTexture(const VC::CopyBufferTexturePayload& p) {
    Storage* storage{};
    std::shared_ptr<Storage> owner;
    u32 level{};
    u32 layer{};
    if (!ResolveRef(p.texture, storage, owner, level, layer, "CopyBufferToTexture")) {
        return;
    }
    Storage& s = *storage;
    if (s.host.guest_layout_differs) {
        impl.stats.depth_upload_unsupported.fetch_add(1, std::memory_order_relaxed);
        Unsupported("CopyBufferToTexture",
                    "depth/stencil texel layout differs between guest and host");
        return;
    }
    Pool* pool{};
    u64 offset{};
    if (!ResolvePoolRange(p.buffer, 1, pool, offset, "CopyBufferToTexture")) {
        return;
    }
    if (s.host.needs_transcode) {
        DecodeBufferToTexture(s, level, layer, p, *pool, offset);
        return;
    }
    CopyGeometry geometry;
    if (!MakeCopyGeometry(s, level, layer, p.region, p.row_stride, p.image_stride, offset,
                          geometry)) {
        Unsupported("CopyBufferToTexture", "region/stride/alignment cannot be copied");
        return;
    }
    if (offset + geometry.span > pool->size) {
        Failed("CopyBufferToTexture", "source range leaves the memory pool");
        return;
    }
    ResolveCounterBatchIfOverlapping(*pool, offset, geometry.span);
    if (HasLinearWritebackOverlapping(*pool, offset, offset + geometry.span)) {
        EndDrawPass();
        FlushLinearWritebacks(pool, offset, offset + geometry.span);
    }
    const LevelExtent extent = ExtentOfLevel(s, level);
    const bool covers_level =
        p.region.x <= 0 && p.region.y <= 0 &&
        (p.region.width <= 0 || static_cast<u32>(p.region.width) >= extent.width) &&
        (p.region.height <= 0 || static_cast<u32>(p.region.height) >= extent.height);
    EnsureContentsAs("CopyBufferToTexture", s,
                   covers_level && s.levels == 1 && s.layers == 1 && s.type != VK_IMAGE_TYPE_3D);
    UploadRange(*pool, offset, geometry.span);
    PrepareImages({{&s, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL}});
    Cmd().CopyBufferToImage(pool->Handle(), *s.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                            geometry.regions);
    MarkWritten(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
}

bool Recorder::DecodeBufferToTexture(Storage& s, u32 level, u32 layer,
                                     const VC::CopyBufferTexturePayload& p, Pool& pool,
                                     u64 offset) {
    const BlockInfo block = FormatBlockInfo(s.desc.format);
    if (!block.bytes || s.samples != VK_SAMPLE_COUNT_1_BIT) {
        Unsupported("CopyBufferToTexture", "multisampled or layout-less compressed texture");
        return false;
    }
    const LevelExtent extent = ExtentOfLevel(s, level);
    const u32 x = static_cast<u32>((std::max)(p.region.x, 0));
    const u32 y = static_cast<u32>((std::max)(p.region.y, 0));
    if (x >= extent.width || y >= extent.height) {
        Failed("CopyBufferToTexture", "region outside the texture");
        return false;
    }
    if (x % block.width || y % block.height) {
        Unsupported("CopyBufferToTexture", "region of a compressed texture is not block aligned");
        return false;
    }
    const u32 width = p.region.width > 0
                          ? (std::min)(static_cast<u32>(p.region.width), extent.width - x)
                          : extent.width - x;
    const u32 height = p.region.height > 0
                           ? (std::min)(static_cast<u32>(p.region.height), extent.height - y)
                           : extent.height - y;
    if (s.host.bc_standin && !BcRegionAligned(x, y, width, height, extent.width, extent.height)) {
        Unsupported("CopyBufferToTexture",
                    "region of a BC stand-in is not aligned to its 4x4 blocks");
        return false;
    }
    const bool is_3d = s.type == VK_IMAGE_TYPE_3D;
    u32 z = static_cast<u32>((std::max)(p.region.z, 0));
    u32 depth_count = p.region.depth > 0 ? static_cast<u32>(p.region.depth) : 1u;
    u32 first_layer = layer;
    u32 slices = 1;
    if (is_3d) {
        if (z >= extent.depth) {
            Failed("CopyBufferToTexture", "slice outside the texture");
            return false;
        }
        depth_count = (std::min)(depth_count, extent.depth - z);
        slices = depth_count;
    } else {
        first_layer = layer + z;
        if (first_layer >= s.layers) {
            Failed("CopyBufferToTexture", "layer outside the texture");
            return false;
        }
        depth_count = (std::min)(depth_count, s.layers - first_layer);
        slices = depth_count;
        z = 0;
    }
    const u32 cols = CeilDiv(width, block.width);
    const u32 rows = CeilDiv(height, block.height);
    const u64 row_bytes = static_cast<u64>(cols) * block.bytes;
    const u64 row_stride = p.row_stride ? p.row_stride : row_bytes;
    const u64 image_stride = p.image_stride ? p.image_stride : row_stride * rows;
    if (row_stride < row_bytes || (slices > 1 && image_stride < row_stride * rows)) {
        Unsupported("CopyBufferToTexture", "strides smaller than the region");
        return false;
    }
    const u64 span = (slices - 1) * image_stride + (rows - 1) * row_stride + row_bytes;
    if (offset + span > pool.size) {
        Failed("CopyBufferToTexture", "source range leaves the memory pool");
        return false;
    }
    ResolveCounterBatchIfOverlapping(pool, offset, span);
    if (HasLinearWritebackOverlapping(pool, offset, offset + span)) {
        EndDrawPass();
        FlushLinearWritebacks(&pool, offset, offset + span);
    }
    {
        std::scoped_lock lock{pool.dirty_mutex};
        for (const Pool::Dirty& dirty : pool.gpu_dirty) {
            if (dirty.begin < offset + span && dirty.end > offset) {
                Unsupported("CopyBufferToTexture",
                            "the blocks were written by the GPU: they cannot be decoded on the "
                            "CPU");
                return false;
            }
        }
    }
    Common::ScratchBuffer<u8> scratch;
    const u8* data = impl.GuestBytes(pool, offset, span, scratch);
    if (!data) {
        Failed("CopyBufferToTexture", "source bytes are not readable");
        return false;
    }
    std::vector<u8> blocks(static_cast<size_t>(row_bytes * rows * slices));
    for (u32 slice = 0; slice < slices; ++slice) {
        for (u32 row = 0; row < rows; ++row) {
            std::memcpy(blocks.data() + (static_cast<u64>(slice) * rows + row) * row_bytes,
                        data + slice * image_stride + row * row_stride,
                        static_cast<size_t>(row_bytes));
        }
    }
    const u64 out_size = static_cast<u64>(width) * height * slices * DecodedTexelBytes(s.host);
    const StagingRange staging = AllocStaging(out_size, 64);
    const auto begin = std::chrono::steady_clock::now();
    DecodeBlocks(s.host, block, blocks, width, height, slices,
                 std::span<u8>{staging.pointer, static_cast<size_t>(out_size)});
    impl.stats.decode_ns.fetch_add(
        static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                             std::chrono::steady_clock::now() - begin)
                             .count()),
        std::memory_order_relaxed);
    impl.stats.decode_bytes.fetch_add(out_size, std::memory_order_relaxed);
    const bool covers = x == 0 && y == 0 && width == extent.width && height == extent.height &&
                        s.levels == 1 && s.layers == 1 && !is_3d;
    if (s.host.bc_standin && !PinStandin(s, "CopyBufferToTexture")) {
        Failed("CopyBufferToTexture", "the BC stand-in could not be recreated as BC3");
        return false;
    }
    EnsureContentsAs("DecodeBufferToTexture", s, covers);
    if (s.host.bc_standin) {
        const u64 layer_bytes = u64{width} * height * 4;
        const std::vector<BcChunk> chunks =
            SplitBcLayers(level, first_layer, slices, width, height, x, y);
        const bool recorded =
            RecordBcUpload(s, chunks, false, [&](const BcChunk& chunk, BcScratch& bc_scratch) {
                const VkBufferImageCopy region{
                    .bufferOffset =
                        staging.offset + u64{chunk.first_layer - first_layer} * layer_bytes,
                    .bufferRowLength = 0,
                    .bufferImageHeight = 0,
                    .imageSubresource{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, chunk.layers},
                    .imageOffset = {0, 0, 0},
                    .imageExtent = {width, height, 1},
                };
                Cmd().CopyBufferToImage(staging.buffer, *bc_scratch.image, VK_IMAGE_LAYOUT_GENERAL,
                                        region);
            });
        if (!recorded) {
            Failed("CopyBufferToTexture", "the BC stand-in could not be encoded");
        }
        return recorded;
    }
    PrepareImages({{&s, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL}});
    const VkBufferImageCopy region{
        .bufferOffset = staging.offset,
        .bufferRowLength = 0,
        .bufferImageHeight = 0,
        .imageSubresource{
            .aspectMask = TransferAspect(s),
            .mipLevel = level,
            .baseArrayLayer = first_layer,
            .layerCount = is_3d ? 1u : slices,
        },
        .imageOffset = {static_cast<s32>(x), static_cast<s32>(y), static_cast<s32>(is_3d ? z : 0)},
        .imageExtent = {width, height, is_3d ? slices : 1u},
    };
    Cmd().CopyBufferToImage(staging.buffer, *s.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, region);
    MarkWritten(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
    return true;
}

void Recorder::CopyTextureToBuffer(const VC::CopyBufferTexturePayload& p) {
    Storage* storage{};
    std::shared_ptr<Storage> owner;
    u32 level{};
    u32 layer{};
    if (!ResolveRef(p.texture, storage, owner, level, layer, "CopyTextureToBuffer")) {
        return;
    }
    Storage& s = *storage;
    if (s.host.needs_transcode || s.host.guest_layout_differs) {
        Unsupported("CopyTextureToBuffer",
                    s.host.needs_transcode
                        ? "the texture holds decoded texels of a compressed format; they cannot "
                          "be encoded back"
                        : "depth/stencil texel layout differs between guest and host");
        return;
    }
    Pool* pool{};
    u64 offset{};
    if (!ResolvePoolRange(p.buffer, 1, pool, offset, "CopyTextureToBuffer")) {
        return;
    }
    CopyGeometry geometry;
    const bool mirror_y = (p.flags & static_cast<u32>(VC::NVNcopyFlags::MIRROR_Y_BIT)) != 0;
    if (!MakeCopyGeometry(s, level, layer, p.region, p.row_stride, p.image_stride, offset,
                          geometry, mirror_y)) {
        Unsupported("CopyTextureToBuffer", "region/stride/alignment cannot be copied");
        return;
    }
    if (offset + geometry.span > pool->size) {
        Failed("CopyTextureToBuffer", "destination range leaves the memory pool");
        return;
    }
    ResolveCounterBatchIfOverlapping(*pool, offset, geometry.span);
    if (HasLinearWritebackOverlapping(*pool, offset, offset + geometry.span)) {
        EndDrawPass();
        FlushLinearWritebacks(pool, offset, offset + geometry.span);
    }
    EnsureContentsAs("CopyTextureToBuffer", s, false);
    if (geometry.padded) {
        UploadRange(*pool, offset, geometry.span);
    }
    PrepareImages({{&s, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL}});
    Cmd().CopyImageToBuffer(*s.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, pool->Handle(),
                            geometry.regions);
    NotePoolWrite(*pool, offset, geometry.span);
    MarkWritten(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
}

void Recorder::CopyTextureToTexture(const VC::CopyTextureToTexturePayload& p) {
    Storage* src{};
    Storage* dst{};
    std::shared_ptr<Storage> src_owner;
    std::shared_ptr<Storage> dst_owner;
    u32 src_level{};
    u32 src_layer{};
    u32 dst_level{};
    u32 dst_layer{};
    if (!ResolveRef(p.src, src, src_owner, src_level, src_layer, "CopyTextureToTexture") ||
        !ResolveRef(p.dst, dst, dst_owner, dst_level, dst_layer, "CopyTextureToTexture")) {
        return;
    }
    Texture* const src_texture = FindTexture(p.src.serial);
    Texture* const dst_texture = FindTexture(p.dst.serial);
    if (src_texture == nullptr || dst_texture == nullptr) {
        return;
    }
    const HostFormat src_view = src->host.bc_standin ? src->host : src_texture->host;
    const HostFormat dst_view = dst->host.bc_standin ? dst->host : dst_texture->host;
    const bool view_formats_differ = src_view.format != dst_view.format ||
                                     src_view.format != src->host.format ||
                                     dst_view.format != dst->host.format;
    if ((src->host.bc_standin && !PinStandin(*src, "CopyTextureToTexture")) ||
        (dst->host.bc_standin && !PinStandin(*dst, "CopyTextureToTexture"))) {
        Failed("CopyTextureToTexture", "a BC stand-in could not be recreated as BC3");
        return;
    }
    const bool mkw_atlas_copy = impl.mario_kart_world && src->host.needs_transcode &&
                                dst->host.needs_transcode && IsAstc8x8(src->host.pixel_format) &&
                                IsAstc8x8(dst->host.pixel_format) &&
                                ((src->host.bc_standin && dst->host.bc_standin &&
                                  ViewsBcStandin(src->host.format, dst->host.format)) ||
                                 SrgbStorageViewFormat(src->host.format) == dst->host.format ||
                                 SrgbStorageViewFormat(dst->host.format) == src->host.format);
    if (src->host.needs_transcode != dst->host.needs_transcode ||
        (src->host.needs_transcode && src->host.format != dst->host.format && !mkw_atlas_copy)) {
        Unsupported("CopyTextureToTexture",
                    src->host.needs_transcode && dst->host.needs_transcode
                        ? "the stand-ins of the two compressed formats differ"
                        : "only one side is a decoded stand-in of a compressed format");
        return;
    }
    const BlockInfo src_block = FormatBlockInfo(src->desc.format);
    const BlockInfo dst_block = FormatBlockInfo(dst->desc.format);
    if (src_block.bytes != dst_block.bytes || src_block.width != dst_block.width ||
        src_block.height != dst_block.height) {
        Unsupported("CopyTextureToTexture", "source and destination formats are not compatible");
        return;
    }
    const bool resolve =
        src->samples != VK_SAMPLE_COUNT_1_BIT && dst->samples == VK_SAMPLE_COUNT_1_BIT;
    const bool mirror_x = (p.flags & static_cast<u32>(VC::NVNcopyFlags::MIRROR_X_BIT)) != 0;
    const bool mirror_y = (p.flags & static_cast<u32>(VC::NVNcopyFlags::MIRROR_Y_BIT)) != 0;
    const bool mirror = mirror_x || mirror_y;
    if (mirror && (src == dst || src->samples != VK_SAMPLE_COUNT_1_BIT ||
                   dst->samples != VK_SAMPLE_COUNT_1_BIT || view_formats_differ ||
                   src_view.depth || src_view.stencil ||
                   !impl.device.IsFormatSupported(src_view.format,
                       VK_FORMAT_FEATURE_BLIT_SRC_BIT | VK_FORMAT_FEATURE_BLIT_DST_BIT,
                       FormatType::Optimal))) {
        Unsupported("CopyTextureToTexture", "mirrored image copy needs distinct, blit-compatible color images");
        return;
    }
    if (src->samples != dst->samples && !resolve) {
        Unsupported("CopyTextureToTexture", "sample counts differ");
        return;
    }
    if (resolve && (src_view.depth || src_view.stencil || dst_view.depth || dst_view.stencil)) {
        Unsupported("Downsample", "depth/stencil multisample resolve");
        return;
    }
    if (resolve && (view_formats_differ || src->host.format != dst->host.format)) {
        Unsupported("Downsample", "resolve between different host formats");
        return;
    }
    const LevelExtent src_extent = ExtentOfLevel(*src, src_level);
    const LevelExtent dst_extent = ExtentOfLevel(*dst, dst_level);
    const auto clamp_region = [](const VC::CopyRegion& r, const LevelExtent& e, u32& x, u32& y,
                                 u32& z, u32& w, u32& h) {
        x = static_cast<u32>((std::max)(r.x, 0));
        y = static_cast<u32>((std::max)(r.y, 0));
        z = static_cast<u32>((std::max)(r.z, 0));
        if (x >= e.width || y >= e.height) {
            return false;
        }
        w = r.width > 0 ? (std::min)(static_cast<u32>(r.width), e.width - x) : e.width - x;
        h = r.height > 0 ? (std::min)(static_cast<u32>(r.height), e.height - y) : e.height - y;
        return true;
    };
    u32 sx, sy, sz, sw, sh, dx, dy, dz, dw, dh;
    if (!clamp_region(p.src_region, src_extent, sx, sy, sz, sw, sh) ||
        !clamp_region(p.dst_region, dst_extent, dx, dy, dz, dw, dh)) {
        Failed("CopyTextureToTexture", "region outside the texture");
        return;
    }
    const bool resized = sw != dw || sh != dh;
    const u32 width = resized ? dw : (std::min)(sw, dst_extent.width - dx);
    const u32 height = resized ? dh : (std::min)(sh, dst_extent.height - dy);
    const bool partial_bc_copy =
        src->host.bc_standin &&
        (!BcRegionAligned(sx, sy, width, height, src_extent.width, src_extent.height) ||
         !BcRegionAligned(dx, dy, width, height, dst_extent.width, dst_extent.height));
    const u32 count = p.src_region.depth > 0 ? static_cast<u32>(p.src_region.depth) : 1u;
    const bool src_3d = src->type == VK_IMAGE_TYPE_3D;
    const bool dst_3d = dst->type == VK_IMAGE_TYPE_3D;
    if (src_3d != dst_3d) {
        Unsupported("CopyTextureToTexture", "copy between 3D and layered textures");
        return;
    }
    bool scaled_compute = false;
    if (view_formats_differ) {
        scaled_compute =
            !mirror && !resolve && src != dst && !src_3d && !dst_3d &&
            src->samples == VK_SAMPLE_COUNT_1_BIT && dst->samples == VK_SAMPLE_COUNT_1_BIT &&
            !src->host.bc_standin && !dst->host.bc_standin &&
            !src_view.depth && !src_view.stencil && !dst_view.depth && !dst_view.stencil &&
            !VideoCore::Surface::IsPixelFormatInteger(src_view.pixel_format) &&
            !VideoCore::Surface::IsPixelFormatInteger(dst_view.pixel_format) &&
            !VideoCore::Surface::IsPixelFormatSRGB(src_view.pixel_format) &&
            !VideoCore::Surface::IsPixelFormatSRGB(dst_view.pixel_format) &&
            dst_view.storage &&
            ScaledCopyGpu::Supported(impl.device, src_view.format, dst_view.format);
    }
    if (resized) {
        if (src_3d || dst_3d || src->samples != VK_SAMPLE_COUNT_1_BIT ||
            dst->samples != VK_SAMPLE_COUNT_1_BIT || src->host.bc_standin ||
            dst->host.bc_standin) {
            Unsupported("CopyTextureToTexture",
                        "scaled copy of 3D, multisampled or BC stand-in textures");
            return;
        }
        if (view_formats_differ) {
            if (!scaled_compute) {
                Unsupported("CopyTextureToTexture",
                            "scaled copy between these formats needs a shader conversion");
                return;
            }
        } else if (!impl.device.IsFormatSupported(
                       src->host.format,
                       VK_FORMAT_FEATURE_BLIT_SRC_BIT | VK_FORMAT_FEATURE_BLIT_DST_BIT,
                       FormatType::Optimal)) {
            Unsupported("CopyTextureToTexture", "scaled copy format cannot blit");
            return;
        }
    }
    const u32 src_first = src_3d ? src_layer : src_layer + sz;
    const u32 dst_first = dst_3d ? dst_layer : dst_layer + dz;
    const u32 layers =
        src_3d ? 1u
               : (std::min)({count, src->layers - (std::min)(src_first, src->layers - 1),
                             dst->layers - (std::min)(dst_first, dst->layers - 1)});
    const u32 depth =
        src_3d ? (std::min)({count, src_extent.depth - (std::min)(sz, src_extent.depth - 1),
                             dst_extent.depth - (std::min)(dz, dst_extent.depth - 1)})
               : 1u;

    if (partial_bc_copy && !src_3d && !dst_3d) {
        if (impl.logged_messages.insert("partial-bc-copy").second) {
            LOG_INFO(Render_Vulkan,
                     "[nvn] partial BC copy: {}x{} texels to mip {} layer {}; preserving block "
                     "neighbors",
                     width, height, dst_level, dst_first);
        }
        EnsureContentsAs("CopyTextureToTexture", *src, false);
        EnsureContentsAs("CopyTextureToTexture", *dst, false);
        BcGpuEncoder* encoder = impl.BcEncoder();
        if (!encoder || impl.device.MaxPushDescriptors() < 3) {
            Failed("CopyTextureToTexture", "partial BC copy needs three push descriptors");
            return;
        }
        const u32 bx = dx / 4 * 4;
        const u32 by = dy / 4 * 4;
        const u32 bw = (std::min)((dx + width + 3) / 4 * 4, dst_extent.width) - bx;
        const u32 bh = (std::min)((dy + height + 3) / 4 * 4, dst_extent.height) - by;
        const auto chunks = SplitBcLayers(dst_level, dst_first, layers, bw, bh, bx, by);
        const bool recorded =
            RecordBcUpload(*dst, chunks, false, [&](const BcChunk& chunk, BcScratch& scratch) {
                const bool saved = track_writes;
                track_writes = false;
                PrepareImages({{src, VK_IMAGE_LAYOUT_GENERAL}, {dst, VK_IMAGE_LAYOUT_GENERAL}});
                track_writes = saved;
                auto views = std::make_shared<std::vector<vk::ImageView>>();
                const auto view = [&](Storage& storage, u32 level, u32 first) {
                    views->push_back(impl.device.GetLogical().CreateImageView({
                        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
                        .image = *storage.image,
                        .viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY,
                        .format = storage.host.format == VK_FORMAT_BC3_SRGB_BLOCK
                                      ? VK_FORMAT_BC3_UNORM_BLOCK
                                      : storage.host.format,
                        .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, level, 1, first,
                                             chunk.layers},
                    }));
                    return **views->rbegin();
                };
                const VkImageView from =
                    view(*src, src_level, src_first + chunk.first_layer - dst_first);
                const VkImageView to = view(*dst, dst_level, chunk.first_layer);
                encoder->RecordCopy(Cmd(), from, to, *scratch.view,
                                    {static_cast<s32>(sx), static_cast<s32>(sy)},
                                    {static_cast<s32>(dx), static_cast<s32>(dy)},
                                    {static_cast<s32>(bx), static_cast<s32>(by)},
                                    {static_cast<s32>(width), static_cast<s32>(height)},
                                    {static_cast<s32>(bw), static_cast<s32>(bh)}, chunk.layers);
                flight.keepalive.push_back(std::move(views));
                PrepareImages({{dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL}});
            });
        if (!recorded) {
            Failed("CopyTextureToTexture", "partial BC copy could not be encoded");
        }
        return;
    }
    if (partial_bc_copy) {
        Unsupported("CopyTextureToTexture", "partial BC copy of a 3D texture");
        return;
    }

    const bool same = src == dst;
    const bool dst_covered = !same && !dst_3d && dx == 0 && dy == 0 && width == dst_extent.width &&
                             height == dst_extent.height && dst->levels == 1 &&
                             layers == dst->layers && dst->samples == VK_SAMPLE_COUNT_1_BIT;
    if (!mirror && !resolve && !same && !src_3d && src_level == 0 && dst_level == 0 &&
        CopyTextureScaled(*src, *dst, src_first, dst_first, layers,
                          {static_cast<s32>(sx), static_cast<s32>(sy), static_cast<s32>(dx),
                           static_cast<s32>(dy), width, height},
                          dst_covered)) {
        return;
    }
    EnsureContentsAs("CopyTextureToTexture", *src, false);
    if (scaled_compute) {
        if (!UpgradeImageCaps(*src, false, true) || !UpgradeImageCaps(*dst, true, true)) {
            Failed("CopyTextureToTexture", "scaled copy images could not gain the needed views");
            return;
        }
    }
    EnsureContentsAs("CopyTextureToTexture", *dst, dst_covered);
    if (scaled_compute) {
        ScaledCopyGpu* const copy = impl.ScaledCopy();
        if (!copy) {
            Failed("CopyTextureToTexture", "scaled copy pipeline is unavailable");
            return;
        }
        PrepareImages({{src, VK_IMAGE_LAYOUT_GENERAL}, {dst, VK_IMAGE_LAYOUT_GENERAL}});
        auto views = std::make_shared<std::vector<vk::ImageView>>();
        views->reserve(2);
        const auto view = [&](const Storage& storage, VkFormat format, u32 level, u32 first) {
            views->push_back(impl.device.GetLogical().CreateImageView({
                .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
                .image = *storage.image,
                .viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY,
                .format = format,
                .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, level, 1, first, layers},
            }));
            return **views->rbegin();
        };
        const VkImageView from = view(*src, src_view.format, src_level, src_first);
        const VkImageView to = view(*dst, dst_view.format, dst_level, dst_first);
        const bool linear_filter =
            (p.flags & static_cast<u32>(VC::NVNcopyFlags::LINEAR_FILTER_BIT)) != 0;
        copy->Record(Cmd(), from, to, {static_cast<s32>(sx), static_cast<s32>(sy)},
                     {static_cast<s32>(sw), static_cast<s32>(sh)},
                     {static_cast<s32>(dx), static_cast<s32>(dy)},
                     {static_cast<s32>(dw), static_cast<s32>(dh)}, layers, linear_filter);
        flight.keepalive.push_back(std::move(views));
        MarkWritten(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT);
        return;
    }
    if (same) {
        PrepareImages({{src, VK_IMAGE_LAYOUT_GENERAL}});
    } else {
        write_level = dst_level;
        PrepareImages({{src, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL},
                       {dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL}});
        write_level.reset();
    }
    const VkImageLayout src_layout =
        same ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    const VkImageLayout dst_layout =
        same ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    const VkImageSubresourceLayers src_sub{
        .aspectMask = CopyAspect(*src),
        .mipLevel = src_level,
        .baseArrayLayer = src_3d ? 0u : src_first,
        .layerCount = layers,
    };
    const VkImageSubresourceLayers dst_sub{
        .aspectMask = CopyAspect(*dst),
        .mipLevel = dst_level,
        .baseArrayLayer = dst_3d ? 0u : dst_first,
        .layerCount = layers,
    };
    if (mirror) {
        const VkImageBlit region{
            .srcSubresource = src_sub,
            .srcOffsets = {{static_cast<s32>(sx), static_cast<s32>(sy),
                            static_cast<s32>(src_3d ? sz : 0)},
                           {static_cast<s32>(sx + sw), static_cast<s32>(sy + sh),
                            static_cast<s32>((src_3d ? sz : 0) + depth)}},
            .dstSubresource = dst_sub,
            .dstOffsets = {{static_cast<s32>(dx + (mirror_x ? dw : 0)),
                            static_cast<s32>(dy + (mirror_y ? dh : 0)),
                            static_cast<s32>(dst_3d ? dz : 0)},
                           {static_cast<s32>(dx + (mirror_x ? 0 : dw)),
                            static_cast<s32>(dy + (mirror_y ? 0 : dh)),
                            static_cast<s32>((dst_3d ? dz : 0) + depth)}},
        };
        Cmd().BlitImage(*src->image, src_layout, *dst->image, dst_layout, region, VK_FILTER_NEAREST);
    } else if (resolve) {
        const VkImageResolve region{
            .srcSubresource = src_sub,
            .srcOffset = {static_cast<s32>(sx), static_cast<s32>(sy),
                          static_cast<s32>(src_3d ? sz : 0)},
            .dstSubresource = dst_sub,
            .dstOffset = {static_cast<s32>(dx), static_cast<s32>(dy),
                          static_cast<s32>(dst_3d ? dz : 0)},
            .extent = {width, height, depth},
        };
        Cmd().ResolveImage(*src->image, src_layout, *dst->image, dst_layout, region);
    } else if (resized) {
        const bool linear_filter =
            (p.flags & static_cast<u32>(VC::NVNcopyFlags::LINEAR_FILTER_BIT)) != 0;
        const bool filtered =
            linear_filter && !src_view.depth && !src_view.stencil &&
            !VideoCore::Surface::IsPixelFormatInteger(src_view.pixel_format) &&
            impl.device.IsFormatSupported(src->host.format,
                                          VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT,
                                          FormatType::Optimal);
        const VkImageBlit region{
            .srcSubresource = src_sub,
            .srcOffsets = {{static_cast<s32>(sx), static_cast<s32>(sy), 0},
                           {static_cast<s32>(sx + sw), static_cast<s32>(sy + sh), 1}},
            .dstSubresource = dst_sub,
            .dstOffsets = {{static_cast<s32>(dx), static_cast<s32>(dy), 0},
                           {static_cast<s32>(dx + dw), static_cast<s32>(dy + dh), 1}},
        };
        Cmd().BlitImage(*src->image, src_layout, *dst->image, dst_layout, region,
                        filtered ? VK_FILTER_LINEAR : VK_FILTER_NEAREST);
    } else {
        const VkImageCopy region{
            .srcSubresource = src_sub,
            .srcOffset = {static_cast<s32>(sx), static_cast<s32>(sy),
                          static_cast<s32>(src_3d ? sz : 0)},
            .dstSubresource = dst_sub,
            .dstOffset = {static_cast<s32>(dx), static_cast<s32>(dy),
                          static_cast<s32>(dst_3d ? dz : 0)},
            .extent = {width, height, depth},
        };
        Cmd().CopyImage(*src->image, src_layout, *dst->image, dst_layout, region);
    }
    MarkWritten(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
}

void Recorder::FenceSync(const VC::FenceSyncPayload& p) {
    has_sync_fence = true;
    impl.NoteUse(p.sync_serial, flight.seq);
    impl.syncs[p.sync_serial] =
        SyncPoint{*queue.timeline, segments.back().signal_value, queue_index};
    segment_signaled = true;
}

void Recorder::WaitSync(const VC::WaitSyncPayload& p) {
    impl.NoteUse(p.sync_serial, flight.seq);
    const auto it = impl.syncs.find(p.sync_serial);
    if (it == impl.syncs.end()) {
        Failed("WaitSync", fmt::format("sync {:#x} was never fenced", p.sync_serial));
        return;
    }
    if (it->second.semaphore == VK_NULL_HANDLE || it->second.queue == queue_index) {
        return;
    }
    if (draw.HasShadows()) {
        draw.FlushShadows();
    }
    MarkWritten(ALL_STAGES, ALL_WRITES);
}

void Recorder::SignalEvent(const VC::SignalEventPayload& p) {
    impl.events.Signal(p.event_address, p.mode, p.value,
                       VC::SignalPoint{queue_index, segments.back().signal_value});
    segment_signaled = true;
    impl.stats.event_signals.fetch_add(1, std::memory_order_relaxed);
    if (Debug::Timeline()) {
        Debug::TimelineEvent("signal", flight.seq,
                             fmt::format("q={} addr={:#x} mode={} value={} tv={}", queue_index,
                                         p.event_address, p.mode, p.value,
                                         segments.back().signal_value));
    }
}

bool Recorder::WaitEvent(const VC::WaitEventPayload& p, bool& release) {
    event_deps.clear();
    const VC::EventModel::WaitCheck check =
        impl.events.Wait(p.event_address, p.mode, p.value, event_deps);
    const auto note = [&](const char* what) {
        std::string deps;
        for (const VC::SignalPoint& dep : event_deps) {
            deps += fmt::format("{}{}:{}", deps.empty() ? "" : ",", dep.queue, dep.value);
        }
        Debug::TimelineEvent(what, flight.seq,
                             fmt::format("q={} addr={:#x} mode={} want={} cur={} deps={}",
                                         queue_index, p.event_address, p.mode, p.value,
                                         check.current, deps.empty() ? "-" : deps));
    };
    if (!check.satisfied) {
        if (!release) {
            if (Debug::Timeline() && !wait_block_noted) {
                wait_block_noted = true;
                note("wait_blocked");
            }
            return false;
        }
        release = false;
        wait_block_noted = false;
        impl.stats.waits_unsatisfied.fetch_add(1, std::memory_order_relaxed);
        if (impl.unsatisfied_logged.emplace(p.event_address, p.mode, p.value).second) {
            LOG_ERROR(
                Render_Vulkan,
                "[nvn] queue {} submission {} waited {} ms for event {:#x} to satisfy {} {:#x}, "
                "but its word is {:#x} and nothing signalled it; passing the wait (later "
                "releases of this wait are only counted in waits_unsatisfied)",
                queue_index, flight.seq, impl.options.parked_timeout.count(), p.event_address,
                p.mode == VC::EVENT_WAIT_EQUAL         ? "=="
                : p.mode == VC::EVENT_WAIT_GEQUAL_WRAP ? ">= (wrapping)"
                                                       : "(unknown mode)",
                p.value, check.current);
        }
        return true;
    }
    impl.stats.event_waits.fetch_add(1, std::memory_order_relaxed);
    if (Debug::Timeline()) {
        note(wait_block_noted ? "wait_resumed" : "wait_ok");
        wait_block_noted = false;
    }
    const bool foreign = std::ranges::any_of(
        event_deps, [this](const VC::SignalPoint& dep) { return dep.queue != queue_index; });
    if (!foreign) {
        return true;
    }
    if (draw.HasShadows()) {
        draw.FlushShadows();
    }
    MarkWritten(ALL_STAGES, ALL_WRITES);
    return true;
}

void Recorder::Suspend() {
    if (records_replayed == records_at_piece) {
        return;
    }
    SubmitPiece();
    const auto& entries = impl.submit_batch.entries;
    if (impl.coalesce_early_submit && impl.options.early_submit &&
        SubmitAtEventWait(entries.size(), impl.gpu_submitted_seq.load(std::memory_order_relaxed),
                          impl.gpu_completed_seq.load(std::memory_order_relaxed)) &&
        std::ranges::any_of(entries, [](const auto& entry) { return entry.has_gpu_work; })) {
        impl.FlushSubmitBatchAsync();
    }
    if (Debug::Timeline()) {
        Debug::TimelineEvent("event_wait", flight.seq);
    }
}

CounterFlight& Recorder::Counters() {
    if (!flight.counters) {
        flight.counters = std::make_unique<CounterFlight>();
    }
    return *flight.counters;
}

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 5245)
#endif
bool Recorder::BeginRenderCondition() {
    if (!queue.occlusion_counting) {
        ++queue.uncounted_draws;
    }
    if (render_state == RenderState::Enabled && !queue.occlusion_counting) {
        return true;
    }
    CounterEngine* const engine = impl.counters_engine.get();
    if (!engine) {
        return true;
    }
    if (render_state == RenderState::Disabled) {
        engine->Stats().ops_skipped.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    if (queue.occlusion_counting && !occlusion && !engine->InPassQueries()) {
        occlusion = engine->BeginOcclusion(Cmd(), Counters());
    }
    if (render_state == RenderState::Conditional) {
        engine->BeginConditional(Cmd(), condition_slot);
        condition_open = true;
        engine->Stats().ops_gated.fetch_add(1, std::memory_order_relaxed);
    }
    return true;
}
#ifdef _MSC_VER
#pragma warning(pop)
#endif

void Recorder::EndRenderCondition() {
    if (condition_open) {
        impl.counters_engine->EndConditional(Cmd());
        condition_open = false;
    }
}

void Recorder::FoldOcclusion() {
    if (!occlusion) {
        return;
    }
    impl.counters_engine->FoldOcclusion(Cmd(), Counters(), *occlusion, queue_index, flight.seq);
    occlusion.reset();
    MarkWritten(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
}

void Recorder::ResolveCounterBatch() {
    if (counter_batch.Empty()) {
        ordered_reports = 0;
        return;
    }
    const u32 count = static_cast<u32>(counter_batch.events.size());
    vk::CommandBuffer cmd = Cmd();
    const GpuProf::Scope prof{flight.gpu_prof.get(), cmd,
                              GpuProf::Tag{.kind = GpuProf::Kind::Copy,
                                           .count = count,
                                           .hash_a = GpuProf::SUB_COUNTERS}};
    impl.counters_engine->ResolveBatch(cmd, Counters(), counter_batch, queue_index, flight.seq,
                                       false);
    ordered_reports = 0;
    MarkWritten(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
}

void Recorder::ResolveCounterBatchIfOverlapping(const Pool& pool, u64 offset, u64 size) {
    if (counter_batch.HasReports() && counter_batch.Writes(&pool, offset, size)) {
        ResolveCounterBatch();
    }
}

void Recorder::ReserveCounterEvents(BreakCause cause) {
    if (counter_batch.Room(3)) {
        return;
    }
    EndDrawPass(cause);
    ResolveCounterBatch();
}

bool Recorder::CounterOpKeepsPass(VC::Op op, const void* payload, size_t payload_size) {
    if (op == VC::Op::ReportCounter && payload_size >= sizeof(VC::ReportCounterPayload)) {
        const auto& report = *static_cast<const VC::ReportCounterPayload*>(payload);
        const CounterEngine* const engine = impl.Counters();
        if (!engine) {
            return false;
        }
        return IsTimestampReport(report)
                   ? engine->TimestampInPass()
                   : report.counter_type == CounterType::SamplesPassed && engine->InPassQueries();
    }
    if (op == VC::Op::ResetCounter && payload_size >= sizeof(VC::ResetCounterPayload)) {
        const CounterEngine* const engine = impl.Counters();
        return engine && (engine->InPassQueries() ||
                          static_cast<const VC::ResetCounterPayload*>(payload)->counter_type !=
                              CounterType::SamplesPassed);
    }
    return false;
}

void Recorder::ReportValue(const VC::ReportValuePayload& p) {
    Pool* pool{};
    u64 offset{};
    if (!ResolvePoolRange(p.address, sizeof(u32), pool, offset, "ReportValue")) {
        return;
    }
    CounterEngine* const engine = impl.Counters();
    if (offset % 4 != 0) {
        Failed("ReportValue", fmt::format("address {:#x} is not 4-byte aligned", p.address));
        return;
    }
    EndDrawPass(BreakCause::ReportValue);
    FlushPending();
    Cmd().FillBuffer(pool->Handle(), offset, sizeof(u32), p.value);
    NotePoolWrite(*pool, offset, sizeof(u32));
    MarkWritten(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
    if (engine) {
        engine->Stats().reports_value.fetch_add(1, std::memory_order_relaxed);
    }
}

void Recorder::ReportCounter(const VC::ReportCounterPayload& p) {
    Pool* pool{};
    u64 offset{};
    if (!ResolvePoolRange(p.address, 2 * sizeof(u64), pool, offset, "ReportCounter", true, false)) {
        return;
    }
    if (offset % 4 != 0) {
        Failed("ReportCounter", fmt::format("address {:#x} is not 4-byte aligned", p.address));
        return;
    }
    CounterEngine* const engine = impl.Counters();
    if (!engine) {
        Unsupported("ReportCounter", "the counter engine could not be created");
        return;
    }
    if (p.counter_type == CounterType::SamplesPassed && Debug::Get().draw_log != 0 &&
        Debug::FrameSelected(impl.presents_recorded + 1)) {
        LOG_INFO(Render_Vulkan, "[nvn] draw-marker f{} report samples address={:#x} counting={}",
                 impl.presents_recorded + 1, p.address, queue.occlusion_counting);
    }
    const bool timestamp = IsTimestampReport(p);
    const bool in_pass = p.counter_type == CounterType::SamplesPassed && engine->InPassQueries();
    const VkBuffer destination = pool->Handle();
    if (in_pass) {
        const bool zero_pending =
            std::ranges::any_of(deferred_zero, [&](const std::pair<VkBuffer, u64>& zero) {
                return zero.first == destination && zero.second < offset + sizeof(u64) &&
                       offset < zero.second + sizeof(u64);
            });
        if (zero_pending) {
            EndDrawPass(BreakCause::ReportCounter);
        }
        ReserveCounterEvents(BreakCause::ReportCounter);
    }
    if (!(timestamp && engine->TimestampInPass()) && !in_pass) {
        EndDrawPass(BreakCause::ReportCounter);
    }
    CounterFlight& counters = Counters();
    bool wrote_memory = false;
    switch (p.counter_type) {
    case CounterType::SamplesPassed:
        if (in_pass) {
            if (occlusion) {
                engine->EndOcclusion(Cmd(), counters, *occlusion);
                counter_batch.AddQuery(*occlusion);
                occlusion.reset();
            }
            counter_batch.AddReport(destination, offset, pool);
            if (!draw.PassOpen()) {
                ordered_reports = counter_batch.reports.size();
            }
        } else {
            FoldOcclusion();
            ResolveCounterBatchIfOverlapping(*pool, offset, sizeof(u64));
            engine->CopyAccumulator(Cmd(), queue_index, destination, offset);
            wrote_memory = true;
        }
        engine->Stats().reports_samples.fetch_add(1, std::memory_order_relaxed);
        if (queue.uncounted_draws != 0) {
            engine->Stats().reports_samples_uncounted.fetch_add(1, std::memory_order_relaxed);
            LogOnce("DIAG SAMPLES_PASSED report after draws that were not counted (no report was "
                    "visible after the reset when they were recorded)");
        }
        queue.occlusion_counting = SamplesReportFollows();
        break;
    case CounterType::Timestamp:
    case CounterType::TimestampTop:
        if (draw.PassOpen()) {
            deferred_zero.emplace_back(destination, offset);
        } else {
            ResolveCounterBatchIfOverlapping(*pool, offset, sizeof(u64));
            FlushPending();
            Cmd().FillBuffer(destination, offset, sizeof(u64), 0);
            wrote_memory = true;
        }
        engine->Stats().reports_timestamp.fetch_add(1, std::memory_order_relaxed);
        break;
    default:
        ResolveCounterBatchIfOverlapping(*pool, offset, sizeof(u64));
        FlushPending();
        Cmd().FillBuffer(destination, offset, sizeof(u64), 0);
        wrote_memory = true;
        engine->Stats().reports_unsupported_type.fetch_add(1, std::memory_order_relaxed);
        LogOnce(fmt::format("counter type {:#x} is not counted by the Vulkan replay; its reports "
                            "carry 0",
                            p.counter_type));
        break;
    }
    NotePoolWrite(*pool, offset, sizeof(u64), true, 0, 0, 0, true);
    TimestampReport report;
    report.address = p.address;
    report.host = pool->host ? pool->host + offset : nullptr;
    report.owner = impl.pools.at(pool->serial);
    if (p.counter_type == CounterType::SamplesPassed && VideoCommon::Nvn::TimestampTraceEnabled()) {
        counters.traced_samples.push_back(report);
    }
    engine->WriteTimestamp(Cmd(), counters, p.counter_type == CounterType::TimestampTop,
                           std::move(report));
    if (wrote_memory) {
        MarkWritten(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
    }
}

void Recorder::FlushDeferredReports() {
    if (deferred_zero.empty() || draw.PassOpen()) {
        return;
    }
    if (counter_batch.HasReports()) {
        const bool overlaps_batch =
            std::ranges::any_of(deferred_zero, [&](const std::pair<VkBuffer, u64>& zero) {
                return std::ranges::any_of(counter_batch.reports, [&](const CounterBatch::Report& r) {
                    return r.buffer == zero.first && r.offset < zero.second + sizeof(u64) &&
                           zero.second < r.offset + sizeof(u64);
                });
            });
        if (overlaps_batch) {
            ResolveCounterBatch();
        }
    }
    const bool had_full_deferred = DeferredCoversFullTransfer(VK_ACCESS_TRANSFER_WRITE_BIT);
    vk::CommandBuffer cmd = Cmd();
    if (!had_full_deferred) {
        const VkMemoryBarrier pre_barrier{
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = ALL_WRITES,
            .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        };
        cmd.PipelineBarrier(ALL_STAGES, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, pre_barrier);
    }
    for (const auto& [buffer, offset] : deferred_zero) {
        cmd.FillBuffer(buffer, offset, sizeof(u64), 0);
    }
    deferred_zero.clear();
    MarkWritten(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
}

bool Recorder::SamplesReportFollows() const {
    const auto scan = [](std::span<const u64> list, size_t from, bool& decided) {
        size_t index = from;
        while (index < list.size()) {
            const auto* header = reinterpret_cast<const VC::RecordHeader*>(&list[index]);
            if (header->op == static_cast<u16>(VC::Op::End) ||
                header->size < sizeof(VC::RecordHeader) || header->size % 8 != 0 ||
                index + header->size / 8 > list.size()) {
                break;
            }
            const auto* payload = reinterpret_cast<const u32*>(header + 1);
            if (header->op == static_cast<u16>(VC::Op::ReportCounter) &&
                header->size >= sizeof(VC::RecordHeader) + sizeof(VC::ReportCounterPayload) &&
                reinterpret_cast<const VC::ReportCounterPayload*>(header + 1)->counter_type ==
                    CounterType::SamplesPassed) {
                decided = true;
                return true;
            }
            if (header->op == static_cast<u16>(VC::Op::ResetCounter) &&
                payload[0] == CounterType::SamplesPassed) {
                decided = true;
                return false;
            }
            index += header->size / 8;
        }
        return false;
    };
    bool decided = false;
    const bool here = scan(current_list, next_record, decided);
    if (decided) {
        return here;
    }
    if (lookahead_submission != nullptr) {
        for (size_t i = lookahead_list + 1; i < lookahead_submission->lists.size(); ++i) {
            const bool later = scan(lookahead_submission->lists[i], 0, decided);
            if (decided) {
                return later;
            }
        }
    }
    return true;
}

void Recorder::ResetCounter(const VC::ResetCounterPayload& p) {
    CounterEngine* const engine = impl.Counters();
    if (!engine) {
        Unsupported("ResetCounter", "the counter engine could not be created");
        return;
    }
    engine->Stats().resets.fetch_add(1, std::memory_order_relaxed);
    if (p.counter_type != CounterType::SamplesPassed) {
        return;
    }
    if (Debug::Get().draw_log != 0 && Debug::FrameSelected(impl.presents_recorded + 1)) {
        LOG_INFO(Render_Vulkan, "[nvn] draw-marker f{} reset samples", impl.presents_recorded + 1);
    }
    if (engine->InPassQueries()) {
        ReserveCounterEvents(BreakCause::ResetCounter);
        if (occlusion) {
            engine->EndOcclusion(Cmd(), Counters(), *occlusion);
            occlusion.reset();
        }
        counter_batch.AddReset();
    } else {
        EndDrawPass(BreakCause::ResetCounter);
        if (occlusion) {
            engine->EndOcclusion(Cmd(), Counters(), *occlusion);
            occlusion.reset();
        }
        engine->ResetAccumulator(Cmd(), queue_index);
        MarkWritten(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
    }
    queue.uncounted_draws = 0;
    queue.occlusion_counting = SamplesReportFollows();
}

void Recorder::SetRenderCondition(const VC::SetRenderConditionPayload& p) {
    CounterEngine* const engine = impl.Counters();
    if (!engine) {
        Unsupported("SetRenderCondition", "the counter engine could not be created; drawing");
        render_state = RenderState::Enabled;
        return;
    }
    EndRenderCondition();
    switch (p.kind) {
    case 1:
        render_state = RenderState::Enabled;
        return;
    case 2:
        render_state = RenderState::Disabled;
        return;
    case 0:
        break;
    default:
        Failed("SetRenderCondition", fmt::format("unknown kind {}", p.kind));
        render_state = RenderState::Enabled;
        return;
    }
    Pool* pool_a{};
    Pool* pool_b{};
    u64 offset_a{};
    u64 offset_b{};
    if (!ResolvePoolRange(p.address, sizeof(u64), pool_a, offset_a, "SetRenderEnableConditional") ||
        !ResolvePoolRange(p.address + 16, sizeof(u64), pool_b, offset_b,
                          "SetRenderEnableConditional")) {
        engine->Stats().conditions_unresolved.fetch_add(1, std::memory_order_relaxed);
        render_state = RenderState::Enabled;
        return;
    }
    if (engine->GpuConditions()) {
        const u32 mode = p.mode & 1;
        const ConditionPrefetch::Entry* const ahead =
            condition_prefetch.Find(p.address, mode, pool_a, offset_a, pool_b, offset_b);
        if (ahead != nullptr &&
            engine->SlotsAllocated() <= ahead->position + CounterEngine::SLOT_COUNT &&
            !draw.InlineUpdatePending(p.address, CounterEngine::REPORT_PAIR_SPAN) &&
            !HasLinearWritebackOverlapping(*pool_a, offset_a, offset_a + sizeof(u64)) &&
            !HasLinearWritebackOverlapping(*pool_b, offset_b, offset_b + sizeof(u64))) {
            condition_slot = ahead->slot;
            condition_prefetch.MarkUsed(*ahead);
            render_state = RenderState::Conditional;
            engine->Stats().conditions_prefetched.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        EndDrawPass(BreakCause::RenderCondition);
        if (!linear_writebacks.empty()) {
            FlushLinearWritebacks(pool_a, offset_a, offset_a + sizeof(u64));
            FlushLinearWritebacks(pool_b, offset_b, offset_b + sizeof(u64));
        }
        PrefetchConditions(p.address, mode, *pool_a, offset_a, *pool_b, offset_b);
        return;
    }
    EndDrawPass(BreakCause::RenderCondition);
    if (!linear_writebacks.empty()) {
        FlushLinearWritebacks(pool_a, offset_a, offset_a + sizeof(u64));
        FlushLinearWritebacks(pool_b, offset_b, offset_b + sizeof(u64));
    }
    UploadRange(*pool_a, offset_a, sizeof(u64));
    UploadRange(*pool_b, offset_b, sizeof(u64));
    EvaluateConditionOnCpu(*pool_a, offset_a, *pool_b, offset_b, p.mode & 1);
}

void Recorder::ClearPrefetchedConditions(bool raw_write) {
    if (condition_prefetch.Empty()) {
        return;
    }
    CounterEngineStats& stats = impl.counters_engine->Stats();
    (raw_write ? stats.conditions_cleared_raw : stats.conditions_cleared_boundary)
        .fetch_add(condition_prefetch.Size(), std::memory_order_relaxed);
    stats.conditions_unused.fetch_add(condition_prefetch.Unused(), std::memory_order_relaxed);
    condition_prefetch.Clear();
}

void Recorder::PrefetchConditions(u64 address, u32 mode, Pool& pool_a, u64 offset_a, Pool& pool_b,
                                  u64 offset_b) {
    if (counter_batch.HasReports() &&
        (counter_batch.Writes(&pool_a, offset_a, sizeof(u64)) ||
         counter_batch.Writes(&pool_b, offset_b, sizeof(u64)))) {
        ResolveCounterBatch();
    }
    CounterEngine& engine = *impl.counters_engine;
    prefetch_batch.clear();
    prefetch_batch.push_back({.address = address,
                              .mode = mode,
                              .pool_a = &pool_a,
                              .offset_a = offset_a,
                              .pool_b = &pool_b,
                              .offset_b = offset_b});
    condition_upload_scratch.clear();
    if (pool_a.backing == Pool::Backing::Mirror) {
        condition_upload_scratch.push_back({&pool_a, offset_a, sizeof(u64)});
    }
    if (pool_b.backing == Pool::Backing::Mirror) {
        condition_upload_scratch.push_back({&pool_b, offset_b, sizeof(u64)});
    }
    prefetch_written.Clear();
    const auto mark = [&](u64 at, u64 size) {
        if (size == 0) {
            return;
        }
        for (u64 granule = at >> 3; granule <= (at + size - 1) >> 3; ++granule) {
            prefetch_written.Insert(granule);
        }
    };
    const auto written = [&](u64 at) {
        return prefetch_written.Contains(at >> 3) || prefetch_written.Contains((at + 7) >> 3);
    };
    const bool ahead = Debug::Get().condition_prefetch;
    prefetch_keys.Clear();
    const auto key = [](u64 at, u32 condition_mode) { return at << 1 | condition_mode; };
    prefetch_keys.Insert(key(address, mode));
    const auto visit = [&](const ConditionLookahead::Step& step) {
        if (step.kind == ConditionLookahead::Kind::Write) {
            mark(step.address, step.size);
            return true;
        }
        Pool* next_a{};
        Pool* next_b{};
        u64 next_offset_a{};
        u64 next_offset_b{};
        if (step.condition_kind == 0 && !written(step.address) && !written(step.address + 16) &&
            !prefetch_keys.Contains(key(step.address, step.mode)) &&
            !condition_prefetch.Contains(step.address, step.mode) &&
            ResolveReportPairQuietly(step.address, next_a, next_offset_a, next_b, next_offset_b) &&
            (!counter_batch.HasReports() ||
             (!counter_batch.Writes(next_a, next_offset_a, sizeof(u64)) &&
              !counter_batch.Writes(next_b, next_offset_b, sizeof(u64)))) &&
            !HasLinearWritebackOverlapping(*next_a, next_offset_a, next_offset_a + sizeof(u64)) &&
            !HasLinearWritebackOverlapping(*next_b, next_offset_b, next_offset_b + sizeof(u64))) {
            prefetch_keys.Insert(key(step.address, step.mode));
            prefetch_batch.push_back({.address = step.address,
                                      .mode = step.mode,
                                      .pool_a = next_a,
                                      .offset_a = next_offset_a,
                                      .pool_b = next_b,
                                      .offset_b = next_offset_b});
            if (next_a->backing == Pool::Backing::Mirror) {
                condition_upload_scratch.push_back({next_a, next_offset_a, sizeof(u64)});
            }
            if (next_b->backing == Pool::Backing::Mirror) {
                condition_upload_scratch.push_back({next_b, next_offset_b, sizeof(u64)});
            }
        }
        return prefetch_batch.size() < CounterEngine::MAX_CONDITION_BATCH;
    };
    if (ahead) {
        condition_lookahead.Walk(next_record, visit);
    }
    const u32 count = static_cast<u32>(prefetch_batch.size());
    const u32 first_slot = engine.AllocateSlots(flight.seq, count);
    const u64 first_position = engine.SlotsAllocated() - count;
    condition_prefetch.DropRecycled(engine.SlotsAllocated(), CounterEngine::SLOT_COUNT);
    prefetch_inputs.clear();
    for (u32 i = 0; i < count; ++i) {
        ConditionPrefetch::Entry& c = prefetch_batch[i];
        c.slot = first_slot + i * CounterEngine::SLOT_SIZE;
        c.position = first_position + i;
        prefetch_inputs.push_back(
            {c.pool_a->Handle(), c.offset_a, c.pool_b->Handle(), c.offset_b, c.mode});
    }
    UploadRanges(condition_upload_scratch);
    {
        vk::CommandBuffer cmd = Cmd();
        const GpuProf::Scope prof{flight.gpu_prof.get(), cmd,
                                  GpuProf::Tag{.kind = GpuProf::Kind::Copy,
                                               .count = count,
                                               .hash_a = GpuProf::SUB_COUNTERS}};
        engine.RecordConditions(cmd, prefetch_inputs, first_slot);
    }
    condition_slot = prefetch_batch.front().slot;
    prefetch_batch.front().used = true;
    render_state = RenderState::Conditional;
    if (!ahead) {
        return;
    }
    for (const ConditionPrefetch::Entry& c : prefetch_batch) {
        condition_prefetch.Add(c);
    }
}

bool Recorder::ResolveReportPairQuietly(u64 address, Pool*& pool_a, u64& offset_a, Pool*& pool_b,
                                        u64& offset_b) {
    const auto resolve = [&](u64 at, Pool*& pool, u64& offset) {
        if (!impl.ResolveBuffer(at, sizeof(u64), pool, offset)) {
            return false;
        }
        impl.EnsureBacking(*pool);
        if (pool->backing == Pool::Backing::None) {
            return false;
        }
        impl.NoteUse(*pool, flight.seq);
        if (draw.HasShadows()) {
            draw.FlushShadowsOverlapping(*pool, offset, sizeof(u64));
        }
        return true;
    };
    return resolve(address, pool_a, offset_a) && resolve(address + 16, pool_b, offset_b);
}

void Recorder::EvaluateConditionOnCpu(Pool& pool_a, u64 offset_a, Pool& pool_b, u64 offset_b,
                                      u32 mode) {
    ResolveCounterBatchIfOverlapping(pool_a, offset_a, sizeof(u64));
    ResolveCounterBatchIfOverlapping(pool_b, offset_b, sizeof(u64));
    auto readback = std::make_shared<vk::Buffer>(impl.CreateHostBuffer(
        2 * sizeof(u64), VK_BUFFER_USAGE_TRANSFER_DST_BIT, MemoryUsage::Download));
    flight.keepalive.push_back(readback);
    MemoryBarrier();
    const VkBufferCopy copy_a{.srcOffset = offset_a, .dstOffset = 0, .size = sizeof(u64)};
    const VkBufferCopy copy_b{.srcOffset = offset_b, .dstOffset = sizeof(u64), .size = sizeof(u64)};
    Cmd().CopyBuffer(pool_a.Handle(), **readback, copy_a);
    Cmd().CopyBuffer(pool_b.Handle(), **readback, copy_b);
    host_barrier_needed = true;
    FlushAndWait();
    readback->Invalidate();
    u64 values[2]{};
    std::memcpy(values, readback->Mapped().data(), sizeof(values));
    const bool equal = values[0] == values[1];
    const bool render = mode == ConditionMode::RenderIfNotEqual ? !equal : equal;
    CounterEngineStats& stats = impl.counters_engine->Stats();
    stats.conditions_cpu.fetch_add(1, std::memory_order_relaxed);
    if (stats.conditions_cpu.load(std::memory_order_relaxed) <= 64) {
        LOG_INFO(Render_Vulkan, "[nvn] render condition #{}: {} counters {:#x} / {:#x} -> {}",
                 stats.conditions_cpu.load(std::memory_order_relaxed),
                 mode == ConditionMode::RenderIfNotEqual ? "render if not equal"
                                                         : "render if equal",
                 values[0], values[1], render ? "render" : "skip");
    }
    if (!render) {
        stats.conditions_false.fetch_add(1, std::memory_order_relaxed);
    }
    render_state = render ? RenderState::Enabled : RenderState::Disabled;
}

void Recorder::LogOp(VC::Op op, const void* payload, size_t payload_size) {
    const u64 frame = impl.presents_recorded + 1;
    const auto line = [&](const std::string& text) {
        LOG_INFO(Render_Vulkan, "[nvn] op f{} #{} {}", frame, ++op_log_count, text);
    };
    switch (op) {
    case VC::Op::ClearBuffer:
        if (payload_size >= sizeof(VC::ClearBufferPayload)) {
            const auto* p = static_cast<const VC::ClearBufferPayload*>(payload);
            line(fmt::format("ClearBuffer {:#x}+{:#x} value {:#x}", p->address, p->size, p->value));
        }
        break;
    case VC::Op::CopyBufferToBuffer:
        if (payload_size >= sizeof(VC::CopyBufferToBufferPayload)) {
            const auto* p = static_cast<const VC::CopyBufferToBufferPayload*>(payload);
            line(fmt::format("CopyBufferToBuffer {:#x} -> {:#x} +{:#x}", p->src, p->dst, p->size));
        }
        break;
    case VC::Op::UpdateUniformBuffer:
        if (payload_size >= sizeof(VC::UpdateUniformBufferPayload)) {
            const auto* p = static_cast<const VC::UpdateUniformBufferPayload*>(payload);
            u32 words[5]{};
            std::memcpy(
                words, p + 1,
                (std::min)(sizeof(words), payload_size - sizeof(VC::UpdateUniformBufferPayload)));
            line(fmt::format(
                "UpdateUniformBuffer {:#x}+{:#x} first words {:#x} {:#x} {:#x} {:#x} {:#x}",
                p->address, p->size, words[0], words[1], words[2], words[3], words[4]));
        }
        break;
    case VC::Op::Dispatch:
        if (payload_size >= sizeof(VC::DispatchPayload)) {
            const auto* p = static_cast<const VC::DispatchPayload*>(payload);
            line(fmt::format("Dispatch {}x{}x{} indirect {:#x}", p->x, p->y, p->z, p->indirect));
        }
        break;
    case VC::Op::EvaluateDlss:
        if (payload_size >= sizeof(VC::EvaluateDlssPayload)) {
            const auto* p = static_cast<const VC::EvaluateDlssPayload*>(payload);
            line(fmt::format("EvaluateDlss {}x{} -> {}x{} flags {:#x} reset {}", p->input_width,
                             p->input_height, p->output_width, p->output_height, p->flags,
                             p->history_reset));
        }
        break;
    case VC::Op::ReportValue:
        if (payload_size >= sizeof(VC::ReportValuePayload)) {
            const auto* p = static_cast<const VC::ReportValuePayload*>(payload);
            line(fmt::format("ReportValue {:#x} = {:#x}", p->address, p->value));
        }
        break;
    case VC::Op::Barrier:
        if (payload_size >= sizeof(VC::BarrierPayload)) {
            line(fmt::format("Barrier bits {:#x}",
                             static_cast<const VC::BarrierPayload*>(payload)->bits));
        }
        break;
    case VC::Op::SetRenderTargets:
        if (payload_size >= sizeof(VC::SetRenderTargetsPayload)) {
            const auto* p = static_cast<const VC::SetRenderTargetsPayload*>(payload);
            line(fmt::format("SetRenderTargets colors {} depth {}", p->color_count, p->has_depth));
        }
        break;
    case VC::Op::ClearTexture:
        line("ClearTexture");
        break;
    case VC::Op::CopyBufferToTexture:
        line("CopyBufferToTexture");
        break;
    case VC::Op::CopyTextureToBuffer:
        line("CopyTextureToBuffer");
        break;
    case VC::Op::CopyTextureToTexture:
        line("CopyTextureToTexture");
        break;
    case VC::Op::ClearColor:
        line("ClearColor");
        break;
    case VC::Op::ClearDepthStencil:
        line("ClearDepthStencil");
        break;
    case VC::Op::Draw:
    case VC::Op::DrawIndexed:
        line(op == VC::Op::Draw ? "Draw" : "DrawIndexed");
        break;
    case VC::Op::ReportCounter:
        if (payload_size >= sizeof(VC::ReportCounterPayload)) {
            const auto* p = static_cast<const VC::ReportCounterPayload*>(payload);
            line(fmt::format("ReportCounter type {} -> {:#x}", p->counter_type, p->address));
        }
        break;
    case VC::Op::ResetCounter:
        if (payload_size >= sizeof(VC::ResetCounterPayload)) {
            line(fmt::format("ResetCounter type {}",
                             static_cast<const VC::ResetCounterPayload*>(payload)->counter_type));
        }
        break;
    case VC::Op::SetRenderCondition:
        if (payload_size >= sizeof(VC::SetRenderConditionPayload)) {
            const auto* p = static_cast<const VC::SetRenderConditionPayload*>(payload);
            line(fmt::format("SetRenderCondition kind {} mode {} at {:#x}", p->kind, p->mode,
                             p->address));
        }
        break;
    default:
        break;
    }
}

void Recorder::WatchSnapshot(std::string tag, u64 peek_address, u32 size_override) {
    const Debug::Config& config = Debug::Get();
    Pool* pool{};
    u64 offset{};
    const u64 address = config.watch_address == 1   ? draw.WatchHint()
                        : config.watch_address == 2 ? draw.WatchIndirectHint()
                        : config.watch_address == 3 || config.watch_address == 4
                            ? peek_address
                            : config.watch_address;
    const u32 size = size_override != 0          ? size_override
                     : config.watch_address == 3 ? config.peek_words * 4
                                                 : config.watch_size;
    if (address == 0 || !ResolvePoolRange(address, size, pool, offset, "Watch")) {
        return;
    }
    if (impl.watch_pool_logged != pool->serial) {
        impl.watch_pool_logged = pool->serial;
        LOG_INFO(Render_Vulkan,
                 "[nvn] watch address {:#x}: pool {:#x} (+{:#x} bytes) flags {:#x} backing {} {}",
                 address, pool->address, pool->size, pool->flags, static_cast<int>(pool->backing),
                 pool->chunk ? "in a chunk" : "own buffer");
    }
    UploadRange(*pool, offset, size);
    FlushPending();
    InFlight::Watch entry;
    entry.size = size;
    entry.tag = std::move(tag);
    entry.buffer =
        impl.CreateHostBuffer(size, VK_BUFFER_USAGE_TRANSFER_DST_BIT, MemoryUsage::Download);
    const VkBufferCopy region{.srcOffset = offset, .dstOffset = 0, .size = size};
    Cmd().CopyBuffer(pool->Handle(), *entry.buffer, region);
    MarkWritten(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
    host_barrier_needed = true;
    flight.watches.push_back(std::move(entry));
}

namespace {

std::optional<Common::FrameStats::Cause> ReplayCauseOf(VC::Op op) {
    using Common::FrameStats::Cause;
    switch (op) {
    case VC::Op::Draw:
    case VC::Op::DrawIndexed:
    case VC::Op::DrawTexture:
    case VC::Op::DrawTransformFeedback:
    case VC::Op::DrawMeshTasks:
        return Cause::ReplayDraw;
    case VC::Op::Dispatch:
    case VC::Op::EvaluateDlss:
        return Cause::ReplayDispatch;
    case VC::Op::ClearTexture:
    case VC::Op::ClearBuffer:
    case VC::Op::CopyBufferToBuffer:
    case VC::Op::CopyBufferToTexture:
    case VC::Op::CopyTextureToBuffer:
    case VC::Op::CopyTextureToTexture:
        return Cause::ReplayCopy;
    case VC::Op::FenceSync:
    case VC::Op::SignalEvent:
    case VC::Op::WaitSync:
    case VC::Op::WaitEvent:
    case VC::Op::Barrier:
    case VC::Op::ReportValue:
    case VC::Op::ReportCounter:
    case VC::Op::ResetCounter:
    case VC::Op::SetRenderCondition:
        return Cause::ReplaySync;
    default:
        return std::nullopt;
    }
}

}

bool Recorder::RecordList(std::span<const u64> list, size_t start, size_t& stop, bool& release) {
    const bool resuming = std::exchange(resumed_wait, false);
    if (resuming) {
        piece_start = std::chrono::steady_clock::now();
    }
    current_list = list;
    condition_lookahead.Reset(list);
    impl.ApplyLiveSwitches();
    const auto& debug = Debug::Get();
    const bool log_ops = debug.op_log && Debug::FrameSelected(impl.presents_recorded + 1);
    const u64 watch = debug.watch_address;
    size_t index = start;
    while (index < list.size()) {
        if (++ops_since_check >= 32) {
            ops_since_check = 0;
            next_record = index;
            MaybeSubmitEarly();
        }
        const auto* header = reinterpret_cast<const VC::RecordHeader*>(&list[index]);
        const size_t words = header->size / sizeof(u64);
        if (header->size < sizeof(VC::RecordHeader) || header->size % 8 != 0 ||
            index + words > list.size()) {
            Failed("record", fmt::format("malformed record (op {}, size {}) at word {}", header->op,
                                         header->size, index));
            return true;
        }
        ++records_replayed;
        const auto op = static_cast<VC::Op>(header->op);
        const void* payload = header + 1;
        const size_t payload_size = header->size - sizeof(VC::RecordHeader);
        std::optional<Common::FrameStats::Scope> op_timing;
        if (const auto cause = ReplayCauseOf(op)) {
            op_timing.emplace(*cause);
        }
        if (flight.gpu_prof) {
            flight.gpu_prof->MarkOp(Cmd(), header->op, draw.PassOpen());
        }
        const auto require = [&](size_t size) {
            if (payload_size < size) {
                Failed("record", fmt::format("op {} payload is {} bytes, expected {}", header->op,
                                             payload_size, size));
                return false;
            }
            return true;
        };
        if (log_ops && !(resuming && index == start)) {
            LogOp(op, payload, payload_size);
        }
        if (!DrawContext::OpKeepsPass(op) && !CounterOpKeepsPass(op, payload, payload_size)) {
            switch (op) {
            case VC::Op::Dispatch:
                EndDrawPass(BreakCause::Dispatch);
                break;
            case VC::Op::ReportValue:
                EndDrawPass(BreakCause::ReportValue);
                break;
            case VC::Op::ReportCounter:
                EndDrawPass(BreakCause::ReportCounter);
                break;
            case VC::Op::ResetCounter:
                EndDrawPass(BreakCause::ResetCounter);
                break;
            default:
                EndDrawPass(BreakCause::OtherOp);
                break;
            }
        }
        if (watch == 3) {
            if (const u64 peek = draw.TakePeekAddress(); peek != 0) {
                WatchSnapshot(fmt::format("f{} peek {:#x} after op #{}", impl.presents_recorded + 1,
                                          peek, op_log_count),
                              peek);
                if (const u64 chase = std::exchange(draw.peek_chase_address, 0); chase != 0) {
                    WatchSnapshot(fmt::format("f{} chase {:#x} after op #{}",
                                              impl.presents_recorded + 1, chase, op_log_count),
                                  chase, debug.chase_words * 4);
                }
            }
        } else if (watch == 4) {
            if (log_ops && op == VC::Op::Dispatch && payload_size >= sizeof(VC::DispatchPayload)) {
                const auto* p = static_cast<const VC::DispatchPayload*>(payload);
                if (p->indirect != 0) {
                    WatchSnapshot(fmt::format("f{} disp {:#x} op #{}", impl.presents_recorded + 1,
                                              p->indirect, op_log_count),
                                  p->indirect);
                }
            }
        } else if (watch != 0 && log_ops &&
                   (op == VC::Op::Dispatch || op == VC::Op::Barrier ||
                    op == VC::Op::SetRenderTargets)) {
            WatchSnapshot(
                fmt::format("f{} before op #{}", impl.presents_recorded + 1, op_log_count));
        }
        next_record = index + words;
        if (static_cast<u16>(op) >= static_cast<u16>(VC::Op::SetRenderTargets) &&
            draw.Handle(header)) {
            if (ReplayCauseOf(op) == Common::FrameStats::Cause::ReplayDraw) {
                impl.stats.draw_records.fetch_add(1, std::memory_order_relaxed);
            }
            index += words;
            continue;
        }
        switch (op) {
        case VC::Op::End:
            return true;
        case VC::Op::CallList:
            break;
        case VC::Op::ClearTexture:
            if (require(sizeof(VC::ClearTexturePayload))) {
                if ((header->flags & 0xF) != 0xF) {
                    Unsupported("ClearTexture", "channel write mask is not applied; clearing all "
                                                "channels");
                }
                const auto& clear = *static_cast<const VC::ClearTexturePayload*>(payload);
                const GpuProf::Scope prof{
                    flight.gpu_prof.get(), Cmd(),
                    flight.gpu_prof ? ProfTexture(GpuProf::Kind::Clear, clear.texture.serial)
                                    : GpuProf::Tag{}};
                ClearTexture(clear);
            }
            break;
        case VC::Op::ClearBuffer:
            if (require(sizeof(VC::ClearBufferPayload))) {
                const auto& clear = *static_cast<const VC::ClearBufferPayload*>(payload);
                const GpuProf::Scope prof{flight.gpu_prof.get(), Cmd(),
                                          GpuProf::Tag{.kind = GpuProf::Kind::Clear,
                                                       .count = static_cast<u32>(clear.size)}};
                ClearBuffer(clear);
            }
            break;
        case VC::Op::CopyBufferToBuffer:
            if (require(sizeof(VC::CopyBufferToBufferPayload))) {
                const auto& copy = *static_cast<const VC::CopyBufferToBufferPayload*>(payload);
                const GpuProf::Scope prof{flight.gpu_prof.get(), Cmd(),
                                          GpuProf::Tag{.kind = GpuProf::Kind::Copy,
                                                       .count = static_cast<u32>(copy.size)}};
                CopyBufferToBuffer(copy);
            }
            break;
        case VC::Op::CopyBufferToTexture:
            if (require(sizeof(VC::CopyBufferTexturePayload))) {
                const auto& copy = *static_cast<const VC::CopyBufferTexturePayload*>(payload);
                const GpuProf::Scope prof{
                    flight.gpu_prof.get(), Cmd(),
                    flight.gpu_prof ? ProfTexture(GpuProf::Kind::Copy, copy.texture.serial)
                                    : GpuProf::Tag{}};
                CopyBufferToTexture(copy);
            }
            break;
        case VC::Op::CopyTextureToBuffer:
            if (require(sizeof(VC::CopyBufferTexturePayload))) {
                const auto& copy = *static_cast<const VC::CopyBufferTexturePayload*>(payload);
                const GpuProf::Scope prof{
                    flight.gpu_prof.get(), Cmd(),
                    flight.gpu_prof ? ProfTexture(GpuProf::Kind::Copy, copy.texture.serial)
                                    : GpuProf::Tag{}};
                CopyTextureToBuffer(copy);
            }
            break;
        case VC::Op::CopyTextureToTexture:
            if (require(sizeof(VC::CopyTextureToTexturePayload))) {
                const auto& copy = *static_cast<const VC::CopyTextureToTexturePayload*>(payload);
                const GpuProf::Scope prof{flight.gpu_prof.get(), Cmd(),
                                          flight.gpu_prof
                                              ? ProfTexture(GpuProf::Kind::Copy, copy.dst.serial)
                                              : GpuProf::Tag{}};
                CopyTextureToTexture(copy);
            }
            break;
        case VC::Op::FenceSync:
            if (require(sizeof(VC::FenceSyncPayload))) {
                FenceSync(*static_cast<const VC::FenceSyncPayload*>(payload));
            }
            break;
        case VC::Op::SignalEvent:
            if (require(sizeof(VC::SignalEventPayload))) {
                SignalEvent(*static_cast<const VC::SignalEventPayload*>(payload));
            }
            break;
        case VC::Op::WaitEvent:
            ClearPrefetchedConditions(false);
            if (require(sizeof(VC::WaitEventPayload))) {
                const auto& wait = *static_cast<const VC::WaitEventPayload*>(payload);
                if (!WaitEvent(wait, release)) {
                    stop = index;
                    --records_replayed;
                    resumed_wait = true;
                    return false;
                }
                draw.OnEventWaitPassed(wait.event_address);
            }
            break;
        case VC::Op::WaitSync:
            ClearPrefetchedConditions(false);
            if (require(sizeof(VC::WaitSyncPayload))) {
                WaitSync(*static_cast<const VC::WaitSyncPayload*>(payload));
            }
            break;
        case VC::Op::ReportValue:
            if (require(sizeof(VC::ReportValuePayload))) {
                ReportValue(*static_cast<const VC::ReportValuePayload*>(payload));
            }
            break;
        case VC::Op::ReportCounter:
            if (require(sizeof(VC::ReportCounterPayload))) {
                ReportCounter(*static_cast<const VC::ReportCounterPayload*>(payload));
            }
            break;
        case VC::Op::ResetCounter:
            if (require(sizeof(VC::ResetCounterPayload))) {
                ResetCounter(*static_cast<const VC::ResetCounterPayload*>(payload));
            }
            break;
        case VC::Op::SetRenderCondition:
            if (require(sizeof(VC::SetRenderConditionPayload))) {
                SetRenderCondition(*static_cast<const VC::SetRenderConditionPayload*>(payload));
            }
            break;
        default:
            Unsupported(fmt::format("op {}", header->op), "draw-path ops are not replayed yet");
            break;
        }
        index += words;
    }
    return true;
}

namespace {

VkFormat UnormOfSrgb(VkFormat format) {
    switch (format) {
    case VK_FORMAT_R8G8B8A8_SRGB:
        return VK_FORMAT_R8G8B8A8_UNORM;
    case VK_FORMAT_B8G8R8A8_SRGB:
        return VK_FORMAT_B8G8R8A8_UNORM;
    case VK_FORMAT_A8B8G8R8_SRGB_PACK32:
        return VK_FORMAT_A8B8G8R8_UNORM_PACK32;
    default:
        return format;
    }
}

Common::Hdr::Encoding PresentEncoding(VkFormat texture_format) {
    static_cast<void>(texture_format);
    return Common::Hdr::Encoding::Srgb;
}

}

void Recorder::RecordDebugRawPresent(InFlight::Capture& capture, Storage& s, const Storage& guest,
                                     const PixelRect& crop) {
    using namespace VideoCore::Surface;
    DebugCaptureRaw& raw = capture.debug_raw;
    raw.width = crop.width;
    raw.height = crop.height;
    raw.crop = crop;
    raw.rescaled = &s != &guest;
    if (const auto it = impl.pools.find(guest.pool_serial); it != impl.pools.end() && it->second) {
        raw.gpu_addr = it->second->address + guest.pool_offset;
    }
    const HostFormat& host = s.host;
    raw.format = host.pixel_format;
    if (host.needs_transcode || host.bc_standin || host.depth || host.stencil ||
        DefaultBlockWidth(host.pixel_format) != 1 || DefaultBlockHeight(host.pixel_format) != 1) {
        raw.skipped = "format";
        return;
    }
    const VkFormat guest_format =
        MaxwellToVK::SurfaceFormat(impl.device, FormatType::Optimal, true, host.pixel_format).format;
    if (UnormOfSrgb(guest_format) != UnormOfSrgb(host.format)) {
        raw.skipped = "host_format";
        return;
    }
    const size_t bytes =
        static_cast<size_t>(crop.width) * crop.height * BytesPerBlock(host.pixel_format);
    if (bytes == 0) {
        raw.skipped = "empty";
        return;
    }
    if (bytes > impl.debug_writer->Limits().max_bytes) {
        raw.skipped = "size";
        return;
    }
    capture.debug_raw_buffer =
        impl.CreateHostBuffer(bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, MemoryUsage::Download);
    PrepareImages({{&s, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL}});
    const VkBufferImageCopy region{
        .bufferOffset = 0,
        .bufferRowLength = 0,
        .bufferImageHeight = 0,
        .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
        .imageOffset = {static_cast<s32>(crop.x), static_cast<s32>(crop.y), 0},
        .imageExtent = {crop.width, crop.height, 1},
    };
    Cmd().CopyImageToBuffer(*s.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                            *capture.debug_raw_buffer, region);
    host_barrier_needed = true;
}

VkImage Recorder::RawPresentCopy(Storage& s, VkFormat raw_format, bool sampled) {
    Context::Impl::PresentScratch& scratch = impl.present_scratch;
    if (!scratch.image || scratch.format != raw_format || scratch.width != s.extent.width ||
        scratch.height != s.extent.height) {
        if (scratch.image) {
            auto old_image = std::make_shared<vk::Image>(std::move(scratch.image));
            auto old_view = std::make_shared<vk::ImageView>(std::move(scratch.view));
            impl.retired.push_back({flight.seq, [old_image, old_view]() mutable {
                                        *old_view = vk::ImageView{};
                                        *old_image = vk::Image{};
                                    }});
        }
        scratch.image = impl.allocator->CreateImage({
            .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .imageType = VK_IMAGE_TYPE_2D,
            .format = raw_format,
            .extent = {s.extent.width, s.extent.height, 1},
            .mipLevels = 1,
            .arrayLayers = 1,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .tiling = VK_IMAGE_TILING_OPTIMAL,
            .usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                     VK_IMAGE_USAGE_SAMPLED_BIT,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
            .queueFamilyIndexCount = 0,
            .pQueueFamilyIndices = nullptr,
            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        });
        scratch.view = impl.device.GetLogical().CreateImageView({
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .image = *scratch.image,
            .viewType = VK_IMAGE_VIEW_TYPE_2D,
            .format = raw_format,
            .components = {VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY,
                           VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY},
            .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
        });
        scratch.format = raw_format;
        scratch.width = s.extent.width;
        scratch.height = s.extent.height;
    }
    const VkImageSubresourceRange range{
        .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
        .baseMipLevel = 0,
        .levelCount = 1,
        .baseArrayLayer = 0,
        .layerCount = 1,
    };
    VkImageMemoryBarrier barrier{
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .pNext = nullptr,
        .srcAccessMask = ALL_ACCESS,
        .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = *scratch.image,
        .subresourceRange = range,
    };
    Cmd().PipelineBarrier(ALL_STAGES, ALL_STAGES, 0, barrier);
    const VkImageCopy copy{
        .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
        .srcOffset = {0, 0, 0},
        .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
        .dstOffset = {0, 0, 0},
        .extent = {s.extent.width, s.extent.height, 1},
    };
    Cmd().CopyImage(*s.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, *scratch.image,
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, copy);
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = sampled ? (VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT)
                                    : VK_ACCESS_TRANSFER_READ_BIT;
    barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    barrier.newLayout = sampled ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    Cmd().PipelineBarrier(ALL_STAGES, ALL_STAGES, 0, barrier);
    return *scratch.image;
}

bool Recorder::RecordWindowFilter(Texture& texture, VkFormat source_format, const Frame& frame,
                                  const PixelRect& crop, const PixelRect& picture,
                                  Settings::ScalingFilter filter, WindowKernel kernel,
                                  bool flip_y) {
    Storage& source = *texture.storage;
    using Settings::ScalingFilter;
    const bool native_size = crop.width == picture.width && crop.height == picture.height;
    if ((filter == ScalingFilter::ScaleForce && native_size && source_format == source.host.format) ||
        filter == ScalingFilter::NearestNeighbor || filter == ScalingFilter::Bilinear ||
        !frame.framebuffer || source.type != VK_IMAGE_TYPE_2D ||
        !impl.device.IsFormatSupported(source_format,
                                       VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT,
                                       FormatType::Optimal)) {
        return false;
    }
    Context::Impl::WindowFilter* const cached =
        PrepareWindowFilter(frame, picture, filter, kernel, source_format);
    if (cached == nullptr) {
        return false;
    }
    if (source.pending_unrestricted_formats || !source.FormatListAllows(source_format)) {
        if (!UpgradeImageCaps(source, false, true)) {
            return false;
        }
    }
    const VkImageView source_view =
        impl.draw_resources->GetView(texture, {
                                                  .format = source_format,
                                                  .type = VK_IMAGE_VIEW_TYPE_2D,
                                                  .aspect = VK_IMAGE_ASPECT_COLOR_BIT,
                                                  .levels = 1,
                                                  .layers = 1,
                                              });
    if (source_view == VK_NULL_HANDLE) {
        return false;
    }
    const bool saved = track_writes;
    track_writes = false;
    PrepareImages({{&source, VK_IMAGE_LAYOUT_GENERAL}});
    track_writes = saved;
    DrawWindowFilter(*cached, frame, *source.image, source_view,
                     {source.extent.width, source.extent.height}, crop, picture, flip_y);
    return true;
}

Context::Impl::WindowFilter* Recorder::PrepareWindowFilter(const Frame& frame,
                                                           const PixelRect& picture,
                                                           Settings::ScalingFilter filter,
                                                           WindowKernel kernel,
                                                           VkFormat source_format) {
    using Settings::ScalingFilter;
    const bool spatial = filter == ScalingFilter::Fsr || filter == ScalingFilter::Fsr3 ||
                         filter == ScalingFilter::Sgsr || filter == ScalingFilter::SgsrEdge;
    const VkExtent2D extent = spatial ? VkExtent2D{picture.width, picture.height} : VkExtent2D{};
    auto& cached = kernel == WindowKernel::AlignedArea        ? impl.aligned_area_filter
                   : kernel == WindowKernel::BicubicReduction ? impl.bicubic_reduction_filter
                   : filter == ScalingFilter::Area            ? impl.area_filter
                                                              : impl.window_filter;
    if (cached.setting != filter || cached.format != frame.format ||
        cached.extent.width != extent.width || cached.extent.height != extent.height) {
        cached = {.setting = filter, .format = frame.format, .extent = extent};
    }
    if (cached.failed) {
        return nullptr;
    }
    try {
        if (!cached.pass) {
            const bool push = impl.device.IsKhrPushDescriptorSupported();
            cached.pass = kernel == WindowKernel::AlignedArea
                              ? MakeAlignedArea(impl.device, frame.format, push)
                          : kernel == WindowKernel::BicubicReduction
                              ? MakeBicubicReduction(impl.device, frame.format, push)
                              : MakeWindowAdaptPass(impl.device, frame.format,
                                                    spatial ? ScalingFilter::Bilinear : filter,
                                                    push);
            if (filter == ScalingFilter::Fsr) {
                cached.fsr = std::make_shared<FSR>(impl.device, *impl.allocator, 1, extent);
            } else if (filter == ScalingFilter::Fsr3) {
                cached.fsr3 = std::make_shared<FSR3>(impl.device, *impl.allocator, 1, extent);
            } else if (filter == ScalingFilter::Sgsr || filter == ScalingFilter::SgsrEdge) {
                cached.sgsr = std::make_shared<SGSR>(impl.device, *impl.allocator, 1, extent,
                                                     filter == ScalingFilter::SgsrEdge);
            }
            LOG_INFO(Render_Vulkan,
                     "[nvn] window filter {} kernel {} active (source format {}, frame format {})",
                     static_cast<u32>(filter), static_cast<u32>(kernel),
                     static_cast<u32>(source_format),
                     static_cast<u32>(frame.format));
        }
    } catch (const vk::Exception& exception) {
        cached.failed = true;
        LOG_WARNING(Render_Vulkan, "[nvn] window filter {} unavailable: {}",
                    static_cast<u32>(filter), exception.what());
        return nullptr;
    }
    return &cached;
}

void Recorder::DrawWindowFilter(Context::Impl::WindowFilter& cached, const Frame& frame,
                                VkImage image, VkImageView view, VkExtent2D extent,
                                const PixelRect& crop, const PixelRect& picture, bool flip_y) {
    auto uv = NormalizePresentCrop(crop, extent.width, extent.height);
    const auto upscale = [&](auto& pass) {
        if (pass) {
            view = pass->Record(impl.device, Cmd(), 0, image, view, extent, uv);
            flight.keepalive.push_back(pass);
            flight.keepalive.push_back(pass->TakeRecordResources());
            uv = {0.0f, 0.0f, 1.0f, 1.0f};
        }
    };
    upscale(cached.fsr);
    upscale(cached.fsr3);
    upscale(cached.sgsr);
    if (flip_y) {
        std::swap(uv.top, uv.bottom);
    }
    auto descriptors = cached.pass->RecordTexture(
        Cmd(), frame, view, uv,
        {picture.x, picture.y, picture.x + picture.width, picture.y + picture.height});
    if (descriptors) {
        flight.keepalive.push_back(std::move(descriptors));
    }
    flight.keepalive.push_back(cached.pass);
}

std::optional<PresentPicture> Recorder::RecordPresentChain(
    Storage& s, const PresentSettingsView& settings, VkFormat texture_format, const Frame& frame,
    const PixelRect& crop, const PixelRect& picture, Settings::ScalingFilter filter,
    WindowKernel kernel, bool flip_y) {
    using Settings::ScalingFilter;
    PresentPassRequest request{
        .texture_format = texture_format,
        .raw_format = UnormOfSrgb(texture_format),
        .srgb_frame = UnormOfSrgb(frame.format) != frame.format,
        .width = crop.width,
        .height = crop.height,
        .flip_y = flip_y,
        .anti_aliasing = settings.anti_aliasing,
        .post_generation = RequestedPostGeneration(),
    };
    if (!request.WantsPasses()) {
        if (impl.present_chain && !impl.present_chain->IsBuilding()) {
            impl.present_chain.reset();
        }
        return std::nullopt;
    }
    if (!frame.framebuffer || s.type != VK_IMAGE_TYPE_2D) {
        return std::nullopt;
    }
    if (!impl.present_chain) {
        impl.present_chain = std::make_unique<PresentChain>(impl.device, *impl.allocator);
    }
    if (!impl.present_chain->Prepare(request)) {
        return std::nullopt;
    }
    const bool native_size = crop.width == picture.width && crop.height == picture.height;
    const ScalingFilter pass_filter =
        filter == ScalingFilter::ScaleForce && native_size ? ScalingFilter::Bilinear : filter;
    Context::Impl::WindowFilter* const cached =
        PrepareWindowFilter(frame, picture, pass_filter, kernel, request.raw_format);
    if (cached == nullptr) {
        return std::nullopt;
    }
    const bool saved = track_writes;
    track_writes = false;
    PrepareImages({{&s, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL}});
    track_writes = saved;
    const PresentPicture result =
        impl.present_chain->Record(Cmd(), *s.image, crop.x, crop.y, flight.keepalive);
    DrawWindowFilter(*cached, frame, result.image, result.view, {result.width, result.height},
                     {0, 0, result.width, result.height}, picture, result.flip_y);
    return result;
}

void Recorder::WarnUnsupportedPresentPasses(PresentSettingsView settings, bool applied_filter,
                                            bool applied_passes) {
    if (applied_filter) {
        settings.scaling_filter = Settings::ScalingFilter::Bilinear;
    }
    if (applied_passes || (impl.present_chain && impl.present_chain->IsBuilding())) {
        settings.anti_aliasing = Settings::AntiAliasing::None;
        settings.post_shader_active = false;
    }
    if (PresentNeedsPasses(settings) && impl.logged_messages.insert("present-passes").second) {
        LOG_WARNING(Render_Vulkan, "[nvn] the presentation passes (window filter, anti-aliasing, "
                                   "post-processing) requested here could not be applied on NVN");
    }
}

void Recorder::GenerateFrames(size_t count, const PresentRecording& recording, const Frame& frame,
                              std::vector<Frame*>& generated) {
    for (size_t generation = 0; generation < count; ++generation) {
        Frame* const extra = impl.present_target->TryAcquireFrame();
        if (extra == nullptr) {
            break;
        }
        if (extra->width != frame.width || extra->height != frame.height ||
            extra->format != frame.format || !extra->storage_view) {
            impl.present_target->ReleaseFrame(extra);
            break;
        }
        generated.push_back(extra);
        extra->source_encoding = frame.source_encoding;
        extra->is_generated = true;
        extra->generation_index = static_cast<u32>(generation);
        extra->generation_count = static_cast<u32>(count);
        impl.present_frame_gen->GenerateInto(impl.device, recording, *extra, generation);
    }
}

GpuProf::Tag Recorder::ProfStorage(GpuProf::Kind kind, const Storage& s, u64 sub) {
    return GpuProf::Tag{.kind = kind,
                        .hash_a = sub,
                        .format = static_cast<s32>(s.host.format),
                        .width = s.extent.width,
                        .height = s.extent.height};
}

GpuProf::Tag Recorder::ProfTexture(GpuProf::Kind kind, u64 serial, u32 count) const {
    GpuProf::Tag tag{.kind = kind, .count = count};
    if (const auto it = impl.textures.find(serial);
        it != impl.textures.end() && it->second->storage) {
        tag = ProfStorage(kind, *it->second->storage);
        tag.count = count;
    }
    return tag;
}

bool Recorder::RecordPresent(Texture& texture, Frame& frame, std::vector<Frame*>& generated,
                             const VideoCommon::Nvn::PresentCrop& window_crop,
                             u32 window_origin) {
    VideoCommon::NvnDrawProbe::OnPresent();
    impl.NoteDebugCapturePresent();
    if (impl.vtxcov_diag) {
        impl.VtxCovOnPresent();
    }
    Storage& guest = *texture.storage;
    const bool own_upscaled = impl.ndsr_upscaled_since_present;
    const auto own_stage = impl.upscaled_stage;
    impl.ndsr_upscaled_since_present = false;
    impl.dlss_upscaled_since_present = false;
    impl.game_dlss_outputs.clear();
    impl.upscaled_stage = VideoCore::GameFrameSize::Stage::Game;
    impl.compute_chain_count = 0;
    impl.compute_chain_next = 0;
    impl.pass_depth_of_color.clear();
    impl.camera_motion.OnPresent();
    GpuProf::Scope prof{flight.gpu_prof.get(), Cmd(),
                        flight.gpu_prof ? ProfStorage(GpuProf::Kind::Present, guest)
                                        : GpuProf::Tag{}};
    NoteTouched(texture.storage);
    const bool image_ready = EnsureContentsAs("Present", guest, false, true);
    Storage& s = image_ready ? PresentSource(guest) : guest;
    const Rescale::Factor present_scale = &s != &guest ? impl.RescaleFactor() : Rescale::Factor{};
    if (!image_ready || !s.image) {
        Unsupported("Present", "the source image could not be created");
        return false;
    }
    if (s.samples != VK_SAMPLE_COUNT_1_BIT || s.host.depth || s.host.stencil) {
        Unsupported("Present", "multisampled or depth/stencil source");
        return false;
    }
    if (!s.sparse && s.origin == StorageOrigin::None) {
        if (std::exchange(s.contents_valid, false)) {
            impl.NoteBindlessStorageChanged(s);
        }
        Unsupported("Present", "the source image has no contents");
        return false;
    }
    const Rescale::Factor setting = impl.RescaleFactor();
    VideoCore::GameFrameSize::Publish({
        .render_width = own_upscaled ? impl.upscaled_input_width : 0,
        .render_height = own_upscaled ? impl.upscaled_input_height : 0,
        .frame_width = own_upscaled ? impl.upscaled_output_width : texture.desc.width,
        .frame_height = own_upscaled ? impl.upscaled_output_height : texture.desc.height,
        .scale_percent = static_cast<u32>(setting.UpFactor() * 100.0f + 0.5f),
        .stage = own_upscaled ? own_stage : VideoCore::GameFrameSize::Stage::Game,
    });
    const VkImageMemoryBarrier frame_in{
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .pNext = nullptr,
        .srcAccessMask = 0,
        .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = *frame.image,
        .subresourceRange{
            .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
            .baseMipLevel = 0,
            .levelCount = 1,
            .baseArrayLayer = 0,
            .layerCount = 1,
        },
    };
    VkImage picture_source = VK_NULL_HANDLE;
    VkImageLayout picture_layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    const auto requested_filter = Settings::values.scaling_filter.GetValue();
    const VkFilter present_filter =
        requested_filter == Settings::ScalingFilter::NearestNeighbor
            ? VK_FILTER_NEAREST
            : VK_FILTER_LINEAR;
    const Layout::FramebufferLayout layout = impl.present_target->ScreenLayout();
    const bool flip_y = PresentFlipsY(window_origin);
    const PixelRect guest_crop =
        CropRectOf(window_crop.x, window_crop.y, window_crop.width, window_crop.height,
                   guest.extent.width, guest.extent.height);
    const PixelRect crop_rect =
        &s != &guest
            ? ScalePresentCrop(guest_crop, present_scale, s.extent.width, s.extent.height)
            : guest_crop;
    const PixelRect picture_rect =
        PresentRectOf(layout.screen, layout.width, layout.height, guest_crop.width,
                      guest_crop.height, frame.width, frame.height);
    bool through_passes = false;
    const VkFormat texture_format = texture.host.format;
    const VkFormat raw_format = UnormOfSrgb(texture_format);
    const VkFormat frame_format = frame.format;
    const bool raw_copy = raw_format != s.host.format && UnormOfSrgb(frame_format) == frame_format;
    const VkFormat filter_format =
        UnormOfSrgb(frame_format) == frame_format ? raw_format : texture_format;
    const auto filter_twin = &s != &guest ? impl.ScaledTextureOf(texture) : nullptr;
    Texture& filter_texture = filter_twin ? *filter_twin : texture;
    const Debug::Config& debug = Debug::Get();
    const auto window_filter =
        debug.area_minification
            ? WindowFilterFor(requested_filter, crop_rect.width, crop_rect.height,
                              picture_rect.width, picture_rect.height)
            : requested_filter;
    const WindowKernel kernel =
        WindowKernelFor(requested_filter, window_filter, crop_rect.width, crop_rect.height,
                        picture_rect.width, picture_rect.height);
    const bool area_blit =
        kernel == WindowKernel::AlignedArea && present_filter == VK_FILTER_LINEAR &&
        filter_format == s.host.format &&
        AreaBlitMatches(crop_rect.width, crop_rect.height, picture_rect.width, picture_rect.height) &&
        impl.device.IsFormatSupported(filter_format,
                                      VK_FORMAT_FEATURE_BLIT_SRC_BIT |
                                          VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT,
                                      FormatType::Optimal) &&
        impl.device.IsFormatSupported(frame_format, VK_FORMAT_FEATURE_BLIT_DST_BIT,
                                      FormatType::Optimal);
    const PresentSettingsView present_settings = CurrentPresentSettings();
    const auto processed =
        RecordPresentChain(s, present_settings, texture_format, frame, crop_rect, picture_rect,
                           window_filter, kernel, flip_y);
    if (processed) {
        through_passes = true;
        picture_source = processed->image;
        picture_layout = VK_IMAGE_LAYOUT_GENERAL;
        frame.source_encoding = PresentEncoding(texture_format);
    } else if (!area_blit && RecordWindowFilter(filter_texture, filter_format, frame, crop_rect,
                                                picture_rect, window_filter, kernel,
                                                flip_y)) {
        through_passes = true;
        picture_source = *s.image;
        picture_layout = VK_IMAGE_LAYOUT_GENERAL;
        frame.source_encoding = PresentEncoding(texture_format);
    }
    WarnUnsupportedPresentPasses(present_settings, through_passes || area_blit,
                                 processed.has_value());
    if (!through_passes) {
        frame.source_encoding = PresentEncoding(texture_format);
        PrepareImages({{&s, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL}}, std::span{&frame_in, 1});
        VkImage source = *s.image;
        if (raw_copy) {
            source = RawPresentCopy(s, raw_format);
        }
        const s32 blit_width = static_cast<s32>(picture_rect.width);
        const s32 blit_height = static_cast<s32>(picture_rect.height);
        const s32 blit_x = static_cast<s32>(picture_rect.x);
        const s32 blit_y = static_cast<s32>(picture_rect.y);
        if (blit_width != static_cast<s32>(frame.width) ||
            blit_height != static_cast<s32>(frame.height)) {
            const VkImageSubresourceRange range{
                .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                .baseMipLevel = 0,
                .levelCount = 1,
                .baseArrayLayer = 0,
                .layerCount = 1,
            };
            const f32 background[3]{
                static_cast<f32>(Settings::values.bg_red.GetValue()) / 255.0f,
                static_cast<f32>(Settings::values.bg_green.GetValue()) / 255.0f,
                static_cast<f32>(Settings::values.bg_blue.GetValue()) / 255.0f,
            };
            Cmd().ClearColorImage(
                *frame.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                VkClearColorValue{.float32 = {background[0], background[1], background[2], 1.0f}},
                range);
            const VkImageMemoryBarrier clear_done{
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                .pNext = nullptr,
                .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = *frame.image,
                .subresourceRange = range,
            };
            Cmd().PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                                  clear_done);
        }
        const VkImageBlit blit{
            .srcSubresource{
                .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                .mipLevel = 0,
                .baseArrayLayer = 0,
                .layerCount = 1,
            },
            .srcOffsets = {{static_cast<s32>(crop_rect.x),
                            static_cast<s32>(flip_y ? crop_rect.y + crop_rect.height : crop_rect.y),
                            0},
                           {static_cast<s32>(crop_rect.x + crop_rect.width),
                            static_cast<s32>(flip_y ? crop_rect.y : crop_rect.y + crop_rect.height),
                            1}},
            .dstSubresource{
                .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                .mipLevel = 0,
                .baseArrayLayer = 0,
                .layerCount = 1,
            },
            .dstOffsets = {{blit_x, blit_y, 0}, {blit_x + blit_width, blit_y + blit_height, 1}},
        };
        Cmd().BlitImage(source, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, *frame.image,
                        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, blit, present_filter);
        picture_source = source;
    }
    const VkImageMemoryBarrier frame_out{
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .pNext = nullptr,
        .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        .newLayout = VK_IMAGE_LAYOUT_GENERAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = *frame.image,
        .subresourceRange = frame_in.subresourceRange,
    };
    if (through_passes) {
        const VkMemoryBarrier passes_done{
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
        };
        Cmd().PipelineBarrier(VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                              vk::PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER, 0, passes_done);
    } else {
        Cmd().PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT,
                              vk::PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER, 0, frame_out);
    }
    const auto requested_upscaler = VideoCore::Upscaler::Effective();
    static Settings::Upscaler last_upscaler = static_cast<Settings::Upscaler>(~0u);
    if (requested_upscaler != last_upscaler) {
        LOG_INFO(Render_Vulkan, "[dlss] HLE present upscaler setting {}",
                 static_cast<u32>(requested_upscaler));
        last_upscaler = requested_upscaler;
    }
    if (requested_upscaler == Settings::Upscaler::Fsr && !own_upscaled) {
        const VkExtent2D extent{frame.width, frame.height};
        if (!impl.final_fsr || !impl.final_fsr_extent ||
            impl.final_fsr_extent->width != extent.width ||
            impl.final_fsr_extent->height != extent.height) {
            if (impl.final_fsr) {
                flight.keepalive.push_back(std::shared_ptr<FSR>(std::move(impl.final_fsr)));
            }
            impl.final_fsr = std::make_unique<FSR>(impl.device, *impl.allocator, 1, extent);
            impl.final_fsr_extent = extent;
        }
        const Common::Rectangle<f32> crop{0.0f, 0.0f, 1.0f, 1.0f};
        impl.final_fsr->Record(impl.device, Cmd(), 0, *frame.image, *frame.image_view, extent,
                               crop);
        segments.back().cmd.ForgetComputePipeline();
        const std::array fsr_barriers{
            VkImageMemoryBarrier{
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                .pNext = nullptr,
                .srcAccessMask = VK_ACCESS_SHADER_READ_BIT,
                .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
                .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = *frame.image,
                .subresourceRange = frame_out.subresourceRange,
            },
            VkImageMemoryBarrier{
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                .pNext = nullptr,
                .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
                .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = impl.final_fsr->ResultImage(0),
                .subresourceRange = frame_out.subresourceRange,
            },
        };
        Cmd().PipelineBarrier(VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                              0, {}, {}, fsr_barriers);
        const VkImageBlit fsr_blit{
            .srcSubresource{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
            .srcOffsets = {{0, 0, 0},
                           {static_cast<s32>(extent.width), static_cast<s32>(extent.height), 1}},
            .dstSubresource{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
            .dstOffsets = {{0, 0, 0},
                           {static_cast<s32>(extent.width), static_cast<s32>(extent.height), 1}},
        };
        Cmd().BlitImage(impl.final_fsr->ResultImage(0), VK_IMAGE_LAYOUT_GENERAL, *frame.image,
                        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, fsr_blit, VK_FILTER_LINEAR);
        const VkImageMemoryBarrier fsr_done{
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            .newLayout = VK_IMAGE_LAYOUT_GENERAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = *frame.image,
            .subresourceRange = frame_out.subresourceRange,
        };
        Cmd().PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT,
                              vk::PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER, 0, fsr_done);
        static Common::BootCounter final_fsr_evaluations;
        if (final_fsr_evaluations.Next() % 600 == 0) {
            LOG_INFO(Render_Vulkan, "[upscaler] final FSR evaluated {}x{}", extent.width,
                     extent.height);
        }
    }

    if (impl.present_frame_gen) {
        const PresentRecording recording{.cmdbuf = Cmd(), .keepalive = &flight.keepalive};
        const size_t generated_count = impl.present_frame_gen->Process(
            impl.device, *impl.allocator, frame, VkExtent2D{guest_crop.width, guest_crop.height},
            recording, (std::min)(impl.present_target->MaxExtraFrames(), MaxPresentSignals - 1));
        GenerateFrames(generated_count, recording, frame, generated);
        segments.back().cmd.ForgetComputePipeline();
    }

    struct CaptureSchedule {
        u64 every{120};
        u64 first{0};
        u64 last{~u64{0}};
        u64 skip_frames{0};
    };
    static const CaptureSchedule schedule = [] {
        CaptureSchedule result;
        if (const char* every = std::getenv("EDEN_NX2_FRAME_CAPTURE_EVERY"); every != nullptr) {
            result.every = (std::max)(u64{1}, static_cast<u64>(std::strtoull(every, nullptr, 10)));
        }
        if (const char* range = std::getenv("EDEN_NX2_FRAME_CAPTURE_RANGE"); range != nullptr) {
            char* end = nullptr;
            result.first = std::strtoull(range, &end, 10);
            if (end != nullptr && *end == '-') {
                result.last = std::strtoull(end + 1, nullptr, 10);
            }
        }
        if (const char* skips = std::getenv("EDEN_NX2_FRAME_CAPTURE_SKIPS"); skips != nullptr) {
            result.skip_frames = std::strtoull(skips, nullptr, 10);
        }
        return result;
    }();
    const u64 present_index = ++impl.presents_recorded;
    std::erase_if(impl.game_fsr3, [present_index](const auto& entry) {
        return Fsr3Gpu::IsIdle(entry.second.last_present, present_index);
    });
    if (impl.costsplit) {
        impl.costsplit->OnPresent(present_index);
    }
    if (Debug::OnPresent(present_index)) {
        for (auto& [index, context] : impl.draw_contexts) {
            context->DebugEndFrame();
        }
    }
    bool capture_due = present_index >= schedule.first && present_index <= schedule.last;
    if (schedule.skip_frames != 0) {
        const DrawCounters* counters =
            impl.draw_resources ? &impl.draw_resources->counters : nullptr;
        const bool skipped = counters != nullptr && counters->draws_skipped_async.load() !=
                                                        impl.draw_resources->noted_draw_skips;
        const auto after = std::find(impl.capture_after_frames.begin(),
                                     impl.capture_after_frames.end(), present_index);
        const bool is_after = after != impl.capture_after_frames.end();
        if (is_after) {
            impl.capture_after_frames.erase(after);
        }
        const bool is_skip =
            capture_due && skipped && impl.capture_skip_frames_captured < schedule.skip_frames;
        if (is_skip) {
            ++impl.capture_skip_frames_captured;
            impl.capture_after_frames.push_back(present_index + 8);
        }
        capture_due = is_skip || is_after;
    } else {
        capture_due = (Common::FrameCapture::Periodic() && capture_due &&
                       (present_index - 1) % schedule.every == 0) ||
                      Common::FrameCapture::Listed(present_index);
    }
    const bool environment_due = !impl.capture_directory.empty() && capture_due;
    std::filesystem::path request_directory;
    Common::DiagRequest::Budget& frame_budget = Common::DiagRequest::FrameBudget();
    const bool request_due = frame_budget.Active() && frame_budget.Claim(request_directory);
    const auto prepare_readback_source = [&] {
        if (through_passes && raw_copy && picture_source == *s.image) {
            PrepareImages({{&s, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL}});
            picture_source = RawPresentCopy(s, raw_format);
            picture_layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        }
    };
    const auto record_readback = [&](PictureReadback& readback,
                                     const Layout::FramebufferLayout& requested_layout) {
        if (debug.capture_present) {
            LOG_INFO(Render_Vulkan,
                     "[nvn] present capture #{}: texture={}x{} crop={}x{}+{},{} source={}x{} "
                     "sample={}x{}+{},{} picture={}x{}+{},{} window={}x{} scale={}/{} "
                     "filter={} shader={} kernel={} storage_format={} view_format={} "
                     "frame_format={}",
                     present_index, guest.extent.width, guest.extent.height, guest_crop.width,
                     guest_crop.height, guest_crop.x, guest_crop.y, s.extent.width, s.extent.height,
                     crop_rect.width, crop_rect.height, crop_rect.x, crop_rect.y, picture_rect.width,
                     picture_rect.height, picture_rect.x, picture_rect.y, frame.width, frame.height,
                     setting.up, setting.Divisor(), static_cast<u32>(window_filter),
                     through_passes, static_cast<u32>(kernel), static_cast<u32>(s.host.format),
                     static_cast<u32>(filter_format), static_cast<u32>(frame_format));
            RecordPictureReadback(readback, *frame.image, VK_IMAGE_LAYOUT_GENERAL,
                                  {0, 0, frame.width, frame.height}, VK_FILTER_NEAREST,
                                  {0, 0, readback.picture.width, readback.picture.height});
        } else {
            prepare_readback_source();
            const PixelRect readback_crop =
                processed ? PixelRect{0, 0, processed->width, processed->height} : crop_rect;
            RecordPictureReadback(readback, picture_source, picture_layout, readback_crop,
                                  present_filter,
                                  ScreenRect(requested_layout.screen, requested_layout.width,
                                             requested_layout.height),
                                  processed ? processed->flip_y : flip_y);
        }
    };
    const bool gpu_capture_due = !gpu_capture_png.empty();
    InFlight::Capture debug_capture{};
    const bool debug_capture_due = impl.TakeDueDebugCapture(debug_capture);
    if (environment_due || request_due || gpu_capture_due || debug_capture_due) try {
        const Layout::FramebufferLayout capture_layout =
            debug.capture_present ? Layout::DefaultFrameLayout(frame.width, frame.height)
            : debug_capture_due
                ? Layout::DefaultFrameLayout((std::max)(guest_crop.width, 1u),
                                             (std::max)(guest_crop.height, 1u),
                                             Settings::AspectRatio::Stretch)
                : Layout::DefaultFrameLayout(1280, 720);
        PictureReadback readback =
            CreatePictureReadback(frame, capture_layout.width, capture_layout.height);
        record_readback(readback, capture_layout);
        flight.capture = InFlight::Capture{
            .buffer = std::move(readback.buffer),
            .picture = readback.picture,
            .index = present_index,
            .to_environment_directory = environment_due,
            .request_directory = std::move(request_directory),
            .gpu_capture_png = std::move(gpu_capture_png),
            .debug_id = debug_capture.debug_id,
            .debug_directory = std::move(debug_capture.debug_directory),
            .debug_manifest = std::move(debug_capture.debug_manifest),
            .debug_summary = std::move(debug_capture.debug_summary),
            .debug_after_draws = debug_capture.debug_after_draws,
            .debug_seconds = debug_capture.debug_seconds,
            .debug_frame = std::move(debug_capture.debug_frame),
        };
        if (debug_capture_due) {
            RecordDebugRawPresent(*flight.capture, s, guest, crop_rect);
        }
    } catch (const std::exception& exception) {
        if (debug_capture_due) {
            VideoCore::Nx2Debug::FinishCapture(
                debug_capture.debug_id,
                {.error = fmt::format("recording the VTX-HLE present readback failed: {}",
                                      exception.what())});
        }
        throw;
    }

    VideoCore::RendererSettings* const requests =
        impl.screenshot_requests.load(std::memory_order_acquire);
    if (requests != nullptr && requests->screenshot_requested.load()) {
        const Layout::FramebufferLayout wanted = requests->screenshot_framebuffer_layout;
        if (wanted.width != 0 && wanted.height != 0) {
            PictureReadback readback = CreatePictureReadback(frame, wanted.width, wanted.height);
            if (requests->ClaimScreenshot()) {
                const Layout::FramebufferLayout& claimed = requests->screenshot_framebuffer_layout;
                if (claimed.width != wanted.width || claimed.height != wanted.height) {
                    requests->ReleaseScreenshotClaim();
                } else {
                    record_readback(readback, claimed);
                    flight.screenshot = InFlight::Screenshot{
                        .buffer = std::move(readback.buffer),
                        .picture = readback.picture,
                        .destination = static_cast<u8*>(requests->screenshot_bits),
                        .complete = requests->screenshot_complete_callback,
                        .settings = requests,
                    };
                }
            }
        }
    }
    return true;
}

Recorder::PictureReadback Recorder::CreatePictureReadback(const Frame& frame, u32 width,
                                                          u32 height) {
    const auto frame_format = static_cast<VkFormat>(frame.format);
    VkFormat format = VK_FORMAT_B8G8R8A8_UNORM;
    FramePixelFormat pixel_format = FramePixelFormat::Bgra8;
    switch (frame_format) {
    case VK_FORMAT_R16G16B16A16_SFLOAT:
        format = frame_format;
        pixel_format = FramePixelFormat::Rgba16F;
        break;
    case VK_FORMAT_B8G8R8A8_UNORM:
    case VK_FORMAT_B8G8R8A8_SRGB:
        format = frame_format;
        break;
    case VK_FORMAT_R8G8B8A8_UNORM:
    case VK_FORMAT_R8G8B8A8_SRGB:
    case VK_FORMAT_A8B8G8R8_UNORM_PACK32:
    case VK_FORMAT_A8B8G8R8_SRGB_PACK32:
        format = frame_format;
        pixel_format = FramePixelFormat::Rgba8;
        break;
    default:
        break;
    }
    PictureReadback readback;
    readback.picture = Picture{
        .width = width,
        .height = height,
        .format = pixel_format,
        .encoding = frame.source_encoding,
        .paper_white_nits = static_cast<f32>(Common::Hdr::GetHostDisplay().paper_white_nits),
    };
    readback.image = impl.allocator->CreateImage({
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = format,
        .extent = {width, height, 1},
        .mipLevels = 1,
        .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .queueFamilyIndexCount = 0,
        .pQueueFamilyIndices = nullptr,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    });
    readback.buffer = impl.CreateHostBuffer(
        static_cast<VkDeviceSize>(width) * height * BytesPerPixel(pixel_format),
        VK_BUFFER_USAGE_TRANSFER_DST_BIT, MemoryUsage::Download);
    return readback;
}

void Recorder::RecordPictureReadback(PictureReadback& readback, VkImage source_image,
                                     VkImageLayout source_layout, const PixelRect& source,
                                     VkFilter filter, const PixelRect& target, bool flip_y) {
    const VkImageSubresourceRange range{
        .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
        .baseMipLevel = 0,
        .levelCount = 1,
        .baseArrayLayer = 0,
        .layerCount = 1,
    };
    VkImageMemoryBarrier barrier{
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .pNext = nullptr,
        .srcAccessMask = 0,
        .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = *readback.image,
        .subresourceRange = range,
    };
    Cmd().PipelineBarrier(VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                          barrier);
    Cmd().ClearColorImage(*readback.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                          VkClearColorValue{.float32 = {0.0f, 0.0f, 0.0f, 1.0f}}, range);
    if (source_image != VK_NULL_HANDLE && target.width != 0 && target.height != 0 &&
        source.width != 0 && source.height != 0) {
        barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        Cmd().PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                              barrier);
        const VkImageBlit blit{
            .srcSubresource{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
            .srcOffsets = {{static_cast<s32>(source.x),
                            static_cast<s32>(flip_y ? source.y + source.height : source.y), 0},
                           {static_cast<s32>(source.x + source.width),
                            static_cast<s32>(flip_y ? source.y : source.y + source.height), 1}},
            .dstSubresource{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
            .dstOffsets = {{static_cast<s32>(target.x), static_cast<s32>(target.y), 0},
                           {static_cast<s32>(target.x + target.width),
                            static_cast<s32>(target.y + target.height), 1}},
        };
        Cmd().BlitImage(source_image, source_layout, *readback.image,
                        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, blit, filter);
    }
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    Cmd().PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                          barrier);
    const VkBufferImageCopy region{
        .bufferOffset = 0,
        .bufferRowLength = 0,
        .bufferImageHeight = 0,
        .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
        .imageOffset = {0, 0, 0},
        .imageExtent = {readback.picture.width, readback.picture.height, 1},
    };
    Cmd().CopyImageToBuffer(*readback.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, *readback.buffer,
                            region);
    host_barrier_needed = true;
    flight.keepalive.push_back(std::make_shared<vk::Image>(std::move(readback.image)));
}

void Recorder::Finish(std::span<const VkSemaphore> binary_signals) {
    const Common::FrameStats::Scope timing{Common::FrameStats::Cause::ReplaySubmit};
    EndRenderCondition();
    EndDrawPass();
    FlushLinearWritebacks();
    ResolveCounterBatch();
    WriteReadbacks();
    EndSegment();
    draw.EndSubmission();
    SubmitSegments(binary_signals);
    finished = true;
    if (impl.submit_batch.batching && binary_signals.empty() && !impl.submit_batch.entries.empty()) {
        impl.submit_batch.marks.push_back({&flight, *queue.timeline, segments.back().signal_value});
        if (has_sync_fence && impl.mario_kart_world) {
            impl.FlushSubmitBatchAsync();
        }
    } else {
        impl.MarkSubmitted(flight, *queue.timeline, segments.back().signal_value);
    }
}

bool Recorder::CopyGuestToStaging(Storage& s, u64 address, std::span<u8> staging, size_t size) {
    VC::GuestMemory* const memory = impl.guest.load(std::memory_order_acquire);
    if (!memory) {
        return false;
    }
    constexpr size_t MinBackgroundCopy = size_t{1} << 20;
    std::weak_ptr<Storage> storage = s.weak_from_this();
    const bool background =
        size >= MinBackgroundCopy && !storage.expired() &&
        UntileRangeMapped(address, size, [&](u64 va) { return memory->Pointer(va) != nullptr; });
    const Common::FrameStats::Scope fill{Common::FrameStats::Cause::UploadFill};
    return GatherUntileInput(staging, size, [&](u8* target, size_t count) {
        if (!background) {
            return ReadUploadBytes(*memory, address, target, count);
        }
        auto failed = std::make_shared<std::atomic<bool>>(false);
        ParallelTask task = StartUploadRead(
            [&context = impl](u64 va, u8* destination, size_t bytes) {
                return context.ReadGuestInBackground(va, destination, bytes);
            },
            address, target, count, failed);
        guest_copies.push_back({std::move(storage), std::move(failed), std::move(task)});
        return true;
    });
}

void Recorder::FinishGuestCopies() {
    if (guest_copies.empty()) {
        return;
    }
    const Common::FrameStats::Scope join{Common::FrameStats::Cause::UploadJoin};
    for (GuestCopy& copy : guest_copies) {
        copy.task.Wait();
        if (copy.failed->load(std::memory_order_relaxed)) {
            LogOnce("a background guest copy of a texture failed, it uploads again at its next use");
            if (const auto storage = copy.storage.lock()) {
                storage->force_upload = true;
            }
        }
    }
    guest_copies.clear();
}

void Recorder::SubmitSegments(std::span<const VkSemaphore> binary_signals) {
    FinishGuestCopies();
    for (size_t i = flushed_arena; i < flight.arena.size(); ++i) {
        flight.arena[i]->buffer.Flush();
    }
    flushed_arena = flight.arena.empty() ? 0 : flight.arena.size() - 1;
    for (size_t i = flushed_staging; i < flight.staging.size(); ++i) {
        flight.staging[i].Flush();
    }
    flushed_staging = flight.staging.empty() ? 0 : flight.staging.size() - 1;

    constexpr size_t MaxSignals = MaxPresentSignals + 1;
    ASSERT(binary_signals.size() <= MaxPresentSignals);
    const size_t first = submitted_segments;
    const size_t count = segments.size() - first;
    if (impl.submit_batch.batching && !Debug::Get().upload_log &&
        impl.options.simulate_device_loss_from_seq == 0) {
        for (size_t k = 0; k < count; ++k) {
            const Segment& segment = segments[first + k];
            const bool last = first + k + 1 == segments.size();
            Context::Impl::SubmitBatch::Entry entry;
            entry.signals[0] = *queue.timeline;
            entry.signal_values[0] = segment.signal_value;
            u32 signal_count = 1;
            if (last) {
                for (const VkSemaphore semaphore : binary_signals) {
                    if (semaphore != VK_NULL_HANDLE) {
                        entry.signals[signal_count] = semaphore;
                        entry.signal_values[signal_count] = 0;
                        ++signal_count;
                    }
                }
            }
            entry.signal_count = signal_count;
            entry.wait_semaphores = segment.wait_semaphores;
            entry.wait_values = segment.wait_values;
            entry.wait_stages.assign(segment.wait_semaphores.size(), ALL_STAGES);
            entry.cmd = segment.raw;
            entry.flight_seq = flight.seq;
            entry.flight = &flight;
            entry.queue_timeline = *queue.timeline;
            entry.queue_signal_value = segment.signal_value;
            entry.has_gpu_work = segment.has_gpu_work;
            auto& ready = impl.submit_batch.ready_since;
            if (segment.has_gpu_work && ready == std::chrono::steady_clock::time_point{} &&
                impl.coalesce_early_submit && impl.options.early_submit) {
                ready = std::chrono::steady_clock::now();
            }
            impl.submit_batch.entries.push_back(std::move(entry));
        }
        submitted_segments = segments.size();
        if (flight.gpu_prof && Debug::Timeline()) {
            flight.gpu_prof->NoteSubmitted(
                static_cast<u64>(std::chrono::duration_cast<std::chrono::microseconds>(
                                     std::chrono::steady_clock::now().time_since_epoch())
                                     .count()),
                queue_index);
        }
        if (!binary_signals.empty() || impl.submit_batch.entries.size() >= 64) {
            impl.FlushSubmitBatch();
        }
        return;
    }
    impl.FlushSubmitBatch();
    struct Info {
        VkTimelineSemaphoreSubmitInfo timeline;
        std::array<VkSemaphore, MaxSignals> signals;
        std::array<u64, MaxSignals> signal_values;
        std::vector<VkPipelineStageFlags> wait_stages;
    };
    std::vector<Info> infos(count);
    std::vector<VkSubmitInfo> submits(count);
    const auto [sparse_wait, sparse_value] = impl.SparseSubmitWait();
    for (size_t k = 0; k < count; ++k) {
        Segment& segment = segments[first + k];
        if (sparse_wait != VK_NULL_HANDLE) {
            segment.wait_semaphores.push_back(sparse_wait);
            segment.wait_values.push_back(sparse_value);
        }
        Info& info = infos[k];
        const bool last = first + k + 1 == segments.size();
        info.signals[0] = *queue.timeline;
        info.signal_values[0] = segment.signal_value;
        u32 signal_count = 1;
        if (last) {
            for (const VkSemaphore semaphore : binary_signals) {
                if (semaphore != VK_NULL_HANDLE) {
                    info.signals[signal_count] = semaphore;
                    info.signal_values[signal_count] = 0;
                    ++signal_count;
                }
            }
        }
        info.wait_stages.assign(segment.wait_semaphores.size(), ALL_STAGES);
        info.timeline = {
            .sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
            .pNext = nullptr,
            .waitSemaphoreValueCount = static_cast<u32>(segment.wait_values.size()),
            .pWaitSemaphoreValues = segment.wait_values.data(),
            .signalSemaphoreValueCount = signal_count,
            .pSignalSemaphoreValues = info.signal_values.data(),
        };
        submits[k] = {
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .pNext = &info.timeline,
            .waitSemaphoreCount = static_cast<u32>(segment.wait_semaphores.size()),
            .pWaitSemaphores = segment.wait_semaphores.data(),
            .pWaitDstStageMask = info.wait_stages.data(),
            .commandBufferCount = 1,
            .pCommandBuffers = &segment.raw,
            .signalSemaphoreCount = signal_count,
            .pSignalSemaphores = info.signals.data(),
        };
    }
    {
        const auto submit_begin = std::chrono::steady_clock::now();
        const Common::FrameStats::Scope submit_stall{Common::FrameStats::Cause::QueueSubmit};
        std::scoped_lock lock{impl.submit_mutex};
        const auto submit_locked = std::chrono::steady_clock::now();
        VkResult result = impl.queue.Submit(submits);
        if (const u64 from = impl.options.simulate_device_loss_from_seq;
            from != 0 && flight.seq >= from) {
            result = VK_ERROR_DEVICE_LOST;
        }
        if (Debug::Get().upload_log) {
            const auto submit_end = std::chrono::steady_clock::now();
            const double total =
                std::chrono::duration<double, std::milli>(submit_end - submit_begin).count();
            if (total > 10.0) {
                u64 staged = 0;
                for (const vk::Buffer& chunk : flight.staging) {
                    staged += chunk.Mapped().size();
                }
                LOG_INFO(
                    Render_Vulkan,
                    "[nvn] slow submit: present {} seq {} {:.1f} ms (lock wait {:.1f}), {} "
                    "segments, staging {:.1f} MB, storages created {}, chunk imports {}, "
                    "pools backed {}",
                    impl.stats.presents.load(std::memory_order_relaxed), flight.seq, total,
                    std::chrono::duration<double, std::milli>(submit_locked - submit_begin).count(),
                    count, staged / 1048576.0,
                    impl.stats.storages_created.load(std::memory_order_relaxed),
                    impl.chunk_imports.load(std::memory_order_relaxed),
                    impl.pools_backed_background.load(std::memory_order_relaxed));
            }
        }
        if (result == VK_ERROR_DEVICE_LOST) {
            impl.NoteDeviceLost("queue submit");
        }
        vk::Check(result);
    }
    bool any_gpu_work = false;
    for (size_t k = 0; k < count; ++k) {
        any_gpu_work |= segments[first + k].has_gpu_work;
    }
    if (any_gpu_work) {
        u64 cur = impl.gpu_submitted_seq.load(std::memory_order_relaxed);
        while (cur < flight.seq && !impl.gpu_submitted_seq.compare_exchange_weak(
                                       cur, flight.seq, std::memory_order_release,
                                       std::memory_order_relaxed)) {
        }
    }
    if (count != 0) {
        flight.gpu_submitted_value =
            (std::max)(flight.gpu_submitted_value, segments.back().signal_value);
    }
    if (count != 0) {
        impl.last_replay_submit_semaphore = *queue.timeline;
        impl.last_replay_submit_value = segments.back().signal_value;
        impl.gpu_idle_seen = false;
        if (Debug::Timeline()) {
            Debug::TimelineEvent("submit", flight.seq, fmt::format("cmds={}", count));
        }
    }
    if (impl.options.on_queue_submit) {
        impl.options.on_queue_submit();
    }
    submitted_segments = segments.size();
    if (flight.gpu_prof && Debug::Timeline()) {
        flight.gpu_prof->NoteSubmitted(
            static_cast<u64>(std::chrono::duration_cast<std::chrono::microseconds>(
                                 std::chrono::steady_clock::now().time_since_epoch())
                                 .count()),
            queue_index);
    }
}

void Recorder::FlushAndWait() {
    WaitForSegment(SubmitForWait());
    BeginSegment();
}

u64 Recorder::SubmitForWait() {
    EndSegment();
    SubmitSegments({});
    impl.FlushSubmitBatch();
    return segments.back().signal_value;
}

void Recorder::WaitForSegment(u64 value) {
    const VkSemaphore semaphore = *queue.timeline;
    const VkSemaphoreWaitInfo wait_info{
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
        .pNext = nullptr,
        .flags = 0,
        .semaphoreCount = 1,
        .pSemaphores = &semaphore,
        .pValues = &value,
    };
    for (;;) {
        const VkResult result = impl.dld.vkWaitSemaphores(impl.logical, &wait_info, 20'000'000);
        if (result == VK_TIMEOUT) {
            continue;
        }
        vk::Check(result);
        break;
    }
}

void Recorder::MaybeSubmitEarly() {
    const Debug::Config& config = Debug::Get();
    if (config.early_interval_us == 0 || !impl.options.early_submit || finished) {
        return;
    }
    const auto ready = impl.submit_batch.ready_since;
    const bool can_split = !condition_open &&
                           (draw.PassOpen() || (!draw.HasInlineUpdates() && !draw.HasPendingClears()));
    if (!can_split && ready == std::chrono::steady_clock::time_point{}) {
        return;
    }
    const auto now = std::chrono::steady_clock::now();
    const u64 idle_us = impl.coalesce_early_submit ? impl.early_idle_us : 0;
    if (ready != std::chrono::steady_clock::time_point{}) {
        const auto age = std::chrono::duration_cast<std::chrono::microseconds>(now - ready);
        const u64 submitted = impl.gpu_submitted_seq.load(std::memory_order_relaxed);
        const u64 completed = impl.gpu_completed_seq.load(std::memory_order_relaxed);
        u64 interval = config.early_interval_us;
        if (impl.mario_kart_world && submitted > completed && submitted - completed <= 2 &&
            impl.device.GetDriverID() == VK_DRIVER_ID_AMD_PROPRIETARY) {
            interval = (std::min<u64>)(interval, 2ULL * config.early_first_us);
        }
        const u64 age_us = static_cast<u64>(age.count());
        if (ReadyBatchDue(age_us, submitted, completed, config.early_first_us, interval) ||
            (idle_us != 0 && age_us >= config.early_first_us && impl.ReplayGpuIdle(now))) {
            impl.FlushSubmitBatchAsync();
            return;
        }
    }
    if (!can_split) {
        return;
    }
    const u64 elapsed = static_cast<u64>(
        std::chrono::duration_cast<std::chrono::microseconds>(now - piece_start).count());
    const u64 normal_us = early_pieces == 0 ? config.early_first_us : config.early_interval_us;
    const bool idle_split =
        IdleSubmitDue(elapsed, idle_us, draw.PassOpen(), draw.HasShadows()) &&
        impl.ReplayGpuIdle(now);
    if (!idle_split && impl.coalesce_early_submit) {
        const u64 done = impl.gpu_completed_seq.load(std::memory_order_relaxed);
        const u64 busy_until = impl.gpu_submitted_seq.load(std::memory_order_relaxed);
        if (done < busy_until && busy_until < flight.seq &&
            elapsed < BusySubmitDelayUs(impl.mario_kart_world, busy_until - done)) {
            return;
        }
        if (!CoalescedEarlySubmitDue(early_pieces, elapsed, normal_us, config.early_pass_us,
                                     draw.PassOpen(), draw.HasShadows())) {
            return;
        }
    } else if (!idle_split) {
        if (elapsed < normal_us) {
            return;
        }
        if (draw.PassOpen() && (config.early_pass_us == 0 || elapsed < config.early_pass_us)) {
            return;
        }
    }
    SubmitPiece(false);
    impl.FlushSubmitBatchAsync();
    ++early_pieces;
    impl.stats.early_submits.fetch_add(1, std::memory_order_relaxed);
    if (Debug::Timeline()) {
        Debug::TimelineEvent("piece", flight.seq, idle_split ? "idle" : "");
    }
}

void Recorder::SubmitPiece(bool flush_shadows) {
    const Common::FrameStats::Scope timing{Common::FrameStats::Cause::ReplaySubmit};
    const bool flush = flush_shadows || segment_signaled;
    EndSegment(flush);
    SubmitSegments({});
    BeginSegment(!flush);
    records_at_piece = records_replayed;
    piece_start = std::chrono::steady_clock::now();
}

class SubmissionItem final : public VC::StreamItem {
public:
    SubmissionItem(Context::Impl& impl_, CmdSubmit&& submit)
        : impl{impl_}, submission{std::move(submit.submission)}, flight{std::move(submit.flight)} {
        if (submission.uniform_snapshot) {
            impl.uniform_snapshots.Arrive(submission.seq,
                                          submission.uniform_snapshot->completed_seq);
        } else {
            impl.uniform_snapshots.NoteCompleted(submission.completed_seq);
        }
    }
    ~SubmissionItem() override {
        recorder.reset();
        if (submission.uniform_snapshot) {
            impl.uniform_snapshots.Leave(submission.seq,
                                         submission.uniform_snapshot->completed_seq);
        }
        if (impl.async_release && CommandStream::Active()) {
            if (auto* const released = new (std::nothrow) VC::Submission{std::move(submission)}) {
                CommandStream::Defer(
                    [](void* object, void*) { delete static_cast<VC::Submission*>(object); },
                    released, nullptr);
                CommandStream::Kick();
            }
        }
    }

    Step Advance(bool release) override;

    [[nodiscard]] bool WaitsForEvent() const override {
        return waits_for_event;
    }

    [[nodiscard]] u64 Order() const override {
        return submission.seq;
    }

private:
    Context::Impl& impl;
    VC::Submission submission;
    std::shared_ptr<InFlight> flight;
    std::unique_ptr<Recorder> recorder;
    size_t list_index{0};
    size_t word{0};
    bool list_noted{false};
    bool held_counted{false};
    bool waits_for_event{false};
    size_t blocked_list{~size_t{0}};
    size_t blocked_word{~size_t{0}};
};

VC::StreamItem::Step SubmissionItem::Advance(bool release) {
    waits_for_event = false;
    SCOPE_EXIT {
        flight->replay_processed.store(true, std::memory_order_release);
        impl.wait_cv.notify_all();
    };
    if (impl.device_lost.load(std::memory_order_acquire)) {
        recorder.reset();
        impl.stats.dropped_after_device_loss.fetch_add(1, std::memory_order_relaxed);
        impl.FailFlight(*flight);
        return {.done = true, .progressed = true};
    }
    if (flight->failed) {
        recorder.reset();
        impl.FailFlight(*flight);
        return {.done = true, .progressed = true};
    }
    const Common::FrameStats::Scope stall{Common::FrameStats::Cause::ReplayExecute};
    const Common::FrameStats::CpuScope cpu{Common::FrameStats::Cause::ReplayCpu};
    Step step;
    bool failed = false;
    try {
        bool released_here = false;
        if (!recorder) {
            u64 missing = 0;
            if (!impl.DependenciesKnown(submission, &missing)) {
                if (!held_counted) {
                    held_counted = true;
                    impl.stats.held_back_submissions.fetch_add(1, std::memory_order_relaxed);
                }
                if (!release) {
                    return step;
                }
                release = false;
                released_here = true;
                impl.stats.parked_timeouts.fetch_add(1, std::memory_order_relaxed);
                if (impl.parked_timeout_logged.insert(missing).second) {
                    LOG_ERROR(Render_Vulkan,
                              "[nvn] submission {} waited {} ms for sync {:#x}, which nobody "
                              "submitted a fence for; running it without the wait",
                              submission.seq, impl.options.parked_timeout.count(), missing);
                }
            }
            impl.replay_stage.store("submission: record", std::memory_order_relaxed);
            if (Debug::Timeline()) {
                Debug::TimelineEvent("rec_begin", submission.seq,
                                     fmt::format("q={}", submission.queue));
            }
            recorder = std::make_unique<Recorder>(impl, submission.queue, *flight);
            recorder->BindSubmission(submission);
        }
        impl.replay_seq.store(submission.seq, std::memory_order_relaxed);
        const u64 replayed_before = recorder->RecordsReplayed();
        while (list_index < submission.lists.size()) {
            const std::vector<u64>& list = submission.lists[list_index];
            recorder->SetLookahead(submission, list_index);
            if (!list_noted) {
                list_noted = true;
            }
            size_t stop = 0;
            if (!recorder->RecordList(list, word, stop, release)) {
                word = stop;
                waits_for_event = true;
                recorder->Suspend();
                if (blocked_list != list_index || blocked_word != word) {
                    blocked_list = list_index;
                    blocked_word = word;
                    impl.stats.event_waits_blocked.fetch_add(1, std::memory_order_relaxed);
                }
                impl.replay_stage.store("submission: waiting for an event",
                                        std::memory_order_relaxed);
                step.progressed = released_here || recorder->RecordsReplayed() != replayed_before;
                return step;
            }
            word = 0;
            list_noted = false;
            ++list_index;
        }
        impl.replay_stage.store("submission: finish", std::memory_order_relaxed);
        recorder->Finish({});
        impl.replay_stage.store("submission: done", std::memory_order_relaxed);
        if (Debug::Timeline()) {
            Debug::TimelineEvent("rec_end", submission.seq);
        }
        recorder.reset();
    } catch (const std::exception& exception) {
        impl.stats.ops_failed.fetch_add(1, std::memory_order_relaxed);
        LOG_ERROR(Render_Vulkan, "[nvn] submission {} failed: {}", submission.seq,
                  exception.what());
        impl.NoteIfDeviceLost("a submission");
        failed = true;
    }
    if (failed) {
        recorder.reset();
        impl.FailFlight(*flight);
    }
    step.done = true;
    step.progressed = true;
    return step;
}

class PresentItem final : public VC::StreamItem {
public:
    PresentItem(Context::Impl& impl_, CmdPresent&& present)
        : impl{impl_}, request{present.request}, flight{std::move(present.flight)} {}

    Step Advance(bool) override {
        try {
            impl.ExecutePresent(request, *flight);
        } catch (const std::exception& exception) {
            impl.stats.ops_failed.fetch_add(1, std::memory_order_relaxed);
            LOG_ERROR(Render_Vulkan, "[nvn] present {} failed: {}", request.seq, exception.what());
            impl.FailFlight(*flight);
        }
        return {.done = true, .progressed = true};
    }

    [[nodiscard]] u64 Order() const override {
        return request.seq;
    }

private:
    Context::Impl& impl;
    VC::PresentRequest request;
    std::shared_ptr<InFlight> flight;
};

}

bool Context::Impl::GuestRewroteGpuImage(Storage& s, u64 begin, u64 end, const char*& how) {
    if (s.gpu_takeover_armed) {
        Pool* const pool = CpuReadablePoolOf(*this, s);
        VC::GuestMemory* const memory = guest.load(std::memory_order_acquire);
        const u64 from = (std::max)(begin, s.pool_offset);
        const u64 to = (std::min)(end, s.pool_offset + s.layout.size);
        if (pool != nullptr && pool->takeover_track != 0 && memory != nullptr && to > from &&
            memory->AnyWritten(pool->takeover_track, pool->address + from, to - from)) {
            how = " (page tracker)";
            return true;
        }
    }
    if (s.gpu_guest_sig_valid) {
        const std::optional<u64> now = GuestSignatureOf(*this, s);
        if (now.has_value() && *now != s.gpu_guest_sig) {
            how = " (signature)";
            return true;
        }
    }
    return false;
}

bool Context::Impl::CanRestoreFrom(const Storage& source, const Storage& target) {
    OverlapCopyPlan plan;
    return PlanOverlapCopy(source, target, plan) && plan.covers_whole_destination;
}

bool Context::Impl::SharesTexels(const Storage& source, const Storage& target) {
    OverlapCopyPlan plan;
    return PlanOverlapCopy(source, target, plan);
}

std::unique_ptr<Context::Impl::SubmitJob> Context::Impl::TakeSubmitBatch() {
    auto job = std::make_unique<SubmitJob>();
    submit_batch.ready_since = {};
    job->entries = std::move(submit_batch.entries);
    job->marks = std::move(submit_batch.marks);
    job->prior_semaphore = last_replay_submit_semaphore;
    job->prior_value = last_replay_submit_value;
    submit_batch.entries.clear();
    submit_batch.marks.clear();
    return job;
}

void Context::Impl::PrepareSubmitJob(SubmitJob& job) {
    if (job.entries.empty()) {
        return;
    }
    auto& entries = job.entries;
    job.cmds.reserve(entries.size());
    job.submits.reserve(entries.size());
    const auto [sparse_wait, sparse_value] = SparseSubmitWait();
    size_t first = 0;
    while (first < entries.size()) {
        size_t last = first;
        job.cmds.push_back(entries[first].cmd);
        while (last + 1 < entries.size()) {
            const SubmitBatch::Entry& prev = entries[last];
            const SubmitBatch::Entry& next = entries[last + 1];
            if (prev.queue_timeline == next.queue_timeline && prev.signal_count == 1 &&
                next.wait_semaphores.empty() &&
                next.queue_signal_value >= prev.queue_signal_value) {
                ++last;
                job.cmds.push_back(next.cmd);
            } else {
                break;
            }
        }
        SubmitBatch::Entry& head = entries[first];
        const SubmitBatch::Entry& tail = entries[last];
        if (sparse_wait != VK_NULL_HANDLE) {
            head.wait_semaphores.push_back(sparse_wait);
            head.wait_values.push_back(sparse_value);
            head.wait_stages.push_back(ALL_STAGES);
        }
        head.timeline = {
            .sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
            .pNext = nullptr,
            .waitSemaphoreValueCount = static_cast<u32>(head.wait_values.size()),
            .pWaitSemaphoreValues = head.wait_values.data(),
            .signalSemaphoreValueCount = tail.signal_count,
            .pSignalSemaphoreValues = tail.signal_values.data(),
        };
        job.submits.push_back(VkSubmitInfo{
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .pNext = &head.timeline,
            .waitSemaphoreCount = static_cast<u32>(head.wait_semaphores.size()),
            .pWaitSemaphores = head.wait_semaphores.data(),
            .pWaitDstStageMask = head.wait_stages.data(),
            .commandBufferCount = static_cast<u32>(last - first + 1),
            .pCommandBuffers = &job.cmds[first],
            .signalSemaphoreCount = tail.signal_count,
            .pSignalSemaphores = tail.signals.data(),
        });
        first = last + 1;
    }
    last_replay_submit_semaphore = entries.back().queue_timeline;
    last_replay_submit_value = entries.back().queue_signal_value;
    gpu_idle_seen = false;
}

void Context::Impl::RestoreLastSubmit(const SubmitJob& job) {
    last_replay_submit_semaphore = job.prior_semaphore;
    last_replay_submit_value = job.prior_value;
    gpu_idle_seen = false;
}

void Context::Impl::RunSubmitJob(SubmitJob& job) {
    if (!job.entries.empty()) {
        u64 max_seq = 0;
        u64 max_gpu_seq = 0;
        for (const SubmitBatch::Entry& entry : job.entries) {
            max_seq = (std::max)(max_seq, entry.flight_seq);
            if (entry.has_gpu_work) {
                max_gpu_seq = (std::max)(max_gpu_seq, entry.flight_seq);
            }
        }
        {
            const Common::FrameStats::Scope submit_stall{Common::FrameStats::Cause::QueueSubmit};
            std::scoped_lock lock{submit_mutex};
            VkResult result = queue.Submit(job.submits);
            if (const u64 from = options.simulate_device_loss_from_seq;
                from != 0 && max_seq >= from) {
                result = VK_ERROR_DEVICE_LOST;
            }
            if (result == VK_ERROR_DEVICE_LOST) {
                NoteDeviceLost("queue submit");
            }
            vk::Check(result);
        }
        for (const SubmitBatch::Entry& entry : job.entries) {
            if (entry.flight) {
                entry.flight->gpu_submitted_value =
                    (std::max)(entry.flight->gpu_submitted_value, entry.queue_signal_value);
            }
        }
        if (max_gpu_seq != 0) {
            u64 cur = gpu_submitted_seq.load(std::memory_order_relaxed);
            while (cur < max_gpu_seq && !gpu_submitted_seq.compare_exchange_weak(
                                            cur, max_gpu_seq, std::memory_order_release,
                                            std::memory_order_relaxed)) {
            }
        }
        if (Debug::Timeline()) {
            Debug::TimelineEvent("submit", max_seq, fmt::format("cmds={}", job.cmds.size()));
        }
        if (options.on_queue_submit) {
            options.on_queue_submit();
        }
    }
    if (!job.marks.empty()) {
        {
            std::scoped_lock lock{state_mutex};
            for (const SubmitBatch::Mark& mark : job.marks) {
                if (mark.flight) {
                    mark.flight->semaphore = mark.semaphore;
                    mark.flight->value = mark.value;
                    mark.flight->submitted = true;
                }
            }
        }
        complete_cv.notify_all();
    }
}

void Context::Impl::NoteEncodeError(VkResult result) noexcept {
    VkResult expected = VK_SUCCESS;
    encode_error.compare_exchange_strong(expected, result, std::memory_order_acq_rel);
}

void Context::Impl::DeferEndCommandBuffer(VkCommandBuffer cmd) {
    CommandStream::Defer(
        [](void* self, void* raw) {
            auto& context = *static_cast<Impl*>(self);
            const VkResult result =
                context.dld.vkEndCommandBuffer(static_cast<VkCommandBuffer>(raw));
            if (result != VK_SUCCESS) {
                context.NoteEncodeError(result);
            }
        },
        this, cmd);
}

void Context::Impl::RunDeferredSubmit(std::unique_ptr<SubmitJob> job) noexcept {
    if (encode_error.load(std::memory_order_acquire) == VK_SUCCESS) {
        try {
            RunSubmitJob(*job);
            return;
        } catch (const vk::Exception& exception) {
            NoteEncodeError(exception.GetResult());
        } catch (...) {
            NoteEncodeError(VK_ERROR_UNKNOWN);
        }
    }
    job->next = std::move(failed_submits);
    failed_submits = std::move(job);
}

void Context::Impl::FailSubmitJob(SubmitJob& job) {
    for (const SubmitBatch::Entry& entry : job.entries) {
        if (entry.flight) {
            entry.flight->failed = true;
        }
    }
    for (const SubmitBatch::Mark& mark : job.marks) {
        if (!mark.flight) {
            continue;
        }
        if (mark.flight->gpu_submitted_value != 0 &&
            !device_lost.load(std::memory_order_acquire)) {
            const VkSemaphoreWaitInfo wait_info{
                .sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
                .pNext = nullptr,
                .flags = 0,
                .semaphoreCount = 1,
                .pSemaphores = &mark.semaphore,
                .pValues = &mark.flight->gpu_submitted_value,
            };
            void(dld.vkWaitSemaphores(logical, &wait_info, 5'000'000'000ull));
        }
        FailFlight(*mark.flight);
    }
}

VkResult Context::Impl::SettleDeferredSubmits() {
    async_submits_pending = false;
    const VkResult error = encode_error.exchange(VK_SUCCESS, std::memory_order_acq_rel);
    if (error == VK_SUCCESS) {
        return VK_SUCCESS;
    }
    if (error == VK_ERROR_DEVICE_LOST) {
        NoteDeviceLost("deferred queue submit");
    }
    std::unique_ptr<SubmitJob> oldest;
    while (failed_submits) {
        auto next = std::move(failed_submits->next);
        failed_submits->next = std::move(oldest);
        oldest = std::move(failed_submits);
        failed_submits = std::move(next);
    }
    if (oldest) {
        RestoreLastSubmit(*oldest);
    }
    while (oldest) {
        FailSubmitJob(*oldest);
        oldest = std::move(oldest->next);
    }
    FailSubmitJob(*TakeSubmitBatch());
    return error;
}

void Context::Impl::FlushSubmitBatch() {
    CommandStream::Drain();
    vk::Check(SettleDeferredSubmits());
    if (submit_batch.entries.empty() && submit_batch.marks.empty()) {
        return;
    }
    const auto job = TakeSubmitBatch();
    try {
        PrepareSubmitJob(*job);
        RunSubmitJob(*job);
    } catch (...) {
        RestoreLastSubmit(*job);
        FailSubmitJob(*job);
        throw;
    }
}

void Context::Impl::FlushSubmitBatchAsync() {
    if (!async_submit || !CommandStream::Active() ||
        encode_error.load(std::memory_order_acquire) != VK_SUCCESS) {
        FlushSubmitBatch();
        return;
    }
    if (submit_batch.entries.empty() && submit_batch.marks.empty()) {
        return;
    }
    if (Debug::Timeline() && !submit_batch.entries.empty()) {
        Debug::TimelineEvent("flush", submit_batch.entries.back().flight_seq,
                             fmt::format("entries={}", submit_batch.entries.size()));
    }
    auto job = TakeSubmitBatch();
    try {
        PrepareSubmitJob(*job);
    } catch (...) {
        CommandStream::Drain();
        RestoreLastSubmit(*job);
        FailSubmitJob(*job);
        throw;
    }
    async_submits_pending = true;
    CommandStream::Defer(
        [](void* self, void* raw) {
            static_cast<Impl*>(self)->RunDeferredSubmit(
                std::unique_ptr<SubmitJob>{static_cast<SubmitJob*>(raw)});
        },
        this, job.release());
    CommandStream::Kick();
}

bool Context::Impl::ReplayGpuIdle(std::chrono::steady_clock::time_point now) {
    if (gpu_idle_seen) {
        return true;
    }
    if (last_replay_submit_semaphore == VK_NULL_HANDLE ||
        now - gpu_idle_polled < std::chrono::microseconds{200}) {
        return false;
    }
    gpu_idle_polled = now;
    u64 reached = 0;
    gpu_idle_seen = dld.vkGetSemaphoreCounterValue(logical, last_replay_submit_semaphore,
                                                   &reached) == VK_SUCCESS &&
                    reached >= last_replay_submit_value;
    return gpu_idle_seen;
}

bool Context::Impl::DependenciesKnown(const VC::Submission& submission, u64* missing) const {
    if (!submission.may_wait_sync) {
        return true;
    }
    std::unordered_set<u64> local;
    for (const std::vector<u64>& list : submission.lists) {
        size_t index = 0;
        while (index < list.size()) {
            const auto* header = reinterpret_cast<const VC::RecordHeader*>(&list[index]);
            const size_t words = header->size / sizeof(u64);
            if (header->size < sizeof(VC::RecordHeader) || header->size % 8 != 0 ||
                index + words > list.size() || header->op == static_cast<u16>(VC::Op::End)) {
                break;
            }
            if (header->op == static_cast<u16>(VC::Op::FenceSync) &&
                header->size >= sizeof(VC::RecordHeader) + sizeof(VC::FenceSyncPayload)) {
                local.insert(
                    reinterpret_cast<const VC::FenceSyncPayload*>(header + 1)->sync_serial);
            } else if (header->op == static_cast<u16>(VC::Op::WaitSync) &&
                       header->size >= sizeof(VC::RecordHeader) + sizeof(VC::WaitSyncPayload)) {
                const u64 serial =
                    reinterpret_cast<const VC::WaitSyncPayload*>(header + 1)->sync_serial;
                if (!syncs.contains(serial) && !local.contains(serial)) {
                    if (missing) {
                        *missing = serial;
                    }
                    return false;
                }
            }
            index += words;
        }
    }
    return true;
}

void Context::Impl::PumpStreams(bool release_old) {
    streams.Pump(release_old, VC::StreamScheduler::Clock::now());
    streams_pending.store(streams.Pending(), std::memory_order_relaxed);
    streams_wait_for_event.store(streams.WaitsForEvent(), std::memory_order_relaxed);
}

void Context::Impl::ProcessSubmit(CmdSubmit&& submit) {
    stats.submissions.fetch_add(1, std::memory_order_relaxed);
    for (const u64 serial : submit.submission.retained_serials) {
        NoteUse(serial, submit.submission.seq);
    }
    PumpStreams(true);
    const u32 queue_index = submit.submission.queue;
    streams.Push(queue_index, std::make_unique<SubmissionItem>(*this, std::move(submit)),
                 VC::StreamScheduler::Clock::now());
    PumpStreams(false);
}

void Context::Impl::ProcessPresent(CmdPresent&& present) {
    const u64 presented = stats.presents.fetch_add(1, std::memory_order_relaxed);
    if (presented % 900 == 899 && Debug::Get().storage_census) {
        LogStorageCensus();
    }
    if ((bc_timing || smart_bc.enabled) && presented % 60 == 59) {
        LogBcTimeWindow(presented);
    }
    TrimStorageCache(true, present.request.seq);
    NoteUse(present.request.texture_serial, present.request.seq);
    PumpStreams(true);
    const u32 queue_index = present.request.queue;
    streams.Push(queue_index, std::make_unique<PresentItem>(*this, std::move(present)),
                 VC::StreamScheduler::Clock::now());
    PumpStreams(false);
}

void Context::Impl::NotifyEventCpuNow(const CmdEventCpu& command) {
    if (Debug::Timeline()) {
        Debug::TimelineEvent("eventcpu", 0, fmt::format("addr={:#x}", command.address));
    }
    events.CpuChange(command.address, command.change, command.value);
    uniform_snapshots.NoteCpuEvent(command.address);
    PumpStreams(false);
}

void Context::Impl::ExecutePresent(const VC::PresentRequest& request, InFlight& flight) {
    if (device_lost.load(std::memory_order_acquire)) {
        stats.dropped_after_device_loss.fetch_add(1, std::memory_order_relaxed);
        FailFlight(flight);
        return;
    }
    const Common::FrameStats::Scope stall{Common::FrameStats::Cause::PresentBlit};
    Texture* texture = nullptr;
    if (const auto it = textures.find(request.texture_serial); it != textures.end()) {
        texture = it->second.get();
    }
    const bool displayable = texture && texture->storage && present_target;
    Frame* frame = nullptr;
    std::vector<Frame*> generated;
    bool work_submitted = false;
    std::filesystem::path gpu_capture_png;
    if (VideoCommon::ShaderLog::Enabled()) {
        VideoCommon::ShaderLog::NoteFrame();
    }
    try {
        replay_seq.store(request.seq, std::memory_order_relaxed);
        ServiceDebugRequests();
        replay_stage.store("present: acquire frame", std::memory_order_relaxed);
        if (Debug::Timeline()) {
            Debug::TimelineEvent("pres_begin", request.seq);
        }
        if (displayable) {
            const Common::FrameStats::Scope acquire{Common::FrameStats::Cause::PresentAcquire};
            frame = present_target->AcquireFrame();
        }
        if (Debug::Timeline()) {
            Debug::TimelineEvent("pres_acquired", request.seq);
        }
        Recorder recorder(*this, request.queue, flight, true);
        recorder.gpu_capture_png = std::move(gpu_capture_png);
        replay_stage.store("present: record", std::memory_order_relaxed);
        if (frame && !recorder.RecordPresent(*texture, *frame, generated, request.crop,
                                                   request.window_origin)) {
            present_target->ReleaseFrame(std::exchange(frame, nullptr));
        }
        replay_stage.store("present: finish", std::memory_order_relaxed);
        {
            std::array<VkSemaphore, MaxPresentSignals> signals;
            size_t signal_count = 0;
            for (Frame* extra : generated) {
                signals[signal_count++] = *extra->render_ready;
            }
            if (frame) {
                signals[signal_count++] = *frame->render_ready;
            }
            recorder.Finish(std::span<const VkSemaphore>{signals.data(), signal_count});
        }
        FlushSubmitBatch();
        work_submitted = true;
        replay_stage.store("present: hand over", std::memory_order_relaxed);
        if (frame) {
            const Common::FrameStats::Scope hand_over{Common::FrameStats::Cause::PresentHandOver};
            for (Frame* extra : generated) {
                present_target->PresentFrame(extra);
            }
            const u64 draws = stats.indirect_draws.load(std::memory_order_relaxed);
            const u64 mesh_draws = stats.mesh_task_draws.load(std::memory_order_relaxed);
            const bool light = mario_kart_world && mesh_draws == last_present_mesh_draws &&
                               draws - last_present_indirect_draws < 64 &&
                               !Settings::values.frame_gen.GetValue() &&
                               !Settings::values.mkw_30fps.GetValue() &&
                               Settings::values.use_speed_limit.GetValue() &&
                               Settings::SpeedLimit() == 100;
            last_present_indirect_draws = draws;
            last_present_mesh_draws = mesh_draws;
            frame->light_frame_arrival = light ? std::chrono::steady_clock::now()
                                               : std::chrono::steady_clock::time_point{};
            present_target->PresentFrame(frame);
        }
        if (draw_resources) {
            draw_resources->NoteAsyncSkips(presents_recorded);
            draw_resources->CheckSink(presents_recorded);
            draw_resources->MaybeRefreshShaders();
            draw_resources->OnPresent();
            if (VideoCommon::Nvn::TimestampTraceEnabled()) {
                draw_resources->TracePresent(presents_recorded);
            }
        }
        replay_stage.store("present: done", std::memory_order_relaxed);
        if (Debug::Timeline()) {
            Debug::TimelineEvent("pres_end", request.seq);
        }
    } catch (const std::exception& exception) {
        if (!work_submitted) {
            if (frame != nullptr) {
                present_target->ReleaseFrame(frame);
            }
            for (Frame* extra : generated) {
                present_target->ReleaseFrame(extra);
            }
        }
        stats.ops_failed.fetch_add(1, std::memory_order_relaxed);
        LOG_ERROR(Render_Vulkan, "[nvn] present {} failed: {}", request.seq, exception.what());
        NoteIfDeviceLost("a present");
        FailFlight(flight);
    }
}

}
