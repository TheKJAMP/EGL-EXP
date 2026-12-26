// SPDX-FileCopyrightText: Copyright (c) 2026 seedds (nxnative)
// SPDX-FileCopyrightText: Copyright 2026 Vortex727 (FUKKO)
// SPDX-License-Identifier: GPL-3.0-or-later AND MIT


#pragma once

#include <algorithm>
#include <array>
#include <bitset>
#include <chrono>
#include <cstddef>
#include <map>
#include <optional>
#include <memory>
#include <set>
#include <span>
#include <string_view>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "common/container/unordered_map.h"
#include "shader_recompiler/bindless_table.h"
#include "video_core/renderer_vulkan/nvn/nvn_camera_motion.h"
#include "video_core/renderer_vulkan/nvn/nvn_barrier_track.h"
#include "video_core/renderer_vulkan/nvn/nvn_debug.h"
#include "video_core/nvn/record.h"
#include "video_core/nvn/shader/nvn_driver_layout.h"
#include "video_core/nvn/shader/nvn_handle_program.h"
#include "video_core/renderer_vulkan/nvn/nvn_draw_plan.h"
#include "video_core/renderer_vulkan/nvn/nvn_draw_resources.h"
#include "video_core/renderer_vulkan/nvn/nvn_diag_textures.h"
#include "video_core/renderer_vulkan/nvn/nvn_handle_storage_memo.h"
#include "video_core/renderer_vulkan/nvn/nvn_impl.h"
#include "video_core/renderer_vulkan/nvn/nvn_pass_state.h"
#include "video_core/renderer_vulkan/nvn/nvn_vertex_stage.h"
#include "video_core/upscaler.h"
#include "video_core/renderer_vulkan/nvn/nvn_pipeline_cache.h"

namespace VideoCommon::NvnDrawProbe {
struct DumpTicket;
}

namespace Vulkan::Nvn {

inline constexpr u32 BIND_STAGES = 8;
inline constexpr u32 DRIVER_BANK_SIZE = VideoCommon::Nvn::DriverBankBytes;
inline constexpr u32 MESH_DRAW_MODE = ~0u;

[[nodiscard]] bool CanBindAsTypedPlaceholder(const Storage& storage, Shader::TextureType type,
                                             bool is_image, bool maintenance5);

struct BufferBinding {
    u64 address{};
    u64 size{};
};

struct StageBindings {
    std::array<BufferBinding, 32> uniform{};
    std::array<BufferBinding, 32> storage{};
    std::array<u64, 64> combined{};
    std::array<u64, 128> separate_texture{};
    std::array<u64, 128> separate_sampler{};
    std::array<u64, 32> image{};
    u64 program_serial{};
};

struct TargetBinding {
    VC::RenderTargetRef ref{};
    VC::RenderTargetRef game_ref{};
    std::shared_ptr<Texture> texture;
    bool alias{false};
    std::shared_ptr<Texture> native;
};

struct MirrorUploadSpan {
    Pool* pool;
    u64 offset;
    u64 size;
};

struct DebugBufferCopy {
    VkBuffer buffer{};
    u64 offset{};
    u64 size{};
    size_t index{};
};

class DrawHost {
public:
    virtual ~DrawHost() = default;
    virtual Context::Impl& HostImpl() = 0;
    virtual InFlight& HostFlight() = 0;
    virtual vk::CommandBuffer HostCmd() = 0;
    virtual void HostFlushBarrier() = 0;
    virtual void HostBarrierBeforePass() = 0;
    virtual void HostMarkWritten() = 0;
    virtual void HostMarkPassWritten(bool has_color, bool has_depth, bool shader_writes) {
        if (has_color || has_depth || shader_writes) {
            HostMarkWritten();
        }
    }
    virtual void HostMarkTransferWritten() {
        HostMarkWritten();
    }
    [[nodiscard]] virtual u32 HostBarrierMerge() const {
        return 0;
    }
    virtual void HostBeginBufferOp(std::span<const BufferAccess> accesses) {
        static_cast<void>(accesses);
        HostFlushBarrier();
    }
    virtual void HostEndBufferOp() {
        HostMarkWritten();
    }
    virtual void HostMarkDispatchWritten() = 0;
    virtual void HostFlushBarrierBeforeDispatch() = 0;
    virtual void HostNeedHostReadBarrier() = 0;
    virtual void HostTransition(Storage& storage, VkImageLayout layout) = 0;
    virtual void HostTransitionMany(std::span<const std::pair<Storage*, VkImageLayout>> images,
                                    bool track_writes = true) = 0;
    virtual void HostNoteImageWrite(Storage& storage) = 0;
    virtual void HostNoteTouched(const std::shared_ptr<Storage>& storage) = 0;
    virtual bool HostEnsureContents(Storage& storage, bool will_overwrite,
                                    const char* caller = "DrawOrDispatch") = 0;
    virtual bool HostEnsureAttachmentContents(Storage& storage) = 0;
    virtual bool HostUpgradeImageCaps(Storage& storage, bool need_storage,
                                      bool need_unrestricted_formats) = 0;
    [[nodiscard]] virtual bool HostIsCpuReadablePool(const Storage& storage) const = 0;
    virtual bool HostNeedsCommands(Storage& storage, bool will_overwrite) = 0;
    virtual bool HostNeedsNativeUpdate(Storage& storage) = 0;
    virtual bool HostPrepareScaledTarget(Storage& native) = 0;
    virtual void HostMakeNativeCurrent(Storage& storage) = 0;
    virtual bool HostResolvePoolRange(u64 address, u64 size, Pool*& pool, u64& offset,
                                      std::string_view op) = 0;
    [[nodiscard]] virtual bool HostHasLinearWritebacks() const {
        return true;
    }
    virtual void HostUploadRange(Pool& pool, u64 offset, u64 size) = 0;
    virtual void HostUploadRanges(std::span<const MirrorUploadSpan> ranges) {
        for (const MirrorUploadSpan& range : ranges) {
            HostUploadRange(*range.pool, range.offset, range.size);
        }
    }
    virtual bool HostMirrorNeedsUpload(Pool& pool, u64 offset, u64 size) = 0;
    virtual bool HostMirrorHasPendingGpuWrites(Pool& pool, u64 offset, u64 size) {
        static_cast<void>(pool);
        static_cast<void>(offset);
        static_cast<void>(size);
        return true;
    }
    virtual void HostNotePoolWrite(Pool& pool, u64 offset, u64 size) = 0;
    virtual void HostNoteDirectPoolWrite(Pool& pool, u64 offset, u64 size) = 0;
    virtual void HostNoteMirrorWriteBack(Pool& pool, u64 offset, u64 size) = 0;
    virtual void HostNoteRawGlobalWrite(bool written_through = false) = 0;
    virtual void HostNoteShadowedWrite(const Pool& pool, u64 offset, u64 size) = 0;
    virtual void HostUnsupported(std::string_view op, const std::string& reason) = 0;
    virtual void HostFailed(std::string_view op, const std::string& reason) = 0;
    virtual bool HostBeginRenderCondition() {
        return true;
    }
    virtual void HostEndRenderCondition() {}
    [[nodiscard]] virtual bool HostConditional() const {
        return false;
    }
    virtual bool HostSuspendCondition() {
        return false;
    }
    virtual void HostResumeCondition() {}
    virtual void HostBeforeDraw() {}
    virtual void HostPassEnding() {}
    virtual void HostPassEnded() {}
    virtual void HostPauseCounting() {}
    [[nodiscard]] virtual bool HostReportPending(const Pool& pool, u64 offset, u64 size,
                                                 bool ordered_only = false) {
        static_cast<void>(pool);
        static_cast<void>(offset);
        static_cast<void>(size);
        static_cast<void>(ordered_only);
        return false;
    }
    [[nodiscard]] virtual bool HostReportsPending() {
        return false;
    }
    [[nodiscard]] virtual bool HostOrderedReportsPending() {
        return false;
    }
    virtual void HostMarkReportsOrdered() {}
    virtual void HostResolveCounterBatch() {}
    [[nodiscard]] virtual std::span<const u64> HostRecordsAhead() {
        return {};
    }
    [[nodiscard]] virtual std::span<const std::vector<u64>> HostFollowingLists() {
        return {};
    }
    virtual void HostDumpImage(Storage& storage, u32 level, u32 layer, VkImageAspectFlags aspect,
                               Debug::PendingDump dump) {
        static_cast<void>(storage);
        static_cast<void>(level);
        static_cast<void>(layer);
        static_cast<void>(aspect);
        static_cast<void>(dump);
    }
    virtual void HostDebugCaptureImage(Storage& storage, u32 level, u32 layer,
                                       VkImageAspectFlags aspect,
                                       std::shared_ptr<DebugCaptureFrame> frame, size_t index,
                                       size_t bytes) {
        static_cast<void>(storage);
        static_cast<void>(level);
        static_cast<void>(layer);
        static_cast<void>(aspect);
        static_cast<void>(bytes);
        if (frame) {
            frame->FailReadback(index);
        }
    }
    virtual void HostDebugCaptureBuffers(std::span<const DebugBufferCopy> copies,
                                         std::shared_ptr<DebugCaptureFrame> frame) {
        if (frame) {
            for (const DebugBufferCopy& copy : copies) {
                frame->FailReadback(copy.index);
            }
        }
    }
    virtual void HostDumpTexture(Storage& storage, const DiagTextures::Job& job) {
        static_cast<void>(storage);
        static_cast<void>(job);
    }
    [[nodiscard]] virtual bool HostUploadEarlySubmitDue() const {
        return false;
    }
    virtual void HostSubmitUploadPiece() {}
};

struct BufferRef {
    VkBuffer buffer{};
    u64 offset{};
    u64 range{};
    Pool* pool{};
    u64 pool_offset{};
    bool direct_imported{};
};

struct PreparedDraw {
    GraphicsPipeline* pipeline{};
    u32 host_topology{};
    bool quad_list{};
    bool quad_strip{};
    bool line_loop{};
};

struct IndexRange {
    u64 address{};
    u64 bytes{};
    u32 type{};
    bool uploaded{};
};

struct HostIndex {
    VkBuffer buffer{};
    u64 offset{};
    VkIndexType type{VK_INDEX_TYPE_UINT32};
};

class DrawContext {
public:
    DrawContext(Context::Impl& impl, u32 queue);
    ~DrawContext();

    void BeginSubmission(DrawHost& host, const VC::Submission& submission);
    void EndSubmission();

    void OnSegmentBegin(bool keep_shadows = false);
    void OnSegmentEnd();
    void OnPoolWrite(const Pool& pool, u64 offset, u64 size);
    void ForgetGpuWrites(u64 guest, u64 bytes);
    void OnCpuWrite(Pool& pool, u64 offset, u64 size);
    void OnEventWaitPassed(u64 event_address);

    bool Handle(const VC::RecordHeader* header);

    void EndPass(BreakCause cause = BreakCause::Other);
    [[nodiscard]] bool PassWroteBuffers() const noexcept {
        return pass_buffer_writes;
    }
    [[nodiscard]] bool PassOpen() const noexcept {
        return pass_open;
    }
    void DebugEndFrame();
    [[nodiscard]] static constexpr bool OpKeepsPass(VC::Op op) noexcept {
        using VC::Op;
        switch (op) {
        case Op::End:
        case Op::CallList:
        case Op::FenceSync:
        case Op::SignalEvent:
            return true;
        case Op::SetRenderTargets:
        case Op::Barrier:
        case Op::SetRenderCondition:
            return true;
        case Op::Dispatch:
        case Op::EvaluateDlss:
        case Op::ReportValue:
        case Op::ReportCounter:
        case Op::ResetCounter:
            return false;
        default:
            break;
        }
        const u16 value = static_cast<u16>(op);
        return value >= static_cast<u16>(Op::SetRenderTargets) &&
               value <= static_cast<u16>(Op::SetPatchSize);
    }

    bool PrepareDraw(u32 mode, u32 element_count, const IndexRange* index, PreparedDraw& out,
                     HostIndex& host_index);

    bool BindDescriptors(PipelineBase& pipeline, VkPipelineBindPoint bind_point);

    [[nodiscard]] const StageBindings& Bindings(u32 stage) const {
        return stages[stage];
    }
    [[nodiscard]] std::span<const u8> PushConstants(bool compute) const {
        return std::span{push_constants[compute ? 1 : 0]}.first(VC::PushConstantTableSize);
    }
    [[nodiscard]] const DrawCounters& Counters() const {
        return counters;
    }

    enum class TextureSource { Live, BindingsOnly };

    [[nodiscard]] TextureInfo QueryTexture(u32 stage, const VC::NvnHandleRecord& record,
                                           const VC::ComputeHandleTables* compute = nullptr) const;

    [[nodiscard]] std::string DescribeInputs(const PipelineBase* pipeline, bool compute) const;

    [[nodiscard]] std::unique_ptr<TextureOracle> FreezeOracle(
        u32 stage_mask, const VC::ComputeHandleTables* compute, TextureSource source) const;

    [[nodiscard]] BufferRef AllocArena(u64 size, u64 alignment, u8** pointer);
    [[nodiscard]] BufferRef TryCopyMirrorRangeToArena(Pool& pool, u64 pool_offset, u64 address,
                                                      u64 size, u64 alignment);

    enum class ShadowPolicy { Flush, Defer, Ignore };
    bool ResolveBuffer(u64 address, u64 size, bool write, BufferRef& out,
                       ShadowPolicy policy = ShadowPolicy::Flush);

    void FlushShadows();
    void FlushShadowsOverlapping(const Pool& pool, u64 offset, u64 size);
    [[nodiscard]] bool HasShadows() const noexcept {
        return !shadows.empty();
    }
    [[nodiscard]] bool HasInlineUpdates() const noexcept {
        return !inline_updates.empty();
    }
    [[nodiscard]] bool HasPendingClears() const noexcept {
        return pending_clears.Any();
    }
    void DiscardPendingClears() noexcept {
        pending_clears.Reset();
    }
    [[nodiscard]] bool InlineUpdatePending(u64 address, u64 size) const noexcept {
        if (inline_updates.empty() || address >= inline_end || address + size <= inline_begin) {
            return false;
        }
        return std::ranges::any_of(inline_updates, [&](const InlineUpdate& update) {
            return update.address < address + size && address < update.address + update.size;
        });
    }
    void NoteExtraRead(const BufferRef& ref, u64 size);
    void ResolveIndirectSource(BufferRef& ref, u64 size);
    [[nodiscard]] bool HasOverlappingShadow(const Pool& pool, u64 begin, u64 end) const noexcept;

    [[nodiscard]] std::optional<u32> ReadUniformWord(u32 stage, u32 slot, u32 byte_offset) const;

    [[nodiscard]] Context::Impl& GetImpl() {
        return impl;
    }
    [[nodiscard]] u64 WatchHint() const noexcept {
        return watch_hint;
    }
    [[nodiscard]] u64 WatchIndirectHint() const noexcept {
        return watch_indirect_hint;
    }
    [[nodiscard]] u64 TakePeekAddress() noexcept {
        return std::exchange(peek_address, 0);
    }
    u64 peek_address{0};
    u64 peek_chase_address{0};

private:
    struct InlineUpdate {
        u64 address{};
        u64 size{};
        const u8* data{};
        VkBuffer buffer{};
        u64 buffer_offset{};
    };
    struct InlineUniformCopy {
        u64 address{};
        u64 size{};
        u64 applied{};
        u64 tick{};
        u64 pool_generation{};
        u64 mapping_generation{};
        bool valid{};
        std::vector<u8> bytes;
        BufferRef result;
    };

    [[nodiscard]] std::optional<VkDescriptorBufferInfo> CachedUniformCopy(u64 address, u64 size,
                                                                          u64 current_seq);
    void ClearInlineUniformCopies() noexcept;
    void InvalidateInlineUniformCopies(const Pool& pool, u64 offset, u64 size) noexcept;
    void SetRenderTargets(const VC::RecordHeader* header);
    void ClearColor(const VC::ClearColorPayload& p);
    void ClearDepthStencil(const VC::ClearDepthStencilPayload& p);
    void SetStencil(const VC::SetStencilPayload& p);
    void BindState(const VC::RecordHeader* header);
    void BindVertexAttribs(const VC::RecordHeader* header);
    void BindVertexStreams(const VC::RecordHeader* header);
    void BindVertexBuffers(const VC::RecordHeader* header);
    void BindBuffers(const VC::RecordHeader* header, bool uniform);
    void BindHandles(const VC::RecordHeader* header, VC::Op op);
    void PushConstantsOp(const VC::RecordHeader* header);
    void UpdateUniformBuffer(const VC::RecordHeader* header);
    void Draw(const VC::DrawPayload& p);
    void OrderIndirectArguments(const BufferRef& args, u64 args_size, const BufferRef& count,
                                bool has_count, BufferRef* index);
    void DrawIndirect(const VC::DrawPayload& p);
    void DrawIndexedIndirect(const VC::DrawIndexedPayload& p);
    bool GenerateIndices(const PreparedDraw& prepared, const IndexRange* source, u32 first,
                         u32 count, s32 base_vertex, HostIndex& out, u32& out_count);
    void DrawIndexed(const VC::DrawIndexedPayload& p);
    void DrawMeshTasks(const VC::DrawMeshTasksPayload& p);
    void DrawMeshTasksIndirect(const VC::DrawMeshTasksPayload& p);
    void SetProgram(const VC::BindProgramPayload& p);

    struct Shadow {
        Pool* pool;
        u64 begin;
        u64 end;
        VkBuffer buffer;
        u64 offset;
        bool mirror{false};
        VkBuffer snapshot{};
        u64 snapshot_offset{};
        bool snapshot_pending{false};
        VkBuffer home{};
        u64 home_offset{};
    };
    static constexpr size_t MAX_LIVE_SHADOWS = 128;
    struct ShadowDecision {
        std::bitset<MAX_LIVE_SHADOWS> flush_mask{};
        bool flush_needed{false};
        bool need_outside_pass{false};
        bool any{false};
    };
    [[nodiscard]] ShadowDecision ClassifyShadows(DrawPlan& plan);
    void ApplyShadows(DrawPlan& plan, bool allow_create);
    [[nodiscard]] size_t FindShadow(const Pool& pool, u64 begin, u64 end) const;
    [[nodiscard]] bool ShadowIsAloneIn(const DrawPlan& plan,
                                       const DrawPlan::RangeUse& candidate) const;
    bool AllocShadow(u64 size, u64 begin, VkBuffer& buffer, u64& offset);
    bool CreateShadow(DrawPlan& plan, const DrawPlan::RangeUse& use);
    void FlushShadow(size_t index, std::atomic<u64> DrawCounters::*cause);
    struct ShadowCopyBatch {
        explicit ShadowCopyBatch(DrawContext& context_) : context{context_} {
            ++context.shadow_batch_depth;
        }
        ~ShadowCopyBatch() {
            --context.shadow_batch_depth;
            if (context.shadow_batch_copied) {
                context.shadow_batch_copied = false;
                context.host->HostMarkWritten();
            }
        }
        ShadowCopyBatch(const ShadowCopyBatch&) = delete;
        ShadowCopyBatch& operator=(const ShadowCopyBatch&) = delete;
        DrawContext& context;
    };
    void MarkShadowCopy();
    void EndShadowCopy();
    u32 shadow_batch_depth{0};
    bool shadow_batch_copied{false};
    void ApplyMirrors(DrawPlan& plan, bool allow_create);
    void RecordMirrorCopies(bool before_vertex_input = false);
    void PrefetchMirrors();
    void RecordShadowSnapshots();
    [[nodiscard]] bool MirrorSnapshot(u64 begin, u64 size, Shadow& entry);
    void WriteBackMirrorEntries(std::span<const Shadow> entries, std::atomic<u64> DrawCounters::*cause);
    std::vector<Shadow> shadows;
    static constexpr u8 NO_SHADOW = MAX_LIVE_SHADOWS;
    struct ShadowBucket {
        u8 first{NO_SHADOW};
        u8 last{NO_SHADOW};
    };
    mutable std::array<ShadowBucket, 128> shadow_buckets{};
    mutable std::array<u8, MAX_LIVE_SHADOWS> shadow_next{};
    mutable size_t indexed_shadows{};
    mutable std::array<u64, 2> occupied_shadow_buckets{};
    u64 shadow_revision{};
    void AddShadow(const Shadow& shadow) {
        if (shadows.empty()) {
            indexed_shadows = 0;
        }
        ++shadow_revision;
        shadows.push_back(shadow);
    }
    [[nodiscard]] u8 FirstShadow(const Pool& pool) const;
    [[nodiscard]] bool MayHaveShadow(const Pool& pool) const {
        return FirstShadow(pool) != NO_SHADOW;
    }
    std::vector<DrawPlan::RangeUse> extra_uses;
    std::set<std::tuple<u64, u64, u64>> shadow_logged;
    std::set<std::tuple<u64, u64, u64>> host_write_logged;
    struct MirrorCopy {
        Pool* pool;
        u64 begin;
        u64 end;
    };
    std::vector<MirrorCopy> mirror_copies;
    std::vector<std::pair<u64, u64>> mirror_runs;
    std::vector<VkBufferCopy> mirror_regions;

    void Dispatch(const VC::DispatchPayload& p);
    void PrefetchBoundCompute(u64 skip_hash);
    [[nodiscard]] bool PrefetchMovieProgram(u64 hash, const VC::ProgramDesc& program,
                                            const VC::NvnControl& control);
    void TimeMovieNetwork(bool end);

    struct UpscaleImage {
        Texture* texture{};
        u32 level{};
        u32 layer{};
        VkFormat format{VK_FORMAT_UNDEFINED};
        u32 x{};
        u32 y{};
    };
    struct UpscaleJob {
        UpscaleImage input;
        UpscaleImage output;
        VideoCore::Upscaler::Rect input_rect;
        VideoCore::Upscaler::Rect output_rect;
        UpscaleImage depth;
        UpscaleImage motion_vectors;
        std::shared_ptr<CameraMotionPass::Target> camera_motion;
        UpscaleImage bias;
        UpscaleImage exposure;
        bool host_inputs{};
        float jitter[2]{};
        float motion_scale[2]{1.0f, 1.0f};
        float pre_exposure{1.0f};
        bool reset{};
        bool depth_inverted{};
        bool hdr_color{};
        bool auto_exposure{};
        bool motion_vectors_jittered{};
        u32 motion_width{};
        u32 motion_height{};
        bool game_dlss{};
        bool prefer_dlss{};
        bool prefer_bilinear{};
        u32 viewport{};
        u32 game_method{};
        u32 game_preset{};
        bool decode_srgb{};
    };
    bool UpscaleNetwork(const VideoCore::Upscaler::Rect& input_rect,
                        const VideoCore::Upscaler::Rect& output_rect, u32 output_id,
                        bool decodes_srgb);
    [[nodiscard]] bool WantsCameraMotion() const;
    bool PrepareCameraMotion(UpscaleJob& job, bool scaled, std::shared_ptr<Texture>& depth);
    bool UpscaleMovieNetwork(Texture& input, Texture& output);
    [[nodiscard]] VideoCore::Upscaler::Backend SelectedUpscaleBackend(
        Settings::Upscaler requested) const;
    [[nodiscard]] bool NetworkReplacementWanted() const;
    void NoteComputeChain(const VC::DescriptorLayout& layout);
    [[nodiscard]] bool ComputeProgramUsesTensorMath(u64 hash, const std::vector<u8>& code,
                                                    u32 instruction_bytes);
    [[nodiscard]] bool ComputeProgramDecodesSrgb(u64 hash, const std::vector<u8>& code,
                                                 u32 instruction_bytes);
    [[nodiscard]] bool UpscaleTwinOf(Texture& texture, u32 level, std::shared_ptr<Texture>& out,
                                     const char** why = nullptr);
    void EvaluateDlssOp(const VC::EvaluateDlssPayload& p);
    bool RunUpscale(const UpscaleJob& job, const char*& stage);
    bool EvaluateDlss(const UpscaleJob& job, bool dlaa,
                      const VideoCore::Upscaler::Rect* input_rect_override = nullptr);
    bool EvaluateFsr3(const UpscaleJob& job,
                      const VideoCore::Upscaler::Rect* input_rect_override = nullptr);
    bool UpscaleWithoutDlss(const UpscaleJob& job, bool use_fsr);
    bool UpscaleDecodeSrgb(const UpscaleJob& job, VkImageView source_view,
                           const VideoCore::Upscaler::Rect& source_rect,
                           VkExtent2D source_extent);
    void FillComputeBank(const VC::ComputeDriverLayout& layout, u8* out) const;

    bool BeginPass(bool read_only_depth = false);
    struct AttachmentShape {
        ViewKey key;
        VkExtent2D extent;
        u32 layer_count;
        VkFormat format;
    };
    bool ShapeOf(const TargetBinding& target, bool is_depth, AttachmentShape& out);
    [[nodiscard]] bool IsBoundTarget(const Storage* storage) const;
    [[nodiscard]] bool TargetOverlapsView(const Storage& storage, const ViewKey& key) const;
    void RecordFeedbackCopies(DrawPlan& plan);
    void PruneFreshFeedback(DrawPlan& plan);
    void FlushInlineUpdates();

    [[nodiscard]] std::optional<VkDescriptorBufferInfo> SnapshotUniform(size_t index, u64 address,
                                                                        u64 size);
    [[nodiscard]] bool ReadSnapshotBytes(u64 address, void* out, u64 size) const;
    UniformSnapshotView usnap;

    [[nodiscard]] VkRect2D ClearRect() const;
    [[nodiscard]] bool TargetNativeExtent(VkExtent2D& out) const;
    [[nodiscard]] bool ScissorCoversFullTarget(VkExtent2D native_extent) const;
    void FlushPendingClears(BreakCause cause);
    bool MaskedColorClear(const VC::ClearColorPayload& p, VkRect2D rect, bool gated);
    bool MaskedStencilClear(const VC::ClearDepthStencilPayload& p, VkRect2D rect, bool gated);
    [[nodiscard]] RenderPassKey MakePassKey() const;
    [[nodiscard]] std::optional<RenderPassKey> LookaheadPassKey(
        const VC::RecordHeader* header) const;
    [[nodiscard]] bool TargetsUsable() const;
    [[nodiscard]] bool NamesNoTarget() const;
    [[nodiscard]] std::string DescribeUnusableTargets() const;

    struct PipelineLookahead {
        u64 skip_key;
        RenderPassKey targets;
    };
    std::shared_ptr<GraphicsPipeline> ResolvePipeline(u32 mode, u32 element_count,
                                                      bool& awaiting_async,
                                                      const PipelineLookahead* lookahead = nullptr);
    void PrefetchUpcomingGraphics(u32 current_mode, u64 current_key, u64 skip_compute_hash = 0,
                                  size_t new_programs = 0);
    [[nodiscard]] VkViewport HostViewport(u32 index) const;
    [[nodiscard]] u32 DepthMode() const;
    void NoteCameraMotion(u32 mode);
    void ApplyDynamicState(const GraphicsPipeline& pipeline);

    bool BuildDescriptors(PipelineBase& pipeline, DrawPlan& plan, bool graphics);
    bool PrepareOutsidePass(DrawPlan& plan);
    struct BindlessState {
        bool failed{false};
        vk::DescriptorSetLayout layout;
        vk::DescriptorPool pool;
        VkDescriptorSet set{VK_NULL_HANDLE};
        struct WrittenEntry {
            VkImageView view{VK_NULL_HANDLE};
            VkImageLayout layout{VK_IMAGE_LAYOUT_UNDEFINED};
            bool operator==(const WrittenEntry&) const = default;
        };
        std::array<VkImageView, Shader::BINDLESS_BINDING_COUNT> dummy{};
        std::array<std::vector<WrittenEntry>, Shader::BINDLESS_BINDING_COUNT> written;
        std::vector<VkSampler> written_samplers;
        struct Entry {
            u64 serial{};
            const std::shared_ptr<Texture>* texture{};
            const Storage* storage{};
            std::weak_ptr<Storage> storage_ref;
            u32 image_gen{};
            VkFormat format{};
            VkImageLayout layout{};
            bool ready{};
            bool any{};
        };
        std::vector<Entry> entries;
        std::vector<u64> synced_serials;
        VC::IdSnapshot synced_texture_snapshot;
        VC::IdSnapshot synced_sampler_snapshot;
        size_t synced_texture_size{0};
        size_t synced_sampler_size{0};
        u64 entries_epoch{};
        u64 storage_change_epoch{1};
        u64 synced_samplers_epoch{0};
        u64 synced_seq{~u64{0}};
        const void* synced_textures{};
        const void* synced_samplers{};
        u32 synced_count{};
        u32 synced_sampler_count{};
        u32 sync_logs{};
        struct SlotList {
            static constexpr u32 EMPTY = ~u32{0};
            u32 single{EMPTY};
            std::vector<u32> extra;
            void Add(u32 id) {
                if (single == EMPTY) {
                    single = id;
                } else {
                    extra.push_back(id);
                }
            }
            void Remove(u32 id) {
                if (single == id) {
                    if (!extra.empty()) {
                        single = extra.back();
                        extra.pop_back();
                    } else {
                        single = EMPTY;
                    }
                    return;
                }
                for (size_t i = 0; i < extra.size(); ++i) {
                    if (extra[i] == id) {
                        extra[i] = extra.back();
                        extra.pop_back();
                        return;
                    }
                }
            }
            [[nodiscard]] bool Empty() const noexcept {
                return single == EMPTY;
            }
            void AppendTo(std::vector<u32>& out) const {
                if (single != EMPTY) {
                    out.push_back(single);
                    if (!extra.empty()) {
                        out.insert(out.end(), extra.begin(), extra.end());
                    }
                }
            }
        };
        std::unordered_map<const Storage*, SlotList> storage_slots;
        std::unordered_map<u64, SlotList> serial_slots;
        std::vector<u32> retry_slots;
        bool dirty{false};
        u64 prime_seq{~u64{0}};
        u64 prime_bytes{};
        u32 prime_count{};
        struct PrimeMemory {
            u64 budget;
            u64 used;
            u64 storage_bytes;
        };
        std::optional<PrimeMemory> prime_memory;
        std::vector<u32> unprimed_slots;
        std::vector<u8> unprimed_queued;
        u32 requested_types_mask{0};
        bool types_mask_dirty{false};
        u32 prime_paused_logs{0};
        u32 primed_total{};
    } bindless;
    bool BindlessReady();
    void BindlessSync(bool force = false, DrawPlan* plan = nullptr);
    void BindlessPrime(DrawPlan& plan);
    bool BindlessPrepare(DrawPlan& plan, u32 types_mask = ~u32{0});
    void BindlessBind(PipelineBase& pipeline, VkPipelineBindPoint bind_point);
    static void BindlessDetachEntry(BindlessState& state, u32 id);
    static void BindlessAttachEntry(BindlessState& state, u32 id, u64 serial,
                                    const std::shared_ptr<Texture>* texture_node,
                                    const std::shared_ptr<Storage>& storage_sp, u32 image_gen,
                                    VkFormat format, VkImageLayout layout, bool ready, bool any);
    void FinishImages(DrawPlan& plan);
    bool PushPlan(PipelineBase& pipeline, DrawPlan& plan, VkPipelineBindPoint bind_point);
    VkDescriptorSet AllocateSet(VkDescriptorSetLayout layout);
    [[nodiscard]] std::optional<u32> ReadHandleWord(u32 stage, const VC::HandleRef& ref,
                                                    VC::HandleWordKind kind =
                                                        VC::HandleWordKind::Texture) const;
    [[nodiscard]] std::optional<u32> ReadBindingHandleWord(const VC::DescriptorLayout& layout,
                                                           const VC::DescriptorBinding& binding,
                                                           const VC::HandleRef& ref,
                                                           VC::HandleWordKind kind,
                                                           u32 element = 0) const;
    [[nodiscard]] BufferBinding ResolveStorageBinding(const VC::DescriptorBinding& binding,
                                                      u32 element) const;
    mutable HandleStorageMemo<VC::HandleProgramBuffer> handle_storage_memo;
    struct TextureSlot {
        u32 id{~0u};
        TextureInfo info{};
        u64 serial{};
        std::shared_ptr<Texture> texture;
    };
    [[nodiscard]] const TextureSlot& LookupTexture(u32 id) const;
    [[nodiscard]] const std::shared_ptr<Texture>& TextureOfId(u32 id) const;
    mutable std::array<TextureSlot, 4096> texture_slots{};
    u64 texture_slots_cleaned_epoch{0};
    [[nodiscard]] u64 SamplerSerialOfId(u32 id) const;
    void NoteFallback(bool graphics, DescReason reason, const std::string& detail = {});
    void LogUnboundStorage(bool graphics, const PipelineBase& pipe,
                           const VC::DescriptorBinding& binding, u32 slot,
                           const BufferBinding& resolved);
    std::set<std::tuple<u64, u32, u32, u32>> unbound_logged;
    u64 watch_hint{0};
    u64 watch_indirect_hint{0};
    u32 log_backing_dispatches{};
    std::string dbg_notes;

    Context::Impl& impl;
    DrawResources& resources;
    u32 queue;
    DrawHost* host{};
    const VC::Submission* submission{};

    std::array<TargetBinding, MAX_COLOR_TARGETS> color_targets{};
    TargetBinding depth_target{};
    u32 color_target_count{};
    std::array<VC::ViewportRect, MAX_VIEWPORTS> viewports{};
    std::array<VC::ScissorRect, MAX_VIEWPORTS> scissors{};
    std::array<VC::DepthRange, MAX_VIEWPORTS> depth_ranges{};
    std::array<f32, 2> viewport_jitter{};
    u32 viewports_set{};
    u32 scissors_set{};
    std::array<StageBindings, BIND_STAGES> stages{};
    struct CachedBuffer {
        BufferRef ref;
        u64 pool_gen{~u64{0}};
        u64 mapping_gen{~u64{0}};
        u64 alias_gen{~u64{0}};
        u64 address{};
        u64 binding_size{};
        size_t snapshot_index{UniformSnapshotView::npos};
    };
    std::array<std::array<CachedBuffer, 32>, BIND_STAGES> uniform_cache{};
    std::array<std::array<CachedBuffer, 32>, BIND_STAGES> storage_cache{};
    std::array<CachedBuffer, 128> indirect_storage_cache{};
    u32 texture_pool_base{};
    u32 sampler_pool_base{};
    std::array<std::vector<u32>, 2> pool_bases_logged;
    std::set<u64> incompatible_logged;
    std::set<u64> placeholder_logged;
    GraphicsFixedState fixed{};
    std::array<VC::BufferRange, MAX_VERTEX_STREAMS> vertex_buffers{};
    std::array<CachedBuffer, MAX_VERTEX_STREAMS + 1> vertex_cache{};
    struct StencilFace {
        u32 value_mask{0xFF};
        u32 write_mask{0xFF};
        u32 reference{0};
    };
    std::array<StencilFace, 2> stencil{};
    f32 blend_color[4]{};
    f32 polygon_offset[3]{};
    f32 line_width{1.0f};
    std::array<std::array<u8, VC::PushConstantBankSize>, 2> push_constants{};
    std::vector<InlineUpdate> inline_updates;
    u64 inline_begin{};
    u64 inline_end{};
    std::vector<InlineUniformCopy> inline_uniform_copies;
    u64 inline_uniform_copy_tick{};
    struct PendingClears {
        u8 color_mask{};
        bool clear_depth{};
        bool clear_stencil{};
        std::array<VkClearColorValue, MAX_COLOR_TARGETS> color{};
        f32 depth{};
        u32 stencil{};
        [[nodiscard]] bool Any() const noexcept {
            return color_mask != 0 || clear_depth || clear_stencil;
        }
        void Reset() noexcept {
            color_mask = 0;
            clear_depth = false;
            clear_stencil = false;
        }
    } pending_clears;
    std::array<u32, 3> compute_groups{};
    std::array<u32, 3> compute_thread_group{};
    std::shared_ptr<Texture> movie_network_input;
    u32 movie_network_skip{};

    struct {
        VkRenderPass pass{};
        VkFramebuffer handle{};
        VkExtent2D extent{};
        u32 layers{};
        std::array<VkImageView, MAX_COLOR_TARGETS + 1> views{};
        u32 count{};
        u64 epoch{};
        u64 retained_seq{~u64{0}};
    } last_framebuffer;
    struct FramebufferKey {
        VkRenderPass pass{};
        VkExtent2D extent{};
        u32 layers{};
        u32 count{};
        std::array<VkImageView, MAX_COLOR_TARGETS + 1> views{};
        [[nodiscard]] bool operator==(const FramebufferKey& o) const noexcept {
            return pass == o.pass && extent.width == o.extent.width &&
                   extent.height == o.extent.height && layers == o.layers && count == o.count &&
                   views == o.views;
        }
    };
    struct FramebufferKeyHash {
        size_t operator()(const FramebufferKey& k) const noexcept {
            u64 h = static_cast<u64>(std::hash<VkRenderPass>{}(k.pass));
            auto mix = [&](u64 v) {
                h ^= v + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
            };
            mix((static_cast<u64>(k.extent.width) << 32) | k.extent.height);
            mix((static_cast<u64>(k.layers) << 32) | k.count);
            for (u32 i = 0; i < k.count; ++i) {
                mix(static_cast<u64>(std::hash<VkImageView>{}(k.views[i])));
            }
            return static_cast<size_t>(h);
        }
    };
    struct CachedFramebuffer {
        std::shared_ptr<vk::Framebuffer> fb;
        u64 last_used_seq{};
        u64 last_retained_seq{~u64{0}};
    };
    static constexpr size_t FRAMEBUFFER_CACHE_MAX = 128;
    u64 framebuffer_cache_epoch{0};
    std::unordered_map<FramebufferKey, CachedFramebuffer, FramebufferKeyHash> framebuffer_cache;
    mutable bool pass_key_valid{false};
    mutable RenderPassKey cached_pass_key{};
    bool pass_open{false};
    VkRenderPass pass_render_pass{VK_NULL_HANDLE};
    u32 pass_color_attachments{0};
    VkSampleCountFlagBits pass_samples{VK_SAMPLE_COUNT_1_BIT};
    bool pass_read_only_depth{};
    bool pass_has_color{false};
    bool pass_has_depth{false};
    void NoteFlipTarget(const std::shared_ptr<Storage>& storage, VkImageLayout sampled_layout);
    FlipTargetList<Storage> flip_targets;
    std::vector<std::pair<Storage*, VkImageLayout>> transition_scratch;
    FeedbackEpoch render_target_epoch;
    bool pass_shader_writes{false};
    bool pass_buffer_writes{false};
    PassReadTracker pass_reads;
    [[nodiscard]] bool WritesOrderedPassReads(const DrawPlan& plan) const;
    void NotePassReads(const DrawPlan& plan);
    void NoteIndirectReads(const BufferRef* args, u64 args_size, const BufferRef* count);
    bool targets_dirty{true};
    bool pipeline_dirty{true};
    bool vertex_dirty{true};
    VertexInput vertex_input;
    u32 vertex_input_read{};
    u64 vertex_input_types{};
    bool vertex_layout_dirty{true};
    bool vertex_input_set{false};
    std::vector<std::string> vertex_issues;
    u32 dynamic_dirty{~0u};
    u32 last_mode{~0u};
    u32 last_viewport_count{0};
    bool last_viewport_lower_left{};
    VkPipeline bound_pipeline{VK_NULL_HANDLE};
    bool fixed_state_set{false};
    DynamicFixedState fixed_state;
    bool patch_control_points_set{false};
    u32 bound_patch_control_points{0};
    bool blend_state_set{false};
    DynamicBlendState blend_state;
    bool alpha_to_coverage_set{false};
    bool bound_alpha_to_coverage{false};
    PassBoundState bound_state;
    struct StagedRange {
        u64 size;
        VkBuffer buffer;
        u64 offset;
        u64 pool_serial;
        u64 source_address;
        bool mirror{};

        [[nodiscard]] bool Matches(const Pool& pool, u64 pool_offset) const {
            return pool_serial == pool.serial && source_address == pool.address + pool_offset;
        }
    };
    Common::unordered_map<u64, StagedRange> staged_vertex;
    StagedVertexPages staged_pages;
    void ClearStagedVertex() {
        staged_vertex.clear();
        staged_pages.Clear();
        stage_covered_end = nullptr;
    }
    struct StageOutcome {
        VtxCov reason;
        u64 size;
    };
    std::unordered_map<u64, StageOutcome> stage_outcomes;
    VtxCov stage_unscanned{VtxCov::NotScanned};
    const u64* stage_covered_begin{};
    const u64* stage_covered_end{};
    VertexStageScan stage_scan;
    std::vector<VertexStageSource> stage_sources;
    std::vector<VertexStageSpan> stage_spans;
    struct StagedSpan {
        VkBuffer buffer;
        u64 offset;
    };
    std::vector<StagedSpan> stage_span_dst;
    struct StageCopy {
        const Pool* source;
        VkBuffer destination;
        VkBufferCopy region;
    };
    std::vector<StageCopy> stage_copies;
    struct StageRun {
        size_t begin;
        size_t end;
        bool shader;
        u64 window_base;
        u64 window_range;
        u32 first_task;
        u32 task_count;
    };
    std::vector<StageRun> stage_runs;
    std::vector<VertexStageTask> stage_tasks;
    std::vector<VkBufferCopy> stage_regions;
    [[nodiscard]] bool StagedMirrorCurrent(const StagedRange& staged, Pool& pool, u64 offset,
                                           u64 size);
    void StageVertexRanges();
    void VtxCovNoteScan(std::span<const u64> ahead);
    VtxCov VtxCovServeOrMiss(BufferRef& ref, u64 address, u64 size, bool indirect_index,
                             const DrawPlan& plan, VtxCov found);
    std::vector<PassBoundState::WriteSig> scratch_write_sigs;
    u32 feedback_logged{0};
    std::vector<PassBoundState::ImageSig> scratch_image_sigs;
    std::shared_ptr<GraphicsPipeline> pipeline;
    [[nodiscard]] const DescriptorView& ViewOf(Texture& texture, const Storage& s,
                                                Shader::TextureType type, bool is_image);
    struct SamplerSlot {
        u32 id{~0u};
        u64 serial{};
        u64 epoch{};
        VkSampler plain{};
        VkSampler boosted{};
    };
    std::array<SamplerSlot, 256> sampler_slots{};
    [[nodiscard]] VkSampler SamplerOf(u32 id, u64 serial, bool boosted);
    struct PipelineMemo {
        std::array<u64, GRAPHICS_STAGE_COUNT> programs{};
        GraphicsFixedState state{};
        RenderPassKey targets{};
        std::shared_ptr<GraphicsPipeline> pipeline;
        std::array<u64, BIND_STAGES> query_handle_gen{};
        u64 query_sub_seq{~u64{0}};
        u64 query_tex_epoch{~u64{0}};
    };
    struct PipelineSet {
        static constexpr size_t Ways = 4;
        std::array<u64, Ways> tags{};
        std::array<u64, Ways> used{};
        std::array<PipelineMemo, Ways> entries;
    };
    std::vector<PipelineSet> pipeline_memo;
    u64 memo_clock{};
    void ResetPipelineCache(u64 generation);
    struct QueryCache {
        u64 sub_seq{~u64{0}};
        u64 tex_epoch{~u64{0}};
        std::array<u64, BIND_STAGES> handle_gen{};
    } query_cache;
    [[nodiscard]] bool MatchesTextures(const GraphicsPipeline& candidate,
                                       const TextureOracle& oracle) const;
    [[nodiscard]] bool QueriesValidFor(const GraphicsPipeline& candidate,
                                       const std::array<u64, BIND_STAGES>& cached_gen,
                                       u64 cached_sub_seq, u64 cached_tex_epoch) const noexcept;
    u64 shader_generation{};
    struct ComputeMemo {
        u64 serial{};
        u64 program_hash{};
        std::shared_ptr<ComputePipeline> pipeline;
    };
    std::array<ComputeMemo, 16> compute_memo;
    u64 bank_clock{0};
    u64 compute_uniform_gen{0};
    std::array<u64, BIND_STAGES> storage_gen{};
    std::array<u64, BIND_STAGES> handle_gen{};
    std::array<u64, 2> push_gen{};
    std::array<u32, 3> mesh_dims{};
    u32 mesh_first{};
    u64 mesh_draw_gen{};
    BufferRef mesh_indirect_bank{};
    u8* mesh_indirect_bank_cpu{};
    u32 mesh_indirect_dimensions{};
    struct BankCache {
        u64 seq{~u64{0}};
        u64 a{};
        u64 b{};
        u64 c{};
        const void* d{};
        u64 e{};
        u64 f{};
        u64 g{};
        u64 h{};
        BufferRef ref;
    };
    std::array<BankCache, BIND_STAGES> driver_banks;
    std::array<BankCache, BIND_STAGES> handle_banks;
    std::array<BankCache, 2> push_banks;
    struct ComputeBankCache {
        u64 seq{~u64{0}};
        u64 uniform_gen{};
        u64 storage_gen{};
        u64 handle_gen{};
        u64 push_gen{};
        u64 raw_gen{};
        const void* raw_device{};
        u64 coverage_ring{};
        u64 alias_gen{};
        std::array<u32, 3> groups{};
        VC::ComputeDriverLayout layout{};
        BufferRef ref;
    };
    ComputeBankCache compute_driver_bank;
    VkExtent2D framebuffer_extent{};
    VkExtent2D host_extent{};
    u32 framebuffer_layers{1};
    bool targets_scaled{false};
    Rescale::Factor target_scale{};
    [[nodiscard]] Rescale::Factor PassFactor() const noexcept {
        return targets_scaled ? target_scale : Rescale::Factor{};
    }
    void DecideTargetScale();
    void RevertTargetScale();
    [[nodiscard]] VkRect2D HostRect(VkRect2D guest) const;
    [[nodiscard]] std::shared_ptr<Texture> ScaledTextureFor(Texture& texture, bool graphics,
                                                            bool is_image, bool written);
    std::shared_ptr<vk::DescriptorPool> set_pool;
    u32 set_pool_used{};
    struct DescSetSlot {
        u64 seq{~u64{0}};
        u64 hash{};
        VkDescriptorSetLayout set_layout{VK_NULL_HANDLE};
        VkDescriptorSet set{VK_NULL_HANDLE};
        std::vector<PassBoundState::WriteSig> writes;
        std::vector<VkDescriptorBufferInfo> buffers;
        std::vector<PassBoundState::ImageSig> images;
    };
    std::vector<DescSetSlot> desc_set_cache;
    const GraphicsPipeline* last_kept{nullptr};
    const ComputePipeline* last_compute_kept{nullptr};
    u64 raw_noted_seq{~u64{0}};
    u64 raw_noted_generation{~u64{0}};
    u64 alias_noted_seq{~u64{0}};
    u64 alias_noted_generation{~u64{0}};
    DrawCounters& counters{resources.counters};
    std::vector<VkWriteDescriptorSet> scratch_writes;
    std::vector<VkDescriptorBufferInfo> scratch_buffers;
    std::vector<VkDescriptorImageInfo> scratch_images;
    std::vector<VkBufferView> scratch_views;
    std::vector<std::byte> scratch_template_data;
    std::vector<MirrorUploadSpan> mirror_upload_scratch;
    bool scratch_template_ok{false};
    struct TexelView {
        u64 address;
        u64 size;
        VkFormat format;
        VkBufferView view;
    };
    std::vector<TexelView> texel_views;
    u64 texel_views_seq{~u64{0}};
    [[nodiscard]] static bool IsUniformHandlePair(const VC::HandleRef& texture,
                                                  const VC::HandleRef& sampler) noexcept {
        return texture.source == VC::HandleSource::UniformBuffer &&
               sampler.source == VC::HandleSource::UniformBuffer;
    }
    [[nodiscard]] std::optional<u32> ReadUniformHandlePair(u32 stage, const VC::HandleRef& first,
                                                           const VC::HandleRef& second,
                                                           VC::HandleWordKind kind) const;
    [[nodiscard]] VkBufferView TexelBufferView(const Texture* texture);
    struct StorageTexelView {
        u64 address;
        u64 size;
        VkFormat format;
        VkBuffer buffer;
        u64 offset;
        VkBufferView view;
    };
    std::vector<StorageTexelView> storage_texel_views;
    std::vector<std::pair<BufferRef, u64>> storage_texel_writes;
    std::vector<std::pair<BufferRef, u64>> uniform_texel_reads;
    std::vector<std::pair<u64, u64>> storage_texel_written;
    std::map<u64, u64> gpu_write_ranges;
    static constexpr size_t RECENT_GPU_WRITES = 4096;
    std::array<std::pair<u64, u64>, RECENT_GPU_WRITES> recent_gpu_writes{};
    WrittenWords written_words;
    u64 storage_texel_views_seq{~u64{0}};
    [[nodiscard]] VkBufferView PoolTexelBufferView(const Texture* texture, BufferRef& ref,
                                                   u64& bytes, u64& guest,
                                                   VkFormatFeatureFlags feature,
                                                   DrawPlan* copy_plan = nullptr);
    [[nodiscard]] bool GpuWritten(u64 begin, u64 bytes) const;
    [[nodiscard]] bool InlineUpdateOverlaps(const BufferRef& ref, u64 guest, u64 bytes) const;
    [[nodiscard]] bool TexelBufferGpuWritten(const Texture& texture) const;
    [[nodiscard]] bool GpuWrittenRuns(const Texture& texture, u64 guest,
                                               u64 bytes) const;
    void NoteGpuWrite(u64 guest, u64 bytes);
    DrawPlan draw_plan;
    std::array<u32, 2> fallback_logged{};

    struct ProbeImage {
        std::shared_ptr<Storage> storage;
        u32 level;
        u32 layer;
        std::string path;
    };
    std::vector<ProbeImage> probe_images;
    void ProbeNoteImages(const std::string& prefix, u64 max_texels);
    void ProbeFlushImages();

    struct DebugTargetStat {
        u64 draws{};
        u64 indexed{};
        u64 passes{};
        u64 vertices{};
    };
    struct DebugState {
        u64 frame{~u64{0}};
        bool selected{false};
        u32 draw_log{};
        u32 dump_pass{};
        u32 dump_draw{};
        std::string dump_dir;
        std::filesystem::path report_pass;
        std::filesystem::path report_draw;
        u32 logged{};
        u32 draw_index{};
        u32 pass_index{};
        u32 pass_draws{};
        u32 dumped{};
        std::map<std::string, DebugTargetStat> targets;
        std::map<std::string, u64> break_reasons;
    } dbg;
    void DebugSync();
    void DebugFlushFrame();
    [[nodiscard]] std::string DebugTargetKey() const;
    void DebugOnPassBegin();
    void DebugOnPassEnd();
    void DebugOnDraw(u32 mode);
    void DebugReadbackIndirect(u64 address, const BufferRef& args, u32 bytes,
                               const BufferRef* count);
    [[nodiscard]] bool DebugDrawAllowed() const;
    [[nodiscard]] bool ProbeDraw(const PipelineBase& pipe, u32 mode, u32 element_count,
                                 const IndexRange* index,
                                 const std::array<BufferRef, MAX_VERTEX_STREAMS>& vertex,
                                 u32 used_streams, bool mesh);
    void ProbeDispatchDump(const VideoCommon::NvnDrawProbe::DumpTicket& ticket,
                           const PipelineBase& pipe, const VC::NvnControl& control,
                           const VC::DispatchPayload& p, const BufferRef* arguments, u64 hash,
                           bool skipped);
    void AppendBindingDump(std::string& text, const PipelineBase& pipe);
    void AppendSubmitHash(std::string& text, u64 address, u64 size) const;
public:
    struct CaptureTarget {
        std::shared_ptr<Storage> storage;
        u32 level{};
        u32 layer{};
        u32 slot{};
        bool stencil{};
    };

private:
    struct CapturePass {
        std::shared_ptr<DebugCaptureFrame> frame;
        u32 first_draw{};
        std::vector<CaptureTarget> targets;
        std::vector<u64> hashes;
        std::vector<u64> keys;
    };
    struct CaptureSampled {
        const DebugCaptureFrame* frame{};
        std::shared_ptr<Storage> storage;
        std::shared_ptr<Storage> game;
        u32 level{};
        u32 layer{};
        std::string base;
        std::string tags;
    };
    struct CaptureCall {
        u32 mode{};
        bool indexed{};
        bool mesh{};
        bool converted_indices{};
        s64 first{};
        u32 count{};
        s32 base_vertex{};
        u32 base_instance{};
        u32 instance_count{1};
        u32 index_type{};
        u64 index_address{};
        u64 indirect{};
        u64 count_address{};
        u32 max_draws{};
        u32 stride{};
        BufferRef args{};
        u64 args_size{};
        BufferRef count_ref{};
        std::array<u32, 3> mesh_groups{};
        u32 mesh_dims{};
        bool quads_converted{};
    };
    struct CaptureBuffer {
        std::shared_ptr<DebugCaptureFrame> frame;
        DebugBufferCopy copy;
    };
    std::optional<CapturePass> capture_pass;
    std::vector<CaptureSampled> capture_sampled;
    std::vector<CaptureBuffer> capture_buffers;
    CaptureCall capture_call;
    size_t capture_sampled_released{};
    u32 capture_sampled_index{};
    bool capture_preparing{};
    [[nodiscard]] bool CaptureWantsSampled() const;
    [[nodiscard]] std::vector<CaptureTarget> CaptureCurrentTargets() const;
    void CaptureOnPassBegin();
    void CaptureOnDraw(const PipelineBase& pipe, const IndexRange* index,
                       const BufferRef& index_ref,
                       const std::array<BufferRef, MAX_VERTEX_STREAMS>& vertex, u32 used_streams);
    void CaptureOnPassEnd(BreakCause cause);
    void CaptureBeforeDispatch(const PipelineBase& pipe, u64 hash, const VC::DispatchPayload& p,
                               const VC::NvnControl& control, const BufferRef* arguments);
    void CaptureDescriptorBuffers(const std::shared_ptr<DebugCaptureFrame>& frame,
                                  const PipelineBase& pipe, const std::string& owner,
                                  bool immediate);
    void CaptureBufferRange(const std::shared_ptr<DebugCaptureFrame>& frame, VkBuffer buffer,
                            u64 offset, u64 bound_size, const DebugBufferKey& key,
                            std::string tags);
    void CaptureFlushBuffers();
    void CaptureDropBuffers();
    [[nodiscard]] u64 CaptureNativeKey(DebugCaptureFrame& frame, u32 stage, u64 hash);
    [[nodiscard]] std::string CaptureBufferSource(const BufferRef& ref, VkBuffer bound,
                                                  const char* copied) const;
    void CaptureFlushPass();
    void CaptureNoteSampled();
    void CaptureFlushSampled();
    void CaptureOnDispatch(u64 hash);
    void CaptureImage(const std::shared_ptr<DebugCaptureFrame>& frame, Storage& storage,
                      const Storage* game, u32 level, u32 layer, bool stencil_plane, bool sampled,
                      std::string base, std::string tags);
    struct DiagPending {
        std::shared_ptr<Storage> storage;
        DiagTextures::Job job;
    };
    std::vector<DiagPending> diag_textures;
    bool diag_bindings{false};
    size_t diag_hold{~size_t{0}};
    void DiagNoteTextures();
    void DiagFlushTextures();

    VideoCommon::PathDiff::Selector pathdiff_selector;
    [[nodiscard]] std::optional<InFlight::PathDiff> PathDiffBegin(
        const PipelineBase& pipe, bool graphics, const std::array<u64, STAGE_COUNT>& stage_hashes,
        const BufferRef* indirect, u32 indirect_size);
    void PathDiffEnd(InFlight::PathDiff&& pending);
    [[nodiscard]] std::vector<u8> PathDiffUniformBytes(u64 address, u64 size) const;
    void PathDiffTextures(const PipelineBase& pipe, bool graphics,
                          VideoCommon::PathDiff::Capture& capture);
    struct DebugCall {
        u32 count{};
        u32 instances{};
        s64 first{};
        bool indexed{};
        u64 index_address{};
        u64 indirect{};
        u32 args[5]{};
        bool args_read{};
        u64 count_address{};
        u32 max_draws{};
        u32 stride{};
        s32 args_backing{-1};
        u32 args_flags{};
    } dbg_call;

    [[nodiscard]] GpuProf::Flight* ProfFlight() const {
        return impl.gpu_profiler ? host->HostFlight().gpu_prof.get() : nullptr;
    }
    struct ProfPass {
        u32 begin{GpuProf::NONE};
        u32 last{GpuProf::NONE};
        u32 draws{0};
        u32 split{0};
        u64 units{0};
        GpuProf::Tag tag;
        bool draw_open{false};
        GpuProf::Tag draw_tag;
        u64 draw_units{0};
    } prof_pass;
    bool prof_zero_size{false};
    u64 prof_units{0};
    void ProfBeginPass(const RenderPassKey& key, VkExtent2D extent, u32 layers, u32 samples);
    void ProfOnDraw();
    void ProfCloseDraw(GpuProf::Flight& prof);
    void ProfAfterEndPass(GpuProf::Flight& prof);
    [[nodiscard]] u64 ProfStageHash(u32 stage) const;

    CostSplit::Recorder* const costsplit;
    CostSplit::Mode cs_mode{CostSplit::Mode::Count};
    CostSplit::Mode cs_draw_mode{CostSplit::Mode::Base};
    bool cs_measured{false};
    std::chrono::steady_clock::time_point cs_start;
    u32 cs_pass_draws{0};
    u32 cs_draw_index{0};
    VkPipelineLayout cs_pushed_layout{VK_NULL_HANDLE};
    u32 cs_bound_streams{0};
    bool cs_index_bound{false};
    vk::Buffer cs_ring;
    u64 cs_ring_used{0};
    bool cs_ring_failed{false};
    struct CostSplitWork {
        DrawContext* context;
        bool dispatch;
        bool recorded{false};
        ~CostSplitWork() {
            if (context != nullptr) {
                context->CostSplitEnd(dispatch, recorded);
            }
        }
    };
    DrawContext* CostSplitBeginDraw();
    DrawContext* CostSplitBeginDispatch(u64 program);
    void CostSplitEnd(bool dispatch, bool recorded);
    void CostSplitOnPass();
    void CostSplitNote(CostSplit::Data data, const BufferRef& ref, u64 size, bool arena = false);
    bool CostSplitToRing(CostSplit::Data data, BufferRef& ref, u64 address, u64 size);
    void CostSplitClamped();
    [[nodiscard]] u32 CostSplitInstances(u32 instances) {
        if (cs_draw_mode == CostSplit::Mode::NoInst) [[unlikely]] {
            CostSplitClamped();
        }
        return CostSplit::Instances(cs_draw_mode, instances);
    }
    [[nodiscard]] u32 CostSplitCount(u32 count) {
        if (cs_draw_mode == CostSplit::Mode::Tri3) [[unlikely]] {
            CostSplitClamped();
        }
        return CostSplit::VertexCount(cs_draw_mode, count);
    }
};

class DrawOracle final : public TextureOracle, public InputsProvider {
public:
    using Source = DrawContext::TextureSource;
    explicit DrawOracle(const DrawContext& context_,
                        std::optional<VC::ComputeHandleTables> tables_ = {},
                        Source source_ = Source::Live)
        : context{context_}, tables{tables_}, source{source_} {}

    [[nodiscard]] TextureInfo Query(u32 stage, const VC::NvnHandleRecord& record) const override {
        if (source == Source::BindingsOnly && record.bank >= VC::FirstUniformBank) {
            throw UncapturedTextureQuery{};
        }
        return context.QueryTexture(stage, record, tables ? &*tables : nullptr);
    }
    [[nodiscard]] std::string DescribeInputs(const PipelineBase* pipeline) const override {
        return context.DescribeInputs(pipeline, tables.has_value());
    }
    [[nodiscard]] std::unique_ptr<TextureOracle> Freeze(u32 stage_mask) const override {
        return context.FreezeOracle(stage_mask, tables ? &*tables : nullptr, source);
    }

private:
    const DrawContext& context;
    std::optional<VC::ComputeHandleTables> tables;
    Source source;
};

}
