// SPDX-FileCopyrightText: Copyright 2026 Vortex727 (FUKKO)
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <chrono>
#include <functional>
#include <memory>
#include <optional>
#include <mutex>

#include "common/common_types.h"
#include "core/frontend/framebuffer_layout.h"
#include "video_core/nvn/sink.h"
#include "video_core/renderer_vulkan/nvn/nvn_vtxcov.h"

namespace Core::Frontend {
class EmuWindow;
}

namespace VideoCore {
struct RendererSettings;
class ShaderNotify;
class LoadProgressSink;
}

namespace Vulkan {
class Device;
class MemoryAllocator;
class PresentManager;
class Scheduler;
struct Frame;
}

namespace Vulkan::Nvn {

class PresentTarget {
public:
    virtual ~PresentTarget() = default;

    virtual Frame* AcquireFrame() = 0;

    virtual Frame* TryAcquireFrame() {
        return nullptr;
    }

    virtual void PresentFrame(Frame* frame) = 0;

    virtual void ReleaseFrame(Frame* frame) {
        static_cast<void>(frame);
    }

    virtual void Attach(MemoryAllocator& allocator) {
        static_cast<void>(allocator);
    }
    virtual void Drain() {}
    virtual void Detach() {}

    [[nodiscard]] virtual s32 FrameFormat() const {
        return 0;
    }

    [[nodiscard]] virtual s32 SwapchainImageFormat() const {
        return FrameFormat();
    }

    [[nodiscard]] virtual Layout::FramebufferLayout ScreenLayout() const {
        return Layout::FramebufferLayout{.width = 0, .height = 0, .screen = {}, .is_srgb = false};
    }

    [[nodiscard]] virtual size_t MaxExtraFrames() const {
        return 0;
    }

    [[nodiscard]] virtual bool UsesPresentThread() const {
        return false;
    }
};

struct ContextOptions {
    bool allow_host_import{true};
    bool background_backing{true};
    std::chrono::milliseconds parked_timeout{5000};
    bool allow_conditional_rendering{true};
    bool in_pass_queries{false};
    bool early_submit{true};
    u64 simulate_device_loss_from_seq{0};
    bool report_device_loss{true};
    std::optional<u32> pool_mirror{};
    std::optional<bool> try_storage_vram{};
    std::optional<u64> try_storage_vram_max_bytes{};
    std::optional<bool> vtx_mirror{};
    std::optional<bool> ubo_mirror{};
    std::optional<u32> vtxcov{};
    std::optional<bool> vtxcov_diag{};
    std::optional<bool> dispatch_order_by_barriers{};
    std::optional<bool> flush_tracked{};
    std::optional<bool> mirror_hash_tracked{};
    std::optional<u32> invalidate_wait_ms{};
    std::optional<bool> raw_keep_entries{};
    std::optional<bool> refused_shadow{};
    VideoCore::ShaderNotify* shader_notify{};
    VideoCore::LoadProgressSink* load_progress{};
    std::optional<u64> storage_cache_budget_bytes{};
    std::optional<u64> sparse_device_budget_bytes{};
    std::optional<u64> storage_trim_age_presents{};
    std::optional<bool> storage_trim_legacy{};
    std::optional<bool> vma_device_strict{};
    std::function<void()> on_queue_submit{};
    std::optional<u32> barrier_merge{};
    std::chrono::seconds shader_refresh_interval{60};
};

struct ContextStats {
    u64 pools_imported{};
    u64 pools_mirrored{};
    u64 pools_mirrored_discontiguous{};
    u64 pools_mirrored_no_import{};
    u64 pools_split_imported{};
    u64 split_runs{};
    u64 mirror_uploads{};
    u64 mirror_upload_runs{};
    u64 mirror_upload_bytes{};
    u64 mirror_ranges_clean{};
    u64 mirror_pages_hashed{};
    u64 mirror_pages_trusted{};
    u64 staging_chunks_reused{};
    u64 mirror_pages_gpu_owned{};
    u64 vram_mirrors{};
    u64 vram_mirror_refused{};
    u64 vram_copy_in_runs{};
    u64 vram_copy_in_bytes{};
    u64 vram_bindings{};
    u64 vram_bindings_host{};
    u64 vram_write_ranges{};
    u64 vram_write_bytes{};
    u64 vram_write_backs_plain{};
    u64 vram_invalidate_all{};
    u64 vram_mirrors_read_only{};
    u64 vram_mirrors_promoted{};
    u64 vram_invalidate_read_only{};
    u64 vram_ro_written_through{};
    u64 vram_raw_alias_rebuilds{};
    u64 vram_vertex_ranges{};
    u64 vram_vertex_budget_skips{};
    std::array<u64, VTXCOV_REASONS> vtxcov_binds{};
    u64 vram_flush_pages_kept{};
    u64 vram_flush_pages_taken{};
    u64 pools_device_local{};
    u64 pools_unsupported{};
    u64 host_import_failures{};
    u64 textures_created{};
    u64 textures_failed{};
    u64 textures_transcode_unsupported{};
    u64 alias_unsupported{};
    u64 alias_events{};
    u64 storages_created{};
    u64 storages_recycled{};
    u64 storages_reused{};
    u64 storages_evicted{};
    u64 storages_superseded_evicted{};
    u64 storages_aged_evicted{};
    u64 storages_pressure_evicted{};
    u64 storage_cache_bytes{};
    u64 alias_transfers{};
    u64 alias_byte_transfers{};
    u64 alias_overlaps_seen{};
    u64 uploads{};
    u64 upload_bytes{};
    u64 cpu_checks{};
    u64 cpu_changes{};
    u64 host_write_uploads{};
    u64 decode_ns{};
    u64 decode_bytes{};
    u64 hash_ns{};
    u64 hash_bytes{};
    u64 depth_upload_unsupported{};
    u64 virtual_maps{};
    u64 virtual_unresolved{};
    u64 virtual_sparse_binds{};
    u64 sparse_write_pool_checks{};
    u64 sparse_imported_tiles{};
    u64 untile_gpu_direct{};
    u64 driver_bank_uploads{};
    u64 handle_bank_uploads{};
    u64 pipeline_state_reuses{};
    u64 texels_flushed{};
    u64 ops_unsupported{};
    u64 ops_failed{};
    u64 submissions{};
    u64 presents{};
    u64 held_back_submissions{};
    u64 parked_timeouts{};
    u64 event_signals{};
    u64 event_waits{};
    u64 event_waits_blocked{};
    u64 waits_unsatisfied{};
    u64 indirect_draws{};
    u64 indirect_counted_draws{};
    u64 indirect_unsupported{};
    u64 mesh_task_draws{};
    u64 draw_records{};
    u64 raw_global_draws{};
    u64 raw_global_pools_skipped{};
    u64 raw_global_ranges_dropped{};
    u64 raw_global_rebuilds{};
    u64 shadow_creates{};
    u64 shadow_redirects{};
    u64 shadow_flush_segment{};
    u64 shadow_flush_conflict{};
    u64 shadow_flush_raw{};
    u64 shadow_bytes_in{};
    u64 shadow_bytes_out{};
    u64 shadow_skipped_alias{};
    u64 shadow_skipped_open_pass{};
    u64 shadow_skipped_no_room{};
    u64 render_conditions_gpu{};
    u64 render_conditions_prefetched{};
    u64 render_conditions_cpu{};
    u64 render_conditions_false{};
    u64 render_conditions_unresolved{};
    u64 render_condition_batches{};
    u64 render_conditions_unused{};
    u64 render_conditions_cleared_raw{};
    u64 render_conditions_cleared_boundary{};
    u64 counter_slot_waits{};
    u64 counter_slot_wait_ns{};
    u64 counter_timestamp_reads{};
    u64 render_ops_gated{};
    u64 render_ops_skipped{};
    u64 counter_reports_timestamp{};
    u64 counter_reports_samples{};
    u64 counter_reports_value{};
    u64 counter_reports_unsupported{};
    u64 counter_reports_samples_uncounted{};
    u64 counter_occlusion_folds{};
    u64 device_lost{};
    u64 dropped_after_device_loss{};
};

class Context final : public VideoCommon::Nvn::Sink {
public:
    Context(const Device& device, Scheduler& scheduler, PresentManager& present_manager,
            Core::Frontend::EmuWindow& render_window, VideoCore::ShaderNotify& shader_notify,
            VideoCore::LoadProgressSink& load_progress,
            std::function<void()> on_queue_submit = {});

    Context(const Device& device, std::mutex& submit_mutex, std::unique_ptr<PresentTarget> present,
            ContextOptions options = {});

    ~Context() override;

    void CreatePool(const VideoCommon::Nvn::PoolDesc& desc) override;
    void CreateTexture(const VideoCommon::Nvn::TextureDesc& desc) override;
    void CreateSampler(const VideoCommon::Nvn::SamplerDesc& desc) override;
    void CreateProgram(const VideoCommon::Nvn::ProgramDesc& desc) override;
    void Destroy(u64 serial) override;
    void Submit(VideoCommon::Nvn::Submission&& submission) override;
    void Present(const VideoCommon::Nvn::PresentRequest& request) override;
    void MapVirtual(u64 pool_serial, std::vector<VideoCommon::Nvn::VirtualMapping>&& mappings) override;
    void NotifyCpuWrite(u64 guest_address, u64 size) override;
    void NotifyHostWrite(u64 guest_address, u64 size) override;
    [[nodiscard]] u64 GpuWriteMarker() override;
    [[nodiscard]] VideoCommon::Nvn::GpuWriteState PollGpuWrites(u64 marker, u64 guest_address,
                                                                u64 size, u64 max_seq) override;
    void NotifyTextureWritten(u64 texture_serial) override;
    void NotifyEventCpu(u64 address, VideoCommon::Nvn::EventCpuChange change, u32 value) override;
    bool FlushTextureToGuest(u64 texture_serial) override;
    [[nodiscard]] bool WaitsForGuest(std::chrono::nanoseconds timeout) override;
    bool WaitIdleForSaveState(std::chrono::nanoseconds timeout, std::string& reason) override;
    bool CaptureVirtualMappings(std::vector<VideoCommon::Nvn::VirtualPoolMapping>& out) override;
    bool CaptureGpuContents(const VideoCommon::Nvn::GpuContentEmit& emit,
                            VideoCommon::Nvn::GpuContentStats& stats) override;
    [[nodiscard]] bool ReloadCpuNoAccessPools() override;
    [[nodiscard]] VideoCommon::Nvn::GpuContentRestore RestoreGpuContents(
        const VideoCommon::Nvn::GpuContentHeader& header, std::span<const u8> bytes,
        std::string& reason) override;
    bool Wait(u64 seq, std::chrono::nanoseconds timeout) override;
    void SetCompletionCallback(std::function<void(u64 seq)> callback) override;
    void RequestQueueFinish(u64 seq, u64 predecessor) override;
    void SetQueueFinishCallback(std::function<void(u64)> callback) override;
    void SetFailureCallback(std::function<void(std::string reason)> callback) override;
    void SetGuestMemory(VideoCommon::Nvn::GuestMemory* memory) override;
    void SetDeviceModes(u32 window_origin, u32 depth_mode) override;
    void SetTitleId(u64 title_id, const std::array<u8, 32>& build_id = {}) override;

    void SetScreenshotRequests(VideoCore::RendererSettings& settings);

    [[nodiscard]] ContextStats Stats() const;
    void CollectStats(std::vector<VideoCommon::Nvn::SinkStat>& out) const override;
    [[nodiscard]] std::string DescribeState() const override;
    [[nodiscard]] std::string DescribeMemory() const override;
    void NoteTextureHolders(VideoCommon::Nvn::TextureHolderReport&& report) override;
    [[nodiscard]] bool SupportsTextureFormat(s32 format) const override;
    void RestoreCompletedSync(u64 serial) override;
    void ClearSync(u64 serial) override;

    struct Impl;

private:
    bool RunSaveStateJob(std::function<bool()> run);
    std::unique_ptr<Impl> impl;
};

}
