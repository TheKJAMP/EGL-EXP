// SPDX-FileCopyrightText: Copyright (c) 2026 seedds (nxnative)
// SPDX-FileCopyrightText: Copyright 2026 Vortex727 (FUKKO)
// SPDX-License-Identifier: GPL-3.0-or-later AND MIT


#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "common/cityhash.h"
#include "common/diag_request.h"
#include "common/frame_stats.h"
#include "common/thread.h"
#include "common/thread_worker.h"
#include "shader_recompiler/backend/bindings.h"
#include "video_core/native_tensor_programs.h"
#include "video_core/pipeline_cache_files.h"
#include "video_core/renderer_vulkan/nvn/nvn_compile_claims.h"
#include "video_core/renderer_vulkan/nvn/nvn_input_use.h"
#include "video_core/renderer_vulkan/nvn/nvn_pipeline_cache.h"
#include "video_core/renderer_vulkan/nvn/nvn_discovery_writer.h"
#include "video_core/renderer_vulkan/nvn/nvn_pipeline_disk.h"
#include "video_core/renderer_vulkan/nvn/nvn_pipeline_state.h"
#include "video_core/renderer_vulkan/nvn/nvn_program_warmup.h"
#include "video_core/renderer_vulkan/vk_pipeline_library.h"
#include "video_core/shader_log.h"
#include "video_core/vulkan_common/vulkan_device.h"

namespace Vulkan::Nvn::Detail {
constexpr size_t MAX_REASON_CHARS = 100;
constexpr auto VK_CACHE_WRITE_INTERVAL = std::chrono::seconds(60);
constexpr u32 VK_CACHE_VERSION = VideoCommon::NVN_DRIVER_CACHE_VERSION;
constexpr auto VK_CACHE_MAGIC = VideoCommon::NVN_DRIVER_CACHE_MAGIC;
constexpr size_t MAX_CACHE_FILES = 6;
constexpr size_t MAX_WARMED_SHADER_SETS = 1024;
constexpr const char* VK_CACHE_FILE_NAME = VideoCommon::NVN_DRIVER_CACHE_FILE_NAME.data();

constexpr std::array<u32, 7> PIPELINE_ORDER{6, 7, 0, 3, 4, 2, 1};

constexpr u32 ENV_LOCAL_MEMORY = 1;
constexpr u32 ENV_SHARED_MEMORY = 2;

inline std::string FirstLine(std::string_view text, size_t max_chars = MAX_REASON_CHARS) {
    text = text.substr(0, text.find_first_of("\r\n"));
    if (text.size() > max_chars) {
        text = text.substr(0, max_chars);
    }
    return std::string{text};
}

inline VkShaderStageFlagBits VkStageOf(u32 nvn_stage) {
    switch (nvn_stage) {
    case 0:
        return VK_SHADER_STAGE_VERTEX_BIT;
    case 1:
        return VK_SHADER_STAGE_FRAGMENT_BIT;
    case 2:
        return VK_SHADER_STAGE_GEOMETRY_BIT;
    case 3:
        return VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT;
    case 4:
        return VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT;
    case 6:
        return VK_SHADER_STAGE_TASK_BIT_EXT;
    case 7:
        return VK_SHADER_STAGE_MESH_BIT_EXT;
    default:
        return VK_SHADER_STAGE_COMPUTE_BIT;
    }
}

inline VkShaderStageFlags StageFlagsOf(const VC::DescriptorBinding& binding) {
    VkShaderStageFlags flags = 0;
    for (u32 stage = 0; stage < VC::ShaderStageCount; ++stage) {
        if ((binding.stage_mask & (1u << stage)) != 0) {
            flags |= VkStageOf(stage);
        }
    }
    return flags != 0 ? flags
                      : static_cast<VkShaderStageFlags>(VkStageOf(static_cast<u32>(binding.stage)));
}

inline std::string_view StageNameOf(u32 nvn_stage) {
    return VC::StageName(static_cast<VC::ShaderStage>(nvn_stage));
}


static_assert(sizeof(RenderPassKey) == 10 * sizeof(u32), "RenderPassKey must have no padding");
static_assert(sizeof(GraphicsFixedState) ==
                  16 * sizeof(u32) + sizeof(u64) + sizeof(u64) * MAX_COLOR_TARGETS + 16 +
                      sizeof(u32) * (MAX_VERTEX_ATTRIBUTES + 2 * MAX_VERTEX_STREAMS) +
                      MAX_VERTEX_ATTRIBUTES,
              "GraphicsFixedState must have no padding: its bytes are hashed and compared");

struct RenderPassKeyHash {
    size_t operator()(const RenderPassKey& key) const noexcept {
        return static_cast<size_t>(
            Common::CityHash64(reinterpret_cast<const char*>(&key), sizeof(key)));
    }
};

struct GraphicsKey {
    std::array<u64, GRAPHICS_STAGE_COUNT> hashes{};
    GraphicsFixedState state{};
    RenderPassKey targets;
    u64 try_switch_hash{};
    u64 hash{};

    void Finalize() {
        u64 h = Common::CityHash64(reinterpret_cast<const char*>(hashes.data()), sizeof(hashes));
        h = Common::CityHash64WithSeed(reinterpret_cast<const char*>(&state), sizeof(state), h);
        h = Common::CityHash64WithSeed(reinterpret_cast<const char*>(&targets), sizeof(targets), h);
        if (try_switch_hash != 0) {
            h = Common::CityHash64WithSeed(reinterpret_cast<const char*>(&try_switch_hash),
                                           sizeof(try_switch_hash), h);
        }
        hash = h;
    }
};

struct GraphicsKeyHash {
    size_t operator()(const GraphicsKey& key) const noexcept {
        return static_cast<size_t>(key.hash);
    }
};

struct GraphicsKeyEqual {
    bool operator()(const GraphicsKey& a, const GraphicsKey& b) const noexcept {
        return a.hash == b.hash && a.hashes == b.hashes && a.targets == b.targets &&
               a.try_switch_hash == b.try_switch_hash &&
               std::memcmp(&a.state, &b.state, sizeof(GraphicsFixedState)) == 0;
    }
};

struct ComputeKey {
    u64 hash{};
    u64 try_switch_hash{};
    u32 environment_flags{};
    u32 local_memory_size{};
    u32 shared_memory_size{};
    [[nodiscard]] bool operator==(const ComputeKey&) const = default;
};

struct ComputeKeyHash {
    size_t operator()(const ComputeKey& key) const noexcept {
        return static_cast<size_t>(key.hash ^ key.try_switch_hash ^
                                   (u64{key.environment_flags} << 1) ^
                                   (u64{key.local_memory_size} * 0x9E3779B97F4A7C15ull) ^
                                   (u64{key.shared_memory_size} << 32));
    }
};

class DefaultOracle final : public TextureOracle {
public:
    TextureInfo Query(u32, const VC::NvnHandleRecord&) const override {
        return {};
    }
};
const DefaultOracle DEFAULT_ORACLE{};

struct LoweredEntry {
    std::shared_ptr<const VC::LoweredNvnProgram> program;
    std::shared_ptr<const std::vector<u32>> c1;
};

struct StageArtifact {
    std::shared_ptr<const Disk::ShaderRecord> record;
    std::shared_ptr<const std::vector<u32>> constants;
    u32 types_read{~0U};
    InputUse input_use;
};

struct PendingKey {
    using Build = std::function<void(const std::shared_ptr<PendingKey>&)>;

    static bool RunQueued(const std::shared_ptr<PendingKey>& key) {
        Build build;
        {
            std::scoped_lock lock{key->mutex};
            build.swap(key->queued);
        }
        if (!build) {
            return false;
        }
        build(key);
        return true;
    }

    struct SavedRecipe {
        std::vector<TextureQuery> queries;
        Build build;
        std::once_flag once;
        std::atomic_flag claimed{};
    };

    bool speculative{};
    std::mutex mutex;
    std::condition_variable cv;
    Build queued;
    std::atomic<int> outstanding{0};
    std::vector<std::shared_ptr<SavedRecipe>> saved_recipes;
};

inline VC::NvnShaderPools& ThreadPools() {
    thread_local VC::NvnShaderPools pools;
    return pools;
}

class DiskWriter {
public:
    enum class State { Pending, Ready, Disabled };

    DiskWriter() : thread{[this] { Run(); }} {}
    ~DiskWriter() {
        Shutdown();
    }

    void Shutdown() {
        {
            std::scoped_lock lock{mutex};
            if (stop) {
                return;
            }
            stop = true;
            if (state == State::Pending) {
                state = State::Disabled;
            }
        }
        cv.notify_all();
        if (thread.joinable()) {
            thread.join();
        }
    }

    void SetState(State new_state) {
        {
            std::scoped_lock lock{mutex};
            state = new_state;
        }
        cv.notify_all();
        idle.notify_all();
    }

    void Post(std::function<void()> job) {
        {
            std::scoped_lock lock{mutex};
            if (state == State::Disabled || stop) {
                return;
            }
            queue.push_back(std::move(job));
        }
        cv.notify_one();
    }

    void Flush() {
        std::unique_lock lock{mutex};
        idle.wait(lock,
                  [this] { return stop || (state != State::Pending && queue.empty() && !busy); });
    }

private:
    void Run() {
        Common::SetCurrentThreadName("NvnPipelineWriter");
        std::unique_lock lock{mutex};
        while (true) {
            cv.wait(lock, [this] { return stop || (state != State::Pending && !queue.empty()); });
            if (queue.empty()) {
                idle.notify_all();
                if (stop) {
                    return;
                }
                continue;
            }
            if (state == State::Disabled) {
                queue.clear();
                idle.notify_all();
                continue;
            }
            auto job = std::move(queue.front());
            queue.pop_front();
            busy = true;
            lock.unlock();
            job();
            lock.lock();
            busy = false;
            idle.notify_all();
        }
    }

    std::mutex mutex;
    std::condition_variable cv;
    std::condition_variable idle;
    std::deque<std::function<void()>> queue;
    State state{State::Pending};
    bool busy{};
    bool stop{};
    std::thread thread;
};

}

namespace Vulkan::Nvn {
namespace ShaderLog = VideoCommon::ShaderLog;
using namespace Detail;

struct PipelineCache::Impl {
    Impl(const Device& device_, PipelineCacheOptions options_);
    ~Impl();

    std::shared_ptr<GraphicsPipeline> GetGraphics(const GraphicsRequest& request, bool* not_ready,
                                                  u64& key_hash,
                                                  const std::function<void(u64)>& look_ahead = {},
                                                  std::optional<u64> prefetch_skip = {});
    std::shared_ptr<ComputePipeline> GetCompute(const ComputeRequest& request, bool* not_ready,
                                                const std::function<void(u64)>& look_ahead = {},
                                                std::optional<u64> prefetch_skip = {},
                                                bool movie = false);
    VkRenderPass GetRenderPass(const RenderPassKey& key, bool read_only_depth = false,
                               u16 clear_mask = 0);
    void Flush();
    void ClearShaders();
    PipelineCacheStats Stats() const;
    void CollectRows(std::vector<Row>& out) const;

    bool NoteRow(const std::string& reason);
    void NoteIssue(const std::string& reason);
    void Reject(u64 stage_hash, u32 nvn_stage, std::string_view phase, std::string_view message);
    bool AnyStageRejected(std::span<const u64> hashes);
    void LogCountsIfChanged() const;
    void NoteCompileTime(std::string_view kind, u64 hash,
                         std::chrono::steady_clock::time_point start,
                         std::chrono::steady_clock::duration translate,
                         std::chrono::steady_clock::duration create);
    void LogCounts() const;

    struct TranslateInput {
        enum class Purpose { Demand, Prefetch, ProgramHint };
        Purpose purpose{Purpose::Demand};
        std::array<const StageProgram*, STAGE_COUNT> programs{};
        const TranslationState* translation{};
        const TextureOracle* oracle{};
        const VC::NvnEnvironmentOptions* environment{};
        u64 extra_key{};
    };
    struct TranslateOutput {
        std::array<StageArtifact, STAGE_COUNT> stages;
        VC::ComputeDriverLayout compute_layout;
        std::array<std::string, STAGE_COUNT> ir;
        std::array<std::array<u32, LOG_MAX_CBUFS>, STAGE_COUNT> cbuf_used{};
        u32 cbuf_known{};
    };
    LoweredEntry GetLowered(const StageProgram& program, u32 nvn_stage, bool background = false);
    LoweredEntry LowerProgram(const StageProgram& program, u32 nvn_stage);
    bool Translate(const TranslateInput& in, TranslateOutput& out);
    struct StageOutputs;
    struct CachedStage;
    Shader::RuntimeInfo MakeRuntimeInfo(u32 nvn_stage, const Shader::IR::Program& program,
                                        const StageOutputs& previous,
                                        const TranslationState* translation, bool has_geometry,
                                        const VC::TessellationMode* tessellation, bool has_task);

    bool CanUsePush(u32 descriptor_count) const;
    std::shared_ptr<const SharedPipelineLayout> CreateLayoutObjects(
        const VC::DescriptorLayout& descriptors, bool is_compute, VkShaderStageFlags push_stages);
    VC::DescriptorLayout MergeLayouts(std::span<const StageArtifact* const> stages);
    struct ShaderSet;
    enum class Assembly { Live, Preload, WarmParts };
    std::shared_ptr<GraphicsPipeline> AssembleGraphics(
        const GraphicsFixedState& state, const RenderPassKey& targets,
        const std::array<const StageArtifact*, GRAPHICS_STAGE_COUNT>& stages,
        const std::shared_ptr<ShaderSet>& gpl_set = {}, Assembly mode = Assembly::Live);
    std::shared_ptr<ComputePipeline> AssembleCompute(const StageArtifact& stage,
                                                     const VC::ComputeDriverLayout& layout,
                                                     bool wait_for_other = true);
    void FillStages(PipelineBase& pipeline, std::span<const StageArtifact* const> stages);

    struct SharedModule {
        std::shared_ptr<const Disk::ShaderRecord> source;
        std::once_flag created;
        vk::ShaderModule module;
    };
    struct ShaderSet {
        TranslateOutput translated;
        std::once_flag created;
        std::array<std::shared_ptr<SharedModule>, GRAPHICS_STAGE_COUNT> modules;
        std::shared_ptr<const SharedPipelineLayout> layout;
        std::vector<TranslationState> states;
        [[nodiscard]] TranslationReads Reads() const;
        [[nodiscard]] bool StateMatches(const TranslationState& current) const;
        [[nodiscard]] bool QueriesMatch(const TextureOracle& oracle) const;
    };
    struct TranslationKey {
        std::array<u64, GRAPHICS_STAGE_COUNT> hashes{};
        TranslationState state{};
        u64 try_switch_hash{};
        u64 hash{};
        void Finalize() {
            u64 h =
                Common::CityHash64(reinterpret_cast<const char*>(hashes.data()), sizeof(hashes));
            if (try_switch_hash != 0) {
                h = Common::CityHash64WithSeed(reinterpret_cast<const char*>(&try_switch_hash),
                                               sizeof(try_switch_hash), h);
            }
            hash = h;
        }
    };
    struct TranslationKeyHash {
        size_t operator()(const TranslationKey& key) const noexcept {
            return static_cast<size_t>(key.hash);
        }
    };
    struct TranslationKeyEqual {
        bool operator()(const TranslationKey& a, const TranslationKey& b) const noexcept {
            return a.hash == b.hash && a.hashes == b.hashes &&
                   a.try_switch_hash == b.try_switch_hash;
        }
    };
    struct TranslationFlightEqual {
        bool operator()(const TranslationKey& a, const TranslationKey& b) const noexcept {
            return TranslationKeyEqual{}(a, b) &&
                   std::memcmp(&a.state, &b.state, sizeof(TranslationState)) == 0;
        }
    };
    [[nodiscard]] bool GplEnabled() const noexcept {
        return library_cache != nullptr;
    }
    [[nodiscard]] bool LinkPreload() const noexcept {
        return GplEnabled() && !has_driver_blob && options.gpl_optimize_after_presents != 0;
    }
    std::shared_ptr<ShaderSet> SavedShaderSet(
        const TranslationKey& key, const std::array<StageArtifact, GRAPHICS_STAGE_COUNT>& artifacts);
    std::shared_ptr<ShaderSet> FindShaderSet(const TranslationKey& key,
                                             const TextureOracle& oracle);
    void NoteShaderSetMiss(const TranslationKey& key);
    std::shared_ptr<ShaderSet> AddShaderSet(const TranslationKey& key, TranslateOutput translated);
    std::shared_ptr<ShaderSet> FindShaderSetOf(
        const TranslationKey& key, const std::array<StageArtifact, GRAPHICS_STAGE_COUNT>& stages);
    void QueueWarmShaderParts(
        const std::vector<Disk::GraphicsPipelineRecord>& records,
        const std::unordered_map<Disk::ContentId, StageArtifact, Disk::ContentIdHash>& shaders);
    void WarmShaderParts(const Disk::GraphicsPipelineRecord& record,
                         const std::array<StageArtifact, GRAPHICS_STAGE_COUNT>& artifacts,
                         const TranslationKey& key);
    struct TranslationFlight {
        std::mutex mutex;
        u32 users{};
    };
    class TranslationHold {
    public:
        TranslationHold(Impl& impl, const TranslationKey& key);
        ~TranslationHold();
        TranslationHold(const TranslationHold&) = delete;
        TranslationHold& operator=(const TranslationHold&) = delete;

    private:
        Impl& impl;
        TranslationKey key;
        std::shared_ptr<TranslationFlight> flight;
        std::unique_lock<std::mutex> lock;
    };
    void CreateShaderSetObjects(ShaderSet& set,
                                const std::shared_ptr<const SharedPipelineLayout>& layout);
    void QueueOptimize(std::shared_ptr<GraphicsPipeline> pipeline, std::shared_ptr<ShaderSet> set,
                       const GraphicsFixedState& state, const RenderPassKey& targets);
    void DeferOptimize(std::shared_ptr<GraphicsPipeline> pipeline, std::shared_ptr<ShaderSet> set,
                       const GraphicsFixedState& state, const RenderPassKey& targets);
    void ObserveProgram(const GraphicsRequest& request);
    [[nodiscard]] bool WarmupMustYield() const;
    void WarmCompute(const ProgramWarmup::ComputeWork& work);
    [[nodiscard]] bool MayWarmPrograms() const;
    [[nodiscard]] bool WarmComputePromptly(const StageProgram& program,
                                           const std::shared_ptr<const void>& owner);
    void QueueProgramWarmup();
    void WarmProgram(const ProgramWarmup::Work& work, bool may_correct = true);
    void NoteGraphicsUsed(GraphicsPipeline& pipeline);
    void OnPresent();
    void PrepareProgram(const std::array<StageProgram, STAGE_COUNT>& stages,
                        std::shared_ptr<const void> owner);

    void LogRuntimeCompile(const GraphicsKey& key, bool had_variants);
    std::shared_ptr<GraphicsPipeline> CompileGraphics(const GraphicsRequest& request,
                                                      const GraphicsKey& key, bool had_variants,
                                                      bool speculative = false);
    std::shared_ptr<ComputePipeline> CompileCompute(const ComputeRequest& request,
                                                    const ComputeKey& key, bool had_variants,
                                                    bool speculative = false);

    struct OwnedProgram {
        std::vector<u8> control;
        std::vector<u8> code;
    };
    struct AsyncGraphicsJob {
        GraphicsRequest request;
        std::array<OwnedProgram, GRAPHICS_STAGE_COUNT> programs;
        std::unique_ptr<TextureOracle> oracle;
        GraphicsKey key;
        bool had_variants{};
        bool speculative{};
    };
    struct AsyncComputeJob {
        ComputeRequest request;
        OwnedProgram program;
        std::unique_ptr<TextureOracle> oracle;
        ComputeKey key;
        bool had_variants{};
        bool speculative{};
    };
    [[nodiscard]] bool AsyncEnabled(const bool* not_ready) const noexcept {
        return options.async_compile && not_ready != nullptr && async_workers != nullptr;
    }
    [[nodiscard]] bool CanPrefetch();
    void ScanAhead(const std::function<void(u64)>& look_ahead, u64 key_hash);
    void NoteNotReady(std::string_view what, std::span<const u64> hashes);
    void QueueAsync(const std::shared_ptr<PendingKey>& key, PendingKey::Build build);
    void RunAsyncGraphics(AsyncGraphicsJob& job, const std::shared_ptr<PendingKey>& key);
    void RunAsyncCompute(AsyncComputeJob& job, const std::shared_ptr<PendingKey>& key);
    template <typename Map, typename Key>
    void ReleasePending(Map& map, const Key& key, const std::shared_ptr<PendingKey>& pending) {
        {
            std::scoped_lock lock{pipeline_mutex};
            if (--pending->outstanding == 0) {
                const auto it = map.find(key);
                if (it != map.end() && it->second == pending) {
                    map.erase(it);
                }
            }
        }
        {
            std::scoped_lock lock{pending->mutex};
        }
        pending->cv.notify_all();
    }
    void AsyncQueued();
    void AsyncDone();

    struct CompileFailure {
        std::string reason;
        std::array<std::string, STAGE_COUNT> ir;
    };
    void LogCompileFailed(u64 key_hash, std::array<std::string, STAGE_COUNT>&& ir);
    void LogCompileDone(PipelineBase& pipeline, TranslateOutput& translated, double compile_ms,
                        u32 variant);
    void LogGraphicsUse(const GraphicsRequest& request, GraphicsPipeline* result, u64 key_hash,
                        bool not_ready);
    void LogComputeUse(const ComputeRequest& request, ComputePipeline* result, bool not_ready);
    void LogComputeFallback(const ComputeRequest& request, std::string_view reason);
    [[nodiscard]] std::string RejectedReason(std::span<const u64> hashes);

    [[nodiscard]] bool DiskEnabled() const noexcept {
        return !options.directory.empty() &&
               try_generation_at_init == Common::DiagRequest::TrySwitchGeneration();
    }
    void PostShader(const StageArtifact& artifact);
    void SetGraphicsKeyState(GraphicsRequest& request);
    void ObserveGraphics(const GraphicsRequest& request, const GraphicsPipeline& pipeline);
    void ObserveCompute(const ComputeRequest& request, const ComputePipeline& pipeline);
    void PostDiscovery(Discovery::Inputs inputs);
    std::vector<Discovery::Inputs> ReadObservedInputs(bool can_record);
    void PrepareObservedInputs(std::span<Discovery::Inputs> observations, std::stop_token stop);
    template <typename Key>
    void BuildObserved(const Key& key, const Discovery::Inputs& observation);
    std::condition_variable_any portable_cv;
    size_t portable_pending{};
    void NoteLoadedPrograms(std::span<const StageProgram> stages);
    std::vector<u64> loaded_programs;
    std::atomic<bool> loaded_recipes_done{};
    Discovery::RotatingWriter discovery_primary;
    Discovery::RotatingWriter discovery_appender{Discovery::MAX_RECORDS / 2,
                                                Discovery::MAX_FILE_BYTES / 2};
    Discovery::RetryQueue discovery_retry;
    std::atomic<bool> discovery_recording{};
    std::atomic<u32> live_recipe_compiles{};
    std::mutex discovery_file_mutex;
    bool discovery_primary_ready{};
    bool discovery_overflow_ready{};
    std::atomic<size_t> discovery_queued_bytes{};
    std::atomic<u64> discovery_queue_dropped{};
    u64 discovery_write_dropped{};
    u64 discovery_retry_failures{};
    void PostGraphicsRecord(const Disk::GraphicsPipelineRecord& record);
    void PostComputeRecord(const Disk::ComputePipelineRecord& record);
    void PostBytes(std::vector<u8> bytes);
    void MaybeWriteVkCache();
    void WriteVkCache();
    std::vector<u8> ReadVkCacheBlob() const;
    void RunLoader(std::stop_token stop);
    void NotePreloadStep();
    template <typename Map, typename Key>
    void QueueSavedRecipe(Map& pending, const Key& key,
                          std::shared_ptr<PendingKey::SavedRecipe> saved, bool portable = false);
    bool RunSavedRecipe(PendingKey::SavedRecipe& saved, const std::shared_ptr<PendingKey>& pending);
    void PreloadGraphics(
        const Disk::GraphicsPipelineRecord& record,
        const std::unordered_map<Disk::ContentId, StageArtifact, Disk::ContentIdHash>& shaders);
    void PreloadCompute(
        const Disk::ComputePipelineRecord& record,
        const std::unordered_map<Disk::ContentId, StageArtifact, Disk::ContentIdHash>& shaders);
    void BuildSavedGraphics(const GraphicsKey& key,
                            const std::array<StageArtifact, GRAPHICS_STAGE_COUNT>& artifacts,
                            bool persist_derived);
    void BuildSavedCompute(const ComputeKey& key, const StageArtifact& artifact,
                           const VC::ComputeDriverLayout& layout, bool persist_derived);
    void WaitPending(const std::shared_ptr<PendingKey>& pending);
    std::shared_ptr<PendingKey::SavedRecipe> MatchSavedRecipe(
        std::shared_ptr<PendingKey>& pending, const TextureOracle& oracle);
    void PrefetchSavedRecipe(std::shared_ptr<PendingKey> pending, const TextureOracle& oracle);
    bool WaitLoaderQueued();
    void NoteWait(std::chrono::steady_clock::time_point start);

    const Device& device;
    PipelineCacheOptions options;
    u64 try_generation_at_init{};
    Shader::Profile profile;
    VertexInputMode vertex_input_mode{VertexInputMode::Static};
    bool feed_missing_inputs{};
    DynamicStateCaps dynamic_caps{};
    bool must_emulate_scaled_formats{};
    VideoCommon::NativeTensorLowering tensor_lowering{VideoCommon::NativeTensorLowering::None};
    Shader::HostTranslateInfo host_info;
    Disk::Header disk_header;
    std::filesystem::path disk_path;
    std::filesystem::path vk_cache_path;
    vk::PipelineCache vk_cache;
    bool has_driver_blob{};
    std::atomic<u64> shader_generation{};

    std::atomic<u64> stat_loaded{};
    mutable std::atomic<u64> logged_loaded{~u64{0}};
    mutable std::atomic<u64> logged_compiled{~u64{0}};
    std::atomic<u64> stat_compiled{};
    std::atomic<u64> stat_failures{};
    std::atomic<u64> stat_rejected_shaders{};
    std::atomic<u64> stat_disk_written{};
    std::atomic<u64> stat_disk_rejected{};
    std::atomic<u64> stat_retranslated{};
    std::atomic<u64> stat_async_queued{};
    std::atomic<u64> stat_async_failed{};
    std::atomic<u64> stat_async_not_ready{};
    std::atomic<u64> stat_wait_count{};
    std::atomic<u64> stat_wait_ns{};
    std::atomic<u64> stat_wait_max_ns{};
    std::atomic<u64> stat_compile_ns{};
    std::atomic<u64> stat_translate_ns{};
    std::atomic<u64> stat_create_ns{};
    std::atomic<u64> stat_compile_max_ns{};
    std::atomic<u64> stat_async_peak{};
    std::atomic<u64> stat_async_first_ticks{};
    std::atomic<u64> stat_async_last_ticks{};
    size_t async_worker_count{};

    mutable std::mutex rows_mutex;
    std::map<std::string, u64> rows;
    std::set<std::string> logged;

    std::mutex reject_mutex;
    std::unordered_map<u64, std::string> rejected_stages;

    mutable std::mutex lowered_mutex;
    struct Lowering {
        std::once_flag once;
        LoweredEntry result;
        static constexpr size_t MAX_EMITTED = 4;
        std::vector<std::shared_ptr<const CachedStage>> emitted;
    };
    std::unordered_map<u64, std::shared_ptr<Lowering>> lowered;
    size_t preparation_stages{};
    size_t preparation_bytes{};

    std::mutex render_pass_mutex;
    std::unordered_map<RenderPassKey, vk::RenderPass, RenderPassKeyHash> render_passes;
    std::unordered_map<RenderPassKey, vk::RenderPass, RenderPassKeyHash> read_only_depth_passes;
    struct ClearRenderPassKey {
        RenderPassKey key{};
        u16 clear_mask{};
        bool read_only_depth{};
        [[nodiscard]] bool operator==(const ClearRenderPassKey&) const = default;
    };
    struct ClearRenderPassKeyHash {
        size_t operator()(const ClearRenderPassKey& k) const noexcept {
            const u64 h = RenderPassKeyHash{}(k.key);
            const u64 extra = (static_cast<u64>(k.clear_mask) << 1) | (k.read_only_depth ? 1u : 0u);
            return static_cast<size_t>(h ^ (extra * 0x9E3779B97F4A7C15ULL));
        }
    };
    std::unordered_map<ClearRenderPassKey, vk::RenderPass, ClearRenderPassKeyHash>
        clear_render_passes;

    std::mutex layout_cache_mutex;
    std::map<std::vector<u32>, std::shared_ptr<const SharedPipelineLayout>> layout_cache;

    mutable std::mutex pipeline_mutex;
    std::unordered_map<GraphicsKey, std::vector<std::shared_ptr<GraphicsPipeline>>, GraphicsKeyHash,
                       GraphicsKeyEqual>
        graphics;
    std::unordered_map<ComputeKey, std::vector<std::shared_ptr<ComputePipeline>>, ComputeKeyHash>
        compute;
    std::unordered_map<GraphicsKey, std::shared_ptr<PendingKey>, GraphicsKeyHash, GraphicsKeyEqual>
        pending_graphics;
    std::unordered_map<ComputeKey, std::shared_ptr<PendingKey>, ComputeKeyHash> pending_compute;
    std::unordered_set<GraphicsKey, GraphicsKeyHash, GraphicsKeyEqual> failed_graphics;
    std::unordered_set<ComputeKey, ComputeKeyHash> failed_compute;

    std::mutex written_mutex;
    std::unordered_set<Disk::ContentId, Disk::ContentIdHash> written_shaders;
    std::unordered_set<Disk::ContentId, Disk::ContentIdHash> written_pipelines;
    Disk::Appender appender;
    std::atomic<u64> new_since_vk_write{};
    std::atomic<s64> last_vk_write_ticks{};

    std::atomic<bool> stopping{};
    std::mutex loader_mutex;
    std::condition_variable loader_cv;
    std::atomic<bool> loader_done{};
    std::atomic<bool>
        loader_queued{};
    bool preload_reporting{};
    std::atomic<size_t> preload_total{};
    std::atomic<size_t> preload_done{};
    std::atomic<u64> preload_report_ticks{};
    DiskWriter writer;
    std::unique_ptr<Common::ThreadWorker> workers;
    std::mutex failure_mutex;
    std::unordered_map<u64, CompileFailure> failure_logs;
    std::unordered_set<u64> logged_rejected_graphics;
    std::unordered_set<ComputeKey, ComputeKeyHash> logged_rejected_compute;
    std::vector<std::pair<u64, std::string>> logged_fallbacks;
    std::unique_ptr<Common::ThreadWorker> async_workers;
    std::unique_ptr<Common::ThreadWorker> async_helpers;
    std::unique_ptr<Common::ThreadWorker> movie_workers;
    std::atomic<u64> movie_outstanding{};
    void HelpAsyncBacklog();
    void QueueMovie(const std::shared_ptr<PendingKey>& key, PendingKey::Build build);
    std::mutex async_mutex;
    std::condition_variable async_cv;
    u64 async_outstanding{};

    std::shared_ptr<GraphicsPipelineLibraryCache> library_cache;
    bool gpl_dynamic_fixed{};
    std::mutex translation_mutex;
    std::unordered_multimap<u64, std::shared_ptr<SharedModule>> shader_modules;
    std::unordered_map<TranslationKey, std::vector<std::shared_ptr<ShaderSet>>, TranslationKeyHash,
                       TranslationKeyEqual>
        translations;
    std::unordered_map<TranslationKey, std::shared_ptr<TranslationFlight>, TranslationKeyHash,
                       TranslationFlightEqual>
        translation_flights;
    std::atomic<u64> stat_prefetch_queued{};
    std::atomic<u64> stat_prefetch_used{};
    std::atomic<u64> stat_preload_promoted{};
    std::atomic<u64> stat_gpl_fast_links{};
    std::atomic<u64> stat_gpl_cached_links{};
    std::atomic<u64> stat_gpl_reused{};
    std::atomic<u64> stat_stages_reused{};
    std::atomic<u64> stat_sets_other_state{};
    std::atomic<u64> stat_set_misses_new{};
    std::atomic<u64> stat_set_misses_state{};
    std::atomic<u64> stat_set_misses_textures{};
    std::array<u64, 5> reported_sets{};
    std::atomic<u64> stat_gpl_modules_reused{};
    std::atomic<u64> stat_gpl_whole{};
    std::atomic<u64> stat_gpl_optimized{};
    std::atomic<u64> stat_gpl_warmed{};
    std::atomic<u64> stat_compute_warmed{};
    std::atomic<u64> stat_gpl_optimize_failed{};
    std::atomic<u64> stat_gpl_optimize_ns{};
    std::atomic<u64> stat_gpl_optimize_slow{};
    std::atomic<u64> stat_prepared{};
    struct DeferredOptimize {
        std::shared_ptr<GraphicsPipeline> pipeline;
        std::shared_ptr<ShaderSet> set;
        GraphicsFixedState state;
        RenderPassKey targets;
    };
    std::atomic<u64> present_counter{1};
    std::mutex gpl_mutex;
    std::condition_variable gpl_cv;
    std::mutex warmup_mutex;
    ProgramWarmup program_warmup;
    ProgramWarmup::Inbox warmup_inbox;
    std::atomic<bool> warmup_ready{};
    ProgramWarmup::Activity warmup_activity;
    size_t warming_programs{};
    u64 gpl_outstanding{};
    std::unordered_map<const GraphicsPipeline*, DeferredOptimize> deferred_optimizes;
    std::unique_ptr<Common::ThreadWorker> part_workers;
    std::unique_ptr<Common::ThreadWorker> optimize_workers;
    std::unique_ptr<Common::ThreadWorker> warm_workers;
    using ComputeClaims =
        CompileClaims<Disk::ContentId, Disk::ContentIdHash, Common::RaisableThread>;
    ComputeClaims compute_claims;
    std::atomic<u64> stat_compute_joined{};
    std::atomic<u64> stat_compute_joined_ns{};
    bool warmups_paused{};
    std::unordered_set<u64> prompt_seen;
    size_t prompt_running{};
    size_t prompt_threads{};
    std::unique_ptr<Common::ThreadWorker> prompt_workers;
    size_t warm_worker_limit{};
    std::unique_ptr<Common::ThreadWorker> prepare_workers;

    std::jthread loader;
};

std::string& LastIssueSlot();
u64 LogBaseKey(const ComputeKey& key);

struct CompileFailureNote {
    CompileFailureNote(PipelineCache::Impl& impl_, u64 key_hash_)
        : impl{impl_}, key_hash{key_hash_}, armed{ShaderLog::Enabled()} {
        if (armed) {
            LastIssueSlot().clear();
        }
    }
    ~CompileFailureNote() {
        if (armed) {
            impl.LogCompileFailed(key_hash, std::move(ir));
        }
    }
    CompileFailureNote(const CompileFailureNote&) = delete;
    CompileFailureNote& operator=(const CompileFailureNote&) = delete;

    PipelineCache::Impl& impl;
    u64 key_hash;
    bool armed;
    std::array<std::string, STAGE_COUNT> ir;
};
}
