// SPDX-FileCopyrightText: Copyright (c) 2026 seedds (nxnative)
// SPDX-FileCopyrightText: Copyright 2026 Vortex727 (FUKKO)
// SPDX-License-Identifier: GPL-3.0-or-later AND MIT


#include <bit>
#include <exception>
#include <iterator>
#include <fstream>

#include <fmt/format.h>

#include "common/game_presets.h"
#include "common/logging.h"
#include "common/scope_exit.h"
#include "video_core/load_progress.h"
#include "video_core/renderer_vulkan/nvn/nvn_pipeline_impl.h"
#include "video_core/renderer_vulkan/nvn/nvn_recipe_schedule.h"
#include "video_core/renderer_vulkan/nvn/nvn_format.h"

namespace Vulkan::Nvn {


void PipelineCache::Impl::PostBytes(std::vector<u8> bytes) {
    writer.Post([this, bytes = std::move(bytes)] {
        if (appender.Append(bytes)) {
            ++stat_disk_written;
        } else {
            LOG_ERROR(Render_Vulkan, "[nvn] pipeline cache: appending to {} failed",
                      disk_path.string());
        }
    });
}

void PipelineCache::Impl::PostShader(const StageArtifact& artifact) {
    {
        std::scoped_lock lock{written_mutex};
        if (!written_shaders.insert(artifact.record->id).second) {
            return;
        }
    }
    writer.Post([this, record = artifact.record] {
        if (appender.Append(Disk::EncodeShader(*record))) {
            ++stat_disk_written;
        } else {
            LOG_ERROR(Render_Vulkan, "[nvn] pipeline cache: appending to {} failed",
                      disk_path.string());
        }
    });
}

namespace {
Disk::ContentId SignatureOf(const std::vector<u8>& encoded) {
    const u128 hash =
        Common::CityHash128(reinterpret_cast<const char*>(encoded.data()), encoded.size());
    return {hash[0], hash[1]};
}
}

void PipelineCache::Impl::PostGraphicsRecord(const Disk::GraphicsPipelineRecord& record) {
    std::vector<u8> bytes = Disk::EncodeGraphicsPipeline(record);
    {
        std::scoped_lock lock{written_mutex};
        if (!written_pipelines.insert(SignatureOf(bytes)).second) {
            return;
        }
    }
    PostBytes(std::move(bytes));
}

void PipelineCache::Impl::PostComputeRecord(const Disk::ComputePipelineRecord& record) {
    std::vector<u8> bytes = Disk::EncodeComputePipeline(record);
    {
        std::scoped_lock lock{written_mutex};
        if (!written_pipelines.insert(SignatureOf(bytes)).second) {
            return;
        }
    }
    PostBytes(std::move(bytes));
}

std::vector<u8> PipelineCache::Impl::ReadVkCacheBlob() const {
    std::ifstream file(vk_cache_path, std::ios::binary | std::ios::ate);
    if (!file.is_open()) {
        return {};
    }
    const auto end = file.tellg();
    constexpr size_t HEADER = VK_CACHE_MAGIC.size() + sizeof(u32) + sizeof(u64) + sizeof(u32);
    if (end < 0 || static_cast<size_t>(end) < HEADER) {
        return {};
    }
    file.seekg(0);
    std::array<char, 8> magic{};
    u32 version{};
    u64 size{};
    u32 crc{};
    file.read(magic.data(), magic.size());
    file.read(reinterpret_cast<char*>(&version), sizeof(version));
    file.read(reinterpret_cast<char*>(&size), sizeof(size));
    file.read(reinterpret_cast<char*>(&crc), sizeof(crc));
    if (!file || magic != VK_CACHE_MAGIC || version != VK_CACHE_VERSION ||
        size != static_cast<u64>(end) - HEADER) {
        LOG_WARNING(Render_Vulkan, "[nvn] driver pipeline cache {} discarded (header)",
                    vk_cache_path.string());
        return {};
    }
    std::vector<u8> data(static_cast<size_t>(size));
    file.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(data.size()));
    if (!file || Disk::Crc32(data) != crc) {
        LOG_WARNING(Render_Vulkan, "[nvn] driver pipeline cache {} discarded (checksum)",
                    vk_cache_path.string());
        return {};
    }
    return data;
}

void PipelineCache::Impl::WriteVkCache() {
    if (vk_cache_path.empty()) {
        return;
    }
    const u64 claimed = new_since_vk_write.load();
    size_t size = 0;
    if (vk_cache.Read(&size, nullptr) != VK_SUCCESS || size == 0) {
        return;
    }
    std::vector<u8> data(size);
    const VkResult result = vk_cache.Read(&size, data.data());
    if (result != VK_SUCCESS && result != VK_INCOMPLETE) {
        return;
    }
    data.resize(size);
    std::vector<u8> file;
    file.reserve(VK_CACHE_MAGIC.size() + 16 + data.size());
    const auto put = [&file](const void* bytes, size_t count) {
        const auto* const first = static_cast<const u8*>(bytes);
        file.insert(file.end(), first, first + count);
    };
    const u32 version = VK_CACHE_VERSION;
    const u64 payload_size = data.size();
    const u32 crc = Disk::Crc32(data);
    put(VK_CACHE_MAGIC.data(), VK_CACHE_MAGIC.size());
    put(&version, sizeof(version));
    put(&payload_size, sizeof(payload_size));
    put(&crc, sizeof(crc));
    put(data.data(), data.size());
    if (Disk::WriteFileAtomic(vk_cache_path, file)) {
        new_since_vk_write.fetch_sub(claimed);
        LOG_INFO(Render_Vulkan, "[nvn] driver pipeline cache written: {} bytes", data.size());
    } else {
        LOG_ERROR(Render_Vulkan, "[nvn] driver pipeline cache {} could not be written",
                  vk_cache_path.string());
    }
}

void PipelineCache::Impl::MaybeWriteVkCache() {
    if (vk_cache_path.empty() || !device.CanReadPipelineCacheDuringBuilds()) {
        return;
    }
    const auto now = std::chrono::steady_clock::now();
    const std::chrono::steady_clock::time_point last{
        std::chrono::steady_clock::duration{last_vk_write_ticks.load()}};
    if (now - last < VK_CACHE_WRITE_INTERVAL) {
        return;
    }
    last_vk_write_ticks = now.time_since_epoch().count();
    writer.Post([this] { WriteVkCache(); });
}

void PipelineCache::Impl::NotePreloadStep() {
    const size_t done = ++preload_done;
    if (!preload_reporting) {
        return;
    }
    const size_t total = preload_total.load();
    constexpr u64 MIN_INTERVAL_NS = 33'000'000;
    const u64 now = static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                         std::chrono::steady_clock::now().time_since_epoch())
                                         .count());
    u64 last = preload_report_ticks.load();
    if (done < total) {
        if (now - last < MIN_INTERVAL_NS ||
            !preload_report_ticks.compare_exchange_strong(last, now)) {
            return;
        }
    }
    options.load_progress->Report(VideoCore::LoadCallbackStage::Build, done, total);
}

template <typename Map, typename Key>
void PipelineCache::Impl::QueueSavedRecipe(Map& pending, const Key& key,
                                           std::shared_ptr<PendingKey::SavedRecipe> saved, bool portable) {
    std::scoped_lock lock{pipeline_mutex};
    const auto it = pending.find(key);
    if (portable && it != pending.end()) {
        return;
    }
    const auto group = it == pending.end() ? std::make_shared<PendingKey>() : it->second;
    group->saved_recipes.push_back(saved);
    if (it == pending.end()) {
        pending.emplace(key, group);
    }
    ++group->outstanding;
    try {
        workers->QueueWork([this, group, saved, portable] {
            SCOPE_EXIT {
                if (portable) {
                    {
                        std::scoped_lock lock{pipeline_mutex};
                        --portable_pending;
                    }
                    portable_cv.notify_one();
                }
            };
            RunSavedRecipe(*saved, group);
        });
        if (portable) {
            ++portable_pending;
        }
    } catch (...) {
        group->saved_recipes.pop_back();
        if (--group->outstanding == 0) {
            pending.erase(key);
        }
        throw;
    }
}

bool PipelineCache::Impl::RunSavedRecipe(PendingKey::SavedRecipe& saved,
                                         const std::shared_ptr<PendingKey>& pending) {
    saved.claimed.test_and_set(std::memory_order_relaxed);
    bool built_here = false;
    std::exception_ptr failure;
    std::call_once(saved.once, [&] {
        built_here = true;
        const auto work = std::move(saved.build);
        try {
            work(pending);
        } catch (...) {
            failure = std::current_exception();
        }
    });
    if (failure) {
        try {
            std::rethrow_exception(failure);
        } catch (const std::exception& error) {
            LOG_WARNING(Render_Vulkan, "[nvn] saved pipeline recipe failed: {}", error.what());
        } catch (...) {
            LOG_WARNING(Render_Vulkan, "[nvn] saved pipeline recipe failed");
        }
    }
    return built_here;
}

void PipelineCache::Impl::PreloadGraphics(
    const Disk::GraphicsPipelineRecord& record,
    const std::unordered_map<Disk::ContentId, StageArtifact, Disk::ContentIdHash>& shaders) {
    GraphicsKey key;
    std::array<StageArtifact, GRAPHICS_STAGE_COUNT> artifacts;
    for (u32 stage = 0; stage < GRAPHICS_STAGE_COUNT; ++stage) {
        if (record.shaders[stage].IsZero()) {
            continue;
        }
        const auto it = shaders.find(record.shaders[stage]);
        if (it == shaders.end() || it->second.record->stage != stage) {
            NoteRow("disk cache: pipeline record refers to a missing shader record");
            NotePreloadStep();
            return;
        }
        artifacts[stage] = it->second;
        key.hashes[stage] = it->second.record->program_hash;
    }
    key.state = record.state;
    key.targets = record.targets;
    key.Finalize();

    auto saved = std::make_shared<PendingKey::SavedRecipe>();
    for (const u32 stage : PIPELINE_ORDER) {
        if (const auto& artifact = artifacts[stage]; artifact.record) {
            saved->queries.insert(saved->queries.end(), artifact.record->queries.begin(),
                                  artifact.record->queries.end());
        }
    }
    saved->build = [this, key, artifacts = std::move(artifacts)](
                       const std::shared_ptr<PendingKey>& pending) {
        SCOPE_EXIT {
            ReleasePending(pending_graphics, key, pending);
            NotePreloadStep();
        };
        BuildSavedGraphics(key, artifacts, false);
    };
    QueueSavedRecipe(pending_graphics, key, std::move(saved));
}

void PipelineCache::Impl::BuildSavedGraphics(
    const GraphicsKey& key, const std::array<StageArtifact, GRAPHICS_STAGE_COUNT>& artifacts,
    bool persist_derived) {
    if (stopping.load()) {
        return;
    }
    std::array<const StageArtifact*, GRAPHICS_STAGE_COUNT> stages{};
    for (u32 stage = 0; stage < GRAPHICS_STAGE_COUNT; ++stage) {
        if (artifacts[stage].record) {
            stages[stage] = &artifacts[stage];
        }
    }
    std::shared_ptr<ShaderSet> set;
    if (LinkPreload()) {
        TranslationKey translation_key;
        translation_key.hashes = key.hashes;
        translation_key.state = MakeTranslationState(key.state, key.targets, vertex_input_mode,
                                                     must_emulate_scaled_formats);
        translation_key.try_switch_hash = key.try_switch_hash;
        translation_key.Finalize();
        set = SavedShaderSet(translation_key, artifacts);
    }
    auto pipeline = AssembleGraphics(key.state, key.targets, stages, set, Assembly::Preload);
    if (!pipeline) {
        return;
    }
    if (pipeline->fast_linked) {
        DeferOptimize(pipeline, set, key.state, key.targets);
    }
    {
        std::scoped_lock lock{pipeline_mutex};
        auto& variants = graphics[key];
        if (pipeline->log) {
            pipeline->log->from_disk = true;
            pipeline->log->variant = static_cast<u32>(variants.size());
        }
        pipeline->arrival = PipelineBase::Arrival::Preloaded;
        pipeline->observed.store(persist_derived, std::memory_order_relaxed);
        variants.push_back(pipeline);
    }
    ++stat_loaded;
    if (persist_derived) {
        Disk::GraphicsPipelineRecord native;
        for (u32 stage = 0; stage < GRAPHICS_STAGE_COUNT; ++stage) {
            if (stages[stage]) {
                PostShader(*stages[stage]);
                native.shaders[stage] = stages[stage]->record->id;
            }
        }
        native.state = key.state;
        native.targets = key.targets;
        native.push_constant_size = pipeline->push_constant_size;
        native.viewport_count = pipeline->viewport_count;
        PostGraphicsRecord(native);
    }
}

void PipelineCache::Impl::PreloadCompute(
    const Disk::ComputePipelineRecord& record,
    const std::unordered_map<Disk::ContentId, StageArtifact, Disk::ContentIdHash>& shaders) {
    const auto it = shaders.find(record.shader);
    if (it == shaders.end() || it->second.record->stage != STAGE_COMPUTE) {
        NoteRow("disk cache: compute pipeline record refers to a missing shader record");
        NotePreloadStep();
        return;
    }
    ComputeKey key;
    key.hash = it->second.record->program_hash;
    key.environment_flags = record.environment_flags;
    key.local_memory_size = record.local_memory_size;
    key.shared_memory_size = record.shared_memory_size;
    auto saved = std::make_shared<PendingKey::SavedRecipe>();
    saved->queries = it->second.record->queries;
    saved->build = [this, key, artifact = it->second, layout = record.compute_layout](
                       const std::shared_ptr<PendingKey>& pending) {
        SCOPE_EXIT {
            ReleasePending(pending_compute, key, pending);
            NotePreloadStep();
        };
        BuildSavedCompute(key, artifact, layout, false);
    };
    QueueSavedRecipe(pending_compute, key, std::move(saved));
}

void PipelineCache::Impl::BuildSavedCompute(const ComputeKey& key, const StageArtifact& artifact,
                                            const VC::ComputeDriverLayout& layout,
                                            bool persist_derived) {
    if (stopping.load()) {
        return;
    }
    auto pipeline = AssembleCompute(artifact, layout);
    if (!pipeline) {
        return;
    }
    {
        std::scoped_lock lock{pipeline_mutex};
        auto& variants = compute[key];
        if (pipeline->log) {
            pipeline->log->from_disk = true;
            pipeline->log->variant = static_cast<u32>(variants.size());
        }
        pipeline->arrival = PipelineBase::Arrival::Preloaded;
        pipeline->observed.store(persist_derived, std::memory_order_relaxed);
        variants.push_back(pipeline);
    }
    ++stat_loaded;
    if (persist_derived) {
        PostShader(artifact);
        Disk::ComputePipelineRecord native;
        native.shader = artifact.record->id;
        native.environment_flags = key.environment_flags;
        native.local_memory_size = key.local_memory_size;
        native.shared_memory_size = key.shared_memory_size;
        native.compute_layout = layout;
        native.push_constant_size = pipeline->push_constant_size;
        PostComputeRecord(native);
    }
}

namespace {

std::optional<RenderPassKey> ResolvePass(const Device& device, const GuestRenderPassKey& guest) {
    RenderPassKey pass;
    pass.samples = guest.samples;
    const auto resolve = [&](s32 format, bool depth, s32& out) {
        if (format == 0) {
            return true;
        }
        const auto host = ResolveHostFormat(device, format);
        if (!host || !host->attachable || (host->depth || host->stencil) != depth) {
            return false;
        }
        const auto& limits = device.GetPhysical().GetProperties().limits;
        const auto samples = depth ? limits.framebufferDepthSampleCounts
                                   : limits.framebufferColorSampleCounts;
        if ((samples & guest.samples) == 0) {
            return false;
        }
        out = static_cast<s32>(host->format);
        return true;
    };
    for (u32 slot = 0; slot < MAX_COLOR_TARGETS; ++slot) {
        if (!resolve(guest.color[slot], false, pass.color[slot])) {
            return std::nullopt;
        }
    }
    return resolve(guest.depth, true, pass.depth) ? std::optional{pass} : std::nullopt;
}

bool CopyObservation(Discovery::Inputs& inputs, u32 stage, const StageProgram& source) {
    if (source.hash == 0) {
        return true;
    }
    if (!source.control || source.control->size() > Discovery::MAX_CONTROL_BYTES ||
        !source.code || source.code->size() > Discovery::MAX_CODE_BYTES) {
        return false;
    }
    inputs.programs[stage] = {source.hash, *source.control, *source.code};
    return true;
}

class DiscoveryOracle final : public TextureOracle {
public:
    explicit DiscoveryOracle(std::span<const TextureQuery> queries_) : queries(queries_) {}

    TextureInfo Query(u32 stage, const VC::NvnHandleRecord& record) const override {
        std::optional<TextureInfo> found;
        for (const auto& query : queries) {
            const auto& saved = query.record;
            if (query.stage != stage || saved.bank != record.bank ||
                saved.offset != record.offset || saved.storage_image != record.storage_image) {
                continue;
            }
            if (found && (found->type != query.info.type || found->format != query.info.format ||
                          found->is_integer != query.info.is_integer)) {
                throw UncapturedTextureQuery{};
            }
            found = query.info;
        }
        if (!found) {
            throw UncapturedTextureQuery{};
        }
        return *found;
    }

private:
    std::span<const TextureQuery> queries;
};

}

void PipelineCache::Impl::ObserveGraphics(const GraphicsRequest& request,
                                         const GraphicsPipeline& pipeline) try {
    const auto pass = ResolvePass(device, *request.guest_targets);
    if (!pass || *pass != request.targets || pipeline.queries.size() > Discovery::MAX_QUERIES) {
        return;
    }
    Discovery::Inputs inputs;
    inputs.state = request.state;
    inputs.targets = *request.guest_targets;
    for (u32 stage = 0; stage < GRAPHICS_STAGE_COUNT; ++stage) {
        if (!CopyObservation(inputs, stage, request.stages[stage])) {
            return;
        }
    }
    inputs.queries = pipeline.queries;
    PostDiscovery(std::move(inputs));
} catch (const std::exception& error) {
    discovery_recording = false;
    LOG_WARNING(Render_Vulkan, "[nvn] portable discovery observation failed: {}", error.what());
}

void PipelineCache::Impl::ObserveCompute(const ComputeRequest& request,
                                        const ComputePipeline& pipeline) try {
    Discovery::Inputs inputs;
    inputs.compute_local_memory_size = request.environment.compute_local_memory_size;
    inputs.compute_shared_memory_size = request.environment.compute_shared_memory_size;
    if (pipeline.queries.size() <= Discovery::MAX_QUERIES &&
        CopyObservation(inputs, STAGE_COMPUTE, request.program)) {
        inputs.queries = pipeline.queries;
        PostDiscovery(std::move(inputs));
    }
} catch (const std::exception& error) {
    discovery_recording = false;
    LOG_WARNING(Render_Vulkan, "[nvn] portable discovery observation failed: {}", error.what());
}

void PipelineCache::Impl::PostDiscovery(Discovery::Inputs inputs) {
    size_t size = sizeof(inputs) + inputs.queries.size() * sizeof(TextureQuery);
    for (const auto& program : inputs.programs) {
        size += program.control.size() + program.code.size();
    }
    constexpr size_t MAX_QUEUED_BYTES = 8 * 1024 * 1024;
    if (discovery_queued_bytes.fetch_add(size) + size > MAX_QUEUED_BYTES) {
        discovery_queued_bytes.fetch_sub(size);
        const u64 dropped = discovery_queue_dropped.fetch_add(1) + 1;
        if (std::has_single_bit(dropped)) {
            LOG_WARNING(Render_Vulkan,
                        "[nvn] portable discovery writer queue full: {} observations skipped",
                        dropped);
        }
        return;
    }
    writer.Post([this, inputs = std::move(inputs), size] {
        discovery_queued_bytes.fetch_sub(size);
        if (!discovery_recording.load()) {
            return;
        }
        std::vector<u8> encoded;
        try {
            encoded = Discovery::Encode(inputs);
        } catch (const std::exception& error) {
            discovery_recording = false;
            LOG_WARNING(Render_Vulkan, "[nvn] encoding a portable observation failed: {}", error.what());
            return;
        }
        if (encoded.empty()) {
            return;
        }
        std::scoped_lock file_lock{discovery_file_mutex};
        using Result = Discovery::RotatingWriter::Result;
        const auto drain = [&] {
            if (!discovery_overflow_ready) return;
            size_t rejected = 0;
            if (!discovery_retry.Drain(discovery_appender, rejected) &&
                std::has_single_bit(++discovery_retry_failures)) {
                LOG_WARNING(Render_Vulkan,
                            "[nvn] portable discovery overflow retry failed {} times; "
                            "{} observations remain queued",
                            discovery_retry_failures, discovery_retry.Size());
            }
            if (rejected != 0) LOG_WARNING(Render_Vulkan,
                                          "[nvn] portable discovery: {} observations exceed overflow limit",
                                          rejected);
        };
        const auto defer = [&](std::vector<u8> value) {
            if (!discovery_retry.Push(std::move(value))) {
                if (std::has_single_bit(++discovery_write_dropped)) {
                    LOG_WARNING(Render_Vulkan, "[nvn] portable discovery retry queue full: {} observations skipped",
                                discovery_write_dropped);
                }
            }
        };
        drain();
        if (discovery_retry.Contains(encoded)) return;
        if (discovery_overflow_ready) {
            bool found = false;
            if (!discovery_appender.Contains(encoded, found)) {
                defer(std::move(encoded));
                drain();
                return;
            } else if (found) {
                return;
            }
        }
        if (discovery_primary_ready) {
            const auto primary = discovery_primary.Append(encoded, false);
            if (primary == Result::Written || primary == Result::Duplicate) return;
            if (primary == Result::IoError) {
                discovery_primary_ready = false;
                LOG_WARNING(Render_Vulkan, "[nvn] portable discovery primary changed or cannot be written; using overflow");
            }
        }
        if (!discovery_overflow_ready) {
            if (std::has_single_bit(++discovery_write_dropped)) {
                LOG_WARNING(Render_Vulkan,
                            "[nvn] portable discovery: {} observations could not be recorded",
                            discovery_write_dropped);
            }
            return;
        }
        defer(std::move(encoded));
        drain();
    });
}

std::vector<Discovery::Inputs> PipelineCache::Impl::ReadObservedInputs(bool can_record) try {
    std::vector<Discovery::Inputs> observations;
    const auto& build = options.game_build_id;
    if ((!options.read_portable_discovery && !options.record_portable_discovery) ||
        !Discovery::HasIdentity(options.title_id, build)) {
        return observations;
    }
    const auto primary = options.directory / Discovery::FileName(options.title_id, build);
    auto overflow = primary;
    overflow += ".overflow";
    const auto load = [&](const auto& path, auto& target_writer, bool repair) {
        std::vector<Discovery::Inputs> records;
        const bool write = can_record && options.record_portable_discovery && target_writer.Lock(path);
        const auto result = Discovery::Load(path, options.title_id, build, records);
        const bool prepared =
            write && (result.status == Disk::LoadStatus::Missing
                          ? Discovery::Save(path, options.title_id, build, records)
                          : result.status == Disk::LoadStatus::Loaded &&
                                (repair || !result.HasBadTail()));
        const bool ready = prepared && target_writer.Open(options.title_id, build, records,
                                                           repair && result.HasBadTail());
        if (options.read_portable_discovery) {
            observations.insert(observations.end(), std::make_move_iterator(records.begin()),
                                std::make_move_iterator(records.end()));
        }
        return ready;
    };
    discovery_primary_ready = load(primary, discovery_primary, false);
    discovery_overflow_ready = load(overflow, discovery_appender, true);
    discovery_recording.store(discovery_primary_ready || discovery_overflow_ready,
                              std::memory_order_release);
    return observations;
} catch (const std::exception& error) {
    LOG_WARNING(Render_Vulkan, "[nvn] could not open portable observations: {}", error.what());
    return {};
}

template <typename Key>
void PipelineCache::Impl::BuildObserved(const Key& key,
                                        const Discovery::Inputs& observation) {
    if (stopping.load() || !DiskEnabled()) {
        return;
    }
    std::array<StageProgram, STAGE_COUNT> programs{};
    DiscoveryOracle oracle{observation.queries};
    TranslateInput input;
    input.purpose = TranslateInput::Purpose::Prefetch;
    input.oracle = &oracle;
    for (u32 stage = 0; stage < STAGE_COUNT; ++stage) {
        const auto& source = observation.programs[stage];
        if (source.hash != 0) {
            programs[stage] = {source.hash, &source.control, &source.code};
            input.programs[stage] = &programs[stage];
        }
    }
    VC::NvnEnvironmentOptions environment;
    TranslationState translation;
    if constexpr (std::is_same_v<Key, ComputeKey>) {
        environment.compute_local_memory_size = observation.compute_local_memory_size;
        environment.compute_shared_memory_size = observation.compute_shared_memory_size;
        input.environment = &environment;
        input.extra_key = key.environment_flags | (u64{key.local_memory_size} << 8) |
                          (u64{key.shared_memory_size} << 40);
    } else {
        translation = MakeTranslationState(key.state, key.targets, vertex_input_mode,
                                           must_emulate_scaled_formats);
        input.translation = &translation;
    }
    TranslateOutput translated;
    try {
        if (!Translate(input, translated) || !DiskEnabled()) {
            return;
        }
    } catch (const UncapturedTextureQuery&) {
        return;
    }
    if constexpr (std::is_same_v<Key, ComputeKey>) {
        BuildSavedCompute(key, translated.stages[STAGE_COMPUTE], translated.compute_layout, true);
    } else {
        BuildSavedGraphics(key, translated.stages, true);
    }
}

void PipelineCache::Impl::NoteLoadedPrograms(std::span<const StageProgram> stages) {
    if (loader_done.load(std::memory_order_relaxed) || !options.read_portable_discovery) {
        return;
    }
    std::scoped_lock lock{gpl_mutex};
    for (const StageProgram& stage : stages) {
        if (stage.hash != 0) {
            loaded_programs.push_back(stage.hash);
        }
    }
    loaded_recipes_done = false;
}

void PipelineCache::Impl::PrepareObservedInputs(std::span<Discovery::Inputs> observations,
                                                std::stop_token stop) {
    const auto burst_end = std::chrono::steady_clock::now() + std::chrono::seconds{8};
    const auto enqueue = [&](Discovery::Inputs& observation, bool loaded, const auto& key,
                             const auto& live, auto& pending) {
        using Variants = typename std::remove_reference_t<decltype(live)>::mapped_type;
        Variants variants;
        {
            std::unique_lock lock{pipeline_mutex};
            const size_t limit = std::chrono::steady_clock::now() < burst_end ? 8 : loaded ? 4 : 2;
            portable_cv.wait(lock, stop, [&] {
                return portable_pending < limit &&
                       (portable_pending == 0 || !pending.contains(key));
            });
            if (stop.stop_requested() || pending.contains(key)) {
                return;
            }
            if (const auto it = live.find(key); it != live.end()) {
                variants = it->second;
            }
        }
        DiscoveryOracle oracle{observation.queries};
        for (const auto& pipeline : variants) {
            try {
                if (pipeline->QueriesMatch(oracle)) {
                    return;
                }
            } catch (const UncapturedTextureQuery&) {
            }
        }
        auto saved = std::make_shared<PendingKey::SavedRecipe>();
        saved->queries = observation.queries;
        saved->build = [this, &pending, key, source = std::move(observation)](
                           const std::shared_ptr<PendingKey>& group) {
            SCOPE_EXIT {
                ReleasePending(pending, key, group);
            };
            BuildObserved(key, source);
        };
        QueueSavedRecipe(pending, key, std::move(saved), true);
    };
    std::vector<RecipeSchedule::Hashes> recipes(observations.size());
    for (size_t index = 0; index < recipes.size(); ++index) {
        std::ranges::transform(observations[index].programs, recipes[index].begin(),
                               &Discovery::Program::hash);
    }
    RecipeSchedule schedule{std::move(recipes)};
    size_t for_loaded = 0;
    u64 batch = 0;
    auto last_load = std::chrono::steady_clock::now();
    while (!stop.stop_requested() && DiskEnabled()) {
        if (live_recipe_compiles.load(std::memory_order_acquire) != 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds{8});
            continue;
        }
        {
            std::scoped_lock lock{gpl_mutex};
            if (!loaded_programs.empty()) {
                const auto now = std::chrono::steady_clock::now();
                batch += now - last_load > std::chrono::seconds{1};
                last_load = now;
            }
            for (const u64 hash : loaded_programs) {
                schedule.OnProgramLoaded(hash, batch);
            }
            loaded_programs.clear();
            loaded_recipes_done = schedule.LoadedDone();
        }
        const auto pick = schedule.Next();
        if (!pick) {
            break;
        }
        for_loaded += pick->loaded;
        auto& observation = observations[pick->index];
        if (const u64 hash = observation.programs[STAGE_COMPUTE].hash; hash != 0) {
            ComputeKey key;
            key.hash = hash;
            key.environment_flags = (observation.compute_local_memory_size ? ENV_LOCAL_MEMORY : 0u) |
                                    (observation.compute_shared_memory_size ? ENV_SHARED_MEMORY : 0u);
            key.local_memory_size = observation.compute_local_memory_size.value_or(0);
            key.shared_memory_size = observation.compute_shared_memory_size.value_or(0);
            enqueue(observation, pick->loaded, key, compute, pending_compute);
        } else if (const auto pass = ResolvePass(device, observation.targets)) {
            GraphicsRequest request;
            GraphicsKey key;
            for (u32 stage = 0; stage < GRAPHICS_STAGE_COUNT; ++stage) {
                const auto& source = observation.programs[stage];
                if (source.hash != 0) {
                    request.stages[stage] = {source.hash, &source.control, &source.code};
                    key.hashes[stage] = source.hash;
                }
            }
            request.targets = *pass;
            request.state = observation.state;
            SetGraphicsKeyState(request);
            key.targets = *pass;
            key.state = request.state;
            key.Finalize();
            ObserveProgram(request);
            enqueue(observation, pick->loaded, key, graphics, pending_graphics);
        }
    }
    workers->WaitForRequests(stop);
    LOG_INFO(Render_Vulkan,
             "[nvn] recorded pipelines: {} prepared, {} of them early because the game had loaded "
             "their programs",
             observations.size(), for_loaded);
}

void PipelineCache::Impl::RunLoader(std::stop_token stop) {
    Common::SetCurrentThreadName("NvnPipelineLoad");
    const auto mark_queued = [this] {
        {
            std::scoped_lock lock{loader_mutex};
            loader_queued = true;
        }
        loader_cv.notify_all();
    };
    const auto finish = [this, &mark_queued] {
        mark_queued();
        {
            std::scoped_lock lock{loader_mutex};
            loader_done = true;
        }
        loader_cv.notify_all();
    };
    bool complete_reported = false;
    try {
        Disk::Contents contents;
        const Disk::LoadResult result = Disk::LoadFile(disk_path, disk_header, contents);
        switch (result.status) {
        case Disk::LoadStatus::Missing:
            break;
        case Disk::LoadStatus::Rejected:
            ++stat_disk_rejected;
            contents = {};
            LOG_WARNING(Render_Vulkan, "[nvn] pipeline cache {} rejected ({}); starting fresh",
                        disk_path.string(), result.reason);
            break;
        case Disk::LoadStatus::Loaded:
            if (result.HasBadTail()) {
                LOG_WARNING(Render_Vulkan,
                            "[nvn] pipeline cache {}: {} after {} valid records; the rest is "
                            "dropped",
                            disk_path.string(), result.reason, result.records);
            }
            break;
        }
        const bool prepared = Disk::PrepareFile(disk_path, disk_header, result) &&
                              appender.Open(disk_path);
        if (!prepared) {
            LOG_ERROR(Render_Vulkan, "[nvn] pipeline cache {} cannot be written; disk cache off",
                      disk_path.string());
            writer.SetState(DiskWriter::State::Disabled);
        } else {
            Disk::PruneCacheFiles(options.directory, disk_path, MAX_CACHE_FILES);
            writer.SetState(DiskWriter::State::Ready);
        }

        std::unordered_map<Disk::ContentId, StageArtifact, Disk::ContentIdHash> shaders;
        shaders.reserve(contents.shaders.size());
        auto observations = ReadObservedInputs(prepared);
        for (Disk::ShaderRecord& record : contents.shaders) {
            StageArtifact artifact;
            if (record.has_program_constants) {
                artifact.constants =
                    std::make_shared<const std::vector<u32>>(std::move(record.program_constants));
                record.program_constants.clear();
            }
            const Disk::ContentId id = record.id;
            artifact.record = std::make_shared<const Disk::ShaderRecord>(std::move(record));
            shaders[id] = std::move(artifact);
        }
        {
            std::scoped_lock lock{written_mutex};
            for (const auto& [id, artifact] : shaders) {
                written_shaders.insert(id);
            }
        }
        for (Disk::GraphicsPipelineRecord& record : contents.graphics) {
            Disk::CanonicalizeState(record.state, vertex_input_mode);
        }
        const auto preload_start = std::chrono::steady_clock::now();
        if (options.preload && workers && !stop.stop_requested()) {
            const size_t total = contents.graphics.size() + contents.compute.size();
            if (options.load_progress != nullptr && total != 0) {
                preload_total = total;
                preload_reporting = true;
                options.load_progress->Report(VideoCore::LoadCallbackStage::Prepare, 0, 0);
                options.load_progress->Report(VideoCore::LoadCallbackStage::Build, 0, total);
            }
            const auto queue_compute = [this, &shaders](const Disk::ComputePipelineRecord& record) {
                {
                    std::scoped_lock lock{written_mutex};
                    if (!written_pipelines.insert(SignatureOf(Disk::EncodeComputePipeline(record)))
                             .second) {
                        NotePreloadStep();
                        return;
                    }
                }
                PreloadCompute(record, shaders);
            };
            const bool interleave = options.title_id == Settings::MarioKartWorldProgramId;
            auto compute_record = contents.compute.begin();
            for (const Disk::GraphicsPipelineRecord& record : contents.graphics) {
                if (stop.stop_requested()) {
                    break;
                }
                if (interleave && compute_record != contents.compute.end()) {
                    queue_compute(*compute_record++);
                }
                {
                    std::scoped_lock lock{written_mutex};
                    if (!written_pipelines.insert(SignatureOf(Disk::EncodeGraphicsPipeline(record)))
                             .second) {
                        NotePreloadStep();
                        continue;
                    }
                }
                PreloadGraphics(record, shaders);
            }
            for (; compute_record != contents.compute.end(); ++compute_record) {
                if (stop.stop_requested()) {
                    break;
                }
                queue_compute(*compute_record);
            }
            mark_queued();
            workers->WaitForRequests(stop);
        } else {
            {
                std::scoped_lock lock{written_mutex};
                for (const auto& record : contents.graphics) {
                    written_pipelines.insert(SignatureOf(Disk::EncodeGraphicsPipeline(record)));
                }
                for (const auto& record : contents.compute) {
                    written_pipelines.insert(SignatureOf(Disk::EncodeComputePipeline(record)));
                }
            }
            mark_queued();
        }
        if (preload_reporting) {
            options.load_progress->Report(VideoCore::LoadCallbackStage::Complete, 0, 0);
            complete_reported = true;
        }
        if (options.preload && workers && !observations.empty()) {
            PrepareObservedInputs(observations, stop);
        }
        if (options.preload && workers && GplEnabled() && !LinkPreload() && !stop.stop_requested()) {
            QueueWarmShaderParts(contents.graphics, shaders);
        }
        if (!stop.stop_requested()) {
            if (result.status == Disk::LoadStatus::Loaded) {
                LOG_INFO(Render_Vulkan,
                         "[nvn] pipeline cache preload: {} shader, {} graphics, {} compute "
                         "records read, {} ms",
                         contents.shaders.size(), contents.graphics.size(), contents.compute.size(),
                         std::chrono::duration_cast<std::chrono::milliseconds>(
                             std::chrono::steady_clock::now() - preload_start)
                             .count());
            }
            LogCounts();
        }
    } catch (const std::exception& e) {
        LOG_ERROR(Render_Vulkan, "[nvn] pipeline cache load failed: {}", e.what());
        writer.SetState(DiskWriter::State::Disabled);
        if (preload_reporting && !complete_reported) {
            options.load_progress->Report(VideoCore::LoadCallbackStage::Complete, 0, 0);
        }
    }
    finish();
}

}
