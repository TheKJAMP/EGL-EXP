// SPDX-FileCopyrightText: Copyright 2026 Vortex727 (FUKKO)
// SPDX-License-Identifier: GPL-3.0-or-later


#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstdlib>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_set>

#include <boost/container/small_vector.hpp>

#include <fmt/format.h>

#include "common/game_presets.h"
#include "common/logging.h"
#include "common/scope_exit.h"
#include "video_core/renderer_vulkan/nvn/nvn_debug.h"
#include "video_core/renderer_vulkan/nvn/nvn_pipeline_impl.h"

namespace Vulkan::Nvn {

namespace {
bool AllowSpeculativeLibraryWarmup(u64 title_id, const Device& device) {
    constexpr u64 LIMITED_VRAM = u64{8} << 30;
    return title_id != Settings::MarioKartWorldProgramId || !device.IsNvidia() ||
           device.GetMainHeapSize() > LIMITED_VRAM;
}

bool AllowLiveGplOptimization(u64 title_id, const Device& device) {
    if (title_id != Settings::MarioKartWorldProgramId ||
        (!device.IsNvidia() && device.GetDriverID() != VK_DRIVER_ID_AMD_PROPRIETARY)) {
        return true;
    }
    static const bool enabled = [] {
        const char* value = std::getenv("EDEN_NX2_NVN_GPL_OPTIMIZE");
        if (value && std::string_view{value} == "1") {
            return true;
        }
        LOG_INFO(Render_Vulkan, "[nvn] Mario Kart World: keeping fast-linked graphics pipelines "
                                "during play to avoid competing whole-pipeline builds");
        return false;
    }();
    return enabled;
}

thread_local bool warming_thread = false;

void RaiseTo(std::atomic<u64>& longest, u64 value) {
    u64 current = longest.load(std::memory_order_relaxed);
    while (current < value &&
           !longest.compare_exchange_weak(current, value, std::memory_order_relaxed)) {
    }
}

u64 NanosecondsSince(std::chrono::steady_clock::time_point start) {
    return static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                std::chrono::steady_clock::now() - start)
                                .count());
}

struct WarmupChoiceTimes {
    std::atomic<u64> total_ns{};
    std::atomic<u64> longest_ns{};
};
WarmupChoiceTimes warmup_choice_times;

void ReportFirstUses(std::mutex& mutex, Detail::ProgramWarmup& warmup,
                     Detail::ProgramWarmup::Inbox& inbox,
                     const Detail::ProgramWarmup::Activity& activity,
                     const GraphicsPipelineLibraryCache& libraries) {
    std::unique_lock lock{mutex, std::try_to_lock};
    if (!lock) {
        return;
    }
    inbox.Deliver(warmup);
    if (!warmup.TakeChanged()) {
        return;
    }
    const auto uses = warmup.Uses();
    const auto backlog = warmup.Backlog();
    lock.unlock();
    LOG_INFO(Render_Vulkan,
             "[nvn] first use of programs after creation: {} within 0.1 s, {} within 1 s, {} "
             "within 5 s, {} within 20 s, {} later, {} not announced; prepared with the same "
             "recipe {}, with an alternate {}, with another recipe {}, not prepared {} ({} of them "
             "within 1 s, {} later); prepared {} recipes and {} alternates, {} vertex type guesses corrected from the program; {} deleted before they were "
             "prepared; still to prepare: {} matched or new, {} guesses, {} alternates",
             uses.ages[0], uses.ages[1], uses.ages[2], uses.ages[3], uses.ages[4],
             uses.unannounced, uses.same_recipe, uses.alternate_recipe, uses.other_recipe,
             uses.unprepared, uses.unprepared_ages[0] + uses.unprepared_ages[1],
             uses.unprepared_ages[2] + uses.unprepared_ages[3] + uses.unprepared_ages[4],
             uses.recipes_prepared, uses.alternates_prepared, uses.corrected, uses.released, backlog.pending,
             backlog.guesses, backlog.alternates);
    constexpr u64 MS = 1'000'000;
    const auto parts = libraries.WaitsForWarmParts();
    const auto slow = libraries.SlowDrawParts();
    LOG_INFO(Render_Vulkan,
             "[nvn] program warmup: draws waited {} times, {} ms in total (longest {} ms) for a "
             "part in the warmup and {} times, {} ms (longest {} ms) for a translation in another "
             "thread; draws compiled {} parts of 2 ms or more themselves, {} ms (longest {} ms); the "
             "warmup workers stood back {} ms for live compiles",
             parts.count, parts.total_ns / MS, parts.longest_ns / MS, activity.hold_waits.load(),
             activity.hold_wait_ns.load() / MS, activity.hold_wait_longest_ns.load() / MS,
             slow.count, slow.total_ns / MS, slow.longest_ns / MS,
             activity.yielded_ns.load() / MS);
    const auto notes = inbox.Times();
    LOG_INFO(Render_Vulkan,
             "[nvn] program warmup notes: {} left by draws and program creation, {} us in total "
             "(longest {} us); workers chose their next program in {} us in total (longest {} us)",
             notes.count, notes.total_ns / 1000, notes.longest_ns / 1000,
             warmup_choice_times.total_ns.load() / 1000,
             warmup_choice_times.longest_ns.load() / 1000);
}
}

bool PipelineCache::Impl::ShaderSet::QueriesMatch(const TextureOracle& oracle) const {
    for (const StageArtifact& stage : translated.stages) {
        if (!stage.record) {
            continue;
        }
        for (const TextureQuery& query : stage.record->queries) {
            if (!query.Matches(oracle.Query(query.stage, query.record))) {
                return false;
            }
        }
    }
    return true;
}

TranslationReads PipelineCache::Impl::ShaderSet::Reads() const {
    const auto& stages = translated.stages;
    const bool geometry = stages[STAGE_GEOMETRY].record != nullptr;
    return {
        .input_types = stages[STAGE_VERTEX].record ? stages[STAGE_VERTEX].record->input_types : 0U,
        .vertex_types = stages[STAGE_VERTEX].record ? stages[STAGE_VERTEX].types_read : 0U,
        .color_outputs = stages[STAGE_FRAGMENT].record ? stages[STAGE_FRAGMENT].types_read : 0U,
        .topology = geometry,
        .point_size = geometry || stages[STAGE_MESH].record != nullptr,
    };
}

bool PipelineCache::Impl::ShaderSet::StateMatches(const TranslationState& current) const {
    const auto reads = Reads();
    const auto wanted = VisibleState(current, reads);
    return std::ranges::any_of(states, [&](const TranslationState& state) {
        const auto known = VisibleState(state, reads);
        return std::memcmp(&known, &wanted, sizeof(known)) == 0;
    });
}

std::shared_ptr<PipelineCache::Impl::ShaderSet> PipelineCache::Impl::FindShaderSet(
    const TranslationKey& key, const TextureOracle& oracle) {
    std::scoped_lock lock{translation_mutex};
    const auto it = translations.find(key);
    if (it == translations.end()) {
        return nullptr;
    }
    for (const std::shared_ptr<ShaderSet>& set : it->second) {
        if (set->StateMatches(key.state) && set->QueriesMatch(oracle)) {
            if (!warming_thread &&
                std::ranges::none_of(set->states, [&](const TranslationState& state) {
                    return std::memcmp(&state, &key.state, sizeof(state)) == 0;
                })) {
                ++stat_sets_other_state;
            }
            return set;
        }
    }
    return nullptr;
}

void PipelineCache::Impl::NoteShaderSetMiss(const TranslationKey& key) {
    std::scoped_lock lock{translation_mutex};
    const auto it = translations.find(key);
    if (it == translations.end()) {
        ++stat_set_misses_new;
    } else if (std::ranges::any_of(it->second, [&](const std::shared_ptr<ShaderSet>& set) {
                   return set->StateMatches(key.state);
               })) {
        ++stat_set_misses_textures;
    } else {
        ++stat_set_misses_state;
    }
}

std::shared_ptr<PipelineCache::Impl::ShaderSet> PipelineCache::Impl::AddShaderSet(
    const TranslationKey& key, TranslateOutput translated) {
    auto set = std::make_shared<ShaderSet>();
    set->translated = std::move(translated);
    set->states.push_back(key.state);
    std::scoped_lock lock{translation_mutex};
    translations[key].push_back(set);
    return set;
}

PipelineCache::Impl::TranslationHold::TranslationHold(Impl& impl_, const TranslationKey& key_)
    : impl{impl_}, key{key_} {
    {
        std::scoped_lock registry{impl.translation_mutex};
        auto& slot = impl.translation_flights[key];
        if (!slot) {
            slot = std::make_shared<TranslationFlight>();
        }
        flight = slot;
        ++flight->users;
    }
    lock = std::unique_lock{flight->mutex, std::try_to_lock};
    if (!lock.owns_lock()) {
        const auto start = std::chrono::steady_clock::now();
        lock.lock();
        if (!warming_thread) {
            auto& activity = impl.warmup_activity;
            const u64 ns = NanosecondsSince(start);
            ++activity.hold_waits;
            activity.hold_wait_ns += ns;
            RaiseTo(activity.hold_wait_longest_ns, ns);
        }
    }
}

PipelineCache::Impl::TranslationHold::~TranslationHold() {
    lock.unlock();
    std::scoped_lock registry{impl.translation_mutex};
    if (--flight->users == 0) {
        impl.translation_flights.erase(key);
    }
}

void PipelineCache::Impl::CreateShaderSetObjects(
    ShaderSet& set, const std::shared_ptr<const SharedPipelineLayout>& layout) {
    std::call_once(set.created, [&] {
        for (const StageArtifact& stage : set.translated.stages) {
            if (!stage.record) {
                continue;
            }
            const auto& words = stage.record->spirv;
            const size_t size = words.size() * sizeof(u32);
            const u64 hash = Common::CityHash64(reinterpret_cast<const char*>(words.data()), size);
            auto& shared = set.modules[stage.record->stage];
            {
                std::scoped_lock lock{translation_mutex};
                const auto [first, last] = shader_modules.equal_range(hash);
                const auto it = std::find_if(first, last, [&](const auto& item) {
                    return item.second->source->spirv == words;
                });
                if (it != last) {
                    shared = it->second;
                    ++stat_gpl_modules_reused;
                } else {
                    shared = std::make_shared<SharedModule>();
                    shared->source = stage.record;
                    shader_modules.emplace(hash, shared);
                }
            }
            std::call_once(shared->created, [&] {
                shared->module = device.GetLogical().CreateShaderModule({
                    .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                    .codeSize = size,
                    .pCode = words.data(),
                });
            });
        }
        set.layout = layout;
    });
}

void PipelineCache::Impl::QueueOptimize(std::shared_ptr<GraphicsPipeline> pipeline,
                                        std::shared_ptr<ShaderSet> set,
                                        const GraphicsFixedState& state,
                                        const RenderPassKey& targets) {
    if (!optimize_workers || !AllowLiveGplOptimization(options.title_id, device)) {
        return;
    }
    {
        std::scoped_lock lock{gpl_mutex};
        ++gpl_outstanding;
    }
    optimize_workers->QueueWork([this, pipeline = std::move(pipeline), set = std::move(set),
                                 state, targets] {
        {
            std::unique_lock lock{async_mutex};
            async_cv.wait(lock, [this] { return async_outstanding == 0 || stopping.load(); });
        }
        if (!stopping.load()) {
            const auto start = std::chrono::steady_clock::now();
            try {
                boost::container::small_vector<VkPipelineShaderStageCreateInfo,
                                               GRAPHICS_STAGE_COUNT>
                    stage_infos;
                bool has_tessellation = false;
                for (const u32 stage : PIPELINE_ORDER) {
                    if (!set->translated.stages[stage].record) {
                        continue;
                    }
                    has_tessellation |= stage == STAGE_TESS_CONTROL || stage == STAGE_TESS_EVAL;
                    stage_infos.push_back({
                        .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                        .pNext = nullptr,
                        .flags = 0,
                        .stage = VkStageOf(stage),
                        .module = *set->modules[stage]->module,
                        .pName = "main",
                        .pSpecializationInfo = nullptr,
                    });
                }
                std::vector<std::string> issues;
                GraphicsPipelineDescription description;
                DescribeGraphicsPipeline(
                    device,
                    GraphicsPipelineParams{
                        .state = &state,
                        .targets = &targets,
                        .render_pass = pipeline->render_pass,
                        .layout = pipeline->layout,
                        .stages = stage_infos,
                        .viewport_count = pipeline->viewport_count,
                        .attributes_read = pipeline->attributes_read,
                        .color_outputs_written = pipeline->color_outputs_written,
                        .has_tessellation = has_tessellation,
                        .mesh = pipeline->mesh,
                        .vertex_input = vertex_input_mode,
                        .dynamic_fixed = pipeline->dynamic_fixed,
                        .dynamic_blend = pipeline->dynamic_blend,
                        .dynamic_alpha_to_coverage = pipeline->dynamic_alpha_to_coverage,
                    },
                    description, issues);
                pipeline->optimized =
                    device.GetLogical().CreateGraphicsPipeline(description.ci, *vk_cache);
                pipeline->optimized_handle.store(*pipeline->optimized,
                                                 std::memory_order_release);
                ++stat_gpl_optimized;
                ++new_since_vk_write;
            } catch (const std::exception& e) {
                ++stat_gpl_optimize_failed;
                NoteIssue(fmt::format("pipeline: optimized compile of a fast-linked pipeline "
                                      "failed (the fast-linked one stays): {}",
                                      FirstLine(e.what())));
            }
            const u64 ns = static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                                std::chrono::steady_clock::now() - start)
                                                .count());
            stat_gpl_optimize_ns += ns;
            if (ns > 50'000'000) {
                ++stat_gpl_optimize_slow;
            }
        }
        {
            std::scoped_lock lock{gpl_mutex};
            --gpl_outstanding;
        }
        gpl_cv.notify_all();
    });
}

void PipelineCache::Impl::OnPresent() {
    constexpr u64 REPORT_INTERVAL = 600;
    const u64 present = present_counter.fetch_add(1, std::memory_order_relaxed);
    if (warm_workers && present % REPORT_INTERVAL == REPORT_INTERVAL - 1) {
        ReportFirstUses(warmup_mutex, program_warmup, warmup_inbox, warmup_activity,
                        *library_cache);
        warmup_ready = true;
        LOG_INFO(Render_Vulkan,
                 "[nvn] compute compiles that joined one in flight: {}, waited {} us",
                 stat_compute_joined.load(), stat_compute_joined_ns.load() / 1000);
        const std::array<u64, 5> sets{
            stat_gpl_reused.load(),          stat_sets_other_state.load(),
            stat_set_misses_new.load(),      stat_set_misses_state.load(),
            stat_set_misses_textures.load(),
        };
        if (std::exchange(reported_sets, sets) != sets) {
            LOG_INFO(Render_Vulkan,
                     "[nvn] shader sets for draws: {} found translated ({} of them for a state that "
                     "differs only where the shaders do not look); translated by the draw: {} new "
                     "programs, {} for another state, {} for other textures",
                     sets[0], sets[1], sets[2], sets[3], sets[4]);
        }
    }
    QueueProgramWarmup();
}

void PipelineCache::Impl::ObserveProgram(const GraphicsRequest& request) {
    if (GplEnabled() && options.prefetch_graphics) {
        warmup_inbox.Observe(request);
        QueueProgramWarmup();
    }
}

bool PipelineCache::Impl::WarmupMustYield() const {
    return stopping.load() ||
           live_recipe_compiles.load() >= (std::max)(async_worker_count, size_t{1});
}

bool PipelineCache::Impl::MayWarmPrograms() const {
    return warm_workers && options.prefetch_graphics &&
           (loader_done.load() || loaded_recipes_done.load()) && !stopping.load() &&
           AllowSpeculativeLibraryWarmup(options.title_id, device) && !ShaderLog::Enabled() &&
           Debug::Get().dump_spirv.empty();
}

bool PipelineCache::Impl::WarmComputePromptly(const StageProgram& program,
                                              const std::shared_ptr<const void>& owner) {
    if (!prompt_workers || !owner || !program.hash || !program.code || !program.control ||
        !MayWarmPrograms()) {
        return false;
    }
    {
        std::scoped_lock lock{gpl_mutex};
        if (prompt_seen.contains(program.hash)) {
            return true;
        }
        if (warmups_paused || prompt_running >= prompt_threads) {
            return false;
        }
        prompt_seen.insert(program.hash);
        ++prompt_running;
        ++gpl_outstanding;
    }
    const auto done = [this] {
        {
            std::scoped_lock lock{gpl_mutex};
            --prompt_running;
            --gpl_outstanding;
        }
        gpl_cv.notify_all();
    };
    try {
        prompt_workers->QueueWork(
            [this, done, work = ProgramWarmup::ComputeWork{program, owner}] {
                SCOPE_EXIT { done(); };
                if (stopping.load()) {
                    return;
                }
                try {
                    WarmCompute(work);
                } catch (const std::exception& e) {
                    LOG_DEBUG(Render_Vulkan, "[nvn] skipped compute warmup: {}", e.what());
                }
            });
    } catch (...) {
        done();
        throw;
    }
    return true;
}

void PipelineCache::Impl::QueueProgramWarmup() {
    if (!MayWarmPrograms()) {
        return;
    }
    {
        std::scoped_lock lock{gpl_mutex};
        if (warmups_paused || warming_programs >= warm_worker_limit ||
            !(warmup_inbox.Waiting() || warmup_ready.load())) {
            return;
        }
        ++warming_programs;
        ++gpl_outstanding;
    }
    const auto done = [this] {
        {
            std::scoped_lock lock{gpl_mutex};
            --warming_programs;
            --gpl_outstanding;
        }
        gpl_cv.notify_all();
    };
    try {
        warm_workers->QueueWork([this, done] {
            SCOPE_EXIT { done(); };
            if (ShaderLog::Enabled() || !Debug::Get().dump_spirv.empty()) {
                return;
            }
            warming_thread = true;
            SCOPE_EXIT { warming_thread = false; };
            auto& activity = warmup_activity;
            while (!stopping.load()) {
                if (WarmupMustYield()) {
                    const auto start = std::chrono::steady_clock::now();
                    std::this_thread::sleep_for(std::chrono::milliseconds{1});
                    activity.yielded_ns += NanosecondsSince(start);
                    continue;
                }
                try {
                    std::optional<ProgramWarmup::ComputeWork> compute_work;
                    std::optional<ProgramWarmup::Work> work;
                    bool more = false;
                    {
                        std::scoped_lock lock{warmup_mutex};
                        const auto start = std::chrono::steady_clock::now();
                        warmup_inbox.Deliver(program_warmup);
                        compute_work = program_warmup.NextCompute();
                        if (!compute_work) {
                            work = program_warmup.Next();
                        }
                        const bool ready = program_warmup.Ready();
                        warmup_ready = ready;
                        more = !compute_work && !work && (ready || warmup_inbox.Waiting());
                        const u64 ns = NanosecondsSince(start);
                        warmup_choice_times.total_ns += ns;
                        if (ns > warmup_choice_times.longest_ns.load()) {
                            warmup_choice_times.longest_ns = ns;
                        }
                    }
                    if (more) {
                        continue;
                    }
                    if (compute_work) {
                        WarmCompute(*compute_work);
                        continue;
                    }
                    if (!work) {
                        return;
                    }
                    WarmProgram(*work);
                } catch (const std::exception& e) {
                    LOG_DEBUG(Render_Vulkan, "[nvn] skipped program warmup: {}", e.what());
                }
            }
        });
    } catch (...) {
        done();
        throw;
    }
}

void PipelineCache::Impl::WarmCompute(const ProgramWarmup::ComputeWork& work) {
    const ComputeKey key{.hash = work.program.hash, .try_switch_hash = TrySwitchesHash()};
    {
        std::scoped_lock lock{pipeline_mutex};
        if (compute.contains(key) || pending_compute.contains(key)) {
            return;
        }
    }
    const VC::NvnEnvironmentOptions environment{};
    TranslateInput input;
    input.purpose = TranslateInput::Purpose::ProgramHint;
    input.oracle = &DEFAULT_ORACLE;
    input.environment = &environment;
    input.programs[STAGE_COMPUTE] = &work.program;
    TranslateOutput translated;
    if (!Translate(input, translated) || stopping.load()) {
        return;
    }
    if (AssembleCompute(translated.stages[STAGE_COMPUTE], translated.compute_layout, false)) {
        ++stat_compute_warmed;
        ++new_since_vk_write;
    }
}

void PipelineCache::Impl::WarmProgram(const ProgramWarmup::Work& work, bool may_correct) {
    const auto& [state, targets] = work.recipe;
    const auto translation =
        MakeTranslationState(state, targets, vertex_input_mode, must_emulate_scaled_formats);
    TranslateInput input;
    input.purpose = TranslateInput::Purpose::ProgramHint;
    input.oracle = &DEFAULT_ORACLE;
    input.translation = &translation;
    for (u32 stage = 0; stage < GRAPHICS_STAGE_COUNT; ++stage) {
        if (work.stages[stage].hash) {
            input.programs[stage] = &work.stages[stage];
        }
    }

    TranslationKey key;
    for (u32 stage = 0; stage < GRAPHICS_STAGE_COUNT; ++stage) {
        key.hashes[stage] = work.stages[stage].hash;
    }
    key.state = translation;
    key.try_switch_hash = TrySwitchesHash();
    key.Finalize();
    std::shared_ptr<ShaderSet> set;
    ProgramWarmup::Recipe corrected = work.recipe;
    InputUse use;
    bool wrong_guess = false;
    {
        const TranslationHold hold{*this, key};
        set = FindShaderSet(key, DEFAULT_ORACLE);
        if (!set) {
            TranslateOutput translated;
            if (!Translate(input, translated) || stopping.load()) {
                return;
            }
            use = translated.stages[STAGE_VERTEX].input_use;
            wrong_guess = may_correct && use.Correct(corrected.state.vertex_types);
            if (!wrong_guess) {
                set = AddShaderSet(key, std::move(translated));
                if (feed_missing_inputs && (use.integers & ~use.floats) != 0) {
                    warmup_inbox.Correct(work, work.recipe, use);
                }
            }
        }
    }
    if (wrong_guess) {
        warmup_inbox.Correct(work, corrected, use);
        WarmProgram({work.stages, work.owner, corrected}, false);
        return;
    }
    std::array<const StageArtifact*, GRAPHICS_STAGE_COUNT> stages{};
    for (u32 stage = 0; stage < GRAPHICS_STAGE_COUNT; ++stage) {
        if (set->translated.stages[stage].record) {
            stages[stage] = &set->translated.stages[stage];
        }
    }
    AssembleGraphics(state, targets, stages, set, Assembly::WarmParts);
}

void PipelineCache::Impl::DeferOptimize(std::shared_ptr<GraphicsPipeline> pipeline,
                                        std::shared_ptr<ShaderSet> set,
                                        const GraphicsFixedState& state,
                                        const RenderPassKey& targets) {
    if (!optimize_workers || !pipeline || !AllowLiveGplOptimization(options.title_id, device)) {
        return;
    }
    std::scoped_lock lock{gpl_mutex};
    if (stopping.load()) {
        return;
    }
    pipeline->optimize_last_present.store(0, std::memory_order_relaxed);
    pipeline->optimize_present_count = 0;
    GraphicsPipeline* const key = pipeline.get();
    deferred_optimizes.emplace(
        key, DeferredOptimize{std::move(pipeline), std::move(set), state, targets});
    key->optimize_deferred.store(true, std::memory_order_release);
}

void PipelineCache::Impl::NoteGraphicsUsed(GraphicsPipeline& pipeline) {
    if (!pipeline.optimize_deferred.load(std::memory_order_acquire)) {
        return;
    }
    const u64 cur = present_counter.load(std::memory_order_relaxed);
    if (pipeline.optimize_last_present.load(std::memory_order_relaxed) == cur) {
        return;
    }
    std::optional<DeferredOptimize> ready;
    {
        std::scoped_lock lock{gpl_mutex};
        if (!pipeline.optimize_deferred.load(std::memory_order_relaxed) ||
            pipeline.optimize_last_present.load(std::memory_order_relaxed) == cur) {
            return;
        }
        pipeline.optimize_last_present.store(cur, std::memory_order_relaxed);
        if (++pipeline.optimize_present_count < options.gpl_optimize_after_presents) {
            return;
        }
        pipeline.optimize_deferred.store(false, std::memory_order_release);
        if (const auto it = deferred_optimizes.find(&pipeline); it != deferred_optimizes.end()) {
            ready = std::move(it->second);
            deferred_optimizes.erase(it);
        }
    }
    if (ready && !stopping.load()) {
        QueueOptimize(std::move(ready->pipeline), std::move(ready->set), ready->state,
                      ready->targets);
    }
}

void PipelineCache::Impl::PrepareProgram(const std::array<StageProgram, STAGE_COUNT>& stages,
                                         std::shared_ptr<const void> owner) {
    if (!prepare_workers || !owner || stopping.load(std::memory_order_relaxed)) {
        return;
    }
    if (GplEnabled() && options.prefetch_graphics) {
        warmup_inbox.Enqueue(stages, owner);
        QueueProgramWarmup();
    }
    constexpr size_t MAX_STAGES = 128;
    constexpr size_t MAX_BYTES = 8U << 20;
    size_t bytes = 0;
    for (const auto& stage : stages) {
        if (stage.code && stage.control) {
            bytes += stage.code->size() + stage.control->size();
        }
    }
    u32 mask = 0;
    {
        std::scoped_lock lock{lowered_mutex};
        if (preparation_stages >= MAX_STAGES || bytes > MAX_BYTES - preparation_bytes) {
            return;
        }
        for (u32 i = 0; i < stages.size(); ++i) {
            const auto& stage = stages[i];
            if (stage.hash && stage.code && stage.control && !lowered.contains(stage.hash)) {
                lowered.emplace(stage.hash, std::make_shared<Lowering>());
                mask |= 1U << i;
                if (preparation_stages + std::popcount(mask) == MAX_STAGES) {
                    break;
                }
            }
        }
        if (!mask) {
            return;
        }
        preparation_stages += std::popcount(mask);
        preparation_bytes += bytes;
    }
    {
        std::scoped_lock lock{gpl_mutex};
        ++gpl_outstanding;
    }
    const auto done = [this, mask, bytes] {
        {
            std::scoped_lock lock{lowered_mutex};
            preparation_stages -= std::popcount(mask);
            preparation_bytes -= bytes;
        }
        {
            std::scoped_lock lock{gpl_mutex};
            --gpl_outstanding;
        }
        gpl_cv.notify_all();
    };
    try {
        prepare_workers->QueueWork([this, stages, mask, done, owner = std::move(owner)] {
            SCOPE_EXIT { done(); };
            try {
                for (u32 i = 0; i < stages.size() && !stopping.load(); ++i) {
                    if (mask & (1U << i)) {
                        (void)GetLowered(stages[i], i, true);
                    }
                }
            } catch (const std::exception& e) {
                LOG_WARNING(Render_Vulkan, "[nvn] background shader preparation failed: {}", e.what());
            }
        });
    } catch (...) {
        done();
        throw;
    }
}

std::shared_ptr<PipelineCache::Impl::ShaderSet> PipelineCache::Impl::FindShaderSetOf(
    const TranslationKey& key, const std::array<StageArtifact, GRAPHICS_STAGE_COUNT>& stages) {
    std::scoped_lock lock{translation_mutex};
    const auto it = translations.find(key);
    if (it == translations.end()) {
        return nullptr;
    }
    for (const std::shared_ptr<ShaderSet>& set : it->second) {
        bool same = true;
        for (u32 stage = 0; stage < GRAPHICS_STAGE_COUNT && same; ++stage) {
            const auto& have = set->translated.stages[stage].record;
            const auto& want = stages[stage].record;
            same = static_cast<bool>(have) == static_cast<bool>(want) &&
                   (!have || have->id == want->id);
        }
        if (same) {
            if (!set->StateMatches(key.state)) {
                set->states.push_back(key.state);
            }
            return set;
        }
    }
    return nullptr;
}

std::shared_ptr<PipelineCache::Impl::ShaderSet> PipelineCache::Impl::SavedShaderSet(
    const TranslationKey& key, const std::array<StageArtifact, GRAPHICS_STAGE_COUNT>& artifacts) {
    const TranslationHold hold{*this, key};
    if (auto set = FindShaderSetOf(key, artifacts)) {
        return set;
    }
    TranslateOutput translated;
    translated.stages = artifacts;
    return AddShaderSet(key, std::move(translated));
}

void PipelineCache::Impl::WarmShaderParts(
    const Disk::GraphicsPipelineRecord& record,
    const std::array<StageArtifact, GRAPHICS_STAGE_COUNT>& artifacts, const TranslationKey& key) {
    const auto set = SavedShaderSet(key, artifacts);
    std::array<const StageArtifact*, GRAPHICS_STAGE_COUNT> stages{};
    for (u32 stage = 0; stage < GRAPHICS_STAGE_COUNT; ++stage) {
        if (set->translated.stages[stage].record) {
            stages[stage] = &set->translated.stages[stage];
        }
    }
    AssembleGraphics(record.state, record.targets, stages, set, Assembly::WarmParts);
}

void PipelineCache::Impl::QueueWarmShaderParts(
    const std::vector<Disk::GraphicsPipelineRecord>& records,
    const std::unordered_map<Disk::ContentId, StageArtifact, Disk::ContentIdHash>& shaders) {
    if (stat_gpl_fast_links.load(std::memory_order_relaxed) == 0 ||
        !AllowSpeculativeLibraryWarmup(options.title_id, device)) {
        return;
    }
    constexpr size_t WARM_JOBS = 4;
    struct Item {
        Disk::GraphicsPipelineRecord record;
        std::array<StageArtifact, GRAPHICS_STAGE_COUNT> artifacts;
        TranslationKey key;
    };
    std::array<std::vector<Item>, WARM_JOBS> jobs;
    std::unordered_set<std::string> seen;
    size_t count = 0;
    for (auto it = records.rbegin(); it != records.rend() && count < MAX_WARMED_SHADER_SETS;
         ++it) {
        Item item;
        bool complete = true;
        std::string identity;
        for (u32 stage = 0; stage < GRAPHICS_STAGE_COUNT; ++stage) {
            if (it->shaders[stage].IsZero()) {
                continue;
            }
            const auto found = shaders.find(it->shaders[stage]);
            if (found == shaders.end() || found->second.record->stage != stage) {
                complete = false;
                break;
            }
            item.artifacts[stage] = found->second;
            item.key.hashes[stage] = found->second.record->program_hash;
            identity.append(reinterpret_cast<const char*>(&it->shaders[stage]),
                            sizeof(it->shaders[stage]));
        }
        if (!complete) {
            continue;
        }
        item.record = *it;
        item.key.state = MakeTranslationState(it->state, it->targets, vertex_input_mode,
                                              must_emulate_scaled_formats);
        item.key.try_switch_hash = TrySwitchesHash();
        item.key.Finalize();
        identity.append(reinterpret_cast<const char*>(&item.key.hash), sizeof(item.key.hash));
        if (!seen.insert(std::move(identity)).second) {
            continue;
        }
        jobs[count % WARM_JOBS].push_back(std::move(item));
        ++count;
    }
    for (std::vector<Item>& items : jobs) {
        if (items.empty()) {
            continue;
        }
        {
            std::scoped_lock lock{gpl_mutex};
            ++gpl_outstanding;
        }
        workers->QueueWork([this, items = std::move(items)] {
            for (const Item& item : items) {
                if (stopping.load()) {
                    break;
                }
                try {
                    WarmShaderParts(item.record, item.artifacts, item.key);
                } catch (const std::exception& e) {
                    NoteIssue(fmt::format("pipeline: warming shader parts failed: {}",
                                          FirstLine(e.what())));
                }
            }
            {
                std::scoped_lock lock{gpl_mutex};
                --gpl_outstanding;
            }
            gpl_cv.notify_all();
        });
    }
}

}
