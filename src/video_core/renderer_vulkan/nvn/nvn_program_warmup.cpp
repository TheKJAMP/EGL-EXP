// SPDX-FileCopyrightText: Copyright 2026 Eglantine Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <utility>

#include "common/cityhash.h"
#include "common/logging.h"
#include "shader_recompiler/program_header.h"
#include "video_core/nvn/state_layouts.h"
#include "video_core/renderer_vulkan/nvn/nvn_pipeline_state.h"
#include "video_core/renderer_vulkan/nvn/nvn_program_warmup.h"

namespace Vulkan::Nvn::Detail {

bool ProgramWarmup::IsGraphicsProgram(const Stages& stages) {
    const auto present = [&](u32 stage) { return stages[stage].hash != 0; };
    const bool readable = std::all_of(stages.begin(), stages.end(), [](const StageProgram& stage) {
        return !stage.hash || (stage.control && stage.code &&
                               stage.code->size() >= sizeof(Shader::ProgramHeader));
    });
    if (!readable || !present(STAGE_FRAGMENT) || present(STAGE_COMPUTE) ||
        present(STAGE_VERTEX) == present(STAGE_MESH)) {
        return false;
    }
    if (present(STAGE_MESH)) {
        return !present(STAGE_GEOMETRY) && !present(STAGE_TESS_CONTROL) &&
               !present(STAGE_TESS_EVAL);
    }
    return !present(STAGE_TASK) && present(STAGE_TESS_CONTROL) == present(STAGE_TESS_EVAL);
}

ProgramWarmup::Program ProgramWarmup::Identify(const Stages& stages) {
    Program program;
    std::transform(stages.begin(), stages.end(), program.begin(),
                   [](const StageProgram& stage) { return stage.hash; });
    return program;
}

ProgramWarmup::Signature ProgramWarmup::Describe(const Stages& stages) {
    const auto& vertex = stages[stages[STAGE_MESH].hash ? STAGE_MESH : STAGE_VERTEX];
    const auto& fragment = stages[STAGE_FRAGMENT];
    u32 stage_mask = 0;
    for (u32 stage = 0; stage < stages.size(); ++stage) {
        stage_mask |= stages[stage].hash ? 1U << stage : 0U;
    }
    Shader::ProgramHeader vs;
    Shader::ProgramHeader fs;
    std::memcpy(&vs, vertex.code->data(), sizeof(vs));
    std::memcpy(&fs, fragment.code->data(), sizeof(fs));
    const u32 colors = fs.ps.omap.target;
    const u32 flags = u32{fs.ps.omap.depth} | (u32{fs.ps.omap.sample_mask} << 1);
    Signature signature{{vs.vtg.imap_generic_vector, colors, flags, stage_mask},
                        {{}, colors, flags, stage_mask}};
    for (size_t i = 0; i < signature.fragment.inputs.size(); ++i) {
        signature.fragment.inputs[i] = fs.ps.imap_generic_vector[i].raw;
    }
    return signature;
}

ProgramWarmup::Interface<16> ProgramWarmup::Locations(Interface<16> key) {
    for (auto& byte : key.inputs) {
        byte = ((byte & 0x0f) ? 0x01 : 0) | ((byte & 0xf0) ? 0x10 : 0);
    }
    return key;
}

ProgramWarmup::Output ProgramWarmup::OutputOf(const Signature& signature) {
    return {signature.vertex.colors, (signature.vertex.stage_mask & (1U << STAGE_MESH)) != 0};
}

bool ProgramWarmup::ReadsLocation(const Signature& signature, u32 location) {
    const u32 byte = location / 2;
    return byte < signature.vertex.inputs.size() &&
           ((signature.vertex.inputs[byte] >> ((location % 2) * 4)) & 0xf) != 0;
}

u64 ProgramWarmup::Fingerprint(const Signature& signature, const Recipe& recipe) {
    struct Identity {
        GraphicsFixedState state;
        std::array<u32, MAX_COLOR_TARGETS> output_types;
    };
    static_assert(std::is_trivially_copyable_v<Identity>);
    Identity identity;
    std::memset(&identity, 0, sizeof(identity));
    identity.state = recipe.state;
    for (u32 slot = 0; slot < MAX_COLOR_TARGETS; ++slot) {
        if ((signature.fragment.colors >> (slot * 4)) & 0xf) {
            identity.output_types[slot] = static_cast<u32>(
                ColorOutputType(static_cast<VkFormat>(recipe.targets.color[slot])));
        }
    }
    auto& state = identity.state;
    const bool points = state.topology == 0;
    state.topology = points ? 0 : 1;
    state.point_size_bits = points ? state.point_size_bits : 0;
    state.restart_index = 0;
    state.primitive_restart = 0;
    state.stream_stride.fill(0);
    state.stream_divisor.fill(0);
    for (u32 location = 0; location < MAX_VERTEX_ATTRIBUTES; ++location) {
        const bool read = ReadsLocation(signature, location);
        state.attributes[location] =
            read ? VideoCommon::Nvn::VertexAttribState::Format(state.attributes[location]) : 0;
        state.vertex_types[location] = read ? state.vertex_types[location] : 0;
    }
    return Common::CityHash64(reinterpret_cast<const char*>(&identity), sizeof(identity));
}

void ProgramWarmup::Record(Choices& choices, const Recipe& recipe, bool same_targets_only) {
    for (auto& choice : choices) {
        if (choice.recipe.targets == recipe.targets &&
            (same_targets_only ||
             std::memcmp(&choice.recipe.state, &recipe.state, sizeof(recipe.state)) == 0)) {
            if (++choice.uses > choices.front().uses) {
                std::swap(choice, choices.front());
            }
            return;
        }
    }
    if (choices.size() < MAX_CHOICES) {
        choices.push_back({recipe, 1});
        profiles_changed = true;
    }
}

void ProgramWarmup::NoteFirstUse(const Observation& note) {
    const auto& [program, signature, drawn, time] = note;
    uses_changed = true;
    const auto it = programs.find(program);
    if (it == programs.end() || !it->second.created) {
        ++first_uses.unannounced;
        return;
    }
    const auto age = time - *it->second.created;
    size_t bucket = 0;
    while (bucket < FirstUses::AGE_LIMITS_MS.size() &&
           age >= std::chrono::milliseconds(FirstUses::AGE_LIMITS_MS[bucket])) {
        ++bucket;
    }
    ++first_uses.ages[bucket];
    const auto& recipes = it->second.recipes;
    Recipe recipe = drawn;
    if (feeds_missing_inputs) {
        it->second.input_use.FillMissing(recipe.state.vertex_types);
    }
    if (recipes.empty()) {
        ++first_uses.unprepared;
        ++first_uses.unprepared_ages[bucket];
        return;
    }
    const auto used = std::ranges::find(recipes, Fingerprint(signature, recipe));
    if (used == recipes.begin()) {
        ++first_uses.same_recipe;
    } else if (used != recipes.end()) {
        ++first_uses.alternate_recipe;
    } else {
        ++first_uses.other_recipe;
    }
}

std::optional<ProgramWarmup::Observation> ProgramWarmup::NoteOf(const GraphicsRequest& request) {
    if (!IsGraphicsProgram(request.stages)) {
        return {};
    }
    return Observation{Identify(request.stages),
                       Describe(request.stages),
                       {request.state, request.targets},
                       Clock::now()};
}

std::optional<ProgramWarmup::Announcement> ProgramWarmup::NoteOf(
    const Stages& stages, const std::shared_ptr<const void>& owner) {
    if (!owner || !IsGraphicsProgram(stages)) {
        return {};
    }
    return Announcement{stages, owner, Clock::now()};
}

std::optional<ProgramWarmup::ComputeCandidate> ProgramWarmup::NoteOf(
    const StageProgram& program, const std::shared_ptr<const void>& owner, bool first) {
    if (!owner || !program.hash || !program.control || !program.code) {
        return {};
    }
    return ComputeCandidate{program, owner, first};
}

std::optional<ProgramWarmup::Correction> ProgramWarmup::NoteOf(const Work& work,
                                                               const Recipe& corrected,
                                                               const InputUse& use) {
    const Signature signature = Describe(work.stages);
    return Correction{Identify(work.stages), use, Fingerprint(signature, work.recipe),
                      Fingerprint(signature, corrected)};
}

void ProgramWarmup::Observe(const GraphicsRequest& request) {
    if (const auto note = NoteOf(request)) {
        Apply(*note);
    }
}

void ProgramWarmup::Apply(const Observation& note) {
    const auto& [program, signature, recipe, time] = note;
    if (observed.size() >= MAX_OBSERVATIONS || !observed.insert(program).second) {
        return;
    }
    NoteFirstUse(note);
    Record(by_vertex[signature.vertex], recipe, false);
    Record(by_location[Locations(signature.vertex)], recipe, false);
    Record(by_fragment[signature.fragment], recipe, false);
    Record(by_output[OutputOf(signature)], recipe, true);
    for (u32 location = 0; location < MAX_VERTEX_ATTRIBUTES; ++location) {
        if (ReadsLocation(signature, location) &&
            recipe.state.vertex_types[location] < VERTEX_TYPES &&
            !(feeds_missing_inputs && recipe.state.vertex_types[location] ==
                                          static_cast<u8>(Shader::AttributeType::Disabled))) {
            ++location_types[location][recipe.state.vertex_types[location]];
        }
    }
}

void ProgramWarmup::UseCommonVertexTypes(const Signature& signature, Recipe& recipe) const {
    for (u32 location = 0; location < MAX_VERTEX_ATTRIBUTES; ++location) {
        const auto& counts = location_types[location];
        const auto most = std::ranges::max_element(counts);
        recipe.state.vertex_types[location] =
            ReadsLocation(signature, location) && *most != 0
                ? static_cast<u8>(std::distance(counts.begin(), most))
                : u8{};
    }
}

std::optional<ProgramWarmup::Recipe> ProgramWarmup::BorrowRecipe(const Output& output) const {
    const Choice* most = nullptr;
    bool same_kind = false;
    for (const auto& [key, choices] : by_output) {
        const bool kind = key.mesh == output.mesh;
        const Choice& choice = choices.front();
        if (!most || kind > same_kind || (kind == same_kind && choice.uses > most->uses)) {
            most = &choice;
            same_kind = kind;
        }
    }
    if (!most) {
        return {};
    }
    Recipe recipe = most->recipe;
    auto& colors = recipe.targets.color;
    const auto known = std::ranges::find_if(colors, [](s32 format) { return format != 0; });
    const s32 format = known != colors.end() ? *known : VK_FORMAT_R8G8B8A8_UNORM;
    for (u32 slot = 0; slot < MAX_COLOR_TARGETS; ++slot) {
        if (((output.colors >> (slot * 4)) & 0xf) != 0 && colors[slot] == 0) {
            colors[slot] = format;
        }
    }
    return recipe;
}

ProgramWarmup::Selection ProgramWarmup::Select(const Signature& signature) const {
    const auto lookup = [](const auto& profiles, const auto& key) -> const Choices* {
        const auto it = profiles.find(key);
        return it != profiles.end() && !it->second.empty() ? &it->second : nullptr;
    };
    const Choices* vertex = lookup(by_vertex, signature.vertex);
    if (!vertex) {
        vertex = lookup(by_location, Locations(signature.vertex));
    }
    const Choices* const fragment = lookup(by_fragment, signature.fragment);
    const Choices* base =
        fragment ? fragment : vertex ? vertex : lookup(by_output, OutputOf(signature));
    Selection selection;
    selection.matched = fragment || vertex;
    Choices borrowed;
    if (!base) {
        const auto recipe = BorrowRecipe(OutputOf(signature));
        if (!recipe) {
            return selection;
        }
        borrowed.push_back({*recipe, 1});
        base = &borrowed;
    }
    const auto add = [&](const Recipe& pass, const Recipe* input) {
        Recipe recipe = pass;
        if (input) {
            recipe.state.attributes = input->state.attributes;
            recipe.state.stream_stride = input->state.stream_stride;
            recipe.state.stream_divisor = input->state.stream_divisor;
            recipe.state.vertex_types = input->state.vertex_types;
        } else {
            UseCommonVertexTypes(signature, recipe);
        }
        selection.recipes.push_back(recipe);
    };
    const auto input_at = [&](size_t index) -> const Recipe* {
        return vertex && index < vertex->size() ? &(*vertex)[index].recipe : nullptr;
    };
    add(base->front().recipe, input_at(0));
    for (size_t index = 1; index < MAX_CHOICES; ++index) {
        if (vertex && index < vertex->size()) {
            add(base->front().recipe, input_at(index));
        }
        if (index < base->size()) {
            add((*base)[index].recipe, base == vertex ? input_at(index) : input_at(0));
        }
    }
    return selection;
}

void ProgramWarmup::Queue::Push(Candidate candidate) {
    auto& list = candidate.stages[STAGE_MESH].hash ? mesh : other;
    const u64 order = candidate.order;
    list.emplace(order, std::move(candidate));
}

ProgramWarmup::Candidate ProgramWarmup::Queue::Pop() {
    auto& list = mesh.empty() ? other : mesh;
    const auto next =
        std::exchange(oldest_next, !oldest_next) ? list.begin() : std::prev(list.end());
    return std::move(list.extract(next).mapped());
}

void ProgramWarmup::Enqueue(const Stages& stages, const std::shared_ptr<const void>& owner) {
    if (const auto note = NoteOf(stages, owner)) {
        Apply(*note);
    }
}

void ProgramWarmup::Apply(const Announcement& note) {
    const auto& [stages, owner, time] = note;
    const Program program = Identify(stages);
    if (observed.contains(program)) {
        return;
    }
    auto it = programs.find(program);
    if (it == programs.end()) {
        if (programs.size() >= MAX_PROGRAMS) {
            return;
        }
        it = programs.emplace(program, History{}).first;
    }
    History& history = it->second;
    history.last_created = time;
    if (!history.created) {
        history.created = history.last_created;
    }
    ++history.creations;
    history.latest_stages = stages;
    history.latest_owner = owner;
    if (history.recipes.empty() && !std::exchange(history.queued, true)) {
        pending.Push({stages, owner, {}, ++last_order});
    }
}

void ProgramWarmup::EnqueueCompute(const StageProgram& program,
                                   const std::shared_ptr<const void>& owner, bool first) {
    if (const auto note = NoteOf(program, owner, first)) {
        Apply(*note);
    }
}

void ProgramWarmup::Apply(const ComputeCandidate& note) {
    if (attempted_compute.size() >= MAX_PROGRAMS ||
        !attempted_compute.insert(note.program.hash).second) {
        return;
    }
    (note.first ? first_compute : pending_compute).push_back(note);
}

void ProgramWarmup::Apply(const Correction& note) {
    const auto it = programs.find(note.program);
    if (it == programs.end()) {
        return;
    }
    it->second.input_use = note.use;
    if (note.guessed == note.corrected) {
        return;
    }
    ++first_uses.corrected;
    auto& recipes = it->second.recipes;
    const auto guessed = std::ranges::find(recipes, note.guessed);
    if (guessed == recipes.end()) {
        return;
    }
    if (std::ranges::find(recipes, note.corrected) == recipes.end()) {
        *guessed = note.corrected;
    } else {
        recipes.erase(guessed);
    }
}

std::optional<ProgramWarmup::ComputeWork> ProgramWarmup::NextCompute() {
    while (!first_compute.empty() || !pending_compute.empty()) {
        auto& queue = first_compute.empty() ? pending_compute : first_compute;
        const auto candidate = std::move(queue.front());
        queue.pop_front();
        if (auto owner = candidate.owner.lock()) {
            return ComputeWork{candidate.program, std::move(owner)};
        }
        attempted_compute.erase(candidate.program.hash);
    }
    return {};
}

std::shared_ptr<const void> ProgramWarmup::Revive(Candidate& candidate) {
    if (auto owner = candidate.owner.lock()) {
        return owner;
    }
    History& history = programs[Identify(candidate.stages)];
    if (auto owner = history.latest_owner.lock()) {
        candidate.stages = history.latest_stages;
        candidate.owner = owner;
        return owner;
    }
    history.queued = false;
    if (history.recipes.empty()) {
        ++history.releases;
        ++first_uses.released;
    }
    return {};
}

std::optional<ProgramWarmup::Work> ProgramWarmup::Take(Candidate candidate) {
    auto owner = Revive(candidate);
    if (!owner) {
        return {};
    }
    const Program program = Identify(candidate.stages);
    if (observed.contains(program)) {
        return {};
    }
    if (!candidate.signature) {
        candidate.signature = Describe(candidate.stages);
    }
    auto& tried = programs[program].recipes;
    if (tried.size() >= MAX_RECIPES) {
        return {};
    }
    Selection selection = Select(*candidate.signature);
    for (Recipe& recipe : selection.recipes) {
        const InputUse& use = programs[program].input_use;
        if (feeds_missing_inputs) {
            use.FillMissing(recipe.state.vertex_types);
        }
        use.Correct(recipe.state.vertex_types);
        const u64 fingerprint = Fingerprint(*candidate.signature, recipe);
        if (std::ranges::find(tried, fingerprint) != tried.end()) {
            continue;
        }
        if (tried.empty()) {
            programs[program].started = Clock::now();
        }
        ++(tried.empty() ? first_uses.recipes_prepared : first_uses.alternates_prepared);
        tried.push_back(fingerprint);
        Work work{candidate.stages, std::move(owner), recipe};
        alternates.Push(std::move(candidate));
        return work;
    }
    settled.push_back(std::move(candidate));
    return {};
}

std::optional<ProgramWarmup::Work> ProgramWarmup::Next() {
    if (by_output.empty()) {
        return {};
    }
    for (size_t scanned = 0; scanned < SCAN_LIMIT; ++scanned) {
        std::optional<Work> work;
        if (!pending.Empty()) {
            Candidate candidate = pending.Pop();
            if (!Revive(candidate)) {
                continue;
            }
            if (!candidate.signature) {
                candidate.signature = Describe(candidate.stages);
            }
            if (!Select(*candidate.signature).matched) {
                guesses.Push(std::move(candidate));
                continue;
            }
            work = Take(std::move(candidate));
        } else if (!guesses.Empty()) {
            work = Take(guesses.Pop());
        } else if (!alternates.Empty()) {
            work = Take(alternates.Pop());
        } else if (profiles_changed && !settled.empty()) {
            profiles_changed = false;
            for (Candidate& candidate : std::exchange(settled, {})) {
                alternates.Push(std::move(candidate));
            }
            continue;
        } else {
            return {};
        }
        if (work) {
            return work;
        }
    }
    return {};
}

template <typename... Args>
void ProgramWarmup::Inbox::Post(const Args&... args) {
    const auto start = Clock::now();
    auto note = NoteOf(args...);
    if (!note) {
        return;
    }
    std::scoped_lock lock{mutex};
    if (notes.size() < MAX_NOTES) {
        notes.emplace_back(std::move(*note));
        waiting.store(true, std::memory_order_release);
    }
    const u64 ns = static_cast<u64>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count());
    ++timing.count;
    timing.total_ns += ns;
    timing.longest_ns = (std::max)(timing.longest_ns, ns);
}

void ProgramWarmup::Inbox::Observe(const GraphicsRequest& request) {
    Post(request);
}

void ProgramWarmup::Inbox::Enqueue(const Stages& stages,
                                   const std::shared_ptr<const void>& owner) {
    Post(stages, owner);
}

void ProgramWarmup::Inbox::EnqueueCompute(const StageProgram& program,
                                          const std::shared_ptr<const void>& owner, bool first) {
    Post(program, owner, first);
}

void ProgramWarmup::Inbox::Correct(const Work& work, const Recipe& corrected,
                                   const InputUse& use) {
    Post(work, corrected, use);
}

void ProgramWarmup::Inbox::Deliver(ProgramWarmup& warmup) {
    std::vector<Note> delivered;
    {
        std::scoped_lock lock{mutex};
        delivered.swap(notes);
        waiting.store(false, std::memory_order_release);
    }
    for (const Note& note : delivered) {
        std::visit([&](const auto& value) { warmup.Apply(value); }, note);
    }
}

void ProgramWarmup::Inbox::Clear() {
    std::scoped_lock lock{mutex};
    notes.clear();
    waiting.store(false, std::memory_order_release);
}

ProgramWarmup::Inbox::Timing ProgramWarmup::Inbox::Times() const {
    std::scoped_lock lock{mutex};
    return timing;
}

}
