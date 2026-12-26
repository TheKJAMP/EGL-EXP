// SPDX-FileCopyrightText: Copyright 2026 Eglantine Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <compare>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <utility>
#include <variant>
#include <vector>

#include "video_core/renderer_vulkan/nvn/nvn_input_use.h"
#include "video_core/renderer_vulkan/nvn/nvn_pipeline_cache.h"

namespace Vulkan::Nvn::Detail {

class ProgramWarmup {
public:
    using Clock = std::chrono::steady_clock;
    using Stages = std::array<StageProgram, STAGE_COUNT>;

    struct Recipe {
        GraphicsFixedState state;
        RenderPassKey targets;
    };

    struct Work {
        Stages stages;
        std::shared_ptr<const void> owner;
        Recipe recipe;
    };

    struct ComputeWork {
        StageProgram program;
        std::shared_ptr<const void> owner;
    };

    struct FirstUses {
        static constexpr std::array<u32, 4> AGE_LIMITS_MS{100, 1000, 5000, 20000};
        std::array<u64, AGE_LIMITS_MS.size() + 1> ages{};
        u64 unannounced{};
        u64 unprepared{};
        u64 other_recipe{};
        u64 same_recipe{};
        u64 alternate_recipe{};
        std::array<u64, AGE_LIMITS_MS.size() + 1> unprepared_ages{};
        u64 recipes_prepared{};
        u64 alternates_prepared{};
        u64 corrected{};
        u64 released{};
    };

    struct Activity {
        std::atomic<u64> yielded_ns{};
        std::atomic<u64> hold_waits{};
        std::atomic<u64> hold_wait_ns{};
        std::atomic<u64> hold_wait_longest_ns{};
    };

    class Inbox;

    explicit ProgramWarmup(bool feeds_missing_inputs_ = false)
        : feeds_missing_inputs{feeds_missing_inputs_} {}

    void Observe(const GraphicsRequest& request);
    void Enqueue(const Stages& stages, const std::shared_ptr<const void>& owner);
    void EnqueueCompute(const StageProgram& program, const std::shared_ptr<const void>& owner,
                        bool first = false);
    [[nodiscard]] std::optional<Work> Next();
    [[nodiscard]] std::optional<ComputeWork> NextCompute();

    [[nodiscard]] bool Ready() const {
        return !first_compute.empty() || !pending_compute.empty() ||
               (!by_output.empty() && (!pending.Empty() || !guesses.Empty() ||
                                       !alternates.Empty() ||
                                       (profiles_changed && !settled.empty())));
    }

    struct Sizes {
        size_t pending{};
        size_t guesses{};
        size_t alternates{};
    };

    [[nodiscard]] const FirstUses& Uses() const {
        return first_uses;
    }

    [[nodiscard]] Sizes Backlog() const {
        return {pending.Size(), guesses.Size(), alternates.Size()};
    }

    [[nodiscard]] bool TakeChanged() {
        return std::exchange(uses_changed, false);
    }

private:
    static constexpr size_t MAX_OBSERVATIONS = 16384;
    static constexpr size_t MAX_PROGRAMS = 16384;
    static constexpr size_t MAX_CHOICES = 8;
    static constexpr size_t MAX_RECIPES = 3;
    static constexpr size_t SCAN_LIMIT = 64;
    static constexpr size_t VERTEX_TYPES = 8;

    template <size_t N>
    struct Interface {
        std::array<u8, N> inputs;
        u32 colors;
        u32 depth_and_mask;
        u32 stage_mask;

        auto operator<=>(const Interface&) const = default;
    };
    struct Signature {
        Interface<16> vertex;
        Interface<32> fragment;
    };
    struct Output {
        u32 colors;
        bool mesh;

        auto operator<=>(const Output&) const = default;
    };

    struct Choice {
        Recipe recipe;
        size_t uses{};
    };
    using Choices = std::vector<Choice>;
    using Program = std::array<u64, STAGE_COUNT>;

    struct Candidate {
        Stages stages;
        std::weak_ptr<const void> owner;
        std::optional<Signature> signature;
        u64 order{};
    };
    struct Queue {
        void Push(Candidate candidate);
        [[nodiscard]] Candidate Pop();

        [[nodiscard]] size_t Size() const {
            return mesh.size() + other.size();
        }
        [[nodiscard]] bool Empty() const {
            return Size() == 0;
        }

        std::map<u64, Candidate> mesh;
        std::map<u64, Candidate> other;
        bool oldest_next{};
    };
    struct History {
        std::optional<Clock::time_point> created;
        Clock::time_point last_created{};
        u32 creations{};
        u32 releases{};
        std::optional<Clock::time_point> started;
        std::vector<u64> recipes;
        InputUse input_use;
        Stages latest_stages{};
        std::weak_ptr<const void> latest_owner;
        bool queued{};
    };
    struct Selection {
        std::vector<Recipe> recipes;
        bool matched{};
    };
    struct Observation {
        Program program;
        Signature signature;
        Recipe recipe;
        Clock::time_point time;
    };
    struct Announcement {
        Stages stages;
        std::weak_ptr<const void> owner;
        Clock::time_point time;
    };
    struct ComputeCandidate {
        StageProgram program;
        std::weak_ptr<const void> owner;
        bool first{};
    };
    struct Correction {
        Program program;
        InputUse use;
        u64 guessed{};
        u64 corrected{};
    };

    [[nodiscard]] static std::optional<Observation> NoteOf(const GraphicsRequest& request);
    [[nodiscard]] static std::optional<Announcement> NoteOf(
        const Stages& stages, const std::shared_ptr<const void>& owner);
    [[nodiscard]] static std::optional<ComputeCandidate> NoteOf(
        const StageProgram& program, const std::shared_ptr<const void>& owner, bool first);
    [[nodiscard]] static std::optional<Correction> NoteOf(const Work& work, const Recipe& corrected,
                                                          const InputUse& use);
    void Apply(const Observation& note);
    void Apply(const Correction& note);
    void Apply(const Announcement& note);
    void Apply(const ComputeCandidate& note);

    [[nodiscard]] static bool IsGraphicsProgram(const Stages& stages);
    [[nodiscard]] static Program Identify(const Stages& stages);
    [[nodiscard]] static Signature Describe(const Stages& stages);
    [[nodiscard]] static Interface<16> Locations(Interface<16> key);
    [[nodiscard]] static Output OutputOf(const Signature& signature);
    [[nodiscard]] static bool ReadsLocation(const Signature& signature, u32 location);
    [[nodiscard]] static u64 Fingerprint(const Signature& signature, const Recipe& recipe);
    void Record(Choices& choices, const Recipe& recipe, bool same_targets_only);
    void NoteFirstUse(const Observation& note);
    [[nodiscard]] std::optional<Recipe> BorrowRecipe(const Output& output) const;
    [[nodiscard]] Selection Select(const Signature& signature) const;
    void UseCommonVertexTypes(const Signature& signature, Recipe& recipe) const;
    [[nodiscard]] std::shared_ptr<const void> Revive(Candidate& candidate);
    [[nodiscard]] std::optional<Work> Take(Candidate candidate);

    std::map<Interface<16>, Choices> by_vertex;
    std::map<Interface<16>, Choices> by_location;
    std::map<Interface<32>, Choices> by_fragment;
    std::map<Output, Choices> by_output;
    std::array<std::array<u32, VERTEX_TYPES>, MAX_VERTEX_ATTRIBUTES> location_types{};
    std::set<Program> observed;
    std::map<Program, History> programs;
    Queue pending;
    Queue guesses;
    Queue alternates;
    std::deque<Candidate> settled;
    bool feeds_missing_inputs{};
    bool profiles_changed{};
    u64 last_order{};
    FirstUses first_uses;
    bool uses_changed{};

    std::set<u64> attempted_compute;
    std::deque<ComputeCandidate> first_compute;
    std::deque<ComputeCandidate> pending_compute;
};

class ProgramWarmup::Inbox {
public:
    struct Timing {
        u64 count{};
        u64 total_ns{};
        u64 longest_ns{};
    };

    void Observe(const GraphicsRequest& request);
    void Enqueue(const Stages& stages, const std::shared_ptr<const void>& owner);
    void EnqueueCompute(const StageProgram& program, const std::shared_ptr<const void>& owner,
                        bool first);
    void Correct(const Work& work, const Recipe& corrected, const InputUse& use);
    void Deliver(ProgramWarmup& warmup);
    void Clear();

    [[nodiscard]] bool Waiting() const {
        return waiting.load(std::memory_order_acquire);
    }
    [[nodiscard]] Timing Times() const;

private:
    using Note = std::variant<Observation, Announcement, ComputeCandidate, Correction>;
    static constexpr size_t MAX_NOTES = 65536;

    template <typename... Args>
    void Post(const Args&... args);

    mutable std::mutex mutex;
    std::vector<Note> notes;
    std::atomic<bool> waiting{};
    Timing timing;
};

}
