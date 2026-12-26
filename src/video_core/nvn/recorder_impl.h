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
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <span>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include "common/boot_counter.h"
#include "common/container/unordered_map.h"
#include "common/helper_team.h"
#include "common/logging.h"
#include "common/slim_mutex.h"
#include "core/savestate/enabled.h"
#include "video_core/nvn/guest_layouts.h"
#include "video_core/nvn/recorder.h"
#include "video_core/nvn/shader/nvn_driver_layout.h"
#include "video_core/nvn/uniform_snapshot.h"

namespace VideoCommon::Nvn {

inline constexpr u64 SYNTHETIC_BASE = 0x7E00'0000'0000'0000ULL;
inline constexpr u64 VIRTUAL_POOL_BASE = 0x7D00'0000'0000'0000ULL;
inline constexpr u64 VIRTUAL_POOL_ALIGNMENT = 2 * 1024 * 1024;
inline constexpr u64 SYNTHETIC_SEGMENT_SIZE = 256 * 1024;
inline constexpr u32 COMMAND_RESERVE = 16;
inline constexpr u32 MAX_CALL_DEPTH = 16;
inline constexpr size_t MAX_SYNTHETIC_LISTS = 65536;
inline constexpr u64 MAX_UNIFORM_UPDATE = 1 << 20;
inline constexpr u32 MAX_PUSH_CONSTANTS = 256;

#define NVN_WARN_LIMITED(counter, ...)                                                            \
    do {                                                                                          \
        if (const u64 nvn_n = ++(counter); nvn_n <= 8 || (nvn_n & 0xFFF) == 0) {                  \
            LOG_WARNING(Render_Vulkan, __VA_ARGS__);                                              \
        }                                                                                         \
    } while (false)

[[nodiscard]] inline const char* CurrentNvnCall() {
    return g_current_nvn_call != nullptr ? g_current_nvn_call : "?";
}

#define NVN_BAD_ARGUMENT_IN(stats, where, ...)                                                    \
    do {                                                                                          \
        ++(stats).bad_argument;                                                                   \
        static Common::BootCounter nvn_site_count;                                                \
        if (const u64 nvn_n = nvn_site_count.Next() + 1; nvn_n <= 4 || (nvn_n & 0xFFF) == 0) {    \
            LOG_WARNING(Render_Vulkan, "[nvn] bad argument in {} (NVN call {}): {}", where,       \
                        CurrentNvnCall(), fmt::format(__VA_ARGS__));                              \
        }                                                                                         \
    } while (false)
#define NVN_BAD_ARGUMENT(stats, ...) NVN_BAD_ARGUMENT_IN(stats, __func__, __VA_ARGS__)

[[nodiscard]] constexpr u64 Align8(u64 value) {
    return (value + 7) & ~u64{7};
}

[[nodiscard]] constexpr u64 MakeSerial(ObjectKind kind, u32 generation, u32 index) {
    return (static_cast<u64>(kind) << 56) | (static_cast<u64>(generation & 0xFFFFFF) << 32) | index;
}

[[nodiscard]] constexpr ObjectKind SerialKind(u64 serial) {
    return static_cast<ObjectKind>(serial >> 56);
}


struct Object {
    u64 serial{};
};

template <typename T>
class Slab {
public:
    static constexpr u32 CHUNK_SLOTS = 1024;
    static constexpr u32 MAX_CHUNKS = 4096;
    static constexpr u32 MAX_SLOTS = CHUNK_SLOTS * MAX_CHUNKS;

    explicit Slab(ObjectKind kind_) : kind{kind_} {}

    ~Slab() {
        for (T* object : graveyard) {
            delete object;
        }
        for (auto& chunk_ptr : chunks) {
            Chunk* chunk = chunk_ptr.load();
            if (!chunk) {
                continue;
            }
            for (auto& slot : chunk->slots) {
                delete slot.object.load();
            }
            delete chunk;
        }
    }

    T* Allocate() {
        auto object = std::make_unique<T>();
        std::lock_guard lock{mutex};
        u32 index;
        if (!free_slots.empty()) {
            index = free_slots.back();
            free_slots.pop_back();
        } else {
            index = next_index++;
        }
        const u32 chunk_index = index / CHUNK_SLOTS;
        if (chunk_index >= MAX_CHUNKS) {
            --next_index;
            return nullptr;
        }
        Chunk* chunk = chunks[chunk_index].load();
        if (!chunk) {
            chunk = new Chunk;
            chunks[chunk_index].store(chunk, std::memory_order_release);
        }
        Slot& slot = chunk->slots[index % CHUNK_SLOTS];
        object->serial = MakeSerial(kind, slot.generation.load(), index);
        slot.object.store(object.get(), std::memory_order_release);
        return object.release();
    }

    [[nodiscard]] T* Get(u64 serial) const {
        if (SerialKind(serial) != kind) {
            return nullptr;
        }
        const u32 index = static_cast<u32>(serial);
        const u32 chunk_index = index / CHUNK_SLOTS;
        if (chunk_index >= MAX_CHUNKS) {
            return nullptr;
        }
        const Chunk* chunk = chunks[chunk_index].load(std::memory_order_acquire);
        if (!chunk) {
            return nullptr;
        }
        const Slot& slot = chunk->slots[index % CHUNK_SLOTS];
        if (slot.generation.load(std::memory_order_acquire) != ((serial >> 32) & 0xFFFFFF)) {
            return nullptr;
        }
        T* object = slot.object.load(std::memory_order_acquire);
        return object && object->serial == serial ? object : nullptr;
    }

    template <typename Fn>
    bool TryWithLive(u64 serial, Fn&& fn) {
        const std::unique_lock lock{live_locks[serial % live_locks.size()], std::try_to_lock};
        if (!lock.owns_lock()) {
            return false;
        }
        T* object = Get(serial);
        return object && fn(*object);
    }

    void Free(u64 serial) {
        std::vector<std::unique_ptr<T>> expired;
        std::lock_guard lifetime{live_locks[serial % live_locks.size()]};
        std::lock_guard lock{mutex};
        const u32 index = static_cast<u32>(serial);
        const u32 chunk_index = index / CHUNK_SLOTS;
        if (SerialKind(serial) != kind || chunk_index >= MAX_CHUNKS) {
            return;
        }
        Chunk* chunk = chunks[chunk_index].load();
        if (!chunk) {
            return;
        }
        Slot& slot = chunk->slots[index % CHUNK_SLOTS];
        if (slot.generation.load() != ((serial >> 32) & 0xFFFFFF)) {
            return;
        }
        T* object = slot.object.exchange(nullptr);
        if (!object) {
            return;
        }
        u32 generation = (slot.generation.load() + 1) & 0xFFFFFF;
        if (Core::SaveState::Enabled() && !generation_floor.empty()) [[unlikely]] {
            if (const auto floor = generation_floor.find(index); floor != generation_floor.end()) {
                generation = (std::max)(generation, (floor->second + 1) & 0xFFFFFF);
                generation_floor.erase(floor);
            }
        }
        if (generation == 0) {
            generation = 1;
        }
        slot.generation.store(generation, std::memory_order_release);
        graveyard.push_back(object);
        if (graveyard.size() > GRAVEYARD_LIMIT) {
            const size_t half = graveyard.size() / 2;
            expired.reserve(half);
            for (size_t i = 0; i < half; ++i) {
                expired.emplace_back(graveyard[i]);
            }
            graveyard.erase(graveyard.begin(), graveyard.begin() + half);
        }
        free_slots.push_back(index);
    }

    template <typename Fn>
    void ForEachLive(Fn&& fn) {
        std::lock_guard lock{mutex};
        for (u32 index = 0; index < next_index; ++index) {
            const Chunk* chunk = chunks[index / CHUNK_SLOTS].load(std::memory_order_acquire);
            if (!chunk) {
                continue;
            }
            if (T* object = chunk->slots[index % CHUNK_SLOTS].object.load(std::memory_order_acquire)) {
                fn(*object);
            }
        }
    }

    T* Restore(u64 serial) {
        std::lock_guard lock{mutex};
        const u32 index = static_cast<u32>(serial);
        const u32 chunk_index = index / CHUNK_SLOTS;
        const u32 generation = static_cast<u32>(serial >> 32) & 0xFFFFFF;
        if (SerialKind(serial) != kind || chunk_index >= MAX_CHUNKS || generation == 0) {
            return nullptr;
        }
        Chunk* chunk = chunks[chunk_index].load();
        if (!chunk) {
            chunk = new Chunk;
            chunks[chunk_index].store(chunk, std::memory_order_release);
        }
        Slot& slot = chunk->slots[index % CHUNK_SLOTS];
        if (slot.object.load() != nullptr) {
            return nullptr;
        }
        const u32 current = slot.generation.load();
        if (current != generation) {
            u32& floor = generation_floor[index];
            floor = (std::max)(floor, current);
        }
        if (const auto it = std::find(free_slots.begin(), free_slots.end(), index);
            it != free_slots.end()) {
            free_slots.erase(it);
        }
        while (next_index <= index) {
            if (next_index != index) {
                free_slots.push_back(next_index);
            }
            ++next_index;
        }
        T* object = new T;
        object->serial = serial;
        slot.generation.store(generation, std::memory_order_release);
        slot.object.store(object, std::memory_order_release);
        return object;
    }

    [[nodiscard]] std::vector<u32> Generations() {
        std::lock_guard lock{mutex};
        std::vector<u32> out(next_index, 1);
        for (u32 index = 0; index < next_index; ++index) {
            if (const Chunk* chunk = chunks[index / CHUNK_SLOTS].load(std::memory_order_acquire)) {
                out[index] = chunk->slots[index % CHUNK_SLOTS].generation.load();
            }
        }
        return out;
    }

    bool RestoreSlots(std::span<const u32> generations, std::span<const u64> live) {
        std::lock_guard lock{mutex};
        if (next_index != 0 || generations.size() > size_t{MAX_CHUNKS} * CHUNK_SLOTS) {
            return false;
        }
        std::vector<bool> used(generations.size(), false);
        for (const u64 serial : live) {
            const u32 index = static_cast<u32>(serial);
            if (SerialKind(serial) != kind || index >= generations.size()) {
                return false;
            }
            used[index] = true;
        }
        for (u32 index = 0; index < generations.size(); ++index) {
            Chunk* chunk = chunks[index / CHUNK_SLOTS].load();
            if (!chunk) {
                chunk = new Chunk;
                chunks[index / CHUNK_SLOTS].store(chunk, std::memory_order_release);
            }
            const u32 generation = generations[index] & 0xFFFFFF;
            chunk->slots[index % CHUNK_SLOTS].generation.store(generation != 0 ? generation : 1,
                                                               std::memory_order_release);
        }
        next_index = static_cast<u32>(generations.size());
        free_slots.clear();
        for (u32 index = next_index; index-- > 0;) {
            if (!used[index]) {
                free_slots.push_back(index);
            }
        }
        return true;
    }

    T* Place(u64 serial) {
        std::lock_guard lock{mutex};
        const u32 index = static_cast<u32>(serial);
        const u32 chunk_index = index / CHUNK_SLOTS;
        const u32 generation = static_cast<u32>(serial >> 32) & 0xFFFFFF;
        if (SerialKind(serial) != kind || chunk_index >= MAX_CHUNKS || generation == 0) {
            return nullptr;
        }
        Chunk* chunk = chunks[chunk_index].load();
        if (!chunk) {
            chunk = new Chunk;
            chunks[chunk_index].store(chunk, std::memory_order_release);
        }
        Slot& slot = chunk->slots[index % CHUNK_SLOTS];
        if (slot.object.load() != nullptr) {
            return nullptr;
        }
        while (next_index <= index) {
            if (next_index != index) {
                free_slots.push_back(next_index);
            }
            ++next_index;
        }
        T* object = new T;
        object->serial = serial;
        slot.generation.store(generation, std::memory_order_release);
        slot.object.store(object, std::memory_order_release);
        return object;
    }

    [[nodiscard]] u64 SlotSerial(u32 index) const {
        const u32 chunk_index = index / CHUNK_SLOTS;
        if (chunk_index >= MAX_CHUNKS) {
            return 0;
        }
        const Chunk* chunk = chunks[chunk_index].load(std::memory_order_acquire);
        if (!chunk) {
            return 0;
        }
        const T* object = chunk->slots[index % CHUNK_SLOTS].object.load(std::memory_order_acquire);
        return object ? object->serial : 0;
    }

private:
    struct Slot {
        std::atomic<u32> generation{1};
        std::atomic<T*> object{nullptr};
    };
    struct Chunk {
        Slot slots[CHUNK_SLOTS];
    };

    ObjectKind kind;
    std::array<Common::SlimSharedMutex, 32> live_locks;
    Common::SlimSharedMutex mutex;
    std::vector<u32> free_slots;
    std::vector<T*> graveyard;
    std::unordered_map<u32, u32> generation_floor;
    u32 next_index = 0;
    static constexpr size_t GRAVEYARD_LIMIT = 4096;
    std::array<std::atomic<Chunk*>, MAX_CHUNKS> chunks{};
};


struct SinkObject : Object {
    std::atomic<u32> list_refs{0};
    std::atomic<u32> pool_refs{0};
    bool finalized = false;
    bool in_retire_list = false;
    u64 destroy_after = 0;
};

struct DeviceObject : Object {};

struct QueueObject : Object {
    u32 index = 0;
    std::atomic<u64> last_seq{0};
    size_t last_expanded_words = 4096;
    u64 expand_submit_count = 0;
};

struct MemoryPoolObject : SinkObject {
    u64 address = 0;
    u64 size = 0;
    u32 flags = 0;
};

struct DescriptorPoolObject : Object {
    u64 pool_serial = 0;
    u64 offset = 0;
    u32 count = 0;
    u32 base = 0;
};

struct TextureObject : SinkObject {
    TextureDesc desc{};
    std::vector<std::pair<TextureViewDesc, u64>> views;
};

struct SamplerObject : SinkObject {
    SamplerDesc desc{};
};

struct BufferObject : Object {
    u64 pool_serial = 0;
    u64 gpu_begin = 0;
    u64 gpu_end = 0;
};

struct ProgramObject : SinkObject {
    ProgramDesc desc{};
    std::atomic<bool> created{false};
    u64 code_address[PROGRAM_STAGES]{};
    u32 code_size[PROGRAM_STAGES]{};
    u32 pending_mask = 0;
    u64 control_address[PROGRAM_STAGES]{};
    std::array<std::vector<u8>, PROGRAM_STAGES> kept_control;
};

constexpr u64 SYNC_SIGNALED_WITHOUT_FENCE = ~u64{0};

struct SyncObject : Object {
    std::atomic<u64> fence_seq{0};
};

struct EventObject : Object {
    u64 address = 0;
};

struct WindowObject : Object {
    u32 count = 0;
    u64 textures[4]{};
    u32 interval = 1;
    PresentCrop crop{};
    std::atomic<u64> slot_seq[4]{};
};

struct Action {
    enum class Kind : u32 { SignalEvent, FenceSync };
    u32 word = 0;
    Kind kind = Kind::SignalEvent;
    u64 a = 0;
    u32 c = 0;
    u32 d = 0;
};

class RecordedWordPool {
public:
    [[nodiscard]] static bool Fits(size_t capacity) {
        return capacity >= MIN_WORDS && capacity <= MAX_WORDS;
    }
    [[nodiscard]] std::vector<u64> TryTake(size_t required, size_t limit,
                                           bool keep_contents = false);
    void TryPut(std::vector<u64>& words) noexcept;

private:
    static constexpr size_t MIN_WORDS = (64 * 1024) / sizeof(u64);
    static constexpr size_t MAX_WORDS = (12 * 1024 * 1024) / sizeof(u64);
    static constexpr size_t MAX_IDLE_WORDS = (16 * 1024 * 1024) / sizeof(u64);

    std::mutex mutex;
    std::array<std::vector<u64>, MAX_IDLE_WORDS / MIN_WORDS> idle;
    size_t idle_count = 0;
    size_t idle_words = 0;
};

struct RecordIndex {
    size_t end{~size_t{0}};
    std::vector<size_t> expand;
    std::vector<size_t> uniforms;
    std::vector<size_t> storages;
    bool has_calls{};
};

struct List {
    std::vector<u64> words;
    std::vector<u64> refs;
    RecordIndex index;
    std::vector<Action> actions;
    std::vector<u64> callees;
};

[[nodiscard]] inline u64 ListBytes(const List& list) {
    return sizeof(List) + list.words.size() * sizeof(u64) + list.refs.size() * sizeof(u64) +
           list.actions.size() * sizeof(Action) + list.callees.size() * sizeof(u64) +
           (list.index.expand.size() + list.index.uniforms.size() +
            list.index.storages.size()) * sizeof(size_t);
}

struct ListLookup {
    const List* list{};
    std::span<const u64> plain;
};

struct ExpandState {
    std::vector<u64> out;
    std::vector<Action> actions;
    std::vector<u64> refs;
    std::array<u64, 1024> seen{};
    std::optional<UniformBindingCollector> uniforms;
    u64 collect_ns = 0;

    void Reset();
    void AppendRefs(const std::vector<u64>& added);
    void CollectUniforms(const List& list);
};

struct ExpandRange {
    size_t first = 0;
    size_t last = 0;
    size_t word_begin = 0;
    size_t word_end = 0;
    size_t action_begin = 0;
    size_t action_end = 0;

    [[nodiscard]] static ExpandRange Whole(const List& list) {
        return {0, list.index.expand.size(), 0, list.index.end, 0, list.actions.size()};
    }
};

struct ExpandUnit {
    const List* list{};
    ExpandRange range;
    u32 depth = 0;
    bool prologue = false;
    u32 worker = 0;
    u32 claimed = 0;
    size_t out_begin = 0;
    size_t out_end = 0;
    size_t actions_begin = 0;
    size_t actions_end = 0;
    size_t offset = 0;
};

struct alignas(128) ExpandWorker {
    ExpandState state;
    UniformSnapshotScratch scratch;
    UniformSnapshotTotals totals;
};

inline constexpr size_t EXPAND_UNIT_CALLS = 64;
inline constexpr size_t MIN_PARALLEL_UNITS = 8;
inline constexpr size_t MAX_PLANNED_CALLS = 256;

struct ListEntry {
    u64 end = 0;
    u64 stamp = 0;
    u64 bytes = 0;
    u64 last_used_present = 0;
    u32 callers = 0;
    std::shared_ptr<const List> list;
};

struct CommandBufferObject : Object {
    u64 bindings_va{};
    u64 callback = 0;
    u64 callback_data = 0;
    u64 cur = 0;
    u64 end = 0;
    u64 piece_start = 0;
    u64 used = 0;
    u64 begin = 0;
    u8 recording = 0;
    std::vector<std::pair<u64, u64>> pieces;
    std::vector<u64> words;
    RecordIndex index;
    size_t last_record{};
    std::vector<u64> refs;
    std::array<u64, 256> ref_cache{};

    u64& RefSlot(u64 key) {
        return ref_cache[(key * 0x9E3779B97F4A7C15ULL) >> 56];
    }

    std::vector<Action> actions;
    u32 tex_base = 0;
    u32 samp_base = 0;
    s64 copy_row_stride = 0;
    s64 copy_image_stride = 0;
    u64 control_size = 0;
};

class DescriptorTable {
public:
    u32 Allocate(u32 count);
    [[nodiscard]] std::vector<u64> Release(u32 base);
    bool Set(u32 base, u32 id, u64 serial, u64& previous);
    u32 ReplaceSerial(u64 old_serial, u64 new_serial);
    template <typename Predicate>
    [[nodiscard]] std::vector<u64> ClearIf(Predicate&& predicate) {
        std::lock_guard lock{mutex};
        std::vector<u64> removed;
        for (size_t i = 0; i < entries.size(); ++i) {
            if (entries[i] != 0 && predicate(entries[i])) {
                removed.push_back(entries[i]);
                entries[i] = 0;
                MarkDirty(i);
            }
        }
        return removed;
    }
    [[nodiscard]] IdSnapshot Snapshot();
    void RestoreRanges(std::vector<std::pair<u32, u32>> pools);
    [[nodiscard]] std::vector<u64> Entries() {
        std::lock_guard lock{mutex};
        size_t size = entries.size();
        while (size > 0 && entries[size - 1] == 0) {
            --size;
        }
        return std::vector<u64>(entries.begin(), entries.begin() + size);
    }

private:
    struct Range {
        u32 base;
        u32 span;
        bool used;
    };
    std::mutex mutex;
    std::vector<u64> entries;
    std::vector<Range> ranges;
    static constexpr size_t EntriesPerBlock = 256;
    std::vector<u64> block_revisions;
    u64 revision = 0;

    void MarkDirty(size_t index) {
        block_revisions[index / EntriesPerBlock] = revision + 1;
        dirty = true;
    }

    struct Spare {
        static constexpr size_t Limit = 3;
        std::mutex mutex;
        std::vector<std::pair<u64, std::unique_ptr<std::vector<u64>>>> tables;
    };
    std::shared_ptr<Spare> spare{std::make_shared<Spare>()};
    std::shared_ptr<const std::vector<u64>> snapshot;
    bool dirty = true;
};

[[nodiscard]] inline u64 RebaseHandle(Op op, u64 raw, u32 texture_base, u32 sampler_base) {
    HandleWordKind kind = HandleWordKind::Image;
    if (op == Op::BindSeparateSamplers) {
        kind = HandleWordKind::SeparateSampler;
    } else if (op == Op::BindTextures || op == Op::BindSeparateTextures) {
        kind = HandleWordKind::Texture;
    }
    return RebaseHandleWord(static_cast<u32>(raw), kind, texture_base, sampler_base);
}

struct AtomicStats {
    std::atomic<u64> tag_mismatch{};
    std::atomic<u64> stale_serial{};
    std::atomic<u64> bad_guest_read{};
    std::atomic<u64> bad_guest_write{};
    std::atomic<u64> bad_argument{};
    std::atomic<u64> callbacks_skipped{};
    std::atomic<u64> synthetic_segments{};
    std::atomic<u64> unknown_call_handle{};
    std::atomic<u64> call_depth_exceeded{};
    std::atomic<u64> deferred_read_failed{};
    std::atomic<u64> parallel_expansions{};
    std::atomic<u64> program_code_unavailable{};
    std::atomic<u64> stage_fallback{};
    std::atomic<u64> reinitialized_objects{};
    std::atomic<u64> submissions{};
    std::atomic<u64> presents{};
    std::atomic<u64> lists_submitted{};
    std::atomic<u64> records_recorded{};
    std::atomic<u64> records_dropped{};
    std::atomic<u64> completion_actions{};
    std::atomic<u64> retired_objects{};
    std::atomic<u64> synthetic_evictions{};
    std::atomic<u64> finalized_pool_lists{};
    std::atomic<u64> synthetic_lists{};
    std::atomic<u64> synthetic_list_bytes{};
    std::atomic<u64> synthetic_cap_evictions{};
};

struct Recorder::Impl {
    Impl(GuestMemory& memory_, Sink& sink_);

    GuestMemory& memory;
    std::atomic<u32> window_origin{0};
    Sink& sink;
    AtomicStats stats;

    Slab<DeviceObject> devices{ObjectKind::Device};
    Slab<QueueObject> queues{ObjectKind::Queue};
    Slab<CommandBufferObject> command_buffers{ObjectKind::CommandBuffer};
    Slab<MemoryPoolObject> memory_pools{ObjectKind::MemoryPool};
    Slab<DescriptorPoolObject> texture_pools{ObjectKind::TexturePool};
    Slab<DescriptorPoolObject> sampler_pools{ObjectKind::SamplerPool};
    Slab<TextureObject> textures{ObjectKind::Texture};
    Slab<SamplerObject> samplers{ObjectKind::Sampler};
    Slab<BufferObject> buffers{ObjectKind::Buffer};
    struct BufferSpan {
        u64 begin;
        u64 end;
        u64 serial;
    };
    static constexpr u64 BUFFER_SPAN_CHUNK_SHIFT = 20;
    static constexpr u64 BUFFER_SPAN_LARGE_LIMIT = u64{16} << 20;
    struct alignas(64) BufferSpanShard {
        Common::SlimSharedMutex mutex;
        std::unordered_map<u64, std::unordered_map<u64, BufferSpan>> chunks;
        std::unordered_map<u64, BufferSpan> large;
    };
    std::array<BufferSpanShard, 16> buffer_span_shards;
    [[nodiscard]] BufferSpanShard& SpanShardOf(u64 serial) {
        return buffer_span_shards[static_cast<u32>(serial) % buffer_span_shards.size()];
    }
    [[nodiscard]] u32 BufferBytesFrom(u64 address);
    void AddBufferSpan(u64 begin, u64 end, u64 serial);
    void RemoveBufferSpan(u64 begin, u64 end, u64 serial);
    Slab<ProgramObject> programs{ObjectKind::Program};
    Slab<SyncObject> syncs{ObjectKind::Sync};
    Slab<EventObject> events{ObjectKind::Event};
    Slab<WindowObject> windows{ObjectKind::Window};

    DescriptorTable texture_table;
    DescriptorTable sampler_table;

    Common::SlimSharedMutex sink_mutex;
    std::atomic<u64> next_seq{0};
    std::atomic<u32> next_queue_index{0};
    std::atomic<u64> synthetic_cursor{SYNTHETIC_BASE};
    std::atomic<u64> virtual_pool_cursor{VIRTUAL_POOL_BASE};

    struct Pending {
        u64 seq;
        std::vector<Action> actions;
        u64 finish_predecessor{};
        bool finish_marker{};
        bool finish_ready{};
    };
    std::mutex completion_mutex;
    std::condition_variable completion_cv;
    std::mutex published_mutex;
    std::condition_variable published_cv;
    std::atomic<u64> published_seq{0};
    std::condition_variable queue_finish_cv;
    u32 native_queue_finish_waiters{};
    std::mutex event_mutex;
    std::mutex observer_mutex;
    std::function<void(u64)> completion_observer;
    std::function<void(u64)> queue_finish_observer;
    std::deque<Pending> pending;
    std::atomic<u64> completed_seq{0};

    std::atomic<UniformSnapshotMode> uniform_snapshot{UniformSnapshotMode::Off};
    std::atomic<bool> batch_command_copies{false};
    std::atomic<bool> list_waits_recorded{false};
    u64 binding_queues{};
    UniformSnapshotPools snapshot_pools;
    UniformSnapshotCpuPages snapshot_cpu;
    UniformSnapshotScratch snapshot_scratch;
    UniformSnapshotTotals snapshot_totals;
    u64 snapshot_submissions = 0;
    u64 snapshot_ns = 0;
    ExpandState submit_state;
    u32 expand_helpers = DefaultExpandHelpers();
    std::vector<ExpandUnit> expand_units;
    std::vector<ExpandWorker> expand_workers;
    std::unique_ptr<Common::HelperTeam> expand_team;
    std::chrono::steady_clock::time_point snapshot_log_time{};
    void CaptureUniformsLocked(Submission& submission);

    std::mutex retire_mutex;
    std::vector<u64> retire_list;
    std::atomic<u32> retire_pending{0};
    std::vector<u64> reinitialized_textures;
    size_t reinitialized_prune_at = 4096;
    void PruneReinitializedLocked();
    std::mutex destroy_mutex;
    std::vector<u64> destroy_queue;

    Common::SlimSharedMutex lists_mutex;
    std::map<u64, ListEntry> lists;
    Common::unordered_map<u64, ListLookup> lists_by_handle;
    const std::shared_ptr<RecordedWordPool> recorded_word_pool;
    const std::shared_ptr<RecordedWordPool> expanded_word_pool;
    std::map<u64, u64> synthetic_lru;
    u64 lru_clock = 0;
    u64 synthetic_count = 0;
    u64 synthetic_bytes = 0;
    u64 synthetic_cap_bytes = 0;
    u64 synthetic_idle_presents = DEFAULT_SYNTHETIC_LIST_IDLE_PRESENTS;
    std::map<u64, ListEntry>::iterator EraseListLocked(
        std::map<u64, ListEntry>::iterator it, std::vector<std::shared_ptr<const List>>& removed);
    void NoteCalleesLocked(const List& list, bool add);
    void EvictSyntheticOverCapLocked(std::vector<std::shared_ptr<const List>>& removed);

    std::mutex anonymous_sampler_mutex;
    std::unordered_map<u64, std::vector<u64>> anonymous_samplers;

    bool ReadTag(u64 va, GuestTag& tag);
    bool WriteTag(u64 va, ObjectKind kind, u64 serial);
    void ClearTag(u64 va);
    template <typename T>
    T* Lookup(Slab<T>& slab, ObjectKind kind, u64 va, const char* function,
              bool untagged_is_empty = false);
    template <typename T>
    T* Create(Slab<T>& slab, ObjectKind kind, u64 va, bool count_reinit = true);
    void Release(ObjectKind kind, u64 va, u64 serial);
    void FreeSimple(u64 serial);

    [[nodiscard]] SinkObject* StateOf(u64 serial);
    [[nodiscard]] SinkObject* PoolRefOwner(u64 serial);
    void AddPoolRef(u64 serial, u32 count = 1);
    bool ReleasePoolRef(u64 serial, u32 count = 1);
    bool ReleasePoolRefs(const std::vector<u64>& serials);
    void MarkFinalized(u64 serial);
    void ReleaseRefs(const std::vector<u64>& refs);
    void RunRetire();
    void FlushDestroysLocked();

    bool EnsureProgramLocked(ProgramObject& program, bool force);
    u64 ViewSerialFor(TextureObject& texture, const TextureViewDesc& view);
    u64 AnonymousSamplerSerial(const SamplerDesc& desc);

    [[nodiscard]] ListLookup FindListLocked(u64 handle, u64 presents);
    [[nodiscard]] bool TracksSyntheticUseLocked() const {
        return synthetic_cap_bytes != 0 || synthetic_lru.size() >= MAX_SYNTHETIC_LISTS / 2;
    }
    [[nodiscard]] static u32 DefaultExpandHelpers();
    bool ExpandLocked(const ListLookup& lookup, ExpandState& state, u32 depth, u64 presents);
    void ExpandRangeLocked(const List& list, const ExpandRange& range, ExpandState& state,
                           u32 depth, u64 presents);
    size_t ExpandRecordLocked(const List& list, size_t offset, const ListLookup* found,
                              ExpandState& state, u32 depth, u64 presents);
    void ReserveExpandedLocked(const List& list, std::vector<u64>& out, size_t expected_words);
    void PlanExpandLocked(const List& root, u64 presents);
    bool ExpandParallelLocked(const List& root, ExpandState& state, u64 presents);
    void ResolveDeferred(u64* record);
    u64 FinishSubmitLocked(QueueObject& queue, Submission&& submission,
                           std::vector<Action>&& actions, std::vector<u64>&& refs);
    u64 SubmitInternal(QueueObject& queue, std::vector<u64>&& list_words,
                       std::vector<Action>&& actions, std::vector<u64>&& refs);
    void OnComplete(u64 seq);
    void OnQueueFinish(u64 seq);
    [[nodiscard]] bool QueueFinishReadyLocked(u64 seq) const;
    void ApplyAction(const Action& action);

    CommandBufferObject* Recording(u64 cmd_va, const char* function);
    void NewSegment(CommandBufferObject& cb, u64 start, u64 end_va);
    void NewSyntheticSegment(CommandBufferObject& cb, u64 needed);
    u64* AllocRecord(CommandBufferObject& cb, Op op, u16 flags, u32 payload_bytes, u32 keep);
    void RecordScalar(CommandBufferObject& cb, ScalarCommand command,
                      const std::array<s32, 4>& values);
    void InsertList(u64 handle, const std::vector<std::pair<u64, u64>>& ranges,
                    std::shared_ptr<const List> list);

    template <typename P>
    P* Emit(CommandBufferObject& cb, Op op, u16 flags = 0, u32 tail_bytes = 0) {
        static_assert(sizeof(P) % 8 == 0);
        u64* header = AllocRecord(cb, op, flags, static_cast<u32>(sizeof(P)) + tail_bytes,
                                  COMMAND_RESERVE);
        return reinterpret_cast<P*>(header + 1);
    }

    void AddRef(CommandBufferObject& cb, u64 serial) {
        u64& cached = cb.RefSlot(serial);
        if (cached == serial) {
            return;
        }
        cached = serial;
        cb.refs.push_back(serial);
        if (SinkObject* state = StateOf(serial)) {
            state->list_refs.fetch_add(1);
        }
    }
    void AbandonRecording(CommandBufferObject& cb);
    void FinishBindings(CommandBufferObject& cb);
    bool DrainBindings(CommandBufferObject& cb, bool fast = false);

    bool ReadView(u64 view_va, TextureViewDesc& view);
    bool ResolveTarget(CommandBufferObject& cb, u64 texture_va, u64 view_va, RenderTargetRef& out,
                       const char* function, TextureObject** texture = nullptr);

    bool GuestRead(u64 va, void* dst, size_t size);
    bool GuestWrite(u64 va, const void* src, size_t size);
};

template <typename T>
T* Recorder::Impl::Lookup(Slab<T>& slab, ObjectKind kind, u64 va, const char* function,
                          bool untagged_is_empty) {
    if (va == 0) {
        NVN_BAD_ARGUMENT_IN(stats, function, "null object pointer (expected kind {})",
                            static_cast<u32>(kind));
        return nullptr;
    }
    GuestTag tag{};
    if (!ReadTag(va, tag)) {
        return nullptr;
    }
    if (untagged_is_empty && tag.magic == 0) {
        return nullptr;
    }
    if (tag.magic != GUEST_TAG_MAGIC || tag.kind != static_cast<u32>(kind)) {
        NVN_WARN_LIMITED(stats.tag_mismatch,
                         "[nvn] tag mismatch in {} (NVN call {}): expected kind {} at {:#x}, found "
                         "magic {:#x} kind {}",
                         function, CurrentNvnCall(), static_cast<u32>(kind), va, tag.magic,
                         tag.kind);
        return nullptr;
    }
    T* object = slab.Get(tag.serial);
    if (!object) {
        NVN_WARN_LIMITED(stats.stale_serial,
                         "[nvn] stale object in {}: kind {} at {:#x} serial {:#x}", function,
                         static_cast<u32>(kind), va, tag.serial);
    }
    return object;
}

template <typename T>
T* Recorder::Impl::Create(Slab<T>& slab, ObjectKind kind, u64 va, bool count_reinit) {
    if (va == 0) {
        NVN_BAD_ARGUMENT_IN(stats, "Create", "null object pointer (kind {})",
                            static_cast<u32>(kind));
        return nullptr;
    }
    GuestTag old{};
    if (count_reinit && memory.Read(va, &old, sizeof(old)) && old.magic == GUEST_TAG_MAGIC &&
        old.kind == static_cast<u32>(kind) && slab.Get(old.serial)) {
        ++stats.reinitialized_objects;
        if constexpr (std::is_same_v<T, TextureObject>) {
            std::lock_guard lock{retire_mutex};
            reinitialized_textures.push_back(old.serial);
            if (reinitialized_textures.size() >= reinitialized_prune_at) {
                PruneReinitializedLocked();
            }
        }
    }
    T* object = slab.Allocate();
    if (!object) {
        NVN_BAD_ARGUMENT_IN(stats, "Create", "object table full (kind {})",
                            static_cast<u32>(kind));
        return nullptr;
    }
    if (!WriteTag(va, kind, object->serial)) {
        slab.Free(object->serial);
        return nullptr;
    }
    return object;
}

}
