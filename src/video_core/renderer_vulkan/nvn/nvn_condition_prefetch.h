// SPDX-FileCopyrightText: Copyright 2026 Vortex727 (FUKKO)
// SPDX-License-Identifier: GPL-3.0-or-later


#pragma once

#include <algorithm>
#include <cstddef>
#include <limits>
#include <vector>

#include "common/common_types.h"

namespace Vulkan::Nvn {

struct Pool;

class GranuleSet {
public:
    void Clear() {
        count = 0;
        if (++epoch == 0) {
            slots.assign(slots.size(), {});
            epoch = 1;
        }
    }

    void Insert(u64 granule) {
        if ((count + 1) * 2 > slots.size()) {
            Grow();
        }
        Slot& slot = slots[Locate(granule)];
        if (slot.epoch != epoch) {
            slot = {granule, epoch};
            ++count;
        }
    }

    [[nodiscard]] bool Contains(u64 granule) const {
        return count != 0 && slots[Locate(granule)].epoch == epoch;
    }

    [[nodiscard]] size_t Size() const noexcept {
        return count;
    }

private:
    struct Slot {
        u64 granule = 0;
        u32 epoch = 0;
    };

    [[nodiscard]] size_t Locate(u64 granule) const {
        const size_t mask = slots.size() - 1;
        size_t index = static_cast<size_t>((granule * 0x9E3779B97F4A7C15ULL) >> 32) & mask;
        while (slots[index].epoch == epoch && slots[index].granule != granule) {
            index = (index + 1) & mask;
        }
        return index;
    }

    void Grow() {
        std::vector<Slot> old(slots.empty() ? 1024 : slots.size() * 2);
        old.swap(slots);
        for (const Slot& slot : old) {
            if (slot.epoch == epoch) {
                slots[Locate(slot.granule)] = slot;
            }
        }
    }

    std::vector<Slot> slots;
    size_t count = 0;
    u32 epoch = 1;
};

template <typename Key, typename Value, typename Hash>
class EpochMap {
public:
    void Clear() {
        count = 0;
        if (++epoch == 0) {
            slots.assign(slots.size(), {});
            epoch = 1;
        }
    }

    [[nodiscard]] Value* Find(const Key& key) {
        if (count == 0) {
            return nullptr;
        }
        Slot& slot = slots[Locate(key)];
        return slot.epoch == epoch ? &slot.value : nullptr;
    }

    [[nodiscard]] const Value* Find(const Key& key) const {
        if (count == 0) {
            return nullptr;
        }
        const Slot& slot = slots[Locate(key)];
        return slot.epoch == epoch ? &slot.value : nullptr;
    }

    Value& Obtain(const Key& key, const Value& initial) {
        if ((count + 1) * 2 > slots.size()) {
            Grow();
        }
        Slot& slot = slots[Locate(key)];
        if (slot.epoch != epoch) {
            slot = {key, initial, epoch};
            ++count;
        }
        return slot.value;
    }

private:
    struct Slot {
        Key key{};
        Value value{};
        u32 epoch = 0;
    };

    [[nodiscard]] size_t Locate(const Key& key) const {
        const size_t mask = slots.size() - 1;
        size_t index = static_cast<size_t>(Hash{}(key) >> 32) & mask;
        while (slots[index].epoch == epoch && !(slots[index].key == key)) {
            index = (index + 1) & mask;
        }
        return index;
    }

    void Grow() {
        std::vector<Slot> old(slots.empty() ? 1024 : slots.size() * 2);
        old.swap(slots);
        for (const Slot& slot : old) {
            if (slot.epoch == epoch) {
                slots[Locate(slot.key)] = slot;
            }
        }
    }

    std::vector<Slot> slots;
    size_t count = 0;
    u32 epoch = 1;
};

class ConditionPrefetch {
public:
    static constexpr u64 COUNTER_BYTES = 8;
    static constexpr u64 GRANULE_CHECK_LIMIT = 64;

    struct Entry {
        u64 address;
        u32 mode;
        u32 slot;
        u64 position;
        const Pool* pool_a;
        u64 offset_a;
        const Pool* pool_b;
        u64 offset_b;
        bool used{};
    };

    void Add(const Entry& entry) {
        if (entries.size() >= COMPACT_AT && live * 2 < entries.size()) {
            Compact();
        }
        const u32 next = static_cast<u32>(entries.size());
        u32& index = by_key.Obtain(Key(entry.address, entry.mode), NONE);
        if (index != NONE) {
            Count(entries[index], -1);
            entries[index] = entry;
        } else {
            index = next;
            entries.push_back(entry);
            ++live;
        }
        oldest = (std::min)(oldest, entry.position);
        Count(entry, +1);
    }

    [[nodiscard]] const Entry* Find(u64 address, u32 mode, const Pool* pool_a, u64 offset_a,
                                    const Pool* pool_b, u64 offset_b) const {
        const u32* const index = by_key.Find(Key(address, mode));
        if (index == nullptr || *index == NONE) {
            return nullptr;
        }
        const Entry& e = entries[*index];
        if (e.pool_a != pool_a || e.offset_a != offset_a || e.pool_b != pool_b ||
            e.offset_b != offset_b) {
            return nullptr;
        }
        return &e;
    }

    void MarkUsed(const Entry& entry) {
        entries[static_cast<size_t>(&entry - entries.data())].used = true;
    }

    [[nodiscard]] size_t Unused() const {
        return static_cast<size_t>(std::ranges::count_if(
            entries, [](const Entry& e) { return e.pool_a != nullptr && !e.used; }));
    }

    [[nodiscard]] bool Contains(u64 address, u32 mode) const {
        const u32* const index = by_key.Find(Key(address, mode));
        return index != nullptr && *index != NONE;
    }

    void Invalidate(const Pool& pool, u64 offset, u64 size) {
        if (live == 0) {
            return;
        }
        const s32* const pool_users = pools.Find(&pool);
        if (pool_users == nullptr || *pool_users == 0) {
            return;
        }
        const u64 end = offset + (size == 0 ? 1 : size);
        const u64 first = offset / COUNTER_BYTES;
        const u64 last = (end - 1) / COUNTER_BYTES;
        if (last - first < GRANULE_CHECK_LIMIT) {
            bool hit = false;
            for (u64 g = first; g <= last && !hit; ++g) {
                const s32* const users = granules.Find(GranuleKey{&pool, g});
                hit = users != nullptr && *users != 0;
            }
            if (!hit) {
                return;
            }
        }
        const auto touches = [&](const Pool* p, u64 at) {
            return p == &pool && at < end && offset < at + COUNTER_BYTES;
        };
        EraseIf([&](const Entry& e) {
            return touches(e.pool_a, e.offset_a) || touches(e.pool_b, e.offset_b);
        });
    }

    void DropRecycled(u64 allocated, u64 ring_slots) {
        if (live == 0 || allocated <= oldest + ring_slots) {
            return;
        }
        EraseIf([&](const Entry& e) { return allocated > e.position + ring_slots; });
        Compact();
    }

    void Clear() {
        if (entries.empty()) {
            return;
        }
        entries.clear();
        by_key.Clear();
        pools.Clear();
        granules.Clear();
        live = 0;
        oldest = NEVER;
    }

    [[nodiscard]] bool Empty() const noexcept {
        return live == 0;
    }
    [[nodiscard]] size_t Size() const noexcept {
        return live;
    }

private:
    static constexpr u32 NONE = (std::numeric_limits<u32>::max)();
    static constexpr u64 NEVER = (std::numeric_limits<u64>::max)() / 2;
    static constexpr size_t COMPACT_AT = 4096;

    struct GranuleKey {
        const Pool* pool;
        u64 granule;
        bool operator==(const GranuleKey&) const = default;
    };
    struct GranuleHash {
        u64 operator()(const GranuleKey& k) const noexcept {
            return ((reinterpret_cast<u64>(k.pool) >> 4) * 0xC2B2AE3D27D4EB4FULL + k.granule) *
                   0x9E3779B97F4A7C15ULL;
        }
    };
    struct PoolHash {
        u64 operator()(const Pool* pool) const noexcept {
            return (reinterpret_cast<u64>(pool) >> 4) * 0x9E3779B97F4A7C15ULL;
        }
    };
    struct AddressHash {
        u64 operator()(u64 key) const noexcept {
            return key * 0x9E3779B97F4A7C15ULL;
        }
    };

    [[nodiscard]] static u64 Key(u64 address, u32 mode) noexcept {
        return (address << 1) | (mode & 1);
    }

    void CountCounter(const Pool* pool, u64 offset, s32 delta) {
        pools.Obtain(pool, 0) += delta;
        for (u64 g = offset / COUNTER_BYTES; g <= (offset + COUNTER_BYTES - 1) / COUNTER_BYTES;
             ++g) {
            granules.Obtain(GranuleKey{pool, g}, 0) += delta;
        }
    }
    void Count(const Entry& e, s32 delta) {
        CountCounter(e.pool_a, e.offset_a, delta);
        CountCounter(e.pool_b, e.offset_b, delta);
    }
    template <typename Predicate>
    void EraseIf(Predicate&& predicate) {
        for (Entry& e : entries) {
            if (e.pool_a == nullptr || !predicate(e)) {
                continue;
            }
            Count(e, -1);
            by_key.Obtain(Key(e.address, e.mode), NONE) = NONE;
            e.pool_a = nullptr;
            --live;
        }
        if (live == 0) {
            Clear();
        }
    }
    void Compact() {
        if (live == entries.size()) {
            RefreshOldest();
            return;
        }
        std::erase_if(entries, [](const Entry& e) { return e.pool_a == nullptr; });
        by_key.Clear();
        pools.Clear();
        granules.Clear();
        for (u32 index = 0; index < static_cast<u32>(entries.size()); ++index) {
            const Entry& e = entries[index];
            by_key.Obtain(Key(e.address, e.mode), index);
            Count(e, +1);
        }
        RefreshOldest();
    }
    void RefreshOldest() {
        oldest = NEVER;
        for (const Entry& e : entries) {
            oldest = (std::min)(oldest, e.position);
        }
    }

    std::vector<Entry> entries;
    EpochMap<u64, u32, AddressHash> by_key;
    EpochMap<const Pool*, s32, PoolHash> pools;
    EpochMap<GranuleKey, s32, GranuleHash> granules;
    size_t live = 0;
    u64 oldest = NEVER;
};

}
