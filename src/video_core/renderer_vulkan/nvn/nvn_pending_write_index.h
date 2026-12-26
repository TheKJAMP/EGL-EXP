// SPDX-FileCopyrightText: Copyright 2026 Eglantine Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later


#pragma once

#include <algorithm>
#include <array>
#include <bitset>
#include <cstddef>
#include <unordered_map>
#include <vector>

#include "common/common_types.h"

namespace Vulkan::Nvn {

class PendingWriteIndex {
public:
    static constexpr u32 BLOCK_SHIFT = 14;
    static constexpr u32 FINE_SHIFT = 8;
    static constexpr u64 MAX_BLOCKS = 64;
    static constexpr u64 MAX_FINE_BLOCKS = 8;
    static constexpr u64 SMALL_WRITE = u64{1} << FINE_SHIFT;

    [[nodiscard]] static bool IsWide(u64 begin, u64 end) noexcept {
        return ((end - 1) >> BLOCK_SHIFT) - (begin >> BLOCK_SHIFT) >= MAX_BLOCKS;
    }

    void Add(u32 index, u64 begin, u64 end) {
        if (IsWide(begin, end)) {
            wide.push_back(index);
            return;
        }
        const bool is_small = IsSmall(begin, end);
        for (u64 block = begin >> BLOCK_SHIFT; block <= (end - 1) >> BLOCK_SHIFT; ++block) {
            Block& entry = blocks[block];
            (is_small ? entry.minor : entry.major).push_back(index);
        }
        if (is_small) {
            for (u64 block = begin >> FINE_SHIFT; block <= (end - 1) >> FINE_SHIFT; ++block) {
                fine[block].push_back(index);
            }
        }
    }

    void Remove(u32 index, u64 begin, u64 end) {
        if (IsWide(begin, end)) {
            Take(wide, index);
            return;
        }
        const bool is_small = IsSmall(begin, end);
        for (u64 block = begin >> BLOCK_SHIFT; block <= (end - 1) >> BLOCK_SHIFT; ++block) {
            if (const auto it = blocks.find(block); it != blocks.end()) {
                Take(is_small ? it->second.minor : it->second.major, index);
            }
        }
        if (is_small) {
            for (u64 block = begin >> FINE_SHIFT; block <= (end - 1) >> FINE_SHIFT; ++block) {
                if (const auto it = fine.find(block); it != fine.end()) {
                    Take(it->second, index);
                }
            }
        }
    }

    template <typename Visitor>
    bool Visit(u64 begin, u64 end, Visitor&& visit) const {
        const auto any = [&](const std::vector<u32>& list) {
            return std::ranges::any_of(list, visit);
        };
        if (any(wide)) {
            return true;
        }
        const u64 fine_first = begin >> FINE_SHIFT;
        const u64 fine_last = (end - 1) >> FINE_SHIFT;
        const bool use_fine = fine_last - fine_first < MAX_FINE_BLOCKS;
        for (u64 block = begin >> BLOCK_SHIFT; block <= (end - 1) >> BLOCK_SHIFT; ++block) {
            const auto it = blocks.find(block);
            if (it == blocks.end()) {
                continue;
            }
            if (any(it->second.major) || (!use_fine && any(it->second.minor))) {
                return true;
            }
        }
        if (use_fine) {
            for (u64 block = fine_first; block <= fine_last; ++block) {
                if (const auto it = fine.find(block); it != fine.end() && any(it->second)) {
                    return true;
                }
            }
        }
        return false;
    }

    void Reset(size_t writes) {
        const size_t keep = 4 * writes + 1024;
        if (blocks.size() > keep) {
            blocks.clear();
        } else {
            for (auto& [block, entry] : blocks) {
                entry.major.clear();
                entry.minor.clear();
            }
        }
        if (fine.size() > keep) {
            fine.clear();
        } else {
            for (auto& [block, list] : fine) {
                list.clear();
            }
        }
        wide.clear();
    }

private:
    struct Block {
        std::vector<u32> major;
        std::vector<u32> minor;
    };

    [[nodiscard]] static bool IsSmall(u64 begin, u64 end) noexcept {
        return end - begin <= SMALL_WRITE;
    }

    static void Take(std::vector<u32>& list, u32 index) {
        if (const auto it = std::ranges::find(list, index); it != list.end()) {
            *it = list.back();
            list.pop_back();
        }
    }

    std::unordered_map<u64, Block> blocks;
    std::unordered_map<u64, std::vector<u32>> fine;
    std::vector<u32> wide;
};

struct WordBlock {
    static constexpr u32 SHIFT = 9;
    static constexpr u64 BYTES = u64{1} << SHIFT;
    static constexpr u64 WORD = 8;

    [[nodiscard]] static bool Fits(u64 begin, u64 end) noexcept {
        return end > begin && ((begin | end) & (WORD - 1)) == 0 &&
               begin >> SHIFT == (end - 1) >> SHIFT;
    }

    [[nodiscard]] static u64 Mask(u64 begin, u64 end) noexcept {
        const u64 words = (end - begin) / WORD;
        const u64 bits = words >= 64 ? ~u64{0} : (u64{1} << words) - 1;
        return bits << ((begin & (BYTES - 1)) / WORD);
    }

    [[nodiscard]] static u64 Slot(u64 block, u64 slots) noexcept {
        return ((block * 0x9e3779b97f4a7c15ULL) >> 32) & (slots - 1);
    }
};

class WrittenWords {
public:
    [[nodiscard]] bool TestAndSet(u64 begin, u64 end) noexcept {
        const u64 block = (begin >> WordBlock::SHIFT) + 1;
        const u64 mask = WordBlock::Mask(begin, end);
        Entry& entry = entries[WordBlock::Slot(block, SLOTS)];
        if (entry.block != block) {
            entry = {block, mask};
            return false;
        }
        const bool covered = (entry.mask & mask) == mask;
        entry.mask |= mask;
        return covered;
    }

    void Clear() noexcept {
        entries.fill({});
    }

private:
    static constexpr u64 SLOTS = 4096;
    struct Entry {
        u64 block{};
        u64 mask{};
    };
    std::array<Entry, SLOTS> entries{};
};

class SmallPendingWrites {
public:
    void Note(u64 begin, u64 end, u64 seq, u64 completed) {
        if ((used + 1) * 2 > entries.size()) {
            Rebuild(completed);
        }
        const u64 block = (begin >> WordBlock::SHIFT) + 1;
        const u64 mask = WordBlock::Mask(begin, end);
        pages.set(PageBit(block));
        Entry& entry = entries[Find(block)];
        if (entry.block == 0) {
            ++used;
            entry = {block, mask, seq, false};
            return;
        }
        if (entry.mask == 0 || entry.seq <= completed) {
            entry = {block, mask, seq, false};
            return;
        }
        entry.mask |= mask;
        entry.mixed |= seq != entry.seq;
        entry.seq = (std::max)(entry.seq, seq);
    }

    [[nodiscard]] bool Overlaps(u64 begin, u64 end, u64 completed) const {
        return Visit(begin, end, [&](const Entry& entry, u64 lo, u64 hi) {
            const u64 first = lo & ~(WordBlock::WORD - 1);
            const u64 last = (hi + WordBlock::WORD - 1) & ~(WordBlock::WORD - 1);
            return entry.seq > completed && (entry.mask & WordBlock::Mask(first, last)) != 0;
        });
    }

    void Erase(u64 begin, u64 end) {
        Visit(begin, end, [](const Entry& entry, u64 lo, u64 hi) {
            const u64 first = (lo + WordBlock::WORD - 1) & ~(WordBlock::WORD - 1);
            const u64 last = hi & ~(WordBlock::WORD - 1);
            if (first < last) {
                const_cast<Entry&>(entry).mask &= ~WordBlock::Mask(first, last);
            }
            return false;
        });
    }

    void EraseSeq(u64 seq) noexcept {
        for (Entry& entry : entries) {
            if (entry.block == 0 || entry.seq != seq) {
                continue;
            }
            if (entry.mixed) {
                --entry.seq;
            } else {
                entry.mask = 0;
            }
        }
    }

    [[nodiscard]] size_t Slots() const noexcept {
        return entries.size();
    }

private:
    static constexpr u32 PAGE_SHIFT = 5;
    static constexpr size_t PAGE_BITS = 4096;
    static constexpr size_t MIN_SLOTS = 4096;
    struct Entry {
        u64 block{};
        u64 mask{};
        u64 seq{};
        bool mixed{};
    };

    [[nodiscard]] static size_t PageBit(u64 block) noexcept {
        return static_cast<size_t>(WordBlock::Slot((block - 1) >> PAGE_SHIFT, PAGE_BITS));
    }

    [[nodiscard]] size_t Find(u64 block) const noexcept {
        size_t at = static_cast<size_t>(WordBlock::Slot(block, entries.size()));
        while (entries[at].block != 0 && entries[at].block != block) {
            at = (at + 1) & (entries.size() - 1);
        }
        return at;
    }

    template <typename Visitor>
    bool Visit(u64 begin, u64 end, Visitor&& visit) const {
        if (used == 0 || end <= begin) {
            return false;
        }
        const u64 last = (end - 1) >> WordBlock::SHIFT;
        if (last - (begin >> WordBlock::SHIFT) >= entries.size()) {
            for (const Entry& entry : entries) {
                const u64 base = (entry.block - 1) << WordBlock::SHIFT;
                if (entry.block != 0 && base < end && begin < base + WordBlock::BYTES &&
                    visit(entry, (std::max)(begin, base),
                          (std::min)(end, base + WordBlock::BYTES))) {
                    return true;
                }
            }
            return false;
        }
        for (u64 block = begin >> WordBlock::SHIFT; block <= last;) {
            if (!pages.test(PageBit(block + 1))) {
                block = ((block >> PAGE_SHIFT) + 1) << PAGE_SHIFT;
                continue;
            }
            const Entry& entry = entries[Find(block + 1)];
            const u64 base = block << WordBlock::SHIFT;
            if (entry.block != 0 && visit(entry, (std::max)(begin, base),
                                          (std::min)(end, base + WordBlock::BYTES))) {
                return true;
            }
            ++block;
        }
        return false;
    }

    void Rebuild(u64 completed) {
        std::vector<Entry> live;
        for (const Entry& entry : entries) {
            if (entry.block != 0 && entry.mask != 0 && entry.seq > completed) {
                live.push_back(entry);
            }
        }
        size_t slots = MIN_SLOTS;
        while (slots < live.size() * 4) {
            slots *= 2;
        }
        entries.assign(slots, {});
        pages.reset();
        used = live.size();
        for (const Entry& entry : live) {
            entries[Find(entry.block)] = entry;
            pages.set(PageBit(entry.block));
        }
    }

    std::vector<Entry> entries;
    std::bitset<PAGE_BITS> pages;
    size_t used{};
};

}
