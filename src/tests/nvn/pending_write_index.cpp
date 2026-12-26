// SPDX-FileCopyrightText: Copyright 2026 Eglantine Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later


#include <algorithm>
#include <map>
#include <memory>
#include <random>
#include <set>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "video_core/renderer_vulkan/nvn/nvn_pending_write_index.h"

namespace {

using Vulkan::Nvn::PendingWriteIndex;

struct Write {
    u64 begin;
    u64 end;
    bool live;
};

}

TEST_CASE("NVN pending write index: a small query skips the small writes elsewhere in its block",
          "[nvn]") {
    PendingWriteIndex index;
    for (u32 i = 0; i < 1024; ++i) {
        index.Add(i, 0x40000 + i * 16, 0x40000 + i * 16 + 8);
    }
    size_t visited = 0;
    bool found = false;
    index.Visit(0x40100, 0x40108, [&](u32 i) {
        ++visited;
        found |= i == 16;
        return false;
    });
    CHECK(found);
    CHECK(visited == 16);
    visited = 0;
    index.Visit(0x40000, 0x44000, [&](u32) {
        ++visited;
        return false;
    });
    CHECK(visited == 1024);
}

TEST_CASE("NVN pending write index: every overlapping write is visited", "[nvn]") {
    PendingWriteIndex index;
    std::vector<Write> writes;
    std::mt19937 random{7};
    const auto pick = [&](u64 limit) { return u64{random()} % limit; };
    const auto range = [&] {
        static constexpr u64 SIZES[]{8, 16, 256, 257, 4096, 0x9000, 0x180000};
        const u64 begin = pick(0x200000);
        return Write{begin, begin + SIZES[pick(7)], true};
    };
    size_t missed = 0;
    size_t dead = 0;
    for (u32 step = 0; step < 4000; ++step) {
        if (!writes.empty() && pick(3) == 0) {
            const u32 at = static_cast<u32>(pick(writes.size()));
            if (writes[at].live) {
                index.Remove(at, writes[at].begin, writes[at].end);
                writes[at].live = false;
            }
        } else {
            writes.push_back(range());
            index.Add(static_cast<u32>(writes.size() - 1), writes.back().begin,
                      writes.back().end);
        }
        if (step == 2000) {
            index.Reset(writes.size());
            for (u32 i = 0; i < static_cast<u32>(writes.size()); ++i) {
                if (writes[i].live) {
                    index.Add(i, writes[i].begin, writes[i].end);
                }
            }
        }
        const Write query = range();
        if (PendingWriteIndex::IsWide(query.begin, query.end)) {
            continue;
        }
        std::set<u32> seen;
        index.Visit(query.begin, query.end, [&](u32 i) {
            dead += writes[i].live ? 0 : 1;
            seen.insert(i);
            return false;
        });
        for (u32 i = 0; i < static_cast<u32>(writes.size()); ++i) {
            const Write& write = writes[i];
            if (write.live && write.begin < query.end && query.begin < write.end &&
                !seen.contains(i)) {
                ++missed;
            }
        }
    }
    CHECK(missed == 0);
    CHECK(dead == 0);
}

TEST_CASE("NVN written words: covered only after every word was noted", "[nvn]") {
    using Vulkan::Nvn::WordBlock;
    auto words = std::make_unique<Vulkan::Nvn::WrittenWords>();
    CHECK(WordBlock::Fits(0x1000, 0x1010));
    CHECK(WordBlock::Fits(0x1000, 0x1200));
    CHECK_FALSE(WordBlock::Fits(0x11F8, 0x1208));
    CHECK_FALSE(WordBlock::Fits(0x1004, 0x1010));
    CHECK_FALSE(WordBlock::Fits(0x1000, 0x1000));
    CHECK_FALSE(words->TestAndSet(0x1000, 0x1010));
    CHECK(words->TestAndSet(0x1000, 0x1010));
    CHECK(words->TestAndSet(0x1008, 0x1010));
    CHECK_FALSE(words->TestAndSet(0x1008, 0x1018));
    CHECK(words->TestAndSet(0x1000, 0x1018));
    CHECK_FALSE(words->TestAndSet(0x1000, 0x1200));
    CHECK(words->TestAndSet(0x11F8, 0x1200));
    words->Clear();
    CHECK_FALSE(words->TestAndSet(0x1000, 0x1010));
    std::mt19937 random{3};
    std::set<u64> noted;
    size_t wrong = 0;
    for (u32 step = 0; step < 200000; ++step) {
        const u64 begin = 0x40000000 + (random() % 0x400000 & ~u64{7});
        const u64 end = begin + 8 * (1 + random() % 4);
        if (!WordBlock::Fits(begin, end)) {
            continue;
        }
        bool known = true;
        for (u64 at = begin; at < end; at += 8) {
            known &= !noted.insert(at).second;
        }
        wrong += words->TestAndSet(begin, end) && !known;
    }
    CHECK(wrong == 0);
}

TEST_CASE("NVN small pending writes: no live word is missed", "[nvn]") {
    using Vulkan::Nvn::WordBlock;
    Vulkan::Nvn::SmallPendingWrites writes;
    CHECK_FALSE(writes.Overlaps(0, ~u64{0}, 0));
    std::mt19937 random{11};
    std::map<u64, u64> model;
    size_t missed = 0;
    size_t stale = 0;
    u64 seq = 1;
    u64 completed = 0;
    for (u32 step = 0; step < 60000; ++step) {
        if (step % 500 == 499) {
            ++seq;
            completed = seq > 3 ? seq - 3 : 0;
        }
        const u64 begin = 0x3100000000 + (random() % 0x800000 & ~u64{7});
        const u64 end = begin + 8 * (1 + random() % 4);
        if (WordBlock::Fits(begin, end)) {
            writes.Note(begin, end, seq, completed);
            for (u64 at = begin; at < end; at += 8) {
                model[at] = seq;
            }
        }
        if (step % 16 == 0) {
            const u64 from = 0x3100000000 + random() % 0x800000;
            const u64 to = from + 1 + random() % 0x4000;
            writes.Erase(from, to);
            for (auto it = model.lower_bound((from + 7) & ~u64{7});
                 it != model.end() && it->first + 8 <= to;) {
                it = model.erase(it);
            }
        }
        const u64 from = 0x3100000000 + random() % 0x800000;
        const u64 to = from + 1 + random() % 0x400;
        bool expected = false;
        for (auto it = model.lower_bound(from & ~u64{7}); it != model.end() && it->first < to;
             ++it) {
            expected |= it->second > completed;
        }
        const bool found = writes.Overlaps(from, to, completed);
        missed += expected && !found;
        stale += found && !expected;
    }
    CHECK(missed == 0);
    CHECK(stale < 60000 / 20);
    CHECK(writes.Slots() <= 65536);
    CHECK_FALSE(writes.Overlaps(0, ~u64{0}, seq));
}

TEST_CASE("NVN small pending writes: a lost submission leaves the older one", "[nvn]") {
    Vulkan::Nvn::SmallPendingWrites writes;
    writes.Note(0x1000, 0x1010, 5, 4);
    writes.Note(0x1010, 0x1020, 6, 4);
    writes.EraseSeq(6);
    CHECK(writes.Overlaps(0x1000, 0x1010, 4));
    CHECK_FALSE(writes.Overlaps(0x1000, 0x1010, 5));
    writes.EraseSeq(5);
    CHECK_FALSE(writes.Overlaps(0x1000, 0x1020, 4));
}

TEST_CASE("NVN small pending writes: two lost submissions leave a third one", "[nvn]") {
    for (const bool newest_first : {true, false}) {
        Vulkan::Nvn::SmallPendingWrites writes;
        writes.Note(0x1000, 0x1010, 5, 4);
        writes.Note(0x1010, 0x1020, 6, 4);
        writes.Note(0x1020, 0x1030, 7, 4);
        writes.EraseSeq(newest_first ? 7 : 6);
        writes.EraseSeq(newest_first ? 6 : 7);
        CHECK(writes.Overlaps(0x1000, 0x1010, 4));
        CHECK_FALSE(writes.Overlaps(0x1000, 0x1030, 7));
    }
}

TEST_CASE("NVN small pending writes: reports every write the plain list reports", "[nvn]") {
    using Vulkan::Nvn::WordBlock;
    struct Pending {
        u64 begin;
        u64 end;
        u64 seq;
    };
    constexpr u64 BASE = 0x3100000000;
    const auto note = [](std::vector<Pending>& list, u64 begin, u64 end, u64 seq) {
        std::erase_if(list, [&](const Pending& write) {
            return begin <= write.begin && write.end <= end;
        });
        list.push_back({begin, end, seq});
    };
    const auto overlaps = [](const std::vector<Pending>& list, u64 begin, u64 end, u64 completed) {
        return std::ranges::any_of(list, [&](const Pending& write) {
            return write.seq > completed && write.begin < end && begin < write.end;
        });
    };
    for (const u64 span : {u64{0x800}, u64{0x20000}}) {
        std::mt19937 random{23};
        Vulkan::Nvn::SmallPendingWrites small;
        std::vector<Pending> plain;
        std::vector<Pending> wide;
        size_t missed = 0;
        size_t reported = 0;
        u64 seq = 1;
        u64 completed = 0;
        for (u32 step = 0; step < 60000; ++step) {
            if (step % 40 == 39) {
                ++seq;
            }
            if (step % 160 == 159) {
                completed = (std::max)(completed, seq - 1 - random() % 6);
                const auto done = [&](const Pending& write) { return write.seq <= completed; };
                std::erase_if(plain, done);
                std::erase_if(wide, done);
            }
            if (step % 100 == 99) {
                for (u32 lost = 0; lost < 1 + random() % 3; ++lost) {
                    const u64 victim = completed + 1 + random() % (seq - completed);
                    const auto gone = [&](const Pending& write) { return write.seq == victim; };
                    std::erase_if(plain, gone);
                    std::erase_if(wide, gone);
                    small.EraseSeq(victim);
                }
            }
            const u64 at = seq - (seq - completed > 2 ? random() % 2 : 0);
            u64 begin = BASE + random() % span;
            u64 end = begin + 1 + random() % (random() % 16 == 0 ? 0x500 : 0x20);
            if (random() % 4 != 0) {
                begin &= ~u64{7};
                end = (end + 7) & ~u64{7};
            }
            note(plain, begin, end, at);
            if (WordBlock::Fits(begin, end)) {
                small.Note(begin, end, at, completed);
            } else {
                note(wide, begin, end, at);
            }
            const u64 from = BASE + random() % span;
            const u64 to = from + 1 + random() % 0x300;
            if (overlaps(plain, from, to, completed)) {
                ++reported;
                missed += !small.Overlaps(from, to, completed) &&
                          !overlaps(wide, from, to, completed);
            }
        }
        CHECK(reported > 1000);
        CHECK(missed == 0);
        CHECK_FALSE(small.Overlaps(0, ~u64{0}, seq));
    }
}
