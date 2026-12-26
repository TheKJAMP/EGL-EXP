// SPDX-FileCopyrightText: Copyright 2026 Vortex727 (FUKKO)
// SPDX-License-Identifier: GPL-3.0-or-later


#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "video_core/renderer_vulkan/nvn/nvn_condition_prefetch.h"
#include "video_core/renderer_vulkan/nvn/nvn_counters.h"
#include "video_core/renderer_vulkan/nvn/nvn_impl.h"

namespace {

using Vulkan::Nvn::ConditionPrefetch;
using Vulkan::Nvn::Pool;

ConditionPrefetch::Entry Make(u64 address, u32 mode, const Pool& pool, u64 offset,
                              u64 position = 0) {
    return {.address = address,
            .mode = mode,
            .slot = 0,
            .position = position,
            .pool_a = &pool,
            .offset_a = offset,
            .pool_b = &pool,
            .offset_b = offset + 16};
}

}

TEST_CASE("NVN condition prefetch: a predicate serves the same address, mode and pair only",
          "[nvn]") {
    Pool pool;
    Pool other;
    ConditionPrefetch prefetch;
    prefetch.Add(Make(0x1000, 1, pool, 0x100));
    CHECK(prefetch.Find(0x1000, 1, &pool, 0x100, &pool, 0x110) != nullptr);
    CHECK(prefetch.Find(0x1000, 0, &pool, 0x100, &pool, 0x110) == nullptr);
    CHECK(prefetch.Find(0x1010, 1, &pool, 0x110, &pool, 0x120) == nullptr);
    CHECK(prefetch.Find(0x1000, 1, &other, 0x100, &other, 0x110) == nullptr);
    CHECK(prefetch.Contains(0x1000, 1));
    CHECK_FALSE(prefetch.Contains(0x1000, 0));
}

TEST_CASE("NVN condition prefetch: a write to either counter drops the predicate", "[nvn]") {
    Pool pool;
    Pool other;
    ConditionPrefetch prefetch;
    const auto fill = [&] {
        prefetch.Clear();
        prefetch.Add(Make(0x1000, 0, pool, 0x100));
        prefetch.Add(Make(0x2000, 0, pool, 0x200));
    };
    fill();
    prefetch.Invalidate(other, 0x100, 0x200);
    prefetch.Invalidate(pool, 0x108, 8);
    prefetch.Invalidate(pool, 0x118, 8);
    prefetch.Invalidate(pool, 0xFF, 1);
    CHECK(prefetch.Size() == 2);
    prefetch.Invalidate(pool, 0x107, 1);
    CHECK_FALSE(prefetch.Contains(0x1000, 0));
    CHECK(prefetch.Contains(0x2000, 0));
    fill();
    prefetch.Invalidate(pool, 0x210, 16);
    CHECK(prefetch.Contains(0x1000, 0));
    CHECK_FALSE(prefetch.Contains(0x2000, 0));
    fill();
    prefetch.Invalidate(pool, 0, 0x10000);
    CHECK(prefetch.Empty());
    fill();
    prefetch.Invalidate(pool, 0x210, 0);
    CHECK_FALSE(prefetch.Contains(0x2000, 0));
    prefetch.Clear();
    prefetch.Add(Make(0x3000, 1, pool, 0x304));
    prefetch.Invalidate(pool, 0x308, 4);
    CHECK(prefetch.Empty());
}

TEST_CASE("NVN condition prefetch: a wide write reaches the predicates of its own pool only",
          "[nvn]") {
    Pool pool;
    Pool other;
    ConditionPrefetch prefetch;
    prefetch.Add(Make(0x1000, 0, pool, 0x100));
    prefetch.Add(Make(0x2000, 0, pool, 0x8000));
    prefetch.Invalidate(other, 0, 0x10000);
    CHECK(prefetch.Size() == 2);
    prefetch.Add(Make(0x3000, 0, other, 0x100));
    prefetch.Invalidate(other, 0, 0x10000);
    CHECK(prefetch.Size() == 2);
    CHECK_FALSE(prefetch.Contains(0x3000, 0));
    prefetch.Invalidate(other, 0, 0x10000);
    CHECK(prefetch.Size() == 2);
    prefetch.Invalidate(pool, 0, 0x1000);
    CHECK_FALSE(prefetch.Contains(0x1000, 0));
    CHECK(prefetch.Contains(0x2000, 0));
    prefetch.Clear();
    prefetch.Add(Make(0x4000, 0, other, 0x100));
    prefetch.Invalidate(pool, 0, 0x10000);
    CHECK(prefetch.Contains(0x4000, 0));
    prefetch.Invalidate(other, 0, 0x10000);
    CHECK(prefetch.Empty());
}

TEST_CASE("NVN condition prefetch: a replaced predicate keeps the index right", "[nvn]") {
    Pool pool;
    ConditionPrefetch prefetch;
    prefetch.Add(Make(0x1000, 0, pool, 0x100));
    prefetch.Add(Make(0x1000, 0, pool, 0x400));
    CHECK(prefetch.Size() == 1);
    prefetch.Invalidate(pool, 0x100, 8);
    CHECK(prefetch.Contains(0x1000, 0));
    prefetch.Invalidate(pool, 0x410, 8);
    CHECK(prefetch.Empty());
}

TEST_CASE("NVN condition prefetch: predicates whose slot the ring handed out again are dropped",
          "[nvn]") {
    Pool pool;
    ConditionPrefetch prefetch;
    constexpr u64 RING = 2048;
    prefetch.Add(Make(0x1000, 0, pool, 0x100, 10));
    prefetch.Add(Make(0x2000, 0, pool, 0x200, 11));
    prefetch.DropRecycled(10 + RING, RING);
    CHECK(prefetch.Size() == 2);
    prefetch.DropRecycled(11 + RING, RING);
    CHECK_FALSE(prefetch.Contains(0x1000, 0));
    CHECK(prefetch.Contains(0x2000, 0));
    prefetch.DropRecycled(12 + RING, RING);
    CHECK(prefetch.Empty());
}

TEST_CASE("NVN condition prefetch: clearing, dropping and adding again keep the index right",
          "[nvn]") {
    Pool pool;
    ConditionPrefetch prefetch;
    for (u64 round = 0; round < 3; ++round) {
        for (u64 i = 0; i < 3000; ++i) {
            prefetch.Add(Make(0x100000 + i * 32, 0, pool, i * 32, i));
        }
        REQUIRE(prefetch.Size() == 3000);
        for (u64 i = 0; i < 3000; i += 2) {
            prefetch.Invalidate(pool, i * 32, 8);
        }
        REQUIRE(prefetch.Size() == 1500);
        prefetch.DropRecycled(1000 + 2048, 2048);
        REQUIRE(prefetch.Size() == 1000);
        CHECK_FALSE(prefetch.Contains(0x100000 + 999 * 32, 0));
        CHECK_FALSE(prefetch.Contains(0x100000 + 1000 * 32, 0));
        const auto* const kept =
            prefetch.Find(0x100000 + 1001 * 32, 0, &pool, 1001 * 32, &pool, 1001 * 32 + 16);
        REQUIRE(kept != nullptr);
        CHECK(kept->position == 1001);
        prefetch.Add(Make(0x100000, 0, pool, 0, 5000));
        CHECK(prefetch.Contains(0x100000, 0));
        prefetch.Invalidate(pool, 16, 8);
        CHECK_FALSE(prefetch.Contains(0x100000, 0));
        prefetch.Clear();
        CHECK(prefetch.Empty());
        CHECK_FALSE(prefetch.Contains(0x100000 + 1001 * 32, 0));
        prefetch.Invalidate(pool, 0, 0x100000);
        CHECK(prefetch.Empty());
    }
}

TEST_CASE("NVN condition prefetch: predicates no operation used are counted", "[nvn]") {
    const Pool pool{};
    ConditionPrefetch prefetch;
    prefetch.Add(Make(0x100, 0, pool, 0x100));
    prefetch.Add(Make(0x200, 0, pool, 0x200));
    prefetch.Add(Make(0x300, 0, pool, 0x300));
    CHECK(prefetch.Unused() == 3);
    const auto* const entry = prefetch.Find(0x200, 0, &pool, 0x200, &pool, 0x210);
    REQUIRE(entry != nullptr);
    prefetch.MarkUsed(*entry);
    prefetch.MarkUsed(*entry);
    CHECK(prefetch.Unused() == 2);
    prefetch.Invalidate(pool, 0x300, 8);
    CHECK(prefetch.Unused() == 1);
    prefetch.Clear();
    CHECK(prefetch.Unused() == 0);
}

TEST_CASE("NVN render conditions: a counter pair is copied as one region only when adjacent",
          "[nvn]") {
    using Vulkan::Nvn::CounterEngine;
    const auto first = reinterpret_cast<VkBuffer>(u64{0x10});
    const auto second = reinterpret_cast<VkBuffer>(u64{0x20});
    std::vector<std::pair<VkBuffer, VkBufferCopy>> copies;
    const auto run = [&](VkBuffer a, u64 a_offset, VkBuffer b, u64 b_offset) {
        copies.clear();
        CounterEngine::AppendConditionCopies({a, a_offset, b, b_offset, 0}, 0x1000, copies);
        return copies.size();
    };
    REQUIRE(run(first, 0x40, first, 0x50) == 1);
    CHECK(copies[0].first == first);
    CHECK(copies[0].second.srcOffset == 0x40);
    CHECK(copies[0].second.dstOffset == 0x1000);
    CHECK(copies[0].second.size == 24);
    CHECK(run(first, 0x40, first, 0x30) == 2);
    CHECK(run(first, 0x40, first, 0x58) == 2);
    REQUIRE(run(first, 0x40, second, 0x50) == 2);
    CHECK(copies[0].second.srcOffset == 0x40);
    CHECK(copies[0].second.dstOffset == 0x1000);
    CHECK(copies[0].second.size == 8);
    CHECK(copies[1].first == second);
    CHECK(copies[1].second.srcOffset == 0x50);
    CHECK(copies[1].second.dstOffset == 0x1010);
    CHECK(copies[1].second.size == 8);
}

TEST_CASE("NVN condition prefetch: a granule set forgets everything on clear", "[nvn]") {
    Vulkan::Nvn::GranuleSet set;
    REQUIRE(!set.Contains(0));
    for (u64 round = 0; round < 3; ++round) {
        for (u64 granule = 0; granule < 5000; ++granule) {
            set.Insert(granule * 512 + round);
            set.Insert(granule * 512 + round);
        }
        REQUIRE(set.Size() == 5000);
        size_t found = 0;
        size_t wrong = 0;
        for (u64 granule = 0; granule < 5000; ++granule) {
            found += set.Contains(granule * 512 + round) ? 1 : 0;
            wrong += set.Contains(granule * 512 + round + 1) ? 1 : 0;
        }
        REQUIRE(found == 5000);
        REQUIRE(wrong == 0);
        set.Clear();
        REQUIRE(set.Size() == 0);
        REQUIRE(!set.Contains(round));
    }
}
