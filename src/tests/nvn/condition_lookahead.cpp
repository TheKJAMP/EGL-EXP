// SPDX-FileCopyrightText: Copyright 2026 Eglantine Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <cstring>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "video_core/renderer_vulkan/nvn/nvn_condition_lookahead.h"

namespace {

namespace VC = VideoCommon::Nvn;
using Vulkan::Nvn::ConditionLookahead;

template <typename Payload>
size_t Put(std::vector<u64>& list, VC::Op op, const Payload& payload) {
    static_assert(sizeof(Payload) % 8 == 0);
    const VC::RecordHeader header{static_cast<u16>(op), 0,
                                  static_cast<u32>(sizeof(VC::RecordHeader) + sizeof(Payload))};
    const size_t at = list.size();
    list.resize(at + header.size / 8);
    std::memcpy(&list[at], &header, sizeof(header));
    std::memcpy(&list[at + 1], &payload, sizeof(payload));
    return list.size();
}

size_t PutEmpty(std::vector<u64>& list, VC::Op op) {
    const VC::RecordHeader header{static_cast<u16>(op), 0, sizeof(VC::RecordHeader)};
    list.push_back(0);
    std::memcpy(&list.back(), &header, sizeof(header));
    return list.size();
}

size_t PutCondition(std::vector<u64>& list, u64 address) {
    return Put(list, VC::Op::SetRenderCondition, VC::SetRenderConditionPayload{0, 1, address});
}

std::vector<std::pair<ConditionLookahead::Kind, u64>> Collect(ConditionLookahead& ahead,
                                                              size_t from) {
    std::vector<std::pair<ConditionLookahead::Kind, u64>> out;
    ahead.Walk(from, [&](const ConditionLookahead::Step& step) {
        out.emplace_back(step.kind, step.address);
        return true;
    });
    return out;
}

constexpr auto WRITE = ConditionLookahead::Kind::Write;
constexpr auto CONDITION = ConditionLookahead::Kind::Condition;

}

TEST_CASE("NVN condition look-ahead: a later look finds what a fresh one finds", "[nvn]") {
    std::vector<u64> list;
    std::vector<size_t> ends;
    for (u64 i = 0; i < 600; ++i) {
        ends.push_back(PutCondition(list, 0x1000 + i * 32));
        for (u64 k = 0; k < i % 13; ++k) {
            PutEmpty(list, VC::Op::Barrier);
        }
        if (i % 7 == 0) {
            Put(list, VC::Op::ReportCounter, VC::ReportCounterPayload{0x9000 + i * 32, 0, 0});
        }
        if (i % 11 == 0) {
            Put(list, VC::Op::UpdateUniformBuffer,
                VC::UpdateUniformBufferPayload{0x20000 + i * 64, i % 2 == 0 ? 0u : 64u});
        }
    }
    ConditionLookahead kept;
    kept.Reset(list);
    for (const size_t from : ends) {
        ConditionLookahead fresh;
        fresh.Reset(list);
        REQUIRE(Collect(kept, from) == Collect(fresh, from));
    }
    CHECK(kept.RecordsParsed() < 600 * 9);
}

TEST_CASE("NVN condition look-ahead: it ends at waits and writes too large to track", "[nvn]") {
    std::vector<u64> list;
    const size_t first = PutCondition(list, 0x1000);
    PutCondition(list, 0x2000);
    SECTION("wait") {
        PutEmpty(list, VC::Op::WaitSync);
    }
    SECTION("end") {
        PutEmpty(list, VC::Op::End);
    }
    SECTION("large clear") {
        Put(list, VC::Op::ClearBuffer, VC::ClearBufferPayload{0x8000, 257, 0, 0});
    }
    SECTION("large copy") {
        Put(list, VC::Op::CopyBufferToBuffer,
            VC::CopyBufferToBufferPayload{0x8000, 0x9000, 4096, 0, 0});
    }
    const size_t beyond = PutCondition(list, 0x3000);
    PutCondition(list, 0x4000);
    ConditionLookahead ahead;
    ahead.Reset(list);
    CHECK(Collect(ahead, first) == std::vector{std::pair{CONDITION, u64{0x2000}}});
    CHECK(Collect(ahead, first) == std::vector{std::pair{CONDITION, u64{0x2000}}});
    CHECK(Collect(ahead, beyond) == std::vector{std::pair{CONDITION, u64{0x4000}}});
}

TEST_CASE("NVN condition look-ahead: small writes are reported with their destination", "[nvn]") {
    std::vector<u64> list;
    const size_t first = PutCondition(list, 0x1000);
    Put(list, VC::Op::CopyBufferToBuffer, VC::CopyBufferToBufferPayload{0x8000, 0x9000, 256, 0, 0});
    Put(list, VC::Op::ReportValue, VC::ReportValuePayload{0xA000, 1, 0});
    PutCondition(list, 0x2000);
    ConditionLookahead ahead;
    ahead.Reset(list);
    CHECK(Collect(ahead, first) == std::vector{std::pair{WRITE, u64{0x9000}},
                                               std::pair{WRITE, u64{0xA000}},
                                               std::pair{CONDITION, u64{0x2000}}});
}

TEST_CASE("NVN condition look-ahead: the record limit counts from each start", "[nvn]") {
    std::vector<u64> list;
    const size_t first = PutCondition(list, 0x1000);
    const size_t second = PutCondition(list, 0x2000);
    for (size_t i = 0; i + 1 < ConditionLookahead::MAX_RECORDS; ++i) {
        PutEmpty(list, VC::Op::Barrier);
    }
    PutCondition(list, 0x3000);
    ConditionLookahead ahead;
    ahead.Reset(list);
    CHECK(Collect(ahead, first) == std::vector{std::pair{CONDITION, u64{0x2000}}});
    CHECK(Collect(ahead, second) == std::vector{std::pair{CONDITION, u64{0x3000}}});
    CHECK(Collect(ahead, first) == std::vector{std::pair{CONDITION, u64{0x2000}}});
}

TEST_CASE("NVN condition look-ahead: a visitor can stop and a new list starts over", "[nvn]") {
    std::vector<u64> list;
    const size_t first = PutCondition(list, 0x1000);
    PutCondition(list, 0x2000);
    PutCondition(list, 0x3000);
    ConditionLookahead ahead;
    ahead.Reset(list);
    u32 seen = 0;
    ahead.Walk(first, [&](const ConditionLookahead::Step&) {
        ++seen;
        return false;
    });
    CHECK(seen == 1);
    std::vector<u64> other;
    const size_t other_first = PutCondition(other, 0x5000);
    PutCondition(other, 0x6000);
    ahead.Reset(other);
    CHECK(Collect(ahead, other_first) == std::vector{std::pair{CONDITION, u64{0x6000}}});
}

TEST_CASE("NVN condition look-ahead: a malformed record ends it", "[nvn]") {
    std::vector<u64> list;
    const size_t first = PutCondition(list, 0x1000);
    PutCondition(list, 0x2000);
    PutCondition(list, 0x3000);
    list.pop_back();
    ConditionLookahead ahead;
    ahead.Reset(list);
    CHECK(Collect(ahead, first) == std::vector{std::pair{CONDITION, u64{0x2000}}});
}
