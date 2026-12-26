// SPDX-FileCopyrightText: Copyright (c) 2026 jhaizhou (d2r_gfx)
// SPDX-FileCopyrightText: Copyright (c) 2026 MacNativeGames contributors
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later AND MIT

#include <algorithm>
#include <array>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <set>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "tests/nvn/hle_rig.h"
#include "video_core/nvn/record.h"
#include "video_core/nvn/sink.h"
#include "video_core/nvn/uniform_snapshot.h"
#include "video_core/renderer_vulkan/nvn/nvn_uniform_snapshot.h"

namespace {

using namespace VideoCommon::Nvn;
using NvnHleTest::Arg;
using NvnHleTest::Rig;

Arg I(u64 value) {
    return Rig::I(value);
}

constexpr u64 STAGE_VERTEX = 0;
constexpr u64 CPU_NO_ACCESS = 0x1;
constexpr u64 UBO = Rig::STORAGE + 0x20000;
constexpr u64 FAR_UBO = Rig::STORAGE + 0x30000;
constexpr u64 GPU_ONLY = Rig::STORAGE + 0x80000;

struct SnapshotRig {
    static constexpr u64 POOL = Rig::Obj(0);
    static constexpr u64 QUEUE = Rig::Obj(1);
    static constexpr u64 CMD = Rig::Obj(2);
    static constexpr u64 GPU_POOL = Rig::Obj(3);

    explicit SnapshotRig(bool enabled, bool set_mode = true) {
        if (set_mode) {
            rig.recorder.SetUniformSnapshot(enabled ? UniformSnapshotMode::Strict
                                                    : UniformSnapshotMode::Off);
        }
        REQUIRE(rig.recorder.MemoryPoolInitialize(POOL, Rig::STORAGE, 0x80000, 0));
        REQUIRE(rig.recorder.MemoryPoolInitialize(GPU_POOL, GPU_ONLY, 0x80000, CPU_NO_ACCESS));
        REQUIRE(rig.recorder.QueueInitialize(QUEUE));
        REQUIRE(rig.recorder.CommandBufferInitialize(CMD));
        rig.recorder.AddCommandMemory(CMD, POOL, 0, 0x10000);
        rig.recorder.BeginRecording(CMD);
    }

    void Bind(u64 slot, u64 address, u64 size) {
        rig.Call("nvnCommandBufferBindUniformBuffer",
                 {I(CMD), I(STAGE_VERTEX), I(slot), I(address), I(size)});
    }

    const Submission& Submit() {
        const u64 handle = rig.recorder.EndRecording(CMD);
        REQUIRE(rig.recorder.QueueSubmitCommands(QUEUE, std::array{handle}) != 0);
        return rig.sink.submissions.back();
    }

    void Fill(u64 address, size_t size, u8 seed) {
        std::vector<u8> bytes(size);
        for (size_t i = 0; i < size; ++i) {
            bytes[i] = static_cast<u8>(seed + i * 7);
        }
        REQUIRE(rig.memory.Write(address, bytes.data(), bytes.size()));
    }

    Rig rig;
};

}

TEST_CASE("nvn uniform snapshot: the bytes of the submit call, merged per pool", "[nvn]") {
    SnapshotRig f{true};
    f.Fill(UBO, 0x400, 1);
    f.Fill(FAR_UBO, 0x100, 2);
    f.Bind(0, UBO, 0x100);
    f.Bind(1, UBO + 0x100, 0x80);
    f.Bind(2, UBO + 0x300, 0x100);
    f.Bind(3, FAR_UBO, 0x100);
    f.Bind(4, GPU_ONLY, 0x100);
    f.Bind(5, UBO + 0x40, 0x40);

    const Submission& submission = f.Submit();
    f.Fill(UBO, 0x400, 100);
    f.Fill(FAR_UBO, 0x100, 200);

    REQUIRE(submission.uniform_snapshot != nullptr);
    const UniformSnapshot& snapshot = *submission.uniform_snapshot;
    REQUIRE(snapshot.ranges.size() == 2);
    CHECK(snapshot.ranges[0].begin == UBO);
    CHECK(snapshot.ranges[0].end == UBO + 0x400);
    CHECK(snapshot.ranges[1].begin == FAR_UBO);
    CHECK(snapshot.ranges[1].end == FAR_UBO + 0x100);
    REQUIRE(snapshot.bytes.size() == 0x500);
    REQUIRE(snapshot.ranges[0].offset <= snapshot.bytes.size() - 0x400);
    REQUIRE(snapshot.ranges[1].offset <= snapshot.bytes.size() - 0x100);
    for (size_t i = 0; i < 0x400; ++i) {
        CHECK(snapshot.bytes[snapshot.ranges[0].offset + i] == static_cast<u8>(1 + i * 7));
    }
    for (size_t i = 0; i < 0x100; ++i) {
        CHECK(snapshot.bytes[snapshot.ranges[1].offset + i] == static_cast<u8>(2 + i * 7));
    }
}

TEST_CASE("nvn uniform snapshot: nested lists collect direct and deferred ranges on each submit",
          "[nvn][nvn-uniform]") {
    for (bool batch : {false, true}) {
        CAPTURE(batch);
        SnapshotRig f{true};
        auto& recorder = f.rig.recorder;
        recorder.SetCommandListBatching(batch);
        constexpr u64 cmd = SnapshotRig::CMD;
        f.Fill(UBO, 0x200, 1);
        f.Bind(0, UBO, 0x100);
        f.Bind(1, UBO + 0x100, 0x100);
        const u64 child = recorder.EndRecording(cmd);

        recorder.BeginRecording(cmd);
        recorder.CallCommands(cmd, std::array{child});
        recorder.BindUniformBuffers(cmd, 0, 2, 1, Rig::SCRATCH, true);
        recorder.CallCommands(cmd, std::array{child});
        const u64 parent = recorder.EndRecording(cmd);
        for (u64 address : {FAR_UBO, FAR_UBO + 0x2000}) {
            const u8 value = address == FAR_UBO ? 56 : 84;
            f.rig.memory.Put(Rig::SCRATCH, BufferRange{address, 16});
            f.Fill(address, 0x100, value);
            REQUIRE(recorder.QueueSubmitCommands(SnapshotRig::QUEUE, std::array{parent}) != 0);
            const auto& snapshot = f.rig.sink.submissions.back().uniform_snapshot;
            REQUIRE(snapshot);
            REQUIRE(snapshot->ranges.size() == 2);
            CHECK(snapshot->ranges[0].begin == UBO);
            CHECK(snapshot->ranges[0].end == UBO + 0x200);
            CHECK(snapshot->ranges[1].begin == address);
            CHECK(snapshot->ranges[1].end == address + 0x100);
            REQUIRE(snapshot->bytes.size() == 0x300);
            CHECK(snapshot->bytes[0] == 1);
            CHECK(snapshot->bytes[0x200] == value);
        }

        recorder.BeginRecording(cmd);
        f.Bind(0, UBO, 0x100);
        recorder.BeginRecording(cmd);
        CHECK(f.Submit().uniform_snapshot == nullptr);
    }
}

TEST_CASE("nvn uniform snapshot: off by default, and nothing to copy", "[nvn]") {
    SECTION("switch off") {
        SnapshotRig f{false, false};
        f.Bind(0, UBO, 0x100);
        CHECK(f.Submit().uniform_snapshot == nullptr);
    }
    SECTION("only bindings outside CPU-accessible pools") {
        SnapshotRig f{true};
        f.Bind(0, GPU_ONLY, 0x100);
        f.Bind(1, 0, 0x100);
        CHECK(f.Submit().uniform_snapshot == nullptr);
    }
}

namespace {

class TrackingMemory final : public GuestMemory {
public:
    static constexpr u64 BASE = 0x8000'0000;
    TrackingMemory() : bytes(0x100000) {}

    bool Read(u64 va, void* dst, size_t size) override {
        if (va < BASE || va + size > BASE + bytes.size()) {
            return false;
        }
        std::memcpy(dst, bytes.data() + (va - BASE), size);
        return true;
    }
    bool Write(u64 va, const void* src, size_t size) override {
        if (va < BASE || va + size > BASE + bytes.size()) {
            return false;
        }
        std::memcpy(bytes.data() + (va - BASE), src, size);
        for (u64 page = va >> 12; page <= (va + size - 1) >> 12; ++page) {
            if (armed.contains(page) && dirty.insert(page).second) {
                write_epoch->fetch_add(1, std::memory_order_release);
            }
        }
        return true;
    }
    u8* Pointer(u64 va) override {
        return va >= BASE && va < BASE + bytes.size() ? bytes.data() + (va - BASE) : nullptr;
    }
    u64 Track(u64, u64) override {
        return 1;
    }
    void Arm(u64, u64 va, u64 size) override {
        ++arm_calls;
        for (u64 page = va >> 12; page < (va + size) >> 12; ++page) {
            armed.insert(page);
            if (dirty.erase(page) != 0 && write_epoch) {
            }
        }
    }
    void TakeWritten(u64, u64 va, u64 size, std::vector<std::pair<u64, u64>>& runs) override {
        ++take_calls;
        for (u64 page = va >> 12; page < (va + size) >> 12; ++page) {
            if (dirty.erase(page) != 0) {
                runs.emplace_back(page << 12, (page + 1) << 12);
            }
        }
    }
    void PeekWritten(u64 id, u64 va, u64 size, std::vector<std::pair<u64, u64>>& runs) override {
        if (!use_peek_and_epoch) {
            TakeWritten(id, va, size, runs);
            return;
        }
        ++peek_calls;
        for (u64 page = va >> 12; page < (va + size) >> 12; ++page) {
            if (dirty.contains(page)) {
                runs.emplace_back(page << 12, (page + 1) << 12);
            }
        }
    }
    bool SupportsDisarmWritten() const override {
        return can_disarm;
    }
    void DisarmWritten(u64 id, u64 va, u64 size, std::vector<std::pair<u64, u64>>& runs) override {
        const size_t first = runs.size();
        TakeWritten(id, va, size, runs);
        for (size_t i = first; i < runs.size(); ++i) {
            for (u64 page = runs[i].first >> 12; page < runs[i].second >> 12; ++page) {
                armed.erase(page);
            }
        }
    }
    std::shared_ptr<const std::atomic<u64>> WriteEpoch(u64) override {
        return use_peek_and_epoch ? write_epoch : nullptr;
    }

    void Fill(u64 va, size_t size, u8 value) {
        const std::vector<u8> data(size, value);
        REQUIRE(Write(va, data.data(), size));
    }

    bool use_peek_and_epoch{};
    bool can_disarm{};
    size_t arm_calls{};
    size_t take_calls{};
    size_t peek_calls{};
    std::shared_ptr<std::atomic<u64>> write_epoch{std::make_shared<std::atomic<u64>>(0)};

private:
    std::vector<u8> bytes;
    std::set<u64> armed;
    std::set<u64> dirty;
};

std::vector<std::vector<u64>> BindList(std::initializer_list<BufferRange> ranges) {
    const u32 count = static_cast<u32>(ranges.size());
    const u32 size = static_cast<u32>(sizeof(RecordHeader) + sizeof(BindBuffersPayload) +
                                      sizeof(BufferRange) * count);
    std::vector<u64> words(size / 8 + 1, 0);
    const RecordHeader header{static_cast<u16>(Op::BindUniformBuffers), 0, size};
    std::memcpy(words.data(), &header, sizeof(header));
    const BindBuffersPayload payload{0, 0, count, 0, 0};
    std::memcpy(words.data() + 1, &payload, sizeof(payload));
    std::memcpy(words.data() + 1 + sizeof(payload) / 8, ranges.begin(),
                sizeof(BufferRange) * count);
    words.back() = u64{8} << 32;
    return {words};
}

}

TEST_CASE("nvn uniform snapshot: sorted bindings can end on either side of GPU writes", "[nvn]") {
    UniformSnapshotShared shared;
    shared.Reset(UniformSnapshotMode::Strict);
    shared.NoteGpuWrite(0x2400, 0x2420);
    shared.NoteGpuWrite(0x6000, 0x8000);
    shared.NoteGpuWrite(0xb200, 0xb210);

    std::vector<UniformBindingRange> ranges{
        {0x1000, 0x2010, 0}, {0x1100, 0x2000, 1}, {0x2000, 0x2010, 2},
        {0x2ff0, 0x3100, 3}, {0x3000, 0x9000, 4}, {0x3000, 0x6000, 5},
        {0x8000, 0xb000, 6}, {0xaf00, 0xb001, 7}, {0xbf00, 0xc000, 8},
        {0xc000, 0xd000, 9},
    };
    CHECK(shared.ExcludeGpuWritten(ranges) == 6);
    REQUIRE(ranges.size() == 4);
    CHECK(ranges[0].pool_begin == 1);
    CHECK(ranges[1].pool_begin == 5);
    CHECK(ranges[2].pool_begin == 6);
    CHECK(ranges[3].pool_begin == 9);
}


TEST_CASE("nvn uniform snapshot: duplicate bindings keep distinct lengths and live counts", "[nvn]") {
    constexpr u64 B = TrackingMemory::BASE;
    TrackingMemory memory;
    UniformSnapshotPools pools{{B, UniformSnapshotPool{B + 0x100000}}};
    UniformSnapshotCpuPages cpu;
    UniformSnapshotShared shared;
    shared.Reset(UniformSnapshotMode::Strict);
    UniformSnapshotScratch scratch;
    UniformSnapshotTotals totals;
    const auto lists = BindList({{B + 0x1000, 0x100}, {B + 0x5000, 0x100}, {B + 0x9000, 0x100},
                                 {B + 0x5000, 0x100}, {B + 0x5000, 0x100}, {B + 0x9000, 0x100},
                                 {B + 0x1000, 0x100}, {B + 0x1000, 0x1100}});
    const auto capture = [&] {
        return CaptureUniformSnapshot(lists, pools, cpu, shared, memory, 0, scratch, totals);
    };
    CHECK(capture() == nullptr);
    CHECK(totals.not_cpu == 8);
    memory.Fill(B + 0x1000, 0x100, 0x11);
    memory.Fill(B + 0x5000, 0x100, 0x22);
    shared.NoteGpuWrite(B + 0x5080, B + 0x5090);
    totals = {};
    const auto snapshot = capture();
    REQUIRE(snapshot != nullptr);
    REQUIRE(snapshot->ranges.size() == 1);
    CHECK(snapshot->ranges[0].begin == B + 0x1000);
    CHECK(snapshot->ranges[0].end == B + 0x1100);
    CHECK(totals.bindings == 8);
    CHECK(totals.not_cpu == 3);
    CHECK(totals.gpu_written == 3);
}

TEST_CASE("nvn uniform snapshot: stale binding slots cannot cross submissions", "[nvn]") {
    constexpr u64 base = TrackingMemory::BASE;
    UniformSnapshotScratch scratch;
    UniformSnapshotTotals totals;
    const auto collect = [&](std::initializer_list<BufferRange> bindings) {
        const auto list = BindList(bindings);
        UniformBindingCollector collector{scratch, totals};
        collector.Add(reinterpret_cast<const RecordHeader*>(list.front().data()));
    };
    collect({{base + 0x2000, 256}, {base + 0x3000, 256}, {base, 256}});
    REQUIRE(scratch.ranges.size() == 3);
    collect({{base + 0x1000, 256}, {base, 256}, {base + 0x2000, 256}, {base, 256}});
    REQUIRE(scratch.ranges.size() == 3);
    CHECK(scratch.ranges[0].begin == base + 0x1000);
    CHECK(scratch.ranges[1].begin == base);
    CHECK(scratch.ranges[1].bindings == 2);
    CHECK(scratch.ranges[2].begin == base + 0x2000);
    CHECK(totals.bindings == 7);
}

TEST_CASE("nvn uniform snapshot: reuse a written prefix across shorter bindings and recycled copies",
          "[nvn]") {
    constexpr u64 B = TrackingMemory::BASE;
    TrackingMemory memory;
    UniformSnapshotPools pools{{B, UniformSnapshotPool{B + 0x10000}}};
    UniformSnapshotCpuPages cpu;
    UniformSnapshotShared shared;
    shared.Reset(UniformSnapshotMode::Strict);
    UniformSnapshotScratch scratch;
    UniformSnapshotTotals totals;

    std::vector<std::vector<u64>> lists;
    for (u64 i = 8; i > 0; --i) {
        const u64 base = B + (i - 1) * 0x2000;
        lists.push_back(BindList({{base, 0x1100}, {base, 0x100}, {base + 0x100, 0x100},
                                  {base + 0x200, 0x100}, {base + 0x1000, 0x100}}).front());
    }
    const auto capture = [&] {
        totals = {};
        return CaptureUniformSnapshot(lists, pools, cpu, shared, memory, 0, scratch, totals);
    };
    CHECK(capture() == nullptr);
    for (u8 value : {0x33, 0x55}) {
        for (u64 i = 0; i < 8; ++i) {
            memory.Fill(B + i * 0x2000, 0x300, value);
        }
        const auto snapshot = capture();
        REQUIRE(snapshot);
        CHECK(totals.not_cpu == 16);
        REQUIRE(snapshot->ranges.size() == 8);
        REQUIRE(snapshot->bytes.size() == 8 * 0x300);
        for (u64 i = 0; i < 8; ++i) {
            CHECK(snapshot->ranges[i].begin == B + i * 0x2000);
            CHECK(snapshot->ranges[i].end == B + i * 0x2000 + 0x300);
            CHECK(snapshot->ranges[i].offset == i * 0x300);
        }
        CHECK(std::ranges::all_of(snapshot->bytes, [value](u8 byte) { return byte == value; }));
    }
}

TEST_CASE("nvn uniform snapshot: only pages the CPU wrote lately and the GPU never", "[nvn]") {
    constexpr u64 B = TrackingMemory::BASE;
    TrackingMemory memory;
    UniformSnapshotPools pools{{B, UniformSnapshotPool{B + 0x100000}}};
    UniformSnapshotCpuPages cpu;
    UniformSnapshotShared shared;
    shared.Reset(UniformSnapshotMode::Strict);
    UniformSnapshotScratch scratch;
    UniformSnapshotTotals totals;
    const auto lists = BindList({{B + 0x1000, 0x100}, {B + 0x5000, 0x100}, {B + 0x9000, 0x100}});
    const auto capture = [&] {
        return CaptureUniformSnapshot(lists, pools, cpu, shared, memory, 0, scratch, totals);
    };

    CHECK(capture() == nullptr);
    CHECK(totals.not_cpu == 3);

    memory.Fill(B + 0x1000, 0x100, 0x11);
    memory.Fill(B + 0x5000, 0x100, 0x22);
    shared.NoteGpuWrite(B + 0x5080, B + 0x5090);
    totals = {};
    auto snapshot = capture();
    REQUIRE(snapshot != nullptr);
    REQUIRE(snapshot->ranges.size() == 1);
    CHECK(snapshot->ranges[0].begin == B + 0x1000);
    CHECK(snapshot->bytes[0] == 0x11);
    CHECK(totals.not_cpu == 1);
    CHECK(totals.gpu_written == 1);

    SECTION("a write stays recent for this frame and the next") {
        ++cpu.presents;
        CHECK(capture() != nullptr);
        ++cpu.presents;
        CHECK(capture() == nullptr);
        memory.Fill(B + 0x1000, 0x10, 0x33);
        snapshot = capture();
        REQUIRE(snapshot != nullptr);
        CHECK(snapshot->bytes[0] == 0x33);
    }
    SECTION("the history of a finalized pool goes with it") {
        shared.Forget(B, B + 0x100000);
        CHECK(shared.Runs() == 0);
    }
}

TEST_CASE("nvn uniform snapshot: PeekWritten avoids intra-frame re-arm and rearms once per present",
          "[nvn]") {
    constexpr u64 B = TrackingMemory::BASE;
    TrackingMemory memory;
    memory.use_peek_and_epoch = true;
    UniformSnapshotPools pools{{B, UniformSnapshotPool{B + 0x100000}}};
    UniformSnapshotCpuPages cpu;
    UniformSnapshotShared shared;
    shared.Reset(UniformSnapshotMode::Strict);
    UniformSnapshotScratch scratch;
    UniformSnapshotTotals totals;
    const auto lists = BindList({{B + 0x1000, 0x100}, {B + 0x5000, 0x100}});
    const auto capture = [&] {
        return CaptureUniformSnapshot(lists, pools, cpu, shared, memory, 0, scratch, totals);
    };

    CHECK(capture() == nullptr);
    CHECK(memory.take_calls == 0);
    CHECK(memory.peek_calls == 0);

    memory.Fill(B + 0x1000, 0x100, 0x42);
    auto snap1 = capture();
    REQUIRE(snap1 != nullptr);
    CHECK(memory.take_calls == 0);
    const size_t peeks_after_first = memory.peek_calls;
    CHECK(peeks_after_first == 2);

    memory.Fill(B + 0x1000, 0x100, 0x43);
    auto snap2 = capture();
    REQUIRE(snap2 != nullptr);
    CHECK(snap2->bytes[0] == 0x43);
    CHECK(memory.take_calls == 0);
    CHECK(memory.peek_calls == 2);

    memory.Fill(B + 0x5000, 0x100, 0x77);
    REQUIRE(capture() != nullptr);
    const size_t peeks_both_stamped = memory.peek_calls;
    REQUIRE(capture() != nullptr);
    CHECK(memory.peek_calls == peeks_both_stamped);
    CHECK(memory.take_calls == 0);

    RearmUniformSnapshotPools(pools, cpu, memory, scratch.runs, cpu.presents + 1);
    ++cpu.presents;
    cpu.last_rearm_presents = cpu.presents;
    CHECK(memory.take_calls == 1);
    CHECK(capture() != nullptr);
    RearmUniformSnapshotPools(pools, cpu, memory, scratch.runs, cpu.presents + 1);
    ++cpu.presents;
    cpu.last_rearm_presents = cpu.presents;
    CHECK(capture() == nullptr);
}

TEST_CASE("nvn uniform snapshot: pages rewritten every few frames stay writable between probes",
          "[nvn]") {
    constexpr u64 B = TrackingMemory::BASE;
    const u64 interval = GENERATE(u64{1}, u64{2}, u64{3});
    CAPTURE(interval);
    TrackingMemory memory;
    memory.use_peek_and_epoch = true;
    memory.can_disarm = true;
    UniformSnapshotPools pools{{B, UniformSnapshotPool{B + 0x100000}}};
    UniformSnapshotCpuPages cpu;
    UniformSnapshotShared shared;
    shared.Reset(UniformSnapshotMode::Strict);
    UniformSnapshotScratch scratch;
    UniformSnapshotTotals totals;
    const auto lists = BindList({{B + 0x1000, 0x100}});
    const auto capture = [&] {
        return CaptureUniformSnapshot(lists, pools, cpu, shared, memory, 0, scratch, totals);
    };
    const auto present = [&] {
        RearmUniformSnapshotPools(pools, cpu, memory, scratch.runs, cpu.presents + 1);
        ++cpu.presents;
        cpu.last_rearm_presents = cpu.presents;
    };

    CHECK(capture() == nullptr);
    for (u64 frame = 0; frame < 300; ++frame) {
        if (frame % interval == 0) {
            const u8 value = static_cast<u8>(frame / interval + 1);
            memory.Fill(B + 0x1000, 0x100, value);
            const auto snapshot = capture();
            REQUIRE(snapshot != nullptr);
            REQUIRE(snapshot->bytes[0] == value);
        }
        present();
    }
    CHECK(memory.write_epoch->load() < 16);

    for (u64 frame = 0; frame < UNIFORM_SNAPSHOT_PROBE_SLOTS + 2; ++frame) {
        present();
    }
    CHECK(capture() == nullptr);
    memory.Fill(B + 0x1000, 0x100, 0xee);
    const auto again = capture();
    REQUIRE(again != nullptr);
    CHECK(again->bytes[0] == 0xee);
}

TEST_CASE("nvn uniform snapshot: the write log stays bounded without snapshots", "[nvn]") {
    constexpr u64 WRITES_PER_SUBMISSION = 64;
    constexpr u64 IN_FLIGHT = 3;
    constexpr u64 SUBMISSIONS = 2000;
    Vulkan::Nvn::UniformSnapshotTracker tracker;
    tracker.Arrive(1, 0);
    tracker.Leave(1, 0);
    size_t most = 0;
    for (u64 seq = 2; seq < SUBMISSIONS; ++seq) {
        tracker.NoteCompleted(seq > IN_FLIGHT ? seq - IN_FLIGHT : 0);
        for (u64 i = 0; i < WRITES_PER_SUBMISSION; ++i) {
            tracker.NoteWrite(UBO + i * 0x2000, UBO + i * 0x2000 + 0x100, seq);
        }
        most = (std::max)(most, tracker.TrackedWrites());
    }
    CHECK(most <= 4096);
}

TEST_CASE("nvn uniform snapshot: a waiting snapshot keeps the writes it may need", "[nvn]") {
    constexpr u64 WRITES = 5000;
    auto snapshot = std::make_shared<UniformSnapshot>();
    snapshot->ranges.push_back({UBO, UBO + 0x100, 0});
    snapshot->bytes.resize(0x100);
    snapshot->completed_seq = 1;
    Vulkan::Nvn::UniformSnapshotTracker tracker;
    tracker.Arrive(2, 1);
    tracker.Arrive(4, 1);
    tracker.Leave(2, 1);
    tracker.NoteWrite(UBO, UBO + 0x100, 3);
    tracker.NoteCompleted(100);
    for (u64 i = 0; i < WRITES; ++i) {
        tracker.NoteWrite(FAR_UBO + i * 0x2000, FAR_UBO + i * 0x2000 + 0x100, 5);
    }
    Vulkan::Nvn::UniformSnapshotView view;
    view.Reset(snapshot.get(), 4);
    tracker.Activate(view);
    CHECK(view.Find(UBO, 0x100) == Vulkan::Nvn::UniformSnapshotView::npos);
    tracker.Deactivate(view);
    tracker.Leave(4, 1);
}

TEST_CASE("nvn uniform snapshot: a page forgotten after a GPU write is noted again", "[nvn]") {
    auto& shared = SharedUniformSnapshot();
    const UniformSnapshotMode mode = shared.Mode();
    shared.Reset(UniformSnapshotMode::Strict);
    Vulkan::Nvn::UniformSnapshotTracker tracker;
    tracker.Arrive(1, 0);
    tracker.NoteWrite(UBO, UBO + 0x10, 1);
    tracker.NoteWrite(UBO + 0x20, UBO + 0x30, 1);
    CHECK(shared.Runs() == 1);
    shared.Forget(UBO, UBO + 0x1000);
    CHECK(shared.Runs() == 0);
    tracker.NoteWrite(UBO + 0x20, UBO + 0x30, 2);
    CHECK(shared.Runs() == 1);
    tracker.Leave(1, 0);
    shared.Reset(mode);
}
