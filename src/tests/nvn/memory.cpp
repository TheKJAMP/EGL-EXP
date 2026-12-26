// SPDX-FileCopyrightText: Copyright 2026 Vortex727 (FUKKO)
// SPDX-License-Identifier: GPL-3.0-or-later


#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "common/cityhash.h"
#include "common/diag_image.h"
#include "common/game_presets.h"
#include "common/literals.h"
#include "common/scope_exit.h"
#include "common/settings.h"
#include "video_core/nvn/guest_layouts.h"
#include "video_core/nvn/guest_memory.h"
#include "video_core/nvn/nvn_types.h"
#include "video_core/nvn/record.h"
#include "video_core/nvn/sink.h"
#include "video_core/renderer_vulkan/nvn/nvn_context.h"
#include "video_core/renderer_vulkan/nvn/nvn_draw_resources.h"
#include "video_core/renderer_vulkan/nvn/nvn_format.h"
#include "video_core/renderer_vulkan/nvn/nvn_impl.h"
#include "video_core/renderer_vulkan/nvn/nvn_pool_mirror.h"
#include "video_core/renderer_vulkan/nvn/nvn_sparse.h"
#include "video_core/renderer_vulkan/nvn/nvn_storage_pressure.h"
#include "video_core/renderer_vulkan/nvn/nvn_texture_layout.h"
#include "video_core/renderer_vulkan/nvn/nvn_upload.h"
#include "video_core/renderer_vulkan/present/util.h"
#include "video_core/renderer_vulkan/vk_present_manager.h"
#include "video_core/surface.h"
#include "video_core/textures/decoders.h"
#include "video_core/vulkan_common/vma.h"
#include "video_core/vulkan_common/vulkan_device.h"
#include "video_core/vulkan_common/vulkan_instance.h"
#include "video_core/vulkan_common/vulkan_library.h"
#include "video_core/vulkan_common/vulkan_memory_budget.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"
#include "tests/nvn/vulkan_fixture.h"

namespace {

namespace VC = VideoCommon::Nvn;
namespace Nvn = Vulkan::Nvn;
using namespace Common::Literals;
using namespace std::chrono_literals;
using NvnTest::HeadlessVulkan;
using NvnTest::MakeHeadlessVulkan;
using VideoCore::Surface::PixelFormat;

constexpr u32 NVN_FORMAT_RGBA8 = 0x25;
constexpr u32 NVN_FORMAT_R32UI = 0x0B;
constexpr u32 NVN_FORMAT_ASTC_4X4 = 0x79;
constexpr u32 NVN_FORMAT_BC1 = 0x42;
constexpr u32 NVN_FORMAT_D24S8 = 0x35;
constexpr u32 POOL_CPU_CACHED = 4;
constexpr u32 POOL_VIRTUAL = 0x200;
constexpr u32 POOL_CPU_NO_ACCESS = 1;

TEST_CASE("NVN parallel upload completes every layer exactly once before returning", "[nvn]") {
    for (const size_t count : {0u, 1u, 2u, 4u, 68u, 101u, 4139u}) {
        std::vector<std::atomic<u32>> visits(count);
        Nvn::RunParallel(count, [&](size_t layer) {
            visits.at(layer).fetch_add(1, std::memory_order_relaxed);
        });
        CHECK(std::ranges::all_of(visits, [](const auto& n) { return n.load() == 1; }));
    }
}

TEST_CASE("NVN background tasks run every slice once and finish before their owner", "[nvn]") {
    for (const size_t count : {0u, 1u, 3u, 257u}) {
        std::vector<std::atomic<u32>> visits(count);
        const auto visit = [&](size_t i) { visits.at(i).fetch_add(1, std::memory_order_relaxed); };
        {
            Nvn::ParallelTask first{count, visit};
            Nvn::ParallelTask moved{std::move(first)};
            Nvn::ParallelTask second{count, visit};
            Nvn::RunParallel(count, visit);
            second.Wait();
            second.Wait();
        }
        CHECK(std::ranges::all_of(visits, [](const auto& n) { return n.load() == 3; }));
    }
}

TEST_CASE("NVN physical writes find every sparse alias and clip to the written bytes",
          "[nvn][nvn-storage-pressure]") {
    Nvn::SparseWriteRanges ranges;
    struct Mapping {
        u64 offset, size, address;
    };
    std::vector<Mapping> all;
    const auto add = [&](u64 offset, u64 size, u64 address) {
        all.push_back({offset, size, address});
        ranges.Add(offset, size, address);
    };
    add(64, 192, 0);
    add(128, 8, 800);
    add(64, 4, 1024);
    const auto compare = [&](u64 begin, u64 end) {
        std::vector<std::pair<u64, u64>> expected, actual;
        for (const auto& [offset, size, address] : all) {
            const u64 low = (std::max)(offset, begin);
            const u64 high = (std::min)(offset + size, end);
            if (low < high) {
                expected.emplace_back(address + low - offset, address + high - offset);
            }
        }
        ranges.ForEachOverlap(begin, end, [&](u64 low, u64 high) {
            actual.emplace_back(low, high);
        });
        std::ranges::sort(actual);
        std::ranges::sort(expected);
        REQUIRE(actual == expected);
    };
    compare(0, 64);
    compare(135, 137);
    compare(136, 257);
    compare(256, 257);
    compare(127, 127);
    for (u64 i = 0; i < 512; ++i) {
        add(((i * 73) % 512) * 8, i % 65, 2048 + i * 128);
    }
    for (u64 i = 0; i < 4200; i += 7) {
        compare(i, i + (i % 200));
    }
}

TEST_CASE("NVN storage overlap search preserves crossing spans and bounds sparse offsets",
          "[nvn][nvn-storage-pressure]") {
    using Index = Nvn::Context::Impl::PoolIndex;
    constexpr u64 PAGE = Index::PAGE_SIZE;
    constexpr u64 LIMIT = PAGE * Index::MAX_PAGES;
    Index index;
    std::array<Nvn::Storage, 8> storage;
    size_t count = 0;
    const auto add = [&](u64 begin, u64 size) {
        auto& s = storage[count++];
        s.pool_offset = begin;
        s.layout.size = size;
        index.Insert(s);
    };
    add(7, 3 * PAGE - 7);
    add(PAGE - 4, 5);
    add(PAGE - 4, PAGE + 5);
    add(3 * PAGE, 2);
    CHECK(index.ScanFrom(PAGE) <= 7);
    CHECK(index.ScanFrom(3 * PAGE) == 3 * PAGE);
    CHECK(index.ScanFrom(12 * PAGE + 1) >= 12 * PAGE);

    add(5 * PAGE + 1, 7 * PAGE);
    add(6 * PAGE, PAGE);
    add(LIMIT - PAGE / 2, 3 * PAGE);
    add(4 * LIMIT + 3, 5 * PAGE);
    const auto check_all = [&] {
        for (const auto& [offset, s] : index.spans) {
            const u64 last = offset + s->layout.size - 1;
            for (u64 begin : {offset, last, offset + (last - offset) / 2}) {
                CHECK(index.ScanFrom(begin) <= offset);
            }
        }
    };
    check_all();
    index.spans.erase(7);
    check_all();
    CHECK(index.ScanFrom(PAGE) <= PAGE - 4);
    CHECK(index.ScanFrom(LIMIT) <= LIMIT - PAGE / 2);
    CHECK(index.lookback.size() <= Index::MAX_PAGES);
}

TEST_CASE("NVN image lookup excludes dormant layouts and keeps equal-offset aliases",
          "[nvn][nvn-storage-pressure]") {
    using Index = Nvn::Context::Impl::PoolIndex;
    Index index;
    std::vector<Nvn::Storage> layouts(2048);
    for (size_t i = 0; i < layouts.size(); ++i) {
        auto& s = layouts[i];
        s.pool_offset = (i / 4) * 4096;
        s.layout.size = 8192 + i;
        index.Insert(s);
        if (i % 8 < 2) {
            index.AddImage(s);
        }
    }
    REQUIRE(index.images.size() == 512);
    for (size_t i = 0; i < layouts.size(); i += 8) {
        index.RemoveImage(layouts[i]);
    }
    CHECK(index.spans.size() == layouts.size());
    REQUIRE(index.images.size() == 256);
    for (size_t i = 1; i < layouts.size(); i += 8) {
        const auto& s = layouts[i];
        const u64 offset = s.pool_offset + s.layout.size - 1;
        const auto from = index.images.lower_bound(index.ScanFrom(offset));
        const auto to = index.images.upper_bound(offset);
        CHECK(std::any_of(from, to, [&](const auto& pair) { return pair.second == &s; }));
        index.AddImage(layouts[i - 1]);
    }
    CHECK(index.images.size() == 512);
}

TEST_CASE("NVN storage trim separates allocator slack from hard device pressure",
          "[nvn][nvn-storage-pressure]") {
    using Nvn::MeasureStoragePressure;
    constexpr u64 budget = 10'000;
    CHECK(MeasureStoragePressure(0, 9'000, 1'000).excess == 0);
    CHECK_FALSE(MeasureStoragePressure(0, 9'000, 1'000).hard);
    CHECK(MeasureStoragePressure(budget, 8'600, 0).excess == 100);
    CHECK(MeasureStoragePressure(budget, 8'600, 500).excess == 0);
    CHECK(MeasureStoragePressure(budget, 9'500, 2'050).excess == 375);
    const auto hard = MeasureStoragePressure(budget, 10'001, 2'050);
    CHECK(hard.hard);
    CHECK(hard.excess == 1'501);
}

TEST_CASE("NVN storage trim bounds the working set without flushing it on hard pressure",
          "[nvn][nvn-storage-pressure]") {
    using Nvn::PlanStorageTrim;
    const auto plan = [](u64 cache, u64 used) {
        return PlanStorageTrim(cache, 4096_MiB, 10_GiB,
                               Nvn::MeasureStoragePressure(10_GiB, used, 0));
    };
    u64 previous_target = 4000_MiB;
    for (u64 used = 8704_MiB; used <= 13_GiB; used += 16_MiB) {
        const auto step = plan(4000_MiB, used);
        REQUIRE(step.target <= previous_target);
        REQUIRE(step.target >= 2560_MiB);
        if (used > 8720_MiB) {
            CHECK(previous_target - step.target <= 16_MiB);
        }
        previous_target = step.target;
    }
    const auto hard = plan(3000_MiB, 13_GiB);
    CHECK(hard.target == 2560_MiB);
    CHECK(hard.working_set_target == 2880_MiB);
    CHECK(hard.GuestImageTarget(6, true, false) > 3000_MiB);
    CHECK(hard.GuestImageTarget(30, true, false) == hard.working_set_target);
    CHECK(hard.GuestImageTarget(90, true, false) == hard.target);
    CHECK(hard.GuestImageTarget(90, false, false) == hard.working_set_target);
    CHECK(hard.GuestImageTarget(90, true, true) == hard.working_set_target);
    CHECK(hard.GuestImageTarget(200, false, true) == hard.target);
    CHECK(hard.SupersededTargetIdle() == 4);
    const auto soft = plan(3000_MiB, 9_GiB);
    CHECK(soft.GuestImageTarget(30, true, false) > 3000_MiB);
    CHECK(soft.GuestImageTarget(90, true, false) == soft.target);
    CHECK(soft.GuestImageTarget(90, false, false) > 3000_MiB);
    CHECK(soft.SupersededTargetIdle() == 16);
    const auto ordinary = plan(4200_MiB, 5_GiB);
    CHECK(ordinary.GuestImageTarget(90, true, false) > 4200_MiB);
    CHECK(ordinary.GuestImageTarget(180, true, false) == ordinary.budget_target);
    CHECK(ordinary.SupersededTargetIdle() == 60);
    const auto small = PlanStorageTrim(600_MiB, 512_MiB, 1_GiB,
                                       Nvn::MeasureStoragePressure(1_GiB, 2_GiB, 0));
    CHECK(small.working_set_target <= small.budget_target);
    CHECK(small.working_set_target <= small.target + 32_MiB);
}

TEST_CASE("NVN storage trim credits only the main heap of its own allocator",
          "[nvn][nvn-storage-pressure]") {
    constexpr size_t main_heap = 1;
    constexpr std::array<size_t, 2> counted_heaps{0, main_heap};
    constexpr std::array<VkDeviceSize, 3> reported_usage{800, 8'600, 4'000};
    std::array<VmaBudget, 3> renderer{};
    std::array<VmaBudget, 3> replay{};
    renderer[0].statistics = {.blockBytes = 500, .allocationBytes = 300};
    renderer[1].statistics = {.blockBytes = 1'000, .allocationBytes = 750};
    replay[0].statistics = {.blockBytes = 700, .allocationBytes = 100};
    replay[1].statistics = {.blockBytes = 7'800, .allocationBytes = 7'300};
    replay[2].statistics = {.blockBytes = 3'000, .allocationBytes = 100};
    const auto memory = Vulkan::CalculateDeviceMemoryPressure(
        counted_heaps, main_heap, 10'000, reported_usage, renderer, replay);
    CHECK(memory.budget == 10'600);
    CHECK(memory.occupied == 9'200);
    CHECK(memory.replay_allocator_slack == 500);
}

TEST_CASE("Mirror page ownership requires complete coverage of the actual page",
          "[nvn][mirror][mirror-owned]") {
    using Nvn::ClassifyMirrorWrites;
    using Nvn::MirrorWriteCoverage;
    const std::array<std::pair<u64, u64>, 2> full{{{0, 8192}, {16384, 32768}}};
    std::pair<u64, u64> full_range{};
    CHECK(ClassifyMirrorWrites(0, 4096, full, full_range) == MirrorWriteCoverage::Full);
    CHECK(ClassifyMirrorWrites(4096, 8192, full, full_range) == MirrorWriteCoverage::Full);
    CHECK(ClassifyMirrorWrites(8192, 12288, full, full_range) == MirrorWriteCoverage::None);
    CHECK(ClassifyMirrorWrites(4096, 12288, full, full_range) == MirrorWriteCoverage::Partial);
    CHECK(ClassifyMirrorWrites(32768, 36864, full, full_range) == MirrorWriteCoverage::None);
    CHECK(ClassifyMirrorWrites(8192, 8192, full, full_range) == MirrorWriteCoverage::None);
    CHECK(ClassifyMirrorWrites(16384, 16512, full, full_range) == MirrorWriteCoverage::Full);
    CHECK(ClassifyMirrorWrites(16000, 16512, full, full_range) == MirrorWriteCoverage::Partial);
    const std::array<std::pair<u64, u64>, 2> hole{{{4096, 5000}, {6000, 8192}}};
    full_range = {};
    CHECK(ClassifyMirrorWrites(4096, 8192, hole, full_range) == MirrorWriteCoverage::Partial);
    CHECK(ClassifyMirrorWrites(5000, 6000, hole, full_range) == MirrorWriteCoverage::None);
    full_range = {};
    CHECK(ClassifyMirrorWrites(4096, 8192, {}, full_range) == MirrorWriteCoverage::None);
}

TEST_CASE("MergePendingWrites and SubtractSortedRanges coalesce and clip spans", "[nvn][mirror]") {
    std::vector<std::pair<u64, u64>> dirty{
        {200, 300}, {100, 100}, {500, 400}, {50, 150}, {150, 210}, {600, 700},
    };
    Nvn::MergePendingWrites(dirty);
    REQUIRE(dirty == std::vector<std::pair<u64, u64>>{{50, 300}, {600, 700}});

    const std::array<std::pair<u64, u64>, 3> parts{{{0, 4096}, {4096, 8192}, {12288, 16384}}};
    const std::array<std::pair<u64, u64>, 3> subtract{{{100, 200}, {3000, 5000}, {12288, 17000}}};
    std::vector<std::pair<u64, u64>> out;
    Nvn::SubtractSortedRanges(parts, subtract, out);
    REQUIRE(out == std::vector<std::pair<u64, u64>>{{0, 100}, {200, 3000}, {5000, 8192}});

    Nvn::SubtractSortedRanges(parts, {}, out);
    REQUIRE(out == std::vector<std::pair<u64, u64>>{{0, 4096}, {4096, 8192}, {12288, 16384}});
}


Nvn::Storage MakeStorage(s32 format, u32 width, u32 height, u32 levels, PixelFormat pixel_format,
                         VkFormat vk_format, bool transcode = false) {
    Nvn::Storage s;
    s.desc = {.target = 1, .format = format, .flags = 0, .samples = 0, .width = width,
              .height = height, .depth = 1, .levels = levels, .stride = 0, .pkg_block_h = 0};
    s.layout = Nvn::ComputeTextureLayout(s.desc);
    s.host.format = vk_format;
    s.host.pixel_format = pixel_format;
    s.host.needs_transcode = transcode;
    s.type = VK_IMAGE_TYPE_2D;
    s.extent = {width, height, 1};
    s.levels = levels;
    s.layers = 1;
    return s;
}

std::vector<u8> SwizzleLevel0(const Nvn::Storage& s, std::span<const u8> linear, u32 bytes,
                              u32 cols, u32 rows) {
    u32 tile_h = 0;
    u32 tile_d = 0;
    Nvn::TextureLevelTiles(s.desc, 0, tile_h, tile_d);
    std::vector<u8> guest(static_cast<size_t>(s.layout.size), 0);
    Tegra::Texture::SwizzleTexture(guest, linear, bytes, cols, rows, 1, tile_h, tile_d, 0, true);
    return guest;
}

std::vector<u8> Gradient(u32 width, u32 height, u8 seed) {
    std::vector<u8> texels(static_cast<size_t>(width) * height * 4);
    for (u32 y = 0; y < height; ++y) {
        for (u32 x = 0; x < width; ++x) {
            u8* p = texels.data() + (static_cast<size_t>(y) * width + x) * 4;
            p[0] = static_cast<u8>(x * 7 + seed);
            p[1] = static_cast<u8>(y * 5 + seed * 3);
            p[2] = static_cast<u8>(x ^ y);
            p[3] = static_cast<u8>(255 - seed);
        }
    }
    return texels;
}

std::array<u8, 16> VoidBlock(u16 r, u16 g, u16 b, u16 a) {
    std::array<u8, 16> block{0xFC, 0xFD, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF};
    const u16 channels[4] = {r, g, b, a};
    for (size_t i = 0; i < 4; ++i) {
        block[8 + i * 2] = static_cast<u8>(channels[i] & 0xFF);
        block[9 + i * 2] = static_cast<u8>(channels[i] >> 8);
    }
    return block;
}

bool Close(u8 value, int expected, int tolerance = 1) {
    return std::abs(int(value) - expected) <= tolerance;
}


class FakeMemory final : public VC::GuestMemory {
public:
    u8* Add(u64 va, size_t size, size_t alignment = 4096) {
        Region region;
        region.base = va;
        region.size = size;
        region.raw.resize(size + alignment);
        const auto raw = reinterpret_cast<uintptr_t>(region.raw.data());
        region.data = reinterpret_cast<u8*>((raw + alignment - 1) / alignment * alignment);
        std::memset(region.data, 0, size);
        u8* const data = region.data;
        std::scoped_lock lock{regions_mutex};
        regions.push_back(std::move(region));
        return data;
    }

    bool Read(u64 va, void* dst, size_t size) override {
        const u8* source = Find(va, size);
        if (!source) {
            return false;
        }
        std::memcpy(dst, source, size);
        return true;
    }

    bool Write(u64 va, const void* src, size_t size) override {
        u8* target = Find(va, size);
        if (!target) {
            return false;
        }
        std::memcpy(target, src, size);
        return true;
    }

    u8* Pointer(u64 va) override {
        return Find(va, 1);
    }

    void HintCold(u64 va, u64 size) override {
        std::scoped_lock lock{regions_mutex};
        cold_hints.emplace_back(va, size);
    }

    [[nodiscard]] std::vector<std::pair<u64, u64>> ColdHints() {
        std::scoped_lock lock{regions_mutex};
        return cold_hints;
    }

    void ClearColdHints() {
        std::scoped_lock lock{regions_mutex};
        cold_hints.clear();
    }

private:
    struct Region {
        u64 base{};
        size_t size{};
        std::vector<u8> raw;
        u8* data{};
    };

    u8* Find(u64 va, size_t size) {
        std::scoped_lock lock{regions_mutex};
        for (Region& region : regions) {
            if (va >= region.base && va - region.base <= region.size &&
                size <= region.size - (va - region.base)) {
                return region.data + (va - region.base);
            }
        }
        return nullptr;
    }

    std::vector<Region> regions;
    std::vector<std::pair<u64, u64>> cold_hints;
    std::mutex regions_mutex;
};

template <typename T>
void Push(std::vector<u64>& list, VC::Op op, const T& payload, u16 flags = 0) {
    constexpr size_t words = 1 + (sizeof(T) + 7) / 8;
    const size_t at = list.size();
    list.resize(at + words, 0);
    auto* header = reinterpret_cast<VC::RecordHeader*>(&list[at]);
    header->op = static_cast<u16>(op);
    header->flags = flags;
    header->size = static_cast<u32>(words * 8);
    std::memcpy(&list[at + 1], &payload, sizeof(T));
}

void PushEnd(std::vector<u64>& list) {
    const size_t at = list.size();
    list.resize(at + 1, 0);
    auto* header = reinterpret_cast<VC::RecordHeader*>(&list[at]);
    header->op = static_cast<u16>(VC::Op::End);
    header->flags = 0;
    header->size = 8;
}

VC::Submission MakeSubmission(u64 seq, std::vector<u64> list) {
    VC::Submission submission{};
    submission.seq = seq;
    submission.queue = 0;
    submission.lists.push_back(std::move(list));
    return submission;
}

VC::TextureDesc MakeTexture(u64 serial, u64 pool_serial, u64 pool_offset, u32 format, u32 width,
                            u32 height) {
    VC::TextureDesc desc{};
    desc.target = 1;
    desc.format = static_cast<s32>(format);
    desc.width = width;
    desc.height = height;
    desc.depth = 1;
    desc.levels = 1;
    desc.serial = serial;
    desc.pool_serial = pool_serial;
    desc.pool_offset = pool_offset;
    return desc;
}

VC::CopyBufferTexturePayload CopyToBuffer(u64 address, u64 texture, u32 width, u32 height) {
    VC::CopyBufferTexturePayload copy{};
    copy.buffer = address;
    copy.texture = {.serial = texture, .level = 0, .layer = 0};
    copy.region = {0, 0, 0, static_cast<s32>(width), static_cast<s32>(height), 1};
    return copy;
}

VC::ClearTexturePayload ClearColor(u64 texture, u32 width, u32 height, float r, float g, float b,
                                   float a) {
    VC::ClearTexturePayload clear{};
    clear.texture = {.serial = texture, .level = 0, .layer = 0};
    clear.region = {0, 0, 0, static_cast<s32>(width), static_cast<s32>(height), 1};
    clear.layer_count = 1;
    const float color[4] = {r, g, b, a};
    std::memcpy(clear.color, color, sizeof(color));
    return clear;
}

void Run(Nvn::Context& context, u64& seq, std::vector<u64> list) {
    PushEnd(list);
    ++seq;
    context.Submit(MakeSubmission(seq, std::move(list)));
    REQUIRE(context.Wait(seq, 30s));
}

}


TEST_CASE("NVN smart BC keeps fine single-level textures in BC7", "[nvn][astc]") {
    using S = Nvn::AstcStandin;
    constexpr s32 astc_4x4 = 0x79;
    constexpr s32 astc_8x6 = 0x7f;
    constexpr s32 astc_8x8 = 0x80;
    Nvn::SmartBc smart;
    smart.enabled = smart.bc1 = smart.bc45 = smart.bc7 = true;
    Nvn::Storage s;
    s.extent = {64, 64, 1};
    s.levels = 1;
    for (const s32 format : {astc_4x4, astc_8x6}) {
        s.desc.format = format;
        CHECK(Nvn::SmartFilterFor(s, S::Bc1, smart) == S::Bc7);
        CHECK(Nvn::SmartFilterFor(s, S::Bc3, smart) == S::Bc7);
        CHECK(Nvn::SmartFilterFor(s, S::Bc4, smart) == S::Bc4);
        CHECK(Nvn::SmartFilterFor(s, S::Bc5, smart) == S::Bc5);
    }
    s.desc.format = astc_8x8;
    CHECK(Nvn::SmartFilterFor(s, S::Bc1, smart) == S::Bc1);
    s.desc.format = astc_4x4;
    s.levels = 2;
    CHECK(Nvn::SmartFilterFor(s, S::Bc3, smart) == S::Bc3);
    s.levels = 1;
    smart.bc7 = false;
    CHECK(Nvn::SmartFilterFor(s, S::Bc1, smart) == S::Bc1);
    smart.bc7 = true;
    s.extent = {2, 2, 1};
    CHECK(Nvn::SmartFilterFor(s, S::Bc1, smart) == S::Bc3);
}

TEST_CASE("NVN staging copies fragmented guest pages and rejects a missing slice", "[nvn]") {
    constexpr u64 VA = 0x1000'0041;
    constexpr size_t SIZE = (5 << 20) + 37;
    FakeMemory memory;
    u8* const bytes = memory.Add(VA, SIZE);
    for (size_t i = 0; i < SIZE; ++i) {
        bytes[i] = static_cast<u8>(i * 13 + (i >> 20));
    }
    std::vector<u8> result(SIZE + 2, 0xA5);
    REQUIRE(Nvn::ReadUploadBytes(memory, VA, result.data() + 1, SIZE));
    CHECK(std::memcmp(bytes, result.data() + 1, SIZE) == 0);
    CHECK(result.front() == 0xA5);
    CHECK(result.back() == 0xA5);
    CHECK_FALSE(Nvn::ReadUploadBytes(memory, VA + 1, result.data(), SIZE));
    FakeMemory gap;
    gap.Add(VA, 2 << 20);
    gap.Add(VA + (3 << 20), SIZE - (3 << 20));
    CHECK_FALSE(Nvn::ReadUploadBytes(gap, VA, result.data(), SIZE));
}

TEST_CASE("NVN background guest copies are complete after the wait and report a hole", "[nvn]") {
    constexpr u64 VA = 0x1000'0041;
    constexpr size_t SIZE = (5 << 20) + 37;
    FakeMemory memory;
    u8* const bytes = memory.Add(VA, SIZE);
    for (size_t i = 0; i < SIZE; ++i) {
        bytes[i] = static_cast<u8>(i * 13 + (i >> 20));
    }
    const auto read = [&](u64 va, u8* destination, size_t size) {
        return memory.Read(va, destination, size);
    };
    std::vector<u8> result(SIZE + 2, 0xA5);
    auto failed = std::make_shared<std::atomic<bool>>(false);
    auto copy = Nvn::StartUploadRead(read, VA, result.data() + 1, SIZE, failed);
    copy.Wait();
    CHECK_FALSE(failed->load());
    CHECK(std::memcmp(bytes, result.data() + 1, SIZE) == 0);
    CHECK(result.front() == 0xA5);
    CHECK(result.back() == 0xA5);
    auto hole = Nvn::StartUploadRead(read, VA + 1, result.data(), SIZE, failed);
    hole.Wait();
    CHECK(failed->load());
}

TEST_CASE("MKW batched texture signatures keep every sampled line", "[nvn][mkw]") {
    const bool batch = GENERATE(false, true);
    const u64 size = GENERATE(0ULL, 1ULL, 4096ULL, 16384ULL, 16385ULL, 65537ULL, 1048579ULL);
    std::vector<u8> bytes(size + 64);
    for (size_t i = 0; i < bytes.size(); ++i) {
        bytes[i] = static_cast<u8>(i * 31 + (i >> 8));
    }
    const u64 signature = Nvn::SampleGuestBytes(bytes.data(), size, batch);
    u64 reads = 0;
    const u64 gathered = Nvn::SampleGuestBytesBy(
        size,
        [&](u64 offset, u64 count, u8* destination) {
            REQUIRE(offset + count <= size);
            ++reads;
            std::memcpy(destination, bytes.data() + offset, count);
        },
        batch);
    CHECK(gathered == signature);
    CHECK(reads == (size <= 16384 ? 1u : 256u));
    if (size <= 16384) {
        CHECK(signature == Common::CityHash64(reinterpret_cast<const char*>(bytes.data()), size));
        if (size != 0) {
            bytes[size - 1] ^= 1;
            CHECK(Nvn::SampleGuestBytes(bytes.data(), size, batch) != signature);
        }
        return;
    }
    const u64 last_line = (size - 64) / 64;
    for (u64 line = 0; line < 256; ++line) {
        const u64 offset = last_line * line / 255 * 64;
        for (u64 edge : {0ULL, 63ULL}) {
            bytes[offset + edge] ^= 1;
            CHECK(Nvn::SampleGuestBytes(bytes.data(), size, batch) != signature);
            bytes[offset + edge] ^= 1;
        }
    }
}

TEST_CASE("nvn memory: a block-linear storage unswizzles in Switch 2 GOB order", "[nvn]") {
    Nvn::Storage s = MakeStorage(NVN_FORMAT_RGBA8, 48, 40, 1, PixelFormat::A8B8G8R8_UNORM,
                                 VK_FORMAT_A8B8G8R8_UNORM_PACK32);
    const std::vector<u8> texels = Gradient(48, 40, 3);
    const std::vector<u8> guest = SwizzleLevel0(s, texels, 4, 48, 40);

    const Nvn::UploadPlan plan = Nvn::PlanStorageUpload(s, guest.size());
    REQUIRE(plan.unsupported == nullptr);
    REQUIRE(plan.pieces.size() == 1);
    REQUIRE(plan.staging_size == texels.size());
    std::vector<u8> staging(plan.staging_size);
    Nvn::FillStorageUpload(s, plan, guest.data(), guest.size(), staging.data());
    REQUIRE(staging == texels);

    std::vector<u8> old_order(guest.size(), 0);
    u32 tile_h = 0;
    u32 tile_d = 0;
    Nvn::TextureLevelTiles(s.desc, 0, tile_h, tile_d);
    Tegra::Texture::SwizzleTexture(old_order, texels, 4, 48, 40, 1, tile_h, tile_d, 0, false);
    REQUIRE(old_order != guest);
    std::vector<u8> wrong(plan.staging_size);
    Nvn::FillStorageUpload(s, plan, old_order.data(), old_order.size(), wrong.data());
    REQUIRE(wrong != texels);
}

TEST_CASE("nvn memory: ranges cover a span only without a gap", "[nvn]") {
    using Ranges = std::vector<std::pair<u64, u64>>;
    const auto covers = [](const Ranges& ranges, u64 begin, u64 end) {
        return Nvn::RangesCover(ranges, begin, end);
    };
    REQUIRE(covers({{0, 100}}, 0, 100));
    REQUIRE(covers({{0, 60}, {60, 100}}, 0, 100));
    REQUIRE(covers({{0, 70}, {50, 120}}, 0, 100));
    REQUIRE(covers({{0, 300}, {10, 20}}, 0, 100));
    REQUIRE(covers({{10, 20}}, 15, 15));
    REQUIRE_FALSE(covers({}, 0, 100));
    REQUIRE_FALSE(covers({{0, 99}}, 0, 100));
    REQUIRE_FALSE(covers({{1, 100}}, 0, 100));
    REQUIRE_FALSE(covers({{0, 40}, {41, 100}}, 0, 100));
}

TEST_CASE("nvn memory: mip chains and layers get one piece each", "[nvn]") {
    Nvn::Storage s = MakeStorage(NVN_FORMAT_RGBA8, 64, 64, 4, PixelFormat::A8B8G8R8_UNORM,
                                 VK_FORMAT_A8B8G8R8_UNORM_PACK32);
    s.layers = 1;
    const Nvn::UploadPlan plan = Nvn::PlanStorageUpload(s, s.layout.size);
    REQUIRE(plan.unsupported == nullptr);
    REQUIRE(plan.pieces.size() == 4);
    u64 expected = 0;
    for (u32 level = 0; level < 4; ++level) {
        const Nvn::UploadPiece& piece = plan.pieces[level];
        REQUIRE(piece.level == level);
        REQUIRE(piece.width == (64u >> level));
        REQUIRE(piece.guest_offset == Nvn::TextureLevelOffset(s.desc, level));
        REQUIRE(piece.staging_offset % 64 == 0);
        REQUIRE(piece.staging_offset >= expected);
        expected = piece.staging_offset + piece.staging_size;
    }
    const Nvn::UploadPlan partial =
        Nvn::PlanStorageUpload(s, Nvn::TextureLevelOffset(s.desc, 2));
    REQUIRE(partial.pieces.size() == 2);

    s.layers = 6;
    const u64 limit = 4 * s.layout.layer_size + Nvn::TextureLevelOffset(s.desc, 2);
    const auto layered = Nvn::PlanStorageUpload(s, limit);
    REQUIRE(layered.pieces.size() == 18);
    u64 end = 0;
    for (size_t i = 0; i < layered.pieces.size(); ++i) {
        const auto& piece = layered.pieces[i];
        const auto& mip = plan.pieces[i % 4];
        CHECK(piece.layer == i / 4);
        CHECK(piece.level == mip.level);
        CHECK(piece.guest_offset == (i / 4) * s.layout.layer_size + mip.guest_offset);
        CHECK(piece.staging_size == mip.staging_size);
        CHECK(piece.staging_offset == (end + 63) / 64 * 64);
        end = piece.staging_offset + piece.staging_size;
    }
    CHECK(layered.staging_size == end);
}

TEST_CASE("nvn memory: ASTC blocks decode to RGBA8 on upload", "[nvn]") {
    Nvn::Storage s = MakeStorage(NVN_FORMAT_ASTC_4X4, 8, 8, 1, PixelFormat::ASTC_2D_4X4_UNORM,
                                 VK_FORMAT_A8B8G8R8_UNORM_PACK32, true);
    REQUIRE(Nvn::FormatBlockInfo(NVN_FORMAT_ASTC_4X4).bytes == 16);
    const std::array<std::array<u8, 16>, 4> blocks{
        VoidBlock(0xFFFF, 0x8000, 0x0000, 0xFFFF), VoidBlock(0x0000, 0xFFFF, 0x0000, 0xFFFF),
        VoidBlock(0x0000, 0x0000, 0xFFFF, 0xFFFF), VoidBlock(0xFFFF, 0xFFFF, 0xFFFF, 0x8000),
    };
    std::vector<u8> linear;
    for (const auto& block : blocks) {
        linear.insert(linear.end(), block.begin(), block.end());
    }
    const std::vector<u8> guest = SwizzleLevel0(s, linear, 16, 2, 2);

    const Nvn::UploadPlan plan = Nvn::PlanStorageUpload(s, guest.size());
    REQUIRE(plan.unsupported == nullptr);
    REQUIRE(plan.decode == Nvn::UploadPlan::Decode::Astc);
    REQUIRE(plan.staging_size == 8 * 8 * 4);
    std::vector<u8> staging(plan.staging_size);
    Nvn::UploadStats stats;
    Nvn::FillStorageUpload(s, plan, guest.data(), guest.size(), staging.data(), &stats);
    REQUIRE(stats.decode_bytes == plan.staging_size);

    const auto pixel = [&](u32 x, u32 y) { return staging.data() + (y * 8 + x) * 4; };
    const u8* p = pixel(1, 1);
    CHECK((Close(p[0], 255) && Close(p[1], 128) && Close(p[2], 0) && Close(p[3], 255)));
    p = pixel(5, 2);
    CHECK((Close(p[0], 0) && Close(p[1], 255) && Close(p[2], 0) && Close(p[3], 255)));
    p = pixel(2, 6);
    CHECK((Close(p[0], 0) && Close(p[1], 0) && Close(p[2], 255) && Close(p[3], 255)));
    p = pixel(7, 7);
    CHECK((Close(p[0], 255) && Close(p[1], 255) && Close(p[2], 255) && Close(p[3], 128)));
}

TEST_CASE("nvn memory: BC1 blocks decode when the device has no BCn", "[nvn]") {
    Nvn::Storage s = MakeStorage(NVN_FORMAT_BC1, 4, 4, 1, PixelFormat::BC1_RGBA_UNORM,
                                 VK_FORMAT_A8B8G8R8_UNORM_PACK32, true);
    const std::array<u8, 8> block{0x00, 0xF8, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00};
    const std::vector<u8> guest = SwizzleLevel0(s, block, 8, 1, 1);
    const Nvn::UploadPlan plan = Nvn::PlanStorageUpload(s, guest.size());
    REQUIRE(plan.unsupported == nullptr);
    REQUIRE(plan.decode == Nvn::UploadPlan::Decode::Bcn);
    std::vector<u8> staging(plan.staging_size);
    Nvn::FillStorageUpload(s, plan, guest.data(), guest.size(), staging.data());
    REQUIRE(staging.size() == 4 * 4 * 4);
    for (u32 pixel = 0; pixel < 16; ++pixel) {
        const u8* p = staging.data() + pixel * 4;
        REQUIRE((Close(p[0], 255) && Close(p[1], 0) && Close(p[2], 0) && Close(p[3], 255)));
    }
}

TEST_CASE("nvn memory: depth/stencil texel layouts that differ are reported, not uploaded", "[nvn]") {
    Nvn::Storage s = MakeStorage(NVN_FORMAT_D24S8, 16, 16, 1, PixelFormat::D24_UNORM_S8_UINT,
                                 VK_FORMAT_D24_UNORM_S8_UINT);
    s.host.depth = true;
    s.host.stencil = true;
    s.host.guest_layout_differs = true;
    const Nvn::UploadPlan plan = Nvn::PlanStorageUpload(s, s.layout.size);
    REQUIRE(plan.unsupported != nullptr);
    REQUIRE(plan.pieces.empty());
}

TEST_CASE("nvn memory: ASTC decode cost", "[nvn]") {
    Nvn::Storage s = MakeStorage(NVN_FORMAT_ASTC_4X4, 1024, 1024, 1, PixelFormat::ASTC_2D_4X4_UNORM,
                                 VK_FORMAT_A8B8G8R8_UNORM_PACK32, true);
    std::mt19937 random{1234};
    std::vector<u8> guest(static_cast<size_t>(s.layout.size));
    for (u8& byte : guest) {
        byte = static_cast<u8>(random());
    }
    const Nvn::UploadPlan plan = Nvn::PlanStorageUpload(s, guest.size());
    REQUIRE(plan.unsupported == nullptr);
    std::vector<u8> staging(plan.staging_size);
    Nvn::UploadStats stats;
    const auto begin = std::chrono::steady_clock::now();
    Nvn::FillStorageUpload(s, plan, guest.data(), guest.size(), staging.data(), &stats);
    const auto elapsed = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin);
    WARN("[nvn] ASTC 4x4 1024x1024 (one level, one piece): " << elapsed.count() << " ms for "
                                                              << (stats.decode_bytes >> 20)
                                                              << " MiB decoded");
    REQUIRE(stats.decode_bytes == 1024u * 1024u * 4u);
}


namespace {

struct Rig {
    static constexpr u64 TEXTURE_POOL = 1;
    static constexpr u64 BUFFER_POOL = 2;
    static constexpr u64 TEXTURE_POOL_VA = 0x1000'0000;
    static constexpr u64 BUFFER_POOL_VA = 0x2000'0000;

    explicit Rig(HeadlessVulkan& vulkan, bool allow_import,
                 u32 texture_pool_flags = POOL_CPU_CACHED,
                 std::optional<u64> storage_cache_budget = {},
                 std::optional<u64> trim_age_presents = {}, std::optional<bool> trim_legacy = {},
                 std::optional<bool> vma_device_strict = {},
                 std::unique_ptr<Nvn::PresentTarget> target = {},
                 std::optional<u64> sparse_device_budget = {})
        : context(*vulkan.device, vulkan.submit_mutex, std::move(target),
                  {.allow_host_import = allow_import,
                   .storage_cache_budget_bytes = storage_cache_budget,
                   .sparse_device_budget_bytes = sparse_device_budget,
                   .storage_trim_age_presents = trim_age_presents,
                   .storage_trim_legacy = trim_legacy,
                   .vma_device_strict = vma_device_strict}) {
        texture_bytes = memory.Add(TEXTURE_POOL_VA, 4_MiB);
        readback = memory.Add(BUFFER_POOL_VA, 1_MiB);
        context.SetGuestMemory(&memory);
        context.CreatePool({.serial = TEXTURE_POOL, .guest_address = TEXTURE_POOL_VA,
                            .size = 4_MiB, .flags = texture_pool_flags});
        context.CreatePool({.serial = BUFFER_POOL, .guest_address = BUFFER_POOL_VA,
                            .size = 1_MiB, .flags = POOL_CPU_CACHED});
    }

    std::vector<u8> Read(u64 texture, u32 width, u32 height) {
        std::memset(readback, 0xCD, width * height * 4);
        std::vector<u64> list;
        Push(list, VC::Op::CopyTextureToBuffer, CopyToBuffer(BUFFER_POOL_VA, texture, width, height));
        Run(context, seq, std::move(list));
        return std::vector<u8>(readback, readback + static_cast<size_t>(width) * height * 4);
    }

    void Settle() {
        for (int i = 0; i < 3; ++i) {
            Run(context, seq, {});
        }
    }

    void Paint(u64 serial, u64 offset, u32 width, u32 height, float r, float g, float b,
               u64 pool = TEXTURE_POOL) {
        context.CreateTexture(MakeTexture(serial, pool, offset, NVN_FORMAT_RGBA8, width, height));
        std::vector<u64> list;
        Push(list, VC::Op::ClearTexture, ClearColor(serial, width, height, r, g, b, 1.0f), 0xF);
        Run(context, seq, std::move(list));
        context.Destroy(serial);
        Settle();
    }

    void PresentNothing(u32 count) {
        for (u32 i = 0; i < count; ++i) {
            context.Present({.seq = ++seq, .queue = 0, .texture_serial = 0, .window_slot = 0,
                             .present_interval = 1});
        }
        Run(context, seq, {});
    }

    FakeMemory memory;
    Nvn::Context context;
    u8* texture_bytes{};
    u8* readback{};
    u64 seq{0};
};

bool AllTexels(const std::vector<u8>& texels, u8 r, u8 g, u8 b, u8 a) {
    for (size_t i = 0; i + 3 < texels.size(); i += 4) {
        if (texels[i] != r || texels[i + 1] != g || texels[i + 2] != b || texels[i + 3] != a) {
            return false;
        }
    }
    return !texels.empty();
}

class TrackedMemory final : public VC::GuestMemory {
public:
    explicit TrackedMemory(FakeMemory& inner_) : inner{inner_} {}
    bool Read(u64 va, void* dst, size_t size) override {
        return inner.Read(va, dst, size);
    }
    bool Write(u64 va, const void* src, size_t size) override {
        return inner.Write(va, src, size);
    }
    u8* Pointer(u64 va) override {
        return inner.Pointer(va);
    }
    u64 Track(u64 va, u64 size) override {
        static_cast<void>(va);
        static_cast<void>(size);
        tracked = true;
        return 1;
    }
    void Arm(u64 id, u64 va, u64 size) override {
        static_cast<void>(id);
        ++arm_calls;
        for (u64 page = va >> 12; page < (va + size + 0xFFF) >> 12; ++page) {
            armed_pages.insert(page);
            dirty_pages.erase(page);
        }
    }
    void TakeWritten(u64 id, u64 va, u64 size,
                     std::vector<std::pair<u64, u64>>& runs) override {
        static_cast<void>(id);
        for (u64 page = va >> 12; page < (va + size + 0xFFF) >> 12; ++page) {
            if (dirty_pages.erase(page) == 0) {
                continue;
            }
            const u64 page_va = page << 12;
            if (!runs.empty() && runs.back().second == page_va) {
                runs.back().second += 4096;
            } else {
                runs.emplace_back(page_va, page_va + 4096);
            }
        }
    }
    bool SupportsDisarmWritten() const override {
        return true;
    }
    void DisarmWritten(u64 id, u64 va, u64 size,
                       std::vector<std::pair<u64, u64>>& runs) override {
        static_cast<void>(id);
        for (u64 page = va >> 12; page < (va + size + 0xFFF) >> 12; ++page) {
            if (dirty_pages.erase(page) == 0) {
                continue;
            }
            armed_pages.erase(page);
            const u64 page_va = page << 12;
            if (!runs.empty() && runs.back().second == page_va) {
                runs.back().second += 4096;
            } else {
                runs.emplace_back(page_va, page_va + 4096);
            }
        }
    }
    std::shared_ptr<const std::atomic<u64>> WriteEpoch(u64 id) override {
        static_cast<void>(id);
        return epoch;
    }
    bool AnyWritten(u64 id, u64 va, u64 size) override {
        static_cast<void>(id);
        for (u64 page = va >> 12; page < (va + size + 0xFFF) >> 12; ++page) {
            if (dirty_pages.contains(page)) {
                return true;
            }
        }
        return false;
    }
    void CpuWriteBytes(u64 va, const void* src, size_t size) {
        REQUIRE(inner.Write(va, src, size));
        if (!tracked || size == 0) {
            return;
        }
        const u64 first_page = va >> 12;
        const u64 last_page = (va + size - 1) >> 12;
        bool any_dirty = false;
        for (u64 page = first_page; page <= last_page; ++page) {
            if (armed_pages.contains(page) && dirty_pages.insert(page).second) {
                any_dirty = true;
            }
        }
        if (any_dirty) {
            epoch->fetch_add(1, std::memory_order_release);
        }
    }
    void CpuWrite(u64 va, u32 value) {
        CpuWriteBytes(va, &value, sizeof(value));
    }

    FakeMemory& inner;
    bool tracked{false};
    size_t arm_calls{0};
    std::unordered_set<u64> armed_pages;
    std::unordered_set<u64> dirty_pages;
    std::shared_ptr<std::atomic<u64>> epoch{std::make_shared<std::atomic<u64>>(0)};
};

}

TEST_CASE("nvn memory: CPU writes to a texture's pool reach the image", "[nvn]") {
    auto vulkan = MakeHeadlessVulkan({.nvn_hle = true});
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    const bool allow_import = GENERATE(true, false);
    constexpr u32 SIZE = 32;
    Rig rig{*vulkan, allow_import};
    rig.context.CreateTexture(MakeTexture(10, Rig::TEXTURE_POOL, 0, NVN_FORMAT_RGBA8, SIZE, SIZE));
    Nvn::Storage reference = MakeStorage(NVN_FORMAT_RGBA8, SIZE, SIZE, 1,
                                         PixelFormat::A8B8G8R8_UNORM,
                                         VK_FORMAT_A8B8G8R8_UNORM_PACK32);
    const auto put = [&](u8 seed) {
        const std::vector<u8> texels = Gradient(SIZE, SIZE, seed);
        const std::vector<u8> guest = SwizzleLevel0(reference, texels, 4, SIZE, SIZE);
        std::memcpy(rig.texture_bytes, guest.data(), guest.size());
        return texels;
    };

    std::vector<u8> expected = put(1);
    REQUIRE(rig.Read(10, SIZE, SIZE) == expected);

    expected = put(2);
    rig.context.NotifyCpuWrite(Rig::TEXTURE_POOL_VA, 4096);
    REQUIRE(rig.Read(10, SIZE, SIZE) == expected);

    expected = put(3);
    std::this_thread::sleep_for(100ms);
    REQUIRE(rig.Read(10, SIZE, SIZE) == expected);

    const Nvn::ContextStats stats = rig.context.Stats();
    REQUIRE(stats.uploads >= 3);
    REQUIRE(stats.cpu_changes >= 1);
    REQUIRE(stats.ops_failed == 0);
    REQUIRE(stats.ops_unsupported == 0);
    WARN("[nvn] coherency (" << (allow_import ? "imported" : "mirror") << "): uploads="
                             << stats.uploads << " cpu_checks=" << stats.cpu_checks
                             << " cpu_changes=" << stats.cpu_changes);
}

TEST_CASE("nvn memory: WriteTexels-style writes replace what the GPU wrote", "[nvn]") {
    auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    constexpr u32 SIZE = 16;
    Rig rig{*vulkan, true};
    rig.context.CreateTexture(MakeTexture(10, Rig::TEXTURE_POOL, 0, NVN_FORMAT_RGBA8, SIZE, SIZE));
    std::vector<u64> list;
    Push(list, VC::Op::ClearTexture, ClearColor(10, SIZE, SIZE, 1.0f, 0.0f, 0.0f, 1.0f), 0xF);
    Run(rig.context, rig.seq, std::move(list));
    const std::vector<u8> red = rig.Read(10, SIZE, SIZE);
    REQUIRE(red[0] == 255);
    REQUIRE(red[1] == 0);

    Nvn::Storage reference = MakeStorage(NVN_FORMAT_RGBA8, SIZE, SIZE, 1,
                                         PixelFormat::A8B8G8R8_UNORM,
                                         VK_FORMAT_A8B8G8R8_UNORM_PACK32);
    const std::vector<u8> texels = Gradient(SIZE, SIZE, 9);
    const std::vector<u8> guest = SwizzleLevel0(reference, texels, 4, SIZE, SIZE);
    rig.context.NotifyCpuWrite(Rig::TEXTURE_POOL_VA, 4096);
    std::this_thread::sleep_for(100ms);
    REQUIRE(rig.Read(10, SIZE, SIZE) == red);
    std::memcpy(rig.texture_bytes, guest.data(), guest.size());
    std::this_thread::sleep_for(100ms);
    REQUIRE(rig.Read(10, SIZE, SIZE) == texels);

    std::vector<u64> blue;
    Push(blue, VC::Op::ClearTexture, ClearColor(10, SIZE, SIZE, 0.0f, 0.0f, 1.0f, 1.0f), 0xF);
    Run(rig.context, rig.seq, std::move(blue));
    REQUIRE(rig.Read(10, SIZE, SIZE)[2] == 255);
    const std::vector<u8> other = Gradient(SIZE, SIZE, 33);
    const std::vector<u8> other_guest = SwizzleLevel0(reference, other, 4, SIZE, SIZE);
    std::memcpy(rig.texture_bytes, other_guest.data(), other_guest.size());
    rig.context.NotifyTextureWritten(10);
    REQUIRE(rig.Read(10, SIZE, SIZE) == other);
}

TEST_CASE("nvn memory: a host write reaches a CPU_NO_ACCESS pool's buffer and textures", "[nvn]") {
    auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    constexpr u32 SIZE = 16;
    Rig rig{*vulkan, true, POOL_CPU_NO_ACCESS};
    rig.context.CreateTexture(MakeTexture(10, Rig::TEXTURE_POOL, 0, NVN_FORMAT_RGBA8, SIZE, SIZE));
    Nvn::Storage reference = MakeStorage(NVN_FORMAT_RGBA8, SIZE, SIZE, 1,
                                         PixelFormat::A8B8G8R8_UNORM,
                                         VK_FORMAT_A8B8G8R8_UNORM_PACK32);
    const auto put = [&](u8 seed) {
        const std::vector<u8> texels = Gradient(SIZE, SIZE, seed);
        const std::vector<u8> guest = SwizzleLevel0(reference, texels, 4, SIZE, SIZE);
        std::memcpy(rig.texture_bytes, guest.data(), guest.size());
        return std::make_pair(texels, guest.size());
    };

    std::vector<u64> clear;
    Push(clear, VC::Op::ClearTexture, ClearColor(10, SIZE, SIZE, 1.0f, 0.0f, 0.0f, 1.0f), 0xF);
    Run(rig.context, rig.seq, std::move(clear));
    REQUIRE(rig.Read(10, SIZE, SIZE)[0] == 255);
    const auto [frame, frame_bytes] = put(5);
    rig.context.NotifyHostWrite(Rig::TEXTURE_POOL_VA, frame_bytes);
    REQUIRE(rig.Read(10, SIZE, SIZE) == frame);

    constexpr u64 OFFSET = 0x100000;
    constexpr u64 BYTES = 256;
    const auto copy_out = [&] {
        std::memset(rig.readback, 0xCD, BYTES);
        std::vector<u64> list;
        Push(list, VC::Op::CopyBufferToBuffer,
             VC::CopyBufferToBufferPayload{.src = Rig::TEXTURE_POOL_VA + OFFSET,
                                           .dst = Rig::BUFFER_POOL_VA, .size = BYTES});
        Run(rig.context, rig.seq, std::move(list));
        return std::vector<u8>(rig.readback, rig.readback + BYTES);
    };
    std::vector<u8> first(BYTES, 0x11);
    std::memcpy(rig.texture_bytes + OFFSET, first.data(), BYTES);
    REQUIRE(copy_out() == first);
    std::vector<u8> second(BYTES);
    for (u64 i = 0; i < BYTES; ++i) {
        second[i] = static_cast<u8>(i * 7 + 3);
    }
    std::memcpy(rig.texture_bytes + OFFSET, second.data(), BYTES);
    const u64 uploads_before = rig.context.Stats().host_write_uploads;
    rig.context.NotifyHostWrite(Rig::TEXTURE_POOL_VA + OFFSET, BYTES);
    REQUIRE(copy_out() == second);
    CHECK(rig.context.Stats().host_write_uploads == uploads_before + 1);
    CHECK(rig.context.Stats().ops_failed == 0);
}

TEST_CASE("nvn format: sRGB textures get storage views of their UNORM bits", "[nvn]") {
    CHECK(Nvn::SrgbStorageViewFormat(VK_FORMAT_A8B8G8R8_SRGB_PACK32) ==
          VK_FORMAT_A8B8G8R8_UNORM_PACK32);
    CHECK(Nvn::SrgbStorageViewFormat(VK_FORMAT_R8G8B8A8_SRGB) == VK_FORMAT_R8G8B8A8_UNORM);
    CHECK(Nvn::SrgbStorageViewFormat(VK_FORMAT_B8G8R8A8_SRGB) == VK_FORMAT_B8G8R8A8_UNORM);
    CHECK(Nvn::SrgbStorageViewFormat(VK_FORMAT_A8B8G8R8_UNORM_PACK32) == VK_FORMAT_UNDEFINED);
    CHECK(Nvn::SrgbStorageViewFormat(VK_FORMAT_BC7_SRGB_BLOCK) == VK_FORMAT_UNDEFINED);
    auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    constexpr s32 NVN_FORMAT_RGBA8_SRGB = 0x38;
    const auto host = Nvn::ResolveHostFormat(*vulkan->device, NVN_FORMAT_RGBA8_SRGB);
    REQUIRE(host);
    CHECK(host->format == VK_FORMAT_A8B8G8R8_SRGB_PACK32);
    CHECK_FALSE(host->storage);
    CHECK(host->storage_view == VK_FORMAT_A8B8G8R8_UNORM_PACK32);
}

TEST_CASE("nvn format: unstorable colour formats get storage for views of their texel size",
          "[nvn]") {
    CHECK(Nvn::SameSizeUintFormat(1) == VK_FORMAT_R8_UINT);
    CHECK(Nvn::SameSizeUintFormat(2) == VK_FORMAT_R16_UINT);
    CHECK(Nvn::SameSizeUintFormat(4) == VK_FORMAT_R32_UINT);
    CHECK(Nvn::SameSizeUintFormat(8) == VK_FORMAT_R32G32_UINT);
    CHECK(Nvn::SameSizeUintFormat(16) == VK_FORMAT_R32G32B32A32_UINT);
    CHECK(Nvn::SameSizeUintFormat(12) == VK_FORMAT_UNDEFINED);
    auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    constexpr s32 NVN_FORMAT_RGB9E5F = 0x40;
    const auto rgb9e5 = Nvn::ResolveHostFormat(*vulkan->device, NVN_FORMAT_RGB9E5F);
    REQUIRE(rgb9e5);
    CHECK(rgb9e5->format == VK_FORMAT_E5B9G9R9_UFLOAT_PACK32);
    CHECK_FALSE(rgb9e5->storage);
    CHECK(rgb9e5->storage_view == VK_FORMAT_UNDEFINED);
    CHECK(rgb9e5->storage_alias);
    const auto r32ui = Nvn::ResolveHostFormat(*vulkan->device, NVN_FORMAT_R32UI);
    REQUIRE(r32ui);
    CHECK(r32ui->storage);
    CHECK_FALSE(r32ui->storage_alias);
    const auto depth = Nvn::ResolveHostFormat(*vulkan->device, NVN_FORMAT_D24S8);
    REQUIRE(depth);
    CHECK_FALSE(depth->storage_alias);
    const auto bc1 = Nvn::ResolveHostFormat(*vulkan->device, NVN_FORMAT_BC1);
    REQUIRE(bc1);
    CHECK_FALSE(bc1->storage_alias);
}

TEST_CASE("nvn memory: a partial texel write keeps the GPU's other texels", "[nvn]") {
    auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    constexpr u32 SIZE = 16;
    Rig rig{*vulkan, true};
    rig.context.CreateTexture(MakeTexture(10, Rig::TEXTURE_POOL, 0, NVN_FORMAT_RGBA8, SIZE, SIZE));
    std::vector<u64> list;
    Push(list, VC::Op::ClearTexture, ClearColor(10, SIZE, SIZE, 1.0f, 0.0f, 0.0f, 1.0f), 0xF);
    Run(rig.context, rig.seq, std::move(list));
    REQUIRE(rig.context.FlushTextureToGuest(10));
    Nvn::Storage reference = MakeStorage(NVN_FORMAT_RGBA8, SIZE, SIZE, 1,
                                         PixelFormat::A8B8G8R8_UNORM,
                                         VK_FORMAT_A8B8G8R8_UNORM_PACK32);
    std::vector<u8> expected(static_cast<size_t>(SIZE) * SIZE * 4);
    for (size_t i = 0; i < expected.size(); i += 4) {
        expected[i] = 255;
        expected[i + 3] = 255;
    }
    const std::vector<u8> flushed = SwizzleLevel0(reference, expected, 4, SIZE, SIZE);
    REQUIRE(std::memcmp(rig.texture_bytes, flushed.data(), flushed.size()) == 0);
    for (u32 y = 4; y < 8; ++y) {
        for (u32 x = 4; x < 8; ++x) {
            u8* p = expected.data() + (y * SIZE + x) * 4;
            p[0] = 0;
            p[1] = 255;
        }
    }
    const std::vector<u8> guest = SwizzleLevel0(reference, expected, 4, SIZE, SIZE);
    std::memcpy(rig.texture_bytes, guest.data(), guest.size());
    rig.context.NotifyTextureWritten(10);
    REQUIRE(rig.Read(10, SIZE, SIZE) == expected);
}

TEST_CASE("nvn memory: a scaled texture copy blits into the destination region", "[nvn]") {
    auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    Rig rig{*vulkan, true};
    rig.context.CreateTexture(MakeTexture(10, Rig::TEXTURE_POOL, 0, NVN_FORMAT_RGBA8, 2, 2));
    rig.context.CreateTexture(
        MakeTexture(11, Rig::TEXTURE_POOL, 0x10000, NVN_FORMAT_RGBA8, 4, 4));
    rig.context.CreateTexture(
        MakeTexture(12, Rig::TEXTURE_POOL, 0x20000, NVN_FORMAT_RGBA8, 4, 4));
    rig.context.CreateTexture(
        MakeTexture(13, Rig::TEXTURE_POOL, 0x30000, NVN_FORMAT_RGBA8, 2, 2));
    const auto clear = [&](u64 texture, u32 width, u32 height, float r, float g) {
        std::vector<u64> list;
        Push(list, VC::Op::ClearTexture, ClearColor(texture, width, height, r, g, 0.0f, 1.0f), 0xF);
        Run(rig.context, rig.seq, std::move(list));
    };
    const auto copy = [&](u64 src, u64 dst, const VC::CopyRegion& src_region,
                          const VC::CopyRegion& dst_region, u32 flags) {
        VC::CopyTextureToTexturePayload payload{};
        payload.src = {.serial = src};
        payload.src_region = src_region;
        payload.dst = {.serial = dst};
        payload.dst_region = dst_region;
        payload.flags = flags;
        std::vector<u64> list;
        Push(list, VC::Op::CopyTextureToTexture, payload);
        Run(rig.context, rig.seq, std::move(list));
    };
    const auto check = [&](const std::vector<u8>& texels, u32 width, u32 height, auto&& is_red) {
        for (u32 y = 0; y < height; ++y) {
            for (u32 x = 0; x < width; ++x) {
                const u8* p = texels.data() + (static_cast<size_t>(y) * width + x) * 4;
                const bool red = is_red(x, y);
                INFO("x=" << x << " y=" << y);
                CHECK(p[0] == (red ? 255 : 0));
                CHECK(p[1] == (red ? 0 : 255));
                CHECK(p[2] == 0);
                CHECK(p[3] == 255);
            }
        }
    };
    constexpr u32 LINEAR = static_cast<u32>(VC::NVNcopyFlags::LINEAR_FILTER_BIT);

    clear(10, 2, 2, 1.0f, 0.0f);
    clear(11, 4, 4, 0.0f, 1.0f);
    copy(10, 11, {0, 0, 0, 2, 2, 1}, {0, 0, 0, 4, 4, 1}, LINEAR);
    CHECK(rig.context.Stats().ops_failed == 0);
    CHECK(rig.context.Stats().ops_unsupported == 0);
    check(rig.Read(11, 4, 4), 4, 4, [](u32, u32) { return true; });

    clear(11, 4, 4, 0.0f, 1.0f);
    copy(10, 11, {0, 0, 0, 2, 2, 1}, {1, 1, 0, 3, 3, 1}, 0);
    check(rig.Read(11, 4, 4), 4, 4, [](u32 x, u32 y) { return x >= 1 && y >= 1; });

    clear(12, 4, 4, 1.0f, 0.0f);
    clear(13, 2, 2, 0.0f, 1.0f);
    copy(12, 13, {0, 0, 0, 4, 4, 1}, {0, 0, 0, 2, 2, 1}, 0);
    check(rig.Read(13, 2, 2), 2, 2, [](u32, u32) { return true; });
}

TEST_CASE("nvn memory: a scaled texture copy converts between host formats", "[nvn]") {
    auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    constexpr u32 NVN_FORMAT_RGB10A2 = 0x3D;
    Rig rig{*vulkan, true};
    rig.context.CreateTexture(MakeTexture(10, Rig::TEXTURE_POOL, 0, NVN_FORMAT_RGBA8, 2, 2));
    rig.context.CreateTexture(
        MakeTexture(11, Rig::TEXTURE_POOL, 0x10000, NVN_FORMAT_RGB10A2, 4, 4));
    const auto clear = [&](u64 texture, u32 width, u32 height, VC::CopyRegion region, float r,
                           float g, float b) {
        VC::ClearTexturePayload payload = ClearColor(texture, width, height, r, g, b, 1.0f);
        payload.region = region;
        std::vector<u64> list;
        Push(list, VC::Op::ClearTexture, payload, 0xF);
        Run(rig.context, rig.seq, std::move(list));
    };
    const auto copy = [&](const VC::CopyRegion& src_region, const VC::CopyRegion& dst_region,
                          u32 flags) {
        VC::CopyTextureToTexturePayload payload{};
        payload.src = {.serial = 10};
        payload.src_region = src_region;
        payload.dst = {.serial = 11};
        payload.dst_region = dst_region;
        payload.flags = flags;
        std::vector<u64> list;
        Push(list, VC::Op::CopyTextureToTexture, payload);
        Run(rig.context, rig.seq, std::move(list));
    };
    const auto texel = [](const std::vector<u8>& bytes, u32 x, u32 y, u32 width) {
        u32 word{};
        std::memcpy(&word, bytes.data() + (static_cast<size_t>(y) * width + x) * 4, 4);
        return word;
    };
    const auto check_pixel = [&](const std::vector<u8>& bytes, u32 x, u32 y, u32 width,
                                 u32 r, u32 g, u32 b) {
        const u32 word = texel(bytes, x, y, width);
        INFO("x=" << x << " y=" << y << " word=" << std::hex << word);
        CHECK((word & 0x3ff) == r);
        CHECK(((word >> 10) & 0x3ff) == g);
        CHECK(((word >> 20) & 0x3ff) == b);
        CHECK((word >> 30) == 3);
    };
    constexpr u32 LINEAR = static_cast<u32>(VC::NVNcopyFlags::LINEAR_FILTER_BIT);

    clear(10, 2, 2, {0, 0, 0, 2, 2, 1}, 1.0f, 0.0f, 0.0f);
    clear(11, 4, 4, {0, 0, 0, 4, 4, 1}, 0.0f, 0.0f, 1.0f);
    copy({0, 0, 0, 2, 2, 1}, {0, 0, 0, 4, 4, 1}, LINEAR);
    CHECK(rig.context.Stats().ops_failed == 0);
    CHECK(rig.context.Stats().ops_unsupported == 0);
    std::vector<u8> bytes = rig.Read(11, 4, 4);
    for (u32 y = 0; y < 4; ++y) {
        for (u32 x = 0; x < 4; ++x) {
            check_pixel(bytes, x, y, 4, 1023, 0, 0);
        }
    }

    clear(10, 2, 2, {1, 0, 0, 1, 2, 1}, 0.0f, 1.0f, 0.0f);
    clear(11, 4, 4, {0, 0, 0, 4, 4, 1}, 0.0f, 0.0f, 1.0f);
    copy({0, 0, 0, 2, 2, 1}, {1, 1, 0, 3, 3, 1}, 0);
    bytes = rig.Read(11, 4, 4);
    for (u32 y = 0; y < 4; ++y) {
        for (u32 x = 0; x < 4; ++x) {
            if (x == 0 || y == 0) {
                check_pixel(bytes, x, y, 4, 0, 0, 1023);
            } else if (x == 1) {
                check_pixel(bytes, x, y, 4, 1023, 0, 0);
            } else {
                check_pixel(bytes, x, y, 4, 0, 1023, 0);
            }
        }
    }
}

TEST_CASE("nvn memory: a scaled texture copy uses the texture view format over shared storage",
          "[nvn]") {
    auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    constexpr u32 NVN_FORMAT_RGB10A2 = 0x3D;
    Rig rig{*vulkan, true};
    rig.context.CreateTexture(MakeTexture(10, Rig::TEXTURE_POOL, 0, NVN_FORMAT_RGBA8, 2, 2));
    VC::TextureDesc view = MakeTexture(11, Rig::TEXTURE_POOL, 0, NVN_FORMAT_RGB10A2, 2, 2);
    view.view_of = 10;
    view.view.set_format = 1;
    view.view.format = NVN_FORMAT_RGB10A2;
    rig.context.CreateTexture(view);
    rig.context.CreateTexture(
        MakeTexture(12, Rig::TEXTURE_POOL, 0x10000, NVN_FORMAT_RGB10A2, 4, 4));
    std::vector<u64> clear;
    Push(clear, VC::Op::ClearTexture, ClearColor(10, 2, 2, 1.0f, 0.0f, 0.0f, 1.0f), 0xF);
    Run(rig.context, rig.seq, std::move(clear));

    VC::CopyTextureToTexturePayload payload{};
    payload.src = {.serial = 11};
    payload.src_region = {0, 0, 0, 2, 2, 1};
    payload.dst = {.serial = 12};
    payload.dst_region = {0, 0, 0, 4, 4, 1};
    payload.flags = static_cast<u32>(VC::NVNcopyFlags::LINEAR_FILTER_BIT);
    std::vector<u64> list;
    Push(list, VC::Op::CopyTextureToTexture, payload);
    Run(rig.context, rig.seq, std::move(list));
    CHECK(rig.context.Stats().ops_failed == 0);
    CHECK(rig.context.Stats().ops_unsupported == 0);
    const std::vector<u8> bytes = rig.Read(12, 4, 4);
    for (u32 i = 0; i < 16; ++i) {
        u32 word{};
        std::memcpy(&word, bytes.data() + i * 4, 4);
        INFO("texel " << i << " word=" << std::hex << word);
        CHECK((word & 0x3ff) == 255);
        CHECK(((word >> 10) & 0x3ff) == 0);
        CHECK(((word >> 20) & 0x3ff) == 1008);
        CHECK((word >> 30) == 3);
    }
}

TEST_CASE("nvn memory: a re-created texture over rewritten bytes sees the new bytes", "[nvn]") {
    auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    constexpr u32 SIZE = 16;
    Rig rig{*vulkan, true};
    Nvn::Storage reference = MakeStorage(NVN_FORMAT_RGBA8, SIZE, SIZE, 1,
                                         PixelFormat::A8B8G8R8_UNORM,
                                         VK_FORMAT_A8B8G8R8_UNORM_PACK32);
    const auto put = [&](u8 seed) {
        const std::vector<u8> texels = Gradient(SIZE, SIZE, seed);
        const std::vector<u8> guest = SwizzleLevel0(reference, texels, 4, SIZE, SIZE);
        std::memcpy(rig.texture_bytes, guest.data(), guest.size());
        return texels;
    };
    rig.context.CreateTexture(MakeTexture(10, Rig::TEXTURE_POOL, 0, NVN_FORMAT_RGBA8, SIZE, SIZE));
    const std::vector<u8> first = put(1);
    REQUIRE(rig.Read(10, SIZE, SIZE) == first);
    std::vector<u8> expected = put(2);
    rig.context.Destroy(10);
    rig.context.CreateTexture(MakeTexture(11, Rig::TEXTURE_POOL, 0, NVN_FORMAT_RGBA8, SIZE, SIZE));
    REQUIRE(rig.Read(11, SIZE, SIZE) == expected);
    REQUIRE(rig.context.Stats().storages_reused == 1);

    std::vector<u64> list;
    Push(list, VC::Op::ClearTexture, ClearColor(11, SIZE, SIZE, 0.0f, 1.0f, 0.0f, 1.0f), 0xF);
    Run(rig.context, rig.seq, std::move(list));
    rig.context.Destroy(11);
    expected = put(3);
    rig.context.CreateTexture(MakeTexture(12, Rig::TEXTURE_POOL, 0, NVN_FORMAT_RGBA8, SIZE, SIZE));
    rig.context.NotifyTextureWritten(12);
    REQUIRE(rig.Read(12, SIZE, SIZE) == expected);
    REQUIRE(rig.context.Stats().storages_reused == 2);
}

TEST_CASE("nvn memory: textures over the same bytes reuse one image", "[nvn]") {
    auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    constexpr u32 SIZE = 64;
    Rig rig{*vulkan, true};
    std::vector<u64> list;
    for (u64 frame = 0; frame < 20; ++frame) {
        rig.context.CreateTexture(
            MakeTexture(100 + frame, Rig::TEXTURE_POOL, 0x10000, NVN_FORMAT_RGBA8, SIZE, SIZE));
        std::vector<u64> frame_list;
        const float v = static_cast<float>(frame) / 32.0f;
        Push(frame_list, VC::Op::ClearTexture, ClearColor(100 + frame, SIZE, SIZE, v, 0, 0, 1), 0xF);
        Run(rig.context, rig.seq, std::move(frame_list));
        rig.context.Destroy(100 + frame);
    }
    std::vector<u64> empty;
    Run(rig.context, rig.seq, std::move(empty));
    const Nvn::ContextStats stats = rig.context.Stats();
    REQUIRE(stats.textures_created == 20);
    REQUIRE(stats.storages_created == 1);
    REQUIRE(stats.storages_reused == 19);
    REQUIRE(stats.alias_unsupported == 0);
    REQUIRE(stats.ops_failed == 0);
}

TEST_CASE("nvn memory: a render target the GPU wrote again is dropped over the budget and its "
          "bytes survive",
          "[nvn]") {
    auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    constexpr u32 WIDTH = 64;
    constexpr u32 SHORT = 128;
    constexpr u32 TALL = 136;
    REQUIRE(Nvn::ComputeTextureLayout({.target = 1, .format = NVN_FORMAT_RGBA8, .flags = 0,
                                       .samples = 0, .width = WIDTH, .height = SHORT, .depth = 1,
                                       .levels = 1, .stride = 0, .pkg_block_h = 0})
                .tile_h ==
            Nvn::ComputeTextureLayout({.target = 1, .format = NVN_FORMAT_RGBA8, .flags = 0,
                                       .samples = 0, .width = WIDTH, .height = TALL, .depth = 1,
                                       .levels = 1, .stride = 0, .pkg_block_h = 0})
                .tile_h);
    Rig rig{*vulkan, true, POOL_CPU_CACHED, 40_KiB};
    rig.Paint(10, 0, WIDTH, SHORT, 1.0f, 0.0f, 0.0f);
    rig.Paint(11, 0, WIDTH, TALL, 0.0f, 1.0f, 0.0f);
    REQUIRE(rig.context.Stats().storages_evicted == 0);
    rig.Paint(12, 1_MiB, WIDTH, 64, 0.0f, 0.0f, 1.0f);
    Nvn::ContextStats stats = rig.context.Stats();
    REQUIRE(stats.storages_evicted == 1);
    REQUIRE(stats.storages_superseded_evicted == 1);
    const u64 created = stats.storages_created;
    const u64 cache_bytes = stats.storage_cache_bytes;
    rig.context.CreateTexture(MakeTexture(13, Rig::TEXTURE_POOL, 0, NVN_FORMAT_RGBA8, WIDTH, SHORT));
    REQUIRE(AllTexels(rig.Read(13, WIDTH, SHORT), 0, 255, 0, 255));
    stats = rig.context.Stats();
    REQUIRE(stats.storages_created == created + 1);
    REQUIRE(stats.storage_cache_bytes > cache_bytes);
    REQUIRE(stats.alias_unsupported == 0);
    REQUIRE(stats.ops_failed == 0);
}

TEST_CASE("nvn memory: GPU-written storages nothing replaced stay over the budget", "[nvn]") {
    auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    constexpr u32 SIZE = 64;
    Rig rig{*vulkan, true, POOL_CPU_CACHED, 40_KiB};
    for (u64 i = 0; i < 4; ++i) {
        rig.Paint(20 + i, i * 256_KiB, SIZE, SIZE, i % 2 == 0 ? 0.0f : 1.0f, 0.0f, 1.0f);
    }
    Nvn::ContextStats stats = rig.context.Stats();
    REQUIRE(stats.storages_created == 4);
    REQUIRE(stats.storages_evicted == 0);
    REQUIRE(stats.storage_cache_bytes == 4u * SIZE * SIZE * 4);
    rig.context.CreateTexture(MakeTexture(30, Rig::TEXTURE_POOL, 256_KiB, NVN_FORMAT_RGBA8, SIZE, SIZE));
    REQUIRE(AllTexels(rig.Read(30, SIZE, SIZE), 255, 0, 255, 255));
    stats = rig.context.Stats();
    REQUIRE(stats.storages_created == 4);
    REQUIRE(stats.storages_reused == 1);
}

TEST_CASE("nvn memory: an idle render target of guest bytes ages out and uploads them again",
          "[nvn]") {
    auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    constexpr u32 SIZE = 32;
    const bool legacy = GENERATE(false, true);
    Rig rig{*vulkan, true, POOL_CPU_CACHED, {}, 1, legacy};
    Nvn::Storage reference = MakeStorage(NVN_FORMAT_RGBA8, SIZE, SIZE, 1,
                                         PixelFormat::A8B8G8R8_UNORM,
                                         VK_FORMAT_A8B8G8R8_UNORM_PACK32);
    const std::vector<u8> texels = Gradient(SIZE, SIZE, 7);
    const std::vector<u8> guest = SwizzleLevel0(reference, texels, 4, SIZE, SIZE);
    std::memcpy(rig.texture_bytes, guest.data(), guest.size());
    rig.context.CreateTexture(MakeTexture(10, Rig::TEXTURE_POOL, 0, NVN_FORMAT_RGBA8, SIZE, SIZE));
    REQUIRE(rig.Read(10, SIZE, SIZE) == texels);
    rig.context.Destroy(10);
    rig.Settle();
    REQUIRE(rig.context.Stats().storage_cache_bytes == SIZE * SIZE * 4);
    rig.PresentNothing(2);
    Nvn::ContextStats stats = rig.context.Stats();
    if (legacy) {
        REQUIRE(stats.storages_evicted == 0);
        REQUIRE(stats.storage_cache_bytes == SIZE * SIZE * 4);
        return;
    }
    REQUIRE(stats.storages_evicted == 1);
    REQUIRE(stats.storages_aged_evicted == 1);
    REQUIRE(stats.storage_cache_bytes == 0);
    rig.context.CreateTexture(MakeTexture(11, Rig::TEXTURE_POOL, 0, NVN_FORMAT_RGBA8, SIZE, SIZE));
    REQUIRE(rig.Read(11, SIZE, SIZE) == texels);
    stats = rig.context.Stats();
    REQUIRE(stats.storages_created == 2);
    REQUIRE(stats.ops_failed == 0);
}

TEST_CASE("nvn memory: an idle GPU-written render target ages out only when it was replaced",
          "[nvn]") {
    auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    constexpr u32 WIDTH = 64;
    constexpr u32 SHORT = 128;
    constexpr u32 TALL = 136;
    Rig rig{*vulkan, true, POOL_CPU_CACHED, {}, 1};
    rig.Paint(10, 0, WIDTH, SHORT, 1.0f, 0.0f, 0.0f);
    rig.Paint(11, 0, WIDTH, TALL, 0.0f, 1.0f, 0.0f);
    rig.Paint(12, 1_MiB, WIDTH, 64, 0.0f, 0.0f, 1.0f);
    REQUIRE(rig.context.Stats().storages_evicted == 0);
    rig.PresentNothing(2);
    Nvn::ContextStats stats = rig.context.Stats();
    REQUIRE(stats.storages_evicted == 1);
    REQUIRE(stats.storages_aged_evicted == 1);
    REQUIRE(stats.storages_superseded_evicted == 1);
    REQUIRE(stats.storage_cache_bytes == (static_cast<u64>(TALL) + 64) * WIDTH * 4);
    rig.context.CreateTexture(MakeTexture(13, Rig::TEXTURE_POOL, 0, NVN_FORMAT_RGBA8, WIDTH, SHORT));
    REQUIRE(AllTexels(rig.Read(13, WIDTH, SHORT), 0, 255, 0, 255));
    rig.context.CreateTexture(MakeTexture(14, Rig::TEXTURE_POOL, 1_MiB, NVN_FORMAT_RGBA8, WIDTH, 64));
    REQUIRE(AllTexels(rig.Read(14, WIDTH, 64), 0, 0, 255, 255));
    stats = rig.context.Stats();
    REQUIRE(stats.alias_unsupported == 0);
    REQUIRE(stats.ops_failed == 0);
}

TEST_CASE("nvn memory: a storage a texture uses is not dropped even when a later write replaced it",
          "[nvn]") {
    auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    Rig rig{*vulkan, true, POOL_CPU_CACHED, 40_KiB};
    rig.context.CreateTexture(MakeTexture(10, Rig::TEXTURE_POOL, 0, NVN_FORMAT_RGBA8, 64, 128));
    std::vector<u64> list;
    Push(list, VC::Op::ClearTexture, ClearColor(10, 64, 128, 1.0f, 0.0f, 0.0f, 1.0f), 0xF);
    Run(rig.context, rig.seq, std::move(list));
    rig.Paint(11, 0, 64, 136, 0.0f, 1.0f, 0.0f);
    rig.Paint(12, 1_MiB, 64, 64, 0.0f, 0.0f, 1.0f);
    rig.Paint(13, 2_MiB, 64, 64, 0.0f, 0.0f, 1.0f);
    const Nvn::ContextStats stats = rig.context.Stats();
    REQUIRE(stats.storages_superseded_evicted == 0);
    REQUIRE(stats.storages_created == 4);
    REQUIRE(stats.storages_evicted == 0);
    REQUIRE(AllTexels(rig.Read(10, 64, 128), 0, 255, 0, 255));
}

TEST_CASE("nvn memory: render targets the game re-creates in ever other shapes stay bounded",
          "[nvn]") {
    auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    constexpr u32 WIDTH = 64;
    constexpr u32 FIRST = 128;
    constexpr u32 SHAPES = 24;
    constexpr u64 BUDGET = 64_KiB;
    Rig rig{*vulkan, true, POOL_CPU_CACHED, BUDGET};
    u64 largest = 0;
    for (u32 i = 0; i < SHAPES; ++i) {
        const u32 height = FIRST + 4 * i;
        rig.Paint(100 + i, 0, WIDTH, height, static_cast<float>(i) / SHAPES, 0.5f, 0.5f);
        largest = static_cast<u64>(WIDTH) * height * 4;
    }
    const Nvn::ContextStats stats = rig.context.Stats();
    REQUIRE(stats.storages_created == SHAPES);
    REQUIRE(stats.storages_superseded_evicted + 4 >= SHAPES);
    REQUIRE(stats.storage_cache_bytes <= 3 * largest);
    REQUIRE(stats.ops_failed == 0);
}

TEST_CASE("nvn memory: a texture pool's storages go with the pool", "[nvn]") {
    auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    Rig rig{*vulkan, true};
    u64 evicted = 0;
    for (u64 cycle = 0; cycle < 4; ++cycle) {
        const u64 pool = 60 + cycle;
        const u64 address = 0x3000'0000 + cycle * 0x10'0000;
        rig.memory.Add(address, 1_MiB);
        rig.context.CreatePool({.serial = pool, .guest_address = address, .size = 1_MiB,
                                .flags = POOL_CPU_CACHED});
        for (u64 i = 0; i < 8; ++i) {
            rig.Paint(1000 + cycle * 8 + i, i * 64_KiB, 64, 64, 0.5f, 0.5f, 0.5f, pool);
        }
        REQUIRE(rig.context.Stats().storage_cache_bytes == 8u * 64 * 64 * 4);
        rig.context.Destroy(pool);
        rig.Settle();
        const Nvn::ContextStats stats = rig.context.Stats();
        REQUIRE(stats.storage_cache_bytes == 0);
        REQUIRE(stats.storages_evicted == evicted + 8);
        evicted = stats.storages_evicted;
    }
}

TEST_CASE("nvn memory: a texture reads what an overlapping texture of another size wrote", "[nvn]") {
    auto vulkan = MakeHeadlessVulkan({.nvn_hle = true});
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    const bool allow_import = GENERATE(true, false);
    constexpr u32 WIDTH = 64;
    constexpr u32 TALL = 136;
    constexpr u32 SHORT = 128;
    const Nvn::TextureLayout tall = Nvn::ComputeTextureLayout(
        {.target = 1, .format = NVN_FORMAT_RGBA8, .flags = 0, .samples = 0, .width = WIDTH,
         .height = TALL, .depth = 1, .levels = 1, .stride = 0, .pkg_block_h = 0});
    const Nvn::TextureLayout shorter = Nvn::ComputeTextureLayout(
        {.target = 1, .format = NVN_FORMAT_RGBA8, .flags = 0, .samples = 0, .width = WIDTH,
         .height = SHORT, .depth = 1, .levels = 1, .stride = 0, .pkg_block_h = 0});
    REQUIRE(tall.tile_h == shorter.tile_h);

    Rig rig{*vulkan, allow_import};
    rig.context.CreateTexture(MakeTexture(10, Rig::TEXTURE_POOL, 0, NVN_FORMAT_RGBA8, WIDTH, TALL));
    rig.context.CreateTexture(MakeTexture(11, Rig::TEXTURE_POOL, 0, NVN_FORMAT_RGBA8, WIDTH, SHORT));
    std::vector<u64> list;
    Push(list, VC::Op::ClearTexture, ClearColor(10, WIDTH, TALL, 0.0f, 1.0f, 0.0f, 1.0f), 0xF);
    Run(rig.context, rig.seq, std::move(list));
    const std::vector<u8> seen = rig.Read(11, WIDTH, SHORT);
    size_t wrong = 0;
    for (size_t pixel = 0; pixel < static_cast<size_t>(WIDTH) * SHORT; ++pixel) {
        if (seen[pixel * 4 + 0] != 0 || seen[pixel * 4 + 1] != 255 || seen[pixel * 4 + 2] != 0 ||
            seen[pixel * 4 + 3] != 255) {
            ++wrong;
        }
    }
    REQUIRE(wrong == 0);
    const Nvn::ContextStats stats = rig.context.Stats();
    REQUIRE(stats.alias_transfers == 1);
    REQUIRE(stats.alias_unsupported == 0);
    REQUIRE(stats.storages_created == 2);
}

TEST_CASE("nvn memory: overlapping textures of other layouts exchange contents through the pool's bytes",
          "[nvn]") {
    auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    const bool can_transfer = Nvn::AliasTransferGpu::Supported(*vulkan->device);
    Rig rig{*vulkan, true};
    rig.context.CreateTexture(MakeTexture(10, Rig::TEXTURE_POOL, 0, NVN_FORMAT_RGBA8, 64, 64));
    rig.context.CreateTexture(MakeTexture(11, Rig::TEXTURE_POOL, 0, NVN_FORMAT_RGBA8, 32, 64));
    std::vector<u64> list;
    Push(list, VC::Op::ClearTexture, ClearColor(10, 64, 64, 1, 1, 1, 1), 0xF);
    Run(rig.context, rig.seq, std::move(list));
    const std::vector<u8> seen = rig.Read(11, 32, 64);
    const Nvn::ContextStats stats = rig.context.Stats();
    REQUIRE(stats.alias_unsupported == (can_transfer ? 0u : 1u));
    REQUIRE(stats.alias_byte_transfers == (can_transfer ? 1u : 0u));
    if (can_transfer) {
        CHECK(std::ranges::all_of(seen, [](u8 byte) { return byte == 0xFF; }));
    }
    rig.Read(11, 32, 64);
    REQUIRE(rig.context.Stats().alias_unsupported == (can_transfer ? 0u : 1u));
    REQUIRE(rig.context.Stats().alias_byte_transfers == (can_transfer ? 1u : 0u));
}

TEST_CASE("nvn memory: a texture reads another shape's texels at the byte offsets its own layout "
          "gives them",
          "[nvn]") {
    auto vulkan = MakeHeadlessVulkan({.nvn_hle = true});
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    if (!Nvn::AliasTransferGpu::Supported(*vulkan->device)) {
        SKIP("no alias transfer shader on this device");
    }
    struct Shape {
        u32 width;
        u32 height;
    };
    const bool allow_import = GENERATE(true, false);
    const u32 writer_offset = GENERATE(0u, 0x8000u);
    const Shape shape = GENERATE(Shape{32, 64}, Shape{64, 96}, Shape{96, 64}, Shape{16, 128},
                                 Shape{128, 16}, Shape{20, 40}, Shape{64, 64}, Shape{64, 256},
                                 Shape{128, 256});
    constexpr u32 WIDTH = 64;
    constexpr u32 HEIGHT = 64;
    Rig rig{*vulkan, allow_import};
    Nvn::Storage writer = MakeStorage(NVN_FORMAT_RGBA8, WIDTH, HEIGHT, 1, PixelFormat::A8B8G8R8_UNORM,
                                      VK_FORMAT_A8B8G8R8_UNORM_PACK32);
    Nvn::Storage reader = MakeStorage(NVN_FORMAT_RGBA8, shape.width, shape.height, 1,
                                      PixelFormat::A8B8G8R8_UNORM,
                                      VK_FORMAT_A8B8G8R8_UNORM_PACK32);
    std::vector<u8> texels = Gradient(WIDTH, HEIGHT, 3);
    const std::vector<u8> gradient = SwizzleLevel0(writer, texels, 4, WIDTH, HEIGHT);
    std::memcpy(rig.texture_bytes + writer_offset, gradient.data(), gradient.size());
    rig.context.CreateTexture(
        MakeTexture(10, Rig::TEXTURE_POOL, writer_offset, NVN_FORMAT_RGBA8, WIDTH, HEIGHT));
    rig.context.CreateTexture(
        MakeTexture(11, Rig::TEXTURE_POOL, 0, NVN_FORMAT_RGBA8, shape.width, shape.height));
    VC::ClearTexturePayload clear = ClearColor(10, WIDTH, HEIGHT, 0.0f, 1.0f, 0.0f, 1.0f);
    clear.region = {8, 8, 0, 16, 16, 1};
    std::vector<u64> list;
    Push(list, VC::Op::ClearTexture, clear, 0xF);
    Run(rig.context, rig.seq, std::move(list));
    for (u32 y = 8; y < 24; ++y) {
        for (u32 x = 8; x < 24; ++x) {
            u8* p = texels.data() + (static_cast<size_t>(y) * WIDTH + x) * 4;
            p[0] = 0;
            p[1] = 255;
            p[2] = 0;
            p[3] = 255;
        }
    }
    const std::vector<u8> written = SwizzleLevel0(writer, texels, 4, WIDTH, HEIGHT);
    u32 tile_h = 0;
    u32 tile_d = 0;
    Nvn::TextureLevelTiles(reader.desc, 0, tile_h, tile_d);
    const size_t needed = Tegra::Texture::CalculateSize(true, 4, shape.width, shape.height, 1,
                                                        tile_h, tile_d);
    std::vector<u8> memory((std::max)(writer_offset + written.size(), needed), 0);
    std::memcpy(memory.data() + writer_offset, written.data(), written.size());
    std::vector<u8> expected(static_cast<size_t>(shape.width) * shape.height * 4);
    Tegra::Texture::UnswizzleTexture(expected, memory, 4, shape.width, shape.height, 1, tile_h,
                                     tile_d, 0, true);
    const std::vector<u8> seen = rig.Read(11, shape.width, shape.height);
    size_t wrong = 0;
    for (size_t i = 0; i < expected.size(); ++i) {
        wrong += seen[i] != expected[i];
    }
    REQUIRE(wrong == 0);
    REQUIRE(rig.context.Stats().alias_unsupported == 0);
}

TEST_CASE("nvn memory: virtual pool ranges resolve through MapVirtual", "[nvn]") {
    auto vulkan = MakeHeadlessVulkan({.nvn_hle = true});
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    const bool allow_import = GENERATE(true, false);
    constexpr u64 PHYSICAL_POOL = 5;
    constexpr u64 VIRTUAL_POOL = 6;
    constexpr u64 PHYSICAL_VA = 0x3000'0000;
    constexpr u64 VIRTUAL_VA = 0x7D00'0000'0000'0000ULL;
    Rig rig{*vulkan, allow_import};
    u8* physical = rig.memory.Add(PHYSICAL_VA, 1_MiB);
    for (size_t i = 0; i < 1_MiB; ++i) {
        physical[i] = static_cast<u8>(i * 31 + (i >> 8));
    }
    rig.context.CreatePool({.serial = PHYSICAL_POOL, .guest_address = PHYSICAL_VA, .size = 1_MiB,
                            .flags = POOL_CPU_CACHED});
    rig.context.CreatePool({.serial = VIRTUAL_POOL, .guest_address = VIRTUAL_VA, .size = 4_MiB,
                            .flags = POOL_VIRTUAL});
    rig.context.MapVirtual(VIRTUAL_POOL, {{0x10000, PHYSICAL_POOL, 0x2000, 0x4000},
                                           {0x14000, PHYSICAL_POOL, 0x6000, 0x4000}});
    std::vector<u64> list;
    VC::CopyBufferToBufferPayload copy{};
    copy.src = VIRTUAL_VA + 0x10000 + 0x3F00;
    copy.dst = Rig::BUFFER_POOL_VA;
    copy.size = 0x200;
    Push(list, VC::Op::CopyBufferToBuffer, copy);
    Run(rig.context, rig.seq, std::move(list));
    REQUIRE(std::memcmp(rig.readback, physical + 0x2000 + 0x3F00, 0x200) == 0);
    REQUIRE(rig.context.Stats().ops_failed == 0);
    REQUIRE(rig.context.Stats().pools_unsupported == 0);

    rig.context.MapVirtual(VIRTUAL_POOL, {{0x10000, PHYSICAL_POOL, 0x8000, 0x4000}});
    std::vector<u64> again;
    copy.src = VIRTUAL_VA + 0x10000 + 0x40;
    copy.size = 0x100;
    Push(again, VC::Op::CopyBufferToBuffer, copy);
    Run(rig.context, rig.seq, std::move(again));
    REQUIRE(std::memcmp(rig.readback, physical + 0x8000 + 0x40, 0x100) == 0);

    std::vector<u64> hole;
    copy.src = VIRTUAL_VA + 0x100000;
    Push(hole, VC::Op::CopyBufferToBuffer, copy);
    Run(rig.context, rig.seq, std::move(hole));
    REQUIRE(rig.context.Stats().virtual_unresolved == 1);
    REQUIRE(rig.context.Stats().ops_failed == 1);
}

TEST_CASE("nvn memory: a texture in a virtual pool reads the mapped bytes", "[nvn]") {
    auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    constexpr u64 PHYSICAL_POOL = 5;
    constexpr u64 VIRTUAL_POOL = 6;
    constexpr u64 PHYSICAL_VA = 0x3000'0000;
    constexpr u64 VIRTUAL_VA = 0x7D00'0000'0000'0000ULL;
    constexpr u32 SIZE = 32;
    Rig rig{*vulkan, true};
    u8* physical = rig.memory.Add(PHYSICAL_VA, 1_MiB);
    rig.context.CreatePool({.serial = PHYSICAL_POOL, .guest_address = PHYSICAL_VA, .size = 1_MiB,
                            .flags = POOL_CPU_CACHED});
    rig.context.CreatePool({.serial = VIRTUAL_POOL, .guest_address = VIRTUAL_VA, .size = 4_MiB,
                            .flags = POOL_VIRTUAL});
    Nvn::Storage reference = MakeStorage(NVN_FORMAT_RGBA8, SIZE, SIZE, 1,
                                         PixelFormat::A8B8G8R8_UNORM,
                                         VK_FORMAT_A8B8G8R8_UNORM_PACK32);
    const std::vector<u8> texels = Gradient(SIZE, SIZE, 5);
    const std::vector<u8> guest = SwizzleLevel0(reference, texels, 4, SIZE, SIZE);
    REQUIRE(guest.size() <= 0x10000);
    std::memcpy(physical + 0x20000, guest.data(), guest.size());
    rig.context.MapVirtual(VIRTUAL_POOL, {{0x30000, PHYSICAL_POOL, 0x20000, 0x10000}});
    rig.context.CreateTexture(MakeTexture(10, VIRTUAL_POOL, 0x30000, NVN_FORMAT_RGBA8, SIZE, SIZE));
    REQUIRE(rig.Read(10, SIZE, SIZE) == texels);

    const std::vector<u8> other = Gradient(SIZE, SIZE, 77);
    const std::vector<u8> other_guest = SwizzleLevel0(reference, other, 4, SIZE, SIZE);
    std::memcpy(physical + 0x50000, other_guest.data(), other_guest.size());
    rig.context.MapVirtual(VIRTUAL_POOL, {{0x30000, PHYSICAL_POOL, 0x50000, 0x10000}});
    REQUIRE(rig.Read(10, SIZE, SIZE) == other);
    REQUIRE(rig.context.Stats().pools_unsupported == 0);
}

TEST_CASE("nvn memory: a large sparse texture is bound and uploaded tile by tile", "[nvn][mkw]") {
    auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    if (!vulkan->device->IsSparseResidencyImageSupported(VK_IMAGE_TYPE_2D) ||
        !vulkan->device->CanUseUnbackedSparseImages()) {
        SKIP("no sparse residency images");
    }
    constexpr u64 PHYSICAL_POOL = 5;
    constexpr u64 VIRTUAL_POOL = 6;
    constexpr u64 PHYSICAL_VA = 0x3000'0000;
    constexpr u64 VIRTUAL_VA = 0x7D00'0000'0000'0000ULL;
    constexpr u32 NVN_FORMAT_R8 = 0x01;
    constexpr u32 WIDTH = 4096;
    constexpr u32 HEIGHT = 2048;
    constexpr u64 TILE = 0x10000;
    const bool mario_kart_world = GENERATE(false, true);
    Rig rig{*vulkan, true};
    rig.context.SetTitleId(mario_kart_world ? Settings::MarioKartWorldProgramId
                                            : Settings::OcarinaOfTimeProgramId);
    u8* physical = rig.memory.Add(PHYSICAL_VA, 1_MiB);
    rig.context.CreatePool({.serial = PHYSICAL_POOL, .guest_address = PHYSICAL_VA, .size = 1_MiB,
                            .flags = POOL_CPU_CACHED});
    rig.context.CreatePool({.serial = VIRTUAL_POOL, .guest_address = VIRTUAL_VA, .size = 16_MiB,
                            .flags = POOL_VIRTUAL});
    VC::TextureDesc desc = MakeTexture(10, VIRTUAL_POOL, 0, NVN_FORMAT_R8, WIDTH, HEIGHT);
    desc.flags = 0x20;
    rig.context.CreateTexture(desc);

    Nvn::Storage reference = MakeStorage(NVN_FORMAT_R8, 256, 256, 1, PixelFormat::R8_UNORM,
                                         VK_FORMAT_R8_UNORM);
    const auto tile_texels = [](u8 seed) {
        std::vector<u8> texels(256 * 256);
        for (u32 i = 0; i < texels.size(); ++i) {
            texels[i] = static_cast<u8>(i * 31 + (i >> 8) * 7 + seed);
        }
        return texels;
    };
    const auto put_tile = [&](u64 physical_offset, const std::vector<u8>& texels) {
        std::vector<u8> guest(TILE, 0);
        Tegra::Texture::SwizzleTexture(guest, texels, 1, 256, 256, 1, 5, 0, 0, true);
        std::memcpy(physical + physical_offset, guest.data(), guest.size());
    };
    const auto read_tile = [&](u32 x, u32 y, u64 texture = 10) {
        std::memset(rig.readback, 0xCD, 256 * 256);
        VC::CopyBufferTexturePayload copy{};
        copy.buffer = Rig::BUFFER_POOL_VA;
        copy.texture = {.serial = texture, .level = 0, .layer = 0};
        copy.region = {static_cast<s32>(x * 256), static_cast<s32>(y * 256), 0, 256, 256, 1};
        std::vector<u64> list;
        Push(list, VC::Op::CopyTextureToBuffer, copy);
        Run(rig.context, rig.seq, std::move(list));
        return std::vector<u8>(rig.readback, rig.readback + 256 * 256);
    };

    const std::vector<u8> a = tile_texels(1);
    const std::vector<u8> b = tile_texels(2);
    const std::vector<u8> c = tile_texels(3);
    put_tile(0x10000, a);
    put_tile(0x20000, b);
    put_tile(0x30000, c);
    rig.context.MapVirtual(VIRTUAL_POOL, {{0, PHYSICAL_POOL, 0x10000, TILE},
                                          {17 * TILE, PHYSICAL_POOL, 0x20000, TILE}});
    REQUIRE(read_tile(0, 0) == a);
    REQUIRE(read_tile(1, 1) == b);
    REQUIRE(read_tile(5, 0) == std::vector<u8>(256 * 256, 0));
    Nvn::ContextStats stats = rig.context.Stats();
    CHECK(stats.pools_unsupported == 0);
    CHECK(stats.virtual_sparse_binds >= 2);
    CHECK(stats.uploads == 2);
    CHECK(stats.upload_bytes == 2 * TILE);

    u64 checks = stats.sparse_write_pool_checks;
    rig.context.NotifyCpuWrite(Rig::BUFFER_POOL_VA, TILE);
    Run(rig.context, rig.seq, {});
    CHECK(rig.context.Stats().sparse_write_pool_checks == checks);

    rig.context.MapVirtual(VIRTUAL_POOL, {{0, PHYSICAL_POOL, 0x10000, TILE}});
    REQUIRE(read_tile(0, 0) == a);
    CHECK(rig.context.Stats().uploads == 2);

    rig.context.MapVirtual(VIRTUAL_POOL, {{0, PHYSICAL_POOL, 0x30000, TILE}});
    REQUIRE(read_tile(0, 0) == c);
    REQUIRE(read_tile(1, 1) == b);
    CHECK(rig.context.Stats().uploads == 3);

    const std::vector<u8> d = tile_texels(4);
    put_tile(0x20000, d);
    checks = rig.context.Stats().sparse_write_pool_checks;
    rig.context.NotifyCpuWrite(PHYSICAL_VA + 0x20000, TILE);
    REQUIRE(read_tile(1, 1) == d);
    CHECK(rig.context.Stats().uploads == 4);
    CHECK(rig.context.Stats().sparse_write_pool_checks == checks + 1);

    rig.context.MapVirtual(VIRTUAL_POOL, {{17 * TILE, 0, 0, TILE}});
    REQUIRE(read_tile(1, 1) == std::vector<u8>(256 * 256, 0));
    REQUIRE(read_tile(0, 0) == c);
    CHECK(rig.context.Stats().uploads == 4);

    constexpr u64 ALIAS_POOL = 7;
    rig.context.CreatePool({.serial = ALIAS_POOL,
                            .guest_address = PHYSICAL_VA + 0x30000,
                            .size = TILE,
                            .flags = POOL_CPU_CACHED});
    if (mario_kart_world) {
        put_tile(0x30000, b);
        rig.context.NotifyCpuWrite(PHYSICAL_VA + 0x30000, TILE);
        REQUIRE(read_tile(0, 0) == b);
        put_tile(0x30000, c);
        rig.context.NotifyCpuWrite(PHYSICAL_VA + 0x30000, TILE);
        REQUIRE(read_tile(0, 0) == c);
    }
    const auto before_alias = rig.context.Stats().uploads;
    rig.context.MapVirtual(VIRTUAL_POOL, {{0, ALIAS_POOL, 0, TILE}});
    REQUIRE(read_tile(0, 0) == c);
    CHECK(rig.context.Stats().uploads == before_alias + (mario_kart_world ? 0u : 1u));

    put_tile(0x30000, a);
    rig.context.NotifyHostWrite(PHYSICAL_VA + 0x30000, TILE);
    REQUIRE(read_tile(0, 0) == a);
    checks = rig.context.Stats().sparse_write_pool_checks;
    rig.context.NotifyCpuWrite(PHYSICAL_VA + 0x10000, TILE);
    Run(rig.context, rig.seq, {});
    CHECK(rig.context.Stats().sparse_write_pool_checks == checks);

    constexpr u64 SECOND_VIRTUAL_POOL = 8;
    rig.context.CreatePool({.serial = SECOND_VIRTUAL_POOL,
                            .guest_address = VIRTUAL_VA + 32_MiB,
                            .size = 16_MiB,
                            .flags = POOL_VIRTUAL});
    rig.context.MapVirtual(SECOND_VIRTUAL_POOL, {{0, ALIAS_POOL, 0, TILE}});
    rig.context.NotifyCpuWrite(PHYSICAL_VA + 0x30000, TILE);
    Run(rig.context, rig.seq, {});
    desc.serial = 11;
    desc.pool_serial = SECOND_VIRTUAL_POOL;
    rig.context.CreateTexture(desc);
    REQUIRE(read_tile(0, 0, 11) == a);

    put_tile(0x30000, b);
    checks = rig.context.Stats().sparse_write_pool_checks;
    rig.context.NotifyCpuWrite(PHYSICAL_VA + 0x30000, TILE);
    REQUIRE(read_tile(0, 0) == b);
    REQUIRE(read_tile(0, 0, 11) == b);
    CHECK(rig.context.Stats().sparse_write_pool_checks == checks + 2);

    rig.context.Destroy(11);
    rig.context.Destroy(SECOND_VIRTUAL_POOL);
    put_tile(0x30000, c);
    checks = rig.context.Stats().sparse_write_pool_checks;
    rig.context.NotifyCpuWrite(PHYSICAL_VA + 0x30000, TILE);
    REQUIRE(read_tile(0, 0) == c);
    CHECK(rig.context.Stats().sparse_write_pool_checks == checks + 1);
}

TEST_CASE("nvn save state: a texture written in one level keeps loading the others", "[nvn]") {
    auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    constexpr u32 SIZE = 64;
    constexpr u64 OFFSET = 0x10000;
    constexpr size_t LEVEL_BYTES = static_cast<size_t>(SIZE) * SIZE * 4;
    const auto create = [&](Rig& rig) {
        std::memset(rig.texture_bytes + OFFSET, 0x11, 2 * LEVEL_BYTES);
        rig.context.CreateTexture(
            MakeTexture(10, Rig::TEXTURE_POOL, 0, NVN_FORMAT_RGBA8, SIZE / 2, SIZE / 2));
        VC::TextureDesc streamed =
            MakeTexture(11, Rig::TEXTURE_POOL, OFFSET, NVN_FORMAT_RGBA8, SIZE, SIZE);
        streamed.levels = 2;
        rig.context.CreateTexture(streamed);
    };
    const auto read = [&](Rig& rig, u32 level) {
        const u32 size = SIZE >> level;
        VC::CopyBufferTexturePayload copy = CopyToBuffer(Rig::BUFFER_POOL_VA, 11, size, size);
        copy.texture.level = level;
        std::vector<u64> list;
        Push(list, VC::Op::CopyTextureToBuffer, copy);
        Run(rig.context, rig.seq, std::move(list));
        return std::vector<u8>(rig.readback, rig.readback + static_cast<size_t>(size) * size * 4);
    };
    std::vector<std::pair<VC::GpuContentHeader, std::vector<u8>>> blocks;
    {
        Rig rig{*vulkan, true};
        create(rig);
        VC::CopyTextureToTexturePayload copy{};
        copy.src = {.serial = 10};
        copy.dst = {.serial = 11, .level = 1};
        copy.src_region = {0, 0, 0, SIZE / 2, SIZE / 2, 1};
        copy.dst_region = copy.src_region;
        std::vector<u64> list;
        Push(list, VC::Op::ClearTexture, ClearColor(10, SIZE / 2, SIZE / 2, 1.0f, 0.0f, 0.0f, 1.0f),
             0xF);
        Push(list, VC::Op::CopyTextureToTexture, copy);
        Run(rig.context, rig.seq, std::move(list));
        VC::GpuContentStats stats{};
        REQUIRE(rig.context.CaptureGpuContents(
            [&](const VC::GpuContentHeader& header, std::span<const u8> bytes) {
                blocks.emplace_back(header, std::vector<u8>{bytes.begin(), bytes.end()});
                return true;
            },
            stats));
    }
    REQUIRE(blocks.size() == 2);
    Rig fresh{*vulkan, true};
    create(fresh);
    std::string reason;
    for (const auto& [header, bytes] : blocks) {
        CHECK(header.gpu_levels == (header.serial == 11 ? 2u : 0u));
        REQUIRE(fresh.context.RestoreGpuContents(header, bytes, reason) ==
                VC::GpuContentRestore::Restored);
    }
    CHECK(AllTexels(read(fresh, 0), 0x11, 0x11, 0x11, 0x11));
    CHECK(AllTexels(read(fresh, 1), 255, 0, 0, 255));
    std::memset(fresh.texture_bytes + OFFSET, 0x22, LEVEL_BYTES);
    fresh.PresentNothing(4);
    CHECK(AllTexels(read(fresh, 0), 0x22, 0x22, 0x22, 0x22));
    CHECK(AllTexels(read(fresh, 1), 255, 0, 0, 255));
    CHECK(fresh.context.Stats().ops_failed == 0);
}

TEST_CASE("nvn save state: an image the CPU overwrote does not return over newer textures",
          "[nvn]") {
    auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    constexpr u32 SIZE = 64;
    constexpr u64 OFFSET = 0x10000;
    constexpr size_t BYTES = static_cast<size_t>(SIZE) * SIZE * 4;
    const auto read = [&](Rig& rig, u64 serial, u32 height) {
        std::vector<u64> list;
        Push(list, VC::Op::CopyTextureToBuffer,
             CopyToBuffer(Rig::BUFFER_POOL_VA, serial, SIZE, height));
        Run(rig.context, rig.seq, std::move(list));
        return std::vector<u8>(rig.readback, rig.readback + static_cast<size_t>(SIZE) * height * 4);
    };
    const auto load_newer = [&](Rig& rig) {
        rig.context.CreateTexture(
            MakeTexture(11, Rig::TEXTURE_POOL, OFFSET, NVN_FORMAT_RGBA8, SIZE, SIZE / 2));
        return read(rig, 11, SIZE / 2);
    };
    const bool overwritten = GENERATE(false, true);
    CAPTURE(overwritten);
    std::vector<std::pair<VC::GpuContentHeader, std::vector<u8>>> blocks;
    Rig rig{*vulkan, true};
    std::memset(rig.texture_bytes + OFFSET, 0x11, BYTES);
    rig.context.CreateTexture(
        MakeTexture(10, Rig::TEXTURE_POOL, OFFSET, NVN_FORMAT_RGBA8, SIZE, SIZE));
    std::vector<u64> list;
    Push(list, VC::Op::ClearTexture, ClearColor(10, SIZE, SIZE, 1.0f, 0.0f, 0.0f, 1.0f), 0xF);
    Run(rig.context, rig.seq, std::move(list));
    if (overwritten) {
        std::memset(rig.texture_bytes + OFFSET, 0x22, BYTES);
    }
    VC::GpuContentStats stats{};
    REQUIRE(rig.context.CaptureGpuContents(
        [&](const VC::GpuContentHeader& header, std::span<const u8> bytes) {
            blocks.emplace_back(header, std::vector<u8>{bytes.begin(), bytes.end()});
            return true;
        },
        stats));
    REQUIRE(blocks.size() == 1);
    CHECK(blocks[0].first.guest_rewritten == (overwritten ? 1u : 0u));

    Rig fresh{*vulkan, true};
    std::memset(fresh.texture_bytes + OFFSET, overwritten ? 0x22 : 0x11, BYTES);
    fresh.context.CreateTexture(
        MakeTexture(10, Rig::TEXTURE_POOL, OFFSET, NVN_FORMAT_RGBA8, SIZE, SIZE));
    std::string reason;
    REQUIRE(fresh.context.RestoreGpuContents(blocks[0].first, blocks[0].second, reason) ==
            VC::GpuContentRestore::Restored);
    for (Rig* const each : {&rig, &fresh}) {
        const std::vector<u8> newer = load_newer(*each);
        if (overwritten) {
            CHECK(AllTexels(newer, 0x22, 0x22, 0x22, 0x22));
        } else {
            CHECK(AllTexels(newer, 255, 0, 0, 255));
        }
        CHECK(each->context.Stats().ops_failed == 0);
    }
}

TEST_CASE("nvn save state: GPU-written sparse tiles survive a load", "[nvn][mkw]") {
    auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    if (!vulkan->device->IsSparseResidencyImageSupported(VK_IMAGE_TYPE_2D) ||
        !vulkan->device->CanUseUnbackedSparseImages()) {
        SKIP("no sparse residency images");
    }
    constexpr u64 PHYSICAL_POOL = 5;
    constexpr u64 VIRTUAL_POOL = 6;
    constexpr u64 PHYSICAL_VA = 0x3000'0000;
    constexpr u64 VIRTUAL_VA = 0x7D00'0000'0000'0000ULL;
    constexpr u32 NVN_FORMAT_R8 = 0x01;
    constexpr u64 TILE = 0x10000;
    constexpr size_t TEXELS = 256 * 256;
    struct Block {
        VC::GpuContentHeader header;
        std::vector<u8> bytes;
    };
    const auto create = [&](Rig& rig) {
        rig.context.SetTitleId(Settings::MarioKartWorldProgramId);
        u8* const physical = rig.memory.Add(PHYSICAL_VA, 1_MiB);
        std::memset(physical, 0x11, 1_MiB);
        rig.context.CreatePool({.serial = PHYSICAL_POOL,
                                .guest_address = PHYSICAL_VA,
                                .size = 1_MiB,
                                .flags = POOL_CPU_CACHED});
        rig.context.CreatePool({.serial = VIRTUAL_POOL,
                                .guest_address = VIRTUAL_VA,
                                .size = 16_MiB,
                                .flags = POOL_VIRTUAL});
        VC::TextureDesc desc = MakeTexture(10, VIRTUAL_POOL, 0, NVN_FORMAT_R8, 4096, 2048);
        desc.flags = 0x20;
        rig.context.CreateTexture(desc);
        rig.context.MapVirtual(VIRTUAL_POOL, {{0, PHYSICAL_POOL, 0x10000, TILE},
                                              {17 * TILE, PHYSICAL_POOL, 0x20000, TILE}});
        return physical;
    };
    const auto copy_tile = [](Rig& rig, VC::Op op, u32 x, u32 y) {
        VC::CopyBufferTexturePayload copy{};
        copy.buffer = Rig::BUFFER_POOL_VA;
        copy.texture = {.serial = 10, .level = 0, .layer = 0};
        copy.region = {static_cast<s32>(x * 256), static_cast<s32>(y * 256), 0, 256, 256, 1};
        std::vector<u64> list;
        Push(list, op, copy);
        Run(rig.context, rig.seq, std::move(list));
    };
    const auto read_tile = [&](Rig& rig, u32 x, u32 y) {
        std::memset(rig.readback, 0xCD, TEXELS);
        copy_tile(rig, VC::Op::CopyTextureToBuffer, x, y);
        return std::vector<u8>(rig.readback, rig.readback + TEXELS);
    };
    std::vector<u8> drawn(TEXELS);
    for (size_t i = 0; i < drawn.size(); ++i) {
        drawn[i] = static_cast<u8>(i * 31 + (i >> 8) * 7 + 1);
    }
    const std::vector<u8> guest(TEXELS, 0x11);
    std::vector<Block> blocks;
    const auto restore = [&](Rig& rig) {
        std::string reason;
        for (const Block& block : blocks) {
            INFO(reason);
            REQUIRE(rig.context.RestoreGpuContents(block.header, block.bytes, reason) ==
                    VC::GpuContentRestore::Restored);
        }
    };

    Rig rig{*vulkan, true};
    u8* const physical = create(rig);
    REQUIRE(read_tile(rig, 1, 1) == guest);
    std::memcpy(rig.readback, drawn.data(), drawn.size());
    copy_tile(rig, VC::Op::CopyBufferToTexture, 0, 0);
    REQUIRE(read_tile(rig, 0, 0) == drawn);
    VC::GpuContentStats stats{};
    REQUIRE(rig.context.CaptureGpuContents(
        [&](const VC::GpuContentHeader& header, std::span<const u8> bytes) {
            if (header.kind == VC::GpuContentKind::SparseTiles) {
                blocks.push_back({header, {bytes.begin(), bytes.end()}});
            }
            return true;
        },
        stats));
    REQUIRE(blocks.size() == 1);
    CHECK(stats.sparse_textures == 1);
    CHECK(stats.sparse_tiles == 2);
    CHECK(stats.skipped_sparse == 0);

    rig.context.MapVirtual(VIRTUAL_POOL, {{0, PHYSICAL_POOL, 0x10000, TILE},
                                          {17 * TILE, PHYSICAL_POOL, 0x20000, TILE}});
    rig.context.NotifyCpuWrite(PHYSICAL_VA, 1_MiB);
    restore(rig);
    CHECK(read_tile(rig, 0, 0) == drawn);
    CHECK(read_tile(rig, 1, 1) == guest);

    Rig fresh{*vulkan, true};
    create(fresh);
    restore(fresh);
    CHECK(read_tile(fresh, 0, 0) == drawn);
    CHECK(read_tile(fresh, 1, 1) == guest);

    std::memset(physical + 0x20000, 0x33, TILE);
    size_t saved_tiles = 0;
    REQUIRE(rig.context.CaptureGpuContents(
        [&](const VC::GpuContentHeader& header, std::span<const u8> bytes) {
            if (header.kind == VC::GpuContentKind::SparseTiles) {
                VC::SparseTilesHeader units;
                std::memcpy(&units, bytes.data(), sizeof(units));
                saved_tiles += units.tiles;
            }
            return true;
        },
        stats));
    CHECK(saved_tiles == 1);

    std::string reason;
    Block unbound = blocks[0];
    const u32 unmapped_tile = 1;
    std::memcpy(unbound.bytes.data() + sizeof(VC::SparseTilesHeader) + sizeof(u32), &unmapped_tile,
                sizeof(unmapped_tile));
    CHECK(fresh.context.RestoreGpuContents(unbound.header, unbound.bytes, reason) ==
          VC::GpuContentRestore::Failed);
    CHECK(reason.find("no memory for 1 of its 2 tiles") != std::string::npos);
    CHECK(read_tile(fresh, 0, 0) == drawn);

    Block outside = blocks[0];
    const u32 bad_tile = 0xFFFF;
    std::memcpy(outside.bytes.data() + sizeof(VC::SparseTilesHeader), &bad_tile, sizeof(bad_tile));
    CHECK(fresh.context.RestoreGpuContents(outside.header, outside.bytes, reason) ==
          VC::GpuContentRestore::Failed);
    CHECK(fresh.context.Stats().ops_failed == 0);
}

TEST_CASE("MKW sparse row binds preserve distinct neighboring tiles", "[nvn][mkw][sparse]") {
    auto vulkan = MakeHeadlessVulkan();
    if (!vulkan || !vulkan->device->IsSparseResidencyImageSupported(VK_IMAGE_TYPE_2D) ||
        !vulkan->device->CanUseUnbackedSparseImages()) {
        SKIP("no sparse residency images");
    }
    constexpr u64 PHYSICAL_POOL = 5;
    constexpr u64 VIRTUAL_POOL = 6;
    constexpr u64 PHYSICAL_VA = 0x3000'0000;
    constexpr u64 VIRTUAL_VA = 0x7D00'0000'0000'0000ULL;
    constexpr u32 SIZE = 256;
    constexpr u64 TILE = 64_KiB;
    Rig rig{*vulkan, true};
    rig.context.SetTitleId(Settings::MarioKartWorldProgramId);
    u8* physical = rig.memory.Add(PHYSICAL_VA, 4 * TILE);
    rig.context.CreatePool({.serial = PHYSICAL_POOL,
                            .guest_address = PHYSICAL_VA,
                            .size = 4 * TILE,
                            .flags = POOL_CPU_CACHED});
    rig.context.CreatePool({.serial = VIRTUAL_POOL,
                            .guest_address = VIRTUAL_VA,
                            .size = 64_MiB,
                            .flags = POOL_VIRTUAL});
    VC::TextureDesc desc = MakeTexture(10, VIRTUAL_POOL, 0, 0x01, 8192, 8192);
    desc.flags = 0x20;
    rig.context.CreateTexture(desc);
    std::array<std::vector<u8>, 4> texels;
    for (u32 tile = 0; tile < texels.size(); ++tile) {
        auto& pixels = texels[tile];
        pixels.resize(TILE);
        for (u32 i = 0; i < pixels.size(); ++i) {
            pixels[i] = static_cast<u8>(i * 31 + (i >> 8) * 7 + tile * 43);
        }
        std::vector<u8> guest(TILE);
        Tegra::Texture::SwizzleTexture(guest, pixels, 1, SIZE, SIZE, 1, 5, 0, 0, true);
        std::memcpy(physical + tile * TILE, guest.data(), TILE);
    }
    const auto read = [&](u32 tile) {
        VC::CopyBufferTexturePayload copy{};
        copy.buffer = Rig::BUFFER_POOL_VA;
        copy.texture = {.serial = 10};
        copy.region = {static_cast<s32>(tile * SIZE), 0, 0, SIZE, SIZE, 1};
        std::vector<u64> list;
        Push(list, VC::Op::CopyTextureToBuffer, copy);
        Run(rig.context, rig.seq, std::move(list));
        return std::vector<u8>(rig.readback, rig.readback + TILE);
    };
    rig.context.MapVirtual(VIRTUAL_POOL, {{0, PHYSICAL_POOL, 0, 3 * TILE}});
    for (u32 tile = 0; tile < 3; ++tile) {
        CHECK(read(tile) == texels[tile]);
    }
    CHECK(rig.context.Stats().virtual_sparse_binds == 1);
    rig.context.MapVirtual(VIRTUAL_POOL, {{TILE, 0, 0, TILE}});
    CHECK(read(1) == std::vector<u8>(TILE, 0));
    CHECK(read(0) == texels[0]);
    CHECK(read(2) == texels[2]);
    rig.context.MapVirtual(VIRTUAL_POOL, {{TILE, PHYSICAL_POOL, 3 * TILE, TILE}});
    CHECK(read(1) == texels[3]);
    CHECK(read(2) == texels[2]);
    rig.context.MapVirtual(VIRTUAL_POOL, {{0, 0, 0, 3 * TILE}});
    for (u32 tile = 0; tile < 3; ++tile) {
        CHECK(read(tile) == std::vector<u8>(TILE, 0));
    }
    std::vector<VC::VirtualMapping> burst;
    constexpr u32 BURST_TILES = 384;
    for (u32 tile = 0; tile < BURST_TILES; ++tile) {
        burst.push_back({tile * TILE, PHYSICAL_POOL, (tile % 4) * TILE, TILE});
    }
    for (u32 refill = 0; refill < 2; ++refill) {
        rig.context.MapVirtual(VIRTUAL_POOL, std::vector<VC::VirtualMapping>{burst});
        CHECK(read(0) == texels[0]);
        CHECK(read(1) == texels[1]);
        CHECK(read(2) == texels[2]);
        rig.context.MapVirtual(VIRTUAL_POOL, {{0, 0, 0, BURST_TILES * TILE}});
        CHECK(read(0) == std::vector<u8>(TILE, 0));
    }
    CHECK(rig.context.Stats().ops_failed == 0);
    CHECK(rig.context.Stats().ops_unsupported == 0);
}

TEST_CASE("NVN sparse residency hands pending binds and page ownership to the GPU",
          "[nvn][sparse][nvn-sparse-bind-async]") {
    auto vulkan = MakeHeadlessVulkan();
    if (!vulkan || !vulkan->device->IsSparseBindingSupported() ||
        !vulkan->device->CanUseUnbackedSparseImages()) {
        SKIP("requires a sparse graphics queue");
    }
    auto& device = *vulkan->device;
    const VkDevice logical = *device.GetLogical();
    const auto signal = reinterpret_cast<PFN_vkSignalSemaphore>(
        device.GetDispatchLoader().vkGetDeviceProcAddr(logical, "vkSignalSemaphore"));
    REQUIRE(signal);
    const VkSemaphoreTypeCreateInfo timeline{
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
        .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE,
    };
    const auto gate = device.GetLogical().CreateSemaphore({
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
        .pNext = &timeline,
    });
    const VkSemaphoreSignalInfo release{
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO,
        .semaphore = *gate,
        .value = 1,
    };
    Nvn::Context::Impl impl(device, vulkan->submit_mutex, nullptr, {.background_backing = false});
    impl.last_replay_submit_semaphore = *gate;
    impl.last_replay_submit_value = 1;
    impl.sparse_pages =
        std::make_shared<Nvn::SparsePagePool>(*impl.allocator, Nvn::SparsePagePool::PageBytes);
    const u32 detached = impl.sparse_pages->Allocate(~0u);
    REQUIRE(detached != Nvn::SparsePagePool::NoPage);
    auto storage = std::make_shared<Nvn::Storage>();
    const std::weak_ptr<Nvn::Storage> image_reference = storage;
    bool queued = false;
    const VkBindSparseInfo bind{.sType = VK_STRUCTURE_TYPE_BIND_SPARSE_INFO};
    auto submitted = std::async(std::launch::async, [&] {
        return impl.SubmitSparseBind(bind, std::move(storage), std::span{&detached, 1}, 0, queued);
    });
    if (submitted.wait_for(2s) != std::future_status::ready) {
        static_cast<void>(signal(logical, &release));
        FAIL("residency submit blocked waiting for an unsignalled GPU dependency");
    }
    const VkResult accepted = submitted.get();
    std::future<void> immediate;
    bool released = false;
    SCOPE_EXIT {
        if (!released) {
            static_cast<void>(signal(logical, &release));
        }
    };
    REQUIRE(accepted == VK_SUCCESS);
    REQUIRE(queued);
    impl.RetireSparseBinds();
    CHECK_FALSE(image_reference.expired());
    CHECK(impl.sparse_pages->UsedBytes() == Nvn::SparsePagePool::PageBytes);
    CHECK(impl.SparseSubmitWait().second > 0u);

    immediate = std::async(std::launch::async, [&] {
        impl.ImmediateSubmit([](Vulkan::vk::CommandBuffer) {});
    });
    CHECK(immediate.wait_for(20ms) == std::future_status::timeout);
    const VkResult signalled = signal(logical, &release);
    released = signalled == VK_SUCCESS;
    immediate.get();
    REQUIRE(signalled == VK_SUCCESS);
    impl.RetireSparseBinds();
    CHECK(image_reference.expired());
    CHECK(impl.sparse_pages->UsedBytes() == 0u);
    CHECK(impl.SparseSubmitWait().second == 0u);
}

TEST_CASE("NVN sparse binds of one image queue behind each other without a CPU wait",
          "[nvn][sparse][nvn-sparse-bind-async]") {
    auto vulkan = MakeHeadlessVulkan();
    if (!vulkan || !vulkan->device->IsSparseBindingSupported() ||
        !vulkan->device->CanUseUnbackedSparseImages()) {
        SKIP("requires a sparse graphics queue");
    }
    auto& device = *vulkan->device;
    const VkDevice logical = *device.GetLogical();
    const auto signal = reinterpret_cast<PFN_vkSignalSemaphore>(
        device.GetDispatchLoader().vkGetDeviceProcAddr(logical, "vkSignalSemaphore"));
    REQUIRE(signal);
    const VkSemaphoreTypeCreateInfo timeline{
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
        .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE,
    };
    const auto gate = device.GetLogical().CreateSemaphore({
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
        .pNext = &timeline,
    });
    const VkSemaphoreSignalInfo release{
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO,
        .semaphore = *gate,
        .value = 1,
    };
    Nvn::Context::Impl impl(device, vulkan->submit_mutex, nullptr, {.background_backing = false});
    impl.last_replay_submit_semaphore = *gate;
    impl.last_replay_submit_value = 1;
    impl.sparse_pages =
        std::make_shared<Nvn::SparsePagePool>(*impl.allocator, Nvn::SparsePagePool::PageBytes);
    const u32 detached = impl.sparse_pages->Allocate(~0u);
    REQUIRE(detached != Nvn::SparsePagePool::NoPage);
    auto storage = std::make_shared<Nvn::Storage>();
    const std::weak_ptr<Nvn::Storage> image_reference = storage;
    const VkBindSparseInfo bind{.sType = VK_STRUCTURE_TYPE_BIND_SPARSE_INFO};
    constexpr size_t BINDS = 4;
    std::array<VkResult, BINDS> results{};
    std::array<u8, BINDS> queued{};
    auto submitted = std::async(std::launch::async, [&] {
        for (size_t i = 0; i < BINDS; ++i) {
            bool accepted = false;
            const std::span<const u32> pages{&detached, i == 0 ? size_t{1} : size_t{0}};
            results[i] = impl.SubmitSparseBind(bind, storage, pages, 0, accepted);
            queued[i] = accepted;
        }
    });
    const bool prompt = submitted.wait_for(2s) == std::future_status::ready;
    const u64 used_while_pending = prompt ? impl.sparse_pages->UsedBytes() : 0;
    const size_t pending = prompt ? impl.sparse_bind_flights.size() : 0;
    const VkResult signalled = signal(logical, &release);
    submitted.get();
    REQUIRE(signalled == VK_SUCCESS);
    REQUIRE(prompt);
    storage.reset();
    for (size_t i = 0; i < BINDS; ++i) {
        CHECK(results[i] == VK_SUCCESS);
        CHECK(queued[i] == 1);
    }
    CHECK(pending == BINDS);
    CHECK(used_while_pending == Nvn::SparsePagePool::PageBytes);
    impl.ImmediateSubmit([](Vulkan::vk::CommandBuffer) {});
    impl.RetireSparseBinds();
    CHECK(impl.sparse_bind_flights.empty());
    CHECK(image_reference.expired());
    CHECK(impl.sparse_pages->UsedBytes() == 0u);
}

TEST_CASE("NVN sparse bind rejection publishes no timeline dependency",
          "[nvn][sparse][nvn-sparse-bind-async]") {
    auto vulkan = MakeHeadlessVulkan();
    if (!vulkan || !vulkan->device->IsSparseBindingSupported() ||
        !vulkan->device->CanUseUnbackedSparseImages()) {
        SKIP("requires a sparse graphics queue");
    }
    struct RejectSparseBind {
        static VKAPI_ATTR VkResult VKAPI_CALL Bind(VkQueue, u32, const VkBindSparseInfo*, VkFence) {
            return VK_ERROR_OUT_OF_HOST_MEMORY;
        }
    };
    auto& device = *vulkan->device;
    auto& dispatch = const_cast<Vulkan::vk::DeviceDispatch&>(device.GetDispatchLoader());
    const auto bind_sparse = std::exchange(dispatch.vkQueueBindSparse, RejectSparseBind::Bind);
    SCOPE_EXIT { dispatch.vkQueueBindSparse = bind_sparse; };
    Nvn::Context::Impl impl(device, vulkan->submit_mutex, nullptr, {.background_backing = false});
    const auto storage = std::make_shared<Nvn::Storage>();
    bool queued = true;
    const VkBindSparseInfo bind{.sType = VK_STRUCTURE_TYPE_BIND_SPARSE_INFO};
    CHECK(impl.SubmitSparseBind(bind, storage, {}, 0, queued) == VK_ERROR_OUT_OF_HOST_MEMORY);
    CHECK_FALSE(queued);
    CHECK(impl.sparse_bind_flights.empty());
    CHECK(impl.SparseSubmitWait().second == 0u);
}

TEST_CASE("MKW BC3: large atlas residency fits a constrained device heap",
          "[.vram-stress]") {
    auto vulkan = MakeHeadlessVulkan();
    REQUIRE(vulkan);
    REQUIRE_FALSE(vulkan->device->IsOptimalAstcSupported());
    const u64 budget = vulkan->device->GetDeviceMemoryBudget();
    REQUIRE(budget <= 12_GiB);
    INFO("device budget MiB " << (budget >> 20));
    Nvn::Context::Impl impl(*vulkan->device, vulkan->submit_mutex, nullptr,
                            {.background_backing = false, .vma_device_strict = true});
    impl.mario_kart_world = true;
    impl.astc_standin = Nvn::AstcStandin::Bc3;
    REQUIRE(impl.MkwBc3AtlasSupported());
    std::vector<Vulkan::vk::Buffer> pressure;
    for (u32 i = 0; i < 4; ++i) {
        pressure.push_back(impl.CreateHostBuffer(1_GiB, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                                 Vulkan::MemoryUsage::DeviceLocal,
                                                 Vulkan::AllocationKind::PoolBuffer));
        REQUIRE(pressure.back());
    }
    constexpr u64 VIRTUAL_BYTES = 2_GiB;
    impl.CreatePoolNow({.serial = 6,
                        .guest_address = 0x7D00'0000'0000'0000ULL,
                        .size = VIRTUAL_BYTES,
                        .flags = POOL_VIRTUAL});
    VC::TextureDesc desc = MakeTexture(10, 6, 0, 0x80, 8192, 8192);
    desc.target = 4;
    desc.depth = 68;
    desc.flags = 0x20;
    desc.levels = 14;
    auto texture = impl.BuildTexture(desc);
    REQUIRE(texture);
    auto& storage = *texture->storage;
    REQUIRE(storage.host.format == VK_FORMAT_BC3_UNORM_BLOCK);
    REQUIRE(storage.extent.width == 8192);
    REQUIRE(storage.layers == 68);
    REQUIRE(storage.sparse);
    REQUIRE(impl.EnsureImage(storage));
    REQUIRE(storage.sparse);
    auto& sparse = *storage.sparse;
    const auto& layout = sparse.Layout();
    Nvn::SparseBacking::Uploads uploads;
    REQUIRE(sparse.Prepare(impl, storage, uploads));
    const u64 tail_backing = sparse.BoundBytes();
    const u64 tail_binds = impl.stats.virtual_sparse_binds.load();
    CHECK(tail_backing > 0);
    CHECK(tail_backing < 32_MiB);
    CHECK(uploads.tiles.empty());
    CHECK(uploads.tails.empty());
    constexpr u32 RESIDENT_TILES = 11000;
    REQUIRE(layout.TileCount() > RESIDENT_TILES);
    for (u32 id = 0; id < RESIDENT_TILES; ++id) {
        const u64 offset = layout.TileOffset(id);
        sparse.Remap(offset, offset + Nvn::SPARSE_TILE_BYTES, [](u64, u64) { return true; });
    }
    REQUIRE(sparse.Prepare(impl, storage, uploads));
    CHECK(sparse.StarvedUnits() == 0);
    CHECK(uploads.tiles.size() == RESIDENT_TILES);
    CHECK(impl.stats.virtual_sparse_binds.load() - tail_binds == u64{RESIDENT_TILES} * 2);
    CHECK(sparse.BoundBytes() == tail_backing + u64{RESIDENT_TILES} * 256_KiB);
    CHECK(sparse.BoundBytes() < budget / 5 * 2);
    VmaTotalStatistics allocations{};
    vmaCalculateStatistics(impl.vma, &allocations);
    CHECK(allocations.total.statistics.allocationBytes >= 4_GiB + sparse.BoundBytes());
    CHECK(allocations.total.statistics.blockBytes <= budget);
    CHECK(impl.spills.bytes[static_cast<size_t>(Vulkan::AllocationKind::PoolBuffer)].load() == 0);
    CHECK(u64{RESIDENT_TILES} * 1_MiB > budget / 5 * 2);
    WARN("11000 mapped ASTC 8x8 tiles: BC3 "
         << (sparse.BoundBytes() >> 20)
         << " MiB; previous RGBA8 11000 MiB; other resources 4096 MiB; device budget "
         << (budget >> 20) << " MiB");
    sparse.Remap(0, storage.layout.size, [](u64, u64) { return false; });
    uploads = {};
    REQUIRE(sparse.Prepare(impl, storage, uploads));
    CHECK(sparse.BoundBytes() == tail_backing);
    CHECK(impl.sparse_pages->UsedBytes() == tail_backing);
    constexpr u64 POOL_BLOCK_BYTES =
        Nvn::SparsePagePool::PageBytes * Nvn::SparsePagePool::PagesPerBlock;
    const u64 reserved_limit =
        (tail_backing + POOL_BLOCK_BYTES - 1) / POOL_BLOCK_BYTES * POOL_BLOCK_BYTES +
        POOL_BLOCK_BYTES * Nvn::SparsePagePool::CachedBlockLimit;
    const u64 reserved_after_unmap = impl.sparse_pages->ReservedBytes();
    CHECK(reserved_after_unmap <= reserved_limit);
    CHECK(reserved_after_unmap < 32_MiB);
    constexpr u32 REFILL_TILES = 128;
    for (u32 id = 0; id < REFILL_TILES; ++id) {
        const u64 offset = layout.TileOffset(id);
        sparse.Remap(offset, offset + Nvn::SPARSE_TILE_BYTES, [](u64, u64) { return true; });
    }
    uploads = {};
    REQUIRE(sparse.Prepare(impl, storage, uploads));
    CHECK(sparse.StarvedUnits() == 0);
    CHECK(sparse.BoundBytes() == tail_backing + REFILL_TILES * 256_KiB);
    sparse.Remap(0, storage.layout.size, [](u64, u64) { return false; });
    uploads = {};
    REQUIRE(sparse.Prepare(impl, storage, uploads));
    CHECK(impl.sparse_pages->ReservedBytes() <= reserved_limit);
    CHECK(sparse.BoundBytes() == tail_backing);
}

TEST_CASE("MKW BC6H lightmaps keep high layers and GPU-written unmapped coarse levels",
          "[nvn][mkw][sparse][mkw-lighting]") {
    auto vulkan = MakeHeadlessVulkan();
    if (!vulkan || !vulkan->device->IsOptimalBcnSupported() ||
        !vulkan->device->IsSparseResidencyImageSupported(VK_IMAGE_TYPE_2D) ||
        !vulkan->device->CanUseUnbackedSparseImages()) {
        SKIP("requires native BC6H sparse residency");
    }
    constexpr u64 PHYSICAL_POOL = 5;
    constexpr u64 VIRTUAL_POOL = 6;
    constexpr u64 PHYSICAL_VA = 0x3000'0000;
    constexpr u64 VIRTUAL_VA = 0x7D00'0000'0000'0000ULL;
    constexpr u32 FORMAT = 0x50;
    Rig rig{*vulkan, true};
    rig.context.SetTitleId(Settings::MarioKartWorldProgramId);
    u8* physical = rig.memory.Add(PHYSICAL_VA, 2 * Nvn::SPARSE_TILE_BYTES);
    rig.context.CreatePool({.serial = PHYSICAL_POOL,
                            .guest_address = PHYSICAL_VA,
                            .size = 2 * Nvn::SPARSE_TILE_BYTES,
                            .flags = POOL_CPU_CACHED});
    rig.context.CreatePool({.serial = VIRTUAL_POOL,
                            .guest_address = VIRTUAL_VA,
                            .size = 8_GiB,
                            .flags = POOL_VIRTUAL});
    auto desc = MakeTexture(10, VIRTUAL_POOL, 0, FORMAT, 8192, 8192);
    desc.target = 4;
    desc.depth = 68;
    desc.levels = 12;
    desc.flags = 0x20;
    rig.context.CreateTexture(desc);
    auto reference =
        MakeStorage(FORMAT, 8192, 8192, 12, PixelFormat::BC6H_UFLOAT, VK_FORMAT_BC6H_UFLOAT_BLOCK);
    reference.desc.target = 4;
    reference.desc.depth = 68;
    reference.desc.flags = 0x20;
    reference.layers = 68;
    reference.layout = Nvn::ComputeTextureLayout(reference.desc);
    const auto layout = Nvn::BuildSparseLayout(reference);
    REQUIRE(layout);
    REQUIRE(layout->HasTail());
    REQUIRE(layout->tile_width == layout->tile_height);
    const u64 high_offset = layout->TileOffset(67 * layout->tiles_per_layer);
    REQUIRE(high_offset > 4_GiB);
    std::array<std::vector<u8>, 2> tiles;
    for (u32 tile = 0; tile < tiles.size(); ++tile) {
        auto& blocks = tiles[tile];
        blocks.resize(Nvn::SPARSE_TILE_BYTES);
        for (size_t i = 0; i < blocks.size(); ++i) {
            blocks[i] = static_cast<u8>(i * 37 + (i >> 7) + tile * 61);
        }
        Nvn::Storage single = MakeStorage(FORMAT, layout->tile_width, layout->tile_height, 1,
                                          PixelFormat::BC6H_UFLOAT, VK_FORMAT_BC6H_UFLOAT_BLOCK);
        const auto guest =
            SwizzleLevel0(single, blocks, 16, layout->tile_width / 4, layout->tile_height / 4);
        REQUIRE(guest.size() == Nvn::SPARSE_TILE_BYTES);
        std::memcpy(physical + tile * Nvn::SPARSE_TILE_BYTES, guest.data(), guest.size());
    }
    rig.context.MapVirtual(VIRTUAL_POOL, {{0, PHYSICAL_POOL, 0, Nvn::SPARSE_TILE_BYTES},
                                          {high_offset, PHYSICAL_POOL, Nvn::SPARSE_TILE_BYTES,
                                           Nvn::SPARSE_TILE_BYTES}});
    const auto read = [&](u32 layer, u32 level, u32 size) {
        const size_t bytes = static_cast<size_t>((size + 3) / 4) * ((size + 3) / 4) * 16;
        std::memset(rig.readback, 0xCD, bytes);
        auto copy = CopyToBuffer(Rig::BUFFER_POOL_VA, 10, size, size);
        copy.texture.layer = layer;
        copy.texture.level = level;
        std::vector<u64> list;
        Push(list, VC::Op::CopyTextureToBuffer, copy);
        Run(rig.context, rig.seq, std::move(list));
        REQUIRE(rig.context.Stats().ops_failed == 0);
        REQUIRE(rig.context.Stats().ops_unsupported == 0);
        return std::vector<u8>(rig.readback, rig.readback + bytes);
    };
    CHECK(read(0, 0, layout->tile_width) == tiles[0]);
    CHECK(read(67, 0, layout->tile_width) == tiles[1]);

    for (const u32 mip : {static_cast<u32>(layout->level.size()), 11u}) {
        const u32 size = (std::max)(8192u >> mip, 1u);
        const size_t bytes = static_cast<size_t>((size + 3) / 4) * ((size + 3) / 4) * 16;
        CHECK(read(67, mip, size) == std::vector<u8>(bytes, 0));
    }

    for (const u32 mip : {static_cast<u32>(layout->level.size()), 11u}) {
        const u32 size = (std::max)(8192u >> mip, 1u);
        const size_t bytes = static_cast<size_t>((size + 3) / 4) * ((size + 3) / 4) * 16;
        std::vector<u8> blocks(bytes);
        for (size_t i = 0; i < bytes; ++i) {
            blocks[i] = static_cast<u8>(i * 29 + mip * 17);
        }
        Nvn::Storage single = MakeStorage(FORMAT, size, size, 1, PixelFormat::BC6H_UFLOAT,
                                          VK_FORMAT_BC6H_UFLOAT_BLOCK);
        const auto guest = SwizzleLevel0(single, blocks, 16, (size + 3) / 4, (size + 3) / 4);
        const u64 source_offset = mip * 64_KiB;
        std::memcpy(rig.texture_bytes + source_offset, guest.data(), guest.size());
        rig.context.CreateTexture(
            MakeTexture(20 + mip, Rig::TEXTURE_POOL, source_offset, FORMAT, size, size));
        VC::CopyTextureToTexturePayload copy{};
        copy.src = {.serial = 20 + mip};
        copy.dst = {.serial = 10, .level = mip, .layer = 67};
        copy.src_region =
            copy.dst_region = {0, 0, 0, static_cast<s32>(size), static_cast<s32>(size), 1};
        std::vector<u64> list;
        Push(list, VC::Op::CopyTextureToTexture, copy);
        Run(rig.context, rig.seq, std::move(list));
        CHECK(read(67, mip, size) == blocks);
        CHECK(read(67, mip, size) == blocks);
    }
    rig.context.MapVirtual(VIRTUAL_POOL, {{high_offset, 0, 0, Nvn::SPARSE_TILE_BYTES}});
    CHECK(read(67, 0, layout->tile_width) == std::vector<u8>(Nvn::SPARSE_TILE_BYTES, 0));
    CHECK(read(0, 0, layout->tile_width) == tiles[0]);
}

TEST_CASE("nvn memory: FlushTextureToGuest writes a GPU-written texture into its storage",
          "[nvn]") {
    auto vulkan = MakeHeadlessVulkan({.nvn_hle = true});
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    const bool allow_import = GENERATE(true, false);
    constexpr u32 SIZE = 32;
    Rig rig{*vulkan, allow_import};
    rig.context.CreateTexture(MakeTexture(10, Rig::TEXTURE_POOL, 0x4000, NVN_FORMAT_RGBA8, SIZE, SIZE));
    std::vector<u64> list;
    Push(list, VC::Op::ClearTexture, ClearColor(10, SIZE, SIZE, 0.0f, 0.0f, 1.0f, 1.0f), 0xF);
    Run(rig.context, rig.seq, std::move(list));

    REQUIRE(rig.context.FlushTextureToGuest(10));
    Nvn::Storage reference = MakeStorage(NVN_FORMAT_RGBA8, SIZE, SIZE, 1,
                                         PixelFormat::A8B8G8R8_UNORM,
                                         VK_FORMAT_A8B8G8R8_UNORM_PACK32);
    std::vector<u8> blue(static_cast<size_t>(SIZE) * SIZE * 4);
    for (size_t i = 0; i < blue.size(); i += 4) {
        blue[i + 2] = 255;
        blue[i + 3] = 255;
    }
    const std::vector<u8> expected = SwizzleLevel0(reference, blue, 4, SIZE, SIZE);
    REQUIRE(std::memcmp(rig.texture_bytes + 0x4000, expected.data(), expected.size()) == 0);
    REQUIRE(rig.context.Stats().texels_flushed == 1);
    REQUIRE(rig.Read(10, SIZE, SIZE) == blue);
    rig.context.CreateTexture(MakeTexture(11, Rig::TEXTURE_POOL, 0x20000, NVN_FORMAT_RGBA8, SIZE, SIZE));
    REQUIRE(rig.context.FlushTextureToGuest(11));
    REQUIRE_FALSE(rig.context.FlushTextureToGuest(999));
}

TEST_CASE("nvn memory: a copy into one level keeps loading the other levels from the guest",
          "[nvn]") {
    auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    const bool allow_import = GENERATE(true, false);
    constexpr u32 SIZE = 64;
    constexpr u64 OFFSET = 0x10000;
    constexpr size_t LEVEL_BYTES = static_cast<size_t>(SIZE) * SIZE * 4;
    Rig rig{*vulkan, allow_import};
    std::memset(rig.texture_bytes + OFFSET, 0x11, 2 * LEVEL_BYTES);
    rig.context.CreateTexture(
        MakeTexture(10, Rig::TEXTURE_POOL, 0, NVN_FORMAT_RGBA8, SIZE / 2, SIZE / 2));
    VC::TextureDesc streamed =
        MakeTexture(11, Rig::TEXTURE_POOL, OFFSET, NVN_FORMAT_RGBA8, SIZE, SIZE);
    streamed.levels = 2;
    rig.context.CreateTexture(streamed);
    const auto read = [&](u32 level) {
        const u32 size = SIZE >> level;
        VC::CopyBufferTexturePayload copy = CopyToBuffer(Rig::BUFFER_POOL_VA, 11, size, size);
        copy.texture.level = level;
        std::memset(rig.readback, 0xCD, LEVEL_BYTES);
        std::vector<u64> list;
        Push(list, VC::Op::CopyTextureToBuffer, copy);
        Run(rig.context, rig.seq, std::move(list));
        return std::vector<u8>(rig.readback, rig.readback + static_cast<size_t>(size) * size * 4);
    };

    VC::CopyTextureToTexturePayload copy{};
    copy.src = {.serial = 10};
    copy.dst = {.serial = 11, .level = 1};
    copy.src_region = {0, 0, 0, SIZE / 2, SIZE / 2, 1};
    copy.dst_region = copy.src_region;
    const auto write_level = [&] {
        std::vector<u64> list;
        Push(list, VC::Op::ClearTexture,
             ClearColor(10, SIZE / 2, SIZE / 2, 1.0f, 0.0f, 0.0f, 1.0f), 0xF);
        Push(list, VC::Op::CopyTextureToTexture, copy);
        Run(rig.context, rig.seq, std::move(list));
    };
    write_level();

    for (const u8 value : {u8{0x22}, u8{0x33}}) {
        std::memset(rig.texture_bytes + OFFSET, value, LEVEL_BYTES);
        rig.PresentNothing(4);
        CHECK(AllTexels(read(0), value, value, value, value));
        CHECK(AllTexels(read(1), 255, 0, 0, 255));
    }

    const std::vector<u8> loaded(LEVEL_BYTES, 0x44);
    std::memcpy(rig.texture_bytes + OFFSET, loaded.data(), loaded.size());
    REQUIRE(rig.context.FlushTextureToGuest(11));
    CHECK(std::memcmp(rig.texture_bytes + OFFSET, loaded.data(), loaded.size()) == 0);
    CHECK(rig.texture_bytes[OFFSET + LEVEL_BYTES] == 0xFF);
    CHECK(rig.texture_bytes[OFFSET + LEVEL_BYTES + 1] == 0x00);
    CHECK(AllTexels(read(0), 0x44, 0x44, 0x44, 0x44));
    CHECK(AllTexels(read(1), 255, 0, 0, 255));

    write_level();
    std::memset(rig.texture_bytes + OFFSET + LEVEL_BYTES, 0x77, LEVEL_BYTES / 4);
    rig.PresentNothing(4);
    CHECK(AllTexels(read(0), 0x44, 0x44, 0x44, 0x44));
    CHECK(AllTexels(read(1), 0x77, 0x77, 0x77, 0x77));

    write_level();
    CHECK(AllTexels(read(1), 255, 0, 0, 255));
    const std::vector<u8> replaced(LEVEL_BYTES / 4, 0x88);
    std::memcpy(rig.texture_bytes + OFFSET + LEVEL_BYTES, replaced.data(), replaced.size());
    REQUIRE(rig.context.FlushTextureToGuest(11));
    CHECK(std::memcmp(rig.texture_bytes + OFFSET + LEVEL_BYTES, replaced.data(),
                      replaced.size()) == 0);
    CHECK(AllTexels(read(1), 0x88, 0x88, 0x88, 0x88));

    const auto replace = [&](u8 value, const auto& notify) {
        write_level();
        CHECK(AllTexels(read(1), 255, 0, 0, 255));
        std::memset(rig.texture_bytes + OFFSET, value, 2 * LEVEL_BYTES);
        notify();
        CHECK(AllTexels(read(0), value, value, value, value));
        CHECK(AllTexels(read(1), value, value, value, value));
    };
    replace(0x55, [&] {
        rig.context.NotifyHostWrite(Rig::TEXTURE_POOL_VA + OFFSET, 2 * LEVEL_BYTES);
    });
    replace(0x66, [&] { rig.context.NotifyTextureWritten(11); });
    CHECK(rig.context.Stats().ops_failed == 0);
    CHECK(rig.context.Stats().ops_unsupported == 0);
}

TEST_CASE("nvn memory: a guest write over a level filled from an overlapping texture is loaded",
          "[nvn]") {
    auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    const bool allow_import = GENERATE(true, false);
    constexpr u32 SIZE = 64;
    constexpr u64 OFFSET = 0x10000;
    constexpr size_t LEVEL_BYTES = static_cast<size_t>(SIZE) * SIZE * 4;
    Rig rig{*vulkan, allow_import};
    std::memset(rig.texture_bytes + OFFSET, 0x11, 2 * LEVEL_BYTES);
    rig.context.CreateTexture(
        MakeTexture(10, Rig::TEXTURE_POOL, 0, NVN_FORMAT_RGBA8, SIZE / 2, SIZE / 2));
    VC::TextureDesc mipped =
        MakeTexture(11, Rig::TEXTURE_POOL, OFFSET, NVN_FORMAT_RGBA8, SIZE, SIZE);
    mipped.levels = 3;
    rig.context.CreateTexture(mipped);
    rig.context.CreateTexture(
        MakeTexture(12, Rig::TEXTURE_POOL, OFFSET, NVN_FORMAT_RGBA8, SIZE, SIZE));
    const auto read = [&](u32 level) {
        const u32 size = SIZE >> level;
        VC::CopyBufferTexturePayload copy = CopyToBuffer(Rig::BUFFER_POOL_VA, 11, size, size);
        copy.texture.level = level;
        std::vector<u64> list;
        Push(list, VC::Op::CopyTextureToBuffer, copy);
        Run(rig.context, rig.seq, std::move(list));
        return std::vector<u8>(rig.readback, rig.readback + static_cast<size_t>(size) * size * 4);
    };
    CHECK(AllTexels(read(0), 0x11, 0x11, 0x11, 0x11));

    const auto run_clear = [&](u32 serial, u32 size, float red, float blue) {
        std::vector<u64> list;
        Push(list, VC::Op::ClearTexture, ClearColor(serial, size, size, red, 0.0f, blue, 1.0f),
             0xF);
        Run(rig.context, rig.seq, std::move(list));
    };
    run_clear(12, SIZE, 0.0f, 1.0f);
    CHECK(AllTexels(read(0), 0, 0, 255, 255));
    run_clear(10, SIZE / 2, 1.0f, 0.0f);
    const bool write_before_copy = GENERATE(true, false);
    const auto replace_level = [&] {
        std::memset(rig.texture_bytes + OFFSET, 0x55, LEVEL_BYTES);
        rig.context.NotifyCpuWrite(Rig::TEXTURE_POOL_VA + OFFSET, LEVEL_BYTES);
    };
    if (write_before_copy) {
        replace_level();
    }
    VC::CopyTextureToTexturePayload copy{};
    copy.src = {.serial = 10};
    copy.dst = {.serial = 11, .level = 1};
    copy.src_region = {0, 0, 0, SIZE / 2, SIZE / 2, 1};
    copy.dst_region = copy.src_region;
    std::vector<u64> list;
    Push(list, VC::Op::CopyTextureToTexture, copy);
    Run(rig.context, rig.seq, std::move(list));
    if (!write_before_copy) {
        replace_level();
    }
    CHECK(AllTexels(read(0), 0x55, 0x55, 0x55, 0x55));
    CHECK(AllTexels(read(1), 255, 0, 0, 255));
    CHECK(AllTexels(read(2), 0x11, 0x11, 0x11, 0x11));
    CHECK(rig.context.Stats().ops_failed == 0);
    CHECK(rig.context.Stats().ops_unsupported == 0);
}

TEST_CASE("nvn memory: a guest write into layer padding keeps a copied level", "[nvn]") {
    auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    const bool allow_import = GENERATE(true, false);
    constexpr u32 SIZE = 64;
    constexpr u32 LEVEL = 2;
    constexpr u32 LEVEL_SIZE = SIZE >> LEVEL;
    constexpr u64 OFFSET = 0x10000;
    constexpr size_t LAYER_BYTES = 0x6000;
    constexpr size_t TEXEL_BYTES = 0x5400;
    Rig rig{*vulkan, allow_import};
    std::memset(rig.texture_bytes + OFFSET, 0x11, 2 * LAYER_BYTES);
    rig.context.CreateTexture(
        MakeTexture(10, Rig::TEXTURE_POOL, 0, NVN_FORMAT_RGBA8, LEVEL_SIZE, LEVEL_SIZE));
    VC::TextureDesc array =
        MakeTexture(11, Rig::TEXTURE_POOL, OFFSET, NVN_FORMAT_RGBA8, SIZE, SIZE);
    array.target = 4;
    array.depth = 2;
    array.levels = LEVEL + 1;
    REQUIRE(Nvn::ComputeTextureLayout({.target = array.target, .format = array.format, .flags = 0,
                                       .samples = 0, .width = SIZE, .height = SIZE,
                                       .depth = array.depth, .levels = array.levels, .stride = 0,
                                       .pkg_block_h = 0})
                .layer_size == LAYER_BYTES);
    rig.context.CreateTexture(array);
    const auto read = [&](u32 level) {
        const u32 size = SIZE >> level;
        VC::CopyBufferTexturePayload copy = CopyToBuffer(Rig::BUFFER_POOL_VA, 11, size, size);
        copy.texture.level = level;
        std::vector<u64> list;
        Push(list, VC::Op::CopyTextureToBuffer, copy);
        Run(rig.context, rig.seq, std::move(list));
        return std::vector<u8>(rig.readback, rig.readback + static_cast<size_t>(size) * size * 4);
    };

    VC::CopyTextureToTexturePayload copy{};
    copy.src = {.serial = 10};
    copy.dst = {.serial = 11, .level = LEVEL};
    copy.src_region = {0, 0, 0, LEVEL_SIZE, LEVEL_SIZE, 1};
    copy.dst_region = copy.src_region;
    std::vector<u64> list;
    Push(list, VC::Op::ClearTexture,
         ClearColor(10, LEVEL_SIZE, LEVEL_SIZE, 1.0f, 0.0f, 0.0f, 1.0f), 0xF);
    Push(list, VC::Op::CopyTextureToTexture, copy);
    Run(rig.context, rig.seq, std::move(list));

    std::memset(rig.texture_bytes + OFFSET, 0x22, static_cast<size_t>(SIZE) * SIZE * 4);
    for (const size_t layer : {size_t{0}, size_t{1}}) {
        std::memset(rig.texture_bytes + OFFSET + layer * LAYER_BYTES + TEXEL_BYTES, 0x33,
                    LAYER_BYTES - TEXEL_BYTES);
    }
    rig.PresentNothing(4);
    CHECK(AllTexels(read(0), 0x22, 0x22, 0x22, 0x22));
    CHECK(AllTexels(read(LEVEL), 255, 0, 0, 255));
    CHECK(rig.context.Stats().ops_failed == 0);
    CHECK(rig.context.Stats().ops_unsupported == 0);
}

TEST_CASE("nvn memory: compressed textures upload and copy without unsupported ops", "[nvn]") {
    auto vulkan = MakeHeadlessVulkan({.nvn_hle = true});
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    constexpr u32 SIZE = 16;
    Rig rig{*vulkan, true};
    Nvn::Storage reference = MakeStorage(NVN_FORMAT_ASTC_4X4, SIZE, SIZE, 1,
                                         PixelFormat::ASTC_2D_4X4_UNORM,
                                         VK_FORMAT_A8B8G8R8_UNORM_PACK32, true);
    std::vector<u8> blocks;
    for (u32 i = 0; i < 16; ++i) {
        const auto block = VoidBlock(static_cast<u16>(i * 4096), 0x4000, 0xC000, 0xFFFF);
        blocks.insert(blocks.end(), block.begin(), block.end());
    }
    const std::vector<u8> guest = SwizzleLevel0(reference, blocks, 16, 4, 4);
    std::memcpy(rig.texture_bytes, guest.data(), guest.size());
    rig.context.CreateTexture(MakeTexture(10, Rig::TEXTURE_POOL, 0, NVN_FORMAT_ASTC_4X4, SIZE, SIZE));
    rig.context.CreateTexture(
        MakeTexture(11, Rig::TEXTURE_POOL, 0x40000, NVN_FORMAT_ASTC_4X4, SIZE, SIZE));
    std::vector<u64> list;
    VC::CopyTextureToTexturePayload copy{};
    copy.src = {.serial = 10, .level = 0, .layer = 0};
    copy.dst = {.serial = 11, .level = 0, .layer = 0};
    copy.src_region = {0, 0, 0, SIZE, SIZE, 1};
    copy.dst_region = {0, 0, 0, SIZE, SIZE, 1};
    Push(list, VC::Op::CopyTextureToTexture, copy);
    Run(rig.context, rig.seq, std::move(list));
    const Nvn::ContextStats stats = rig.context.Stats();
    REQUIRE(stats.ops_unsupported == 0);
    REQUIRE(stats.ops_failed == 0);
    REQUIRE(stats.textures_transcode_unsupported == 0);
    if (vulkan->device->IsOptimalAstcSupported() || stats.uploads == 0) {
        REQUIRE(stats.decode_bytes == 0);
    } else {
        REQUIRE(stats.decode_bytes == SIZE * SIZE * 4);
        WARN("[nvn] ASTC decoded on upload: " << stats.decode_bytes << " bytes in "
                                              << stats.decode_ns / 1000 << " us");
    }
}

TEST_CASE("nvn memory: MKW copies decoded ASTC 8x8 texels between UNORM and sRGB", "[nvn][mkw]") {
    auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    if (vulkan->device->IsOptimalAstcSupported()) {
        SKIP("this exercises the decoded ASTC path");
    }
    const bool mario_kart_world = GENERATE(false, true);
    constexpr u32 SIZE = 16;
    constexpr s32 ASTC_8X8 = 0x80;
    constexpr s32 ASTC_8X8_SRGB = 0x8e;
    Settings::SetAstcRecompressionOverride(Settings::AstcRecompression::Uncompressed);
    SCOPE_EXIT {
        Settings::SetAstcRecompressionOverride(std::nullopt);
    };
    Rig rig{*vulkan, true};
    rig.context.SetTitleId(mario_kart_world ? Settings::MarioKartWorldProgramId
                                            : Settings::OcarinaOfTimeProgramId);
    const Nvn::Storage reference =
        MakeStorage(ASTC_8X8, SIZE, SIZE, 1, PixelFormat::ASTC_2D_8X8_UNORM,
                    VK_FORMAT_A8B8G8R8_UNORM_PACK32, true);
    const auto block = VoidBlock(0x2000, 0x4000, 0xc000, 0xffff);
    std::array<u8, 64> blocks;
    for (size_t offset = 0; offset < blocks.size(); offset += block.size()) {
        std::ranges::copy(block, blocks.begin() + offset);
    }
    const auto bytes = SwizzleLevel0(reference, blocks, block.size(), 2, 2);
    std::memcpy(rig.texture_bytes, bytes.data(), bytes.size());
    rig.context.CreateTexture(MakeTexture(10, Rig::TEXTURE_POOL, 0, ASTC_8X8, SIZE, SIZE));
    rig.context.CreateTexture(
        MakeTexture(11, Rig::TEXTURE_POOL, 0x40000, ASTC_8X8_SRGB, SIZE, SIZE));
    std::vector<u64> list;
    Push(list, VC::Op::CopyTextureToTexture,
         VC::CopyTextureToTexturePayload{
             .src = {.serial = 10},
             .src_region = {0, 0, 0, SIZE, SIZE, 1},
             .dst = {.serial = 11},
             .dst_region = {0, 0, 0, SIZE, SIZE, 1},
         });
    Run(rig.context, rig.seq, std::move(list));
    CHECK(rig.context.Stats().ops_failed == 0);
    CHECK(rig.context.Stats().ops_unsupported == (mario_kart_world ? 0u : 1u));
}

TEST_CASE("nvn memory: spills count device-local requests placed in host memory types", "[nvn]") {
    Vulkan::AllocationSpills spills;
    using Vulkan::AllocationKind;
    CHECK_FALSE(Vulkan::CountSpill(spills, AllocationKind::PoolBuffer, true,
                                   VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 1_MiB));
    CHECK_FALSE(Vulkan::CountSpill(spills, AllocationKind::Staging, false,
                                   VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, 1_MiB));
    CHECK(Vulkan::CountSpill(spills, AllocationKind::StorageImage, true,
                             VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                 VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                             3_MiB));
    CHECK(Vulkan::CountSpill(spills, AllocationKind::StorageImage, true, 0, 1_MiB));
    const auto index = [](AllocationKind kind) { return static_cast<size_t>(kind); };
    CHECK(spills.count[index(AllocationKind::StorageImage)].load() == 2);
    CHECK(spills.bytes[index(AllocationKind::StorageImage)].load() == 4_MiB);
    CHECK(spills.count[index(AllocationKind::PoolBuffer)].load() == 0);
    CHECK(spills.count[index(AllocationKind::Staging)].load() == 0);
    CHECK(std::string{Vulkan::AllocationKindName(AllocationKind::Shadow)} == "shadows");
}

TEST_CASE("nvn memory: the memory line splits storages by the recorder's holder report", "[nvn]") {
    auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    const bool strict = GENERATE(false, true);
    constexpr u32 SIZE = 32;
    Rig rig{*vulkan, true, POOL_CPU_CACHED, {}, {}, {}, strict};
    rig.context.CreateTexture(MakeTexture(10, Rig::TEXTURE_POOL, 0, NVN_FORMAT_RGBA8, SIZE, SIZE));
    rig.context.CreateTexture(
        MakeTexture(11, Rig::TEXTURE_POOL, 0x40000, NVN_FORMAT_RGBA8, SIZE, SIZE));
    std::vector<u64> list;
    Push(list, VC::Op::ClearTexture, ClearColor(10, SIZE, SIZE, 1.0f, 0.0f, 0.0f, 1.0f), 0xF);
    Push(list, VC::Op::ClearTexture, ClearColor(11, SIZE, SIZE, 0.0f, 1.0f, 0.0f, 1.0f), 0xF);
    Run(rig.context, rig.seq, std::move(list));

    VC::TextureHolderReport report;
    report.serials = {{11, VC::TextureHolder::Reinitialized}};
    rig.context.NoteTextureHolders(std::move(report));
    Run(rig.context, rig.seq, {});

    const std::string line = rig.context.DescribeMemory();
    INFO(line);
    CHECK(line.find("game 0 (1)") != std::string::npos);
    CHECK(line.find("re-initialised 0 (1)") != std::string::npos);
    CHECK(line.find("synthetic lists 0 (0)") != std::string::npos);
    CHECK(line.find(strict ? "strict on" : "strict off") != std::string::npos);
    CHECK(line.find("heaps budget/usage") != std::string::npos);
    CHECK(line.find("storage_images 0/0") != std::string::npos);
    const Nvn::ContextStats stats = rig.context.Stats();
    REQUIRE(stats.ops_failed == 0);
}

namespace {

class FilterReadbackTarget final : public Nvn::PresentTarget {
public:
    FilterReadbackTarget(HeadlessVulkan& vk, VkFormat format, u32 width = 79, u32 height = 57)
        : vulkan{vk}, format{format}, width{width}, height{height} {}

    void Attach(Vulkan::MemoryAllocator& allocator) override {
        using namespace Vulkan;
        const auto& device = *vulkan.device;
        frame.width = width;
        frame.height = height;
        frame.format = format;
        frame.image = allocator.CreateImage({
            .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            .imageType = VK_IMAGE_TYPE_2D,
            .format = format,
            .extent = {frame.width, frame.height, 1},
            .mipLevels = 1,
            .arrayLayers = 1,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .tiling = VK_IMAGE_TILING_OPTIMAL,
            .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                     VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        });
        frame.image_view = CreateWrappedImageView(device, frame.image, format);
        pass = CreateWrappedRenderPass(device, format, VK_IMAGE_LAYOUT_UNDEFINED);
        frame.framebuffer =
            CreateWrappedFramebuffer(device, pass, frame.image_view, {frame.width, frame.height});
        frame.render_ready = device.GetLogical().CreateSemaphore({
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
        });
        download = allocator.CreateBuffer(
            {
                .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                .size = frame.width * frame.height * 4,
                .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
            },
            MemoryUsage::Download);
    }

    Vulkan::Frame* AcquireFrame() override {
        return &frame;
    }

    void ReleaseFrame(Vulkan::Frame*) override {
        ++returned;
    }

    u32 ReturnedFrames() const {
        return returned;
    }

    void PresentFrame(Vulkan::Frame*) override {
        using namespace Vulkan;
        const auto& device = *vulkan.device;
        auto pool = device.GetLogical().CreateCommandPool({
            .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            .queueFamilyIndex = device.GetGraphicsFamily(),
        });
        auto buffers = pool.Allocate(1);
        const VkCommandBuffer raw = buffers[0];
        vk::CommandBuffer cmd{raw, device.GetDispatchLoader()};
        cmd.Begin({.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                   .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT});
        const VkMemoryBarrier barrier{
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
        };
        cmd.PipelineBarrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                            barrier, {}, {});
        const VkBufferImageCopy region{
            .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
            .imageExtent = {frame.width, frame.height, 1},
        };
        cmd.CopyImageToBuffer(*frame.image, VK_IMAGE_LAYOUT_GENERAL, *download, region);
        cmd.End();
        auto fence =
            device.GetLogical().CreateFence({.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO});
        const VkSemaphore ready = *frame.render_ready;
        const VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
        const VkSubmitInfo submit{
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .waitSemaphoreCount = 1,
            .pWaitSemaphores = &ready,
            .pWaitDstStageMask = &wait_stage,
            .commandBufferCount = 1,
            .pCommandBuffers = &raw,
        };
        {
            std::scoped_lock lock{vulkan.submit_mutex};
            vk::Check(device.GetGraphicsQueue().Submit(submit, *fence));
        }
        vk::Check(fence.Wait());
        download.Invalidate();
        const auto bytes = download.Mapped();
        result.set_value(
            std::vector<u8>(bytes.begin(), bytes.begin() + frame.width * frame.height * 4));
    }

    void Detach() override {
        download = {};
        frame = {};
        pass = {};
    }

    s32 FrameFormat() const override {
        return static_cast<s32>(format);
    }

    std::future<std::vector<u8>> Next() {
        result = {};
        return result.get_future();
    }

private:
    HeadlessVulkan& vulkan;
    VkFormat format;
    u32 width;
    u32 height;
    Vulkan::Frame frame{};
    Vulkan::vk::RenderPass pass;
    Vulkan::vk::Buffer download;
    std::promise<std::vector<u8>> result;
    u32 returned{};
};

}

TEST_CASE("nvn memory: cold hints, resource cleanup, and linux memory description",
          "[nvn][memory][cold-hint]") {
    auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }

    const auto has_cold_cover = [](const std::vector<std::pair<u64, u64>>& hints, u64 va,
                                   u64 min_size) {
        return std::ranges::any_of(hints, [&](const auto& h) {
            return h.first <= va && h.first + h.second >= va + min_size;
        });
    };

    {
        constexpr u64 BUFFER_POOL_VA = 0x3000'0000;
        constexpr u64 TEX_POOL_VA = 0x4000'0000;
        constexpr u64 RAW_POOL_VA = 0x5000'0000;

        FakeMemory memory;
        u8* const buf = memory.Add(BUFFER_POOL_VA, 512_KiB);
        u8* const tex = memory.Add(TEX_POOL_VA, 512_KiB);
        u8* const raw = memory.Add(RAW_POOL_VA, 256_KiB);
        std::memset(buf, 0, 512_KiB);
        std::memset(tex, 0x3C, 512_KiB);
        std::memset(raw, 0x5A, 256_KiB);

        const auto layout =
            MakeStorage(NVN_FORMAT_RGBA8, 256, 256, 1, PixelFormat::A8B8G8R8_UNORM,
                        VK_FORMAT_A8B8G8R8_UNORM_PACK32)
                .layout;
        REQUIRE(layout.size >= 256_KiB);

        Nvn::Context context(*vulkan->device, vulkan->submit_mutex, nullptr, {});
        context.SetGuestMemory(&memory);
        context.CreatePool({.serial = 1,
                            .guest_address = BUFFER_POOL_VA,
                            .size = 512_KiB,
                            .flags = POOL_CPU_CACHED});
        context.CreatePool({.serial = 2,
                            .guest_address = TEX_POOL_VA,
                            .size = 512_KiB,
                            .flags = POOL_CPU_NO_ACCESS});
        context.CreatePool({.serial = 3,
                            .guest_address = RAW_POOL_VA,
                            .size = 256_KiB,
                            .flags = POOL_CPU_NO_ACCESS});
        context.CreateTexture(MakeTexture(10, 2, 0, NVN_FORMAT_RGBA8, 256, 256));

        u64 seq = 0;
        {
            std::vector<u64> list;
            Push(list, VC::Op::CopyTextureToBuffer,
                 CopyToBuffer(BUFFER_POOL_VA, 10, 256, 256));
            Run(context, seq, std::move(list));
        }
        CHECK(has_cold_cover(memory.ColdHints(), TEX_POOL_VA, layout.size));

        memory.ClearColdHints();
        {
            std::vector<u64> list;
            const VC::CopyBufferToBufferPayload copy{
                .src = RAW_POOL_VA, .dst = BUFFER_POOL_VA, .size = 4096};
            Push(list, VC::Op::CopyBufferToBuffer, copy);
            Run(context, seq, std::move(list));
        }
        CHECK(has_cold_cover(memory.ColdHints(), RAW_POOL_VA, 256_KiB));

        const std::string mem_desc = context.DescribeMemory();
        CHECK(mem_desc.find("process private ") != std::string::npos);
        CHECK(mem_desc.find("private working set ") != std::string::npos);
    }

    {
        Nvn::Context::Impl impl(*vulkan->device, vulkan->submit_mutex, nullptr, {});
        REQUIRE(impl.draw_resources != nullptr);

        VC::SamplerDesc sampler{};
        sampler.serial = 50;
        sampler.min_filter = 2;
        impl.samplers[50] = sampler;
        REQUIRE(impl.draw_resources->GetSampler(50, false) != VK_NULL_HANDLE);
        CHECK(impl.draw_resources->samplers.contains(50));

        std::vector<u8> control(0x100, 0);
        const auto put32 = [&](size_t off, u32 v) { std::memcpy(&control[off], &v, 4); };
        put32(0, VC::NVN2_CONTROL_MAGIC);
        put32(4, VC::NVN2_CONTROL_VERSION);
        put32(0x38, 64);
        put32(0x40, 64);
        put32(0x44, 64);
        control[0x56] = 5;
        put32(0x58, 1);
        put32(0x5c, 1);
        put32(0x60, 1);
        VC::ProgramDesc program{};
        program.serial = 51;
        program.stage_mask = 1u << 5;
        program.control[5] = std::move(control);
        program.code[5] = std::vector<u8>(64, 0);
        auto prog_ptr = std::make_shared<VC::ProgramDesc>(std::move(program));
        impl.programs[51] = prog_ptr;
        impl.draw_resources->OnProgramCreated(prog_ptr);
        CHECK(impl.draw_resources->program_hashes.contains(51));
        CHECK(impl.draw_resources->compute_controls.contains(51));

        const u64 epoch_before = impl.draw_resources->samplers_epoch;
        impl.DestroyNow(50);
        impl.DestroyNow(51);
        CHECK(impl.draw_resources->samplers_epoch > epoch_before);
        CHECK_FALSE(impl.draw_resources->samplers.contains(50));
        CHECK_FALSE(impl.draw_resources->program_hashes.contains(51));
        CHECK_FALSE(impl.draw_resources->compute_controls.contains(51));

        FakeMemory import_guard_mem;
        impl.guest.store(&import_guard_mem, std::memory_order_release);
        SCOPE_EXIT {
            impl.guest.store(nullptr, std::memory_order_release);
        };
        impl.NoteImportedGuestRange(0x6000'0000, 256_KiB);
        CHECK(impl.OverlapsImportedGuestRange(0x6000'1000, 4096));
        CHECK_FALSE(impl.OverlapsImportedGuestRange(0x7000'0000, 4096));

        Nvn::Pool imported_span_pool{};
        imported_span_pool.address = 0x6000'0000;
        imported_span_pool.size = 256_KiB;
        imported_span_pool.backing = Nvn::Pool::Backing::DeviceLocal;
        impl.HintColdGuestSpan(imported_span_pool, 0, 256_KiB);
        CHECK(import_guard_mem.ColdHints().empty());

        Nvn::Pool unimported_span_pool{};
        unimported_span_pool.address = 0x7000'0000;
        unimported_span_pool.size = 256_KiB;
        unimported_span_pool.backing = Nvn::Pool::Backing::DeviceLocal;
        impl.HintColdGuestSpan(unimported_span_pool, 0, 256_KiB);
        CHECK(has_cold_cover(import_guard_mem.ColdHints(), 0x7000'0000, 256_KiB));
    }
}

TEST_CASE("NVN present keeps the previous picture until the new source has pixels",
          "[nvn][present-filter]") {
    auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    auto target = std::make_unique<FilterReadbackTarget>(*vulkan, VK_FORMAT_R8G8B8A8_UNORM);
    auto* readback = target.get();
    Rig rig(*vulkan, false, POOL_CPU_CACHED, {}, {}, {}, {}, std::move(target));
    constexpr u64 LATE_POOL = 3;
    constexpr u64 LATE_VA = 0x3500'0000;
    constexpr u32 WIDTH = 32;
    constexpr u32 HEIGHT = 24;
    rig.context.CreatePool({.serial = LATE_POOL, .guest_address = LATE_VA, .size = 64_KiB,
                            .flags = POOL_CPU_CACHED});
    rig.context.CreateTexture(MakeTexture(10, LATE_POOL, 0, NVN_FORMAT_RGBA8, WIDTH, HEIGHT));
    const auto present = [&] {
        rig.context.Present({.seq = ++rig.seq, .queue = 0, .texture_serial = 10,
                             .present_interval = 1});
    };
    auto missing = readback->Next();
    present();
    REQUIRE(rig.context.Wait(rig.seq, 20s));
    CHECK(readback->ReturnedFrames() == 1);
    CHECK(missing.wait_for(0ms) == std::future_status::timeout);

    const auto source = MakeStorage(NVN_FORMAT_RGBA8, WIDTH, HEIGHT, 1,
                                    PixelFormat::A8B8G8R8_UNORM, VK_FORMAT_A8B8G8R8_UNORM_PACK32);
    const auto rgb = Gradient(WIDTH, HEIGHT, 63);
    const auto bytes = SwizzleLevel0(source, rgb, 4, WIDTH, HEIGHT);
    std::memcpy(rig.memory.Add(LATE_VA, 64_KiB), bytes.data(), bytes.size());
    auto ready = readback->Next();
    present();
    REQUIRE(ready.wait_for(20s) == std::future_status::ready);
    const auto pixels = ready.get();
    CHECK_FALSE(std::ranges::all_of(pixels, [](u8 value) { return value == 0 || value == 255; }));
    CHECK(rig.context.Wait(rig.seq, 20s));
    CHECK(readback->ReturnedFrames() == 1);
}

TEST_CASE("NVN completed bulk uploads reuse staging without keeping the old bytes",
          "[nvn][staging-reuse]") {
    auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    Rig rig(*vulkan, false);
    constexpr u32 WIDTH = 32;
    constexpr u32 HEIGHT = 24;
    const auto source = MakeStorage(NVN_FORMAT_RGBA8, WIDTH, HEIGHT, 1,
                                    PixelFormat::A8B8G8R8_UNORM, VK_FORMAT_A8B8G8R8_UNORM_PACK32);
    for (const u32 index : {0u, 1u}) {
        const u64 offset = index * 64_KiB;
        const auto expected = Gradient(WIDTH, HEIGHT, static_cast<u8>(63 + index));
        const auto bytes = SwizzleLevel0(source, expected, 4, WIDTH, HEIGHT);
        std::memcpy(rig.texture_bytes + offset, bytes.data(), bytes.size());
        rig.context.CreateTexture(
            MakeTexture(10 + index, Rig::TEXTURE_POOL, offset, NVN_FORMAT_RGBA8, WIDTH, HEIGHT));
        REQUIRE(rig.Read(10 + index, WIDTH, HEIGHT) == expected);
    }
    CHECK(rig.context.Stats().staging_chunks_reused == 1);
}

TEST_CASE("NVN first uploads from GPU-only pools show the guest bytes of their submission",
          "[nvn][staging-reuse]") {
    auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    Rig rig(*vulkan, false, POOL_CPU_NO_ACCESS);
    constexpr u32 SIZE = 512;
    const auto source = MakeStorage(NVN_FORMAT_RGBA8, SIZE, SIZE, 1, PixelFormat::A8B8G8R8_UNORM,
                                    VK_FORMAT_A8B8G8R8_UNORM_PACK32);
    REQUIRE(source.layout.size == 1_MiB);
    std::array<std::vector<u8>, 4> images;
    for (u32 index = 0; index < images.size(); ++index) {
        images[index] = Gradient(SIZE, SIZE, static_cast<u8>(41 + index));
        const auto bytes = SwizzleLevel0(source, images[index], 4, SIZE, SIZE);
        std::memcpy(rig.texture_bytes + index * 1_MiB, bytes.data(), bytes.size());
    }
    for (u32 index = 0; index < images.size(); ++index) {
        const auto& expected = images[index];
        rig.context.CreateTexture(MakeTexture(10 + index, Rig::TEXTURE_POOL, index * 1_MiB,
                                              NVN_FORMAT_RGBA8, SIZE, SIZE));
        const auto shown = rig.Read(10 + index, SIZE, SIZE);
        std::memset(rig.texture_bytes + index * 1_MiB, 0xEE, 1_MiB);
        const size_t first_difference = static_cast<size_t>(
            std::ranges::mismatch(shown, expected).in1 - shown.begin());
        CAPTURE(index);
        CHECK(first_difference == expected.size());
    }
}

TEST_CASE("NVN window filters change actual presented pixels on every title and colour format",
          "[nvn][present-filter]") {
    auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    const auto format = GENERATE(VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_SRGB);
    const auto title =
        GENERATE(Settings::MarioKartWorldProgramId, Settings::OcarinaOfTimeProgramId);
    const u32 source_format = GENERATE(0x25u, 0x38u);
    const auto saved_filter = Settings::values.scaling_filter.GetValue();
    const auto saved_aa = Settings::values.anti_aliasing.GetValue();
    SCOPE_EXIT {
        Settings::values.scaling_filter.SetValue(saved_filter);
        Settings::values.anti_aliasing.SetValue(saved_aa);
    };
    Settings::values.anti_aliasing.SetValue(Settings::AntiAliasing::None);
    auto target = std::make_unique<FilterReadbackTarget>(*vulkan, format);
    auto* readback = target.get();
    Rig rig(*vulkan, false, POOL_CPU_CACHED, {}, {}, {}, {}, std::move(target));
    rig.context.SetTitleId(title);
    constexpr u32 WIDTH = 32;
    constexpr u32 HEIGHT = 24;
    auto source = MakeStorage(NVN_FORMAT_RGBA8, WIDTH, HEIGHT, 1, PixelFormat::A8B8G8R8_UNORM,
                              VK_FORMAT_A8B8G8R8_UNORM_PACK32);
    const auto bytes = SwizzleLevel0(source, Gradient(WIDTH, HEIGHT, 63), 4, WIDTH, HEIGHT);
    std::memcpy(rig.texture_bytes, bytes.data(), bytes.size());
    rig.context.CreateTexture(MakeTexture(10, Rig::TEXTURE_POOL, 0, source_format, WIDTH, HEIGHT));
    REQUIRE(rig.Read(10, WIDTH, HEIGHT).size() == WIDTH * HEIGHT * 4);
    const auto capture = [&](Settings::ScalingFilter filter) {
        Settings::values.scaling_filter.SetValue(filter);
        auto future = readback->Next();
        rig.context.Present({.seq = ++rig.seq,
                             .queue = 0,
                             .texture_serial = 10,
                             .window_slot = 0,
                             .present_interval = 1,
                             .crop = {.x = 2, .y = 1, .width = 28, .height = 20}});
        REQUIRE(future.wait_for(20s) == std::future_status::ready);
        auto result = future.get();
        REQUIRE(rig.context.Wait(rig.seq, 20s));
        REQUIRE(rig.context.Stats().ops_failed == 0);
        return result;
    };
    using Settings::ScalingFilter;
    const auto nearest = capture(ScalingFilter::NearestNeighbor);
    const auto bilinear = capture(ScalingFilter::Bilinear);
    REQUIRE(nearest != bilinear);
    for (const auto filter :
         {ScalingFilter::Bicubic, ScalingFilter::ZeroTangent, ScalingFilter::BSpline,
          ScalingFilter::Mitchell, ScalingFilter::Spline1, ScalingFilter::Gaussian,
          ScalingFilter::Lanczos, ScalingFilter::ScaleForce, ScalingFilter::Area,
          ScalingFilter::Mmpx, ScalingFilter::Fsr, ScalingFilter::Sgsr, ScalingFilter::SgsrEdge,
          ScalingFilter::Fsr3}) {
        INFO("filter " << static_cast<u32>(filter) << " format " << format << " title " << title);
        const auto filtered = capture(filter);
        CHECK(filtered != bilinear);
        CHECK(filtered.size() == bilinear.size());
        CHECK(capture(filter) == filtered);
    }
    CHECK(capture(ScalingFilter::NearestNeighbor) == nearest);
    CHECK(capture(ScalingFilter::Bilinear) == bilinear);
}

TEST_CASE("NVN presentation anti-aliasing changes only the cropped picture with every filter path",
          "[nvn][present-chain][present-filter]") {
    auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    using Settings::AntiAliasing;
    using Settings::ScalingFilter;
    const u32 source_format = GENERATE(0x25u, 0x38u);
    const auto frame_format = GENERATE(VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_SRGB);
    const u32 window_origin = GENERATE(0u, 1u);
    constexpr u32 SOURCE = 64;
    constexpr u32 OUTPUT = 48;
    constexpr s32 CROP = 8;
    auto target = std::make_unique<FilterReadbackTarget>(*vulkan, frame_format, OUTPUT, OUTPUT);
    auto* readback = target.get();
    Rig rig(*vulkan, false, POOL_CPU_CACHED, {}, {}, {}, {}, std::move(target));
    const auto saved_filter = Settings::values.scaling_filter.GetValue();
    const auto saved_aa = Settings::values.anti_aliasing.GetValue();
    SCOPE_EXIT {
        Settings::values.scaling_filter.SetValue(saved_filter);
        Settings::values.anti_aliasing.SetValue(saved_aa);
    };
    std::vector<u8> pixels(SOURCE * SOURCE * 4);
    for (u32 y = 0; y < SOURCE; ++y) {
        for (u32 x = 0; x < SOURCE; ++x) {
            u8* pixel = pixels.data() + (y * SOURCE + x) * 4;
            const bool in_crop = x >= CROP && x < CROP + OUTPUT && y >= CROP && y < CROP + OUTPUT;
            const u8 level = x * 2 > y * 3 ? 255 : 0;
            pixel[0] = in_crop ? level : 255;
            pixel[1] = in_crop ? level : 0;
            pixel[2] = in_crop ? level : 0;
            pixel[3] = 255;
        }
    }
    auto source = MakeStorage(NVN_FORMAT_RGBA8, SOURCE, SOURCE, 1, PixelFormat::A8B8G8R8_UNORM,
                              VK_FORMAT_A8B8G8R8_UNORM_PACK32);
    const auto swizzled = SwizzleLevel0(source, pixels, 4, SOURCE, SOURCE);
    std::memcpy(rig.texture_bytes, swizzled.data(), swizzled.size());
    rig.context.CreateTexture(MakeTexture(10, Rig::TEXTURE_POOL, 0, source_format, SOURCE, SOURCE));
    const auto capture = [&](ScalingFilter filter, AntiAliasing anti_aliasing) {
        Settings::values.scaling_filter.SetValue(filter);
        Settings::values.anti_aliasing.SetValue(anti_aliasing);
        auto future = readback->Next();
        rig.context.Present({.seq = ++rig.seq,
                             .queue = 0,
                             .texture_serial = 10,
                             .present_interval = 1,
                             .crop = {.x = CROP, .y = CROP, .width = OUTPUT, .height = OUTPUT},
                             .window_origin = window_origin});
        REQUIRE(future.wait_for(20s) == std::future_status::ready);
        auto result = future.get();
        REQUIRE(rig.context.Wait(rig.seq, 20s));
        REQUIRE(rig.context.Stats().ops_failed == 0);
        return result;
    };
    for (const auto filter :
         {ScalingFilter::NearestNeighbor, ScalingFilter::Bilinear, ScalingFilter::ScaleForce,
          ScalingFilter::Lanczos, ScalingFilter::Fsr}) {
        const auto plain = capture(filter, AntiAliasing::None);
        for (const auto anti_aliasing : {AntiAliasing::Fxaa, AntiAliasing::Smaa}) {
            INFO("filter " << static_cast<u32>(filter) << " anti-aliasing "
                           << static_cast<u32>(anti_aliasing) << " source " << source_format
                           << " frame " << frame_format << " origin " << window_origin);
            const auto smooth = capture(filter, anti_aliasing);
            CHECK(smooth != plain);
            u32 far_off = 0;
            u32 coloured = 0;
            for (size_t i = 0; i < smooth.size(); i += 4) {
                far_off += std::abs(static_cast<int>(smooth[i + 1]) - plain[i + 1]) > 200;
                coloured += std::abs(static_cast<int>(smooth[i]) - smooth[i + 1]) > 8;
            }
            CHECK(far_off <= OUTPUT);
            CHECK(coloured == 0);
            CHECK(capture(filter, anti_aliasing) == smooth);
        }
        CHECK(capture(filter, AntiAliasing::None) == plain);
    }
}

#ifdef HAS_LSFG

namespace {

struct PresentedFrame {
    bool generated{};
    u32 index{};
    u32 count{};
};

class FrameGenTarget final : public Nvn::PresentTarget {
public:
    explicit FrameGenTarget(HeadlessVulkan& vk) : vulkan{vk} {}

    void Attach(Vulkan::MemoryAllocator& allocator) override {
        using namespace Vulkan;
        const auto& device = *vulkan.device;
        pass = CreateWrappedRenderPass(device, FORMAT, VK_IMAGE_LAYOUT_UNDEFINED);
        for (u32 index = 0; index < frames.size(); ++index) {
            Frame& frame = frames[index];
            frame.width = 160;
            frame.height = 90;
            frame.index = index;
            frame.format = FORMAT;
            frame.image = allocator.CreateImage({
                .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
                .imageType = VK_IMAGE_TYPE_2D,
                .format = FORMAT,
                .extent = {frame.width, frame.height, 1},
                .mipLevels = 1,
                .arrayLayers = 1,
                .samples = VK_SAMPLE_COUNT_1_BIT,
                .tiling = VK_IMAGE_TILING_OPTIMAL,
                .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                         VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_STORAGE_BIT,
                .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
                .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            });
            frame.image_view = CreateWrappedImageView(device, frame.image, FORMAT);
            frame.storage_view = CreateWrappedImageView(device, frame.image, FORMAT);
            frame.framebuffer = CreateWrappedFramebuffer(device, pass, frame.image_view,
                                                         {frame.width, frame.height});
            frame.render_ready = device.GetLogical().CreateSemaphore({
                .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
            });
            free_frames.push_back(&frame);
        }
    }

    Vulkan::Frame* AcquireFrame() override {
        Vulkan::Frame* const frame = TryAcquireFrame();
        if (frame == nullptr) {
            throw std::runtime_error("no free frame");
        }
        return frame;
    }

    Vulkan::Frame* TryAcquireFrame() override {
        if (free_frames.empty()) {
            return nullptr;
        }
        Vulkan::Frame* const frame = free_frames.back();
        free_frames.pop_back();
        frame->is_generated = false;
        frame->generation_index = 0;
        frame->generation_count = 0;
        return frame;
    }

    void ReleaseFrame(Vulkan::Frame* frame) override {
        free_frames.push_back(frame);
    }

    void PresentFrame(Vulkan::Frame* frame) override {
        using namespace Vulkan;
        const auto& device = *vulkan.device;
        const auto fence =
            device.GetLogical().CreateFence({.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO});
        const VkSemaphore ready = *frame->render_ready;
        const VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
        const VkSubmitInfo submit{
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .waitSemaphoreCount = 1,
            .pWaitSemaphores = &ready,
            .pWaitDstStageMask = &wait_stage,
        };
        {
            std::scoped_lock lock{vulkan.submit_mutex};
            vk::Check(device.GetGraphicsQueue().Submit(submit, *fence));
        }
        vk::Check(fence.Wait());
        {
            std::scoped_lock lock{mutex};
            presented.push_back(
                {frame->is_generated, frame->generation_index, frame->generation_count});
        }
        condition.notify_all();
        free_frames.push_back(frame);
    }

    void Detach() override {
        free_frames.clear();
        for (Vulkan::Frame& frame : frames) {
            frame = {};
        }
        pass = {};
    }

    s32 FrameFormat() const override {
        return static_cast<s32>(FORMAT);
    }

    size_t MaxExtraFrames() const override {
        return 6;
    }

    std::vector<PresentedFrame> Take() {
        std::unique_lock lock{mutex};
        condition.wait_for(lock, 20s, [this] {
            return !presented.empty() && !presented.back().generated;
        });
        return std::exchange(presented, {});
    }

private:
    static constexpr VkFormat FORMAT = VK_FORMAT_R8G8B8A8_UNORM;

    HeadlessVulkan& vulkan;
    std::array<Vulkan::Frame, 3> frames{};
    std::vector<Vulkan::Frame*> free_frames;
    Vulkan::vk::RenderPass pass;
    std::mutex mutex;
    std::condition_variable condition;
    std::vector<PresentedFrame> presented;
};

}

TEST_CASE("NVN presents generated frames before the real one and never waits for a free frame",
          "[nvn][frame-gen]") {
    auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    const VkFormatProperties properties =
        vulkan->device->GetPhysical().GetFormatProperties(VK_FORMAT_R8G8B8A8_UNORM);
    if ((properties.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) == 0) {
        SKIP("no storage support for the frame format");
    }
    const bool saved_enabled = Settings::values.frame_gen.GetValue();
    const auto saved_type = Settings::values.frame_gen_type.GetValue();
    const u32 saved_multiplier = Settings::values.frame_gen_multiplier.GetValue();
    const u32 saved_rate = Settings::values.frame_gen_target_rate.GetValue();
    SCOPE_EXIT {
        Settings::values.frame_gen.SetValue(saved_enabled);
        Settings::values.frame_gen_type.SetValue(saved_type);
        Settings::values.frame_gen_multiplier.SetValue(saved_multiplier);
        Settings::values.frame_gen_target_rate.SetValue(saved_rate);
    };
    Settings::values.frame_gen.SetValue(false);
    Settings::values.frame_gen_type.SetValue(Settings::FrameGenType::Fsr3);
    Settings::values.frame_gen_target_rate.SetValue(0);

    auto target = std::make_unique<FrameGenTarget>(*vulkan);
    auto* presents = target.get();
    Rig rig(*vulkan, false, POOL_CPU_CACHED, {}, {}, {}, {}, std::move(target));
    constexpr u32 WIDTH = 32;
    constexpr u32 HEIGHT = 24;
    const auto source = MakeStorage(NVN_FORMAT_RGBA8, WIDTH, HEIGHT, 1, PixelFormat::A8B8G8R8_UNORM,
                                    VK_FORMAT_A8B8G8R8_UNORM_PACK32);
    const auto bytes = SwizzleLevel0(source, Gradient(WIDTH, HEIGHT, 63), 4, WIDTH, HEIGHT);
    std::memcpy(rig.texture_bytes, bytes.data(), bytes.size());
    rig.context.CreateTexture(
        MakeTexture(10, Rig::TEXTURE_POOL, 0, NVN_FORMAT_RGBA8, WIDTH, HEIGHT));
    auto next_present = std::chrono::steady_clock::now();
    const auto present = [&] {
        next_present = std::max(next_present + 20ms, std::chrono::steady_clock::now());
        std::this_thread::sleep_until(next_present);
        rig.context.Present(
            {.seq = ++rig.seq, .queue = 0, .texture_serial = 10, .present_interval = 1});
        REQUIRE(rig.context.Wait(rig.seq, 20s));
        REQUIRE(rig.context.Stats().ops_failed == 0);
        return presents->Take();
    };
    const auto until = [&](size_t wanted) {
        const auto deadline = std::chrono::steady_clock::now() + 20s;
        std::vector<PresentedFrame> result = present();
        while (result.size() != wanted && std::chrono::steady_clock::now() < deadline) {
            result = present();
        }
        return result;
    };

    REQUIRE(present().size() == 1);

    Settings::values.frame_gen.SetValue(true);
    Settings::values.frame_gen_multiplier.SetValue(2);
    const auto doubled = until(2);
    REQUIRE(doubled.size() == 2);
    CHECK(doubled[0].generated);
    CHECK(doubled[0].index == 0);
    CHECK(doubled[0].count == 1);
    CHECK_FALSE(doubled[1].generated);

    Settings::values.frame_gen_multiplier.SetValue(4);
    const auto limited = until(3);
    REQUIRE(limited.size() == 3);
    CHECK(limited[0].generated);
    CHECK(limited[1].generated);
    CHECK(limited[1].index == 1);
    CHECK(limited[1].count == 3);
    CHECK_FALSE(limited[2].generated);

    Settings::values.frame_gen.SetValue(false);
    const auto plain = present();
    REQUIRE(plain.size() == 1);
    CHECK_FALSE(plain[0].generated);
}

#endif

TEST_CASE("NVN presentation area filter averages the cropped picture",
          "[nvn][screenshot][present-filter]") {
    auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    const u32 window_origin = GENERATE(0u, 1u);
    constexpr u32 SOURCE = 8;
    constexpr u32 OUTPUT = 3;
    auto target =
        std::make_unique<FilterReadbackTarget>(*vulkan, VK_FORMAT_R8G8B8A8_UNORM, OUTPUT, OUTPUT);
    auto* readback = target.get();
    Rig rig(*vulkan, false, POOL_CPU_CACHED, {}, {}, {}, {}, std::move(target));
    const auto saved_filter = Settings::values.scaling_filter.GetValue();
    const auto saved_aa = Settings::values.anti_aliasing.GetValue();
    SCOPE_EXIT {
        Settings::values.scaling_filter.SetValue(saved_filter);
        Settings::values.anti_aliasing.SetValue(saved_aa);
    };
    Settings::values.anti_aliasing.SetValue(Settings::AntiAliasing::None);
    std::array<u8, SOURCE * SOURCE * 4> pixels{};
    for (u32 y = 0; y < SOURCE; ++y) {
        for (u32 x = 0; x < SOURCE; ++x) {
            u8* pixel = pixels.data() + (y * SOURCE + x) * 4;
            const bool in_crop = x >= 2 && x < 7 && y >= 2 && y < 7;
            pixel[0] = in_crop ? 0 : 255;
            pixel[1] = in_crop && x == 3 ? 255 : 0;
            pixel[2] = in_crop && y == 5 ? 255 : 0;
            pixel[3] = 255;
        }
    }
    auto source = MakeStorage(NVN_FORMAT_RGBA8, SOURCE, SOURCE, 1, PixelFormat::A8B8G8R8_UNORM,
                              VK_FORMAT_A8B8G8R8_UNORM_PACK32);
    const auto swizzled = SwizzleLevel0(source, pixels, 4, SOURCE, SOURCE);
    std::memcpy(rig.texture_bytes, swizzled.data(), swizzled.size());
    rig.context.CreateTexture(
        MakeTexture(10, Rig::TEXTURE_POOL, 0, NVN_FORMAT_RGBA8, SOURCE, SOURCE));
    Settings::values.scaling_filter.SetValue(Settings::ScalingFilter::Area);
    auto ready = readback->Next();
    rig.context.Present({.seq = ++rig.seq,
                         .queue = 0,
                         .texture_serial = 10,
                         .present_interval = 1,
                         .crop = {.x = 2, .y = 2, .width = 5, .height = 5},
                         .window_origin = window_origin});
    REQUIRE(ready.wait_for(20s) == std::future_status::ready);
    const auto filtered = ready.get();
    REQUIRE(rig.context.Wait(rig.seq, 20s));
    REQUIRE(filtered.size() == OUTPUT * OUTPUT * 4);

    constexpr std::array expected{102, 51, 0};
    for (u32 y = 0; y < OUTPUT; ++y) {
        const u32 blue_row = window_origin == 0 ? y : OUTPUT - 1 - y;
        for (u32 x = 0; x < OUTPUT; ++x) {
            const u8* pixel = filtered.data() + (y * OUTPUT + x) * 4;
            CHECK(pixel[0] <= 1);
            CHECK(std::abs(static_cast<int>(pixel[1]) - expected[x]) <= 10);
            CHECK(std::abs(static_cast<int>(pixel[2]) - expected[blue_row]) <= 10);
            CHECK(pixel[3] == 255);
        }
    }
}

TEST_CASE("NVN bicubic reduction keeps flat colour, stays in the crop and keeps edges sharp",
          "[nvn][screenshot][present-filter]") {
    auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    constexpr u32 SOURCE = 32;
    constexpr u32 CROP = 30;
    constexpr u32 OUTPUT = 28;
    auto target = std::make_unique<FilterReadbackTarget>(*vulkan, VK_FORMAT_R8G8B8A8_UNORM, OUTPUT,
                                                         OUTPUT);
    auto* readback = target.get();
    Rig rig(*vulkan, false, POOL_CPU_CACHED, {}, {}, {}, {}, std::move(target));
    const auto saved_filter = Settings::values.scaling_filter.GetValue();
    const auto saved_aa = Settings::values.anti_aliasing.GetValue();
    SCOPE_EXIT {
        Settings::values.scaling_filter.SetValue(saved_filter);
        Settings::values.anti_aliasing.SetValue(saved_aa);
    };
    Settings::values.anti_aliasing.SetValue(Settings::AntiAliasing::None);
    std::array<u8, SOURCE * SOURCE * 4> pixels{};
    for (u32 y = 0; y < SOURCE; ++y) {
        for (u32 x = 0; x < SOURCE; ++x) {
            const bool in_crop = x >= 1 && x <= CROP && y >= 1 && y <= CROP;
            u8* pixel = pixels.data() + (y * SOURCE + x) * 4;
            pixel[0] = in_crop ? 0 : 255;
            pixel[1] = in_crop ? 100 : 255;
            pixel[2] = in_crop && x > CROP / 2 ? 200 : 40;
            pixel[3] = 255;
        }
    }
    auto source = MakeStorage(NVN_FORMAT_RGBA8, SOURCE, SOURCE, 1, PixelFormat::A8B8G8R8_UNORM,
                              VK_FORMAT_A8B8G8R8_UNORM_PACK32);
    const auto swizzled = SwizzleLevel0(source, pixels, 4, SOURCE, SOURCE);
    std::memcpy(rig.texture_bytes, swizzled.data(), swizzled.size());
    rig.context.CreateTexture(
        MakeTexture(10, Rig::TEXTURE_POOL, 0, NVN_FORMAT_RGBA8, SOURCE, SOURCE));
    Settings::values.scaling_filter.SetValue(Settings::ScalingFilter::ScaleForce);
    auto ready = readback->Next();
    rig.context.Present({.seq = ++rig.seq,
                         .queue = 0,
                         .texture_serial = 10,
                         .present_interval = 1,
                         .crop = {.x = 1, .y = 1, .width = CROP, .height = CROP}});
    REQUIRE(ready.wait_for(20s) == std::future_status::ready);
    const auto filtered = ready.get();
    REQUIRE(rig.context.Wait(rig.seq, 20s));
    REQUIRE(filtered.size() == OUTPUT * OUTPUT * 4);
    for (u32 y = 0; y < OUTPUT; ++y) {
        u32 between = 0;
        for (u32 x = 0; x < OUTPUT; ++x) {
            const u8* pixel = filtered.data() + (y * OUTPUT + x) * 4;
            CHECK(pixel[0] <= 1);
            CHECK(std::abs(static_cast<int>(pixel[1]) - 100) <= 1);
            CHECK(pixel[3] == 255);
            between += pixel[2] > 60 && pixel[2] < 180;
            if (x < OUTPUT / 2 - 3) {
                CHECK(std::abs(static_cast<int>(pixel[2]) - 40) <= 1);
            }
            if (x > OUTPUT / 2 + 2) {
                CHECK(std::abs(static_cast<int>(pixel[2]) - 200) <= 1);
            }
        }
        CHECK(between <= 1);
    }
}

TEST_CASE("NVN aligned area reduction preserves crop and transfer functions",
          "[nvn][screenshot][present-filter]") {
    auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    const auto frame_format = GENERATE(VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_SRGB);
    const u32 source_format = GENERATE(0x25u, 0x38u);
    const u32 ratio = GENERATE(2u, 4u);
    constexpr u32 SOURCE = 16;
    constexpr u32 OUTPUT = 3;
    const u32 crop_end = 1 + ratio * OUTPUT;
    auto target = std::make_unique<FilterReadbackTarget>(*vulkan, frame_format, OUTPUT, OUTPUT);
    auto* readback = target.get();
    Rig rig(*vulkan, false, POOL_CPU_CACHED, {}, {}, {}, {}, std::move(target));
    const auto saved_filter = Settings::values.scaling_filter.GetValue();
    const auto saved_aa = Settings::values.anti_aliasing.GetValue();
    SCOPE_EXIT {
        Settings::values.scaling_filter.SetValue(saved_filter);
        Settings::values.anti_aliasing.SetValue(saved_aa);
    };
    Settings::values.anti_aliasing.SetValue(Settings::AntiAliasing::None);

    std::array<u8, SOURCE * SOURCE * 4> pixels{};
    for (u32 y = 0; y < SOURCE; ++y) {
        for (u32 x = 0; x < SOURCE; ++x) {
            const bool in_crop = x >= 1 && x < crop_end && y >= 1 && y < crop_end;
            u8* pixel = pixels.data() + (y * SOURCE + x) * 4;
            pixel[0] = in_crop ? 0 : 255;
            pixel[1] = in_crop && (x - 1) % ratio == 0 ? 255 : 0;
            pixel[2] = in_crop && (y - 1) / ratio == 1 && (x + y) % 2 == 0 ? 255 : 0;
            pixel[3] = 255;
        }
    }
    auto source = MakeStorage(NVN_FORMAT_RGBA8, SOURCE, SOURCE, 1, PixelFormat::A8B8G8R8_UNORM,
                              VK_FORMAT_A8B8G8R8_UNORM_PACK32);
    const auto swizzled = SwizzleLevel0(source, pixels, 4, SOURCE, SOURCE);
    std::memcpy(rig.texture_bytes, swizzled.data(), swizzled.size());
    rig.context.CreateTexture(MakeTexture(10, Rig::TEXTURE_POOL, 0, source_format, SOURCE, SOURCE));
    Settings::values.scaling_filter.SetValue(Settings::ScalingFilter::Area);
    auto ready = readback->Next();
    rig.context.Present({.seq = ++rig.seq,
                         .queue = 0,
                         .texture_serial = 10,
                         .present_interval = 1,
                         .crop = {.x = 1,
                                  .y = 1,
                                  .width = static_cast<s32>(crop_end - 1),
                                  .height = static_cast<s32>(crop_end - 1)}});
    REQUIRE(ready.wait_for(20s) == std::future_status::ready);
    const auto filtered = ready.get();
    REQUIRE(rig.context.Wait(rig.seq, 20s));
    REQUIRE(filtered.size() == OUTPUT * OUTPUT * 4);

    const bool srgb = frame_format == VK_FORMAT_R8G8B8A8_SRGB;
    const int half = srgb ? 188 : 128;
    const int expected_green = ratio == 2 ? half : (srgb ? 137 : 64);
    for (u32 y = 0; y < OUTPUT; ++y) {
        for (u32 x = 0; x < OUTPUT; ++x) {
            const u8* pixel = filtered.data() + (y * OUTPUT + x) * 4;
            CHECK(pixel[0] <= 1);
            CHECK(std::abs(static_cast<int>(pixel[1]) - expected_green) <= 2);
            CHECK(std::abs(static_cast<int>(pixel[2]) - (y == 1 ? half : 0)) <= 2);
            CHECK(pixel[3] == 255);
        }
    }
}

TEST_CASE("MKW window filters process a saved gameplay image at display resolutions",
          "[.mkw-filter-capture]") {
    const char* input = std::getenv("EDEN_NX2_TEST_FILTER_INPUT_RGBA");
    const char* output = std::getenv("EDEN_NX2_TEST_FILTER_OUTPUT");
    if (!input || !output) {
        SKIP("set EDEN_NX2_TEST_FILTER_INPUT_RGBA and EDEN_NX2_TEST_FILTER_OUTPUT");
    }
    std::ifstream in(input, std::ios::binary);
    REQUIRE(in.good());
    u32 width{}, height{};
    in.read(reinterpret_cast<char*>(&width), sizeof(width));
    in.read(reinterpret_cast<char*>(&height), sizeof(height));
    REQUIRE(width == 1280);
    REQUIRE(height == 720);
    std::vector<u8> pixels(static_cast<size_t>(width) * height * 4);
    in.read(reinterpret_cast<char*>(pixels.data()), static_cast<std::streamsize>(pixels.size()));
    REQUIRE(in.good());
    auto vulkan = MakeHeadlessVulkan();
    REQUIRE(vulkan);
    const auto saved_filter = Settings::values.scaling_filter.GetValue();
    const auto saved_aa = Settings::values.anti_aliasing.GetValue();
    SCOPE_EXIT {
        Settings::values.scaling_filter.SetValue(saved_filter);
        Settings::values.anti_aliasing.SetValue(saved_aa);
    };
    Settings::values.anti_aliasing.SetValue(Settings::AntiAliasing::None);
    const u32 source_format = GENERATE(0x25u, 0x38u);
    const std::filesystem::path directory =
        std::filesystem::path(output) / (source_format == 0x25 ? "unorm" : "srgb");
    std::filesystem::create_directories(directory);
    std::string csv =
        "width,height,filter,changed_pixels,changed_over_1,pixels,mean_abs_rgb,max_rgb_delta\n";
    using Settings::ScalingFilter;
    const std::array filters{ScalingFilter::NearestNeighbor,
                             ScalingFilter::Bilinear,
                             ScalingFilter::Bicubic,
                             ScalingFilter::ZeroTangent,
                             ScalingFilter::BSpline,
                             ScalingFilter::Mitchell,
                             ScalingFilter::Spline1,
                             ScalingFilter::Gaussian,
                             ScalingFilter::Lanczos,
                             ScalingFilter::ScaleForce,
                             ScalingFilter::Area,
                             ScalingFilter::Mmpx,
                             ScalingFilter::Fsr,
                             ScalingFilter::Sgsr,
                             ScalingFilter::SgsrEdge,
                             ScalingFilter::Fsr3};
    struct Size {
        u32 width;
        u32 height;
    };
    for (const auto size : {Size{1280, 720}, Size{1920, 1080}, Size{2560, 1440}}) {
        auto target = std::make_unique<FilterReadbackTarget>(*vulkan, VK_FORMAT_B8G8R8A8_UNORM,
                                                             size.width, size.height);
        auto* readback = target.get();
        Rig rig(*vulkan, false, POOL_CPU_CACHED, {}, {}, {}, {}, std::move(target));
        rig.context.SetTitleId(Settings::MarioKartWorldProgramId);
        auto source = MakeStorage(NVN_FORMAT_RGBA8, width, height, 1, PixelFormat::A8B8G8R8_UNORM,
                                  VK_FORMAT_A8B8G8R8_UNORM_PACK32);
        const auto bytes = SwizzleLevel0(source, pixels, 4, width, height);
        REQUIRE(bytes.size() <= 4_MiB);
        std::memcpy(rig.texture_bytes, bytes.data(), bytes.size());
        rig.context.CreateTexture(
            MakeTexture(10, Rig::TEXTURE_POOL, 0, source_format, width, height));
        REQUIRE(rig.Read(10, 1, 1).size() == 4);
        const auto capture = [&](ScalingFilter filter) {
            Settings::values.scaling_filter.SetValue(filter);
            auto future = readback->Next();
            rig.context.Present({.seq = ++rig.seq,
                                 .queue = 0,
                                 .texture_serial = 10,
                                 .window_slot = 0,
                                 .present_interval = 1});
            REQUIRE(future.wait_for(30s) == std::future_status::ready);
            auto result = future.get();
            REQUIRE(rig.context.Wait(rig.seq, 30s));
            REQUIRE(rig.context.Stats().ops_failed == 0);
            for (size_t i = 0; i < result.size(); i += 4) {
                std::swap(result[i], result[i + 2]);
            }
            return result;
        };
        const auto bilinear = capture(ScalingFilter::Bilinear);
        for (const auto filter : filters) {
            INFO("output " << size.width << "x" << size.height << ", filter "
                           << static_cast<u32>(filter));
            const auto filtered = capture(filter);
            REQUIRE(filtered.size() == bilinear.size());
            CHECK(capture(filter) == filtered);
            u64 changed = 0, changed_over_1 = 0, sum = 0;
            u32 maximum = 0;
            std::array<s64, 3> drift{};
            for (size_t i = 0; i < filtered.size(); i += 4) {
                u32 pixel_max = 0;
                for (size_t c = 0; c < 3; ++c) {
                    const s32 delta = s32{filtered[i + c]} - s32{bilinear[i + c]};
                    const u32 magnitude = static_cast<u32>(std::abs(delta));
                    sum += magnitude;
                    drift[c] += delta;
                    pixel_max = (std::max)(pixel_max, magnitude);
                }
                changed += pixel_max > 0;
                changed_over_1 += pixel_max > 1;
                maximum = (std::max)(maximum, pixel_max);
            }
            const u64 count = u64{size.width} * size.height;
            const double mean = static_cast<double>(sum) / static_cast<double>(count * 3);
            csv += fmt::format("{},{},{},{},{},{},{:.6f},{}\n", size.width, size.height,
                               static_cast<u32>(filter), changed, changed_over_1, count, mean,
                               maximum);
            for (const auto channel : drift) {
                CHECK(std::abs(channel) < static_cast<s64>(count * 3));
            }
            if (filter == ScalingFilter::ScaleForce && size.width > width) {
                CHECK(changed_over_1 > count / 100);
                WARN("ScaleForce "
                     << size.width << "x" << size.height << ": "
                     << (100.0 * static_cast<double>(changed_over_1) / static_cast<double>(count))
                     << "% pixels differ by >1 from bilinear; mean RGB delta " << mean);
            }
            if (size.width == width &&
                (filter == ScalingFilter::NearestNeighbor ||
                 (filter == ScalingFilter::ScaleForce && source_format == 0x25))) {
                u32 identity_error = 0;
                for (size_t i = 0; i < pixels.size(); i += 4) {
                    for (size_t c = 0; c < 3; ++c) {
                        identity_error =
                            (std::max)(identity_error,
                                       static_cast<u32>(
                                           std::abs(s32{pixels[i + c]} - s32{filtered[i + c]})));
                    }
                }
                CHECK(identity_error <= 1);
            }
            REQUIRE(Common::DiagRequest::WritePng(directory / fmt::format("{}x{}-filter-{}.png",
                                                                          size.width, size.height,
                                                                          static_cast<u32>(filter)),
                                                  size.width, size.height, filtered));
        }
    }
    REQUIRE(Common::DiagRequest::WriteTextFile(directory / "metrics.csv", csv));
}

TEST_CASE("MKW buffer lookup cache follows pool replacement and virtual remaps", "[nvn][mkw]") {
    auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    auto impl =
        std::make_unique<Nvn::Context::Impl>(*vulkan->device, vulkan->submit_mutex, nullptr,
                                             Nvn::ContextOptions{.background_backing = false});
    impl->mario_kart_world = GENERATE(false, true);
    impl->CreatePoolNow({.serial = 1, .guest_address = 0x10000, .size = 0x10000});
    impl->CreatePoolNow({.serial = 2, .guest_address = 0x30000, .size = 0x10000});
    impl->CreatePoolNow(
        {.serial = 3, .guest_address = 0x50000, .size = 0x10000, .flags = POOL_VIRTUAL});
    const auto resolve = [&](u64 address, u64 size, u64 serial, u64 expected_offset) {
        Nvn::Pool* pool = nullptr;
        u64 offset = ~u64{0};
        REQUIRE(impl->ResolveBuffer(address, size, pool, offset));
        REQUIRE(pool->serial == serial);
        REQUIRE(offset == expected_offset);
    };
    resolve(0x10120, 64, 1, 0x120);
    resolve(0x10120, 64, 1, 0x120);
    resolve(0x10140, 128, 1, 0x140);
    CHECK(impl->mkw_resolve_hits == 2u);
    impl->CreatePoolNow({.serial = 4, .guest_address = 0x10100, .size = 0x100});
    resolve(0x100c0, 128, 1, 0xc0);
    resolve(0x10120, 64, 4, 0x20);
    impl->DestroyNow(4);
    resolve(0x10120, 64, 1, 0x120);
    impl->MapVirtualNow(3, {{0, 1, 0x200, 0x1000}});
    resolve(0x50040, 64, 1, 0x240);
    resolve(0x50040, 64, 1, 0x240);
    const u64 hits = impl->mkw_resolve_hits;
    resolve(0x50050, 32, 1, 0x250);
    CHECK(impl->mkw_resolve_hits == hits + 1);
    impl->MapVirtualNow(3, {{0x1000, 2, 0, 0x1000}});
    resolve(0x50fc0, 64, 1, 0x11c0);
    Nvn::Pool* crossing = nullptr;
    u64 at = 0;
    CHECK_FALSE(impl->ResolveBuffer(0x50ff0, 32, crossing, at));
    resolve(0x51000, 32, 2, 0);
    impl->MapVirtualNow(3, {{0, 2, 0x400, 0x1000}});
    resolve(0x50040, 64, 2, 0x440);
    impl->MapVirtualNow(3, {{0, 0, 0, 0x1000}});
    Nvn::Pool* pool = nullptr;
    u64 offset = 0;
    REQUIRE_FALSE(impl->ResolveBuffer(0x50040, 64, pool, offset));
    REQUIRE_FALSE(impl->ResolveBuffer(0x3fff0, 32, pool, offset));
    resolve(0x3fff0, 16, 2, 0xfff0);
}

TEST_CASE("NVN resource retirement checks new entries even with unchanged completion",
          "[nvn][nvn-views]") {
    auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    Nvn::Context::Impl impl(*vulkan->device, vulkan->submit_mutex, nullptr,
                            {.background_backing = false});
    std::vector<u32> freed;
    const auto defer = [&](u32 id, u64 seq) {
        impl.retired.push_back({seq, [&, id] { freed.push_back(id); }});
        impl.RetireCompleted();
    };
    impl.completed_seq = 4;
    defer(1, 6);
    defer(2, 5);
    defer(3, 4);
    defer(4, 8);
    defer(5, 0);
    CHECK(freed == std::vector<u32>{3, 5});
    CHECK(impl.retired.size() == 3);
    impl.completed_seq = 5;
    impl.RetireCompleted();
    CHECK(freed == std::vector<u32>{3, 5, 2});
    defer(6, 4);
    impl.completed_seq = 8;
    impl.RetireCompleted();
    CHECK(freed == std::vector<u32>{3, 5, 2, 6, 1, 4});
    CHECK(impl.retired.empty());
    defer(7, 8);
    CHECK(freed.back() == 7);
    CHECK(impl.retired.empty());
}

TEST_CASE("NVN storage trim drops exactly the destroyed pool's range", "[nvn][nvn-views]") {
    auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    using Impl = Nvn::Context::Impl;
    Impl impl(*vulkan->device, vulkan->submit_mutex, nullptr, {.background_backing = false});
    const auto add = [&](u64 serial, u64 offset) {
        auto storage = std::make_shared<Nvn::Storage>();
        storage->pool_serial = serial;
        storage->pool_offset = offset;
        Impl::StorageKey key{};
        key.pool_serial = serial;
        key.offset = offset;
        key.size = 4096;
        impl.CacheStorage(key, storage);
        impl.storage_index[serial].spans.emplace(offset, storage.get());
        return storage;
    };
    const auto before = add(1, 4096);
    const auto first = add(2, 0);
    const auto last = add(2, 8192);
    const auto after = add(3, 0);
    for (auto* storage : {first.get(), after.get()}) {
        storage->host.format = VK_FORMAT_R8G8B8A8_UNORM;
        storage->extent = {4, 4, 1};
        storage->usage = VK_IMAGE_USAGE_SAMPLED_BIT;
        storage->vram_bytes = 64;
        REQUIRE(impl.EnsureImage(*storage));
    }
    REQUIRE(impl.resident_count == 2);
    impl.EvictPoolStorages(2);
    REQUIRE(impl.storage_entries.size() == 2);
    REQUIRE(impl.resident_count == 1);
    CHECK(impl.storage_cache_bytes == 64);
    CHECK(impl.storage_entries.front()->second == after);
    CHECK(impl.storage_entries.back()->second == before);
    CHECK(after->cache_slot == 0);
    CHECK(before->cache_slot == 1);
    CHECK(impl.storage_cache.size() == 2);
    CHECK(impl.storage_index.size() == 2);
    CHECK_FALSE(impl.storage_index.contains(2));
    CHECK(before->cached);
    CHECK_FALSE(first->cached);
    CHECK_FALSE(last->cached);
    CHECK(after->cached);
    impl.EvictPoolStorages(2);
    CHECK(impl.stats.storages_evicted.load() == 2);
    impl.EvictPoolStorages(3);
    impl.EvictPoolStorages(1);
    CHECK(impl.storage_cache.empty());
    CHECK(impl.storage_entries.empty());
    CHECK(impl.resident_count == 0);
    CHECK(impl.storage_cache_bytes == 0);
    CHECK(impl.storage_index.empty());
}

TEST_CASE("NVN image views share exact keys until the image or last texture retires", "[nvn][nvn-views]") {
    auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    Nvn::Context::Impl impl(*vulkan->device, vulkan->submit_mutex, nullptr,
                            {.background_backing = false});
    auto& resources = *impl.draw_resources;
    constexpr Nvn::ViewKey key{
        .format = VK_FORMAT_R8G8B8A8_UNORM,
        .type = VK_IMAGE_VIEW_TYPE_2D,
        .aspect = VK_IMAGE_ASPECT_COLOR_BIT,
        .levels = 1,
        .layers = 1,
    };
    Nvn::Texture primary{.serial = 1, .storage = std::make_shared<Nvn::Storage>()};
    Nvn::Texture alias{.serial = 2, .storage = primary.storage};
    Nvn::Texture other{.serial = 3, .storage = std::make_shared<Nvn::Storage>()};
    for (auto* storage : {primary.storage.get(), other.storage.get()}) {
        storage->host.format = key.format;
        storage->extent = {4, 4, 1};
        storage->usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
        REQUIRE(impl.EnsureImage(*storage));
    }
    const auto a = resources.GetView(primary, key, true);
    const auto b = resources.GetView(alias, key);
    const auto c = resources.GetView(other, key);
    REQUIRE(a != VK_NULL_HANDLE);
    REQUIRE(b == a);
    REQUIRE(c != VK_NULL_HANDLE);
    CHECK(c != a);
    auto swizzled = key;
    swizzled.swizzle = VK_COMPONENT_SWIZZLE_ONE;
    const auto alternate = resources.GetView(alias, swizzled);
    REQUIRE(alternate != VK_NULL_HANDLE);
    CHECK(alternate != a);
    CHECK(resources.GetView(primary, swizzled) == alternate);
    const u64 epoch = primary.storage->view_epoch;
    const u64 unrelated = other.storage->view_epoch;
    const u64 framebuffer = resources.framebuffer_views_epoch;
    auto detached = resources.TakeStorageViews(*primary.storage);
    CHECK(detached.size() == 2);
    CHECK(primary.storage->view_epoch != epoch);
    CHECK(other.storage->view_epoch == unrelated);
    CHECK(resources.framebuffer_views_epoch != framebuffer);
    CHECK(resources.GetView(other, key) == c);
    const auto replacement = resources.GetView(primary, key);
    REQUIRE(replacement != VK_NULL_HANDLE);
    CHECK(replacement != a);
    const auto restored = resources.GetView(alias, key);
    REQUIRE(restored != VK_NULL_HANDLE);
    CHECK(restored != b);
    CHECK(restored == replacement);
    primary.descriptor.view = replacement;
    const u64 before = resources.framebuffer_views_epoch;
    auto retired = resources.TakeViews(primary);
    REQUIRE(retired);
    REQUIRE(retired->views.size() == 1);
    CHECK(*retired->views[0].second == replacement);
    CHECK_FALSE(resources.TakeViews(primary));
    CHECK(resources.framebuffer_views_epoch == before);
    CHECK(resources.GetView(alias, key) == restored);
    CHECK(resources.GetView(other, key) == c);
    CHECK(other.storage->view_epoch == unrelated);
    CHECK(primary.descriptor.view == VK_NULL_HANDLE);
    CHECK(resources.GetView(primary, key) == replacement);
    auto last_alias = resources.TakeViews(alias);
    auto last_primary = resources.TakeViews(primary);
    last_primary.reset();
    retired.reset();
    REQUIRE(last_alias);
    CHECK(*last_alias->views[0].second == replacement);
    CHECK_FALSE(primary.storage->views.expired());
    last_alias.reset();
    CHECK(primary.storage->views.expired());
}

TEST_CASE("NVN storage trim prioritizes cold images over recently restored targets",
          "[nvn][nvn-storage-pressure]") {
    constexpr Nvn::StorageTrimPlan ordinary{};
    constexpr Nvn::StorageTrimPlan soft{.pressure = true};
    constexpr Nvn::StorageTrimPlan hard{.hard = true, .pressure = true};
    CHECK_FALSE(ordinary.DeferRebuiltTarget(300, ~u64{0}, 80));
    CHECK(ordinary.DeferRebuiltTarget(300, 100, 80));
    CHECK(soft.DeferRebuiltTarget(300, 100, 80));
    CHECK_FALSE(hard.DeferRebuiltTarget(300, 100, 80));
    CHECK_FALSE(ordinary.DeferRebuiltTarget(500, 100, 360));
    CHECK_FALSE(ordinary.DeferRebuiltTarget(820, 100, 80));
    CHECK_FALSE(soft.DeferRebuiltTarget(100, 300, 60));
}

TEST_CASE("NVN storage trim still demotes idle images during sustained allocation",
          "[nvn][nvn-views]") {
    auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    using Impl = Nvn::Context::Impl;
    Impl impl(*vulkan->device, vulkan->submit_mutex, nullptr, {.background_backing = false});
    std::vector<std::shared_ptr<Nvn::Storage>> live;
    constexpr u64 bytes = 4 * 4 * 4;
    for (u64 i = 0; i < 256; ++i) {
        auto storage = std::make_shared<Nvn::Storage>();
        storage->host.format = VK_FORMAT_R8G8B8A8_UNORM;
        storage->extent = {4, 4, 1};
        storage->usage = VK_IMAGE_USAGE_SAMPLED_BIT;
        storage->vram_bytes = bytes;
        Impl::StorageKey key{};
        key.offset = i * bytes;
        key.size = bytes;
        impl.CacheStorage(key, storage);
        REQUIRE(impl.EnsureImage(*storage));
        storage->origin = Nvn::StorageOrigin::Cpu;
        storage->last_used_seq = 1;
        storage->touched_seq = 1;
        live.push_back(std::move(storage));
    }
    impl.completed_seq.store(1);
    live.front()->origin = Nvn::StorageOrigin::Gpu;
    live[1]->touched_seq = 2;
    live.back()->last_used_present = 300;
    impl.storage_cache_budget = 8 * bytes;
    for (u64 frame = 300; frame <= 308; ++frame) {
        impl.stats.presents.store(frame);
        impl.trim_floor_bytes = 0;
        impl.TrimStorageCache();
        CHECK(impl.storage_cache_bytes == live.size() * bytes);
        impl.TrimStorageCache(true, frame);
    }
    REQUIRE(impl.storage_cache_bytes < live.size() * bytes);
    REQUIRE(impl.storage_cache_bytes > impl.storage_cache_budget);
    impl.stats.presents.store(316);
    impl.TrimStorageCache(true, 316);
    CHECK(impl.storage_cache_bytes <= impl.storage_cache_budget);
    CHECK(live.front()->image);
    CHECK(live[1]->image);
    CHECK(live.back()->image);
    CHECK(impl.storage_cache.size() == live.size());
    const auto check_residency = [&] {
        REQUIRE(impl.storage_entries.size() == live.size());
        CHECK(impl.resident_count * bytes == impl.storage_cache_bytes);
        for (size_t i = 0; i < impl.storage_entries.size(); ++i) {
            const auto& storage = *impl.storage_entries[i]->second;
            CHECK(storage.cache_slot == i);
            CHECK(static_cast<bool>(storage.image) == (i < impl.resident_count));
        }
    };
    check_residency();
    impl.storage_cache_budget = live.size() * bytes;
    for (const auto& storage : live) {
        REQUIRE(impl.EnsureImage(*storage));
    }
    check_residency();
    CHECK(impl.resident_count == live.size());
}

TEST_CASE("NVN storage trim keeps cyclic textures and steadily drains a streaming burst",
          "[nvn][nvn-storage-pressure]") {
    auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    using Impl = Nvn::Context::Impl;
    Impl impl(*vulkan->device, vulkan->submit_mutex, nullptr, {.background_backing = false});
    constexpr u64 bytes = 4 * 4 * 4;
    constexpr size_t cycle = 6;
    constexpr size_t hot = cycle * 8;
    constexpr size_t burst = 512;
    std::vector<std::shared_ptr<Nvn::Storage>> live;
    for (size_t i = 0; i < hot + burst + 3; ++i) {
        auto s = std::make_shared<Nvn::Storage>();
        s->host.format = VK_FORMAT_R8G8B8A8_UNORM;
        s->extent = {4, 4, 1};
        s->usage = VK_IMAGE_USAGE_SAMPLED_BIT;
        s->vram_bytes = bytes;
        Impl::StorageKey key{};
        key.offset = i * bytes;
        key.size = bytes;
        impl.CacheStorage(key, s);
        REQUIRE(impl.EnsureImage(*s));
        s->origin = Nvn::StorageOrigin::Cpu;
        s->contents_valid = true;
        s->last_used_present = i < hot ? 200 : 0;
        s->last_used_seq = 1;
        s->touched_seq = 1;
        live.push_back(std::move(s));
    }
    live[hot]->bindless_active_count = 1;
    live[hot + 1]->touched_seq = 2;
    live[hot + 2]->origin = Nvn::StorageOrigin::Gpu;
    impl.completed_seq.store(1);
    const auto trim = [&](u64 frame, bool at_present) {
        impl.stats.presents.store(frame);
        const auto plan = Nvn::PlanStorageTrim(impl.storage_cache_bytes, 1024 * bytes, 96 * bytes,
                                               Nvn::MeasureStoragePressure(96 * bytes, 900 * bytes, 0));
        return impl.TrimResidentImages(plan, at_present, frame);
    };
    CHECK_FALSE(trim(200, false));
    CHECK(impl.resident_count == live.size());
    CHECK(trim(200, true));
    CHECK(impl.resident_count == live.size() - 192);
    for (u64 frame = 201; frame <= 320; ++frame) {
        for (size_t i = frame % cycle; i < hot; i += cycle) {
            REQUIRE(live[i]->image);
            CHECK(live[i]->image_gen == 1);
            CHECK(live[i]->contents_valid);
            live[i]->last_used_present = frame;
        }
        if (frame % 2 == 0) {
            trim(frame, true);
        }
    }
    CHECK(impl.resident_count == hot + 3);
    CHECK(impl.storage_cache_bytes == (hot + 3) * bytes);
    CHECK(live[hot]->image);
    CHECK(live[hot + 1]->image);
    CHECK(live[hot + 2]->image);
    CHECK_FALSE(live.back()->image);
    CHECK_FALSE(live.back()->contents_valid);
    REQUIRE(impl.EnsureImage(*live.back()));
    CHECK(live.back()->origin == Nvn::StorageOrigin::None);
    CHECK(impl.resident_count == hot + 4);
    live.back()->last_used_present = 599;
    CHECK_FALSE(trim(600, true));
    CHECK(impl.resident_count == 24);
    CHECK(live.back()->image);
}

TEST_CASE("NVN storage trim recycles only idle compatible images and retires their views",
          "[nvn][nvn-storage-pressure]") {
    auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    using Impl = Nvn::Context::Impl;
    Impl impl(*vulkan->device, vulkan->submit_mutex, nullptr, {.background_backing = false});
    constexpr Nvn::ViewKey view{
        .format = VK_FORMAT_R8G8B8A8_UNORM,
        .type = VK_IMAGE_VIEW_TYPE_2D,
        .aspect = VK_IMAGE_ASPECT_COLOR_BIT,
        .levels = 1,
        .layers = 1,
    };
    constexpr u64 bytes = 128 * 128 * 4;
    const auto make = [&](u64 id, VkImageUsageFlags extra = 0) {
        auto s = std::make_shared<Nvn::Storage>();
        s->host.format = view.format;
        s->extent = {128, 128, 1};
        s->usage = VK_IMAGE_USAGE_SAMPLED_BIT | extra;
        s->vram_bytes = bytes;
        Impl::StorageKey key{};
        key.offset = id * bytes;
        key.size = bytes;
        impl.CacheStorage(key, s);
        REQUIRE(impl.EnsureImage(*s));
        s->touched_seq = s->last_used_seq = 1;
        return s;
    };
    Nvn::Texture texture{.serial = 1, .storage = make(1)};
    auto& storage = *texture.storage;
    storage.origin = Nvn::StorageOrigin::Cpu;
    storage.contents_valid = true;
    const VkImage original = *storage.image;
    const u64 allocation = storage.image.GetMemoryBlock().size;
    REQUIRE(impl.draw_resources->GetView(texture, view) != VK_NULL_HANDLE);
    const u64 epoch = storage.view_epoch;
    const Nvn::StorageTrimPlan plan{.hard = true, .pressure = true, .recycle_budget = 64_MiB};
    impl.stats.presents.store(200);
    impl.TrimResidentImages(plan, true, 2);
    CHECK(storage.image);
    CHECK(impl.recycled_images.empty());
    impl.completed_seq.store(1);
    impl.TrimResidentImages(plan, true, 2);
    CHECK_FALSE(storage.image);
    CHECK(storage.view_epoch > epoch);
    CHECK(impl.image_recycle_bytes == allocation);
    REQUIRE(impl.recycled_images.size() == 1);
    auto incompatible = make(2, VK_IMAGE_USAGE_TRANSFER_DST_BIT);
    CHECK(*incompatible->image != original);
    CHECK(impl.stats.storages_recycled.load() == 0);
    auto next = make(3);
    REQUIRE(*next->image == original);
    CHECK(impl.image_recycle_bytes == 0);
    CHECK(impl.image_recycle_pool.empty());
    CHECK(impl.stats.storages_recycled.load() == 1);
    CHECK_FALSE(next->contents_valid);
    CHECK(next->current_layout == VK_IMAGE_LAYOUT_UNDEFINED);
    CHECK(next->origin == Nvn::StorageOrigin::None);

    next->origin = incompatible->origin = Nvn::StorageOrigin::Cpu;
    impl.stats.presents.store(400);
    impl.TrimResidentImages(plan, true, 3);
    REQUIRE(impl.recycled_images.size() == 2);
    impl.TrimRecycledImages(impl.recycled_images.back().vram_bytes, 401);
    REQUIRE(impl.recycled_images.size() == 1);
    CHECK(impl.image_recycle_pool.size() == 1);
    impl.TrimRecycledImages(plan.recycle_budget, 600);
    CHECK(impl.recycled_images.empty());
    CHECK(impl.image_recycle_pool.empty());
    CHECK(impl.image_recycle_bytes == 0);
}

TEST_CASE("NVN pool teardown reuses only completed unowned allocations",
          "[nvn][nvn-storage-pressure][nvn-pool-reuse]") {
    auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    using Impl = Nvn::Context::Impl;
    Impl impl(*vulkan->device, vulkan->submit_mutex, nullptr, {.background_backing = false});
    impl.storage_cache_budget = 4_GiB;
    impl.stats.presents.store(100);
    impl.completed_seq.store(4);
    const auto add = [&](u64 pool, u64 index) {
        auto s = std::make_shared<Nvn::Storage>();
        s->pool_serial = pool;
        s->host.format = VK_FORMAT_R8G8B8A8_UNORM;
        s->extent = {128, 128, 1};
        s->usage = VK_IMAGE_USAGE_SAMPLED_BIT;
        s->vram_bytes = 128 * 128 * 4;
        s->pool_offset = index * s->vram_bytes;
        Impl::StorageKey key{};
        key.pool_serial = pool;
        key.offset = s->pool_offset;
        key.size = s->vram_bytes;
        impl.CacheStorage(key, s);
        REQUIRE(impl.EnsureImage(*s));
        return s;
    };
    const auto held = add(1, 0);
    auto pending = add(1, 1);
    pending->last_used_seq = 2;
    pending->touched_seq = 5;
    pending.reset();
    auto finished = add(1, 2);
    finished->last_used_seq = 4;
    finished->contents_valid = true;
    const auto old = *finished->image;
    finished.reset();
    impl.EvictPoolStorages(1);
    CHECK(held->image);
    REQUIRE(impl.recycled_images.size() == 1);
    impl.TrimRecycledImages(Nvn::StorageTrimPlan::FULL_RECYCLE_BUDGET, 900);
    auto fresh = add(2, 0);
    REQUIRE(*fresh->image == old);
    CHECK_FALSE(fresh->contents_valid);
    CHECK(fresh->current_layout == VK_IMAGE_LAYOUT_UNDEFINED);
    CHECK(impl.recycled_images.empty());
    fresh.reset();
    impl.trim_device_excess = 1;
    impl.EvictPoolStorages(2);
    CHECK(impl.recycled_images.empty());
    impl.trim_device_excess = 0;
    add(3, 0);
    impl.EvictPoolStorages(3);
    REQUIRE(impl.recycled_images.size() == 1);
    impl.TrimRecycledImages(Nvn::StorageTrimPlan::FULL_RECYCLE_BUDGET, 3700);
    CHECK(impl.recycled_images.empty());
}

TEST_CASE("NVN storage trim keeps the current scaled image through a native readback",
          "[nvn][nvn-storage-pressure][rescale]") {
    auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    using Impl = Nvn::Context::Impl;
    Impl impl(*vulkan->device, vulkan->submit_mutex, nullptr, {.background_backing = false});
    constexpr u64 bytes = 16 * 8 * 4;
    auto s = std::make_shared<Nvn::Storage>();
    s->host.format = VK_FORMAT_R8G8B8A8_UNORM;
    s->extent = {16, 8, 1};
    s->aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    s->usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
               VK_IMAGE_USAGE_SAMPLED_BIT;
    s->vram_bytes = bytes;
    s->layout.size = bytes;
    impl.CacheStorage({}, s);
    REQUIRE(impl.EnsureImage(*s));
    s->scaled = Nvn::MakeScaledTwin(*s, {2, 0});
    REQUIRE(impl.EnsureImage(*s->scaled));
    const VkImage current = *s->scaled->image;
    const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    impl.ImmediateSubmit([&](Vulkan::vk::CommandBuffer cmd) {
        const VkImageMemoryBarrier ready{
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = current,
            .subresourceRange = range,
        };
        cmd.PipelineBarrier(VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                            ready);
        cmd.ClearColorImage(current, ready.newLayout, VkClearColorValue{{1.f, 0.f, 1.f, 1.f}}, range);
    });
    s->scaled->current_layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    s->origin = Nvn::StorageOrigin::Gpu;
    s->contents_valid = true;
    s->gpu_write_gen = s->sync_gen = 42;
    s->touched_seq = s->last_used_seq = 1;
    impl.stats.presents.store(200);
    impl.completed_seq.store(1);
    const Nvn::StorageTrimPlan plan{.hard = true, .pressure = true};
    s->scale_state = Nvn::Rescale::State::Both;
    impl.TrimResidentImages(plan, true, 2);
    REQUIRE(s->image);
    s->scale_state = Nvn::Rescale::State::Scaled;
    s->bindless_active_count = 1;
    impl.TrimResidentImages(plan, true, 2);
    REQUIRE(s->image);
    s->bindless_active_count = 0;
    impl.TrimResidentImages(plan, true, 2);
    CHECK_FALSE(s->image);
    CHECK(*s->scaled->image == current);
    CHECK(s->contents_valid);
    CHECK(s->origin == Nvn::StorageOrigin::Gpu);
    CHECK(s->gpu_write_gen == 42);
    CHECK(impl.storage_cache_bytes == 0);
    CHECK_FALSE(impl.StorageNeedsCommands(*s, false, 3, true));
    CHECK_FALSE(s->image);
    s->force_upload = true;
    CHECK(impl.StorageNeedsCommands(*s, false, 4, true));
    s->force_upload = false;
    SECTION("read back directly") {
        REQUIRE(impl.DownscaleNow(*s));
    }
    SECTION("read back by a save state") {
        s->desc.format = NVN_FORMAT_RGBA8;
        impl.pools.emplace(s->pool_serial, std::make_shared<Nvn::Pool>());
        auto texture = std::make_shared<Nvn::Texture>();
        texture->serial = 7;
        texture->storage = s;
        impl.textures.emplace(texture->serial, texture);
        std::vector<u8> saved;
        VC::GpuContentStats stats{};
        REQUIRE(impl.CaptureGpuContentsNow(
            [&](const VC::GpuContentHeader& header, std::span<const u8> data) {
                CHECK(header.serial == 7);
                saved.assign(data.begin(), data.end());
                return true;
            },
            stats));
        CHECK(stats.textures == 1);
        REQUIRE(saved.size() == bytes);
        CHECK(saved[0] == 0xFF);
        CHECK(saved[1] == 0x00);
        CHECK(saved[2] == 0xFF);
        impl.textures.clear();
        impl.pools.clear();
    }
    REQUIRE(s->image);
    CHECK(s->scale_state == Nvn::Rescale::State::Both);
    CHECK(impl.storage_cache_bytes == bytes);
    auto dst = impl.allocator->CreateBuffer({
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = bytes,
        .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    }, Vulkan::MemoryUsage::Download);
    impl.ImmediateSubmit([&](Vulkan::vk::CommandBuffer cmd) {
        const VkBufferImageCopy copy{
            .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
            .imageExtent = s->extent,
        };
        cmd.CopyImageToBuffer(*s->image, s->current_layout, *dst, copy);
        cmd.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0,
                            VkMemoryBarrier{.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                                            .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                                            .dstAccessMask = VK_ACCESS_HOST_READ_BIT});
    });
    dst.Invalidate();
    for (size_t i = 0; i < bytes; ++i) {
        REQUIRE(dst.Mapped()[i] == (i % 4 == 1 ? 0 : 255));
    }
}

TEST_CASE("NVN feedback images age only after their last lookup and GPU use",
          "[nvn][nvn-storage-pressure][nvn-views]") {
    auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    Nvn::Context::Impl impl(*vulkan->device, vulkan->submit_mutex, nullptr,
                            {.background_backing = false});
    auto& resources = *impl.draw_resources;
    auto source = std::make_shared<Nvn::Storage>();
    source->host.format = VK_FORMAT_R8G8B8A8_UNORM;
    source->extent = {128, 64, 1};
    constexpr u64 keep = 60;
    auto* cold = resources.GetScratch(*source, 0);
    REQUIRE(cold);
    cold->storage->touched_seq = 7;
    cold->copied.Record(source, &impl, 1, {0, 1, 0, 1});
    const std::weak_ptr<Nvn::Storage> image = cold->storage;
    const u64 serial = cold->texture->serial;
    const Nvn::ViewKey key{
        .format = source->host.format,
        .type = VK_IMAGE_VIEW_TYPE_2D,
        .aspect = VK_IMAGE_ASPECT_COLOR_BIT,
        .levels = 1,
        .layers = 1,
    };
    REQUIRE(resources.GetView(*cold->texture, key) != VK_NULL_HANDLE);
    const std::weak_ptr<Nvn::TextureViews> views = cold->texture->views;
    using Target = Nvn::DrawResources::RetypeTarget;
    auto* other = resources.GetRetypedScratch(*source, 1, Target::Row);
    REQUIRE(other);
    const u64 second_serial = other->texture->serial;
    impl.stats.presents.store(keep - 1);
    REQUIRE(resources.GetRetypedScratch(*source, 1, Target::Row)->texture->serial == second_serial);
    impl.completed_seq.store(6);
    resources.TrimScratchImages(keep, keep);
    REQUIRE(resources.scratch_images.size() == 2);
    impl.completed_seq.store(7);
    resources.TrimScratchImages(keep, keep);
    REQUIRE(resources.scratch_images.size() == 1);
    CHECK(image.expired());
    CHECK(views.expired());
    auto* fresh = resources.GetScratch(*source, 0);
    REQUIRE(fresh);
    CHECK(fresh->texture->serial != serial);
    CHECK_FALSE(fresh->copied.Serves(source, &impl, 1, {0, 1, 0, 1}));
    auto held = fresh->texture;
    resources.TrimScratchImages(3 * keep, keep);
    REQUIRE(resources.scratch_images.size() == 1);
    CHECK(resources.scratch_images.front().texture == held);
    auto in_use = held->storage;
    held.reset();
    resources.TrimScratchImages(3 * keep, keep);
    REQUIRE(resources.scratch_images.size() == 1);
    in_use.reset();
    resources.TrimScratchImages(3 * keep, keep);
    CHECK(resources.scratch_images.empty());
}

TEST_CASE("NVN storage trim revisits a scaled-only target when its texels are replaced",
          "[nvn][nvn-storage-pressure][rescale]") {
    auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    using Impl = Nvn::Context::Impl;
    Impl impl(*vulkan->device, vulkan->submit_mutex, nullptr, {.background_backing = false});
    auto& index = impl.storage_index[11];
    const auto target = [&](u32 width, u32 id) {
        auto s = std::make_shared<Nvn::Storage>(MakeStorage(
            NVN_FORMAT_RGBA8, width, 64, 1, PixelFormat::A8B8G8R8_UNORM,
            VK_FORMAT_R8G8B8A8_UNORM));
        s->pool_serial = 11;
        s->aspect = VK_IMAGE_ASPECT_COLOR_BIT;
        s->usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                   VK_IMAGE_USAGE_SAMPLED_BIT;
        s->vram_bytes = width * 64 * 4;
        impl.CacheStorage({.pool_serial = 11, .width = width, .host_caps = id}, s);
        index.Insert(*s);
        REQUIRE(impl.EnsureImage(*s));
        s->origin = Nvn::StorageOrigin::Gpu;
        s->contents_valid = true;
        s->gpu_write_gen = s->sync_gen = ++index.write_gen;
        return s;
    };
    auto old = target(64, 0);
    old->scaled = Nvn::MakeScaledTwin(*old, {2, 0});
    REQUIRE(impl.EnsureImage(*old->scaled));
    old->scale_state = Nvn::Rescale::State::Scaled;
    impl.stats.presents.store(100);
    impl.completed_seq.store(10);
    Nvn::StorageTrimPlan plan{.hard = true, .pressure = true};
    impl.TrimResidentImages(plan, true, 12);
    REQUIRE_FALSE(old->image);
    REQUIRE(old->HasNewerTwin());
    REQUIRE(impl.storage_cache_bytes == 0);
    REQUIRE(impl.resident_count == 1);

    SECTION("restoring the native does not evict borrowed overlap sources") {
        CHECK(index.images.size() == 1);
        auto other = target(32, 3);
        other->origin = Nvn::StorageOrigin::Cpu;
        std::weak_ptr<Nvn::Storage> borrowed = other;
        other.reset();
        impl.storage_cache_budget = 1;
        impl.stats.presents.store(200);
        impl.trim_next_present = 200;
        REQUIRE(impl.EnsureImage(*old));
        REQUIRE_FALSE(borrowed.expired());
        CHECK(impl.resident_count == 2);
        CHECK(index.images.size() == 2);
        impl.TrimStorageCache(true, 12);
        CHECK(borrowed.expired());
        CHECK(index.images.size() == 1);
    }
    SECTION("a newer target covers all guest texels") {
        const auto partial = target(63, 1);
        REQUIRE(partial->layout.size == old->layout.size);
        CHECK_FALSE(impl.StorageSuperseded(*old));
        impl.TrimResidentImages(plan, true, 12);
        REQUIRE(old->HasNewerTwin());

        const auto replacement = target(64, 2);
        REQUIRE(impl.StorageSuperseded(*old));
        const u64 remaining = partial->vram_bytes + replacement->vram_bytes;
        plan.target = remaining;
        old->scaled->touched_seq = 11;
        impl.TrimResidentImages(plan, true, 12);
        CHECK(old->HasNewerTwin());
        impl.completed_seq.store(11);
        old->scaled->bindless_active_count = 1;
        impl.TrimResidentImages(plan, true, 12);
        CHECK(old->HasNewerTwin());
        old->scaled->bindless_active_count = 0;
        SECTION("the game still has a texture") {
            impl.TrimResidentImages(plan, true, 12);
            REQUIRE_FALSE(old->scaled->image);
            CHECK_FALSE(old->contents_valid);
            CHECK(old->gpu_write_gen == 0);
            CHECK(old->scale_state == Nvn::Rescale::State::Native);
            CHECK(impl.storage_cache_bytes == remaining);
            CHECK(impl.resident_count == 2);
            CHECK(index.images.size() == 2);
            CHECK(impl.StorageNeedsCommands(*old, false, 13, true));
            REQUIRE(old->image);
            CHECK(impl.storage_cache_bytes == remaining + old->vram_bytes);
            CHECK(index.images.size() == 3);
            CHECK(impl.resident_count == 3);
        }
        SECTION("the game released the last texture") {
            old.reset();
            impl.TrimResidentImages(plan, true, 12);
            CHECK(impl.storage_cache.size() == 2);
            CHECK(impl.storage_cache_bytes == remaining);
            CHECK(impl.resident_count == 2);
            CHECK(index.images.size() == 2);
            CHECK(index.spans.size() == 2);
        }
    }
    impl.EvictPoolStorages(11);
    CHECK(impl.resident_count == 0);
    CHECK(impl.storage_cache_bytes == 0);
}

TEST_CASE("NVN storage trim measures the room for new and for spilled targets",
          "[nvn][nvn-storage-pressure]") {
    CHECK(Nvn::AllocationShortfall(0, 5_GiB, 64_MiB) == 0);
    CHECK(Nvn::AllocationShortfall(8_GiB, 7_GiB, 1_GiB) == 0);
    CHECK(Nvn::AllocationShortfall(8_GiB, 8_GiB - 16_MiB, 64_MiB) == 48_MiB);
    CHECK(Nvn::AllocationShortfall(8_GiB, 9_GiB, 64_MiB) == 64_MiB);

    CHECK(Nvn::SpillReturnCredit(0, 0) == 0);
    CHECK(Nvn::SpillReturnCredit(8_GiB, 4_GiB) == 64_MiB);
    CHECK(Nvn::SpillReturnCredit(8_GiB, 9_GiB) == 0);
    for (u64 used = 6_GiB; used <= 8_GiB; used += 16_MiB) {
        const u64 credit = Nvn::SpillReturnCredit(8_GiB, used);
        CHECK(Nvn::MeasureStoragePressure(8_GiB, used + credit, 0).excess ==
              Nvn::MeasureStoragePressure(8_GiB, used, 0).excess);
    }
}

TEST_CASE("NVN storage trim releases dead targets and keeps up with their creation",
          "[nvn][nvn-storage-pressure]") {
    auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    using Impl = Nvn::Context::Impl;
    Impl impl(*vulkan->device, vulkan->submit_mutex, nullptr, {.background_backing = false});
    auto pool = std::make_shared<Nvn::Pool>();
    pool->flags = Nvn::PoolFlag::CpuNoAccess;
    impl.pools.emplace(11, pool);
    auto& index = impl.storage_index[11];
    const auto target = [&](u32 width, u32 height, u32 id) {
        auto s = std::make_shared<Nvn::Storage>(MakeStorage(
            NVN_FORMAT_RGBA8, width, height, 1, PixelFormat::A8B8G8R8_UNORM,
            VK_FORMAT_R8G8B8A8_UNORM));
        s->pool_serial = 11;
        s->aspect = VK_IMAGE_ASPECT_COLOR_BIT;
        s->usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                   VK_IMAGE_USAGE_SAMPLED_BIT;
        s->vram_bytes = u64{width} * height * 4;
        impl.CacheStorage({.pool_serial = 11, .width = width, .host_caps = id}, s);
        index.Insert(*s);
        REQUIRE(impl.EnsureImage(*s));
        s->origin = Nvn::StorageOrigin::Gpu;
        s->contents_valid = true;
        s->gpu_write_gen = s->sync_gen = ++index.write_gen;
        s->touched_seq = s->last_used_seq = 1;
        return s;
    };
    impl.completed_seq.store(10);
    const Nvn::StorageTrimPlan hard{.hard = true, .pressure = true};
    auto old = target(256, 256, 0);

    SECTION("a dead target in the bindless table") {
        old->bindless_active_count = 1;
        impl.stats.presents.store(100);
        impl.TrimResidentImages(hard, true, 12);
        REQUIRE(old->image);

        const auto cover = target(512, 256, 1);
        REQUIRE(cover->layout.size >= old->layout.size);
        SECTION("is released after the submissions that may sample it") {
            impl.TrimResidentImages(hard, false, 0);
            REQUIRE(old->image);
            impl.TrimResidentImages(hard, true, 12);
            CHECK(impl.trim_superseded_pending);
            REQUIRE(old->image);
            CHECK_FALSE(old->released_superseded);
            impl.completed_seq.store(11);
            impl.TrimResidentImages(hard, true, 13);
            REQUIRE(old->image);
            impl.completed_seq.store(12);
            impl.TrimResidentImages(hard, true, 14);
            CHECK_FALSE(old->image);
            CHECK_FALSE(old->contents_valid);
            CHECK(old->released_superseded);
            CHECK(cover->image);
            REQUIRE(impl.retired.size() == 1);
            CHECK(impl.retired.front().after_seq == 14);
            impl.completed_seq.store(13);
            impl.RetireCompleted();
            CHECK(impl.retired.size() == 1);
            impl.completed_seq.store(14);
            impl.RetireCompleted();
            CHECK(impl.retired.empty());
            REQUIRE(impl.EnsureImage(*old));
            CHECK_FALSE(old->released_superseded);
        }
        SECTION("waits again when it was written after it was found covered") {
            impl.TrimResidentImages(hard, true, 12);
            REQUIRE(old->image);
            old->gpu_write_gen = old->sync_gen = ++index.write_gen;
            cover->gpu_write_gen = cover->sync_gen = ++index.write_gen;
            impl.completed_seq.store(12);
            impl.TrimResidentImages(hard, true, 14);
            CHECK(old->image);
            impl.completed_seq.store(14);
            impl.TrimResidentImages(hard, true, 16);
            CHECK_FALSE(old->image);
        }
        SECTION("stays when it already took the newer texels") {
            old->sync_gen = index.write_gen;
            impl.TrimResidentImages(hard, true, 10);
            CHECK(old->image);
        }
        SECTION("stays when the CPU can read its pool") {
            pool->flags = 0;
            impl.TrimResidentImages(hard, true, 10);
            CHECK(old->image);
        }
        SECTION("stays when a newer write has the same texel layout") {
            const auto alias = target(255, 256, 2);
            REQUIRE(Impl::SharesTexels(*alias, *old));
            impl.TrimResidentImages(hard, true, 10);
            CHECK(old->image);
        }
    }
    SECTION("a target overwritten only in part stays") {
        const std::weak_ptr<Nvn::Storage> watched = old;
        const auto half = target(128, 256, 1);
        REQUIRE(half->layout.size < old->layout.size);
        old.reset();
        impl.stats.presents.store(1000);
        impl.TrimResidentImages(hard, true, 12);
        impl.ReclaimSuperseded(64_MiB);
        CHECK_FALSE(watched.expired());
    }
    SECTION("a pass for superseded targets leaves every other image") {
        const auto cover = target(512, 256, 1);
        const auto guest = target(64, 64, 2);
        guest->origin = Nvn::StorageOrigin::Cpu;
        std::weak_ptr<Nvn::Storage> unnamed_guest;
        {
            const auto image = target(64, 64, 3);
            image->origin = Nvn::StorageOrigin::Cpu;
            unnamed_guest = image;
        }
        cover->gpu_write_gen = cover->sync_gen = ++index.write_gen;
        const Nvn::StorageTrimPlan only{.pressure = true, .superseded_only = true};
        old->last_used_present = 985;
        impl.stats.presents.store(1000);
        impl.TrimResidentImages(only, true, 12);
        REQUIRE(old->image);
        old->last_used_present = 984;
        SECTION("and one that came back after a release") {
            old->last_demoted_present = 950;
            impl.TrimResidentImages(only, true, 12);
            CHECK(old->image);
            impl.TrimResidentImages(hard, true, 12);
            CHECK_FALSE(old->image);
        }
        SECTION("but releases the dead one") {
            impl.TrimResidentImages(only, true, 12);
            CHECK_FALSE(old->image);
            CHECK(cover->image);
            CHECK(guest->image);
            CHECK_FALSE(unnamed_guest.expired());
        }
    }
    SECTION("room for a new target comes from dead ones no submission uses") {
        const auto cover = target(512, 256, 1);
        impl.stats.presents.store(100);
        CHECK(impl.ReclaimSuperseded(1) == 0);
        CHECK(old->image);
        const std::weak_ptr<Nvn::Storage> watched = old;
        const u64 bytes = old->vram_bytes;
        old->touched_seq = 11;
        old.reset();
        CHECK(impl.ReclaimSuperseded(1) == 0);
        REQUIRE_FALSE(watched.expired());
        impl.completed_seq.store(11);
        CHECK(impl.ReclaimSuperseded(1) == bytes);
        CHECK(watched.expired());
        CHECK(cover->image);
        CHECK(impl.stats.allocation_reclaimed_bytes.load() == bytes);
    }
    SECTION("old targets that stay valid do not hide a newer dead one") {
        constexpr u64 STRIDE = 1_MiB;
        const auto place = [&](u64 slot, u64 seq) {
            auto s = std::make_shared<Nvn::Storage>(MakeStorage(
                NVN_FORMAT_RGBA8, 4, 4, 1, PixelFormat::A8B8G8R8_UNORM, VK_FORMAT_R8G8B8A8_UNORM));
            s->pool_serial = 11;
            s->pool_offset = slot * STRIDE;
            s->usage = VK_IMAGE_USAGE_SAMPLED_BIT;
            s->vram_bytes = 64;
            impl.CacheStorage({.pool_serial = 11, .offset = s->pool_offset,
                               .host_caps = static_cast<u32>(seq)}, s);
            index.Insert(*s);
            REQUIRE(impl.EnsureImage(*s));
            s->origin = Nvn::StorageOrigin::Gpu;
            s->contents_valid = true;
            s->gpu_write_gen = s->sync_gen = ++index.write_gen;
            s->touched_seq = s->last_used_seq = seq;
            return s;
        };
        for (u64 i = 1; i <= 1100; ++i) {
            place(i, i + 1);
        }
        const std::weak_ptr<Nvn::Storage> dead = place(2000, 1500);
        const auto cover = place(2000, 1501);
        impl.completed_seq.store(3000);
        impl.stats.presents.store(100);
        impl.TrimResidentImages(hard, true, 3001);
        REQUIRE_FALSE(dead.expired());
        CHECK(impl.trim_superseded_pending);
        CHECK(impl.stats.storage_trim_capped.load() == 1);
        ++index.write_gen;
        impl.TrimResidentImages(hard, true, 3002);
        CHECK(dead.expired());
        CHECK(cover->image);
        CHECK(impl.storage_cache.size() == 1102);
    }
    impl.EvictPoolStorages(11);
    CHECK(impl.storage_cache_bytes == 0);
}

TEST_CASE("NVN new targets take the image of a dead one of the same shape under pressure",
          "[nvn][nvn-storage-pressure]") {
    auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    using Impl = Nvn::Context::Impl;
    Impl impl(*vulkan->device, vulkan->submit_mutex, nullptr, {.background_backing = false});
    impl.storage_cache_budget = 4_GiB;
    impl.pools.emplace(11, std::make_shared<Nvn::Pool>());
    auto& index = impl.storage_index[11];
    const auto place = [&](u32 width, u64 offset) {
        auto s = std::make_shared<Nvn::Storage>(MakeStorage(
            NVN_FORMAT_RGBA8, width, 256, 1, PixelFormat::A8B8G8R8_UNORM,
            VK_FORMAT_R8G8B8A8_UNORM));
        s->pool_serial = 11;
        s->pool_offset = offset;
        s->aspect = VK_IMAGE_ASPECT_COLOR_BIT;
        s->usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        s->vram_bytes = u64{width} * 256 * 4;
        impl.CacheStorage({.pool_serial = 11, .offset = offset, .width = width}, s);
        index.Insert(*s);
        return s;
    };
    const auto write = [&](Nvn::Storage& s) {
        REQUIRE(impl.EnsureImage(s));
        s.origin = Nvn::StorageOrigin::Gpu;
        s.contents_valid = true;
        s.gpu_write_gen = s.sync_gen = ++index.write_gen;
        s.touched_seq = s.last_used_seq = 1;
    };
    impl.completed_seq.store(1);
    impl.stats.presents.store(1);
    auto old = place(256, 0);
    write(*old);
    const VkImage image = *old->image;
    const auto cover = place(512, 0);
    write(*cover);
    REQUIRE(cover->layout.size >= old->layout.size);
    const std::weak_ptr<Nvn::Storage> dead = old;
    impl.stats.presents.store(100);
    impl.trim_device_excess = 1;
    const auto next = place(256, 8_MiB);

    SECTION("a finished one no texture names") {
        old.reset();
        const u64 cached = impl.storage_cache_bytes;
        write(*next);
        CHECK(*next->image == image);
        CHECK(dead.expired());
        CHECK(next->current_layout == VK_IMAGE_LAYOUT_UNDEFINED);
        CHECK(impl.stats.storages_taken_over.load() == 1);
        CHECK(impl.storage_cache_bytes == cached);
        CHECK(impl.storage_cache.size() == 2);
        CHECK(index.spans.size() == 2);
        CHECK(impl.stats.targets_new_shape.load() == 2);
        CHECK(impl.stats.targets_new_place.load() == 1);
        const auto again = place(256, 0);
        write(*again);
        CHECK(impl.stats.targets_same_place.load() == 1);
    }
    SECTION("but not without pressure") {
        old.reset();
        impl.trim_device_excess = 0;
        write(*next);
        CHECK(*next->image != image);
        CHECK_FALSE(dead.expired());
    }
    SECTION("nor one a texture names") {
        write(*next);
        CHECK(*next->image != image);
        CHECK(old->image);
    }
    SECTION("nor one the GPU may still use") {
        old->touched_seq = 2;
        old.reset();
        write(*next);
        CHECK(*next->image != image);
        CHECK_FALSE(dead.expired());
    }
    SECTION("nor one whose texels nothing replaced") {
        old->gpu_write_gen = old->sync_gen = ++index.write_gen;
        old.reset();
        write(*next);
        CHECK(*next->image != image);
        CHECK_FALSE(dead.expired());
    }
    SECTION("nor one used a few presents ago") {
        old->last_used_present = 90;
        old.reset();
        write(*next);
        CHECK(*next->image != image);
        CHECK_FALSE(dead.expired());
    }
    SECTION("and a released one becomes a spare unless usage is over the budget") {
        const bool hard = GENERATE(false, true);
        impl.TrimResidentImages({.hard = hard, .pressure = true, .recycle_budget = 64_MiB}, true, 2);
        CHECK_FALSE(old->image);
        const u64 spares = hard ? 0 : 1;
        CHECK(impl.recycled_images.size() == spares);
        impl.trim_device_excess = 0;
        write(*next);
        CHECK(impl.stats.storages_recycled.load() == spares);
    }
}

TEST_CASE("NVN spilled targets return to device memory within the credit and back off",
          "[nvn][nvn-storage-pressure]") {
    auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    using Impl = Nvn::Context::Impl;
    Impl impl(*vulkan->device, vulkan->submit_mutex, nullptr, {.background_backing = false});
    Nvn::Storage s = MakeStorage(NVN_FORMAT_RGBA8, 16, 16, 1, PixelFormat::A8B8G8R8_UNORM,
                                 VK_FORMAT_R8G8B8A8_UNORM);
    s.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    REQUIRE(impl.EnsureImage(s));
    s.vram_bytes = 1024;
    s.cached = true;
    s.contents_valid = true;
    s.current_layout = VK_IMAGE_LAYOUT_GENERAL;
    impl.spill_return_credit = 1500;
    s.device_local = true;
    CHECK_FALSE(impl.ShouldReturnToDevice(s));
    s.device_local = false;
    CHECK(impl.ShouldReturnToDevice(s));
    s.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    CHECK_FALSE(impl.ShouldReturnToDevice(s));
    s.usage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    s.device_local = true;
    impl.NoteReturnedToDevice(s);
    CHECK(impl.spill_return_credit == 476);
    s.device_local = false;
    CHECK_FALSE(impl.ShouldReturnToDevice(s));
    impl.stats.presents.store(10);
    impl.NoteReturnedToDevice(s);
    impl.spill_return_credit = 4096;
    CHECK_FALSE(impl.ShouldReturnToDevice(s));
    impl.stats.presents.store(610);
    CHECK(impl.ShouldReturnToDevice(s));
    s.cached = false;
}

TEST_CASE("NVN feedback reuses space across changes of render size after GPU completion",
          "[nvn][nvn-storage-pressure][nvn-views]") {
    auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    Nvn::Context::Impl impl(*vulkan->device, vulkan->submit_mutex, nullptr,
                            {.background_backing = false});
    auto& resources = *impl.draw_resources;
    Nvn::Storage source;
    source.host.format = VK_FORMAT_R8G8B8A8_UNORM;
    source.aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    for (u32 frame = 1; frame <= 16; ++frame) {
        impl.stats.presents.store(frame);
        impl.completed_seq.store(frame > 3 ? frame - 3 : 0);
        resources.TrimScratchImages(frame, 60);
        source.extent = {2048 + frame * 4, 1280, 1};
        auto* scratch = resources.GetScratch(source, 0);
        REQUIRE(scratch);
        CHECK(scratch->storage->extent.width == source.extent.width);
        scratch->storage->touched_seq = frame;
        CHECK(resources.scratch_images.size() == (std::min)(frame, 3u));
    }
    impl.completed_seq.store(16);
    resources.TrimScratchImages(18, 60);
    CHECK(resources.scratch_images.empty());
}

TEST_CASE("NVN storage trim keeps overlap sources across interleaved submissions",
          "[nvn][nvn-storage-pressure]") {
    auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    Nvn::Context::Impl impl(*vulkan->device, vulkan->submit_mutex, nullptr,
                            {.background_backing = false});
    auto image = std::make_shared<Nvn::Storage>();
    image->pool_serial = 1;
    image->extent = {64, 32, 1};
    image->host.format = VK_FORMAT_R8G8B8A8_UNORM;
    image->usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    image->vram_bytes = 64 * 32 * 4;
    impl.CacheStorage({.pool_serial = 1}, image);
    impl.storage_index[1].Insert(*image);
    REQUIRE(impl.EnsureImage(*image));
    image->origin = Nvn::StorageOrigin::Cpu;
    image->contents_valid = true;
    impl.stats.presents.store(180);
    const std::weak_ptr<Nvn::Storage> borrowed = image;
    Nvn::InFlight first;
    Nvn::InFlight second;
    first.seq = 8;
    second.seq = 9;
    second.RetainStorage(image);
    second.RetainStorage(image);
    first.RetainStorage(image);
    first.RetainStorage(image);
    CHECK(first.touched.size() == 1);
    CHECK(second.touched.size() == 1);
    CHECK(image->touched_seq == 9);
    image.reset();

    first.touched.clear();
    impl.completed_seq.store(8);
    impl.TrimResidentImages({.hard = true, .pressure = true}, true, 10);
    REQUIRE_FALSE(borrowed.expired());
    REQUIRE(borrowed.lock()->image);
    SECTION("pool removal before the combined batch is submitted") {
        impl.EvictPoolStorages(1);
        REQUIRE_FALSE(borrowed.expired());
        REQUIRE(borrowed.lock()->image);
        second.touched.clear();
        CHECK(borrowed.expired());
    }
    SECTION("a trim sees no game references before GPU completion") {
        second.touched.clear();
        impl.TrimResidentImages({}, false, 0);
        REQUIRE_FALSE(borrowed.expired());
        impl.completed_seq.store(9);
        impl.TrimResidentImages({}, false, 0);
        CHECK(borrowed.expired());
    }
}

TEST_CASE("NVN storage trim spreads a cold burst across presents and rechecks new users",
          "[nvn][nvn-views]") {
    auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    using Impl = Nvn::Context::Impl;
    Impl impl(*vulkan->device, vulkan->submit_mutex, nullptr, {.background_backing = false});
    constexpr u64 bytes = 4 * 4 * 4;
    constexpr u64 count = 600;
    for (u64 i = 0; i < count; ++i) {
        auto storage = std::make_shared<Nvn::Storage>();
        storage->host.format = VK_FORMAT_R8G8B8A8_UNORM;
        storage->extent = {4, 4, 1};
        storage->usage = VK_IMAGE_USAGE_SAMPLED_BIT;
        storage->pool_offset = i * bytes;
        storage->pool_serial = i >= 140 && i < 145 ? 2 : 1;
        storage->vram_bytes = bytes;
        Impl::StorageKey key{};
        key.pool_serial = storage->pool_serial;
        key.offset = storage->pool_offset;
        key.size = bytes;
        impl.CacheStorage(key, storage);
        REQUIRE(impl.EnsureImage(*storage));
        storage->origin = Nvn::StorageOrigin::Cpu;
        storage->last_used_seq = i + 1;
        storage->touched_seq = i + 1;
    }
    impl.completed_seq.store(count);
    impl.stats.presents.store(count);
    impl.storage_cache_budget = 460 * bytes;
    impl.trim_next_present = 0;
    impl.TrimStorageCache();
    const size_t first = count - impl.resident_count;
    REQUIRE(first > 0);
    REQUIRE(first <= 128);
    REQUIRE(impl.storage_cache_bytes > impl.storage_cache_budget);

    impl.trim_floor_bytes = 0;
    impl.TrimStorageCache();
    CHECK(impl.resident_count == count - first);

    REQUIRE_FALSE(impl.trim_candidates.empty());
    const auto expired = impl.storage_cache.rbegin()->second->pool_serial;
    REQUIRE(expired == 2);
    std::weak_ptr<Nvn::Storage> deleted = impl.storage_cache.rbegin()->second;
    impl.EvictPoolStorages(expired);
    CHECK(deleted.expired());

    auto reused = impl.storage_cache.begin()->second;
    reused->last_used_present = count;
    reused->last_used_seq = count + 1;
    reused->touched_seq = count + 1;
    for (u64 frame = count + 1; frame <= count + 12; ++frame) {
        impl.stats.presents.store(frame);
        const auto before = impl.resident_count;
        impl.TrimStorageCache(true, frame);
        CHECK(before - impl.resident_count <= 128);
    }
    CHECK(impl.storage_cache_bytes <= impl.storage_cache_budget / 10 * 9);
    CHECK(impl.storage_cache_bytes == impl.resident_count * bytes);
    CHECK(impl.storage_cache.size() == impl.resident_count);
    CHECK(reused->image);
    CHECK(reused->cached);
    CHECK_FALSE(impl.trim_budget_pending);
    CHECK(impl.trim_candidates.empty());
}

TEST_CASE("NVN storage trim applies age and budget eviction to the same snapshot",
          "[nvn][nvn-views]") {
    auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    using Impl = Nvn::Context::Impl;
    Impl impl(*vulkan->device, vulkan->submit_mutex, nullptr, {.background_backing = false});
    constexpr u64 bytes = 4 * 4 * 4;
    std::shared_ptr<Nvn::Storage> live;
    for (u64 i = 0; i < 4; ++i) {
        auto storage = std::make_shared<Nvn::Storage>();
        storage->host.format = VK_FORMAT_R8G8B8A8_UNORM;
        storage->extent = {4, 4, 1};
        storage->usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
        storage->vram_bytes = bytes;
        Impl::StorageKey key{};
        key.offset = i * bytes;
        key.size = bytes;
        impl.CacheStorage(key, storage);
        REQUIRE(impl.EnsureImage(*storage));
        storage->origin = Nvn::StorageOrigin::Cpu;
        storage->last_used_seq = i + 1;
        storage->last_used_present = i == 3 ? 298 : 0;
        storage->touched_seq = i + 1;
        if (i == 2) {
            live = storage;
        }
    }
    impl.completed_seq.store(4);
    impl.stats.presents.store(300);
    impl.trim_age_presents = 180;
    impl.trim_next_present = 0;
    impl.storage_cache_budget = 220;
    impl.TrimStorageCache(true, 300);
    REQUIRE(impl.storage_cache.size() == 2);
    CHECK(impl.storage_entries.size() == 2);
    CHECK(impl.resident_count == 2);
    CHECK(impl.storage_cache_bytes == 2 * bytes);
    CHECK(impl.stats.storages_evicted.load() == 2);
    CHECK(impl.stats.storages_aged_evicted.load() == 1);
    CHECK(live->image);
    CHECK(impl.storage_cache.rbegin()->first.offset == 3 * bytes);
}

TEST_CASE("NVN sparse tile verification preserves GPU writes until guest bytes change",
          "[nvn][sparse][mkw]") {
    Nvn::Pool source{};
    source.serial = 4;
    source.cpu_write_gen = 5;
    source.page_write_gen.resize(32);
    const Nvn::SparseGuestSnapshot tile{
        .pool_serial = 4, .tracked_offset = 64_KiB, .generation = 5};
    CHECK_FALSE(tile.TrackedWrite(source));
    source.page_write_gen[15] = ++source.cpu_write_gen;
    CHECK_FALSE(tile.TrackedWrite(source));
    source.page_write_gen[16] = source.cpu_write_gen;
    CHECK(tile.TrackedWrite(source));
}

TEST_CASE("NVN sparse overwrite detects CPU writes before alias verification", "[nvn][sparse]") {
    auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    constexpr u64 address = 0x1000'0000;
    FakeMemory memory;
    u8* const bytes = memory.Add(address, 128_KiB);
    TrackedMemory tracked{memory};
    Nvn::Context::Impl impl(*vulkan->device, vulkan->submit_mutex, nullptr,
                            {.background_backing = false});
    impl.guest.store(&tracked);
    impl.tex_hash_tracked = true;
    impl.mirror_hash_tracked = true;
    Nvn::Pool source{};
    source.address = address;
    source.size = 128_KiB;
    source.serial = 4;
    source.flags = POOL_CPU_CACHED;
    Nvn::SparseGuestSnapshot tile;
    const auto capture = [&] {
        std::array<Nvn::SparseTileSource, 3> tiles{{{&source, 0}, {&source, 64_KiB},
                                                    {&source, 128_KiB}}};
        Nvn::TrackSparseTiles(impl, tiles);
        CHECK_FALSE(tiles.back().physical);
        CHECK(tiles.front().generation == tiles[1].generation);
        tile.CaptureOverwrite(impl, tiles[1]);
    };
    capture();
    CHECK(tracked.arm_calls == 1);
    REQUIRE_FALSE(tile.has_hash);
    REQUIRE(tile.generation != 0);
    tracked.CpuWrite(address + 64_KiB, 0x12345678);
    REQUIRE(impl.TakePoolCpuWrites(source));
    CHECK(tile.TrackedWrite(source));

    impl.tex_hash_tracked = false;
    capture();
    REQUIRE(tile.has_hash);
    tracked.CpuWrite(address + 64_KiB, 0x87654321);
    CHECK(tile.hash != Common::CityHash64(reinterpret_cast<const char*>(bytes + 64_KiB), 64_KiB));

    source.flags = POOL_CPU_NO_ACCESS;
    capture();
    CHECK_FALSE(tile.has_hash);
    CHECK(tile.generation == 0);
}

TEST_CASE("SparsePagePool tracks stale shared pages, IsShared, and full-budget key hits",
          "[nvn][sparse]") {
    auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    Nvn::Context::Impl impl(*vulkan->device, vulkan->submit_mutex, nullptr,
                            {.background_backing = false});
    Nvn::SparsePagePool pool(*impl.allocator, Nvn::SparsePagePool::PageBytes);
    const Nvn::SparseAliasKey key_a{0x1000'0000ULL, 0xABCDULL};
    const Nvn::SparseAliasKey key_b{0x2000'0000ULL, 0xABCDULL};
    bool reused = false;
    const u32 page = pool.AcquireShared(key_a, ~0u, 1, reused);
    REQUIRE(page != Nvn::SparsePagePool::NoPage);
    CHECK_FALSE(reused);
    CHECK(pool.IsShared(page));
    CHECK_FALSE(pool.HasRoom());

    pool.GuestSnapshot(page) = {.hash = 77, .pool_serial = 3, .generation = 9, .has_hash = true};
    const u32 alias = pool.AcquireShared(key_a, ~0u, 2, reused, false);
    REQUIRE(alias == page);
    CHECK(reused);
    pool.Free(page);
    CHECK(pool.GuestSnapshot(alias).hash == 77);
    CHECK(pool.GuestSnapshot(alias).pool_serial == 3);
    CHECK(pool.GuestSnapshot(alias).generation == 9);

    CHECK(pool.AcquireShared(key_b, ~0u, 2, reused, false) == Nvn::SparsePagePool::NoPage);
    CHECK_FALSE(reused);

    pool.MarkSharedStale(page);
    CHECK(pool.AcquireShared(key_a, ~0u, 3, reused, false) == page);
    CHECK_FALSE(reused);
    pool.Free(page);

    pool.GuestSnapshot(alias) = {.hash = 88, .pool_serial = 3, .generation = 10, .has_hash = true};
    pool.ClearSharedStale(page);
    CHECK(pool.AcquireShared(key_a, ~0u, 3, reused, false) == page);
    CHECK(pool.GuestSnapshot(page).hash == 88);
    CHECK(reused);
    pool.Free(page);

    CHECK(pool.Allocate(~0u) == Nvn::SparsePagePool::NoPage);

    pool.Free(page);
    CHECK(pool.HasRoom());
    const u32 priv = pool.Allocate(~0u);
    REQUIRE(priv != Nvn::SparsePagePool::NoPage);
    CHECK_FALSE(pool.IsShared(priv));
    REQUIRE(priv == page);
    CHECK_FALSE(pool.GuestSnapshot(priv).has_hash);
    CHECK(pool.GuestSnapshot(priv).generation == 0);
    pool.Free(priv);
}

TEST_CASE("SparsePagePool keeps GPU-written pages until their guest memory changes",
          "[nvn][sparse]") {
    auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    Nvn::Context::Impl impl(*vulkan->device, vulkan->submit_mutex, nullptr,
                            {.background_backing = false});
    constexpr u64 PAGE = Nvn::SparsePagePool::PageBytes;
    Nvn::SparsePagePool pool(*impl.allocator, 2 * PAGE);
    const Nvn::SparseAliasKey key{0x1000'0000ULL, 0xABCDULL};
    const Nvn::SparseAliasKey other_view{0x1000'0000ULL, 0x1234ULL};
    const Nvn::SparseAliasKey elsewhere{0x2000'0000ULL, 0xABCDULL};
    bool reused = false;

    const u32 window = pool.AcquireShared(key, ~0u, 1, reused);
    REQUIRE(window != Nvn::SparsePagePool::NoPage);
    pool.NoteGpuWrite(window);
    pool.Free(window);
    CHECK(pool.ParkedBytes() == PAGE);

    SECTION("a later view of the same memory sees the written page") {
        const u32 map = pool.AcquireShared(key, ~0u, 2, reused);
        CHECK(map == window);
        CHECK(reused);
        CHECK(pool.ParkedBytes() == 0);
        CHECK(pool.SharedSavedBytes() == 0);
        pool.MarkSharedStale(map);
        pool.Free(map);
        CHECK(pool.ParkedBytes() == 0);
    }
    SECTION("a peer can tell whether the pages still hold the GPU's result") {
        const u32 map = pool.AcquireShared(key, ~0u, 2, reused);
        const std::array held{map};
        const std::array missing{map, Nvn::SparsePagePool::NoPage};
        CHECK(pool.HoldGpuContents(held));
        CHECK_FALSE(pool.HoldGpuContents(missing));
        const u64 losses = pool.GpuContentLosses();
        pool.MarkSharedStale(map);
        CHECK_FALSE(pool.HoldGpuContents(held));
        CHECK(pool.GpuContentLosses() == losses + 1);
        pool.NoteGpuWrite(map);
        pool.Free(map);
    }
    SECTION("a write to the guest memory drops it") {
        pool.DropParked(key.source + PAGE, PAGE);
        CHECK(pool.ParkedBytes() == PAGE);
        CHECK(pool.LastLoss(key.source) == Nvn::GpuContentLoss::None);
        pool.DropParked(key.source + PAGE - 1, 1);
        CHECK(pool.ParkedBytes() == 0);
        CHECK(pool.LastLoss(key.source) == Nvn::GpuContentLoss::GuestWrite);
        const u32 map = pool.AcquireShared(key, ~0u, 2, reused);
        CHECK_FALSE(reused);
        pool.Free(map);
    }
    SECTION("a GPU write through another view supersedes it") {
        const u32 view = pool.AcquireShared(other_view, ~0u, 2, reused);
        CHECK_FALSE(reused);
        CHECK(pool.ParkedBytes() == PAGE);
        pool.NoteGpuWrite(view);
        CHECK(pool.ParkedBytes() == 0);
        pool.MarkSharedStale(view);
        pool.Free(view);
    }
    SECTION("live tiles take its room when the budget is full") {
        CHECK(pool.HasRoom());
        const u32 first = pool.AcquireShared(elsewhere, ~0u, 2, reused);
        CHECK(pool.HasRoom());
        const u32 second = pool.Allocate(~0u);
        CHECK(second != Nvn::SparsePagePool::NoPage);
        CHECK(pool.ParkedBytes() == 0);
        CHECK_FALSE(pool.HasRoom());
        pool.Free(first);
        pool.Free(second);
    }
    pool.DropParked(0, ~u64{0});
    CHECK(pool.UsedBytes() == 0);
}

TEST_CASE("NVN mirror pools retain partial-page GPU writes, trust full-page writes, and prefetch "
          "conditions",
          "[nvn][mirror]") {
    auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }

    SECTION("partial-page GPU writes avoid repeated uploads and preserve GPU and guest bytes") {
        constexpr u64 POOL_VA = 0x1000'0000;
        FakeMemory memory;
        u8* data = memory.Add(POOL_VA, 64_KiB);
        std::memset(data, 0x11, 64_KiB);
        Nvn::Context context(*vulkan->device, vulkan->submit_mutex, nullptr,
                             {.allow_host_import = false, .background_backing = false});
        context.SetGuestMemory(&memory);
        context.CreatePool(
            {.serial = 1, .guest_address = POOL_VA, .size = 64_KiB, .flags = POOL_CPU_CACHED});

        u64 seq = 0;
        {
            std::vector<u64> list;
            Push(list, VC::Op::CopyBufferToBuffer,
                 VC::CopyBufferToBufferPayload{
                     .src = POOL_VA, .dst = POOL_VA + 0x4000, .size = 4_KiB});
            Run(context, seq, std::move(list));
        }
        const u64 uploads_before = context.Stats().mirror_uploads;

        for (u64 iter = 0; iter < 4; ++iter) {
            std::vector<u64> list;
            if (iter == 0) {
                Push(list, VC::Op::ReportValue,
                     VC::ReportValuePayload{.address = POOL_VA + 0x100, .value = 0xCAFEBABEu});
            }
            Push(list, VC::Op::CopyBufferToBuffer,
                 VC::CopyBufferToBufferPayload{
                     .src = POOL_VA, .dst = POOL_VA + 0x4000 + iter * 4_KiB, .size = 4_KiB});
            PushEnd(list);
            context.Submit(MakeSubmission(++seq, std::move(list)));
        }
        REQUIRE(context.Wait(seq, 30s));

        const u64 uploads_after_partial = context.Stats().mirror_uploads;
        CHECK(uploads_after_partial - uploads_before <= 2);

        {
            std::vector<u64> list;
            Push(list, VC::Op::CopyBufferToBuffer,
                 VC::CopyBufferToBufferPayload{
                     .src = POOL_VA, .dst = POOL_VA + 0x9000, .size = 4_KiB});
            Run(context, seq, std::move(list));
        }
        const u64 uploads_after_settle = context.Stats().mirror_uploads;
        CHECK(uploads_after_settle - uploads_after_partial <= 1);

        {
            std::vector<u64> list;
            Push(list, VC::Op::CopyBufferToBuffer,
                 VC::CopyBufferToBufferPayload{
                     .src = POOL_VA, .dst = POOL_VA + 0xA000, .size = 4_KiB});
            Run(context, seq, std::move(list));
        }
        CHECK(context.Stats().mirror_uploads == uploads_after_settle);

        const auto word_at = [&](u64 offset) {
            u32 v = 0;
            std::memcpy(&v, data + offset, sizeof(v));
            return v;
        };
        for (const u64 dst :
             {u64{0x4000}, u64{0x5000}, u64{0x6000}, u64{0x7000}, u64{0x9000}, u64{0xA000}}) {
            CHECK(word_at(dst) == 0x11111111u);
            CHECK(word_at(dst + 0x100) == 0xCAFEBABEu);
            CHECK(word_at(dst + 0x200) == 0x11111111u);
        }
        CHECK(context.Stats().ops_failed == 0);
    }

    SECTION("full-page GPU write stays trusted on tracked mirror until guest CPU writes") {
        constexpr u64 POOL_VA = 0x2000'0000;
        FakeMemory backing;
        u8* data = backing.Add(POOL_VA, 16_KiB);
        std::memset(data, 0x22, 16_KiB);
        TrackedMemory tracked{backing};
        Nvn::Context context(*vulkan->device, vulkan->submit_mutex, nullptr,
                             {.allow_host_import = false, .background_backing = false});
        context.SetGuestMemory(&tracked);
        context.CreatePool(
            {.serial = 1, .guest_address = POOL_VA, .size = 16_KiB, .flags = POOL_CPU_CACHED});
        CHECK(tracked.arm_calls == 0);

        u64 seq = 0;
        {
            std::vector<u64> list;
            Push(list, VC::Op::CopyBufferToBuffer,
                 VC::CopyBufferToBufferPayload{.src = POOL_VA + 4_KiB, .dst = POOL_VA, .size = 4_KiB});
            Run(context, seq, std::move(list));
        }
        CHECK(tracked.armed_pages.contains((POOL_VA >> 12) + 0));
        CHECK(tracked.armed_pages.contains((POOL_VA >> 12) + 1));
        CHECK_FALSE(tracked.armed_pages.contains((POOL_VA >> 12) + 3));
        const u64 uploads_before = context.Stats().mirror_uploads;
        const u64 hashed_before = context.Stats().mirror_pages_hashed;
        {
            std::vector<u64> list;
            Push(list, VC::Op::CopyBufferToBuffer,
                 VC::CopyBufferToBufferPayload{
                     .src = POOL_VA, .dst = POOL_VA + 8_KiB, .size = 4_KiB});
            Run(context, seq, std::move(list));
        }
        CHECK(context.Stats().mirror_uploads == uploads_before);
        CHECK(context.Stats().mirror_pages_hashed == hashed_before);

        const size_t arms_before_cpu_write = tracked.arm_calls;
        tracked.CpuWrite(POOL_VA + 0x40, 0xDEADBEEFu);
        {
            std::vector<u64> list;
            Push(list, VC::Op::CopyBufferToBuffer,
                 VC::CopyBufferToBufferPayload{
                     .src = POOL_VA, .dst = POOL_VA + 12_KiB, .size = 4_KiB});
            Run(context, seq, std::move(list));
        }
        CHECK(tracked.arm_calls > arms_before_cpu_write);
        CHECK(tracked.armed_pages.contains((POOL_VA >> 12) + 0));
        CHECK(context.Stats().mirror_uploads > uploads_before);
        u32 read_word = 0;
        std::memcpy(&read_word, data + 12_KiB + 0x40, sizeof(read_word));
        CHECK(read_word == 0xDEADBEEFu);
        std::memcpy(&read_word, data + 12_KiB + 0x80, sizeof(read_word));
        CHECK(read_word == 0x22222222u);
        CHECK(context.Stats().ops_failed == 0);
    }

    SECTION("SetRenderCondition prefetches on mirrored pools and evaluates accurately") {
        if (!vulkan->device->IsExtConditionalRendering()) {
            SKIP("VK_EXT_conditional_rendering is not available");
        }
        constexpr u64 POOL_VA = 0x3000'0000;
        constexpr u64 TEX_POOL_VA = 0x4000'0000;
        FakeMemory memory;
        u8* data = memory.Add(POOL_VA, 32_KiB);
        std::memset(data, 0, 32_KiB);
        memory.Add(TEX_POOL_VA, 1_MiB);
        const auto put_pair = [&](u64 offset, u64 a, u64 b) {
            std::memcpy(data + offset, &a, sizeof(a));
            std::memcpy(data + offset + 16, &b, sizeof(b));
        };
        put_pair(0x00, 5, 5);
        put_pair(0x20, 5, 9);
        put_pair(0x40, 7, 7);

        Nvn::Context context(*vulkan->device, vulkan->submit_mutex, nullptr,
                             {.allow_host_import = false, .background_backing = false});
        context.SetGuestMemory(&memory);
        context.CreatePool(
            {.serial = 1, .guest_address = POOL_VA, .size = 32_KiB, .flags = POOL_CPU_CACHED});
        context.CreatePool({.serial = 2,
                            .guest_address = TEX_POOL_VA,
                            .size = 1_MiB,
                            .flags = POOL_CPU_NO_ACCESS});
        for (u32 i = 0; i < 3; ++i) {
            context.CreateTexture(
                MakeTexture(10 + i, 2, i * 4_KiB, NVN_FORMAT_RGBA8, 8, 8));
        }

        const auto push_targets = [&](std::vector<u64>& list) {
            const std::array<VC::RenderTargetRef, 3> refs{{
                {.texture = {.serial = 10, .level = 0, .layer = 0}},
                {.texture = {.serial = 11, .level = 0, .layer = 0}},
                {.texture = {.serial = 12, .level = 0, .layer = 0}},
            }};
            const VC::SetRenderTargetsPayload p{.color_count = 3, .has_depth = 0};
            const size_t total_bytes = sizeof(VC::RecordHeader) + sizeof(p) + sizeof(refs);
            const size_t words = (total_bytes + 7) / 8;
            const size_t at = list.size();
            list.resize(at + words, 0);
            auto* header = reinterpret_cast<VC::RecordHeader*>(&list[at]);
            header->op = static_cast<u16>(VC::Op::SetRenderTargets);
            header->size = static_cast<u32>(words * 8);
            std::memcpy(&list[at + 1], &p, sizeof(p));
            std::memcpy(reinterpret_cast<u8*>(&list[at + 1]) + sizeof(p), refs.data(),
                        sizeof(refs));
        };
        const auto clear_slot = [&](std::vector<u64>& list, s32 index, f32 r, f32 g, f32 b) {
            VC::ClearColorPayload clear{};
            clear.index = index;
            clear.mask = 0xF;
            const f32 color[4]{r, g, b, 1.0f};
            std::memcpy(clear.color, color, sizeof(color));
            Push(list, VC::Op::ClearColor, clear);
        };

        std::vector<u64> list;
        push_targets(list);
        for (s32 i = 0; i < 3; ++i) {
            clear_slot(list, i, 0.0f, 0.0f, 0.0f);
        }
        Push(list, VC::Op::SetRenderCondition,
             VC::SetRenderConditionPayload{.kind = 0, .mode = 0, .address = POOL_VA + 0x00});
        clear_slot(list, 0, 1.0f, 0.0f, 0.0f);
        Push(list, VC::Op::SetRenderCondition, VC::SetRenderConditionPayload{.kind = 1});
        Push(list, VC::Op::SetRenderCondition,
             VC::SetRenderConditionPayload{.kind = 0, .mode = 0, .address = POOL_VA + 0x20});
        clear_slot(list, 1, 0.0f, 1.0f, 0.0f);
        Push(list, VC::Op::SetRenderCondition, VC::SetRenderConditionPayload{.kind = 1});
        Push(list, VC::Op::SetRenderCondition,
             VC::SetRenderConditionPayload{.kind = 0, .mode = 1, .address = POOL_VA + 0x40});
        clear_slot(list, 2, 0.0f, 0.0f, 1.0f);
        Push(list, VC::Op::SetRenderCondition, VC::SetRenderConditionPayload{.kind = 1});
        for (u32 i = 0; i < 3; ++i) {
            Push(list, VC::Op::CopyTextureToBuffer, CopyToBuffer(POOL_VA + 0x1000 + i * 4_KiB, 10 + i, 8, 8));
        }
        u64 seq = 0;
        Run(context, seq, std::move(list));

        const Nvn::ContextStats stats = context.Stats();
        CHECK(stats.pools_imported == 0);
        CHECK(stats.render_conditions_cpu == 0);
        CHECK(stats.render_conditions_prefetched == 2);
        CHECK(stats.ops_failed == 0);
        CHECK(data[0x1000 + 0] == 255);
        CHECK(data[0x1000 + 1] == 0);
        CHECK(data[0x2000 + 0] == 0);
        CHECK(data[0x2000 + 1] == 0);
        CHECK(data[0x3000 + 0] == 0);
        CHECK(data[0x3000 + 2] == 0);
    }
}

TEST_CASE("nvn memory: initial texture upload arms lazy tracked pages for later CPU writes",
          "[nvn]") {
    auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    constexpr u64 TEX_POOL_VA = 0x1000'0000;
    constexpr u64 READ_POOL_VA = 0x2000'0000;
    constexpr u32 SIZE = 64;

    FakeMemory backing;
    u8* tex_mem = backing.Add(TEX_POOL_VA, 64_KiB);
    u8* read_mem = backing.Add(READ_POOL_VA, 64_KiB);
    TrackedMemory tracked{backing};
    Nvn::Context context(*vulkan->device, vulkan->submit_mutex, nullptr,
                         {.allow_host_import = false,
                          .background_backing = false,
                          .flush_tracked = true,
                          .mirror_hash_tracked = true});
    context.SetGuestMemory(&tracked);
    context.CreatePool(
        {.serial = 1, .guest_address = TEX_POOL_VA, .size = 64_KiB, .flags = POOL_CPU_CACHED});
    context.CreatePool(
        {.serial = 2, .guest_address = READ_POOL_VA, .size = 64_KiB, .flags = POOL_CPU_CACHED});
    context.CreateTexture(MakeTexture(10, 1, 0, NVN_FORMAT_RGBA8, SIZE, SIZE));

    Nvn::Storage reference = MakeStorage(NVN_FORMAT_RGBA8, SIZE, SIZE, 1, PixelFormat::A8B8G8R8_UNORM,
                                         VK_FORMAT_A8B8G8R8_UNORM_PACK32);
    const std::vector<u8> initial_texels = Gradient(SIZE, SIZE, 1);
    const std::vector<u8> initial_guest = SwizzleLevel0(reference, initial_texels, 4, SIZE, SIZE);
    std::memcpy(tex_mem, initial_guest.data(), initial_guest.size());

    u64 seq = 0;
    const auto read_back = [&](u64 dst_va) {
        std::memset(read_mem + (dst_va - READ_POOL_VA), 0xCD, SIZE * SIZE * 4);
        std::vector<u64> list;
        Push(list, VC::Op::CopyTextureToBuffer, CopyToBuffer(dst_va, 10, SIZE, SIZE));
        Run(context, seq, std::move(list));
        return std::vector<u8>(read_mem + (dst_va - READ_POOL_VA),
                               read_mem + (dst_va - READ_POOL_VA) + SIZE * SIZE * 4);
    };

    REQUIRE(read_back(READ_POOL_VA) == initial_texels);
    for (u64 page = 0; page < 4; ++page) {
        CHECK(tracked.armed_pages.contains((TEX_POOL_VA >> 12) + page));
    }

    const std::vector<u8> updated_texels = Gradient(SIZE, SIZE, 2);
    const std::vector<u8> updated_guest = SwizzleLevel0(reference, updated_texels, 4, SIZE, SIZE);
    constexpr u64 PAGE2_OFFSET = 2 * 4096;
    constexpr u64 PATCH_SIZE = 256;
    tracked.CpuWriteBytes(TEX_POOL_VA + PAGE2_OFFSET, updated_guest.data() + PAGE2_OFFSET,
                          PATCH_SIZE);
    context.NotifyCpuWrite(TEX_POOL_VA + PAGE2_OFFSET, PATCH_SIZE);

    std::vector<u8> expected_texels(SIZE * SIZE * 4);
    std::vector<u8> patched_guest = initial_guest;
    std::memcpy(patched_guest.data() + PAGE2_OFFSET, updated_guest.data() + PAGE2_OFFSET,
                PATCH_SIZE);
    u32 tile_h = 0;
    u32 tile_d = 0;
    Nvn::TextureLevelTiles(reference.desc, 0, tile_h, tile_d);
    Tegra::Texture::UnswizzleTexture(expected_texels, patched_guest, 4, SIZE, SIZE, 1, tile_h,
                                     tile_d, 0, true);

    REQUIRE(read_back(READ_POOL_VA + 16_KiB) == expected_texels);
    CHECK(context.Stats().cpu_changes >= 1);
    CHECK(context.Stats().ops_failed == 0);
}

TEST_CASE("nvn memory: a tracked CPU write wakes a backed-off texture at its next use",
          "[nvn]") {
    auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    constexpr u64 TEX_POOL_VA = 0x1000'0000;
    constexpr u64 READ_POOL_VA = 0x2000'0000;
    constexpr u32 SIZE = 64;

    FakeMemory backing;
    u8* tex_mem = backing.Add(TEX_POOL_VA, 64_KiB);
    u8* read_mem = backing.Add(READ_POOL_VA, 64_KiB);
    TrackedMemory tracked{backing};
    Nvn::Context context(*vulkan->device, vulkan->submit_mutex, nullptr,
                         {.allow_host_import = false,
                          .background_backing = false,
                          .flush_tracked = true,
                          .mirror_hash_tracked = true});
    context.SetGuestMemory(&tracked);
    context.CreatePool(
        {.serial = 1, .guest_address = TEX_POOL_VA, .size = 64_KiB, .flags = POOL_CPU_CACHED});
    context.CreatePool(
        {.serial = 2, .guest_address = READ_POOL_VA, .size = 64_KiB, .flags = POOL_CPU_CACHED});
    context.CreateTexture(MakeTexture(10, 1, 0, NVN_FORMAT_RGBA8, SIZE, SIZE));

    Nvn::Storage reference = MakeStorage(NVN_FORMAT_RGBA8, SIZE, SIZE, 1, PixelFormat::A8B8G8R8_UNORM,
                                         VK_FORMAT_A8B8G8R8_UNORM_PACK32);
    const std::vector<u8> initial_texels = Gradient(SIZE, SIZE, 1);
    const std::vector<u8> initial_guest = SwizzleLevel0(reference, initial_texels, 4, SIZE, SIZE);
    std::memcpy(tex_mem, initial_guest.data(), initial_guest.size());

    u64 seq = 0;
    const auto read_back = [&] {
        std::memset(read_mem, 0xCD, SIZE * SIZE * 4);
        std::vector<u64> list;
        Push(list, VC::Op::CopyTextureToBuffer, CopyToBuffer(READ_POOL_VA, 10, SIZE, SIZE));
        Run(context, seq, std::move(list));
        return std::vector<u8>(read_mem, read_mem + SIZE * SIZE * 4);
    };

    REQUIRE(read_back() == initial_texels);
    for (int i = 0; i < 16; ++i) {
        context.Present({.seq = ++seq,
                         .queue = 0,
                         .texture_serial = 0,
                         .window_slot = 0,
                         .present_interval = 1});
        REQUIRE(read_back() == initial_texels);
    }

    const std::vector<u8> updated_texels = Gradient(SIZE, SIZE, 2);
    const std::vector<u8> updated_guest = SwizzleLevel0(reference, updated_texels, 4, SIZE, SIZE);
    constexpr u64 PAGE2_OFFSET = 2 * 4096;
    constexpr u64 PATCH_SIZE = 256;
    tracked.CpuWriteBytes(TEX_POOL_VA + PAGE2_OFFSET, updated_guest.data() + PAGE2_OFFSET,
                          PATCH_SIZE);
    std::vector<u8> expected_texels(SIZE * SIZE * 4);
    std::vector<u8> patched_guest = initial_guest;
    std::memcpy(patched_guest.data() + PAGE2_OFFSET, updated_guest.data() + PAGE2_OFFSET,
                PATCH_SIZE);
    u32 tile_h = 0;
    u32 tile_d = 0;
    Nvn::TextureLevelTiles(reference.desc, 0, tile_h, tile_d);
    Tegra::Texture::UnswizzleTexture(expected_texels, patched_guest, 4, SIZE, SIZE, 1, tile_h,
                                     tile_d, 0, true);

    const std::vector<u8> got = read_back();
    size_t diff = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        diff += got[i] != expected_texels[i];
    }
    INFO("diff bytes " << diff << " cpu_changes " << context.Stats().cpu_changes << " uploads "
                      << context.Stats().uploads << " cpu_checks " << context.Stats().cpu_checks);
    REQUIRE(diff == 0);
    CHECK(context.Stats().cpu_changes >= 1);
    CHECK(context.Stats().ops_failed == 0);
}

TEST_CASE("Pool::MirrorRangeAllTrusted tracks trusted bitset across word boundaries",
          "[nvn][mirror]") {
    Nvn::Pool pool;
    constexpr size_t PAGE_COUNT = 200;
    pool.InitMirrorPages(PAGE_COUNT);
    CHECK(pool.mirror_trusted_count == 0);
    CHECK_FALSE(pool.MirrorRangeAllTrusted(0, 0));
    CHECK_FALSE(pool.MirrorRangeAllTrusted(0, PAGE_COUNT - 1));

    pool.SetMirrorPageTrusted(5, true);
    CHECK(pool.mirror_trusted_count == 0);
    CHECK_FALSE(pool.MirrorRangeAllTrusted(5, 5));

    for (size_t i = 0; i < PAGE_COUNT; ++i) {
        pool.mirror_pages[i].valid = true;
        pool.SetMirrorPageTrusted(i, true);
    }
    CHECK(pool.mirror_trusted_count == PAGE_COUNT);
    CHECK(pool.MirrorRangeAllTrusted(0, 0));
    CHECK(pool.MirrorRangeAllTrusted(63, 64));
    CHECK(pool.MirrorRangeAllTrusted(64, 127));
    CHECK(pool.MirrorRangeAllTrusted(60, 140));
    CHECK(pool.MirrorRangeAllTrusted(0, PAGE_COUNT - 1));

    pool.SetMirrorPageTrusted(64, false);
    CHECK(pool.mirror_trusted_count == PAGE_COUNT - 1);
    CHECK(pool.MirrorRangeAllTrusted(0, 63));
    CHECK_FALSE(pool.MirrorRangeAllTrusted(63, 64));
    CHECK_FALSE(pool.MirrorRangeAllTrusted(64, 127));
    CHECK(pool.MirrorRangeAllTrusted(65, 199));

    CHECK_FALSE(pool.MirrorRangeAllTrusted(10, 5));
    CHECK_FALSE(pool.MirrorRangeAllTrusted(0, PAGE_COUNT));

    pool.ClearAllMirrorTrusted();
    CHECK(pool.mirror_trusted_count == 0);
    for (const Nvn::Pool::MirrorPage& page : pool.mirror_pages) {
        CHECK_FALSE(page.trusted);
    }
    CHECK_FALSE(pool.MirrorRangeAllTrusted(0, 63));
}

TEST_CASE("nvn memory: vectorized alias transfer preserves bytes across power-of-two bpp and linear",
          "[nvn][memory][alias]") {
    auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    if (!Nvn::AliasTransferGpu::Supported(*vulkan->device)) {
        SKIP("no alias transfer shader on this device");
    }
    struct FormatCase {
        s32 format;
        PixelFormat pixel;
        VkFormat vk;
        u32 bpp;
        bool linear;
    };
    const FormatCase tc = GENERATE(
        FormatCase{0x01, PixelFormat::R8_UNORM, VK_FORMAT_R8_UNORM, 1, false},
        FormatCase{0x08, PixelFormat::R16_UINT, VK_FORMAT_R16_UINT, 2, false},
        FormatCase{0x25, PixelFormat::A8B8G8R8_UNORM, VK_FORMAT_A8B8G8R8_UNORM_PACK32, 4, false},
        FormatCase{0x17, PixelFormat::R32G32_UINT, VK_FORMAT_R32G32_UINT, 8, false},
        FormatCase{0x2F, PixelFormat::R32G32B32A32_UINT, VK_FORMAT_R32G32B32A32_UINT, 16, false},
        FormatCase{0x25, PixelFormat::A8B8G8R8_UNORM, VK_FORMAT_A8B8G8R8_UNORM_PACK32, 4, true});
    INFO("bpp=" << tc.bpp << " linear=" << tc.linear);

    constexpr u32 SRC_W = 64;
    constexpr u32 SRC_H = 64;
    constexpr u32 DST_W = 128;
    constexpr u32 DST_H = 32;
    Rig rig{*vulkan, true};

    VC::TextureDesc src_desc = MakeTexture(10, Rig::TEXTURE_POOL, 0, tc.format, SRC_W, SRC_H);
    if (tc.linear) {
        src_desc.flags = Nvn::TexFlag::Linear;
        src_desc.stride = SRC_W * tc.bpp;
    }
    VC::TextureDesc dst_desc = MakeTexture(11, Rig::TEXTURE_POOL, 0, tc.format, DST_W, DST_H);

    std::vector<u8> src_linear(static_cast<size_t>(SRC_W) * SRC_H * tc.bpp);
    for (size_t i = 0; i < src_linear.size(); ++i) {
        src_linear[i] = static_cast<u8>((i * 37 + 13) & 0xFF);
    }
    Nvn::Storage src_storage = MakeStorage(tc.format, SRC_W, SRC_H, 1, tc.pixel, tc.vk);
    src_storage.desc = {src_desc.target, src_desc.format, src_desc.flags, src_desc.samples,
                        src_desc.width,  src_desc.height, src_desc.depth, src_desc.levels,
                        src_desc.stride, src_desc.pkg_block_h};
    src_storage.layout = Nvn::ComputeTextureLayout(src_storage.desc);

    std::vector<u8> pool_bytes(src_linear.size() * 2 + 0x10000, 0x5A);
    if (tc.linear) {
        std::memcpy(pool_bytes.data(), src_linear.data(), src_linear.size());
    } else {
        const std::vector<u8> swz = SwizzleLevel0(src_storage, src_linear, tc.bpp, SRC_W, SRC_H);
        std::memcpy(pool_bytes.data(), swz.data(), swz.size());
    }
    std::memcpy(rig.texture_bytes, pool_bytes.data(), (std::min)(pool_bytes.size(), size_t{4_MiB}));

    rig.context.CreateTexture(src_desc);
    rig.context.CreateTexture(dst_desc);

    std::vector<u8> scratch_src(SRC_W * tc.bpp);
    std::memcpy(scratch_src.data(), src_linear.data(), scratch_src.size());
    u8* staging = rig.memory.Pointer(Rig::BUFFER_POOL_VA + 0x20000);
    std::memcpy(staging, scratch_src.data(), scratch_src.size());
    VC::CopyBufferTexturePayload upload{};
    upload.buffer = Rig::BUFFER_POOL_VA + 0x20000;
    upload.texture = {.serial = 10, .level = 0, .layer = 0};
    upload.region = {0, 0, 0, static_cast<s32>(SRC_W), 1, 1};
    std::vector<u64> list;
    Push(list, VC::Op::CopyBufferToTexture, upload);
    Run(rig.context, rig.seq, std::move(list));

    Nvn::Storage dst_storage = MakeStorage(tc.format, DST_W, DST_H, 1, tc.pixel, tc.vk);
    u32 dst_th = 0;
    u32 dst_td = 0;
    Nvn::TextureLevelTiles(dst_storage.desc, 0, dst_th, dst_td);
    std::vector<u8> expected(static_cast<size_t>(DST_W) * DST_H * tc.bpp);
    Tegra::Texture::UnswizzleTexture(expected, pool_bytes, tc.bpp, DST_W, DST_H, 1, dst_th,
                                     dst_td, 0, true);

    std::vector<u64> read_list;
    VC::CopyBufferTexturePayload copy{};
    copy.buffer = Rig::BUFFER_POOL_VA;
    copy.texture = {.serial = 11, .level = 0, .layer = 0};
    copy.region = {0, 0, 0, static_cast<s32>(DST_W), static_cast<s32>(DST_H), 1};
    Push(read_list, VC::Op::CopyTextureToBuffer, copy);
    Run(rig.context, rig.seq, std::move(read_list));

    REQUIRE(rig.context.Stats().alias_byte_transfers == 1);
    REQUIRE(rig.context.Stats().alias_unsupported == 0);
    REQUIRE(std::memcmp(rig.readback, expected.data(), expected.size()) == 0);
}

TEST_CASE("nvn memory: subresource offset alias, D32F<->R32F, and dead-writer pruning use fast path",
          "[nvn][memory][alias]") {
    auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    const auto push_set_rt = [](std::vector<u64>& list, std::span<const VC::RenderTargetRef> colors,
                                std::optional<VC::RenderTargetRef> depth) {
        const VC::SetRenderTargetsPayload p{.color_count = static_cast<u32>(colors.size()),
                                            .has_depth = depth.has_value() ? 1u : 0u};
        const size_t total_bytes =
            sizeof(VC::RecordHeader) + sizeof(p) +
            (colors.size() + (depth.has_value() ? 1u : 0u)) * sizeof(VC::RenderTargetRef);
        const size_t words = (total_bytes + 7) / 8;
        const size_t at = list.size();
        list.resize(at + words, 0);
        auto* header = reinterpret_cast<VC::RecordHeader*>(&list[at]);
        header->op = static_cast<u16>(VC::Op::SetRenderTargets);
        header->size = static_cast<u32>(words * 8);
        std::memcpy(&list[at + 1], &p, sizeof(p));
        auto* out = reinterpret_cast<VC::RenderTargetRef*>(
            reinterpret_cast<u8*>(&list[at + 1]) + sizeof(p));
        for (size_t i = 0; i < colors.size(); ++i) {
            out[i] = colors[i];
        }
        if (depth.has_value()) {
            out[colors.size()] = *depth;
        }
    };

    SECTION("Array layer and mip level subresource aliases use TransferOverlap") {
        Rig rig{*vulkan, true};
        VC::TextureDesc array_desc = MakeTexture(10, Rig::TEXTURE_POOL, 0, NVN_FORMAT_RGBA8, 32, 32);
        array_desc.target = static_cast<s32>(Nvn::TexTarget::Dim2DArray);
        array_desc.depth = 2;
        const Nvn::TextureLayout array_layout = Nvn::ComputeTextureLayout(
            {array_desc.target, array_desc.format, array_desc.flags, array_desc.samples,
             array_desc.width, array_desc.height, array_desc.depth, array_desc.levels,
             array_desc.stride, array_desc.pkg_block_h});
        rig.context.CreateTexture(array_desc);
        rig.context.CreateTexture(
            MakeTexture(11, Rig::TEXTURE_POOL, array_layout.layer_size, NVN_FORMAT_RGBA8, 32, 32));

        VC::ClearTexturePayload clear0 = ClearColor(10, 32, 32, 1, 0, 0, 1);
        VC::ClearTexturePayload clear1 = ClearColor(10, 32, 32, 0, 1, 0, 1);
        clear1.texture.layer = 1;
        std::vector<u64> list;
        Push(list, VC::Op::ClearTexture, clear0, 0xF);
        Push(list, VC::Op::ClearTexture, clear1, 0xF);
        Run(rig.context, rig.seq, std::move(list));

        const std::vector<u8> layer1 = rig.Read(11, 32, 32);
        CHECK(rig.context.Stats().alias_transfers == 1);
        CHECK(rig.context.Stats().alias_byte_transfers == 0);
        CHECK(rig.context.Stats().alias_unsupported == 0);
        for (u32 px = 0; px < 32u * 32u; ++px) {
            REQUIRE(layer1[px * 4 + 0] == 0);
            REQUIRE(layer1[px * 4 + 1] == 255);
            REQUIRE(layer1[px * 4 + 2] == 0);
            REQUIRE(layer1[px * 4 + 3] == 255);
        }

        constexpr u64 MIP_BASE = 0x100000;
        VC::TextureDesc mip_desc = MakeTexture(20, Rig::TEXTURE_POOL, MIP_BASE, NVN_FORMAT_RGBA8, 64, 64);
        mip_desc.levels = 2;
        const u64 lvl1_off = Nvn::TextureLevelOffset(
            {mip_desc.target, mip_desc.format, mip_desc.flags, mip_desc.samples, mip_desc.width,
             mip_desc.height, mip_desc.depth, mip_desc.levels, mip_desc.stride, mip_desc.pkg_block_h},
            1);
        rig.context.CreateTexture(mip_desc);
        rig.context.CreateTexture(
            MakeTexture(21, Rig::TEXTURE_POOL, MIP_BASE + lvl1_off, NVN_FORMAT_RGBA8, 32, 32));
        VC::ClearTexturePayload clear_mip1 = ClearColor(20, 32, 32, 0, 0, 1, 1);
        clear_mip1.texture.level = 1;
        std::vector<u64> mip_list;
        Push(mip_list, VC::Op::ClearTexture, clear_mip1, 0xF);
        Run(rig.context, rig.seq, std::move(mip_list));

        const std::vector<u8> mip1_seen = rig.Read(21, 32, 32);
        CHECK(rig.context.Stats().alias_transfers == 2);
        CHECK(rig.context.Stats().alias_byte_transfers == 0);
        for (u32 px = 0; px < 32u * 32u; ++px) {
            REQUIRE(mip1_seen[px * 4 + 0] == 0);
            REQUIRE(mip1_seen[px * 4 + 1] == 0);
            REQUIRE(mip1_seen[px * 4 + 2] == 255);
            REQUIRE(mip1_seen[px * 4 + 3] == 255);
        }
    }

    SECTION("D32F to R32F reinterpretation uses buffer copy via TransferOverlap") {
        Rig rig{*vulkan, true};
        constexpr s32 NVN_FORMAT_D32F = 0x34;
        constexpr s32 NVN_FORMAT_R32F = 0x0A;
        rig.context.CreateTexture(MakeTexture(30, Rig::TEXTURE_POOL, 0, NVN_FORMAT_D32F, 64, 64));
        rig.context.CreateTexture(MakeTexture(31, Rig::TEXTURE_POOL, 0, NVN_FORMAT_R32F, 64, 64));

        std::vector<u64> list;
        push_set_rt(list, {}, VC::RenderTargetRef{.texture = {.serial = 30, .level = 0, .layer = 0}});
        Push(list, VC::Op::ClearDepthStencil,
             VC::ClearDepthStencilPayload{.depth = 0.5f, .depth_mask = 1, .stencil = 0, .stencil_mask = 0});
        push_set_rt(list, {}, std::nullopt);
        Push(list, VC::Op::CopyTextureToBuffer, CopyToBuffer(Rig::BUFFER_POOL_VA, 31, 64, 64));
        Run(rig.context, rig.seq, std::move(list));

        CHECK(rig.context.Stats().ops_failed == 0);
        CHECK(rig.context.Stats().alias_transfers == 1);
        CHECK(rig.context.Stats().alias_byte_transfers == 0);
        for (u32 px = 0; px < 64u * 64u; ++px) {
            float v = 0.0f;
            std::memcpy(&v, rig.readback + px * sizeof(float), sizeof(float));
            REQUIRE(v == 0.5f);
        }
    }

    SECTION("ResolveOverlaps prunes older writer superseded by newer full-coverage writer") {
        Rig rig{*vulkan, true};
        rig.context.CreateTexture(MakeTexture(40, Rig::TEXTURE_POOL, 0, NVN_FORMAT_RGBA8, 32, 64));
        VC::TextureDesc tex41 = MakeTexture(41, Rig::TEXTURE_POOL, 0, NVN_FORMAT_RGBA8, 64, 64);
        tex41.target = static_cast<s32>(Nvn::TexTarget::Dim2DArray);
        tex41.depth = 2;
        rig.context.CreateTexture(tex41);
        rig.context.CreateTexture(MakeTexture(42, Rig::TEXTURE_POOL, 0, NVN_FORMAT_RGBA8, 64, 64));

        std::vector<u64> list;
        Push(list, VC::Op::ClearTexture, ClearColor(40, 32, 64, 1, 0, 0, 1), 0xF);
        VC::ClearTexturePayload clear41 = ClearColor(41, 64, 64, 0, 0, 1, 1);
        clear41.layer_count = 2;
        clear41.region.depth = 2;
        Push(list, VC::Op::ClearTexture, clear41, 0xF);
        Run(rig.context, rig.seq, std::move(list));

        const std::vector<u8> seen = rig.Read(42, 64, 64);
        CHECK(rig.context.Stats().alias_transfers == 1);
        CHECK(rig.context.Stats().alias_byte_transfers == 0);
        for (u32 px = 0; px < 64u * 64u; ++px) {
            REQUIRE(seen[px * 4 + 0] == 0);
            REQUIRE(seen[px * 4 + 1] == 0);
            REQUIRE(seen[px * 4 + 2] == 255);
            REQUIRE(seen[px * 4 + 3] == 255);
        }
    }
}

TEST_CASE("nvn memory: deferred LOAD_OP_CLEAR executes clear-only pass and scissor fallback",
          "[nvn][memory][clear]") {
    auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    Rig rig{*vulkan, true};
    rig.context.CreateTexture(MakeTexture(50, Rig::TEXTURE_POOL, 0, NVN_FORMAT_RGBA8, 64, 64));

    const auto push_set_rt0 = [](std::vector<u64>& list, u64 serial) {
        const VC::RenderTargetRef color{.texture = {.serial = serial, .level = 0, .layer = 0}};
        const VC::SetRenderTargetsPayload p{.color_count = 1, .has_depth = 0};
        const size_t total_bytes = sizeof(VC::RecordHeader) + sizeof(p) + sizeof(color);
        const size_t words = (total_bytes + 7) / 8;
        const size_t at = list.size();
        list.resize(at + words, 0);
        auto* header = reinterpret_cast<VC::RecordHeader*>(&list[at]);
        header->op = static_cast<u16>(VC::Op::SetRenderTargets);
        header->size = static_cast<u32>(words * 8);
        std::memcpy(&list[at + 1], &p, sizeof(p));
        std::memcpy(reinterpret_cast<u8*>(&list[at + 1]) + sizeof(p), &color, sizeof(color));
    };
    const auto push_scissor = [](std::vector<u64>& list, s32 x, s32 y, s32 w, s32 h) {
        const VC::SetScissorsPayload p{.first = 0, .count = 1};
        const VC::ScissorRect rect{.x = x, .y = y, .width = w, .height = h};
        const size_t total_bytes = sizeof(VC::RecordHeader) + sizeof(p) + sizeof(rect);
        const size_t words = (total_bytes + 7) / 8;
        const size_t at = list.size();
        list.resize(at + words, 0);
        auto* header = reinterpret_cast<VC::RecordHeader*>(&list[at]);
        header->op = static_cast<u16>(VC::Op::SetScissors);
        header->size = static_cast<u32>(words * 8);
        std::memcpy(&list[at + 1], &p, sizeof(p));
        std::memcpy(reinterpret_cast<u8*>(&list[at + 1]) + sizeof(p), &rect, sizeof(rect));
    };
    const auto push_clear_color = [](std::vector<u64>& list, f32 r, f32 g, f32 b, f32 a) {
        VC::ClearColorPayload clear{};
        clear.index = 0;
        clear.mask = 0xF;
        const f32 c[4]{r, g, b, a};
        std::memcpy(clear.color, c, sizeof(c));
        Push(list, VC::Op::ClearColor, clear);
    };

    std::vector<u64> list;
    push_set_rt0(list, 50);
    push_clear_color(list, 1.0f, 0.0f, 0.0f, 1.0f);
    push_scissor(list, 0, 0, 32, 64);
    push_clear_color(list, 0.0f, 1.0f, 0.0f, 1.0f);
    Push(list, VC::Op::CopyTextureToBuffer, CopyToBuffer(Rig::BUFFER_POOL_VA, 50, 64, 64));
    Run(rig.context, rig.seq, std::move(list));

    REQUIRE(rig.context.Stats().ops_failed == 0);
    for (u32 y = 0; y < 64; ++y) {
        for (u32 x = 0; x < 64; ++x) {
            const u8* px = rig.readback + (static_cast<size_t>(y) * 64 + x) * 4;
            if (x < 32) {
                REQUIRE(px[0] == 0);
                REQUIRE(px[1] == 255);
                REQUIRE(px[2] == 0);
                REQUIRE(px[3] == 255);
            } else {
                REQUIRE(px[0] == 255);
                REQUIRE(px[1] == 0);
                REQUIRE(px[2] == 0);
                REQUIRE(px[3] == 255);
            }
        }
    }

    std::vector<u64> end_flush;
    push_scissor(end_flush, 0, 0, 64, 64);
    push_set_rt0(end_flush, 50);
    push_clear_color(end_flush, 0.0f, 0.0f, 1.0f, 1.0f);
    Run(rig.context, rig.seq, std::move(end_flush));
    const std::vector<u8> blue = rig.Read(50, 64, 64);
    for (u32 px = 0; px < 64u * 64u; ++px) {
        REQUIRE(blue[px * 4 + 0] == 0);
        REQUIRE(blue[px * 4 + 1] == 0);
        REQUIRE(blue[px * 4 + 2] == 255);
        REQUIRE(blue[px * 4 + 3] == 255);
    }
}

TEST_CASE("nvn memory: multi-source ResolveOverlaps prunes dead writers and batches "
          "TransferOverlapBytes",
          "[nvn][memory][alias]") {
    auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    constexpr u64 POOL_VA = 0x3000'0000;
    constexpr u64 TEX_POOL_VA = 0x4000'0000;

    SECTION("identical-layout dead writer is pruned before byte-alias transfer") {
        FakeMemory memory;
        u8* data = memory.Add(POOL_VA, 1_MiB);
        std::memset(data, 0, 1_MiB);
        memory.Add(TEX_POOL_VA, 1_MiB);

        Nvn::Context context(*vulkan->device, vulkan->submit_mutex, nullptr, {});
        context.SetGuestMemory(&memory);
        context.CreatePool(
            {.serial = 1, .guest_address = POOL_VA, .size = 1_MiB, .flags = POOL_CPU_CACHED});
        context.CreatePool({.serial = 2,
                            .guest_address = TEX_POOL_VA,
                            .size = 1_MiB,
                            .flags = POOL_CPU_NO_ACCESS});
        context.CreateTexture(MakeTexture(10, 2, 0, NVN_FORMAT_RGBA8, 64, 64));
        context.CreateTexture(MakeTexture(11, 2, 0, NVN_FORMAT_RGBA8, 64, 64));
        VC::TextureDesc dst = MakeTexture(12, 2, 0, NVN_FORMAT_RGBA8, 64, 64);
        dst.flags = Nvn::TexFlag::Linear;
        dst.stride = 64 * 4;
        context.CreateTexture(dst);

        std::vector<u64> list;
        Push(list, VC::Op::ClearTexture, ClearColor(10, 64, 64, 1.0f, 0.0f, 0.0f, 1.0f), 0xF);
        Push(list, VC::Op::ClearTexture, ClearColor(11, 64, 64, 0.0f, 1.0f, 0.0f, 1.0f), 0xF);
        Push(list, VC::Op::CopyTextureToBuffer, CopyToBuffer(POOL_VA, 12, 64, 64));
        u64 seq = 0;
        Run(context, seq, std::move(list));

        const Nvn::ContextStats stats = context.Stats();
        CHECK(stats.ops_failed == 0);
        CHECK(stats.ops_unsupported == 0);
        CHECK(stats.alias_byte_transfers == 1);
        for (u32 px = 0; px < 64u * 64u; ++px) {
            REQUIRE(data[px * 4 + 0] == 0);
            REQUIRE(data[px * 4 + 1] == 255);
            REQUIRE(data[px * 4 + 2] == 0);
            REQUIRE(data[px * 4 + 3] == 255);
        }
    }

    SECTION("multiple disjoint byte-alias sources are batched into one TransferOverlapBytes") {
        FakeMemory memory;
        u8* data = memory.Add(POOL_VA, 1_MiB);
        std::memset(data, 0, 1_MiB);
        memory.Add(TEX_POOL_VA, 1_MiB);

        const VC::TextureDesc src1 = MakeTexture(10, 2, 0, NVN_FORMAT_RGBA8, 64, 8);
        const u64 band_bytes =
            MakeStorage(NVN_FORMAT_RGBA8, 64, 8, 1, PixelFormat::A8B8G8R8_UNORM,
                        VK_FORMAT_A8B8G8R8_UNORM_PACK32)
                .layout.size;
        REQUIRE(band_bytes % 256 == 0);
        const u32 band_rows = static_cast<u32>(band_bytes / 256);
        const u32 dst_height = band_rows * 4;

        VC::TextureDesc dst = MakeTexture(12, 2, 0, NVN_FORMAT_RGBA8, 64, dst_height);
        dst.flags = Nvn::TexFlag::Linear;
        dst.stride = 64 * 4;

        Nvn::Context context(*vulkan->device, vulkan->submit_mutex, nullptr, {});
        context.SetGuestMemory(&memory);
        context.CreatePool(
            {.serial = 1, .guest_address = POOL_VA, .size = 1_MiB, .flags = POOL_CPU_CACHED});
        context.CreatePool({.serial = 2,
                            .guest_address = TEX_POOL_VA,
                            .size = 1_MiB,
                            .flags = POOL_CPU_NO_ACCESS});
        context.CreateTexture(src1);
        context.CreateTexture(MakeTexture(11, 2, band_bytes * 2, NVN_FORMAT_RGBA8, 64, 8));
        context.CreateTexture(dst);

        std::vector<u64> list;
        Push(list, VC::Op::ClearTexture, ClearColor(12, 64, dst_height, 0.0f, 0.0f, 1.0f, 1.0f),
             0xF);
        Push(list, VC::Op::ClearTexture, ClearColor(10, 64, 8, 1.0f, 0.0f, 0.0f, 1.0f), 0xF);
        Push(list, VC::Op::ClearTexture, ClearColor(11, 64, 8, 0.0f, 1.0f, 0.0f, 1.0f), 0xF);
        Push(list, VC::Op::CopyTextureToBuffer, CopyToBuffer(POOL_VA, 12, 64, dst_height));
        u64 seq = 0;
        Run(context, seq, std::move(list));

        const Nvn::ContextStats stats = context.Stats();
        CHECK(stats.ops_failed == 0);
        CHECK(stats.ops_unsupported == 0);
        CHECK(stats.alias_byte_transfers == 1);
        for (u32 y = 0; y < dst_height; ++y) {
            u8 er = 0;
            u8 eg = 0;
            u8 eb = 255;
            if (y < 8) {
                er = 255;
                eb = 0;
            } else if (y >= band_rows * 2 && y < band_rows * 2 + 8) {
                eg = 255;
                eb = 0;
            }
            for (u32 x = 0; x < 64; ++x) {
                const size_t idx = (static_cast<size_t>(y) * 64 + x) * 4;
                REQUIRE(data[idx + 0] == er);
                REQUIRE(data[idx + 1] == eg);
                REQUIRE(data[idx + 2] == eb);
                REQUIRE(data[idx + 3] == 255);
            }
        }
    }
}

TEST_CASE("nvn memory: lazy STORAGE_BIT and format-list upgrade preserves contents",
          "[nvn][memory][dcc]") {
    auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    constexpr u64 POOL_VA = 0x3000'0000;
    constexpr u64 TEX_POOL_VA = 0x4000'0000;
    FakeMemory memory;
    u8* data = memory.Add(POOL_VA, 64_KiB);
    std::memset(data, 0, 64_KiB);
    memory.Add(TEX_POOL_VA, 1_MiB);

    Nvn::Context context(*vulkan->device, vulkan->submit_mutex, nullptr, {});
    context.SetGuestMemory(&memory);
    context.CreatePool(
        {.serial = 1, .guest_address = POOL_VA, .size = 64_KiB, .flags = POOL_CPU_CACHED});
    context.CreatePool({.serial = 2,
                        .guest_address = TEX_POOL_VA,
                        .size = 1_MiB,
                        .flags = POOL_CPU_NO_ACCESS});
    VC::TextureDesc tex = MakeTexture(10, 2, 0, NVN_FORMAT_RGBA8, 8, 8);
    tex.flags = Nvn::TexFlag::Compressible;
    context.CreateTexture(tex);

    u64 seq = 0;
    {
        std::vector<u64> list;
        Push(list, VC::Op::ClearTexture, ClearColor(10, 8, 8, 1.0f, 0.0f, 1.0f, 1.0f), 0xF);
        Run(context, seq, std::move(list));
    }

    VC::TextureDesc view = tex;
    view.serial = 11;
    view.view_of = 10;
    view.view.set_format = true;
    view.view.format = NVN_FORMAT_R32UI;
    context.CreateTexture(view);

    {
        std::vector<u64> list;
        VC::ClearTexturePayload partial = ClearColor(10, 4, 8, 0.0f, 1.0f, 0.0f, 1.0f);
        partial.region = {0, 0, 0, 4, 8, 1};
        Push(list, VC::Op::ClearTexture, partial, 0xF);
        Push(list, VC::Op::CopyTextureToBuffer, CopyToBuffer(POOL_VA, 10, 8, 8));
        Run(context, seq, std::move(list));
    }

    const Nvn::ContextStats stats = context.Stats();
    CHECK(stats.ops_failed == 0);
    CHECK(stats.ops_unsupported == 0);
    for (u32 y = 0; y < 8; ++y) {
        for (u32 x = 0; x < 8; ++x) {
            const size_t idx = (static_cast<size_t>(y) * 8 + x) * 4;
            REQUIRE(data[idx + 0] == (x < 4 ? 0 : 255));
            REQUIRE(data[idx + 1] == (x < 4 ? 255 : 0));
            REQUIRE(data[idx + 2] == (x < 4 ? 0 : 255));
            REQUIRE(data[idx + 3] == 255);
        }
    }
}

TEST_CASE("nvn memory: Compressible CpuNoAccess pool defers VkBuffer backing until buffer use",
          "[nvn][memory][pool]") {
    auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }

    SECTION("Context::Impl skips eager backing and backs lazily on EnsureBacking") {
        Nvn::Context::Impl impl(*vulkan->device, vulkan->submit_mutex, nullptr,
                                {.allow_host_import = false, .background_backing = false});
        constexpr u64 POOL_BYTES = 1_MiB;
        impl.CreatePoolNow({.serial = 1,
                            .guest_address = 0x5000'0000,
                            .size = POOL_BYTES,
                            .flags = Nvn::PoolFlag::CpuNoAccess | Nvn::PoolFlag::Compressible});
        const auto& raw = impl.RawGlobalMemoryTable();
        (void)raw;
        const auto pool = impl.pools.at(1);
        REQUIRE(pool->pending.load());
        REQUIRE(pool->backing == Nvn::Pool::Backing::None);
        REQUIRE(impl.pool_bytes.load() == 0);

        impl.EnsureBacking(*pool);
        REQUIRE_FALSE(pool->pending.load());
        REQUIRE(pool->backing == Nvn::Pool::Backing::DeviceLocal);
        REQUIRE(impl.pool_bytes.load() == POOL_BYTES);
    }

    SECTION("Large (>= 16 MiB) plain CpuNoAccess pool is deferred without host import") {
        Nvn::Context::Impl impl(*vulkan->device, vulkan->submit_mutex, nullptr,
                                {.allow_host_import = false, .background_backing = false});
        constexpr u64 SMALL_BYTES = 1_MiB;
        constexpr u64 LARGE_BYTES = 16_MiB;
        impl.CreatePoolNow({.serial = 1,
                            .guest_address = 0x5000'0000,
                            .size = SMALL_BYTES,
                            .flags = Nvn::PoolFlag::CpuNoAccess});
        impl.CreatePoolNow({.serial = 2,
                            .guest_address = 0x6000'0000,
                            .size = LARGE_BYTES,
                            .flags = Nvn::PoolFlag::CpuNoAccess});
        const auto& raw = impl.RawGlobalMemoryTable();
        (void)raw;
        const auto small_pool = impl.pools.at(1);
        const auto large_pool = impl.pools.at(2);
        REQUIRE_FALSE(small_pool->pending.load());
        REQUIRE(small_pool->backing == Nvn::Pool::Backing::DeviceLocal);
        REQUIRE(large_pool->pending.load());
        REQUIRE(large_pool->backing == Nvn::Pool::Backing::None);
        REQUIRE(impl.pool_bytes.load() == SMALL_BYTES);

        impl.EnsureBacking(*large_pool);
        REQUIRE_FALSE(large_pool->pending.load());
        REQUIRE(large_pool->backing == Nvn::Pool::Backing::DeviceLocal);
        REQUIRE(impl.pool_bytes.load() == SMALL_BYTES + LARGE_BYTES);
    }

    SECTION("ShaderCode pool is backed with the raw global memory table") {
        Nvn::Context::Impl impl(*vulkan->device, vulkan->submit_mutex, nullptr,
                                {.allow_host_import = false, .background_backing = false});
        constexpr u64 POOL_BYTES = 1_MiB;
        impl.CreatePoolNow({.serial = 1,
                            .guest_address = 0x5000'0000,
                            .size = POOL_BYTES,
                            .flags = Nvn::PoolFlag::CpuNoAccess | Nvn::PoolFlag::ShaderCode});
        const auto& raw = impl.RawGlobalMemoryTable();
        const auto pool = impl.pools.at(1);
        REQUIRE_FALSE(pool->pending.load());
        REQUIRE(pool->backing == Nvn::Pool::Backing::DeviceLocal);
        REQUIRE(std::ranges::find(raw.pool_serials, u64{1}) != raw.pool_serials.end());
    }

    SECTION("Texture operations do not back Compressible pool while ClearBuffer does") {
        constexpr u64 BUF_POOL_VA = 0x3000'0000;
        constexpr u64 TEX_POOL_VA = 0x4000'0000;
        constexpr u64 BUF_BYTES = 1_MiB;
        constexpr u64 TEX_BYTES = 2_MiB;
        FakeMemory memory;
        u8* readback = memory.Add(BUF_POOL_VA, BUF_BYTES);
        std::memset(readback, 0, BUF_BYTES);
        memory.Add(TEX_POOL_VA, TEX_BYTES);

        Nvn::Context context(*vulkan->device, vulkan->submit_mutex, nullptr,
                             {.allow_host_import = false, .background_backing = true});
        context.SetGuestMemory(&memory);
        context.CreatePool(
            {.serial = 1, .guest_address = BUF_POOL_VA, .size = BUF_BYTES, .flags = POOL_CPU_CACHED});
        context.CreatePool({.serial = 2,
                            .guest_address = TEX_POOL_VA,
                            .size = TEX_BYTES,
                            .flags = Nvn::PoolFlag::CpuNoAccess | Nvn::PoolFlag::Compressible});
        VC::TextureDesc tex = MakeTexture(10, 2, 0, NVN_FORMAT_RGBA8, 8, 8);
        tex.flags = Nvn::TexFlag::Compressible;
        context.CreateTexture(tex);

        u64 seq = 0;
        {
            std::vector<u64> list;
            Push(list, VC::Op::ClearTexture, ClearColor(10, 8, 8, 1.0f, 0.25f, 0.5f, 1.0f), 0xF);
            Push(list, VC::Op::CopyTextureToBuffer, CopyToBuffer(BUF_POOL_VA, 10, 8, 8));
            Run(context, seq, std::move(list));
        }

        CHECK(context.DescribeState().find("pool_MB=1 ") != std::string::npos);
        REQUIRE(readback[0] == 255);
        REQUIRE(readback[3] == 255);

        {
            std::vector<u64> list;
            Push(list, VC::Op::ClearBuffer,
                 VC::ClearBufferPayload{.address = TEX_POOL_VA, .size = 256, .value = 0x11223344u});
            Run(context, seq, std::move(list));
        }

        CHECK(context.DescribeState().find("pool_MB=3 ") != std::string::npos);
        const Nvn::ContextStats stats = context.Stats();
        CHECK(stats.ops_failed == 0);
        CHECK(stats.ops_unsupported == 0);
    }
}

TEST_CASE("NVN tracked textures upload straight from imported guest memory",
          "[nvn][mkw][sparse][imported-upload]") {
    auto vulkan = MakeHeadlessVulkan({.nvn_hle = true});
    if (!vulkan || !vulkan->device->IsExtExternalMemoryHostSupported() ||
        !vulkan->device->IsSparseResidencyImageSupported(VK_IMAGE_TYPE_2D) ||
        !vulkan->device->CanUseUnbackedSparseImages()) {
        SKIP("needs host memory import and sparse residency images");
    }
    const bool split = GENERATE(false, true);
    CAPTURE(split);
    constexpr u64 PHYSICAL_POOL = 5;
    constexpr u64 VIRTUAL_POOL = 6;
    constexpr u64 READBACK_POOL = 7;
    constexpr u64 PHYSICAL_VA = 0x3000'0000;
    constexpr u64 READBACK_VA = 0x2000'0000;
    constexpr u64 VIRTUAL_VA = 0x7D00'0000'0000'0000ULL;
    constexpr u64 TILE = 64_KiB;
    constexpr u64 SIZE = 4_MiB;
    constexpr u64 FIRST_RUN = 17 * TILE;
    constexpr u32 SIDE = 256;
    FakeMemory backing;
    if (split) {
        backing.Add(PHYSICAL_VA, FIRST_RUN);
        backing.Add(PHYSICAL_VA + FIRST_RUN, SIZE - FIRST_RUN);
    } else {
        backing.Add(PHYSICAL_VA, SIZE);
    }
    u8* const readback = backing.Add(READBACK_VA, 1_MiB);
    TrackedMemory tracked{backing};
    Nvn::Context context(*vulkan->device, vulkan->submit_mutex, nullptr,
                         {.early_submit = false,
                          .try_storage_vram = false,
                          .mirror_hash_tracked = true});
    context.SetGuestMemory(&tracked);
    context.SetTitleId(Settings::MarioKartWorldProgramId);
    context.CreatePool({.serial = PHYSICAL_POOL, .guest_address = PHYSICAL_VA, .size = SIZE,
                        .flags = POOL_CPU_CACHED});
    context.CreatePool({.serial = READBACK_POOL, .guest_address = READBACK_VA, .size = 1_MiB,
                        .flags = POOL_CPU_CACHED});
    context.CreatePool({.serial = VIRTUAL_POOL, .guest_address = VIRTUAL_VA, .size = 64_MiB,
                        .flags = POOL_VIRTUAL});
    u64 seq = 0;

    const auto put_tile = [&](u64 tile, u8 seed) {
        std::vector<u8> texels(TILE);
        for (u32 i = 0; i < texels.size(); ++i) {
            texels[i] = static_cast<u8>(i * 31 + (i >> 8) * 7 + seed);
        }
        std::vector<u8> guest(TILE);
        Tegra::Texture::SwizzleTexture(guest, texels, 1, SIDE, SIDE, 1, 5, 0, 0, true);
        tracked.CpuWriteBytes(PHYSICAL_VA + tile * TILE, guest.data(), TILE);
        return texels;
    };
    const auto a = put_tile(2, 11);
    const auto b = put_tile(16, 57);
    const auto c = put_tile(20, 101);
    VC::TextureDesc desc = MakeTexture(10, VIRTUAL_POOL, 0, 0x01, 8192, 8192);
    desc.flags = 0x20;
    context.CreateTexture(desc);
    context.MapVirtual(VIRTUAL_POOL, {{0, PHYSICAL_POOL, 2 * TILE, TILE},
                                      {TILE, PHYSICAL_POOL, 16 * TILE, TILE},
                                      {2 * TILE, PHYSICAL_POOL, 20 * TILE, TILE}});
    const auto read = [&](u32 tile) {
        VC::CopyBufferTexturePayload copy{};
        copy.buffer = READBACK_VA;
        copy.texture = {.serial = 10};
        copy.region = {static_cast<s32>(tile * SIDE), 0, 0, SIDE, SIDE, 1};
        std::vector<u64> list;
        Push(list, VC::Op::CopyTextureToBuffer, copy);
        Run(context, seq, std::move(list));
        return std::vector<u8>(readback, readback + TILE);
    };
    CHECK((read(0) == a));
    CHECK((read(1) == b));
    CHECK((read(2) == c));
    if (split && context.Stats().pools_split_imported == 0) {
        SKIP("the device did not import the split pool");
    }
    CHECK(context.Stats().sparse_imported_tiles == 3);
    CHECK(context.Stats().uploads == 3);

    const auto d = put_tile(21, 201);
    context.MapVirtual(VIRTUAL_POOL, {{2 * TILE, PHYSICAL_POOL, 21 * TILE, TILE}});
    CHECK((read(2) == d));
    CHECK((read(0) == a));
    CHECK(context.Stats().sparse_imported_tiles == 4);

    constexpr u32 WIDTH = 256;
    constexpr u32 HEIGHT = 128;
    constexpr u64 DENSE = 2_MiB;
    const auto source = MakeStorage(NVN_FORMAT_RGBA8, WIDTH, HEIGHT, 1,
                                    PixelFormat::A8B8G8R8_UNORM, VK_FORMAT_A8B8G8R8_UNORM_PACK32);
    const u64 direct = context.Stats().untile_gpu_direct;
    context.CreateTexture(
        MakeTexture(11, PHYSICAL_POOL, DENSE, NVN_FORMAT_RGBA8, WIDTH, HEIGHT));
    for (const u8 seed : {u8{63}, u8{64}}) {
        const auto expected = Gradient(WIDTH, HEIGHT, seed);
        const auto bytes = SwizzleLevel0(source, expected, 4, WIDTH, HEIGHT);
        tracked.CpuWriteBytes(PHYSICAL_VA + DENSE, bytes.data(), bytes.size());
        std::vector<u64> list;
        Push(list, VC::Op::CopyTextureToBuffer, CopyToBuffer(READBACK_VA, 11, WIDTH, HEIGHT));
        Run(context, seq, std::move(list));
        CHECK((std::vector<u8>(readback, readback + expected.size()) == expected));
    }
    CHECK(context.Stats().untile_gpu_direct == direct + 2);
    CHECK(context.Stats().ops_failed == 0);
}

TEST_CASE("nvn save state: GPU-only pool bytes, textures and mappings move to a new context",
          "[nvn]") {
    auto vulkan = MakeHeadlessVulkan({.nvn_hle = true});
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    constexpr u64 GPU_POOL = 5;
    constexpr u64 VIRTUAL_POOL = 6;
    constexpr u64 GPU_VA = 0x3000'0000;
    constexpr u64 VIRTUAL_VA = 0x7D00'0000'0000'0000ULL;
    constexpr u32 SIZE = 64;
    struct Block {
        VC::GpuContentHeader header;
        std::vector<u8> bytes;
    };
    std::vector<Block> blocks;
    std::vector<VC::VirtualPoolMapping> mappings;
    VC::GpuContentStats stats;
    const auto create_pools = [](Rig& rig) {
        rig.memory.Add(GPU_VA, 1_MiB);
        rig.context.CreatePool({.serial = GPU_POOL,
                                .guest_address = GPU_VA,
                                .size = 1_MiB,
                                .flags = POOL_CPU_NO_ACCESS});
        rig.context.CreatePool({.serial = VIRTUAL_POOL,
                                .guest_address = VIRTUAL_VA,
                                .size = 4_MiB,
                                .flags = POOL_VIRTUAL});
    };
    const auto create_textures = [](Rig& rig) {
        rig.context.CreateTexture(
            MakeTexture(10, Rig::TEXTURE_POOL, 0, NVN_FORMAT_RGBA8, SIZE, SIZE));
        rig.context.CreateTexture(MakeTexture(11, GPU_POOL, 0x40000, NVN_FORMAT_RGBA8, SIZE, SIZE));
    };
    const auto copy_buffer = [](Rig& rig, u64 src, u64 dst) {
        std::vector<u64> list;
        VC::CopyBufferToBufferPayload copy{};
        copy.src = src;
        copy.dst = dst;
        copy.size = 0x200;
        Push(list, VC::Op::CopyBufferToBuffer, copy);
        Run(rig.context, rig.seq, std::move(list));
    };
    std::vector<u8> pattern(0x200);
    for (size_t i = 0; i < pattern.size(); ++i) {
        pattern[i] = static_cast<u8>(i * 7 + 3);
    }
    {
        Rig rig{*vulkan, true};
        create_pools(rig);
        create_textures(rig);
        rig.context.MapVirtual(VIRTUAL_POOL, {{0x10000, GPU_POOL, 0x20000, 0x10000}});
        std::memcpy(rig.readback, pattern.data(), pattern.size());
        copy_buffer(rig, Rig::BUFFER_POOL_VA, GPU_VA + 0x20100);
        std::vector<u64> list;
        Push(list, VC::Op::ClearTexture, ClearColor(10, SIZE, SIZE, 1.0f, 0.0f, 0.0f, 1.0f), 0xF);
        Push(list, VC::Op::ClearTexture, ClearColor(11, SIZE, SIZE, 0.0f, 0.0f, 1.0f, 1.0f), 0xF);
        Run(rig.context, rig.seq, std::move(list));
        REQUIRE(rig.context.CaptureVirtualMappings(mappings));
        REQUIRE(rig.context.CaptureGpuContents(
            [&](const VC::GpuContentHeader& header, std::span<const u8> bytes) {
                blocks.push_back({header, {bytes.begin(), bytes.end()}});
                return true;
            },
            stats));
        CHECK(AllTexels(rig.Read(10, SIZE, SIZE), 255, 0, 0, 255));

        std::memset(rig.readback, 0xEE, pattern.size());
        copy_buffer(rig, Rig::BUFFER_POOL_VA, GPU_VA + 0x20100);
        copy_buffer(rig, Rig::BUFFER_POOL_VA, GPU_VA + 0x90000);
        REQUIRE(rig.context.ReloadCpuNoAccessPools());
        std::string pool_reason;
        REQUIRE(rig.context.RestoreGpuContents(blocks[0].header, blocks[0].bytes, pool_reason) ==
                VC::GpuContentRestore::Restored);
        copy_buffer(rig, GPU_VA + 0x20100, Rig::BUFFER_POOL_VA);
        CHECK(std::memcmp(rig.readback, pattern.data(), pattern.size()) == 0);
        copy_buffer(rig, GPU_VA + 0x90000, Rig::BUFFER_POOL_VA);
        CHECK(std::ranges::all_of(std::span{rig.readback, pattern.size()},
                                  [](u8 value) { return value == 0; }));

        CHECK_FALSE(rig.context.CaptureGpuContents(
            [](const VC::GpuContentHeader&, std::span<const u8>) { return false; }, stats));
        rig.context.NotifyHostWrite(Rig::TEXTURE_POOL_VA, SIZE * SIZE * 4);
        std::vector<u64> textures;
        REQUIRE(rig.context.CaptureGpuContents(
            [&](const VC::GpuContentHeader& header, std::span<const u8>) {
                if (header.kind == VC::GpuContentKind::TextureImage) {
                    textures.push_back(header.serial);
                }
                return true;
            },
            stats));
        CHECK(textures == std::vector<u64>{11});
    }
    REQUIRE(mappings.size() == 1);
    REQUIRE(blocks.size() == 3);
    REQUIRE(blocks[0].header.kind == VC::GpuContentKind::PoolPages);

    Rig fresh{*vulkan, true};
    create_pools(fresh);
    fresh.context.MapVirtual(VIRTUAL_POOL, {mappings[0].mapping});
    create_textures(fresh);
    std::string reason;
    for (const Block& block : blocks) {
        INFO(reason);
        REQUIRE(fresh.context.RestoreGpuContents(block.header, block.bytes, reason) ==
                VC::GpuContentRestore::Restored);
    }
    CHECK(AllTexels(fresh.Read(10, SIZE, SIZE), 255, 0, 0, 255));
    CHECK(AllTexels(fresh.Read(11, SIZE, SIZE), 0, 0, 255, 255));
    copy_buffer(fresh, VIRTUAL_VA + 0x10100, Rig::BUFFER_POOL_VA);
    CHECK(std::memcmp(fresh.readback, pattern.data(), pattern.size()) == 0);

    Block wrong = blocks[1];
    wrong.header.serial = 99;
    CHECK(fresh.context.RestoreGpuContents(wrong.header, wrong.bytes, reason) ==
          VC::GpuContentRestore::Failed);
    CHECK_FALSE(reason.empty());
    wrong = blocks[1];
    wrong.bytes.pop_back();
    CHECK(fresh.context.RestoreGpuContents(wrong.header, wrong.bytes, reason) ==
          VC::GpuContentRestore::Skipped);
    CHECK(fresh.context.Stats().ops_failed == 0);
}
