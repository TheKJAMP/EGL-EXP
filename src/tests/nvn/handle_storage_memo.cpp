// SPDX-FileCopyrightText: Copyright 2026 Eglantine Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <memory>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "video_core/renderer_vulkan/nvn/nvn_draw_plan.h"
#include "video_core/renderer_vulkan/nvn/nvn_handle_storage_memo.h"

namespace {

using Vulkan::Nvn::AppendBufferInfo;
using Vulkan::Nvn::DrawPlan;
using Vulkan::Nvn::HandleStorageMemo;
using Vulkan::Nvn::Pool;
using Vulkan::Nvn::Storage;

struct Buffer {
    u64 address{};
    u64 size{};
};

}

TEST_CASE("NVN handle storage memo: one draw resolves each table once", "[nvn]") {
    HandleStorageMemo<Buffer> memo;
    const int layout{};
    u64 calls = 0;
    const auto resolve = [&] { return Buffer{0x1000 + calls++, 64}; };
    {
        const HandleStorageMemo<Buffer>::Scope scope{memo, &layout};
        CHECK(memo.Get(&layout, 4, 0, resolve).address == 0x1000);
        CHECK(memo.Get(&layout, 4, 0, resolve).address == 0x1000);
        CHECK(memo.Get(&layout, 0, 0, resolve).address == 0x1001);
        CHECK(memo.Get(&layout, 4, 1, resolve).address == 0x1002);
        CHECK(memo.Get(&layout, 4, 0, resolve).address == 0x1000);
        CHECK(calls == 3);
    }
    const HandleStorageMemo<Buffer>::Scope next{memo, &layout};
    CHECK(memo.Get(&layout, 4, 0, resolve).address == 0x1003);
}

TEST_CASE("NVN handle storage memo: outside its draw and for another layout nothing is kept",
          "[nvn]") {
    HandleStorageMemo<Buffer> memo;
    const int layouts[2]{};
    u64 calls = 0;
    const auto resolve = [&] { return Buffer{calls++, 64}; };
    CHECK(memo.Get(&layouts[0], 0, 0, resolve).address == 0);
    CHECK(memo.Get(&layouts[0], 0, 0, resolve).address == 1);
    {
        const HandleStorageMemo<Buffer>::Scope scope{memo, &layouts[0]};
        CHECK(memo.Get(&layouts[0], 0, 0, resolve).address == 2);
        CHECK(memo.Get(&layouts[1], 0, 0, resolve).address == 3);
        CHECK(memo.Get(&layouts[1], 0, 0, resolve).address == 4);
        CHECK(memo.Get(&layouts[0], 0, 0, resolve).address == 2);
    }
    CHECK(memo.Get(&layouts[0], 0, 0, resolve).address == 5);
}

TEST_CASE("NVN handle storage memo: more tables than it holds still resolve", "[nvn]") {
    HandleStorageMemo<Buffer, 2> memo;
    const int layout{};
    const HandleStorageMemo<Buffer, 2>::Scope scope{memo, &layout};
    u32 calls = 0;
    for (u32 round = 0; round < 2; ++round) {
        for (u32 index = 0; index < 4; ++index) {
            CHECK(memo.Get(&layout, 0, index, [&] {
                          ++calls;
                          return Buffer{u64{index} * 256, 64};
                      }).address == u64{index} * 256);
        }
    }
    CHECK(calls == 6);
}

TEST_CASE("NVN draw plan: appended entries hold every field given", "[nvn]") {
    Pool pool;
    DrawPlan plan;
    plan.UseRange(&pool, 0x40, 0x80, false, 7, true, false, true);
    plan.UseRange(&pool, 0x100, 0x200, true, DrawPlan::RangeUse::NO_INFO, false, true, false);
    REQUIRE(plan.ranges.size() == 2);
    CHECK(plan.ranges[0].pool == &pool);
    CHECK(plan.ranges[0].offset == 0x40);
    CHECK(plan.ranges[0].size == 0x80);
    CHECK(plan.ranges[0].info_index == 7);
    CHECK_FALSE(plan.ranges[0].write);
    CHECK(plan.ranges[0].shadowable);
    CHECK_FALSE(plan.ranges[0].redirected);
    CHECK_FALSE(plan.ranges[0].creates_mirror);
    CHECK(plan.ranges[0].direct_imported);
    CHECK(plan.ranges[0].shadow_index == 0xFF);
    CHECK(plan.ranges[1].write);
    CHECK(plan.ranges[1].creates_mirror);
    CHECK_FALSE(plan.ranges[1].shadowable);
    CHECK_FALSE(plan.ranges[1].direct_imported);
    CHECK(plan.ranges[1].info_index == DrawPlan::RangeUse::NO_INFO);
    REQUIRE(plan.WriteSpan().size() == 1);
    CHECK(plan.WriteSpan().front().offset == 0x100);

    const auto image = std::make_shared<Storage>();
    const u32 use = plan.UseImage(image, VK_IMAGE_LAYOUT_GENERAL, false, true, true, true,
                                  VK_FORMAT_R8_UNORM);
    REQUIRE(plan.images.size() == 1);
    CHECK(plan.images[use].storage == image.get());
    CHECK(plan.images[use].layout == VK_IMAGE_LAYOUT_GENERAL);
    CHECK(plan.images[use].write);
    CHECK(plan.images[use].write_only);
    CHECK(plan.images[use].is_storage_image);
    CHECK_FALSE(plan.images[use].sample_only);
    CHECK_FALSE(plan.images[use].skip);
    CHECK(plan.images[use].view_format == VK_FORMAT_R8_UNORM);
    CHECK(plan.UseImage(image, VK_IMAGE_LAYOUT_GENERAL) == use);

    Vulkan::Nvn::ViewKey key{};
    key.base_level = 3;
    plan.BindImage(5, use, nullptr, key, VK_IMAGE_VIEW_TYPE_3D, true, false);
    REQUIRE(plan.bindings.size() == 1);
    CHECK(plan.bindings[0].index == 5);
    CHECK(plan.bindings[0].use_index == use);
    CHECK(plan.bindings[0].key == key);
    CHECK(plan.bindings[0].dummy_type == VK_IMAGE_VIEW_TYPE_3D);
    CHECK(plan.bindings[0].is_image);
    CHECK_FALSE(plan.bindings[0].scratch);

    std::vector<VkDescriptorBufferInfo> infos;
    AppendBufferInfo(infos, VK_NULL_HANDLE, 256, 512);
    REQUIRE(infos.size() == 1);
    CHECK(infos[0].offset == 256);
    CHECK(infos[0].range == 512);
}
