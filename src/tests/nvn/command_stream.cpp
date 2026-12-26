// SPDX-FileCopyrightText: Copyright 2026 Eglantine Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "video_core/renderer_vulkan/nvn/nvn_command_stream.h"

namespace {

using Vulkan::Nvn::CommandStream;
namespace vk = Vulkan::vk;

struct Order {
    std::atomic<u32> seen{};
    std::atomic<bool> mismatch{};

    static void Check(VkCommandBuffer cmd, u32 value) {
        auto& order = *reinterpret_cast<Order*>(cmd);
        if (order.seen.fetch_add(1) != value) {
            order.mismatch = true;
        }
    }
    static void VKAPI_CALL Draw(VkCommandBuffer cmd, u32 value, u32, u32, u32) {
        Check(cmd, value);
    }
    static void VKAPI_CALL Copy(VkCommandBuffer cmd, VkBuffer, VkBuffer, u32 count,
                                const VkBufferCopy* regions) {
        Check(cmd, static_cast<u32>(regions[count - 1].dstOffset));
    }
    static void VKAPI_CALL Push(VkCommandBuffer cmd, VkDescriptorUpdateTemplate, VkPipelineLayout,
                                u32, const void* data) {
        u32 value;
        std::memcpy(&value, data, sizeof(value));
        Check(cmd, value);
    }
    static void VKAPI_CALL Write(VkCommandBuffer cmd, VkPipelineBindPoint, VkPipelineLayout, u32,
                                 u32, const VkWriteDescriptorSet* writes) {
        Check(cmd, static_cast<u32>(writes[0].pBufferInfo->offset));
    }
    static void VKAPI_CALL Clear(VkCommandBuffer cmd, u32 count,
                                 const VkClearAttachment* attachments, u32 rect_count,
                                 const VkClearRect* rects) {
        Check(cmd, attachments[count - 1].colorAttachment);
        Check(cmd, rects[rect_count - 1].baseArrayLayer);
    }
    static void VKAPI_CALL Barrier(VkCommandBuffer cmd, const VkDependencyInfo* deps) {
        Check(cmd, deps->pImageMemoryBarriers[0].subresourceRange.layerCount);
    }
};

TEST_CASE("NVN command stream packs mixed template sections before returning", "[nvn][nvn-encode]") {
    struct Payload {
        VkDescriptorBufferInfo buffer;
        VkDescriptorImageInfo image;
        VkBufferView view;
        static void VKAPI_CALL Push(VkCommandBuffer cmd, VkDescriptorUpdateTemplate,
                                    VkPipelineLayout, u32, const void* data) {
            std::memcpy(reinterpret_cast<Payload*>(cmd), data, sizeof(Payload));
        }
    };
    Payload result{};
    const auto raw = reinterpret_cast<VkCommandBuffer>(&result);
    vk::DeviceDispatch direct{};
    direct.vkCmdPushDescriptorSetWithTemplateKHR = Payload::Push;
    VkDescriptorBufferInfo buffer{.offset = 321, .range = 16};
    VkDescriptorImageInfo image{.imageLayout = VK_IMAGE_LAYOUT_GENERAL};
    VkBufferView view = reinterpret_cast<VkBufferView>(&result);
    REQUIRE_FALSE(CommandStream::QueueTemplate(direct, raw, {}, {}, {&buffer, 1}, {}, {}));
    CommandStream stream{direct};
    REQUIRE_FALSE(CommandStream::QueueTemplate(direct, raw, {}, {}, {}, {}, {}));
    REQUIRE_FALSE(CommandStream::QueueTemplate(CommandStream::Dispatch(direct), raw, {}, {},
                                               {&buffer, 1}, {}, {}));
    REQUIRE(CommandStream::QueueTemplate(direct, raw, {}, {}, {&buffer, 1}, {&image, 1}, {&view, 1}));
    buffer = {};
    image = {};
    view = {};
    CommandStream::Drain();
    CHECK(result.buffer.offset == 321);
    CHECK(result.image.imageLayout == VK_IMAGE_LAYOUT_GENERAL);
    CHECK(result.view != VK_NULL_HANDLE);
}

TEST_CASE("NVN command stream owns payloads and drains before direct calls", "[nvn][nvn-encode]") {
    Order order;
    const auto raw = reinterpret_cast<VkCommandBuffer>(&order);
    vk::DeviceDispatch direct{};
    direct.vkCmdDraw = Order::Draw;
    direct.vkCmdCopyBuffer = Order::Copy;
    direct.vkCmdPushDescriptorSetWithTemplateKHR = Order::Push;
    direct.vkCmdPushDescriptorSetKHR = Order::Write;
    direct.vkCmdClearAttachments = Order::Clear;
    direct.vkCmdPipelineBarrier2 = Order::Barrier;
    REQUIRE(&CommandStream::Dispatch(direct) == &direct);
    u32 next = 0;
    {
        CommandStream stream{direct};
        const auto& dld = CommandStream::Dispatch(direct);
        REQUIRE(&dld != &direct);
        const vk::CommandBuffer cmd{raw, dld};
        CHECK_FALSE(dld.vkCmdDispatch);
        for (u32 i = 0; i < 4096; ++i) {
            cmd.Draw(next++, 1, 0, 0);
            std::array<VkBufferCopy, 2> regions{};
            regions.back().dstOffset = next++;
            dld.vkCmdCopyBuffer(raw, {}, {}, 2, regions.data());
            regions = {};

            u32 value = next++;
            CommandStream::PushTemplate(cmd, {}, {}, 0, std::as_bytes(std::span{&value, 1}));
            value = 0;

            VkDescriptorBufferInfo info{.offset = next++, .range = 16};
            const VkWriteDescriptorSet write{
                .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                .descriptorCount = 1,
                .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                .pBufferInfo = &info,
            };
            dld.vkCmdPushDescriptorSetKHR(raw, VK_PIPELINE_BIND_POINT_GRAPHICS, {}, 0, 1, &write);
            info = {};

            VkClearAttachment clear{.colorAttachment = next++};
            std::array<VkClearRect, 2> rects{};
            rects.back().baseArrayLayer = next++;
            dld.vkCmdClearAttachments(raw, 1, &clear, 2, rects.data());
            clear = {};
            rects = {};

            VkImageMemoryBarrier2 image{.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
            image.subresourceRange.layerCount = next++;
            const VkDependencyInfo deps{.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                                        .imageMemoryBarrierCount = 1,
                                        .pImageMemoryBarriers = &image};
            if (i % 317 == 0) {
                image.pNext = &order;
            }
            dld.vkCmdPipelineBarrier2(raw, &deps);
            if (image.pNext) {
                REQUIRE(order.seen.load() == next);
            }
            image = {};
        }

        const u32 value = next++;
        cmd.PushDescriptorSetWithTemplateKHR({}, {}, 0, &value);
        REQUIRE(order.seen.load() == next);
        cmd.Draw(next++, 1, 0, 0);
    }
    CHECK(order.seen.load() == next);
    CHECK_FALSE(order.mismatch.load());
    CHECK(&CommandStream::Dispatch(direct) == &direct);
}

TEST_CASE("NVN command stream splits long buffer copies without losing or reordering regions",
          "[nvn][nvn-encode]") {
    struct Regions {
        std::vector<u64> seen;
        std::thread::id thread;
        bool other_thread{};
        static void VKAPI_CALL Copy(VkCommandBuffer cmd, VkBuffer, VkBuffer, u32 count,
                                    const VkBufferCopy* regions) {
            auto& self = *reinterpret_cast<Regions*>(cmd);
            self.other_thread |= std::this_thread::get_id() != self.thread;
            for (u32 i = 0; i < count; ++i) {
                self.seen.push_back(regions[i].srcOffset);
            }
        }
    };
    for (const u32 count : {1u, 340u, 341u, 342u, 512u, 682u, 683u, 4096u}) {
        INFO("regions " << count);
        Regions result{.thread = std::this_thread::get_id()};
        const auto raw = reinterpret_cast<VkCommandBuffer>(&result);
        vk::DeviceDispatch direct{};
        direct.vkCmdCopyBuffer = Regions::Copy;
        CommandStream stream{direct};
        std::vector<VkBufferCopy> regions(count);
        for (u32 i = 0; i < count; ++i) {
            regions[i] = {.srcOffset = i + 1, .dstOffset = i, .size = 1};
        }
        CommandStream::Dispatch(direct).vkCmdCopyBuffer(raw, {}, {}, count, regions.data());
        std::ranges::fill(regions, VkBufferCopy{});
        CommandStream::Kick();
        CommandStream::Drain();
        REQUIRE(result.seen.size() == count);
        for (u32 i = 0; i < count; ++i) {
            REQUIRE(result.seen[i] == i + 1);
        }
        CHECK(result.other_thread);
    }
}

TEST_CASE("NVN command stream runs deferred calls in recording order", "[nvn][nvn-encode]") {
    Order order;
    const auto raw = reinterpret_cast<VkCommandBuffer>(&order);
    const auto step = [](void* target, void* value) {
        Order::Check(static_cast<VkCommandBuffer>(target),
                     static_cast<u32>(reinterpret_cast<uintptr_t>(value)));
    };
    const auto defer = [&](u32 value) {
        CommandStream::Defer(step, raw, reinterpret_cast<void*>(static_cast<uintptr_t>(value)));
    };
    vk::DeviceDispatch direct{};
    direct.vkCmdDraw = Order::Draw;
    u32 next = 0;
    CHECK_FALSE(CommandStream::Active());
    defer(next++);
    CHECK(order.seen.load() == next);
    CommandStream::Kick();
    {
        CommandStream stream{direct};
        REQUIRE(CommandStream::Active());
        const vk::CommandBuffer cmd{raw, CommandStream::Dispatch(direct)};
        for (u32 i = 0; i < 4096; ++i) {
            cmd.Draw(next++, 1, 0, 0);
            defer(next++);
            if (i % 7 == 0) {
                CommandStream::Kick();
                CommandStream::Kick();
            }
        }
        CommandStream::Kick();
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds{20};
        while (order.seen.load() != next && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::yield();
        }
        CHECK(order.seen.load() == next);
        defer(next++);
    }
    CHECK(order.seen.load() == next);
    CHECK_FALSE(order.mismatch.load());
}

TEST_CASE("NVN command stream runs a kicked call on the encoder thread", "[nvn][nvn-encode]") {
    struct Ran {
        std::atomic<bool> done{};
        std::thread::id thread;
    } ran;
    const vk::DeviceDispatch direct{};
    CommandStream stream{direct};
    CommandStream::Defer(
        [](void* target, void*) {
            auto& out = *static_cast<Ran*>(target);
            out.thread = std::this_thread::get_id();
            out.done = true;
        },
        &ran, nullptr);
    CommandStream::Kick();
    CommandStream::Drain();
    REQUIRE(ran.done.load());
    CHECK(ran.thread != std::this_thread::get_id());
}

}
