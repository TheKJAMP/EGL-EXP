// SPDX-FileCopyrightText: Copyright 2026 Vortex727 (FUKKO)
// SPDX-License-Identifier: GPL-3.0-or-later


#include <algorithm>
#include <bit>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "common/common_types.h"
#include "video_core/renderer_vulkan/nvn/nvn_impl.h"
#include "video_core/renderer_vulkan/nvn/nvn_texture_layout.h"
#include "video_core/renderer_vulkan/nvn/nvn_untile_gpu.h"
#include "video_core/renderer_vulkan/nvn/nvn_untile_staging.h"
#include "video_core/renderer_vulkan/nvn/nvn_upload.h"
#include "video_core/textures/decoders.h"
#include "video_core/vulkan_common/vulkan_device.h"
#include "video_core/vulkan_common/vulkan_instance.h"
#include "video_core/vulkan_common/vulkan_library.h"
#include "video_core/vulkan_common/vulkan_memory_allocator.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"
#include "video_core/vulkan_common/vma.h"
#include "tests/nvn/vulkan_fixture.h"

namespace {

namespace Nvn = Vulkan::Nvn;
using Nvn::UntileGpu;
using NvnTest::HeadlessVulkan;
using NvnTest::MakeHeadlessVulkan;

struct Shape {
    const char* name;
    Nvn::TexTarget target;
    s32 format;
    u32 width;
    u32 height;
    u32 depth;
    u32 levels;
    u64 truncate{0};
};

Nvn::Storage MakeStorage(const Shape& shape) {
    Nvn::Storage s;
    s.desc = {.target = static_cast<s32>(shape.target),
              .format = shape.format,
              .flags = 0,
              .samples = 0,
              .width = shape.width,
              .height = shape.height,
              .depth = shape.depth,
              .levels = shape.levels,
              .stride = 0,
              .pkg_block_h = 0};
    s.layout = Nvn::ComputeTextureLayout(s.desc);
    s.host.needs_transcode = false;
    const bool is_3d = shape.target == Nvn::TexTarget::Dim3D;
    s.type = is_3d ? VK_IMAGE_TYPE_3D : VK_IMAGE_TYPE_2D;
    s.extent = {shape.width, shape.height, is_3d ? shape.depth : 1u};
    s.levels = shape.levels;
    s.layers = shape.target == Nvn::TexTarget::Dim2DArray ? (std::max)(s.layout.layers, 1u) : 1u;
    return s;
}

constexpr s32 FORMAT_R8 = 0x01;
constexpr s32 FORMAT_RG8 = 0x05;
constexpr s32 FORMAT_RGB8 = 0x19;
constexpr s32 FORMAT_RGBA8 = 0x25;
constexpr s32 FORMAT_RGB16 = 0x1D;
constexpr s32 FORMAT_RGBA16 = 0x16;
constexpr s32 FORMAT_RGB32 = 0x22;
constexpr s32 FORMAT_RGBA32 = 0x2E;
constexpr s32 FORMAT_BC1 = 0x42;
constexpr s32 FORMAT_BC3 = 0x44;

using Nvn::TexTarget;

const std::vector<Shape>& Shapes() {
    static const std::vector<Shape> shapes{
        {"2D R8 odd width, 3 levels", TexTarget::Dim2D, FORMAT_R8, 77, 45, 1, 3},
        {"2D RG8, 2 levels", TexTarget::Dim2D, FORMAT_RG8, 130, 66, 1, 2},
        {"2D RGBA8 full mip chain", TexTarget::Dim2D, FORMAT_RGBA8, 256, 256, 1, 9},
        {"2D RGBA8 tall", TexTarget::Dim2D, FORMAT_RGBA8, 40, 600, 1, 1},
        {"2D array RGBA16, 5 layers, 3 levels", TexTarget::Dim2DArray, FORMAT_RGBA16, 100, 60, 5,
         3},
        {"3D RGBA8, 3 levels", TexTarget::Dim3D, FORMAT_RGBA8, 40, 24, 18, 3},
        {"3D R8 odd sides", TexTarget::Dim3D, FORMAT_R8, 33, 17, 9, 1},
        {"3D RGBA32", TexTarget::Dim3D, FORMAT_RGBA32, 16, 16, 8, 2},
        {"2D BC1, 4 levels", TexTarget::Dim2D, FORMAT_BC1, 200, 120, 1, 4},
        {"2D array BC3, 3 layers, 5 levels", TexTarget::Dim2DArray, FORMAT_BC3, 64, 64, 3, 5},
        {"2D RGB32 (8-byte elements)", TexTarget::Dim2D, FORMAT_RGB32, 30, 20, 1, 1},
        {"2D RGB32 (4-byte elements)", TexTarget::Dim2D, FORMAT_RGB32, 31, 7, 1, 1},
        {"2D RGB16 (2-byte elements)", TexTarget::Dim2D, FORMAT_RGB16, 21, 13, 1, 1},
        {"2D RGB8 (1-byte elements)", TexTarget::Dim2D, FORMAT_RGB8, 15, 15, 1, 1},
        {"2D RGBA8, storage short of its last GOBs", TexTarget::Dim2D, FORMAT_RGBA8, 96, 72, 1, 1,
         1000},
    };
    return shapes;
}

}

TEST_CASE("NVN untile and BC scratch waits only on wrap", "[nvn][untile-staging]") {
    using Nvn::PlanUntileSlice;
    constexpr u64 bytes = 8 * 1024 * 1024;
    CHECK(PlanUntileSlice(31, bytes, 512, 256).offset == 256);
    CHECK_FALSE(PlanUntileSlice(bytes - 256, bytes, 256, 256).reuse);
    CHECK(PlanUntileSlice(bytes - 255, bytes, 16, 256).reuse);
    CHECK(PlanUntileSlice(bytes, bytes, 16, 256).offset == 0);
    u64 used = 0;
    u64 barriers = 0;
    for (size_t i = 0; i < 1024; ++i) {
        constexpr u64 size = 64 * 1024;
        const auto slice = PlanUntileSlice(used, bytes, size, 256);
        REQUIRE((slice.offset >= used || (slice.reuse && slice.offset == 0)));
        used = slice.offset + size;
        REQUIRE(used <= bytes);
        barriers += slice.reuse;
    }
    CHECK(barriers == 7);
}

TEST_CASE("NVN untile bounds large allocations per flight", "[nvn][untile-staging]") {
    constexpr u64 MiB = u64{1} << 20;
    Nvn::UntileFlightBudget flight;
    CHECK_FALSE(flight.Reserve(97 * MiB, 64 * MiB));
    CHECK_FALSE(flight.Reserve(64 * MiB, 97 * MiB));
    REQUIRE(flight.Reserve(70 * MiB, 0));
    CHECK_FALSE(flight.Reserve(60 * MiB, 60 * MiB));
    REQUIRE(flight.Reserve(0, 85 * MiB));
    CHECK(flight.Reserve(0, 85 * MiB));
    CHECK(flight.Reserve(0, 60 * MiB));
    CHECK_FALSE(flight.Reserve(0, 86 * MiB));
    CHECK(flight.Reserve(32 * MiB, 32 * MiB));
    Nvn::UntileFlightBudget next;
    CHECK(next.Reserve(96 * MiB, 96 * MiB));
}

TEST_CASE("NVN sparse bursts hold staging up to a fixed budget per flight", "[nvn][untile-staging]") {
    constexpr u64 TilePage = u64{64} << 10;
    constexpr u64 MiB = u64{1} << 20;
    Nvn::SparseStagingBudget flight;
    CHECK(flight.Hold(677 * TilePage));
    CHECK(flight.Hold(677 * TilePage));
    CHECK_FALSE(flight.Hold(64 * MiB));
    CHECK(flight.held == 2 * 677 * TilePage);
    CHECK(flight.Hold(Nvn::SparseStagingBudget::Limit - flight.held));
    CHECK_FALSE(flight.Hold(1));
    Nvn::SparseStagingBudget next;
    CHECK_FALSE(next.Hold(Nvn::SparseStagingBudget::Limit + 1));
    CHECK_FALSE(next.Hold(~u64{0}));
    CHECK(next.held == 0);
}

TEST_CASE("NVN large staging cache reuses the closest buffer within its limit",
          "[nvn][untile-staging]") {
    constexpr u64 MiB = u64{1} << 20;
    using Cache = Nvn::LargeStagingCache<std::unique_ptr<int>>;
    Cache cache;
    std::vector<std::unique_ptr<int>> evicted;
    cache.Put(std::make_unique<int>(1), 128 * MiB, evicted);
    cache.Put(std::make_unique<int>(2), 24 * MiB, evicted);
    cache.Put(std::make_unique<int>(3), 16 * MiB, evicted);
    CHECK(evicted.empty());
    CHECK(cache.Held() == 168 * MiB);
    CHECK(*cache.Take(16 * MiB) == 3);
    CHECK(*cache.Take(16 * MiB) == 2);
    CHECK_FALSE(cache.Take(16 * MiB));
    CHECK(cache.Held() == 128 * MiB);
    cache.Put(std::make_unique<int>(4), 128 * MiB, evicted);
    CHECK(evicted.empty());
    cache.Put(std::make_unique<int>(5), 16 * MiB, evicted);
    REQUIRE(evicted.size() == 1);
    CHECK(*evicted.front() == 1);
    CHECK(cache.Held() == 144 * MiB);
    cache.Put(std::make_unique<int>(6), Cache::MaxBuffer + 1, evicted);
    CHECK(evicted.size() == 2);
    CHECK(cache.Held() == 144 * MiB);
    cache.Clear();
    CHECK(cache.Held() == 0);
    CHECK_FALSE(cache.Take(16 * MiB));
}

TEST_CASE("NVN untile checks every guest page including partial edges", "[nvn][untile-staging]") {
    constexpr u64 start = 4095;
    constexpr u64 length = 4098;
    for (u64 missing : {0, 1, 2, 3}) {
        CAPTURE(missing);
        const auto mapped = [missing](u64 address) { return address / 4096 != missing; };
        CHECK(Nvn::UntileRangeMapped(start, length, mapped) == (missing == 3));
    }
    CHECK_FALSE(Nvn::UntileRangeMapped(11, 41, [](u64 address) { return address < 51; }));
}

TEST_CASE("NVN untile gathers mip bytes once and pads the final GOB", "[nvn][untile-staging]") {
    constexpr size_t size = 835;
    Nvn::UntileGuestSpan span{size};
    REQUIRE(span.Include(0, 512, 64));
    REQUIRE(span.Include(512, 512, 64));
    CHECK_FALSE(span.Include(513, 512, 64));
    CHECK_FALSE(span.Include(512, ~u64{0}, 64));
    REQUIRE(span.bytes == 1024);
    std::vector<u8> staging(span.bytes + 2, 0xCD);
    const std::span<u8> target{staging.data() + 1, static_cast<size_t>(span.bytes)};
    size_t calls = 0;
    REQUIRE(Nvn::GatherUntileInput(target, size, [&](u8* out, size_t count) {
        ++calls;
        std::memset(out, 0x53, count);
        return count == size;
    }));
    CHECK(calls == 1);
    CHECK(staging.front() == 0xCD);
    CHECK(staging.back() == 0xCD);
    CHECK(std::ranges::all_of(target.first(size), [](u8 b) { return b == 0x53; }));
    CHECK(std::ranges::all_of(target.subspan(size), [](u8 b) { return b == 0; }));
    CHECK_FALSE(Nvn::GatherUntileInput(target, size, [](u8*, size_t) { return false; }));
}

TEST_CASE("NVN staging copies unaligned inputs, whole slices and tails", "[nvn]") {
    constexpr size_t mib = 1 << 20;
    std::vector<u8> source(7 * mib + 41);
    for (size_t i = 0; i < source.size(); ++i) {
        source[i] = static_cast<u8>((i * 37) ^ (i >> 20));
    }
    for (const size_t size : {size_t{0}, size_t{17}, 4 * mib - 1, 4 * mib, 7 * mib + 31}) {
        CAPTURE(size);
        std::vector<u8> staging(size + 2, 0xCD);
        Nvn::CopyUploadBytes(staging.data() + 1, source.data() + 3, size);
        CHECK(staging.front() == 0xCD);
        CHECK(staging.back() == 0xCD);
        CHECK(std::equal(staging.begin() + 1, staging.end() - 1, source.begin() + 3));
    }
}

TEST_CASE("NVN untile GPU: sizes and element choice follow the CPU untile", "[nvn]") {
    for (const Shape& shape : Shapes()) {
        INFO(shape.name);
        const Nvn::Storage s = MakeStorage(shape);
        const Nvn::UploadPlan plan = Nvn::PlanStorageUpload(s, s.layout.size);
        REQUIRE(plan.unsupported == nullptr);
        REQUIRE(!plan.linear);
        REQUIRE(plan.decode == Nvn::UploadPlan::Decode::None);
        const Nvn::BlockInfo block = Nvn::FormatBlockInfo(shape.format);
        for (const Nvn::UploadPiece& piece : plan.pieces) {
            const UntileGpu::Piece gpu{
                .columns = piece.cols,
                .rows = piece.rows,
                .slices = piece.slices,
                .bytes_per_block = block.bytes,
                .tile_height = piece.tile_h,
                .tile_depth = piece.tile_d,
            };
            REQUIRE(UntileGpu::Fits(gpu));
            CHECK(UntileGpu::InputSize(gpu) ==
                  Tegra::Texture::CalculateSize(true, block.bytes, piece.cols, piece.rows,
                                                piece.slices, piece.tile_h, piece.tile_d));
            CHECK(UntileGpu::OutputSize(gpu) == piece.staging_size);
            const UntileGpu::Params params = UntileGpu::MakeParams(gpu);
            const u32 row_bytes = piece.cols * block.bytes;
            CHECK(params.element_log2 ==
                  (std::min)(4u, static_cast<u32>(std::countr_zero(row_bytes))));
            CHECK((params.elements_x << params.element_log2) == row_bytes);
        }
    }
    const UntileGpu::Piece too_big{.columns = 65536, .rows = 65536, .slices = 1,
                                   .bytes_per_block = 16};
    CHECK(!UntileGpu::Fits(too_big));
    const UntileGpu::Piece empty{.columns = 0, .rows = 1, .slices = 1, .bytes_per_block = 4};
    CHECK(!UntileGpu::Fits(empty));
}

TEST_CASE("NVN untile GPU: the shader's linear bytes equal the CPU untile's", "[nvn]") {
    using namespace Vulkan;
    auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    const Device& device = *vulkan->device;
    if (!UntileGpu::Supported(device)) {
        SKIP("the device cannot run the GPU untile");
    }

    struct Case {
        const Shape* shape;
        u64 guest_size;
        Nvn::UploadPlan plan;
        std::vector<UntileGpu::Piece> pieces;
        std::vector<u8> expected;
        u64 input_base;
        u64 output_base;
        std::vector<u64> gpu_offsets;
    };
    const u64 alignment = (std::max)(std::max<u64>(device.GetStorageBufferAlignment(), 16), u64{64});
    const auto align = [alignment](u64 value) {
        return (value + alignment - 1) / alignment * alignment;
    };
    std::mt19937 random(4321);
    std::vector<Case> cases;
    std::vector<u8> input_bytes;
    u64 output_size = 0;
    for (const Shape& shape : Shapes()) {
        const Nvn::Storage s = MakeStorage(shape);
        Case c{.shape = &shape};
        REQUIRE(s.layout.size > shape.truncate);
        c.guest_size = s.layout.size - shape.truncate;
        c.plan = Nvn::PlanStorageUpload(s, c.guest_size);
        REQUIRE(c.plan.unsupported == nullptr);
        REQUIRE(!c.plan.pieces.empty());
        std::vector<u8> guest(static_cast<size_t>(c.guest_size));
        for (u8& byte : guest) {
            byte = static_cast<u8>(random());
        }
        c.expected.resize(static_cast<size_t>(c.plan.staging_size));
        Nvn::FillStorageUpload(s, c.plan, guest.data(), guest.size(), c.expected.data());

        c.input_base = (input_bytes.size() + 4095) / 4096 * 4096;
        c.output_base = (output_size + 4095) / 4096 * 4096;
        const Nvn::BlockInfo block = Nvn::FormatBlockInfo(shape.format);
        u64 input_end = c.input_base + guest.size();
        u64 gpu_end = c.output_base;
        for (const Nvn::UploadPiece& piece : c.plan.pieces) {
            gpu_end = align(gpu_end);
            c.gpu_offsets.push_back(gpu_end);
            UntileGpu::Piece gpu{
                .input_offset = c.input_base + piece.guest_offset,
                .output_offset = gpu_end,
                .columns = piece.cols,
                .rows = piece.rows,
                .slices = piece.slices,
                .bytes_per_block = block.bytes,
                .tile_height = piece.tile_h,
                .tile_depth = piece.tile_d,
            };
            input_end = (std::max)(input_end, gpu.input_offset + UntileGpu::InputSize(gpu));
            gpu_end += piece.staging_size;
            c.pieces.push_back(gpu);
        }
        input_bytes.resize(static_cast<size_t>(input_end), 0);
        std::memcpy(input_bytes.data() + c.input_base, guest.data(), guest.size());
        output_size = (gpu_end + 3) & ~u64{3};
        cases.push_back(std::move(c));
    }

    VmaAllocator vma = device.CreateThreadSafeAllocator();
    {
        MemoryAllocator allocator(device, vma);
        const UntileGpu untile(device);
        for (const Case& c : cases) {
            for (const UntileGpu::Piece& piece : c.pieces) {
                REQUIRE(piece.input_offset % untile.OffsetAlignment() == 0);
                REQUIRE(piece.output_offset % untile.OffsetAlignment() == 0);
            }
        }
        const auto make_buffer = [&](u64 size, MemoryUsage usage) {
            return allocator.CreateBuffer(
                VkBufferCreateInfo{
                    .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                    .pNext = nullptr,
                    .flags = 0,
                    .size = size,
                    .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                    .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
                    .queueFamilyIndexCount = 0,
                    .pQueueFamilyIndices = nullptr,
                },
                usage);
        };
        vk::Buffer input = make_buffer(input_bytes.size(), MemoryUsage::Upload);
        std::memcpy(input.Mapped().data(), input_bytes.data(), input_bytes.size());
        input.Flush();
        vk::Buffer output = make_buffer(output_size, MemoryUsage::Download);
        std::memset(output.Mapped().data(), 0xA5, static_cast<size_t>(output_size));
        output.Flush();

        const vk::Device& logical = device.GetLogical();
        vk::CommandPool pool = logical.CreateCommandPool({
            .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .queueFamilyIndex = device.GetGraphicsFamily(),
        });
        vk::CommandBuffers buffers = pool.Allocate(1);
        const VkCommandBuffer raw = buffers[0];
        const vk::CommandBuffer cmd{raw, device.GetDispatchLoader()};
        cmd.Begin({
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            .pNext = nullptr,
            .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
            .pInheritanceInfo = nullptr,
        });
        for (const Case& c : cases) {
            untile.Record(cmd, *input, *output, c.pieces);
        }
        const VkMemoryBarrier to_host{
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
        };
        cmd.PipelineBarrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0,
                            to_host, {}, {});
        cmd.End();
        vk::Fence fence = logical.CreateFence({
            .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
        });
        const VkSubmitInfo submit{
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .pNext = nullptr,
            .waitSemaphoreCount = 0,
            .pWaitSemaphores = nullptr,
            .pWaitDstStageMask = nullptr,
            .commandBufferCount = 1,
            .pCommandBuffers = &raw,
            .signalSemaphoreCount = 0,
            .pSignalSemaphores = nullptr,
        };
        REQUIRE(device.GetGraphicsQueue().Submit(submit, *fence) == VK_SUCCESS);
        REQUIRE(fence.Wait() == VK_SUCCESS);
        output.Invalidate();

        const u8* const actual = output.Mapped().data();
        for (const Case& c : cases) {
            INFO(c.shape->name);
            size_t wrong = 0;
            for (size_t p = 0; p < c.plan.pieces.size(); ++p) {
                const Nvn::UploadPiece& piece = c.plan.pieces[p];
                const u8* got = actual + c.gpu_offsets[p];
                const u8* want = c.expected.data() + piece.staging_offset;
                for (u64 i = 0; i < piece.staging_size; ++i) {
                    if (got[i] != want[i]) {
                        if (wrong < 4) {
                            WARN(c.shape->name << ": level " << piece.level << " layer "
                                               << piece.layer << " byte " << i << ": gpu "
                                               << int(got[i]) << " cpu " << int(want[i]));
                        }
                        ++wrong;
                    }
                }
            }
            CHECK(wrong == 0);
        }
    }
    vmaDestroyAllocator(vma);
}
