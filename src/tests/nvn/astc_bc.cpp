// SPDX-FileCopyrightText: Copyright 2026 Vortex727 (FUKKO)
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later


#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <future>
#include <iterator>
#include <string>
#include <memory>
#include <random>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <fmt/format.h>

#include "common/common_types.h"
#include "common/scope_exit.h"
#include "video_core/renderer_vulkan/nvn/nvn_astc_gpu.h"
#include "video_core/renderer_vulkan/nvn/nvn_bc_encode.h"
#include "video_core/renderer_vulkan/nvn/nvn_format.h"
#include "video_core/renderer_vulkan/nvn/nvn_texture_layout.h"
#include "video_core/texture_cache/decode_bc.h"
#include "video_core/texture_cache/types.h"
#include "video_core/textures/astc.h"
#include "video_core/textures/decoders.h"
#include "video_core/textures/workers.h"
#include "video_core/vulkan_common/vulkan_device.h"
#include "video_core/vulkan_common/vulkan_instance.h"
#include "video_core/vulkan_common/vulkan_library.h"
#include "video_core/vulkan_common/vulkan_memory_allocator.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"
#include "video_core/vulkan_common/vma.h"
#include "tests/nvn/vulkan_fixture.h"

namespace {

using namespace Vulkan::Nvn;
using NvnTest::HeadlessVulkan;
using NvnTest::MakeHeadlessVulkan;
using VideoCore::Surface::PixelFormat;

TEST_CASE("NVN batched ASTC decode matches row workers across slices", "[nvn][astc]") {
    constexpr u32 width = 129;
    constexpr u32 height = 65;
    constexpr u32 depth = 2;
    std::vector<u8> blocks(17 * 9 * depth * 16, 0xff);
    for (size_t i = 0; i < blocks.size(); i += 16) {
        blocks[i] = 0xfc;
        blocks[i + 1] = 0xfd;
        blocks[i + 9] = static_cast<u8>(i / 16);
    }
    std::vector<u8> expected(width * height * depth * 4);
    std::vector<u8> decoded(expected.size());
    for (bool srgb : {false, true}) {
        std::ranges::fill(decoded, 0);
        Tegra::Texture::ASTC::Decompress(blocks, width, height, depth, 8, 8, expected, srgb);
        Tegra::Texture::ASTC::Decompress(blocks, width, height, depth, 8, 8, decoded, srgb, false);
        CHECK(decoded == expected);
        CHECK(decoded.front() != decoded[width * height * 4]);
        CHECK(decoded.back() == 0xff);
    }
}

TEST_CASE("NVN small ASTC decodes do not wait for the shared workers", "[nvn][astc]") {
    std::promise<void> release;
    const std::shared_future<void> released = release.get_future().share();
    auto& workers = Tegra::Texture::GetThreadWorkers();
    workers.QueueWork([released] { released.wait(); });
    auto decode = std::async(std::launch::async, [] {
        bool complete = true;
        for (const u32 size : {33U, 48U, 57U, 64U}) {
            for (const u32 block : {4U, 5U, 8U, 12U}) {
                const u32 blocks_wide = (size + block - 1) / block;
                std::vector<u8> blocks(blocks_wide * blocks_wide * 16, 0xff);
                for (size_t i = 0; i < blocks.size(); i += 16) {
                    blocks[i] = 0xfc;
                    blocks[i + 1] = 0xfd;
                    blocks[i + 9] = static_cast<u8>(i / 16);
                }
                std::vector<u8> expected(size * size * 4);
                std::vector<u8> decoded(expected.size());
                Tegra::Texture::ASTC::Decompress(blocks, size, size, 1, block, block, expected,
                                                 false, false);
                Tegra::Texture::ASTC::Decompress(blocks, size, size, 1, block, block, decoded,
                                                 false, true);
                complete &= decoded == expected && decoded.back() == 0xff;
            }
        }
        return complete;
    });
    const bool independent =
        decode.wait_for(std::chrono::seconds{10}) == std::future_status::ready;
    release.set_value();
    CHECK(independent);
    CHECK(decode.get());
    workers.WaitForRequests();
}

HostFormat AstcRgba8StandIn(PixelFormat pixel_format, bool srgb) {
    HostFormat host{};
    host.format = srgb ? VK_FORMAT_A8B8G8R8_SRGB_PACK32 : VK_FORMAT_A8B8G8R8_UNORM_PACK32;
    host.pixel_format = pixel_format;
    host.attachable = true;
    host.storage = !srgb;
    host.needs_transcode = true;
    return host;
}

std::array<u8, 16> VoidExtentBlock(const std::array<u16, 4>& rgba) {
    u64 low = 0x1FC;
    low |= u64{3} << 10;
    low |= u64{0x1FFF} << 12;
    low |= u64{0x1FFF} << 25;
    low |= u64{0x1FFF} << 38;
    low |= u64{0x1FFF} << 51;
    u64 high = 0;
    for (u32 i = 0; i < 4; ++i) {
        high |= u64{rgba[i]} << (16 * i);
    }
    std::array<u8, 16> block;
    std::memcpy(block.data(), &low, 8);
    std::memcpy(block.data() + 8, &high, 8);
    return block;
}

u8 ToUnorm8(u16 value) {
    return static_cast<u8>(std::lround(static_cast<double>(value) / 65535.0 * 255.0));
}

struct Rgba8Level {
    u32 width{};
    u32 height{};
    u32 layers{};
    std::vector<u8> texels;

    u8* Texel(u32 x, u32 y, u32 layer) {
        return &texels[((size_t{layer} * height + y) * width + x) * 4];
    }
    const u8* Texel(u32 x, u32 y, u32 layer) const {
        return &texels[((size_t{layer} * height + y) * width + x) * 4];
    }
};

template <typename Texel>
std::vector<Rgba8Level> MakeMipChain(u32 width, u32 height, u32 layers, Texel&& texel) {
    std::vector<Rgba8Level> levels;
    Rgba8Level base{width, height, layers, std::vector<u8>(size_t{width} * height * layers * 4)};
    for (u32 layer = 0; layer < layers; ++layer) {
        for (u32 y = 0; y < height; ++y) {
            for (u32 x = 0; x < width; ++x) {
                const std::array<u8, 4> value = texel(x, y, layer);
                std::memcpy(base.Texel(x, y, layer), value.data(), 4);
            }
        }
    }
    levels.push_back(std::move(base));
    while (levels.back().width > 1 || levels.back().height > 1) {
        const Rgba8Level& above = levels.back();
        Rgba8Level next{(std::max)(above.width / 2, 1u), (std::max)(above.height / 2, 1u), layers,
                        {}};
        next.texels.resize(size_t{next.width} * next.height * layers * 4);
        for (u32 layer = 0; layer < layers; ++layer) {
            for (u32 y = 0; y < next.height; ++y) {
                for (u32 x = 0; x < next.width; ++x) {
                    for (u32 c = 0; c < 4; ++c) {
                        u32 sum = 0;
                        for (u32 dy = 0; dy < 2; ++dy) {
                            for (u32 dx = 0; dx < 2; ++dx) {
                                const u32 sx = (std::min)(x * 2 + dx, above.width - 1);
                                const u32 sy = (std::min)(y * 2 + dy, above.height - 1);
                                sum += above.Texel(sx, sy, layer)[c];
                            }
                        }
                        next.Texel(x, y, layer)[c] = static_cast<u8>((sum + 2) / 4);
                    }
                }
            }
        }
        levels.push_back(std::move(next));
    }
    return levels;
}

struct GpuEncodeResult {
    std::vector<Rgba8Level> decoded;
    double gpu_ms{};
    std::vector<u8> blocks;
};

struct SmartEncode {
    bool smart{};
    bool refine{};
    std::span<const u32> spirv{};
    bool keep_blocks{};
};

GpuEncodeResult EncodeOnGpu(const Vulkan::Device& device, std::span<const Rgba8Level> levels,
                            AstcStandin kind, u32 quality, bool decode = true,
                            const SmartEncode& smart = {}) {
    using namespace Vulkan;
    const bool bc7 = kind == AstcStandin::Bc7;
    const u32 block_bytes = kind == AstcStandin::Bc1 || kind == AstcStandin::Bc4 ? 8 : 16;
    const VkFormat format = bc7                        ? VK_FORMAT_BC7_UNORM_BLOCK
                            : kind == AstcStandin::Bc3 ? VK_FORMAT_BC3_UNORM_BLOCK
                            : kind == AstcStandin::Bc4 ? VK_FORMAT_BC4_UNORM_BLOCK
                            : kind == AstcStandin::Bc5 ? VK_FORMAT_BC5_UNORM_BLOCK
                                                       : VK_FORMAT_BC1_RGBA_UNORM_BLOCK;
    const PixelFormat decode_format = bc7                        ? PixelFormat::BC7_UNORM
                                      : kind == AstcStandin::Bc3 ? PixelFormat::BC3_UNORM
                                      : kind == AstcStandin::Bc4 ? PixelFormat::BC4_UNORM
                                      : kind == AstcStandin::Bc5 ? PixelFormat::BC5_UNORM
                                                                 : PixelFormat::BC1_RGBA_UNORM;
    const u32 width = levels[0].width;
    const u32 height = levels[0].height;
    const u32 layers = levels[0].layers;
    const u32 level_count = static_cast<u32>(levels.size());
    GpuEncodeResult result;
    VmaAllocator vma = device.CreateThreadSafeAllocator();
    SCOPE_EXIT {
        vmaDestroyAllocator(vma);
    };
    {
        MemoryAllocator allocator(device, vma);
        const BcGpuEncoder encoder(device, bc7, smart.spirv);
        u32 scratch_layers = 1;
        for (const BcChunk& chunk : SplitBcLayers(0, 0, layers, width, height)) {
            scratch_layers = (std::max)(scratch_layers, chunk.layers);
        }
        const std::shared_ptr<BcScratch> scratch =
            MakeBcScratch(device, allocator, width, height, scratch_layers, bc7);

        u64 staging_size = 0;
        std::vector<u64> staging_offsets;
        for (const Rgba8Level& level : levels) {
            staging_offsets.push_back(staging_size);
            staging_size += level.texels.size();
        }
        vk::Buffer staging = allocator.CreateBuffer(
            VkBufferCreateInfo{
                .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                .pNext = nullptr,
                .flags = 0,
                .size = staging_size,
                .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
                .queueFamilyIndexCount = 0,
                .pQueueFamilyIndices = nullptr,
            },
            MemoryUsage::Upload);
        for (u32 level = 0; level < level_count; ++level) {
            std::memcpy(staging.Mapped().data() + staging_offsets[level],
                        levels[level].texels.data(), levels[level].texels.size());
        }
        staging.Flush();

        vk::Image image = allocator.CreateImage(VkImageCreateInfo{
            .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            .pNext = nullptr,
            .flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT,
            .imageType = VK_IMAGE_TYPE_2D,
            .format = format,
            .extent = {width, height, 1},
            .mipLevels = level_count,
            .arrayLayers = layers,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .tiling = VK_IMAGE_TILING_OPTIMAL,
            .usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                     VK_IMAGE_USAGE_SAMPLED_BIT,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
            .queueFamilyIndexCount = 0,
            .pQueueFamilyIndices = nullptr,
            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        });

        u64 download_size = 0;
        std::vector<VkBufferImageCopy> regions;
        for (u32 level = 0; level < level_count; ++level) {
            regions.push_back({
                .bufferOffset = download_size,
                .bufferRowLength = 0,
                .bufferImageHeight = 0,
                .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, level, 0, layers},
                .imageOffset = {0, 0, 0},
                .imageExtent = {levels[level].width, levels[level].height, 1},
            });
            download_size +=
                BcBlocksSize(levels[level].width, levels[level].height, layers, block_bytes);
        }
        vk::Buffer download = allocator.CreateBuffer(
            VkBufferCreateInfo{
                .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                .pNext = nullptr,
                .flags = 0,
                .size = download_size,
                .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
                .queueFamilyIndexCount = 0,
                .pQueueFamilyIndices = nullptr,
            },
            MemoryUsage::Download);

        const vk::Device& logical = device.GetLogical();
        const auto families = device.GetPhysical().GetQueueFamilyProperties();
        const u32 valid_bits = device.GetGraphicsFamily() < families.size()
                                   ? families[device.GetGraphicsFamily()].timestampValidBits
                                   : 0;
        const bool timing = valid_bits != 0;
        vk::QueryPool queries = logical.CreateQueryPool({
            .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .queryType = VK_QUERY_TYPE_TIMESTAMP,
            .queryCount = 2,
            .pipelineStatistics = 0,
        });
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
        if (timing) {
            cmd.ResetQueryPool(*queries, 0, 2);
        }
        VkImageMemoryBarrier to_dst{
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = 0,
            .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = *image,
            .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, VK_REMAINING_MIP_LEVELS, 0,
                                 VK_REMAINING_ARRAY_LAYERS},
        };
        cmd.PipelineBarrier(VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                            to_dst);
        if (timing) {
            cmd.WriteTimestamp(VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, *queries, 0);
        }
        for (u32 level = 0; level < level_count; ++level) {
            const Rgba8Level& texels = levels[level];
            for (const BcChunk& chunk :
                 SplitBcLayers(level, 0, layers, texels.width, texels.height)) {
                const VkMemoryBarrier reuse{
                    .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                    .pNext = nullptr,
                    .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
                    .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
                };
                const VkImageMemoryBarrier to_general{
                    .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                    .pNext = nullptr,
                    .srcAccessMask = 0,
                    .dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                    .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                    .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                    .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                    .image = *scratch->image,
                    .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0,
                                         VK_REMAINING_ARRAY_LAYERS},
                };
                cmd.PipelineBarrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                    VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, reuse, {}, to_general);
                const u64 layer_bytes = u64{texels.width} * texels.height * 4;
                const VkBufferImageCopy fill{
                    .bufferOffset = staging_offsets[level] + u64{chunk.first_layer} * layer_bytes,
                    .bufferRowLength = 0,
                    .bufferImageHeight = 0,
                    .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, chunk.layers},
                    .imageOffset = {0, 0, 0},
                    .imageExtent = {texels.width, texels.height, 1},
                };
                cmd.CopyBufferToImage(*staging, *scratch->image, VK_IMAGE_LAYOUT_GENERAL, fill);
                const VkMemoryBarrier texels_written{
                    .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                    .pNext = nullptr,
                    .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                    .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
                };
                cmd.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT,
                                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, texels_written);
                const u64 blocks_size =
                    BcBlocksSize(chunk.width, chunk.height, chunk.layers, block_bytes);
                if (bc7) {
                    encoder.RecordBc7(cmd, *scratch->view, chunk.width, chunk.height,
                                      chunk.layers, quality, *scratch->modes,
                                      BcBlocksSize(chunk.width, chunk.height, chunk.layers, 8),
                                      *scratch->blocks, blocks_size);
                } else {
                    encoder.Record(cmd, *scratch->view, chunk.width, chunk.height, chunk.layers,
                                   BcBlocksOf(kind, smart.smart), smart.refine, *scratch->blocks,
                                   blocks_size);
                }
                const VkMemoryBarrier blocks_written{
                    .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                    .pNext = nullptr,
                    .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
                    .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
                };
                cmd.PipelineBarrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                    VK_PIPELINE_STAGE_TRANSFER_BIT, 0, blocks_written);
                const VkBufferImageCopy region{
                    .bufferOffset = 0,
                    .bufferRowLength = (chunk.width + 3) / 4 * 4,
                    .bufferImageHeight = (chunk.height + 3) / 4 * 4,
                    .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, level, chunk.first_layer,
                                         chunk.layers},
                    .imageOffset = {0, 0, 0},
                    .imageExtent = {chunk.width, chunk.height, 1},
                };
                cmd.CopyBufferToImage(*scratch->blocks, *image,
                                      VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, region);
            }
        }
        if (timing) {
            cmd.WriteTimestamp(VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, *queries, 1);
        }
        VkImageMemoryBarrier to_src = to_dst;
        to_src.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        to_src.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        to_src.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        to_src.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        cmd.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                            to_src);
        cmd.CopyImageToBuffer(*image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, *download, regions);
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
        if (timing) {
            std::array<u64, 2> ticks{};
            REQUIRE(logical.GetQueryResults(*queries, 0, 2, sizeof(ticks), ticks.data(),
                                            sizeof(u64),
                                            VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) ==
                    VK_SUCCESS);
            const u64 mask = valid_bits >= 64 ? ~u64{0} : (u64{1} << valid_bits) - 1;
            const double period = device.GetPhysical().GetProperties().limits.timestampPeriod;
            result.gpu_ms = static_cast<double>((ticks[1] - ticks[0]) & mask) * period / 1e6;
        }

        if (decode || smart.keep_blocks) {
            download.Invalidate();
        }
        if (smart.keep_blocks) {
            result.blocks.assign(download.Mapped().data(),
                                 download.Mapped().data() + download_size);
        }
        if (decode) {
            const u8* blocks = download.Mapped().data();
            const u32 decoded_bytes = VideoCommon::ConvertedBytesPerBlock(decode_format);
            for (u32 level = 0; level < level_count; ++level) {
                const Rgba8Level& texels = levels[level];
                Rgba8Level decoded{texels.width, texels.height, layers,
                                   std::vector<u8>(texels.texels.size())};
                const u64 layer_blocks = BcBlocksSize(texels.width, texels.height, 1, block_bytes);
                const size_t layer_pixels = size_t{texels.width} * texels.height;
                std::vector<u8> channels(layer_pixels * decoded_bytes);
                for (u32 layer = 0; layer < layers; ++layer) {
                    VideoCommon::BufferImageCopy copy{};
                    copy.image_subresource.num_layers = 1;
                    copy.image_extent = {texels.width, texels.height, 1};
                    copy.buffer_row_length = (texels.width + 3) / 4 * 4;
                    VideoCommon::DecompressBCn(
                        std::span<const u8>{blocks, static_cast<size_t>(layer_blocks)}, channels,
                        copy, decode_format);
                    u8* const out = decoded.texels.data() + layer * layer_pixels * 4;
                    for (size_t i = 0; i < layer_pixels; ++i) {
                        if (decoded_bytes == 4) {
                            std::memcpy(out + i * 4, channels.data() + i * 4, 4);
                            continue;
                        }
                        const u8 l = channels[i * decoded_bytes];
                        out[i * 4] = l;
                        out[i * 4 + 1] = l;
                        out[i * 4 + 2] = l;
                        out[i * 4 + 3] = decoded_bytes == 2 ? channels[i * 2 + 1] : u8{255};
                    }
                    blocks += layer_blocks;
                }
                result.decoded.push_back(std::move(decoded));
            }
        }
    }
    return result;
}

struct Psnr {
    double rgb{};
    double alpha{};
};

Psnr LayerPsnr(const Rgba8Level& expected, const Rgba8Level& decoded, u32 layer) {
    double rgb = 0.0;
    double alpha = 0.0;
    for (u32 y = 0; y < expected.height; ++y) {
        for (u32 x = 0; x < expected.width; ++x) {
            const u8* a = expected.Texel(x, y, layer);
            const u8* b = decoded.Texel(x, y, layer);
            for (u32 c = 0; c < 4; ++c) {
                const double d = double(a[c]) - double(b[c]);
                (c < 3 ? rgb : alpha) += d * d;
            }
        }
    }
    const double texels = double(expected.width) * expected.height;
    const auto psnr = [](double mse) {
        return mse <= 0.0 ? 99.0 : 10.0 * std::log10(255.0 * 255.0 / mse);
    };
    return {psnr(rgb / (texels * 3.0)), psnr(alpha / texels)};
}

size_t AlphaTestChanges(const Rgba8Level& expected, const Rgba8Level& decoded) {
    size_t changes = 0;
    for (size_t i = 3; i < expected.texels.size(); i += 4) {
        const u32 want = expected.texels[i];
        const u32 got = decoded.texels[i];
        bool changed = (want == 0 || want == 255) && got != want;
        for (const u32 threshold : {64u, 128u, 192u}) {
            changed = changed || (want >= threshold) != (got >= threshold);
        }
        changes += changed ? 1 : 0;
    }
    return changes;
}

double Noise(u32 seed, double x, double y, double cell) {
    const auto hash = [seed](s64 ix, s64 iy) {
        u32 h = static_cast<u32>(ix * 374761393 + iy * 668265263) ^ (seed * 2246822519u);
        h = (h ^ (h >> 13)) * 1274126177u;
        return double((h ^ (h >> 16)) & 0xFFFF) / 65535.0;
    };
    const double fx = x / cell;
    const double fy = y / cell;
    const s64 ix = static_cast<s64>(std::floor(fx));
    const s64 iy = static_cast<s64>(std::floor(fy));
    const double tx = fx - double(ix);
    const double ty = fy - double(iy);
    const double sx = tx * tx * (3.0 - 2.0 * tx);
    const double sy = ty * ty * (3.0 - 2.0 * ty);
    const double top = hash(ix, iy) + (hash(ix + 1, iy) - hash(ix, iy)) * sx;
    const double bottom = hash(ix, iy + 1) + (hash(ix + 1, iy + 1) - hash(ix, iy + 1)) * sx;
    return top + (bottom - top) * sy;
}

u8 Clamp8(double value) {
    return static_cast<u8>(std::clamp(std::lround(value), 0l, 255l));
}

std::array<u8, 4> MaterialTexel(u32 x, u32 y, u32 layer) {
    const u32 seed = layer * 7919 + 13;
    const double fx = double(x);
    const double fy = double(y);
    const std::array<double, 3> a{40.0 + 30.0 * (layer % 3), 90.0 + 15.0 * (layer % 5), 30.0};
    const std::array<double, 3> b{170.0, 120.0 - 10.0 * (layer % 4), 60.0 + 25.0 * (layer % 7)};
    const double blend = Noise(seed, fx, fy, 24.0);
    const double detail = Noise(seed + 1, fx, fy, 3.0) - 0.5;
    const bool edge = Noise(seed + 2, fx, fy, 40.0) > 0.7;
    std::array<u8, 4> texel{};
    for (u32 c = 0; c < 3; ++c) {
        const double base = a[c] + (b[c] - a[c]) * blend + detail * 40.0;
        texel[c] = Clamp8(edge ? base * 0.45 : base);
    }
    texel[3] = Clamp8(Noise(seed + 3, fx, fy, 16.0) * 320.0 - 32.0);
    return texel;
}

std::array<u8, 4> CutoutTexel(u32 x, u32 y, u32 layer) {
    const u32 seed = layer * 104729 + 7;
    std::array<u8, 4> texel{
        Clamp8(40.0 + 60.0 * Noise(seed, x, y, 5.0)),
        Clamp8(90.0 + 120.0 * Noise(seed + 1, x, y, 7.0)),
        Clamp8(20.0 + 50.0 * Noise(seed + 2, x, y, 4.0)),
        255,
    };
    const u32 band = y / 32;
    if (band % 4 == 0) {
        const u32 cell = band % 3 == 0 ? 5 : (band % 3 == 1 ? 6 : 10);
        texel[3] = ((x / cell + y / cell) & 1) != 0 ? 0 : 255;
    } else if (band % 4 == 1) {
        const double t = (double(x % 37) - 17.0) / 3.0;
        texel[3] = Clamp8(std::clamp(t, 0.0, 1.0) * 255.0);
    } else {
        const double cx = 11.0 + 23.0 * double((x + 5) / 23);
        const double cy = 13.0 + 19.0 * double((y + 3) / 19);
        const double r = 4.5 + 5.0 * Noise(seed + 3, cx, cy, 1.0);
        const double dx = double(x) - cx;
        const double dy = double(y) - cy;
        texel[3] = dx * dx + dy * dy < r * r ? 0 : 255;
    }
    return texel;
}

}

TEST_CASE("NVN ASTC stand-in: the environment overrides the setting", "[nvn]") {
    using Settings::AstcRecompression;
    REQUIRE(ChooseAstcStandin(nullptr, AstcRecompression::Bc3) == AstcStandin::Bc3);
    REQUIRE(ChooseAstcStandin(nullptr, AstcRecompression::Bc1) == AstcStandin::Bc1);
    REQUIRE(ChooseAstcStandin(nullptr, AstcRecompression::Uncompressed) == AstcStandin::Rgba8);
    REQUIRE(ChooseAstcStandin("rgba8", AstcRecompression::Bc3) == AstcStandin::Rgba8);
    REQUIRE(ChooseAstcStandin("bc1", AstcRecompression::Uncompressed) == AstcStandin::Bc1);
    REQUIRE(ChooseAstcStandin("bc3", AstcRecompression::Bc1) == AstcStandin::Bc3);
    REQUIRE(ChooseAstcStandin("bc7", AstcRecompression::Bc3) == AstcStandin::Bc7);
    REQUIRE(ParseBc7Quality(nullptr) == BC7_QUALITY_DEFAULT);
    REQUIRE(ParseBc7Quality("0") == 0);
    REQUIRE(ParseBc7Quality("2") == 2);
    REQUIRE(ParseBc7Quality("3") == BC7_QUALITY_DEFAULT);
    REQUIRE(ParseBc7Quality("12") == BC7_QUALITY_DEFAULT);
    REQUIRE(ChooseAstcStandin("", AstcRecompression::Bc1) == AstcStandin::Bc1);
    REQUIRE(ChooseAstcStandin("BC9", AstcRecompression::Uncompressed) == AstcStandin::Rgba8);
}

TEST_CASE("NVN ASTC stand-in: BC formats keep the sRGB-ness and drop render/storage use", "[nvn]") {
    const HostFormat unorm = AstcRgba8StandIn(PixelFormat::ASTC_2D_6X6_UNORM, false);
    const HostFormat srgb = AstcRgba8StandIn(PixelFormat::ASTC_2D_8X8_SRGB, true);

    const HostFormat bc3 = ToBcStandin(unorm, AstcStandin::Bc3);
    REQUIRE(bc3.format == VK_FORMAT_BC3_UNORM_BLOCK);
    REQUIRE(bc3.bc_standin);
    REQUIRE(bc3.needs_transcode);
    REQUIRE_FALSE(bc3.attachable);
    REQUIRE_FALSE(bc3.storage);
    REQUIRE(bc3.storage_view == VK_FORMAT_UNDEFINED);
    REQUIRE(BcStandinBlockBytes(bc3) == 16);

    REQUIRE(ToBcStandin(srgb, AstcStandin::Bc3).format == VK_FORMAT_BC3_SRGB_BLOCK);
    REQUIRE(ToBcStandin(srgb, AstcStandin::Bc1).format == VK_FORMAT_BC1_RGBA_SRGB_BLOCK);
    const HostFormat bc1 = ToBcStandin(unorm, AstcStandin::Bc1);
    REQUIRE(bc1.format == VK_FORMAT_BC1_RGBA_UNORM_BLOCK);
    REQUIRE(BcStandinBlockBytes(bc1) == 8);
    const HostFormat bc7 = ToBcStandin(unorm, AstcStandin::Bc7);
    REQUIRE(bc7.format == VK_FORMAT_BC7_UNORM_BLOCK);
    REQUIRE(ToBcStandin(srgb, AstcStandin::Bc7).format == VK_FORMAT_BC7_SRGB_BLOCK);
    REQUIRE(BcStandinBlockBytes(bc7) == 16);
    REQUIRE(BcStandinOf(bc7) == AstcStandin::Bc7);
    REQUIRE(BcStandinOf(bc3) == AstcStandin::Bc3);
    REQUIRE(BcStandinOf(unorm) == AstcStandin::Rgba8);
    REQUIRE(ViewsBcStandin(VK_FORMAT_BC7_SRGB_BLOCK, VK_FORMAT_BC7_UNORM_BLOCK));
    REQUIRE_FALSE(ViewsBcStandin(VK_FORMAT_BC3_UNORM_BLOCK, VK_FORMAT_BC7_UNORM_BLOCK));

    REQUIRE_FALSE(ToBcStandin(unorm, AstcStandin::Rgba8).bc_standin);
    REQUIRE(ToBcStandin(unorm, AstcStandin::Rgba8).format == VK_FORMAT_A8B8G8R8_UNORM_PACK32);
    HostFormat native = unorm;
    native.needs_transcode = false;
    REQUIRE_FALSE(ToBcStandin(native, AstcStandin::Bc3).bc_standin);
    HostFormat bcn = AstcRgba8StandIn(PixelFormat::BC7_UNORM, false);
    REQUIRE_FALSE(ToBcStandin(bcn, AstcStandin::Bc3).bc_standin);
    REQUIRE(BcStandinBlockBytes(unorm) == 0);

    REQUIRE(ViewsBcStandin(VK_FORMAT_BC3_SRGB_BLOCK, VK_FORMAT_BC3_UNORM_BLOCK));
    REQUIRE(ViewsBcStandin(VK_FORMAT_BC1_RGBA_UNORM_BLOCK, VK_FORMAT_BC1_RGBA_SRGB_BLOCK));
    REQUIRE_FALSE(ViewsBcStandin(VK_FORMAT_BC1_RGBA_UNORM_BLOCK, VK_FORMAT_BC3_UNORM_BLOCK));
    REQUIRE_FALSE(ViewsBcStandin(VK_FORMAT_R32G32B32A32_UINT, VK_FORMAT_BC3_UNORM_BLOCK));
    REQUIRE_FALSE(ViewsBcStandin(VK_FORMAT_A8B8G8R8_UNORM_PACK32, VK_FORMAT_BC3_UNORM_BLOCK));
}

TEST_CASE("NVN ASTC stand-in: BC copies follow the block edge rules", "[nvn]") {
    REQUIRE(BcRegionAligned(0, 0, 70, 45, 70, 45));
    REQUIRE(BcRegionAligned(0, 0, 2, 1, 2, 1));
    REQUIRE(BcRegionAligned(64, 32, 6, 13, 70, 45));
    REQUIRE(BcRegionAligned(8, 4, 16, 8, 70, 45));
    REQUIRE_FALSE(BcRegionAligned(5, 0, 10, 10, 70, 45));
    REQUIRE_FALSE(BcRegionAligned(0, 0, 10, 8, 70, 45));
    REQUIRE_FALSE(BcRegionAligned(0, 0, 8, 6, 70, 45));
}

TEST_CASE("NVN ASTC stand-in: chunks and sizes", "[nvn]") {
    REQUIRE(BcBlocksSize(70, 45, 3, 16) == u64{18} * 12 * 3 * 16);
    REQUIRE(BcBlocksSize(1, 1, 1, 8) == 8);
    REQUIRE(BcBlocksSize(2, 3, 1, 16) == 16);

    const std::vector<BcChunk> chunks = SplitBcLayers(0, 0, 90, 1365, 1365);
    REQUIRE(chunks.size() == 10);
    u32 next = 0;
    for (const BcChunk& chunk : chunks) {
        REQUIRE(chunk.first_layer == next);
        REQUIRE(u64{chunk.width} * chunk.height * chunk.layers * 4 <= BC_SCRATCH_BUDGET);
        next += chunk.layers;
    }
    REQUIRE(next == 90);
    const std::vector<BcChunk> big = SplitBcLayers(2, 5, 2, 6144, 6144, 4, 8);
    REQUIRE(big.size() == 2);
    REQUIRE(big[1].first_layer == 6);
    REQUIRE(big[1].layers == 1);
    REQUIRE(big[1].level == 2);
    REQUIRE((big[1].x == 4 && big[1].y == 8));

    u64 rgba8 = 0;
    u64 bc3 = 0;
    for (u32 level = 0; level < 11; ++level) {
        const u32 side = (std::max)(1365u >> level, 1u);
        rgba8 += u64{side} * side * 4;
        bc3 += BcBlocksSize(side, side, 1, 16);
    }
    REQUIRE(rgba8 * 90 > (u64{850} << 20));
    REQUIRE(bc3 * 90 < (u64{230} << 20));
}

TEST_CASE("NVN ASTC stand-in: oversized layers keep tile and BC block boundaries", "[nvn]") {
    const AstcGpuDecoder::Level source{
        .level = 2,
        .layers = 3,
        .columns = 1024,
        .rows = 1024,
        .offset = 8192,
        .layer_stride = 24u << 20,
        .block_width = 8,
        .block_height = 8,
        .tile_height = 5,
    };
    REQUIRE(source.TileRowTexels() == 2048);
    REQUIRE(source.TileRowBytes() == 4u << 20);
    const auto full = SplitBcUpload(2, 1, 2, 8192, 8192, source.TileRowTexels());
    REQUIRE(full.size() == 8);
    for (u32 i = 0; i < full.size(); ++i) {
        const auto& band = full[i];
        REQUIRE(band.first_layer == 1 + i / 4);
        REQUIRE(band.layers == 1);
        REQUIRE(band.y == i % 4 * 2048);
        REQUIRE(band.height == 2048);
        const auto part = source.Slice(band.first_layer, band.layers, band.y, band.height);
        REQUIRE(part.level == 0);
        REQUIRE(part.rows == 256);
        REQUIRE(part.offset ==
                source.offset + band.first_layer * source.layer_stride + (i % 4) * (4u << 20));
        REQUIRE(part.InputBytes() == 4u << 20);
    }
    for (const u32 alignment : {4u, 32u, 1280u, 1536u, 2048u, 3072u}) {
        u32 y = 0;
        for (const auto& band : SplitBcUpload(0, 0, 1, 7640, 7663, alignment)) {
            REQUIRE(band.y == y);
            REQUIRE(band.y % alignment == 0);
            REQUIRE(BcRegionAligned(0, y, band.width, band.height, 7640, 7663));
            REQUIRE((u64{band.width} * band.height * 4 <= BC_SCRATCH_BUDGET ||
                     band.height <= alignment));
            y += band.height;
        }
        REQUIRE(y == 7663);
    }
}

TEST_CASE("NVN ASTC stand-in packs only compatible, bounded mip tails", "[nvn][nvn-bc-mips]") {
    std::array<AstcGpuDecoder::Level, 7> levels{};
    std::array<BcChunk, 7> chunks{};
    constexpr u32 stride = 8192;
    constexpr u32 layers = 3;
    u64 packed = 0;
    u64 input = 512;
    for (u32 i = 0; i < chunks.size(); ++i) {
        const u32 w = (std::max)(1U, 63U >> i);
        const u32 h = (std::max)(1U, 59U >> i);
        chunks[i] = {.level = 3 + i, .layers = layers, .width = w, .height = h};
        levels[i] = {.layers = layers, .columns = (w + 7) / 8, .rows = (h + 7) / 8,
                     .offset = input, .layer_stride = stride, .block_width = 8, .block_height = 8};
        input += levels[i].TileRowBytes();
        packed += BcBlocksSize(w, h, layers, 16);
    }
    const u64 available = input - levels[0].offset + (layers - 1) * stride;
    const auto plan = [&](u64 bytes, u64 capacity) {
        return AstcBcTranscoder::PlanMips(levels, chunks, bytes, capacity, 16);
    };
    const auto batch = plan(available, packed);
    REQUIRE(batch.levels == chunks.size());
    u64 output = 0;
    for (size_t i = 0; i < chunks.size(); ++i) {
        if (i) {
            CHECK(batch.offsets[i - 1][0] * 16 == levels[i].offset - levels[0].offset);
            CHECK(batch.offsets[i - 1][1] * 8 == output);
        }
        output += BcBlocksSize(chunks[i].width, chunks[i].height, layers, 16);
    }
    CHECK(plan(available - 1, packed).levels == 6);
    CHECK(plan(available, packed - 1).levels == 6);
    CHECK(plan(available, 0).levels == 1);
    CHECK(AstcBcTranscoder::PlanMips(levels, std::span{chunks}.first(2), available, packed, 8)
              .levels == 2);
    SECTION("an independent layer, crop or layout ends the batch") {
        chunks[2].first_layer = 1;
        CHECK(plan(available, packed).levels == 2);
        chunks[1].y = 64;
        CHECK(plan(available, packed).levels == 1);
        chunks[1].y = 0;
        levels[1].tile_height = 1;
        CHECK(plan(available, packed).levels == 1);
        levels[1].tile_height = 0;
        ++levels[1].offset;
        CHECK(plan(available, packed).levels == 1);
    }
    SECTION("more than one workgroup remains an ordinary dispatch") {
        levels[0].columns = 9;
        CHECK(plan(available, packed).levels == 1);
        levels[0].columns = 8;
        levels[0].rows = 9;
        CHECK(plan(available, packed).levels == 1);
    }
    SECTION("non-integral footprints use the BC block count") {
        for (size_t i = 0; i < levels.size(); ++i) {
            levels[i].block_width = 6;
            levels[i].block_height = 6;
            levels[i].columns = (chunks[i].width + 5) / 6;
            levels[i].rows = (chunks[i].height + 5) / 6;
        }
        CHECK(plan(available, packed).levels == 1);
        CHECK(AstcBcTranscoder::PlanMips(std::span{levels}.subspan(1),
                                          std::span{chunks}.subspan(1), available, packed, 8)
                  .levels == 6);
    }
}

TEST_CASE("NVN sparse ASTC batches consecutive tile inputs with independent copies",
          "[nvn][nvn-bc-mips]") {
    constexpr u32 tile_bytes = 65536;
    constexpr u32 bc_bytes = 512 * 512;
    std::array<AstcGpuDecoder::Level, 32> levels{};
    std::array<BcChunk, 32> copies{};
    for (u32 i = 0; i < levels.size(); ++i) {
        levels[i] = {.columns = 64, .rows = 64, .offset = 512 + i * tile_bytes,
                     .layer_stride = tile_bytes, .block_width = 8, .block_height = 8,
                     .tile_height = 3};
        copies[i] = {.level = i % 3, .first_layer = i / 3, .width = 512, .height = 512,
                     .x = 512 * (i % 4), .y = 512 * (i / 4)};
    }
    REQUIRE(levels[0].InputBytes() == tile_bytes);
    const auto plan = [&](u64 input, u64 output) {
        return AstcBcTranscoder::PlanLayers(levels, copies, input, output, 16);
    };
    constexpr u64 all = tile_bytes * 32;
    constexpr u64 capacity = bc_bytes * 32;
    CHECK(plan(all, capacity) == 32);
    CHECK(plan(all - 1, capacity) == 31);
    CHECK(plan(all, capacity - 1) == 31);
    CHECK(plan(all, bc_bytes) == 1);
    levels[21].tile_height = 2;
    CHECK(plan(all, capacity) == 21);
    copies[19].height = 224;
    CHECK(plan(all, capacity) == 19);
    levels[16].srgb = true;
    CHECK(plan(all, capacity) == 16);
    ++levels[15].offset;
    CHECK(plan(all, capacity) == 15);
    levels[1].layers = 3;
    CHECK(plan(all, capacity) == 1);
}

TEST_CASE("NVN ASTC stand-in: block-linear ASTC decodes and re-encodes into a BC image", "[nvn][nvn-bc-mips]") {
    using namespace Vulkan;
    auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    const Device& device = *vulkan->device;
    if (!AstcGpuDecoder::Supported(device) || !BcGpuEncoder::Supported(device)) {
        SKIP("the device cannot run the GPU ASTC decoder and BC encoder");
    }

    const s32 format = GENERATE(0x79, 0x80);
    CAPTURE(format);
    constexpr u32 WIDTH = 70;
    constexpr u32 HEIGHT = 145;
    constexpr u32 LEVELS = 4;
    constexpr u32 LAYERS = 3;
    TextureLayoutDesc desc{
        .target = static_cast<s32>(TexTarget::Dim2DArray),
        .format = format,
        .flags = 0,
        .samples = 0,
        .width = WIDTH,
        .height = HEIGHT,
        .depth = LAYERS,
        .levels = LEVELS,
        .stride = 0,
        .pkg_block_h = 2,
    };
    const TextureLayout layout = ComputeTextureLayout(desc);
    const BlockInfo block = FormatBlockInfo(format);
    REQUIRE(block.bytes == 16);

    std::mt19937 random(4321);
    std::vector<u8> guest(static_cast<size_t>(layout.size) + 4096, 0);
    struct Expected {
        u32 level;
        u32 layer;
        u32 width;
        u32 height;
        std::vector<u8> texels;
    };
    std::vector<Expected> expected;
    std::vector<AstcGpuDecoder::Level> levels;
    for (u32 level = 0; level < LEVELS; ++level) {
        const u32 width = (std::max)(WIDTH >> level, 1u);
        const u32 height = (std::max)(HEIGHT >> level, 1u);
        const u32 columns = (width + block.width - 1) / block.width;
        const u32 rows = (height + block.height - 1) / block.height;
        u32 tile_h = 0;
        u32 tile_d = 0;
        TextureLevelTiles(desc, level, tile_h, tile_d);
        for (u32 layer = 0; layer < LAYERS; ++layer) {
            std::vector<u8> linear(size_t{columns} * rows * 16);
            Expected texels{level, layer, width, height,
                            std::vector<u8>(size_t{width} * height * 4)};
            for (u32 row = 0; row < rows; ++row) {
                for (u32 column = 0; column < columns; ++column) {
                    const std::array<u16, 4> color{
                        static_cast<u16>(random()), static_cast<u16>(random()),
                        static_cast<u16>(random()), static_cast<u16>(random())};
                    const auto encoded = VoidExtentBlock(color);
                    std::memcpy(&linear[(size_t{row} * columns + column) * 16], encoded.data(), 16);
                    const u32 bottom = (std::min)((row + 1) * block.height, height);
                    const u32 right = (std::min)((column + 1) * block.width, width);
                    for (u32 y = row * block.height; y < bottom; ++y) {
                        for (u32 x = column * block.width; x < right; ++x) {
                            for (u32 c = 0; c < 4; ++c) {
                                texels.texels[(size_t{y} * width + x) * 4 + c] = ToUnorm8(color[c]);
                            }
                        }
                    }
                }
            }
            const u64 offset = u64{layer} * layout.layer_size + TextureLevelOffset(desc, level);
            Tegra::Texture::SwizzleTexture(
                std::span<u8>{guest.data() + offset, guest.size() - static_cast<size_t>(offset)},
                linear, 16, columns, rows, 1, tile_h, tile_d, 0, true);
            expected.push_back(std::move(texels));
        }
        levels.push_back({
            .level = 0,
            .layers = LAYERS,
            .columns = columns,
            .rows = rows,
            .offset = TextureLevelOffset(desc, level),
            .layer_stride = static_cast<u32>(layout.layer_size),
            .block_width = block.width,
            .block_height = block.height,
            .tile_height = tile_h,
            .tile_depth = tile_d,
        });
    }

    std::vector<BcChunk> chunks;
    const u32 step = levels[0].TileRowTexels();
    REQUIRE(step == 16 * block.height);
    for (u32 y = 0; y < HEIGHT; y += step) {
        for (u32 layer = 0; layer < LAYERS; ++layer) {
            chunks.push_back({0, layer, 1, WIDTH, (std::min)(step, HEIGHT - y), 0, y});
        }
    }
    for (u32 level = 1; level < LEVELS; ++level) {
        chunks.push_back({level, 0, LAYERS, WIDTH >> level, HEIGHT >> level});
    }

    std::unique_ptr<AstcBcTranscoder> direct;
    if (AstcBcTranscoder::Supported(device)) {
        direct = std::make_unique<AstcBcTranscoder>(device);
    }
    std::array<std::vector<u8>, 2> reference;
    for (const auto [bc3, fused] : {std::pair{true, false}, std::pair{false, false},
                                    std::pair{true, true}, std::pair{false, true}}) {
        if (fused && !direct) {
            continue;
        }
        INFO((bc3 ? "BC3" : "BC1") << " fused " << fused);
        const u32 block_bytes = bc3 ? 16 : 8;
        VmaAllocator vma = device.CreateThreadSafeAllocator();
        SCOPE_EXIT {
            vmaDestroyAllocator(vma);
        };
        {
            MemoryAllocator allocator(device, vma);
            const AstcGpuDecoder decoder(device);
            const BcGpuEncoder encoder(device);
            const std::shared_ptr<BcScratch> scratch =
                MakeBcScratch(device, allocator, WIDTH, HEIGHT, LAYERS);

            vk::Buffer input = allocator.CreateBuffer(
                VkBufferCreateInfo{
                    .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                    .pNext = nullptr,
                    .flags = 0,
                    .size = guest.size(),
                    .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                    .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
                    .queueFamilyIndexCount = 0,
                    .pQueueFamilyIndices = nullptr,
                },
                MemoryUsage::Upload);
            std::memcpy(input.Mapped().data(), guest.data(), guest.size());
            input.Flush();

            vk::Image image = allocator.CreateImage(VkImageCreateInfo{
                .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
                .pNext = nullptr,
                .flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT,
                .imageType = VK_IMAGE_TYPE_2D,
                .format = bc3 ? VK_FORMAT_BC3_UNORM_BLOCK : VK_FORMAT_BC1_RGBA_UNORM_BLOCK,
                .extent = {WIDTH, HEIGHT, 1},
                .mipLevels = LEVELS,
                .arrayLayers = LAYERS,
                .samples = VK_SAMPLE_COUNT_1_BIT,
                .tiling = VK_IMAGE_TILING_OPTIMAL,
                .usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                         VK_IMAGE_USAGE_SAMPLED_BIT,
                .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
                .queueFamilyIndexCount = 0,
                .pQueueFamilyIndices = nullptr,
                .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            });

            u64 download_size = 0;
            std::vector<VkBufferImageCopy> regions;
            for (const Expected& texels : expected) {
                regions.push_back({
                    .bufferOffset = download_size,
                    .bufferRowLength = 0,
                    .bufferImageHeight = 0,
                    .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, texels.level, texels.layer, 1},
                    .imageOffset = {0, 0, 0},
                    .imageExtent = {texels.width, texels.height, 1},
                });
                download_size += BcBlocksSize(texels.width, texels.height, 1, block_bytes);
            }
            vk::Buffer download = allocator.CreateBuffer(
                VkBufferCreateInfo{
                    .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                    .pNext = nullptr,
                    .flags = 0,
                    .size = download_size,
                    .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                    .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
                    .queueFamilyIndexCount = 0,
                    .pQueueFamilyIndices = nullptr,
                },
                MemoryUsage::Download);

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
            VkImageMemoryBarrier to_dst{
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                .pNext = nullptr,
                .srcAccessMask = 0,
                .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = *image,
                .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, VK_REMAINING_MIP_LEVELS, 0,
                                     VK_REMAINING_ARRAY_LAYERS},
            };
            cmd.PipelineBarrier(VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                                to_dst);
            std::span<const BcChunk> remaining = chunks;
            if (fused) {
                std::vector<AstcGpuDecoder::Level> parts;
                for (const BcChunk& chunk : chunks) {
                    parts.push_back(levels[chunk.level].Slice(chunk.first_layer, chunk.layers,
                                                             chunk.y, chunk.height));
                }
                const u64 capacity = BcBlocksSize(WIDTH, step, 2, block_bytes);
                REQUIRE(direct->ScratchBytes(chunks, block_bytes) > capacity);
                REQUIRE(AstcBcTranscoder::PlanLayers(parts, chunks, guest.size(), capacity,
                                                       block_bytes) == 2);
                const auto record = [&](u64 size) {
                    return direct->Record(cmd, {*input, 0, guest.size()}, *scratch->blocks, size,
                                          false, *image, bc3 ? BcBlocks::Bc3 : BcBlocks::Bc1,
                                          block_bytes, parts, chunks);
                };
                CHECK_FALSE(record(1));
                REQUIRE(record(capacity));
                remaining = {};
            }
            for (const auto& chunk : remaining) {
                const u32 width = chunk.width;
                const u32 height = chunk.height;
                const auto part =
                    levels[chunk.level].Slice(chunk.first_layer, chunk.layers, chunk.y, height);
                const VkMemoryBarrier reuse{
                    .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                    .pNext = nullptr,
                    .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
                    .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
                };
                const VkImageMemoryBarrier to_general{
                    .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                    .pNext = nullptr,
                    .srcAccessMask = 0,
                    .dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
                    .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                    .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                    .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                    .image = *scratch->image,
                    .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0,
                                         VK_REMAINING_ARRAY_LAYERS},
                };
                cmd.PipelineBarrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                    VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, reuse, {}, to_general);
                decoder.RecordWithView(cmd, *input, 0, guest.size(), *scratch->view, part);
                const VkMemoryBarrier texels_written{
                    .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                    .pNext = nullptr,
                    .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
                    .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
                };
                cmd.PipelineBarrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, texels_written);
                encoder.Record(cmd, *scratch->view, width, height, chunk.layers,
                               bc3 ? BcBlocks::Bc3 : BcBlocks::Bc1, false, *scratch->blocks,
                               BcBlocksSize(width, height, chunk.layers, block_bytes));
                const VkMemoryBarrier blocks_written{
                    .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                    .pNext = nullptr,
                    .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
                    .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
                };
                cmd.PipelineBarrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                    VK_PIPELINE_STAGE_TRANSFER_BIT, 0, blocks_written);
                const VkBufferImageCopy region{
                    .bufferOffset = 0,
                    .bufferRowLength = (width + 3) / 4 * 4,
                    .bufferImageHeight = (height + 3) / 4 * 4,
                    .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, chunk.level, chunk.first_layer,
                                         chunk.layers},
                    .imageOffset = {0, static_cast<s32>(chunk.y), 0},
                    .imageExtent = {width, height, 1},
                };
                cmd.CopyBufferToImage(*scratch->blocks, *image,
                                      VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, region);
            }
            VkImageMemoryBarrier to_src = to_dst;
            to_src.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            to_src.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
            to_src.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            to_src.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            cmd.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                                to_src);
            cmd.CopyImageToBuffer(*image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, *download, regions);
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
            download.Invalidate();

            const u8* blocks = download.Mapped().data();
            auto& baseline = reference[bc3 ? 1 : 0];
            if (fused) {
                REQUIRE(baseline.size() == download_size);
                CHECK(std::memcmp(blocks, baseline.data(), baseline.size()) == 0);
            } else {
                baseline.assign(blocks, blocks + download_size);
            }
            size_t wrong = 0;
            for (const Expected& texels : expected) {
                const u64 size = BcBlocksSize(texels.width, texels.height, 1, block_bytes);
                std::vector<u8> decoded(texels.texels.size());
                VideoCommon::BufferImageCopy copy{};
                copy.image_subresource.num_layers = 1;
                copy.image_extent = {texels.width, texels.height, 1};
                copy.buffer_row_length = (texels.width + 3) / 4 * 4;
                VideoCommon::DecompressBCn(std::span<const u8>{blocks, static_cast<size_t>(size)},
                                           decoded, copy,
                                           bc3 ? PixelFormat::BC3_UNORM
                                               : PixelFormat::BC1_RGBA_UNORM);
                for (size_t i = 0; i < decoded.size(); i += 4) {
                    std::array<int, 4> want{texels.texels[i], texels.texels[i + 1],
                                            texels.texels[i + 2], texels.texels[i + 3]};
                    if (!bc3) {
                        want = want[3] < 128 ? std::array<int, 4>{0, 0, 0, 0}
                                             : std::array<int, 4>{want[0], want[1], want[2], 255};
                    }
                    for (u32 c = 0; c < 4; ++c) {
                        const int difference = std::abs(int(decoded[i + c]) - want[c]);
                        if (difference > (c == 3 ? 1 : 5)) {
                            if (wrong < 8) {
                                WARN("level " << texels.level << " layer " << texels.layer
                                              << " texel " << i / 4 % texels.width << ","
                                              << i / 4 / texels.width << " channel " << c
                                              << ": bc " << int(decoded[i + c]) << " expected "
                                              << want[c]);
                            }
                            ++wrong;
                        }
                    }
                }
                blocks += size;
            }
            REQUIRE(wrong == 0);
        }
    }
}

TEST_CASE("NVN ASTC stand-in: BC7 keeps every layer of every level of an array", "[nvn]") {
    auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    const Vulkan::Device& device = *vulkan->device;
    if (!BcGpuEncoder::Supported(device) || !BcGpuEncoder::SupportsBc7(device)) {
        SKIP("the device cannot run the BC7 encoder");
    }
    REQUIRE(SplitBcLayers(0, 0, 8, 341, 341).size() == 1);
    for (const bool opaque : {true, false}) {
        const std::vector<Rgba8Level> levels =
            MakeMipChain(341, 341, 8, [opaque](u32 x, u32 y, u32 layer) {
                std::array<u8, 4> texel = MaterialTexel(x, y, layer);
                texel[3] = opaque ? 255 : texel[3];
                return texel;
            });
        REQUIRE(levels.size() == 9);
        const char* const content = opaque ? "opaque" : "blend alpha";

        const GpuEncodeResult bc3 = EncodeOnGpu(device, levels, AstcStandin::Bc3, 0);
        for (u32 quality = 0; quality <= BC7_QUALITY_MAX; ++quality) {
            const GpuEncodeResult bc7 = EncodeOnGpu(device, levels, AstcStandin::Bc7, quality);
            double worst_rgb = 99.0;
            double worst_alpha = 99.0;
            for (u32 level = 0; level < levels.size(); ++level) {
                std::string line =
                    fmt::format("{} BC7 q{} level {} ({}x{}) RGB/alpha dB, BC3 in ():",
                                content, quality, level, levels[level].width,
                                levels[level].height);
                for (u32 layer = 0; layer < levels[level].layers; ++layer) {
                    const Psnr ours = LayerPsnr(levels[level], bc7.decoded[level], layer);
                    const Psnr theirs = LayerPsnr(levels[level], bc3.decoded[level], layer);
                    line += fmt::format(" {:.1f}/{:.1f} ({:.1f}/{:.1f})", ours.rgb, ours.alpha,
                                        theirs.rgb, theirs.alpha);
                    worst_rgb = (std::min)(worst_rgb, ours.rgb);
                    worst_alpha = (std::min)(worst_alpha, ours.alpha);
                    INFO("level " << level << " layer " << layer);
                    CHECK(ours.rgb >= (opaque ? 33.0 : 27.0));
                    CHECK(ours.alpha >= 28.0);
                    CHECK(ours.rgb >= theirs.rgb - 2.0);
                }
                WARN(line);
            }
            WARN(fmt::format("{} BC7 q{}: worst layer/level RGB {:.2f} dB, alpha {:.2f} dB",
                             content, quality, worst_rgb, worst_alpha));
        }
    }
}

TEST_CASE("NVN ASTC stand-in: BC7 keeps alpha cut-outs", "[nvn]") {
    auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    const Vulkan::Device& device = *vulkan->device;
    if (!BcGpuEncoder::Supported(device) || !BcGpuEncoder::SupportsBc7(device)) {
        SKIP("the device cannot run the BC7 encoder");
    }
    const std::vector<Rgba8Level> levels = MakeMipChain(213, 157, 3, CutoutTexel);
    const GpuEncodeResult bc3 = EncodeOnGpu(device, levels, AstcStandin::Bc3, 0);
    for (u32 quality = 0; quality <= BC7_QUALITY_MAX; ++quality) {
        const GpuEncodeResult bc7 = EncodeOnGpu(device, levels, AstcStandin::Bc7, quality);
        for (u32 level = 0; level < levels.size(); ++level) {
            const size_t ours = AlphaTestChanges(levels[level], bc7.decoded[level]);
            const size_t theirs = AlphaTestChanges(levels[level], bc3.decoded[level]);
            Psnr ours_psnr{99.0, 99.0};
            Psnr theirs_psnr{99.0, 99.0};
            for (u32 layer = 0; layer < levels[level].layers; ++layer) {
                const Psnr a = LayerPsnr(levels[level], bc7.decoded[level], layer);
                const Psnr b = LayerPsnr(levels[level], bc3.decoded[level], layer);
                ours_psnr = {(std::min)(ours_psnr.rgb, a.rgb),
                             (std::min)(ours_psnr.alpha, a.alpha)};
                theirs_psnr = {(std::min)(theirs_psnr.rgb, b.rgb),
                               (std::min)(theirs_psnr.alpha, b.alpha)};
            }
            WARN(fmt::format("cut-outs q{} level {} ({}x{}): alpha-test changes BC7 {} BC3 {}; "
                             "worst layer RGB/alpha dB BC7 {:.1f}/{:.1f} BC3 {:.1f}/{:.1f}",
                             quality, level, levels[level].width, levels[level].height, ours,
                             theirs, ours_psnr.rgb, ours_psnr.alpha, theirs_psnr.rgb,
                             theirs_psnr.alpha));
            INFO("level " << level);
            CHECK(ours == 0);
        }
    }
}

TEST_CASE("NVN ASTC stand-in: BC7 encode cost of a 1365x1365 terrain array chunk", "[.bc-encode-bench]") {
    auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    const Vulkan::Device& device = *vulkan->device;
    if (!BcGpuEncoder::Supported(device) || !BcGpuEncoder::SupportsBc7(device)) {
        SKIP("the device cannot run the BC7 encoder");
    }
    constexpr u32 LAYERS = 9;
    for (const bool smooth : {false, true}) {
        const std::vector<Rgba8Level> levels =
            MakeMipChain(1365, 1365, LAYERS, [smooth](u32 x, u32 y, u32 layer) {
                if (!smooth) {
                    return MaterialTexel(x, y, layer);
                }
                const double blend = Noise(layer * 31 + 5, x, y, 48.0);
                const double grain = Noise(layer, x, y, 9.0);
                return std::array<u8, 4>{Clamp8(60.0 + 120.0 * blend),
                                         Clamp8(110.0 - 40.0 * blend + 20.0 * grain),
                                         Clamp8(40.0 + 50.0 * blend), 255};
            });
        REQUIRE(levels.size() == 11);
        const char* const content = smooth ? "smooth" : "material";
        const auto report = [&](const char* name, const GpuEncodeResult& result) {
            const double per_layer = result.gpu_ms / LAYERS;
            WARN(fmt::format("{} {}: {:.1f} ms for 1365x1365x{} with 11 levels ({:.2f} ms per "
                             "layer, ~{:.0f} ms for 90 layers)",
                             content, name, result.gpu_ms, LAYERS, per_layer, per_layer * 90.0));
        };
        (void)EncodeOnGpu(device, levels, AstcStandin::Bc3, 0, false);
        report("BC3", EncodeOnGpu(device, levels, AstcStandin::Bc3, 0, false));
        for (u32 quality = 0; quality <= BC7_QUALITY_MAX; ++quality) {
            const GpuEncodeResult result =
                EncodeOnGpu(device, levels, AstcStandin::Bc7, quality, false);
            report(quality == 0 ? "BC7 q0" : (quality == 1 ? "BC7 q1" : "BC7 q2"), result);
        }
    }
}

namespace {

using Tegra::Texture::ASTC::Channels;

constexpr u32 COLOUR = 2;
constexpr u32 ALPHA = 1;

std::vector<u8> DecodeAstcBlocks(std::span<const u8> blocks, u32 bw, u32 bh) {
    const u32 count = static_cast<u32>(blocks.size() / 16);
    const u32 columns = (std::min)(count, 256u);
    const u32 rows = (count + columns - 1) / columns;
    std::vector<u8> padded(size_t{columns} * rows * 16, 0);
    std::memcpy(padded.data(), blocks.data(), size_t{count} * 16);
    std::vector<u8> texels(size_t{columns} * bw * rows * bh * 4);
    Tegra::Texture::ASTC::Decompress(padded, columns * bw, rows * bh, 1, bw, bh, texels, false);
    std::vector<u8> out(size_t{count} * bw * bh * 4);
    for (u32 i = 0; i < count; ++i) {
        const u32 row = i / columns;
        const u32 column = i % columns;
        for (u32 y = 0; y < bh; ++y) {
            std::memcpy(&out[(size_t{i} * bw * bh + size_t{y} * bw) * 4],
                        &texels[((size_t{row} * bh + y) * columns * bw + size_t{column} * bw) * 4],
                        size_t{bw} * 4);
        }
    }
    return out;
}

u32 TexelChannels(std::span<const u8> texels) {
    u32 found = 0;
    for (size_t i = 0; i + 4 <= texels.size(); i += 4) {
        if (texels[i] != texels[i + 1] || texels[i + 1] != texels[i + 2]) {
            found |= COLOUR;
        }
        if (texels[i + 3] != 255) {
            found |= ALPHA;
        }
    }
    return found;
}

std::array<u8, 16> RandomBlock(std::mt19937& random, u32 variant) {
    constexpr std::array<u32, 4> LUMINANCE{0, 1, 4, 5};
    std::array<u8, 16> block;
    for (u8& byte : block) {
        byte = static_cast<u8>(random());
    }
    u32 low;
    std::memcpy(&low, block.data(), sizeof(low));
    switch (variant % 5) {
    case 0:
        break;
    case 1:
        low = (low & ~(0x3u << 11) & ~(0xFu << 13)) | (LUMINANCE[random() % 4] << 13);
        break;
    case 2:
        low = (low & ~(0x3u << 11) & ~(0x3Fu << 23)) | ((1 + random() % 3) << 11) |
              (LUMINANCE[random() % 4] << 25);
        break;
    case 3:
        low = (low & ~(0x3u << 11)) | ((1 + random() % 3) << 11);
        if (((low >> 23) & 3) == 0) {
            low |= 1u << 23;
        }
        break;
    default: {
        const u16 l = static_cast<u16>(random());
        std::array<u16, 4> rgba{l, l, l, 0xFFFF};
        if (random() % 2 != 0) {
            rgba[random() % 3] = static_cast<u16>(random());
        }
        if (random() % 2 != 0) {
            rgba[3] = static_cast<u16>(random());
        }
        return VoidExtentBlock(rgba);
    }
    }
    std::memcpy(block.data(), &low, sizeof(low));
    return block;
}

std::array<u8, 16> BlockWithMode(std::mt19937& random, u32 mode, u32 cem) {
    std::array<u8, 16> block;
    for (u8& byte : block) {
        byte = static_cast<u8>(random());
    }
    u32 low;
    std::memcpy(&low, block.data(), sizeof(low));
    low = (low & ~0x1FFFFu) | mode | (cem << 13);
    std::memcpy(block.data(), &low, sizeof(low));
    return block;
}

u32 FindPlainMode(u32 bw, u32 bh) {
    std::mt19937 random(99);
    for (u32 mode = 0; mode < 2048; ++mode) {
        std::vector<u8> blocks;
        for (u32 i = 0; i < 8; ++i) {
            for (const u32 cem : {0u, 8u}) {
                const auto block = BlockWithMode(random, mode, cem);
                blocks.insert(blocks.end(), block.begin(), block.end());
            }
        }
        const std::vector<u8> texels = DecodeAstcBlocks(blocks, bw, bh);
        const size_t per_block = size_t{bw} * bh * 4;
        bool plain = true;
        for (u32 i = 0; i < 16 && plain; ++i) {
            const std::span<const u8> one{&texels[i * per_block], per_block};
            const u32 found = TexelChannels(one);
            plain = i % 2 == 0 ? found == 0 : found == COLOUR;
        }
        if (plain) {
            return mode;
        }
    }
    return 0;
}

std::vector<u8> Repeat(const std::array<u8, 16>& block, size_t count) {
    std::vector<u8> result(count * 16);
    for (size_t i = 0; i < count; ++i) {
        std::memcpy(&result[i * 16], block.data(), 16);
    }
    return result;
}

Channels Classify(std::span<const u8> data, u32 bw = 8, u32 bh = 8, bool* empty = nullptr) {
    return Tegra::Texture::ASTC::ClassifyChannels(data, bw, bh, empty);
}

u8 Swizzled(const std::array<u8, 4>& rgba, VkComponentSwizzle swizzle, u32 component) {
    switch (swizzle) {
    case VK_COMPONENT_SWIZZLE_ZERO:
        return 0;
    case VK_COMPONENT_SWIZZLE_ONE:
        return 255;
    case VK_COMPONENT_SWIZZLE_R:
        return rgba[0];
    case VK_COMPONENT_SWIZZLE_G:
        return rgba[1];
    case VK_COMPONENT_SWIZZLE_B:
        return rgba[2];
    case VK_COMPONENT_SWIZZLE_A:
        return rgba[3];
    default:
        return rgba[component];
    }
}

std::array<u8, 4> GreyTexel(u32 x, u32 y, u32 layer, bool alpha) {
    const std::array<u8, 4> material = MaterialTexel(x, y, layer);
    const u8 l = static_cast<u8>((material[0] * 3 + material[1] * 6 + material[2] + 5) / 10);
    return {l, l, l, alpha ? material[3] : u8{255}};
}

std::vector<u32> LoadSpirv(const char* path) {
    std::ifstream file(path, std::ios::binary);
    const std::string text{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
    std::vector<u32> words;
    if (text.size() >= 4 && static_cast<u8>(text[0]) == 0x03 && static_cast<u8>(text[1]) == 0x02 &&
        static_cast<u8>(text[2]) == 0x23 && static_cast<u8>(text[3]) == 0x07) {
        words.resize(text.size() / 4);
        std::memcpy(words.data(), text.data(), words.size() * 4);
        return words;
    }
    for (size_t at = text.find("0x"); at != std::string::npos; at = text.find("0x", at + 2)) {
        if (at + 10 <= text.size()) {
            words.push_back(static_cast<u32>(std::stoul(text.substr(at + 2, 8), nullptr, 16)));
        }
    }
    return words;
}

}

TEST_CASE("NVN smart BC: the classifier never claims fewer channels than the CPU decoder gives",
          "[nvn]") {
    std::mt19937 random(2026);
    for (const auto& [bw, bh] : {std::pair{4u, 4u}, std::pair{6u, 6u}, std::pair{8u, 8u},
                                 std::pair{10u, 8u}, std::pair{12u, 12u}}) {
        constexpr u32 COUNT = 30000;
        std::vector<u8> blocks;
        blocks.reserve(COUNT * 16);
        for (u32 i = 0; i < COUNT; ++i) {
            const auto block = RandomBlock(random, i);
            blocks.insert(blocks.end(), block.begin(), block.end());
        }
        const std::vector<u8> texels = DecodeAstcBlocks(blocks, bw, bh);
        const size_t per_block = size_t{bw} * bh * 4;
        std::array<u32, 4> classes{};
        u32 wrong = 0;
        for (u32 i = 0; i < COUNT; ++i) {
            const Channels channels = Classify({&blocks[i * 16], 16}, bw, bh);
            const u32 decoded = TexelChannels({&texels[i * per_block], per_block});
            ++classes[static_cast<size_t>(channels)];
            if ((decoded & ~static_cast<u32>(channels)) != 0) {
                if (wrong++ < 8) {
                    WARN(fmt::format("{}x{} block {} variant {}: classified {}, decodes to {}", bw,
                                     bh, i, i % 5, static_cast<int>(channels), decoded));
                }
            }
        }
        WARN(fmt::format("{}x{}: {} random blocks: L {}, LA {}, RGB {}, RGBA {}", bw, bh, COUNT,
                         classes[0], classes[1], classes[2], classes[3]));
        INFO(bw << "x" << bh);
        CHECK(wrong == 0);
        for (const u32 count : classes) {
            CHECK(count >= 100);
        }
    }
}

TEST_CASE("NVN smart BC: classes of hand-built blocks, mixed textures, padding and the early exit",
          "[nvn]") {
    const auto grey = VoidExtentBlock({0x8000, 0x8000, 0x8000, 0xFFFF});
    const auto grey_alpha = VoidExtentBlock({0x8000, 0x8000, 0x8000, 0x4000});
    const auto colour = VoidExtentBlock({0x8000, 0x8001, 0x8000, 0xFFFF});
    const auto colour_alpha = VoidExtentBlock({0x1000, 0x8000, 0xF000, 0xFFFE});
    REQUIRE(Classify(grey) == Channels::Luminance);
    REQUIRE(Classify(grey_alpha) == Channels::LuminanceAlpha);
    REQUIRE(Classify(colour) == Channels::Rgb);
    REQUIRE(Classify(colour_alpha) == Channels::Rgba);
    auto hdr = grey;
    hdr[1] |= 0x02;
    REQUIRE(Classify(hdr) == Channels::Rgba);
    auto reserved = grey;
    reserved[1] &= ~0x0C;
    REQUIRE(Classify(reserved) == Channels::Rgba);
    REQUIRE(Tegra::Texture::ASTC::IsOpaque(reserved));

    auto bounded_grey = grey;
    constexpr u64 finite_extent = 0xDFC | (u64{1} << 25) | (u64{1} << 51);
    std::memcpy(bounded_grey.data(), &finite_extent, sizeof(finite_extent));
    CHECK(Classify(bounded_grey) == Channels::Luminance);
    auto invalid_extent = bounded_grey;
    invalid_extent[1] |= 0x20;
    CHECK(Classify(invalid_extent) == Channels::Rgba);
    CHECK(TexelChannels(DecodeAstcBlocks(invalid_extent, 4, 4)) == COLOUR);

    for (const auto& [bw, bh] : {std::pair{4u, 4u}, std::pair{8u, 8u}, std::pair{12u, 12u}}) {
        const u32 mode = FindPlainMode(bw, bh);
        INFO(bw << "x" << bh << " block mode " << mode);
        REQUIRE(mode != 0);
        std::mt19937 random(bw * 31 + bh);
        constexpr std::array<Channels, 16> EXPECTED{
            Channels::Luminance, Channels::Luminance,      Channels::Rgba, Channels::Rgba,
            Channels::LuminanceAlpha, Channels::LuminanceAlpha, Channels::Rgb, Channels::Rgba,
            Channels::Rgb,       Channels::Rgb,            Channels::Rgba, Channels::Rgba,
            Channels::Rgba,      Channels::Rgba,           Channels::Rgba, Channels::Rgba,
        };
        for (u32 cem = 0; cem < 16; ++cem) {
            for (u32 i = 0; i < 16; ++i) {
                const auto block = BlockWithMode(random, mode, cem);
                const Channels channels = Classify(block, bw, bh);
                INFO("CEM " << cem);
                CHECK(channels == EXPECTED[cem]);
                const std::vector<u8> texels = DecodeAstcBlocks(block, bw, bh);
                CHECK((TexelChannels(texels) & ~static_cast<u32>(channels)) == 0);
            }
        }
    }

    constexpr std::array<u8, 16> wide_grid{4};
    CHECK(Classify(wide_grid, 12, 12) == Channels::Luminance);
    CHECK(Classify(wide_grid, 4, 4) == Channels::Rgba);
    const auto big = DecodeAstcBlocks(wide_grid, 12, 12);
    const auto small = DecodeAstcBlocks(wide_grid, 4, 4);
    constexpr std::array<u8, 4> BLACK{0, 0, 0, 255};
    constexpr std::array<u8, 4> MAGENTA{255, 0, 255, 255};
    for (size_t i = 0; i < big.size(); i += BLACK.size()) {
        REQUIRE(std::equal(BLACK.begin(), BLACK.end(), big.begin() + i));
    }
    for (size_t i = 0; i < small.size(); i += MAGENTA.size()) {
        REQUIRE(std::equal(MAGENTA.begin(), MAGENTA.end(), small.begin() + i));
    }

    const auto join = [](std::initializer_list<std::array<u8, 16>> blocks) {
        std::vector<u8> data;
        for (const auto& block : blocks) {
            data.insert(data.end(), block.begin(), block.end());
        }
        return data;
    };
    CHECK(Classify(join({grey, grey, grey_alpha})) == Channels::LuminanceAlpha);
    CHECK(Classify(join({grey, colour, grey})) == Channels::Rgb);
    CHECK(Classify(join({grey_alpha, colour})) == Channels::Rgba);
    CHECK(Classify(join({colour, grey_alpha, grey})) == Channels::Rgba);

    const std::array<u8, 16> zero{};
    const auto padding = DecodeAstcBlocks(zero, 4, 4);
    CHECK(std::ranges::all_of(padding, [](u8 channel) { return channel == 0; }));
    bool empty = false;
    CHECK(Classify(join({zero, zero, zero}), 8, 8, &empty) == Channels::Luminance);
    CHECK(empty);
    CHECK(Classify(join({zero, grey, zero}), 8, 8, &empty) == Channels::Luminance);
    CHECK_FALSE(empty);
    CHECK(Classify(join({colour, zero}), 8, 8, &empty) == Channels::Rgb);
    CHECK_FALSE(empty);
    auto error = zero;
    error[9] = 1;
    CHECK(Classify(join({grey, error}), 8, 8, &empty) == Channels::Rgba);

    const size_t blocks = (size_t{64} << 20) / 16;
    const std::vector<u8> grey_texture = Repeat(grey, blocks);
    std::vector<u8> colour_texture = Repeat(colour, blocks);
    std::mt19937 random(5);
    const u32 mode = FindPlainMode(8, 8);
    for (size_t i = 0; i < blocks; i += 3) {
        const auto block = BlockWithMode(random, mode, i % 2 == 0 ? 8 : 0);
        std::memcpy(&colour_texture[i * 16], block.data(), 16);
    }
    std::vector<u8> early = grey_texture;
    std::memcpy(early.data() + 16, colour_alpha.data(), 16);
    const auto time = [](const std::vector<u8>& data, Channels& channels) {
        const auto begin = std::chrono::steady_clock::now();
        channels = Classify(data);
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin)
            .count();
    };
    Channels channels{};
    (void)time(grey_texture, channels);
    const double grey_ms = time(grey_texture, channels);
    CHECK(channels == Channels::Luminance);
    const double colour_ms = time(colour_texture, channels);
    CHECK(channels == Channels::Rgb);
    const double early_ms = time(early, channels);
    CHECK(channels == Channels::Rgba);
    const auto opaque_begin = std::chrono::steady_clock::now();
    const bool opaque = Tegra::Texture::ASTC::IsOpaque(colour_texture);
    const double opaque_ms = std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - opaque_begin)
                                 .count();
    CHECK(opaque);
    WARN(fmt::format("classifier: 64 MiB of ASTC: grey void extents {:.1f} ms ({:.3f} ms/MiB), "
                     "colour blocks {:.1f} ms ({:.3f} ms/MiB), IsOpaque on the same {:.1f} ms; "
                     "RGBA in block 2: {:.4f} ms",
                     grey_ms, grey_ms / 64.0, colour_ms, colour_ms / 64.0, opaque_ms, early_ms));
    CHECK(early_ms * 20.0 < grey_ms);
}

TEST_CASE("NVN smart BC: IsOpaque answers as before", "[nvn]") {
    constexpr u64 BASE_HASH = 0x5ecccc9c77e1788full;
    constexpr u32 BASE_OPAQUE = 125266;
    std::mt19937 random(77);
    std::vector<u8> corpus;
    constexpr u32 COUNT = 200000;
    corpus.reserve(COUNT * 16);
    for (u32 i = 0; i < COUNT; ++i) {
        const auto block = RandomBlock(random, i);
        corpus.insert(corpus.end(), block.begin(), block.end());
    }
    u64 hash = 0xcbf29ce484222325ull;
    u32 opaque = 0;
    const auto note = [&](bool answer) {
        hash = (hash ^ (answer ? 1u : 0u)) * 0x100000001b3ull;
        opaque += answer ? 1 : 0;
    };
    for (u32 i = 0; i < COUNT; ++i) {
        note(Tegra::Texture::ASTC::IsOpaque(std::span<const u8>{&corpus[i * 16], 16}));
    }
    for (u32 run = 0; run < COUNT / 8; ++run) {
        note(Tegra::Texture::ASTC::IsOpaque(std::span<const u8>{&corpus[run * 8 * 16], 8 * 16}));
    }
    WARN(fmt::format("IsOpaque: {} of {} answers opaque, hash {:#018x}", opaque,
                     COUNT + COUNT / 8, hash));
    CHECK(opaque == BASE_OPAQUE);
    CHECK(hash == BASE_HASH);
}

TEST_CASE("NVN smart BC: switches, formats and views", "[nvn]") {
    const SmartBc on = ParseSmartBc(AstcStandin::Bc3, true, nullptr, nullptr, nullptr, nullptr);
    REQUIRE((on.enabled && on.bc1 && on.bc45 && !on.refine));
    const SmartBc setting_off =
        ParseSmartBc(AstcStandin::Bc3, false, nullptr, nullptr, nullptr, nullptr);
    REQUIRE_FALSE((setting_off.enabled || setting_off.bc1 || setting_off.bc45));
    for (const AstcStandin other : {AstcStandin::Rgba8, AstcStandin::Bc1, AstcStandin::Bc7}) {
        const SmartBc off = ParseSmartBc(other, true, nullptr, nullptr, nullptr, nullptr);
        REQUIRE_FALSE((off.enabled || off.bc1 || off.bc45 || off.refine));
    }
    REQUIRE_FALSE(ParseSmartBc(AstcStandin::Bc3, true, "0", nullptr, nullptr, nullptr).enabled);
    REQUIRE(ParseSmartBc(AstcStandin::Bc3, false, "1", nullptr, nullptr, nullptr).enabled);
    const SmartBc all_off = ParseSmartBc(AstcStandin::Bc3, true, "0", "1", "1", "1");
    REQUIRE_FALSE((all_off.enabled || all_off.bc1 || all_off.bc45 || all_off.refine));
    REQUIRE(SmartBcName(all_off) == "off");
    const SmartBc no_bc1 = ParseSmartBc(AstcStandin::Bc3, true, "1", "0", nullptr, nullptr);
    REQUIRE((no_bc1.enabled && !no_bc1.bc1 && no_bc1.bc45 && !no_bc1.refine));
    const SmartBc no_bc45 = ParseSmartBc(AstcStandin::Bc3, true, nullptr, nullptr, "0", nullptr);
    REQUIRE((no_bc45.bc1 && !no_bc45.bc45));
    const SmartBc refined = ParseSmartBc(AstcStandin::Bc3, true, nullptr, nullptr, nullptr, "1");
    REQUIRE((refined.bc1 && refined.bc45 && refined.refine));
    REQUIRE(SmartBcName(on) == "on (BC1, BC4/BC5)");
    REQUIRE(SmartBcName(refined) == "on (BC1, BC4/BC5, refined endpoints)");

    using C = Channels;
    using S = AstcStandin;
    REQUIRE(SmartStandinFor(C::Luminance, false, on) == S::Bc4);
    REQUIRE(SmartStandinFor(C::LuminanceAlpha, false, on) == S::Bc5);
    REQUIRE(SmartStandinFor(C::Rgb, false, on) == S::Bc1);
    REQUIRE(SmartStandinFor(C::Rgba, false, on) == S::Bc3);
    REQUIRE(SmartStandinFor(C::Luminance, true, on) == S::Bc1);
    REQUIRE(SmartStandinFor(C::LuminanceAlpha, true, on) == S::Bc3);
    REQUIRE(SmartStandinFor(C::Rgb, true, on) == S::Bc1);
    REQUIRE(SmartStandinFor(C::Luminance, false, no_bc45) == S::Bc1);
    REQUIRE(SmartStandinFor(C::LuminanceAlpha, false, no_bc45) == S::Bc3);
    REQUIRE(SmartStandinFor(C::Rgb, false, no_bc1) == S::Bc3);
    REQUIRE(SmartStandinFor(C::Luminance, false, no_bc1) == S::Bc4);
    for (const C c : {C::Luminance, C::LuminanceAlpha, C::Rgb, C::Rgba}) {
        REQUIRE(SmartStandinFor(c, false, all_off) == S::Bc3);
    }
    REQUIRE(StandinHolds(S::Bc4, C::Luminance));
    REQUIRE_FALSE(StandinHolds(S::Bc4, C::LuminanceAlpha));
    REQUIRE_FALSE(StandinHolds(S::Bc4, C::Rgb));
    REQUIRE(StandinHolds(S::Bc5, C::LuminanceAlpha));
    REQUIRE_FALSE(StandinHolds(S::Bc5, C::Rgb));
    REQUIRE(StandinHolds(S::Bc1, C::Rgb));
    REQUIRE(StandinHolds(S::Bc1, C::Luminance));
    REQUIRE_FALSE(StandinHolds(S::Bc1, C::LuminanceAlpha));
    REQUIRE_FALSE(StandinHolds(S::Bc1, C::Rgba));
    REQUIRE(StandinHolds(S::Bc3, C::Rgba));

    const HostFormat unorm = AstcRgba8StandIn(PixelFormat::ASTC_2D_8X8_UNORM, false);
    const HostFormat srgb = AstcRgba8StandIn(PixelFormat::ASTC_2D_8X8_SRGB, true);
    const HostFormat bc4 = ToBcStandin(unorm, S::Bc4);
    const HostFormat bc5 = ToBcStandin(unorm, S::Bc5);
    REQUIRE(bc4.format == VK_FORMAT_BC4_UNORM_BLOCK);
    REQUIRE(bc5.format == VK_FORMAT_BC5_UNORM_BLOCK);
    REQUIRE((bc4.bc_standin && !bc4.attachable && !bc4.storage));
    REQUIRE(BcStandinOf(bc4) == S::Bc4);
    REQUIRE(BcStandinOf(bc5) == S::Bc5);
    REQUIRE(BcStandinBlockBytes(bc4) == 8);
    REQUIRE(BcStandinBlockBytes(bc5) == 16);
    REQUIRE(ToBcStandin(srgb, S::Bc4).format == VK_FORMAT_BC1_RGBA_SRGB_BLOCK);
    REQUIRE(ToBcStandin(srgb, S::Bc5).format == VK_FORMAT_BC3_SRGB_BLOCK);
    REQUIRE(ToBcStandin(ToBcStandin(unorm, S::Bc3), S::Bc4).format == VK_FORMAT_BC4_UNORM_BLOCK);
    REQUIRE(ToBcStandin(bc4, S::Bc3).format == VK_FORMAT_BC3_UNORM_BLOCK);
    REQUIRE(std::string{AstcStandinName(S::Bc4)} == "BC4");
    REQUIRE(std::string{AstcStandinName(S::Bc5)} == "BC5");

    REQUIRE(ViewsBcStandin(VK_FORMAT_BC4_UNORM_BLOCK, VK_FORMAT_BC4_UNORM_BLOCK));
    REQUIRE(ViewsBcStandin(VK_FORMAT_BC5_UNORM_BLOCK, VK_FORMAT_BC5_UNORM_BLOCK));
    REQUIRE_FALSE(ViewsBcStandin(VK_FORMAT_BC4_UNORM_BLOCK, VK_FORMAT_BC5_UNORM_BLOCK));
    REQUIRE_FALSE(ViewsBcStandin(VK_FORMAT_BC3_UNORM_BLOCK, VK_FORMAT_BC5_UNORM_BLOCK));
    REQUIRE_FALSE(ViewsBcStandin(VK_FORMAT_UNDEFINED, VK_FORMAT_BC4_UNORM_BLOCK));
    REQUIRE(StandinViewFormat(unorm, bc4) == VK_FORMAT_BC4_UNORM_BLOCK);
    REQUIRE(StandinViewFormat(unorm, bc5) == VK_FORMAT_BC5_UNORM_BLOCK);
    REQUIRE(StandinViewFormat(srgb, bc4) == VK_FORMAT_UNDEFINED);
    const HostFormat bc1 = ToBcStandin(unorm, S::Bc1);
    REQUIRE(StandinViewFormat(srgb, bc1) == VK_FORMAT_BC1_RGBA_SRGB_BLOCK);
    REQUIRE(StandinViewFormat(unorm, ToBcStandin(srgb, S::Bc3)) == VK_FORMAT_BC3_UNORM_BLOCK);
    REQUIRE(StandinViewFormat(srgb, ToBcStandin(unorm, S::Bc7)) == VK_FORMAT_BC7_SRGB_BLOCK);

    REQUIRE(BcBlocksOf(S::Bc1, true) == BcBlocks::Bc1Opaque);
    REQUIRE(BcBlocksOf(S::Bc1, false) == BcBlocks::Bc1);
    REQUIRE(BcBlocksOf(S::Bc3, true) == BcBlocks::Bc3);
    REQUIRE(BcBlocksOf(S::Bc4, true) == BcBlocks::Bc4);
    REQUIRE(BcBlocksOf(S::Bc5, true) == BcBlocks::Bc5);
}

TEST_CASE("NVN smart BC: BC4/BC5 view swizzles read what the RGBA8 stand-in gives", "[nvn]") {
    constexpr std::array<VkComponentSwizzle, 7> CHOICES{
        VK_COMPONENT_SWIZZLE_R,    VK_COMPONENT_SWIZZLE_G,   VK_COMPONENT_SWIZZLE_B,
        VK_COMPONENT_SWIZZLE_A,    VK_COMPONENT_SWIZZLE_ZERO, VK_COMPONENT_SWIZZLE_ONE,
        VK_COMPONENT_SWIZZLE_IDENTITY,
    };
    constexpr u8 L = 77;
    constexpr u8 A = 201;
    u32 checked = 0;
    u32 wrong = 0;
    for (u32 index = 0; index < 7 * 7 * 7 * 7; ++index) {
        const std::array<VkComponentSwizzle, 4> guest{CHOICES[index % 7], CHOICES[index / 7 % 7],
                                                      CHOICES[index / 49 % 7],
                                                      CHOICES[index / 343 % 7]};
        for (const AstcStandin kind : {AstcStandin::Bc4, AstcStandin::Bc5}) {
            const bool alpha = kind == AstcStandin::Bc5;
            const std::array<u8, 4> rgba8{L, L, L, alpha ? A : u8{255}};
            const std::array<u8, 4> bc{L, alpha ? A : u8{0}, 0, 255};
            const std::array<VkComponentSwizzle, 4> composed = ComposeStandinSwizzle(guest, kind);
            for (u32 c = 0; c < 4; ++c) {
                ++checked;
                if (Swizzled(rgba8, guest[c], c) != Swizzled(bc, composed[c], c)) {
                    ++wrong;
                }
                CHECK(composed[c] != VK_COMPONENT_SWIZZLE_IDENTITY);
            }
        }
        for (const AstcStandin kind : {AstcStandin::Bc1, AstcStandin::Bc3, AstcStandin::Bc7}) {
            CHECK(ComposeStandinSwizzle(guest, kind) == guest);
        }
    }
    WARN(fmt::format("view swizzles: {} components of {} guest swizzles checked", checked,
                     7 * 7 * 7 * 7));
    CHECK(wrong == 0);
}

TEST_CASE("NVN smart BC: BC4, BC5 and BC1 against BC3 on every layer of every level", "[nvn]") {
    auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    const Vulkan::Device& device = *vulkan->device;
    if (!BcGpuEncoder::SupportsBc45(device)) {
        SKIP("the device cannot run the BC encoder into BC4/BC5");
    }
    const SmartEncode smart{.smart = true, .refine = true};
    const auto table = [](const char* name, const std::vector<Rgba8Level>& levels,
                          const GpuEncodeResult& ours, const GpuEncodeResult& theirs,
                          double tolerance, bool alpha_too) {
        double mean_gain = 0.0;
        u32 samples = 0;
        for (u32 level = 0; level < levels.size(); ++level) {
            std::string line = fmt::format("{} level {} ({}x{}) L{} dB, BC3 in ():", name, level,
                                           levels[level].width, levels[level].height,
                                           alpha_too ? "/A" : "");
            for (u32 layer = 0; layer < levels[level].layers; ++layer) {
                const Psnr a = LayerPsnr(levels[level], ours.decoded[level], layer);
                const Psnr b = LayerPsnr(levels[level], theirs.decoded[level], layer);
                line += alpha_too ? fmt::format(" {:.1f}/{:.1f} ({:.1f}/{:.1f})", a.rgb, a.alpha,
                                                b.rgb, b.alpha)
                                  : fmt::format(" {:.1f} ({:.1f})", a.rgb, b.rgb);
                INFO(name << " level " << level << " layer " << layer);
                CHECK(a.rgb >= b.rgb - tolerance);
                if (alpha_too) {
                    CHECK(a.alpha >= b.alpha - 0.01);
                }
                mean_gain += (std::min)(a.rgb, 60.0) - (std::min)(b.rgb, 60.0);
                ++samples;
            }
            WARN(line);
        }
        WARN(fmt::format("{}: mean gain over BC3 {:.2f} dB (capped at 60 dB)", name,
                         mean_gain / samples));
    };

    const std::vector<Rgba8Level> grey =
        MakeMipChain(341, 341, 8, [](u32 x, u32 y, u32 l) { return GreyTexel(x, y, l, false); });
    const GpuEncodeResult grey_bc3 = EncodeOnGpu(device, grey, AstcStandin::Bc3, 0);
    const GpuEncodeResult grey_bc4 = EncodeOnGpu(device, grey, AstcStandin::Bc4, 0, true, smart);
    table("grey BC4", grey, grey_bc4, grey_bc3, 0.0, false);
    for (const Rgba8Level& level : grey_bc4.decoded) {
        for (size_t i = 3; i < level.texels.size(); i += 4) {
            REQUIRE(level.texels[i] == 255);
        }
    }

    const std::vector<Rgba8Level> grey_alpha =
        MakeMipChain(341, 341, 8, [](u32 x, u32 y, u32 l) { return GreyTexel(x, y, l, true); });
    const GpuEncodeResult la_bc3 = EncodeOnGpu(device, grey_alpha, AstcStandin::Bc3, 0);
    const GpuEncodeResult la_bc5 =
        EncodeOnGpu(device, grey_alpha, AstcStandin::Bc5, 0, true, smart);
    table("grey+alpha BC5", grey_alpha, la_bc5, la_bc3, 0.0, true);

    const std::vector<Rgba8Level> opaque = MakeMipChain(341, 341, 8, [](u32 x, u32 y, u32 l) {
        std::array<u8, 4> texel = MaterialTexel(x, y, l);
        texel[3] = 255;
        return texel;
    });
    const GpuEncodeResult rgb_bc3 = EncodeOnGpu(device, opaque, AstcStandin::Bc3, 0);
    const GpuEncodeResult rgb_bc1 = EncodeOnGpu(device, opaque, AstcStandin::Bc1, 0, true, smart);
    table("opaque BC1", opaque, rgb_bc1, rgb_bc3, 0.25, false);
    size_t not_opaque = 0;
    for (const Rgba8Level& level : rgb_bc1.decoded) {
        for (size_t i = 3; i < level.texels.size(); i += 4) {
            not_opaque += level.texels[i] != 255 ? 1 : 0;
        }
    }
    CHECK(not_opaque == 0);
    const GpuEncodeResult grey_bc1 = EncodeOnGpu(device, grey, AstcStandin::Bc1, 0, true, smart);
    table("grey BC1", grey, grey_bc1, grey_bc3, 0.25, false);
}

TEST_CASE("NVN smart BC: refined BC1/BC3 endpoints against the box fit", "[nvn]") {
    auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    const Vulkan::Device& device = *vulkan->device;
    if (!BcGpuEncoder::Supported(device)) {
        SKIP("the device cannot run the BC encoder");
    }
    const SmartEncode refined{.smart = true, .refine = true};
    for (const u32 content : {0u, 1u, 2u}) {
        const char* const name = content == 0 ? "opaque material"
                                 : content == 1 ? "blend material"
                                                : "smooth";
        const std::vector<Rgba8Level> levels =
            MakeMipChain(341, 341, 8, [content](u32 x, u32 y, u32 layer) {
                if (content == 2) {
                    const double blend = Noise(layer * 31 + 5, x, y, 48.0);
                    const double grain = Noise(layer, x, y, 9.0);
                    return std::array<u8, 4>{Clamp8(60.0 + 120.0 * blend),
                                             Clamp8(110.0 - 40.0 * blend + 20.0 * grain),
                                             Clamp8(40.0 + 50.0 * blend), 255};
                }
                std::array<u8, 4> texel = MaterialTexel(x, y, layer);
                texel[3] = content == 0 ? 255 : texel[3];
                return texel;
            });
        const GpuEncodeResult old_fit = EncodeOnGpu(device, levels, AstcStandin::Bc3, 0);
        const GpuEncodeResult new_fit =
            EncodeOnGpu(device, levels, AstcStandin::Bc3, 0, true, refined);
        double gain = 0.0;
        double worst = 99.0;
        u32 samples = 0;
        for (u32 level = 0; level < levels.size(); ++level) {
            std::string line = fmt::format("{} BC3 level {} ({}x{}) RGB dB refined (box):", name,
                                           level, levels[level].width, levels[level].height);
            for (u32 layer = 0; layer < levels[level].layers; ++layer) {
                const Psnr a = LayerPsnr(levels[level], new_fit.decoded[level], layer);
                const Psnr b = LayerPsnr(levels[level], old_fit.decoded[level], layer);
                line += fmt::format(" {:.2f} ({:.2f})", a.rgb, b.rgb);
                INFO(name << " level " << level << " layer " << layer);
                CHECK(a.rgb >= b.rgb - 0.25);
                CHECK(a.alpha == b.alpha);
                gain += (std::min)(a.rgb, 60.0) - (std::min)(b.rgb, 60.0);
                worst = (std::min)(worst, a.rgb - b.rgb);
                ++samples;
            }
            WARN(line);
        }
        WARN(fmt::format("{}: refined endpoints {:+.2f} dB RGB on average over {} layer/levels "
                         "(least {:+.2f} dB)",
                         name, gain / samples, samples, worst));
    }
}

TEST_CASE("NVN smart BC: encode cost of a 1365x1365 terrain array chunk per format", "[.bc-encode-bench]") {
    auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    const Vulkan::Device& device = *vulkan->device;
    if (!BcGpuEncoder::SupportsBc45(device)) {
        SKIP("the device cannot run the BC encoder into BC4/BC5");
    }
    constexpr u32 LAYERS = 9;
    const std::vector<Rgba8Level> levels = MakeMipChain(1365, 1365, LAYERS, MaterialTexel);
    REQUIRE(levels.size() == 11);
    const SmartEncode smart{.smart = true, .refine = true};
    struct Run {
        const char* name;
        AstcStandin kind;
        bool smart;
    };
    constexpr std::array<Run, 6> RUNS{{
        {"BC3 (box fit, as today)", AstcStandin::Bc3, false},
        {"BC3 refined", AstcStandin::Bc3, true},
        {"BC1 refined", AstcStandin::Bc1, true},
        {"BC1 (box fit)", AstcStandin::Bc1, false},
        {"BC4", AstcStandin::Bc4, true},
        {"BC5", AstcStandin::Bc5, true},
    }};
    (void)EncodeOnGpu(device, levels, AstcStandin::Bc3, 0, false);
    std::array<double, RUNS.size()> per_layer{};
    for (size_t i = 0; i < RUNS.size(); ++i) {
        double best = 1e9;
        for (u32 repeat = 0; repeat < 3; ++repeat) {
            const GpuEncodeResult result = EncodeOnGpu(device, levels, RUNS[i].kind, 0, false,
                                                       RUNS[i].smart ? smart : SmartEncode{});
            best = (std::min)(best, result.gpu_ms / LAYERS);
        }
        per_layer[i] = best;
        WARN(fmt::format("{}: {:.3f} ms per 1365x1365 layer with 11 levels ({:.1f}x BC3; ~{:.0f} "
                         "ms for 90 layers)",
                         RUNS[i].name, best, best / per_layer[0], best * 90.0));
    }
    CHECK(per_layer[1] <= per_layer[0] * 3.5);
}

TEST_CASE("NVN smart BC: the emulated path's BC1/BC3 blocks are those of another build", "[nvn]") {
    const char* const path = std::getenv("EDEN_TEST_BC_ENCODER_BASE_SPV");
    if (path == nullptr) {
        SKIP("EDEN_TEST_BC_ENCODER_BASE_SPV is not set");
    }
    const std::vector<u32> base = LoadSpirv(path);
    REQUIRE(base.size() > 5);
    REQUIRE(base[0] == 0x07230203);
    auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    const Vulkan::Device& device = *vulkan->device;
    if (!BcGpuEncoder::Supported(device)) {
        SKIP("the device cannot run the BC encoder");
    }
    const std::vector<std::vector<Rgba8Level>> inputs{
        MakeMipChain(341, 341, 8, MaterialTexel),
        MakeMipChain(213, 157, 3, CutoutTexel),
        MakeMipChain(130, 70, 2, [](u32 x, u32 y, u32 l) { return GreyTexel(x, y, l, true); }),
    };
    size_t compared = 0;
    for (size_t input = 0; input < inputs.size(); ++input) {
        for (const AstcStandin kind : {AstcStandin::Bc1, AstcStandin::Bc3}) {
            const GpuEncodeResult ours = EncodeOnGpu(device, inputs[input], kind, 0, false,
                                                     SmartEncode{.keep_blocks = true});
            const GpuEncodeResult theirs = EncodeOnGpu(
                device, inputs[input], kind, 0, false,
                SmartEncode{.spirv = base, .keep_blocks = true});
            INFO("input " << input << " " << AstcStandinName(kind));
            REQUIRE(ours.blocks.size() == theirs.blocks.size());
            size_t differing = 0;
            for (size_t i = 0; i < ours.blocks.size(); ++i) {
                differing += ours.blocks[i] != theirs.blocks[i] ? 1 : 0;
            }
            CHECK(differing == 0);
            compared += ours.blocks.size();
        }
    }
    WARN(fmt::format("emulated-path BC1/BC3: {} bytes of blocks compared with {}", compared, path));
}
