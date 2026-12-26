// SPDX-FileCopyrightText: Copyright 2026 Vortex727 (FUKKO)
// SPDX-License-Identifier: GPL-3.0-or-later


#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <map>
#include <memory>
#include <numeric>
#include <mutex>
#include <optional>
#include <random>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "common/diag_request.h"
#include "common/dynamic_library.h"
#include "common/game_presets.h"
#include "common/scope_exit.h"
#include "common/settings.h"
#include "core/frontend/emu_window.h"
#include "tests/temp_path.h"
#include "video_core/nvn/state_layouts.h"
#include "video_core/load_progress.h"
#include "video_core/native_tensor_programs.h"
#include "video_core/pipeline_cache_files.h"
#include "video_core/shader_environment.h"
#include "video_core/shader_notify.h"
#include "video_core/renderer_vulkan/nvn/nvn_pipeline_cache.h"
#include "video_core/renderer_vulkan/nvn/nvn_format.h"
#include "video_core/renderer_vulkan/nvn/nvn_discovery_writer.h"
#include "video_core/renderer_vulkan/nvn/nvn_pipeline_discovery.h"
#include "video_core/renderer_vulkan/nvn/nvn_movie_network.h"
#include "video_core/renderer_vulkan/nvn/nvn_program_warmup.h"
#include "video_core/renderer_vulkan/nvn/nvn_recipe_schedule.h"
#include "video_core/renderer_vulkan/nvn/nvn_pipeline_disk.h"
#include "video_core/renderer_vulkan/nvn/nvn_pipeline_state.h"
#include "video_core/renderer_vulkan/vk_pipeline_library.h"
#include "video_core/vulkan_common/vulkan_device.h"
#include "video_core/vulkan_common/vulkan_instance.h"
#include "video_core/vulkan_common/vulkan_library.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"
#include "tests/nvn/vulkan_fixture.h"

namespace {

namespace VC = VideoCommon::Nvn;
namespace Disk = Vulkan::Nvn::Disk;
using NvnTest::HeadlessVulkan;
using NvnTest::MakeHeadlessVulkan;
using Vulkan::Nvn::GraphicsFixedState;
using Vulkan::Nvn::HashProgramStage;
using Vulkan::Nvn::PipelineBase;
using Vulkan::Nvn::PipelineCache;
using Vulkan::Nvn::PipelineCacheOptions;
using Vulkan::Nvn::RenderPassKey;
using Vulkan::Nvn::TextureInfo;
using Vulkan::Nvn::TextureOracle;
using Vulkan::Nvn::TextureQuery;


std::vector<u8> PatternBytes(size_t size, u8 seed) {
    std::vector<u8> bytes(size);
    for (size_t i = 0; i < size; ++i) {
        bytes[i] = static_cast<u8>(seed + i * 7);
    }
    return bytes;
}

u64 HashOf(const std::vector<u8>& control, const std::vector<u8>& code) {
    return HashProgramStage(control, code);
}


VC::DescriptorLayout MakeLayout() {
    VC::DescriptorLayout layout;
    layout.binding_count = 9;
    layout.uses_rescaling_uniform = true;
    layout.uses_render_area = true;
    layout.uses_raw_global_memory = true;
    layout.stores_raw_global_memory = true;
    layout.raw_stores_written_through = true;
    layout.requires_guest_warp = true;
    layout.unsupported_count = 1;

    VC::DescriptorBinding a;
    a.binding = 2;
    a.kind = VC::DescriptorKind::CombinedImageSampler;
    a.role = VC::DescriptorRole::Texture;
    a.count = 3;
    a.slot = 5;
    a.storage_source = VC::StorageSource::None;
    a.storage_bank = 0;
    a.storage_offset = 0;
    a.stage = VC::ShaderStage::Fragment;
    a.stage_mask = 1u << static_cast<u32>(VC::ShaderStage::Fragment);
    a.texture = {VC::HandleSource::Combined, 7, 2, 0x48};
    a.sampler = {VC::HandleSource::SeparateSampler, 3, 2, 0x568};
    a.type = Shader::TextureType::ColorArray2D;
    a.image_format = Shader::ImageFormat::Typeless;
    a.is_depth = true;
    a.is_multisample = false;
    a.is_integer = true;
    a.is_written = false;
    a.is_read = true;
    a.supported = true;

    VC::DescriptorBinding b;
    b.binding = 7;
    b.kind = VC::DescriptorKind::StorageBuffer;
    b.role = VC::DescriptorRole::StorageBuffer;
    b.count = 1;
    b.slot = 9;
    b.storage_source = VC::StorageSource::UniformBufferWord;
    b.storage_bank = 4;
    b.storage_offset = 0x30;
    b.stage = VC::ShaderStage::Vertex;
    b.stage_mask = 1;
    b.texture = {VC::HandleSource::UniformBuffer, 1, 3, 0x10};
    b.sampler = {};
    b.type = Shader::TextureType::Buffer;
    b.image_format = Shader::ImageFormat::R32G32B32A32_UINT;
    b.is_multisample = true;
    b.is_written = true;
    b.is_atomic_target = true;
    b.is_raw_global_table = true;
    b.supported = false;
    b.issue = "uniform-buffer word pair not supported";
    b.storage_index = 3;
    a.texture = {VC::HandleSource::Program, 0, 0, 0};
    a.handle_program = {5u, 4u, 0x88u, 1u};

    layout.bindings = {a, b};
    return layout;
}

void RequireSameHandle(const VC::HandleRef& x, const VC::HandleRef& y) {
    REQUIRE(x.source == y.source);
    REQUIRE(x.slot == y.slot);
    REQUIRE(x.bank == y.bank);
    REQUIRE(x.byte_offset == y.byte_offset);
}

void RequireSameLayout(const VC::DescriptorLayout& x, const VC::DescriptorLayout& y) {
    REQUIRE(x.binding_count == y.binding_count);
    REQUIRE(x.uses_rescaling_uniform == y.uses_rescaling_uniform);
    REQUIRE(x.uses_render_area == y.uses_render_area);
    REQUIRE(x.uses_raw_global_memory == y.uses_raw_global_memory);
    REQUIRE(x.stores_raw_global_memory == y.stores_raw_global_memory);
    REQUIRE(x.raw_stores_written_through == y.raw_stores_written_through);
    REQUIRE(x.requires_guest_warp == y.requires_guest_warp);
    REQUIRE(x.uses_bindless_table == y.uses_bindless_table);
    REQUIRE(x.bindless_types_mask == y.bindless_types_mask);
    REQUIRE(x.unsupported_count == y.unsupported_count);
    REQUIRE(x.bindings.size() == y.bindings.size());
    for (size_t i = 0; i < x.bindings.size(); ++i) {
        const VC::DescriptorBinding& p = x.bindings[i];
        const VC::DescriptorBinding& q = y.bindings[i];
        REQUIRE(p.binding == q.binding);
        REQUIRE(p.kind == q.kind);
        REQUIRE(p.role == q.role);
        REQUIRE(p.count == q.count);
        REQUIRE(p.slot == q.slot);
        REQUIRE(p.storage_source == q.storage_source);
        REQUIRE(p.storage_bank == q.storage_bank);
        REQUIRE(p.storage_offset == q.storage_offset);
        REQUIRE(p.storage_index == q.storage_index);
        REQUIRE(p.handle_program == q.handle_program);
        REQUIRE(p.stage == q.stage);
        REQUIRE(p.stage_mask == q.stage_mask);
        RequireSameHandle(p.texture, q.texture);
        RequireSameHandle(p.sampler, q.sampler);
        REQUIRE(p.type == q.type);
        REQUIRE(p.image_format == q.image_format);
        REQUIRE(p.is_depth == q.is_depth);
        REQUIRE(p.is_multisample == q.is_multisample);
        REQUIRE(p.is_integer == q.is_integer);
        REQUIRE(p.is_written == q.is_written);
        REQUIRE(p.is_read == q.is_read);
        REQUIRE(p.supported == q.supported);
        REQUIRE(p.is_atomic_target == q.is_atomic_target);
        REQUIRE(p.is_raw_global_table == q.is_raw_global_table);
        REQUIRE(p.issue == q.issue);
    }
}

std::vector<TextureQuery> MakeQueries() {
    TextureQuery a;
    a.stage = 1;
    a.record = {.bank = 2, .offset = 0x168, .storage_image = true};
    a.info = {Shader::TextureType::ColorCube, Shader::TexturePixelFormat::R8_UINT, true};
    TextureQuery b;
    b.stage = 0;
    b.record = {3, 0x10};
    b.info = {Shader::TextureType::Color3D, Shader::TexturePixelFormat::A2B10G10R10_UNORM, false};
    return {a, b};
}

Disk::ShaderRecord MakeShader(u32 stage, u64 program_hash, size_t words) {
    Disk::ShaderRecord record;
    record.id = Disk::MakeContentId(stage, program_hash, 0x1234, 0x5678);
    record.stage = stage;
    record.program_hash = program_hash;
    record.flags = Disk::SHADER_STORES_VIEWPORT_INDEX;
    record.attributes_read = 0x0000'0F0Fu;
    record.input_types = 0xE400'0000'00E4'0039ULL;
    record.outputs_written = 0b101;
    record.workgroup_size = {8, 4, 2};
    record.shared_memory_size = 1024;
    record.has_program_constants = true;
    record.program_constants = {1, 2, 3, 0xDEADBEEF};
    record.spirv.resize(words);
    for (size_t i = 0; i < words; ++i) {
        record.spirv[i] = static_cast<u32>(i * 2654435761u);
    }
    record.spirv[0] = 0x07230203;
    record.layout = MakeLayout();
    record.queries = MakeQueries();
    return record;
}

void RequireSameShader(const Disk::ShaderRecord& x, const Disk::ShaderRecord& y) {
    REQUIRE(x.id == y.id);
    REQUIRE(x.stage == y.stage);
    REQUIRE(x.program_hash == y.program_hash);
    REQUIRE(x.flags == y.flags);
    REQUIRE(x.attributes_read == y.attributes_read);
    REQUIRE(x.input_types == y.input_types);
    REQUIRE(x.outputs_written == y.outputs_written);
    REQUIRE(x.workgroup_size == y.workgroup_size);
    REQUIRE(x.shared_memory_size == y.shared_memory_size);
    REQUIRE(x.has_program_constants == y.has_program_constants);
    REQUIRE(x.program_constants == y.program_constants);
    REQUIRE(x.spirv == y.spirv);
    RequireSameLayout(x.layout, y.layout);
    REQUIRE(x.queries.size() == y.queries.size());
    for (size_t i = 0; i < x.queries.size(); ++i) {
        REQUIRE(x.queries[i].stage == y.queries[i].stage);
        REQUIRE(x.queries[i].record.bank == y.queries[i].record.bank);
        REQUIRE(x.queries[i].record.offset == y.queries[i].record.offset);
        REQUIRE(x.queries[i].record.storage_image == y.queries[i].record.storage_image);
        REQUIRE(x.queries[i].info.type == y.queries[i].info.type);
        REQUIRE(x.queries[i].info.format == y.queries[i].info.format);
        REQUIRE(x.queries[i].info.is_integer == y.queries[i].info.is_integer);
    }
}

Disk::GraphicsPipelineRecord MakeGraphics(const Disk::ContentId& vertex,
                                          const Disk::ContentId& fragment) {
    Disk::GraphicsPipelineRecord record;
    std::memset(&record.state, 0, sizeof(record.state));
    record.state.topology = 4;
    record.state.polygon = 0x25;
    record.state.color = 0x8300;
    record.state.channel_mask = 0xFFFF'FFFFu;
    record.state.sample_mask = 0xFFFF'FFFFu;
    record.state.depth_stencil = 0x1234'5678'9ABCull;
    record.state.blend[3] = 0xFEDCBA987ull;
    record.state.attributes[0] = 0x25 | (16u << 8);
    record.state.stream_stride[0] = 32;
    record.state.stream_divisor[1] = 4;
    record.state.vertex_types[0] = 2;
    record.state.vertex_types[7] = 5;
    record.shaders[0] = vertex;
    record.shaders[1] = fragment;
    record.targets.color = {37, 0, 43, 0, 0, 0, 0, 0};
    record.targets.depth = 126;
    record.targets.samples = 4;
    record.push_constant_size = 44;
    record.viewport_count = 16;
    return record;
}

Disk::ComputePipelineRecord MakeCompute(const Disk::ContentId& shader) {
    Disk::ComputePipelineRecord record;
    record.shader = shader;
    record.push_constant_size = 44;
    record.environment_flags = 3;
    record.local_memory_size = 64;
    record.shared_memory_size = 2048;
    record.compute_layout.uniform_offset = 0x10;
    record.compute_layout.uniform_count = 2;
    record.compute_layout.storage_offset = 0x30;
    record.compute_layout.storage_count = 1;
    record.compute_layout.texture_offset = 0x40;
    record.compute_layout.texture_count = 3;
    record.compute_layout.separate_texture_offset = 0x58;
    record.compute_layout.separate_texture_count = 4;
    record.compute_layout.separate_sampler_offset = 0x78;
    record.compute_layout.separate_sampler_count = 5;
    record.compute_layout.image_offset = 0x58;
    record.compute_layout.image_count = 1;
    record.compute_layout.end_offset = 0x60;
    record.compute_layout.declared_total = 0x60;
    record.compute_layout.total_matches = true;
    return record;
}

Disk::Header MakeHeader() {
    Disk::Header header;
    header.revision = "test-revision-1";
    header.translation_key = "test-translation-key-1";
    header.vendor_id = 0x10DE;
    header.device_id = 0x2B85;
    header.driver_version = 0x1234;
    header.cache_uuid_hash = 0xABCDEF;
    header.profile_hash = 0x555;
    return header;
}

struct FileImage {
    std::vector<u8> bytes;
    std::vector<size_t> record_ends;
    size_t header_size{};
    Disk::ShaderRecord vertex;
    Disk::ShaderRecord fragment;
    Disk::ShaderRecord compute_shader;
    Disk::GraphicsPipelineRecord graphics;
    Disk::ComputePipelineRecord compute;
};

FileImage MakeImage(const Disk::Header& header) {
    FileImage image;
    image.vertex = MakeShader(0, 0x1111, 40);
    image.fragment = MakeShader(1, 0x2222, 200);
    image.compute_shader = MakeShader(5, 0x3333, 64);
    image.graphics = MakeGraphics(image.vertex.id, image.fragment.id);
    image.compute = MakeCompute(image.compute_shader.id);
    image.bytes = Disk::EncodeHeader(header);
    image.header_size = image.bytes.size();
    const auto append = [&image](const std::vector<u8>& record) {
        image.bytes.insert(image.bytes.end(), record.begin(), record.end());
        image.record_ends.push_back(image.bytes.size());
    };
    append(Disk::EncodeShader(image.vertex));
    append(Disk::EncodeShader(image.fragment));
    append(Disk::EncodeGraphicsPipeline(image.graphics));
    append(Disk::EncodeShader(image.compute_shader));
    append(Disk::EncodeComputePipeline(image.compute));
    return image;
}

size_t CountContents(const Disk::Contents& contents) {
    return contents.shaders.size() + contents.graphics.size() + contents.compute.size();
}

struct TempDirectory {
    TempDirectory() {
        path = Tests::UniqueTempPath("nvn_pipeline_cache_test");
        std::filesystem::create_directories(path);
    }
    ~TempDirectory() {
        std::error_code error;
        std::filesystem::remove_all(path, error);
    }
    std::filesystem::path path;
};

void WriteBytes(const std::filesystem::path& path, std::span<const u8> bytes) {
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    file.write(reinterpret_cast<const char*>(bytes.data()),
               static_cast<std::streamsize>(bytes.size()));
}


class FakeOracle final : public TextureOracle {
public:
    TextureInfo Query(u32 stage, const VC::NvnHandleRecord& record) const override {
        ++queries;
        if (stage == last_stage && record.bank == last_bank && record.offset == last_offset) {
            return answer;
        }
        return {};
    }
    u32 last_stage{};
    u32 last_bank{};
    u32 last_offset{};
    TextureInfo answer{};
    mutable int queries{};
};

}

TEST_CASE("HashProgramStage depends on code and the hashed control bytes only", "[nvn]") {
    const std::vector<u8> control = PatternBytes(0x100, 3);
    const std::vector<u8> code = PatternBytes(0x200, 9);
    const u64 base = HashOf(control, code);
    REQUIRE(base != 0);

    SECTION("unused bytes are ignored for graphics stages") {
        auto changed = control;
        for (const size_t offset : {size_t{0x48}, size_t{0x4F}, size_t{0x6C}, size_t{0xFF}}) {
            changed[offset] ^= 0xFF;
        }
        REQUIRE(HashOf(changed, code) == base);
        REQUIRE(HashOf(std::vector<u8>(control.begin(), control.begin() + 0x6C), code) == base);
    }
    SECTION("the register count matters") {
        auto changed = control;
        changed[0x4c] ^= 1;
        REQUIRE(HashOf(changed, code) != base);
    }
    SECTION("the compute fields at +0x50..+0x6b matter") {
        for (const size_t offset : {size_t{0x50}, size_t{0x53}, size_t{0x58}, size_t{0x5F}, size_t{0x63},
                                    size_t{0x64}, size_t{0x67}, size_t{0x6B}}) {
            auto changed = control;
            changed[offset] ^= 0x01;
            REQUIRE(HashOf(changed, code) != base);
        }
    }
    SECTION("the u32 at +0x30 is ignored") {
        for (size_t offset = 0x30; offset < 0x34; ++offset) {
            auto changed = control;
            changed[offset] ^= 0xA5;
            REQUIRE(HashOf(changed, code) == base);
        }
    }
    SECTION("neighbouring control bytes matter") {
        for (const size_t offset : {size_t{0}, size_t{0x2F}, size_t{0x34}, size_t{0x47}}) {
            auto changed = control;
            changed[offset] ^= 0x01;
            REQUIRE(HashOf(changed, code) != base);
        }
    }
    SECTION("the code matters") {
        auto changed = code;
        changed.back() ^= 1;
        REQUIRE(HashOf(control, changed) != base);
        changed = code;
        changed.push_back(0);
        REQUIRE(HashOf(control, changed) != base);
    }
    SECTION("never zero, never crashes on short input") {
        REQUIRE(HashOf({}, {}) != 0);
        REQUIRE(HashOf(PatternBytes(0x31, 1), {}) != 0);
        REQUIRE(HashOf(PatternBytes(0x30, 1), code) != 0);
        REQUIRE(HashOf(PatternBytes(0x33, 1), code) != HashOf(PatternBytes(0x30, 1), code));
    }
}

TEST_CASE("Shader cache identity includes the compute driver bank layout",
          "[nvn][shader-refresh]") {
    std::vector<u8> control(VC::ComputeControlBytes, 0);
    control[0x56] = static_cast<u8>(VC::ShaderStage::Compute);
    const std::vector<u8> code = PatternBytes(0x100, 9);
    const u64 base = HashOf(control, code);
    for (const size_t offset : {0xa9, 0xb1, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xba, 0xbb}) {
        INFO("control offset " << offset);
        auto changed = control;
        changed[offset] = 1;
        CHECK(HashOf(changed, code) != base);
    }
    CHECK(HashOf(std::vector<u8>(control.begin(), control.begin() + 0x6c), code) != base);
}

TEST_CASE("Vulkan cache removal includes NVN caches and preserves other files",
          "[nvn][shader-refresh]") {
    for (const std::string_view name :
         {"vulkan.bin", "vulkan_pipelines.bin", "vulkan.mythos.bin", "vulkan_pipelines.mythos.bin",
          "nvn_pipelines.bin", "nvn_pipelines.vkcache", "nvn_pipelines.k0123456789abcdef.bin",
          "nvn_pipelines.2b7551f137ab.bin"}) {
        INFO(name);
        CHECK(VideoCommon::IsVulkanPipelineCacheFile(name));
    }
    for (const std::string_view name :
         {"opengl.bin", "nvn_pipelines.bin.backup", "nvn_pipelines_backup.bin", "unrelated.bin"}) {
        INFO(name);
        CHECK_FALSE(VideoCommon::IsVulkanPipelineCacheFile(name));
    }
}

TEST_CASE("MaySkipUnbuiltDraw follows the emulated path's async skip rule", "[nvn]") {
    using Vulkan::Nvn::MaySkipUnbuiltDraw;
    static_assert(!MaySkipUnbuiltDraw(true, true, 1000, false));
    static_assert(!MaySkipUnbuiltDraw(true, false, 1000, false));
    static_assert(MaySkipUnbuiltDraw(false, true, 0, false));
    static_assert(MaySkipUnbuiltDraw(false, true, 3, false));
    static_assert(!MaySkipUnbuiltDraw(false, false, 0, false));
    static_assert(!MaySkipUnbuiltDraw(false, false, 1, false));
    static_assert(!MaySkipUnbuiltDraw(false, false, 6, false));
    static_assert(MaySkipUnbuiltDraw(false, false, 7, false));
    static_assert(!MaySkipUnbuiltDraw(false, true, 1000, true));
    SUCCEED();
}

TEST_CASE("ShadesEarlierDepth finds opaque draws that rely on a depth pre-pass", "[nvn]") {
    using VideoCommon::Nvn::ColorState;
    using VideoCommon::Nvn::DepthStencilState;
    const auto state = [](u64 test, u64 write, u64 func, u32 blend) {
        Vulkan::Nvn::GraphicsFixedState out{};
        out.channel_mask = 0xffffffff;
        out.color = ColorState::WithBlendEnableMask(0, blend);
        out.depth_stencil = DepthStencilState::WithDepthTestEnable(0, test);
        out.depth_stencil = DepthStencilState::WithDepthWriteEnable(out.depth_stencil, write);
        out.depth_stencil = DepthStencilState::WithDepthFunc(out.depth_stencil, func);
        return out;
    };
    constexpr u64 LESS = VideoCommon::Nvn::STATE_DEPTH_FUNC_LESS;
    constexpr u64 EQUAL = LESS + 1;
    CHECK(Vulkan::Nvn::ShadesEarlierDepth(state(1, 0, EQUAL, 0)));
    CHECK_FALSE(Vulkan::Nvn::ShadesEarlierDepth(state(1, 0, EQUAL, 1)));
    CHECK_FALSE(Vulkan::Nvn::ShadesEarlierDepth(state(1, 1, EQUAL, 0)));
    CHECK_FALSE(Vulkan::Nvn::ShadesEarlierDepth(state(0, 0, EQUAL, 0)));
    CHECK_FALSE(Vulkan::Nvn::ShadesEarlierDepth(state(1, 0, LESS, 0)));
    auto depth_only = state(1, 0, EQUAL, 0);
    depth_only.channel_mask = 0;
    CHECK_FALSE(Vulkan::Nvn::ShadesEarlierDepth(depth_only));
}

TEST_CASE("StoresGlobalMemory reads the DoesGlobalStore bit of each present stage's header",
          "[nvn]") {
    const std::vector<u8> control(0x100, 0);
    std::vector<u8> plain(0x50, 0);
    plain[1] = 0x04;
    std::vector<u8> storing = plain;
    storing[2] = 0x01;
    const std::vector<u8> short_code(3, 0xFF);

    Vulkan::Nvn::GraphicsRequest request;
    request.stages[0] = {1, &control, &plain};
    REQUIRE_FALSE(StoresGlobalMemory(request));
    request.stages[1] = {2, &control, &storing};
    REQUIRE(StoresGlobalMemory(request));
    request.stages[1].hash = 0;
    REQUIRE_FALSE(StoresGlobalMemory(request));
    std::vector<u8> others = plain;
    others[0] = 0xFF;
    others[1] = 0xFF;
    others[2] = 0xFE;
    others[3] = 0xFF;
    request.stages[1] = {2, &control, &others};
    REQUIRE_FALSE(StoresGlobalMemory(request));
    request.stages[1] = {2, &control, &short_code};
    REQUIRE_FALSE(StoresGlobalMemory(request));
}

TEST_CASE("Descriptor layout serialization round trip", "[nvn]") {
    const VC::DescriptorLayout layout = MakeLayout();
    const std::vector<u8> bytes = Disk::SerializeDescriptorLayout(layout);
    REQUIRE(!bytes.empty());

    VC::DescriptorLayout decoded;
    REQUIRE(Disk::DeserializeDescriptorLayout(bytes, decoded));
    RequireSameLayout(layout, decoded);

    SECTION("an empty layout") {
        const VC::DescriptorLayout empty;
        VC::DescriptorLayout out = layout;
        REQUIRE(Disk::DeserializeDescriptorLayout(Disk::SerializeDescriptorLayout(empty), out));
        RequireSameLayout(empty, out);
    }
    SECTION("every strict prefix is rejected") {
        for (size_t size = 0; size < bytes.size(); ++size) {
            VC::DescriptorLayout out;
            REQUIRE_FALSE(Disk::DeserializeDescriptorLayout(
                std::span<const u8>{bytes.data(), size}, out));
        }
    }
    SECTION("trailing bytes are rejected") {
        auto longer = bytes;
        longer.push_back(0);
        VC::DescriptorLayout out;
        REQUIRE_FALSE(Disk::DeserializeDescriptorLayout(longer, out));
    }
    SECTION("a binding count the input cannot hold is rejected without allocating it") {
        auto garbage = bytes;
        const u32 huge = 0x7FFF'FFFFu;
        std::memcpy(garbage.data() + 11, &huge, sizeof(huge));
        VC::DescriptorLayout out;
        REQUIRE_FALSE(Disk::DeserializeDescriptorLayout(garbage, out));
    }
    SECTION("single-byte garbage never crashes") {
        for (size_t i = 0; i < bytes.size(); ++i) {
            auto garbage = bytes;
            garbage[i] = static_cast<u8>(garbage[i] ^ 0xFF);
            VC::DescriptorLayout out;
            (void)Disk::DeserializeDescriptorLayout(garbage, out);
        }
    }
    SECTION("bindless_types_mask round trip and legacy fallback") {
        VC::DescriptorLayout with_mask = layout;
        with_mask.uses_bindless_table = true;
        with_mask.bindless_types_mask = 0x15u;
        const std::vector<u8> encoded = Disk::SerializeDescriptorLayout(with_mask);
        VC::DescriptorLayout roundtrip;
        REQUIRE(Disk::DeserializeDescriptorLayout(encoded, roundtrip));
        RequireSameLayout(with_mask, roundtrip);

        VC::DescriptorLayout legacy = layout;
        legacy.uses_bindless_table = true;
        legacy.bindless_types_mask = 0u;
        const std::vector<u8> legacy_bytes = Disk::SerializeDescriptorLayout(legacy);
        VC::DescriptorLayout legacy_decoded;
        REQUIRE(Disk::DeserializeDescriptorLayout(legacy_bytes, legacy_decoded));
        REQUIRE(legacy_decoded.uses_bindless_table);
        REQUIRE(legacy_decoded.bindless_types_mask == ~u32{0});
    }
}

TEST_CASE("Disk cache records round trip", "[nvn]") {
    const Disk::Header header = MakeHeader();
    const FileImage image = MakeImage(header);

    Disk::Contents contents;
    const Disk::LoadResult result = Disk::Parse(image.bytes, header, contents);
    REQUIRE(result.status == Disk::LoadStatus::Loaded);
    REQUIRE_FALSE(result.HasBadTail());
    REQUIRE(result.valid_bytes == image.bytes.size());
    REQUIRE(result.records == 5);
    REQUIRE(contents.shaders.size() == 3);
    REQUIRE(contents.graphics.size() == 1);
    REQUIRE(contents.compute.size() == 1);

    RequireSameShader(contents.shaders[0], image.vertex);
    RequireSameShader(contents.shaders[1], image.fragment);
    RequireSameShader(contents.shaders[2], image.compute_shader);

    const Disk::GraphicsPipelineRecord& graphics = contents.graphics[0];
    REQUIRE(graphics.shaders == image.graphics.shaders);
    REQUIRE(std::memcmp(&graphics.state, &image.graphics.state, sizeof(GraphicsFixedState)) == 0);
    REQUIRE(graphics.targets == image.graphics.targets);
    REQUIRE(graphics.push_constant_size == 44);
    REQUIRE(graphics.viewport_count == 16);

    const Disk::ComputePipelineRecord& compute = contents.compute[0];
    REQUIRE(compute.shader == image.compute.shader);
    REQUIRE(compute.environment_flags == 3);
    REQUIRE(compute.local_memory_size == 64);
    REQUIRE(compute.shared_memory_size == 2048);
    REQUIRE(compute.compute_layout.uniform_offset == 0x10);
    REQUIRE(compute.compute_layout.image_count == 1);
    REQUIRE(compute.compute_layout.separate_texture_count == 4);
    REQUIRE(compute.compute_layout.separate_sampler_offset == 0x78);
    REQUIRE(compute.compute_layout.separate_sampler_count == 5);
    REQUIRE(compute.compute_layout.total_matches);
    REQUIRE(compute.compute_layout.declared_total == 0x60);
}

TEST_CASE("Disk cache survives truncation at every byte offset", "[nvn]") {
    const Disk::Header header = MakeHeader();
    const FileImage image = MakeImage(header);
    for (size_t size = 0; size <= image.bytes.size(); ++size) {
        Disk::Contents contents;
        const Disk::LoadResult result =
            Disk::Parse(std::span<const u8>{image.bytes.data(), size}, header, contents);
        if (size == 0) {
            REQUIRE(result.status == Disk::LoadStatus::Missing);
            continue;
        }
        if (size < image.header_size) {
            REQUIRE(result.status == Disk::LoadStatus::Rejected);
            REQUIRE(CountContents(contents) == 0);
            continue;
        }
        REQUIRE(result.status == Disk::LoadStatus::Loaded);
        size_t complete = 0;
        size_t valid = image.header_size;
        for (const size_t end : image.record_ends) {
            if (end <= size) {
                ++complete;
                valid = end;
            }
        }
        REQUIRE(result.records == complete);
        REQUIRE(result.valid_bytes == valid);
        REQUIRE(result.HasBadTail() == (valid != size));
    }
}

TEST_CASE("Disk cache keeps the valid prefix when a record is damaged", "[nvn]") {
    const Disk::Header header = MakeHeader();
    const FileImage image = MakeImage(header);

    size_t start = image.header_size;
    for (size_t record = 0; record < image.record_ends.size(); ++record) {
        const size_t end = image.record_ends[record];
        for (size_t offset = start; offset < end; ++offset) {
            auto damaged = image.bytes;
            damaged[offset] ^= 0x40;
            Disk::Contents contents;
            const Disk::LoadResult result = Disk::Parse(damaged, header, contents);
            REQUIRE(result.status == Disk::LoadStatus::Loaded);
            REQUIRE(result.records == record);
            REQUIRE(result.valid_bytes == start);
            REQUIRE(result.HasBadTail());
            REQUIRE_FALSE(result.reason.empty());
        }
        start = end;
    }
}

TEST_CASE("Disk cache rejects a damaged or foreign header", "[nvn]") {
    const Disk::Header header = MakeHeader();
    const FileImage image = MakeImage(header);

    SECTION("a flipped byte anywhere in the header") {
        for (size_t offset = 0; offset < image.header_size; ++offset) {
            auto damaged = image.bytes;
            damaged[offset] ^= 0x01;
            Disk::Contents contents;
            const Disk::LoadResult result = Disk::Parse(damaged, header, contents);
            REQUIRE(result.status == Disk::LoadStatus::Rejected);
            REQUIRE(CountContents(contents) == 0);
        }
    }
    SECTION("garbage") {
        std::vector<u8> garbage(512);
        std::mt19937 random(7);
        for (u8& byte : garbage) {
            byte = static_cast<u8>(random());
        }
        Disk::Contents contents;
        REQUIRE(Disk::Parse(garbage, header, contents).status == Disk::LoadStatus::Rejected);
        REQUIRE(CountContents(contents) == 0);
    }
    SECTION("another build revision with the same translation key is accepted") {
        Disk::Header other = header;
        other.revision = "another-build";
        Disk::Contents expected;
        REQUIRE(Disk::Parse(image.bytes, header, expected).status == Disk::LoadStatus::Loaded);
        REQUIRE(CountContents(expected) > 0);
        Disk::Contents contents;
        const auto result = Disk::Parse(image.bytes, other, contents);
        REQUIRE(result.status == Disk::LoadStatus::Loaded);
        REQUIRE(CountContents(contents) == CountContents(expected));
    }
    SECTION("another translation key is rejected whatever the revision") {
        Disk::Header other = header;
        other.translation_key = "test-translation-key-2";
        Disk::Contents contents;
        const auto result = Disk::Parse(image.bytes, other, contents);
        REQUIRE(result.status == Disk::LoadStatus::Rejected);
        REQUIRE(result.reason.find("translation inputs") != std::string::npos);
        REQUIRE(CountContents(contents) == 0);
        other.revision = header.revision + "-other";
        REQUIRE(Disk::Parse(image.bytes, other, contents).status == Disk::LoadStatus::Rejected);
        REQUIRE(CountContents(contents) == 0);
    }
    SECTION("another device, driver, pipeline-cache uuid or profile") {
        const auto rejected = [&](const Disk::Header& other) {
            Disk::Contents contents;
            const auto result = Disk::Parse(image.bytes, other, contents);
            return result.status == Disk::LoadStatus::Rejected && CountContents(contents) == 0;
        };
        Disk::Header other = header;
        other.vendor_id ^= 1;
        REQUIRE(rejected(other));
        other = header;
        other.device_id ^= 1;
        REQUIRE(rejected(other));
        other = header;
        other.driver_version ^= 1;
        REQUIRE(rejected(other));
        other = header;
        other.cache_uuid_hash ^= 1;
        REQUIRE(rejected(other));
        other = header;
        other.profile_hash ^= 1;
        REQUIRE(rejected(other));
    }
    SECTION("another format version (valid checksum)") {
        auto other_version = image.bytes;
        const u32 version = Disk::FORMAT_VERSION + 1;
        std::memcpy(other_version.data() + 8, &version, sizeof(version));
        const u32 crc = Disk::Crc32(std::span<const u8>{other_version.data(), image.header_size - 4});
        std::memcpy(other_version.data() + image.header_size - 4, &crc, sizeof(crc));
        Disk::Contents contents;
        const auto result = Disk::Parse(other_version, header, contents);
        REQUIRE(result.status == Disk::LoadStatus::Rejected);
        REQUIRE(CountContents(contents) == 0);
    }
}

TEST_CASE("Disk cache file helpers append, cut a bad tail and replace rejected files", "[nvn]") {
    TempDirectory directory;
    const auto path = directory.path / "nvn_pipelines.bin";
    const Disk::Header header = MakeHeader();
    const FileImage image = MakeImage(header);

    SECTION("missing file") {
        Disk::Contents contents;
        const auto result = Disk::LoadFile(path, header, contents);
        REQUIRE(result.status == Disk::LoadStatus::Missing);
        REQUIRE(Disk::PrepareFile(path, header, result));
        Disk::Contents again;
        const auto reloaded = Disk::LoadFile(path, header, again);
        REQUIRE(reloaded.status == Disk::LoadStatus::Loaded);
        REQUIRE(reloaded.records == 0);
    }
    SECTION("append after a cut tail") {
        auto damaged = image.bytes;
        damaged.insert(damaged.end(), {1, 2, 3, 4, 5, 6, 7});
        WriteBytes(path, damaged);
        Disk::Contents contents;
        const auto result = Disk::LoadFile(path, header, contents);
        REQUIRE(result.status == Disk::LoadStatus::Loaded);
        REQUIRE(result.HasBadTail());
        REQUIRE(result.records == 5);
        REQUIRE(Disk::PrepareFile(path, header, result));
        {
            Disk::Appender appender;
            REQUIRE(appender.Open(path));
            REQUIRE(appender.Append(Disk::EncodeShader(image.vertex)));
        }
        Disk::Contents again;
        const auto reloaded = Disk::LoadFile(path, header, again);
        REQUIRE(reloaded.status == Disk::LoadStatus::Loaded);
        REQUIRE_FALSE(reloaded.HasBadTail());
        REQUIRE(reloaded.records == 6);
        REQUIRE(again.shaders.size() == 4);
    }
    SECTION("rejected file is replaced by a fresh one") {
        Disk::Header other = header;
        other.translation_key = "old-translation-key";
        const FileImage old_image = MakeImage(other);
        WriteBytes(path, old_image.bytes);
        Disk::Contents contents;
        const auto result = Disk::LoadFile(path, header, contents);
        REQUIRE(result.status == Disk::LoadStatus::Rejected);
        REQUIRE(Disk::PrepareFile(path, header, result));
        Disk::Contents again;
        const auto reloaded = Disk::LoadFile(path, header, again);
        REQUIRE(reloaded.status == Disk::LoadStatus::Loaded);
        REQUIRE(reloaded.records == 0);
    }
}


namespace {

constexpr u32 LAST_PIXEL_FORMAT = static_cast<u32>(Shader::TexturePixelFormat::D32_FLOAT_S8_UINT);

VC::DescriptorLayout MakeFullLayout(u32 variant) {
    constexpr std::array kinds{VC::DescriptorKind::CombinedImageSampler,
                               VC::DescriptorKind::StorageImage,
                               VC::DescriptorKind::UniformTexelBuffer,
                               VC::DescriptorKind::StorageTexelBuffer,
                               VC::DescriptorKind::UniformBuffer,
                               VC::DescriptorKind::StorageBuffer};
    VC::DescriptorLayout layout;
    layout.binding_count = 40 + variant;
    layout.uses_rescaling_uniform = (variant & 1) != 0;
    layout.uses_render_area = (variant & 2) != 0;
    for (u32 i = 0; i < 72; ++i) {
        const u32 n = i + variant;
        VC::DescriptorBinding b;
        b.binding = i;
        b.kind = kinds[n % kinds.size()];
        b.role = static_cast<VC::DescriptorRole>(n % 8);
        b.count = 1 + n % 4;
        b.slot = n * 3;
        b.storage_source = static_cast<VC::StorageSource>(n % 5);
        b.storage_bank = n % 7;
        b.storage_offset = 0x10 * n;
        b.stage = static_cast<VC::ShaderStage>(n % 6);
        b.stage_mask = 1u << (n % 6);
        b.texture = {static_cast<VC::HandleSource>(n % 9), n, 2, 0x48 + 4 * n};
        b.sampler = {static_cast<VC::HandleSource>((n + 3) % 9), n + 1, 2, 0x568 + 4 * n};
        b.type = static_cast<Shader::TextureType>(n % 9);
        b.image_format = static_cast<Shader::ImageFormat>(n % 8);
        b.is_depth = (n & 1) != 0;
        b.is_multisample = (n & 2) != 0;
        b.is_integer = (n & 4) != 0;
        b.is_written = (n & 8) != 0;
        b.is_read = (n & 16) != 0;
        b.supported = n % 5 != 0;
        if (!b.supported) {
            ++layout.unsupported_count;
            b.issue = n % 11 == 0 ? std::string(300, 'x') + " \xC3\xA9"
                                  : "texel buffer descriptors are not supported (binding " +
                                        std::to_string(i) + ")";
        }
        layout.bindings.push_back(std::move(b));
    }
    return layout;
}

std::vector<TextureQuery> MakeFormatQueries(u32 variant) {
    std::vector<TextureQuery> queries;
    for (u32 format = 0; format <= LAST_PIXEL_FORMAT; ++format) {
        TextureQuery q;
        q.stage = (format + variant) % 5;
        q.record = {2 + format % 3, 0x20 + 8 * format};
        q.info = {static_cast<Shader::TextureType>((format + variant) % 9),
                  static_cast<Shader::TexturePixelFormat>(format), ((format + variant) & 1) != 0};
        queries.push_back(q);
    }
    return queries;
}

Disk::ShaderRecord MakeDkShader(u32 stage, u64 program_hash, u32 variant) {
    Disk::ShaderRecord record = MakeShader(stage, program_hash, 64 + variant * 37);
    record.has_program_constants = (variant % 3) == 0;
    record.program_constants.assign(record.has_program_constants ? 8 + variant : 0, 0xC1C1C1C1u);
    record.layout = MakeFullLayout(variant);
    record.queries = MakeFormatQueries(variant);
    record.id = Disk::MakeContentId(stage, program_hash, 0x77 + variant,
                                    Disk::HashQueries(record.queries));
    return record;
}

std::vector<u8> FrameRecord(u32 type, std::span<const u8> payload) {
    std::vector<u8> out;
    const auto put = [&out](u32 value) {
        const auto* const first = reinterpret_cast<const u8*>(&value);
        out.insert(out.end(), first, first + sizeof(value));
    };
    put(Disk::RECORD_TAG);
    put(type);
    put(static_cast<u32>(payload.size()));
    std::vector<u8> crc_input;
    for (const u32 value : {type, static_cast<u32>(payload.size())}) {
        const auto* const first = reinterpret_cast<const u8*>(&value);
        crc_input.insert(crc_input.end(), first, first + sizeof(value));
    }
    put(Disk::Crc32(payload, Disk::Crc32(crc_input)));
    out.insert(out.end(), payload.begin(), payload.end());
    return out;
}

void Append(std::vector<u8>& file, const std::vector<u8>& record) {
    file.insert(file.end(), record.begin(), record.end());
}

}

TEST_CASE("Disk cache loads the file a DK run wrote: late pixel formats in texture queries",
          "[nvn]") {
    const Disk::Header header = MakeHeader();

    SECTION("the failing file: four plain shaders, then a query of B10G11R11_FLOAT") {
        std::vector<u8> file = Disk::EncodeHeader(header);
        std::vector<Disk::ShaderRecord> expected;
        for (u32 i = 0; i < 4; ++i) {
            Disk::ShaderRecord plain = MakeShader(i % 2, 0x1000 + i, 50 + i);
            plain.queries.clear();
            Append(file, Disk::EncodeShader(plain));
            expected.push_back(std::move(plain));
        }
        Disk::ShaderRecord fifth = MakeShader(1, 0x2000, 60);
        TextureQuery query;
        query.stage = 1;
        query.record = {2, 32};
        query.info = {Shader::TextureType::Color2D, Shader::TexturePixelFormat::B10G11R11_FLOAT,
                      false};
        fifth.queries = {query};
        Append(file, Disk::EncodeShader(fifth));
        expected.push_back(std::move(fifth));

        Disk::Contents contents;
        const Disk::LoadResult result = Disk::Parse(file, header, contents);
        REQUIRE(result.status == Disk::LoadStatus::Loaded);
        REQUIRE(result.reason.empty());
        REQUIRE_FALSE(result.HasBadTail());
        REQUIRE(result.records == 5);
        REQUIRE(contents.shaders.size() == 5);
        for (size_t i = 0; i < expected.size(); ++i) {
            RequireSameShader(contents.shaders[i], expected[i]);
        }
    }

    SECTION("every pixel format, texture type and image format alone in a query") {
        for (u32 format = 0; format <= LAST_PIXEL_FORMAT; ++format) {
            Disk::ShaderRecord shader = MakeShader(1, 0x5000 + format, 48);
            shader.queries = {MakeFormatQueries(0)[format]};
            std::vector<u8> file = Disk::EncodeHeader(header);
            Append(file, Disk::EncodeShader(shader));
            Disk::Contents contents;
            const Disk::LoadResult result = Disk::Parse(file, header, contents);
            INFO("pixel format " << format);
            REQUIRE(result.records == 1);
            REQUIRE_FALSE(result.HasBadTail());
            RequireSameShader(contents.shaders[0], shader);
        }
    }
}

TEST_CASE("Disk cache round trips a DK-like file written by several threads", "[nvn]") {
    const Disk::Header header = MakeHeader();

    constexpr u32 SHADER_COUNT = 24;
    constexpr std::array<u32, 8> STAGES{0, 1, 1, 0, 2, 3, 4, 5};
    std::vector<Disk::ShaderRecord> shaders(SHADER_COUNT);
    std::vector<std::vector<u8>> shader_bytes(SHADER_COUNT);
    {
        std::vector<std::thread> threads;
        for (u32 t = 0; t < 4; ++t) {
            threads.emplace_back([&, t] {
                for (u32 i = t; i < SHADER_COUNT; i += 4) {
                    shaders[i] = MakeDkShader(STAGES[i % STAGES.size()], 0xA000 + i, i);
                    shader_bytes[i] = Disk::EncodeShader(shaders[i]);
                }
            });
        }
        for (std::thread& thread : threads) {
            thread.join();
        }
    }

    std::vector<Disk::GraphicsPipelineRecord> pipelines;
    std::vector<std::vector<u8>> pipeline_bytes;
    for (u32 i = 0; i < 160; ++i) {
        Disk::GraphicsPipelineRecord record =
            MakeGraphics(shaders[(i * 2) % SHADER_COUNT].id, shaders[(i * 3 + 1) % SHADER_COUNT].id);
        record.state.topology = i % 7;
        record.state.polygon = i * 0x9E3779B9u;
        record.state.sample_mask = ~i;
        record.state.stream_stride[i % 16] = 4 * i;
        record.targets.color[1] = static_cast<s32>(i);
        record.push_constant_size = 4 * (i % 12);
        record.viewport_count = 1 + i % 16;
        pipeline_bytes.push_back(Disk::EncodeGraphicsPipeline(record));
        pipelines.push_back(record);
    }
    std::vector<Disk::ComputePipelineRecord> computes;
    std::vector<std::vector<u8>> compute_bytes;
    for (u32 i = 0; i < 6; ++i) {
        Disk::ComputePipelineRecord record = MakeCompute(shaders[7].id);
        record.local_memory_size = 16 * i;
        computes.push_back(record);
        compute_bytes.push_back(Disk::EncodeComputePipeline(record));
    }

    std::vector<u8> file = Disk::EncodeHeader(header);
    for (const auto& bytes : shader_bytes) {
        Append(file, bytes);
    }
    for (size_t i = 0; i < pipeline_bytes.size(); ++i) {
        Append(file, pipeline_bytes[i]);
        if (i % 30 == 29) {
            Append(file, compute_bytes[i / 30]);
        }
    }

    Disk::Contents contents;
    const Disk::LoadResult result = Disk::Parse(file, header, contents);
    REQUIRE(result.status == Disk::LoadStatus::Loaded);
    REQUIRE(result.reason.empty());
    REQUIRE_FALSE(result.HasBadTail());
    REQUIRE(result.valid_bytes == file.size());
    REQUIRE(result.records == SHADER_COUNT + pipelines.size() + 5);
    REQUIRE(contents.shaders.size() == SHADER_COUNT);
    REQUIRE(contents.graphics.size() == pipelines.size());
    REQUIRE(contents.compute.size() == 5);
    for (size_t i = 0; i < shaders.size(); ++i) {
        RequireSameShader(contents.shaders[i], shaders[i]);
    }
    for (size_t i = 0; i < pipelines.size(); ++i) {
        REQUIRE(contents.graphics[i].shaders == pipelines[i].shaders);
        REQUIRE(std::memcmp(&contents.graphics[i].state, &pipelines[i].state,
                            sizeof(GraphicsFixedState)) == 0);
        REQUIRE(contents.graphics[i].targets == pipelines[i].targets);
        REQUIRE(contents.graphics[i].push_constant_size == pipelines[i].push_constant_size);
        REQUIRE(contents.graphics[i].viewport_count == pipelines[i].viewport_count);
    }
    for (size_t i = 0; i < contents.compute.size(); ++i) {
        REQUIRE(contents.compute[i].shader == computes[i].shader);
        REQUIRE(contents.compute[i].local_memory_size == computes[i].local_memory_size);
    }

    SECTION("appended through the Appender from several threads, record by record") {
        TempDirectory directory;
        const auto path = directory.path / "nvn_pipelines.bin";
        {
            Disk::Contents none;
            const auto load = Disk::LoadFile(path, header, none);
            REQUIRE(Disk::PrepareFile(path, header, load));
        }
        {
            Disk::Appender appender;
            REQUIRE(appender.Open(path));
            std::mutex mutex;
            std::atomic<int> append_failures{0};
            std::vector<std::thread> threads;
            for (u32 t = 0; t < 4; ++t) {
                threads.emplace_back([&, t] {
                    for (u32 i = t; i < SHADER_COUNT; i += 4) {
                        const std::vector<u8> bytes = Disk::EncodeShader(shaders[i]);
                        std::scoped_lock lock{mutex};
                        if (!appender.Append(bytes)) {
                            ++append_failures;
                        }
                    }
                });
            }
            for (std::thread& thread : threads) {
                thread.join();
            }
            REQUIRE(append_failures.load() == 0);
            for (const auto& bytes : pipeline_bytes) {
                REQUIRE(appender.Append(bytes));
            }
        }
        Disk::Contents again;
        const auto loaded = Disk::LoadFile(path, header, again);
        REQUIRE(loaded.status == Disk::LoadStatus::Loaded);
        REQUIRE(loaded.reason.empty());
        REQUIRE_FALSE(loaded.HasBadTail());
        REQUIRE(again.shaders.size() == SHADER_COUNT);
        REQUIRE(again.graphics.size() == pipelines.size());
    }
}

TEST_CASE("Disk cache: a malformed record ends the parse, the tail is cut before the next append",
          "[nvn]") {
    TempDirectory directory;
    const auto path = directory.path / "nvn_pipelines.bin";
    const Disk::Header header = MakeHeader();

    std::vector<u8> file = Disk::EncodeHeader(header);
    std::vector<Disk::ShaderRecord> good;
    for (u32 i = 0; i < 4; ++i) {
        good.push_back(MakeDkShader(i % 2, 0xB000 + i, i));
        Append(file, Disk::EncodeShader(good.back()));
    }
    const size_t valid_end = file.size();

    std::vector<u8> garbage(333);
    std::mt19937 random(5);
    for (u8& byte : garbage) {
        byte = static_cast<u8>(random());
    }
    std::vector<u8> bad_record;
    SECTION("garbage payload") {
        bad_record = FrameRecord(static_cast<u32>(Disk::RecordType::Shader), garbage);
    }
    SECTION("a pixel format beyond the enum") {
        Disk::ShaderRecord shader = MakeDkShader(1, 0xB100, 9);
        std::vector<u8> encoded = Disk::EncodeShader(shader);
        std::vector<u8> payload(encoded.begin() + Disk::FRAME_BYTES, encoded.end());
        const u32 beyond = LAST_PIXEL_FORMAT + 1;
        std::memcpy(payload.data() + payload.size() - 5, &beyond, sizeof(beyond));
        bad_record = FrameRecord(static_cast<u32>(Disk::RecordType::Shader), payload);
    }
    SECTION("a graphics record with a wrong state size") {
        std::vector<u8> encoded = Disk::EncodeGraphicsPipeline(MakeGraphics(good[0].id, good[1].id));
        std::vector<u8> payload(encoded.begin() + Disk::FRAME_BYTES, encoded.end());
        const u32 wrong = static_cast<u32>(sizeof(GraphicsFixedState)) - 8;
        std::memcpy(payload.data() + Vulkan::Nvn::GRAPHICS_STAGE_COUNT * 16, &wrong, sizeof(wrong));
        bad_record = FrameRecord(static_cast<u32>(Disk::RecordType::GraphicsPipeline), payload);
    }
    Append(file, bad_record);
    const Disk::ShaderRecord after = MakeDkShader(0, 0xB200, 3);
    Append(file, Disk::EncodeShader(after));

    Disk::Contents contents;
    const Disk::LoadResult result = Disk::Parse(file, header, contents);
    REQUIRE(result.status == Disk::LoadStatus::Loaded);
    REQUIRE(result.HasBadTail());
    REQUIRE(result.records == 4);
    REQUIRE(result.valid_bytes == valid_end);
    REQUIRE(result.reason.find("malformed record payload") != std::string::npos);
    REQUIRE(contents.shaders.size() == 4);
    REQUIRE(contents.graphics.empty());
    for (size_t i = 0; i < good.size(); ++i) {
        RequireSameShader(contents.shaders[i], good[i]);
    }

    WriteBytes(path, file);
    Disk::Contents loaded;
    const Disk::LoadResult load = Disk::LoadFile(path, header, loaded);
    REQUIRE(load.HasBadTail());
    REQUIRE(Disk::PrepareFile(path, header, load));
    REQUIRE(std::filesystem::file_size(path) == valid_end);
    {
        Disk::Appender appender;
        REQUIRE(appender.Open(path));
        REQUIRE(appender.Append(Disk::EncodeShader(after)));
    }
    Disk::Contents again;
    const Disk::LoadResult reloaded = Disk::LoadFile(path, header, again);
    REQUIRE(reloaded.status == Disk::LoadStatus::Loaded);
    REQUIRE_FALSE(reloaded.HasBadTail());
    REQUIRE(reloaded.records == 5);
    RequireSameShader(again.shaders[4], after);
}


namespace {

GraphicsFixedState MakeMeaningfulState(u32 i) {
    GraphicsFixedState s{};
    s.topology = 1 + i % 7;
    s.polygon = VC::PolygonState::WithCullFace(VC::PolygonState::Defaults(), i % 3);
    s.color = VC::ColorState::Defaults();
    s.channel_mask = (i % 5) == 0 ? 0x7777'7777u : 0xFFFF'FFFFu;
    s.sample_mask = 0xFFFF'FFFFu;
    s.depth_clamp = (i / 7) % 2;
    s.provoking_first = (i / 11) % 2;
    s.depth_mode = 1;
    s.window_origin = 1;
    s.depth_stencil = VC::DepthStencilState::Defaults();
    if ((i % 4) < 2) {
        s.depth_stencil = VC::DepthStencilState::WithDepthTestEnable(s.depth_stencil, 1);
    }
    s.blend.fill(VC::BlendState::Defaults());
    if ((i % 3) != 0) {
        s.color = VC::ColorState::WithBlendEnabled(s.color, 0, true);
        s.blend[0] = VC::BlendState::WithDstRgbFunc(
            VC::BlendState::WithSrcRgbFunc(VC::BlendState::Defaults(), 5 + i % 3), 6);
    }
    s.attributes[0] = 0x25u | (16u << 8);
    s.attributes[1] = 0x29u | (8u << 8) | (1u << 27);
    s.stream_stride[0] = 32;
    s.stream_stride[1] = 8 * (1 + i % 3);
    s.stream_divisor[1] = i % 2;
    s.multisample[2] = (i % 6) == 0 ? 1 : 0;
    return s;
}

void AddGuestGarbage(GraphicsFixedState& s, std::mt19937_64& random) {
    constexpr u64 HIGH_DS = ~u64{0} << (VC::DepthStencilState::BackDepthPassOp_SHIFT +
                                        VC::DepthStencilState::BackDepthPassOp_WIDTH);
    if (s.provoking_first != 0) {
        s.provoking_first = 1 + static_cast<u32>(random() % 1000);
    }
    s.pad1 = static_cast<u32>(random());
    s.restart_index = static_cast<u32>(random());
    s.polygon |= static_cast<u32>(random()) & ~0xFFu;
    s.color |= static_cast<u32>(random()) & 0xFFFF'0000u;
    s.depth_stencil |= random() & HIGH_DS;
    for (u32 slot = 0; slot < s.blend.size(); ++slot) {
        if (VC::ColorState::BlendEnabled(s.color, static_cast<s32>(slot))) {
            s.blend[slot] = (s.blend[slot] & ~u64{7}) | (random() & 7) | (random() << 43);
        } else {
            s.blend[slot] = random();
        }
    }
    for (const u32 offset : {0u, 1u, 4u, 7u, 9u, 11u, 12u, 13u, 14u, 15u}) {
        s.multisample[offset] = static_cast<u8>(random());
    }
    if (s.multisample[2] != 0) {
        s.multisample[2] = static_cast<u8>(1 + random() % 255);
    }
    if (s.depth_clamp != 0) {
        s.depth_clamp = 1 + static_cast<u32>(random() % 1000);
    }
    for (u32& word : s.attributes) {
        if (VC::VertexAttribState::Format(word) == 0) {
            word = static_cast<u32>(random()) & ~0xFFu;
        }
    }
    for (u32 stream = 2; stream < s.stream_stride.size(); ++stream) {
        s.stream_stride[stream] = static_cast<u32>(random());
        s.stream_divisor[stream] = static_cast<u32>(random());
    }
    if (VC::ColorState::AlphaFunc(s.color) == VC::STATE_ALPHA_FUNC_ALWAYS) {
        s.alpha_ref_bits = static_cast<u32>(random());
    }
}

std::string Bytes(const GraphicsFixedState& s) {
    return std::string(reinterpret_cast<const char*>(&s), sizeof(s));
}

void StaticKey(GraphicsFixedState& s) {
    Vulkan::Nvn::MakeKeyState(s, Vulkan::Nvn::VertexInputMode::Static, false);
}

GraphicsFixedState KeyOf(GraphicsFixedState s, Vulkan::Nvn::VertexInputMode mode) {
    Vulkan::Nvn::MakeKeyState(s, mode, false);
    return s;
}

}

TEST_CASE("CanonicalizeState: keys survive guest garbage and a relaunch", "[nvn]") {
    constexpr u32 MEANINGFUL = 42;

    SECTION("garbage folds away, idempotent") {
        std::mt19937_64 random(1);
        for (u32 i = 0; i < MEANINGFUL; ++i) {
            GraphicsFixedState clean = MakeMeaningfulState(i);
            GraphicsFixedState noisy = clean;
            AddGuestGarbage(noisy, random);
            REQUIRE(Bytes(noisy) != Bytes(clean));
            StaticKey(clean);
            StaticKey(noisy);
            REQUIRE(Bytes(noisy) == Bytes(clean));
            GraphicsFixedState twice = noisy;
            Disk::CanonicalizeState(twice, Vulkan::Nvn::VertexInputMode::Static);
            REQUIRE(Bytes(twice) == Bytes(noisy));
        }
    }

    SECTION("two launches with different garbage see the same set of keys") {
        const auto launch = [&](u64 seed) {
            std::mt19937_64 random(seed);
            std::set<std::string> keys;
            for (u32 draw = 0; draw < 3000; ++draw) {
                GraphicsFixedState state = MakeMeaningfulState(draw % MEANINGFUL);
                AddGuestGarbage(state, random);
                StaticKey(state);
                keys.insert(Bytes(state));
            }
            return keys;
        };
        const std::set<std::string> first = launch(11);
        const std::set<std::string> second = launch(987654321);
        std::set<std::string> distinct_meaning;
        for (u32 i = 0; i < MEANINGFUL; ++i) {
            GraphicsFixedState state = MakeMeaningfulState(i);
            StaticKey(state);
            distinct_meaning.insert(Bytes(state));
        }
        REQUIRE(first == distinct_meaning);
        REQUIRE(second == distinct_meaning);
    }

    SECTION("what the pipeline reads still tells states apart") {
        GraphicsFixedState base = MakeMeaningfulState(1);
        StaticKey(base);
        const auto differs = [&base](auto&& change) {
            GraphicsFixedState other = MakeMeaningfulState(1);
            change(other);
            StaticKey(other);
            return Bytes(other) != Bytes(base);
        };
        REQUIRE(differs([](GraphicsFixedState& s) { s.topology = 4; }));
        REQUIRE(differs([](GraphicsFixedState& s) { s.polygon ^= 1; }));
        REQUIRE(differs([](GraphicsFixedState& s) { s.polygon ^= 1u << 7; }));
        REQUIRE(differs([](GraphicsFixedState& s) { s.color ^= 1u << 8; }));
        REQUIRE(differs([](GraphicsFixedState& s) { s.channel_mask ^= 0x10; }));
        REQUIRE(differs([](GraphicsFixedState& s) { s.sample_mask = 1; }));
        REQUIRE(differs([](GraphicsFixedState& s) { s.provoking_first = 1; }));
        REQUIRE(differs([](GraphicsFixedState& s) { s.depth_stencil ^= 1u << 1; }));
        REQUIRE(differs([](GraphicsFixedState& s) { s.depth_stencil ^= 1ull << 6; }));
        REQUIRE_FALSE(differs([](GraphicsFixedState& s) { s.depth_stencil ^= 1ull << 38; }));
        REQUIRE(differs([](GraphicsFixedState& s) { s.blend[0] ^= 1ull << 10; }));
        REQUIRE(differs([](GraphicsFixedState& s) { s.blend[0] ^= 1ull << 37; }));
        REQUIRE(differs([](GraphicsFixedState& s) { s.attributes[0] ^= 0x1; }));
        REQUIRE(differs([](GraphicsFixedState& s) { s.attributes[1] ^= 1u << 27; }));
        REQUIRE(differs([](GraphicsFixedState& s) { s.stream_stride[0] += 4; }));
        REQUIRE(differs([](GraphicsFixedState& s) { s.stream_divisor[1] ^= 1; }));
        REQUIRE(differs([](GraphicsFixedState& s) { s.multisample[2] = 1; }));
        REQUIRE(differs([](GraphicsFixedState& s) { s.multisample[10] = 1; }));
        REQUIRE(differs([](GraphicsFixedState& s) { s.depth_mode = 0; }));
        REQUIRE(differs([](GraphicsFixedState& s) { s.window_origin = 0; }));
        REQUIRE(differs([](GraphicsFixedState& s) { s.point_size_bits = 0x3F800000u; }));
        REQUIRE_FALSE(differs([](GraphicsFixedState& s) { s.blend[1] ^= 1ull << 10; }));
        REQUIRE_FALSE(differs([](GraphicsFixedState& s) { s.blend[0] ^= 7; }));
        REQUIRE_FALSE(differs([](GraphicsFixedState& s) { s.restart_index = 0xFFFF; }));
        REQUIRE_FALSE(differs([](GraphicsFixedState& s) { s.polygon |= 0x100; }));
        REQUIRE_FALSE(differs([](GraphicsFixedState& s) { s.multisample[1] = 4; }));
        REQUIRE_FALSE(differs([](GraphicsFixedState& s) { s.alpha_ref_bits = 0x3F000000u; }));
    }
}

TEST_CASE("Vertex input mode: the dynamic key holds type classes, not the vertex layout", "[nvn]") {
    using Vulkan::Nvn::VertexInputMode;
    constexpr u32 F_RGBA8 = 0x25;
    constexpr u32 F_RGBA8UI = 0x27;
    constexpr u32 F_RGBA8I = 0x28;
    constexpr u32 F_RGBA16F = 0x29;
    constexpr u32 F_RGBA16 = 0x2A;
    constexpr u32 STREAM_SHIFT = 27;
    const auto with_format = [](u32 word, u32 format) { return (word & ~0xFFu) | format; };

    const GraphicsFixedState base = MakeMeaningfulState(1);
    const auto same_key = [&base](VertexInputMode mode, auto&& change) {
        GraphicsFixedState other = base;
        change(other);
        return Bytes(KeyOf(other, mode)) == Bytes(KeyOf(base, mode));
    };

    SECTION("states that differ only in the vertex layout share a key when dynamic") {
        const auto layout_only = [&](auto&& change) {
            REQUIRE(same_key(VertexInputMode::Dynamic, change));
            REQUIRE_FALSE(same_key(VertexInputMode::Static, change));
        };
        layout_only([](GraphicsFixedState& s) { s.attributes[0] += 4u << 8; });
        layout_only([](GraphicsFixedState& s) { s.attributes[1] += 8u << 8; });
        layout_only([&](GraphicsFixedState& s) {
            s.attributes[0] = with_format(s.attributes[0], F_RGBA16F);
        });
        layout_only([&](GraphicsFixedState& s) {
            s.attributes[1] = with_format(s.attributes[1], F_RGBA16);
        });
        layout_only([](GraphicsFixedState& s) { s.attributes[1] ^= 2u << STREAM_SHIFT; });
        layout_only([](GraphicsFixedState& s) { s.stream_stride[0] += 4; });
        layout_only([](GraphicsFixedState& s) { s.stream_stride[1] = 0; });
        layout_only([](GraphicsFixedState& s) { s.stream_divisor[1] ^= 1; });
        layout_only([](GraphicsFixedState& s) { s.stream_divisor[0] = 3; });
    }

    SECTION("a type class change is a different key in both modes") {
        for (const VertexInputMode mode : {VertexInputMode::Static, VertexInputMode::Dynamic}) {
            REQUIRE_FALSE(same_key(mode, [&](GraphicsFixedState& s) {
                s.attributes[0] = with_format(s.attributes[0], F_RGBA8UI);
            }));
            REQUIRE_FALSE(same_key(mode, [&](GraphicsFixedState& s) {
                s.attributes[1] = with_format(s.attributes[1], F_RGBA8I);
            }));
            REQUIRE_FALSE(same_key(mode, [](GraphicsFixedState& s) { s.attributes[0] = 0; }));
            REQUIRE_FALSE(same_key(mode, [](GraphicsFixedState& s) {
                s.attributes[5] = 0x25u | (4u << 27);
            }));

            GraphicsFixedState as_uint = base;
            as_uint.attributes[0] = with_format(as_uint.attributes[0], F_RGBA8UI);
            GraphicsFixedState as_sint = base;
            as_sint.attributes[0] = with_format(as_sint.attributes[0], F_RGBA8I);
            REQUIRE(Bytes(KeyOf(as_uint, mode)) != Bytes(KeyOf(as_sint, mode)));
        }
        REQUIRE(same_key(VertexInputMode::Dynamic, [&](GraphicsFixedState& s) {
            s.attributes[0] = with_format(s.attributes[0], F_RGBA8) + (64u << 8);
        }));
    }

    SECTION("the two key forms") {
        const GraphicsFixedState dynamic_key = KeyOf(base, VertexInputMode::Dynamic);
        const GraphicsFixedState static_key = KeyOf(base, VertexInputMode::Static);
        const auto zero = [](const auto& array) {
            return std::all_of(array.begin(), array.end(), [](auto v) { return v == 0; });
        };
        constexpr u8 TYPE_FLOAT = static_cast<u8>(Shader::AttributeType::Float);
        constexpr u8 TYPE_DISABLED = static_cast<u8>(Shader::AttributeType::Disabled);

        REQUIRE(zero(dynamic_key.attributes));
        REQUIRE(zero(dynamic_key.stream_stride));
        REQUIRE(zero(dynamic_key.stream_divisor));
        REQUIRE(dynamic_key.vertex_types[0] == TYPE_FLOAT);
        REQUIRE(dynamic_key.vertex_types[1] == TYPE_FLOAT);
        for (u32 location = 2; location < dynamic_key.vertex_types.size(); ++location) {
            REQUIRE(dynamic_key.vertex_types[location] == TYPE_DISABLED);
        }

        REQUIRE(zero(static_key.vertex_types));
        REQUIRE(static_key.attributes[0] == base.attributes[0]);
        REQUIRE(static_key.stream_stride[0] == base.stream_stride[0]);
        REQUIRE(Bytes(static_key) != Bytes(dynamic_key));

        GraphicsFixedState again = dynamic_key;
        Disk::CanonicalizeState(again, VertexInputMode::Dynamic);
        REQUIRE(Bytes(again) == Bytes(dynamic_key));
        again = static_key;
        Disk::CanonicalizeState(again, VertexInputMode::Static);
        REQUIRE(Bytes(again) == Bytes(static_key));
    }

    SECTION("guest garbage does not reach the dynamic key") {
        std::mt19937_64 random(5);
        for (u32 i = 0; i < 42; ++i) {
            const GraphicsFixedState clean = MakeMeaningfulState(i);
            GraphicsFixedState noisy = clean;
            AddGuestGarbage(noisy, random);
            REQUIRE(Bytes(KeyOf(noisy, VertexInputMode::Dynamic)) ==
                    Bytes(KeyOf(clean, VertexInputMode::Dynamic)));
        }
    }

    SECTION("many layouts of one state: one dynamic key, many static keys") {
        std::set<std::string> dynamic_keys;
        std::set<std::string> static_keys;
        constexpr std::array FLOAT_FORMATS{F_RGBA8, F_RGBA16F, F_RGBA16};
        for (u32 i = 0; i < 64; ++i) {
            GraphicsFixedState s = base;
            s.attributes[0] = FLOAT_FORMATS[i % 3] | ((4 * i) << 8) | ((i % 4) << STREAM_SHIFT);
            s.attributes[1] = FLOAT_FORMATS[(i + 1) % 3] | ((8 * i) << 8) | (((i + 1) % 4) << STREAM_SHIFT);
            s.stream_stride[i % 4] = 4 * (1 + i % 5);
            s.stream_stride[(i + 1) % 4] = 8 * (1 + i % 3);
            s.stream_divisor[i % 4] = i % 3;
            dynamic_keys.insert(Bytes(KeyOf(s, VertexInputMode::Dynamic)));
            static_keys.insert(Bytes(KeyOf(s, VertexInputMode::Static)));
        }
        REQUIRE(dynamic_keys.size() == 1);
        REQUIRE(static_keys.size() > 16);
    }
}

TEST_CASE("ResolveVertexFormat gives the type class the shader is translated for", "[nvn]") {
    using Shader::AttributeType;
    using Vulkan::Nvn::ResolveVertexFormat;
    REQUIRE(ResolveVertexFormat(false, 0).type == AttributeType::Disabled);
    REQUIRE(ResolveVertexFormat(false, 0x25).type == AttributeType::Float);
    REQUIRE(ResolveVertexFormat(false, 0x27).type == AttributeType::UnsignedInt);
    REQUIRE(ResolveVertexFormat(false, 0x28).type == AttributeType::SignedInt);
    const auto invalid = ResolveVertexFormat(false, 0x3C);
    REQUIRE(invalid.type == AttributeType::Disabled);
    REQUIRE(invalid.format == VK_FORMAT_UNDEFINED);

    const auto native = ResolveVertexFormat(false, 0x51);
    REQUIRE(native.type == AttributeType::UnsignedScaled);
    REQUIRE(native.format == VK_FORMAT_R8_USCALED);
    const auto emulated = ResolveVertexFormat(true, 0x51);
    REQUIRE(emulated.type == AttributeType::UnsignedScaled);
    REQUIRE(emulated.format == VK_FORMAT_R8_UINT);
    const auto raw = ResolveVertexFormat(false, 0x55);
    REQUIRE(raw.type == AttributeType::UnsignedInt);
    REQUIRE(raw.scaled_without_support);
}

TEST_CASE("Disk cache round trips graphics records of both vertex input modes", "[nvn]") {
    using Vulkan::Nvn::VertexInputMode;
    const Disk::Header header = MakeHeader();
    const Disk::ShaderRecord vertex = MakeShader(0, 0x1111, 40);
    const Disk::ShaderRecord fragment = MakeShader(1, 0x2222, 200);

    for (const VertexInputMode mode : {VertexInputMode::Static, VertexInputMode::Dynamic}) {
        Disk::GraphicsPipelineRecord record = MakeGraphics(vertex.id, fragment.id);
        record.state = KeyOf(MakeMeaningfulState(3), mode);
        std::vector<u8> file = Disk::EncodeHeader(header);
        for (const auto& bytes : {Disk::EncodeShader(vertex), Disk::EncodeShader(fragment),
                                  Disk::EncodeGraphicsPipeline(record)}) {
            file.insert(file.end(), bytes.begin(), bytes.end());
        }

        Disk::Contents contents;
        const Disk::LoadResult result = Disk::Parse(file, header, contents);
        REQUIRE(result.status == Disk::LoadStatus::Loaded);
        REQUIRE_FALSE(result.HasBadTail());
        REQUIRE(contents.graphics.size() == 1);
        GraphicsFixedState loaded = contents.graphics[0].state;
        REQUIRE(Bytes(loaded) == Bytes(record.state));
        Disk::CanonicalizeState(loaded, mode);
        REQUIRE(Bytes(loaded) == Bytes(record.state));
    }

    SECTION("the format version covers the new state layout") {
        REQUIRE(Disk::FORMAT_VERSION >= 4);
        REQUIRE(sizeof(GraphicsFixedState) % 8 == 0);
    }
}

TEST_CASE("PipelineBase::QueriesMatch revalidates texture types", "[nvn]") {
    PipelineBase pipeline;
    TextureQuery query;
    query.stage = 1;
    query.record = {2, 0x168};
    query.info = {Shader::TextureType::ColorArray2D, Shader::TexturePixelFormat::A8B8G8R8_UNORM,
                  false};
    pipeline.queries = {query};

    FakeOracle oracle;
    oracle.last_stage = 1;
    oracle.last_bank = 2;
    oracle.last_offset = 0x168;
    oracle.answer = query.info;

    SECTION("same answers match") {
        REQUIRE(pipeline.QueriesMatch(oracle));
        REQUIRE(oracle.queries == 1);
    }
    SECTION("a changed type does not") {
        oracle.answer.type = Shader::TextureType::Color2D;
        REQUIRE_FALSE(pipeline.QueriesMatch(oracle));
    }
    SECTION("a changed format does not") {
        oracle.answer.format = Shader::TexturePixelFormat::R16G16B16A16_FLOAT;
        REQUIRE_FALSE(pipeline.QueriesMatch(oracle));
    }
    SECTION("a changed integer flag does not") {
        oracle.answer.is_integer = true;
        REQUIRE_FALSE(pipeline.QueriesMatch(oracle));
    }
    SECTION("a different handle record is answered with the default") {
        oracle.last_offset = 0x170;
        REQUIRE_FALSE(pipeline.QueriesMatch(oracle));
    }
    SECTION("no queries always match") {
        PipelineBase empty;
        REQUIRE(empty.QueriesMatch(oracle));
        REQUIRE(oracle.queries == 0);
    }
}


TEST_CASE("PipelineCache::GetRenderPass caches by key", "[nvn]") {
    const auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    PipelineCacheOptions options;
    options.revision = "test";
    PipelineCache cache{*vulkan->device, options};

    RenderPassKey a;
    a.color[0] = VK_FORMAT_R8G8B8A8_UNORM;
    a.depth = VK_FORMAT_D32_SFLOAT;
    RenderPassKey same = a;
    RenderPassKey other_format = a;
    other_format.color[0] = VK_FORMAT_B8G8R8A8_UNORM;
    RenderPassKey other_slot = a;
    other_slot.color[0] = VK_FORMAT_UNDEFINED;
    other_slot.color[2] = VK_FORMAT_R8G8B8A8_UNORM;
    RenderPassKey no_depth = a;
    no_depth.depth = VK_FORMAT_UNDEFINED;
    RenderPassKey samples = a;
    samples.samples = 4;

    const VkRenderPass pass = cache.GetRenderPass(a);
    REQUIRE(pass != VK_NULL_HANDLE);
    REQUIRE(cache.GetRenderPass(same) == pass);
    const std::array others{cache.GetRenderPass(other_format), cache.GetRenderPass(other_slot),
                            cache.GetRenderPass(no_depth), cache.GetRenderPass(samples)};
    for (size_t i = 0; i < others.size(); ++i) {
        REQUIRE(others[i] != VK_NULL_HANDLE);
        REQUIRE(others[i] != pass);
        for (size_t j = i + 1; j < others.size(); ++j) {
            REQUIRE(others[i] != others[j]);
        }
    }
    REQUIRE(cache.GetRenderPass(a) == pass);

    SECTION("a pass with no attachments is valid") {
        REQUIRE(cache.GetRenderPass(RenderPassKey{}) != VK_NULL_HANDLE);
    }
}

TEST_CASE("Render pass dependencies: the sync diet keeps only the self-dependency", "[nvn]") {
    const auto legacy = Vulkan::Nvn::RenderPassDependencies(false);
    const auto diet = Vulkan::Nvn::RenderPassDependencies(true);
    REQUIRE(legacy.size() == 3);
    REQUIRE(legacy[0].srcSubpass == VK_SUBPASS_EXTERNAL);
    REQUIRE(legacy[0].dstSubpass == 0);
    REQUIRE(legacy[0].srcStageMask == VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
    REQUIRE(legacy[0].dstStageMask == VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
    REQUIRE(legacy[1].srcSubpass == 0);
    REQUIRE(legacy[1].dstSubpass == VK_SUBPASS_EXTERNAL);
    REQUIRE(legacy[1].srcStageMask == VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
    REQUIRE(legacy[1].dstStageMask == VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
    REQUIRE(legacy[2].srcSubpass == 0);
    REQUIRE(legacy[2].dstSubpass == 0);
    REQUIRE(diet.size() == 1);
    REQUIRE(diet[0].srcSubpass == 0);
    REQUIRE(diet[0].dstSubpass == 0);
    REQUIRE(diet[0].srcStageMask == legacy[2].srcStageMask);
    REQUIRE(diet[0].dstStageMask == legacy[2].dstStageMask);
    REQUIRE(diet[0].srcAccessMask == legacy[2].srcAccessMask);
    REQUIRE(diet[0].dstAccessMask == legacy[2].dstAccessMask);
    REQUIRE(diet[0].dependencyFlags == VK_DEPENDENCY_BY_REGION_BIT);
}

TEST_CASE("Translation epoch is a SHA-256 of the translation sources", "[nvn]") {
    const std::string_view epoch = Disk::TranslationEpoch();
    REQUIRE(epoch.size() == 64);
    REQUIRE(std::ranges::all_of(epoch, [](char c) {
        return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
    }));
    REQUIRE(epoch != std::string(64, '0'));
}

TEST_CASE("Translation key changes if and only if an input of the cached output changes",
          "[nvn]") {
    const Disk::TranslationInputs base{
        .epoch = "epoch-a",
        .switches_hash = 0x1111,
        .vendor_id = 0x10DE,
        .device_id = 0x2B85,
        .driver_version = 0x1234,
        .cache_uuid_hash = 0xABCDEF,
        .profile_hash = 0x555,
    };
    const std::string key = Disk::MakeTranslationKey(base);
    REQUIRE(key == Disk::MakeTranslationKey(base));
    REQUIRE(key.find("nvn-pipeline-cache/" + std::to_string(Disk::FORMAT_VERSION) + " ") == 0);

    const auto changes = [&](auto edit) {
        Disk::TranslationInputs other = base;
        edit(other);
        return Disk::MakeTranslationKey(other) != key;
    };
    REQUIRE(changes([](Disk::TranslationInputs& in) { in.epoch = "epoch-b"; }));
    REQUIRE(changes([](Disk::TranslationInputs& in) { in.switches_hash ^= 1; }));
    REQUIRE(changes([](Disk::TranslationInputs& in) { in.vendor_id ^= 1; }));
    REQUIRE(changes([](Disk::TranslationInputs& in) { in.device_id ^= 1; }));
    REQUIRE(changes([](Disk::TranslationInputs& in) { in.driver_version ^= 1; }));
    REQUIRE(changes([](Disk::TranslationInputs& in) { in.cache_uuid_hash ^= 1; }));
    REQUIRE(changes([](Disk::TranslationInputs& in) { in.profile_hash ^= 1; }));
    const std::string epoch_copy = "epoch-a";
    Disk::TranslationInputs same = base;
    same.epoch = epoch_copy;
    REQUIRE(Disk::MakeTranslationKey(same) == key);
    REQUIRE(key.size() < 256);
    REQUIRE(Disk::FileNameForKey(key) == Disk::FileNameForKey(Disk::MakeTranslationKey(same)));
    const std::string name = Disk::FileNameForKey(key);
    REQUIRE(name.starts_with("nvn_pipelines.k"));
    REQUIRE(name.ends_with(".bin"));
    REQUIRE(name.size() == std::string_view{"nvn_pipelines.k.bin"}.size() + 16);
    Disk::TranslationInputs other = base;
    other.epoch = "epoch-b";
    REQUIRE(Disk::FileNameForKey(Disk::MakeTranslationKey(other)) != name);
}

TEST_CASE("Translation switches: the hash covers what the recompiler reads and nothing else",
          "[nvn]") {
    using Vulkan::Nvn::HashTranslationSwitches;
    using Vulkan::Nvn::TranslationSwitches;
    const TranslationSwitches base;
    const u64 hash = HashTranslationSwitches(base);
    REQUIRE(hash == HashTranslationSwitches(TranslationSwitches{}));
    const auto changes = [&](auto edit) {
        TranslationSwitches other = base;
        edit(other);
        return HashTranslationSwitches(other) != hash;
    };
    REQUIRE(changes([](TranslationSwitches& s) { s.loop_safety_checks_disabled = true; }));
    REQUIRE(changes([](TranslationSwitches& s) { s.fp32_denorm_preserve = true; }));
    REQUIRE(changes([](TranslationSwitches& s) { s.nan_outputs = 'm'; }));
    REQUIRE(changes([](TranslationSwitches& s) { s.undef_is_zero = false; }));
    REQUIRE(changes([](TranslationSwitches& s) { s.tensor_mode_set = true; }));
    REQUIRE(changes([](TranslationSwitches& s) {
        s.tensor_mode_set = true;
        s.tensor_mode = "stub";
    }));
    REQUIRE(changes([](TranslationSwitches& s) { s.tensor_lowering = 1; }));
    REQUIRE(changes([](TranslationSwitches& s) { s.tensor_lowering = 2; }));
    REQUIRE(changes([](TranslationSwitches& s) { s.raw_coverage = true; }));
    REQUIRE(changes([](TranslationSwitches& s) { s.raw_global_fast = true; }));
    REQUIRE(changes([](TranslationSwitches& s) { s.lean_global_memory = !s.lean_global_memory; }));
    REQUIRE(changes([](TranslationSwitches& s) { s.ro_mirror_exact = true; }));
    REQUIRE(changes([](TranslationSwitches& s) { s.strong_global_fence = true; }));
    REQUIRE_FALSE(changes([](TranslationSwitches&) {}));
}

TEST_CASE("Tensor programs are lowered for the titles the emulated GPU lowers them for",
          "[nvn]") {
    using VideoCommon::NativeTensorLowering;
    using VideoCommon::NativeTensorLoweringFor;
    CHECK(NativeTensorLoweringFor(Common::GameIds::OcarinaOfTimeProgramId, true) ==
          NativeTensorLowering::Compact);
    CHECK(NativeTensorLoweringFor(Common::GameIds::OcarinaOfTimeProgramId, false) ==
          NativeTensorLowering::Full);
    CHECK(NativeTensorLoweringFor(Common::GameIds::YoshiProgramId, true) ==
          NativeTensorLowering::Full);
    CHECK(NativeTensorLoweringFor(Common::GameIds::DonkeyKongBananzaProgramId, true) ==
          NativeTensorLowering::Full);
    CHECK(NativeTensorLoweringFor(Common::GameIds::KirbyForgottenLandProgramId, true) ==
          NativeTensorLowering::Full);
    CHECK(NativeTensorLoweringFor(0x0100000000010000ULL, true) == NativeTensorLowering::None);
    CHECK(NativeTensorLoweringFor(0, false) == NativeTensorLowering::None);
}

TEST_CASE("Translation switches follow the settings the recompiler reads", "[nvn]") {
    using Vulkan::Nvn::CurrentTranslationSwitches;
    using Vulkan::Nvn::HashTranslationSwitches;
    const bool loop_safety = Settings::values.disable_shader_loop_safety_checks.GetValue();
    const u64 before = HashTranslationSwitches(CurrentTranslationSwitches());

    Settings::values.disable_shader_loop_safety_checks.SetValue(!loop_safety);
    const u64 loop_changed = HashTranslationSwitches(CurrentTranslationSwitches());
    Settings::values.disable_shader_loop_safety_checks.SetValue(loop_safety);
    const u64 after = HashTranslationSwitches(CurrentTranslationSwitches());

    REQUIRE(loop_changed != before);
    REQUIRE(after == before);
}

TEST_CASE("The translation key ignores presentation and resolution settings", "[nvn]") {
    using Vulkan::Nvn::CurrentTranslationSwitches;
    using Vulkan::Nvn::HashTranslationSwitches;
    const auto anti_aliasing = Settings::values.anti_aliasing.GetValue();
    const auto filter = Settings::values.scaling_filter.GetValue();
    const auto resolution = Settings::values.resolution_setup.GetValue();
    const auto scaling = Settings::values.resolution_info;
    const bool loop_safety = Settings::values.disable_shader_loop_safety_checks.GetValue();
    SCOPE_EXIT {
        Settings::values.anti_aliasing.SetValue(anti_aliasing);
        Settings::values.scaling_filter.SetValue(filter);
        Settings::values.resolution_setup.SetValue(resolution);
        Settings::values.resolution_info = scaling;
        Settings::values.disable_shader_loop_safety_checks.SetValue(loop_safety);
    };
    const auto key_now = [] {
        return Disk::MakeTranslationKey({
            .epoch = "e",
            .switches_hash = HashTranslationSwitches(CurrentTranslationSwitches()),
            .vendor_id = 1,
            .device_id = 2,
            .driver_version = 3,
            .cache_uuid_hash = 4,
            .profile_hash = 5,
        });
    };
    const std::string key = key_now();

    Settings::values.anti_aliasing.SetValue(Settings::AntiAliasing::Smaa);
    REQUIRE(key_now() == key);
    Settings::values.scaling_filter.SetValue(Settings::ScalingFilter::Fsr);
    REQUIRE(key_now() == key);
    const std::string scaled_key = [&] {
        Settings::TranslateResolutionInfo(Settings::ResolutionSetup::Res2X,
                                          Settings::values.resolution_info);
        REQUIRE(Settings::values.resolution_info.active);
        return key_now();
    }();
    REQUIRE(scaled_key != key);
    Settings::TranslateResolutionInfo(Settings::ResolutionSetup::Res3X,
                                      Settings::values.resolution_info);
    REQUIRE(key_now() != scaled_key);
    Settings::values.resolution_info = scaling;
    REQUIRE(key_now() == key);

    Settings::values.anti_aliasing.SetValue(anti_aliasing);
    Settings::values.scaling_filter.SetValue(filter);
    Settings::values.resolution_setup.SetValue(resolution);
    Settings::values.resolution_info = scaling;
    REQUIRE(key_now() == key);

    Settings::values.disable_shader_loop_safety_checks.SetValue(!loop_safety);
    const std::string loop_key = key_now();
    Settings::values.disable_shader_loop_safety_checks.SetValue(loop_safety);
    REQUIRE(loop_key != key);
    REQUIRE(key_now() == key);
}

TEST_CASE("The NVN host info runs the rescaling pass only while the setting scales", "[nvn]") {
    const auto saved = Settings::values.resolution_info;
    SCOPE_EXIT {
        Settings::values.resolution_info = saved;
    };
    Settings::TranslateResolutionInfo(Settings::ResolutionSetup::Res1X,
                                      Settings::values.resolution_info);
    REQUIRE(VideoCommon::Nvn::MakeReferenceHostInfo().skip_rescaling_pass);
    Settings::TranslateResolutionInfo(Settings::ResolutionSetup::Res2X,
                                      Settings::values.resolution_info);
    REQUIRE_FALSE(VideoCommon::Nvn::MakeReferenceHostInfo().skip_rescaling_pass);
    Settings::values.resolution_info = saved;
}

TEST_CASE("Runtime TRY switch changes the translation cache key", "[nvn]") {
    namespace D = Common::DiagRequest;
    using Vulkan::Nvn::CurrentTranslationSwitches;
    using Vulkan::Nvn::HashTranslationSwitches;
    const bool initial = D::TrySwitchEnabled("TRY_RAWGLOBAL_FAST");
    SCOPE_EXIT {
        (void)D::SetTrySwitch("TRY_RAWGLOBAL_FAST", initial);
    };
    const u64 base = HashTranslationSwitches(CurrentTranslationSwitches());
    REQUIRE(D::SetTrySwitch("TRY_RAWGLOBAL_FAST", !initial));
    const u64 changed = HashTranslationSwitches(CurrentTranslationSwitches());
    REQUIRE(changed != base);
    REQUIRE(D::SetTrySwitch("TRY_RAWGLOBAL_FAST", initial));
    REQUIRE(HashTranslationSwitches(CurrentTranslationSwitches()) == base);
}

TEST_CASE("Runtime TRY_RO_MIRROR_EXACT changes the translation cache key", "[nvn]") {
    namespace D = Common::DiagRequest;
    using Vulkan::Nvn::CurrentTranslationSwitches;
    using Vulkan::Nvn::HashTranslationSwitches;
    const bool initial = D::TrySwitchEnabled("TRY_RO_MIRROR_EXACT");
    const u64 base = HashTranslationSwitches(CurrentTranslationSwitches());
    const u64 base_try = Vulkan::Nvn::TrySwitchesHash();
    REQUIRE(D::SetTrySwitch("TRY_RO_MIRROR_EXACT", !initial));
    CHECK(CurrentTranslationSwitches().ro_mirror_exact == !initial);
    CHECK(HashTranslationSwitches(CurrentTranslationSwitches()) != base);
    CHECK(Vulkan::Nvn::TrySwitchesHash() != base_try);
    REQUIRE(D::SetTrySwitch("TRY_RO_MIRROR_EXACT", initial));
    REQUIRE(HashTranslationSwitches(CurrentTranslationSwitches()) == base);
    REQUIRE(Vulkan::Nvn::TrySwitchesHash() == base_try);
}

TEST_CASE("Disk cache files are pruned oldest first, earlier naming schemes included", "[nvn]") {
    namespace fs = std::filesystem;
    TempDirectory directory;
    const auto now = fs::file_time_type::clock::now();
    std::vector<fs::path> files;
    for (int i = 0; i < 5; ++i) {
        files.push_back(directory.path / Disk::FileNameForKey("key" + std::to_string(i)));
        WriteBytes(files.back(), std::vector<u8>(8));
        fs::last_write_time(files.back(), now - std::chrono::hours(10 - i));
    }
    const auto vkcache = directory.path / "nvn_pipelines.vkcache";
    WriteBytes(vkcache, std::vector<u8>(8));
    const auto legacy = directory.path / "nvn_pipelines.bin";
    WriteBytes(legacy, std::vector<u8>(8));
    fs::last_write_time(legacy, now - std::chrono::hours(100));
    const auto per_revision = directory.path / "nvn_pipelines.2b7551f137ab.bin";
    WriteBytes(per_revision, std::vector<u8>(8));
    fs::last_write_time(per_revision, now - std::chrono::hours(50));

    Disk::PruneCacheFiles(directory.path, files[0], 3);
    REQUIRE(fs::exists(files[0]));
    REQUIRE_FALSE(fs::exists(files[1]));
    REQUIRE_FALSE(fs::exists(files[2]));
    REQUIRE_FALSE(fs::exists(legacy));
    REQUIRE_FALSE(fs::exists(per_revision));
    REQUIRE(fs::exists(files[3]));
    REQUIRE(fs::exists(files[4]));
    REQUIRE(fs::exists(vkcache));
    REQUIRE(fs::last_write_time(files[0]) > now - std::chrono::hours(1));

    Disk::PruneCacheFiles(directory.path, files[0], 6);
    REQUIRE(fs::exists(files[3]));
    REQUIRE(fs::exists(files[4]));
}

namespace {

std::vector<std::filesystem::path> CacheFiles(const std::filesystem::path& directory) {
    std::vector<std::filesystem::path> files;
    for (const auto& entry : std::filesystem::directory_iterator(directory)) {
        const std::string name = entry.path().filename().string();
        if (name.starts_with("nvn_pipelines.") && name.ends_with(".bin")) {
            files.push_back(entry.path());
        }
    }
    std::ranges::sort(files);
    return files;
}

std::filesystem::path CreateCacheFile(const Vulkan::Device& device,
                                      const PipelineCacheOptions& options) {
    {
        PipelineCache cache{device, options};
        cache.Flush();
    }
    const auto files = CacheFiles(options.directory);
    REQUIRE(files.size() == 1);
    return files[0];
}

}

TEST_CASE("PipelineCache disk cache lifecycle", "[nvn]") {
    const auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    TempDirectory directory;

    PipelineCacheOptions options;
    options.directory = directory.path;
    options.revision = "revision-a";
    options.translation_epoch = "epoch-a";

    SECTION("a fresh directory gets a header and nothing is rejected") {
        {
            PipelineCache cache{*vulkan->device, options};
            cache.Flush();
            REQUIRE(cache.Stats().disk_rejected == 0);
            REQUIRE(cache.Stats().loaded == 0);
        }
        const auto files = CacheFiles(directory.path);
        REQUIRE(files.size() == 1);
        REQUIRE(std::filesystem::file_size(files[0]) > 0);
        PipelineCache again{*vulkan->device, options};
        again.Flush();
        REQUIRE(again.Stats().disk_rejected == 0);
    }
    SECTION("a rebuild with the same translation inputs reuses the file") {
        const auto file = CreateCacheFile(*vulkan->device, options);
        const auto size = std::filesystem::file_size(file);
        options.revision = "revision-b";
        {
            PipelineCache cache{*vulkan->device, options};
            cache.Flush();
            REQUIRE(cache.Stats().disk_rejected == 0);
        }
        REQUIRE(CacheFiles(directory.path) == std::vector{file});
        REQUIRE(std::filesystem::file_size(file) == size);
    }
    SECTION("other translation inputs get their own file and leave this one intact") {
        const auto file = CreateCacheFile(*vulkan->device, options);
        const auto size_a = std::filesystem::file_size(file);
        options.translation_epoch = "epoch-b";
        {
            PipelineCache cache{*vulkan->device, options};
            cache.Flush();
            REQUIRE(cache.Stats().disk_rejected == 0);
        }
        REQUIRE(CacheFiles(directory.path).size() == 2);
        REQUIRE(std::filesystem::file_size(file) == size_a);
        options.translation_epoch = "epoch-a";
        PipelineCache again{*vulkan->device, options};
        again.Flush();
        REQUIRE(again.Stats().disk_rejected == 0);
        REQUIRE(CacheFiles(directory.path).size() == 2);
    }
    SECTION("a file whose header holds another key is discarded, never served") {
        const auto file_a = CreateCacheFile(*vulkan->device, options);
        PipelineCacheOptions other = options;
        other.translation_epoch = "epoch-b";
        TempDirectory scratch;
        other.directory = scratch.path;
        const auto name_b = CreateCacheFile(*vulkan->device, other).filename();
        std::filesystem::copy_file(file_a, scratch.path / name_b,
                                   std::filesystem::copy_options::overwrite_existing);
        {
            PipelineCache cache{*vulkan->device, other};
            cache.Flush();
            REQUIRE(cache.Stats().disk_rejected == 1);
            REQUIRE(cache.Stats().loaded == 0);
        }
        PipelineCache again{*vulkan->device, other};
        again.Flush();
        REQUIRE(again.Stats().disk_rejected == 0);
    }
    SECTION("a garbage file is rejected without a crash and replaced") {
        const auto file = CreateCacheFile(*vulkan->device, options);
        std::vector<u8> garbage(777);
        std::mt19937 random(11);
        for (u8& byte : garbage) {
            byte = static_cast<u8>(random());
        }
        WriteBytes(file, garbage);
        {
            PipelineCache cache{*vulkan->device, options};
            cache.Flush();
            REQUIRE(cache.Stats().disk_rejected == 1);
        }
        PipelineCache again{*vulkan->device, options};
        again.Flush();
        REQUIRE(again.Stats().disk_rejected == 0);
    }
    SECTION("a truncated file is never fatal") {
        const auto file = CreateCacheFile(*vulkan->device, options);
        const auto size = std::filesystem::file_size(file);
        for (const auto cut : {size_t{0}, size_t{1}, size_t{9}, static_cast<size_t>(size) - 1}) {
            std::filesystem::resize_file(file, std::min<size_t>(cut, size));
            PipelineCache cache{*vulkan->device, options};
            cache.Flush();
        }
        PipelineCache final_cache{*vulkan->device, options};
        final_cache.Flush();
        REQUIRE(final_cache.Stats().disk_rejected == 0);
    }
    SECTION("the vertex input mode follows the device and is part of the file identity") {
        using Vulkan::Nvn::VertexInputMode;
        options.allow_dynamic_vertex_input = false;
        {
            PipelineCache cache{*vulkan->device, options};
            cache.Flush();
            REQUIRE(cache.VertexInput() == VertexInputMode::Static);
            REQUIRE(cache.Stats().disk_rejected == 0);
        }
        options.allow_dynamic_vertex_input = true;
        const bool dynamic_device = vulkan->device->IsExtVertexInputDynamicStateSupported();
        {
            PipelineCache cache{*vulkan->device, options};
            cache.Flush();
            REQUIRE(cache.VertexInput() ==
                    (dynamic_device ? VertexInputMode::Dynamic : VertexInputMode::Static));
            REQUIRE(cache.Stats().disk_rejected == 0);
        }
        REQUIRE(CacheFiles(directory.path).size() == (dynamic_device ? 2u : 1u));
        PipelineCache again{*vulkan->device, options};
        again.Flush();
        REQUIRE(again.Stats().disk_rejected == 0);
    }
}


namespace {

using Vulkan::Nvn::ComputeRequest;
using Vulkan::Nvn::GraphicsRequest;
using Vulkan::Nvn::StageProgram;

struct TestProgram {
    std::vector<u8> control;
    std::vector<u8> code;
    u64 hash{};

    [[nodiscard]] StageProgram View() const {
        return {hash, &control, &code};
    }
};

void PutWord(std::vector<u8>& bytes, size_t offset, u32 value) {
    std::memcpy(bytes.data() + offset, &value, sizeof(value));
}

TestProgram MakeTestProgram(u32 stage, std::span<const u32> instructions) {
    const bool compute = stage == 5;
    const u32 header = compute ? 0 : VC::GraphicsHeaderBytes;
    const u32 inst_bytes = header + static_cast<u32>(instructions.size_bytes());
    const u32 c1_offset = (inst_bytes + 0xff) / 0x100 * 0x100;
    TestProgram program;
    program.control.assign(0x100, 0);
    PutWord(program.control, 0, VC::ControlMagic);
    PutWord(program.control, 4, VC::ControlVersion);
    PutWord(program.control, 0x38, inst_bytes);
    PutWord(program.control, 0x40, c1_offset);
    PutWord(program.control, 0x44, c1_offset);
    program.control[0x4c] = 12;
    program.control[0x56] = static_cast<u8>(stage);
    PutWord(program.control, 0x58, compute ? 1 : 8);
    PutWord(program.control, 0x5c, compute ? 1 : 4);
    PutWord(program.control, 0x60, compute ? 1 : 2);
    if (compute) {
        program.control[0xba] = 0x10;
    }
    program.code.assign(c1_offset, 0);
    if (!compute) {
        PutWord(program.code, 0, (stage == 0 ? 1u : 5u) << 10);
    }
    std::memcpy(program.code.data() + header, instructions.data(), instructions.size_bytes());
    program.hash = HashProgramStage(program.control, program.code);
    return program;
}

constexpr std::array<u32, 4> EXIT_INSTRUCTION{0x0000794d, 0, 0x03800000, 0x000fea00};

TestProgram MakeAddProgram(u32 stage, u32 immediate) {
    const std::array<u32, 8> instructions{0x00007810 | (6u << 16), immediate, 0x07ffe0ff,
                                          0x000fe200,              EXIT_INSTRUCTION[0],
                                          EXIT_INSTRUCTION[1],     EXIT_INSTRUCTION[2],
                                          EXIT_INSTRUCTION[3]};
    return MakeTestProgram(stage, instructions);
}

TestProgram MakeTexturedFragment() {
    static constexpr std::array<u32, 52> WORDS{
        0x00067ab9, 0x00815a00, 0x00000800, 0x000fe400, 0x00047ab9, 0x00805a00, 0x00000800,
        0x000fe400, 0x00077ab9, 0x00805c00, 0x00000800, 0x000fe400, 0x06047292, 0x00000004,
        0x0f8efc3f, 0x000fe400, 0x06067292, 0x00000007, 0x0f8efc3f, 0x000fc400, 0x3f057899,
        0x00000014, 0x08011604, 0x000fe400, 0x3f077899, 0x00000014, 0x08011606, 0x000fe200,
        0x00007308, 0x00000000, 0x00001000, 0x001e6400, 0x00047220, 0x00000001, 0x0041c000,
        0x042fe200, 0x00057220, 0x00000005, 0x0041c000, 0x004fca00, 0x04087f60, 0x30000605,
        0x081e03ff, 0x100f4200, 0x04067f60, 0x30000405, 0x081e01ff, 0x000f4200, 0x0000794d,
        0x00000000, 0x03800000, 0x00000000};
    return MakeTestProgram(1, WORDS);
}

ComputeRequest MakeComputeRequest(const TestProgram& program, const TextureOracle* oracle) {
    ComputeRequest request;
    request.program = program.View();
    request.oracle = oracle;
    return request;
}

TestProgram WithColorOutput(TestProgram program) {
    PutWord(program.code, offsetof(Shader::ProgramHeader, ps.omap.target), 0xf);
    program.hash = HashProgramStage(program.control, program.code);
    return program;
}

GraphicsRequest MakeGraphicsRequest(const TestProgram& vertex, const TestProgram& fragment,
                                    const TextureOracle* oracle) {
    GraphicsRequest request;
    request.stages[0] = vertex.View();
    request.stages[1] = fragment.View();
    request.state.topology = 4;
    request.state.depth_mode = 1;
    request.state.window_origin = 1;
    request.state.sample_mask = 0xFFFFFFFFu;
    request.targets.color[0] = VK_FORMAT_R8G8B8A8_UNORM;
    request.oracle = oracle;
    return request;
}

class FreezableOracle final : public TextureOracle {
public:
    struct Gate {
        std::mutex mutex;
        std::condition_variable cv;
        bool open{true};
        std::atomic<int> frozen_queries{};
    };

    [[nodiscard]] TextureInfo Query(u32, const VC::NvnHandleRecord&) const override {
        ++live_queries;
        return answer;
    }
    [[nodiscard]] std::unique_ptr<TextureOracle> Freeze(u32 stage_mask) const override {
        freeze_masks.push_back(stage_mask);
        return std::make_unique<Frozen>(answer, gate);
    }

    void SetGate(bool open) {
        {
            std::scoped_lock lock{gate->mutex};
            gate->open = open;
        }
        gate->cv.notify_all();
    }

    TextureInfo answer{};
    std::shared_ptr<Gate> gate = std::make_shared<Gate>();
    mutable std::vector<u32> freeze_masks;
    mutable int live_queries{};

private:
    class Frozen final : public TextureOracle {
    public:
        Frozen(TextureInfo answer_, std::shared_ptr<Gate> gate_)
            : answer{answer_}, gate{std::move(gate_)} {}
        [[nodiscard]] TextureInfo Query(u32, const VC::NvnHandleRecord&) const override {
            ++gate->frozen_queries;
            std::unique_lock lock{gate->mutex};
            gate->cv.wait_for(lock, std::chrono::seconds(30), [this] { return gate->open; });
            return answer;
        }

    private:
        TextureInfo answer;
        std::shared_ptr<Gate> gate;
    };
};

class UnfreezableOracle final : public TextureOracle {
public:
    [[nodiscard]] TextureInfo Query(u32, const VC::NvnHandleRecord&) const override {
        return {};
    }
};

PipelineCacheOptions AsyncOptions(bool async) {
    PipelineCacheOptions options;
    options.revision = "async-test";
    options.async_compile = async;
    return options;
}

}

TEST_CASE("NVN patches compile control stores and evaluation coordinates", "[nvn][tessellation]") {
    const auto vulkan = MakeHeadlessVulkan();
    if (!vulkan || !vulkan->device->IsTessellationSupported()) {
        SKIP("no Vulkan device with tessellation");
    }
    PipelineCache cache{*vulkan->device, {}};
    const auto vertex = MakeAddProgram(0, 11);
    const auto fragment = MakeAddProgram(1, 22);
    auto request = MakeGraphicsRequest(vertex, fragment, nullptr);
    request.state.topology = 14;
    request.state.patch_vertices = 3;
    constexpr std::array<u32, 8> control_words{
        0xff007322, 0xff, 0x000010ff, 0x000fea00,
        0x0000794d, 0, 0x03800000, 0x000fea00};
    constexpr std::array<u32, 12> eval_words{
        0xff007321, 0x0002f000, 0x00008400, 0x000fea00,
        0xff007322, 0x00007000, 0x000004ff, 0x000fea00,
        0x0000794d, 0, 0x03800000, 0x000fea00};
    auto control = MakeTestProgram(3, control_words);
    PutWord(control.code, 0, 2u << 10);
    PutWord(control.code, 8, 3u << 24);
    control.hash = HashProgramStage(control.control, control.code);
    request.stages[3] = control.View();
    auto eval = MakeTestProgram(4, eval_words);
    PutWord(eval.code, 0, 3u << 10);
    PutWord(eval.control, 0x58, 4);
    PutWord(eval.control, 0x5c, 0x8e7b);
    PutWord(eval.control, 0x64, 0x900);
    eval.hash = HashProgramStage(eval.control, eval.code);
    request.stages[4] = eval.View();
    const auto pipeline = cache.GetGraphics(request);
    REQUIRE(pipeline);
    CHECK(pipeline->stages[3].present);
    CHECK(pipeline->stages[4].present);
    PutWord(eval.control, 0x64, 0x901);
    eval.hash = HashProgramStage(eval.control, eval.code);
    request.stages[4] = eval.View();
    const auto reversed = cache.GetGraphics(request);
    REQUIRE(reversed);
    CHECK(reversed != pipeline);
}

TEST_CASE("NVN geometry stages are rejected before the driver sees them when it cannot use them",
          "[nvn][geometry]") {
    if (std::getenv("EDEN_NX2_EXPERIMENTAL_GEOMETRY") != nullptr) {
        SKIP("EDEN_NX2_EXPERIMENTAL_GEOMETRY overrides the driver default");
    }
    const auto vulkan = MakeHeadlessVulkan();
    if (!vulkan || !vulkan->device->SupportsExperimentalGeometry()) {
        SKIP("no Vulkan device that may use geometry stages");
    }
    PipelineCache cache{*vulkan->device, {}};
    SCOPE_EXIT {
        VideoCommon::SetNativeGeometryAllowed(vulkan->device->SupportsExperimentalGeometry());
    };
    const auto vertex = MakeAddProgram(0, 11);
    const auto fragment = MakeAddProgram(1, 22);
    auto geometry = MakeTestProgram(2, EXIT_INSTRUCTION);
    PutWord(geometry.code, 0, 4u << 10);
    PutWord(geometry.code, 8, 1u << 24);
    PutWord(geometry.code, 12, 7u << 24);
    PutWord(geometry.code, 16, 3);
    geometry.hash = HashProgramStage(geometry.control, geometry.code);
    auto request = MakeGraphicsRequest(vertex, fragment, nullptr);
    request.stages[2] = geometry.View();

    SECTION("allowed") {
        const auto pipeline = cache.GetGraphics(request);
        REQUIRE(pipeline);
        CHECK(pipeline->stages[2].present);
    }
    SECTION("not allowed") {
        VideoCommon::SetNativeGeometryAllowed(false);
        CHECK(cache.GetGraphics(request) == nullptr);
        CHECK(cache.Stats().rejected_shaders == 1);
        CHECK(cache.Stats().graphics_pipelines == 0);
        request.stages[2] = {};
        CHECK(cache.GetGraphics(request) != nullptr);
    }
}

TEST_CASE("Compute shader cache separates identical code with different bank layouts",
          "[nvn][shader-refresh]") {
    const auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    PipelineCache cache{*vulkan->device, {}};
    const TestProgram plain = MakeAddProgram(5, 42);
    TestProgram with_uniform = plain;
    with_uniform.control[0xb1] = 1;
    PutWord(with_uniform.control, 0xba, 0x20);
    with_uniform.hash = HashProgramStage(with_uniform.control, with_uniform.code);
    REQUIRE(plain.code == with_uniform.code);
    const auto first = cache.GetCompute(MakeComputeRequest(plain, nullptr));
    const auto second = cache.GetCompute(MakeComputeRequest(with_uniform, nullptr));
    REQUIRE(first != nullptr);
    REQUIRE(second != nullptr);
    CHECK(first != second);
    CHECK(cache.Stats().lowered_programs == 2);
    CHECK(cache.GetCompute(MakeComputeRequest(plain, nullptr)) == first);
}

TEST_CASE("Shader refresh drops pipelines while retaining existing owners and render passes",
          "[nvn][shader-refresh]") {
    const auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    bool async = false;
    SECTION("synchronous compiles") {}
    SECTION("queued compiles are drained before refresh") {
        async = true;
    }
    VideoCore::ShaderNotify notify;
    PipelineCacheOptions options = AsyncOptions(async);
    options.shader_notify = &notify;
    PipelineCache cache{*vulkan->device, options};
    const TestProgram vertex = MakeAddProgram(0, 23);
    const TestProgram fragment = MakeTexturedFragment();
    const TestProgram program = MakeAddProgram(5, 42);
    FreezableOracle oracle;
    const auto graphics_request = MakeGraphicsRequest(vertex, fragment, &oracle);
    const auto compute_request = MakeComputeRequest(program, &oracle);
    const auto graphics = cache.GetGraphics(graphics_request);
    const auto compute = cache.GetCompute(compute_request);
    REQUIRE(graphics != nullptr);
    REQUIRE(compute != nullptr);
    const VkPipeline graphics_handle = graphics->Handle();
    const VkPipeline compute_handle = *compute->pipeline;
    const VkRenderPass pass = cache.GetRenderPass(graphics_request.targets);
    for (u64 generation = 1; generation <= 3; ++generation) {
        if (async) {
            const auto extra = MakeAddProgram(5, 42 + static_cast<u32>(generation));
            bool not_ready = false;
            static_cast<void>(cache.GetCompute(MakeComputeRequest(extra, &oracle), &not_ready));
        }
        cache.ClearShaders();
        CHECK(cache.ShaderGeneration() == generation);
        CHECK(cache.Stats().graphics_pipelines == 0);
        CHECK(cache.Stats().compute_pipelines == 0);
        CHECK(cache.Stats().lowered_programs == 0);
        CHECK(notify.NumBuildingNoReport() == 0);
        CHECK(graphics->Handle() == graphics_handle);
        CHECK(*compute->pipeline == compute_handle);
        CHECK(cache.GetRenderPass(graphics_request.targets) == pass);
        const auto fresh_graphics = cache.GetGraphics(graphics_request);
        const auto fresh_compute = cache.GetCompute(compute_request);
        REQUIRE(fresh_graphics != nullptr);
        REQUIRE(fresh_compute != nullptr);
        CHECK(fresh_graphics != graphics);
        CHECK(fresh_compute != compute);
        CHECK(fresh_graphics->Handle() != graphics_handle);
        CHECK(*fresh_compute->pipeline != compute_handle);
    }
}

TEST_CASE("TextureOracle cannot be frozen unless it says so", "[nvn]") {
    const UnfreezableOracle oracle;
    REQUIRE(oracle.Freeze(0xFF) == nullptr);
    FreezableOracle freezable;
    REQUIRE(freezable.Freeze(0x3) != nullptr);
    REQUIRE(freezable.freeze_masks == std::vector<u32>{0x3});
}

TEST_CASE("Async compile: a miss is not ready, then a hit; the worker never sees the live oracle",
          "[nvn]") {
    const auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    PipelineCache cache{*vulkan->device, AsyncOptions(true)};
    const TestProgram program = MakeAddProgram(5, 42);
    FreezableOracle oracle;
    const ComputeRequest request = MakeComputeRequest(program, &oracle);

    bool not_ready = false;
    REQUIRE(cache.GetCompute(request, &not_ready) == nullptr);
    REQUIRE(not_ready);
    REQUIRE(oracle.freeze_masks == std::vector<u32>{1u << 5});
    not_ready = false;
    const auto while_compiling = cache.GetCompute(request, &not_ready);
    REQUIRE((while_compiling != nullptr) != not_ready);

    cache.Flush();
    not_ready = true;
    const auto pipeline = cache.GetCompute(request, &not_ready);
    REQUIRE(pipeline != nullptr);
    REQUIRE_FALSE(not_ready);
    REQUIRE(cache.GetCompute(request, &not_ready) == pipeline);
    REQUIRE(cache.GetCompute(request) == pipeline);

    const auto stats = cache.Stats();
    REQUIRE(stats.async_queued == 1);
    REQUIRE(stats.compiled_at_runtime == 1);
    REQUIRE(stats.async_failed == 0);
    REQUIRE(stats.async_not_ready >= 1);
    REQUIRE(oracle.live_queries == 0);
}

TEST_CASE("Async compile: many programs compile concurrently and each is delivered once",
          "[nvn]") {
    const auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    PipelineCache cache{*vulkan->device, AsyncOptions(true)};
    constexpr u32 COUNT = 16;
    std::vector<TestProgram> programs;
    for (u32 i = 0; i < COUNT; ++i) {
        programs.push_back(MakeAddProgram(5, 100 + i));
    }
    FreezableOracle oracle;
    for (int round = 0; round < 3; ++round) {
        for (const TestProgram& program : programs) {
            bool not_ready = false;
            [[maybe_unused]] const auto pipeline =
                cache.GetCompute(MakeComputeRequest(program, &oracle), &not_ready);
        }
    }
    cache.Flush();
    std::set<const void*> distinct;
    for (const TestProgram& program : programs) {
        bool not_ready = false;
        const auto pipeline = cache.GetCompute(MakeComputeRequest(program, &oracle), &not_ready);
        REQUIRE(pipeline != nullptr);
        REQUIRE_FALSE(not_ready);
        distinct.insert(pipeline.get());
    }
    REQUIRE(distinct.size() == COUNT);
    const auto stats = cache.Stats();
    REQUIRE(stats.async_queued == COUNT);
    REQUIRE(stats.compiled_at_runtime == COUNT);
    REQUIRE(stats.async_failed == 0);
}

TEST_CASE("Async compile: graphics answers at request time and keeps variants", "[nvn]") {
    const auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    PipelineCache cache{*vulkan->device, AsyncOptions(true)};
    const TestProgram vertex = MakeAddProgram(0, 7);
    const TestProgram fragment = MakeTexturedFragment();
    FreezableOracle oracle;
    oracle.answer.type = Shader::TextureType::Color2D;
    const GraphicsRequest request = MakeGraphicsRequest(vertex, fragment, &oracle);

    oracle.SetGate(false);
    bool not_ready = false;
    REQUIRE(cache.GetGraphics(request, &not_ready) == nullptr);
    REQUIRE(not_ready);
    REQUIRE(oracle.freeze_masks == std::vector<u32>{0b00011});
    oracle.answer.type = Shader::TextureType::Color2DRect;
    oracle.SetGate(true);
    cache.Flush();
    REQUIRE(oracle.gate->frozen_queries.load() > 0);
    REQUIRE(oracle.live_queries == 0);

    not_ready = false;
    REQUIRE(cache.GetGraphics(request, &not_ready) == nullptr);
    REQUIRE(not_ready);
    cache.Flush();
    const auto array_variant = cache.GetGraphics(request, &not_ready);
    REQUIRE(array_variant != nullptr);
    REQUIRE_FALSE(not_ready);
    REQUIRE_FALSE(array_variant->queries.empty());
    for (const TextureQuery& query : array_variant->queries) {
        REQUIRE(query.info.type == Shader::TextureType::Color2DRect);
    }
    oracle.answer.type = Shader::TextureType::Color2D;
    const auto plain_variant = cache.GetGraphics(request, &not_ready);
    REQUIRE(plain_variant != nullptr);
    REQUIRE_FALSE(not_ready);
    REQUIRE(plain_variant != array_variant);
    for (const TextureQuery& query : plain_variant->queries) {
        REQUIRE(query.info.type == Shader::TextureType::Color2D);
    }
    const auto stats = cache.Stats();
    REQUIRE(stats.async_queued == 2);
    REQUIRE(stats.variants_retranslated == 1);
    REQUIRE(stats.async_failed == 0);
}

TEST_CASE("Async compile: the shader notifier counts queued and running compiles", "[nvn]") {
    const auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    VideoCore::ShaderNotify notify;
    PipelineCacheOptions options = AsyncOptions(true);
    options.shader_notify = &notify;
    PipelineCache cache{*vulkan->device, std::move(options)};
    const TestProgram vertex = MakeAddProgram(0, 7);
    const TestProgram fragment = MakeTexturedFragment();
    FreezableOracle oracle;
    oracle.answer.type = Shader::TextureType::Color2D;
    const GraphicsRequest request = MakeGraphicsRequest(vertex, fragment, &oracle);
    REQUIRE(notify.NumBuildingNoReport() == 0);

    oracle.SetGate(false);
    bool not_ready = false;
    REQUIRE(cache.GetGraphics(request, &not_ready) == nullptr);
    REQUIRE(not_ready);
    REQUIRE(notify.NumBuildingNoReport() == 1);
    not_ready = false;
    [[maybe_unused]] const auto again = cache.GetGraphics(request, &not_ready);
    REQUIRE(notify.NumBuildingNoReport() == 1);

    oracle.SetGate(true);
    cache.Flush();
    REQUIRE(notify.NumBuildingNoReport() == 0);
    REQUIRE(cache.Stats().async_queued == 1);
    REQUIRE(notify.ShadersBuilding() == 1);

    not_ready = false;
    REQUIRE(cache.GetGraphics(request, &not_ready) != nullptr);
    REQUIRE(notify.NumBuildingNoReport() == 0);

    const TestProgram compute = MakeAddProgram(5, 42);
    FreezableOracle compute_oracle;
    not_ready = false;
    REQUIRE(cache.GetCompute(MakeComputeRequest(compute, &compute_oracle), &not_ready) == nullptr);
    cache.Flush();
    REQUIRE(notify.NumBuildingNoReport() == 0);
    REQUIRE(cache.Stats().async_queued == 2);
}

TEST_CASE("VTX-HLE clears the title shader caches once after emulated GPU use",
          "[nvn][vtxhle][shader-cache-transition]") {
    using namespace VideoCommon;
    TempDirectory directory;
    const auto title = directory.path / "0400c3f00006e000";
    const auto other = directory.path / "other-title";
    const auto legacy = title / MKW_EMULATED_CACHE_SUBDIR;
    std::filesystem::create_directories(legacy);
    std::filesystem::create_directories(other);
    const auto portable = title / "nvn_pipelines.k1234.bin";
    const auto driver = title / NVN_DRIVER_CACHE_FILE_NAME;
    const auto unrelated = title / "notes.txt";
    std::ofstream(portable) << "nvn";
    std::ofstream(driver) << "driver";
    std::ofstream(unrelated) << "notes";
    std::ofstream(other / "vulkan.bin") << "other";
    CHECK(ClearShaderCachesForNvn(title, true) == NvnCacheTransition::Unchanged);
    CHECK(std::filesystem::exists(portable));
    CHECK(std::filesystem::exists(driver));

    for (auto name : EMULATED_VULKAN_CACHE_FILES) {
        std::ofstream(legacy / name) << "legacy";
    }
    std::ofstream(title / "opengl.bin") << "gl";
    CHECK(ClearShaderCachesForNvn(title, true) == NvnCacheTransition::Cleared);
    CHECK_FALSE(std::filesystem::exists(portable));
    CHECK_FALSE(std::filesystem::exists(driver));
    CHECK_FALSE(std::filesystem::exists(title / "opengl.bin"));
    CHECK(std::filesystem::is_empty(legacy));
    CHECK(std::filesystem::exists(unrelated));
    CHECK(std::filesystem::exists(other / "vulkan.bin"));

    std::ofstream(portable) << "fresh NVN cache";
    CHECK(ClearShaderCachesForNvn(title, true) == NvnCacheTransition::Unchanged);
    CHECK(std::filesystem::exists(portable));
    CHECK(ClearShaderCachesForNvn(directory.path / "missing", false) ==
          NvnCacheTransition::Unchanged);
}

TEST_CASE("Graphics lookahead builds the next pipeline without skipping a draw",
          "[nvn][pipeline-lookahead]") {
    const auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    auto options = AsyncOptions(false);
    options.prefetch_graphics = true;
    PipelineCache cache{*vulkan->device, options};
    const auto vertex = MakeAddProgram(0, 12);
    const auto fragment = MakeTexturedFragment();
    FreezableOracle oracle;
    const auto first = MakeGraphicsRequest(vertex, fragment, &oracle);
    auto next = first;
    next.targets.color[0] = VK_FORMAT_R32_UINT;
    REQUIRE(cache.GetGraphics(first, nullptr, [&](u64 current_key) {
        cache.PrefetchGraphics(first, current_key);
        cache.PrefetchGraphics(next, current_key);
        cache.PrefetchGraphics(next, current_key);
    }));
    bool waiting = true;
    REQUIRE(cache.GetGraphics(next, &waiting));
    CHECK_FALSE(waiting);
    cache.Flush();
    const auto stats = cache.Stats();
    CHECK(stats.compiled_at_runtime == 2);
    CHECK(stats.prefetch_queued == 1);
    CHECK(stats.prefetch_used == 1);
    CHECK(stats.async_not_ready == 0);
}

TEST_CASE("A draw claims a queued prefetch while all compile workers are busy",
          "[nvn][pipeline-lookahead]") {
    using namespace std::chrono_literals;
    const auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    auto options = AsyncOptions(false);
    options.prefetch_graphics = true;
    PipelineCache cache{*vulkan->device, options};
    const auto fragment = MakeTexturedFragment();
    FreezableOracle blocked;
    blocked.SetGate(false);
    SCOPE_EXIT { blocked.SetGate(true); };

    const auto workers = std::clamp(std::thread::hardware_concurrency() / 3, 2u, 4u);
    for (u32 i = 0; i < workers; ++i) {
        const auto vertex = MakeAddProgram(0, 12 + i);
        cache.PrefetchGraphics(MakeGraphicsRequest(vertex, fragment, &blocked), 0);
    }
    FreezableOracle live;
    const auto vertex = MakeAddProgram(0, 24);
    const auto request = MakeGraphicsRequest(vertex, fragment, &live);
    cache.PrefetchGraphics(request, 0);
    REQUIRE(cache.Stats().prefetch_queued == workers + 1);

    auto demand = std::async(std::launch::async, [&] { return cache.GetGraphics(request); });
    const bool ready = demand.wait_for(5s) == std::future_status::ready;
    blocked.SetGate(true);
    REQUIRE(ready);
    const auto result = demand.get();
    REQUIRE(result);
    cache.Flush();
    CHECK(cache.GetGraphics(request) == result);
    CHECK(cache.Stats().compiled_at_runtime == workers + 1);
    CHECK(cache.Stats().prefetch_used == 1);
}

TEST_CASE("Lookahead defers an uncaptured texture query without rejecting the program",
          "[nvn][pipeline-lookahead]") {
    const auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    class PartialOracle final : public TextureOracle {
    public:
        TextureInfo Query(u32, const VC::NvnHandleRecord&) const override {
            throw Vulkan::Nvn::UncapturedTextureQuery{};
        }
        std::unique_ptr<TextureOracle> Freeze(u32) const override {
            return std::make_unique<PartialOracle>();
        }
    } partial;
    auto options = AsyncOptions(false);
    options.prefetch_graphics = true;
    PipelineCache cache{*vulkan->device, options};
    const auto vertex = MakeAddProgram(0, 12);
    const auto fragment = MakeTexturedFragment();
    const auto preview = MakeGraphicsRequest(vertex, fragment, &partial);
    cache.PrefetchGraphics(preview, 0);
    cache.Flush();
    CHECK(cache.Stats().prefetch_queued == 1);
    CHECK(cache.Stats().graphics_pipelines == 0);
    FreezableOracle live;
    live.answer.type = Shader::TextureType::Color2DRect;
    const auto request = MakeGraphicsRequest(vertex, fragment, &live);
    const auto pipeline = cache.GetGraphics(request);
    REQUIRE(pipeline);
    CHECK(pipeline->QueriesMatch(live));
    cache.PrefetchGraphics(preview, 0);
    CHECK(cache.GetGraphics(request) == pipeline);
    CHECK(cache.Stats().translation_failures == 0);
    CHECK(cache.Stats().rejected_shaders == 0);
    CHECK(cache.Stats().compiled_at_runtime == 1);
}

TEST_CASE("Async compile off: nothing is counted as building", "[nvn]") {
    const auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    VideoCore::ShaderNotify notify;
    PipelineCacheOptions options = AsyncOptions(false);
    options.shader_notify = &notify;
    PipelineCache cache{*vulkan->device, std::move(options)};
    const TestProgram program = MakeAddProgram(5, 77);
    FreezableOracle oracle;
    REQUIRE(cache.GetCompute(MakeComputeRequest(program, &oracle)) != nullptr);
    REQUIRE(notify.NumBuildingNoReport() == 0);
    REQUIRE(notify.ShadersBuilding() == 0);
}

TEST_CASE("Async compile: a rejected program is counted, cached as rejected and never fatal",
          "[nvn]") {
    const auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    PipelineCache cache{*vulkan->device, AsyncOptions(true)};
    TestProgram garbage = MakeAddProgram(5, 1);
    std::mt19937 random(5);
    for (size_t i = 0; i < 32; ++i) {
        garbage.code[i] = static_cast<u8>(random());
    }
    garbage.hash = HashProgramStage(garbage.control, garbage.code);
    FreezableOracle oracle;
    const ComputeRequest request = MakeComputeRequest(garbage, &oracle);

    bool not_ready = false;
    REQUIRE(cache.GetCompute(request, &not_ready) == nullptr);
    cache.Flush();
    for (int i = 0; i < 3; ++i) {
        not_ready = true;
        REQUIRE(cache.GetCompute(request, &not_ready) == nullptr);
        REQUIRE_FALSE(not_ready);
    }
    const auto stats = cache.Stats();
    REQUIRE(stats.compiled_at_runtime == 0);
    REQUIRE(stats.translation_failures >= 1);
    REQUIRE(stats.rejected_shaders == 1);
    REQUIRE(stats.async_queued <= 1);

    const TestProgram vertex = MakeAddProgram(0, 7);
    TestProgram bad_fragment = MakeTexturedFragment();
    PutWord(bad_fragment.control, 0, 0x12345678);
    bad_fragment.hash = HashProgramStage(bad_fragment.control, bad_fragment.code);
    const GraphicsRequest graphics = MakeGraphicsRequest(vertex, bad_fragment, &oracle);
    not_ready = false;
    REQUIRE(cache.GetGraphics(graphics, &not_ready) == nullptr);
    cache.Flush();
    not_ready = true;
    REQUIRE(cache.GetGraphics(graphics, &not_ready) == nullptr);
    REQUIRE_FALSE(not_ready);
}

TEST_CASE("Async compile off: every lookup is synchronous", "[nvn]") {
    const auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    const TestProgram program = MakeAddProgram(5, 9);
    FreezableOracle oracle;

    SECTION("setting off, caller asks for not_ready") {
        PipelineCache cache{*vulkan->device, AsyncOptions(false)};
        bool not_ready = true;
        const auto pipeline = cache.GetCompute(MakeComputeRequest(program, &oracle), &not_ready);
        REQUIRE(pipeline != nullptr);
        REQUIRE_FALSE(not_ready);
        REQUIRE(oracle.freeze_masks.empty());
        REQUIRE(cache.Stats().async_queued == 0);
        REQUIRE(cache.Stats().compiled_at_runtime == 1);
    }
    SECTION("setting on, caller cannot skip") {
        PipelineCache cache{*vulkan->device, AsyncOptions(true)};
        REQUIRE(cache.GetCompute(MakeComputeRequest(program, &oracle)) != nullptr);
        REQUIRE(cache.Stats().async_queued == 0);
        REQUIRE(cache.Stats().compiled_at_runtime == 1);
    }
    SECTION("setting on, oracle cannot be frozen") {
        PipelineCache cache{*vulkan->device, AsyncOptions(true)};
        const UnfreezableOracle live;
        bool not_ready = true;
        const auto pipeline = cache.GetCompute(MakeComputeRequest(program, &live), &not_ready);
        REQUIRE(pipeline != nullptr);
        REQUIRE_FALSE(not_ready);
        REQUIRE(cache.Stats().async_queued == 0);
        REQUIRE(cache.GetCompute(MakeComputeRequest(program, &live), &not_ready) == pipeline);
    }
    SECTION("graphics, setting off") {
        PipelineCache cache{*vulkan->device, AsyncOptions(false)};
        bool not_ready = true;
        const auto pipeline = cache.GetGraphics(
            MakeGraphicsRequest(MakeAddProgram(0, 3), MakeTexturedFragment(), &oracle),
            &not_ready);
        REQUIRE(pipeline != nullptr);
        REQUIRE_FALSE(not_ready);
        REQUIRE(cache.Stats().async_queued == 0);
    }
}

TEST_CASE("Async compile: compiles are written to the disk cache and a warm cache is not "
          "compiled again",
          "[nvn]") {
    const auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    TempDirectory directory;
    PipelineCacheOptions options = AsyncOptions(true);
    options.directory = directory.path;
    const TestProgram program = MakeAddProgram(5, 77);
    FreezableOracle oracle;
    {
        PipelineCache cold{*vulkan->device, options};
        cold.Flush();
        bool not_ready = false;
        REQUIRE(cold.GetCompute(MakeComputeRequest(program, &oracle), &not_ready) == nullptr);
        REQUIRE(not_ready);
        cold.Flush();
        REQUIRE(cold.GetCompute(MakeComputeRequest(program, &oracle), &not_ready) != nullptr);
        REQUIRE(cold.Stats().compiled_at_runtime == 1);
        REQUIRE(cold.Stats().disk_entries_written >= 2);
    }
    PipelineCache warm{*vulkan->device, options};
    bool not_ready = false;
    [[maybe_unused]] const auto early =
        warm.GetCompute(MakeComputeRequest(program, &oracle), &not_ready);
    warm.Flush();
    not_ready = true;
    REQUIRE(warm.GetCompute(MakeComputeRequest(program, &oracle), &not_ready) != nullptr);
    REQUIRE_FALSE(not_ready);
    const auto stats = warm.Stats();
    REQUIRE(stats.loaded == 1);
    REQUIRE(stats.compiled_at_runtime == 0);
    REQUIRE(stats.async_queued == 0);
    REQUIRE(stats.preload_waits == 0);
}

namespace {

struct ProgressEvent {
    VideoCore::LoadCallbackStage stage;
    size_t value;
    size_t total;
};

struct ProgressRecorder {
    VideoCore::LoadProgressSink sink;
    std::mutex mutex;
    std::vector<ProgressEvent> events;

    ProgressRecorder() {
        sink.Set([this](VideoCore::LoadCallbackStage stage, size_t value, size_t total) {
            std::scoped_lock lock{mutex};
            events.push_back({stage, value, total});
        });
    }
};

}

TEST_CASE("Preload reports Prepare, Build done/total and Complete to the loading screen",
          "[nvn]") {
    using VideoCore::LoadCallbackStage;
    const auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    TempDirectory directory;
    PipelineCacheOptions options = AsyncOptions(true);
    options.directory = directory.path;
    constexpr u32 COUNT = 3;
    FreezableOracle oracle;
    ProgressRecorder cold_progress;
    {
        options.load_progress = &cold_progress.sink;
        PipelineCache cold{*vulkan->device, options};
        cold.Flush();
        for (u32 i = 0; i < COUNT; ++i) {
            bool not_ready = false;
            const TestProgram program = MakeAddProgram(5, 200 + i);
            REQUIRE(cold.GetCompute(MakeComputeRequest(program, &oracle), &not_ready) == nullptr);
            cold.Flush();
        }
        REQUIRE(cold.Stats().compiled_at_runtime == COUNT);
    }
    REQUIRE(cold_progress.events.empty());

    ProgressRecorder progress;
    options.load_progress = &progress.sink;
    PipelineCache warm{*vulkan->device, options};
    warm.Flush();
    REQUIRE(warm.Stats().loaded == COUNT);

    std::scoped_lock lock{progress.mutex};
    const std::vector<ProgressEvent>& events = progress.events;
    REQUIRE(events.size() >= 4);
    REQUIRE(events.front().stage == LoadCallbackStage::Prepare);
    REQUIRE(events[1].stage == LoadCallbackStage::Build);
    REQUIRE(events[1].value == 0);
    REQUIRE(events[1].total == COUNT);
    REQUIRE(events.back().stage == LoadCallbackStage::Complete);
    size_t previous = 0;
    for (size_t i = 1; i + 1 < events.size(); ++i) {
        REQUIRE(events[i].stage == LoadCallbackStage::Build);
        REQUIRE(events[i].total == COUNT);
        REQUIRE(events[i].value >= previous);
        REQUIRE(events[i].value <= COUNT);
        previous = events[i].value;
    }
    REQUIRE(events[events.size() - 2].value == COUNT);
}

TEST_CASE("Preload reports nothing without a sink or with preload off", "[nvn]") {
    const auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    TempDirectory directory;
    PipelineCacheOptions options = AsyncOptions(true);
    options.directory = directory.path;
    FreezableOracle oracle;
    {
        PipelineCache cold{*vulkan->device, options};
        cold.Flush();
        bool not_ready = false;
        const TestProgram program = MakeAddProgram(5, 210);
        REQUIRE(cold.GetCompute(MakeComputeRequest(program, &oracle), &not_ready) == nullptr);
        cold.Flush();
    }
    SECTION("no sink: loads as before") {
        PipelineCache warm{*vulkan->device, options};
        warm.Flush();
        REQUIRE(warm.Stats().loaded == 1);
    }
    SECTION("preload off: nothing is rebuilt, nothing reported") {
        ProgressRecorder progress;
        options.load_progress = &progress.sink;
        options.preload = false;
        PipelineCache warm{*vulkan->device, options};
        warm.Flush();
        REQUIRE(progress.events.empty());
    }
}

TEST_CASE("The load progress sink forwards to the callback set and ignores calls without one",
          "[nvn]") {
    using VideoCore::LoadCallbackStage;
    VideoCore::LoadProgressSink sink;
    sink.Report(LoadCallbackStage::Build, 1, 2);
    size_t calls = 0;
    size_t last_value = 0;
    sink.Set([&](LoadCallbackStage stage, size_t value, size_t total) {
        ++calls;
        last_value = value;
        REQUIRE(stage == LoadCallbackStage::Build);
        REQUIRE(total == 2);
    });
    sink.Report(LoadCallbackStage::Build, 2, 2);
    REQUIRE(calls == 1);
    REQUIRE(last_value == 2);
    sink.Clear();
    sink.Report(LoadCallbackStage::Build, 1, 2);
    REQUIRE(calls == 1);
}

TEST_CASE("Disk cache settings: off means no file is read, written or created", "[nvn]") {
    namespace fs = std::filesystem;
    const auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    TempDirectory directory;
    const auto vkcache = directory.path / "nvn_pipelines.vkcache";
    const TestProgram program = MakeAddProgram(5, 91);
    FreezableOracle oracle;
    const auto compile_one = [&](const PipelineCacheOptions& options) {
        PipelineCache cache{*vulkan->device, options};
        cache.Flush();
        REQUIRE(cache.GetCompute(MakeComputeRequest(program, &oracle)) != nullptr);
        cache.Flush();
        return cache.Stats();
    };

    SECTION("the driver cache file on: it is created next to the pipeline file") {
        PipelineCacheOptions options = AsyncOptions(false);
        options.directory = directory.path;
        REQUIRE(compile_one(options).compiled_at_runtime == 1);
        REQUIRE(fs::exists(vkcache));
        REQUIRE(CacheFiles(directory.path).size() == 1);
    }
    SECTION("the driver cache file off: pipelines are cached on disk, the driver's blob is not") {
        PipelineCacheOptions options = AsyncOptions(false);
        options.directory = directory.path;
        options.driver_cache_file = false;
        REQUIRE(compile_one(options).compiled_at_runtime == 1);
        REQUIRE_FALSE(fs::exists(vkcache));
        REQUIRE(CacheFiles(directory.path).size() == 1);
        REQUIRE(compile_one(options).loaded == 1);
        REQUIRE_FALSE(fs::exists(vkcache));
    }
    SECTION("the driver cache file off leaves an existing file alone") {
        const std::vector<u8> old_blob(8, 0x5A);
        WriteBytes(vkcache, old_blob);
        PipelineCacheOptions options = AsyncOptions(false);
        options.directory = directory.path;
        options.driver_cache_file = false;
        REQUIRE(compile_one(options).compiled_at_runtime == 1);
        REQUIRE(fs::file_size(vkcache) == old_blob.size());
    }
    SECTION("no directory (disk shader cache off): nothing is loaded or written") {
        PipelineCacheOptions options = AsyncOptions(false);
        const auto cold = compile_one(options);
        REQUIRE(cold.compiled_at_runtime == 1);
        REQUIRE(cold.disk_entries_written == 0);
        const auto again = compile_one(options);
        REQUIRE(again.loaded == 0);
        REQUIRE(again.compiled_at_runtime == 1);
        REQUIRE(fs::is_empty(directory.path));
    }
}
TEST_CASE("Async compile: a new build with the same translation sources loads the pipelines of "
          "the one before; a changed translation compiles again",
          "[nvn]") {
    const auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    TempDirectory directory;
    PipelineCacheOptions options = AsyncOptions(true);
    options.directory = directory.path;
    options.translation_epoch = "translation-sources-1";
    options.revision = "build-1";
    const TestProgram program = MakeAddProgram(5, 78);
    FreezableOracle oracle;
    {
        PipelineCache first_build{*vulkan->device, options};
        first_build.Flush();
        bool not_ready = false;
        REQUIRE(first_build.GetCompute(MakeComputeRequest(program, &oracle), &not_ready) ==
                nullptr);
        first_build.Flush();
        REQUIRE(first_build.GetCompute(MakeComputeRequest(program, &oracle), &not_ready) !=
                nullptr);
        REQUIRE(first_build.Stats().compiled_at_runtime == 1);
    }
    SECTION("same translation sources, new revision: loaded, not compiled") {
        options.revision = "build-2";
        PipelineCache second_build{*vulkan->device, options};
        second_build.Flush();
        bool not_ready = true;
        REQUIRE(second_build.GetCompute(MakeComputeRequest(program, &oracle), &not_ready) !=
                nullptr);
        REQUIRE_FALSE(not_ready);
        const auto stats = second_build.Stats();
        REQUIRE(stats.disk_rejected == 0);
        REQUIRE(stats.loaded == 1);
        REQUIRE(stats.compiled_at_runtime == 0);
    }
    SECTION("changed translation sources: the old file is not used") {
        options.revision = "build-2";
        options.translation_epoch = "translation-sources-2";
        PipelineCache second_build{*vulkan->device, options};
        second_build.Flush();
        const auto stats = second_build.Stats();
        REQUIRE(stats.disk_rejected == 0);
        REQUIRE(stats.loaded == 0);
        bool not_ready = false;
        REQUIRE(second_build.GetCompute(MakeComputeRequest(program, &oracle), &not_ready) ==
                nullptr);
        REQUIRE(not_ready);
        second_build.Flush();
        REQUIRE(second_build.Stats().compiled_at_runtime == 1);
    }
}


namespace {

using Vulkan::Nvn::DynamicFixedState;
using Vulkan::Nvn::TranslationState;
using Vulkan::Nvn::VertexInputMode;

PipelineCacheOptions GplOptions() {
    PipelineCacheOptions options;
    options.revision = "gpl-test";
    options.async_compile = true;
    options.graphics_pipeline_library = true;
    return options;
}

std::string TranslationBytes(GraphicsFixedState state, const RenderPassKey& targets) {
    Vulkan::Nvn::MakeKeyState(state, VertexInputMode::Dynamic, false);
    const TranslationState translation =
        Vulkan::Nvn::MakeTranslationState(state, targets, VertexInputMode::Dynamic, false);
    return std::string(reinterpret_cast<const char*>(&translation), sizeof(translation));
}

GraphicsFixedState TrianglesState() {
    GraphicsFixedState s{};
    s.topology = 4;
    s.polygon = VC::PolygonState::Defaults();
    s.color = VC::ColorState::Defaults();
    s.channel_mask = 0xFFFF'FFFFu;
    s.sample_mask = 0xFFFF'FFFFu;
    s.depth_mode = 1;
    s.window_origin = 1;
    s.depth_stencil = VC::DepthStencilState::Defaults();
    s.blend.fill(VC::BlendState::Defaults());
    s.attributes[0] = 0x25u;
    s.attributes[1] = 0x0Au | (16u << 8);
    s.stream_stride[0] = 32;
    return s;
}

}

TEST_CASE("Shader refresh rebuilds GPL shader parts and drains optimization workers",
          "[nvn][shader-refresh]") {
    const auto vulkan = MakeHeadlessVulkan({.nvn_hle = true, .nvn_pipeline_library = true});
    if (!vulkan || !vulkan->device->IsExtGraphicsPipelineLibrarySupported()) {
        SKIP("no Vulkan device with VK_EXT_graphics_pipeline_library");
    }
    PipelineCache cache{*vulkan->device, GplOptions()};
    const auto vertex = MakeAddProgram(0, 14);
    const auto fragment = MakeTexturedFragment();
    FreezableOracle oracle;
    const auto request = MakeGraphicsRequest(vertex, fragment, &oracle);
    const auto first = cache.GetGraphics(request);
    REQUIRE(first != nullptr);
    REQUIRE(first->fast_linked);
    cache.ClearShaders();
    CHECK(cache.ShaderGeneration() == 1);
    const auto before = cache.Stats();
    CHECK(before.graphics_pipelines == 0);
    CHECK(before.lowered_programs == 0);
    const auto second = cache.GetGraphics(request);
    REQUIRE(second != nullptr);
    REQUIRE(second->fast_linked);
    CHECK(second != first);
    CHECK(first->Handle() != VK_NULL_HANDLE);
    CHECK(cache.Stats().gpl_translations_reused == before.gpl_translations_reused);
    CHECK(cache.Stats().gpl_cached_links == before.gpl_cached_links);
    cache.Flush();
}

TEST_CASE("TranslationState holds the state the translation reads and nothing else", "[nvn]") {
    RenderPassKey targets;
    targets.color[0] = VK_FORMAT_R8G8B8A8_UNORM;
    targets.depth = VK_FORMAT_D32_SFLOAT;
    const GraphicsFixedState base = TrianglesState();
    const std::string reference = TranslationBytes(base, targets);

    SECTION("pipeline state outside the shaders shares the translation") {
        std::vector<GraphicsFixedState> same;
        GraphicsFixedState s = base;
        s.polygon = VC::PolygonState::WithCullFace(base.polygon, VC::STATE_FACE_BACK);
        same.push_back(s);
        s = base;
        s.polygon = VC::PolygonState::WithFrontFace(base.polygon, 0);
        same.push_back(s);
        s = base;
        s.depth_stencil = VC::DepthStencilState::WithDepthTestEnable(base.depth_stencil, 1);
        s.depth_stencil = VC::DepthStencilState::WithDepthFunc(s.depth_stencil, 3);
        same.push_back(s);
        s = base;
        s.depth_stencil = VC::DepthStencilState::WithStencilTestEnable(base.depth_stencil, 1);
        same.push_back(s);
        s = base;
        s.color = VC::ColorState::WithBlendEnabled(base.color, 0, true);
        s.blend[0] = VC::BlendState::WithSrcRgbFunc(VC::BlendState::Defaults(), 5);
        same.push_back(s);
        s = base;
        s.channel_mask = 0x7777'7777u;
        same.push_back(s);
        s = base;
        s.sample_mask = 0x0000'000Fu;
        s.depth_clamp = 1;
        same.push_back(s);
        s = base;
        s.attributes[0] = 0x26u | (4u << 8);
        s.stream_stride[0] = 48;
        s.stream_divisor[0] = 2;
        same.push_back(s);
        s = base;
        s.topology = 5;
        same.push_back(s);
        for (const GraphicsFixedState& variant : same) {
            REQUIRE(TranslationBytes(variant, targets) == reference);
        }
        RenderPassKey other_float = targets;
        other_float.color[0] = VK_FORMAT_R16G16B16A16_SFLOAT;
        other_float.depth = VK_FORMAT_D24_UNORM_S8_UINT;
        other_float.samples = 4;
        REQUIRE(TranslationBytes(base, other_float) == reference);
    }

    SECTION("state the translation reads changes it") {
        std::vector<GraphicsFixedState> different;
        GraphicsFixedState s = base;
        s.topology = 0;
        different.push_back(s);
        s = base;
        s.topology = 12;
        different.push_back(s);
        s = base;
        s.depth_mode = 0;
        different.push_back(s);
        s = base;
        s.color = VC::ColorState::WithAlphaFunc(base.color, 2);
        different.push_back(s);
        s = base;
        s.color = VC::ColorState::WithBlendEnabled(base.color, 0, true);
        s.blend[0] = VC::BlendState::WithSrcRgbFunc(VC::BlendState::Defaults(), 0x10);
        different.push_back(s);
        s = base;
        s.attributes[0] = 0x27u;
        different.push_back(s);
        s = base;
        s.topology = 0;
        s.point_size_bits = std::bit_cast<u32>(4.0f);
        different.push_back(s);
        std::set<std::string> seen{reference};
        for (const GraphicsFixedState& variant : different) {
            REQUIRE(seen.insert(TranslationBytes(variant, targets)).second);
        }
        GraphicsFixedState alpha = base;
        alpha.color = VC::ColorState::WithAlphaFunc(base.color, 2);
        GraphicsFixedState alpha_ref = alpha;
        alpha_ref.alpha_ref_bits = std::bit_cast<u32>(0.5f);
        REQUIRE(TranslationBytes(alpha, targets) != TranslationBytes(alpha_ref, targets));
        RenderPassKey integer = targets;
        integer.color[0] = VK_FORMAT_R32_UINT;
        REQUIRE(TranslationBytes(base, integer) != reference);
        RenderPassKey second_integer = targets;
        second_integer.color[3] = VK_FORMAT_R16G16_SINT;
        REQUIRE(TranslationBytes(base, second_integer) != reference);
    }
}

TEST_CASE("Dynamic fixed state: the static create info and the per-draw values agree", "[nvn]") {
    const auto vulkan = MakeHeadlessVulkan({.nvn_hle = true, .nvn_pipeline_library = true});
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    RenderPassKey targets;
    targets.color[0] = VK_FORMAT_R8G8B8A8_UNORM;
    targets.depth = VK_FORMAT_D24_UNORM_S8_UINT;
    std::vector<GraphicsFixedState> states;
    for (u32 i = 0; i < 12; ++i) {
        GraphicsFixedState s = TrianglesState();
        s.polygon = VC::PolygonState::WithCullFace(s.polygon, i % 4);
        s.polygon = VC::PolygonState::WithFrontFace(s.polygon, i % 2);
        s.polygon = VC::PolygonState::WithPolygonMode(s.polygon, i % 3);
        s.polygon = VC::PolygonState::WithOffsetEnables(s.polygon, (i % 3) == 0 ? 4 : 0);
        s.depth_clamp = i % 2;
        s.provoking_first = (i / 2) % 2;
        s.depth_stencil = VC::DepthStencilState::WithDepthTestEnable(s.depth_stencil, i % 2);
        s.depth_stencil = VC::DepthStencilState::WithDepthWriteEnable(s.depth_stencil, (i / 2) % 2);
        s.depth_stencil = VC::DepthStencilState::WithDepthFunc(s.depth_stencil, 1 + i % 8);
        s.depth_stencil = VC::DepthStencilState::WithStencilTestEnable(s.depth_stencil, (i / 3) % 2);
        s.depth_stencil = VC::DepthStencilState::WithStencilOps(
            s.depth_stencil, VC::STATE_FACE_FRONT, 1 + i % 8, 1 + (i + 1) % 8, 1 + (i + 2) % 8);
        s.depth_stencil =
            VC::DepthStencilState::WithStencilFunc(s.depth_stencil, VC::STATE_FACE_BACK, 1 + i % 8);
        states.push_back(s);
    }
    const auto describe = [&](const GraphicsFixedState& state, bool dynamic_fixed,
                              Vulkan::Nvn::GraphicsPipelineDescription& out,
                              bool has_tessellation = false) {
        std::vector<std::string> issues;
        Vulkan::Nvn::DescribeGraphicsPipeline(*vulkan->device,
                                              Vulkan::Nvn::GraphicsPipelineParams{
                                                  .state = &state,
                                                  .targets = &targets,
                                                  .has_tessellation = has_tessellation,
                                                  .vertex_input = VertexInputMode::Dynamic,
                                                  .dynamic_fixed = dynamic_fixed,
                                              },
                                              out, issues);
    };
    const auto dynamic_polygon_mode = vulkan->device->SupportsDynamicState3PolygonMode();
    const auto dynamic_depth_clamp = vulkan->device->SupportsDynamicState3DepthClampEnable();
    const auto dynamic_provoking_vertex =
        vulkan->device->SupportsDynamicState3ProvokingVertexMode() &&
        vulkan->device->SupportsProvokingVertexLastMode();
    std::vector<VkDynamicState> expected_dynamic{
        VK_DYNAMIC_STATE_CULL_MODE,           VK_DYNAMIC_STATE_FRONT_FACE,
        VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE,   VK_DYNAMIC_STATE_DEPTH_WRITE_ENABLE,
        VK_DYNAMIC_STATE_DEPTH_COMPARE_OP,    VK_DYNAMIC_STATE_STENCIL_TEST_ENABLE,
        VK_DYNAMIC_STATE_STENCIL_OP,          VK_DYNAMIC_STATE_DEPTH_BIAS_ENABLE,
    };
    if (dynamic_polygon_mode) {
        expected_dynamic.push_back(VK_DYNAMIC_STATE_POLYGON_MODE_EXT);
    }
    if (dynamic_depth_clamp) {
        expected_dynamic.push_back(VK_DYNAMIC_STATE_DEPTH_CLAMP_ENABLE_EXT);
    }
    if (dynamic_provoking_vertex) {
        expected_dynamic.push_back(VK_DYNAMIC_STATE_PROVOKING_VERTEX_MODE_EXT);
    }
    const auto declares = [](const Vulkan::Nvn::GraphicsPipelineDescription& d, VkDynamicState s) {
        return std::ranges::find(d.dynamic_states, s) != d.dynamic_states.end();
    };
    Vulkan::Nvn::GraphicsPipelineDescription first_dynamic;
    describe(states[0], true, first_dynamic);
    for (const GraphicsFixedState& state : states) {
        const DynamicFixedState values = Vulkan::Nvn::MakeDynamicFixedState(state);
        Vulkan::Nvn::GraphicsPipelineDescription fixed;
        describe(state, false, fixed);
        REQUIRE(fixed.rasterization.cullMode == values.cull_mode);
        REQUIRE(fixed.rasterization.frontFace == values.front_face);
        REQUIRE(fixed.rasterization.polygonMode == values.polygon_mode);
        REQUIRE((fixed.rasterization.depthClampEnable == VK_TRUE) == values.depth_clamp_enable);
        REQUIRE((fixed.rasterization.depthBiasEnable == VK_TRUE) == values.depth_bias_enable);
        REQUIRE((fixed.depth_stencil.depthTestEnable == VK_TRUE) == values.depth_test_enable);
        REQUIRE((fixed.depth_stencil.depthWriteEnable == VK_TRUE) == values.depth_write_enable);
        REQUIRE(fixed.depth_stencil.depthCompareOp == values.depth_compare_op);
        REQUIRE((fixed.depth_stencil.stencilTestEnable == VK_TRUE) == values.stencil_test_enable);
        REQUIRE(fixed.depth_stencil.front.failOp == values.front.fail);
        REQUIRE(fixed.depth_stencil.front.passOp == values.front.pass);
        REQUIRE(fixed.depth_stencil.front.depthFailOp == values.front.depth_fail);
        REQUIRE(fixed.depth_stencil.front.compareOp == values.front.compare);
        REQUIRE(fixed.depth_stencil.back.compareOp == values.back.compare);
        for (const VkDynamicState dynamic : expected_dynamic) {
            REQUIRE_FALSE(declares(fixed, dynamic));
        }
        Vulkan::Nvn::GraphicsPipelineDescription dynamic;
        describe(state, true, dynamic);
        for (const VkDynamicState s : expected_dynamic) {
            REQUIRE(declares(dynamic, s));
        }
        const auto& raster = dynamic.rasterization;
        const auto& raster0 = first_dynamic.rasterization;
        REQUIRE(raster.cullMode == raster0.cullMode);
        REQUIRE(raster.frontFace == raster0.frontFace);
        REQUIRE((!dynamic_polygon_mode || raster.polygonMode == raster0.polygonMode));
        REQUIRE((!dynamic_depth_clamp || raster.depthClampEnable == raster0.depthClampEnable));
        REQUIRE((!dynamic_provoking_vertex || raster.pNext == nullptr));
        REQUIRE(raster.depthBiasEnable == raster0.depthBiasEnable);
        const auto& ds = dynamic.depth_stencil;
        const auto& ds0 = first_dynamic.depth_stencil;
        REQUIRE(ds.depthTestEnable == ds0.depthTestEnable);
        REQUIRE(ds.depthWriteEnable == ds0.depthWriteEnable);
        REQUIRE(ds.depthCompareOp == ds0.depthCompareOp);
        REQUIRE(ds.stencilTestEnable == ds0.stencilTestEnable);
        using Faces = std::pair<VkStencilOpState, VkStencilOpState>;
        for (const auto& [face, face0] :
             std::array<Faces, 2>{Faces{ds.front, ds0.front}, Faces{ds.back, ds0.back}}) {
            REQUIRE(face.failOp == face0.failOp);
            REQUIRE(face.passOp == face0.passOp);
            REQUIRE(face.depthFailOp == face0.depthFailOp);
            REQUIRE(face.compareOp == face0.compareOp);
        }
        REQUIRE(dynamic.dynamic_states.size() == fixed.dynamic_states.size() + expected_dynamic.size());
    }
    if (vulkan->device->SupportsDynamicState2PatchControlPoints()) {
        GraphicsFixedState tess = TrianglesState();
        tess.topology = 14;
        tess.patch_vertices = 7;
        Vulkan::Nvn::GraphicsPipelineDescription tess_fixed;
        describe(tess, false, tess_fixed, true);
        REQUIRE(tess_fixed.tessellation.patchControlPoints == 7);
        REQUIRE_FALSE(declares(tess_fixed, VK_DYNAMIC_STATE_PATCH_CONTROL_POINTS_EXT));
        Vulkan::Nvn::GraphicsPipelineDescription tess_dyn;
        describe(tess, true, tess_dyn, true);
        REQUIRE(tess_dyn.tessellation.patchControlPoints == 1);
        REQUIRE(declares(tess_dyn, VK_DYNAMIC_STATE_PATCH_CONTROL_POINTS_EXT));
    }
}

TEST_CASE("Provoking vertex: NVN's last vertex by default, the first when the game asks", "[nvn]") {
    GraphicsFixedState last = TrianglesState();
    REQUIRE(last.provoking_first == 0);
    GraphicsFixedState first = last;
    first.provoking_first = 7;
    Disk::CanonicalizeState(first, VertexInputMode::Dynamic);
    CHECK(first.provoking_first == 1);
    Disk::CanonicalizeState(last, VertexInputMode::Dynamic);
    CHECK(last.provoking_first == 0);

    const auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    RenderPassKey targets;
    targets.color[0] = VK_FORMAT_R8G8B8A8_UNORM;
    const auto describe = [&](const GraphicsFixedState& state,
                              Vulkan::Nvn::GraphicsPipelineDescription& out) {
        std::vector<std::string> issues;
        Vulkan::Nvn::DescribeGraphicsPipeline(*vulkan->device,
                                              Vulkan::Nvn::GraphicsPipelineParams{
                                                  .state = &state,
                                                  .targets = &targets,
                                                  .vertex_input = VertexInputMode::Dynamic,
                                              },
                                              out, issues);
        return std::ranges::count_if(issues, [](const std::string& issue) {
            return issue.starts_with("provoking vertex");
        });
    };
    const auto chained = [](const Vulkan::Nvn::GraphicsPipelineDescription& d)
        -> const VkPipelineRasterizationProvokingVertexStateCreateInfoEXT* {
        for (auto* next = static_cast<const VkBaseInStructure*>(d.rasterization.pNext);
             next != nullptr; next = next->pNext) {
            if (next->sType ==
                VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_PROVOKING_VERTEX_STATE_CREATE_INFO_EXT) {
                return reinterpret_cast<
                    const VkPipelineRasterizationProvokingVertexStateCreateInfoEXT*>(next);
            }
        }
        return nullptr;
    };

    Vulkan::Nvn::GraphicsPipelineDescription last_ci;
    const auto last_issues = describe(last, last_ci);
    if (vulkan->device->SupportsProvokingVertexLastMode()) {
        const auto* mode = chained(last_ci);
        REQUIRE(mode != nullptr);
        CHECK(mode->provokingVertexMode == VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT);
        CHECK(last_issues == 0);
    } else {
        CHECK(chained(last_ci) == nullptr);
        CHECK(last_issues == 1);
    }
    Vulkan::Nvn::GraphicsPipelineDescription first_ci;
    CHECK(describe(first, first_ci) == 0);
    CHECK(chained(first_ci) == nullptr);
}

TEST_CASE("GPL: a busy worker cannot delay caller-completed parts or retry a failure", "[nvn]") {
    using namespace std::chrono_literals;
    const bool fail = GENERATE(false, true);
    Common::ThreadWorker worker{1, "PartTest"};
    std::promise<void> blocked;
    std::promise<void> release;
    auto gate = release.get_future().share();
    worker.QueueWork([&] {
        blocked.set_value();
        gate.wait();
    });
    blocked.get_future().wait();
    std::array<std::atomic<u32>, 4> calls{};
    auto run = std::async(std::launch::async, [&] {
        static constexpr std::array<size_t, 4> missing{0, 1, 2, 3};
        Vulkan::CompileLibraryParts(worker, missing, [&](size_t index) {
            ++calls[index];
            if (fail && index == 2) {
                throw std::runtime_error{"compile failed"};
            }
        });
    });
    const auto status = run.wait_for(2s);
    release.set_value();
    worker.WaitForRequests();
    CHECK(status == std::future_status::ready);
    if (fail) {
        CHECK_THROWS_AS(run.get(), std::runtime_error);
    } else {
        run.get();
    }
    for (const auto& count : calls) {
        CHECK(count.load() == 1);
    }
}

TEST_CASE("GPL: the vertex input part of a mesh pipeline has valid vertex input state", "[nvn]") {
    VkGraphicsPipelineCreateInfo mesh_ci{};
    mesh_ci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    const auto library = [](VkGraphicsPipelineLibraryFlagsEXT flags) {
        return VkGraphicsPipelineLibraryCreateInfoEXT{
            .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT,
            .pNext = nullptr,
            .flags = flags,
        };
    };
    const auto vertex_input_library =
        library(VK_GRAPHICS_PIPELINE_LIBRARY_VERTEX_INPUT_INTERFACE_BIT_EXT);
    const VkGraphicsPipelineCreateInfo part =
        Vulkan::MakeLibraryPartCreateInfo(mesh_ci, vertex_input_library, {});
    REQUIRE(part.pVertexInputState != nullptr);
    REQUIRE(part.pInputAssemblyState != nullptr);
    CHECK(part.pVertexInputState->vertexBindingDescriptionCount == 0);
    CHECK(part.pVertexInputState->vertexAttributeDescriptionCount == 0);
    CHECK(part.pInputAssemblyState->primitiveRestartEnable == VK_FALSE);
    CHECK(part.stageCount == 0);
    CHECK(part.layout == VK_NULL_HANDLE);
    CHECK((part.flags & VK_PIPELINE_CREATE_LIBRARY_BIT_KHR) != 0);

    for (const VkGraphicsPipelineLibraryFlagsEXT flags :
         {VK_GRAPHICS_PIPELINE_LIBRARY_PRE_RASTERIZATION_SHADERS_BIT_EXT,
          VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_SHADER_BIT_EXT,
          VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_OUTPUT_INTERFACE_BIT_EXT}) {
        const auto other_library = library(flags);
        const VkGraphicsPipelineCreateInfo other =
            Vulkan::MakeLibraryPartCreateInfo(mesh_ci, other_library, {});
        CHECK(other.pVertexInputState == nullptr);
        CHECK(other.pInputAssemblyState == nullptr);
    }

    const VkPipelineVertexInputStateCreateInfo vertex_input{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    const VkPipelineInputAssemblyStateCreateInfo input_assembly{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        .topology = VK_PRIMITIVE_TOPOLOGY_LINE_LIST};
    VkGraphicsPipelineCreateInfo vertex_ci = mesh_ci;
    vertex_ci.pVertexInputState = &vertex_input;
    vertex_ci.pInputAssemblyState = &input_assembly;
    const VkGraphicsPipelineCreateInfo own =
        Vulkan::MakeLibraryPartCreateInfo(vertex_ci, vertex_input_library, {});
    CHECK(own.pVertexInputState == &vertex_input);
    CHECK(own.pInputAssemblyState == &input_assembly);

    const auto vulkan = MakeHeadlessVulkan({.nvn_hle = true, .nvn_pipeline_library = true});
    if (!vulkan || !vulkan->device->IsExtGraphicsPipelineLibrarySupported()) {
        SKIP("no Vulkan device with VK_EXT_graphics_pipeline_library");
    }
    const Vulkan::vk::Pipeline created =
        vulkan->device->GetLogical().CreateGraphicsPipeline(part, VK_NULL_HANDLE);
    CHECK(*created != VK_NULL_HANDLE);
}

TEST_CASE("GPL: a miss is fast-linked on the calling thread and the whole compile is swapped in",
          "[nvn]") {
    const auto vulkan = MakeHeadlessVulkan({.nvn_hle = true, .nvn_pipeline_library = true});
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    if (!vulkan->device->IsExtGraphicsPipelineLibrarySupported()) {
        SKIP("no VK_EXT_graphics_pipeline_library with fast linking");
    }
    PipelineCache cache{*vulkan->device, GplOptions()};
    REQUIRE(cache.UsesGraphicsPipelineLibrary());
    const TestProgram vertex = MakeAddProgram(0, 11);
    const TestProgram fragment = MakeTexturedFragment();
    FreezableOracle oracle;
    const GraphicsRequest request = MakeGraphicsRequest(vertex, fragment, &oracle);

    const auto pipeline = cache.GetGraphics(request);
    REQUIRE(pipeline != nullptr);
    REQUIRE(pipeline->fast_linked);
    REQUIRE(oracle.freeze_masks.empty());

    cache.Flush();
    const VkPipeline optimized = pipeline->optimized_handle.load();
    REQUIRE(optimized != VK_NULL_HANDLE);
    REQUIRE(optimized == *pipeline->optimized);
    REQUIRE(optimized != *pipeline->pipeline);
    REQUIRE(pipeline->Handle() == optimized);
    REQUIRE(cache.GetGraphics(request) == pipeline);

    const auto stats = cache.Stats();
    REQUIRE(stats.compiled_at_runtime == 1);
    REQUIRE(stats.gpl_fast_links == 1);
    REQUIRE(stats.gpl_cached_links == 0);
    REQUIRE(stats.gpl_optimized == 1);
    REQUIRE(stats.gpl_whole == 0);
    REQUIRE(stats.async_queued == 0);
    REQUIRE(stats.async_not_ready == 0);
}

TEST_CASE("GPL with asynchronous shaders: a draw that may be skipped waits for the workers",
          "[nvn]") {
    const auto vulkan = MakeHeadlessVulkan({.nvn_hle = true, .nvn_pipeline_library = true});
    if (!vulkan || !vulkan->device->IsExtGraphicsPipelineLibrarySupported()) {
        SKIP("no Vulkan device with VK_EXT_graphics_pipeline_library");
    }
    PipelineCache cache{*vulkan->device, GplOptions()};
    REQUIRE(cache.UsesGraphicsPipelineLibrary());
    const TestProgram vertex = MakeAddProgram(0, 21);
    const TestProgram fragment = MakeTexturedFragment();
    FreezableOracle oracle;
    const GraphicsRequest request = MakeGraphicsRequest(vertex, fragment, &oracle);

    oracle.SetGate(false);
    bool not_ready = false;
    REQUIRE(cache.GetGraphics(request, &not_ready) == nullptr);
    REQUIRE(not_ready);
    REQUIRE(oracle.freeze_masks == std::vector<u32>{0b00011});
    REQUIRE(cache.Stats().async_queued == 1);
    REQUIRE(cache.Stats().compiled_at_runtime == 0);
    REQUIRE(cache.Stats().gpl_fast_links == 0);
    not_ready = false;
    REQUIRE(cache.GetGraphics(request, &not_ready) == nullptr);
    REQUIRE(not_ready);
    REQUIRE(cache.Stats().async_queued == 1);

    oracle.SetGate(true);
    cache.Flush();
    not_ready = true;
    const auto pipeline = cache.GetGraphics(request, &not_ready);
    REQUIRE(pipeline != nullptr);
    REQUIRE_FALSE(not_ready);
    REQUIRE(pipeline->fast_linked);
    REQUIRE(pipeline->optimized_handle.load() != VK_NULL_HANDLE);
    REQUIRE(pipeline->Handle() == *pipeline->optimized);

    const auto stats = cache.Stats();
    REQUIRE(stats.async_queued == 1);
    REQUIRE(stats.async_not_ready == 2);
    REQUIRE(stats.async_failed == 0);
    REQUIRE(stats.compiled_at_runtime == 1);
    REQUIRE(stats.gpl_fast_links == 1);
    REQUIRE(stats.gpl_optimized == 1);
}

TEST_CASE("GPL with asynchronous shaders: a draw that must not be skipped builds inline",
          "[nvn]") {
    const auto vulkan = MakeHeadlessVulkan({.nvn_hle = true, .nvn_pipeline_library = true});
    if (!vulkan || !vulkan->device->IsExtGraphicsPipelineLibrarySupported()) {
        SKIP("no Vulkan device with VK_EXT_graphics_pipeline_library");
    }
    FreezableOracle oracle;
    const TestProgram vertex = MakeAddProgram(0, 22);
    const TestProgram fragment = MakeTexturedFragment();
    const GraphicsRequest request = MakeGraphicsRequest(vertex, fragment, &oracle);
    SECTION("no not_ready: the default path's rule for draws that cannot be skipped") {
        PipelineCache cache{*vulkan->device, GplOptions()};
        const auto pipeline = cache.GetGraphics(request);
        REQUIRE(pipeline != nullptr);
        REQUIRE(pipeline->fast_linked);
        REQUIRE(oracle.freeze_masks.empty());
        cache.Flush();
        REQUIRE(cache.Stats().async_queued == 0);
        REQUIRE(cache.Stats().async_not_ready == 0);
    }
    SECTION("asynchronous shaders off: never not ready") {
        PipelineCacheOptions options = GplOptions();
        options.async_compile = false;
        PipelineCache cache{*vulkan->device, options};
        bool not_ready = true;
        const auto pipeline = cache.GetGraphics(request, &not_ready);
        REQUIRE(pipeline != nullptr);
        REQUIRE_FALSE(not_ready);
        REQUIRE(pipeline->fast_linked);
        REQUIRE(oracle.freeze_masks.empty());
        cache.Flush();
        REQUIRE(cache.Stats().async_queued == 0);
    }
}

TEST_CASE("GPL with asynchronous shaders: workers building one translation key translate it once",
          "[nvn]") {
    const auto vulkan = MakeHeadlessVulkan({.nvn_hle = true, .nvn_pipeline_library = true});
    if (!vulkan || !vulkan->device->IsExtGraphicsPipelineLibrarySupported()) {
        SKIP("no Vulkan device with VK_EXT_graphics_pipeline_library");
    }
    PipelineCache cache{*vulkan->device, GplOptions()};
    const TestProgram vertex = MakeAddProgram(0, 23);
    const TestProgram fragment = MakeTexturedFragment();
    FreezableOracle oracle;
    GraphicsRequest request = MakeGraphicsRequest(vertex, fragment, &oracle);
    request.state.color = VC::ColorState::Defaults();
    request.state.blend.fill(VC::BlendState::Defaults());

    constexpr u32 FIRST_FUNC = 3;
    constexpr u32 COUNT = 4;
    oracle.SetGate(false);
    for (u32 i = 0; i < COUNT; ++i) {
        GraphicsRequest blended = request;
        blended.state.color = VC::ColorState::WithBlendEnabled(request.state.color, 0, true);
        blended.state.blend[0] =
            VC::BlendState::WithSrcRgbFunc(VC::BlendState::Defaults(), FIRST_FUNC + i);
        bool not_ready = false;
        REQUIRE(cache.GetGraphics(blended, &not_ready) == nullptr);
        REQUIRE(not_ready);
    }
    REQUIRE(cache.Stats().async_queued == COUNT);
    oracle.SetGate(true);
    cache.Flush();

    const auto stats = cache.Stats();
    REQUIRE(stats.async_failed == 0);
    REQUIRE(stats.compiled_at_runtime == COUNT);
    REQUIRE(stats.gpl_fast_links == COUNT);
    REQUIRE(stats.gpl_translations_reused == COUNT - 1);
    REQUIRE(stats.gpl_optimized == COUNT);
}

TEST_CASE("NVN combined texture query shortcut agrees with the handle bank layout",
          "[nvn][nvn-query-bank]") {
    for (const bool storage : {false, true}) {
        for (u32 offset = 0; offset <= VC::HandleBankEnd + VC::HandleStride; ++offset) {
            TextureQuery query{};
            query.stage = 1;
            query.record = {VC::HandleBank, offset, storage};
            const auto expected = VC::ClassifyHandleWord(
                VC::HandleBank, offset, storage ? VC::HandleWant::Image : VC::HandleWant::Texture);
            REQUIRE(query.IsCombined() == (expected.source == VC::HandleSource::Combined));
            if (query.IsCombined()) {
                REQUIRE((offset - VC::CombinedHandleBase) / VC::HandleStride == expected.slot);
            }
        }
    }
    TextureQuery query{};
    query.record = {VC::FirstUniformBank, VC::CombinedHandleBase, false};
    CHECK_FALSE(query.IsCombined());
    query.record.bank = VC::HandleBank;
    query.stage = Vulkan::Nvn::STAGE_COUNT;
    CHECK_FALSE(query.IsCombined());
    CHECK(query.Matches(query.info));
    auto changed = query.info;
    changed.is_integer = !changed.is_integer;
    CHECK_FALSE(query.Matches(changed));
    changed = query.info;
    changed.type = Shader::TextureType::Color3D;
    CHECK_FALSE(query.Matches(changed));
}

TEST_CASE("NVN stage reuse checks texture answers and the preceding stage interface",
          "[nvn][nvn-shader-parts]") {
    const auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    PipelineCache cache{*vulkan->device, {}};
    FreezableOracle oracle;
    oracle.answer.type = Shader::TextureType::Color2D;
    const auto fragment = MakeTexturedFragment();
    const auto first = MakeAddProgram(0, 37);
    const auto second = MakeAddProgram(0, 38);
    REQUIRE(cache.GetGraphics(MakeGraphicsRequest(first, fragment, &oracle)));
    REQUIRE(cache.Stats().stages_reused == 0);
    const auto pair = MakeGraphicsRequest(second, fragment, &oracle);
    const auto plain = cache.GetGraphics(pair);
    REQUIRE(plain);
    CHECK(cache.Stats().stages_reused == 1);

    oracle.answer.type = Shader::TextureType::Color2DRect;
    const auto array = cache.GetGraphics(pair);
    REQUIRE(array);
    REQUIRE(array != plain);
    CHECK(cache.Stats().stages_reused == 2);
    CHECK(array->QueriesMatch(oracle));
    CHECK_FALSE(plain->QueriesMatch(oracle));

    constexpr u32 sched = 0x000fe200;
    const std::array<u32, 12> words{
        0xff047624, 3U << 22, 0x078e00ff, sched,
        0xff007322, (0x70U << 8) | 4U, (3U << 10) | 0xffU, sched,
        EXIT_INSTRUCTION[0], EXIT_INSTRUCTION[1], EXIT_INSTRUCTION[2], EXIT_INSTRUCTION[3],
    };
    const auto uniform = MakeTestProgram(0, words);
    const auto shifted = cache.GetGraphics(MakeGraphicsRequest(uniform, fragment, &oracle));
    REQUIRE(shifted);
    CHECK(shifted->descriptors.binding_count > array->descriptors.binding_count);
    CHECK(cache.Stats().stages_reused == 2);

    cache.ClearShaders();
    REQUIRE(cache.GetGraphics(pair));
    CHECK(cache.Stats().stages_reused == 2);

    oracle.answer.type = Shader::TextureType::Color2D;
    REQUIRE(cache.GetGraphics(pair));
    CHECK(cache.Stats().stages_reused == 3);
    for (const auto type : {Shader::TextureType::Color2DRect, Shader::TextureType::Color2D}) {
        const auto reused = cache.Stats().stages_reused;
        oracle.answer.type = type;
        const auto partner = MakeAddProgram(0, type == Shader::TextureType::Color2D ? 39 : 40);
        const auto other = cache.GetGraphics(MakeGraphicsRequest(partner, fragment, &oracle));
        REQUIRE(other);
        CHECK(other->QueriesMatch(oracle));
        CHECK(cache.Stats().stages_reused == reused + 1);
    }
}

TEST_CASE("GPL: a draw finds a shader set by what its translation read",
          "[nvn][nvn-shader-parts]") {
    const auto vulkan = MakeHeadlessVulkan({.nvn_hle = true, .nvn_pipeline_library = true});
    if (!vulkan || !vulkan->device->IsExtGraphicsPipelineLibrarySupported()) {
        SKIP("no Vulkan device with VK_EXT_graphics_pipeline_library");
    }
    constexpr u32 sched = 0x000fe200;
    const std::array<u32, 12> words{
        0xff047321U,         (0x80U << 8) | 0xffU, (3U << 10),          sched,
        0xff007322U,         (0x70U << 8) | 4U,    (3U << 10) | 0xffU,  sched,
        EXIT_INSTRUCTION[0], EXIT_INSTRUCTION[1],  EXIT_INSTRUCTION[2], EXIT_INSTRUCTION[3],
    };
    const auto vertex = MakeTestProgram(0, words);
    const auto fragment = WithColorOutput(MakeTexturedFragment());
    PipelineCache cache{*vulkan->device, GplOptions()};
    FreezableOracle oracle;
    const auto base = MakeGraphicsRequest(vertex, fragment, &oracle);
    const auto first = cache.GetGraphics(base);
    REQUIRE(first);
    REQUIRE((first->attributes_read & 3) == 1);
    REQUIRE((first->color_outputs_written & 3) == 1);
    REQUIRE(cache.Stats().gpl_translations_reused == 0);
    const auto integer = static_cast<u8>(Shader::AttributeType::UnsignedInt);

    SECTION("fields the shaders do not read") {
        auto request = base;
        request.state.vertex_types[1] = integer;
        request.targets.color[1] = VK_FORMAT_R32_UINT;
        REQUIRE(cache.GetGraphics(request));
        CHECK(cache.Stats().gpl_translations_reused == 1);
        oracle.answer.type = Shader::TextureType::ColorArray2D;
        oracle.answer.format = Shader::TexturePixelFormat::R32_FLOAT;
        CHECK(first->QueriesMatch(oracle));
        CHECK(cache.GetGraphics(base) == first);
    }
    SECTION("the type of an attribute that is read") {
        auto request = base;
        request.state.vertex_types[0] = integer;
        REQUIRE(cache.GetGraphics(request));
        CHECK(cache.Stats().gpl_translations_reused == 0);
    }
    SECTION("an attribute that is read but not supplied") {
        if (!first->dynamic_vertex_input ||
            vulkan->device->GetMaxVertexInputBindings() <= Vulkan::Nvn::MISSING_INPUT_BINDING) {
            SKIP("missing inputs stay constants on this device");
        }
        const auto missing = static_cast<u8>(Shader::AttributeType::Disabled);
        for (const auto type : {Shader::AttributeType::Float, Shader::AttributeType::SignedInt,
                                Shader::AttributeType::UnsignedInt}) {
            for (const bool feed : {true, false}) {
                auto options = GplOptions();
                options.feed_missing_inputs = feed;
                PipelineCache other{*vulkan->device, options};
                auto request = base;
                request.state.vertex_types[0] = static_cast<u8>(type);
                REQUIRE(other.GetGraphics(request));
                request.state.vertex_types[0] = missing;
                const auto result = other.GetGraphics(request);
                REQUIRE(result);
                CHECK(other.Stats().gpl_translations_reused == (feed ? 1 : 0));
                CHECK(result->input_types ==
                      (feed ? Vulkan::Nvn::PackInputType(0, type) : u64{0}));
            }
        }
        PipelineCache reversed{*vulkan->device, GplOptions()};
        auto request = base;
        request.state.vertex_types[0] = missing;
        const auto constant = reversed.GetGraphics(request);
        REQUIRE(constant);
        CHECK(constant->input_types == 0);
        REQUIRE(reversed.GetGraphics(base));
        CHECK(reversed.Stats().gpl_translations_reused == 0);
    }
    SECTION("the type of a colour that is written") {
        auto request = base;
        request.targets.color[0] = VK_FORMAT_R32_UINT;
        REQUIRE(cache.GetGraphics(request));
        CHECK(cache.Stats().gpl_translations_reused == 0);
    }
    SECTION("texture answers that are read") {
        oracle.answer.type = Shader::TextureType::Color2DRect;
        CHECK_FALSE(first->QueriesMatch(oracle));
        REQUIRE(cache.GetGraphics(base));
        oracle.answer = {};
        oracle.answer.is_integer = true;
        CHECK_FALSE(first->QueriesMatch(oracle));
        REQUIRE(cache.GetGraphics(base));
        CHECK(cache.Stats().gpl_translations_reused == 0);
    }
}

TEST_CASE("NVN shader sets compare only the state their stages read", "[nvn]") {
    using Vulkan::Nvn::VisibleState;
    const auto same = [](const TranslationState& a, const TranslationState& b,
                         const Vulkan::Nvn::TranslationReads& reads) {
        const auto left = VisibleState(a, reads);
        const auto right = VisibleState(b, reads);
        return std::memcmp(&left, &right, sizeof(left)) == 0;
    };
    const Vulkan::Nvn::TranslationReads reads{
        .vertex_types = 1, .color_outputs = 2, .topology = false, .point_size = false};
    TranslationState base{};
    base.input_topology = static_cast<u32>(Shader::InputTopology::Triangles);
    const auto check = [&](auto change, bool matches) {
        auto other = base;
        change(other);
        CHECK(same(base, other, reads) == matches);
        CHECK_FALSE(same(base, other, {}));
    };
    check([](auto& s) { s.vertex_types[0] = 1; }, false);
    check([](auto& s) { s.vertex_types[1] = 1; }, true);
    check([](auto& s) { s.color_output_types[1] = 1; }, false);
    check([](auto& s) { s.color_output_types[0] = 1; }, true);
    check([](auto& s) { s.input_topology = static_cast<u32>(Shader::InputTopology::Lines); },
          true);
    check([](auto& s) { s.input_topology = static_cast<u32>(Shader::InputTopology::Points); },
          false);
    check([](auto& s) { s.point_size_bits = 1; }, true);
    check([](auto& s) { s.alpha_func = 1; }, false);
    check([](auto& s) { s.convert_depth_mode = 1; }, false);
    check([](auto& s) { s.dual_source_blend = 1; }, false);
    base.alpha_func = 1;
    check([](auto& s) { s.alpha_ref_bits = 1; }, false);
}

TEST_CASE("NVN shader sets with a real input also serve draws that do not supply it", "[nvn]") {
    using Shader::AttributeType;
    using Vulkan::Nvn::VisibleState;
    const auto matches = [](AttributeType compiled, AttributeType drawn) {
        TranslationState known{};
        TranslationState current{};
        known.vertex_types[3] = static_cast<u8>(compiled);
        current.vertex_types[3] = static_cast<u8>(drawn);
        const Vulkan::Nvn::TranslationReads reads{
            .input_types = Vulkan::Nvn::PackInputType(3, compiled), .vertex_types = 1U << 3};
        const auto left = VisibleState(known, reads);
        const auto right = VisibleState(current, reads);
        return std::memcmp(&left, &right, sizeof(left)) == 0;
    };
    for (const auto type :
         {AttributeType::Float, AttributeType::SignedInt, AttributeType::UnsignedInt}) {
        CHECK(matches(type, type));
        CHECK(matches(type, AttributeType::Disabled));
        CHECK_FALSE(matches(AttributeType::Disabled, type));
    }
    CHECK_FALSE(matches(AttributeType::Float, AttributeType::UnsignedInt));
    CHECK_FALSE(matches(AttributeType::SignedScaled, AttributeType::Disabled));
    CHECK(matches(AttributeType::Disabled, AttributeType::Disabled));
}

TEST_CASE("NVN missing vertex inputs are fed from one binding of their own", "[nvn]") {
    using Shader::AttributeType;
    using namespace Vulkan::Nvn;
    const auto vulkan = MakeHeadlessVulkan();
    if (!vulkan || vulkan->device->GetMaxVertexInputBindings() <= MISSING_INPUT_BINDING) {
        SKIP("no Vulkan device with a vertex binding to spare");
    }
    GraphicsFixedState state{};
    state.attributes[0] = 0x2e;
    state.stream_stride[0] = 16;
    const u64 types =
        PackInputType(0, AttributeType::Float) | PackInputType(1, AttributeType::Float) |
        PackInputType(2, AttributeType::SignedInt) | PackInputType(5, AttributeType::UnsignedInt) |
        PackInputType(6, AttributeType::Float);
    VertexInput input;
    std::vector<std::string> issues;
    BuildVertexInput(*vulkan->device, state, 0b101111, types, input, issues);
    CHECK(issues.empty());
    CHECK(input.feeds_missing);
    CHECK(input.used_streams == 1);
    REQUIRE(input.attribute_count == 4);
    std::map<u32, std::pair<u32, VkFormat>> found;
    for (u32 index = 0; index < input.attribute_count; ++index) {
        const auto& attribute = input.attributes[index];
        found[attribute.location] = {attribute.binding, attribute.format};
    }
    CHECK(found[0].first == 0);
    CHECK(found[1] == std::pair{MISSING_INPUT_BINDING, VK_FORMAT_R32G32B32A32_SFLOAT});
    CHECK(found[2] == std::pair{MISSING_INPUT_BINDING, VK_FORMAT_R32G32B32A32_SINT});
    CHECK(found[5] == std::pair{MISSING_INPUT_BINDING, VK_FORMAT_R32G32B32A32_UINT});
    REQUIRE(input.binding_count == 2);
    for (u32 index = 0; index < input.binding_count; ++index) {
        CHECK((input.bindings[index].binding != MISSING_INPUT_BINDING ||
               input.bindings[index].stride == 0));
    }
    BuildVertexInput(*vulkan->device, state, 0b101111, 0, input, issues);
    CHECK_FALSE(input.feeds_missing);
    CHECK(input.attribute_count == 1);
    CHECK(input.binding_count == 1);
}

TEST_CASE("NVN texture queries compare only the answers that were read", "[nvn]") {
    TextureQuery query{};
    auto other = query.info;
    other.type = Shader::TextureType::ColorArray2D;
    query.reads = VC::TextureRead::IsRectangle | VC::TextureRead::IsBuffer;
    CHECK(query.Matches(other));
    other.type = Shader::TextureType::Buffer;
    CHECK_FALSE(query.Matches(other));
    query.reads = VC::TextureRead::IsRectangle;
    CHECK(query.Matches(other));
    other.is_integer = true;
    CHECK(query.Matches(other));
    query.reads |= VC::TextureRead::Integer;
    CHECK_FALSE(query.Matches(other));
}

TEST_CASE("GPL: distinct program sets share identical modules until refresh",
          "[nvn][nvn-shader-parts]") {
    const auto vulkan = MakeHeadlessVulkan({.nvn_hle = true, .nvn_pipeline_library = true});
    if (!vulkan || !vulkan->device->IsExtGraphicsPipelineLibrarySupported()) {
        SKIP("no Vulkan device with VK_EXT_graphics_pipeline_library");
    }
    PipelineCache cache{*vulkan->device, GplOptions()};
    const auto a = MakeAddProgram(0, 12);
    const auto b = MakeAddProgram(0, 47);
    const auto fragment = MakeTexturedFragment();
    FreezableOracle oracle;
    const auto first = cache.GetGraphics(MakeGraphicsRequest(a, fragment, &oracle));
    const auto second = cache.GetGraphics(MakeGraphicsRequest(b, fragment, &oracle));
    REQUIRE(first);
    REQUIRE(second);
    REQUIRE(first != second);
    REQUIRE(first->fast_linked);
    REQUIRE(second->fast_linked);
    cache.Flush();
    const auto before = cache.Stats();
    REQUIRE(before.gpl_translations_reused == 0);
    REQUIRE(before.gpl_modules_reused >= 1);
    cache.ClearShaders();
    const auto refreshed = cache.GetGraphics(MakeGraphicsRequest(a, fragment, &oracle));
    REQUIRE(refreshed);
    REQUIRE(refreshed != first);
    REQUIRE(cache.Stats().gpl_modules_reused == before.gpl_modules_reused);
}

TEST_CASE("GPL: state variants reuse the translation and the shader parts", "[nvn]") {
    const auto vulkan = MakeHeadlessVulkan({.nvn_hle = true, .nvn_pipeline_library = true});
    if (!vulkan || !vulkan->device->IsExtGraphicsPipelineLibrarySupported()) {
        SKIP("no Vulkan device with VK_EXT_graphics_pipeline_library");
    }
    PipelineCache cache{*vulkan->device, GplOptions()};
    const TestProgram vertex = MakeAddProgram(0, 12);
    const TestProgram fragment = MakeTexturedFragment();
    FreezableOracle oracle;
    GraphicsRequest request = MakeGraphicsRequest(vertex, fragment, &oracle);
    request.state.polygon = VC::PolygonState::Defaults();
    request.state.color = VC::ColorState::Defaults();
    request.state.channel_mask = 0xFFFF'FFFFu;
    request.state.depth_stencil = VC::DepthStencilState::Defaults();
    request.state.blend.fill(VC::BlendState::Defaults());
    request.targets.depth = VK_FORMAT_D32_SFLOAT;

    const auto first = cache.GetGraphics(request);
    REQUIRE(first != nullptr);
    REQUIRE(first->fast_linked);

    GraphicsRequest blended = request;
    blended.state.color = VC::ColorState::WithBlendEnabled(request.state.color, 0, true);
    blended.state.blend[0] = VC::BlendState::WithSrcRgbFunc(VC::BlendState::Defaults(), 5);
    const auto second = cache.GetGraphics(blended);
    REQUIRE(second != nullptr);
    REQUIRE(second != first);
    REQUIRE(second->fast_linked);
    REQUIRE(cache.Stats().gpl_translations_reused == 1);

    GraphicsRequest culled = request;
    culled.state.polygon = VC::PolygonState::WithCullFace(request.state.polygon,
                                                          VC::STATE_FACE_BACK);
    culled.state.depth_stencil =
        VC::DepthStencilState::WithDepthTestEnable(request.state.depth_stencil, 1);
    const auto third = cache.GetGraphics(culled);
    REQUIRE(third != nullptr);
    REQUIRE(third->fast_linked);
    REQUIRE(cache.Stats().gpl_translations_reused == 2);
    if (third->dynamic_fixed) {
        REQUIRE(cache.Stats().gpl_cached_links == 1);
        REQUIRE(third->fixed_values == Vulkan::Nvn::MakeDynamicFixedState(culled.state));
        REQUIRE(third->fixed_values.cull_mode == VK_CULL_MODE_BACK_BIT);
        REQUIRE(third->fixed_values.depth_test_enable);
        REQUIRE(first->fixed_values.cull_mode == VK_CULL_MODE_NONE);
    }

    oracle.answer.type = Shader::TextureType::Color2DRect;
    const auto array_variant = cache.GetGraphics(request);
    REQUIRE(array_variant != nullptr);
    REQUIRE(array_variant != first);
    REQUIRE(cache.Stats().gpl_translations_reused == 2);
    oracle.answer.type = Shader::TextureType::Color2D;
    REQUIRE(cache.GetGraphics(request) == first);

    GraphicsRequest integer = request;
    integer.targets.color[0] = VK_FORMAT_R32_UINT;
    const auto integer_pipeline = cache.GetGraphics(integer);
    REQUIRE(integer_pipeline != nullptr);
    REQUIRE(cache.Stats().gpl_translations_reused == 3);

    cache.Flush();
    const auto stats = cache.Stats();
    REQUIRE(stats.compiled_at_runtime == 5);
    REQUIRE(stats.gpl_fast_links == 5);
    REQUIRE(stats.gpl_optimized == 5);
    for (const auto& pipeline : {first, second, third, array_variant, integer_pipeline}) {
        REQUIRE(pipeline->Handle() == *pipeline->optimized);
    }
}

TEST_CASE("GPL: loading the disk cache respects driver cache and optimization policy", "[nvn]") {
    const auto vulkan = MakeHeadlessVulkan({.nvn_hle = true, .nvn_pipeline_library = true});
    if (!vulkan || !vulkan->device->IsExtGraphicsPipelineLibrarySupported()) {
        SKIP("no Vulkan device with VK_EXT_graphics_pipeline_library");
    }
    TempDirectory directory;
    PipelineCacheOptions options = GplOptions();
    options.directory = directory.path;
    options.translation_epoch = "gpl-epoch-1";
    const TestProgram vertex = MakeAddProgram(0, 13);
    const TestProgram fragment = MakeTexturedFragment();
    FreezableOracle oracle;
    const GraphicsRequest request = MakeGraphicsRequest(vertex, fragment, &oracle);
    {
        PipelineCache cold{*vulkan->device, options};
        cold.Flush();
        const auto pipeline = cold.GetGraphics(request);
        REQUIRE(pipeline != nullptr);
        REQUIRE(pipeline->fast_linked);
        cold.Flush();
        REQUIRE(cold.Stats().disk_entries_written >= 3);
    }
    SECTION("same translation key: loaded, not compiled") {
        PipelineCache warm{*vulkan->device, options};
        warm.Flush();
        bool not_ready = true;
        const auto pipeline = warm.GetGraphics(request, &not_ready);
        REQUIRE(pipeline != nullptr);
        REQUIRE_FALSE(not_ready);
        REQUIRE_FALSE(pipeline->fast_linked);
        const auto stats = warm.Stats();
        REQUIRE(stats.loaded == 1);
        REQUIRE(stats.compiled_at_runtime == 0);
        REQUIRE(stats.gpl_fast_links == 0);
    }
    SECTION("a cold driver links the saved parts and optimizes only on repeated use") {
        options.driver_cache_file = false;
        options.gpl_optimize_after_presents = 2;
        PipelineCache preload{*vulkan->device, options};
        preload.Flush();
        REQUIRE(preload.Stats().loaded == 1);
        REQUIRE(preload.Stats().gpl_shader_sets_warmed == 0);
        const auto pipeline = preload.GetGraphics(request);
        REQUIRE(pipeline);
        CHECK(pipeline->fast_linked);
        CHECK(preload.Stats().compiled_at_runtime == 0);
        preload.Flush();
        CHECK(preload.Stats().gpl_optimized == 0);
        preload.OnPresent();
        REQUIRE(preload.GetGraphics(request) == pipeline);
        preload.Flush();
        CHECK(preload.Stats().gpl_optimized == 1);
        CHECK(pipeline->optimized_handle.load() != VK_NULL_HANDLE);
    }
    SECTION("changed translation epoch: the old file is not used") {
        options.translation_epoch = "gpl-epoch-2";
        PipelineCache next{*vulkan->device, options};
        next.Flush();
        REQUIRE(next.Stats().loaded == 0);
        REQUIRE(next.GetGraphics(request) != nullptr);
        REQUIRE(next.Stats().gpl_fast_links == 1);
    }
}

TEST_CASE("GPL: the preload warms parts only after a live fast link", "[nvn]") {
    const auto vulkan = MakeHeadlessVulkan({.nvn_hle = true, .nvn_pipeline_library = true});
    if (!vulkan || !vulkan->device->IsExtGraphicsPipelineLibrarySupported()) {
        SKIP("no Vulkan device with VK_EXT_graphics_pipeline_library");
    }
    TempDirectory directory;
    PipelineCacheOptions options = GplOptions();
    options.directory = directory.path;
    options.translation_epoch = "gpl-warm-epoch";
    const TestProgram vertex = MakeAddProgram(0, 31);
    const TestProgram fragment = MakeTexturedFragment();
    FreezableOracle oracle;
    GraphicsRequest request = MakeGraphicsRequest(vertex, fragment, &oracle);
    request.state.polygon = VC::PolygonState::Defaults();
    request.state.color = VC::ColorState::Defaults();
    request.state.channel_mask = 0xFFFF'FFFFu;
    request.state.depth_stencil = VC::DepthStencilState::Defaults();
    request.state.blend.fill(VC::BlendState::Defaults());
    request.targets.depth = VK_FORMAT_D32_SFLOAT;
    constexpr u32 FIRST_FUNC = 3;
    constexpr u32 RECORDS = 3;
    {
        PipelineCache cold{*vulkan->device, options};
        cold.Flush();
        for (u32 i = 0; i < RECORDS; ++i) {
            GraphicsRequest blended = request;
            blended.state.color = VC::ColorState::WithBlendEnabled(request.state.color, 0, true);
            blended.state.blend[0] =
                VC::BlendState::WithSrcRgbFunc(VC::BlendState::Defaults(), FIRST_FUNC + i);
            REQUIRE(cold.GetGraphics(blended) != nullptr);
        }
        cold.Flush();
    }

    SECTION("a warm driver cache warms nothing until a new state links parts on demand") {
        PipelineCache warm{*vulkan->device, options};
        warm.Flush();
        auto stats = warm.Stats();
        REQUIRE(stats.loaded == RECORDS);
        REQUIRE(stats.gpl_shader_sets_warmed == 0);
        REQUIRE(stats.compiled_at_runtime == 0);
        REQUIRE(stats.gpl_fast_links == 0);
        REQUIRE(stats.gpl_cached_links == 0);
        REQUIRE(stats.gpl_whole == 0);

        GraphicsRequest culled = request;
        culled.state.color = VC::ColorState::WithBlendEnabled(request.state.color, 0, true);
        culled.state.blend[0] =
            VC::BlendState::WithSrcRgbFunc(VC::BlendState::Defaults(), FIRST_FUNC + RECORDS - 1);
        culled.state.polygon = VC::PolygonState::WithCullFace(request.state.polygon,
                                                              VC::STATE_FACE_BACK);
        culled.state.depth_stencil =
            VC::DepthStencilState::WithDepthTestEnable(request.state.depth_stencil, 1);
        const auto pipeline = warm.GetGraphics(culled);
        REQUIRE(pipeline != nullptr);
        REQUIRE(pipeline->fast_linked);
        stats = warm.Stats();
        CHECK(stats.gpl_fast_links == 1);
        CHECK(stats.gpl_translations_reused == 0);
        CHECK(stats.gpl_cached_links == 0);
    }
    SECTION("pipeline library off: the preload warms nothing") {
        options.graphics_pipeline_library = false;
        PipelineCache plain{*vulkan->device, options};
        plain.Flush();
        REQUIRE_FALSE(plain.UsesGraphicsPipelineLibrary());
        REQUIRE(plain.Stats().loaded == RECORDS);
        REQUIRE(plain.Stats().gpl_shader_sets_warmed == 0);
    }
    SECTION("without the preload nothing is warmed") {
        options.preload = false;
        PipelineCache lazy{*vulkan->device, options};
        lazy.Flush();
        REQUIRE(lazy.Stats().loaded == 0);
        REQUIRE(lazy.Stats().gpl_shader_sets_warmed == 0);
    }
}

TEST_CASE("GPL: program preparation deduplicates stages and respects the setting",
          "[nvn][nvn-shader-parts]") {
    const auto vulkan = MakeHeadlessVulkan({.nvn_hle = true, .nvn_pipeline_library = true});
    if (!vulkan || !vulkan->device->IsExtGraphicsPipelineLibrarySupported()) {
        SKIP("no Vulkan device with VK_EXT_graphics_pipeline_library");
    }
    auto program = std::make_shared<std::array<TestProgram, 2>>(
        std::array<TestProgram, 2>{MakeAddProgram(0, 14), MakeTexturedFragment()});
    std::array<StageProgram, Vulkan::Nvn::STAGE_COUNT> stages{};
    stages[0] = (*program)[0].View();
    stages[1] = (*program)[1].View();
    {
        PipelineCache cache{*vulkan->device, GplOptions()};
        for (size_t i = 0; i < 20; ++i) {
            cache.PrepareProgram(stages, program);
        }
        cache.Flush();
        REQUIRE(cache.Stats().programs_prepared == 2);
        REQUIRE(cache.Stats().lowered_programs == 2);
        cache.ClearShaders();
        cache.PrepareProgram(stages, program);
        cache.Flush();
        REQUIRE(cache.Stats().programs_prepared == 4);
        REQUIRE(cache.Stats().lowered_programs == 2);
    }
    {
        PipelineCacheOptions options = GplOptions();
        options.graphics_pipeline_library = false;
        PipelineCache cache{*vulkan->device, options};
        REQUIRE_FALSE(cache.UsesGraphicsPipelineLibrary());
        cache.PrepareProgram(stages, program);
        cache.Flush();
        REQUIRE(cache.Stats().programs_prepared == 0);
        FreezableOracle oracle;
        bool not_ready = false;
        REQUIRE(cache.GetGraphics(MakeGraphicsRequest((*program)[0], (*program)[1], &oracle),
                                  &not_ready) == nullptr);
        REQUIRE(not_ready);
        cache.Flush();
        const auto pipeline =
            cache.GetGraphics(MakeGraphicsRequest((*program)[0], (*program)[1], &oracle));
        REQUIRE(pipeline != nullptr);
        REQUIRE_FALSE(pipeline->fast_linked);
        REQUIRE_FALSE(pipeline->dynamic_fixed);
        REQUIRE(pipeline->Handle() == *pipeline->pipeline);
        REQUIRE(cache.Stats().gpl_fast_links == 0);
    }
}

TEST_CASE("NVN program hints distinguish fragment passes and retain the matching vertex types",
          "[nvn][nvn-shader-parts][pipeline-lookahead]") {
    Vulkan::Nvn::Detail::ProgramWarmup warmup;
    const auto vertex = MakeAddProgram(0, 2);
    const auto fragment = MakeTexturedFragment();
    auto other_vertex = MakeAddProgram(0, 3);
    auto other_fragment = MakeTexturedFragment();
    other_vertex.code[24] = 0x0f;
    other_fragment.code[24] = 0x55;
    other_vertex.hash = Vulkan::Nvn::HashProgramStage(other_vertex.control, other_vertex.code);
    other_fragment.hash =
        Vulkan::Nvn::HashProgramStage(other_fragment.control, other_fragment.code);
    auto mesh = MakeGraphicsRequest(vertex, fragment, nullptr);
    mesh.state.vertex_types[0] = 1;
    mesh.targets.color[0] = VK_FORMAT_R8G8B8A8_UNORM;
    auto pass = MakeGraphicsRequest(other_vertex, other_fragment, nullptr);
    pass.state.vertex_types[0] = 2;
    pass.targets.color[0] = VK_FORMAT_R16G16B16A16_SFLOAT;
    warmup.Observe(mesh);
    warmup.Observe(pass);
    const auto program = std::make_shared<std::array<TestProgram, 2>>(
        std::array<TestProgram, 2>{vertex, other_fragment});
    auto upcoming = MakeGraphicsRequest((*program)[0], (*program)[1], nullptr);
    warmup.Enqueue(upcoming.stages, program);
    warmup.Enqueue(upcoming.stages, program);
    const auto work = warmup.Next();
    REQUIRE(work);
    CHECK(work->recipe.targets == pass.targets);
    CHECK(work->recipe.state.vertex_types == mesh.state.vertex_types);
    CHECK_FALSE(warmup.Next());
}

TEST_CASE("NVN program hints wait for a matching pipeline to be seen",
          "[nvn][nvn-shader-parts][pipeline-lookahead]") {
    Vulkan::Nvn::Detail::ProgramWarmup warmup;
    const auto program = std::make_shared<std::array<TestProgram, 2>>(
        std::array<TestProgram, 2>{MakeAddProgram(0, 2), MakeTexturedFragment()});
    const auto upcoming = MakeGraphicsRequest((*program)[0], (*program)[1], nullptr);
    warmup.Enqueue(upcoming.stages, program);
    CHECK_FALSE(warmup.Ready());
    CHECK_FALSE(warmup.Next());

    const auto seen_vertex = MakeAddProgram(0, 3);
    auto seen = MakeGraphicsRequest(seen_vertex, (*program)[1], nullptr);
    seen.targets.color[0] = VK_FORMAT_R16G16B16A16_SFLOAT;
    warmup.Observe(seen);
    REQUIRE(warmup.Ready());
    const auto work = warmup.Next();
    REQUIRE(work);
    CHECK(work->stages[Vulkan::Nvn::STAGE_VERTEX].hash == (*program)[0].hash);
    CHECK(work->recipe.targets == seen.targets);
    CHECK_FALSE(warmup.Next());
    CHECK_FALSE(warmup.Ready());
}

TEST_CASE("NVN program hints left as notes arrive in order and do not keep programs alive",
          "[nvn][nvn-shader-parts][pipeline-lookahead]") {
    using namespace Vulkan::Nvn;
    Detail::ProgramWarmup warmup;
    Detail::ProgramWarmup::Inbox inbox;
    auto program = std::make_shared<std::array<TestProgram, 2>>(
        std::array<TestProgram, 2>{MakeAddProgram(0, 2), MakeTexturedFragment()});
    const auto hash = (*program)[0].hash;
    const auto seen_vertex = MakeAddProgram(0, 3);
    const auto upcoming = MakeGraphicsRequest((*program)[0], (*program)[1], nullptr);
    auto seen = MakeGraphicsRequest(seen_vertex, (*program)[1], nullptr);
    seen.targets.color[0] = VK_FORMAT_R16G16B16A16_SFLOAT;
    inbox.Enqueue(upcoming.stages, nullptr);
    CHECK_FALSE(inbox.Waiting());
    inbox.Enqueue(upcoming.stages, program);
    inbox.Observe(seen);
    REQUIRE(inbox.Waiting());
    CHECK_FALSE(warmup.Ready());

    SECTION("A worker takes every note") {
        inbox.Deliver(warmup);
        CHECK_FALSE(inbox.Waiting());
        const auto work = warmup.Next();
        REQUIRE(work);
        CHECK(work->stages[STAGE_VERTEX].hash == hash);
        CHECK(work->recipe.targets == seen.targets);
        CHECK_FALSE(warmup.Next());
        CHECK(inbox.Times().count == 2);
    }
    SECTION("A recipe corrected by the program counts as the prepared one") {
        PutWord((*program)[0].code, offsetof(Shader::ProgramHeader, vtg.imap_generic_vector), 0xf);
        (*program)[0].hash = HashProgramStage((*program)[0].control, (*program)[0].code);
        auto draw = MakeGraphicsRequest((*program)[0], (*program)[1], nullptr);
        draw.targets = seen.targets;
        draw.state.vertex_types[0] = 2;
        inbox.Clear();
        inbox.Enqueue(draw.stages, program);
        inbox.Observe(seen);
        inbox.Deliver(warmup);
        const auto work = warmup.Next();
        REQUIRE(work);
        CHECK(work->recipe.state.vertex_types[0] == 0);
        auto corrected = work->recipe;
        const InputUse use{.integers = 1};
        REQUIRE(use.Correct(corrected.state.vertex_types));
        inbox.Correct(*work, corrected, use);
        inbox.Observe(draw);
        inbox.Deliver(warmup);
        CHECK(warmup.Uses().corrected == 1);
        CHECK(warmup.Uses().same_recipe == 1);
        CHECK(warmup.Uses().other_recipe == 0);
    }
    SECTION("A draw that leaves out an input still uses the prepared recipe") {
        const auto missing = static_cast<u8>(Shader::AttributeType::Disabled);
        PutWord((*program)[0].code, offsetof(Shader::ProgramHeader, vtg.imap_generic_vector), 0xf);
        (*program)[0].hash = HashProgramStage((*program)[0].control, (*program)[0].code);
        auto draw = MakeGraphicsRequest((*program)[0], (*program)[1], nullptr);
        draw.targets = seen.targets;
        draw.state.vertex_types[0] = missing;
        auto same_interface = MakeAddProgram(0, 9);
        PutWord(same_interface.code, offsetof(Shader::ProgramHeader, vtg.imap_generic_vector), 0xf);
        same_interface.hash = HashProgramStage(same_interface.control, same_interface.code);
        auto earlier = MakeGraphicsRequest(same_interface, (*program)[1], nullptr);
        earlier.targets = seen.targets;
        earlier.state.vertex_types[0] = missing;
        for (const bool feeds : {true, false}) {
            Detail::ProgramWarmup other{feeds};
            Detail::ProgramWarmup::Inbox notes;
            notes.Enqueue(draw.stages, program);
            notes.Observe(earlier);
            notes.Deliver(other);
            const auto work = other.Next();
            REQUIRE(work);
            CHECK((work->recipe.state.vertex_types[0] == missing) == !feeds);
            if (feeds) {
                notes.Correct(*work, work->recipe, {});
            }
            notes.Observe(draw);
            notes.Deliver(other);
            CHECK(other.Uses().corrected == 0);
            CHECK(other.Uses().same_recipe == 1);
        }
    }
    SECTION("A program deleted before delivery is not prepared") {
        const std::weak_ptr<const void> released = program;
        program.reset();
        CHECK(released.expired());
        inbox.Deliver(warmup);
        CHECK_FALSE(warmup.Next());
        CHECK(warmup.Uses().released == 1);
    }
    SECTION("A use noted before the creation stops the warmup of the program") {
        inbox.Clear();
        inbox.Observe(upcoming);
        inbox.Enqueue(upcoming.stages, program);
        inbox.Deliver(warmup);
        CHECK_FALSE(warmup.Next());
        CHECK(warmup.Uses().unannounced == 1);
    }
}

TEST_CASE("NVN program hints guess the pass of an interface that was never seen",
          "[nvn][nvn-shader-parts][pipeline-lookahead]") {
    using namespace Vulkan::Nvn;
    const auto variant = [](TestProgram program, u32 offset, u8 value) {
        program.code[offset] = value;
        program.hash = HashProgramStage(program.control, program.code);
        return program;
    };
    const auto program = std::make_shared<std::array<TestProgram, 4>>(std::array<TestProgram, 4>{
        variant(MakeAddProgram(0, 2), 24, 0x0f), variant(MakeTexturedFragment(), 72, 0x0f),
        variant(MakeAddProgram(0, 3), 24, 0xff),
        variant(variant(MakeTexturedFragment(), 24, 0x55), 72, 0x0f)});
    Detail::ProgramWarmup warmup;
    auto seen = MakeGraphicsRequest((*program)[0], (*program)[1], nullptr);
    seen.state.vertex_types[0] = 2;
    seen.targets.color[0] = VK_FORMAT_R16G16B16A16_SFLOAT;
    const auto unseen = MakeGraphicsRequest((*program)[2], (*program)[3], nullptr);
    const auto related = MakeGraphicsRequest((*program)[2], (*program)[1], nullptr);
    warmup.Enqueue(related.stages, program);
    warmup.Enqueue(unseen.stages, program);
    CHECK_FALSE(warmup.Ready());
    warmup.Observe(seen);
    REQUIRE(warmup.Ready());

    const auto matched = warmup.Next();
    REQUIRE(matched);
    CHECK(matched->stages[STAGE_FRAGMENT].hash == (*program)[1].hash);
    const auto guess = warmup.Next();
    REQUIRE(guess);
    CHECK(guess->stages[STAGE_FRAGMENT].hash == (*program)[3].hash);
    CHECK(guess->recipe.targets == seen.targets);
    CHECK(guess->recipe.state.vertex_types[0] == 2);
    CHECK(guess->recipe.state.vertex_types[1] == 0);
    CHECK_FALSE(warmup.Next());
    CHECK_FALSE(warmup.Ready());

    SECTION("A new pass for the same interface is prepared too") {
        auto other = MakeGraphicsRequest((*program)[0], (*program)[3], nullptr);
        other.state.vertex_types[0] = 2;
        other.targets.color[0] = VK_FORMAT_R8G8B8A8_UINT;
        warmup.Observe(other);
        REQUIRE(warmup.Ready());
        const auto again = warmup.Next();
        REQUIRE(again);
        CHECK(again->stages[STAGE_FRAGMENT].hash == (*program)[3].hash);
        CHECK(again->recipe.targets == other.targets);
    }
    SECTION("First uses are compared with the prepared recipes") {
        auto used = unseen;
        used.state = guess->recipe.state;
        used.targets = guess->recipe.targets;
        used.state.vertex_types[31] = 3;
        warmup.Observe(used);
        auto different = related;
        different.state = matched->recipe.state;
        different.targets.color[0] = VK_FORMAT_R8_UINT;
        warmup.Observe(different);
        CHECK(warmup.TakeChanged());
        CHECK_FALSE(warmup.TakeChanged());
        const auto& uses = warmup.Uses();
        CHECK(uses.unannounced == 1);
        CHECK(uses.same_recipe == 1);
        CHECK(uses.other_recipe == 1);
        CHECK(uses.unprepared == 0);
        CHECK(std::accumulate(uses.ages.begin(), uses.ages.end(), u64{}) == 2);
    }
}

TEST_CASE("NVN program hints keep every waiting program and follow the last copy of it",
          "[nvn][nvn-shader-parts][pipeline-lookahead]") {
    using namespace Vulkan::Nvn;
    using Programs = std::array<TestProgram, 2>;
    Detail::ProgramWarmup warmup;
    auto program = std::make_shared<Programs>(Programs{MakeAddProgram(0, 2), MakeTexturedFragment()});
    const auto seen_shader = MakeAddProgram(0, 3);
    const auto seen = MakeGraphicsRequest(seen_shader, (*program)[1], nullptr);
    const auto upcoming = MakeGraphicsRequest((*program)[0], (*program)[1], nullptr);

    SECTION("A long queue loses nothing and holds each program once") {
        constexpr u64 count = 5000;
        for (u64 round = 0; round < 2; ++round) {
            for (u64 i = 0; i < count; ++i) {
                auto stages = upcoming.stages;
                stages[STAGE_VERTEX].hash = i + 1;
                warmup.Enqueue(stages, program);
            }
        }
        CHECK(warmup.Backlog().pending == count);
        warmup.Observe(seen);
        std::set<u64> prepared;
        while (const auto work = warmup.Next()) {
            prepared.insert(work->stages[STAGE_VERTEX].hash);
        }
        CHECK(prepared.size() == count);
        CHECK(prepared.contains(1));
    }
    SECTION("The newest and the oldest program are prepared in turn") {
        warmup.Observe(seen);
        for (u64 i = 1; i <= 5; ++i) {
            auto stages = upcoming.stages;
            stages[STAGE_VERTEX].hash = i;
            warmup.Enqueue(stages, program);
        }
        for (const u64 expected : {5, 1, 4, 2, 3}) {
            const auto work = warmup.Next();
            REQUIRE(work);
            CHECK(work->stages[STAGE_VERTEX].hash == expected);
        }
    }
    SECTION("A deleted program is prepared from the copy created after it") {
        const auto second = std::make_shared<Programs>(*program);
        warmup.Enqueue(upcoming.stages, program);
        warmup.Enqueue(MakeGraphicsRequest((*second)[0], (*second)[1], nullptr).stages, second);
        warmup.Observe(seen);
        program.reset();
        const auto work = warmup.Next();
        REQUIRE(work);
        CHECK(work->owner == second);
        CHECK(work->stages[STAGE_VERTEX].code == &(*second)[0].code);
        CHECK(warmup.Uses().released == 0);
    }
    SECTION("A program created again after its queue entry was dropped is queued again") {
        const auto second = std::make_shared<Programs>(*program);
        warmup.Enqueue(upcoming.stages, program);
        warmup.Observe(seen);
        program.reset();
        CHECK_FALSE(warmup.Next());
        CHECK(warmup.Uses().released == 1);
        warmup.Enqueue(MakeGraphicsRequest((*second)[0], (*second)[1], nullptr).stages, second);
        CHECK(warmup.Next());
    }
}

TEST_CASE("NVN program hints cover task and mesh programs with recipes of their own kind",
          "[nvn][nvn-shader-parts][pipeline-lookahead]") {
    using namespace Vulkan::Nvn;
    Detail::ProgramWarmup warmup;
    auto fragment = MakeTexturedFragment();
    fragment.code[72] = 0x0f;
    fragment.hash = HashProgramStage(fragment.control, fragment.code);
    const auto program = std::make_shared<std::array<TestProgram, 3>>(
        std::array<TestProgram, 3>{MakeAddProgram(0, 2), MakeAddProgram(0, 3), fragment});
    const auto as_mesh = [](const TestProgram& task, const TestProgram& mesh,
                            const TestProgram& fragment) {
        auto request = MakeGraphicsRequest(mesh, fragment, nullptr);
        request.stages[STAGE_MESH] = std::exchange(request.stages[STAGE_VERTEX], {});
        request.stages[STAGE_TASK] = task.View();
        return request;
    };
    const auto upcoming = as_mesh((*program)[0], (*program)[1], (*program)[2]);
    warmup.Enqueue(upcoming.stages, program);
    CHECK_FALSE(warmup.Next());

    const auto seen_shader = MakeAddProgram(0, 4);
    warmup.Observe(MakeGraphicsRequest(seen_shader, (*program)[2], nullptr));
    const auto borrowed = warmup.Next();
    REQUIRE(borrowed);
    CHECK(borrowed->stages[STAGE_MESH].hash == (*program)[1].hash);
    CHECK(borrowed->recipe.targets.color[0] != 0);
    CHECK_FALSE(warmup.Next());

    auto seen = as_mesh((*program)[0], seen_shader, (*program)[2]);
    seen.targets.color[0] = VK_FORMAT_R32G32B32A32_UINT;
    warmup.Observe(seen);
    REQUIRE(warmup.Ready());
    const auto work = warmup.Next();
    REQUIRE(work);
    CHECK(work->stages[STAGE_VERTEX].hash == 0);
    CHECK(work->stages[STAGE_TASK].hash == (*program)[0].hash);
    CHECK(work->stages[STAGE_MESH].hash == (*program)[1].hash);
    CHECK(work->stages[STAGE_FRAGMENT].hash == (*program)[2].hash);
    CHECK(work->recipe.targets == seen.targets);
    CHECK_FALSE(warmup.Next());

    auto broken = upcoming;
    broken.stages[STAGE_VERTEX] = seen_shader.View();
    Detail::ProgramWarmup rejected;
    rejected.Observe(broken);
    rejected.Enqueue(upcoming.stages, program);
    CHECK_FALSE(rejected.Ready());
}

TEST_CASE("NVN program hints continue past the program count of a large game",
          "[nvn][nvn-shader-parts][pipeline-lookahead]") {
    using namespace Vulkan::Nvn;
    Detail::ProgramWarmup warmup;
    const auto program = std::make_shared<std::array<TestProgram, 2>>(
        std::array<TestProgram, 2>{MakeAddProgram(0, 2), MakeTexturedFragment()});
    const auto seen = MakeGraphicsRequest((*program)[0], (*program)[1], nullptr);
    warmup.Observe(seen);
    constexpr u64 PROGRAMS = 6000;
    u64 warmed = 0;
    for (u64 i = 0; i < PROGRAMS; ++i) {
        auto stages = seen.stages;
        stages[STAGE_VERTEX].hash = seen.stages[STAGE_VERTEX].hash + 1 + i;
        warmup.Enqueue(stages, program);
        warmed += warmup.Next().has_value();
    }
    CHECK(warmed == PROGRAMS);
    while (warmup.Ready()) {
        CHECK_FALSE(warmup.Next());
    }
}

TEST_CASE("NVN compute hints are handed out once while their program lives",
          "[nvn][nvn-shader-parts][pipeline-lookahead]") {
    Vulkan::Nvn::Detail::ProgramWarmup warmup;
    auto program = std::make_shared<TestProgram>(MakeTexturedFragment());
    const auto view = program->View();
    warmup.EnqueueCompute(view, program);
    warmup.EnqueueCompute(view, program);
    REQUIRE(warmup.Ready());
    const auto work = warmup.NextCompute();
    REQUIRE(work);
    CHECK(work->program.hash == program->hash);
    CHECK_FALSE(warmup.NextCompute());

    Vulkan::Nvn::Detail::ProgramWarmup released;
    released.EnqueueCompute(view, std::make_shared<int>(0));
    CHECK_FALSE(released.NextCompute());
}

TEST_CASE("NVN compute hints marked first are handed out before the others",
          "[nvn][nvn-shader-parts][pipeline-lookahead]") {
    Vulkan::Nvn::Detail::ProgramWarmup warmup;
    auto program = std::make_shared<TestProgram>(MakeTexturedFragment());
    const auto enqueue = [&](u64 hash, bool first) {
        auto view = program->View();
        view.hash = hash;
        warmup.EnqueueCompute(view, program, first);
    };
    enqueue(1, false);
    enqueue(2, true);
    enqueue(3, false);
    enqueue(4, true);
    for (const u64 expected : {2, 4, 1, 3}) {
        REQUIRE(warmup.Ready());
        const auto work = warmup.NextCompute();
        REQUIRE(work);
        CHECK(work->program.hash == expected);
    }
    CHECK_FALSE(warmup.NextCompute());
}

TEST_CASE("NVN movie network runs only when the whole chain is ready",
          "[nvn][nvn-shader-parts][movie-network]") {
    using Vulkan::Nvn::MovieNetwork;
    CHECK(Vulkan::Nvn::IsMovieNetworkProgram({32, 1, 1}, true));
    CHECK_FALSE(Vulkan::Nvn::IsMovieNetworkProgram({32, 1, 1}, false));
    CHECK_FALSE(Vulkan::Nvn::IsMovieNetworkProgram({128, 1, 1}, true));

    MovieNetwork network;
    network.Begin(1, true);
    network.Note(2, false);
    CHECK_FALSE(network.Finish(3, true));
    CHECK_FALSE(network.Runs(1));

    network.Begin(1, true);
    network.Note(2, true);
    CHECK(network.Finish(3, true));
    CHECK(network.Runs(1));
    CHECK(network.Runs(2));
    CHECK(network.Starts(1));
    CHECK_FALSE(network.Starts(2));
    CHECK(network.Ends(3));
    CHECK_FALSE(network.Runs(4));

    const auto sample = [&](u64 ns) {
        u64 median = 0;
        for (size_t i = 0; i < MovieNetwork::GPU_SAMPLES; ++i) {
            median = network.NoteGpuTime(i == 0 ? 90'000'000 : ns);
        }
        return median;
    };
    CHECK(sample(5'000'000) == 5'000'000);
    CHECK(network.Runs(1));
    CHECK(sample(12'000'000) == 12'000'000);
    CHECK(network.TooSlow());
    CHECK_FALSE(network.Runs(1));
}

TEST_CASE("Recorded pipelines of the programs a game has loaded are prepared first",
          "[nvn][pipeline-lookahead]") {
    using Vulkan::Nvn::Detail::RecipeSchedule;
    constexpr size_t COUNT = 100;
    std::vector<RecipeSchedule::Hashes> recipes(COUNT);
    for (size_t index = 0; index < COUNT; ++index) {
        recipes[index][Vulkan::Nvn::STAGE_VERTEX] = 1000 + index / 2;
        recipes[index][Vulkan::Nvn::STAGE_FRAGMENT] = 2000 + index;
    }
    RecipeSchedule schedule{recipes};
    CHECK(schedule.LoadedDone());

    schedule.OnProgramLoaded(1030, 0);
    CHECK(schedule.LoadedDone());
    schedule.OnProgramLoaded(2061, 0);
    CHECK_FALSE(schedule.LoadedDone());
    const auto urgent = schedule.Next();
    REQUIRE(urgent);
    CHECK(urgent->index == 61);
    CHECK(urgent->loaded);
    CHECK(schedule.LoadedDone());

    const auto other = schedule.Next();
    REQUIRE(other);
    CHECK(other->index == 0);
    CHECK_FALSE(other->loaded);
    schedule.OnProgramLoaded(1000, 0);
    schedule.OnProgramLoaded(2000, 0);
    schedule.OnProgramLoaded(2061, 0);
    CHECK(schedule.LoadedDone());

    std::set<size_t> seen{61, 0};
    for (const u64 hash : {1005, 2011, 2010, 1020, 2041, 2040}) {
        schedule.OnProgramLoaded(hash, hash % 1000 < 20 ? 1 : 2);
    }
    for (const size_t index : {40, 41, 10, 11}) {
        const auto pick = schedule.Next();
        REQUIRE(pick);
        CHECK(pick->loaded);
        CHECK(pick->index == index);
        seen.insert(index);
    }
    while (const auto pick = schedule.Next()) {
        CHECK_FALSE(pick->loaded);
        CHECK(seen.insert(pick->index).second);
    }
    CHECK(seen.size() == COUNT);
}

TEST_CASE("GPL: a wrongly guessed pass leaves the first draw as it is without a guess",
          "[nvn][nvn-shader-parts][pipeline-lookahead]") {
    const auto vulkan = MakeHeadlessVulkan({.nvn_hle = true, .nvn_pipeline_library = true});
    if (!vulkan || !vulkan->device->IsExtGraphicsPipelineLibrarySupported()) {
        SKIP("no Vulkan device with VK_EXT_graphics_pipeline_library");
    }

    auto options = GplOptions();
    options.prefetch_graphics = true;
    options.gpl_optimize_after_presents = 30;
    FreezableOracle oracle;
    const auto previous = MakeAddProgram(0, 7);
    const auto program = std::make_shared<std::array<TestProgram, 2>>(
        std::array<TestProgram, 2>{MakeAddProgram(0, 28), WithColorOutput(MakeTexturedFragment())});
    const auto seen = MakeGraphicsRequest(previous, (*program)[1], &oracle);
    auto request = MakeGraphicsRequest((*program)[0], (*program)[1], &oracle);
    request.targets.color[0] = VK_FORMAT_R32_UINT;
    const auto draw = [&](bool guess) {
        PipelineCache cache{*vulkan->device, options};
        REQUIRE(cache.GetGraphics(seen));
        if (guess) {
            cache.PrepareProgram(request.stages, program);
            cache.OnPresent();
            cache.Flush();
        }
        const auto before = cache.Stats();
        CHECK(before.gpl_shader_sets_warmed == (guess ? 1 : 0));
        const auto result = cache.GetGraphics(request);
        REQUIRE(result);
        CHECK(result->fast_linked);
        CHECK(result->QueriesMatch(oracle));
        const auto after = cache.Stats();
        CHECK(after.translation_failures == 0);
        CHECK(after.compiled_at_runtime == before.compiled_at_runtime + 1);
        CHECK(after.gpl_translations_reused == before.gpl_translations_reused);
    };
    draw(false);
    draw(true);
}

TEST_CASE("GPL: an interface hint warms reusable stages without bypassing live validation",
          "[nvn][nvn-shader-parts][pipeline-lookahead]") {
    const auto vulkan = MakeHeadlessVulkan({.nvn_hle = true, .nvn_pipeline_library = true});
    if (!vulkan || !vulkan->device->IsExtGraphicsPipelineLibrarySupported()) {
        SKIP("no Vulkan device with VK_EXT_graphics_pipeline_library");
    }

    auto options = GplOptions();
    options.prefetch_graphics = true;
    options.gpl_optimize_after_presents = 30;
    PipelineCache cache{*vulkan->device, options};
    FreezableOracle oracle;
    const auto previous = MakeAddProgram(0, 7);
    auto program = std::make_shared<std::array<TestProgram, 2>>(
        std::array<TestProgram, 2>{MakeAddProgram(0, 28), MakeTexturedFragment()});
    auto request = MakeGraphicsRequest((*program)[0], (*program)[1], &oracle);
    REQUIRE(cache.GetGraphics(MakeGraphicsRequest(previous, (*program)[1], &oracle)));
    cache.PrepareProgram(request.stages, program);
    cache.PrepareProgram(request.stages, program);
    cache.OnPresent();
    cache.Flush();
    cache.OnPresent();
    cache.Flush();
    const auto warmed = cache.Stats();
    CHECK(warmed.gpl_shader_sets_warmed == 1);
    CHECK(warmed.graphics_pipelines == 1);
    CHECK(warmed.compiled_at_runtime == 1);
    CHECK(warmed.rejected_shaders == 0);

    SECTION("Matching program is linked from cached parts") {
        const auto result = cache.GetGraphics(request);
        REQUIRE(result);
        CHECK(result->fast_linked);
        CHECK(cache.Stats().gpl_cached_links == warmed.gpl_cached_links + 1);
        CHECK(cache.Stats().gpl_translations_reused == warmed.gpl_translations_reused + 1);
        CHECK(cache.Stats().compiled_at_runtime == 2);
    }

    SECTION("Changing just the texture type invalidates the hinted fragment stage") {
        FreezableOracle actual;
        actual.answer.type = Shader::TextureType::Color2DRect;
        request.oracle = &actual;
        const auto result = cache.GetGraphics(request);
        REQUIRE(result);
        CHECK(result->QueriesMatch(actual));
        CHECK_FALSE(result->QueriesMatch(oracle));
        CHECK(cache.Stats().stages_reused == warmed.stages_reused + 1);
    }

    SECTION("A different render target and texture type are respected") {
        FreezableOracle actual;
        actual.answer.type = Shader::TextureType::Color2DRect;
        request.oracle = &actual;
        request.targets.color[0] = VK_FORMAT_R32_UINT;
        const auto result = cache.GetGraphics(request);
        REQUIRE(result);
        CHECK(result->QueriesMatch(actual));
        CHECK_FALSE(result->QueriesMatch(oracle));
        CHECK(cache.Stats().gpl_cached_links == warmed.gpl_cached_links);
        CHECK(cache.Stats().translation_failures == 0);
    }

    SECTION("A new program is warmed without a present and a cleared cache starts none") {
        auto expired = std::make_shared<std::array<TestProgram, 2>>(
            std::array<TestProgram, 2>{MakeAddProgram(0, 77), MakeTexturedFragment()});
        cache.PrepareProgram(MakeGraphicsRequest((*expired)[0], (*expired)[1], &oracle).stages,
                             expired);
        cache.Flush();
        CHECK(cache.Stats().gpl_shader_sets_warmed == 2);
        expired.reset();
        cache.OnPresent();
        cache.Flush();
        CHECK(cache.Stats().gpl_shader_sets_warmed == 2);
        cache.ClearShaders();
        cache.PrepareProgram(request.stages, program);
        cache.OnPresent();
        cache.Flush();
        CHECK(cache.Stats().gpl_shader_sets_warmed == 2);
        CHECK(cache.Stats().graphics_pipelines == 0);
    }
}

TEST_CASE("GPL: a new compute program is warmed once without a present",
          "[nvn][nvn-shader-parts][pipeline-lookahead]") {
    const auto vulkan = MakeHeadlessVulkan({.nvn_hle = true, .nvn_pipeline_library = true});
    if (!vulkan || !vulkan->device->IsExtGraphicsPipelineLibrarySupported()) {
        SKIP("no Vulkan device with VK_EXT_graphics_pipeline_library");
    }
    auto options = GplOptions();
    options.prefetch_graphics = true;
    PipelineCache cache{*vulkan->device, options};
    const auto program = std::make_shared<TestProgram>(MakeAddProgram(5, 42));
    const auto request = MakeComputeRequest(*program, nullptr);
    cache.PrepareCompute(request.program, program);
    cache.PrepareCompute(request.program, program);
    cache.Flush();
    CHECK(cache.Stats().compute_programs_warmed == 1);
    CHECK(cache.Stats().compute_pipelines == 0);
    CHECK(cache.GetCompute(request));

    cache.ClearShaders();
    cache.PrepareCompute(request.program, program);
    cache.Flush();
    CHECK(cache.Stats().compute_programs_warmed == 2);
}

TEST_CASE("GPL: the emulated GPU path ignores nvn_pipeline_library", "[nvn]") {
    bool hle_has_it = false;
    {
        const auto hle = MakeHeadlessVulkan(
            {.graphics_path = Settings::GraphicsPath::Hle, .nvn_pipeline_library = true});
        hle_has_it = hle && hle->device->IsExtGraphicsPipelineLibrarySupported();
    }
    if (!hle_has_it) {
        SKIP("no Vulkan device with VK_EXT_graphics_pipeline_library");
    }
    const auto emulated = MakeHeadlessVulkan(
        {.graphics_path = Settings::GraphicsPath::Emulated, .nvn_pipeline_library = true});
    REQUIRE(emulated);
    REQUIRE_FALSE(emulated->device->IsExtGraphicsPipelineLibrarySupported());
}

TEST_CASE("GPL: background optimization waits for gpl_optimize_after_presents", "[nvn]") {
    const auto vulkan = MakeHeadlessVulkan({.nvn_hle = true, .nvn_pipeline_library = true});
    if (!vulkan || !vulkan->device->IsExtGraphicsPipelineLibrarySupported()) {
        SKIP("no Vulkan device with VK_EXT_graphics_pipeline_library");
    }
    PipelineCacheOptions options = GplOptions();
    options.gpl_optimize_after_presents = 3;
    PipelineCache cache{*vulkan->device, options};
    const TestProgram vertex = MakeAddProgram(0, 15);
    const TestProgram fragment = MakeTexturedFragment();
    FreezableOracle oracle;
    const GraphicsRequest request = MakeGraphicsRequest(vertex, fragment, &oracle);

    bool not_ready = false;
    REQUIRE(cache.GetGraphics(request, &not_ready) == nullptr);
    REQUIRE(not_ready);
    cache.Flush();

    const auto pipeline = cache.GetGraphics(request, &not_ready);
    REQUIRE(pipeline != nullptr);
    REQUIRE(pipeline->fast_linked);
    cache.Flush();
    REQUIRE(cache.Stats().gpl_optimized == 0);
    REQUIRE(pipeline->optimized_handle.load() == VK_NULL_HANDLE);

    REQUIRE(cache.GetGraphics(request, &not_ready) == pipeline);
    cache.Flush();
    REQUIRE(cache.Stats().gpl_optimized == 0);

    cache.OnPresent();
    REQUIRE(cache.GetGraphics(request, &not_ready) == pipeline);
    cache.Flush();
    REQUIRE(cache.Stats().gpl_optimized == 0);

    cache.OnPresent();
    REQUIRE(cache.GetGraphics(request, &not_ready) == pipeline);
    cache.Flush();
    REQUIRE(cache.Stats().gpl_optimized == 1);
    REQUIRE(pipeline->optimized_handle.load() != VK_NULL_HANDLE);
    REQUIRE(pipeline->Handle() == *pipeline->optimized);
}

TEST_CASE("dedup_dynamic_state: dynamic states and unread vertex inputs share one pipeline",
          "[nvn]") {
    const auto vulkan = MakeHeadlessVulkan({.nvn_hle = true, .nvn_pipeline_library = true});
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    const auto& dev = *vulkan->device;
    if (!dev.IsExtVertexInputDynamicStateSupported()) {
        SKIP("no VK_EXT_vertex_input_dynamic_state");
    }

    constexpr u32 Sched = 0x000fe200;
    const std::array<u32, 12> vert_words{
        0xff047321U, (0x80U << 8) | 0xffU, (3U << 10),         Sched,
        0xff007322U, (0x70U << 8) | 4U,    (3U << 10) | 0xffU, Sched,
        EXIT_INSTRUCTION[0], EXIT_INSTRUCTION[1], EXIT_INSTRUCTION[2], EXIT_INSTRUCTION[3],
    };
    const TestProgram vertex = MakeTestProgram(0, vert_words);
    const TestProgram fragment = MakeTexturedFragment();

    constexpr u32 F_RGBA8 = 0x25;
    constexpr u32 F_RGBA8UI = 0x27;

    TempDirectory directory;
    PipelineCacheOptions options = GplOptions();
    options.directory = directory.path;
    options.translation_epoch = "dedup-dynamic-state-test";
    options.dedup_dynamic_state = true;
    options.async_compile = false;

    FreezableOracle oracle;
    GraphicsRequest base = MakeGraphicsRequest(vertex, fragment, &oracle);
    base.state.polygon = VC::PolygonState::Defaults();
    base.state.color = VC::ColorState::Defaults();
    base.state.channel_mask = 0xFFFF'FFFFu;
    base.state.depth_stencil = VC::DepthStencilState::Defaults();
    base.state.blend.fill(VC::BlendState::Defaults());
    base.state.multisample.fill(0);
    base.state.attributes[0] = F_RGBA8;
    base.targets.depth = VK_FORMAT_D32_SFLOAT;

    {
        PipelineCache cold{*vulkan->device, options};
        cold.Flush();

        const auto first = cold.GetGraphics(base);
        REQUIRE(first != nullptr);
        REQUIRE(cold.Stats().compiled_at_runtime == 1);

        GraphicsRequest unread_attr = base;
        unread_attr.state.attributes[1] = F_RGBA8UI;
        REQUIRE(cold.GetGraphics(unread_attr) == first);

        if (dev.IsExtExtendedDynamicStateSupported() && dev.IsExtExtendedDynamicState2Supported()) {
            GraphicsRequest ds_var = base;
            ds_var.state.polygon = VC::PolygonState::WithCullFace(ds_var.state.polygon, 2);
            ds_var.state.polygon = VC::PolygonState::WithFrontFace(ds_var.state.polygon, 0);
            ds_var.state.depth_stencil =
                VC::DepthStencilState::WithDepthTestEnable(ds_var.state.depth_stencil, 1);
            ds_var.state.depth_stencil =
                VC::DepthStencilState::WithDepthWriteEnable(ds_var.state.depth_stencil, 1);
            ds_var.state.depth_stencil =
                VC::DepthStencilState::WithDepthFunc(ds_var.state.depth_stencil, 4);
            REQUIRE(cold.GetGraphics(ds_var) == first);
        }
        if (dev.SupportsDynamicState3PolygonMode()) {
            GraphicsRequest poly_var = base;
            poly_var.state.polygon = VC::PolygonState::WithPolygonMode(poly_var.state.polygon, 1);
            REQUIRE(cold.GetGraphics(poly_var) == first);
        }
        if (dev.SupportsDynamicState3DepthClampEnable()) {
            GraphicsRequest clamp_var = base;
            clamp_var.state.depth_clamp = 1;
            REQUIRE(cold.GetGraphics(clamp_var) == first);
        }
        if (dev.SupportsDynamicState3ProvokingVertexMode() &&
            dev.SupportsProvokingVertexLastMode()) {
            GraphicsRequest prov_var = base;
            prov_var.state.provoking_first = 1;
            REQUIRE(cold.GetGraphics(prov_var) == first);
        }
        if (dev.SupportsDynamicState3AlphaToCoverageEnable()) {
            GraphicsRequest a2c_var = base;
            a2c_var.state.multisample[VC::MultisampleState::OFFSET_ALPHA_TO_COVERAGE] = 1;
            a2c_var.state.multisample[VC::MultisampleState::OFFSET_ALPHA_TO_COVERAGE_DITHER] = 1;
            REQUIRE(cold.GetGraphics(a2c_var) == first);
        }
        if (dev.IsExtExtendedDynamicState3BlendingSupported() &&
            dev.SupportsDynamicState3LogicOpEnable() &&
            dev.IsExtExtendedDynamicState2ExtrasSupported()) {
            GraphicsRequest blend_var = base;
            blend_var.state.color = VC::ColorState::WithBlendEnabled(blend_var.state.color, 0, true);
            blend_var.state.color = VC::ColorState::WithLogicOp(blend_var.state.color, 6);
            blend_var.state.channel_mask = VC::ChannelMaskState::WithChannels(0, 0, 0x5);
            blend_var.state.blend[0] =
                VC::BlendState::WithSrcRgbFunc(VC::BlendState::Defaults(), 5);
            REQUIRE(cold.GetGraphics(blend_var) == first);
        }
        REQUIRE(cold.Stats().compiled_at_runtime == 1);

        GraphicsRequest read_attr = base;
        read_attr.state.attributes[0] = F_RGBA8UI;
        const auto p_attr = cold.GetGraphics(read_attr);
        REQUIRE(p_attr != nullptr);
        REQUIRE(p_attr != first);

        GraphicsRequest alpha_test = base;
        alpha_test.state.color = VC::ColorState::WithAlphaFunc(alpha_test.state.color, 5);
        alpha_test.state.alpha_ref_bits = 0x3F000000u;
        const auto p_alpha = cold.GetGraphics(alpha_test);
        REQUIRE(p_alpha != nullptr);
        REQUIRE(p_alpha != first);

        GraphicsRequest dual_src = base;
        dual_src.state.color = VC::ColorState::WithBlendEnabled(dual_src.state.color, 0, true);
        dual_src.state.blend[0] =
            VC::BlendState::WithSrcRgbFunc(VC::BlendState::Defaults(), 0x10);
        const auto p_dual = cold.GetGraphics(dual_src);
        REQUIRE(p_dual != nullptr);
        REQUIRE(p_dual != first);
        REQUIRE(cold.Stats().compiled_at_runtime == 4);

        cold.Flush();
    }

    {
        PipelineCache warm{*vulkan->device, options};
        warm.Flush();
        REQUIRE(warm.Stats().loaded == 4);

        const auto w_first = warm.GetGraphics(base);
        REQUIRE(w_first != nullptr);
        if (dev.IsExtExtendedDynamicState3BlendingSupported() &&
            dev.SupportsDynamicState3LogicOpEnable() &&
            dev.IsExtExtendedDynamicState2ExtrasSupported()) {
            GraphicsRequest blend_var = base;
            blend_var.state.color = VC::ColorState::WithBlendEnabled(blend_var.state.color, 0, true);
            blend_var.state.blend[0] =
                VC::BlendState::WithSrcRgbFunc(VC::BlendState::Defaults(), 5);
            REQUIRE(warm.GetGraphics(blend_var) == w_first);
        }
        GraphicsRequest dual_src = base;
        dual_src.state.color = VC::ColorState::WithBlendEnabled(dual_src.state.color, 0, true);
        dual_src.state.blend[0] =
            VC::BlendState::WithSrcRgbFunc(VC::BlendState::Defaults(), 0x10);
        const auto w_dual = warm.GetGraphics(dual_src);
        REQUIRE(w_dual != nullptr);
        REQUIRE(w_dual != w_first);
        REQUIRE(warm.Stats().compiled_at_runtime == 0);
    }
}

namespace {

struct RecipePreloadProbe {
    using Clock = std::chrono::steady_clock;

    explicit RecipePreloadProbe(Vulkan::vk::DeviceDispatch& dispatch_)
        : dispatch{dispatch_}, create_graphics{dispatch.vkCreateGraphicsPipelines},
          create_compute{dispatch.vkCreateComputePipelines} {
        dispatch.vkCreateGraphicsPipelines = Graphics;
        dispatch.vkCreateComputePipelines = Compute;
        active = this;
    }

    ~RecipePreloadProbe() {
        dispatch.vkCreateGraphicsPipelines = create_graphics;
        dispatch.vkCreateComputePipelines = create_compute;
        active = nullptr;
    }

    static VKAPI_ATTR VkResult VKAPI_CALL Graphics(
        VkDevice device, VkPipelineCache cache, u32 count,
        const VkGraphicsPipelineCreateInfo* infos, const VkAllocationCallbacks* allocator,
        VkPipeline* pipelines) {
        auto& probe = *active;
        const bool whole = infos[0].stageCount != 0 &&
                           (infos[0].flags & VK_PIPELINE_CREATE_LIBRARY_BIT_KHR) == 0;
        if (whole) {
            const u32 started = probe.graphics_started.fetch_add(1);
            if (started == 0) {
                probe.first_graphics_started.set_value();
            }
            if (started < probe.graphics_gate_count && probe.first_graphics_gate.valid()) {
                (void)probe.first_graphics_gate.wait_for(std::chrono::seconds{5});
            }
        }
        const auto result = probe.create_graphics(device, cache, count, infos, allocator, pipelines);
        if (whole && result == VK_SUCCESS && probe.graphics_ready.fetch_add(1) == 0) {
            probe.first_graphics_us = probe.ElapsedUs();
        }
        return result;
    }

    static VKAPI_ATTR VkResult VKAPI_CALL Compute(
        VkDevice device, VkPipelineCache cache, u32 count,
        const VkComputePipelineCreateInfo* infos, const VkAllocationCallbacks* allocator,
        VkPipeline* pipelines) {
        auto& probe = *active;
        const auto result = probe.create_compute(device, cache, count, infos, allocator, pipelines);
        if (result == VK_SUCCESS) {
            const auto elapsed = probe.ElapsedUs();
            if (probe.compute_ready.fetch_add(1) == 0) {
                probe.first_compute_us = elapsed;
            }
            auto last = probe.last_compute_us.load();
            while (elapsed > last && !probe.last_compute_us.compare_exchange_weak(last, elapsed)) {
            }
        }
        return result;
    }

    long long ElapsedUs() const {
        return std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - start).count();
    }

    inline static RecipePreloadProbe* active{};
    Vulkan::vk::DeviceDispatch& dispatch;
    PFN_vkCreateGraphicsPipelines create_graphics;
    PFN_vkCreateComputePipelines create_compute;
    Clock::time_point start{Clock::now()};
    std::promise<void> first_graphics_started;
    std::shared_future<void> first_graphics_gate;
    u32 graphics_gate_count{1};
    std::atomic<u32> graphics_started{};
    std::atomic<u32> graphics_ready{};
    std::atomic<u32> compute_ready{};
    std::atomic<long long> first_graphics_us{-1};
    std::atomic<long long> first_compute_us{-1};
    std::atomic<long long> last_compute_us{-1};
};

}

TEST_CASE("Mandatory compute can take over its saved recipe behind graphics",
          "[.][nvn-mkw-preload-order]") {
    using namespace std::chrono_literals;
    const auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    TempDirectory directory;
    PipelineCacheOptions options;
    options.directory = directory.path;
    options.driver_cache_file = false;
    constexpr u32 graphics_count = 12;
    const TestProgram fragment = MakeTexturedFragment();
    const TestProgram compute = MakeAddProgram(5, 401);
    FreezableOracle oracle;
    const auto compute_request = MakeComputeRequest(compute, nullptr);
    {
        PipelineCache cold{*vulkan->device, options};
        for (u32 i = 0; i < graphics_count; ++i) {
            const TestProgram vertex = MakeAddProgram(0, 401 + i);
            REQUIRE(cold.GetGraphics(MakeGraphicsRequest(vertex, fragment, &oracle)));
        }
        REQUIRE(cold.GetCompute(compute_request));
        cold.Flush();
    }

    auto& dispatch = const_cast<Vulkan::vk::DeviceDispatch&>(vulkan->device->GetDispatchLoader());
    for (const bool mkw : {false, true}) {
        CAPTURE(mkw);
        options.title_id = mkw ? Settings::MarioKartWorldProgramId : 0;
        RecipePreloadProbe probe{dispatch};
        std::promise<void> release;
        probe.first_graphics_gate = release.get_future().share();
        probe.graphics_gate_count = graphics_count;
        auto first_graphics_started = probe.first_graphics_started.get_future();
        PipelineCache warm{*vulkan->device, options};
        if (first_graphics_started.wait_for(2s) != std::future_status::ready) {
            release.set_value();
            FAIL("graphics preload did not reach the driver");
        }
        auto lookup = std::async(std::launch::async, [&] { return warm.GetCompute(compute_request); });
        const bool ready = lookup.wait_for(2s) == std::future_status::ready;
        const auto graphics_ready = probe.graphics_ready.load();
        release.set_value();
        const auto required = lookup.get();
        CHECK(ready);
        CHECK(graphics_ready == 0);
        REQUIRE(required);
        REQUIRE(required->pipeline);
        warm.Flush();
        std::printf("mixed_recipe_lookup,%s,%lld,%lld\n", mkw ? "mkw" : "control",
                    probe.first_graphics_us.load(),
                    probe.first_compute_us.load());
        CHECK(warm.Stats().loaded == graphics_count + 1);
        CHECK(warm.Stats().compiled_at_runtime == 0);
        CHECK(probe.graphics_ready == graphics_count);
        CHECK(probe.compute_ready == 1);
        CHECK(probe.first_compute_us < probe.first_graphics_us);
    }
}

TEST_CASE("NVN lookahead starts saved graphics and compute work before a blocked draw resumes",
          "[nvn][nvn-preload-demand][pipeline-lookahead]") {
    using namespace std::chrono_literals;
    const auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    TempDirectory directory;
    PipelineCacheOptions options;
    options.directory = directory.path;
    options.driver_cache_file = false;
    options.prefetch_graphics = true;
    FreezableOracle oracle;
    const auto fragment = MakeTexturedFragment();
    const auto first = MakeAddProgram(0, 700);
    const auto last = MakeAddProgram(0, 711);
    const auto compute = MakeAddProgram(5, 712);
    const auto first_request = MakeGraphicsRequest(first, fragment, &oracle);
    const auto last_request = MakeGraphicsRequest(last, fragment, &oracle);
    const auto dispatch_request = MakeComputeRequest(compute, nullptr);
    {
        PipelineCache cold{*vulkan->device, options};
        for (u32 i = 0; i < 12; ++i) {
            const auto vertex = MakeAddProgram(0, 700 + i);
            REQUIRE(cold.GetGraphics(MakeGraphicsRequest(vertex, fragment, &oracle)));
        }
        REQUIRE(cold.GetCompute(dispatch_request));
        cold.Flush();
    }

    auto& dispatch = const_cast<Vulkan::vk::DeviceDispatch&>(vulkan->device->GetDispatchLoader());
    RecipePreloadProbe probe{dispatch};
    std::promise<void> release;
    probe.first_graphics_gate = release.get_future().share();
    probe.graphics_gate_count = std::clamp(std::thread::hardware_concurrency() / 2, 2u, 4u);
    PipelineCache warm{*vulkan->device, options};
    const auto wait_until = [](auto ready) {
        const auto until = std::chrono::steady_clock::now() + 2s;
        while (!ready() && std::chrono::steady_clock::now() < until) {
            std::this_thread::sleep_for(1ms);
        }
        return ready();
    };
    if (!wait_until([&] {
            return warm.CanPrefetch() && probe.graphics_started >= probe.graphics_gate_count;
        })) {
        release.set_value();
        FAIL("loader did not reach the graphics gates");
    }
    auto blocked = std::async(std::launch::async, [&] {
        return warm.GetGraphics(first_request, nullptr, [&](u64 key) {
            warm.PrefetchGraphics(last_request, key);
            warm.PrefetchCompute(dispatch_request, key);
            warm.PrefetchGraphics(last_request, key);
        });
    });
    const bool promoted = wait_until([&] {
        return probe.graphics_ready == 1 && probe.compute_ready == 1;
    });
    release.set_value();
    REQUIRE(blocked.get());
    CHECK(promoted);
    warm.Flush();
    CHECK(warm.Stats().preload_promoted == 2);
    CHECK(warm.Stats().compiled_at_runtime == 0);
    CHECK(probe.graphics_ready == 12);
    CHECK(probe.compute_ready == 1);
}

TEST_CASE("Mandatory graphics waits only for its matching saved texture variant",
          "[nvn][nvn-preload-demand]") {
    using namespace std::chrono_literals;
    const auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    TempDirectory directory;
    PipelineCacheOptions options;
    options.directory = directory.path;
    options.driver_cache_file = false;
    const auto vertex = MakeAddProgram(0, 406);
    const auto fragment = MakeTexturedFragment();
    FreezableOracle saved_oracle;
    FreezableOracle live_oracle;
    saved_oracle.answer.type = Shader::TextureType::Color2D;
    live_oracle.answer.type = Shader::TextureType::Color2DRect;
    const auto saved = MakeGraphicsRequest(vertex, fragment, &saved_oracle);
    const auto live = MakeGraphicsRequest(vertex, fragment, &live_oracle);
    {
        PipelineCache cold{*vulkan->device, options};
        REQUIRE(cold.GetGraphics(saved));
        cold.Flush();
    }
    auto& dispatch = const_cast<Vulkan::vk::DeviceDispatch&>(vulkan->device->GetDispatchLoader());
    RecipePreloadProbe probe{dispatch};
    std::promise<void> release;
    probe.first_graphics_gate = release.get_future().share();
    auto started = probe.first_graphics_started.get_future();
    PipelineCache warm{*vulkan->device, options};
    if (started.wait_for(2s) != std::future_status::ready) {
        release.set_value();
        FAIL("graphics preload did not reach the driver");
    }
    auto exact = std::async(std::launch::async, [&] { return warm.GetGraphics(saved); });
    auto different = std::async(std::launch::async, [&] { return warm.GetGraphics(live); });
    const auto exact_state = exact.wait_for(20ms);
    const auto different_state = different.wait_for(2s);
    release.set_value();
    const auto saved_pipeline = exact.get();
    const auto live_pipeline = different.get();
    CHECK(exact_state == std::future_status::timeout);
    CHECK(different_state == std::future_status::ready);
    REQUIRE(saved_pipeline);
    REQUIRE(live_pipeline);
    CHECK(saved_pipeline != live_pipeline);
    warm.Flush();
    CHECK(probe.graphics_started == 2);
    CHECK(warm.Stats().loaded == 1);
    CHECK(warm.Stats().compiled_at_runtime == 1);
    CHECK(warm.GetGraphics(saved) == saved_pipeline);
    CHECK(warm.GetGraphics(live) == live_pipeline);
}

TEST_CASE("NVN portable overflow retains its startup prefix and newest observations",
          "[nvn][portable-discovery]") {
    namespace Discovery = Vulkan::Nvn::Discovery;
    using Writer = Discovery::RotatingWriter;
    constexpr u64 title = 0x1234;
    constexpr Discovery::BuildId build{1, 2, 3};
    TempDirectory directory;
    const auto path = directory.path / Discovery::FileName(title, build);
    REQUIRE(Discovery::Save(path, title, build, {}));
    const auto header = std::filesystem::file_size(path);
    std::array<Discovery::Inputs, 9> inputs;
    for (u32 i = 0; i < inputs.size(); ++i) {
        auto program = MakeAddProgram(Vulkan::Nvn::STAGE_COMPUTE, i + 1);
        inputs[i].programs[Vulkan::Nvn::STAGE_COMPUTE] = {
            program.hash, std::move(program.control), std::move(program.code)};
    }
    const bool byte_limit = GENERATE(false, true);
    const size_t bytes = header + 8 * Discovery::Encode(inputs.front()).size();
    {
        Writer writer{byte_limit ? 32u : 8u, byte_limit ? bytes : Discovery::MAX_FILE_BYTES, 2};
        REQUIRE(writer.Lock(path));
        REQUIRE(writer.Open(title, build, {}, false));
        for (size_t i = 0; i < 8; ++i) {
            REQUIRE(writer.Append(Discovery::Encode(inputs[i])) == Writer::Result::Written);
        }
        const auto next = Discovery::Encode(inputs.back());
        CHECK(writer.Append(next, false) == Writer::Result::Full);
        REQUIRE(writer.Append(next) == Writer::Result::Written);
        CHECK(writer.Append(next) == Writer::Result::Duplicate);
        CHECK(writer.Append(Discovery::Encode(inputs[1])) == Writer::Result::Duplicate);
        bool found = true;
        REQUIRE(writer.Contains(Discovery::Encode(inputs[2]), found));
        CHECK_FALSE(found);
    }
    std::vector<Discovery::Inputs> reloaded;
    const auto result = Discovery::Load(path, title, build, reloaded);
    REQUIRE(result.status == Vulkan::Nvn::Disk::LoadStatus::Loaded);
    REQUIRE_FALSE(result.HasBadTail());
    REQUIRE(reloaded.size() == (byte_limit ? 5u : 6u));
    for (size_t i = 0; i < reloaded.size(); ++i) {
        const size_t expected = i < 2 ? i : inputs.size() - reloaded.size() + i;
        CHECK(Discovery::Encode(reloaded[i]) == Discovery::Encode(inputs[expected]));
    }
}

TEST_CASE("NVN records an observed prefetch or native hit exactly once on real use",
          "[nvn][portable-discovery][pipeline-lookahead]") {
    namespace Discovery = Vulkan::Nvn::Discovery;
    const auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    TempDirectory directory;
    auto options = AsyncOptions(false);
    options.directory = directory.path;
    options.title_id = 0x1234;
    options.game_build_id = {1, 2, 3};
    options.translation_epoch = "prefetch";
    options.prefetch_graphics = true;
    options.driver_cache_file = false;

    const auto vertex = MakeAddProgram(0, 12);
    const auto fragment = MakeTexturedFragment();
    const auto compute = MakeAddProgram(Vulkan::Nvn::STAGE_COMPUTE, 9);
    const auto unused = MakeAddProgram(Vulkan::Nvn::STAGE_COMPUTE, 17);
    FreezableOracle oracle;
    oracle.answer.type = Shader::TextureType::Color2D;
    auto graphics = MakeGraphicsRequest(vertex, fragment, &oracle);
    Vulkan::Nvn::GuestRenderPassKey guest_targets;
    guest_targets.color[0] = 0x25;
    const auto target = Vulkan::Nvn::ResolveHostFormat(*vulkan->device, guest_targets.color[0]);
    REQUIRE((target && target->attachable));
    graphics.targets.color[0] = static_cast<s32>(target->format);
    const auto dispatch = MakeComputeRequest(compute, &oracle);
    const auto never_used = MakeComputeRequest(unused, &oracle);

    const bool native = GENERATE(false, true);
    if (native) {
        PipelineCache prior{*vulkan->device, options};
        prior.Flush();
        REQUIRE(prior.GetGraphics(graphics));
        REQUIRE(prior.GetCompute(dispatch));
        prior.Flush();
    }
    options.record_portable_discovery = true;
    const auto path = options.directory / Discovery::FileName(options.title_id, options.game_build_id);
    {
        PipelineCache train{*vulkan->device, options};
        train.Flush();
        REQUIRE(train.RecordsPortableDiscovery());
        if (!native) {
            train.PrefetchGraphics(graphics, 0);
            train.Flush();
        }
        int scans = 0;
        const auto next = [&](u64) {
            ++scans;
            train.PrefetchCompute(dispatch, 0);
        };
        graphics.guest_targets = &guest_targets;
        REQUIRE(train.GetGraphics(graphics, nullptr, next));
        REQUIRE(train.GetGraphics(graphics, nullptr, next));
        train.Flush();
        CHECK(scans == 1);
        REQUIRE(train.GetCompute(dispatch, nullptr, [&](u64 skip) {
            ++scans;
            train.PrefetchCompute(never_used, skip);
        }));
        REQUIRE(train.GetCompute(dispatch));
        train.Flush();
        CHECK(scans == 2);
        CHECK(train.Stats().prefetch_used == (native ? 0 : 2));
        CHECK(train.Stats().prefetch_queued == (native ? 1 : 3));
        CHECK(train.Stats().compiled_at_runtime == (native ? 1 : 3));
    }
    std::vector<Discovery::Inputs> observations;
    REQUIRE(Discovery::Load(path, options.title_id, options.game_build_id, observations).records == 2);
    options.translation_epoch = "changed-translation";
    options.read_portable_discovery = true;
    options.record_portable_discovery = false;
    PipelineCache rebuilt{*vulkan->device, options};
    rebuilt.Flush();
    REQUIRE(rebuilt.Stats().loaded == 2);
    REQUIRE(rebuilt.GetGraphics(graphics));
    REQUIRE(rebuilt.GetCompute(dispatch));
    CHECK(rebuilt.Stats().compiled_at_runtime == 0);
}

TEST_CASE("Portable NVN translation keeps running past a slow graphics pipeline",
          "[nvn][portable-discovery]") {
    using namespace std::chrono_literals;
    const auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    TempDirectory directory;
    PipelineCacheOptions options;
    options.directory = directory.path;
    options.title_id = 0x1234;
    options.game_build_id = {1, 2, 3};
    options.record_portable_discovery = true;
    options.translation_epoch = "record";
    options.driver_cache_file = false;
    const auto vertex = MakeAddProgram(0, 13);
    const auto fragment = MakeTexturedFragment();
    FreezableOracle oracle;
    oracle.answer.type = Shader::TextureType::Color2D;
    auto graphics = MakeGraphicsRequest(vertex, fragment, &oracle);
    Vulkan::Nvn::GuestRenderPassKey guest_targets;
    guest_targets.color[0] = 0x25;
    const auto target = Vulkan::Nvn::ResolveHostFormat(*vulkan->device, guest_targets.color[0]);
    REQUIRE((target && target->attachable));
    graphics.targets.color[0] = static_cast<s32>(target->format);
    graphics.guest_targets = &guest_targets;
    constexpr u32 dispatches = 12;
    {
        PipelineCache train{*vulkan->device, options};
        train.Flush();
        REQUIRE(train.GetGraphics(graphics));
        for (u32 i = 0; i < dispatches; ++i) {
            const auto program = MakeAddProgram(Vulkan::Nvn::STAGE_COMPUTE, 200 + i);
            REQUIRE(train.GetCompute(MakeComputeRequest(program, &oracle)));
        }
        train.Flush();
    }
    options.translation_epoch = "rebuild";
    options.record_portable_discovery = false;
    options.read_portable_discovery = true;
    auto& dispatch = const_cast<Vulkan::vk::DeviceDispatch&>(vulkan->device->GetDispatchLoader());
    RecipePreloadProbe probe{dispatch};
    std::promise<void> release;
    probe.first_graphics_gate = release.get_future().share();
    auto started = probe.first_graphics_started.get_future();
    PipelineCache rebuilt{*vulkan->device, options};
    const auto status = started.wait_for(2s);
    const auto deadline = std::chrono::steady_clock::now() + 2s;
    while (probe.compute_ready.load() < dispatches && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(1ms);
    }
    const auto finished = probe.compute_ready.load();
    const auto graphics_finished = probe.graphics_ready.load();
    release.set_value();
    rebuilt.Flush();
    CHECK(status == std::future_status::ready);
    CHECK(finished == dispatches);
    CHECK(graphics_finished == 0);
    CHECK(rebuilt.Stats().loaded == dispatches + 1);
    REQUIRE(rebuilt.GetGraphics(graphics));
    CHECK(rebuilt.Stats().compiled_at_runtime == 0);
}

TEST_CASE("Portable NVN discovery rederives exact pipelines after translation cache invalidation",
          "[nvn][portable-discovery]") {
    namespace Discovery = Vulkan::Nvn::Discovery;
    const auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    TempDirectory directory;
    PipelineCacheOptions options;
    options.directory = directory.path;
    options.title_id = 0x1234;
    options.game_build_id = {1, 2, 3};
    options.record_portable_discovery = true;
    options.read_portable_discovery = true;
    options.translation_epoch = "observation-epoch";
    options.driver_cache_file = false;

    const auto vertex = MakeAddProgram(0, 13);
    const auto fragment = MakeTexturedFragment();
    const auto compute = MakeAddProgram(Vulkan::Nvn::STAGE_COMPUTE, 14);
    FreezableOracle oracle;
    oracle.answer.type = Shader::TextureType::Color2D;
    auto graphics = MakeGraphicsRequest(vertex, fragment, &oracle);
    Vulkan::Nvn::GuestRenderPassKey guest_targets;
    guest_targets.color[0] = 0x25;
    const auto target = Vulkan::Nvn::ResolveHostFormat(*vulkan->device, guest_targets.color[0]);
    REQUIRE((target && target->attachable));
    graphics.targets.color[0] = static_cast<s32>(target->format);
    graphics.guest_targets = &guest_targets;
    const auto dispatch = MakeComputeRequest(compute, &oracle);
    {
        PipelineCache train{*vulkan->device, options};
        train.Flush();
        REQUIRE(train.RecordsPortableDiscovery());
        REQUIRE(train.GetGraphics(graphics));
        oracle.answer.type = Shader::TextureType::Color2DRect;
        REQUIRE(train.GetGraphics(graphics));
        REQUIRE(train.GetCompute(dispatch));
        train.Flush();
        REQUIRE(train.Stats().compiled_at_runtime == 3);
    }
    const auto path = options.directory / Discovery::FileName(options.title_id, options.game_build_id);
    std::vector<Discovery::Inputs> loaded;
    REQUIRE(Discovery::Load(path, options.title_id, options.game_build_id, loaded).records == 3);
    REQUIRE_FALSE(loaded[0].queries.empty());
    const auto size = std::filesystem::file_size(path);
    options.translation_epoch = "upgrade-epoch";
    options.record_portable_discovery = false;
    {
        PipelineCache rebuilt{*vulkan->device, options};
        rebuilt.Flush();
        REQUIRE(rebuilt.Stats().loaded == 3);
        oracle.answer.type = Shader::TextureType::Color2DRect;
        const auto array = rebuilt.GetGraphics(graphics);
        REQUIRE(array);
        oracle.answer.type = Shader::TextureType::Color2D;
        const auto plain = rebuilt.GetGraphics(graphics);
        REQUIRE(plain);
        CHECK(plain != array);
        REQUIRE(rebuilt.GetCompute(dispatch));
        REQUIRE(rebuilt.Stats().compiled_at_runtime == 0);
        REQUIRE(std::filesystem::file_size(path) == size);
    }

    SECTION("a subsequent launch uses the newly saved active recipes") {
        options.read_portable_discovery = false;
        PipelineCache cached{*vulkan->device, options};
        cached.Flush();
        REQUIRE(cached.Stats().loaded == 3);
        oracle.answer.type = Shader::TextureType::Color2DRect;
        const auto array = cached.GetGraphics(graphics);
        REQUIRE(array);
        oracle.answer.type = Shader::TextureType::Color2D;
        const auto plain = cached.GetGraphics(graphics);
        REQUIRE(plain);
        CHECK(plain != array);
        REQUIRE(cached.GetCompute(dispatch));
        REQUIRE(cached.Stats().compiled_at_runtime == 0);
    }
}
