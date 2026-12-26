// SPDX-FileCopyrightText: Copyright 2026 Vortex727 (FUKKO)
// SPDX-License-Identifier: GPL-3.0-or-later


#pragma once

#include <array>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <functional>
#include <span>
#include <stop_token>
#include <string>
#include <string_view>
#include <vector>

#include "common/common_types.h"
#include "video_core/pipeline_cache_files.h"
#include "video_core/renderer_vulkan/nvn/nvn_pipeline_cache.h"

namespace Vulkan::Nvn::Disk {

inline constexpr u32 FORMAT_VERSION = VideoCommon::NVN_PIPELINE_CACHE_VERSION;
inline constexpr u32 RECORD_TAG = 0x4352564Eu;
inline constexpr u32 MAX_RECORD_BYTES = 256u << 20;
inline constexpr size_t FRAME_BYTES = 16;

enum class RecordType : u32 {
    Shader = 1,
    GraphicsPipeline = 2,
    ComputePipeline = 3,
};

struct ContentId {
    u64 lo{};
    u64 hi{};
    [[nodiscard]] bool operator==(const ContentId&) const = default;
    [[nodiscard]] bool IsZero() const noexcept {
        return lo == 0 && hi == 0;
    }
};
struct ContentIdHash {
    [[nodiscard]] size_t operator()(const ContentId& id) const noexcept {
        return static_cast<size_t>(id.lo ^ (id.hi * 0x9E3779B97F4A7C15ull));
    }
};

[[nodiscard]] ContentId MakeContentId(u32 stage, u64 program_hash, u64 runtime_hash,
                                      u64 queries_hash);
[[nodiscard]] u64 HashQueries(std::span<const TextureQuery> queries);

void CanonicalizeState(GraphicsFixedState& state, VertexInputMode mode);

struct Header {
    std::string revision;
    std::string translation_key;
    u32 vendor_id{};
    u32 device_id{};
    u32 driver_version{};
    u64 cache_uuid_hash{};
    u64 profile_hash{};
    [[nodiscard]] bool operator==(const Header&) const = default;
};

inline constexpr u32 SHADER_STORES_VIEWPORT_INDEX = 1u << 0;

struct ShaderRecord {
    ContentId id;
    u32 stage{};
    u64 program_hash{};
    u32 flags{};
    u32 attributes_read{};
    u64 input_types{};
    u32 outputs_written{};
    std::array<u32, 3> workgroup_size{};
    u32 shared_memory_size{};
    bool has_program_constants{};
    std::vector<u32> program_constants;
    std::vector<u32> spirv;
    VC::DescriptorLayout layout;
    std::vector<TextureQuery> queries;
};

struct GraphicsPipelineRecord {
    std::array<ContentId, GRAPHICS_STAGE_COUNT> shaders{};
    GraphicsFixedState state{};
    RenderPassKey targets;
    u32 push_constant_size{};
    u32 viewport_count{1};
};

struct ComputePipelineRecord {
    ContentId shader;
    u32 push_constant_size{};
    u32 environment_flags{};
    u32 local_memory_size{};
    u32 shared_memory_size{};
    VC::ComputeDriverLayout compute_layout;
};

struct Contents {
    std::vector<ShaderRecord> shaders;
    std::vector<GraphicsPipelineRecord> graphics;
    std::vector<ComputePipelineRecord> compute;
};

enum class LoadStatus {
    Missing,
    Rejected,
    Loaded,
};

struct LoadResult {
    LoadStatus status{LoadStatus::Missing};
    std::string reason;
    size_t valid_bytes{};
    size_t input_bytes{};
    size_t records{};
    [[nodiscard]] bool HasBadTail() const noexcept {
        return status == LoadStatus::Loaded && valid_bytes != input_bytes;
    }
};

[[nodiscard]] u32 Crc32(std::span<const u8> data, u32 crc = 0);

[[nodiscard]] std::vector<u8> EncodeHeader(const Header& header);
[[nodiscard]] std::vector<u8> EncodeShader(const ShaderRecord& record);
[[nodiscard]] std::vector<u8> EncodeGraphicsPipeline(const GraphicsPipelineRecord& record);
[[nodiscard]] std::vector<u8> EncodeComputePipeline(const ComputePipelineRecord& record);

[[nodiscard]] LoadResult Parse(std::span<const u8> bytes, const Header& expected,
                               Contents& contents);

[[nodiscard]] std::vector<u8> SerializeDescriptorLayout(const VC::DescriptorLayout& layout);
[[nodiscard]] bool DeserializeDescriptorLayout(std::span<const u8> bytes,
                                               VC::DescriptorLayout& out);

[[nodiscard]] LoadResult LoadFile(const std::filesystem::path& path, const Header& expected,
                                  Contents& contents);

[[nodiscard]] bool PrepareFile(const std::filesystem::path& path, const Header& header,
                               const LoadResult& load);

class Appender {
public:
    [[nodiscard]] bool Open(const std::filesystem::path& path);
    [[nodiscard]] bool Append(std::span<const u8> record);
    void Close() { file.close(); file.clear(); }
    [[nodiscard]] bool IsOpen() const noexcept {
        return file.is_open();
    }

private:
    std::ofstream file;
};

[[nodiscard]] bool WriteFileAtomic(const std::filesystem::path& path, std::span<const u8> data,
                                   std::stop_token stop = {});

[[nodiscard]] std::string_view TranslationEpoch();

struct TranslationInputs {
    std::string_view epoch;
    u64 switches_hash{};
    u32 vendor_id{};
    u32 device_id{};
    u32 driver_version{};
    u64 cache_uuid_hash{};
    u64 profile_hash{};
};

[[nodiscard]] std::string MakeTranslationKey(const TranslationInputs& inputs);

[[nodiscard]] std::string FileNameForKey(std::string_view key);

void PruneCacheFiles(const std::filesystem::path& directory,
                     const std::filesystem::path& keep_path, size_t keep);

}
