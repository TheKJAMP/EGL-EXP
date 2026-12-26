// SPDX-FileCopyrightText: Copyright (c) 2026 seedds (nxnative)
// SPDX-FileCopyrightText: Copyright 2026 Vortex727 (FUKKO)
// SPDX-License-Identifier: GPL-3.0-or-later AND MIT


#pragma once

#include <array>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

#include "common/common_types.h"
#include "shader_recompiler/environment.h"
#include "shader_recompiler/frontend/ampere/instruction.h"
#include "shader_recompiler/frontend/ir/basic_block.h"
#include "shader_recompiler/frontend/ir/program.h"
#include "shader_recompiler/frontend/maxwell/control_flow.h"
#include "shader_recompiler/host_translate_info.h"
#include "shader_recompiler/object_pool.h"
#include "shader_recompiler/profile.h"
#include "shader_recompiler/runtime_info.h"
#include "video_core/native_tensor_programs.h"
#include "video_core/nvn/shader/nvn_driver_layout.h"

namespace VideoCommon::Nvn {

constexpr u32 ControlMagic = 0x98761234;
constexpr u32 ControlVersion = 0xc9;
constexpr u32 SphBytes = 0x50;
constexpr u32 GraphicsHeaderBytes = 0x80;
constexpr u32 MinimumControlBytes = 0x68;
constexpr u32 ComputeControlBytes = 0xbc;

constexpr u32 ComputeEntryTableAlign = 0x10;

struct ComputeDriverLayout {
    u32 push_constant_offset{0x10};
    u32 push_constant_words{};
    u32 uniform_offset{};
    u32 uniform_count{};
    u32 storage_offset{};
    u32 storage_count{};
    u32 texture_offset{};
    u32 texture_count{};
    u32 separate_texture_offset{};
    u32 separate_texture_count{};
    u32 separate_sampler_offset{};
    u32 separate_sampler_count{};
    u32 image_offset{};
    u32 image_count{};
    u32 end_offset{};
    u32 declared_total{};
    bool total_matches{};

    [[nodiscard]] ComputeHandleTables HandleTables() const noexcept {
        return {texture_offset,          texture_count,
                image_offset,            image_count,
                separate_texture_offset, separate_texture_count,
                separate_sampler_offset, separate_sampler_count};
    }
    [[nodiscard]] bool operator==(const ComputeDriverLayout&) const noexcept = default;
};

struct MeshControl {
    u16 threads{};
    u16 output_bytes{};
    u16 local_bytes{};
    u8 topology{};
    u16 max_vertices{};
    u16 max_primitives{};
    u32 primitive_header_offset{};
    u16 primitive_header_bytes{};
};

[[nodiscard]] u32 MeshShaderA(const MeshControl& mesh) noexcept;
[[nodiscard]] u32 MeshShaderB(const MeshControl& mesh) noexcept;
[[nodiscard]] u32 MeshInitShader(const MeshControl& task) noexcept;
[[nodiscard]] std::array<u32, 3> MeshRegisters(const MeshControl* task,
                                               const MeshControl& mesh) noexcept;

struct TessellationMode {
    Shader::TessPrimitive primitive{};
    Shader::TessSpacing spacing{};
    bool clockwise{};
};

[[nodiscard]] constexpr Shader::InputTopology TessellatedTopology(
    Shader::TessPrimitive primitive) noexcept {
    return primitive == Shader::TessPrimitive::Isolines ? Shader::InputTopology::Lines
                                                        : Shader::InputTopology::Triangles;
}

struct NvnControl {
    u32 magic{};
    u32 version{};
    u32 own_length{};
    u32 inst_bytes{};
    u32 c1_offset{};
    u32 code_bytes{};
    u32 register_count{};
    u32 stage_byte{};
    u32 local_memory_per_warp_bytes{};
    std::array<u32, 3> thread_group{};
    u32 shared_memory_bytes{};
    [[nodiscard]] u32 LocalMemoryBytes() const noexcept {
        return local_memory_per_warp_bytes / 32;
    }
    bool has_compute_counts{};
    std::array<u8, 0x14> compute_raw{};
    ComputeDriverLayout compute;
    TessellationMode tessellation;
    MeshControl mesh;
};

[[nodiscard]] std::optional<TessellationMode> ParseTessellation(std::span<const u8> control,
                                                                std::string& error);
[[nodiscard]] std::optional<NvnControl> ParseControl(std::span<const u8> control,
                                                     std::string& error);

struct NvnProgramBinary {
    ShaderStage stage{};
    std::span<const u8> control;
    std::span<const u8> code;
};

[[nodiscard]] std::optional<ShaderStage> StageFromSph(std::span<const u8> code);

[[nodiscard]] bool IsMkwGrassCull(std::span<const u8> code);

struct LoweredNvnProgram {
    ShaderStage stage{};
    NvnControl control;
    std::vector<Shader::Ampere::Instruction> native;
    NativeTensorLowering tensor_lowering{NativeTensorLowering::None};
    u32 attributes_read_mask{};
    bool uses_async_copy{};
    std::vector<u8> branch_targets;
    u32 texture_bound{~0U};
    u32 surface_bound{~0U};
    u32 source_size{};
    std::array<u32, SphBytes / sizeof(u32)> sph{};
    std::vector<u32> c1;
    bool capture_complete{};
    u32 instruction_count{};
    u64 native_key{};
    std::string error;
    u32 error_offset{};
    std::array<u32, 4> error_words{};
    u32 failed_instruction{~0U};
    std::optional<std::array<u32, SphBytes / sizeof(u32)>> primitive_header;

    [[nodiscard]] explicit operator bool() const noexcept {
        return error.empty();
    }
};

[[nodiscard]] std::shared_ptr<const LoweredNvnProgram> PrepareNvnProgram(
    const NvnProgramBinary& binary, NativeTensorLowering tensor = NativeTensorLowering::None);

struct NvnHandleRecord {
    u32 bank{};
    u32 offset{};
    bool storage_image{};
};

struct NvnTextureInfo {
    Shader::TextureType type{Shader::TextureType::Color2D};
    Shader::TexturePixelFormat format{Shader::TexturePixelFormat::A8B8G8R8_UNORM};
    bool is_integer{};

    [[nodiscard]] bool operator==(const NvnTextureInfo&) const = default;
};

namespace TextureRead {
inline constexpr u8 Type = 1 << 0;
inline constexpr u8 IsRectangle = 1 << 1;
inline constexpr u8 IsBuffer = 1 << 2;
inline constexpr u8 Format = 1 << 3;
inline constexpr u8 Integer = 1 << 4;
inline constexpr u8 All = Type | Format | Integer;
inline constexpr u8 Mask = All | IsRectangle | IsBuffer;
}

[[nodiscard]] NvnTextureInfo VisibleTextureInfo(const NvnTextureInfo& info, u8 reads) noexcept;

using NvnTextureInfoFn = std::function<NvnTextureInfo(const NvnHandleRecord&)>;

struct NvnEnvironmentOptions {
    NvnTextureInfoFn texture_info;
    std::optional<u32> compute_local_memory_size;
    std::optional<u32> compute_shared_memory_size;
    std::array<u32, 3> mesh_registers{};
};

class NvnEnvironment final : public Shader::Environment {
public:
    explicit NvnEnvironment(std::shared_ptr<const LoweredNvnProgram> lowered,
                            NvnEnvironmentOptions options = {});
    ~NvnEnvironment() override;

    [[nodiscard]] u64 ReadInstruction(u32 address) override;
    [[nodiscard]] bool IsNativeProgram() const override;
    [[nodiscard]] std::optional<Shader::Ampere::NativeAmpereView> NativeAmpereProgram()
        const override;
    [[nodiscard]] bool IsNvnHleProgram() const override {
        return true;
    }
    [[nodiscard]] bool IsCbufStorageBufferPointer(u32 cbuf_index, u32 cbuf_offset) override;
    [[nodiscard]] u32 ReadCbufValue(u32 cbuf_index, u32 cbuf_offset) override;
    [[nodiscard]] Shader::TextureType ReadTextureType(u32 raw_handle) override;
    [[nodiscard]] bool IsTextureType(u32 raw_handle, Shader::TextureType type) override;
    [[nodiscard]] Shader::TexturePixelFormat ReadTexturePixelFormat(u32 raw_handle) override;
    [[nodiscard]] bool IsTexturePixelFormatInteger(u32 raw_handle) override;
    [[nodiscard]] bool IsStorageImageFormatInteger(u32 raw_handle) override;
    [[nodiscard]] u32 ReadViewportTransformState() override;
    [[nodiscard]] u32 TextureBoundBuffer() const override;
    [[nodiscard]] u32 SurfaceBoundBuffer() const;
    [[nodiscard]] u32 LocalMemorySize() const override;
    [[nodiscard]] u32 SharedMemorySize() const override;
    [[nodiscard]] std::array<u32, 3> WorkgroupSize() const override;
    [[nodiscard]] bool HasHLEMacroState() const override;
    [[nodiscard]] std::optional<Shader::ReplaceConstant> GetReplaceConstBuffer(u32 bank,
                                                                              u32 offset) override;
    [[nodiscard]] Shader::NvnBufferWindow NvnComputeBufferWindow() const override;
    void Dump(u64 pipeline_hash, u64 shader_hash) override;

    [[nodiscard]] const LoweredNvnProgram& Program() const noexcept {
        return *lowered;
    }
    [[nodiscard]] std::span<const NvnHandleRecord> HandleRecords() const noexcept {
        return records;
    }
    [[nodiscard]] std::span<const u8> HandleReads() const noexcept {
        return reads;
    }
    [[nodiscard]] bool HandleKeyOverflow() const noexcept {
        return key_overflow;
    }

private:
    [[nodiscard]] u32 RecordHandle(NvnHandleRecord record);
    [[nodiscard]] const NvnHandleRecord* RecordOf(u32 raw_handle) const noexcept;
    [[nodiscard]] NvnTextureInfo InfoOf(u32 raw_handle, u8 read);

    std::shared_ptr<const LoweredNvnProgram> lowered;
    NvnEnvironmentOptions options;
    std::vector<NvnHandleRecord> records;
    std::vector<u8> reads;
    std::unordered_map<u64, u32> record_index;
    u32 texture_bound{};
    u32 local_memory_size{};
    u32 shared_memory_size{};
    std::array<u32, 3> workgroup_size{};
    bool key_overflow{};
};

struct NvnShaderPools {
    void ReleaseContents() {
        flow_block.ReleaseContents();
        block.ReleaseContents();
        inst.ReleaseContents();
    }

    Shader::ObjectPool<Shader::IR::Inst> inst{8192};
    Shader::ObjectPool<Shader::IR::Block> block{32};
    Shader::ObjectPool<Shader::Maxwell::Flow::Block> flow_block{32};
};

[[nodiscard]] Shader::IR::Program TranslateNvnStage(NvnShaderPools& pools, NvnEnvironment& env,
                                                    const Shader::HostTranslateInfo& host_info);

[[nodiscard]] Shader::Profile MakeReferenceProfile();
[[nodiscard]] Shader::HostTranslateInfo MakeReferenceHostInfo();

}
