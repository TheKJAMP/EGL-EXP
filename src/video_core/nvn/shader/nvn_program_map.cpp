// SPDX-FileCopyrightText: Copyright (c) 2026 seedds (nxnative)
// SPDX-FileCopyrightText: Copyright 2026 Vortex727 (FUKKO)
// SPDX-License-Identifier: GPL-3.0-or-later AND MIT

#include "common/settings.h"
#include "video_core/nvn/shader/nvn_program_map.h"

#include <algorithm>
#include <cstring>
#include <utility>

#include <fmt/format.h>

#include "common/alignment.h"
#include "shader_recompiler/exception.h"
#include "shader_recompiler/frontend/ampere/control_flow.h"
#include "shader_recompiler/frontend/ampere/instruction.h"
#include "shader_recompiler/frontend/ampere/program_capture.h"
#include "shader_recompiler/frontend/ampere/translate_program.h"
#include "shader_recompiler/program_header.h"

namespace VideoCommon::Nvn {
namespace {

u32 ReadU32(std::span<const u8> bytes, size_t offset) {
    u32 value;
    std::memcpy(&value, bytes.data() + offset, sizeof(value));
    return value;
}

u32 ReadU16(std::span<const u8> bytes, size_t offset) {
    u16 value;
    std::memcpy(&value, bytes.data() + offset, sizeof(value));
    return value;
}

constexpr u32 UnknownHandleKey = 0xFFF;

Shader::Ampere::LoweringOptions MakeLoweringOptions(ShaderStage stage,
                                                    NativeTensorLowering tensor) {
    using Shader::Ampere::TessellationStage;
    const bool compute = stage == ShaderStage::Compute;
    return {
        .geometry = stage == ShaderStage::Geometry,
        .tensor = compute && tensor != NativeTensorLowering::None,
        .compact_tensor = compute && tensor == NativeTensorLowering::Compact,
        .tessellation_stage = stage == ShaderStage::TessControl ? TessellationStage::Control
                              : stage == ShaderStage::TessEval ? TessellationStage::Evaluation
                                                               : TessellationStage::None,
    };
}

std::shared_ptr<LoweredNvnProgram> CaptureNvnProgram(const NvnProgramBinary& binary,
                                                     NativeTensorLowering tensor,
                                                     u32& out_header_bytes) {
    using Shader::Ampere::Instruction;
    using Capture = Shader::Ampere::ProgramCaptureState;

    auto result = std::make_shared<LoweredNvnProgram>();
    result->stage = binary.stage;
    result->tensor_lowering = tensor;
    const auto fail = [&](std::string message) {
        result->error = std::move(message);
        return result;
    };

    std::string control_error;
    const auto control = ParseControl(binary.control, control_error);
    if (!control) {
        return fail("control: " + control_error);
    }
    result->control = *control;
    const bool is_compute = binary.stage == ShaderStage::Compute;
    const bool needs_stage_byte = is_compute || binary.stage == ShaderStage::Task ||
                                  binary.stage == ShaderStage::Mesh;
    if (needs_stage_byte ? control->stage_byte != static_cast<u32>(binary.stage)
                         : control->stage_byte >= static_cast<u32>(ShaderStage::Compute)) {
        return fail(fmt::format("control: stage byte {} does not match the requested {} stage",
                                control->stage_byte, StageName(binary.stage)));
    }
    if (binary.stage == ShaderStage::TessEval) {
        const auto tessellation = ParseTessellation(binary.control, control_error);
        if (!tessellation) {
            return fail("control: " + control_error);
        }
        result->control.tessellation = *tessellation;
    }
    if (binary.code.size() != control->code_bytes) {
        return fail(fmt::format("control: code area is {:#x} bytes, control says {:#x}",
                                binary.code.size(), control->code_bytes));
    }
    out_header_bytes = is_compute ? 0 : GraphicsHeaderBytes;
    if (control->inst_bytes < out_header_bytes ||
        (control->inst_bytes - out_header_bytes) % sizeof(Instruction) != 0) {
        return fail(fmt::format("control: instruction bytes {:#x} are not {}whole instructions",
                                control->inst_bytes, is_compute ? "" : "header + "));
    }
    const u32 instruction_count = (control->inst_bytes - out_header_bytes) / sizeof(Instruction);
    if (instruction_count == 0) {
        return fail("control: program has no instructions");
    }
    if (!is_compute) {
        std::memcpy(result->sph.data(), binary.code.data(), SphBytes);
    }
    {
        const size_t c1_words = (control->code_bytes - control->c1_offset) / sizeof(u32);
        result->c1.resize(c1_words);
        if (c1_words != 0) {
            std::memcpy(result->c1.data(), binary.code.data() + control->c1_offset,
                        c1_words * sizeof(u32));
        }
    }
    if (binary.stage == ShaderStage::Mesh && control->mesh.primitive_header_bytes != 0) {
        const u64 offset = control->mesh.primitive_header_offset;
        if (control->mesh.primitive_header_bytes < SphBytes ||
            offset + SphBytes > control->code_bytes) {
            return fail(fmt::format("control: per-primitive header of {:#x} bytes at +{:#x} is "
                                    "not a header inside the {:#x}-byte code area",
                                    control->mesh.primitive_header_bytes, offset,
                                    control->code_bytes));
        }
        auto& header = result->primitive_header.emplace();
        std::memcpy(header.data(), binary.code.data() + offset, SphBytes);
    }

    Capture capture;
    bool complete = false;
    static_assert(sizeof(Instruction) == 4 * sizeof(u32));
    constexpr u32 FooterInstructions = 8;
    constexpr u32 FooterMagic = 0x12345678;
    const auto is_mov_rz = [](const Instruction& instruction, u32 immediate) {
        return instruction.words[0] == 0x00ff7802U && instruction.words[1] == immediate;
    };
    const u32 limit = (std::min<u32>)(instruction_count, Capture::MaximumInstructions);
    result->native.reserve(limit);
    for (u32 index = 0; index < limit; ++index) {
        Instruction instruction;
        std::memcpy(&instruction, binary.code.data() + out_header_bytes + index * sizeof(Instruction),
                    sizeof(instruction));
        if (index != 0 && is_mov_rz(result->native.back(), FooterMagic) &&
            is_mov_rz(instruction, out_header_bytes + (index - 1 + FooterInstructions) *
                                                          static_cast<u32>(sizeof(Instruction)))) {
            result->native.pop_back();
            complete = true;
            break;
        }
        result->native.push_back(instruction);
        const auto status = capture.Observe(instruction, index);
        if (status == Capture::Result::InvalidTarget && capture.FallbackEnd() != 0) {
            result->native.resize(capture.FallbackEnd());
            complete = true;
            break;
        }
        if (status == Capture::Result::InvalidTarget) {
            result->error_offset = index * static_cast<u32>(sizeof(Instruction));
            result->failed_instruction = index;
            result->error_words = instruction.words;
            return fail(fmt::format("capture: branch outside capture bounds at +{:#x}",
                                    result->error_offset));
        }
        if (status == Capture::Result::Complete) {
            complete = true;
            break;
        }
    }
    result->capture_complete = complete;
    result->native_key = Shader::Ampere::NativeProgramKey(result->native);
    return result;
}

}

std::optional<TessellationMode> ParseTessellation(std::span<const u8> control,
                                                  std::string& error) {
    if (control.size() < MinimumControlBytes) {
        error = fmt::format("control section is {} bytes, need at least {:#x}", control.size(),
                            MinimumControlBytes);
        return std::nullopt;
    }
    TessellationMode mode;
    switch (const u32 domain = ReadU32(control, 0x58)) {
    case 0x0004:
        mode.primitive = Shader::TessPrimitive::Triangles;
        break;
    case 0x0007:
        mode.primitive = Shader::TessPrimitive::Quads;
        break;
    case 0x8e7a:
        mode.primitive = Shader::TessPrimitive::Isolines;
        break;
    default:
        error = fmt::format("unknown tessellation domain {:#x}", domain);
        return std::nullopt;
    }
    switch (const u32 spacing = ReadU32(control, 0x5c)) {
    case 0x0202:
        mode.spacing = Shader::TessSpacing::Equal;
        break;
    case 0x8e7b:
        mode.spacing = Shader::TessSpacing::FractionalOdd;
        break;
    case 0x8e7c:
        mode.spacing = Shader::TessSpacing::FractionalEven;
        break;
    default:
        error = fmt::format("unknown tessellation spacing {:#x}", spacing);
        return std::nullopt;
    }
    const u32 winding = ReadU32(control, 0x64);
    if (winding != 0x0900 && winding != 0x0901) {
        error = fmt::format("unknown tessellation winding {:#x}", winding);
        return std::nullopt;
    }
    mode.clockwise = winding == 0x0900;
    return mode;
}

bool IsMkwGrassCull(std::span<const u8> code) {
    if (code.size() == 0x1100 && ReadU32(code, 0x160) == 0x02000386U &&
        ReadU32(code, 0x1000) == 4U) {
        std::array<Shader::Ampere::Instruction, 0xe90 / sizeof(Shader::Ampere::Instruction)> native;
        std::memcpy(native.data(), code.data(), sizeof(native));
        return Shader::Ampere::NativeProgramKey(native) == 0xb46b1cf95d08b796ULL;
    }
    if (code.size() != 0xb00 || ReadU32(code, 0xb0) != 0xff008986U ||
        ReadU32(code, 0xa00) != 8U) {
        return false;
    }
    std::array<Shader::Ampere::Instruction, 0x930 / sizeof(Shader::Ampere::Instruction)> native;
    std::memcpy(native.data(), code.data(), sizeof(native));
    return Shader::Ampere::NativeProgramKey(std::span{native}.first(native.size() - 1)) ==
               0x5c18760f9c878244ULL ||
           Shader::Ampere::NativeProgramKey(native) == 0x857e4341dbca8d36ULL;
}

std::optional<NvnControl> ParseControl(std::span<const u8> control, std::string& error) {
    if (control.size() < MinimumControlBytes) {
        error = fmt::format("control section is {} bytes, need at least {:#x}", control.size(),
                            MinimumControlBytes);
        return std::nullopt;
    }
    NvnControl result;
    result.magic = ReadU32(control, 0);
    result.version = ReadU32(control, 4);
    if (result.magic != ControlMagic) {
        error = fmt::format("bad control magic {:#x}", result.magic);
        return std::nullopt;
    }
    if (result.version != ControlVersion) {
        error = fmt::format("unsupported control version {:#x}", result.version);
        return std::nullopt;
    }
    result.own_length = ReadU32(control, 0x30);
    result.inst_bytes = ReadU32(control, 0x38);
    result.c1_offset = ReadU32(control, 0x40);
    result.code_bytes = ReadU32(control, 0x44);
    result.register_count = control[0x4c];
    result.stage_byte = control[0x56];
    for (size_t i = 0; i < 3; ++i) {
        result.thread_group[i] = ReadU32(control, 0x58 + i * 4);
    }
    result.local_memory_per_warp_bytes = ReadU32(control, 0x50);
    result.shared_memory_bytes = ReadU32(control, 0x64);
    if (result.stage_byte >= ShaderStageCount) {
        error = fmt::format("bad stage byte {:#x}", result.stage_byte);
        return std::nullopt;
    }
    if (result.c1_offset > result.code_bytes) {
        error = fmt::format("c1 offset {:#x} is past the code area ({:#x})", result.c1_offset,
                            result.code_bytes);
        return std::nullopt;
    }
    if (result.inst_bytes > result.code_bytes) {
        error = fmt::format("instruction bytes {:#x} exceed the code area ({:#x})",
                            result.inst_bytes, result.code_bytes);
        return std::nullopt;
    }
    if (result.c1_offset < result.inst_bytes) {
        error = fmt::format("c1 offset {:#x} is inside the instructions ({:#x} bytes)",
                            result.c1_offset, result.inst_bytes);
        return std::nullopt;
    }
    if (result.stage_byte == static_cast<u32>(ShaderStage::Compute)) {
        if (control.size() < ComputeControlBytes) {
            error = fmt::format("compute control section is {} bytes, need at least {:#x}",
                                control.size(), ComputeControlBytes);
            return std::nullopt;
        }
        result.has_compute_counts = true;
        std::memcpy(result.compute_raw.data(), control.data() + 0xa8, result.compute_raw.size());
        auto& layout = result.compute;
        layout.push_constant_words = control[0xa9];
        layout.uniform_count = control[0xb1];
        layout.storage_count = control[0xb2];
        layout.texture_count = control[0xb3];
        layout.separate_texture_count = control[0xb4];
        layout.separate_sampler_count = control[0xb5];
        layout.image_count = control[0xb6];
        layout.declared_total = ReadU16(control, 0xba);
        layout.uniform_offset = Common::AlignUp(
            layout.push_constant_offset + layout.push_constant_words * 4, ComputeEntryTableAlign);
        layout.storage_offset = layout.uniform_offset + layout.uniform_count * 0x10;
        layout.texture_offset = layout.storage_offset + layout.storage_count * 0x10;
        layout.separate_texture_offset =
            layout.texture_offset + layout.texture_count * HandleStride;
        layout.separate_sampler_offset =
            layout.separate_texture_offset + layout.separate_texture_count * HandleStride;
        layout.image_offset =
            layout.separate_sampler_offset + layout.separate_sampler_count * HandleStride;
        layout.end_offset = layout.image_offset + layout.image_count * HandleStride;
        layout.total_matches = layout.end_offset == layout.declared_total;
        if (layout.declared_total == 0 && layout.end_offset == layout.push_constant_offset) {
            layout.storage_offset = StorageBufferBase(ShaderStage::Compute);
            layout.storage_count = StorageBufferSlots;
            layout.end_offset = layout.storage_offset + layout.storage_count * StorageBufferStride;
        }
        if (layout.end_offset > DriverBankBytes) {
            error = fmt::format("compute bindings end at {:#x}, past the {:#x}-byte driver bank",
                                layout.end_offset, DriverBankBytes);
            return std::nullopt;
        }
    }
    if (result.stage_byte == static_cast<u32>(ShaderStage::Task) ||
        result.stage_byte == static_cast<u32>(ShaderStage::Mesh)) {
        auto& mesh = result.mesh;
        mesh.threads = static_cast<u16>(ReadU16(control, 0x58));
        mesh.output_bytes = static_cast<u16>(ReadU16(control, 0x5a));
        mesh.local_bytes = static_cast<u16>(ReadU16(control, 0x5c));
        mesh.topology = control[0x5f];
        mesh.max_vertices = static_cast<u16>(ReadU16(control, 0x60));
        mesh.max_primitives = static_cast<u16>(ReadU16(control, 0x62));
        if (result.stage_byte == static_cast<u32>(ShaderStage::Mesh)) {
            constexpr size_t MeshControlBytes = 0x6a;
            if (control.size() < MeshControlBytes) {
                error = fmt::format("mesh control section is {} bytes, need at least {:#x}",
                                    control.size(), MeshControlBytes);
                return std::nullopt;
            }
            mesh.primitive_header_offset = ReadU32(control, 0x64);
            mesh.primitive_header_bytes = static_cast<u16>(ReadU16(control, 0x68));
        }
    }
    return result;
}

u32 MeshShaderA(const MeshControl& mesh) noexcept {
    const u32 topology = mesh.topology == 1 ? 0U : mesh.topology == 2 ? 1U : 4U;
    return topology | (u32{mesh.max_vertices} & 0x1ff) << 4 |
           (u32{mesh.max_primitives} & 0x3ff) << 13;
}

u32 MeshShaderB(const MeshControl& mesh) noexcept {
    return ((u32{mesh.local_bytes} * 2 + 0xfe) & 0x1ff00) | (u32{mesh.threads} & 0x3f) << 20;
}

u32 MeshInitShader(const MeshControl& task) noexcept {
    const u32 passed = task.output_bytes == 0 ? 1U : (u32{task.output_bytes} + 0x7f) >> 7;
    const u32 local = passed + ((u32{task.local_bytes} + 0x7f) >> 7);
    return (passed & 0x1ff) << 22 | (u32{task.threads} & 0x3f) | ((local << 12) & 0x1ff000);
}

std::array<u32, 3> MeshRegisters(const MeshControl* task, const MeshControl& mesh) noexcept {
    return {MeshShaderA(mesh), MeshShaderB(mesh), task != nullptr ? MeshInitShader(*task) : 0U};
}

std::optional<ShaderStage> StageFromSph(std::span<const u8> code) {
    if (code.size() < sizeof(u32)) {
        return std::nullopt;
    }
    return StageFromSphType((ReadU32(code, 0) >> 10) & 0xF);
}

std::shared_ptr<const LoweredNvnProgram> PrepareNvnProgram(const NvnProgramBinary& binary,
                                                          NativeTensorLowering tensor) {
    using Shader::Ampere::Instruction;

    u32 header_bytes{};
    auto result = CaptureNvnProgram(binary, tensor, header_bytes);
    if (!result->error.empty()) {
        return std::shared_ptr<const LoweredNvnProgram>{std::move(result)};
    }

    auto analysis =
        Shader::Ampere::AnalyzeProgram(result->native, MakeLoweringOptions(binary.stage, tensor));
    if (!analysis) {
        const size_t failed = analysis.error_offset / sizeof(Instruction);
        result->error_offset = analysis.error_offset;
        if (failed < result->native.size()) {
            result->failed_instruction = static_cast<u32>(failed);
            result->error_words = result->native[failed].words;
        }
        const std::string reason{analysis.error};
        result->error =
            result->capture_complete
                ? "lower: " + reason
                : "capture: program never completes within its instruction bytes; lower: " + reason;
        return std::shared_ptr<const LoweredNvnProgram>{std::move(result)};
    }

    if (binary.stage == ShaderStage::Compute && IsMkwGrassCull(binary.code) &&
        result->native.size() > 0x160 / sizeof(Instruction)) {
        const size_t reset_pc = binary.code.size() == 0x1100 ? 0x160 : 0xb0;
        result->native[reset_pc / sizeof(Instruction)] = Instruction{{0x7918, 0, 0, 0x000fc000}};
    }
    result->texture_bound = analysis.required_texture_buffer;
    result->surface_bound = analysis.required_texture_buffer;
    result->source_size = header_bytes + analysis.source_size;
    result->instruction_count = analysis.instruction_count;
    result->attributes_read_mask = analysis.generic_attributes_read;
    result->uses_async_copy = analysis.uses_async_copy;
    result->branch_targets = std::move(analysis.branch_targets);
    return result;
}

NvnEnvironment::NvnEnvironment(std::shared_ptr<const LoweredNvnProgram> lowered_,
                               NvnEnvironmentOptions options_)
    : lowered{std::move(lowered_)}, options{std::move(options_)} {
    const bool is_compute = lowered->stage == ShaderStage::Compute;
    stage = ToRecompilerStage(lowered->stage);
    is_proprietary_driver = true;
    static_assert(sizeof(sph) == SphBytes);
    std::memcpy(&sph, lowered->sph.data(), sizeof(sph));
    texture_bound = lowered->texture_bound;
    if (lowered->stage == ShaderStage::Geometry) {
        gp_passthrough_mask.fill(~0u);
        for (u32 attribute = 28; attribute < 160; ++attribute) {
            gp_passthrough_mask[attribute / 32] &= ~(1u << (attribute % 32));
        }
    }
    if (lowered->stage == ShaderStage::Task || lowered->stage == ShaderStage::Mesh) {
        mesh_registers = options.mesh_registers;
        if (lowered->primitive_header) {
            static_assert(sizeof(mesh_primitive_header) == SphBytes);
            std::memcpy(&mesh_primitive_header, lowered->primitive_header->data(), SphBytes);
        }
    }
    if (is_compute) {
        start_address = SphBytes;
        local_memory_size =
            options.compute_local_memory_size.value_or(lowered->control.LocalMemoryBytes());
        shared_memory_size =
            options.compute_shared_memory_size.value_or(lowered->control.shared_memory_bytes);
        workgroup_size = lowered->control.thread_group;
    } else {
        start_address = 0;
        local_memory_size =
            static_cast<u32>(sph.LocalMemorySize()) + sph.common3.shader_local_memory_crs_size;
    }
}

NvnEnvironment::~NvnEnvironment() = default;

u64 NvnEnvironment::ReadInstruction(u32 address) {
    throw Shader::RuntimeError("NvnEnvironment does not support Maxwell ReadInstruction at {:#x}",
                               address);
}

bool NvnEnvironment::IsNativeProgram() const {
    return true;
}

std::optional<Shader::Ampere::NativeAmpereView> NvnEnvironment::NativeAmpereProgram() const {
    if (lowered->native.empty()) {
        return std::nullopt;
    }
    return Shader::Ampere::NativeAmpereView{
        .code = lowered->native,
        .options = MakeLoweringOptions(lowered->stage, lowered->tensor_lowering),
        .uses_async_copy = lowered->uses_async_copy,
        .branch_targets = lowered->branch_targets.empty() ? nullptr : &lowered->branch_targets,
    };
}

bool NvnEnvironment::IsCbufStorageBufferPointer(u32 cbuf_index, u32 cbuf_offset) {
    if (cbuf_index != DriverBank) {
        return false;
    }
    if (lowered->stage != ShaderStage::Compute) {
        return StorageBufferSlot(lowered->stage, cbuf_offset).has_value();
    }
    const Shader::NvnBufferWindow window = NvnComputeBufferWindow();
    return window.active && cbuf_offset >= window.base &&
           (cbuf_offset - window.base) % StorageBufferStride == 0 &&
           (cbuf_offset - window.base) / StorageBufferStride < window.count;
}

u32 NvnEnvironment::ReadCbufValue(u32 cbuf_index, u32 cbuf_offset) {
    if (cbuf_index == ProgramBank) {
        const auto& c1 = lowered->c1;
        const size_t word = cbuf_offset / sizeof(u32);
        const u32 shift = (cbuf_offset % sizeof(u32)) * 8;
        const u32 low = word < c1.size() ? c1[word] : 0;
        if (shift == 0) {
            return low;
        }
        const u32 high = word + 1 < c1.size() ? c1[word + 1] : 0;
        return (low >> shift) | (high << (32 - shift));
    }
    bool handle_word = false;
    bool sampler_word = false;
    if (cbuf_index == HandleBank) {
        handle_word = cbuf_offset >= CombinedHandleBase && cbuf_offset < HandleBankEnd;
        sampler_word = cbuf_offset >= SeparateSamplerBase;
    } else if (cbuf_index >= FirstUniformBank) {
        handle_word = true;
    } else if (cbuf_index == DriverBank && lowered->control.has_compute_counts) {
        const auto& layout = lowered->control.compute;
        handle_word = cbuf_offset >= layout.texture_offset &&
                      cbuf_offset < layout.image_offset + layout.image_count * HandleStride;
        sampler_word = layout.HandleTables().IsSeparateSampler(cbuf_offset);
    }
    if (!handle_word) {
        return 0;
    }
    const u32 key = RecordHandle({cbuf_index, cbuf_offset});
    if (sampler_word) {
        return SeparateSamplerWord(key);
    }
    return key;
}

u32 NvnEnvironment::RecordHandle(NvnHandleRecord record) {
    const u64 word_key =
        (u64{record.storage_image} << 63) | (u64{record.bank} << 32) | record.offset;
    if (const auto it = record_index.find(word_key); it != record_index.end()) {
        return it->second;
    }
    if (records.size() >= UnknownHandleKey - 1) {
        key_overflow = true;
        return UnknownHandleKey;
    }
    records.push_back(record);
    reads.push_back(0);
    const u32 key = static_cast<u32>(records.size());
    record_index.emplace(word_key, key);
    return key;
}

const NvnHandleRecord* NvnEnvironment::RecordOf(u32 raw_handle) const noexcept {
    const u32 key = TextureIdOf(raw_handle);
    if (key == 0 || key > records.size()) {
        return nullptr;
    }
    return &records[key - 1];
}

NvnTextureInfo VisibleTextureInfo(const NvnTextureInfo& info, u8 reads) noexcept {
    NvnTextureInfo visible;
    if ((reads & TextureRead::Type) != 0 ||
        ((reads & TextureRead::IsRectangle) != 0 &&
         info.type == Shader::TextureType::Color2DRect) ||
        ((reads & TextureRead::IsBuffer) != 0 && info.type == Shader::TextureType::Buffer)) {
        visible.type = info.type;
    }
    if ((reads & TextureRead::Format) != 0) {
        visible.format = info.format;
    }
    visible.is_integer = (reads & TextureRead::Integer) != 0 && info.is_integer;
    return visible;
}

NvnTextureInfo NvnEnvironment::InfoOf(u32 raw_handle, u8 read) {
    if (options.texture_info) {
        if (const NvnHandleRecord* record = RecordOf(raw_handle)) {
            reads[static_cast<size_t>(record - records.data())] |= read;
            return options.texture_info(*record);
        }
    }
    return {};
}

Shader::TextureType NvnEnvironment::ReadTextureType(u32 raw_handle) {
    return InfoOf(raw_handle, TextureRead::Type).type;
}

bool NvnEnvironment::IsTextureType(u32 raw_handle, Shader::TextureType type) {
    const u8 read = type == Shader::TextureType::Color2DRect ? TextureRead::IsRectangle
                    : type == Shader::TextureType::Buffer    ? TextureRead::IsBuffer
                                                             : TextureRead::Type;
    return InfoOf(raw_handle, read).type == type;
}

Shader::TexturePixelFormat NvnEnvironment::ReadTexturePixelFormat(u32 raw_handle) {
    return InfoOf(raw_handle, TextureRead::Format).format;
}

bool NvnEnvironment::IsTexturePixelFormatInteger(u32 raw_handle) {
    return InfoOf(raw_handle, TextureRead::Integer).is_integer;
}

bool NvnEnvironment::IsStorageImageFormatInteger(u32 raw_handle) {
    const auto* record = RecordOf(raw_handle);
    if (!record) {
        return false;
    }
    return InfoOf(RecordHandle({record->bank, record->offset, true}), TextureRead::Integer)
        .is_integer;
}

u32 NvnEnvironment::ReadViewportTransformState() {
    return 1;
}

u32 NvnEnvironment::TextureBoundBuffer() const {
    return texture_bound != ~0U ? texture_bound : HandleBank;
}

u32 NvnEnvironment::SurfaceBoundBuffer() const {
    return lowered->surface_bound != ~0U ? lowered->surface_bound : TextureBoundBuffer();
}

u32 NvnEnvironment::LocalMemorySize() const {
    return local_memory_size;
}

u32 NvnEnvironment::SharedMemorySize() const {
    return shared_memory_size;
}

std::array<u32, 3> NvnEnvironment::WorkgroupSize() const {
    return workgroup_size;
}

bool NvnEnvironment::HasHLEMacroState() const {
    return stage == Shader::Stage::VertexB || stage == Shader::Stage::Task ||
           stage == Shader::Stage::Mesh;
}

std::optional<Shader::ReplaceConstant> NvnEnvironment::GetReplaceConstBuffer(u32 bank,
                                                                              u32 offset) {
    if (bank != DriverBank) {
        return std::nullopt;
    }
    if (stage == Shader::Stage::VertexB && offset == DriverBaseInstanceOffset) {
        return Shader::ReplaceConstant::BaseInstance;
    }
    if ((stage == Shader::Stage::Task || stage == Shader::Stage::Mesh) &&
        offset == DriverDrawIdOffset) {
        return Shader::ReplaceConstant::DrawID;
    }
    return std::nullopt;
}

Shader::NvnBufferWindow NvnEnvironment::NvnComputeBufferWindow() const {
    if (lowered->stage != ShaderStage::Compute || !lowered->control.has_compute_counts) {
        return {};
    }
    const ComputeDriverLayout& layout = lowered->control.compute;
    u32 begin = ~0U;
    u32 end = 0;
    const auto add = [&](u32 offset, u32 count) {
        if (count != 0) {
            begin = (std::min)(begin, offset);
            end = (std::max)(end, offset + count * StorageBufferStride);
        }
    };
    add(layout.uniform_offset, layout.uniform_count);
    add(layout.storage_offset, layout.storage_count);
    if (end == 0) {
        return {0, 0, true};
    }
    return {begin, (end - begin) / StorageBufferStride, true};
}

void NvnEnvironment::Dump(u64, u64) {}

Shader::IR::Program TranslateNvnStage(NvnShaderPools& pools, NvnEnvironment& env,
                                      const Shader::HostTranslateInfo& host_info) {
    const auto& lowered = env.Program();
    if (lowered.native.empty()) {
        throw Shader::RuntimeError("NVN program has no native Ampere instructions");
    }
    const auto lowering_options = MakeLoweringOptions(lowered.stage, lowered.tensor_lowering);
    const auto* const targets =
        lowered.branch_targets.empty() ? nullptr : &lowered.branch_targets;
    return Shader::Ampere::TranslateProgram(pools.inst, pools.block, pools.flow_block, env,
                                            lowered.native, lowering_options,
                                            lowered.uses_async_copy, targets, host_info);
}

Shader::Profile MakeReferenceProfile() {
    Shader::Profile profile{};
    profile.supported_spirv = 0x00010600;
    profile.unified_descriptor_binding = true;
    profile.support_descriptor_aliasing = false;
    profile.support_int8 = true;
    profile.support_uniform_and_storage_buffer_8bit = true;
    profile.support_storage_buffer_8bit = true;
    profile.support_int16 = true;
    profile.support_uniform_and_storage_buffer_16bit = true;
    profile.support_storage_buffer_16bit = true;
    profile.support_int64 = true;
    profile.support_float_controls = true;
    profile.support_separate_denorm_behavior = true;
    profile.support_separate_rounding_mode = true;
    profile.support_fp16_denorm_preserve = true;
    profile.support_fp32_denorm_preserve = true;
    profile.support_fp16_denorm_flush = true;
    profile.support_fp32_denorm_flush = true;
    profile.support_fp16_signed_zero_nan_preserve = true;
    profile.support_fp32_signed_zero_nan_preserve = true;
    profile.support_fp64_signed_zero_nan_preserve = true;
    profile.support_explicit_workgroup_layout = false;
    profile.support_shader_quad_control = false;
    profile.support_quad_shuffles = true;
    profile.support_vote = true;
    profile.support_shuffle_relative = true;
    profile.supported_subgroup_stages = 0x7F;
    profile.support_viewport_index_layer_non_geometry = true;
    profile.support_typeless_image_loads = true;
    profile.support_demote_to_helper_invocation = true;
    profile.support_int64_atomics = true;
    profile.support_shared_int64_atomics = true;
    profile.support_derivative_control = true;
    profile.support_native_ndc = true;
    profile.support_scaled_attributes = true;
    profile.support_multi_viewport = true;
    profile.support_geometry_streams = true;
    profile.max_subgroup_size = 32;
    profile.min_ssbo_alignment = 16;
    profile.max_user_clip_distances = 8;
    return profile;
}

Shader::HostTranslateInfo MakeReferenceHostInfo() {
    Shader::HostTranslateInfo info{};
    info.min_ssbo_alignment = 16;
    info.support_float64 = true;
    info.support_float16 = true;
    info.support_int64 = true;
    info.support_snorm_render_buffer = true;
    info.support_viewport_index_layer = true;
    info.support_geometry_shader_passthrough = false;
    info.support_conditional_barrier = true;
    info.skip_rescaling_pass = !Settings::values.resolution_info.active;
    info.ApplyDescriptorLimitPolicy();
    return info;
}

}
