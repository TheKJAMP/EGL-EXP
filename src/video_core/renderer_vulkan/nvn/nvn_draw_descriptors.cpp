// SPDX-FileCopyrightText: Copyright (c) 2026 seedds (nxnative)
// SPDX-FileCopyrightText: Copyright 2026 Vortex727 (FUKKO)
// SPDX-License-Identifier: GPL-3.0-or-later AND MIT


#include <algorithm>
#include <bit>
#include <cstring>
#include <mutex>
#include <set>
#include <tuple>
#include <unordered_map>

#include <fmt/format.h>

#include "common/boot_counter.h"
#include "common/frame_stats.h"
#include "common/logging.h"
#include "shader_recompiler/backend/spirv/emit_spirv.h"
#include "video_core/buffer_cache/raw_coverage.h"
#include "video_core/nvn/nvn_types.h"
#include "video_core/nvn/shader/nvn_handle_program.h"
#include "video_core/pathdiff.h"
#include "video_core/renderer_vulkan/nvn/nvn_command_stream.h"
#include "video_core/renderer_vulkan/nvn/nvn_draw.h"
#include "video_core/renderer_vulkan/nvn/nvn_draw_plan.h"
#include "video_core/renderer_vulkan/nvn/nvn_pipeline_state.h"
#include "video_core/renderer_vulkan/nvn/nvn_sampler_aniso.h"

namespace Vulkan::Nvn {

bool CanBindAsTypedPlaceholder(const Storage& s, Shader::TextureType type, bool is_image,
                               bool maintenance5) {
    if (is_image || s.type != VK_IMAGE_TYPE_2D || s.layers != 1 ||
        s.samples != VK_SAMPLE_COUNT_1_BIT || s.host.depth || s.host.stencil) {
        return false;
    }
    const bool row = type == Shader::TextureType::Color1D && maintenance5;
    const bool volume = type == Shader::TextureType::Color3D;
    const bool cube = type == Shader::TextureType::ColorCube ||
                      type == Shader::TextureType::ColorArrayCube;
    if (!row && !volume && !cube) {
        return false;
    }
    return row || volume || s.extent.width == s.extent.height;
}

namespace {

constexpr u64 MAX_UNIFORM_RANGE = 65536;
constexpr u64 ZERO_SIZE_RANGE_MAX = u64{8} << 20;

enum class TargetKind { Dim1D, Dim2D, Dim3D, Dim1DArray, Dim2DArray, Cube, CubeArray, Buffer, Rect };

Shader::TextureType TypeOfTarget(s32 target) {
    switch (static_cast<TexTarget>(target)) {
    case TexTarget::Dim1D:
        return Shader::TextureType::Color1D;
    case TexTarget::Dim3D:
        return Shader::TextureType::Color3D;
    case TexTarget::Dim1DArray:
        return Shader::TextureType::ColorArray1D;
    case TexTarget::Dim2DArray:
    case TexTarget::Dim2DMultisampleArray:
        return Shader::TextureType::ColorArray2D;
    case TexTarget::Rectangle:
        return Shader::TextureType::Color2DRect;
    case TexTarget::Cubemap:
        return Shader::TextureType::ColorCube;
    case TexTarget::CubemapArray:
        return Shader::TextureType::ColorArrayCube;
    case TexTarget::Buffer:
        return Shader::TextureType::Buffer;
    default:
        return Shader::TextureType::Color2D;
    }
}

Shader::TexturePixelFormat ShaderFormatOf(VideoCore::Surface::PixelFormat format) {
    using PF = VideoCore::Surface::PixelFormat;
    using SF = Shader::TexturePixelFormat;
    switch (format) {
    case PF::A8B8G8R8_SNORM:
        return SF::A8B8G8R8_SNORM;
    case PF::A8B8G8R8_SINT:
        return SF::A8B8G8R8_SINT;
    case PF::A8B8G8R8_UINT:
        return SF::A8B8G8R8_UINT;
    case PF::R5G6B5_UNORM:
        return SF::R5G6B5_UNORM;
    case PF::B5G6R5_UNORM:
        return SF::B5G6R5_UNORM;
    case PF::A2B10G10R10_UNORM:
        return SF::A2B10G10R10_UNORM;
    case PF::A2B10G10R10_UINT:
        return SF::A2B10G10R10_UINT;
    case PF::R8_UNORM:
        return SF::R8_UNORM;
    case PF::R8_SNORM:
        return SF::R8_SNORM;
    case PF::R8_SINT:
        return SF::R8_SINT;
    case PF::R8_UINT:
        return SF::R8_UINT;
    case PF::R16G16B16A16_FLOAT:
        return SF::R16G16B16A16_FLOAT;
    case PF::R16G16B16A16_UNORM:
        return SF::R16G16B16A16_UNORM;
    case PF::R16G16B16A16_SNORM:
        return SF::R16G16B16A16_SNORM;
    case PF::R16G16B16A16_SINT:
        return SF::R16G16B16A16_SINT;
    case PF::R16G16B16A16_UINT:
        return SF::R16G16B16A16_UINT;
    case PF::B10G11R11_FLOAT:
        return SF::B10G11R11_FLOAT;
    case PF::R32G32B32A32_UINT:
        return SF::R32G32B32A32_UINT;
    case PF::R32G32B32A32_FLOAT:
        return SF::R32G32B32A32_FLOAT;
    case PF::R32G32B32A32_SINT:
        return SF::R32G32B32A32_SINT;
    case PF::R32G32_FLOAT:
        return SF::R32G32_FLOAT;
    case PF::R32G32_SINT:
        return SF::R32G32_SINT;
    case PF::B8G8R8A8_UNORM:
        return SF::B8G8R8A8_UNORM;
    default:
        return SF::A8B8G8R8_UNORM;
    }
}

u32 PackSwizzle(const std::array<VkComponentSwizzle, 4>& s) {
    return static_cast<u32>(s[0]) | static_cast<u32>(s[1]) << 4 | static_cast<u32>(s[2]) << 8 |
           static_cast<u32>(s[3]) << 12;
}

VkComponentSwizzle FromNvn(u32 value) {
    switch (value) {
    case 0:
        return VK_COMPONENT_SWIZZLE_ZERO;
    case 1:
        return VK_COMPONENT_SWIZZLE_ONE;
    case 2:
        return VK_COMPONENT_SWIZZLE_R;
    case 3:
        return VK_COMPONENT_SWIZZLE_G;
    case 4:
        return VK_COMPONENT_SWIZZLE_B;
    default:
        return VK_COMPONENT_SWIZZLE_A;
    }
}

VkComponentSwizzle Compose(VkComponentSwizzle outer, const std::array<VkComponentSwizzle, 4>& inner) {
    switch (outer) {
    case VK_COMPONENT_SWIZZLE_R:
        return inner[0];
    case VK_COMPONENT_SWIZZLE_G:
        return inner[1];
    case VK_COMPONENT_SWIZZLE_B:
        return inner[2];
    case VK_COMPONENT_SWIZZLE_A:
        return inner[3];
    default:
        return outer;
    }
}

std::array<VkComponentSwizzle, 4> TextureSwizzle(const Texture& texture) {
    std::array<VkComponentSwizzle, 4> result{VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_G,
                                             VK_COMPONENT_SWIZZLE_B, VK_COMPONENT_SWIZZLE_A};
    const VC::TextureDesc& d = texture.desc;
    if (d.set_swizzle) {
        for (u32 c = 0; c < 4; ++c) {
            result[c] = FromNvn((d.swizzle >> (3 * c)) & 7);
        }
    }
    if (d.view.set_swizzle) {
        const auto inner = result;
        for (u32 c = 0; c < 4; ++c) {
            result[c] = Compose(FromNvn(d.view.swizzle[c]), inner);
        }
    }
    return result;
}

VkImageViewType DummyViewType(Shader::TextureType type) {
    switch (type) {
    case Shader::TextureType::Color1D:
        return VK_IMAGE_VIEW_TYPE_1D;
    case Shader::TextureType::ColorArray1D:
        return VK_IMAGE_VIEW_TYPE_1D_ARRAY;
    case Shader::TextureType::Color3D:
        return VK_IMAGE_VIEW_TYPE_3D;
    case Shader::TextureType::ColorCube:
        return VK_IMAGE_VIEW_TYPE_CUBE;
    case Shader::TextureType::ColorArrayCube:
        return VK_IMAGE_VIEW_TYPE_CUBE_ARRAY;
    case Shader::TextureType::ColorArray2D:
        return VK_IMAGE_VIEW_TYPE_2D_ARRAY;
    default:
        return VK_IMAGE_VIEW_TYPE_2D;
    }
}

bool IsTextureBuffer(const Texture& texture) {
    const s32 target = texture.desc.view.set_target ? texture.desc.view.target : texture.desc.target;
    return target == static_cast<s32>(TexTarget::Buffer) &&
           texture.host.format != VK_FORMAT_UNDEFINED;
}

bool SamplesStencil(const Texture& texture) {
    if (!texture.storage || !texture.storage->host.depth || !texture.storage->host.stencil) {
        return false;
    }
    constexpr u8 STENCIL_MODE = static_cast<u8>(VC::NVNtextureDepthStencilMode::STENCIL);
    return texture.desc.stencil ||
           (texture.desc.view.set_dsmode && texture.desc.view.dsmode == STENCIL_MODE);
}

TextureInfo InfoOfTexture(const Texture& texture) {
    const s32 target = texture.desc.view.set_target ? texture.desc.view.target : texture.desc.target;
    TextureInfo info;
    info.type = TypeOfTarget(target);
    info.format = ShaderFormatOf(texture.host.pixel_format);
    info.is_integer = VideoCore::Surface::IsPixelFormatInteger(texture.host.pixel_format) ||
                      SamplesStencil(texture);
    return info;
}

}

const DrawContext::TextureSlot& DrawContext::LookupTexture(u32 id) const {
    static const TextureSlot none;
    if (!submission || id == 0 || id >= submission->texture_pool_snapshot.size()) {
        return none;
    }
    const u64 serial = submission->texture_pool_snapshot[id];
    if (serial == 0) {
        return none;
    }
    TextureSlot& slot = texture_slots[id % texture_slots.size()];
    if (slot.id == id && slot.serial == serial && slot.texture && slot.texture->live) {
        return slot;
    }
    const auto it = impl.textures.find(serial);
    if (it == impl.textures.end()) {
        return none;
    }
    const Texture& texture = *it->second;
    const bool valid = texture.storage || IsTextureBuffer(texture);
    slot = {id, valid ? InfoOfTexture(texture) : TextureInfo{}, serial, it->second};
    return slot;
}

const std::shared_ptr<Texture>& DrawContext::TextureOfId(u32 id) const {
    return LookupTexture(id).texture;
}

u64 DrawContext::SamplerSerialOfId(u32 id) const {
    if (!submission || id >= submission->sampler_pool_snapshot.size()) {
        return 0;
    }
    return submission->sampler_pool_snapshot[id];
}

VkSampler DrawContext::SamplerOf(u32 id, u64 serial, bool boosted) {
    SamplerSlot& slot = sampler_slots[id % sampler_slots.size()];
    if (slot.id != id || slot.serial != serial || slot.epoch != resources.samplers_epoch) {
        slot = {id, serial, resources.samplers_epoch, VK_NULL_HANDLE, VK_NULL_HANDLE};
    }
    VkSampler& cached = boosted ? slot.boosted : slot.plain;
    if (cached != VK_NULL_HANDLE) {
        return cached;
    }
    const VkSampler sampler = resources.GetSampler(serial, boosted);
    if (sampler != *resources.fallback_sampler) {
        cached = sampler;
    }
    return sampler;
}

std::optional<u32> DrawContext::ReadHandleWord(u32 stage, const VC::HandleRef& ref,
                                               VC::HandleWordKind kind) const {
    if (stage >= BIND_STAGES) {
        return std::nullopt;
    }
    const StageBindings& bindings = stages[stage];
    switch (ref.source) {
    case VC::HandleSource::Combined:
        if (ref.slot < bindings.combined.size()) {
            return static_cast<u32>(bindings.combined[ref.slot]);
        }
        return std::nullopt;
    case VC::HandleSource::SeparateTexture:
        if (ref.slot < bindings.separate_texture.size()) {
            return static_cast<u32>(bindings.separate_texture[ref.slot]);
        }
        return std::nullopt;
    case VC::HandleSource::SeparateSampler:
        if (ref.slot < bindings.separate_sampler.size()) {
            return static_cast<u32>(bindings.separate_sampler[ref.slot]);
        }
        return std::nullopt;
    case VC::HandleSource::Image:
        if (ref.slot < bindings.image.size()) {
            return static_cast<u32>(bindings.image[ref.slot]);
        }
        return std::nullopt;
    case VC::HandleSource::UniformBuffer: {
        const std::optional<u32> word = ReadUniformWord(stage, ref.slot, ref.byte_offset);
        if (!word) {
            return std::nullopt;
        }
        return static_cast<u32>(
            VC::RebaseHandleWord(*word, kind, texture_pool_base, sampler_pool_base));
    }
    case VC::HandleSource::None:
        return 0u;
    case VC::HandleSource::ComputeTexture:
        if (ref.slot < stages[STAGE_COMPUTE].combined.size()) {
            return static_cast<u32>(stages[STAGE_COMPUTE].combined[ref.slot]);
        }
        return std::nullopt;
    case VC::HandleSource::ComputeImage:
        if (ref.slot < stages[STAGE_COMPUTE].image.size()) {
            return static_cast<u32>(stages[STAGE_COMPUTE].image[ref.slot]);
        }
        return std::nullopt;
    default:
        return std::nullopt;
    }
}

std::optional<u32> DrawContext::ReadUniformHandlePair(u32 stage, const VC::HandleRef& first,
                                                      const VC::HandleRef& second,
                                                      VC::HandleWordKind kind) const {
    const std::optional<u32> a = ReadUniformWord(stage, first.slot, first.byte_offset);
    const std::optional<u32> b = ReadUniformWord(stage, second.slot, second.byte_offset);
    if (!a && !b) {
        return std::nullopt;
    }
    return static_cast<u32>(VC::RebaseHandleWord(a.value_or(0) | b.value_or(0), kind,
                                                 texture_pool_base, sampler_pool_base));
}

BufferBinding DrawContext::ResolveStorageBinding(const VC::DescriptorBinding& binding,
                                                 u32 element) const {
    const u32 stage = static_cast<u32>(binding.stage);
    const u32 slot = binding.slot + element;
    switch (binding.storage_source) {
    case VC::StorageSource::DriverTable:
        if (stage < BIND_STAGES && slot < stages[stage].storage.size()) {
            return stages[stage].storage[slot];
        }
        break;
    case VC::StorageSource::ComputeStorageEntry:
        if (slot < stages[STAGE_COMPUTE].storage.size()) {
            return stages[STAGE_COMPUTE].storage[slot];
        }
        break;
    case VC::StorageSource::ComputeUniformEntry:
        if (slot < stages[STAGE_COMPUTE].uniform.size()) {
            return stages[STAGE_COMPUTE].uniform[slot];
        }
        break;
    case VC::StorageSource::UniformBufferWord: {
        const u32 offset = binding.storage_offset + element * VC::StorageBufferStride;
        if (stage < BIND_STAGES && binding.slot < stages[stage].uniform.size() &&
            binding.slot < uniform_cache[stage].size()) {
            const auto& range = stages[stage].uniform[binding.slot];
            const u64 address = range.address + offset;
            std::array<u32, 3> words;
            if (range.address && offset + sizeof(words) <= range.size &&
                !InlineUpdatePending(address, sizeof(words))) {
                if (usnap.Active()) {
                    const auto index = uniform_cache[stage][binding.slot].snapshot_index;
                    if (const auto* bytes = usnap.CachedBytes(index, address, sizeof(words))) {
                        std::memcpy(words.data(), bytes, sizeof(words));
                        return {u64{words[0]} | u64{words[1]} << 32, words[2]};
                    }
                    if (ReadSnapshotBytes(address, words.data(), sizeof(words))) {
                        return {u64{words[0]} | u64{words[1]} << 32, words[2]};
                    }
                } else if (const auto& cached = uniform_cache[stage][binding.slot];
                           cached.address == range.address && cached.binding_size == range.size &&
                           cached.ref.pool && offset + sizeof(words) <= cached.ref.range &&
                           cached.pool_gen == impl.pool_generation.load(std::memory_order_acquire) &&
                           cached.mapping_gen == impl.mkw_mapping_generation) {
                    const Pool& pool = *cached.ref.pool;
                    const u64 at = cached.ref.pool_offset + offset;
                    if (!pool.pending.load(std::memory_order_acquire) && pool.host &&
                        at + sizeof(words) <= pool.size) {
                        std::memcpy(words.data(), pool.host + at, sizeof(words));
                        if (host && impl.pending_inline) {
                            impl.ApplyPendingInlineWrites(address, reinterpret_cast<u8*>(words.data()),
                                                          sizeof(words), host->HostFlight().seq);
                        }
                        return {u64{words[0]} | u64{words[1]} << 32, words[2]};
                    }
                }
            }
        }
        const auto lo = ReadUniformWord(stage, binding.slot, offset);
        const auto hi = ReadUniformWord(stage, binding.slot, offset + 4);
        const auto size = ReadUniformWord(stage, binding.slot, offset + 8);
        if (lo && hi && size) {
            return {static_cast<u64>(*lo) | static_cast<u64>(*hi) << 32, *size};
        }
        break;
    }
    default:
        break;
    }
    return {};
}

std::optional<u32> DrawContext::ReadBindingHandleWord(const VC::DescriptorLayout& layout,
                                                      const VC::DescriptorBinding& binding,
                                                      const VC::HandleRef& ref,
                                                      VC::HandleWordKind kind,
                                                      u32 element) const {
    const u32 stage = static_cast<u32>(binding.stage);
    if (ref.source != VC::HandleSource::Program) {
        return ReadHandleWord(stage, ref, kind);
    }
    VC::GuestMemory* const memory = impl.guest.load(std::memory_order_acquire);
    const auto word = VC::EvaluateHandleProgram(
        binding.handle_program, impl.device.GetStorageBufferAlignment(),
        [&](u32 bank, u32 offset) -> u32 {
            if (bank == VC::DriverBank && stage < VC::ShaderStageCount && stage < BIND_STAGES) {
                return VC::ReadStorageTableWord(binding.stage, stages[stage].storage, offset);
            }
            if (bank >= VC::FirstUniformBank) {
                return ReadUniformWord(stage, bank - VC::FirstUniformBank, offset).value_or(0);
            }
            return 0;
        },
        [&](u32 index) -> VC::HandleProgramBuffer {
            return handle_storage_memo.Get(
                &layout, stage, index, [&]() -> VC::HandleProgramBuffer {
                    for (const VC::DescriptorBinding& storage : layout.bindings) {
                        if (storage.role == VC::DescriptorRole::StorageBuffer &&
                            storage.stage == binding.stage && storage.storage_index == index) {
                            const BufferBinding resolved = ResolveStorageBinding(storage, 0);
                            return {resolved.address, resolved.size};
                        }
                    }
                    return {};
                });
        },
        [&](u64 address) -> std::optional<u32> {
            u32 value = 0;
            if (memory == nullptr) {
                return std::nullopt;
            }
            if ((address & 0xFFFu) <= 0xFFCu) {
                if (const u8* const bytes = memory->Pointer(address)) {
                    std::memcpy(&value, bytes, sizeof(value));
                    return value;
                }
            }
            if (!memory->Read(address, &value, sizeof(value))) {
                return std::nullopt;
            }
            return value;
        },
        element);
    if (!word) {
        return std::nullopt;
    }
    return static_cast<u32>(
        VC::RebaseHandleWord(*word, kind, texture_pool_base, sampler_pool_base));
}

namespace {

constexpr u64 FROZEN_UNIFORM_BYTES = 65536;
constexpr u64 FROZEN_CHUNK = 4096;

class FrozenOracle final : public TextureOracle {
public:
    struct Uniform {
        std::vector<u8> bytes;
        std::vector<u8> readable;
        std::vector<std::pair<u64, u64>> inline_written;

        [[nodiscard]] bool WordReadable(u64 offset) const noexcept {
            for (u64 byte = offset; byte < offset + sizeof(u32); ++byte) {
                if (readable[byte / FROZEN_CHUNK] != 0) {
                    continue;
                }
                bool covered = false;
                for (const auto& [lo, hi] : inline_written) {
                    if (lo <= byte && byte < hi) {
                        covered = true;
                        break;
                    }
                }
                if (!covered) {
                    return false;
                }
            }
            return true;
        }
    };
    struct Stage {
        std::array<u32, 64> combined{};
        std::array<u32, 128> separate_texture{};
        std::array<u32, 32> image{};
        std::vector<Uniform> uniform;
    };

    [[nodiscard]] TextureInfo Query(u32 stage, const VC::NvnHandleRecord& record) const override {
        const auto want = record.storage_image ? VC::HandleWant::Image : VC::HandleWant::Texture;
        VC::HandleClassification classified = VC::ClassifyHandleWord(
            record.bank, record.offset, want, compute ? &*compute : nullptr);
        if (classified.source == VC::HandleSource::Unsupported && compute && !record.storage_image) {
            classified = VC::ClassifyHandleWord(record.bank, record.offset, VC::HandleWant::Image,
                                                &*compute);
        }
        if (classified.source == VC::HandleSource::Unsupported) {
            return {};
        }
        const std::optional<u32> word = ReadWord(stage, classified.source, classified.slot,
                                                 record.offset);
        if (!word) {
            return {};
        }
        const auto it = textures.find(VC::TextureIdOf(*word));
        return it == textures.end() ? TextureInfo{} : it->second;
    }

    std::array<Stage, BIND_STAGES> stages;
    u32 texture_pool_base{};
    u32 sampler_pool_base{};
    std::optional<VC::ComputeHandleTables> compute;
    std::unordered_map<u32, TextureInfo> textures;

private:
    [[nodiscard]] std::optional<u32> ReadWord(u32 stage, VC::HandleSource source, u32 slot,
                                              u32 offset) const {
        if (stage >= BIND_STAGES) {
            return std::nullopt;
        }
        const Stage& bound = stages[stage];
        switch (source) {
        case VC::HandleSource::Combined:
            return slot < bound.combined.size() ? std::optional<u32>{bound.combined[slot]}
                                                : std::nullopt;
        case VC::HandleSource::SeparateTexture:
            return slot < bound.separate_texture.size()
                       ? std::optional<u32>{bound.separate_texture[slot]}
                       : std::nullopt;
        case VC::HandleSource::SeparateSampler:
            return 0u;
        case VC::HandleSource::Image:
            return slot < bound.image.size() ? std::optional<u32>{bound.image[slot]}
                                             : std::nullopt;
        case VC::HandleSource::UniformBuffer: {
            if (bound.uniform.empty()) {
                throw UncapturedTextureQuery{};
            }
            if (slot >= bound.uniform.size()) {
                return std::nullopt;
            }
            const Uniform& uniform = bound.uniform[slot];
            if (u64{offset} + sizeof(u32) > uniform.bytes.size()) {
                return std::nullopt;
            }
            if (!uniform.WordReadable(offset)) {
                return std::nullopt;
            }
            u32 value;
            std::memcpy(&value, uniform.bytes.data() + offset, sizeof(value));
            return static_cast<u32>(VC::RebaseHandleWord(value, VC::HandleWordKind::Texture,
                                                         texture_pool_base, sampler_pool_base));
        }
        case VC::HandleSource::None:
            return 0u;
        case VC::HandleSource::ComputeTexture:
            return slot < stages[STAGE_COMPUTE].combined.size()
                       ? std::optional<u32>{stages[STAGE_COMPUTE].combined[slot]}
                       : std::nullopt;
        case VC::HandleSource::ComputeImage:
            return slot < stages[STAGE_COMPUTE].image.size()
                       ? std::optional<u32>{stages[STAGE_COMPUTE].image[slot]}
                       : std::nullopt;
        default:
            return std::nullopt;
        }
    }
};

}

std::unique_ptr<TextureOracle> DrawContext::FreezeOracle(
    u32 stage_mask, const VC::ComputeHandleTables* compute, TextureSource source) const {
    auto frozen = std::make_unique<FrozenOracle>();
    frozen->texture_pool_base = texture_pool_base;
    frozen->sampler_pool_base = sampler_pool_base;
    if (compute != nullptr) {
        frozen->compute = *compute;
    }
    VC::GuestMemory* memory = impl.guest.load(std::memory_order_acquire);
    const auto note_word = [&](u32 word) {
        const u32 id = VC::TextureIdOf(word);
        if (id == 0 || frozen->textures.contains(id)) {
            return;
        }
        const TextureSlot& slot = LookupTexture(id);
        if (slot.texture && (slot.texture->storage || IsTextureBuffer(*slot.texture))) {
            frozen->textures.emplace(id, slot.info);
        }
    };
    for (u32 stage = 0; stage < BIND_STAGES; ++stage) {
        if ((stage_mask & (1u << stage)) == 0) {
            continue;
        }
        const StageBindings& bound = stages[stage];
        FrozenOracle::Stage& out = frozen->stages[stage];
        for (size_t i = 0; i < out.combined.size(); ++i) {
            out.combined[i] = static_cast<u32>(bound.combined[i]);
            note_word(out.combined[i]);
        }
        for (size_t i = 0; i < out.separate_texture.size(); ++i) {
            out.separate_texture[i] = static_cast<u32>(bound.separate_texture[i]);
            note_word(out.separate_texture[i]);
        }
        for (size_t i = 0; i < out.image.size(); ++i) {
            out.image[i] = static_cast<u32>(bound.image[i]);
            note_word(out.image[i]);
        }
        if (source == TextureSource::BindingsOnly) {
            continue;
        }
        out.uniform.resize(bound.uniform.size());
        for (size_t slot = 0; slot < out.uniform.size(); ++slot) {
            const BufferBinding& binding = bound.uniform[slot];
            FrozenOracle::Uniform& uniform = out.uniform[slot];
            const u64 size = (std::min)(binding.size, FROZEN_UNIFORM_BYTES);
            if (binding.address == 0 || size < sizeof(u32) || memory == nullptr) {
                continue;
            }
            uniform.bytes.resize(size);
            uniform.readable.assign((size + FROZEN_CHUNK - 1) / FROZEN_CHUNK, 0);
            uniform.inline_written.clear();
            bool all_readable = false;
            if (ReadSnapshotBytes(binding.address, uniform.bytes.data(), size)) {
                std::fill(uniform.readable.begin(), uniform.readable.end(), u8{1});
                all_readable = true;
            } else {
                if (memory->Read(binding.address, uniform.bytes.data(), size)) {
                    std::fill(uniform.readable.begin(), uniform.readable.end(), u8{1});
                    all_readable = true;
                } else {
                    for (u64 chunk = 0; chunk < uniform.readable.size(); ++chunk) {
                        const u64 begin = chunk * FROZEN_CHUNK;
                        const u64 length = (std::min)(FROZEN_CHUNK, size - begin);
                        uniform.readable[chunk] =
                            memory->Read(binding.address + begin, uniform.bytes.data() + begin,
                                         length)
                                ? 1
                                : 0;
                        if (uniform.readable[chunk] != 0) {
                            continue;
                        }
                        constexpr u64 GUEST_PAGE = 4096;
                        const u64 split =
                            (((binding.address + begin) | (GUEST_PAGE - 1)) + 1) - binding.address;
                        if (split >= begin + length) {
                            continue;
                        }
                        for (const auto& [lo, hi] :
                             {std::pair{begin, split}, std::pair{split, begin + length}}) {
                            if (memory->Read(binding.address + lo, uniform.bytes.data() + lo,
                                             hi - lo)) {
                                uniform.inline_written.emplace_back(lo, hi);
                            }
                        }
                    }
                }
                if (host != nullptr) {
                    impl.ApplyPendingInlineWrites(
                        binding.address, uniform.bytes.data(), size, host->HostFlight().seq,
                        all_readable ? nullptr : &uniform.inline_written);
                }
            }
            for (const InlineUpdate& update : inline_updates) {
                const u64 lo = (std::max)(update.address, binding.address);
                const u64 hi = (std::min)(update.address + update.size, binding.address + size);
                if (lo < hi) {
                    std::memcpy(uniform.bytes.data() + (lo - binding.address),
                                update.data + (lo - update.address), hi - lo);
                    if (!all_readable) {
                        uniform.inline_written.emplace_back(lo - binding.address,
                                                            hi - binding.address);
                    }
                }
            }
            for (u64 at = 0; at + sizeof(u32) <= size; at += sizeof(u32)) {
                u32 word;
                std::memcpy(&word, uniform.bytes.data() + at, sizeof(word));
                note_word(static_cast<u32>(VC::RebaseHandleWord(
                    word, VC::HandleWordKind::Texture, texture_pool_base, sampler_pool_base)));
            }
        }
    }
    return frozen;
}

bool DrawContext::MatchesTextures(const GraphicsPipeline& candidate,
                                  const TextureOracle& oracle) const {
    if (!candidate.queries_combined_only) {
        return candidate.QueriesMatch(oracle);
    }
    static_assert(STAGE_COUNT <= BIND_STAGES);
    static_assert(VC::CombinedHandleSlots <= std::tuple_size_v<decltype(StageBindings::combined)>);
    for (const auto& query : candidate.queries) {
        const u32 slot = (query.record.offset - VC::CombinedHandleBase) / VC::HandleStride;
        const u32 word = static_cast<u32>(stages[query.stage].combined[slot]);
        if (!query.Matches(LookupTexture(VC::TextureIdOf(word)).info)) {
            return false;
        }
    }
    return true;
}

TextureInfo DrawContext::QueryTexture(u32 stage, const VC::NvnHandleRecord& record,
                                      const VC::ComputeHandleTables* compute) const {
    const auto want = record.storage_image ? VC::HandleWant::Image : VC::HandleWant::Texture;
    VC::HandleClassification classified =
        VC::ClassifyHandleWord(record.bank, record.offset, want, compute);
    if (classified.source == VC::HandleSource::Unsupported && compute && !record.storage_image) {
        classified = VC::ClassifyHandleWord(record.bank, record.offset, VC::HandleWant::Image,
                                            compute);
    }
    if (classified.source == VC::HandleSource::Unsupported) {
        return {};
    }
    const VC::HandleRef ref{classified.source, classified.slot, record.bank, record.offset};
    const std::optional<u32> word = ReadHandleWord(stage, ref);
    if (!word) {
        return {};
    }
    return LookupTexture(VC::TextureIdOf(*word)).info;
}


namespace {

void WriteStorageTable(u32 stage, const StageBindings& bindings, u8* out) {
    if (stage < VC::ShaderStageCount) {
        const u32 base = VC::StorageBufferBase(static_cast<VC::ShaderStage>(stage));
        for (u32 slot = 0; slot < VC::StorageBufferSlots; ++slot) {
            const BufferBinding& binding = bindings.storage[slot];
            u8* entry = out + base + slot * VC::StorageBufferStride;
            if (base + (slot + 1) * VC::StorageBufferStride > DRIVER_BANK_SIZE) {
                break;
            }
            const auto words = VC::StorageTableEntry(binding.address, binding.size);
            static_assert(sizeof(words) == VC::StorageBufferStride);
            std::memcpy(entry, words.data(), sizeof(words));
        }
    }
}

void FillDriverBank(u32 stage, const StageBindings& bindings, std::span<const u8> push_constants,
                    const std::array<u32, 3>& mesh_dims, u32 mesh_first, u32 texture_pool_base,
                    u32 sampler_pool_base, u8* out) {
    std::memset(out, 0, DRIVER_BANK_SIZE);
    WriteStorageTable(stage, bindings, out);
    std::memcpy(out + 0x10, push_constants.data(),
                (std::min<size_t>)(push_constants.size(), 0x100));
    const float largest_point_size = 2047.0f;
    std::memcpy(out + 0x610, &largest_point_size, sizeof(largest_point_size));
    std::memcpy(out + VC::DriverMeshDimsOffset, mesh_dims.data(), sizeof(mesh_dims));
    std::memcpy(out + VC::DriverMeshFirstOffset, &mesh_first, sizeof(mesh_first));
    std::memcpy(out + Shader::BINDLESS_DRIVER_TEXTURE_BASE, &texture_pool_base,
                sizeof(texture_pool_base));
    std::memcpy(out + Shader::BINDLESS_DRIVER_SAMPLER_BASE, &sampler_pool_base,
                sizeof(sampler_pool_base));
}

void FillHandleBank(const StageBindings& bindings, u8* out) {
    static_assert(VC::HandleStride == sizeof(u64));
    static_assert(VC::CombinedHandleEnd == VC::SeparateTextureBase);
    static_assert(VC::ImageHandleBase >= VC::CombinedHandleBase &&
                  VC::ImageHandleEnd <= VC::CombinedHandleEnd);
    std::memset(out, 0, VC::CombinedHandleBase);
    const auto put = [&](u32 offset, u64 value) {
        const u64 word = static_cast<u32>(value);
        std::memcpy(out + offset, &word, sizeof(word));
    };
    for (u32 slot = 0; slot < VC::CombinedHandleSlots; ++slot) {
        const u32 offset = VC::CombinedHandleBase + slot * VC::HandleStride;
        u64 value = bindings.combined[slot];
        if (offset >= VC::ImageHandleBase && offset < VC::ImageHandleEnd) {
            const u64 image = bindings.image[(offset - VC::ImageHandleBase) / VC::HandleStride];
            if (image != 0) {
                value = image;
            }
        }
        put(offset, value);
    }
    for (u32 slot = 0; slot < VC::SeparateTextureSlots; ++slot) {
        put(VC::SeparateTextureBase + slot * VC::HandleStride, bindings.separate_texture[slot]);
    }
    for (u32 slot = 0; slot < VC::SeparateSamplerSlots; ++slot) {
        put(VC::SeparateSamplerBase + slot * VC::HandleStride, bindings.separate_sampler[slot]);
    }
}

}

void DrawContext::NoteFallback(bool graphics, DescReason reason, const std::string& detail) {
    if (Debug::Tracing()) {
        dbg_notes += fmt::format("{}[{}] ", static_cast<u32>(reason), detail);
    }
    const u32 bind = graphics ? 0 : 1;
    const u32 index = static_cast<u32>(reason);
    counters.fallbacks[bind][index].fetch_add(1, std::memory_order_relaxed);
    const u32 bit = 1u << index;
    if ((fallback_logged[bind] & bit) == 0) {
        fallback_logged[bind] |= bit;
        if (DescReasonIsFallback(reason)) {
            LOG_WARNING(Render_Vulkan, "[nvn] descriptor fallback ({}): {}; a dummy is bound",
                        graphics ? "graphics" : "compute", DescReasonName(reason));
        } else {
            LOG_INFO(Render_Vulkan, "[nvn] descriptor ({}): {}", graphics ? "graphics" : "compute",
                     DescReasonName(reason));
        }
    }
}

void DrawContext::LogUnboundStorage(bool graphics, const PipelineBase& pipe,
                                    const VC::DescriptorBinding& binding, u32 slot,
                                    const BufferBinding& resolved) {
    const u32 stage = static_cast<u32>(binding.stage);
    u64 hash = 0;
    if (stage < VC::ShaderStageCount) {
        if (const auto it = resources.program_hashes.find(stages[stage].program_serial);
            it != resources.program_hashes.end()) {
            hash = it->second[stage];
        }
    }
    const u32 source = static_cast<u32>(binding.storage_source);
    if (!unbound_logged.emplace(hash, stage, source, slot).second) {
        return;
    }
    const StageBindings& bound = stages[stage < BIND_STAGES ? stage : 0];
    std::string storage_slots;
    std::string uniform_slots;
    for (u32 i = 0; i < bound.storage.size(); ++i) {
        if (bound.storage[i].address != 0) {
            storage_slots += fmt::format("{}:{:#x} ", i, bound.storage[i].size);
        }
    }
    for (u32 i = 0; i < bound.uniform.size(); ++i) {
        if (bound.uniform[i].address != 0) {
            uniform_slots += fmt::format("{}:{:#x} ", i, bound.uniform[i].size);
        }
    }
    const VC::ComputeDriverLayout& compute = pipe.compute_layout;
    LOG_INFO(Render_Vulkan,
             "[nvn] storage buffer without a range ({}): program {:016x} stage {} source {} slot {} "
             "(binding {}, {}, entry {:#x}/{:#x}); bound storage slots [{}] uniform slots [{}]; "
             "compute layout uniform {}@{:#x} storage {}@{:#x}",
             graphics ? "graphics" : "compute", hash, stage, source, slot, binding.binding,
             binding.is_written ? "written" : "read", resolved.address, resolved.size,
             storage_slots, uniform_slots, compute.uniform_count, compute.uniform_offset,
             compute.storage_count, compute.storage_offset);
}

const DescriptorView& DrawContext::ViewOf(Texture& texture, const Storage& s,
                                           Shader::TextureType type, bool is_image) {
    const u32 kind = static_cast<u32>(type) << 1 | (is_image ? 1u : 0u);
    DescriptorView& slot = texture.descriptor;
    if (slot.storage == &s && slot.kind == kind && slot.storage_format == s.host.format) {
        return slot;
    }
    const u32 level_base = texture.desc.view.set_levels ? texture.desc.view.base_level : 0;
    ViewKey key{};
    key.format = s.host.bc_standin ? StandinViewFormat(texture.host, s.host) : texture.host.format;
    key.aspect = s.aspect;
    if (s.host.depth && s.host.stencil) {
        key.aspect = SamplesStencil(texture) ? VK_IMAGE_ASPECT_STENCIL_BIT : VK_IMAGE_ASPECT_DEPTH_BIT;
    }
    key.base_level = (std::min)(level_base, s.levels - 1);
    key.levels = texture.desc.view.set_levels && texture.desc.view.nlevels != 0
                     ? (std::max<u32>)(1u, (std::min<u32>)(texture.desc.view.nlevels,
                                                           s.levels - key.base_level))
                     : s.levels - key.base_level;
    const u32 layer_base = texture.desc.view.set_layers ? texture.desc.view.min_layer : 0;
    const bool slices = s.type == VK_IMAGE_TYPE_3D && !is_image &&
                        (s.create_flags & VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT) != 0;
    const u32 total_layers =
        s.type == VK_IMAGE_TYPE_3D ? (std::max)(s.extent.depth >> key.base_level, 1u) : s.layers;
    const auto view_target = static_cast<TexTarget>(
        texture.desc.view.set_target ? s32{texture.desc.view.target} : texture.desc.target);
    key.base_layer = (std::min)(layer_base, total_layers - 1);
    const u32 layer_count =
        ViewLayerCount(view_target, texture.desc.view.set_layers != 0, texture.desc.view.nlayers,
                       key.base_layer, total_layers);
    key.swizzle = is_image ? 0
                           : PackSwizzle(ComposeStandinSwizzle(TextureSwizzle(texture),
                                                               BcStandinOf(s.host)));
    bool compatible = true;
    switch (type) {
    case Shader::TextureType::Color1D:
        key.type = VK_IMAGE_VIEW_TYPE_1D;
        key.layers = 1;
        compatible = s.type == VK_IMAGE_TYPE_1D;
        break;
    case Shader::TextureType::ColorArray1D:
        key.type = VK_IMAGE_VIEW_TYPE_1D_ARRAY;
        key.layers = layer_count;
        compatible = s.type == VK_IMAGE_TYPE_1D;
        break;
    case Shader::TextureType::Color3D:
        key.type = VK_IMAGE_VIEW_TYPE_3D;
        key.layers = 1;
        key.base_layer = 0;
        compatible = s.type == VK_IMAGE_TYPE_3D;
        break;
    case Shader::TextureType::ColorCube:
        key.type = VK_IMAGE_VIEW_TYPE_CUBE;
        key.layers = 6;
        compatible = s.type == VK_IMAGE_TYPE_2D && layer_count >= 6 &&
                     (s.create_flags & VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT) != 0;
        break;
    case Shader::TextureType::ColorArrayCube:
        key.type = VK_IMAGE_VIEW_TYPE_CUBE_ARRAY;
        key.layers = layer_count / 6 * 6;
        compatible = s.type == VK_IMAGE_TYPE_2D && layer_count >= 6 &&
                     (s.create_flags & VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT) != 0;
        break;
    case Shader::TextureType::ColorArray2D:
        key.type = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
        key.layers = layer_count;
        compatible = s.type == VK_IMAGE_TYPE_2D || slices;
        break;
    case Shader::TextureType::Buffer:
        compatible = false;
        break;
    default:
        key.type = VK_IMAGE_VIEW_TYPE_2D;
        key.layers = 1;
        compatible = s.type == VK_IMAGE_TYPE_2D || slices;
        break;
    }
    if (slices && key.type != VK_IMAGE_VIEW_TYPE_3D) {
        key.levels = 1;
    }
    if (is_image) {
        const bool own_format = texture.host.storage;
        if (!own_format && texture.host.storage_view != VK_FORMAT_UNDEFINED) {
            key.format = texture.host.storage_view;
        }
        if (((s.usage & VK_IMAGE_USAGE_STORAGE_BIT) == 0 && !s.can_upgrade_storage) ||
            s.astc_gpu || (!own_format && texture.host.storage_view == VK_FORMAT_UNDEFINED)) {
            compatible = false;
        }
    }
    if (s.host.bc_standin && !ViewsBcStandin(key.format, s.host.format)) {
        compatible = compatible && !is_image && key.format == VK_FORMAT_UNDEFINED &&
                     s.standin_srgb_view;
    }
    slot.view = VK_NULL_HANDLE;
    slot.storage = &s;
    slot.storage_format = s.host.format;
    slot.kind = kind;
    slot.compatible = compatible;
    slot.anisotropy = compatible && ViewSupportsAnisotropy(key.format, key.type, key.levels);
    slot.key = key;
    return slot;
}

std::shared_ptr<Texture> DrawContext::ScaledTextureFor(Texture& texture, bool graphics,
                                                       bool is_image, bool written) {
    Storage& s = *texture.storage;
    if (written || !s.scaled || s.scale_owner != nullptr || s.samples != VK_SAMPLE_COUNT_1_BIT ||
        (graphics && !targets_scaled)) {
        return nullptr;
    }
    Storage& twin_storage = *s.scaled;
    if (twin_storage.image_failed) {
        return nullptr;
    }
    bool use_twin = false;
    if (graphics && IsBoundTarget(&twin_storage)) {
        use_twin = true;
    } else if (Rescale::TwinIsCurrent(s.scale_state) && !host->HostNeedsNativeUpdate(s)) {
        use_twin = impl.EnsureImage(twin_storage);
    }
    static_cast<void>(is_image);
    return use_twin ? impl.ScaledTextureOf(texture) : nullptr;
}

bool DrawContext::BuildDescriptors(PipelineBase& pipe, DrawPlan& plan, bool graphics) {
    const Common::FrameStats::Scope timing{Common::FrameStats::Cause::BuildDescriptors};
    plan.graphics = graphics;
    plan.flight = &host->HostFlight();
    plan.images_resolved = pass_open;
    if (graphics) {
        compute_groups = {};
        compute_thread_group = {};
    }
    const VC::DescriptorLayout& layout = pipe.descriptors;
    const Storage* depth_attachment =
        graphics && depth_target.texture ? depth_target.texture->storage.get() : nullptr;
    const auto can_read_depth = [&] {
        if (!depth_attachment || impl.device.ApiVersion() < VK_API_VERSION_1_3 ||
            depth_target.alias || !depth_attachment->host.depth ||
            depth_attachment->samples != VK_SAMPLE_COUNT_1_BIT || depth_attachment->levels != 1 ||
            depth_attachment->layers != 1 || layout.stores_raw_global_memory) {
            return false;
        }
        const auto state = MakeDynamicFixedState(fixed);
        return !state.depth_write_enable && !state.stencil_test_enable &&
               std::ranges::none_of(layout.bindings, [](const VC::DescriptorBinding& binding) {
                   return binding.is_written;
               });
    };
    if (pass_open && pass_read_only_depth && can_read_depth()) {
        plan.read_only_depth = true;
    }
    scratch_writes.clear();
    scratch_buffers.clear();
    scratch_images.clear();
    scratch_views.clear();
    scratch_template_ok = pipe.update_template != VK_NULL_HANDLE;
    prof_zero_size = false;
    std::array<VkDescriptorBufferInfo, BIND_STAGES> driver_bank{};
    alignas(64) std::array<u8, DRIVER_BANK_SIZE> bank;
    bool mesh_indirect_bank_filled = false;
    std::array<VkDescriptorBufferInfo, BIND_STAGES> handle_bank{};
    const Context::Impl::RawGlobalTable* raw_table = nullptr;
    u64 coverage_ring = 0;
    const Context::Impl::RawWriteThroughTable* alias_table = nullptr;
    RawAliasHeader alias_header{};
    u64 alias_generation = 0;
    if (layout.uses_raw_global_memory && impl.try_storage_vram) {
        for (const VC::DescriptorBinding& binding : layout.bindings) {
            if (binding.kind != VC::DescriptorKind::StorageBuffer || !binding.is_written) {
                continue;
            }
            for (u32 i = 0; i < binding.count; ++i) {
                const BufferBinding resolved = ResolveStorageBinding(binding, i);
                Pool* pool = nullptr;
                u64 pool_offset = 0;
                if (resolved.address != 0 && resolved.size != 0 &&
                    impl.ResolveBuffer(resolved.address, resolved.size, pool, pool_offset) &&
                    pool->backing == Pool::Backing::Imported &&
                    pool->size <= impl.try_storage_vram_max_bytes) {
                    impl.VramMirror(*pool, true);
                }
            }
        }
    }
    if (layout.uses_raw_global_memory) {
        InFlight& raw_flight = host->HostFlight();
        coverage_ring = impl.RawCoverageRingFor(raw_flight.seq);
        if (coverage_ring != 0) {
            host->HostNeedHostReadBarrier();
        }
        raw_table = &impl.RawGlobalMemoryTable();
        impl.stats.raw_global_draws.fetch_add(1, std::memory_order_relaxed);
        if (raw_noted_seq != raw_flight.seq || raw_noted_generation != raw_table->generation) {
            raw_noted_seq = raw_flight.seq;
            raw_noted_generation = raw_table->generation;
            for (Pool* const pool : raw_table->pools) {
                impl.NoteUse(*pool, raw_flight.seq);
            }
        }
        if (raw_table->device && raw_flight.raw_table_kept != raw_table->device.get()) {
            raw_flight.raw_table_kept = raw_table->device.get();
            raw_flight.keepalive.push_back(raw_table->device);
        }
        plan.raw_global_writes = layout.stores_raw_global_memory;
        plan.raw_global = true;
        if (layout.raw_stores_written_through) {
            alias_table = &impl.RawStoreAliasTable();
            plan.raw_stores_written_through = true;
            alias_header = {alias_table->device.get(), alias_table->low, alias_table->high};
            alias_generation = alias_table->generation + 1;
            if (alias_noted_seq != raw_flight.seq ||
                alias_noted_generation != alias_table->generation) {
                alias_noted_seq = raw_flight.seq;
                alias_noted_generation = alias_table->generation;
                for (Pool* const pool : alias_table->pools) {
                    impl.NoteUse(*pool, raw_flight.seq);
                }
                if (alias_table->device) {
                    raw_flight.keepalive.push_back(alias_table->device);
                }
            }
        }
    }
    VkImageView dummy_2d = VK_NULL_HANDLE;
    const VkSampler fallback_sampler = *resources.fallback_sampler;

    const auto note = [&](DescReason reason) { NoteFallback(graphics, reason); };
    struct SinkSite {
        u32 stage;
        u32 slot;
    };
    const bool can_reuse_buffers = (pass_open || !host->HostHasLinearWritebacks()) &&
                                   impl.state_cache;
    const auto backing_matches = [&](const CachedBuffer& cached) {
        if (cached.pool_gen != impl.pool_generation.load(std::memory_order_acquire) ||
            cached.mapping_gen != impl.mkw_mapping_generation ||
            cached.alias_gen != impl.ro_alias_generation || !cached.ref.pool ||
            cached.ref.pool->pending.load(std::memory_order_acquire) ||
            cached.ref.pool->upload_pending || cached.ref.buffer == VK_NULL_HANDLE) {
            return false;
        }
        if (cached.ref.direct_imported) {
            return cached.ref.pool->backing == Pool::Backing::Mirror;
        }
        return cached.ref.pool->Handle() == cached.ref.buffer;
    };
    const auto buffer_info = [&](const BufferBinding& binding, bool write, bool uniform,
                                 const SinkSite* sink = nullptr,
                                 CachedBuffer* slot_cache = nullptr, bool imported_only = false) {
        const auto fallback = [&]() {
            if (write && !uniform && sink != nullptr) {
                return VkDescriptorBufferInfo{
                    resources.SinkBuffer(),
                    resources.SinkSlice(ProfStageHash(sink->stage), sink->stage, sink->slot),
                    DrawResources::SINK_SLICE_SIZE};
            }
            return VkDescriptorBufferInfo{resources.DummyBuffer(), 0, 4096};
        };
        u64 bound_size = binding.size;
        bool unsized = false;
        if (binding.address == 0 || (bound_size == 0 && uniform)) {
            const bool zero_size = binding.address != 0;
            if (uniform && sink != nullptr) {
                const u64 hash = ProfStageHash(sink->stage);
                if (unbound_logged.emplace(hash, sink->stage, zero_size ? 101u : 100u, sink->slot)
                        .second) {
                    LOG_INFO(Render_Vulkan,
                             "[nvn] uniform buffer slot {} of program {:016x} stage {} is bound with "
                             "{}: it reads zero",
                             sink->slot, hash, sink->stage,
                             zero_size ? "an address and size 0" : "no address");
                }
            }
            note(uniform ? (zero_size ? DescReason::UniformZeroSize : DescReason::UniformUnbound)
                         : DescReason::StorageUnbound);
            return fallback();
        }
        const u64 current_seq = plan.flight->seq;
        u64 size = 0;
        BufferRef ref;
        bool resolved = false;
        if (can_reuse_buffers && slot_cache && bound_size && slot_cache->address == binding.address &&
            slot_cache->binding_size == bound_size && backing_matches(*slot_cache)) {
            ref = slot_cache->ref;
            size = ref.range;
            resolved = true;
            impl.NoteUse(*ref.pool, current_seq);
        }
        if (!resolved) {
            if (bound_size == 0) {
                if (Debug::Get().no_zero_size) {
                    note(DescReason::StorageZeroSize);
                    return fallback();
                }
                Pool* pool = nullptr;
                u64 pool_offset = 0;
                if (!host->HostResolvePoolRange(binding.address, 1, pool, pool_offset, "buffer")) {
                    note(DescReason::StorageUnresolved);
                    return fallback();
                }
                const u64 rest =
                    (std::min<u64>)(pool->size - pool_offset, ZERO_SIZE_RANGE_MAX) & ~u64{3};
                note(DescReason::StorageZeroSize);
                if (rest == 0) {
                    return fallback();
                }
                bound_size = rest;
                prof_zero_size = true;
                unsized = true;
            }
            size = uniform ? (std::min)(bound_size, MAX_UNIFORM_RANGE) : bound_size;
            if (uniform) {
                const u64 end = binding.address + size;
                const u64 boundary = end & ~u64{0xFFF};
                Pool* pool = nullptr;
                u64 pool_offset = 0;
                if (boundary > binding.address && end != boundary && end - boundary < 0x100 &&
                    !impl.ResolveBuffer(binding.address, size, pool, pool_offset) &&
                    impl.ResolveBuffer(binding.address, boundary - binding.address, pool,
                                       pool_offset)) {
                    size = boundary - binding.address;
                }
            }
            resolved = ResolveBuffer(binding.address, size, write, ref, ShadowPolicy::Defer);
            if (resolved && slot_cache != nullptr && !unsized && ref.pool != nullptr &&
                (!imported_only || ref.pool->backing == Pool::Backing::Imported) &&
                !ref.pool->pending.load(std::memory_order_acquire) && !ref.pool->upload_pending) {
                *slot_cache = {
                    .ref = ref,
                    .pool_gen = impl.pool_generation.load(std::memory_order_acquire),
                    .mapping_gen = impl.mkw_mapping_generation,
                    .alias_gen = impl.ro_alias_generation,
                    .address = binding.address,
                    .binding_size = bound_size,
                };
            }
        }
        const size_t snapshot_range = (uniform || impl.storage_snapshot) && !write && usnap.Active()
                                          ? usnap.Find(binding.address, size)
                                          : UniformSnapshotView::npos;
        const bool overlaps = !unsized && InlineUpdatePending(binding.address, size);
        const bool misaligned = resolved && uniform && (ref.offset % 256) != 0;
        const auto check_needs_gpu_source = [&] {
            return resolved && !write && snapshot_range == UniformSnapshotView::npos &&
                   (ref.pool->backing == Pool::Backing::DeviceLocal ||
                    HasOverlappingShadow(*ref.pool, ref.pool_offset, ref.pool_offset + size) ||
                    impl.NeedsGpuFlushForUniform(binding.address, binding.address + size,
                                                 current_seq));
        };
        if (misaligned && check_needs_gpu_source()) {
            const BufferRef copy = AllocArena(size, 256, nullptr);
            if (copy.buffer) {
                if (overlaps) {
                    plan.flush_inline = true;
                }
                plan.UseRange(ref.pool, ref.pool_offset, size, false, DrawPlan::RangeUse::NO_INFO,
                              false, false, ref.direct_imported);
                plan.uniform_copies.push_back(
                    {ref.buffer, ref.offset, copy.buffer, copy.offset, size});
                if (cs_mode != CostSplit::Mode::Count) [[unlikely]] {
                    CostSplitNote(CostSplit::Data::Uniform, ref, size, true);
                }
                return VkDescriptorBufferInfo{copy.buffer, copy.offset, size};
            }
        }
        bool flush_inline_to_pool = false;
        if (overlaps && !misaligned && resolved && !write &&
            snapshot_range == UniformSnapshotView::npos) {
            if (!pass_open || check_needs_gpu_source()) {
                flush_inline_to_pool = true;
                plan.flush_inline = true;
            }
        }
        const bool use_private_copy = (overlaps && !flush_inline_to_pool) || misaligned;
        if (cs_mode != CostSplit::Mode::Count) [[unlikely]] {
            CostSplitNote(uniform ? CostSplit::Data::Uniform : CostSplit::Data::Storage, ref, size,
                          use_private_copy);
        }
        if (use_private_copy) {
            if (uniform && !write && !unsized && overlaps && !flush_inline_to_pool &&
                snapshot_range == UniformSnapshotView::npos && !misaligned && !usnap.Active()) {
                if (const auto cached = CachedUniformCopy(binding.address, size, current_seq)) {
                    return *cached;
                }
            }
            if (write) {
                host->HostUnsupported("Draw", "storage buffer under an inline uniform update");
            }
            u8* pointer = nullptr;
            const BufferRef copy = AllocArena(size, 256, &pointer);
            if (copy.buffer) {
                if (snapshot_range != UniformSnapshotView::npos) {
                    std::memcpy(pointer, usnap.Bytes(snapshot_range, binding.address), size);
                } else {
                    if (const u8* source = impl.GuestPointer(binding.address, size)) {
                        std::memcpy(pointer, source, size);
                    } else if (VC::GuestMemory* memory = impl.guest.load(std::memory_order_acquire);
                               !memory || !memory->Read(binding.address, pointer, size)) {
                        std::memset(pointer, 0, size);
                    }
                    impl.ApplyPendingInlineWrites(binding.address, pointer, size, current_seq);
                }
                for (const InlineUpdate& update : inline_updates) {
                    const u64 begin = (std::max)(update.address, binding.address);
                    const u64 end = (std::min)(update.address + update.size, binding.address + size);
                    if (begin < end) {
                        std::memcpy(pointer + (begin - binding.address),
                                    update.data + (begin - update.address), end - begin);
                    }
                }
                return VkDescriptorBufferInfo{copy.buffer, copy.offset, size};
            }
        }
        if (snapshot_range != UniformSnapshotView::npos) {
            if (const auto info = SnapshotUniform(snapshot_range, binding.address, size)) {
                if (slot_cache) {
                    slot_cache->snapshot_index = snapshot_range;
                }
                return *info;
            }
        }
        if (!resolved) {
            note(uniform ? DescReason::UniformUnresolved : DescReason::StorageUnresolved);
            return fallback();
        }
        if (graphics && !write && !unsized && !ref.direct_imported &&
            ref.pool->backing == Pool::Backing::Mirror) {
            if (const BufferRef copy = TryCopyMirrorRangeToArena(
                    *ref.pool, ref.pool_offset, binding.address, size, uniform ? 256 : 64);
                copy.buffer) {
                if (cs_mode != CostSplit::Mode::Count) [[unlikely]] {
                    CostSplitNote(uniform ? CostSplit::Data::Uniform : CostSplit::Data::Storage,
                                  ref, size, true);
                }
                return VkDescriptorBufferInfo{copy.buffer, copy.offset, size};
            }
        }
        const Debug::Config& debug = Debug::Get();
        const bool storage_candidate =
            !uniform && !unsized && (!layout.uses_raw_global_memory || impl.try_storage_vram) &&
            ref.pool->backing == Pool::Backing::Imported && (write || impl.storage_mirror);
        const bool ubo_candidate = uniform && !write && impl.ubo_mirror && ref.pool != nullptr &&
                                   ref.pool->backing == Pool::Backing::Imported;
        const bool split_shared = !unsized && !layout.uses_raw_global_memory &&
                                  ref.direct_imported && impl.refused_shadow &&
                                  debug.shadow_storage;
        const bool split_candidate =
            split_shared && write && !uniform &&
            size <= (impl.pool_mirror_mode != 0 ? debug.refused_shadow_max_bytes
                                                : debug.shadow_max_bytes);
        const bool shadowable =
            ubo_candidate || split_candidate ||
            (storage_candidate && (impl.pool_mirror_mode != 0
                                       ? true
                                       : write && debug.shadow_storage && size <= debug.shadow_max_bytes));
        plan.shadow_candidates |= shadowable;
        const bool split_reader = split_shared && !write && impl.pool_mirror_mode != 0;
        plan.UseRange(ref.pool, ref.pool_offset, size, write,
                      static_cast<u32>(scratch_buffers.size()), shadowable || split_reader,
                      ubo_candidate,
                      ref.direct_imported);
        if (cs_mode != CostSplit::Mode::Count && !write) [[unlikely]] {
            CostSplitToRing(uniform ? CostSplit::Data::Uniform : CostSplit::Data::Storage, ref,
                            binding.address, size);
        }
        return VkDescriptorBufferInfo{ref.buffer, ref.offset, size};
    };

    const bool reuse_bindings = can_reuse_buffers && cs_mode == CostSplit::Mode::Count;
    const auto reuse_uniform = [&](const BufferBinding& range, const CachedBuffer& cached) {
        const u64 size = (std::min)(range.size, MAX_UNIFORM_RANGE);
        const BufferRef& ref = cached.ref;
        const bool exact = cached.address == range.address && cached.binding_size == range.size &&
                           ref.range == size;
        const auto info = usnap.Active() ? usnap.Uploaded(cached.snapshot_index, range.address, size)
                                         : VkDescriptorBufferInfo{};
        if ((!exact && !info.buffer) || !backing_matches(cached)) {
            return false;
        }
        if (!info.buffer) {
            if (ref.pool->backing != Pool::Backing::Imported || ref.offset % 256 != 0 ||
                usnap.Find(range.address, size) != UniformSnapshotView::npos) {
                return false;
            }
            impl.NoteUse(*ref.pool, plan.flight->seq);
            plan.shadow_candidates |= impl.ubo_mirror;
            plan.UseRange(ref.pool, ref.pool_offset, size, false,
                          static_cast<u32>(scratch_buffers.size()), impl.ubo_mirror, impl.ubo_mirror);
            AppendBufferInfo(scratch_buffers, ref.buffer, ref.offset, size);
            return true;
        }
        u64 offset = ref.pool_offset;
        if (!exact) {
            Pool* pool = nullptr;
            if (!impl.ResolveBuffer(range.address, info.range, pool, offset) ||
                pool != cached.ref.pool) {
                return false;
            }
        }
        if (offset % 256 != 0) {
            return false;
        }
        impl.NoteUse(*cached.ref.pool, plan.flight->seq);
        ++counters.uniform_snapshot_binds;
        AppendBufferInfo(scratch_buffers, info.buffer, info.offset, info.range);
        return true;
    };
    const auto append_buffer = [&](const VkDescriptorBufferInfo& info) {
        AppendBufferInfo(scratch_buffers, info.buffer, info.offset, info.range);
    };
    const HandleStorageMemo<VC::HandleProgramBuffer>::Scope handle_storage{handle_storage_memo,
                                                                         &layout};
    const bool rescaling = impl.RescaleFactor().Active();
    u32 texture_index = 0;
    u32 image_index = 0;
    for (const VC::DescriptorBinding& binding : layout.bindings) {
        const u32 stage = static_cast<u32>(binding.stage);
        const u32 count = binding.count;
        scratch_template_ok &= count >= 1;
        switch (binding.kind) {
        case VC::DescriptorKind::UniformBuffer: {
            for (u32 i = 0; i < count; ++i) {
                switch (binding.role) {
                case VC::DescriptorRole::DriverTable: {
                    if (mesh_indirect_bank.buffer && (stage == STAGE_TASK || stage == STAGE_MESH)) {
                        if (!mesh_indirect_bank_filled) {
                            u8* const pointer = bank.data();
                            FillDriverBank(STAGE_TASK, stages[STAGE_TASK], PushConstants(false),
                                           mesh_dims, 0, texture_pool_base, sampler_pool_base,
                                           pointer);
                            WriteStorageTable(STAGE_MESH, stages[STAGE_MESH], pointer);
                            std::memcpy(pointer + VC::DriverMeshIndirectOffset,
                                        &mesh_indirect_dimensions, sizeof(mesh_indirect_dimensions));
                            if (raw_table != nullptr) {
                                WriteRawGlobalTable(raw_table->device.get(), coverage_ring,
                                                    std::span<u8>{pointer, DRIVER_BANK_SIZE},
                                                    alias_header);
                            }
                            std::memcpy(mesh_indirect_bank_cpu, pointer, bank.size());
                            ++counters.driver_bank_uploads;
                            mesh_indirect_bank_filled = true;
                        }
                        scratch_buffers.push_back({mesh_indirect_bank.buffer,
                                                   mesh_indirect_bank.offset,
                                                   mesh_indirect_bank.range});
                        break;
                    }
                    VkDescriptorBufferInfo& ref = driver_bank[stage];
                    if (!ref.buffer) {
                        const u64 seq = plan.flight->seq;
                        const u64 raw_generation = raw_table ? raw_table->generation + 1 : 0;
                        const void* raw_device = raw_table ? raw_table->device.get() : nullptr;
                        if (binding.stage == VC::ShaderStage::Compute) {
                            ComputeBankCache& cache = compute_driver_bank;
                            if (cache.seq != seq || cache.uniform_gen != compute_uniform_gen ||
                                cache.storage_gen != storage_gen[STAGE_COMPUTE] ||
                                cache.handle_gen != handle_gen[STAGE_COMPUTE] ||
                                cache.push_gen != push_gen[1] || cache.raw_gen != raw_generation ||
                                cache.raw_device != raw_device ||
                                cache.coverage_ring != coverage_ring ||
                                cache.alias_gen != alias_generation ||
                                cache.groups != compute_groups ||
                                cache.layout != pipe.compute_layout) {
                                u8* destination = nullptr;
                                cache.ref = AllocArena(DRIVER_BANK_SIZE, 256, &destination);
                                u8* const pointer = bank.data();
                                ++counters.driver_bank_uploads;
                                FillComputeBank(pipe.compute_layout, pointer);
                                if (raw_table != nullptr) {
                                    WriteRawGlobalTable(raw_table->device.get(), coverage_ring,
                                                        std::span<u8>{pointer, DRIVER_BANK_SIZE},
                                                        alias_header);
                                }
                                std::memcpy(destination, pointer, bank.size());
                                cache.seq = seq;
                                cache.uniform_gen = compute_uniform_gen;
                                cache.storage_gen = storage_gen[STAGE_COMPUTE];
                                cache.handle_gen = handle_gen[STAGE_COMPUTE];
                                cache.push_gen = push_gen[1];
                                cache.raw_gen = raw_generation;
                                cache.raw_device = raw_device;
                                cache.coverage_ring = coverage_ring;
                                cache.alias_gen = alias_generation;
                                cache.groups = compute_groups;
                                cache.layout = pipe.compute_layout;
                            }
                            ref = {cache.ref.buffer, cache.ref.offset, DRIVER_BANK_SIZE};
                        } else {
                            BankCache& cache = driver_banks[stage];
                            const u64 pool_bases = u64{texture_pool_base} << 32 | sampler_pool_base;
                            if (cache.seq != seq || cache.a != storage_gen[stage] ||
                                cache.b != push_gen[0] || cache.c != raw_generation ||
                                cache.d != raw_device || cache.e != mesh_draw_gen ||
                                cache.f != coverage_ring || cache.g != alias_generation ||
                                cache.h != pool_bases) {
                                u8* destination = nullptr;
                                cache.ref = AllocArena(DRIVER_BANK_SIZE, 256, &destination);
                                u8* const pointer = bank.data();
                                ++counters.driver_bank_uploads;
                                FillDriverBank(stage, stages[stage], PushConstants(false), mesh_dims,
                                               mesh_first, texture_pool_base, sampler_pool_base,
                                               pointer);
                                if (raw_table != nullptr) {
                                    WriteRawGlobalTable(raw_table->device.get(), coverage_ring,
                                                        std::span<u8>{pointer, DRIVER_BANK_SIZE},
                                                        alias_header);
                                }
                                std::memcpy(destination, pointer, bank.size());
                                cache.seq = seq;
                                cache.a = storage_gen[stage];
                                cache.b = push_gen[0];
                                cache.c = raw_generation;
                                cache.d = raw_device;
                                cache.e = mesh_draw_gen;
                                cache.f = coverage_ring;
                                cache.g = alias_generation;
                                cache.h = pool_bases;
                            }
                            ref = {cache.ref.buffer, cache.ref.offset, DRIVER_BANK_SIZE};
                        }
                    }
                    append_buffer(ref);
                    break;
                }
                case VC::DescriptorRole::HandleTable: {
                    VkDescriptorBufferInfo& ref = handle_bank[stage];
                    if (!ref.buffer) {
                        BankCache& cache = handle_banks[stage];
                        const u64 seq = plan.flight->seq;
                        if (cache.seq != seq || cache.a != handle_gen[stage]) {
                            u8* pointer = nullptr;
                            cache.ref = AllocArena(VC::HandleBankEnd, 256, &pointer);
                            ++counters.handle_bank_uploads;
                            FillHandleBank(stages[stage], pointer);
                            cache.seq = seq;
                            cache.a = handle_gen[stage];
                        }
                        ref = {cache.ref.buffer, cache.ref.offset, VC::HandleBankEnd};
                    }
                    append_buffer(ref);
                    break;
                }
                case VC::DescriptorRole::ProgramConstants:
                    scratch_buffers.push_back(
                        {resources.ProgramConstants(pipe, stage), 0, VK_WHOLE_SIZE});
                    break;
                default: {
                    const u32 slot = binding.slot + i;
                    const size_t block = binding.stage == VC::ShaderStage::Compute ? 1 : 0;
                    if (slot + VC::FirstUniformBank == VC::PushConstantBank &&
                        (slot >= stages[stage].uniform.size() ||
                         stages[stage].uniform[slot].size == 0)) {
                        BankCache& cache = push_banks[block];
                        const u64 seq = plan.flight->seq;
                        if (cache.seq != seq || cache.a != push_gen[block]) {
                            u8* pointer = nullptr;
                            cache.ref = AllocArena(VC::PushConstantBankSize, 256, &pointer);
                            std::memcpy(pointer, push_constants[block].data(),
                                        VC::PushConstantBankSize);
                            cache.seq = seq;
                            cache.a = push_gen[block];
                        }
                        scratch_buffers.push_back(
                            {cache.ref.buffer, cache.ref.offset, VC::PushConstantBankSize});
                        break;
                    }
                    const SinkSite site{stage, slot};
                    CachedBuffer* const slot_cache =
                        slot < uniform_cache[stage].size() ? &uniform_cache[stage][slot] : nullptr;
                    const BufferBinding range =
                        slot < stages[stage].uniform.size() ? stages[stage].uniform[slot]
                                                            : BufferBinding{};
                    if (!reuse_bindings || !slot_cache || !range.address || !range.size ||
                        InlineUpdatePending(range.address, range.size) ||
                        !reuse_uniform(range, *slot_cache)) {
                        append_buffer(buffer_info(range, false, true, &site, slot_cache));
                    }
                    break;
                }
                }
            }
            break;
        }
        case VC::DescriptorKind::StorageBuffer: {
            for (u32 i = 0; i < count; ++i) {
                const u32 slot = binding.slot + i;
                const BufferBinding resolved = ResolveStorageBinding(binding, i);
                if (resolved.address == 0 || resolved.size == 0) {
                    LogUnboundStorage(graphics, pipe, binding, slot, resolved);
                }
                CachedBuffer* slot_cache = nullptr;
                if (binding.storage_source == VC::StorageSource::DriverTable &&
                    stage < BIND_STAGES && slot < storage_cache[stage].size()) {
                    slot_cache = &storage_cache[stage][slot];
                } else if (binding.storage_source == VC::StorageSource::ComputeStorageEntry &&
                           slot < storage_cache[STAGE_COMPUTE].size()) {
                    slot_cache = &storage_cache[STAGE_COMPUTE][slot];
                } else if (binding.storage_source == VC::StorageSource::UniformBufferWord ||
                           binding.storage_source == VC::StorageSource::ComputeUniformEntry) {
                    const u64 key = (resolved.address >> 4) ^ (resolved.address >> 12) ^
                                    (resolved.address >> 20);
                    slot_cache = &indirect_storage_cache[key % indirect_storage_cache.size()];
                }
                if (reuse_bindings && slot_cache && resolved.address &&
                    resolved.size && slot_cache->address == resolved.address &&
                    slot_cache->binding_size == resolved.size && backing_matches(*slot_cache) &&
                    slot_cache->ref.pool->backing == Pool::Backing::Imported &&
                    !InlineUpdatePending(resolved.address, resolved.size)) {
                    const auto& ref = slot_cache->ref;
                    impl.NoteUse(*ref.pool, plan.flight->seq);
                    const bool shadowable = (!layout.uses_raw_global_memory || impl.try_storage_vram) &&
                                            (impl.pool_mirror_mode != 0 ||
                                             (binding.is_written && Debug::Get().shadow_storage &&
                                              ref.range <= Debug::Get().shadow_max_bytes));
                    plan.shadow_candidates |= shadowable;
                    plan.UseRange(ref.pool, ref.pool_offset, ref.range, binding.is_written,
                                  static_cast<u32>(scratch_buffers.size()), shadowable);
                    AppendBufferInfo(scratch_buffers, ref.buffer, ref.offset, ref.range);
                    continue;
                }
                const SinkSite site{stage, slot};
                const bool indirect = binding.storage_source == VC::StorageSource::UniformBufferWord ||
                                      binding.storage_source == VC::StorageSource::ComputeUniformEntry;
                append_buffer(
                    buffer_info(resolved, binding.is_written, false, &site, slot_cache, indirect));
            }
            break;
        }
        case VC::DescriptorKind::CombinedImageSampler:
        case VC::DescriptorKind::StorageImage: {
            const bool is_image = binding.kind == VC::DescriptorKind::StorageImage;
            bool binding_scaled = false;
            for (u32 i = 0; i < count; ++i) {
                const VC::HandleRef texture_ref = VC::HandleElement(binding.texture, i);
                const VC::HandleRef sampler_ref = VC::HandleElement(binding.sampler, i);
                const bool word_pair = IsUniformHandlePair(texture_ref, sampler_ref);
                const u32 texture_word =
                    word_pair
                        ? ReadUniformHandlePair(stage, texture_ref, sampler_ref,
                                                is_image ? VC::HandleWordKind::Image
                                                         : VC::HandleWordKind::Texture)
                              .value_or(0)
                    : texture_ref.source == VC::HandleSource::Combined && stage < BIND_STAGES &&
                            texture_ref.slot < stages[stage].combined.size()
                        ? static_cast<u32>(stages[stage].combined[texture_ref.slot])
                        : ReadBindingHandleWord(layout, binding, texture_ref,
                                                is_image ? VC::HandleWordKind::Image
                                                         : VC::HandleWordKind::Texture,
                                                i)
                              .value_or(0);
                const u32 sampler_word =
                    sampler_ref.source != VC::HandleSource::None && !word_pair
                        ? ReadHandleWord(stage, sampler_ref, VC::HandleWordKind::SeparateSampler)
                              .value_or(0)
                        : 0;
                const std::shared_ptr<Texture>& game_texture =
                    TextureOfId(VC::TextureIdOf(texture_word));
                std::shared_ptr<Texture> twin;
                if (rescaling && game_texture && game_texture->storage &&
                    !game_texture->storage->image_failed) {
                    twin = ScaledTextureFor(*game_texture, graphics, is_image,
                                            is_image && binding.is_written);
                }
                const std::shared_ptr<Texture>& texture = twin ? twin : game_texture;
                VkDescriptorImageInfo info{fallback_sampler, VK_NULL_HANDLE,
                                           VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
                bool bound = false;
                bool view_anisotropy = false;
                const bool pair_type_mismatch =
                    word_pair && !is_image && texture &&
                    binding.is_integer !=
                        VideoCore::Surface::IsPixelFormatInteger(texture->host.pixel_format);
                if (texture && texture->storage && !texture->storage->image_failed &&
                    !pair_type_mismatch) {
                    Storage& s = *texture->storage;
                    const DescriptorView& desc = ViewOf(*texture, s, binding.type, is_image);
                    const ViewKey& key = desc.key;
                    view_anisotropy = desc.anisotropy;
                    if (desc.compatible) {
                        const bool depth = s.host.depth || s.host.stencil;
                        VkImageLayout wanted =
                            is_image ? VK_IMAGE_LAYOUT_GENERAL
                            : depth && (s.usage & VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT) != 0
                                ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL
                                     : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                        if (!is_image && !depth && s.current_layout == VK_IMAGE_LAYOUT_GENERAL) {
                            wanted = VK_IMAGE_LAYOUT_GENERAL;
                            ++counters.sampled_in_general;
                        }
                        Texture* view_texture = texture.get();
                        bool scratch = false;
                        u32 use_index{};
                        bound = true;
                        if (&s == depth_attachment && !is_image && key.format == s.host.format &&
                            key.aspect == VK_IMAGE_ASPECT_DEPTH_BIT &&
                            wanted == VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL &&
                            (plan.read_only_depth || can_read_depth())) {
                            plan.read_only_depth = true;
                            use_index = plan.UseImage(texture->storage, wanted, true, false, false,
                                                      false, key.format);
                        } else if (graphics && IsBoundTarget(&s)) {
                            bound = false;
                            {
                                const bool real = TargetOverlapsView(s, key);
                                ++(real ? counters.feedback_overlapping : counters.feedback_disjoint);
                                if (Debug::Get().feedback_log && feedback_logged++ < 40) {
                                    LOG_INFO(Render_Vulkan,
                                             "[nvn] feedback: {}x{}x{} levels {} layers {} format {} samples {}; "
                                             "sampled level {}+{} layer {}+{} type {}; overlap {}",
                                             s.extent.width, s.extent.height, s.extent.depth, s.levels,
                                             s.layers, static_cast<int>(s.host.format),
                                             static_cast<int>(s.samples), key.base_level, key.levels,
                                             key.base_layer, key.layers, static_cast<int>(key.type), real);
                                    for (u32 t = 0; t < color_target_count; ++t) {
                                        if (color_targets[t].texture &&
                                            color_targets[t].texture->storage.get() == &s) {
                                            LOG_INFO(Render_Vulkan,
                                                     "[nvn]   target {}: level {} layer {} set_layers {} nlayers {}",
                                                     t, color_targets[t].ref.texture.level,
                                                     color_targets[t].ref.texture.layer,
                                                     color_targets[t].ref.view.set_layers,
                                                     color_targets[t].ref.view.nlayers);
                                        }
                                    }
                                }
                            }
                            if (is_image || s.samples != VK_SAMPLE_COUNT_1_BIT) {
                                ++counters.feedback_unsupported;
                                host->HostUnsupported(
                                    "Draw", fmt::format("render target {:#x} is also bound as a {} in "
                                                        "the same draw",
                                                        texture->serial,
                                                        is_image ? "storage image"
                                                                 : "multisampled texture"));
                            } else {
                                DrawPlan::FeedbackCopy* entry = nullptr;
                                for (DrawPlan::FeedbackCopy& existing : plan.feedback) {
                                    if (existing.source == texture->storage &&
                                        existing.retype_layers == 0 && !existing.retype_row) {
                                        entry = &existing;
                                        break;
                                    }
                                }
                                if (!entry) {
                                    DrawResources::Scratch* made = resources.GetScratch(
                                        s, static_cast<u32>(plan.feedback.size()));
                                    if (made) {
                                        plan.feedback.push_back({texture->storage, made->storage,
                                                                 made->texture, key.base_level,
                                                                 key.levels, key.base_layer,
                                                                 key.layers});
                                        entry = &plan.feedback.back();
                                    }
                                } else {
                                    const u32 level_end = (std::max)(entry->level + entry->levels,
                                                                     key.base_level + key.levels);
                                    const u32 layer_end = (std::max)(entry->layer + entry->layers,
                                                                     key.base_layer + key.layers);
                                    entry->level = (std::min)(entry->level, key.base_level);
                                    entry->layer = (std::min)(entry->layer, key.base_layer);
                                    entry->levels = level_end - entry->level;
                                    entry->layers = layer_end - entry->layer;
                                }
                                if (entry) {
                                    view_texture = entry->scratch_texture.get();
                                    scratch = true;
                                    bound = true;
                                    wanted = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                                    use_index = plan.UseImage(entry->scratch, wanted);
                                } else {
                                    ++counters.feedback_unsupported;
                                    host->HostUnsupported(
                                        "Draw", "no scratch image for a render target that is also "
                                                "sampled");
                                }
                            }
                        } else {
                            const bool write_only_img =
                                is_image && binding.is_written && !binding.is_read;
                            use_index = plan.UseImage(texture->storage, wanted, !is_image,
                                                      is_image && binding.is_written, write_only_img,
                                                      is_image, key.format);
                        }
                        if (bound) {
                            if (twin) {
                                binding_scaled = true;
                                impl.NoteUse(*game_texture, host->HostFlight().seq);
                                ++impl.stats.rescale_twin_samples;
                            }
                            info.imageLayout = wanted;
                            if (plan.images_resolved) {
                                if (!scratch && desc.view && desc.epoch == s.view_epoch) {
                                    info.imageView = desc.view;
                                    if (!s.scale_owner) {
                                        impl.NoteUse(*texture, plan.flight->seq);
                                    }
                                } else {
                                    plan.images_resolved = false;
                                }
                            }
                            plan.BindImage(static_cast<u32>(scratch_images.size()), use_index,
                                           view_texture, key, DummyViewType(binding.type), is_image,
                                           scratch);
                        }
                    } else {
                        const bool row = binding.type == Shader::TextureType::Color1D &&
                                         impl.device.IsKhrMaintenance5Supported();
                        if (CanBindAsTypedPlaceholder(s, binding.type, is_image,
                                                      impl.device.IsKhrMaintenance5Supported())) {
                            const bool cube = !row && binding.type != Shader::TextureType::Color3D;
                            const auto target = row    ? DrawResources::RetypeTarget::Row
                                                : cube ? DrawResources::RetypeTarget::Cube
                                                       : DrawResources::RetypeTarget::Volume;
                            u32 prior_sources = 0;
                            for (size_t e = 0; e < plan.feedback.size(); ++e) {
                                const auto& entry_source = plan.feedback[e].source;
                                if (entry_source == texture->storage) {
                                    break;
                                }
                                bool seen = false;
                                for (size_t f = 0; f < e; ++f) {
                                    seen |= plan.feedback[f].source == entry_source;
                                }
                                prior_sources += seen ? 0u : 1u;
                            }
                            DrawResources::Scratch* made = resources.GetRetypedScratch(
                                s, 200u + static_cast<u32>(binding.type) + 64u * prior_sources,
                                target);
                            if (made) {
                                if (placeholder_logged
                                        .insert(texture->serial << 8 ^ static_cast<u64>(binding.type))
                                        .second) {
                                    LOG_INFO(Render_Vulkan,
                                             "[nvn] texture {:#x} ({}x{} 2D, format {:#x}) is "
                                             "sampled as {} by program {:016x} stage {}: bound as "
                                             "{}",
                                             texture->serial, s.extent.width, s.extent.height,
                                             s.desc.format,
                                             row ? "1D" : cube ? "a cube" : "a 3D texture",
                                             ProfStageHash(stage), stage,
                                             row    ? "a 1D texture holding its first row"
                                             : cube ? "a cube with six copies of the source"
                                                    : "a single-slice 3D texture");
                                }
                                const u32 faces = cube ? 6u : 1u;
                                bool have_copy = false;
                                for (const DrawPlan::FeedbackCopy& existing : plan.feedback) {
                                    have_copy |= existing.source == texture->storage &&
                                                 existing.scratch == made->storage;
                                }
                                if (!have_copy) {
                                    plan.feedback.push_back({texture->storage, made->storage,
                                                             made->texture, 0, 1, 0, 1,
                                                             row ? 0u : faces, row});
                                }
                                ViewKey typed_key = key;
                                typed_key.type = row     ? VK_IMAGE_VIEW_TYPE_1D
                                           : !cube ? VK_IMAGE_VIEW_TYPE_3D
                                           : binding.type == Shader::TextureType::ColorCube
                                               ? VK_IMAGE_VIEW_TYPE_CUBE
                                               : VK_IMAGE_VIEW_TYPE_CUBE_ARRAY;
                                typed_key.base_level = 0;
                                typed_key.levels = 1;
                                typed_key.base_layer = 0;
                                typed_key.layers = faces;
                                const VkImageLayout typed_layout =
                                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                                const u32 use_index = plan.UseImage(made->storage, typed_layout);
                                info.imageLayout = typed_layout;
                                plan.images_resolved = false;
                                plan.bindings.push_back({static_cast<u32>(scratch_images.size()),
                                                         use_index, made->texture.get(), typed_key,
                                                         DummyViewType(binding.type), is_image,
                                                         true});
                                bound = true;
                            }
                        }
                        if (!bound &&
                            incompatible_logged.insert(texture->serial << 8 ^ static_cast<u64>(binding.type)).second) {
                            const std::vector<u64>& table = submission->texture_pool_snapshot.Values();
                            size_t registered = 0;
                            u32 first_id = 0;
                            u32 last_id = 0;
                            for (u32 id = 0; id < table.size(); ++id) {
                                if (table[id] == texture->serial) {
                                    first_id = registered == 0 ? id : first_id;
                                    last_id = id;
                                    ++registered;
                                }
                            }
                            LOG_WARNING(Render_Vulkan,
                                        "[nvn] texture {:#x} is {}x{}x{} format {} levels {} layers {} (view "
                                        "layers {}+{}, create flags {:#x}); registered at "
                                        "{} ids of the pool ({}..{}); the shader samples it as type {}",
                                        texture->serial, s.extent.width, s.extent.height, s.extent.depth,
                                        static_cast<int>(s.host.format), s.levels, s.layers,
                                        texture->desc.view.min_layer, texture->desc.view.nlayers,
                                        s.create_flags, registered, first_id, last_id,
                                        static_cast<int>(binding.type));
                        }
                        if (!bound) {
                        host->HostUnsupported(
                            "Draw",
                            fmt::format("texture {:#x} (target {}{}, format {:#x}{}, image type {}) cannot be bound as "
                                        "{} of shader type {}: stage {} handle word {:#x} <- source {} slot {} bank {} "
                                        "offset {:#x}, texture id {} (pool base {})",
                                        texture->serial, texture->desc.target,
                                        texture->desc.view.set_target
                                            ? fmt::format(", view target {}", texture->desc.view.target)
                                            : std::string{},
                                        texture->desc.format,
                                        texture->desc.view.set_format
                                            ? fmt::format(", view format {:#x}", texture->desc.view.format)
                                            : std::string{},
                                        static_cast<int>(s.type), is_image ? "a storage image" : "a texture",
                                        static_cast<int>(binding.type), stage,
                                        texture_word, static_cast<int>(texture_ref.source),
                                        texture_ref.slot, texture_ref.bank, texture_ref.byte_offset,
                                        VC::TextureIdOf(texture_word), texture_pool_base));
                        }
                    }
                }
                if (!bound) {
                    ++counters.descriptors_unsupported;
                    const std::string detail =
                        Debug::Tracing()
                            ? fmt::format("stage{} word={:#x} tex={:x} target={} shader_type={}", stage,
                                          texture_word, texture ? texture->serial : 0,
                                          texture ? texture->desc.target : -1,
                                          static_cast<int>(binding.type))
                            : std::string{};
                    if (!texture) {
                        static Common::BootCounter missing[2];
                        const u32 id = VC::TextureIdOf(texture_word);
                        if (missing[id != 0].Count() < 12 && missing[id != 0].Next() < 12) {
                            LOG_INFO(Render_Vulkan,
                                     "[nvn] missing texture id {} word {:#x} pool base {} entries {} "
                                     "program {:016x} stage {} source {} slot {} offset {}",
                                     id, texture_word, texture_pool_base,
                                     submission ? submission->texture_pool_snapshot.size() : 0,
                                     ProfStageHash(stage), stage, static_cast<int>(texture_ref.source),
                                     texture_ref.slot, texture_ref.byte_offset);
                        }
                        NoteFallback(graphics, DescReason::TextureNoHandle, detail);
                    } else if (!texture->storage || texture->storage->image_failed) {
                        NoteFallback(graphics, DescReason::TextureNoStorage, detail);
                    } else {
                        NoteFallback(graphics, DescReason::TextureIncompatible, detail);
                    }
                    info.imageView = resources.DummyView(DummyViewType(binding.type));
                    info.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                    if (is_image) {
                        info.imageView = VK_NULL_HANDLE;
                    }
                }
                u64 noted_sampler = 0;
                if (!is_image) {
                    const u32 sampler_id = ((sampler_ref.source != VC::HandleSource::None
                                                 ? (texture_word | sampler_word)
                                                 : texture_word)) >> 20;
                    const u64 serial = SamplerSerialOfId(sampler_id);
                    noted_sampler = serial;
                    info.sampler = serial != 0 ? SamplerOf(sampler_id, serial, view_anisotropy)
                                               : fallback_sampler;
                } else {
                    info.sampler = VK_NULL_HANDLE;
                }
                if (diag_bindings && !plan.bindings.empty() &&
                    plan.bindings.back().index == scratch_images.size()) {
                    plan.diagnostics.push_back({plan.bindings.size() - 1, game_texture, stage,
                                                texture_ref.slot, noted_sampler,
                                                VC::TextureIdOf(texture_word)});
                }
                VkDescriptorImageInfo& appended = scratch_images.emplace_back();
                appended.sampler = info.sampler;
                appended.imageView = info.imageView;
                appended.imageLayout = info.imageLayout;
            }
            (void)dummy_2d;
            if (binding_scaled) {
                if (is_image) {
                    plan.rescale_words.SetImage(image_index);
                } else {
                    plan.rescale_words.SetTexture(texture_index);
                }
            }
            ++(is_image ? image_index : texture_index);
            break;
        }
        case VC::DescriptorKind::UniformTexelBuffer: {
            bool usable = true;
            uniform_texel_reads.clear();
            for (u32 i = 0; i < count; ++i) {
                VC::HandleRef texture_ref = binding.texture;
                texture_ref.slot += i;
                texture_ref.byte_offset += i * VC::HandleStride;
                const VC::HandleRef sampler_ref = VC::HandleElement(binding.sampler, i);
                const u32 texture_word =
                    IsUniformHandlePair(binding.texture, binding.sampler)
                        ? ReadUniformHandlePair(stage, VC::HandleElement(binding.texture, i),
                                                sampler_ref, VC::HandleWordKind::Texture)
                              .value_or(0)
                        : ReadBindingHandleWord(layout, binding, texture_ref,
                                                VC::HandleWordKind::Texture, i)
                              .value_or(0);
                const std::shared_ptr<Texture>& texture =
                    TextureOfId(VC::TextureIdOf(texture_word));
                const bool is_buffer =
                    texture && IsTextureBuffer(*texture) &&
                    !(IsUniformHandlePair(binding.texture, binding.sampler) &&
                      VideoCore::Surface::IsPixelFormatInteger(texture->host.pixel_format));
                if (!is_buffer) {
                    note(DescReason::TexelBuffer);
                }
                VkBufferView view = VK_NULL_HANDLE;
                if (is_buffer && !gpu_write_ranges.empty() && TexelBufferGpuWritten(*texture)) {
                    BufferRef ref;
                    u64 bytes = 0;
                    u64 guest = 0;
                    view = PoolTexelBufferView(texture.get(), ref, bytes, guest,
                                               VK_FORMAT_FEATURE_UNIFORM_TEXEL_BUFFER_BIT, &plan);
                    if (view == VK_NULL_HANDLE) {
                        ++counters.descriptors_unsupported;
                        host->HostUnsupported(
                            "Draw", "a texture buffer the GPU wrote could not be viewed in its pool");
                        return false;
                    }
                    if (InlineUpdateOverlaps(ref, guest, bytes)) {
                        plan.flush_inline = true;
                    }
                    uniform_texel_reads.push_back({ref, bytes});
                }
                if (view == VK_NULL_HANDLE) {
                    view = TexelBufferView(is_buffer ? texture.get() : nullptr);
                }
                usable &= view != VK_NULL_HANDLE;
                scratch_views.push_back(view);
            }
            if (!usable) {
                ++counters.descriptors_unsupported;
                host->HostFailed("Draw", "no arena space for a texture buffer");
                scratch_template_ok = false;
                continue;
            }
            for (const auto& [ref, bytes] : uniform_texel_reads) {
                if (!shadows.empty()) {
                    FlushShadowsOverlapping(*ref.pool, ref.pool_offset, bytes);
                }
                plan.UseRange(ref.pool, ref.pool_offset, bytes, false, DrawPlan::RangeUse::NO_INFO,
                              false, false, ref.direct_imported);
            }
            break;
        }
        case VC::DescriptorKind::StorageTexelBuffer: {
            bool usable = true;
            storage_texel_writes.clear();
            storage_texel_written.clear();
            for (u32 i = 0; i < count; ++i) {
                const VC::HandleRef texture_ref = VC::HandleElement(binding.texture, i);
                const u32 texture_word =
                    ReadBindingHandleWord(layout, binding, texture_ref, VC::HandleWordKind::Image,
                                          i)
                        .value_or(0);
                const std::shared_ptr<Texture>& texture =
                    TextureOfId(VC::TextureIdOf(texture_word));
                const bool is_buffer = texture && IsTextureBuffer(*texture);
                BufferRef ref;
                u64 bytes = 0;
                u64 guest = 0;
                const VkBufferView view =
                    is_buffer
                        ? PoolTexelBufferView(
                              texture.get(), ref, bytes, guest,
                              binding.is_atomic_target
                                  ? VK_FORMAT_FEATURE_STORAGE_TEXEL_BUFFER_BIT |
                                        VK_FORMAT_FEATURE_STORAGE_TEXEL_BUFFER_ATOMIC_BIT
                                  : VK_FORMAT_FEATURE_STORAGE_TEXEL_BUFFER_BIT)
                        : VK_NULL_HANDLE;
                if (view == VK_NULL_HANDLE) {
                    note(DescReason::TexelBuffer);
                } else {
                    if (InlineUpdateOverlaps(ref, guest, bytes)) {
                        plan.flush_inline = true;
                    }
                    storage_texel_writes.push_back({ref, bytes});
                    storage_texel_written.emplace_back(ref.pool->address + ref.pool_offset, bytes);
                    storage_texel_written.emplace_back(guest, bytes);
                }
                usable &= view != VK_NULL_HANDLE;
                scratch_views.push_back(view);
            }
            if (!usable) {
                ++counters.descriptors_unsupported;
                host->HostUnsupported("Draw", "a storage texel buffer could not be viewed in its pool");
                return false;
            }
            for (const auto& [ref, bytes] : storage_texel_writes) {
                if (!shadows.empty()) {
                    FlushShadowsOverlapping(*ref.pool, ref.pool_offset, bytes);
                }
                plan.UseRange(ref.pool, ref.pool_offset, bytes, true, DrawPlan::RangeUse::NO_INFO,
                              false, false, ref.direct_imported);
            }
            plan.gpu_written.insert(plan.gpu_written.end(), storage_texel_written.begin(),
                                    storage_texel_written.end());
            break;
        }
        default:
            ++counters.descriptors_unsupported;
            note(DescReason::TexelBuffer);
            host->HostUnsupported("Draw", "storage texel buffer descriptors are not supported");
            scratch_template_ok = false;
            continue;
        }
    }
    scratch_template_ok &= !layout.bindings.empty();
    if (scratch_template_ok) {
        scratch_template_ok = pipe.shared_layout->descriptor_scratch.counts ==
                              std::array{scratch_buffers.size(), scratch_images.size(),
                                         scratch_views.size()};
    }
    if (scratch_template_ok && pipe.push_descriptors && scratch_views.empty() &&
        !VideoCommon::PathDiff::Enabled()) {
        return true;
    }

    scratch_writes.reserve(layout.bindings.size());
    size_t buffer = 0;
    size_t image = 0;
    size_t view = 0;
    for (const auto& binding : layout.bindings) {
        const size_t count = binding.count;
        if (count == 0) {
            continue;
        }
        VkWriteDescriptorSet write{
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstBinding = binding.binding,
            .descriptorCount = binding.count,
            .descriptorType = static_cast<VkDescriptorType>(binding.kind),
        };
        switch (binding.kind) {
        case VC::DescriptorKind::UniformBuffer:
        case VC::DescriptorKind::StorageBuffer:
            write.pBufferInfo = &scratch_buffers[buffer];
            buffer += count;
            break;
        case VC::DescriptorKind::CombinedImageSampler:
        case VC::DescriptorKind::StorageImage:
            write.pImageInfo = &scratch_images[image];
            image += count;
            break;
        case VC::DescriptorKind::UniformTexelBuffer:
        case VC::DescriptorKind::StorageTexelBuffer:
            write.pTexelBufferView = &scratch_views[view];
            view += count;
            if (std::ranges::any_of(std::span{write.pTexelBufferView, count},
                                    [](VkBufferView v) { return v == VK_NULL_HANDLE; })) {
                continue;
            }
            break;
        default:
            continue;
        }
        scratch_writes.push_back(write);
    }
    return true;
}

VkBufferView DrawContext::PoolTexelBufferView(const Texture* texture, BufferRef& ref, u64& bytes,
                                              u64& guest, VkFormatFeatureFlags feature,
                                              DrawPlan* copy_plan) {
    InFlight& flight = host->HostFlight();
    if (storage_texel_views_seq != flight.seq) {
        storage_texel_views.clear();
        storage_texel_views_seq = flight.seq;
    }
    const VC::TextureDesc& desc = texture->desc;
    bytes = u64{desc.width} * VideoCore::Surface::BytesPerBlock(texture->host.pixel_format);
    const auto it = impl.pools.find(desc.pool_serial);
    if (it == impl.pools.end() || bytes == 0 || desc.pool_offset >= it->second->size ||
        bytes > it->second->size - desc.pool_offset) {
        return VK_NULL_HANDLE;
    }
    guest = it->second->address + desc.pool_offset;
    if (!ResolveBuffer(guest, bytes, true, ref, ShadowPolicy::Defer) || !ref.buffer ||
        ref.pool == nullptr) {
        return VK_NULL_HANDLE;
    }
    const VkFormat format = texture->host.format;
    if (!impl.device.IsFormatSupported(format, feature, FormatType::Buffer)) {
        return VK_NULL_HANDLE;
    }
    const VkDeviceSize alignment =
        (std::max<VkDeviceSize>)(impl.device.GetMinTexelBufferOffsetAlignment(), 1);
    if (ref.offset % alignment != 0) {
        if (copy_plan == nullptr || alignment > 256) {
            return VK_NULL_HANDLE;
        }
        const BufferRef copy = AllocArena(bytes, 256, nullptr);
        if (!copy.buffer) {
            return VK_NULL_HANDLE;
        }
        copy_plan->uniform_copies.push_back(
            {ref.buffer, ref.offset, copy.buffer, copy.offset, bytes});
        auto view = std::make_shared<vk::BufferView>(impl.device.GetLogical().CreateBufferView({
            .sType = VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .buffer = copy.buffer,
            .format = format,
            .offset = copy.offset,
            .range = bytes,
        }));
        const VkBufferView handle = **view;
        flight.keepalive.push_back(std::move(view));
        return handle;
    }
    for (const StorageTexelView& entry : storage_texel_views) {
        if (entry.address == guest && entry.size == bytes && entry.format == format &&
            entry.buffer == ref.buffer && entry.offset == ref.offset) {
            return entry.view;
        }
    }
    auto view = std::make_shared<vk::BufferView>(impl.device.GetLogical().CreateBufferView({
        .sType = VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .buffer = ref.buffer,
        .format = format,
        .offset = ref.offset,
        .range = bytes,
    }));
    const VkBufferView handle = **view;
    flight.keepalive.push_back(std::move(view));
    storage_texel_views.push_back({guest, bytes, format, ref.buffer, ref.offset, handle});
    return handle;
}

bool DrawContext::TexelBufferGpuWritten(const Texture& texture) const {
    const VC::TextureDesc& desc = texture.desc;
    const u64 bytes = u64{desc.width} * VideoCore::Surface::BytesPerBlock(texture.host.pixel_format);
    const auto it = impl.pools.find(desc.pool_serial);
    if (it == impl.pools.end() || bytes == 0 || desc.pool_offset >= it->second->size ||
        bytes > it->second->size - desc.pool_offset) {
        return false;
    }
    const u64 guest = it->second->address + desc.pool_offset;
    Pool* pool = nullptr;
    u64 offset = 0;
    if (impl.ResolveBuffer(guest, bytes, pool, offset) && pool != nullptr) {
        return GpuWritten(pool->address + offset, bytes);
    }
    return GpuWritten(guest, bytes) || GpuWrittenRuns(texture, guest, bytes);
}

bool DrawContext::GpuWrittenRuns(const Texture& texture, u64 guest, u64 bytes) const {
    const auto pool = impl.pools.find(texture.desc.pool_serial);
    if (pool == impl.pools.end() || !pool->second->IsVirtual()) {
        return false;
    }
    constexpr u64 PAGE = 4096;
    for (u64 offset = 0; offset < bytes;) {
        const u64 address = guest + offset;
        const u64 length = (std::min)(PAGE - address % PAGE, bytes - offset);
        Pool* run = nullptr;
        u64 run_offset = 0;
        if (impl.ResolveBuffer(address, length, run, run_offset) && run != nullptr &&
            GpuWritten(run->address + run_offset, length)) {
            return true;
        }
        offset += length;
    }
    return false;
}

bool DrawContext::InlineUpdateOverlaps(const BufferRef& ref, u64 guest, u64 bytes) const {
    for (const InlineUpdate& update : inline_updates) {
        if (update.address < guest + bytes && guest < update.address + update.size) {
            return true;
        }
        Pool* pool = nullptr;
        u64 offset = 0;
        if (impl.ResolveBuffer(update.address, update.size, pool, offset) && pool == ref.pool &&
            offset < ref.pool_offset + bytes && ref.pool_offset < offset + update.size) {
            return true;
        }
    }
    return false;
}

bool DrawContext::GpuWritten(u64 begin, u64 bytes) const {
    auto it = gpu_write_ranges.lower_bound(begin + bytes);
    if (it == gpu_write_ranges.begin()) {
        return false;
    }
    --it;
    return it->second > begin;
}

void DrawContext::NoteGpuWrite(u64 guest, u64 bytes) {
    u64 begin = guest;
    u64 end = guest + bytes;
    if (WordBlock::Fits(begin, end) && written_words.TestAndSet(begin, end)) {
        return;
    }
    auto& recent = recent_gpu_writes[((guest >> 4) ^ (guest >> 14)) % RECENT_GPU_WRITES];
    if (recent.first <= begin && end <= recent.second) {
        return;
    }
    recent = {begin, end};
    auto it = gpu_write_ranges.upper_bound(begin);
    if (it != gpu_write_ranges.begin()) {
        const auto previous = std::prev(it);
        if (previous->second >= end) {
            return;
        }
        if (previous->second >= begin) {
            it = previous;
        }
    }
    while (it != gpu_write_ranges.end() && it->first <= end) {
        begin = (std::min)(begin, it->first);
        end = (std::max)(end, it->second);
        it = gpu_write_ranges.erase(it);
    }
    gpu_write_ranges.emplace(begin, end);
}

void DrawContext::ForgetGpuWrites(u64 guest, u64 bytes) {
    if (gpu_write_ranges.empty() || bytes == 0) {
        return;
    }
    recent_gpu_writes.fill({});
    written_words.Clear();
    const u64 end = guest + bytes;
    auto it = gpu_write_ranges.upper_bound(guest);
    if (it != gpu_write_ranges.begin()) {
        const auto previous = std::prev(it);
        if (previous->second > guest) {
            it = previous;
        }
    }
    while (it != gpu_write_ranges.end() && it->first < end) {
        const u64 begin = it->first;
        const u64 finish = it->second;
        it = gpu_write_ranges.erase(it);
        if (begin < guest) {
            gpu_write_ranges.emplace(begin, guest);
        }
        if (finish > end) {
            it = gpu_write_ranges.emplace(end, finish).first;
            ++it;
        }
    }
}

VkBufferView DrawContext::TexelBufferView(const Texture* texture) {
    InFlight& flight = host->HostFlight();
    if (texel_views_seq != flight.seq) {
        texel_views.clear();
        texel_views_seq = flight.seq;
    }
    u64 address = 0;
    u64 size = 256;
    VkFormat format = VK_FORMAT_R32G32B32A32_SFLOAT;
    const u8* source = nullptr;
    Common::ScratchBuffer<u8> split_bytes;
    const auto find_view = [&](u64 at, u64 length) -> VkBufferView {
        for (const TexelView& entry : texel_views) {
            if (entry.address == at && entry.size == length && entry.format == format) {
                return entry.view;
            }
        }
        return VK_NULL_HANDLE;
    };
    if (texture != nullptr) {
        const VC::TextureDesc& desc = texture->desc;
        const u64 bytes =
            u64{desc.width} * VideoCore::Surface::BytesPerBlock(texture->host.pixel_format);
        format = texture->host.format;
        if (const auto it = impl.pools.find(desc.pool_serial); it != impl.pools.end() && bytes != 0) {
            const u64 guest = it->second->address + desc.pool_offset;
            source = impl.GuestPointer(guest, bytes);
            if (source == nullptr) {
                if (const VkBufferView view = find_view(guest, bytes); view != VK_NULL_HANDLE) {
                    return view;
                }
                source = impl.GuestBytes(*it->second, desc.pool_offset, bytes, split_bytes);
            }
            if (source != nullptr) {
                address = guest;
                size = bytes;
            }
        }
        if (source == nullptr) {
            NoteFallback(true, DescReason::TexelBuffer);
        }
    }
    if (const VkBufferView view = find_view(address, size); view != VK_NULL_HANDLE) {
        return view;
    }
    u8* pointer = nullptr;
    const BufferRef copy = AllocArena(size, 256, &pointer);
    if (!copy.buffer) {
        return VK_NULL_HANDLE;
    }
    if (source != nullptr) {
        std::memcpy(pointer, source, size);
    } else {
        std::memset(pointer, 0, size);
    }
    auto view = std::make_shared<vk::BufferView>(impl.device.GetLogical().CreateBufferView({
        .sType = VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .buffer = copy.buffer,
        .format = format,
        .offset = copy.offset,
        .range = size,
    }));
    const VkBufferView handle = **view;
    flight.keepalive.push_back(std::move(view));
    texel_views.push_back({address, size, format, handle});
    return handle;
}

bool DrawContext::IsBoundTarget(const Storage* storage) const {
    for (u32 i = 0; i < color_target_count; ++i) {
        if (color_targets[i].texture && color_targets[i].texture->storage.get() == storage) {
            return true;
        }
    }
    return depth_target.texture && depth_target.texture->storage.get() == storage;
}

bool DrawContext::TargetOverlapsView(const Storage& storage, const ViewKey& key) const {
    const auto overlaps = [&](const TargetBinding& target) {
        if (!target.texture || target.texture->storage.get() != &storage) {
            return false;
        }
        const u32 level = target.ref.texture.level;
        const u32 layer = target.ref.texture.layer;
        const u32 total = storage.type == VK_IMAGE_TYPE_3D
                              ? (std::max)(storage.extent.depth >> level, 1u)
                              : storage.layers;
        u32 count = target.ref.view.set_layers ? target.ref.view.nlayers : total;
        count = (std::min)((std::max)(count, 1u), total > layer ? total - layer : 1u);
        const bool levels_overlap = level >= key.base_level && level < key.base_level + key.levels;
        const bool layers_overlap = layer < key.base_layer + key.layers && key.base_layer < layer + count;
        return levels_overlap && layers_overlap;
    };
    for (u32 i = 0; i < color_target_count; ++i) {
        if (overlaps(color_targets[i])) {
            return true;
        }
    }
    return overlaps(depth_target);
}

void DrawContext::RecordFeedbackCopies(DrawPlan& plan) {
    GpuProf::Flight* const prof = plan.feedback.empty() ? nullptr : ProfFlight();
    const GpuProf::Scope prof_scope{
        prof, prof ? host->HostCmd() : vk::CommandBuffer{},
        prof ? GpuProf::Tag{.kind = GpuProf::Kind::Copy,
                            .count = static_cast<u32>(plan.feedback.size()),
                            .hash_a = GpuProf::SUB_FEEDBACK,
                            .format = static_cast<s32>(plan.feedback.front().source->host.format),
                            .width = plan.feedback.front().source->extent.width,
                            .height = plan.feedback.front().source->extent.height}
             : GpuProf::Tag{}};
    for (const DrawPlan::FeedbackCopy& copy : plan.feedback) {
        Storage& source = *copy.source;
        Storage& scratch = *copy.scratch;
        host->HostNoteTouched(copy.source);
        host->HostNoteTouched(copy.scratch);
        if (host->HostNeedsCommands(source, false)) {
            host->HostEnsureContents(source, false);
        }
        if (!source.image || !scratch.image) {
            continue;
        }
        {
            const std::array<std::pair<Storage*, VkImageLayout>, 2> layouts{{
                {&source, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL},
                {&scratch, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL},
            }};
            host->HostTransitionMany(layouts);
        }
        host->HostFlushBarrier();
        if (copy.retype_layers != 0 || copy.retype_row) {
            const u32 layers = copy.retype_row ? 1u : copy.retype_layers;
            std::array<VkImageCopy, 6> regions;
            for (u32 face = 0; face < layers; ++face) {
                regions[face] = {
                    .srcSubresource = {.aspectMask = source.aspect, .layerCount = 1},
                    .dstSubresource = {.aspectMask = scratch.aspect,
                                       .baseArrayLayer = face, .layerCount = 1},
                    .extent = {source.extent.width, copy.retype_row ? 1u : source.extent.height, 1},
                };
            }
            host->HostCmd().CopyImage(*source.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                      *scratch.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                      {regions.data(), layers});
            host->HostMarkTransferWritten();
            if (DrawResources::Scratch* record = resources.FindScratch(scratch)) {
                record->copied.Record(copy.source, this, render_target_epoch.value, {0, 1, 0, 1});
            }
            ++counters.placeholder_copies;
            continue;
        }
        const bool is_3d = source.type == VK_IMAGE_TYPE_3D;
        for (u32 level = copy.level; level < copy.level + copy.levels; ++level) {
            const VkImageSubresourceLayers subresource{
                .aspectMask = source.aspect,
                .mipLevel = level,
                .baseArrayLayer = is_3d ? 0u : copy.layer,
                .layerCount = is_3d ? 1u : copy.layers,
            };
            const VkImageCopy region{
                .srcSubresource = subresource,
                .srcOffset = {0, 0, 0},
                .dstSubresource = subresource,
                .dstOffset = {0, 0, 0},
                .extent = {(std::max)(source.extent.width >> level, 1u),
                           (std::max)(source.extent.height >> level, 1u),
                           is_3d ? (std::max)(source.extent.depth >> level, 1u) : 1u},
            };
            host->HostCmd().CopyImage(*source.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                      *scratch.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, region);
        }
        host->HostMarkTransferWritten();
        if (DrawResources::Scratch* record = resources.FindScratch(scratch)) {
            record->copied.Record(copy.source, this, render_target_epoch.value,
                                  {copy.level, copy.levels, copy.layer, copy.layers});
        }
        ++counters.feedback_copies;
        ++((source.host.depth || source.host.stencil) ? counters.feedback_depth
                                                      : counters.feedback_color);
        if (source.feedback_epoch == render_target_epoch.value) {
            ++counters.feedback_repeat;
        }
        source.feedback_epoch = render_target_epoch.value;
    }
}

void DrawContext::PruneFreshFeedback(DrawPlan& plan) {
    std::erase_if(plan.feedback, [&](const DrawPlan::FeedbackCopy& copy) {
        const DrawResources::Scratch* record = resources.FindScratch(*copy.scratch);
        if (!record ||
            !record->copied.Serves(copy.source, this, render_target_epoch.value,
                                   {copy.level, copy.levels, copy.layer, copy.layers})) {
            return false;
        }
        if (host->HostNeedsCommands(*copy.source, false)) {
            return false;
        }
        ++counters.feedback_skipped;
        return true;
    });
}

bool DrawContext::WritesOrderedPassReads(const DrawPlan& plan) const {
    if (!pass_reads.AnyOrdered()) {
        return false;
    }
    if (plan.raw_global_writes) {
        return true;
    }
    if (plan.buffer_writes &&
        std::ranges::any_of(plan.WriteSpan(), [&](const DrawPlan::RangeUse& use) {
            return use.write &&
                   pass_reads.WriteConflicts(use.pool, use.offset, use.offset + use.size);
        })) {
        return true;
    }
    return plan.image_writes &&
           std::ranges::any_of(plan.images, [&](const DrawPlan::ImageUse& use) {
               return use.write &&
                      pass_reads.WriteConflicts(use.storage, 0, PassReadTracker::WHOLE);
           });
}

void DrawContext::NotePassReads(const DrawPlan& plan) {
    if (plan.raw_global) {
        pass_reads.NoteUnknownRead();
        return;
    }
    if (pass_reads.CoversAllReads()) {
        return;
    }
    for (const DrawPlan::RangeUse& use : plan.ranges) {
        pass_reads.NoteRead(use.pool, use.offset, use.offset + use.size);
    }
    if (plan.tracked_images) {
        for (const DrawPlan::ImageUse& use : plan.images) {
            if (use.ReadNeedsTracking()) {
                pass_reads.NoteRead(use.storage, 0, PassReadTracker::WHOLE);
            }
        }
    }
}

bool DrawContext::PrepareOutsidePass(DrawPlan& plan) {
    const Common::FrameStats::Scope timing{Common::FrameStats::Cause::PreparePass};
    bool need = false;
    BreakCause cause = BreakCause::FeedbackCopy;
    if (!pass_open && pending_clears.Any()) {
        const auto storage_range = [](const Storage& st, u64& serial, u64& lo, u64& hi) {
            const Storage& base = st.scale_owner ? *st.scale_owner : st;
            serial = base.pool_serial;
            lo = base.pool_offset;
            hi = base.pool_offset + base.layout.size;
        };
        const auto target_overlaps_plan = [&](const TargetBinding& target) {
            if (!target.texture || !target.texture->storage) {
                return false;
            }
            u64 t_serial = 0, t_lo = 0, t_hi = 0;
            storage_range(*target.texture->storage, t_serial, t_lo, t_hi);
            for (const DrawPlan::ImageUse& use : plan.images) {
                if (!use.storage) {
                    continue;
                }
                u64 u_serial = 0, u_lo = 0, u_hi = 0;
                storage_range(*use.storage, u_serial, u_lo, u_hi);
                if (u_serial == t_serial && u_lo < t_hi && t_lo < u_hi) {
                    return true;
                }
            }
            return false;
        };
        bool flush_clears = !plan.feedback.empty() || target_overlaps_plan(depth_target);
        for (u32 i = 0; !flush_clears && i < color_target_count; ++i) {
            flush_clears = target_overlaps_plan(color_targets[i]);
        }
        if (flush_clears) {
            FlushPendingClears(BreakCause::FeedbackCopy);
        }
    }
    bool resolve_reports = false;
    if (host->HostReportsPending()) {
        const bool ordered = !pass_open || host->HostOrderedReportsPending();
        const bool ordered_only = pass_open;
        resolve_reports = plan.raw_global_writes || (ordered && plan.raw_global);
        const auto report_ranges = ordered ? std::span{plan.ranges} : plan.WriteSpan();
        for (const DrawPlan::RangeUse& use : report_ranges) {
            if (resolve_reports) {
                break;
            }
            if (use.write) {
                resolve_reports = host->HostReportPending(*use.pool, use.offset, use.size);
            } else if (ordered) {
                resolve_reports =
                    host->HostReportPending(*use.pool, use.offset, use.size, ordered_only);
            }
        }
        if (resolve_reports && pass_open) {
            cause = BreakCause::ReportRead;
            need = true;
        }
    }
    const u64 seq = host->HostFlight().seq;
    for (DrawPlan::ImageUse& use : plan.images) {
        Storage& s = *use.storage;
        if (use.sample_only && !use.is_storage_image && s.current_layout == use.layout &&
            !s.pending_unrestricted_formats && !use.view_format_needs_unrestricted &&
            (use.view_format == VK_FORMAT_UNDEFINED || s.FormatListAllows(use.view_format)) &&
            s.last_used_seq == seq && impl.StorageCurrent(s, seq)) {
            s.last_used_present = impl.stats.presents.load(std::memory_order_relaxed);
            continue;
        }
        bool overwrite = false;
        if (!plan.graphics && use.write_only && s.levels == 1 && s.layers == 1 &&
            s.type == VK_IMAGE_TYPE_2D && !s.sparse && !host->HostIsCpuReadablePool(s)) {
            const u64 gx = static_cast<u64>(compute_groups[0]) * compute_thread_group[0];
            const u64 gy = static_cast<u64>(compute_groups[1]) * compute_thread_group[1];
            const u64 gz = (std::max<u64>)(
                static_cast<u64>(compute_groups[2]) * compute_thread_group[2], 1);
            if (gx * gy * gz >= static_cast<u64>(s.extent.width) * s.extent.height) {
                overwrite = true;
            }
        }
        use.will_overwrite = overwrite;
        use.needs_upgrade_storage =
            use.is_storage_image && (s.usage & VK_IMAGE_USAGE_STORAGE_BIT) == 0 &&
            s.can_upgrade_storage;
        use.needs_upgrade_formats =
            s.pending_unrestricted_formats || use.view_format_needs_unrestricted ||
            (use.view_format != VK_FORMAT_UNDEFINED && !s.FormatListAllows(use.view_format));
        if ((use.needs_upgrade_storage || use.needs_upgrade_formats) && !s.image) {
            host->HostUpgradeImageCaps(s, use.needs_upgrade_storage, use.needs_upgrade_formats);
            use.needs_upgrade_storage = false;
            use.needs_upgrade_formats = false;
        }
        const bool layout_only_ready =
            use.layout_only && s.image && s.contents_valid && !s.force_upload;
        use.needs_contents =
            layout_only_ready ? false : host->HostNeedsCommands(s, use.will_overwrite);
        use.skip = !s.image;
        if (!use.skip && s.current_layout != use.layout &&
            IsFlipTargetLayout(s.current_layout) &&
            (use.layout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL ||
             use.layout == VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL)) {
            NoteFlipTarget(s.shared_from_this(), use.layout);
        }
        if (!use.skip && (use.needs_contents || s.current_layout != use.layout ||
                          use.needs_upgrade_storage || use.needs_upgrade_formats)) {
            if (!need) {
                cause = (use.needs_contents && !use.needs_upgrade_storage &&
                         !use.needs_upgrade_formats)
                            ? BreakCause::ContentsUpload
                            : BreakCause::LayoutChange;
                if (pass_open && Debug::Get().op_log &&
                    Debug::FrameSelected(impl.presents_recorded + 1)) {
                    LOG_INFO(Render_Vulkan,
                             "[nvn] pass break ({}): {}x{} format {} layout {} -> {} contents {} "
                             "origin {}",
                             BreakCauseName(cause), s.extent.width, s.extent.height,
                             static_cast<int>(s.host.format), static_cast<int>(s.current_layout),
                             static_cast<int>(use.layout), use.needs_contents,
                             static_cast<int>(s.origin));
                }
            }
            need = true;
        }
    }
    if (!need && plan.mirror_ranges) {
        for (const DrawPlan::RangeUse& use : plan.ranges) {
            if (use.pool->backing == Pool::Backing::Mirror && !use.direct_imported &&
                host->HostMirrorNeedsUpload(*use.pool, use.offset, use.size)) {
                cause = BreakCause::MirrorUpload;
                need = true;
                break;
            }
        }
    }
    if (!need && plan.raw_global) {
        for (Pool* const mp : impl.raw_table.mirror_pools) {
            if (host->HostMirrorNeedsUpload(*mp, 0, mp->size)) {
                cause = BreakCause::MirrorUpload;
                need = true;
                break;
            }
        }
    }
    if ((plan.flush_inline && !inline_updates.empty()) || !plan.uniform_copies.empty()) {
        if (!need) {
            cause = BreakCause::InlineUpdate;
        }
        need = true;
    }
    ShadowDecision shadow;
    if ((!pass_open || need) && (plan.shadow_candidates || !shadows.empty())) {
        shadow.any = true;
    } else if (plan.shadow_candidates || !shadows.empty()) {
        shadow = ClassifyShadows(plan);
        if (shadow.flush_needed || shadow.need_outside_pass) {
            if (!need) {
                cause = shadow.flush_needed ? BreakCause::ShadowAlias : BreakCause::MirrorUpload;
            }
            need = true;
        }
    }
    if (!plan.feedback.empty()) {
        if (!need && pass_open) {
            PruneFreshFeedback(plan);
        }
        if (!plan.feedback.empty()) {
            if (!need) {
                cause = BreakCause::FeedbackCopy;
            }
            need = true;
        }
    }
    if (!need && pass_open && WritesOrderedPassReads(plan)) {
        cause = BreakCause::Barrier;
        need = true;
    }
    if (need && pass_open && Debug::Tracing()) {
        ++dbg.break_reasons[BreakCauseName(cause)];
    }
    if (need && pass_open) {
        EndPass(cause);
    }
    if (!pass_open) {
        if (resolve_reports) {
            host->HostResolveCounterBatch();
        }
        if (plan.flush_inline && !inline_updates.empty()) {
            FlushInlineUpdates();
        }
        RecordFeedbackCopies(plan);
        transition_scratch.clear();
        for (DrawPlan::ImageUse& use : plan.images) {
            if (use.skip) {
                continue;
            }
            Storage& s = *use.storage;
            if (use.needs_upgrade_storage || use.needs_upgrade_formats) {
                if (!host->HostUpgradeImageCaps(s, use.needs_upgrade_storage,
                                                use.needs_upgrade_formats)) {
                    use.skip = true;
                    continue;
                }
            }
            if (use.needs_contents || use.will_overwrite) {
                const char* const caller = use.from_bindless_prime
                                               ? "BindlessPrime"
                                               : (plan.graphics ? "Draw" : "Compute");
                host->HostEnsureContents(s, use.will_overwrite, caller);
            }
            bool need_transition = true;
            if (use.sample_only) {
                if (use.layout == VK_IMAGE_LAYOUT_GENERAL &&
                    s.current_layout != VK_IMAGE_LAYOUT_GENERAL) {
                    use.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                }
                need_transition = s.current_layout != use.layout;
            }
            if (need_transition) {
                transition_scratch.emplace_back(&s, use.layout);
            }
            if (use.from_bindless_prime && (use.needs_contents || use.will_overwrite) &&
                host->HostUploadEarlySubmitDue()) {
                if (!transition_scratch.empty()) {
                    host->HostTransitionMany(transition_scratch, false);
                    transition_scratch.clear();
                }
                host->HostSubmitUploadPiece();
            }
        }
        host->HostTransitionMany(transition_scratch, false);
        mirror_upload_scratch.clear();
        if (plan.mirror_ranges) {
            for (const DrawPlan::RangeUse& use : plan.ranges) {
                if (use.pool->backing == Pool::Backing::Mirror && !use.direct_imported) {
                    FlushShadowsOverlapping(*use.pool, use.offset, use.size);
                    mirror_upload_scratch.push_back({use.pool, use.offset, use.size});
                }
            }
        }
        if (plan.raw_global) {
            for (Pool* const mp : impl.raw_table.mirror_pools) {
                FlushShadowsOverlapping(*mp, 0, mp->size);
                mirror_upload_scratch.push_back({mp, 0, mp->size});
            }
        }
        host->HostUploadRanges(mirror_upload_scratch);
        if (shadow.any) {
            ApplyShadows(plan, true);
        }
        if (!plan.uniform_copies.empty()) {
            host->HostFlushBarrier();
            for (const DrawPlan::UniformCopy& copy : plan.uniform_copies) {
                const VkBufferCopy region{
                    .srcOffset = copy.src_offset,
                    .dstOffset = copy.dst_offset,
                    .size = copy.size,
                };
                host->HostCmd().CopyBuffer(copy.src, copy.dst, region);
            }
            host->HostMarkTransferWritten();
        }
        if (plan.graphics) {
            host->HostFlushBarrier();
        } else {
            host->HostFlushBarrierBeforeDispatch();
        }
    } else {
        if (shadow.any) {
            ApplyShadows(plan, false);
        }
    }
    if (plan.buffer_writes) {
        for (const DrawPlan::RangeUse& use : plan.WriteSpan()) {
            if (!use.write) {
                continue;
            }
            InvalidateInlineUniformCopies(*use.pool, use.offset, use.size);
            pass_buffer_writes = true;
            pass_shader_writes = true;
            if (use.redirected) {
                host->HostNoteShadowedWrite(*use.pool, use.offset, use.size);
            } else if (use.direct_imported) {
                host->HostNoteDirectPoolWrite(*use.pool, use.offset, use.size);
            } else {
                if (use.pool->backing == Pool::Backing::Mirror && use.size >= (u64{1} << 20)) {
                    static std::mutex ssbo_diag_mutex;
                    static std::set<std::tuple<u64, u64, u64>> ssbo_diag_seen;
                    std::scoped_lock lock{ssbo_diag_mutex};
                    if (ssbo_diag_seen.size() < 8 &&
                        ssbo_diag_seen.emplace(use.pool->serial, use.offset, use.size).second) {
                        LOG_INFO(Render_Vulkan,
                                 "[nvn] large mirror ssbo write #{}: {} prog={:016x} "
                                 "pool={:#x} off={:#x} sz={:#x} flags={:#x}",
                                 ssbo_diag_seen.size(), plan.graphics ? "graphics" : "compute",
                                 ProfStageHash(plan.graphics ? 1u : STAGE_COMPUTE),
                                 use.pool->serial, use.offset, use.size, use.pool->flags);
                    }
                }
                host->HostNotePoolWrite(*use.pool, use.offset, use.size);
            }
        }
    }
    if (plan.image_writes) {
        pass_shader_writes = true;
        for (const DrawPlan::ImageUse& use : plan.images) {
            if (use.write && !use.skip) {
                host->HostNoteImageWrite(*use.storage);
            }
        }
    }
    if (plan.raw_global_writes) {
        pass_buffer_writes = true;
        pass_shader_writes = true;
        ClearInlineUniformCopies();
        host->HostNoteRawGlobalWrite(plan.raw_stores_written_through);
        impl.MirrorInvalidateReadOnly(plan.raw_stores_written_through);
    }
    for (const auto& [guest, bytes] : plan.gpu_written) {
        NoteGpuWrite(guest, bytes);
    }
    if (plan.graphics) {
        NotePassReads(plan);
    }
    return true;
}

void DrawContext::FinishImages(DrawPlan& plan) {
    const u64 seq = host->HostFlight().seq;
    for (const DrawPlan::ImageBinding& binding : plan.bindings) {
        VkDescriptorImageInfo& info = scratch_images[binding.index];
        const Storage& storage = *binding.texture->storage;
        ViewKey key = binding.key;
        if (!binding.is_image && storage.host.bc_standin &&
            !ViewsBcStandin(key.format, storage.host.format)) {
            key.format = StandinViewFormat(binding.texture->host, storage.host);
            key.swizzle = PackSwizzle(ComposeStandinSwizzle(TextureSwizzle(*binding.texture),
                                                          BcStandinOf(storage.host)));
        }
        VkImageView view = VK_NULL_HANDLE;
        if (storage.image && key.format != VK_FORMAT_UNDEFINED) {
            auto& cached = binding.texture->descriptor;
            if (cached.storage == &storage && cached.storage_format == storage.host.format &&
                cached.key == key) {
                if (!cached.view || cached.epoch != storage.view_epoch) {
                    cached.view = resources.GetView(*binding.texture, key);
                    cached.epoch = storage.view_epoch;
                }
                view = cached.view;
            } else {
                view = resources.GetView(*binding.texture, key);
            }
        }
        if (view) {
            info.imageView = view;
            info.imageLayout = plan.images[binding.use_index].layout;
            if (!binding.scratch && storage.scale_owner == nullptr) {
                impl.NoteUse(*binding.texture, seq);
            }
            continue;
        }
        ++counters.descriptors_unsupported;
        NoteFallback(plan.graphics, DescReason::TextureNoView);
        info.imageView = binding.is_image ? VK_NULL_HANDLE : resources.DummyView(binding.dummy_type);
        info.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    }
}

bool DrawContext::PushPlan(PipelineBase& pipe, DrawPlan& plan, VkPipelineBindPoint bind_point) {
    if (!plan.images_resolved) {
        FinishImages(plan);
    }
    vk::CommandBuffer cmd = host->HostCmd();
    if (pipe.descriptors.uses_bindless_table) {
        BindlessBind(pipe, bind_point);
    }
    if (cs_mode == CostSplit::Mode::NoBind && bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS &&
        pipe.layout) [[unlikely]] {
        if (cs_draw_index > 0 && pipe.layout == cs_pushed_layout) {
            return true;
        }
        cs_pushed_layout = pipe.layout;
    }
    const bool track = bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS && pass_open &&
                       !Debug::Get().no_state_elide;
    static_assert(Rescale::PUSH_WORDS == 6);
    PassBoundState::PushWords pushed;
    pushed.words = plan.rescale_words.Get();
    if (bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS && targets_scaled) {
        pushed.down_factor = target_scale.DownFactor();
    }
    if (pipe.descriptors.UsesPushConstants() && pipe.layout &&
        track && bound_state.TakePushConstants(pipe.descriptors.uses_render_area, pushed)) {
        ++counters.elided_push_constants;
    } else if (pipe.descriptors.UsesPushConstants() && pipe.layout) {
        using namespace Shader::Backend::SPIRV;
        const VkShaderStageFlags stage_flags = pipe.push_constant_stages;
        if (bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS) {
            struct ScalingConstants {
                std::array<u32, Rescale::PUSH_WORDS> words;
                f32 down_factor;
            };
            static_assert(RESCALING_LAYOUT_DOWN_FACTOR_OFFSET ==
                          RESCALING_LAYOUT_WORDS_OFFSET + offsetof(ScalingConstants, down_factor));
            const ScalingConstants constants{pushed.words, pushed.down_factor};
            cmd.PushConstants(pipe.layout, stage_flags, RESCALING_LAYOUT_WORDS_OFFSET,
                              sizeof(constants), &constants);
        } else {
            cmd.PushConstants(pipe.layout, stage_flags, RESCALING_LAYOUT_WORDS_OFFSET,
                              sizeof(pushed.words), pushed.words.data());
        }
        if (pipe.descriptors.uses_render_area) {
            const std::array<f32, 4> area{static_cast<f32>(framebuffer_extent.width),
                                          static_cast<f32>(framebuffer_extent.height), 0.0f, 0.0f};
            cmd.PushConstants(pipe.layout, stage_flags, RENDERAREA_LAYOUT_OFFSET, sizeof(area),
                              area.data());
        }
    }
    const bool use_template = scratch_template_ok;
    if ((!use_template && scratch_writes.empty()) || !pipe.set_layout) {
        return true;
    }
    const bool need_sigs =
        (track && (!use_template || !scratch_views.empty())) || !pipe.push_descriptors;
    bool comparable = false;
    if (need_sigs) {
        comparable = true;
        scratch_write_sigs.clear();
        for (const VkWriteDescriptorSet& write : scratch_writes) {
            comparable &= write.pTexelBufferView == nullptr;
            scratch_write_sigs.push_back(
                {write.dstBinding, static_cast<u32>(write.descriptorType), write.descriptorCount});
        }
        scratch_image_sigs.clear();
        for (const VkDescriptorImageInfo& info : scratch_images) {
            scratch_image_sigs.push_back({info.sampler, info.imageView, info.imageLayout});
        }
    }
    if (track) {
        if (use_template && scratch_views.empty()) {
            if (bound_state.TakeTemplateDescriptors(pipe.layout, scratch_buffers, scratch_images)) {
                ++counters.elided_descriptors;
                return true;
            }
        } else if (!comparable) {
            bound_state.ForgetDescriptors();
        } else if (bound_state.TakeDescriptors(pipe.layout, scratch_write_sigs, scratch_buffers,
                                               scratch_image_sigs)) {
            ++counters.elided_descriptors;
            return true;
        }
    }
    if (use_template && pipe.push_descriptors &&
        CommandStream::QueueTemplate(impl.dld, *cmd, pipe.update_template, pipe.layout,
                                     scratch_buffers, scratch_images, scratch_views)) {
        return true;
    }
    const void* template_data = use_template
                                    ? pipe.shared_layout->descriptor_scratch.Pack(
                                          scratch_buffers, scratch_images, scratch_views,
                                          scratch_template_data)
                                    : nullptr;
    if (template_data && pipe.push_descriptors) {
        const size_t bytes = scratch_buffers.size() * sizeof(VkDescriptorBufferInfo) +
                             scratch_images.size() * sizeof(VkDescriptorImageInfo) +
                             scratch_views.size() * sizeof(VkBufferView);
        CommandStream::PushTemplate(cmd, pipe.update_template, pipe.layout, 0,
                                    {static_cast<const std::byte*>(template_data), bytes});
        return true;
    }
    if (pipe.push_descriptors) {
        cmd.PushDescriptorSetKHR(bind_point, pipe.layout, 0, scratch_writes);
        return true;
    }
    DescSetSlot* cache_slot = nullptr;
    u64 cache_hash = 0;
    const u64 flight_seq = host->HostFlight().seq;
    if (comparable) {
        if (desc_set_cache.empty()) {
            desc_set_cache.resize(512);
        }
        const auto mix = [](u64 h, u64 v) noexcept {
            h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
            return h;
        };
        cache_hash = mix(0, std::bit_cast<u64>(pipe.set_layout));
        for (const PassBoundState::WriteSig& w : scratch_write_sigs) {
            cache_hash = mix(cache_hash, (static_cast<u64>(w.binding) << 32) |
                                             (static_cast<u64>(w.type) << 16) | w.count);
        }
        for (const VkDescriptorBufferInfo& b : scratch_buffers) {
            cache_hash = mix(cache_hash, std::bit_cast<u64>(b.buffer));
            cache_hash = mix(cache_hash, b.offset);
            cache_hash = mix(cache_hash, b.range);
        }
        for (const PassBoundState::ImageSig& im : scratch_image_sigs) {
            cache_hash = mix(cache_hash, std::bit_cast<u64>(im.sampler));
            cache_hash = mix(cache_hash, std::bit_cast<u64>(im.view));
            cache_hash = mix(cache_hash, static_cast<u64>(im.layout));
        }
        cache_slot = &desc_set_cache[static_cast<size_t>(cache_hash) & (desc_set_cache.size() - 1)];
        if (cache_slot->seq == flight_seq && cache_slot->hash == cache_hash &&
            cache_slot->set_layout == pipe.set_layout && cache_slot->set != VK_NULL_HANDLE &&
            cache_slot->writes == scratch_write_sigs &&
            cache_slot->buffers.size() == scratch_buffers.size() &&
            (scratch_buffers.empty() ||
             std::memcmp(cache_slot->buffers.data(), scratch_buffers.data(),
                         scratch_buffers.size() * sizeof(VkDescriptorBufferInfo)) == 0) &&
            cache_slot->images == scratch_image_sigs) {
            cmd.BindDescriptorSets(bind_point, pipe.layout, 0, std::span{&cache_slot->set, 1}, {});
            return true;
        }
    }
    const VkDescriptorSet set = AllocateSet(pipe.set_layout);
    if (!set) {
        bound_state.ForgetDescriptors();
        host->HostFailed("Draw", "descriptor set allocation failed");
        return false;
    }
    if (template_data) {
        impl.device.GetLogical().UpdateDescriptorSet(set, pipe.update_template,
                                                     template_data);
    } else {
        for (VkWriteDescriptorSet& write : scratch_writes) {
            write.dstSet = set;
        }
        impl.dld.vkUpdateDescriptorSets(impl.logical, static_cast<u32>(scratch_writes.size()),
                                        scratch_writes.data(), 0, nullptr);
    }
    if (cache_slot != nullptr) {
        cache_slot->seq = flight_seq;
        cache_slot->hash = cache_hash;
        cache_slot->set_layout = pipe.set_layout;
        cache_slot->set = set;
        cache_slot->writes = scratch_write_sigs;
        cache_slot->buffers = scratch_buffers;
        cache_slot->images = scratch_image_sigs;
    }
    cmd.BindDescriptorSets(bind_point, pipe.layout, 0, std::span{&set, 1}, {});
    return true;
}

VkDescriptorSet DrawContext::AllocateSet(VkDescriptorSetLayout layout) {
    constexpr u32 SETS_PER_POOL = 256;
    for (u32 attempt = 0; attempt < 2; ++attempt) {
        const bool fresh = !set_pool || set_pool_used >= SETS_PER_POOL;
        if (fresh) {
            set_pool = resources.AcquireDescriptorPool(SETS_PER_POOL);
            if (!set_pool) {
                return VK_NULL_HANDLE;
            }
            host->HostFlight().descriptor_pools.push_back(set_pool);
            set_pool_used = 0;
        }
        const VkDescriptorSetAllocateInfo info{
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            .pNext = nullptr,
            .descriptorPool = **set_pool,
            .descriptorSetCount = 1,
            .pSetLayouts = &layout,
        };
        VkDescriptorSet set = VK_NULL_HANDLE;
        const VkResult result = impl.dld.vkAllocateDescriptorSets(impl.logical, &info, &set);
        if (result == VK_SUCCESS) {
            ++set_pool_used;
            return set;
        }
        if (fresh || (result != VK_ERROR_OUT_OF_POOL_MEMORY && result != VK_ERROR_FRAGMENTED_POOL)) {
            return VK_NULL_HANDLE;
        }
        set_pool_used = SETS_PER_POOL;
    }
    return VK_NULL_HANDLE;
}

bool DrawContext::BindDescriptors(PipelineBase& pipe, VkPipelineBindPoint bind_point) {
    EndPass(BreakCause::Dispatch);
    DrawPlan& plan = draw_plan;
    plan.Clear();
    for (const auto& use : extra_uses) {
        plan.UseRange(use.pool, use.offset, use.size, use.write);
    }
    extra_uses.clear();
    diag_bindings = bind_point == VK_PIPELINE_BIND_POINT_COMPUTE && impl.debug_capture &&
                    CaptureWantsSampled();
    const bool built = BuildDescriptors(pipe, plan, bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS);
    diag_bindings = false;
    if (!built) {
        return false;
    }
    if (!PrepareOutsidePass(plan)) {
        return false;
    }
    return PushPlan(pipe, plan, bind_point);
}

}
