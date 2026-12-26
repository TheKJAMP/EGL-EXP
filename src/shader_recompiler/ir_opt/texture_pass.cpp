// SPDX-FileCopyrightText: Copyright 2026 Eglantine Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <map>
#include <queue>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <bit>
#include <optional>
#include "common/container/unordered_map.h"
#include <tuple>
#include <limits>
#include <boost/container/small_vector.hpp>

#include "common/logging.h"
#include "common/scope_exit.h"
#include "common/settings.h"
#include "common/env_gate.h"
#include "shader_recompiler/bindless_table.h"
#include "shader_recompiler/environment.h"
#include "shader_recompiler/frontend/ir/basic_block.h"
#include "shader_recompiler/frontend/ir/breadth_first_search.h"
#include "shader_recompiler/frontend/ir/ir_emitter.h"
#include "shader_recompiler/host_translate_info.h"
#include "shader_recompiler/ir_opt/passes.h"
#include "shader_recompiler/shader_info.h"

namespace Shader::Optimization {
namespace {
struct TextureInst {
    ConstBufferAddr cbuf;
    IR::Inst* inst;
    IR::Block* block;
};

using TextureInstVector = boost::container::small_vector<TextureInst, 24>;

const IR::Block* ConditionalHeader(const IR::Block* body) {
    const auto predecessors{body->ImmPredecessors()};
    const auto successors{body->ImmSuccessors()};
    if (predecessors.size() != 1 || successors.size() != 1) return nullptr;
    const IR::Block* const header{predecessors[0]};
    const auto targets{header->ImmSuccessors()};
    if (targets.size() != 2 || targets[0] != body || targets[1] != successors[0] ||
        targets[1]->ImmPredecessors().size() != 2 || header->empty() ||
        header->back().GetOpcode() != IR::Opcode::ConditionRef) {
        return nullptr;
    }
    return header;
}

std::pair<IR::Value, bool> Condition(IR::Value value) {
    bool negated{};
    while (const IR::Inst* inst = value.TryInstRecursive()) {
        if (inst->GetOpcode() == IR::Opcode::LogicalNot) negated = !negated;
        else if (inst->GetOpcode() != IR::Opcode::ConditionRef) break;
        value = inst->Arg(0);
    }
    return {value.Resolve(), negated};
}

std::optional<bool> KnownPredicate(IR::Value guard, IR::Value predicate) {
    const auto [condition, negated] = Condition(predicate);
    const auto match = [&](IR::Value term) -> std::optional<bool> {
        const auto [other, inverted] = Condition(term);
        if (condition == other) {
            return negated == inverted;
        }
        return std::nullopt;
    };
    if (const auto result = match(guard)) {
        return result;
    }
    const auto* inst = guard.TryInstRecursive();
    if (inst && inst->GetOpcode() == IR::Opcode::LogicalAnd) {
        if (const auto result = match(inst->Arg(0))) {
            return result;
        }
        return match(inst->Arg(1));
    }
    return std::nullopt;
}

IR::Value ResolveConditionalPhi(IR::Value value, const IR::Block* block) {
    if (!value.Resolve().IsPhi() || !(block = ConditionalHeader(block))) return value;
    const auto [condition, negated]{Condition(block->back().Arg(0))};
    boost::container::small_vector<const IR::Block*, 16> visited;
    while (value.Resolve().IsPhi() && std::ranges::find(visited, block) == visited.end()) {
        visited.push_back(block);
        const IR::Inst* const phi{value.InstRecursive()};
        const auto predecessors{block->ImmPredecessors()};
        if (predecessors.size() == 1) {
            block = predecessors[0];
            continue;
        }
        if (predecessors.size() != 2 || phi->NumArgs() != 2) break;
        const IR::Block* body{predecessors[0]};
        const IR::Block* header{ConditionalHeader(body)};
        if (header != predecessors[1]) {
            body = predecessors[1];
            header = ConditionalHeader(body);
            if (header != predecessors[0]) break;
        }
        const auto [other_condition, other_negated]{Condition(header->back().Arg(0))};
        if (condition == other_condition && (phi->PhiBlock(0) == header || phi->PhiBlock(0) == body)) {
            const IR::Block* const incoming{negated == other_negated ? body : header};
            value = phi->Arg(phi->PhiBlock(0) == incoming ? 0 : 1);
        }
        block = header;
    }
    return value;
}

IR::Value ResolveConditionalHandle(IR::Value value, const IR::Block* block) {
    value = ResolveConditionalPhi(value, block);
    const auto* inst = value.TryInstRecursive();
    if (!inst || inst->GetOpcode() != IR::Opcode::SelectU32) {
        return value;
    }
    const auto* header = ConditionalHeader(block);
    if (!header) {
        return value;
    }
    const IR::Value guard = header->back().Arg(0);
    while (inst && inst->GetOpcode() == IR::Opcode::SelectU32) {
        const auto taken = KnownPredicate(guard, inst->Arg(0));
        if (!taken) {
            break;
        }
        value = inst->Arg(*taken ? 1 : 2);
        inst = value.TryInstRecursive();
    }
    return value;
}

constexpr u32 DESCRIPTOR_SIZE = 8;
constexpr u32 DESCRIPTOR_SIZE_SHIFT = u32(std::countr_zero(DESCRIPTOR_SIZE));
constexpr u32 DESCRIPTOR_MAX_COUNT = 1024;

bool MatchSetBitIndex(const IR::U32& dynamic_offset, IR::U32& msb, u32& stride, u32& add) {
    const auto is_msb = [](const IR::Value& v) {
        return !v.IsImmediate() && v.InstRecursive()->GetOpcode() == IR::Opcode::FindUMsb32;
    };
    const auto mul_by_imm = [](const IR::Value& v, IR::Value& factor, u32& c) {
        if (v.IsImmediate()) {
            return false;
        }
        const IR::Inst* const inst{v.InstRecursive()};
        if (inst->GetOpcode() != IR::Opcode::IMul32) {
            return false;
        }
        if (inst->Arg(1).IsImmediate()) {
            factor = inst->Arg(0);
            c = inst->Arg(1).U32();
            return true;
        }
        if (inst->Arg(0).IsImmediate()) {
            factor = inst->Arg(1);
            c = inst->Arg(0).U32();
            return true;
        }
        return false;
    };
    const auto ubfe_of = [](const IR::Value& v, u32 offset, u32 count) -> IR::Inst* {
        if (v.IsImmediate()) {
            return nullptr;
        }
        const IR::Inst* const inst{v.InstRecursive()};
        if (inst->GetOpcode() != IR::Opcode::BitFieldUExtract || !inst->Arg(1).IsImmediate() ||
            !inst->Arg(2).IsImmediate() || inst->Arg(1).U32() != offset ||
            inst->Arg(2).U32() != count || inst->Arg(0).IsImmediate()) {
            return nullptr;
        }
        return inst->Arg(0).InstRecursive();
    };
    IR::Value factor;
    u32 c{};
    if (mul_by_imm(dynamic_offset, factor, c) && is_msb(factor)) {
        msb = IR::U32{factor};
        stride = c;
        add = 0;
        return c != 0 && c % 4 == 0;
    }
    if (dynamic_offset.IsImmediate()) {
        return false;
    }
    const IR::Inst* const sum{dynamic_offset.InstRecursive()};
    if (sum->GetOpcode() != IR::Opcode::IAdd32) {
        return false;
    }
    for (size_t order = 0; order < 2; ++order) {
        const IR::Value high_part{sum->Arg(order)};
        const IR::Value low_part{sum->Arg(1 - order)};
        if (high_part.IsImmediate()) {
            continue;
        }
        const IR::Inst* const shl{high_part.InstRecursive()};
        if (shl->GetOpcode() != IR::Opcode::ShiftLeftLogical32 || !shl->Arg(1).IsImmediate() ||
            shl->Arg(1).U32() != 16) {
            continue;
        }
        IR::Value hi_factor;
        u32 hi_c{};
        if (!mul_by_imm(shl->Arg(0), hi_factor, hi_c)) {
            continue;
        }
        IR::Inst* const hi_src{ubfe_of(hi_factor, 16, 16)};
        IR::Value lo_mul{low_part};
        u32 lo_add{};
        if (!low_part.IsImmediate() &&
            low_part.InstRecursive()->GetOpcode() == IR::Opcode::IAdd32) {
            const IR::Inst* const add_inst{low_part.InstRecursive()};
            if (add_inst->Arg(1).IsImmediate()) {
                lo_mul = add_inst->Arg(0);
                lo_add = add_inst->Arg(1).U32();
            } else if (add_inst->Arg(0).IsImmediate()) {
                lo_mul = add_inst->Arg(1);
                lo_add = add_inst->Arg(0).U32();
            } else {
                continue;
            }
        }
        IR::Value lo_factor;
        u32 lo_c{};
        if (!mul_by_imm(lo_mul, lo_factor, lo_c)) {
            continue;
        }
        IR::Inst* const lo_src{ubfe_of(lo_factor, 0, 16)};
        if (hi_src == nullptr || hi_src != lo_src || hi_c != lo_c || hi_c == 0 || hi_c % 4 != 0 ||
            hi_src->GetOpcode() != IR::Opcode::FindUMsb32) {
            continue;
        }
        msb = IR::U32{IR::Value{hi_src}};
        stride = hi_c;
        add = lo_add;
        return true;
    }
    return false;
}

std::optional<u32> DescriptorStrideShift(const IR::U32& dynamic_offset) {
    const IR::Inst* const inst = dynamic_offset.InstRecursive();
    if (!inst) {
        return std::nullopt;
    }
    u32 shift{};
    if (inst->GetOpcode() == IR::Opcode::ShiftLeftLogical32 && inst->Arg(1).IsImmediate()) {
        shift = inst->Arg(1).U32();
    } else if (inst->GetOpcode() == IR::Opcode::IMul32) {
        const IR::Value stride = inst->Arg(1).IsImmediate() ? inst->Arg(1) : inst->Arg(0);
        if (!stride.IsImmediate() || !std::has_single_bit(stride.U32())) {
            return std::nullopt;
        }
        shift = static_cast<u32>(std::countr_zero(stride.U32()));
    }
    if (shift < DESCRIPTOR_SIZE_SHIFT || shift >= 31) {
        return std::nullopt;
    }
    return shift;
}

u32 DynamicDescriptorSizeShift(const IR::U32& dynamic_offset) {
    return DescriptorStrideShift(dynamic_offset).value_or(DESCRIPTOR_SIZE_SHIFT);
}

u32 DynamicDescriptorCount(u32 base_offset, u32 size_shift, u32 max_descriptors) {
    auto const descriptor_limit = (std::max)(1U, max_descriptors);
    auto const max_cbuf_bytes = 16 * descriptor_limit;
    if (size_shift >= 31 || base_offset >= max_cbuf_bytes)
        return 1;
    auto const stride = 1U << size_shift;
    auto const available = max_cbuf_bytes - base_offset;
    if (available < DESCRIPTOR_SIZE)
        return 1;
    auto const available_count = 1U + (available - DESCRIPTOR_SIZE) / stride;
    return std::min(descriptor_limit, available_count);
}

u32 SaturatingSub(u32 lhs, u32 rhs) {
    return lhs > rhs ? lhs - rhs : 0;
}

template <typename T>
[[nodiscard]] u32 StaticDescriptorCount(T const& descriptors) noexcept {
    return std::accumulate(descriptors.cbegin(), descriptors.cend(), 0U, [](auto const& acc, auto const& e) {
        return acc + (e.count <= 1 ? e.count : 0);
    });
}

u32 DynamicSampledTextureCap(const Info& info, const HostTranslateInfo& host_info, u32 dynamic_arrays) {
    auto const sampled_limit = (std::max)(1U, std::min(host_info.max_per_stage_descriptor_sampled_images,
                                                       host_info.max_descriptor_set_sampled_images));
    auto const resource_limit = (std::max)(1U, host_info.max_per_stage_resources);
    if (dynamic_arrays > 0) {
        auto const sampled_static_count = StaticDescriptorCount(info.texture_buffer_descriptors) + StaticDescriptorCount(info.texture_descriptors);
        auto const resource_static_count =
            NumDescriptors(info.constant_buffer_descriptors)
            + NumDescriptors(info.storage_buffers_descriptors)
            + sampled_static_count + NumDescriptors(info.image_buffer_descriptors)
            + NumDescriptors(info.image_descriptors);
        auto const sampled_budget = SaturatingSub(sampled_limit, sampled_static_count);
        auto const resource_budget = SaturatingSub(resource_limit, resource_static_count);
        auto const sampled_cap = sampled_budget / dynamic_arrays;
        auto const resource_cap = resource_budget / dynamic_arrays;
        return (std::max)(1U, (std::min)(sampled_cap, resource_cap));
    }
    return (std::min)({DESCRIPTOR_MAX_COUNT, sampled_limit, resource_limit});
}

IR::Opcode IndexedInstruction(const IR::Inst& inst) {
    switch (inst.GetOpcode()) {
    case IR::Opcode::BindlessImageSampleImplicitLod:
    case IR::Opcode::BoundImageSampleImplicitLod:
        return IR::Opcode::ImageSampleImplicitLod;
    case IR::Opcode::BoundImageSampleExplicitLod:
    case IR::Opcode::BindlessImageSampleExplicitLod:
        return IR::Opcode::ImageSampleExplicitLod;
    case IR::Opcode::BoundImageSampleDrefImplicitLod:
    case IR::Opcode::BindlessImageSampleDrefImplicitLod:
        return IR::Opcode::ImageSampleDrefImplicitLod;
    case IR::Opcode::BoundImageSampleDrefExplicitLod:
    case IR::Opcode::BindlessImageSampleDrefExplicitLod:
        return IR::Opcode::ImageSampleDrefExplicitLod;
    case IR::Opcode::BindlessImageGather:
    case IR::Opcode::BoundImageGather:
        return IR::Opcode::ImageGather;
    case IR::Opcode::BindlessImageGatherDref:
    case IR::Opcode::BoundImageGatherDref:
        return IR::Opcode::ImageGatherDref;
    case IR::Opcode::BindlessImageFetch:
    case IR::Opcode::BoundImageFetch:
        return IR::Opcode::ImageFetch;
    case IR::Opcode::BoundImageQueryDimensions:
    case IR::Opcode::BindlessImageQueryDimensions:
        return IR::Opcode::ImageQueryDimensions;
    case IR::Opcode::BoundImageQueryLod:
    case IR::Opcode::BindlessImageQueryLod:
        return IR::Opcode::ImageQueryLod;
    case IR::Opcode::BoundImageGradient:
    case IR::Opcode::BindlessImageGradient:
        return IR::Opcode::ImageGradient;
    case IR::Opcode::BoundImageRead:
    case IR::Opcode::BindlessImageRead:
        return IR::Opcode::ImageRead;
    case IR::Opcode::BoundImageWrite:
    case IR::Opcode::BindlessImageWrite:
        return IR::Opcode::ImageWrite;
    case IR::Opcode::BoundImageAtomicIAdd32:
    case IR::Opcode::BindlessImageAtomicIAdd32:
        return IR::Opcode::ImageAtomicIAdd32;
    case IR::Opcode::BoundImageAtomicSMin32:
    case IR::Opcode::BindlessImageAtomicSMin32:
        return IR::Opcode::ImageAtomicSMin32;
    case IR::Opcode::BoundImageAtomicUMin32:
    case IR::Opcode::BindlessImageAtomicUMin32:
        return IR::Opcode::ImageAtomicUMin32;
    case IR::Opcode::BoundImageAtomicSMax32:
    case IR::Opcode::BindlessImageAtomicSMax32:
        return IR::Opcode::ImageAtomicSMax32;
    case IR::Opcode::BoundImageAtomicUMax32:
    case IR::Opcode::BindlessImageAtomicUMax32:
        return IR::Opcode::ImageAtomicUMax32;
    case IR::Opcode::BoundImageAtomicInc32:
    case IR::Opcode::BindlessImageAtomicInc32:
        return IR::Opcode::ImageAtomicInc32;
    case IR::Opcode::BoundImageAtomicDec32:
    case IR::Opcode::BindlessImageAtomicDec32:
        return IR::Opcode::ImageAtomicDec32;
    case IR::Opcode::BoundImageAtomicAnd32:
    case IR::Opcode::BindlessImageAtomicAnd32:
        return IR::Opcode::ImageAtomicAnd32;
    case IR::Opcode::BoundImageAtomicOr32:
    case IR::Opcode::BindlessImageAtomicOr32:
        return IR::Opcode::ImageAtomicOr32;
    case IR::Opcode::BoundImageAtomicXor32:
    case IR::Opcode::BindlessImageAtomicXor32:
        return IR::Opcode::ImageAtomicXor32;
    case IR::Opcode::BoundImageAtomicExchange32:
    case IR::Opcode::BindlessImageAtomicExchange32:
        return IR::Opcode::ImageAtomicExchange32;
    default:
        return IR::Opcode::Void;
    }
}

bool IsStorageImageOpcode(IR::Opcode opcode) {
    switch (opcode) {
    case IR::Opcode::ImageRead:
    case IR::Opcode::ImageAtomicIAdd32:
    case IR::Opcode::ImageAtomicSMin32:
    case IR::Opcode::ImageAtomicUMin32:
    case IR::Opcode::ImageAtomicSMax32:
    case IR::Opcode::ImageAtomicUMax32:
    case IR::Opcode::ImageAtomicInc32:
    case IR::Opcode::ImageAtomicDec32:
    case IR::Opcode::ImageAtomicAnd32:
    case IR::Opcode::ImageAtomicOr32:
    case IR::Opcode::ImageAtomicXor32:
    case IR::Opcode::ImageAtomicExchange32:
    case IR::Opcode::ImageWrite:
        return true;
    default:
        return false;
    }
}

u32 DynamicSampledTextureArrayCount(const TextureInstVector& to_replace) {
    u32 count{};
    for (const TextureInst& inst : to_replace) {
        const auto flags{inst.inst->Flags<IR::TextureInstInfo>()};
        if (inst.cbuf.count > 1 && !IsStorageImageOpcode(IndexedInstruction(*inst.inst)) &&
            flags.type != TextureType::Buffer) {
            ++count;
        }
    }
    return count;
}

bool IsBindless(const IR::Inst& inst) {
    switch (inst.GetOpcode()) {
    case IR::Opcode::BindlessImageSampleImplicitLod:
    case IR::Opcode::BindlessImageSampleExplicitLod:
    case IR::Opcode::BindlessImageSampleDrefImplicitLod:
    case IR::Opcode::BindlessImageSampleDrefExplicitLod:
    case IR::Opcode::BindlessImageGather:
    case IR::Opcode::BindlessImageGatherDref:
    case IR::Opcode::BindlessImageFetch:
    case IR::Opcode::BindlessImageQueryDimensions:
    case IR::Opcode::BindlessImageQueryLod:
    case IR::Opcode::BindlessImageGradient:
    case IR::Opcode::BindlessImageRead:
    case IR::Opcode::BindlessImageWrite:
    case IR::Opcode::BindlessImageAtomicIAdd32:
    case IR::Opcode::BindlessImageAtomicSMin32:
    case IR::Opcode::BindlessImageAtomicUMin32:
    case IR::Opcode::BindlessImageAtomicSMax32:
    case IR::Opcode::BindlessImageAtomicUMax32:
    case IR::Opcode::BindlessImageAtomicInc32:
    case IR::Opcode::BindlessImageAtomicDec32:
    case IR::Opcode::BindlessImageAtomicAnd32:
    case IR::Opcode::BindlessImageAtomicOr32:
    case IR::Opcode::BindlessImageAtomicXor32:
    case IR::Opcode::BindlessImageAtomicExchange32:
        return true;
    case IR::Opcode::BoundImageSampleImplicitLod:
    case IR::Opcode::BoundImageSampleExplicitLod:
    case IR::Opcode::BoundImageSampleDrefImplicitLod:
    case IR::Opcode::BoundImageSampleDrefExplicitLod:
    case IR::Opcode::BoundImageGather:
    case IR::Opcode::BoundImageGatherDref:
    case IR::Opcode::BoundImageFetch:
    case IR::Opcode::BoundImageQueryDimensions:
    case IR::Opcode::BoundImageQueryLod:
    case IR::Opcode::BoundImageGradient:
    case IR::Opcode::BoundImageRead:
    case IR::Opcode::BoundImageWrite:
    case IR::Opcode::BoundImageAtomicIAdd32:
    case IR::Opcode::BoundImageAtomicSMin32:
    case IR::Opcode::BoundImageAtomicUMin32:
    case IR::Opcode::BoundImageAtomicSMax32:
    case IR::Opcode::BoundImageAtomicUMax32:
    case IR::Opcode::BoundImageAtomicInc32:
    case IR::Opcode::BoundImageAtomicDec32:
    case IR::Opcode::BoundImageAtomicAnd32:
    case IR::Opcode::BoundImageAtomicOr32:
    case IR::Opcode::BoundImageAtomicXor32:
    case IR::Opcode::BoundImageAtomicExchange32:
        return false;
    default:
        throw InvalidArgument("Invalid opcode {}", inst.GetOpcode());
    }
}

bool IsTextureInstruction(const IR::Inst& inst) {
    return IndexedInstruction(inst) != IR::Opcode::Void;
}

static inline u32 ReadCbufCached(Environment& env, u32 index, u32 offset) {
    const CbufWordKey k{index, offset};
    if (auto it = env.cbuf_word_cache.find(k); it != env.cbuf_word_cache.end())
        return it->second;
    const u32 v = env.ReadCbufValue(index, offset);
    env.cbuf_word_cache.emplace(k, v);
    return v;
}

static inline u32 GetTextureHandleCached(Environment& env, const ConstBufferAddr& cbuf) {
    const HandleKey hk{cbuf.index, cbuf.offset, cbuf.shift_left, cbuf.secondary_index, cbuf.secondary_offset, cbuf.secondary_shift_left, cbuf.count, cbuf.has_secondary};
    if (auto it = env.handle_cache.find(hk); it != env.handle_cache.end())
        return it->second;
    const u32 sec_idx = cbuf.has_secondary ? cbuf.secondary_index  : cbuf.index;
    const u32 sec_off = cbuf.has_secondary ? cbuf.secondary_offset : cbuf.offset;
    const u32 lhs = ReadCbufCached(env, cbuf.index, cbuf.offset) << cbuf.shift_left;
    const u32 rhs = ReadCbufCached(env, sec_idx, sec_off) << cbuf.secondary_shift_left;
    const u32 handle = lhs | rhs;
    env.handle_cache.emplace(hk, handle);
    return handle;
}

static inline TextureType ReadTextureTypeCached(Environment& env, const ConstBufferAddr& cbuf) {
    if (cbuf.handle_program != ~0U) return TextureType::Color2D;
    return env.ReadTextureType(GetTextureHandleCached(env, cbuf));
}
static inline bool IsTextureTypeCached(Environment& env, const ConstBufferAddr& cbuf,
                                       TextureType type) {
    if (cbuf.handle_program != ~0U) return type == TextureType::Color2D;
    return env.IsTextureType(GetTextureHandleCached(env, cbuf), type);
}
static inline TexturePixelFormat ReadTexturePixelFormatCached(Environment& env,
                                                                const ConstBufferAddr& cbuf) {
    if (cbuf.handle_program != ~0U) return TexturePixelFormat::A8B8G8R8_UNORM;
    return env.ReadTexturePixelFormat(GetTextureHandleCached(env, cbuf));
}
static inline bool IsTexturePixelFormatIntegerCached(Environment& env,
                                                        const ConstBufferAddr& cbuf) {
    if (cbuf.handle_program != ~0U) return false;
    return env.IsTexturePixelFormatInteger(GetTextureHandleCached(env, cbuf));
}

std::optional<ConstBufferAddr> Track(const IR::Value& value, Environment& env, const HostTranslateInfo& host_info, const IR::Block* block);
static inline std::optional<ConstBufferAddr> TrackCached(const IR::Value& v, Environment& env, const HostTranslateInfo& host_info, const IR::Block* block) {
    if (const IR::Inst* key = v.TryInstRecursive()) {
        if (auto it = env.track_cache.find(key); it != env.track_cache.end()) return it->second;
        auto found = Track(v, env, host_info, block);
        if (found) env.track_cache.emplace(key, *found);
        return found;
    }
    return Track(v, env, host_info, block);
}

std::optional<ConstBufferAddr> TryGetConstBuffer(const IR::Inst* inst, Environment& env, const HostTranslateInfo& host_info, const IR::Block* block);

bool IsMemoryLoad(IR::Opcode opcode) {
    switch (opcode) {
    case IR::Opcode::LoadGlobalU8: case IR::Opcode::LoadGlobalS8: case IR::Opcode::LoadGlobalU16:
    case IR::Opcode::LoadGlobalS16: case IR::Opcode::LoadGlobal32: case IR::Opcode::LoadGlobal64:
    case IR::Opcode::LoadGlobal128: case IR::Opcode::LoadStorageU8: case IR::Opcode::LoadStorageS8:
    case IR::Opcode::LoadStorageU16: case IR::Opcode::LoadStorageS16: case IR::Opcode::LoadStorage32:
    case IR::Opcode::LoadStorage64: case IR::Opcode::LoadStorage128: case IR::Opcode::LoadLocal:
    case IR::Opcode::LoadSharedU8: case IR::Opcode::LoadSharedS8: case IR::Opcode::LoadSharedU16:
    case IR::Opcode::LoadSharedS16: case IR::Opcode::LoadSharedU32: case IR::Opcode::LoadSharedU64:
    case IR::Opcode::LoadSharedU128:
        return true;
    default:
        return false;
    }
}

bool IsFloatValue(const IR::Inst& inst) {
    constexpr IR::Type floats{IR::Type::F16 | IR::Type::F32 | IR::Type::F64 | IR::Type::F16x2 |
                              IR::Type::F16x3 | IR::Type::F16x4 | IR::Type::F32x2 |
                              IR::Type::F32x3 | IR::Type::F32x4 | IR::Type::F64x2 |
                              IR::Type::F64x3 | IR::Type::F64x4};
    return (inst.Type() & floats) != IR::Type::Void;
}

bool ReadsCbufAtDynamicOffset(const IR::Value& value) {
    const IR::Value resolved{value.Resolve()};
    if (resolved.IsImmediate()) {
        return false;
    }
    const IR::Inst* const inst{resolved.InstRecursive()};
    return inst->GetOpcode() == IR::Opcode::GetCbufU32 && !inst->Arg(1).Resolve().IsImmediate();
}

std::optional<ConstBufferAddr> Track(const IR::Value& value, Environment& env, const HostTranslateInfo& host_info, const IR::Block* block) {
    const IR::Value start{ResolveConditionalHandle(value, block)};
    if (start.IsImmediate()) {
        return std::nullopt;
    }
    std::unordered_set<const IR::Inst*> visited;
    std::queue<const IR::Inst*> queue;
    queue.push(start.InstRecursive());
    visited.insert(start.InstRecursive());
    while (!queue.empty()) {
        const IR::Inst* const inst{queue.front()};
        queue.pop();
        if (const std::optional result = TryGetConstBuffer(inst, env, host_info, block)) {
            return result;
        }
        if (inst->GetOpcode() == IR::Opcode::BitwiseOr32 &&
            (ReadsCbufAtDynamicOffset(inst->Arg(0)) || ReadsCbufAtDynamicOffset(inst->Arg(1)))) {
            return std::nullopt;
        }
        if (IsMemoryLoad(inst->GetOpcode())) {
            continue;
        }
        if (IsTextureInstruction(*inst) || IsFloatValue(*inst)) {
            continue;
        }
        for (size_t arg = inst->NumArgs(); arg--;) {
            const IR::Value arg_value{ResolveConditionalHandle(inst->Arg(arg), block)};
            if (arg_value.IsImmediate()) {
                continue;
            }
            const IR::Inst* const arg_inst{arg_value.InstRecursive()};
            if (visited.insert(arg_inst).second) {
                queue.push(arg_inst);
            }
        }
    }
    return std::nullopt;
}

thread_local IR::Opcode g_handle_failure{IR::Opcode::Void};

bool IsUndefined(IR::Opcode opcode) {
    return opcode == IR::Opcode::UndefU1 || opcode == IR::Opcode::UndefU8 ||
           opcode == IR::Opcode::UndefU16 || opcode == IR::Opcode::UndefU32 ||
           opcode == IR::Opcode::UndefU64;
}

thread_local std::unordered_map<const IR::Inst*, u32> g_handle_slots;
thread_local u32 g_handle_slot_count{};
thread_local int g_handle_depth{};

thread_local bool g_handle_index_allowed{};
thread_local IR::Value g_handle_index{};
thread_local int g_handle_load_depth{};
thread_local int g_handle_scaled{};

class Dominance {
public:
    explicit Dominance(const IR::Program& program) : order{program.post_order_blocks} {
        for (size_t number = 0; number < order.size(); ++number) {
            numbers.emplace(order[number], number);
            for (const IR::Inst& inst : order[number]->Instructions()) {
                blocks.emplace(&inst, order[number]);
            }
        }
        idom.assign(order.size(), NONE);
        if (order.empty()) {
            return;
        }
        const size_t entry{order.size() - 1};
        idom[entry] = entry;
        const auto intersect = [this](size_t lhs, size_t rhs) {
            while (lhs != rhs) {
                while (lhs < rhs) lhs = idom[lhs];
                while (rhs < lhs) rhs = idom[rhs];
            }
            return lhs;
        };
        for (bool changed = true; changed;) {
            changed = false;
            for (size_t number = entry; number-- > 0;) {
                size_t dominator{NONE};
                for (const IR::Block* const predecessor : order[number]->ImmPredecessors()) {
                    const auto it{numbers.find(predecessor)};
                    if (it == numbers.end() || idom[it->second] == NONE) {
                        continue;
                    }
                    dominator = dominator == NONE ? it->second : intersect(it->second, dominator);
                }
                if (dominator != idom[number]) {
                    idom[number] = dominator;
                    changed = true;
                }
            }
        }
    }
    [[nodiscard]] bool Dominates(const IR::Inst* def, const IR::Inst* use) const {
        const auto def_block{blocks.find(def)};
        const auto use_block{blocks.find(use)};
        if (def_block == blocks.end() || use_block == blocks.end()) {
            return false;
        }
        if (def_block->second == use_block->second) {
            for (const IR::Inst& inst : def_block->second->Instructions()) {
                if (&inst == def) return true;
                if (&inst == use) return false;
            }
            return false;
        }
        const size_t target{numbers.at(def_block->second)};
        for (size_t number = numbers.at(use_block->second); idom[number] != NONE;) {
            if (idom[number] == number) {
                return false;
            }
            number = idom[number];
            if (number == target) {
                return true;
            }
        }
        return false;
    }
private:
    static constexpr size_t NONE{~size_t{0}};
    const IR::BlockList& order;
    std::unordered_map<const IR::Block*, size_t> numbers;
    std::unordered_map<const IR::Inst*, const IR::Block*> blocks;
    std::vector<size_t> idom;
};


thread_local const IR::Program* g_program{};
thread_local std::optional<Dominance> g_dominance;

IR::Value ThroughPhis(const IR::Value& value) {
    const IR::Value start{value.Resolve()};
    std::optional<IR::Value> leaf;
    std::unordered_set<const IR::Inst*> visited;
    std::vector<IR::Value> pending{start};
    while (!pending.empty()) {
        const IR::Value current{pending.back().Resolve()};
        pending.pop_back();
        if (!current.IsImmediate() && current.InstRecursive()->GetOpcode() == IR::Opcode::Phi) {
            const IR::Inst* const phi{current.InstRecursive()};
            if (visited.insert(phi).second) {
                for (size_t arg = 0; arg < phi->NumArgs(); ++arg) {
                    pending.push_back(phi->Arg(arg));
                }
            }
            continue;
        }
        if (leaf && !(*leaf == current)) {
            return start;
        }
        leaf = current;
    }
    return leaf ? *leaf : start;
}
std::pair<const IR::Inst*, u32> SharedAddress(const IR::Value& address) {
    const IR::Value value{ThroughPhis(address)};
    if (value.IsImmediate()) {
        return {nullptr, value.U32()};
    }
    const IR::Inst* const inst{value.InstRecursive()};
    if (inst->GetOpcode() == IR::Opcode::IAdd32) {
        const IR::Value lhs{ThroughPhis(inst->Arg(0))};
        const IR::Value rhs{ThroughPhis(inst->Arg(1))};
        if (rhs.IsImmediate() && !lhs.IsImmediate()) {
            return {lhs.InstRecursive(), rhs.U32()};
        }
        if (lhs.IsImmediate() && !rhs.IsImmediate()) {
            return {rhs.InstRecursive(), lhs.U32()};
        }
    }
    return {inst, 0};
}
std::optional<IR::Value> SpilledWord(const IR::Inst& load) {
    if (g_program == nullptr) {
        return std::nullopt;
    }
    const auto [base, offset]{SharedAddress(load.Arg(0))};
    const IR::Inst* store{};
    for (const IR::Block* const block : g_program->post_order_blocks) {
        for (const IR::Inst& inst : block->Instructions()) {
            switch (inst.GetOpcode()) {
            case IR::Opcode::WriteSharedU32: {
                const auto [write_base, write_offset]{SharedAddress(inst.Arg(0))};
                if (write_base != base) {
                    return std::nullopt;
                }
                if (write_offset == offset) {
                    if (store != nullptr) {
                        return std::nullopt;
                    }
                    store = &inst;
                } else if (write_offset - offset + 3 < 7) {
                    return std::nullopt;
                }
                break;
            }
            case IR::Opcode::WriteSharedU8:
            case IR::Opcode::WriteSharedU16:
            case IR::Opcode::WriteSharedU64:
            case IR::Opcode::WriteSharedU128:
            case IR::Opcode::SharedAtomicIAdd32:
            case IR::Opcode::SharedAtomicSMin32:
            case IR::Opcode::SharedAtomicUMin32:
            case IR::Opcode::SharedAtomicSMax32:
            case IR::Opcode::SharedAtomicUMax32:
            case IR::Opcode::SharedAtomicInc32:
            case IR::Opcode::SharedAtomicDec32:
            case IR::Opcode::SharedAtomicAnd32:
            case IR::Opcode::SharedAtomicOr32:
            case IR::Opcode::SharedAtomicXor32:
            case IR::Opcode::SharedAtomicExchange32:
            case IR::Opcode::SharedAtomicExchange64:
            case IR::Opcode::SharedAtomicExchange32x2:
                return std::nullopt;
            default:
                break;
            }
        }
    }
    if (store == nullptr) {
        return std::nullopt;
    }
    if (!g_dominance) {
        g_dominance.emplace(*g_program);
    }
    if (!g_dominance->Dominates(store, &load)) {
        return std::nullopt;
    }
    return store->Arg(1);
}

bool BuildHandleNode(const IR::Value& value, std::vector<u32>& code, int& budget,
                     const IR::Block* block);
bool BuildHandleProgram(const IR::Value& value, std::vector<u32>& code, int& budget,
                        const IR::Block* block) {
    using Op = HandleOp;
    if (value.IsImmediate()) {
        return BuildHandleNode(value, code, budget, block);
    }
    const bool outermost = g_handle_depth++ == 0;
    if (outermost) {
        g_handle_slots.clear();
        g_handle_slot_count = 0;
    }
    SCOPE_EXIT {
        --g_handle_depth;
        if (outermost) {
            g_handle_slots.clear();
            g_handle_slot_count = 0;
        }
    };
    const IR::Inst* const inst{value.InstRecursive()};
    bool result;
    if (const auto it = g_handle_slots.find(inst); it != g_handle_slots.end()) {
        if (it->second == ~0U) {
            g_handle_failure = IR::Opcode::Phi;
            result = false;
        } else {
            code.push_back(static_cast<u32>(Op::Load));
            code.push_back(it->second);
            result = true;
        }
    } else {
        g_handle_slots.emplace(inst, ~0U);
        const size_t start = code.size();
        const u32 first_slot = g_handle_slot_count;
        const IR::Value index_before{g_handle_index};
        result = BuildHandleNode(value, code, budget, block);
        g_handle_slots.erase(inst);
        if (!result) {
            g_handle_index = index_before;
            code.resize(start);
            std::erase_if(g_handle_slots, [first_slot](const auto& entry) {
                return entry.second != ~0U && entry.second >= first_slot;
            });
            g_handle_slot_count = first_slot;
        }
        if (result && inst->UseCount() > 1 && g_handle_slots.size() < 256) {
            const u32 slot = g_handle_slot_count++;
            g_handle_slots.emplace(inst, slot);
            code.push_back(static_cast<u32>(Op::Tee));
            code.push_back(slot);
        }
    }
    return result;
}
bool BuildHandleNode(const IR::Value& value, std::vector<u32>& code, int& budget,
                     const IR::Block* block) {
    if (--budget < 0) {
        return false;
    }
    using Op = HandleOp;
    const auto emit = [&](Op op) { code.push_back(static_cast<u32>(op)); };
    if (value.IsImmediate()) {
        emit(Op::Immediate);
        code.push_back(value.Type() == IR::Type::U1 ? (value.U1() ? 1U : 0U) : value.U32());
        return true;
    }
    const IR::Inst* const inst{value.InstRecursive()};
    const auto build = [&](size_t arg) { return BuildHandleProgram(inst->Arg(arg), code, budget, block); };
    const auto binary = [&](Op op) {
        if (!build(0) || !build(1)) return false;
        emit(op);
        return true;
    };
    const auto unary = [&](Op op) {
        if (!build(0)) return false;
        emit(op);
        return true;
    };
    const auto load_word = [&](const IR::Inst* source, u32 extra) {
        const auto add_extra = [&] {
            if (extra != 0) {
                emit(Op::Immediate);
                code.push_back(extra);
                emit(Op::Add);
            }
        };
        const auto address = [&](const IR::Value& offset) {
            const bool allowed{g_handle_index_allowed};
            const int scaled{g_handle_scaled};
            g_handle_index_allowed = allowed && g_handle_load_depth == 0;
            g_handle_scaled = 0;
            ++g_handle_load_depth;
            const bool built{BuildHandleProgram(offset, code, budget, block)};
            --g_handle_load_depth;
            g_handle_scaled = scaled;
            g_handle_index_allowed = allowed;
            return built;
        };
        const auto index_word = [&] {
            if (!g_handle_index_allowed || g_handle_load_depth == 0 || g_handle_scaled == 0 ||
                (!g_handle_index.IsEmpty() && g_handle_index.InstRecursive() != inst)) {
                return false;
            }
            g_handle_index = IR::Value{const_cast<IR::Inst*>(inst)};
            emit(Op::Index);
            return true;
        };
        switch (source->GetOpcode()) {
        case IR::Opcode::GetCbufU32:
        case IR::Opcode::GetCbufU32x2: {
            const IR::Value index{source->Arg(0)};
            const IR::Value offset{source->Arg(1)};
            if (!index.IsImmediate()) return false;
            if (offset.IsImmediate()) {
                emit(Op::Cbuf);
                code.push_back(index.U32());
                code.push_back(offset.U32() + extra);
                return true;
            }
            if (!address(offset)) return index_word();
            add_extra();
            emit(Op::CbufDynamic);
            code.push_back(index.U32());
            return true;
        }
        case IR::Opcode::LoadStorage32:
        case IR::Opcode::LoadStorage64:
        case IR::Opcode::LoadStorage128: {
            const IR::Value binding{source->Arg(0)};
            if (!binding.IsImmediate()) return false;
            if (!address(source->Arg(1))) return index_word();
            add_extra();
            emit(Op::Storage);
            code.push_back(binding.U32());
            return true;
        }
        default:
            return false;
        }
    };
    switch (inst->GetOpcode()) {
    case IR::Opcode::Identity:
    case IR::Opcode::ConditionRef:
    case IR::Opcode::ShuffleIndex:
    case IR::Opcode::VoteAny:
    case IR::Opcode::VoteAll:
        return build(0);
    case IR::Opcode::GetCbufU32:
    case IR::Opcode::LoadStorage32:
        return load_word(inst, 0);
    case IR::Opcode::CompositeExtractU32x2:
    case IR::Opcode::CompositeExtractU32x3:
    case IR::Opcode::CompositeExtractU32x4: {
        const IR::Value element{inst->Arg(1)};
        if (!element.IsImmediate() || inst->Arg(0).IsImmediate()) {
            g_handle_failure = inst->GetOpcode();
            return false;
        }
        return load_word(inst->Arg(0).InstRecursive(), element.U32() * 4);
    }
    case IR::Opcode::Phi: {
        const IR::Value resolved{ResolveConditionalHandle(value, block)};
        if (resolved.IsImmediate() || resolved.InstRecursive() != inst) {
            return BuildHandleProgram(resolved, code, budget, block);
        }
        std::optional<size_t> chosen;
        for (size_t arg = 0; arg < inst->NumArgs(); ++arg) {
            const IR::Value incoming{inst->Arg(arg)};
            if (!incoming.IsImmediate() && IsUndefined(incoming.InstRecursive()->GetOpcode())) {
                continue;
            }
            IR::Value probe{incoming};
            bool shuffled = false;
            for (int depth = 0; depth < 8 && !probe.IsImmediate(); ++depth) {
                const IR::Inst* const probe_inst{probe.InstRecursive()};
                if (probe_inst->GetOpcode() == IR::Opcode::ShuffleIndex) {
                    shuffled = true;
                    break;
                }
                if (probe_inst->GetOpcode() != IR::Opcode::Identity) break;
                probe = probe_inst->Arg(0);
            }
            if (!chosen || shuffled) chosen = arg;
        }
        if (chosen && build(*chosen)) {
            return true;
        }
        for (size_t arg = 0; arg < inst->NumArgs(); ++arg) {
            const IR::Value incoming{inst->Arg(arg)};
            if (arg == chosen || (!incoming.IsImmediate() && IsUndefined(incoming.InstRecursive()->GetOpcode()))) {
                continue;
            }
            if (build(arg)) {
                return true;
            }
        }
        return false;
    }
    case IR::Opcode::IAdd32: return binary(Op::Add);
    case IR::Opcode::ISub32: return binary(Op::Sub);
    case IR::Opcode::IMul32:
    case IR::Opcode::ShiftLeftLogical32: {
        const bool is_shift{inst->GetOpcode() == IR::Opcode::ShiftLeftLogical32};
        const bool scaled{inst->Arg(1).IsImmediate() || (!is_shift && inst->Arg(0).IsImmediate())};
        g_handle_scaled += scaled ? 1 : 0;
        const bool built{build(0) && build(1)};
        g_handle_scaled -= scaled ? 1 : 0;
        if (!built) return false;
        emit(is_shift ? Op::Shl : Op::Mul);
        return true;
    }
    case IR::Opcode::BitwiseAnd32: return binary(Op::And);
    case IR::Opcode::BitwiseOr32: return binary(Op::Or);
    case IR::Opcode::BitwiseXor32: return binary(Op::Xor);
    case IR::Opcode::ShiftRightLogical32: return binary(Op::Shr);
    case IR::Opcode::ShiftRightArithmetic32: return binary(Op::Sar);
    case IR::Opcode::INeg32: return unary(Op::Neg);
    case IR::Opcode::BitwiseNot32: return unary(Op::Not);
    case IR::Opcode::UMin32: return binary(Op::UMin);
    case IR::Opcode::UMax32: return binary(Op::UMax);
    case IR::Opcode::SMin32: return binary(Op::SMin);
    case IR::Opcode::SMax32: return binary(Op::SMax);
    case IR::Opcode::SLessThan: return binary(Op::SLt);
    case IR::Opcode::SLessThanEqual: return binary(Op::SLe);
    case IR::Opcode::SGreaterThan: return binary(Op::SGt);
    case IR::Opcode::SGreaterThanEqual: return binary(Op::SGe);
    case IR::Opcode::ULessThan: return binary(Op::ULt);
    case IR::Opcode::ULessThanEqual: return binary(Op::ULe);
    case IR::Opcode::UGreaterThan: return binary(Op::UGt);
    case IR::Opcode::UGreaterThanEqual: return binary(Op::UGe);
    case IR::Opcode::IEqual: return binary(Op::Eq);
    case IR::Opcode::INotEqual: return binary(Op::Ne);
    case IR::Opcode::LogicalAnd: return binary(Op::LAnd);
    case IR::Opcode::LogicalOr: return binary(Op::LOr);
    case IR::Opcode::LogicalXor: return binary(Op::LXor);
    case IR::Opcode::LogicalNot: return unary(Op::LNot);
    case IR::Opcode::GetZeroFromOp:
        if (!build(0)) return false;
        emit(Op::Immediate);
        code.push_back(0);
        emit(Op::Eq);
        return true;
    case IR::Opcode::GetSignFromOp:
        if (!build(0)) return false;
        emit(Op::Immediate);
        code.push_back(0);
        emit(Op::SLt);
        return true;
    case IR::Opcode::GetCarryFromOp: {
        const IR::Value op{inst->Arg(0)};
        if (op.IsImmediate() || op.InstRecursive()->GetOpcode() != IR::Opcode::IAdd32) {
            g_handle_failure = inst->GetOpcode();
            return false;
        }
        const IR::Inst* const add{op.InstRecursive()};
        if (!BuildHandleProgram(op, code, budget, block) ||
            !BuildHandleProgram(add->Arg(0), code, budget, block)) {
            return false;
        }
        emit(Op::ULt);
        return true;
    }
    case IR::Opcode::BitCastU32F32:
    case IR::Opcode::BitCastF32U32:
        return build(0);
    case IR::Opcode::UndefU1:
    case IR::Opcode::UndefU32:
        emit(Op::Immediate);
        code.push_back(0);
        return true;
    case IR::Opcode::BitFieldUExtract: {
        const auto mask = [&] {
            emit(Op::Immediate);
            code.push_back(1);
            if (!build(2)) return false;
            emit(Op::Shl);
            emit(Op::Immediate);
            code.push_back(1);
            emit(Op::Sub);
            return true;
        };
        if (!build(0) || !build(1)) return false;
        emit(Op::Shr);
        if (!mask()) return false;
        emit(Op::And);
        return true;
    }
    case IR::Opcode::BitFieldSExtract: {
        if (!build(0)) return false;
        emit(Op::Immediate);
        code.push_back(32);
        if (!build(1)) return false;
        emit(Op::Sub);
        if (!build(2)) return false;
        emit(Op::Sub);
        emit(Op::Shl);
        emit(Op::Immediate);
        code.push_back(32);
        if (!build(2)) return false;
        emit(Op::Sub);
        emit(Op::Sar);
        return true;
    }
    case IR::Opcode::BitFieldInsert: {
        const auto mask = [&] {
            emit(Op::Immediate);
            code.push_back(1);
            if (!build(3)) return false;
            emit(Op::Shl);
            emit(Op::Immediate);
            code.push_back(1);
            emit(Op::Sub);
            if (!build(2)) return false;
            emit(Op::Shl);
            return true;
        };
        if (!build(0) || !mask()) return false;
        emit(Op::Not);
        emit(Op::And);
        if (!build(1) || !build(2)) return false;
        emit(Op::Shl);
        if (!mask()) return false;
        emit(Op::And);
        emit(Op::Or);
        return true;
    }
    case IR::Opcode::UClamp32:
    case IR::Opcode::SClamp32: {
        const bool is_signed = inst->GetOpcode() == IR::Opcode::SClamp32;
        if (!build(0) || !build(1)) return false;
        emit(is_signed ? Op::SMax : Op::UMax);
        if (!build(2)) return false;
        emit(is_signed ? Op::SMin : Op::UMin);
        return true;
    }
    case IR::Opcode::SelectU1:
    case IR::Opcode::SelectU32:
        if (!build(0) || !build(1) || !build(2)) return false;
        emit(Op::Select);
        return true;
    case IR::Opcode::LoadSharedU32:
        if (g_handle_load_depth > 0) {
            if (const std::optional word{SpilledWord(*inst)}) {
                return BuildHandleProgram(*word, code, budget, block);
            }
        }
        g_handle_failure = inst->GetOpcode();
        return false;
    default:
        g_handle_failure = inst->GetOpcode();
        return false;
    }
}


thread_local std::vector<std::vector<u32>>* g_handle_programs{};

size_t HandleOperands(HandleOp op) {
    switch (op) {
    case HandleOp::Cbuf:
        return 2;
    case HandleOp::Immediate:
    case HandleOp::CbufDynamic:
    case HandleOp::Storage:
    case HandleOp::Tee:
    case HandleOp::Load:
        return 1;
    default:
        return 0;
    }
}

void TrimTrailingTees(std::vector<u32>& code) {
    using Op = HandleOp;
    size_t end{};
    for (size_t pc = 0; pc < code.size();) {
        const Op op{static_cast<Op>(code[pc++])};
        pc += HandleOperands(op);
        if (op != Op::Tee) {
            end = (std::min)(pc, code.size());
        }
    }
    code.resize(end);
}

constexpr u32 HANDLE_TABLE_SIZE = 64;
constexpr u32 COMPUTE_HANDLE_TABLE_SIZE = 512;

thread_local bool g_bindless_allowed{};
thread_local bool g_bindless_emulated{};

bool EmulatedTableSamples(const IR::Inst& inst) {
    switch (inst.GetOpcode()) {
    case IR::Opcode::BindlessImageSampleDrefImplicitLod:
    case IR::Opcode::BindlessImageSampleDrefExplicitLod:
    case IR::Opcode::BindlessImageGatherDref:
        break;
    default:
        return false;
    }
    switch (inst.Flags<IR::TextureInstInfo>().type.Value()) {
    case TextureType::Color2D:
    case TextureType::ColorArray2D:
    case TextureType::ColorCube:
    case TextureType::ColorArrayCube:
        return true;
    default:
        return false;
    }
}

std::optional<u32> TryGetConstant(IR::Value& value, Environment& env) {
    const IR::Inst* inst = value.InstRecursive();
    if (inst->GetOpcode() != IR::Opcode::GetCbufU32) {
        return std::nullopt;
    }
    const IR::Value index{inst->Arg(0)};
    const IR::Value offset{inst->Arg(1)};
    if (!index.IsImmediate()) {
        return std::nullopt;
    }
    if (!offset.IsImmediate()) {
        return std::nullopt;
    }
    const auto index_number = index.U32();
    if (index_number != 1) {
        return std::nullopt;
    }
    const auto offset_number = offset.U32();
    return ReadCbufCached(env, index_number, offset_number);
}

bool IsStaticWordExpression(const IR::Value& value, int depth = 4) {
    const IR::Value resolved{value.Resolve()};
    if (resolved.IsImmediate()) {
        return true;
    }
    if (depth == 0) {
        return false;
    }
    const IR::Inst* const inst{resolved.InstRecursive()};
    switch (inst->GetOpcode()) {
    case IR::Opcode::GetCbufU32:
        return inst->Arg(0).IsImmediate() && inst->Arg(1).IsImmediate();
    case IR::Opcode::BitwiseAnd32:
    case IR::Opcode::BitwiseOr32:
    case IR::Opcode::ShiftLeftLogical32:
    case IR::Opcode::ShiftRightLogical32:
        return IsStaticWordExpression(inst->Arg(0), depth - 1) &&
               IsStaticWordExpression(inst->Arg(1), depth - 1);
    default:
        return false;
    }
}

std::optional<ConstBufferAddr> TryGetConstBuffer(const IR::Inst* inst, Environment& env, const HostTranslateInfo& host_info, const IR::Block* block) {
    switch (inst->GetOpcode()) {
    default:
        return std::nullopt;
    case IR::Opcode::BitwiseOr32: {
        std::optional lhs{TrackCached(inst->Arg(0), env, host_info, block)};
        std::optional rhs{TrackCached(inst->Arg(1), env, host_info, block)};
        if (!lhs || !rhs) {
            return std::nullopt;
        }
        if (lhs->has_secondary || rhs->has_secondary) {
            return std::nullopt;
        }
        if (lhs->count > 1 && rhs->count > 1) {
            return std::nullopt;
        }
        if (rhs->count > 1 ||
            (lhs->count == 1 &&
             (lhs->shift_left > 0 || lhs->index > rhs->index || lhs->offset > rhs->offset))) {
            std::swap(lhs, rhs);
        }
        return ConstBufferAddr{
            .index = lhs->index,
            .offset = lhs->offset,
            .shift_left = lhs->shift_left,
            .secondary_index = rhs->index,
            .secondary_offset = rhs->offset,
            .secondary_shift_left = rhs->shift_left,
            .dynamic_offset = lhs->dynamic_offset,
            .count = lhs->count,
            .has_secondary = true,
        };
    }
    case IR::Opcode::SelectU32: {
        if (!IsStaticWordExpression(inst->Arg(1)) || !IsStaticWordExpression(inst->Arg(2))) {
            return std::nullopt;
        }
        const auto arm = [&](size_t index) -> std::optional<ConstBufferAddr> {
            const IR::Inst* const source{inst->Arg(index).TryInstRecursive()};
            return source ? TryGetConstBuffer(source, env, host_info, block) : std::nullopt;
        };
        std::optional pair{arm(1)};
        std::optional word{arm(2)};
        if (!pair || !word) {
            return std::nullopt;
        }
        if (!pair->has_secondary) {
            std::swap(pair, word);
        }
        if (!pair->has_secondary || pair->count > 1 || word->has_secondary || word->count > 1) {
            return std::nullopt;
        }
        const bool is_primary{word->index == pair->index && word->offset == pair->offset &&
                              word->shift_left == pair->shift_left};
        const bool is_secondary{word->index == pair->secondary_index &&
                                word->offset == pair->secondary_offset &&
                                word->shift_left == pair->secondary_shift_left};
        return is_primary || is_secondary ? pair : std::nullopt;
    }
    case IR::Opcode::ShiftLeftLogical32: {
        const IR::Value shift{inst->Arg(1)};
        if (!shift.IsImmediate()) {
            return std::nullopt;
        }
        const IR::Value shifted{inst->Arg(0)};
        const bool undoes_right_shift = [&] {
            IR::Value source{shifted};
            while (!source.IsImmediate() && (source.InstRecursive()->GetOpcode() == IR::Opcode::Identity ||
                                             source.InstRecursive()->GetOpcode() == IR::Opcode::ShuffleIndex)) {
                source = source.InstRecursive()->Arg(0);
            }
            if (source.IsImmediate()) {
                return false;
            }
            const IR::Inst* const right{source.InstRecursive()};
            return right->GetOpcode() == IR::Opcode::ShiftRightLogical32 && right->Arg(1).IsImmediate() &&
                   right->Arg(1).U32() == shift.U32();
        }();
        std::optional lhs{TrackCached(shifted, env, host_info, block)};
        if (lhs) {
            lhs->shift_left = undoes_right_shift ? 0U : shift.U32();
        }
        return lhs;
    }
    case IR::Opcode::BitwiseAnd32: {
        IR::Value op1{inst->Arg(0)};
        IR::Value op2{inst->Arg(1)};
        if (op1.IsImmediate()) {
            std::swap(op1, op2);
        }
        if (!op2.IsImmediate() && !op1.IsImmediate()) {
            do {
                auto try_index = TryGetConstant(op1, env);
                if (try_index) {
                    op1 = op2;
                    op2 = IR::Value{*try_index};
                    break;
                }
                auto try_index_2 = TryGetConstant(op2, env);
                if (try_index_2) {
                    op2 = IR::Value{*try_index_2};
                    break;
                }
                return std::nullopt;
            } while (false);
        }
        std::optional lhs{TrackCached(op1, env, host_info, block)};
        if (lhs) {
            lhs->shift_left = static_cast<u32>(std::countr_zero(op2.U32()));
        }
        return lhs;
        break;
    }
    case IR::Opcode::GetCbufU32x2:
    case IR::Opcode::GetCbufU32:
        break;
    }
    const IR::Value index{inst->Arg(0)};
    const IR::Value offset{inst->Arg(1)};
    if (!index.IsImmediate()) {
        return std::nullopt;
    }
    if (offset.IsImmediate()) {
        return ConstBufferAddr{
            .index = index.U32(),
            .offset = offset.U32(),
            .shift_left = 0,
            .secondary_index = 0,
            .secondary_offset = 0,
            .secondary_shift_left = 0,
            .dynamic_offset = {},
            .count = 1,
            .has_secondary = false,
        };
    }
    IR::Inst* const offset_inst{offset.InstRecursive()};
    u32 base_offset{};
    IR::U32 dynamic_offset{offset};
    if (offset_inst->GetOpcode() == IR::Opcode::IAdd32) {
        if (offset_inst->Arg(0).IsImmediate()) {
            base_offset = offset_inst->Arg(0).U32();
            dynamic_offset = IR::U32{offset_inst->Arg(1)};
        } else if (offset_inst->Arg(1).IsImmediate()) {
            base_offset = offset_inst->Arg(1).U32();
            dynamic_offset = IR::U32{offset_inst->Arg(0)};
        } else {
            return std::nullopt;
        }
    } else if (!DescriptorStrideShift(dynamic_offset)) {
        return std::nullopt;
    }
    auto const size_shift = DynamicDescriptorSizeShift(dynamic_offset);
    IR::U32 element_index{};
    u32 element_stride{};
    u32 element_add{};
    static const bool set_bit_arrays{Common::EnvGate("EDEN_NX2_SET_BIT_ARRAYS")};
    if (!set_bit_arrays || env.IsNvnHleProgram() ||
        !MatchSetBitIndex(dynamic_offset, element_index, element_stride, element_add)) {
        element_stride = 0;
        element_add = 0;
    }
    auto const sampled_limit = (std::max)(1U, (std::min)(host_info.max_per_stage_descriptor_sampled_images,
                                                         host_info.max_descriptor_set_sampled_images));
    auto const resource_limit = (std::max)(1U, host_info.max_per_stage_resources);
    return ConstBufferAddr{
        .index = index.U32(),
        .offset = base_offset,
        .shift_left = 0,
        .secondary_index = 0,
        .secondary_offset = 0,
        .secondary_shift_left = 0,
        .dynamic_offset = dynamic_offset,
        .count = DynamicDescriptorCount(base_offset, size_shift, (std::min)({DESCRIPTOR_MAX_COUNT, sampled_limit, resource_limit})),
        .has_secondary = false,
        .element_index = element_index,
        .element_offset = base_offset + element_add,
        .element_stride = element_stride,
    };
}

TextureInst MakeInst(Environment& env, IR::Block* block, IR::Inst& inst, const HostTranslateInfo& host_info) {
    ConstBufferAddr addr;
    if (IsBindless(inst)) {
        const std::optional<ConstBufferAddr> track_addr{TrackCached(inst.Arg(0), env, host_info, block)};

        if (track_addr) {
            addr = *track_addr;
        } else {
            std::vector<u32> code;
            int budget = 4096;
            g_handle_failure = IR::Opcode::Void;
            bool built{g_handle_programs && BuildHandleProgram(inst.Arg(0), code, budget, block)};
            IR::Value index{};
            const bool sampled{!IsStorageImageOpcode(IndexedInstruction(inst)) &&
                               inst.Flags<IR::TextureInstInfo>().type != TextureType::Buffer};
            const bool handle_arrays_allowed{
                host_info.support_handle_table_arrays &&
                (!host_info.nvn_bindless_table || env.ShaderStage() == Stage::Compute)};
            if (!built && g_handle_programs && sampled && handle_arrays_allowed) {
                code.clear();
                budget = 4096;
                g_handle_index = IR::Value{};
                g_handle_index_allowed = true;
                built = BuildHandleProgram(inst.Arg(0), code, budget, block);
                g_handle_index_allowed = false;
                index = built ? g_handle_index : IR::Value{};
                g_handle_index = IR::Value{};
            }
            if (!built) {
                if (g_bindless_allowed && !IsStorageImageOpcode(IndexedInstruction(inst)) &&
                    (!g_bindless_emulated || EmulatedTableSamples(inst))) {
                    return TextureInst{
                        .cbuf = ConstBufferAddr{
                            .index = 0,
                            .offset = 0,
                            .shift_left = 0,
                            .secondary_index = 0,
                            .secondary_offset = 0,
                            .secondary_shift_left = 0,
                            .dynamic_offset = {},
                            .count = 1,
                            .has_secondary = false,
                            .bindless = true,
                            .handle = IR::U32{inst.Arg(0)},
                        },
                        .inst = &inst,
                        .block = block,
                    };
                }
                const std::optional<ConstBufferAddr> legacy{IR::BreadthFirstSearch(inst.Arg(0),
                    [&env, &host_info, block](const IR::Inst* candidate) {
                        return TryGetConstBuffer(candidate, env, host_info, block);
                    }, [&](IR::Value operand) { return ResolveConditionalHandle(operand, block); })};
                if (!legacy) {
                    throw NotImplementedException("Failed to track bindless texture constant buffer (stopped at {}, budget {})",
                                                  g_handle_failure, budget);
                }
                LOG_WARNING(Shader, "Bindless texture handle is not computable per draw (stopped at {}, budget {}); "
                                    "falling back to constant buffer c{}[{:#x}]",
                            g_handle_failure, budget, legacy->index, legacy->offset);
                return TextureInst{.cbuf = *legacy, .inst = &inst, .block = block};
            }
            TrimTrailingTees(code);
            auto& programs{*g_handle_programs};
            auto it{std::ranges::find(programs, code)};
            if (it == programs.end()) {
                programs.push_back(std::move(code));
                it = programs.end() - 1;
            }
            u32 count{1};
            if (!index.IsEmpty() && g_program != nullptr) {
                if (!g_dominance) {
                    g_dominance.emplace(*g_program);
                }
                if (g_dominance->Dominates(index.InstRecursive(), &inst)) {
                    count = env.ShaderStage() == Stage::Compute ? COMPUTE_HANDLE_TABLE_SIZE
                                                                : HANDLE_TABLE_SIZE;
                }
            }
            addr = ConstBufferAddr{
                .index = 0,
                .offset = 0,
                .shift_left = 0,
                .secondary_index = 0,
                .secondary_offset = 0,
                .secondary_shift_left = 0,
                .dynamic_offset = count > 1 ? IR::U32{index} : IR::U32{},
                .count = count,
                .has_secondary = false,
                .handle_program = static_cast<u32>(it - programs.begin()),
            };
        }
    } else {
        addr = ConstBufferAddr{
            .index = env.TextureBoundBuffer(),
            .offset = inst.Arg(0).U32(),
            .shift_left = 0,
            .secondary_index = 0,
            .secondary_offset = 0,
            .secondary_shift_left = 0,
            .dynamic_offset = {},
            .count = 1,
            .has_secondary = false,
        };
    }
    return TextureInst{
        .cbuf = addr,
        .inst = &inst,
        .block = block,
    };
}

u32 GetTextureHandle(Environment& env, const ConstBufferAddr& cbuf) {
    const u32 secondary_index{cbuf.has_secondary ? cbuf.secondary_index : cbuf.index};
    const u32 secondary_offset{cbuf.has_secondary ? cbuf.secondary_offset : cbuf.offset};
    const u32 lhs_raw{env.ReadCbufValue(cbuf.index, cbuf.offset) << cbuf.shift_left};
    const u32 rhs_raw{env.ReadCbufValue(secondary_index, secondary_offset)
                      << cbuf.secondary_shift_left};
    return lhs_raw | rhs_raw;
}

[[maybe_unused]] TextureType ReadTextureType(Environment& env, const ConstBufferAddr& cbuf) {
    return env.ReadTextureType(GetTextureHandle(env, cbuf));
}

[[maybe_unused]] TexturePixelFormat ReadTexturePixelFormat(Environment& env, const ConstBufferAddr& cbuf) {
    return env.ReadTexturePixelFormat(GetTextureHandle(env, cbuf));
}

[[maybe_unused]] bool IsTexturePixelFormatInteger(Environment& env, const ConstBufferAddr& cbuf) {
    return env.IsTexturePixelFormatInteger(GetTextureHandle(env, cbuf));
}

class Descriptors {
public:
    explicit Descriptors(TextureBufferDescriptors& texture_buffer_descriptors_,
                         ImageBufferDescriptors& image_buffer_descriptors_,
                         TextureDescriptors& texture_descriptors_,
                         ImageDescriptors& image_descriptors_)
        : texture_buffer_descriptors{texture_buffer_descriptors_},
          image_buffer_descriptors{image_buffer_descriptors_},
          texture_descriptors{texture_descriptors_}, image_descriptors{image_descriptors_} {}

    u32 Add(const TextureBufferDescriptor& desc) {
        return Add(texture_buffer_descriptors, desc, [&desc](const auto& existing) {
            return desc.cbuf_index == existing.cbuf_index &&
                   desc.cbuf_offset == existing.cbuf_offset &&
                   desc.shift_left == existing.shift_left &&
                   desc.secondary_cbuf_index == existing.secondary_cbuf_index &&
                   desc.secondary_cbuf_offset == existing.secondary_cbuf_offset &&
                   desc.secondary_shift_left == existing.secondary_shift_left &&
                   desc.count == existing.count && desc.size_shift == existing.size_shift &&
                   desc.has_secondary == existing.has_secondary &&
                   desc.handle_program == existing.handle_program;
        });
    }

    u32 Add(const ImageBufferDescriptor& desc) {
        const u32 index{Add(image_buffer_descriptors, desc, [&desc](const auto& existing) {
            return desc.format == existing.format && desc.cbuf_index == existing.cbuf_index &&
                   desc.cbuf_offset == existing.cbuf_offset && desc.count == existing.count &&
                   desc.size_shift == existing.size_shift &&
                   desc.handle_program == existing.handle_program;
        })};
        image_buffer_descriptors[index].is_written |= desc.is_written;
        image_buffer_descriptors[index].is_read |= desc.is_read;
        image_buffer_descriptors[index].is_integer |= desc.is_integer;
        image_buffer_descriptors[index].is_atomic |= desc.is_atomic;
        return index;
    }

    u32 Add(const TextureDescriptor& desc) {
        const u32 index{Add(texture_descriptors, desc, [&desc](const auto& existing) {
            return desc.type == existing.type && desc.is_depth == existing.is_depth &&
                   desc.has_secondary == existing.has_secondary &&
                   desc.cbuf_index == existing.cbuf_index &&
                   desc.cbuf_offset == existing.cbuf_offset &&
                   desc.shift_left == existing.shift_left &&
                   desc.secondary_cbuf_index == existing.secondary_cbuf_index &&
                   desc.secondary_cbuf_offset == existing.secondary_cbuf_offset &&
                   desc.secondary_shift_left == existing.secondary_shift_left &&
                   desc.count == existing.count && desc.size_shift == existing.size_shift &&
                   desc.handle_program == existing.handle_program &&
                   desc.bindless == existing.bindless &&
                   desc.element_stride == existing.element_stride;
        })};
        texture_descriptors[index].is_multisample |= desc.is_multisample;
        texture_descriptors[index].is_integer |= desc.is_integer;
        return index;
    }

    u32 Add(const ImageDescriptor& desc) {
        const u32 index{Add(image_descriptors, desc, [&desc](const auto& existing) {
            return desc.type == existing.type && desc.format == existing.format &&
                   desc.cbuf_index == existing.cbuf_index &&
                   desc.cbuf_offset == existing.cbuf_offset && desc.count == existing.count &&
                   desc.size_shift == existing.size_shift &&
                   desc.handle_program == existing.handle_program;
        })};
        image_descriptors[index].is_written |= desc.is_written;
        image_descriptors[index].is_read |= desc.is_read;
        image_descriptors[index].is_integer |= desc.is_integer;
        return index;
    }

private:
    template <typename Descriptors, typename Descriptor, typename Func>
    static u32 Add(Descriptors& descriptors, const Descriptor& desc, Func&& pred) {
        const auto it{std::ranges::find_if(descriptors, pred)};
        if (it != descriptors.end()) {
            return static_cast<u32>(std::distance(descriptors.begin(), it));
        }
        descriptors.push_back(desc);
        return static_cast<u32>(descriptors.size()) - 1;
    }

    TextureBufferDescriptors& texture_buffer_descriptors;
    ImageBufferDescriptors& image_buffer_descriptors;
    TextureDescriptors& texture_descriptors;
    ImageDescriptors& image_descriptors;
};

void NormalizeRectangleCoordinates(IR::Block& block, IR::Inst& inst) {
    IR::IREmitter ir{block, IR::Block::InstructionList::s_iterator_to(inst)};
    const auto info{inst.Flags<IR::TextureInstInfo>()};
    const IR::Value coord(inst.Arg(1));
    const IR::Value handle(inst.Arg(0).IsEmpty() ? IR::Value{ir.Imm32(0)} : inst.Arg(0));
    const IR::U32 lod{ir.Imm32(0)};
    const IR::U1 skip_mips{ir.Imm1(true)};
    const IR::Value texture_size = ir.ImageQueryDimension(handle, lod, skip_mips, info);
    inst.SetArg(
        1, ir.CompositeConstruct(
               ir.FPMul(IR::F32(ir.CompositeExtract(coord, 0)),
                        ir.FPRecip(ir.ConvertUToF(32, 32, ir.CompositeExtract(texture_size, 0)))),
               ir.FPMul(IR::F32(ir.CompositeExtract(coord, 1)),
                        ir.FPRecip(ir.ConvertUToF(32, 32, ir.CompositeExtract(texture_size, 1))))));
}

bool IsPixelFormatSNorm(TexturePixelFormat pixel_format) {
    switch (pixel_format) {
    case TexturePixelFormat::A8B8G8R8_SNORM:
    case TexturePixelFormat::R8G8_SNORM:
    case TexturePixelFormat::R8_SNORM:
    case TexturePixelFormat::R16G16B16A16_SNORM:
    case TexturePixelFormat::R16G16_SNORM:
    case TexturePixelFormat::R16_SNORM:
        return true;
    default:
        return false;
    }
}

void PatchTexelFetch(IR::Block& block, IR::Inst& inst, TexturePixelFormat pixel_format) {
    const auto it{IR::Block::InstructionList::s_iterator_to(inst)};
    IR::IREmitter ir{block, IR::Block::InstructionList::s_iterator_to(inst)};
    auto get_max_value = [pixel_format]() -> float {
        switch (pixel_format) {
        case TexturePixelFormat::A8B8G8R8_SNORM:
        case TexturePixelFormat::R8G8_SNORM:
        case TexturePixelFormat::R8_SNORM:
            return 1.f / (std::numeric_limits<char>::max)();
        case TexturePixelFormat::R16G16B16A16_SNORM:
        case TexturePixelFormat::R16G16_SNORM:
        case TexturePixelFormat::R16_SNORM:
            return 1.f / (std::numeric_limits<short>::max)();
        default:
            throw InvalidArgument("Invalid texture pixel format");
        }
    };

    const IR::Value new_inst{&*block.PrependNewInst(it, inst)};
    const IR::F32 x(ir.CompositeExtract(new_inst, 0));
    const IR::F32 y(ir.CompositeExtract(new_inst, 1));
    const IR::F32 z(ir.CompositeExtract(new_inst, 2));
    const IR::F32 w(ir.CompositeExtract(new_inst, 3));
    const IR::F16F32F64 max_value(ir.Imm32(get_max_value()));
    const IR::Value converted =
        ir.CompositeConstruct(ir.FPMul(ir.ConvertSToF(32, 32, ir.BitCast<IR::U32>(x)), max_value),
                              ir.FPMul(ir.ConvertSToF(32, 32, ir.BitCast<IR::U32>(y)), max_value),
                              ir.FPMul(ir.ConvertSToF(32, 32, ir.BitCast<IR::U32>(z)), max_value),
                              ir.FPMul(ir.ConvertSToF(32, 32, ir.BitCast<IR::U32>(w)), max_value));
    inst.ReplaceUsesWith(converted);
}
}

void TexturePass(Environment& env, IR::Program& program, const HostTranslateInfo& host_info) {
    env.cbuf_word_cache.clear();
    env.handle_cache.clear();
    env.track_cache.clear();
    TextureInstVector to_replace;
    g_handle_programs = &program.info.handle_programs;
    g_program = &program;
    g_dominance.reset();
    SCOPE_EXIT {
        g_program = nullptr;
        g_dominance.reset();
    };
    g_bindless_emulated = !host_info.nvn_bindless_table && host_info.emulated_bindless_table &&
                          program.stage == Stage::Fragment;
    g_bindless_allowed = (host_info.nvn_bindless_table && program.stage != Stage::Compute) ||
                         g_bindless_emulated;
    for (IR::Block* const block : program.post_order_blocks) {
        env.track_cache.clear();
        for (IR::Inst& inst : block->Instructions()) {
            if (!IsTextureInstruction(inst)) {
                continue;
            }
            to_replace.push_back(MakeInst(env, block, inst, host_info));
        }
    }
    std::ranges::sort(to_replace, [](const auto& a, const auto& b) {
        if (a.cbuf.index != b.cbuf.index) return a.cbuf.index < b.cbuf.index;
        return a.cbuf.offset < b.cbuf.offset;
    });
    Descriptors descriptors{
        program.info.texture_buffer_descriptors,
        program.info.image_buffer_descriptors,
        program.info.texture_descriptors,
        program.info.image_descriptors,
    };
    const u32 sampled_dynamic_cap = DynamicSampledTextureCap(program.info, host_info, DynamicSampledTextureArrayCount(to_replace));
    bool has_last_is_integer{false};
    u32 last_cbuf_index{};
    u32 last_cbuf_offset{};
    bool last_is_integer{false};
    const auto is_texture_pixel_format_integer{[&](const ConstBufferAddr& cbuf_addr) {
        if (cbuf_addr.handle_program != ~0U) {
            return IsTexturePixelFormatIntegerCached(env, cbuf_addr);
        }
        if (has_last_is_integer && last_cbuf_index == cbuf_addr.index &&
            last_cbuf_offset == cbuf_addr.offset) {
            return last_is_integer;
        }
        last_is_integer = IsTexturePixelFormatIntegerCached(env, cbuf_addr);
        last_cbuf_index = cbuf_addr.index;
        last_cbuf_offset = cbuf_addr.offset;
        has_last_is_integer = true;
        return last_is_integer;
    }};
    std::unordered_map<u32, TextureType> handle_program_types;
    std::unordered_map<const IR::Inst*, TextureType> bindless_types;
    for (const TextureInst& texture_inst : to_replace) {
        const IR::Opcode opcode{IndexedInstruction(*texture_inst.inst)};
        if (texture_inst.cbuf.bindless && opcode != IR::Opcode::ImageQueryDimensions &&
            !texture_inst.cbuf.handle.IsImmediate()) {
            bindless_types.try_emplace(
                texture_inst.cbuf.handle.InstRecursive(),
                texture_inst.inst->Flags<IR::TextureInstInfo>().type.Value());
        }
        if (texture_inst.cbuf.handle_program != ~0U && opcode != IR::Opcode::ImageQueryDimensions &&
            !IsStorageImageOpcode(opcode)) {
            handle_program_types.try_emplace(
                texture_inst.cbuf.handle_program,
                texture_inst.inst->Flags<IR::TextureInstInfo>().type.Value());
        }
    }
    using CbufHandle = std::tuple<u32, u32, bool, u32, u32, u32>;
    const auto cbuf_handle{[](const ConstBufferAddr& cbuf) {
        return CbufHandle{cbuf.index,           cbuf.offset,           cbuf.has_secondary,
                          cbuf.secondary_index, cbuf.secondary_offset, cbuf.handle_program};
    }};
    std::map<CbufHandle, TextureType> cbuf_handle_types;
    for (const TextureInst& texture_inst : to_replace) {
        const IR::Opcode opcode{IndexedInstruction(*texture_inst.inst)};
        const TextureType type{texture_inst.inst->Flags<IR::TextureInstInfo>().type.Value()};
        if (!IsStorageImageOpcode(opcode) && type != TextureType::Color1D &&
            type != TextureType::Buffer) {
            cbuf_handle_types.try_emplace(cbuf_handle(texture_inst.cbuf), type);
        }
    }
    for (TextureInst& texture_inst : to_replace) {
        IR::Inst* const inst{texture_inst.inst};
        inst->ReplaceOpcode(IndexedInstruction(*inst));

        const auto& cbuf{texture_inst.cbuf};
        auto flags{inst->Flags<IR::TextureInstInfo>()};
        bool is_multisample{false};
        bool is_rect_sample{false};
        switch (inst->GetOpcode()) {
        case IR::Opcode::ImageQueryDimensions:
            if (cbuf.bindless) {
                const auto it{cbuf.handle.IsImmediate() ? bindless_types.end()
                                                        : bindless_types.find(
                                                              cbuf.handle.InstRecursive())};
                flags.type.Assign(it != bindless_types.end() ? it->second
                                                             : TextureType::Color2D);
            } else if (const auto it{handle_program_types.find(cbuf.handle_program)};
                it != handle_program_types.end()) {
                flags.type.Assign(it->second);
            } else if (const auto cbuf_it{cbuf_handle_types.find(cbuf_handle(cbuf))};
                       cbuf_it != cbuf_handle_types.end()) {
                flags.type.Assign(cbuf_it->second);
            } else {
                flags.type.Assign(ReadTextureTypeCached(env, cbuf));
            }
            inst->SetFlags(flags);
            break;
        case IR::Opcode::ImageSampleImplicitLod:
        case IR::Opcode::ImageSampleExplicitLod:
            if (flags.type != TextureType::Color2D) {
                break;
            }
            is_rect_sample =
                (!host_info.runtime_rectangle_sampling || program.stage == Stage::Compute) &&
                !cbuf.bindless && IsTextureTypeCached(env, cbuf, TextureType::Color2DRect);
            break;
        case IR::Opcode::ImageFetch:
            if (flags.type == TextureType::Color2D || flags.type == TextureType::Color2DRect ||
                flags.type == TextureType::ColorArray2D) {
                is_multisample = !inst->Arg(4).IsEmpty();
            } else {
                inst->SetArg(4, IR::U32{});
            }
            if (flags.type != TextureType::Color1D) {
                break;
            }
            if (!cbuf.bindless && IsTextureTypeCached(env, cbuf, TextureType::Buffer)) {
                flags.type.Assign(TextureType::Buffer);
            }
            break;
        default:
            break;
        }
        u32 index;
        bool set_bit_form{};
        u32 size_shift = cbuf.count > 1
                             ? (cbuf.handle_program != ~0U ? 0U
                                                           : DynamicDescriptorSizeShift(cbuf.dynamic_offset))
                             : DESCRIPTOR_SIZE_SHIFT;
        u32 count = cbuf.count;
        switch (inst->GetOpcode()) {
        case IR::Opcode::ImageRead:
        case IR::Opcode::ImageAtomicIAdd32:
        case IR::Opcode::ImageAtomicSMin32:
        case IR::Opcode::ImageAtomicUMin32:
        case IR::Opcode::ImageAtomicSMax32:
        case IR::Opcode::ImageAtomicUMax32:
        case IR::Opcode::ImageAtomicInc32:
        case IR::Opcode::ImageAtomicDec32:
        case IR::Opcode::ImageAtomicAnd32:
        case IR::Opcode::ImageAtomicOr32:
        case IR::Opcode::ImageAtomicXor32:
        case IR::Opcode::ImageAtomicExchange32:
        case IR::Opcode::ImageWrite: {
            if (cbuf.has_secondary) {
                throw NotImplementedException("Unexpected separate sampler");
            }
            const bool is_written{inst->GetOpcode() != IR::Opcode::ImageRead};
            const bool is_read{inst->GetOpcode() != IR::Opcode::ImageWrite};
            const bool is_integer{cbuf.handle_program == ~0U &&
                                  env.IsStorageImageFormatInteger(GetTextureHandleCached(env, cbuf))};
            if (flags.type == TextureType::Buffer) {
                index = descriptors.Add(ImageBufferDescriptor{
                    .format = flags.image_format,
                    .is_written = is_written,
                    .is_read = is_read,
                    .is_integer = is_integer,
                    .cbuf_index = cbuf.index,
                    .cbuf_offset = cbuf.offset,
                    .count = count,
                    .size_shift = size_shift,
                    .handle_program = cbuf.handle_program,
                    .is_atomic = is_written && is_read,
                });
            } else {
                index = descriptors.Add(ImageDescriptor{
                    .type = flags.type,
                    .format = flags.image_format,
                    .is_written = is_written,
                    .is_read = is_read,
                    .is_integer = is_integer,
                    .cbuf_index = cbuf.index,
                    .cbuf_offset = cbuf.offset,
                    .count = count,
                    .size_shift = size_shift,
                    .handle_program = cbuf.handle_program,
                });
            }
            break;
        }
        default:
            if (flags.type == TextureType::Buffer) {
                index = descriptors.Add(TextureBufferDescriptor{
                    .has_secondary = cbuf.has_secondary,
                    .cbuf_index = cbuf.index,
                    .cbuf_offset = cbuf.offset,
                    .shift_left = cbuf.shift_left,
                    .secondary_cbuf_index = cbuf.secondary_index,
                    .secondary_cbuf_offset = cbuf.secondary_offset,
                    .secondary_shift_left = cbuf.secondary_shift_left,
                    .count = count,
                    .size_shift = size_shift,
                    .handle_program = cbuf.handle_program,
                });
            } else {
                if (cbuf.element_stride != 0) {
                    set_bit_form = true;
                    count = 32;
                }
                count = std::min(count, sampled_dynamic_cap);
                static const bool depth_float_fix{Common::EnvGate("EGLANTINE_DEPTH_FLOAT_FIX")};
                const bool is_integer{!cbuf.bindless && (!depth_float_fix || flags.is_depth == 0) &&
                                      is_texture_pixel_format_integer(cbuf)};
                index = descriptors.Add(TextureDescriptor{
                    .type = flags.type,
                    .is_depth = flags.is_depth != 0,
                    .is_multisample = is_multisample,
                    .is_integer = is_integer,
                    .has_secondary = cbuf.has_secondary,
                    .cbuf_index = cbuf.index,
                    .cbuf_offset = set_bit_form ? cbuf.element_offset : cbuf.offset,
                    .shift_left = cbuf.shift_left,
                    .secondary_cbuf_index = cbuf.secondary_index,
                    .secondary_cbuf_offset = cbuf.secondary_offset,
                    .secondary_shift_left = cbuf.secondary_shift_left,
                    .count = count,
                    .size_shift = size_shift,
                    .handle_program = cbuf.handle_program,
                    .bindless = cbuf.bindless,
                    .element_stride = set_bit_form ? cbuf.element_stride : 0,
                });
                flags.is_integer.Assign(is_integer ? 1 : 0);
            }
            break;
        }
        flags.descriptor_index.Assign(index);
        inst->SetFlags(flags);

        if (cbuf.bindless && g_bindless_emulated) {
            inst->SetArg(0, cbuf.handle);
        } else if (cbuf.bindless) {
            const auto insert_point{IR::Block::InstructionList::s_iterator_to(*inst)};
            IR::IREmitter ir{*texture_inst.block, insert_point};
            const IR::U32 texture_id{ir.BitwiseAnd(cbuf.handle, ir.Imm32(0xFFFFF))};
            const IR::U32 sampler_id{ir.ShiftRightLogical(cbuf.handle, ir.Imm32(20))};
            const IR::U32 texture_base{
                ir.GetCbuf(ir.Imm32(0), ir.Imm32(BINDLESS_DRIVER_TEXTURE_BASE))};
            const IR::U32 sampler_base{
                ir.GetCbuf(ir.Imm32(0), ir.Imm32(BINDLESS_DRIVER_SAMPLER_BASE))};
            const IR::U32 zero{ir.Imm32(0)};
            const IR::U32 rebased_texture{ir.Select(ir.IEqual(texture_id, zero), zero,
                                                    ir.IAdd(texture_id, texture_base))};
            const IR::U32 rebased_sampler{ir.Select(ir.IEqual(sampler_id, zero), zero,
                                                    ir.IAdd(sampler_id, sampler_base))};
            inst->SetArg(0, ir.BitwiseOr(ir.BitwiseAnd(rebased_texture, ir.Imm32(0xFFFFF)),
                                         ir.ShiftLeftLogical(rebased_sampler, ir.Imm32(20))));
        } else if (count > 1) {
            const auto insert_point{IR::Block::InstructionList::s_iterator_to(*inst)};
            IR::IREmitter ir{*texture_inst.block, insert_point};
            if (set_bit_form) {
                inst->SetArg(0, ir.UMin(cbuf.element_index, ir.Imm32(count - 1)));
            } else if (cbuf.handle_program != ~0U) {
                inst->SetArg(0, ir.UMin(IR::U32{cbuf.dynamic_offset}, ir.Imm32(count - 1)));
            } else {
                const IR::U32 shift{ir.Imm32(size_shift)};
                inst->SetArg(0, ir.UMin(ir.ShiftRightLogical(cbuf.dynamic_offset, shift), ir.Imm32(count - 1)));
            }
        } else {
            inst->SetArg(0, IR::Value{});
        }
        if (is_rect_sample) {
            NormalizeRectangleCoordinates(*texture_inst.block, *texture_inst.inst);
        }

        if (!host_info.support_snorm_render_buffer && inst->GetOpcode() == IR::Opcode::ImageFetch &&
            flags.type == TextureType::Buffer) {
            const auto pixel_format = ReadTexturePixelFormatCached(env, cbuf);
            if (IsPixelFormatSNorm(pixel_format)) {
                PatchTexelFetch(*texture_inst.block, *texture_inst.inst, pixel_format);
            }
        }
    }
}

void JoinTextureInfo(Info& base, Info& source) {
    Descriptors descriptors{
        base.texture_buffer_descriptors,
        base.image_buffer_descriptors,
        base.texture_descriptors,
        base.image_descriptors,
    };
    for (auto& desc : source.texture_buffer_descriptors) {
        descriptors.Add(desc);
    }
    for (auto& desc : source.image_buffer_descriptors) {
        descriptors.Add(desc);
    }
    for (auto& desc : source.texture_descriptors) {
        descriptors.Add(desc);
    }
    for (auto& desc : source.image_descriptors) {
        descriptors.Add(desc);
    }
}

}
