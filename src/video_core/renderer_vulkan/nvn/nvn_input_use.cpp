// SPDX-FileCopyrightText: Copyright 2026 Eglantine Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "shader_recompiler/frontend/ir/basic_block.h"
#include "shader_recompiler/frontend/ir/program.h"
#include "shader_recompiler/runtime_info.h"
#include "video_core/renderer_vulkan/nvn/nvn_input_use.h"

namespace Vulkan::Nvn {
namespace {
namespace IR = Shader::IR;

bool Forwards(IR::Opcode op) {
    switch (op) {
    case IR::Opcode::Phi:
    case IR::Opcode::Identity:
    case IR::Opcode::BitCastU32F32:
    case IR::Opcode::BitCastF32U32:
    case IR::Opcode::SelectU32:
    case IR::Opcode::SelectF32:
    case IR::Opcode::CompositeConstructU32x2:
    case IR::Opcode::CompositeConstructU32x3:
    case IR::Opcode::CompositeConstructU32x4:
    case IR::Opcode::CompositeExtractU32x2:
    case IR::Opcode::CompositeExtractU32x3:
    case IR::Opcode::CompositeExtractU32x4:
    case IR::Opcode::CompositeConstructF32x2:
    case IR::Opcode::CompositeConstructF32x3:
    case IR::Opcode::CompositeConstructF32x4:
    case IR::Opcode::CompositeExtractF32x2:
    case IR::Opcode::CompositeExtractF32x3:
    case IR::Opcode::CompositeExtractF32x4:
        return true;
    default:
        return false;
    }
}
}

InputUse InputUse::Of(const IR::Program& program) {
    struct Use {
        const IR::Inst* inst;
        size_t arg;
    };
    std::unordered_map<const IR::Inst*, std::vector<Use>> uses;
    std::vector<const IR::Inst*> loads;
    for (const IR::Block* const block : program.blocks) {
        for (const IR::Inst& inst : block->Instructions()) {
            if (inst.GetOpcode() == IR::Opcode::GetAttribute &&
                IR::IsGeneric(inst.Arg(0).Attribute())) {
                loads.push_back(&inst);
            }
            for (size_t arg = 0; arg < inst.NumArgs(); ++arg) {
                if (const IR::Inst* const source = inst.Arg(arg).TryInstRecursive()) {
                    uses[source].push_back({&inst, arg});
                }
            }
        }
    }
    constexpr IR::Type INTEGERS = IR::Type::U8 | IR::Type::U16 | IR::Type::U32 | IR::Type::U64 |
                                  IR::Type::U32x2 | IR::Type::U32x3 | IR::Type::U32x4;
    constexpr IR::Type FLOATS = IR::Type::F16 | IR::Type::F32 | IR::Type::F64 | IR::Type::F32x2 |
                                IR::Type::F32x3 | IR::Type::F32x4;
    InputUse result;
    for (const IR::Inst* const load : loads) {
        const u32 bit = 1U << IR::GenericAttributeIndex(load->Arg(0).Attribute());
        std::unordered_set<const IR::Inst*> visited{load};
        std::vector<const IR::Inst*> pending{load};
        while (!pending.empty()) {
            const IR::Inst* const value = pending.back();
            pending.pop_back();
            for (const Use& use : uses[value]) {
                const IR::Opcode op = use.inst->GetOpcode();
                if (Forwards(op)) {
                    if (visited.insert(use.inst).second) {
                        pending.push_back(use.inst);
                    }
                    continue;
                }
                if (IR::TypeOf(op) == IR::Type::Void) {
                    continue;
                }
                const IR::Type type = IR::ArgTypeOf(op, use.arg);
                result.integers |= True(type & INTEGERS) ? bit : 0U;
                result.floats |= True(type & FLOATS) ? bit : 0U;
            }
        }
    }
    return result;
}

bool InputUse::Correct(std::array<u8, MAX_VERTEX_ATTRIBUTES>& types) const {
    using Shader::AttributeType;
    bool changed = false;
    for (u32 location = 0; location < MAX_VERTEX_ATTRIBUTES; ++location) {
        const u32 bit = 1U << location;
        const auto type = static_cast<AttributeType>(types[location]);
        const bool is_integer =
            type == AttributeType::SignedInt || type == AttributeType::UnsignedInt;
        if (type == AttributeType::Disabled || ((integers ^ floats) & bit) == 0 ||
            is_integer == ((integers & bit) != 0)) {
            continue;
        }
        types[location] =
            static_cast<u8>(is_integer ? AttributeType::Float : AttributeType::UnsignedInt);
        changed = true;
    }
    return changed;
}

void InputUse::FillMissing(std::array<u8, MAX_VERTEX_ATTRIBUTES>& types) const {
    using Shader::AttributeType;
    for (u32 location = 0; location < MAX_VERTEX_ATTRIBUTES; ++location) {
        if (types[location] == static_cast<u8>(AttributeType::Disabled)) {
            const bool is_integer = ((integers & ~floats) & (1U << location)) != 0;
            types[location] = static_cast<u8>(is_integer ? AttributeType::UnsignedInt
                                                         : AttributeType::Float);
        }
    }
}

}
