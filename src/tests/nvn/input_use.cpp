// SPDX-FileCopyrightText: Copyright 2026 Eglantine Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <array>

#include <catch2/catch_test_macros.hpp>

#include "shader_recompiler/frontend/ir/ir_emitter.h"
#include "shader_recompiler/frontend/ir/program.h"
#include "shader_recompiler/runtime_info.h"
#include "video_core/renderer_vulkan/nvn/nvn_input_use.h"

namespace {
namespace IR = Shader::IR;
using Shader::AttributeType;
using Vulkan::Nvn::InputUse;
using Types = std::array<u8, Vulkan::Nvn::MAX_VERTEX_ATTRIBUTES>;

constexpr u8 Value(AttributeType type) {
    return static_cast<u8>(type);
}
}

TEST_CASE("NVN input use follows a vertex input to the operations that read it", "[nvn]") {
    Shader::ObjectPool<IR::Inst> pool;
    IR::Block block{pool};
    IR::Program program;
    program.stage = Shader::Stage::VertexB;
    program.blocks = {&block};
    IR::IREmitter ir{block};
    const auto input = [&](u32 location) {
        return ir.GetAttribute(IR::Attribute::Generic0X + location * 4);
    };
    const auto store = [&](const IR::F32& value) {
        ir.SetAttribute(IR::Attribute::PositionX, value, ir.Imm32(0));
    };
    store(ir.FPAdd(input(0), input(0)));
    const IR::U32 index{ir.IAdd(ir.BitCast<IR::U32>(input(1)), ir.Imm32(1))};
    store(ir.BitCast<IR::F32>(index));
    store(input(2));
    const IR::F32 mixed = input(3);
    store(ir.FPAdd(mixed, ir.Imm32(1.0f)));
    store(ir.BitCast<IR::F32>(IR::U32{ir.IAdd(ir.BitCast<IR::U32>(mixed), ir.Imm32(1))}));
    const IR::Value vector = ir.CompositeConstruct(input(4), input(5));
    store(ir.FPAdd(IR::F32{ir.CompositeExtract(vector, 0)}, ir.Imm32(1.0f)));

    const InputUse use = InputUse::Of(program);
    CHECK(use.integers == 0b01010U);
    CHECK((use.floats & 0b01111U) == 0b01001U);
    CHECK((use.floats & 0b10000U) != 0);
}

TEST_CASE("NVN input use corrects only what the program makes certain", "[nvn]") {
    const InputUse use{.integers = 0b11010U, .floats = 0b01101U};
    Types types{};
    types[0] = Value(AttributeType::UnsignedInt);
    types[1] = Value(AttributeType::Float);
    types[2] = Value(AttributeType::SignedScaled);
    types[3] = Value(AttributeType::Float);
    types[4] = Value(AttributeType::SignedInt);
    types[5] = Value(AttributeType::UnsignedInt);
    CHECK(use.Correct(types));
    CHECK(types[0] == Value(AttributeType::Float));
    CHECK(types[1] == Value(AttributeType::UnsignedInt));
    CHECK(types[2] == Value(AttributeType::SignedScaled));
    CHECK(types[3] == Value(AttributeType::Float));
    CHECK(types[4] == Value(AttributeType::SignedInt));
    CHECK(types[5] == Value(AttributeType::UnsignedInt));
    CHECK_FALSE(use.Correct(types));

    types[1] = Value(AttributeType::Disabled);
    CHECK_FALSE(use.Correct(types));
}

TEST_CASE("NVN input use gives a missing input the type its program reads", "[nvn]") {
    const InputUse use{.integers = 0b0110U, .floats = 0b0100U};
    Types types{};
    types.fill(Value(AttributeType::Disabled));
    types[3] = Value(AttributeType::SignedInt);
    use.FillMissing(types);
    CHECK(types[0] == Value(AttributeType::Float));
    CHECK(types[1] == Value(AttributeType::UnsignedInt));
    CHECK(types[2] == Value(AttributeType::Float));
    CHECK(types[3] == Value(AttributeType::SignedInt));
}
