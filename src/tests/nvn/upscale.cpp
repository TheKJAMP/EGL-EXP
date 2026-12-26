// SPDX-FileCopyrightText: Copyright 2026 Eglantine Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <span>
#include <string_view>
#include <tuple>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "common/literals.h"
#include "common/scope_exit.h"
#include "common/settings.h"
#include "tests/nvn/vulkan_fixture.h"
#include "video_core/nvn/guest_memory.h"
#include "video_core/nvn/record.h"
#include "video_core/nvn/shader/nvn_driver_layout.h"
#include "video_core/nvn/shader/nvn_program_map.h"
#include "video_core/nvn/sink.h"
#include "video_core/renderer_vulkan/nvn/nvn_compute_chain.h"
#include "video_core/renderer_vulkan/nvn/nvn_context.h"
#include "video_core/upscaler.h"

namespace {

namespace VC = VideoCommon::Nvn;
using namespace Common::Literals;
using namespace std::chrono_literals;
using NvnTest::HeadlessVulkan;
using NvnTest::MakeHeadlessVulkan;

using VideoCore::Upscaler::Backend;
using VideoCore::Upscaler::ClippedUpscaleRects;
using VideoCore::Upscaler::ComputeChainEntry;
using VideoCore::Upscaler::DlaaRequestStage;
using VideoCore::Upscaler::GameRect;
using VideoCore::Upscaler::Rect;

constexpr u32 NVN_FORMAT_RGBA8 = 0x25;
constexpr u32 NVN_FORMAT_RGBA8_SRGB = 0x37;
constexpr u32 POOL_CPU_NO_ACCESS = 1;
constexpr u32 POOL_CPU_CACHED = 4;
constexpr u64 TEXTURE_POOL_VA = 0x1000'0000;
constexpr u64 BUFFER_POOL_VA = 0x2000'0000;
constexpr size_t TEXTURE_POOL_BYTES = 16_MiB;
constexpr size_t BUFFER_POOL_BYTES = 8_MiB;

class FakeMemory final : public VC::GuestMemory {
public:
    u8* Add(u64 va, size_t size, size_t alignment = 4096) {
        Region region;
        region.base = va;
        region.size = size;
        region.raw.resize(size + alignment);
        const auto raw = reinterpret_cast<uintptr_t>(region.raw.data());
        region.data = reinterpret_cast<u8*>((raw + alignment - 1) / alignment * alignment);
        std::memset(region.data, 0, size);
        regions.push_back(std::move(region));
        return regions.back().data;
    }
    bool Read(u64 va, void* dst, size_t size) override {
        const u8* source = Find(va, size);
        if (!source) {
            return false;
        }
        std::memcpy(dst, source, size);
        return true;
    }
    bool Write(u64 va, const void* src, size_t size) override {
        u8* target = Find(va, size);
        if (!target) {
            return false;
        }
        std::memcpy(target, src, size);
        return true;
    }
    u8* Pointer(u64 va) override {
        return Find(va, 1);
    }

private:
    struct Region {
        u64 base{};
        size_t size{};
        std::vector<u8> raw;
        u8* data{};
    };
    u8* Find(u64 va, size_t size) {
        for (Region& region : regions) {
            if (va >= region.base && va - region.base <= region.size &&
                size <= region.size - (va - region.base)) {
                return region.data + (va - region.base);
            }
        }
        return nullptr;
    }
    std::vector<Region> regions;
};

template <typename T>
void Push(std::vector<u64>& list, VC::Op op, const T& payload, std::span<const u8> extra = {},
          u16 flags = 0) {
    const size_t bytes = sizeof(T) + extra.size();
    const size_t words = 1 + (bytes + 7) / 8;
    const size_t at = list.size();
    list.resize(at + words, 0);
    auto* header = reinterpret_cast<VC::RecordHeader*>(&list[at]);
    header->op = static_cast<u16>(op);
    header->flags = flags;
    header->size = static_cast<u32>(words * 8);
    auto* out = reinterpret_cast<u8*>(&list[at + 1]);
    std::memcpy(out, &payload, sizeof(T));
    if (!extra.empty()) {
        std::memcpy(out + sizeof(T), extra.data(), extra.size());
    }
}

void PushEnd(std::vector<u64>& list) {
    const size_t at = list.size();
    list.resize(at + 1, 0);
    auto* header = reinterpret_cast<VC::RecordHeader*>(&list[at]);
    header->op = static_cast<u16>(VC::Op::End);
    header->size = 8;
}

template <typename T>
std::span<const u8> Bytes(const T& value) {
    return {reinterpret_cast<const u8*>(&value), sizeof(T)};
}

void Put32(std::vector<u8>& bytes, size_t offset, u32 value) {
    std::memcpy(bytes.data() + offset, &value, sizeof(value));
}

VC::Submission MakeSubmission(u64 seq, std::vector<u64> list, std::vector<u64> retained) {
    VC::Submission submission{};
    submission.seq = seq;
    submission.queue = 0;
    submission.lists.push_back(std::move(list));
    submission.retained_serials = std::move(retained);
    return submission;
}

struct Color {
    u8 r;
    u8 g;
    u8 b;
    u8 a;
};

constexpr std::array<Color, 4> QuadrantColors{{
    {220, 40, 20, 255},
    {30, 200, 40, 255},
    {20, 50, 210, 255},
    {230, 230, 230, 255},
}};

std::array<float, 4> Normalized(const Color& color) {
    return {color.r / 255.0f, color.g / 255.0f, color.b / 255.0f, color.a / 255.0f};
}

VC::ClearTexturePayload ClearRect(u64 serial, u32 x, u32 y, u32 width, u32 height,
                                  const Color& color) {
    VC::ClearTexturePayload clear{};
    clear.texture = {.serial = serial, .level = 0, .layer = 0};
    clear.region = {static_cast<s32>(x), static_cast<s32>(y), 0, static_cast<s32>(width),
                    static_cast<s32>(height), 1};
    clear.layer_count = 1;
    const auto rgba = Normalized(color);
    std::memcpy(clear.color, rgba.data(), sizeof(rgba));
    return clear;
}

void ClearQuadrants(std::vector<u64>& list, u64 serial, u32 width, u32 height) {
    for (u32 index = 0; index < QuadrantColors.size(); ++index) {
        const u32 qx = (index % 2) * (width / 2);
        const u32 qy = (index / 2) * (height / 2);
        Push(list, VC::Op::ClearTexture,
             ClearRect(serial, qx, qy, width / 2, height / 2, QuadrantColors[index]), {}, 0xF);
    }
}

VC::CopyBufferTexturePayload CopyToBuffer(u64 address, u64 texture, u32 width, u32 height) {
    VC::CopyBufferTexturePayload copy{};
    copy.buffer = address;
    copy.texture = {.serial = texture, .level = 0, .layer = 0};
    copy.region = {0, 0, 0, static_cast<s32>(width), static_cast<s32>(height), 1};
    return copy;
}

VC::TextureDesc MakeTexture(u64 serial, u32 format, u32 width, u32 height, u64 offset) {
    VC::TextureDesc desc{};
    desc.target = 1;
    desc.format = static_cast<s32>(format);
    desc.width = width;
    desc.height = height;
    desc.depth = 1;
    desc.levels = 1;
    desc.serial = serial;
    desc.pool_serial = 1;
    desc.pool_offset = offset;
    return desc;
}

VC::EvaluateDlssPayload DlssRequest(u64 input, u64 output, s32 input_width, s32 input_height,
                                    s32 output_width, s32 output_height) {
    VC::EvaluateDlssPayload payload{};
    payload.input.texture = {.serial = input, .level = 0, .layer = 0};
    payload.output.texture = {.serial = output, .level = 0, .layer = 0};
    payload.input_width = input_width;
    payload.input_height = input_height;
    payload.output_width = output_width;
    payload.output_height = output_height;
    payload.motion_scale[0] = 1.0f;
    payload.motion_scale[1] = 1.0f;
    payload.pre_exposure = 1.0f;
    payload.flags = VC::DLSS_FLAG_LDR;
    return payload;
}

struct ProgramSpec {
    u64 serial{};
    std::array<u32, 3> threads{128, 1, 1};
    u32 textures{};
    u32 images{};
    u32 push_words{};
    std::vector<u32> code_words;
};

VC::ProgramDesc MakeProgram(const ProgramSpec& spec) {
    const u32 inst_bytes = static_cast<u32>(spec.code_words.size() * sizeof(u32));
    const u32 c1_offset = (inst_bytes + 0xff) / 0x100 * 0x100;
    std::vector<u8> control(0x100, 0);
    Put32(control, 0, VC::ControlMagic);
    Put32(control, 4, VC::ControlVersion);
    Put32(control, 0x38, inst_bytes);
    Put32(control, 0x40, c1_offset);
    Put32(control, 0x44, c1_offset);
    control[0x4c] = 12;
    control[0x56] = 5;
    for (size_t axis = 0; axis < 3; ++axis) {
        Put32(control, 0x58 + axis * 4, spec.threads[axis]);
    }
    control[0xa9] = static_cast<u8>(spec.push_words);
    control[0xb3] = static_cast<u8>(spec.textures);
    control[0xb6] = static_cast<u8>(spec.images);
    const u32 align = VC::ComputeEntryTableAlign;
    const u32 tables = (0x10 + spec.push_words * 4 + align - 1) / align * align;
    const u32 total = tables + (spec.textures + spec.images) * VC::HandleStride;
    control[0xba] = static_cast<u8>(total);
    control[0xbb] = static_cast<u8>(total >> 8);
    std::vector<u8> code(c1_offset, 0);
    std::memcpy(code.data(), spec.code_words.data(), inst_bytes);
    VC::ProgramDesc desc{};
    desc.serial = spec.serial;
    desc.control[5] = std::move(control);
    desc.code[5] = std::move(code);
    desc.stage_mask = 1u << 5;
    return desc;
}

std::vector<u32> TensorCode() {
    return {0x0000023c, 0, 0, 0};
}

std::vector<u32> TensorSrgbDecodeCode() {
    return {0x0000023c, 0,           0,          0, 0x00000434, 0x292d292d, 0,
            0,          0x00000832, 0x40cc40cc, 0,          0};
}

void BindComputeProgram(std::vector<u64>& list, u64 serial) {
    Push(list, VC::Op::BindProgram, VC::BindProgramPayload{.program_serial = serial,
                                                           .stages = 1u << 5});
}

void BindTexture(std::vector<u64>& list, u64 handle) {
    Push(list, VC::Op::BindTextures,
         VC::BindHandlesPayload{.stage = 5, .first = 0, .count = 1}, Bytes(handle));
}

void BindImages(std::vector<u64>& list, const std::vector<u64>& handles) {
    Push(list, VC::Op::BindImages,
         VC::BindHandlesPayload{.stage = 5, .first = 0, .count = static_cast<u32>(handles.size())},
         {reinterpret_cast<const u8*>(handles.data()), handles.size() * sizeof(u64)});
}

void Dispatch(std::vector<u64>& list, u32 x = 1) {
    Push(list, VC::Op::Dispatch, VC::DispatchPayload{.x = x, .y = 1, .z = 1});
}

struct Rig {
    explicit Rig(HeadlessVulkan& vulkan)
        : context(*vulkan.device, vulkan.submit_mutex, nullptr, {}) {
        memory.Add(TEXTURE_POOL_VA, TEXTURE_POOL_BYTES);
        readback = memory.Add(BUFFER_POOL_VA, BUFFER_POOL_BYTES);
        std::memset(readback, 0xCD, BUFFER_POOL_BYTES);
        context.SetGuestMemory(&memory);
        context.CreatePool({.serial = 1, .guest_address = TEXTURE_POOL_VA,
                            .size = TEXTURE_POOL_BYTES, .flags = POOL_CPU_NO_ACCESS});
        context.CreatePool({.serial = 2, .guest_address = BUFFER_POOL_VA,
                            .size = BUFFER_POOL_BYTES, .flags = POOL_CPU_CACHED});
    }

    void Submit(std::vector<u64> list, std::vector<u64> retained,
                std::vector<u64> texture_ids = {}) {
        PushEnd(list);
        VC::Submission submission = MakeSubmission(++seq, std::move(list), std::move(retained));
        if (!texture_ids.empty()) {
            submission.texture_pool_snapshot = VC::IdSnapshot{
                std::make_shared<const std::vector<u64>>(std::move(texture_ids))};
        }
        context.Submit(std::move(submission));
        REQUIRE(context.Wait(seq, 60s));
    }

    std::vector<u8> ReadTexture(u64 serial, u32 width, u32 height) {
        std::memset(readback, 0xCD, BUFFER_POOL_BYTES);
        std::vector<u64> list;
        Push(list, VC::Op::CopyTextureToBuffer, CopyToBuffer(BUFFER_POOL_VA, serial, width, height));
        Submit(std::move(list), {serial});
        const size_t bytes = static_cast<size_t>(width) * height * 4;
        return std::vector<u8>(readback, readback + bytes);
    }

    FakeMemory memory;
    Vulkan::Nvn::Context context;
    u8* readback{};
    u64 seq{};
};

bool RectEq(const Rect& lhs, const Rect& rhs) {
    return lhs.x == rhs.x && lhs.y == rhs.y && lhs.width == rhs.width &&
           lhs.height == rhs.height;
}

bool Near(u8 value, int expected, int tolerance) {
    return std::abs(int(value) - expected) <= tolerance;
}

double SrgbToLinear(double value) {
    return value < 0.04045 ? value / 12.92 : std::pow((value + 0.055) / 1.055, 2.4);
}

u8 LinearByte(u8 srgb) {
    const double linear = SrgbToLinear(srgb / 255.0);
    return static_cast<u8>(std::lround(std::clamp(linear, 0.0, 1.0) * 255.0));
}

}

TEST_CASE("NVN upscale: rectangle clipping keeps the visible input and output rectangles",
          "[nvn][upscale]") {
    const auto identity = VideoCore::Upscaler::ClipUpscaleRects(
        GameRect{0, 0, 8, 8}, GameRect{0, 0, 16, 16}, 8, 8, 16, 16);
    REQUIRE(identity);
    CHECK(RectEq(identity->input, Rect{0, 0, 8, 8}));
    CHECK(RectEq(identity->output, Rect{0, 0, 16, 16}));
    CHECK_FALSE(identity->clipped);

    const auto inset = VideoCore::Upscaler::ClipUpscaleRects(
        GameRect{4, 2, 4, 4}, GameRect{8, 4, 8, 8}, 8, 8, 16, 16);
    REQUIRE(inset);
    CHECK(RectEq(inset->input, Rect{4, 2, 4, 4}));
    CHECK(RectEq(inset->output, Rect{8, 4, 8, 8}));
    CHECK_FALSE(inset->clipped);

    const auto clipped_input = VideoCore::Upscaler::ClipUpscaleRects(
        GameRect{-2, 0, 8, 8}, GameRect{0, 0, 8, 8}, 8, 8, 8, 8);
    REQUIRE(clipped_input);
    CHECK(RectEq(clipped_input->input, Rect{0, 0, 6, 8}));
    CHECK(RectEq(clipped_input->output, Rect{0, 0, 8, 8}));
    CHECK(clipped_input->clipped);

    const auto clipped_output = VideoCore::Upscaler::ClipUpscaleRects(
        GameRect{0, 0, 8, 8}, GameRect{4, 0, 8, 8}, 8, 8, 8, 8);
    REQUIRE(clipped_output);
    CHECK(RectEq(clipped_output->input, Rect{0, 0, 4, 8}));
    CHECK(RectEq(clipped_output->output, Rect{4, 0, 4, 8}));
    CHECK(clipped_output->clipped);

    CHECK_FALSE(VideoCore::Upscaler::ClipUpscaleRects(GameRect{0, 0, 0, 8},
                                                      GameRect{0, 0, 8, 8}, 8, 8, 8, 8));
    CHECK_FALSE(VideoCore::Upscaler::ClipUpscaleRects(GameRect{0, 0, -1, 8},
                                                      GameRect{0, 0, 8, 8}, 8, 8, 8, 8));
    CHECK_FALSE(VideoCore::Upscaler::ClipUpscaleRects(GameRect{0, 0, 8, 8},
                                                      GameRect{0, 0, 8, 8}, 0, 0, 8, 8));
    CHECK_FALSE(VideoCore::Upscaler::ClipUpscaleRects(
        GameRect{0, 0, std::int64_t{INT32_MAX} + 1, 8}, GameRect{0, 0, 8, 8}, 8, 8, 8, 8));
    CHECK_FALSE(VideoCore::Upscaler::ClipUpscaleRects(GameRect{8, 0, 8, 8},
                                                      GameRect{0, 0, 8, 8}, 8, 8, 8, 8));
}

TEST_CASE("NVN upscale: DLAA request staging and promotion boundary rules", "[nvn][upscale]") {
    using VideoCore::Upscaler::PromoteNearNativeToDlaa;
    using VideoCore::Upscaler::SelectDlaaRequestStage;
    using VideoCore::Upscaler::UpscaleInputFitsOutput;
    CHECK(SelectDlaaRequestStage(1920, 1080, 1920, 1080) == DlaaRequestStage::Dlaa);
    CHECK(SelectDlaaRequestStage(1921, 1080, 1920, 1080) == DlaaRequestStage::DlaaCrop);
    CHECK(SelectDlaaRequestStage(1922, 1082, 1920, 1080) == DlaaRequestStage::DlaaCrop);
    CHECK(SelectDlaaRequestStage(1923, 1080, 1920, 1080) == DlaaRequestStage::Fsr);
    CHECK(SelectDlaaRequestStage(1922, 1083, 1920, 1080) == DlaaRequestStage::Fsr);
    CHECK(SelectDlaaRequestStage(1919, 1080, 1920, 1080) == DlaaRequestStage::Dlss);
    CHECK(SelectDlaaRequestStage(1920, 1079, 1920, 1080) == DlaaRequestStage::Dlss);

    CHECK(PromoteNearNativeToDlaa(Backend::Dlss, 1920, 1080, 1920, 1080) == Backend::Dlaa);
    CHECK(PromoteNearNativeToDlaa(Backend::Dlss, 1922, 1082, 1920, 1080) == Backend::Dlaa);
    CHECK(PromoteNearNativeToDlaa(Backend::Dlss, 1923, 1080, 1920, 1080) == Backend::Dlss);
    CHECK(PromoteNearNativeToDlaa(Backend::Dlss, 1280, 720, 1920, 1080) == Backend::Dlss);
    CHECK(PromoteNearNativeToDlaa(Backend::Fsr, 1920, 1080, 1920, 1080) == Backend::Fsr);
    CHECK(PromoteNearNativeToDlaa(Backend::Bilinear, 1920, 1080, 1920, 1080) ==
          Backend::Bilinear);

    CHECK(UpscaleInputFitsOutput(1900, 1000, 1920, 1080));
    CHECK(UpscaleInputFitsOutput(1922, 1082, 1920, 1080));
    CHECK_FALSE(UpscaleInputFitsOutput(1923, 1080, 1920, 1080));
    CHECK_FALSE(UpscaleInputFitsOutput(1920, 1083, 1920, 1080));
}

TEST_CASE("NVN upscale: NDSR and compute chain rules pick the scene colour", "[nvn][upscale]") {
    const std::array<u32, 3> ndsr{128, 1, 1};
    CHECK(VideoCore::Upscaler::IsNdsrDispatchShape(ndsr, 1, 2, 32));
    CHECK_FALSE(VideoCore::Upscaler::IsNdsrDispatchShape({128, 1, 2}, 1, 2, 32));
    CHECK_FALSE(VideoCore::Upscaler::IsNdsrDispatchShape({64, 1, 1}, 1, 2, 32));
    CHECK_FALSE(VideoCore::Upscaler::IsNdsrDispatchShape(ndsr, 2, 2, 32));
    CHECK_FALSE(VideoCore::Upscaler::IsNdsrDispatchShape(ndsr, 1, 1, 32));
    CHECK_FALSE(VideoCore::Upscaler::IsNdsrDispatchShape(ndsr, 1, 2, 31));

    CHECK(VideoCore::Upscaler::IsUpscaleNetworkDispatch(ndsr, 1, 2, 32, true,
                                                        Rect{0, 0, 854, 480},
                                                        Rect{0, 0, 1920, 1080}));
    CHECK(VideoCore::Upscaler::IsUpscaleNetworkDispatch(ndsr, 1, 2, 32, true,
                                                        Rect{0, 0, 854, 480},
                                                        Rect{0, 0, 854, 480}));
    CHECK_FALSE(VideoCore::Upscaler::IsUpscaleNetworkDispatch(ndsr, 1, 2, 32, false,
                                                             Rect{0, 0, 854, 480},
                                                             Rect{0, 0, 1920, 1080}));
    CHECK_FALSE(VideoCore::Upscaler::IsUpscaleNetworkDispatch(ndsr, 1, 2, 32, true,
                                                             Rect{0, 0, 1920, 1080},
                                                             Rect{0, 0, 854, 480}));
    CHECK_FALSE(VideoCore::Upscaler::IsUpscaleNetworkDispatch(ndsr, 1, 2, 32, true,
                                                             Rect{0, 0, 0, 480},
                                                             Rect{0, 0, 1920, 1080}));

    Rect input{};
    Rect output{};
    CHECK(VideoCore::Upscaler::DecodeNdsrRects(
        std::array<u32, 8>{0, 0, 639, 359, 0, 0, 1279, 719}, input, output, 640, 360, 1280, 720));
    CHECK(RectEq(input, Rect{0, 0, 640, 360}));
    CHECK(RectEq(output, Rect{0, 0, 1280, 720}));
    CHECK(VideoCore::Upscaler::DecodeNdsrRects(
        std::array<u32, 8>{0, 0, 1, 1, 0, 0, 1, 1}, input, output, 640, 360, 1280, 720));
    CHECK_FALSE(VideoCore::Upscaler::DecodeNdsrRects(
        std::array<u32, 8>{0, 0, UINT32_MAX, 359, 0, 0, 1279, 719}, input, output, 640, 360, 1280,
        720));
    CHECK_FALSE(VideoCore::Upscaler::DecodeNdsrRects(
        std::array<u32, 8>{0, 0, 640, 359, 0, 0, 1279, 719}, input, output, 640, 360, 1280, 720));
    CHECK_FALSE(VideoCore::Upscaler::DecodeNdsrRects(std::array<u32, 4>{}, input, output, 640,
                                                     360, 1280, 720));

    const std::array<u32, 4> tensor{0x0000023c, 0, 0, 0};
    CHECK(VideoCore::Upscaler::CodeUsesTensorMath(Bytes(tensor)));
    const std::array<u32, 4> plain{0x0000023d, 0, 0, 0};
    CHECK_FALSE(VideoCore::Upscaler::CodeUsesTensorMath(Bytes(plain)));
    const std::array<u32, 4> short_code{0, 0, 0};
    CHECK_FALSE(VideoCore::Upscaler::CodeUsesTensorMath(Bytes(short_code)));
    const auto decode = TensorSrgbDecodeCode();
    CHECK(VideoCore::Upscaler::CodeDecodesSrgb(
        {reinterpret_cast<const u8*>(decode.data()), decode.size() * sizeof(u32)}));
    const std::array<u32, 4> threshold_only{0x00000434, 0x292d292d, 0, 0};
    CHECK_FALSE(VideoCore::Upscaler::CodeDecodesSrgb(Bytes(threshold_only)));

    CHECK(VideoCore::Upscaler::NetworkTextureSerial(42, 0) == 42);
    CHECK(VideoCore::Upscaler::NetworkTextureSerial(42, 77) == 77);

    ComputeChainEntry producer;
    producer.sampled = {5, 11, 0, 0, 0, 0, 0, 0};
    producer.written = {11, 0, 0, 0};
    ComputeChainEntry prepass;
    prepass.written = {5, 0, 0, 0};
    const auto is_colour = [](u64 serial) { return serial != 99; };
    const std::array<ComputeChainEntry, 1> chain{producer};
    CHECK(VideoCore::Upscaler::FindNetworkColour(chain, 11, is_colour) == 5);
    const std::array<ComputeChainEntry, 2> with_prepass{producer, prepass};
    CHECK(VideoCore::Upscaler::FindNetworkColour(with_prepass, 11, is_colour) == 0);
    CHECK(VideoCore::Upscaler::FindNetworkColour(chain, 12, is_colour) == 12);
    CHECK(VideoCore::Upscaler::FindNetworkColour(chain, 0, is_colour) == 0);
    ComputeChainEntry non_colour;
    non_colour.sampled = {99, 0, 0, 0, 0, 0, 0, 0};
    non_colour.written = {11, 0, 0, 0};
    const std::array<ComputeChainEntry, 1> rejected{non_colour};
    CHECK(VideoCore::Upscaler::FindNetworkColour(rejected, 11, is_colour) == 0);
}

TEST_CASE("NVN upscale: DLSS reads a replaced network's colour as HDR", "[nvn][upscale]") {
    using VideoCore::Upscaler::DescribeDlssColour;
    const auto standard =
        DescribeDlssColour(VideoCore::Upscaler::REPLACEMENT_DLSS_COLOUR, false, false, false);
    CHECK(standard.hdr);
    CHECK(standard.auto_exposure);
    const auto off = DescribeDlssColour(0, false, false, false);
    CHECK_FALSE(off.hdr);
    CHECK_FALSE(off.auto_exposure);
    const auto fixed_exposure = DescribeDlssColour(2, false, false, false);
    CHECK(fixed_exposure.hdr);
    CHECK_FALSE(fixed_exposure.auto_exposure);
    CHECK_FALSE(DescribeDlssColour(0, true, false, true).auto_exposure);
    CHECK(DescribeDlssColour(0, true, false, false).auto_exposure);
}

TEST_CASE("NVN upscale: the compute chain ignores handles left by earlier programs",
          "[nvn][upscale]") {
    using namespace VideoCommon::Nvn;
    constexpr u64 Scene = 5;
    constexpr u64 Packed = 11;
    constexpr u64 Weights = 7;
    std::array<u64, 8> textures{21, 22, 23, Scene, 24, Weights, 25, 26};
    std::array<u64, 8> images{31, Weights, Packed, Scene, 0, 0, 0, 0};
    const auto binding = [](DescriptorKind kind, HandleSource source, u32 slot, bool written) {
        DescriptorBinding result;
        result.kind = kind;
        result.texture.source = source;
        result.texture.slot = slot;
        result.is_written = written;
        return result;
    };
    const auto entry_of = [&](const std::vector<DescriptorBinding>& bindings) {
        return Vulkan::Nvn::ComputeChainEntryOf(
            bindings, [&](const DescriptorBinding& used, u32) {
                return used.kind == DescriptorKind::StorageImage ? images[used.texture.slot]
                                                                 : textures[used.texture.slot];
            });
    };
    const auto pack = entry_of({
        binding(DescriptorKind::CombinedImageSampler, HandleSource::ComputeTexture, 3, false),
        binding(DescriptorKind::CombinedImageSampler, HandleSource::ComputeTexture, 5, false),
        binding(DescriptorKind::StorageImage, HandleSource::ComputeImage, 2, true),
    });
    CHECK(pack.sampled == std::array<u64, 8>{Scene, Weights});
    CHECK(pack.written == std::array<u64, 8>{Packed});
    const auto weights = entry_of({
        binding(DescriptorKind::CombinedImageSampler, HandleSource::ComputeTexture, 4, false),
        binding(DescriptorKind::StorageImage, HandleSource::ComputeImage, 1, true),
        binding(DescriptorKind::StorageImage, HandleSource::ComputeImage, 3, false),
    });
    CHECK(weights.sampled == std::array<u64, 8>{24, Scene});
    CHECK(weights.written == std::array<u64, 8>{Weights});
    images[4] = 41;
    const auto by_memory =
        entry_of({binding(DescriptorKind::StorageImage, HandleSource::Program, 4, true)});
    CHECK(by_memory.written == std::array<u64, 8>{41});
    const std::array<VideoCore::Upscaler::ComputeChainEntry, 2> chain{pack, weights};
    CHECK(VideoCore::Upscaler::FindNetworkColour(chain, Packed, [](u64) { return true; }) == Scene);
}

TEST_CASE("NVN upscale: EvaluateDlss copies an equal-size framebuffer exactly",
          "[nvn][upscale]") {
    auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    Rig rig{*vulkan};
    rig.context.CreateTexture(MakeTexture(10, NVN_FORMAT_RGBA8, 8, 8, 0));
    rig.context.CreateTexture(MakeTexture(11, NVN_FORMAT_RGBA8, 12, 12, 4_MiB));
    std::vector<u64> list;
    ClearQuadrants(list, 10, 8, 8);
    Push(list, VC::Op::ClearTexture, ClearRect(11, 0, 0, 12, 12, {255, 0, 255, 255}), {}, 0xF);
    VC::EvaluateDlssPayload payload = DlssRequest(10, 11, 8, 8, 8, 8);
    payload.output_base = {2, 2};
    Push(list, VC::Op::EvaluateDlss, payload);
    Push(list, VC::Op::CopyTextureToBuffer, CopyToBuffer(BUFFER_POOL_VA, 11, 12, 12));
    rig.Submit(std::move(list), {10, 11});

    const std::vector<u8> output(rig.readback, rig.readback + 12u * 12u * 4u);
    for (u32 y = 0; y < 12; ++y) {
        for (u32 x = 0; x < 12; ++x) {
            const size_t at = (static_cast<size_t>(y) * 12 + x) * 4;
            const bool inside = x >= 2 && x < 10 && y >= 2 && y < 10;
            if (!inside) {
                INFO("outside pixel " << x << "," << y);
                CHECK(output[at] == 255);
                CHECK(output[at + 1] == 0);
                CHECK(output[at + 2] == 255);
                CHECK(output[at + 3] == 255);
                continue;
            }
            const u32 ix = x - 2;
            const u32 iy = y - 2;
            const Color expected =
                QuadrantColors[(iy >= 4 ? 2 : 0) + (ix >= 4 ? 1 : 0)];
            INFO("inside pixel " << x << "," << y);
            CHECK(output[at] == expected.r);
            CHECK(output[at + 1] == expected.g);
            CHECK(output[at + 2] == expected.b);
            CHECK(output[at + 3] == expected.a);
        }
    }
    const Vulkan::Nvn::ContextStats stats = rig.context.Stats();
    CHECK(stats.ops_failed == 0);
    CHECK(stats.ops_unsupported == 0);
}

TEST_CASE("NVN upscale: EvaluateDlss upscales quadrants with FSR1 at the output extent",
          "[nvn][upscale]") {
    auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    const int saved_sharpening = Settings::values.fsr_sharpening_slider.GetValue();
    Settings::values.fsr_sharpening_slider.SetValue(0);
    SCOPE_EXIT { Settings::values.fsr_sharpening_slider.SetValue(saved_sharpening); };

    Rig rig{*vulkan};
    rig.context.CreateTexture(MakeTexture(10, NVN_FORMAT_RGBA8, 8, 8, 0));
    rig.context.CreateTexture(MakeTexture(11, NVN_FORMAT_RGBA8, 16, 16, 4_MiB));
    std::vector<u64> list;
    ClearQuadrants(list, 10, 8, 8);
    Push(list, VC::Op::ClearTexture, ClearRect(11, 0, 0, 16, 16, {255, 0, 255, 255}), {}, 0xF);
    Push(list, VC::Op::EvaluateDlss, DlssRequest(10, 11, 8, 8, 16, 16));
    Push(list, VC::Op::CopyTextureToBuffer, CopyToBuffer(BUFFER_POOL_VA, 11, 16, 16));
    rig.Submit(std::move(list), {10, 11});

    const std::vector<u8> output(rig.readback, rig.readback + 16u * 16u * 4u);
    constexpr int tolerance = 24;
    const auto check_pixel = [&](u32 x, u32 y, const Color& expected, int tol) {
        const size_t at = (static_cast<size_t>(y) * 16 + x) * 4;
        INFO("pixel " << x << "," << y);
        CHECK(Near(output[at], expected.r, tol));
        CHECK(Near(output[at + 1], expected.g, tol));
        CHECK(Near(output[at + 2], expected.b, tol));
        CHECK(Near(output[at + 3], expected.a, tol));
    };
    for (const auto& [x, y, index] :
         std::array<std::tuple<u32, u32, size_t>, 4>{{{0, 0, 0}, {15, 0, 1}, {0, 15, 2}, {15, 15, 3}}}) {
        check_pixel(x, y, QuadrantColors[index], tolerance);
    }
    for (u32 y = 0; y < 16; ++y) {
        for (u32 x = 0; x < 16; ++x) {
            if (x >= 6 && x <= 9) {
                continue;
            }
            if (y >= 6 && y <= 9) {
                continue;
            }
            const Color expected = QuadrantColors[(y >= 8 ? 2 : 0) + (x >= 8 ? 1 : 0)];
            check_pixel(x, y, expected, tolerance);
        }
    }
    const Vulkan::Nvn::ContextStats stats = rig.context.Stats();
    CHECK(stats.ops_failed == 0);
    CHECK(stats.ops_unsupported == 0);
}

TEST_CASE("NVN upscale: EvaluateDlss clips a partly outside input rectangle",
          "[nvn][upscale]") {
    auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    const int saved_sharpening = Settings::values.fsr_sharpening_slider.GetValue();
    Settings::values.fsr_sharpening_slider.SetValue(0);
    SCOPE_EXIT { Settings::values.fsr_sharpening_slider.SetValue(saved_sharpening); };

    Rig rig{*vulkan};
    rig.context.CreateTexture(MakeTexture(10, NVN_FORMAT_RGBA8, 8, 8, 0));
    rig.context.CreateTexture(MakeTexture(11, NVN_FORMAT_RGBA8, 8, 8, 4_MiB));
    std::vector<u64> list;
    ClearQuadrants(list, 10, 8, 8);
    Push(list, VC::Op::ClearTexture, ClearRect(11, 0, 0, 8, 8, {255, 0, 255, 255}), {}, 0xF);
    VC::EvaluateDlssPayload payload = DlssRequest(10, 11, 8, 8, 8, 8);
    payload.input_base = {-4, 0};
    Push(list, VC::Op::EvaluateDlss, payload);
    Push(list, VC::Op::CopyTextureToBuffer, CopyToBuffer(BUFFER_POOL_VA, 11, 8, 8));
    rig.Submit(std::move(list), {10, 11});

    const std::vector<u8> output(rig.readback, rig.readback + 8u * 8u * 4u);
    const auto top_right = (0u * 8 + 7u) * 4;
    const auto bottom_right = (7u * 8 + 7u) * 4;
    INFO("top right " << int(output[top_right]) << "," << int(output[top_right + 1]) << ","
                      << int(output[top_right + 2]));
    CHECK(output[top_right] > 150);
    CHECK(output[top_right + 1] < 120);
    CHECK(output[top_right + 2] < 120);
    CHECK(output[bottom_right + 2] > 130);
    CHECK(output[bottom_right + 1] < 120);
    const Vulkan::Nvn::ContextStats stats = rig.context.Stats();
    CHECK(stats.ops_failed == 0);
    CHECK(stats.ops_unsupported == 0);
}

TEST_CASE("NVN upscale: EvaluateDlss rejects an empty rectangle without touching the output",
          "[nvn][upscale]") {
    auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    Rig rig{*vulkan};
    rig.context.CreateTexture(MakeTexture(10, NVN_FORMAT_RGBA8, 8, 8, 0));
    rig.context.CreateTexture(MakeTexture(11, NVN_FORMAT_RGBA8, 8, 8, 4_MiB));
    std::vector<u64> list;
    ClearQuadrants(list, 10, 8, 8);
    Push(list, VC::Op::ClearTexture, ClearRect(11, 0, 0, 8, 8, {0, 0, 255, 255}), {}, 0xF);
    Push(list, VC::Op::EvaluateDlss, DlssRequest(10, 11, 0, 8, 8, 8));
    Push(list, VC::Op::CopyTextureToBuffer, CopyToBuffer(BUFFER_POOL_VA, 11, 8, 8));
    rig.Submit(std::move(list), {10, 11});

    const std::vector<u8> output(rig.readback, rig.readback + 8u * 8u * 4u);
    for (size_t i = 0; i < output.size(); i += 4) {
        CHECK(output[i] == 0);
        CHECK(output[i + 1] == 0);
        CHECK(output[i + 2] == 255);
        CHECK(output[i + 3] == 255);
    }
    const Vulkan::Nvn::ContextStats stats = rig.context.Stats();
    CHECK(stats.ops_failed >= 1);
    CHECK(stats.ops_unsupported == 0);
}

TEST_CASE("NVN upscale: an NDSR dispatch decodes sRGB into a linear output", "[nvn][upscale]") {
    auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    Rig rig{*vulkan};
    rig.context.CreateTexture(MakeTexture(10, NVN_FORMAT_RGBA8, 8, 8, 0));
    rig.context.CreateTexture(MakeTexture(11, NVN_FORMAT_RGBA8, 8, 8, 4_MiB));
    rig.context.CreateProgram(MakeProgram(ProgramSpec{
        .serial = 100,
        .threads = {128, 1, 1},
        .textures = 1,
        .images = 2,
        .push_words = 8,
        .code_words = TensorSrgbDecodeCode(),
    }));

    constexpr u64 INPUT_ID = 1;
    constexpr u64 OUTPUT_ID = 2;
    std::vector<u64> list;
    ClearQuadrants(list, 10, 8, 8);
    Push(list, VC::Op::ClearTexture, ClearRect(11, 0, 0, 8, 8, {255, 0, 255, 255}), {}, 0xF);
    BindComputeProgram(list, 100);
    const std::array<u32, 8> words{0, 0, 7, 7, 0, 0, 7, 7};
    Push(list, VC::Op::PushConstants,
         VC::PushConstantsPayload{.compute = 1, .offset = 0, .size = sizeof(words)},
         {reinterpret_cast<const u8*>(words.data()), sizeof(words)});
    BindTexture(list, INPUT_ID);
    BindImages(list, {0, OUTPUT_ID});
    Dispatch(list);
    Push(list, VC::Op::CopyTextureToBuffer, CopyToBuffer(BUFFER_POOL_VA, 11, 8, 8));
    rig.Submit(std::move(list), {100, 10, 11, 1, 2}, {0, 10, 11});

    const std::vector<u8> output(rig.readback, rig.readback + 8u * 8u * 4u);
    for (u32 y = 0; y < 8; ++y) {
        for (u32 x = 0; x < 8; ++x) {
            const Color source = QuadrantColors[(y >= 4 ? 2 : 0) + (x >= 4 ? 1 : 0)];
            const size_t at = (static_cast<size_t>(y) * 8 + x) * 4;
            INFO("pixel " << x << "," << y);
            CHECK(Near(output[at], LinearByte(source.r), 3));
            CHECK(Near(output[at + 1], LinearByte(source.g), 3));
            CHECK(Near(output[at + 2], LinearByte(source.b), 3));
            CHECK(Near(output[at + 3], source.a, 1));
        }
    }
    const Vulkan::Nvn::ContextStats stats = rig.context.Stats();
    CHECK(stats.ops_failed == 0);
    CHECK(stats.ops_unsupported == 0);
}

TEST_CASE("NVN upscale: a dispatch that does not write the network input leaves it the colour",
          "[nvn][upscale]") {
    auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    std::vector<u32> earlier_code;
    SECTION("the translated program uses none of the bound handles") {
        earlier_code = {0x0000794d, 0, 0x03800000, 0x000fea00};
    }
    SECTION("the program cannot be translated") {
        earlier_code = {0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff};
    }
    Rig rig{*vulkan};
    rig.context.CreateTexture(MakeTexture(10, NVN_FORMAT_RGBA8, 8, 8, 0));
    rig.context.CreateTexture(MakeTexture(11, NVN_FORMAT_RGBA8, 8, 8, 4_MiB));
    rig.context.CreateTexture(MakeTexture(12, NVN_FORMAT_RGBA8, 8, 8, 8_MiB));
    rig.context.CreateProgram(MakeProgram(ProgramSpec{
        .serial = 99,
        .threads = {8, 8, 1},
        .textures = 1,
        .images = 1,
        .push_words = 8,
        .code_words = earlier_code,
    }));
    rig.context.CreateProgram(MakeProgram(ProgramSpec{
        .serial = 100,
        .threads = {128, 1, 1},
        .textures = 1,
        .images = 2,
        .push_words = 8,
        .code_words = TensorSrgbDecodeCode(),
    }));

    constexpr u64 INPUT_ID = 1;
    constexpr u64 OUTPUT_ID = 2;
    constexpr u64 OTHER_ID = 3;
    std::vector<u64> list;
    ClearQuadrants(list, 10, 8, 8);
    Push(list, VC::Op::ClearTexture, ClearRect(11, 0, 0, 8, 8, {255, 0, 255, 255}), {}, 0xF);
    Push(list, VC::Op::ClearTexture, ClearRect(12, 0, 0, 8, 8, {0, 0, 0, 255}), {}, 0xF);
    const std::array<u32, 8> words{0, 0, 7, 7, 0, 0, 7, 7};
    Push(list, VC::Op::PushConstants,
         VC::PushConstantsPayload{.compute = 1, .offset = 0, .size = sizeof(words)},
         {reinterpret_cast<const u8*>(words.data()), sizeof(words)});
    BindComputeProgram(list, 99);
    BindTexture(list, OTHER_ID);
    BindImages(list, {INPUT_ID});
    Dispatch(list);
    BindComputeProgram(list, 100);
    BindTexture(list, INPUT_ID);
    BindImages(list, {0, OUTPUT_ID});
    Dispatch(list);
    Push(list, VC::Op::CopyTextureToBuffer, CopyToBuffer(BUFFER_POOL_VA, 11, 8, 8));
    rig.Submit(std::move(list), {99, 100, 10, 11, 12, 1, 2}, {0, 10, 11, 12});

    const std::vector<u8> output(rig.readback, rig.readback + 8u * 8u * 4u);
    for (u32 y = 0; y < 8; ++y) {
        for (u32 x = 0; x < 8; ++x) {
            const Color source = QuadrantColors[(y >= 4 ? 2 : 0) + (x >= 4 ? 1 : 0)];
            const size_t at = (static_cast<size_t>(y) * 8 + x) * 4;
            INFO("pixel " << x << "," << y);
            CHECK(Near(output[at], LinearByte(source.r), 3));
            CHECK(Near(output[at + 1], LinearByte(source.g), 3));
            CHECK(Near(output[at + 2], LinearByte(source.b), 3));
        }
    }
}

TEST_CASE("NVN upscale: a movie tensor network upscales into the output extent",
          "[nvn][upscale]") {
    auto vulkan = MakeHeadlessVulkan();
    if (!vulkan) {
        SKIP("no Vulkan device");
    }
    const int saved_sharpening = Settings::values.fsr_sharpening_slider.GetValue();
    Settings::values.fsr_sharpening_slider.SetValue(0);
    SCOPE_EXIT { Settings::values.fsr_sharpening_slider.SetValue(saved_sharpening); };

    constexpr u32 IN_W = 640;
    constexpr u32 IN_H = 360;
    constexpr u32 OUT_W = 1280;
    constexpr u32 OUT_H = 720;
    Rig rig{*vulkan};
    rig.context.CreateTexture(MakeTexture(20, NVN_FORMAT_RGBA8, IN_W, IN_H, 0));
    rig.context.CreateTexture(MakeTexture(21, NVN_FORMAT_RGBA8_SRGB, OUT_W, OUT_H, 4_MiB));
    rig.context.CreateProgram(MakeProgram(ProgramSpec{
        .serial = 200,
        .threads = {32, 1, 1},
        .textures = 1,
        .images = 0,
        .push_words = 0,
        .code_words = TensorCode(),
    }));
    rig.context.CreateProgram(MakeProgram(ProgramSpec{
        .serial = 201,
        .threads = {32, 1, 1},
        .textures = 1,
        .images = 1,
        .push_words = 0,
        .code_words = TensorCode(),
    }));

    constexpr u64 INPUT_ID = 1;
    constexpr u64 OUTPUT_ID = 2;
    std::vector<u64> list;
    ClearQuadrants(list, 20, IN_W, IN_H);
    Push(list, VC::Op::ClearTexture, ClearRect(21, 0, 0, OUT_W, OUT_H, {255, 0, 255, 255}), {},
         0xF);
    BindComputeProgram(list, 200);
    BindTexture(list, INPUT_ID);
    Dispatch(list);
    BindComputeProgram(list, 201);
    BindImages(list, {OUTPUT_ID});
    Dispatch(list);
    Push(list, VC::Op::CopyTextureToBuffer, CopyToBuffer(BUFFER_POOL_VA, 21, OUT_W, OUT_H));
    rig.Submit(std::move(list), {200, 201, 20, 21, 1, 2}, {0, 20, 21});

    const std::vector<u8> output(rig.readback, rig.readback + size_t{OUT_W} * OUT_H * 4);
    const auto check_point = [&](u32 x, u32 y, const Color& source, int tolerance) {
        const size_t at = (static_cast<size_t>(y) * OUT_W + x) * 4;
        INFO("pixel " << x << "," << y << " actual " << int(output[at]) << ","
                      << int(output[at + 1]) << "," << int(output[at + 2]) << ","
                      << int(output[at + 3]) << " expected " << int(source.r) << ","
                      << int(source.g) << "," << int(source.b) << "," << int(source.a));
        CHECK(Near(output[at], source.r, tolerance));
        CHECK(Near(output[at + 1], source.g, tolerance));
        CHECK(Near(output[at + 2], source.b, tolerance));
        CHECK(Near(output[at + 3], source.a, tolerance));
    };
    for (size_t index = 0; index < QuadrantColors.size(); ++index) {
        const u32 cx = (index % 2 == 0) ? 2 : OUT_W - 3;
        const u32 cy = (index / 2 == 0) ? 2 : OUT_H - 3;
        check_point(cx, cy, QuadrantColors[index], 24);
    }
    check_point(OUT_W / 2 - 40, OUT_H / 2 - 40, QuadrantColors[0], 40);
    check_point(OUT_W / 2 + 40, OUT_H / 2 + 40, QuadrantColors[3], 40);
    const Vulkan::Nvn::ContextStats stats = rig.context.Stats();
    CHECK(stats.ops_failed == 0);
    CHECK(stats.ops_unsupported == 0);
}
