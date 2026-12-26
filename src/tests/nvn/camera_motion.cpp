// SPDX-FileCopyrightText: Copyright 2026 Eglantine Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <array>
#include <chrono>
#include <cmath>

#include <catch2/catch_test_macros.hpp>

#include "video_core/renderer_vulkan/nvn/nvn_camera_motion.h"

namespace {

using Vulkan::Nvn::CameraMotion;
using Floats = CameraMotion::Floats;
using namespace std::chrono_literals;
namespace Ocarina = VideoCommon::OcarinaUpscale;

constexpr Floats Projection{1.206f, 0.0f, 0.0f,  0.0f,  0.0f, 2.1445f, 0.0f,  0.0f,
                            0.0f,   0.0f, -1.0f, -0.2f, 0.0f, 0.0f,    -1.0f, 0.0f};
constexpr std::array<f32, 2> NoJitter{};
constexpr CameraMotion::Clock::time_point Start{10s};

Floats Shifted(f32 offset) {
    Floats matrix = Projection;
    matrix[3] = Projection[0] * offset;
    return matrix;
}

CameraMotion::Draw SceneDraw(u64 camera, u32 width = 1920, u32 height = 1080) {
    return {
        .depth = 7,
        .depth_size = {1920, 1080},
        .camera = camera,
        .viewport = {0.0f, 0.0f, static_cast<f32>(width), static_cast<f32>(height)},
    };
}

std::array<f32, 2> Note(CameraMotion& motion, const CameraMotion::Draw& draw,
                        const Floats& view_projection, const Floats& projection = Projection) {
    return motion.NoteDraw(draw, [&](u32 offset, Floats& out) {
        out = offset == Ocarina::ProjectionOffset ? projection : view_projection;
        return true;
    });
}

std::array<f32, 2> MotionAt(const Floats& m, f32 x, f32 y, f32 depth) {
    const f32 w = m[3] * x + m[7] * y + m[11] * depth + m[15];
    return {(m[0] * x + m[4] * y + m[8] * depth + m[12]) / w - x,
            (m[1] * x + m[5] * y + m[9] * depth + m[13]) / w - y};
}

}

TEST_CASE("Camera motion jitters only a cleared scene after an upscale", "[nvn][camera_motion]") {
    CameraMotion motion;
    motion.Arm();
    CHECK(Note(motion, SceneDraw(1), Shifted(0.0f)) == NoJitter);
    const auto first = motion.Begin(1920, 1080, Start);
    REQUIRE(first);
    CHECK(first->reset);
    CHECK(first->jitter == NoJitter);
    motion.Finish(true, 2560);
    motion.OnPresent();

    CHECK(Note(motion, SceneDraw(1), Shifted(0.0f)) == NoJitter);
    motion.NoteClear(3);
    CHECK(Note(motion, SceneDraw(1), Shifted(0.0f)) == NoJitter);
    motion.NoteClear(7);
    const auto jitter = Note(motion, SceneDraw(1), Shifted(0.0f));
    CHECK(jitter != NoJitter);
    Note(motion, SceneDraw(1), Shifted(0.0f));
    Note(motion, SceneDraw(1), Shifted(0.0f));
    const auto second = motion.Begin(1920, 1080, Start + 16ms);
    REQUIRE(second);
    CHECK_FALSE(second->reset);
    CHECK(second->jitter == jitter);
}

TEST_CASE("Camera motion keeps its history when the render size changes", "[nvn][camera_motion]") {
    CameraMotion motion;
    motion.Arm();
    Note(motion, SceneDraw(1), Shifted(0.0f));
    REQUIRE(motion.Begin(1920, 1080, Start));
    motion.Finish(true, 2560);
    motion.OnPresent();
    Note(motion, SceneDraw(1, 1280, 720), Shifted(0.0f));
    const auto still = motion.Begin(1280, 720, Start + 16ms);
    REQUIRE(still);
    CHECK_FALSE(still->reset);
    const auto moved = MotionAt(still->reprojection, 300.0f, 200.0f, 0.9f);
    CHECK(std::abs(moved[0]) < 0.01f);
    CHECK(std::abs(moved[1]) < 0.01f);
}

TEST_CASE("Camera motion points at the previous position", "[nvn][camera_motion]") {
    CameraMotion motion;
    motion.Arm();
    Note(motion, SceneDraw(1), Shifted(0.0f));
    REQUIRE(motion.Begin(1920, 1080, Start));
    motion.Finish(true, 2560);
    motion.OnPresent();
    Note(motion, SceneDraw(1), Shifted(0.1f));
    const auto evaluation = motion.Begin(1920, 1080, Start + 16ms);
    REQUIRE(evaluation);
    const auto moved = MotionAt(evaluation->reprojection, 960.0f, 540.0f, 0.9f);
    CHECK(moved[0] < -1.0f);
    CHECK(std::abs(moved[1]) < 0.01f);
}

TEST_CASE("Camera motion drops its history after a frame without an upscale",
          "[nvn][camera_motion]") {
    CameraMotion motion;
    motion.Arm();
    Note(motion, SceneDraw(1), Shifted(0.0f));
    REQUIRE(motion.Begin(1920, 1080, Start));
    motion.Finish(true, 2560);
    motion.OnPresent();
    Note(motion, SceneDraw(1), Shifted(0.0f));
    motion.OnPresent();
    Note(motion, SceneDraw(1), Shifted(0.0f));
    const auto after = motion.Begin(1920, 1080, Start + 32ms);
    REQUIRE(after);
    CHECK(after->reset);
}

TEST_CASE("Camera motion drops its history on a camera cut", "[nvn][camera_motion]") {
    CameraMotion motion;
    motion.Arm();
    Note(motion, SceneDraw(1), Shifted(0.0f));
    REQUIRE(motion.Begin(1920, 1080, Start));
    motion.Finish(true, 2560);
    motion.OnPresent();
    Floats behind = Projection;
    behind[0] = -Projection[0];
    behind[10] = -Projection[10];
    behind[14] = -Projection[14];
    Note(motion, SceneDraw(1), behind);
    const auto evaluation = motion.Begin(1920, 1080, Start + 16ms);
    REQUIRE(evaluation);
    CHECK(evaluation->reset);
}

TEST_CASE("Camera motion ignores draws without a covering perspective view",
          "[nvn][camera_motion]") {
    CameraMotion motion;
    motion.Arm();
    Floats orthographic = Projection;
    orthographic[14] = 0.0f;
    orthographic[15] = 1.0f;
    Note(motion, SceneDraw(1), Shifted(0.0f), orthographic);
    CHECK_FALSE(motion.Begin(1920, 1080, Start));
    Note(motion, SceneDraw(2, 960, 540), Shifted(0.0f));
    CHECK_FALSE(motion.Begin(1920, 1080, Start));
    CHECK(motion.Begin(960, 540, Start));
}

TEST_CASE("Camera motion stops its jitter when nothing upscales the scene",
          "[nvn][camera_motion]") {
    CameraMotion motion;
    motion.Arm();
    Note(motion, SceneDraw(1), Shifted(0.0f));
    REQUIRE(motion.Begin(1920, 1080, Start));
    motion.Finish(true, 2560);
    motion.OnPresent();
    motion.NoteClear(7);
    CHECK(Note(motion, SceneDraw(1), Shifted(0.0f)) != NoJitter);
    motion.OnPresent();
    motion.NoteClear(7);
    CHECK(Note(motion, SceneDraw(1), Shifted(0.0f)) == NoJitter);
    for (u32 i = 0; i < 200; ++i) {
        motion.OnPresent();
    }
    CHECK_FALSE(motion.Armed());
}
