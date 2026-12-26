// SPDX-FileCopyrightText: Copyright 2026 Eglantine Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later


#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <optional>
#include <utility>

#include "common/common_types.h"
#include "video_core/textures/texture.h"

namespace VideoCommon::OcarinaUpscale {

constexpr u64 InputPassHash = 0xa2fcaa95c5a162f3ULL;
constexpr u64 InputPassKey = 0x42593194bb0b2b32ULL;
constexpr u64 OutputPassHash = 0x6bd913e1f34e83ebULL;
constexpr u64 OutputPassUpscaleHash = 0xcf806c2846075a1fULL;
constexpr u64 OutputPassUpscaleKey = 0x6f9367bd41dc0b58ULL;
constexpr u64 OutputPassDockedHash = 0x9dfd3ff9ed9cb72aULL;
constexpr u64 OutputPassDockedKey = 0xda6df3e54c716df2ULL;

[[nodiscard]] constexpr bool IsInputPass(u64 native_key, u64 shader_hash) noexcept {
    return shader_hash == InputPassHash || native_key == InputPassKey ||
           native_key == InputPassHash;
}

[[nodiscard]] constexpr bool IsOutputPass(u64 native_key, u64 shader_hash) noexcept {
    return shader_hash == OutputPassHash || shader_hash == OutputPassUpscaleHash ||
           shader_hash == OutputPassDockedHash || native_key == OutputPassUpscaleKey ||
           native_key == OutputPassDockedKey || native_key == OutputPassHash;
}

constexpr u32 InputColorOffset = 0xa8;
constexpr u32 OutputColorOffset = 0xd0;

constexpr u32 CameraBuffer = 3;
constexpr u32 ViewProjectionOffset = 0x30;
constexpr u32 ProjectionOffset = 0x70;
constexpr u32 CameraBytes = 0xb0;

constexpr u32 JitterPhases = 16;

using Matrix = std::array<f64, 16>;

[[nodiscard]] inline bool PlainImage(const Tegra::Texture::TICEntry& image) {
    using namespace Tegra::Texture;
    return (image.texture_type == TextureType::Texture2D ||
            image.texture_type == TextureType::Texture2DNoMipmap) &&
           image.IsBlockLinear() && image.Depth() == 1 && image.BaseLayer() == 0 &&
           image.max_mip_level == 0 && image.Address() != 0;
}

[[nodiscard]] inline bool IsPerspective(const std::array<f32, 16>& projection) {
    for (const f32 value : projection) {
        if (!std::isfinite(value)) {
            return false;
        }
    }
    return projection[0] > 0.0f && projection[5] > 0.0f && projection[14] == -1.0f &&
           projection[15] == 0.0f && projection[12] == 0.0f && projection[13] == 0.0f;
}

[[nodiscard]] inline f32 Halton(u32 index, u32 base) {
    f32 result = 0.0f;
    f32 fraction = 1.0f;
    while (index > 0) {
        fraction /= static_cast<f32>(base);
        result += fraction * static_cast<f32>(index % base);
        index /= base;
    }
    return result;
}

[[nodiscard]] inline u32 JitterPhaseCount(f32 upscale_ratio) {
    const f32 ratio = std::clamp(upscale_ratio, 1.0f, 4.0f);
    return (std::max)(JitterPhases, static_cast<u32>(std::ceil(8.0f * ratio * ratio)));
}

[[nodiscard]] inline std::array<f32, 2> Jitter(u32 frame, u32 phases = JitterPhases) {
    const u32 index = frame % phases + 1;
    return {Halton(index, 2) - 0.5f, Halton(index, 3) - 0.5f};
}

[[nodiscard]] inline Matrix ViewportMatrix(f32 x, f32 y, f32 width, f32 height, f32 y_sign,
                                           f32 depth_offset, f32 depth_scale) {
    const f64 half_width = width * 0.5;
    const f64 half_height = height * 0.5;
    return {
        half_width, 0.0, 0.0, x + half_width,
        0.0, y_sign * half_height, 0.0, y + half_height,
        0.0, 0.0, depth_scale, depth_offset,
        0.0, 0.0, 0.0, 1.0,
    };
}

[[nodiscard]] inline Matrix Multiply(const Matrix& a, const Matrix& b) {
    Matrix result{};
    for (size_t row = 0; row < 4; ++row) {
        for (size_t column = 0; column < 4; ++column) {
            f64 sum = 0.0;
            for (size_t k = 0; k < 4; ++k) {
                sum += a[row * 4 + k] * b[k * 4 + column];
            }
            result[row * 4 + column] = sum;
        }
    }
    return result;
}

[[nodiscard]] inline std::optional<Matrix> Invert(Matrix m) {
    Matrix inverse{1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0};
    for (size_t column = 0; column < 4; ++column) {
        size_t pivot = column;
        for (size_t row = column + 1; row < 4; ++row) {
            if (std::abs(m[row * 4 + column]) > std::abs(m[pivot * 4 + column])) {
                pivot = row;
            }
        }
        if (std::abs(m[pivot * 4 + column]) < 1e-300) {
            return std::nullopt;
        }
        for (size_t k = 0; k < 4; ++k) {
            std::swap(m[column * 4 + k], m[pivot * 4 + k]);
            std::swap(inverse[column * 4 + k], inverse[pivot * 4 + k]);
        }
        const f64 scale = 1.0 / m[column * 4 + column];
        for (size_t k = 0; k < 4; ++k) {
            m[column * 4 + k] *= scale;
            inverse[column * 4 + k] *= scale;
        }
        for (size_t row = 0; row < 4; ++row) {
            const f64 factor = m[row * 4 + column];
            if (row == column || factor == 0.0) {
                continue;
            }
            for (size_t k = 0; k < 4; ++k) {
                m[row * 4 + k] -= factor * m[column * 4 + k];
                inverse[row * 4 + k] -= factor * inverse[column * 4 + k];
            }
        }
    }
    return inverse;
}

[[nodiscard]] inline Matrix ScreenMatrix(const Matrix& viewport, const std::array<f32, 16>& camera) {
    Matrix view_projection;
    for (size_t i = 0; i < 16; ++i) {
        view_projection[i] = camera[i];
    }
    return Multiply(viewport, view_projection);
}

[[nodiscard]] inline std::optional<std::array<f32, 16>> Reprojection(const Matrix& previous,
                                                                     const Matrix& current) {
    const std::optional<Matrix> inverse = Invert(current);
    if (!inverse) {
        return std::nullopt;
    }
    const Matrix reprojection = Multiply(previous, *inverse);
    std::array<f32, 16> columns;
    for (size_t row = 0; row < 4; ++row) {
        for (size_t column = 0; column < 4; ++column) {
            const f64 value = reprojection[row * 4 + column];
            if (!std::isfinite(value)) {
                return std::nullopt;
            }
            columns[column * 4 + row] = static_cast<f32>(value);
        }
    }
    return columns;
}

}
