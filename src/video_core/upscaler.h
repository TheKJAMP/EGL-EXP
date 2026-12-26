// SPDX-FileCopyrightText: Copyright 2026 Vortex727 (FUKKO)
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <span>

#include "common/settings_enums.h"

namespace VideoCore::Upscaler {

enum class Backend : std::uint8_t {
    Game,
    Fsr,
    Dlss,
    Dlaa,
    Bilinear,
};

enum class DlaaRequestStage : std::uint8_t {
    Dlaa,
    DlaaCrop,
    Dlss,
    Fsr,
};

inline constexpr std::uint32_t DlaaCropSlack = 2;

[[nodiscard]] constexpr DlaaRequestStage SelectDlaaRequestStage(
    std::uint32_t input_width, std::uint32_t input_height, std::uint32_t output_width,
    std::uint32_t output_height) noexcept {
    if (input_width < output_width || input_height < output_height) {
        return DlaaRequestStage::Dlss;
    }
    if (input_width - output_width <= DlaaCropSlack &&
        input_height - output_height <= DlaaCropSlack) {
        return input_width == output_width && input_height == output_height
                   ? DlaaRequestStage::Dlaa
                   : DlaaRequestStage::DlaaCrop;
    }
    return DlaaRequestStage::Fsr;
}

[[nodiscard]] constexpr bool UpscaleInputFitsOutput(std::uint32_t input_width,
                                                    std::uint32_t input_height,
                                                    std::uint32_t output_width,
                                                    std::uint32_t output_height) noexcept {
    if (input_width <= output_width && input_height <= output_height) {
        return true;
    }
    const DlaaRequestStage stage =
        SelectDlaaRequestStage(input_width, input_height, output_width, output_height);
    return stage == DlaaRequestStage::Dlaa || stage == DlaaRequestStage::DlaaCrop;
}

[[nodiscard]] constexpr Backend PromoteNearNativeToDlaa(Backend backend, std::uint32_t input_width,
                                                        std::uint32_t input_height,
                                                        std::uint32_t output_width,
                                                        std::uint32_t output_height) noexcept {
    if (backend != Backend::Dlss) {
        return backend;
    }
    const DlaaRequestStage stage =
        SelectDlaaRequestStage(input_width, input_height, output_width, output_height);
    return stage == DlaaRequestStage::Dlaa || stage == DlaaRequestStage::DlaaCrop
               ? Backend::Dlaa
               : backend;
}

struct Rect {
    std::uint32_t x{};
    std::uint32_t y{};
    std::uint32_t width{};
    std::uint32_t height{};

    [[nodiscard]] constexpr bool IsEmpty() const noexcept {
        return width == 0 || height == 0;
    }
};

[[nodiscard]] constexpr bool IsUpscaledSize(const Rect& input,
                                            std::span<const Rect> upscaled) noexcept {
    return std::ranges::any_of(upscaled, [&](const Rect& output) {
        return output.width == input.width && output.height == input.height;
    });
}

[[nodiscard]] constexpr Backend SelectBackend(Settings::Upscaler setting, bool tensor_supported) noexcept {
    switch (setting) {
    case Settings::Upscaler::Bilinear:
        return Backend::Bilinear;
    case Settings::Upscaler::Fsr:
        return Backend::Fsr;
    case Settings::Upscaler::Dlss:
        return Backend::Dlss;
    case Settings::Upscaler::Dlaa:
        return Backend::Dlaa;
    case Settings::Upscaler::Game:
        return tensor_supported ? Backend::Game : Backend::Fsr;
    case Settings::Upscaler::Auto:
        return tensor_supported ? Backend::Game : Backend::Fsr;
    }
    return Backend::Fsr;
}

[[nodiscard]] constexpr Settings::Upscaler ResolveRequested(Settings::Upscaler setting,
                                                            bool dlss_runtime_ready) noexcept {
    if ((setting == Settings::Upscaler::Dlss || setting == Settings::Upscaler::Dlaa) &&
        !dlss_runtime_ready) {
        return Settings::Upscaler::Auto;
    }
    return setting;
}

[[nodiscard]] Settings::Upscaler Effective();

void ResetSession() noexcept;


[[nodiscard]] constexpr bool IsValidRect(Rect rect, std::uint32_t image_width,
                                         std::uint32_t image_height) noexcept {
    return rect.width != 0 && rect.height != 0 && rect.x <= image_width && rect.y <= image_height &&
           rect.width <= image_width - rect.x && rect.height <= image_height - rect.y;
}

struct GameRect {
    std::int64_t x{};
    std::int64_t y{};
    std::int64_t width{};
    std::int64_t height{};
};

struct ClippedUpscaleRects {
    Rect input;
    Rect output;
    bool clipped{};
};

namespace Detail {

[[nodiscard]] constexpr std::int64_t RoundedDivide(std::int64_t numerator,
                                                   std::int64_t denominator) noexcept {
    return numerator >= 0 ? (numerator + denominator / 2) / denominator
                          : -((-numerator + denominator / 2) / denominator);
}

[[nodiscard]] constexpr bool ClipUpscaleAxis(std::int64_t in_pos, std::int64_t in_size,
                                             std::int64_t out_pos, std::int64_t out_size,
                                             std::int64_t in_limit, std::int64_t out_limit,
                                             std::uint32_t& in_begin, std::uint32_t& in_length,
                                             std::uint32_t& out_begin,
                                             std::uint32_t& out_length) noexcept {
    const std::int64_t out_end = out_pos + out_size;
    const std::int64_t clipped_out_begin = out_pos > 0 ? out_pos : 0;
    const std::int64_t clipped_out_end = out_end < out_limit ? out_end : out_limit;
    if (clipped_out_end <= clipped_out_begin) {
        return false;
    }
    std::int64_t in_start =
        in_pos + RoundedDivide((clipped_out_begin - out_pos) * in_size, out_size);
    std::int64_t in_end =
        in_pos + in_size + RoundedDivide((clipped_out_end - out_end) * in_size, out_size);
    in_start = in_start > 0 ? in_start : 0;
    in_end = in_end < in_limit ? in_end : in_limit;
    if (in_end <= in_start) {
        return false;
    }
    in_begin = static_cast<std::uint32_t>(in_start);
    in_length = static_cast<std::uint32_t>(in_end - in_start);
    out_begin = static_cast<std::uint32_t>(clipped_out_begin);
    out_length = static_cast<std::uint32_t>(clipped_out_end - clipped_out_begin);
    return true;
}

}

[[nodiscard]] constexpr std::optional<ClippedUpscaleRects> ClipUpscaleRects(
    GameRect input, GameRect output, std::uint32_t input_image_width,
    std::uint32_t input_image_height, std::uint32_t output_image_width,
    std::uint32_t output_image_height) noexcept {
    if (input.width <= 0 || input.height <= 0 || output.width <= 0 || output.height <= 0) {
        return std::nullopt;
    }
    const auto fits_32 = [](const GameRect& rect) {
        constexpr std::int64_t min = INT32_MIN;
        constexpr std::int64_t max = INT32_MAX;
        return rect.x >= min && rect.x <= max && rect.y >= min && rect.y <= max &&
               rect.width <= max && rect.height <= max;
    };
    if (!fits_32(input) || !fits_32(output)) {
        return std::nullopt;
    }
    ClippedUpscaleRects result{};
    if (!Detail::ClipUpscaleAxis(input.x, input.width, output.x, output.width, input_image_width,
                                 output_image_width, result.input.x, result.input.width,
                                 result.output.x, result.output.width) ||
        !Detail::ClipUpscaleAxis(input.y, input.height, output.y, output.height,
                                 input_image_height, output_image_height, result.input.y,
                                 result.input.height, result.output.y, result.output.height)) {
        return std::nullopt;
    }
    const auto same = [](const Rect& rect, const GameRect& game) {
        return rect.x == game.x && rect.y == game.y && rect.width == game.width &&
               rect.height == game.height;
    };
    result.clipped = !same(result.input, input) || !same(result.output, output);
    return result;
}

[[nodiscard]] constexpr bool DecodeNdsrRects(std::span<const std::uint32_t> words, Rect& input,
                                             Rect& output, std::uint32_t input_width,
                                             std::uint32_t input_height, std::uint32_t output_width,
                                             std::uint32_t output_height) noexcept {
    if (words.size() < 8 || words[2] == UINT32_MAX || words[3] == UINT32_MAX ||
        words[6] == UINT32_MAX || words[7] == UINT32_MAX) {
        return false;
    }
    input = {.x = words[0], .y = words[1], .width = words[2] + 1, .height = words[3] + 1};
    output = {.x = words[4], .y = words[5], .width = words[6] + 1, .height = words[7] + 1};
    return IsValidRect(input, input_width, input_height) &&
           IsValidRect(output, output_width, output_height);
}

[[nodiscard]] constexpr bool IsNdsrDispatchShape(std::array<std::uint32_t, 3> thread_group,
                                                 std::uint32_t texture_count,
                                                 std::uint32_t image_count,
                                                 std::size_t push_constant_bytes) noexcept {
    return thread_group[0] == 128 && thread_group[1] == 1 && thread_group[2] == 1 &&
           texture_count == 1 && image_count == 2 && push_constant_bytes >= sizeof(std::uint32_t) * 8;
}

inline constexpr std::uint32_t Sm86HmmaOpcode = 0x23c;

[[nodiscard]] inline bool CodeUsesTensorMath(std::span<const std::uint8_t> code) noexcept {
    for (std::size_t offset = 0; offset + 16 <= code.size(); offset += 16) {
        std::uint32_t word{};
        std::memcpy(&word, code.data() + offset, sizeof(word));
        if ((word & 0xfffu) == Sm86HmmaOpcode) {
            return true;
        }
    }
    return false;
}

[[nodiscard]] inline bool CodeDecodesSrgb(std::span<const std::uint8_t> code) noexcept {
    bool threshold = false;
    bool exponent = false;
    for (std::size_t offset = 0; offset + 16 <= code.size(); offset += 16) {
        std::uint32_t words[2]{};
        std::memcpy(words, code.data() + offset, sizeof(words));
        threshold |= (words[0] & 0xfffu) == 0x434u && words[1] == 0x292d292du;
        exponent |= (words[0] & 0xfffu) == 0x832u && words[1] == 0x40cc40ccu;
    }
    return threshold && exponent;
}

[[nodiscard]] constexpr bool IsUpscaleNetworkDispatch(std::array<std::uint32_t, 3> thread_group,
                                                      std::uint32_t texture_count,
                                                      std::uint32_t image_count,
                                                      std::size_t push_constant_bytes,
                                                      bool uses_tensor_math, const Rect& input,
                                                      const Rect& output) noexcept {
    return IsNdsrDispatchShape(thread_group, texture_count, image_count, push_constant_bytes) &&
           uses_tensor_math && input.width > 0 && input.height > 0 &&
           input.width <= output.width && input.height <= output.height;
}

[[nodiscard]] constexpr bool ReplacesGameNetwork(Backend backend, Settings::Upscaler requested,
                                                 bool resolution_scaled) noexcept {
    return backend != Backend::Game || (resolution_scaled && requested == Settings::Upscaler::Auto);
}

[[nodiscard]] constexpr bool FinalDlaaAfterNetwork(Settings::Upscaler requested,
                                                   bool dlss_produced_frame) noexcept {
    return requested == Settings::Upscaler::Dlaa && !dlss_produced_frame;
}

struct HlePassPrecedence {
    bool replace_game_network{};
    bool final_dlaa{};
};

[[nodiscard]] constexpr HlePassPrecedence SelectHlePassPrecedence(
    Backend backend, Settings::Upscaler requested, bool resolution_scaled,
    bool dlss_produced_frame) noexcept {
    return {.replace_game_network = ReplacesGameNetwork(backend, requested, resolution_scaled),
            .final_dlaa = FinalDlaaAfterNetwork(requested, dlss_produced_frame)};
}

[[nodiscard]] constexpr std::uint64_t NetworkTextureSerial(std::uint64_t serial,
                                                           std::uint64_t view_of) noexcept {
    return view_of != 0 ? view_of : serial;
}

inline constexpr std::uint32_t REPLACEMENT_DLSS_COLOUR = 1;

struct DlssColour {
    bool hdr;
    bool auto_exposure;
};

[[nodiscard]] constexpr DlssColour DescribeDlssColour(std::uint32_t replacement_mode, bool hdr,
                                                      bool auto_exposure,
                                                      bool has_exposure) noexcept {
    return {.hdr = hdr || replacement_mode != 0,
            .auto_exposure = auto_exposure || replacement_mode == 1 || (hdr && !has_exposure)};
}

struct ComputeChainEntry {
    std::array<std::uint64_t, 8> written{};
    std::array<std::uint64_t, 8> sampled{};
};

template <typename Accepts>
[[nodiscard]] std::uint64_t FindNetworkColour(std::span<const ComputeChainEntry> chain,
                                              std::uint64_t network_input, Accepts&& is_colour) {
    const auto written_by = [](const ComputeChainEntry& entry, std::uint64_t serial) {
        for (const std::uint64_t written : entry.written) {
            if (written == serial) {
                return true;
            }
        }
        return false;
    };
    if (network_input == 0) {
        return 0;
    }
    const ComputeChainEntry* producer = nullptr;
    for (const ComputeChainEntry& entry : chain) {
        if (written_by(entry, network_input)) {
            producer = &entry;
            break;
        }
    }
    if (producer == nullptr) {
        return network_input;
    }
    for (const std::uint64_t sampled : producer->sampled) {
        if (sampled == 0 || sampled == network_input || !is_colour(sampled)) {
            continue;
        }
        bool prepass_output = false;
        for (const ComputeChainEntry& entry : chain) {
            prepass_output |= written_by(entry, sampled);
        }
        if (!prepass_output) {
            return sampled;
        }
    }
    return 0;
}

}
