// SPDX-FileCopyrightText: Copyright 2026 Vortex727 (FUKKO)
// SPDX-License-Identifier: GPL-3.0-or-later


#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>
#include <utility>
#include <set>
#include <vector>
#include <unordered_set>

#include <fmt/format.h>

#include "common/boot_counter.h"
#include "common/frame_stats.h"
#include "common/logging.h"
#include "common/settings.h"
#include "common/scope_exit.h"

#include "shader_recompiler/frontend/ampere/instruction.h"
#include "video_core/upscaler.h"
#include "video_core/shader_log.h"
#include "video_core/nvn/shader/nvn_compute_bank.h"
#include "video_core/nvn/shader/nvn_driver_layout.h"
#include "video_core/nvn/timestamp_mode.h"
#include "video_core/nvn_draw_probe.h"
#include "video_core/renderer_vulkan/nvn/nvn_draw.h"
#include "video_core/renderer_vulkan/nvn/nvn_backing_log.h"
#include "video_core/renderer_vulkan/nvn/nvn_sparse.h"

namespace Vulkan::Nvn {

namespace {


static_assert(sizeof(BufferBinding) == sizeof(VC::BufferRange));

}

void DrawContext::FillComputeBank(const VC::ComputeDriverLayout& layout, u8* out) const {
    const StageBindings& bound = stages[STAGE_COMPUTE];
    std::array<VC::BufferRange, 32> uniform;
    std::array<VC::BufferRange, 32> storage;
    for (size_t i = 0; i < uniform.size(); ++i) {
        uniform[i] = {bound.uniform[i].address, bound.uniform[i].size};
        storage[i] = {bound.storage[i].address, bound.storage[i].size};
    }
    const VC::ComputeBankInputs inputs{
        .uniform_buffers = uniform,
        .storage_buffers = storage,
        .push_constants = PushConstants(true),
        .textures = bound.combined,
        .images = bound.image,
        .group_counts = compute_groups,
        .separate_textures = bound.separate_texture,
        .separate_samplers = bound.separate_sampler,
    };
    VC::FillComputeDriverBank(layout, inputs, std::span<u8>{out, DRIVER_BANK_SIZE});
}

void DrawContext::PrefetchBoundCompute(u64 skip_hash) {
    const StageBindings& bound = stages[STAGE_COMPUTE];
    const auto program_it = impl.programs.find(bound.program_serial);
    const auto hash_it = resources.program_hashes.find(bound.program_serial);
    if (bound.program_serial == 0 || program_it == impl.programs.end() ||
        hash_it == resources.program_hashes.end()) {
        return;
    }
    const u64 program_hash = hash_it->second[STAGE_COMPUTE];
    if (program_hash == 0 || program_hash == skip_hash) {
        return;
    }
    const VC::ProgramDesc& program = *program_it->second;
    auto ctrl_it = resources.compute_controls.find(bound.program_serial);
    if (ctrl_it == resources.compute_controls.end()) {
        DrawResources::ParsedComputeControl parsed;
        parsed.clear_grass_counter = VC::IsMkwGrassCull(program.code[STAGE_COMPUTE]);
        parsed.control = VC::ParseControl(program.control[STAGE_COMPUTE], parsed.error);
        ctrl_it = resources.compute_controls.emplace(bound.program_serial, std::move(parsed)).first;
    }
    const std::optional<VC::NvnControl>& control = ctrl_it->second.control;
    if (!control || !control->has_compute_counts) {
        return;
    }
    if (movie_network_skip > 0 ||
        ComputeProgramUsesTensorMath(program_hash, program.code[STAGE_COMPUTE],
                                     control->inst_bytes)) {
        return;
    }
    const DrawOracle oracle{*this, control->compute.HandleTables(), TextureSource::BindingsOnly};
    ComputeRequest request;
    request.program = {program_hash, &program.control[STAGE_COMPUTE], &program.code[STAGE_COMPUTE]};
    request.oracle = &oracle;
    request.inputs = &oracle;
    resources.Cache().PrefetchCompute(request, skip_hash);
}

bool DrawContext::PrefetchMovieProgram(u64 hash, const VC::ProgramDesc& program,
                                       const VC::NvnControl& control) {
    const DrawOracle oracle{*this, control.compute.HandleTables(), TextureSource::BindingsOnly};
    ComputeRequest request;
    request.program = {hash, &program.control[STAGE_COMPUTE], &program.code[STAGE_COMPUTE]};
    request.oracle = &oracle;
    request.inputs = &oracle;
    return resources.Cache().PrefetchCompute(request, 0, true);
}

void DrawContext::TimeMovieNetwork(bool end) {
    InFlight& flight = host->HostFlight();
    if (end) {
        if (flight.movie_times && !flight.movie_times->ended) {
            host->HostCmd().WriteTimestamp(VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                                           *flight.movie_times->pool, 1);
            flight.movie_times->ended = true;
        }
        return;
    }
    if (flight.movie_times) {
        return;
    }
    const auto families = impl.device.GetPhysical().GetQueueFamilyProperties();
    const u32 family = impl.device.GetGraphicsFamily();
    const u32 valid_bits = family < families.size() ? families[family].timestampValidBits : 0;
    if (valid_bits == 0) {
        return;
    }
    auto times = std::make_unique<InFlight::MovieNetworkTimes>();
    const f32 period = impl.device.GetPhysical().GetProperties().limits.timestampPeriod;
    times->period = period > 0.0f ? period : 1.0;
    times->mask = valid_bits >= 64 ? ~u64{0} : (u64{1} << valid_bits) - 1;
    try {
        times->pool = impl.device.GetLogical().CreateQueryPool({
            .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .queryType = VK_QUERY_TYPE_TIMESTAMP,
            .queryCount = 2,
            .pipelineStatistics = 0,
        });
    } catch (const vk::Exception&) {
        return;
    }
    host->HostCmd().ResetQueryPool(*times->pool, 0, 2);
    host->HostCmd().WriteTimestamp(VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, *times->pool, 0);
    flight.movie_times = std::move(times);
}

void DrawContext::Dispatch(const VC::DispatchPayload& p) {
    ++counters.dispatches;
    const bool indirect = p.indirect != 0;
    if (indirect) {
        ++counters.dispatches_indirect;
    }
    const auto skipped = [&] {
        ++counters.dispatches_skipped;
    };
    if (!indirect && (p.x == 0 || p.y == 0 || p.z == 0)) {
        return;
    }
    if (!indirect) {
        const std::array<u32, 3> limit = impl.device.GetMaxComputeWorkGroupCount();
        if (p.x > limit[0] || p.y > limit[1] || p.z > limit[2]) {
            skipped();
            host->HostUnsupported("Dispatch",
                                  fmt::format("{}x{}x{} groups exceed the device limit {}x{}x{}",
                                              p.x, p.y, p.z, limit[0], limit[1], limit[2]));
            return;
        }
    }

    const StageBindings& bound = stages[STAGE_COMPUTE];
    const auto program_it = impl.programs.find(bound.program_serial);
    const auto hash_it = resources.program_hashes.find(bound.program_serial);
    if (bound.program_serial == 0 || program_it == impl.programs.end() ||
        hash_it == resources.program_hashes.end() || hash_it->second[STAGE_COMPUTE] == 0) {
        skipped();
        host->HostUnsupported("Dispatch", "no compute program is bound");
        return;
    }
    const VC::ProgramDesc& program = *program_it->second;
    auto ctrl_it = resources.compute_controls.find(bound.program_serial);
    if (ctrl_it == resources.compute_controls.end()) {
        DrawResources::ParsedComputeControl parsed;
        parsed.clear_grass_counter = VC::IsMkwGrassCull(program.code[STAGE_COMPUTE]);
        parsed.control = VC::ParseControl(program.control[STAGE_COMPUTE], parsed.error);
        ctrl_it = resources.compute_controls.emplace(bound.program_serial, std::move(parsed)).first;
    }
    const std::optional<VC::NvnControl>& control = ctrl_it->second.control;
    const std::string& error = ctrl_it->second.error;
    if (!control || !control->has_compute_counts) {
        skipped();
        host->HostUnsupported("Dispatch", fmt::format("compute control section: {}",
                                                      control ? "no driver bank counts" : error));
        return;
    }
    const bool grass = ctrl_it->second.clear_grass_counter;
    const bool scatter = grass && program.code[STAGE_COMPUTE].size() == 0x1100;
    const bool near_blades = [&] {
        const auto& code = program.code[STAGE_COMPUTE];
        if (!impl.mario_kart_world || code.size() != 0xe00 || control->compute.texture_count != 3 ||
            control->compute.storage_count != 9 || control->compute.image_count != 1) {
            return false;
        }
        using Shader::Ampere::Instruction;
        std::array<Instruction, 0xd60 / sizeof(Instruction)> native;
        std::memcpy(native.data(), code.data(), sizeof(native));
        return Shader::Ampere::NativeProgramKey(native) == 0x7a44ef9faf81876bULL;
    }();
    const bool wave_candidate = impl.mario_kart_world && program.code[STAGE_COMPUTE].size() == 0x500 &&
                                control->compute.texture_count == 3 && control->compute.image_count == 1 &&
                                control->compute.storage_count == 2;
    auto& height_handle = stages[STAGE_COMPUTE].combined[0];
    const u64 saved_handle = height_handle;
    SCOPE_EXIT { height_handle = saved_handle; };
    const auto is_height_map = [](const std::shared_ptr<Texture>& tex, s32 format) {
        return tex && tex->live && tex->storage && !tex->storage->image_failed &&
               tex->desc.width == 8192 && tex->desc.height == 8192 &&
               tex->desc.levels == 5 && tex->desc.format == format && tex->storage->layers == 1;
    };
    if (wave_candidate) {
        const u32 id = VC::TextureIdOf(static_cast<u32>(bound.combined[1]));
        const auto& ground = TextureOfId(id);
        if (is_height_map(ground, 18)) {
            resources.mkw_ground_id = id;
            resources.mkw_ground_serial = ground->serial;
        }
    } else if (impl.mario_kart_world && (grass || near_blades)) {
        const std::shared_ptr<Texture> height =
            TextureOfId(VC::TextureIdOf(static_cast<u32>(height_handle)));
        const auto& ground = TextureOfId(resources.mkw_ground_id);
        if (is_height_map(height, 6)) {
            if (height->storage->sparse && height->storage->sparse->HasWork()) {
                EndPass(BreakCause::ContentsUpload);
                host->HostNoteTouched(height->storage);
                host->HostEnsureContents(*height->storage, false, "GrassHeight");
            }
            const auto holdings = height->storage->sparse
                                      ? height->storage->sparse->HeldGpuContents()
                                      : SparseBacking::GpuHoldings{};
            const bool intact = holdings.Usable();
            const bool substitute = !intact && resources.mkw_ground_id != 0 &&
                                    is_height_map(ground, 18) &&
                                    ground->serial == resources.mkw_ground_serial;
            if (substitute) {
                height_handle = (saved_handle & ~u64{0xFFFFF}) | resources.mkw_ground_id;
            }
            constexpr u32 MAX_LINES = 200;
            const size_t pass = near_blades ? 2 : scatter ? 1 : 0;
            const u8 source = holdings.All() ? u8{1} : intact ? u8{4} : substitute ? u8{2} : u8{3};
            if (std::exchange(resources.mkw_grass_source[pass], source) != source &&
                resources.mkw_grass_source_lines < MAX_LINES) {
                ++resources.mkw_grass_source_lines;
                LOG_INFO(Render_Vulkan,
                         "[nvn] MKW grass {} using {} (R16 height map {} of {} tiles, {} units without memory) "
                         "at present {}",
                         near_blades ? "near blades" : scatter ? "scatter" : "cull",
                         substitute ? "RG16 ground channel" : "R16 height map",
                         holdings.held, holdings.mapped,
                         height->storage->sparse ? height->storage->sparse->StarvedUnits() : 0,
                         impl.stats.presents.load(std::memory_order_relaxed));
            }
        }
    }
    if (VideoCommon::Nvn::TimestampTraceEnabled()) {
        resources.TraceDispatch(control->thread_group[0] == 128);
    }

    const Settings::Upscaler requested = VideoCore::Upscaler::Effective();
    const auto scale = impl.RescaleFactor();
    static Common::BootCounter scale_logged;
    if (scale_logged.First()) {
        LOG_INFO(Render_Vulkan,
                 "[nvn] active scene scale: up={} shift={} ({}x), setting={}, info.active={}",
                 scale.up, scale.shift, scale.UpFactor(),
                 static_cast<u32>(Settings::values.resolution_setup.GetValue()),
                 Settings::values.resolution_info.active);
    }
    const auto backend = SelectedUpscaleBackend(requested);
    const bool replacement_wanted = VideoCore::Upscaler::SelectHlePassPrecedence(
                                        backend, requested, scale.Active(), false)
                                        .replace_game_network;
    const auto log_skip = [](u64 hash, std::string_view reason, const auto& details) {
        static Common::BootCounter boot;
        static std::set<std::pair<u64, std::string_view>> logged;
        if (boot.First()) {
            logged.clear();
        }
        const auto key = std::pair{hash, reason};
        if (!logged.contains(key)) {
            LOG_INFO(Render_Vulkan, "[nvn] NDSR replacement skipped ({}): {}", reason, details());
            logged.emplace(key);
        }
    };
    if (!replacement_wanted) {
        log_skip(0, "policy", [&] {
            return fmt::format("requested={} backend={} scale={}x saved upscaler={} AA={}",
                               static_cast<u32>(requested), static_cast<u32>(backend),
                               scale.UpFactor(),
                               static_cast<u32>(VideoCore::Upscaler::Effective()),
                               static_cast<u32>(Settings::values.anti_aliasing.GetValue()));
        });
    }
    static const bool dlss_trace = std::getenv("EDEN_NX2_DLSS_TRACE") != nullptr;
    if (dlss_trace) {
        static Common::BootCounter boot;
        static std::unordered_set<u64> traced_programs;
        if (boot.First()) {
            traced_programs.clear();
        }
        const u64 hash = hash_it->second[STAGE_COMPUTE];
        if (traced_programs.insert(hash).second) {
            u32 input_id{};
            for (const u64 handle : bound.combined) {
                if (handle != 0) {
                    input_id = VideoCommon::Nvn::TextureIdOf(static_cast<u32>(handle));
                    break;
                }
            }
            u32 output_id{};
            for (const u64 handle : bound.image) {
                if (handle != 0) {
                    output_id = VideoCommon::Nvn::TextureIdOf(static_cast<u32>(handle));
                    break;
                }
            }
            const auto input = TextureOfId(input_id);
            const auto output = TextureOfId(output_id);
            LOG_INFO(Render_Vulkan,
                     "[dlss] compute trace hash={:016x} groups={}x{}x{} input={}x{} fmt={} output={}x{} fmt={}",
                     hash, compute_groups[0], compute_groups[1], compute_groups[2],
                     input ? input->desc.width : 0, input ? input->desc.height : 0,
                     input ? static_cast<u32>(input->host.format) : 0,
                     output ? output->desc.width : 0, output ? output->desc.height : 0,
                     output ? static_cast<u32>(output->host.format) : 0);
        }
    }
    const u64 program_hash = hash_it->second[STAGE_COMPUTE];
    const bool uses_tensor = ComputeProgramUsesTensorMath(program_hash, program.code[STAGE_COMPUTE],
                                                          control->inst_bytes);
    static const bool movie_network_replace = [] {
        const char* value = std::getenv("EDEN_NX2_UPSCALE_REPLACE");
        return value == nullptr || std::string_view{value} != "0";
    }();
    const bool prepare_movie_network =
        !scale.Active() && resources.Cache().Profile().support_cooperative_hmma;
    const bool run_movie_network = prepare_movie_network && replacement_wanted &&
                                   shader_generation == resources.Cache().ShaderGeneration() &&
                                   impl.movie_network.Runs(program_hash);
    const auto is_movie_colour = [](const std::shared_ptr<Texture>& tex) {
        return tex && tex->storage &&
               (tex->storage->aspect & VK_IMAGE_ASPECT_COLOR_BIT) != 0 && !tex->host.depth &&
               !VideoCore::Surface::IsPixelFormatInteger(tex->host.pixel_format) &&
               tex->storage->type == VK_IMAGE_TYPE_2D &&
               tex->storage->samples == VK_SAMPLE_COUNT_1_BIT;
    };
    if (movie_network_skip > 0) {
        if (!movie_network_input) {
            movie_network_skip = 0;
        } else {
            std::shared_ptr<Texture> output;
            if (control->compute.image_count > 0) {
                const u64 in_w = movie_network_input->desc.width;
                const u64 in_h = movie_network_input->desc.height;
                const size_t img_limit =
                    (std::min<size_t>)(control->compute.image_count, bound.image.size());
                for (size_t i = 0; i < img_limit; ++i) {
                    const u64 handle = bound.image[i];
                    if (handle == 0) {
                        continue;
                    }
                    auto cand =
                        TextureOfId(VideoCommon::Nvn::TextureIdOf(static_cast<u32>(handle)));
                    if (!is_movie_colour(cand) || cand->serial == movie_network_input->serial) {
                        continue;
                    }
                    const u64 out_w = cand->desc.width;
                    const u64 out_h = cand->desc.height;
                    const u64 cross_a = out_w * in_h;
                    const u64 cross_b = out_h * in_w;
                    if (out_w > in_w && out_h > in_h && out_w <= in_w * 4 &&
                        (cross_a > cross_b ? cross_a - cross_b : cross_b - cross_a) * 32 <=
                            cross_a) {
                        output = std::move(cand);
                        break;
                    }
                }
            }
            if (output) {
                auto input_tex = std::move(movie_network_input);
                movie_network_skip = 0;
                if (prepare_movie_network &&
                    impl.movie_network.Finish(program_hash, PrefetchMovieProgram(
                                                                program_hash, program, *control))) {
                    LOG_INFO(Render_Vulkan,
                             "[nvn] movie network ready: the game's own programs run from the next "
                             "frame on");
                }
                if (UpscaleMovieNetwork(*input_tex, *output)) {
                    host->HostCmd().ForgetComputePipeline();
                    skipped();
                    return;
                }
            } else if (!uses_tensor) {
                movie_network_input.reset();
                movie_network_skip = 0;
            } else {
                if (prepare_movie_network) {
                    impl.movie_network.Note(program_hash,
                                            PrefetchMovieProgram(program_hash, program, *control));
                }
                --movie_network_skip;
                if (movie_network_skip == 0) {
                    movie_network_input.reset();
                }
                skipped();
                return;
            }
        }
    } else if (movie_network_replace && replacement_wanted && !run_movie_network && uses_tensor &&
               control->thread_group == std::array<u32, 3>{32, 1, 1} &&
               control->compute.image_count == 0) {
        const size_t tex_limit =
            (std::min<size_t>)(control->compute.texture_count, bound.combined.size());
        const auto recently_compute_written = [&](const Texture& tex) {
            const u64 serial =
                VideoCore::Upscaler::NetworkTextureSerial(tex.serial, tex.desc.view_of);
            const u32 chain_size = static_cast<u32>(impl.compute_chain.size());
            const u32 check_count = (std::min<u32>)(impl.compute_chain_count, 4u);
            for (u32 i = 0; i < check_count; ++i) {
                const auto& entry =
                    impl.compute_chain[(impl.compute_chain_next + chain_size - 1 - i) % chain_size];
                for (const u64 written : entry.written) {
                    if (written != 0 && written == serial) {
                        return true;
                    }
                }
            }
            return false;
        };
        std::shared_ptr<Texture> fallback_tex;
        std::shared_ptr<Texture> input_tex;
        size_t chosen_slot = 0;
        size_t fallback_slot = 0;
        for (size_t i = 0; i < tex_limit; ++i) {
            const u64 handle = bound.combined[i];
            if (handle == 0) {
                continue;
            }
            auto tex = TextureOfId(VideoCommon::Nvn::TextureIdOf(static_cast<u32>(handle)));
            if (!is_movie_colour(tex) || !tex->storage->image || tex->desc.width < 640 ||
                tex->desc.height < 360) {
                continue;
            }
            if (recently_compute_written(*tex)) {
                input_tex = std::move(tex);
                chosen_slot = i;
                break;
            }
            if (!fallback_tex) {
                fallback_tex = std::move(tex);
                fallback_slot = i;
            }
        }
        if (!input_tex && fallback_tex) {
            input_tex = std::move(fallback_tex);
            chosen_slot = fallback_slot;
        }
        if (input_tex) {
            static Common::BootCounter boot;
            static std::unordered_set<u64> logged;
            if (boot.First()) {
                logged.clear();
            }
            if (logged.insert(program_hash).second) {
                LOG_INFO(Render_Vulkan,
                         "[nvn] movie tensor network detected (hash={:016x}, slot={}, input={}x{}); "
                         "replacing chain with HLE upscale",
                         program_hash, chosen_slot, input_tex->desc.width, input_tex->desc.height);
            }
            if (prepare_movie_network) {
                impl.movie_network.Begin(program_hash,
                                         PrefetchMovieProgram(program_hash, program, *control));
            }
            movie_network_input = std::move(input_tex);
            movie_network_skip = 16;
            skipped();
            return;
        }
    }

    const bool ndsr_shape = VideoCore::Upscaler::IsNdsrDispatchShape(
        control->thread_group, control->compute.texture_count, control->compute.image_count,
        PushConstants(true).size());
    if (replacement_wanted && !ndsr_shape) {
        log_skip(program_hash, "dispatch shape", [&] {
            return fmt::format("hash={:016x} threads={}x{}x{} textures={} images={} push_bytes={}",
                               program_hash, control->thread_group[0], control->thread_group[1],
                               control->thread_group[2], control->compute.texture_count,
                               control->compute.image_count, PushConstants(true).size());
        });
    }
    const bool tensor = ndsr_shape && !bound.combined.empty() && uses_tensor;
    if (replacement_wanted && ndsr_shape && bound.combined.empty()) {
        log_skip(program_hash, "no sampled texture", [&] { return fmt::format("hash={:016x}", program_hash); });
    } else if (replacement_wanted && ndsr_shape && !tensor) {
        log_skip(program_hash, "no tensor math", [&] {
            return fmt::format("hash={:016x} instruction_bytes={}", program_hash,
                               control->inst_bytes);
        });
    }
    if (replacement_wanted && tensor) {
        std::array<u32, 8> words{};
        std::memcpy(words.data(), PushConstants(true).data(), sizeof(words));
        const u32 input_id = VideoCommon::Nvn::TextureIdOf(static_cast<u32>(bound.combined[0]));
        u32 output_id{};
        const auto input = TextureOfId(input_id);
        std::shared_ptr<Texture> output;
        VideoCore::Upscaler::Rect input_rect{}, output_rect{};
        if (!input) {
            log_skip(program_hash, "texture lookup", [&] {
                return fmt::format("hash={:016x} input missing", program_hash);
            });
        } else {
            bool bounds_valid = false;
            const size_t image_limit =
                (std::min<size_t>)(control->compute.image_count, bound.image.size());
            for (size_t i = 0; i < image_limit; ++i) {
                const u64 handle = bound.image[i];
                if (handle == 0) {
                    continue;
                }
                const u32 candidate_id = VideoCommon::Nvn::TextureIdOf(static_cast<u32>(handle));
                auto candidate = TextureOfId(candidate_id);
                if (!candidate) {
                    continue;
                }
                VideoCore::Upscaler::Rect candidate_input{}, candidate_output{};
                if (!VideoCore::Upscaler::DecodeNdsrRects(
                        words, candidate_input, candidate_output, input->desc.width,
                        input->desc.height, candidate->desc.width, candidate->desc.height)) {
                    continue;
                }
                bounds_valid = true;
                input_rect = candidate_input;
                output_rect = candidate_output;
                if (!VideoCore::Upscaler::IsUpscaleNetworkDispatch(
                        control->thread_group, control->compute.texture_count,
                        control->compute.image_count, PushConstants(true).size(), true,
                        candidate_input, candidate_output)) {
                    continue;
                }
                output_id = candidate_id;
                output = std::move(candidate);
                break;
            }
            if (!output) {
                log_skip(program_hash, bounds_valid ? "not an upscale" : "rectangle bounds", [&] {
                    return fmt::format(
                        "hash={:016x} words={},{},{},{},{},{},{},{} input={}x{}; no bound output "
                        "slot accepts the network rectangle",
                        program_hash, words[0], words[1], words[2], words[3], words[4], words[5],
                        words[6], words[7], input->desc.width, input->desc.height);
                });
            } else if (UpscaleNetwork(input_rect, output_rect, output_id,
                                      ComputeProgramDecodesSrgb(program_hash,
                                                                program.code[STAGE_COMPUTE],
                                                                control->inst_bytes))) {
                host->HostCmd().ForgetComputePipeline();
                if (VideoCommon::ShaderLog::Enabled()) {
                    const DrawOracle log_oracle{*this, control->compute.HandleTables()};
                    ComputeRequest log_request;
                    log_request.program = {program_hash, &program.control[STAGE_COMPUTE],
                                           &program.code[STAGE_COMPUTE]};
                    log_request.inputs = &log_oracle;
                    resources.Cache().LogComputeFallback(
                        log_request, "upscaling network dispatch replaced by the HLE upscale stage: "
                                     "the game's program is not translated or run");
                }
                skipped();
                return;
            } else {
                log_skip(program_hash, "upscale stage", [&] {
                    return fmt::format("hash={:016x} input={}x{} output={}x{} slot={}",
                                       program_hash, input_rect.width, input_rect.height,
                                       output_rect.width, output_rect.height, output_id);
                });
            }
        }
    }

    const DrawOracle oracle{*this, control->compute.HandleTables()};
    const u64 generation = resources.Cache().ShaderGeneration();
    if (shader_generation != generation) {
        ResetPipelineCache(generation);
    }
    ComputeMemo& memo = compute_memo[static_cast<size_t>(bound.program_serial) &
                                     (compute_memo.size() - 1)];
    std::shared_ptr<ComputePipeline> compute;
    if (memo.pipeline && memo.serial == bound.program_serial &&
        memo.program_hash == program_hash && memo.pipeline->QueriesMatch(oracle)) {
        compute = memo.pipeline;
    } else {
        ComputeRequest request;
        request.program = {program_hash, &program.control[STAGE_COMPUTE],
                           &program.code[STAGE_COMPUTE]};
        request.oracle = &oracle;
        request.inputs = &oracle;
        const bool first_dispatch = !resources.compute_programs.contains(request.program.hash);
        const auto compile_start =
            first_dispatch ? std::chrono::steady_clock::now()
                           : std::chrono::steady_clock::time_point{};
        {
            const Common::FrameStats::AlwaysOnStall lookup{
                Common::FrameStats::Cause::PipelineCompile};
            compute = resources.Cache().GetCompute(request, nullptr, [this](u64 hash) {
                PrefetchUpcomingGraphics(last_mode, 0, hash);
            });
        }
        if (first_dispatch) {
            const auto compile_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                        std::chrono::steady_clock::now() - compile_start)
                                        .count();
            resources.compute_programs.insert(request.program.hash);
            LOG_INFO(Render_Vulkan,
                     "[nvn] compute program {:016x}: group {}x{}x{}, {} push words, {} B shared, "
                     "first dispatch {} ms ({})",
                     request.program.hash, control->thread_group[0], control->thread_group[1],
                     control->thread_group[2], control->compute.push_constant_words,
                     control->shared_memory_bytes, compile_ms, compute ? "ok" : "rejected");
        }
        if (compute) {
            memo = {bound.program_serial, program_hash, compute};
        }
    }
    if (!compute) {
        skipped();
        return;
    }
    if (last_compute_kept != compute.get()) {
        host->HostFlight().keepalive.push_back(compute);
        last_compute_kept = compute.get();
    }
    bool probe_skip = false;
    const bool probe_active = VideoCommon::NvnDrawProbe::Active();
    const VideoCommon::NvnDrawProbe::DispatchInfo probe_info{
        .hash = program_hash,
        .groups = indirect ? std::array<u32, 3>{} : std::array<u32, 3>{p.x, p.y, p.z},
        .indirect = indirect};
    if (probe_active) [[unlikely]] {
        probe_skip = VideoCommon::NvnDrawProbe::OnDispatch(probe_info);
        if (probe_skip && indirect) {
            skipped();
            return;
        }
    }

    BufferRef arguments;
    if (indirect &&
        !ResolveBuffer(p.indirect, 3 * sizeof(u32), false, arguments, ShadowPolicy::Defer)) {
        skipped();
        host->HostFailed("Dispatch", fmt::format("indirect arguments at {:#x} are not in a "
                                                 "memory pool", p.indirect));
        return;
    }
    if (indirect) {
        ResolveIndirectSource(arguments, 3 * sizeof(u32));
    }

    if (Debug::Get().op_log && Debug::FrameSelected(impl.presents_recorded + 1)) {
        std::string line = fmt::format("[nvn] dispatch f{} prog={:016x} {}x{}x{} ubo=[", impl.presents_recorded + 1,
                                       hash_it->second[STAGE_COMPUTE], p.x, p.y, p.z);
        for (u32 slot = 0; slot < bound.uniform.size(); ++slot) {
            if (bound.uniform[slot].address != 0) {
                line += fmt::format("{}:{:#x}/{:#x} ", slot, bound.uniform[slot].address, bound.uniform[slot].size);
            }
        }
        line += "] ssbo=[";
        for (u32 slot = 0; slot < bound.storage.size(); ++slot) {
            if (bound.storage[slot].address != 0) {
                line += fmt::format("{}:{:#x}/{:#x} ", slot, bound.storage[slot].address, bound.storage[slot].size);
            }
        }
        line += "]";
        LOG_INFO(Render_Vulkan, "{}", line);
        const Debug::Config& config = Debug::Get();
        if (config.peek_program != 0 && config.peek_program == hash_it->second[STAGE_COMPUTE]) {
            std::string tex = fmt::format("[nvn] peek f{} prog={:016x} tex=[",
                                          impl.presents_recorded + 1, hash_it->second[STAGE_COMPUTE]);
            for (u32 slot = 0; slot < bound.combined.size(); ++slot) {
                const u32 handle = static_cast<u32>(bound.combined[slot]);
                if (handle == 0) {
                    continue;
                }
                const auto& texture = TextureOfId(VideoCommon::Nvn::TextureIdOf(handle));
                const u64 sampler_serial = SamplerSerialOfId(handle >> 20);
                tex += fmt::format("{}:", slot);
                if (texture) {
                    tex += fmt::format("t{:x}/{}x{}/fmt{}/tgt{}/lv{}/view_of{:x}", texture->serial,
                                       texture->desc.width, texture->desc.height,
                                       texture->desc.format, texture->desc.target,
                                       texture->desc.levels, texture->desc.view_of);
                }
                if (const auto it = impl.samplers.find(sampler_serial); it != impl.samplers.end()) {
                    const VC::SamplerDesc& s = it->second;
                    tex += fmt::format("/s{:x}(f{}{} w{}{}{} cmp{}/{} red{} border {} {} {} {})",
                                       sampler_serial, s.min_filter, s.mag_filter, s.wrap_s,
                                       s.wrap_t, s.wrap_r, s.compare_mode, s.compare_func,
                                       s.reduction, s.border[0], s.border[1], s.border[2],
                                       s.border[3]);
                }
                tex += ' ';
            }
            LOG_INFO(Render_Vulkan, "{}]", tex);
            const bool uniform_peek = config.peek_slot >= 100;
            const u32 peek_slot = uniform_peek ? config.peek_slot - 100 : config.peek_slot;
            const u64 address =
                uniform_peek ? (peek_slot < bound.uniform.size() ? bound.uniform[peek_slot].address : 0)
                             : (peek_slot < bound.storage.size() ? bound.storage[peek_slot].address : 0);
            const u8* bytes = address != 0
                                  ? impl.GuestPointer(address + config.peek_offset,
                                                      u64{config.peek_words} * 4)
                                  : nullptr;
            if (address != 0 && config.watch_address == 3) {
                peek_address = address + config.peek_offset;
            }
            if (bytes != nullptr && config.peek_words != 0) {
                std::vector<float> values(config.peek_words);
                std::memcpy(values.data(), bytes, values.size() * 4);
                if (config.chase_words != 0 && u64{config.chase_word} * 4 + 8 <= values.size() * 4) {
                    u64 pointer = 0;
                    std::memcpy(&pointer, bytes + u64{config.chase_word} * 4, sizeof(pointer));
                    const u64 target = pointer + config.chase_offset;
                    const u64 size = u64{config.chase_words} * 4;
                    std::string hex;
                    if (const u8* chased = pointer != 0 ? impl.GuestPointer(target, size) : nullptr) {
                        for (u64 i = 0; i < size; i += 4) {
                            u32 word;
                            std::memcpy(&word, chased + i, 4);
                            hex += fmt::format(" {:x}", word);
                        }
                    } else {
                        hex = " not readable";
                    }
                    LOG_INFO(Render_Vulkan, "[nvn] chase f{} {:#x}+{:#x} guest:{}",
                             impl.presents_recorded + 1, pointer, config.chase_offset, hex);
                    if (pointer != 0 && config.watch_address == 3) {
                        peek_chase_address = target;
                    }
                }
                if (config.poke_set && config.poke_index < config.peek_words) {
                    std::memcpy(const_cast<u8*>(bytes) + u64{config.poke_index} * 4,
                                &config.poke_value, 4);
                }
                float lo = values[0];
                float hi = values[0];
                double sum = 0.0;
                u32 zeros = 0;
                for (const float v : values) {
                    lo = (std::min)(lo, v);
                    hi = (std::max)(hi, v);
                    sum += v;
                    zeros += v == 0.0f ? 1 : 0;
                }
                std::string words;
                for (u32 i = 0; i < (std::min)(config.peek_words, 512u); ++i) {
                    words += fmt::format(" {:.6g}", values[i]);
                }
                LOG_INFO(Render_Vulkan,
                         "[nvn] peek f{} slot {} {:#x}+{:#x} x{}: min {:.6g} max {:.6g} mean {:.6g} "
                         "zeros {}; first{}",
                         impl.presents_recorded + 1, config.peek_slot, address, config.peek_offset,
                         config.peek_words, lo, hi, sum / values.size(), zeros, words);
            } else {
                LOG_INFO(Render_Vulkan, "[nvn] peek f{} slot {} {:#x}+{:#x}: not readable",
                         impl.presents_recorded + 1, config.peek_slot, address,
                         config.peek_offset);
            }
        }
    }
    CostSplitWork cost_split{costsplit ? CostSplitBeginDispatch(hash_it->second[STAGE_COMPUTE])
                                       : nullptr,
                             true};
    compute_groups = indirect ? std::array<u32, 3>{} : std::array<u32, 3>{p.x, p.y, p.z};
    compute_thread_group = indirect ? std::array<u32, 3>{} : control->thread_group;
    if (!BindDescriptors(*compute, VK_PIPELINE_BIND_POINT_COMPUTE)) {
        skipped();
        return;
    }
    if (replacement_wanted && !probe_skip) {
        NoteComputeChain(compute->descriptors);
    }
    if (grass && !probe_skip && (indirect || (p.x && p.y && p.z))) {
        const u32 count_slot = scatter ? 0U : 1U;
        const u64 count_offset = scatter ? 4U : 8U;
        size_t buffer = 0;
        for (const auto& binding : compute->descriptors.bindings) {
            if (binding.kind == VC::DescriptorKind::StorageBuffer &&
                binding.storage_source == VC::StorageSource::ComputeStorageEntry &&
                binding.slot == count_slot && buffer < scratch_buffers.size()) {
                const auto& counter = scratch_buffers[buffer];
                if (counter.buffer && counter.range >= count_offset + sizeof(u32) &&
                    counter.offset % sizeof(u32) == 0 && bound.storage[count_slot].address != 0) {
                    host->HostFlushBarrier();
                    host->HostCmd().FillBuffer(counter.buffer, counter.offset + count_offset,
                                               sizeof(u32), 0);
                    host->HostMarkTransferWritten();
                    host->HostFlushBarrier();
                    static std::array<Common::BootCounter, 2> logged;
                    if (logged[count_slot].First()) {
                        LOG_INFO(Render_Vulkan, "[nvn] MKW {} counter cleared before dispatch",
                                 scatter ? "scatter" : "cull");
                    }
                }
                break;
            }
            if (binding.kind == VC::DescriptorKind::UniformBuffer ||
                binding.kind == VC::DescriptorKind::StorageBuffer) {
                buffer += binding.count;
            }
        }
    }
    std::string probe_prefix;
    if (probe_active) [[unlikely]] {
        if (const auto ticket = VideoCommon::NvnDrawProbe::DumpRequested(probe_info)) {
            ProbeDispatchDump(*ticket, *compute, *control, p, indirect ? &arguments : nullptr,
                              program_hash, probe_skip);
            probe_prefix = fmt::format("{}-{}", ticket->path, ticket->index + 1);
        }
    }
    const Debug::Config& backing_config = Debug::Get();
    if (backing_config.log_backing_program == hash_it->second[STAGE_COMPUTE] &&
        log_backing_dispatches < backing_config.log_backing_max) {
        ++log_backing_dispatches;
        for (u32 slot = 0; slot < bound.storage.size(); ++slot) {
            const BufferBinding& storage = bound.storage[slot];
            if (storage.address == 0) {
                continue;
            }
            Pool* pool = nullptr;
            u64 pool_offset = 0;
            const bool mapped = impl.ResolveBuffer(storage.address, storage.size != 0 ? storage.size : 1,
                                                   pool, pool_offset);
            bool shadow = false;
            if (mapped && storage.size != 0) {
                for (const Shadow& live : shadows) {
                    if (live.pool == pool && pool_offset >= live.begin &&
                        pool_offset + storage.size <= live.end) {
                        shadow = true;
                        break;
                    }
                }
            }
            bool raw_table = false;
            bool atomic = false;
            for (const VC::DescriptorBinding& descriptor : compute->descriptors.bindings) {
                if (descriptor.role != VC::DescriptorRole::StorageBuffer ||
                    slot < descriptor.slot || slot - descriptor.slot >= descriptor.count) {
                    continue;
                }
                raw_table |= descriptor.is_raw_global_table &&
                             descriptor.storage_source != VC::StorageSource::None;
                atomic |= descriptor.is_atomic_target;
            }
            const BackingClass backing = ClassifyBacking(
                raw_table, shadow, mapped && pool != nullptr &&
                                       (pool->backing == Pool::Backing::Mirror ||
                                        pool->vram_mirror != nullptr),
                mapped && pool != nullptr && pool->backing == Pool::Backing::Imported,
                mapped && pool != nullptr && pool->backing == Pool::Backing::DeviceLocal);
            LOG_INFO(Render_Vulkan,
                     "[nvn] backing prog={:016x} dispatch={} slot={} guest={:#x} size={:#x} "
                     "class={} atomic={}",
                     hash_it->second[STAGE_COMPUTE], log_backing_dispatches, slot, storage.address,
                     storage.size, BackingClassName(backing), atomic);
        }
    }


    if (indirect) {
        if (arguments.pool != nullptr && arguments.pool->backing == Pool::Backing::Mirror) {
            host->HostUploadRange(*arguments.pool, arguments.pool_offset, 3 * sizeof(u32));
        }
        host->HostFlushBarrier();
    }
    std::optional<InFlight::PathDiff> pathdiff;
    if (VideoCommon::PathDiff::Enabled()) [[unlikely]] {
        pathdiff = PathDiffBegin(*compute, false, hash_it->second,
                                 indirect ? &arguments : nullptr, 3 * sizeof(u32));
        if (pathdiff) {
            pathdiff->capture.groups = compute_groups;
            pathdiff->capture.indirect = indirect;
            pathdiff->capture.block = control->thread_group;
        }
    }

    if (impl.debug_capture && !probe_skip) [[unlikely]] {
        CaptureBeforeDispatch(*compute, hash_it->second[STAGE_COMPUTE], p, *control,
                              indirect ? &arguments : nullptr);
    }
    vk::CommandBuffer cmd = host->HostCmd();
    GpuProf::Flight* const prof = ProfFlight();
    const GpuProf::Scope prof_scope{
        prof, cmd,
        prof ? GpuProf::Tag{.kind = GpuProf::Kind::Dispatch,
                            .zero_size = prof_zero_size,
                            .count = indirect ? 0u
                                              : static_cast<u32>((std::min<u64>)(
                                                    u64{p.x} * p.y * p.z, ~u32{0})),
                            .hash_a = hash_it->second[STAGE_COMPUTE],
                            .width = indirect ? 0u : p.x,
                            .height = indirect ? 0u : p.y,
                            .shape = indirect ? 0u : p.z}
             : GpuProf::Tag{},
        0, cs_mode != CostSplit::Mode::Count ? 1u : 0u};
    if (run_movie_network && impl.movie_network.Starts(program_hash)) {
        TimeMovieNetwork(false);
    }
    cmd.BindPipeline(VK_PIPELINE_BIND_POINT_COMPUTE, *compute->pipeline);
    if (probe_skip) [[unlikely]] {
        cmd.Dispatch(0, 0, 0);
    } else if (cs_mode == CostSplit::Mode::NoGroups || cs_mode == CostSplit::Mode::OneGroup)
        [[unlikely]] {
        const std::array<u32, 3> groups = CostSplit::Groups(cs_mode, {p.x, p.y, p.z});
        cmd.Dispatch(groups[0], groups[1], groups[2]);
        CostSplitClamped();
    } else if (indirect) {
        cmd.DispatchIndirect(arguments.buffer, arguments.offset);
    } else {
        cmd.Dispatch(p.x, p.y, p.z);
        counters.dispatch_groups += u64{p.x} * p.y * p.z;
    }
    cost_split.recorded = true;
    if (run_movie_network && impl.movie_network.Ends(program_hash)) {
        TimeMovieNetwork(true);
    }
    host->HostMarkDispatchWritten();
    if (impl.debug_capture && !probe_skip) [[unlikely]] {
        CaptureOnDispatch(hash_it->second[STAGE_COMPUTE]);
    }
    if (!probe_prefix.empty()) [[unlikely]] {
        ProbeNoteImages(probe_prefix, u64{2048} * 2048);
        ProbeFlushImages();
    }
    if (pathdiff) [[unlikely]] {
        PathDiffEnd(std::move(*pathdiff));
    }
}

}
