// SPDX-FileCopyrightText: Copyright 2026 Eglantine Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2018 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <cinttypes>
#include <cstring>
#include <mutex>
#include <span>
#include <vector>

#include <openssl/evp.h>

#include "common/common_funcs.h"
#include "common/game_ids.h"
#include "common/game_presets.h"
#include "common/hex_util.h"
#include "common/logging.h"
#include "common/lz4_compression.h"
#include "common/zbic_compression.h"
#include "common/settings.h"
#include "common/swap.h"
#include "core/core.h"
#include "core/file_sys/patch_manager.h"
#include "core/hle/kernel/code_set.h"
#include "core/hle/kernel/k_page_table.h"
#include "core/hle/kernel/k_process.h"
#include "core/hle/kernel/k_thread.h"
#include "core/hle/nvn/bridge.h"
#include "core/hle/nvn/config.h"
#include "core/hle/nvn/hle_call.h"
#include "core/hle/nvn/thunk_encoding.h"
#include "core/hle/service/nx2_oot_time.h"
#include "core/loader/nso.h"
#include "core/memory.h"

#ifdef HAS_NCE
#include "core/arm/nce/patcher.h"
#endif

namespace Loader {
namespace {
struct MODHeader {
    u32_le magic;
    u32_le dynamic_offset;
    u32_le bss_start_offset;
    u32_le bss_end_offset;
    u32_le eh_frame_hdr_start_offset;
    u32_le eh_frame_hdr_end_offset;
    u32_le module_offset;
};
static_assert(sizeof(MODHeader) == 0x1c, "MODHeader has incorrect size.");

constexpr u32 PageAlignSize(u32 size) {
    return static_cast<u32>((size + Core::Memory::YUZU_PAGEMASK) & ~Core::Memory::YUZU_PAGEMASK);
}
}

bool NSOHeader::IsSegmentCompressed(size_t segment_num) const {
    ASSERT_MSG(segment_num < 3, "Invalid segment {}", segment_num);
    return ((flags >> segment_num) & 1) != 0;
}

AppLoader_NSO::AppLoader_NSO(FileSys::VirtualFile file_) : AppLoader(std::move(file_)) {}

FileType AppLoader_NSO::IdentifyType(const FileSys::VirtualFile& in_file) {
    u32 magic = 0;
    if (in_file->ReadObject(&magic) != sizeof(magic)) {
        return FileType::Error;
    }

    if (Common::MakeMagic('N', 'S', 'O', '0') != magic) {
        return FileType::Error;
    }

    return FileType::NSO;
}

std::optional<VAddr> AppLoader_NSO::LoadModule(Kernel::KProcess& process, Core::System& system, const FileSys::VfsFile& nso_file, VAddr load_base, bool should_pass_arguments, bool load_into_process, std::optional<FileSys::PatchManager> pm, std::vector<Core::NCE::Patcher>* patches, s32 patch_index, ResultStatus* out_status) {
    if (nso_file.GetSize() < sizeof(NSOHeader))
        return std::nullopt;
    NSOHeader nso_header{};
    if (sizeof(NSOHeader) != nso_file.ReadObject(&nso_header))
        return std::nullopt;
    if (nso_header.magic != Common::MakeMagic('N', 'S', 'O', '0'))
        return std::nullopt;
    if (nso_header.segments.empty())
        return std::nullopt;

    const size_t module_start = [&]() -> size_t {
#ifdef HAS_NCE
        if (patches && load_into_process) {
            auto* patch = &patches->operator[](patch_index);
            if (patch->GetPatchMode() == Core::NCE::PatchMode::PreText) {
                return patch->GetSectionSize();
            } else if (patch->GetPatchMode() == Core::NCE::PatchMode::Split) {
                return patch->GetPreSectionSize();
            }
        }
#endif
        return 0;
    }();

    auto const last_segment_it = &nso_header.segments[nso_header.segments.size() - 1];
    Kernel::CodeSet codeset;
    codeset.memory.resize(module_start + last_segment_it->location + last_segment_it->size);
    {
        std::vector<u8> compressed_data(*std::ranges::max_element(nso_header.segments_compressed_size));
        std::vector<u8> decompressed_size(std::ranges::max_element(nso_header.segments, [](auto const& a, auto const& b) {
            return a.size < b.size;
        })->size);
        constexpr std::array<const char*, 3> segment_names{".text", ".rodata", ".data"};
        const auto corrupt = [&](std::size_t i, const char* what) -> std::optional<VAddr> {
            LOG_ERROR(Loader, "NSO module '{}' is corrupt: {} {}", nso_file.GetName(),
                      segment_names[i], what);
            if (out_status) {
                *out_status = ResultStatus::ErrorCorruptNSO;
            }
            return std::nullopt;
        };
        for (std::size_t i = 0; i < nso_header.segments.size(); ++i) {
            const u32 size = nso_header.segments[i].size;
            const u32 compressed_size = nso_header.segments_compressed_size[i];
            if (nso_file.Read(compressed_data.data(), compressed_size,
                              nso_header.segments[i].offset) != compressed_size) {
                return corrupt(i, "is truncated");
            }
            const u8* segment_data = compressed_data.data();
            if (size == 0) {
            } else if (nso_header.IsSegmentCompressed(i)) {
                if (nso_header.IsZBICCompressed()) {
                    const int r = Common::Compression::DecompressDataZBIC(
                        std::span<u8>{decompressed_size}.first(size),
                        std::span<const u8>{compressed_data}.first(compressed_size)
                    );
                    if (r != int(size)) {
                        return corrupt(i, "failed ZBIC decompression");
                    }
                } else {
                    int r = Common::Compression::DecompressDataLZ4(
                        decompressed_size.data(),
                        size,
                        compressed_data.data(),
                        compressed_size
                    );
                    if (r != int(size)) {
                        return corrupt(i, "failed LZ4 decompression");
                    }
                }
                segment_data = decompressed_size.data();
            } else if (compressed_size != size) {
                return corrupt(i, "is stored uncompressed with a mismatched file size");
            }

            if (nso_header.IsSegmentHashChecked(i)) {
                NSOHeader::SHA256Hash hash{};
                unsigned int hash_size = 0;
                if (EVP_Digest(segment_data, size, hash.data(), &hash_size, EVP_sha256(),
                               nullptr) != 1) {
                    LOG_WARNING(Loader, "NSO module '{}': could not hash {}",
                                nso_file.GetName(), segment_names[i]);
                } else if (hash != nso_header.segment_hashes[i]) {
                    LOG_WARNING(Loader, "NSO module '{}': {} does not match its SHA-256",
                                nso_file.GetName(), segment_names[i]);
                }
            }

            if (size != 0) {
                std::memcpy(
                    codeset.memory.data() + module_start + nso_header.segments[i].location,
                    segment_data,
                    size
                );
            }
            codeset.segments[i].addr = module_start + nso_header.segments[i].location;
            codeset.segments[i].offset = module_start + nso_header.segments[i].location;
            codeset.segments[i].size = nso_header.segments[i].size;
        }
    }

    if (should_pass_arguments && !Settings::values.program_args.GetValue().empty()) {
        const auto arg_data{Settings::values.program_args.GetValue()};

        codeset.DataSegment().size += NSO_ARGUMENT_DATA_ALLOCATION_SIZE;
        NSOArgumentHeader args_header{NSO_ARGUMENT_DATA_ALLOCATION_SIZE, static_cast<u32_le>(arg_data.size()), {}};
        const auto end_offset = codeset.memory.size();
        codeset.memory.resize(u32(codeset.memory.size()) + NSO_ARGUMENT_DATA_ALLOCATION_SIZE);
        std::memcpy(codeset.memory.data() + end_offset, &args_header, sizeof(NSOArgumentHeader));
        std::memcpy(codeset.memory.data() + end_offset + sizeof(NSOArgumentHeader), arg_data.data(), arg_data.size());
    }

    codeset.DataSegment().size += nso_header.segments[2].bss_size;
    u32 image_size = PageAlignSize(u32(codeset.memory.size()) + nso_header.segments[2].bss_size);
    codeset.memory.resize(image_size);

    for (std::size_t i = 0; i < nso_header.segments.size(); ++i) {
        codeset.segments[i].size = PageAlignSize(codeset.segments[i].size);
    }

    const auto name = nso_file.GetName();
    if (pm && (pm->HasNSOPatch(nso_header.build_id, name) || Settings::values.dump_nso)) {
        std::span<u8> patchable_section(codeset.memory.data() + module_start, codeset.memory.size() - module_start);
        std::vector<u8> pi_header(sizeof(NSOHeader) + patchable_section.size());
        std::memcpy(pi_header.data(), &nso_header, sizeof(NSOHeader));
        std::memcpy(pi_header.data() + sizeof(NSOHeader), patchable_section.data(),
                    patchable_section.size());

        pi_header = pm->PatchNSO(pi_header, name);

        std::copy(pi_header.begin() + sizeof(NSOHeader), pi_header.end(), patchable_section.data());
    }

    if (name == "main" && process.GetProgramId() == Common::GameIds::StarFoxProgramId) {
        constexpr u32 Fps = 60;
        constexpr size_t Offset = 0xB444ADC;
        constexpr std::array<u32, 3> Original{0xBD4223E1, 0x1E202028, 0x540000ED};
        constexpr std::array<u8, 20> BuildId{
            0xA7, 0x73, 0x0D, 0x0F, 0x74, 0xD1, 0x68, 0xD9, 0x04, 0x22,
            0x35, 0x4C, 0x83, 0x17, 0xF7, 0x6F, 0xF7, 0x8A, 0xD9, 0x38};
        const auto& text = nso_header.segments[0];
        if (std::equal(BuildId.begin(), BuildId.end(), nso_header.build_id.begin()) &&
            Offset >= text.location && Offset + sizeof(Original) <= u64{text.location} + text.size &&
            module_start + Offset + sizeof(Original) <= codeset.memory.size() &&
            std::memcmp(codeset.memory.data() + module_start + Offset, Original.data(),
                        sizeof(Original)) == 0) {
            constexpr std::array<u32, 3> replacement{
                0x52800019U | (Fps << 5),
                0x1E2E1000,
                0x14000035};
            std::memcpy(codeset.memory.data() + module_start + Offset, replacement.data(),
                        sizeof(replacement));
            LOG_INFO(Loader, "Star Fox output interval: {} FPS; guest clock unchanged", Fps);
        } else {
            LOG_WARNING(Loader,
                        "Star Fox output patch skipped: unsupported build or instructions");
        }
    }

    const bool mkw_main = name == "main" &&
                          process.GetProgramId() == Settings::MarioKartWorldProgramId;
    const bool mkw_30 = Settings::values.mkw_30fps.GetValue();
    const bool mkw_vtx_pacing =
        mkw_main && process.IsApplication() &&
#ifdef HAS_NCE
        patches == nullptr &&
#endif
        Settings::values.renderer_backend.GetValue() == Settings::RendererBackend::Vulkan &&
        Settings::ResolveNvnHle().hle;
    const bool mkw_dynamic =
        mkw_vtx_pacing ? !mkw_30 : Settings::values.mkw_dynamic_fps.GetValue();
    bool mkw_dynamic_fps_patch_applied = false;
    if (mkw_main && (mkw_dynamic || mkw_30)) {
        constexpr u32 ModeLoadInsn = 0xB9421268;
        const u32 mode = mkw_dynamic ? 0U : 2U;
        const u32 mode_instruction = 0x52800008U | (mode << 5);
        const auto& text = nso_header.segments[0];
        u8* const code = codeset.memory.data() + module_start + text.location;
        const size_t count = text.size / sizeof(u32);
        const auto word = [code](size_t index) {
            u32 value;
            std::memcpy(&value, code + index * sizeof(u32), sizeof(value));
            return value;
        };
        size_t mode_site = 0;
        size_t mode_matches = 0;
        for (size_t i = 2; i + 8 < count; ++i) {
            if (word(i) != ModeLoadInsn || word(i - 2) != 0x6B01013F ||
                (word(i - 1) & 0xFF00001F) != 0x54000001 ||
                (word(i + 1) & 0xFF00001F) != 0x35000008) {
                continue;
            }
            for (size_t j = i + 2; j < i + 8; ++j) {
                if (word(j) == 0x52A84E08) {
                    mode_site = i;
                    ++mode_matches;
                    break;
                }
            }
        }

        size_t frame_time_site = 0;
        size_t frame_time_matches = 0;
        if (mode_matches == 1 && mkw_dynamic) {
            for (size_t i = mode_site + 1; i < mode_site + 32 && i < count; ++i) {
                if ((word(i) & 0xFFFFFFE0) == 0xF9409660) {
                    frame_time_site = i;
                    ++frame_time_matches;
                }
            }
        }

        if (mode_matches == 1 && (!mkw_dynamic || frame_time_matches == 1)) {
            std::memcpy(code + mode_site * sizeof(u32), &mode_instruction,
                        sizeof(mode_instruction));
            if (mkw_dynamic) {
                const u32 whole_frame_time = 0xF9407660 | (word(frame_time_site) & 0x1F);
                std::memcpy(code + frame_time_site * sizeof(u32), &whole_frame_time,
                            sizeof(whole_frame_time));
                mkw_dynamic_fps_patch_applied = true;
            }
            LOG_INFO(Loader, "Mario Kart World: {} FPS mode enabled (main+{:#x})",
                     mkw_dynamic ? "dynamic" : "30",
                     text.location + mode_site * sizeof(u32));
        } else {
            LOG_WARNING(Loader,
                        "Mario Kart World FPS patch skipped (mode matches {}, frame-time matches {})",
                        mode_matches, frame_time_matches);
        }
    }

    u64 frame_interval_offset = 0;
    u64 frame_interval_source_offset = 0;
    if (name == "main" &&
        process.GetProgramId() == Common::GameIds::HyruleWarriorsProgramId) {
        const auto& text = nso_header.segments[0];
        const u8* const image = codeset.memory.data() + module_start;
        const u64 image_end = codeset.memory.size() - module_start;
        const auto word = [image](u64 offset) {
            u32 value;
            std::memcpy(&value, image + offset, sizeof(value));
            return value;
        };
        const auto fits = [image_end](u64 offset, u64 size) {
            return image_end >= size && offset <= image_end - size;
        };
        const auto adrp_page =[](u64 pc, u32 insn) {
            s64 pages = static_cast<s64>((((insn >> 5) & 0x7FFFF) << 2) | ((insn >> 29) & 3));
            if (pages & (s64{1} << 20)) {
                pages -= s64{1} << 21;
            }
            return (pc & ~u64{0xFFF}) + static_cast<u64>(pages * 0x1000);
        };
        size_t matches = 0;
        for (u64 pc = text.location + 32; pc + 8 <= text.location + text.size; pc += 4) {
            if (word(pc) != 0xB9400133 || word(pc + 4) != 0xB9000113) {
                continue;
            }
            const u32 adrp_global = word(pc - 8);
            const u32 add_global = word(pc - 4);
            const u32 adrp_got = word(pc - 32);
            const u32 ldr_got = word(pc - 24);
            if ((adrp_global & 0x9F00001F) != 0x90000008 || (add_global & 0xFFC003FF) != 0x91000108 ||
                (adrp_got & 0x9F00001F) != 0x90000009 || (ldr_got & 0xFFC003FF) != 0xF9400129) {
                continue;
            }
            ++matches;
            frame_interval_offset = adrp_page(pc - 8, adrp_global) + ((add_global >> 10) & 0xFFF);
            const u64 got = adrp_page(pc - 32, adrp_got) + ((ldr_got >> 10) & 0xFFF) * 8;
            frame_interval_source_offset = 0;
            if (fits(got, sizeof(u64))) {
                std::memcpy(&frame_interval_source_offset, image + got, sizeof(u64));
            }
        }
        if (matches == 1 && fits(frame_interval_offset, sizeof(u32)) &&
            frame_interval_source_offset != 0 && fits(frame_interval_source_offset, sizeof(u32))) {
            LOG_INFO(Loader, "Hyrule Warriors frame interval at main+{:#x} (from main+{:#x})",
                     frame_interval_offset, frame_interval_source_offset);
        } else {
            LOG_WARNING(Loader, "Hyrule Warriors frame interval not found ({} matches)", matches);
            frame_interval_offset = frame_interval_source_offset = 0;
        }
    }

#ifdef HAS_NCE
    const auto& code = codeset.CodeSegment();
    auto* patch = patches ? &patches->operator[](patch_index) : nullptr;
    if (patch && !load_into_process) {
        patch->SetModuleID(nso_header.build_id);
        while (!patch->PatchText(codeset.memory, code)) {
            patch = &patches->emplace_back();
            patch->SetModuleID(nso_header.build_id);
        }
    } else if (patch) {
        const size_t size_before_relocate = codeset.memory.size();
        if (patch->RelocateAndCopy(load_base, code, codeset.memory, &process.GetPostHandlers())) {
            auto& patch_segment = codeset.PatchSegment();
            auto& post_patch_segment = codeset.PostPatchSegment();
            const auto patch_mode = patch->GetPatchMode();
            if (patch_mode == Core::NCE::PatchMode::PreText) {
                patch_segment.addr = 0;
                patch_segment.size = static_cast<u32>(patch->GetSectionSize());
            } else if (patch_mode == Core::NCE::PatchMode::Split) {
                patch_segment.addr = 0;
                patch_segment.size = static_cast<u32>(patch->GetPreSectionSize());
                post_patch_segment.addr = size_before_relocate;
                post_patch_segment.size = static_cast<u32>(patch->GetSectionSize());
            } else {
                patch_segment.addr = image_size;
                patch_segment.size = static_cast<u32>(patch->GetSectionSize());
            }
        }

        image_size = static_cast<u32>(codeset.memory.size());
    }
#endif

    u32 nvn_region_offset = 0;
    const auto nvn_config = Core::NvnHle::ConfigFromEnvironment();
    std::optional<Core::NvnHle::StandaloneBootstrap> standalone_nvn;
    if (name == "main" && nvn_config.hle && Settings::CurrentProgramIsSwitch2()) {
        const auto& text = nso_header.segments[0];
        standalone_nvn = Core::NvnHle::FindStandaloneBootstrap(
            std::span{codeset.memory}.subspan(module_start), text.location, text.size);
    }
    if ((name == "sdk" && nvn_config.AnyEnabled()) || standalone_nvn) {
        bool allowed = true;
#ifdef HAS_NCE
        allowed = patch == nullptr;
#endif
        if (allowed) {
            nvn_region_offset = image_size;
            image_size += Core::NvnHle::Thunk::RegionBytes;
        } else {
            static std::once_flag nce_logged;
            std::call_once(nce_logged, [] {
                LOG_WARNING(Loader, "[nvn] census/HLE requested but NCE is active; bridge disabled");
            });
        }
    }

    if (!load_into_process) {
#ifdef HAS_NCE
        if (patch && patch->GetPatchMode() == Core::NCE::PatchMode::Split) {
            return load_base + patch->GetPreSectionSize() + image_size + patch->GetSectionSize();
        } else if (patch && patch->GetPatchMode() == Core::NCE::PatchMode::PreText) {
            return load_base + patch->GetSectionSize() + image_size;
        } else if (patch && patch->GetPatchMode() == Core::NCE::PatchMode::PostData) {
            return load_base + image_size + patch->GetSectionSize();
        }
#endif
        return load_base + image_size;
    }

    if (pm) {
        if (name == "main")
            system.SetApplicationProcessBuildID(nso_header.build_id);

        const auto cheats = pm->CreateCheatList(nso_header.build_id);
        if (!cheats.empty()) {
            system.RegisterCheatList(cheats, nso_header.build_id, load_base, image_size);
        }
    }

    LOG_INFO(Loader, "Module {} loaded at {:#x} (size {:#x})", nso_file.GetName(), load_base, image_size);
    if (nvn_region_offset != 0) {
        codeset.memory.resize(image_size);
        codeset.DataSegment().size += Core::NvnHle::Thunk::RegionBytes;
        if (process.IsApplication()) {
            const Settings::NvnHleChoice choice = Settings::ResolveNvnHle();
            LOG_INFO(Loader, "[nvn] graphics path: {} ({})",
                     choice.hle ? "NVN (VTX-HLE)" : "emulated GPU", Settings::NvnHleReasonText(choice.reason));
            Core::NvnHle::Bridge::Instance().SetHle(choice.hle);
            if (choice.hle) {
                Core::NvnHle::Hle::RegisterAll(Core::NvnHle::Bridge::Instance());
                process.GetMemory().EnablePageTracker();
            }
            Core::NvnHle::Bridge::Instance().PrepareSdk(
                {std::span{codeset.memory}, nvn_region_offset, load_base,
                 Common::HexToString(nso_header.build_id), standalone_nvn});
        }
    }
    if (name == "sdk" && nvn_region_offset == 0 && process.IsApplication()) {
        const Settings::NvnHleChoice choice = Settings::ResolveNvnHle();
        LOG_INFO(Loader, "[nvn] graphics path: emulated GPU ({})",
                 choice.hle ? "the NVN bridge is not available with this CPU backend"
                            : Settings::NvnHleReasonText(choice.reason));
    }
    if (name == "main" && process.GetProgramId() == Common::GameIds::OcarinaOfTimeProgramId) {
        const std::span<const u8> image{codeset.memory};
        const u64 delta_offset = Service::Nx2OotTime::FindDeltaOffset(
            image.subspan((std::min)(module_start, image.size())),
            Common::HexToString(nso_header.build_id));
        process.SetOotDeltaAddress(
            delta_offset != 0 ? load_base + module_start + delta_offset : 0);
    }
    if (frame_interval_offset != 0) {
        process.SetFrameIntervalAddresses(load_base + module_start + frame_interval_offset,
                                          load_base + module_start + frame_interval_source_offset);
    }
    process.LoadModule(system.Kernel(), std::move(codeset), load_base);
    if (nvn_region_offset != 0 && process.IsApplication()) {
        Core::NvnHle::Bridge::Instance().Activate(&process, load_base + nvn_region_offset,
                                                  process.GetProgramId());
    }
    if (name == "main" && process.GetProgramId() == Settings::MarioKartWorldProgramId) {
        process.SetMkwDynamicFpsPatchApplied(mkw_dynamic_fps_patch_applied);
    }
    return load_base + image_size;
}

AppLoader_NSO::LoadResult AppLoader_NSO::Load(Kernel::KProcess& process, Core::System& system) {
    if (is_loaded) {
        return {ResultStatus::ErrorAlreadyLoaded, {}};
    }

    modules.clear();

    const VAddr base_address = GetInteger(process.GetEntryPoint());
    ResultStatus module_status = ResultStatus::ErrorLoadingNSO;
    if (!LoadModule(process, system, *file, base_address, true, true, {}, nullptr, -1,
                    &module_status)) {
        return {module_status, {}};
    }

    modules.insert_or_assign(base_address, file->GetName());
    LOG_DEBUG(Loader, "loaded module {} @ {:#x}", file->GetName(), base_address);

    is_loaded = true;
    return {ResultStatus::Success, LoadParameters{Kernel::KThread::DefaultThreadPriority,
                                                  Core::Memory::DEFAULT_STACK_SIZE}};
}

ResultStatus AppLoader_NSO::ReadNSOModules(Modules& out_modules) {
    out_modules = this->modules;
    return ResultStatus::Success;
}

}
