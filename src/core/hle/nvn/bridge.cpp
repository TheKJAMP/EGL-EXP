// SPDX-FileCopyrightText: Copyright 2026 Vortex727 (FUKKO)
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <unordered_map>

#include <fmt/format.h>

#include "common/fs/fs.h"
#include "common/fs/path_util.h"
#include "common/logging.h"
#include "core/arm/arm_interface.h"
#include "core/core.h"
#include "core/det_mode.h"
#include "core/hle/kernel/k_process.h"
#include "core/hle/kernel/k_thread.h"
#include "core/hle/kernel/kernel.h"
#include "core/hle/kernel/physical_core.h"
#include "core/hle/nvn/bridge.h"
#include "core/hle/nvn/direct_calls.h"
#include "core/hle/nvn/hle_running.h"
#include "core/hle/nvn/dynsym.h"
#include "core/hle/nvn/function_table.h"
#include "core/hle/nvn/hle_runtime.h"
#include "core/hle/nvn/sdk_device_info.h"
#include "core/hle/nvn/sdk_dlss_layout.h"
#include "core/hle/nvn/sdk_impl_table.h"
#include "core/memory.h"
#include "core/savestate/enabled.h"
#include "video_core/nvn/recorder.h"
#include "video_core/renderer_base.h"

namespace Core::NvnHle {
namespace {

using VideoCommon::Nvn::BindingQueue;
using VideoCommon::Nvn::ScalarCommand;
using VideoCommon::Nvn::StateKind;

struct BindingSpec {
    ScalarCommand command{};
    StateKind state{};
};

constexpr BindingSpec QueuedBinding(std::string_view name) {
    if (name == "nvnCommandBufferBindTexture") {
        return {ScalarCommand::BindTexture};
    }
    if (name == "nvnCommandBufferBindUniformBuffer") {
        return {ScalarCommand::BindUniformBuffer};
    }
    if (name == "nvnCommandBufferBindStorageBuffer") {
        return {ScalarCommand::BindStorageBuffer};
    }
    if (name == "nvnCommandBufferBindVertexBuffer") {
        return {ScalarCommand::BindVertexBuffer};
    }
    if (name == "nvnCommandBufferDrawElementsInstanced") {
        return {ScalarCommand::DrawElementsInstanced};
    }
    if (name == "nvnCommandBufferCallCommands") {
        return {ScalarCommand::CallCommands};
    }
    if (name == "nvnCommandBufferBindBlendState") {
        return {ScalarCommand::BindState, StateKind::Blend};
    }
    if (name == "nvnCommandBufferBindColorState") {
        return {ScalarCommand::BindState, StateKind::Color};
    }
    if (name == "nvnCommandBufferBindChannelMaskState") {
        return {ScalarCommand::BindState, StateKind::ChannelMask};
    }
    if (name == "nvnCommandBufferBindPolygonState") {
        return {ScalarCommand::BindState, StateKind::Polygon};
    }
    if (name == "nvnCommandBufferBindDepthStencilState") {
        return {ScalarCommand::BindState, StateKind::DepthStencil};
    }
    return {ScalarCommand::None};
}

constexpr u32 BindingSlots = 8;
constexpr auto BindingWords(u32 slot, BindingSpec spec) {
    const auto command = spec.command;
    using namespace VideoCommon::Nvn;
    static_assert(GUEST_TAG_MAGIC == 0x564E4445 && static_cast<u32>(ObjectKind::CommandBuffer) == 3);
    static_assert(BindingQueue::Slots == 256 && BindingQueue::Capacity == 15);
    static_assert(offsetof(BindingQueue, count) == 8 && offsetof(BindingQueue, entries) == 32);
    static_assert(offsetof(BindingQueue::Entry, value) == 16);
    static_assert(Thunk::BindingBytes == BindingQueue::Slots * sizeof(BindingQueue));
    const u32 distance = Thunk::BindingOffset - Thunk::SlotOffset(slot) - 9 * sizeof(u32);
    const bool vertex = command == ScalarCommand::BindVertexBuffer;
    const u32 nop = 0xD503201F;
    std::array<u32, BindingSlots * 4> code{
        0xB4000400,
        0xA9402809,
        0xD28888AB,
        0xF2AAC9CB,
        0xF2C0006B,
        0xEB0B013F,
        0x54000341,
        0x7104015F,
        0x54000302,
        0x1000000C | ((distance >> 2) << 5),
        0x2A0A03EB,
        0x8B0B258C,
        0xF9400189,
        0xEB0A013F,
        0x54000241,
        0xB400022A,
        0xB940098B,
        0x71003D7F,
        0x540001C2,
        0x8B0B158D,
        0x5280000E | (static_cast<u32>(command) << 5),
    };
    auto emit = code.begin() + 21;
    if (command == ScalarCommand::DrawElementsInstanced) {
        static_assert(offsetof(BindingQueue::IndexedDraw, index_address) == 16);
        *emit++ = 0x2A020029;
        *emit++ = 0x72103D3F;
        *emit++ = 0x54000121;
        *emit++ = 0x2A02402A;
        *emit++ = 0x290429AE;
        *emit++ = 0x290515A3;
        *emit++ = 0xF90019A4;
        *emit++ = 0x29071DA6;
    } else if (command == ScalarCommand::CallCommands) {
        *emit++ = 0x7100043F;
        *emit++ = 0x54000141;
        *emit++ = 0xB4000122;
        *emit++ = 0xF240085F;
        *emit++ = 0x540000E1;
        *emit++ = 0xF9400049;
        *emit++ = 0xA9027DAE;
        *emit++ = 0xA9037DA9;
    } else if (command == ScalarCommand::BindState) {
        const u32 kind = static_cast<u32>(spec.state);
        const bool wide = STATE_OBJECT_SIZES[kind] == 8;
        *emit++ = 0xB4000161;
        *emit++ = wide ? 0xF240083F : 0xF240043F;
        *emit++ = 0x54000121;
        *emit++ = wide ? 0xF9400029 : 0xB9400029;
        *emit++ = 0x5280000A | (kind << 5);
        *emit++ = 0xA90229AE;
        *emit++ = 0xA9037DA9;
    } else {
        *emit++ = vertex ? 0x7100403Fu : 0x7100203Fu;
        *emit++ = 0x54000142;
        *emit++ = vertex ? nop : 0x37F80122;
        *emit++ = vertex ? 0x29047DAEu : 0x290405AEu;
        *emit++ = vertex ? 0xB90029A1u : 0xB90029A2u;
        *emit++ = vertex ? 0xA9030DA2u : 0xA90311A3u;
    }
    *emit++ = 0x1100056B;
    *emit++ = 0xB900098B;
    *emit++ = 0xD65F03C0;
    std::fill(emit, code.end(), Thunk::Brk0);
    return code;
}

constexpr size_t MaxProcNameLength = 256;
constexpr std::string_view BootstrapName = "nvnBootstrapLoader";
constexpr std::string_view ProcAddressName = "nvnDeviceGetProcAddress";

std::atomic<Bridge*>& InstancePointer() {
    static std::atomic<Bridge*> pointer{nullptr};
    return pointer;
}

bool RendererHostsNvn(Core::System* system) {
    return system != nullptr && system->Renderer().NvnSink() != nullptr;
}

bool StartsWith(std::string_view text, std::string_view prefix) {
    return text.substr(0, prefix.size()) == prefix;
}

bool IsHookedSymbol(std::string_view name) {
    static constexpr std::array<std::string_view, 8> exact{
        "nvnBootstrapLoader",          "nvnDeviceGetProcAddress",
        "_ZN2nv9InitCheckEv",          "_ZN2nv16FinalizeGraphicsEv",
        "_ZN2nv22DumpGraphicsMemoryInfoEv",
        "_Z24nvnNativeImageInitializeP14NVNnativeImagePK21NVNnativeImageBuilder",
        "_Z22nvnNativeImageFinalizeP14NVNnativeImage",
        "_Z35nvnTextureInitializeFromNativeImageP10NVNtextureP14NVNnativeImage",
    };
    static constexpr std::array<std::string_view, 4> prefixes{
        "_ZN2nv18InitializeGraphics",
        "_ZN2nv20SetGraphicsAllocator",
        "_ZN2nv28SetGraphicsDevtoolsAllocator",
        "_ZN2nv21GetGraphicsMemoryInfo",
    };
    return std::ranges::find(exact, name) != exact.end() ||
           std::ranges::any_of(prefixes, [&](std::string_view p) { return StartsWith(name, p); });
}

class CorePort final : public GuestPort {
public:
    CorePort(Core::System& system_, Core::ArmInterface& interface_, Core::Memory::Memory& memory_,
             Kernel::KThread* thread_)
        : system{system_}, interface{interface_}, memory{memory_}, thread{thread_} {}

    void GetContext(Kernel::Svc::ThreadContext& ctx) const override {
        interface.GetContext(ctx);
    }
    void SetContext(const Kernel::Svc::ThreadContext& ctx) override {
        Core::ArmInterface* target = interface_of_current_core();
        (target != nullptr ? *target : interface).SetContext(ctx);
        thread->GetContext() = ctx;
    }
    bool ReadBlock(u64 address, void* destination, size_t size) override {
        return memory.ReadBlock(address, destination, size);
    }
    bool WriteBlock(u64 address, const void* source, size_t size) override {
        return memory.WriteBlock(address, source, size);
    }
    std::string ReadCString(u64 address, size_t max_length) override {
        return memory.ReadCString(address, max_length);
    }

private:
    Core::ArmInterface* interface_of_current_core() const {
        return thread->GetOwnerProcess()->GetArmInterface(system.Kernel().CurrentPhysicalCoreIndex());
    }

    Core::System& system;
    Core::ArmInterface& interface;
    Core::Memory::Memory& memory;
    Kernel::KThread* thread;
};

bool WriteFileAtomically(const std::filesystem::path& path, const std::string& text) {
    std::error_code ec;
    std::filesystem::create_directories(path.parent_path(), ec);
    auto temporary = path;
    temporary += ".tmp";
    {
        std::ofstream out{temporary, std::ios::binary | std::ios::trunc};
        if (!out) {
            return false;
        }
        out.write(text.data(), static_cast<std::streamsize>(text.size()));
        out.close();
        if (!out) {
            std::filesystem::remove(temporary, ec);
            return false;
        }
    }
    std::filesystem::rename(temporary, path, ec);
    if (ec) {
        std::filesystem::remove(temporary, ec);
        std::ofstream out{path, std::ios::binary | std::ios::trunc};
        out.write(text.data(), static_cast<std::streamsize>(text.size()));
        out.close();
        return static_cast<bool>(out);
    }
    return true;
}

bool IsIdentifierChar(u8 c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_';
}

bool IsIdentifier(std::string_view text) {
    return !text.empty() &&
           std::ranges::all_of(text, [](char c) { return IsIdentifierChar(static_cast<u8>(c)); });
}

std::string_view CStringAt(std::span<const u8> image, size_t offset) {
    if (offset >= image.size()) {
        return {};
    }
    const auto* begin = reinterpret_cast<const char*>(image.data()) + offset;
    const size_t limit = image.size() - offset;
    const size_t length = std::string_view{begin, limit}.find('\0');
    return length == std::string_view::npos ? std::string_view{} : std::string_view{begin, length};
}

u32 U32At(std::span<const u8> image, size_t offset) {
    u32 value{};
    std::memcpy(&value, image.data() + offset, sizeof(value));
    return value;
}

std::pair<size_t, size_t> DynstrRange(std::span<const u8> image) {
    DynsymLayout layout;
    if (!ProbeDynsym(image, layout) || layout.entry_size < sizeof(u32) ||
        layout.strtab <= layout.symtab || layout.strtab >= image.size()) {
        return {0, 0};
    }
    size_t end = layout.strtab;
    for (u64 entry = layout.symtab; entry + layout.entry_size <= layout.strtab;
         entry += layout.entry_size) {
        const size_t name = layout.strtab + U32At(image, entry);
        const std::string_view text = CStringAt(image, name);
        end = std::max(end, name + text.size() + 1);
    }
    return {layout.strtab, std::min(end, image.size())};
}

}

std::optional<StandaloneBootstrap> FindStandaloneBootstrap(std::span<const u8> image,
                                                           u32 text_offset, u32 text_size) {
    constexpr u32 BranchOpcode = 0x1400'0000;
    constexpr u32 BranchRange = 1u << 27;
    if (image.size() + Thunk::CodeBytes >= BranchRange || text_size < sizeof(u32) ||
        u64{text_offset} + text_size > image.size()) {
        return std::nullopt;
    }
    const auto in_text = [=](s64 offset) {
        return offset >= text_offset && offset % sizeof(u32) == 0 &&
               offset <= s64{text_offset} + text_size - static_cast<s64>(sizeof(u32));
    };
    const auto hits = FindDynsymHits(image, [](std::string_view name) {
        return name == BootstrapName;
    });
    if (hits.empty() || hits.front().size != sizeof(u32) ||
        hits.front().value >= image.size() || !in_text(static_cast<s64>(hits.front().value))) {
        return std::nullopt;
    }
    const u32 entry = static_cast<u32>(hits.front().value);
    const u32 branch = U32At(image, entry);
    if ((branch & 0xFC00'0000) != BranchOpcode) {
        return std::nullopt;
    }
    const s64 target = s64{entry} + s64{static_cast<s32>(branch << 6) >> 6} * 4;
    if (!in_text(target) || target == entry) {
        return std::nullopt;
    }
    return StandaloneBootstrap{entry, static_cast<u32>(target)};
}

SdkProcNames FindSdkProcNames(std::span<const u8> image) {
    constexpr std::string_view Anchor = "DeviceGetProcAddress";
    const std::string_view text{reinterpret_cast<const char*>(image.data()), image.size()};
    std::string needle{'\0'};
    needle.append(Anchor).push_back('\0');
    size_t run_first = 0;
    size_t run_count = 0;
    for (size_t pos = text.find(needle); pos != std::string_view::npos;
         pos = text.find(needle, pos + 1)) {
        const size_t start = pos + 1;
        size_t first = start;
        std::string_view lowest = Anchor;
        size_t count = 1;
        while (first >= 2 && image[first - 1] == 0) {
            size_t previous = first - 1;
            while (previous > 0 && image[previous - 1] != 0) {
                --previous;
            }
            const std::string_view name = text.substr(previous, first - 1 - previous);
            if (!IsIdentifier(name) || !(name < lowest)) {
                break;
            }
            lowest = name;
            first = previous;
            ++count;
        }
        std::string_view highest = Anchor;
        for (size_t next = start + Anchor.size() + 1;;) {
            const std::string_view name = CStringAt(image, next);
            if (!IsIdentifier(name) || !(highest < name)) {
                break;
            }
            highest = name;
            ++count;
            next += name.size() + 1;
        }
        if (count > run_count) {
            run_first = first;
            run_count = count;
        }
    }
    SdkProcNames result;
    if (run_count < 2) {
        return result;
    }
    constexpr size_t FirstNameAttempts = 4;
    const size_t words = image.size() / sizeof(u32);
    size_t first_name = run_first;
    for (size_t attempt = 0; attempt < FirstNameAttempts && result.table.empty(); ++attempt) {
        const size_t delta = CStringAt(image, first_name).size() + 1;
        for (size_t i = 0; i + 1 < words; ++i) {
            const u32 offset = U32At(image, i * 4);
            if (offset > first_name || U32At(image, (i + 1) * 4) != offset + delta) {
                continue;
            }
            const size_t base = first_name - offset;
            size_t entry = i;
            while (entry > 0 && U32At(image, entry * 4) != 0 &&
                   base + U32At(image, (entry - 1) * 4) < image.size()) {
                --entry;
            }
            if (U32At(image, entry * 4) != 0) {
                continue;
            }
            std::vector<std::string> names;
            std::string_view previous;
            for (size_t k = entry; k < words; ++k) {
                const std::string_view name = CStringAt(image, base + U32At(image, k * 4));
                if (!IsIdentifier(name) || (!names.empty() && !(previous < name))) {
                    break;
                }
                names.push_back(fmt::format("nvn{}", name));
                previous = name;
            }
            if (names.size() + attempt >= run_count) {
                result.table = std::move(names);
                break;
            }
        }
        first_name += delta;
    }
    if (result.table.empty()) {
        return result;
    }
    const auto [dynstr_begin, dynstr_end] = DynstrRange(image);
    std::set<std::string, std::less<>> extras;
    for (size_t pos = text.find("nvn"); pos != std::string_view::npos; pos = text.find("nvn", pos + 1)) {
        if ((pos != 0 && image[pos - 1] != 0) || (pos >= dynstr_begin && pos < dynstr_end) ||
            pos + 3 >= image.size() || image[pos + 3] < 'A' || image[pos + 3] > 'Z') {
            continue;
        }
        const std::string_view name = CStringAt(image, pos);
        if (IsIdentifier(name) &&
            !std::binary_search(result.table.begin(), result.table.end(), name, std::less<>{})) {
            extras.emplace(name);
        }
    }
    result.extras.assign(extras.begin(), extras.end());
    return result;
}

std::filesystem::path OutputDirectory() {
    if (const char* directory = std::getenv("EDEN_NX2_NVN_OUTPUT_DIR");
        directory != nullptr && *directory != '\0') {
        return std::filesystem::path{directory};
    }
    return Common::FS::GetEdenPath(Common::FS::EdenPath::LogDir) / "nvn";
}

std::filesystem::path Bridge::ReportDirectory() const {
    return config.output_dir.empty() ? OutputDirectory() : std::filesystem::path{config.output_dir};
}

Bridge::Bridge(Config config_, std::span<const std::string_view> function_names)
    : config{std::move(config_)}, count_calls{config.CountCalls()},
      direct_calls{config.direct_calls},
      slots{std::make_unique<Slot[]>(Thunk::SlotCount)}, backend_probe{&RendererHostsNvn} {
    SetFunctionNames(function_names);
}

Bridge::~Bridge() {
    Stop();
}

Bridge& Bridge::Instance() {
    static Bridge instance{ConfigFromEnvironment(), FunctionNames()};
    InstancePointer().store(&instance, std::memory_order_release);
    return instance;
}

bool HleRunning() {
    const Bridge* const bridge = InstancePointer().load(std::memory_order_acquire);
    return bridge != nullptr && bridge->IsActive() && bridge->IsHleActive();
}

bool HleRenderEntryReady() {
    const Bridge* const bridge = InstancePointer().load(std::memory_order_acquire);
    return bridge != nullptr && bridge->IsRenderEntryReady();
}

void Bridge::SetBackendProbe(BackendProbe probe) {
    backend_probe = probe;
}

bool Bridge::ResolveHle(Core::System* system) {
    u8 state = hle_state.load(std::memory_order_acquire);
    if (state == 0) {
        const bool available = backend_probe != nullptr && backend_probe(system);
        if (available) {
            state = 1;
            LOG_INFO(Core, "[nvn] HLE active");
        } else {
            state = 2;
            hle_active.store(false, std::memory_order_release);
            LOG_WARNING(Core, "[nvn] graphics path: emulated GPU (the renderer has no NVN replay: "
                              "it is not the Vulkan one, or its context was not created, see "
                              "above)");
        }
        hle_state.store(state, std::memory_order_release);
    }
    return state == 1;
}

void Bridge::SetFunctionNames(std::span<const std::string_view> function_names) {
    names = function_names.first(std::min(function_names.size(), MaxFunctions));
    name_ids.clear();
    for (u32 id = 0; id < names.size(); ++id) {
        name_ids.emplace(std::string{names[id]}, id);
    }
}

Bridge::ScalarLocks Bridge::LockScalarCores() {
    ScalarLocks locks;
    for (size_t i = 0; i < locks.size(); ++i) {
        locks[i] = std::unique_lock{scalar_cores[i].mutex};
    }
    return locks;
}

void Bridge::RegisterHle(u32 function_id, HleFn fn, ScalarFn scalar,
                         std::span<const u32> guest_code) {
    if (function_id >= MaxFunctions) {
        LOG_ERROR(Core, "[nvn] RegisterHle: function id {} out of range", function_id);
        return;
    }
    const auto locks = LockScalarCores();
    hle_bodies[function_id] = fn;
    scalar_bodies[function_id] = scalar;
    direct_bodies[function_id] = direct_calls && fn && IsDirectCall(FunctionName(function_id));
    if (!guest_code.empty() && guest_code.size_bytes() % Thunk::SlotBytes == 0 &&
        guest_code.size_bytes() <= Thunk::CodeBytes) {
        guest_bodies[function_id] = guest_code;
    } else {
        guest_bodies.erase(function_id);
    }
}

void Bridge::MarkFastSlot(u32 slot, u32 function_id) {
    slots[slot].scalar_candidate.store(scalar_bodies[function_id] != nullptr,
                                       std::memory_order_release);
    slots[slot].direct_candidate.store(direct_bodies[function_id], std::memory_order_release);
}

void Bridge::RegisterNvHook(std::string_view mangled_name, HleFn fn) {
    nv_hooks[std::string{mangled_name}] = fn;
}

void Bridge::RegisterNvObserver(std::string_view mangled_name, HleFn fn) {
    nv_observers[std::string{mangled_name}] = fn;
}

std::optional<u32> Bridge::FunctionId(std::string_view name) const {
    const auto it = name_ids.find(name);
    if (it == name_ids.end()) {
        return std::nullopt;
    }
    return it->second;
}

std::string_view Bridge::FunctionName(u32 function_id) const {
    return function_id < names.size() ? names[function_id] : std::string_view{};
}

s32 Bridge::AllocateSlot(u32 count) {
    std::scoped_lock lock{alloc_mutex};
    const u32 index = next_slot.load(std::memory_order_relaxed);
    if (index >= Thunk::ReturnSlot || count > Thunk::ReturnSlot - index) {
        return -1;
    }
    next_slot.store(index + count, std::memory_order_release);
    return static_cast<s32>(index);
}

void Bridge::Publish(u32 slot, SlotKind kind, std::string name, u32 function_id, u8 name_arg,
                     HleFn hle, bool observer) {
    Slot& entry = slots[slot];
    entry.observer = observer;
    entry.name = std::move(name);
    entry.function_id = function_id;
    entry.name_arg = name_arg;
    entry.hle = hle;
    entry.kind.store(static_cast<u8>(kind), std::memory_order_release);
}

size_t Bridge::PrepareSdk(const SdkImage& sdk) {
    const bool hle = config.hle;
    Stop();
    active.store(false, std::memory_order_release);
    shut_down.store(false, std::memory_order_release);
    for (u32 i = 0; i < Thunk::SlotCount; ++i) {
        slots[i].calls.store(0, std::memory_order_relaxed);
        slots[i].scalar_candidate.store(false, std::memory_order_relaxed);
        slots[i].direct_candidate.store(false, std::memory_order_relaxed);
        slots[i].kind.store(static_cast<u8>(SlotKind::Free), std::memory_order_relaxed);
        slots[i].code = Thunk::SlotWords(i);
        slots[i].span = 1;
        slots[i].name.clear();
        slots[i].function_id = ~0u;
        slots[i].hle = nullptr;
    }
    next_slot.store(0, std::memory_order_relaxed);
    count_thunks.clear();
    hle_slots.assign(names.size(), -1);
    binding_queues = false;
    shadow_frames.clear();
    for (auto& counter : unimplemented_calls) {
        counter.store(0, std::memory_order_relaxed);
    }
    for (auto& logged : unimplemented_logged) {
        logged.store(false, std::memory_order_relaxed);
    }
    census_written = false;
    missing_frame_logged.store(false, std::memory_order_relaxed);
    hle_active.store(hle, std::memory_order_relaxed);
    hle_state.store(0, std::memory_order_relaxed);
    build_id = std::string{sdk.build_id};

    std::shared_ptr<const SdkDeviceInfo> device_info;
    if (hle) {
        if (auto info = SdkDeviceInfo::Read(sdk.image, sdk.standalone.has_value())) {
            LOG_INFO(Core, "[nvn] sdk device info: API {}.{}, GPU code {}.{}, {} constant items from "
                           "the switch at sdk+{:#x}",
                     info->Get(0).value_or(-1), info->Get(1).value_or(-1), info->Get(0x2E).value_or(-1),
                     info->Get(0x30).value_or(-1), info->ConstantCount(), info->SwitchAddress());
            device_info = std::make_shared<const SdkDeviceInfo>(std::move(*info));
        } else {
            LOG_WARNING(Core, "[nvn] the sdk's nvnDeviceGetInteger switch was not recognised: device "
                              "info answers from the built-in table");
        }
    }
    Hle::Runtime::Instance().device.SetSdkInfo(std::move(device_info));

    const auto region = sdk.image.subspan(sdk.region_offset, Thunk::RegionBytes);
    std::ranges::fill(region, u8{0});
    Thunk::WriteSlotCode(region);
    Publish(Thunk::ReturnSlot, SlotKind::Return, "<return>", ~0u, 0, nullptr);

    LOG_INFO(Core, "[nvn] sdk build id {} load base {:#x} thunk region sdk+{:#x}", build_id,
             sdk.load_base, sdk.region_offset);

    bool plain_texture_handle = false;
    {
        SdkProcNames procs = FindSdkProcNames(sdk.image.first(sdk.region_offset));
        sdk_table_size = static_cast<u32>(procs.table.size());
        sdk_procs.clear();
        sdk_procs.insert(procs.table.begin(), procs.table.end());
        sdk_procs.insert(procs.extras.begin(), procs.extras.end());
        std::scoped_lock lock{proc_log_mutex};
        proc_logged.clear();
        if (sdk_table_size == 0) {
            LOG_WARNING(Core, "[nvn] sdk GetProcAddress table not found: proc lookups answer from "
                              "the HLE function table");
        } else {
            LOG_INFO(Core, "[nvn] sdk GetProcAddress table: {} names, {} extension names",
                     sdk_table_size, procs.extras.size());
        }
        const std::span<const u8> code = sdk.image.first(sdk.region_offset);
        const std::vector<u64> impl_tables =
            hle ? FindSdkImplTables(code, procs.table) : std::vector<u64>{};
        if (hle) {
            LOG_INFO(Core, "[nvn] sdk implementation table: {}",
                     impl_tables.size() == 1 ? fmt::format("sdk+{:#x}", impl_tables[0])
                                             : fmt::format("{} candidates", impl_tables.size()));
        }
        DlssLayout dlss = NewestDlssLayout();
        if (hle) {
            if (const std::optional<SdkDlssSizes> sizes =
                    ReadSdkDlssSizes(code, procs.table, impl_tables)) {
                dlss = DlssLayoutFor(*sizes);
                LOG_INFO(Core,
                         "[nvn] sdk DLSS objects: builder {:#x}, network {:#x} ({}), parameters "
                         "{:#x} bytes (SetDefaults sdk+{:#x}, Initialize sdk+{:#x}, parameters "
                         "SetDefaults sdk+{:#x})",
                         sizes->builder, sizes->network,
                         dlss.network != nullptr ? dlss.network->sdk : "no known layout",
                         sizes->parameters, sizes->builder_set_defaults,
                         sizes->network_initialize, sizes->parameters_set_defaults);
                if (dlss.network == nullptr) {
                    LOG_WARNING(Core, "[nvn] the sdk's DLSS network ({:#x} bytes) is of no known "
                                      "layout: nvnDlssNetworkInitialize refuses every network",
                                sizes->network);
                }
            } else if (sdk_procs.contains("nvnDlssNetworkInitialize")) {
                LOG_WARNING(Core, "[nvn] the sdk's DLSS functions were not recognised: the DLSS "
                                  "objects use the {} layout",
                            dlss.network->sdk);
            }
        }
        Hle::Runtime::Instance().device.SetDlssLayout(dlss);
        const auto pool_getter =
            SdkImplOffset(code, procs.table, impl_tables, "nvnBufferGetMemoryPool");
        const u32 pool_offset = pool_getter ? SdkBufferPoolOffset(code, *pool_getter) : 0;
        Hle::Runtime::Instance().device.buffer_pool_offset.store(pool_offset,
                                                                 std::memory_order_relaxed);
        LOG_INFO(Core, "[nvn] SDK buffer pool field offset {:#x} (zero if unknown)", pool_offset);
        bool texture_zero_null = false;
        if (const std::optional<u64> texture_handle =
                SdkImplOffset(code, procs.table, impl_tables, "nvnDeviceGetTextureHandle")) {
            texture_zero_null = SdkTextureHandleNullForTextureZero(code, *texture_handle);
            plain_texture_handle = !texture_zero_null;
            LOG_INFO(Core, "[nvn] sdk nvnDeviceGetTextureHandle sdk+{:#x}: texture id 0 gives {}",
                     *texture_handle,
                     texture_zero_null ? "the null handle" : "id | sampler << 20 like any id");
        }
        Hle::Runtime::Instance().device.texture_zero_null_handle.store(texture_zero_null,
                                                                       std::memory_order_relaxed);
    }
    Hle::Runtime::Instance().device.sdk_proc_names.store(sdk_table_size, std::memory_order_relaxed);

    std::map<std::string, u64, std::less<>> rewrites;
    for (const DynsymHit& hit : FindDynsymHits(sdk.image, IsHookedSymbol)) {
        if (sdk.standalone && hit.name != BootstrapName) {
            continue;
        }
        const s32 slot = AllocateSlot();
        if (slot < 0) {
            LOG_ERROR(Core, "[nvn] out of thunk slots while hooking {}", hit.name);
            break;
        }
        const u32 index = static_cast<u32>(slot);
        const u64 original = sdk.load_base + (sdk.standalone ? sdk.standalone->target : hit.value);
        std::memcpy(region.data() + Thunk::TableEntryOffset(index), &original, sizeof(original));

        SlotKind kind = SlotKind::Count;
        u8 name_arg = 0;
        HleFn hle_body = nullptr;
        bool observer = false;
        if (hit.name == BootstrapName) {
            kind = hle ? SlotKind::HleBootstrap : SlotKind::WrapProc;
            name_arg = 0;
        } else if (hit.name == ProcAddressName) {
            kind = hle ? SlotKind::HleProcAddress : SlotKind::WrapProc;
            name_arg = 1;
        } else if (StartsWith(hit.name, "_ZN2nv18InitializeGraphics")) {
            kind = SlotKind::CountLog;
        }
        if (hle) {
            if (const auto it = nv_hooks.find(hit.name); it != nv_hooks.end()) {
                hle_body = it->second;
            } else if (const auto observed = nv_observers.find(hit.name);
                       observed != nv_observers.end()) {
                hle_body = observed->second;
                observer = true;
            }
        }
        Publish(index, kind, hit.name, ~0u, name_arg, hle_body, observer);
        const u32 trampoline = sdk.region_offset + Thunk::SlotOffset(index);
        rewrites[hit.name] = trampoline;
        if (sdk.standalone) {
            const u32 entry = sdk.standalone->entry;
            const u32 branch = 0x1400'0000u | ((trampoline - entry) >> 2);
            std::memcpy(sdk.image.data() + entry, &branch, sizeof(branch));
        }
        LOG_INFO(Core, "[nvn] hook {} sdk+{:#x} -> slot {}", hit.name, hit.value, index);
    }
    if (hle && !count_calls) {
        for (u32 id = 0; id < hle_slots.size() && id < MaxFunctions; ++id) {
            if (!hle_bodies[id]) {
                continue;
            }
            std::span<const u32> guest_code;
            if (const auto it = guest_bodies.find(id); it != guest_bodies.end()) {
                guest_code = it->second;
            } else if (plain_texture_handle && scalar_bodies[id] &&
                       names[id] == "nvnDeviceGetTextureHandle") {
                guest_code = Thunk::TextureHandleWords;
            }
            const u32 count = guest_code.empty() ? 1 : static_cast<u32>(guest_code.size_bytes() /
                                                                       Thunk::SlotBytes);
            const auto binding = guest_code.empty() ? QueuedBinding(names[id]) : BindingSpec{};
            if (guest_code.empty() && !scalar_bodies[id] && binding.command == ScalarCommand::None) {
                continue;
            }
            HleThunkFor(id, binding.command == ScalarCommand::None ? count : BindingSlots + 1);
            if (hle_slots[id] < 0) {
                continue;
            }
            const auto index = static_cast<u32>(hle_slots[id]);
            if (binding.command != ScalarCommand::None) {
                const u32 fallback = index + BindingSlots;
                const auto entry = BindingWords(index, binding);
                slots[index].span = BindingSlots;
                slots[index].scalar_candidate.store(false, std::memory_order_release);
                slots[index].direct_candidate.store(false, std::memory_order_release);
                for (u32 i = 0; i < BindingSlots; ++i) {
                    auto& words = slots[index + i].code;
                    std::copy_n(entry.begin() + i * words.size(), words.size(), words.begin());
                }
                std::memcpy(region.data() + Thunk::SlotOffset(index), entry.data(), sizeof(entry));
                Publish(fallback, SlotKind::Hle, std::string{names[id]}, id, 0, nullptr);
                slots[fallback].code = Thunk::DirectSlotWords(fallback);
                MarkFastSlot(fallback, id);
                std::memcpy(region.data() + Thunk::SlotOffset(fallback), slots[fallback].code.data(),
                            Thunk::SlotBytes);
                binding_queues = true;
                continue;
            }
            const auto direct = Thunk::DirectSlotWords(index);
            if (guest_code.empty()) {
                guest_code = direct;
            }
            slots[index].span = count;
            for (u32 i = 0; i < count; ++i) {
                auto& words = slots[index + i].code;
                std::copy_n(guest_code.begin() + i * words.size(), words.size(), words.begin());
            }
            std::memcpy(region.data() + Thunk::SlotOffset(index), guest_code.data(),
                        guest_code.size_bytes());
        }
    }
    const size_t rewritten = RewriteSymbolValues(sdk.image, rewrites);
    const bool has_entry = rewrites.contains(BootstrapName) || rewrites.contains(ProcAddressName);
    render_entry_hooked.store(hle && has_entry && (rewritten != 0 || sdk.standalone.has_value()),
                              std::memory_order_release);
    if (rewritten == 0) {
        LOG_WARNING(Core, "[nvn] no sdk dynsym entries were hooked (build id {})", build_id);
    }
    return rewritten;
}

void Bridge::Activate(const void* owner_, u64 base, u64 title) {
    {
        const auto locks = LockScalarCores();
        owner = owner_;
        region_base = base;
        scalar_active = config.hle && !count_calls;
    }
    title_id = title;
    {
        std::scoped_lock lock{stop_mutex};
        stopped = false;
    }
    active.store(true, std::memory_order_release);
    if (config.census || config.hle) {
        const std::filesystem::path directory = ReportDirectory();
        if (!Common::FS::CreateDirs(directory)) {
            LOG_ERROR(Core, "[nvn] could not create the output directory {}", directory.string());
        }
        LOG_INFO(Core, "[nvn] output directory {}", directory.string());
        reporter = std::jthread{[this](std::stop_token token) { ReporterLoop(token); }};
    }
}

Bridge::SaveStateView Bridge::CaptureSaveState() {
    SaveStateView view;
    view.region_base = region_base;
    view.title_id = title_id;
    view.build_id = build_id;
    view.hle_state = hle_state.load(std::memory_order_acquire);
    view.binding_queues = binding_queues;
    view.sdk_table_size = sdk_table_size;
    {
        std::scoped_lock lock{frame_mutex};
        view.open_wrapped_calls = shadow_frames.size();
    }
    std::scoped_lock lock{thunk_mutex};
    view.next_slot = next_slot.load(std::memory_order_acquire);
    for (u32 index = 0; index < view.next_slot && index < Thunk::SlotCount; ++index) {
        const Slot& slot = slots[index];
        const u8 kind = slot.kind.load(std::memory_order_acquire);
        if (kind == static_cast<u8>(SlotKind::Free)) {
            continue;
        }
        view.slots.push_back({index, kind, slot.function_id, slot.span, slot.name});
    }
    return view;
}

std::string Bridge::CheckFreshSaveState(u32 saved_next_slot, std::span<const SaveSlot> saved,
                                        bool saved_binding_queues) {
    const SaveStateView now = CaptureSaveState();
    if (now.hle_state != 0) {
        return fmt::format("the HLE of this boot already ran (state {})", now.hle_state);
    }
    if (saved_next_slot > Thunk::ReturnSlot) {
        return fmt::format("the saved boot took {} thunk slots, past the {} slot limit",
                           saved_next_slot, Thunk::ReturnSlot);
    }
    if (now.next_slot > saved_next_slot) {
        return fmt::format("this boot's sdk took {} thunk slots at load, the saved boot {} in all",
                           now.next_slot, saved_next_slot);
    }
    if (now.binding_queues != saved_binding_queues) {
        return fmt::format("binding queues are {} now and were {} in the saved boot",
                           now.binding_queues ? "on" : "off", saved_binding_queues ? "on" : "off");
    }
    size_t i = 0;
    for (const SaveSlot& live : now.slots) {
        if (i < saved.size() && saved[i].index < live.index) {
            return fmt::format("thunk slot {} ({}) of the save is not handed out at load now",
                               saved[i].index, saved[i].name);
        }
        if (i == saved.size() || saved[i].index != live.index || saved[i].kind != live.kind ||
            saved[i].function_id != live.function_id || saved[i].name != live.name ||
            saved[i].span != live.span) {
            return fmt::format("thunk slot {} is {} (kind {}) at load now, {} in the save",
                               live.index, live.name, live.kind,
                               i < saved.size() ? saved[i].name : std::string{"free"});
        }
        ++i;
    }
    for (; i < saved.size(); ++i) {
        const SaveSlot& slot = saved[i];
        const auto kind = static_cast<SlotKind>(slot.kind);
        if (slot.index < now.next_slot) {
            return fmt::format("thunk slot {} ({}) of the save is free at load now", slot.index,
                               slot.name);
        }
        if (slot.index >= saved_next_slot || slot.index >= Thunk::ReturnSlot) {
            return fmt::format("thunk slot {} lies past the saved slots", slot.index);
        }
        if (kind != SlotKind::Hle && kind != SlotKind::HleProcAddress &&
            kind != SlotKind::HleBootstrap) {
            return fmt::format("thunk slot {} ({}) is of kind {}, which a load can't hand out "
                               "again",
                               slot.index, slot.name, slot.kind);
        }
        if (slot.function_id >= hle_slots.size() || FunctionName(slot.function_id) != slot.name) {
            return fmt::format("thunk slot {} names function {} ({}), which this build does not "
                               "know by that id",
                               slot.index, slot.function_id, slot.name);
        }
        if (hle_slots[slot.function_id] >= 0) {
            return fmt::format("function {} has slot {} at load now, slot {} in the save",
                               slot.name, hle_slots[slot.function_id], slot.index);
        }
    }
    return {};
}

bool Bridge::RestoreSaveState(Core::System* system, u32 saved_next_slot,
                              std::span<const SaveSlot> saved) {
    if (!ResolveHle(system)) {
        return false;
    }
    std::scoped_lock lock{thunk_mutex};
    const u32 prepared = next_slot.load(std::memory_order_acquire);
    for (const SaveSlot& slot : saved) {
        if (slot.index < prepared) {
            continue;
        }
        const auto kind = static_cast<SlotKind>(slot.kind);
        Publish(slot.index, kind, slot.name, slot.function_id,
                kind == SlotKind::HleProcAddress ? u8{1} : u8{0}, nullptr);
        if (kind == SlotKind::Hle && slot.function_id < MaxFunctions) {
            const std::shared_lock scalar_lock{scalar_cores.front().mutex};
            MarkFastSlot(slot.index, slot.function_id);
        }
        hle_slots[slot.function_id] = static_cast<s32>(slot.index);
    }
    {
        std::scoped_lock alloc{alloc_mutex};
        next_slot.store(saved_next_slot, std::memory_order_release);
    }
    return true;
}

bool Bridge::Handle(Core::System& system, Kernel::KThread* thread, Core::ArmInterface& cpu,
                    u32 svc) {
    if (svc < Thunk::SvcBase || svc >= Thunk::SvcBase + Thunk::SlotCount) {
        return false;
    }
    Bridge* bridge = InstancePointer().load(std::memory_order_acquire);
    if (bridge == nullptr) {
        return false;
    }
    if (!bridge->IsActive()) {
        if (!bridge->shut_down.load(std::memory_order_acquire)) {
            return false;
        }
        Kernel::Svc::ThreadContext ctx{};
        cpu.GetContext(ctx);
        ctx.r[0] = 0;
        ctx.v[0] = {0, 0};
        ctx.pc = ctx.lr;
        cpu.SetContext(ctx);
        thread->GetContext() = ctx;
        return true;
    }
    auto* process = thread->GetOwnerProcess();
    CorePort port{system, cpu, process->GetMemory(), thread};
    return bridge->Dispatch(&system, port, process, svc);
}

bool Bridge::CanRunScalar(Core::System& system, Core::ArmInterface& cpu, Kernel::KThread* thread,
                          Kernel::KProcess* process, u32 core) {
    if (Core::Det::ModeActive()) {
        return false;
    }
    auto& kernel = system.Kernel();
    return thread && process && !system.DebuggerEnabled() && core < Hardware::NUM_CPU_CORES &&
           kernel.GetCurrentHostThreadID() == core && !kernel.PhysicalCore(core).IsInterrupted() &&
           Kernel::GetCurrentThreadPointer(kernel) == thread && !thread->HasDpc() &&
           thread->GetStepState() == Kernel::StepState::NotStepping &&
           thread->GetOwnerProcess() == process && process == system.ApplicationProcess() &&
           process->GetArmInterface(core) == &cpu;
}

Bridge* Bridge::ScalarCandidate(u32 svc) {
    if (svc < Thunk::SvcBase || svc >= Thunk::SvcBase + Thunk::SlotCount) {
        return nullptr;
    }
    Bridge* const bridge = InstancePointer().load(std::memory_order_acquire);
    if (!bridge || !bridge->IsActive() || bridge->count_calls ||
        !bridge->slots[svc - Thunk::SvcBase].scalar_candidate.load(std::memory_order_acquire)) {
        return nullptr;
    }
    return bridge;
}

Bridge* Bridge::FastCandidate(u32 svc) {
    if (Bridge* const bridge = ScalarCandidate(svc)) {
        return bridge;
    }
    if (svc < Thunk::SvcBase || svc >= Thunk::SvcBase + Thunk::SlotCount) {
        return nullptr;
    }
    Bridge* const bridge = InstancePointer().load(std::memory_order_acquire);
    if (!bridge || !bridge->IsActive() || bridge->count_calls ||
        !bridge->slots[svc - Thunk::SvcBase].direct_candidate.load(std::memory_order_acquire)) {
        return nullptr;
    }
    return bridge;
}

bool Bridge::TryHandleScalar(Core::System& system, const void* process, u32 svc, u64 pc,
                             u64& x0, const std::array<u64, 4>& values) {
    auto* const recorder = Hle::Runtime::Instance().ReadyScalarRecorder(system);
    return recorder && TryDispatchScalar(process, svc, pc, *recorder, x0, values,
                                          system.Kernel().GetCurrentHostThreadID());
}

bool Bridge::TryDispatchScalar(const void* process, u32 svc, u64 pc,
                               VideoCommon::Nvn::Recorder& recorder, u64& x0,
                               const std::array<u64, 4>& values, u32 core) {
    if (core >= scalar_cores.size() || svc < Thunk::SvcBase ||
        svc >= Thunk::SvcBase + Thunk::SlotCount || hle_state.load(std::memory_order_acquire) != 1) {
        return false;
    }
    if (!slots[svc - Thunk::SvcBase].scalar_candidate.load(std::memory_order_acquire)) {
        return false;
    }
    const std::shared_lock lock{scalar_cores[core].mutex, std::try_to_lock};
    const Slot* const slot = lock.owns_lock() ? ReadyFastSlot(process, svc, pc) : nullptr;
    if (!slot) {
        return false;
    }
    const ScalarFn fn = scalar_bodies[slot->function_id];
    return fn && fn(recorder, x0, values);
}

const Bridge::Slot* Bridge::ReadyFastSlot(const void* process, u32 svc, u64 pc) const {
    if (!scalar_active || !IsActive() || process != owner) {
        return nullptr;
    }
    const u32 index = svc - Thunk::SvcBase;
    const Slot& slot = slots[index];
    if (pc != SlotAddress(index) + sizeof(u32) ||
        slot.kind.load(std::memory_order_acquire) != static_cast<u8>(SlotKind::Hle) ||
        slot.function_id >= MaxFunctions || !hle_bodies[slot.function_id]) {
        return nullptr;
    }
    return &slot;
}

bool Bridge::TryHandleDirect(Core::System& system, const void* process, u32 svc,
                             Kernel::Svc::ThreadContext& ctx) {
    return !Core::SaveState::Enabled() &&
           Hle::Runtime::Instance().ReadyScalarRecorder(system) != nullptr &&
           TryDispatchDirect(system, process, svc, ctx, system.Kernel().GetCurrentHostThreadID());
}

bool Bridge::TryDispatchDirect(Core::System& system, const void* process, u32 svc,
                               Kernel::Svc::ThreadContext& ctx, u32 core) {
    if (count_calls || core >= scalar_cores.size() || svc < Thunk::SvcBase ||
        svc >= Thunk::SvcBase + Thunk::SlotCount ||
        hle_state.load(std::memory_order_acquire) != 1 ||
        !slots[svc - Thunk::SvcBase].direct_candidate.load(std::memory_order_acquire)) {
        return false;
    }
    const std::shared_lock lock{scalar_cores[core].mutex, std::try_to_lock};
    const Slot* const slot = lock.owns_lock() ? ReadyFastSlot(process, svc, ctx.pc) : nullptr;
    if (!slot || !direct_bodies[slot->function_id]) {
        return false;
    }
    const char* const outer_call = VideoCommon::Nvn::g_current_nvn_call;
    VideoCommon::Nvn::g_current_nvn_call = slot->name.c_str();
    hle_bodies[slot->function_id](system, ctx);
    VideoCommon::Nvn::g_current_nvn_call = outer_call;
    return true;
}

void Bridge::Shutdown() {
    if (Bridge* bridge = InstancePointer().load(std::memory_order_acquire)) {
        bridge->Stop();
        bridge->shut_down.store(true, std::memory_order_release);
        bridge->active.store(false, std::memory_order_release);
        bridge->owner = nullptr;
    }
}

void Bridge::SetUnsupportedProvider(UnsupportedProvider provider) {
    std::scoped_lock lock{provider_mutex};
    unsupported_provider = std::move(provider);
}

void Bridge::CallHle(Core::System* system, GuestPort& port, Kernel::Svc::ThreadContext& ctx,
                     HleFn fn) {
    fn(*system, ctx);
    ctx.pc = ctx.lr;
    port.SetContext(ctx);
}

void Bridge::CallUnimplemented(GuestPort& port, Kernel::Svc::ThreadContext& ctx, u32 function_id) {
    unimplemented_calls[function_id].fetch_add(1, std::memory_order_relaxed);
    if (!unimplemented_logged[function_id].exchange(true, std::memory_order_relaxed)) {
        LOG_WARNING(Core, "[nvn] unimplemented {}", FunctionName(function_id));
    }
    ctx.r[0] = 0;
    ctx.r[1] = 0;
    ctx.v[0] = {0, 0};
    ctx.pc = ctx.lr;
    port.SetContext(ctx);
}

bool Bridge::BeginWrappedProc(GuestPort& port, Kernel::Svc::ThreadContext& ctx, Slot& slot,
                              u32 slot_index) {
    std::string name = port.ReadCString(ctx.r[slot.name_arg], MaxProcNameLength);
    {
        std::scoped_lock lock{frame_mutex};
        shadow_frames.push_back({ctx.tpidr, ctx.sp, ctx.lr, slot_index, std::move(name)});
    }
    ctx.lr = SlotAddress(Thunk::ReturnSlot);
    port.SetContext(ctx);
    return true;
}

bool Bridge::EndWrappedProc(GuestPort& port, Kernel::Svc::ThreadContext& ctx) {
    Frame frame;
    {
        std::scoped_lock lock{frame_mutex};
        const auto it = std::find_if(shadow_frames.rbegin(), shadow_frames.rend(), [&](const Frame& f) {
            return f.sp == ctx.sp && f.tpidr == ctx.tpidr;
        });
        if (it == shadow_frames.rend()) {
            if (!missing_frame_logged.exchange(true, std::memory_order_relaxed)) {
                LOG_CRITICAL(Core, "[nvn] return trampoline hit without a matching shadow frame");
            }
            return true;
        }
        frame = std::move(*it);
        shadow_frames.erase(std::next(it).base());
    }
    if (ctx.r[0] != 0) {
        if (const u64 thunk = CountThunkFor(port, frame.name, ctx.r[0]); thunk != 0) {
            ctx.r[0] = thunk;
        }
    }
    ctx.lr = frame.lr;
    ctx.pc = frame.lr;
    port.SetContext(ctx);
    return true;
}

u64 Bridge::CountThunkFor(GuestPort& port, const std::string& name, u64 target) {
    std::scoped_lock lock{thunk_mutex};
    const auto key = std::make_pair(target, name);
    if (const auto it = count_thunks.find(key); it != count_thunks.end()) {
        return SlotAddress(it->second);
    }
    const s32 slot = AllocateSlot();
    if (slot < 0) {
        LOG_ERROR(Core, "[nvn] out of thunk slots; {} stays uncounted", name);
        return 0;
    }
    const u32 index = static_cast<u32>(slot);
    if (!port.WriteBlock(region_base + Thunk::TableEntryOffset(index), &target, sizeof(target))) {
        LOG_ERROR(Core, "[nvn] could not write thunk table entry for {}", name);
        return 0;
    }
    SlotKind kind = SlotKind::Count;
    u8 name_arg = 0;
    if (name == ProcAddressName) {
        kind = SlotKind::WrapProc;
        name_arg = 1;
    } else if (name == BootstrapName) {
        kind = SlotKind::WrapProc;
    }
    Publish(index, kind, name, ~0u, name_arg, nullptr);
    count_thunks.emplace(key, index);
    return SlotAddress(index);
}

u64 Bridge::ResolveHleProc(const std::string& name) {
    u64 address = 0;
    std::string_view answer;
    if (sdk_table_size != 0 && !sdk_procs.contains(name)) {
        answer = "NULL (the sdk does not resolve it)";
    } else if (const auto id = FunctionId(name); !id) {
        answer = sdk_table_size != 0 ? "NULL (the sdk resolves it; the HLE has no function id for it)"
                                     : "NULL (no HLE function id)";
    } else {
        address = HleThunkFor(*id);
        answer = address == 0                ? "NULL (out of thunk slots)"
                 : hle_bodies[*id] != nullptr ? "HLE body"
                                              : "unimplemented stub (no HLE body)";
    }
    constexpr size_t MaxProcLogged = 8192;
    std::scoped_lock lock{proc_log_mutex};
    if (proc_logged.size() < MaxProcLogged && proc_logged.insert(name).second) {
        LOG_INFO(Core, "[nvn] GetProcAddress {} -> {}", name, answer);
    }
    return address;
}

u64 Bridge::HleThunkFor(u32 function_id, u32 count) {
    std::scoped_lock lock{thunk_mutex};
    if (function_id >= hle_slots.size()) {
        return 0;
    }
    if (hle_slots[function_id] < 0) {
        const s32 slot = AllocateSlot(count);
        if (slot < 0) {
            LOG_ERROR(Core, "[nvn] out of thunk slots for {}", FunctionName(function_id));
            return 0;
        }
        const std::string_view name = FunctionName(function_id);
        SlotKind kind = SlotKind::Hle;
        u8 name_arg = 0;
        if (name == ProcAddressName) {
            kind = SlotKind::HleProcAddress;
            name_arg = 1;
        } else if (name == BootstrapName) {
            kind = SlotKind::HleBootstrap;
        }
        Publish(static_cast<u32>(slot), kind, std::string{name}, function_id, name_arg, nullptr);
        if (kind == SlotKind::Hle && function_id < MaxFunctions) {
            const std::shared_lock scalar_lock{scalar_cores.front().mutex};
            MarkFastSlot(static_cast<u32>(slot), function_id);
        }
        hle_slots[function_id] = slot;
    }
    return SlotAddress(static_cast<u32>(hle_slots[function_id]));
}

bool Bridge::Dispatch(Core::System* system, GuestPort& port, const void* owner_, u32 svc) {
    if (!active.load(std::memory_order_acquire) || owner_ != owner) {
        return false;
    }
    if (svc < Thunk::SvcBase || svc >= Thunk::SvcBase + Thunk::SlotCount) {
        return false;
    }
    const u32 index = svc - Thunk::SvcBase;
    Kernel::Svc::ThreadContext ctx{};
    port.GetContext(ctx);
    if (ctx.pc - 4 != region_base + Thunk::SlotOffset(index)) {
        return false;
    }

    Slot& slot = slots[index];
    switch (static_cast<SlotKind>(slot.kind.load(std::memory_order_acquire))) {
    case SlotKind::Free:
        return false;
    case SlotKind::CountLog:
        LOG_INFO(Core, "[nvn] {}(x0={:#x}, x1={:#x})", slot.name, ctx.r[0], ctx.r[1]);
        [[fallthrough]];
    case SlotKind::Count:
        CountCall(slot);
        if (slot.hle != nullptr && hle_active.load(std::memory_order_acquire) && ResolveHle(system)) {
            if (slot.observer) {
                slot.hle(*system, ctx);
            } else {
                CallHle(system, port, ctx, slot.hle);
            }
        }
        return true;
    case SlotKind::WrapProc:
        CountCall(slot);
        return BeginWrappedProc(port, ctx, slot, index);
    case SlotKind::Return:
        return EndWrappedProc(port, ctx);
    case SlotKind::Hle: {
        CountCall(slot);
        const HleFn fn = hle_bodies[slot.function_id];
        if (fn != nullptr) {
            const char* const outer_call = VideoCommon::Nvn::g_current_nvn_call;
            VideoCommon::Nvn::g_current_nvn_call = slot.name.c_str();
            CallHle(system, port, ctx, fn);
            VideoCommon::Nvn::g_current_nvn_call = outer_call;
        } else {
            CallUnimplemented(port, ctx, slot.function_id);
        }
        return true;
    }
    case SlotKind::HleBootstrap:
    case SlotKind::HleProcAddress: {
        CountCall(slot);
        if (!ResolveHle(system)) {
            return config.census ? BeginWrappedProc(port, ctx, slot, index) : true;
        }
        ctx.r[0] = ResolveHleProc(port.ReadCString(ctx.r[slot.name_arg], MaxProcNameLength));
        ctx.pc = ctx.lr;
        port.SetContext(ctx);
        return true;
    }
    }
    return false;
}

u64 Bridge::SlotCalls(u32 slot) const {
    return slot < Thunk::SlotCount ? slots[slot].calls.load(std::memory_order_relaxed) : 0;
}

SlotKind Bridge::GetSlotKind(u32 slot) const {
    return slot < Thunk::SlotCount
               ? static_cast<SlotKind>(slots[slot].kind.load(std::memory_order_acquire))
               : SlotKind::Free;
}

std::string_view Bridge::SlotName(u32 slot) const {
    return slot < Thunk::SlotCount && GetSlotKind(slot) != SlotKind::Free
               ? std::string_view{slots[slot].name}
               : std::string_view{};
}

std::vector<Bridge::Row> Bridge::CensusRows() const {
    std::map<std::string, u64> by_name;
    const u32 count = (std::min)(next_slot.load(std::memory_order_acquire), Thunk::SlotCount);
    for (u32 i = 0; i < count; ++i) {
        const SlotKind kind = GetSlotKind(i);
        if (kind == SlotKind::Free || kind == SlotKind::Return) {
            continue;
        }
        by_name[slots[i].name] += slots[i].calls.load(std::memory_order_relaxed);
    }
    std::vector<Row> rows;
    rows.reserve(by_name.size());
    for (auto& [name, calls] : by_name) {
        rows.push_back({name, calls});
    }
    std::ranges::stable_sort(rows, [](const Row& a, const Row& b) { return a.calls > b.calls; });
    return rows;
}

std::vector<Bridge::Row> Bridge::UnimplementedRows() const {
    std::vector<Row> rows;
    for (u32 id = 0; id < names.size(); ++id) {
        const u64 calls = unimplemented_calls[id].load(std::memory_order_relaxed);
        if (calls != 0) {
            rows.push_back({std::string{names[id]}, calls});
        }
    }
    std::ranges::stable_sort(rows, [](const Row& a, const Row& b) { return a.calls > b.calls; });
    return rows;
}

std::string Bridge::FormatTsv(const std::vector<Row>& rows, u64 frames) {
    std::string text = "name\tcalls\tcalls_per_frame\n";
    for (const Row& row : rows) {
        const double per_frame =
            frames != 0 ? static_cast<double>(row.calls) / static_cast<double>(frames) : 0.0;
        text += fmt::format("{}\t{}\t{:.4f}\n", row.name, row.calls, per_frame);
    }
    return text;
}

void Bridge::LogReport(const std::vector<Row>& rows, u64 frames, bool everything) const {
    u64 total = 0;
    size_t called = 0;
    for (const Row& row : rows) {
        total += row.calls;
        called += row.calls != 0;
    }
    LOG_INFO(Core,
             "[nvn] census: obtained={} called={} total_calls={} frames={} build_id={}",
             rows.size(), called, total, frames, build_id);
    size_t shown = 0;
    for (const Row& row : rows) {
        if (row.calls == 0 || (!everything && shown >= 40)) {
            break;
        }
        ++shown;
        const double per_frame =
            frames != 0 ? static_cast<double>(row.calls) / static_cast<double>(frames) : 0.0;
        LOG_INFO(Core, "[nvn] census {} calls={} per_frame={:.3f}", row.name, row.calls,
                 per_frame);
    }
}

bool Bridge::WriteReports(u64 frames, bool final_report) {
    std::scoped_lock lock{report_mutex};
    const std::filesystem::path directory = ReportDirectory();
    bool ok = true;
    if (config.census) {
        const auto rows = CensusRows();
        LogReport(rows, frames, final_report);
        const auto path = directory / fmt::format("census-{:016X}.tsv", title_id);
        if (WriteFileAtomically(path, FormatTsv(rows, frames))) {
            if (!census_written) {
                census_written = true;
                LOG_INFO(Core, "[nvn] census written to {}", path.string());
            }
        } else {
            LOG_ERROR(Core, "[nvn] could not write {}", path.string());
            ok = false;
        }
    }
    if (hle_active.load(std::memory_order_acquire)) {
        const auto rows = UnimplementedRows();
        const auto path = directory / fmt::format("unimplemented-{:016X}.tsv", title_id);
        if (!WriteFileAtomically(path, FormatTsv(rows, frames))) {
            LOG_ERROR(Core, "[nvn] could not write {}", path.string());
            ok = false;
        }
        std::vector<UnsupportedRow> unsupported;
        {
            std::scoped_lock provider_lock{provider_mutex};
            if (unsupported_provider) {
                unsupported = unsupported_provider();
            }
        }
        if (!unsupported.empty()) {
            std::ranges::stable_sort(unsupported, [](const UnsupportedRow& a, const UnsupportedRow& b) {
                return a.count > b.count;
            });
            std::string text = "where\treason\tcount\tper_frame\n";
            for (const UnsupportedRow& row : unsupported) {
                const double per_frame =
                    frames != 0 ? static_cast<double>(row.count) / static_cast<double>(frames) : 0.0;
                text += fmt::format("{}\t{}\t{}\t{:.4f}\n", row.where, row.reason, row.count, per_frame);
            }
            const auto unsupported_path = directory / fmt::format("unsupported-{:016X}.tsv", title_id);
            if (!WriteFileAtomically(unsupported_path, text)) {
                LOG_ERROR(Core, "[nvn] could not write {}", unsupported_path.string());
                ok = false;
            }
        }
    }
    return ok;
}

void Bridge::ReporterLoop(std::stop_token token) {
    const auto interval = std::chrono::seconds{std::max(1u, config.report_interval_seconds)};
    while (!token.stop_requested()) {
        {
            std::unique_lock lock{stop_mutex};
            stop_cv.wait_for(lock, token, interval, [] { return false; });
        }
        if (token.stop_requested()) {
            break;
        }
        WriteReports(Core::g_nx2_present_count.load(std::memory_order_relaxed));
    }
}

void Bridge::Stop() {
    {
        const auto locks = LockScalarCores();
        scalar_active = false;
    }
    {
        std::scoped_lock lock{stop_mutex};
        if (stopped) {
            return;
        }
        stopped = true;
    }
    if (reporter.joinable()) {
        reporter.request_stop();
        reporter.join();
    }
    if (active.load(std::memory_order_acquire)) {
        WriteReports(Core::g_nx2_present_count.load(std::memory_order_relaxed), true);
    }
}

}
