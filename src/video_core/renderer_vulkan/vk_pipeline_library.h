// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <atomic>
#include <functional>
#include <memory>
#include <mutex>
#include <span>
#include <unordered_map>
#include <vector>

#include "common/common_types.h"
#include "common/thread_worker.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan {

class Device;

[[nodiscard]] VkGraphicsPipelineCreateInfo MakeLibraryPartCreateInfo(
    const VkGraphicsPipelineCreateInfo& ci,
    const VkGraphicsPipelineLibraryCreateInfoEXT& library_info,
    std::span<const VkPipelineShaderStageCreateInfo> stages);

void CompileLibraryParts(Common::ThreadWorker& workers, std::span<const size_t> missing,
                         std::function<void(size_t)> compile);

class GraphicsPipelineLibraryCache {
public:
    explicit GraphicsPipelineLibraryCache(const Device& device);
    ~GraphicsPipelineLibraryCache();

    GraphicsPipelineLibraryCache(const GraphicsPipelineLibraryCache&) = delete;
    GraphicsPipelineLibraryCache& operator=(const GraphicsPipelineLibraryCache&) = delete;

    [[nodiscard]] vk::Pipeline Link(const VkGraphicsPipelineCreateInfo& ci,
                                    VkPipelineCache pipeline_cache,
                                    const std::shared_ptr<const void>& shaders,
                                    bool cached_parts_only,
                                    Common::ThreadWorker* part_workers = nullptr,
                                    bool* all_cached = nullptr);

    [[nodiscard]] bool WarmParts(const VkGraphicsPipelineCreateInfo& ci,
                                 VkPipelineCache pipeline_cache,
                                 const std::shared_ptr<const void>& shaders);

    struct PartCounts {
        u64 ready{};
        u64 compiled{};
    };
    [[nodiscard]] std::array<PartCounts, 4> LinkedParts() const;

    struct SharedWaits {
        u64 count{};
        u64 total_ns{};
        u64 longest_ns{};
    };
    [[nodiscard]] SharedWaits WaitsForWarmParts() const;
    [[nodiscard]] SharedWaits SlowDrawParts() const;

private:
    struct Key {
        std::vector<u32> words;

        bool operator==(const Key& rhs) const noexcept {
            return words == rhs.words;
        }
    };
    struct KeyHash {
        size_t operator()(const Key& key) const noexcept;
    };
    struct Library;

    [[nodiscard]] bool PrepareParts(std::array<VkPipeline, 4>& handles,
                                    const VkGraphicsPipelineCreateInfo& ci,
                                    VkPipelineCache pipeline_cache,
                                    const std::shared_ptr<const void>& shaders,
                                    bool cached_parts_only, Common::ThreadWorker* part_workers,
                                    bool* all_cached, bool warming);

    VkPipeline GetLibrary(Key key, const VkGraphicsPipelineCreateInfo& part_ci,
                          VkPipelineCache pipeline_cache,
                          const std::shared_ptr<const void>& shaders, bool warming);

    VkPipeline FindLibrary(const Key& key);

    const Device& device;
    std::array<std::atomic<u64>, 4> parts_ready{};
    std::array<std::atomic<u64>, 4> parts_compiled{};
    struct WaitCounter {
        void Add(u64 ns);
        [[nodiscard]] SharedWaits Read() const;

        std::atomic<u64> count{};
        std::atomic<u64> total_ns{};
        std::atomic<u64> longest_ns{};
    };
    WaitCounter warm_waits;
    WaitCounter slow_draw_parts;
    std::mutex mutex;
    std::unordered_map<Key, std::shared_ptr<Library>, KeyHash> libraries;
};

}
