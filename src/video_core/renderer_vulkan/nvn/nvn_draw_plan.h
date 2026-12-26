// SPDX-FileCopyrightText: Copyright 2026 Vortex727 (FUKKO)
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <utility>
#include <vector>

#include "video_core/renderer_vulkan/nvn/nvn_draw_resources.h"
#include "video_core/renderer_vulkan/nvn/nvn_impl.h"

namespace Vulkan::Nvn {

inline void AppendBufferInfo(std::vector<VkDescriptorBufferInfo>& infos, VkBuffer buffer,
                             VkDeviceSize offset, VkDeviceSize range) {
    VkDescriptorBufferInfo& info = infos.emplace_back();
    info.buffer = buffer;
    info.offset = offset;
    info.range = range;
}

struct DrawPlan {
    struct ImageUse {
        Storage* storage;
        u32 next_image{};
        VkImageLayout layout;
        bool needs_contents{false};
        bool skip{false};
        bool sample_only{false};
        bool write{false};
        bool write_only{false};
        bool will_overwrite{false};
        bool is_storage_image{false};
        bool view_format_needs_unrestricted{false};
        bool needs_upgrade_storage{false};
        bool needs_upgrade_formats{false};
        VkFormat view_format{VK_FORMAT_UNDEFINED};
        bool layout_only{false};
        bool from_bindless_prime{false};

        [[nodiscard]] bool ReadNeedsTracking() const noexcept {
            return is_storage_image || layout == VK_IMAGE_LAYOUT_GENERAL;
        }
    };
    u64 classified_revision{};
    struct RangeUse {
        static constexpr u32 NO_INFO = ~u32{0};
        Pool* pool;
        u64 offset;
        u64 size;
        u32 info_index{NO_INFO};
        bool write : 1 {};
        bool shadowable : 1 {};
        bool redirected : 1 {};
        bool creates_mirror : 1 {};
        bool direct_imported : 1 {};
        u8 shadow_index{0xFF};
    };
    struct ImageBinding {
        u32 index;
        u32 use_index;
        Texture* texture;
        ViewKey key;
        VkImageViewType dummy_type;
        bool is_image;
        bool scratch;
    };
    struct ImageDiagnostic {
        size_t binding;
        std::shared_ptr<Texture> game_texture{};
        u32 stage{};
        u32 slot{};
        u64 sampler_serial{};
        u32 texture_id{};
    };
    struct FeedbackCopy {
        std::shared_ptr<Storage> source;
        std::shared_ptr<Storage> scratch;
        std::shared_ptr<Texture> scratch_texture;
        u32 level;
        u32 levels;
        u32 layer;
        u32 layers;
        u32 retype_layers{0};
        bool retype_row{false};
    };
    struct UniformCopy {
        VkBuffer src;
        u64 src_offset;
        VkBuffer dst;
        u64 dst_offset;
        u64 size;
    };
    InFlight* flight{};
    std::vector<std::shared_ptr<Storage>> retained;
    std::vector<ImageUse> images;
    std::array<u32, 64> image_heads{};
    std::vector<RangeUse> ranges;
    size_t first_write{};
    size_t write_end{};

    [[nodiscard]] auto WriteSpan() const {
        return std::span{ranges}.subspan(first_write, write_end - first_write);
    }

    [[nodiscard]] auto WriteSpan() {
        return std::span{ranges}.subspan(first_write, write_end - first_write);
    }

    std::vector<ImageBinding> bindings;
    std::vector<ImageDiagnostic> diagnostics;
    std::vector<FeedbackCopy> feedback;
    std::vector<UniformCopy> uniform_copies;
    std::vector<std::pair<u64, u64>> gpu_written;
    VkDescriptorSet set{VK_NULL_HANDLE};
    bool graphics{true};
    bool read_only_depth{};
    bool raw_global{false};
    bool shadow_candidates{false};
    bool raw_global_writes{false};
    bool raw_stores_written_through{false};
    bool image_writes{false};
    bool buffer_writes{};
    bool mirror_ranges{};
    bool tracked_images{};
    bool flush_inline{false};
    bool images_resolved{};
    Rescale::Words rescale_words;

    void Clear() {
        flight = nullptr;
        retained.clear();
        images.clear();
        image_heads.fill(0);
        ranges.clear();
        first_write = write_end = 0;
        bindings.clear();
        diagnostics.clear();
        feedback.clear();
        uniform_copies.clear();
        gpu_written.clear();
        set = VK_NULL_HANDLE;
        read_only_depth = false;
        raw_global_writes = false;
        raw_stores_written_through = false;
        raw_global = false;
        shadow_candidates = false;
        image_writes = false;
        buffer_writes = false;
        mirror_ranges = false;
        tracked_images = false;
        flush_inline = false;
        images_resolved = false;
        rescale_words.Clear();
    }
    void BindImage(u32 index, u32 use_index, Texture* texture, const ViewKey& key,
                   VkImageViewType dummy_type, bool is_image, bool scratch) {
        ImageBinding& binding = bindings.emplace_back();
        binding.index = index;
        binding.use_index = use_index;
        binding.texture = texture;
        binding.key = key;
        binding.dummy_type = dummy_type;
        binding.is_image = is_image;
        binding.scratch = scratch;
    }
    u32 UseImage(const std::shared_ptr<Storage>& storage, VkImageLayout layout,
                  bool sample_only = false, bool write = false, bool write_only_image = false,
                  bool is_storage_img = false, VkFormat view_fmt = VK_FORMAT_UNDEFINED,
                  bool layout_only = false, bool from_bindless_prime = false) {
        image_writes |= write;
        tracked_images |= is_storage_img || layout == VK_IMAGE_LAYOUT_GENERAL;
        const auto address = reinterpret_cast<uintptr_t>(storage.get());
        u32& head = image_heads[((address >> 6) ^ (address >> 13)) & 63];
        for (u32 link = head; link != 0; link = images[link - 1].next_image) {
            const u32 i = link - 1;
            ImageUse& use = images[i];
            if (use.storage == storage.get()) {
                if (use.layout != layout) {
                    images_resolved = false;
                    use.layout = VK_IMAGE_LAYOUT_GENERAL;
                    tracked_images = true;
                }
                use.sample_only = use.sample_only && sample_only;
                use.write |= write;
                use.write_only = use.write_only && write_only_image;
                use.is_storage_image |= is_storage_img;
                use.layout_only &= layout_only;
                use.from_bindless_prime &= from_bindless_prime;
                if (view_fmt != VK_FORMAT_UNDEFINED) {
                    if (use.view_format == VK_FORMAT_UNDEFINED) {
                        use.view_format = view_fmt;
                    } else if (view_fmt != use.view_format &&
                               !storage->FormatListAllows(view_fmt)) {
                        use.view_format_needs_unrestricted = true;
                    }
                }
                return i;
            }
        }
        if (flight) {
            flight->RetainStorage(storage);
        } else {
            retained.push_back(storage);
        }
        ImageUse& use = images.emplace_back();
        use.storage = storage.get();
        use.next_image = head;
        use.layout = layout;
        use.sample_only = sample_only;
        use.write = write;
        use.write_only = write_only_image;
        use.is_storage_image = is_storage_img;
        use.view_format = view_fmt;
        use.layout_only = layout_only;
        use.from_bindless_prime = from_bindless_prime;
        head = static_cast<u32>(images.size());
        return head - 1;
    }
    void UseRange(Pool* pool, u64 offset, u64 size, bool write, u32 info_index = RangeUse::NO_INFO,
                  bool shadowable = false, bool creates_mirror = false,
                  bool direct_imported = false) {
        if (pool != nullptr) {
            if (write) {
                if (!buffer_writes) {
                    first_write = ranges.size();
                    buffer_writes = true;
                }
                write_end = ranges.size() + 1;
            }
            mirror_ranges |= !direct_imported && pool->backing == Pool::Backing::Mirror;
            RangeUse& use = ranges.emplace_back();
            use.pool = pool;
            use.offset = offset;
            use.size = size;
            use.info_index = info_index;
            use.write = write;
            use.shadowable = shadowable;
            use.creates_mirror = creates_mirror;
            use.direct_imported = direct_imported;
        }
    }
};

}
