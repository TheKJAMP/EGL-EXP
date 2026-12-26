// SPDX-FileCopyrightText: Copyright 2026 Eglantine Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include "video_core/renderer_vulkan/nvn/nvn_command_stream.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <new>
#include <system_error>
#include <thread>
#include <type_traits>
#include <utility>

#include "common/assert.h"
#include "common/frame_stats.h"
#include "common/logging.h"
#include "common/progress_counter.h"
#include "common/thread.h"
#include "video_core/renderer_vulkan/nvn/nvn_debug.h"

namespace Vulkan::Nvn {

namespace {

using DispatchTable = vk::DeviceDispatch;
using Counter = Common::ProgressCounter;
constexpr size_t CHUNKS = 32;
constexpr size_t CHUNK_SIZE = 16 * 1024;
constexpr size_t MAX_DATA = CHUNK_SIZE / 2;
constexpr size_t MIN_BATCH = 4 * 1024;
constexpr size_t Align(size_t bytes) {
    return (bytes + 7) & ~size_t{7};
}

template <typename T>
constexpr bool ByValue = !std::is_pointer_v<T> || (!std::is_void_v<std::remove_pointer_t<T>> &&
                                                   !std::is_const_v<std::remove_pointer_t<T>> &&
                                                   !requires { sizeof(std::remove_pointer_t<T>); });

template <typename T>
bool HasChain(const T* data, u32 count) {
    if constexpr (requires { data->pNext; }) {
        for (u32 i = 0; i < count; ++i) {
            if (data[i].pNext) {
                return true;
            }
        }
    }
    return false;
}

template <typename T>
const T* Copy(std::byte*& dst, const T* src, size_t count) {
    static_assert(std::is_trivially_copyable_v<T> && alignof(T) <= 8);
    if (!count) {
        return nullptr;
    }
    const size_t size = sizeof(T) * count;
    auto* ptr = std::memcpy(dst, src, size);
    dst += size;
    return static_cast<const T*>(ptr);
}

struct alignas(64) Chunk {
    struct alignas(8) Header {
        void (*invoke)(const std::byte*);
        size_t stride;
    };
    alignas(8) std::byte bytes[CHUNK_SIZE];
    size_t used{};

    void Execute() const {
        for (const auto* p = bytes; p != bytes + used;) {
            const auto& header = *std::launder(reinterpret_cast<const Header*>(p));
            header.invoke(p + sizeof(Header));
            p += header.stride;
        }
    }
};

class RecordingQueue {
public:
    RecordingQueue() : worker{[this] { Run(); }} {}
    ~RecordingQueue() {
        Drain();
        published.Cancel();
        worker.join();
    }

    template <typename F>
    std::byte* Record(F call, size_t payload_size = 0) {
        static_assert(std::is_trivially_copyable_v<F> && alignof(F) <= 8);
        constexpr size_t body = Align(sizeof(F));
        constexpr size_t prefix = sizeof(Chunk::Header) + body;
        static_assert(prefix + MAX_DATA <= CHUNK_SIZE);
        ASSERT(payload_size <= MAX_DATA);
        const size_t stride = prefix + Align(payload_size);
        if (cursor + stride > CHUNK_SIZE || (cursor >= MIN_BATCH && done.Reached(tail))) {
            Publish();
        }
        std::byte* p = chunks[tail % CHUNKS].bytes + cursor;
        cursor += stride;
        new (p) Chunk::Header{[](const std::byte* data) {
                                  (*std::launder(reinterpret_cast<const F*>(data)))(data + body);
                              },
                              stride};
        new (p + sizeof(Chunk::Header)) F(call);
        return p + prefix;
    }

    void Drain() {
        if (!done.Reached(tail)) {
            const Common::FrameStats::Scope wait{Common::FrameStats::Cause::EncodeWait};
            done.WaitFor(tail);
        }
        if (cursor) {
            auto& chunk = chunks[tail % CHUNKS];
            chunk.used = std::exchange(cursor, 0);
            const Common::FrameStats::Scope execute{Common::FrameStats::Cause::EncodeInline};
            chunk.Execute();
        }
    }

    void Kick() {
        if (cursor) {
            Publish();
        }
    }

private:
    void Publish() {
        chunks[tail % CHUNKS].used = std::exchange(cursor, 0);
        published.Advance(++tail);
        if (tail >= CHUNKS && !done.Reached(tail - CHUNKS + 1)) {
            const Common::FrameStats::Scope wait{Common::FrameStats::Cause::EncodeWait};
            done.WaitFor(tail - CHUNKS + 1);
        }
    }

    void Run() {
        Common::SetCurrentThreadName("NvnEncode");
        constexpr std::chrono::microseconds spin{100};
        for (u64 n = 0; published.WaitFor(n + 1, spin) == Counter::WaitResult::Reached; ++n) {
            chunks[n % CHUNKS].Execute();
            done.Advance(n + 1);
        }
    }

    Chunk chunks[CHUNKS];
    alignas(64) Counter published;
    alignas(64) Counter done;
    alignas(64) u64 tail{};
    size_t cursor{};
    std::thread worker;
};

}

struct CommandStream::Impl {
    static inline thread_local Impl* current{};
    const DispatchTable& direct;
    DispatchTable commands;
    size_t template_bytes{};
    RecordingQueue queue;

    template <auto Field, typename... Args>
    static void VKAPI_CALL Record(Args... args) {
        const auto fn = current->direct.*Field;
        if constexpr ((ByValue<Args> && ...)) {
            current->queue.Record([=](const std::byte*) { fn(args...); });
        } else {
            current->queue.Drain();
            fn(args...);
        }
    }

    template <auto Field, typename T, typename... Args>
    static void Array(u32 count, const T* data, Args... args) {
        const auto fn = current->direct.*Field;
        if (count > MAX_DATA / sizeof(T)) {
            current->queue.Drain();
            fn(args..., count, data);
            return;
        }
        auto* dst = current->queue.Record(
            [=](const std::byte* p) { fn(args..., count, reinterpret_cast<const T*>(p)); },
            count * sizeof(T));
        Copy(dst, data, count);
    }

    template <auto Field, typename T>
    static void VKAPI_CALL SetArray(VkCommandBuffer cmd, u32 first, u32 count, const T* data) {
        Array<Field>(count, data, cmd, first);
    }

    static void VKAPI_CALL CopyBuffer(VkCommandBuffer cmd, VkBuffer src, VkBuffer dst, u32 count,
                                      const VkBufferCopy* regions) {
        constexpr u32 limit = static_cast<u32>(MAX_DATA / sizeof(VkBufferCopy));
        if (count > limit) {
            for (u32 first = 0; first < count; first += limit) {
                Array<&DispatchTable::vkCmdCopyBuffer>((std::min)(limit, count - first),
                                                       regions + first, cmd, src, dst);
            }
            return;
        }
        Array<&DispatchTable::vkCmdCopyBuffer>(count, regions, cmd, src, dst);
    }

    static void VKAPI_CALL CopyImage(VkCommandBuffer cmd, VkImage src, VkImageLayout src_layout,
                                     VkImage dst, VkImageLayout dst_layout, u32 count,
                                     const VkImageCopy* regions) {
        Array<&DispatchTable::vkCmdCopyImage>(count, regions, cmd, src, src_layout, dst,
                                              dst_layout);
    }

    static void VKAPI_CALL ResolveImage(VkCommandBuffer cmd, VkImage src, VkImageLayout src_layout,
                                        VkImage dst, VkImageLayout dst_layout, u32 count,
                                        const VkImageResolve* regions) {
        Array<&DispatchTable::vkCmdResolveImage>(count, regions, cmd, src, src_layout, dst,
                                                 dst_layout);
    }

    static void VKAPI_CALL BlitImage(VkCommandBuffer cmd, VkImage src, VkImageLayout src_layout,
                                     VkImage dst, VkImageLayout dst_layout, u32 count,
                                     const VkImageBlit* regions, VkFilter filter) {
        const auto fn = current->direct.vkCmdBlitImage;
        if (count > MAX_DATA / sizeof(VkImageBlit)) {
            current->queue.Drain();
            fn(cmd, src, src_layout, dst, dst_layout, count, regions, filter);
            return;
        }
        auto* data = current->queue.Record(
            [=](const std::byte* p) {
                fn(cmd, src, src_layout, dst, dst_layout, count,
                   reinterpret_cast<const VkImageBlit*>(p), filter);
            },
            count * sizeof(VkImageBlit));
        Copy(data, regions, count);
    }

    template <auto Field, typename Value>
    static void VKAPI_CALL ClearImage(VkCommandBuffer cmd, VkImage image, VkImageLayout layout,
                                      const Value* value, u32 count,
                                      const VkImageSubresourceRange* ranges) {
        const auto fn = current->direct.*Field;
        if (count > MAX_DATA / sizeof(VkImageSubresourceRange)) {
            current->queue.Drain();
            fn(cmd, image, layout, value, count, ranges);
            return;
        }
        auto* data = current->queue.Record(
            [=, clear = *value](const std::byte* p) {
                fn(cmd, image, layout, &clear, count,
                   reinterpret_cast<const VkImageSubresourceRange*>(p));
            },
            count * sizeof(VkImageSubresourceRange));
        Copy(data, ranges, count);
    }

    static void VKAPI_CALL CopyBufferToImage(VkCommandBuffer cmd, VkBuffer src, VkImage dst,
                                             VkImageLayout layout, u32 count,
                                             const VkBufferImageCopy* regions) {
        Array<&DispatchTable::vkCmdCopyBufferToImage>(count, regions, cmd, src, dst, layout);
    }

    static void VKAPI_CALL CopyImageToBuffer(VkCommandBuffer cmd, VkImage src, VkImageLayout layout,
                                             VkBuffer dst, u32 count,
                                             const VkBufferImageCopy* regions) {
        Array<&DispatchTable::vkCmdCopyImageToBuffer>(count, regions, cmd, src, layout, dst);
    }

    static void VKAPI_CALL SetBlendConstants(VkCommandBuffer cmd, const float* values) {
        const auto fn = current->direct.vkCmdSetBlendConstants;
        const std::array constants{values[0], values[1], values[2], values[3]};
        current->queue.Record([=](const std::byte*) { fn(cmd, constants.data()); });
    }

    static void VKAPI_CALL PushConstants(VkCommandBuffer cmd, VkPipelineLayout layout,
                                         VkShaderStageFlags stages, u32 offset, u32 size,
                                         const void* data) {
        const auto fn = current->direct.vkCmdPushConstants;
        if (size > MAX_DATA) {
            current->queue.Drain();
            fn(cmd, layout, stages, offset, size, data);
            return;
        }
        auto* dst = current->queue.Record(
            [=](const std::byte* p) { fn(cmd, layout, stages, offset, size, p); }, size);
        std::memcpy(dst, data, size);
    }

    static void VKAPI_CALL PushDescriptorTemplate(VkCommandBuffer cmd,
                                                  VkDescriptorUpdateTemplate update_template,
                                                  VkPipelineLayout layout, u32 set,
                                                  const void* data) {
        const auto fn = current->direct.vkCmdPushDescriptorSetWithTemplateKHR;
        const size_t size = std::exchange(current->template_bytes, 0);
        if (size == 0 || size > MAX_DATA) {
            current->queue.Drain();
            fn(cmd, update_template, layout, set, data);
            return;
        }
        auto* dst = current->queue.Record(
            [=](const std::byte* p) { fn(cmd, update_template, layout, set, p); }, size);
        std::memcpy(dst, data, size);
    }

    static void VKAPI_CALL BeginPass(VkCommandBuffer cmd, const VkRenderPassBeginInfo* begin,
                                     VkSubpassContents contents) {
        const auto fn = current->direct.vkCmdBeginRenderPass;
        if (begin->pNext || begin->clearValueCount > MAX_DATA / sizeof(VkClearValue)) {
            current->queue.Drain();
            fn(cmd, begin, contents);
            return;
        }
        auto copy = *begin;
        copy.pClearValues = nullptr;
        auto* dst = current->queue.Record(
            [=](const std::byte* p) {
                auto info = copy;
                if (info.clearValueCount) {
                    info.pClearValues = reinterpret_cast<const VkClearValue*>(p);
                }
                fn(cmd, &info, contents);
            },
            begin->clearValueCount * sizeof(VkClearValue));
        Copy(dst, begin->pClearValues, begin->clearValueCount);
    }

    static void VKAPI_CALL BeginCondition(VkCommandBuffer cmd,
                                          const VkConditionalRenderingBeginInfoEXT* info) {
        const auto fn = current->direct.vkCmdBeginConditionalRenderingEXT;
        if (info->pNext) {
            current->queue.Drain();
            fn(cmd, info);
            return;
        }
        current->queue.Record([=, copy = *info](const std::byte*) { fn(cmd, &copy); });
    }

    static void VKAPI_CALL BindVertex(VkCommandBuffer cmd, u32 first, u32 count,
                                      const VkBuffer* buffers, const VkDeviceSize* offsets) {
        const auto fn = current->direct.vkCmdBindVertexBuffers;
        const size_t bytes = count * (sizeof(VkBuffer) + sizeof(VkDeviceSize));
        if (bytes > MAX_DATA) {
            current->queue.Drain();
            fn(cmd, first, count, buffers, offsets);
            return;
        }
        auto* dst = current->queue.Record(
            [=](const std::byte* p) {
                fn(cmd, first, count, reinterpret_cast<const VkBuffer*>(p),
                   reinterpret_cast<const VkDeviceSize*>(p + count * sizeof(VkBuffer)));
            },
            bytes);
        Copy(dst, buffers, count);
        Copy(dst, offsets, count);
    }

    template <auto Field, typename A, typename B>
    static void VKAPI_CALL TwoArrays(VkCommandBuffer cmd, u32 count_a, const A* a, u32 count_b,
                                     const B* b) {
        static_assert(sizeof(A) % alignof(B) == 0);
        const auto fn = current->direct.*Field;
        const size_t offset = count_a * sizeof(A);
        const size_t bytes = offset + count_b * sizeof(B);
        if (bytes > MAX_DATA || HasChain(a, count_a) || HasChain(b, count_b)) {
            current->queue.Drain();
            fn(cmd, count_a, a, count_b, b);
            return;
        }
        auto* dst = current->queue.Record(
            [=](const std::byte* p) {
                fn(cmd, count_a, reinterpret_cast<const A*>(p), count_b,
                   reinterpret_cast<const B*>(p + offset));
            },
            bytes);
        Copy(dst, a, count_a);
        Copy(dst, b, count_b);
    }

    static void VKAPI_CALL Barrier(VkCommandBuffer cmd, const VkDependencyInfo* deps) {
        const auto fn = current->direct.vkCmdPipelineBarrier2;
        const size_t buffers = deps->memoryBarrierCount * sizeof(VkMemoryBarrier2);
        const size_t images =
            buffers + deps->bufferMemoryBarrierCount * sizeof(VkBufferMemoryBarrier2);
        const size_t bytes = images + deps->imageMemoryBarrierCount * sizeof(VkImageMemoryBarrier2);
        if (deps->pNext || bytes > MAX_DATA ||
            HasChain(deps->pMemoryBarriers, deps->memoryBarrierCount) ||
            HasChain(deps->pBufferMemoryBarriers, deps->bufferMemoryBarrierCount) ||
            HasChain(deps->pImageMemoryBarriers, deps->imageMemoryBarrierCount)) {
            current->queue.Drain();
            fn(cmd, deps);
            return;
        }
        auto copy = *deps;
        copy.pMemoryBarriers = nullptr;
        copy.pBufferMemoryBarriers = nullptr;
        copy.pImageMemoryBarriers = nullptr;
        auto* dst = current->queue.Record(
            [=](const std::byte* p) {
                auto info = copy;
                if (info.memoryBarrierCount) {
                    info.pMemoryBarriers = reinterpret_cast<const VkMemoryBarrier2*>(p);
                }
                if (info.bufferMemoryBarrierCount) {
                    info.pBufferMemoryBarriers =
                        reinterpret_cast<const VkBufferMemoryBarrier2*>(p + buffers);
                }
                if (info.imageMemoryBarrierCount) {
                    info.pImageMemoryBarriers =
                        reinterpret_cast<const VkImageMemoryBarrier2*>(p + images);
                }
                fn(cmd, &info);
            },
            bytes);
        Copy(dst, deps->pMemoryBarriers, deps->memoryBarrierCount);
        Copy(dst, deps->pBufferMemoryBarriers, deps->bufferMemoryBarrierCount);
        Copy(dst, deps->pImageMemoryBarriers, deps->imageMemoryBarrierCount);
    }

    static void VKAPI_CALL BindSets(VkCommandBuffer cmd, VkPipelineBindPoint bind_point,
                                    VkPipelineLayout layout, u32 first, u32 count,
                                    const VkDescriptorSet* sets, u32 num_offsets,
                                    const u32* offsets) {
        const auto fn = current->direct.vkCmdBindDescriptorSets;
        const size_t offset = count * sizeof(VkDescriptorSet);
        const size_t bytes = offset + num_offsets * sizeof(u32);
        if (bytes > MAX_DATA) {
            current->queue.Drain();
            fn(cmd, bind_point, layout, first, count, sets, num_offsets, offsets);
            return;
        }
        auto* dst = current->queue.Record(
            [=](const std::byte* p) {
                fn(cmd, bind_point, layout, first, count,
                   reinterpret_cast<const VkDescriptorSet*>(p), num_offsets,
                   num_offsets ? reinterpret_cast<const u32*>(p + offset) : nullptr);
            },
            bytes);
        Copy(dst, sets, count);
        Copy(dst, offsets, num_offsets);
    }

    template <class F>
    static bool VisitWrite(const VkWriteDescriptorSet& src, VkWriteDescriptorSet& out, F visit) {
        switch (src.descriptorType) {
        case VK_DESCRIPTOR_TYPE_SAMPLER:
        case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
        case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
        case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
        case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
            visit(out.pImageInfo, src.pImageInfo);
            return true;
        case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
        case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
            visit(out.pBufferInfo, src.pBufferInfo);
            return true;
        case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
        case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
            visit(out.pTexelBufferView, src.pTexelBufferView);
            return true;
        default:
            return false;
        }
    }

    static void VKAPI_CALL PushWrites(VkCommandBuffer cmd, VkPipelineBindPoint bind_point,
                                      VkPipelineLayout layout, u32 set, u32 count,
                                      const VkWriteDescriptorSet* writes) {
        const auto fn = current->direct.vkCmdPushDescriptorSetKHR;
        const auto direct_write = [&] {
            current->queue.Drain();
            fn(cmd, bind_point, layout, set, count, writes);
        };
        size_t bytes = count * sizeof(VkWriteDescriptorSet);
        if (bytes > MAX_DATA) {
            return direct_write();
        }
        for (u32 i = 0; i < count; ++i) {
            const auto& w = writes[i];
            VkWriteDescriptorSet unused{};
            const auto measure = [&](auto&, const auto* p) {
                bytes += w.descriptorCount * sizeof(*p);
            };
            if (w.pNext || !VisitWrite(w, unused, measure) || bytes > MAX_DATA) {
                return direct_write();
            }
        }
        auto* data = current->queue.Record(
            [=](const std::byte* p) {
                fn(cmd, bind_point, layout, set, count,
                   reinterpret_cast<const VkWriteDescriptorSet*>(p));
            },
            bytes);
        auto* out = reinterpret_cast<VkWriteDescriptorSet*>(data);
        Copy(data, writes, count);
        for (u32 i = 0; i < count; ++i) {
            out[i].pBufferInfo = nullptr;
            out[i].pImageInfo = nullptr;
            out[i].pTexelBufferView = nullptr;
            VisitWrite(writes[i], out[i], [&](auto& dst, const auto* src) {
                dst = Copy(data, src, writes[i].descriptorCount);
            });
        }
    }

    explicit Impl(const DispatchTable& dld) : direct{dld}, commands{dld} {
        const auto set = [this]<typename F>(F DispatchTable::* field, std::type_identity_t<F> fn) {
            if (direct.*field) {
                commands.*field = fn;
            }
        };
#define VK_COMMAND(name) set(&DispatchTable::name, &Record<&DispatchTable::name>);
#include "video_core/vulkan_common/vulkan_commands.inc"
#undef VK_COMMAND

#define SET_ARRAY(name) set(&DispatchTable::name, &SetArray<&DispatchTable::name>)
        SET_ARRAY(vkCmdSetColorBlendEnableEXT);
        SET_ARRAY(vkCmdSetColorBlendEquationEXT);
        SET_ARRAY(vkCmdSetColorWriteMaskEXT);
        SET_ARRAY(vkCmdSetScissor);
        SET_ARRAY(vkCmdSetViewport);
#undef SET_ARRAY
        set(&DispatchTable::vkCmdBeginConditionalRenderingEXT, BeginCondition);
        set(&DispatchTable::vkCmdBeginRenderPass, BeginPass);
        set(&DispatchTable::vkCmdBindDescriptorSets, BindSets);
        set(&DispatchTable::vkCmdBindVertexBuffers, BindVertex);
        set(&DispatchTable::vkCmdBlitImage, BlitImage);
        set(&DispatchTable::vkCmdResolveImage, ResolveImage);
        set(&DispatchTable::vkCmdClearColorImage,
            &ClearImage<&DispatchTable::vkCmdClearColorImage, VkClearColorValue>);
        set(&DispatchTable::vkCmdClearDepthStencilImage,
            &ClearImage<&DispatchTable::vkCmdClearDepthStencilImage, VkClearDepthStencilValue>);
        set(&DispatchTable::vkCmdCopyBuffer, CopyBuffer);
        set(&DispatchTable::vkCmdCopyBufferToImage, CopyBufferToImage);
        set(&DispatchTable::vkCmdCopyImage, CopyImage);
        set(&DispatchTable::vkCmdCopyImageToBuffer, CopyImageToBuffer);
        set(&DispatchTable::vkCmdPipelineBarrier2, Barrier);
        set(&DispatchTable::vkCmdPushConstants, PushConstants);
        set(&DispatchTable::vkCmdPushDescriptorSetKHR, PushWrites);
        set(&DispatchTable::vkCmdPushDescriptorSetWithTemplateKHR, PushDescriptorTemplate);
        set(&DispatchTable::vkCmdSetBlendConstants, SetBlendConstants);
        set(&DispatchTable::vkCmdClearAttachments,
            &TwoArrays<&DispatchTable::vkCmdClearAttachments>);
        set(&DispatchTable::vkCmdSetVertexInputEXT,
            &TwoArrays<&DispatchTable::vkCmdSetVertexInputEXT>);
    }
};

CommandStream::CommandStream(const vk::DeviceDispatch& direct) {
    ASSERT(!Impl::current);
    try {
        impl = std::make_unique<Impl>(direct);
        Impl::current = impl.get();
    } catch (const std::system_error& error) {
        LOG_WARNING(Render_Vulkan, "[nvn] Recording Vulkan commands inline ({})", error.what());
    } catch (const std::bad_alloc&) {
        LOG_WARNING(Render_Vulkan, "[nvn] No command stream memory, recording inline");
    }
}

CommandStream::~CommandStream() {
    Drain();
    Impl::current = nullptr;
}

const vk::DeviceDispatch& CommandStream::Dispatch(const vk::DeviceDispatch& direct) {
    auto* const stream = Impl::current;
    return stream && &stream->direct == &direct ? stream->commands : direct;
}

void CommandStream::Drain() {
    if (auto* const stream = Impl::current) {
        stream->queue.Drain();
    }
}

bool CommandStream::Active() {
    return Impl::current != nullptr;
}

void CommandStream::Defer(void (*fn)(void*, void*), void* first, void* second) {
    if (auto* const stream = Impl::current) {
        stream->queue.Record([=](const std::byte*) { fn(first, second); });
    } else {
        fn(first, second);
    }
}

void CommandStream::Kick() {
    if (auto* const stream = Impl::current) {
        stream->queue.Kick();
    }
}

bool CommandStream::QueueTemplate(const vk::DeviceDispatch& direct, VkCommandBuffer cmd,
                                  VkDescriptorUpdateTemplate update_template, VkPipelineLayout layout,
                                  std::span<const VkDescriptorBufferInfo> buffers,
                                  std::span<const VkDescriptorImageInfo> images,
                                  std::span<const VkBufferView> views) {
    auto* const stream = Impl::current;
    const size_t bytes = buffers.size_bytes() + images.size_bytes() + views.size_bytes();
    if (!stream || &stream->direct != &direct || bytes == 0 || bytes > MAX_DATA ||
        !direct.vkCmdPushDescriptorSetWithTemplateKHR) {
        return false;
    }
    const auto fn = direct.vkCmdPushDescriptorSetWithTemplateKHR;
    auto* dst = stream->queue.Record(
        [=](const std::byte* p) { fn(cmd, update_template, layout, 0, p); }, bytes);
    Copy(dst, buffers.data(), buffers.size());
    Copy(dst, images.data(), images.size());
    Copy(dst, views.data(), views.size());
    return true;
}

void CommandStream::PushTemplate(vk::CommandBuffer cmd, VkDescriptorUpdateTemplate update_template,
                                 VkPipelineLayout layout, u32 set,
                                 std::span<const std::byte> data) {
    auto* const stream = Impl::current;
    if (stream) {
        stream->template_bytes = data.size();
    }
    cmd.PushDescriptorSetWithTemplateKHR(update_template, layout, set, data.data());
    if (stream) {
        stream->template_bytes = 0;
    }
}

}
