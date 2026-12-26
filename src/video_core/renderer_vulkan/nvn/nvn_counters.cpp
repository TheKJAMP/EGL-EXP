// SPDX-FileCopyrightText: Copyright (c) 2026 seedds (nxnative)
// SPDX-FileCopyrightText: Copyright 2026 Vortex727 (FUKKO)
// SPDX-License-Identifier: GPL-3.0-or-later AND MIT

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <string_view>

#include "common/assert.h"
#include "common/logging.h"
#include "common/settings.h"
#include "core/det_mode.h"
#include "video_core/host_shaders/nvn_counter_comp_spv.h"
#include "video_core/nvn/guest_memory.h"
#include "video_core/nvn/timestamp_mode.h"
#include "video_core/renderer_vulkan/nvn/nvn_counters.h"
#include "video_core/renderer_vulkan/nvn/nvn_debug.h"

namespace Vulkan::Nvn {
namespace {

constexpr VkPipelineStageFlags ALL_STAGES = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
constexpr VkAccessFlags ALL_ACCESS = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;

void Barrier(vk::CommandBuffer cmd, VkPipelineStageFlags src_stage, VkPipelineStageFlags dst_stage,
             VkAccessFlags src_access, VkAccessFlags dst_access) {
    const VkMemoryBarrier barrier{
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .pNext = nullptr,
        .srcAccessMask = src_access,
        .dstAccessMask = dst_access,
    };
    cmd.PipelineBarrier(src_stage, dst_stage, 0, barrier);
}

[[nodiscard]] bool ExcludesIdleGpuTime() {
    static const bool enabled = [] {
        const char* const value = std::getenv("EDEN_NX2_NVN_TS_IDLE");
        return value == nullptr || std::string_view{value} != "count";
    }();
    return enabled && !Core::Det::ModeActive() &&
           VideoCommon::Nvn::CurrentTimestampMode() == VideoCommon::Nvn::TimestampMode::Real;
}

constexpr u32 RING_BASE = CounterEngine::MAX_QUEUES * CounterEngine::ACCUMULATOR_STRIDE;
constexpr u32 AREA_BASE = RING_BASE + CounterEngine::SLOT_COUNT * CounterEngine::SLOT_SIZE;
constexpr u32 SCRATCH_SIZE = AREA_BASE + CounterEngine::RESOLVE_RING_SIZE;

constexpr u32 SLOT_COUNTER_A = 0;
constexpr u32 SLOT_COUNTER_B = 16;
constexpr u32 SLOT_PREDICATE = 32;
constexpr u32 SLOT_QUERY_RESULT = 40;

constexpr u32 MODE_FOLD = 2;
constexpr u32 MODE_RESOLVE = 3;
constexpr u32 MODE_CONDITIONS = 4;
constexpr u32 PROGRAM_WORDS = CounterEngine::RESOLVE_CHUNK_EVENTS * 2 / 32;
static_assert(CounterEngine::MAX_CONDITION_BATCH <= PROGRAM_WORDS * 32,
              "one mode bit per batched condition");

struct PushConstants {
    u32 base;
    u32 mode;
    u32 accumulator;
};

struct ResolveConstants {
    u32 base;
    u32 mode;
    u32 accumulator;
    u32 count;
    u32 out;
    std::array<u32, PROGRAM_WORDS> program;
};
static_assert(sizeof(ResolveConstants) <= 128, "push constants beyond the guaranteed minimum");

}

CounterEngine::CounterEngine(
    const Device& device_, MemoryAllocator& allocator,
    std::function<void(const std::function<void(vk::CommandBuffer)>&)> immediate_submit,
    std::function<bool(u64)> wait_completed_, bool allow_conditional_rendering,
    bool allow_in_pass_queries)
    : device{device_}, dld{device_.GetDispatchLoader()}, wait_completed{std::move(wait_completed_)},
      slot_seq(SLOT_COUNT, 0) {
    gpu_conditions = allow_conditional_rendering && device.IsExtConditionalRendering();
    const VkPhysicalDeviceProperties properties = device.GetPhysical().GetProperties();
    const VkPhysicalDeviceFeatures features = device.GetPhysical().GetFeatures();
    precise_occlusion = features.occlusionQueryPrecise != VK_FALSE;
    host_reset = device.IsHostQueryResetSupported();
    in_pass_queries = allow_in_pass_queries && host_reset;
    timestamp_period = properties.limits.timestampPeriod > 0.0f ? properties.limits.timestampPeriod
                                                                 : 1.0;
    const auto families = device.GetPhysical().GetQueueFamilyProperties();
    u32 valid_bits = 64;
    if (device.GetGraphicsFamily() < families.size()) {
        valid_bits = families[device.GetGraphicsFamily()].timestampValidBits;
    }
    timestamp_mask = valid_bits >= 64 ? ~u64{0} : (u64{1} << valid_bits) - 1;

    VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                               VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    if (gpu_conditions) {
        usage |= VK_BUFFER_USAGE_CONDITIONAL_RENDERING_BIT_EXT;
    }
    scratch = allocator.CreateBuffer(
        VkBufferCreateInfo{
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .size = SCRATCH_SIZE,
            .usage = usage,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
            .queueFamilyIndexCount = 0,
            .pQueueFamilyIndices = nullptr,
        },
        MemoryUsage::DeviceLocal);

    const vk::Device& logical = device.GetLogical();
    const VkDescriptorSetLayoutBinding binding{
        .binding = 0,
        .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .descriptorCount = 1,
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
        .pImmutableSamplers = nullptr,
    };
    set_layout = logical.CreateDescriptorSetLayout({
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .bindingCount = 1,
        .pBindings = &binding,
    });
    const VkPushConstantRange push_range{
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
        .offset = 0,
        .size = sizeof(ResolveConstants),
    };
    pipeline_layout = logical.CreatePipelineLayout({
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .setLayoutCount = 1,
        .pSetLayouts = set_layout.address(),
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &push_range,
    });
    const VkDescriptorPoolSize pool_size{
        .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .descriptorCount = 1,
    };
    descriptor_pool = logical.CreateDescriptorPool({
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .maxSets = 1,
        .poolSizeCount = 1,
        .pPoolSizes = &pool_size,
    });
    descriptor_sets = descriptor_pool.Allocate({
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .pNext = nullptr,
        .descriptorPool = *descriptor_pool,
        .descriptorSetCount = 1,
        .pSetLayouts = set_layout.address(),
    });
    const VkDescriptorBufferInfo buffer_info{
        .buffer = *scratch,
        .offset = 0,
        .range = VK_WHOLE_SIZE,
    };
    const VkWriteDescriptorSet write{
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .pNext = nullptr,
        .dstSet = descriptor_sets[0],
        .dstBinding = 0,
        .dstArrayElement = 0,
        .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .pImageInfo = nullptr,
        .pBufferInfo = &buffer_info,
        .pTexelBufferView = nullptr,
    };
    logical.UpdateDescriptorSets(write, {});

    const std::span<const u32> code = NVN_COUNTER_COMP_SPV;
    module = logical.CreateShaderModule({
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .codeSize = static_cast<u32>(code.size_bytes()),
        .pCode = code.data(),
    });
    pipeline = logical.CreateComputePipeline(
        VkComputePipelineCreateInfo{
            .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .stage{
                .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                .pNext = nullptr,
                .flags = 0,
                .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                .module = *module,
                .pName = "main",
                .pSpecializationInfo = nullptr,
            },
            .layout = *pipeline_layout,
            .basePipelineHandle = {},
            .basePipelineIndex = 0,
        },
        device.StaticPipelineCache());

    immediate_submit([this](vk::CommandBuffer cmd) {
        cmd.FillBuffer(*scratch, 0, SCRATCH_SIZE, 0);
    });
    LOG_INFO(Render_Vulkan,
             "[nvn] counters: render conditions on the {}, timestamp period {:.3f} ns, {} valid "
             "bits, precise occlusion {}, occlusion queries {}",
             gpu_conditions ? "GPU (VK_EXT_conditional_rendering)" : "CPU (flush and wait)",
             timestamp_period, valid_bits, precise_occlusion,
             in_pass_queries ? "inside render passes" : "across render passes");
}

CounterEngine::~CounterEngine() = default;

u32 CounterEngine::AllocateSlot(u64 seq) {
    return AllocateSlots(seq, 1);
}

u32 CounterEngine::AllocateSlots(u64 seq, u32 count) {
    ASSERT(count >= 1 && count <= MAX_CONDITION_BATCH);
    if (next_slot % SLOT_COUNT + count > SLOT_COUNT) {
        next_slot += SLOT_COUNT - next_slot % SLOT_COUNT;
    }
    const u32 first = static_cast<u32>(next_slot % SLOT_COUNT);
    next_slot += count;
    for (u32 index = first; index < first + count; ++index) {
        if (slot_seq[index] > slot_completed_seq && slot_seq[index] != seq) {
            WaitForSlot(index);
        }
        slot_seq[index] = seq;
    }
    return RING_BASE + first * SLOT_SIZE;
}

void CounterEngine::WaitForSlot(u32 index) {
    const auto begin = std::chrono::steady_clock::now();
    if (wait_completed(slot_seq[index])) {
        slot_completed_seq = slot_seq[index];
    } else {
        LOG_WARNING(Render_Vulkan,
                    "[nvn] counter scratch slot {} is still used by seq {} after 2 s: reusing it",
                    index, slot_seq[index]);
    }
    const auto waited = std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::steady_clock::now() - begin)
                            .count();
    stats.slot_waits.fetch_add(1, std::memory_order_relaxed);
    stats.slot_wait_ns.fetch_add(static_cast<u64>(waited), std::memory_order_relaxed);
}

u32 CounterEngine::AllocateArea(u64 seq, u32 bytes) {
    ASSERT(bytes <= RESOLVE_RING_SIZE);
    return AREA_BASE + area_ring.Allocate(seq, bytes, [this](u64 old_seq, u32 old_begin) {
               if (!wait_completed(old_seq)) {
                   LOG_WARNING(Render_Vulkan,
                               "[nvn] counter resolve area at {:#x} is still used by seq {} "
                               "after 2 s: reusing it",
                               old_begin, old_seq);
               }
           });
}

void CounterEngine::Sync(vk::CommandBuffer cmd) const {
    Barrier(cmd, ALL_STAGES, ALL_STAGES, VK_ACCESS_MEMORY_WRITE_BIT, ALL_ACCESS);
}

void CounterEngine::Dispatch(vk::CommandBuffer cmd, u32 base_word, u32 mode,
                             u32 accumulator_word) const {
    const PushConstants constants{base_word, mode, accumulator_word};
    cmd.BindPipeline(VK_PIPELINE_BIND_POINT_COMPUTE, *pipeline);
    cmd.BindDescriptorSets(VK_PIPELINE_BIND_POINT_COMPUTE, *pipeline_layout, 0, descriptor_sets[0],
                           {});
    cmd.PushConstants(*pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT, constants);
    cmd.Dispatch(1, 1, 1);
}

void CounterEngine::RecordCondition(vk::CommandBuffer cmd, VkBuffer a_buffer, u64 a_offset,
                                    VkBuffer b_buffer, u64 b_offset, u32 mode, u32 slot_offset) {
    const ConditionInput input{a_buffer, a_offset, b_buffer, b_offset, mode};
    RecordConditions(cmd, std::span{&input, 1}, slot_offset);
}

void CounterEngine::AppendConditionCopies(
    const ConditionInput& condition, u64 slot, std::vector<std::pair<VkBuffer, VkBufferCopy>>& copies) {
    static_assert(SLOT_COUNTER_B - SLOT_COUNTER_A + sizeof(u64) == REPORT_PAIR_SPAN);
    if (condition.a_buffer == condition.b_buffer &&
        condition.b_offset == condition.a_offset + (SLOT_COUNTER_B - SLOT_COUNTER_A)) {
        copies.emplace_back(condition.a_buffer, VkBufferCopy{.srcOffset = condition.a_offset,
                                                             .dstOffset = slot + SLOT_COUNTER_A,
                                                             .size = REPORT_PAIR_SPAN});
        return;
    }
    copies.emplace_back(condition.a_buffer, VkBufferCopy{.srcOffset = condition.a_offset,
                                                         .dstOffset = slot + SLOT_COUNTER_A,
                                                         .size = sizeof(u64)});
    copies.emplace_back(condition.b_buffer, VkBufferCopy{.srcOffset = condition.b_offset,
                                                         .dstOffset = slot + SLOT_COUNTER_B,
                                                         .size = sizeof(u64)});
}

void CounterEngine::RecordConditions(vk::CommandBuffer cmd,
                                     std::span<const ConditionInput> conditions, u32 first_slot) {
    if (conditions.empty()) {
        return;
    }
    ASSERT(conditions.size() <= MAX_CONDITION_BATCH);
    Barrier(cmd, ALL_STAGES, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_MEMORY_WRITE_BIT,
            VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
    condition_copies.clear();
    for (size_t i = 0; i < conditions.size(); ++i) {
        AppendConditionCopies(conditions[i], first_slot + i * SLOT_SIZE,
                              condition_copies);
    }
    std::ranges::stable_sort(condition_copies, {}, [](const auto& copy) { return copy.first; });
    for (size_t i = 0; i < condition_copies.size();) {
        const VkBuffer source = condition_copies[i].first;
        condition_regions.clear();
        for (; i < condition_copies.size() && condition_copies[i].first == source; ++i) {
            condition_regions.push_back(condition_copies[i].second);
        }
        cmd.CopyBuffer(source, *scratch,
                       vk::Span<VkBufferCopy>(condition_regions.data(), condition_regions.size()));
    }
    Barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    ResolveConstants constants{};
    constants.base = first_slot / 4;
    constants.mode = MODE_CONDITIONS;
    constants.count = static_cast<u32>(conditions.size());
    for (size_t i = 0; i < conditions.size(); ++i) {
        if (conditions[i].mode == ConditionMode::RenderIfNotEqual) {
            constants.program[i / 32] |= 1u << (i % 32);
        }
    }
    cmd.BindPipeline(VK_PIPELINE_BIND_POINT_COMPUTE, *pipeline);
    cmd.BindDescriptorSets(VK_PIPELINE_BIND_POINT_COMPUTE, *pipeline_layout, 0, descriptor_sets[0],
                           {});
    cmd.PushConstants(*pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT, constants);
    cmd.Dispatch(1, 1, 1);
    Barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_PIPELINE_STAGE_CONDITIONAL_RENDERING_BIT_EXT, VK_ACCESS_SHADER_WRITE_BIT,
            VK_ACCESS_CONDITIONAL_RENDERING_READ_BIT_EXT);
    stats.conditions_gpu.fetch_add(conditions.size(), std::memory_order_relaxed);
    stats.condition_batches.fetch_add(1, std::memory_order_relaxed);
}

void CounterEngine::BeginConditional(vk::CommandBuffer cmd, u32 slot_offset) const {
    const VkConditionalRenderingBeginInfoEXT info{
        .sType = VK_STRUCTURE_TYPE_CONDITIONAL_RENDERING_BEGIN_INFO_EXT,
        .pNext = nullptr,
        .buffer = *scratch,
        .offset = slot_offset + SLOT_PREDICATE,
        .flags = 0,
    };
    cmd.BeginConditionalRenderingEXT(info);
}

void CounterEngine::EndConditional(vk::CommandBuffer cmd) const {
    cmd.EndConditionalRenderingEXT();
}

QueryBlock CounterEngine::NewBlock() {
    {
        std::scoped_lock lock{block_mutex};
        if (!free_blocks.empty()) {
            QueryBlock block = std::move(free_blocks.back());
            free_blocks.pop_back();
            ResetBlock(block);
            return block;
        }
    }
    QueryBlock block;
    const vk::Device& logical = device.GetLogical();
    block.occlusion = logical.CreateQueryPool({
        .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .queryType = VK_QUERY_TYPE_OCCLUSION,
        .queryCount = BLOCK_QUERIES,
        .pipelineStatistics = 0,
    });
    block.timestamp = logical.CreateQueryPool({
        .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .queryType = VK_QUERY_TYPE_TIMESTAMP,
        .queryCount = BLOCK_QUERIES,
        .pipelineStatistics = 0,
    });
    ResetBlock(block);
    return block;
}

void CounterEngine::ResetBlock(QueryBlock& block) {
    if (host_reset) {
        const vk::Device& logical = device.GetLogical();
        logical.ResetQueryPool(*block.occlusion, 0, BLOCK_QUERIES);
        logical.ResetQueryPool(*block.timestamp, 0, BLOCK_QUERIES);
    }
}

QueryBlock& CounterEngine::BlockWithRoom(CounterFlight& flight, bool occlusion, u32& index) {
    const auto full = [&](const QueryBlock& block) {
        return (occlusion ? block.occlusion_used : block.timestamp_used) >= BLOCK_QUERIES;
    };
    if (flight.blocks.empty() || full(flight.blocks.back())) {
        flight.blocks.push_back(NewBlock());
    }
    index = static_cast<u32>(flight.blocks.size() - 1);
    return flight.blocks.back();
}

QueryRef CounterEngine::BeginOcclusion(vk::CommandBuffer cmd, CounterFlight& flight) {
    u32 index = 0;
    QueryBlock& block = BlockWithRoom(flight, true, index);
    const u32 slot = block.occlusion_used++;
    if (!host_reset) {
        cmd.ResetQueryPool(*block.occlusion, slot, 1);
    }
    cmd.BeginQuery(*block.occlusion, slot, precise_occlusion ? VK_QUERY_CONTROL_PRECISE_BIT : 0);
    return {index, slot};
}

void CounterEngine::EndOcclusion(vk::CommandBuffer cmd, CounterFlight& flight, QueryRef query) {
    cmd.EndQuery(*flight.blocks[query.block].occlusion, query.slot);
}

void CounterEngine::FoldOcclusion(vk::CommandBuffer cmd, CounterFlight& flight, QueryRef query,
                                  u32 queue, u64 seq) {
    const VkQueryPool pool = *flight.blocks[query.block].occlusion;
    cmd.EndQuery(pool, query.slot);
    const u32 slot_offset = AllocateSlot(seq);
    Barrier(cmd, ALL_STAGES, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_MEMORY_WRITE_BIT,
            VK_ACCESS_TRANSFER_WRITE_BIT);
    cmd.CopyQueryPoolResults(pool, query.slot, 1, *scratch, slot_offset + SLOT_QUERY_RESULT,
                             sizeof(u64), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
    Barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    Dispatch(cmd, slot_offset / 4, MODE_FOLD, (queue % MAX_QUEUES) * ACCUMULATOR_STRIDE / 4);
    Barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, ALL_STAGES,
            VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT, ALL_ACCESS);
    stats.occlusion_folds.fetch_add(1, std::memory_order_relaxed);
}

void CounterEngine::ResetAccumulator(vk::CommandBuffer cmd, u32 queue) {
    Barrier(cmd, ALL_STAGES, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_MEMORY_WRITE_BIT,
            VK_ACCESS_TRANSFER_WRITE_BIT);
    cmd.FillBuffer(*scratch, (queue % MAX_QUEUES) * ACCUMULATOR_STRIDE, ACCUMULATOR_STRIDE, 0);
    Barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, ALL_STAGES, VK_ACCESS_TRANSFER_WRITE_BIT,
            ALL_ACCESS);
}

void CounterEngine::CopyAccumulator(vk::CommandBuffer cmd, u32 queue, VkBuffer dst,
                                    u64 dst_offset) {
    Barrier(cmd, ALL_STAGES, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_MEMORY_WRITE_BIT,
            VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
    const VkBufferCopy region{.srcOffset = (queue % MAX_QUEUES) * ACCUMULATOR_STRIDE,
                              .dstOffset = dst_offset,
                              .size = sizeof(u64)};
    cmd.CopyBuffer(*scratch, dst, region);
    Barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, ALL_STAGES, VK_ACCESS_TRANSFER_WRITE_BIT,
            ALL_ACCESS);
}

void CounterEngine::ResolveBatch(vk::CommandBuffer cmd, CounterFlight& flight, CounterBatch& batch,
                                 u32 queue, u64 seq, bool trailing_barrier) {
    if (batch.Empty()) {
        return;
    }
    ASSERT_MSG(batch.events.size() <= CounterBatch::MAX_EVENTS, "counter batch of {} events",
               batch.events.size());
    const u32 query_bytes = static_cast<u32>(batch.queries.size() * sizeof(u64));
    const u32 report_bytes = static_cast<u32>(batch.reports.size() * sizeof(u64));
    const u32 area = AllocateArea(seq, query_bytes + report_bytes);
    const u32 reports_area = area + query_bytes;
    const size_t query_count = batch.queries.size();
    if (query_count != 0) {
        Barrier(cmd, ALL_STAGES, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_MEMORY_WRITE_BIT,
                VK_ACCESS_TRANSFER_WRITE_BIT);
        for (size_t i = 0; i < query_count;) {
            const QueryRef first = batch.queries[i];
            u32 run = 1;
            while (i + run < query_count && batch.queries[i + run].block == first.block &&
                   batch.queries[i + run].slot == first.slot + run) {
                ++run;
            }
            cmd.CopyQueryPoolResults(*flight.blocks[first.block].occlusion, first.slot, run,
                                     *scratch, area + i * sizeof(u64), sizeof(u64),
                                     VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
            i += run;
        }
        Barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    } else {
        Barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    }
    ResolveConstants constants{};
    constants.mode = MODE_RESOLVE;
    constants.accumulator = (queue % MAX_QUEUES) * ACCUMULATOR_STRIDE / 4;
    cmd.BindPipeline(VK_PIPELINE_BIND_POINT_COMPUTE, *pipeline);
    cmd.BindDescriptorSets(VK_PIPELINE_BIND_POINT_COMPUTE, *pipeline_layout, 0, descriptor_sets[0],
                           {});
    u32 queries_before = 0;
    u32 reports_before = 0;
    for (size_t first = 0; first < batch.events.size(); first += RESOLVE_CHUNK_EVENTS) {
        const size_t count =
            (std::min)(batch.events.size() - first, static_cast<size_t>(RESOLVE_CHUNK_EVENTS));
        constants.base = (area + queries_before * static_cast<u32>(sizeof(u64))) / 4;
        constants.out = (reports_area + reports_before * static_cast<u32>(sizeof(u64))) / 4;
        constants.count = static_cast<u32>(count);
        constants.program.fill(0);
        for (size_t i = 0; i < count; ++i) {
            const CounterBatch::Event event = batch.events[first + i];
            constants.program[i / 16] |= static_cast<u32>(event) << ((i % 16) * 2);
            queries_before += event == CounterBatch::Event::Query ? 1 : 0;
            reports_before += event == CounterBatch::Event::Report ? 1 : 0;
        }
        if (first != 0) {
            Barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                    VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        }
        cmd.PushConstants(*pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT, constants);
        cmd.Dispatch(1, 1, 1);
    }
    if (!batch.reports.empty()) {
        if (query_count != 0) {
            Barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                    VK_ACCESS_SHADER_WRITE_BIT,
                    VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
        } else {
            Barrier(cmd, ALL_STAGES, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_MEMORY_WRITE_BIT,
                    VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
        }
        report_regions.clear();
        region_offsets.Clear();
        VkBuffer region_buffer = VK_NULL_HANDLE;
        const auto flush = [&] {
            if (!report_regions.empty()) {
                cmd.CopyBuffer(
                    *scratch, region_buffer,
                    vk::Span<VkBufferCopy>(report_regions.data(), report_regions.size()));
                report_regions.clear();
            }
        };
        const auto region_key = [](VkBuffer buffer, u64 offset) {
            return static_cast<u64>(std::hash<VkBuffer>{}(buffer)) * 0x9E3779B97F4A7C15ULL +
                   offset;
        };
        for (size_t r = 0; r < batch.reports.size(); ++r) {
            const CounterBatch::Report& report = batch.reports[r];
            const u64 key = region_key(report.buffer, report.offset);
            const bool overlaps = region_offsets.Contains(key) ||
                                  region_offsets.Contains(key + 4) ||
                                  (report.offset >= 4 && region_offsets.Contains(key - 4));
            if (report.buffer != region_buffer || overlaps) {
                flush();
                if (overlaps) {
                    Barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                            VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
                    region_offsets.Clear();
                }
                region_buffer = report.buffer;
            }
            report_regions.push_back(VkBufferCopy{.srcOffset = reports_area + r * sizeof(u64),
                                                  .dstOffset = report.offset,
                                                  .size = sizeof(u64)});
            region_offsets.Insert(key);
        }
        flush();
    }
    if (trailing_barrier) {
        Barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                ALL_STAGES, VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT, ALL_ACCESS);
    }
    batch.Clear();
    stats.occlusion_folds.fetch_add(1, std::memory_order_relaxed);
}

QueryRef CounterEngine::Stamp(vk::CommandBuffer cmd, CounterFlight& flight, bool top_of_pipe) {
    u32 index = 0;
    QueryBlock& block = BlockWithRoom(flight, false, index);
    const u32 slot = block.timestamp_used++;
    if (!host_reset) {
        cmd.ResetQueryPool(*block.timestamp, slot, 1);
    }
    if (timestamp_mask != 0) {
        cmd.WriteTimestamp(top_of_pipe ? VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT
                                       : VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                           *block.timestamp, slot);
    }
    return {index, slot};
}

void CounterEngine::WriteTimestamp(vk::CommandBuffer cmd, CounterFlight& flight,
                                   bool top_of_pipe, TimestampReport report) {
    report.query = Stamp(cmd, flight, top_of_pipe);
    flight.timestamps.push_back(std::move(report));
    if (!WantsGpuSpans() && timestamp_mask != 0 && ExcludesIdleGpuTime()) {
        wants_gpu_spans.store(true, std::memory_order_relaxed);
    }
}

void CounterEngine::BeginGpuSpan(vk::CommandBuffer cmd, GpuSpanFlight& flight,
                                 bool top_of_pipe) {
    const QueryRef begin = Stamp(cmd, flight.queries, top_of_pipe);
    flight.spans.push_back({.begin = begin, .end = begin});
}

void CounterEngine::EndGpuSpan(vk::CommandBuffer cmd, GpuSpanFlight& flight) {
    flight.spans.back().end = Stamp(cmd, flight.queries, false);
}

std::optional<u64> CounterEngine::ReadTicks(const CounterFlight& flight, QueryRef query) const {
    u64 ticks = 0;
    const VkResult result = device.GetLogical().GetQueryResults(
        *flight.blocks[query.block].timestamp, query.slot, 1, sizeof(ticks), &ticks, sizeof(ticks),
        VK_QUERY_RESULT_64_BIT);
    return result == VK_SUCCESS ? std::optional{ticks} : std::nullopt;
}

std::optional<u64> CounterEngine::ReadReportTicks(const CounterFlight& flight, QueryRef query) {
    if (block_ticks_index != query.block) {
        block_ticks_index.reset();
        const QueryBlock& block = flight.blocks[query.block];
        stats.timestamp_reads.fetch_add(1, std::memory_order_relaxed);
        const VkResult result = device.GetLogical().GetQueryResults(
            *block.timestamp, 0, block.timestamp_used, block.timestamp_used * sizeof(u64),
            block_ticks.data(), sizeof(u64), VK_QUERY_RESULT_64_BIT);
        if (result != VK_SUCCESS) {
            stats.timestamp_reads.fetch_add(1, std::memory_order_relaxed);
            return ReadTicks(flight, query);
        }
        block_ticks_index = query.block;
    }
    return block_ticks[query.slot];
}

s64 CounterEngine::GpuNanoseconds(u64 ticks) {
    u64 raw = ticks & timestamp_mask;
    if (timestamp_mask != ~u64{0}) {
        if (raw < last_ticks && last_ticks - raw > (timestamp_mask >> 1)) {
            ++tick_epoch;
        }
        last_ticks = raw;
        raw += tick_epoch * (timestamp_mask + 1);
    }
    return static_cast<s64>(static_cast<double>(raw) * timestamp_period);
}

void CounterEngine::ReleaseBlocks(CounterFlight& flight) {
    if (!flight.blocks.empty()) {
        std::scoped_lock lock{block_mutex};
        for (QueryBlock& block : flight.blocks) {
            block.occlusion_used = 0;
            block.timestamp_used = 0;
            free_blocks.push_back(std::move(block));
        }
    }
    flight.blocks.clear();
}

void CounterEngine::Complete(CounterFlight* reports, GpuSpanFlight* spans,
                             VideoCommon::Nvn::GuestMemory* memory,
                             VideoCommon::Nvn::FrameReportClock& report_clock) {
    if (spans) {
        for (const GpuSpan& span : spans->spans) {
            const auto begin_ticks = ReadTicks(spans->queries, span.begin);
            const auto end_ticks = ReadTicks(spans->queries, span.end);
            if (begin_ticks && end_ticks) {
                const s64 begin_ns = GpuNanoseconds(*begin_ticks);
                report_clock.NoteGpuSpan(static_cast<u64>(begin_ns),
                                         static_cast<u64>(GpuNanoseconds(*end_ticks)));
            }
        }
        spans->spans.clear();
        ReleaseBlocks(spans->queries);
    }
    if (reports) {
        CompleteReports(*reports, memory, report_clock);
    }
}

void CounterEngine::CompleteReports(CounterFlight& flight, VideoCommon::Nvn::GuestMemory* memory,
                                    VideoCommon::Nvn::FrameReportClock& report_clock) {
    const bool legacy =
        VideoCommon::Nvn::CurrentTimestampMode() == VideoCommon::Nvn::TimestampMode::Legacy;
    const bool switch2 = Settings::CurrentProgramIsSwitch2();
    const auto clock = Settings::values.gpu_clock.GetValue();
    const bool deterministic = Core::Det::ModeActive();
    block_ticks_index.reset();
    for (TimestampReport& report : flight.timestamps) {
        u64 field = 0;
        if (deterministic) {
            const u64 guest_ns = VideoCommon::Nvn::NextDeterministicReportNanoseconds();
            if (legacy) {
                field = switch2 ? guest_ns
                                : VideoCommon::Nvn::NanosecondsToGpuTicks(guest_ns) /
                                      VideoCommon::Nvn::CurrentGpuClockDivisor();
            } else {
                field = switch2 ? report_clock.Map(guest_ns, clock)
                                : VideoCommon::Nvn::GuestNanosecondsToReportField(guest_ns);
            }
        } else if (legacy) {
            field = VideoCommon::Nvn::LegacyReportField();
        } else {
            const auto ticks = ReadReportTicks(flight, report.query);
            const u64 now_ns = VideoCommon::Nvn::GuestClockNanoseconds();
            u64 guest_ns = now_ns;
            std::optional<u64> gpu_time;
            if (ticks) {
                const s64 gpu_ns = GpuNanoseconds(*ticks);
                gpu_time = static_cast<u64>(gpu_ns);
                guest_ns = static_cast<u64>(clock_map.Map(gpu_ns, static_cast<s64>(now_ns)));
            }
            field = switch2 ? report_clock.Map(guest_ns, clock, gpu_time)
                            : VideoCommon::Nvn::GuestNanosecondsToReportField(guest_ns);
        }
        if (report.host) {
            std::memcpy(report.host + sizeof(u64), &field, sizeof(field));
        } else if (memory) {
            memory->Write(report.address + sizeof(u64), &field, sizeof(field));
        }
    }
    flight.timestamps.clear();
    for (TimestampReport& report : flight.traced_samples) {
        u64 count = 0;
        if (report.host) {
            std::memcpy(&count, report.host, sizeof(count));
        } else if (memory) {
            memory->Read(report.address, &count, sizeof(count));
        }
        VideoCommon::Nvn::TraceSamplesReport(report.address, count);
    }
    flight.traced_samples.clear();
    ReleaseBlocks(flight);
}

}
