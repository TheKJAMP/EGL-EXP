// SPDX-FileCopyrightText: Copyright 2026 Eglantine Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <cstddef>
#include <span>
#include <vector>

#include "common/common_types.h"
#include "video_core/nvn/record.h"

namespace Vulkan::Nvn {

class ConditionLookahead {
public:
    static constexpr size_t MAX_RECORDS = 4096;
    static constexpr u64 MAX_TRACKED_WRITE = 256;

    enum class Kind : u8 { Write, Condition, Stop };

    struct Step {
        size_t begin{};
        size_t end{};
        size_t record{};
        u64 address{};
        u64 size{};
        u32 condition_kind{};
        u32 mode{};
        Kind kind{Kind::Stop};
    };

    void Reset(std::span<const u64> list_) {
        list = list_;
        Restart(0);
    }

    template <typename Visitor>
    void Walk(size_t from, Visitor&& visit) {
        size_t first_record = 0;
        size_t step = Seek(from, first_record);
        const size_t limit = first_record + MAX_RECORDS;
        while (step < steps.size() || ParseStep(limit)) {
            const Step current = steps[step];
            if (current.record >= limit || current.kind == Kind::Stop || !visit(current)) {
                return;
            }
            ++step;
        }
    }

    [[nodiscard]] u64 RecordsParsed() const noexcept {
        return parsed_total;
    }

private:
    void Restart(size_t from) {
        steps.clear();
        start = from;
        next = from;
        records = 0;
        stopped = false;
    }

    [[nodiscard]] size_t Seek(size_t from, size_t& first_record) {
        if (from == start) {
            return 0;
        }
        const auto it = std::ranges::lower_bound(steps, from, {}, &Step::begin);
        if (it != steps.begin()) {
            const Step& previous = *(it - 1);
            if (from > start && previous.kind != Kind::Stop && previous.end == from) {
                first_record = previous.record + 1;
                return static_cast<size_t>(it - steps.begin());
            }
        }
        Restart(from);
        return 0;
    }

    template <typename Payload>
    [[nodiscard]] static const Payload* PayloadOf(const VideoCommon::Nvn::RecordHeader* header) {
        return header->size - sizeof(*header) >= sizeof(Payload)
                   ? reinterpret_cast<const Payload*>(header + 1)
                   : nullptr;
    }

    [[nodiscard]] bool ParseStep(size_t limit) {
        namespace VC = VideoCommon::Nvn;
        while (!stopped && next < list.size() && records < limit) {
            const auto* const header = reinterpret_cast<const VC::RecordHeader*>(&list[next]);
            if (header->size < sizeof(VC::RecordHeader) || header->size % 8 != 0 ||
                next + header->size / 8 > list.size()) {
                stopped = true;
                return false;
            }
            Step step{.begin = next, .end = next + header->size / 8, .record = records};
            const bool found = Classify(header, step);
            next = step.end;
            ++records;
            ++parsed_total;
            if (found) {
                stopped = step.kind == Kind::Stop;
                steps.push_back(step);
                return true;
            }
        }
        return false;
    }

    [[nodiscard]] static bool Classify(const VideoCommon::Nvn::RecordHeader* header, Step& step) {
        namespace VC = VideoCommon::Nvn;
        const auto write = [&](u64 address, u64 size) {
            step.kind = Kind::Write;
            step.address = address;
            step.size = size;
            return size != 0;
        };
        const auto bounded = [&](u64 address, u64 size) {
            return size <= MAX_TRACKED_WRITE ? write(address, size) : true;
        };
        switch (static_cast<VC::Op>(header->op)) {
        case VC::Op::End:
        case VC::Op::WaitSync:
        case VC::Op::WaitEvent:
            return true;
        case VC::Op::ReportCounter:
            if (const auto* p = PayloadOf<VC::ReportCounterPayload>(header)) {
                return write(p->address, 2 * sizeof(u64));
            }
            return false;
        case VC::Op::ReportValue:
            if (const auto* p = PayloadOf<VC::ReportValuePayload>(header)) {
                return write(p->address, sizeof(u32));
            }
            return false;
        case VC::Op::UpdateUniformBuffer:
            if (const auto* p = PayloadOf<VC::UpdateUniformBufferPayload>(header)) {
                return bounded(p->address, p->size);
            }
            return false;
        case VC::Op::ClearBuffer:
            if (const auto* p = PayloadOf<VC::ClearBufferPayload>(header)) {
                return bounded(p->address, p->size);
            }
            return false;
        case VC::Op::CopyBufferToBuffer:
            if (const auto* p = PayloadOf<VC::CopyBufferToBufferPayload>(header)) {
                return bounded(p->dst, p->size);
            }
            return false;
        case VC::Op::SetRenderCondition:
            if (const auto* p = PayloadOf<VC::SetRenderConditionPayload>(header)) {
                step.kind = Kind::Condition;
                step.address = p->address;
                step.condition_kind = p->kind;
                step.mode = p->mode & 1;
                return true;
            }
            return false;
        default:
            return false;
        }
    }

    std::span<const u64> list;
    std::vector<Step> steps;
    size_t start{};
    size_t next{};
    size_t records{};
    u64 parsed_total{};
    bool stopped{};
};

}
