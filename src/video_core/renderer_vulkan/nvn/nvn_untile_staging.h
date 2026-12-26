// SPDX-License-Identifier: GPL-3.0-or-later AND MIT

#pragma once

#include <algorithm>
#include <cstring>
#include <span>
#include <utility>
#include <vector>

#include "common/common_types.h"

namespace Vulkan::Nvn {

struct UntileScratchSlice {
    u64 offset{};
    bool reuse{};
};

[[nodiscard]] constexpr UntileScratchSlice PlanUntileSlice(u64 used, u64 capacity, u64 bytes,
                                                            u64 alignment) {
    const u64 next = (used + alignment - 1) & ~(alignment - 1);
    if (next <= capacity && bytes <= capacity - next) {
        return {next, false};
    }
    return {0, true};
}

struct UntileFlightBudget {
    static constexpr u64 Chunk = u64{32} << 20;
    static constexpr u64 Limit = u64{96} << 20;

    bool large_input{};
    u64 large_output{};

    bool Reserve(u64 input, u64 output) {
        if (input > Limit || output > Limit || (input > Chunk && large_input) ||
            (large_output != 0 && output > large_output)) {
            return false;
        }
        large_input |= input > Chunk;
        if (output > Chunk) {
            large_output = (std::max)(large_output, output);
        }
        return true;
    }
};

struct SparseStagingBudget {
    static constexpr u64 Limit = u64{128} << 20;

    u64 held{};

    bool Hold(u64 bytes) {
        if (bytes > Limit - held) {
            return false;
        }
        held += bytes;
        return true;
    }
};

template <typename Buffer>
class LargeStagingCache {
public:
    static constexpr u64 Limit = u64{256} << 20;
    static constexpr u64 MaxBuffer = u64{128} << 20;
    static constexpr u64 MaxWaste = 4;

    Buffer Take(u64 size) {
        auto best = entries.end();
        for (auto it = entries.begin(); it != entries.end(); ++it) {
            if (it->size >= size && it->size / MaxWaste <= size &&
                (best == entries.end() || it->size < best->size)) {
                best = it;
            }
        }
        if (best == entries.end()) {
            return {};
        }
        Buffer buffer = std::move(best->buffer);
        held -= best->size;
        entries.erase(best);
        return buffer;
    }

    void Put(Buffer buffer, u64 size, std::vector<Buffer>& evicted) {
        if (size > MaxBuffer) {
            evicted.push_back(std::move(buffer));
            return;
        }
        while (held + size > Limit) {
            held -= entries.front().size;
            evicted.push_back(std::move(entries.front().buffer));
            entries.erase(entries.begin());
        }
        entries.push_back({std::move(buffer), size});
        held += size;
    }

    void Clear() {
        entries.clear();
        held = 0;
    }

    [[nodiscard]] u64 Held() const {
        return held;
    }

private:
    struct Entry {
        Buffer buffer;
        u64 size{};
    };

    std::vector<Entry> entries;
    u64 held{};
};

struct UntileGuestSpan {
    u64 bytes;

    bool Include(u64 offset, u64 size, u64 alignment) {
        if (offset % alignment != 0 || offset > UntileFlightBudget::Limit ||
            size > UntileFlightBudget::Limit - offset) {
            return false;
        }
        bytes = (std::max)(bytes, offset + size);
        return true;
    }
};

template <typename Mapped>
bool UntileRangeMapped(u64 address, u64 size, Mapped&& mapped) {
    constexpr u64 PageSize = 4096;
    for (u64 offset = 0; offset < size;) {
        if (!mapped(address + offset)) {
            return false;
        }
        offset += PageSize - (address + offset) % PageSize;
    }
    return size != 0 && mapped(address + size - 1);
}

template <typename Read>
bool GatherUntileInput(std::span<u8> destination, size_t guest_size, Read&& read) {
    if (guest_size > destination.size() || !read(destination.data(), guest_size)) {
        return false;
    }
    std::memset(destination.data() + guest_size, 0, destination.size() - guest_size);
    return true;
}

}
