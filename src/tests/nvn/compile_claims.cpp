// SPDX-FileCopyrightText: Copyright 2026 Eglantine Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <atomic>
#include <chrono>
#include <functional>
#include <thread>

#include <catch2/catch_test_macros.hpp>

#include "video_core/renderer_vulkan/nvn/nvn_compile_claims.h"

namespace {

std::atomic<int> raised{};
std::atomic<int> restored{};

struct FakeThread {
    void Raise() {
        ++raised;
    }
    void Restore() {
        ++restored;
    }
};

using Claims = Vulkan::Nvn::Detail::CompileClaims<int, std::hash<int>, FakeThread>;

}

TEST_CASE("A compile nobody waits for keeps its priority", "[nvn][compile-claims]") {
    raised = restored = 0;
    Claims claims;
    {
        const auto first = claims.Take(1, false);
        const auto other = claims.Take(2, false);
        CHECK(first.Outcome() == Claims::Result::Owner);
        CHECK(other.Outcome() == Claims::Result::Owner);
        CHECK(claims.Take(1, false).Outcome() == Claims::Result::Busy);
    }
    CHECK(claims.Take(1, true).Outcome() == Claims::Result::Owner);
    CHECK(raised == 0);
    CHECK(restored == 0);
}

TEST_CASE("Waiting compiles join the one in flight and raise it once", "[nvn][compile-claims]") {
    raised = restored = 0;
    Claims claims;
    std::atomic<bool> finished{};
    std::atomic<int> joined{};
    {
        std::jthread one;
        std::jthread two;
        {
            const auto owner = claims.Take(7, false);
            const auto join = [&] {
                const auto claim = claims.Take(7, true);
                if (claim.Outcome() == Claims::Result::Joined && finished.load()) {
                    ++joined;
                }
            };
            one = std::jthread{join};
            while (raised.load() == 0) {
                std::this_thread::yield();
            }
            two = std::jthread{join};
            std::this_thread::sleep_for(std::chrono::milliseconds{5});
            CHECK(joined == 0);
            finished = true;
        }
    }
    CHECK(joined >= 1);
    CHECK(raised == 1);
    CHECK(restored == 1);
    CHECK(claims.Take(7, false).Outcome() == Claims::Result::Owner);
}
