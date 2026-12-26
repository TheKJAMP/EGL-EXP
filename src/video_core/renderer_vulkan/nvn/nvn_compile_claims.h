// SPDX-FileCopyrightText: Copyright 2026 Eglantine Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <condition_variable>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <utility>

namespace Vulkan::Nvn::Detail {

template <typename Key, typename Hash, typename Thread>
class CompileClaims {
    struct Entry {
        std::condition_variable cv;
        Thread thread;
        bool raised{};
        bool done{};
    };

public:
    enum class Result { Owner, Joined, Busy };

    class Claim {
    public:
        Claim(CompileClaims* claims_, const Key& key_, Result result_)
            : claims{claims_}, key{key_}, result{result_} {}
        ~Claim() {
            if (result == Result::Owner) {
                claims->Release(key);
            }
        }
        Claim(const Claim&) = delete;
        Claim& operator=(const Claim&) = delete;

        [[nodiscard]] Result Outcome() const noexcept {
            return result;
        }

    private:
        CompileClaims* claims;
        Key key;
        Result result;
    };

    [[nodiscard]] Claim Take(const Key& key, bool wait) {
        std::unique_lock lock{mutex};
        const auto [it, inserted] = entries.try_emplace(key);
        if (inserted) {
            try {
                it->second = std::make_shared<Entry>();
            } catch (...) {
                entries.erase(it);
                throw;
            }
            return {this, key, Result::Owner};
        }
        if (!wait) {
            return {this, key, Result::Busy};
        }
        const std::shared_ptr<Entry> entry = it->second;
        if (!std::exchange(entry->raised, true)) {
            entry->thread.Raise();
        }
        entry->cv.wait(lock, [&] { return entry->done; });
        return {this, key, Result::Joined};
    }

private:
    void Release(const Key& key) {
        std::scoped_lock lock{mutex};
        const auto it = entries.find(key);
        const std::shared_ptr<Entry> entry = std::move(it->second);
        entries.erase(it);
        if (entry->raised) {
            entry->thread.Restore();
        }
        entry->done = true;
        entry->cv.notify_all();
    }

    std::mutex mutex;
    std::unordered_map<Key, std::shared_ptr<Entry>, Hash> entries;
};

}
