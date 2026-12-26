// SPDX-FileCopyrightText: Copyright 2026 Eglantine Emulator Project
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
// Ported from https://github.com/zortos293/Lichii/pull/1016

#pragma once

#include <optional>

#include "common/common_types.h"

namespace Common {

std::optional<u64> CurrentThreadCpuTimeNs();

struct ThreadClock {
    u64 cpu{};
    u64 reference{};
};

[[nodiscard]] std::optional<ThreadClock> ReadThreadClock();

[[nodiscard]] u64 CpuNanoseconds(const ThreadClock& before, const ThreadClock& after, u64 wall_ns);

}
