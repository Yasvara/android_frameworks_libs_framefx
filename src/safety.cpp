/*
 * SPDX-FileCopyrightText: IRedDragonICY
 * SPDX-License-Identifier: LicenseRef-IRedDragonICY-NC-1.0
 */

#define LOG_TAG "framefx"

#include "src/safety.h"

#include <fcntl.h>
#include <log/log.h>
#include <unistd.h>

#include <atomic>
#include <mutex>

#include "src/core_ffi.h"
#include "src/engine.h"

namespace framefx::safety {
namespace {

constexpr uint32_t kCleanPresents = 600;

std::mutex gLock;
FfxSafetyState gState = {};
std::atomic<uint32_t> gPresents{0};
std::atomic<bool> gCleared{false};

bool formatMarker(Feature f, char* buf, size_t cap) {
    const std::string& pkg = Engine::get().package();
    return ffx_safety_marker_path(getuid() / 100000, reinterpret_cast<const uint8_t*>(pkg.data()),
                                  pkg.size(), static_cast<uint32_t>(f),
                                  reinterpret_cast<uint8_t*>(buf), cap) > 0;
}

}  // namespace

bool allowed(Feature f) {
    std::lock_guard lock(gLock);
    const uint8_t kind = ffx_safety_begin_check(&gState, static_cast<uint32_t>(f));
    if (kind == 0 || kind == 1) return false;
    if (kind == 2) return true;

    char marker[512];
    if (!formatMarker(f, marker, sizeof(marker))) return true;

    const bool exists = access(marker, F_OK) == 0;
    bool created = false;
    if (!exists && kind == 3) {
        const int fd = open(marker, O_CREAT | O_WRONLY | O_CLOEXEC, 0600);
        if (fd >= 0) {
            close(fd);
            created = true;
        }
    }

    FfxSafetyCheckOutcome out = {};
    if (!ffx_safety_finish_check(&gState, static_cast<uint32_t>(f), exists, created, &out)) {
        return false;
    }
    if (out.should_unlink) unlink(marker);
    if (out.should_log_disabled) {
        const char* name = ffx_safety_feature_name(static_cast<uint32_t>(f));
        ALOGW("%s: %s off for this start: the game stopped before it ran clean last time",
              Engine::get().package().c_str(), name != nullptr ? name : "?");
    }
    return out.allowed;
}

void onPresent() {
    if (gCleared.load(std::memory_order_relaxed)) return;
    if (gPresents.fetch_add(1, std::memory_order_relaxed) + 1 < kCleanPresents) return;
    std::lock_guard lock(gLock);
    if (gCleared.exchange(true)) return;
    const uint8_t mask = ffx_safety_mark_cleared(&gState);
    for (int f = 0; f < kFeatureCount; f++) {
        if ((mask & (1u << f)) == 0) continue;
        char marker[512];
        if (formatMarker(static_cast<Feature>(f), marker, sizeof(marker))) unlink(marker);
    }
}

}  // namespace framefx::safety
