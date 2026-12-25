/*
 * SPDX-FileCopyrightText: IRedDragonICY
 * SPDX-License-Identifier: LicenseRef-IRedDragonICY-NC-1.0
 */

#pragma once

#include <framefx/channel.h>

#include <cstdint>

#include "src/core_ffi.h"

namespace framefx::luwes {

// Lowest real frame rate generation runs at. A multiplier whose base would fall below it is
// lowered on a slower panel, and Pentas hides it.
inline constexpr double kMinBaseFps = 30.0;

// Presents one real frame's interval can hold: a slow game on a fast panel fills more refreshes
// than the multiplier.
inline constexpr int kMaxPresents = kMaxMultiplier + 1;
inline constexpr int64_t kMinRefreshNs = 2'000'000;    // 500 Hz
inline constexpr int64_t kMaxRefreshNs = 50'000'000;   // 20 Hz

// Presents per real frame that keep the base at or above kMinBaseFps on a `hz` panel; 1 means
// no generation.
int EffectiveMultiplier(int multiplier, double hz);

// Real frame rate the limiter holds for `multiplier` presents per real frame.
inline double BaseFps(int multiplier, double hz) { return multiplier > 0 ? hz / multiplier : 0.0; }

// One present of a real frame's interval, in issue order.
struct Present {
    int64_t desired = 0;     // desired present time, half a refresh before the one it is for
    float phase = 0.0f;      // content time: interpolating, 0 the previous real frame and 1 this
                             // one; extrapolating, 0 this one and 1 an interval past it
    bool own = false;        // the game's image goes out here
    bool generated = false;  // carrying a generated frame; an own present without one is the
                             // game's frame as rendered
};

// Presentation timing for one target, backed by `libframefx_core_rs` (`pacer.rs`).
class Pacer {
public:
    struct Request {
        int multiplier = 0;
        PacingMode pacing = PacingMode::kMultiplier;
        int targetFps = 0;
        bool capReal = false;
        int minFps = 0;
        bool lowLatency = false;
    };

    struct Plan {
        int multiplier = 1;  // presents per real frame
        bool paced = false;  // the limiter holds the real rate at the base (Target FPS / Custom Cadence)
        PacingMode pacing = PacingMode::kMultiplier;
        int targetFps = 0;
        bool lowLatency = false;
        bool bypassed = false;
    };

    Pacer() { ffx_pacer_init(&inner_); }

    Plan begin(int64_t now, const Request& req, int64_t refreshNs);
    Plan begin(int64_t now, int multiplier, int64_t refreshNs);
    void pass(int64_t now);
    int schedule(int64_t now, const Plan& plan, Mode mode, bool generate, int64_t refreshNs,
                 Present out[kMaxPresents]);
    int64_t limit(int64_t now) const;
    void resumed(int64_t now);
    void presented(int64_t desired, int64_t ready, int64_t shown, int64_t refreshNs);
    void compositor(int64_t deadline, int64_t latency);
    void buffers(int count) { inner_.buffers = count; }
    void reset();

    float intervalMs() const { return inner_.interval_ms; }
    int64_t leadNs() const { return inner_.lead; }
    int64_t windowNs() const { return inner_.window; }

    FfxPacer* raw() { return &inner_; }
    const FfxPacer* raw() const { return &inner_; }

private:
    FfxPacer inner_{};
};

}  // namespace framefx::luwes
