/*
 * SPDX-FileCopyrightText: IRedDragonICY
 * SPDX-License-Identifier: LicenseRef-IRedDragonICY-NC-1.0
 */

#pragma once

#include <cstdint>

#include "channel.h"
#include "core_ffi.h"
#include "luwes/pacer.h"

namespace framefx {

// Tells a game render loop from a window that redraws on demand: the loop presents continuously.
class EngagementGate {
public:
    bool check(int64_t now);

private:
    FfxEngagementGate inner_{};
};

// Real and presented frame rates over about a second, for the status page.
class Meter {
public:
    bool frame(int64_t now, int presents);
    float realFps() const { return inner_.real_fps; }
    float presentedFps() const { return inner_.presented_fps; }

private:
    FfxMeter inner_{};
};

// Sleeps until `when` on CLOCK_MONOTONIC; returns at once for a time already past.
void SleepUntil(int64_t when);

// CLOCK_MONOTONIC now, ns.
int64_t Now();

// 4-state hysteresis governor for Mode::kDynamic, backed by `libframefx_core_rs`.
class DynamicModeGovernor {
public:
    enum class State : uint8_t {
        kInterp = 0,
        kDrainingToExtrap = 1,
        kExtrap = 2,
        kPrimingToInterp = 3,
    };

    struct Output {
        Mode activeMode = Mode::kInterpolate;
        bool allowGenerate = true;
    };

    void reset(Mode initial = Mode::kInterpolate);
    void notifyCut() { inner_.pending_cut = true; }
    Output step(int64_t intervalNs, float smoothedMs);
    State state() const { return static_cast<State>(inner_.state); }

private:
    FfxDynamicModeGovernor inner_{};
};

// Lifecycle of one presentation target, backed by `libframefx_core_rs`.
class Target {
public:
    struct Frame {
        int64_t now = 0;
        int width = 0;
        int height = 0;
        uint32_t transform = 0;
        int64_t refreshNs = 0;
    };

    struct Decision {
        bool process = false;
        bool resize = false;
        bool releaseLuwes = false;
        bool generate = false;
        Mode activeMode = Mode::kExtrapolate;
        luwes::Pacer::Plan plan;
    };

    Decision begin(const Frame& frame, const LuwesSettings& luwes);
    void captured() { state_.history = true; }
    void notifyCut() { state_.governor.pending_cut = true; }
    void inherit(const Target& old);

    bool history() const { return state_.history; }
    luwes::Pacer& pacer() { return pacer_; }

private:
    FfxTargetState state_{};
    luwes::Pacer pacer_;
};

}  // namespace framefx
