/*
 * SPDX-FileCopyrightText: IRedDragonICY
 * SPDX-License-Identifier: LicenseRef-IRedDragonICY-NC-1.0
 */

#include "target.h"

#include <errno.h>
#include <time.h>

namespace framefx {

bool EngagementGate::check(int64_t now) {
    return ffx_gate_check(&inner_, now);
}

void DynamicModeGovernor::reset(Mode initial) {
    ffx_governor_reset(&inner_, static_cast<uint8_t>(initial));
}

DynamicModeGovernor::Output DynamicModeGovernor::step(int64_t intervalNs, float smoothedMs) {
    FfxGovernorOutput o{};
    ffx_governor_step(&inner_, intervalNs, smoothedMs, &o);
    return {static_cast<Mode>(o.active_mode), o.allow_generate};
}

Target::Decision Target::begin(const Frame& frame, const LuwesSettings& luwes) {
    FfxTargetFrame ff{frame.now, frame.width, frame.height, frame.transform, frame.refreshNs};
    FfxLuwesSettings fl{
            luwes.multiplier,
            luwes.targetFps,
            luwes.minFps,
            luwes.surfaceHz,
            static_cast<uint8_t>(luwes.mode),
            static_cast<uint8_t>(luwes.pacing),
            static_cast<uint8_t>(luwes.presentMode),
            static_cast<uint8_t>(luwes.quality),
            luwes.ownEngine,
            luwes.capReal,
            luwes.lowLatency,
    };
    FfxTargetDecision fd{};
    ffx_target_begin(&state_, pacer_.raw(), &ff, &fl, &fd);
    Decision d;
    d.process = fd.process;
    d.resize = fd.resize;
    d.releaseLuwes = fd.release_luwes;
    d.generate = fd.generate;
    d.activeMode = static_cast<Mode>(fd.active_mode);
    d.plan.multiplier = fd.plan.multiplier;
    d.plan.paced = fd.plan.paced;
    d.plan.pacing = static_cast<PacingMode>(fd.plan.pacing);
    d.plan.targetFps = fd.plan.target_fps;
    d.plan.lowLatency = fd.plan.low_latency;
    d.plan.bypassed = fd.plan.bypassed;
    return d;
}

void Target::inherit(const Target& old) {
    ffx_target_inherit(&state_, &old.state_);
    pacer_ = old.pacer_;
}

bool Meter::frame(int64_t now, int presents) {
    return ffx_meter_frame(&inner_, now, presents);
}

void SleepUntil(int64_t when) {
    timespec ts;
    ts.tv_sec = static_cast<time_t>(when / 1'000'000'000);
    ts.tv_nsec = static_cast<long>(when % 1'000'000'000);
    while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, nullptr) == EINTR) {
    }
}

int64_t Now() {
    timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<int64_t>(ts.tv_sec) * 1'000'000'000 + ts.tv_nsec;
}

}  // namespace framefx
