/*
 * SPDX-FileCopyrightText: IRedDragonICY
 * SPDX-License-Identifier: LicenseRef-IRedDragonICY-NC-1.0
 */

#include "pacer.h"

namespace framefx::luwes {

int EffectiveMultiplier(int multiplier, double hz) {
    return ffx_effective_multiplier(multiplier, hz);
}

Pacer::Plan Pacer::begin(int64_t now, const Request& req, int64_t refreshNs) {
    FfxPacerRequest fr{req.multiplier, req.targetFps, req.minFps,
                       static_cast<uint8_t>(req.pacing), req.capReal, req.lowLatency};
    FfxPacerPlan fp{};
    ffx_pacer_begin(&inner_, now, &fr, refreshNs, &fp);
    Plan plan;
    plan.multiplier = fp.multiplier;
    plan.paced = fp.paced;
    plan.pacing = static_cast<PacingMode>(fp.pacing);
    plan.targetFps = fp.target_fps;
    plan.lowLatency = fp.low_latency;
    plan.bypassed = fp.bypassed;
    return plan;
}

Pacer::Plan Pacer::begin(int64_t now, int multiplier, int64_t refreshNs) {
    Request req;
    req.multiplier = multiplier;
    req.pacing = PacingMode::kMultiplier;
    return begin(now, req, refreshNs);
}

void Pacer::pass(int64_t now) {
    ffx_pacer_pass(&inner_, now);
}

int Pacer::schedule(int64_t now, const Plan& plan, Mode mode, bool generate, int64_t refreshNs,
                    Present out[kMaxPresents]) {
    FfxPacerPlan fp{plan.multiplier, plan.targetFps, static_cast<uint8_t>(plan.pacing), plan.paced,
                    plan.lowLatency, plan.bypassed};
    FfxPresent fout[kMaxPresents]{};
    const int n = ffx_pacer_schedule(&inner_, now, &fp, static_cast<uint8_t>(mode), generate,
                                     refreshNs, fout);
    for (int i = 0; i < n; i++) {
        out[i].desired = fout[i].desired;
        out[i].phase = fout[i].phase;
        out[i].own = fout[i].own;
        out[i].generated = fout[i].generated;
    }
    return n;
}

int64_t Pacer::limit(int64_t now) const {
    return ffx_pacer_limit(&inner_, now);
}

void Pacer::resumed(int64_t now) {
    ffx_pacer_resumed(&inner_, now);
}

void Pacer::compositor(int64_t deadline, int64_t latency) {
    ffx_pacer_compositor(&inner_, deadline, latency);
}

void Pacer::presented(int64_t desired, int64_t ready, int64_t shown, int64_t refreshNs) {
    ffx_pacer_presented(&inner_, desired, ready, shown, refreshNs);
}

void Pacer::reset() {
    ffx_pacer_init(&inner_);
}

}  // namespace framefx::luwes
