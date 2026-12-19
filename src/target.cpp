/*
 * SPDX-FileCopyrightText: IRedDragonICY
 * SPDX-License-Identifier: LicenseRef-IRedDragonICY-NC-1.0
 */

#include "target.h"

#include <errno.h>
#include <time.h>

namespace framefx {

bool EngagementGate::check(int64_t now) {
    if (engaged_) return true;
    if (last_ > 0) {
        const int64_t interval = now - last_;
        run_ = interval > 50'000 && interval < kMaxIntervalNs ? run_ + 1 : 0;
    }
    last_ = now;
    engaged_ = run_ >= kRunFrames;
    return engaged_;
}

void DynamicModeGovernor::reset(Mode initial) {
    state_ = initial == Mode::kExtrapolate ? State::kExtrap : State::kInterp;
    pendingCut_ = false;
    spikeStreak_ = 0;
    lowFpsStreak_ = 0;
    stableStreak_ = 0;
}

DynamicModeGovernor::Output DynamicModeGovernor::step(int64_t intervalNs, float smoothedMs) {
    const float ms = intervalNs > 0 ? static_cast<float>(intervalNs) / 1e6f : smoothedMs;
    const float avgMs = smoothedMs > 0.0f ? smoothedMs : ms;
    const float realFps = avgMs > 0.0f ? 1000.0f / avgMs : 60.0f;
    const bool cut = pendingCut_;
    pendingCut_ = false;

    const bool severeSpike = ms > 50.0f;
    const bool moderateSpike = avgMs > 0.0f && ms > avgMs * 1.45f && ms > 28.0f;
    const bool lowFps = realFps < 35.0f;
    const bool stableHigh = realFps >= 40.0f && !cut && !severeSpike && !moderateSpike;

    spikeStreak_ = moderateSpike ? (spikeStreak_ + 1) : 0;
    lowFpsStreak_ = lowFps ? (lowFpsStreak_ + 1) : 0;
    stableStreak_ = stableHigh ? (stableStreak_ + 1) : 0;

    switch (state_) {
        case State::kInterp:
            if (cut || severeSpike || spikeStreak_ >= 3 || lowFpsStreak_ >= 8) {
                state_ = State::kDrainingToExtrap;
                stableStreak_ = 0;
                return {Mode::kExtrapolate, false};
            }
            return {Mode::kInterpolate, true};
        case State::kDrainingToExtrap:
            state_ = State::kExtrap;
            return {Mode::kExtrapolate, true};
        case State::kExtrap:
            if (stableStreak_ >= 24) {
                state_ = State::kPrimingToInterp;
                spikeStreak_ = 0;
                lowFpsStreak_ = 0;
                return {Mode::kInterpolate, false};
            }
            return {Mode::kExtrapolate, true};
        case State::kPrimingToInterp:
            if (cut || severeSpike || moderateSpike || lowFps) {
                state_ = State::kExtrap;
                stableStreak_ = 0;
                return {Mode::kExtrapolate, true};
            }
            state_ = State::kInterp;
            return {Mode::kInterpolate, true};
    }
    return {Mode::kInterpolate, true};
}

Target::Decision Target::begin(const Frame& frame, const LuwesSettings& luwes) {
    Decision d;
    if (frame.width != width_ || frame.height != height_ || frame.transform != transform_) {
        // A new size, a rotation or a render-scale change: last frame no longer lines up.
        d.resize = true;
        width_ = frame.width;
        height_ = frame.height;
        transform_ = frame.transform;
        history_ = false;
    }
    const bool engaged = gate_.check(frame.now);
    if (luwesOn_ && !luwes.on()) {
        d.releaseLuwes = true;
        history_ = false;
        pacer_.reset();
        governor_.reset();
    }
    luwesOn_ = luwes.on();
    const int64_t intervalNs =
            (lastFrameNow_ > 0 && frame.now > lastFrameNow_) ? (frame.now - lastFrameNow_) : 0;
    lastFrameNow_ = frame.now;
    if (!luwesOn_ || !engaged) {
        pacer_.pass(frame.now);
        history_ = false;
        d.activeMode = luwes.mode == Mode::kDynamic ? Mode::kInterpolate : luwes.mode;
        return d;
    }
    if (luwes.mode != lastConfiguredMode_) {
        lastConfiguredMode_ = luwes.mode;
        if (luwes.mode == Mode::kDynamic) governor_.reset(Mode::kInterpolate);
    }
    d.process = true;
    luwes::Pacer::Request req;
    req.multiplier = luwes.multiplier;
    req.pacing = luwes.pacing;
    req.targetFps = luwes.targetFps;
    req.capReal = luwes.capReal;
    d.plan = pacer_.begin(frame.now, req, frame.refreshNs);
    bool allowGen = true;
    if (luwes.mode == Mode::kDynamic) {
        const auto gov = governor_.step(intervalNs, pacer_.intervalMs());
        d.activeMode = gov.activeMode;
        allowGen = gov.allowGenerate;
    } else {
        d.activeMode = luwes.mode;
    }
    d.generate = history_ && allowGen && d.plan.multiplier > 1;
    return d;
}

void Target::inherit(const Target& old) {
    gate_ = old.gate_;
    pacer_ = old.pacer_;
    governor_ = old.governor_;
    lastFrameNow_ = old.lastFrameNow_;
    lastConfiguredMode_ = old.lastConfiguredMode_;
    luwesOn_ = old.luwesOn_;
}

bool Meter::frame(int64_t now, int presents) {
    if (start_ == 0) start_ = now;
    frames_++;
    presents_ += presents;
    const int64_t elapsed = now - start_;
    if (elapsed < 1'000'000'000) return false;
    const float seconds = static_cast<float>(elapsed) / 1e9f;
    realFps_ = static_cast<float>(frames_) / seconds;
    presentedFps_ = static_cast<float>(presents_) / seconds;
    start_ = now;
    frames_ = 0;
    presents_ = 0;
    return true;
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
