/*
 * SPDX-FileCopyrightText: IRedDragonICY
 * SPDX-License-Identifier: LicenseRef-IRedDragonICY-NC-1.0
 */

#pragma once

#include <cstdint>

namespace framefx::video {

inline constexpr int kMaxPresents = 6;  // 24 fps on a 120 Hz panel is five
inline constexpr int64_t kMaxGapNs = 100'000'000;  // a longer gap is a pause or a seek
inline constexpr int64_t kMaxDelayNs = 40'000'000;  // BT.1359: sound 45 ms early goes unnoticed
inline constexpr int64_t kDelayFallNs = 100'000;  // per frame: a delay in use shrinks unnoticed

inline constexpr int64_t kClockFarNs = 1'000'000'000;
inline constexpr int64_t kClockSlipNs = 200'000'000;
inline constexpr int64_t kMediaLeadNs = 16'000'000;
inline constexpr int64_t kBehindNs = 50'000'000;
inline constexpr uint32_t kResizeStableFrames = 4;

struct Present {
    int64_t when = 0;   // display time
    float phase = 1.0f; // 0 the frame before, 1 this one
    bool real = true;
};

class Timeline {
public:
    int plan(int64_t t, int64_t now, int64_t periodNs, int64_t readyNs, float smoothness,
             Present out[kMaxPresents]);

    void reset();
    int64_t delay() const { return delay_; }

private:
    int64_t last_ = 0;
    int64_t delay_ = 0;
    bool hasLast_ = false;
};

class ClockSync {
public:
    void reset();
    bool isBehind(int64_t timestamp, bool isAuto, int64_t nowNs) const;
    int64_t normalize(int64_t timestamp, bool isAuto, int64_t nowNs);

private:
    int64_t mediaOffset_ = 0;
};

class ResizeDebouncer {
public:
    void reset();
    void update(bool inputChanged, uint32_t currentW, uint32_t currentH, uint32_t* candW,
                uint32_t* candH, uint32_t stableFrames = kResizeStableFrames);

private:
    uint32_t pendingW_ = 0;
    uint32_t pendingH_ = 0;
    uint32_t pendingFrames_ = 0;
};

}  // namespace framefx::video
