/*
 * SPDX-FileCopyrightText: IRedDragonICY
 * SPDX-License-Identifier: LicenseRef-IRedDragonICY-NC-1.0
 */

#include "video/timeline.h"

#include "video/ffi.h"

namespace framefx::video {

void Timeline::reset() {
    hasLast_ = false;
    last_ = 0;
    delay_ = 0;
}

int Timeline::plan(int64_t t, int64_t now, int64_t periodNs, int64_t readyNs, float smoothness,
                   Present out[kMaxPresents]) {
    ffi::FfiTimeline tl{last_, delay_, hasLast_, {0, 0, 0, 0, 0, 0, 0}};
    ffi::FfiPresent raw[kMaxPresents] = {};
    const int n = ffi::framefx_video_timeline_plan(&tl, t, now, periodNs, readyNs, smoothness, raw,
                                                   kMaxPresents);
    last_ = tl.last;
    delay_ = tl.delay;
    hasLast_ = tl.has_last;
    for (int i = 0; i < n && i < kMaxPresents; i++) {
        out[i] = {raw[i].when, raw[i].phase, raw[i].real};
    }
    return n;
}

void ClockSync::reset() { mediaOffset_ = 0; }

bool ClockSync::isBehind(int64_t timestamp, bool isAuto, int64_t nowNs) const {
    const ffi::FfiClockSync cs{mediaOffset_};
    return ffi::framefx_video_clock_is_behind(&cs, timestamp, isAuto, nowNs);
}

int64_t ClockSync::normalize(int64_t timestamp, bool isAuto, int64_t nowNs) {
    ffi::FfiClockSync cs{mediaOffset_};
    const int64_t out = ffi::framefx_video_clock_normalize(&cs, timestamp, isAuto, nowNs);
    mediaOffset_ = cs.media_offset;
    return out;
}

void ResizeDebouncer::reset() {
    pendingW_ = 0;
    pendingH_ = 0;
    pendingFrames_ = 0;
}

void ResizeDebouncer::update(bool inputChanged, uint32_t currentW, uint32_t currentH,
                             uint32_t* candW, uint32_t* candH, uint32_t stableFrames) {
    ffi::FfiResizeState st{pendingW_, pendingH_, pendingFrames_};
    const ffi::FfiExtent e = ffi::framefx_video_resize_debounce(
            &st, inputChanged, currentW, currentH, *candW, *candH, stableFrames);
    pendingW_ = st.pending_w;
    pendingH_ = st.pending_h;
    pendingFrames_ = st.pending_frames;
    *candW = e.width;
    *candH = e.height;
}

}  // namespace framefx::video
