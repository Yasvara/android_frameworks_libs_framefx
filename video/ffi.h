/*
 * SPDX-FileCopyrightText: IRedDragonICY
 * SPDX-License-Identifier: LicenseRef-IRedDragonICY-NC-1.0
 */

#pragma once

#include <cstddef>
#include <cstdint>

namespace framefx::video::ffi {

struct FfiExtent {
    uint32_t width;
    uint32_t height;
};
static_assert(sizeof(FfiExtent) == 8);

struct FfiPresent {
    int64_t when;
    float phase;
    bool real;
    uint8_t _pad[3];
};
static_assert(sizeof(FfiPresent) == 16);

struct FfiTimeline {
    int64_t last;
    int64_t delay;
    bool has_last;
    uint8_t _pad[7];
};
static_assert(sizeof(FfiTimeline) == 24);

struct FfiClockSync {
    int64_t media_offset;
};
static_assert(sizeof(FfiClockSync) == 8);

struct FfiResizeState {
    uint32_t pending_w;
    uint32_t pending_h;
    uint32_t pending_frames;
};
static_assert(sizeof(FfiResizeState) == 12);

extern "C" {

bool framefx_video_window_size_is_real(int32_t width, int32_t height);
FfiExtent framefx_video_fit_extent(uint32_t fw, uint32_t fh, uint32_t sw, uint32_t sh);
FfiExtent framefx_video_align_ubwc_tile(uint32_t width, uint32_t height);
void framefx_video_timeline_reset(FfiTimeline* tl);
int32_t framefx_video_timeline_plan(FfiTimeline* tl, int64_t t, int64_t now, int64_t period_ns,
                                    int64_t ready_ns, float smoothness, FfiPresent* out,
                                    int32_t max_out);
int64_t framefx_video_clamp_wait_until(int64_t target_ns, int64_t now_ns, int64_t max_wait_ns);
bool framefx_video_clock_is_behind(const FfiClockSync* cs, int64_t ts, bool is_auto, int64_t now);
int64_t framefx_video_clock_normalize(FfiClockSync* cs, int64_t ts, bool is_auto, int64_t now);
FfiExtent framefx_video_resize_debounce(FfiResizeState* st, bool input_changed, uint32_t cur_w,
                                        uint32_t cur_h, uint32_t cand_w, uint32_t cand_h,
                                        uint32_t stable_frames);
bool framefx_video_eval_cut_fp16(const uint16_t* raw_rgba16f, size_t count);
bool framefx_video_eval_cut_luma_u8(const uint8_t* prev, const uint8_t* cur, size_t count);

}  // extern "C"

}  // namespace framefx::video::ffi
