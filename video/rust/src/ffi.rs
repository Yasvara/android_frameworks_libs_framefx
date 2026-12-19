// SPDX-FileCopyrightText: IRedDragonICY
// SPDX-License-Identifier: LicenseRef-IRedDragonICY-NC-1.0

//! C FFI exports matching `video/ffi.h`. Zero heap allocation on hot paths.

use core::slice;

use crate::cut_neon::{eval_cut_fp16, eval_cut_luma_u8};
use crate::sizing::{align_ubwc_tile, fit_extent, window_size_is_real, Extent};
use crate::stream::{ClockSync, ResizeDebouncer};
use crate::timeline::{clamp_wait_until, Present, Timeline, K_MAX_PRESENTS};

#[no_mangle]
pub extern "C" fn framefx_video_window_size_is_real(width: i32, height: i32) -> bool {
    window_size_is_real(width, height)
}

#[no_mangle]
pub extern "C" fn framefx_video_fit_extent(
    frame_width: u32,
    frame_height: u32,
    shown_width: u32,
    shown_height: u32,
) -> Extent {
    fit_extent(frame_width, frame_height, shown_width, shown_height)
}

#[no_mangle]
pub extern "C" fn framefx_video_align_ubwc_tile(width: u32, height: u32) -> Extent {
    align_ubwc_tile(width, height)
}

/// Resets a `Timeline` state in place.
///
/// # Safety
/// `tl` must either be null or point to a valid, exclusively accessible `Timeline`.
#[no_mangle]
pub unsafe extern "C" fn framefx_video_timeline_reset(tl: *mut Timeline) {
    if !tl.is_null() {
        // SAFETY: non-null pointer verified; caller guarantees exclusive valid access.
        unsafe { (*tl).reset() };
    }
}

/// Plans present timestamps for an incoming frame.
///
/// # Safety
/// `tl` must point to a valid `Timeline` and `out` must point to an array of at least `max_out`
/// writable `Present` elements (or either may be null, in which case 0 is returned).
#[no_mangle]
pub unsafe extern "C" fn framefx_video_timeline_plan(
    tl: *mut Timeline,
    t: i64,
    now: i64,
    period_ns: i64,
    ready_ns: i64,
    smoothness: f32,
    out: *mut Present,
    max_out: i32,
) -> i32 {
    if tl.is_null() || out.is_null() || max_out <= 0 {
        return 0;
    }
    let mut buf = [Present::default(); K_MAX_PRESENTS];
    // SAFETY: `tl` is non-null and valid per caller contract.
    let n = unsafe { (*tl).plan(t, now, period_ns, ready_ns, smoothness, &mut buf) };
    let copy_n = n.min(max_out as usize);
    // SAFETY: `out` has room for at least `max_out >= copy_n` elements per caller contract.
    let dst = unsafe { slice::from_raw_parts_mut(out, copy_n) };
    dst.copy_from_slice(&buf[..copy_n]);
    copy_n as i32
}

#[no_mangle]
pub extern "C" fn framefx_video_clamp_wait_until(
    target_ns: i64,
    now_ns: i64,
    max_wait_ns: i64,
) -> i64 {
    clamp_wait_until(target_ns, now_ns, max_wait_ns)
}

/// Returns whether a frame timestamp is behind the presentation clock.
///
/// # Safety
/// `cs` must either be null or point to a valid `ClockSync`.
#[no_mangle]
pub unsafe extern "C" fn framefx_video_clock_is_behind(
    cs: *const ClockSync,
    timestamp: i64,
    is_auto: bool,
    now_ns: i64,
) -> bool {
    if cs.is_null() {
        return false;
    }
    // SAFETY: `cs` is non-null and valid per caller contract.
    unsafe { (*cs).is_behind(timestamp, is_auto, now_ns) }
}

/// Normalizes a media or monotonic frame timestamp onto the monotonic clock.
///
/// # Safety
/// `cs` must either be null or point to a valid, exclusively accessible `ClockSync`.
#[no_mangle]
pub unsafe extern "C" fn framefx_video_clock_normalize(
    cs: *mut ClockSync,
    timestamp: i64,
    is_auto: bool,
    now_ns: i64,
) -> i64 {
    if cs.is_null() {
        return timestamp;
    }
    // SAFETY: `cs` is non-null and valid per caller contract.
    unsafe { (*cs).normalize(timestamp, is_auto, now_ns) }
}

/// Debounces transient window resize animations.
///
/// # Safety
/// `st` must either be null or point to a valid, exclusively accessible `ResizeDebouncer`.
#[no_mangle]
pub unsafe extern "C" fn framefx_video_resize_debounce(
    st: *mut ResizeDebouncer,
    input_changed: bool,
    cur_w: u32,
    cur_h: u32,
    cand_w: u32,
    cand_h: u32,
    stable_frames: u32,
) -> Extent {
    if st.is_null() {
        return Extent { width: cand_w, height: cand_h };
    }
    // SAFETY: `st` is non-null and valid per caller contract.
    unsafe { (*st).update(input_changed, cur_w, cur_h, cand_w, cand_h, stable_frames) }
}

/// Evaluates whether an RGBA16F motion-error grid represents a scene cut.
///
/// # Safety
/// `raw_rgba16f` must be null or point to at least `count * 4` readable `u16` values.
#[no_mangle]
pub unsafe extern "C" fn framefx_video_eval_cut_fp16(
    raw_rgba16f: *const u16,
    count: usize,
) -> bool {
    if raw_rgba16f.is_null() || count == 0 {
        return false;
    }
    // SAFETY: caller guarantees `count * 4` valid `u16` elements.
    let slice = unsafe { slice::from_raw_parts(raw_rgba16f, count.saturating_mul(4)) };
    eval_cut_fp16(slice, count)
}

/// Evaluates whether two 8-bit coarse luma buffers represent a scene cut.
///
/// # Safety
/// `prev` and `cur` must be null or each point to at least `count` readable `u8` values.
#[no_mangle]
pub unsafe extern "C" fn framefx_video_eval_cut_luma_u8(
    prev: *const u8,
    cur: *const u8,
    count: usize,
) -> bool {
    if prev.is_null() || cur.is_null() || count == 0 {
        return false;
    }
    // SAFETY: caller guarantees `count` valid `u8` elements in `prev`.
    let prev_slice = unsafe { slice::from_raw_parts(prev, count) };
    // SAFETY: caller guarantees `count` valid `u8` elements in `cur`.
    let cur_slice = unsafe { slice::from_raw_parts(cur, count) };
    eval_cut_luma_u8(prev_slice, cur_slice, count)
}
