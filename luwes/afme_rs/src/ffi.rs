// SPDX-FileCopyrightText: IRedDragonICY
// SPDX-License-Identifier: LicenseRef-IRedDragonICY-NC-1.0

//! C ABI exports for `libframefx_afme_rs` (`luwes/of_ffi.h`).

use core::mem::{offset_of, size_of};
use core::slice;

use crate::camera::{camera_axes, relative_camera, toward_eye};
use crate::cut_neon::{
    eval_cut_fp16, eval_cut_luma_u8, eval_cut_unified, eval_flow_divergence, CutMetrics,
};
use crate::matrix_neon::{
    compute_reprojection_delta, invert_mat4x4, mul_mat4x4, unjitter_vp, ReprojResult,
};
use crate::orientation_neon::{compare_thumbs, vote_of, ThumbVote};
use crate::params::{
    pack_flow_params, pack_warp_push_constants, OfFlowParams, OfWarpPushConstants,
};
use crate::session::{OfSessionConfig, OfSessionDecision, OfSessionState};
use crate::velocity_neon::{
    adopt_velocity_fit, filter_velocity_samples, half_to_f32, VelocityAdoptState, VelocityEncoding,
    VelocityFilterStats, VelocitySample,
};

// Compile-time ABI layout verification against `luwes/of_ffi.h`.
const _: () = assert!(size_of::<ReprojResult>() == 92 && offset_of!(ReprojResult, valid) == 88);
const _: () =
    assert!(size_of::<OfSessionConfig>() == 56 && offset_of!(OfSessionConfig, target_budget_ns) == 32);
const _: () = assert!(size_of::<OfSessionState>() == 40 && offset_of!(OfSessionState, phase) == 32);
const _: () =
    assert!(size_of::<OfSessionDecision>() == 24 && offset_of!(OfSessionDecision, use_hw_ofe) == 16);
const _: () = assert!(size_of::<OfFlowParams>() == 64 && offset_of!(OfFlowParams, flags) == 60);
const _: () = assert!(
    size_of::<OfWarpPushConstants>() == 48 && offset_of!(OfWarpPushConstants, flow_trust) == 40
);
const _: () = assert!(size_of::<CutMetrics>() == 24 && offset_of!(CutMetrics, is_cut) == 20);

/// Inverts a row-major 4x4 matrix.
///
/// # Safety
/// `m` and `out` must be valid pointers to 16 `f32` elements (or null, in which case `false` is
/// returned).
#[no_mangle]
pub unsafe extern "C" fn framefx_afme_invert_4x4(m: *const f32, out: *mut f32) -> bool {
    if m.is_null() || out.is_null() {
        return false;
    }
    // SAFETY: Caller guarantees 16 readable `f32`s at `m` and 16 writable `f32`s at `out`.
    let m_arr: &[f32; 16] = unsafe { &*m.cast::<[f32; 16]>() };
    let mut res = [0.0f32; 16];
    if invert_mat4x4(m_arr, &mut res).is_some() {
        // SAFETY: `out` points to 16 writable `f32` elements.
        unsafe { *out.cast::<[f32; 16]>() = res };
        true
    } else {
        false
    }
}

/// Multiplies two row-major 4x4 matrices (`out = a * b`).
///
/// # Safety
/// `a`, `b`, and `out` must point to 16 `f32` elements each.
#[no_mangle]
pub unsafe extern "C" fn framefx_afme_mul_4x4(a: *const f32, b: *const f32, out: *mut f32) {
    if a.is_null() || b.is_null() || out.is_null() {
        return;
    }
    // SAFETY: Caller guarantees 16 readable `f32` elements at `a`.
    let a_arr: &[f32; 16] = unsafe { &*a.cast::<[f32; 16]>() };
    // SAFETY: Caller guarantees 16 readable `f32` elements at `b`.
    let b_arr: &[f32; 16] = unsafe { &*b.cast::<[f32; 16]>() };
    let mut res = [0.0f32; 16];
    mul_mat4x4(a_arr, b_arr, &mut res);
    // SAFETY: `out` points to 16 writable `f32` elements.
    unsafe { *out.cast::<[f32; 16]>() = res };
}

/// Removes NDC jitter from a row-major VP matrix.
///
/// # Safety
/// `vp` and `out` must point to 16 `f32` elements, and `jitter` to 2 `f32` elements.
#[no_mangle]
pub unsafe extern "C" fn framefx_afme_unjitter_vp(
    vp: *const f32,
    jitter: *const f32,
    out: *mut f32,
) {
    if vp.is_null() || jitter.is_null() || out.is_null() {
        return;
    }
    // SAFETY: Caller guarantees 16 readable `f32` elements at `vp`.
    let vp_arr: &[f32; 16] = unsafe { &*vp.cast::<[f32; 16]>() };
    // SAFETY: Caller guarantees 2 readable `f32` elements at `jitter`.
    let j_arr: &[f32; 2] = unsafe { &*jitter.cast::<[f32; 2]>() };
    let mut res = [0.0f32; 16];
    unjitter_vp(vp_arr, *j_arr, &mut res);
    // SAFETY: `out` points to 16 writable `f32` elements.
    unsafe { *out.cast::<[f32; 16]>() = res };
}

/// Computes clip-to-clip reprojection delta (`prev_vp_unjittered * inv(unjitter(cur_vp))`).
///
/// # Safety
/// `prev_vp_unjittered` and `cur_vp_jittered` must point to 16 `f32` elements; `prev_jitter` and
/// `cur_jitter` must point to 2 `f32` elements.
#[no_mangle]
pub unsafe extern "C" fn framefx_afme_reprojection_delta(
    prev_vp_unjittered: *const f32,
    cur_vp_jittered: *const f32,
    prev_jitter: *const f32,
    cur_jitter: *const f32,
    cut_ndc: f32,
) -> ReprojResult {
    if prev_vp_unjittered.is_null()
        || cur_vp_jittered.is_null()
        || prev_jitter.is_null()
        || cur_jitter.is_null()
    {
        return ReprojResult::default();
    }
    // SAFETY: Caller guarantees 16 readable `f32` elements at `prev_vp_unjittered`.
    let prev_vp: &[f32; 16] = unsafe { &*prev_vp_unjittered.cast::<[f32; 16]>() };
    // SAFETY: Caller guarantees 16 readable `f32` elements at `cur_vp_jittered`.
    let cur_vp: &[f32; 16] = unsafe { &*cur_vp_jittered.cast::<[f32; 16]>() };
    // SAFETY: Caller guarantees 2 readable `f32` elements at `prev_jitter`.
    let pj: &[f32; 2] = unsafe { &*prev_jitter.cast::<[f32; 2]>() };
    // SAFETY: Caller guarantees 2 readable `f32` elements at `cur_jitter`.
    let cj: &[f32; 2] = unsafe { &*cur_jitter.cast::<[f32; 2]>() };
    compute_reprojection_delta(prev_vp, cur_vp, *pj, *cj, cut_ndc)
}

/// Resets an `OfSessionState` to `OF_PHASE_UNINIT`.
///
/// # Safety
/// `st` must be a valid writable pointer to `OfSessionState` (or null).
#[no_mangle]
pub unsafe extern "C" fn framefx_afme_session_reset(st: *mut OfSessionState) {
    if st.is_null() {
        return;
    }
    // SAFETY: Caller guarantees `st` is valid for writes.
    unsafe { (*st).reset() };
}

/// Configures the clean-room OFE session state for a new resolution/grid/perf configuration.
///
/// # Safety
/// `st` and `cfg` must be valid pointers (or null, returning default decision).
#[no_mangle]
pub unsafe extern "C" fn framefx_afme_session_configure(
    st: *mut OfSessionState,
    cfg: *const OfSessionConfig,
) -> OfSessionDecision {
    if st.is_null() || cfg.is_null() {
        return OfSessionDecision::default();
    }
    // SAFETY: Caller guarantees valid `st` and `cfg` pointers.
    unsafe { (*st).configure(&*cfg) }
}

/// Feeds an observed GPU optical-flow execution time (ns) into the budget governor.
///
/// # Safety
/// `st` and `cfg` must be valid pointers (or null).
#[no_mangle]
pub unsafe extern "C" fn framefx_afme_session_observe_time(
    st: *mut OfSessionState,
    cfg: *const OfSessionConfig,
    elapsed_ns: u64,
) -> OfSessionDecision {
    if st.is_null() || cfg.is_null() {
        return OfSessionDecision::default();
    }
    // SAFETY: Caller guarantees valid `st` and `cfg` pointers.
    unsafe { (*st).observe_frame_time(&*cfg, elapsed_ns) }
}

/// Records a driver rejection/error and transitions cleanly to fallback mode.
///
/// # Safety
/// `st` must be a valid writable pointer (or null).
#[no_mangle]
pub unsafe extern "C" fn framefx_afme_session_on_reject(
    st: *mut OfSessionState,
    reason: u8,
) -> OfSessionDecision {
    if st.is_null() {
        return OfSessionDecision::default();
    }
    // SAFETY: Caller guarantees valid `st` pointer.
    unsafe { (*st).on_driver_reject(reason) }
}

/// Packs 64-byte flow-refinement parameters for GPU uniforms.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn framefx_afme_pack_flow_params(
    width: u32,
    height: u32,
    grid_w: u32,
    grid_h: u32,
    grid_size: u8,
    flow_unit_scale: f32,
    smooth_sigma: f32,
    dilation_radius: f32,
    disocclusion_thresh: f32,
    depth_conf: f32,
    velocity_conf: f32,
    camera_conf: f32,
    flags: u32,
) -> OfFlowParams {
    pack_flow_params(
        width,
        height,
        grid_w,
        grid_h,
        grid_size,
        flow_unit_scale,
        smooth_sigma,
        dilation_radius,
        disocclusion_thresh,
        depth_conf,
        velocity_conf,
        camera_conf,
        flags,
    )
}

/// Packs 48-byte warp push constants for interpolate or extrapolate passes.
///
/// # Safety
/// `cur_jitter` and `prev_jitter` may be null (treated as `[0.0, 0.0]`) or valid 2-float arrays.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn framefx_afme_pack_warp_pc(
    phase: f32,
    mode: u32,
    out_w: u32,
    out_h: u32,
    cur_jitter: *const f32,
    prev_jitter: *const f32,
    flow_trust: f32,
    disocclusion_bias: f32,
    flags: u32,
) -> OfWarpPushConstants {
    let cj = if cur_jitter.is_null() {
        [0.0, 0.0]
    } else {
        // SAFETY: `cur_jitter` is non-null and guaranteed to point to 2 `f32` values.
        unsafe { *cur_jitter.cast::<[f32; 2]>() }
    };
    let pj = if prev_jitter.is_null() {
        [0.0, 0.0]
    } else {
        // SAFETY: `prev_jitter` is non-null and guaranteed to point to 2 `f32` values.
        unsafe { *prev_jitter.cast::<[f32; 2]>() }
    };
    pack_warp_push_constants(
        phase,
        mode,
        out_w,
        out_h,
        cj,
        pj,
        flow_trust,
        disocclusion_bias,
        flags,
    )
}

/// Evaluates scene cut on a compute RGBA16F error grid.
///
/// # Safety
/// `raw_rgba16f` must be valid for `count * 4` `u16` reads (or null).
#[no_mangle]
pub unsafe extern "C" fn framefx_afme_eval_cut_fp16(
    raw_rgba16f: *const u16,
    count: usize,
) -> bool {
    if raw_rgba16f.is_null() || count == 0 {
        return false;
    }
    let Some(len) = count.checked_mul(4) else {
        return false;
    };
    // SAFETY: Caller guarantees `count * 4` readable `u16` elements.
    let s = unsafe { slice::from_raw_parts(raw_rgba16f, len) };
    eval_cut_fp16(s, count).2
}

/// Evaluates scene cut on coarse 8-bit luma buffers via NEON SAD.
///
/// # Safety
/// `prev` and `cur` must each be valid for `count` `u8` reads (or null).
#[no_mangle]
pub unsafe extern "C" fn framefx_afme_eval_cut_luma_u8(
    prev: *const u8,
    cur: *const u8,
    count: usize,
) -> bool {
    if prev.is_null() || cur.is_null() || count == 0 {
        return false;
    }
    // SAFETY: Caller guarantees `count` readable `u8` bytes in `prev`.
    let p = unsafe { slice::from_raw_parts(prev, count) };
    // SAFETY: Caller guarantees `count` readable `u8` bytes in `cur`.
    let c = unsafe { slice::from_raw_parts(cur, count) };
    eval_cut_luma_u8(p, c, count).1
}

/// Evaluates scene cut via horizontal flow divergence on interleaved `(dx, dy)` float pairs.
///
/// # Safety
/// `flow_xy` must be valid for `grid_w * grid_h * 2` `f32` reads (or null).
#[no_mangle]
pub unsafe extern "C" fn framefx_afme_eval_flow_divergence(
    flow_xy: *const f32,
    grid_w: usize,
    grid_h: usize,
) -> bool {
    if flow_xy.is_null() || grid_w < 2 || grid_h == 0 {
        return false;
    }
    let Some(len) = grid_w.checked_mul(grid_h).and_then(|n| n.checked_mul(2)) else {
        return false;
    };
    // SAFETY: Caller guarantees `grid_w * grid_h * 2` readable `f32` values.
    let s = unsafe { slice::from_raw_parts(flow_xy, len) };
    eval_flow_divergence(s, grid_w, grid_h).2
}

/// Evaluates unified scene-cut metrics from any combination of FP16 error, luma SAD, and flow.
///
/// # Safety
/// Any non-null buffer pointer must have at least the corresponding element count readable.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn framefx_afme_eval_cut_unified(
    raw_rgba16f: *const u16,
    fp16_count: usize,
    prev_luma: *const u8,
    cur_luma: *const u8,
    luma_count: usize,
    flow_xy: *const f32,
    grid_w: usize,
    grid_h: usize,
) -> CutMetrics {
    let fp16_slice = if !raw_rgba16f.is_null() && fp16_count > 0 {
        fp16_count.checked_mul(4).map(|len| {
            // SAFETY: `raw_rgba16f` is non-null with `fp16_count * 4` readable `u16`s.
            unsafe { slice::from_raw_parts(raw_rgba16f, len) }
        })
    } else {
        None
    };
    let (p_slice, c_slice) = if !prev_luma.is_null() && !cur_luma.is_null() && luma_count > 0 {
        // SAFETY: `prev_luma` is non-null with `luma_count` readable `u8`s.
        let p = unsafe { slice::from_raw_parts(prev_luma, luma_count) };
        // SAFETY: `cur_luma` is non-null with `luma_count` readable `u8`s.
        let c = unsafe { slice::from_raw_parts(cur_luma, luma_count) };
        (Some(p), Some(c))
    } else {
        (None, None)
    };
    let flow_slice = if !flow_xy.is_null() && grid_w >= 2 && grid_h > 0 {
        grid_w
            .checked_mul(grid_h)
            .and_then(|n| n.checked_mul(2))
            .map(|len| {
                // SAFETY: `flow_xy` is non-null with `grid_w * grid_h * 2` readable `f32`s.
                unsafe { slice::from_raw_parts(flow_xy, len) }
            })
    } else {
        None
    };
    eval_cut_unified(
        fp16_slice, fp16_count, p_slice, c_slice, luma_count, flow_slice, grid_w, grid_h,
    )
}

// --- Orientation thumbnail matcher (NEON) ---

/// Compares two RGBA8 thumbnails across all 4 flip orientations using NEON.
///
/// # Safety
/// `real_rgba` and `scene_rgba` must point to at least `w * h * 4` readable bytes (or be null).
#[no_mangle]
pub unsafe extern "C" fn framefx_afme_compare_thumbs(
    w: usize,
    h: usize,
    real_rgba: *const u8,
    scene_rgba: *const u8,
    current: i32,
) -> ThumbVote {
    let Some(bytes) = w.checked_mul(h).and_then(|n| n.checked_mul(4)) else {
        return ThumbVote {
            flat: true,
            ..ThumbVote::default()
        };
    };
    if real_rgba.is_null() || scene_rgba.is_null() || bytes == 0 {
        return ThumbVote {
            flat: true,
            ..ThumbVote::default()
        };
    }
    // SAFETY: Caller guarantees `real_rgba` holds `bytes` readable bytes.
    let real = unsafe { slice::from_raw_parts(real_rgba, bytes) };
    // SAFETY: Caller guarantees `scene_rgba` holds `bytes` readable bytes.
    let scene = unsafe { slice::from_raw_parts(scene_rgba, bytes) };
    compare_thumbs(w, h, real, scene, current)
}

/// Returns the winning orientation flip from a `ThumbVote`, or `-1`.
///
/// # Safety
/// `v` must be a valid pointer to `ThumbVote` (or null).
#[no_mangle]
pub unsafe extern "C" fn framefx_afme_vote_of(v: *const ThumbVote) -> i32 {
    if v.is_null() {
        return -1;
    }
    // SAFETY: Caller guarantees `v` is valid for reads.
    unsafe { vote_of(&*v) }
}

// --- Camera basis & relative camera ---

/// Extracts right-handed camera world axes from a row-major view-projection matrix.
///
/// # Safety
/// `vp` and `out` must point to 16 `f32` elements each (or be null).
#[no_mangle]
pub unsafe extern "C" fn framefx_afme_camera_axes(vp: *const f32, out: *mut f32) {
    if vp.is_null() || out.is_null() {
        return;
    }
    // SAFETY: Caller guarantees 16 readable `f32`s at `vp` and 16 writable `f32`s at `out`.
    unsafe {
        camera_axes(&*vp.cast::<[f32; 16]>(), &mut *out.cast::<[f32; 16]>());
    }
}

/// Computes `vp * T(eye)` in `f64` and writes column-major `f32[16]` to `out`.
///
/// # Safety
/// `vp` and `out` must point to 16 `f32`s; `eye` must point to 3 `f64`s (or be null).
#[no_mangle]
pub unsafe extern "C" fn framefx_afme_toward_eye(
    vp: *const f32,
    eye: *const f64,
    out: *mut f32,
) {
    if vp.is_null() || eye.is_null() || out.is_null() {
        return;
    }
    // SAFETY: Caller guarantees valid array pointers per contract.
    unsafe {
        toward_eye(
            &*vp.cast::<[f32; 16]>(),
            &*eye.cast::<[f64; 3]>(),
            &mut *out.cast::<[f32; 16]>(),
        );
    }
}

/// Inverts `vp` in `f64`, extracts camera `eye`, and writes camera-relative `inverse` and
/// `view_projection` in column-major order.
///
/// # Safety
/// `vp`, `inverse`, and `view_projection` must point to 16 `f32`s; `eye` to 3 `f64`s.
#[no_mangle]
pub unsafe extern "C" fn framefx_afme_relative_camera(
    vp: *const f32,
    inverse: *mut f32,
    view_projection: *mut f32,
    eye: *mut f64,
) -> bool {
    if vp.is_null() || inverse.is_null() || view_projection.is_null() || eye.is_null() {
        return false;
    }
    // SAFETY: Caller guarantees valid array pointers per contract.
    unsafe {
        relative_camera(
            &*vp.cast::<[f32; 16]>(),
            &mut *inverse.cast::<[f32; 16]>(),
            &mut *view_projection.cast::<[f32; 16]>(),
            &mut *eye.cast::<[f64; 3]>(),
        )
    }
}

// --- Velocity readback filter (NEON) & adoption state machine ---

/// Converts an IEEE-754 binary16 value to `f32`.
#[no_mangle]
pub extern "C" fn framefx_afme_half_to_float(h: u16) -> f32 {
    half_to_f32(h)
}

/// Filters FP16 velocity readback blocks into straight and flipped `VelocitySample` arrays.
///
/// # Safety
/// `raw` and `field` must point to `count * 4` readable `u16`s; `out_straight` and `out_flipped`
/// must point to `count` writable `VelocitySample`s.
#[no_mangle]
pub unsafe extern "C" fn framefx_afme_filter_velocity_samples(
    raw: *const u16,
    field: *const u16,
    count: usize,
    level_to_frame: f32,
    out_straight: *mut VelocitySample,
    out_flipped: *mut VelocitySample,
) -> VelocityFilterStats {
    if raw.is_null()
        || field.is_null()
        || out_straight.is_null()
        || out_flipped.is_null()
        || count == 0
    {
        return VelocityFilterStats::default();
    }
    let Some(u16_len) = count.checked_mul(4) else {
        return VelocityFilterStats::default();
    };
    // SAFETY: Caller guarantees buffer capacities match `count`.
    unsafe {
        filter_velocity_samples(
            slice::from_raw_parts(raw, u16_len),
            slice::from_raw_parts(field, u16_len),
            count,
            level_to_frame,
            slice::from_raw_parts_mut(out_straight, count),
            slice::from_raw_parts_mut(out_flipped, count),
        )
    }
}

/// Runs unit snapping, candidate agreement, EMA smoothing, and 3-strike contradiction drop.
///
/// # Safety
/// `st`, `a`, and `b` must be valid pointers (or null).
#[no_mangle]
pub unsafe extern "C" fn framefx_afme_adopt_velocity_fit(
    st: *mut VelocityAdoptState,
    a: *const VelocityEncoding,
    b: *const VelocityEncoding,
    extent_w: u32,
    extent_h: u32,
) -> bool {
    if st.is_null() || a.is_null() || b.is_null() {
        return false;
    }
    // SAFETY: Caller guarantees valid pointers per contract.
    unsafe { adopt_velocity_fit(&mut *st, &*a, &*b, extent_w, extent_h) }
}
