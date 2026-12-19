// SPDX-FileCopyrightText: IRedDragonICY
// SPDX-License-Identifier: LicenseRef-IRedDragonICY-NC-1.0

//! GPU uniform and push-constant packing for clean-room AFME flow refinement and warp passes.

pub const OF_MODE_INTERPOLATE: u32 = 0;
pub const OF_MODE_EXTRAPOLATE: u32 = 1;

pub const OF_FLAG_HAS_DEPTH: u32 = 1 << 0;
pub const OF_FLAG_HAS_VELOCITY: u32 = 1 << 1;
pub const OF_FLAG_HAS_REPROJECT: u32 = 1 << 2;
pub const OF_FLAG_REVERSED_DEPTH: u32 = 1 << 3;
pub const OF_FLAG_IS_CUT: u32 = 1 << 4;

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OfFlowParams {
    pub inv_flow_res: [f32; 2],
    pub inv_color_res: [f32; 2],
    pub flow_scale: [f32; 2],
    pub grid_size_px: f32,
    pub smooth_sigma: f32,
    pub dilation_radius: f32,
    pub disocclusion_thresh: f32,
    pub confidence_floor: f32,
    pub confidence_power: f32,
    pub depth_weight: f32,
    pub velocity_weight: f32,
    pub camera_weight: f32,
    pub flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OfWarpPushConstants {
    pub phase: f32,
    pub inv_phase: f32,
    pub mode: u32,
    pub flags: u32,
    pub cur_jitter: [f32; 2],
    pub prev_jitter: [f32; 2],
    pub inv_out_res: [f32; 2],
    pub flow_trust: f32,
    pub disocclusion_bias: f32,
}

#[inline]
fn sanitize_clamp(v: f32, lo: f32, hi: f32, fallback: f32) -> f32 {
    if !v.is_finite() {
        return fallback;
    }
    if v < lo {
        lo
    } else if v > hi {
        hi
    } else {
        v
    }
}

#[allow(clippy::too_many_arguments)]
pub fn pack_flow_params(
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
    let w = width.max(1) as f32;
    let h = height.max(1) as f32;
    let gw = grid_w.max(1) as f32;
    let gh = grid_h.max(1) as f32;
    let unit = sanitize_clamp(flow_unit_scale, -16.0, 16.0, 1.0);
    let gs = if grid_size == 4 || grid_size == 8 {
        grid_size as f32
    } else {
        8.0
    };

    OfFlowParams {
        inv_flow_res: [1.0 / gw, 1.0 / gh],
        inv_color_res: [1.0 / w, 1.0 / h],
        flow_scale: [unit, unit],
        grid_size_px: gs,
        smooth_sigma: sanitize_clamp(smooth_sigma, 0.005, 1.0, 0.05),
        dilation_radius: sanitize_clamp(dilation_radius, 0.0, 3.0, 1.0),
        disocclusion_thresh: sanitize_clamp(disocclusion_thresh, 0.5, 64.0, 4.0),
        confidence_floor: 0.15,
        confidence_power: 1.0,
        depth_weight: sanitize_clamp(depth_conf, 0.0, 1.0, 0.0),
        velocity_weight: sanitize_clamp(velocity_conf, 0.0, 1.0, 0.0),
        camera_weight: sanitize_clamp(camera_conf, 0.0, 1.0, 0.0),
        flags,
    }
}

#[allow(clippy::too_many_arguments)]
pub fn pack_warp_push_constants(
    phase: f32,
    mode: u32,
    out_w: u32,
    out_h: u32,
    cur_jitter: [f32; 2],
    prev_jitter: [f32; 2],
    flow_trust: f32,
    disocclusion_bias: f32,
    flags: u32,
) -> OfWarpPushConstants {
    let clean_mode = if mode == OF_MODE_EXTRAPOLATE {
        OF_MODE_EXTRAPOLATE
    } else {
        OF_MODE_INTERPOLATE
    };
    let (clamped_phase, inv_phase) = if clean_mode == OF_MODE_EXTRAPOLATE {
        let p = sanitize_clamp(phase, 0.0, 1.5, 0.5);
        (p, -p)
    } else {
        let p = sanitize_clamp(phase, 0.0, 1.0, 0.5);
        (p, 1.0 - p)
    };
    let ow = out_w.max(1) as f32;
    let oh = out_h.max(1) as f32;
    let is_cut = (flags & OF_FLAG_IS_CUT) != 0;

    OfWarpPushConstants {
        phase: clamped_phase,
        inv_phase,
        mode: clean_mode,
        flags,
        cur_jitter: [
            sanitize_clamp(cur_jitter[0], -1.0, 1.0, 0.0),
            sanitize_clamp(cur_jitter[1], -1.0, 1.0, 0.0),
        ],
        prev_jitter: [
            sanitize_clamp(prev_jitter[0], -1.0, 1.0, 0.0),
            sanitize_clamp(prev_jitter[1], -1.0, 1.0, 0.0),
        ],
        inv_out_res: [1.0 / ow, 1.0 / oh],
        flow_trust: if is_cut {
            0.0
        } else {
            sanitize_clamp(flow_trust, 0.0, 1.0, 1.0)
        },
        disocclusion_bias: sanitize_clamp(disocclusion_bias, 0.0, 1.0, 0.5),
    }
}
