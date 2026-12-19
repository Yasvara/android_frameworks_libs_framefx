// SPDX-FileCopyrightText: IRedDragonICY
// SPDX-License-Identifier: LicenseRef-IRedDragonICY-NC-1.0

//! 4x4 row-major matrix operations for clean-room AFME camera reprojection.
//!
//! Uses handwritten baseline ARMv8-A NEON (`vld1q_f32`, `vfmaq_laneq_f32`, `vfmsq_f32`,
//! `vld1q_f64`, `vfmsq_f64`) with strictly zero SVE/SVE2 instructions and exact scalar
//! fallbacks for host builds (`x86_64`).

#[cfg(target_arch = "aarch64")]
use core::arch::aarch64::{
    vdupq_n_f32, vdupq_n_f64, vfmaq_laneq_f32, vfmsq_f32, vfmsq_f64, vld1q_f32, vld1q_f64,
    vmulq_f32, vmulq_f64, vst1q_f32, vst1q_f64,
};

pub const K_SINGULAR_EPS_F64: f64 = 1e-12;
pub const K_CUT_NDC: f32 = 0.6;

/// Result of clip-to-clip reprojection (`prev_clip = reproject * cur_clip`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReprojResult {
    pub reproject: [f32; 16],
    pub prev_jitter: [f32; 2],
    pub cur_jitter: [f32; 2],
    pub centre_shift_ndc: f32,
    pub det: f32,
    pub valid: u8,
    pub cut: u8,
    pub singular: u8,
    pub _pad: u8,
}

impl Default for ReprojResult {
    fn default() -> Self {
        Self {
            reproject: [
                1.0, 0.0, 0.0, 0.0, //
                0.0, 1.0, 0.0, 0.0, //
                0.0, 0.0, 1.0, 0.0, //
                0.0, 0.0, 0.0, 1.0, //
            ],
            prev_jitter: [0.0; 2],
            cur_jitter: [0.0; 2],
            centre_shift_ndc: 0.0,
            det: 0.0,
            valid: 0,
            cut: 0,
            singular: 0,
            _pad: 0,
        }
    }
}

/// Scalar 4x4 row-major matrix multiply (`out = a * b`).
#[inline]
pub fn mul_mat4x4_scalar(a: &[f32; 16], b: &[f32; 16], out: &mut [f32; 16]) {
    let mut r = [0.0f32; 16];
    for row in 0..4 {
        let ra = row * 4;
        let a0 = a[ra];
        let a1 = a[ra + 1];
        let a2 = a[ra + 2];
        let a3 = a[ra + 3];
        for col in 0..4 {
            r[ra + col] = a0 * b[col] + a1 * b[4 + col] + a2 * b[8 + col] + a3 * b[12 + col];
        }
    }
    *out = r;
}

/// Baseline ARMv8-A NEON 4x4 row-major matrix multiply (`out = a * b`).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn mul_mat4x4_neon(a: &[f32; 16], b: &[f32; 16], out: &mut [f32; 16]) {
    // SAFETY: `a`, `b`, `out` are fixed `[f32; 16]` slices (64 bytes each); all 4-lane loads
    // and stores stay within bounds `[0..16]`.
    unsafe {
        let b0 = vld1q_f32(b.as_ptr());
        let b1 = vld1q_f32(b.as_ptr().add(4));
        let b2 = vld1q_f32(b.as_ptr().add(8));
        let b3 = vld1q_f32(b.as_ptr().add(12));

        let mut tmp = [0.0f32; 16];
        for row in 0..4 {
            let ar = vld1q_f32(a.as_ptr().add(row * 4));
            let mut acc = vmulq_f32(b0, vdupq_n_f32(a[row * 4]));
            acc = vfmaq_laneq_f32::<1>(acc, b1, ar);
            acc = vfmaq_laneq_f32::<2>(acc, b2, ar);
            acc = vfmaq_laneq_f32::<3>(acc, b3, ar);
            vst1q_f32(tmp.as_mut_ptr().add(row * 4), acc);
        }
        *out = tmp;
    }
}

/// 4x4 row-major matrix multiply (`out = a * b`). Safe if `out` aliases `a` or `b`.
#[inline]
pub fn mul_mat4x4(a: &[f32; 16], b: &[f32; 16], out: &mut [f32; 16]) {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on AArch64 (`arm64-v8a`).
        unsafe { mul_mat4x4_neon(a, b, out) }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        mul_mat4x4_scalar(a, b, out);
    }
}

/// Scalar unjitter: subtracts `jitter[0] * row3` from `row0` and `jitter[1] * row3` from `row1`.
#[inline]
pub fn unjitter_vp_scalar(vp: &[f32; 16], jitter: [f32; 2], out: &mut [f32; 16]) {
    let mut r = *vp;
    for col in 0..4 {
        let w = vp[12 + col];
        r[col] = vp[col] - jitter[0] * w;
        r[4 + col] = vp[4 + col] - jitter[1] * w;
    }
    *out = r;
}

/// Baseline ARMv8-A NEON unjitter of a row-major VP matrix.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn unjitter_vp_neon(vp: &[f32; 16], jitter: [f32; 2], out: &mut [f32; 16]) {
    // SAFETY: `vp` and `out` are `[f32; 16]`; offsets 0, 4, 8, 12 each read/write 4 lanes.
    unsafe {
        let r0 = vld1q_f32(vp.as_ptr());
        let r1 = vld1q_f32(vp.as_ptr().add(4));
        let r2 = vld1q_f32(vp.as_ptr().add(8));
        let r3 = vld1q_f32(vp.as_ptr().add(12));
        let jx = vdupq_n_f32(jitter[0]);
        let jy = vdupq_n_f32(jitter[1]);
        let u0 = vfmsq_f32(r0, jx, r3);
        let u1 = vfmsq_f32(r1, jy, r3);
        vst1q_f32(out.as_mut_ptr(), u0);
        vst1q_f32(out.as_mut_ptr().add(4), u1);
        vst1q_f32(out.as_mut_ptr().add(8), r2);
        vst1q_f32(out.as_mut_ptr().add(12), r3);
    }
}

/// Removes NDC sub-pixel jitter from a row-major view-projection matrix.
#[inline]
pub fn unjitter_vp(vp: &[f32; 16], jitter: [f32; 2], out: &mut [f32; 16]) {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on AArch64 (`arm64-v8a`).
        unsafe { unjitter_vp_neon(vp, jitter, out) }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        unjitter_vp_scalar(vp, jitter, out);
    }
}

/// Scalar `f64` Gauss-Jordan 4x4 inversion with partial pivoting.
///
/// Reversed-infinite perspective matrices (`m[10] == 0, m[11] == near, m[14] == -1`) have high
/// condition numbers, so keeping intermediate elimination in `f64` guarantees `< 1e-5` accuracy.
pub fn invert_mat4x4_scalar(m: &[f32; 16], out: &mut [f32; 16]) -> Option<f32> {
    for &v in m {
        if !v.is_finite() {
            return None;
        }
    }
    let mut a = [[0.0f64; 8]; 4];
    for r in 0..4 {
        for c in 0..4 {
            a[r][c] = m[r * 4 + c] as f64;
        }
        a[r][4 + r] = 1.0;
    }

    let mut det = 1.0f64;
    for col in 0..4 {
        let mut pivot_row = col;
        let mut best = a[col][col].abs();
        for (r, row) in a.iter().enumerate().skip(col + 1) {
            let v = row[col].abs();
            if v > best {
                best = v;
                pivot_row = r;
            }
        }
        if !best.is_finite() || best < K_SINGULAR_EPS_F64 {
            return None;
        }
        if pivot_row != col {
            a.swap(pivot_row, col);
            det = -det;
        }
        let pivot = a[col][col];
        det *= pivot;
        let inv_p = 1.0 / pivot;
        for cell in &mut a[col][col..8] {
            *cell *= inv_p;
        }
        let pivot_vals = a[col];
        for (r, row) in a.iter_mut().enumerate() {
            if r == col {
                continue;
            }
            let factor = row[col];
            if factor != 0.0 {
                for (cell, &pv) in row[col..8].iter_mut().zip(&pivot_vals[col..8]) {
                    *cell -= factor * pv;
                }
            }
        }
    }

    let mut res = [0.0f32; 16];
    for r in 0..4 {
        for c in 0..4 {
            let v = a[r][4 + c] as f32;
            if !v.is_finite() {
                return None;
            }
            res[r * 4 + c] = v;
        }
    }
    *out = res;
    Some(det as f32)
}

/// Baseline ARMv8-A NEON `f64x2` Gauss-Jordan 4x4 inversion with partial pivoting.
///
/// Vectorizes the 8-column augmented row scaling and elimination using four 128-bit `float64x2_t`
/// lanes per row, preserving exact `f64` numerical stability for perspective VP matrices while
/// emitting strictly baseline ARMv8-A NEON (`fmul`/`fmls`, 0 SVE/SVE2).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn invert_mat4x4_neon(m: &[f32; 16], out: &mut [f32; 16]) -> Option<f32> {
    for &v in m {
        if !v.is_finite() {
            return None;
        }
    }
    let mut a = [[0.0f64; 8]; 4];
    for r in 0..4 {
        for c in 0..4 {
            a[r][c] = m[r * 4 + c] as f64;
        }
        a[r][4 + r] = 1.0;
    }

    let mut det = 1.0f64;
    for col in 0..4 {
        let mut pivot_row = col;
        let mut best = a[col][col].abs();
        for r in (col + 1)..4 {
            let v = a[r][col].abs();
            if v > best {
                best = v;
                pivot_row = r;
            }
        }
        if !best.is_finite() || best < K_SINGULAR_EPS_F64 {
            return None;
        }
        if pivot_row != col {
            a.swap(pivot_row, col);
            det = -det;
        }
        let pivot = a[col][col];
        det *= pivot;
        // SAFETY: Each row `a[r]` has 8 `f64` elements; pairs at offsets 0, 2, 4, 6 are in bounds.
        unsafe {
            let vinv = vdupq_n_f64(1.0 / pivot);
            let p0 = vmulq_f64(vld1q_f64(a[col].as_ptr()), vinv);
            let p1 = vmulq_f64(vld1q_f64(a[col].as_ptr().add(2)), vinv);
            let p2 = vmulq_f64(vld1q_f64(a[col].as_ptr().add(4)), vinv);
            let p3 = vmulq_f64(vld1q_f64(a[col].as_ptr().add(6)), vinv);
            vst1q_f64(a[col].as_mut_ptr(), p0);
            vst1q_f64(a[col].as_mut_ptr().add(2), p1);
            vst1q_f64(a[col].as_mut_ptr().add(4), p2);
            vst1q_f64(a[col].as_mut_ptr().add(6), p3);

            for r in 0..4 {
                if r == col {
                    continue;
                }
                let factor = a[r][col];
                if factor != 0.0 {
                    let vf = vdupq_n_f64(factor);
                    let r0 = vfmsq_f64(vld1q_f64(a[r].as_ptr()), vf, p0);
                    let r1 = vfmsq_f64(vld1q_f64(a[r].as_ptr().add(2)), vf, p1);
                    let r2 = vfmsq_f64(vld1q_f64(a[r].as_ptr().add(4)), vf, p2);
                    let r3 = vfmsq_f64(vld1q_f64(a[r].as_ptr().add(6)), vf, p3);
                    vst1q_f64(a[r].as_mut_ptr(), r0);
                    vst1q_f64(a[r].as_mut_ptr().add(2), r1);
                    vst1q_f64(a[r].as_mut_ptr().add(4), r2);
                    vst1q_f64(a[r].as_mut_ptr().add(6), r3);
                }
            }
        }
    }

    let mut res = [0.0f32; 16];
    for r in 0..4 {
        for c in 0..4 {
            let v = a[r][4 + c] as f32;
            if !v.is_finite() {
                return None;
            }
            res[r * 4 + c] = v;
        }
    }
    *out = res;
    Some(det as f32)
}

/// Inverts a row-major 4x4 matrix, returning `Some(det)` or `None` if singular / non-finite.
#[inline]
pub fn invert_mat4x4(m: &[f32; 16], out: &mut [f32; 16]) -> Option<f32> {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on AArch64 (`arm64-v8a`).
        unsafe { invert_mat4x4_neon(m, out) }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        invert_mat4x4_scalar(m, out)
    }
}

/// `#![no_std]` square root (Newton-Raphson in `f32`, 4 iterations after bit-seed).
#[inline]
pub fn sqrt_f32(x: f32) -> f32 {
    if x <= 0.0 || !x.is_finite() {
        return if x == 0.0 { 0.0 } else { f32::NAN };
    }
    let mut y = f32::from_bits((x.to_bits() >> 1) + 0x1fc0_0000);
    y = 0.5 * (y + x / y);
    y = 0.5 * (y + x / y);
    y = 0.5 * (y + x / y);
    0.5 * (y + x / y)
}

/// Projects screen centre `(0, 0, 0.5, 1.0)` through `reproject` and returns NDC displacement.
#[inline]
pub fn centre_shift_ndc(reproject: &[f32; 16]) -> f32 {
    let qx = reproject[2] * 0.5 + reproject[3];
    let qy = reproject[6] * 0.5 + reproject[7];
    let qw = reproject[14] * 0.5 + reproject[15];
    if !qw.is_finite() || qw.abs() < 1e-6 {
        return f32::INFINITY;
    }
    let nx = qx / qw;
    let ny = qy / qw;
    sqrt_f32(nx * nx + ny * ny)
}

/// Computes clip-to-clip reprojection `prev_vp_unjittered * inv(unjitter(cur_vp_jittered))`.
pub fn compute_reprojection_delta(
    prev_vp_unjittered: &[f32; 16],
    cur_vp_jittered: &[f32; 16],
    prev_jitter: [f32; 2],
    cur_jitter: [f32; 2],
    cut_ndc: f32,
) -> ReprojResult {
    let mut res = ReprojResult {
        prev_jitter,
        cur_jitter,
        ..ReprojResult::default()
    };

    let mut cur_unjit = [0.0f32; 16];
    unjitter_vp(cur_vp_jittered, cur_jitter, &mut cur_unjit);

    let mut inv_cur = [0.0f32; 16];
    let Some(det) = invert_mat4x4(&cur_unjit, &mut inv_cur) else {
        res.singular = 1;
        return res;
    };

    let mut reproj = [0.0f32; 16];
    mul_mat4x4(prev_vp_unjittered, &inv_cur, &mut reproj);
    if !reproj.iter().all(|v| v.is_finite()) {
        res.singular = 1;
        return res;
    }

    let shift = centre_shift_ndc(&reproj);
    let thresh = if cut_ndc.is_finite() && cut_ndc > 0.0 {
        cut_ndc
    } else {
        K_CUT_NDC
    };

    res.reproject = reproj;
    res.det = det;
    res.centre_shift_ndc = shift;
    res.valid = 1;
    res.cut = if !shift.is_finite() || shift > thresh { 1 } else { 0 };
    res
}
