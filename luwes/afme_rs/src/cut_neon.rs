// SPDX-FileCopyrightText: IRedDragonICY
// SPDX-License-Identifier: LicenseRef-IRedDragonICY-NC-1.0

//! Unified scene-cut detector using handwritten baseline ARMv8-A NEON (strictly 0 SVE/SVE2):
//!   1. FP16 RGBA16F motion-error grid (from compute `motion.comp` fallback)
//!   2. 8-bit coarse luma SAD (from hardware `VK_NV_optical_flow`)
//!   3. Interleaved `(dx, dy)` flow-divergence detector

#[cfg(target_arch = "aarch64")]
use core::arch::aarch64::{
    vabdq_f32, vabdq_u8, vaddq_f32, vaddq_u32, vaddvq_f32, vaddvq_u32, vandq_u32, vandq_u8,
    vcgtq_f32, vcgtq_u8, vdupq_n_f32, vdupq_n_u32, vdupq_n_u8, vld1q_u8, vld2q_f32, vld4_u16,
    vpadalq_u16, vpaddlq_u8, vreinterpretq_f32_u32,
};
#[cfg(all(target_arch = "aarch64", target_feature = "fp16"))]
use core::arch::aarch64::{float32x4_t, vcltq_u32, vreinterpretq_u32_f32};
#[cfg(all(target_arch = "aarch64", not(target_feature = "fp16")))]
use core::arch::aarch64::{vbslq_u32, vceqq_u32, vmovl_u16, vorrq_u32, vshlq_n_u32, vshrq_n_u32};

pub const K_CUT_MEAN: f32 = 0.14;
pub const K_CUT_HIGH_ERR: f32 = 0.22;
pub const K_CUT_HIGH_FRAC: f32 = 0.60;
pub const K_LUMA_CUT_MEAN_U8: f32 = 32.0;
pub const K_LUMA_CUT_SEC_MEAN_U8: f32 = 20.0;
pub const K_LUMA_CUT_HIGH_DIFF_U8: u8 = 22;
pub const K_LUMA_CUT_HIGH_FRAC: f32 = 0.65;
pub const K_FLOW_DIV_THRESH: f32 = 8.0;
pub const K_FLOW_DIV_HIGH_FRAC: f32 = 0.55;

pub const CUT_REASON_FP16_ERR: u8 = 1 << 0;
pub const CUT_REASON_LUMA_SAD: u8 = 1 << 1;
pub const CUT_REASON_FLOW_DIV: u8 = 1 << 2;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CutMetrics {
    pub fp16_mean_err: f32,
    pub fp16_high_frac: f32,
    pub luma_sad_mean: f32,
    pub flow_div_mean: f32,
    pub flow_div_high_frac: f32,
    pub is_cut: u8,
    pub reason_mask: u8,
    pub _pad: [u8; 2],
}

/// Converts IEEE-754 binary16 to `f32` (flushing subnormals to 0.0 to match the NEON fast path
/// identically, and rejecting NaN/Inf/negative errors cleanly).
#[inline]
pub fn fp16_to_f32_ftz(bits: u16) -> f32 {
    let sign = ((bits as u32) & 0x8000) << 16;
    let exp = ((bits as u32) >> 10) & 0x1f;
    let mant = (bits as u32) & 0x03ff;
    if exp == 0 {
        return f32::from_bits(sign);
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7f80_0000 | (mant << 13));
    }
    f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
}

#[inline]
fn sanitize_err(e: f32) -> f32 {
    if e.is_finite() && e > 0.0 { e } else { 0.0 }
}

pub fn eval_cut_fp16_scalar(raw_rgba16f: &[u16], count: usize) -> (f32, f32, bool) {
    let n = count.min(raw_rgba16f.len() / 4);
    if n == 0 {
        return (0.0, 0.0, false);
    }
    let mut sum = 0.0f32;
    let mut high = 0u32;
    for i in 0..n {
        let e = sanitize_err(fp16_to_f32_ftz(raw_rgba16f[i * 4 + 2]));
        sum += e;
        if e > K_CUT_HIGH_ERR {
            high += 1;
        }
    }
    let mean = sum / (n as f32);
    let frac = (high as f32) / (n as f32);
    (mean, frac, mean > K_CUT_MEAN && frac > K_CUT_HIGH_FRAC)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn eval_cut_fp16_neon(raw_rgba16f: &[u16], count: usize) -> (f32, f32, bool) {
    let n = count.min(raw_rgba16f.len() / 4);
    if n == 0 {
        return (0.0, 0.0, false);
    }
    let mut sum_v = vdupq_n_f32(0.0);
    let mut high_v = vdupq_n_u32(0);
    let zero_f = vdupq_n_f32(0.0);
    let thresh_f = vdupq_n_f32(K_CUT_HIGH_ERR);
    let one_u = vdupq_n_u32(1);
    #[cfg(target_feature = "fp16")]
    let abs_mask = vdupq_n_u32(0x7fff_ffff);
    #[cfg(target_feature = "fp16")]
    let inf_bits = vdupq_n_u32(0x7f80_0000);
    #[cfg(not(target_feature = "fp16"))]
    let mask_exp = vdupq_n_u32(0x1f);
    #[cfg(not(target_feature = "fp16"))]
    let mask_mant = vdupq_n_u32(0x03ff);
    #[cfg(not(target_feature = "fp16"))]
    let exp_bias = vdupq_n_u32(112);
    #[cfg(not(target_feature = "fp16"))]
    let exp_inf = vdupq_n_u32(31);
    #[cfg(not(target_feature = "fp16"))]
    let sign_mask = vdupq_n_u32(0x8000);
    #[cfg(not(target_feature = "fp16"))]
    let zero_u = vdupq_n_u32(0);

    let mut i = 0usize;
    let ptr = raw_rgba16f.as_ptr();
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n <= raw_rgba16f.len() / 4`, so `4 * 4 = 16` u16s are in bounds.
        unsafe {
            let rgba = vld4_u16(ptr.add(i * 4));
            #[cfg(target_feature = "fp16")]
            let ef = {
                let e: float32x4_t;
                core::arch::asm!(
                    "fcvtl {out:v}.4s, {inp:v}.4h",
                    inp = in(vreg) rgba.2,
                    out = lateout(vreg) e,
                    options(pure, nomem, nostack, preserves_flags),
                );
                let eu = vreinterpretq_u32_f32(e);
                let valid = vandq_u32(vcgtq_f32(e, zero_f), vcltq_u32(vandq_u32(eu, abs_mask), inf_bits));
                vreinterpretq_f32_u32(vandq_u32(eu, valid))
            };
            #[cfg(not(target_feature = "fp16"))]
            let ef = {
                let b32 = vmovl_u16(rgba.2);
                let exp = vandq_u32(vshrq_n_u32::<10>(b32), mask_exp);
                let mant = vandq_u32(b32, mask_mant);
                let is_neg = vandq_u32(b32, sign_mask);
                let is_zero_or_sub = vceqq_u32(exp, zero_u);
                let is_inf_or_nan = vceqq_u32(exp, exp_inf);
                let bad = vorrq_u32(vorrq_u32(is_zero_or_sub, is_inf_or_nan), vceqq_u32(is_neg, sign_mask));
                let normal = vorrq_u32(vshlq_n_u32::<23>(vaddq_u32(exp, exp_bias)), vshlq_n_u32::<13>(mant));
                let clean_u = vbslq_u32(bad, zero_u, normal);
                let e = vreinterpretq_f32_u32(clean_u);
                let pos_e = vbslq_u32(vcgtq_f32(e, zero_f), clean_u, zero_u);
                vreinterpretq_f32_u32(pos_e)
            };
            sum_v = vaddq_f32(sum_v, ef);
            let gt = vcgtq_f32(ef, thresh_f);
            high_v = vaddq_u32(high_v, vandq_u32(gt, one_u));
        }
        i += 4;
    }

    let mut sum = vaddvq_f32(sum_v);
    let mut high = vaddvq_u32(high_v);
    while i < n {
        let e = sanitize_err(fp16_to_f32_ftz(raw_rgba16f[i * 4 + 2]));
        sum += e;
        if e > K_CUT_HIGH_ERR {
            high += 1;
        }
        i += 1;
    }
    let mean = sum / (n as f32);
    let frac = (high as f32) / (n as f32);
    (mean, frac, mean > K_CUT_MEAN && frac > K_CUT_HIGH_FRAC)
}

#[inline]
pub fn eval_cut_fp16(raw_rgba16f: &[u16], count: usize) -> (f32, f32, bool) {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on AArch64 (`arm64-v8a`).
        unsafe { eval_cut_fp16_neon(raw_rgba16f, count) }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        eval_cut_fp16_scalar(raw_rgba16f, count)
    }
}

pub fn eval_cut_luma_u8_scalar(prev: &[u8], cur: &[u8], count: usize) -> (f32, bool) {
    let n = count.min(prev.len()).min(cur.len());
    if n == 0 {
        return (0.0, false);
    }
    let mut acc = 0u64;
    let mut high = 0u64;
    for i in 0..n {
        let d = prev[i].abs_diff(cur[i]);
        acc += d as u64;
        if d > K_LUMA_CUT_HIGH_DIFF_U8 {
            high += 1;
        }
    }
    let mean = (acc as f32) / (n as f32);
    let high_frac = (high as f32) / (n as f32);
    let is_cut = mean > K_LUMA_CUT_MEAN_U8
        || (mean > K_LUMA_CUT_SEC_MEAN_U8 && high_frac > K_LUMA_CUT_HIGH_FRAC);
    (mean, is_cut)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn eval_cut_luma_u8_neon(prev: &[u8], cur: &[u8], count: usize) -> (f32, bool) {
    let n = count.min(prev.len()).min(cur.len());
    if n == 0 {
        return (0.0, false);
    }
    let mut acc_v = vdupq_n_u32(0);
    let mut high_v = vdupq_n_u32(0);
    let thresh_v = vdupq_n_u8(K_LUMA_CUT_HIGH_DIFF_U8);
    let one_v = vdupq_n_u8(1);
    let mut i = 0usize;
    let p_ptr = prev.as_ptr();
    let c_ptr = cur.as_ptr();
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n <= min(prev.len(), cur.len())`.
        unsafe {
            let a = vld1q_u8(p_ptr.add(i));
            let b = vld1q_u8(c_ptr.add(i));
            let diff = vabdq_u8(a, b);
            let pair16 = vpaddlq_u8(diff);
            acc_v = vpadalq_u16(acc_v, pair16);
            let gt = vcgtq_u8(diff, thresh_v);
            let hit = vandq_u8(gt, one_v);
            let hit16 = vpaddlq_u8(hit);
            high_v = vpadalq_u16(high_v, hit16);
        }
        i += 16;
    }
    let mut acc = vaddvq_u32(acc_v) as u64;
    let mut high = vaddvq_u32(high_v) as u64;
    while i < n {
        let d = prev[i].abs_diff(cur[i]);
        acc += d as u64;
        if d > K_LUMA_CUT_HIGH_DIFF_U8 {
            high += 1;
        }
        i += 1;
    }
    let mean = (acc as f32) / (n as f32);
    let high_frac = (high as f32) / (n as f32);
    let is_cut = mean > K_LUMA_CUT_MEAN_U8
        || (mean > K_LUMA_CUT_SEC_MEAN_U8 && high_frac > K_LUMA_CUT_HIGH_FRAC);
    (mean, is_cut)
}

#[inline]
pub fn eval_cut_luma_u8(prev: &[u8], cur: &[u8], count: usize) -> (f32, bool) {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on AArch64 (`arm64-v8a`).
        unsafe { eval_cut_luma_u8_neon(prev, cur, count) }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        eval_cut_luma_u8_scalar(prev, cur, count)
    }
}

#[inline]
fn sanitize_vec(v: f32) -> f32 {
    if v.is_finite() { v } else { 0.0 }
}

/// Horizontal L1 flow divergence `|dx[x+1] - dx[x]| + |dy[x+1] - dy[x]|` over interleaved `f32` pairs.
pub fn eval_flow_divergence_scalar(flow_xy: &[f32], grid_w: usize, grid_h: usize) -> (f32, f32, bool) {
    if grid_w < 2 || grid_h == 0 || flow_xy.len() < grid_w * grid_h * 2 {
        return (0.0, 0.0, false);
    }
    let pairs_per_row = grid_w - 1;
    let total = pairs_per_row * grid_h;
    let mut sum = 0.0f32;
    let mut high = 0u32;
    for y in 0..grid_h {
        let row = y * grid_w * 2;
        for x in 0..pairs_per_row {
            let i0 = row + x * 2;
            let i1 = i0 + 2;
            let dx = (sanitize_vec(flow_xy[i1]) - sanitize_vec(flow_xy[i0])).abs();
            let dy = (sanitize_vec(flow_xy[i1 + 1]) - sanitize_vec(flow_xy[i0 + 1])).abs();
            let d = dx + dy;
            sum += d;
            if d > K_FLOW_DIV_THRESH {
                high += 1;
            }
        }
    }
    let mean = sum / (total as f32);
    let frac = (high as f32) / (total as f32);
    (mean, frac, frac > K_FLOW_DIV_HIGH_FRAC)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn eval_flow_divergence_neon(
    flow_xy: &[f32],
    grid_w: usize,
    grid_h: usize,
) -> (f32, f32, bool) {
    if grid_w < 2 || grid_h == 0 || flow_xy.len() < grid_w * grid_h * 2 {
        return (0.0, 0.0, false);
    }
    let pairs_per_row = grid_w - 1;
    let total = pairs_per_row * grid_h;
    let mut sum_v = vdupq_n_f32(0.0);
    let mut high_v = vdupq_n_u32(0);
    let thresh_v = vdupq_n_f32(K_FLOW_DIV_THRESH);
    let one_u = vdupq_n_u32(1);
    let mut sum_tail = 0.0f32;
    let mut high_tail = 0u32;

    let ptr = flow_xy.as_ptr();
    for y in 0..grid_h {
        let row = y * grid_w * 2;
        let mut x = 0usize;
        while x + 4 <= pairs_per_row {
            // SAFETY: `x + 4 <= grid_w - 1`, so loading 4 pairs at `x` and `x+1` reads up to
            // `(x + 5) * 2 <= grid_w * 2` floats within the row.
            unsafe {
                let a = vld2q_f32(ptr.add(row + x * 2));
                let b = vld2q_f32(ptr.add(row + (x + 1) * 2));
                let d = vaddq_f32(vabdq_f32(b.0, a.0), vabdq_f32(b.1, a.1));
                // Check finiteness by comparing `d == d` and `d < inf` via scalar fallback only if
                // needed; in practice hardware flow is finite, but guard NaN cleanly via `vcgtq`.
                let fin_mask = vcgtq_f32(vdupq_n_f32(1e30), d);
                let clean = vreinterpretq_f32_u32(vandq_u32(
                    core::arch::aarch64::vreinterpretq_u32_f32(d),
                    fin_mask,
                ));
                sum_v = vaddq_f32(sum_v, clean);
                let gt = vcgtq_f32(clean, thresh_v);
                high_v = vaddq_u32(high_v, vandq_u32(gt, one_u));
            }
            x += 4;
        }
        while x < pairs_per_row {
            let i0 = row + x * 2;
            let i1 = i0 + 2;
            let dx = (sanitize_vec(flow_xy[i1]) - sanitize_vec(flow_xy[i0])).abs();
            let dy = (sanitize_vec(flow_xy[i1 + 1]) - sanitize_vec(flow_xy[i0 + 1])).abs();
            let d = dx + dy;
            sum_tail += d;
            if d > K_FLOW_DIV_THRESH {
                high_tail += 1;
            }
            x += 1;
        }
    }

    let sum = vaddvq_f32(sum_v) + sum_tail;
    let high = vaddvq_u32(high_v) + high_tail;
    let mean = sum / (total as f32);
    let frac = (high as f32) / (total as f32);
    (mean, frac, frac > K_FLOW_DIV_HIGH_FRAC)
}

#[inline]
pub fn eval_flow_divergence(flow_xy: &[f32], grid_w: usize, grid_h: usize) -> (f32, f32, bool) {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on AArch64 (`arm64-v8a`).
        unsafe { eval_flow_divergence_neon(flow_xy, grid_w, grid_h) }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        eval_flow_divergence_scalar(flow_xy, grid_w, grid_h)
    }
}

#[allow(clippy::too_many_arguments)]
pub fn eval_cut_unified(
    raw_rgba16f: Option<&[u16]>,
    fp16_count: usize,
    prev_luma: Option<&[u8]>,
    cur_luma: Option<&[u8]>,
    luma_count: usize,
    flow_xy: Option<&[f32]>,
    grid_w: usize,
    grid_h: usize,
) -> CutMetrics {
    let mut m = CutMetrics::default();
    if let Some(raw) = raw_rgba16f {
        let (mean, frac, cut) = eval_cut_fp16(raw, fp16_count);
        m.fp16_mean_err = mean;
        m.fp16_high_frac = frac;
        if cut {
            m.reason_mask |= CUT_REASON_FP16_ERR;
        }
    }
    if let (Some(p), Some(c)) = (prev_luma, cur_luma) {
        let (mean, cut) = eval_cut_luma_u8(p, c, luma_count);
        m.luma_sad_mean = mean;
        if cut {
            m.reason_mask |= CUT_REASON_LUMA_SAD;
        }
    }
    if let Some(flow) = flow_xy {
        let (mean, frac, cut) = eval_flow_divergence(flow, grid_w, grid_h);
        m.flow_div_mean = mean;
        m.flow_div_high_frac = frac;
        if cut {
            m.reason_mask |= CUT_REASON_FLOW_DIV;
        }
    }
    m.is_cut = if m.reason_mask != 0 { 1 } else { 0 };
    m
}
