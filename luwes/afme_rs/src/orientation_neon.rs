// SPDX-FileCopyrightText: IRedDragonICY
// SPDX-License-Identifier: LicenseRef-IRedDragonICY-NC-1.0

//! Scene-vs-present RGBA8 thumbnail orientation matcher (`luwes/orientation.h`), accelerated
//! with handwritten baseline ARMv8-A 128-bit NEON (strictly 0 SVE/SVE2) and `#![no_std]`
//! zero-allocation stack scratch buffers.

#[cfg(target_arch = "aarch64")]
use core::arch::aarch64::{
    vabdq_f32, vaddq_f64, vaddvq_f64, vaddvq_u32, vandq_u32, vcleq_f32, vcvt_f64_f32, vcvtq_f32_u32,
    vdupq_n_f32, vdupq_n_f64, vdupq_n_u32, vextq_f32, vfmaq_f32, vget_high_f32, vget_high_u16,
    vget_high_u8, vget_low_f32, vget_low_u16, vget_low_u8, vld1q_f32, vld4q_u8, vmovl_u16,
    vmovl_u8, vmulq_f32, vrev64q_f32, vsqrtq_f64, vst1q_f32, vsubq_f32,
};

pub const K_SHOWN_SPREAD: f32 = 0.35;
pub const K_FLAT_SPREAD: f32 = 2.0;
pub const K_MAX_THUMB_PIXELS: usize = 64 * 32;

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ThumbVote {
    pub err: [u64; 4],
    pub shown: f32,
    pub flat: bool,
    pub _pad: [u8; 3],
}

impl Default for ThumbVote {
    fn default() -> Self {
        Self {
            err: [0; 4],
            shown: -1.0,
            flat: false,
            _pad: [0; 3],
        }
    }
}

#[inline]
pub(crate) fn sqrt_f64(x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    #[cfg(target_arch = "aarch64")]
    // SAFETY: `vsqrtq_f64` is baseline ARMv8-A NEON (FP/AdvSIMD).
    unsafe {
        let v = vdupq_n_f64(x);
        let r = vsqrtq_f64(v);
        core::arch::aarch64::vgetq_lane_f64::<0>(r)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        // Fast IEEE-754 bit initial guess + 5 Newton-Raphson iterations -> full f64 precision.
        let mut y = f64::from_bits((x.to_bits() >> 1) + (0x3ff0_0000_0000_0000u64 >> 1));
        for _ in 0..5 {
            y = 0.5 * (y + x / y);
        }
        y
    }
}

pub fn normalised_luma_scalar(rgba: &[u8], n: usize, out: &mut [f32]) -> bool {
    let n = n.min(out.len()).min(rgba.len() / 4);
    if n == 0 {
        return true;
    }
    let mut sum = 0.0f64;
    let mut sq = 0.0f64;
    for i in 0..n {
        let p = &rgba[i * 4..i * 4 + 4];
        let l = 0.299f32 * (p[0] as f32) + 0.587f32 * (p[1] as f32) + 0.114f32 * (p[2] as f32);
        out[i] = l;
        let ld = l as f64;
        sum += ld;
        sq += ld * ld;
    }
    let nf = n as f64;
    let mean = sum / nf;
    let var = sq / nf - mean * mean;
    let spread = sqrt_f64(if var > 0.0 { var } else { 0.0 });
    let flat = spread < (K_FLAT_SPREAD as f64);
    let scale = if flat { 0.0f32 } else { (1.0 / spread) as f32 };
    for v in &mut out[..n] {
        *v = ((*v as f64 - mean) as f32) * scale;
    }
    flat
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn normalised_luma_neon(rgba: &[u8], n: usize, out: &mut [f32]) -> bool {
    let n = n.min(out.len()).min(rgba.len() / 4);
    if n == 0 {
        return true;
    }
    let wr = vdupq_n_f32(0.299);
    let wg = vdupq_n_f32(0.587);
    let wb = vdupq_n_f32(0.114);
    let mut sum_v = vdupq_n_f64(0.0);
    let mut sq_v = vdupq_n_f64(0.0);

    let mut i = 0usize;
    let chunks16 = n & !15usize;
    while i < chunks16 {
        let px = vld4q_u8(rgba.as_ptr().add(i * 4));
        let r_lo = vmovl_u8(vget_low_u8(px.0));
        let r_hi = vmovl_u8(vget_high_u8(px.0));
        let g_lo = vmovl_u8(vget_low_u8(px.1));
        let g_hi = vmovl_u8(vget_high_u8(px.1));
        let b_lo = vmovl_u8(vget_low_u8(px.2));
        let b_hi = vmovl_u8(vget_high_u8(px.2));

        let quads = [
            (
                vcvtq_f32_u32(vmovl_u16(vget_low_u16(r_lo))),
                vcvtq_f32_u32(vmovl_u16(vget_low_u16(g_lo))),
                vcvtq_f32_u32(vmovl_u16(vget_low_u16(b_lo))),
            ),
            (
                vcvtq_f32_u32(vmovl_u16(vget_high_u16(r_lo))),
                vcvtq_f32_u32(vmovl_u16(vget_high_u16(g_lo))),
                vcvtq_f32_u32(vmovl_u16(vget_high_u16(b_lo))),
            ),
            (
                vcvtq_f32_u32(vmovl_u16(vget_low_u16(r_hi))),
                vcvtq_f32_u32(vmovl_u16(vget_low_u16(g_hi))),
                vcvtq_f32_u32(vmovl_u16(vget_low_u16(b_hi))),
            ),
            (
                vcvtq_f32_u32(vmovl_u16(vget_high_u16(r_hi))),
                vcvtq_f32_u32(vmovl_u16(vget_high_u16(g_hi))),
                vcvtq_f32_u32(vmovl_u16(vget_high_u16(b_hi))),
            ),
        ];

        for (q, (rf, gf, bf)) in quads.iter().enumerate() {
            let l = vfmaq_f32(vfmaq_f32(vmulq_f32(wr, *rf), wg, *gf), wb, *bf);
            vst1q_f32(out.as_mut_ptr().add(i + q * 4), l);
            let lo = vcvt_f64_f32(vget_low_f32(l));
            let hi = vcvt_f64_f32(vget_high_f32(l));
            sum_v = vaddq_f64(sum_v, vaddq_f64(lo, hi));
            sq_v = vaddq_f64(sq_v, vaddq_f64(core::arch::aarch64::vmulq_f64(lo, lo), core::arch::aarch64::vmulq_f64(hi, hi)));
        }
        i += 16;
    }

    let mut sum = vaddvq_f64(sum_v);
    let mut sq = vaddvq_f64(sq_v);
    while i < n {
        let p = &rgba[i * 4..i * 4 + 4];
        let l = 0.299f32 * (p[0] as f32) + 0.587f32 * (p[1] as f32) + 0.114f32 * (p[2] as f32);
        out[i] = l;
        let ld = l as f64;
        sum += ld;
        sq += ld * ld;
        i += 1;
    }

    let nf = n as f64;
    let mean = sum / nf;
    let var = sq / nf - mean * mean;
    let spread = sqrt_f64(if var > 0.0 { var } else { 0.0 });
    let flat = spread < (K_FLAT_SPREAD as f64);
    let scale = if flat { 0.0f32 } else { (1.0 / spread) as f32 };
    let mean_f = vdupq_n_f32(mean as f32);
    let scale_v = vdupq_n_f32(scale);

    let mut j = 0usize;
    let chunks4 = n & !3usize;
    while j < chunks4 {
        let v = vld1q_f32(out.as_ptr().add(j));
        let norm = vmulq_f32(vsubq_f32(v, mean_f), scale_v);
        vst1q_f32(out.as_mut_ptr().add(j), norm);
        j += 4;
    }
    while j < n {
        out[j] = ((out[j] as f64 - mean) as f32) * scale;
        j += 1;
    }
    flat
}

#[inline]
pub fn normalised_luma(rgba: &[u8], n: usize, out: &mut [f32]) -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on all AArch64 targets.
        unsafe { normalised_luma_neon(rgba, n, out) }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        normalised_luma_scalar(rgba, n, out)
    }
}

pub fn compare_thumbs_scalar(
    w: usize,
    h: usize,
    real: &[u8],
    scene: &[u8],
    current: i32,
) -> ThumbVote {
    let n = w.saturating_mul(h);
    if n == 0 || n > K_MAX_THUMB_PIXELS || real.len() < n * 4 || scene.len() < n * 4 {
        return ThumbVote {
            flat: true,
            ..ThumbVote::default()
        };
    }
    let mut a = [0.0f32; K_MAX_THUMB_PIXELS];
    let mut b = [0.0f32; K_MAX_THUMB_PIXELS];
    let flat_a = normalised_luma_scalar(real, n, &mut a[..n]);
    let flat_b = normalised_luma_scalar(scene, n, &mut b[..n]);
    let mut v = ThumbVote {
        flat: flat_a || flat_b,
        ..ThumbVote::default()
    };
    if flat_a && !flat_b && current >= 0 {
        v.shown = 0.0;
    }
    if v.flat {
        return v;
    }
    let mut err = [0.0f64; 4];
    let mut shown = 0u32;
    for y in 0..h {
        let fy = h - 1 - y;
        for x in 0..w {
            let fx = w - 1 - x;
            let pa = a[y * w + x];
            let d0 = (pa - b[y * w + x]).abs();
            let d1 = (pa - b[fy * w + x]).abs();
            let d2 = (pa - b[y * w + fx]).abs();
            let d3 = (pa - b[fy * w + fx]).abs();
            err[0] += d0 as f64;
            err[1] += d1 as f64;
            err[2] += d2 as f64;
            err[3] += d3 as f64;
            let dc = match current {
                0 => d0,
                1 => d1,
                2 => d2,
                3 => d3,
                _ => f32::INFINITY,
            };
            if dc <= K_SHOWN_SPREAD {
                shown += 1;
            }
        }
    }
    for (dst, &e) in v.err.iter_mut().zip(err.iter()) {
        *dst = (e * 1000.0) as u64;
    }
    if current >= 0 {
        v.shown = (shown as f32) / (n as f32);
    }
    v
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn compare_thumbs_neon(
    w: usize,
    h: usize,
    real: &[u8],
    scene: &[u8],
    current: i32,
) -> ThumbVote {
    let n = w.saturating_mul(h);
    if n == 0 || n > K_MAX_THUMB_PIXELS || real.len() < n * 4 || scene.len() < n * 4 {
        return ThumbVote {
            flat: true,
            ..ThumbVote::default()
        };
    }
    let mut a = [0.0f32; K_MAX_THUMB_PIXELS];
    let mut b = [0.0f32; K_MAX_THUMB_PIXELS];
    let flat_a = normalised_luma_neon(real, n, &mut a[..n]);
    let flat_b = normalised_luma_neon(scene, n, &mut b[..n]);
    let mut v = ThumbVote {
        flat: flat_a || flat_b,
        ..ThumbVote::default()
    };
    if flat_a && !flat_b && current >= 0 {
        v.shown = 0.0;
    }
    if v.flat {
        return v;
    }

    let mut err_v = [vdupq_n_f64(0.0); 4];
    let mut shown_v = vdupq_n_u32(0);
    let thresh_v = vdupq_n_f32(K_SHOWN_SPREAD);
    let one_u = vdupq_n_u32(1);
    let mut err_tail = [0.0f64; 4];
    let mut shown_tail = 0u32;

    let w4 = w & !3usize;
    for y in 0..h {
        let fy = h - 1 - y;
        let row_a = y * w;
        let row_b0 = y * w;
        let row_b1 = fy * w;

        let mut x = 0usize;
        while x < w4 {
            let pa = vld1q_f32(a.as_ptr().add(row_a + x));
            let b0 = vld1q_f32(b.as_ptr().add(row_b0 + x));
            let b1 = vld1q_f32(b.as_ptr().add(row_b1 + x));
            let rx = w - 4 - x;
            let b2_raw = vld1q_f32(b.as_ptr().add(row_b0 + rx));
            let b3_raw = vld1q_f32(b.as_ptr().add(row_b1 + rx));
            // Reverse 4 f32 lanes: [0,1,2,3] -> rev64 [1,0,3,2] -> ext<2> [3,2,1,0].
            let b2_r = vrev64q_f32(b2_raw);
            let b2 = vextq_f32::<2>(b2_r, b2_r);
            let b3_r = vrev64q_f32(b3_raw);
            let b3 = vextq_f32::<2>(b3_r, b3_r);

            let d0 = vabdq_f32(pa, b0);
            let d1 = vabdq_f32(pa, b1);
            let d2 = vabdq_f32(pa, b2);
            let d3 = vabdq_f32(pa, b3);

            err_v[0] = vaddq_f64(
                err_v[0],
                vaddq_f64(vcvt_f64_f32(vget_low_f32(d0)), vcvt_f64_f32(vget_high_f32(d0))),
            );
            err_v[1] = vaddq_f64(
                err_v[1],
                vaddq_f64(vcvt_f64_f32(vget_low_f32(d1)), vcvt_f64_f32(vget_high_f32(d1))),
            );
            err_v[2] = vaddq_f64(
                err_v[2],
                vaddq_f64(vcvt_f64_f32(vget_low_f32(d2)), vcvt_f64_f32(vget_high_f32(d2))),
            );
            err_v[3] = vaddq_f64(
                err_v[3],
                vaddq_f64(vcvt_f64_f32(vget_low_f32(d3)), vcvt_f64_f32(vget_high_f32(d3))),
            );

            if (0..4).contains(&current) {
                let dc = match current {
                    0 => d0,
                    1 => d1,
                    2 => d2,
                    _ => d3,
                };
                let mask = vcleq_f32(dc, thresh_v);
                shown_v = core::arch::aarch64::vaddq_u32(shown_v, vandq_u32(mask, one_u));
            }
            x += 4;
        }
        while x < w {
            let fx = w - 1 - x;
            let pa = a[row_a + x];
            let d0 = (pa - b[row_b0 + x]).abs();
            let d1 = (pa - b[row_b1 + x]).abs();
            let d2 = (pa - b[row_b0 + fx]).abs();
            let d3 = (pa - b[row_b1 + fx]).abs();
            err_tail[0] += d0 as f64;
            err_tail[1] += d1 as f64;
            err_tail[2] += d2 as f64;
            err_tail[3] += d3 as f64;
            let dc = match current {
                0 => d0,
                1 => d1,
                2 => d2,
                3 => d3,
                _ => f32::INFINITY,
            };
            if dc <= K_SHOWN_SPREAD {
                shown_tail += 1;
            }
            x += 1;
        }
    }

    for o in 0..4 {
        let total = vaddvq_f64(err_v[o]) + err_tail[o];
        v.err[o] = (total * 1000.0) as u64;
    }
    if current >= 0 {
        let shown = vaddvq_u32(shown_v) + shown_tail;
        v.shown = (shown as f32) / (n as f32);
    }
    v
}

#[inline]
pub fn compare_thumbs(
    w: usize,
    h: usize,
    real: &[u8],
    scene: &[u8],
    current: i32,
) -> ThumbVote {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on all AArch64 targets.
        unsafe { compare_thumbs_neon(w, h, real, scene, current) }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        compare_thumbs_scalar(w, h, real, scene, current)
    }
}

/// Returns the winning flip (`0..4`) when `err[best] * 10 < second * 6`, else `-1`.
pub fn vote_of(v: &ThumbVote) -> i32 {
    if v.flat {
        return -1;
    }
    let mut best = 0usize;
    for o in 1..4 {
        if v.err[o] < v.err[best] {
            best = o;
        }
    }
    let mut second = u64::MAX;
    for o in 0..4 {
        if o != best && v.err[o] < second {
            second = v.err[o];
        }
    }
    if v.err[best].saturating_mul(10) < second.saturating_mul(6) {
        best as i32
    } else {
        -1
    }
}
