// SPDX-FileCopyrightText: IRedDragonICY
// SPDX-License-Identifier: LicenseRef-IRedDragonICY-NC-1.0

//! Handwritten AArch64 NEON (strictly 0 SVE/SVE2) scene-cut evaluators:
//! 1. FP16 motion-error grid cut evaluator (`eval_cut_fp16`) for compute-shader motion path.
//! 2. 8-bit coarse luma SAD cut evaluator (`eval_cut_luma_u8`) for hardware `VK_NV_optical_flow`.

pub const K_CUT_MEAN: f32 = 0.14;
pub const K_CUT_HIGH_ERR: f32 = 0.22;
pub const K_CUT_HIGH_FRAC: f32 = 0.60;

/// Coarse luma mean absolute difference threshold (out of 255) for hardware OFE scene cuts.
/// ~36 / 255 = 0.141 normalized luma difference across the entire frame.
pub const K_LUMA_CUT_MEAN_U8: f32 = 36.0;

/// Exact IEEE-754 binary16 -> binary32 scalar conversion (no `std::ldexp`, no heap).
#[inline]
pub fn fp16_to_f32_scalar(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let mant = (h & 0x03ff) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let shift = mant.leading_zeros() - 21; // 1..=10
            let norm_mant = (mant << shift) & 0x03ff;
            let norm_exp = (127 - 14) - shift;
            sign | (norm_exp << 23) | (norm_mant << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (mant << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

/// Scalar reference implementation (used on x86_64 host and for NEON parity tests).
pub fn eval_cut_fp16_scalar(raw_rgba16f: &[u16], count: usize) -> bool {
    if count == 0 || raw_rgba16f.len() < count * 4 {
        return false;
    }
    let mut sum = 0.0f32;
    let mut high = 0usize;
    for i in 0..count {
        let e = fp16_to_f32_scalar(raw_rgba16f[i * 4 + 2]);
        let e_clean = if e.is_finite() && e > 0.0 { e } else { 0.0 };
        sum += e_clean;
        if e_clean > K_CUT_HIGH_ERR {
            high += 1;
        }
    }
    let inv = 1.0f32 / (count as f32);
    (sum * inv) > K_CUT_MEAN || (high as f32 * inv) > K_CUT_HIGH_FRAC
}

/// Baseline ARMv8-A NEON implementation (strictly 0 SVE/SVE2, no +fp16 required).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn eval_cut_fp16_neon(raw_rgba16f: *const u16, count: usize) -> bool {
    use core::arch::aarch64::*;

    if count == 0 || raw_rgba16f.is_null() {
        return false;
    }

    let mut sum_v = vdupq_n_f32(0.0);
    let mut high_v = vdupq_n_u32(0);

    let mask_exp = vdupq_n_u32(0x1f);
    let mask_mant = vdupq_n_u32(0x03ff);
    let exp_bias = vdupq_n_u32(127 - 15);
    let zero_u = vdupq_n_u32(0);
    let max_exp_u = vdupq_n_u32(31);
    let zero_f = vdupq_n_f32(0.0);
    let thresh_v = vdupq_n_f32(K_CUT_HIGH_ERR);
    let one_u = vdupq_n_u32(1);

    let mut i = 0usize;
    let vec_end = count & !3usize;

    while i < vec_end {
        // SAFETY: caller guarantees `raw_rgba16f` has at least `count * 4` valid u16 elements.
        let px = unsafe { vld4_u16(raw_rgba16f.add(i * 4)) };
        let h = vmovl_u16(px.2);

        let sign = vshrq_n_u32(h, 15);
        let exp = vandq_u32(vshrq_n_u32(h, 10), mask_exp);
        let mant = vandq_u32(h, mask_mant);

        let is_pos_normal = vandq_u32(
            vceqq_u32(sign, zero_u),
            vandq_u32(
                vmvnq_u32(vceqq_u32(exp, zero_u)),
                vmvnq_u32(vceqq_u32(exp, max_exp_u)),
            ),
        );

        let f32_bits = vorrq_u32(vshlq_n_u32(vaddq_u32(exp, exp_bias), 23), vshlq_n_u32(mant, 13));
        let clean_bits = vbslq_u32(is_pos_normal, f32_bits, zero_u);
        let err = vmaxq_f32(vreinterpretq_f32_u32(clean_bits), zero_f);

        sum_v = vaddq_f32(sum_v, err);
        let gt = vcgtq_f32(err, thresh_v);
        high_v = vaddq_u32(high_v, vandq_u32(gt, one_u));

        i += 4;
    }

    let mut sum = vaddvq_f32(sum_v);
    let mut high = vaddvq_u32(high_v) as usize;

    while i < count {
        // SAFETY: `i < count` so `i * 4 + 2 < count * 4`.
        let h = unsafe { *raw_rgba16f.add(i * 4 + 2) };
        let e = fp16_to_f32_scalar(h);
        let e_clean = if e.is_finite() && e > 0.0 { e } else { 0.0 };
        sum += e_clean;
        if e_clean > K_CUT_HIGH_ERR {
            high += 1;
        }
        i += 1;
    }

    let inv = 1.0f32 / (count as f32);
    (sum * inv) > K_CUT_MEAN || (high as f32 * inv) > K_CUT_HIGH_FRAC
}

#[inline]
pub fn eval_cut_fp16(raw_rgba16f: &[u16], count: usize) -> bool {
    if count == 0 || raw_rgba16f.len() < count * 4 {
        return false;
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: slice length >= count * 4 verified above; baseline ARMv8-A NEON is mandatory.
        unsafe { eval_cut_fp16_neon(raw_rgba16f.as_ptr(), count) }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        eval_cut_fp16_scalar(raw_rgba16f, count)
    }
}

/// Scalar 8-bit coarse luma SAD cut detector.
pub fn eval_cut_luma_u8_scalar(prev: &[u8], cur: &[u8], count: usize) -> bool {
    if count == 0 || prev.len() < count || cur.len() < count {
        return false;
    }
    let mut sum = 0u64;
    for i in 0..count {
        sum += prev[i].abs_diff(cur[i]) as u64;
    }
    (sum as f32) / (count as f32) > K_LUMA_CUT_MEAN_U8
}

/// Baseline ARMv8-A NEON 8-bit coarse luma SAD cut detector (strictly 0 SVE/SVE2).
/// Processes 16 pixels per loop iteration using `vabdq_u8` + `vpaddlq_u8` + `vpadalq_u16`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn eval_cut_luma_u8_neon(prev: *const u8, cur: *const u8, count: usize) -> bool {
    use core::arch::aarch64::*;

    if count == 0 || prev.is_null() || cur.is_null() {
        return false;
    }

    let mut acc_u32 = vdupq_n_u32(0);
    let mut i = 0usize;
    let vec_end = count & !15usize;

    while i < vec_end {
        // SAFETY: caller guarantees `prev` and `cur` have at least `count` bytes.
        let a = unsafe { vld1q_u8(prev.add(i)) };
        let b = unsafe { vld1q_u8(cur.add(i)) };
        let diff = vabdq_u8(a, b);
        let sum16 = vpaddlq_u8(diff);
        acc_u32 = vpadalq_u16(acc_u32, sum16);
        i += 16;
    }

    let mut sum = vaddvq_u32(acc_u32) as u64;
    while i < count {
        // SAFETY: `i < count`.
        let a = unsafe { *prev.add(i) };
        let b = unsafe { *cur.add(i) };
        sum += a.abs_diff(b) as u64;
        i += 1;
    }

    (sum as f32) / (count as f32) > K_LUMA_CUT_MEAN_U8
}

#[inline]
pub fn eval_cut_luma_u8(prev: &[u8], cur: &[u8], count: usize) -> bool {
    if count == 0 || prev.len() < count || cur.len() < count {
        return false;
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: both slices verified to have length >= count.
        unsafe { eval_cut_luma_u8_neon(prev.as_ptr(), cur.as_ptr(), count) }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        eval_cut_luma_u8_scalar(prev, cur, count)
    }
}
