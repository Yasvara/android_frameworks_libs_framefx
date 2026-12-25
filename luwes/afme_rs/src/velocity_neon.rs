// SPDX-FileCopyrightText: IRedDragonICY
// SPDX-License-Identifier: LicenseRef-IRedDragonICY-NC-1.0

//! Velocity-buffer FP16 readback filtering (handwritten baseline ARMv8-A 128-bit NEON, strictly
//! 0 SVE/SVE2) and unit-snapping / 3-strike EMA adoption state machine (`luwes/vulkan.cpp`).

#[cfg(target_arch = "aarch64")]
use core::arch::aarch64::{
    vaddq_f32, vaddvq_u32, vandq_u32, vcgtq_f32, vcleq_f32, vdupq_n_f32, vdupq_n_u32, vld4_u16,
    vmulq_f32, vst1q_f32,
};
#[cfg(all(target_arch = "aarch64", not(target_feature = "fp16")))]
use core::arch::aarch64::{
    vbslq_u32, vceqq_u32, vmovl_u16, vorrq_u32, vreinterpretq_f32_u32, vshlq_n_u32, vshrq_n_u32,
};

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct VelocitySample {
    pub raw: [f32; 2],
    pub camera: [f32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct VelocityEncoding {
    pub bias: f32,
    pub scale: [f32; 2],
    pub residual: f32,
    pub inliers: f32,
    pub confidence: f32,
    pub kind: u8,
    pub _pad: [u8; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct VelocityFilterStats {
    pub err_sum: f64,
    pub out_count: usize,
    pub err_count: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct VelocityAdoptState {
    pub candidate: VelocityEncoding,
    pub last: VelocityEncoding,
    pub bias: f32,
    pub scale: [f32; 2],
    pub confidence: f32,
    pub fits: u32,
    pub adopted: u32,
    pub contradicted: u32,
    pub kind: u8,
    pub flipped: bool,
    pub candidate_flipped: bool,
    pub _pad: u8,
}

/// Exact IEEE-754 binary16 -> binary32 conversion (including subnormals, inf, NaN).
#[inline]
pub fn half_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let mut exp = ((h as u32) >> 10) & 0x1f;
    let mut man = (h as u32) & 0x3ff;
    let bits = if exp == 0 {
        if man == 0 {
            sign
        } else {
            exp = 127 - 15 + 1;
            while (man & 0x400) == 0 {
                man <<= 1;
                exp -= 1;
            }
            sign | (exp << 23) | ((man & 0x3ff) << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (man << 13)
    } else {
        sign | ((exp + 127 - 15) << 23) | (man << 13)
    };
    f32::from_bits(bits)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
unsafe fn fp16x4_to_f32x4_ftz(u: core::arch::aarch64::uint16x4_t) -> core::arch::aarch64::float32x4_t {
    #[cfg(target_feature = "fp16")]
    {
        let out: core::arch::aarch64::float32x4_t;
        core::arch::asm!(
            "fcvtl {out:v}.4s, {inp:v}.4h",
            inp = in(vreg) u,
            out = lateout(vreg) out,
            options(pure, nomem, nostack, preserves_flags),
        );
        return out;
    }
    #[cfg(not(target_feature = "fp16"))]
    {
        let w = vmovl_u16(u);
        let sign = vshlq_n_u32::<16>(vandq_u32(w, vdupq_n_u32(0x8000)));
        let exp = vandq_u32(vshrq_n_u32::<10>(w), vdupq_n_u32(0x1f));
        let mant = vandq_u32(w, vdupq_n_u32(0x03ff));
        let zero_mask = vceqq_u32(exp, vdupq_n_u32(0));
        let inf_mask = vceqq_u32(exp, vdupq_n_u32(31));
        let normal_bits = vorrq_u32(
            sign,
            vorrq_u32(
                vshlq_n_u32::<23>(core::arch::aarch64::vaddq_u32(exp, vdupq_n_u32(112))),
                vshlq_n_u32::<13>(mant),
            ),
        );
        let inf_bits = vorrq_u32(
            sign,
            vorrq_u32(vdupq_n_u32(0x7f80_0000), vshlq_n_u32::<13>(mant)),
        );
        let bits = vbslq_u32(zero_mask, sign, vbslq_u32(inf_mask, inf_bits, normal_bits));
        vreinterpretq_f32_u32(bits)
    }
}

pub fn filter_velocity_samples_scalar(
    raw: &[u16],
    field: &[u16],
    count: usize,
    level_to_frame: f32,
    out_straight: &mut [VelocitySample],
    out_flipped: &mut [VelocitySample],
) -> VelocityFilterStats {
    let n = count
        .min(raw.len() / 4)
        .min(field.len() / 4)
        .min(out_straight.len())
        .min(out_flipped.len());
    let mut err_sum = 0.0f64;
    let mut err_count = 0u32;
    let mut out_idx = 0usize;

    for i in 0..n {
        let base = i * 4;
        let err = half_to_f32(field[base + 2]);
        let still = half_to_f32(field[base + 3]);
        if still > 0.02 {
            err_sum += err as f64;
            err_count += 1;
        }
        if still <= 2.0 * err + 0.02 || err > 0.06 || !still.is_finite() || !err.is_finite() {
            continue;
        }
        let cam = [
            half_to_f32(field[base]) * level_to_frame,
            half_to_f32(field[base + 1]) * level_to_frame,
        ];
        out_straight[out_idx] = VelocitySample {
            raw: [half_to_f32(raw[base]), half_to_f32(raw[base + 1])],
            camera: cam,
        };
        out_flipped[out_idx] = VelocitySample {
            raw: [half_to_f32(raw[base + 2]), half_to_f32(raw[base + 3])],
            camera: cam,
        };
        out_idx += 1;
    }

    VelocityFilterStats {
        err_sum,
        out_count: out_idx,
        err_count,
        _pad: 0,
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn filter_velocity_samples_neon(
    raw: &[u16],
    field: &[u16],
    count: usize,
    level_to_frame: f32,
    out_straight: &mut [VelocitySample],
    out_flipped: &mut [VelocitySample],
) -> VelocityFilterStats {
    let n = count
        .min(raw.len() / 4)
        .min(field.len() / 4)
        .min(out_straight.len())
        .min(out_flipped.len());
    let mut err_sum = 0.0f64;
    let mut err_count = 0u32;
    let mut out_idx = 0usize;

    let c_002 = vdupq_n_f32(0.02);
    let c_006 = vdupq_n_f32(0.06);
    let c_2 = vdupq_n_f32(2.0);
    let ltf = vdupq_n_f32(level_to_frame);
    let one_u = vdupq_n_u32(1);

    let mut i = 0usize;
    let chunks4 = n & !3usize;
    while i < chunks4 {
        let f4 = vld4_u16(field.as_ptr().add(i * 4));
        let err_v = fp16x4_to_f32x4_ftz(f4.2);
        let still_v = fp16x4_to_f32x4_ftz(f4.3);

        let still_gt = vcgtq_f32(still_v, c_002);
        let still_cnt = vaddvq_u32(vandq_u32(still_gt, one_u));
        if still_cnt != 0 {
            let mut errs = [0.0f32; 4];
            let mut stills = [0.0f32; 4];
            vst1q_f32(errs.as_mut_ptr(), err_v);
            vst1q_f32(stills.as_mut_ptr(), still_v);
            for k in 0..4 {
                if stills[k] > 0.02 {
                    err_sum += errs[k] as f64;
                    err_count += 1;
                }
            }
        }

        // keep_mask = (still > 2.0 * err + 0.02) && (err <= 0.06)
        let rhs = vaddq_f32(vmulq_f32(c_2, err_v), c_002);
        let keep_v = vandq_u32(vcgtq_f32(still_v, rhs), vcleq_f32(err_v, c_006));
        let keep_cnt = vaddvq_u32(vandq_u32(keep_v, one_u));
        if keep_cnt != 0 {
            let fx_v = vmulq_f32(fp16x4_to_f32x4_ftz(f4.0), ltf);
            let fy_v = vmulq_f32(fp16x4_to_f32x4_ftz(f4.1), ltf);
            let r4 = vld4_u16(raw.as_ptr().add(i * 4));
            let rx0_v = fp16x4_to_f32x4_ftz(r4.0);
            let ry0_v = fp16x4_to_f32x4_ftz(r4.1);
            let rx1_v = fp16x4_to_f32x4_ftz(r4.2);
            let ry1_v = fp16x4_to_f32x4_ftz(r4.3);

            let mut km = [0u32; 4];
            core::arch::aarch64::vst1q_u32(km.as_mut_ptr(), keep_v);
            let mut fx = [0.0f32; 4];
            let mut fy = [0.0f32; 4];
            let mut rx0 = [0.0f32; 4];
            let mut ry0 = [0.0f32; 4];
            let mut rx1 = [0.0f32; 4];
            let mut ry1 = [0.0f32; 4];
            vst1q_f32(fx.as_mut_ptr(), fx_v);
            vst1q_f32(fy.as_mut_ptr(), fy_v);
            vst1q_f32(rx0.as_mut_ptr(), rx0_v);
            vst1q_f32(ry0.as_mut_ptr(), ry0_v);
            vst1q_f32(rx1.as_mut_ptr(), rx1_v);
            vst1q_f32(ry1.as_mut_ptr(), ry1_v);

            for k in 0..4 {
                if km[k] != 0 {
                    out_straight[out_idx] = VelocitySample {
                        raw: [rx0[k], ry0[k]],
                        camera: [fx[k], fy[k]],
                    };
                    out_flipped[out_idx] = VelocitySample {
                        raw: [rx1[k], ry1[k]],
                        camera: [fx[k], fy[k]],
                    };
                    out_idx += 1;
                }
            }
        }
        i += 4;
    }

    while i < n {
        let base = i * 4;
        let err = half_to_f32(field[base + 2]);
        let still = half_to_f32(field[base + 3]);
        if still > 0.02 {
            err_sum += err as f64;
            err_count += 1;
        }
        if still > 2.0 * err + 0.02 && err <= 0.06 {
            let cam = [
                half_to_f32(field[base]) * level_to_frame,
                half_to_f32(field[base + 1]) * level_to_frame,
            ];
            out_straight[out_idx] = VelocitySample {
                raw: [half_to_f32(raw[base]), half_to_f32(raw[base + 1])],
                camera: cam,
            };
            out_flipped[out_idx] = VelocitySample {
                raw: [half_to_f32(raw[base + 2]), half_to_f32(raw[base + 3])],
                camera: cam,
            };
            out_idx += 1;
        }
        i += 1;
    }

    VelocityFilterStats {
        err_sum,
        out_count: out_idx,
        err_count,
        _pad: 0,
    }
}

#[inline]
pub fn filter_velocity_samples(
    raw: &[u16],
    field: &[u16],
    count: usize,
    level_to_frame: f32,
    out_straight: &mut [VelocitySample],
    out_flipped: &mut [VelocitySample],
) -> VelocityFilterStats {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on all AArch64 targets.
        unsafe {
            filter_velocity_samples_neon(raw, field, count, level_to_frame, out_straight, out_flipped)
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        filter_velocity_samples_scalar(raw, field, count, level_to_frame, out_straight, out_flipped)
    }
}

/// Applies unit snapping, candidate agreement, EMA smoothing, and 3-strike contradiction drop.
/// Returns `true` when a fresh encoding was just adopted (caller should persist the profile).
pub fn adopt_velocity_fit(
    st: &mut VelocityAdoptState,
    a: &VelocityEncoding,
    b: &VelocityEncoding,
    extent_w: u32,
    extent_h: u32,
) -> bool {
    let flip = b.kind != 0 && (a.kind == 0 || b.confidence > a.confidence);
    let e = if flip { *b } else { *a };
    st.last = e;
    if e.kind == 0 {
        return false;
    }
    st.fits = st.fits.saturating_add(1);

    let mut snapped = e;
    let extents = [extent_w as f32, extent_h as f32];
    for (k, &extent) in extents.iter().enumerate() {
        if extent > 0.0 {
            for unit in [extent, 0.5 * extent] {
                if (e.scale[k].abs() / unit - 1.0).abs() <= 0.25 {
                    snapped.scale[k] = unit.copysign(e.scale[k]);
                    break;
                }
            }
        }
    }

    if !(e.confidence >= 0.25 && e.inliers >= 0.6) {
        return false;
    }

    let f2 = snapped;
    let c = st.candidate;
    let agrees = c.kind == f2.kind
        && st.candidate_flipped == flip
        && (c.bias - f2.bias).abs() < 0.01
        && (c.scale[0] - f2.scale[0]).abs() <= 0.2 * f2.scale[0].abs()
        && (c.scale[1] - f2.scale[1]).abs() <= 0.2 * f2.scale[1].abs();
    st.candidate = f2;
    st.candidate_flipped = flip;

    let mut save_fresh = false;
    if agrees {
        let fresh = st.kind == 0;
        st.kind = e.kind;
        st.flipped = flip;
        st.bias = f2.bias;
        for k in 0..2 {
            st.scale[k] = if fresh {
                0.5 * (c.scale[k] + f2.scale[k])
            } else {
                0.8 * st.scale[k] + 0.2 * f2.scale[k]
            };
        }
        st.confidence = if fresh {
            f2.confidence
        } else {
            0.8 * st.confidence + 0.2 * f2.confidence
        };
        st.adopted = st.adopted.saturating_add(1);
        save_fresh = fresh;
    }

    let same = st.kind == f2.kind
        && st.flipped == flip
        && (st.bias - f2.bias).abs() < 0.01
        && st.scale[0].is_sign_negative() == f2.scale[0].is_sign_negative()
        && st.scale[1].is_sign_negative() == f2.scale[1].is_sign_negative();
    if st.kind != 0 && !same {
        st.contradicted = st.contradicted.saturating_add(1);
        if st.contradicted >= 3 {
            st.kind = 0;
            st.contradicted = 0;
        }
    } else if same {
        st.contradicted = 0;
    }

    save_fresh
}
