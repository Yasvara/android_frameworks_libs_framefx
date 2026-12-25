// SPDX-FileCopyrightText: IRedDragonICY
// SPDX-License-Identifier: LicenseRef-IRedDragonICY-NC-1.0

//! Camera projection (`P`), view-projection (`P V`), and orthographic shadow-cascade light
//! matrix solver, including baseline ARMv8-A NEON (0 SVE/SVE2) SIMD projection scanning.

use std::collections::BTreeMap;

const K_ASPECT_TOLERANCE: f32 = 0.01;
const K_ABS_MASK: u32 = 0x7fff_ffff;
const K_ZERO_BITS: u32 = 0x3586_37bd; // 1e-6f
const K_INF_BITS: u32 = 0x7f80_0000; // +inf
const K_LIGHT_MAX_BITS: u32 = 0x4974_2400; // 1e6f

pub const DEPTH_REVERSED: u8 = 0;
pub const DEPTH_FORWARD: u8 = 1;
pub const DEPTH_FORWARD_GL: u8 = 2;

pub const LIGHT_TAKE_OVER: i32 = 15;
pub const LIGHT_HOLD: i32 = 120;

#[inline]
fn abs_bits(v: f32) -> u32 {
    v.to_bits() & K_ABS_MASK
}

#[inline]
fn is_zero(v: f32) -> bool {
    abs_bits(v) < K_ZERO_BITS
}

#[inline]
fn long_over_short(aspect: f32) -> f32 {
    if aspect >= 1.0 {
        aspect
    } else {
        1.0 / aspect
    }
}

#[inline]
fn log_key(v: f32) -> i32 {
    if v.is_infinite() {
        i32::MAX
    } else {
        (v.log2() * 1000.0).round() as i32
    }
}

#[inline]
fn dot3(a: &[f32], b: &[f32]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct Projection {
    pub sx: f32,
    pub sy: f32,
    pub jx: f32,
    pub jy: f32,
    pub a: f32,
    pub b: f32,
    pub w: f32,
    pub row_major: bool,
}

impl Projection {
    pub fn fov_y(&self) -> f32 {
        2.0 * (1.0 / self.sy.abs()).atan() * 180.0 / core::f32::consts::PI
    }

    pub fn aspect(&self) -> f32 {
        (self.sy / self.sx).abs()
    }

    pub fn planes(&self, range: u8) -> Option<(f32, f32)> {
        let c = if self.w < 0.0 { -self.a } else { self.a };
        let (n, f) = match range {
            DEPTH_REVERSED => (
                self.b / (1.0 - c),
                if is_zero(c) {
                    f32::INFINITY
                } else {
                    -self.b / c
                },
            ),
            DEPTH_FORWARD => {
                if is_zero(c) {
                    return None;
                }
                (
                    -self.b / c,
                    if is_zero(1.0 - c) {
                        f32::INFINITY
                    } else {
                        self.b / (1.0 - c)
                    },
                )
            }
            DEPTH_FORWARD_GL => (
                self.b / (-1.0 - c),
                if is_zero(1.0 - c) {
                    f32::INFINITY
                } else {
                    self.b / (1.0 - c)
                },
            ),
            _ => return None,
        };
        if !n.is_finite() || n <= 0.0 || f.is_nan() || f <= n {
            return None;
        }
        Some((n, f))
    }
}

#[inline]
fn as_projection_impl<const ROW_MAJOR: bool>(m: &[f32; 16]) -> Option<Projection> {
    let w = if ROW_MAJOR { m[14] } else { m[11] };
    if !(0.0..=1e-4).contains(&(w.abs() - 1.0).abs()) {
        return None;
    }
    let sx = m[0];
    let sy = m[5];
    let asx = sx.abs();
    let asy = sy.abs();
    if !((0.05..=50.0).contains(&asx) && (0.05..=50.0).contains(&asy)) {
        return None;
    }
    let b = if ROW_MAJOR { m[11] } else { m[14] };
    if abs_bits(b) < K_ZERO_BITS {
        return None;
    }
    let jx = if ROW_MAJOR { m[2] } else { m[8] };
    let jy = if ROW_MAJOR { m[6] } else { m[9] };
    if !(jx.abs() <= 0.5 && jy.abs() <= 0.5) {
        return None;
    }

    let mut max_z = abs_bits(m[1]).max(abs_bits(m[3]));
    max_z = max_z.max(abs_bits(m[4]).max(abs_bits(m[7])));
    max_z = max_z.max(abs_bits(m[12]).max(abs_bits(m[13])));
    max_z = max_z.max(abs_bits(m[15]));
    if ROW_MAJOR {
        max_z = max_z.max(abs_bits(m[8]).max(abs_bits(m[9])));
    } else {
        max_z = max_z.max(abs_bits(m[2]).max(abs_bits(m[6])));
    }
    if max_z >= K_ZERO_BITS {
        return None;
    }

    let a = m[10];
    if !(sx + sy + jx + jy + a + b).is_finite() {
        return None;
    }

    Some(Projection {
        sx,
        sy,
        jx,
        jy,
        a,
        b,
        w,
        row_major: ROW_MAJOR,
    })
}

pub fn as_projection(m: &[f32; 16], row_major: bool) -> Option<Projection> {
    if row_major {
        as_projection_impl::<true>(m)
    } else {
        as_projection_impl::<false>(m)
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct ViewProjection {
    pub m: [f32; 16],
    pub jx: f32,
    pub jy: f32,
    pub world: bool,
}

fn as_view_projection<const ROW_MAJOR: bool>(f: &[f32], aspect: f32) -> Option<ViewProjection> {
    let (w0, w1, w2) = if ROW_MAJOR {
        (f[12], f[13], f[14])
    } else {
        (f[3], f[7], f[11])
    };
    let ww = w0 * w0 + w1 * w1 + w2 * w2;
    if !(0.0..=0.02).contains(&(ww - 1.0).abs()) {
        return None;
    }
    let mut v = ViewProjection::default();
    if ROW_MAJOR {
        v.m.copy_from_slice(&f[..16]);
    } else {
        for r in 0..4 {
            for c in 0..4 {
                v.m[r * 4 + c] = f[c * 4 + r];
            }
        }
    }
    for &val in &v.m {
        if !val.is_finite() {
            return None;
        }
    }
    let x = &v.m[0..4];
    let y = &v.m[4..8];
    let w = &v.m[12..16];
    let inv_ww = 1.0 / ww;
    v.jx = dot3(x, w) * inv_ww;
    v.jy = dot3(y, w) * inv_ww;
    if v.jx.abs() > 0.05 || v.jy.abs() > 0.05 {
        return None;
    }
    let mut xs = [0.0f32; 3];
    let mut ys = [0.0f32; 3];
    for k in 0..3 {
        xs[k] = x[k] - v.jx * w[k];
        ys[k] = y[k] - v.jy * w[k];
    }
    let sx = dot3(&xs, &xs).sqrt();
    let sy = dot3(&ys, &ys).sqrt();
    if sx < 0.05 || sy < 0.05 {
        return None;
    }
    if (sy / sx / aspect - 1.0).abs() > 0.02 {
        return None;
    }
    if dot3(&xs, &ys).abs() > 0.01 * sx * sy {
        return None;
    }
    v.world = w[3].abs() > 1e-3 || x[3].abs() > 1e-3 || y[3].abs() > 1e-3;
    Some(v)
}

pub fn find_view_projection(blocks: &[&[f32]], aspect: f32) -> Option<ViewProjection> {
    struct Candidate {
        v: ViewProjection,
        blocks: i32,
        smallest: usize,
    }
    let mut found: Vec<Candidate> = Vec::new();
    let alike = |a: &ViewProjection, b: &ViewProjection| -> bool {
        for k in 0..16 {
            if (a.m[k] - b.m[k]).abs() > 1e-4 * a.m[k].abs().max(1.0) {
                return false;
            }
        }
        true
    };

    for &vals in blocks {
        let mut counted: Vec<usize> = Vec::new();
        let mut i = 0;

        #[cfg(target_arch = "aarch64")]
        {
            use core::arch::aarch64::*;
            // 4-way NEON pre-filter on `|ww - 1.0| <= 0.02` for both row-major and col-major.
            // Row-major w-row for offsets i, i+4, i+8, i+12 lives at vec4s starting at i+12.
            // Col-major w-row for offset i+4k is lane 3 of vec4s k, k+1, k+2 starting at i.
            // SAFETY: Baseline ARMv8-A NEON is mandatory on AArch64; bounds guarantee i+28 <= len.
            unsafe {
                let v_one = vdupq_n_f32(1.0);
                let v_tol = vdupq_n_f32(0.02);
                while i + 28 <= vals.len() {
                    let base = vals.as_ptr().add(i);
                    // Row-major: load 4 vec4s at i+12..i+28 -> .0=w0, .1=w1, .2=w2
                    let r = vld4q_f32(base.add(12));
                    let ww_row = vfmaq_f32(vfmaq_f32(vmulq_f32(r.0, r.0), r.1, r.1), r.2, r.2);
                    let ok_row = vcleq_f32(vabdq_f32(ww_row, v_one), v_tol);

                    // Col-major: lane 3 of vec4s at i..i+24 (6 vec4s: 0..6, all within i+28)
                    let c0 = vld4q_f32(base);
                    let w_lo = c0.3; // [f[3], f[7], f[11], f[15]]
                    let w4 = *base.add(19);
                    let w5 = *base.add(23);
                    let w_tail = vld1q_f32([w4, w5, 0.0, 0.0].as_ptr());
                    let cw0 = w_lo; // [v0, v1, v2, v3]
                    let cw1 = vextq_f32::<1>(w_lo, w_tail); // [v1, v2, v3, v4]
                    let cw2 = vextq_f32::<2>(w_lo, w_tail); // [v2, v3, v4, v5]
                    let ww_col = vfmaq_f32(vfmaq_f32(vmulq_f32(cw0, cw0), cw1, cw1), cw2, cw2);
                    let ok_col = vcleq_f32(vabdq_f32(ww_col, v_one), v_tol);

                    let ok = vorrq_u32(ok_row, ok_col);
                    let mask = vget_lane_u64(vreinterpret_u64_u16(vmovn_u32(ok)), 0);
                    if mask != 0 {
                        for k in 0..4usize {
                            if ((mask >> (k * 16)) & 0xffff) != 0 {
                                let off = i + k * 4;
                                let slice = &vals[off..off + 16];
                                let vp = as_view_projection::<false>(slice, aspect)
                                    .or_else(|| as_view_projection::<true>(slice, aspect));
                                if let Some(v) = vp {
                                    let at = found
                                        .iter()
                                        .position(|c| alike(&c.v, &v))
                                        .unwrap_or_else(|| {
                                            found.push(Candidate {
                                                v,
                                                blocks: 0,
                                                smallest: usize::MAX,
                                            });
                                            found.len() - 1
                                        });
                                    if !counted.contains(&at) {
                                        found[at].blocks += 1;
                                        found[at].smallest = found[at].smallest.min(vals.len());
                                        counted.push(at);
                                    }
                                }
                            }
                        }
                    }
                    i += 16;
                }
            }
        }

        while i + 16 <= vals.len() {
            let slice = &vals[i..i + 16];
            let vp = as_view_projection::<false>(slice, aspect)
                .or_else(|| as_view_projection::<true>(slice, aspect));
            if let Some(v) = vp {
                let at = found
                    .iter()
                    .position(|c| alike(&c.v, &v))
                    .unwrap_or_else(|| {
                        found.push(Candidate {
                            v,
                            blocks: 0,
                            smallest: usize::MAX,
                        });
                        found.len() - 1
                    });
                if !counted.contains(&at) {
                    found[at].blocks += 1;
                    found[at].smallest = found[at].smallest.min(vals.len());
                    counted.push(at);
                }
            }
            i += 4;
        }
    }

    let rank = |c: &Candidate| -> (bool, bool, i64, i32) {
        (c.v.world, c.blocks > 1, -(c.smallest as i64), c.blocks)
    };
    found.iter().max_by_key(|c| rank(c)).map(|c| c.v)
}

#[inline]
fn light_w3_ok(w3: f32) -> bool {
    let aw3 = w3.abs();
    (1e-3..=1e6).contains(&aw3)
}

fn as_light_matrix<const ROW_MAJOR: bool>(
    f: &[f32],
    eye: Option<&[f32; 3]>,
) -> Option<([f32; 3], [f32; 3], [f32; 16])> {
    let w3 = f[15];
    if !light_w3_ok(w3) {
        return None;
    }
    let (w0, w1, w2) = if ROW_MAJOR {
        (f[12], f[13], f[14])
    } else {
        (f[3], f[7], f[11])
    };
    if abs_bits(w0).max(abs_bits(w1).max(abs_bits(w2))) >= K_ZERO_BITS {
        return None;
    }
    let (x, y, z) = if ROW_MAJOR {
        (
            [f[0], f[1], f[2], f[3]],
            [f[4], f[5], f[6], f[7]],
            [f[8], f[9], f[10], f[11]],
        )
    } else {
        (
            [f[0], f[4], f[8], f[12]],
            [f[1], f[5], f[9], f[13]],
            [f[2], f[6], f[10], f[14]],
        )
    };
    let mut max_mag = 0u32;
    for k in 0..4 {
        max_mag = max_mag.max(abs_bits(x[k]).max(abs_bits(y[k]).max(abs_bits(z[k]))));
    }
    if max_mag > K_LIGHT_MAX_BITS {
        return None;
    }
    let xx = dot3(&x, &x);
    let yy = dot3(&y, &y);
    let zz = dot3(&z, &z);
    if xx < 1e-12 || yy < 1e-12 || zz < 1e-12 {
        return None;
    }
    if (xx - yy).abs() > 0.04 * xx || zz > 0.25 * xx {
        return None;
    }
    let along = |v: &[f32; 4], k: usize, len2: f32| v[k] * v[k] > 0.9999 * len2;
    if along(&x, 0, xx) && along(&y, 1, yy) && along(&z, 2, zz) {
        return None;
    }
    let dxy = dot3(&x, &y);
    let dxz = dot3(&x, &z);
    let dyz = dot3(&y, &z);
    if dxy * dxy > 1e-4 * xx * yy || dxz * dxz > 1e-4 * xx * zz || dyz * dyz > 1e-4 * yy * zz {
        return None;
    }
    if let Some(e) = eye {
        let cx = (dot3(&x, e) + x[3]) / w3;
        let cy = (dot3(&y, e) + y[3]) / w3;
        let cz = (dot3(&z, e) + z[3]) / w3;
        if !(cx.abs() <= 1.5 && cy.abs() <= 1.5 && cz.abs() <= 1.5) {
            return None;
        }
    }
    let sz = zz.sqrt();
    let inv = 1.0 / sz;
    let axis = [z[0] * inv, z[1] * inv, z[2] * inv];
    let scales = [xx.sqrt(), yy.sqrt(), sz];
    let mut m = [0.0f32; 16];
    m[0..4].copy_from_slice(&x);
    m[4..8].copy_from_slice(&y);
    m[8..12].copy_from_slice(&z);
    m[12] = w0;
    m[13] = w1;
    m[14] = w2;
    m[15] = w3;
    Some((axis, scales, m))
}

pub fn eye_of(vp: &[f32; 16]) -> Option<[f32; 3]> {
    let a = [
        [vp[0] as f64, vp[1] as f64, vp[2] as f64],
        [vp[4] as f64, vp[5] as f64, vp[6] as f64],
        [vp[12] as f64, vp[13] as f64, vp[14] as f64],
    ];
    let b = [-(vp[3] as f64), -(vp[7] as f64), -(vp[15] as f64)];
    let det3 = |m: &[[f64; 3]; 3]| -> f64 {
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    };
    let det = det3(&a);
    if !det.is_finite() || det.abs() < 1e-20 {
        return None;
    }
    let mut out = [0.0f32; 3];
    for k in 0..3 {
        let mut m = a;
        for r in 0..3 {
            m[r][k] = b[r];
        }
        out[k] = (det3(&m) / det) as f32;
    }
    Some(out)
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct LightMatrix {
    pub block: usize,
    pub offset: usize,
    pub scale: f32,
    pub tx: f32,
    pub ty: f32,
    pub tz: f32,
}

pub fn light_matrices(blocks: &[&[f32]]) -> Vec<LightMatrix> {
    let mut out = Vec::new();
    for (b, &v) in blocks.iter().enumerate() {
        let mut i = 0;
        #[cfg(target_arch = "aarch64")]
        {
            use core::arch::aarch64::*;
            const K_LIGHT_MIN_BITS: u32 = 0x3a83_126f; // 1e-3f
            // SAFETY: Baseline ARMv8-A NEON is mandatory on AArch64; i + 28 <= v.len() guarantees
            // 16 floats at v[i+12..i+28] are in-bounds.
            unsafe {
                let v_abs = vdupq_n_u32(K_ABS_MASK);
                let v_min = vdupq_n_u32(K_LIGHT_MIN_BITS);
                let v_span = vdupq_n_u32(K_LIGHT_MAX_BITS - K_LIGHT_MIN_BITS);
                while i + 28 <= v.len() {
                    let w3 = vld4q_u32((v.as_ptr() as *const u32).add(i + 12)).3;
                    let ok = vcleq_u32(vsubq_u32(vandq_u32(w3, v_abs), v_min), v_span);
                    let mask = vget_lane_u64(vreinterpret_u64_u16(vmovn_u32(ok)), 0);
                    if mask != 0 {
                        for k in 0..4usize {
                            if ((mask >> (k * 16)) & 0xffff) != 0 {
                                let off = i + k * 4;
                                let p = &v[off..off + 16];
                                if let Some((_axis, scales, m)) = as_light_matrix::<false>(p, None)
                                    .or_else(|| as_light_matrix::<true>(p, None))
                                {
                                    out.push(LightMatrix {
                                        block: b,
                                        offset: off,
                                        scale: scales[0],
                                        tx: m[3] / m[15],
                                        ty: m[7] / m[15],
                                        tz: m[11] / m[15],
                                    });
                                }
                            }
                        }
                    }
                    i += 16;
                }
            }
        }
        while i + 16 <= v.len() {
            let p = &v[i..i + 16];
            if light_w3_ok(p[15]) {
                if let Some((_axis, scales, m)) =
                    as_light_matrix::<false>(p, None).or_else(|| as_light_matrix::<true>(p, None))
                {
                    out.push(LightMatrix {
                        block: b,
                        offset: i,
                        scale: scales[0],
                        tx: m[3] / m[15],
                        ty: m[7] / m[15],
                        tz: m[11] / m[15],
                    });
                }
            }
            i += 4;
        }
    }
    out
}

pub fn find_light_direction(
    blocks: &[&[f32]],
    reversed: bool,
    eye: Option<&[f32; 3]>,
) -> Option<([f32; 3], [f32; 3], [f32; 16])> {
    struct Seen {
        axis: [f32; 3],
        scales: [f32; 3],
        m: [f32; 16],
    }
    let mut seen: Vec<Seen> = Vec::new();
    for &vals in blocks {
        let mut i = 0;
        #[cfg(target_arch = "aarch64")]
        {
            use core::arch::aarch64::*;
            const K_LIGHT_MIN_BITS: u32 = 0x3a83_126f; // 1e-3f
            // SAFETY: Baseline ARMv8-A NEON is mandatory on AArch64; i + 28 <= vals.len() guarantees
            // 16 floats at vals[i+12..i+28] are in-bounds.
            unsafe {
                let v_abs = vdupq_n_u32(K_ABS_MASK);
                let v_min = vdupq_n_u32(K_LIGHT_MIN_BITS);
                let v_span = vdupq_n_u32(K_LIGHT_MAX_BITS - K_LIGHT_MIN_BITS);
                while i + 28 <= vals.len() {
                    let w3 = vld4q_u32((vals.as_ptr() as *const u32).add(i + 12)).3;
                    let ok = vcleq_u32(vsubq_u32(vandq_u32(w3, v_abs), v_min), v_span);
                    let mask = vget_lane_u64(vreinterpret_u64_u16(vmovn_u32(ok)), 0);
                    if mask != 0 {
                        for k in 0..4usize {
                            if ((mask >> (k * 16)) & 0xffff) != 0 {
                                let off = i + k * 4;
                                let p = &vals[off..off + 16];
                                if let Some((axis, scales, m)) = as_light_matrix::<false>(p, eye)
                                    .or_else(|| as_light_matrix::<true>(p, eye))
                                {
                                    if !seen.iter().any(|s| dot3(&s.axis, &axis) > 0.999) {
                                        seen.push(Seen { axis, scales, m });
                                    }
                                }
                            }
                        }
                    }
                    i += 16;
                }
            }
        }
        while i + 16 <= vals.len() {
            let p = &vals[i..i + 16];
            if light_w3_ok(p[15]) {
                if let Some((axis, scales, m)) =
                    as_light_matrix::<false>(p, eye).or_else(|| as_light_matrix::<true>(p, eye))
                {
                    if !seen.iter().any(|s| dot3(&s.axis, &axis) > 0.999) {
                        seen.push(Seen { axis, scales, m });
                    }
                }
            }
            i += 4;
        }
    }
    let best = seen.iter().max_by(|a, b| a.scales[0].total_cmp(&b.scales[0]))?;
    let sign = if reversed { 1.0 } else { -1.0 };
    let out = [
        best.axis[0] * sign,
        best.axis[1] * sign,
        best.axis[2] * sign,
    ];
    Some((out, best.scales, best.m))
}

// --- ProjectionVote ---

#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct ProjectionHit {
    pub tag: u64,
    pub offset: usize,
}

struct SeenProjection {
    p: Projection,
    near: f32,
    far: f32,
    count: u32,
    hits: [ProjectionHit; 4],
    hit_count: u8,
}

#[derive(Default)]
pub struct ProjectionVote {
    seen: BTreeMap<(i32, i32, i32, i32), SeenProjection>,
    range: u8,
}

#[inline]
fn vec3_may_match(v: &[u32; 4]) -> bool {
    let a0 = v[0] & K_ABS_MASK;
    let a1 = v[1] & K_ABS_MASK;
    let a2 = v[2] & K_ABS_MASK;
    let a3 = v[3] & K_ABS_MASK;
    a0.max(a1.max(a3)) < K_ZERO_BITS && a2.wrapping_sub(K_ZERO_BITS) < (K_INF_BITS - K_ZERO_BITS)
}

impl ProjectionVote {
    pub fn new() -> Self {
        Self {
            seen: BTreeMap::new(),
            range: DEPTH_REVERSED,
        }
    }

    pub fn clear(&mut self) {
        self.seen.clear();
    }

    #[cold]
    #[inline(never)]
    fn check_at(
        &mut self,
        f: &[f32],
        i: usize,
        want: f32,
        range: u8,
        tag: u64,
        base_offset: usize,
    ) {
        let mat: &[f32; 16] = match f[i..i + 16].try_into() {
            Ok(m) => m,
            Err(_) => return,
        };
        let p = match as_projection_impl::<false>(mat).or_else(|| as_projection_impl::<true>(mat)) {
            Some(p) => p,
            None => return,
        };
        if (long_over_short(p.aspect()) / want - 1.0).abs() > K_ASPECT_TOLERANCE {
            return;
        }
        let (near, far) = match p.planes(range) {
            Some(nf) => nf,
            None => return,
        };
        let key = (
            (p.fov_y() * 10.0).round() as i32,
            (p.aspect() * 1000.0).round() as i32,
            log_key(near),
            log_key(far),
        );
        let entry = self.seen.entry(key).or_insert_with(|| SeenProjection {
            p,
            near,
            far,
            count: 0,
            hits: [ProjectionHit::default(); 4],
            hit_count: 0,
        });
        entry.p = p;
        entry.near = near;
        entry.far = far;
        entry.count += 1;
        if tag != 0 {
            let off = base_offset + i * core::mem::size_of::<f32>();
            for h in 0..entry.hit_count as usize {
                if entry.hits[h].tag == tag && entry.hits[h].offset == off {
                    return;
                }
            }
            if (entry.hit_count as usize) < entry.hits.len() {
                let idx = entry.hit_count as usize;
                entry.hits[idx] = ProjectionHit { tag, offset: off };
                entry.hit_count += 1;
            }
        }
    }

    #[inline(never)]
    pub fn scan(
        &mut self,
        f: &[f32],
        aspect: f32,
        range: u8,
        tag: u64,
        base_offset: usize,
    ) {
        if range != self.range {
            self.seen.clear();
            self.range = range;
        }
        if f.len() < 16 {
            return;
        }
        let want = long_over_short(aspect);
        let num_vecs = f.len() / 4;
        let mut j = 3usize;

        #[cfg(target_arch = "aarch64")]
        {
            use core::arch::aarch64::*;
            let base_ptr = f.as_ptr() as *const u32;
            while j < num_vecs && ((base_ptr as usize + j * 16) & 63) != 0 {
                // SAFETY: `j < num_vecs`, so `j * 4 + 4 <= f.len()`.
                let v = unsafe { *(base_ptr.add(j * 4) as *const [u32; 4]) };
                if vec3_may_match(&v) {
                    self.check_at(f, (j - 3) * 4, want, range, tag, base_offset);
                }
                j += 1;
            }
            // SAFETY: Baseline ARMv8-A NEON is mandatory on AArch64; pointers stay within `f`.
            unsafe {
                let v_abs_mask = vdupq_n_u32(K_ABS_MASK);
                let sub_arr = [0u32, 0, K_ZERO_BITS, 0];
                let lim_arr = [K_ZERO_BITS, K_ZERO_BITS, K_INF_BITS - K_ZERO_BITS, K_ZERO_BITS];
                let v_sub = vld1q_u32(sub_arr.as_ptr());
                let v_lim = vld1q_u32(lim_arr.as_ptr());
                while j + 4 <= num_vecs {
                    let p = base_ptr.add(j * 4);
                    let a0 = vandq_u32(vld1q_u32(p), v_abs_mask);
                    let a1 = vandq_u32(vld1q_u32(p.add(4)), v_abs_mask);
                    let a2 = vandq_u32(vld1q_u32(p.add(8)), v_abs_mask);
                    let a3 = vandq_u32(vld1q_u32(p.add(12)), v_abs_mask);

                    let ok0 = vcltq_u32(vsubq_u32(a0, v_sub), v_lim);
                    let ok1 = vcltq_u32(vsubq_u32(a1, v_sub), v_lim);
                    let ok2 = vcltq_u32(vsubq_u32(a2, v_sub), v_lim);
                    let ok3 = vcltq_u32(vsubq_u32(a3, v_sub), v_lim);

                    let hits = vpminq_u32(vpminq_u32(ok0, ok1), vpminq_u32(ok2, ok3));
                    let mask = vget_lane_u64(vreinterpret_u64_u16(vmovn_u32(hits)), 0);
                    if mask != 0 {
                        if (mask & 0xffff) != 0 {
                            self.check_at(f, (j - 3) * 4, want, range, tag, base_offset);
                        }
                        if ((mask >> 16) & 0xffff) != 0 {
                            self.check_at(f, (j - 2) * 4, want, range, tag, base_offset);
                        }
                        if ((mask >> 32) & 0xffff) != 0 {
                            self.check_at(f, (j - 1) * 4, want, range, tag, base_offset);
                        }
                        if (mask >> 48) != 0 {
                            self.check_at(f, j * 4, want, range, tag, base_offset);
                        }
                    }
                    j += 4;
                }
            }
        }

        while j < num_vecs {
            let idx = j * 4;
            let v = [
                f[idx].to_bits(),
                f[idx + 1].to_bits(),
                f[idx + 2].to_bits(),
                f[idx + 3].to_bits(),
            ];
            if vec3_may_match(&v) {
                self.check_at(f, (j - 3) * 4, want, range, tag, base_offset);
            }
            j += 1;
        }
    }

    pub fn best(&self) -> Option<(Projection, f32, f32, &[ProjectionHit])> {
        let mut top: Option<&SeenProjection> = None;
        for s in self.seen.values() {
            if top.is_none_or(|t| s.count > t.count) {
                top = Some(s);
            }
        }
        top.map(|t| (t.p, t.near, t.far, &t.hits[..t.hit_count as usize]))
    }
}

// --- LightVote ---

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct LightCascade {
    pub image: u64,
    pub matrix: [f32; 16],
    pub reversed: bool,
    pub flips_y: bool,
    pub scale: f32,
    pub frame: u64,
    pub region: [f32; 4],
}

impl Default for LightCascade {
    fn default() -> Self {
        Self {
            image: 0,
            matrix: [0.0; 16],
            reversed: false,
            flips_y: false,
            scale: 0.0,
            frame: 0,
            region: [0.0, 0.0, 1.0, 1.0],
        }
    }
}

#[derive(Clone, Default)]
struct LightEntry {
    axis: [f32; 3],
    scales: [f32; 3],
    draws: u64,
    maps: Vec<LightCascade>,
}

#[inline]
fn cascade_key(m: &LightCascade) -> (u64, i32, i32) {
    (
        m.image,
        (m.region[0] * 64.0).round() as i32,
        (m.region[1] * 64.0).round() as i32,
    )
}

#[derive(Default)]
pub struct LightVote {
    maps: BTreeMap<(u64, i32, i32), LightCascade>,
    frames: u64,
    frame: Vec<LightEntry>,
    far: Vec<LightEntry>,
    has: bool,
    current: LightEntry,
    challenger: LightEntry,
    wins: i32,
    missing: i32,
}

impl LightVote {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn frame_count(&self) -> u64 {
        self.frames
    }

    #[allow(clippy::too_many_arguments)]
    pub fn add(
        &mut self,
        blocks: &[&[f32]],
        reversed: bool,
        eye: Option<&[f32; 3]>,
        draws: u32,
        image: u64,
        flips_y: bool,
        region: Option<&[f32; 4]>,
    ) {
        let mut map = LightCascade {
            image,
            reversed,
            flips_y,
            region: region.copied().unwrap_or([0.0, 0.0, 1.0, 1.0]),
            ..LightCascade::default()
        };
        let found = find_light_direction(blocks, reversed, eye);
        let (axis, scales, matrix) = match found {
            Some(v) => v,
            None => {
                if eye.is_some() && image != 0 {
                    if let Some((axis, scales, matrix)) =
                        find_light_direction(blocks, reversed, None)
                    {
                        map.matrix = matrix;
                        map.scale = scales[0];
                        self.far.push(LightEntry {
                            axis,
                            scales: [0.0; 3],
                            draws: 0,
                            maps: vec![map],
                        });
                    }
                }
                return;
            }
        };
        map.matrix = matrix;
        map.scale = scales[0];
        let mut maps = Vec::new();
        if image != 0 {
            maps.push(map);
        }
        for seen in &mut self.frame {
            if dot3(&seen.axis, &axis) > 0.99 {
                seen.draws += draws as u64;
                seen.maps.extend_from_slice(&maps);
                if scales[0] > seen.scales[0] {
                    seen.axis = axis;
                    seen.scales = scales;
                }
                return;
            }
        }
        self.frame.push(LightEntry {
            axis,
            scales,
            draws: draws as u64,
            maps,
        });
    }

    pub fn settle(&mut self) -> Option<([f32; 3], [f32; 3])> {
        self.frames += 1;
        if self.frame.is_empty() {
            self.missing += 1;
            if self.missing > LIGHT_HOLD {
                self.has = false;
            }
        } else {
            self.missing = 0;
            let best_idx = self
                .frame
                .iter()
                .enumerate()
                .max_by_key(|(_, l)| l.draws)
                .map(|(idx, _)| idx)
                .unwrap();
            let best = self.frame.swap_remove(best_idx);
            self.frame.clear();
            let mut keep = false;
            if !self.has || dot3(&best.axis, &self.current.axis) > 0.99 {
                keep = true;
                self.has = true;
                self.wins = 0;
            } else {
                self.wins = if dot3(&best.axis, &self.challenger.axis) > 0.99 {
                    self.wins + 1
                } else {
                    1
                };
                self.challenger = best.clone();
                if self.wins >= LIGHT_TAKE_OVER {
                    keep = true;
                    self.maps.clear();
                    self.wins = 0;
                }
            }
            if keep {
                self.current = best;
                for mut m in self.current.maps.iter().copied() {
                    m.frame = self.frames;
                    self.maps.insert(cascade_key(&m), m);
                }
                for f in &self.far {
                    if dot3(&f.axis, &self.current.axis) < 0.999 {
                        continue;
                    }
                    if let Some(&mut_m) = f.maps.first() {
                        let mut m = mut_m;
                        m.frame = self.frames;
                        self.maps.insert(cascade_key(&m), m);
                    }
                }
            }
        }
        self.far.clear();
        let frames = self.frames;
        self.maps
            .retain(|_, m| frames.saturating_sub(m.frame) <= LIGHT_HOLD as u64);
        if !self.has {
            self.maps.clear();
            return None;
        }
        Some((self.current.axis, self.current.scales))
    }

    pub fn cascades(&self) -> Vec<LightCascade> {
        let mut out: Vec<LightCascade> = self.maps.values().copied().collect();
        out.sort_by(|a, b| b.scale.total_cmp(&a.scale));
        out
    }
}
