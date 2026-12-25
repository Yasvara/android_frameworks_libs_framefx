// SPDX-FileCopyrightText: IRedDragonICY
// SPDX-License-Identifier: LicenseRef-IRedDragonICY-NC-1.0

//! Double-precision camera basis & relative-camera transforms (`luwes/vulkan.cpp`):
//! `camera_axes`, `toward_eye`, and `relative_camera`. `#![no_std]` zero-alloc.

use crate::orientation_neon::sqrt_f64;

/// Computes the camera's right-handed world axes from a row-major view-projection matrix:
/// `z` against view direction (`-vp[12..15]`), `x` along clip `x` (`vp[0..3]`) Gram-Schmidt
/// orthonormalised against `z`, `y = z × x`, written column-major into `out`.
pub fn camera_axes(vp: &[f32; 16], out: &mut [f32; 16]) {
    let mut z = [-(vp[12] as f64), -(vp[13] as f64), -(vp[14] as f64)];
    let mut x = [vp[0] as f64, vp[1] as f64, vp[2] as f64];

    let normalize = |v: &mut [f64; 3]| {
        let l = sqrt_f64(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
        if l > 0.0 {
            v[0] /= l;
            v[1] /= l;
            v[2] /= l;
        }
    };

    normalize(&mut z);
    let xz = x[0] * z[0] + x[1] * z[1] + x[2] * z[2];
    x[0] -= xz * z[0];
    x[1] -= xz * z[1];
    x[2] -= xz * z[2];
    normalize(&mut x);

    let y = [
        z[1] * x[2] - z[2] * x[1],
        z[2] * x[0] - z[0] * x[2],
        z[0] * x[1] - z[1] * x[0],
    ];

    *out = [0.0f32; 16];
    for k in 0..3 {
        out[k] = x[k] as f32;
        out[4 + k] = y[k] as f32;
        out[8 + k] = z[k] as f32;
    }
    out[15] = 1.0;
}

/// Computes `vp * T(eye)` in `f64` from row-major `vp` (`clip = vp * world`) and writes it
/// column-major into `out` as GLSL expects.
pub fn toward_eye(vp: &[f32; 16], eye: &[f64; 3], out: &mut [f32; 16]) {
    for r in 0..4 {
        for c in 0..4 {
            let mut w = vp[r * 4 + c] as f64;
            if c == 3 {
                w += (vp[r * 4] as f64) * eye[0]
                    + (vp[r * 4 + 1] as f64) * eye[1]
                    + (vp[r * 4 + 2] as f64) * eye[2];
            }
            out[c * 4 + r] = w as f32;
        }
    }
}

/// Inverts row-major `vp` in `f64` by cofactors, extracts the camera eye (`inv * (0,0,1,0)^T`),
/// and writes camera-relative `inverse = T(-eye) * inv` and `view_projection = vp * T(eye)` in
/// column-major order. Returns `false` if `vp` is singular or non-finite.
pub fn relative_camera(
    vp: &[f32; 16],
    inverse: &mut [f32; 16],
    view_projection: &mut [f32; 16],
    eye: &mut [f64; 3],
) -> bool {
    let mut m = [0.0f64; 16];
    for i in 0..16 {
        m[i] = vp[i] as f64;
    }

    let mut inv = [0.0f64; 16];
    inv[0] = m[5] * m[10] * m[15] - m[5] * m[11] * m[14] - m[9] * m[6] * m[15]
        + m[9] * m[7] * m[14]
        + m[13] * m[6] * m[11]
        - m[13] * m[7] * m[10];
    inv[4] = -m[4] * m[10] * m[15] + m[4] * m[11] * m[14] + m[8] * m[6] * m[15]
        - m[8] * m[7] * m[14]
        - m[12] * m[6] * m[11]
        + m[12] * m[7] * m[10];
    inv[8] = m[4] * m[9] * m[15] - m[4] * m[11] * m[13] - m[8] * m[5] * m[15]
        + m[8] * m[7] * m[13]
        + m[12] * m[5] * m[11]
        - m[12] * m[7] * m[9];
    inv[12] = -m[4] * m[9] * m[14] + m[4] * m[10] * m[13] + m[8] * m[5] * m[14]
        - m[8] * m[6] * m[13]
        - m[12] * m[5] * m[10]
        + m[12] * m[6] * m[9];

    inv[1] = -m[1] * m[10] * m[15] + m[1] * m[11] * m[14] + m[9] * m[2] * m[15]
        - m[9] * m[3] * m[14]
        - m[13] * m[2] * m[11]
        + m[13] * m[3] * m[10];
    inv[5] = m[0] * m[10] * m[15] - m[0] * m[11] * m[14] - m[8] * m[2] * m[15]
        + m[8] * m[3] * m[14]
        + m[12] * m[2] * m[11]
        - m[12] * m[3] * m[10];
    inv[9] = -m[0] * m[9] * m[15] + m[0] * m[11] * m[13] + m[8] * m[1] * m[15]
        - m[8] * m[3] * m[13]
        - m[12] * m[1] * m[11]
        + m[12] * m[3] * m[9];
    inv[13] = m[0] * m[9] * m[14] - m[0] * m[10] * m[13] - m[8] * m[1] * m[14]
        + m[8] * m[2] * m[13]
        + m[12] * m[1] * m[10]
        - m[12] * m[2] * m[9];

    inv[2] = m[1] * m[6] * m[15] - m[1] * m[7] * m[14] - m[5] * m[2] * m[15]
        + m[5] * m[3] * m[14]
        + m[13] * m[2] * m[7]
        - m[13] * m[3] * m[6];
    inv[6] = -m[0] * m[6] * m[15] + m[0] * m[7] * m[14] + m[4] * m[2] * m[15]
        - m[4] * m[3] * m[14]
        - m[12] * m[2] * m[7]
        + m[12] * m[3] * m[6];
    inv[10] = m[0] * m[5] * m[15] - m[0] * m[7] * m[13] - m[4] * m[1] * m[15]
        + m[4] * m[3] * m[13]
        + m[12] * m[1] * m[7]
        - m[12] * m[3] * m[5];
    inv[14] = -m[0] * m[5] * m[14] + m[0] * m[6] * m[13] + m[4] * m[1] * m[14]
        - m[4] * m[2] * m[13]
        - m[12] * m[1] * m[6]
        + m[12] * m[2] * m[5];

    inv[3] = -m[1] * m[6] * m[11] + m[1] * m[7] * m[10] + m[5] * m[2] * m[11]
        - m[5] * m[3] * m[10]
        - m[9] * m[2] * m[7]
        + m[9] * m[3] * m[6];
    inv[7] = m[0] * m[6] * m[11] - m[0] * m[7] * m[10] - m[4] * m[2] * m[11]
        + m[4] * m[3] * m[10]
        + m[8] * m[2] * m[7]
        - m[8] * m[3] * m[6];
    inv[11] = -m[0] * m[5] * m[11] + m[0] * m[7] * m[9] + m[4] * m[1] * m[11]
        - m[4] * m[3] * m[9]
        - m[8] * m[1] * m[7]
        + m[8] * m[3] * m[5];
    inv[15] = m[0] * m[5] * m[10] - m[0] * m[6] * m[9] - m[4] * m[1] * m[10]
        + m[4] * m[2] * m[9]
        + m[8] * m[1] * m[6]
        - m[8] * m[2] * m[5];

    let det = m[0] * inv[0] + m[1] * inv[4] + m[2] * inv[8] + m[3] * inv[12];
    if !det.is_finite() || det.abs() < 1e-30 {
        return false;
    }
    for v in &mut inv {
        *v /= det;
    }

    let (hx, hy, hz, hw) = (inv[2], inv[6], inv[10], inv[14]);
    *eye = [0.0, 0.0, 0.0];
    if hw.abs() > 1e-12 {
        eye[0] = hx / hw;
        eye[1] = hy / hw;
        eye[2] = hz / hw;
    }

    for r in 0..4 {
        for c in 0..4 {
            let mut v = inv[r * 4 + c];
            if r < 3 {
                v -= eye[r] * inv[12 + c];
            }
            inverse[c * 4 + r] = v as f32;
        }
    }
    toward_eye(vp, eye, view_projection);
    true
}
