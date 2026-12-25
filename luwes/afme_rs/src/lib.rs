// SPDX-FileCopyrightText: IRedDragonICY
// SPDX-License-Identifier: LicenseRef-IRedDragonICY-NC-1.0

//! Clean-room AFME core crate (`libframefx_afme_rs`): `#![no_std]`, zero-alloc hot paths,
//! handwritten baseline ARMv8-A NEON (strictly 0 SVE/SVE2), shared by Game (`luwes/`) and
//! Video (`video/`).

#![no_std]

pub mod camera;
pub mod cut_neon;
pub mod ffi;
pub mod matrix_neon;
pub mod orientation_neon;
pub mod params;
pub mod session;
pub mod velocity_neon;

#[cfg(test)]
extern crate std;

#[cfg(test)]
mod tests {
    use std::vec::Vec;

    use crate::cut_neon::{
        eval_cut_fp16, eval_cut_fp16_scalar, eval_cut_luma_u8, eval_cut_luma_u8_scalar,
        eval_cut_unified, eval_flow_divergence, eval_flow_divergence_scalar, CUT_REASON_FLOW_DIV,
        CUT_REASON_FP16_ERR, CUT_REASON_LUMA_SAD,
    };
    use crate::matrix_neon::{
        compute_reprojection_delta, invert_mat4x4, invert_mat4x4_scalar, mul_mat4x4,
        mul_mat4x4_scalar, unjitter_vp, unjitter_vp_scalar, K_CUT_NDC,
    };
    use crate::params::{
        pack_flow_params, pack_warp_push_constants, OF_FLAG_IS_CUT, OF_MODE_EXTRAPOLATE,
        OF_MODE_INTERPOLATE,
    };
    use crate::session::{
        align_up_u32, OfSessionConfig, OfSessionState, OF_GRID_4X4_BIT, OF_GRID_8X8_BIT,
        OF_PERF_FAST, OF_PERF_MEDIUM, OF_PERF_SLOW, OF_PHASE_FALLBACK_COMPUTE,
        OF_PHASE_FALLBACK_REJECTED, OF_PHASE_HW_ACTIVE, OF_REJECT_DRIVER_ERROR,
        OF_REJECT_OVER_BUDGET, OF_REJECT_SIZE_TOO_SMALL,
    };

    #[test]
    fn matrix_invert_identity_and_perspective_roundtrip() {
        let id = [
            1.0, 0.0, 0.0, 0.0, //
            0.0, 1.0, 0.0, 0.0, //
            0.0, 0.0, 1.0, 0.0, //
            0.0, 0.0, 0.0, 1.0, //
        ];
        let mut inv = [0.0f32; 16];
        assert!(invert_mat4x4(&id, &mut inv).is_some());
        for i in 0..16 {
            assert!((inv[i] - id[i]).abs() < 1e-6);
        }

        // Reversed-infinite perspective (fovY=45 deg, aspect=1662/768, near=0.25) * rigid view.
        let f = 1.0f32 / (core::f32::consts::FRAC_PI_8).tan();
        let aspect = 1662.0f32 / 768.0f32;
        let near = 0.25f32;
        let proj = [
            f / aspect, 0.0, 0.0, 0.0, //
            0.0, f, 0.0, 0.0, //
            0.0, 0.0, 0.0, near, //
            0.0, 0.0, -1.0, 0.0, //
        ];
        let angle = 0.37f32;
        let (s, c) = (angle.sin(), angle.cos());
        let view = [
            c, 0.0, s, 12.5, //
            0.0, 1.0, 0.0, -3.2, //
            -s, 0.0, c, -48.0, //
            0.0, 0.0, 0.0, 1.0, //
        ];
        let mut vp = [0.0f32; 16];
        mul_mat4x4(&proj, &view, &mut vp);

        let mut vp_inv = [0.0f32; 16];
        let mut vp_inv_scalar = [0.0f32; 16];
        assert!(invert_mat4x4(&vp, &mut vp_inv).is_some());
        assert!(invert_mat4x4_scalar(&vp, &mut vp_inv_scalar).is_some());

        let mut prod = [0.0f32; 16];
        mul_mat4x4(&vp, &vp_inv, &mut prod);
        for i in 0..16 {
            assert!(
                (prod[i] - id[i]).abs() < 1e-4,
                "prod[{i}] = {}, expected {}",
                prod[i],
                id[i]
            );
            assert!((vp_inv[i] - vp_inv_scalar[i]).abs() < 1e-5);
        }
    }

    #[test]
    fn matrix_singular_and_nan_rejected() {
        let zero = [0.0f32; 16];
        let mut out = [0.0f32; 16];
        assert!(invert_mat4x4(&zero, &mut out).is_none());

        // Rank-3 duplicate row.
        let dup = [
            1.0, 2.0, 3.0, 4.0, //
            1.0, 2.0, 3.0, 4.0, //
            0.0, 1.0, 0.0, 0.0, //
            0.0, 0.0, 0.0, 1.0, //
        ];
        assert!(invert_mat4x4(&dup, &mut out).is_none());

        let mut with_nan = [
            1.0, 0.0, 0.0, 0.0, //
            0.0, 1.0, 0.0, 0.0, //
            0.0, 0.0, 1.0, 0.0, //
            0.0, 0.0, 0.0, 1.0, //
        ];
        with_nan[5] = f32::NAN;
        assert!(invert_mat4x4(&with_nan, &mut out).is_none());
    }

    #[test]
    fn matrix_unjitter_and_reprojection_parity() {
        let vp = [
            1.5, 0.1, 0.0, 0.2, //
            0.0, 2.0, 0.1, -0.3, //
            0.0, 0.0, 0.0, 0.25, //
            0.0, 0.0, -1.0, 0.0, //
        ];
        let j = [0.0025f32, -0.004f32];
        let mut u1 = [0.0f32; 16];
        let mut u2 = [0.0f32; 16];
        unjitter_vp(&vp, j, &mut u1);
        unjitter_vp_scalar(&vp, j, &mut u2);
        for i in 0..16 {
            assert!((u1[i] - u2[i]).abs() < 1e-6);
        }

        let mut mul1 = [0.0f32; 16];
        let mut mul2 = [0.0f32; 16];
        mul_mat4x4(&vp, &u1, &mut mul1);
        mul_mat4x4_scalar(&vp, &u2, &mut mul2);
        for i in 0..16 {
            assert!((mul1[i] - mul2[i]).abs() < 1e-5);
        }

        // Still camera (prev unjittered == cur unjittered) -> zero shift, no cut.
        let r = compute_reprojection_delta(&u1, &vp, [0.0, 0.0], j, K_CUT_NDC);
        assert_eq!(r.valid, 1);
        assert_eq!(r.cut, 0);
        assert!(r.centre_shift_ndc < 1e-4);
    }

    #[test]
    fn session_grid_alignment_budget_stepdown_and_recovery() {
        assert_eq!(align_up_u32(1280, 8), 1280);
        assert_eq!(align_up_u32(1281, 8), 1288);
        assert_eq!(align_up_u32(721, 4), 724);

        let mut cfg = OfSessionConfig {
            input_width: 1281,
            input_height: 721,
            min_width: 64,
            min_height: 64,
            max_width: 2048,
            max_height: 2048,
            grid_size: 4,
            perf_level: OF_PERF_SLOW as u32,
            target_budget_ns: 2_000_000, // 2 ms
            fallback_streak_limit: 2,
            recover_streak_limit: 3,
            supported_grids_mask: OF_GRID_4X4_BIT | OF_GRID_8X8_BIT,
            is_video: 0,
            _pad: [0; 3],
        };

        let mut st = OfSessionState::default();
        let d0 = st.configure(&cfg);
        assert_eq!(d0.use_hw_ofe, 1);
        assert_eq!(d0.recreate_session, 1);
        assert_eq!(d0.grid_size, 4);
        assert_eq!(d0.aligned_width, 1284);
        assert_eq!(d0.grid_width, 321);

        // Over-budget streak steps perf: SLOW -> MEDIUM -> FAST -> grid 8x8 -> COMPUTE fallback.
        let mut d = st.observe_frame_time(&cfg, 3_000_000);
        assert_eq!(d.recreate_session, 0);
        d = st.observe_frame_time(&cfg, 3_000_000);
        assert_eq!(d.perf_level, OF_PERF_MEDIUM);
        assert_eq!(d.recreate_session, 1);

        let _ = st.observe_frame_time(&cfg, 3_000_000);
        d = st.observe_frame_time(&cfg, 3_000_000);
        assert_eq!(d.perf_level, OF_PERF_FAST);

        let _ = st.observe_frame_time(&cfg, 3_000_000);
        d = st.observe_frame_time(&cfg, 3_000_000);
        assert_eq!(d.grid_size, 8);
        assert_eq!(d.aligned_width, 1288);

        let _ = st.observe_frame_time(&cfg, 3_000_000);
        d = st.observe_frame_time(&cfg, 3_000_000);
        assert_eq!(d.use_hw_ofe, 0);
        assert_eq!(d.phase, OF_PHASE_FALLBACK_COMPUTE);
        assert_eq!(d.reject_reason, OF_REJECT_OVER_BUDGET);

        // Sustained low frame times recover back to HW_ACTIVE.
        for _ in 0..25 {
            d = st.observe_frame_time(&cfg, 500_000);
            if d.phase == OF_PHASE_HW_ACTIVE {
                break;
            }
        }
        assert_eq!(d.phase, OF_PHASE_HW_ACTIVE);
        assert_eq!(d.use_hw_ofe, 1);

        // Size below min_width rejected immediately.
        cfg.input_width = 32;
        let rej = st.configure(&cfg);
        assert_eq!(rej.phase, OF_PHASE_FALLBACK_REJECTED);
        assert_eq!(rej.reject_reason, OF_REJECT_SIZE_TOO_SMALL);

        // Driver error rejection.
        let derr = st.on_driver_reject(OF_REJECT_DRIVER_ERROR);
        assert_eq!(derr.use_hw_ofe, 0);
        assert_eq!(derr.reject_reason, OF_REJECT_DRIVER_ERROR);
    }

    #[test]
    fn params_sanitization_and_modes() {
        let fp = pack_flow_params(
            1280,
            720,
            160,
            90,
            8,
            f32::NAN,
            -1.0,
            99.0,
            0.0,
            1.5,
            -0.5,
            0.5,
            0,
        );
        assert!((fp.flow_scale[0] - 1.0).abs() < 1e-6);
        assert!((fp.smooth_sigma - 0.005).abs() < 1e-6);
        assert!((fp.dilation_radius - 3.0).abs() < 1e-6);
        assert!((fp.depth_weight - 1.0).abs() < 1e-6);
        assert!((fp.velocity_weight - 0.0).abs() < 1e-6);

        let wp_int = pack_warp_push_constants(
            0.25,
            OF_MODE_INTERPOLATE,
            1280,
            720,
            [0.01, -0.01],
            [0.0, 0.0],
            0.9,
            0.4,
            0,
        );
        assert!((wp_int.phase - 0.25).abs() < 1e-6);
        assert!((wp_int.inv_phase - 0.75).abs() < 1e-6);

        let wp_ext = pack_warp_push_constants(
            0.5,
            OF_MODE_EXTRAPOLATE,
            1280,
            720,
            [0.0, 0.0],
            [0.0, 0.0],
            0.9,
            0.4,
            OF_FLAG_IS_CUT,
        );
        assert!((wp_ext.inv_phase + 0.5).abs() < 1e-6);
        assert_eq!(wp_ext.flow_trust, 0.0);
    }

    #[test]
    fn cut_fp16_luma_and_flow_divergence_parity() {
        // 0x3800 = 0.5f16 (> 0.22), 0x2c00 = 0.0625f16, 0x0001 = subnormal, 0x7e00 = NaN
        for &count in &[0usize, 1, 3, 4, 5, 19, 67] {
            let mut buf = Vec::with_capacity(count * 4);
            for i in 0..count {
                let b = match i % 5 {
                    0 => 0x3800u16,
                    1 => 0x3400u16, // 0.25
                    2 => 0x3600u16, // 0.375
                    3 => 0x0001u16, // subnormal -> FTZ 0.0
                    _ => 0x7e00u16, // NaN -> 0.0
                };
                buf.extend_from_slice(&[0u16, 0, b, 0]);
            }
            let (m1, f1, c1) = eval_cut_fp16(&buf, count);
            let (m2, f2, c2) = eval_cut_fp16_scalar(&buf, count);
            assert_eq!(c1, c2);
            assert!((m1 - m2).abs() < 1e-5);
            assert!((f1 - f2).abs() < 1e-5);
        }

        // Luma u8 boundaries: mean > 32.0 || (mean > 20.0 && frac(|a - b| > 22) > 0.65).
        for &count in &[0usize, 1, 15, 16, 17, 99, 1024] {
            let prev = std::vec![10u8; count];
            let cur_22 = std::vec![32u8; count];
            let (mn, cn) = eval_cut_luma_u8(&prev, &cur_22, count);
            let (ms, cs) = eval_cut_luma_u8_scalar(&prev, &cur_22, count);
            assert_eq!(mn.to_bits(), ms.to_bits());
            assert_eq!(cn, cs);
            assert!(!cn);

            let cur_23 = std::vec![33u8; count];
            let (mn, cn) = eval_cut_luma_u8(&prev, &cur_23, count);
            let (ms, cs) = eval_cut_luma_u8_scalar(&prev, &cur_23, count);
            assert_eq!(mn.to_bits(), ms.to_bits());
            assert_eq!(cn, cs);
            if count > 0 {
                assert!(cn);
            }

            let cur_mix: Vec<u8> = (0..count).map(|i| ((i * 37 + 13) % 256) as u8).collect();
            let (mn, cn) = eval_cut_luma_u8(&prev, &cur_mix, count);
            let (ms, cs) = eval_cut_luma_u8_scalar(&prev, &cur_mix, count);
            assert_eq!(mn.to_bits(), ms.to_bits());
            assert_eq!(cn, cs);
        }

        // Isolated primary threshold (mean > 32.0) with high_frac == 0.50 (<= 0.65).
        for &count in &[16usize, 1024] {
            let prev = std::vec![10u8; count];
            let mut cur_no = std::vec![10u8; count];
            cur_no[..(count / 2)].fill(74);
            let mut cur_yes = cur_no.clone();
            cur_yes[0] = 75;
            assert!(!eval_cut_luma_u8(&prev, &cur_no, count).1);
            assert!(eval_cut_luma_u8(&prev, &cur_yes, count).1);
        }

        // Isolated secondary threshold (mean > 20.0 && high_frac > 0.65) on count = 100.
        let prev = std::vec![10u8; 100];
        let mut cur_frac_no = std::vec![10u8; 100];
        cur_frac_no[..65].fill(45);
        let mut cur_frac_yes = cur_frac_no.clone();
        cur_frac_yes[65] = 45;
        assert!(!eval_cut_luma_u8(&prev, &cur_frac_no, 100).1);
        assert!(eval_cut_luma_u8(&prev, &cur_frac_yes, 100).1);

        // Flow divergence: uniform -> no cut; alternating +/-20 -> cut.
        let uniform = std::vec![4.0f32; 9 * 5 * 2];
        assert!(!eval_flow_divergence(&uniform, 9, 5).2);

        let mut chaos = Vec::with_capacity(9 * 5 * 2);
        for y in 0..5 {
            for x in 0..9 {
                let s = if (x + y) % 2 == 0 { 20.0f32 } else { -20.0f32 };
                chaos.push(s);
                chaos.push(-s);
            }
        }
        let d1 = eval_flow_divergence(&chaos, 9, 5);
        let d2 = eval_flow_divergence_scalar(&chaos, 9, 5);
        assert_eq!(d1.2, d2.2);
        assert!(d1.2);
        assert!((d1.0 - d2.0).abs() < 1e-5);

        // Unified check triggers all 3 reason bits.
        let high_fp16 = [0u16, 0, 0x3800, 0, 0, 0, 0x3800, 0, 0, 0, 0x3800, 0, 0, 0, 0x3800, 0];
        let p_luma = [0u8; 32];
        let c_luma = [100u8; 32];
        let metrics = eval_cut_unified(
            Some(&high_fp16),
            4,
            Some(&p_luma),
            Some(&c_luma),
            32,
            Some(&chaos),
            9,
            5,
        );
        assert_eq!(metrics.is_cut, 1);
        assert_eq!(
            metrics.reason_mask,
            CUT_REASON_FP16_ERR | CUT_REASON_LUMA_SAD | CUT_REASON_FLOW_DIV
        );
    }

    #[test]
    fn orientation_thumb_compare_and_vote_parity() {
        use crate::orientation_neon::{compare_thumbs, compare_thumbs_scalar, vote_of};
        const W: usize = 64;
        const H: usize = 32;
        let mut real = std::vec![0u8; W * H * 4];
        let mut scene_flipy = std::vec![0u8; W * H * 4];
        for y in 0..H {
            for x in 0..W {
                let r = ((x * 4) & 0xff) as u8;
                let g = ((y * 8) & 0xff) as u8;
                let b = (((x + y) * 3) & 0xff) as u8;
                let i = (y * W + x) * 4;
                real[i] = r;
                real[i + 1] = g;
                real[i + 2] = b;
                real[i + 3] = 255;
                let fy = H - 1 - y;
                let j = (fy * W + x) * 4;
                scene_flipy[j] = r;
                scene_flipy[j + 1] = g;
                scene_flipy[j + 2] = b;
                scene_flipy[j + 3] = 255;
            }
        }
        let v1 = compare_thumbs(W, H, &real, &scene_flipy, 1);
        let v2 = compare_thumbs_scalar(W, H, &real, &scene_flipy, 1);
        assert!(!v1.flat);
        assert_eq!(vote_of(&v1), 1);
        assert_eq!(vote_of(&v2), 1);
        assert!((v1.shown - 1.0).abs() < 1e-4);
        assert!((v1.shown - v2.shown).abs() < 1e-4);
        assert_eq!(v1.err[1], 0);
    }

    #[test]
    fn camera_axes_and_relative_camera_roundtrip() {
        use crate::camera::{camera_axes, relative_camera};
        let f = 1.0f32 / (core::f32::consts::FRAC_PI_8).tan();
        let vp = [
            f / 1.5, 0.0, 0.0, -(f / 1.5) * 10.0, //
            0.0, f, 0.0, -f * 5.0, //
            0.0, 0.0, 0.0, 0.25, //
            0.0, 0.0, -1.0, 20.0, //
        ];
        let mut axes = [0.0f32; 16];
        camera_axes(&vp, &mut axes);
        assert!((axes[0] - 1.0).abs() < 1e-5);
        assert!((axes[5] - 1.0).abs() < 1e-5);
        assert!((axes[10] - 1.0).abs() < 1e-5);
        assert_eq!(axes[15], 1.0);

        let mut inv = [0.0f32; 16];
        let mut vp_rel = [0.0f32; 16];
        let mut eye = [0.0f64; 3];
        assert!(relative_camera(&vp, &mut inv, &mut vp_rel, &mut eye));
        assert!((eye[0] - 10.0).abs() < 1e-4);
        assert!((eye[1] - 5.0).abs() < 1e-4);
        assert!((eye[2] - 20.0).abs() < 1e-4);
    }

    #[test]
    fn velocity_filter_and_adoption_state_machine() {
        use crate::velocity_neon::{
            adopt_velocity_fit, filter_velocity_samples, filter_velocity_samples_scalar,
            half_to_f32, VelocityAdoptState, VelocityEncoding, VelocitySample,
        };
        assert!((half_to_f32(0x3c00) - 1.0).abs() < 1e-6);
        assert!((half_to_f32(0x3800) - 0.5).abs() < 1e-6);
        assert_eq!(half_to_f32(0x0000), 0.0);

        let mut raw = [0u16; 32];
        let mut field = [0u16; 32];
        for i in 0..8 {
            raw[i * 4] = 0x3800;
            raw[i * 4 + 1] = 0x3c00;
            field[i * 4] = 0x3c00;
            field[i * 4 + 1] = 0x4000;
            field[i * 4 + 2] = 0x211f;
            field[i * 4 + 3] = 0x3800;
        }
        let mut s1 = [VelocitySample::default(); 8];
        let mut f1 = [VelocitySample::default(); 8];
        let mut s2 = [VelocitySample::default(); 8];
        let mut f2 = [VelocitySample::default(); 8];
        let st1 = filter_velocity_samples(&raw, &field, 8, 4.0, &mut s1, &mut f1);
        let st2 = filter_velocity_samples_scalar(&raw, &field, 8, 4.0, &mut s2, &mut f2);
        assert_eq!(st1.out_count, 8);
        assert_eq!(st1.out_count, st2.out_count);
        assert_eq!(st1.err_count, st2.err_count);

        let mut adopt = VelocityAdoptState::default();
        let fit = VelocityEncoding {
            bias: 0.0,
            scale: [1900.0, -1070.0],
            residual: 0.1,
            inliers: 0.9,
            confidence: 0.8,
            kind: 1,
            _pad: [0; 3],
        };
        let empty = VelocityEncoding::default();
        assert!(!adopt_velocity_fit(&mut adopt, &fit, &empty, 1920, 1080));
        assert!(adopt_velocity_fit(&mut adopt, &fit, &empty, 1920, 1080));
        assert_eq!(adopt.kind, 1);
        assert!((adopt.scale[0] - 1920.0).abs() < 1e-3);
        assert!((adopt.scale[1] - (-1080.0)).abs() < 1e-3);
    }
}
