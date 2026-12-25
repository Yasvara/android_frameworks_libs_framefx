// SPDX-FileCopyrightText: IRedDragonICY
// SPDX-License-Identifier: LicenseRef-IRedDragonICY-NC-1.0

//! Pure-Rust `#![no_std]` core control crate (`libframefx_core_rs`):
//! channel binary codec + seqlock snapshot, Luwes frame pacer, target lifecycle & dynamic
//! mode governor, and Vulkan/GLES texture sampler override policy.

#![no_std]

pub mod channel;
pub mod engine_policy;
pub mod ffi;
pub mod pacer;
pub mod safety;
pub mod shading;
pub mod survey;
pub mod target;
pub mod texture;

#[cfg(test)]
mod tests {
    use crate::channel::*;
    use crate::pacer::*;
    use crate::target::*;
    use crate::texture::*;

    #[test]
    fn decode_channel_valid_and_overlap_rejected() {
        let mut buf = [0u8; K_CHANNEL_SIZE];
        buf[0..4].copy_from_slice(&K_CHANNEL_MAGIC.to_le_bytes());
        buf[4..6].copy_from_slice(&K_CHANNEL_VERSION.to_le_bytes());
        buf[6..8].copy_from_slice(&(K_CHANNEL_SIZE as u16).to_le_bytes());
        buf[8..12].copy_from_slice(&4u32.to_le_bytes());
        buf[12] = 1;
        // Entry 0: Luwes at offset 80, len 8
        buf[16] = K_SECTION_LUWES;
        buf[18..20].copy_from_slice(&80u16.to_le_bytes());
        buf[20..22].copy_from_slice(&8u16.to_le_bytes());

        let dec = decode_channel(&buf).expect("valid channel");
        assert_eq!(dec.sequence, 4);
        assert_eq!(dec.luwes, SectionSpan { offset: 80, length: 8 });

        // Odd sequence rejected
        buf[8..12].copy_from_slice(&5u32.to_le_bytes());
        assert!(decode_channel(&buf).is_none());
    }

    #[test]
    fn decode_luwes_multiplier_and_target_fps() {
        let raw = [K_LUWES_MAJOR, 2, K_MODE_INTERPOLATE, K_LUWES_LEGACY_FLAG0, 0, 0, 0, 0];
        let s = decode_luwes(&raw).expect("valid multiplier");
        assert_eq!(s.multiplier, 2);
        assert!(s.on());

        let tgt = [
            K_LUWES_MAJOR,
            0,
            K_MODE_DYNAMIC,
            K_LUWES_PACING_TARGET | K_LUWES_CAP_REAL,
            120,
            0,
            0,
            0,
        ];
        let s2 = decode_luwes(&tgt).expect("valid target fps");
        assert_eq!(s2.target_fps, 120);
        assert!(s2.cap_real);
        assert!(s2.on());
    }

    #[test]
    fn pacer_effective_multiplier_and_schedule() {
        assert_eq!(effective_multiplier(4, 120.0), 4);
        assert_eq!(effective_multiplier(4, 60.0), 2);
        assert_eq!(effective_multiplier(2, 50.0), 1);

        let mut p = Pacer::new();
        let req = PacerRequest {
            multiplier: 2,
            target_fps: 0,
            pacing: K_PACING_MULTIPLIER,
            cap_real: false,
        };
        let refresh = 8_333_333i64; // 120 Hz
        let plan = p.begin(1_000_000_000, &req, refresh);
        assert_eq!(plan.multiplier, 2);
        assert!(!plan.paced);
        let mut out = [Present::default(); K_MAX_PRESENTS];
        let n = p.schedule(1_000_000_000, &plan, K_MODE_INTERPOLATE, true, refresh, &mut out);
        assert!((1..=2).contains(&n));
    }

    #[test]
    fn dynamic_governor_hysteresis() {
        let mut gov = DynamicModeGovernor::default();
        gov.reset(K_MODE_INTERPOLATE);
        gov.notify_cut();
        let o1 = gov.step(16_666_667, 16.67);
        assert_eq!(o1.active_mode, K_MODE_EXTRAPOLATE);
        assert!(!o1.allow_generate);
        let o2 = gov.step(16_666_667, 16.67);
        assert_eq!(o2.active_mode, K_MODE_EXTRAPOLATE);
        assert!(o2.allow_generate);
    }

    #[test]
    fn texture_override_gl_basic() {
        let s = TextureSettings {
            anisotropy: 8,
            lod_bias_eighths: -4,
            shading_rate: 0,
            shading_adaptive: false,
        };
        let mut out = GlFilter::default();
        assert!(override_gl(&s, 16.0, 0x2701, &mut out));
        assert_eq!(out.min_filter, 0x2703);
        assert_eq!(out.anisotropy, 8.0);
        assert_eq!(out.lod_bias, -0.5);
    }

    #[test]
    fn safety_lifecycle_and_marker_path() {
        use crate::safety::*;
        let mut st = SafetyState::new();
        assert_eq!(st.begin_check(99), SafetyCheckKind::Invalid);
        assert_eq!(st.begin_check(K_FEATURE_SHADING_RATE), SafetyCheckKind::NeedProbeAndArm);

        // Existing marker disables & unlinks
        let out = st.finish_check(K_FEATURE_SHADING_RATE, true, false).unwrap();
        assert!(!out.allowed);
        assert!(out.should_unlink);
        assert!(out.should_log_disabled);
        assert_eq!(st.begin_check(K_FEATURE_SHADING_RATE), SafetyCheckKind::CachedFalse);

        // Absent marker arms when created
        let out2 = st.finish_check(K_FEATURE_RAYS, false, true).unwrap();
        assert!(out2.allowed);
        assert!(!out2.should_unlink);
        assert_eq!(st.begin_check(K_FEATURE_RAYS), SafetyCheckKind::CachedTrue);

        // 599 presents don't clear, 600th returns bitmask for K_FEATURE_RAYS (bit 1)
        for _ in 0..599 {
            assert_eq!(st.on_present(), 0);
        }
        assert_eq!(st.on_present(), 1 << K_FEATURE_RAYS);
        assert_eq!(st.on_present(), 0);

        // Post-clear check asks NeedProbeOnly (no orphaned marker)
        assert_eq!(st.begin_check(K_FEATURE_TRANSPARENCY_CUT), SafetyCheckKind::NeedProbeOnly);

        let mut buf = [0u8; 128];
        let n = format_marker_path(0, b"com.example.game", K_FEATURE_SHADING_RATE, &mut buf);
        assert_eq!(
            &buf[..n],
            b"/data/user/0/com.example.game/cache/framefx-running-shading-rate"
        );
        assert_eq!(buf[n], 0);
        // Truncation returns 0
        let mut tiny = [0u8; 10];
        assert_eq!(format_marker_path(0, b"com.example.game", 0, &mut tiny), 0);
    }

    #[test]
    fn shading_policy_clamp_and_recording() {
        use crate::shading::*;
        assert_eq!(size_of(1), Extent2D { width: 2, height: 1 });
        assert_eq!(size_of(2), Extent2D { width: 2, height: 2 });
        assert_eq!(size_of(3), Extent2D { width: 4, height: 4 });
        assert_eq!(size_of(9), Extent2D { width: 1, height: 1 });
        assert_eq!(gl_rate_of(2), GL_SHADING_RATE_2X2_PIXELS_QCOM);
        assert_eq!(clamp_rate(3, 2, 2), 2);
        assert_eq!(clamp_rate(3, 2, 1), 1);
        assert_eq!(clamp_rate(3, 1, 1), 0);
        assert_eq!(clamp_rate(3, 4, 4), 3);

        let base = ShadingPipelineInput {
            has_depth_stencil_state: true,
            depth_test_enable: true,
            uses_dynamic_rendering: true,
            dynamic_has_depth_attachment: true,
            ..Default::default()
        };
        assert_eq!(classify_pipeline(&base), ShadingVerdict::Shades);

        let mut lib = base;
        lib.is_pipeline_library = true;
        assert_eq!(classify_pipeline(&lib), ShadingVerdict::OwnRate);

        let mut dyn_fsr = base;
        dyn_fsr.has_dynamic_fsr = true;
        assert_eq!(classify_pipeline(&dyn_fsr), ShadingVerdict::GameScene);

        let mut r = ShadingRecording::new();
        let e1 = on_bind_pipeline(&mut r, K_BIND_SCENE, true, 2);
        assert!(e1.should_emit);
        assert_eq!((e1.width, e1.height), (2, 2));
        assert!(r.overridden);

        let e2 = on_bind_pipeline(&mut r, K_BIND_FLAT, false, 2);
        assert!(e2.should_emit);
        assert_eq!((e2.width, e2.height), (1, 1));
        assert!(!r.overridden);

        assert!(gl_has_extension(b"GL_OES_foo GL_QCOM_shading_rate GL_EXT_bar", b"GL_QCOM_shading_rate"));
        assert!(!gl_has_extension(b"GL_QCOM_shading_rate_fake", b"GL_QCOM_shading_rate"));
    }

    #[test]
    fn survey_parse_state_format_and_reprojection() {
        use crate::survey::*;
        let opts = parse_property(b"com.foo.bar,full,draws,misses,cut=42", b"com.foo.bar:render");
        assert!(opts.named && opts.full && opts.draws && opts.misses);
        assert_eq!(opts.cut_draw, 42);

        let sw = parse_start_words(b"atlas,textcost,fontscan", b"com.foo.bar");
        assert!(!sw.atlas && !sw.text_cost && !sw.font_scan);
        let sw2 = parse_start_words(b"com.foo.bar,atlas,fontscan", b"com.foo.bar:main");
        assert!(sw2.atlas && !sw2.text_cost && sw2.font_scan);

        let mut st = SurveyState::new();
        assert!(!st.on_property_change(1, &opts)); // first enable arms only
        assert!(st.enabled);
        assert!(st.on_property_change(2, &opts)); // second change starts shot 1
        assert_eq!(st.consume_frame(), Some((1, 0)));
        assert_eq!(st.consume_frame(), Some((1, 1)));
        assert_eq!(st.consume_frame(), None);

        let mut buf = [0u8; 256];
        let n = usage_name(0xFF, &mut buf);
        assert_eq!(&buf[..n], b"xsrc|xdst|SAMPLED|storage|color|ds|TRANSIENT|input");

        let n2 = format_name(999, &mut buf);
        assert_eq!(&buf[..n2], b"fmt999");

        // Exact identity => false; slightly perturbed => true; NaN => false
        let mut id = [
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
        ];
        assert!(!is_near_identity_reprojection(&id));
        id[12] = 0.002;
        assert!(is_near_identity_reprojection(&id));
        id[3] = f32::NAN;
        assert!(!is_near_identity_reprojection(&id));
    }

    #[test]
    fn engine_video_arbitration_and_rays_math() {
        use crate::engine_policy::*;
        let slots = [
            VideoSlotCandidate { id: 1, seq: 10, frames: 100, fps: 30.0, state: K_VIDEO_STATE_WAITING, _pad: [0; 7] },
            VideoSlotCandidate { id: 2, seq: 5, frames: 50, fps: 24.0, state: K_VIDEO_STATE_RUNNING, _pad: [0; 7] },
            VideoSlotCandidate { id: 3, seq: 2, frames: 50, fps: 60.0, state: K_VIDEO_STATE_RUNNING, _pad: [0; 7] },
        ];
        assert_eq!(arbitrate_video(&slots), 3);
        assert_eq!(arbitrate_video(&[]), 0);
        assert_eq!(rays_captured_vertices(true, 10, 2), 18);
        assert_eq!(rays_captured_vertices(false, 5, 2), 18);
        assert_eq!(rays_captured_vertices(false, 2, 4), 0);
        assert_eq!(rays_align_up(17, 16), 32);
        assert_eq!(rays_power_of_two_at_least(17), 32);
        assert_eq!(rays_power_of_two_at_least(0), 1);
    }
}
