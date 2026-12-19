// SPDX-FileCopyrightText: IRedDragonICY
// SPDX-License-Identifier: LicenseRef-IRedDragonICY-NC-1.0

//! Pure-Rust video path control, sizing, timeline, LRU cache, and handwritten AArch64 NEON
//! (0 SVE/SVE2) FP16 cut evaluator for FrameFX.

#![no_std]

pub mod cache;
pub mod cut_neon;
pub mod ffi;
pub mod sizing;
pub mod stream;
pub mod timeline;

#[cfg(test)]
mod tests {
    extern crate std;
    use std::vec::Vec;

    use crate::cache::{LruCache, K_MAX_YCBCR};
    use crate::cut_neon::{
        eval_cut_fp16, eval_cut_fp16_scalar, eval_cut_luma_u8, eval_cut_luma_u8_scalar,
        fp16_to_f32_scalar,
    };
    use crate::sizing::{align_ubwc_tile, fit_extent, window_size_is_real, Extent};
    use crate::stream::{ClockSync, ResizeDebouncer, TargetMachine, TARGET_ABANDONED, TARGET_ATTACHED};
    use crate::timeline::{Present, Timeline, K_MAX_DELAY_NS, K_MAX_PRESENTS};

    fn f32_to_fp16(x: f32) -> u16 {
        let bits = x.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
        let mant = (bits >> 13) & 0x03ff;
        if exp <= 0 {
            sign
        } else if exp >= 31 {
            sign | 0x7c00
        } else {
            sign | ((exp as u16) << 10) | (mant as u16)
        }
    }

    #[test]
    fn sizing_window_and_fit() {
        assert!(!window_size_is_real(0, 0));
        assert!(!window_size_is_real(63, 1080));
        assert!(window_size_is_real(64, 64));
        assert_eq!(fit_extent(1920, 1080, 1280, 2772), Extent { width: 1280, height: 720 });
        assert_eq!(fit_extent(1080, 1920, 1280, 2772), Extent { width: 1280, height: 2276 });
        assert_eq!(align_ubwc_tile(1281, 721), Extent { width: 1296, height: 724 });
    }

    #[test]
    fn timeline_24_on_120_and_reset() {
        let mut tl = Timeline::new();
        let mut out = [Present::default(); K_MAX_PRESENTS];
        let period = 8_333_333i64;
        let gap = 41_666_667i64;
        let ready = 5_000_000i64;
        let n1 = tl.plan(1_000_000_000, 990_000_000, period, ready, 1.0, &mut out);
        assert_eq!(n1, 1);
        assert!(out[0].real);

        let n2 = tl.plan(1_000_000_000 + gap, 1_000_000_000 + gap - 10_000_000, period, ready, 1.0, &mut out);
        assert!((4..=5).contains(&n2));
        assert!(out[n2 - 1].real);
        assert!(tl.delay() <= K_MAX_DELAY_NS);

        tl.reset();
        assert_eq!(tl.delay(), 0);
    }

    #[test]
    fn stream_clock_resize_and_target() {
        let mut cs = ClockSync::new();
        let now = 100_000_000_000i64;
        let mapped = cs.normalize(1_000_000, false, now);
        assert!((mapped - now).abs() <= 20_000_000);
        assert!(!cs.is_behind(1_000_000, false, now));

        let mut rd = ResizeDebouncer::new();
        for _ in 0..3 {
            assert_eq!(rd.update(false, 1280, 720, 1280, 700, 4), Extent { width: 1280, height: 720 });
        }
        assert_eq!(rd.update(false, 1280, 720, 1280, 700, 4), Extent { width: 1280, height: 700 });

        let mut tm = TargetMachine::new();
        tm.attach();
        assert_eq!(tm.state, TARGET_ATTACHED);
        let b1 = tm.on_timeout(1_000);
        let b2 = tm.on_timeout(1_000 + b1);
        assert_eq!(b2, b1 * 2);
        tm.abandon();
        assert_eq!(tm.state, TARGET_ABANDONED);
        assert!(!tm.can_attempt(i64::MAX - 1));
    }

    #[test]
    fn lru_eviction() {
        let mut cache: LruCache<K_MAX_YCBCR> = LruCache::new();
        for k in 1..=4 {
            let op = cache.touch(k);
            assert!(!op.hit && !op.evicted);
        }
        assert!(cache.touch(1).hit);
        let ev = cache.touch(5);
        assert!(!ev.hit && ev.evicted && ev.evicted_key == 2);
    }

    #[test]
    fn cut_fp16_neon_vs_scalar_parity() {
        // Low error -> no cut
        let low_h = f32_to_fp16(0.05);
        let mut low = Vec::with_capacity(67 * 4);
        for _ in 0..67 {
            low.extend_from_slice(&[0u16, 0u16, low_h, 0u16]);
        }
        assert!(!eval_cut_fp16(&low, 67));
        assert_eq!(eval_cut_fp16(&low, 67), eval_cut_fp16_scalar(&low, 67));

        // High error -> cut
        let high_h = f32_to_fp16(0.30);
        let mut high = Vec::with_capacity(67 * 4);
        for _ in 0..67 {
            high.extend_from_slice(&[0u16, 0u16, high_h, 0u16]);
        }
        assert!(eval_cut_fp16(&high, 67));
        assert_eq!(eval_cut_fp16(&high, 67), eval_cut_fp16_scalar(&high, 67));

        // Verify scalar fp16 decoding accuracy
        assert!((fp16_to_f32_scalar(f32_to_fp16(0.25)) - 0.25).abs() < 1e-3);

        // Coarse luma u8 cut detector parity
        let a = std::vec![40u8; 99];
        let b_same = std::vec![50u8; 99];
        let b_cut = std::vec![200u8; 99];
        assert!(!eval_cut_luma_u8(&a, &b_same, 99));
        assert_eq!(eval_cut_luma_u8(&a, &b_same, 99), eval_cut_luma_u8_scalar(&a, &b_same, 99));
        assert!(eval_cut_luma_u8(&a, &b_cut, 99));
        assert_eq!(eval_cut_luma_u8(&a, &b_cut, 99), eval_cut_luma_u8_scalar(&a, &b_cut, 99));
    }
}
