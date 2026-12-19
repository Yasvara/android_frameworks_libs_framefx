// SPDX-FileCopyrightText: IRedDragonICY
// SPDX-License-Identifier: LicenseRef-IRedDragonICY-NC-1.0

//! Stream control state machines for `video/proxy.cpp`:
//! - `ClockSync`: maps media timestamps into `CLOCK_MONOTONIC` in both `hz == 0` and `hz > 0`.
//! - `ResizeDebouncer`: suppresses transient layout-animation reallocations.
//! - `TargetMachine`: `Detached | Attached | Abandoned` lifecycle with timeout backoff.

use crate::sizing::Extent;

pub const K_CLOCK_FAR_NS: i64 = 1_000_000_000;
pub const K_CLOCK_SLIP_NS: i64 = 200_000_000;
pub const K_MEDIA_LEAD_NS: i64 = 16_000_000;
pub const K_BEHIND_NS: i64 = 50_000_000;
pub const K_RESIZE_STABLE_FRAMES: u32 = 4;

pub const K_BASE_BACKOFF_NS: i64 = 50_000_000;
pub const K_MAX_BACKOFF_NS: i64 = 2_000_000_000;

pub const TARGET_DETACHED: u8 = 0;
pub const TARGET_ATTACHED: u8 = 1;
pub const TARGET_ABANDONED: u8 = 2;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ClockSync {
    pub media_offset: i64,
}

impl ClockSync {
    pub const fn new() -> Self {
        Self { media_offset: 0 }
    }

    #[inline]
    pub fn reset(&mut self) {
        self.media_offset = 0;
    }

    #[inline]
    pub fn is_behind(&self, timestamp: i64, is_auto: bool, now_ns: i64) -> bool {
        if is_auto {
            return false;
        }
        let mut t = timestamp;
        if t.saturating_sub(now_ns).abs() > K_CLOCK_FAR_NS {
            t = t.saturating_add(self.media_offset);
            if t.saturating_sub(now_ns).abs() > K_CLOCK_SLIP_NS {
                return false;
            }
        }
        t.saturating_add(K_BEHIND_NS) < now_ns
    }

    #[inline]
    pub fn normalize(&mut self, timestamp: i64, is_auto: bool, now_ns: i64) -> i64 {
        let mut t = if is_auto {
            now_ns.saturating_add(K_MEDIA_LEAD_NS)
        } else {
            timestamp
        };
        if t.saturating_sub(now_ns).abs() > K_CLOCK_FAR_NS {
            if t.saturating_add(self.media_offset).saturating_sub(now_ns).abs() > K_CLOCK_SLIP_NS {
                self.media_offset = now_ns.saturating_add(K_MEDIA_LEAD_NS).saturating_sub(t);
            }
            t = t.saturating_add(self.media_offset);
        }
        t
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ResizeDebouncer {
    pub pending_w: u32,
    pub pending_h: u32,
    pub pending_frames: u32,
}

impl ResizeDebouncer {
    pub const fn new() -> Self {
        Self { pending_w: 0, pending_h: 0, pending_frames: 0 }
    }

    #[inline]
    pub fn reset(&mut self) {
        self.pending_w = 0;
        self.pending_h = 0;
        self.pending_frames = 0;
    }

    #[inline]
    pub fn update(
        &mut self,
        input_changed: bool,
        cur_w: u32,
        cur_h: u32,
        cand_w: u32,
        cand_h: u32,
        stable_frames: u32,
    ) -> Extent {
        let threshold = if stable_frames == 0 { K_RESIZE_STABLE_FRAMES } else { stable_frames };
        if !input_changed && (cand_w != cur_w || cand_h != cur_h) {
            if cand_w == self.pending_w && cand_h == self.pending_h {
                self.pending_frames = self.pending_frames.saturating_add(1);
            } else {
                self.pending_w = cand_w;
                self.pending_h = cand_h;
                self.pending_frames = 1;
            }
            if self.pending_frames < threshold {
                return Extent { width: cur_w, height: cur_h };
            }
            self.pending_frames = 0;
            return Extent { width: cand_w, height: cand_h };
        }
        self.reset();
        Extent { width: cand_w, height: cand_h }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TargetMachine {
    pub backoff_ns: i64,
    pub retry_after_ns: i64,
    pub generation: u32,
    pub failures: u16,
    pub state: u8,
    pub _pad: u8,
}

impl Default for TargetMachine {
    fn default() -> Self {
        Self::new()
    }
}

impl TargetMachine {
    pub const fn new() -> Self {
        Self {
            backoff_ns: 0,
            retry_after_ns: 0,
            generation: 0,
            failures: 0,
            state: TARGET_DETACHED,
            _pad: 0,
        }
    }

    #[inline]
    pub const fn can_attempt(&self, now_ns: i64) -> bool {
        self.state == TARGET_ATTACHED && now_ns >= self.retry_after_ns
    }

    pub fn attach(&mut self) {
        self.state = TARGET_ATTACHED;
        self.generation = self.generation.wrapping_add(1);
        self.failures = 0;
        self.backoff_ns = 0;
        self.retry_after_ns = 0;
    }

    pub fn detach(&mut self) {
        if self.state != TARGET_ABANDONED {
            self.state = TARGET_DETACHED;
        }
        self.retry_after_ns = 0;
    }

    pub fn abandon(&mut self) {
        self.state = TARGET_ABANDONED;
        self.retry_after_ns = i64::MAX;
    }

    pub fn on_timeout(&mut self, now_ns: i64) -> i64 {
        self.failures = self.failures.saturating_add(1);
        self.backoff_ns = if self.backoff_ns <= 0 {
            K_BASE_BACKOFF_NS
        } else {
            self.backoff_ns.saturating_mul(2).min(K_MAX_BACKOFF_NS)
        };
        self.retry_after_ns = now_ns.saturating_add(self.backoff_ns);
        self.backoff_ns
    }

    pub fn on_success(&mut self) {
        self.failures = 0;
        self.backoff_ns = 0;
        self.retry_after_ns = 0;
    }
}
