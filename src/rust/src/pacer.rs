// SPDX-FileCopyrightText: IRedDragonICY
// SPDX-License-Identifier: LicenseRef-IRedDragonICY-NC-1.0

//! Luwes presentation timing and frame pacing state machine (`#![no_std]`, zero-alloc).

use crate::channel::{
    K_MAX_MULTIPLIER, K_MAX_TARGET_FPS, K_MIN_TARGET_FPS, K_MODE_INTERPOLATE, K_PACING_MULTIPLIER,
    K_PACING_TARGET_FPS,
};

pub const K_MIN_BASE_FPS: f64 = 30.0;
pub const K_MAX_PRESENTS: usize = (K_MAX_MULTIPLIER as usize) + 1;
pub const K_MIN_REFRESH_NS: i64 = 2_000_000; // 500 Hz
pub const K_MAX_REFRESH_NS: i64 = 50_000_000; // 20 Hz

const K_ENGAGE: i32 = 12;
const K_RELEASE: i32 = 6;
const K_REACH_RATIO: f64 = 0.97_f32 as f64;
const K_KEEP_RATIO: f64 = 0.94_f32 as f64;

const K_MIN_LEAD_HALVES: i64 = 1;
const K_MAX_LEAD_HALVES: i64 = 16;
const K_START_LEAD_HALVES: i64 = 2;

const K_LOCK_DIVISOR: i64 = 8;
const K_SNAP_DIVISOR: i64 = 8;
const K_JITTER_DIVISOR: i64 = 4;

const K_JUDGED: i32 = 8;
const K_SPARE_DIVISOR: i64 = 4;
const K_SHRINK_DIVISOR: i64 = 8;

const K_MAX_LIMITER_WAIT_NS: i64 = 100_000_000;

#[inline]
fn clamp_refresh(refresh_ns: i64) -> i64 {
    refresh_ns.clamp(K_MIN_REFRESH_NS, K_MAX_REFRESH_NS)
}

#[inline]
fn floor_div(a: i64, b: i64) -> i64 {
    a.div_euclid(b)
}

pub fn effective_multiplier(multiplier: i32, hz: f64) -> i32 {
    let mut m = multiplier.clamp(1, K_MAX_MULTIPLIER);
    while m > 1 && hz / (m as f64) < K_MIN_BASE_FPS - 1e-6 {
        m -= 1;
    }
    m
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub struct Present {
    pub desired: i64,
    pub phase: f32,
    pub own: bool,
    pub generated: bool,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct PacerRequest {
    pub multiplier: i32,
    pub target_fps: i32,
    pub min_fps: i32,
    pub pacing: u8,
    pub cap_real: bool,
    pub low_latency: bool,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PacerPlan {
    pub multiplier: i32,
    pub target_fps: i32,
    pub pacing: u8,
    pub paced: bool,
    pub low_latency: bool,
    pub bypassed: bool,
}

impl Default for PacerPlan {
    fn default() -> Self {
        Self {
            multiplier: 1,
            target_fps: 0,
            pacing: K_PACING_MULTIPLIER,
            paced: false,
            low_latency: false,
            bypassed: false,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Pacer {
    pub last: i64,
    pub interval_ms: f32,
    pub paced: bool,
    pub qualify: i32,
    pub miss: i32,
    pub below_floor: i32,
    pub above_floor: i32,
    pub bypassed: bool,

    pub anchor: i64,
    pub window: i64,
    pub last_shown: i64,
    pub refresh: i64,
    pub grid: i64,
    pub grid_known: bool,
    pub lead: i64,
    pub spare: i64,
    pub judged: i32,
    pub shift: i64,
    pub settled: i64,
    pub resumed: i64,
    pub work: i64,
    pub compositor: i64,
    pub buffers: i32,
    pub pending_head: u32,
    pub pending_at: [i64; 16],
}

impl Default for Pacer {
    fn default() -> Self {
        Self::new()
    }
}

impl Pacer {
    pub const fn new() -> Self {
        Self {
            last: 0,
            interval_ms: 0.0,
            paced: false,
            qualify: 0,
            miss: 0,
            below_floor: 0,
            above_floor: 0,
            bypassed: false,
            anchor: 0,
            window: 0,
            last_shown: 0,
            refresh: 0,
            grid: 0,
            grid_known: false,
            lead: 0,
            spare: i64::MAX,
            judged: 0,
            shift: 0,
            settled: 0,
            resumed: 0,
            work: 0,
            compositor: 0,
            buffers: 0,
            pending_head: 0,
            pending_at: [0; 16],
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    fn observe(&mut self, now: i64) {
        if self.last > 0 {
            let ms = ((now - self.last) as f32) / 1e6_f32;
            if ms > 0.05 && ms < 200.0 {
                self.interval_ms = if self.interval_ms <= 0.0 {
                    ms
                } else {
                    self.interval_ms * 0.9 + ms * 0.1
                };
            }
        }
        self.last = now;
    }

    #[inline]
    fn refresh_after(&self, t: i64, refresh: i64) -> i64 {
        self.grid - floor_div(self.grid - t, refresh) * refresh
    }

    pub fn begin(&mut self, now: i64, req: &PacerRequest, refresh_ns: i64) -> PacerPlan {
        self.observe(now);
        if self.resumed > 0 && now > self.resumed {
            let work = now - self.resumed;
            self.work = if self.work <= 0 {
                work
            } else {
                (self.work * 7 + work) / 8
            };
        }
        self.resumed = 0;

        let hz = 1e9_f64 / (clamp_refresh(refresh_ns) as f64);
        let mut plan = PacerPlan {
            pacing: req.pacing,
            low_latency: req.low_latency,
            ..PacerPlan::default()
        };

        let real_fps = if self.interval_ms > 0.0 {
            1000.0 / (self.interval_ms as f64)
        } else {
            0.0
        };

        // Minimum real FPS floor: auto-bypass generation during heavy drops with hysteresis.
        if req.min_fps > 0 && real_fps > 0.0 {
            let floor = req.min_fps as f64;
            if real_fps < floor {
                self.above_floor = 0;
                self.below_floor += 1;
                if self.below_floor >= K_RELEASE {
                    self.bypassed = true;
                }
            } else if real_fps >= floor + 3.0 {
                self.below_floor = 0;
                self.above_floor += 1;
                if self.above_floor >= K_ENGAGE {
                    self.bypassed = false;
                }
            } else {
                self.below_floor = 0;
                self.above_floor = 0;
            }
        } else {
            self.below_floor = 0;
            self.above_floor = 0;
            self.bypassed = false;
        }
        if self.bypassed {
            self.paced = false;
            self.qualify = 0;
            self.miss = 0;
            plan.multiplier = 1;
            plan.paced = false;
            plan.bypassed = true;
            return plan;
        }

        if req.pacing == K_PACING_MULTIPLIER {
            plan.multiplier = req.multiplier.clamp(1, K_MAX_MULTIPLIER);
            self.qualify = 0;
            self.miss = 0;
            // Custom Cadence: explicit base FPS cap + multiplier (e.g., Base 40 × 3 = 120).
            if req.cap_real && req.target_fps >= 20 && plan.multiplier >= 2 {
                let effective_target = ((req.target_fps * plan.multiplier) as f64).min(hz);
                plan.target_fps = (effective_target + 0.5) as i32;
                self.paced = true;
                plan.paced = true;
            } else {
                self.paced = false;
                plan.paced = false;
            }
            return plan;
        }

        let effective_target = (req.target_fps.clamp(K_MIN_TARGET_FPS, K_MAX_TARGET_FPS) as f64).min(hz);
        plan.target_fps = (effective_target + 0.5) as i32;

        if req.cap_real {
            let work_fps = if self.work > 0 {
                1e9_f64 / (self.work as f64)
            } else {
                0.0
            };
            let capable_fps = if self.paced && work_fps > 0.0 {
                real_fps.max(work_fps)
            } else {
                real_fps
            };
            let base2 = effective_target / 2.0;
            if base2 >= K_MIN_BASE_FPS - 1e-6 && capable_fps > 0.0 {
                let ratio = if self.paced { K_KEEP_RATIO } else { K_REACH_RATIO };
                let holds = capable_fps >= base2 * ratio;
                if holds {
                    self.miss = 0;
                    self.qualify += 1;
                    if self.qualify >= K_ENGAGE {
                        self.paced = true;
                    }
                } else {
                    self.qualify = 0;
                    self.miss += 1;
                    if self.miss >= K_RELEASE {
                        self.paced = false;
                    }
                }
                if self.paced {
                    plan.multiplier = 2;
                    plan.paced = true;
                    return plan;
                }
            } else {
                self.paced = false;
                self.qualify = 0;
                self.miss = 0;
            }
            plan.paced = false;
            if real_fps <= 0.0 {
                plan.multiplier = 2;
            } else if real_fps >= effective_target * K_REACH_RATIO {
                plan.multiplier = 1;
            } else {
                let needed = ((effective_target + real_fps - 1e-3) / real_fps) as i32;
                plan.multiplier = needed.clamp(2, K_MAX_MULTIPLIER);
            }
            return plan;
        }

        self.paced = false;
        self.qualify = 0;
        self.miss = 0;
        plan.paced = false;
        if real_fps <= 0.0 {
            plan.multiplier = 2;
            return plan;
        }
        if real_fps >= effective_target * K_REACH_RATIO {
            plan.multiplier = 1;
            return plan;
        }
        let needed = ((effective_target + real_fps - 1e-3) / real_fps) as i32;
        plan.multiplier = needed.clamp(2, K_MAX_MULTIPLIER);
        plan
    }

    pub fn pass(&mut self, now: i64) {
        self.observe(now);
        self.anchor = 0;
    }

    pub fn schedule(
        &mut self,
        now: i64,
        plan: &PacerPlan,
        mode: u8,
        generate: bool,
        refresh_ns: i64,
        out: &mut [Present; K_MAX_PRESENTS],
    ) -> usize {
        let refresh = clamp_refresh(refresh_ns);
        self.refresh = refresh;
        let half = refresh / 2;
        let start_halves = if plan.low_latency {
            K_MIN_LEAD_HALVES
        } else {
            K_START_LEAD_HALVES
        };
        let max_halves = if plan.low_latency {
            8
        } else {
            K_MAX_LEAD_HALVES
        };
        if self.lead <= 0 {
            self.lead = self.compositor + start_halves * half;
        }
        self.lead = self.lead.clamp(
            self.compositor + K_MIN_LEAD_HALVES * half,
            self.compositor + max_halves * half,
        );
        if self.grid <= 0 {
            self.grid = now;
        }
        let interpolate = mode == K_MODE_INTERPOLATE;
        let target_refresh = if plan.target_fps > 0
            && (plan.pacing == K_PACING_TARGET_FPS || plan.paced)
        {
            refresh.max((1e9_f64 / (plan.target_fps as f64) + 0.5) as i64)
        } else {
            refresh
        };
        let interval = if self.interval_ms > 0.0 {
            (self.interval_ms * 1e6_f32) as i64
        } else {
            (plan.multiplier as i64) * target_refresh
        };
        let window = if plan.paced {
            (plan.multiplier as i64) * target_refresh
        } else {
            interval.max(1)
        };

        let earliest = self.refresh_after(now + self.lead + half, refresh);
        let lower = if interpolate {
            earliest - refresh
        } else {
            earliest - refresh + 1
        };
        let jitter_pad = if plan.low_latency {
            0
        } else {
            refresh / K_JITTER_DIVISOR
        };
        let target = now + self.lead + half + jitter_pad;
        let mut anchor = target;
        if self.anchor > 0 {
            anchor = self.anchor + self.window;
            if !plan.paced {
                anchor += (target - anchor) / K_LOCK_DIVISOR;
            }
        }
        anchor = anchor.clamp(lower, lower.max(target + refresh));
        let shifted = self.shift > 0;
        anchor += self.shift;
        self.shift = 0;
        if plan.paced {
            let floor_bound = if interpolate {
                earliest - refresh
            } else {
                earliest
            };
            anchor = self.refresh_after(anchor - half, refresh).max(floor_bound);
        }

        let mut first = self.refresh_after(if interpolate { anchor + 1 } else { anchor }, refresh);
        if self.last_shown > 0 {
            first = first.max(self.refresh_after(self.last_shown + half, refresh));
        }
        first = first.max(earliest);

        let snap = refresh / K_SNAP_DIVISOR;
        let span = anchor + window - first;
        let mut count: i32 = if interpolate {
            if span + snap >= 0 {
                ((span + snap) / refresh) as i32 + 1
            } else {
                0
            }
        } else if span > 0 {
            ((span + refresh - 1) / refresh) as i32
        } else {
            0
        };

        let empty = count == 0;
        if empty {
            count = 1;
        }
        if !generate && count > 1 {
            if interpolate {
                first += ((count - 1) as i64) * refresh;
            }
            count = 1;
        }
        if generate && plan.pacing == K_PACING_MULTIPLIER && plan.multiplier >= 1 {
            let cap = plan.multiplier;
            if count > cap {
                if interpolate {
                    first += ((count - cap) as i64) * refresh;
                }
                count = cap;
            }
        }

        let mut room = K_MAX_PRESENTS as i32;
        if self.buffers > 0 {
            // Count actual scheduled presents still held in SurfaceFlinger's future-VSync queue
            // rather than dividing (last_shown - freed) by refresh, which overcounts empty slots
            // under high thermal lead and deadlocks room at 1.
            let freed = now + self.compositor - refresh;
            let mut held = 0_i32;
            for &at in &self.pending_at {
                if at > freed {
                    held += 1;
                }
            }
            room = (self.buffers - held).clamp(1, K_MAX_PRESENTS as i32);
        }
        if count > room {
            if interpolate {
                first += ((count - room) as i64) * refresh;
            }
            count = room;
        }

        let own = if interpolate { count - 1 } else { 0 };
        for i in 0..count {
            let at = first + (i as i64) * refresh;
            let content = at - anchor;
            let is_own = i == own;
            let real = if interpolate {
                content >= window - snap
            } else {
                is_own
            };
            let generated = generate && !empty && (!is_own || !real);
            let phase = if generated {
                ((content as f32) / (window as f32)).clamp(0.0, 1.0)
            } else if interpolate {
                1.0
            } else {
                0.0
            };
            out[i as usize] = Present {
                desired: at - half,
                phase,
                own: is_own,
                generated,
            };
            self.pending_at[(self.pending_head as usize) & 15] = at;
            self.pending_head = self.pending_head.wrapping_add(1);
        }

        if shifted {
            self.settled = out[0].desired;
        }
        self.anchor = anchor;
        self.window = window;
        self.last_shown = first + ((count - 1) as i64) * refresh;
        count as usize
    }

    pub fn limit(&self, now: i64) -> i64 {
        if !self.paced || self.anchor <= 0 {
            return 0;
        }
        let wake = self.last_shown - self.lead - self.work;
        if wake > now && wake - now < K_MAX_LIMITER_WAIT_NS {
            wake
        } else {
            0
        }
    }

    pub fn resumed(&mut self, now: i64) {
        self.resumed = now;
    }

    pub fn compositor(&mut self, deadline: i64, latency: i64) {
        self.compositor = latency.max(0);
        if !self.grid_known && deadline > 0 && latency > 0 {
            self.grid = deadline + latency;
        }
    }

    pub fn presented(&mut self, desired: i64, ready: i64, shown: i64, refresh_ns: i64) {
        let refresh = clamp_refresh(refresh_ns);
        if desired <= 0 || self.lead <= 0 {
            return;
        }
        if shown > 0 {
            self.grid = shown;
            self.grid_known = true;
        }
        let due = desired + refresh / 2;
        let deadline = due - self.compositor - refresh / 4;
        if ready > deadline {
            self.lead += (ready - deadline).min(K_MAX_LEAD_HALVES * refresh / 2) / 2;
            self.judged = 0;
            self.spare = i64::MAX;
        } else if shown <= 0 {
            // Frame dropped by compositor before latching (overdue desiredPresentTime):
            // nudge lead forward so subsequent generated+real pairs land on distinct VSyncs.
            self.lead += refresh / 4;
            self.judged = 0;
            self.spare = i64::MAX;
        } else if shown - due > refresh / 2 {
            if desired >= self.settled && self.shift == 0 {
                self.shift = (shown - due).min(4 * refresh);
            }
        } else if ready > 0 {
            self.spare = self.spare.min(deadline - ready);
            self.judged += 1;
            if self.judged >= K_JUDGED {
                let give = (self.spare - refresh / K_SPARE_DIVISOR) / 2;
                self.lead -= give.clamp(0, refresh / K_SHRINK_DIVISOR);
                self.judged = 0;
                self.spare = i64::MAX;
            }
        } else {
            self.lead -= refresh / 64;
        }
        self.lead = self.lead.clamp(
            self.compositor + K_MIN_LEAD_HALVES * refresh / 2,
            self.compositor + K_MAX_LEAD_HALVES * refresh / 2,
        );
    }
}
