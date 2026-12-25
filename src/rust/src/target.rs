// SPDX-FileCopyrightText: IRedDragonICY
// SPDX-License-Identifier: LicenseRef-IRedDragonICY-NC-1.0

//! Target lifecycle, engagement gate, FPS meter, and 4-state dynamic mode hysteresis governor.

use crate::channel::{LuwesSettings, K_MODE_DYNAMIC, K_MODE_EXTRAPOLATE, K_MODE_INTERPOLATE};
use crate::pacer::{Pacer, PacerPlan, PacerRequest};

const K_GATE_MAX_INTERVAL_NS: i64 = 50_000_000;
const K_GATE_RUN_FRAMES: i32 = 24;

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct EngagementGate {
    pub engaged: bool,
    pub run: i32,
    pub last: i64,
}

impl EngagementGate {
    pub fn check(&mut self, now: i64) -> bool {
        if self.engaged {
            return true;
        }
        if self.last > 0 {
            let interval = now - self.last;
            self.run = if interval > 50_000 && interval < K_GATE_MAX_INTERVAL_NS {
                self.run + 1
            } else {
                0
            };
        }
        self.last = now;
        self.engaged = self.run >= K_GATE_RUN_FRAMES;
        self.engaged
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct Meter {
    pub start: i64,
    pub frames: i32,
    pub presents: i32,
    pub real_fps: f32,
    pub presented_fps: f32,
}

impl Meter {
    pub fn frame(&mut self, now: i64, presents: i32) -> bool {
        if self.start == 0 {
            self.start = now;
        }
        self.frames += 1;
        self.presents += presents;
        let elapsed = now - self.start;
        if elapsed < 1_000_000_000 {
            return false;
        }
        let seconds = (elapsed as f32) / 1e9_f32;
        self.real_fps = (self.frames as f32) / seconds;
        self.presented_fps = (self.presents as f32) / seconds;
        self.start = now;
        self.frames = 0;
        self.presents = 0;
        true
    }
}

pub const GOV_INTERP: u8 = 0;
pub const GOV_DRAINING_TO_EXTRAP: u8 = 1;
pub const GOV_EXTRAP: u8 = 2;
pub const GOV_PRIMING_TO_INTERP: u8 = 3;

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GovernorOutput {
    pub active_mode: u8,
    pub allow_generate: bool,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct DynamicModeGovernor {
    pub state: u8,
    pub pending_cut: bool,
    pub spike_streak: i32,
    pub low_fps_streak: i32,
    pub stable_streak: i32,
}

impl DynamicModeGovernor {
    pub fn reset(&mut self, initial_mode: u8) {
        self.state = if initial_mode == K_MODE_EXTRAPOLATE {
            GOV_EXTRAP
        } else {
            GOV_INTERP
        };
        self.pending_cut = false;
        self.spike_streak = 0;
        self.low_fps_streak = 0;
        self.stable_streak = 0;
    }

    pub fn notify_cut(&mut self) {
        self.pending_cut = true;
    }

    pub fn step(&mut self, interval_ns: i64, smoothed_ms: f32) -> GovernorOutput {
        let ms = if interval_ns > 0 {
            (interval_ns as f32) / 1e6_f32
        } else {
            smoothed_ms
        };
        let avg_ms = if smoothed_ms > 0.0 { smoothed_ms } else { ms };
        let real_fps = if avg_ms > 0.0 { 1000.0 / avg_ms } else { 60.0 };
        let cut = self.pending_cut;
        self.pending_cut = false;

        let severe_spike = ms > 50.0;
        let moderate_spike = avg_ms > 0.0 && ms > avg_ms * 1.45 && ms > 28.0;
        let low_fps = real_fps < 35.0;
        let stable_high = real_fps >= 40.0 && !cut && !severe_spike && !moderate_spike;

        self.spike_streak = if moderate_spike {
            self.spike_streak + 1
        } else {
            0
        };
        self.low_fps_streak = if low_fps { self.low_fps_streak + 1 } else { 0 };
        self.stable_streak = if stable_high {
            self.stable_streak + 1
        } else {
            0
        };

        match self.state {
            GOV_INTERP => {
                if cut || severe_spike || self.spike_streak >= 3 || self.low_fps_streak >= 8 {
                    self.state = GOV_DRAINING_TO_EXTRAP;
                    self.stable_streak = 0;
                    GovernorOutput {
                        active_mode: K_MODE_EXTRAPOLATE,
                        allow_generate: false,
                    }
                } else {
                    GovernorOutput {
                        active_mode: K_MODE_INTERPOLATE,
                        allow_generate: true,
                    }
                }
            }
            GOV_DRAINING_TO_EXTRAP => {
                self.state = GOV_EXTRAP;
                GovernorOutput {
                    active_mode: K_MODE_EXTRAPOLATE,
                    allow_generate: true,
                }
            }
            GOV_EXTRAP => {
                if self.stable_streak >= 24 {
                    self.state = GOV_PRIMING_TO_INTERP;
                    self.spike_streak = 0;
                    self.low_fps_streak = 0;
                    GovernorOutput {
                        active_mode: K_MODE_INTERPOLATE,
                        allow_generate: false,
                    }
                } else {
                    GovernorOutput {
                        active_mode: K_MODE_EXTRAPOLATE,
                        allow_generate: true,
                    }
                }
            }
            GOV_PRIMING_TO_INTERP => {
                if cut || severe_spike || moderate_spike || low_fps {
                    self.state = GOV_EXTRAP;
                    self.stable_streak = 0;
                    GovernorOutput {
                        active_mode: K_MODE_EXTRAPOLATE,
                        allow_generate: true,
                    }
                } else {
                    self.state = GOV_INTERP;
                    GovernorOutput {
                        active_mode: K_MODE_INTERPOLATE,
                        allow_generate: true,
                    }
                }
            }
            _ => GovernorOutput {
                active_mode: K_MODE_INTERPOLATE,
                allow_generate: true,
            },
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct TargetFrame {
    pub now: i64,
    pub width: i32,
    pub height: i32,
    pub transform: u32,
    pub refresh_ns: i64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct TargetDecision {
    pub process: bool,
    pub resize: bool,
    pub release_luwes: bool,
    pub generate: bool,
    pub active_mode: u8,
    pub plan: PacerPlan,
}

impl Default for TargetDecision {
    fn default() -> Self {
        Self {
            process: false,
            resize: false,
            release_luwes: false,
            generate: false,
            active_mode: K_MODE_EXTRAPOLATE,
            plan: PacerPlan::default(),
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct TargetState {
    pub gate: EngagementGate,
    pub governor: DynamicModeGovernor,
    pub width: i32,
    pub height: i32,
    pub transform: u32,
    pub last_frame_now: i64,
    pub last_configured_mode: u8,
    pub luwes_on: bool,
    pub history: bool,
}

impl Default for TargetState {
    fn default() -> Self {
        Self {
            gate: EngagementGate::default(),
            governor: DynamicModeGovernor::default(),
            width: 0,
            height: 0,
            transform: 0,
            last_frame_now: 0,
            last_configured_mode: K_MODE_EXTRAPOLATE,
            luwes_on: false,
            history: false,
        }
    }
}

impl TargetState {
    pub fn begin(
        &mut self,
        pacer: &mut Pacer,
        frame: &TargetFrame,
        luwes: &LuwesSettings,
    ) -> TargetDecision {
        let mut d = TargetDecision::default();
        if frame.width != self.width
            || frame.height != self.height
            || frame.transform != self.transform
        {
            d.resize = true;
            self.width = frame.width;
            self.height = frame.height;
            self.transform = frame.transform;
            self.history = false;
        }
        let engaged = self.gate.check(frame.now);
        let on = luwes.on();
        if self.luwes_on && !on {
            d.release_luwes = true;
            self.history = false;
            pacer.reset();
            self.governor.reset(K_MODE_INTERPOLATE);
        }
        self.luwes_on = on;
        let interval_ns = if self.last_frame_now > 0 && frame.now > self.last_frame_now {
            frame.now - self.last_frame_now
        } else {
            0
        };
        self.last_frame_now = frame.now;
        if !self.luwes_on || !engaged {
            pacer.pass(frame.now);
            self.history = false;
            d.active_mode = if luwes.mode == K_MODE_DYNAMIC {
                K_MODE_INTERPOLATE
            } else {
                luwes.mode
            };
            return d;
        }
        if luwes.mode != self.last_configured_mode {
            self.last_configured_mode = luwes.mode;
            if luwes.mode == K_MODE_DYNAMIC {
                self.governor.reset(K_MODE_INTERPOLATE);
            }
        }
        d.process = true;
        let req = PacerRequest {
            multiplier: luwes.multiplier,
            target_fps: luwes.target_fps,
            min_fps: luwes.min_fps,
            pacing: luwes.pacing,
            cap_real: luwes.cap_real,
            low_latency: luwes.low_latency,
        };
        d.plan = pacer.begin(frame.now, &req, frame.refresh_ns);
        let allow_gen = if luwes.mode == K_MODE_DYNAMIC {
            let gov = self.governor.step(interval_ns, pacer.interval_ms);
            d.active_mode = gov.active_mode;
            gov.allow_generate
        } else {
            d.active_mode = luwes.mode;
            true
        };
        d.generate = self.history && allow_gen && !d.plan.bypassed && d.plan.multiplier > 1;
        d
    }

    pub fn inherit(&mut self, old: &TargetState) {
        self.gate = old.gate;
        self.governor = old.governor;
        self.last_frame_now = old.last_frame_now;
        self.last_configured_mode = old.last_configured_mode;
        self.luwes_on = old.luwes_on;
    }
}
