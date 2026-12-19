// SPDX-FileCopyrightText: IRedDragonICY
// SPDX-License-Identifier: LicenseRef-IRedDragonICY-NC-1.0

//! Clean-room `VK_NV_optical_flow` session state machine and frame-time budget governor.
//!
//! Shared by both Video (`video/motion.cpp`) and Game (`luwes/vulkan.cpp`). Zero allocation,
//! integer EWMA smoothing, automatic performance-level / grid step-down and hysteresis fallback
//! to compute `motion.comp` if hardware OFE stalls or rejects a resolution.

pub const OF_PHASE_UNINIT: u8 = 0;
pub const OF_PHASE_HW_ACTIVE: u8 = 1;
pub const OF_PHASE_FALLBACK_COMPUTE: u8 = 2;
pub const OF_PHASE_FALLBACK_REJECTED: u8 = 3;
pub const OF_PHASE_ERROR: u8 = 4;

pub const OF_REJECT_NONE: u8 = 0;
pub const OF_REJECT_SIZE_TOO_SMALL: u8 = 1;
pub const OF_REJECT_SIZE_TOO_LARGE: u8 = 2;
pub const OF_REJECT_UNSUPPORTED_GRID: u8 = 3;
pub const OF_REJECT_OVER_BUDGET: u8 = 4;
pub const OF_REJECT_DRIVER_ERROR: u8 = 5;

pub const OF_PERF_SLOW: u8 = 0;
pub const OF_PERF_MEDIUM: u8 = 1;
pub const OF_PERF_FAST: u8 = 2;

pub const OF_GRID_4X4_BIT: u32 = 0x4;
pub const OF_GRID_8X8_BIT: u32 = 0x8;

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OfSessionConfig {
    pub input_width: u32,
    pub input_height: u32,
    pub min_width: u32,
    pub min_height: u32,
    pub max_width: u32,
    pub max_height: u32,
    pub grid_size: u32,
    pub perf_level: u32,
    pub target_budget_ns: u64,
    pub fallback_streak_limit: u32,
    pub recover_streak_limit: u32,
    pub supported_grids_mask: u32,
    pub is_video: u8,
    pub _pad: [u8; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OfSessionState {
    pub aligned_width: u32,
    pub aligned_height: u32,
    pub grid_width: u32,
    pub grid_height: u32,
    pub smoothed_time_ns: u64,
    pub over_budget_streak: u32,
    pub under_budget_streak: u32,
    pub phase: u8,
    pub grid_size: u8,
    pub perf_level: u8,
    pub need_recreate: u8,
    pub reject_reason: u8,
    pub _pad: [u8; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OfSessionDecision {
    pub aligned_width: u32,
    pub aligned_height: u32,
    pub grid_width: u32,
    pub grid_height: u32,
    pub use_hw_ofe: u8,
    pub recreate_session: u8,
    pub grid_size: u8,
    pub perf_level: u8,
    pub reject_reason: u8,
    pub phase: u8,
    pub _pad: [u8; 2],
}

#[inline]
pub const fn align_up_u32(val: u32, align: u32) -> u32 {
    if align <= 1 {
        return val;
    }
    let rem = val % align;
    if rem == 0 {
        val
    } else {
        val.saturating_add(align - rem)
    }
}

#[inline]
fn grid_bit(grid_size: u8) -> u32 {
    match grid_size {
        4 => OF_GRID_4X4_BIT,
        8 => OF_GRID_8X8_BIT,
        _ => 0,
    }
}

#[inline]
fn pick_grid(requested: u32, mask: u32) -> Option<u8> {
    if mask == 0 {
        return None;
    }
    let want: u8 = if requested == 4 { 4 } else { 8 };
    if (mask & grid_bit(want)) != 0 {
        return Some(want);
    }
    if (mask & OF_GRID_8X8_BIT) != 0 {
        return Some(8);
    }
    if (mask & OF_GRID_4X4_BIT) != 0 {
        return Some(4);
    }
    None
}

impl OfSessionState {
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    #[inline]
    fn decision(&self, recreate: bool) -> OfSessionDecision {
        OfSessionDecision {
            aligned_width: self.aligned_width,
            aligned_height: self.aligned_height,
            grid_width: self.grid_width,
            grid_height: self.grid_height,
            use_hw_ofe: if self.phase == OF_PHASE_HW_ACTIVE { 1 } else { 0 },
            recreate_session: if recreate { 1 } else { 0 },
            grid_size: self.grid_size,
            perf_level: self.perf_level,
            reject_reason: self.reject_reason,
            phase: self.phase,
            _pad: [0; 2],
        }
    }

    pub fn configure(&mut self, cfg: &OfSessionConfig) -> OfSessionDecision {
        let Some(grid) = pick_grid(cfg.grid_size, cfg.supported_grids_mask) else {
            self.phase = OF_PHASE_FALLBACK_REJECTED;
            self.reject_reason = OF_REJECT_UNSUPPORTED_GRID;
            self.need_recreate = 0;
            return self.decision(false);
        };

        let min_w = if cfg.min_width > 0 { cfg.min_width } else { 64 };
        let min_h = if cfg.min_height > 0 { cfg.min_height } else { 64 };
        let max_w = if cfg.max_width > 0 { cfg.max_width } else { 4096 };
        let max_h = if cfg.max_height > 0 { cfg.max_height } else { 4096 };

        if cfg.input_width < min_w || cfg.input_height < min_h {
            self.phase = OF_PHASE_FALLBACK_REJECTED;
            self.reject_reason = OF_REJECT_SIZE_TOO_SMALL;
            self.need_recreate = 0;
            return self.decision(false);
        }

        let aligned_w = align_up_u32(cfg.input_width, grid as u32);
        let aligned_h = align_up_u32(cfg.input_height, grid as u32);

        if aligned_w > max_w || aligned_h > max_h {
            self.phase = OF_PHASE_FALLBACK_REJECTED;
            self.reject_reason = OF_REJECT_SIZE_TOO_LARGE;
            self.need_recreate = 0;
            return self.decision(false);
        }

        let grid_w = aligned_w / (grid as u32);
        let grid_h = aligned_h / (grid as u32);
        let perf = (cfg.perf_level.min(OF_PERF_FAST as u32)) as u8;

        let changed = self.phase != OF_PHASE_HW_ACTIVE
            || self.aligned_width != aligned_w
            || self.aligned_height != aligned_h
            || self.grid_size != grid
            || self.perf_level != perf;

        self.aligned_width = aligned_w;
        self.aligned_height = aligned_h;
        self.grid_width = grid_w;
        self.grid_height = grid_h;
        self.grid_size = grid;
        self.perf_level = perf;
        self.over_budget_streak = 0;
        self.under_budget_streak = 0;
        self.reject_reason = OF_REJECT_NONE;
        self.phase = OF_PHASE_HW_ACTIVE;
        self.need_recreate = if changed { 1 } else { 0 };

        self.decision(changed)
    }

    pub fn observe_frame_time(
        &mut self,
        cfg: &OfSessionConfig,
        elapsed_ns: u64,
    ) -> OfSessionDecision {
        if self.phase == OF_PHASE_UNINIT
            || self.phase == OF_PHASE_FALLBACK_REJECTED
            || self.phase == OF_PHASE_ERROR
        {
            return self.decision(false);
        }

        // Integer EWMA: ema = (ema * 7 + sample) / 8 (zero float ops on hot path).
        if self.smoothed_time_ns == 0 {
            self.smoothed_time_ns = elapsed_ns;
        } else {
            self.smoothed_time_ns =
                (self.smoothed_time_ns.saturating_mul(7).saturating_add(elapsed_ns)) / 8;
        }

        if cfg.target_budget_ns == 0 {
            self.need_recreate = 0;
            return self.decision(false);
        }

        let fallback_limit = cfg.fallback_streak_limit.max(1);
        let recover_limit = cfg.recover_streak_limit.max(1);
        let recover_thresh = (cfg.target_budget_ns.saturating_mul(3)) / 4; // 75% budget

        if self.phase == OF_PHASE_HW_ACTIVE {
            if self.smoothed_time_ns > cfg.target_budget_ns {
                self.over_budget_streak = self.over_budget_streak.saturating_add(1);
                self.under_budget_streak = 0;
                if self.over_budget_streak >= fallback_limit {
                    self.over_budget_streak = 0;
                    // Step 1: relax perf_level toward FAST before dropping grid or falling back.
                    if self.perf_level < OF_PERF_FAST {
                        self.perf_level += 1;
                        self.need_recreate = 1;
                        return self.decision(true);
                    }
                    // Step 2: widen grid 4x4 -> 8x8 if supported.
                    if self.grid_size == 4 && (cfg.supported_grids_mask & OF_GRID_8X8_BIT) != 0 {
                        self.grid_size = 8;
                        self.aligned_width = align_up_u32(cfg.input_width, 8);
                        self.aligned_height = align_up_u32(cfg.input_height, 8);
                        self.grid_width = self.aligned_width / 8;
                        self.grid_height = self.aligned_height / 8;
                        self.need_recreate = 1;
                        return self.decision(true);
                    }
                    // Step 3: fall back to compute motion.comp.
                    self.phase = OF_PHASE_FALLBACK_COMPUTE;
                    self.reject_reason = OF_REJECT_OVER_BUDGET;
                    self.need_recreate = 0;
                    return self.decision(false);
                }
            } else {
                self.over_budget_streak = 0;
            }
            self.need_recreate = 0;
            return self.decision(false);
        }

        // Currently in OF_PHASE_FALLBACK_COMPUTE: check for hysteresis recovery.
        if self.smoothed_time_ns <= recover_thresh {
            self.under_budget_streak = self.under_budget_streak.saturating_add(1);
            if self.under_budget_streak >= recover_limit {
                self.under_budget_streak = 0;
                self.phase = OF_PHASE_HW_ACTIVE;
                self.reject_reason = OF_REJECT_NONE;
                self.need_recreate = 1;
                return self.decision(true);
            }
        } else {
            self.under_budget_streak = 0;
        }
        self.need_recreate = 0;
        self.decision(false)
    }

    pub fn on_driver_reject(&mut self, reason: u8) -> OfSessionDecision {
        self.phase = OF_PHASE_FALLBACK_REJECTED;
        self.reject_reason = if reason == OF_REJECT_NONE {
            OF_REJECT_DRIVER_ERROR
        } else {
            reason
        };
        self.need_recreate = 0;
        self.over_budget_streak = 0;
        self.under_budget_streak = 0;
        self.decision(false)
    }
}
