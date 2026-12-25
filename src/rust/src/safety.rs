// SPDX-FileCopyrightText: IRedDragonICY
// SPDX-License-Identifier: LicenseRef-IRedDragonICY-NC-1.0

//! Pure-Rust `#![no_std]` zero-alloc crash-safety feature guard (`src/safety.cpp`).

use core::fmt::{self, Write};

pub const K_FEATURE_SHADING_RATE: u32 = 0;
pub const K_FEATURE_RAYS: u32 = 1;
pub const K_FEATURE_TRANSPARENCY_CUT: u32 = 2;
pub const K_FEATURE_COUNT: usize = 3;
pub const K_CLEAN_PRESENTS: u32 = 600;

/// NUL-terminated static feature names for logging and marker paths.
const K_FEATURE_NAMES_C: [&[u8]; K_FEATURE_COUNT] = [
    b"shading-rate\0",
    b"rays\0",
    b"transparency-cut\0",
];

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SafetyState {
    pub decided: [bool; K_FEATURE_COUNT],
    pub allowed: [bool; K_FEATURE_COUNT],
    pub armed: [bool; K_FEATURE_COUNT],
    pub presents: u32,
    pub cleared: bool,
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SafetyCheckKind {
    Invalid = 0,
    CachedFalse = 1,
    CachedTrue = 2,
    /// Probe existing marker; if absent, create & arm it.
    NeedProbeAndArm = 3,
    /// Process already cleared clean-presents; probe existing marker, do not arm a new orphan.
    NeedProbeOnly = 4,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SafetyCheckOutcome {
    pub allowed: bool,
    pub should_unlink: bool,
    pub should_log_disabled: bool,
}

#[inline]
pub fn feature_name_c(feature: u32) -> Option<&'static [u8]> {
    K_FEATURE_NAMES_C.get(feature as usize).copied()
}

#[inline]
pub fn feature_name_str(feature: u32) -> Option<&'static str> {
    let bytes = feature_name_c(feature)?;
    core::str::from_utf8(&bytes[..bytes.len() - 1]).ok()
}

impl SafetyState {
    pub const fn new() -> Self {
        Self {
            decided: [false; K_FEATURE_COUNT],
            allowed: [false; K_FEATURE_COUNT],
            armed: [false; K_FEATURE_COUNT],
            presents: 0,
            cleared: false,
        }
    }

    pub fn begin_check(&self, feature: u32) -> SafetyCheckKind {
        let idx = feature as usize;
        if idx >= K_FEATURE_COUNT {
            return SafetyCheckKind::Invalid;
        }
        if self.decided[idx] {
            return if self.allowed[idx] {
                SafetyCheckKind::CachedTrue
            } else {
                SafetyCheckKind::CachedFalse
            };
        }
        if self.cleared {
            SafetyCheckKind::NeedProbeOnly
        } else {
            SafetyCheckKind::NeedProbeAndArm
        }
    }

    pub fn finish_check(
        &mut self,
        feature: u32,
        marker_exists: bool,
        marker_created: bool,
    ) -> Option<SafetyCheckOutcome> {
        let idx = feature as usize;
        if idx >= K_FEATURE_COUNT {
            return None;
        }
        self.decided[idx] = true;
        if marker_exists {
            self.allowed[idx] = false;
            self.armed[idx] = false;
            Some(SafetyCheckOutcome {
                allowed: false,
                should_unlink: true,
                should_log_disabled: true,
            })
        } else {
            self.allowed[idx] = true;
            self.armed[idx] = marker_created && !self.cleared;
            Some(SafetyCheckOutcome {
                allowed: true,
                should_unlink: false,
                should_log_disabled: false,
            })
        }
    }

    /// Marks the process clean and returns a bitmask of armed features whose markers must be
    /// unlinked (`bit f` set iff `armed[f]` was true). Idempotent once cleared.
    pub fn mark_cleared(&mut self) -> u8 {
        if self.cleared {
            return 0;
        }
        self.cleared = true;
        let mut mask = 0u8;
        let mut i = 0usize;
        while i < K_FEATURE_COUNT {
            if self.armed[i] {
                mask |= 1u8 << i;
                self.armed[i] = false;
            }
            i += 1;
        }
        mask
    }

    /// Advances the present counter and clears armed markers upon reaching `K_CLEAN_PRESENTS`.
    pub fn on_present(&mut self) -> u8 {
        if self.cleared {
            return 0;
        }
        self.presents = self.presents.saturating_add(1);
        if self.presents < K_CLEAN_PRESENTS {
            return 0;
        }
        self.mark_cleared()
    }
}

struct FixedBuf<'a> {
    buf: &'a mut [u8],
    pos: usize,
    overflow: bool,
}

impl<'a> FixedBuf<'a> {
    fn new(buf: &'a mut [u8]) -> Self {
        Self {
            buf,
            pos: 0,
            overflow: false,
        }
    }

    fn finish_cstr(self) -> usize {
        if self.overflow || self.buf.is_empty() || self.pos >= self.buf.len() {
            if !self.buf.is_empty() {
                self.buf[0] = 0;
            }
            return 0;
        }
        self.buf[self.pos] = 0;
        self.pos
    }
}

impl Write for FixedBuf<'_> {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        let bytes = s.as_bytes();
        // Reserve 1 byte for trailing NUL.
        let avail = self.buf.len().saturating_sub(1).saturating_sub(self.pos);
        if bytes.len() > avail {
            self.overflow = true;
            return Err(fmt::Error);
        }
        self.buf[self.pos..self.pos + bytes.len()].copy_from_slice(bytes);
        self.pos += bytes.len();
        Ok(())
    }
}

/// Formats `"/data/user/<user_id>/<package>/cache/framefx-running-<name>\0"` into `out`.
/// Returns bytes written excluding the NUL terminator, or `0` on invalid input / truncation.
pub fn format_marker_path(user_id: u32, package: &[u8], feature: u32, out: &mut [u8]) -> usize {
    if package.is_empty() || out.is_empty() {
        if !out.is_empty() {
            out[0] = 0;
        }
        return 0;
    }
    let Some(name) = feature_name_str(feature) else {
        out[0] = 0;
        return 0;
    };
    let Ok(pkg_str) = core::str::from_utf8(package) else {
        out[0] = 0;
        return 0;
    };
    let mut w = FixedBuf::new(out);
    if write!(w, "/data/user/{user_id}/{pkg_str}/cache/framefx-running-{name}").is_err() {
        return w.finish_cstr();
    }
    w.finish_cstr()
}
