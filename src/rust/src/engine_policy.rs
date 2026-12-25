// SPDX-FileCopyrightText: IRedDragonICY
// SPDX-License-Identifier: LicenseRef-IRedDragonICY-NC-1.0

//! Engine video-proxy arbitration policy (`src/engine.cpp`) and rays geometry/buffer arithmetic
//! (`src/rays.cpp`). `#![no_std]` zero-alloc.

pub const K_VIDEO_STATE_OFF: u8 = 0;
pub const K_VIDEO_STATE_WAITING: u8 = 1;
pub const K_VIDEO_STATE_RUNNING: u8 = 2;
pub const K_VIDEO_STATE_DECLINED: u8 = 3;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct VideoSlotCandidate {
    pub id: u64,
    pub seq: u64,
    pub frames: u32,
    pub fps: f32,
    pub state: u8,
    pub _pad: [u8; 7],
}

#[inline]
pub fn video_state_rank(state: u8) -> i32 {
    match state {
        K_VIDEO_STATE_RUNNING => 3,
        K_VIDEO_STATE_WAITING => 2,
        K_VIDEO_STATE_DECLINED => 1,
        _ => 0,
    }
}

/// Arbitrates the winning video proxy slot by lexicographical tuple `(rank, frames, fps, seq)`.
/// Returns the winning `id` (or `0` when `slots` is empty).
pub fn arbitrate_video(slots: &[VideoSlotCandidate]) -> u64 {
    let mut best: Option<&VideoSlotCandidate> = None;
    for s in slots {
        match best {
            None => best = Some(s),
            Some(b) => {
                let r = video_state_rank(s.state);
                let br = video_state_rank(b.state);
                let better = if r != br {
                    r > br
                } else if s.frames != b.frames {
                    s.frames > b.frames
                } else if s.fps != b.fps {
                    s.fps > b.fps
                } else {
                    s.seq > b.seq
                };
                if better {
                    best = Some(s);
                }
            }
        }
    }
    best.map_or(0, |b| b.id)
}

#[inline]
pub fn rays_mix_key(h: u64, v: u64) -> u64 {
    (h ^ v).wrapping_mul(0x0100_0000_01B3)
}

#[inline]
pub fn rays_captured_vertices(is_triangle_list: bool, count: u32, instances: u32) -> u64 {
    let per_instance = if is_triangle_list {
        (count - (count % 3)) as u64
    } else if count < 3 {
        0u64
    } else {
        3u64 * ((count - 2) as u64)
    };
    per_instance.saturating_mul(instances as u64)
}

#[inline]
pub fn rays_align_up(v: u64, a: u64) -> u64 {
    if a == 0 {
        return v;
    }
    v.saturating_add(a - 1) / a * a
}

#[inline]
pub fn rays_power_of_two_at_least(v: u64) -> u64 {
    if v <= 1 {
        return 1;
    }
    v.checked_next_power_of_two().unwrap_or(1u64 << 63)
}
