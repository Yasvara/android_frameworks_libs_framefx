// SPDX-FileCopyrightText: IRedDragonICY
// SPDX-License-Identifier: LicenseRef-IRedDragonICY-NC-1.0

//! Binary channel container validation, seqlock snapshot, section decoders, and status encoders.
//! Zero-allocation `#![no_std]` implementation matching `include/framefx/channel.h`.

use core::sync::atomic::{fence, AtomicU32, Ordering};

pub const K_CHANNEL_MAGIC: u32 = 0x4358_4646; // "FFXC"
pub const K_CHANNEL_VERSION: u16 = 1;
pub const K_CHANNEL_SIZE: usize = 4096;
pub const K_MAX_SECTIONS: usize = 8;
pub const K_SECTION_TABLE_OFFSET: usize = 16;
pub const K_SECTION_DATA_OFFSET: usize = 80;
pub const K_SEQUENCE_OFFSET: usize = 8;

pub const K_SECTION_LUWES: u8 = 1;
pub const K_SECTION_KELIR: u8 = 2;
pub const K_SECTION_LAPIS: u8 = 3;
pub const K_SECTION_UPSCALE: u8 = 4;
pub const K_SECTION_TEXTURE: u8 = 5;
pub const K_SECTION_VIDEO_KELIR: u8 = 6;
pub const K_SECTION_VIDEO: u8 = 7;

pub const K_LUWES_SECTION_SIZE: usize = 8;
pub const K_LUWES_MAJOR: u8 = 1;
pub const K_LUWES_LEGACY_FLAG0: u8 = 1 << 0;
pub const K_LUWES_OWN_ENGINE: u8 = 1 << 1;
pub const K_LUWES_PACING_TARGET: u8 = 1 << 2;
pub const K_LUWES_CAP_REAL: u8 = 1 << 3;
pub const K_LUWES_LOW_LATENCY: u8 = 1 << 4;
pub const K_LUWES_PRESENT_MODE_SHIFT: u8 = 5;
pub const K_LUWES_PRESENT_MODE_MASK: u8 = 3 << K_LUWES_PRESENT_MODE_SHIFT;
pub const K_MIN_MULTIPLIER: i32 = 2;
pub const K_MAX_MULTIPLIER: i32 = 4;
pub const K_MIN_TARGET_FPS: i32 = 30;
pub const K_MAX_TARGET_FPS: i32 = 240;
pub const K_MIN_BASE_CAP_FPS: i32 = 20;
pub const K_MAX_BASE_CAP_FPS: i32 = 120;
pub const K_MIN_FLOOR_FPS: i32 = 15;
pub const K_MAX_FLOOR_FPS: i32 = 60;
pub const K_QUALITY_BALANCED: u8 = 0;
pub const K_QUALITY_CLEAN: u8 = 1;
pub const K_QUALITY_PERFORMANCE: u8 = 2;

pub const K_MODE_EXTRAPOLATE: u8 = 0;
pub const K_MODE_INTERPOLATE: u8 = 1;
pub const K_MODE_DYNAMIC: u8 = 2;

pub const K_PACING_MULTIPLIER: u8 = 0;
pub const K_PACING_TARGET_FPS: u8 = 1;

pub const K_VIDEO_SECTION_SIZE: usize = 8;
pub const K_VIDEO_MAJOR: u8 = 1;
pub const K_VIDEO_UPSCALE: u8 = 1 << 0;
pub const K_VIDEO_AFME: u8 = 1 << 1;
pub const K_MIN_VIDEO_HZ: u8 = 48;

pub const K_LAPIS_SECTION_SIZE: usize = 4;
pub const K_LAPIS_MAJOR: u8 = 1;
pub const K_LAPIS_MODE_AUTO: u8 = 1;
pub const K_LAPIS_HIDE_HUD: u8 = 1 << 0;
pub const K_LAPIS_TEXT_TAP: u8 = 1 << 1;
pub const K_LAPIS_WHOLE_SCREEN: u8 = 1 << 2;
pub const K_LAPIS_SOUND_TAP: u8 = 1 << 3;
pub const K_LAPIS_SOUND_PATCH: u8 = 1 << 4;

pub const K_UPSCALE_SECTION_SIZE: usize = 4;
pub const K_UPSCALE_MAJOR: u8 = 1;
pub const K_UPSCALE_MODE_AUTO: u8 = 1;
pub const K_UPSCALE_FILTER_SPATIAL: u8 = 1;

pub const K_TEXTURE_SECTION_SIZE: usize = 4;
pub const K_TEXTURE_MAJOR: u8 = 1;
pub const K_SHADING_RATE_MASK: u8 = 0x03;
pub const K_SHADING_ADAPTIVE: u8 = 0x80;
pub const K_MIN_LOD_BIAS_EIGHTHS: i32 = -16;

pub const K_STATUS_MAGIC: u32 = 0x5358_4646; // "FFXS"
pub const K_STATUS_VERSION: u16 = 1;
pub const K_STATUS_SIZE: usize = 4096;

pub const K_LUWES_STATUS_SIZE: usize = 48;
pub const K_LUWES_STATUS_SCENE: u8 = 1 << 0;
pub const K_LUWES_STATUS_HW_OPTICAL_FLOW: u8 = 1 << 1;
pub const K_LUWES_STATUS_DEPTH: u8 = 1 << 2;
pub const K_LUWES_STATUS_GAME_VEL: u8 = 1 << 3;
pub const K_LUWES_STATUS_BYPASSED: u8 = 1 << 4;

pub const K_LAPIS_STATUS_SIZE: usize = 16;
pub const K_UPSCALE_STATUS_SIZE: usize = 24;
pub const K_KELIR_STATUS_SIZE: usize = 200;
pub const K_KELIR_SWATCH_BYTES: usize = 8 * 3;
pub const K_KELIR_CURVES_BYTES: usize = 8 * 17;

pub const K_VIDEO_STATUS_SIZE: usize = 48;
pub const K_VIDEO_STATUS_UPSCALED: u8 = 1 << 0;
pub const K_VIDEO_STATUS_SUPERRES: u8 = 1 << 1;
pub const K_VIDEO_STATUS_HW_OPTICAL_FLOW: u8 = 1 << 2;

#[inline]
fn read_u16(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}

#[inline]
fn read_u32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

#[inline]
fn put_u16(out: &mut [u8], off: usize, v: u16) {
    let bytes = v.to_le_bytes();
    out[off] = bytes[0];
    out[off + 1] = bytes[1];
}

#[inline]
fn put_u32(out: &mut [u8], off: usize, v: u32) {
    let bytes = v.to_le_bytes();
    out[off..off + 4].copy_from_slice(&bytes);
}

#[inline]
fn put_f32(out: &mut [u8], off: usize, v: f32) {
    put_u32(out, off, v.to_bits());
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct SectionSpan {
    pub offset: u16,
    pub length: u16,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct DecodedChannel {
    pub sequence: u32,
    pub luwes: SectionSpan,
    pub kelir: SectionSpan,
    pub lapis: SectionSpan,
    pub upscale: SectionSpan,
    pub texture: SectionSpan,
    pub video_kelir: SectionSpan,
    pub video: SectionSpan,
}

pub fn decode_channel(bytes: &[u8; K_CHANNEL_SIZE]) -> Option<DecodedChannel> {
    if read_u32(bytes, 0) != K_CHANNEL_MAGIC
        || read_u16(bytes, 4) != K_CHANNEL_VERSION
        || read_u16(bytes, 6) != K_CHANNEL_SIZE as u16
    {
        return None;
    }
    let sequence = read_u32(bytes, K_SEQUENCE_OFFSET);
    let count = bytes[12] as usize;
    if (sequence & 1) != 0 || count > K_MAX_SECTIONS || bytes[13] != 0 || read_u16(bytes, 14) != 0 {
        return None;
    }

    let mut out = DecodedChannel {
        sequence,
        ..DecodedChannel::default()
    };
    let mut seen: u32 = 0;
    let mut starts = [0usize; K_MAX_SECTIONS];
    let mut ends = [0usize; K_MAX_SECTIONS];

    for i in 0..count {
        let base = K_SECTION_TABLE_OFFSET + 8 * i;
        let id = bytes[base];
        let offset = read_u16(bytes, base + 2) as usize;
        let length = read_u16(bytes, base + 4) as usize;
        if id == 0 || id > 31 || bytes[base + 1] != 0 || read_u16(bytes, base + 6) != 0 {
            return None;
        }
        if (seen & (1u32 << id)) != 0 {
            return None;
        }
        if offset < K_SECTION_DATA_OFFSET || length == 0 || offset + length > K_CHANNEL_SIZE {
            return None;
        }
        for j in 0..i {
            if offset < ends[j] && starts[j] < offset + length {
                return None;
            }
        }
        seen |= 1u32 << id;
        starts[i] = offset;
        ends[i] = offset + length;

        let span = SectionSpan {
            offset: offset as u16,
            length: length as u16,
        };
        match id {
            K_SECTION_LUWES => out.luwes = span,
            K_SECTION_KELIR => out.kelir = span,
            K_SECTION_LAPIS => out.lapis = span,
            K_SECTION_UPSCALE => out.upscale = span,
            K_SECTION_TEXTURE => out.texture = span,
            K_SECTION_VIDEO_KELIR => out.video_kelir = span,
            K_SECTION_VIDEO => out.video = span,
            _ => {}
        }
    }
    Some(out)
}

/// Copies a consistent snapshot out of a shared-memory channel under its seqlock.
///
/// # Safety
/// `shared` must point to at least `K_CHANNEL_SIZE` readable bytes aligned to 4 bytes at offset 8.
/// `out` must point to at least `K_CHANNEL_SIZE` writable bytes, non-overlapping with `shared`.
pub unsafe fn snapshot_channel(shared: *const u8, out: *mut u8) -> bool {
    // SAFETY: Caller guarantees `shared` and `out` are non-overlapping 4096-byte regions
    // with 4-byte alignment at `K_SEQUENCE_OFFSET`.
    unsafe {
        let word = shared.add(K_SEQUENCE_OFFSET) as *const AtomicU32;
        for _ in 0..4 {
            let before = (*word).load(Ordering::Acquire);
            if (before & 1) != 0 {
                continue;
            }
            core::ptr::copy_nonoverlapping(shared, out, K_CHANNEL_SIZE);
            fence(Ordering::Acquire);
            if (*word).load(Ordering::Relaxed) == before {
                let seq_bytes = before.to_le_bytes();
                core::ptr::copy_nonoverlapping(seq_bytes.as_ptr(), out.add(K_SEQUENCE_OFFSET), 4);
                return true;
            }
        }
        false
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LuwesSettings {
    pub multiplier: i32,
    pub target_fps: i32,
    pub min_fps: i32,
    pub surface_hz: i32,
    pub mode: u8,
    pub pacing: u8,
    pub present_mode: u8,
    pub quality: u8,
    pub own_engine: bool,
    pub cap_real: bool,
    pub low_latency: bool,
}

impl Default for LuwesSettings {
    fn default() -> Self {
        Self {
            multiplier: 0,
            target_fps: 0,
            min_fps: 0,
            surface_hz: 0,
            mode: K_MODE_EXTRAPOLATE,
            pacing: K_PACING_MULTIPLIER,
            present_mode: 0,
            quality: K_QUALITY_BALANCED,
            own_engine: false,
            cap_real: false,
            low_latency: false,
        }
    }
}

impl LuwesSettings {
    #[inline]
    pub fn on(&self) -> bool {
        if self.pacing == K_PACING_TARGET_FPS {
            self.target_fps >= K_MIN_TARGET_FPS && self.target_fps <= K_MAX_TARGET_FPS
        } else {
            self.multiplier >= K_MIN_MULTIPLIER
        }
    }
}

pub fn decode_luwes(d: &[u8]) -> Option<LuwesSettings> {
    if d.len() != K_LUWES_SECTION_SIZE {
        return None;
    }
    let multiplier = d[1] as i32;
    let mode = d[2];
    let flags = d[3];
    let target_fps = d[4] as i32;
    let min_fps = d[5] as i32;
    let quality = d[6];
    let surface_hz = d[7] as i32;
    const KNOWN_FLAGS: u8 = K_LUWES_LEGACY_FLAG0
        | K_LUWES_OWN_ENGINE
        | K_LUWES_PACING_TARGET
        | K_LUWES_CAP_REAL
        | K_LUWES_LOW_LATENCY
        | K_LUWES_PRESENT_MODE_MASK;
    if d[0] != K_LUWES_MAJOR
        || mode > K_MODE_DYNAMIC
        || (flags & !KNOWN_FLAGS) != 0
        || (min_fps != 0 && !(K_MIN_FLOOR_FPS..=K_MAX_FLOOR_FPS).contains(&min_fps))
        || quality > K_QUALITY_PERFORMANCE
        || (surface_hz != 0 && !(K_MIN_TARGET_FPS..=K_MAX_TARGET_FPS).contains(&surface_hz))
    {
        return None;
    }
    let target_mode = (flags & K_LUWES_PACING_TARGET) != 0;
    let cap_real = (flags & K_LUWES_CAP_REAL) != 0;
    if target_mode {
        if multiplier != 0 || !(K_MIN_TARGET_FPS..=K_MAX_TARGET_FPS).contains(&target_fps) {
            return None;
        }
    } else {
        if multiplier != 0 && !(K_MIN_MULTIPLIER..=K_MAX_MULTIPLIER).contains(&multiplier) {
            return None;
        }
        if cap_real {
            if multiplier == 0 || !(K_MIN_BASE_CAP_FPS..=K_MAX_BASE_CAP_FPS).contains(&target_fps) {
                return None;
            }
        } else if target_fps != 0 {
            return None;
        }
    }
    Some(LuwesSettings {
        multiplier,
        target_fps: if target_mode || cap_real { target_fps } else { 0 },
        min_fps,
        surface_hz,
        mode,
        pacing: if target_mode {
            K_PACING_TARGET_FPS
        } else {
            K_PACING_MULTIPLIER
        },
        present_mode: (flags & K_LUWES_PRESENT_MODE_MASK) >> K_LUWES_PRESENT_MODE_SHIFT,
        quality,
        own_engine: (flags & K_LUWES_OWN_ENGINE) != 0,
        cap_real,
        low_latency: (flags & K_LUWES_LOW_LATENCY) != 0,
    })
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LapisSettings {
    pub mode: u8,
    pub hide_hud: bool,
    pub text_tap: bool,
    pub whole_screen: bool,
    pub sound_tap: bool,
    pub sound_patch: bool,
}

pub fn decode_lapis(d: &[u8]) -> Option<LapisSettings> {
    const KNOWN: u8 = K_LAPIS_HIDE_HUD
        | K_LAPIS_TEXT_TAP
        | K_LAPIS_WHOLE_SCREEN
        | K_LAPIS_SOUND_TAP
        | K_LAPIS_SOUND_PATCH;
    if d.len() != K_LAPIS_SECTION_SIZE
        || d[0] != K_LAPIS_MAJOR
        || d[1] > K_LAPIS_MODE_AUTO
        || (d[2] & !KNOWN) != 0
        || d[3] != 0
    {
        return None;
    }
    let sound_tap = (d[2] & K_LAPIS_SOUND_TAP) != 0;
    Some(LapisSettings {
        mode: d[1],
        hide_hud: (d[2] & K_LAPIS_HIDE_HUD) != 0,
        text_tap: (d[2] & K_LAPIS_TEXT_TAP) != 0,
        whole_screen: (d[2] & K_LAPIS_WHOLE_SCREEN) != 0,
        sound_tap,
        sound_patch: sound_tap && (d[2] & K_LAPIS_SOUND_PATCH) != 0,
    })
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UpscaleSettings {
    pub mode: u8,
    pub method: u8,
    pub sharpness: u8,
    pub written: bool,
}

pub fn decode_upscale(d: &[u8]) -> Option<UpscaleSettings> {
    if d.len() != K_UPSCALE_SECTION_SIZE
        || d[0] != K_UPSCALE_MAJOR
        || d[1] > K_UPSCALE_MODE_AUTO
        || d[2] > K_UPSCALE_FILTER_SPATIAL
    {
        return None;
    }
    Some(UpscaleSettings {
        mode: d[1],
        method: d[2],
        sharpness: d[3],
        written: true,
    })
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextureSettings {
    pub anisotropy: i32,
    pub lod_bias_eighths: i32,
    pub shading_rate: i32,
    pub shading_adaptive: bool,
}

pub fn decode_texture(d: &[u8]) -> Option<TextureSettings> {
    if d.len() != K_TEXTURE_SECTION_SIZE
        || d[0] != K_TEXTURE_MAJOR
        || (d[3] & !(K_SHADING_RATE_MASK | K_SHADING_ADAPTIVE)) != 0
        || ((d[3] & K_SHADING_ADAPTIVE) != 0 && (d[3] & K_SHADING_RATE_MASK) == 0)
    {
        return None;
    }
    let anisotropy = d[1] as i32;
    let bias = (d[2] as i8) as i32;
    if !matches!(anisotropy, 0 | 2 | 4 | 8 | 16) || !(K_MIN_LOD_BIAS_EIGHTHS..=0).contains(&bias) {
        return None;
    }
    Some(TextureSettings {
        anisotropy,
        lod_bias_eighths: bias,
        shading_rate: (d[3] & K_SHADING_RATE_MASK) as i32,
        shading_adaptive: (d[3] & K_SHADING_ADAPTIVE) != 0,
    })
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VideoSettings {
    pub motion_hz: i32,
    pub display_long: i32,
    pub display_short: i32,
    pub smoothness: f32,
    pub upscale: bool,
    pub afme: bool,
}

pub fn decode_video(d: &[u8]) -> Option<VideoSettings> {
    if d.len() != K_VIDEO_SECTION_SIZE
        || d[0] != K_VIDEO_MAJOR
        || (d[1] != 0 && d[1] < K_MIN_VIDEO_HZ)
        || (d[2] & !(K_VIDEO_UPSCALE | K_VIDEO_AFME)) != 0
    {
        return None;
    }
    Some(VideoSettings {
        motion_hz: d[1] as i32,
        display_long: read_u16(d, 4) as i32,
        display_short: read_u16(d, 6) as i32,
        smoothness: (d[3] as f32) / 255.0,
        upscale: (d[2] & K_VIDEO_UPSCALE) != 0,
        afme: false,
    })
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct UpscaleStatus {
    pub state: u8,
    pub reason: u8,
    pub method: u8,
    pub real_frames_per_10s: u16,
    pub scene_width: u16,
    pub scene_height: u16,
    pub width: u16,
    pub height: u16,
    pub drawn_width: u16,
    pub drawn_height: u16,
    pub gpu_ns: u32,
}

pub fn encode_upscale_status(s: &UpscaleStatus, out: &mut [u8; K_UPSCALE_STATUS_SIZE]) {
    out.fill(0);
    out[0] = s.state;
    out[1] = s.reason;
    put_u16(out, 2, s.real_frames_per_10s);
    put_u16(out, 4, s.scene_width);
    put_u16(out, 6, s.scene_height);
    put_u16(out, 8, s.width);
    put_u16(out, 10, s.height);
    put_u32(out, 12, s.gpu_ns);
    out[16] = s.method;
    put_u16(out, 18, s.drawn_width);
    put_u16(out, 20, s.drawn_height);
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct LapisStatus {
    pub state: u8,
    pub tier: u8,
    pub roles: u8,
    pub miss: u8,
    pub scene_width: u16,
    pub scene_height: u16,
}

pub fn encode_lapis_status(s: &LapisStatus, out: &mut [u8; K_LAPIS_STATUS_SIZE]) {
    out.fill(0);
    out[0] = s.state;
    out[1] = s.tier;
    out[2] = s.roles;
    out[3] = s.miss;
    put_u16(out, 4, s.scene_width);
    put_u16(out, 6, s.scene_height);
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct LuwesStatus {
    pub state: u8,
    pub reason: u8,
    pub api: u8,
    pub source: u8,
    pub multiplier: u8,
    pub generated: u8,
    pub mode: u8,
    pub paced: bool,
    pub scene: bool,
    pub hw_optical_flow: bool,
    pub depth_active: bool,
    pub game_vel_active: bool,
    pub bypassed: bool,
    pub width: u16,
    pub height: u16,
    pub real_fps: f32,
    pub presented_fps: f32,
    pub panel_hz: f32,
    pub frames_generated: u32,
    pub gpu_ns: u32,
}

pub fn encode_luwes_status(s: &LuwesStatus, out: &mut [u8; K_LUWES_STATUS_SIZE]) {
    out.fill(0);
    out[0] = s.state;
    out[1] = s.reason;
    out[2] = s.api;
    out[3] = s.source;
    put_u16(out, 4, s.width);
    put_u16(out, 6, s.height);
    out[8] = s.multiplier;
    out[9] = s.generated;
    out[10] = s.mode;
    out[11] = if s.paced { 1 } else { 0 };
    put_f32(out, 12, s.real_fps);
    put_f32(out, 16, s.presented_fps);
    put_f32(out, 20, s.panel_hz);
    put_u32(out, 24, s.frames_generated);
    out[28] = (if s.scene { K_LUWES_STATUS_SCENE } else { 0 })
        | (if s.hw_optical_flow {
            K_LUWES_STATUS_HW_OPTICAL_FLOW
        } else {
            0
        })
        | (if s.depth_active { K_LUWES_STATUS_DEPTH } else { 0 })
        | (if s.game_vel_active { K_LUWES_STATUS_GAME_VEL } else { 0 })
        | (if s.bypassed { K_LUWES_STATUS_BYPASSED } else { 0 });
    put_u32(out, 32, s.gpu_ns);
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct KelirStatus {
    pub state: u8,
    pub reason: u8,
    pub api: u8,
    pub format: u8,
    pub rotation: u8,
    pub path: u8,
    pub reject: u8,
    pub width: u16,
    pub height: u16,
    pub applied_revision: u32,
    pub rejected_revision: u32,
    pub gpu_ns: u32,
    pub signature: u64,
    pub swatch: [u8; K_KELIR_SWATCH_BYTES],
    pub curves: [u8; K_KELIR_CURVES_BYTES],
}

pub fn encode_kelir_status(s: &KelirStatus, out: &mut [u8; K_KELIR_STATUS_SIZE]) {
    out.fill(0);
    out[0] = s.state;
    out[1] = s.reason;
    out[2] = s.api;
    out[3] = s.format;
    put_u16(out, 4, s.width);
    put_u16(out, 6, s.height);
    out[8] = s.rotation;
    out[9] = s.path;
    out[10] = s.reject;
    put_u32(out, 12, s.applied_revision);
    put_u32(out, 16, s.rejected_revision);
    put_u32(out, 20, s.gpu_ns);
    put_u32(out, 24, s.signature as u32);
    put_u32(out, 28, (s.signature >> 32) as u32);
    out[32..32 + K_KELIR_SWATCH_BYTES].copy_from_slice(&s.swatch);
    out[56..56 + K_KELIR_CURVES_BYTES].copy_from_slice(&s.curves);
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct VideoStatus {
    pub state: u8,
    pub reason: u8,
    pub upscaled: bool,
    pub superres: bool,
    pub hw_optical_flow: bool,
    pub source_width: u16,
    pub source_height: u16,
    pub width: u16,
    pub height: u16,
    pub fps: f32,
    pub gpu_ns: u32,
    pub frames: u32,
    pub dropped: u32,
    pub applied_revision: u32,
    pub presented_fps: f32,
    pub generated: u32,
    pub delay_us: u32,
}

pub fn encode_video_status(s: &VideoStatus, out: &mut [u8; K_VIDEO_STATUS_SIZE]) {
    out.fill(0);
    out[0] = s.state;
    out[1] = s.reason;
    put_u16(out, 4, s.source_width);
    put_u16(out, 6, s.source_height);
    put_u16(out, 8, s.width);
    put_u16(out, 10, s.height);
    put_f32(out, 12, s.fps);
    put_u32(out, 16, s.gpu_ns);
    put_u32(out, 20, s.frames);
    put_u32(out, 24, s.dropped);
    put_u32(out, 28, s.applied_revision);
    put_f32(out, 32, s.presented_fps);
    put_u32(out, 36, s.generated);
    let delay_100us = (s.delay_us / 100).min(u16::MAX as u32) as u16;
    put_u16(out, 40, delay_100us);
    out[42] = (if s.upscaled { K_VIDEO_STATUS_UPSCALED } else { 0 })
        | (if s.superres { K_VIDEO_STATUS_SUPERRES } else { 0 })
        | (if s.hw_optical_flow {
            K_VIDEO_STATUS_HW_OPTICAL_FLOW
        } else {
            0
        });
}

/// Initializes a shared-memory status page header under its seqlock.
///
/// # Safety
/// `page` must point to `K_STATUS_SIZE` writable bytes aligned to 4 bytes at offset 8.
pub unsafe fn status_page_init(page: *mut u8) {
    // SAFETY: Caller guarantees `page` is valid for `K_STATUS_SIZE` writable bytes aligned to 4 bytes.
    unsafe {
        let word = page.add(K_SEQUENCE_OFFSET) as *const AtomicU32;
        (*word).store(1, Ordering::Relaxed);
        fence(Ordering::Release);
        core::ptr::write_bytes(page.add(12), 0, K_STATUS_SIZE - 12);
        let magic = K_STATUS_MAGIC.to_le_bytes();
        let ver = K_STATUS_VERSION.to_le_bytes();
        let sz = (K_STATUS_SIZE as u16).to_le_bytes();
        core::ptr::copy_nonoverlapping(magic.as_ptr(), page, 4);
        core::ptr::copy_nonoverlapping(ver.as_ptr(), page.add(4), 2);
        core::ptr::copy_nonoverlapping(sz.as_ptr(), page.add(6), 2);
        (*word).store(2, Ordering::Release);
    }
}

/// Writes a status block into the shared-memory status page under its seqlock.
///
/// # Safety
/// Caller must hold external mutual exclusion; `page` must be valid for `K_STATUS_SIZE` bytes
/// and `offset + size <= K_STATUS_SIZE`.
pub unsafe fn status_page_write_block(page: *mut u8, offset: usize, block: *const u8, size: usize) {
    if offset + size > K_STATUS_SIZE {
        return;
    }
    // SAFETY: Bounds checked above; caller holds mutex and guarantees valid `page` and `block`.
    unsafe {
        let word = page.add(K_SEQUENCE_OFFSET) as *const AtomicU32;
        let seq = (*word).load(Ordering::Relaxed);
        (*word).store(seq.wrapping_add(1), Ordering::Relaxed);
        fence(Ordering::Release);
        core::ptr::copy_nonoverlapping(block, page.add(offset), size);
        (*word).store(seq.wrapping_add(2), Ordering::Release);
    }
}
