// SPDX-FileCopyrightText: IRedDragonICY
// SPDX-License-Identifier: LicenseRef-IRedDragonICY-NC-1.0

//! Pure-Rust `#![no_std]` zero-alloc Variable Rate Shading (VRS) policy, pipeline classification,
//! rate clamping, draw-time combiner state machine, and GLES extension token matcher.

pub const GL_SHADING_RATE_1X1_PIXELS_QCOM: u32 = 0x96A6;
pub const GL_SHADING_RATE_2X1_PIXELS_QCOM: u32 = 0x96A8;
pub const GL_SHADING_RATE_2X2_PIXELS_QCOM: u32 = 0x96A9;
pub const GL_SHADING_RATE_4X4_PIXELS_QCOM: u32 = 0x96AE;

/// `VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR`
pub const VK_FSR_COMBINER_OP_KEEP: u32 = 0;

pub const K_BIND_OTHER: u8 = 0;
pub const K_BIND_SCENE: u8 = 1;
pub const K_BIND_FLAT: u8 = 2;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Extent2D {
    pub width: u32,
    pub height: u32,
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShadingVerdict {
    Shades = 0,
    GameScene = 1,
    GameFlat = 2,
    OwnRate = 3,
    NoDepthTest = 4,
    UnknownPass = 5,
    NoDepthAttachment = 6,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ShadingPipelineInput {
    pub is_pipeline_library: bool,
    pub has_dynamic_fsr: bool,
    pub has_fixed_non_unit_rate: bool,
    pub has_depth_stencil_state: bool,
    pub rasterizer_discard_enable: bool,
    pub has_dynamic_rasterizer_discard: bool,
    pub depth_test_enable: bool,
    pub has_dynamic_depth_test_enable: bool,
    pub depth_compare_always: bool,
    pub has_dynamic_depth_compare_op: bool,
    pub uses_dynamic_rendering: bool,
    pub dynamic_has_depth_attachment: bool,
    pub pass_known: bool,
    pub subpass_has_depth_attachment: bool,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShadingRecording {
    pub game_width: u32,
    pub game_height: u32,
    pub op0: u32,
    pub op1: u32,
    pub scene: bool,
    pub overridden: bool,
}

impl Default for ShadingRecording {
    fn default() -> Self {
        Self::new()
    }
}

impl ShadingRecording {
    pub const fn new() -> Self {
        Self {
            game_width: 1,
            game_height: 1,
            op0: VK_FSR_COMBINER_OP_KEEP,
            op1: VK_FSR_COMBINER_OP_KEEP,
            scene: false,
            overridden: false,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ShadingEmit {
    pub should_emit: bool,
    pub width: u32,
    pub height: u32,
    pub op0: u32,
    pub op1: u32,
}

#[inline]
pub const fn size_of(rate: i32) -> Extent2D {
    match rate {
        1 => Extent2D { width: 2, height: 1 },
        2 => Extent2D { width: 2, height: 2 },
        3 => Extent2D { width: 4, height: 4 },
        _ => Extent2D { width: 1, height: 1 },
    }
}

#[inline]
pub const fn gl_rate_of(rate: i32) -> u32 {
    match rate {
        1 => GL_SHADING_RATE_2X1_PIXELS_QCOM,
        2 => GL_SHADING_RATE_2X2_PIXELS_QCOM,
        3 => GL_SHADING_RATE_4X4_PIXELS_QCOM,
        _ => GL_SHADING_RATE_1X1_PIXELS_QCOM,
    }
}

/// Clamps a requested rate code (`0..=3`) so its fragment size never exceeds the hardware's
/// `maxFragmentSize` (`{max_width, max_height}`). If `max_width == 0 || max_height == 0`
/// (properties not queried), returns `rate` clamped to `0..=3`.
#[inline]
pub const fn clamp_rate(rate: u8, max_width: u32, max_height: u32) -> u8 {
    let mut r = if rate > 3 { 3 } else { rate };
    if max_width == 0 || max_height == 0 {
        return r;
    }
    while r > 0 {
        let s = size_of(r as i32);
        if s.width <= max_width && s.height <= max_height {
            return r;
        }
        r -= 1;
    }
    0
}

#[inline]
const fn tests_depth(input: &ShadingPipelineInput) -> bool {
    if !input.has_depth_stencil_state {
        return false;
    }
    if input.rasterizer_discard_enable && !input.has_dynamic_rasterizer_discard {
        return false;
    }
    let on = input.depth_test_enable || input.has_dynamic_depth_test_enable;
    let always = input.depth_compare_always && !input.has_dynamic_depth_compare_op;
    on && !always
}

#[inline]
const fn depth_verdict(input: &ShadingPipelineInput) -> ShadingVerdict {
    if !tests_depth(input) {
        return ShadingVerdict::NoDepthTest;
    }
    if input.uses_dynamic_rendering {
        return if input.dynamic_has_depth_attachment {
            ShadingVerdict::Shades
        } else {
            ShadingVerdict::NoDepthAttachment
        };
    }
    if !input.pass_known {
        return ShadingVerdict::UnknownPass;
    }
    if input.subpass_has_depth_attachment {
        ShadingVerdict::Shades
    } else {
        ShadingVerdict::NoDepthAttachment
    }
}

pub const fn classify_pipeline(input: &ShadingPipelineInput) -> ShadingVerdict {
    if input.is_pipeline_library {
        return ShadingVerdict::OwnRate;
    }
    if !input.has_dynamic_fsr && input.has_fixed_non_unit_rate {
        return ShadingVerdict::OwnRate;
    }
    let depth = depth_verdict(input);
    if input.has_dynamic_fsr {
        if matches!(depth, ShadingVerdict::Shades) {
            ShadingVerdict::GameScene
        } else {
            ShadingVerdict::GameFlat
        }
    } else {
        depth
    }
}

#[inline]
fn scene_size(r: &ShadingRecording, frame_rate: i32) -> Extent2D {
    let ours = size_of(frame_rate);
    Extent2D {
        width: r.game_width.max(ours.width),
        height: r.game_height.max(ours.height),
    }
}

fn emit_for(r: &mut ShadingRecording, scene: bool, frame_rate: i32) -> ShadingEmit {
    let size = if scene {
        scene_size(r, frame_rate)
    } else {
        Extent2D {
            width: r.game_width,
            height: r.game_height,
        }
    };
    r.overridden = scene && (size.width != r.game_width || size.height != r.game_height);
    ShadingEmit {
        should_emit: true,
        width: size.width,
        height: size.height,
        op0: r.op0,
        op1: r.op1,
    }
}

pub fn on_bind_pipeline(
    r: &mut ShadingRecording,
    kind: u8,
    lapis_scene_on: bool,
    frame_rate: i32,
) -> ShadingEmit {
    match kind {
        K_BIND_SCENE => {
            r.scene = lapis_scene_on;
            emit_for(r, r.scene, frame_rate)
        }
        K_BIND_FLAT => {
            r.scene = false;
            if r.overridden {
                emit_for(r, false, frame_rate)
            } else {
                ShadingEmit::default()
            }
        }
        _ => {
            r.scene = false;
            ShadingEmit::default()
        }
    }
}

pub fn on_set_rate(
    r: &mut ShadingRecording,
    game_width: u32,
    game_height: u32,
    op0: u32,
    op1: u32,
    frame_rate: i32,
) -> ShadingEmit {
    r.game_width = game_width;
    r.game_height = game_height;
    r.op0 = op0;
    r.op1 = op1;
    if !r.scene {
        r.overridden = false;
        return ShadingEmit {
            should_emit: false,
            width: game_width,
            height: game_height,
            op0,
            op1,
        };
    }
    emit_for(r, true, frame_rate)
}

/// Exact space-delimited GLES extension token check (avoids `strstr` substring false positives).
pub fn gl_has_extension(extensions: &[u8], name: &[u8]) -> bool {
    if name.is_empty() || extensions.is_empty() {
        return false;
    }
    for token in extensions.split(|&b| b == b' ' || b == b'\t' || b == b'\n' || b == b'\r') {
        if token == name {
            return true;
        }
    }
    false
}
