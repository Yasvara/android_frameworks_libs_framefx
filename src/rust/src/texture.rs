// SPDX-FileCopyrightText: IRedDragonICY
// SPDX-License-Identifier: LicenseRef-IRedDragonICY-NC-1.0

//! Vulkan and GLES sampler filtering / anisotropy / LOD-bias override policy (`#![no_std]`).

use crate::channel::TextureSettings;

const VK_FILTER_LINEAR: u32 = 1;
const VK_SAMPLER_MIPMAP_MODE_LINEAR: u32 = 1;

const GL_LINEAR_MIPMAP_NEAREST: i32 = 0x2701;
const GL_LINEAR_MIPMAP_LINEAR: i32 = 0x2703;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct TextureLimits {
    pub anisotropy: bool,
    pub max_anisotropy: f32,
    pub max_lod_bias: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkSamplerFields {
    pub has_pnext: bool,
    pub flags: u32,
    pub unnormalized_coordinates: bool,
    pub compare_enable: bool,
    pub mag_filter: u32,
    pub min_filter: u32,
    pub mipmap_mode: u32,
    pub max_lod: f32,
    pub anisotropy_enable: bool,
    pub max_anisotropy: f32,
    pub mip_lod_bias: f32,
}

pub fn override_vk(s: &TextureSettings, l: &TextureLimits, info: &mut VkSamplerFields) -> bool {
    let on = s.anisotropy != 0 || s.lod_bias_eighths != 0;
    if !on
        || info.has_pnext
        || info.flags != 0
        || info.unnormalized_coordinates
        || info.compare_enable
        || info.mag_filter != VK_FILTER_LINEAR
        || info.min_filter != VK_FILTER_LINEAR
        || info.max_lod <= 0.0
    {
        return false;
    }
    let af = s.anisotropy > 1 && l.anisotropy;
    if !af && s.lod_bias_eighths == 0 {
        return false;
    }
    if af {
        let asked = if info.anisotropy_enable {
            info.max_anisotropy
        } else {
            1.0
        };
        info.anisotropy_enable = true;
        info.max_anisotropy = asked.max((s.anisotropy as f32).min(l.max_anisotropy));
        info.mipmap_mode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    }
    if s.lod_bias_eighths != 0 {
        info.mip_lod_bias =
            (info.mip_lod_bias + (s.lod_bias_eighths as f32) / 8.0).clamp(-l.max_lod_bias, l.max_lod_bias);
    }
    true
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub struct GlFilter {
    pub min_filter: i32,
    pub anisotropy: f32,
    pub lod_bias: f32,
}

pub fn override_gl(
    s: &TextureSettings,
    max_anisotropy: f32,
    min_filter: i32,
    out: &mut GlFilter,
) -> bool {
    let on = s.anisotropy != 0 || s.lod_bias_eighths != 0;
    if !on || (min_filter != GL_LINEAR_MIPMAP_LINEAR && min_filter != GL_LINEAR_MIPMAP_NEAREST) {
        return false;
    }
    let af = s.anisotropy > 1 && max_anisotropy > 1.0;
    if !af && s.lod_bias_eighths == 0 {
        return false;
    }
    out.min_filter = if af {
        GL_LINEAR_MIPMAP_LINEAR
    } else {
        min_filter
    };
    out.anisotropy = if af {
        (s.anisotropy as f32).min(max_anisotropy)
    } else {
        0.0
    };
    out.lod_bias = ((s.lod_bias_eighths as f32) / 8.0).clamp(-4.0, 4.0);
    true
}
