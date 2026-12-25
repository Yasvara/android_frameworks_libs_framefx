// SPDX-FileCopyrightText: IRedDragonICY
// SPDX-License-Identifier: LicenseRef-IRedDragonICY-NC-1.0

//! Pure-Rust `#![no_std]` zero-alloc survey property parser, shot/miss state machine,
//! Vulkan enum/log formatters, and NEON-accelerated near-identity reprojection classifier.

use core::fmt::{self, Write};

pub const K_FRAMES_PER_SHOT: i32 = 2;
pub const K_MISSES_PER_VALUE: i32 = 4;

// Vulkan enum values (verified against external/vulkan-headers/include/vulkan/vulkan_core.h).
const VK_FORMAT_R8_UNORM: i32 = 9;
const VK_FORMAT_R8G8_UNORM: i32 = 16;
const VK_FORMAT_R8G8B8A8_UNORM: i32 = 37;
const VK_FORMAT_R8G8B8A8_SRGB: i32 = 43;
const VK_FORMAT_B8G8R8A8_UNORM: i32 = 44;
const VK_FORMAT_B8G8R8A8_SRGB: i32 = 50;
const VK_FORMAT_A2R10G10B10_UNORM_PACK32: i32 = 58;
const VK_FORMAT_A2B10G10R10_UNORM_PACK32: i32 = 64;
const VK_FORMAT_R16_UNORM: i32 = 70;
const VK_FORMAT_R16_SFLOAT: i32 = 76;
const VK_FORMAT_R16G16_SFLOAT: i32 = 83;
const VK_FORMAT_R16G16B16A16_SFLOAT: i32 = 97;
const VK_FORMAT_R32_UINT: i32 = 98;
const VK_FORMAT_R32_SFLOAT: i32 = 100;
const VK_FORMAT_B10G11R11_UFLOAT_PACK32: i32 = 122;
const VK_FORMAT_E5B9G9R9_UFLOAT_PACK32: i32 = 123;
const VK_FORMAT_D16_UNORM: i32 = 124;
const VK_FORMAT_X8_D24_UNORM_PACK32: i32 = 125;
const VK_FORMAT_D32_SFLOAT: i32 = 126;
const VK_FORMAT_S8_UINT: i32 = 127;
const VK_FORMAT_D16_UNORM_S8_UINT: i32 = 128;
const VK_FORMAT_D24_UNORM_S8_UINT: i32 = 129;
const VK_FORMAT_D32_SFLOAT_S8_UINT: i32 = 130;

const VK_ATTACHMENT_LOAD_OP_LOAD: i32 = 0;
const VK_ATTACHMENT_LOAD_OP_CLEAR: i32 = 1;
const VK_ATTACHMENT_LOAD_OP_DONT_CARE: i32 = 2;

const VK_ATTACHMENT_STORE_OP_STORE: i32 = 0;
const VK_ATTACHMENT_STORE_OP_DONT_CARE: i32 = 1;

const VK_IMAGE_LAYOUT_UNDEFINED: i32 = 0;
const VK_IMAGE_LAYOUT_GENERAL: i32 = 1;
const VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL: i32 = 2;
const VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL: i32 = 3;
const VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL: i32 = 4;
const VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL: i32 = 5;
const VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL: i32 = 6;
const VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL: i32 = 7;
const VK_IMAGE_LAYOUT_PRESENT_SRC_KHR: i32 = 1000001002;
const VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL: i32 = 1000117000;
const VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL: i32 = 1000117001;
const VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL: i32 = 1000241000;
const VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL: i32 = 1000241001;
const VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL: i32 = 1000314000;
const VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL: i32 = 1000314001;

const VK_IMAGE_USAGE_TRANSFER_SRC_BIT: u32 = 0x0000_0001;
const VK_IMAGE_USAGE_TRANSFER_DST_BIT: u32 = 0x0000_0002;
const VK_IMAGE_USAGE_SAMPLED_BIT: u32 = 0x0000_0004;
const VK_IMAGE_USAGE_STORAGE_BIT: u32 = 0x0000_0008;
const VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT: u32 = 0x0000_0010;
const VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT: u32 = 0x0000_0020;
const VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT: u32 = 0x0000_0040;
const VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT: u32 = 0x0000_0080;

const VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER: u32 = 1;
const VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE: u32 = 2;
const VK_DESCRIPTOR_TYPE_STORAGE_IMAGE: u32 = 3;
const VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT: u32 = 10;

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SurveyOptions {
    pub named: bool,
    pub full: bool,
    pub draws: bool,
    pub misses: bool,
    pub cut_draw: i32,
}

impl Default for SurveyOptions {
    fn default() -> Self {
        Self {
            named: false,
            full: false,
            draws: false,
            misses: false,
            cut_draw: -1,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SurveyStartWords {
    pub atlas: bool,
    pub text_cost: bool,
    pub font_scan: bool,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SurveyState {
    pub shots_left: i32,
    pub shot: u32,
    pub frame: u32,
    pub prop_serial: u32,
    pub enabled: bool,
    pub draw_list: bool,
    pub cut_draw: i32,
    pub full: bool,
    pub misses_left: i32,
}

impl Default for SurveyState {
    fn default() -> Self {
        Self::new()
    }
}

impl SurveyState {
    pub const fn new() -> Self {
        Self {
            shots_left: 0,
            shot: 0,
            frame: 0,
            prop_serial: 0,
            enabled: false,
            draw_list: false,
            cut_draw: -1,
            full: false,
            misses_left: 0,
        }
    }

    /// Applies a newly observed property serial & parsed options.
    /// Returns `true` if a new shot was started (`named && was_enabled`).
    pub fn on_property_change(&mut self, serial: u32, opts: &SurveyOptions) -> bool {
        self.prop_serial = serial;
        self.full = opts.full;
        self.draw_list = opts.draws;
        self.cut_draw = opts.cut_draw;
        self.misses_left = if opts.named && opts.misses {
            K_MISSES_PER_VALUE
        } else {
            0
        };
        let was = self.enabled;
        self.enabled = opts.named;
        if !opts.named || !was {
            return false;
        }
        self.shots_left = K_FRAMES_PER_SHOT;
        self.shot = self.shot.wrapping_add(1);
        self.frame = 0;
        true
    }

    /// Consumes one frame from the active shot, returning `(shot, frame)` to log.
    pub fn consume_frame(&mut self) -> Option<(u32, u32)> {
        if self.shots_left <= 0 {
            return None;
        }
        let out = (self.shot, self.frame);
        self.frame = self.frame.wrapping_add(1);
        self.shots_left -= 1;
        Some(out)
    }

    pub fn consume_miss(&mut self) -> bool {
        if self.misses_left <= 0 {
            return false;
        }
        self.misses_left -= 1;
        true
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct SurveyImageInfo {
    pub id: u32,
    pub format: i32,
    pub width: u32,
    pub height: u32,
    pub mips: u32,
    pub layers: u32,
    pub samples: i32,
    pub usage: u32,
    pub swapchain: bool,
    pub memory_type: i32,
    pub lazy_mem: bool,
    pub descriptor_writes: u32,
    pub sampled_as: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct SurveyTargetInfo {
    pub image: u32,
    pub swapchain: bool,
    pub format: i32,
    pub samples: i32,
    pub load: i32,
    pub store: i32,
    pub final_layout: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct SurveyCalls {
    pub render_pass: u32,
    pub render_pass2: u32,
    pub rendering: u32,
    pub draw: u32,
    pub submit: u32,
    pub submit2: u32,
    pub execute: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct SurveyRoles {
    pub tier: i32,
    pub miss: i32,
    pub depth: u32,
    pub depth_stored: bool,
    pub scene: u32,
    pub ui_pass: i32,
    pub target_shown: u32,
    pub velocity: u32,
}

/// Strips optional `:suffix` from a process name (`pkg:render` -> `pkg`).
#[inline]
pub fn process_package(process: &[u8]) -> &[u8] {
    let mut i = 0;
    while i < process.len() {
        if process[i] == b':' {
            return &process[..i];
        }
        i += 1;
    }
    process
}

fn parse_nonneg_i32(bytes: &[u8]) -> Option<i32> {
    if bytes.is_empty() {
        return None;
    }
    let s = core::str::from_utf8(bytes).ok()?;
    let v = s.parse::<i32>().ok()?;
    if v >= 0 {
        Some(v)
    } else {
        None
    }
}

pub fn parse_property(value: &[u8], process: &[u8]) -> SurveyOptions {
    let pkg = process_package(process);
    let mut opts = SurveyOptions::default();
    if value.is_empty() {
        return opts;
    }
    for word in value.split(|&b| b == b',') {
        if !pkg.is_empty() && word == pkg {
            opts.named = true;
        } else if word == b"full" {
            opts.full = true;
        } else if word == b"draws" {
            opts.draws = true;
        } else if word == b"misses" {
            opts.misses = true;
        } else if let Some(rest) = word.strip_prefix(b"cut=") {
            if let Some(v) = parse_nonneg_i32(rest) {
                opts.cut_draw = v;
            }
        }
    }
    opts
}

pub fn parse_start_words(value: &[u8], process: &[u8]) -> SurveyStartWords {
    let pkg = process_package(process);
    let mut named = false;
    let mut w = SurveyStartWords::default();
    if value.is_empty() {
        return w;
    }
    for word in value.split(|&b| b == b',') {
        if !pkg.is_empty() && word == pkg {
            named = true;
        }
        if word == b"atlas" {
            w.atlas = true;
        }
        if word == b"textcost" {
            w.text_cost = true;
        }
        if word == b"fontscan" {
            w.font_scan = true;
        }
    }
    if !named {
        return SurveyStartWords::default();
    }
    w
}

/// Zero-alloc truncating UTF-8 buffer writer that always NUL-terminates when `buf.len() > 0`.
struct BufWriter<'a> {
    buf: &'a mut [u8],
    pos: usize,
}

impl<'a> BufWriter<'a> {
    fn new(buf: &'a mut [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn finish(self) -> usize {
        if !self.buf.is_empty() {
            let end = self.pos.min(self.buf.len() - 1);
            self.buf[end] = 0;
            end
        } else {
            0
        }
    }
}

impl Write for BufWriter<'_> {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        if self.buf.is_empty() {
            return Ok(());
        }
        let cap = self.buf.len() - 1;
        let avail = cap.saturating_sub(self.pos);
        let bytes = s.as_bytes();
        let n = bytes.len().min(avail);
        if n > 0 {
            self.buf[self.pos..self.pos + n].copy_from_slice(&bytes[..n]);
            self.pos += n;
        }
        Ok(())
    }
}

#[inline]
pub const fn known_format_name(f: i32) -> Option<&'static str> {
    match f {
        VK_FORMAT_D16_UNORM => Some("D16"),
        VK_FORMAT_X8_D24_UNORM_PACK32 => Some("X8D24"),
        VK_FORMAT_D32_SFLOAT => Some("D32F"),
        VK_FORMAT_S8_UINT => Some("S8"),
        VK_FORMAT_D16_UNORM_S8_UINT => Some("D16S8"),
        VK_FORMAT_D24_UNORM_S8_UINT => Some("D24S8"),
        VK_FORMAT_D32_SFLOAT_S8_UINT => Some("D32FS8"),
        VK_FORMAT_R8G8B8A8_UNORM => Some("RGBA8"),
        VK_FORMAT_R8G8B8A8_SRGB => Some("RGBA8_SRGB"),
        VK_FORMAT_B8G8R8A8_UNORM => Some("BGRA8"),
        VK_FORMAT_B8G8R8A8_SRGB => Some("BGRA8_SRGB"),
        VK_FORMAT_A2B10G10R10_UNORM_PACK32 => Some("RGB10A2"),
        VK_FORMAT_A2R10G10B10_UNORM_PACK32 => Some("BGR10A2"),
        VK_FORMAT_B10G11R11_UFLOAT_PACK32 => Some("R11G11B10F"),
        VK_FORMAT_R16G16B16A16_SFLOAT => Some("RGBA16F"),
        VK_FORMAT_R16G16_SFLOAT => Some("RG16F"),
        VK_FORMAT_R16_SFLOAT => Some("R16F"),
        VK_FORMAT_R16_UNORM => Some("R16"),
        VK_FORMAT_R32_SFLOAT => Some("R32F"),
        VK_FORMAT_R32_UINT => Some("R32UI"),
        VK_FORMAT_R8_UNORM => Some("R8"),
        VK_FORMAT_R8G8_UNORM => Some("RG8"),
        VK_FORMAT_E5B9G9R9_UFLOAT_PACK32 => Some("RGB9E5"),
        _ => None,
    }
}

fn write_format(w: &mut BufWriter<'_>, f: i32) {
    if let Some(s) = known_format_name(f) {
        let _ = w.write_str(s);
    } else {
        let _ = write!(w, "fmt{f}");
    }
}

pub fn format_name(f: i32, out: &mut [u8]) -> usize {
    let mut w = BufWriter::new(out);
    write_format(&mut w, f);
    w.finish()
}

#[inline]
pub const fn load_name(op: i32) -> &'static str {
    match op {
        VK_ATTACHMENT_LOAD_OP_LOAD => "load",
        VK_ATTACHMENT_LOAD_OP_CLEAR => "clear",
        VK_ATTACHMENT_LOAD_OP_DONT_CARE => "dc",
        _ => "none",
    }
}

#[inline]
pub const fn store_name(op: i32) -> &'static str {
    match op {
        VK_ATTACHMENT_STORE_OP_STORE => "STORE",
        VK_ATTACHMENT_STORE_OP_DONT_CARE => "dc",
        _ => "none",
    }
}

#[inline]
pub const fn layout_name_c(layout: i32) -> &'static [u8] {
    match layout {
        VK_IMAGE_LAYOUT_UNDEFINED => b"undef\0",
        VK_IMAGE_LAYOUT_GENERAL => b"general\0",
        VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL => b"color\0",
        VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL => b"ds_att\0",
        VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL => b"ds_ro\0",
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL => b"shader_ro\0",
        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL => b"xfer_src\0",
        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL => b"xfer_dst\0",
        VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL => b"d_att\0",
        VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL => b"d_ro\0",
        VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL => b"d_ro_s_att\0",
        VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL => b"d_att_s_ro\0",
        VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL => b"ro\0",
        VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL => b"att\0",
        VK_IMAGE_LAYOUT_PRESENT_SRC_KHR => b"present\0",
        _ => b"other\0",
    }
}

#[inline]
fn layout_name_str(layout: i32) -> &'static str {
    let b = layout_name_c(layout);
    core::str::from_utf8(&b[..b.len() - 1]).unwrap_or("other")
}

fn write_usage(w: &mut BufWriter<'_>, u: u32) {
    const TABLE: [(u32, &str); 8] = [
        (VK_IMAGE_USAGE_TRANSFER_SRC_BIT, "xsrc"),
        (VK_IMAGE_USAGE_TRANSFER_DST_BIT, "xdst"),
        (VK_IMAGE_USAGE_SAMPLED_BIT, "SAMPLED"),
        (VK_IMAGE_USAGE_STORAGE_BIT, "storage"),
        (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, "color"),
        (VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, "ds"),
        (VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT, "TRANSIENT"),
        (VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT, "input"),
    ];
    let mut first = true;
    for &(bit, name) in &TABLE {
        if (u & bit) != 0 {
            if !first {
                let _ = w.write_str("|");
            }
            let _ = w.write_str(name);
            first = false;
        }
    }
}

pub fn usage_name(u: u32, out: &mut [u8]) -> usize {
    let mut w = BufWriter::new(out);
    write_usage(&mut w, u);
    w.finish()
}

pub fn fmt_target(t: &SurveyTargetInfo, out: &mut [u8]) -> usize {
    let mut w = BufWriter::new(out);
    let shown = if t.swapchain { 0 } else { t.image };
    let _ = write!(w, "#{shown} ");
    write_format(&mut w, t.format);
    if t.samples > 1 {
        let _ = write!(w, " x{}", t.samples);
    }
    let _ = write!(w, " {}/{}", load_name(t.load), store_name(t.store));
    if t.final_layout != VK_IMAGE_LAYOUT_UNDEFINED {
        let _ = write!(w, ">{}", layout_name_str(t.final_layout));
    }
    w.finish()
}

pub fn fmt_brief(img: Option<&SurveyImageInfo>, fallback_id: u32, out: &mut [u8]) -> usize {
    let mut w = BufWriter::new(out);
    match img {
        None => {
            let _ = write!(w, "#{fallback_id}");
        }
        Some(i) => {
            let shown = if i.swapchain { 0 } else { i.id };
            let _ = write!(w, "#{shown} ");
            write_format(&mut w, i.format);
            let _ = write!(w, " {}x{}", i.width, i.height);
        }
    }
    w.finish()
}

pub fn fmt_image_full(i: &SurveyImageInfo, out: &mut [u8]) -> usize {
    let mut w = BufWriter::new(out);
    let shown = if i.swapchain { 0 } else { i.id };
    let _ = write!(w, "#{shown} ");
    write_format(&mut w, i.format);
    let _ = write!(w, " {}x{}", i.width, i.height);
    if i.samples > 1 {
        let _ = write!(w, " x{}", i.samples);
    }
    if i.mips > 1 {
        let _ = write!(w, " mips{}", i.mips);
    }
    if i.layers > 1 {
        let _ = write!(w, " layers{}", i.layers);
    }
    let _ = w.write_str(" usage=");
    write_usage(&mut w, i.usage);
    let _ = write!(w, " mem={}{}", i.memory_type, if i.lazy_mem { " LAZY" } else { "" });
    if i.descriptor_writes > 0 {
        let _ = write!(w, " game-reads={} as", i.descriptor_writes);
        if (i.sampled_as & (1u32 << VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)) != 0 {
            let _ = w.write_str(" combined");
        }
        if (i.sampled_as & (1u32 << VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE)) != 0 {
            let _ = w.write_str(" sampled");
        }
        if (i.sampled_as & (1u32 << VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT)) != 0 {
            let _ = w.write_str(" input");
        }
        if (i.sampled_as & (1u32 << VK_DESCRIPTOR_TYPE_STORAGE_IMAGE)) != 0 {
            let _ = w.write_str(" storage");
        }
    }
    w.finish()
}

pub fn fmt_frame_header(
    pkg: &[u8],
    shot: u32,
    frame: u32,
    events: usize,
    c: &SurveyCalls,
    out: &mut [u8],
) -> usize {
    let mut w = BufWriter::new(out);
    let pkg_str = core::str::from_utf8(pkg).unwrap_or("");
    let _ = write!(
        w,
        "survey {pkg_str} shot {shot} frame {frame}: {events} events; calls so far rp {} rp2 {} rendering {} draw {} submit {} submit2 {} execute {}",
        c.render_pass, c.render_pass2, c.rendering, c.draw, c.submit, c.submit2, c.execute
    );
    w.finish()
}

pub fn fmt_lapis_summary(r: &SurveyRoles, out: &mut [u8]) -> usize {
    let mut w = BufWriter::new(out);
    let _ = write!(
        w,
        "survey   lapis: tier {} miss {} | D #{}{} | S #{} | U pass {} > #{} | V #{}",
        r.tier,
        r.miss,
        r.depth,
        if r.depth_stored { " stored" } else { "" },
        r.scene,
        r.ui_pass,
        r.target_shown,
        r.velocity
    );
    w.finish()
}

/// Returns `true` if `m` is a near-identity 4x4 reprojection matrix:
/// `|m[0]-1|<0.05`, `|m[5]-1|<0.05`, `|m[10]-1|<0.5`, `|m[15]-1|<0.5`,
/// every element finite with `|m[k] - I[k]| < 0.5`, and NOT exact identity (`< 1e-6`).
#[inline]
pub fn is_near_identity_reprojection(m: &[f32; 16]) -> bool {
    if (m[0] - 1.0).abs() >= 0.05
        || (m[5] - 1.0).abs() >= 0.05
        || (m[10] - 1.0).abs() >= 0.5
        || (m[15] - 1.0).abs() >= 0.5
    {
        return false;
    }

    #[cfg(target_arch = "aarch64")]
    {
        // Handwritten baseline ARMv8-A 128-bit NEON (0 SVE/SVE2):
        // Compare all 4 rows against identity in parallel.
        unsafe {
            use core::arch::aarch64::*;
            const ID: [[f32; 4]; 4] = [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ];
            let lim_near = vdupq_n_f32(0.5);
            let lim_exact = vdupq_n_f32(1e-6);
            let mut all_near = vdupq_n_u32(u32::MAX);
            let mut all_exact = vdupq_n_u32(u32::MAX);
            let ptr = m.as_ptr();
            for row in 0..4usize {
                let v = vld1q_f32(ptr.add(row * 4));
                let id = vld1q_f32(ID[row].as_ptr());
                let diff = vabdq_f32(v, id);
                // `vcltq_f32` returns false (0) for NaN and +Inf, so this also verifies finiteness!
                all_near = vandq_u32(all_near, vcltq_f32(diff, lim_near));
                all_exact = vandq_u32(all_exact, vcltq_f32(diff, lim_exact));
            }
            let near_ok = vminvq_u32(all_near) != 0;
            let exact_ok = vminvq_u32(all_exact) != 0;
            return near_ok && !exact_ok;
        }
    }

    #[cfg(not(target_arch = "aarch64"))]
    {
        let mut exact = true;
        let mut k = 0usize;
        while k < 16 {
            let want = if k.is_multiple_of(5) { 1.0f32 } else { 0.0f32 };
            let v = m[k];
            let d = (v - want).abs();
            if !v.is_finite() || d >= 0.5 {
                return false;
            }
            if d >= 1e-6 {
                exact = false;
            }
            k += 1;
        }
        !exact
    }
}
