// SPDX-FileCopyrightText: IRedDragonICY
// SPDX-License-Identifier: LicenseRef-IRedDragonICY-NC-1.0

//! C ABI bindings for `libframefx_core_rs`.

#![allow(clippy::missing_safety_doc, clippy::undocumented_unsafe_blocks)]

use core::slice;

use crate::channel::{
    decode_channel, decode_lapis, decode_luwes, decode_texture, decode_upscale, decode_video,
    encode_kelir_status, encode_lapis_status, encode_luwes_status, encode_upscale_status,
    encode_video_status, snapshot_channel, status_page_init, status_page_write_block,
    DecodedChannel, KelirStatus, LapisSettings, LapisStatus, LuwesSettings, LuwesStatus,
    TextureSettings, UpscaleSettings, UpscaleStatus, VideoSettings, VideoStatus, K_CHANNEL_SIZE,
    K_KELIR_STATUS_SIZE, K_LAPIS_STATUS_SIZE, K_LUWES_STATUS_SIZE, K_UPSCALE_STATUS_SIZE,
    K_VIDEO_STATUS_SIZE,
};
use crate::pacer::{effective_multiplier, Pacer, PacerPlan, PacerRequest, Present, K_MAX_PRESENTS};
use crate::target::{
    DynamicModeGovernor, EngagementGate, GovernorOutput, Meter, TargetDecision, TargetFrame,
    TargetState,
};
use crate::safety::{
    feature_name_c, format_marker_path, SafetyCheckKind, SafetyCheckOutcome, SafetyState,
};
use crate::shading::{
    clamp_rate, classify_pipeline, gl_has_extension, gl_rate_of, on_bind_pipeline, on_set_rate,
    size_of, Extent2D, ShadingEmit, ShadingPipelineInput, ShadingRecording,
};
use crate::survey::{
    fmt_brief, fmt_frame_header, fmt_image_full, fmt_lapis_summary, fmt_target, format_name,
    is_near_identity_reprojection, layout_name_c, parse_property, parse_start_words, usage_name,
    SurveyCalls, SurveyImageInfo, SurveyOptions, SurveyRoles, SurveyStartWords, SurveyState,
    SurveyTargetInfo,
};
use crate::texture::{override_gl, override_vk, GlFilter, TextureLimits, VkSamplerFields};

#[no_mangle]
pub unsafe extern "C" fn ffx_decode_channel(
    bytes: *const u8,
    out: *mut DecodedChannel,
) -> bool {
    if bytes.is_null() || out.is_null() {
        return false;
    }
    unsafe {
        let buf = &*(bytes as *const [u8; K_CHANNEL_SIZE]);
        match decode_channel(buf) {
            Some(decoded) => {
                *out = decoded;
                true
            }
            None => false,
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn ffx_snapshot_channel(shared: *const u8, out: *mut u8) -> bool {
    if shared.is_null() || out.is_null() {
        return false;
    }
    unsafe { snapshot_channel(shared, out) }
}

#[no_mangle]
pub unsafe extern "C" fn ffx_decode_luwes(
    data: *const u8,
    length: usize,
    out: *mut LuwesSettings,
) -> bool {
    if data.is_null() || out.is_null() {
        return false;
    }
    unsafe {
        match decode_luwes(slice::from_raw_parts(data, length)) {
            Some(v) => {
                *out = v;
                true
            }
            None => false,
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn ffx_decode_lapis(
    data: *const u8,
    length: usize,
    out: *mut LapisSettings,
) -> bool {
    if data.is_null() || out.is_null() {
        return false;
    }
    unsafe {
        match decode_lapis(slice::from_raw_parts(data, length)) {
            Some(v) => {
                *out = v;
                true
            }
            None => false,
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn ffx_decode_upscale(
    data: *const u8,
    length: usize,
    out: *mut UpscaleSettings,
) -> bool {
    if data.is_null() || out.is_null() {
        return false;
    }
    unsafe {
        match decode_upscale(slice::from_raw_parts(data, length)) {
            Some(v) => {
                *out = v;
                true
            }
            None => false,
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn ffx_decode_texture(
    data: *const u8,
    length: usize,
    out: *mut TextureSettings,
) -> bool {
    if data.is_null() || out.is_null() {
        return false;
    }
    unsafe {
        match decode_texture(slice::from_raw_parts(data, length)) {
            Some(v) => {
                *out = v;
                true
            }
            None => false,
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn ffx_decode_video(
    data: *const u8,
    length: usize,
    out: *mut VideoSettings,
) -> bool {
    if data.is_null() || out.is_null() {
        return false;
    }
    unsafe {
        match decode_video(slice::from_raw_parts(data, length)) {
            Some(v) => {
                *out = v;
                true
            }
            None => false,
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn ffx_encode_upscale_status(s: *const UpscaleStatus, out: *mut u8) {
    if s.is_null() || out.is_null() {
        return;
    }
    unsafe {
        encode_upscale_status(&*s, &mut *(out as *mut [u8; K_UPSCALE_STATUS_SIZE]));
    }
}

#[no_mangle]
pub unsafe extern "C" fn ffx_encode_lapis_status(s: *const LapisStatus, out: *mut u8) {
    if s.is_null() || out.is_null() {
        return;
    }
    unsafe {
        encode_lapis_status(&*s, &mut *(out as *mut [u8; K_LAPIS_STATUS_SIZE]));
    }
}

#[no_mangle]
pub unsafe extern "C" fn ffx_encode_luwes_status(s: *const LuwesStatus, out: *mut u8) {
    if s.is_null() || out.is_null() {
        return;
    }
    unsafe {
        encode_luwes_status(&*s, &mut *(out as *mut [u8; K_LUWES_STATUS_SIZE]));
    }
}

#[no_mangle]
pub unsafe extern "C" fn ffx_encode_kelir_status(s: *const KelirStatus, out: *mut u8) {
    if s.is_null() || out.is_null() {
        return;
    }
    unsafe {
        encode_kelir_status(&*s, &mut *(out as *mut [u8; K_KELIR_STATUS_SIZE]));
    }
}

#[no_mangle]
pub unsafe extern "C" fn ffx_encode_video_status(s: *const VideoStatus, out: *mut u8) {
    if s.is_null() || out.is_null() {
        return;
    }
    unsafe {
        encode_video_status(&*s, &mut *(out as *mut [u8; K_VIDEO_STATUS_SIZE]));
    }
}

#[no_mangle]
pub unsafe extern "C" fn ffx_status_page_init(page: *mut u8) {
    if page.is_null() {
        return;
    }
    unsafe {
        status_page_init(page);
    }
}

#[no_mangle]
pub unsafe extern "C" fn ffx_status_page_write_block(
    page: *mut u8,
    offset: usize,
    block: *const u8,
    size: usize,
) {
    if page.is_null() || block.is_null() {
        return;
    }
    unsafe {
        status_page_write_block(page, offset, block, size);
    }
}

// --- Pacer ---

#[no_mangle]
pub extern "C" fn ffx_effective_multiplier(multiplier: i32, hz: f64) -> i32 {
    effective_multiplier(multiplier, hz)
}

#[no_mangle]
pub unsafe extern "C" fn ffx_pacer_init(p: *mut Pacer) {
    if !p.is_null() {
        unsafe {
            *p = Pacer::new();
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn ffx_pacer_begin(
    p: *mut Pacer,
    now: i64,
    req: *const PacerRequest,
    refresh_ns: i64,
    out_plan: *mut PacerPlan,
) {
    if p.is_null() || req.is_null() || out_plan.is_null() {
        return;
    }
    unsafe {
        *out_plan = (*p).begin(now, &*req, refresh_ns);
    }
}

#[no_mangle]
pub unsafe extern "C" fn ffx_pacer_pass(p: *mut Pacer, now: i64) {
    if !p.is_null() {
        unsafe {
            (*p).pass(now);
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn ffx_pacer_schedule(
    p: *mut Pacer,
    now: i64,
    plan: *const PacerPlan,
    mode: u8,
    generate: bool,
    refresh_ns: i64,
    out: *mut Present,
) -> i32 {
    if p.is_null() || plan.is_null() || out.is_null() {
        return 0;
    }
    unsafe {
        let arr = &mut *(out as *mut [Present; K_MAX_PRESENTS]);
        (*p).schedule(now, &*plan, mode, generate, refresh_ns, arr) as i32
    }
}

#[no_mangle]
pub unsafe extern "C" fn ffx_pacer_limit(p: *const Pacer, now: i64) -> i64 {
    if p.is_null() {
        return 0;
    }
    unsafe { (*p).limit(now) }
}

#[no_mangle]
pub unsafe extern "C" fn ffx_pacer_resumed(p: *mut Pacer, now: i64) {
    if !p.is_null() {
        unsafe {
            (*p).resumed(now);
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn ffx_pacer_compositor(p: *mut Pacer, deadline: i64, latency: i64) {
    if !p.is_null() {
        unsafe {
            (*p).compositor(deadline, latency);
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn ffx_pacer_presented(
    p: *mut Pacer,
    desired: i64,
    ready: i64,
    shown: i64,
    refresh_ns: i64,
) {
    if !p.is_null() {
        unsafe {
            (*p).presented(desired, ready, shown, refresh_ns);
        }
    }
}

// --- Target / Gate / Meter / Governor ---

#[no_mangle]
pub unsafe extern "C" fn ffx_gate_check(g: *mut EngagementGate, now: i64) -> bool {
    if g.is_null() {
        return false;
    }
    unsafe { (*g).check(now) }
}

#[no_mangle]
pub unsafe extern "C" fn ffx_meter_frame(m: *mut Meter, now: i64, presents: i32) -> bool {
    if m.is_null() {
        return false;
    }
    unsafe { (*m).frame(now, presents) }
}

#[no_mangle]
pub unsafe extern "C" fn ffx_governor_reset(g: *mut DynamicModeGovernor, initial_mode: u8) {
    if !g.is_null() {
        unsafe {
            (*g).reset(initial_mode);
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn ffx_governor_step(
    g: *mut DynamicModeGovernor,
    interval_ns: i64,
    smoothed_ms: f32,
    out: *mut GovernorOutput,
) {
    if g.is_null() || out.is_null() {
        return;
    }
    unsafe {
        *out = (*g).step(interval_ns, smoothed_ms);
    }
}

#[no_mangle]
pub unsafe extern "C" fn ffx_target_begin(
    t: *mut TargetState,
    p: *mut Pacer,
    frame: *const TargetFrame,
    luwes: *const LuwesSettings,
    out: *mut TargetDecision,
) {
    if t.is_null() || p.is_null() || frame.is_null() || luwes.is_null() || out.is_null() {
        return;
    }
    unsafe {
        *out = (*t).begin(&mut *p, &*frame, &*luwes);
    }
}

#[no_mangle]
pub unsafe extern "C" fn ffx_target_inherit(t: *mut TargetState, old: *const TargetState) {
    if t.is_null() || old.is_null() {
        return;
    }
    unsafe {
        (*t).inherit(&*old);
    }
}

// --- Texture ---

#[no_mangle]
pub unsafe extern "C" fn ffx_texture_override_vk(
    s: *const TextureSettings,
    l: *const TextureLimits,
    info: *mut VkSamplerFields,
) -> bool {
    if s.is_null() || l.is_null() || info.is_null() {
        return false;
    }
    unsafe { override_vk(&*s, &*l, &mut *info) }
}

#[no_mangle]
pub unsafe extern "C" fn ffx_texture_override_gl(
    s: *const TextureSettings,
    max_anisotropy: f32,
    min_filter: i32,
    out: *mut GlFilter,
) -> bool {
    if s.is_null() || out.is_null() {
        return false;
    }
    unsafe { override_gl(&*s, max_anisotropy, min_filter, &mut *out) }
}

// --- Safety ---

#[no_mangle]
pub unsafe extern "C" fn ffx_safety_init(state: *mut SafetyState) {
    if !state.is_null() {
        unsafe {
            *state = SafetyState::new();
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn ffx_safety_begin_check(
    state: *const SafetyState,
    feature: u32,
) -> u8 {
    if state.is_null() {
        return SafetyCheckKind::Invalid as u8;
    }
    unsafe { (*state).begin_check(feature) as u8 }
}

#[no_mangle]
pub unsafe extern "C" fn ffx_safety_finish_check(
    state: *mut SafetyState,
    feature: u32,
    marker_exists: bool,
    marker_created: bool,
    out: *mut SafetyCheckOutcome,
) -> bool {
    if state.is_null() || out.is_null() {
        return false;
    }
    unsafe {
        match (*state).finish_check(feature, marker_exists, marker_created) {
            Some(v) => {
                *out = v;
                true
            }
            None => false,
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn ffx_safety_mark_cleared(state: *mut SafetyState) -> u8 {
    if state.is_null() {
        return 0;
    }
    unsafe { (*state).mark_cleared() }
}

#[no_mangle]
pub unsafe extern "C" fn ffx_safety_on_present(state: *mut SafetyState) -> u8 {
    if state.is_null() {
        return 0;
    }
    unsafe { (*state).on_present() }
}

#[no_mangle]
pub unsafe extern "C" fn ffx_safety_marker_path(
    user_id: u32,
    package: *const u8,
    package_len: usize,
    feature: u32,
    out: *mut u8,
    out_cap: usize,
) -> usize {
    if package.is_null() || out.is_null() || out_cap == 0 {
        return 0;
    }
    unsafe {
        let pkg = slice::from_raw_parts(package, package_len);
        let buf = slice::from_raw_parts_mut(out, out_cap);
        format_marker_path(user_id, pkg, feature, buf)
    }
}

#[no_mangle]
pub extern "C" fn ffx_safety_feature_name(feature: u32) -> *const core::ffi::c_char {
    match feature_name_c(feature) {
        Some(b) => b.as_ptr() as *const core::ffi::c_char,
        None => core::ptr::null(),
    }
}

// --- Shading (VRS) ---

#[no_mangle]
pub extern "C" fn ffx_shading_size_of(rate: i32) -> Extent2D {
    size_of(rate)
}

#[no_mangle]
pub extern "C" fn ffx_shading_gl_rate_of(rate: i32) -> u32 {
    gl_rate_of(rate)
}

#[no_mangle]
pub extern "C" fn ffx_shading_clamp_rate(rate: u8, max_width: u32, max_height: u32) -> u8 {
    clamp_rate(rate, max_width, max_height)
}

#[no_mangle]
pub unsafe extern "C" fn ffx_shading_classify_pipeline(
    input: *const ShadingPipelineInput,
) -> u8 {
    if input.is_null() {
        return crate::shading::ShadingVerdict::NoDepthTest as u8;
    }
    unsafe { classify_pipeline(&*input) as u8 }
}

#[no_mangle]
pub unsafe extern "C" fn ffx_shading_recording_reset(r: *mut ShadingRecording) {
    if !r.is_null() {
        unsafe {
            *r = ShadingRecording::new();
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn ffx_shading_on_bind_pipeline(
    r: *mut ShadingRecording,
    kind: u8,
    lapis_scene_on: bool,
    frame_rate: i32,
) -> ShadingEmit {
    if r.is_null() {
        return ShadingEmit::default();
    }
    unsafe { on_bind_pipeline(&mut *r, kind, lapis_scene_on, frame_rate) }
}

#[no_mangle]
pub unsafe extern "C" fn ffx_shading_on_set_rate(
    r: *mut ShadingRecording,
    game_width: u32,
    game_height: u32,
    op0: u32,
    op1: u32,
    frame_rate: i32,
) -> ShadingEmit {
    if r.is_null() {
        return ShadingEmit::default();
    }
    unsafe { on_set_rate(&mut *r, game_width, game_height, op0, op1, frame_rate) }
}

#[no_mangle]
pub unsafe extern "C" fn ffx_gl_has_extension(
    extensions: *const u8,
    extensions_len: usize,
    name: *const u8,
    name_len: usize,
) -> bool {
    if extensions.is_null() || name.is_null() {
        return false;
    }
    unsafe {
        let ext = slice::from_raw_parts(extensions, extensions_len);
        let n = slice::from_raw_parts(name, name_len);
        gl_has_extension(ext, n)
    }
}

// --- Survey ---

#[no_mangle]
pub unsafe extern "C" fn ffx_survey_parse_property(
    value: *const u8,
    value_len: usize,
    process: *const u8,
    process_len: usize,
    out: *mut SurveyOptions,
) -> bool {
    if out.is_null() {
        return false;
    }
    unsafe {
        let v = if value.is_null() || value_len == 0 {
            &[]
        } else {
            slice::from_raw_parts(value, value_len)
        };
        let p = if process.is_null() || process_len == 0 {
            &[]
        } else {
            slice::from_raw_parts(process, process_len)
        };
        *out = parse_property(v, p);
        true
    }
}

#[no_mangle]
pub unsafe extern "C" fn ffx_survey_parse_start_words(
    value: *const u8,
    value_len: usize,
    process: *const u8,
    process_len: usize,
    out: *mut SurveyStartWords,
) -> bool {
    if out.is_null() {
        return false;
    }
    unsafe {
        let v = if value.is_null() || value_len == 0 {
            &[]
        } else {
            slice::from_raw_parts(value, value_len)
        };
        let p = if process.is_null() || process_len == 0 {
            &[]
        } else {
            slice::from_raw_parts(process, process_len)
        };
        *out = parse_start_words(v, p);
        true
    }
}

#[no_mangle]
pub unsafe extern "C" fn ffx_survey_state_init(state: *mut SurveyState) {
    if !state.is_null() {
        unsafe {
            *state = SurveyState::new();
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn ffx_survey_on_property_change(
    state: *mut SurveyState,
    serial: u32,
    opts: *const SurveyOptions,
) -> bool {
    if state.is_null() || opts.is_null() {
        return false;
    }
    unsafe { (*state).on_property_change(serial, &*opts) }
}

#[no_mangle]
pub unsafe extern "C" fn ffx_survey_consume_frame(
    state: *mut SurveyState,
    out_shot: *mut u32,
    out_frame: *mut u32,
) -> bool {
    if state.is_null() {
        return false;
    }
    unsafe {
        match (*state).consume_frame() {
            Some((shot, frame)) => {
                if !out_shot.is_null() {
                    *out_shot = shot;
                }
                if !out_frame.is_null() {
                    *out_frame = frame;
                }
                true
            }
            None => false,
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn ffx_survey_consume_miss(state: *mut SurveyState) -> bool {
    if state.is_null() {
        return false;
    }
    unsafe { (*state).consume_miss() }
}

#[no_mangle]
pub unsafe extern "C" fn ffx_survey_format_name(
    vk_format: i32,
    out: *mut u8,
    out_cap: usize,
) -> usize {
    if out.is_null() || out_cap == 0 {
        return 0;
    }
    unsafe { format_name(vk_format, slice::from_raw_parts_mut(out, out_cap)) }
}

#[no_mangle]
pub extern "C" fn ffx_survey_layout_name(layout: i32) -> *const core::ffi::c_char {
    layout_name_c(layout).as_ptr() as *const core::ffi::c_char
}

#[no_mangle]
pub unsafe extern "C" fn ffx_survey_usage_name(
    usage: u32,
    out: *mut u8,
    out_cap: usize,
) -> usize {
    if out.is_null() || out_cap == 0 {
        return 0;
    }
    unsafe { usage_name(usage, slice::from_raw_parts_mut(out, out_cap)) }
}

#[no_mangle]
pub unsafe extern "C" fn ffx_survey_fmt_target(
    t: *const SurveyTargetInfo,
    out: *mut u8,
    out_cap: usize,
) -> usize {
    if t.is_null() || out.is_null() || out_cap == 0 {
        return 0;
    }
    unsafe { fmt_target(&*t, slice::from_raw_parts_mut(out, out_cap)) }
}

#[no_mangle]
pub unsafe extern "C" fn ffx_survey_fmt_brief(
    img: *const SurveyImageInfo,
    fallback_id: u32,
    out: *mut u8,
    out_cap: usize,
) -> usize {
    if out.is_null() || out_cap == 0 {
        return 0;
    }
    unsafe {
        let opt = if img.is_null() { None } else { Some(&*img) };
        fmt_brief(opt, fallback_id, slice::from_raw_parts_mut(out, out_cap))
    }
}

#[no_mangle]
pub unsafe extern "C" fn ffx_survey_fmt_image_full(
    img: *const SurveyImageInfo,
    out: *mut u8,
    out_cap: usize,
) -> usize {
    if img.is_null() || out.is_null() || out_cap == 0 {
        return 0;
    }
    unsafe { fmt_image_full(&*img, slice::from_raw_parts_mut(out, out_cap)) }
}

#[no_mangle]
pub unsafe extern "C" fn ffx_survey_fmt_frame_header(
    pkg: *const u8,
    pkg_len: usize,
    shot: u32,
    frame: u32,
    events: usize,
    calls: *const SurveyCalls,
    out: *mut u8,
    out_cap: usize,
) -> usize {
    if calls.is_null() || out.is_null() || out_cap == 0 {
        return 0;
    }
    unsafe {
        let p = if pkg.is_null() || pkg_len == 0 {
            &[]
        } else {
            slice::from_raw_parts(pkg, pkg_len)
        };
        fmt_frame_header(
            p,
            shot,
            frame,
            events,
            &*calls,
            slice::from_raw_parts_mut(out, out_cap),
        )
    }
}

#[no_mangle]
pub unsafe extern "C" fn ffx_survey_fmt_lapis_summary(
    roles: *const SurveyRoles,
    out: *mut u8,
    out_cap: usize,
) -> usize {
    if roles.is_null() || out.is_null() || out_cap == 0 {
        return 0;
    }
    unsafe { fmt_lapis_summary(&*roles, slice::from_raw_parts_mut(out, out_cap)) }
}

#[no_mangle]
pub unsafe extern "C" fn ffx_survey_is_near_identity(m: *const f32) -> bool {
    if m.is_null() {
        return false;
    }
    unsafe { is_near_identity_reprojection(&*(m as *const [f32; 16])) }
}

// --- Engine video arbitration & Rays arithmetic ---

#[no_mangle]
pub extern "C" fn ffx_video_state_rank(state: u8) -> i32 {
    crate::engine_policy::video_state_rank(state)
}

/// # Safety
/// `slots` holds `count` readable `VideoSlotCandidate` entries (or is null).
#[no_mangle]
pub unsafe extern "C" fn ffx_arbitrate_video(
    slots: *const crate::engine_policy::VideoSlotCandidate,
    count: usize,
) -> u64 {
    if slots.is_null() || count == 0 {
        return 0;
    }
    // SAFETY: per this function's contract.
    unsafe { crate::engine_policy::arbitrate_video(slice::from_raw_parts(slots, count)) }
}

#[no_mangle]
pub extern "C" fn ffx_rays_mix_key(h: u64, v: u64) -> u64 {
    crate::engine_policy::rays_mix_key(h, v)
}

#[no_mangle]
pub extern "C" fn ffx_rays_captured_vertices(
    is_triangle_list: bool,
    count: u32,
    instances: u32,
) -> u64 {
    crate::engine_policy::rays_captured_vertices(is_triangle_list, count, instances)
}

#[no_mangle]
pub extern "C" fn ffx_rays_align_up(v: u64, a: u64) -> u64 {
    crate::engine_policy::rays_align_up(v, a)
}

#[no_mangle]
pub extern "C" fn ffx_rays_power_of_two_at_least(v: u64) -> u64 {
    crate::engine_policy::rays_power_of_two_at_least(v)
}
