/*
 * SPDX-FileCopyrightText: IRedDragonICY
 * SPDX-License-Identifier: LicenseRef-IRedDragonICY-NC-1.0
 */

#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct FfxSectionSpan {
    uint16_t offset;
    uint16_t length;
} FfxSectionSpan;

typedef struct FfxDecodedChannel {
    uint32_t sequence;
    FfxSectionSpan luwes;
    FfxSectionSpan kelir;
    FfxSectionSpan lapis;
    FfxSectionSpan upscale;
    FfxSectionSpan texture;
    FfxSectionSpan video_kelir;
    FfxSectionSpan video;
} FfxDecodedChannel;

typedef struct FfxLuwesSettings {
    int32_t multiplier;
    int32_t target_fps;
    int32_t min_fps;
    int32_t surface_hz;
    uint8_t mode;
    uint8_t pacing;
    uint8_t present_mode;
    uint8_t quality;
    bool own_engine;
    bool cap_real;
    bool low_latency;
} FfxLuwesSettings;

typedef struct FfxLapisSettings {
    uint8_t mode;
    bool hide_hud;
    bool text_tap;
    bool whole_screen;
    bool sound_tap;
    bool sound_patch;
} FfxLapisSettings;

typedef struct FfxUpscaleSettings {
    uint8_t mode;
    uint8_t method;
    uint8_t sharpness;
    bool written;
} FfxUpscaleSettings;

typedef struct FfxTextureSettings {
    int32_t anisotropy;
    int32_t lod_bias_eighths;
    int32_t shading_rate;
    bool shading_adaptive;
} FfxTextureSettings;

typedef struct FfxVideoSettings {
    int32_t motion_hz;
    int32_t display_long;
    int32_t display_short;
    float smoothness;
    bool upscale;
    bool afme;
} FfxVideoSettings;

typedef struct FfxUpscaleStatus {
    uint8_t state;
    uint8_t reason;
    uint8_t method;
    uint16_t real_frames_per_10s;
    uint16_t scene_width;
    uint16_t scene_height;
    uint16_t width;
    uint16_t height;
    uint16_t drawn_width;
    uint16_t drawn_height;
    uint32_t gpu_ns;
} FfxUpscaleStatus;

typedef struct FfxLapisStatus {
    uint8_t state;
    uint8_t tier;
    uint8_t roles;
    uint8_t miss;
    uint16_t scene_width;
    uint16_t scene_height;
} FfxLapisStatus;

typedef struct FfxLuwesStatus {
    uint8_t state;
    uint8_t reason;
    uint8_t api;
    uint8_t source;
    uint8_t multiplier;
    uint8_t generated;
    uint8_t mode;
    bool paced;
    bool scene;
    bool hw_optical_flow;
    bool depth_active;
    bool game_vel_active;
    bool bypassed;
    uint16_t width;
    uint16_t height;
    float real_fps;
    float presented_fps;
    float panel_hz;
    uint32_t frames_generated;
    uint32_t gpu_ns;
} FfxLuwesStatus;

typedef struct FfxKelirStatus {
    uint8_t state;
    uint8_t reason;
    uint8_t api;
    uint8_t format;
    uint8_t rotation;
    uint8_t path;
    uint8_t reject;
    uint16_t width;
    uint16_t height;
    uint32_t applied_revision;
    uint32_t rejected_revision;
    uint32_t gpu_ns;
    uint64_t signature;
    uint8_t swatch[24];
    uint8_t curves[136];
} FfxKelirStatus;

typedef struct FfxVideoStatus {
    uint8_t state;
    uint8_t reason;
    bool upscaled;
    bool superres;
    bool hw_optical_flow;
    uint16_t source_width;
    uint16_t source_height;
    uint16_t width;
    uint16_t height;
    float fps;
    uint32_t gpu_ns;
    uint32_t frames;
    uint32_t dropped;
    uint32_t applied_revision;
    float presented_fps;
    uint32_t generated;
    uint32_t delay_us;
} FfxVideoStatus;

typedef struct FfxPresent {
    int64_t desired;
    float phase;
    bool own;
    bool generated;
} FfxPresent;

typedef struct FfxPacerRequest {
    int32_t multiplier;
    int32_t target_fps;
    int32_t min_fps;
    uint8_t pacing;
    bool cap_real;
    bool low_latency;
} FfxPacerRequest;

typedef struct FfxPacerPlan {
    int32_t multiplier;
    int32_t target_fps;
    uint8_t pacing;
    bool paced;
    bool low_latency;
    bool bypassed;
} FfxPacerPlan;

typedef struct FfxPacer {
    int64_t last;
    float interval_ms;
    bool paced;
    int32_t qualify;
    int32_t miss;
    int32_t below_floor;
    int32_t above_floor;
    bool bypassed;
    int64_t anchor;
    int64_t window;
    int64_t last_shown;
    int64_t refresh;
    int64_t grid;
    bool grid_known;
    int64_t lead;
    int64_t spare;
    int32_t judged;
    int64_t shift;
    int64_t settled;
    int64_t resumed;
    int64_t work;
    int64_t compositor;
    int32_t buffers;
    uint32_t pending_head;
    int64_t pending_at[16];
} FfxPacer;

typedef struct FfxEngagementGate {
    bool engaged;
    int32_t run;
    int64_t last;
} FfxEngagementGate;

typedef struct FfxMeter {
    int64_t start;
    int32_t frames;
    int32_t presents;
    float real_fps;
    float presented_fps;
} FfxMeter;

typedef struct FfxGovernorOutput {
    uint8_t active_mode;
    bool allow_generate;
} FfxGovernorOutput;

typedef struct FfxDynamicModeGovernor {
    uint8_t state;
    bool pending_cut;
    int32_t spike_streak;
    int32_t low_fps_streak;
    int32_t stable_streak;
} FfxDynamicModeGovernor;

typedef struct FfxTargetFrame {
    int64_t now;
    int32_t width;
    int32_t height;
    uint32_t transform;
    int64_t refresh_ns;
} FfxTargetFrame;

typedef struct FfxTargetDecision {
    bool process;
    bool resize;
    bool release_luwes;
    bool generate;
    uint8_t active_mode;
    FfxPacerPlan plan;
} FfxTargetDecision;

typedef struct FfxTargetState {
    FfxEngagementGate gate;
    FfxDynamicModeGovernor governor;
    int32_t width;
    int32_t height;
    uint32_t transform;
    int64_t last_frame_now;
    uint8_t last_configured_mode;
    bool luwes_on;
    bool history;
} FfxTargetState;

typedef struct FfxTextureLimits {
    bool anisotropy;
    float max_anisotropy;
    float max_lod_bias;
} FfxTextureLimits;

typedef struct FfxVkSamplerFields {
    bool has_pnext;
    uint32_t flags;
    bool unnormalized_coordinates;
    bool compare_enable;
    uint32_t mag_filter;
    uint32_t min_filter;
    uint32_t mipmap_mode;
    float max_lod;
    bool anisotropy_enable;
    float max_anisotropy;
    float mip_lod_bias;
} FfxVkSamplerFields;

typedef struct FfxGlFilter {
    int32_t min_filter;
    float anisotropy;
    float lod_bias;
} FfxGlFilter;

// Channel codec
bool ffx_decode_channel(const uint8_t* bytes, FfxDecodedChannel* out);
bool ffx_snapshot_channel(const uint8_t* shared, uint8_t* out);
bool ffx_decode_luwes(const uint8_t* data, size_t length, FfxLuwesSettings* out);
bool ffx_decode_lapis(const uint8_t* data, size_t length, FfxLapisSettings* out);
bool ffx_decode_upscale(const uint8_t* data, size_t length, FfxUpscaleSettings* out);
bool ffx_decode_texture(const uint8_t* data, size_t length, FfxTextureSettings* out);
bool ffx_decode_video(const uint8_t* data, size_t length, FfxVideoSettings* out);

void ffx_encode_upscale_status(const FfxUpscaleStatus* s, uint8_t* out);
void ffx_encode_lapis_status(const FfxLapisStatus* s, uint8_t* out);
void ffx_encode_luwes_status(const FfxLuwesStatus* s, uint8_t* out);
void ffx_encode_kelir_status(const FfxKelirStatus* s, uint8_t* out);
void ffx_encode_video_status(const FfxVideoStatus* s, uint8_t* out);
void ffx_status_page_init(uint8_t* page);
void ffx_status_page_write_block(uint8_t* page, size_t offset, const uint8_t* block, size_t size);

// Pacer
int32_t ffx_effective_multiplier(int32_t multiplier, double hz);
void ffx_pacer_init(FfxPacer* p);
void ffx_pacer_begin(FfxPacer* p, int64_t now, const FfxPacerRequest* req, int64_t refresh_ns,
                     FfxPacerPlan* out_plan);
void ffx_pacer_pass(FfxPacer* p, int64_t now);
int32_t ffx_pacer_schedule(FfxPacer* p, int64_t now, const FfxPacerPlan* plan, uint8_t mode,
                           bool generate, int64_t refresh_ns, FfxPresent* out);
int64_t ffx_pacer_limit(const FfxPacer* p, int64_t now);
void ffx_pacer_resumed(FfxPacer* p, int64_t now);
void ffx_pacer_compositor(FfxPacer* p, int64_t deadline, int64_t latency);
void ffx_pacer_presented(FfxPacer* p, int64_t desired, int64_t ready, int64_t shown,
                         int64_t refresh_ns);

// Target / Gate / Meter / Governor
bool ffx_gate_check(FfxEngagementGate* g, int64_t now);
bool ffx_meter_frame(FfxMeter* m, int64_t now, int32_t presents);
void ffx_governor_reset(FfxDynamicModeGovernor* g, uint8_t initial_mode);
void ffx_governor_step(FfxDynamicModeGovernor* g, int64_t interval_ns, float smoothed_ms,
                       FfxGovernorOutput* out);
void ffx_target_begin(FfxTargetState* t, FfxPacer* p, const FfxTargetFrame* frame,
                      const FfxLuwesSettings* luwes, FfxTargetDecision* out);
void ffx_target_inherit(FfxTargetState* t, const FfxTargetState* old);

// Texture
bool ffx_texture_override_vk(const FfxTextureSettings* s, const FfxTextureLimits* l,
                             FfxVkSamplerFields* info);
bool ffx_texture_override_gl(const FfxTextureSettings* s, float max_anisotropy, int32_t min_filter,
                             FfxGlFilter* out);

// --- Safety ---

typedef struct FfxSafetyState {
    bool decided[3];
    bool allowed[3];
    bool armed[3];
    uint32_t presents;
    bool cleared;
} FfxSafetyState;

typedef struct FfxSafetyCheckOutcome {
    bool allowed;
    bool should_unlink;
    bool should_log_disabled;
} FfxSafetyCheckOutcome;

void ffx_safety_init(FfxSafetyState* state);
uint8_t ffx_safety_begin_check(const FfxSafetyState* state, uint32_t feature);
bool ffx_safety_finish_check(FfxSafetyState* state, uint32_t feature, bool marker_exists,
                             bool marker_created, FfxSafetyCheckOutcome* out);
uint8_t ffx_safety_mark_cleared(FfxSafetyState* state);
uint8_t ffx_safety_on_present(FfxSafetyState* state);
size_t ffx_safety_marker_path(uint32_t user_id, const uint8_t* package, size_t package_len,
                              uint32_t feature, uint8_t* out, size_t out_cap);
const char* ffx_safety_feature_name(uint32_t feature);

// --- Shading (VRS) ---

typedef struct FfxExtent2D {
    uint32_t width;
    uint32_t height;
} FfxExtent2D;

typedef struct FfxShadingPipelineInput {
    bool is_pipeline_library;
    bool has_dynamic_fsr;
    bool has_fixed_non_unit_rate;
    bool has_depth_stencil_state;
    bool rasterizer_discard_enable;
    bool has_dynamic_rasterizer_discard;
    bool depth_test_enable;
    bool has_dynamic_depth_test_enable;
    bool depth_compare_always;
    bool has_dynamic_depth_compare_op;
    bool uses_dynamic_rendering;
    bool dynamic_has_depth_attachment;
    bool pass_known;
    bool subpass_has_depth_attachment;
} FfxShadingPipelineInput;

typedef struct FfxShadingRecording {
    uint32_t game_width;
    uint32_t game_height;
    uint32_t op0;
    uint32_t op1;
    bool scene;
    bool overridden;
} FfxShadingRecording;

typedef struct FfxShadingEmit {
    bool should_emit;
    uint32_t width;
    uint32_t height;
    uint32_t op0;
    uint32_t op1;
} FfxShadingEmit;

FfxExtent2D ffx_shading_size_of(int32_t rate);
uint32_t ffx_shading_gl_rate_of(int32_t rate);
uint8_t ffx_shading_clamp_rate(uint8_t rate, uint32_t max_width, uint32_t max_height);
uint8_t ffx_shading_classify_pipeline(const FfxShadingPipelineInput* input);
void ffx_shading_recording_reset(FfxShadingRecording* r);
FfxShadingEmit ffx_shading_on_bind_pipeline(FfxShadingRecording* r, uint8_t kind,
                                            bool lapis_scene_on, int32_t frame_rate);
FfxShadingEmit ffx_shading_on_set_rate(FfxShadingRecording* r, uint32_t game_width,
                                       uint32_t game_height, uint32_t op0, uint32_t op1,
                                       int32_t frame_rate);
bool ffx_gl_has_extension(const uint8_t* extensions, size_t extensions_len, const uint8_t* name,
                          size_t name_len);

// --- Survey ---

typedef struct FfxSurveyOptions {
    bool named;
    bool full;
    bool draws;
    bool misses;
    int32_t cut_draw;
} FfxSurveyOptions;

typedef struct FfxSurveyStartWords {
    bool atlas;
    bool text_cost;
    bool font_scan;
} FfxSurveyStartWords;

typedef struct FfxSurveyState {
    int32_t shots_left;
    uint32_t shot;
    uint32_t frame;
    uint32_t prop_serial;
    bool enabled;
    bool draw_list;
    int32_t cut_draw;
    bool full;
    int32_t misses_left;
} FfxSurveyState;

typedef struct FfxSurveyImageInfo {
    uint32_t id;
    int32_t format;
    uint32_t width;
    uint32_t height;
    uint32_t mips;
    uint32_t layers;
    int32_t samples;
    uint32_t usage;
    bool swapchain;
    int32_t memory_type;
    bool lazy_mem;
    uint32_t descriptor_writes;
    uint32_t sampled_as;
} FfxSurveyImageInfo;

typedef struct FfxSurveyTargetInfo {
    uint32_t image;
    bool swapchain;
    int32_t format;
    int32_t samples;
    int32_t load;
    int32_t store;
    int32_t final_layout;
} FfxSurveyTargetInfo;

typedef struct FfxSurveyCalls {
    uint32_t render_pass;
    uint32_t render_pass2;
    uint32_t rendering;
    uint32_t draw;
    uint32_t submit;
    uint32_t submit2;
    uint32_t execute;
} FfxSurveyCalls;

typedef struct FfxSurveyRoles {
    int32_t tier;
    int32_t miss;
    uint32_t depth;
    bool depth_stored;
    uint32_t scene;
    int32_t ui_pass;
    uint32_t target_shown;
    uint32_t velocity;
} FfxSurveyRoles;

bool ffx_survey_parse_property(const uint8_t* value, size_t value_len, const uint8_t* process,
                               size_t process_len, FfxSurveyOptions* out);
bool ffx_survey_parse_start_words(const uint8_t* value, size_t value_len, const uint8_t* process,
                                  size_t process_len, FfxSurveyStartWords* out);
void ffx_survey_state_init(FfxSurveyState* state);
bool ffx_survey_on_property_change(FfxSurveyState* state, uint32_t serial,
                                   const FfxSurveyOptions* opts);
bool ffx_survey_consume_frame(FfxSurveyState* state, uint32_t* out_shot, uint32_t* out_frame);
bool ffx_survey_consume_miss(FfxSurveyState* state);
size_t ffx_survey_format_name(int32_t vk_format, uint8_t* out, size_t out_cap);
const char* ffx_survey_layout_name(int32_t layout);
size_t ffx_survey_usage_name(uint32_t usage, uint8_t* out, size_t out_cap);
size_t ffx_survey_fmt_target(const FfxSurveyTargetInfo* t, uint8_t* out, size_t out_cap);
size_t ffx_survey_fmt_brief(const FfxSurveyImageInfo* img, uint32_t fallback_id, uint8_t* out,
                            size_t out_cap);
size_t ffx_survey_fmt_image_full(const FfxSurveyImageInfo* img, uint8_t* out, size_t out_cap);
size_t ffx_survey_fmt_frame_header(const uint8_t* pkg, size_t pkg_len, uint32_t shot,
                                   uint32_t frame, size_t events, const FfxSurveyCalls* calls,
                                   uint8_t* out, size_t out_cap);
size_t ffx_survey_fmt_lapis_summary(const FfxSurveyRoles* roles, uint8_t* out, size_t out_cap);
bool ffx_survey_is_near_identity(const float* m);

typedef struct FfxVideoSlotCandidate {
    uint64_t id;
    uint64_t seq;
    uint32_t frames;
    float fps;
    uint8_t state;
    uint8_t _pad[7];
} FfxVideoSlotCandidate;

int32_t ffx_video_state_rank(uint8_t state);
uint64_t ffx_arbitrate_video(const FfxVideoSlotCandidate* slots, size_t count);
uint64_t ffx_rays_mix_key(uint64_t h, uint64_t v);
uint64_t ffx_rays_captured_vertices(bool is_triangle_list, uint32_t count, uint32_t instances);
uint64_t ffx_rays_align_up(uint64_t v, uint64_t a);
uint64_t ffx_rays_power_of_two_at_least(uint64_t v);

#ifdef __cplusplus
}
#endif
