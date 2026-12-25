/*
 * SPDX-FileCopyrightText: IRedDragonICY
 * SPDX-License-Identifier: LicenseRef-IRedDragonICY-NC-1.0
 */

#pragma once

#include <cstddef>
#include <cstdint>

namespace framefx::luwes::afme {

inline constexpr uint8_t kOfPhaseUninit = 0;
inline constexpr uint8_t kOfPhaseHwActive = 1;
inline constexpr uint8_t kOfPhaseFallbackCompute = 2;
inline constexpr uint8_t kOfPhaseFallbackRejected = 3;
inline constexpr uint8_t kOfPhaseError = 4;

inline constexpr uint8_t kOfRejectNone = 0;
inline constexpr uint8_t kOfRejectSizeTooSmall = 1;
inline constexpr uint8_t kOfRejectSizeTooLarge = 2;
inline constexpr uint8_t kOfRejectUnsupportedGrid = 3;
inline constexpr uint8_t kOfRejectOverBudget = 4;
inline constexpr uint8_t kOfRejectDriverError = 5;

inline constexpr uint8_t kOfPerfSlow = 0;
inline constexpr uint8_t kOfPerfMedium = 1;
inline constexpr uint8_t kOfPerfFast = 2;

inline constexpr uint32_t kOfGrid4x4Bit = 0x4u;
inline constexpr uint32_t kOfGrid8x8Bit = 0x8u;

inline constexpr uint32_t kOfModeInterpolate = 0;
inline constexpr uint32_t kOfModeExtrapolate = 1;

struct ReprojResult {
    float reproject[16];     // offset 0
    float prev_jitter[2];    // offset 64
    float cur_jitter[2];     // offset 72
    float centre_shift_ndc;  // offset 80
    float det;               // offset 84
    uint8_t valid;           // offset 88
    uint8_t cut;             // offset 89
    uint8_t singular;        // offset 90
    uint8_t _pad;            // offset 91
};
static_assert(sizeof(ReprojResult) == 92 && offsetof(ReprojResult, valid) == 88);

struct OfSessionConfig {
    uint32_t input_width;           // offset 0
    uint32_t input_height;          // offset 4
    uint32_t min_width;             // offset 8
    uint32_t min_height;            // offset 12
    uint32_t max_width;             // offset 16
    uint32_t max_height;            // offset 20
    uint32_t grid_size;             // offset 24 (4 or 8)
    uint32_t perf_level;            // offset 28 (0=Slow, 1=Medium, 2=Fast)
    uint64_t target_budget_ns;      // offset 32
    uint32_t fallback_streak_limit; // offset 40
    uint32_t recover_streak_limit;  // offset 44
    uint32_t supported_grids_mask;  // offset 48
    uint8_t is_video;               // offset 52
    uint8_t _pad[3];                // offset 53
};
static_assert(sizeof(OfSessionConfig) == 56 && offsetof(OfSessionConfig, target_budget_ns) == 32);

struct OfSessionState {
    uint32_t aligned_width;       // offset 0
    uint32_t aligned_height;      // offset 4
    uint32_t grid_width;          // offset 8
    uint32_t grid_height;         // offset 12
    uint64_t smoothed_time_ns;    // offset 16
    uint32_t over_budget_streak;  // offset 24
    uint32_t under_budget_streak; // offset 28
    uint8_t phase;                // offset 32
    uint8_t grid_size;            // offset 33
    uint8_t perf_level;           // offset 34
    uint8_t need_recreate;        // offset 35
    uint8_t reject_reason;        // offset 36
    uint8_t _pad[3];              // offset 37
};
static_assert(sizeof(OfSessionState) == 40 && offsetof(OfSessionState, phase) == 32);

struct OfSessionDecision {
    uint32_t aligned_width;   // offset 0
    uint32_t aligned_height;  // offset 4
    uint32_t grid_width;      // offset 8
    uint32_t grid_height;     // offset 12
    uint8_t use_hw_ofe;       // offset 16
    uint8_t recreate_session; // offset 17
    uint8_t grid_size;        // offset 18
    uint8_t perf_level;       // offset 19
    uint8_t reject_reason;    // offset 20
    uint8_t phase;            // offset 21
    uint8_t _pad[2];          // offset 22
};
static_assert(sizeof(OfSessionDecision) == 24 && offsetof(OfSessionDecision, use_hw_ofe) == 16);

struct OfFlowParams {
    float inv_flow_res[2];      // offset 0
    float inv_color_res[2];     // offset 8
    float flow_scale[2];        // offset 16
    float grid_size_px;         // offset 24
    float smooth_sigma;         // offset 28
    float dilation_radius;      // offset 32
    float disocclusion_thresh;  // offset 36
    float confidence_floor;     // offset 40
    float confidence_power;     // offset 44
    float depth_weight;         // offset 48
    float velocity_weight;      // offset 52
    float camera_weight;        // offset 56
    uint32_t flags;             // offset 60
};
static_assert(sizeof(OfFlowParams) == 64 && offsetof(OfFlowParams, flags) == 60);

struct OfWarpPushConstants {
    float phase;              // offset 0
    float inv_phase;          // offset 4
    uint32_t mode;            // offset 8 (0=Interpolate, 1=Extrapolate)
    uint32_t flags;           // offset 12
    float cur_jitter[2];      // offset 16
    float prev_jitter[2];     // offset 24
    float inv_out_res[2];     // offset 32
    float flow_trust;         // offset 40
    float disocclusion_bias;  // offset 44
};
static_assert(sizeof(OfWarpPushConstants) == 48 && offsetof(OfWarpPushConstants, flow_trust) == 40);

struct CutMetrics {
    float fp16_mean_err;      // offset 0
    float fp16_high_frac;     // offset 4
    float luma_sad_mean;      // offset 8
    float flow_div_mean;      // offset 12
    float flow_div_high_frac; // offset 16
    uint8_t is_cut;           // offset 20
    uint8_t reason_mask;      // offset 21 (bit0=fp16, bit1=luma, bit2=flow_div)
    uint8_t _pad[2];          // offset 22
};
static_assert(sizeof(CutMetrics) == 24 && offsetof(CutMetrics, is_cut) == 20);

struct ThumbVoteFfi {
    uint64_t err[4];
    float shown;
    bool flat;
    uint8_t _pad[3];
};
static_assert(sizeof(ThumbVoteFfi) == 40);

struct VelocitySampleFfi {
    float raw[2];
    float camera[2];
};

struct VelocityEncodingFfi {
    float bias;
    float scale[2];
    float residual;
    float inliers;
    float confidence;
    uint8_t kind;
    uint8_t _pad[3];
};
static_assert(sizeof(VelocityEncodingFfi) == 28);

struct VelocityFilterStatsFfi {
    double err_sum;
    size_t out_count;
    uint32_t err_count;
    uint32_t _pad;
};

struct VelocityAdoptStateFfi {
    VelocityEncodingFfi candidate;
    VelocityEncodingFfi last;
    float bias;
    float scale[2];
    float confidence;
    uint32_t fits;
    uint32_t adopted;
    uint32_t contradicted;
    uint8_t kind;
    bool flipped;
    bool candidate_flipped;
    uint8_t _pad;
};

extern "C" {

bool framefx_afme_invert_4x4(const float m[16], float out[16]);
void framefx_afme_mul_4x4(const float a[16], const float b[16], float out[16]);
void framefx_afme_unjitter_vp(const float vp[16], const float jitter[2], float out[16]);
ReprojResult framefx_afme_reprojection_delta(const float prev_vp_unjittered[16],
                                             const float cur_vp_jittered[16],
                                             const float prev_jitter[2],
                                             const float cur_jitter[2], float cut_ndc);

void framefx_afme_session_reset(OfSessionState* st);
OfSessionDecision framefx_afme_session_configure(OfSessionState* st, const OfSessionConfig* cfg);
OfSessionDecision framefx_afme_session_observe_time(OfSessionState* st, const OfSessionConfig* cfg,
                                                    uint64_t elapsed_ns);
OfSessionDecision framefx_afme_session_on_reject(OfSessionState* st, uint8_t reason);

OfFlowParams framefx_afme_pack_flow_params(uint32_t width, uint32_t height, uint32_t grid_w,
                                           uint32_t grid_h, uint8_t grid_size,
                                           float flow_unit_scale, float smooth_sigma,
                                           float dilation_radius, float disocclusion_thresh,
                                           float depth_conf, float velocity_conf, float camera_conf,
                                           uint32_t flags);
OfWarpPushConstants framefx_afme_pack_warp_pc(float phase, uint32_t mode, uint32_t out_w,
                                              uint32_t out_h, const float cur_jitter[2],
                                              const float prev_jitter[2], float flow_trust,
                                              float disocclusion_bias, uint32_t flags);

bool framefx_afme_eval_cut_fp16(const uint16_t* raw_rgba16f, size_t count);
bool framefx_afme_eval_cut_luma_u8(const uint8_t* prev, const uint8_t* cur, size_t count);
bool framefx_afme_eval_flow_divergence(const float* flow_xy, size_t grid_w, size_t grid_h);
CutMetrics framefx_afme_eval_cut_unified(const uint16_t* raw_rgba16f, size_t fp16_count,
                                         const uint8_t* prev_luma, const uint8_t* cur_luma,
                                         size_t luma_count, const float* flow_xy, size_t grid_w,
                                         size_t grid_h);

ThumbVoteFfi framefx_afme_compare_thumbs(size_t w, size_t h, const uint8_t* real_rgba,
                                         const uint8_t* scene_rgba, int32_t current);
int32_t framefx_afme_vote_of(const ThumbVoteFfi* v);

void framefx_afme_camera_axes(const float vp[16], float out[16]);
void framefx_afme_toward_eye(const float vp[16], const double eye[3], float out[16]);
bool framefx_afme_relative_camera(const float vp[16], float inverse[16], float view_projection[16],
                                  double eye[3]);

float framefx_afme_half_to_float(uint16_t h);
VelocityFilterStatsFfi framefx_afme_filter_velocity_samples(const uint16_t* raw,
                                                            const uint16_t* field, size_t count,
                                                            float level_to_frame,
                                                            VelocitySampleFfi* out_straight,
                                                            VelocitySampleFfi* out_flipped);
bool framefx_afme_adopt_velocity_fit(VelocityAdoptStateFfi* st, const VelocityEncodingFfi* a,
                                     const VelocityEncodingFfi* b, uint32_t extent_w,
                                     uint32_t extent_h);

}  // extern "C"

}  // namespace framefx::luwes::afme
