/*
 * SPDX-FileCopyrightText: IRedDragonICY
 * SPDX-License-Identifier: LicenseRef-IRedDragonICY-NC-1.0
 */

#include "lapis/projection.h"

#include <cstring>

namespace framefx::lapis {
namespace {

struct FloatBlock {
    const float* data;
    size_t len;
};

extern "C" {
bool framefx_lapis_as_projection(const float* m, bool row_major, Projection* out);
float framefx_lapis_projection_fov_y(const Projection* p);
float framefx_lapis_projection_aspect(const Projection* p);
bool framefx_lapis_projection_planes(const Projection* p, uint8_t range, float* near, float* far);
bool framefx_lapis_find_view_projection(const FloatBlock* blocks, size_t count, float aspect,
                                        ViewProjection* out);
bool framefx_lapis_eye_of(const float* vp, float* out);
bool framefx_lapis_find_light_direction(const FloatBlock* blocks, size_t count, bool reversed,
                                        const float* eye, float* out, float* scales, float* matrix);
size_t framefx_lapis_light_matrices(const FloatBlock* blocks, size_t count, LightMatrix* out,
                                    size_t cap);

void* framefx_lapis_projection_vote_new();
void framefx_lapis_projection_vote_free(void* v);
void framefx_lapis_projection_vote_scan(void* v, const float* floats, size_t count, float aspect,
                                        uint8_t range, uint64_t tag, size_t base_offset);
bool framefx_lapis_projection_vote_best(const void* v, Projection* out, float* near, float* far,
                                        ProjectionVote::Hit* hits, size_t* hit_count);
void framefx_lapis_projection_vote_clear(void* v);

void* framefx_lapis_light_vote_new();
void framefx_lapis_light_vote_free(void* v);
void framefx_lapis_light_vote_add(void* v, const FloatBlock* blocks, size_t count, bool reversed,
                                  const float* eye, uint32_t draws, uint64_t image, bool flips_y,
                                  const float* region);
bool framefx_lapis_light_vote_settle(void* v, float* out, float* scales);
size_t framefx_lapis_light_vote_cascades(const void* v, LightVote::Cascade* out, size_t cap);
uint64_t framefx_lapis_light_vote_frame(const void* v);
}

std::vector<FloatBlock> toBlocks(const std::vector<Constants>& blocks) {
    std::vector<FloatBlock> fb;
    fb.reserve(blocks.size());
    for (const Constants& c : blocks) {
        fb.push_back({c.values.data(), c.values.size()});
    }
    return fb;
}

}  // namespace

float Projection::fovY() const {
    return framefx_lapis_projection_fov_y(this);
}

float Projection::aspect() const {
    return framefx_lapis_projection_aspect(this);
}

bool Projection::planes(DepthRange range, float* near, float* far) const {
    return framefx_lapis_projection_planes(this, static_cast<uint8_t>(range), near, far);
}

bool AsProjection(const float* m, bool rowMajor, Projection* out) {
    return framefx_lapis_as_projection(m, rowMajor, out);
}

bool FindViewProjection(const std::vector<Constants>& blocks, float aspect, ViewProjection* out) {
    const auto fb = toBlocks(blocks);
    return framefx_lapis_find_view_projection(fb.data(), fb.size(), aspect, out);
}

bool EyeOf(const float vp[16], float out[3]) {
    return framefx_lapis_eye_of(vp, out);
}

std::vector<LightMatrix> LightMatrices(const std::vector<Constants>& blocks) {
    const auto fb = toBlocks(blocks);
    const size_t n = framefx_lapis_light_matrices(fb.data(), fb.size(), nullptr, 0);
    std::vector<LightMatrix> out(n);
    if (n > 0) {
        framefx_lapis_light_matrices(fb.data(), fb.size(), out.data(), n);
    }
    return out;
}

bool FindLightDirection(const std::vector<Constants>& blocks, bool reversed, const float* eye,
                        float out[3], float* scales, float* matrix) {
    const auto fb = toBlocks(blocks);
    return framefx_lapis_find_light_direction(fb.data(), fb.size(), reversed, eye, out, scales,
                                              matrix);
}

ProjectionVote::ProjectionVote() : impl_(framefx_lapis_projection_vote_new()) {}

ProjectionVote::~ProjectionVote() {
    framefx_lapis_projection_vote_free(impl_);
}

ProjectionVote& ProjectionVote::operator=(ProjectionVote&& o) noexcept {
    if (this != &o) {
        framefx_lapis_projection_vote_free(impl_);
        impl_ = o.impl_;
        o.impl_ = nullptr;
    }
    return *this;
}

void ProjectionVote::scan(const float* floats, size_t count, float aspect, DepthRange range,
                          uint64_t tag, size_t baseOffset) {
    framefx_lapis_projection_vote_scan(impl_, floats, count, aspect, static_cast<uint8_t>(range),
                                       tag, baseOffset);
}

bool ProjectionVote::best(Projection* out, float* near, float* far, std::vector<Hit>* hits) const {
    Hit buf[4]{};
    size_t count = 0;
    const bool ok = framefx_lapis_projection_vote_best(
            impl_, out, near, far, hits != nullptr ? buf : nullptr,
            hits != nullptr ? &count : nullptr);
    if (ok && hits != nullptr) {
        hits->assign(buf, buf + count);
    }
    return ok;
}

void ProjectionVote::clear() {
    framefx_lapis_projection_vote_clear(impl_);
}

LightVote::LightVote() : impl_(framefx_lapis_light_vote_new()) {}

LightVote::~LightVote() {
    framefx_lapis_light_vote_free(impl_);
}

LightVote& LightVote::operator=(LightVote&& o) noexcept {
    if (this != &o) {
        framefx_lapis_light_vote_free(impl_);
        impl_ = o.impl_;
        o.impl_ = nullptr;
    }
    return *this;
}

void LightVote::add(const std::vector<Constants>& blocks, bool reversed, const float* eye,
                    uint32_t draws, ImageId image, bool flipsY, const float region[4]) {
    const auto fb = toBlocks(blocks);
    framefx_lapis_light_vote_add(impl_, fb.data(), fb.size(), reversed, eye, draws, image, flipsY,
                                 region);
}

bool LightVote::settle(float out[3], float scales[3]) {
    return framefx_lapis_light_vote_settle(impl_, out, scales);
}

std::vector<LightVote::Cascade> LightVote::cascades() const {
    const size_t n = framefx_lapis_light_vote_cascades(impl_, nullptr, 0);
    std::vector<Cascade> out(n);
    if (n > 0) {
        framefx_lapis_light_vote_cascades(impl_, out.data(), n);
    }
    return out;
}

uint64_t LightVote::frame() const {
    return framefx_lapis_light_vote_frame(impl_);
}

}  // namespace framefx::lapis
