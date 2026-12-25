/*
 * SPDX-FileCopyrightText: IRedDragonICY
 * SPDX-License-Identifier: LicenseRef-IRedDragonICY-NC-1.0
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "lapis/model.h"

// The game's camera projection P, view-projection P V, and shadow-cascade light solver,
// backed by `liblapis_rs` (`lapis/rust/src/projection.rs`).
namespace framefx::lapis {

enum class DepthRange : uint8_t {
    kReversed = 0,  // [0, 1], near at 1 (cleared to 0)
    kForward = 1,   // [0, 1], near at 0
    kForwardGl = 2, // [-1, 1] clip depth, stored as [0, 1]
};

struct Projection {
    float sx = 0, sy = 0;  // focal scales
    float jx = 0, jy = 0;  // jitter, in clip units
    float a = 0, b = 0;    // clip depth = c + b / view distance, c = w * a
    float w = 0;
    bool rowMajor = false;

    float fovY() const;    // degrees
    float aspect() const;  // width over height of the view
    bool planes(DepthRange range, float* near, float* far) const;
};

bool AsProjection(const float* m, bool rowMajor, Projection* out);

inline DepthRange RangeOf(bool reversed, bool glClip) {
    return reversed ? DepthRange::kReversed : glClip ? DepthRange::kForwardGl : DepthRange::kForward;
}

inline float ViewDistance(const Projection& p, DepthRange range, float stored) {
    const float clip = range == DepthRange::kForwardGl ? 2.0f * stored - 1.0f : stored;
    return p.b / (clip - (p.w < 0 ? -p.a : p.a));
}

struct ViewProjection {
    float m[16] = {};
    float jx = 0, jy = 0;
    bool world = false;
};

bool FindViewProjection(const std::vector<Constants>& blocks, float aspect, ViewProjection* out);

bool FindLightDirection(const std::vector<Constants>& blocks, bool reversed, const float* eye,
                        float out[3], float* scales = nullptr, float* matrix = nullptr);

struct LightMatrix {
    size_t block;
    size_t offset;
    float scale;
    float tx, ty, tz;
};
std::vector<LightMatrix> LightMatrices(const std::vector<Constants>& blocks);

bool EyeOf(const float vp[16], float out[3]);

class ProjectionVote {
  public:
    struct Hit {
        uint64_t tag = 0;
        size_t offset = 0;
    };

    ProjectionVote();
    ~ProjectionVote();
    ProjectionVote(const ProjectionVote&) = delete;
    ProjectionVote& operator=(const ProjectionVote&) = delete;
    ProjectionVote(ProjectionVote&& o) noexcept : impl_(o.impl_) { o.impl_ = nullptr; }
    ProjectionVote& operator=(ProjectionVote&& o) noexcept;

    void scan(const float* floats, size_t count, float aspect, DepthRange range, uint64_t tag = 0,
              size_t baseOffset = 0);
    bool best(Projection* out, float* near, float* far, std::vector<Hit>* hits = nullptr) const;
    void clear();

  private:
    void* impl_ = nullptr;
};

class LightVote {
public:
    struct Cascade {
        ImageId image = 0;
        float matrix[16] = {};
        bool reversed = false;
        bool flipsY = false;
        float scale = 0;
        uint64_t frame = 0;
        float region[4] = {0, 0, 1, 1};
    };

    LightVote();
    ~LightVote();
    LightVote(const LightVote&) = delete;
    LightVote& operator=(const LightVote&) = delete;
    LightVote(LightVote&& o) noexcept : impl_(o.impl_) { o.impl_ = nullptr; }
    LightVote& operator=(LightVote&& o) noexcept;

    void add(const std::vector<Constants>& blocks, bool reversed, const float* eye, uint32_t draws,
             ImageId image = 0, bool flipsY = false, const float region[4] = nullptr);
    bool settle(float out[3], float scales[3]);

    std::vector<Cascade> cascades() const;
    uint64_t frame() const;

    static constexpr int kTakeOver = 15;
    static constexpr int kHold = 120;

private:
    void* impl_ = nullptr;
};

}  // namespace framefx::lapis
