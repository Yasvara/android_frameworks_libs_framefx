/*
 * SPDX-FileCopyrightText: IRedDragonICY
 * SPDX-License-Identifier: LicenseRef-IRedDragonICY-NC-1.0
 */

#pragma once

#include <cstdint>
#include <cstring>

#include "luwes/of_ffi.h"

// How the game's scene, as stored, lines up with the frame shown: the two compared as RGBA8
// thumbnails of one size. Delegated to `luwes/afme_rs/src/orientation_neon.rs` (handwritten
// baseline ARMv8-A 128-bit NEON, zero SVE/SVE2, `#![no_std]` zero-alloc).
namespace framefx::luwes {

// A pixel counts as showing the scene within this many spreads of it.
inline constexpr float kShownSpread = 0.35f;
// A thumbnail whose luma spreads less than this (of 255) says nothing: a flat or black frame.
inline constexpr float kFlatSpread = 2.0f;

struct ThumbVote {
    uint64_t err[4] = {};  // per flip, bit 0 flips y, bit 1 flips x; in thousandths of a spread
    float shown = -1.0f;   // share of the frame showing the scene at `current`; -1 unknown
    bool flat = false;
};

// `current` is the decided flip, or -1. W and H are the thumbnails' size.
template <int W, int H>
ThumbVote CompareThumbs(const uint8_t* real, const uint8_t* scene, int current) {
    const afme::ThumbVoteFfi raw = afme::framefx_afme_compare_thumbs(W, H, real, scene, current);
    ThumbVote v;
    std::memcpy(v.err, raw.err, sizeof(v.err));
    v.shown = raw.shown;
    v.flat = raw.flat;
    return v;
}

// The flip one vote is for, or -1 when no flip wins clearly.
inline int VoteOf(const ThumbVote& v) {
    afme::ThumbVoteFfi raw = {};
    std::memcpy(raw.err, v.err, sizeof(raw.err));
    raw.shown = v.shown;
    raw.flat = v.flat;
    return afme::framefx_afme_vote_of(&raw);
}

}  // namespace framefx::luwes
