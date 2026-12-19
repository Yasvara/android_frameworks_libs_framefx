/*
 * SPDX-FileCopyrightText: IRedDragonICY
 * SPDX-License-Identifier: LicenseRef-IRedDragonICY-NC-1.0
 */

#pragma once

#include <cstdint>

#include "video/ffi.h"

namespace framefx::video {

struct Extent {
    uint32_t width = 0;
    uint32_t height = 0;
};

// A window below this is not laid out yet: its size is a placeholder, never a video size.
inline constexpr uint32_t kMinWindowSide = 64;
inline constexpr uint32_t kTileWidth = 16;   // RGBA8888 UBWC tile
inline constexpr uint32_t kTileHeight = 4;

inline bool WindowSizeIsReal(int width, int height) {
    return ffi::framefx_video_window_size_is_real(width, height);
}

// The frame's aspect fitted inside the shown extent, both in the frame's own axes: a window
// animating through several heights gives one output size. Integer math only (via Rust FFI).
inline Extent FitExtent(uint32_t frameWidth, uint32_t frameHeight, uint32_t shownWidth,
                        uint32_t shownHeight) {
    const ffi::FfiExtent e =
            ffi::framefx_video_fit_extent(frameWidth, frameHeight, shownWidth, shownHeight);
    return {e.width, e.height};
}

inline Extent AlignTileExtent(uint32_t width, uint32_t height) {
    const ffi::FfiExtent e = ffi::framefx_video_align_ubwc_tile(width, height);
    return {e.width, e.height};
}

}  // namespace framefx::video
