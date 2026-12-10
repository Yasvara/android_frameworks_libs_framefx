/*
 * SPDX-FileCopyrightText: IRedDragonICY
 * SPDX-License-Identifier: LicenseRef-IRedDragonICY-NC-1.0
 */

#pragma once

#include <cstdint>

namespace framefx::video {

struct Extent {
    uint32_t width = 0;
    uint32_t height = 0;
};

// A window below this is not laid out yet: its size is a placeholder, never a video size.
inline constexpr uint32_t kMinWindowSide = 64;

inline bool WindowSizeIsReal(int width, int height) {
    return width >= static_cast<int>(kMinWindowSide) &&
           height >= static_cast<int>(kMinWindowSide);
}

// The frame's aspect fitted inside the shown extent, both in the frame's own axes: a window
// animating through several heights gives one output size. Integer math only.
inline Extent FitExtent(uint32_t frameWidth, uint32_t frameHeight, uint32_t shownWidth,
                        uint32_t shownHeight) {
    if (frameWidth == 0 || frameHeight == 0 || shownWidth == 0 || shownHeight == 0) {
        return {shownWidth, shownHeight};
    }
    if (static_cast<uint64_t>(shownWidth) * frameHeight <=
        static_cast<uint64_t>(shownHeight) * frameWidth) {
        // The width is the limit.
        return {shownWidth,
                static_cast<uint32_t>((static_cast<uint64_t>(shownWidth) * frameHeight +
                                       frameWidth / 2) / frameWidth)};
    }
    return {static_cast<uint32_t>((static_cast<uint64_t>(shownHeight) * frameWidth +
                                   frameHeight / 2) / frameHeight),
            shownHeight};
}

}  // namespace framefx::video
