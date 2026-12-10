/*
 * SPDX-FileCopyrightText: IRedDragonICY
 * SPDX-License-Identifier: LicenseRef-IRedDragonICY-NC-1.0
 */

#include <gtest/gtest.h>

#include "video/sizing.h"

namespace framefx::video {
namespace {

TEST(Sizing, AShortsLayoutAnimationLandsOnOneOutputSize) {
    // 720x1280 Short on the 1280-wide panel: the window height animates through these.
    for (uint32_t shown : {2604u, 2452u, 2296u, 2276u}) {
        const Extent e = FitExtent(720, 1280, 1280, shown);
        EXPECT_EQ(e.width, 1280u) << shown;
        EXPECT_EQ(e.height, 2276u) << shown;
    }
}

TEST(Sizing, LandscapeVideoFitsTheWidth) {
    const Extent e = FitExtent(1920, 1080, 1280, 2276);
    EXPECT_EQ(e.width, 1280u);
    EXPECT_EQ(e.height, 720u);
}

TEST(Sizing, AWindowSmallerThanTheFrameIsTheLimit) {
    const Extent e = FitExtent(1280, 720, 640, 360);
    EXPECT_EQ(e.width, 640u);
    EXPECT_EQ(e.height, 360u);
}

TEST(Sizing, NothingKnownKeepsTheShownExtent) {
    const Extent e = FitExtent(0, 0, 1280, 2276);
    EXPECT_EQ(e.width, 1280u);
    EXPECT_EQ(e.height, 2276u);
}

TEST(Sizing, APlaceholderWindowIsNotAVideoSize) {
    // Not laid out yet: the SurfaceView reports a tiny size and must not size the output.
    EXPECT_FALSE(WindowSizeIsReal(16, 4));
    EXPECT_FALSE(WindowSizeIsReal(0, 0));
    EXPECT_FALSE(WindowSizeIsReal(-1, 2772));
    // A small PiP is still a real size.
    EXPECT_TRUE(WindowSizeIsReal(360, 640));
    EXPECT_TRUE(WindowSizeIsReal(1280, 2276));
}

}  // namespace
}  // namespace framefx::video
