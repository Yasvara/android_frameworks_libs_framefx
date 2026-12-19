// SPDX-FileCopyrightText: IRedDragonICY
// SPDX-License-Identifier: LicenseRef-IRedDragonICY-NC-1.0

//! Output sizing and UBWC tile alignment for the video path.

/// A window below this side length is not laid out yet: a placeholder, never a video size.
pub const K_MIN_WINDOW_SIDE: u32 = 64;

/// RGBA8888 UBWC tile dimensions on Adreno (SM8735).
pub const K_TILE_WIDTH: u32 = 16;
pub const K_TILE_HEIGHT: u32 = 4;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Extent {
    pub width: u32,
    pub height: u32,
}

#[inline]
pub const fn window_size_is_real(width: i32, height: i32) -> bool {
    width >= K_MIN_WINDOW_SIDE as i32 && height >= K_MIN_WINDOW_SIDE as i32
}

#[inline]
pub const fn fit_extent(
    frame_width: u32,
    frame_height: u32,
    shown_width: u32,
    shown_height: u32,
) -> Extent {
    if frame_width == 0 || frame_height == 0 || shown_width == 0 || shown_height == 0 {
        return Extent { width: shown_width, height: shown_height };
    }
    let lhs = (shown_width as u64) * (frame_height as u64);
    let rhs = (shown_height as u64) * (frame_width as u64);
    if lhs <= rhs {
        let h = (lhs + (frame_width as u64) / 2) / (frame_width as u64);
        let h = if h == 0 { 1 } else if h > u32::MAX as u64 { u32::MAX } else { h as u32 };
        Extent { width: shown_width, height: h }
    } else {
        let w = (rhs + (frame_height as u64) / 2) / (frame_height as u64);
        let w = if w == 0 { 1 } else if w > u32::MAX as u64 { u32::MAX } else { w as u32 };
        Extent { width: w, height: shown_height }
    }
}

#[inline]
pub const fn align_ubwc_tile(width: u32, height: u32) -> Extent {
    let w = if width == 0 {
        0
    } else {
        let rounded = width.saturating_add(K_TILE_WIDTH - 1);
        (rounded / K_TILE_WIDTH) * K_TILE_WIDTH
    };
    let h = if height == 0 {
        0
    } else {
        let rounded = height.saturating_add(K_TILE_HEIGHT - 1);
        (rounded / K_TILE_HEIGHT) * K_TILE_HEIGHT
    };
    Extent { width: w, height: h }
}
