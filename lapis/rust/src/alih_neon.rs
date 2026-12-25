// SPDX-FileCopyrightText: IRedDragonICY
// SPDX-License-Identifier: LicenseRef-IRedDragonICY-NC-1.0

//! Lapis recorder hot paths accelerated in Rust with handwritten baseline ARMv8-A 128-bit NEON
//! (strictly 0 SVE/SVE2):
//!   - `hash_bytes`, `alih_mix`, `alih_slot`
//!   - `index_minmax_u8`, `index_minmax_u16`, `index_minmax_u32` (NEON `vminq`/`vmaxq`)
//!   - `find_font_magic_offsets` (NEON 16-byte/iter SFNT/TTC magic scanner)
//!   - `validate_sfnt_header` & `scan_sfnt_records` (safe bounds-checked SFNT parser)

#[cfg(target_arch = "aarch64")]
use core::arch::aarch64::{
    vceqq_u32, vdupq_n_u16, vdupq_n_u32, vdupq_n_u8, vld1q_u16, vld1q_u32, vld1q_u8, vmaxq_u16,
    vmaxq_u32, vmaxq_u8, vmaxvq_u16, vmaxvq_u32, vmaxvq_u8, vminq_u16, vminq_u32, vminq_u8,
    vminvq_u16, vminvq_u32, vminvq_u8, vorrq_u32,
};

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IndexMinMax {
    pub low: u32,
    pub high: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SfntScanResult {
    pub extent: u64,
    pub head_offset: u64,
    pub has_head: bool,
    pub valid: bool,
    pub _pad: [u8; 6],
}

#[inline]
pub fn hash_bytes(data: &[u8], mut h: u64) -> u64 {
    let mut chunks = data.chunks_exact(8);
    for c in &mut chunks {
        let v = u64::from_ne_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
        h = (h ^ v).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        h ^= h >> 29;
    }
    for &b in chunks.remainder() {
        h = (h ^ (b as u64)).wrapping_mul(0x0100_0000_01B3);
    }
    h
}

#[inline]
pub fn alih_mix(mut h: u64, v: u64) -> u64 {
    h = (h ^ v).wrapping_mul(0x0100_0000_01B3);
    h ^ (h >> 29)
}

#[inline]
pub fn alih_slot(atlas: u32, key: u64) -> u64 {
    key ^ (atlas as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
}

#[allow(dead_code)]
pub fn index_minmax_u8_scalar(data: &[u8]) -> IndexMinMax {
    if data.is_empty() {
        return IndexMinMax { low: u32::MAX, high: 0 };
    }
    let mut lo = u8::MAX;
    let mut hi = 0u8;
    for &v in data {
        if v < lo { lo = v; }
        if v > hi { hi = v; }
    }
    IndexMinMax { low: lo as u32, high: hi as u32 }
}

#[allow(dead_code)]
pub fn index_minmax_u16_scalar(data: &[u8], count: usize) -> IndexMinMax {
    let n = count.min(data.len() / 2);
    if n == 0 {
        return IndexMinMax { low: u32::MAX, high: 0 };
    }
    let mut lo = u16::MAX;
    let mut hi = 0u16;
    for i in 0..n {
        let v = u16::from_ne_bytes([data[i * 2], data[i * 2 + 1]]);
        if v < lo { lo = v; }
        if v > hi { hi = v; }
    }
    IndexMinMax { low: lo as u32, high: hi as u32 }
}

#[allow(dead_code)]
pub fn index_minmax_u32_scalar(data: &[u8], count: usize) -> IndexMinMax {
    let n = count.min(data.len() / 4);
    if n == 0 {
        return IndexMinMax { low: u32::MAX, high: 0 };
    }
    let mut lo = u32::MAX;
    let mut hi = 0u32;
    for i in 0..n {
        let b = i * 4;
        let v = u32::from_ne_bytes([data[b], data[b + 1], data[b + 2], data[b + 3]]);
        if v < lo { lo = v; }
        if v > hi { hi = v; }
    }
    IndexMinMax { low: lo, high: hi }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn index_minmax_u8_neon(data: &[u8]) -> IndexMinMax {
    let n = data.len();
    if n == 0 {
        return IndexMinMax { low: u32::MAX, high: 0 };
    }
    let mut vlo = vdupq_n_u8(u8::MAX);
    let mut vhi = vdupq_n_u8(0);
    let mut i = 0usize;
    let end = n & !15usize;
    while i < end {
        let v = vld1q_u8(data.as_ptr().add(i));
        vlo = vminq_u8(vlo, v);
        vhi = vmaxq_u8(vhi, v);
        i += 16;
    }
    let mut lo = vminvq_u8(vlo);
    let mut hi = vmaxvq_u8(vhi);
    while i < n {
        let v = data[i];
        if v < lo { lo = v; }
        if v > hi { hi = v; }
        i += 1;
    }
    IndexMinMax { low: lo as u32, high: hi as u32 }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn index_minmax_u16_neon(data: &[u8], count: usize) -> IndexMinMax {
    let n = count.min(data.len() / 2);
    if n == 0 {
        return IndexMinMax { low: u32::MAX, high: 0 };
    }
    let mut vlo = vdupq_n_u16(u16::MAX);
    let mut vhi = vdupq_n_u16(0);
    let mut i = 0usize;
    let end = n & !7usize;
    let ptr = data.as_ptr();
    while i < end {
        let mut tmp = [0u16; 8];
        core::ptr::copy_nonoverlapping(ptr.add(i * 2), tmp.as_mut_ptr().cast::<u8>(), 16);
        let v = vld1q_u16(tmp.as_ptr());
        vlo = vminq_u16(vlo, v);
        vhi = vmaxq_u16(vhi, v);
        i += 8;
    }
    let mut lo = vminvq_u16(vlo);
    let mut hi = vmaxvq_u16(vhi);
    while i < n {
        let v = u16::from_ne_bytes([data[i * 2], data[i * 2 + 1]]);
        if v < lo { lo = v; }
        if v > hi { hi = v; }
        i += 1;
    }
    IndexMinMax { low: lo as u32, high: hi as u32 }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn index_minmax_u32_neon(data: &[u8], count: usize) -> IndexMinMax {
    let n = count.min(data.len() / 4);
    if n == 0 {
        return IndexMinMax { low: u32::MAX, high: 0 };
    }
    let mut vlo = vdupq_n_u32(u32::MAX);
    let mut vhi = vdupq_n_u32(0);
    let mut i = 0usize;
    let end = n & !3usize;
    let ptr = data.as_ptr();
    while i < end {
        let mut tmp = [0u32; 4];
        core::ptr::copy_nonoverlapping(ptr.add(i * 4), tmp.as_mut_ptr().cast::<u8>(), 16);
        let v = vld1q_u32(tmp.as_ptr());
        vlo = vminq_u32(vlo, v);
        vhi = vmaxq_u32(vhi, v);
        i += 4;
    }
    let mut lo = vminvq_u32(vlo);
    let mut hi = vmaxvq_u32(vhi);
    while i < n {
        let b = i * 4;
        let v = u32::from_ne_bytes([data[b], data[b + 1], data[b + 2], data[b + 3]]);
        if v < lo { lo = v; }
        if v > hi { hi = v; }
        i += 1;
    }
    IndexMinMax { low: lo, high: hi }
}

#[inline]
pub fn index_minmax(data: &[u8], index_size: u32, count: usize) -> IndexMinMax {
    match index_size {
        1 => {
            let slice = &data[..count.min(data.len())];
            #[cfg(target_arch = "aarch64")]
            unsafe { index_minmax_u8_neon(slice) }
            #[cfg(not(target_arch = "aarch64"))]
            index_minmax_u8_scalar(slice)
        }
        2 => {
            #[cfg(target_arch = "aarch64")]
            unsafe { index_minmax_u16_neon(data, count) }
            #[cfg(not(target_arch = "aarch64"))]
            index_minmax_u16_scalar(data, count)
        }
        4 => {
            #[cfg(target_arch = "aarch64")]
            unsafe { index_minmax_u32_neon(data, count) }
            #[cfg(not(target_arch = "aarch64"))]
            index_minmax_u32_scalar(data, count)
        }
        _ => IndexMinMax { low: u32::MAX, high: 0 },
    }
}

#[inline]
fn is_font_magic_le(w: u32) -> bool {
    // Little-endian representations of big-endian tags:
    // 0x00010000 -> 0x00000100, "OTTO" -> 0x4F54544F, "true" -> 0x65757274, "ttcf" -> 0x66637474
    matches!(w, 0x0000_0100 | 0x4F54_544F | 0x6575_7274 | 0x6663_7474)
}

/// Scans `buf` at 4-byte stride for SFNT/TTC magic headers where `i + 12 <= buf.len()`.
/// Writes matching byte offsets into `out` and returns the number written.
#[allow(dead_code)]
pub fn find_font_magic_offsets_scalar(buf: &[u8], out: &mut [u32]) -> usize {
    if buf.len() < 12 || out.is_empty() {
        return 0;
    }
    let limit = buf.len() - 12;
    let mut n = 0usize;
    let mut i = 0usize;
    while i <= limit && n < out.len() {
        let w = u32::from_le_bytes([buf[i], buf[i + 1], buf[i + 2], buf[i + 3]]);
        if is_font_magic_le(w) {
            out[n] = i as u32;
            n += 1;
        }
        i += 4;
    }
    n
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn find_font_magic_offsets_neon(buf: &[u8], out: &mut [u32]) -> usize {
    if buf.len() < 12 || out.is_empty() {
        return 0;
    }
    let limit = buf.len() - 12;
    let m0 = vdupq_n_u32(0x0000_0100);
    let m1 = vdupq_n_u32(0x4F54_544F);
    let m2 = vdupq_n_u32(0x6575_7274);
    let m3 = vdupq_n_u32(0x6663_7474);

    let mut n = 0usize;
    let mut i = 0usize;
    while i + 16 <= buf.len() && i + 12 <= limit && n < out.len() {
        let mut tmp = [0u32; 4];
        core::ptr::copy_nonoverlapping(buf.as_ptr().add(i), tmp.as_mut_ptr().cast::<u8>(), 16);
        let v = vld1q_u32(tmp.as_ptr());
        let hit = vorrq_u32(
            vorrq_u32(vceqq_u32(v, m0), vceqq_u32(v, m1)),
            vorrq_u32(vceqq_u32(v, m2), vceqq_u32(v, m3)),
        );
        if vmaxvq_u32(hit) != 0 {
            for k in 0..4 {
                let off = i + k * 4;
                if off <= limit && is_font_magic_le(tmp[k]) && n < out.len() {
                    out[n] = off as u32;
                    n += 1;
                }
            }
        }
        i += 16;
    }
    while i <= limit && n < out.len() {
        let w = u32::from_le_bytes([buf[i], buf[i + 1], buf[i + 2], buf[i + 3]]);
        if is_font_magic_le(w) {
            out[n] = i as u32;
            n += 1;
        }
        i += 4;
    }
    n
}

#[inline]
pub fn find_font_magic_offsets(buf: &[u8], out: &mut [u32]) -> usize {
    #[cfg(target_arch = "aarch64")]
    unsafe { find_font_magic_offsets_neon(buf, out) }
    #[cfg(not(target_arch = "aarch64"))]
    find_font_magic_offsets_scalar(buf, out)
}

/// Validates a 12-byte SFNT offset table header. Returns table count (`4..=64`) or `0` if invalid.
pub fn validate_sfnt_header(head: &[u8; 12]) -> u16 {
    let tag = u32::from_be_bytes([head[0], head[1], head[2], head[3]]);
    if !matches!(tag, 0x0001_0000 | 0x4F54_544F | 0x7472_7565) {
        return 0;
    }
    let count = u16::from_be_bytes([head[4], head[5]]);
    if !(4..=64).contains(&count) {
        return 0;
    }
    let mut power = 1u32;
    while power * 2 <= count as u32 {
        power *= 2;
    }
    let search_range = u16::from_be_bytes([head[6], head[7]]) as u32;
    let range_shift = u16::from_be_bytes([head[10], head[11]]) as u32;
    if search_range != power * 16 || range_shift != (count as u32) * 16 - power * 16 {
        return 0;
    }
    count
}

/// Parses `count` 16-byte SFNT table records and returns the maximum extent and `head` table offset.
pub fn scan_sfnt_records(records: &[u8], count: u16) -> SfntScanResult {
    let n = count as usize;
    if records.len() < n * 16 {
        return SfntScanResult::default();
    }
    let mut extent = 0u64;
    let mut head_offset = 0u64;
    let mut has_head = false;
    for i in 0..n {
        let r = &records[i * 16..i * 16 + 16];
        let tag = u32::from_be_bytes([r[0], r[1], r[2], r[3]]);
        let offset = u32::from_be_bytes([r[8], r[9], r[10], r[11]]) as u64;
        let length = u32::from_be_bytes([r[12], r[13], r[14], r[15]]) as u64;
        let end = offset.saturating_add(length);
        if end > (256u64 << 20) {
            return SfntScanResult::default();
        }
        if end > extent {
            extent = end;
        }
        if tag == 0x6865_6164 && length >= 16 {
            head_offset = offset;
            has_head = true;
        }
    }
    SfntScanResult {
        extent,
        head_offset,
        has_head,
        valid: has_head,
        _pad: [0; 6],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hash_and_mix_match_expected() {
        let data = b"FrameFX_Alih_Test_12345";
        let h = hash_bytes(data, 0);
        assert_ne!(h, 0);
        assert_eq!(hash_bytes(b"", 42), 42);
        assert_eq!(alih_slot(7, 0x1234), 0x1234 ^ 7u64.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let m = alih_mix(1, 2);
        let expected = (1u64 ^ 2).wrapping_mul(0x0100_0000_01B3);
        assert_eq!(m, expected ^ (expected >> 29));
    }

    #[test]
    fn index_minmax_all_widths() {
        let u8s: [u8; 35] = core::array::from_fn(|i| ((i * 7 + 5) % 200) as u8);
        assert_eq!(index_minmax(&u8s, 1, u8s.len()), index_minmax_u8_scalar(&u8s));

        let mut u16_bytes = [0u8; 38];
        for i in 0..19 {
            let v = (1000 + i * 17) as u16;
            u16_bytes[i * 2..i * 2 + 2].copy_from_slice(&v.to_ne_bytes());
        }
        assert_eq!(index_minmax(&u16_bytes, 2, 19), index_minmax_u16_scalar(&u16_bytes, 19));

        let mut u32_bytes = [0u8; 44];
        for i in 0..11 {
            let v = (50_000 + i * 113) as u32;
            u32_bytes[i * 4..i * 4 + 4].copy_from_slice(&v.to_ne_bytes());
        }
        assert_eq!(index_minmax(&u32_bytes, 4, 11), index_minmax_u32_scalar(&u32_bytes, 11));
    }

    #[test]
    fn font_magic_scan_and_sfnt_validation() {
        let mut buf = [0u8; 128];
        buf[16..20].copy_from_slice(b"OTTO");
        buf[48..52].copy_from_slice(&[0, 1, 0, 0]);
        buf[84..88].copy_from_slice(b"ttcf");
        let mut out = [0u32; 8];
        let n = find_font_magic_offsets(&buf, &mut out);
        assert_eq!(n, 3);
        assert_eq!(&out[..3], &[16, 48, 84]);

        // Valid SFNT header with 4 tables (power=4, searchRange=64, rangeShift=0)
        let mut head = [0u8; 12];
        head[0..4].copy_from_slice(b"OTTO");
        head[4..6].copy_from_slice(&4u16.to_be_bytes());
        head[6..8].copy_from_slice(&64u16.to_be_bytes());
        head[10..12].copy_from_slice(&0u16.to_be_bytes());
        assert_eq!(validate_sfnt_header(&head), 4);

        let mut recs = [0u8; 64];
        recs[0..4].copy_from_slice(b"head");
        recs[8..12].copy_from_slice(&128u32.to_be_bytes());
        recs[12..16].copy_from_slice(&54u32.to_be_bytes());
        let res = scan_sfnt_records(&recs, 4);
        assert!(res.valid && res.has_head);
        assert_eq!(res.head_offset, 128);
        assert_eq!(res.extent, 182);
    }
}
