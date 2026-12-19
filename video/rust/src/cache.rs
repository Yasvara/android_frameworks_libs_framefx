// SPDX-FileCopyrightText: IRedDragonICY
// SPDX-License-Identifier: LicenseRef-IRedDragonICY-NC-1.0

//! Fixed-capacity, zero-allocation LRU trackers for `sources_`, `outputs_`, and YCbCr conversions.

pub const K_MAX_SOURCES: usize = 40;
pub const K_MAX_OUTPUTS: usize = 12;
pub const K_MAX_YCBCR: usize = 4;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CacheOp {
    pub evicted_key: u64,
    pub slot: u16,
    pub hit: bool,
    pub evicted: bool,
    pub _pad: [u8; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LruEntry {
    pub key: u64,
    pub stamp: u64,
    pub occupied: bool,
    pub _pad: [u8; 7],
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct LruCache<const N: usize> {
    entries: [LruEntry; N],
    clock: u64,
    len: usize,
}

impl<const N: usize> Default for LruCache<N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const N: usize> LruCache<N> {
    pub const fn new() -> Self {
        Self {
            entries: [LruEntry { key: 0, stamp: 0, occupied: false, _pad: [0; 7] }; N],
            clock: 0,
            len: 0,
        }
    }

    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn clear(&mut self) {
        for e in &mut self.entries {
            *e = LruEntry { key: 0, stamp: 0, occupied: false, _pad: [0; 7] };
        }
        self.clock = 0;
        self.len = 0;
    }

    pub fn touch(&mut self, key: u64) -> CacheOp {
        self.clock = self.clock.wrapping_add(1);
        let stamp = self.clock;

        let mut free_idx: Option<usize> = None;
        let mut lru_idx: usize = 0;
        let mut lru_stamp: u64 = u64::MAX;

        for (i, e) in self.entries.iter_mut().enumerate() {
            if e.occupied {
                if e.key == key {
                    e.stamp = stamp;
                    return CacheOp {
                        evicted_key: 0,
                        slot: i as u16,
                        hit: true,
                        evicted: false,
                        _pad: [0; 4],
                    };
                }
                if e.stamp < lru_stamp {
                    lru_stamp = e.stamp;
                    lru_idx = i;
                }
            } else if free_idx.is_none() {
                free_idx = Some(i);
            }
        }

        if let Some(idx) = free_idx {
            self.entries[idx] = LruEntry { key, stamp, occupied: true, _pad: [0; 7] };
            self.len += 1;
            return CacheOp {
                evicted_key: 0,
                slot: idx as u16,
                hit: false,
                evicted: false,
                _pad: [0; 4],
            };
        }

        let evicted_key = self.entries[lru_idx].key;
        self.entries[lru_idx] = LruEntry { key, stamp, occupied: true, _pad: [0; 7] };
        CacheOp {
            evicted_key,
            slot: lru_idx as u16,
            hit: false,
            evicted: true,
            _pad: [0; 4],
        }
    }

    pub fn remove(&mut self, key: u64) -> bool {
        for e in &mut self.entries {
            if e.occupied && e.key == key {
                *e = LruEntry { key: 0, stamp: 0, occupied: false, _pad: [0; 7] };
                self.len -= 1;
                return true;
            }
        }
        false
    }
}
