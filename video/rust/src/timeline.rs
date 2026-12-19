// SPDX-FileCopyrightText: IRedDragonICY
// SPDX-License-Identifier: LicenseRef-IRedDragonICY-NC-1.0

//! Frame presentation timeline for video interpolation.

pub const K_MAX_PRESENTS: usize = 6;
pub const K_MAX_GAP_NS: i64 = 100_000_000;
pub const K_MAX_DELAY_NS: i64 = 40_000_000;
pub const K_DELAY_FALL_NS: i64 = 100_000;
pub const K_MAX_WAIT_NS: i64 = 250_000_000;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Present {
    pub when: i64,
    pub phase: f32,
    pub real: bool,
    pub _pad: [u8; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Timeline {
    pub last: i64,
    pub delay: i64,
    pub has_last: bool,
    pub _pad: [u8; 7],
}

#[inline]
pub const fn clamp_wait_until(target_ns: i64, now_ns: i64, max_wait_ns: i64) -> i64 {
    let bound = if max_wait_ns < 0 { 0 } else { max_wait_ns };
    let upper = now_ns.saturating_add(bound);
    if target_ns < now_ns {
        now_ns
    } else if target_ns > upper {
        upper
    } else {
        target_ns
    }
}

#[inline]
fn clamp_smoothness(smoothness: f32) -> f32 {
    if smoothness.is_nan() || smoothness < 0.0 {
        0.0
    } else if smoothness > 1.0 {
        1.0
    } else {
        smoothness
    }
}

impl Timeline {
    pub const fn new() -> Self {
        Self { last: 0, delay: 0, has_last: false, _pad: [0; 7] }
    }

    #[inline]
    pub fn reset(&mut self) {
        self.has_last = false;
        self.last = 0;
        self.delay = 0;
    }

    #[inline]
    pub const fn delay(&self) -> i64 {
        self.delay
    }

    pub fn plan(
        &mut self,
        t: i64,
        now: i64,
        period_ns: i64,
        ready_ns: i64,
        smoothness: f32,
        out: &mut [Present; K_MAX_PRESENTS],
    ) -> usize {
        let gap = t.saturating_sub(self.last);
        let continuous = self.has_last && gap > 0 && gap <= K_MAX_GAP_NS;
        let prev_t = self.last;
        self.last = t;
        self.has_last = true;

        if !continuous || period_ns <= 0 {
            self.delay = 0;
        }

        let smooth = clamp_smoothness(smoothness);
        let mut count = 0usize;

        if continuous && period_ns > 0 && gap > period_ns.saturating_mul(5) / 4 {
            let lead = t.saturating_sub(now);
            let raw_need = gap
                .saturating_sub(period_ns)
                .saturating_add(ready_ns)
                .saturating_sub(lead);
            let need = raw_need.clamp(0, K_MAX_DELAY_NS);
            let decayed = self.delay.saturating_sub(K_DELAY_FALL_NS);
            self.delay = need.max(decayed);

            let cutoff = t.saturating_sub(period_ns / 3);
            let mut k: i64 = 1;
            while count < K_MAX_PRESENTS - 1 {
                let offset = match k.checked_mul(period_ns) {
                    Some(v) => v,
                    None => break,
                };
                let at = prev_t.saturating_add(offset);
                if at >= cutoff {
                    break;
                }
                let when = at.saturating_add(self.delay);
                if when.saturating_sub(ready_ns) >= now {
                    let phase = ((offset as f32) / (gap as f32)) * smooth;
                    out[count] = Present {
                        when,
                        phase: phase.clamp(0.0, 1.0),
                        real: false,
                        _pad: [0; 3],
                    };
                    count += 1;
                }
                k += 1;
            }
        }

        out[count] = Present {
            when: t.saturating_add(self.delay),
            phase: 1.0,
            real: true,
            _pad: [0; 3],
        };
        count + 1
    }
}
