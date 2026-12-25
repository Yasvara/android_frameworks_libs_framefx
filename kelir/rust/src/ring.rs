// SPDX-FileCopyrightText: IRedDragonICY
// SPDX-License-Identifier: LicenseRef-IRedDragonICY-NC-1.0

//! In-flight LUT/UBO ring-buffer slot selection policy (`kelir/vulkan.cpp`).

pub const K_LUTS: usize = 3;
pub const K_UBOS: usize = 4;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LutSlotQuery {
    pub filled: bool,
    pub matches_plan: bool,
    pub _pad: [u8; 6],
    pub last_use: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LutSlotChoice {
    pub slot: i32,
    pub needs_upload: bool,
    pub _pad: [u8; 3],
}

#[inline]
pub fn is_retired(last_use: u64, completed: u64) -> bool {
    last_use <= completed
}

/// Selects a LUT slot for the active plan:
/// 1. Reuse any filled slot whose cached LUT + primaries match the plan.
/// 2. If the plan has no colour-band LUT and `current >= 0`, reuse `current`.
/// 3. Otherwise pick the first retired slot != `current` and flag `needs_upload = true`.
/// 4. Returns `slot = -1` if every non-current slot is still in flight.
pub fn select_lut_slot(
    slots: &[LutSlotQuery; K_LUTS],
    completed: u64,
    plan_has_luts: bool,
    current: i32,
) -> LutSlotChoice {
    for (i, s) in slots.iter().enumerate() {
        if s.filled && s.matches_plan {
            return LutSlotChoice {
                slot: i as i32,
                needs_upload: false,
                _pad: [0; 3],
            };
        }
    }
    if !plan_has_luts && current >= 0 {
        return LutSlotChoice {
            slot: current,
            needs_upload: false,
            _pad: [0; 3],
        };
    }
    for (i, s) in slots.iter().enumerate() {
        if (i as i32) == current || !is_retired(s.last_use, completed) {
            continue;
        }
        return LutSlotChoice {
            slot: i as i32,
            needs_upload: true,
            _pad: [0; 3],
        };
    }
    LutSlotChoice {
        slot: -1,
        needs_upload: false,
        _pad: [0; 3],
    }
}

/// Picks a retired UBO slot distinct from `current_ubo`, or `-1` when all others are in flight.
pub fn select_retired_ubo(last_uses: &[u64; K_UBOS], completed: u64, current_ubo: i32) -> i32 {
    for (i, &lu) in last_uses.iter().enumerate() {
        if (i as i32) != current_ubo && is_retired(lu, completed) {
            return i as i32;
        }
    }
    -1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lut_cache_hit_and_retired_fallback() {
        let mut slots = [LutSlotQuery::default(); K_LUTS];
        slots[0] = LutSlotQuery { filled: true, matches_plan: false, _pad: [0; 6], last_use: 10 };
        slots[1] = LutSlotQuery { filled: true, matches_plan: true, _pad: [0; 6], last_use: 10 };
        slots[2] = LutSlotQuery { filled: false, matches_plan: false, _pad: [0; 6], last_use: 0 };

        let hit = select_lut_slot(&slots, 5, true, 0);
        assert_eq!(hit.slot, 1);
        assert!(!hit.needs_upload);

        slots[1].matches_plan = false;
        let upload = select_lut_slot(&slots, 5, true, 0);
        assert_eq!(upload.slot, 2);
        assert!(upload.needs_upload);

        slots[2].last_use = 9;
        let busy = select_lut_slot(&slots, 5, true, 0);
        assert_eq!(busy.slot, -1);

        let reuse_identity = select_lut_slot(&slots, 5, false, 0);
        assert_eq!(reuse_identity.slot, 0);
        assert!(!reuse_identity.needs_upload);
    }

    #[test]
    fn ubo_slot_selection() {
        let uses = [10, 10, 4, 10];
        assert_eq!(select_retired_ubo(&uses, 5, 0), 2);
        assert_eq!(select_retired_ubo(&uses, 5, 2), -1);
    }
}
