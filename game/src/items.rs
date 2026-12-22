//! Things you can carry: the hoe, seed pouches, and what you harvest. What you
//! carry is an `Inventory` of 36 slots: nine hotbar slots (`0..9`) along the
//! bottom of the screen (the selected one is in your hand) and 27 satchel
//! slots (`9..36`, three rows of nine) behind it.
//!
//! Things not carried lie about the world as `WorldItem`s: on the old table in
//! the yard to begin with, and wherever you put things down after.

use std::f32::consts::{FRAC_PI_2, PI};

use bevy::{light::NotShadowCaster, prelude::*};

use crate::catalog::removed;
use crate::crops::Crop;
use crate::farm::srgb;
use crate::terrain;
use crate::voxel_mesh::MiniVoxelBuilder;

// ---------------------------------------------------------------------------
// Items and stacks
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum Item {
    Hoe,
    Shovel,
    Pickaxe,
    Dirt,
    WaterBucket,
    Seeds(Crop),
    Produce(Crop),
    /// An old blade, found lying in the woods.
    Sword,
}

impl Item {
    pub const ALL: [Item; 20] = [
        Item::Hoe,
        Item::Shovel,
        Item::Pickaxe,
        Item::Dirt,
        Item::WaterBucket,
        Item::Seeds(Crop::Radish),
        Item::Seeds(Crop::Sunflower),
        Item::Seeds(Crop::Lavender),
        Item::Seeds(Crop::Poppy),
        Item::Seeds(Crop::Strawberry),
        Item::Seeds(Crop::Bluebell),
        Item::Seeds(Crop::Pumpkin),
        Item::Produce(Crop::Radish),
        Item::Produce(Crop::Sunflower),
        Item::Produce(Crop::Lavender),
        Item::Produce(Crop::Poppy),
        Item::Produce(Crop::Strawberry),
        Item::Produce(Crop::Bluebell),
        Item::Produce(Crop::Pumpkin),
        Item::Sword,
    ];

    pub fn index(self) -> usize {
        match self {
            Item::Hoe => 0,
            Item::Shovel => 1,
            Item::Pickaxe => 2,
            Item::Dirt => 3,
            Item::WaterBucket => 4,
            Item::Seeds(c) => 5 + c.index(),
            Item::Produce(c) => 5 + Crop::COUNT + c.index(),
            Item::Sword => 5 + 2 * Crop::COUNT,
        }
    }

    /// Its name in the catalogue; a crop's seeds and produce come and go with the crop.
    pub fn asset_id(self) -> &'static str {
        match self {
            Item::Hoe => "hoe",
            Item::Shovel => "shovel",
            Item::Pickaxe => "pickaxe",
            Item::Dirt => "loose_dirt",
            Item::WaterBucket => "water_bucket",
            Item::Seeds(c) | Item::Produce(c) => c.asset_id(),
            Item::Sword => "old_sword",
        }
    }

    /// Taken out of the game?
    pub fn removed(self) -> bool {
        removed(self.asset_id())
    }

    pub fn name(self) -> &'static str {
        match self {
            Item::Hoe => "Hoe",
            Item::Shovel => "Shovel",
            Item::Pickaxe => "Pickaxe",
            Item::Dirt => "Loose Dirt",
            Item::WaterBucket => "Water Bucket",
            Item::Seeds(Crop::Radish) => "Radish Seeds",
            Item::Seeds(Crop::Sunflower) => "Sunflower Seeds",
            Item::Seeds(Crop::Lavender) => "Lavender Seeds",
            Item::Seeds(Crop::Poppy) => "Poppy Seeds",
            Item::Seeds(Crop::Strawberry) => "Strawberry Seeds",
            Item::Seeds(Crop::Bluebell) => "Bluebell Seeds",
            Item::Seeds(Crop::Pumpkin) => "Pumpkin Seeds",
            Item::Produce(Crop::Radish) => "Radish",
            Item::Produce(Crop::Sunflower) => "Sunflower",
            Item::Produce(Crop::Lavender) => "Lavender",
            Item::Produce(Crop::Poppy) => "Poppy",
            Item::Produce(Crop::Strawberry) => "Strawberry",
            Item::Produce(Crop::Bluebell) => "Bluebell",
            Item::Produce(Crop::Pumpkin) => "Pumpkin",
            Item::Sword => "Old Sword",
        }
    }

    pub fn max_stack(self) -> u32 {
        match self {
            Item::Hoe | Item::Shovel | Item::Pickaxe | Item::WaterBucket | Item::Sword => 1,
            _ => 64,
        }
    }

    pub fn category_name(self) -> &'static str {
        match self {
            Item::Hoe | Item::Shovel | Item::Pickaxe | Item::WaterBucket => "Tool",
            Item::Sword => "Relic",
            Item::Dirt => "Material",
            Item::Seeds(_) => "Seeds",
            Item::Produce(_) => "Produce",
        }
    }

    pub fn description(self) -> &'static str {
        match self {
            Item::Hoe => "Left-click to till earth; right-click to drop loose dirt.",
            Item::Shovel => "Left-click to dig earth & gather dirt; right-click to drop loose dirt.",
            Item::Pickaxe => "Left-click to mine stone, masonry, and hard materials.",
            Item::Dirt => "Loose excavated earth. Click to pour and sculpt terrain.",
            Item::WaterBucket => "Brimming with river water. Click to pour flowing water.",
            Item::Seeds(_) => "Plant in tilled or fertile soil to grow a crop.",
            Item::Produce(_) => "Freshly harvested from the farm. Sell it in the deposit box by the porch steps.",
            Item::Sword => "Found in the moss deep in the woods. Old, but the edge still holds.",
        }
    }

    /// Deterministic ordering for sorting: Tools -> Materials -> Seeds -> Produce.
    pub fn sort_key(self) -> (u8, usize) {
        let group = match self {
            Item::Hoe | Item::Shovel | Item::Pickaxe | Item::WaterBucket | Item::Sword => 0,
            Item::Dirt => 1,
            Item::Seeds(_) => 2,
            Item::Produce(_) => 3,
        };
        (group, self.index())
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Stack {
    pub item: Item,
    pub count: u32,
}

impl Stack {
    pub fn new(item: Item, count: u32) -> Self {
        Stack { item, count }
    }
}

pub const HOTBAR: usize = 9;
pub const BACKPACK_ROWS: usize = 3;
pub const BACKPACK: usize = HOTBAR * BACKPACK_ROWS;
pub const TOTAL_SLOTS: usize = HOTBAR + BACKPACK;

/// What you carry: nine hotbar slots (`0..HOTBAR`) along the bottom of the
/// screen, plus 27 satchel slots (`HOTBAR..TOTAL_SLOTS`).
#[derive(Resource)]
pub struct Inventory {
    pub slots: [Option<Stack>; TOTAL_SLOTS],
    /// the hotbar slot in your hand (`0..HOTBAR`)
    pub selected: usize,
}

impl Default for Inventory {
    fn default() -> Self {
        Inventory { slots: [None; TOTAL_SLOTS], selected: 0 }
    }
}

impl Inventory {
    /// What's in your hand.
    pub fn held(&self) -> Option<Stack> {
        self.slots[self.selected]
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub fn count(&self, item: Item) -> u32 {
        self.slots.iter().flatten().filter(|s| s.item == item).map(|s| s.count).sum()
    }

    /// How many slots currently hold something.
    pub fn used_slots(&self) -> usize {
        self.slots.iter().filter(|s| s.is_some()).count()
    }

    /// Pick up `n` of an item: onto stacks of it first, then into empty
    /// slots (hotbar first, then satchel). Returns how many didn't fit.
    pub fn add(&mut self, item: Item, n: u32) -> u32 {
        if item.removed() {
            return 0; // no such thing any more: it just goes
        }
        self.add_to_range(item, n, 0..TOTAL_SLOTS)
    }

    fn add_to_range(&mut self, item: Item, mut n: u32, range: std::ops::Range<usize>) -> u32 {
        let max = item.max_stack();
        for s in self.slots[range.clone()].iter_mut().flatten() {
            if s.item == item && n > 0 {
                let k = (max - s.count.min(max)).min(n);
                s.count += k;
                n -= k;
            }
        }
        for s in self.slots[range].iter_mut() {
            if n == 0 {
                break;
            }
            if s.is_none() {
                let k = n.min(max);
                *s = Some(Stack::new(item, k));
                n -= k;
            }
        }
        n
    }

    /// Take up to `n` from a specific slot.
    pub fn take_from(&mut self, slot: usize, n: u32) -> Option<Stack> {
        let s = self.slots.get_mut(slot)?;
        let st = s.as_mut()?;
        let k = n.min(st.count);
        if k == 0 {
            return None;
        }
        let out = Stack::new(st.item, k);
        st.count -= k;
        if st.count == 0 {
            *s = None;
        }
        Some(out)
    }

    /// Take up to `n` from the stack in your hand.
    pub fn take_held(&mut self, n: u32) -> Option<Stack> {
        self.take_from(self.selected, n)
    }

    /// If `slot` is now empty, pull a matching stack from the satchel to refill it.
    pub fn refill_slot(&mut self, slot: usize, item: Item) -> bool {
        if slot >= HOTBAR || self.slots[slot].is_some() {
            return false;
        }
        if let Some(src) = (HOTBAR..TOTAL_SLOTS).find(|&i| self.slots[i].is_some_and(|s| s.item == item)) {
            self.slots[slot] = self.slots[src].take();
            return true;
        }
        false
    }

    /// Swap two slots.
    pub fn swap(&mut self, a: usize, b: usize) {
        if a < TOTAL_SLOTS && b < TOTAL_SLOTS && a != b {
            self.slots.swap(a, b);
        }
    }

    /// Shift-click transfer between hotbar and satchel.
    pub fn quick_move(&mut self, slot: usize) {
        let Some(stack) = self.slots.get(slot).copied().flatten() else {
            return;
        };
        let target = if slot < HOTBAR { HOTBAR..TOTAL_SLOTS } else { 0..HOTBAR };
        let left = self.add_to_range(stack.item, stack.count, target);
        self.slots[slot] = if left > 0 { Some(Stack::new(stack.item, left)) } else { None };
    }

    /// Left-click a slot with a carried cursor stack: pick up, place, merge, or swap.
    pub fn left_click_slot(&mut self, slot: usize, cursor: &mut Option<Stack>) {
        let Some(cell) = self.slots.get_mut(slot) else {
            return;
        };
        match (*cursor, *cell) {
            (None, Some(st)) => {
                *cursor = Some(st);
                *cell = None;
            }
            (Some(c), None) => {
                *cell = Some(c);
                *cursor = None;
            }
            (Some(mut c), Some(mut st)) if c.item == st.item && st.count < st.item.max_stack() => {
                let space = st.item.max_stack() - st.count;
                let moved = c.count.min(space);
                st.count += moved;
                c.count -= moved;
                *cell = Some(st);
                *cursor = if c.count > 0 { Some(c) } else { None };
            }
            (Some(c), Some(st)) => {
                *cell = Some(c);
                *cursor = Some(st);
            }
            (None, None) => {}
        }
    }

    /// Right-click a slot with a carried cursor stack: split half (if cursor empty)
    /// or place 1 item (if cursor holds a compatible stack).
    pub fn right_click_slot(&mut self, slot: usize, cursor: &mut Option<Stack>) {
        let Some(cell) = self.slots.get_mut(slot) else {
            return;
        };
        match (*cursor, *cell) {
            (None, Some(mut st)) => {
                let take = st.count.div_ceil(2);
                st.count -= take;
                *cursor = Some(Stack::new(st.item, take));
                *cell = if st.count > 0 { Some(st) } else { None };
            }
            (Some(mut c), None) => {
                *cell = Some(Stack::new(c.item, 1));
                c.count -= 1;
                *cursor = if c.count > 0 { Some(c) } else { None };
            }
            (Some(mut c), Some(mut st)) if c.item == st.item && st.count < st.item.max_stack() => {
                st.count += 1;
                c.count -= 1;
                *cell = Some(st);
                *cursor = if c.count > 0 { Some(c) } else { None };
            }
            (Some(c), Some(st)) => {
                *cell = Some(c);
                *cursor = Some(st);
            }
            (None, None) => {}
        }
    }

    /// Top up partial hotbar stacks from matching stacks in the satchel.
    pub fn restock_hotbar(&mut self) {
        for h in 0..HOTBAR {
            let Some(mut target) = self.slots[h] else { continue };
            let max = target.item.max_stack();
            if target.count >= max {
                continue;
            }
            for b in HOTBAR..TOTAL_SLOTS {
                if target.count >= max {
                    break;
                }
                if let Some(mut src) = self.slots[b]
                    && src.item == target.item
                {
                    let moved = (max - target.count).min(src.count);
                    target.count += moved;
                    src.count -= moved;
                    self.slots[b] = if src.count > 0 { Some(src) } else { None };
                }
            }
            self.slots[h] = Some(target);
        }
    }

    /// Merge partial stacks in the satchel and sort them cleanly by category.
    pub fn sort_backpack(&mut self) {
        let mut counts: std::collections::BTreeMap<(u8, usize), (Item, u32)> = std::collections::BTreeMap::new();
        for s in self.slots[HOTBAR..TOTAL_SLOTS].iter_mut() {
            if let Some(st) = s.take() {
                counts
                    .entry(st.item.sort_key())
                    .and_modify(|e| e.1 += st.count)
                    .or_insert((st.item, st.count));
            }
        }
        let mut idx = HOTBAR;
        for (_, (item, mut total)) in counts {
            let max = item.max_stack();
            while total > 0 && idx < TOTAL_SLOTS {
                let k = total.min(max);
                self.slots[idx] = Some(Stack::new(item, k));
                total -= k;
                idx += 1;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// What items look like (micro-voxel props!)
// ---------------------------------------------------------------------------

/// A micro-voxel hoe, grip at origin, handle up +y, iron blade hanging in -z.
fn hoe_mesh() -> Mesh {
    let mut b = MiniVoxelBuilder::new(0.032);
    let ash = srgb(0.62, 0.48, 0.32);
    let grip = srgb(0.42, 0.31, 0.20);
    let iron = srgb(0.28, 0.27, 0.26);
    let rust = srgb(0.48, 0.25, 0.13);
    let edge = srgb(0.70, 0.70, 0.68);
    for y in 0..38 {
        let c = if (2..10).contains(&y) { grip } else { ash };
        b.set(IVec3::new(0, y, 0), c);
    }
    // Ferrule & neck
    b.fill_box(IVec3::new(0, 35, 0), IVec3::new(0, 37, 0), iron);
    b.fill_box(IVec3::new(0, 37, -3), IVec3::new(0, 37, -1), iron);
    // Blade + bright sharpened bottom edge
    b.fill_box(IVec3::new(-2, 34, -4), IVec3::new(2, 37, -4), rust);
    b.fill_box(IVec3::new(-2, 33, -4), IVec3::new(2, 33, -4), edge);
    b.build()
}

/// A micro-voxel garden spade/shovel: D-handle at origin, shaft up +y,
/// cupped iron spade blade at the top with its scoop facing -z.
fn shovel_mesh() -> Mesh {
    let mut b = MiniVoxelBuilder::new(0.028);
    let ash = srgb(0.62, 0.48, 0.32);
    let grip = srgb(0.40, 0.29, 0.18);
    let iron = srgb(0.30, 0.31, 0.33);
    let steel = srgb(0.50, 0.52, 0.55);
    let rust = srgb(0.46, 0.27, 0.16);
    let edge = srgb(0.76, 0.77, 0.78);
    // D-handle grip at the base
    b.fill_box(IVec3::new(-2, 0, 0), IVec3::new(2, 0, 0), grip);
    b.fill_box(IVec3::new(-2, 1, 0), IVec3::new(-2, 2, 0), ash);
    b.fill_box(IVec3::new(2, 1, 0), IVec3::new(2, 2, 0), ash);
    b.fill_box(IVec3::new(-1, 3, 0), IVec3::new(1, 3, 0), ash);
    // Ash shaft
    for y in 4..=22 {
        let c = if (13..=17).contains(&y) { grip } else { ash };
        b.set(IVec3::new(0, y, 0), c);
    }
    // Iron ferrule socket & foot-tread shoulder
    b.fill_box(IVec3::new(0, 22, 0), IVec3::new(0, 25, 0), iron);
    b.fill_box(IVec3::new(-2, 26, -1), IVec3::new(2, 26, 0), iron);
    // Cupped spade blade with weathered shoulder & bright cutting edge
    b.fill_box(IVec3::new(-2, 27, 0), IVec3::new(2, 30, 0), steel);
    b.fill_box(IVec3::new(-1, 27, 0), IVec3::new(1, 27, 0), rust);
    b.fill_box(IVec3::new(-2, 27, -1), IVec3::new(-2, 29, -1), iron);
    b.fill_box(IVec3::new(2, 27, -1), IVec3::new(2, 29, -1), iron);
    b.fill_box(IVec3::new(-1, 31, 0), IVec3::new(1, 31, 0), steel);
    b.fill_box(IVec3::new(-1, 32, 0), IVec3::new(1, 32, 0), edge);
    b.set(IVec3::new(0, 33, 0), edge);
    b.build()
}

/// A micro-voxel miner's pickaxe: hickory haft up +y, curved forged-iron head
/// arching symmetrically along -z and +z.
fn pickaxe_mesh() -> Mesh {
    let mut b = MiniVoxelBuilder::new(0.030);
    let ash = srgb(0.60, 0.45, 0.30);
    let grip = srgb(0.38, 0.27, 0.17);
    let iron = srgb(0.28, 0.29, 0.32);
    let steel = srgb(0.48, 0.50, 0.54);
    let rust = srgb(0.44, 0.26, 0.15);
    let edge = srgb(0.78, 0.80, 0.82);
    // Wooden haft
    for y in 0..=28 {
        let c = if (2..=8).contains(&y) { grip } else { ash };
        b.set(IVec3::new(0, y, 0), c);
    }
    // Forged iron eye
    b.fill_box(IVec3::new(0, 25, -1), IVec3::new(0, 27, 1), iron);
    // Curved pick arms (-z front point, +z back point)
    for sign in [-1, 1] {
        for d in 2..=3 {
            b.fill_box(IVec3::new(0, 26, sign * d), IVec3::new(0, 27, sign * d), iron);
        }
        b.set(IVec3::new(0, 25, sign * 4), iron);
        b.set(IVec3::new(0, 26, sign * 4), rust);
        b.fill_box(IVec3::new(0, 25, sign * 5), IVec3::new(0, 26, sign * 5), steel);
        b.fill_box(IVec3::new(0, 24, sign * 6), IVec3::new(0, 25, sign * 6), steel);
        b.fill_box(IVec3::new(0, 23, sign * 7), IVec3::new(0, 24, sign * 7), edge);
        b.set(IVec3::new(0, 23, sign * 8), edge);
    }
    b.build()
}

/// A lumpy micro-voxel clod of rich loose earth.
fn dirt_mesh() -> Mesh {
    let mut b = MiniVoxelBuilder::new(0.028);
    let a = srgb(0.39, 0.26, 0.14);
    let d = srgb(0.30, 0.20, 0.11);
    let p = srgb(0.47, 0.34, 0.20);
    for y in 0i32..5 {
        for z in -2i32..=2 {
            for x in -2i32..=2 {
                let dist = (x * x + (y - 2) * (y - 2) + z * z) as f32;
                if dist <= 5.2 {
                    let c = match (x + y * 3 + z * 7).rem_euclid(3) {
                        0 => a,
                        1 => d,
                        _ => p,
                    };
                    b.set(IVec3::new(x, y, z), c);
                }
            }
        }
    }
    b.build()
}

/// A weathered galvanized iron water bucket brimming with blue-green water.
fn bucket_mesh() -> Mesh {
    let mut b = MiniVoxelBuilder::new(0.032);
    let iron = srgb(0.56, 0.58, 0.60);
    let dark = srgb(0.34, 0.36, 0.38);
    let water = srgb(0.16, 0.44, 0.58);
    for y in 0i32..7 {
        let r: i32 = if y >= 4 { 3 } else { 2 };
        for z in -r..=r {
            for x in -r..=r {
                let edge = x.abs() == r || z.abs() == r;
                if y == 0 || edge {
                    let c = if y == 2 || y == 5 { dark } else { iron };
                    b.set(IVec3::new(x, y, z), c);
                } else if y == 5 {
                    b.set(IVec3::new(x, y, z), water);
                }
            }
        }
    }
    // Wire handle arch
    for y in 7..10 {
        b.set(IVec3::new(-3, y, 0), dark);
        b.set(IVec3::new(3, y, 0), dark);
    }
    b.fill_box(IVec3::new(-2, 10, 0), IVec3::new(2, 10, 0), dark);
    b.build()
}

/// A micro-voxel burlap drawstring seed pouch with a coloured cloth tag.
fn pouch_mesh(crop: Crop) -> Mesh {
    let mut b = MiniVoxelBuilder::new(0.025);
    let burlap = srgb(0.72, 0.60, 0.42);
    let dark = srgb(0.58, 0.47, 0.32);
    let string = srgb(0.86, 0.80, 0.66);
    b.fill_box(IVec3::new(-2, 0, -2), IVec3::new(2, 4, 2), burlap);
    b.fill_box(IVec3::new(-1, 5, -1), IVec3::new(1, 5, 1), string);
    b.fill_box(IVec3::new(-2, 6, -1), IVec3::new(2, 6, 1), dark);
    let (tag, dot) = match crop {
        Crop::Radish => (srgb(0.82, 0.14, 0.24), srgb(0.30, 0.60, 0.18)),
        Crop::Sunflower => (srgb(0.98, 0.78, 0.10), srgb(0.36, 0.20, 0.08)),
        Crop::Lavender => (srgb(0.62, 0.34, 0.96), srgb(0.86, 0.70, 1.00)),
        Crop::Poppy => (srgb(0.96, 0.16, 0.18), srgb(0.12, 0.10, 0.12)),
        Crop::Strawberry => (srgb(0.94, 0.14, 0.26), srgb(0.98, 0.96, 0.88)),
        Crop::Bluebell => (srgb(0.24, 0.48, 0.98), srgb(0.62, 0.82, 1.00)),
        Crop::Pumpkin => (srgb(0.96, 0.46, 0.08), srgb(0.24, 0.50, 0.14)),
    };
    b.fill_box(IVec3::new(-1, 1, 2), IVec3::new(1, 3, 2), tag);
    b.set(IVec3::new(0, 2, 3), dot);
    b.build()
}

/// A pulled micro-voxel radish: white tail, bright crimson root, green leafy tuft.
fn radish_mesh() -> Mesh {
    let mut b = MiniVoxelBuilder::new(0.022);
    let red = srgb(0.84, 0.12, 0.26);
    let tip = srgb(0.92, 0.88, 0.84);
    let g0 = srgb(0.20, 0.44, 0.12);
    let g1 = srgb(0.40, 0.68, 0.20);
    b.fill_box(IVec3::new(0, 0, 0), IVec3::new(0, 1, 0), tip);
    b.fill_box(IVec3::new(-1, 2, -1), IVec3::new(1, 4, 1), red);
    b.set(IVec3::new(0, 5, 0), g0);
    for (dx, dz) in [(-1, 0), (1, 0), (0, -1), (0, 1)] {
        b.set(IVec3::new(dx, 6, dz), g0);
        b.set(IVec3::new(dx * 2, 7, dz * 2), g1);
    }
    b.build()
}

/// A cut micro-voxel sunflower head, face up (+y), on a green stem stub.
fn sunflower_head_mesh() -> Mesh {
    let mut b = MiniVoxelBuilder::new(0.028);
    let stem = srgb(0.46, 0.66, 0.22);
    let calyx = srgb(0.52, 0.72, 0.26);
    for z in -5..=5 {
        for x in -5..=5 {
            if let Some(c) = crate::crops::sunflower_face(x, z) {
                b.set(IVec3::new(x, 1, z), c);
                if x * x + z * z <= 5 {
                    b.set(IVec3::new(x, 0, z), calyx);
                }
            }
        }
    }
    b.fill_box(IVec3::new(0, -1, 0), IVec3::new(0, -1, 3), stem);
    b.build()
}

/// A tied micro-voxel bundle of fragrant violet lavender sprigs.
fn lavender_produce_mesh() -> Mesh {
    let mut b = MiniVoxelBuilder::new(0.024);
    let stem = srgb(0.32, 0.56, 0.34);
    let ribbon = srgb(0.92, 0.78, 0.48);
    let p0 = srgb(0.46, 0.20, 0.86);
    let p1 = srgb(0.68, 0.38, 0.98);
    let p2 = srgb(0.84, 0.62, 1.00);
    for &(dx, dz) in &[(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)] {
        for y in 0..=4 {
            b.set(IVec3::new(dx, y, dz), if y == 2 { ribbon } else { stem });
        }
        for y in 5..=9 {
            let c = if y == 9 { p2 } else if (y + dx + dz) % 2 == 0 { p1 } else { p0 };
            b.set(IVec3::new(dx, y, dz), c);
        }
    }
    b.build()
}

/// A cut scarlet poppy blossom on a slender green stem.
fn poppy_produce_mesh() -> Mesh {
    let mut b = MiniVoxelBuilder::new(0.024);
    let stem = srgb(0.42, 0.56, 0.16);
    let red = srgb(0.96, 0.14, 0.18);
    let red_hi = srgb(1.00, 0.32, 0.24);
    let core = srgb(0.10, 0.08, 0.10);
    b.fill_box(IVec3::new(0, 0, 0), IVec3::new(0, 5, 0), stem);
    b.set(IVec3::new(0, 6, 0), core);
    for dz in -2..=2 {
        for dx in -2..=2 {
            let d2 = dx * dx + dz * dz;
            if d2 >= 1 && d2 <= 5 {
                b.set(IVec3::new(dx, 6, dz), red);
                if d2 >= 2 {
                    b.set(IVec3::new(dx, 7, dz), red_hi);
                }
            }
        }
    }
    b.build()
}

/// A plump ruby-red wild strawberry with tiny golden seeds and green calyx.
fn strawberry_produce_mesh() -> Mesh {
    let mut b = MiniVoxelBuilder::new(0.022);
    let red = srgb(0.94, 0.12, 0.22);
    let seed = srgb(0.98, 0.84, 0.36);
    let leaf = srgb(0.46, 0.64, 0.20);
    b.set(IVec3::new(0, 0, 0), red);
    b.fill_box(IVec3::new(-1, 1, -1), IVec3::new(1, 3, 1), red);
    for (x, y, z) in [(1, 2, 0), (-1, 2, 0), (0, 2, 1), (0, 3, -1)] {
        b.set(IVec3::new(x, y, z), seed);
    }
    b.fill_box(IVec3::new(-1, 4, -1), IVec3::new(1, 4, 1), leaf);
    b.set(IVec3::new(0, 5, 0), leaf);
    b.build()
}

/// A sprig of nodding cobalt-blue woodland bluebells.
fn bluebell_produce_mesh() -> Mesh {
    let mut b = MiniVoxelBuilder::new(0.024);
    let stem = srgb(0.20, 0.54, 0.20);
    let b0 = srgb(0.18, 0.34, 0.90);
    let b1 = srgb(0.32, 0.58, 1.00);
    b.fill_box(IVec3::new(0, 0, 0), IVec3::new(0, 6, 0), stem);
    b.set(IVec3::new(1, 7, 0), stem);
    b.set(IVec3::new(2, 7, 0), stem);
    for &(bx, by, bz) in &[(1, 5, 0), (2, 6, 0), (1, 6, 1), (2, 5, -1)] {
        b.set(IVec3::new(bx, by, bz), b0);
        b.set(IVec3::new(bx, by - 1, bz), b1);
    }
    b.build()
}

/// A compact heirloom micro-voxel pumpkin.
fn pumpkin_produce_mesh() -> Mesh {
    let mut b = MiniVoxelBuilder::new(0.030);
    let o0 = srgb(0.96, 0.44, 0.08);
    let o1 = srgb(1.00, 0.62, 0.14);
    let stem = srgb(0.28, 0.44, 0.14);
    for y in 0..=4 {
        for z in -3..=3 {
            for x in -3..=3 {
                if x * x + z * z <= 10 {
                    b.set(IVec3::new(x, y, z), if (x + z) % 2 == 0 { o0 } else { o1 });
                }
            }
        }
    }
    b.fill_box(IVec3::new(0, 5, 0), IVec3::new(0, 6, 0), stem);
    b.set(IVec3::new(1, 6, 0), stem);
    b.build()
}

/// Meshes for every item, and the matte voxel material they share.
#[derive(Resource)]
pub struct ItemLooks {
    pub meshes: Vec<Handle<Mesh>>,
    pub material: Handle<StandardMaterial>,
}

impl ItemLooks {
    pub fn mesh(&self, item: Item) -> Handle<Mesh> {
        self.meshes[item.index()].clone()
    }
}

/// How an item lies when put down on a surface, from the point it rests on,
/// and the capsule you can click it by (in the same frame).
pub fn rest_pose(item: Item, yaw: f32) -> (Transform, Vec3, Vec3, f32) {
    let turn = Quat::from_rotation_y(yaw);
    match item {
        // stuck blade-first in the ground, leaning a little
        Item::Hoe => {
            let r = turn * Quat::from_rotation_z(0.12) * Quat::from_rotation_x(PI);
            let t = Transform::from_translation(Vec3::Y * 1.25).with_rotation(r);
            (t, Vec3::Y * 0.1, Vec3::Y * 1.2, 0.1)
        }
        // lying flat with the cupped spade facing up, shaft along yaw +Z
        Item::Shovel => {
            let r = turn * Quat::from_rotation_x(FRAC_PI_2);
            let t = Transform::from_translation(Vec3::Y * 0.028).with_rotation(r);
            let along = turn * Vec3::Z;
            (t, along * 0.05 + Vec3::Y * 0.04, along * 0.92 + Vec3::Y * 0.04, 0.11)
        }
        // lying flat on its side, haft along yaw +X and arched head across Z
        Item::Pickaxe => {
            let r = turn * Quat::from_rotation_z(-FRAC_PI_2);
            let t = Transform::from_translation(Vec3::Y * 0.030).with_rotation(r);
            let along = turn * Vec3::X;
            (t, along * 0.06 + Vec3::Y * 0.04, along * 0.84 + Vec3::Y * 0.04, 0.14)
        }
        Item::Dirt => (Transform::from_rotation(turn), Vec3::Y * 0.05, Vec3::Y * 0.10, 0.09),
        Item::WaterBucket => (Transform::from_rotation(turn), Vec3::Y * 0.08, Vec3::Y * 0.24, 0.14),
        Item::Seeds(_) => (Transform::from_rotation(turn), Vec3::Y * 0.07, Vec3::Y * 0.12, 0.09),
        // on its side
        Item::Produce(Crop::Radish) => {
            let t = Transform::from_translation(Vec3::Y * 0.035).with_rotation(turn * Quat::from_rotation_z(FRAC_PI_2));
            (t, Vec3::new(-0.05, 0.04, 0.0), Vec3::new(0.08, 0.04, 0.0), 0.08)
        }
        Item::Produce(Crop::Sunflower) => (Transform::from_translation(Vec3::Y * 0.028).with_rotation(turn), Vec3::Y * 0.03, Vec3::Y * 0.03, 0.2),
        Item::Produce(Crop::Lavender) => (Transform::from_rotation(turn), Vec3::Y * 0.06, Vec3::Y * 0.22, 0.10),
        Item::Produce(Crop::Poppy) => (Transform::from_rotation(turn), Vec3::Y * 0.06, Vec3::Y * 0.18, 0.10),
        Item::Produce(Crop::Strawberry) => (Transform::from_rotation(turn), Vec3::Y * 0.04, Vec3::Y * 0.10, 0.09),
        Item::Produce(Crop::Bluebell) => (Transform::from_rotation(turn), Vec3::Y * 0.05, Vec3::Y * 0.18, 0.10),
        Item::Produce(Crop::Pumpkin) => (Transform::from_rotation(turn), Vec3::Y * 0.06, Vec3::Y * 0.18, 0.14),
        Item::Sword => crate::forest::sword_rest_pose(yaw),
    }
}

// ---------------------------------------------------------------------------
// Things lying about
// ---------------------------------------------------------------------------

/// Something put down in the world: click it to pick it up. `a`–`b` and `r`
/// are the capsule it's clicked by, in world space.
#[derive(Component)]
pub struct WorldItem {
    pub stack: Stack,
    pub a: Vec3,
    pub b: Vec3,
    pub r: f32,
    /// how it lies when left alone
    pub rest: Transform,
}

impl WorldItem {
    /// How far along the ray it's hit, if it is.
    pub fn hit(&self, o: Vec3, d: Vec3, reach: f32) -> Option<f32> {
        // closest approach of the ray to the segment a-b, sampled finely enough for small things
        let mut best: Option<f32> = None;
        let steps = 12;
        for i in 0..=steps {
            let p = self.a.lerp(self.b, i as f32 / steps as f32);
            let t = (p - o).dot(d);
            if t < 0.0 || t > reach {
                continue;
            }
            if (o + d * t).distance(p) < self.r {
                best = Some(best.map_or(t, |b: f32| b.min(t)));
            }
        }
        best
    }
}

/// Put a stack down at `at` (the spot it rests on), turned by `yaw`.
pub fn spawn_world_item(commands: &mut Commands, looks: &ItemLooks, stack: Stack, at: Vec3, yaw: f32) -> Entity {
    let (pose, a, b, r) = rest_pose(stack.item, yaw);
    let t = Transform::from_translation(at) * pose;
    commands
        .spawn((
            WorldItem { stack, a: at + a, b: at + b, r, rest: t },
            Mesh3d(looks.mesh(stack.item)),
            MeshMaterial3d(looks.material.clone()),
            t,
        ))
        .id()
}

// ---------------------------------------------------------------------------
// The table in the yard
// ---------------------------------------------------------------------------

/// The table's middle, its half size (x across, z along) and its height.
pub const TABLE_AT: Vec2 = Vec2::new(-0.6, -1.8);
pub const TABLE_HALF: Vec2 = Vec2::new(0.38, 0.75);
const TABLE_HEIGHT: f32 = 0.8;

/// The height of the table top.
pub fn table_top() -> f32 {
    let corners = [Vec2::new(-1.0, -1.0), Vec2::new(1.0, -1.0), Vec2::new(1.0, 1.0), Vec2::new(-1.0, 1.0)];
    corners.iter().map(|c| terrain::height(TABLE_AT + *c * TABLE_HALF)).fold(f32::MIN, f32::max) + TABLE_HEIGHT
}

/// Where a ray meets the table top, if it does within `reach`.
pub fn table_hit(o: Vec3, d: Vec3, reach: f32) -> Option<f32> {
    if removed("table") {
        return None;
    }
    let lo = Vec3::new(TABLE_AT.x - TABLE_HALF.x, table_top() - 0.06, TABLE_AT.y - TABLE_HALF.y);
    let hi = Vec3::new(TABLE_AT.x + TABLE_HALF.x, table_top(), TABLE_AT.y + TABLE_HALF.y);
    // slab test
    let inv = d.recip();
    let t0 = (lo - o) * inv;
    let t1 = (hi - o) * inv;
    let near = t0.min(t1).max_element();
    let far = t0.max(t1).min_element();
    (near <= far && far > 0.0 && near < reach).then_some(near.max(0.0))
}

/// Is a spot on the ground under the table (so the grass there is kept short)?
pub fn under_table(p: Vec2) -> bool {
    let d = (p - TABLE_AT).abs();
    !removed("table") && d.x < TABLE_HALF.x + 0.4 && d.y < TABLE_HALF.y + 0.4
}

/// What's laid out on the table to begin with.
fn table_stock() -> Vec<(Stack, Vec2, f32)> {
    vec![
        (Stack::new(Item::WaterBucket, 1), Vec2::new(-0.16, 0.52), 0.2),
        (Stack::new(Item::Seeds(Crop::Sunflower), 4), Vec2::new(-0.22, 0.20), -0.3),
        (Stack::new(Item::Seeds(Crop::Radish), 8), Vec2::new(-0.22, -0.06), 0.4),
        (Stack::new(Item::Produce(Crop::Radish), 2), Vec2::new(-0.20, -0.28), 1.2),
        (Stack::new(Item::Shovel, 1), Vec2::new(0.20, -0.34), -0.06),
        (Stack::new(Item::Pickaxe, 1), Vec2::new(-0.01, 0.24), 1.66),
    ]
}

pub(crate) fn item_mesh(item: Item) -> Mesh {
    match item {
        Item::Hoe => hoe_mesh(),
        Item::Shovel => shovel_mesh(),
        Item::Pickaxe => pickaxe_mesh(),
        Item::Dirt => dirt_mesh(),
        Item::WaterBucket => bucket_mesh(),
        Item::Seeds(c) => pouch_mesh(c),
        Item::Produce(Crop::Radish) => radish_mesh(),
        Item::Produce(Crop::Sunflower) => sunflower_head_mesh(),
        Item::Produce(Crop::Lavender) => lavender_produce_mesh(),
        Item::Produce(Crop::Poppy) => poppy_produce_mesh(),
        Item::Produce(Crop::Strawberry) => strawberry_produce_mesh(),
        Item::Produce(Crop::Bluebell) => bluebell_produce_mesh(),
        Item::Produce(Crop::Pumpkin) => pumpkin_produce_mesh(),
        Item::Sword => crate::forest::sword_mesh(),
    }
}

fn setup_items(mut commands: Commands, mut meshes: ResMut<Assets<Mesh>>, mut materials: ResMut<Assets<StandardMaterial>>) {
    let item_meshes = Item::ALL.iter().map(|item| meshes.add(item_mesh(*item))).collect();
    let material = materials.add(StandardMaterial {
        base_color: Color::WHITE,
        perceptual_roughness: 0.88,
        reflectance: 0.2,
        ..default()
    });
    let looks = ItemLooks { meshes: item_meshes, material };

    // The weathered trestle table itself is stamped into the 3D micro-voxel world.
    // Snap item resting height cleanly onto the voxel table top!
    let top = (table_top() * crate::voxel::VOX_PER_M).ceil() * crate::voxel::VOX;
    for (stack, at, yaw) in table_stock().into_iter().filter(|s| !s.0.item.removed()) {
        let p = TABLE_AT + at;
        // with no table, on the ground's surface voxel
        let y = if removed("table") { ((terrain::height(p) * crate::voxel::VOX_PER_M).floor() + 1.0) * crate::voxel::VOX } else { top };
        spawn_world_item(&mut commands, &looks, stack, Vec3::new(p.x, y, p.y), yaw);
    }
    // the hoe, leaning on the table's near edge with its blade in the grass
    let grip = Vec3::new(TABLE_AT.x + TABLE_HALF.x + 0.04, top + 0.04, TABLE_AT.y + 0.35);
    let foot = Vec2::new(grip.x + 0.85, grip.z + 0.1);
    let blade = Vec3::new(foot.x, terrain::height(foot) + 0.1, foot.y);
    let along = (blade - grip).normalize();
    let fwd = (Vec3::Y - along * along.y).normalize();
    let side = along.cross(fwd);
    let rot = Quat::from_mat3(&Mat3::from_cols(side, along, fwd));
    let t = Transform::from_translation(grip).with_rotation(rot);
    if !removed("table") && !Item::Hoe.removed() {
        commands.spawn((
            WorldItem { stack: Stack::new(Item::Hoe, 1), a: grip.lerp(blade, 0.1), b: blade, r: 0.12, rest: t },
            Mesh3d(looks.mesh(Item::Hoe)),
            MeshMaterial3d(looks.material.clone()),
            t,
        ));
    }
    commands.insert_resource(looks);
}

/// A held item's mesh, for the hand: no shadow, the same look.
pub fn held_bundle(looks: &ItemLooks, item: Item) -> impl Bundle {
    (Mesh3d(looks.mesh(item)), MeshMaterial3d(looks.material.clone()), NotShadowCaster)
}

pub struct ItemsPlugin {
    /// start with things in hand, for the windowless renders
    pub stocked: bool,
}

impl Plugin for ItemsPlugin {
    fn build(&self, app: &mut App) {
        let mut inv = Inventory::default();
        if self.stocked {
            inv.add(Item::Hoe, 1);
            inv.add(Item::Dirt, 32);
            inv.add(Item::WaterBucket, 1);
            inv.add(Item::Seeds(Crop::Radish), 12);
            inv.add(Item::Seeds(Crop::Sunflower), 5);
            inv.add(Item::Produce(Crop::Radish), 3);
            inv.add(Item::Produce(Crop::Sunflower), 1);
            inv.selected = std::env::var("VILLAGE_SLOT").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
        } else {
            // Give the player a Hoe, Loose Dirt, and a Water Bucket right away so they can dig & sculpt immediately!
            inv.add(Item::Hoe, 1);
            inv.add(Item::Dirt, 24);
            inv.add(Item::WaterBucket, 1);
            inv.add(Item::Seeds(Crop::Radish), 8);
            inv.add(Item::Seeds(Crop::Sunflower), 4);
        }
        app.insert_resource(inv).add_systems(Startup, setup_items);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stacks_fill_then_spill() {
        let mut inv = Inventory::default();
        assert_eq!(inv.add(Item::Seeds(Crop::Radish), 70), 0);
        assert_eq!(inv.slots[0], Some(Stack::new(Item::Seeds(Crop::Radish), 64)));
        assert_eq!(inv.slots[1], Some(Stack::new(Item::Seeds(Crop::Radish), 6)));
        // a hoe doesn't stack
        inv.add(Item::Hoe, 2);
        assert_eq!(inv.slots[2].unwrap().count, 1);
        assert_eq!(inv.slots[3].unwrap().count, 1);
        // more radish seed tops up the part stack first
        inv.add(Item::Seeds(Crop::Radish), 10);
        assert_eq!(inv.slots[1].unwrap().count, 16);
        assert_eq!(inv.count(Item::Seeds(Crop::Radish)), 80);
    }

    #[test]
    fn full_pack_hands_back_the_rest() {
        let mut inv = Inventory::default();
        for _ in 0..TOTAL_SLOTS {
            inv.add(Item::Hoe, 1);
        }
        assert_eq!(inv.add(Item::Produce(Crop::Radish), 3), 3);
    }

    #[test]
    fn taking_from_the_hand() {
        let mut inv = Inventory::default();
        inv.add(Item::Seeds(Crop::Radish), 2);
        assert_eq!(inv.take_held(1).unwrap().count, 1);
        assert_eq!(inv.take_held(5).unwrap().count, 1);
        assert!(inv.held().is_none());
        assert!(inv.take_held(1).is_none());
    }

    #[test]
    fn left_and_right_click_slot_operations() {
        let mut inv = Inventory::default();
        inv.slots[0] = Some(Stack::new(Item::Dirt, 5));
        let mut cursor = None;

        // Right-click splits half rounded up (3 on cursor, 2 left in slot)
        inv.right_click_slot(0, &mut cursor);
        assert_eq!(cursor, Some(Stack::new(Item::Dirt, 3)));
        assert_eq!(inv.slots[0], Some(Stack::new(Item::Dirt, 2)));

        // Right-click empty slot places 1
        inv.right_click_slot(1, &mut cursor);
        assert_eq!(cursor, Some(Stack::new(Item::Dirt, 2)));
        assert_eq!(inv.slots[1], Some(Stack::new(Item::Dirt, 1)));

        // Left-click same item merges back
        inv.left_click_slot(0, &mut cursor);
        assert_eq!(cursor, None);
        assert_eq!(inv.slots[0], Some(Stack::new(Item::Dirt, 4)));

        // Left-click picks up, then swaps with different item
        inv.slots[2] = Some(Stack::new(Item::Hoe, 1));
        inv.left_click_slot(0, &mut cursor);
        inv.left_click_slot(2, &mut cursor);
        assert_eq!(inv.slots[2], Some(Stack::new(Item::Dirt, 4)));
        assert_eq!(cursor, Some(Stack::new(Item::Hoe, 1)));
    }

    #[test]
    fn quick_move_between_hotbar_and_satchel() {
        let mut inv = Inventory::default();
        inv.slots[0] = Some(Stack::new(Item::Seeds(Crop::Poppy), 10));
        inv.slots[HOTBAR] = Some(Stack::new(Item::Seeds(Crop::Poppy), 60));

        // Hotbar -> satchel tops up existing stack and spills remainder
        inv.quick_move(0);
        assert_eq!(inv.slots[0], None);
        assert_eq!(inv.slots[HOTBAR], Some(Stack::new(Item::Seeds(Crop::Poppy), 64)));
        assert_eq!(inv.slots[HOTBAR + 1], Some(Stack::new(Item::Seeds(Crop::Poppy), 6)));

        // Satchel -> hotbar moves into first empty hotbar slot
        inv.quick_move(HOTBAR + 1);
        assert_eq!(inv.slots[0], Some(Stack::new(Item::Seeds(Crop::Poppy), 6)));
        assert_eq!(inv.slots[HOTBAR + 1], None);
    }

    #[test]
    fn sort_backpack_and_restock_hotbar() {
        let mut inv = Inventory::default();
        inv.slots[0] = Some(Stack::new(Item::Dirt, 10));
        inv.slots[HOTBAR + 2] = Some(Stack::new(Item::Produce(Crop::Radish), 3));
        inv.slots[HOTBAR + 5] = Some(Stack::new(Item::Dirt, 20));
        inv.slots[HOTBAR + 7] = Some(Stack::new(Item::Produce(Crop::Radish), 5));
        inv.slots[HOTBAR + 9] = Some(Stack::new(Item::Seeds(Crop::Lavender), 4));

        inv.restock_hotbar();
        assert_eq!(inv.slots[0], Some(Stack::new(Item::Dirt, 30)));
        assert_eq!(inv.slots[HOTBAR + 5], None);

        inv.sort_backpack();
        assert_eq!(inv.slots[HOTBAR], Some(Stack::new(Item::Seeds(Crop::Lavender), 4)));
        assert_eq!(inv.slots[HOTBAR + 1], Some(Stack::new(Item::Produce(Crop::Radish), 8)));
        assert_eq!(inv.slots[HOTBAR + 2], None);
    }

    #[test]
    fn refill_hotbar_from_satchel() {
        let mut inv = Inventory::default();
        inv.slots[HOTBAR + 4] = Some(Stack::new(Item::Seeds(Crop::Sunflower), 7));
        assert!(inv.refill_slot(0, Item::Seeds(Crop::Sunflower)));
        assert_eq!(inv.slots[0], Some(Stack::new(Item::Seeds(Crop::Sunflower), 7)));
        assert_eq!(inv.slots[HOTBAR + 4], None);
    }
}
