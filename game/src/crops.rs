//! Farming: dig the ground with the hoe, sow seeds in the tilled soil, watch
//! them come up, and harvest them when they're ripe for food and more seed.
//!
//! The land is a grid of 1 m cells. What has been tilled lives in `Field`,
//! and is mirrored into a small texture (`FieldMap`) that the grass and the
//! ground read on the GPU: red is how far a cell has been dug (it rises over
//! a moment as the hoe turns the turf, so the grass goes in clumps), green
//! keeps the grass short (under the table).

use bevy::{
    asset::RenderAssetUsages,
    platform::collections::{HashMap, HashSet},
    prelude::*,
    render::{
        RenderApp,
        extract_resource::{ExtractResource, ExtractResourcePlugin},
        render_resource::{Extent3d, TextureDimension, TextureFormat},
    },
};

use crate::catalog::removed;
use crate::farm::srgb;
use crate::hands::{Fx, Spray, burst};
use crate::items::{Inventory, Item, under_table};
use crate::terrain::{self, RIVER_HALF, pcg};
use crate::voxel::{Mat, VOX, VOX_PER_M, VoxelWorld};

/// Top-centre world position of a soil voxel `v`, where a seed planted on `v` grows out of.
#[inline]
pub fn vox_top_center(v: IVec3) -> Vec3 {
    Vec3::new((v.x as f32 + 0.5) * VOX, (v.y + 1) as f32 * VOX, (v.z as f32 + 0.5) * VOX)
}
use crate::voxel_mesh::MiniVoxelBuilder;

/// The field map: cells across, and the cell at its corner (mirrored in world.wgsl).
pub const FIELD: i32 = 128;
pub const FIELD_ORIGIN: IVec2 = IVec2::new(-64, -64);
const STAGES: usize = 4;
/// Seconds for a dug cell to turn over completely.
const DIG_TIME: f32 = 0.55;

// ---------------------------------------------------------------------------
// Crops and what they give
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum Crop {
    Radish,
    Sunflower,
    Lavender,
    Poppy,
    Strawberry,
    Bluebell,
    Pumpkin,
}

impl Crop {
    pub const COUNT: usize = 7;

    #[allow(dead_code)]
    pub const ALL: [Crop; Self::COUNT] = [
        Crop::Radish,
        Crop::Sunflower,
        Crop::Lavender,
        Crop::Poppy,
        Crop::Strawberry,
        Crop::Bluebell,
        Crop::Pumpkin,
    ];

    pub fn asset_id(self) -> &'static str {
        ["crop_radish", "crop_sunflower", "crop_lavender", "crop_poppy", "crop_strawberry", "crop_bluebell", "crop_pumpkin"][self.index()]
    }

    pub fn index(self) -> usize {
        self as usize
    }

    pub fn name(self) -> &'static str {
        match self {
            Crop::Radish => "radish",
            Crop::Sunflower => "sunflower",
            Crop::Lavender => "lavender",
            Crop::Poppy => "poppy",
            Crop::Strawberry => "strawberry",
            Crop::Bluebell => "bluebell",
            Crop::Pumpkin => "pumpkin",
        }
    }

    /// Seconds from sowing to ripe.
    pub fn grow_time(self) -> f32 {
        match self {
            Crop::Radish => 60.0,
            Crop::Sunflower => 150.0,
            Crop::Lavender => 95.0,
            Crop::Poppy => 75.0,
            Crop::Strawberry => 110.0,
            Crop::Bluebell => 105.0,
            Crop::Pumpkin => 170.0,
        }
    }

    /// Seeds back from one ripe plant: a range, picked by a roll in [0, 1).
    pub fn seed_yield(self, roll: f32) -> u32 {
        match self {
            Crop::Radish => 1 + (roll * 2.0) as u32,
            Crop::Sunflower => 3 + (roll * 3.0) as u32,
            Crop::Lavender => 2 + (roll * 3.0) as u32,
            Crop::Poppy => 2 + (roll * 3.0) as u32,
            Crop::Strawberry => 2 + (roll * 2.0) as u32,
            Crop::Bluebell => 2 + (roll * 2.0) as u32,
            Crop::Pumpkin => 2 + (roll * 3.0) as u32,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Growing {
    pub crop: Crop,
    /// seconds since sowing
    pub age: f32,
}

impl Growing {
    /// 0 sprout, 1 young, 2 grown, 3 ripe.
    pub fn stage(&self) -> usize {
        let k = self.age / self.crop.grow_time();
        if k >= 1.0 { 3 } else { ((k * 3.0) as usize).min(2) }
    }

    pub fn ripe(&self) -> bool {
        self.stage() == 3
    }
}

/// What using the thing in your hand on a cell would do.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Action {
    Till,
    Sow(Crop),
    Harvest(Crop),
    /// a growing plant: how far along, in percent
    Wait(Crop, u32),
    AlreadyTilled,
    TillFirst,
    CantDig,
    /// nothing to do here with what you've got
    Nothing,
}

impl Action {
    pub fn describe(self) -> String {
        match self {
            Action::Till => "click: till".into(),
            Action::Sow(c) => format!("click: sow {}", c.name()),
            Action::Harvest(c) => format!("ripe {} - click to harvest", c.name()),
            Action::Wait(c, pct) => format!("{} growing, {pct}%", c.name()),
            Action::AlreadyTilled => "tilled ground".into(),
            Action::TillFirst => "till the ground first".into(),
            Action::CantDig => "can't till here".into(),
            Action::Nothing => String::new(),
        }
    }

    pub fn doable(self) -> bool {
        matches!(self, Action::Till | Action::Sow(_) | Action::Harvest(_))
    }
}

/// What a harvest gave.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Yield {
    pub crop: Crop,
    pub seeds: u32,
    /// what wouldn't fit in your pack
    pub spilled: [u32; 2],
}

/// The farm's land.
#[derive(Resource)]
pub struct Field {
    pub tilled: HashSet<IVec2>,
    /// Planted crops keyed by the exact soil voxel `IVec3` they grow out of.
    pub plants: HashMap<IVec3, Growing>,
    /// cells being turned over, and how far along
    digging: HashMap<IVec2, f32>,
    /// cells whose bytes in the field map need writing: (cell, dug, short grass)
    dirty: Vec<(IVec2, f32, f32)>,
    rolls: u32,
}

impl Default for Field {
    fn default() -> Self {
        Field { tilled: HashSet::new(), plants: HashMap::new(), digging: HashMap::new(), dirty: vec![], rolls: 1 }
    }
}

/// Can this cell be dug? On the field map, out of the water, not too steep,
/// not under the table.
pub fn diggable(cell: IVec2) -> bool {
    let k = cell - FIELD_ORIGIN;
    if k.x < 0 || k.y < 0 || k.x >= FIELD || k.y >= FIELD {
        return false;
    }
    let c = cell.as_vec2() + 0.5;
    if terrain::river_dist(c) < RIVER_HALF + 1.5 || under_table(c) || crate::house::under_house(c) {
        return false;
    }
    let dx = terrain::height(c + Vec2::X * 0.5) - terrain::height(c - Vec2::X * 0.5);
    let dz = terrain::height(c + Vec2::Y * 0.5) - terrain::height(c - Vec2::Y * 0.5);
    dx.abs().max(dz.abs()) < 0.35
}

impl Field {
    fn roll(&mut self) -> f32 {
        self.rolls = pcg(self.rolls);
        (self.rolls >> 8) as f32 / 16777216.0
    }

    /// What using `held` on a cell would do (fallback when no voxel hit is present).
    pub fn action(&self, cell: IVec2, held: Option<Item>) -> Action {
        let tilled = self.tilled.contains(&cell);
        match held {
            Some(Item::Hoe) if tilled => Action::AlreadyTilled,
            Some(Item::Hoe) if diggable(cell) => Action::Till,
            Some(Item::Hoe) => Action::CantDig,
            Some(Item::Seeds(_)) if !tilled => Action::TillFirst,
            Some(Item::Seeds(c)) => Action::Sow(c),
            _ if tilled => Action::AlreadyTilled,
            _ => Action::Nothing,
        }
    }

    /// What using `held` on an individual soil voxel `vox` would do.
    pub fn voxel_action(&self, vox: IVec3, plantable: bool, held: Option<Item>) -> Action {
        if let Some(p) = self.plants.get(&vox) {
            return if p.ripe() {
                Action::Harvest(p.crop)
            } else {
                Action::Wait(p.crop, (100.0 * p.age / p.crop.grow_time()) as u32)
            };
        }
        match held {
            Some(Item::Seeds(c)) if plantable => Action::Sow(c),
            Some(Item::Seeds(_)) => Action::TillFirst,
            _ => Action::Nothing,
        }
    }

    /// Start turning a cell over.
    pub fn till(&mut self, cell: IVec2) {
        if self.tilled.insert(cell) {
            self.digging.insert(cell, 0.0);
        }
    }

    /// Sow the held seed directly into the individual soil voxel `vox`.
    pub fn sow_voxel(&mut self, vox: IVec3, inv: &mut Inventory) -> Option<Crop> {
        if self.plants.contains_key(&vox) {
            return None;
        }
        let Some(Item::Seeds(c)) = inv.held().map(|s| s.item) else {
            return None;
        };
        if inv.take_held(1).is_some() {
            self.plants.insert(vox, Growing { crop: c, age: 0.0 });
            let cell = vox_top_center(vox).xz().floor().as_ivec2();
            self.till(cell);
            return Some(c);
        }
        None
    }

    /// Harvest a ripe crop growing out of `vox`, adding produce and seeds to `inv`.
    pub fn harvest_voxel(&mut self, vox: IVec3, inv: &mut Inventory) -> Option<Yield> {
        let crop = match self.plants.get(&vox) {
            Some(p) if p.ripe() => p.crop,
            _ => return None,
        };
        self.plants.remove(&vox);
        let roll = self.roll();
        let seeds = crop.seed_yield(roll);
        let spilled = [inv.add(Item::Produce(crop), 1), inv.add(Item::Seeds(crop), seeds)];
        Some(Yield { crop, seeds, spilled })
    }

    #[allow(dead_code)]
    pub fn grow(&mut self, dt: f32) {
        for p in self.plants.values_mut() {
            p.age += dt;
        }
    }

    /// The state of the harvest dice, for saving.
    pub fn rolls(&self) -> u32 {
        self.rolls
    }

    /// Replace the whole field with a saved one, and have the field map redrawn to match.
    pub fn restore(&mut self, tilled: HashSet<IVec2>, plants: HashMap<IVec3, Growing>, rolls: u32) {
        self.digging.clear();
        self.dirty.clear();
        self.dirty.extend(self.tilled.difference(&tilled).map(|c| (*c, 0.0, 0.0)));
        self.dirty.extend(tilled.iter().map(|c| (*c, 1.0, 0.0)));
        self.tilled = tilled;
        self.plants = plants;
        self.rolls = rolls;
    }

    /// Move the turning-over along.
    fn dig(&mut self, dt: f32) {
        let mut done = vec![];
        for (cell, k) in self.digging.iter_mut() {
            *k = (*k + dt / DIG_TIME).min(1.0);
            self.dirty.push((*cell, *k, 0.0));
            if *k >= 1.0 {
                done.push(*cell);
            }
        }
        for c in done {
            self.digging.remove(&c);
        }
    }
}

// ---------------------------------------------------------------------------
// The field map, on the GPU
// ---------------------------------------------------------------------------

/// The field as a texture, two bytes a cell: how dug, and how short the grass.
#[derive(Resource, Clone, ExtractResource)]
#[extract_app(RenderApp)]
pub struct FieldMap {
    pub image: Handle<Image>,
}

fn update_field_map(mut field: ResMut<Field>, map: Res<FieldMap>, mut images: ResMut<Assets<Image>>, time: Res<Time>) {
    field.dig(time.delta_secs());
    if field.dirty.is_empty() {
        return;
    }
    let Some(mut image) = images.get_mut(&map.image) else { return };
    if let Some(data) = image.data.as_mut() {
        for (cell, dug, short) in field.dirty.drain(..) {
            let k = cell - FIELD_ORIGIN;
            if k.x < 0 || k.y < 0 || k.x >= FIELD || k.y >= FIELD {
                continue;
            }
            let i = 2 * (k.y * FIELD + k.x) as usize;
            data[i] = (dug * 255.0) as u8;
            data[i + 1] = data[i + 1].max((short * 255.0) as u8);
        }
    }
}

// ---------------------------------------------------------------------------
// What the plants look like
// ---------------------------------------------------------------------------

#[derive(Resource)]
pub struct PlantLooks {
    meshes: [[Handle<Mesh>; STAGES]; Crop::COUNT],
    pub material: Handle<StandardMaterial>,
    sparkle: Handle<Mesh>,
    sparkle_materials: [Handle<StandardMaterial>; Crop::COUNT],
}

/// A wild discoverable plant growing naturally in the valley. Click to forage
/// its produce and gather its seeds to plant back on the farm!
#[derive(Component)]
pub struct WildPlant {
    pub crop: Crop,
    pub pos: Vec3,
    pub radius: f32,
    pub height: f32,
    pub yaw: f32,
}

/// A gentle bobbing HDR botanical glint hovering above each wild plant so
/// forageable seed-bearing plants stand out clearly from meadow wildflowers.
#[derive(Component)]
struct WildSparkle {
    base_y: f32,
    phase: f32,
}

impl WildPlant {
    /// Ray-capsule hit distance if aimed within `reach`.
    pub fn hit(&self, o: Vec3, d: Vec3, reach: f32) -> Option<f32> {
        let a = self.pos + Vec3::Y * 0.12;
        let b = self.pos + Vec3::Y * self.height;
        let mut best: Option<f32> = None;
        for i in 0..=8 {
            let p = a.lerp(b, i as f32 / 8.0);
            let t = (p - o).dot(d);
            if t < 0.0 || t > reach {
                continue;
            }
            if (o + d * t).distance(p) < self.radius {
                best = Some(best.map_or(t, |cur| cur.min(t)));
            }
        }
        best
    }
}

/// A plant's look, kept in step with its growth.
#[derive(Component)]
pub struct Plant {
    pub vox: IVec3,
    pub stage: usize,
    pub crop: Crop,
    /// when it appeared, for the sprout's pop up out of the soil
    born: f32,
}

impl Plant {
    /// Ray-capsule hit distance if aimed within `reach`.
    pub fn hit(&self, pos: Vec3, o: Vec3, d: Vec3, reach: f32) -> Option<f32> {
        let (radius, height) = match (self.crop, self.stage) {
            (_, 0) => (0.09, 0.14),
            // flat to the ground
            (Crop::Strawberry, 3) => (0.34, 0.14),
            (Crop::Strawberry, 2) => (0.27, 0.12),
            (Crop::Strawberry, 1) => (0.18, 0.10),
            (Crop::Sunflower, 3) => (0.28, 1.95),
            (Crop::Sunflower, 2) => (0.24, 1.50),
            (Crop::Sunflower, 1) => (0.18, 0.60),
            (Crop::Pumpkin, 3) => (0.34, 0.48),
            (Crop::Pumpkin, 2) => (0.26, 0.36),
            (_, 3) => (0.24, 0.55),
            (_, 2) => (0.19, 0.40),
            (_, _) => (0.14, 0.24),
        };
        let a = pos + Vec3::Y * 0.06;
        let b = pos + Vec3::Y * height;
        let mut best: Option<f32> = None;
        for i in 0..=8 {
            let p = a.lerp(b, i as f32 / 8.0);
            let t = (p - o).dot(d);
            if t < 0.0 || t > reach {
                continue;
            }
            if (o + d * t).distance(p) < radius {
                best = Some(best.map_or(t, |cur| cur.min(t)));
            }
        }
        best
    }
}

/// A harvested plant pulled up and flying to you.
#[derive(Component)]
struct Uprooted {
    t: f32,
    from: Vec3,
    scale: f32,
}

/// Micro-voxel radish across 4 growth stages (sprout → leafy tuft → crimson root peeking up).
fn radish(stage: usize) -> Mesh {
    let mut b = MiniVoxelBuilder::new(0.038);
    let leaf_dark = srgb(0.18, 0.42, 0.11);
    let leaf_mid = srgb(0.29, 0.56, 0.16);
    let leaf_light = srgb(0.42, 0.68, 0.21);
    let red = srgb(0.84, 0.12, 0.26);
    let red_hi = srgb(0.94, 0.22, 0.34);

    if stage >= 2 {
        let r = if stage == 3 { 2 } else { 1 };
        for z in -r..=r {
            for x in -r..=r {
                if x * x + z * z <= r * r + 1 {
                    b.set(IVec3::new(x, 0, z), if x + z > 0 { red_hi } else { red });
                    if stage == 3 && x.abs() <= 1 && z.abs() <= 1 {
                        b.set(IVec3::new(x, 1, z), red_hi);
                    }
                }
            }
        }
    }

    let y0 = if stage == 3 { 2 } else if stage == 2 { 1 } else { 0 };
    b.set(IVec3::new(0, y0, 0), leaf_dark);
    let reach = [1i32, 3, 5, 7][stage];
    let dirs: [(i32, i32); 8] = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, 1), (1, -1), (-1, -1)];
    let count = [2usize, 4, 6, 8][stage];
    for &(dx, dz) in &dirs[..count] {
        for s in 1..=reach {
            let lift = if s <= reach / 2 { s } else { (reach - s / 2).max(1) };
            let col = if s == reach { leaf_light } else if s > reach / 2 { leaf_mid } else { leaf_dark };
            b.set(IVec3::new(dx * s, y0 + lift / 2, dz * s), col);
            if stage >= 2 && s > 1 && s < reach {
                b.set(IVec3::new(dx * s + dz.abs(), y0 + lift / 2, dz * s + dx.abs()), leaf_mid);
            }
        }
    }
    b.build()
}

/// One voxel of a sunflower's face, `u`, `v` from its middle: dark seeds, then a gold
/// ring, then eight points of yellow petal. Shared by the plant and the picked flower.
pub(crate) fn sunflower_face(u: i32, v: i32) -> Option<Vec3> {
    let d2 = u * u + v * v;
    let point = matches!((u.abs(), v.abs()), (5, 0) | (0, 5) | (4, 3) | (3, 4));
    match d2 {
        0..=4 => Some(srgb(0.27, 0.16, 0.08)),
        5..=9 => Some(srgb(0.38, 0.23, 0.10)),
        10..=13 => Some(srgb(0.98, 0.69, 0.06)),
        _ if d2 <= 18 || point => Some(srgb(0.99, 0.79, 0.09)),
        _ => None,
    }
}

/// Towering 2 m micro-voxel sunflower across 4 growth stages (sprout → stalk → green bud → golden head facing east).
fn sunflower(stage: usize) -> Mesh {
    let mut b = MiniVoxelBuilder::new(0.05);
    let stem = srgb(0.38, 0.58, 0.18);
    let stem_top = srgb(0.48, 0.68, 0.23);
    let leaf = srgb(0.40, 0.62, 0.19);
    let leaf_tip = srgb(0.55, 0.76, 0.28);

    if stage == 0 {
        b.fill_box(IVec3::new(0, 0, 0), IVec3::new(0, 2, 0), stem);
        b.set(IVec3::new(-1, 2, 0), leaf_tip);
        b.set(IVec3::new(1, 2, 0), leaf_tip);
        return b.build();
    }

    let h = [2i32, 11, 30, 39][stage];
    for y in 0..=h {
        let lean_x = (y / 14).min(2);
        let c = stem.lerp(stem_top, y as f32 / h as f32);
        b.set(IVec3::new(lean_x, y, 0), c);
        if stage >= 2 && y < h / 2 {
            b.set(IVec3::new(lean_x, y, 1), c);
        }
    }

    // Alternating pairs of micro-voxel leaves climbing up the stalk, paler toward their tips
    let pairs = [0, 2, 5, 6][stage];
    for k in 0..pairs {
        let y = 3 + k * ((h - 6).max(4) / pairs.max(1));
        let lx = (y / 14).min(2);
        let size = (5 - k / 2).max(2);
        let (ax, az) = if k % 2 == 0 { (1, 0) } else { (0, 1) };
        for side in [-1, 1] {
            for s in 1..=size {
                let drop = if s > size - 2 { -1 } else { 0 };
                let col = leaf.lerp(leaf_tip, s as f32 / size as f32);
                b.set(IVec3::new(lx + ax * side * s, y + drop, az * side * s), col);
                if s >= 2 && s < size {
                    b.set(IVec3::new(lx + ax * side * s + az, y + drop, az * side * s + ax), col);
                    b.set(IVec3::new(lx + ax * side * s - az, y + drop, az * side * s - ax), col);
                }
            }
        }
    }

    let top_x = (h / 14).min(2);
    if stage == 2 {
        b.fill_box(IVec3::new(top_x - 1, h, -1), IVec3::new(top_x + 1, h + 2, 1), leaf);
        b.set(IVec3::new(top_x + 1, h + 1, 0), leaf_tip);
    } else if stage == 3 {
        // Classic bold golden sunflower face looking east (+X) and slightly down
        let cx = top_x + 2;
        let cy = h - 1;
        for dy in -5..=5 {
            for dz in -5..=5 {
                if let Some(c) = sunflower_face(dy, dz) {
                    b.set(IVec3::new(cx, cy + dy, dz), c);
                    if dy * dy + dz * dz <= 9 {
                        // Green calyx backing
                        b.set(IVec3::new(cx - 1, cy + dy, dz), leaf);
                    }
                }
            }
        }
        // Connect stem cleanly into the back of the calyx
        b.fill_box(IVec3::new(top_x, h, 0), IVec3::new(cx - 1, h, 0), stem_top);
    }
    b.build()
}

/// Fragrant micro-voxel lavender bush: silvery-sage tufts with tall royal-violet spikes.
fn lavender(stage: usize) -> Mesh {
    let mut b = MiniVoxelBuilder::new(0.044);
    let sage_d = srgb(0.33, 0.53, 0.35);
    let sage_l = srgb(0.41, 0.61, 0.42);
    let purp_d = srgb(0.42, 0.18, 0.82);
    let purp_m = srgb(0.62, 0.32, 0.96);
    let purp_l = srgb(0.80, 0.56, 1.00);

    let stems: &[(i32, i32, i32)] = match stage {
        0 => &[(0, 0, 3), (1, 0, 2)],
        1 => &[(0, 0, 7), (-2, 1, 6), (2, -1, 6), (0, 2, 5)],
        2 => &[(0, 0, 12), (-2, 1, 10), (2, -1, 11), (-1, -2, 10), (2, 2, 9), (-2, -2, 8)],
        _ => &[(0, 0, 16), (-3, 1, 14), (3, -1, 15), (-1, -3, 13), (2, 3, 14), (-3, -2, 12), (3, 2, 12), (0, 3, 11)],
    };
    // Silvery sage leaf mound at base
    let r = (stage as i32).max(1) + 1;
    for z in -r..=r {
        for x in -r..=r {
            if x * x + z * z <= r * r + 1 {
                // one soft green, a little paler toward the rim
                let c = sage_d.lerp(sage_l, (x * x + z * z) as f32 / (r * r + 1) as f32);
                b.set(IVec3::new(x, 0, z), c);
                if stage >= 1 && x.abs() + z.abs() <= r {
                    b.set(IVec3::new(x, 1, z), c);
                }
            }
        }
    }
    for &(sx, sz, h) in stems {
        for y in 1..=h {
            let lean_x = if y > h / 2 { sx.signum() } else { 0 };
            let lean_z = if y > h / 2 && sx == 0 { sz.signum() } else { 0 };
            let is_bud = stage >= 2 && y >= h - 5;
            let col = if !is_bud {
                sage_d.lerp(sage_l, y as f32 / h as f32)
            } else if stage == 2 {
                purp_d
            } else if y >= h - 1 {
                purp_l
            } else if y % 2 == 0 {
                purp_m
            } else {
                purp_d
            };
            let px = sx + lean_x;
            let pz = sz + lean_z;
            b.set(IVec3::new(px, y, pz), col);
            if stage == 3 && is_bud && y < h && y > h - 5 {
                let side = if y % 2 == 0 { IVec3::X } else { IVec3::Z };
                b.set(IVec3::new(px, y, pz) + side, purp_m);
                b.set(IVec3::new(px, y, pz) - side, purp_l);
            }
        }
    }
    b.build()
}

/// Vivid scarlet field poppy: warm green stems, each holding its own crimson cup clear of the others.
fn poppy(stage: usize) -> Mesh {
    let mut b = MiniVoxelBuilder::new(0.044);
    let stem = srgb(0.40, 0.54, 0.15);
    let stem_top = srgb(0.50, 0.63, 0.19);
    let leaf = srgb(0.46, 0.61, 0.18);
    let leaf_tip = srgb(0.58, 0.71, 0.24);
    let red = srgb(0.96, 0.14, 0.16);
    let red_hi = srgb(1.00, 0.30, 0.22);
    let core = srgb(0.10, 0.08, 0.10);
    let pollen = srgb(0.98, 0.82, 0.14);

    let stalks: &[(i32, i32, i32)] = match stage {
        0 => &[(0, 0, 3)],
        1 => &[(0, 0, 7), (3, -1, 5), (-2, 2, 6)],
        2 => &[(0, 0, 12), (5, -2, 9), (-4, 4, 10), (-4, -4, 7)],
        _ => &[(0, 0, 17), (6, -3, 13), (-5, 4, 14), (-4, -6, 10), (3, 6, 10)],
    };
    // Basal feathery rosette
    let reach = [1i32, 2, 3, 4][stage];
    for (dx, dz) in [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1)] {
        for s in 1..=reach {
            let y = if s == 1 || s == 4 { 0 } else { 1 };
            b.set(IVec3::new(dx * s, y, dz * s), leaf.lerp(leaf_tip, s as f32 / reach as f32));
        }
    }
    for &(sx, sz, h) in stalks {
        // out from the middle low down, then up straight, so the heads stand apart
        let mut last = (0, 0);
        for y in 0..=h {
            let t = (y as f32 / (h as f32 * 0.92)).min(1.0);
            let at = ((sx as f32 * t).round() as i32, (sz as f32 * t).round() as i32);
            let c = stem.lerp(stem_top, y as f32 / h as f32);
            b.set(IVec3::new(at.0, y, at.1), c);
            if at.0 != last.0 && at.1 != last.1 {
                b.set(IVec3::new(at.0, y, last.1), c);
            }
            last = at;
        }
        if stage == 2 {
            // Plump nodding bud
            b.fill_box(IVec3::new(sx, h, sz), IVec3::new(sx + 1, h + 1, sz), stem_top);
            b.set(IVec3::new(sx, h + 2, sz), red);
        } else if stage == 3 {
            // Wide scarlet cup, paler at the lip, with a black and gold middle
            b.set(IVec3::new(sx, h + 1, sz), core);
            b.set(IVec3::new(sx, h + 2, sz), pollen);
            for dz in -2..=2 {
                for dx in -2..=2 {
                    let d2 = dx * dx + dz * dz;
                    if (1..=5).contains(&d2) {
                        b.set(IVec3::new(sx + dx, h + 1, sz + dz), red);
                    }
                    if (2..=5).contains(&d2) {
                        b.set(IVec3::new(sx + dx, h + 2, sz + dz), red_hi);
                    }
                }
            }
        }
    }
    b.build()
}

/// Wild strawberry, creeping flat along the ground: three-part leaves held just off the
/// soil, runners reaching out to new tufts, white blossoms, and berries lying among them.
fn strawberry(stage: usize) -> Mesh {
    let mut b = MiniVoxelBuilder::new(0.044);
    let leaf = srgb(0.40, 0.58, 0.16);
    let leaf_tip = srgb(0.56, 0.72, 0.23);
    let stalk = srgb(0.52, 0.60, 0.22);
    let runner = srgb(0.70, 0.42, 0.24);
    let white = srgb(0.99, 0.98, 0.92);
    let yellow = srgb(1.00, 0.84, 0.16);
    let berry = srgb(0.92, 0.11, 0.17);
    let berry_hi = srgb(1.00, 0.24, 0.24);

    // where each leaf sits (x, height, z) and which way it points
    let leaves: &[(i32, i32, i32, usize)] = match stage {
        0 => &[(0, 1, 0, 0)],
        1 => &[(3, 1, 0, 0), (0, 1, 3, 1), (-3, 1, 0, 2), (0, 2, -2, 3)],
        2 => &[(4, 1, 1, 0), (-1, 1, 5, 1), (-5, 1, -1, 2), (1, 1, -5, 3), (2, 2, 2, 1), (-2, 2, -2, 3)],
        _ => &[
            (9, 1, 1, 0), (-1, 1, 9, 1), (-9, 1, -1, 2), (1, 1, -9, 3),
            (4, 1, -4, 0), (4, 1, 4, 1), (-4, 1, 4, 2), (-4, 1, -4, 3),
            (0, 2, 0, 0),
        ],
    };
    const TURN: [(i32, i32); 4] = [(1, 0), (0, 1), (-1, 0), (0, -1)];
    for (k, &(cx, cy, cz, turn)) in leaves.iter().enumerate() {
        // a runner or stalk over the ground, from the crown to under the leaf
        let n = cx.abs().max(cz.abs()).max(1);
        for s in 0..=n {
            let far = cx.abs().max(cz.abs()) > 7;
            b.set(IVec3::new(cx * s / n, 0, cz * s / n), if far && s > 1 { runner } else { stalk });
        }
        for y in 0..cy {
            b.set(IVec3::new(cx, y, cz), stalk);
        }
        // three leaflets, each a little paler toward its edge, and each leaf its own shade
        let (fx, fz) = TURN[turn];
        let shade = 0.84 + 0.24 * (k * 5 % 4) as f32 / 3.0;
        b.set(IVec3::new(cx, cy, cz), leaf * shade);
        for (ox, oz) in [(fx * 2, fz * 2), (-fz * 2, fx * 2), (fz * 2, -fx * 2)] {
            // three by three, its two outer corners rounded off
            for (dx, dz) in (-1..=1).flat_map(|x| (-1..=1).map(move |z| (x, z))) {
                let (x, z) = (ox + dx, oz + dz);
                if x * x + z * z > 9 {
                    continue;
                }
                let edge = (x * x + z * z) as f32 / 9.0;
                b.set(IVec3::new(cx + x, cy, cz + z), leaf.lerp(leaf_tip, edge) * shade);
            }
        }
    }
    let blossoms: &[(i32, i32, i32)] = match stage {
        2 => &[(4, 2, 5), (-5, 2, 3), (3, 2, -4)],
        3 => &[(7, 2, 6), (-7, 2, 5), (-6, 2, -6)],
        _ => &[],
    };
    for &(x, y, z) in blossoms {
        for sy in 0..y {
            b.set(IVec3::new(x, sy, z), stalk);
        }
        b.set(IVec3::new(x, y, z), yellow);
        for (dx, dz) in TURN {
            b.set(IVec3::new(x + dx, y, z + dz), white);
        }
    }
    if stage == 3 {
        // Ruby berries resting on the ground at the leaves' edges
        for (x, z) in [(6, -5), (6, 3), (-1, 5), (-7, 1), (-5, -3), (0, -6)] {
            b.fill_box(IVec3::new(x, 0, z), IVec3::new(x + 1, 1, z + 1), berry);
            b.fill_box(IVec3::new(x, 2, z), IVec3::new(x + 1, 2, z + 1), berry_hi);
            b.set(IVec3::new(x, 3, z), leaf_tip);
        }
    }
    b.build()
}

/// Enchanted woodland bluebell: arching emerald blades with nodding cobalt-indigo bells.
fn bluebell(stage: usize) -> Mesh {
    let mut b = MiniVoxelBuilder::new(0.044);
    let g0 = srgb(0.12, 0.42, 0.18);
    let g1 = srgb(0.26, 0.62, 0.24);
    let blue_d = srgb(0.16, 0.30, 0.88);
    let blue_m = srgb(0.26, 0.50, 0.98);
    let blue_l = srgb(0.54, 0.76, 1.00);

    // Arching strap leaves
    let reach = [2i32, 3, 4, 5][stage];
    for &(dx, dz) in &[(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1)] {
        for s in 0..=reach {
            let y = if s < reach / 2 { s } else { (reach - s).max(0) };
            b.set(IVec3::new(dx * s, y, dz * s), if s % 2 == 0 { g0 } else { g1 });
        }
    }
    if stage >= 1 {
        let stems: &[(i32, i32, i32)] = match stage {
            1 => &[(0, 0, 6), (1, -1, 5)],
            2 => &[(0, 0, 10), (2, 1, 9), (-2, -1, 8)],
            _ => &[(0, 0, 13), (2, 2, 11), (-2, 1, 12), (1, -2, 10), (-2, -2, 10)],
        };
        for &(sx, sz, h) in stems {
            let dir_x = if sx == 0 { 1 } else { sx.signum() };
            let dir_z = sz.signum();
            for y in 1..=h {
                let arch = if y > h * 2 / 3 { y - h * 2 / 3 } else { 0 };
                b.set(IVec3::new(sx + dir_x * (arch / 2), y, sz + dir_z * (arch / 2)), g1);
            }
            if stage >= 2 {
                // Hanging cobalt bells along the nodding tip
                let bells = if stage == 3 { 4 } else { 2 };
                for k in 0..bells {
                    let bx = sx + dir_x * (1 + k);
                    let bz = sz + dir_z * (k / 2);
                    let by = h - k / 2;
                    b.set(IVec3::new(bx, by, bz), blue_d);
                    b.set(IVec3::new(bx, by - 1, bz), blue_m);
                    if stage == 3 {
                        b.set(IVec3::new(bx, by - 2, bz), blue_l);
                        b.set(IVec3::new(bx + 1, by - 1, bz), blue_m);
                    }
                }
            }
        }
    }
    b.build()
}

/// Heirloom golden-orange pumpkin on sprawling leafy vines.
fn pumpkin(stage: usize) -> Mesh {
    let mut b = MiniVoxelBuilder::new(0.052);
    let vine = srgb(0.18, 0.46, 0.14);
    let leaf = srgb(0.26, 0.58, 0.16);
    let leaf_hi = srgb(0.42, 0.72, 0.20);
    let orange = srgb(0.96, 0.44, 0.08);
    let orange_hi = srgb(1.00, 0.62, 0.14);
    let orange_d = srgb(0.76, 0.30, 0.05);
    let stem_col = srgb(0.28, 0.42, 0.14);

    // Sprawling vine leaves
    let reach = [2i32, 4, 6, 7][stage];
    for &(dx, dz) in &[(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, 1), (1, -1), (-1, -1)] {
        for s in 1..=reach {
            if s % 2 == 1 {
                b.set(IVec3::new(dx * s, 0, dz * s), vine);
            }
            if s == reach || (stage >= 2 && s == reach - 2) {
                b.fill_box(
                    IVec3::new(dx * s - 1, 1, dz * s - 1),
                    IVec3::new(dx * s + 1, 1, dz * s + 1),
                    if (dx + dz) % 2 == 0 { leaf } else { leaf_hi },
                );
            }
        }
    }
    if stage == 2 {
        // Golden squash blossom + small green gourd
        b.fill_box(IVec3::new(-1, 0, -1), IVec3::new(1, 2, 1), leaf);
        b.set(IVec3::new(2, 2, 0), orange_hi);
        b.set(IVec3::new(2, 2, 1), orange_hi);
    } else if stage == 3 {
        // Plump ribbed bright-orange heirloom pumpkin!
        for y in 0..=6 {
            for z in -4..=4 {
                for x in -4..=4 {
                    let nx = x as f32 / 4.2;
                    let ny = (y as f32 - 3.0) / 3.2;
                    let nz = z as f32 / 4.2;
                    let ang = (z as f32).atan2(x as f32);
                    let rib = 1.0 + 0.10 * (ang * 6.0).cos();
                    let d = (nx * nx + nz * nz) / (rib * rib) + ny * ny;
                    if d <= 1.0 {
                        let c = if (ang * 6.0).cos() < -0.35 {
                            orange_d
                        } else if y >= 4 {
                            orange_hi
                        } else {
                            orange
                        };
                        b.set(IVec3::new(x, y, z), c);
                    }
                }
            }
        }
        // Curly dark-green stem on top
        b.fill_box(IVec3::new(0, 6, 0), IVec3::new(0, 8, 0), stem_col);
        b.set(IVec3::new(1, 8, 0), stem_col);
        b.set(IVec3::new(1, 9, 1), stem_col);
    }
    b.build()
}

pub(crate) fn plant_mesh(crop: Crop, stage: usize) -> Mesh {
    match crop {
        Crop::Radish => radish(stage),
        Crop::Sunflower => sunflower(stage),
        Crop::Lavender => lavender(stage),
        Crop::Poppy => poppy(stage),
        Crop::Strawberry => strawberry(stage),
        Crop::Bluebell => bluebell(stage),
        Crop::Pumpkin => pumpkin(stage),
    }
}

/// Deterministic habitat spots for wild discoverable plants across the valley.
pub(crate) fn wild_plant_spots() -> Vec<(Crop, Vec2)> {
    vec![
        // Vivid scarlet poppies — near the dirt lane, fence corners & sunlit clearings
        (Crop::Poppy, Vec2::new(6.8, 4.2)),
        (Crop::Poppy, Vec2::new(7.9, 5.1)),
        (Crop::Poppy, Vec2::new(12.2, 1.5)),
        (Crop::Poppy, Vec2::new(13.6, 2.4)),
        (Crop::Poppy, Vec2::new(-1.8, 11.2)),
        (Crop::Poppy, Vec2::new(3.2, 17.8)),
        (Crop::Poppy, Vec2::new(16.5, -2.2)),
        (Crop::Poppy, Vec2::new(-14.2, 10.5)),
        (Crop::Poppy, Vec2::new(22.5, 4.8)),
        (Crop::Poppy, Vec2::new(-37.5, -2.5)),
        // Fragrant royal lavender — sunny rolling meadows & orchard edges
        (Crop::Lavender, Vec2::new(10.8, -10.5)),
        (Crop::Lavender, Vec2::new(12.4, -11.8)),
        (Crop::Lavender, Vec2::new(15.2, -9.0)),
        (Crop::Lavender, Vec2::new(19.5, -4.5)),
        (Crop::Lavender, Vec2::new(7.5, -16.2)),
        (Crop::Lavender, Vec2::new(17.8, 14.5)),
        (Crop::Lavender, Vec2::new(23.2, 9.8)),
        (Crop::Lavender, Vec2::new(-36.2, -10.5)),
        (Crop::Lavender, Vec2::new(-39.5, 6.2)),
        (Crop::Lavender, Vec2::new(-38.0, 7.8)),
        // Sweet wild strawberries — dappled shade under the big oak & apple blossom trees
        (Crop::Strawberry, Vec2::new(-7.6, 23.2)),
        (Crop::Strawberry, Vec2::new(-2.4, 29.8)),
        (Crop::Strawberry, Vec2::new(-8.8, 28.5)),
        (Crop::Strawberry, Vec2::new(10.0, -13.2)),
        (Crop::Strawberry, Vec2::new(17.2, -6.4)),
        (Crop::Strawberry, Vec2::new(-14.5, -22.2)),
        (Crop::Strawberry, Vec2::new(7.2, 15.2)),
        (Crop::Strawberry, Vec2::new(-15.8, 36.2)),
        (Crop::Strawberry, Vec2::new(-17.2, 55.5)),
        // Enchanted cobalt bluebells — shady river grove & mossy hollows
        (Crop::Bluebell, Vec2::new(-11.2, 32.8)),
        (Crop::Bluebell, Vec2::new(-13.8, 44.5)),
        (Crop::Bluebell, Vec2::new(-18.2, 57.5)),
        (Crop::Bluebell, Vec2::new(-21.5, 62.5)),
        (Crop::Bluebell, Vec2::new(-23.0, 64.0)),
        (Crop::Bluebell, Vec2::new(-33.5, 66.8)),
        (Crop::Bluebell, Vec2::new(-38.2, 74.5)),
        (Crop::Bluebell, Vec2::new(-29.0, 88.2)),
        // Heirloom pumpkins — rich fertile soil along the riverbanks & near mossy boulders
        (Crop::Pumpkin, Vec2::new(-19.6, 1.8)),
        (Crop::Pumpkin, Vec2::new(-20.4, 9.6)),
        (Crop::Pumpkin, Vec2::new(-20.2, -11.8)),
        (Crop::Pumpkin, Vec2::new(-18.8, 21.5)),
        (Crop::Pumpkin, Vec2::new(-21.6, 33.8)),
        (Crop::Pumpkin, Vec2::new(-36.4, -14.2)),
        (Crop::Pumpkin, Vec2::new(-37.2, 13.8)),
        (Crop::Pumpkin, Vec2::new(13.8, 17.2)),
        // Additional clusters along the willow riverbanks, distant hills, and groves
        (Crop::Poppy, Vec2::new(31.0, -12.0)),
        (Crop::Poppy, Vec2::new(42.0, 14.0)),
        (Crop::Poppy, Vec2::new(-48.0, 26.0)),
        (Crop::Poppy, Vec2::new(15.0, -34.0)),
        (Crop::Lavender, Vec2::new(34.0, -24.0)),
        (Crop::Lavender, Vec2::new(46.0, -8.0)),
        (Crop::Lavender, Vec2::new(-52.0, -22.0)),
        (Crop::Lavender, Vec2::new(28.0, 32.0)),
        (Crop::Strawberry, Vec2::new(-20.0, -34.0)),
        (Crop::Strawberry, Vec2::new(-40.5, -24.0)),
        (Crop::Strawberry, Vec2::new(-42.0, 24.0)),
        (Crop::Strawberry, Vec2::new(22.0, -28.0)),
        (Crop::Bluebell, Vec2::new(-21.0, -48.0)),
        (Crop::Bluebell, Vec2::new(-43.0, 48.0)),
        (Crop::Bluebell, Vec2::new(-55.0, 14.0)),
        (Crop::Bluebell, Vec2::new(18.0, 48.0)),
        (Crop::Pumpkin, Vec2::new(-22.5, -28.0)),
        (Crop::Pumpkin, Vec2::new(-39.5, 42.0)),
        (Crop::Pumpkin, Vec2::new(-21.0, 74.0)),
        (Crop::Pumpkin, Vec2::new(38.0, 26.0)),
    ]
}

/// Wild strawberries within `reach` of `p`, east–west and north–south.
pub(crate) fn strawberries_near(p: Vec2, reach: f32) -> Vec<Vec2> {
    static SPOTS: std::sync::OnceLock<Vec<Vec2>> = std::sync::OnceLock::new();
    let spots = SPOTS.get_or_init(|| {
        if removed("wild_plants") || removed(Crop::Strawberry.asset_id()) {
            return vec![];
        }
        wild_plant_spots().into_iter().filter(|(c, _)| *c == Crop::Strawberry).map(|(_, at)| at).collect()
    });
    spots.iter().copied().filter(|s| (*s - p).abs().max_element() < reach).collect()
}

/// Tiny octahedral sparkle mesh for wild forageable plant glints.
pub(crate) fn wild_sparkle_mesh() -> Mesh {
    use bevy::mesh::Indices;
    use bevy::render::render_resource::PrimitiveTopology;
    let r = 0.055_f32;
    let pos = vec![
        [0.0, r * 1.4, 0.0],
        [0.0, -r * 1.4, 0.0],
        [r, 0.0, 0.0],
        [-r, 0.0, 0.0],
        [0.0, 0.0, r],
        [0.0, 0.0, -r],
    ];
    let nrm = vec![
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
    ];
    let idx = vec![0, 4, 2, 0, 2, 5, 0, 5, 3, 0, 3, 4, 1, 2, 4, 1, 5, 2, 1, 3, 5, 1, 4, 3];
    Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::RENDER_WORLD)
        .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, pos)
        .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, nrm)
        .with_inserted_indices(Indices::U32(idx))
}

fn setup_looks(mut commands: Commands, mut meshes: ResMut<Assets<Mesh>>, mut materials: ResMut<Assets<StandardMaterial>>) {
    let meshes_arr = Crop::ALL.map(|c| std::array::from_fn(|s| meshes.add(plant_mesh(c, s))));
    let material = materials.add(StandardMaterial {
        base_color: Color::WHITE,
        perceptual_roughness: 0.80,
        reflectance: 0.24,
        ..default()
    });
    let sparkle_mesh = meshes.add(wild_sparkle_mesh());
    let sparkle_mats: [Handle<StandardMaterial>; Crop::COUNT] = std::array::from_fn(|ci| {
        let col = match Crop::ALL[ci] {
            Crop::Lavender => LinearRgba::new(2.2, 1.3, 3.6, 1.0),
            Crop::Poppy => LinearRgba::new(3.6, 1.1, 0.9, 1.0),
            Crop::Strawberry => LinearRgba::new(3.4, 1.5, 1.8, 1.0),
            Crop::Bluebell => LinearRgba::new(1.0, 2.0, 3.8, 1.0),
            Crop::Pumpkin => LinearRgba::new(3.6, 2.1, 0.6, 1.0),
            _ => LinearRgba::new(3.0, 2.7, 1.4, 1.0),
        };
        materials.add(StandardMaterial {
            base_color: Color::LinearRgba(col),
            unlit: true,
            alpha_mode: AlphaMode::Add,
            ..default()
        })
    });

    let looks = PlantLooks { meshes: meshes_arr, material, sparkle: sparkle_mesh, sparkle_materials: sparkle_mats };
    spawn_wild_plants(&mut commands, &looks, &[]);
    commands.insert_resource(looks);
}

/// Spawn wild discoverable plants across the valley so the player can explore and gather seeds!
/// All but those at the `picked` spots.
pub fn spawn_wild_plants(commands: &mut Commands, looks: &PlantLooks, picked: &[Vec2]) {
    for (i, (crop, xz)) in wild_plant_spots().into_iter().enumerate() {
        if removed("wild_plants") || removed(crop.asset_id()) || picked.iter().any(|p| p.distance(xz) < 0.05) {
            continue;
        }
        let gy = terrain::height(xz);
        let pos = Vec3::new(xz.x, gy, xz.y);
        let yaw = ((pcg(i as u32 * 7919 + 313) >> 8) as f32 / 16_777_216.0) * std::f32::consts::TAU;
        let (radius, height, sparkle_y) = match crop {
            Crop::Pumpkin => (0.55, 0.68, 0.72),
            Crop::Strawberry => (0.48, 0.22, 0.40),
            _ => (0.44, 0.82, 0.88),
        };
        commands
            .spawn((
                WildPlant { crop, pos, radius, height, yaw },
                Mesh3d(looks.meshes[crop.index()][3].clone()),
                MeshMaterial3d(looks.material.clone()),
                Transform::from_translation(pos)
                    .with_rotation(Quat::from_rotation_y(yaw))
                    .with_scale(Vec3::splat(1.18)),
            ))
            .with_children(|p| {
                if removed("plant_sparkles") {
                    return;
                }
                p.spawn((
                    WildSparkle { base_y: sparkle_y, phase: i as f32 * 1.17 },
                    Mesh3d(looks.sparkle.clone()),
                    MeshMaterial3d(looks.sparkle_materials[crop.index()].clone()),
                    Transform::from_xyz(0.0, sparkle_y, 0.0),
                    bevy::light::NotShadowCaster,
                    bevy::light::NotShadowReceiver,
                ));
            });
    }
}

/// Keep wild plants gently swaying in the breeze, seated on live voxel ground,
/// and animate their floating botanical sparkles so they catch the eye!
fn animate_wild_plants(
    time: Res<Time>,
    voxels: Option<Res<VoxelWorld>>,
    mut q: Query<(&mut WildPlant, &mut Transform), Without<WildSparkle>>,
    mut sparkles: Query<(&WildSparkle, &mut Transform), Without<WildPlant>>,
) {
    let now = time.elapsed_secs();
    let check_floor = voxels.as_ref().is_some_and(|v| v.is_changed());
    for (mut wp, mut t) in &mut q {
        if check_floor {
            if let Some(vw) = &voxels {
                let fy = vw.floor_at(wp.pos.xz(), wp.pos.y + 0.25);
                if (fy - wp.pos.y).abs() < 0.8 {
                    wp.pos.y = fy;
                    t.translation.y = fy;
                }
            }
        }
        let sway = (now * 1.4 + wp.pos.x * 0.6 + wp.pos.z * 0.4).sin() * 0.035;
        t.rotation = Quat::from_rotation_y(wp.yaw) * Quat::from_rotation_z(sway);
    }
    for (sp, mut t) in &mut sparkles {
        let bob = (now * 2.2 + sp.phase).sin() * 0.10;
        // a glint now and then, not a lamp: each plant catches the light in turn
        let pulse = 0.65 * (now * 0.9 + sp.phase).sin().max(0.0).powi(10);
        t.translation.y = sp.base_y + bob;
        t.rotation = Quat::from_rotation_y(now * 1.8 + sp.phase);
        t.scale = Vec3::splat(pulse);
    }
}

/// Start the uproot-and-fly animation when a wild plant is foraged!
pub fn uproot_wild(commands: &mut Commands, entity: Entity, from: Vec3) {
    commands
        .entity(entity)
        .remove::<WildPlant>()
        .insert(Uprooted { t: 0.0, from, scale: 1.0 });
}

/// How long newly sown seed takes to fall before the sprout shows.
pub const SEED_FALL: f32 = 0.35;

/// Overshoot and settle: 0 → 1 with a little bounce.
fn pop(t: f32) -> f32 {
    if t <= 0.0 {
        return 0.0;
    }
    if t >= 1.0 {
        return 1.0;
    }
    let c = 2.2;
    let u = t - 1.0;
    1.0 + (c + 1.0) * u * u * u + c * u * u
}

/// Spawn, restage and pull up plant entities to match the field.
#[allow(clippy::type_complexity)]
fn sync_plants(
    mut commands: Commands,
    field: Res<Field>,
    looks: Res<PlantLooks>,
    voxels: Option<Res<VoxelWorld>>,
    fx: Option<Res<Fx>>,
    time: Res<Time>,
    mut plants: Query<(Entity, &mut Plant, &mut Mesh3d, &mut Transform)>,
    mut seen: Local<HashSet<IVec3>>,
) {
    let now = time.elapsed_secs();
    seen.clear();
    for (e, mut plant, mut mesh, mut t) in &mut plants {
        let Some(g) = field.plants.get(&plant.vox) else {
            // harvested: up it comes, in a shower of soil
            commands.entity(e).remove::<Plant>().insert(Uprooted { t: 0.0, from: t.translation, scale: t.scale.x });
            if let Some(fx) = &fx {
                let at = t.translation + Vec3::Y * 0.05;
                burst(&mut commands, fx, at, Spray::Soil, 10, Vec3::Y, 1.6);
                if plant.crop == Crop::Sunflower {
                    burst(&mut commands, fx, at + Vec3::Y * 1.8, Spray::Petal, 8, Vec3::Y, 1.0);
                }
            }
            continue;
        };
        seen.insert(plant.vox);
        let stage = g.stage();
        if stage != plant.stage {
            plant.stage = stage;
            mesh.0 = looks.meshes[g.crop.index()][stage].clone();
            // a little jump as it comes into its next stage
            plant.born = now - SEED_FALL - 0.25;
        }
        // Keep plant anchored cleanly on top of the exact voxel it grows out of
        let base_pos = vox_top_center(plant.vox);
        if let Some(vw) = &voxels {
            if vw.is_loaded(plant.vox) && !vw.get(plant.vox).mat().is_solid() {
                t.translation.y = vw.floor_at(base_pos.xz(), base_pos.y + 0.15);
            } else {
                t.translation.y = base_pos.y;
            }
        }
        // grow a little within each stage, and stir in the breeze
        let k = (g.age / g.crop.grow_time() * 3.0).fract();
        let s = if stage == 3 { 1.12 } else { 0.85 + 0.27 * k };
        let popped = pop((now - plant.born - SEED_FALL) / 0.45);
        t.scale = Vec3::splat(s * popped.max(0.001));
        let sway = (now * 1.3 + base_pos.x * 0.7 + base_pos.z * 0.3).sin() * 0.03;
        let yaw = (pcg((plant.vox.x as u32).wrapping_mul(7919) ^ (plant.vox.z as u32).wrapping_mul(104729)) >> 8) as f32 / 16777216.0;
        // sunflowers keep facing east; radishes any way at all
        let yaw = if g.crop == Crop::Sunflower { (yaw - 0.5) * 0.6 } else { yaw * std::f32::consts::TAU };
        t.rotation = Quat::from_rotation_y(yaw) * Quat::from_rotation_z(sway);
    }
    for (&vox, g) in &field.plants {
        if seen.contains(&vox) {
            continue;
        }
        let mut pos = vox_top_center(vox);
        if let Some(vw) = &voxels {
            if vw.is_loaded(vox) && !vw.get(vox).mat().is_solid() {
                pos.y = vw.floor_at(pos.xz(), pos.y + 0.15);
            }
        }
        // only just sown: it pops up once the seed's landed
        let born = if g.age < 0.5 { now } else { -100.0 };
        commands.spawn((
            Plant { vox, stage: g.stage(), crop: g.crop, born },
            Mesh3d(looks.meshes[g.crop.index()][g.stage()].clone()),
            MeshMaterial3d(looks.material.clone()),
            Transform::from_translation(pos).with_scale(Vec3::splat(0.001)),
        ));
    }
}

/// Pulled-up plants: up out of the ground with a twist, then off toward you.
fn fly_uprooted(mut commands: Commands, time: Res<Time>, cameras: Query<&GlobalTransform, With<Camera3d>>, mut q: Query<(Entity, &mut Uprooted, &mut Transform)>) {
    let Some(cam) = cameras.iter().next() else { return };
    let to = cam.translation() - Vec3::Y * 0.5 + cam.forward().as_vec3() * 0.3;
    let dt = time.delta_secs();
    for (e, mut u, mut t) in &mut q {
        u.t += dt;
        let up = (u.t / 0.3).min(1.0);
        let rise = u.from + Vec3::Y * (0.4 * (1.0 - (1.0 - up) * (1.0 - up)));
        let fly = ((u.t - 0.3) / 0.3).clamp(0.0, 1.0);
        let k = fly * fly;
        t.translation = rise.lerp(to, k);
        t.rotate_y(dt * 6.0);
        t.scale = Vec3::splat(u.scale * (1.0 - 0.85 * k));
        if u.t > 0.6 {
            commands.entity(e).despawn();
        }
    }
}

fn grow(mut field: ResMut<Field>, voxels: Option<Res<VoxelWorld>>, time: Res<Time>, tod: Option<Res<crate::light::TimeOfDay>>) {
    let speed = tod.map(|t| if t.paused { 0.0 } else { t.time_speed.max(1.0) }).unwrap_or(1.0);
    let base_dt = time.delta_secs() * speed;
    for (&vox, p) in field.plants.iter_mut() {
        let mut mult = 1.0;
        if let Some(vw) = &voxels {
            if vw.get(vox).mat() == Mat::WetSoil {
                mult = 2.2;
            }
        }
        p.age += base_dt * mult;
    }
}

/// A plot already dug and sown, at every stage, for the headless renders.
pub fn demo(field: &mut Field) {
    for z in -6..-1 {
        for x in -12..-4 {
            let cell = IVec2::new(x, z);
            field.tilled.insert(cell);
            field.dirty.push((cell, 1.0, 0.0));
            let crop = match z {
                -6 => Crop::Sunflower,
                -5 => if x % 2 == 0 { Crop::Lavender } else { Crop::Poppy },
                -4 => Crop::Radish,
                -3 => if x % 2 == 0 { Crop::Strawberry } else { Crop::Bluebell },
                _ => Crop::Pumpkin,
            };
            let k = ((x + 12) as f32 / 7.0).min(1.0);
            if ((z + x) % 3 != 0 || crop == Crop::Sunflower) && !removed(crop.asset_id()) {
                let p = cell.as_vec2() + 0.5;
                let top_vy = (terrain::height(p) * VOX_PER_M).floor() as i32;
                let vox = IVec3::new((p.x * VOX_PER_M).floor() as i32, top_vy, (p.y * VOX_PER_M).floor() as i32);
                field.plants.insert(vox, Growing { crop, age: crop.grow_time() * (0.1 + 1.0 * k) });
            }
        }
    }
}

fn make_field_map(images: &mut Assets<Image>) -> Handle<Image> {
    let mut image = Image::new_fill(
        Extent3d { width: FIELD as u32, height: FIELD as u32, depth_or_array_layers: 1 },
        TextureDimension::D2,
        &[0, 0],
        TextureFormat::Rg8Unorm,
        RenderAssetUsages::default(),
    );
    // the grass kept short under the table, so it doesn't come up through it
    if let Some(data) = image.data.as_mut() {
        for y in 0..FIELD {
            for x in 0..FIELD {
                let c = IVec2::new(x, y) + FIELD_ORIGIN;
                let p = c.as_vec2() + 0.5;
                if under_table(p) {
                    data[2 * (y * FIELD + x) as usize + 1] = 255;
                }
            }
        }
    }
    images.add(image)
}

pub struct CropsPlugin {
    pub demo: bool,
}

impl Plugin for CropsPlugin {
    fn build(&self, app: &mut App) {
        let image = make_field_map(&mut app.world_mut().resource_mut::<Assets<Image>>());
        let mut field = Field::default();
        if self.demo {
            demo(&mut field);
        }
        app.insert_resource(FieldMap { image })
            .insert_resource(field)
            .add_plugins(ExtractResourcePlugin::<FieldMap>::default())
            .add_systems(Startup, setup_looks)
            .add_systems(Update, (grow, sync_plants, animate_wild_plants, fly_uprooted, update_field_map).chain());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A dry, level cell near the yard.
    fn dry_cell() -> IVec2 {
        (-10..10).flat_map(|x| (-10..10).map(move |z| IVec2::new(x, z))).find(|c| diggable(*c)).unwrap()
    }

    fn holding(items: &[(Item, u32)]) -> Inventory {
        let mut inv = Inventory::default();
        for (i, n) in items {
            inv.add(*i, *n);
        }
        inv
    }

    #[test]
    fn dig_sow_grow_harvest() {
        let mut f = Field::default();
        let v = IVec3::new(10, 4, 10);
        let mut inv = holding(&[(Item::Hoe, 1), (Item::Seeds(Crop::Radish), 3)]);
        inv.selected = 1;
        assert_eq!(f.voxel_action(v, false, inv.held().map(|s| s.item)), Action::TillFirst);
        assert_eq!(f.voxel_action(v, true, inv.held().map(|s| s.item)), Action::Sow(Crop::Radish));
        assert_eq!(f.sow_voxel(v, &mut inv), Some(Crop::Radish));
        assert_eq!(inv.count(Item::Seeds(Crop::Radish)), 2);
        assert!(matches!(f.voxel_action(v, true, inv.held().map(|s| s.item)), Action::Wait(Crop::Radish, 0)));
        f.grow(Crop::Radish.grow_time() * 0.5);
        assert_eq!(f.plants[&v].stage(), 1);
        f.grow(Crop::Radish.grow_time());
        // anything in hand will do for a harvest
        inv.selected = 5;
        assert_eq!(f.voxel_action(v, true, inv.held().map(|s| s.item)), Action::Harvest(Crop::Radish));
        let got = f.harvest_voxel(v, &mut inv).unwrap();
        assert_eq!(got.crop, Crop::Radish);
        assert_eq!(inv.count(Item::Produce(Crop::Radish)), 1);
        assert!(inv.count(Item::Seeds(Crop::Radish)) >= 3, "a radish gives back at least the seed it took");
        assert_eq!(got.spilled, [0, 0]);
        assert!(!f.plants.contains_key(&v));
    }

    #[test]
    fn adjacent_individual_voxels_can_each_grow_a_seed() {
        let mut f = Field::default();
        let v1 = IVec3::new(16, 4, 16);
        let v2 = IVec3::new(17, 4, 16); // next voxel inside the same 1 m cell
        let mut inv = holding(&[(Item::Seeds(Crop::Radish), 2)]);
        assert_eq!(f.sow_voxel(v1, &mut inv), Some(Crop::Radish));
        assert_eq!(f.voxel_action(v2, true, inv.held().map(|s| s.item)), Action::Sow(Crop::Radish));
        assert_eq!(f.sow_voxel(v2, &mut inv), Some(Crop::Radish));
        assert_eq!(f.plants.len(), 2);
        assert!(inv.held().is_none());
    }

    #[test]
    fn sunflowers_multiply_seed() {
        let mut f = Field::default();
        let v = IVec3::new(12, 4, 12);
        let mut inv = holding(&[(Item::Seeds(Crop::Sunflower), 1)]);
        assert_eq!(f.sow_voxel(v, &mut inv), Some(Crop::Sunflower));
        assert!(inv.held().is_none(), "the last seed is gone from the hand");
        f.grow(Crop::Sunflower.grow_time());
        assert!(f.harvest_voxel(v, &mut inv).is_some());
        assert!(inv.count(Item::Seeds(Crop::Sunflower)) >= 3);
    }

    #[test]
    fn no_digging_in_the_river_under_the_table_or_off_the_map() {
        let z = 0.0;
        let in_river = IVec2::new(terrain::river_x(z).floor() as i32, z as i32);
        assert!(!diggable(in_river));
        assert!(!diggable(IVec2::new(500, 0)));
        assert!(!diggable(crate::items::TABLE_AT.floor().as_ivec2()));
    }

    #[test]
    fn empty_hands_do_nothing_to_grass() {
        let f = Field::default();
        assert_eq!(f.action(dry_cell(), None), Action::Nothing);
        assert_eq!(f.action(dry_cell(), Some(Item::Produce(Crop::Radish))), Action::Nothing);
    }

    #[test]
    fn digging_turns_over_in_a_moment() {
        let mut f = Field::default();
        let c = dry_cell();
        f.till(c);
        f.dig(DIG_TIME * 0.5);
        assert!((f.digging[&c] - 0.5).abs() < 1e-3);
        f.dig(DIG_TIME);
        assert!(!f.digging.contains_key(&c));
        assert!(f.dirty.iter().any(|d| d.0 == c && d.1 == 1.0));
    }

    #[test]
    fn harvest_spills_when_full() {
        let mut f = Field::default();
        let v = IVec3::new(8, 4, 8);
        f.plants.insert(v, Growing { crop: Crop::Radish, age: 1e4 });
        let mut inv = Inventory::default();
        for _ in 0..crate::items::TOTAL_SLOTS {
            inv.add(Item::Hoe, 1);
        }
        let got = f.harvest_voxel(v, &mut inv).unwrap();
        assert_eq!(got.spilled, [1, got.seeds]);
    }
}
