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

use crate::farm::{Builder, PLAIN, Weathered, Wear, srgb};
use crate::hands::{Fx, Spray, burst};
use crate::items::{Inventory, Item, under_table};
use crate::terrain::{self, RIVER_HALF, pcg};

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
}

impl Crop {
    pub fn index(self) -> usize {
        self as usize
    }

    pub fn name(self) -> &'static str {
        match self {
            Crop::Radish => "radish",
            Crop::Sunflower => "sunflower",
        }
    }

    /// Seconds from sowing to ripe.
    pub fn grow_time(self) -> f32 {
        match self {
            Crop::Radish => 60.0,
            Crop::Sunflower => 150.0,
        }
    }

    /// Seeds back from one ripe plant: a range, picked by a roll in [0, 1).
    fn seed_yield(self, roll: f32) -> u32 {
        match self {
            Crop::Radish => 1 + (roll * 2.0) as u32,
            Crop::Sunflower => 3 + (roll * 3.0) as u32,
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
            Action::Till => "click: dig".into(),
            Action::Sow(c) => format!("click: sow {}", c.name()),
            Action::Harvest(c) => format!("ripe {} - click to harvest", c.name()),
            Action::Wait(c, pct) => format!("{} growing, {pct}%", c.name()),
            Action::AlreadyTilled => "tilled ground".into(),
            Action::TillFirst => "dig the ground first".into(),
            Action::CantDig => "can't dig here".into(),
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
    pub plants: HashMap<IVec2, Growing>,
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

    /// What using `held` on a cell would do.
    pub fn action(&self, cell: IVec2, held: Option<Item>) -> Action {
        if let Some(p) = self.plants.get(&cell) {
            return if p.ripe() { Action::Harvest(p.crop) } else { Action::Wait(p.crop, (100.0 * p.age / p.crop.grow_time()) as u32) };
        }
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

    /// Start turning a cell over.
    pub fn till(&mut self, cell: IVec2) {
        if self.tilled.insert(cell) {
            self.digging.insert(cell, 0.0);
        }
    }

    /// Use what's in your hand on a cell (or harvest it): seeds come out of
    /// the hand, a harvest goes into the pack. Says what happened.
    pub fn work(&mut self, cell: IVec2, inv: &mut Inventory) -> (Action, Option<Yield>) {
        let a = self.action(cell, inv.held().map(|s| s.item));
        let mut got = None;
        match a {
            Action::Till => self.till(cell),
            Action::Sow(c) => {
                if inv.take_held(1).is_some() {
                    self.plants.insert(cell, Growing { crop: c, age: 0.0 });
                }
            }
            Action::Harvest(c) => {
                self.plants.remove(&cell);
                let roll = self.roll();
                let seeds = c.seed_yield(roll);
                let spilled = [inv.add(Item::Produce(c), 1), inv.add(Item::Seeds(c), seeds)];
                got = Some(Yield { crop: c, seeds, spilled });
            }
            _ => {}
        }
        (a, got)
    }

    pub fn grow(&mut self, dt: f32) {
        for p in self.plants.values_mut() {
            p.age += dt;
        }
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
struct PlantLooks {
    meshes: [[Handle<Mesh>; STAGES]; 2],
    material: Handle<Weathered>,
}

/// A plant's look, kept in step with its growth.
#[derive(Component)]
struct Plant {
    cell: IVec2,
    stage: usize,
    crop: Crop,
    /// when it appeared, for the sprout's pop up out of the soil
    born: f32,
}

/// A harvested plant pulled up and flying to you.
#[derive(Component)]
struct Uprooted {
    t: f32,
    from: Vec3,
    scale: f32,
}

fn radish(stage: usize) -> Mesh {
    let mut b = Builder::new(11 + stage as u32);
    let leaf_dark = srgb(0.20, 0.42, 0.12);
    let leaf_light = srgb(0.40, 0.66, 0.20);
    let (n, len, width) = [(2, 0.035, 0.03), (4, 0.10, 0.05), (6, 0.17, 0.075), (7, 0.22, 0.09)][stage];
    for i in 0..n {
        let a = i as f32 / n as f32 * std::f32::consts::TAU + b.range(-0.3, 0.3);
        let dir = Vec3::new(a.cos(), 0.0, a.sin());
        let tip = b.tint(leaf_light, 0.2);
        let len = len * b.range(0.8, 1.15);
        b.leaf(Vec3::Y * 0.01, dir, Vec3::Y, len, width, 1.1, 0.7, leaf_dark, tip);
    }
    if stage >= 2 {
        // the root's red shoulder, pushing up out of the soil
        let r = if stage == 3 { 0.05 } else { 0.03 };
        b.blob(PLAIN, Vec3::Y * (r * 0.3), Vec3::new(r, r * 0.9, r), 10, 7, srgb(0.82, 0.12, 0.26), Vec3::ZERO, 0.05, 0.15);
    }
    b.geo[PLAIN].mesh()
}

fn sunflower(stage: usize) -> Mesh {
    let mut b = Builder::new(23 + stage as u32);
    let stem = srgb(0.30, 0.48, 0.14);
    let leaf_dark = srgb(0.16, 0.36, 0.10);
    let leaf_light = srgb(0.32, 0.56, 0.16);
    let height = [0.06, 0.5, 1.5, 2.0][stage];
    let lean = Vec3::new(0.04, 1.0, 0.02).normalize();
    if stage == 0 {
        b.cylinder(PLAIN, Vec3::ZERO, Vec3::Y, 0.008, 0.006, height, 5, stem, false);
        for s in [-1.0f32, 1.0] {
            b.leaf(Vec3::Y * height, Vec3::new(s, 0.0, 0.0), Vec3::Y, 0.05, 0.035, 0.6, 0.4, leaf_dark, leaf_light);
        }
        return b.geo[PLAIN].mesh();
    }
    let r = [0.0, 0.012, 0.022, 0.028][stage];
    b.cylinder(PLAIN, Vec3::NEG_Y * 0.05, lean, r * 1.2, r * 0.8, height + 0.05, 7, stem, true);
    let top = lean * height;
    // big rough leaves up the stem, in pairs turning round it
    let pairs = [0, 2, 4, 5][stage];
    for k in 0..pairs {
        let t = 0.15 + 0.75 * k as f32 / pairs.max(1) as f32;
        for s in [0.0f32, std::f32::consts::PI] {
            let a = k as f32 * 1.7 + s + b.range(-0.2, 0.2);
            let dir = Vec3::new(a.cos(), -0.1, a.sin()).normalize();
            let size = [0.0, 0.16, 0.26, 0.28][stage] * (1.1 - 0.4 * t);
            let tip = b.tint(leaf_light, 0.15);
            b.leaf(lean * height * t, dir, Vec3::Y, size, size * 0.75, 0.5, 0.9, leaf_dark, tip);
        }
    }
    match stage {
        2 => {
            // a closed green bud
            b.blob(PLAIN, top, Vec3::splat(0.06), 9, 6, srgb(0.26, 0.44, 0.14), top - Vec3::Y * 0.1, 0.15, 0.3);
        }
        3 => {
            // the flower: a dark seed disc ringed with petals, facing east and a little down
            let face = Vec3::new(1.0, -0.35, 0.0).normalize();
            let (u, v) = face.any_orthonormal_pair();
            let centre = top + face * 0.06;
            b.cylinder(PLAIN, centre - face * 0.05, face, 0.13, 0.17, 0.05, 20, srgb(0.36, 0.22, 0.10), true);
            b.blob(PLAIN, centre + face * 0.005, Vec3::new(0.045, 0.15, 0.15), 14, 6, srgb(0.24, 0.14, 0.07), centre - face, 0.04, 0.6);
            let petals = 26;
            for i in 0..petals {
                let a = i as f32 / petals as f32 * std::f32::consts::TAU + if i % 2 == 0 { 0.0 } else { 0.12 };
                let dir = u * a.cos() + v * a.sin();
                let gold = b.tint(srgb(1.0, 0.78, 0.08), 0.12);
                let back = if i % 2 == 0 { 0.0 } else { -0.01 };
                let len = b.range(0.13, 0.17);
                b.leaf(centre + dir * 0.15 + face * back, dir, face, len, 0.055, 0.25, 0.35, srgb(0.95, 0.62, 0.05), gold);
            }
            // green bracts behind
            for i in 0..12 {
                let a = i as f32 / 12.0 * std::f32::consts::TAU + 0.2;
                let dir = (u * a.cos() + v * a.sin() - face * 0.4).normalize();
                b.leaf(centre - face * 0.03 + dir * 0.12, dir, face, 0.07, 0.04, 0.0, 0.3, leaf_dark, leaf_light);
            }
        }
        _ => {}
    }
    b.geo[PLAIN].mesh()
}


fn setup_looks(mut commands: Commands, mut meshes: ResMut<Assets<Mesh>>, mut materials: ResMut<Assets<Weathered>>) {
    let meshes = [
        std::array::from_fn(|s| meshes.add(radish(s))),
        std::array::from_fn(|s| meshes.add(sunflower(s))),
    ];
    let material = materials.add(bevy::pbr::ExtendedMaterial {
        base: StandardMaterial { perceptual_roughness: 0.8, reflectance: 0.3, double_sided: true, cull_mode: None, ..default() },
        extension: Wear { kind: Vec4::new(PLAIN as f32, 0.0, 0.0, 0.0) },
    });
    commands.insert_resource(PlantLooks { meshes, material });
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
    fx: Option<Res<Fx>>,
    time: Res<Time>,
    mut plants: Query<(Entity, &mut Plant, &mut Mesh3d, &mut Transform)>,
) {
    let now = time.elapsed_secs();
    let mut seen = HashSet::new();
    for (e, mut plant, mut mesh, mut t) in &mut plants {
        let Some(g) = field.plants.get(&plant.cell) else {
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
        seen.insert(plant.cell);
        let stage = g.stage();
        if stage != plant.stage {
            plant.stage = stage;
            mesh.0 = looks.meshes[g.crop.index()][stage].clone();
            // a little jump as it comes into its next stage
            plant.born = now - SEED_FALL - 0.25;
        }
        // grow a little within each stage, and stir in the breeze
        let k = (g.age / g.crop.grow_time() * 3.0).fract();
        let s = if stage == 3 { 1.0 } else { 0.8 + 0.25 * k };
        let popped = pop((now - plant.born - SEED_FALL) / 0.45);
        t.scale = Vec3::splat(s * popped.max(0.001));
        let cell = plant.cell.as_vec2();
        let sway = (now * 1.3 + cell.x * 0.7 + cell.y * 0.3).sin() * 0.03;
        let yaw = (pcg((plant.cell.x as u32).wrapping_mul(7919) ^ plant.cell.y as u32) >> 8) as f32 / 16777216.0;
        // sunflowers keep facing east; radishes any way at all
        let yaw = if g.crop == Crop::Sunflower { (yaw - 0.5) * 0.6 } else { yaw * std::f32::consts::TAU };
        t.rotation = Quat::from_rotation_y(yaw) * Quat::from_rotation_z(sway);
    }
    for (cell, g) in &field.plants {
        if seen.contains(cell) {
            continue;
        }
        let p = cell.as_vec2() + 0.5;
        // only just sown: it pops up once the seed's landed
        let born = if g.age < 0.5 { now } else { -100.0 };
        commands.spawn((
            Plant { cell: *cell, stage: g.stage(), crop: g.crop, born },
            Mesh3d(looks.meshes[g.crop.index()][g.stage()].clone()),
            MeshMaterial3d(looks.material.clone()),
            Transform::from_translation(Vec3::new(p.x, terrain::height(p), p.y)).with_scale(Vec3::splat(0.001)),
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

fn grow(mut field: ResMut<Field>, time: Res<Time>, keys: Option<Res<ButtonInput<KeyCode>>>) {
    let fast = keys.is_some_and(|k| k.pressed(KeyCode::KeyT));
    field.grow(time.delta_secs() * if fast { 25.0 } else { 1.0 });
}

/// A plot already dug and sown, at every stage, for the headless renders.
pub fn demo(field: &mut Field) {
    for z in -6..-1 {
        for x in -12..-4 {
            let cell = IVec2::new(x, z);
            field.tilled.insert(cell);
            field.dirty.push((cell, 1.0, 0.0));
            let crop = if z <= -5 { Crop::Sunflower } else { Crop::Radish };
            let k = ((x + 12) as f32 / 7.0).min(1.0);
            if (z + x) % 3 != 0 || crop == Crop::Sunflower {
                field.plants.insert(cell, Growing { crop, age: crop.grow_time() * (0.1 + 1.0 * k) });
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
            .add_systems(Update, (grow, sync_plants, fly_uprooted, update_field_map).chain());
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
        let c = dry_cell();
        let mut inv = holding(&[(Item::Hoe, 1), (Item::Seeds(Crop::Radish), 3)]);
        inv.selected = 1;
        assert_eq!(f.work(c, &mut inv).0, Action::TillFirst);
        inv.selected = 0;
        assert_eq!(f.work(c, &mut inv).0, Action::Till);
        assert_eq!(f.work(c, &mut inv).0, Action::AlreadyTilled);
        inv.selected = 1;
        assert_eq!(f.work(c, &mut inv).0, Action::Sow(Crop::Radish));
        assert_eq!(inv.count(Item::Seeds(Crop::Radish)), 2);
        assert!(matches!(f.work(c, &mut inv).0, Action::Wait(Crop::Radish, 0)));
        f.grow(Crop::Radish.grow_time() * 0.5);
        assert_eq!(f.plants[&c].stage(), 1);
        f.grow(Crop::Radish.grow_time());
        // anything in hand will do for a harvest
        inv.selected = 5;
        let (a, got) = f.work(c, &mut inv);
        assert_eq!(a, Action::Harvest(Crop::Radish));
        assert_eq!(inv.count(Item::Produce(Crop::Radish)), 1);
        assert!(inv.count(Item::Seeds(Crop::Radish)) >= 3, "a radish gives back at least the seed it took");
        assert_eq!(got.unwrap().spilled, [0, 0]);
        // the ground stays dug, ready to sow again
        assert!(f.tilled.contains(&c) && !f.plants.contains_key(&c));
    }

    #[test]
    fn sunflowers_multiply_seed() {
        let mut f = Field::default();
        let c = dry_cell();
        f.till(c);
        let mut inv = holding(&[(Item::Seeds(Crop::Sunflower), 1)]);
        f.work(c, &mut inv);
        assert!(inv.held().is_none(), "the last seed is gone from the hand");
        f.grow(Crop::Sunflower.grow_time());
        f.work(c, &mut inv);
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
        let c = dry_cell();
        f.till(c);
        f.plants.insert(c, Growing { crop: Crop::Radish, age: 1e4 });
        let mut inv = Inventory::default();
        for _ in 0..crate::items::HOTBAR {
            inv.add(Item::Hoe, 1);
        }
        let (_, got) = f.work(c, &mut inv);
        let got = got.unwrap();
        assert_eq!(got.spilled, [1, got.seeds]);
    }
}
