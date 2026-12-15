//! Farming: dig the ground with the hoe, sow seeds in the tilled soil, watch
//! them come up, and harvest them when they're ripe for food and more seed.
//!
//! Controls (with the mouse captured)
//!   1 ............ hoe           2 / 3 ...... radish / sunflower seeds
//!   click ........ use it on the patch of ground you're looking at, or
//!                  harvest the ripe plant there
//!   T (hold) ..... let time pass quickly
//!
//! The land is a grid of 1 m cells. What has been tilled lives in `Field`,
//! and is mirrored into a small texture (`FieldMap`) that the grass and the
//! ground read on the GPU: no grass grows on tilled cells, and the ground
//! there shows dug, furrowed earth.

use bevy::{
    asset::RenderAssetUsages,
    platform::collections::{HashMap, HashSet},
    prelude::*,
    render::{
        RenderApp,
        extract_resource::{ExtractResource, ExtractResourcePlugin},
        render_resource::{Extent3d, TextureDimension, TextureFormat},
    },
    window::{CursorGrabMode, CursorOptions},
};

use crate::farm::{Builder, PLAIN, Weathered, Wear, srgb};
use crate::terrain::{self, RIVER_HALF, pcg};

/// The field map: cells across, and the cell at its corner (mirrored in world.wgsl).
pub const FIELD: i32 = 128;
pub const FIELD_ORIGIN: IVec2 = IVec2::new(-64, -64);
/// How far away you can work the ground, from your eye.
const REACH: f32 = 4.5;
const STAGES: usize = 4;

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

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Tool {
    Hoe,
    Seeds(Crop),
}

impl Tool {
    const ALL: [Tool; 3] = [Tool::Hoe, Tool::Seeds(Crop::Radish), Tool::Seeds(Crop::Sunflower)];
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

/// What a click on a cell would do.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Action {
    Till,
    Sow(Crop),
    Harvest(Crop),
    /// a growing plant: how far along, in percent
    Wait(Crop, u32),
    AlreadyTilled,
    TillFirst,
    NoSeeds(Crop),
    CantDig,
}

impl Action {
    fn describe(self) -> String {
        match self {
            Action::Till => "click: dig".into(),
            Action::Sow(c) => format!("click: sow {}", c.name()),
            Action::Harvest(c) => format!("ripe {} - click to harvest", c.name()),
            Action::Wait(c, pct) => format!("{} growing, {pct}%", c.name()),
            Action::AlreadyTilled => "tilled ground".into(),
            Action::TillFirst => "dig the ground first".into(),
            Action::NoSeeds(c) => format!("no {} seeds left", c.name()),
            Action::CantDig => "can't dig here".into(),
        }
    }

    fn doable(self) -> bool {
        matches!(self, Action::Till | Action::Sow(_) | Action::Harvest(_))
    }
}

/// The farm's land and stores.
#[derive(Resource)]
pub struct Field {
    pub tool: Tool,
    pub seeds: [u32; 2],
    pub produce: [u32; 2],
    pub tilled: HashSet<IVec2>,
    pub plants: HashMap<IVec2, Growing>,
    /// the cell being looked at, and what clicking would do there
    pub target: Option<(IVec2, Action)>,
    /// tilled cells not yet copied into the field map
    dirty: Vec<IVec2>,
    rolls: u32,
}

impl Default for Field {
    fn default() -> Self {
        Field {
            tool: Tool::Hoe,
            seeds: [6, 3],
            produce: [0, 0],
            tilled: HashSet::new(),
            plants: HashMap::new(),
            target: None,
            dirty: vec![],
            rolls: 1,
        }
    }
}

/// Can this cell be dug? On the field map, out of the water, not too steep.
pub fn diggable(cell: IVec2) -> bool {
    let k = cell - FIELD_ORIGIN;
    if k.x < 0 || k.y < 0 || k.x >= FIELD || k.y >= FIELD {
        return false;
    }
    let c = cell.as_vec2() + 0.5;
    if terrain::river_dist(c) < RIVER_HALF + 1.5 {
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

    /// What using the current tool on a cell would do.
    pub fn action(&self, cell: IVec2) -> Action {
        if let Some(p) = self.plants.get(&cell) {
            return if p.ripe() { Action::Harvest(p.crop) } else { Action::Wait(p.crop, (100.0 * p.age / p.crop.grow_time()) as u32) };
        }
        match self.tool {
            Tool::Hoe if self.tilled.contains(&cell) => Action::AlreadyTilled,
            Tool::Hoe if diggable(cell) => Action::Till,
            Tool::Hoe => Action::CantDig,
            Tool::Seeds(_) if !self.tilled.contains(&cell) => Action::TillFirst,
            Tool::Seeds(c) if self.seeds[c.index()] == 0 => Action::NoSeeds(c),
            Tool::Seeds(c) => Action::Sow(c),
        }
    }

    /// Use the current tool on a cell (or harvest it); says what happened.
    pub fn work(&mut self, cell: IVec2) -> Action {
        let a = self.action(cell);
        match a {
            Action::Till => {
                self.tilled.insert(cell);
                self.dirty.push(cell);
            }
            Action::Sow(c) => {
                self.seeds[c.index()] -= 1;
                self.plants.insert(cell, Growing { crop: c, age: 0.0 });
            }
            Action::Harvest(c) => {
                self.plants.remove(&cell);
                let roll = self.roll();
                self.seeds[c.index()] += c.seed_yield(roll);
                self.produce[c.index()] += 1;
            }
            _ => {}
        }
        a
    }

    pub fn grow(&mut self, dt: f32) {
        for p in self.plants.values_mut() {
            p.age += dt;
        }
    }
}

// ---------------------------------------------------------------------------
// The field map, on the GPU
// ---------------------------------------------------------------------------

/// The tilled cells as a texture: one byte per cell, 255 where dug.
#[derive(Resource, Clone, ExtractResource)]
#[extract_app(RenderApp)]
pub struct FieldMap {
    pub image: Handle<Image>,
}

fn update_field_map(mut field: ResMut<Field>, map: Res<FieldMap>, mut images: ResMut<Assets<Image>>) {
    if field.dirty.is_empty() {
        return;
    }
    let Some(mut image) = images.get_mut(&map.image) else { return };
    if let Some(data) = image.data.as_mut() {
        for cell in field.dirty.drain(..) {
            let k = cell - FIELD_ORIGIN;
            data[(k.y * FIELD + k.x) as usize] = 255;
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

/// Spawn, restage and remove plant entities to match the field.
fn sync_plants(mut commands: Commands, field: Res<Field>, looks: Res<PlantLooks>, time: Res<Time>, mut plants: Query<(Entity, &mut Plant, &mut Mesh3d, &mut Transform)>) {
    let mut seen = HashSet::new();
    for (e, mut plant, mut mesh, mut t) in &mut plants {
        let Some(g) = field.plants.get(&plant.cell) else {
            commands.entity(e).despawn();
            continue;
        };
        seen.insert(plant.cell);
        let stage = g.stage();
        if stage != plant.stage {
            plant.stage = stage;
            mesh.0 = looks.meshes[g.crop.index()][stage].clone();
        }
        // grow a little within each stage, and stir in the breeze
        let k = (g.age / g.crop.grow_time() * 3.0).fract();
        let s = if stage == 3 { 1.0 } else { 0.8 + 0.25 * k };
        t.scale = Vec3::splat(s);
        let cell = plant.cell.as_vec2();
        let sway = (time.elapsed_secs() * 1.3 + cell.x * 0.7 + cell.y * 0.3).sin() * 0.03;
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
        commands.spawn((
            Plant { cell: *cell, stage: g.stage() },
            Mesh3d(looks.meshes[g.crop.index()][g.stage()].clone()),
            MeshMaterial3d(looks.material.clone()),
            Transform::from_translation(Vec3::new(p.x, terrain::height(p), p.y)),
        ));
    }
}

// ---------------------------------------------------------------------------
// Playing
// ---------------------------------------------------------------------------

fn grow(mut field: ResMut<Field>, time: Res<Time>, keys: Option<Res<ButtonInput<KeyCode>>>) {
    let fast = keys.is_some_and(|k| k.pressed(KeyCode::KeyT));
    field.grow(time.delta_secs() * if fast { 25.0 } else { 1.0 });
}

/// Find the cell under the crosshair, and outline it.
pub fn aim(mut field: ResMut<Field>, cameras: Query<&GlobalTransform, With<Camera3d>>, mut gizmos: Gizmos) {
    let Some(cam) = cameras.iter().next() else { return };
    let o = cam.translation();
    let d = cam.forward().as_vec3();
    let mut hit = None;
    let mut t = 0.2;
    while t < REACH {
        let p = o + d * t;
        if p.y < terrain::height(p.xz()) {
            hit = Some(p);
            break;
        }
        t += 0.04;
    }
    let Some(p) = hit else {
        field.target = None;
        return;
    };
    let cell = p.xz().floor().as_ivec2();
    let action = field.action(cell);
    field.target = Some((cell, action));
    // the cell's outline, laid on the ground
    let colour = if action.doable() { Color::srgb(1.0, 0.95, 0.7) } else { Color::srgba(1.0, 1.0, 1.0, 0.35) };
    let c = cell.as_vec2();
    let corners = [c, c + Vec2::X, c + Vec2::ONE, c + Vec2::Y];
    for i in 0..4 {
        let (a, b) = (corners[i], corners[(i + 1) % 4]);
        for k in 0..4 {
            let pa = a.lerp(b, k as f32 / 4.0);
            let pb = a.lerp(b, (k + 1) as f32 / 4.0);
            let lift = 0.04;
            gizmos.line(Vec3::new(pa.x, terrain::height(pa) + lift, pa.y), Vec3::new(pb.x, terrain::height(pb) + lift, pb.y), colour);
        }
    }
}

/// Pick a tool, and use it where you're looking.
pub fn farm_input(keys: Res<ButtonInput<KeyCode>>, mouse: Res<ButtonInput<MouseButton>>, cursor: Single<&CursorOptions>, mut field: ResMut<Field>) {
    for (k, tool) in [KeyCode::Digit1, KeyCode::Digit2, KeyCode::Digit3].into_iter().zip(Tool::ALL) {
        if keys.just_pressed(k) {
            field.tool = tool;
        }
    }
    if cursor.grab_mode == CursorGrabMode::None || !mouse.just_pressed(MouseButton::Left) {
        return;
    }
    if let Some((cell, _)) = field.target {
        field.work(cell);
    }
}

#[derive(Component)]
struct FarmHud;

#[derive(Component)]
struct Crosshair;

fn spawn_hud(mut commands: Commands) {
    commands.spawn((
        FarmHud,
        Text::new(""),
        TextFont { font_size: FontSize::Px(18.0), ..default() },
        TextColor(Color::srgba(1.0, 0.98, 0.92, 0.95)),
        TextShadow::default(),
        TextLayout::justify(Justify::Center),
        Node { position_type: PositionType::Absolute, bottom: px(18), width: percent(100), justify_content: JustifyContent::Center, ..default() },
    ));
    commands.spawn((
        Crosshair,
        Text::new("+"),
        TextFont { font_size: FontSize::Px(22.0), ..default() },
        TextColor(Color::srgba(1.0, 1.0, 1.0, 0.8)),
        TextShadow::default(),
        Node { position_type: PositionType::Absolute, top: percent(50), left: percent(50), margin: UiRect { left: px(-6), top: px(-14), ..default() }, ..default() },
    ));
}

fn update_hud(field: Res<Field>, mut hud: Single<&mut Text, With<FarmHud>>) {
    let slot = |key: u32, tool: Tool, label: String| {
        if field.tool == tool { format!("[{key} {label}]") } else { format!(" {key} {label} ") }
    };
    let line = [
        slot(1, Tool::Hoe, "hoe".into()),
        slot(2, Tool::Seeds(Crop::Radish), format!("radish seeds x{}", field.seeds[0])),
        slot(3, Tool::Seeds(Crop::Sunflower), format!("sunflower seeds x{}", field.seeds[1])),
    ]
    .join("   ");
    let stores = format!("radishes {}   sunflowers {}   (hold T to pass time)", field.produce[0], field.produce[1]);
    let hint = field.target.map(|(_, a)| a.describe()).unwrap_or_default();
    hud.0 = format!("{hint}\n{line}\n{stores}");
}

/// A plot already dug and sown, at every stage, for the headless renders.
pub fn demo(field: &mut Field) {
    for z in -6..-1 {
        for x in -12..-4 {
            let cell = IVec2::new(x, z);
            field.tilled.insert(cell);
            field.dirty.push(cell);
            let crop = if z <= -5 { Crop::Sunflower } else { Crop::Radish };
            let k = ((x + 12) as f32 / 7.0).min(1.0);
            if (z + x) % 3 != 0 || crop == Crop::Sunflower {
                field.plants.insert(cell, Growing { crop, age: crop.grow_time() * (0.1 + 1.0 * k) });
            }
        }
    }
}

fn make_field_map(images: &mut Assets<Image>) -> Handle<Image> {
    let image = Image::new_fill(
        Extent3d { width: FIELD as u32, height: FIELD as u32, depth_or_array_layers: 1 },
        TextureDimension::D2,
        &[0],
        TextureFormat::R8Unorm,
        RenderAssetUsages::default(),
    );
    images.add(image)
}

pub struct CropsPlugin {
    pub interactive: bool,
}

impl Plugin for CropsPlugin {
    fn build(&self, app: &mut App) {
        let image = make_field_map(&mut app.world_mut().resource_mut::<Assets<Image>>());
        let mut field = Field::default();
        if !self.interactive {
            demo(&mut field);
        }
        app.insert_resource(FieldMap { image })
            .insert_resource(field)
            .add_plugins(ExtractResourcePlugin::<FieldMap>::default())
            .add_systems(Startup, setup_looks)
            .add_systems(Update, (grow, sync_plants, update_field_map).chain());
        if self.interactive {
            app.add_systems(Startup, spawn_hud).add_systems(Update, (aim, update_hud.after(aim)));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A dry, level cell near the yard.
    fn dry_cell() -> IVec2 {
        (-10..10).flat_map(|x| (-10..10).map(move |z| IVec2::new(x, z))).find(|c| diggable(*c)).unwrap()
    }

    #[test]
    fn dig_sow_grow_harvest() {
        let mut f = Field::default();
        let c = dry_cell();
        f.tool = Tool::Seeds(Crop::Radish);
        assert_eq!(f.work(c), Action::TillFirst);
        f.tool = Tool::Hoe;
        assert_eq!(f.work(c), Action::Till);
        assert_eq!(f.work(c), Action::AlreadyTilled);
        f.tool = Tool::Seeds(Crop::Radish);
        let before = f.seeds[0];
        assert_eq!(f.work(c), Action::Sow(Crop::Radish));
        assert_eq!(f.seeds[0], before - 1);
        assert!(matches!(f.work(c), Action::Wait(Crop::Radish, 0)));
        f.grow(Crop::Radish.grow_time() * 0.5);
        assert_eq!(f.plants[&c].stage(), 1);
        f.grow(Crop::Radish.grow_time());
        assert_eq!(f.work(c), Action::Harvest(Crop::Radish));
        assert_eq!(f.produce[0], 1);
        assert!(f.seeds[0] >= before, "a radish gives back at least the seed it took");
        // the ground stays dug, ready to sow again
        assert!(f.tilled.contains(&c) && !f.plants.contains_key(&c));
    }

    #[test]
    fn sunflowers_multiply_seed() {
        let mut f = Field::default();
        let c = dry_cell();
        f.work(c);
        f.tool = Tool::Seeds(Crop::Sunflower);
        f.work(c);
        f.grow(Crop::Sunflower.grow_time());
        f.work(c);
        assert!(f.seeds[1] >= 3 - 1 + 3, "seeds {}", f.seeds[1]);
    }

    #[test]
    fn no_digging_in_the_river_or_off_the_map() {
        let z = 0.0;
        let in_river = IVec2::new(terrain::river_x(z).floor() as i32, z as i32);
        assert!(!diggable(in_river));
        assert!(!diggable(IVec2::new(500, 0)));
    }

    #[test]
    fn out_of_seed() {
        let mut f = Field::default();
        f.seeds = [0, 0];
        let c = dry_cell();
        f.work(c);
        f.tool = Tool::Seeds(Crop::Radish);
        assert_eq!(f.work(c), Action::NoSeeds(Crop::Radish));
    }
}
