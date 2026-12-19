//! Your hands: what's under the crosshair and in reach, the thing you're
//! holding, and the motions of using it. The hoe swings back and chops, and
//! the turf it hits flies up in clods and grass; a seed pouch is shaken out
//! and the seed arcs down into the furrow; ripe plants are pulled up and fly
//! to you; things on the table are picked up, and Q puts down what you hold.
//!
//! Controls (with the mouse captured)
//!   click (hold) .. use what's in your hand where you look, harvest a ripe
//!                   plant, or pick up the thing you're looking at
//!   Q ............. put one down where you look (Ctrl+Q the whole stack)

use std::sync::atomic::{AtomicU32, Ordering};

use bevy::{
    input::mouse::AccumulatedMouseMotion,
    light::NotShadowCaster,
    prelude::*,
    window::{CursorGrabMode, CursorOptions},
};

use crate::crops::{Action, Crop, Field, Plant, SEED_FALL, WildPlant, uproot_wild, vox_top_center};
use crate::farm::srgb;
use crate::items::{Inventory, Item, ItemLooks, Stack, WorldItem, held_bundle, spawn_world_item, table_hit};
use crate::terrain::{self, pcg};
use crate::voxel::{Mat, VOX, Voxel, VoxelHit, VoxelWorld, vox_center};
use crate::voxel_mesh::MiniVoxelBuilder;
use crate::voxel_sim::{dig_earth, drop_dirt, mine_voxel, pour_water, till_patch};

/// How far away you can reach, from your eye.
pub const REACH: f32 = 6.0;
const GRAVITY: Vec3 = Vec3::new(0.0, -9.8, 0.0);

// ---------------------------------------------------------------------------
// Aiming
// ---------------------------------------------------------------------------

/// What's under the crosshair.
#[derive(Resource, Default)]
pub struct Aim {
    /// something lying about you could pick up
    pub item: Option<Entity>,
    /// a wild discoverable plant you can forage for seeds
    pub wild: Option<Entity>,
    /// where something could be put down: the table top or the voxel surface
    pub spot: Option<Vec3>,
    /// the 3D micro-voxel hit under the crosshair
    pub vox: Option<VoxelHit>,
    /// the individual soil voxel targeted for sowing or harvesting a plant
    pub plant_vox: Option<IVec3>,
    /// the patch of ground, and what your hand would do there
    pub cell: Option<(IVec2, Action)>,
    /// the deposit box, to sell crops into
    pub deposit: bool,
    /// what to tell the player about it
    pub hint: String,
}

fn voxel_outline(gizmos: &mut Gizmos, hit: VoxelHit, radius: i32, color: Color) {
    let c = vox_center(hit.vox);
    let extent = Vec3::splat(((radius * 2 + 1) as f32) * VOX + 0.004);
    gizmos.cube(Transform::from_translation(c).with_scale(extent), color);
}

fn flat_voxel_outline(gizmos: &mut Gizmos, vox: IVec3, radius: i32, color: Color) {
    let c = vox_center(vox);
    let w = ((radius * 2 + 1) as f32) * VOX + 0.004;
    let extent = Vec3::new(w, VOX + 0.004, w);
    gizmos.cube(Transform::from_translation(c).with_scale(extent), color);
}

fn single_voxel_outline(gizmos: &mut Gizmos, vox: IVec3, color: Color) {
    let c = vox_center(vox);
    let extent = Vec3::splat(VOX + 0.004);
    gizmos.cube(Transform::from_translation(c).with_scale(extent), color);
}

/// Find what's under the crosshair, and mark it.
#[allow(clippy::too_many_arguments)]
pub(crate) fn aim(
    mut aim: ResMut<Aim>,
    field: Res<Field>,
    voxels: Option<Res<VoxelWorld>>,
    inv: Res<Inventory>,
    piano: Option<Res<crate::piano::PianoState>>,
    hermit_shop: Option<Res<crate::hermit::ShopState>>,
    cameras: Query<&GlobalTransform, With<Camera3d>>,
    mut items: Query<(Entity, &WorldItem, &mut Transform), Without<Dropping>>,
    wild_plants: Query<(Entity, &WildPlant)>,
    plants: Query<(&Plant, &Transform), Without<WorldItem>>,
    time: Res<Time>,
    mut gizmos: Gizmos,
) {
    let other_hint = piano.as_ref().map(|p| p.hint.as_str()).filter(|h| !h.is_empty()).or(hermit_shop.as_ref().map(|s| s.hint.as_str()).filter(|h| !h.is_empty()));
    if let Some(h) = other_hint {
        *aim = Aim { hint: h.to_string(), ..default() };
        for (_, w, mut t) in &mut items {
            t.translation = t.translation.lerp(w.rest.translation, 0.3);
        }
        return;
    }
    let Some(cam) = cameras.iter().next() else { return };
    let o = cam.translation();
    let d = cam.forward().as_vec3();
    let mut best_item = None;
    for (e, w, _) in &items {
        if let Some(t) = w.hit(o, d, REACH) {
            if best_item.is_none_or(|(_, bt)| t < bt) {
                best_item = Some((e, t));
            }
        }
    }
    let mut best_wild = None;
    for (e, wp) in &wild_plants {
        if let Some(t) = wp.hit(o, d, REACH) {
            if best_wild.is_none_or(|(_, bt)| t < bt) {
                best_wild = Some((e, t));
            }
        }
    }
    let mut best_ripe_plant: Option<(IVec3, Vec3, f32)> = None;
    let mut best_growing_plant: Option<(IVec3, Vec3, f32)> = None;
    for (pl, t) in &plants {
        if let Some(dist) = pl.hit(t.translation, o, d, REACH) {
            if field.plants.get(&pl.vox).is_some_and(|g| g.ripe()) {
                if best_ripe_plant.is_none_or(|(_, _, bt)| dist < bt) {
                    best_ripe_plant = Some((pl.vox, t.translation, dist));
                }
            } else if best_growing_plant.is_none_or(|(_, _, bt)| dist < bt) {
                best_growing_plant = Some((pl.vox, t.translation, dist));
            }
        }
    }
    let table = table_hit(o, d, REACH);
    let deposit = crate::deposit::box_hit(o, d, REACH);
    let vox_hit = voxels.as_ref().and_then(|vw| vw.raycast(o, d, REACH));
    let held = inv.held();
    let held_item = held.map(|s| s.item);
    *aim = Aim::default();
    let nearest = [
        best_item.map(|b| b.1),
        best_wild.map(|b| b.1),
        best_ripe_plant.map(|b| b.2),
        table,
        deposit,
        vox_hit.map(|h| h.dist),
    ]
    .into_iter()
    .flatten()
    .fold(f32::MAX, f32::min);

    if let Some((e, t)) = best_item.filter(|b| b.1 <= nearest) {
        aim.item = Some(e);
        aim.spot = Some(o + d * t);
    } else if let Some((e, _)) = best_wild.filter(|b| b.1 <= nearest) {
        if let Ok((_, wp)) = wild_plants.get(e) {
            aim.wild = Some(e);
            aim.spot = Some(wp.pos);
            gizmos.circle(
                Isometry3d::new(wp.pos + Vec3::Y * 0.08, Quat::from_rotation_x(std::f32::consts::FRAC_PI_2)),
                wp.radius * 1.15,
                Color::srgb(1.0, 0.94, 0.62),
            );
        }
    } else if let Some((pvox, ppos, _)) = best_ripe_plant.filter(|b| b.2 <= nearest) {
        let action = field.voxel_action(pvox, true, held_item);
        let cell = ppos.xz().floor().as_ivec2();
        aim.plant_vox = Some(pvox);
        aim.spot = Some(ppos);
        aim.cell = Some((cell, action));
        gizmos.circle(
            Isometry3d::new(ppos + Vec3::Y * 0.06, Quat::from_rotation_x(std::f32::consts::FRAC_PI_2)),
            0.22,
            Color::srgb(1.0, 0.94, 0.62),
        );
    } else if deposit.is_some_and(|t| t <= nearest) {
        aim.deposit = true;
        let col = if crate::deposit::quote(&inv).is_some() { Color::srgb(1.0, 0.9, 0.5) } else { Color::srgba(1.0, 1.0, 1.0, 0.35) };
        gizmos.cube(crate::deposit::outline(), col);
    } else if table.is_some_and(|t| t <= nearest) {
        aim.spot = Some(o + d * table.unwrap());
    } else if let Some(hit) = vox_hit {
        let p = vox_center(hit.vox);
        let place_p = vox_center(hit.prev);
        let cell = p.xz().floor().as_ivec2();
        let above_open = voxels
            .as_ref()
            .is_none_or(|vw| !vw.get(hit.vox + IVec3::Y).mat().is_solid());
        let plantable = hit.voxel.mat().is_plantable() && above_open;
        let mut action = field.voxel_action(hit.vox, plantable, held_item);
        let mut target_plant_vox = Some(hit.vox);

        // If looking directly at a growing plant (and not aiming to sow an adjacent empty voxel), show its status.
        if !matches!(held_item, Some(Item::Seeds(_))) && action == Action::Nothing {
            if let Some((pvox, _, pdist)) = best_growing_plant {
                if pdist <= hit.dist + 0.25 {
                    action = field.voxel_action(pvox, true, held_item);
                    target_plant_vox = Some(pvox);
                }
            }
        }

        aim.vox = Some(hit);
        aim.plant_vox = target_plant_vox;
        aim.spot = Some(place_p);
        aim.cell = Some((cell, action));

        match held_item {
            Some(Item::Hoe) => {
                // Highlight the flat surface patch that will be converted to tilled earth.
                let mut surf = hit.vox;
                if let Some(vw) = &voxels {
                    for _ in 0..3 {
                        if matches!(vw.get(surf).mat(), Mat::GrassBlade | Mat::Wildflower) {
                            surf.y -= 1;
                        } else {
                            break;
                        }
                    }
                }
                let col = if hit.voxel.mat().is_earth() {
                    Color::srgba(1.0, 0.94, 0.65, 0.85)
                } else {
                    Color::srgba(1.0, 1.0, 1.0, 0.35)
                };
                flat_voxel_outline(&mut gizmos, surf, 2, col);
            }
            Some(Item::Shovel) => {
                let mut surf = hit;
                if let Some(vw) = &voxels {
                    for _ in 0..3 {
                        if matches!(vw.get(surf.vox).mat(), Mat::GrassBlade | Mat::Wildflower) {
                            surf.vox.y -= 1;
                        } else {
                            break;
                        }
                    }
                }
                let col = if hit.voxel.mat().is_earth() {
                    Color::srgba(0.92, 0.72, 0.42, 0.85)
                } else {
                    Color::srgba(1.0, 1.0, 1.0, 0.30)
                };
                voxel_outline(&mut gizmos, surf, 2, col);
            }
            Some(Item::Pickaxe) => {
                let m = hit.voxel.mat();
                if m.is_hard() {
                    voxel_outline(&mut gizmos, hit, 2, Color::srgba(0.76, 0.88, 1.0, 0.90));
                } else if m.is_earth() {
                    voxel_outline(&mut gizmos, hit, 1, Color::srgba(0.85, 0.85, 0.88, 0.55));
                } else {
                    voxel_outline(&mut gizmos, hit, 1, Color::srgba(1.0, 1.0, 1.0, 0.30));
                }
            }
            Some(Item::Dirt) => voxel_outline(&mut gizmos, hit, 1, Color::srgba(0.82, 0.62, 0.36, 0.85)),
            Some(Item::WaterBucket) => voxel_outline(&mut gizmos, hit, 1, Color::srgba(0.45, 0.82, 1.0, 0.9)),
            Some(Item::Seeds(_)) => {
                let col = if matches!(action, Action::Sow(_)) {
                    Color::srgba(0.62, 0.96, 0.52, 0.95)
                } else if matches!(action, Action::Harvest(_)) {
                    Color::srgba(1.0, 0.94, 0.62, 0.95)
                } else {
                    Color::srgba(1.0, 1.0, 1.0, 0.45)
                };
                single_voxel_outline(&mut gizmos, hit.vox, col);
            }
            _ => {
                if matches!(action, Action::Harvest(_) | Action::Wait(_, _)) {
                    if let Some(pvox) = target_plant_vox {
                        let col = if action.doable() {
                            Color::srgb(1.0, 0.95, 0.7)
                        } else {
                            Color::srgba(1.0, 1.0, 1.0, 0.45)
                        };
                        single_voxel_outline(&mut gizmos, pvox, col);
                    }
                }
            }
        }
    }

    // the thing you're looking at lifts a little, as if to be taken
    let now = time.elapsed_secs();
    for (e, w, mut t) in &mut items {
        let want = if Some(e) == aim.item { w.rest.translation + Vec3::Y * (0.025 + 0.01 * (now * 5.0).sin()) } else { w.rest.translation };
        t.translation = t.translation.lerp(want, 0.3);
    }

    let mut hint = String::new();
    if let Some(e) = aim.item {
        if let Ok((_, w, _)) = items.get(e) {
            let n = if w.stack.count > 1 { format!(" ({})", w.stack.count) } else { String::new() };
            hint = format!("click: pick up {}{n}", w.stack.item.name());
        }
    } else if let Some(e) = aim.wild {
        if let Ok((_, wp)) = wild_plants.get(e) {
            hint = format!("wild {} - click to gather seeds", wp.crop.name());
        }
    } else if aim.deposit {
        hint = match crate::deposit::quote(&inv) {
            Some(sale) => format!("click: sell {} for {} coins", sale.what(), sale.coins),
            None => "deposit box - bring crops here to sell them".into(),
        };
    } else if let Some((_, a)) = aim.cell.filter(|(_, a)| matches!(a, Action::Harvest(_))) {
        hint = a.describe();
    } else if let Some(hit) = aim.vox {
        match held_item {
            Some(Item::Hoe) => {
                if hit.voxel.mat().is_earth() {
                    hint = format!("click: till {}   right-click: drop dirt", hit.voxel.mat().name());
                } else {
                    hint = format!("can't till {}   right-click: drop dirt", hit.voxel.mat().name());
                }
            }
            Some(Item::Shovel) => {
                let m = hit.voxel.mat();
                if m.is_earth() {
                    hint = format!("click: dig {}   right-click: drop dirt", m.name());
                } else if m.is_hard() {
                    hint = format!("too hard for shovel ({})   right-click: drop dirt", m.name());
                } else {
                    hint = format!("can't dig {}   right-click: drop dirt", m.name());
                }
            }
            Some(Item::Pickaxe) => {
                let m = hit.voxel.mat();
                if m.is_hard() {
                    hint = format!("click: mine {}", m.name());
                } else if m.is_earth() {
                    hint = format!("click: chip {}", m.name());
                } else {
                    hint = format!("can't mine {}", m.name());
                }
            }
            Some(Item::Dirt) => {
                hint = "click: drop falling dirt".into();
            }
            Some(Item::WaterBucket) => {
                hint = "click: pour flowing water".into();
            }
            _ => {
                if let Some((_, a)) = aim.cell {
                    hint = a.describe();
                }
            }
        }
    }
    if held.is_some() && aim.spot.is_some() && aim.item.is_none() {
        if !hint.is_empty() {
            hint += "    ";
        }
        hint += "Q: put down";
    }
    aim.hint = hint;
}

// ---------------------------------------------------------------------------
// Motions
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Motion {
    Idle,
    /// the hoe: back, and chop
    Swing,
    /// a pouch: tipped and shaken out
    Sow,
    /// a ripe plant: reach down and pull
    Pull,
    /// reach out and take
    Grab,
    /// reach out and set down
    Put,
}

impl Motion {
    fn parse(s: &str) -> Option<Motion> {
        Some(match s {
            "swing" => Motion::Swing,
            "sow" => Motion::Sow,
            "pull" => Motion::Pull,
            "grab" => Motion::Grab,
            "put" => Motion::Put,
            "idle" => Motion::Idle,
            _ => return None,
        })
    }

    /// How long it takes, and the moment in it where it does its work.
    fn timing(self) -> (f32, f32) {
        match self {
            Motion::Idle => (0.0, 0.0),
            Motion::Swing => (0.5, 0.25),
            Motion::Sow => (0.42, 0.14),
            Motion::Pull => (0.38, 0.14),
            Motion::Grab => (0.28, 0.1),
            Motion::Put => (0.3, 0.12),
        }
    }
}

/// The hands' state.
#[derive(Resource)]
pub struct Hands {
    pub motion: Motion,
    pub t: f32,
    fired: bool,
    cell: IVec2,
    spot: Vec3,
    vox: Option<VoxelHit>,
    plant_vox: Option<IVec3>,
    wild: Option<Entity>,
    /// the item on show in the hand, and how far raised (0 down out of sight, 1 up)
    shown: Option<Item>,
    raise: f32,
    /// walking bob, and the lag of the hand behind the look and jump
    bob: f32,
    ground: f32,
    speed: f32,
    sway: Vec2,
    last_eye: Vec3,
    /// a held pose for the windowless renders: VILLAGE_HAND=swing:0.2
    frozen: Option<(Motion, f32)>,
}

impl Default for Hands {
    fn default() -> Self {
        let frozen = std::env::var("VILLAGE_HAND").ok().and_then(|v| {
            let (m, t) = v.split_once(':').unwrap_or((&v, "0"));
            Some((Motion::parse(m)?, t.parse().ok()?))
        });
        Hands { motion: Motion::Idle, t: 0.0, fired: false, cell: IVec2::ZERO, spot: Vec3::ZERO, vox: None, plant_vox: None, wild: None, shown: None, raise: 0.0, bob: 0.0, ground: 1.0, speed: 0.0, sway: Vec2::ZERO, last_eye: Vec3::ZERO, frozen }
    }
}

impl Hands {
    fn start(&mut self, m: Motion, cell: IVec2, spot: Vec3) {
        self.motion = m;
        self.t = 0.0;
        self.fired = false;
        self.cell = cell;
        self.spot = spot;
        self.vox = None;
        self.plant_vox = None;
        self.wild = None;
    }

    fn busy(&self) -> bool {
        self.motion != Motion::Idle
    }
}

/// The empty that carries the held item, in front of the camera.
#[derive(Component)]
pub struct HandRig;

/// The held item's mesh under the rig.
#[derive(Component)]
struct HeldMesh;

/// Something flying from the world into your hands, shrinking as it comes.
#[derive(Component)]
struct Fly {
    t: f32,
    from: Vec3,
    scale: f32,
}

/// Something you've put down, on its way from your hand to where it lies.
#[derive(Component)]
pub struct Dropping {
    t: f32,
    from: Vec3,
}

/// Click to use, pick up or harvest; Q to put down.
#[allow(clippy::too_many_arguments)]
fn use_hands(
    mut commands: Commands,
    keys: Res<ButtonInput<KeyCode>>,
    mouse: Res<ButtonInput<MouseButton>>,
    cursor: Single<&CursorOptions>,
    aim: Res<Aim>,
    piano: Option<Res<crate::piano::PianoState>>,
    hermit_shop: Option<Res<crate::hermit::ShopState>>,
    mut hands: ResMut<Hands>,
    mut inv: ResMut<Inventory>,
    looks: Option<Res<ItemLooks>>,
    mut items: Query<(&mut WorldItem, &Transform)>,
    rig: Query<&GlobalTransform, With<HandRig>>,
    mut shop: (ResMut<crate::deposit::DepositBox>, ResMut<crate::deposit::Purse>),
) {
    if piano.as_ref().is_some_and(|p| p.hovered.is_some() || p.near_keybed || p.consumed_click) {
        return;
    }
    if hermit_shop.as_ref().is_some_and(|s| s.open || s.consumed_click || !s.hint.is_empty()) {
        return;
    }
    if cursor.grab_mode == CursorGrabMode::None || hands.busy() {
        return;
    }
    let Some(looks) = looks else { return };
    let held = inv.held().map(|s| s.item);
    let clicked = mouse.just_pressed(MouseButton::Left);

    // pick up what you're looking at
    if clicked && let Some(e) = aim.item {
        if let Ok((mut w, t)) = items.get_mut(e) {
            let left = inv.add(w.stack.item, w.stack.count);
            if left < w.stack.count {
                hands.start(Motion::Grab, IVec2::ZERO, t.translation);
                if left == 0 {
                    commands.entity(e).remove::<WorldItem>().insert(Fly { t: 0.0, from: t.translation, scale: t.scale.x });
                } else {
                    w.stack.count = left;
                }
            }
        }
        return;
    }

    // sell crops into the deposit box
    if clicked && aim.deposit {
        if let Some((sale, gone)) = crate::deposit::sell(&mut inv) {
            let mouth = crate::deposit::mouth();
            hands.start(Motion::Put, IVec2::ZERO, mouth);
            let from = rig.iter().next().map(|g| g.translation()).unwrap_or(mouth);
            let (state, purse) = (&mut shop.0, &mut shop.1);
            state.take(&mut commands, &looks, purse, sale, &gone, from);
        }
        return;
    }

        // forage a wild plant for seeds & produce
    if clicked && let Some(e) = aim.wild {
        hands.start(Motion::Pull, IVec2::ZERO, aim.spot.unwrap_or_default());
        hands.wild = Some(e);
        return;
    }

    // put down what's in your hand
    if keys.just_pressed(KeyCode::KeyQ) && let (Some(spot), Some(_)) = (aim.spot, held) {
        let all = keys.pressed(KeyCode::ControlLeft) || keys.pressed(KeyCode::ControlRight);
        let n = if all { u32::MAX } else { 1 };
        let Some(stack) = inv.take_held(n) else { return };
        hands.start(Motion::Put, IVec2::ZERO, spot);
        // onto a pile of the same, if there's one right there
        for (mut w, _) in &mut items {
            if w.stack.item == stack.item && w.rest.translation.distance(spot) < 0.3 && w.stack.item.max_stack() > 1 {
                w.stack.count += stack.count;
                return;
            }
        }
        let yaw = ((pcg(spot.x.to_bits() ^ spot.z.to_bits()) >> 8) as f32 / 16777216.0) * std::f32::consts::TAU;
        let e = spawn_world_item(&mut commands, &looks, stack, spot, yaw);
        let from = rig.iter().next().map(|g| g.translation()).unwrap_or(spot);
        commands.entity(e).insert(Dropping { t: 0.0, from });
        return;
    }

    // use it on the voxel world: hold the button to keep at it
    let right_clicked = mouse.pressed(MouseButton::Right);
    if right_clicked && matches!(held, Some(Item::Hoe | Item::Shovel)) {
        if let Some(hit) = aim.vox {
            hands.start(Motion::Put, IVec2::ZERO, vox_center(hit.prev));
            hands.vox = Some(hit);
        }
        return;
    }
    if !mouse.pressed(MouseButton::Left) {
        return;
    }
    // Harvest a ripe planted crop on click regardless of held tool/seeds
    if let Some((cell, Action::Harvest(_))) = aim.cell {
        let spot = aim.spot.unwrap_or_default();
        hands.start(Motion::Pull, cell, spot);
        hands.plant_vox = aim.plant_vox;
        return;
    }
    if let Some(hit) = aim.vox {
        match held {
            Some(Item::Hoe | Item::Shovel | Item::Pickaxe) => {
                let cell = vox_center(hit.vox).xz().floor().as_ivec2();
                hands.start(Motion::Swing, cell, vox_center(hit.vox));
                hands.vox = Some(hit);
                return;
            }
            Some(Item::Dirt) | Some(Item::WaterBucket) => {
                hands.start(Motion::Put, IVec2::ZERO, vox_center(hit.prev));
                hands.vox = Some(hit);
                return;
            }
            _ => {}
        }
    }
    let Some((cell, action)) = aim.cell else { return };
    let spot = aim.spot.unwrap_or_default();
    match action {
        Action::Till => hands.start(Motion::Swing, cell, spot),
        Action::Sow(_) => {
            hands.start(Motion::Sow, cell, spot);
            hands.vox = aim.vox;
            hands.plant_vox = aim.plant_vox;
        }
        Action::Harvest(_) => {
            hands.start(Motion::Pull, cell, spot);
            hands.plant_vox = aim.plant_vox;
        }
        _ if clicked && matches!(held, Some(Item::Hoe | Item::Shovel | Item::Pickaxe)) => hands.start(Motion::Swing, cell, spot),
        _ => {}
    }
}

/// Move the motion along, and do its work at its moment.
#[allow(clippy::too_many_arguments)]
fn run_motion(
    mut commands: Commands,
    time: Res<Time>,
    mut hands: ResMut<Hands>,
    mut field: ResMut<Field>,
    mut voxels: Option<ResMut<VoxelWorld>>,
    mut inv: ResMut<Inventory>,
    fx: Option<Res<Fx>>,
    looks: Option<Res<ItemLooks>>,
    wild_plants: Query<&WildPlant>,
    rig: Query<&GlobalTransform, With<HandRig>>,
    cameras: Query<&GlobalTransform, With<Camera3d>>,
) {
    if let Some((m, t)) = hands.frozen {
        hands.motion = m;
        hands.t = t * m.timing().0;
        hands.fired = true;
        return;
    }
    if !hands.busy() {
        return;
    }
    hands.t += time.delta_secs();
    let (len, at) = hands.motion.timing();
    if !hands.fired && hands.t >= at {
        hands.fired = true;
        let (cell, spot) = (hands.cell, hands.spot);
        let held = inv.held().map(|s| s.item);
        let from_eye = cameras.iter().next().map(|c| c.translation()).unwrap_or(spot);
        let away = (spot - from_eye).with_y(0.0).normalize_or_zero();
        match hands.motion {
            Motion::Swing => {
                if let (Some(vw), Some(hit)) = (voxels.as_deref_mut(), hands.vox) {
                    match held {
                        Some(Item::Shovel) => {
                            let (dug, _cols) = dig_earth(vw, hit.vox, 2);
                            if dug > 0 {
                                inv.add(Item::Dirt, 1);
                                if let Some(fx) = &fx {
                                    let up = (Vec3::Y * 1.15 + away * 0.45).normalize();
                                    burst(&mut commands, fx, spot + Vec3::Y * 0.06, Spray::Soil, 14, up, 2.4);
                                    burst(&mut commands, fx, spot + Vec3::Y * 0.08, Spray::Grass, 6, up, 2.0);
                                }
                            }
                        }
                        Some(Item::Pickaxe) => {
                            let radius = if hit.voxel.mat().is_hard() { 2 } else { 1 };
                            let (mined, _cols, hit_hard) = mine_voxel(vw, hit.vox, radius);
                            if mined > 0 {
                                if let Some(fx) = &fx {
                                    let up = (Vec3::Y * 1.0 + away * 0.6).normalize();
                                    let kind = if hit_hard { Spray::Stone } else { Spray::Soil };
                                    burst(&mut commands, fx, spot + Vec3::Y * 0.05, kind, 14, up, 2.7);
                                }
                            }
                        }
                        _ => {
                            let (tilled, _cols) = till_patch(vw, hit.vox, 2);
                            if tilled > 0 {
                                field.till(cell);
                                if let Some(fx) = &fx {
                                    let up = (Vec3::Y * 1.1 + away * 0.5).normalize();
                                    burst(&mut commands, fx, spot + Vec3::Y * 0.05, Spray::Soil, 10, up, 2.2);
                                    burst(&mut commands, fx, spot + Vec3::Y * 0.08, Spray::Grass, 8, up, 1.9);
                                }
                            }
                        }
                    }
                } else if field.action(cell, held) == Action::Till {
                    field.till(cell);
                }
            }
            Motion::Put => {
                if let (Some(vw), Some(hit)) = (voxels.as_deref_mut(), hands.vox) {
                    match held {
                        Some(Item::WaterBucket) => {
                            pour_water(vw, hit.prev + IVec3::Y, 1);
                        }
                        Some(Item::Dirt) => {
                            if inv.take_held(1).is_some() {
                                let sel = inv.selected;
                                inv.refill_slot(sel, Item::Dirt);
                                drop_dirt(vw, hit.prev, 1);
                            }
                        }
                        Some(Item::Hoe | Item::Shovel) => {
                            // Right-click with hoe or shovel drops dirt if you have any
                            if inv.count(Item::Dirt) > 0 {
                                // consume 1 dirt from inventory
                                for s in inv.slots.iter_mut() {
                                    if let Some(st) = s {
                                        if st.item == Item::Dirt {
                                            st.count -= 1;
                                            if st.count == 0 {
                                                *s = None;
                                            }
                                            drop_dirt(vw, hit.prev, 1);
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
            Motion::Sow => {
                if let (Some(Item::Seeds(c)), Some(vox)) = (held, hands.plant_vox) {
                    let can_sow = if let Some(vw) = voxels.as_deref_mut() {
                        let ok = vw.get(vox).mat().is_plantable()
                            && !vw.get(vox + IVec3::Y).mat().is_solid()
                            && !field.plants.contains_key(&vox);
                        if ok && matches!(vw.get(vox + IVec3::Y).mat(), Mat::GrassBlade | Mat::Wildflower) {
                            vw.set(vox + IVec3::Y, Voxel::AIR);
                        }
                        ok
                    } else {
                        !field.plants.contains_key(&vox)
                    };
                    if can_sow {
                        let hand = rig.iter().next().map(|g| g.translation()).unwrap_or(spot);
                        if field.sow_voxel(vox, &mut inv).is_some() {
                            let sel = inv.selected;
                            inv.refill_slot(sel, Item::Seeds(c));
                            if let Some(fx) = &fx {
                                let to = vox_top_center(vox);
                                toss(&mut commands, fx, hand, to, 6);
                            }
                        }
                    }
                }
            }
            Motion::Pull => {
                if let Some(we) = hands.wild.take() {
                    if let Ok(wp) = wild_plants.get(we) {
                        let crop = wp.crop;
                        let pos = wp.pos;
                        uproot_wild(&mut commands, we, pos);
                        let roll = (pcg(pos.x.to_bits() ^ pos.z.to_bits()) >> 8) as f32 / 16_777_216.0;
                        let seeds = crop.seed_yield(roll);
                        let spilled = [inv.add(Item::Produce(crop), 1), inv.add(Item::Seeds(crop), seeds)];
                        if let Some(looks) = &looks {
                            let items = [Item::Produce(crop), Item::Seeds(crop)];
                            for (k, (item, n)) in items.iter().zip(spilled).enumerate() {
                                if n > 0 {
                                    spawn_world_item(&mut commands, looks, Stack::new(*item, n), pos + Vec3::X * 0.25 * k as f32, k as f32);
                                }
                            }
                        }
                        if let Some(fx) = &fx {
                            burst(&mut commands, fx, pos + Vec3::Y * 0.12, Spray::Soil, 8, Vec3::Y, 1.5);
                            burst(&mut commands, fx, pos + Vec3::Y * 0.35, Spray::Petal, 12, Vec3::Y, 1.8);
                        }
                    }
                } else if let Some(vox) = hands.plant_vox {
                    let got = field.harvest_voxel(vox, &mut inv);
                    // what didn't fit in the pack is left on the ground
                    if let (Some(got), Some(looks)) = (got, &looks) {
                        let p = vox_top_center(vox);
                        let items = [Item::Produce(got.crop), Item::Seeds(got.crop)];
                        for (k, (item, n)) in items.iter().zip(got.spilled).enumerate() {
                            if n > 0 {
                                spawn_world_item(&mut commands, looks, Stack::new(*item, n), p + Vec3::X * 0.25 * k as f32, k as f32);
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }
    if hands.t >= len {
        hands.motion = Motion::Idle;
        hands.t = 0.0;
    }
}

/// Where the hand carries an item, its tilt and size, in the camera's frame.
fn hold_pose(item: Item) -> Transform {
    match item {
        Item::Hoe => {
            let along = Vec3::new(-0.46, 0.77, -0.46).normalize();
            let face = Vec3::new(0.3, 0.2, 1.0);
            let z = (face - along * face.dot(along)).normalize();
            let x = along.cross(z);
            Transform::from_rotation(Quat::from_mat3(&Mat3::from_cols(x, along, z))).with_translation(Vec3::new(0.18, -0.14, 0.08)).with_scale(Vec3::splat(0.5))
        }
        Item::Shovel => {
            let along = Vec3::new(-0.40, 0.78, -0.48).normalize();
            let face = Vec3::new(0.35, 0.15, 1.0);
            let z = (face - along * face.dot(along)).normalize();
            let x = along.cross(z);
            Transform::from_rotation(Quat::from_mat3(&Mat3::from_cols(x, along, z))).with_translation(Vec3::new(0.16, -0.14, 0.08)).with_scale(Vec3::splat(0.52))
        }
        Item::Pickaxe => {
            let along = Vec3::new(-0.44, 0.78, -0.44).normalize();
            let face = Vec3::new(0.28, 0.20, 1.0);
            let z = (face - along * face.dot(along)).normalize();
            let x = along.cross(z);
            Transform::from_rotation(Quat::from_mat3(&Mat3::from_cols(x, along, z))).with_translation(Vec3::new(0.18, -0.12, 0.08)).with_scale(Vec3::splat(0.54))
        }
        Item::Dirt => Transform::from_rotation(Quat::from_rotation_y(-0.4) * Quat::from_rotation_x(0.2)).with_translation(Vec3::new(0.0, -0.02, -0.04)).with_scale(Vec3::splat(0.75)),
        Item::WaterBucket => Transform::from_rotation(Quat::from_rotation_y(-0.3) * Quat::from_rotation_x(0.1)).with_translation(Vec3::new(0.02, -0.09, -0.04)).with_scale(Vec3::splat(0.62)),
        Item::Seeds(_) => Transform::from_rotation(Quat::from_rotation_y(-0.35) * Quat::from_rotation_x(0.15)).with_translation(Vec3::new(0.0, -0.03, -0.04)).with_scale(Vec3::splat(0.65)),
        Item::Produce(Crop::Radish) => Transform::from_rotation(Quat::from_rotation_z(0.5) * Quat::from_rotation_y(0.6)).with_translation(Vec3::new(0.0, -0.03, -0.04)).with_scale(Vec3::splat(0.85)),
        Item::Produce(Crop::Sunflower) => Transform::from_rotation(Quat::from_rotation_x(1.25) * Quat::from_rotation_z(0.2)).with_translation(Vec3::new(0.0, 0.07, -0.06)).with_scale(Vec3::splat(0.3)),
        Item::Produce(Crop::Lavender) => Transform::from_rotation(Quat::from_rotation_z(0.35) * Quat::from_rotation_y(0.4)).with_translation(Vec3::new(0.0, -0.04, -0.04)).with_scale(Vec3::splat(0.72)),
        Item::Produce(Crop::Poppy) => Transform::from_rotation(Quat::from_rotation_z(0.3) * Quat::from_rotation_x(-0.2)).with_translation(Vec3::new(0.0, -0.04, -0.04)).with_scale(Vec3::splat(0.75)),
        Item::Produce(Crop::Strawberry) => Transform::from_rotation(Quat::from_rotation_y(0.5) * Quat::from_rotation_x(0.2)).with_translation(Vec3::new(0.0, -0.02, -0.04)).with_scale(Vec3::splat(0.95)),
        Item::Produce(Crop::Bluebell) => Transform::from_rotation(Quat::from_rotation_z(0.25) * Quat::from_rotation_y(0.5)).with_translation(Vec3::new(0.0, -0.04, -0.04)).with_scale(Vec3::splat(0.75)),
        Item::Produce(Crop::Pumpkin) => Transform::from_rotation(Quat::from_rotation_y(-0.35) * Quat::from_rotation_x(0.15)).with_translation(Vec3::new(0.0, -0.06, -0.04)).with_scale(Vec3::splat(0.62)),
        Item::Sword => crate::forest::sword_hold_pose(),
    }
}

/// The hand's place in front of the eye, at rest.
const HAND_AT: Vec3 = Vec3::new(0.30, -0.30, -0.46);

fn smooth(x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// How the rig moves through a motion: (offset, pitch, roll) at time t.
fn motion_pose(m: Motion, t: f32) -> (Vec3, f32, f32) {
    let (len, at) = m.timing();
    if len == 0.0 {
        return (Vec3::ZERO, 0.0, 0.0);
    }
    match m {
        Motion::Swing => {
            // back (slow), chop (fast), then come back up
            let lift = 0.7;
            let chop = -0.72;
            let back = at * 0.7;
            let (a, y, z) = if t < back {
                let k = smooth(t / back);
                (lift * k, 0.05 * k, 0.04 * k)
            } else if t < at {
                let k = (t - back) / (at - back);
                let k = k * k;
                (lift + (chop - lift) * k, 0.05 - 0.17 * k, 0.04 - 0.16 * k)
            } else {
                let k = smooth((t - at) / (len - at));
                // a jolt where it bites
                let jolt = (1.0 - ((t - at) / 0.06).min(1.0)) * 0.03;
                (chop * (1.0 - k), -0.12 * (1.0 - k) - jolt, -0.12 * (1.0 - k))
            };
            // it comes in toward the middle of the view as it comes down
            let inward = (-a / -chop).clamp(0.0, 1.0);
            (Vec3::new(-0.10 * inward, y, z), a, 0.25 * inward)
        }
        Motion::Sow => {
            // tip forward, shake, back
            let k = if t < at { smooth(t / at) } else { 1.0 - smooth((t - at) / (len - at)) };
            let shake = if t > at * 0.6 && t < at * 2.0 { (t * 60.0).sin() * 0.06 } else { 0.0 };
            (Vec3::new(-0.05 * k, -0.03 * k, -0.08 * k), -1.0 * k, 0.5 * k + shake)
        }
        Motion::Pull => {
            // reach down, then yank up
            let (y, z) = if t < at {
                let k = smooth(t / at);
                (-0.14 * k, -0.08 * k)
            } else {
                let k = smooth((t - at) / (len - at));
                let up = (1.0 - k) * (1.0 - k);
                (-0.14 + 0.24 * (1.0 - up) - 0.10 * k, -0.08 * up)
            };
            (Vec3::new(-0.04, y, z), -0.5 * (y / -0.14).clamp(-1.0, 1.0), 0.0)
        }
        Motion::Grab | Motion::Put => {
            let k = if t < at { smooth(t / at) } else { 1.0 - smooth((t - at) / (len - at)) };
            (Vec3::new(-0.06 * k, -0.06 * k, -0.12 * k), -0.4 * k, 0.0)
        }
        Motion::Idle => (Vec3::ZERO, 0.0, 0.0),
    }
}

fn spawn_rig(mut commands: Commands, cameras: Query<Entity, Added<Camera3d>>) {
    for cam in &cameras {
        let rig = commands.spawn((HandRig, Transform::from_translation(HAND_AT - Vec3::Y * 0.5), Visibility::default())).id();
        commands.entity(cam).add_child(rig);
    }
}

/// Keep the hand's item in step with the hotbar, and move the hand.
#[allow(clippy::too_many_arguments)]
fn move_hand(
    mut commands: Commands,
    time: Res<Time>,
    inv: Res<Inventory>,
    mut hands: ResMut<Hands>,
    looks: Option<Res<ItemLooks>>,
    motion: Option<Res<AccumulatedMouseMotion>>,
    player: Option<Single<&crate::Player>>,
    mut rig: Query<(Entity, &mut Transform, &GlobalTransform), With<HandRig>>,
    held: Query<Entity, With<HeldMesh>>,
) {
    let Some(looks) = looks else { return };
    let Ok((rig_e, mut t, g)) = rig.single_mut() else { return };
    let dt = time.delta_secs().min(0.05);
    let want = inv.held().map(|s| s.item);
    // a new thing in hand: drop the hand out of sight, swap, bring it back
    if want != hands.shown {
        hands.raise = (hands.raise - dt * 7.0).max(0.0);
        if hands.raise == 0.0 {
            for e in &held {
                commands.entity(e).despawn();
            }
            hands.shown = want;
            if let Some(item) = want {
                let child = commands.spawn((HeldMesh, hold_pose(item), held_bundle(&looks, item))).id();
                commands.entity(rig_e).add_child(child);
            }
        }
    } else if want.is_some() {
        hands.raise = (hands.raise + dt * 5.0).min(1.0);
    }

    // walking bob, from how fast the eye moves over the ground while on foot
    let on_foot = player.as_ref().is_none_or(|p| !p.flying && p.grounded);
    let vy = player.as_ref().map_or(0.0, |p| p.vertical_speed());
    hands.ground += ((if on_foot { 1.0 } else { 0.0 }) - hands.ground) * (1.0 - (-12.0 * dt).exp());
    // the player's own velocity when there is one: working it out from the hand's last
    // position was noisy frame to frame (and fed the bob back into itself), so the hand shook
    let eye = g.translation() - g.rotation() * HAND_AT;
    let speed = match player.as_ref() {
        Some(p) => p.ground_speed(),
        None => ((eye - hands.last_eye).xz().length() / dt.max(1e-4)).min(10.0),
    };
    hands.last_eye = eye;
    hands.speed += (speed - hands.speed) * (1.0 - (-10.0 * dt).exp());
    let speed = hands.speed;
    hands.bob += dt * speed * 2.2 * hands.ground;
    let stride = (speed / 3.2).min(1.5) * hands.ground;
    let bob = Vec3::new(hands.bob.sin() * 0.012, -(hands.bob.sin().abs()) * 0.016, 0.0) * stride;
    // and the hand lagging behind the look and any jump or landing
    let look = motion.map(|m| m.delta).unwrap_or_default();
    let target = Vec2::new(-look.x, look.y) * 0.0004 + Vec2::new(0.0, -vy * 0.0035);
    hands.sway = hands.sway.lerp(target.clamp(Vec2::splat(-0.045), Vec2::splat(0.045)), 1.0 - (-10.0 * dt).exp());

    let (off, pitch, roll) = motion_pose(hands.motion, hands.t);
    let r = 1.0 - hands.raise;
    let lower = Vec3::new(0.05 * r, -0.45 * r * r, 0.0);
    t.translation = HAND_AT + off + bob + lower + hands.sway.extend(0.0);
    t.rotation = Quat::from_rotation_x(pitch) * Quat::from_rotation_z(roll - 0.3 * r) * Quat::from_rotation_y(hands.sway.x * 2.0);
}

/// Things picked up fly into your hands; things put down drop from them.
fn fly_items(mut commands: Commands, time: Res<Time>, cameras: Query<&GlobalTransform, With<Camera3d>>, mut fly: Query<(Entity, &mut Fly, &mut Transform), Without<Dropping>>, mut drop: Query<(Entity, &mut Dropping, &WorldItem, &mut Transform), Without<Fly>>) {
    let Some(cam) = cameras.iter().next() else { return };
    let to = cam.translation() + cam.rotation() * Vec3::new(0.2, -0.35, -0.3);
    let dt = time.delta_secs();
    for (e, mut f, mut t) in &mut fly {
        f.t += dt;
        let k = (f.t / 0.25).min(1.0);
        let k = k * k;
        t.translation = f.from.lerp(to, k) + Vec3::Y * 0.15 * (k * std::f32::consts::PI).sin();
        t.scale = Vec3::splat(f.scale * (1.0 - 0.7 * k));
        if f.t >= 0.25 {
            commands.entity(e).despawn();
        }
    }
    for (e, mut d, w, mut t) in &mut drop {
        d.t += dt;
        let k = (d.t / 0.22).min(1.0);
        let e2 = 1.0 - (1.0 - k) * (1.0 - k);
        t.translation = d.from.lerp(w.rest.translation, e2) + Vec3::Y * 0.2 * (k * std::f32::consts::PI).sin();
        t.rotation = w.rest.rotation;
        // a little squash as it lands
        let land = ((d.t - 0.22) / 0.12).clamp(0.0, 1.0);
        let squash = if d.t > 0.22 { (land * std::f32::consts::PI).sin() * 0.15 } else { 0.0 };
        t.scale = w.rest.scale * Vec3::new(1.0 + squash, 1.0 - squash, 1.0 + squash);
        if d.t > 0.34 {
            *t = w.rest;
            commands.entity(e).remove::<Dropping>();
        }
    }
}

// ---------------------------------------------------------------------------
// Bits flying about: clods, grass, seed, petals
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Spray {
    Soil,
    Grass,
    Seed,
    Petal,
    Stone,
}

#[derive(Resource)]
pub struct Fx {
    meshes: [Vec<Handle<Mesh>>; 5],
    material: Handle<StandardMaterial>,
}

#[derive(Component)]
struct Bit {
    vel: Vec3,
    spin: Vec3,
    age: f32,
    life: f32,
    size: f32,
    /// stops dead where it lands (seed in a furrow) rather than tumbling on
    sticks: bool,
}

static DICE: AtomicU32 = AtomicU32::new(7);

fn rnd() -> f32 {
    let v = pcg(DICE.fetch_add(0x9e37_79b9, Ordering::Relaxed));
    (v >> 8) as f32 / 16777216.0
}

fn rnd_dir() -> Vec3 {
    Vec3::new(rnd() - 0.5, rnd() - 0.5, rnd() - 0.5).normalize_or(Vec3::Y)
}

/// Throw `n` bits of `kind` out from `at`, roughly along `dir` at `speed`.
pub fn burst(commands: &mut Commands, fx: &Fx, at: Vec3, kind: Spray, n: u32, dir: Vec3, speed: f32) {
    let looks = &fx.meshes[kind as usize];
    for i in 0..n {
        let v = (dir + rnd_dir() * 0.9).normalize() * speed * (0.5 + 0.7 * rnd());
        let size = match kind {
            Spray::Soil | Spray::Stone => 0.6 + 0.9 * rnd(),
            _ => 0.8 + 0.4 * rnd(),
        };
        let life = match kind {
            Spray::Soil | Spray::Stone => 0.9 + 0.5 * rnd(),
            Spray::Grass | Spray::Petal => 1.2 + 0.6 * rnd(),
            Spray::Seed => 1.0,
        };
        commands.spawn((
            Bit { vel: v, spin: rnd_dir() * 12.0, age: 0.0, life, size, sticks: false },
            Mesh3d(looks[i as usize % looks.len()].clone()),
            MeshMaterial3d(fx.material.clone()),
            Transform::from_translation(at + rnd_dir() * 0.08).with_rotation(Quat::from_scaled_axis(rnd_dir() * 3.0)).with_scale(Vec3::splat(size)),
            NotShadowCaster,
        ));
    }
}

/// Seed thrown from the hand to land in the furrow at `to`.
fn toss(commands: &mut Commands, fx: &Fx, from: Vec3, to: Vec3, n: u32) {
    let looks = &fx.meshes[Spray::Seed as usize];
    for i in 0..n {
        let t = SEED_FALL * (0.8 + 0.4 * rnd());
        let land = to + Vec3::new(rnd() - 0.5, 0.0, rnd() - 0.5) * 0.3;
        let vel = (land - from) / t - GRAVITY * 0.5 * t;
        commands.spawn((
            Bit { vel, spin: rnd_dir() * 8.0, age: 0.0, life: t + 0.6, size: 1.0, sticks: true },
            Mesh3d(looks[i as usize % looks.len()].clone()),
            MeshMaterial3d(fx.material.clone()),
            Transform::from_translation(from),
            NotShadowCaster,
        ));
    }
}

fn fly_bits(mut commands: Commands, time: Res<Time>, mut bits: Query<(Entity, &mut Bit, &mut Transform)>) {
    let dt = time.delta_secs().min(0.05);
    for (e, mut b, mut t) in &mut bits {
        b.age += dt;
        if b.age >= b.life {
            commands.entity(e).despawn();
            continue;
        }
        // light things flutter down slow
        let drag = if b.sticks { 0.0 } else { 1.2 };
        let v = b.vel + GRAVITY * dt;
        b.vel = v * (1.0 - drag * dt * 0.5);
        let mut p = t.translation + b.vel * dt;
        let g = crate::house::floor_at(p.xz(), p.y) + 0.01;
        if p.y < g {
            p.y = g;
            if b.sticks {
                b.vel = Vec3::ZERO;
                b.spin = Vec3::ZERO;
            } else {
                b.vel = Vec3::new(b.vel.x * 0.4, -b.vel.y * 0.25, b.vel.z * 0.4);
                b.spin *= 0.5;
            }
        }
        t.translation = p;
        let spin = b.spin * dt;
        t.rotate(Quat::from_scaled_axis(spin));
        // shrink away at the end
        let fade = ((b.life - b.age) / 0.3).clamp(0.0, 1.0);
        t.scale = Vec3::splat(b.size * fade);
    }
}

fn setup_fx(mut commands: Commands, mut meshes: ResMut<Assets<Mesh>>, mut materials: ResMut<Assets<StandardMaterial>>) {
    let cube = |meshes: &mut Assets<Mesh>, scale: f32, col: Vec3| -> Handle<Mesh> {
        let mut b = MiniVoxelBuilder::new(scale);
        b.set(IVec3::ZERO, col);
        meshes.add(b.build())
    };
    let soil = vec![
        cube(&mut meshes, 0.055, srgb(0.36, 0.24, 0.13)),
        cube(&mut meshes, 0.045, srgb(0.28, 0.18, 0.10)),
        cube(&mut meshes, 0.062, srgb(0.42, 0.29, 0.16)),
    ];
    let grass = vec![
        cube(&mut meshes, 0.045, srgb(0.32, 0.56, 0.15)),
        cube(&mut meshes, 0.040, srgb(0.48, 0.68, 0.19)),
        cube(&mut meshes, 0.050, srgb(0.22, 0.44, 0.12)),
    ];
    let seed = vec![
        cube(&mut meshes, 0.022, srgb(0.22, 0.16, 0.10)),
        cube(&mut meshes, 0.020, srgb(0.30, 0.22, 0.13)),
        cube(&mut meshes, 0.024, srgb(0.18, 0.12, 0.08)),
    ];
    let petal = vec![
        cube(&mut meshes, 0.042, srgb(0.99, 0.80, 0.09)),
        cube(&mut meshes, 0.036, srgb(0.95, 0.62, 0.05)),
        cube(&mut meshes, 0.046, srgb(1.00, 0.86, 0.18)),
    ];
    let stone = vec![
        cube(&mut meshes, 0.048, srgb(0.54, 0.53, 0.50)),
        cube(&mut meshes, 0.040, srgb(0.42, 0.41, 0.40)),
        cube(&mut meshes, 0.054, srgb(0.66, 0.64, 0.60)),
    ];
    let material = materials.add(StandardMaterial {
        base_color: Color::WHITE,
        perceptual_roughness: 0.90,
        reflectance: 0.18,
        ..default()
    });
    commands.insert_resource(Fx { meshes: [soil, grass, seed, petal, stone], material });
}

/// For the windowless renders: keep digging the turf by the demo plot
/// (VILLAGE_AUTODIG=1), so the pictures catch it mid-swing.
fn autodig(mut hands: ResMut<Hands>, mut n: Local<u32>) {
    if hands.busy() {
        return;
    }
    let cells = [IVec2::new(-4, -3), IVec2::new(-4, -2), IVec2::new(-3, -3), IVec2::new(-3, -2), IVec2::new(-4, -4), IVec2::new(-3, -4)];
    let cell = cells[*n as usize % cells.len()];
    *n += 1;
    let c = cell.as_vec2() + 0.5;
    hands.start(Motion::Swing, cell, Vec3::new(c.x, terrain::height(c), c.y));
}

pub struct HandsPlugin;

impl Plugin for HandsPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<Aim>()
            .init_resource::<Hands>()
            .add_systems(Startup, setup_fx)
            .add_systems(Update, (spawn_rig, aim, use_hands, run_motion, move_hand, fly_items, fly_bits).chain());
        if std::env::var("VILLAGE_AUTODIG").is_ok() {
            app.add_systems(Update, autodig.before(run_motion));
        }
    }
}
