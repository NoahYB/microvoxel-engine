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
    pbr::ExtendedMaterial,
    prelude::*,
    window::{CursorGrabMode, CursorOptions},
};

use crate::crops::{Action, Crop, Field, SEED_FALL};
use crate::farm::{Builder, PLAIN, Weathered, Wear, srgb};
use crate::items::{Inventory, Item, ItemLooks, Stack, WorldItem, held_bundle, spawn_world_item, table_hit};
use crate::terrain::{self, pcg};

/// How far away you can reach, from your eye.
pub const REACH: f32 = 4.5;
const GRAVITY: Vec3 = Vec3::new(0.0, -9.8, 0.0);

// ---------------------------------------------------------------------------
// Aiming
// ---------------------------------------------------------------------------

/// What's under the crosshair.
#[derive(Resource, Default)]
pub struct Aim {
    /// something lying about you could pick up
    pub item: Option<Entity>,
    /// where something could be put down: the table top or the ground
    pub spot: Option<Vec3>,
    /// the patch of ground, and what your hand would do there
    pub cell: Option<(IVec2, Action)>,
    /// what to tell the player about it
    pub hint: String,
}

fn ray_ground(o: Vec3, d: Vec3) -> Option<f32> {
    let mut t = 0.2;
    while t < REACH {
        let p = o + d * t;
        if p.y < terrain::height(p.xz()) {
            return Some(t);
        }
        t += 0.04;
    }
    None
}

/// Find what's under the crosshair, and mark it.
#[allow(clippy::too_many_arguments)]
fn aim(
    mut aim: ResMut<Aim>,
    field: Res<Field>,
    inv: Res<Inventory>,
    piano: Option<Res<crate::piano::PianoState>>,
    cameras: Query<&GlobalTransform, With<Camera3d>>,
    mut items: Query<(Entity, &WorldItem, &mut Transform), Without<Dropping>>,
    time: Res<Time>,
    mut gizmos: Gizmos,
) {
    if let Some(p) = piano.as_ref().filter(|p| !p.hint.is_empty()) {
        *aim = Aim { hint: p.hint.clone(), ..default() };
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
    let table = table_hit(o, d, REACH);
    let house = crate::house::ray_hit(o, d, REACH);
    let ground = ray_ground(o, d);
    let held = inv.held();
    *aim = Aim::default();
    let nearest = [best_item.map(|b| b.1), table, house.map(|h| h.0), ground]
        .into_iter()
        .flatten()
        .fold(f32::MAX, f32::min);
    if let Some((e, t)) = best_item.filter(|b| b.1 <= nearest) {
        aim.item = Some(e);
        aim.spot = Some(o + d * t);
    } else if table.is_some_and(|t| t <= nearest) {
        aim.spot = Some(o + d * table.unwrap());
    } else if let Some((t, on_floor)) = house.filter(|h| h.0 <= nearest) {
        if on_floor {
            aim.spot = Some(o + d * t);
        }
    } else if let Some(t) = ground {
        let p = o + d * t;
        let cell = p.xz().floor().as_ivec2();
        let action = field.action(cell, held.map(|s| s.item));
        aim.spot = Some(Vec3::new(p.x, terrain::height(p.xz()), p.z));
        aim.cell = Some((cell, action));
        outline(&mut gizmos, cell, action.doable());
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
    } else if let Some((_, a)) = aim.cell {
        hint = a.describe();
    }
    if held.is_some() && aim.spot.is_some() && aim.item.is_none() {
        if !hint.is_empty() {
            hint += "    ";
        }
        hint += "Q: put down";
    }
    aim.hint = hint;
}

fn outline(gizmos: &mut Gizmos, cell: IVec2, doable: bool) {
    let colour = if doable { Color::srgb(1.0, 0.95, 0.7) } else { Color::srgba(1.0, 1.0, 1.0, 0.35) };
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
    /// the item on show in the hand, and how far raised (0 down out of sight, 1 up)
    shown: Option<Item>,
    raise: f32,
    /// walking bob, and the lag of the hand behind the look and jump
    bob: f32,
    ground: f32,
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
        Hands { motion: Motion::Idle, t: 0.0, fired: false, cell: IVec2::ZERO, spot: Vec3::ZERO, shown: None, raise: 0.0, bob: 0.0, ground: 1.0, sway: Vec2::ZERO, last_eye: Vec3::ZERO, frozen }
    }
}

impl Hands {
    fn start(&mut self, m: Motion, cell: IVec2, spot: Vec3) {
        self.motion = m;
        self.t = 0.0;
        self.fired = false;
        self.cell = cell;
        self.spot = spot;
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
    mut hands: ResMut<Hands>,
    mut inv: ResMut<Inventory>,
    looks: Option<Res<ItemLooks>>,
    mut items: Query<(&mut WorldItem, &Transform)>,
    rig: Query<&GlobalTransform, With<HandRig>>,
) {
    if piano.as_ref().is_some_and(|p| p.hovered.is_some() || p.consumed_click) {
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

    // use it on the ground: hold the button to keep at it
    if !mouse.pressed(MouseButton::Left) {
        return;
    }
    let Some((cell, action)) = aim.cell else { return };
    let spot = aim.spot.unwrap_or_default();
    match action {
        Action::Till => hands.start(Motion::Swing, cell, spot),
        Action::Sow(_) => hands.start(Motion::Sow, cell, spot),
        Action::Harvest(_) => hands.start(Motion::Pull, cell, spot),
        // a swing at nothing, so the click isn't dead
        _ if clicked && held == Some(Item::Hoe) => hands.start(Motion::Swing, cell, spot),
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
    mut inv: ResMut<Inventory>,
    fx: Option<Res<Fx>>,
    looks: Option<Res<ItemLooks>>,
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
            Motion::Swing if field.action(cell, held) == Action::Till => {
                field.work(cell, &mut inv);
                if let Some(fx) = &fx {
                    let up = (Vec3::Y * 1.0 + away * 0.6).normalize();
                    burst(&mut commands, fx, spot + Vec3::Y * 0.03, Spray::Soil, 14, up, 2.6);
                    burst(&mut commands, fx, spot + Vec3::Y * 0.05, Spray::Grass, 12, up, 2.2);
                }
            }
            Motion::Swing => {
                // a knock on hard ground: a puff, nothing more
                if let Some(fx) = &fx {
                    burst(&mut commands, fx, spot + Vec3::Y * 0.03, Spray::Soil, 3, Vec3::Y, 1.0);
                }
            }
            Motion::Sow => {
                if let Action::Sow(_) = field.action(cell, held) {
                    let hand = rig.iter().next().map(|g| g.translation()).unwrap_or(spot);
                    field.work(cell, &mut inv);
                    if let Some(fx) = &fx {
                        let to = (cell.as_vec2() + 0.5).extend(0.0).xzy();
                        let to = to.with_y(terrain::height(to.xz()));
                        toss(&mut commands, fx, hand, to, 6);
                    }
                }
            }
            Motion::Pull => {
                let (_, got) = field.work(cell, &mut inv);
                // what didn't fit in the pack is left on the ground
                if let (Some(got), Some(looks)) = (got, &looks) {
                    let p = (cell.as_vec2() + 0.5).extend(0.0).xzy();
                    let p = p.with_y(terrain::height(p.xz()));
                    let items = [Item::Produce(got.crop), Item::Seeds(got.crop)];
                    for (k, (item, n)) in items.iter().zip(got.spilled).enumerate() {
                        if n > 0 {
                            spawn_world_item(&mut commands, looks, Stack::new(*item, n), p + Vec3::X * 0.25 * k as f32, k as f32);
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
            // gripped low at the right, the handle rising across toward the
            // middle, the blade at its top turned to show its face
            let along = Vec3::new(-0.46, 0.77, -0.46).normalize();
            let face = Vec3::new(0.3, 0.2, 1.0);
            let z = (face - along * face.dot(along)).normalize();
            let x = along.cross(z);
            Transform::from_rotation(Quat::from_mat3(&Mat3::from_cols(x, along, z))).with_translation(Vec3::new(0.18, -0.14, 0.08)).with_scale(Vec3::splat(0.5))
        }
        Item::Seeds(_) => Transform::from_rotation(Quat::from_rotation_y(-0.35) * Quat::from_rotation_x(0.15)).with_translation(Vec3::new(0.0, -0.03, -0.04)).with_scale(Vec3::splat(0.65)),
        Item::Produce(Crop::Radish) => Transform::from_rotation(Quat::from_rotation_z(0.5) * Quat::from_rotation_y(0.6)).with_translation(Vec3::new(0.0, -0.03, -0.04)).with_scale(Vec3::splat(0.85)),
        Item::Produce(Crop::Sunflower) => Transform::from_rotation(Quat::from_rotation_x(1.25) * Quat::from_rotation_z(0.2)).with_translation(Vec3::new(0.0, 0.07, -0.06)).with_scale(Vec3::splat(0.3)),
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
    let eye = g.translation() - g.rotation() * HAND_AT;
    let speed = ((eye - hands.last_eye).xz().length() / dt.max(1e-4)).min(10.0);
    hands.last_eye = eye;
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
}

#[derive(Resource)]
pub struct Fx {
    meshes: [Vec<Handle<Mesh>>; 4],
    material: Handle<Weathered>,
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
            Spray::Soil => 0.6 + 0.9 * rnd(),
            _ => 0.8 + 0.4 * rnd(),
        };
        let life = match kind {
            Spray::Soil => 0.9 + 0.5 * rnd(),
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

fn setup_fx(mut commands: Commands, mut meshes: ResMut<Assets<Mesh>>, mut materials: ResMut<Assets<Weathered>>) {
    let mut make = |f: &dyn Fn(&mut Builder)| -> Vec<Handle<Mesh>> {
        (0..3)
            .map(|i| {
                let mut b = Builder::new(90 + i);
                f(&mut b);
                meshes.add(b.geo[PLAIN].mesh())
            })
            .collect()
    };
    let soil = make(&|b| {
        let c = b.tint(srgb(0.34, 0.23, 0.13), 0.4);
        b.blob(PLAIN, Vec3::ZERO, Vec3::new(0.034, 0.028, 0.03), 6, 4, c, Vec3::ZERO, 0.3, 0.4);
    });
    let grass = make(&|b| {
        let tip = b.tint(srgb(0.55, 0.70, 0.20), 0.3);
        for k in 0..3 {
            let a = k as f32 * 2.1 + b.rnd();
            b.leaf(Vec3::ZERO, Vec3::new(a.cos(), 0.3, a.sin()).normalize(), Vec3::Y, 0.13, 0.016, 0.3, 0.2, srgb(0.25, 0.45, 0.12), tip);
        }
        b.blob(PLAIN, Vec3::ZERO, Vec3::splat(0.015), 5, 3, srgb(0.30, 0.20, 0.11), Vec3::ZERO, 0.3, 0.3);
    });
    let seed = make(&|b| {
        b.blob(PLAIN, Vec3::ZERO, Vec3::new(0.009, 0.006, 0.012), 5, 3, srgb(0.22, 0.16, 0.10), Vec3::ZERO, 0.1, 0.3);
    });
    let petal = make(&|b| {
        b.leaf(Vec3::ZERO, Vec3::X, Vec3::Y, 0.06, 0.03, 0.2, 0.3, srgb(0.95, 0.62, 0.05), srgb(1.0, 0.8, 0.1));
    });
    let material = materials.add(ExtendedMaterial {
        base: StandardMaterial { perceptual_roughness: 0.9, reflectance: 0.2, double_sided: true, cull_mode: None, ..default() },
        extension: Wear { kind: Vec4::new(PLAIN as f32, 0.0, 0.0, 0.0) },
    });
    commands.insert_resource(Fx { meshes: [soil, grass, seed, petal], material });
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
