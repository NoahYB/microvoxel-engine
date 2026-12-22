//! Slow, readable life around the farm. The idea is a few things worth watching
//! rather than many things twinkling: smoke leaning off the chimney, a duck with
//! her brood on the river, rabbits that graze until you come close, small birds
//! on the fence that burst up as you pass and drift back once you've gone, and
//! now and then a leaf coming down under the old oak.

use std::f32::consts::{PI, TAU};

use bevy::{light::NotShadowCaster, prelude::*};

use crate::catalog::removed;
use crate::{
    Player, farm, house,
    light::Look,
    terrain::{self, WATER_Y, hash2, smoothstep},
    voxel::{VOX, VOX_PER_M},
    voxel_mesh::MiniVoxelBuilder,
};

fn rnd(i: u32, salt: u32) -> f32 {
    hash2(IVec2::new(i as i32, 17), salt)
}

fn lin(r: f32, g: f32, b: f32) -> Vec3 {
    let c = Color::srgb(r, g, b).to_linear();
    Vec3::new(c.red, c.green, c.blue)
}

/// The top of the voxel ground.
fn ground(p: Vec2) -> f32 {
    ((terrain::height(p) * VOX_PER_M).floor() + 1.0) * VOX
}

/// Turn a model that faces -Z toward `dir` (x, z).
fn facing(dir: Vec2) -> Quat {
    Quat::from_rotation_y((-dir.x).atan2(-dir.y))
}

// ---------------------------------------------------------------------------
// Models, facing -Z, feet at y = 0
// ---------------------------------------------------------------------------

pub(crate) fn rabbit_mesh() -> Mesh {
    let mut b = MiniVoxelBuilder::new(0.05);
    let fur = lin(0.56, 0.43, 0.31);
    let back = lin(0.47, 0.35, 0.25);
    let pale = lin(0.93, 0.89, 0.82);
    let dark = lin(0.12, 0.09, 0.08);
    b.fill_box(IVec3::new(-2, 0, -1), IVec3::new(1, 3, 3), fur);
    b.fill_box(IVec3::new(-2, 4, 0), IVec3::new(1, 4, 3), back);
    b.fill_box(IVec3::new(-1, 1, 4), IVec3::new(0, 2, 4), pale);
    b.fill_box(IVec3::new(-2, 0, -3), IVec3::new(-2, 0, -2), pale);
    b.fill_box(IVec3::new(1, 0, -3), IVec3::new(1, 0, -2), pale);
    b.fill_box(IVec3::new(-2, 3, -4), IVec3::new(1, 5, -2), fur);
    b.fill_box(IVec3::new(-1, 3, -5), IVec3::new(0, 4, -5), pale);
    b.set(IVec3::new(-2, 5, -4), dark);
    b.set(IVec3::new(1, 5, -4), dark);
    b.fill_box(IVec3::new(-2, 6, -2), IVec3::new(-2, 9, -2), back);
    b.fill_box(IVec3::new(1, 6, -2), IVec3::new(1, 9, -2), back);
    b.build()
}

/// A mallard hen, or (`chick`) a duckling.
pub(crate) fn duck_mesh(chick: bool) -> Mesh {
    let mut b = MiniVoxelBuilder::new(if chick { 0.032 } else { 0.06 });
    let (body, wing, head) = if chick {
        (lin(0.95, 0.80, 0.34), lin(0.70, 0.54, 0.24), lin(0.96, 0.83, 0.40))
    } else {
        (lin(0.62, 0.48, 0.34), lin(0.44, 0.33, 0.24), lin(0.55, 0.42, 0.29))
    };
    let bill = lin(0.90, 0.55, 0.18);
    b.fill_box(IVec3::new(-2, -1, -2), IVec3::new(1, 1, 3), body);
    b.fill_box(IVec3::new(-2, 2, 0), IVec3::new(1, 2, 3), wing);
    b.fill_box(IVec3::new(-1, 2, 4), IVec3::new(0, 3, 4), wing);
    b.fill_box(IVec3::new(-1, 1, -4), IVec3::new(0, 5, -3), head);
    b.fill_box(IVec3::new(-1, 4, -6), IVec3::new(0, 4, -5), bill);
    b.build()
}

pub(crate) fn robin_mesh() -> Mesh {
    let mut b = MiniVoxelBuilder::new(0.032);
    let back = lin(0.38, 0.31, 0.25);
    let breast = lin(0.86, 0.36, 0.16);
    let belly = lin(0.88, 0.84, 0.76);
    let dark = lin(0.12, 0.10, 0.09);
    b.fill_box(IVec3::new(-1, 1, -1), IVec3::new(0, 2, 1), belly);
    b.fill_box(IVec3::new(-1, 3, -1), IVec3::new(0, 3, 2), back);
    b.fill_box(IVec3::new(-1, 2, -2), IVec3::new(0, 4, -2), breast);
    b.fill_box(IVec3::new(-1, 4, -1), IVec3::new(0, 5, 0), back);
    b.fill_box(IVec3::new(-1, 5, -2), IVec3::new(0, 5, -2), back);
    b.fill_box(IVec3::new(-1, 3, 3), IVec3::new(0, 3, 4), dark);
    b.set(IVec3::new(-1, 0, 0), dark);
    b.set(IVec3::new(0, 0, 0), dark);
    b.build()
}

/// A flat wing whose root is at x = 0.
pub(crate) fn wing_mesh(side: i32) -> Mesh {
    let mut b = MiniVoxelBuilder::new(0.032);
    let c = lin(0.33, 0.27, 0.22);
    let (x0, x1) = if side < 0 { (-5, -1) } else { (0, 4) };
    b.fill_box(IVec3::new(x0, 0, -1), IVec3::new(x1, 0, 1), c);
    b.build()
}

// ---------------------------------------------------------------------------
// Parts
// ---------------------------------------------------------------------------

#[derive(Component)]
struct Smoke(f32);

#[derive(Component)]
struct FallingLeaf(u32);

/// How far behind the hen, in seconds.
#[derive(Component)]
struct Duck(f32);

#[derive(Component)]
struct Rabbit {
    id: u32,
    home: Vec2,
    from: Vec2,
    to: Vec2,
    /// progress along from → to, and how long it rests before the next trip
    t: f32,
    rest: f32,
    trips: u32,
    bolting: bool,
}

#[derive(Component)]
struct FenceBird {
    id: u32,
    perch: Vec3,
    /// seconds since taking off, or None when perched
    flight: Option<f32>,
    away: Vec2,
}

#[derive(Component)]
struct BirdWing(f32);

pub(crate) const SMOKE: u32 = 11;
const SMOKE_LIFE: f32 = 13.0;
pub(crate) const LEAVES: u32 = 12;
/// Where the rabbits live: three on the short grass of the yard, where you can see
/// them, and three out in the meadow.
/// Green, and turned.
pub(crate) const LEAF_COLOURS: [(f32, f32, f32); 2] = [(0.46, 0.60, 0.16), (0.76, 0.62, 0.20)];
pub(crate) const RABBITS: [(f32, f32); 6] = [(-9.5, 4.6), (-11.2, 6.0), (-13.5, 3.5), (9.0, 8.5), (3.0, 18.0), (15.0, -4.0)];
const OAK: Vec2 = Vec2::new(-5.0, 27.0);

/// Inside the yard fence (1), outside it (-1), or too near the fence to stand (0)?
fn yard_side(p: Vec2) -> i32 {
    // the fence runs round x -17..2, z -12..12 (farm.rs)
    let d = (p.x - 2.0).max(-17.0 - p.x).max(p.y - 12.0).max(-12.0 - p.y);
    if d < -0.8 { 1 } else if d > 0.8 { -1 } else { 0 }
}

/// Is this somewhere a rabbit could be: dry, clear of the fence, the house and the oak?
fn open_ground(p: Vec2) -> bool {
    yard_side(p) != 0 && !house::under_house(p) && terrain::river_dist(p) > terrain::RIVER_HALF + 2.5 && p.distance(OAK) > 3.0
}

/// Spots along the top of the painted fence, spread well apart.
pub(crate) fn perches() -> Vec<Vec3> {
    let mut out: Vec<Vec3> = vec![];
    let painted = &farm::farm().geo[farm::PAINTED];
    for p in painted.idx.iter().map(|&i| painted.pos[i as usize]) {
        let up = p.y - terrain::height(p.xz());
        if up > 1.3 && p.xz().length() < 24.0 && out.iter().all(|q| q.distance(p) > 5.5) {
            // on top of the voxel the post was stamped into
            out.push(Vec3::new(p.x, ((p.y * VOX_PER_M).floor() + 1.0) * VOX, p.z));
        }
    }
    out.truncate(6);
    out
}

fn setup(mut commands: Commands, mut meshes: ResMut<Assets<Mesh>>, mut materials: ResMut<Assets<StandardMaterial>>) {
    let coat = materials.add(StandardMaterial { perceptual_roughness: 0.95, reflectance: 0.08, ..default() });

    // smoke: a string of soft grey blocks
    let puff = meshes.add(Cuboid::from_length(1.0));
    let smoke = materials.add(StandardMaterial {
        base_color: Color::srgba(0.90, 0.89, 0.87, 0.34),
        alpha_mode: AlphaMode::Blend,
        perceptual_roughness: 1.0,
        reflectance: 0.0,
        ..default()
    });
    for i in 0..if removed("chimney_smoke") { 0 } else { SMOKE } {
        commands.spawn((
            Smoke(i as f32 / SMOKE as f32),
            Mesh3d(puff.clone()),
            MeshMaterial3d(smoke.clone()),
            Transform::from_scale(Vec3::ZERO),
            NotShadowCaster,
        ));
    }

    let leaf = meshes.add(Cuboid::new(0.11, 0.018, 0.075));
    let leaf_mats = LEAF_COLOURS.map(|(r, g, b)| {
        materials.add(StandardMaterial { base_color: Color::srgb(r, g, b), perceptual_roughness: 0.9, ..default() })
    });
    for i in 0..if removed("falling_leaves") { 0 } else { LEAVES } {
        commands.spawn((
            FallingLeaf(i),
            Mesh3d(leaf.clone()),
            MeshMaterial3d(leaf_mats[(i % 2) as usize].clone()),
            Transform::from_scale(Vec3::ZERO),
            NotShadowCaster,
        ));
    }

    let hen = meshes.add(duck_mesh(false));
    let chick = meshes.add(duck_mesh(true));
    for i in 0..5 {
        if removed(if i == 0 { "duck" } else { "duckling" }) {
            continue;
        }
        commands.spawn((
            Duck(if i == 0 { 0.0 } else { 1.1 + i as f32 * 0.75 }),
            Mesh3d(if i == 0 { hen.clone() } else { chick.clone() }),
            MeshMaterial3d(coat.clone()),
            Transform::default(),
        ));
    }

    let rabbit = meshes.add(rabbit_mesh());
    for (i, home) in RABBITS.into_iter().enumerate().filter(|_| !removed("rabbit")) {
        let home = Vec2::from(home);
        commands.spawn((
            Rabbit { id: i as u32, home, from: home, to: home, t: 1.0, rest: 1.0 + 4.0 * rnd(i as u32, 1), trips: 0, bolting: false },
            Mesh3d(rabbit.clone()),
            MeshMaterial3d(coat.clone()),
            Transform::from_xyz(home.x, ground(home), home.y).with_rotation(Quat::from_rotation_y(rnd(i as u32, 2) * TAU)),
        ));
    }

    let robin = meshes.add(robin_mesh());
    let wings = [meshes.add(wing_mesh(-1)), meshes.add(wing_mesh(1))];
    for (i, perch) in perches().into_iter().enumerate().filter(|_| !removed("robin")) {
        commands
            .spawn((
                FenceBird { id: i as u32, perch, flight: None, away: Vec2::X },
                Mesh3d(robin.clone()),
                MeshMaterial3d(coat.clone()),
                Transform::from_translation(perch).with_rotation(Quat::from_rotation_y(rnd(i as u32, 3) * TAU)),
                Visibility::default(),
            ))
            .with_children(|b| {
                for (k, side) in [-1.0_f32, 1.0].into_iter().enumerate() {
                    b.spawn((
                        BirdWing(side),
                        Mesh3d(wings[k].clone()),
                        MeshMaterial3d(coat.clone()),
                        Transform::from_xyz(0.03 * side, 0.12, 0.0).with_scale(Vec3::ZERO),
                        NotShadowCaster,
                    ));
                }
            });
    }
}

// ---------------------------------------------------------------------------
// Motion
// ---------------------------------------------------------------------------

fn drift_smoke(time: Res<Time>, mut puffs: Query<(&Smoke, &mut Transform)>) {
    let t = time.elapsed_secs();
    let flue = house::HOUSE_ORIGIN + Vec3::new(-6.84, 6.5, 0.0);
    for (s, mut tf) in &mut puffs {
        let u = (t / SMOKE_LIFE + s.0).fract();
        // rises quickly, then leans over and goes with the wind
        let along = u * u * 7.5;
        let curl = (t * 0.5 + s.0 * TAU * 2.0).sin() * 0.35 * u;
        tf.translation = flue + Vec3::new(0.86 * along - 0.51 * curl, 5.2 * u.powf(0.7), 0.51 * along + 0.86 * curl);
        let size = 0.30 + 1.0 * u.sqrt();
        tf.scale = Vec3::splat(size * smoothstep(0.0, 0.06, u) * (1.0 - smoothstep(0.55, 1.0, u)));
        tf.rotation = Quat::from_rotation_y(s.0 * 9.0 + t * 0.12) * Quat::from_rotation_x(u * 0.9);
    }
}

fn drop_leaves(time: Res<Time>, mut leaves: Query<(&FallingLeaf, &mut Transform)>) {
    let t = time.elapsed_secs();
    for (l, mut tf) in &mut leaves {
        let period = 15.0 + 9.0 * rnd(l.0, 21);
        let clock = t / period + rnd(l.0, 22);
        let (turn, u) = (clock.floor() as u32, clock.fract());
        let salt = 23 + turn.wrapping_mul(7) % 9973;
        let (a, r) = (rnd(l.0, salt) * TAU, 3.0 + 7.0 * rnd(l.0, salt + 1).sqrt());
        let start = OAK + Vec2::from_angle(a) * r;
        let swing = (t * 1.7 + l.0 as f32).sin();
        // falls for the first two thirds, then lies a while and is gone
        let fall = (u / 0.66).min(1.0);
        let loose = if fall < 1.0 { 1.0 } else { 0.0 };
        let p = start + Vec2::new(0.86, 0.51) * fall * 3.0 + Vec2::new(-0.51, 0.86) * swing * 0.35 * loose;
        let floor = ground(p) + 0.02;
        tf.translation = Vec3::new(p.x, floor + (1.0 - fall) * 8.0, p.y);
        tf.rotation = Quat::from_rotation_y(l.0 as f32 + fall * 5.0) * Quat::from_rotation_z(swing * 0.7 * loose);
        tf.scale = Vec3::splat(smoothstep(0.0, 0.03, u) * (1.0 - smoothstep(0.92, 1.0, u)));
    }
}

/// Where the hen is at time `t`: a slow beat up and down the river's far side.
fn duck_path(t: f32) -> Vec2 {
    let z = 4.0 + 17.0 * (t * 0.045).sin();
    Vec2::new(terrain::river_x(z) - 1.4 + 0.9 * (t * 0.09).cos(), z)
}

fn paddle(time: Res<Time>, mut ducks: Query<(&Duck, &mut Transform)>) {
    let t = time.elapsed_secs() + 20.0;
    for (d, mut tf) in &mut ducks {
        let own = t - d.0;
        let wander = if d.0 > 0.0 { (t * 0.8 + d.0 * 3.0).sin() * 0.12 } else { 0.0 };
        let p = duck_path(own);
        let dir = duck_path(own + 0.2) - duck_path(own - 0.2);
        tf.translation = Vec3::new(p.x + wander, WATER_Y + 0.015 * (t * 2.1 + d.0 * 2.0).sin(), p.y);
        // near the ends of the beat they hardly move; hold the last heading
        if dir.length() > 0.02 {
            tf.rotation = tf.rotation.slerp(facing(dir), (time.delta_secs() * 2.0).min(1.0));
        }
    }
}

fn hop(time: Res<Time>, player: Query<&Transform, (With<Player>, Without<Rabbit>)>, mut rabbits: Query<(&mut Rabbit, &mut Transform)>) {
    let dt = time.delta_secs();
    let Ok(player) = player.single() else { return };
    let you = player.translation.xz();
    for (mut r, mut tf) in &mut rabbits {
        let here = tf.translation.xz();
        let near = here.distance(you);
        let startled = near < 5.0 && !r.bolting;
        r.rest -= dt;
        if startled || (r.t >= 1.0 && r.rest <= 0.0) {
            r.trips = r.trips.wrapping_add(1);
            // look for somewhere to go; if there's nowhere good, stay and try again shortly
            let mut best = None;
            for k in 0..8u32 {
                let salt = r.trips.wrapping_mul(31).wrapping_add(k) % 99991;
                let goal = if startled {
                    let away = (here - you).normalize_or(Vec2::X);
                    here + Vec2::from_angle((rnd(r.id, salt) - 0.5) * (0.6 + k as f32 * 0.5)).rotate(away) * (7.0 + 3.0 * rnd(r.id, salt + 1))
                } else {
                    let step = Vec2::from_angle(rnd(r.id, salt) * TAU) * (0.7 + 1.6 * rnd(r.id, salt + 1));
                    // once you're gone it works its way back home
                    here + step + (r.home - here).clamp_length_max(1.5) * 0.6
                };
                let clear = (0..=6).all(|i| open_ground(here.lerp(goal, i as f32 / 6.0)));
                if clear && goal.distance(you) > 4.0 {
                    best = Some(goal);
                    break;
                }
            }
            if let Some(goal) = best {
                (r.from, r.to, r.t, r.bolting) = (here, goal, 0.0, startled);
            }
            r.rest = 3.0 + 7.0 * rnd(r.id, r.trips % 9973 + 5);
        }
        if r.t < 1.0 {
            let len = r.from.distance(r.to).max(0.1);
            let (speed, stride) = if r.bolting { (6.0, 1.15) } else { (1.3, 0.5) };
            r.t = (r.t + dt * speed / len).min(1.0);
            let p = r.from.lerp(r.to, r.t);
            let hops = (len / stride).ceil();
            let phase = (r.t * hops).fract();
            let lift = if r.t < 1.0 { (phase * PI).sin() } else { 0.0 };
            tf.translation = Vec3::new(p.x, ground(p) + lift * stride * 0.28, p.y);
            tf.rotation = facing(r.to - r.from) * Quat::from_rotation_x((0.5 - phase) * 0.6 * lift);
            if r.t >= 1.0 {
                r.bolting = false;
            }
        } else {
            // grazing: head down, a small nibble; upright and still if you're about
            let nibble = if near < 9.0 { 0.10 } else { -0.10 + 0.03 * (time.elapsed_secs() * 7.0 + r.id as f32).sin() };
            let (yaw, _, _) = tf.rotation.to_euler(EulerRot::YXZ);
            let want = Quat::from_rotation_y(yaw) * Quat::from_rotation_x(nibble);
            tf.rotation = tf.rotation.slerp(want, (dt * 6.0).min(1.0));
        }
    }
}

fn flit(
    time: Res<Time>,
    look: Res<Look>,
    player: Query<&Transform, (With<Player>, Without<FenceBird>, Without<BirdWing>)>,
    mut birds: Query<(&mut FenceBird, &mut Transform, &Children), Without<BirdWing>>,
    mut wings: Query<(&BirdWing, &mut Transform), Without<FenceBird>>,
) {
    /// out, a wide turn, and back
    const LOOP: f32 = 9.0;
    let (t, dt) = (time.elapsed_secs(), time.delta_secs());
    let Ok(player) = player.single() else { return };
    let you = player.translation.xz();
    for (mut b, mut tf, parts) in &mut birds {
        let near = b.perch.xz().distance(you);
        let turn = (t * 0.35 + b.id as f32 * 1.7).floor();
        match b.flight {
            None => {
                // little turns on the perch
                let yaw = rnd(b.id, turn as u32 % 9973 + 40) * TAU;
                tf.rotation = tf.rotation.slerp(Quat::from_rotation_y(yaw), (dt * 9.0).min(1.0));
                if near < 4.5 && look.night < 0.7 {
                    b.away = (b.perch.xz() - you).normalize_or(Vec2::X);
                    b.flight = Some(0.0);
                }
            }
            Some(f) => {
                let mut f = f + dt;
                // circle wide until you've moved off, then come home
                if f > LOOP * 0.5 && near < 8.0 {
                    f = LOOP * 0.5;
                }
                let at = |f: f32| {
                    let u = (f / LOOP).clamp(0.0, 1.0);
                    let out = (u * PI).sin();
                    let side = (u * TAU).sin() * 5.0;
                    let p = b.away * out * 15.0 + b.away.perp() * side;
                    b.perch + Vec3::new(p.x, out.powf(0.7) * 7.0, p.y)
                };
                // while waiting, wheel round the far end of the loop
                let waiting = if f == LOOP * 0.5 { 1.0 } else { 0.0 };
                let wheel = Vec3::new((t * 0.9).cos(), 0.0, (t * 0.9).sin()) * 2.5 * waiting;
                let goal = at(f) + wheel;
                let before = tf.translation;
                tf.translation = if f < 1.0 { goal } else { before.lerp(goal, (dt * 6.0).min(1.0)) };
                let vel = tf.translation - before;
                if vel.xz().length() > 1e-3 {
                    tf.rotation = tf.rotation.slerp(facing(vel.xz()), (dt * 8.0).min(1.0));
                }
                b.flight = Some(f);
                if f >= LOOP && tf.translation.distance(b.perch) < 0.12 {
                    tf.translation = b.perch;
                    b.flight = None;
                }
            }
        }
        let flying = b.flight.is_some();
        for c in parts.iter() {
            if let Ok((w, mut wt)) = wings.get_mut(c) {
                wt.scale = if flying { Vec3::ONE } else { Vec3::ZERO };
                wt.rotation = Quat::from_rotation_z(w.0 * (t * 34.0 + b.id as f32).sin() * 0.9);
            }
        }
    }
}

pub struct LifePlugin;

impl Plugin for LifePlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(Startup, setup).add_systems(Update, (drift_smoke, drop_leaves, paddle, hop, flit));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn birds_find_places_on_the_fence() {
        let p = perches();
        assert!(p.len() >= 3, "only {} perches", p.len());
    }

    #[test]
    fn ducks_keep_to_the_water() {
        for i in 0..400 {
            let p = duck_path(i as f32);
            assert!(terrain::height(p) < WATER_Y - 0.2, "aground at {p}");
        }
    }

    #[test]
    fn rabbits_start_on_open_ground() {
        for h in RABBITS {
            assert!(open_ground(Vec2::from(h)), "{h:?}");
        }
    }
}
