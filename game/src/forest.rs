//! The woods up the road: east along the track, where the ground starts to
//! climb the hill, the open meadow gives way to old, close-set trees.
//!
//! - `depth(p)` says how far into the woods a spot is (0 in the meadow, 1 deep in).
//!   The ground (`voxel_world.rs`) turns from sunlit grass to moss and leaf
//!   litter with it, the trees there are darker, and `farm.rs` asks `trees()`
//!   for the woods' own trees instead of its meadow groves.
//! - Walking in, the light changes (`forest_air`): the canopy cuts the sun,
//!   the shade goes cool and a blue-green mist closes the sightlines; walking
//!   out, the warm valley comes back.
//! - Somewhere off the track lies an old sword in the moss, given away only
//!   by a small glint now and then (`SWORD_AT`).

use std::f32::consts::{FRAC_PI_2, TAU};

use bevy::{
    light::NotShadowCaster,
    pbr::{DistanceFog, FogFalloff},
    prelude::*,
};

use crate::catalog::removed;
use crate::farm::{seg_dist, srgb};
use crate::items::{Item, ItemLooks, Stack, WorldItem, spawn_world_item};
use crate::map;
use crate::terrain::{self, fbm, pcg, smoothstep};
use crate::trees::TreeKind;

/// Where the woods begin along the track: the foot of the eastern hill.
pub const EDGE_X: f32 = 94.0;

/// Where the sword lies: north of the track, a good way in, beside a mossy stone.
pub const SWORD_AT: Vec2 = Vec2::new(136.0, -31.0);
/// The stone it lies against.
const SWORD_STONE: Vec2 = Vec2::new(137.4, -32.6);

/// How deep into the woods a spot is, 0 (meadow) to 1 (deep woods). The
/// edge wanders a little, and the woods thin out far to the north and south.
pub fn depth(p: Vec2) -> f32 {
    if p.x < EDGE_X - 20.0 {
        return 0.0;
    }
    let edge = EDGE_X + 9.0 * fbm(Vec2::new(p.y / 38.0, 4.2), 2, 901) + 3.0 * fbm(Vec2::new(p.y / 9.0, -1.3), 1, 902);
    let along = smoothstep(edge - 4.0, edge + 24.0, p.x);
    let span = smoothstep(165.0, 115.0, (p.y - 8.0).abs());
    along * span
}

/// Leaves in the woods: deeper, cooler greens than the meadow trees.
pub fn leaf_tint(c: Vec3, d: f32) -> Vec3 {
    if d <= 0.0 {
        return c;
    }
    let lum = c.dot(Vec3::new(0.3, 0.59, 0.11));
    let deep = Vec3::new(0.018, 0.070, 0.040) * (0.55 + 1.6 * lum.sqrt());
    c.lerp(deep, 0.72 * d)
}

/// Bark in the woods: darker, damper, a little green with moss.
pub fn bark_tint(c: Vec3, d: f32) -> Vec3 {
    c.lerp(c * Vec3::new(0.55, 0.66, 0.52), d)
}

/// The woods' floor colour (linear): dark moss with patches of brown litter.
pub fn floor_colour(p: Vec2) -> Vec3 {
    let moss = fbm(p / 11.0 + Vec2::new(5.0, -3.0), 2, 911);
    let c = srgb(0.10, 0.24, 0.08).lerp(srgb(0.20, 0.30, 0.10), smoothstep(-0.3, 0.4, moss));
    let litter = smoothstep(0.05, 0.45, fbm(p / 6.0 + Vec2::new(-7.0, 2.0), 2, 912));
    c.lerp(srgb(0.27, 0.19, 0.10), litter * 0.55)
}

/// The woods' trees, standing clear of the track, of the sword's spot and of
/// what's already placed. Old oaks, beeches and pines, close together and tall.
pub fn trees(placed: &mut Vec<(Vec2, f32)>, tracks: &[Vec<Vec2>], next_id: &mut u32) -> Vec<map::Item> {
    let rnd = |seed: u32| -> f32 { (pcg(seed) >> 8) as f32 / 16_777_216.0 };
    let mut out = vec![];
    let cell = 12.0_f32;
    for gz in -15i32..=15 {
        for gx in 7i32..=26 {
            let s = pcg((gx as u32).wrapping_mul(2_654_435_761) ^ (gz as u32).wrapping_mul(40_503) ^ 0xf0e5);
            let p = Vec2::new((gx as f32 + 0.1 + 0.8 * rnd(s)) * cell, 8.0 + (gz as f32 + 0.1 + 0.8 * rnd(s + 1)) * cell);
            if p.length() > 305.0 {
                continue;
            }
            let d = depth(p);
            if d < 0.05 || rnd(s + 2) > d * 0.92 {
                continue;
            }
            // the track runs on through the woods, a little lane under the canopy
            if tracks.iter().any(|l| l.windows(2).any(|w| seg_dist(p, w[0], w[1]) < 6.2)) {
                continue;
            }
            if p.distance(SWORD_AT) < 5.0 || p.distance(SWORD_STONE) < 3.5 {
                continue;
            }
            if terrain::steepness(p) > 0.9 {
                continue;
            }
            let spacing = 10.6 + 3.4 * (1.0 - d);
            if placed.iter().any(|&(q, r)| p.distance_squared(q) < (spacing + r * 0.35).powi(2)) {
                continue;
            }
            let roll = rnd(s + 3);
            let tk = if d < 0.35 && roll < 0.25 {
                TreeKind::SilverBirch
            } else if roll < 0.40 {
                TreeKind::PastureOak
            } else if roll < 0.74 {
                TreeKind::ScotsPine
            } else if roll < 0.92 {
                TreeKind::Beech
            } else {
                TreeKind::ValleyElm
            };
            let size = 0.92 + 0.36 * rnd(s + 4) * (0.5 + 0.5 * d);
            out.push(map::Item {
                id: *next_id,
                kind: map::Kind::Tree(tk),
                at: p,
                size,
                lean: Vec2::ZERO,
                turn: rnd(s + 5) * TAU,
                seed: s + 13,
            });
            placed.push((p, 10.0));
            *next_id += 1;
        }
    }
    // keep the sword's spot clear of anything placed later
    placed.push((SWORD_AT, 3.0));
    // mossy stones among the roots, and the one the sword lies by
    for i in 0..40u32 {
        let s = i.wrapping_mul(7919).wrapping_add(66_001);
        let p = Vec2::new(EDGE_X + 6.0 + 75.0 * rnd(s), 8.0 + (rnd(s + 1) - 0.5) * 190.0);
        if p.length() > 168.0 || depth(p) < 0.3 || p.distance(SWORD_AT) < 3.0 {
            continue;
        }
        if tracks.iter().any(|l| l.windows(2).any(|w| seg_dist(p, w[0], w[1]) < 3.5)) {
            continue;
        }
        if placed.iter().any(|&(q, r)| p.distance_squared(q) < (2.5 + r * 0.3).powi(2)) {
            continue;
        }
        let size = 0.8 + 1.9 * rnd(s + 2).powi(2);
        out.push(map::Item {
            id: *next_id,
            kind: map::Kind::Rock,
            at: p,
            size,
            lean: Vec2::ZERO,
            turn: rnd(s + 3) * TAU,
            seed: s + 3,
        });
        placed.push((p, 0.6 * size));
        *next_id += 1;
    }
    out.push(map::Item {
        id: *next_id,
        kind: map::Kind::Rock,
        at: SWORD_STONE,
        size: 2.1,
        lean: Vec2::ZERO,
        turn: 0.7,
        seed: 66_999,
    });
    *next_id += 1;
    out
}

// ---------------------------------------------------------------------------
// The air under the trees
// ---------------------------------------------------------------------------

/// How far in the player is, eased so the change rolls in rather than snaps.
#[derive(Resource)]
struct ForestAir {
    amount: f32,
    /// windowless renders jump from view to view: no easing, and the glints always lit
    snap: bool,
}

impl Default for ForestAir {
    fn default() -> Self {
        ForestAir { amount: 0.0, snap: std::env::var_os("VILLAGE_SHOTS").is_some() }
    }
}

/// Runs after the day's light is set (`light::sync_atmosphere`), and shades it.
fn forest_air(
    time: Res<Time>,
    mut air: ResMut<ForestAir>,
    mut ambient: ResMut<GlobalAmbientLight>,
    mut clear: ResMut<ClearColor>,
    mut suns: Query<&mut DirectionalLight>,
    mut cameras: Query<(&GlobalTransform, &mut DistanceFog), With<Camera3d>>,
) {
    let Some((eye, _)) = cameras.iter().next() else { return };
    let want = depth(eye.translation().xz());
    let k = if air.snap { 1.0 } else { 1.0 - (-1.2 * time.delta_secs()).exp() };
    air.amount += (want - air.amount) * k;
    let a = air.amount;
    if a < 0.002 {
        return;
    }

    let mist = |c: Color| -> Color {
        let l = c.to_linear();
        let lum = 0.3 * l.red + 0.59 * l.green + 0.11 * l.blue;
        // a cool blue-green haze, about as bright as the sky's own fog, dimmed by the canopy
        let tint = Vec3::new(0.50, 0.78, 0.72) * lum * 0.62;
        let v = Vec3::new(l.red, l.green, l.blue).lerp(tint, a);
        Color::linear_rgb(v.x, v.y, v.z)
    };

    for (_, mut fog) in &mut cameras {
        fog.color = mist(fog.color);
        match &mut fog.falloff {
            FogFalloff::Exponential { density } => *density += 0.024 * a * a,
            FogFalloff::ExponentialSquared { density } => *density += 0.012 * a * a,
            _ => {}
        }
    }
    clear.0 = mist(clear.0);
    let amb = ambient.color.to_linear();
    let cool = Vec3::new(amb.red, amb.green, amb.blue).lerp(Vec3::new(amb.red * 0.72, amb.green * 0.95, amb.blue * 1.05), a);
    ambient.color = Color::linear_rgb(cool.x, cool.y, cool.z);
    ambient.brightness *= 1.0 - 0.42 * a;
    for mut sun in &mut suns {
        sun.illuminance *= 1.0 - 0.62 * a;
    }
}

// ---------------------------------------------------------------------------
// The sword in the moss, and its glint
// ---------------------------------------------------------------------------

/// The sword lying in the woods (until picked up).
#[derive(Component)]
pub(crate) struct LostSword;

/// What the glints on the sword are made of.
#[derive(Resource)]
pub(crate) struct GlintLooks {
    star: Handle<Mesh>,
    glow: Handle<StandardMaterial>,
}

/// A little star of light on the blade, flaring now and then.
#[derive(Component)]
struct Glint {
    /// along the blade, from the hilt
    along: f32,
    phase: f32,
    period: f32,
}

fn lay_sword(mut commands: Commands, looks: Res<ItemLooks>, mut meshes: ResMut<Assets<Mesh>>, mut materials: ResMut<Assets<StandardMaterial>>) {
    if removed("old_sword") {
        return;
    }
    let yaw = 2.35;
    // on top of the ground's surface voxel
    let top = ((terrain::height(SWORD_AT) * crate::voxel::VOX_PER_M).floor() + 1.0) * crate::voxel::VOX;
    let at = Vec3::new(SWORD_AT.x, top, SWORD_AT.y);
    let sword = spawn_world_item(&mut commands, &looks, Stack::new(Item::Sword, 1), at, yaw);
    // a four-pointed star: two thin crossed diamonds, unlit and bright enough to bloom
    let star = meshes.add(star_mesh());
    let glow = materials.add(StandardMaterial {
        base_color: LinearRgba::rgb(5.0, 4.7, 3.8).into(),
        unlit: true,
        alpha_mode: AlphaMode::Add,
        fog_enabled: false,
        ..default()
    });
    let glints = GlintLooks { star, glow };
    mark_lost(&mut commands, &glints, sword);
    commands.insert_resource(glints);
}

/// Make a sword the one that lies unfound, glinting.
pub(crate) fn mark_lost(commands: &mut Commands, looks: &GlintLooks, sword: Entity) {
    commands.entity(sword).insert(LostSword);
    if removed("sword_glint") {
        return;
    }
    for (i, (along, period)) in [(0.62, 3.7), (0.86, 5.3), (0.40, 6.1)].into_iter().enumerate() {
        let child = commands
            .spawn((
                Glint { along, phase: i as f32 * 1.9, period },
                Mesh3d(looks.star.clone()),
                MeshMaterial3d(looks.glow.clone()),
                NotShadowCaster,
                Transform::from_scale(Vec3::ZERO),
                Visibility::default(),
            ))
            .id();
        commands.entity(sword).add_child(child);
    }
}

pub(crate) fn star_mesh() -> Mesh {
    use bevy::asset::RenderAssetUsages;
    use bevy::mesh::{Indices, PrimitiveTopology};
    // a long thin diamond across and a shorter one up, in the XY plane, facing +Z
    let (l, w, s) = (1.0_f32, 0.07_f32, 0.6_f32);
    let pos: Vec<[f32; 3]> = vec![
        [-l, 0.0, 0.0], [0.0, -w, 0.0], [l, 0.0, 0.0], [0.0, w, 0.0],
        [0.0, -s, 0.0], [w, 0.0, 0.0], [0.0, s, 0.0], [-w, 0.0, 0.0],
    ];
    let nrm = vec![[0.0, 0.0, 1.0]; 8];
    let idx = vec![0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7];
    Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::RENDER_WORLD)
        .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, pos)
        .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, nrm)
        .with_inserted_indices(Indices::U32(idx))
}

/// Each glint sits on the blade, turns to the eye, and flares for a moment
/// every few seconds; once the sword's been picked up, they go out.
fn twinkle(
    time: Res<Time>,
    air: Res<ForestAir>,
    mut commands: Commands,
    swords: Query<(Entity, &GlobalTransform, Has<WorldItem>, &Children), With<LostSword>>,
    mut glints: Query<(&Glint, &mut Transform)>,
    cameras: Query<&GlobalTransform, With<Camera3d>>,
) {
    let Some(eye) = cameras.iter().next() else { return };
    let t = time.elapsed_secs();
    for (sword, st, lying, children) in &swords {
        if !lying {
            for c in children.iter() {
                if glints.contains(c) {
                    commands.entity(c).despawn();
                }
            }
            commands.entity(sword).remove::<LostSword>();
            continue;
        }
        let (_, srot, _) = st.to_scale_rotation_translation();
        for c in children.iter() {
            let Ok((g, mut tf)) = glints.get_mut(c) else { continue };
            // in the sword mesh's own frame the blade runs up +Y from the hilt,
            // and its upturned face (as it lies) is at z = 0
            let local = Vec3::new(0.015, 0.33 + g.along * 0.72, -0.012);
            let world = st.transform_point(local);
            let to_eye = (eye.translation() - world).normalize_or(Vec3::Y);
            let dist = eye.translation().distance(world);
            // a quick flare: rises, peaks, fades, in a sliver of each period
            let u = ((t + g.phase) / g.period).fract();
            let flare = if air.snap { 0.8 } else { (1.0 - ((u - 0.5) / 0.045).powi(2)).max(0.0) };
            let flicker = 0.75 + 0.25 * (t * 23.0 + g.phase * 5.0).sin();
            // a touch larger far off so it can still be caught between the trunks, never big
            let size = 0.055 * flare * flicker * (1.0 + (dist / 30.0).min(1.5));
            let face = Quat::from_rotation_arc(Vec3::Z, to_eye) * Quat::from_rotation_z(t * 0.8 + g.phase);
            tf.translation = local;
            tf.rotation = srot.inverse() * face;
            tf.scale = Vec3::splat(size);
        }
    }
}

/// The sword itself: an old blade, a brass guard and a leather grip, as
/// micro-voxels with the blade up +Y from the pommel.
pub fn sword_mesh() -> Mesh {
    let mut b = crate::voxel_mesh::MiniVoxelBuilder::new(0.03);
    let steel = srgb(0.74, 0.76, 0.80);
    let fuller = srgb(0.50, 0.52, 0.57);
    let edge = srgb(0.90, 0.91, 0.93);
    let tarnish = srgb(0.46, 0.42, 0.36);
    let brass = srgb(0.72, 0.53, 0.20);
    let dark_brass = srgb(0.45, 0.31, 0.12);
    let leather = srgb(0.30, 0.16, 0.09);
    let wrap = srgb(0.20, 0.10, 0.06);
    // pommel
    b.fill_box(IVec3::new(-1, 0, -1), IVec3::new(1, 1, 1), brass);
    b.set(IVec3::new(0, 2, 0), dark_brass);
    // grip, wrapped
    for y in 3..9 {
        b.set(IVec3::new(0, y, 0), if y % 2 == 0 { wrap } else { leather });
    }
    // cross-guard, its ends turned down a little
    b.fill_box(IVec3::new(-4, 9, 0), IVec3::new(4, 9, 0), brass);
    b.fill_box(IVec3::new(-1, 10, 0), IVec3::new(1, 10, 0), dark_brass);
    b.set(IVec3::new(-5, 8, 0), dark_brass);
    b.set(IVec3::new(5, 8, 0), dark_brass);
    // blade: three wide with a darker fuller, brighter edges, a few spots of tarnish
    for y in 11..34 {
        let spot = (y * 7 % 11) == 3;
        b.set(IVec3::new(-1, y, 0), if spot { tarnish } else { edge });
        b.set(IVec3::new(0, y, 0), if y < 28 { fuller } else { steel });
        b.set(IVec3::new(1, y, 0), if (y * 5 % 13) == 4 { tarnish } else { edge });
    }
    for y in 34..37 {
        b.set(IVec3::new(0, y, 0), edge);
    }
    b.build()
}

/// How the sword lies on the ground: flat, the blade along the yaw.
pub fn sword_rest_pose(yaw: f32) -> (Transform, Vec3, Vec3, f32) {
    let turn = Quat::from_rotation_y(yaw);
    let r = turn * Quat::from_rotation_z(-FRAC_PI_2) * Quat::from_rotation_y(FRAC_PI_2);
    let t = Transform::from_translation(Vec3::Y * 0.035).with_rotation(r);
    let along = turn * Vec3::X;
    (t, along * 0.05 + Vec3::Y * 0.04, along * 1.05 + Vec3::Y * 0.04, 0.09)
}

/// How the hand carries the sword: blade up and forward.
pub fn sword_hold_pose() -> Transform {
    let along = Vec3::new(-0.25, 0.85, -0.45).normalize();
    let face = Vec3::new(1.0, 0.1, 0.2);
    let z = (face - along * face.dot(along)).normalize();
    let x = along.cross(z);
    Transform::from_rotation(Quat::from_mat3(&Mat3::from_cols(x, along, z)))
        .with_translation(Vec3::new(0.12, -0.18, 0.06))
        .with_scale(Vec3::splat(0.5))
}

pub struct ForestPlugin;

impl Plugin for ForestPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<ForestAir>()
            .add_systems(PostStartup, lay_sword)
            .add_systems(Update, twinkle)
            .add_systems(PostUpdate, forest_air);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn woods_begin_at_the_hill_foot_up_the_road() {
        // the farm and the near meadow are open
        assert_eq!(depth(Vec2::new(0.0, 0.0)), 0.0);
        assert!(depth(Vec2::new(60.0, 3.5)) < 0.01);
        // deep along the track once it starts to climb
        assert!(depth(Vec2::new(140.0, 9.0)) > 0.9);
        // the sword is in the woods, inside the walkable bounds, and not on the track
        assert!(depth(SWORD_AT) > 0.8);
        assert!(SWORD_AT.length() < 165.0);
    }
}
