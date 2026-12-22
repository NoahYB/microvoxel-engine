//! Living ambient wildlife: colourful flapping butterflies fluttering over the
//! flower meadows, swallows soaring across the valley sky, and iridescent
//! dragonflies darting over the river.

use std::f32::consts::TAU;

use bevy::{
    asset::RenderAssetUsages,
    light::{NotShadowCaster, NotShadowReceiver},
    mesh::Indices,
    prelude::*,
    render::render_resource::PrimitiveTopology,
};

use crate::catalog::removed;
use crate::terrain::{self, WATER_Y, pcg};

fn hash01(seed: u32) -> f32 {
    (pcg(seed) >> 8) as f32 / 16_777_216.0
}

// ---------------------------------------------------------------------------
// Components
// ---------------------------------------------------------------------------

#[derive(Component)]
struct Butterfly {
    home: Vec2,
    orbit_r: f32,
    height: f32,
    speed: f32,
    phase: f32,
    flap_rate: f32,
    cached_xz: Vec2,
    cached_gy: f32,
}

#[derive(Component)]
struct Wing {
    /// -1.0 for left wing, +1.0 for right wing
    side: f32,
    flap_rate: f32,
    phase: f32,
    amplitude: f32,
}

#[derive(Component)]
struct Songbird {
    center: Vec2,
    rx: f32,
    rz: f32,
    altitude: f32,
    speed: f32,
    phase: f32,
    dir: f32,
    cached_xz: Vec2,
    cached_gy: f32,
}

#[derive(Component)]
struct Dragonfly {
    home_z: f32,
    x_bias: f32,
    height: f32,
    speed: f32,
    phase: f32,
}

// ---------------------------------------------------------------------------
// Minimal lightweight wing / body meshes
// ---------------------------------------------------------------------------

/// A single butterfly wing extending from x=0 outward in +X (or -X when mirrored).
pub(crate) fn wing_mesh(side: f32, span: f32, chord: f32) -> Mesh {
    let s = side;
    let pos = vec![
        [0.0, 0.0, chord * 0.25],
        [0.0, 0.0, -chord * 0.35],
        [s * span, 0.0, -chord * 0.55],
        [s * span * 0.85, 0.0, chord * 0.50],
    ];
    let nrm = vec![[0.0, 1.0, 0.0]; 4];
    let idx = vec![0, 1, 2, 0, 2, 3];
    Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::RENDER_WORLD)
        .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, pos)
        .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, nrm)
        .with_inserted_indices(Indices::U32(idx))
}

/// Sleek swept bird wing extending from body x=0 outward.
pub(crate) fn bird_wing_mesh(side: f32) -> Mesh {
    let s = side;
    let pos = vec![
        [0.0, 0.0, -0.10],
        [0.0, 0.0, 0.14],
        [s * 0.22, 0.02, 0.04],
        [s * 0.44, -0.02, 0.16],
    ];
    let nrm = vec![[0.0, 1.0, 0.0]; 4];
    let idx = vec![0, 1, 2, 2, 1, 3];
    Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::RENDER_WORLD)
        .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, pos)
        .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, nrm)
        .with_inserted_indices(Indices::U32(idx))
}

/// Slender dragonfly body dart aligned along -Z.
pub(crate) fn dragonfly_mesh() -> Mesh {
    let pos = vec![
        [0.0, 0.0, -0.11],
        [-0.015, 0.0, 0.02],
        [0.015, 0.0, 0.02],
        [0.0, 0.0, 0.14],
        // Crossed translucent-looking narrow wings
        [-0.13, 0.01, -0.02],
        [0.13, 0.01, -0.02],
        [-0.11, 0.01, 0.03],
        [0.11, 0.01, 0.03],
    ];
    let nrm = vec![[0.0, 1.0, 0.0]; 8];
    let idx = vec![
        0, 1, 2, 1, 3, 2,
        1, 4, 6, 2, 7, 5,
    ];
    Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::RENDER_WORLD)
        .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, pos)
        .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, nrm)
        .with_inserted_indices(Indices::U32(idx))
}

// ---------------------------------------------------------------------------
// Spawning & animation
// ---------------------------------------------------------------------------

/// (name, r, g, b)
pub(crate) const BUTTERFLIES: [(&str, f32, f32, f32); 5] =
    [("Monarch", 1.0, 0.48, 0.08), ("Morpho", 0.16, 0.56, 1.0), ("Brimstone", 1.0, 0.90, 0.16), ("Cabbage white", 0.98, 0.95, 0.86), ("Small copper", 1.0, 0.62, 0.22)];
pub(crate) const SWALLOWS: [(&str, f32, f32, f32); 2] = [("Blue-black", 0.14, 0.22, 0.42), ("Brown", 0.28, 0.24, 0.22)];
pub(crate) const DRAGONFLIES: [(&str, f32, f32, f32); 2] = [("Teal", 0.10, 0.86, 0.92), ("Green", 0.24, 0.94, 0.52)];

fn colour((_, r, g, b): (&str, f32, f32, f32)) -> Color {
    Color::srgb(r, g, b)
}

fn setup_wildlife(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    let b_left = meshes.add(wing_mesh(-1.0, 0.095, 0.11));
    let b_right = meshes.add(wing_mesh(1.0, 0.095, 0.11));

    let butterfly_mats = [
        // Monarch vibrant orange
        materials.add(StandardMaterial {
            base_color: colour(BUTTERFLIES[0]),
            cull_mode: None,
            perceptual_roughness: 0.7,
            ..default()
        }),
        // Morpho electric azure blue
        materials.add(StandardMaterial {
            base_color: colour(BUTTERFLIES[1]),
            cull_mode: None,
            perceptual_roughness: 0.5,
            ..default()
        }),
        // Brimstone sunlit yellow
        materials.add(StandardMaterial {
            base_color: colour(BUTTERFLIES[2]),
            cull_mode: None,
            perceptual_roughness: 0.7,
            ..default()
        }),
        // Cabbage white
        materials.add(StandardMaterial {
            base_color: colour(BUTTERFLIES[3]),
            cull_mode: None,
            perceptual_roughness: 0.7,
            ..default()
        }),
        // Small copper
        materials.add(StandardMaterial {
            base_color: colour(BUTTERFLIES[4]),
            cull_mode: None,
            perceptual_roughness: 0.7,
            ..default()
        }),
    ];

    // Clusters of butterflies around the yard, sunflowers, oak pasture, orchard, and riverbanks
    let butterfly_homes: &[Vec2] = &[
        Vec2::new(1.5, -1.5),
        Vec2::new(-5.5, -4.5),
        Vec2::new(-8.0, -3.0),
        Vec2::new(3.5, 2.5),
        Vec2::new(-2.0, 8.0),
        Vec2::new(6.5, 12.0),
        Vec2::new(-4.5, 21.0),
        Vec2::new(-9.0, 26.0),
        Vec2::new(10.5, -11.0),
        Vec2::new(16.0, -5.0),
        Vec2::new(-18.5, 3.0),
        Vec2::new(-19.5, -9.0),
        Vec2::new(-16.0, 38.0),
        Vec2::new(-22.0, 56.0),
        Vec2::new(-38.0, -5.0),
        Vec2::new(14.0, 18.0),
    ];

    for i in 0..if removed("butterfly") { 0 } else { 14u32 } {
        let s = i.wrapping_mul(53).wrapping_add(901);
        let base = butterfly_homes[(i as usize) % butterfly_homes.len()];
        let home = base + Vec2::new((hash01(s) - 0.5) * 7.0, (hash01(s + 1) - 0.5) * 7.0);
        let orbit_r = 1.6 + 3.2 * hash01(s + 2);
        let height = 0.75 + 1.55 * hash01(s + 3);
        let speed = 0.38 + 0.32 * hash01(s + 4);
        let phase = hash01(s + 5) * TAU;
        let flap_rate = 12.0 + 5.0 * hash01(s + 6);
        let scale = 0.85 + 0.55 * hash01(s + 7);
        let mat = butterfly_mats[(i as usize) % butterfly_mats.len()].clone();
        let gy = terrain::height(home);

        commands
            .spawn((
                Butterfly { home, orbit_r, height, speed, phase, flap_rate, cached_xz: home, cached_gy: gy },
                Transform::from_xyz(home.x, gy + height, home.y).with_scale(Vec3::splat(scale)),
                Visibility::default(),
            ))
            .with_children(|p| {
                p.spawn((
                    Wing { side: -1.0, flap_rate, phase, amplitude: 1.05 },
                    Mesh3d(b_left.clone()),
                    MeshMaterial3d(mat.clone()),
                    Transform::default(),
                    NotShadowCaster,
                    NotShadowReceiver,
                ));
                p.spawn((
                    Wing { side: 1.0, flap_rate, phase, amplitude: 1.05 },
                    Mesh3d(b_right.clone()),
                    MeshMaterial3d(mat),
                    Transform::default(),
                    NotShadowCaster,
                    NotShadowReceiver,
                ));
            });
    }

    // Soaring valley songbirds / swallows
    let bird_left = meshes.add(bird_wing_mesh(-1.0));
    let bird_right = meshes.add(bird_wing_mesh(1.0));
    let bird_mats = [
        materials.add(StandardMaterial {
            base_color: colour(SWALLOWS[0]),
            cull_mode: None,
            perceptual_roughness: 0.85,
            ..default()
        }),
        materials.add(StandardMaterial {
            base_color: colour(SWALLOWS[1]),
            cull_mode: None,
            perceptual_roughness: 0.85,
            ..default()
        }),
        materials.add(StandardMaterial {
            base_color: Color::srgb(0.95, 0.94, 0.90),
            cull_mode: None,
            perceptual_roughness: 0.85,
            ..default()
        }),
    ];

    // One loose flock wheeling over the valley together, rather than lone birds
    // scattered everywhere: a single thing to look up and follow.
    for i in 0..if removed("swallow") { 0 } else { 13u32 } {
        let s = i.wrapping_mul(71).wrapping_add(1401);
        let rank = i.div_ceil(2) as f32;
        let wing = if i % 2 == 0 { 1.0 } else { -1.0 };
        let center = Vec2::new(-10.0, 12.0);
        let rx = 46.0 + wing * rank * 1.5 + hash01(s + 2);
        let rz = 38.0 + wing * rank * 1.5 + hash01(s + 3);
        let altitude = 19.0 + 1.6 * hash01(s + 4);
        let speed = 0.13;
        let phase = 2.2 - rank * 0.035 - 0.012 * hash01(s + 6);
        let dir = 1.0;
        let flap_rate = 5.5 + 2.5 * hash01(s + 7);
        let mat = bird_mats[(i as usize) % 2].clone();

        commands
            .spawn((
                Songbird { center, rx, rz, altitude, speed, phase, dir, cached_xz: Vec2::splat(1e9), cached_gy: 0.0 },
                Transform::from_xyz(center.x, altitude, center.y),
                Visibility::default(),
            ))
            .with_children(|p| {
                p.spawn((
                    Wing { side: -1.0, flap_rate, phase, amplitude: 0.55 },
                    Mesh3d(bird_left.clone()),
                    MeshMaterial3d(mat.clone()),
                    Transform::default(),
                    NotShadowCaster,
                    NotShadowReceiver,
                ));
                p.spawn((
                    Wing { side: 1.0, flap_rate, phase, amplitude: 0.55 },
                    Mesh3d(bird_right.clone()),
                    MeshMaterial3d(mat),
                    Transform::default(),
                    NotShadowCaster,
                    NotShadowReceiver,
                ));
            });
    }

    // Iridescent dragonflies skimming over the river
    let df_mesh = meshes.add(dragonfly_mesh());
    let df_mats = [
        materials.add(StandardMaterial {
            base_color: colour(DRAGONFLIES[0]),
            emissive: LinearRgba::new(0.04, 0.28, 0.34, 1.0),
            cull_mode: None,
            ..default()
        }),
        materials.add(StandardMaterial {
            base_color: colour(DRAGONFLIES[1]),
            emissive: LinearRgba::new(0.06, 0.30, 0.14, 1.0),
            cull_mode: None,
            ..default()
        }),
    ];

    for i in 0..if removed("dragonfly") { 0 } else { 14u32 } {
        let s = i.wrapping_mul(41).wrapping_add(2101);
        let home_z = -24.0 + (i as f32) * 7.0 + (hash01(s) - 0.5) * 4.0;
        let x_bias = (hash01(s + 1) - 0.5) * 8.0;
        let height = 0.35 + 0.95 * hash01(s + 2);
        let speed = 0.65 + 0.45 * hash01(s + 3);
        let phase = hash01(s + 4) * TAU;
        let rx = terrain::river_x(home_z) + x_bias;

        commands.spawn((
            Dragonfly { home_z, x_bias, height, speed, phase },
            Mesh3d(df_mesh.clone()),
            MeshMaterial3d(df_mats[(i as usize) % df_mats.len()].clone()),
            Transform::from_xyz(rx, WATER_Y + height, home_z),
            NotShadowCaster,
            NotShadowReceiver,
        ));
    }
}

fn animate_wildlife(
    time: Res<Time>,
    mut butterflies: Query<(&mut Butterfly, &mut Transform), (Without<Wing>, Without<Songbird>, Without<Dragonfly>)>,
    mut wings: Query<(&Wing, &mut Transform), (Without<Butterfly>, Without<Songbird>, Without<Dragonfly>)>,
    mut birds: Query<(&mut Songbird, &mut Transform), (Without<Butterfly>, Without<Wing>, Without<Dragonfly>)>,
    mut dragonflies: Query<(&Dragonfly, &mut Transform), (Without<Butterfly>, Without<Wing>, Without<Songbird>)>,
) {
    let t = time.elapsed_secs();

    for (mut b, mut tf) in &mut butterflies {
        let a = t * b.speed + b.phase;
        // Lazy figure-8 lissajous path over flower patches
        let x = b.home.x + a.cos() * b.orbit_r;
        let z = b.home.y + (a * 1.5).sin() * b.orbit_r * 0.72;
        let dx = -a.sin() * b.orbit_r * b.speed;
        let dz = (a * 1.5).cos() * b.orbit_r * 0.72 * b.speed * 1.5;
        let xz = Vec2::new(x, z);
        if xz.distance_squared(b.cached_xz) > 0.64 {
            b.cached_xz = xz;
            b.cached_gy = terrain::height(xz);
        }
        let bob = (t * b.flap_rate * 0.25 + b.phase).sin() * 0.16;
        tf.translation = Vec3::new(x, b.cached_gy + b.height + bob, z);
        let yaw = dx.atan2(dz);
        tf.rotation = Quat::from_rotation_y(yaw);
    }

    for (w, mut tf) in &mut wings {
        let angle = (t * w.flap_rate + w.phase).sin() * w.amplitude;
        tf.rotation = Quat::from_rotation_z(w.side * angle);
    }

    for (mut bird, mut tf) in &mut birds {
        let a = t * bird.speed * bird.dir + bird.phase;
        let x = bird.center.x + a.cos() * bird.rx;
        let z = bird.center.y + a.sin() * bird.rz;
        let dx = -a.sin() * bird.rx * bird.speed * bird.dir;
        let dz = a.cos() * bird.rz * bird.speed * bird.dir;
        let xz = Vec2::new(x, z);
        if xz.distance_squared(bird.cached_xz) > 4.0 {
            bird.cached_xz = xz;
            bird.cached_gy = terrain::height(xz);
        }
        let y = bird.cached_gy.max(0.0) + bird.altitude + (t * 0.7 + bird.phase).sin() * 1.2;
        tf.translation = Vec3::new(x, y, z);
        let yaw = (-dx).atan2(-dz);
        let bank = -bird.dir * 0.22;
        tf.rotation = Quat::from_rotation_y(yaw) * Quat::from_rotation_z(bank);
    }

    for (df, mut tf) in &mut dragonflies {
        let a = t * df.speed + df.phase;
        // Quick darting arcs & brief hovers over the river
        let z = df.home_z + (a * 0.7).sin() * 4.5 + (a * 1.9).cos() * 1.2;
        let x = terrain::river_x(z) + df.x_bias + (a * 1.3).cos() * 2.2;
        let dz = (a * 0.7).cos() * 4.5 * 0.7 - (a * 1.9).sin() * 1.2 * 1.9;
        let dx = -(a * 1.3).sin() * 2.2 * 1.3;
        let y = WATER_Y + df.height + (t * 3.1 + df.phase).sin() * 0.14;
        tf.translation = Vec3::new(x, y, z);
        tf.rotation = Quat::from_rotation_y((-dx).atan2(-dz));
    }
}

pub struct WildlifePlugin;

impl Plugin for WildlifePlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(Startup, setup_wildlife).add_systems(Update, animate_wildlife);
    }
}
