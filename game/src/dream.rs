//! Dreamlike atmosphere layers, each independently toggleable at runtime:
//!
//!   G — Stardust motes (floating HDR glowing particles around the player)
//!   J — Dreamy bloom & star-cross halation (wide Orton glow + 4-pt star glints)
//!   L — Dreamy light & opalescent sky (lower golden sun, lilac shadows, daytime stars)
//!   N — Sunbeams & drifting fluff (golden light shafts through the oak + petals)
//!   M — Toggle all four layers on / off together
//!
//! Also honors `VILLAGE_DREAM=all|none|motes,bloom,sky,beams` for headless renders.

use std::f32::consts::TAU;

use bevy::{
    asset::RenderAssetUsages,
    light::{NotShadowCaster, NotShadowReceiver},
    mesh::Indices,
    prelude::*,
    render::render_resource::PrimitiveTopology,
};

use crate::catalog::removed;
use crate::{
    light::Look,
    terrain,
};

// ---------------------------------------------------------------------------
// Toggle state
// ---------------------------------------------------------------------------

#[derive(Resource, Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dream {
    /// G: floating HDR stardust motes
    pub motes: bool,
    /// J: dreamy Orton bloom + 4-point star-cross & pastel halation
    pub bloom: bool,
    /// L: dreamy lower golden sun, pastel shadows, opalescent sky & daytime stars
    pub sky: bool,
    /// N: slanting golden sunbeams & drifting dandelion fluff/petals
    pub beams: bool,
}

impl Default for Dream {
    fn default() -> Self {
        Self::from_env()
    }
}

impl Dream {
    pub const ALL_ON: Self = Self { motes: true, bloom: true, sky: true, beams: true };
    pub const ALL_OFF: Self = Self { motes: false, bloom: false, sky: false, beams: false };

    pub fn from_env() -> Self {
        let Ok(raw) = std::env::var("VILLAGE_DREAM") else {
            return Self::ALL_ON;
        };
        let s = raw.trim().to_ascii_lowercase();
        if s.is_empty() || s == "all" || s == "on" || s == "1" {
            return Self::ALL_ON;
        }
        if s == "none" || s == "off" || s == "0" {
            return Self::ALL_OFF;
        }
        let mut d = Self::ALL_OFF;
        for part in s.split(',') {
            match part.trim() {
                "motes" | "stardust" => d.motes = true,
                "bloom" | "glow" | "halation" => d.bloom = true,
                "sky" | "light" | "pastel" => d.sky = true,
                "beams" | "sunbeams" | "fluff" => d.beams = true,
                _ => {}
            }
        }
        d
    }

    pub fn any_on(self) -> bool {
        self.motes || self.bloom || self.sky || self.beams
    }

    #[allow(dead_code)]
    pub fn hud_summary(self) -> String {
        let mark = |on: bool| if on { "ON" } else { "off" };
        format!(
            "Dream [M all]:  G motes:{}  J glow:{}  L sky:{}  N beams:{}",
            mark(self.motes),
            mark(self.bloom),
            mark(self.sky),
            mark(self.beams),
        )
    }
}

// ---------------------------------------------------------------------------
// Stardust Motes, Sunbeams & Drifting Fluff
// ---------------------------------------------------------------------------

#[derive(Component)]
struct MotesRoot;

#[derive(Component)]
struct StardustMote {
    /// Home offset within the wrapping volume around the camera.
    offset: Vec3,
    phase: f32,
    speed: f32,
    base_scale: f32,
    twinkle_rate: f32,
    cached_xz: Vec2,
    cached_ground: f32,
}

#[derive(Component)]
struct BeamsRoot;

#[derive(Component)]
struct Sunbeam {
    base_pos: Vec3,
    base_scale: Vec3,
    phase: f32,
}

#[derive(Component)]
struct DriftingFluff {
    offset: Vec3,
    phase: f32,
    drift_speed: f32,
    base_scale: f32,
    cached_xz: Vec2,
    cached_ground: f32,
}

pub(crate) const MOTE_COUNT: usize = 70;
const MOTE_BOX_XZ: f32 = 26.0;
const MOTE_BOX_Y: f32 = 10.0;

pub(crate) const FLUFF_COUNT: usize = 14;
const FLUFF_BOX_XZ: f32 = 34.0;
const FLUFF_BOX_Y: f32 = 11.0;

fn hash01(mut x: u32) -> f32 {
    x = x.wrapping_mul(747796405).wrapping_add(2891336453);
    let w = ((x >> ((x >> 28).wrapping_add(4))) ^ x).wrapping_mul(277803737);
    (((w >> 22) ^ w) >> 8) as f32 / 16_777_216.0
}

/// Tiny octahedron mesh for sparkling stardust specks (8 tris, reads from any angle).
pub(crate) fn octahedron_mesh(radius: f32) -> Mesh {
    let r = radius;
    let pos = vec![
        [0.0, r, 0.0],
        [r, 0.0, 0.0],
        [0.0, 0.0, r],
        [-r, 0.0, 0.0],
        [0.0, 0.0, -r],
        [0.0, -r, 0.0],
    ];
    let nrm = vec![
        [0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [-1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
        [0.0, -1.0, 0.0],
    ];
    let idx = vec![
        0, 2, 1, 0, 3, 2, 0, 4, 3, 0, 1, 4,
        5, 1, 2, 5, 2, 3, 5, 3, 4, 5, 4, 1,
    ];
    Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::RENDER_WORLD)
        .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, pos)
        .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, nrm)
        .with_inserted_indices(Indices::U32(idx))
}

/// Soft crossed light-shaft ribbon mesh with vertex alpha fading smoothly to 0
/// at the top, bottom, and side edges so beams have no hard polygon edges.
pub(crate) fn sunbeam_mesh() -> Mesh {
    // Two crossed soft-edged strips (3 vertical columns each: edge=0, center=1, edge=0)
    // and 4 vertical rows (bottom=0, lower-mid=0.9, upper-mid=0.6, top=0).
    let mut pos = Vec::new();
    let mut nrm = Vec::new();
    let mut col = Vec::new();
    let mut idx = Vec::new();

    let ys = [(0.0_f32, 0.0_f32), (0.22, 0.85), (0.68, 0.55), (1.0, 0.0)];
    let xs = [(-1.0_f32, 0.0_f32), (0.0, 1.0), (1.0, 0.0)];

    for plane in 0..2 {
        let angle = plane as f32 * std::f32::consts::FRAC_PI_2;
        let (ca, sa) = (angle.cos(), angle.sin());
        let base = pos.len() as u32;
        for &(y, ay) in &ys {
            // Taper slightly narrower near the top (closer to canopy) and wider at the ground
            let width = 1.0 - 0.35 * y;
            for &(x, ax) in &xs {
                let wx = x * width;
                pos.push([wx * ca, y, wx * sa]);
                nrm.push([0.0, 1.0, 0.0]);
                // Soft warm-gold vertex color modulated by smooth edge alpha
                let a = ax * ay;
                col.push([1.0 * a, 0.92 * a, 0.72 * a, a]);
            }
        }
        for row in 0..3u32 {
            for c in 0..2u32 {
                let i00 = base + row * 3 + c;
                let i10 = i00 + 1;
                let i01 = i00 + 3;
                let i11 = i01 + 1;
                idx.extend_from_slice(&[i00, i10, i11, i00, i11, i01]);
            }
        }
    }

    Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::RENDER_WORLD)
        .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, pos)
        .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, nrm)
        .with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, col)
        .with_inserted_indices(Indices::U32(idx))
}

/// (name, linear r, g, b): brighter than white, so they bloom.
pub(crate) const MOTES: [(&str, f32, f32, f32); 5] = [("Warm gold", 1.8, 1.55, 1.0), ("Bright gold star", 3.6, 3.0, 1.9), ("Starlight pearl", 1.7, 2.0, 0.9), ("Bright pearl", 3.0, 3.4, 1.3), ("Rose-lavender", 2.4, 1.9, 0.9)];
pub(crate) const FLUFF: [(&str, f32, f32, f32); 3] = [("Dandelion seed", 1.35, 1.30, 1.15), ("Blush petal", 1.45, 1.12, 1.22), ("Buttercup speck", 1.50, 1.35, 0.85)];

fn glow((_, r, g, b): (&str, f32, f32, f32)) -> Color {
    Color::LinearRgba(LinearRgba::new(r, g, b, 1.0))
}

fn setup_dream_entities(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    dream: Res<Dream>,
    look: Res<Look>,
) {
    // --- 1. Stardust Motes ---
    let mote_mesh = meshes.add(octahedron_mesh(0.024));
    // Palette of soft HDR pastel-gold, starlight-pearl, and rose-lavender glowing motes
    let mote_mats = [
        // Soft warm gold
        materials.add(StandardMaterial {
            base_color: glow(MOTES[0]),
            unlit: true,
            alpha_mode: AlphaMode::Add,
            ..default()
        }),
        // Bright twinkling gold star
        materials.add(StandardMaterial {
            base_color: glow(MOTES[1]),
            unlit: true,
            alpha_mode: AlphaMode::Add,
            ..default()
        }),
        // Starlight pearl
        materials.add(StandardMaterial {
            base_color: glow(MOTES[2]),
            unlit: true,
            alpha_mode: AlphaMode::Add,
            ..default()
        }),
        // Bright diamond pearl
        materials.add(StandardMaterial {
            base_color: glow(MOTES[3]),
            unlit: true,
            alpha_mode: AlphaMode::Add,
            ..default()
        }),
        // Soft rose-lavender stardust
        materials.add(StandardMaterial {
            base_color: glow(MOTES[4]),
            unlit: true,
            alpha_mode: AlphaMode::Add,
            ..default()
        }),
    ];

    let motes_vis = if dream.motes { Visibility::Inherited } else { Visibility::Hidden };
    commands
        .spawn((MotesRoot, Transform::default(), motes_vis))
        .with_children(|parent| {
            for i in 0..if removed("stardust") { 0 } else { MOTE_COUNT } {
                let s = (i as u32).wrapping_mul(17).wrapping_add(101);
                let ox = (hash01(s) - 0.5) * MOTE_BOX_XZ;
                let oy = hash01(s + 1) * MOTE_BOX_Y;
                let oz = (hash01(s + 2) - 0.5) * MOTE_BOX_XZ;
                let phase = hash01(s + 3) * TAU;
                let speed = 0.22 + 0.45 * hash01(s + 4);
                let base_scale = 0.45 + 1.15 * hash01(s + 5).powi(2);
                let twinkle_rate = 1.2 + 2.4 * hash01(s + 6);
                let mat_pick = match (hash01(s + 7) * 100.0) as u32 {
                    0..=36 => 0,
                    37..=54 => 1,
                    55..=74 => 2,
                    75..=86 => 3,
                    _ => 4,
                };
                parent.spawn((
                    StardustMote {
                        offset: Vec3::new(ox, oy, oz),
                        phase,
                        speed,
                        base_scale,
                        twinkle_rate,
                        cached_xz: Vec2::splat(1e9),
                        cached_ground: 0.0,
                    },
                    Mesh3d(mote_mesh.clone()),
                    MeshMaterial3d(mote_mats[mat_pick].clone()),
                    Transform::from_xyz(ox, oy, oz).with_scale(Vec3::splat(base_scale)),
                    NotShadowCaster,
                    NotShadowReceiver,
                ));
            }
        });

    // --- 5. Sunbeams & Drifting Fluff/Petals ---
    let beam_mesh = meshes.add(sunbeam_mesh());
    let beam_mat = materials.add(StandardMaterial {
        base_color: Color::LinearRgba(LinearRgba::new(0.040, 0.033, 0.021, 1.0)),
        unlit: true,
        alpha_mode: AlphaMode::Add,
        cull_mode: None,
        ..default()
    });
    let fluff_mesh = meshes.add(octahedron_mesh(0.038));
    let fluff_mats = [
        // Creamy dandelion seed
        materials.add(StandardMaterial {
            base_color: glow(FLUFF[0]),
            unlit: true,
            ..default()
        }),
        // Pale blush petal
        materials.add(StandardMaterial {
            base_color: glow(FLUFF[1]),
            unlit: true,
            ..default()
        }),
        // Sunlit buttercup speck
        materials.add(StandardMaterial {
            base_color: glow(FLUFF[2]),
            unlit: true,
            ..default()
        }),
    ];

    // Hand-placed poetic shafts: filtering through the big oak (-5, 27), across the yard, and by the river
    let beam_spots: &[(f32, f32, f32, f32)] = &[
        // (x, z, radius, height)
        (-7.5, 25.5, 2.2, 15.5),
        (-5.4, 23.0, 1.9, 14.0),
        // Yard / farmhouse golden shafts
        (-3.5, -5.5, 2.4, 15.0),
        (1.2, -2.0, 2.0, 13.5),
        (-11.5, -3.5, 2.3, 14.5),
        // Riverbank shafts
        (-25.0, -4.0, 2.8, 16.0),
        (-29.5, -14.0, 3.0, 17.0),
        // Grove down the river
        (-18.0, 52.0, 2.8, 16.0),
        (-22.5, 68.0, 3.0, 17.0),
    ];

    let beams_vis = if dream.beams && look.to_sun.y > 0.04 { Visibility::Inherited } else { Visibility::Hidden };
    let beam_rot = Quat::from_rotation_arc(Vec3::Y, look.light_dir.normalize());

    commands
        .spawn((BeamsRoot, Transform::default(), beams_vis))
        .with_children(|parent| {
            for (i, &(x, z, r, h)) in beam_spots.iter().enumerate().filter(|_| !removed("sunbeams")) {
                let y = terrain::height(Vec2::new(x, z)) - 0.6;
                let base_pos = Vec3::new(x, y, z);
                let base_scale = Vec3::new(r, h, r);
                parent.spawn((
                    Sunbeam {
                        base_pos,
                        base_scale,
                        phase: i as f32 * 0.93,
                    },
                    Mesh3d(beam_mesh.clone()),
                    MeshMaterial3d(beam_mat.clone()),
                    Transform::from_translation(base_pos)
                        .with_rotation(beam_rot)
                        .with_scale(base_scale),
                    NotShadowCaster,
                    NotShadowReceiver,
                ));
            }

            for i in 0..if removed("drifting_fluff") { 0 } else { FLUFF_COUNT } {
                let s = (i as u32).wrapping_mul(31).wrapping_add(701);
                let ox = (hash01(s) - 0.5) * FLUFF_BOX_XZ;
                let oy = hash01(s + 1) * FLUFF_BOX_Y;
                let oz = (hash01(s + 2) - 0.5) * FLUFF_BOX_XZ;
                let phase = hash01(s + 3) * TAU;
                let drift_speed = 0.55 + 0.65 * hash01(s + 4);
                let base_scale = 0.55 + 0.85 * hash01(s + 5);
                let mat_i = (i % fluff_mats.len()) as usize;
                parent.spawn((
                    DriftingFluff {
                        offset: Vec3::new(ox, oy, oz),
                        phase,
                        drift_speed,
                        base_scale,
                        cached_xz: Vec2::splat(1e9),
                        cached_ground: 0.0,
                    },
                    Mesh3d(fluff_mesh.clone()),
                    MeshMaterial3d(fluff_mats[mat_i].clone()),
                    Transform::from_xyz(ox, oy, oz).with_scale(Vec3::splat(base_scale)),
                    NotShadowCaster,
                    NotShadowReceiver,
                ));
            }
        });
}

// ---------------------------------------------------------------------------
// Input & live toggle systems
// ---------------------------------------------------------------------------

fn sync_dream_visibility(
    dream: Res<Dream>,
    look: Res<Look>,
    mut motes_root: Query<&mut Visibility, (With<MotesRoot>, Without<BeamsRoot>)>,
    mut beams_root: Query<&mut Visibility, (With<BeamsRoot>, Without<MotesRoot>)>,
) {
    let want_motes = if dream.motes { Visibility::Inherited } else { Visibility::Hidden };
    for mut v in &mut motes_root {
        if *v != want_motes {
            *v = want_motes;
        }
    }
    let want_beams = if dream.beams && look.to_sun.y > 0.04 { Visibility::Inherited } else { Visibility::Hidden };
    for mut v in &mut beams_root {
        if *v != want_beams {
            *v = want_beams;
        }
    }
}

fn animate_stardust(
    dream: Res<Dream>,
    time: Res<Time>,
    look: Res<Look>,
    cam_q: Query<&GlobalTransform, With<Camera3d>>,
    mut motes: Query<(&mut StardustMote, &mut Transform)>,
) {
    if !dream.motes {
        return;
    }
    let Some(cam_tf) = cam_q.iter().next() else { return };
    let cam = cam_tf.translation();
    let t = time.elapsed_secs();
    let sun_dir = look.light_dir.normalize();

    let wrap = |v: f32, half: f32| {
        let span = half * 2.0;
        ((v + half).rem_euclid(span)) - half
    };

    for (mut m, mut tf) in &mut motes {
        // Gentle wandering drift + slow rise, wrapped cleanly around the camera
        let drift_x = m.offset.x + (t * m.speed * 0.45 + m.phase).sin() * 1.4 + t * 0.14;
        let drift_z = m.offset.z + (t * m.speed * 0.37 + m.phase * 1.3).cos() * 1.4 - t * 0.09;
        let drift_y = m.offset.y + t * (0.16 + 0.12 * m.speed);

        let rx = wrap(drift_x - cam.x, MOTE_BOX_XZ * 0.5);
        let rz = wrap(drift_z - cam.z, MOTE_BOX_XZ * 0.5);
        let ry = ((drift_y - (cam.y - 2.0)).rem_euclid(MOTE_BOX_Y)) - 2.0;

        let world_xz = Vec2::new(cam.x + rx, cam.z + rz);
        if world_xz.distance_squared(m.cached_xz) > 1.0 {
            m.cached_xz = world_xz;
            m.cached_ground = terrain::height(world_xz) + 0.25;
        }
        let pos = Vec3::new(world_xz.x, m.cached_ground + 0.15 + (ry + 2.0) * 0.22, world_xz.y);

        // Twinkle + distance fade + backlit glint when looking toward the sun
        let to_mote = pos - cam;
        let dist = to_mote.length();
        let near_fade = ((dist - 1.1) / 1.8).clamp(0.0, 1.0);
        let far_fade = (1.0 - (dist - 8.5) / 6.0).clamp(0.0, 1.0);
        let backlit = if dist > 0.1 {
            (to_mote / dist).dot(sun_dir).clamp(0.0, 1.0).powi(3)
        } else {
            0.0
        };
        let twinkle = 0.38 + 0.62 * (0.5 + 0.5 * (t * m.twinkle_rate + m.phase).sin()).powi(3);
        // fireflies after dark; by day only a little pollen, seen against the sun
        let presence = 1.5 * look.night + (1.0 - look.night) * 0.45 * backlit;
        let s = m.base_scale * twinkle * presence * near_fade * far_fade;

        tf.translation = pos;
        tf.rotation = Quat::from_rotation_y(t * 0.8 + m.phase);
        tf.scale = Vec3::splat(s.max(0.0001));
    }
}

fn animate_beams_and_fluff(
    dream: Res<Dream>,
    time: Res<Time>,
    look: Res<Look>,
    cam_q: Query<&GlobalTransform, With<Camera3d>>,
    mut beams: Query<(&Sunbeam, &mut Transform), Without<DriftingFluff>>,
    mut fluffs: Query<(&mut DriftingFluff, &mut Transform), Without<Sunbeam>>,
) {
    if !dream.beams {
        return;
    }
    let t = time.elapsed_secs();
    let beam_rot = Quat::from_rotation_arc(Vec3::Y, look.light_dir.normalize());
    let day_strength = ((look.to_sun.y - 0.04) / 0.22).clamp(0.0, 1.0);

    for (b, mut tf) in &mut beams {
        // Gentle breathing sway so shafts feel alive like light filtering through leaves
        let breathe = (0.88 + 0.16 * (t * 0.45 + b.phase).sin()) * day_strength;
        let sway = (t * 0.28 + b.phase).cos() * 0.25;
        tf.translation = b.base_pos + Vec3::new(sway, 0.0, -sway * 0.6);
        tf.rotation = beam_rot;
        tf.scale = Vec3::new(b.base_scale.x * breathe, b.base_scale.y, b.base_scale.z * breathe);
    }

    let Some(cam_tf) = cam_q.iter().next() else { return };
    let cam = cam_tf.translation();
    let wrap = |v: f32, half: f32| {
        let span = half * 2.0;
        ((v + half).rem_euclid(span)) - half
    };

    for (mut f, mut tf) in &mut fluffs {
        let dx = f.offset.x + t * f.drift_speed * 0.55 + (t * 0.7 + f.phase).sin() * 1.1;
        let dz = f.offset.z - t * f.drift_speed * 0.32 + (t * 0.55 + f.phase * 1.4).cos() * 1.1;
        let dy = f.offset.y - t * 0.18 + (t * 0.9 + f.phase).sin() * 0.45;

        let rx = wrap(dx - cam.x, FLUFF_BOX_XZ * 0.5);
        let rz = wrap(dz - cam.z, FLUFF_BOX_XZ * 0.5);
        let ry = ((dy - (cam.y - 1.5)).rem_euclid(FLUFF_BOX_Y)) - 1.5;

        let wx = cam.x + rx;
        let wz = cam.z + rz;
        let wxz = Vec2::new(wx, wz);
        if wxz.distance_squared(f.cached_xz) > 1.0 {
            f.cached_xz = wxz;
            f.cached_ground = terrain::height(wxz) + 0.35;
        }
        let pos = Vec3::new(wx, (cam.y + ry).max(f.cached_ground), wz);

        let dist = pos.distance(cam);
        let fade = ((dist - 1.2) / 1.8).clamp(0.0, 1.0) * (1.0 - (dist - 11.0) / 7.0).clamp(0.0, 1.0);
        tf.translation = pos;
        tf.rotation = Quat::from_euler(EulerRot::YXZ, t * 1.1 + f.phase, t * 0.7 + f.phase, 0.0);
        // Slightly flattened petal silhouette
        tf.scale = Vec3::new(f.base_scale, f.base_scale * 0.45, f.base_scale * 0.8) * fade.max(0.0001);
    }
}

pub struct DreamPlugin;

impl Plugin for DreamPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<Dream>()
            .add_systems(Startup, setup_dream_entities)
            .add_systems(
                Update,
                (
                    sync_dream_visibility,
                    animate_stardust,
                    animate_beams_and_fluff,
                ),
            );
    }
}
