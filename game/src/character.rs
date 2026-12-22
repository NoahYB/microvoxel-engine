//! A simple articulated micro-voxel 3D character model for the player, with a
//! `V` key toggle between first-person and third-person camera views.
//!
//! Built with `MiniVoxelBuilder` (4 cm mini-voxels) so it shares the farm's
//! crisp voxel AO and matte painterly lighting.

use bevy::prelude::*;

use crate::farm::srgb;
use crate::hands::HandRig;
use crate::terrain;
use crate::voxel::VoxelWorld;
use crate::voxel_mesh::MiniVoxelBuilder;
use crate::{EYE, Player};

/// Mini-voxel size (meters) for character parts.
const CV: f32 = 0.04;

/// Hip, shoulder, and neck pivot heights above the soles of the boots (meters).
const HIP_Y: f32 = 18.0 * CV;      // 0.72 m
const SHOULDER_Y: f32 = 30.5 * CV; // 1.22 m
const NECK_Y: f32 = 32.0 * CV;     // 1.28 m

/// Third-person camera distance behind the player's eye.
const THIRD_PERSON_DIST: f32 = 3.5;
const THIRD_PERSON_UP: f32 = 0.35;

/// Whether the camera is in first-person or third-person mode.
#[derive(Resource, Default, Clone, Copy, PartialEq, Eq, Debug)]
pub enum CameraView {
    #[default]
    FirstPerson,
    ThirdPerson,
}

impl CameraView {
    pub fn toggle(&mut self) {
        *self = match *self {
            CameraView::FirstPerson => CameraView::ThirdPerson,
            CameraView::ThirdPerson => CameraView::FirstPerson,
        };
    }

    pub fn name(self) -> &'static str {
        match self {
            CameraView::FirstPerson => "1st",
            CameraView::ThirdPerson => "3rd",
        }
    }
}

/// Colour palette for a character model, making it easy to reuse for NPCs later.
#[derive(Clone, Copy)]
pub struct CharacterPalette {
    pub skin: Vec3,
    pub skin_cheek: Vec3,
    pub eye: Vec3,
    pub hair: Vec3,
    pub hat_straw: Vec3,
    pub hat_straw_hi: Vec3,
    pub hat_band: Vec3,
    pub shirt: Vec3,
    pub shirt_shade: Vec3,
    pub overalls: Vec3,
    pub overalls_hi: Vec3,
    pub button: Vec3,
    pub leather: Vec3,
    pub boot: Vec3,
    pub sole: Vec3,
}

impl Default for CharacterPalette {
    fn default() -> Self {
        Self {
            skin: srgb(0.92, 0.76, 0.62),
            skin_cheek: srgb(0.90, 0.66, 0.56),
            eye: srgb(0.14, 0.12, 0.11),
            hair: srgb(0.32, 0.20, 0.13),
            hat_straw: srgb(0.88, 0.74, 0.42),
            hat_straw_hi: srgb(0.95, 0.83, 0.52),
            hat_band: srgb(0.24, 0.44, 0.28),
            shirt: srgb(0.94, 0.90, 0.82),
            shirt_shade: srgb(0.86, 0.81, 0.72),
            overalls: srgb(0.24, 0.36, 0.52),
            overalls_hi: srgb(0.30, 0.44, 0.60),
            button: srgb(0.86, 0.68, 0.28),
            leather: srgb(0.42, 0.24, 0.14),
            boot: srgb(0.30, 0.19, 0.12),
            sole: srgb(0.16, 0.12, 0.09),
        }
    }
}

/// Shared meshes and material for the character rig.
#[derive(Resource)]
pub struct CharacterAssets {
    pub head: Handle<Mesh>,
    pub torso: Handle<Mesh>,
    pub arm: Handle<Mesh>,
    pub leg: Handle<Mesh>,
    pub material: Handle<StandardMaterial>,
}

/// Root component of the player's articulated 3D character model.
#[derive(Component)]
pub struct PlayerCharacter {
    pub stride: f32,
    pub speed_smooth: f32,
    pub last_pos: Vec3,
    /// When true (used by headless screenshot views), keeps the character visible
    /// at its current transform without overwriting it from the camera.
    pub showcase_override: bool,
}

impl Default for PlayerCharacter {
    fn default() -> Self {
        Self {
            stride: 0.0,
            speed_smooth: 0.0,
            last_pos: Vec3::ZERO,
            showcase_override: false,
        }
    }
}

#[derive(Component)]
struct CharBody;

#[derive(Component)]
struct CharHead;

#[derive(Component)]
struct CharArm {
    /// -1.0 left, +1.0 right
    side: f32,
}

#[derive(Component)]
struct CharLeg {
    /// -1.0 left, +1.0 right
    side: f32,
}

/// Tracks the smooth camera pull-back distance in third-person.
#[derive(Resource, Default)]
struct CameraRigState {
    dist: f32,
}

pub struct CharacterPlugin;

impl Plugin for CharacterPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<CameraView>()
            .init_resource::<CameraRigState>()
            .add_systems(Startup, setup_character)
            .add_systems(
                Update,
                (
                    sync_and_animate_character,
                    update_camera_rig,
                )
                    .chain(),
            );
    }
}

// ---------------------------------------------------------------------------
// Micro-voxel mesh builders (character faces -Z)
// ---------------------------------------------------------------------------

fn build_head_mesh(p: &CharacterPalette) -> Mesh {
    let mut b = MiniVoxelBuilder::new(CV);

    // Neck (y = 0..=1)
    b.fill_box(IVec3::new(-1, 0, -1), IVec3::new(1, 1, 1), p.skin);

    // Head block (y = 2..=9, 8x8x8)
    b.fill_box(IVec3::new(-4, 2, -4), IVec3::new(3, 9, 3), p.skin);

    // Hair on back, sides, top, and bangs across the forehead
    b.fill_box(IVec3::new(-4, 4, 2), IVec3::new(3, 9, 3), p.hair);
    b.fill_box(IVec3::new(-4, 5, -2), IVec3::new(-4, 9, 2), p.hair);
    b.fill_box(IVec3::new(3, 5, -2), IVec3::new(3, 9, 2), p.hair);
    b.fill_box(IVec3::new(-4, 8, -4), IVec3::new(3, 9, 3), p.hair);
    // Subtle bangs notch
    b.set(IVec3::new(-3, 7, -4), p.hair);
    b.set(IVec3::new(2, 7, -4), p.hair);

    // Eyes & cheeks on front face (z = -4)
    b.set(IVec3::new(-2, 5, -4), p.eye);
    b.set(IVec3::new(-2, 6, -4), p.eye);
    b.set(IVec3::new(1, 5, -4), p.eye);
    b.set(IVec3::new(1, 6, -4), p.eye);
    b.set(IVec3::new(-3, 4, -4), p.skin_cheek);
    b.set(IVec3::new(2, 4, -4), p.skin_cheek);

    // Straw sun hat brim (y = 9, rounded octagon)
    for z in -7..=6 {
        for x in -7..=6 {
            let dx = x as f32 + 0.5;
            let dz = z as f32 + 0.5;
            let r2 = dx * dx + dz * dz;
            if r2 <= 46.0 && r2 >= 14.0 {
                let c = if (x + z) & 1 == 0 { p.hat_straw } else { p.hat_straw_hi };
                b.set(IVec3::new(x, 9, z), c);
            }
        }
    }

    // Hat ribbon band (y = 10)
    b.fill_box(IVec3::new(-4, 10, -4), IVec3::new(3, 10, 3), p.hat_band);

    // Hat crown (y = 11..=13)
    for y in 11..=12 {
        for z in -4..=3 {
            for x in -4..=3 {
                let c = if (x + y + z) & 1 == 0 { p.hat_straw } else { p.hat_straw_hi };
                b.set(IVec3::new(x, y, z), c);
            }
        }
    }
    for z in -3..=2 {
        for x in -3..=2 {
            let c = if (x + z) & 1 == 0 { p.hat_straw_hi } else { p.hat_straw };
            b.set(IVec3::new(x, 13, z), c);
        }
    }

    b.build()
}

fn build_torso_mesh(p: &CharacterPalette) -> Mesh {
    let mut b = MiniVoxelBuilder::new(CV);

    // Base linen shirt (y = 0..=13, width 10, depth 6)
    for y in 0..=13 {
        for z in -3..=2 {
            for x in -5..=4 {
                let c = if (x + y) & 1 == 0 { p.shirt } else { p.shirt_shade };
                b.set(IVec3::new(x, y, z), c);
            }
        }
    }

    // Overalls lower torso / waist (y = 0..=5)
    for y in 0..=5 {
        for z in -3..=2 {
            for x in -5..=4 {
                let c = if (x + y + z) % 3 == 0 { p.overalls_hi } else { p.overalls };
                b.set(IVec3::new(x, y, z), c);
            }
        }
    }

    // Front bib (y = 6..=10, z = -3)
    b.fill_box(IVec3::new(-3, 6, -3), IVec3::new(2, 10, -3), p.overalls);
    // Front pocket highlight
    b.fill_box(IVec3::new(-2, 6, -3), IVec3::new(1, 8, -3), p.overalls_hi);
    // Back bib (y = 6..=9, z = 2)
    b.fill_box(IVec3::new(-3, 6, 2), IVec3::new(2, 9, 2), p.overalls);

    // Shoulder straps (front, top, back)
    for sx in [-3, 2] {
        b.fill_box(IVec3::new(sx, 11, -3), IVec3::new(sx, 13, -3), p.overalls);
        b.fill_box(IVec3::new(sx, 13, -3), IVec3::new(sx, 13, 2), p.overalls);
        b.fill_box(IVec3::new(sx, 10, 2), IVec3::new(sx, 13, 2), p.overalls);
        // Brass buttons on bib
        b.set(IVec3::new(sx, 10, -3), p.button);
    }

    // Small leather seed pouch on the right hip (x = 5)
    b.fill_box(IVec3::new(5, 1, -1), IVec3::new(5, 4, 1), p.leather);
    b.set(IVec3::new(5, 3, 0), p.button);

    b.build()
}

fn build_arm_mesh(p: &CharacterPalette) -> Mesh {
    let mut b = MiniVoxelBuilder::new(CV);
    // Pivot is at shoulder (0, 0, 0); arm hangs down to y = -13
    // Rolled-up linen sleeve (y = -5..=1)
    for y in -5..=1 {
        for z in -1..=1 {
            for x in -1..=1 {
                let c = if y == -5 { p.shirt_shade } else { p.shirt };
                b.set(IVec3::new(x, y, z), c);
            }
        }
    }
    // Forearm & hand (y = -13..=-6)
    b.fill_box(IVec3::new(-1, -13, -1), IVec3::new(1, -6, 1), p.skin);
    b.build()
}

fn build_leg_mesh(p: &CharacterPalette) -> Mesh {
    let mut b = MiniVoxelBuilder::new(CV);
    // Pivot is at hip (0, 0, 0); sole of boot is at y = -18 (ground = 0)
    // Denim leg (y = -13..=-1)
    for y in -13..=-1 {
        for z in -2..=1 {
            for x in -2..=1 {
                let c = if y == -13 {
                    p.overalls_hi
                } else if (x + y) % 3 == 0 {
                    p.overalls_hi
                } else {
                    p.overalls
                };
                b.set(IVec3::new(x, y, z), c);
            }
        }
    }
    // Sturdy brown leather boot (y = -17..=-14)
    b.fill_box(IVec3::new(-2, -17, -2), IVec3::new(1, -14, 1), p.boot);
    // Toe box facing -Z
    b.fill_box(IVec3::new(-2, -17, -3), IVec3::new(1, -16, -3), p.boot);
    // Dark boot sole (y = -18)
    b.fill_box(IVec3::new(-2, -18, -3), IVec3::new(1, -18, 1), p.sole);
    b.build()
}

/// Spawn an articulated micro-voxel character rig at `pos`, facing `yaw`.
pub fn spawn_character_rig(
    commands: &mut Commands,
    assets: &CharacterAssets,
    pos: Vec3,
    yaw: f32,
    visible: bool,
) -> Entity {
    let mat = assets.material.clone();
    let root = commands
        .spawn((
            PlayerCharacter {
                last_pos: pos,
                ..default()
            },
            Transform::from_translation(pos).with_rotation(Quat::from_rotation_y(yaw)),
            if visible { Visibility::Inherited } else { Visibility::Hidden },
        ))
        .id();

    let body = commands
        .spawn((
            CharBody,
            Transform::default(),
            Visibility::Inherited,
        ))
        .id();

    let torso = commands
        .spawn((
            Mesh3d(assets.torso.clone()),
            MeshMaterial3d(mat.clone()),
            Transform::from_xyz(0.0, HIP_Y, 0.0),
        ))
        .id();

    let head = commands
        .spawn((
            CharHead,
            Mesh3d(assets.head.clone()),
            MeshMaterial3d(mat.clone()),
            Transform::from_xyz(0.0, NECK_Y, 0.0),
        ))
        .id();

    let left_arm = commands
        .spawn((
            CharArm { side: -1.0 },
            Mesh3d(assets.arm.clone()),
            MeshMaterial3d(mat.clone()),
            Transform::from_xyz(-0.26, SHOULDER_Y, 0.0),
        ))
        .id();

    let right_arm = commands
        .spawn((
            CharArm { side: 1.0 },
            Mesh3d(assets.arm.clone()),
            MeshMaterial3d(mat.clone()),
            Transform::from_xyz(0.26, SHOULDER_Y, 0.0),
        ))
        .id();

    let left_leg = commands
        .spawn((
            CharLeg { side: -1.0 },
            Mesh3d(assets.leg.clone()),
            MeshMaterial3d(mat.clone()),
            Transform::from_xyz(-0.10, HIP_Y, 0.0),
        ))
        .id();

    let right_leg = commands
        .spawn((
            CharLeg { side: 1.0 },
            Mesh3d(assets.leg.clone()),
            MeshMaterial3d(mat),
            Transform::from_xyz(0.10, HIP_Y, 0.0),
        ))
        .id();

    commands.entity(body).add_children(&[torso, head, left_arm, right_arm, left_leg, right_leg]);
    commands.entity(root).add_child(body);
    root
}

/// The farmer standing still, for the catalogue.
pub(crate) fn catalogue_figure() -> Vec<(Mesh, Transform, LinearRgba)> {
    let p = CharacterPalette::default();
    let at = |m: Mesh, x: f32, y: f32| (m, Transform::from_xyz(x, y, 0.0), LinearRgba::WHITE);
    vec![
        at(build_torso_mesh(&p), 0.0, HIP_Y),
        at(build_head_mesh(&p), 0.0, NECK_Y),
        at(build_arm_mesh(&p), -0.26, SHOULDER_Y),
        at(build_arm_mesh(&p), 0.26, SHOULDER_Y),
        at(build_leg_mesh(&p), -0.10, HIP_Y),
        at(build_leg_mesh(&p), 0.10, HIP_Y),
    ]
}

fn setup_character(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    let palette = CharacterPalette::default();
    let assets = CharacterAssets {
        head: meshes.add(build_head_mesh(&palette)),
        torso: meshes.add(build_torso_mesh(&palette)),
        arm: meshes.add(build_arm_mesh(&palette)),
        leg: meshes.add(build_leg_mesh(&palette)),
        material: materials.add(StandardMaterial {
            base_color: Color::WHITE,
            perceptual_roughness: 0.90,
            reflectance: 0.14,
            ..default()
        }),
    };

    let start = Vec2::new(4.0, 0.8);
    let pos = Vec3::new(start.x, terrain::height(start), start.y);
    spawn_character_rig(&mut commands, &assets, pos, 0.0, false);
    commands.insert_resource(assets);
}

// ---------------------------------------------------------------------------
// Systems: view toggle, character sync & walk animation, third-person camera
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn sync_and_animate_character(
    time: Res<Time>,
    view: Res<CameraView>,
    player: Query<(&Transform, &Player), Without<PlayerCharacter>>,
    mut root_q: Query<(&mut Transform, &mut Visibility, &mut PlayerCharacter)>,
    mut body_q: Query<&mut Transform, (With<CharBody>, Without<PlayerCharacter>, Without<Player>, Without<CharHead>, Without<CharArm>, Without<CharLeg>)>,
    mut head_q: Query<&mut Transform, (With<CharHead>, Without<PlayerCharacter>, Without<Player>, Without<CharBody>, Without<CharArm>, Without<CharLeg>)>,
    mut arms_q: Query<(&CharArm, &mut Transform), (Without<PlayerCharacter>, Without<Player>, Without<CharBody>, Without<CharHead>, Without<CharLeg>)>,
    mut legs_q: Query<(&CharLeg, &mut Transform), (Without<PlayerCharacter>, Without<Player>, Without<CharBody>, Without<CharHead>, Without<CharArm>)>,
) {
    let Ok((player_t, p)) = player.single() else { return };
    let Ok((mut root_t, mut root_vis, mut ch)) = root_q.single_mut() else { return };

    let dt = time.delta_secs().clamp(0.0, 0.05);
    let elapsed = time.elapsed_secs();

    if !ch.showcase_override {
        let want_vis = match *view {
            CameraView::FirstPerson => Visibility::Hidden,
            CameraView::ThirdPerson => Visibility::Inherited,
        };
        if *root_vis != want_vis {
            *root_vis = want_vis;
        }

        let (yaw, pitch, _) = player_t.rotation.to_euler(EulerRot::YXZ);
        let feet_pos = Vec3::new(player_t.translation.x, player_t.translation.y - EYE, player_t.translation.z);
        root_t.translation = feet_pos;
        root_t.rotation = Quat::from_rotation_y(yaw);

        let horiz_speed = if dt > 1e-4 {
            ((feet_pos - ch.last_pos).xz().length() / dt).min(12.0)
        } else {
            0.0
        };
        ch.last_pos = feet_pos;
        ch.speed_smooth += (horiz_speed - ch.speed_smooth) * (1.0 - (-12.0 * dt).exp());

        let on_ground = p.grounded && !p.flying;
        let walk_blend = if on_ground { (ch.speed_smooth / 3.2).clamp(0.0, 1.35) } else { 0.0 };
        ch.stride += dt * ch.speed_smooth * 2.5 * if on_ground { 1.0 } else { 0.0 };

        let swing = ch.stride.sin() * 0.62 * walk_blend.min(1.0);
        let bounce = ch.stride.sin().abs() * 0.035 * walk_blend.min(1.0);
        let breathe = (elapsed * 2.1).sin() * 0.008;

        if let Ok(mut bt) = body_q.single_mut() {
            bt.translation.y = bounce + breathe;
            // Slight forward lean while running
            bt.rotation = Quat::from_rotation_x(-0.07 * walk_blend.min(1.0));
        }

        if let Ok(mut ht) = head_q.single_mut() {
            ht.rotation = Quat::from_rotation_x((pitch * 0.65).clamp(-0.65, 0.65));
        }

        for (leg, mut lt) in &mut legs_q {
            let angle = if on_ground {
                swing * leg.side
            } else {
                // Airborne pose: one knee slightly forward, one back
                0.28 * leg.side
            };
            lt.rotation = Quat::from_rotation_x(angle);
        }

        for (arm, mut at) in &mut arms_q {
            let idle_sway = (elapsed * 1.7 + arm.side).sin() * 0.04;
            let pitch_angle = if on_ground {
                -swing * 0.85 * arm.side + idle_sway
            } else {
                0.35
            };
            // Slight outward angle so arms don't clip the torso
            let roll_angle = 0.06 * arm.side;
            at.rotation = Quat::from_rotation_x(pitch_angle) * Quat::from_rotation_z(roll_angle);
        }
    } else {
        // Gentle idle breathing in showcase mode
        let breathe = (elapsed * 2.0).sin() * 0.008;
        if let Ok(mut bt) = body_q.single_mut() {
            bt.translation.y = breathe;
            bt.rotation = Quat::IDENTITY;
        }
        if let Ok(mut ht) = head_q.single_mut() {
            ht.rotation = Quat::from_rotation_y(-0.12);
        }
        for (_, mut lt) in &mut legs_q {
            lt.rotation = Quat::IDENTITY;
        }
        for (arm, mut at) in &mut arms_q {
            at.rotation = Quat::from_rotation_z(0.06 * arm.side);
        }
    }
}

#[allow(clippy::type_complexity)]
fn update_camera_rig(
    time: Res<Time>,
    view: Res<CameraView>,
    mut rig: ResMut<CameraRigState>,
    voxels: Option<Res<VoxelWorld>>,
    player_q: Query<&Transform, With<Player>>,
    char_q: Query<&PlayerCharacter>,
    mut cam_q: Query<&mut Transform, (With<Camera3d>, Without<Player>)>,
    mut hand_q: Query<&mut Visibility, With<HandRig>>,
) {
    let Ok(player_t) = player_q.single() else { return };
    let Ok(mut cam_t) = cam_q.single_mut() else { return };
    let showcase = char_q.single().is_ok_and(|c| c.showcase_override);

    let dt = time.delta_secs().clamp(0.0, 0.05);
    let target_dist = match (*view, showcase) {
        (_, true) | (CameraView::FirstPerson, false) => 0.0,
        (CameraView::ThirdPerson, false) => THIRD_PERSON_DIST,
    };
    rig.dist += (target_dist - rig.dist) * (1.0 - (-12.0 * dt).exp());
    if (rig.dist - target_dist).abs() < 0.002 {
        rig.dist = target_dist;
    }

    if rig.dist <= 0.002 {
        cam_t.translation = Vec3::ZERO;
    } else {
        let frac = rig.dist / THIRD_PERSON_DIST;
        let mut local_off = Vec3::new(0.0, THIRD_PERSON_UP * frac, rig.dist);
        let world_pos = player_t.transform_point(local_off);
        let ground = match voxels.as_deref() {
            Some(vw) => vw.floor_at(world_pos.xz(), world_pos.y),
            None => terrain::height(world_pos.xz()),
        };
        let min_y = ground + 0.35;
        if world_pos.y < min_y {
            let clamped = Vec3::new(world_pos.x, min_y, world_pos.z);
            local_off = player_t.rotation.inverse() * (clamped - player_t.translation);
        }
        cam_t.translation = local_off;
    }

    let hand_vis = if showcase || *view == CameraView::ThirdPerson {
        Visibility::Hidden
    } else {
        Visibility::Inherited
    };
    for mut hv in &mut hand_q {
        if *hv != hand_vis {
            *hv = hand_vis;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn character_meshes_are_non_empty() {
        let p = CharacterPalette::default();
        assert!(build_head_mesh(&p).count_vertices() > 0);
        assert!(build_torso_mesh(&p).count_vertices() > 0);
        assert!(build_arm_mesh(&p).count_vertices() > 0);
        assert!(build_leg_mesh(&p).count_vertices() > 0);
    }

    #[test]
    fn camera_view_toggles() {
        let mut v = CameraView::default();
        assert_eq!(v, CameraView::FirstPerson);
        v.toggle();
        assert_eq!(v, CameraView::ThirdPerson);
        v.toggle();
        assert_eq!(v, CameraView::FirstPerson);
    }
}
