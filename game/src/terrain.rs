//! The procedural world: one height function, sampled forever in every direction.
//!
//! Everything about the land comes from a handful of noise functions of the
//! ground position, so the CPU (terrain meshes, rocks) and the GPU (grass in
//! `meadow_cull.wesl`, ground colour in `ground.wesl`) agree without sharing
//! any data. `world.wgsl` is the GPU copy of this file: keep them in step.
//!
//! The land around the player is cut into square chunks that are streamed in
//! and out as they walk. A chunk's ground mesh is finer the closer it is (four
//! levels, with skirts hiding the cracks between levels), and each chunk
//! carries its rocks, which swap between three meshes of their own with
//! distance (`VisibilityRange` dithers between them).

use bevy::{
    asset::RenderAssetUsages,
    camera::visibility::VisibilityRange,
    light::NotShadowCaster,
    mesh::Indices,
    platform::collections::{HashMap, HashSet},
    prelude::*,
    render::render_resource::PrimitiveTopology,
};

use crate::props::{self, PropMeshes};

// ---------------------------------------------------------------------------
// Noise (mirrored in world.wgsl)
// ---------------------------------------------------------------------------

pub fn pcg(v: u32) -> u32 {
    let s = v.wrapping_mul(747796405).wrapping_add(2891336453);
    let w = ((s >> ((s >> 28) + 4)) ^ s).wrapping_mul(277803737);
    (w >> 22) ^ w
}

/// A random number in [0, 1) for an integer cell.
pub fn hash2(i: IVec2, seed: u32) -> f32 {
    let h = pcg(pcg((i.x as u32) ^ seed.wrapping_mul(0x9e3779b9)) ^ (i.y as u32));
    (h >> 8) as f32 / 16777216.0
}

/// Smooth value noise in [-1, 1].
pub fn vnoise(p: Vec2, seed: u32) -> f32 {
    let fl = p.floor();
    let i = fl.as_ivec2();
    let f = p - fl;
    let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    let a = hash2(i, seed);
    let b = hash2(i + IVec2::new(1, 0), seed);
    let c = hash2(i + IVec2::new(0, 1), seed);
    let d = hash2(i + IVec2::new(1, 1), seed);
    let ab = a + (b - a) * u.x;
    let cd = c + (d - c) * u.x;
    (ab + (cd - ab) * u.y) * 2.0 - 1.0
}

pub fn fbm(p0: Vec2, octaves: u32, seed: u32) -> f32 {
    let (mut p, mut sum, mut amp, mut norm) = (p0, 0.0, 1.0, 0.0);
    for o in 0..octaves {
        sum += amp * vnoise(p, seed + o);
        norm += amp;
        amp *= 0.5;
        p = Vec2::new(p.x * 1.6 - p.y * 1.2 + 17.3, p.x * 1.2 + p.y * 1.6 - 9.1);
    }
    sum / norm
}

pub fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

// ---------------------------------------------------------------------------
// The land (mirrored in world.wgsl)
// ---------------------------------------------------------------------------

/// The river runs north-south along the west of the farm, wandering a little.
pub const RIVER_X: f32 = -31.0;
/// Half the river's width, the water level and the depth of its bed below the water.
pub const RIVER_HALF: f32 = 4.2;
pub const WATER_Y: f32 = -0.6;
const RIVER_DEPTH: f32 = 0.9;

/// Where the river's middle is, at a given z.
pub fn river_x(z: f32) -> f32 {
    RIVER_X + 5.0 * (z / 37.0).sin() + 2.5 * (z / 13.0 + 1.0).sin()
}

/// Distance (roughly) from the river's middle line.
pub fn river_dist(p: Vec2) -> f32 {
    let slope = 5.0 / 37.0 * (p.y / 37.0).cos() + 2.5 / 13.0 * (p.y / 13.0 + 1.0).cos();
    (p.x - river_x(p.y)).abs() / (1.0 + slope * slope).sqrt()
}

/// Ground height at a point (x, z): a nearly flat valley floor for the farm,
/// rising to hills east and west, with the river cut into it.
pub fn height(p: Vec2) -> f32 {
    // the farm's own ground: gentle, a few hand-spans of rise and fall
    let farm = 0.35 + 0.7 * fbm(p / 60.0, 2, 41) + 0.15 * vnoise(p / 9.0, 40);
    // the valley sides (skip 8 noise octaves across the flat valley floor |x - 12| <= 55 m)
    let side = smoothstep(55.0, 260.0, (p.x - 12.0).abs());
    let mut h = if side > 0.0 {
        let big = fbm(p / 420.0, 4, 10) * 0.5 + 0.6;
        let hills = fbm(p / 130.0 + Vec2::new(3.1, -7.7), 3, 20);
        let r = 1.0 - vnoise(p / 240.0, 30).abs();
        let wall = big * 70.0 + hills * 16.0 + r * r * 9.0;
        farm + side.powf(1.4) * wall.max(0.0)
    } else {
        farm
    };
    // the banks stay above the water, then drop to the bed
    let d = river_dist(p);
    h = h.max(0.25 * smoothstep(RIVER_HALF + 12.0, RIVER_HALF + 3.0, d));
    let bank = smoothstep(RIVER_HALF + 2.2, RIVER_HALF - 0.8, d);
    h + (WATER_Y - RIVER_DEPTH - h) * bank
}

/// Height and the ground's normal, by central differences.
pub fn ground(p: Vec2) -> (f32, Vec3) {
    let e = 0.5;
    let h = height(p);
    let dx = height(p + Vec2::X * e) - height(p - Vec2::X * e);
    let dz = height(p + Vec2::Y * e) - height(p - Vec2::Y * e);
    (h, Vec3::new(-dx, 2.0 * e, -dz).normalize())
}

// ---------------------------------------------------------------------------
// Chunks
// ---------------------------------------------------------------------------

pub const CHUNK: f32 = 64.0;
/// How far the ground reaches; the fog has swallowed it by then.
const GROUND_RADIUS: f32 = 900.0;
/// How far rocks are kept.
const PROP_RADIUS: f32 = 300.0;
/// Ground mesh quads across a chunk at each level, and the distance each level reaches.
const LODS: [(u32, f32); 4] = [(64, 150.0), (32, 300.0), (16, 560.0), (8, f32::INFINITY)];
/// Most chunk meshes built in one frame after the first.
const BUILD_BUDGET: usize = 10;

#[derive(Resource)]
pub struct WorldAssets {
    pub ground: Handle<crate::light::Ground>,
    pub props: PropMeshes,
    pub prop_material: Handle<StandardMaterial>,
}

struct ChunkState {
    entity: Entity,
    lod: usize,
    props: bool,
}

#[derive(Resource, Default)]
pub struct Chunks {
    map: HashMap<IVec2, ChunkState>,
    first: bool,
}

/// The point the world streams around.
#[derive(Component)]
pub struct Streamer;

fn chunk_dist(c: IVec2, p: Vec2) -> f32 {
    let lo = c.as_vec2() * CHUNK;
    let q = p.clamp(lo, lo + CHUNK);
    q.distance(p)
}

fn lod_for(d: f32) -> usize {
    LODS.iter().position(|(_, reach)| d < *reach).unwrap()
}

/// The ground mesh for a chunk, at `n` quads across, with a skirt round the edge.
pub fn ground_mesh(c: IVec2, n: u32) -> Mesh {
    let origin = c.as_vec2() * CHUNK;
    let step = CHUNK / n as f32;
    let m = n as i32 + 1;
    // heights with a one-sample border, for normals
    let w = (m + 2) as usize;
    let mut hs = vec![0.0f32; w * w];
    for j in -1..=m {
        for i in -1..=m {
            hs[(j + 1) as usize * w + (i + 1) as usize] = height(origin + Vec2::new(i as f32, j as f32) * step);
        }
    }
    let h = |i: i32, j: i32| hs[(j + 1) as usize * w + (i + 1) as usize];
    let mut pos = Vec::with_capacity((m * m) as usize + 4 * m as usize);
    let mut nrm = Vec::with_capacity(pos.capacity());
    for j in 0..m {
        for i in 0..m {
            let p = origin + Vec2::new(i as f32, j as f32) * step;
            pos.push([p.x, h(i, j), p.y]);
            let n = Vec3::new(h(i - 1, j) - h(i + 1, j), 2.0 * step, h(i, j - 1) - h(i, j + 1)).normalize();
            nrm.push(n.to_array());
        }
    }
    let at = |i: i32, j: i32| (j * m + i) as u32;
    let mut idx = Vec::with_capacity((n * n * 6) as usize + 24 * n as usize);
    for j in 0..m - 1 {
        for i in 0..m - 1 {
            let (a, b, c2, d) = (at(i, j), at(i + 1, j), at(i, j + 1), at(i + 1, j + 1));
            idx.extend([a, c2, b, b, c2, d]);
        }
    }
    // skirts: each edge drops a curtain so cracks against a coarser neighbour don't show
    let drop = 2.0 + step * 0.5;
    let edges: [Vec<(i32, i32)>; 4] = [
        (0..m).map(|i| (i, 0)).collect(),
        (0..m).map(|j| (m - 1, j)).collect(),
        (0..m).rev().map(|i| (i, m - 1)).collect(),
        (0..m).rev().map(|j| (0, j)).collect(),
    ];
    for edge in edges {
        let start = pos.len() as u32;
        for &(i, j) in &edge {
            let p = pos[at(i, j) as usize];
            pos.push([p[0], p[1] - drop, p[2]]);
            nrm.push(nrm[at(i, j) as usize]);
        }
        for k in 0..edge.len() as u32 - 1 {
            let (ti, tj) = edge[k as usize];
            let (ui, uj) = edge[k as usize + 1];
            let (a, b) = (at(ti, tj), at(ui, uj));
            let (c2, d) = (start + k, start + k + 1);
            // both windings: the skirt is seen from either side
            idx.extend([a, b, c2, c2, b, d, a, c2, b, c2, d, b]);
        }
    }
    Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::RENDER_WORLD)
        .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, pos)
        .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, nrm)
        .with_inserted_indices(Indices::U32(idx))
}

/// Where each of a rock's detail levels fades in and out: each pair is where
/// one level fades out and the next fades in.
fn ranges() -> [VisibilityRange; 3] {
    let r = |a: f32, b: f32, c: f32, d: f32| VisibilityRange { start_margin: a..b, end_margin: c..d, use_aabb: false };
    [r(0.0, 0.0, 35.0, 45.0), r(35.0, 45.0, 120.0, 140.0), r(120.0, 140.0, PROP_RADIUS - 40.0, PROP_RADIUS)]
}

fn spawn_props(commands: &mut Commands, parent: Entity, c: IVec2, assets: &WorldAssets) {
    let origin = c.as_vec2() * CHUNK;
    // rocks: scattered, and more where the ground is steep
    let cell = 4.5;
    let lo = (origin / cell).floor().as_ivec2();
    let hi = ((origin + CHUNK) / cell).ceil().as_ivec2();
    for j in lo.y..hi.y {
        for i in lo.x..hi.x {
            let k = IVec2::new(i, j);
            let pos = (k.as_vec2() + 0.1 + 0.8 * Vec2::new(hash2(k, 201), hash2(k, 202))) * cell;
            // each rock belongs to the chunk it sits in
            if (pos / CHUNK).floor().as_ivec2() != c {
                continue;
            }
            let (h, n) = ground(pos);
            let steep = smoothstep(0.92, 0.75, n.y);
            // stones in and along the river, more on the hillsides and open ground, none in the farmyard
            let river = smoothstep(RIVER_HALF + 5.0, RIVER_HALF - 1.0, river_dist(pos));
            if hash2(k, 203) > 0.012 + 0.5 * river + 0.4 * steep || crate::farm::farm().occupied(pos) {
                continue;
            }
            let s = 0.4 + 1.4 * hash2(k, 204).powi(2) + steep * 0.8;
            let scale = Vec3::new(s * (0.9 + 0.5 * hash2(k, 205)), s * (0.5 + 0.4 * hash2(k, 206)), s);
            let variant = (hash2(k, 207) * props::VARIANTS as f32) as u32;
            // settled into the slope
            let t = Transform::from_translation(Vec3::new(pos.x, h - 0.25 * s, pos.y))
                .with_rotation(Quat::from_rotation_arc(Vec3::Y, n) * Quat::from_rotation_y(hash2(k, 208) * 6.283))
                .with_scale(scale);
            for (lod, range) in ranges().into_iter().enumerate() {
                let mut e = commands.spawn((
                    Mesh3d(assets.props.get(variant, lod)),
                    MeshMaterial3d(assets.prop_material.clone()),
                    t,
                    range,
                    ChildOf(parent),
                ));
                if lod == 2 {
                    e.insert(NotShadowCaster);
                }
            }
        }
    }
}

pub fn stream_world(
    mut commands: Commands,
    mut chunks: ResMut<Chunks>,
    mut meshes: ResMut<Assets<Mesh>>,
    assets: Res<WorldAssets>,
    streamer: Single<&GlobalTransform, With<Streamer>>,
) {
    let p = streamer.translation().xz();
    let here = (p / CHUNK).floor().as_ivec2();
    let reach = (GROUND_RADIUS / CHUNK).ceil() as i32 + 1;

    // what should exist, nearest first
    let mut wanted = vec![];
    for j in -reach..=reach {
        for i in -reach..=reach {
            let c = here + IVec2::new(i, j);
            let d = chunk_dist(c, p);
            if d < GROUND_RADIUS {
                wanted.push((d, c));
            }
        }
    }
    wanted.sort_by(|a, b| a.0.total_cmp(&b.0));

    let budget = if chunks.first { BUILD_BUDGET } else { usize::MAX };
    chunks.first = true;
    let mut built = 0;
    let mut keep = HashSet::new();
    for (d, c) in wanted {
        keep.insert(c);
        let lod = lod_for(d);
        let props = d < PROP_RADIUS;
        match chunks.map.get_mut(&c) {
            Some(s) => {
                if s.lod != lod && built < budget {
                    built += 1;
                    commands.entity(s.entity).insert(Mesh3d(meshes.add(ground_mesh(c, LODS[lod].0))));
                    s.lod = lod;
                }
                if s.props != props && built < budget {
                    built += 1;
                    if props {
                        spawn_props(&mut commands, s.entity, c, &assets);
                    } else {
                        commands.entity(s.entity).despawn_related::<Children>();
                    }
                    s.props = props;
                }
            }
            None if built < budget => {
                built += 1;
                let entity = commands
                    .spawn((
                        Mesh3d(meshes.add(ground_mesh(c, LODS[lod].0))),
                        MeshMaterial3d(assets.ground.clone()),
                        Transform::default(),
                        Visibility::default(),
                        NotShadowCaster,
                    ))
                    .id();
                if props {
                    spawn_props(&mut commands, entity, c, &assets);
                }
                chunks.map.insert(c, ChunkState { entity, lod, props });
            }
            None => {}
        }
    }
    // let go of what has fallen behind (with a margin, so walking on a chunk
    // edge doesn't churn)
    chunks.map.retain(|c, s| {
        let stay = keep.contains(c) || chunk_dist(*c, p) < GROUND_RADIUS + CHUNK;
        if !stay {
            commands.entity(s.entity).despawn();
        }
        stay
    });
}

pub struct TerrainPlugin;

impl Plugin for TerrainPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<Chunks>().add_systems(PostUpdate, stream_world.after(TransformSystems::Propagate));
    }
}

pub fn setup_assets(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut grounds: ResMut<Assets<crate::light::Ground>>,
    field: Res<crate::crops::FieldMap>,
) {
    let ground = grounds.add(crate::light::ground_material(field.image.clone()));
    let prop_material = materials.add(StandardMaterial {
        perceptual_roughness: 0.85,
        reflectance: 0.25,
        ..default()
    });
    commands.insert_resource(WorldAssets { ground, props: props::build(&mut meshes), prop_material });
}

