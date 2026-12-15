//! The procedural world: one height function, sampled forever in every direction.
//!
//! Everything about the land comes from a handful of noise functions of the
//! ground position, so the CPU (terrain meshes, trees) and the GPU (grass in
//! `meadow_cull.wesl`, ground colour in `ground.wesl`) agree without sharing
//! any data. `world.wgsl` is the GPU copy of this file: keep them in step.
//!
//! The land around the player is cut into square chunks that are streamed in
//! and out as they walk. A chunk's ground mesh is finer the closer it is (four
//! levels, with skirts hiding the cracks between levels), and each chunk
//! carries its trees, bushes and rocks, which swap between three meshes of
//! their own with distance (`VisibilityRange` dithers between them).

use bevy::{
    asset::RenderAssetUsages,
    camera::visibility::VisibilityRange,
    light::NotShadowCaster,
    mesh::Indices,
    platform::collections::{HashMap, HashSet},
    prelude::*,
    render::render_resource::PrimitiveTopology,
};

use crate::props::{self, PropKind, PropMeshes};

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

/// Ground height at a point (x, z).
pub fn height(p: Vec2) -> f32 {
    let big = fbm(p / 420.0, 4, 10);
    let hills = fbm(p / 130.0 + Vec2::new(3.1, -7.7), 3, 20);
    let r = 1.0 - vnoise(p / 240.0, 30).abs();
    let mut h = big * 55.0 + hills * 14.0 + r * r * 9.0 + vnoise(p / 21.0, 40) * 0.8;
    // low ground flattens into broad meadows
    if h < 0.0 {
        h *= 0.35;
    }
    h
}

/// How wooded the land is here, 0 to 1.
pub fn forest(p: Vec2) -> f32 {
    smoothstep(0.02, 0.32, fbm(p / 230.0 + Vec2::new(-90.0, 30.0), 3, 50))
}

pub const TREE_CELL: f32 = 6.0;

#[derive(Clone, Copy)]
pub struct Tree {
    pub pos: Vec2,
    pub kind: PropKind,
    pub size: f32,
    pub variant: u32,
    pub yaw: f32,
}

/// The tree (or bush) growing in a cell, if any. One per cell at most.
pub fn tree_at(c: IVec2) -> Option<Tree> {
    let r0 = hash2(c, 101);
    if r0 >= 0.76 {
        return None;
    }
    let f = forest((c.as_vec2() + 0.5) * TREE_CELL);
    if r0 >= 0.01 + 0.75 * f {
        return None;
    }
    let pos = (c.as_vec2() + 0.15 + 0.7 * Vec2::new(hash2(c, 102), hash2(c, 103))) * TREE_CELL;
    let k = hash2(c, 104);
    let kind = if k < 0.1 + 0.35 * f {
        PropKind::Conifer
    } else if k > 0.6 + 0.2 * f {
        PropKind::Bush
    } else {
        PropKind::Broadleaf
    };
    Some(Tree {
        pos,
        kind,
        size: 0.7 + 0.6 * hash2(c, 105),
        variant: (hash2(c, 106) * props::VARIANTS as f32) as u32,
        yaw: hash2(c, 107) * std::f32::consts::TAU,
    })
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
/// How far trees, bushes and rocks are kept.
const PROP_RADIUS: f32 = 560.0;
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

/// The distances over which a prop's detail levels hand over, by kind:
/// each pair is where one level fades out and the next fades in.
fn ranges(kind: PropKind) -> [Option<VisibilityRange>; 3] {
    let r = |a: f32, b: f32, c: f32, d: f32| Some(VisibilityRange { start_margin: a..b, end_margin: c..d, use_aabb: false });
    match kind {
        PropKind::Broadleaf | PropKind::Conifer => {
            [r(0.0, 0.0, 45.0, 55.0), r(45.0, 55.0, 140.0, 160.0), r(140.0, 160.0, PROP_RADIUS - 60.0, PROP_RADIUS - 20.0)]
        }
        PropKind::Bush => [r(0.0, 0.0, 30.0, 40.0), r(30.0, 40.0, 160.0, 180.0), None],
        PropKind::Rock => [r(0.0, 0.0, 40.0, 50.0), r(40.0, 50.0, 220.0, 240.0), None],
    }
}

fn spawn_props(commands: &mut Commands, parent: Entity, c: IVec2, assets: &WorldAssets) {
    let origin = c.as_vec2() * CHUNK;
    let mut place = |kind: PropKind, variant: u32, pos: Vec2, yaw: f32, scale: Vec3, sink: f32| {
        let (h, n) = ground(pos);
        // rocks settle into the slope; trees stand up straight
        let rot = if kind == PropKind::Rock { Quat::from_rotation_arc(Vec3::Y, n) } else { Quat::IDENTITY };
        let t = Transform::from_translation(Vec3::new(pos.x, h - sink, pos.y))
            .with_rotation(rot * Quat::from_rotation_y(yaw))
            .with_scale(scale);
        for (lod, range) in ranges(kind).into_iter().enumerate() {
            let Some(range) = range else { continue };
            let mut e = commands.spawn((
                Mesh3d(assets.props.get(kind, variant, lod)),
                MeshMaterial3d(assets.prop_material.clone()),
                t,
                range,
                ChildOf(parent),
            ));
            if lod == 2 {
                e.insert(NotShadowCaster);
            }
        }
    };
    // trees and bushes
    let lo = (origin / TREE_CELL).floor().as_ivec2();
    let hi = ((origin + CHUNK) / TREE_CELL).ceil().as_ivec2();
    for j in lo.y..hi.y {
        for i in lo.x..hi.x {
            let Some(t) = tree_at(IVec2::new(i, j)) else { continue };
            // each tree belongs to the chunk its trunk stands in
            if (t.pos / CHUNK).floor().as_ivec2() != c {
                continue;
            }
            place(t.kind, t.variant, t.pos, t.yaw, Vec3::splat(t.size), 0.1);
        }
    }
    // rocks: scattered, and more where the ground is steep
    let cell = 9.0;
    let lo = (origin / cell).floor().as_ivec2();
    let hi = ((origin + CHUNK) / cell).ceil().as_ivec2();
    for j in lo.y..hi.y {
        for i in lo.x..hi.x {
            let k = IVec2::new(i, j);
            let pos = (k.as_vec2() + 0.1 + 0.8 * Vec2::new(hash2(k, 201), hash2(k, 202))) * cell;
            if (pos / CHUNK).floor().as_ivec2() != c {
                continue;
            }
            let (_, n) = ground(pos);
            let steep = smoothstep(0.92, 0.75, n.y);
            if hash2(k, 203) > 0.012 + 0.4 * steep {
                continue;
            }
            let s = 0.4 + 1.4 * hash2(k, 204).powi(2) + steep * 0.8;
            let scale = Vec3::new(s * (0.9 + 0.5 * hash2(k, 205)), s * (0.5 + 0.4 * hash2(k, 206)), s);
            place(PropKind::Rock, (hash2(k, 207) * props::VARIANTS as f32) as u32, pos, hash2(k, 208) * 6.283, scale, 0.25 * s);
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
) {
    let ground = grounds.add(crate::light::ground_material());
    let prop_material = materials.add(StandardMaterial {
        perceptual_roughness: 0.85,
        reflectance: 0.25,
        ..default()
    });
    commands.insert_resource(WorldAssets { ground, props: props::build(&mut meshes), prop_material });
}

