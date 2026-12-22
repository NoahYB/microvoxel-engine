//! Live micro-voxel world streaming, Noita-style emergent cellular simulation
//! (falling dirt/sand piles, 3D flowing water, river-bank inflow, moisture
//! soaking into dry soil), distant stepped-voxel horizon, and dig/place helpers.

use bevy::{
    asset::uuid_handle,
    light::NotShadowCaster,
    pbr::{ExtendedMaterial, MaterialExtension},
    platform::collections::{HashMap, HashSet},
    prelude::*,
    render::{
        RenderApp,
        mesh::allocator::MeshAllocatorSettings,
        render_resource::AsBindGroup,
        slab_allocator::SlabAllocatorSettings,
    },
    shader::ShaderRef,
    tasks::{AsyncComputeTaskPool, Task, futures_lite::future, poll_once},
};

const SOFT_VOXEL_SHADER: Handle<Shader> = uuid_handle!("9f4c1a82-3b7e-4d1c-8a2f-6e91d4c05b21");
const FAR_CUTOUT_SHADER: Handle<Shader> = uuid_handle!("9f4c1a82-3b7e-4d1c-8a2f-6e91d4c05b22");

pub type SoftVoxelMat = ExtendedMaterial<StandardMaterial, SoftVoxelExt>;
pub type FarCutoutMat = ExtendedMaterial<StandardMaterial, FarCutoutExt>;

#[derive(Asset, AsBindGroup, Reflect, Debug, Clone)]
pub struct SoftVoxelExt {
    /// xyz: direction toward active directional light (sun/moon), w: cozy softness (0..1)
    #[uniform(100)]
    pub light_cozy: Vec4,
    /// rgb: linear warm wrap-bounce luminance, w: night factor (0..1)
    #[uniform(100)]
    pub warm_fill: Vec4,
    /// rgb: linear soft sky/shadow hemisphere bounce luminance, w: unused
    #[uniform(100)]
    pub cool_fill: Vec4,
}

impl MaterialExtension for SoftVoxelExt {
    /// bends grass, flowers and leaves in the wind (see `soft_voxel.wesl`)
    fn vertex_shader() -> ShaderRef {
        SOFT_VOXEL_SHADER.into()
    }

    fn fragment_shader() -> ShaderRef {
        SOFT_VOXEL_SHADER.into()
    }
}

#[derive(Asset, AsBindGroup, Reflect, Debug, Clone)]
pub struct FarCutoutExt {
    /// xy: live micro-voxel ring center (world xz), z: cutout radius squared, w: 1.0 solid (soft-lit), 0.0 water
    #[uniform(100)]
    pub ring: Vec4,
    /// xyz: direction toward active directional light (sun/moon), w: cozy softness (0..1)
    #[uniform(100)]
    pub light_cozy: Vec4,
    /// rgb: linear warm wrap-bounce luminance, w: night factor (0..1)
    #[uniform(100)]
    pub warm_fill: Vec4,
    /// rgb: linear soft sky/shadow hemisphere bounce luminance, w: unused
    #[uniform(100)]
    pub cool_fill: Vec4,
}

impl MaterialExtension for FarCutoutExt {
    fn fragment_shader() -> ShaderRef {
        FAR_CUTOUT_SHADER.into()
    }
}

use crate::light::Look;
use crate::paint::CozyShading;

use crate::terrain::{self, CHUNK as FAR_CHUNK, RIVER_HALF, WATER_Y, pcg};
use crate::voxel::{CHUNK_M, CS, CS_I, Mat, Voxel, VoxelWorld, nb_index, split_vox, vox_center};
use crate::voxel_mesh::{ChunkMeshes, ChunkNeighborhood, mesh_chunk_lod, mesh_chunk_snapshot};
use crate::voxel_world::{DistantChunkMeshes, WorldStamps, build_instanced_tree_mesh, distant_voxel_mesh, generate_chunk_local};

/// Horizontal live micro-voxel radius in chunks (`15 * 4 m = 60 m`, 120 m across).
#[allow(dead_code)]
pub const STREAM_RADIUS_CHUNKS: i32 = 15;
/// Radius in chunks for full 100% micro-voxel grass blades & wildflowers (`3 * 4 m = 12 m`).
const GRASS_FULL_RADIUS_CHUNKS: i32 = 3;
/// Radius in chunks for mid-density grass & full wildflowers (`6 * 4 m = 24 m`).
const GRASS_MID_RADIUS_CHUNKS: i32 = 6;
/// Radius in chunks for tapered outer wildflower dabs (`9 * 4 m = 36 m`).
const GRASS_OUTER_RADIUS_CHUNKS: i32 = 9;
/// Radius in chunks for full `0.125 m` LOD-0 micro-voxel meshing (`5 * 4 m = 20 m`; beyond uses `0.25 m` LOD-1).
const FULL_DETAIL_RADIUS_CHUNKS: i32 = 5;
/// Full-detail radius for canopy (leafy) chunks (`3 * 4 m = 12 m`): keeps nearby
/// trees at crisp `0.125 m` micro-voxel detail while mid/far canopies use `0.25 m` LOD.
const CANOPY_FULL_DETAIL_RADIUS_CHUNKS: i32 = 3;
/// Radius in chunks where even flat ground casts shadows (matches near shadow cascade `14 m`).
const NEAR_SHADOW_RADIUS_CHUNKS: i32 = 3;
/// Radius in chunks for shadow-casting live chunks (`6 * 4 m = 24 m`).
const SHADOW_RADIUS_CHUNKS: i32 = 6;
/// Radius for stepped macro-voxel distant horizon chunks (`64 m` each).
#[allow(dead_code)]
const FAR_RADIUS_M: f32 = 420.0;
/// Max concurrent background chunk generation tasks on `AsyncComputeTaskPool`.
const MAX_INFLIGHT_GEN: usize = 16;
/// Max finished generated chunks integrated per frame on the main thread.
const MAX_GEN_APPLY_PER_FRAME: usize = 24;
/// Max concurrent background chunk meshing tasks on `AsyncComputeTaskPool`.
const MAX_INFLIGHT_MESH: usize = 16;
/// Max completed chunk meshes uploaded to the GPU per frame during interactive walking.
const MAX_MESH_UPLOAD_PER_FRAME: usize = 4;
/// Max player-modified / cellular-sim chunks remeshed immediately per frame (for instant dig feedback).
const SYNC_MODIFIED_MESH_BUDGET: usize = 4;
/// Max concurrent background `FarHorizon` chunk rebuild tasks on `AsyncComputeTaskPool`.
const MAX_INFLIGHT_FAR: usize = 2;
/// Max completed `FarHorizon` meshes uploaded to the GPU per frame during interactive walking.
const MAX_FAR_UPLOAD_PER_FRAME: usize = 1;
/// Max out-of-range chunk entities despawned per frame to avoid GPU slab-free bursts.
const MAX_DESPAWN_PER_FRAME: usize = 8;
/// Cellular simulation tick interval (seconds -> 18 Hz).
const SIM_DT: f32 = 1.0 / 18.0;

#[derive(Resource)]
pub struct VoxelMaterials {
    pub solid: Handle<SoftVoxelMat>,
    pub water: Handle<StandardMaterial>,
    pub far_solid: Handle<FarCutoutMat>,
    pub far_water: Handle<FarCutoutMat>,
    pub forest_solid: Handle<SoftVoxelMat>,
    pub far_forest_solid: Handle<FarCutoutMat>,
}

/// GPU-instanced crisp distant tree proxy (replaces chunky horizon macro-voxel blocks).
#[derive(Component)]
struct DistantTreeProxy {
    at: Vec2,
    near_mesh: Handle<Mesh>,
    far_mesh: Handle<Mesh>,
    is_forest: bool,
    /// 0 = hidden, 1 = near (0.25 m), 2 = far (0.50 m)
    tier: u8,
    uses_cutout: bool,
}

#[derive(Resource, Default)]
struct DistantTreesSync {
    last_ring: Option<LiveRing>,
    last_far_m: f32,
}

pub struct FarChunkEntry {
    pub solid_entity: Option<Entity>,
    pub water_entity: Option<Entity>,
    pub solid_tris: u32,
    pub water_tris: u32,
    pub step: f32,
    pub uses_cutout: bool,
    pub casts_shadow: bool,
}

/// Max cached `FarHorizon` `(chunk, step)` mesh handle pairs kept in RAM/VRAM.
const MAX_FAR_MESH_CACHE: usize = 512;

#[inline]
fn far_step_key(step: f32) -> u32 {
    (step * 10.0).round() as u32
}

#[derive(Clone)]
pub struct CachedFarMeshes {
    pub solid: Option<(Handle<Mesh>, Option<bevy::camera::primitives::Aabb>, u32)>,
    pub water: Option<(Handle<Mesh>, Option<bevy::camera::primitives::Aabb>, u32)>,
    last_used: u64,
}

#[derive(Resource, Default)]
pub struct FarHorizon {
    pub chunks: HashMap<IVec2, FarChunkEntry>,
    pub last_skip: Option<(Vec2, Vec2)>,
    pub mesh_cache: HashMap<(IVec2, u32), CachedFarMeshes>,
    pub cache_clock: u64,
}

impl FarHorizon {
    fn get_cached(&mut self, fc: IVec2, step: f32) -> Option<CachedFarMeshes> {
        let key = (fc, far_step_key(step));
        let entry = self.mesh_cache.get_mut(&key)?;
        self.cache_clock = self.cache_clock.wrapping_add(1);
        entry.last_used = self.cache_clock;
        Some(entry.clone())
    }

    fn put_cached(&mut self, fc: IVec2, step: f32, mut cached: CachedFarMeshes) {
        self.cache_clock = self.cache_clock.wrapping_add(1);
        cached.last_used = self.cache_clock;
        self.mesh_cache.insert((fc, far_step_key(step)), cached);
        if self.mesh_cache.len() > MAX_FAR_MESH_CACHE + 64 {
            let to_drop = self.mesh_cache.len() - MAX_FAR_MESH_CACHE;
            let mut ages: Vec<((IVec2, u32), u64)> = self.mesh_cache.iter().map(|(&k, v)| (k, v.last_used)).collect();
            ages.select_nth_unstable_by_key(to_drop - 1, |&(_, t)| t);
            for &(k, _) in &ages[..to_drop] {
                self.mesh_cache.remove(&k);
            }
        }
    }
}

struct PendingFarJob {
    fc: IVec2,
    step: f32,
}

#[derive(Resource, Default)]
struct AsyncStreamTasks {
    gen_tasks: HashMap<IVec3, Task<crate::voxel::Chunk>>,
    mesh_tasks: HashMap<IVec3, (u8, u8, u32, Task<ChunkMeshes>)>,
    /// Finished meshes waiting for a GPU upload slot (`MAX_MESH_UPLOAD_PER_FRAME`).
    mesh_ready: HashMap<IVec3, (u8, u8, u32, ChunkMeshes)>,
    /// Wanted chunks not yet generated (queued or in flight). Chunks next to one of
    /// these wait to mesh, so their borders are built against real neighbour data.
    awaiting: HashSet<IVec3>,
    far_queue: Vec<PendingFarJob>,
    far_tasks: HashMap<IVec2, (f32, Task<DistantChunkMeshes>)>,
}

impl AsyncStreamTasks {
    fn clear(&mut self) {
        self.gen_tasks.clear();
        self.mesh_tasks.clear();
        self.mesh_ready.clear();
        self.awaiting.clear();
        self.far_queue.clear();
        self.far_tasks.clear();
    }

    fn is_idle(&self) -> bool {
        self.gen_tasks.is_empty()
            && self.mesh_tasks.is_empty()
            && self.mesh_ready.is_empty()
            && self.far_queue.is_empty()
            && self.far_tasks.is_empty()
    }
}

/// The disc around the streamer where live chunks are drawn and the `FarHorizon`
/// (and distant tree proxies) are cut away. Its radius shrinks to the edge of what
/// is actually meshed while streaming catches up, so the horizon fills in instead
/// of leaving holes.
#[derive(Resource, Default, Clone, Copy, PartialEq)]
pub struct LiveRing {
    pub center: Vec2,
    pub radius: f32,
}

#[inline]
fn nb_offsets() -> impl Iterator<Item = IVec3> {
    (0..27).filter(|&i| i != 13).map(|i| IVec3::new(i % 3 - 1, i / 9 - 1, (i / 3) % 3 - 1))
}

/// Bitmask (`nb_index`) of the 26 neighbours of `c` that are not loaded.
fn world_missing_mask(world: &VoxelWorld, c: IVec3) -> u32 {
    let mut m = 0;
    for d in nb_offsets() {
        if !world.chunks.contains_key(&(c + d)) {
            m |= 1 << nb_index(d);
        }
    }
    m
}

/// Chunk `c` just became present: remesh already-meshed neighbours that were built without it.
fn on_chunk_arrived(world: &mut VoxelWorld, c: IVec3) {
    for d in nb_offsets() {
        let a = c + d;
        if let Some(ach) = world.chunks.get(&a) {
            if ach.meshed && ach.non_air > 0 && ach.mesh_missing_nb & (1 << nb_index(-d)) != 0 {
                world.dirty_meshes.insert(a);
            }
        }
    }
}

#[inline]
fn neighbours_awaited(awaiting: &HashSet<IVec3>, c: IVec3) -> bool {
    !awaiting.is_empty() && nb_offsets().any(|d| awaiting.contains(&(c + d)))
}

fn apply_ring(far_mats: &mut Assets<FarCutoutMat>, mats: &VoxelMaterials, ring: LiveRing) {
    let r2 = ring.radius * ring.radius;
    let ring_solid = Vec4::new(ring.center.x, ring.center.y, r2, 1.0);
    let ring_water = Vec4::new(ring.center.x, ring.center.y, r2, 0.0);
    if let Some(mut m) = far_mats.get_mut(&mats.far_solid) {
        m.extension.ring = ring_solid;
    }
    if let Some(mut m) = far_mats.get_mut(&mats.far_forest_solid) {
        m.extension.ring = ring_solid;
    }
    if let Some(mut m) = far_mats.get_mut(&mats.far_water) {
        m.extension.ring = ring_water;
    }
}

/// Set to `true` (e.g. in headless `VILLAGE_SHOTS` mode right after teleporting
/// the camera) to synchronously generate and mesh all chunks in view in one step.
#[derive(Resource, Default)]
pub struct FlushVoxels {
    pub flush_all: bool,
}

#[derive(Resource)]
struct SimTimer(Timer);

impl Default for SimTimer {
    fn default() -> Self {
        SimTimer(Timer::from_seconds(SIM_DT, TimerMode::Repeating))
    }
}

/// Flat warm-brown sRGB colour for freshly tilled earth voxels.
const TILLED_BROWN: (f32, f32, f32) = (0.34, 0.22, 0.13);

/// Convert surface earth voxels around `center` (horizontal disk of `radius` voxels)
/// into flat brown `Mat::TilledSoil` without digging a hole, clearing any grass blades
/// or wildflowers sitting on top. Returns `(tilled_count, sample_colors)`.
pub fn till_patch(world: &mut VoxelWorld, center: IVec3, radius: i32) -> (u32, Vec<Vec3>) {
    // If the player aimed at a grass blade or wildflower, step down to the earth beneath it.
    let mut surface = center;
    for _ in 0..3 {
        if matches!(world.get(surface).mat(), Mat::GrassBlade | Mat::Wildflower) {
            surface.y -= 1;
        } else {
            break;
        }
    }

    let mut tilled = 0u32;
    let mut colors = Vec::new();
    let r2 = (radius as f32 + 0.35).powi(2);
    let tilled_vox = Voxel::from_srgb_f32(Mat::TilledSoil, TILLED_BROWN.0, TILLED_BROWN.1, TILLED_BROWN.2);

    for dz in -radius..=radius {
        for dx in -radius..=radius {
            if (dx * dx + dz * dz) as f32 > r2 {
                continue;
            }
            // Find the exposed top surface voxel near `surface.y` in this column.
            for dy in (-2..=2).rev() {
                let p = IVec3::new(surface.x + dx, surface.y + dy, surface.z + dz);
                if !world.is_loaded(p) {
                    continue;
                }
                let v = world.get(p);
                let m = v.mat();
                if !m.is_solid() {
                    continue;
                }
                // Only affect the exposed top surface (not buried under another solid block).
                if world.get(p + IVec3::Y).mat().is_solid() {
                    break;
                }
                if matches!(
                    m,
                    Mat::GrassTurf | Mat::Soil | Mat::ForestHumus | Mat::LooseDirt | Mat::Clay | Mat::Sand
                ) {
                    if colors.len() < 16 {
                        colors.push(v.linear_rgb());
                    }
                    world.set(p, tilled_vox);
                    tilled += 1;
                    for up in 1..=2 {
                        let above = p + IVec3::new(0, up, 0);
                        if matches!(world.get(above).mat(), Mat::GrassBlade | Mat::Wildflower) {
                            world.set(above, Voxel::AIR);
                        }
                    }
                } else if matches!(m, Mat::TilledSoil | Mat::WetSoil) {
                    // Clear any lingering grass blades or wildflowers above already-tilled earth.
                    for up in 1..=2 {
                        let above = p + IVec3::new(0, up, 0);
                        if matches!(world.get(above).mat(), Mat::GrassBlade | Mat::Wildflower) {
                            world.set(above, Voxel::AIR);
                            tilled += 1;
                        }
                    }
                }
                break;
            }
        }
    }

    (tilled, colors)
}

/// Scoop out earth voxels (`Mat::is_earth`) in a 3D sphere around `center`
/// (for the shovel), clearing stranded surface flora and waking nearby water.
/// Returns `(dug_count, sample_colors)`.
pub fn dig_earth(world: &mut VoxelWorld, center: IVec3, radius: i32) -> (u32, Vec<Vec3>) {
    let mut origin = center;
    for _ in 0..3 {
        if matches!(world.get(origin).mat(), Mat::GrassBlade | Mat::Wildflower) {
            origin.y -= 1;
        } else {
            break;
        }
    }
    let mut dug = 0u32;
    let mut colors = Vec::new();
    let r2 = (radius as f32 + 0.35).powi(2);

    let mut carved = Vec::new();
    for dy in -radius..=radius {
        for dz in -radius..=radius {
            for dx in -radius..=radius {
                let d2 = (dx * dx + dy * dy + dz * dz) as f32;
                if d2 > r2 {
                    continue;
                }
                let p = origin + IVec3::new(dx, dy, dz);
                if !world.is_loaded(p) {
                    continue;
                }
                let v = world.get(p);
                if v.mat().is_earth() {
                    carved.push((p, v));
                }
            }
        }
    }

    for (p, v) in carved {
        dug += 1;
        if colors.len() < 16 {
            colors.push(v.linear_rgb());
        }
        world.set(p, Voxel::AIR);
        for up in 1..=2 {
            let above = p + IVec3::new(0, up, 0);
            if matches!(world.get(above).mat(), Mat::GrassBlade | Mat::Wildflower) {
                world.set(above, Voxel::AIR);
            }
        }
    }

    // Wake surrounding river/pond water so digging through a bank lets water flow in
    for dz in -(radius + 2)..=(radius + 2) {
        for dx in -(radius + 2)..=(radius + 2) {
            let p = origin + IVec3::new(dx, 0, dz);
            if world.get(p).mat() == Mat::Water {
                let (c, l) = split_vox(p);
                if let Some(ch) = world.chunks.get_mut(&c) {
                    ch.wake_local(l.x, l.y, l.z);
                    world.active_sim.insert(c);
                }
            }
        }
    }

    (dug, colors)
}

/// Mine stone, masonry, wood, and other hard voxels in a 3D pocket around
/// `center` (for the pickaxe). Also chips a smaller bite out of earth if aimed
/// at soft ground. Returns `(mined_count, sample_colors, hit_hard)`.
pub fn mine_voxel(world: &mut VoxelWorld, center: IVec3, radius: i32) -> (u32, Vec<Vec3>, bool) {
    let mut mined = 0u32;
    let mut colors = Vec::new();
    let mut hit_hard = false;
    let r2 = (radius as f32 + 0.35).powi(2);

    let mut carved = Vec::new();
    for dy in -radius..=radius {
        for dz in -radius..=radius {
            for dx in -radius..=radius {
                let d2 = (dx * dx + dy * dy + dz * dz) as f32;
                if d2 > r2 {
                    continue;
                }
                let p = center + IVec3::new(dx, dy, dz);
                if !world.is_loaded(p) {
                    continue;
                }
                let v = world.get(p);
                let m = v.mat();
                if m.is_hard() {
                    hit_hard = true;
                    carved.push((p, v));
                } else if m.is_earth() && d2 <= 1.5 {
                    carved.push((p, v));
                }
            }
        }
    }

    for (p, v) in carved {
        mined += 1;
        if colors.len() < 16 {
            colors.push(v.linear_rgb());
        }
        world.set(p, Voxel::AIR);
        for up in 1..=2 {
            let above = p + IVec3::new(0, up, 0);
            if matches!(world.get(above).mat(), Mat::GrassBlade | Mat::Wildflower) {
                world.set(above, Voxel::AIR);
            }
        }
    }

    for dz in -(radius + 2)..=(radius + 2) {
        for dx in -(radius + 2)..=(radius + 2) {
            let p = center + IVec3::new(dx, 0, dz);
            if world.get(p).mat() == Mat::Water {
                let (c, l) = split_vox(p);
                if let Some(ch) = world.chunks.get_mut(&c) {
                    ch.wake_local(l.x, l.y, l.z);
                    world.active_sim.insert(c);
                }
            }
        }
    }

    (mined, colors, hit_hard)
}

/// Carve an organic 3D micro-voxel scoop centered at `center` (radius in voxels).
/// Returns `(dug_count, sample_colors, any_earth)` so `hands.rs` can spawn
/// matching coloured micro-voxel debris and award soil/bulbs.
#[allow(dead_code)]
pub fn carve_scoop(world: &mut VoxelWorld, center: IVec3, radius: i32, turn_floor_to_tilled: bool) -> (u32, Vec<Vec3>, bool) {
    let mut dug = 0u32;
    let mut colors = Vec::new();
    let mut any_earth = false;
    let r2 = (radius as f32 + 0.35).powi(2);

    let mut carved = Vec::new();
    for dy in -radius..=radius {
        for dz in -radius..=radius {
            for dx in -radius..=radius {
                let d2 = (dx * dx + dy * dy + dz * dz) as f32;
                if d2 > r2 {
                    continue;
                }
                let p = center + IVec3::new(dx, dy, dz);
                let v = world.get(p);
                let m = v.mat();
                if !m.is_targetable() {
                    continue;
                }
                // Keep structural stone/wood/piano slightly tougher (smaller inner carve)
                if !m.is_earth() && d2 > (radius as f32 * 0.65).powi(2) {
                    continue;
                }
                if m.is_earth() {
                    any_earth = true;
                }
                carved.push((p, v));
            }
        }
    }

    for (p, v) in carved {
        dug += 1;
        if colors.len() < 16 {
            colors.push(v.linear_rgb());
        }
        world.set(p, Voxel::AIR);
        // Remove floating grass blades / wildflowers left stranded directly above
        for up in 1..=2 {
            let above = p + IVec3::new(0, up, 0);
            if matches!(world.get(above).mat(), Mat::GrassBlade | Mat::Wildflower) {
                world.set(above, Voxel::AIR);
            }
        }
        // Wake water / loose dirt right next to the cavity (so cutting a riverbank lets water rush in!)
        if turn_floor_to_tilled {
            let below = p - IVec3::Y;
            let bm = world.get(below).mat();
            if matches!(bm, Mat::GrassTurf | Mat::Soil | Mat::ForestHumus) {
                let n = (pcg((below.x as u32).wrapping_mul(73856093) ^ (below.z as u32).wrapping_mul(19349663)) >> 8) as f32 / 16777216.0;
                let ridge = if (below.x + below.z).rem_euclid(3) == 0 { 0.88 } else { 1.04 };
                let tilled = Voxel::from_srgb_f32(
                    Mat::TilledSoil,
                    (0.32 + 0.05 * n) * ridge,
                    (0.21 + 0.04 * n) * ridge,
                    (0.12 + 0.03 * n) * ridge,
                );
                world.set(below, tilled);
            }
        }
    }

    // Wake surrounding river water if we carved near the waterline
    for dz in -(radius + 2)..=(radius + 2) {
        for dx in -(radius + 2)..=(radius + 2) {
            let p = center + IVec3::new(dx, 0, dz);
            if world.get(p).mat() == Mat::Water {
                let (c, l) = split_vox(p);
                if let Some(ch) = world.chunks.get_mut(&c) {
                    ch.wake_local(l.x, l.y, l.z);
                    world.active_sim.insert(c);
                }
            }
        }
    }

    (dug, colors, any_earth)
}

/// Drop a small cluster of falling `LooseDirt` voxels centered at `center`.
pub fn drop_dirt(world: &mut VoxelWorld, center: IVec3, radius: i32) -> u32 {
    let mut placed = 0u32;
    let r2 = (radius as f32 + 0.25).powi(2);
    for dy in 0..=radius {
        for dz in -radius..=radius {
            for dx in -radius..=radius {
                if (dx * dx + dy * dy + dz * dz) as f32 > r2 {
                    continue;
                }
                let p = center + IVec3::new(dx, dy, dz);
                if !world.is_loaded(p) {
                    continue;
                }
                let m = world.get(p).mat();
                if matches!(m, Mat::Air | Mat::GrassBlade | Mat::Wildflower | Mat::Water) {
                    let n = (pcg((p.x as u32).wrapping_mul(83492791) ^ (p.y as u32).wrapping_mul(2971215073) ^ (p.z as u32)) >> 8) as f32 / 16777216.0;
                    let dirt = Voxel::from_srgb_f32(Mat::LooseDirt, 0.39 + 0.08 * n, 0.27 + 0.06 * n, 0.15 + 0.04 * n);
                    world.set(p, dirt);
                    placed += 1;
                }
            }
        }
    }
    placed
}

/// Pour a small splash of flowing 3D `Water` voxels centered at `center`.
pub fn pour_water(world: &mut VoxelWorld, center: IVec3, radius: i32) -> u32 {
    let mut placed = 0u32;
    let r2 = (radius as f32 + 0.3).powi(2);
    for dy in 0..=radius {
        for dz in -radius..=radius {
            for dx in -radius..=radius {
                if (dx * dx + dy * dy + dz * dz) as f32 > r2 {
                    continue;
                }
                let p = center + IVec3::new(dx, dy, dz);
                if !world.is_loaded(p) {
                    continue;
                }
                let m = world.get(p).mat();
                if matches!(m, Mat::Air | Mat::GrassBlade | Mat::Wildflower) {
                    let n = (pcg((p.x as u32).wrapping_mul(19349663) ^ (p.z as u32).wrapping_mul(83492791)) >> 8) as f32 / 16777216.0;
                    let w = Voxel::from_srgb_f32(Mat::Water, 0.14 + 0.04 * n, 0.34 + 0.05 * n, 0.44 + 0.06 * n);
                    world.set(p, w);
                    placed += 1;
                }
            }
        }
    }
    placed
}

/// True if `(wx, wz)` lies inside the permanent river source channel below `WATER_Y`.
#[inline]
fn is_river_source(v: IVec3) -> bool {
    let p = vox_center(v);
    p.y <= WATER_Y && p.y >= WATER_Y - 1.0 && terrain::river_dist(p.xz()) < RIVER_HALF - 0.3
}

/// Run one Noita-style cellular automata step across active chunks:
/// 1. `LooseDirt` & `Sand` fall vertically and slide diagonally down slopes (angle of repose).
/// 2. `Water` flows downward, diagonally down, and spreads laterally into dug trenches/hollows.
/// 3. River-channel boundary water refills if it flows out into a hand-dug irrigation ditch.
/// 4. `Water` soaks adjacent dry soil (`Soil`/`TilledSoil`/`LooseDirt`/`GrassTurf`/`ForestHumus`)
///    into dark moist `WetSoil` (and `WetSoil` wicks 1 voxel further into dry `TilledSoil`).
pub fn step_cellular_sim(world: &mut VoxelWorld) {
    if world.active_sim.is_empty() {
        return;
    }
    world.sim_tick = world.sim_tick.wrapping_add(1);
    let tick = world.sim_tick;

    // Sort active chunks bottom-up so falling materials cascade smoothly across vertical chunk seams
    let mut active: Vec<IVec3> = world.active_sim.iter().copied().collect();
    active.sort_by_key(|c| (c.y, c.x, c.z));

    // Cap work per tick so large floods stay silky smooth
    const MAX_CHUNKS_PER_TICK: usize = 28;
    let count = active.len().min(MAX_CHUNKS_PER_TICK);
    let start_offset = if active.len() > MAX_CHUNKS_PER_TICK {
        (tick as usize * 7) % active.len()
    } else {
        0
    };

    let mut processed = Vec::new();
    let mut moves: Vec<(IVec3, IVec3, Voxel, Voxel)> = Vec::new();
    let mut transforms: Vec<(IVec3, Voxel)> = Vec::new();
    let mut claimed: HashSet<IVec3> = HashSet::new();

    const DIAG4: [IVec3; 4] = [IVec3::new(1, -1, 0), IVec3::new(-1, -1, 0), IVec3::new(0, -1, 1), IVec3::new(0, -1, -1)];
    const LAT4: [IVec3; 4] = [IVec3::new(1, 0, 0), IVec3::new(-1, 0, 0), IVec3::new(0, 0, 1), IVec3::new(0, 0, -1)];
    const SOAK6: [IVec3; 6] = [
        IVec3::new(1, 0, 0),
        IVec3::new(-1, 0, 0),
        IVec3::new(0, 0, 1),
        IVec3::new(0, 0, -1),
        IVec3::new(0, -1, 0),
        IVec3::new(0, 1, 0),
    ];

    for idx in 0..count {
        let coord = active[(start_offset + idx) % active.len()];
        let Some(ch) = world.chunks.get(&coord) else {
            processed.push(coord);
            continue;
        };
        processed.push(coord);
        if ch.non_air == 0 || !ch.sim_active || ch.sim_min.x > ch.sim_max.x {
            continue;
        }

        let base = coord * CS_I;
        let flip_x = (tick & 1) == 1;
        let flip_z = ((tick >> 1) & 1) == 1;

        let x0 = ch.sim_min.x as usize;
        let x1 = (ch.sim_max.x as usize).min(CS - 1);
        let y0 = ch.sim_min.y as usize;
        let y1 = (ch.sim_max.y as usize).min(CS - 1);
        let z0 = ch.sim_min.z as usize;
        let z1 = (ch.sim_max.z as usize).min(CS - 1);

        for ly in y0..=y1 {
            for iz in z0..=z1 {
                let lz = if flip_z { z0 + z1 - iz } else { iz };
                for ix in x0..=x1 {
                    let lx = if flip_x { x0 + x1 - ix } else { ix };
                    let v = ch.get(lx, ly, lz);
                    let m = v.mat();
                    if m == Mat::Air {
                        continue;
                    }
                    let p = base + IVec3::new(lx as i32, ly as i32, lz as i32);
                    if claimed.contains(&p) {
                        continue;
                    }

                    // --- 1. Falling granular materials (LooseDirt, Sand) ---
                    if m.is_granular() {
                        let below = p - IVec3::Y;
                        if world.is_loaded(below) && !claimed.contains(&below) {
                            let bv = world.get(below);
                            if matches!(bv.mat(), Mat::Air | Mat::GrassBlade | Mat::Wildflower | Mat::Water) {
                                // Sink through air or water
                                let swap_back = if bv.mat() == Mat::Water { bv } else { Voxel::AIR };
                                moves.push((p, below, v, swap_back));
                                claimed.insert(p);
                                claimed.insert(below);
                                continue;
                            }
                        }
                        // Slide diagonally down slopes (angle of repose)
                        let h = pcg((p.x as u32).wrapping_mul(374761393) ^ (p.z as u32).wrapping_mul(668265263) ^ (tick as u32));
                        let rot = (h as usize) & 3;
                        for k in 0..4 {
                            let d = DIAG4[(rot + k) & 3];
                            let dst = p + d;
                            let side = p + IVec3::new(d.x, 0, d.z);
                            if !world.is_loaded(dst) || claimed.contains(&dst) {
                                continue;
                            }
                            if world.get(side).mat().is_solid() {
                                continue;
                            }
                            let dv = world.get(dst);
                            if matches!(dv.mat(), Mat::Air | Mat::GrassBlade | Mat::Wildflower | Mat::Water) {
                                let swap_back = if dv.mat() == Mat::Water { dv } else { Voxel::AIR };
                                moves.push((p, dst, v, swap_back));
                                claimed.insert(p);
                                claimed.insert(dst);
                                break;
                            }
                        }
                        continue;
                    }

                    // --- 2. Flowing 3D Water & Soil Soaking ---
                    if m == Mat::Water {
                        let h = pcg((p.x as u32).wrapping_mul(73856093) ^ (p.y as u32).wrapping_mul(19349663) ^ (p.z as u32).wrapping_mul(83492791) ^ (tick as u32));

                        // Soak neighboring dry soil into dark WetSoil (gentle rate so moisture visibly creeps!)
                        if (h & 7) == 0 {
                            for off in SOAK6 {
                                let nb = p + off;
                                if !world.is_loaded(nb) || claimed.contains(&nb) {
                                    continue;
                                }
                                let nv = world.get(nb);
                                if nv.mat().is_soakable() {
                                    let dark = nv.with_mat_and_scale(Mat::WetSoil, 0.64);
                                    transforms.push((nb, dark));
                                    claimed.insert(nb);
                                }
                            }
                        }

                        // Fall straight down
                        let below = p - IVec3::Y;
                        if world.is_loaded(below) && !claimed.contains(&below) {
                            let bm = world.get(below).mat();
                            if matches!(bm, Mat::Air | Mat::GrassBlade | Mat::Wildflower) {
                                let leave = if is_river_source(p) { v } else { Voxel::AIR };
                                moves.push((p, below, v, leave));
                                claimed.insert(p);
                                claimed.insert(below);
                                continue;
                            }
                        }

                        // Flow diagonally down
                        let rot = ((h >> 4) as usize) & 3;
                        let mut moved = false;
                        for k in 0..4 {
                            let d = DIAG4[(rot + k) & 3];
                            let dst = p + d;
                            let side = p + IVec3::new(d.x, 0, d.z);
                            if !world.is_loaded(dst) || claimed.contains(&dst) {
                                continue;
                            }
                            if world.get(side).mat().is_solid() {
                                continue;
                            }
                            if matches!(world.get(dst).mat(), Mat::Air | Mat::GrassBlade | Mat::Wildflower) {
                                let leave = if is_river_source(p) { v } else { Voxel::AIR };
                                moves.push((p, dst, v, leave));
                                claimed.insert(p);
                                claimed.insert(dst);
                                moved = true;
                                break;
                            }
                        }
                        if moved {
                            continue;
                        }

                        // Spread laterally into open dug trenches / hollows
                        for k in 0..4 {
                            let d = LAT4[(rot + k) & 3];
                            let dst = p + d;
                            if !world.is_loaded(dst) || claimed.contains(&dst) {
                                continue;
                            }
                            if matches!(world.get(dst).mat(), Mat::Air | Mat::GrassBlade | Mat::Wildflower) {
                                let has_pressure = is_river_source(p)
                                    || world.get(p + IVec3::Y).mat() == Mat::Water
                                    || matches!(world.get(dst - IVec3::Y).mat(), Mat::Air | Mat::GrassBlade | Mat::Wildflower)
                                    || ((h >> 10) & 3) == 0;
                                if has_pressure {
                                    let leave = if is_river_source(p) { v } else { Voxel::AIR };
                                    moves.push((p, dst, v, leave));
                                    claimed.insert(p);
                                    claimed.insert(dst);
                                    break;
                                }
                            }
                        }
                        continue;
                    }

                    // --- 3. Subtle moisture wicking from WetSoil into adjacent TilledSoil ---
                    if m == Mat::WetSoil {
                        let h = pcg((p.x as u32).wrapping_mul(1664525) ^ (p.z as u32).wrapping_mul(1013904223) ^ (tick as u32));
                        if (h & 63) == 0 {
                            let touches_water = LAT4.iter().any(|&o| world.get(p + o).mat() == Mat::Water)
                                || world.get(p + IVec3::Y).mat() == Mat::Water
                                || world.get(p - IVec3::Y).mat() == Mat::Water;
                            if touches_water {
                                let d = LAT4[((h >> 8) as usize) & 3];
                                let nb = p + d;
                                if world.is_loaded(nb) && !claimed.contains(&nb) {
                                    let nv = world.get(nb);
                                    if matches!(nv.mat(), Mat::TilledSoil | Mat::Soil) {
                                        transforms.push((nb, nv.with_mat_and_scale(Mat::WetSoil, 0.68)));
                                        claimed.insert(nb);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Reset dirty boxes for processed chunks BEFORE applying moves, so only
    // regions that actually changed this tick re-wake tightly for the next tick!
    for c in processed {
        if let Some(ch) = world.chunks.get_mut(&c) {
            ch.sim_active = false;
            ch.sim_min = UVec3::splat(CS as u32);
            ch.sim_max = UVec3::ZERO;
        }
        world.active_sim.remove(&c);
    }

    for (src, dst, v_dst, v_src) in moves {
        world.set_sim(src, v_src);
        world.set_sim(dst, v_dst);
    }
    for (pos, vox) in transforms {
        world.set_sim(pos, vox);
    }
}

// ---------------------------------------------------------------------------
// Bevy Systems & Plugin
// ---------------------------------------------------------------------------

fn compute_soft_voxel_uniforms(look: &Look, cozy: bool) -> (Vec4, Vec4, Vec4) {
    let cozy_w = if cozy { 1.0 } else { 0.0 };
    let light_cozy = look.light_dir.normalize_or(Vec3::Y).extend(cozy_w);
    let sun_lin = look.sun_colour.to_linear();
    let sky_lin = look.sky_light.to_linear();
    // `apply_pbr_lighting` outputs post-exposure linear HDR luminance (`1 / (1.2 * 2^ev100)`),
    // so scale wrap & hemisphere fills by the same exposure factor.
    let ev_scale = 1.0 / (1.2 * 2.0_f32.powf(look.ev100));
    let day = 1.0 - look.night * 0.65;
    let wrap_scale = (look.sun_lux / std::f32::consts::PI) * ev_scale * 0.42 * day;
    let warm_fill = Vec4::new(
        sun_lin.red * wrap_scale * 1.05,
        sun_lin.green * wrap_scale * 0.99,
        sun_lin.blue * wrap_scale * 0.90,
        look.night,
    );
    // Gentle warm-lavender / sky hemisphere fill so shaded voxel sides feel airy and cozy.
    let cool_scale = look.sky_brightness * ev_scale * 0.30;
    let cool_fill = Vec4::new(
        sky_lin.red * cool_scale * 1.06,
        sky_lin.green * cool_scale * 1.00,
        sky_lin.blue * cool_scale * 1.08,
        crate::voxel_mesh::small_cubes() as u8 as f32,
    );
    (light_cozy, warm_fill, cool_fill)
}

fn setup_voxel_assets(
    mut commands: Commands,
    mut std_mats: ResMut<Assets<StandardMaterial>>,
    mut soft_mats: ResMut<Assets<SoftVoxelMat>>,
    mut far_mats: ResMut<Assets<FarCutoutMat>>,
    look: Res<Look>,
    cozy: Res<CozyShading>,
) {
    let solid_base = StandardMaterial {
        base_color: Color::WHITE,
        perceptual_roughness: 0.98,
        reflectance: 0.04,
        ..default()
    };
    let water_base = StandardMaterial {
        base_color: Color::WHITE,
        perceptual_roughness: 0.09,
        reflectance: 0.48,
        alpha_mode: AlphaMode::Blend,
        ..default()
    };
    let (light_cozy, warm_fill, cool_fill) = compute_soft_voxel_uniforms(&look, cozy.enabled);
    let soft_ext = SoftVoxelExt { light_cozy, warm_fill, cool_fill };
    let far_solid_ext = FarCutoutExt {
        ring: Vec4::new(0.0, 0.0, 0.0, 1.0),
        light_cozy,
        warm_fill,
        cool_fill,
    };
    let far_water_ext = FarCutoutExt {
        ring: Vec4::new(0.0, 0.0, 0.0, 0.0),
        light_cozy,
        warm_fill,
        cool_fill,
    };
    let forest_base = StandardMaterial {
        base_color: Color::linear_rgb(0.46, 0.66, 0.52),
        perceptual_roughness: 0.98,
        reflectance: 0.04,
        ..default()
    };
    let solid = soft_mats.add(ExtendedMaterial { base: solid_base.clone(), extension: soft_ext.clone() });
    let water = std_mats.add(water_base.clone());
    let far_solid = far_mats.add(ExtendedMaterial { base: solid_base, extension: far_solid_ext.clone() });
    let far_water = far_mats.add(ExtendedMaterial { base: water_base, extension: far_water_ext });
    let forest_solid = soft_mats.add(ExtendedMaterial { base: forest_base.clone(), extension: soft_ext });
    let far_forest_solid = far_mats.add(ExtendedMaterial { base: forest_base, extension: far_solid_ext });
    commands.insert_resource(VoxelMaterials { solid, water, far_solid, far_water, forest_solid, far_forest_solid });
}

fn setup_distant_trees(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mats: Res<VoxelMaterials>,
) {
    let f = crate::farm::farm();
    let archetypes = crate::farm::species_voxel_archetypes();

    // Build shared GPU-instanced crisp archetype meshes in parallel:
    // - 0.25 m near-distant (60..165 m): matches live LOD-1 resolution seamlessly
    // - 0.50 m far-distant (165..420 m): nearly 3x finer than old 1.15 m horizon cubes
    let tree_vox_by_id: HashMap<u32, &crate::trees::VoxelTree> = f.tree_voxels.iter().map(|(id, v)| (*id, v)).collect();
    let hero_items: Vec<&crate::map::Item> = f.items.iter().filter(|it| it.kind.is_tree() && tree_vox_by_id.contains_key(&it.id)).collect();
    let n_arch = archetypes.len();
    let n_hero = hero_items.len();

    let (arch_meshes, hero_meshes): (Vec<(Option<Mesh>, Option<Mesh>)>, Vec<(Option<Mesh>, Option<Mesh>)>) = {
        let n_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(8);
        let total = n_arch + n_hero;
        let slice_len = total.div_ceil(n_threads).max(1);
        let mut results: Vec<Vec<(usize, Option<Mesh>, Option<Mesh>)>> = (0..n_threads).map(|_| Vec::new()).collect();
        let tree_vox_ref = &tree_vox_by_id;
        let hero_ref = &hero_items;
        std::thread::scope(|s| {
            for (ti, out) in results.iter_mut().enumerate() {
                let lo = ti * slice_len;
                if lo >= total {
                    continue;
                }
                let hi = (lo + slice_len).min(total);
                s.spawn(move || {
                    out.reserve(hi - lo);
                    for idx in lo..hi {
                        let vt = if idx < n_arch {
                            &archetypes[idx]
                        } else {
                            tree_vox_ref[&hero_ref[idx - n_arch].id]
                        };
                        out.push((idx, build_instanced_tree_mesh(vt, 0.25), build_instanced_tree_mesh(vt, 0.50)));
                    }
                });
            }
        });
        let mut am: Vec<(Option<Mesh>, Option<Mesh>)> = (0..n_arch).map(|_| (None, None)).collect();
        let mut hm: Vec<(Option<Mesh>, Option<Mesh>)> = (0..n_hero).map(|_| (None, None)).collect();
        for (idx, nm, fm) in results.into_iter().flatten() {
            if idx < n_arch {
                am[idx] = (nm, fm);
            } else {
                hm[idx - n_arch] = (nm, fm);
            }
        }
        (am, hm)
    };

    let near_handles: Vec<Option<Handle<Mesh>>> = arch_meshes.iter().map(|(nm, _)| nm.as_ref().map(|m| meshes.add(m.clone()))).collect();
    let far_handles: Vec<Option<Handle<Mesh>>> = arch_meshes.into_iter().map(|(_, fm)| fm.map(|m| meshes.add(m))).collect();

    // 1. Hero map-placed trees (`f.tree_voxels`, already in world-space voxel coords)
    let mut spawned = 0usize;
    for (it, (near_m, far_m)) in hero_items.into_iter().zip(hero_meshes.into_iter()) {
        let Some(near_m) = near_m else { continue };
        let near_h = meshes.add(near_m);
        let far_h = far_m.map(|m| meshes.add(m)).unwrap_or_else(|| near_h.clone());
        let is_forest = crate::forest::depth(it.at) > 0.35;
        let mat = if is_forest { mats.forest_solid.clone() } else { mats.solid.clone() };
        commands.spawn((
            DistantTreeProxy {
                at: it.at,
                near_mesh: near_h.clone(),
                far_mesh: far_h,
                is_forest,
                tier: 0,
                uses_cutout: false,
            },
            Mesh3d(near_h),
            MeshMaterial3d(mat),
            Transform::IDENTITY,
            Visibility::Hidden,
            NotShadowCaster,
        ));
        spawned += 1;
    }

    // 2. Procedural valley & forest trees (sharing the 40 GPU-instanced archetype handles)
    for it in &f.forest {
        let crate::map::Kind::Tree(tk) = it.kind else { continue };
        let arch_idx = crate::farm::archetype_index(tk, it.seed);
        let Some(near_h) = near_handles.get(arch_idx).and_then(|h| h.clone()) else { continue };
        let far_h = far_handles.get(arch_idx).and_then(|h| h.clone()).unwrap_or_else(|| near_h.clone());
        let gy = crate::terrain::height(it.at);
        let tf = Transform::from_translation(Vec3::new(it.at.x, gy, it.at.y))
            .with_rotation(Quat::from_rotation_y(it.turn))
            .with_scale(Vec3::splat(it.size));
        let is_forest = crate::forest::depth(it.at) > 0.35;
        let mat = if is_forest { mats.forest_solid.clone() } else { mats.solid.clone() };
        commands.spawn((
            DistantTreeProxy {
                at: it.at,
                near_mesh: near_h.clone(),
                far_mesh: far_h,
                is_forest,
                tier: 0,
                uses_cutout: false,
            },
            Mesh3d(near_h),
            MeshMaterial3d(mat),
            tf,
            Visibility::Hidden,
            NotShadowCaster,
        ));
        spawned += 1;
    }
    info!("voxel: spawned {spawned} GPU-instanced distant tree proxies ({} shared archetypes)", archetypes.len());
}

fn sync_distant_trees(
    mut commands: Commands,
    world: Res<VoxelWorld>,
    live_ring: Res<LiveRing>,
    atmo: Res<crate::light::AtmosphereSettings>,
    mut sync: ResMut<DistantTreesSync>,
    mats: Option<Res<VoxelMaterials>>,
    mut trees: Query<(Entity, &mut DistantTreeProxy, &mut Mesh3d, &mut Visibility)>,
) {
    let Some(mats) = mats else { return };
    if world.stream_center.is_none() {
        return;
    }
    let ring = *live_ring;
    let far_m = atmo.far_radius_m();
    let unchanged = sync
        .last_ring
        .is_some_and(|l| l.center == ring.center && (l.radius - ring.radius).abs() < 1.0);
    if unchanged && (sync.last_far_m - far_m).abs() < 0.5 {
        return;
    }
    sync.last_ring = Some(ring);
    sync.last_far_m = far_m;

    // Hide proxies only where live chunks are actually meshed (the live ring).
    let skip_radius = ring.radius;
    let skip_center = ring.center;
    let hide_inner_r2 = (skip_radius - 6.0).max(0.0).powi(2);
    let seam_outer_r2 = (skip_radius + 14.0).powi(2);
    let near_tier_r2 = 165.0_f32 * 165.0_f32;
    let max_r2 = far_m * far_m;

    for (e, mut proxy, mut mesh3d, mut vis) in &mut trees {
        let d2 = proxy.at.distance_squared(skip_center);
        let want_tier = if d2 < hide_inner_r2 || d2 > max_r2 {
            0
        } else if d2 < near_tier_r2 {
            1
        } else {
            2
        };

        if want_tier != proxy.tier {
            proxy.tier = want_tier;
            match want_tier {
                0 => *vis = Visibility::Hidden,
                1 => {
                    *vis = Visibility::Inherited;
                    mesh3d.0 = proxy.near_mesh.clone();
                }
                _ => {
                    *vis = Visibility::Inherited;
                    mesh3d.0 = proxy.far_mesh.clone();
                }
            }
        }

        if want_tier != 0 {
            let want_cutout = d2 < seam_outer_r2;
            if want_cutout != proxy.uses_cutout {
                proxy.uses_cutout = want_cutout;
                let mut ec = commands.entity(e);
                if want_cutout {
                    let m = if proxy.is_forest { mats.far_forest_solid.clone() } else { mats.far_solid.clone() };
                    ec.remove::<MeshMaterial3d<SoftVoxelMat>>().insert(MeshMaterial3d(m));
                } else {
                    let m = if proxy.is_forest { mats.forest_solid.clone() } else { mats.solid.clone() };
                    ec.remove::<MeshMaterial3d<FarCutoutMat>>().insert(MeshMaterial3d(m));
                }
            }
        }
    }
}

fn sync_soft_voxel_lighting(
    look: Res<Look>,
    cozy: Res<CozyShading>,
    mats: Option<Res<VoxelMaterials>>,
    mut soft_mats: ResMut<Assets<SoftVoxelMat>>,
    mut far_mats: ResMut<Assets<FarCutoutMat>>,
) {
    let Some(mats) = mats else { return };
    if !look.is_changed() && !cozy.is_changed() {
        return;
    }
    let (light_cozy, warm_fill, cool_fill) = compute_soft_voxel_uniforms(&look, cozy.enabled);
    if let Some(mut m) = soft_mats.get_mut(&mats.solid) {
        m.extension.light_cozy = light_cozy;
        m.extension.warm_fill = warm_fill;
        m.extension.cool_fill = cool_fill;
    }
    if let Some(mut m) = soft_mats.get_mut(&mats.forest_solid) {
        m.extension.light_cozy = light_cozy;
        m.extension.warm_fill = warm_fill;
        m.extension.cool_fill = cool_fill;
    }
    if let Some(mut m) = far_mats.get_mut(&mats.far_solid) {
        m.extension.light_cozy = light_cozy;
        m.extension.warm_fill = warm_fill;
        m.extension.cool_fill = cool_fill;
    }
    if let Some(mut m) = far_mats.get_mut(&mats.far_forest_solid) {
        m.extension.light_cozy = light_cozy;
        m.extension.warm_fill = warm_fill;
        m.extension.cool_fill = cool_fill;
    }
}

/// Generate a chunk and flag whether it holds tree canopy (see `Chunk::canopy`).
fn generate_marked(c: IVec3, stamps: &WorldStamps, local_ov: &[(IVec3, Voxel)]) -> crate::voxel::Chunk {
    let mut ch = generate_chunk_local(c, stamps, local_ov);
    ch.canopy = ch.non_air > 0 && ch.data.iter().any(|v| v.mat() == Mat::Leaf);
    ch.turf = ch.non_air > 0 && ch.data.iter().any(|v| matches!(v.mat(), Mat::GrassBlade | Mat::Wildflower));
    ch
}

/// Can anything grow in this chunk? The valley floor's chunks always (you plant there),
/// others (hillsides) if something did when they were made. Not tree crowns.
#[inline]
fn grows(cy: i32, turf: bool) -> bool {
    turf || (-1..=1).contains(&cy)
}

fn canopy_more() -> i32 {
    static MORE: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
    *MORE.get_or_init(|| std::env::var("VILLAGE_CANOPY").ok().and_then(|v| v.parse().ok()).unwrap_or(4))
}

#[inline]
fn full_detail_radius(canopy: bool) -> i32 {
    static MORE: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
    let more = *MORE.get_or_init(|| std::env::var("VILLAGE_MORE").ok().and_then(|v| v.parse().ok()).unwrap_or(3));
    if canopy { CANOPY_FULL_DETAIL_RADIUS_CHUNKS + canopy_more() } else { FULL_DETAIL_RADIUS_CHUNKS + more }
}

#[inline]
fn mesh_lod_for(d2: i32, canopy: bool) -> u8 {
    let rf = full_detail_radius(canopy);
    if d2 <= rf * rf + rf { 0 } else { 1 }
}

/// Mesh LOD with 1-chunk hysteresis so stepping across a single boundary never thrashes a whole ring.
#[inline]
fn mesh_lod_with_hyst(d2: i32, current: u8, canopy: bool) -> u8 {
    let rf = full_detail_radius(canopy);
    let r_in = rf * rf + rf;
    let r_out = (rf + 1) * (rf + 1) + (rf + 1);
    if current == 0 {
        if d2 > r_out { 1 } else { 0 }
    } else if d2 <= r_in {
        0
    } else {
        1
    }
}

#[inline]
fn grass_lod_for(d2: i32, grows: bool) -> u8 {
    if !grows {
        return 0;
    }
    let r_full = GRASS_FULL_RADIUS_CHUNKS * GRASS_FULL_RADIUS_CHUNKS + GRASS_FULL_RADIUS_CHUNKS;
    let r_mid = GRASS_MID_RADIUS_CHUNKS * GRASS_MID_RADIUS_CHUNKS + GRASS_MID_RADIUS_CHUNKS;
    let r_outer = GRASS_OUTER_RADIUS_CHUNKS * GRASS_OUTER_RADIUS_CHUNKS + GRASS_OUTER_RADIUS_CHUNKS;
    if d2 <= r_full {
        3
    } else if d2 <= r_mid {
        2
    } else if d2 <= r_outer {
        1
    } else {
        0
    }
}

/// Grass LOD with 1-chunk hysteresis band to prevent ring-edge remesh thrashing while walking.
#[inline]
fn grass_lod_with_hyst(d2: i32, grows: bool, current: u8) -> u8 {
    if !grows {
        return 0;
    }
    let want = grass_lod_for(d2, grows);
    if want == current {
        return current;
    }
    // Only downgrade after passing a 1-chunk hysteresis margin beyond the boundary
    if want < current {
        let boundary = match current {
            3 => GRASS_FULL_RADIUS_CHUNKS + 1,
            2 => GRASS_MID_RADIUS_CHUNKS + 1,
            _ => GRASS_OUTER_RADIUS_CHUNKS + 1,
        };
        if d2 <= boundary * boundary + boundary {
            return current;
        }
    }
    want
}

fn apply_chunk_meshes(
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    mats: &VoxelMaterials,
    world: &mut VoxelWorld,
    c: IVec3,
    grass_lod: u8,
    mesh_lod: u8,
    missing: u32,
    cm: ChunkMeshes,
) {
    // A neighbour that was missing when this mesh was captured may have arrived since.
    if missing != 0 && missing & !world_missing_mask(world, c) != 0 {
        world.dirty_meshes.insert(c);
    }
    let Some(ch) = world.chunks.get_mut(&c) else { return };
    let cast_shadow = cm.casts_shadow;
    ch.meshed = true;
    ch.mesh_missing_nb = missing;
    ch.dirty_mesh = false;
    ch.urgent_mesh = false;
    ch.grass_lod = grass_lod;
    ch.mesh_lod = mesh_lod;
    ch.casts_shadow = cast_shadow;
    ch.has_shadow_geo = cm.has_shadow_geo;
    ch.solid_tris = cm.solid.as_ref().and_then(|m| m.indices()).map(|i| (i.len() / 3) as u32).unwrap_or(0);
    ch.grass_tris = cm.grass.as_ref().and_then(|m| m.indices()).map(|i| (i.len() / 3) as u32).unwrap_or(0);
    ch.water_tris = cm.water.as_ref().and_then(|m| m.indices()).map(|i| (i.len() / 3) as u32).unwrap_or(0);
    let xf = Transform::from_translation(c.as_vec3() * CHUNK_M);
    let gxf = GlobalTransform::from(xf);
    let chunk_aabb = bevy::camera::primitives::Aabb::from_min_max(Vec3::ZERO, Vec3::splat(CHUNK_M));

    match (cm.solid, ch.solid_entity) {
        (Some(m), Some(e)) => {
            let mut ec = commands.entity(e);
            ec.insert((Mesh3d(meshes.add(m)), chunk_aabb));
            if cast_shadow {
                ec.remove::<NotShadowCaster>();
            } else {
                ec.insert(NotShadowCaster);
            }
        }
        (Some(m), None) => {
            let mut ec = commands.spawn((Mesh3d(meshes.add(m)), MeshMaterial3d(mats.solid.clone()), xf, gxf, chunk_aabb));
            if !cast_shadow {
                ec.insert(NotShadowCaster);
            }
            ch.solid_entity = Some(ec.id());
        }
        (None, Some(e)) => {
            commands.entity(e).despawn();
            ch.solid_entity = None;
        }
        (None, None) => {}
    }

    match (cm.grass, ch.grass_entity) {
        (Some(m), Some(e)) => {
            commands.entity(e).insert((Mesh3d(meshes.add(m)), chunk_aabb));
        }
        (Some(m), None) => {
            let e = commands
                .spawn((Mesh3d(meshes.add(m)), MeshMaterial3d(mats.solid.clone()), xf, gxf, chunk_aabb, NotShadowCaster))
                .id();
            ch.grass_entity = Some(e);
        }
        (None, Some(e)) => {
            commands.entity(e).despawn();
            ch.grass_entity = None;
        }
        (None, None) => {}
    }

    match (cm.water, ch.water_entity) {
        (Some(m), Some(e)) => {
            commands.entity(e).insert((Mesh3d(meshes.add(m)), chunk_aabb));
        }
        (Some(m), None) => {
            let e = commands
                .spawn((Mesh3d(meshes.add(m)), MeshMaterial3d(mats.water.clone()), xf, gxf, chunk_aabb, NotShadowCaster))
                .id();
            ch.water_entity = Some(e);
        }
        (None, Some(e)) => {
            commands.entity(e).despawn();
            ch.water_entity = None;
        }
        (None, None) => {}
    }
}

#[inline]
fn far_chunk_intersects_ring(fc: IVec2, skip_center: Vec2, skip_radius: f32) -> bool {
    let lo = fc.as_vec2() * FAR_CHUNK;
    let hi = lo + FAR_CHUNK;
    skip_center.clamp(lo, hi).distance(skip_center) < skip_radius + 4.0
}

fn apply_far_meshes(
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    mats: &VoxelMaterials,
    far: &mut FarHorizon,
    fc: IVec2,
    step: f32,
    uses_cutout: bool,
    dm: DistantChunkMeshes,
) {
    let solid = dm.solid.map(|m| {
        let tris = m.indices().map(|i| (i.len() / 3) as u32).unwrap_or(0);
        (meshes.add(m), dm.solid_aabb, tris)
    });
    let water = dm.water.map(|m| {
        let tris = m.indices().map(|i| (i.len() / 3) as u32).unwrap_or(0);
        (meshes.add(m), dm.water_aabb, tris)
    });
    let cached = CachedFarMeshes { solid, water, last_used: 0 };
    far.put_cached(fc, step, cached.clone());
    apply_far_cached_meshes(commands, mats, far, fc, step, uses_cutout, cached);
}

fn apply_far_cached_meshes(
    commands: &mut Commands,
    mats: &VoxelMaterials,
    far: &mut FarHorizon,
    fc: IVec2,
    step: f32,
    uses_cutout: bool,
    cached: CachedFarMeshes,
) {
    if cached.solid.is_none() && cached.water.is_none() {
        if let Some(old) = far.chunks.remove(&fc) {
            if let Some(e) = old.solid_entity {
                commands.entity(e).despawn();
            }
            if let Some(e) = old.water_entity {
                commands.entity(e).despawn();
            }
        }
        return;
    }

    let entry = far.chunks.entry(fc).or_insert(FarChunkEntry {
        solid_entity: None,
        water_entity: None,
        solid_tris: 0,
        water_tris: 0,
        step,
        uses_cutout,
        casts_shadow: false,
    });
    entry.solid_tris = cached.solid.as_ref().map(|(_, _, t)| *t).unwrap_or(0);
    entry.water_tris = cached.water.as_ref().map(|(_, _, t)| *t).unwrap_or(0);
    entry.step = step;
    entry.casts_shadow = false;
    let mat_changed = entry.uses_cutout != uses_cutout;
    entry.uses_cutout = uses_cutout;

    match (cached.solid, entry.solid_entity) {
        (Some((handle, aabb_opt, _)), Some(e)) => {
            let mut ec = commands.entity(e);
            ec.insert((Mesh3d(handle), NotShadowCaster));
            if mat_changed {
                if uses_cutout {
                    ec.remove::<MeshMaterial3d<SoftVoxelMat>>()
                        .insert(MeshMaterial3d(mats.far_solid.clone()));
                } else {
                    ec.remove::<MeshMaterial3d<FarCutoutMat>>()
                        .insert(MeshMaterial3d(mats.solid.clone()));
                }
            }
            if let Some(aabb) = aabb_opt {
                ec.insert(aabb);
            } else {
                ec.remove::<bevy::camera::primitives::Aabb>();
            }
        }
        (Some((handle, aabb_opt, _)), None) => {
            let mut ec = commands.spawn((
                Mesh3d(handle),
                Transform::default(),
                GlobalTransform::IDENTITY,
                NotShadowCaster,
            ));
            if uses_cutout {
                ec.insert(MeshMaterial3d(mats.far_solid.clone()));
            } else {
                ec.insert(MeshMaterial3d(mats.solid.clone()));
            }
            if let Some(aabb) = aabb_opt {
                ec.insert(aabb);
            }
            entry.solid_entity = Some(ec.id());
        }
        (None, Some(e)) => {
            commands.entity(e).despawn();
            entry.solid_entity = None;
        }
        (None, None) => {}
    }

    match (cached.water, entry.water_entity) {
        (Some((handle, aabb_opt, _)), Some(e)) => {
            let mut ec = commands.entity(e);
            ec.insert(Mesh3d(handle));
            if mat_changed {
                if uses_cutout {
                    ec.remove::<MeshMaterial3d<StandardMaterial>>()
                        .insert(MeshMaterial3d(mats.far_water.clone()));
                } else {
                    ec.remove::<MeshMaterial3d<FarCutoutMat>>()
                        .insert(MeshMaterial3d(mats.water.clone()));
                }
            }
            if let Some(aabb) = aabb_opt {
                ec.insert(aabb);
            } else {
                ec.remove::<bevy::camera::primitives::Aabb>();
            }
        }
        (Some((handle, aabb_opt, _)), None) => {
            let mut ec = commands.spawn((
                Mesh3d(handle),
                Transform::default(),
                GlobalTransform::IDENTITY,
                NotShadowCaster,
            ));
            if uses_cutout {
                ec.insert(MeshMaterial3d(mats.far_water.clone()));
            } else {
                ec.insert(MeshMaterial3d(mats.water.clone()));
            }
            if let Some(aabb) = aabb_opt {
                ec.insert(aabb);
            }
            entry.water_entity = Some(ec.id());
        }
        (None, Some(e)) => {
            commands.entity(e).despawn();
            entry.water_entity = None;
        }
        (None, None) => {}
    }
}

#[inline]
fn far_step_with_hyst(dist: f32, cur_step: Option<f32>) -> f32 {
    match cur_step {
        Some(s) if s <= 1.25 => {
            if dist > 80.0 { 2.0 } else { 1.0 }
        }
        Some(s) if s <= 2.5 => {
            if dist < 52.0 {
                1.0
            } else if dist > 206.0 {
                4.0
            } else {
                2.0
            }
        }
        Some(_) => {
            if dist < 174.0 { 2.0 } else { 4.0 }
        }
        None => {
            if dist < 64.0 {
                1.0
            } else if dist < 190.0 {
                2.0
            } else {
                4.0
            }
        }
    }
}

/// Stream live `32 × 32 × 32` micro-voxel chunks around the `Streamer`
/// (player/camera) and keep the distant stepped-voxel horizon synced outside.
///
/// During interactive play, chunk generation, chunk meshing, and `FarHorizon`
/// rebuilds all run asynchronously on `AsyncComputeTaskPool` with per-frame
/// GPU upload budgets so walking & flying stay stutter-free!
#[allow(clippy::too_many_arguments)]
fn stream_voxels(
    mut commands: Commands,
    mut world: ResMut<VoxelWorld>,
    stamps: Res<WorldStamps>,
    atmo: Res<crate::light::AtmosphereSettings>,
    mut last_settings: Local<(i32, f32)>,
    mut flush: ResMut<FlushVoxels>,
    mut far: ResMut<FarHorizon>,
    mut tasks: ResMut<AsyncStreamTasks>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut far_mats: ResMut<Assets<FarCutoutMat>>,
    mats: Option<Res<VoxelMaterials>>,
    mut live_ring: ResMut<LiveRing>,
    streamer: Single<&Transform, With<terrain::Streamer>>,
) {
    let Some(mats) = mats else { return };
    let r = atmo.stream_radius_chunks();
    let far_radius_m = atmo.far_radius_m();
    let settings_changed = last_settings.0 != r || (last_settings.1 - far_radius_m).abs() > 0.5;
    if settings_changed {
        *last_settings = (r, far_radius_m);
    }

    let p = streamer.translation.xz();
    let center_col = (p / CHUNK_M).floor().as_ivec2();
    let center_changed = world.stream_center != Some(center_col) || settings_changed;
    let do_flush = flush.flush_all || world.stream_center.is_none();

    let skip_radius = (r as f32 - 0.1) * CHUNK_M;
    let skip_center = (center_col.as_vec2() + 0.5) * CHUNK_M;

    // Fast path: when stationary and all streaming/meshing/async work is caught up, do zero work!
    let ring_open = live_ring.center == skip_center && live_ring.radius >= skip_radius - 0.01;
    if !center_changed && !do_flush && ring_open && world.pending_gen.is_empty() && world.dirty_meshes.is_empty() && tasks.is_idle() {
        return;
    }

    let t_start = std::time::Instant::now();
    let do_profile = std::env::var("VILLAGE_PROFILE").is_ok();
    let shadow_r = SHADOW_RADIUS_CHUNKS.min(r);
    let shadow_r2 = shadow_r * shadow_r + shadow_r;
    let shadow_r2_out = (shadow_r + 1) * (shadow_r + 1) + (shadow_r + 1);
    let near_shadow_r = NEAR_SHADOW_RADIUS_CHUNKS.min(r);
    let near_shadow_r2 = near_shadow_r * near_shadow_r + near_shadow_r;
    let near_shadow_r2_out = (near_shadow_r + 1) * (near_shadow_r + 1) + (near_shadow_r + 1);

    // The GPU cutout ring itself is set at the end of this system (see `LiveRing`).
    if center_changed || do_flush {
        // Only the ~9 FarHorizon chunks intersecting the 60 m live ring need the GPU discard shader;
        // the other ~165 outer chunks use SoftVoxelMat (no discard) for full TBDR Early-Z / HSR!
        for (&fc, entry) in &mut far.chunks {
            let want_cutout = far_chunk_intersects_ring(fc, skip_center, skip_radius);
            if entry.uses_cutout != want_cutout {
                entry.uses_cutout = want_cutout;
                if let Some(e) = entry.solid_entity {
                    let mut ec = commands.entity(e);
                    if want_cutout {
                        ec.remove::<MeshMaterial3d<SoftVoxelMat>>()
                            .insert(MeshMaterial3d(mats.far_solid.clone()));
                    } else {
                        ec.remove::<MeshMaterial3d<FarCutoutMat>>()
                            .insert(MeshMaterial3d(mats.solid.clone()));
                    }
                }
                if let Some(e) = entry.water_entity {
                    let mut ec = commands.entity(e);
                    if want_cutout {
                        ec.remove::<MeshMaterial3d<StandardMaterial>>()
                            .insert(MeshMaterial3d(mats.far_water.clone()));
                    } else {
                        ec.remove::<MeshMaterial3d<FarCutoutMat>>()
                            .insert(MeshMaterial3d(mats.water.clone()));
                    }
                }
            }
        }
    }

    if do_flush {
        tasks.clear();
    }

    if center_changed || do_flush {
        let mut wanted_cols: Vec<(i32, IVec2)> = Vec::with_capacity(((2 * r + 1) * (2 * r + 1)) as usize);
        for dz in -r..=r {
            for dx in -r..=r {
                let d2 = dx * dx + dz * dz;
                if d2 <= r * r + r {
                    wanted_cols.push((d2, center_col + IVec2::new(dx, dz)));
                }
            }
        }
        wanted_cols.sort_by_key(|(d2, _)| *d2);

        let mut keep_chunks: HashSet<IVec3> = HashSet::new();
        let mut missing: std::collections::VecDeque<IVec3> = std::collections::VecDeque::new();
        for &(_, col) in &wanted_cols {
            let (y0, y1) = *world.col_ranges.entry(col).or_insert_with(|| stamps.column_y_range(col.x, col.y));
            for cy in y0..=y1 {
                let c = IVec3::new(col.x, cy, col.y);
                keep_chunks.insert(c);
                if !world.chunks.contains_key(&c) && !tasks.gen_tasks.contains_key(&c) {
                    if let Some(ch) = world.chunk_cache.take(c) {
                        let has_content = ch.non_air > 0;
                        world.chunks.insert(c, ch);
                        if has_content {
                            world.dirty_meshes.insert(c);
                        }
                        on_chunk_arrived(&mut world, c);
                    } else {
                        missing.push_back(c);
                    }
                }
            }
        }
        world.pending_gen = missing;

        // Unload distant chunks beyond a hysteresis margin, and update mesh/grass/shadow LOD bands
        let drop_r2 = (r + 3) * (r + 3);
        let mut to_remove = Vec::new();
        let mut lod_toggles = Vec::new();
        let mut shadow_only_toggles: Vec<(IVec3, bool)> = Vec::new();
        for (&c, ch) in &world.chunks {
            let d2 = (c.x - center_col.x).pow(2) + (c.z - center_col.y).pow(2);
            if d2 > drop_r2 && !keep_chunks.contains(&c) {
                to_remove.push(c);
                continue;
            }
            if ch.non_air == 0 {
                continue;
            }
            let (want_grass, want_mesh_lod) = if do_flush {
                (grass_lod_for(d2, grows(c.y, ch.turf)), mesh_lod_for(d2, ch.canopy))
            } else {
                (grass_lod_with_hyst(d2, grows(c.y, ch.turf), ch.grass_lod), mesh_lod_with_hyst(d2, ch.mesh_lod, ch.canopy))
            };
            let s_r2 = if !do_flush && ch.casts_shadow { shadow_r2_out } else { shadow_r2 };
            let ns_r2 = if !do_flush && ch.casts_shadow { near_shadow_r2_out } else { near_shadow_r2 };
            let want_shadow = d2 <= s_r2 && c.y >= 0 && (d2 <= ns_r2 || ch.has_shadow_geo);
            if want_grass != ch.grass_lod || want_mesh_lod != ch.mesh_lod {
                lod_toggles.push(c);
            } else if want_shadow != ch.casts_shadow {
                // Fast-path: if no separate grass mesh split is needed, toggle NotShadowCaster in-place with zero re-meshing!
                if ch.grass_tris == 0 && ch.solid_entity.is_some() {
                    shadow_only_toggles.push((c, want_shadow));
                } else {
                    lod_toggles.push(c);
                }
            }
        }
        for (c, want_shadow) in shadow_only_toggles {
            if let Some(ch) = world.chunks.get_mut(&c) {
                ch.casts_shadow = want_shadow;
                if let Some(e) = ch.solid_entity {
                    if want_shadow {
                        commands.entity(e).remove::<NotShadowCaster>();
                    } else {
                        commands.entity(e).insert(NotShadowCaster);
                    }
                }
            }
        }
        let remove_limit = if do_flush { usize::MAX } else { MAX_DESPAWN_PER_FRAME };
        for c in to_remove.into_iter().take(remove_limit) {
            if let Some(mut ch) = world.chunks.remove(&c) {
                if let Some(e) = ch.solid_entity.take() {
                    commands.entity(e).despawn();
                }
                if let Some(e) = ch.grass_entity.take() {
                    commands.entity(e).despawn();
                }
                if let Some(e) = ch.water_entity.take() {
                    commands.entity(e).despawn();
                }
                world.chunk_cache.put(c, ch);
            }
            world.dirty_meshes.remove(&c);
            world.active_sim.remove(&c);
            tasks.gen_tasks.remove(&c);
            tasks.mesh_tasks.remove(&c);
            tasks.mesh_ready.remove(&c);
        }
        // Cancel any in-flight generation tasks that fell out of keep_chunks
        tasks.gen_tasks.retain(|c, _| keep_chunks.contains(c));
        let awaiting: HashSet<IVec3> = world.pending_gen.iter().copied().chain(tasks.gen_tasks.keys().copied()).collect();
        tasks.awaiting = awaiting;
        for c in lod_toggles {
            world.dirty_meshes.insert(c);
        }
    }

    if do_flush {
        // --- Synchronous parallel flush (initial load & VILLAGE_SHOTS / VILLAGE_BENCH) ---
        if !world.pending_gen.is_empty() {
            let pending: Vec<IVec3> = world.pending_gen.drain(..).collect();
            let to_gen: Vec<(IVec3, Vec<(IVec3, Voxel)>)> = pending
                .into_iter()
                .map(|c| {
                    let ov = world.local_overrides_for(c);
                    (c, ov)
                })
                .collect();
            let n_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(8);
            let slice_len = to_gen.len().div_ceil(n_threads);
            let stamps_ref = &*stamps;
            let mut results: Vec<Vec<(IVec3, crate::voxel::Chunk)>> = (0..n_threads).map(|_| Vec::new()).collect();
            std::thread::scope(|s| {
                for (ti, out) in results.iter_mut().enumerate() {
                    let lo = ti * slice_len;
                    if lo >= to_gen.len() {
                        continue;
                    }
                    let hi = (lo + slice_len).min(to_gen.len());
                    let batch = &to_gen[lo..hi];
                    s.spawn(move || {
                        out.reserve(batch.len());
                        for (c, local_ov) in batch {
                            out.push((*c, generate_marked(*c, stamps_ref, local_ov)));
                        }
                    });
                }
            });
            for (c, ch) in results.into_iter().flatten() {
                let has_content = ch.non_air > 0;
                world.chunks.insert(c, ch);
                if has_content {
                    world.dirty_meshes.insert(c);
                    for off in [IVec3::X, IVec3::NEG_X, IVec3::Y, IVec3::NEG_Y, IVec3::Z, IVec3::NEG_Z] {
                        let nc = c + off;
                        if world.chunks.contains_key(&nc) {
                            world.dirty_meshes.insert(nc);
                        }
                    }
                }
            }
        }

        if !world.dirty_meshes.is_empty() {
            let mut dirty: Vec<IVec3> = world.dirty_meshes.drain().collect();
            dirty.sort_by_key(|c| (c.x - center_col.x).pow(2) + (c.z - center_col.y).pow(2));
            let n_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(8);
            let slice_len = dirty.len().div_ceil(n_threads);
            let world_ref = &*world;
            let mut results: Vec<Vec<(IVec3, u8, u8, ChunkMeshes)>> = (0..n_threads).map(|_| Vec::new()).collect();
            std::thread::scope(|s| {
                for (ti, out) in results.iter_mut().enumerate() {
                    let lo = ti * slice_len;
                    if lo >= dirty.len() {
                        continue;
                    }
                    let hi = (lo + slice_len).min(dirty.len());
                    let slice = &dirty[lo..hi];
                    s.spawn(move || {
                        out.reserve(slice.len());
                        for &c in slice {
                            let d2 = (c.x - center_col.x).pow(2) + (c.z - center_col.y).pow(2);
                            let grass_lod = grass_lod_for(d2, grows(c.y, world_ref.chunks.get(&c).is_some_and(|ch| ch.turf)));
                            let mesh_lod = mesh_lod_for(d2, world_ref.chunks.get(&c).is_some_and(|ch| ch.canopy));
                            let allow_shadow = d2 <= shadow_r2 && c.y >= 0;
                            let always_shadow = d2 <= near_shadow_r2 && c.y >= 0;
                            out.push((
                                c,
                                grass_lod,
                                mesh_lod,
                                mesh_chunk_lod(world_ref, c, grass_lod, mesh_lod, allow_shadow, always_shadow),
                            ));
                        }
                    });
                }
            });
            for (c, grass_lod, mesh_lod, cm) in results.into_iter().flatten() {
                let missing = world_missing_mask(&world, c);
                apply_chunk_meshes(&mut commands, &mut meshes, &mats, &mut world, c, grass_lod, mesh_lod, missing, cm);
            }
        }

        // Parallel FarHorizon flush (static chunks; GPU shader clips the live ring!)
        far.last_skip = Some((skip_center, Vec2::splat(skip_radius)));
        let here = (p / FAR_CHUNK).floor().as_ivec2();
        let reach = (far_radius_m / FAR_CHUNK).ceil() as i32;
        let mut keep_far: HashSet<IVec2> = HashSet::new();
        let mut far_jobs: Vec<(IVec2, f32)> = Vec::new();
        for j in -reach..=reach {
            for i in -reach..=reach {
                let fc = here + IVec2::new(i, j);
                let lo = fc.as_vec2() * FAR_CHUNK;
                let hi = lo + FAR_CHUNK;
                let dist = p.clamp(lo, hi).distance(p);
                if dist > far_radius_m {
                    continue;
                }
                keep_far.insert(fc);
                let step = far_step_with_hyst(dist, None);
                let needs_build = match far.chunks.get(&fc) {
                    None => true,
                    Some(entry) => (entry.step - step).abs() > 0.1,
                };
                if needs_build {
                    if let Some(cached) = far.get_cached(fc, step) {
                        let uses_cutout = far_chunk_intersects_ring(fc, skip_center, skip_radius);
                        apply_far_cached_meshes(&mut commands, &mats, &mut far, fc, step, uses_cutout, cached);
                    } else {
                        far_jobs.push((fc, step));
                    }
                }
            }
        }
        let n_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(8);
        let slice_len = far_jobs.len().div_ceil(n_threads).max(1);
        let mut far_results: Vec<Vec<(IVec2, f32, DistantChunkMeshes)>> = (0..n_threads).map(|_| Vec::new()).collect();
        std::thread::scope(|s| {
            for (ti, out) in far_results.iter_mut().enumerate() {
                let lo = ti * slice_len;
                if lo >= far_jobs.len() {
                    continue;
                }
                let hi = (lo + slice_len).min(far_jobs.len());
                let slice = &far_jobs[lo..hi];
                s.spawn(move || {
                    out.reserve(slice.len());
                    for &(fc, step) in slice {
                        out.push((fc, step, distant_voxel_mesh(fc, step)));
                    }
                });
            }
        });
        for (fc, step, dm) in far_results.into_iter().flatten() {
            let uses_cutout = far_chunk_intersects_ring(fc, skip_center, skip_radius);
            apply_far_meshes(&mut commands, &mut meshes, &mats, &mut far, fc, step, uses_cutout, dm);
        }
        let drop_far: Vec<IVec2> = far.chunks.keys().copied().filter(|fc| !keep_far.contains(fc)).collect();
        for fc in drop_far {
            if let Some(old) = far.chunks.remove(&fc) {
                if let Some(e) = old.solid_entity {
                    commands.entity(e).despawn();
                }
                if let Some(e) = old.water_entity {
                    commands.entity(e).despawn();
                }
            }
        }

        tasks.awaiting.clear();
        *live_ring = LiveRing { center: skip_center, radius: skip_radius };
        apply_ring(&mut far_mats, &mats, *live_ring);
        world.stream_center = Some(center_col);
        flush.flush_all = false;
        return;
    }

    // --- Interactive non-blocking async streaming path ---
    let pool = AsyncComputeTaskPool::get();

    // 1. Poll completed background chunk generation tasks (zero main-thread blocking!)
    let mut gen_done: Vec<(IVec3, crate::voxel::Chunk)> = Vec::new();
    let gen_keys: Vec<IVec3> = tasks.gen_tasks.keys().copied().collect();
    for c in gen_keys {
        if gen_done.len() >= MAX_GEN_APPLY_PER_FRAME {
            break;
        }
        if let Some(task) = tasks.gen_tasks.get_mut(&c) {
            if let Some(ch) = future::block_on(poll_once(task)) {
                tasks.gen_tasks.remove(&c);
                gen_done.push((c, ch));
            }
        }
    }
    for (c, ch) in gen_done {
        let has_content = ch.non_air > 0;
        world.chunks.insert(c, ch);
        tasks.awaiting.remove(&c);
        if has_content {
            world.dirty_meshes.insert(c);
        }
        on_chunk_arrived(&mut world, c);
    }

    // Spawn new background chunk generation tasks up to MAX_INFLIGHT_GEN
    while tasks.gen_tasks.len() < MAX_INFLIGHT_GEN {
        let Some(c) = world.pending_gen.pop_front() else {
            break;
        };
        if world.chunks.contains_key(&c) {
            tasks.awaiting.remove(&c);
            continue;
        }
        if tasks.gen_tasks.contains_key(&c) {
            continue;
        }
        let local_overrides = world.local_overrides_for(c);
        let stamps_clone = stamps.clone();
        let task = pool.spawn(async move { generate_marked(c, &stamps_clone, &local_overrides) });
        tasks.gen_tasks.insert(c, task);
    }

    // 2a. Priority synchronous remesh for player-modified / active cellular-sim chunks (instant 1-frame dig/water response!)
    if !world.dirty_meshes.is_empty() {
        let mut urgent: Vec<IVec3> = world
            .dirty_meshes
            .iter()
            .copied()
            .filter(|c| {
                world.active_sim.contains(c)
                    || world.chunks.get(c).is_some_and(|ch| ch.urgent_mesh)
            })
            .collect();
        if !urgent.is_empty() {
            urgent.sort_by_key(|c| (c.x - center_col.x).pow(2) + (c.z - center_col.y).pow(2));
            for c in urgent.into_iter().take(SYNC_MODIFIED_MESH_BUDGET) {
                world.dirty_meshes.remove(&c);
                tasks.mesh_tasks.remove(&c);
                tasks.mesh_ready.remove(&c);
                let d2 = (c.x - center_col.x).pow(2) + (c.z - center_col.y).pow(2);
                let grass_lod = grass_lod_for(d2, grows(c.y, world.chunks.get(&c).is_some_and(|ch| ch.turf)));
                let mesh_lod = mesh_lod_for(d2, world.chunks.get(&c).is_some_and(|ch| ch.canopy));
                let allow_shadow = d2 <= shadow_r2 && c.y >= 0;
                let always_shadow = d2 <= near_shadow_r2 && c.y >= 0;
                let missing = world_missing_mask(&world, c);
                let cm = mesh_chunk_lod(&world, c, grass_lod, mesh_lod, allow_shadow, always_shadow);
                apply_chunk_meshes(&mut commands, &mut meshes, &mats, &mut world, c, grass_lod, mesh_lod, missing, cm);
            }
        }
    }

    // 2b. Poll completed background chunk meshes and upload smoothly under MAX_MESH_UPLOAD_PER_FRAME
    //     Every task is polled each frame (polling in map order and stopping at the upload budget
    //     starved whichever tasks sat late in that order, leaving holes for seconds).
    let mesh_keys: Vec<IVec3> = tasks.mesh_tasks.keys().copied().collect();
    for c in mesh_keys {
        if let Some((_, _, _, task)) = tasks.mesh_tasks.get_mut(&c) {
            if let Some(cm) = future::block_on(poll_once(task)) {
                if let Some((gl, ml, missing, _)) = tasks.mesh_tasks.remove(&c) {
                    tasks.mesh_ready.insert(c, (gl, ml, missing, cm));
                }
            }
        }
    }
    if !tasks.mesh_ready.is_empty() {
        let mut order: Vec<(bool, i32, IVec3)> = tasks
            .mesh_ready
            .keys()
            .map(|&c| {
                let shown = world.chunks.get(&c).is_some_and(|ch| ch.meshed);
                (shown, (c.x - center_col.x).pow(2) + (c.z - center_col.y).pow(2), c)
            })
            .collect();
        order.sort_unstable_by_key(|&(shown, d2, _)| (shown, d2));
        for (_, _, c) in order.into_iter().take(MAX_MESH_UPLOAD_PER_FRAME) {
            if let Some((grass_lod, mesh_lod, missing, cm)) = tasks.mesh_ready.remove(&c) {
                apply_chunk_meshes(&mut commands, &mut meshes, &mats, &mut world, c, grass_lod, mesh_lod, missing, cm);
            }
        }
    }

    // Spawn new background chunk meshing tasks for remaining dirty chunks (nearest first!)
    let mesh_busy = tasks.mesh_tasks.len() + tasks.mesh_ready.len();
    if mesh_busy < MAX_INFLIGHT_MESH && !world.dirty_meshes.is_empty() {
        let mut dirty: Vec<IVec3> = world
            .dirty_meshes
            .iter()
            .copied()
            .filter(|c| !tasks.mesh_tasks.contains_key(c) && !tasks.mesh_ready.contains_key(c))
            .collect();
        // Chunks never shown yet come first (they hold the live ring in), then LOD/neighbour remeshes; nearest first.
        dirty.sort_by_key(|c| {
            let shown = world.chunks.get(c).is_some_and(|ch| ch.meshed);
            (shown, (c.x - center_col.x).pow(2) + (c.z - center_col.y).pow(2))
        });
        let mut slots = MAX_INFLIGHT_MESH.saturating_sub(mesh_busy);
        for c in dirty {
            if slots == 0 {
                break;
            }
            // Wait until every neighbour that is going to load has loaded, so borders mesh once and correctly.
            if neighbours_awaited(&tasks.awaiting, c) {
                continue;
            }
            world.dirty_meshes.remove(&c);
            let Some(nb) = ChunkNeighborhood::capture(&world, c) else {
                // Chunk is empty or unloaded: clear any leftover meshes
                apply_chunk_meshes(&mut commands, &mut meshes, &mats, &mut world, c, 0, 0, 0, ChunkMeshes::default());
                continue;
            };
            slots -= 1;
            let missing = nb.missing_mask();
            let d2 = (c.x - center_col.x).pow(2) + (c.z - center_col.y).pow(2);
            let cur_ch = &world.chunks[&c];
            let grass_lod = if cur_ch.solid_entity.is_some() {
                grass_lod_with_hyst(d2, grows(c.y, cur_ch.turf), cur_ch.grass_lod)
            } else {
                grass_lod_for(d2, grows(c.y, cur_ch.turf))
            };
            let mesh_lod = if cur_ch.solid_entity.is_some() {
                mesh_lod_with_hyst(d2, cur_ch.mesh_lod, cur_ch.canopy)
            } else {
                mesh_lod_for(d2, cur_ch.canopy)
            };
            let allow_shadow = d2 <= shadow_r2 && c.y >= 0;
            let always_shadow = d2 <= near_shadow_r2 && c.y >= 0;
            let task = pool.spawn(async move {
                mesh_chunk_snapshot(&nb, grass_lod, mesh_lod, allow_shadow, always_shadow)
            });
            tasks.mesh_tasks.insert(c, (grass_lod, mesh_lod, missing, task));
        }
    }

    // 3. Asynchronous FarHorizon updates: chunks are static (cutout happens in GPU shader!),
    //    so only outer horizon entry / LOD step transitions ever queue a background rebuild!
    let moved_far = settings_changed || far.last_skip.is_none_or(|(c, _)| c.distance(skip_center) > 16.0);

    if moved_far {
        far.last_skip = Some((skip_center, Vec2::splat(skip_radius)));
        let here = (p / FAR_CHUNK).floor().as_ivec2();
        let reach = (far_radius_m / FAR_CHUNK).ceil() as i32;
        let mut keep_far: HashSet<IVec2> = HashSet::new();
        let mut queued: Vec<(f32, PendingFarJob)> = Vec::new();

        for j in -reach..=reach {
            for i in -reach..=reach {
                let fc = here + IVec2::new(i, j);
                let lo = fc.as_vec2() * FAR_CHUNK;
                let hi = lo + FAR_CHUNK;
                let dist = p.clamp(lo, hi).distance(p);
                if dist > far_radius_m {
                    continue;
                }
                keep_far.insert(fc);
                let cur_step = far.chunks.get(&fc).map(|e| e.step);
                let step = far_step_with_hyst(dist, cur_step);

                let needs_rebuild = match cur_step {
                    None => true,
                    Some(prev) => (prev - step).abs() > 0.1,
                };
                if needs_rebuild {
                    if let Some(cached) = far.get_cached(fc, step) {
                        let uses_cutout = far_chunk_intersects_ring(fc, skip_center, skip_radius);
                        apply_far_cached_meshes(&mut commands, &mats, &mut far, fc, step, uses_cutout, cached);
                    } else {
                        queued.push((dist, PendingFarJob { fc, step }));
                    }
                }
            }
        }
        queued.sort_by(|a, b| a.0.total_cmp(&b.0));
        tasks.far_queue = queued.into_iter().map(|(_, job)| job).collect();

        // Despawn distant chunks past FAR_RADIUS_M and drop stale tasks
        let drop_far: Vec<IVec2> = far.chunks.keys().copied().filter(|fc| !keep_far.contains(fc)).collect();
        for fc in drop_far {
            if let Some(old) = far.chunks.remove(&fc) {
                if let Some(e) = old.solid_entity {
                    commands.entity(e).despawn();
                }
                if let Some(e) = old.water_entity {
                    commands.entity(e).despawn();
                }
            }
        }
        tasks.far_tasks.retain(|fc, _| keep_far.contains(fc));
    }

    // Poll completed FarHorizon tasks and upload smoothly under MAX_FAR_UPLOAD_PER_FRAME
    let mut far_done: Vec<(IVec2, f32, DistantChunkMeshes)> = Vec::new();
    let far_keys: Vec<IVec2> = tasks.far_tasks.keys().copied().collect();
    for fc in far_keys {
        if far_done.len() >= MAX_FAR_UPLOAD_PER_FRAME {
            break;
        }
        if let Some((_, task)) = tasks.far_tasks.get_mut(&fc) {
            if let Some(dm) = future::block_on(poll_once(task)) {
                if let Some((step, _)) = tasks.far_tasks.remove(&fc) {
                    far_done.push((fc, step, dm));
                }
            }
        }
    }
    let far_uploaded = far_done.len();
    for (fc, step, dm) in far_done {
        let uses_cutout = far_chunk_intersects_ring(fc, skip_center, skip_radius);
        apply_far_meshes(&mut commands, &mut meshes, &mats, &mut far, fc, step, uses_cutout, dm);
    }

    // Spawn new background FarHorizon rebuild tasks up to MAX_INFLIGHT_FAR
    while tasks.far_tasks.len() < MAX_INFLIGHT_FAR && !tasks.far_queue.is_empty() {
        let job = tasks.far_queue.remove(0);
        if tasks.far_tasks.contains_key(&job.fc) {
            continue;
        }
        let task = pool.spawn(async move { distant_voxel_mesh(job.fc, job.step) });
        tasks.far_tasks.insert(job.fc, (job.step, task));
    }

    // Shrink the cutout ring to the edge of what is actually meshed, so the FarHorizon
    // shows through (instead of sky) wherever live chunks have not arrived yet.
    let col_dist = |c: IVec3| {
        let lo = Vec2::new(c.x as f32, c.z as f32) * CHUNK_M;
        skip_center.clamp(lo, lo + CHUNK_M).distance(skip_center)
    };
    let mut ready_r = skip_radius;
    for &c in &tasks.awaiting {
        ready_r = ready_r.min(col_dist(c));
    }
    for &c in world.dirty_meshes.iter().chain(tasks.mesh_tasks.keys()).chain(tasks.mesh_ready.keys()) {
        if world.chunks.get(&c).is_some_and(|ch| !ch.meshed && ch.non_air > 0) {
            ready_r = ready_r.min(col_dist(c));
        }
    }
    let ring = LiveRing { center: skip_center, radius: ready_r };
    if live_ring.center != ring.center || (live_ring.radius - ring.radius).abs() > 0.25 || (ring.radius == skip_radius && live_ring.radius != skip_radius) {
        *live_ring = ring;
        apply_ring(&mut far_mats, &mats, ring);
    }

    if do_profile {
        let ms = t_start.elapsed().as_secs_f32() * 1000.0;
        if ms > 1.5 || far_uploaded > 0 {
            info!(
                "stream_voxels: {:.2}ms | center_ch={} moved_far={} | gen_in={} mesh_in={} far_in={} far_up={} | dirty={} pend={} | ring={:.1}/{:.1}m",
                ms, center_changed, moved_far, tasks.gen_tasks.len(), tasks.mesh_tasks.len(), tasks.far_tasks.len(), far_uploaded, world.dirty_meshes.len(), world.pending_gen.len(), live_ring.radius, skip_radius
            );
        }
    }

    world.stream_center = Some(center_col);
}

fn tick_sim(time: Res<Time>, mut timer: ResMut<SimTimer>, mut world: ResMut<VoxelWorld>) {
    timer.0.tick(time.delta());
    if timer.0.just_finished() {
        step_cellular_sim(&mut world);
    }
}

pub struct VoxelPlugin {
    pub demo: bool,
}

impl Plugin for VoxelPlugin {
    fn build(&self, app: &mut App) {
        {
            let mut shaders = app.world_mut().resource_mut::<Assets<Shader>>();
            let _ = shaders.insert(
                &SOFT_VOXEL_SHADER,
                Shader::from_wesl(include_str!("soft_voxel.wesl"), "village_game/soft_voxel.wesl"),
            );
            let _ = shaders.insert(
                &FAR_CUTOUT_SHADER,
                Shader::from_wesl(include_str!("far_cutout.wesl"), "village_game/far_cutout.wesl"),
            );
        }
        // Use fixed 16 MiB GPU mesh slabs so streaming new voxel chunks NEVER triggers a
        // 128–256 MiB Metal slab grow+copy stall!
        if let Some(render_app) = app.get_sub_app_mut(RenderApp) {
            render_app.insert_resource(MeshAllocatorSettings {
                slab_allocator_settings: SlabAllocatorSettings {
                    min_slab_size: 16 * 1024 * 1024,
                    max_slab_size: 16 * 1024 * 1024,
                    large_threshold: 4 * 1024 * 1024,
                    growth_factor: 1.5,
                },
                ..default()
            });
        }
        let stamps = WorldStamps::build(self.demo);
        info!("voxel: built world stamps across {} chunks", stamps.chunks.len());
        app.add_plugins((
            MaterialPlugin::<SoftVoxelMat>::default(),
            MaterialPlugin::<FarCutoutMat>::default(),
        ))
            .insert_resource(stamps)
            .init_resource::<VoxelWorld>()
            .init_resource::<FarHorizon>()
            .init_resource::<AsyncStreamTasks>()
            .init_resource::<FlushVoxels>()
            .init_resource::<SimTimer>()
            .init_resource::<DistantTreesSync>()
            .init_resource::<LiveRing>()
            .add_systems(Startup, setup_voxel_assets)
            .add_systems(PostStartup, setup_distant_trees)
            .add_systems(Update, (tick_sim, sync_soft_voxel_lighting))
            .add_systems(PostUpdate, (stream_voxels, sync_distant_trees).chain().before(TransformSystems::Propagate));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::voxel::Chunk;

    #[test]
    fn loose_dirt_falls_and_piles_on_floor() {
        let mut world = VoxelWorld::default();
        world.chunks.insert(IVec3::ZERO, Chunk::new_empty());
        // Solid stone floor at y = 0
        for x in 0..8 {
            for z in 0..8 {
                world.set(IVec3::new(x, 0, z), Voxel::new(Mat::Stone, 120, 120, 120));
            }
        }
        // Drop a loose dirt voxel at y = 5
        world.set(IVec3::new(4, 5, 4), Voxel::new(Mat::LooseDirt, 110, 75, 40));
        for _ in 0..10 {
            step_cellular_sim(&mut world);
        }
        assert_eq!(world.get(IVec3::new(4, 5, 4)).mat(), Mat::Air);
        assert_eq!(world.get(IVec3::new(4, 1, 4)).mat(), Mat::LooseDirt);
    }

    #[test]
    fn water_flows_and_soaks_dry_soil() {
        let mut world = VoxelWorld::default();
        world.chunks.insert(IVec3::ZERO, Chunk::new_empty());
        // Dry soil trough at y = 0
        for x in 1..10 {
            for z in 1..6 {
                world.set(IVec3::new(x, 0, z), Voxel::new(Mat::Soil, 120, 82, 48));
            }
        }
        // Pour water above it
        pour_water(&mut world, IVec3::new(5, 3, 3), 1);
        for _ in 0..40 {
            step_cellular_sim(&mut world);
        }
        // Soil underneath should have darkened into WetSoil
        let mut any_wet = false;
        for x in 1..10 {
            for z in 1..6 {
                if world.get(IVec3::new(x, 0, z)).mat() == Mat::WetSoil {
                    any_wet = true;
                }
            }
        }
        assert!(any_wet, "flowing water should soak adjacent dry soil into WetSoil");
    }

    #[test]
    fn till_patch_converts_surface_without_digging_hole() {
        let mut world = VoxelWorld::default();
        world.chunks.insert(IVec3::ZERO, Chunk::new_empty());
        // Flat grass turf layer at y = 2 with grass blades at y = 3
        for x in 1..10 {
            for z in 1..10 {
                world.set(IVec3::new(x, 1, z), Voxel::new(Mat::Soil, 110, 75, 42));
                world.set(IVec3::new(x, 2, z), Voxel::new(Mat::GrassTurf, 90, 140, 60));
                world.set(IVec3::new(x, 3, z), Voxel::new(Mat::GrassBlade, 95, 150, 65));
            }
        }
        // Till targeting a grass blade at (5, 3, 5): should convert turf at y = 2 without carving a hole
        let (tilled, _) = till_patch(&mut world, IVec3::new(5, 3, 5), 2);
        assert!(tilled > 0);
        let center_vox = world.get(IVec3::new(5, 2, 5));
        assert_eq!(center_vox.mat(), Mat::TilledSoil, "surface voxel should become TilledSoil");
        assert_eq!(world.get(IVec3::new(5, 3, 5)).mat(), Mat::Air, "grass blade above tilled soil should be cleared");
        assert_eq!(world.get(IVec3::new(5, 1, 5)).mat(), Mat::Soil, "subsoil below should remain intact");
        // Adjacent tilled voxels should share the exact same flat brown colour
        assert_eq!(
            world.get(IVec3::new(6, 2, 5)).rgb_u8(),
            center_vox.rgb_u8(),
            "tilled earth should have a uniform flat brown colour"
        );
    }
}
