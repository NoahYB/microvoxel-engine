//! Micro-voxel chunk meshing with 4-corner voxel Ambient Occlusion (AO),
//! cross-chunk seamless culling, airy meadow grass/flower tufts, recessed
//! translucent water/glass meshing, and `MiniVoxelBuilder` for small voxel props.

use std::sync::Arc;

use bevy::{
    asset::RenderAssetUsages,
    mesh::Indices,
    platform::collections::HashMap,
    prelude::*,
    render::render_resource::PrimitiveTopology,
};

use crate::terrain;
use crate::voxel::{CHUNK_VOL, CS_I, Mat, VOX, VOX_PER_M, Voxel, VoxelWorld, local_idx};

/// 4-level ambient occlusion brightness LUT indexed by unoccluded neighbor count `0..=3`.
/// Softened for cozy storybook creases without harsh black corners.
/// How freely leaves move in the wind (see `MeshBuf::sway`).
const LEAF_SWAY: f32 = 0.55;
/// Height above the ground at which a stalk moves most.
const STALK: f32 = 4.0 * VOX;
const AO_LUT: [f32; 4] = [0.56, 0.74, 0.88, 1.0];

/// Crisp pale blue-grey glass linear RGB tint.
const GLASS_TINT: Vec3 = Vec3::new(0.56, 0.70, 0.80);

/// Cyclic CCW corner signs `(su, sv)` in a face's tangent plane (`u × v == normal`).
const CORNERS: [(i32, i32); 4] = [(-1, -1), (1, -1), (1, 1), (-1, 1)];

struct FaceSpec {
    normal: IVec3,
    u: IVec3,
    v: IVec3,
    shade: f32,
}

/// Six axis-aligned cube faces with right-handed tangent basis (`u × v == normal`)
/// and directional face shading multipliers.
const FACES: [FaceSpec; 6] = [
    FaceSpec { normal: IVec3::X, u: IVec3::NEG_Z, v: IVec3::Y, shade: 0.94 },
    FaceSpec { normal: IVec3::NEG_X, u: IVec3::Z, v: IVec3::Y, shade: 0.94 },
    FaceSpec { normal: IVec3::Y, u: IVec3::X, v: IVec3::NEG_Z, shade: 1.0 },
    FaceSpec { normal: IVec3::NEG_Y, u: IVec3::X, v: IVec3::Z, shade: 0.78 },
    FaceSpec { normal: IVec3::Z, u: IVec3::X, v: IVec3::Y, shade: 0.91 },
    FaceSpec { normal: IVec3::NEG_Z, u: IVec3::NEG_X, v: IVec3::Y, shade: 0.91 },
];

/// Returns `true` if `mat` is a full solid block that casts crisp shadows and occludes solid neighbors.
///
/// Grass blades, wildflowers, and tree leaves render in the `NotShadowCaster` foliage pass
/// (tree crowns cast shadows via a lightweight `4×4×4` inner core proxy at ~1/40th the triangle cost).
#[inline]
fn occludes_face(mat: Mat) -> bool {
    mat.is_opaque() && !matches!(mat, Mat::GrassBlade | Mat::Wildflower | Mat::Leaf)
}

/// True for architectural, rock, or tree-bark materials that project visible shadows
/// even when located at ground chunk height (`cy == 0`).
#[inline]
fn is_structural_shadow_caster(mat: Mat) -> bool {
    matches!(
        mat,
        Mat::Stone
            | Mat::MossStone
            | Mat::Wood
            | Mat::PaintedWood
            | Mat::RustTin
            | Mat::Bark
            | Mat::BirchBark
            | Mat::Brick
            | Mat::PianoWood
            | Mat::PianoIvory
            | Mat::PianoEbony
    )
}

#[inline]
fn compute_ao_levels(center: IVec3, face: &FaceSpec, mut is_occluded: impl FnMut(IVec3) -> bool) -> [u8; 4] {
    let nb = center + face.normal;
    let mut ao = [3u8; 4];
    for (i, &(su, sv)) in CORNERS.iter().enumerate() {
        let s1 = is_occluded(nb + face.u * su);
        let s2 = is_occluded(nb + face.v * sv);
        let c = is_occluded(nb + face.u * su + face.v * sv);
        ao[i] = if s1 && s2 { 0 } else { 3 - (s1 as u8 + s2 as u8 + c as u8) };
    }
    ao
}

#[inline]
fn compute_ao(center: IVec3, face: &FaceSpec, is_occluded: impl FnMut(IVec3) -> bool) -> [f32; 4] {
    let lv = compute_ao_levels(center, face, is_occluded);
    [AO_LUT[lv[0] as usize], AO_LUT[lv[1] as usize], AO_LUT[lv[2] as usize], AO_LUT[lv[3] as usize]]
}

/// Output meshes for one `32 × 32 × 32` chunk:
/// - `solid`: greedy-merged opaque terrain/structures/trees (casts shadows when near).
/// - `grass`: slim micro-voxel grass blades & wildflowers (always `NotShadowCaster`, near only).
/// - `water`: greedy-merged translucent water & glass (always `NotShadowCaster`).
#[derive(Default)]
pub struct ChunkMeshes {
    pub solid: Option<Mesh>,
    pub grass: Option<Mesh>,
    pub water: Option<Mesh>,
    /// True if this chunk contains above-ground structures, trees, or steep terrain relief
    /// that casts meaningful shadows even outside the inner cascade ring.
    pub has_shadow_geo: bool,
    /// True if `solid` should cast shadows (and `grass` was kept in a separate `NotShadowCaster` mesh).
    pub casts_shadow: bool,
}

struct MeshBuf {
    pos: Vec<[f32; 3]>,
    nrm: Vec<[f32; 3]>,
    col: Vec<[f32; 4]>,
    idx: Vec<u32>,
}

impl MeshBuf {
    fn new() -> Self {
        Self {
            pos: Vec::new(),
            nrm: Vec::new(),
            col: Vec::new(),
            idx: Vec::new(),
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.idx.is_empty()
    }

    fn extend_from(&mut self, other: MeshBuf) {
        if other.idx.is_empty() {
            return;
        }
        let base = self.pos.len() as u32;
        self.pos.extend_from_slice(&other.pos);
        self.nrm.extend_from_slice(&other.nrm);
        self.col.extend_from_slice(&other.col);
        self.idx.reserve(other.idx.len());
        for i in other.idx {
            self.idx.push(base + i);
        }
    }

    #[inline]
    fn push_quad(&mut self, face: &FaceSpec, min: Vec3, max: Vec3, colors: [[f32; 4]; 4], flip_diag: bool) {
        let base = self.pos.len() as u32;
        let n = face.normal.as_vec3().to_array();
        for (i, &(su, sv)) in CORNERS.iter().enumerate() {
            let dir = face.normal + face.u * su + face.v * sv;
            self.pos.push([
                if dir.x > 0 { max.x } else { min.x },
                if dir.y > 0 { max.y } else { min.y },
                if dir.z > 0 { max.z } else { min.z },
            ]);
            self.nrm.push(n);
            self.col.push(colors[i]);
        }
        if flip_diag {
            self.idx.extend_from_slice(&[base + 1, base + 2, base + 3, base + 1, base + 3, base]);
        } else {
            self.idx.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }
    }

    fn push_free_quad(&mut self, pos: [Vec3; 4], nrm: [Vec3; 4], col: [[f32; 4]; 4], flip_diag: bool) {
        let base = self.pos.len() as u32;
        self.pos.extend(pos.map(|p| p.to_array()));
        self.nrm.extend(nrm.map(|n| n.to_array()));
        self.col.extend(col);
        let tris = if flip_diag { [1, 2, 3, 1, 3, 0] } else { [0, 1, 2, 0, 2, 3] };
        self.idx.extend(tris.map(|i| base + i));
    }

    /// A small square block of a plant, without its underside. Its sides lean toward the
    /// light, so that thin things don't go dark on one side.
    fn push_block(&mut self, min: Vec3, max: Vec3, foot: Vec3, top: Vec3) {
        for face in FACES.iter().filter(|f| f.normal.y >= 0) {
            let from = self.nrm.len();
            let shade = |c: Vec3| (c * face.shade).extend(1.0).to_array();
            let colors = CORNERS.map(|(su, sv)| shade(if (face.normal + face.u * su + face.v * sv).y > 0 { top } else { foot }));
            self.push_quad(face, min, max, colors, false);
            if face.normal.y == 0 {
                self.nrm[from..].fill((face.normal.as_vec3() + Vec3::Y * 0.8).normalize().to_array());
            }
        }
    }

    /// Let everything pushed since vertex `from` move in the wind. The weight is kept
    /// in vertex alpha (1 = still, 0 = moves most), which opaque chunks don't otherwise
    /// use; it runs from `base` at height `y0` to `tip` at `y1`.
    fn sway(&mut self, from: usize, y0: f32, y1: f32, base: f32, tip: f32) {
        for i in from..self.pos.len() {
            let u = ((self.pos[i][1] - y0) / (y1 - y0).max(1e-4)).clamp(0.0, 1.0);
            let relief = ((self.col[i][3] - 1.0) * 0.5).round();
            self.col[i][3] = 2.0 * relief + 1.0 - (base + (tip - base) * u);
        }
    }

    fn into_mesh(self) -> Mesh {
        let indices = if self.pos.len() <= u16::MAX as usize {
            Indices::U16(self.idx.into_iter().map(|i| i as u16).collect())
        } else {
            Indices::U32(self.idx)
        };
        Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::RENDER_WORLD)
            .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, self.pos)
            .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, self.nrm)
            .with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, self.col)
            .with_inserted_indices(indices)
    }
}

/// Owned, `Send + Sync + 'static` snapshot of a chunk and its 26 neighbors via cheap `Arc` clones
/// (~200 ns to capture), enabling completely non-blocking background chunk meshing on `AsyncComputeTaskPool`.
pub struct ChunkNeighborhood {
    pub coord: IVec3,
    pub center: Arc<[Voxel; CHUNK_VOL]>,
    neighbors: [Option<Arc<[Voxel; CHUNK_VOL]>>; 27],
}

impl ChunkNeighborhood {
    pub fn capture(world: &VoxelWorld, coord: IVec3) -> Option<Self> {
        let ch = world.chunks.get(&coord)?;
        if ch.non_air == 0 {
            return None;
        }
        let center = Arc::clone(&ch.data);
        let mut neighbors: [Option<Arc<[Voxel; CHUNK_VOL]>>; 27] = std::array::from_fn(|_| None);
        for dy in -1..=1 {
            for dz in -1..=1 {
                for dx in -1..=1 {
                    let i = ((dy + 1) * 3 + (dz + 1)) * 3 + (dx + 1);
                    neighbors[i as usize] = if dx == 0 && dy == 0 && dz == 0 {
                        Some(Arc::clone(&center))
                    } else {
                        world.chunks.get(&(coord + IVec3::new(dx, dy, dz))).map(|c| Arc::clone(&c.data))
                    };
                }
            }
        }
        Some(Self { coord, center, neighbors })
    }

    /// Bitmask (`voxel::nb_index`) of neighbours that were unloaded at capture time.
    pub fn missing_mask(&self) -> u32 {
        let mut m = 0u32;
        for (i, n) in self.neighbors.iter().enumerate() {
            if n.is_none() {
                m |= 1 << i;
            }
        }
        m
    }

    #[inline]
    fn get(&self, lx: usize, ly: usize, lz: usize) -> Voxel {
        self.center[local_idx(lx, ly, lz)]
    }
}

/// Fast neighborhood sampler backed by an owned `ChunkNeighborhood` plus lazy column
/// terrain height cache for unloaded border fallbacks.
struct ChunkSampler<'a> {
    nb: &'a ChunkNeighborhood,
    heights: [f32; 34 * 34],
}

impl<'a> ChunkSampler<'a> {
    fn new(nb: &'a ChunkNeighborhood) -> Self {
        Self { nb, heights: [f32::NAN; 34 * 34] }
    }

    fn is_loaded(&self, lx: i32, ly: i32, lz: i32) -> bool {
        let d = IVec3::new(lx, ly, lz).div_euclid(IVec3::splat(CS_I));
        d.abs().max_element() <= 1 && self.nb.neighbors[(((d.y + 1) * 3 + (d.z + 1)) * 3 + (d.x + 1)) as usize].is_some()
    }

    #[inline]
    fn sample(&mut self, lx: i32, ly: i32, lz: i32) -> Voxel {
        if (0..CS_I).contains(&lx) && (0..CS_I).contains(&ly) && (0..CS_I).contains(&lz) {
            return self.nb.get(lx as usize, ly as usize, lz as usize);
        }
        let global = self.nb.coord * CS_I + IVec3::new(lx, ly, lz);
        if (-CS_I..2 * CS_I).contains(&lx) && (-CS_I..2 * CS_I).contains(&ly) && (-CS_I..2 * CS_I).contains(&lz) {
            let dx = if lx < 0 { -1 } else if lx >= CS_I { 1 } else { 0 };
            let dy = if ly < 0 { -1 } else if ly >= CS_I { 1 } else { 0 };
            let dz = if lz < 0 { -1 } else if lz >= CS_I { 1 } else { 0 };
            let idx = ((dy + 1) * 3 + (dz + 1)) * 3 + (dx + 1);
            if let Some(nch) = &self.nb.neighbors[idx as usize] {
                return nch[local_idx((lx - dx * CS_I) as usize, (ly - dy * CS_I) as usize, (lz - dz * CS_I) as usize)];
            }
        }

        // Unloaded neighbor fallback: synthesize terrain/water so chunk borders don't emit phantom side walls.
        let h = if (-1..=CS_I).contains(&lx) && (-1..=CS_I).contains(&lz) {
            let h_idx = ((lx + 1) * 34 + (lz + 1)) as usize;
            if self.heights[h_idx].is_nan() {
                let val = terrain::height(Vec2::new((global.x as f32 + 0.5) * VOX, (global.z as f32 + 0.5) * VOX));
                self.heights[h_idx] = val;
                val
            } else {
                self.heights[h_idx]
            }
        } else {
            terrain::height(Vec2::new((global.x as f32 + 0.5) * VOX, (global.z as f32 + 0.5) * VOX))
        };

        let wy = (global.y as f32 + 0.5) * VOX;
        if wy < h {
            Voxel::new(Mat::Soil, 80, 60, 40)
        } else if wy < terrain::WATER_Y {
            Voxel::new(Mat::Water, 50, 90, 110)
        } else {
            Voxel::AIR
        }
    }
}

/// Sample a chunk-local coordinate with cross-chunk lookup and procedural border fallback.
#[inline]
#[allow(dead_code)]
fn sample(world: &VoxelWorld, coord: IVec3, lx: i32, ly: i32, lz: i32) -> Voxel {
    if (0..CS_I).contains(&lx) && (0..CS_I).contains(&ly) && (0..CS_I).contains(&lz) {
        if let Some(ch) = world.chunks.get(&coord) {
            return ch.get(lx as usize, ly as usize, lz as usize);
        }
    }
    let global = coord * CS_I + IVec3::new(lx, ly, lz);
    if world.is_loaded(global) {
        return world.get(global);
    }
    let h = terrain::height(Vec2::new((global.x as f32 + 0.5) * VOX, (global.z as f32 + 0.5) * VOX));
    let wy = (global.y as f32 + 0.5) * VOX;
    if wy < h {
        Voxel::new(Mat::Soil, 80, 60, 40)
    } else if wy < terrain::WATER_Y {
        Voxel::new(Mat::Water, 50, 90, 110)
    } else {
        Voxel::AIR
    }
}

/// Quantized greedy-merge face key: 5-bit RGB (32 levels/channel) + packed 8-bit 4-corner AO.
#[derive(Clone, Copy, PartialEq, Eq, Default)]
struct FaceKey {
    rgb: [u8; 3],
    ao: [u8; 4],
    /// how its 3 cm cubes lie (see `relief`)
    relief: u8,
}

/// What pattern of 3 cm cubes a surface is made of. Kept in vertex alpha as
/// `2 * relief + stillness`, and read by `soft_voxel.wesl`, which works out the cubes.
fn relief(mat: Mat) -> u8 {
    match mat {
        Mat::GrassTurf | Mat::Soil | Mat::WetSoil | Mat::TilledSoil | Mat::LooseDirt | Mat::Clay | Mat::Sand | Mat::ForestHumus => 1,
        Mat::Bark | Mat::BirchBark => 2,
        Mat::Wood | Mat::PaintedWood => 3,
        Mat::Stone | Mat::MossStone | Mat::Brick | Mat::RustTin => 4,
        Mat::Leaf => LEAF_RELIEF,
        _ => 0,
    }
}
const LEAF_RELIEF: u8 = 5;

/// Are the small cubes on? `VILLAGE_BITS=0` draws the plain 12.5 cm blocks.
pub fn small_cubes() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VILLAGE_BITS").as_deref() != Ok("0"))
}

impl FaceKey {
    #[inline]
    fn new(vox: Voxel, ao: [u8; 4]) -> Self {
        let [r, g, b] = vox.rgb_u8();
        // Snap RGB to 16-step palette bands (keeps painterly variation while allowing big flat runs to merge)
        FaceKey { rgb: [r & 0xF0, g & 0xF0, b & 0xF0], ao, relief: relief(vox.mat()) }
    }

    #[inline]
    fn linear_rgb(self) -> Vec3 {
        let f = |u: u8| {
            let x = (u as f32 + 7.5) / 255.0;
            x * (x * (x * 0.305306011 + 0.682171111) + 0.012522878)
        };
        Vec3::new(f(self.rgb[0]), f(self.rgb[1]), f(self.rgb[2]))
    }

    /// True if AO is constant along the +u edge so merging horizontally preserves exact corner shading.
    #[inline]
    fn mergeable_u(self) -> bool {
        self.ao[0] == self.ao[1] && self.ao[3] == self.ao[2]
    }

    /// True if AO is constant along the +v edge so merging vertically preserves exact corner shading.
    #[inline]
    fn mergeable_v(self) -> bool {
        self.ao[0] == self.ao[3] && self.ao[1] == self.ao[2]
    }
}

/// Map `(slice_d, u, v)` for face index `fi` into chunk-local `(lx, ly, lz)` in `0..32`.
/// Matches `FACES[fi]` tangent basis (`u × v == normal`), with positive grid stepping.
#[inline]
fn slice_to_local(fi: usize, d: i32, u: i32, v: i32) -> IVec3 {
    match fi {
        0 => IVec3::new(d, v, 31 - u), // +X: u=-Z, v=+Y
        1 => IVec3::new(d, v, u),      // -X: u=+Z, v=+Y
        2 => IVec3::new(u, d, 31 - v), // +Y: u=+X, v=-Z
        3 => IVec3::new(u, d, v),      // -Y: u=+X, v=+Z
        4 => IVec3::new(u, v, d),      // +Z: u=+X, v=+Y
        _ => IVec3::new(31 - u, v, d), // -Z: u=-X, v=+Y
    }
}

/// Map `(slice_d, u, v)` for face index `fi` into `16×16×16` LOD-1 cell coords in `0..16`.
#[inline]
fn slice_to_local_16(fi: usize, d: i32, u: i32, v: i32) -> IVec3 {
    match fi {
        0 => IVec3::new(d, v, 15 - u), // +X: u=-Z, v=+Y
        1 => IVec3::new(d, v, u),      // -X: u=+Z, v=+Y
        2 => IVec3::new(u, d, 15 - v), // +Y: u=+X, v=-Z
        3 => IVec3::new(u, d, v),      // -Y: u=+X, v=+Z
        4 => IVec3::new(u, v, d),      // +Z: u=+X, v=+Y
        _ => IVec3::new(15 - u, v, d), // -Z: u=-X, v=+Y
    }
}

/// Emit a merged `(w × h)` quad on slice `d` starting at `(u0, v0)` for `FACES[fi]` at voxel scale `vox`.
#[inline]
fn push_merged_quad_scaled(
    buf: &mut MeshBuf,
    fi: usize,
    p_a: IVec3,
    p_b: IVec3,
    vox: f32,
    key: FaceKey,
) {
    let face = &FACES[fi];
    let min = p_a.min(p_b).as_vec3() * vox;
    let max = (p_a.max(p_b) + IVec3::ONE).as_vec3() * vox;
    let base_col = key.linear_rgb() * face.shade;
    let alpha = 1.0 + 2.0 * key.relief as f32;
    let ao = [
        AO_LUT[key.ao[0] as usize],
        AO_LUT[key.ao[1] as usize],
        AO_LUT[key.ao[2] as usize],
        AO_LUT[key.ao[3] as usize],
    ];
    let flip = ao[0] + ao[2] < ao[1] + ao[3];
    let colors = [
        (base_col * ao[0]).extend(alpha).to_array(),
        (base_col * ao[1]).extend(alpha).to_array(),
        (base_col * ao[2]).extend(alpha).to_array(),
        (base_col * ao[3]).extend(alpha).to_array(),
    ];
    buf.push_quad(face, min, max, colors, flip);
}

/// Emit a merged `(w × h)` quad on slice `d` starting at `(u0, v0)` for `FACES[fi]`.
#[inline]
fn push_merged_quad(solid: &mut MeshBuf, fi: usize, d: i32, u0: i32, v0: i32, w: i32, h: i32, key: FaceKey) {
    let p_a = slice_to_local(fi, d, u0, v0);
    let p_b = slice_to_local(fi, d, u0 + w - 1, v0 + h - 1);
    push_merged_quad_scaled(solid, fi, p_a, p_b, VOX, key);
}

/// Emit a merged `(w × h)` quad on `16×16×16` LOD-1 slice `d` starting at `(u0, v0)` for `FACES[fi]`.
#[inline]
fn push_merged_quad_16(buf: &mut MeshBuf, fi: usize, d: i32, u0: i32, v0: i32, w: i32, h: i32, key: FaceKey) {
    let p_a = slice_to_local_16(fi, d, u0, v0);
    let p_b = slice_to_local_16(fi, d, u0 + w - 1, v0 + h - 1);
    push_merged_quad_scaled(buf, fi, p_a, p_b, VOX * 2.0, key);
}

/// Build `(solid, grass, water)` meshes for the chunk at `coord` at full `0.125 m` detail
/// (preserving legacy API for unit tests).
#[allow(dead_code)]
pub fn mesh_chunk(world: &VoxelWorld, coord: IVec3, grass_lod: u8) -> ChunkMeshes {
    mesh_chunk_lod(world, coord, grass_lod, 0, true, true)
}

/// Build `(solid, grass, water)` meshes for the chunk at `coord` in chunk-local coordinates
/// (`0.0 .. CS as f32 * VOX` along each axis).
///
/// - `mesh_lod`: `0` = full `32×32×32` (`0.125 m`) micro-voxels; `1` = `16×16×16` (`0.25 m`)
///   macro-voxel LOD for mid/far live chunks (`> 26 m`), slashing vertex/triangle counts 4–8×
///   while preserving the exact blocky voxel aesthetic and shadow-casting canopy cores.
/// - `allow_shadow`: whether this chunk is within the directional shadow radius (`c.y >= 0`).
/// - `always_shadow`: whether this chunk is inside the near cascade ring (cast shadows even on flat ground).
///   When the chunk does not cast shadows, `grass` is merged straight into `solid` so it renders
///   as a single `NotShadowCaster` entity instead of two!
pub fn mesh_chunk_lod(
    world: &VoxelWorld,
    coord: IVec3,
    grass_lod: u8,
    mesh_lod: u8,
    allow_shadow: bool,
    always_shadow: bool,
) -> ChunkMeshes {
    let Some(nb) = ChunkNeighborhood::capture(world, coord) else {
        return ChunkMeshes::default();
    };
    mesh_chunk_snapshot(&nb, grass_lod, mesh_lod, allow_shadow, always_shadow)
}

/// Mesh an owned `ChunkNeighborhood` snapshot — safe to run off the main thread on `AsyncComputeTaskPool`.
pub fn mesh_chunk_snapshot(
    nb: &ChunkNeighborhood,
    grass_lod: u8,
    mesh_lod: u8,
    allow_shadow: bool,
    always_shadow: bool,
) -> ChunkMeshes {
    if mesh_lod >= 1 {
        return mesh_chunk_lod1(nb, grass_lod, allow_shadow, always_shadow);
    }
    mesh_chunk_lod0(nb, grass_lod, allow_shadow, always_shadow)
}

fn mesh_chunk_lod0(
    ch: &ChunkNeighborhood,
    grass_lod: u8,
    allow_shadow: bool,
    always_shadow: bool,
) -> ChunkMeshes {
    let coord = ch.coord;
    let mut sampler = ChunkSampler::new(ch);
    let mut solid = MeshBuf::new();
    let mut grass = MeshBuf::new();
    let mut water = MeshBuf::new();

    // Binary occupancy bitmask (from binary-greedy-meshing): 1 bit per X voxel
    // lets us skip 100% of buried interior solid voxels in a single bitwise op!
    let mut occ = [[0u32; 32]; 32];
    let mut leaf_occ = [[0u32; 32]; 32];
    let mut any_non_solid_special = false;
    let mut any_leaf = false;
    let mut any_structural = coord.y >= 1;
    let mut min_top_y = 32i32;
    let mut max_top_y = -1i32;
    for ly in 0..32usize {
        for lz in 0..32usize {
            let mut bits = 0u32;
            let mut lbits = 0u32;
            for lx in 0..32usize {
                let m = ch.get(lx, ly, lz).mat();
                if occludes_face(m) {
                    bits |= 1u32 << lx;
                    if !any_structural && is_structural_shadow_caster(m) {
                        any_structural = true;
                    }
                } else if m == Mat::Leaf {
                    lbits |= 1u32 << lx;
                    any_leaf = true;
                } else if m != Mat::Air {
                    any_non_solid_special = true;
                }
            }
            occ[ly][lz] = bits;
            leaf_occ[ly][lz] = lbits;
        }
    }
    if !any_structural && coord.y == 0 {
        // Detect steep terrain relief (riverbanks, cliffs, deep trenches) that should cast shadows
        for lz in 0..32usize {
            for ly in (0..32usize).rev() {
                let row = occ[ly][lz];
                if row == 0 {
                    continue;
                }
                let above = if ly + 1 < 32 { occ[ly + 1][lz] } else { 0 };
                let exposed = row & !above;
                if exposed != 0 {
                    let yi = ly as i32;
                    min_top_y = min_top_y.min(yi);
                    max_top_y = max_top_y.max(yi);
                }
            }
        }
    }
    let has_shadow_geo = any_structural || any_leaf || (max_top_y - min_top_y >= 5);
    let casts_shadow = allow_shadow && (always_shadow || has_shadow_geo);

    // 1b. If this chunk has tree canopy leaves, emit a strictly-interior 2×2×2 (0.25 m)
    //     shadow-casting canopy core ONLY where all 8 micro-voxels are leaves and all 6
    //     surrounding 2×2 faces are covered by leaves/solid blocks. That keeps 100% of
    //     visible foliage at crisp 12.5 cm micro-voxel detail while casting rich dappled shadows!
    let mut core16 = [[[false; 16]; 16]; 16];
    if any_leaf {
        let mut core_col = [[[Vec3::ZERO; 16]; 16]; 16];
        for by in 0..16usize {
            let ly0 = by * 2;
            for bz in 0..16usize {
                let lz0 = bz * 2;
                for bx in 0..16usize {
                    let lx0 = bx * 2;
                    let mask2 = 0x3u32 << lx0;
                    // All 8 micro-voxels inside this 2×2×2 cell must be Mat::Leaf (no solid/air)
                    let full_leaf = (leaf_occ[ly0][lz0] & mask2) == mask2
                        && (leaf_occ[ly0][lz0 + 1] & mask2) == mask2
                        && (leaf_occ[ly0 + 1][lz0] & mask2) == mask2
                        && (leaf_occ[ly0 + 1][lz0 + 1] & mask2) == mask2;
                    if !full_leaf {
                        continue;
                    }
                    // Verify all 6 immediate 2×2 neighbor faces are covered by Leaf or opaque solid
                    // so this 0.25 m shadow core is strictly buried and never pokes through the shell.
                    let covered_at = |x: i32, y: i32, z: i32, sampler: &mut ChunkSampler| -> bool {
                        if (0..CS_I).contains(&x) && (0..CS_I).contains(&y) && (0..CS_I).contains(&z) {
                            let bit = 1u32 << (x as u32);
                            ((occ[y as usize][z as usize] | leaf_occ[y as usize][z as usize]) & bit) != 0
                        } else {
                            let m = sampler.sample(x, y, z).mat();
                            m == Mat::Leaf || occludes_face(m)
                        }
                    };
                    let ix = lx0 as i32;
                    let iy = ly0 as i32;
                    let iz = lz0 as i32;
                    let mut buried = true;
                    'check_buried: for a in 0..2 {
                        for b in 0..2 {
                            if !covered_at(ix - 1, iy + a, iz + b, &mut sampler)
                                || !covered_at(ix + 2, iy + a, iz + b, &mut sampler)
                                || !covered_at(ix + a, iy - 1, iz + b, &mut sampler)
                                || !covered_at(ix + a, iy + 2, iz + b, &mut sampler)
                                || !covered_at(ix + a, iy + b, iz - 1, &mut sampler)
                                || !covered_at(ix + a, iy + b, iz + 2, &mut sampler)
                            {
                                buried = false;
                                break 'check_buried;
                            }
                        }
                    }
                    if buried {
                        core16[by][bz][bx] = true;
                        core_col[by][bz][bx] = ch.get(lx0, ly0, lz0).linear_rgb() * 0.72;
                    }
                }
            }
        }
        // Greedy-merge exposed faces of the interior shadow core into `solid`
        let mut cmask = [None::<[u8; 3]>; 16 * 16];
        for fi in 0..6usize {
            let face = &FACES[fi];
            for d in 0..16i32 {
                let mut any_in = false;
                for v in 0..16i32 {
                    for u in 0..16i32 {
                        let local = slice_to_local_16(fi, d, u, v);
                        if !core16[local.y as usize][local.z as usize][local.x as usize] {
                            cmask[(v * 16 + u) as usize] = None;
                            continue;
                        }
                        let nb = local + face.normal;
                        if (0..16).contains(&nb.x)
                            && (0..16).contains(&nb.y)
                            && (0..16).contains(&nb.z)
                            && core16[nb.y as usize][nb.z as usize][nb.x as usize]
                        {
                            cmask[(v * 16 + u) as usize] = None;
                            continue;
                        }
                        let c = core_col[local.y as usize][local.z as usize][local.x as usize];
                        let to_u8 = |x: f32| ((x.clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0) as u8) & 0xE0;
                        cmask[(v * 16 + u) as usize] = Some([to_u8(c.x), to_u8(c.y), to_u8(c.z)]);
                        any_in = true;
                    }
                }
                if !any_in {
                    continue;
                }
                for v0 in 0..16i32 {
                    let mut u0 = 0;
                    while u0 < 16 {
                        let Some(rgb) = cmask[(v0 * 16 + u0) as usize] else {
                            u0 += 1;
                            continue;
                        };
                        let mut w = 1;
                        while u0 + w < 16 && cmask[(v0 * 16 + u0 + w) as usize] == Some(rgb) {
                            w += 1;
                        }
                        let mut h = 1;
                        'grow_c: while v0 + h < 16 {
                            for du in 0..w {
                                if cmask[((v0 + h) * 16 + u0 + du) as usize] != Some(rgb) {
                                    break 'grow_c;
                                }
                            }
                            h += 1;
                        }
                        push_merged_quad_16(&mut solid, fi, d, u0, v0, w, h, FaceKey { rgb, ao: [3; 4], relief: 0 });
                        for dv in 0..h {
                            for du in 0..w {
                                cmask[((v0 + dv) * 16 + u0 + du) as usize] = None;
                            }
                        }
                        u0 += w;
                    }
                }
            }
        }
        // Cull interior leaves buried strictly inside the opaque inner core
        for by in 0..16usize {
            for bz in 0..16usize {
                for bx in 0..16usize {
                    if !core16[by][bz][bx] {
                        continue;
                    }
                    let mask2 = 0x3u32 << (bx * 2);
                    leaf_occ[by * 2][bz * 2] &= !mask2;
                    leaf_occ[by * 2][bz * 2 + 1] &= !mask2;
                    leaf_occ[by * 2 + 1][bz * 2] &= !mask2;
                    leaf_occ[by * 2 + 1][bz * 2 + 1] &= !mask2;
                }
            }
        }
    }

    // 1c. Greedy-merged lacy outer micro-voxel leaves into the NotShadowCaster foliage mesh!
    if any_leaf {
        let mut lmask = [None::<[u8; 3]>; 32 * 32];
        for fi in 0..6usize {
            let face = &FACES[fi];
            for d in 0..CS_I {
                let mut any_in_slice = false;
                for v in 0..CS_I {
                    for u in 0..CS_I {
                        let local = slice_to_local(fi, d, u, v);
                        if (leaf_occ[local.y as usize][local.z as usize] & (1u32 << (local.x as u32))) == 0 {
                            lmask[(v * 32 + u) as usize] = None;
                            continue;
                        }
                        let nb = local + face.normal;
                        let nb_hidden = if (0..CS_I).contains(&nb.x) && (0..CS_I).contains(&nb.y) && (0..CS_I).contains(&nb.z) {
                            let bit = 1u32 << (nb.x as u32);
                            ((occ[nb.y as usize][nb.z as usize] | leaf_occ[nb.y as usize][nb.z as usize]) & bit) != 0
                                || core16[(nb.y / 2) as usize][(nb.z / 2) as usize][(nb.x / 2) as usize]
                        } else {
                            let nm = sampler.sample(nb.x, nb.y, nb.z).mat();
                            nm == Mat::Leaf || occludes_face(nm)
                        };
                        if nb_hidden {
                            lmask[(v * 32 + u) as usize] = None;
                            continue;
                        }
                        let [r, g, b] = ch.get(local.x as usize, local.y as usize, local.z as usize).rgb_u8();
                        // 8-step painterly foliage color bands so adjacent leaf voxels greedy-merge much more cleanly
                        lmask[(v * 32 + u) as usize] = Some([r & 0xE0, g & 0xE0, b & 0xE0]);
                        let key = FaceKey { rgb: [r & 0xE0, g & 0xE0, b & 0xE0], ao: [3; 4], relief: LEAF_RELIEF };
                        let from = grass.pos.len();
                        // sprigs along the crown's edges, where they show against the sky
                        let edge = [face.u, -face.u, face.v, -face.v].iter().any(|&d| {
                            let n = local + d;
                            if (0..CS_I).contains(&n.x) && (0..CS_I).contains(&n.y) && (0..CS_I).contains(&n.z) {
                                ((occ[n.y as usize][n.z as usize] | leaf_occ[n.y as usize][n.z as usize]) & (1u32 << (n.x as u32))) == 0
                                    && !core16[(n.y / 2) as usize][(n.z / 2) as usize][(n.x / 2) as usize]
                            } else {
                                let nm = sampler.sample(n.x, n.y, n.z).mat();
                                nm != Mat::Leaf && !occludes_face(nm)
                            }
                        });
                        if edge {
                            push_nubs(&mut grass, fi, local, coord * CS_I + local, key, 2, 55, SPRIG_BITS);
                        }
                        grass.sway(from, 0.0, 1.0, LEAF_SWAY, LEAF_SWAY);
                        any_in_slice = true;
                    }
                }
                if !any_in_slice {
                    continue;
                }
                for v0 in 0..CS_I {
                    let mut u0 = 0;
                    while u0 < CS_I {
                        let Some(rgb) = lmask[(v0 * 32 + u0) as usize] else {
                            u0 += 1;
                            continue;
                        };
                        let mut w = 1;
                        while u0 + w < CS_I && lmask[(v0 * 32 + u0 + w) as usize] == Some(rgb) {
                            w += 1;
                        }
                        let mut h = 1;
                        'grow_lh: while v0 + h < CS_I {
                            for du in 0..w {
                                if lmask[((v0 + h) * 32 + u0 + du) as usize] != Some(rgb) {
                                    break 'grow_lh;
                                }
                            }
                            h += 1;
                        }
                        let key = FaceKey { rgb, ao: [3, 3, 3, 3], relief: LEAF_RELIEF };
                        let from = grass.pos.len();
                        push_merged_quad(&mut grass, fi, d, u0, v0, w, h, key);
                        grass.sway(from, 0.0, 1.0, LEAF_SWAY, LEAF_SWAY);
                        for dv in 0..h {
                            for du in 0..w {
                                lmask[((v0 + dv) * 32 + u0 + du) as usize] = None;
                            }
                        }
                        u0 += w;
                    }
                }
            }
        }
    }

    // 1. Greedy-merged opaque solid faces across all 6 directions with exact 4-corner AO
    let skin = GroundSkin::new(&mut sampler, false);
    let mut mask = [None::<FaceKey>; 32 * 32];
    for fi in 0..6usize {
        let face = &FACES[fi];
        for d in 0..CS_I {
            let mut any_in_slice = false;
            for v in 0..CS_I {
                for u in 0..CS_I {
                    let local = slice_to_local(fi, d, u, v);
                    // Quick occupancy bit check before touching chunk voxel data
                    if (occ[local.y as usize][local.z as usize] & (1u32 << (local.x as u32))) == 0 {
                        mask[(v * 32 + u) as usize] = None;
                        continue;
                    }
                    let nb = local + face.normal;
                    let nb_occ = if (0..CS_I).contains(&nb.x) && (0..CS_I).contains(&nb.y) && (0..CS_I).contains(&nb.z) {
                        (occ[nb.y as usize][nb.z as usize] & (1u32 << (nb.x as u32))) != 0
                    } else {
                        occludes_face(sampler.sample(nb.x, nb.y, nb.z).mat())
                    };
                    if nb_occ {
                        mask[(v * 32 + u) as usize] = None;
                        continue;
                    }
                    let vox = ch.get(local.x as usize, local.y as usize, local.z as usize);
                    let ao = compute_ao_levels(local, face, |p| {
                        if skin.is_land(p) {
                            false
                        } else if (0..CS_I).contains(&p.x) && (0..CS_I).contains(&p.y) && (0..CS_I).contains(&p.z) {
                            (occ[p.y as usize][p.z as usize] & (1u32 << (p.x as u32))) != 0
                        } else {
                            occludes_face(sampler.sample(p.x, p.y, p.z).mat())
                        }
                    });
                    if skin.emit_face(&mut solid, fi, local, ao) {
                        // short sward on every bit of open turf, so the lawn is made of grass too
                        if fi == 2 && grass_lod >= 2 && vox.mat() == Mat::GrassTurf && sampler.sample(local.x, local.y + 1, local.z).mat() == Mat::Air {
                            let g = coord * CS_I + local;
                            let seed = terrain::pcg(terrain::pcg(g.x as u32 ^ 0x51ed) ^ (g.z as u32).wrapping_mul(0x85eb_ca6b));
                            let corner = Vec3::new(local.x as f32, local.y as f32 + 1.0, local.z as f32) * VOX
                                + Vec3::Y * skin.lift(local.x, local.y + 1, local.z);
                            let c = skin.block_colour(local.x, local.z);
                            // here and there, so the ground's own blocks still show between
                            if seed % 100 < if grass_lod == 3 { 55 } else { 22 } {
                                let tall = if seed % 7 < 2 { 2.0 } else { 1.0 } * BIT;
                                push_tuft(&mut grass, corner, tall, c * 1.10, c * 1.12, seed, 1, grass_lod < 3 && !small_cubes());
                            }
                        }
                        mask[(v * 32 + u) as usize] = None;
                        continue;
                    }
                    let key = FaceKey::new(vox, ao);
                    if grass_lod == 3 && (2..=4).contains(&key.relief) {
                        push_nubs(&mut grass, fi, local, coord * CS_I + local, key, 1, 38, 1);
                    }
                    mask[(v * 32 + u) as usize] = Some(key);
                    any_in_slice = true;
                }
            }

            if !any_in_slice {
                continue;
            }

            // 2D greedy rectangle sweep over this 32×32 slice
            for v0 in 0..CS_I {
                let mut u0 = 0;
                while u0 < CS_I {
                    let Some(key) = mask[(v0 * 32 + u0) as usize] else {
                        u0 += 1;
                        continue;
                    };
                    let mut w = 1;
                    if key.mergeable_u() {
                        while u0 + w < CS_I && mask[(v0 * 32 + u0 + w) as usize] == Some(key) {
                            w += 1;
                        }
                    }
                    let mut h = 1;
                    if key.mergeable_v() {
                        'grow_h: while v0 + h < CS_I {
                            for du in 0..w {
                                if mask[((v0 + h) * 32 + u0 + du) as usize] != Some(key) {
                                    break 'grow_h;
                                }
                            }
                            h += 1;
                        }
                    }
                    push_merged_quad(&mut solid, fi, d, u0, v0, w, h, key);
                    for dv in 0..h {
                        for du in 0..w {
                            mask[((v0 + dv) * 32 + u0 + du) as usize] = None;
                        }
                    }
                    u0 += w;
                }
            }
        }
    }

    // 2. Non-solid specials: GrassBlade & Wildflower (near chunks only, NotShadowCaster) + Water + Glass
    if any_non_solid_special {
        let mut water_top_mask = [None::<[u8; 3]>; 32 * 32];
        for ly in 0..CS_I {
            let uly = ly as usize;
            let mut any_water_top = false;
            for lz in 0..CS_I {
                let ulz = lz as usize;
                let mut non_occ = !(occ[uly][ulz] | leaf_occ[uly][ulz]);
                while non_occ != 0 {
                    let lx = non_occ.trailing_zeros() as i32;
                    non_occ &= non_occ - 1;
                    let vox = ch.get(lx as usize, uly, ulz);
                    let mat = vox.mat();
                    if mat == Mat::Air {
                        continue;
                    }
                    let local = IVec3::new(lx, ly, lz);

                    if matches!(mat, Mat::GrassBlade | Mat::Wildflower) {
                        if grass_lod == 0 {
                            continue;
                        }
                        let global = coord * CS_I + local;
                        // Column-stable hash so stacked blades thin out together without floating tips
                        let col_h = terrain::pcg(
                            terrain::pcg(global.x as u32) ^ (global.z as u32).wrapping_mul(0x85eb_ca6b),
                        );
                        let keep_r = (col_h >> 8) as f32 / 16_777_216.0;
                        let width_boost: f32 = match grass_lod {
                            3 => 1.0,
                            2 => {
                                if mat == Mat::GrassBlade && keep_r > 0.30 {
                                    continue;
                                }
                                1.28
                            }
                            _ => {
                                // At outer ring (36-48 m), green blades blend into turf while wildflowers read as Monet colour dabs
                                if mat == Mat::GrassBlade {
                                    continue;
                                }
                                if mat == Mat::Wildflower && keep_r > 0.50 {
                                    continue;
                                }
                                1.45
                            }
                        };
                        let base_col = vox.linear_rgb();
                        let h0 = terrain::pcg(
                            terrain::pcg(global.x as u32)
                                ^ (global.y as u32).wrapping_mul(0x9e37_79b9)
                                ^ (global.z as u32).wrapping_mul(0x85eb_ca6b),
                        );
                        let h1 = terrain::pcg(h0 ^ 0x9e37_79b9);
                        let h2 = terrain::pcg(h1 ^ 0x85eb_ca6b);
                        let jx = ((h0 >> 8) as f32 / 16_777_216.0 * 2.0 - 1.0) * 0.12 * VOX;
                        let jz = ((h1 >> 8) as f32 / 16_777_216.0 * 2.0 - 1.0) * 0.12 * VOX;
                        let h_var = (h2 >> 8) as f32 / 16_777_216.0;
                        let below = sampler.sample(lx, ly - 1, lz).mat();
                        let above = sampler.sample(lx, ly + 1, lz);
                        // meadow grass left hanging where the ground beneath it was dug away
                        let dug = GroundSkin::at(lx, lz);
                        if skin.any && !skin.soft[dug] && (1..=4).contains(&(ly - skin.top[dug])) {
                            let mut foot = ly - 1;
                            while foot > skin.top[dug] && matches!(sampler.sample(lx, foot, lz).mat(), Mat::GrassBlade | Mat::Wildflower) {
                                foot -= 1;
                            }
                            if sampler.sample(lx, foot, lz).mat() == Mat::Air {
                                continue;
                            }
                        }
                        let lift = skin.lift(lx, ly, lz);
                        let corner = Vec3::new(lx as f32, ly as f32, lz as f32) * VOX + Vec3::Y * lift;
                        if mat == Mat::GrassBlade && below == Mat::GrassBlade {
                            // part of a taller tuft: drawn whole from its root, if that stands on the ground
                            let mut foot = ly - 2;
                            while foot > ly - 5 && sampler.sample(lx, foot, lz).mat() == Mat::GrassBlade {
                                foot -= 1;
                            }
                            if occludes_face(sampler.sample(lx, foot, lz).mat()) {
                                continue;
                            }
                        } else if mat == Mat::GrassBlade && occludes_face(below) {
                            let (mut n, mut tip) = (1, vox);
                            while n < 4 {
                                let v = sampler.sample(lx, ly + n, lz);
                                if v.mat() != Mat::GrassBlade {
                                    break;
                                }
                                (n, tip) = (n + 1, v);
                            }
                            let blooms = sampler.sample(lx, ly + n, lz).mat() == Mat::Wildflower;
                            let tall = (n as f32 + 0.15 + 0.4 * h_var) * VOX;
                            // stalks keep their width however far off they stand
                            let coarse = grass_lod < 3 && !small_cubes();
                            if blooms {
                                // a square stem up to the flower, with a leaf or two at its foot
                                let stem = corner + stem_bit(h0);
                                let top = stem + Vec3::new(BIT, n as f32 * VOX + BIT, BIT);
                                let from = grass.pos.len();
                                grass.push_block(stem, top, base_col * 0.75, base_col);
                                grass.sway(from, corner.y, corner.y + STALK, 0.0, 1.0);
                                if !coarse {
                                    push_leaves(&mut grass, corner, base_col, h0);
                                }
                            } else {
                                push_tuft(&mut grass, corner, tall, base_col, tip.linear_rgb(), h0, 3, coarse);
                            }
                            continue;
                        } else if mat == Mat::Wildflower && above.mat() != Mat::Wildflower && (below == Mat::GrassBlade || skin.is_land(local - IVec3::Y)) {
                            // the head sits where its own stem ends: use the root's jitter, not this voxel's
                            let mut root = global;
                            while root.y > global.y - 4 && sampler.sample(lx, ly - 1 - (global.y - root.y), lz).mat() == Mat::GrassBlade {
                                root.y -= 1;
                            }
                            let j0 = terrain::pcg(
                                terrain::pcg(root.x as u32) ^ (root.y as u32).wrapping_mul(0x9e37_79b9) ^ (root.z as u32).wrapping_mul(0x85eb_ca6b),
                            );
                            let stem = corner + stem_bit(j0);
                            let from = grass.pos.len();
                            if root == global {
                                // straight out of the ground
                                grass.push_block(stem, stem + Vec3::splat(BIT), Vec3::new(0.02, 0.16, 0.02), Vec3::new(0.03, 0.22, 0.03));
                            }
                            push_blossom(&mut grass, stem + Vec3::Y * BIT, base_col, below == Mat::ForestHumus, grass_lod < 3);
                            // nods with the top of its own stem
                            let nod = (((global.y - root.y) as f32 + 0.25) * VOX / STALK).min(1.0);
                            grass.sway(from, 0.0, 1.0, nod, nod);
                            continue;
                        }
                        let has_above = matches!(
                            sampler.sample(lx, ly + 1, lz).mat(),
                            Mat::GrassBlade | Mat::Wildflower
                        );

                        let (width, height) = if mat == Mat::GrassBlade {
                            let h = if has_above { 1.0 * VOX } else { (0.48 + 0.38 * h_var) * VOX };
                            ((0.68 * width_boost).min(0.96) * VOX, h)
                        } else {
                            ((0.58 * width_boost).min(0.88) * VOX, (0.58 + 0.22 * h_var) * VOX)
                        };
                        let hw = width * 0.5;
                        let cx = (lx as f32 + 0.5) * VOX + jx;
                        let cz = (lz as f32 + 0.5) * VOX + jz;
                        let y0 = ly as f32 * VOX + lift;
                        let min = Vec3::new(cx - hw, y0, cz - hw);
                        let max = Vec3::new(cx + hw, y0 + height, cz + hw);

                        // Skip -Y bottom face always (blades sit on turf); cull +Y if another blade/block sits above
                        for face in &FACES {
                            if face.normal == IVec3::NEG_Y {
                                continue;
                            }
                            if face.normal == IVec3::Y && has_above {
                                continue;
                            }
                            let mut colors = [[0.0f32; 4]; 4];
                            for (i, &(su, sv)) in CORNERS.iter().enumerate() {
                                let dir = face.normal + face.u * su + face.v * sv;
                                let tip_or_base = if dir.y > 0 {
                                    if face.normal == IVec3::Y { 1.16 } else { 1.08 }
                                } else {
                                    0.92
                                };
                                colors[i] = (base_col * (face.shade * tip_or_base)).extend(1.0).to_array();
                            }
                            grass.push_quad(face, min, max, colors, false);
                        }
                    } else if mat == Mat::Water {
                        let above_mat = sampler.sample(lx, ly + 1, lz).mat();
                        let top_open = above_mat != Mat::Water && !occludes_face(above_mat);
                        if top_open {
                            // Queue top surface into 2D greedy water slice (quantize water colour cleanly so whole river merges!)
                            let [r, g, b] = vox.rgb_u8();
                            water_top_mask[(lz * 32 + lx) as usize] = Some([r & 0xE0, g & 0xE0, b & 0xE0]);
                            any_water_top = true;
                        }
                        let y1 = if above_mat == Mat::Water {
                            (ly + 1) as f32 * VOX
                        } else {
                            (ly as f32 + 0.84) * VOX
                        };
                        let min = local.as_vec3() * VOX;
                        let max = Vec3::new((lx + 1) as f32 * VOX, y1, (lz + 1) as f32 * VOX);
                        let col = vox.linear_rgb().extend(0.82).to_array();
                        let colors = [col; 4];

                        for face in &FACES {
                            if face.normal == IVec3::Y {
                                continue;
                            }
                            let nb = local + face.normal;
                            let nb_mat = sampler.sample(nb.x, nb.y, nb.z).mat();
                            if matches!(nb_mat, Mat::Air | Mat::GrassBlade | Mat::Wildflower) {
                                water.push_quad(face, min, max, colors, false);
                            }
                        }
                    } else if mat == Mat::Glass {
                        let base_col = if vox.rgb_u8() == [0, 0, 0] {
                            GLASS_TINT
                        } else {
                            vox.linear_rgb().lerp(GLASS_TINT, 0.35)
                        };
                        let min = local.as_vec3() * VOX;
                        let max = (local + IVec3::ONE).as_vec3() * VOX;

                        for face in &FACES {
                            let nb = local + face.normal;
                            let nb_mat = sampler.sample(nb.x, nb.y, nb.z).mat();
                            if nb_mat != Mat::Glass && !occludes_face(nb_mat) {
                                let col = (base_col * face.shade).extend(0.45).to_array();
                                water.push_quad(face, min, max, [col; 4], false);
                            }
                        }
                    }
                }
            }

            // Run the water a little way under the bank, since a block
            // of the bank may sit a little below the water's level.
            if skin.any && coord.y * CS_I + ly == (terrain::WATER_Y * VOX_PER_M - 0.5).floor() as i32 {
                for lz in 0..CS_I {
                    for lx in 0..CS_I {
                        if !skin.is_land(IVec3::new(lx, ly, lz)) {
                            continue;
                        }
                        let near = (-2..=2).flat_map(|dz| (-2..=2).map(move |dx| (dx, dz))).find_map(|(dx, dz)| {
                            let w = sampler.sample(lx + dx, ly, lz + dz);
                            (w.mat() == Mat::Water).then(|| w.rgb_u8())
                        });
                        if let Some([r, g, b]) = near {
                            water_top_mask[(lz * 32 + lx) as usize] = Some([r & 0xE0, g & 0xE0, b & 0xE0]);
                            any_water_top = true;
                        }
                    }
                }
            }

            // Greedy-merge exposed +Y water surface quads on this horizontal layer (100x+ reduction on rivers!)
            if any_water_top {
                let y1 = (ly as f32 + 0.84) * VOX;
                let y0 = ly as f32 * VOX;
                let face = &FACES[2]; // +Y
                for z0 in 0..CS_I {
                    let mut x0 = 0;
                    while x0 < CS_I {
                        let Some(rgb) = water_top_mask[(z0 * 32 + x0) as usize] else {
                            x0 += 1;
                            continue;
                        };
                        let mut w = 1;
                        while x0 + w < CS_I && water_top_mask[(z0 * 32 + x0 + w) as usize] == Some(rgb) {
                            w += 1;
                        }
                        let mut h = 1;
                        'grow_z: while z0 + h < CS_I {
                            for dx in 0..w {
                                if water_top_mask[((z0 + h) * 32 + x0 + dx) as usize] != Some(rgb) {
                                    break 'grow_z;
                                }
                            }
                            h += 1;
                        }
                        let lin = |u: u8| {
                            let x = (u as f32 + 15.0) / 255.0;
                            x * (x * (x * 0.305306011 + 0.682171111) + 0.012522878)
                        };
                        let col = [lin(rgb[0]), lin(rgb[1]), lin(rgb[2]), 0.82];
                        let min = Vec3::new(x0 as f32 * VOX, y0, z0 as f32 * VOX);
                        let max = Vec3::new((x0 + w) as f32 * VOX, y1, (z0 + h) as f32 * VOX);
                        water.push_quad(face, min, max, [col; 4], false);
                        for dz in 0..h {
                            for dx in 0..w {
                                water_top_mask[((z0 + dz) * 32 + x0 + dx) as usize] = None;
                            }
                        }
                        x0 += w;
                    }
                }
            }
        }
    }

    if !casts_shadow {
        solid.extend_from(grass);
        grass = MeshBuf::new();
    }

    ChunkMeshes {
        solid: (!solid.is_empty()).then(|| solid.into_mesh()),
        grass: (!grass.is_empty()).then(|| grass.into_mesh()),
        water: (!water.is_empty()).then(|| water.into_mesh()),
        has_shadow_geo,
        casts_shadow,
    }
}

/// The surface of untouched natural ground: square blocks, loosely laid.
///
/// Where the top of a column is still the land as generated, it is drawn as a flat
/// square-edged block, but not on the rigid voxel lattice: neighbouring columns join
/// into blocks of mixed sizes, each sitting at the true height of the land there, give
/// or take: always a whole number of voxels. Slopes then fall in ragged steps instead of
/// long whole-voxel terraces. Columns that were dug, built on or stamped over are not
/// `soft` and keep their exact voxel shape, and so do the columns right beside them.
/// Every rule depends only on world position, so neighbouring chunks agree.
struct GroundSkin {
    /// per column, `-2..=33` on both axes
    height: [f32; Self::N * Self::N],
    /// chunk-local y of the column's natural top voxel
    top: [i32; Self::N * Self::N],
    soft: [bool; Self::N * Self::N],
    /// the top voxel's linear colour, `None` where its chunk isn't loaded
    colour: [Option<Vec3>; Self::N * Self::N],
    mat: [Mat; Self::N * Self::N],
    /// chunk-local height of the column's block, `-1..=32`
    flat: [f32; Self::N * Self::N],
    origin: IVec3,
    /// LOD 1: every block is one 2x2 cell
    coarse: bool,
    /// world y of the chunk's floor
    y0: f32,
    any: bool,
}

impl GroundSkin {
    const N: usize = 36;

    fn new(sampler: &mut ChunkSampler, coarse: bool) -> Box<Self> {
        let mut g = Box::new(Self {
            height: [0.0; Self::N * Self::N],
            top: [i32::MIN; Self::N * Self::N],
            soft: [false; Self::N * Self::N],
            colour: [None; Self::N * Self::N],
            mat: [Mat::Air; Self::N * Self::N],
            flat: [0.0; Self::N * Self::N],
            origin: sampler.nb.coord * CS_I,
            coarse,
            y0: (sampler.nb.coord.y * CS_I) as f32 * VOX,
            any: false,
        });
        let origin = sampler.nb.coord * CS_I;
        // far above or below the land there is no surface to lay
        let mid = terrain::height(Vec2::new(origin.x as f32 + 16.0, origin.z as f32 + 16.0) * VOX);
        if (mid - (g.y0 + 2.0)).abs() > 12.0 {
            return g;
        }
        for z in -2..34 {
            for x in -2..34 {
                let i = Self::at(x, z);
                let p = Vec2::new((origin.x + x) as f32 + 0.5, (origin.z + z) as f32 + 0.5) * VOX;
                let h = terrain::height(p);
                let top = (h * VOX_PER_M).floor() as i32 - origin.y;
                g.height[i] = h;
                g.top[i] = top;
                g.flat[i] = (top + 1) as f32 * VOX;
                if !(-CS_I..2 * CS_I - 1).contains(&top) {
                    continue;
                }
                let vox = sampler.sample(x, top, z);
                g.mat[i] = vox.mat();
                g.soft[i] = matches!(
                    vox.mat(),
                    Mat::GrassTurf | Mat::Soil | Mat::WetSoil | Mat::TilledSoil | Mat::ForestHumus | Mat::Sand | Mat::Clay | Mat::Stone
                ) && !occludes_face(sampler.sample(x, top + 1, z).mat());
                if g.soft[i] {
                    g.any |= (0..CS_I).contains(&top) || (0..CS_I).contains(&(top + 1));
                    if sampler.is_loaded(x, top, z) {
                        g.colour[i] = Some(vox.linear_rgb());
                    }
                }
            }
        }
        if g.any {
            for z in -1..33 {
                for x in -1..33 {
                    let i = Self::at(x, z);
                    let beside_edge = [(-1, 0), (1, 0), (0, -1), (0, 1)].iter().any(|&(dx, dz)| !g.soft[Self::at(x + dx, z + dz)]);
                    if g.soft[i] && (coarse || !beside_edge) {
                        g.flat[i] = g.block_y(x, z);
                    }
                }
            }
        }
        g
    }

    #[inline]
    fn at(x: i32, z: i32) -> usize {
        ((z + 2) * Self::N as i32 + x + 2) as usize
    }

    /// Is this voxel part of the untouched land (so it is no step, and shades nothing)?
    #[inline]
    fn is_land(&self, p: IVec3) -> bool {
        self.any && (-2..34).contains(&p.x) && (-2..34).contains(&p.z) && {
            let i = Self::at(p.x, p.z);
            self.soft[i] && p.y <= self.top[i]
        }
    }

    /// Are all four columns of this LOD-1 cell (`-1..=16`) untouched land?
    #[inline]
    fn cell_is_land(&self, gx: i32, gz: i32) -> bool {
        self.any && [(0, 0), (1, 0), (0, 1), (1, 1)].iter().all(|&(dx, dz)| self.soft[Self::at(gx * 2 + dx, gz * 2 + dz)])
    }

    /// The block a column belongs to: its lowest corner and its size, in columns.
    fn block(&self, x: i32, z: i32) -> (i32, i32, i32, i32) {
        if self.coarse {
            return (x.div_euclid(2) * 2, z.div_euclid(2) * 2, 2, 2);
        }
        // rows of 2x2 tiles, some shifted by a column, each tile left whole or split
        // into two or four; the rows run the other way in every other patch or so, so
        // that no joint carries on for long
        const PATCH: i32 = 8;
        let (gx, gz) = (x + self.origin.x, z + self.origin.z);
        let (px, pz) = (gx.div_euclid(PATCH), gz.div_euclid(PATCH));
        let turned = Self::roll(px, pz, 0x74d3) & 1 == 1;
        let (a, b) = if turned { (gz, gx) } else { (gx, gz) };
        let row = b.div_euclid(2);
        let shift = (Self::roll(row, px ^ pz, 0x6b1d) & 1) as i32;
        let tile = (a + shift).div_euclid(2);
        let (a0, b0) = (tile * 2 - shift, row * 2);
        let (a0, b0, w, d) = match Self::roll(tile, row, 0x2f3a) % 10 {
            0..=2 => (a0, b0, 2, 2),
            3 | 4 => (a, b0, 1, 2),
            5 | 6 => (a0, b, 2, 1),
            _ => (a, b, 1, 1),
        };
        let (x0, z0, w, d) = if turned { (b0, a0, d, w) } else { (a0, b0, w, d) };
        // a block ends where its patch does
        let (x1, z1) = ((x0 + w).min((px + 1) * PATCH), (z0 + d).min((pz + 1) * PATCH));
        let (x0, z0) = (x0.max(px * PATCH), z0.max(pz * PATCH));
        (x0 - self.origin.x, z0 - self.origin.z, x1 - x0, z1 - z0)
    }

    #[inline]
    fn roll(a: i32, b: i32, salt: u32) -> u32 {
        terrain::pcg(terrain::pcg(a as u32 ^ salt) ^ (b as u32).wrapping_mul(0x85eb_ca6b)) >> 8
    }

    /// Chunk-local height of a column's block: the land's own, to a whole voxel. Some
    /// blocks round up or down a little early, so that the edge of a step wanders.
    fn block_y(&self, x: i32, z: i32) -> f32 {
        let (x0, z0, w, d) = self.block(x, z);
        let mut sum = 0.0;
        for cz in z0..z0 + d {
            for cx in x0..x0 + w {
                sum += self.height[Self::at(cx, cz)];
            }
        }
        let y = sum / (w * d) as f32 + 0.5 * VOX;
        let nudge = match Self::roll(x0 + self.origin.x, z0 + self.origin.z, 0x91c7) % 8 {
            0 | 1 => -0.2,
            2 | 3 => 0.2,
            _ => 0.0,
        };
        (y / VOX + nudge).round() * VOX - self.y0
    }

    /// One colour for the whole block, drawn a little toward that of the land around it.
    fn block_colour(&self, x: i32, z: i32) -> Vec3 {
        let own = Self::at(x, z);
        let (x0, z0, w, d) = self.block(x, z);
        let (mut sum, mut n) = (Vec3::ZERO, 0.0);
        for cz in z0..z0 + d {
            for cx in x0..x0 + w {
                let i = Self::at(cx, cz);
                if let (Some(c), true) = (self.colour[i], self.mat[i] == self.mat[own]) {
                    sum += c;
                    n += 1.0;
                }
            }
        }
        let c = if n > 0.0 { sum / n } else { Vec3::new(0.06, 0.2, 0.03) };
        c.lerp(self.corner_colour(x, z, 2, c), 0.35)
    }

    #[inline]
    fn normal(&self, x: i32, z: i32) -> Vec3 {
        let a = |x: i32, z: i32| self.height[Self::at(x, z)];
        let dx = (a(x, z) + a(x, z - 1) - a(x - 1, z) - a(x - 1, z - 1)) * 0.5;
        let dz = (a(x, z) + a(x - 1, z) - a(x, z - 1) - a(x - 1, z - 1)) * 0.5;
        Vec3::new(-dx, VOX, -dz).normalize()
    }

    /// Colour at a corner: the mean of the `2r x 2r` columns around it.
    fn corner_colour(&self, x: i32, z: i32, r: i32, fallback: Vec3) -> Vec3 {
        let (mut sum, mut n) = (Vec3::ZERO, 0.0);
        for cz in (z - r).max(-2)..(z + r).min(34) {
            for cx in (x - r).max(-2)..(x + r).min(34) {
                if let Some(c) = self.colour[Self::at(cx, cz)] {
                    sum += c;
                    n += 1.0;
                }
            }
        }
        if n > 0.0 { sum / n } else { fallback }
    }

    /// How far a column's block sits above (or below) its voxel top.
    #[inline]
    fn lift(&self, x: i32, y: i32, z: i32) -> f32 {
        let i = Self::at(x, z);
        if !self.any || !self.soft[i] || !(1..=5).contains(&(y - self.top[i])) {
            return 0.0;
        }
        self.flat[i] - (self.top[i] + 1) as f32 * VOX
    }

    /// If this exposed face of `local` belongs to the land's own blocks, draw what is
    /// needed of it here and return true.
    fn emit_face(&self, buf: &mut MeshBuf, fi: usize, local: IVec3, ao: [u8; 4]) -> bool {
        if !self.is_land(local) {
            return false;
        }
        let n = FACES[fi].normal;
        if n == IVec3::Y && local.y == self.top[Self::at(local.x, local.z)] {
            self.emit_block(buf, local.x, local.z, ao);
            return true;
        }
        // a step down to more land: drawn with the block's top
        let nb = Self::at(local.x + n.x, local.z + n.z);
        n.y == 0 && self.soft[nb] && local.y > self.top[nb]
    }

    /// The flat top of one column (one 2x2 cell when `coarse`), and its sides down to
    /// lower neighbours.
    fn emit_block(&self, buf: &mut MeshBuf, x: i32, z: i32, ao: [u8; 4]) {
        let size = if self.coarse { 2 } else { 1 };
        let y = self.flat[Self::at(x, z)];
        let base = self.block_colour(x, z);
        let corners = CORNERS.map(|(su, sv)| {
            let c = (FACES[2].u * su + FACES[2].v * sv).max(IVec3::ZERO) * size;
            IVec3::new(x + c.x, 0, z + c.z)
        });
        let pos = corners.map(|c| Vec3::new(c.x as f32 * VOX, y, c.z as f32 * VOX));
        let nrm = corners.map(|c| self.normal(c.x, c.z));
        let alpha = 1.0 + 2.0 * relief(self.mat[Self::at(x, z)]) as f32;
        let col = ao.map(|a| (base * AO_LUT[a as usize]).extend(alpha).to_array());
        buf.push_free_quad(pos, nrm, col, ao[0] + ao[2] < ao[1] + ao[3]);

        for face in FACES.iter().filter(|f| f.normal.y == 0) {
            let (nx, nz) = (x + face.normal.x * size, z + face.normal.z * size);
            let nb_soft = if self.coarse { self.cell_is_land(nx.div_euclid(2), nz.div_euclid(2)) } else { self.soft[Self::at(nx, nz)] };
            let mut foot = if nb_soft {
                self.flat[Self::at(nx.clamp(-1, 32), nz.clamp(-1, 32))].min(y)
            } else if self.coarse {
                y - 2.0 * VOX
            } else {
                // beside dug or built ground: whole voxels, drawn by the mesher itself
                continue;
            };
            if !(0..CS_I).contains(&nx) || !(0..CS_I).contains(&nz) {
                // the next chunk may be drawn at the other detail level
                foot -= 0.75 * VOX;
            }
            if y - foot < 1e-4 {
                continue;
            }
            // a cliff: a lip of turf, then the bare rock behind it, in courses
            const LIP: f32 = 1.5 * VOX;
            const COURSE: f32 = 2.0 * VOX;
            if y - foot > 3.5 * VOX {
                let at = (self.origin + IVec3::new(x, 0, z)).as_vec3() * VOX + Vec3::new(0.5, 0.0, 0.5) * size as f32 * VOX;
                let mut top = y - LIP;
                let lip = top;
                while top > foot + 1e-4 {
                    let low = (((top + self.y0) / COURSE - 1e-3).floor() * COURSE - self.y0).max(foot);
                    let rock = crate::voxel_world::rock_colour(Vec3::new(at.x, self.y0 + (top + low) * 0.5, at.z));
                    // darker toward the foot, where less sky reaches
                    let k = face.shade * (0.78 + 0.22 * ((low - foot) / (8.0 * VOX)).min(1.0));
                    let (min, max) = (Vec3::new(x as f32 * VOX, low, z as f32 * VOX), Vec3::new((x + size) as f32 * VOX, top, (z + size) as f32 * VOX));
                    buf.push_quad(face, min, max, [(rock * k).extend(9.0).to_array(); 4], false);
                    top = low;
                }
                foot = lip;
            }
            let min = Vec3::new(x as f32 * VOX, foot, z as f32 * VOX);
            let max = Vec3::new((x + size) as f32 * VOX, y, (z + size) as f32 * VOX);
            let shade = |k: f32| (base * (face.shade * k)).extend(alpha).to_array();
            let from = buf.nrm.len();
            buf.push_quad(face, min, max, [shade(0.84), shade(0.84), shade(1.0), shade(1.0)], false);
            // a low step takes some of the light of the ground around it, so the joints
            // stay quiet; a tall one is a proper wall
            let low = 1.0 - ((y - foot) / VOX - 0.5).clamp(0.0, 1.0);
            let n = (face.normal.as_vec3() + Vec3::Y * (0.7 * low)).normalize().to_array();
            buf.nrm[from..].fill(n);
        }
    }
}

/// The small cubes that grass and flowers are built of: a quarter voxel. Every plant keeps to the `4 x 4` bits of its
/// own column, so neighbours never share a face.
const BIT: f32 = 0.25 * VOX;

/// Where in its column a flower's stem stands: one of the middle four bits, so that a
/// head three bits wide still fits.
fn stem_bit(seed: u32) -> Vec3 {
    Vec3::new((1 + (seed >> 9 & 1)) as f32, 0.0, (1 + (seed >> 17 & 1)) as f32) * BIT
}

/// A tuft of square stalks of uneven height standing in the column whose ground corner
/// is `corner`. Tall stalks step one bit sideways on the way up. `coarse` stalks are
/// twice as thick and straight, for the middle distance.
#[allow(clippy::too_many_arguments)]
fn push_tuft(buf: &mut MeshBuf, corner: Vec3, height: f32, base: Vec3, tip: Vec3, seed: u32, stalks: u32, coarse: bool) {
    let from = buf.pos.len();
    let mut h = seed;
    let mut rnd = |n: u32| {
        h = terrain::pcg(h ^ 0x9e37_79b9);
        (h >> 8) % n
    };
    let (side, thick) = if coarse { (2i32, 2.0 * BIT) } else { (4i32, BIT) };
    let mut used = 0u16;
    let bits = (height / BIT).round().max(1.0) as u32;
    for k in 0..stalks {
        let (mut x, mut z) = (rnd(side as u32) as i32, rnd(side as u32) as i32);
        while used >> (z * side + x) & 1 == 1 {
            x += 1;
            if x == side {
                (x, z) = (0, (z + 1) % side);
            }
        }
        used |= 1 << (z * side + x);
        // the first stalk stands full height, the rest anywhere from half of it
        let tall = if k == 0 { bits } else { (bits / 2 + rnd(bits / 2 + 1)).max(1) };
        let tint = 0.90 + 0.05 * rnd(5) as f32;
        let foot = base * (0.74 * tint);
        let end = tip * (1.10 * tint);
        let at = |x: i32, y: u32, z: i32| corner + Vec3::new(x as f32 * thick, y as f32 * BIT, z as f32 * thick);
        let size = Vec3::new(thick, 0.0, thick);
        let (bx, bz) = [(1, 0), (-1, 0), (0, 1), (0, -1)][rnd(4) as usize];
        let (bx, bz) = (x + bx, z + bz);
        let free = (0..side).contains(&bx) && (0..side).contains(&bz) && used >> (bz * side + bx) & 1 == 0;
        if !coarse && tall >= 4 && free {
            used |= 1 << (bz * side + bx);
            let knee = tall / 2 + rnd(tall / 4 + 1);
            let mid = foot.lerp(end, 0.6);
            buf.push_block(at(x, 0, z), at(x, knee, z) + size, foot, mid);
            buf.push_block(at(bx, knee - 1, bz), at(bx, tall, bz) + size, mid, end);
        } else {
            buf.push_block(at(x, 0, z), at(x, tall, z) + size, foot, end);
        }
    }
    buf.sway(from, corner.y, corner.y + STALK, 0.0, 1.0);
}

/// The longest a leaf sprig grows out of its voxel, in bits.
const SPRIG_BITS: i32 = 3;

/// Small cubes standing up to `tall` bits proud of a voxel's face, at most `most` of them,
/// each there `chance` times in a hundred: they break up the straight outlines of near things.
#[allow(clippy::too_many_arguments)]
fn push_nubs(buf: &mut MeshBuf, fi: usize, local: IVec3, global: IVec3, key: FaceKey, most: u32, chance: u32, tall: i32) {
    if !small_cubes() {
        return;
    }
    let face = &FACES[fi];
    let alpha = 1.0 + 2.0 * key.relief as f32;
    let mut h = terrain::pcg(terrain::pcg(global.x as u32 ^ (fi as u32) << 24) ^ (global.y as u32).wrapping_mul(0x9e37_79b9) ^ (global.z as u32).wrapping_mul(0x85eb_ca6b));
    let mut rnd = |n: u32| {
        h = terrain::pcg(h ^ 0x9e37_79b9);
        (h >> 8) % n
    };
    for _ in 0..most {
        if rnd(100) >= chance {
            continue;
        }
        // one to two bits either way, inside the voxel's own face; bark runs upward
        let (w, t) = (1 + rnd(2) as i32, if key.relief == 2 && fi != 2 && fi != 3 { 2 + rnd(3) as i32 } else { 1 + rnd(2) as i32 });
        let (u, v) = (rnd((5 - w) as u32) as i32, rnd((5 - t) as u32) as i32);
        let corner = local * 4 + face.normal.max(IVec3::ZERO) * 4;
        let (ua, va) = (face.u.abs(), face.v.abs());
        let long = 1 + rnd(tall as u32) as i32;
        let out = if face.normal.max_element() > 0 { IVec3::ZERO } else { face.normal * long };
        let min = corner + ua * u + va * v + out;
        let max = min + ua * w + va * t + face.normal.abs() * long;
        let tone = key.linear_rgb() * (0.92 + 0.05 * rnd(5) as f32);
        for f in FACES.iter().filter(|f| f.normal != -face.normal) {
            let lit = if f.normal == face.normal { 1.05 } else { 0.90 };
            buf.push_quad(f, min.as_vec3() * BIT, max.as_vec3() * BIT, [(tone * (f.shade * lit)).extend(alpha).to_array(); 4], false);
        }
    }
}

/// Two low leaves on opposite sides of a flower's stem.
fn push_leaves(buf: &mut MeshBuf, corner: Vec3, colour: Vec3, seed: u32) {
    let from = buf.pos.len();
    let stem = corner + stem_bit(seed);
    let along = if seed >> 25 & 1 == 1 { Vec3::X } else { Vec3::Z };
    for (dir, y) in [(1.0, 1.0), (-1.0, 2.0)] {
        let min = stem + (along * dir + Vec3::Y * y) * BIT;
        buf.push_block(min, min + Vec3::splat(BIT), colour * 0.85, colour * 1.05);
    }
    buf.sway(from, corner.y, corner.y + STALK, 0.0, 1.0);
}

/// A flower head of small cubes on top of the stem bit whose upper corner is `at`. The
/// colour decides the kind: lavender grows in spires, poppies are broad with a dark eye,
/// marigolds are domed, and the rest are crosses of four petals round a golden eye.
/// On the forest floor it is a toadstool.
fn push_blossom(buf: &mut MeshBuf, at: Vec3, petal: Vec3, toadstool: bool, coarse: bool) {
    // a block from bit `a` to bit `b`, counted from the stem
    let mut put = |a: [i32; 3], b: [i32; 3], c: Vec3| {
        let v = |p: [i32; 3]| at + IVec3::from_array(p).as_vec3() * BIT;
        buf.push_block(v(a), v(b), c * 0.90, c * 1.06);
    };
    let (r, g, b) = (petal.x, petal.y, petal.z);
    let gold = Vec3::new(0.95, 0.55, 0.05);
    let dark = Vec3::new(0.05, 0.03, 0.03);
    if toadstool {
        put([0, 0, 0], [1, 1, 1], Vec3::new(0.75, 0.66, 0.50));
        put([-1, 1, -1], [2, 2, 2], petal);
        put([0, 2, 0], [1, 3, 1], petal);
    } else if b > r && r > g {
        // lavender
        put([0, 0, 0], [1, 4, 1], petal);
        put([-1, 0, 0], [2, 1, 1], petal * 0.85);
        put([0, 2, -1], [1, 3, 2], petal * 0.95);
    } else if coarse {
        put([-1, 0, -1], [2, 1, 2], petal);
        put([0, 1, 0], [1, 2, 1], if g < 0.3 * r && b < 0.3 * r { dark } else { gold });
    } else if g < 0.3 * r && b < 0.3 * r {
        // poppy
        put([-1, 0, -1], [2, 1, 2], petal);
        put([0, 1, 0], [1, 2, 1], dark);
    } else if b < 0.2 * r {
        // marigold, buttercup
        put([-1, 0, -1], [2, 1, 2], petal * 0.90);
        put([-1, 1, 0], [2, 2, 1], petal);
        put([0, 1, -1], [1, 2, 2], petal);
    } else {
        put([-1, 0, 0], [2, 1, 1], petal);
        put([0, 0, -1], [1, 1, 2], petal);
        put([0, 1, 0], [1, 2, 1], gold);
    }
}

/// Macro-voxel `16 × 16 × 16` (`0.25 m`) chunk mesher for mid/far live chunks (`> 26 m`).
/// Downsamples each `2×2×2` micro-voxel cell to cut vertex/triangle counts 4–8× while
/// preserving crisp voxel blockiness, painterly colour variation, wildflowers, and tree shadows.
fn mesh_chunk_lod1(
    ch: &ChunkNeighborhood,
    grass_lod: u8,
    allow_shadow: bool,
    always_shadow: bool,
) -> ChunkMeshes {
    let coord = ch.coord;
    let mut sampler = ChunkSampler::new(ch);
    let mut solid = MeshBuf::new();
    let mut grass = MeshBuf::new();
    let mut water = MeshBuf::new();

    let mut occ = [[0u16; 16]; 16];
    let mut leaf_occ = [[0u16; 16]; 16];
    let mut solid_rgb = [[[[0u8; 3]; 16]; 16]; 16];
    let mut leaf_rgb = [[[[0u8; 3]; 16]; 16]; 16];
    let mut water_cells = [[0u16; 16]; 16];
    let mut water_hi = [[0u16; 16]; 16];
    let mut water_rgb = [[[[0u8; 3]; 16]; 16]; 16];
    let mut solid_relief = [[[0u8; 16]; 16]; 16];
    let mut any_solid = false;
    let mut any_leaf = false;
    let mut any_water = false;
    let mut any_glass = false;
    let mut any_flower_or_blade = false;
    let mut any_structural = coord.y >= 1;
    let mut min_top_y = 16i32;
    let mut max_top_y = -1i32;

    for gy in 0..16usize {
        let ly0 = gy * 2;
        for gz in 0..16usize {
            let lz0 = gz * 2;
            let mut sbits = 0u16;
            let mut lbits = 0u16;
            let mut wbits = 0u16;
            let mut whibits = 0u16;
            for gx in 0..16usize {
                let lx0 = gx * 2;
                let mut s_cnt = 0u32;
                let mut s_struct = false;
                let mut s_r = 0u32;
                let mut s_g = 0u32;
                let mut s_b = 0u32;
                let mut l_cnt = 0u32;
                let mut l_r = 0u32;
                let mut l_g = 0u32;
                let mut l_b = 0u32;
                let mut w_cnt = 0u32;
                let mut w_top_hi = false;
                let mut w_r = 0u32;
                let mut w_g = 0u32;
                let mut w_b = 0u32;

                for dy in 0..2usize {
                    for dz in 0..2usize {
                        for dx in 0..2usize {
                            let v = ch.get(lx0 + dx, ly0 + dy, lz0 + dz);
                            let m = v.mat();
                            if m == Mat::Air {
                                continue;
                            }
                            if occludes_face(m) {
                                let [r, g, b] = v.rgb_u8();
                                s_cnt += 1;
                                solid_relief[gy][gz][gx] = relief(m);
                                s_r += r as u32;
                                s_g += g as u32;
                                s_b += b as u32;
                                if is_structural_shadow_caster(m) {
                                    s_struct = true;
                                }
                            } else if m == Mat::Leaf {
                                let [r, g, b] = v.rgb_u8();
                                l_cnt += 1;
                                l_r += r as u32;
                                l_g += g as u32;
                                l_b += b as u32;
                            } else if m == Mat::Water {
                                let [r, g, b] = v.rgb_u8();
                                w_cnt += 1;
                                if dy == 1 {
                                    w_top_hi = true;
                                }
                                w_r += r as u32;
                                w_g += g as u32;
                                w_b += b as u32;
                            } else if m == Mat::Glass {
                                any_glass = true;
                            } else {
                                any_flower_or_blade = true;
                            }
                        }
                    }
                }

                if s_struct {
                    any_structural = true;
                }

                if s_cnt >= 2 || (s_cnt >= 1 && (s_struct || coord.y > 0)) {
                    sbits |= 1u16 << gx;
                    solid_rgb[gy][gz][gx] = [
                        ((s_r / s_cnt) as u8) & 0xE0,
                        ((s_g / s_cnt) as u8) & 0xE0,
                        ((s_b / s_cnt) as u8) & 0xE0,
                    ];
                    any_solid = true;
                } else if l_cnt >= 2 || (l_cnt == 1 && (((gx ^ gy ^ gz ^ (coord.x as usize)) & 1) == 0)) {
                    lbits |= 1u16 << gx;
                    leaf_rgb[gy][gz][gx] = [
                        ((l_r / l_cnt) as u8) & 0xE0,
                        ((l_g / l_cnt) as u8) & 0xE0,
                        ((l_b / l_cnt) as u8) & 0xE0,
                    ];
                    any_leaf = true;
                } else if w_cnt >= 1 {
                    wbits |= 1u16 << gx;
                    if w_top_hi {
                        whibits |= 1u16 << gx;
                    }
                    water_rgb[gy][gz][gx] = [
                        ((w_r / w_cnt) as u8) & 0xF0,
                        ((w_g / w_cnt) as u8) & 0xF0,
                        ((w_b / w_cnt) as u8) & 0xF0,
                    ];
                    any_water = true;
                }
            }
            occ[gy][gz] = sbits;
            leaf_occ[gy][gz] = lbits;
            water_cells[gy][gz] = wbits;
            water_hi[gy][gz] = whibits;
        }
    }

    if !any_structural && coord.y == 0 && any_solid {
        for gz in 0..16usize {
            for gy in (0..16usize).rev() {
                let row = occ[gy][gz];
                if row == 0 {
                    continue;
                }
                let above = if gy + 1 < 16 { occ[gy + 1][gz] } else { 0 };
                if (row & !above) != 0 {
                    let yi = gy as i32;
                    min_top_y = min_top_y.min(yi);
                    max_top_y = max_top_y.max(yi);
                }
            }
        }
    }
    let has_shadow_geo = any_structural || any_leaf || (max_top_y - min_top_y >= 3);
    let casts_shadow = allow_shadow && (always_shadow || has_shadow_geo);

    // Helper: check if all 4 touching micro-voxels on a cross-chunk neighbor boundary are occluded
    let border_occluded = |sampler: &mut ChunkSampler, local: IVec3, normal: IVec3, include_leaf: bool| -> bool {
        let bx = if normal.x > 0 { 32 } else if normal.x < 0 { -1 } else { local.x * 2 };
        let by = if normal.y > 0 { 32 } else if normal.y < 0 { -1 } else { local.y * 2 };
        let bz = if normal.z > 0 { 32 } else if normal.z < 0 { -1 } else { local.z * 2 };
        let sx = if normal.x == 0 { 2 } else { 1 };
        let sy = if normal.y == 0 { 2 } else { 1 };
        let sz = if normal.z == 0 { 2 } else { 1 };
        for dy in 0..sy {
            for dz in 0..sz {
                for dx in 0..sx {
                    let nm = sampler.sample(bx + dx, by + dy, bz + dz).mat();
                    let ok = occludes_face(nm) || (include_leaf && nm == Mat::Leaf);
                    if !ok {
                        return false;
                    }
                }
            }
        }
        true
    };

    // 1. Strictly-interior 0.25 m shadow core when this LOD-1 tree chunk casts shadows:
    //    never pokes out as 0.5 m cubes, while still casting rich canopy shadows!
    let mut core16 = [[0u16; 16]; 16];
    if any_leaf && casts_shadow {
        for gy in 0..16i32 {
            for gz in 0..16i32 {
                let mut cbits = 0u16;
                for gx in 0..16i32 {
                    if (leaf_occ[gy as usize][gz as usize] & (1u16 << (gx as u32))) == 0 {
                        continue;
                    }
                    let local = IVec3::new(gx, gy, gz);
                    let mut buried = true;
                    for face in &FACES {
                        let nb = local + face.normal;
                        let covered = if (0..16).contains(&nb.x) && (0..16).contains(&nb.y) && (0..16).contains(&nb.z) {
                            ((occ[nb.y as usize][nb.z as usize] | leaf_occ[nb.y as usize][nb.z as usize]) & (1u16 << (nb.x as u32))) != 0
                        } else {
                            border_occluded(&mut sampler, local, face.normal, true)
                        };
                        if !covered {
                            buried = false;
                            break;
                        }
                    }
                    if buried {
                        cbits |= 1u16 << (gx as u32);
                    }
                }
                core16[gy as usize][gz as usize] = cbits;
            }
        }
        let mut cmask = [None::<[u8; 3]>; 16 * 16];
        for fi in 0..6usize {
            let face = &FACES[fi];
            for d in 0..16i32 {
                let mut any_in = false;
                for v in 0..16i32 {
                    for u in 0..16i32 {
                        let local = slice_to_local_16(fi, d, u, v);
                        if (core16[local.y as usize][local.z as usize] & (1u16 << (local.x as u32))) == 0 {
                            cmask[(v * 16 + u) as usize] = None;
                            continue;
                        }
                        let nb = local + face.normal;
                        if (0..16).contains(&nb.x)
                            && (0..16).contains(&nb.y)
                            && (0..16).contains(&nb.z)
                            && (core16[nb.y as usize][nb.z as usize] & (1u16 << (nb.x as u32))) != 0
                        {
                            cmask[(v * 16 + u) as usize] = None;
                            continue;
                        }
                        let [r, g, b] = leaf_rgb[local.y as usize][local.z as usize][local.x as usize];
                        cmask[(v * 16 + u) as usize] = Some([(r >> 1) & 0xE0, (g >> 1) & 0xE0, (b >> 1) & 0xE0]);
                        any_in = true;
                    }
                }
                if !any_in {
                    continue;
                }
                for v0 in 0..16i32 {
                    let mut u0 = 0;
                    while u0 < 16 {
                        let Some(rgb) = cmask[(v0 * 16 + u0) as usize] else {
                            u0 += 1;
                            continue;
                        };
                        let mut w = 1;
                        while u0 + w < 16 && cmask[(v0 * 16 + u0 + w) as usize] == Some(rgb) {
                            w += 1;
                        }
                        let mut h = 1;
                        'grow_c1: while v0 + h < 16 {
                            for du in 0..w {
                                if cmask[((v0 + h) * 16 + u0 + du) as usize] != Some(rgb) {
                                    break 'grow_c1;
                                }
                            }
                            h += 1;
                        }
                        push_merged_quad_16(&mut solid, fi, d, u0, v0, w, h, FaceKey { rgb, ao: [3; 4], relief: 0 });
                        for dv in 0..h {
                            for du in 0..w {
                                cmask[((v0 + dv) * 16 + u0 + du) as usize] = None;
                            }
                        }
                        u0 += w;
                    }
                }
            }
        }
        for gy in 0..16usize {
            for gz in 0..16usize {
                leaf_occ[gy][gz] &= !core16[gy][gz];
            }
        }
    }

    // 2. Greedy-merged LOD-1 leaves (16×16×16)
    if any_leaf {
        let mut lmask = [None::<[u8; 3]>; 16 * 16];
        for fi in 0..6usize {
            let face = &FACES[fi];
            for d in 0..16i32 {
                let mut any_in_slice = false;
                for v in 0..16i32 {
                    for u in 0..16i32 {
                        let local = slice_to_local_16(fi, d, u, v);
                        if (leaf_occ[local.y as usize][local.z as usize] & (1u16 << (local.x as u32))) == 0 {
                            lmask[(v * 16 + u) as usize] = None;
                            continue;
                        }
                        let nb = local + face.normal;
                        let nb_hidden = if (0..16).contains(&nb.x) && (0..16).contains(&nb.y) && (0..16).contains(&nb.z) {
                            let bit = 1u16 << (nb.x as u32);
                            ((occ[nb.y as usize][nb.z as usize] | leaf_occ[nb.y as usize][nb.z as usize] | core16[nb.y as usize][nb.z as usize]) & bit) != 0
                        } else {
                            border_occluded(&mut sampler, local, face.normal, true)
                        };
                        if nb_hidden {
                            lmask[(v * 16 + u) as usize] = None;
                            continue;
                        }
                        lmask[(v * 16 + u) as usize] = Some(leaf_rgb[local.y as usize][local.z as usize][local.x as usize]);
                        any_in_slice = true;
                    }
                }
                if !any_in_slice {
                    continue;
                }
                for v0 in 0..16i32 {
                    let mut u0 = 0;
                    while u0 < 16 {
                        let Some(rgb) = lmask[(v0 * 16 + u0) as usize] else {
                            u0 += 1;
                            continue;
                        };
                        let mut w = 1;
                        while u0 + w < 16 && lmask[(v0 * 16 + u0 + w) as usize] == Some(rgb) {
                            w += 1;
                        }
                        let mut h = 1;
                        'grow_lh: while v0 + h < 16 {
                            for du in 0..w {
                                if lmask[((v0 + h) * 16 + u0 + du) as usize] != Some(rgb) {
                                    break 'grow_lh;
                                }
                            }
                            h += 1;
                        }
                        let from = grass.pos.len();
                        push_merged_quad_16(&mut grass, fi, d, u0, v0, w, h, FaceKey { rgb, ao: [3; 4], relief: LEAF_RELIEF });
                        grass.sway(from, 0.0, 1.0, LEAF_SWAY, LEAF_SWAY);
                        for dv in 0..h {
                            for du in 0..w {
                                lmask[((v0 + dv) * 16 + u0 + du) as usize] = None;
                            }
                        }
                        u0 += w;
                    }
                }
            }
        }
    }

    // 3. Greedy-merged LOD-1 solid faces (16×16×16) with 4-corner AO
    let skin = GroundSkin::new(&mut sampler, true);
    if any_solid {
        // the land itself: one flat block per 2x2 columns of untouched ground
        for gz in 0..16i32 {
            for gx in 0..16i32 {
                if !skin.cell_is_land(gx, gz) || !(0..CS_I).contains(&skin.top[GroundSkin::at(gx * 2, gz * 2)]) {
                    continue;
                }
                skin.emit_block(&mut solid, gx * 2, gz * 2, [3; 4]);
            }
        }
        let mut mask = [None::<FaceKey>; 16 * 16];
        for fi in 0..6usize {
            let face = &FACES[fi];
            for d in 0..16i32 {
                let mut any_in_slice = false;
                for v in 0..16i32 {
                    for u in 0..16i32 {
                        let local = slice_to_local_16(fi, d, u, v);
                        if (occ[local.y as usize][local.z as usize] & (1u16 << (local.x as u32))) == 0 {
                            mask[(v * 16 + u) as usize] = None;
                            continue;
                        }
                        let nb = local + face.normal;
                        let here = skin.cell_is_land(local.x, local.z);
                        let there = skin.cell_is_land(nb.x, nb.z);
                        // the cells holding the land's surface, and nothing that stands above it
                        let near_top = |c: IVec3| (-3..=1).contains(&(c.y * 2 - skin.top[GroundSkin::at(c.x * 2, c.z * 2)]));
                        // covered by the land's own blocks, which bring their own sides
                        if here && near_top(local) && (face.normal == IVec3::Y || (face.normal.y == 0 && there)) {
                            mask[(v * 16 + u) as usize] = None;
                            continue;
                        }
                        // the land may dip below the top of its cell: keep the sides of what stands in it
                        let nb_occ = if !here && there && face.normal.y == 0 && near_top(nb) {
                            false
                        } else if (0..16).contains(&nb.x) && (0..16).contains(&nb.y) && (0..16).contains(&nb.z) {
                            (occ[nb.y as usize][nb.z as usize] & (1u16 << (nb.x as u32))) != 0
                        } else {
                            border_occluded(&mut sampler, local, face.normal, false)
                        };
                        if nb_occ {
                            mask[(v * 16 + u) as usize] = None;
                            continue;
                        }
                        let ao = compute_ao_levels(local, face, |p| {
                            if skin.is_land(p * 2) {
                                false
                            } else if (0..16).contains(&p.x) && (0..16).contains(&p.y) && (0..16).contains(&p.z) {
                                (occ[p.y as usize][p.z as usize] & (1u16 << (p.x as u32))) != 0
                            } else {
                                occludes_face(sampler.sample(p.x * 2, p.y * 2, p.z * 2).mat())
                            }
                        });
                        mask[(v * 16 + u) as usize] = Some(FaceKey {
                            rgb: solid_rgb[local.y as usize][local.z as usize][local.x as usize],
                            ao,
                            relief: solid_relief[local.y as usize][local.z as usize][local.x as usize],
                        });
                        any_in_slice = true;
                    }
                }
                if !any_in_slice {
                    continue;
                }
                for v0 in 0..16i32 {
                    let mut u0 = 0;
                    while u0 < 16 {
                        let Some(key) = mask[(v0 * 16 + u0) as usize] else {
                            u0 += 1;
                            continue;
                        };
                        let mut w = 1;
                        if key.mergeable_u() {
                            while u0 + w < 16 && mask[(v0 * 16 + u0 + w) as usize] == Some(key) {
                                w += 1;
                            }
                        }
                        let mut h = 1;
                        if key.mergeable_v() {
                            'grow_h: while v0 + h < 16 {
                                for du in 0..w {
                                    if mask[((v0 + h) * 16 + u0 + du) as usize] != Some(key) {
                                        break 'grow_h;
                                    }
                                }
                                h += 1;
                            }
                        }
                        push_merged_quad_16(&mut solid, fi, d, u0, v0, w, h, key);
                        for dv in 0..h {
                            for du in 0..w {
                                mask[((v0 + dv) * 16 + u0 + du) as usize] = None;
                            }
                        }
                        u0 += w;
                    }
                }
            }
        }
    }

    // 4. Greedy-merged LOD-1 water surfaces (+Y top at exact LOD-0 waterline height)
    if any_water {
        let vox2 = VOX * 2.0;
        let mut wmask = [None::<([u8; 3], bool)>; 16 * 16];
        for gy in 0..16i32 {
            let ugy = gy as usize;
            let mut any_top = false;
            for gz in 0..16i32 {
                let ugz = gz as usize;
                let mut wbits = water_cells[ugy][ugz];
                while wbits != 0 {
                    let gx = wbits.trailing_zeros() as i32;
                    wbits &= wbits - 1;
                    let is_hi = (water_hi[ugy][ugz] & (1u16 << gx)) != 0;
                    let above_w = if gy + 1 < 16 {
                        is_hi && ((water_cells[(gy + 1) as usize][ugz] | occ[(gy + 1) as usize][ugz]) & (1u16 << gx)) != 0
                    } else if is_hi {
                        let nm = sampler.sample(gx * 2, 32, gz * 2).mat();
                        nm == Mat::Water || occludes_face(nm)
                    } else {
                        false
                    };
                    if !above_w {
                        wmask[(gz * 16 + gx) as usize] = Some((water_rgb[ugy][ugz][gx as usize], is_hi));
                        any_top = true;
                    }
                }
            }
            if any_top {
                let y0 = gy as f32 * vox2;
                let face = &FACES[2];
                for z0 in 0..16i32 {
                    let mut x0 = 0;
                    while x0 < 16 {
                        let Some((rgb, is_hi)) = wmask[(z0 * 16 + x0) as usize] else {
                            x0 += 1;
                            continue;
                        };
                        let key = (rgb, is_hi);
                        let mut w = 1;
                        while x0 + w < 16 && wmask[(z0 * 16 + x0 + w) as usize] == Some(key) {
                            w += 1;
                        }
                        let mut h = 1;
                        'grow_wz: while z0 + h < 16 {
                            for dx in 0..w {
                                if wmask[((z0 + h) * 16 + x0 + dx) as usize] != Some(key) {
                                    break 'grow_wz;
                                }
                            }
                            h += 1;
                        }
                        let lin = |u: u8| {
                            let x = (u as f32 + 15.0) / 255.0;
                            x * (x * (x * 0.305306011 + 0.682171111) + 0.012522878)
                        };
                        let col = [lin(rgb[0]), lin(rgb[1]), lin(rgb[2]), 0.82];
                        let y1 = ((gy * 2 + if is_hi { 1 } else { 0 }) as f32 + 0.84) * VOX;
                        let min = Vec3::new(x0 as f32 * vox2, y0, z0 as f32 * vox2);
                        let max = Vec3::new((x0 + w) as f32 * vox2, y1, (z0 + h) as f32 * vox2);
                        water.push_quad(face, min, max, [col; 4], false);
                        for dz in 0..h {
                            for dx in 0..w {
                                wmask[((z0 + dz) * 16 + x0 + dx) as usize] = None;
                            }
                        }
                        x0 += w;
                    }
                }
            }
        }
    }

    // 5. Wildflowers (and sparse mid-ring grass blades) + rare Glass windows in LOD-1 chunks
    if (any_flower_or_blade && grass_lod > 0) || any_glass {
        for ly in 0..CS_I {
            let uly = ly as usize;
            for lz in 0..CS_I {
                let ulz = lz as usize;
                for lx in 0..CS_I {
                    let vox = ch.get(lx as usize, uly, ulz);
                    let mat = vox.mat();
                    if mat == Mat::Wildflower || (mat == Mat::GrassBlade && grass_lod >= 2) {
                        if grass_lod == 0 {
                            continue;
                        }
                        let global = coord * CS_I + IVec3::new(lx, ly, lz);
                        let col_h = terrain::pcg(
                            terrain::pcg(global.x as u32) ^ (global.z as u32).wrapping_mul(0x85eb_ca6b),
                        );
                        let keep_r = (col_h >> 8) as f32 / 16_777_216.0;
                        let width_boost: f32 = if grass_lod >= 2 {
                            if mat == Mat::GrassBlade && keep_r > 0.24 {
                                continue;
                            }
                            1.32
                        } else {
                            if mat == Mat::Wildflower && keep_r > 0.45 {
                                continue;
                            }
                            1.50
                        };
                        let base_col = vox.linear_rgb();
                        let width = (if mat == Mat::GrassBlade { 0.68 } else { 0.62 } * width_boost).min(0.98) * VOX;
                        let height = (if mat == Mat::GrassBlade { 0.78 } else { 0.74 }) * VOX;
                        let hw = width * 0.5;
                        let cx = (lx as f32 + 0.5) * VOX;
                        let cz = (lz as f32 + 0.5) * VOX;
                        if mat == Mat::GrassBlade {
                            if skin.is_land(IVec3::new(lx, ly - 1, lz)) {
                                let corner = Vec3::new(lx as f32, ly as f32, lz as f32) * VOX + Vec3::Y * skin.lift(lx, ly, lz);
                                push_tuft(&mut grass, corner, 1.4 * VOX, base_col, base_col, col_h, 2, true);
                                continue;
                            } else if skin.is_land(IVec3::new(lx, ly - 2, lz)) || skin.is_land(IVec3::new(lx, ly - 3, lz)) {
                                continue;
                            }
                        }
                        // Seat cleanly on top of the LOD-1 solid turf cell so flowers never sink or float
                        let gy_cell = (ly / 2) as usize;
                        let cell_solid = (occ[gy_cell][(lz / 2) as usize] & (1u16 << ((lx / 2) as u32))) != 0;
                        let y0 = if skin.is_land(IVec3::new(lx, ly - 1, lz)) {
                            ly as f32 * VOX + skin.lift(lx, ly, lz)
                        } else if cell_solid { ((gy_cell + 1) * 2) as f32 * VOX } else { ly as f32 * VOX };
                        let min = Vec3::new(cx - hw, y0, cz - hw);
                        let max = Vec3::new(cx + hw, y0 + height, cz + hw);
                        for face in &FACES {
                            if face.normal == IVec3::NEG_Y {
                                continue;
                            }
                            let tip = if face.normal == IVec3::Y { 1.14 } else { 1.0 };
                            let col = (base_col * (face.shade * tip)).extend(1.0).to_array();
                            grass.push_quad(face, min, max, [col; 4], false);
                        }
                    } else if mat == Mat::Glass {
                        let base_col = if vox.rgb_u8() == [0, 0, 0] {
                            GLASS_TINT
                        } else {
                            vox.linear_rgb().lerp(GLASS_TINT, 0.35)
                        };
                        let min = Vec3::new(lx as f32, ly as f32, lz as f32) * VOX;
                        let max = min + Vec3::splat(VOX);
                        for face in &FACES {
                            let nb = IVec3::new(lx, ly, lz) + face.normal;
                            let nb_mat = sampler.sample(nb.x, nb.y, nb.z).mat();
                            if nb_mat != Mat::Glass && !occludes_face(nb_mat) {
                                let col = (base_col * face.shade).extend(0.45).to_array();
                                water.push_quad(face, min, max, [col; 4], false);
                            }
                        }
                    }
                }
            }
        }
    }

    if !casts_shadow {
        solid.extend_from(grass);
        grass = MeshBuf::new();
    }

    ChunkMeshes {
        solid: (!solid.is_empty()).then(|| solid.into_mesh()),
        grass: (!grass.is_empty()).then(|| grass.into_mesh()),
        water: (!water.is_empty()).then(|| water.into_mesh()),
        has_shadow_geo,
        casts_shadow,
    }
}

/// Sparse micro-voxel builder for small props (crops, tools, pouches, produce, and debris)
/// with interior face culling, 4-corner voxel AO, and directional shading.
#[derive(Clone, Debug)]
pub struct MiniVoxelBuilder {
    pub scale: f32,
    pub voxels: HashMap<IVec3, Vec3>,
}

impl MiniVoxelBuilder {
    pub fn new(scale: f32) -> Self {
        Self {
            scale,
            voxels: HashMap::new(),
        }
    }

    #[inline]
    pub fn set(&mut self, p: IVec3, linear_col: Vec3) {
        self.voxels.insert(p, linear_col);
    }

    pub fn fill_box(&mut self, min: IVec3, max: IVec3, linear_col: Vec3) {
        for y in min.y..=max.y {
            for z in min.z..=max.z {
                for x in min.x..=max.x {
                    self.voxels.insert(IVec3::new(x, y, z), linear_col);
                }
            }
        }
    }

    #[allow(dead_code)]
    pub fn fill_sphere(&mut self, center: Vec3, radius: f32, linear_col: Vec3) {
        if radius < 0.0 {
            return;
        }
        let r2 = radius * radius;
        let lo = (center - Vec3::splat(radius)).floor().as_ivec3();
        let hi = (center + Vec3::splat(radius)).ceil().as_ivec3();
        for y in lo.y..=hi.y {
            for z in lo.z..=hi.z {
                for x in lo.x..=hi.x {
                    let p = IVec3::new(x, y, z);
                    if p.as_vec3().distance_squared(center) <= r2 {
                        self.voxels.insert(p, linear_col);
                    }
                }
            }
        }
    }

    pub fn build(&self) -> Mesh {
        if self.voxels.is_empty() {
            return MeshBuf::new().into_mesh();
        }

        let mut coords: Vec<IVec3> = self.voxels.keys().copied().collect();
        coords.sort_unstable_by_key(|p| (p.y, p.z, p.x));

        let mut buf = MeshBuf::new();
        for p in coords {
            let base_col = self.voxels[&p];
            let min = p.as_vec3() * self.scale;
            let max = (p + IVec3::ONE).as_vec3() * self.scale;

            for face in &FACES {
                let nb = p + face.normal;
                if self.voxels.contains_key(&nb) {
                    continue;
                }
                let ao = compute_ao(p, face, |q| self.voxels.contains_key(&q));
                let flip = ao[0] + ao[2] < ao[1] + ao[3];
                let mut colors = [[0.0f32; 4]; 4];
                for i in 0..4 {
                    colors[i] = (base_col * (ao[i] * face.shade)).extend(1.0).to_array();
                }
                buf.push_quad(face, min, max, colors, flip);
            }
        }

        buf.into_mesh()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::voxel::Chunk;
    use bevy::mesh::VertexAttributeValues;

    /// A mesh's indices, whichever width it was packed to.
    fn indices_of(mesh: &Mesh) -> Vec<u32> {
        mesh.indices().expect("mesh must have indices").iter().map(|i| i as u32).collect()
    }

    fn assert_outward_ccw(mesh: &Mesh) {
        let VertexAttributeValues::Float32x3(positions) = mesh
            .attribute(Mesh::ATTRIBUTE_POSITION)
            .expect("mesh missing ATTRIBUTE_POSITION")
        else {
            panic!("ATTRIBUTE_POSITION must be Float32x3");
        };
        let VertexAttributeValues::Float32x3(normals) = mesh
            .attribute(Mesh::ATTRIBUTE_NORMAL)
            .expect("mesh missing ATTRIBUTE_NORMAL")
        else {
            panic!("ATTRIBUTE_NORMAL must be Float32x3");
        };
        let indices = indices_of(mesh);
        assert_eq!(positions.len(), normals.len());
        assert_eq!(indices.len() % 3, 0);

        for tri in indices.chunks_exact(3) {
            let p0 = Vec3::from_array(positions[tri[0] as usize]);
            let p1 = Vec3::from_array(positions[tri[1] as usize]);
            let p2 = Vec3::from_array(positions[tri[2] as usize]);
            let n = Vec3::from_array(normals[tri[0] as usize]);
            assert!((n.length() - 1.0).abs() < 1e-5, "non-unit normal {n:?}");
            assert_eq!(normals[tri[0] as usize], normals[tri[1] as usize]);
            assert_eq!(normals[tri[0] as usize], normals[tri[2] as usize]);
            let cross = (p1 - p0).cross(p2 - p0);
            assert!(
                cross.dot(n) > 0.0,
                "triangle winding is not outward CCW: cross={cross:?}, normal={n:?}"
            );
        }
    }

    #[test]
    fn single_opaque_voxel_emits_6_faces_with_outward_ccw_normals() {
        let mut world = VoxelWorld::default();
        world.chunks.insert(IVec3::ZERO, Chunk::new_empty());
        world.set(IVec3::new(8, 8, 8), Voxel::new(Mat::Stone, 150, 150, 150));

        let m = mesh_chunk(&world, IVec3::ZERO, 3);
        assert!(m.water.is_none());
        let mesh = m.solid.expect("single stone voxel should produce solid mesh");

        assert_eq!(mesh.count_vertices(), 24);
        let indices = indices_of(&mesh);
        assert_eq!(indices.len(), 36);
        assert_outward_ccw(&mesh);

        let VertexAttributeValues::Float32x4(colors) = mesh
            .attribute(Mesh::ATTRIBUTE_COLOR)
            .expect("mesh missing ATTRIBUTE_COLOR")
        else {
            panic!("ATTRIBUTE_COLOR must be Float32x4");
        };
        assert_eq!(colors.len(), 24);
        // alpha: twice the stone pattern, plus standing still
        assert!(colors.iter().all(|c| (c[3] - 9.0).abs() < 1e-6));
    }

    #[test]
    fn small_cubes_stand_a_little_proud_of_their_own_voxel() {
        let mut nubs = 0;
        for i in 0..24 {
            for mat in [Mat::Stone, Mat::Bark, Mat::Leaf] {
                let mut world = VoxelWorld::default();
                world.chunks.insert(IVec3::ZERO, Chunk::new_empty());
                let at = IVec3::new(3 + i, 8, 20 - i / 2);
                world.set(at, Voxel::new(mat, 150, 150, 150));
                let Some(mesh) = mesh_chunk(&world, IVec3::ZERO, 3).grass else { continue };
                assert_outward_ccw(&mesh);
                let Some(VertexAttributeValues::Float32x3(pos)) = mesh.attribute(Mesh::ATTRIBUTE_POSITION) else {
                    panic!("ATTRIBUTE_POSITION must be Float32x3");
                };
                let lo = at.as_vec3() * VOX;
                for p in pos.iter().map(|p| Vec3::from_array(*p)) {
                    // how far outside the voxel, on each axis
                    let out = (lo - p).max(p - lo - VOX).max(Vec3::ZERO);
                    let most = if mat == Mat::Leaf { SPRIG_BITS } else { 1 } as f32 * BIT;
                    assert!(out.max_element() <= most + 1e-5, "{p} is too far from its voxel");
                    assert!(out.cmpgt(Vec3::splat(1e-5)).bitmask().count_ones() <= 1, "{p} hangs off a corner");
                    let bits = p / BIT;
                    assert!((bits - bits.round()).abs().max_element() < 1e-3, "{p} is off the small-cube grid");
                    nubs += (out.max_element() > 1e-5) as u32;
                }
            }
        }
        assert!(nubs > 100);
    }

    #[test]
    fn adjacent_opaque_voxels_cull_and_greedy_merge() {
        let mut world = VoxelWorld::default();
        world.chunks.insert(IVec3::ZERO, Chunk::new_empty());
        world.set(IVec3::new(8, 8, 8), Voxel::new(Mat::Stone, 140, 140, 140));
        world.set(IVec3::new(9, 8, 8), Voxel::new(Mat::Stone, 140, 140, 140));

        let m = mesh_chunk(&world, IVec3::ZERO, 3);
        assert!(m.water.is_none());
        let mesh = m.solid.expect("adjacent stone voxels should produce solid mesh");

        // Greedy meshing collapses the 2x1x1 stone bar to 6 merged faces (24 verts, 36 indices)!
        assert_eq!(mesh.count_vertices(), 24);
        let indices = indices_of(&mesh);
        assert_eq!(indices.len(), 36);
        assert_outward_ccw(&mesh);
    }

    #[test]
    fn grass_blade_emits_separately_and_does_not_occlude_turf() {
        let mut world = VoxelWorld::default();
        world.chunks.insert(IVec3::ZERO, Chunk::new_empty());
        world.set(IVec3::new(8, 8, 8), Voxel::new(Mat::GrassTurf, 90, 140, 60));
        world.set(IVec3::new(8, 9, 8), Voxel::new(Mat::GrassBlade, 100, 160, 70));

        let m = mesh_chunk(&world, IVec3::ZERO, 3);
        assert!(m.water.is_none());
        let solid = m.solid.expect("turf should emit solid mesh");
        let grass = m.grass.expect("blade should emit into separate grass mesh");

        // Turf emits all 6 faces (24 verts); the blade voxel becomes a tuft of small
        // square blocks (5 faces each) that keeps to its own column.
        assert_eq!(solid.count_vertices(), 24);
        assert!(grass.count_vertices() >= 3 * 20 && grass.count_vertices() % 20 == 0);
        assert_outward_ccw_faces(&grass);
        let VertexAttributeValues::Float32x3(p) = grass.attribute(Mesh::ATTRIBUTE_POSITION).unwrap() else { unreachable!() };
        for p in p {
            let bits = Vec3::from_array(*p) / BIT;
            assert!((bits - bits.round()).length() < 1e-3, "off the grid: {p:?}");
            assert!((32.0..=36.0).contains(&bits.x.round()) && (32.0..=36.0).contains(&bits.z.round()), "outside its column: {p:?}");
        }
        assert_outward_ccw(&solid);

        // With grass_lod = 0 (distant chunk LOD), grass mesh is skipped completely.
        let far_m = mesh_chunk(&world, IVec3::ZERO, 0);
        assert!(far_m.grass.is_none());
    }

    /// Every triangle faces the way its normals lean.
    fn assert_outward_ccw_faces(mesh: &Mesh) {
        let VertexAttributeValues::Float32x3(p) = mesh.attribute(Mesh::ATTRIBUTE_POSITION).unwrap() else { unreachable!() };
        let VertexAttributeValues::Float32x3(n) = mesh.attribute(Mesh::ATTRIBUTE_NORMAL).unwrap() else { unreachable!() };
        for t in indices_of(mesh).chunks(3) {
            let v = |k: usize| Vec3::from_array(p[t[k] as usize]);
            assert!((v(1) - v(0)).cross(v(2) - v(0)).dot(Vec3::from_array(n[t[0] as usize])) > 0.0);
        }
    }

    #[test]
    fn flower_heads_sit_on_their_stems_inside_their_own_column() {
        let kinds = [[0.95, 0.03, 0.03], [1.0, 0.67, 0.01], [0.3, 0.09, 0.9], [0.04, 0.25, 0.95], [0.98, 0.9, 0.75]];
        for (k, c) in kinds.into_iter().enumerate() {
            for toadstool in [false, true] {
                for seed in [0u32, 1 << 9, 1 << 17, (1 << 9) | (1 << 17)] {
                    let mut buf = MeshBuf::new();
                    push_blossom(&mut buf, stem_bit(seed), Vec3::from_array(c), toadstool, false);
                    assert!(!buf.is_empty());
                    let foot = buf.pos.iter().map(|p| p[1]).fold(f32::MAX, f32::min);
                    assert!(foot.abs() < 1e-5, "kind {k} floats");
                    assert!(buf.pos.iter().all(|p| (-1e-5..=VOX + 1e-5).contains(&p[0]) && (-1e-5..=VOX + 1e-5).contains(&p[2])));
                    assert_outward_ccw_faces(&buf.into_mesh());
                }
            }
        }
    }

    /// A flat-footed patch of generated land, `n` chunks square, with one column dug out.
    fn land(dug: Option<IVec3>) -> VoxelWorld {
        let mut world = VoxelWorld::default();
        for cz in -1..=1 {
            for cx in -1..=1 {
                for cy in -1..=1 {
                    world.chunks.insert(IVec3::new(cx, cy, cz), Chunk::new_empty());
                }
            }
        }
        for z in -CS_I..2 * CS_I {
            for x in -CS_I..2 * CS_I {
                let top = (terrain::height(Vec2::new(x as f32 + 0.5, z as f32 + 0.5) * VOX) * VOX_PER_M).floor() as i32;
                for y in top - 4..=top {
                    world.set(IVec3::new(x, y, z), Voxel::new(Mat::GrassTurf, 90, 140, 60));
                }
            }
        }
        if let Some(d) = dug {
            let top = (terrain::height(Vec2::new(d.x as f32 + 0.5, d.z as f32 + 0.5) * VOX) * VOX_PER_M).floor() as i32;
            world.set(IVec3::new(d.x, top, d.z), Voxel::AIR);
        }
        world
    }

    /// Upward-facing vertices of a mesh, chunk-local.
    fn tops(mesh: &Mesh) -> Vec<Vec3> {
        let VertexAttributeValues::Float32x3(p) = mesh.attribute(Mesh::ATTRIBUTE_POSITION).unwrap() else { unreachable!() };
        let VertexAttributeValues::Float32x3(n) = mesh.attribute(Mesh::ATTRIBUTE_NORMAL).unwrap() else { unreachable!() };
        p.iter().zip(n).filter(|(_, n)| n[1] > 0.8).map(|(p, _)| Vec3::from_array(*p)).collect()
    }

    #[test]
    fn untouched_land_is_square_blocks_close_to_the_true_height() {
        let world = land(None);
        for lod in [0, 1] {
            let mesh = mesh_chunk_lod(&world, IVec3::ZERO, 0, lod, true, true).solid.unwrap();
            let tops = tops(&mesh);
            assert!(tops.len() >= 16 * 16 * 4);
            for quad in tops.chunks(4) {
                assert!(quad.iter().all(|p| p.y == quad[0].y), "lod {lod}: block tops are flat");
                let mid = quad.iter().sum::<Vec3>() / 4.0;
                let want = terrain::height(Vec2::new(mid.x, mid.z)) + 0.5 * VOX;
                assert!((mid.y - want).abs() < 0.75 * VOX, "lod {lod}: block at {mid} should be near {want}");
            }
            assert!(tops.iter().all(|p| (p.y / VOX - (p.y / VOX).round()).abs() < 1e-3), "lod {lod}: steps are whole voxels");
            let mut levels: Vec<i32> = tops.iter().map(|p| (p.y / VOX).round() as i32).collect();
            levels.sort_unstable();
            levels.dedup();
            assert!(levels.len() >= 2, "lod {lod}: the ground is not one flat sheet");
        }
    }

    #[test]
    fn steps_between_ground_blocks_have_no_gaps() {
        let world = land(None);
        let nb = ChunkNeighborhood::capture(&world, IVec3::ZERO).unwrap();
        for coarse in [false, true] {
            let skin = GroundSkin::new(&mut ChunkSampler::new(&nb), coarse);
            let size = if coarse { 2 } else { 1 };
            for z in (0..CS_I).step_by(size as usize) {
                for x in (0..CS_I).step_by(size as usize) {
                    let mut buf = MeshBuf::new();
                    skin.emit_block(&mut buf, x, z, [3; 4]);
                    let y = skin.flat[GroundSkin::at(x, z)];
                    for face in FACES.iter().filter(|f| f.normal.y == 0) {
                        let (nx, nz) = (x + face.normal.x * size, z + face.normal.z * size);
                        if !(0..CS_I).contains(&nx) || !(0..CS_I).contains(&nz) {
                            continue;
                        }
                        let there = skin.flat[GroundSkin::at(nx, nz)];
                        let n = face.normal.as_vec3().to_array();
                        let foot = buf.pos.iter().zip(&buf.nrm).filter(|(_, m)| Vec3::from_array(**m).dot(Vec3::from_array(n)) > 0.5).map(|(p, _)| p[1]).fold(f32::MAX, f32::min);
                        assert_eq!(foot < f32::MAX, there < y - 1e-4);
                        assert!(foot == f32::MAX || (foot - there).abs() < 1e-4);
                    }
                }
            }
        }
    }

    #[test]
    fn distant_rails_over_open_land_keep_all_their_sides() {
        let mut world = land(None);
        let y = 20;
        for x in 8..16 {
            for z in 10..12 {
                for y in y..y + 2 {
                    world.set(IVec3::new(x, y, z), Voxel::new(Mat::Wood, 150, 120, 90));
                }
            }
        }
        let mesh = mesh_chunk_lod(&world, IVec3::ZERO, 0, 1, true, true).solid.unwrap();
        let VertexAttributeValues::Float32x3(p) = mesh.attribute(Mesh::ATTRIBUTE_POSITION).unwrap() else { unreachable!() };
        let rail = p.iter().filter(|p| p[1] >= y as f32 * VOX - 1e-4).count();
        assert_eq!(rail, 24, "a rail in the air is a closed box");
    }

    #[test]
    fn dug_ground_keeps_its_voxel_edges() {
        let d = IVec3::new(12, 0, 12);
        let mesh = mesh_chunk_lod(&land(Some(d)), IVec3::ZERO, 0, 0, true, true).solid.unwrap();
        let floor = (terrain::height(Vec2::splat(12.5 * VOX)) * VOX_PER_M).floor() * VOX;
        let hole = tops(&mesh).into_iter().filter(|p| (p.x - 12.5 * VOX).abs() < 0.6 * VOX && (p.z - 12.5 * VOX).abs() < 0.6 * VOX && (p.y - floor).abs() < 1e-4).count();
        assert!(hole >= 4, "the hole should have a flat floor one voxel down");
    }

    #[test]
    fn water_and_glass_emit_translucent_mesh_with_proper_culling() {
        let mut world = VoxelWorld::default();
        world.chunks.insert(IVec3::ZERO, Chunk::new_empty());
        world.set(IVec3::new(8, 8, 8), Voxel::new(Mat::Water, 50, 100, 130));
        world.set(IVec3::new(9, 8, 8), Voxel::new(Mat::Stone, 120, 120, 120));

        let m = mesh_chunk(&world, IVec3::ZERO, 3);
        assert!(m.solid.is_some());
        let wmesh = m.water.expect("water voxel should produce water mesh");
        // Water borders stone on +X, so +X is culled -> 5 faces (20 verts, 30 indices).
        assert_eq!(wmesh.count_vertices(), 20);
        assert_outward_ccw(&wmesh);

        let VertexAttributeValues::Float32x4(colors) = wmesh
            .attribute(Mesh::ATTRIBUTE_COLOR)
            .expect("water mesh missing ATTRIBUTE_COLOR")
        else {
            panic!("ATTRIBUTE_COLOR must be Float32x4");
        };
        assert!(colors.iter().all(|c| (c[3] - 0.82).abs() < 1e-6));

        let VertexAttributeValues::Float32x3(positions) = wmesh
            .attribute(Mesh::ATTRIBUTE_POSITION)
            .expect("water mesh missing ATTRIBUTE_POSITION")
        else {
            panic!("ATTRIBUTE_POSITION must be Float32x3");
        };
        let max_y = positions.iter().map(|p| p[1]).fold(f32::NEG_INFINITY, f32::max);
        assert!((max_y - (8.0 + 0.84) * VOX).abs() < 1e-6);

        // Two adjacent Glass voxels share a culled interior face and cull against opaque Stone.
        let mut gworld = VoxelWorld::default();
        gworld.chunks.insert(IVec3::ZERO, Chunk::new_empty());
        gworld.set(IVec3::new(12, 8, 8), Voxel::new(Mat::Glass, 180, 210, 225));
        gworld.set(IVec3::new(13, 8, 8), Voxel::new(Mat::Glass, 180, 210, 225));
        gworld.set(IVec3::new(14, 8, 8), Voxel::new(Mat::Stone, 120, 120, 120));

        let gm = mesh_chunk(&gworld, IVec3::ZERO, 3);
        assert!(gm.solid.is_some());
        let gmesh = gm.water.expect("glass voxels should produce translucent mesh");
        // 2 glass cubes (12 faces) - 2 shared glass-glass faces - 1 glass-stone face = 9 faces (36 verts).
        assert_eq!(gmesh.count_vertices(), 36);
        assert_outward_ccw(&gmesh);

        let VertexAttributeValues::Float32x4(gcolors) = gmesh
            .attribute(Mesh::ATTRIBUTE_COLOR)
            .expect("glass mesh missing ATTRIBUTE_COLOR")
        else {
            panic!("ATTRIBUTE_COLOR must be Float32x4");
        };
        assert!(gcolors.iter().all(|c| (c[3] - 0.45).abs() < 1e-6));
    }

    #[test]
    fn mini_voxel_builder_culls_interior_faces_and_applies_ao() {
        let empty = MiniVoxelBuilder::new(0.05).build();
        assert_eq!(empty.count_vertices(), 0);
        assert_eq!(empty.primitive_topology(), PrimitiveTopology::TriangleList);

        let mut b = MiniVoxelBuilder::new(0.05);
        // 2x2 floor at y=0 plus a raised step at (0, 1, 0) to create an AO corner pocket.
        b.fill_box(IVec3::new(0, 0, 0), IVec3::new(1, 0, 1), Vec3::ONE);
        b.set(IVec3::new(0, 1, 0), Vec3::ONE);

        let mesh = b.build();
        // 5 cubes (30 raw faces) minus 10 shared faces (8 horizontal in 2x2 + 2 vertical at (0,0,0)/(0,1,0)) = 20 faces.
        assert_eq!(mesh.count_vertices(), 80);
        let indices = indices_of(&mesh);
        assert_eq!(indices.len(), 120);
        assert_outward_ccw(&mesh);

        // Verify AO darkens the concave vertices on the +Y faces adjacent to (0, 1, 0).
        let VertexAttributeValues::Float32x3(normals) = mesh.attribute(Mesh::ATTRIBUTE_NORMAL).unwrap() else {
            unreachable!();
        };
        let VertexAttributeValues::Float32x4(colors) = mesh.attribute(Mesh::ATTRIBUTE_COLOR).unwrap() else {
            unreachable!();
        };
        let mut min_top_ao = 1.0f32;
        let mut max_top_ao = 0.0f32;
        for (n, c) in normals.iter().zip(colors.iter()) {
            if n[1] > 0.5 {
                min_top_ao = min_top_ao.min(c[0]);
                max_top_ao = max_top_ao.max(c[0]);
            }
        }
        assert!((min_top_ao - AO_LUT[2]).abs() < 1e-5, "expected AO darkening on concave top corner, got {min_top_ao}");
        assert!((max_top_ao - 1.0).abs() < 1e-5, "expected unoccluded top corner = 1.0, got {max_top_ao}");

        let mut sphere = MiniVoxelBuilder::new(0.04);
        sphere.fill_sphere(Vec3::ZERO, 2.2, Vec3::new(0.8, 0.2, 0.2));
        let sphere_mesh = sphere.build();
        assert!(sphere_mesh.count_vertices() > 0);
        assert_outward_ccw(&sphere_mesh);
    }

    #[test]
    fn lod1_macro_voxel_mesh_has_valid_ccw_winding_and_merges_when_non_shadow() {
        let mut world = VoxelWorld::default();
        world.chunks.insert(IVec3::ZERO, Chunk::new_empty());
        // 4×4 grass turf floor + leaves + wildflower
        for z in 4..8 {
            for x in 4..8 {
                world.set(IVec3::new(x, 2, z), Voxel::new(Mat::GrassTurf, 90, 140, 60));
            }
        }
        for y in 8..12 {
            for z in 4..8 {
                for x in 4..8 {
                    world.set(IVec3::new(x, y, z), Voxel::new(Mat::Leaf, 70, 130, 55));
                }
            }
        }
        world.set(IVec3::new(5, 3, 5), Voxel::new(Mat::Wildflower, 240, 60, 60));

        // Shadow-casting LOD-1 keeps solid & grass separate
        let sh = mesh_chunk_lod(&world, IVec3::ZERO, 2, 1, true, false);
        assert!(sh.casts_shadow);
        let solid = sh.solid.expect("LOD-1 should produce solid mesh");
        let grass = sh.grass.expect("LOD-1 shadow chunk should keep leaves/flowers in grass mesh");
        assert_outward_ccw(&solid);
        assert_outward_ccw(&grass);

        // Non-shadow LOD-1 merges grass directly into solid so only 1 entity is needed
        let nosh = mesh_chunk_lod(&world, IVec3::ZERO, 2, 1, false, false);
        assert!(!nosh.casts_shadow);
        assert!(nosh.grass.is_none(), "non-shadow chunk should merge grass into solid");
        let merged = nosh.solid.expect("non-shadow LOD-1 should produce merged solid mesh");
        assert_outward_ccw(&merged);
    }
}
