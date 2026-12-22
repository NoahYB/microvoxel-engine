//! Core 3D micro-voxel data model: 12.5 cm (`1/8` m) voxels organized into
//! `32 × 32 × 32` (4 m³) sparse chunks, with per-voxel material + painterly RGB
//! colour, exact 3D DDA raycasting, and 3D voxel player collision.

use std::collections::VecDeque;
use std::sync::{Arc, OnceLock};

use bevy::{
    platform::collections::{HashMap, HashSet},
    prelude::*,
};

/// Edge length of one micro-voxel in metres (`1/8` m = 12.5 cm).
pub const VOX: f32 = 0.125;
/// Voxels per metre.
pub const VOX_PER_M: f32 = 8.0;
/// Voxels along each axis of a chunk (`32 × 0.125 m = 4.0 m`).
pub const CS: usize = 32;
pub const CS_I: i32 = 32;
pub const CHUNK_M: f32 = CS as f32 * VOX;
pub const CHUNK_VOL: usize = CS * CS * CS;

/// Physical material of a micro-voxel. Drives appearance, diggability,
/// collision, and Noita-style cellular simulation rules.
#[repr(u8)]
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash, Default)]
pub enum Mat {
    #[default]
    Air = 0,
    GrassTurf = 1,
    GrassBlade = 2,
    Wildflower = 3,
    Soil = 4,
    WetSoil = 5,
    TilledSoil = 6,
    LooseDirt = 7,
    Clay = 8,
    Sand = 9,
    Stone = 10,
    MossStone = 11,
    Wood = 12,
    PaintedWood = 13,
    RustTin = 14,
    Bark = 15,
    BirchBark = 16,
    Leaf = 17,
    Water = 18,
    ForestHumus = 19,
    Brick = 20,
    PianoWood = 21,
    PianoIvory = 22,
    PianoEbony = 23,
    Glass = 24,
}

impl Mat {
    #[inline]
    #[allow(dead_code)]
    pub fn from_u8(v: u8) -> Self {
        match v {
            0 => Mat::Air,
            1 => Mat::GrassTurf,
            2 => Mat::GrassBlade,
            3 => Mat::Wildflower,
            4 => Mat::Soil,
            5 => Mat::WetSoil,
            6 => Mat::TilledSoil,
            7 => Mat::LooseDirt,
            8 => Mat::Clay,
            9 => Mat::Sand,
            10 => Mat::Stone,
            11 => Mat::MossStone,
            12 => Mat::Wood,
            13 => Mat::PaintedWood,
            14 => Mat::RustTin,
            15 => Mat::Bark,
            16 => Mat::BirchBark,
            17 => Mat::Leaf,
            18 => Mat::Water,
            19 => Mat::ForestHumus,
            20 => Mat::Brick,
            21 => Mat::PianoWood,
            22 => Mat::PianoIvory,
            23 => Mat::PianoEbony,
            24 => Mat::Glass,
            _ => Mat::Air,
        }
    }

    /// True if the voxel renders as an opaque solid cube.
    #[inline]
    pub fn is_opaque(self) -> bool {
        !matches!(self, Mat::Air | Mat::Water | Mat::Glass)
    }

    /// True if the player collides with this voxel (grass blades, flowers,
    /// water, and air are non-blocking so you stride naturally through meadow grass).
    #[inline]
    pub fn is_solid(self) -> bool {
        !matches!(self, Mat::Air | Mat::Water | Mat::GrassBlade | Mat::Wildflower)
    }

    /// True if this voxel can be targeted and carved by tools/digging.
    #[inline]
    pub fn is_targetable(self) -> bool {
        !matches!(self, Mat::Air | Mat::Water)
    }

    /// True if this is earth/soil that a hoe tills or a shovel digs easily.
    #[inline]
    pub fn is_earth(self) -> bool {
        matches!(
            self,
            Mat::GrassTurf | Mat::GrassBlade | Mat::Wildflower | Mat::Soil | Mat::WetSoil | Mat::TilledSoil | Mat::LooseDirt | Mat::Clay | Mat::Sand | Mat::ForestHumus
        )
    }

    /// True if this is stone, masonry, wood, or another hard material suited to a pickaxe.
    #[inline]
    pub fn is_hard(self) -> bool {
        matches!(
            self,
            Mat::Stone | Mat::MossStone | Mat::Brick | Mat::Wood | Mat::PaintedWood | Mat::RustTin | Mat::Bark | Mat::BirchBark | Mat::Glass
        )
    }

    /// True if crops can be sown directly on top of this voxel.
    #[inline]
    pub fn is_plantable(self) -> bool {
        matches!(self, Mat::TilledSoil | Mat::WetSoil | Mat::LooseDirt | Mat::ForestHumus)
    }

    /// True if this material obeys falling-sand / loose pile gravity.
    #[inline]
    pub fn is_granular(self) -> bool {
        matches!(self, Mat::LooseDirt | Mat::Sand)
    }

    /// True if water can soak into this dry soil and darken it to `WetSoil`.
    #[inline]
    pub fn is_soakable(self) -> bool {
        matches!(self, Mat::Soil | Mat::TilledSoil | Mat::LooseDirt | Mat::GrassTurf | Mat::ForestHumus)
    }

    /// True if this is a water voxel.
    #[inline]
    #[allow(dead_code)]
    pub fn is_water(self) -> bool {
        self == Mat::Water
    }

    /// Human-readable name for HUD hints.
    pub fn name(self) -> &'static str {
        match self {
            Mat::Air => "air",
            Mat::GrassTurf | Mat::GrassBlade => "turf",
            Mat::Wildflower => "wildflower",
            Mat::Soil => "soil",
            Mat::WetSoil => "wet soil",
            Mat::TilledSoil => "tilled soil",
            Mat::LooseDirt => "loose dirt",
            Mat::Clay => "river clay",
            Mat::Sand => "sand",
            Mat::Stone => "stone",
            Mat::MossStone => "mossy stone",
            Mat::Wood => "wood",
            Mat::PaintedWood => "painted wood",
            Mat::RustTin => "tin roof",
            Mat::Bark => "bark",
            Mat::BirchBark => "birch bark",
            Mat::Leaf => "foliage",
            Mat::Water => "water",
            Mat::ForestHumus => "forest humus",
            Mat::Brick => "masonry",
            Mat::PianoWood | Mat::PianoIvory | Mat::PianoEbony => "piano",
            Mat::Glass => "window",
        }
    }
}

/// One packed micro-voxel: 1 byte material + 3 bytes sRGB colour.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
#[repr(transparent)]
pub struct Voxel(pub u32);

impl Voxel {
    pub const AIR: Voxel = Voxel(0);

    #[inline]
    pub const fn new(mat: Mat, r: u8, g: u8, b: u8) -> Self {
        Voxel((mat as u32) | ((r as u32) << 8) | ((g as u32) << 16) | ((b as u32) << 24))
    }

    #[inline]
    pub fn from_linear(mat: Mat, linear: Vec3) -> Self {
        #[inline]
        fn to_u8(v: f32) -> u8 {
            let c0 = v.clamp(0.0, 1.0);
            let s1 = c0.sqrt();
            let s2 = s1.sqrt();
            let s3 = s2.sqrt();
            let srgb = (0.585122381 * s1 + 0.783140355 * s2 - 0.368262736 * s3).clamp(0.0, 1.0);
            (srgb * 255.0 + 0.5) as u8
        }
        Voxel::new(mat, to_u8(linear.x), to_u8(linear.y), to_u8(linear.z))
    }

    #[inline]
    pub fn from_srgb_f32(mat: Mat, r: f32, g: f32, b: f32) -> Self {
        Voxel::new(
            mat,
            (r.clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
            (g.clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
            (b.clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
        )
    }

    #[inline]
    pub const fn mat(self) -> Mat {
        // Inline match keeps const/speed optimal
        match (self.0 & 0xFF) as u8 {
            0 => Mat::Air,
            1 => Mat::GrassTurf,
            2 => Mat::GrassBlade,
            3 => Mat::Wildflower,
            4 => Mat::Soil,
            5 => Mat::WetSoil,
            6 => Mat::TilledSoil,
            7 => Mat::LooseDirt,
            8 => Mat::Clay,
            9 => Mat::Sand,
            10 => Mat::Stone,
            11 => Mat::MossStone,
            12 => Mat::Wood,
            13 => Mat::PaintedWood,
            14 => Mat::RustTin,
            15 => Mat::Bark,
            16 => Mat::BirchBark,
            17 => Mat::Leaf,
            18 => Mat::Water,
            19 => Mat::ForestHumus,
            20 => Mat::Brick,
            21 => Mat::PianoWood,
            22 => Mat::PianoIvory,
            23 => Mat::PianoEbony,
            24 => Mat::Glass,
            _ => Mat::Air,
        }
    }

    #[inline]
    pub const fn rgb_u8(self) -> [u8; 3] {
        [((self.0 >> 8) & 0xFF) as u8, ((self.0 >> 16) & 0xFF) as u8, ((self.0 >> 24) & 0xFF) as u8]
    }

    /// Linear RGB colour for vertex attributes (approx sRGB -> linear via x^2.2).
    #[inline]
    pub fn linear_rgb(self) -> Vec3 {
        let [r, g, b] = self.rgb_u8();
        let f = |u: u8| {
            let x = u as f32 / 255.0;
            // Fast, accurate sRGB-to-linear curve (avoids powf per vertex)
            x * (x * (x * 0.305306011 + 0.682171111) + 0.012522878)
        };
        Vec3::new(f(r), f(g), f(b))
    }

    #[inline]
    pub const fn is_air(self) -> bool {
        (self.0 & 0xFF) == 0
    }

    /// Darken colour by a factor (used when soaking dry soil into wet soil).
    #[inline]
    pub fn with_mat_and_scale(self, mat: Mat, scale: f32) -> Self {
        let [r, g, b] = self.rgb_u8();
        Voxel::new(
            mat,
            ((r as f32 * scale).clamp(0.0, 255.0)) as u8,
            ((g as f32 * scale).clamp(0.0, 255.0)) as u8,
            ((b as f32 * scale).clamp(0.0, 255.0)) as u8,
        )
    }
}

/// Convert a world-space position (metres) to integer micro-voxel coordinates.
#[inline]
pub fn world_to_vox(p: Vec3) -> IVec3 {
    (p * VOX_PER_M).floor().as_ivec3()
}

/// Center of a voxel in world metres.
#[inline]
pub fn vox_center(v: IVec3) -> Vec3 {
    (v.as_vec3() + 0.5) * VOX
}

/// Split a global voxel coordinate into `(chunk_coord, local_xyz)`.
#[inline]
pub fn split_vox(v: IVec3) -> (IVec3, UVec3) {
    let c = v.div_euclid(IVec3::splat(CS_I));
    let l = v.rem_euclid(IVec3::splat(CS_I)).as_uvec3();
    (c, l)
}

#[inline]
pub const fn local_idx(x: usize, y: usize, z: usize) -> usize {
    (y * CS + z) * CS + x
}

/// Shared all-air voxel slab so empty chunks cost zero heap allocation until written via CoW.
fn empty_voxel_slab() -> Arc<[Voxel; CHUNK_VOL]> {
    static EMPTY: OnceLock<Arc<[Voxel; CHUNK_VOL]>> = OnceLock::new();
    Arc::clone(EMPTY.get_or_init(|| {
        let boxed: Box<[Voxel; CHUNK_VOL]> = vec![Voxel::AIR; CHUNK_VOL].into_boxed_slice().try_into().unwrap();
        Arc::from(boxed)
    }))
}

/// A `32 × 32 × 32` block of micro-voxels (128 KB), with a Noita-style 3D
/// dirty bounding box (`sim_min..=sim_max`) so cellular physics only scans
/// active regions rather than all 32,768 voxels.
pub struct Chunk {
    pub data: Arc<[Voxel; CHUNK_VOL]>,
    pub non_air: u32,
    pub has_water: bool,
    pub modified: bool,
    /// True only right after a player/sim voxel edit so it gets immediate 1-frame remeshing.
    pub urgent_mesh: bool,
    pub dirty_mesh: bool,
    pub sim_active: bool,
    pub sim_min: UVec3,
    pub sim_max: UVec3,
    pub solid_entity: Option<Entity>,
    pub grass_entity: Option<Entity>,
    pub water_entity: Option<Entity>,
    pub grass_lod: u8,
    pub mesh_lod: u8,
    pub casts_shadow: bool,
    pub has_shadow_geo: bool,
    pub solid_tris: u32,
    pub grass_tris: u32,
    pub water_tris: u32,
    /// True once a mesh has been applied for this chunk (even an empty one).
    pub meshed: bool,
    /// Contains tree leaves (set at generation): canopy chunks switch to the cheaper
    /// `0.25 m` mesh LOD closer in, where their dense, noisy faces cost the most.
    pub canopy: bool,
    /// Has grass or flowers growing in it (set at generation), however high the ground is.
    pub turf: bool,
    /// Bitmask over the 3×3×3 neighbourhood (`nb_index`) of neighbours that were not
    /// loaded when the current mesh was built, so their arrival can trigger a remesh.
    pub mesh_missing_nb: u32,
}

/// Index of neighbour offset `d` (each axis in -1..=1) within a 3×3×3 neighbourhood.
#[inline]
pub const fn nb_index(d: IVec3) -> usize {
    (((d.y + 1) * 3 + (d.z + 1)) * 3 + (d.x + 1)) as usize
}

impl Chunk {
    pub fn new_empty() -> Self {
        Chunk {
            data: empty_voxel_slab(),
            non_air: 0,
            has_water: false,
            modified: false,
            urgent_mesh: false,
            dirty_mesh: true,
            sim_active: false,
            sim_min: UVec3::splat(CS as u32),
            sim_max: UVec3::ZERO,
            solid_entity: None,
            grass_entity: None,
            water_entity: None,
            grass_lod: 0,
            mesh_lod: 0,
            casts_shadow: false,
            has_shadow_geo: false,
            solid_tris: 0,
            grass_tris: 0,
            water_tris: 0,
            meshed: false,
            canopy: false,
            turf: false,
            mesh_missing_nb: 0,
        }
    }

    fn from_cached(cached: CachedChunk) -> Self {
        Chunk {
            data: cached.data,
            non_air: cached.non_air,
            has_water: cached.has_water,
            modified: cached.modified,
            urgent_mesh: false,
            dirty_mesh: true,
            sim_active: false,
            sim_min: UVec3::splat(CS as u32),
            sim_max: UVec3::ZERO,
            solid_entity: None,
            grass_entity: None,
            water_entity: None,
            grass_lod: 0,
            mesh_lod: 0,
            casts_shadow: false,
            has_shadow_geo: cached.has_shadow_geo,
            solid_tris: 0,
            grass_tris: 0,
            water_tris: 0,
            meshed: false,
            canopy: cached.canopy,
            turf: cached.turf,
            mesh_missing_nb: 0,
        }
    }

    /// Expand this chunk's active simulation dirty-box around local `(x, y, z)` with 2-voxel margin.
    #[inline]
    pub fn wake_local(&mut self, x: u32, y: u32, z: u32) {
        let lo = UVec3::new(x.saturating_sub(2), y.saturating_sub(2), z.saturating_sub(2));
        let hi = UVec3::new((x + 2).min(CS as u32 - 1), (y + 2).min(CS as u32 - 1), (z + 2).min(CS as u32 - 1));
        if !self.sim_active {
            self.sim_min = lo;
            self.sim_max = hi;
            self.sim_active = true;
        } else {
            self.sim_min = self.sim_min.min(lo);
            self.sim_max = self.sim_max.max(hi);
        }
    }

    /// Wake the entire chunk (used when needed for broad boundary events).
    #[inline]
    #[allow(dead_code)]
    pub fn wake_all(&mut self) {
        self.sim_min = UVec3::ZERO;
        self.sim_max = UVec3::splat(CS as u32 - 1);
        self.sim_active = true;
    }

    #[inline]
    pub fn get(&self, x: usize, y: usize, z: usize) -> Voxel {
        self.data[local_idx(x, y, z)]
    }

    #[inline]
    pub fn set(&mut self, x: usize, y: usize, z: usize, v: Voxel) {
        let i = local_idx(x, y, z);
        let old = self.data[i];
        if old == v {
            return;
        }
        if old.is_air() && !v.is_air() {
            self.non_air += 1;
        } else if !old.is_air() && v.is_air() {
            self.non_air = self.non_air.saturating_sub(1);
        }
        if v.mat() == Mat::Water {
            self.has_water = true;
        }
        Arc::make_mut(&mut self.data)[i] = v;
        self.dirty_mesh = true;
    }
}

/// Result of a 3D DDA raycast into the micro-voxel world.
#[derive(Clone, Copy, Debug)]
pub struct VoxelHit {
    /// Coordinate of the struck voxel.
    pub vox: IVec3,
    /// Coordinate of the air/water voxel just before the hit (for placement).
    pub prev: IVec3,
    /// Outward face normal of the struck voxel.
    #[allow(dead_code)]
    pub normal: IVec3,
    /// Distance along the ray in metres.
    pub dist: f32,
    /// The voxel that was hit.
    pub voxel: Voxel,
}

/// Default max non-empty chunks retained in RAM after unloading (`2048 × 128 KB = 256 MB` max).
pub const DEFAULT_CHUNK_CACHE_CAP: usize = 2048;
/// Max empty-chunk coordinates remembered (0 voxel bytes each, ~256 KB total).
const MAX_EMPTY_CHUNK_CACHE: usize = 16_384;

/// Compact snapshot of an unloaded non-empty chunk kept in memory for instant reload.
struct CachedChunk {
    data: Arc<[Voxel; CHUNK_VOL]>,
    non_air: u32,
    has_water: bool,
    modified: bool,
    has_shadow_geo: bool,
    canopy: bool,
    turf: bool,
    last_used: u64,
}

/// Bounded in-memory LRU cache for unloaded micro-voxel chunks so revisiting areas
/// skips procedural chunk generation completely.
pub struct ChunkCache {
    entries: HashMap<IVec3, CachedChunk>,
    empty_chunks: HashSet<IVec3>,
    clock: u64,
    max_entries: usize,
}

impl Default for ChunkCache {
    fn default() -> Self {
        Self::with_capacity(DEFAULT_CHUNK_CACHE_CAP)
    }
}

impl ChunkCache {
    pub fn with_capacity(max_entries: usize) -> Self {
        Self {
            entries: HashMap::new(),
            empty_chunks: HashSet::new(),
            clock: 0,
            max_entries,
        }
    }

    /// Stash an unloaded chunk into the cache. Empty chunks are stored as 0-byte markers.
    pub fn put(&mut self, coord: IVec3, chunk: Chunk) {
        if chunk.non_air == 0 {
            self.entries.remove(&coord);
            if self.empty_chunks.len() >= MAX_EMPTY_CHUNK_CACHE {
                self.empty_chunks.clear();
            }
            self.empty_chunks.insert(coord);
            return;
        }
        self.empty_chunks.remove(&coord);
        if self.max_entries == 0 {
            return;
        }
        self.clock = self.clock.wrapping_add(1);
        self.entries.insert(
            coord,
            CachedChunk {
                data: chunk.data,
                non_air: chunk.non_air,
                has_water: chunk.has_water,
                modified: chunk.modified,
                has_shadow_geo: chunk.has_shadow_geo,
                canopy: chunk.canopy,
                turf: chunk.turf,
                last_used: self.clock,
            },
        );
        // Batch-evict the oldest entries once over capacity + slack (amortized O(1)).
        let slack = (self.max_entries / 16).max(1).min(128);
        if self.entries.len() > self.max_entries + slack {
            self.evict_to(self.max_entries);
        }
    }

    /// Restore a cached chunk if present, removing it from the cache.
    pub fn take(&mut self, coord: IVec3) -> Option<Chunk> {
        if self.empty_chunks.remove(&coord) {
            return Some(Chunk::new_empty());
        }
        self.entries.remove(&coord).map(Chunk::from_cached)
    }

    pub fn non_empty_len(&self) -> usize {
        self.entries.len()
    }

    pub fn empty_len(&self) -> usize {
        self.empty_chunks.len()
    }

    fn evict_to(&mut self, target: usize) {
        let len = self.entries.len();
        if len <= target {
            return;
        }
        let to_drop = len - target;
        let mut ages: Vec<(IVec3, u64)> = self.entries.iter().map(|(&c, e)| (c, e.last_used)).collect();
        ages.select_nth_unstable_by_key(to_drop - 1, |&(_, t)| t);
        for &(c, _) in &ages[..to_drop] {
            self.entries.remove(&c);
        }
    }
}

/// The live 3D micro-voxel world resource.
#[derive(Resource, Default)]
pub struct VoxelWorld {
    pub chunks: HashMap<IVec3, Chunk>,
    /// In-memory LRU cache of recently unloaded chunks for zero-gen backtracking.
    pub chunk_cache: ChunkCache,
    /// Chunks that need their meshes rebuilt.
    pub dirty_meshes: HashSet<IVec3>,
    /// Chunks with active falling dirt, flowing water, or soaking moisture.
    pub active_sim: HashSet<IVec3>,
    /// Voxels modified by the player or emergent sim, indexed by chunk coordinate for O(1) lookup.
    pub overrides_by_chunk: HashMap<IVec3, HashMap<IVec3, Voxel>>,
    /// Last chunk the streamer was centered on.
    pub stream_center: Option<IVec2>,
    /// Queued missing chunks waiting for generation under per-frame budget (nearest first).
    pub pending_gen: VecDeque<IVec3>,
    /// Cached `(min_cy, max_cy)` per XZ chunk column so we never recompute `terrain::height` every frame.
    pub col_ranges: HashMap<IVec2, (i32, i32)>,
    /// Simulation tick counter for deterministic alternating scan order.
    pub sim_tick: u64,
}

impl VoxelWorld {
    /// Read a voxel from loaded chunks, returning `Voxel::AIR` if unloaded.
    #[inline]
    pub fn get(&self, v: IVec3) -> Voxel {
        let (c, l) = split_vox(v);
        match self.chunks.get(&c) {
            Some(ch) => ch.get(l.x as usize, l.y as usize, l.z as usize),
            None => Voxel::AIR,
        }
    }

    /// True if the chunk containing voxel `v` is currently loaded.
    #[inline]
    pub fn is_loaded(&self, v: IVec3) -> bool {
        let (c, _) = split_vox(v);
        self.chunks.contains_key(&c)
    }

    /// Write a voxel, recording the override, marking mesh & neighbor meshes dirty,
    /// and waking up cellular simulation in this chunk and adjacent chunks.
    pub fn set(&mut self, v: IVec3, vox: Voxel) {
        self.set_inner(v, vox, true);
    }

    /// Internal write used by simulation ticks (records override so sim changes persist).
    pub fn set_sim(&mut self, v: IVec3, vox: Voxel) {
        self.set_inner(v, vox, true);
    }

    /// Return all player/sim voxel overrides belonging to chunk `c` in O(1) chunk lookup.
    pub fn local_overrides_for(&self, c: IVec3) -> Vec<(IVec3, Voxel)> {
        match self.overrides_by_chunk.get(&c) {
            Some(map) => map.iter().map(|(&v, &vox)| (v, vox)).collect(),
            None => Vec::new(),
        }
    }

    /// Replace every change made to the generated world with `overrides`. The chunks
    /// that differ are dropped, to be made afresh by the streamer's next flush.
    /// Returns the dropped chunks' mesh entities, for the caller to despawn.
    pub fn restore_overrides(&mut self, overrides: HashMap<IVec3, HashMap<IVec3, Voxel>>) -> Vec<Entity> {
        let touched: HashSet<IVec3> = self.overrides_by_chunk.keys().chain(overrides.keys()).copied().collect();
        self.overrides_by_chunk = overrides;
        let mut gone = vec![];
        for &c in &touched {
            if let Some(ch) = self.chunks.remove(&c) {
                gone.extend([ch.solid_entity, ch.grass_entity, ch.water_entity].into_iter().flatten());
            }
            self.chunk_cache.take(c);
            self.active_sim.remove(&c);
        }
        for &c in &touched {
            for i in 0..27 {
                let n = c + IVec3::new(i % 3 - 1, i / 9 - 1, (i / 3) % 3 - 1);
                if self.chunks.contains_key(&n) {
                    self.dirty_meshes.insert(n);
                }
            }
            self.dirty_meshes.remove(&c);
        }
        // makes the streamer flush: everything in view is there on the next frame
        self.stream_center = None;
        gone
    }

    fn set_inner(&mut self, v: IVec3, vox: Voxel, wake_sim: bool) {
        let (c, l) = split_vox(v);
        let Some(ch) = self.chunks.get_mut(&c) else {
            return;
        };
        let old = ch.get(l.x as usize, l.y as usize, l.z as usize);
        if old == vox {
            return;
        }
        ch.set(l.x as usize, l.y as usize, l.z as usize, vox);
        ch.modified = true;
        ch.urgent_mesh = true;
        self.overrides_by_chunk.entry(c).or_default().insert(v, vox);
        self.dirty_meshes.insert(c);
        if wake_sim {
            ch.wake_local(l.x, l.y, l.z);
            self.active_sim.insert(c);
        }

        // If on a chunk boundary, mark neighbor chunks dirty so cross-chunk faces & AO stay seamless
        let mark_nb = |dirty: &mut HashSet<IVec3>, sim: &mut HashSet<IVec3>, chunks: &mut HashMap<IVec3, Chunk>, nc: IVec3, nx: u32, ny: u32, nz: u32| {
            if let Some(nch) = chunks.get_mut(&nc) {
                nch.dirty_mesh = true;
                dirty.insert(nc);
                if wake_sim {
                    nch.wake_local(nx, ny, nz);
                    sim.insert(nc);
                }
            }
        };
        let lx = l.x as i32;
        let ly = l.y as i32;
        let lz = l.z as i32;
        for dx in -1..=1 {
            if (dx == -1 && lx > 0) || (dx == 1 && lx < CS_I - 1) {
                continue;
            }
            for dy in -1..=1 {
                if (dy == -1 && ly > 0) || (dy == 1 && ly < CS_I - 1) {
                    continue;
                }
                for dz in -1..=1 {
                    if (dz == -1 && lz > 0) || (dz == 1 && lz < CS_I - 1) {
                        continue;
                    }
                    if dx == 0 && dy == 0 && dz == 0 {
                        continue;
                    }
                    let nx = if dx == -1 { CS as u32 - 1 } else if dx == 1 { 0 } else { l.x };
                    let ny = if dy == -1 { CS as u32 - 1 } else if dy == 1 { 0 } else { l.y };
                    let nz = if dz == -1 { CS as u32 - 1 } else if dz == 1 { 0 } else { l.z };
                    mark_nb(&mut self.dirty_meshes, &mut self.active_sim, &mut self.chunks, c + IVec3::new(dx, dy, dz), nx, ny, nz);
                }
            }
        }
    }

    /// Exact 3D DDA raycast (Amanatides & Woo) against loaded micro-voxels.
    pub fn raycast(&self, origin: Vec3, dir: Vec3, max_dist: f32) -> Option<VoxelHit> {
        let d = dir.normalize_or_zero();
        if d.length_squared() < 1e-6 {
            return None;
        }
        let p = origin * VOX_PER_M;
        let mut cell = p.floor().as_ivec3();
        let step = IVec3::new(
            if d.x >= 0.0 { 1 } else { -1 },
            if d.y >= 0.0 { 1 } else { -1 },
            if d.z >= 0.0 { 1 } else { -1 },
        );
        let t_delta = Vec3::new(
            if d.x.abs() > 1e-7 { (1.0 / d.x).abs() } else { 1e20 },
            if d.y.abs() > 1e-7 { (1.0 / d.y).abs() } else { 1e20 },
            if d.z.abs() > 1e-7 { (1.0 / d.z).abs() } else { 1e20 },
        );
        let mut t_max = Vec3::new(
            if d.x >= 0.0 { (cell.x as f32 + 1.0 - p.x) * t_delta.x } else { (p.x - cell.x as f32) * t_delta.x },
            if d.y >= 0.0 { (cell.y as f32 + 1.0 - p.y) * t_delta.y } else { (p.y - cell.y as f32) * t_delta.y },
            if d.z >= 0.0 { (cell.z as f32 + 1.0 - p.z) * t_delta.z } else { (p.z - cell.z as f32) * t_delta.z },
        );
        let max_vox_dist = max_dist * VOX_PER_M;
        let mut t = 0.0f32;
        let mut prev = cell;
        let mut normal = IVec3::Y;

        for _ in 0..256 {
            let vox = self.get(cell);
            if vox.mat().is_targetable() {
                return Some(VoxelHit {
                    vox: cell,
                    prev,
                    normal,
                    dist: t * VOX,
                    voxel: vox,
                });
            }
            prev = cell;
            if t_max.x < t_max.y && t_max.x < t_max.z {
                t = t_max.x;
                t_max.x += t_delta.x;
                cell.x += step.x;
                normal = IVec3::new(-step.x, 0, 0);
            } else if t_max.y < t_max.z {
                t = t_max.y;
                t_max.y += t_delta.y;
                cell.y += step.y;
                normal = IVec3::new(0, -step.y, 0);
            } else {
                t = t_max.z;
                t_max.z += t_delta.z;
                cell.z += step.z;
                normal = IVec3::new(0, 0, -step.z);
            }
            if t > max_vox_dist {
                break;
            }
        }
        None
    }

    /// Highest solid voxel surface near `(p.x, p.y)` that the player can stand on
    /// from current foot height `feet` (stepping up at most `STEP = 0.45 m`).
    /// Falls back to procedural `house::floor_at` if chunks aren't loaded there yet.
    pub fn floor_at(&self, p: Vec2, feet: f32) -> f32 {
        let probe = world_to_vox(Vec3::new(p.x, feet, p.y));
        if !self.is_loaded(probe) {
            return crate::house::floor_at(p, feet);
        }
        let vx0 = ((p.x - 0.18) * VOX_PER_M).floor() as i32;
        let vx1 = ((p.x + 0.18) * VOX_PER_M).floor() as i32;
        let vz0 = ((p.y - 0.18) * VOX_PER_M).floor() as i32;
        let vz1 = ((p.y + 0.18) * VOX_PER_M).floor() as i32;
        let y_hi = ((feet + 0.48) * VOX_PER_M).floor() as i32;
        let y_lo = ((feet - 6.0) * VOX_PER_M).floor() as i32;

        let mut best = f32::NEG_INFINITY;
        for vz in vz0..=vz1 {
            for vx in vx0..=vx1 {
                for vy in (y_lo..=y_hi).rev() {
                    let m = self.get(IVec3::new(vx, vy, vz)).mat();
                    if m.is_solid() {
                        // Ensure headroom of at least 1.5 m above this surface before treating as step-up floor
                        let head_clear = !self.get(IVec3::new(vx, vy + 2, vz)).mat().is_solid()
                            && !self.get(IVec3::new(vx, vy + 8, vz)).mat().is_solid();
                        if head_clear || (vy as f32 + 1.0) * VOX <= feet + 0.15 {
                            best = best.max((vy + 1) as f32 * VOX);
                            break;
                        }
                    }
                }
            }
        }
        if best.is_finite() {
            best
        } else {
            crate::terrain::height(p)
        }
    }

    /// Push a walking player (`body = 0.26 m` radius) out of solid micro-voxel walls
    /// between `feet + 0.46 m` and `feet + 1.72 m`.
    pub fn push_out(&self, mut p: Vec2, feet: f32) -> Vec2 {
        let probe = world_to_vox(Vec3::new(p.x, feet + 0.9, p.y));
        if !self.is_loaded(probe) {
            return crate::house::push_out(p, feet);
        }
        let body = 0.26f32;
        let y_lo = ((feet + 0.46) * VOX_PER_M).floor() as i32;
        let y_hi = ((feet + 1.72) * VOX_PER_M).floor() as i32;

        for _ in 0..3 {
            let vx0 = ((p.x - body - 0.02) * VOX_PER_M).floor() as i32;
            let vx1 = ((p.x + body + 0.02) * VOX_PER_M).floor() as i32;
            let vz0 = ((p.y - body - 0.02) * VOX_PER_M).floor() as i32;
            let vz1 = ((p.y + body + 0.02) * VOX_PER_M).floor() as i32;

            for vz in vz0..=vz1 {
                for vx in vx0..=vx1 {
                    let mut blocked = false;
                    for vy in y_lo..=y_hi {
                        if self.get(IVec3::new(vx, vy, vz)).mat().is_solid() {
                            blocked = true;
                            break;
                        }
                    }
                    if !blocked {
                        continue;
                    }
                    let lo = Vec2::new(vx as f32 * VOX - body, vz as f32 * VOX - body);
                    let hi = Vec2::new((vx + 1) as f32 * VOX + body, (vz + 1) as f32 * VOX + body);
                    if p.x <= lo.x || p.x >= hi.x || p.y <= lo.y || p.y >= hi.y {
                        continue;
                    }
                    let pushes = [
                        (p.x - lo.x, Vec2::new(lo.x, p.y)),
                        (hi.x - p.x, Vec2::new(hi.x, p.y)),
                        (p.y - lo.y, Vec2::new(p.x, lo.y)),
                        (hi.y - p.y, Vec2::new(p.x, hi.y)),
                    ];
                    p = pushes.iter().min_by(|a, b| a.0.total_cmp(&b.0)).unwrap().1;
                }
            }
        }
        p
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pack_unpack_voxel_roundtrip() {
        let v = Voxel::new(Mat::MossStone, 123, 210, 47);
        assert_eq!(v.mat(), Mat::MossStone);
        assert_eq!(v.rgb_u8(), [123, 210, 47]);
        assert!(!v.is_air());
        assert!(Voxel::AIR.is_air());
    }

    #[test]
    fn split_vox_handles_negatives() {
        let (c, l) = split_vox(IVec3::new(-1, -33, 32));
        assert_eq!(c, IVec3::new(-1, -2, 1));
        assert_eq!(l, UVec3::new(31, 31, 0));
    }

    #[test]
    fn raycast_hits_single_voxel_and_reports_normal() {
        let mut world = VoxelWorld::default();
        world.chunks.insert(IVec3::ZERO, Chunk::new_empty());
        world.set(IVec3::new(4, 2, 4), Voxel::new(Mat::Stone, 140, 140, 140));
        let origin = Vec3::new(0.55, 1.5, 0.55);
        let hit = world.raycast(origin, Vec3::NEG_Y, 4.0).expect("should hit stone voxel");
        assert_eq!(hit.vox, IVec3::new(4, 2, 4));
        assert_eq!(hit.normal, IVec3::Y);
        assert_eq!(hit.prev, IVec3::new(4, 3, 4));
    }

    #[test]
    fn chunk_cache_restores_non_empty_and_empty_chunks() {
        let mut cache = ChunkCache::with_capacity(4);
        let mut ch = Chunk::new_empty();
        let stone = Voxel::new(Mat::Stone, 120, 120, 120);
        ch.set(3, 4, 5, stone);
        ch.modified = true;
        ch.urgent_mesh = true;

        cache.put(IVec3::new(1, 0, 2), ch);
        cache.put(IVec3::new(9, 3, 9), Chunk::new_empty());
        assert_eq!(cache.non_empty_len(), 1);
        assert_eq!(cache.empty_len(), 1);

        let restored = cache.take(IVec3::new(1, 0, 2)).expect("non-empty chunk should hit cache");
        assert_eq!(restored.get(3, 4, 5), stone);
        assert_eq!(restored.non_air, 1);
        assert!(restored.modified);
        assert!(!restored.urgent_mesh, "restored chunk should use async mesh pool, not sync urgent remesh");

        let restored_empty = cache.take(IVec3::new(9, 3, 9)).expect("empty chunk should hit cache");
        assert_eq!(restored_empty.non_air, 0);
        assert!(cache.take(IVec3::new(1, 0, 2)).is_none());
    }

    #[test]
    fn chunk_cache_evicts_oldest_entries_past_capacity() {
        let mut cache = ChunkCache::with_capacity(2);
        let stone = Voxel::new(Mat::Stone, 100, 80, 60);
        for i in 0..5 {
            let mut ch = Chunk::new_empty();
            ch.set(0, 0, 0, stone);
            cache.put(IVec3::new(i, 0, 0), ch);
        }
        assert!(cache.non_empty_len() <= 3);
        assert!(cache.take(IVec3::new(0, 0, 0)).is_none(), "oldest chunk should be evicted");
        assert!(cache.take(IVec3::new(4, 0, 0)).is_some(), "newest chunk should remain cached");
    }

    #[test]
    fn local_overrides_are_indexed_per_chunk() {
        let mut world = VoxelWorld::default();
        world.chunks.insert(IVec3::ZERO, Chunk::new_empty());
        world.chunks.insert(IVec3::new(1, 0, 0), Chunk::new_empty());

        let v0 = IVec3::new(2, 3, 4);
        let v1 = IVec3::new(CS_I + 1, 2, 3);
        let stone = Voxel::new(Mat::Stone, 150, 150, 150);
        let water = Voxel::new(Mat::Water, 50, 100, 180);
        world.set(v0, stone);
        world.set(v1, water);

        assert_eq!(world.local_overrides_for(IVec3::ZERO), vec![(v0, stone)]);
        assert_eq!(world.local_overrides_for(IVec3::new(1, 0, 0)), vec![(v1, water)]);
        assert!(world.local_overrides_for(IVec3::new(2, 0, 0)).is_empty());
    }
}
