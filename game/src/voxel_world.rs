//! Static world stamps and procedural chunk generator for the `0.125 m` (`VOX`)
//! 3D micro-voxel world:
//! - `WorldStamps`: pre-rasterizes the Pennsylvania stone farmhouse (with vaulted
//!   interior, windows, doors, porch, corrugated rusty tin roof, chimney, hearth,
//!   and upright walnut piano), white fences & gate, all
//!   45 placed trees & boulders from `farm.rs`, the yard trestle table, and
//!   (in `demo` mode) the furrowed crop plot and river-fed irrigation channel.
//! - `generate_chunk`: generates `32 × 32 × 32` micro-voxel terrain strata,
//!   painterly meadow turf, wildflowers, river water, and overlays stamps + live
//!   player/simulation overrides.
//! - `distant_voxel_mesh`: generates stepped macro-voxel horizon chunks (`1 m` /
//!   `2 m`) outside the live micro-voxel ring, including simplified voxel tree
//!   and boulder silhouettes.

use std::sync::Arc;

use bevy::{
    asset::RenderAssetUsages,
    mesh::Indices,
    platform::collections::HashMap,
    prelude::*,
    render::render_resource::PrimitiveTopology,
};

use crate::catalog::{self, removed};
use crate::farm::{self, PAINTED, seg_dist, srgb};
use crate::forest;
use crate::house::{self, HOUSE_ORIGIN, HX, HZ, IX, IZ, PIANO_ORIGIN, PORCH_X, PORCH_Z1, Y_EAVE, Y_FLOOR, Y_PORCH};
use crate::items::{self, TABLE_AT, TABLE_HALF};
use crate::map::Kind;
use crate::terrain::{self, CHUNK as FAR_CHUNK, RIVER_HALF, WATER_Y, fbm, hash2, pcg, river_dist, smoothstep, vnoise};
use crate::voxel::{CHUNK_VOL, CS, CS_I, Chunk, Mat, VOX, VOX_PER_M, Voxel, local_idx, split_vox, vox_center, world_to_vox};

/// Sentinel stored in temporary `StampBuf` chunks to denote an explicit
/// `Voxel::AIR` carve (distinct from `0` = untouched cell).
const UNTOUCHED: u32 = 0;
const STAMP_AIR: u32 = 0x0100_0000;

/// Pre-rasterized static scene voxels keyed by `32 × 32 × 32` chunk coordinate.
/// Cheaply `Clone`-able via `Arc` so background streaming tasks can read stamps without blocking.
#[derive(Resource, Clone)]
pub struct WorldStamps {
    pub chunks: Arc<HashMap<IVec3, Vec<(u16, Voxel)>>>,
    /// Highest chunk Y containing a non-air stamp in column `(cx, cz)`.
    pub col_max_cy: Arc<HashMap<IVec2, i32>>,
    #[allow(dead_code)]
    pub demo: bool,
}

// ---------------------------------------------------------------------------
// Hash & color helpers
// ---------------------------------------------------------------------------

#[inline]
fn hash3(v: IVec3, seed: u32) -> f32 {
    let h = pcg(
        pcg((v.x as u32).wrapping_mul(73856093) ^ seed.wrapping_mul(0x9e37_79b9))
            ^ (v.y as u32).wrapping_mul(19349663)
            ^ (v.z as u32).wrapping_mul(83492791),
    );
    (h >> 8) as f32 / 16_777_216.0
}

#[inline]
fn vnoise3(p: Vec3, seed: u32) -> f32 {
    let fl = p.floor();
    let i = fl.as_ivec3();
    let f = p - fl;
    let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    let c000 = hash3(i, seed);
    let c100 = hash3(i + IVec3::new(1, 0, 0), seed);
    let c010 = hash3(i + IVec3::new(0, 1, 0), seed);
    let c110 = hash3(i + IVec3::new(1, 1, 0), seed);
    let c001 = hash3(i + IVec3::new(0, 0, 1), seed);
    let c101 = hash3(i + IVec3::new(1, 0, 1), seed);
    let c011 = hash3(i + IVec3::new(0, 1, 1), seed);
    let c111 = hash3(i + IVec3::new(1, 1, 1), seed);
    let x00 = c000 + (c100 - c000) * u.x;
    let x10 = c010 + (c110 - c010) * u.x;
    let x01 = c001 + (c101 - c001) * u.x;
    let x11 = c011 + (c111 - c011) * u.x;
    let y0 = x00 + (x10 - x00) * u.y;
    let y1 = x01 + (x11 - x01) * u.y;
    (y0 + (y1 - y0) * u.z) * 2.0 - 1.0
}

/// Painterly meadow colour in linear RGB — lush sunlit Monet greens with clover-mint
/// hollows and warm golden buttercup highlights.
#[inline]
fn meadow_colour(p: Vec2) -> Vec3 {
    let (clover, straw, _) = turf_patches(p);
    meadow_colour_with(p, clover, straw, yard_mown(p))
}

/// 1–4 m patches that break up the turf with texture rather than colour:
/// blue-green clover, straw-yellow seeding grass, and a few small bare scuffs
/// of earth. Each is 0..1; clover covers roughly a fifth of the meadow, bare
/// earth only a few percent.
#[inline]
fn turf_patches(p: Vec2) -> (f32, f32, f32) {
    let clover = smoothstep(0.22, 0.42, fbm(p / 2.8 + Vec2::new(5.3, -11.7), 2, 81));
    let straw = smoothstep(0.12, 0.42, fbm(p / 4.5 + Vec2::new(-21.0, 4.4), 2, 82)) * (1.0 - clover);
    let bare = smoothstep(0.64, 0.74, fbm(p / 2.2 + Vec2::new(13.9, 27.1), 2, 83)) * (1.0 - clover);
    (clover, straw, bare)
}

/// 1 inside the yard fence, where the grass is kept short; 0 out in the long
/// meadow grass, with a soft edge along the fence line.
#[inline]
fn yard_mown(p: Vec2) -> f32 {
    // negative inside the fenced rectangle x -17..2, z -12..12 (farm.rs)
    let d = (p.x - 2.0).max(-17.0 - p.x).max(p.y - 12.0).max(-12.0 - p.y);
    1.0 - smoothstep(-0.6, 0.3, d)
}

#[inline]
fn meadow_colour_with(p: Vec2, clover: f32, straw: f32, mown: f32) -> Vec3 {
    let f = smoothstep(0.02, 0.34, fbm(p / 210.0 + Vec2::new(-90.0, 30.0), 3, 50));
    let lush = fbm(p / 65.0 + Vec2::new(-3.0, 8.0), 2, 60);
    let moist = fbm(p / 150.0 + Vec2::new(40.0, -20.0), 2, 61);
    let mut c = srgb(0.22, 0.62, 0.17).lerp(srgb(0.52, 0.78, 0.16), smoothstep(-0.28, 0.36, lush));
    c = c.lerp(srgb(0.76, 0.72, 0.22), smoothstep(0.05, 0.38, -moist) * 0.45);
    c = c.lerp(srgb(0.11, 0.48, 0.26), f * 0.52);
    // mid-scale texture: cool clover hollows, warm seeding grass (less of it on the mown lawn)
    c = c.lerp(srgb(0.10, 0.44, 0.27), clover * 0.5);
    c = c.lerp(srgb(0.60, 0.68, 0.24), straw * 0.28 * (1.0 - 0.6 * mown));
    // the mown yard: a little more even and fresh than the meadow beyond the fence
    c = c.lerp(srgb(0.30, 0.66, 0.19), mown * 0.25);
    // the woods up the road: dark moss and litter instead of sunlit grass
    let fd = forest::depth(p);
    if fd > 0.0 {
        c = c.lerp(forest::floor_colour(p), fd * 0.9);
    }
    c * (0.91 + 0.18 * vnoise(p / 6.5, 62))
}

/// The hills' bare rock at a world point (linear): beds of warm grey, ochre and pale
/// stone lying one on another, gently tilted, each made of blocks a shade apart, with
/// moss in the damp places.
pub fn rock_colour(w: Vec3) -> Vec3 {
    let lie = w.y + 1.3 * vnoise(w.xz() / 26.0, 951) + 0.035 * w.x + 0.02 * w.z;
    let bed = (lie / 0.5).floor() as i32;
    let c = match (hash2(IVec2::new(bed, 7), 952) * 10.0) as i32 {
        0..=3 => srgb(0.60, 0.56, 0.49),
        4 | 5 => srgb(0.50, 0.46, 0.40),
        6 | 7 => srgb(0.63, 0.53, 0.38),
        8 => srgb(0.68, 0.63, 0.54),
        _ => srgb(0.56, 0.44, 0.34),
    };
    let block = IVec3::new(((w.x + 0.3 * bed as f32) / 0.75).floor() as i32, bed, ((w.z - 0.4 * bed as f32) / 0.75).floor() as i32);
    let moss = smoothstep(0.12, 0.42, vnoise3(w / Vec3::new(3.2, 1.6, 3.2), 953));
    (c * (0.80 + 0.40 * hash3(block, 954))).lerp(srgb(0.27, 0.40, 0.16), moss * 0.6)
}

/// What grows on the high ground, 0..1 each: heather, and bracken lower down the slope.
#[inline]
fn hill_cover(p: Vec2, h: f32) -> (f32, f32) {
    if h < 3.0 {
        return (0.0, 0.0);
    }
    let open = 1.0 - forest::depth(p);
    let edge = h + 5.0 * vnoise(p / 24.0, 85);
    let heather = smoothstep(7.0, 15.0, edge) * smoothstep(-0.12, 0.20, fbm(p / 19.0 + Vec2::new(2.0, 31.0), 2, 86)) * open;
    let bracken = smoothstep(3.5, 7.5, edge) * smoothstep(0.02, 0.30, fbm(p / 15.0 + Vec2::new(-12.0, 3.0), 2, 87)) * (1.0 - heather) * open;
    (heather, bracken)
}

/// The turf's colour with the hill's own plants over it.
#[inline]
fn hill_colour(c: Vec3, p: Vec2, heather: f32, bracken: f32) -> Vec3 {
    if heather + bracken <= 0.0 {
        return c;
    }
    let bloom = smoothstep(-0.4, 0.5, vnoise(p / 5.0, 88));
    c.lerp(srgb(0.52, 0.42, 0.16), bracken * 0.55).lerp(srgb(0.34, 0.30, 0.24).lerp(srgb(0.58, 0.32, 0.52), bloom), heather * 0.66)
}

#[inline]
fn track_dist(p: Vec2, tracks: &[Vec<Vec2>]) -> f32 {
    let mut d = 1e6_f32;
    for l in tracks {
        for w in l.windows(2) {
            d = d.min(seg_dist(p, w[0], w[1]));
        }
    }
    d
}

#[inline]
fn track_wear(p: Vec2, tracks: &[Vec<Vec2>]) -> f32 {
    let d = track_dist(p, tracks);
    let rut = 1.0 - smoothstep(0.16, 0.42, (d - 0.8).abs());
    let hump = 0.35 * (1.0 - smoothstep(0.25, 0.5, d));
    let w = (rut * 0.95).max(hump);
    (w * (0.85 + 0.3 * vnoise(p / 1.7, 66))).clamp(0.0, 1.0)
}

#[inline]
fn path_dist(p: Vec2) -> f32 {
    const PATHS: [&[Vec2]; 2] = [
        &[Vec2::new(2.2, 0.6), Vec2::new(-0.8, -0.4), Vec2::new(-4.8, -5.8), Vec2::new(-7.9, -8.7)],
        &[Vec2::new(2.6, -0.4), Vec2::new(2.8, -8.5), Vec2::new(0.2, -15.3)],
    ];
    let mut d = 1e6_f32;
    for path in PATHS {
        for w in path.windows(2) {
            d = d.min(seg_dist(p, w[0], w[1]));
        }
    }
    d
}

#[inline]
fn path_wear(p: Vec2) -> f32 {
    let d = path_dist(p) + 0.14 * vnoise(p * 1.1, 67);
    (1.0 - smoothstep(0.18, 0.52, d)) * (0.85 + 0.25 * vnoise(p / 1.3, 68))
}

#[inline]
fn tree_bare_and_shade(p: Vec2, trees: &[farm::Tree]) -> (f32, f32) {
    let mut bare = 0.0_f32;
    let mut shade = 0.0_f32;
    let bare_noise = 0.55 * vnoise(p * 0.9, 120);
    for t in trees {
        let d = p.distance(t.at);
        if d < t.crown + 1.5 {
            let inner = (t.trunk * 0.9).max(0.25);
            let outer = t.trunk * 2.3 + 0.75;
            bare = bare.max(1.0 - smoothstep(inner, outer, d + bare_noise));
            shade = shade.max(smoothstep(t.crown, t.crown * 0.5, d));
        }
    }
    (bare, shade)
}

// ---------------------------------------------------------------------------
// Fast chunk-buffered temporary stamp builder
// ---------------------------------------------------------------------------

struct StampBuf {
    chunks: HashMap<IVec3, Box<[u32; CHUNK_VOL]>>,
}

impl StampBuf {
    fn new() -> Self {
        StampBuf { chunks: HashMap::with_capacity(256) }
    }

    #[inline]
    fn get(&self, v: IVec3) -> Option<Voxel> {
        let (c, l) = split_vox(v);
        let ch = self.chunks.get(&c)?;
        let raw = ch[local_idx(l.x as usize, l.y as usize, l.z as usize)];
        if raw == UNTOUCHED {
            None
        } else if raw == STAMP_AIR {
            Some(Voxel::AIR)
        } else {
            Some(Voxel(raw))
        }
    }

    #[inline]
    fn set(&mut self, v: IVec3, vox: Voxel) {
        let (c, l) = split_vox(v);
        let raw = if vox.is_air() { STAMP_AIR } else { vox.0 };
        let ch = self
            .chunks
            .entry(c)
            .or_insert_with(|| vec![UNTOUCHED; CHUNK_VOL].into_boxed_slice().try_into().unwrap());
        ch[local_idx(l.x as usize, l.y as usize, l.z as usize)] = raw;
    }

    #[inline]
    fn set_unless_bark(&mut self, v: IVec3, vox: Voxel) {
        let (c, l) = split_vox(v);
        let raw = if vox.is_air() { STAMP_AIR } else { vox.0 };
        let ch = self
            .chunks
            .entry(c)
            .or_insert_with(|| vec![UNTOUCHED; CHUNK_VOL].into_boxed_slice().try_into().unwrap());
        let slot = &mut ch[local_idx(l.x as usize, l.y as usize, l.z as usize)];
        let cur = *slot;
        if cur != UNTOUCHED && cur != STAMP_AIR && matches!(Voxel(cur).mat(), Mat::Bark | Mat::BirchBark) {
            return;
        }
        *slot = raw;
    }

    fn merge_from(&mut self, other: StampBuf) {
        for (coord, data) in other.chunks {
            match self.chunks.get_mut(&coord) {
                Some(dst) => {
                    for (d, &s) in dst.iter_mut().zip(data.iter()) {
                        if s == UNTOUCHED {
                            continue;
                        }
                        let s_is_bark = s != STAMP_AIR && matches!(Voxel(s).mat(), Mat::Bark | Mat::BirchBark);
                        if !s_is_bark && *d != UNTOUCHED && *d != STAMP_AIR && matches!(Voxel(*d).mat(), Mat::Bark | Mat::BirchBark) {
                            continue;
                        }
                        *d = s;
                    }
                }
                None => {
                    self.chunks.insert(coord, data);
                }
            }
        }
    }

    /// Fill an axis-aligned world-space box `[min, max]` inclusive of voxels whose
    /// centers fall inside (or touching bounds via `world_to_vox`).
    fn fill_box(&mut self, min: Vec3, max: Vec3, mut f: impl FnMut(IVec3, Vec3) -> Voxel) {
        let v0 = world_to_vox(min);
        let v1 = world_to_vox(max);
        for vy in v0.y..=v1.y {
            for vz in v0.z..=v1.z {
                for vx in v0.x..=v1.x {
                    let v = IVec3::new(vx, vy, vz);
                    let w = vox_center(v);
                    self.set(v, f(v, w));
                }
            }
        }
    }

    /// Fill a box using exact integer voxel bounds inclusive.
    fn fill_vox_box(&mut self, v0: IVec3, v1: IVec3, mut f: impl FnMut(IVec3, Vec3) -> Voxel) {
        for vy in v0.y..=v1.y {
            for vz in v0.z..=v1.z {
                for vx in v0.x..=v1.x {
                    let v = IVec3::new(vx, vy, vz);
                    let w = vox_center(v);
                    self.set(v, f(v, w));
                }
            }
        }
    }

    /// Stamp a thick line/beam segment from `a` to `b` with half-thickness `r`.
    fn fill_beam(&mut self, a: Vec3, b: Vec3, r: f32, mut f: impl FnMut(IVec3, Vec3) -> Voxel) {
        let len = a.distance(b);
        let steps = (len / (VOX * 0.45)).ceil().max(1.0) as usize;
        let vr = (r * VOX_PER_M).floor() as i32;
        for i in 0..=steps {
            let p = a.lerp(b, i as f32 / steps as f32);
            let vc = world_to_vox(p);
            for dy in -vr..=vr {
                for dz in -vr..=vr {
                    for dx in -vr..=vr {
                        let v = vc + IVec3::new(dx, dy, dz);
                        if vox_center(v).distance(p) <= r.max(VOX * 0.65) {
                            let w = vox_center(v);
                            self.set(v, f(v, w));
                        }
                    }
                }
            }
        }
    }

    /// Every voxel that isn't air.
    fn solid(&self) -> Vec<(IVec3, Voxel)> {
        let mut out = vec![];
        for (c, data) in &self.chunks {
            for (i, &raw) in data.iter().enumerate().filter(|&(_, &r)| r != UNTOUCHED && r != STAMP_AIR) {
                let local = IVec3::new((i % CS) as i32, (i / (CS * CS)) as i32, ((i / CS) % CS) as i32);
                out.push((*c * CS_I + local, Voxel(raw)));
            }
        }
        out
    }

    fn finish(self, demo: bool) -> WorldStamps {
        let items: Vec<(IVec3, Box<[u32; CHUNK_VOL]>)> = self.chunks.into_iter().collect();
        let n_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(8);
        let slice_len = items.len().div_ceil(n_threads).max(1);
        let mut results: Vec<Vec<(IVec3, Vec<(u16, Voxel)>, bool)>> = (0..n_threads).map(|_| Vec::new()).collect();
        std::thread::scope(|s| {
            for (ti, out) in results.iter_mut().enumerate() {
                let lo = ti * slice_len;
                if lo >= items.len() {
                    continue;
                }
                let hi = (lo + slice_len).min(items.len());
                let slice = &items[lo..hi];
                s.spawn(move || {
                    out.reserve(slice.len());
                    for (coord, data) in slice {
                        let mut entries = Vec::new();
                        let mut has_solid = false;
                        for (i, &raw) in data.iter().enumerate() {
                            if raw == UNTOUCHED {
                                continue;
                            }
                            let vox = if raw == STAMP_AIR { Voxel::AIR } else { Voxel(raw) };
                            if !vox.is_air() {
                                has_solid = true;
                            }
                            entries.push((i as u16, vox));
                        }
                        if !entries.is_empty() {
                            out.push((*coord, entries, has_solid));
                        }
                    }
                });
            }
        });
        let mut chunks: HashMap<IVec3, Vec<(u16, Voxel)>> = HashMap::with_capacity(items.len());
        let mut col_max_cy: HashMap<IVec2, i32> = HashMap::new();
        for (coord, entries, has_solid) in results.into_iter().flatten() {
            if has_solid {
                let col = IVec2::new(coord.x, coord.z);
                col_max_cy.entry(col).and_modify(|y| *y = (*y).max(coord.y)).or_insert(coord.y);
            }
            chunks.insert(coord, entries);
        }
        WorldStamps { chunks: Arc::new(chunks), col_max_cy: Arc::new(col_max_cy), demo }
    }
}

// ---------------------------------------------------------------------------
// Surface palettes & procedural voxel materials for landmarks
// ---------------------------------------------------------------------------

/// Coursed Pennsylvania fieldstone (warm limestone, buff sandstone, ochre, slate, mortar seams, damp moss).
#[inline]
fn fieldstone_voxel(v: IVec3, w: Vec3, north_face: bool) -> Voxel {
    let course_y = v.y.div_euclid(2);
    let stagger = if (course_y & 1) != 0 { 2 } else { 0 };
    let block_u = (v.x + v.z + stagger).div_euclid(4);
    let stone_id = IVec3::new(block_u, course_y, (v.x - v.z).div_euclid(4));
    let r = hash3(stone_id, 101);
    let fine = hash3(v, 102);

    // Base stone tone by block
    let mut c = if r < 0.24 {
        Vec3::new(0.46, 0.45, 0.43) // cool grey slate
    } else if r < 0.52 {
        Vec3::new(0.60, 0.55, 0.47) // warm limestone
    } else if r < 0.78 {
        Vec3::new(0.65, 0.56, 0.41) // buff ochre sandstone
    } else {
        Vec3::new(0.51, 0.43, 0.34) // warm ironstone
    };

    // keep the stones one family, so the wall reads as a wall first
    c = c.lerp(Vec3::new(0.57, 0.51, 0.42), 0.5);

    // Subtle mortar crease at bottom of every 2-voxel course & block joints
    let is_mortar_y = v.y.rem_euclid(2) == 0 && fine < 0.35;
    let is_mortar_u = (v.x + v.z + stagger).rem_euclid(4) == 0 && fine < 0.42;
    if is_mortar_y || is_mortar_u {
        c = Vec3::new(0.46, 0.42, 0.36);
    } else {
        // whole tones only: the mesher rounds each channel by itself, so fine
        // grain here comes out as pink and green blotches
    }

    // Damp moss along lower ~0.55 m courses (stronger on damp north wall)
    let ground_h = terrain::height(w.xz());
    let above = w.y - ground_h;
    let moss_chance = (1.0 - smoothstep(0.05, if north_face { 0.85 } else { 0.55 }, above))
        * (0.5 + 0.5 * vnoise(Vec2::new(w.x + w.z, w.y * 1.8) * 1.2, 103));
    if moss_chance > 0.36 {
        let moss = Vec3::new(0.28 + 0.10 * fine, 0.38 + 0.10 * fine, 0.15 + 0.05 * fine);
        return Voxel::from_srgb_f32(Mat::MossStone, moss.x, moss.y, moss.z);
    }

    Voxel::from_srgb_f32(Mat::Stone, c.x, c.y, c.z)
}

/// Limewashed plaster over the stone: warm whites in broad, hand-trowelled patches, with
/// the fieldstone left showing along an uneven foot of the wall.
#[inline]
fn plaster_voxel(v: IVec3, w: Vec3, north_face: bool) -> Voxel {
    let along = w.x + w.z;
    let above = w.y - terrain::height(w.xz());
    let foot = 0.24 + 0.22 * vnoise(Vec2::new(along * 0.9, 3.0), 151);
    if above < foot {
        return fieldstone_voxel(v, w, north_face);
    }
    // Each tone sits mid-band in the mesher's 16-step rounding and all channels step
    // together, so far-off averaged blocks stay white. The sunlight brings the warmth.
    let trowel = vnoise(Vec2::new(along * 0.55, w.y * 0.9), 152) + 0.10 * (hash3(v, 153) - 0.5);
    let c = if above < foot + 0.14 {
        [216, 208, 192] // damp, just above the stone
    } else if trowel > 0.66 {
        [232, 232, 232]
    } else {
        [248, 248, 248]
    };
    Voxel::new(Mat::Stone, c[0], c[1], c[2])
}

#[inline]
fn dark_stone_cap_voxel(v: IVec3) -> Voxel {
    let f = hash3(v, 109);
    Voxel::from_srgb_f32(Mat::Stone, 0.22 + 0.06 * f, 0.21 + 0.05 * f, 0.20 + 0.05 * f)
}

#[inline]
fn oak_floor_voxel(v: IVec3) -> Voxel {
    // Wide-plank oak boards running East-West (along X), 2 voxels wide in Z
    let plank_row = v.z.div_euclid(2);
    let stagger = (plank_row.rem_euclid(3)) * 9;
    let plank_col = (v.x + stagger).div_euclid(22);
    let tone = hash2(IVec2::new(plank_col, plank_row), 112);
    let grain = hash3(v, 113);
    let seam = if v.z.rem_euclid(2) == 0 && grain < 0.25 { 0.82 } else { 1.0 };
    let base = Vec3::new(0.42 + 0.15 * tone, 0.29 + 0.11 * tone, 0.17 + 0.07 * tone);
    let c = base * (0.90 + 0.18 * grain) * seam;
    Voxel::from_srgb_f32(Mat::Wood, c.x, c.y, c.z)
}

#[inline]
fn porch_plank_voxel(v: IVec3) -> Voxel {
    // Weathered silver-grey planks running North-South (along Z)
    let plank_col = v.x.div_euclid(2);
    let tone = hash2(IVec2::new(plank_col, 5), 115);
    let grain = hash3(v, 116);
    let c = Vec3::new(0.39 + 0.12 * tone, 0.36 + 0.11 * tone, 0.31 + 0.09 * tone) * (0.88 + 0.22 * grain);
    Voxel::from_srgb_f32(Mat::Wood, c.x, c.y, c.z)
}

#[inline]
fn dark_timber_voxel(v: IVec3) -> Voxel {
    let g = hash3(v, 118);
    Voxel::from_srgb_f32(Mat::Wood, 0.24 + 0.07 * g, 0.17 + 0.05 * g, 0.11 + 0.04 * g)
}

#[inline]
fn weathered_wood_voxel(v: IVec3) -> Voxel {
    let g = hash3(v, 119);
    Voxel::from_srgb_f32(Mat::Wood, 0.45 + 0.10 * g, 0.37 + 0.09 * g, 0.27 + 0.07 * g)
}

#[inline]
fn rusty_tin_voxel(v: IVec3, w: Vec3) -> Voxel {
    // Corrugated sheets running down the roof slope (along Z)
    let sheet = v.x.div_euclid(4);
    let sheet_tone = hash2(IVec2::new(sheet, v.z.signum()), 121);
    let streak = fbm(Vec2::new(w.x * 2.2, w.z * 0.45), 3, 122) * 0.5 + 0.5;
    let fine = hash3(v, 123);
    // in four clear steps, so the rust runs in streaks instead of speckling
    let rust = (smoothstep(0.32, 0.72, streak + 0.28 * sheet_tone - 0.15) * 3.0).round() / 3.0;

    let galv = Vec3::new(0.46, 0.47, 0.47);
    let iron_orange = Vec3::new(0.68, 0.33, 0.13);
    let deep_rust = Vec3::new(0.41, 0.19, 0.09);
    let rust_col = deep_rust.lerp(iron_orange, (((fine * 0.1 + streak * 0.8) * 3.0).round() / 3.0).clamp(0.0, 1.0));
    let mut c = galv.lerp(rust_col, rust);
    // Subtle ridge/rib highlight along standing seam every 4 voxels
    if v.x.rem_euclid(4) == 0 {
        c *= 0.88;
    }
    c *= 0.92 + 0.14 * fine;
    Voxel::from_srgb_f32(Mat::RustTin, c.x, c.y, c.z)
}

// ---------------------------------------------------------------------------
// Landmark 1: The Pennsylvania Stone Farmhouse & Upright Piano
// ---------------------------------------------------------------------------

fn roof_world_y(lz: f32, lx: f32) -> f32 {
    let sag = -0.075 * (std::f32::consts::PI * (lx / HX).clamp(-1.0, 1.0)).cos().powi(2);
    let t = (lz.abs() / HZ).min(1.2);
    HOUSE_ORIGIN.y + (5.42 + sag) - t * (5.42 - Y_EAVE)
}

fn porch_eave_world_y(lx: f32) -> f32 {
    HOUSE_ORIGIN.y + 2.34 - 0.08 * (-((lx + 3.8) / 1.9).powi(2)).exp()
}

/// The floorboards' voxel row.
const FLOOR_VY: i32 = 4;

fn stamp_farmhouse(buf: &mut StampBuf, rug: bool) {
    let o = HOUSE_ORIGIN;
    let floor_vy = FLOOR_VY; // top face = 5 * 0.125 = 0.625 m (closest grid match to Y_FLOOR + 0.25 = 0.59 m)
    let porch_vy = 3; // top face = 4 * 0.125 = 0.500 m (closest grid match to Y_PORCH + 0.25 = 0.51 m)

    // Wall voxel bounds (4 voxels = 0.50 m thick around HOUSE_ORIGIN)
    let wx_w0 = world_to_vox(o + Vec3::new(-HX, 0.0, 0.0)).x; // -124
    let wx_w1 = wx_w0 + 3;                                    // -121
    let wx_e1 = world_to_vox(o + Vec3::new(HX, 0.0, 0.0)).x - 1; // -13
    let wx_e0 = wx_e1 - 3;                                       // -16
    let wz_n0 = world_to_vox(o + Vec3::new(0.0, 0.0, -HZ)).z; // -165
    let wz_n1 = wz_n0 + 3;                                    // -162
    let wz_s1 = world_to_vox(o + Vec3::new(0.0, 0.0, HZ)).z - 1; // -97
    let wz_s0 = wz_s1 - 3;                                       // -100

    let eave_vy = world_to_vox(o + Vec3::new(0.0, Y_EAVE, 0.0)).y; // 28

    // 1. Carve interior air volume & porch air volume so terrain/grass never poke through!
    for vz in (wz_n1 + 1)..wz_s0 {
        let lz = (vz as f32 + 0.5) * VOX - o.z;
        let roof_vy = ((roof_world_y(lz, 0.0) - 0.15) * VOX_PER_M).floor() as i32;
        for vx in (wx_w1 + 1)..wx_e0 {
            for vy in (floor_vy + 1)..=roof_vy {
                buf.set(IVec3::new(vx, vy, vz), Voxel::AIR);
            }
        }
    }
    // Porch air clearance
    let porch_x0 = world_to_vox(o + Vec3::new(-PORCH_X, 0.0, 0.0)).x;
    let porch_x1 = world_to_vox(o + Vec3::new(PORCH_X, 0.0, 0.0)).x;
    let porch_z1 = world_to_vox(o + Vec3::new(0.0, 0.0, PORCH_Z1)).z;
    for vz in (wz_s1 + 1)..=porch_z1 {
        let lz = (vz as f32 + 0.5) * VOX - o.z;
        let f = ((lz - HZ) / (PORCH_Z1 - HZ)).clamp(0.0, 1.0);
        let top_vy = (((o.y + 2.94 + (2.30 - 2.94) * f) - 0.15) * VOX_PER_M).floor() as i32;
        for vx in porch_x0..=porch_x1 {
            for vy in (porch_vy + 1)..=top_vy {
                buf.set(IVec3::new(vx, vy, vz), Voxel::AIR);
            }
        }
    }
    // Clear air above exterior stone steps so grass blades never sprout out of steps
    buf.fill_box(o + Vec3::new(-0.62, 0.25, PORCH_Z1), o + Vec3::new(1.72, 2.2, 7.60), |_, _| Voxel::AIR);
    buf.fill_box(o + Vec3::new(HX, 0.25, 0.18), o + Vec3::new(8.25, 2.2, 1.85), |_, _| Voxel::AIR);

    // 2. Foundation, oak subfloor/floorboards, woven rag rug, porch deck & steps
    let found_vy = -6; // -0.75 m buried into ground
    // Subfloor timber support under oak floor
    buf.fill_vox_box(
        IVec3::new(wx_w1 + 1, 2, wz_n1 + 1),
        IVec3::new(wx_e0 - 1, floor_vy - 1, wz_s0 - 1),
        |v, _| dark_timber_voxel(v),
    );
    // Wide-plank oak floorboards
    buf.fill_vox_box(
        IVec3::new(wx_w1 + 1, floor_vy, wz_n1 + 1),
        IVec3::new(wx_e0 - 1, floor_vy, wz_s0 - 1),
        |v, _| oak_floor_voxel(v),
    );
    if rug {
        stamp_rag_rug(buf);
    }

    // Front porch deck & foundation piers
    buf.fill_vox_box(
        IVec3::new(porch_x0, 2, wz_s1 + 1),
        IVec3::new(porch_x1, porch_vy, porch_z1),
        |v, _| porch_plank_voxel(v),
    );
    for px in [-6.35_f32, -3.90, -0.65, 1.95, 4.30, 6.35] {
        buf.fill_box(o + Vec3::new(px - 0.24, -0.80, PORCH_Z1 - 0.44), o + Vec3::new(px + 0.24, 0.18, PORCH_Z1), |v, w| {
            fieldstone_voxel(v, w, false)
        });
    }
    // South front porch steps (aligned with front door lx in -0.05..1.35)
    buf.fill_box(o + Vec3::new(-0.56, -0.65, PORCH_Z1), o + Vec3::new(1.65, 0.12, 7.48), |v, w| {
        fieldstone_voxel(v, w, false)
    });
    // East track-side stone steps (aligned with east door lz in 0.35..1.65)
    buf.fill_box(o + Vec3::new(HX, -0.65, 0.22), o + Vec3::new(7.66, 0.24, 1.78), |v, w| {
        fieldstone_voxel(v, w, false)
    });
    buf.fill_box(o + Vec3::new(7.50, -0.65, 0.28), o + Vec3::new(8.13, 0.11, 1.72), |v, w| {
        fieldstone_voxel(v, w, false)
    });

    // 3. Plastered exterior walls + East/West gable triangles
    // South wall
    buf.fill_vox_box(IVec3::new(wx_w0, found_vy, wz_s0), IVec3::new(wx_e1, eave_vy, wz_s1), |v, w| {
        plaster_voxel(v, w, false)
    });
    // North wall (more moss on damp north face)
    buf.fill_vox_box(IVec3::new(wx_w0, found_vy, wz_n0), IVec3::new(wx_e1, eave_vy, wz_n1), |v, w| {
        plaster_voxel(v, w, true)
    });
    // West gable wall (rises up to ridge)
    for vz in wz_n0..=wz_s1 {
        let lz = (vz as f32 + 0.5) * VOX - o.z;
        let top_vy = ((roof_world_y(lz, -HX) - 0.04) * VOX_PER_M).floor() as i32;
        for vy in found_vy..=top_vy {
            for vx in wx_w0..=wx_w1 {
                let v = IVec3::new(vx, vy, vz);
                buf.set(v, plaster_voxel(v, vox_center(v), false));
            }
        }
    }
    // East gable wall (rises up to ridge)
    for vz in wz_n0..=wz_s1 {
        let lz = (vz as f32 + 0.5) * VOX - o.z;
        let top_vy = ((roof_world_y(lz, HX) - 0.04) * VOX_PER_M).floor() as i32;
        for vy in found_vy..=top_vy {
            for vx in wx_e0..=wx_e1 {
                let v = IVec3::new(vx, vy, vz);
                buf.set(v, plaster_voxel(v, vox_center(v), false));
            }
        }
    }

    // 4. Exterior West Chimney, plastered (rises to y ~ 6.45 local = 6.70 world)
    let chim_top_vy = world_to_vox(o + Vec3::new(0.0, 6.45, 0.0)).y;
    for vy in found_vy..=chim_top_vy {
        let wy = (vy as f32 + 0.5) * VOX;
        let t = ((wy - (o.y + 2.2)) / 4.2).clamp(0.0, 1.0);
        let half_z = 1.18 - 0.36 * t;
        let x0 = o.x - 7.58 + 0.20 * t;
        let x1 = if wy > o.y + 4.5 { o.x - 6.30 } else { o.x - HX + 0.05 };
        let vx0 = world_to_vox(Vec3::new(x0, wy, 0.0)).x;
        let vx1 = world_to_vox(Vec3::new(x1, wy, 0.0)).x;
        let vz0 = world_to_vox(Vec3::new(0.0, wy, o.z - half_z)).z;
        let vz1 = world_to_vox(Vec3::new(0.0, wy, o.z + half_z)).z;
        for vz in vz0..=vz1 {
            for vx in vx0..=vx1 {
                let v = IVec3::new(vx, vy, vz);
                // Hollow flue opening near very top
                if vy >= chim_top_vy - 1 && vx > vx0 && vx < vx1 && vz > vz0 + 1 && vz < vz1 - 1 {
                    buf.set(v, Voxel::AIR);
                } else if vy >= chim_top_vy - 1 {
                    buf.set(v, dark_stone_cap_voxel(v));
                } else {
                    buf.set(v, plaster_voxel(v, vox_center(v), false));
                }
            }
        }
    }
    // Projecting chimney cap rim
    buf.fill_vox_box(
        IVec3::new(world_to_vox(o + Vec3::new(-7.45, 0.0, 0.0)).x, chim_top_vy - 1, world_to_vox(o + Vec3::new(0.0, 0.0, -0.92)).z),
        IVec3::new(world_to_vox(o + Vec3::new(-6.22, 0.0, 0.0)).x, chim_top_vy - 1, world_to_vox(o + Vec3::new(0.0, 0.0, 0.92)).z),
        |v, _| {
            if v.x > world_to_vox(o + Vec3::new(-7.35, 0.0, 0.0)).x
                && v.x < world_to_vox(o + Vec3::new(-6.32, 0.0, 0.0)).x
                && v.z > world_to_vox(o + Vec3::new(0.0, 0.0, -0.55)).z
                && v.z < world_to_vox(o + Vec3::new(0.0, 0.0, 0.55)).z
            {
                Voxel::AIR
            } else {
                dark_stone_cap_voxel(v)
            }
        },
    );

    // 5. Walk-in West Stone Fireplace, Soot Fireback, Tapering Hood, Mantel & Charred Logs
    // Raised flagstone hearth apron
    buf.fill_box(o + Vec3::new(-IX, Y_FLOOR, -1.80), o + Vec3::new(-5.00, Y_FLOOR + 0.08, 1.80), |v, w| {
        let mut s = fieldstone_voxel(v, w, false);
        if v.x < wx_w1 + 6 && v.z > world_to_vox(o + Vec3::new(0.0, 0.0, -0.95)).z && v.z < world_to_vox(o + Vec3::new(0.0, 0.0, 0.95)).z {
            s = s.with_mat_and_scale(Mat::Stone, 0.72); // soot-dusted inner hearth stones
        }
        s
    });
    // Fireplace cheeks & soot-darkened fireback
    let fp_x0 = wx_w1 + 1;
    let fp_x1 = world_to_vox(o + Vec3::new(-5.52, 0.0, 0.0)).x;
    let fp_z_n = world_to_vox(o + Vec3::new(0.0, 0.0, -1.58)).z;
    let fp_z_s = world_to_vox(o + Vec3::new(0.0, 0.0, 1.58)).z;
    let fp_open_z0 = world_to_vox(o + Vec3::new(0.0, 0.0, -0.88)).z;
    let fp_open_z1 = world_to_vox(o + Vec3::new(0.0, 0.0, 0.88)).z;
    let mantel_vy = world_to_vox(o + Vec3::new(0.0, 1.96, 0.0)).y;
    for vy in (floor_vy + 1)..mantel_vy {
        for vz in fp_z_n..=fp_z_s {
            for vx in fp_x0..=fp_x1 {
                let v = IVec3::new(vx, vy, vz);
                if vz >= fp_open_z0 && vz <= fp_open_z1 && vx > fp_x0 + 1 && vy < mantel_vy - 2 {
                    buf.set(v, Voxel::AIR);
                } else if vz >= fp_open_z0 && vz <= fp_open_z1 && vx <= fp_x0 + 1 {
                    let f = hash3(v, 125);
                    buf.set(v, Voxel::from_srgb_f32(Mat::Stone, 0.14 + 0.04 * f, 0.13 + 0.04 * f, 0.12 + 0.04 * f));
                } else {
                    buf.set(v, fieldstone_voxel(v, vox_center(v), false));
                }
            }
        }
    }
    // Charred firewood logs resting on top of the raised hearth apron (vy = 6)
    buf.fill_beam(o + Vec3::new(-6.05, Y_FLOOR + 0.22, -0.42), o + Vec3::new(-5.95, Y_FLOOR + 0.26, 0.44), 0.085, |v, _| {
        let f = hash3(v, 126);
        Voxel::from_srgb_f32(Mat::Wood, 0.15 + 0.05 * f, 0.11 + 0.04 * f, 0.08 + 0.03 * f)
    });
    // Oak mantel beam
    buf.fill_vox_box(
        IVec3::new(fp_x0, mantel_vy, fp_z_n - 1),
        IVec3::new(fp_x1 + 1, mantel_vy + 1, fp_z_s + 1),
        |v, _| dark_timber_voxel(v),
    );
    // Tapering interior plastered hood up to roof
    let hood_top_vy = world_to_vox(o + Vec3::new(0.0, 4.95, 0.0)).y;
    for vy in (mantel_vy + 2)..=hood_top_vy {
        let t = ((vy - mantel_vy) as f32 / (hood_top_vy - mantel_vy).max(1) as f32).clamp(0.0, 1.0);
        let half_z = 1.50 - 0.60 * t;
        let front_x = -5.56 - 0.42 * t;
        let vx1 = world_to_vox(o + Vec3::new(front_x, 0.0, 0.0)).x;
        let vz0 = world_to_vox(o + Vec3::new(0.0, 0.0, -half_z)).z;
        let vz1 = world_to_vox(o + Vec3::new(0.0, 0.0, half_z)).z;
        for vz in vz0..=vz1 {
            for vx in fp_x0..=vx1 {
                let v = IVec3::new(vx, vy, vz);
                buf.set(v, plaster_voxel(v, vox_center(v), false));
            }
        }
    }

    // 6. Open Doorways, Swung-Open Door Leaves, Attic Vent & Framed Glass Windows
    let door_top_vy = world_to_vox(o + Vec3::new(0.0, 2.50, 0.0)).y; // 22 -> open up to 21 (2.75 m)
    // South front door opening: lx in -0.05..1.35
    let s_door_x0 = world_to_vox(o + Vec3::new(-0.05, 0.0, 0.0)).x;
    let s_door_x1 = world_to_vox(o + Vec3::new(1.35, 0.0, 0.0)).x;
    buf.fill_vox_box(
        IVec3::new(s_door_x0, floor_vy + 1, wz_s0),
        IVec3::new(s_door_x1, door_top_vy - 1, wz_s1),
        |_, _| Voxel::AIR,
    );
    // Stone threshold & lintel
    buf.fill_vox_box(
        IVec3::new(s_door_x0 - 1, floor_vy, wz_s0),
        IVec3::new(s_door_x1 + 1, floor_vy, wz_s1),
        |v, w| fieldstone_voxel(v, w, false),
    );
    buf.fill_vox_box(
        IVec3::new(s_door_x0 - 1, door_top_vy, wz_s0),
        IVec3::new(s_door_x1 + 1, door_top_vy + 1, wz_s1),
        |v, w| plaster_voxel(v, w, false),
    );
    // Swung-open South door leaf (inward on West jamb, lx ~ -0.18, lz in 2.60..3.80)
    buf.fill_box(o + Vec3::new(-0.22, Y_FLOOR + 0.05, 2.62), o + Vec3::new(-0.06, 2.48, IZ - 0.02), |v, _| {
        let g = hash3(v, 130);
        Voxel::from_srgb_f32(Mat::Wood, 0.42 + 0.08 * g, 0.21 + 0.05 * g, 0.16 + 0.04 * g)
    });

    // East track door opening: lz in 0.35..1.65
    let e_door_z0 = world_to_vox(o + Vec3::new(0.0, 0.0, 0.35)).z;
    let e_door_z1 = world_to_vox(o + Vec3::new(0.0, 0.0, 1.65)).z;
    buf.fill_vox_box(
        IVec3::new(wx_e0, floor_vy + 1, e_door_z0),
        IVec3::new(wx_e1, door_top_vy - 1, e_door_z1),
        |_, _| Voxel::AIR,
    );
    buf.fill_vox_box(
        IVec3::new(wx_e0, floor_vy, e_door_z0 - 1),
        IVec3::new(wx_e1, floor_vy, e_door_z1 + 1),
        |v, w| fieldstone_voxel(v, w, false),
    );
    buf.fill_vox_box(
        IVec3::new(wx_e0, door_top_vy, e_door_z0 - 1),
        IVec3::new(wx_e1, door_top_vy + 1, e_door_z1 + 1),
        |v, w| plaster_voxel(v, w, false),
    );
    // Swung-open East door leaf (outward on North jamb, lx in 7.02..8.12, lz in 0.10..0.30)
    buf.fill_box(o + Vec3::new(HX + 0.04, Y_FLOOR, 0.10), o + Vec3::new(8.12, 2.45, 0.28), |v, _| {
        let g = hash3(v, 131);
        Voxel::from_srgb_f32(Mat::Wood, 0.42 + 0.08 * g, 0.21 + 0.05 * g, 0.16 + 0.04 * g)
    });

    // East gable attic vent (lz in -0.52..0.52, y in 3.68..4.46 local)
    let vent_y0 = world_to_vox(o + Vec3::new(0.0, 3.68, 0.0)).y;
    let vent_y1 = world_to_vox(o + Vec3::new(0.0, 4.46, 0.0)).y;
    let vent_z0 = world_to_vox(o + Vec3::new(0.0, 0.0, -0.52)).z;
    let vent_z1 = world_to_vox(o + Vec3::new(0.0, 0.0, 0.52)).z;
    buf.fill_vox_box(IVec3::new(wx_e0, vent_y0, vent_z0), IVec3::new(wx_e1, vent_y1, vent_z1), |v, _| {
        if v.x == wx_e0 + 1 && (v.y == vent_y0 + 1 || v.y == vent_y1 - 1) {
            weathered_wood_voxel(v)
        } else {
            Voxel::AIR
        }
    });

    // Windows on all 4 walls (y ~ 1.15..2.35 local)
    let win_y0 = world_to_vox(o + Vec3::new(0.0, 1.15, 0.0)).y; // 11
    let win_y1 = world_to_vox(o + Vec3::new(0.0, 2.35, 0.0)).y; // 20
    let win_ymid = (win_y0 + win_y1) / 2;

    fn carve_window_z(
        buf: &mut StampBuf,
        o: Vec3,
        u0: f32,
        u1: f32,
        wz0: i32,
        wz1: i32,
        win_y0: i32,
        win_y1: i32,
        win_ymid: i32,
        boarded: bool,
        broken: bool,
    ) {
        let vx0 = world_to_vox(o + Vec3::new(u0, 0.0, 0.0)).x;
        let vx1 = world_to_vox(o + Vec3::new(u1, 0.0, 0.0)).x;
        let vmid = (vx0 + vx1) / 2;
        let frame_z = (wz0 + wz1) / 2;
        // Stone sill below opening (slightly proud)
        buf.fill_vox_box(IVec3::new(vx0 - 1, win_y0 - 1, wz0 - 1), IVec3::new(vx1 + 1, win_y0 - 1, wz1 + 1), |v, w| {
            fieldstone_voxel(v, w, false)
        });
        for vy in win_y0..=win_y1 {
            for vx in vx0..=vx1 {
                for vz in wz0..=wz1 {
                    let v = IVec3::new(vx, vy, vz);
                    if vz == frame_z {
                        if vx == vx0 || vx == vx1 || vy == win_y0 || vy == win_y1 || vx == vmid || vy == win_ymid {
                            buf.set(v, dark_timber_voxel(v));
                        } else if broken && vy < win_ymid && vx > vmid {
                            buf.set(v, Voxel::AIR);
                        } else {
                            let f = hash3(v, 140);
                            buf.set(v, Voxel::from_srgb_f32(Mat::Glass, 0.72 + 0.06 * f, 0.84 + 0.05 * f, 0.88 + 0.04 * f));
                        }
                    } else if boarded && vz == wz0 && (vy == win_y0 + 3 || vy == win_y1 - 3) {
                        buf.set(v, weathered_wood_voxel(v));
                    } else {
                        buf.set(v, Voxel::AIR);
                    }
                }
            }
        }
    }

    fn carve_window_x(
        buf: &mut StampBuf,
        o: Vec3,
        u0: f32,
        u1: f32,
        wx0: i32,
        wx1: i32,
        win_y0: i32,
        win_y1: i32,
        win_ymid: i32,
        broken: bool,
    ) {
        let vz0 = world_to_vox(o + Vec3::new(0.0, 0.0, u0)).z;
        let vz1 = world_to_vox(o + Vec3::new(0.0, 0.0, u1)).z;
        let vmid = (vz0 + vz1) / 2;
        let frame_x = (wx0 + wx1) / 2;
        buf.fill_vox_box(IVec3::new(wx0 - 1, win_y0 - 1, vz0 - 1), IVec3::new(wx1 + 1, win_y0 - 1, vz1 + 1), |v, w| {
            fieldstone_voxel(v, w, false)
        });
        for vy in win_y0..=win_y1 {
            for vz in vz0..=vz1 {
                for vx in wx0..=wx1 {
                    let v = IVec3::new(vx, vy, vz);
                    if vx == frame_x {
                        if vz == vz0 || vz == vz1 || vy == win_y0 || vy == win_y1 || vz == vmid || vy == win_ymid {
                            buf.set(v, dark_timber_voxel(v));
                        } else if broken && vy < win_ymid && vz > vmid {
                            buf.set(v, Voxel::AIR);
                        } else {
                            let f = hash3(v, 141);
                            buf.set(v, Voxel::from_srgb_f32(Mat::Glass, 0.72 + 0.06 * f, 0.84 + 0.05 * f, 0.88 + 0.04 * f));
                        }
                    } else {
                        buf.set(v, Voxel::AIR);
                    }
                }
            }
        }
    }

    // South windows
    carve_window_z(buf, o, -5.10, -3.85, wz_s0, wz_s1, win_y0, win_y1, win_ymid, false, true);
    carve_window_z(buf, o, -2.45, -1.20, wz_s0, wz_s1, win_y0, win_y1, win_ymid, false, false);
    carve_window_z(buf, o, 3.35, 4.65, wz_s0, wz_s1, win_y0, win_y1, win_ymid, false, false);
    // North windows (sunny meadow side)
    carve_window_z(buf, o, -4.80, -3.50, wz_n0, wz_n1, win_y0, win_y1, win_ymid, true, false);
    carve_window_z(buf, o, -1.10, 0.80, wz_n0, wz_n1, win_y0, win_y1, win_ymid, false, true);
    carve_window_z(buf, o, 3.10, 4.45, wz_n0, wz_n1, win_y0, win_y1, win_ymid, false, false);
    // East window
    carve_window_x(buf, o, -2.55, -1.20, wx_e0, wx_e1, win_y0, win_y1, win_ymid, false);
    // West windows (flanking the stone fireplace)
    carve_window_x(buf, o, -3.15, -2.20, wx_w0, wx_w1, win_y0, win_y1, win_ymid, false);
    carve_window_x(buf, o, 2.20, 3.15, wx_w0, wx_w1, win_y0, win_y1, win_ymid, true);

    // 7. Interior Roof Framing: Wall plates, Ridge beam, 4 King-Post Trusses, Common Rafters
    // Wall plates
    buf.fill_beam(o + Vec3::new(-HX, Y_EAVE - 0.05, -HZ + 0.22), o + Vec3::new(HX, Y_EAVE - 0.05, -HZ + 0.22), 0.11, |v, _| dark_timber_voxel(v));
    buf.fill_beam(o + Vec3::new(-HX, Y_EAVE - 0.05, HZ - 0.22), o + Vec3::new(HX, Y_EAVE - 0.05, HZ - 0.22), 0.11, |v, _| dark_timber_voxel(v));
    // Ridge beam
    buf.fill_beam(
        Vec3::new(o.x - HX, roof_world_y(0.0, -HX) - 0.14, o.z),
        Vec3::new(o.x + HX, roof_world_y(0.0, HX) - 0.14, o.z),
        0.10,
        |v, _| dark_timber_voxel(v),
    );
    // 4 open king-post trusses (tie beam + king post + diagonal braces)
    for tx in [-4.15_f32, -1.35, 1.55, 4.35] {
        let rz = roof_world_y(0.0, tx) - 0.16;
        let wx = o.x + tx;
        buf.fill_beam(Vec3::new(wx, o.y + Y_EAVE - 0.04, o.z - IZ), Vec3::new(wx, o.y + Y_EAVE - 0.04, o.z + IZ), 0.11, |v, _| dark_timber_voxel(v));
        buf.fill_beam(Vec3::new(wx, o.y + Y_EAVE + 0.04, o.z), Vec3::new(wx, rz, o.z), 0.09, |v, _| dark_timber_voxel(v));
        for sz in [-1.0_f32, 1.0] {
            buf.fill_beam(Vec3::new(wx, o.y + Y_EAVE + 0.14, o.z), Vec3::new(wx, roof_world_y(2.05, tx) - 0.14, o.z + sz * 2.05), 0.075, |v, _| dark_timber_voxel(v));
        }
    }
    // Common rafters every ~1.0 m
    for i in 0..15 {
        let rx = -HX - 0.25 + (2.0 * HX + 0.50) * (i as f32 / 14.0);
        let wx = o.x + rx;
        for sz in [-1.0_f32, 1.0] {
            buf.fill_beam(
                Vec3::new(wx, roof_world_y(0.0, rx) - 0.10, o.z),
                Vec3::new(wx, roof_world_y(HZ + 0.48, rx) - 0.10, o.z + sz * (HZ + 0.48)),
                0.065,
                |v, _| dark_timber_voxel(v),
            );
        }
    }

    // 8. Corrugated Rusty Tin Main Roof (ridge y ~ 5.70 m down to eaves y ~ 3.20 m at lz = ±(HZ + 0.55))
    let roof_x0 = world_to_vox(o + Vec3::new(-(HX + 0.45), 0.0, 0.0)).x;
    let roof_x1 = world_to_vox(o + Vec3::new(HX + 0.45, 0.0, 0.0)).x;
    let roof_z0 = world_to_vox(o + Vec3::new(0.0, 0.0, -(HZ + 0.55))).z;
    let roof_z1 = world_to_vox(o + Vec3::new(0.0, 0.0, HZ + 0.55)).z;
    for vz in roof_z0..=roof_z1 {
        let lz = (vz as f32 + 0.5) * VOX - o.z;
        for vx in roof_x0..=roof_x1 {
            let lx = (vx as f32 + 0.5) * VOX - o.x;
            // Chimney penetration
            if lx < -6.30 && lz.abs() < 1.05 {
                continue;
            }
            // Two small rustic skylight gaps on North slope letting warm sunbeams onto the oak floor
            let in_hole = lz < 0.0
                && ((lx >= 1.35 && lx <= 3.25 && lz <= -0.95 && lz >= -2.75)
                    || (lx >= -4.35 && lx <= -3.20 && lz <= -1.65 && lz >= -3.00));
            if in_hole {
                continue;
            }
            let ry = roof_world_y(lz, lx);
            let vy_lo = ((ry - 0.13) * VOX_PER_M).floor() as i32;
            let vy_hi = ((ry + 0.06) * VOX_PER_M).floor() as i32;
            for vy in vy_lo..=vy_hi {
                let v = IVec3::new(vx, vy, vz);
                buf.set(v, rusty_tin_voxel(v, vox_center(v)));
            }
        }
    }
    // Standing ridge cap
    for vx in world_to_vox(o + Vec3::new(-6.25, 0.0, 0.0)).x..=roof_x1 {
        let lx = (vx as f32 + 0.5) * VOX - o.x;
        let ry = roof_world_y(0.0, lx) + 0.08;
        let vy = (ry * VOX_PER_M).floor() as i32;
        for dz in -1..=1 {
            let v = IVec3::new(vx, vy, world_to_vox(o).z + dz);
            buf.set(v, rusty_tin_voxel(v, vox_center(v)));
        }
    }

    // 9. Front Porch Posts, Header Beam, Rafters & Sloped Rusty Tin Porch Roof
    for &(px, lean_x) in &[(-6.35_f32, 0.0_f32), (-3.90, 0.065), (-0.65, -0.01), (1.95, 0.008), (4.30, -0.015), (6.35, 0.0)] {
        let top_y = porch_eave_world_y(px) - 0.06;
        let bot_y = o.y + Y_PORCH;
        let base = Vec3::new(o.x + px, bot_y, o.z + 6.54);
        let top = Vec3::new(o.x + px + lean_x * (top_y - bot_y), top_y, o.z + 6.54);
        buf.fill_beam(base, top, 0.08, |v, _| {
            let f = hash3(v, 145);
            Voxel::from_srgb_f32(Mat::PaintedWood, 0.78 + 0.08 * f, 0.76 + 0.08 * f, 0.70 + 0.08 * f)
        });
    }
    // Porch header beam & rafters
    for i in 0..10 {
        let xa = -PORCH_X + 2.0 * PORCH_X * (i as f32 / 10.0);
        let xb = -PORCH_X + 2.0 * PORCH_X * ((i + 1) as f32 / 10.0);
        buf.fill_beam(
            Vec3::new(o.x + xa, porch_eave_world_y(xa) - 0.06, o.z + 6.54),
            Vec3::new(o.x + xb, porch_eave_world_y(xb) - 0.06, o.z + 6.54),
            0.085,
            |v, _| weathered_wood_voxel(v),
        );
    }
    for i in 0..13 {
        let rx = -PORCH_X + 0.12 + (2.0 * PORCH_X - 0.24) * (i as f32 / 12.0);
        buf.fill_beam(
            Vec3::new(o.x + rx, o.y + 2.90, o.z + HZ),
            Vec3::new(o.x + rx, porch_eave_world_y(rx) - 0.02, o.z + PORCH_Z1 + 0.10),
            0.065,
            |v, _| weathered_wood_voxel(v),
        );
    }
    // Sloped rusty tin porch roof
    let pr_x0 = world_to_vox(o + Vec3::new(-PORCH_X - 0.18, 0.0, 0.0)).x;
    let pr_x1 = world_to_vox(o + Vec3::new(PORCH_X + 0.18, 0.0, 0.0)).x;
    let pr_z0 = wz_s1 + 1;
    let pr_z1 = world_to_vox(o + Vec3::new(0.0, 0.0, PORCH_Z1 + 0.18)).z;
    for vz in pr_z0..=pr_z1 {
        let lz = (vz as f32 + 0.5) * VOX - o.z;
        let f = ((lz - HZ) / (PORCH_Z1 + 0.18 - HZ)).clamp(0.0, 1.0);
        for vx in pr_x0..=pr_x1 {
            let lx = (vx as f32 + 0.5) * VOX - o.x;
            let ry = (o.y + 2.98) + (porch_eave_world_y(lx) + 0.04 - (o.y + 2.98)) * f;
            let vy_lo = ((ry - 0.11) * VOX_PER_M).floor() as i32;
            let vy_hi = ((ry + 0.04) * VOX_PER_M).floor() as i32;
            for vy in vy_lo..=vy_hi {
                let v = IVec3::new(vx, vy, vz);
                buf.set(v, rusty_tin_voxel(v, vox_center(v)));
            }
        }
    }
}

fn stamp_rag_rug(buf: &mut StampBuf) {
    let (o, floor_vy) = (HOUSE_ORIGIN, FLOOR_VY);
    // Faded woven Pennsylvania rag rug in the main hall
    buf.fill_box(o + Vec3::new(-3.50, 0.25, -0.82), o + Vec3::new(-0.20, 0.36, 1.52), |v, w| {
        if v.y != floor_vy {
            return oak_floor_voxel(v);
        }
        let stripe = ((w.x * 3.8).sin() * 0.5 + 0.5).clamp(0.0, 1.0);
        let weave = hash3(v, 117);
        let col = if stripe < 0.25 {
            Vec3::new(0.46, 0.20, 0.15) // faded barn-red
        } else if stripe < 0.52 {
            Vec3::new(0.62, 0.54, 0.41) // oatmeal cream
        } else if stripe < 0.76 {
            Vec3::new(0.24, 0.31, 0.36) // indigo slate
        } else {
            Vec3::new(0.55, 0.42, 0.24) // ochre
        } * (0.86 + 0.22 * weave);
        Voxel::from_srgb_f32(Mat::Wood, col.x, col.y, col.z)
    });
}

fn stamp_settle_bench(buf: &mut StampBuf) {
    let o = HOUSE_ORIGIN;
    // SW wooden settle bench
    buf.fill_box(o + Vec3::new(-4.48, Y_FLOOR + 0.04, 3.14), o + Vec3::new(-2.62, Y_FLOOR + 0.45, 3.58), |v, w| {
        let ly = w.y - (o.y + Y_FLOOR);
        if ly < 0.36 && (w.x - (o.x - 3.55)).abs() < 0.68 {
            Voxel::AIR
        } else {
            weathered_wood_voxel(v)
        }
    });
    buf.fill_box(o + Vec3::new(-4.48, Y_FLOOR + 0.45, 3.44), o + Vec3::new(-2.62, Y_FLOOR + 0.90, 3.58), |v, _| weathered_wood_voxel(v));
}

fn stamp_crate_and_boards(buf: &mut StampBuf) {
    let o = HOUSE_ORIGIN;
    // SE corner crate & leaning boards
    buf.fill_box(o + Vec3::new(5.55, Y_FLOOR + 0.04, 3.00), o + Vec3::new(6.32, Y_FLOOR + 0.62, 3.65), |v, _| weathered_wood_voxel(v));
    buf.fill_beam(o + Vec3::new(6.25, Y_FLOOR + 0.04, 3.50), o + Vec3::new(6.40, Y_FLOOR + 1.80, 3.62), 0.07, |v, _| weathered_wood_voxel(v));
}

fn stamp_piano(buf: &mut StampBuf, floor_vy: i32) {
    let po = Vec3::new(PIANO_ORIGIN.x, (floor_vy + 1) as f32 * VOX, PIANO_ORIGIN.z);
    let walnut = |v: IVec3| -> Voxel {
        let f = hash3(v, 150);
        Voxel::from_srgb_f32(Mat::PianoWood, 0.24 + 0.07 * f, 0.12 + 0.04 * f, 0.065 + 0.025 * f)
    };
    let walnut_dark = |v: IVec3| -> Voxel {
        let f = hash3(v, 151);
        Voxel::from_srgb_f32(Mat::PianoWood, 0.17 + 0.05 * f, 0.085 + 0.03 * f, 0.045 + 0.02 * f)
    };

    // Main upright cabinet body (X in -0.74..0.74, Z in -0.32..0.06, Y in 0..1.28)
    buf.fill_box(po + Vec3::new(-0.74, 0.0, -0.32), po + Vec3::new(0.74, 1.25, 0.04), |v, w| {
        let ly = w.y - po.y;
        let lx = w.x - po.x;
        let lz = w.z - po.z;
        // Subtle brass/gold harp peek behind open center upper panel
        if ly > 0.92 && ly < 1.18 && lx.abs() < 0.22 && lz > -0.10 {
            let f = hash3(v, 152);
            Voxel::from_srgb_f32(Mat::PianoWood, 0.56 + 0.08 * f, 0.43 + 0.06 * f, 0.18 + 0.04 * f)
        } else {
            walnut(v)
        }
    });
    // Top lid overhanging slightly
    buf.fill_box(po + Vec3::new(-0.76, 1.20, -0.34), po + Vec3::new(0.76, 1.27, 0.08), |v, _| walnut_dark(v));

    // Projecting front toe legs & keybed cheek supports (left & right ends)
    for sx in [-0.67_f32, 0.67] {
        buf.fill_box(po + Vec3::new(sx - 0.06, 0.0, -0.05), po + Vec3::new(sx + 0.06, 0.78, 0.23), |v, _| walnut(v));
    }
    // Lower knee panel & brass pedals
    buf.fill_box(po + Vec3::new(-0.62, 0.0, -0.14), po + Vec3::new(0.62, 0.68, -0.02), |v, _| walnut_dark(v));
    buf.fill_box(po + Vec3::new(-0.18, 0.02, -0.04), po + Vec3::new(0.18, 0.11, 0.08), |_, _| {
        Voxel::from_srgb_f32(Mat::PianoWood, 0.62, 0.48, 0.20)
    });

    // Keybed shelf below keys (`kb_vy = 9`, `keys_vy = 10` covering 1.25..1.375 m matching piano.rs WHITE_TOP_LY)
    let kb_vy = world_to_vox(po + Vec3::new(0.0, 0.58, 0.0)).y;
    let keys_vy = kb_vy + 1;
    let vx0 = world_to_vox(po + Vec3::new(-0.62, 0.0, 0.0)).x;
    let vx1 = world_to_vox(po + Vec3::new(0.62, 0.0, 0.0)).x;
    let vz_rear = world_to_vox(po + Vec3::new(0.0, 0.0, 0.08)).z;
    let vz_front = vz_rear + 1;
    for vx in vx0..=vx1 {
        buf.set(IVec3::new(vx, kb_vy, vz_rear), walnut(IVec3::new(vx, kb_vy, vz_rear)));
        buf.set(IVec3::new(vx, kb_vy, vz_front), walnut(IVec3::new(vx, kb_vy, vz_front)));
    }
    // Cheek blocks flanking keys
    buf.set(IVec3::new(vx0 - 1, keys_vy, vz_rear), walnut(IVec3::new(vx0 - 1, keys_vy, vz_rear)));
    buf.set(IVec3::new(vx0 - 1, keys_vy, vz_front), walnut(IVec3::new(vx0 - 1, keys_vy, vz_front)));
    buf.set(IVec3::new(vx1 + 1, keys_vy, vz_rear), walnut(IVec3::new(vx1 + 1, keys_vy, vz_rear)));
    buf.set(IVec3::new(vx1 + 1, keys_vy, vz_front), walnut(IVec3::new(vx1 + 1, keys_vy, vz_front)));

    // Open recessed keyboard alcove at `keys_vy` (Y = 1.250..1.375 m):
    // carved to AIR so the 61 playable micro-voxel keys in `piano.rs` sit flush on the keybed shelf.
    for vx in vx0..=vx1 {
        buf.set(IVec3::new(vx, keys_vy, vz_rear), Voxel::AIR);
        buf.set(IVec3::new(vx, keys_vy, vz_front), Voxel::AIR);
    }

    // Music desk & yellowed sheet music right behind/above keys
    let desk_vz = vz_rear - 1;
    for vx in (vx0 + 2)..=(vx1 - 2) {
        for vy in (keys_vy + 1)..=(keys_vy + 2) {
            let v = IVec3::new(vx, vy, desk_vz);
            if (vx - (vx0 + vx1) / 2).abs() <= 1 {
                buf.set(v, Voxel::from_srgb_f32(Mat::PianoIvory, 0.86, 0.82, 0.68));
            } else {
                buf.set(v, walnut(v));
            }
        }
    }

    // Slid-aside wooden piano bench (left-front of piano)
    let bench_c = po + Vec3::new(-1.08, 0.0, 0.68);
    buf.fill_box(bench_c + Vec3::new(-0.36, 0.36, -0.20), bench_c + Vec3::new(0.36, 0.48, 0.20), |v, _| walnut(v));
    for sx in [-0.28_f32, 0.28] {
        for sz in [-0.13_f32, 0.13] {
            buf.fill_box(
                bench_c + Vec3::new(sx - 0.04, 0.0, sz - 0.04),
                bench_c + Vec3::new(sx + 0.04, 0.38, sz + 0.04),
                |v, _| walnut_dark(v),
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Landmark 2: Triangle surface rasterizer for fences, gate & tree bark
// ---------------------------------------------------------------------------

fn rasterize_tri(a: Vec3, b: Vec3, c: Vec3, step: f32, mut emit: impl FnMut(IVec3, Vec3, Vec3)) {
    let ab = a.distance(b);
    let ac = a.distance(c);
    let bc = b.distance(c);
    let max_e = ab.max(ac).max(bc);
    if max_e < 1e-6 {
        return;
    }
    let n1 = ((ab.max(bc) / step).ceil() as usize).clamp(1, 512);
    let n2 = ((ac.max(bc) / step).ceil() as usize).clamp(1, 512);
    for i in 0..=n1 {
        let u = i as f32 / n1 as f32;
        let max_j = (((1.0 - u) * n2 as f32).ceil() as usize).min(n2);
        for j in 0..=max_j {
            let v = (j as f32 / n2 as f32).min(1.0 - u);
            let w = (1.0 - u - v).max(0.0);
            let p = a * w + b * u + c * v;
            emit(world_to_vox(p), p, Vec3::new(w, u, v));
        }
    }
}

fn stamp_painted_fences(buf: &mut StampBuf, geo: &farm::Geo) {
    let step = VOX * 0.55;
    for tri in geo.idx.chunks_exact(3) {
        let (ia, ib, ic) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        let (a, b, c) = (geo.pos[ia], geo.pos[ib], geo.pos[ic]);
        let (ca, cb, cc) = (geo.col[ia], geo.col[ib], geo.col[ic]);
        rasterize_tri(a, b, c, step, |vx, p, bary| {
            let mut lin = ca * bary.x + cb * bary.y + cc * bary.z;
            // the yard's own fence and gate (x -17..2, z -12..12) are kept in clean, even paint
            if p.x > -17.5 && p.x < 4.8 && p.z.abs() < 12.5 {
                buf.set(vx, Voxel::from_linear(Mat::PaintedWood, lin));
                return;
            }
            // Subtle peeling paint / weathering matching weathered.wesl kind 4
            let peel = vnoise(Vec2::new(p.x + p.z * 0.71, p.y * 2.0) * 3.0, 97);
            if peel > 0.34 {
                lin = lin.lerp(srgb(0.46, 0.42, 0.35), 0.35);
            }
            let damp = 1.0 - smoothstep(0.0, 0.45, p.y - terrain::height(p.xz()));
            if damp > 0.1 {
                lin = lin.lerp(lin * Vec3::new(0.62, 0.72, 0.46), damp * 0.65);
            }
            // old white paint in a few warm tones
            let tone = (lin.dot(Vec3::new(0.30, 0.59, 0.11)).max(0.0).sqrt() * 7.0).round() / 7.0;
            let lin = Vec3::new(1.0, 0.955, 0.86) * (tone * tone);
            buf.set(vx, Voxel::from_linear(Mat::PaintedWood, lin));
        });
    }
}

// ---------------------------------------------------------------------------
// Landmark 3: All Placed Trees & Rocks from farm::farm()
// ---------------------------------------------------------------------------

fn stamp_trees_and_rocks(buf: &mut StampBuf, f: &farm::Farm) {
    // Walkable-zone procedural trees & rocks (within player BOUNDS + margin)
    let walkable_forest: Vec<&crate::map::Item> = f.forest.iter().filter(|it| it.at.length() <= 178.0).collect();

    // 1. Dark forest humus & mossy root-litter patches around every tree foot
    for it in f.items.iter().chain(walkable_forest.iter().copied()).filter(|it| it.kind.is_tree()) {
        let Some(tk) = it.kind.tree_kind() else { continue };
        let trunk_r = tk.spec().trunk_radius * it.size;
        let litter_r = trunk_r * 2.2 + 0.65;
        let vx0 = ((it.at.x - litter_r) * VOX_PER_M).floor() as i32;
        let vx1 = ((it.at.x + litter_r) * VOX_PER_M).ceil() as i32;
        let vz0 = ((it.at.y - litter_r) * VOX_PER_M).floor() as i32;
        let vz1 = ((it.at.y + litter_r) * VOX_PER_M).ceil() as i32;
        for vz in vz0..=vz1 {
            for vx in vx0..=vx1 {
                let p = Vec2::new((vx as f32 + 0.5) * VOX, (vz as f32 + 0.5) * VOX);
                let d = p.distance(it.at) + 0.35 * vnoise(p * 1.4, 160);
                if d <= litter_r {
                    let top_vy = (terrain::height(p) * VOX_PER_M).floor() as i32;
                    let n = hash2(IVec2::new(vx, vz), 161);
                    let mossy = d < trunk_r * 1.5 && n > 0.62;
                    let col = if mossy {
                        Vec3::new(0.20 + 0.06 * n, 0.27 + 0.07 * n, 0.11 + 0.03 * n)
                    } else {
                        Vec3::new(0.18 + 0.06 * n, 0.13 + 0.05 * n, 0.08 + 0.03 * n)
                    };
                    buf.set(IVec3::new(vx, top_vy, vz), Voxel::from_srgb_f32(Mat::ForestHumus, col.x, col.y, col.z));
                    // Clear grass blades right around trunk foot without disturbing other landmarks
                    for up in 1..=2 {
                        let av = IVec3::new(vx, top_vy + up, vz);
                        if buf.get(av).is_none() {
                            buf.set(av, Voxel::AIR);
                        }
                    }
                }
            }
        }
    }

    // 2. Stamp native micro-voxel trees from `f.tree_voxels`
    for (_id, vtree) in &f.tree_voxels {
        for &(vx, mat, lin) in &vtree.voxels {
            let vox = Voxel::from_linear(mat, lin);
            if matches!(mat, Mat::Bark | Mat::BirchBark) {
                buf.set(vx, vox);
            } else {
                buf.set_unless_bark(vx, vox);
            }
        }
    }

    // 2b. Stamp walkable procedural forest trees in parallel from pre-built native voxel archetypes
    let archetypes = farm::species_voxel_archetypes();
    let forest_trees: Vec<&crate::map::Item> = walkable_forest.iter().copied().filter(|it| it.kind.is_tree()).collect();
    if !forest_trees.is_empty() {
        let n_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(8);
        let slice_len = forest_trees.len().div_ceil(n_threads).max(1);
        let local_bufs: Vec<StampBuf> = std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(n_threads);
            for chunk in forest_trees.chunks(slice_len) {
                handles.push(s.spawn(move || {
                    let mut lbuf = StampBuf::new();
                    for &it in chunk {
                        let Some(tk) = it.kind.tree_kind() else { continue };
                        let vtree = &archetypes[farm::archetype_index(tk, it.seed)];
                        let gy = terrain::height(it.at);
                        let base_world = Vec3::new(it.at.x, gy, it.at.y);
                        let (sin_t, cos_t) = it.turn.sin_cos();
                        let sc = it.size;
                        let fd = forest::depth(it.at);
                        // When scaling up strongly above 1.14, slightly pad bark/leaf footprints so trunks never get pinholes
                        let fill_pad = if sc > 1.14 { (sc - 1.10).min(0.32) * 0.45 } else { 0.0 };

                        for &(lv, mat, raw_lin) in &vtree.voxels {
                            let is_bark = matches!(mat, Mat::Bark | Mat::BirchBark);
                            let lin = if is_bark {
                                forest::bark_tint(raw_lin, fd)
                            } else {
                                forest::leaf_tint(raw_lin, fd)
                            };
                            let vox = Voxel::from_linear(mat, lin);

                            let lx = (lv.x as f32 + 0.5) * VOX * sc;
                            let ly = (lv.y as f32 + 0.5) * VOX * sc;
                            let lz = (lv.z as f32 + 0.5) * VOX * sc;
                            let wx = base_world.x + lx * cos_t - lz * sin_t;
                            let wy = base_world.y + ly;
                            let wz = base_world.z + lx * sin_t + lz * cos_t;

                            if fill_pad <= 0.0 {
                                let dv = IVec3::new(
                                    (wx * VOX_PER_M).floor() as i32,
                                    (wy * VOX_PER_M).floor() as i32,
                                    (wz * VOX_PER_M).floor() as i32,
                                );
                                if is_bark {
                                    lbuf.set(dv, vox);
                                } else {
                                    lbuf.set_unless_bark(dv, vox);
                                }
                            } else {
                                let half = VOX * (0.5 + fill_pad);
                                let x0 = ((wx - half) * VOX_PER_M).floor() as i32;
                                let x1 = ((wx + half) * VOX_PER_M).floor() as i32;
                                let y0 = ((wy - half) * VOX_PER_M).floor() as i32;
                                let y1 = ((wy + half) * VOX_PER_M).floor() as i32;
                                let z0 = ((wz - half) * VOX_PER_M).floor() as i32;
                                let z1 = ((wz + half) * VOX_PER_M).floor() as i32;
                                for dy in y0..=y1 {
                                    for dz in z0..=z1 {
                                        for dx in x0..=x1 {
                                            let dv = IVec3::new(dx, dy, dz);
                                            if is_bark {
                                                lbuf.set(dv, vox);
                                            } else {
                                                lbuf.set_unless_bark(dv, vox);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    lbuf
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for lbuf in local_bufs {
            buf.merge_from(lbuf);
        }
    }

    // 3. Organic lumpy mossy boulders for every Kind::Rock (map + walkable forest)
    for it in f.items.iter().chain(walkable_forest.iter().copied()).filter(|it| it.kind == Kind::Rock) {
        let r = 0.6 * it.size;
        let gy = terrain::height(it.at);
        let center = Vec3::new(it.at.x, gy + r * 0.12, it.at.y);
        let rx = r * 1.15;
        let ry = r * 0.78;
        let rz = r * 1.08;
        let v0 = world_to_vox(center - Vec3::new(rx * 1.3, ry * 1.3, rz * 1.3));
        let v1 = world_to_vox(center + Vec3::new(rx * 1.3, ry * 1.3, rz * 1.3));
        let rot = Vec2::from_angle(it.turn);
        for vy in v0.y..=v1.y {
            for vz in v0.z..=v1.z {
                for vx in v0.x..=v1.x {
                    let v = IVec3::new(vx, vy, vz);
                    let w = vox_center(v);
                    let rel = w - center;
                    let r_xz = rot.rotate(rel.xz());
                    let q = Vec3::new(r_xz.x / rx, rel.y / ry, r_xz.y / rz);
                    let d = q.length();
                    if d > 1.32 {
                        continue;
                    }
                    let lump = 0.24 * vnoise3(q * 2.1, it.seed) + 0.10 * vnoise3(q * 4.7, it.seed + 7);
                    if d <= 1.0 + lump {
                        let fine = hash3(v, it.seed + 19);
                        let top_moss = q.y > 0.25 && vnoise3(q * 3.0, it.seed + 31) > 0.05;
                        let vox = if top_moss {
                            Voxel::from_srgb_f32(Mat::MossStone, 0.29 + 0.09 * fine, 0.39 + 0.10 * fine, 0.16 + 0.05 * fine)
                        } else {
                            let tone = 0.38 + 0.16 * vnoise3(q * 3.5, it.seed + 11) + 0.08 * fine;
                            Voxel::from_srgb_f32(Mat::Stone, tone * 1.04, tone * 0.99, tone * 0.92)
                        };
                        buf.set(v, vox);
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Landmark 4: The Weathered Trestle Table
// ---------------------------------------------------------------------------

fn stamp_table(buf: &mut StampBuf) {
    let top = items::table_top();
    let top_vy = (top * VOX_PER_M).round() as i32 - 1;
    let (cx, cz) = (TABLE_AT.x, TABLE_AT.y);
    let (hx, hz) = (TABLE_HALF.x, TABLE_HALF.y);

    let tbl_wood = |v: IVec3, shade: f32| -> Voxel {
        let g = hash3(v, 170);
        Voxel::from_srgb_f32(
            Mat::Wood,
            (0.50 + 0.10 * g) * shade,
            (0.42 + 0.08 * g) * shade,
            (0.33 + 0.07 * g) * shade,
        )
    };

    // 3 planks running along Z (one plank slightly shorter & subtly tinted)
    let planks = 3;
    let pw = 2.0 * hx / planks as f32;
    for i in 0..planks {
        let x0 = cx - hx + pw * i as f32;
        let x1 = x0 + pw;
        let short = if i == 2 { 0.08 } else { 0.0 };
        let shade = [0.98_f32, 0.91, 1.04][i];
        let vx0 = world_to_vox(Vec3::new(x0 + 0.01, 0.0, 0.0)).x;
        let vx1 = world_to_vox(Vec3::new(x1 - 0.01, 0.0, 0.0)).x;
        let vz0 = world_to_vox(Vec3::new(0.0, 0.0, cz - hz - short)).z;
        let vz1 = world_to_vox(Vec3::new(0.0, 0.0, cz + hz - short)).z;
        for vz in vz0..=vz1 {
            for vx in vx0..=vx1 {
                let v = IVec3::new(vx, top_vy, vz);
                buf.set(v, tbl_wood(v, shade));
            }
        }
    }

    // Battens under planks
    for s in [-1.0_f32, 1.0] {
        let bz = cz + s * (hz - 0.12);
        let vx0 = world_to_vox(Vec3::new(cx - hx + 0.02, 0.0, 0.0)).x;
        let vx1 = world_to_vox(Vec3::new(cx + hx - 0.02, 0.0, 0.0)).x;
        let vz = world_to_vox(Vec3::new(0.0, 0.0, bz)).z;
        for vx in vx0..=vx1 {
            let v = IVec3::new(vx, top_vy - 1, vz);
            buf.set(v, tbl_wood(v, 0.80));
        }
        // Splayed legs
        for t in [-1.0_f32, 1.0] {
            let foot = Vec2::new(cx + t * (hx - 0.02), bz + s * 0.04);
            let g = terrain::height(foot) - 0.08;
            let head = Vec3::new(cx + t * (hx - 0.07), (top_vy - 1) as f32 * VOX + 0.04, bz);
            buf.fill_beam(Vec3::new(foot.x, g, foot.y), head, 0.055, |v, _| tbl_wood(v, 0.84));
        }
    }

    // Bottom rail between the legs near the ground
    let rail_y = terrain::height(TABLE_AT) + 0.22;
    buf.fill_beam(
        Vec3::new(cx, rail_y, cz - hz + 0.10),
        Vec3::new(cx + 0.02, rail_y + 0.03, cz + hz - 0.10),
        0.045,
        |v, _| tbl_wood(v, 0.74),
    );
}

// ---------------------------------------------------------------------------
// Landmark 4b: The deposit box by the porch steps (its lid is a mesh in deposit.rs)
// ---------------------------------------------------------------------------

fn stamp_deposit_box(buf: &mut StampBuf) {
    use crate::deposit::{BODY_VOX, BOX_VX, BOX_VZ, base_vy, ground_range};
    let base = base_vy();
    let foot = (ground_range().0 * VOX_PER_M).floor() as i32 - 1;
    let top = base + BODY_VOX;
    let teal = |v: IVec3, k: f32| {
        let g = hash3(v, 431);
        // plank seams: every other course a shade darker
        let course = if (v.y - base).rem_euclid(2) == 0 { 1.0 } else { 0.86 };
        let k = k * course * (0.94 + 0.1 * g);
        Voxel::from_srgb_f32(Mat::PaintedWood, 0.16 * k, 0.52 * k, 0.55 * k)
    };
    let cream = |v: IVec3| {
        let g = hash3(v, 432);
        Voxel::from_srgb_f32(Mat::PaintedWood, 0.93 - 0.05 * g, 0.88 - 0.05 * g, 0.74 - 0.05 * g)
    };
    for vz in BOX_VZ.0..=BOX_VZ.1 {
        for vx in BOX_VX.0..=BOX_VX.1 {
            let corner = (vx == BOX_VX.0 || vx == BOX_VX.1) && (vz == BOX_VZ.0 || vz == BOX_VZ.1);
            for vy in foot..=top {
                let v = IVec3::new(vx, vy, vz);
                let rim = vy == top && (vx == BOX_VX.0 || vx == BOX_VX.1 || vz == BOX_VZ.0 || vz == BOX_VZ.1);
                buf.set(v, if corner || rim { cream(v) } else { teal(v, 1.0) });
            }
            // room for the lid, and nothing growing through it
            for vy in top + 1..=top + 3 {
                buf.set(IVec3::new(vx, vy, vz), Voxel::AIR);
            }
        }
    }
    // a painted gold coin on the front, so you know what it's for
    let mid = (BOX_VX.0 + BOX_VX.1) / 2;
    for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
        let v = IVec3::new(mid + dx, base + 2 + dy, BOX_VZ.1);
        buf.set(v, Voxel::from_srgb_f32(Mat::PaintedWood, 0.95, 0.74, 0.20));
    }
}

// ---------------------------------------------------------------------------
// Landmark 5: Demo mode tilled crop plot & river-fed irrigation channel
// ---------------------------------------------------------------------------

fn stamp_demo_plot_and_channel(buf: &mut StampBuf) {
    // 1. Furrowed tilled soil plot: x in -12..-4, z in -6..-1
    let vx0 = world_to_vox(Vec3::new(-12.0, 0.0, 0.0)).x;
    let vx1 = world_to_vox(Vec3::new(-4.0, 0.0, 0.0)).x - 1;
    let vz0 = world_to_vox(Vec3::new(0.0, 0.0, -6.0)).z;
    let vz1 = world_to_vox(Vec3::new(0.0, 0.0, -1.0)).z - 1;
    for vz in vz0..=vz1 {
        let furrow = vz.rem_euclid(4) == 1;
        for vx in vx0..=vx1 {
            let p = Vec2::new((vx as f32 + 0.5) * VOX, (vz as f32 + 0.5) * VOX);
            let top_vy = (terrain::height(p) * VOX_PER_M).floor() as i32;
            // Clear grass blades/wildflowers on top
            buf.set(IVec3::new(vx, top_vy + 1, vz), Voxel::AIR);
            buf.set(IVec3::new(vx, top_vy + 2, vz), Voxel::AIR);
            buf.set(IVec3::new(vx, top_vy + 3, vz), Voxel::AIR);
            let n = hash2(IVec2::new(vx, vz), 181);
            if furrow {
                buf.set(IVec3::new(vx, top_vy, vz), Voxel::AIR);
                let v = IVec3::new(vx, top_vy - 1, vz);
                buf.set(v, Voxel::from_srgb_f32(Mat::TilledSoil, 0.24 + 0.04 * n, 0.16 + 0.03 * n, 0.09 + 0.02 * n));
            } else {
                let ridge_shade = if vz.rem_euclid(4) == 3 { 1.06 } else { 0.96 };
                let v = IVec3::new(vx, top_vy, vz);
                buf.set(
                    v,
                    Voxel::from_srgb_f32(
                        Mat::TilledSoil,
                        (0.32 + 0.06 * n) * ridge_shade,
                        (0.22 + 0.04 * n) * ridge_shade,
                        (0.13 + 0.03 * n) * ridge_shade,
                    ),
                );
            }
        }
    }

    // 2. Scenic hand-dug irrigation channel from riverbank (x = -27.5) to x = -14.5 around z = -3.8
    let ch_x0 = world_to_vox(Vec3::new(-29.0, 0.0, 0.0)).x;
    let ch_x1 = world_to_vox(Vec3::new(-14.0, 0.0, 0.0)).x;
    let ch_z0 = world_to_vox(Vec3::new(0.0, 0.0, -6.2)).z;
    let ch_z1 = world_to_vox(Vec3::new(0.0, 0.0, -1.6)).z;
    let water_top_vy = ((WATER_Y * VOX_PER_M) - 0.5).floor() as i32; // -6, matching river waterline

    for vz in ch_z0..=ch_z1 {
        for vx in ch_x0..=ch_x1 {
            let p = Vec2::new((vx as f32 + 0.5) * VOX, (vz as f32 + 0.5) * VOX);
            if p.x < -28.5 || p.x > -14.3 {
                continue;
            }
            let z_center = -3.8 + 0.55 * ((p.x + 21.0) * 0.42).sin();
            let dz = (p.y - z_center).abs();
            // Broad enough for the terraced cut and sparkling water to read clearly from eye height
            let flare_river = smoothstep(-23.5, -28.0, p.x) * 0.55;
            let basin = ((-((p.x + 15.1) / 0.85).powi(2))).exp() * 0.45;
            let half_w = 0.62 + flare_river + basin + 0.08 * vnoise(p * 2.5, 190);
            let shelf_w = half_w + 0.36;
            let soak_w = shelf_w + 0.42;
            if dz > soak_w {
                continue;
            }

            let h = terrain::height(p);
            let top_vy = (h * VOX_PER_M).floor() as i32;
            let t_east = ((p.x + 28.0) / 13.5).clamp(0.0, 1.0);
            let bed_y = WATER_Y - 0.48 + 0.14 * t_east;
            let bed_vy = (bed_y * VOX_PER_M).floor() as i32;

            buf.set(IVec3::new(vx, top_vy + 1, vz), Voxel::AIR);
            buf.set(IVec3::new(vx, top_vy + 2, vz), Voxel::AIR);

            if dz <= half_w {
                for vy in (bed_vy - 1)..=(top_vy.max(water_top_vy)) {
                    let v = IVec3::new(vx, vy, vz);
                    let n = hash3(v, 191);
                    if vy <= bed_vy {
                        buf.set(v, Voxel::from_srgb_f32(Mat::WetSoil, 0.16 + 0.04 * n, 0.11 + 0.03 * n, 0.06 + 0.02 * n));
                    } else if vy <= water_top_vy {
                        buf.set(v, Voxel::from_srgb_f32(Mat::Water, 0.16 + 0.04 * n, 0.38 + 0.05 * n, 0.49 + 0.06 * n));
                    } else {
                        buf.set(v, Voxel::AIR);
                    }
                }
            } else if dz <= shelf_w {
                // Sloped muddy step shelf right above the waterline so the canal opens cleanly to the sky
                let shelf_vy = (water_top_vy + 2).min(top_vy - 1);
                for vy in (bed_vy.min(shelf_vy))..=top_vy {
                    let v = IVec3::new(vx, vy, vz);
                    let n = hash3(v, 192);
                    if vy <= shelf_vy {
                        buf.set(v, Voxel::from_srgb_f32(Mat::WetSoil, 0.18 + 0.04 * n, 0.13 + 0.03 * n, 0.07 + 0.02 * n));
                    } else {
                        buf.set(v, Voxel::AIR);
                    }
                }
            } else {
                // Dark soaked bank rim bordering the meadow grass
                let lo_vy = (water_top_vy + 1).min(top_vy - 1);
                for vy in lo_vy..=top_vy {
                    let v = IVec3::new(vx, vy, vz);
                    let n = hash3(v, 193);
                    buf.set(v, Voxel::from_srgb_f32(Mat::WetSoil, 0.21 + 0.05 * n, 0.15 + 0.04 * n, 0.09 + 0.02 * n));
                }
            }
        }
    }
}

/// Flowering shrubs & wild berry bushes (x, z, radius, blossom RGB)
pub(crate) const SHRUBS: [(f32, f32, f32, (f32, f32, f32)); 20] = [
    // Around the yard fence & gate (visible right from spawn!)
    (4.8, -1.8, 0.72, (0.98, 0.30, 0.56)),   // wild rose magenta
    (5.4, -3.2, 0.58, (1.00, 0.80, 0.14)),   // golden forsythia
    (2.4, 3.6, 0.65, (0.98, 0.34, 0.58)),    // wild rose
    (-1.2, 5.2, 0.68, (0.64, 0.38, 0.96)),   // lilac bush
    (-13.8, 2.2, 0.76, (0.96, 0.22, 0.30)),  // crimson berry bush
    (-15.2, -9.8, 0.80, (0.98, 0.52, 0.16)), // marigold-orange flowering shrub
    (-2.5, -13.2, 0.66, (0.96, 0.44, 0.72)), // farmhouse corner rose
    (2.5, -11.6, 0.70, (0.58, 0.42, 0.96)),  // lilac by east wall
    // Toward the big oak & pasture
    (5.2, 14.0, 0.82, (0.98, 0.30, 0.52)),
    (-10.5, 19.5, 0.78, (1.00, 0.82, 0.16)),
    (1.8, 23.0, 0.74, (0.66, 0.38, 0.94)),
    (-11.8, 33.0, 0.85, (0.95, 0.22, 0.28)),
    // Along the riverbank
    (-20.2, 6.5, 0.75, (0.30, 0.62, 0.98)),  // hydrangea blue
    (-21.0, -14.5, 0.78, (0.98, 0.36, 0.62)),
    (-18.5, 22.0, 0.82, (1.00, 0.76, 0.14)),
    (-16.5, 44.0, 0.86, (0.62, 0.36, 0.95)),
    // Across the river & east meadow
    (-36.5, -6.0, 0.90, (0.98, 0.30, 0.54)),
    (-38.0, 10.0, 0.88, (1.00, 0.82, 0.14)),
    (14.0, -4.0, 0.85, (0.96, 0.48, 0.16)),
    (18.0, 8.5, 0.82, (0.64, 0.38, 0.96)),
];

/// Which bush it is, by its blossom.
pub(crate) fn shrub_id((r, g, b): (f32, f32, f32)) -> &'static str {
    if b > 0.9 {
        if r < 0.4 { "shrub_hydrangea" } else { "shrub_lilac" }
    } else if g > 0.7 {
        "shrub_forsythia"
    } else if b < 0.2 {
        "shrub_marigold"
    } else if b < 0.35 {
        "shrub_berry"
    } else {
        "shrub_rose"
    }
}

/// Lush flowering wild rose / berry shrubs around fence corners, lane, and meadows,
/// those that are `want`ed.
fn stamp_shrubs(buf: &mut StampBuf, want: impl Fn(&str) -> bool) {
    for (idx, &(sx, sz, rad, (br, bg, bb))) in SHRUBS.iter().enumerate() {
        if !want(shrub_id((br, bg, bb))) {
            continue;
        }
        let gy = terrain::height(Vec2::new(sx, sz));
        let center = Vec3::new(sx, gy + rad * 0.46, sz);
        let seed = 4100 + idx as u32 * 37;
        let v0 = world_to_vox(center - Vec3::splat(rad * 1.3));
        let v1 = world_to_vox(center + Vec3::splat(rad * 1.3));
        for vy in v0.y..=v1.y {
            for vz in v0.z..=v1.z {
                for vx in v0.x..=v1.x {
                    let v = IVec3::new(vx, vy, vz);
                    let w = vox_center(v);
                    if w.y < gy - 0.05 {
                        continue;
                    }
                    let q = (w - center) / Vec3::new(rad * 1.12, rad * 0.86, rad * 1.08);
                    let d = q.length();
                    let lump = 0.24 * vnoise3(q * 2.6, seed);
                    if d <= 1.0 + lump {
                        let n = hash3(v, seed + 13);
                        // Bright blossom clusters on the outer sunlit shell
                        let is_bloom = d > 0.68 && q.y > -0.25 && vnoise3(w * 2.6, seed + 41) > 0.22 && n > 0.30;
                        let vox = if is_bloom {
                            let b_jit = 0.90 + 0.18 * hash3(v, seed + 29);
                            Voxel::from_srgb_f32(
                                Mat::Wildflower,
                                (br * b_jit).min(1.0),
                                (bg * b_jit).min(1.0),
                                (bb * b_jit).min(1.0),
                            )
                        } else {
                            let sun = (q.y * 0.5 + 0.5).clamp(0.0, 1.0);
                            let r_c = 0.10 + 0.16 * sun + 0.06 * n;
                            let g_c = 0.32 + 0.28 * sun + 0.08 * n;
                            let b_c = 0.11 + 0.08 * sun + 0.04 * n;
                            Voxel::from_srgb_f32(Mat::Leaf, r_c, g_c, b_c)
                        };
                        buf.set(v, vox);
                    }
                }
            }
        }
    }
}

/// Vibrant flower boxes tucked beneath the farmhouse windows
fn stamp_flower_boxes(buf: &mut StampBuf) {
    // 2. Colorful flower boxes beneath the farmhouse front (south) windows
    let win_y = Y_FLOOR + 0.85;
    let box_z = HOUSE_ORIGIN.y + HZ + 0.22;
    for wx_off in [-3.4_f32, 3.4_f32] {
        let bx = HOUSE_ORIGIN.x + wx_off;
        // Wooden planter box
        buf.fill_box(
            Vec3::new(bx - 0.85, win_y - 0.25, box_z - 0.16),
            Vec3::new(bx + 0.85, win_y - 0.02, box_z + 0.16),
            |v, _| dark_timber_voxel(v),
        );
        // Overflowing greenery & bright geranium / marigold / lavender blooms
        let v0 = world_to_vox(Vec3::new(bx - 0.80, win_y, box_z - 0.14));
        let v1 = world_to_vox(Vec3::new(bx + 0.80, win_y + 0.28, box_z + 0.18));
        for vy in v0.y..=v1.y {
            for vz in v0.z..=v1.z {
                for vx in v0.x..=v1.x {
                    let v = IVec3::new(vx, vy, vz);
                    let r = hash3(v, 4888);
                    if vy == v1.y && r < 0.45 {
                        continue;
                    }
                    let vox = if vy >= v0.y + 1 && r > 0.56 {
                        let pick = hash3(v, 4889);
                        if pick < 0.42 {
                            Voxel::from_srgb_f32(Mat::Wildflower, 0.98, 0.18, 0.24) // scarlet geranium
                        } else if pick < 0.74 {
                            Voxel::from_srgb_f32(Mat::Wildflower, 1.00, 0.72, 0.10) // bright marigold
                        } else {
                            Voxel::from_srgb_f32(Mat::Wildflower, 0.68, 0.38, 0.98) // lavender
                        }
                    } else {
                        Voxel::from_srgb_f32(Mat::Leaf, 0.16 + 0.08 * r, 0.48 + 0.14 * r, 0.14 + 0.05 * r)
                    };
                    buf.set(v, vox);
                }
            }
        }
    }
}

/// A weathered wooden river jetty extending into the water
fn stamp_jetty(buf: &mut StampBuf) {
    // 3. Weathered wooden river jetty / dock extending from the east bank into the river
    let dock_z = -7.5_f32;
    let dock_x0 = terrain::river_x(dock_z) + RIVER_HALF - 4.2; // out over the water
    let dock_x1 = terrain::river_x(dock_z) + RIVER_HALF + 2.2; // anchored into the bank
    let dock_y = WATER_Y + 0.48;
    // Deck planks
    buf.fill_box(
        Vec3::new(dock_x0, dock_y, dock_z - 1.15),
        Vec3::new(dock_x1, dock_y + 0.12, dock_z + 1.15),
        |v, _| {
            if (v.x.rem_euclid(3)) == 0 && hash3(v, 4910) > 0.85 {
                Voxel::AIR
            } else {
                porch_plank_voxel(v)
            }
        },
    );
    // Support beams underneath
    for sz in [dock_z - 0.92, dock_z + 0.92] {
        buf.fill_box(
            Vec3::new(dock_x0 + 0.15, dock_y - 0.18, sz - 0.10),
            Vec3::new(dock_x1 - 0.15, dock_y - 0.02, sz + 0.10),
            |v, _| dark_timber_voxel(v),
        );
    }
    // Timber pilings & mooring posts rising above the deck
    for px in [dock_x0 + 0.25, dock_x0 + 2.4, dock_x0 + 4.6] {
        for pz in [dock_z - 1.05, dock_z + 1.05] {
            let post_top = if px < dock_x0 + 0.6 { dock_y + 0.95 } else { dock_y + 0.35 };
            buf.fill_box(
                Vec3::new(px - 0.10, WATER_Y - 1.5, pz - 0.10),
                Vec3::new(px + 0.10, post_top, pz + 0.10),
                |v, _| weathered_wood_voxel(v),
            );
        }
    }
}

/// Mossy fallen logs studded with bright shelf mushrooms
fn stamp_mossy_logs(buf: &mut StampBuf) {
    // 4. Mossy fallen logs with bright orange/red shelf mushrooms
    let logs: &[(Vec2, Vec2, f32)] = &[
        (Vec2::new(-10.5, 29.5), Vec2::new(-14.2, 31.8), 0.34),
        (Vec2::new(-16.5, 51.0), Vec2::new(-19.8, 54.0), 0.38),
        (Vec2::new(-21.2, 13.0), Vec2::new(-19.0, 16.5), 0.30),
    ];
    for (li, &(a2, b2, r)) in logs.iter().enumerate() {
        let a = Vec3::new(a2.x, terrain::height(a2) + r * 0.55, a2.y);
        let b = Vec3::new(b2.x, terrain::height(b2) + r * 0.55, b2.y);
        let seed = 4950 + li as u32 * 23;
        buf.fill_beam(a, b, r, |v, w| {
            let n = hash3(v, seed);
            let top = w.y > a.y.min(b.y) + r * 0.35;
            if top && n > 0.86 {
                // Bright golden-orange shelf fungus
                Voxel::from_srgb_f32(Mat::Wildflower, 0.98, 0.50, 0.12)
            } else if top && n > 0.45 {
                // Lush moss blanket
                Voxel::from_srgb_f32(Mat::MossStone, 0.24 + 0.10 * n, 0.48 + 0.14 * n, 0.14 + 0.05 * n)
            } else {
                Voxel::from_srgb_f32(Mat::Bark, 0.30 + 0.08 * n, 0.22 + 0.06 * n, 0.15 + 0.04 * n)
            }
        });
    }
}

/// One thing on its own, for the catalogue: every voxel of it that isn't air.
pub(crate) fn stamp_alone(id: &str) -> Vec<(IVec3, Voxel)> {
    let mut buf = StampBuf::new();
    match id {
        "farmhouse" => stamp_farmhouse(&mut buf, false),
        "rag_rug" => stamp_rag_rug(&mut buf),
        "settle_bench" => stamp_settle_bench(&mut buf),
        "crate_boards" => stamp_crate_and_boards(&mut buf),
        "piano" => stamp_piano(&mut buf, FLOOR_VY),
        "flower_boxes" => stamp_flower_boxes(&mut buf),
        "table" => stamp_table(&mut buf),
        "deposit_box" => stamp_deposit_box(&mut buf),
        "jetty" => stamp_jetty(&mut buf),
        "mossy_logs" => stamp_mossy_logs(&mut buf),
        shrub => stamp_shrubs(&mut buf, |s| s == shrub),
    }
    let mut out = buf.solid();
    // several of them stand about the valley: the first will do
    let near = match id {
        "mossy_logs" => Some(Vec2::new(-12.4, 30.6)),
        _ => SHRUBS.iter().find(|s| shrub_id(s.3) == id).map(|s| Vec2::new(s.0, s.1)),
    };
    if let Some(c) = near {
        out.retain(|(v, _)| vox_center(*v).xz().distance(c) < 3.5);
    }
    out
}

pub(crate) fn stamp_fence(geo: &farm::Geo) -> Vec<(IVec3, Voxel)> {
    let mut buf = StampBuf::new();
    stamp_painted_fences(&mut buf, geo);
    buf.solid()
}

/// A boulder as it's stamped on open ground, for the catalogue.
pub(crate) fn stamp_rock(size: f32, seed: u32) -> Vec<(IVec3, Voxel)> {
    let mut buf = StampBuf::new();
    let rock = crate::map::Item { id: 0, kind: Kind::Rock, at: Vec2::ZERO, size, lean: Vec2::ZERO, turn: 0.7, seed };
    let alone = farm::Farm { geo: vec![], tree_geo: vec![], tree_voxels: vec![], items: vec![rock], forest: vec![], tracks: vec![], trees: vec![] };
    stamp_trees_and_rocks(&mut buf, &alone);
    buf.solid()
}

// ---------------------------------------------------------------------------
// WorldStamps API
// ---------------------------------------------------------------------------

impl WorldStamps {
    /// Nothing built: bare land.
    pub fn empty() -> WorldStamps {
        StampBuf::new().finish(false)
    }

    pub fn build(demo: bool) -> WorldStamps {
        let mut buf = StampBuf::new();
        let f = farm::farm();

        if !removed("farmhouse") {
            stamp_farmhouse(&mut buf, !removed("rag_rug"));
        }
        if !removed("settle_bench") {
            stamp_settle_bench(&mut buf);
        }
        if !removed("crate_boards") {
            stamp_crate_and_boards(&mut buf);
        }
        if !removed("piano") {
            stamp_piano(&mut buf, FLOOR_VY);
        }
        stamp_painted_fences(&mut buf, &f.geo[PAINTED]);
        stamp_trees_and_rocks(&mut buf, f);
        if !removed("table") {
            stamp_table(&mut buf);
        }
        if !removed("deposit_box") {
            stamp_deposit_box(&mut buf);
        }
        stamp_shrubs(&mut buf, |id| !removed(id));
        if !removed("flower_boxes") {
            stamp_flower_boxes(&mut buf);
        }
        if !removed("jetty") {
            stamp_jetty(&mut buf);
        }
        if !removed("mossy_logs") {
            stamp_mossy_logs(&mut buf);
        }
        if demo {
            stamp_demo_plot_and_channel(&mut buf);
        }

        buf.finish(demo)
    }

    /// Inclusive `(min_cy, max_cy)` chunk Y range for the `4 m × 4 m` column `(cx, cz)`.
    pub fn column_y_range(&self, cx: i32, cz: i32) -> (i32, i32) {
        let x0 = cx as f32 * (CS_I as f32 * VOX);
        let z0 = cz as f32 * (CS_I as f32 * VOX);
        let span = CS_I as f32 * VOX;
        // every half metre: a crag can rise a whole ledge between wider samples
        let samples = (0..=8).flat_map(|j| (0..=8).map(move |i| Vec2::new(x0, z0) + Vec2::new(i as f32, j as f32) * span / 8.0));
        let mut min_h = f32::INFINITY;
        let mut max_h = f32::NEG_INFINITY;
        for p in samples {
            let h = terrain::height(p);
            min_h = min_h.min(h);
            max_h = max_h.max(h);
        }
        let min_vy = ((min_h - 0.8) * VOX_PER_M).floor() as i32;
        // down on the glen floor the ground is solid from y = -4 m; up on the hills it is
        // only filled a good dig's depth below the surface, not all the way down
        let dig_vy = ((min_h - 5.0) * VOX_PER_M).floor() as i32;
        let min_cy = min_vy.div_euclid(CS_I).min(dig_vy.div_euclid(CS_I).max(-1));

        let top_vy = ((max_h.max(WATER_Y) + 0.5) * VOX_PER_M).ceil() as i32;
        let terrain_top_cy = top_vy.div_euclid(CS_I) + 1;
        let stamp_max_cy = self.col_max_cy.get(&IVec2::new(cx, cz)).copied().unwrap_or(i32::MIN);
        let max_cy = terrain_top_cy.max(stamp_max_cy);
        (min_cy, max_cy)
    }
}

// ---------------------------------------------------------------------------
// Live 32 × 32 × 32 Chunk Generation
// ---------------------------------------------------------------------------

pub fn generate_chunk(coord: IVec3, stamps: &WorldStamps, overrides: &HashMap<IVec3, Voxel>) -> Chunk {
    let x0 = coord.x * CS_I;
    let y0 = coord.y * CS_I;
    let z0 = coord.z * CS_I;
    let y1 = y0 + CS_I - 1;
    let local_overrides: Vec<(IVec3, Voxel)> = if overrides.is_empty() {
        Vec::new()
    } else {
        overrides
            .iter()
            .filter(|&(&v, _)| v.x >= x0 && v.x < x0 + CS_I && v.y >= y0 && v.y <= y1 && v.z >= z0 && v.z < z0 + CS_I)
            .map(|(&v, &vox)| (v, vox))
            .collect()
    };
    generate_chunk_local(coord, stamps, &local_overrides)
}

/// Generate one `32 × 32 × 32` micro-voxel chunk using pre-filtered local overrides
/// (safe to run completely off the main thread on `AsyncComputeTaskPool`).
pub fn generate_chunk_local(coord: IVec3, stamps: &WorldStamps, local_overrides: &[(IVec3, Voxel)]) -> Chunk {
    let mut chunk = Chunk::new_empty();
    let f = farm::farm();
    // the ground cover that's been taken out of the game
    let off = catalog::cover_off();
    let on = |bit: u32| off & bit == 0;
    let x0 = coord.x * CS_I;
    let y0 = coord.y * CS_I;
    let z0 = coord.z * CS_I;
    let y1 = y0 + CS_I - 1;
    let wy_min = y0 as f32 * VOX;
    let wy_max = (y1 + 1) as f32 * VOX;

    let has_stamps = stamps.chunks.contains_key(&coord);
    let has_overrides_here = !local_overrides.is_empty();

    let cx_f = (x0 as f32 + CS as f32 * 0.5) * VOX;
    let cz_f = (z0 as f32 + CS as f32 * 0.5) * VOX;
    // wild strawberries creep along the ground, so the grass stays clear of them
    let berries = crate::crops::strawberries_near(Vec2::new(cx_f, cz_f), CS as f32 * VOX);
    let mut coarse_max_h = f32::NEG_INFINITY;
    for (ox, oz) in [(-2.0, -2.0), (2.0, -2.0), (-2.0, 2.0), (2.0, 2.0), (0.0, 0.0)] {
        coarse_max_h = coarse_max_h.max(terrain::height(Vec2::new(cx_f + ox, cz_f + oz)));
    }
    let has_terrain = wy_min <= coarse_max_h + 7.0 || wy_min <= WATER_Y + 0.5;
    if !has_terrain && !has_stamps && !has_overrides_here {
        return chunk;
    }

    let water_top_vy = ((WATER_Y * VOX_PER_M) - 0.5).floor() as i32; // -6

    if has_terrain {
        // Cache (CS + 2) × (CS + 2) terrain heights for fast column heights & central-difference slope
        const GRID: usize = CS + 2;
        let mut heights = [0.0_f32; GRID * GRID];
        let mut max_h = f32::NEG_INFINITY;
        let mut min_h = f32::INFINITY;
        for gz in 0..GRID {
            let wz = ((z0 + gz as i32 - 1) as f32 + 0.5) * VOX;
            for gx in 0..GRID {
                let wx = ((x0 + gx as i32 - 1) as f32 + 0.5) * VOX;
                let h = terrain::height(Vec2::new(wx, wz));
                heights[gz * GRID + gx] = h;
                max_h = max_h.max(h);
                min_h = min_h.min(h);
            }
        }
        if wy_min > max_h + 2.0 && wy_min > WATER_Y + 0.5 && !has_stamps && !has_overrides_here {
            return chunk;
        }

        if wy_max < min_h - 1.5 && !has_stamps && !has_overrides_here {
            // Fast path: deep solid bedrock chunk
            for ly in 0..CS {
                let vy = y0 + ly as i32;
                for lz in 0..CS {
                    let vz = z0 + lz as i32;
                    for lx in 0..CS {
                        let vx = x0 + lx as i32;
                        let n = hash3(IVec3::new(vx, vy, vz), 201);
                        let vox = Voxel::from_srgb_f32(Mat::Stone, 0.35 + 0.08 * n, 0.33 + 0.07 * n, 0.31 + 0.07 * n);
                        chunk.set(lx, ly, lz, vox);
                    }
                }
            }
            return chunk;
        }

        // Pre-filter trees, tracks, and yard paths ONCE per 4 m × 4 m chunk (instead of scanning ~800 trees × 1024 columns!)
        let chunk_center = Vec2::new(cx_f, cz_f);
        let chunk_half_diag = (CS as f32 * VOX) * 0.72;
        let near_trees: Vec<farm::Tree> = f
            .trees
            .iter()
            .filter(|t| {
                let reach = chunk_half_diag + t.crown + 1.6;
                t.at.distance_squared(chunk_center) <= reach * reach
            })
            .copied()
            .collect();
        let near_track = track_dist(chunk_center, &f.tracks) <= chunk_half_diag + 2.2;
        let near_path = cx_f >= -11.5 && cx_f <= 6.0 && cz_f >= -18.5 && cz_f <= 3.5;

        for lz in 0..CS {
            let vz = z0 + lz as i32;
            let wz = (vz as f32 + 0.5) * VOX;
            for lx in 0..CS {
                let vx = x0 + lx as i32;
                let wx = (vx as f32 + 0.5) * VOX;
                let p = Vec2::new(wx, wz);

                let gx = lx + 1;
                let gz = lz + 1;
                let h = heights[gz * GRID + gx];
                let rdist = river_dist(p);
                let top_vy = (h * VOX_PER_M).floor() as i32;
                let in_river_zone = rdist < RIVER_HALF + 2.0;
                let col_top_vy = (top_vy + 4).max(if in_river_zone { water_top_vy + 1 } else { top_vy + 4 });
                if col_top_vy < y0 {
                    continue;
                }

                let needs_surface = y1 >= top_vy;
                // clover / seeding grass / bare-earth patches and the mown yard, once per column
                let (clover, straw, bare) = if needs_surface { turf_patches(p) } else { (0.0, 0.0, 0.0) };
                let mown = if needs_surface { yard_mown(p) } else { 0.0 };
                let slope = {
                    let dx = (heights[gz * GRID + (gx + 1)] - heights[gz * GRID + (gx - 1)]) / (2.0 * VOX);
                    let dz = (heights[(gz + 1) * GRID + gx] - heights[(gz - 1) * GRID + gx]) / (2.0 * VOX);
                    (dx * dx + dz * dz).sqrt()
                };
                // the face or the brink of a crag: rock right through
                let craggy = slope > 1.35 && rdist > RIVER_HALF + 2.4;
                let (heather, bracken) = if needs_surface { hill_cover(p, h) } else { (0.0, 0.0) };
                let (worn, tree_bare, tree_shade, mc, dab_mul) = if needs_surface {
                    let track_w = if near_track { track_wear(p, &f.tracks) } else { 0.0 };
                    let path_w = if near_path { path_wear(p) } else { 0.0 };
                    let worn = track_w.max(path_w * 0.85);
                    let (tb, ts) = if near_trees.is_empty() { (0.0, 0.0) } else { tree_bare_and_shade(p, &near_trees) };
                    let mc = hill_colour(meadow_colour_with(p, clover, straw, mown), p, heather, bracken);
                    let dab = hash2(IVec2::new(vx, vz), 70);
                    (worn, tb, ts, mc, 0.98 + 0.04 * dab)
                } else if y1 >= top_vy - 2 {
                    let (tb, _) = if near_trees.is_empty() { (0.0, 0.0) } else { tree_bare_and_shade(p, &near_trees) };
                    (0.0, tb, 0.0, Vec3::ZERO, 1.0)
                } else {
                    (0.0, 0.0, 0.0, Vec3::ZERO, 1.0)
                };
                let grain = (0.5 + 0.75 * vnoise(p / 0.8, 204)).clamp(0.0, 1.0);
                let house_clear = !house::under_house(p);
                let fd = if needs_surface { forest::depth(p) } else { 0.0 };
                let by_sword = fd > 0.0 && p.distance_squared(forest::SWORD_AT) < 1.4 * 1.4;

                let ly_end = ((col_top_vy - y0).min(CS_I - 1)) as usize;
                for ly in 0..=ly_end {
                    let vy = y0 + ly as i32;
                    let v = IVec3::new(vx, vy, vz);
                    // mostly a smooth patch, with only a breath of per-voxel grain, so earth,
                    // sand and stone read as calm masses rather than confetti
                    let n = (grain * 0.85 + 0.15 * hash3(v, 202)).clamp(0.0, 1.0);

                    let vox = if craggy && vy <= top_vy && vy > top_vy - 48 {
                        Voxel::from_linear(Mat::Stone, rock_colour(vox_center(v)))
                    } else if vy <= top_vy - 6 {
                        Voxel::from_srgb_f32(Mat::Stone, 0.35 + 0.08 * n, 0.33 + 0.07 * n, 0.31 + 0.07 * n)
                    } else if vy <= top_vy - 3 {
                        if rdist < RIVER_HALF + 3.5 {
                            Voxel::from_srgb_f32(Mat::Clay, 0.37 + 0.07 * n, 0.34 + 0.06 * n, 0.26 + 0.05 * n)
                        } else {
                            Voxel::from_srgb_f32(Mat::Soil, 0.29 + 0.06 * n, 0.21 + 0.05 * n, 0.13 + 0.03 * n)
                        }
                    } else if vy < top_vy {
                        if rdist < RIVER_HALF + 1.0 {
                            if n < 0.55 {
                                Voxel::from_srgb_f32(Mat::Sand, 0.48 + 0.08 * n, 0.42 + 0.07 * n, 0.30 + 0.06 * n)
                            } else {
                                Voxel::from_srgb_f32(Mat::Clay, 0.35 + 0.06 * n, 0.32 + 0.05 * n, 0.24 + 0.04 * n)
                            }
                        } else if tree_bare > 0.45 {
                            Voxel::from_srgb_f32(Mat::ForestHumus, 0.20 + 0.05 * n, 0.15 + 0.04 * n, 0.09 + 0.03 * n)
                        } else {
                            Voxel::from_srgb_f32(Mat::Soil, 0.32 + 0.07 * n, 0.23 + 0.05 * n, 0.14 + 0.04 * n)
                        }
                    } else if vy == top_vy {
                        if h < WATER_Y + 0.15 {
                            let peb = hash2(IVec2::new(vx, vz), 203);
                            if peb > 0.85 {
                                Voxel::from_srgb_f32(Mat::Stone, 0.42 + 0.09 * n, 0.40 + 0.08 * n, 0.36 + 0.08 * n)
                            } else if peb > 0.42 {
                                Voxel::from_srgb_f32(Mat::Sand, 0.47 + 0.09 * n, 0.41 + 0.08 * n, 0.29 + 0.06 * n)
                            } else {
                                Voxel::from_srgb_f32(Mat::Clay, 0.31 + 0.06 * n, 0.28 + 0.05 * n, 0.20 + 0.04 * n)
                            }
                        } else if worn > 0.34 {
                            if n > 0.72 {
                                Voxel::from_srgb_f32(Mat::Sand, 0.49 + 0.08 * n, 0.42 + 0.07 * n, 0.30 + 0.05 * n)
                            } else {
                                Voxel::from_srgb_f32(Mat::Soil, 0.41 + 0.08 * n, 0.33 + 0.06 * n, 0.23 + 0.05 * n)
                            }
                        } else if tree_bare > 0.45 {
                            Voxel::from_srgb_f32(Mat::ForestHumus, 0.19 + 0.06 * n, 0.16 + 0.05 * n, 0.09 + 0.03 * n)
                        } else if slope > 1.2 {
                            Voxel::from_linear(Mat::Stone, rock_colour(vox_center(v)))
                        } else if fd > 0.25 && on(catalog::LITTER) && hash2(IVec2::new(vx, vz), 920) < fd * 0.6 {
                            // fallen leaves: umber, rust and old gold, dark and damp
                            let leaf = hash2(IVec2::new(vx, vz), 921);
                            let (r, g, b) = if leaf < 0.55 {
                                (0.22, 0.15, 0.08)
                            } else if leaf < 0.8 {
                                (0.38, 0.19, 0.07)
                            } else if leaf < 0.93 {
                                (0.42, 0.32, 0.10)
                            } else {
                                (0.14, 0.22, 0.08)
                            };
                            let k = 0.85 + 0.3 * n;
                            Voxel::from_srgb_f32(Mat::ForestHumus, r * k, g * k, b * k)
                        } else if bare > 0.55 && fd < 0.3 && house_clear {
                            // a small scuff of bare earth in the grass
                            Voxel::from_srgb_f32(Mat::Soil, 0.36 + 0.07 * n, 0.27 + 0.05 * n, 0.17 + 0.04 * n)
                        } else {
                            let earth = srgb(0.36, 0.27, 0.17);
                            Voxel::from_linear(Mat::GrassTurf, (mc * 0.96 * dab_mul).lerp(earth, bare * 0.55))
                        }
                    } else if vy > top_vy && vy <= water_top_vy && in_river_zone {
                        let depth = (WATER_Y - h).max(0.0);
                        let ripple = vnoise(p * 1.8, 205) * 0.03;
                        let shallow = Vec3::new(0.14, 0.60, 0.62);
                        let deep = Vec3::new(0.08, 0.34, 0.58);
                        let wc = shallow.lerp(deep, smoothstep(0.1, 0.85, depth)) + Vec3::splat(ripple);
                        Voxel::from_srgb_f32(Mat::Water, wc.x, wc.y, wc.z)
                    } else if vy == water_top_vy + 1 && in_river_zone && h < WATER_Y - 0.08 {
                        // Floating emerald water-lily pads & pink/white lotus blossoms on calm river edges
                        let edge_band = smoothstep(RIVER_HALF - 4.0, RIVER_HALF - 0.6, rdist);
                        let lily_patch = smoothstep(0.32, 0.66, fbm(p / 5.5 + Vec2::new(7.1, -14.3), 2, 540));
                        let pad_roll = hash2(IVec2::new(vx, vz), 541);
                        if edge_band * lily_patch > 0.14 && pad_roll < edge_band * lily_patch * 0.42 {
                            let lotus_roll = hash2(IVec2::new(vx, vz), 542);
                            if lotus_roll < 0.18 && on(catalog::LOTUS) {
                                if lotus_roll < 0.11 {
                                    Voxel::from_srgb_f32(Mat::Wildflower, 1.00, 0.56, 0.76) // pink lotus
                                } else {
                                    Voxel::from_srgb_f32(Mat::Wildflower, 1.00, 0.96, 0.88) // ivory waterlily
                                }
                            } else if !on(catalog::LILY) {
                                continue;
                            } else {
                                let g = 0.42 + 0.14 * hash2(IVec2::new(vx, vz), 543);
                                Voxel::from_srgb_f32(Mat::GrassBlade, 0.14, g, 0.18)
                            }
                        } else {
                            continue;
                        }
                    } else if fd > 0.3 && vy > top_vy && vy <= top_vy + 4 && worn <= 0.26 && slope <= 1.2 && !by_sword {
                        // the woods' undergrowth: fern clumps, moss, toadstools, a few pale woodland flowers
                        let dy = vy - top_vy;
                        let fern_patch = smoothstep(0.05, 0.5, fbm(p / 3.5 + Vec2::new(31.0, -8.0), 2, 930));
                        let roll = hash2(IVec2::new(vx, vz), 931);
                        let tall = hash2(IVec2::new(vx, vz), 932);
                        if roll < fern_patch * 0.34 * fd && on(catalog::FERN) {
                            // fronds: two or three voxels, arching darker at the tips
                            let top = if tall > 0.6 { 3 } else { 2 };
                            if dy <= top {
                                let g = 0.30 + 0.16 * tall;
                                let tip = if dy == top { 0.78 } else { 1.0 };
                                Voxel::from_srgb_f32(Mat::GrassBlade, 0.10 * tip, g * tip, 0.10 * tip)
                            } else {
                                continue;
                            }
                        } else if dy == 1 && roll >= fern_patch * 0.34 * fd && roll < fern_patch * 0.34 * fd + 0.05 * fd && on(catalog::MOSS) {
                            // low moss and sorrel
                            Voxel::from_srgb_f32(Mat::GrassBlade, 0.16, 0.34 + 0.1 * tall, 0.10)
                        } else if dy == 1 && roll > 0.9965 && on(if tall < 0.5 { catalog::TOADSTOOL } else { catalog::MUSHROOM }) {
                            if tall < 0.5 {
                                Voxel::from_srgb_f32(Mat::Wildflower, 0.86, 0.14, 0.12) // scarlet toadstool
                            } else {
                                Voxel::from_srgb_f32(Mat::Wildflower, 0.90, 0.82, 0.66) // pale mushroom
                            }
                        } else if dy <= 2 && roll > 0.992 && roll <= 0.9965 && fern_patch < 0.4 && on(if tall < 0.6 { catalog::ANEMONE } else { catalog::WOOD_BLUEBELL }) {
                            // wood anemones and bluebells: a stem, then a pale or blue bloom
                            if dy == 1 {
                                Voxel::from_srgb_f32(Mat::GrassBlade, 0.14, 0.40, 0.14)
                            } else if tall < 0.6 {
                                Voxel::from_srgb_f32(Mat::Wildflower, 0.92, 0.94, 1.00)
                            } else {
                                Voxel::from_srgb_f32(Mat::Wildflower, 0.30, 0.36, 0.92)
                            }
                        } else {
                            continue;
                        }
                    } else if vy == top_vy + 1 && tree_bare > 0.45 && h >= WATER_Y + 0.25 && house_clear {
                        // Woodland red-capped toadstools & golden chanterelles under tree shade
                        let m_roll = hash2(IVec2::new(vx, vz), 550);
                        if m_roll < 0.012 && on(if m_roll < 0.008 { catalog::TOADSTOOL } else { catalog::MUSHROOM }) {
                            if m_roll < 0.008 {
                                Voxel::from_srgb_f32(Mat::Wildflower, 0.94, 0.16, 0.18) // scarlet toadstool
                            } else {
                                Voxel::from_srgb_f32(Mat::Wildflower, 0.98, 0.74, 0.18) // golden mushroom
                            }
                        } else {
                            continue;
                        }
                    } else if (vy >= top_vy + 1 && vy <= top_vy + 4)
                        && h >= WATER_Y + 0.08
                        && house_clear
                        && !items::under_table(p)
                        && !berries.iter().any(|b| b.distance(p) < 0.62)
                        && !crate::deposit::under_box(p)
                        && worn <= 0.26
                        && tree_bare <= 0.45
                        && slope <= 1.1
                        && fd <= 0.3
                    {
                        // Sweeping Monet wildflower meadows, tall floral spires, and riverbank cattails!
                        let bank = smoothstep(RIVER_HALF + 3.6, RIVER_HALF + 0.6, rdist);
                        let patch = smoothstep(0.14, 0.54, fbm(p / 5.2 + Vec2::new(17.3, -9.1), 2, 71));
                        let sub_clump = smoothstep(0.10, 0.62, vnoise(p * 2.4, 73));
                        // long meadow grass outside the fence, a short lawn inside it
                        let wild = 1.0 - mown;
                        let shade_mul = (1.0 - 0.42 * tree_shade).max(0.15);
                        let wear_mul = (1.0 - 0.85 * worn).max(0.0);

                        let cluster = (patch * (0.40 + 0.60 * sub_clump) * wild).max(bank * (0.45 + 0.55 * sub_clump));
                        let long_grass = 0.30 + 0.50 * cluster + 0.20 * clover;
                        let lawn = 0.10 + 0.25 * clover;
                        let tuft_chance = ((long_grass * wild + lawn * mown).max(0.72 * heather).max(0.62 * bracken)) * shade_mul * wear_mul * (1.0 - bare);
                        let g_roll = hash2(IVec2::new(vx, vz), 501);
                        let f_roll = hash2(IVec2::new(vx, vz), 502);
                        let h_roll = hash2(IVec2::new(vx, vz), 505);
                        let t_roll = hash2(IVec2::new(vx, vz), 509);
                        let a_roll = hash2(IVec2::new(vx, vz), 510);

                        // Flowers grow only in drifts (about a fifth of the meadow, dense inside),
                        // leaving the rest calm green; none on the mown lawn
                        let drift = smoothstep(0.28, 0.48, fbm(p / 9.0 + Vec2::new(-13.0, 22.0), 2, 74));
                        let flower_chance = drift * 0.6 * wild * (1.0 - heather.max(bracken)) * (1.0 - bank * 0.55) * (1.0 - bare) * shade_mul * wear_mul;
                        // 8 vivid Monet wildflower colours, coherent per bouquet drift with occasional accents
                        let flower_kind = if f_roll < flower_chance {
                            let bed = p / 6.5 + Vec2::new(vnoise(p / 2.6, 511), vnoise(p / 2.6, 512)) * 0.45;
                            let kind = if hash2(IVec2::new(vx, vz), 506) < 0.95 {
                                hash2(bed.floor().as_ivec2(), 504)
                            } else {
                                hash2(IVec2::new(vx, vz), 507)
                            };
                            [0.15, 0.29, 0.42, 0.55, 0.68, 0.79, 0.90].iter().filter(|&&t| kind >= t).count()
                        } else {
                            0
                        };
                        let is_flower = f_roll < flower_chance && on(1 << flower_kind);
                        // Tuft height: 1 voxel on the lawn and in clover, up to 3 in seeding grass
                        let tuft_top = if heather.max(bracken) > 0.35 {
                            1 + (t_roll < 0.55) as i32 + (t_roll < 0.22 * bracken) as i32
                        } else if mown > 0.5 || clover > 0.5 {
                            1
                        } else {
                            1 + (t_roll < 0.40 + 0.35 * straw) as i32 + (t_roll < 0.04 + 0.16 * straw) as i32
                        };
                        // Tall 2-voxel and 3-voxel flowers so blooms rise above the turf
                        let flower_top = if h_roll > 0.86 { 3 } else if h_roll > 0.46 { 2 } else { 1 };
                        let is_cattail = bank > 0.42 && g_roll < bank * sub_clump * 0.42 * shade_mul && on(catalog::CATTAIL);
                        let cattail_head = is_cattail && h_roll > 0.68;

                        let dy = vy - top_vy;
                        if is_cattail && dy <= 4 {
                            if dy <= 2 || (dy == 3 && !cattail_head) {
                                let tip_col = (mc * 1.06).lerp(srgb(0.46, 0.72, 0.22), 0.34);
                                Voxel::from_linear(Mat::GrassBlade, tip_col)
                            } else if cattail_head && (dy == 3 || dy == 4) {
                                // Velvety warm-brown cattail seed head
                                Voxel::from_srgb_f32(Mat::Wildflower, 0.42, 0.22, 0.10)
                            } else {
                                continue;
                            }
                        } else if is_flower && dy <= flower_top {
                            if dy < flower_top {
                                // Fresh emerald flower stem
                                Voxel::from_srgb_f32(Mat::GrassBlade, 0.18, 0.54, 0.16)
                            } else {
                                let v_jit = 0.93 + 0.14 * hash2(IVec2::new(vx, vz), 508);
                                let (fr, fg, fb) = [
                                    (0.98, 0.18, 0.20), // scarlet poppy
                                    (1.00, 0.84, 0.10), // sunlit buttercup gold
                                    (0.98, 0.32, 0.62), // wild rose magenta
                                    (0.58, 0.34, 0.96), // royal lavender
                                    (0.22, 0.54, 0.98), // cornflower blue
                                    (1.00, 0.52, 0.10), // tangerine marigold
                                    (0.99, 0.96, 0.88), // bright daisy cream
                                    (0.99, 0.50, 0.44), // warm coral-peach
                                ][flower_kind];
                                Voxel::from_srgb_f32(
                                    Mat::Wildflower,
                                    (fr * v_jit).min(1.0),
                                    (fg * v_jit).min(1.0),
                                    (fb * v_jit).min(1.0),
                                )
                            }
                        } else if dy == 1 && bare > 0.55 && a_roll < 0.02 && on(catalog::PEBBLE) {
                            // a pebble on the bare earth
                            Voxel::from_srgb_f32(Mat::Stone, 0.50 + 0.10 * n, 0.47 + 0.09 * n, 0.42 + 0.08 * n)
                        } else if dy == 1 && mown > 0.5 && a_roll < 0.006 && on(catalog::DAISY) {
                            // a daisy in the lawn
                            Voxel::from_srgb_f32(Mat::Wildflower, 0.99, 0.97, 0.90)
                        } else if dy == 1 && clover > 0.5 && a_roll < 0.012 * clover * wild && on(catalog::CLOVER) {
                            // white clover heads, a few with a pink blush
                            if t_roll < 0.25 {
                                Voxel::from_srgb_f32(Mat::Wildflower, 0.96, 0.78, 0.84)
                            } else {
                                Voxel::from_srgb_f32(Mat::Wildflower, 0.95, 0.96, 0.90)
                            }
                        } else if dy >= 1 && dy <= tuft_top && g_roll < tuft_chance && on(if heather > 0.35 { catalog::HEATHER } else if bracken > 0.35 { catalog::BRACKEN } else { catalog::GRASS }) {
                            let tint = 1.02 + 0.06 * hash2(IVec2::new(vx, vz), 503);
                            let mut tip_col = (mc * tint).lerp(srgb(0.56, 0.80, 0.20), 0.18 + 0.16 * bank);
                            if heather > 0.35 {
                                // sprigs in flower over dark woody stems
                                tip_col = if dy == tuft_top { srgb(0.72, 0.34, 0.64).lerp(srgb(0.56, 0.30, 0.64), h_roll) } else { srgb(0.30, 0.30, 0.16) };
                            } else if bracken > 0.35 {
                                // fronds going over from green to bronze
                                tip_col = srgb(0.42, 0.52, 0.16).lerp(srgb(0.60, 0.46, 0.20), h_roll);
                            } else if clover > 0.3 {
                                // low, dark, blue-green clover leaves
                                tip_col = (mc * 0.92).lerp(srgb(0.09, 0.40, 0.25), 0.45 * clover);
                            }
                            if heather.max(bracken) > 0.35 {
                                // as they are
                            } else if dy == 3 || (dy == 2 && tuft_top == 2 && straw > 0.65) {
                                // ripe seed heads on the tall grass
                                tip_col = tip_col.lerp(srgb(0.74, 0.70, 0.40), 0.20 + 0.30 * straw);
                            } else if dy == 2 {
                                tip_col = tip_col.lerp(srgb(0.62, 0.74, 0.26), 0.15 + 0.25 * straw);
                            }
                            Voxel::from_linear(Mat::GrassBlade, tip_col)
                        } else if dy == 2 && bank > 0.30 && bank <= 0.42 && on(catalog::GRASS) && g_roll < bank * sub_clump * 0.42 * shade_mul {
                            let tip_col = (mc * 1.08).lerp(srgb(0.66, 0.78, 0.24), 0.28);
                            Voxel::from_linear(Mat::GrassBlade, tip_col)
                        } else {
                            continue;
                        }
                    } else {
                        continue;
                    };

                    chunk.set(lx, ly, lz, vox);
                }
            }
        }
    }

    // Apply pre-rasterized static scene stamps (including Voxel::AIR interior carves!)
    if let Some(entries) = stamps.chunks.get(&coord) {
        for &(idx, vox) in entries {
            let i = idx as usize;
            let lx = i % CS;
            let lz = (i / CS) % CS;
            let ly = i / (CS * CS);
            chunk.set(lx, ly, lz, vox);
        }
    }

    // Apply live player / cellular-sim overrides
    if has_overrides_here {
        for &(v, vox) in local_overrides {
            chunk.set((v.x - x0) as usize, (v.y - y0) as usize, (v.z - z0) as usize, vox);
        }
    }

    chunk
}

// ---------------------------------------------------------------------------
// Stepped Macro-Voxel Distant Horizon Mesh (hills, river & macro-voxel trees)
// ---------------------------------------------------------------------------

/// Output meshes for one `64 m × 64 m` distant horizon chunk:
/// - `solid`: flat-shaded stepped macro-voxel terrain + macro-voxel trees/boulders (`mats.solid`).
/// - `water`: translucent river surface quads at `WATER_Y` (`mats.water`), matching the live river.
#[derive(Default)]
pub struct DistantChunkMeshes {
    pub solid: Option<Mesh>,
    pub solid_aabb: Option<bevy::camera::primitives::Aabb>,
    pub water: Option<Mesh>,
    pub water_aabb: Option<bevy::camera::primitives::Aabb>,
}

/// Crisp, flat-shaded stepped macro-voxel distant terrain + translucent river surface +
/// macro-voxel tree silhouettes. Purely a static function of `(c, step)` — the live
/// micro-voxel ring cutout is handled on the GPU via `far_cutout.wesl`, so `FarHorizon`
/// chunks never rebuild as the player walks around the valley.
pub fn distant_voxel_mesh(c: IVec2, step: f32) -> DistantChunkMeshes {
    let origin = c.as_vec2() * FAR_CHUNK;
    let n = (FAR_CHUNK / step).round().max(2.0) as i32;
    let f = farm::farm();
    let q_step = if step <= 1.25 {
        0.25_f32
    } else if step <= 2.5 {
        0.50_f32
    } else {
        0.75_f32
    };

    // Pre-sample raw terrain heights ONCE per cell on (n + 4) × (n + 4) (5× fewer terrain::height calls than terrain::ground!)
    let h_stride = (n + 4) as usize;
    let mut raw_hs: Vec<f32> = Vec::with_capacity(h_stride * h_stride);
    for gj in -2..=(n + 1) {
        let pz = origin.y + (gj as f32 + 0.5) * step;
        for gi in -2..=(n + 1) {
            let px = origin.x + (gi as f32 + 0.5) * step;
            raw_hs.push(terrain::height(Vec2::new(px, pz)));
        }
    }
    let raw_h_at = |gi: i32, gj: i32| -> f32 { raw_hs[(gj + 2) as usize * h_stride + (gi + 2) as usize] };

    // Pre-check whether any dirt track or yard path comes near this 64 m chunk
    let far_center = origin + Vec2::splat(FAR_CHUNK * 0.5);
    let far_near_track = track_dist(far_center, &f.tracks) <= FAR_CHUNK * 0.75 + 4.0;
    let far_near_path = far_center.x >= -46.0 && far_center.x <= 40.0 && far_center.y >= -52.0 && far_center.y <= 36.0;

    // Sample a (n + 2) x (n + 2) grid (indices -1..=n) so neighbor step heights are exact across chunk borders.
    let stride = (n + 2) as usize;
    #[derive(Clone, Copy)]
    struct Cell {
        h: f32,
        raw_h: f32,
        is_water: bool,
        col: Vec3,
    }
    let mut grid: Vec<Cell> = Vec::with_capacity(stride * stride);
    // Subtle 8 cm tuck on inner 1 m distant tiles so the live-ring overlap seam never z-fights
    let seam_tuck = if step <= 1.25 { 0.08 } else { 0.0 };

    for gj in -1..=n {
        for gi in -1..=n {
            let p = origin + Vec2::new(gi as f32 + 0.5, gj as f32 + 0.5) * step;
            let raw_h = raw_h_at(gi, gj);
            let rd = river_dist(p);
            let is_water = raw_h < WATER_Y - 0.02 && rd < RIVER_HALF + 2.5;
            let h = (raw_h / q_step).round() * q_step - seam_tuck;

            let cell_id = IVec2::new((p.x / step).floor() as i32, (p.y / step).floor() as i32);
            let cell_jit = hash2(cell_id, 70);

            let col = if is_water {
                // Dark mossy pebble/sand riverbed seen through translucent mats.water
                let depth = (WATER_Y - raw_h).max(0.0);
                let shallow_bed = srgb(0.32, 0.28, 0.20);
                let deep_bed = srgb(0.14, 0.18, 0.15);
                shallow_bed.lerp(deep_bed, smoothstep(0.05, 0.9, depth)) * (0.92 + 0.16 * cell_jit)
            } else {
                let (heather, bracken) = hill_cover(p, raw_h);
                let mut mc = hill_colour(meadow_colour(p), p, heather, bracken);
                // Painterly wildflower colour washes across distant sunlit hills & meadows
                let bloom_field = smoothstep(0.14, 0.56, fbm(p / 26.0 + Vec2::new(11.0, -19.0), 2, 77));
                if bloom_field > 0.01 {
                    let hue = vnoise(p / 34.0 + Vec2::new(-7.0, 13.0), 79) * 0.5 + 0.5;
                    let (wash, near) = if hue < 0.25 {
                        (srgb(0.92, 0.78, 0.16), 1 << 1) // golden buttercup drift
                    } else if hue < 0.50 {
                        (srgb(0.68, 0.46, 0.90), 1 << 3) // lavender hillside wash
                    } else if hue < 0.75 {
                        (srgb(0.92, 0.34, 0.44), 1 << 0) // wild poppy & rose drift
                    } else {
                        (srgb(0.36, 0.60, 0.94), 1 << 4) // cornflower blue drift
                    };
                    if catalog::cover_off() & near == 0 {
                        mc = mc.lerp(wash, bloom_field * 0.32 * (1.0 - heather.max(bracken)));
                    }
                }
                // Crisp per-cell meadow tuft & wildflower accents on mid-distance 1 m / 2 m steps
                if step <= 2.1 {
                    let speck = hash2(cell_id, 73);
                    // the same flower drifts as the live meadow, none on the mown yard
                    let drift = smoothstep(0.28, 0.48, fbm(p / 9.0 + Vec2::new(-13.0, 22.0), 2, 74)) * (1.0 - yard_mown(p)) * (1.0 - heather.max(bracken));
                    if speck > 1.0 - 0.3 * drift && rd > RIVER_HALF + 1.5 {
                        let fh = hash2(cell_id, 83);
                        // (and the flower of the live meadow it stands for)
                        let (flower, near) = if fh < 0.25 {
                            (srgb(0.94, 0.80, 0.18), 1 << 1)
                        } else if fh < 0.50 {
                            (srgb(0.92, 0.34, 0.42), 1 << 0)
                        } else if fh < 0.75 {
                            (srgb(0.36, 0.58, 0.94), 1 << 4)
                        } else {
                            (srgb(0.72, 0.48, 0.92), 1 << 3)
                        };
                        if catalog::cover_off() & near == 0 {
                            mc = mc.lerp(flower, if step <= 1.25 { 0.48 } else { 0.30 });
                        }
                    }
                }
                // Warm sandy/stony riverbank edge
                if rd < RIVER_HALF + 1.8 && raw_h < WATER_Y + 0.55 {
                    let bank = smoothstep(RIVER_HALF + 1.8, RIVER_HALF - 0.2, rd);
                    mc = mc.lerp(srgb(0.42, 0.36, 0.26), bank * 0.62);
                }
                // Dirt tracks & farm lanes continuing smoothly past the live ring
                let tw = if far_near_track { track_wear(p, &f.tracks) } else { 0.0 };
                let pw = if far_near_path { path_wear(p) * 0.82 } else { 0.0 };
                let worn = tw.max(pw);
                if worn > 0.05 {
                    let dirt = srgb(0.42, 0.32, 0.21);
                    mc = mc.lerp(dirt, (worn * 0.88).clamp(0.0, 1.0));
                }
                let dhx = (raw_h_at(gi + 1, gj) - raw_h_at(gi - 1, gj)) / (2.0 * step);
                let dhz = (raw_h_at(gi, gj + 1) - raw_h_at(gi, gj - 1)) / (2.0 * step);
                let slope = (dhx * dhx + dhz * dhz).sqrt();
                // (a coarse cell averages a cliff with the ledges above and below it)
                let rockiness = smoothstep(1.0, 1.35, slope);
                if rockiness > 0.01 {
                    mc = mc.lerp(rock_colour(Vec3::new(p.x, raw_h, p.y)), rockiness * 0.9);
                }
                mc * (0.93 + 0.14 * cell_jit)
            };

            grid.push(Cell { h, raw_h, is_water, col });
        }
    }

    let cell_at = |gi: i32, gj: i32| -> Cell { grid[(gj + 1) as usize * stride + (gi + 1) as usize] };

    let mut pos: Vec<[f32; 3]> = Vec::with_capacity((n * n * 6) as usize + 512);
    let mut nrm: Vec<[f32; 3]> = Vec::with_capacity(pos.capacity());
    let mut col: Vec<[f32; 4]> = Vec::with_capacity(pos.capacity());
    let mut idx: Vec<u32> = Vec::with_capacity((n * n * 9) as usize + 1024);

    let mut w_pos: Vec<[f32; 3]> = Vec::new();
    let mut w_nrm: Vec<[f32; 3]> = Vec::new();
    let mut w_col: Vec<[f32; 4]> = Vec::new();
    let mut w_idx: Vec<u32> = Vec::new();

    let push_quad = |pos: &mut Vec<[f32; 3]>,
                     nrm: &mut Vec<[f32; 3]>,
                     col: &mut Vec<[f32; 4]>,
                     idx: &mut Vec<u32>,
                     verts: [[f32; 3]; 4],
                     normal: [f32; 3],
                     c_rgba: [f32; 4]| {
        let base = pos.len() as u32;
        pos.extend_from_slice(&verts);
        nrm.extend_from_slice(&[normal; 4]);
        col.extend_from_slice(&[c_rgba; 4]);
        idx.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    };

    // 1. Emit flat-shaded stepped macro-voxel ground (greedy-merged top faces & water!) + vertical skirts
    let q_rgb = |c: Vec3| -> [u8; 3] {
        let f = |v: f32| ((v.clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0) as u8) & 0xF0;
        [f(c.x), f(c.y), f(c.z)]
    };
    let mut top_mask: Vec<Option<(i32, [u8; 3], Vec3)>> = vec![None; (n * n) as usize];
    let mut water_mask: Vec<Option<([u8; 3], Vec3)>> = vec![None; (n * n) as usize];

    for j in 0..n {
        for i in 0..n {
            let cur = cell_at(i, j);
            let x0 = origin.x + i as f32 * step;
            let x1 = x0 + step;
            let z0 = origin.y + j as f32 * step;
            let z1 = z0 + step;
            let h_key = (cur.h / q_step).round() as i32;
            top_mask[(j * n + i) as usize] = Some((h_key, q_rgb(cur.col), cur.col));

            // Vertical step skirts on the 4 horizontal faces wherever neighbor is lower
            let neighbors = [
                (i + 1, j, [1.0, 0.0, 0.0], 0.91_f32, 0u8),
                (i - 1, j, [-1.0, 0.0, 0.0], 0.91_f32, 1u8),
                (i, j + 1, [0.0, 0.0, 1.0], 0.87_f32, 2u8),
                (i, j - 1, [0.0, 0.0, -1.0], 0.87_f32, 3u8),
            ];
            for (ni, nj, normal, shade, side) in neighbors {
                let nb = cell_at(ni, nj);
                // the next chunk may be drawn in coarser or finer steps, so along the border
                // the side always runs on some way below it: no sky shows through the join
                let border = !(0..n).contains(&ni) || !(0..n).contains(&nj);
                let y_bot = if border {
                    cur.h.min(nb.h) - 1.5 * step.max(2.0)
                } else if cur.h > nb.h + 0.01 {
                    nb.h
                } else {
                    continue;
                };
                let drop = (cur.h - nb.h).max(0.0);
                let earth_tint = if drop > 0.9 && !cur.is_water {
                    let mid = Vec3::new((x0 + x1) * 0.5, (cur.h + y_bot) * 0.5, (z0 + z1) * 0.5);
                    cur.col.lerp(rock_colour(mid), smoothstep(1.1, 1.6, drop / step))
                } else if drop > 0.45 && !cur.is_water {
                    cur.col.lerp(srgb(0.32, 0.25, 0.17), 0.45)
                } else {
                    cur.col * 0.92
                };
                let sc = (earth_tint * shade).extend(1.0).to_array();
                let verts = match side {
                    0 => [[x1, y_bot, z1], [x1, y_bot, z0], [x1, cur.h, z0], [x1, cur.h, z1]], // +X
                    1 => [[x0, y_bot, z0], [x0, y_bot, z1], [x0, cur.h, z1], [x0, cur.h, z0]], // -X
                    2 => [[x0, y_bot, z1], [x1, y_bot, z1], [x1, cur.h, z1], [x0, cur.h, z1]], // +Z
                    _ => [[x1, y_bot, z0], [x0, y_bot, z0], [x0, cur.h, z0], [x1, cur.h, z0]], // -Z
                };
                push_quad(&mut pos, &mut nrm, &mut col, &mut idx, verts, normal, sc);
            }

            if cur.is_water {
                let depth = (WATER_Y - cur.raw_h).max(0.0);
                let shallow = srgb(0.14, 0.60, 0.62);
                let deep = srgb(0.08, 0.34, 0.58);
                let wc = shallow.lerp(deep, smoothstep(0.1, 0.85, depth));
                water_mask[(j * n + i) as usize] = Some((q_rgb(wc), wc));
            }
        }
    }

    // Greedy-merge flat terrain +Y top quads
    for j0 in 0..n {
        let mut i0 = 0;
        while i0 < n {
            let Some((hk, rgb_k, sample_col)) = top_mask[(j0 * n + i0) as usize] else {
                i0 += 1;
                continue;
            };
            let h = cell_at(i0, j0).h;
            let mut w = 1;
            while i0 + w < n {
                if let Some((hk2, rgb_k2, _)) = top_mask[(j0 * n + i0 + w) as usize] {
                    if hk2 == hk && rgb_k2 == rgb_k {
                        w += 1;
                        continue;
                    }
                }
                break;
            }
            let mut hh = 1;
            'grow_top: while j0 + hh < n {
                for di in 0..w {
                    match top_mask[((j0 + hh) * n + i0 + di) as usize] {
                        Some((hk2, rgb_k2, _)) if hk2 == hk && rgb_k2 == rgb_k => {}
                        _ => break 'grow_top,
                    }
                }
                hh += 1;
            }
            let x0 = origin.x + i0 as f32 * step;
            let x1 = origin.x + (i0 + w) as f32 * step;
            let z0 = origin.y + j0 as f32 * step;
            let z1 = origin.y + (j0 + hh) as f32 * step;
            push_quad(
                &mut pos,
                &mut nrm,
                &mut col,
                &mut idx,
                [[x0, h, z0], [x0, h, z1], [x1, h, z1], [x1, h, z0]],
                [0.0, 1.0, 0.0],
                sample_col.extend(1.0).to_array(),
            );
            for dj in 0..hh {
                for di in 0..w {
                    top_mask[((j0 + dj) * n + i0 + di) as usize] = None;
                }
            }
            i0 += w;
        }
    }

    // Greedy-merge translucent river water +Y quads
    let wy = WATER_Y - 0.02;
    for j0 in 0..n {
        let mut i0 = 0;
        while i0 < n {
            let Some((rgb_k, wc)) = water_mask[(j0 * n + i0) as usize] else {
                i0 += 1;
                continue;
            };
            let mut w = 1;
            while i0 + w < n {
                if let Some((rgb_k2, _)) = water_mask[(j0 * n + i0 + w) as usize] {
                    if rgb_k2 == rgb_k {
                        w += 1;
                        continue;
                    }
                }
                break;
            }
            let mut hh = 1;
            'grow_wat: while j0 + hh < n {
                for di in 0..w {
                    match water_mask[((j0 + hh) * n + i0 + di) as usize] {
                        Some((rgb_k2, _)) if rgb_k2 == rgb_k => {}
                        _ => break 'grow_wat,
                    }
                }
                hh += 1;
            }
            let x0 = origin.x + i0 as f32 * step;
            let x1 = origin.x + (i0 + w) as f32 * step;
            let z0 = origin.y + j0 as f32 * step;
            let z1 = origin.y + (j0 + hh) as f32 * step;
            push_quad(
                &mut w_pos,
                &mut w_nrm,
                &mut w_col,
                &mut w_idx,
                [[x0, wy, z0], [x0, wy, z1], [x1, wy, z1], [x1, wy, z0]],
                [0.0, 1.0, 0.0],
                wc.extend(0.82).to_array(),
            );
            for dj in 0..hh {
                for di in 0..w {
                    water_mask[((j0 + dj) * n + i0 + di) as usize] = None;
                }
            }
            i0 += w;
        }
    }

    // 2. Macro-voxelized distant boulders (distant trees are now rendered separately as
    //    crisp GPU-instanced palette-quantized archetype meshes in `voxel_sim.rs`!)
    let chunk_max = origin + FAR_CHUNK;
    let proxy_cache = distant_proxy_cache();
    for it in &f.items {
        if it.at.x < origin.x || it.at.x >= chunk_max.x || it.at.y < origin.y || it.at.y >= chunk_max.y {
            continue;
        }
        if let Some(proxy) = proxy_cache.get(&it.id) {
            let base_idx = pos.len() as u32;
            pos.extend_from_slice(&proxy.pos);
            nrm.extend_from_slice(&proxy.nrm);
            col.extend_from_slice(&proxy.col);
            idx.extend(proxy.idx.iter().map(|&i| base_idx + i));
        }
    }

    let aabb_of = |pts: &[[f32; 3]]| -> Option<bevy::camera::primitives::Aabb> {
        let first = *pts.first()?;
        let mut lo = Vec3::from_array(first);
        let mut hi = lo;
        for &p in &pts[1..] {
            let v = Vec3::from_array(p);
            lo = lo.min(v);
            hi = hi.max(v);
        }
        Some(bevy::camera::primitives::Aabb::from_min_max(lo, hi))
    };

    let solid_aabb = if idx.is_empty() { None } else { aabb_of(&pos) };
    let solid = if idx.is_empty() {
        None
    } else {
        Some(
            Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::RENDER_WORLD)
                .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, pos)
                .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, nrm)
                .with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, col)
                .with_inserted_indices(Indices::U32(idx)),
        )
    };

    let water_aabb = if w_idx.is_empty() { None } else { aabb_of(&w_pos) };
    let water = if w_idx.is_empty() {
        None
    } else {
        Some(
            Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::RENDER_WORLD)
                .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, w_pos)
                .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, w_nrm)
                .with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, w_col)
                .with_inserted_indices(Indices::U32(w_idx)),
        )
    };

    DistantChunkMeshes { solid, solid_aabb, water, water_aabb }
}

/// Pre-baked coarse macro-voxel mesh for one distant tree or boulder.
struct DistantProxy {
    pos: Vec<[f32; 3]>,
    nrm: Vec<[f32; 3]>,
    col: Vec<[f32; 4]>,
    idx: Vec<u32>,
}

/// Build a greedy-merged exposed-face-culled macro-voxel mesh from a sparse `(IVec3 -> linear RGB)` map.
fn build_macro_voxel_proxy(cells: &HashMap<IVec3, (Vec3, bool)>, cell_size: f32) -> DistantProxy {
    if cells.is_empty() {
        return DistantProxy { pos: Vec::new(), nrm: Vec::new(), col: Vec::new(), idx: Vec::new() };
    }
    let mut vmin = IVec3::splat(i32::MAX);
    let mut vmax = IVec3::splat(i32::MIN);
    for &v in cells.keys() {
        vmin = vmin.min(v);
        vmax = vmax.max(v);
    }
    let dims = (vmax - vmin + IVec3::ONE).as_uvec3();
    let (sx, sy, sz) = (dims.x as usize, dims.y as usize, dims.z as usize);
    let mut grid: Vec<Option<Vec3>> = vec![None; sx * sy * sz];
    let gidx = |x: usize, y: usize, z: usize| (y * sz + z) * sx + x;
    for (&v, &(base_col, _)) in cells {
        let l = (v - vmin).as_uvec3();
        grid[gidx(l.x as usize, l.y as usize, l.z as usize)] = Some(base_col);
    }

    let q_key = |c: Vec3| -> [u8; 3] {
        let f = |v: f32| ((v.clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0) as u8) & 0xF0;
        [f(c.x), f(c.y), f(c.z)]
    };

    let mut pos = Vec::with_capacity(cells.len() * 4);
    let mut nrm = Vec::with_capacity(cells.len() * 4);
    let mut col = Vec::with_capacity(cells.len() * 4);
    let mut idx = Vec::with_capacity(cells.len() * 6);

    // 6 axis-aligned directions: (dir_axis, step, normal, shade)
    const DIRS: [(usize, i32, [f32; 3], f32); 6] = [
        (1, 1, [0.0, 1.0, 0.0], 1.08),   // +Y
        (1, -1, [0.0, -1.0, 0.0], 0.62), // -Y
        (0, 1, [1.0, 0.0, 0.0], 0.96),   // +X
        (0, -1, [-1.0, 0.0, 0.0], 0.80), // -X
        (2, 1, [0.0, 0.0, 1.0], 0.88),   // +Z
        (2, -1, [0.0, 0.0, -1.0], 0.92), // -Z
    ];
    let sizes = [sx, sy, sz];

    for (fi, &(axis, step_dir, normal, shade)) in DIRS.iter().enumerate() {
        let (u_ax, v_ax) = match axis {
            0 => (2usize, 1usize), // X normal -> u=Z, v=Y
            1 => (0usize, 2usize), // Y normal -> u=X, v=Z
            _ => (0usize, 1usize), // Z normal -> u=X, v=Y
        };
        let d_len = sizes[axis];
        let u_len = sizes[u_ax];
        let v_len = sizes[v_ax];
        let mut mask: Vec<Option<([u8; 3], u8, Vec3)>> = vec![None; u_len * v_len];

        for d in 0..d_len {
            let mut any = false;
            for v in 0..v_len {
                for u in 0..u_len {
                    let mut p = [0usize; 3];
                    p[axis] = d;
                    p[u_ax] = u;
                    p[v_ax] = v;
                    let Some(base_col) = grid[gidx(p[0], p[1], p[2])] else {
                        mask[v * u_len + u] = None;
                        continue;
                    };
                    let nd = d as i32 + step_dir;
                    if nd >= 0 && (nd as usize) < d_len {
                        let mut np = p;
                        np[axis] = nd as usize;
                        if grid[gidx(np[0], np[1], np[2])].is_some() {
                            mask[v * u_len + u] = None;
                            continue;
                        }
                    }
                    let mut occl = 0u8;
                    if axis != 1 && p[1] + 1 < sy {
                        if grid[gidx(p[0], p[1] + 1, p[2])].is_some() {
                            occl += 1;
                        }
                        if nd >= 0 && (nd as usize) < d_len {
                            let mut np = p;
                            np[axis] = nd as usize;
                            if grid[gidx(np[0], np[1] + 1, np[2])].is_some() {
                                occl += 1;
                            }
                        }
                    }
                    mask[v * u_len + u] = Some((q_key(base_col), occl, base_col));
                    any = true;
                }
            }
            if !any {
                continue;
            }
            for v0 in 0..v_len {
                let mut u0 = 0;
                while u0 < u_len {
                    let Some((rk, occl, sample_col)) = mask[v0 * u_len + u0] else {
                        u0 += 1;
                        continue;
                    };
                    let mut w = 1;
                    while u0 + w < u_len {
                        if let Some((rk2, occl2, _)) = mask[v0 * u_len + u0 + w] {
                            if rk2 == rk && occl2 == occl {
                                w += 1;
                                continue;
                            }
                        }
                        break;
                    }
                    let mut h = 1;
                    'grow: while v0 + h < v_len {
                        for du in 0..w {
                            match mask[(v0 + h) * u_len + u0 + du] {
                                Some((rk2, occl2, _)) if rk2 == rk && occl2 == occl => {}
                                _ => break 'grow,
                            }
                        }
                        h += 1;
                    }
                    let mut lo = [0i32; 3];
                    let mut hi = [0i32; 3];
                    lo[axis] = d as i32;
                    hi[axis] = d as i32 + 1;
                    lo[u_ax] = u0 as i32;
                    hi[u_ax] = (u0 + w) as i32;
                    lo[v_ax] = v0 as i32;
                    hi[v_ax] = (v0 + h) as i32;
                    let mn = (IVec3::from_array(lo) + vmin).as_vec3() * cell_size;
                    let mx = (IVec3::from_array(hi) + vmin).as_vec3() * cell_size;
                    let ao = 1.0 - 0.11 * occl as f32;
                    let c = (sample_col * (shade * ao)).extend(1.0).to_array();
                    let verts = match fi {
                        0 => [[mn.x, mx.y, mn.z], [mn.x, mx.y, mx.z], [mx.x, mx.y, mx.z], [mx.x, mx.y, mn.z]], // +Y
                        1 => [[mn.x, mn.y, mx.z], [mn.x, mn.y, mn.z], [mx.x, mn.y, mn.z], [mx.x, mn.y, mx.z]], // -Y
                        2 => [[mx.x, mn.y, mx.z], [mx.x, mn.y, mn.z], [mx.x, mx.y, mn.z], [mx.x, mx.y, mx.z]], // +X
                        3 => [[mn.x, mn.y, mn.z], [mn.x, mn.y, mx.z], [mn.x, mx.y, mx.z], [mn.x, mx.y, mn.z]], // -X
                        4 => [[mn.x, mn.y, mx.z], [mx.x, mn.y, mx.z], [mx.x, mx.y, mx.z], [mn.x, mx.y, mx.z]], // +Z
                        _ => [[mx.x, mn.y, mn.z], [mn.x, mn.y, mn.z], [mn.x, mx.y, mn.z], [mx.x, mx.y, mn.z]], // -Z
                    };
                    let base = pos.len() as u32;
                    pos.extend_from_slice(&verts);
                    nrm.extend_from_slice(&[normal; 4]);
                    col.extend_from_slice(&[c; 4]);
                    idx.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);

                    for dv in 0..h {
                        for du in 0..w {
                            mask[(v0 + dv) * u_len + u0 + du] = None;
                        }
                    }
                    u0 += w;
                }
            }
        }
    }

    DistantProxy { pos, nrm, col, idx }
}

#[inline]
fn quantize_palette(lin: Vec3, levels: f32) -> Vec3 {
    // Quantize in perceptual gamma-2 space so greedy meshing merges adjacent coplanar
    // faces into large quads while preserving the exact fine voxel silhouette.
    let q = |x: f32| {
        let g = x.max(0.0).sqrt();
        let stepped = (g * levels).round() / levels;
        stepped * stepped
    };
    Vec3::new(q(lin.x), q(lin.y), q(lin.z))
}

/// Build a crisp, palette-quantized greedy-meshed `Mesh` for GPU-instanced distant trees.
/// Using `step = 0.25` (near-distant) or `0.42` (far-distant) keeps silhouettes sharp
/// while greedy meshing collapses flat surfaces into a small shared triangle count.
pub fn build_instanced_tree_mesh(vtree: &crate::trees::VoxelTree, step: f32) -> Option<Mesh> {
    let inv = 1.0 / step;
    let mut bark_acc: HashMap<IVec3, (Vec3, u32)> = HashMap::new();
    let mut leaf_acc: HashMap<IVec3, (Vec3, u32)> = HashMap::new();
    for &(vx, mat, lin) in &vtree.voxels {
        let wp = (vx.as_vec3() + Vec3::splat(0.5)) * VOX;
        let kv = (wp * inv).floor().as_ivec3();
        if matches!(mat, Mat::Bark | Mat::BirchBark) {
            let e = bark_acc.entry(kv).or_insert((Vec3::ZERO, 0));
            e.0 += lin;
            e.1 += 1;
        } else {
            let e = leaf_acc.entry(kv).or_insert((Vec3::ZERO, 0));
            e.0 += lin;
            e.1 += 1;
        }
    }
    let levels = if step <= 0.30 { 16.0 } else { 11.0 };
    let mut cells: HashMap<IVec3, (Vec3, bool)> = HashMap::new();
    for (kv, (sum, cnt)) in bark_acc {
        cells.insert(kv, (quantize_palette(sum / cnt as f32, levels), true));
    }
    let min_leaves = ((step / VOX).powi(2) * 0.20).max(1.0) as u32;
    for (kv, (sum, cnt)) in leaf_acc {
        if !cells.contains_key(&kv) && (cnt >= min_leaves || hash3(kv, 911) < 0.30) {
            cells.insert(kv, (quantize_palette(sum / cnt as f32, levels), false));
        }
    }
    let proxy = build_macro_voxel_proxy(&cells, step);
    if proxy.idx.is_empty() {
        return None;
    }
    Some(
        Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::RENDER_WORLD)
            .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, proxy.pos)
            .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, proxy.nrm)
            .with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, proxy.col)
            .with_inserted_indices(Indices::U32(proxy.idx)),
    )
}

/// Lazily pre-baked macro-voxel proxies for distant boulders in `farm.items`.
fn distant_proxy_cache() -> &'static HashMap<u32, DistantProxy> {
    use std::sync::OnceLock;
    static CACHE: OnceLock<HashMap<u32, DistantProxy>> = OnceLock::new();
    CACHE.get_or_init(|| {
        let f = farm::farm();
        let mut out = HashMap::new();

        for it in &f.items {
            match it.kind {
                Kind::Tree(_) => {}
                Kind::Rock => {
                    let step = 0.35_f32;
                    let r = (0.62 * it.size).max(0.45);
                    let gy = terrain::height(it.at);
                    let center = Vec3::new(it.at.x, gy + r * 0.14, it.at.y);
                    let rx = r * 1.15;
                    let ry = r * 0.75;
                    let rz = r * 1.08;
                    let v0 = ((center - Vec3::new(rx * 1.25, ry * 1.25, rz * 1.25)) / step).floor().as_ivec3();
                    let v1 = ((center + Vec3::new(rx * 1.25, ry * 1.25, rz * 1.25)) / step).ceil().as_ivec3();
                    let rot = Vec2::from_angle(it.turn);
                    let mut cells: HashMap<IVec3, (Vec3, bool)> = HashMap::new();
                    for vy in v0.y..=v1.y {
                        for vz in v0.z..=v1.z {
                            for vx in v0.x..=v1.x {
                                let v = IVec3::new(vx, vy, vz);
                                let w = (v.as_vec3() + 0.5) * step;
                                let rel = w - center;
                                let r_xz = rot.rotate(rel.xz());
                                let q = Vec3::new(r_xz.x / rx, rel.y / ry, r_xz.y / rz);
                                let d = q.length();
                                if d > 1.25 {
                                    continue;
                                }
                                let lump = 0.22 * vnoise3(q * 2.1, it.seed);
                                if d <= 1.0 + lump {
                                    let fine = hash3(v, it.seed + 19);
                                    let c = if q.y > 0.25 && vnoise3(q * 3.0, it.seed + 31) > 0.05 {
                                        srgb(0.28 + 0.09 * fine, 0.44 + 0.10 * fine, 0.16 + 0.05 * fine)
                                    } else {
                                        let tone = 0.40 + 0.14 * vnoise3(q * 3.5, it.seed + 11) + 0.06 * fine;
                                        srgb(tone * 1.04, tone * 0.99, tone * 0.92)
                                    };
                                    cells.insert(v, (c, true));
                                }
                            }
                        }
                    }
                    out.insert(it.id, build_macro_voxel_proxy(&cells, step));
                }
            }
        }
        out
    })
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn lookup_stamp(stamps: &WorldStamps, v: IVec3) -> Option<Voxel> {
        let (c, l) = split_vox(v);
        let idx = local_idx(l.x as usize, l.y as usize, l.z as usize) as u16;
        let entries = stamps.chunks.get(&c)?;
        entries.binary_search_by_key(&idx, |&(k, _)| k).ok().map(|i| entries[i].1)
    }

    #[test]
    fn grass_keeps_clear_of_wild_strawberries() {
        let stamps = WorldStamps::empty();
        let mut looked = 0;
        for at in crate::crops::strawberries_near(Vec2::ZERO, 200.0) {
            let foot = world_to_vox(Vec3::new(at.x, terrain::height(at), at.y));
            for (dx, dz) in (-3..=3).flat_map(|x| (-3..=3).map(move |z| (x, z))) {
                for dy in 0..=5 {
                    let v = foot + IVec3::new(dx, dy, dz);
                    let c = v.div_euclid(IVec3::splat(CS_I));
                    let l = v.rem_euclid(IVec3::splat(CS_I)).to_array().map(|i| i as usize);
                    // (the woods have their own undergrowth)
                    if forest::depth(at) <= 0.2 {
                        looked += 1;
                        let mat = generate_chunk_local(c, &stamps, &[]).get(l[0], l[1], l[2]).mat();
                        assert!(mat != Mat::GrassBlade && mat != Mat::Wildflower, "{mat:?} over the strawberries at {at}");
                    }
                }
            }
        }
        assert!(looked > 0);
    }

    #[test]
    fn build_stamps_demo_and_verify_farmhouse_doorway_and_walls() {
        let stamps = WorldStamps::build(true);
        assert!(!stamps.chunks.is_empty(), "WorldStamps should contain rasterized landmark chunks");

        // South front doorway center: lx = 0.65 -> wx = -7.85, lz = 4.06 -> wz = -12.24, wy = 1.45
        let door_vox = world_to_vox(HOUSE_ORIGIN + Vec3::new(0.65, 1.20, 4.06));
        assert_eq!(
            lookup_stamp(&stamps, door_vox),
            Some(Voxel::AIR),
            "farmhouse South front doorway should be stamped open air"
        );

        // East track doorway center: lx = 6.76, lz = 1.00, wy = 1.45
        let east_door_vox = world_to_vox(HOUSE_ORIGIN + Vec3::new(6.76, 1.20, 1.00));
        assert_eq!(
            lookup_stamp(&stamps, east_door_vox),
            Some(Voxel::AIR),
            "farmhouse East doorway should be stamped open air"
        );

        // Solid South wall segment beside doorway (lx = -2.8, between windows)
        let wall_vox = world_to_vox(HOUSE_ORIGIN + Vec3::new(-2.80, 1.40, 4.06));
        let wall_mat = lookup_stamp(&stamps, wall_vox).expect("wall should be stamped").mat();
        assert!(
            matches!(wall_mat, Mat::Stone | Mat::MossStone),
            "farmhouse exterior wall should be stone, got {wall_mat:?}"
        );

        // Demo tilled plot (x = -8.0, z = -3.5) should have TilledSoil at ground surface
        let plot_p = Vec2::new(-8.0, -3.5);
        let plot_top_vy = (terrain::height(plot_p) * VOX_PER_M).floor() as i32;
        let plot_vox = IVec3::new((plot_p.x * VOX_PER_M).floor() as i32, plot_top_vy, (plot_p.y * VOX_PER_M).floor() as i32);
        let plot_mat = lookup_stamp(&stamps, plot_vox).expect("demo plot should be stamped").mat();
        assert_eq!(plot_mat, Mat::TilledSoil, "demo plot should be tilled soil");

        // Demo irrigation channel around x = -20.0, z_center(-20.0) should hold Water bordered by WetSoil
        let ch_x = -20.0_f32;
        let ch_z = -3.8 + 0.65 * ((ch_x + 21.0) * 0.42).sin();
        let ch_vx = (ch_x * VOX_PER_M).floor() as i32;
        let ch_vz = (ch_z * VOX_PER_M).floor() as i32;
        assert_eq!(
            lookup_stamp(&stamps, IVec3::new(ch_vx, -6, ch_vz)).map(|v| v.mat()),
            Some(Mat::Water),
            "demo irrigation channel should contain water"
        );
        // Column range over the great oak (-5.0, 27.0) should cover underground and crown chunks
        let (oak_col, _) = split_vox(world_to_vox(Vec3::new(-5.0, 0.0, 27.0)));
        let (min_cy, max_cy) = stamps.column_y_range(oak_col.x, oak_col.z);
        assert!(min_cy <= -1 && max_cy >= 3, "oak column range should reach crown: ({min_cy}, {max_cy})");
    }

    #[test]
    fn generate_chunk_produces_solid_terrain_and_river_water() {
        let stamps = WorldStamps::build(true);
        let overrides = HashMap::new();

        // Sample right in the river at z = 0.0
        let rx = terrain::river_x(0.0);
        let river_vox = IVec3::new((rx * VOX_PER_M).floor() as i32, -6, 0);
        let (chunk_coord, local) = split_vox(river_vox);
        let chunk = generate_chunk(chunk_coord, &stamps, &overrides);

        assert!(chunk.non_air > 0, "river chunk should have non-air voxels");
        assert!(chunk.has_water, "river chunk should contain water");
        assert_eq!(
            chunk.get(local.x as usize, local.y as usize, local.z as usize).mat(),
            Mat::Water,
            "river surface voxel should be Mat::Water"
        );

        // Deeper below riverbed in the same chunk must be solid ground
        let bed_vy = ((terrain::height(Vec2::new(rx, 0.0)) - 0.5) * VOX_PER_M).floor() as i32;
        let (bed_chunk_coord, bed_local) = split_vox(IVec3::new(river_vox.x, bed_vy, 0));
        let bed_chunk = if bed_chunk_coord == chunk_coord {
            chunk
        } else {
            generate_chunk(bed_chunk_coord, &stamps, &overrides)
        };
        let bed_mat = bed_chunk.get(bed_local.x as usize, bed_local.y as usize, bed_local.z as usize).mat();
        assert!(bed_mat.is_solid(), "sub-riverbed voxel should be solid, got {bed_mat:?}");
    }

    #[test]
    fn distant_voxel_mesh_builds_static_horizon_with_aabb() {
        let near = distant_voxel_mesh(IVec2::new(1, 0), 1.0);
        let mesh = near.solid.expect("distant horizon chunk should produce solid mesh");
        assert!(mesh.count_vertices() > 0);
        assert!(near.solid_aabb.is_some(), "distant horizon chunk should precompute AABB off-thread");

        let far = distant_voxel_mesh(IVec2::new(3, 0), 4.0);
        let far_mesh = far.solid.expect("coarse distant horizon chunk should produce solid mesh");
        assert!(far_mesh.count_vertices() > 0);
        assert!(far_mesh.count_vertices() < mesh.count_vertices(), "coarser step should emit fewer vertices");
    }
}
