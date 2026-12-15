//! The farm: a run-down farmhouse you can walk into, a grey board barn with a
//! lean-to, a silo, a block shed, a white board fence gone to ruin, trees,
//! ivy and a dirt track, beside the river.
//!
//! Everything is built here once, by hand-placed rules with a little chance
//! in them, into one mesh per surface kind. Each kind is drawn with the
//! `Weathered` material (`weathered.wesl`), which paints boards, plaster,
//! slates, rust, peeling paint and damp onto plain boxes procedurally, so the
//! geometry stays simple and the detail costs nothing.
//!
//! The same layout also tells the rest of the world what it needs to know:
//! - the GPU grass and ground (`world.wgsl`) get generated functions saying
//!   where nothing grows (`farm_clear`), where the track and footpath run,
//!   what casts shade on the grass (`farm_sun`) and what is indoors
//!   (`farm_indoor`, which darkens the sky light inside);
//! - the player walks on and bumps into `solids`, the boxes of the walls,
//!   floors and stairs.

use std::fmt::Write as _;
use std::sync::OnceLock;

use bevy::{
    asset::{RenderAssetUsages, uuid_handle},
    light::NotShadowCaster,
    mesh::Indices,
    pbr::{ExtendedMaterial, MaterialExtension},
    prelude::*,
    render::render_resource::{AsBindGroup, PrimitiveTopology},
    shader::ShaderRef,
};

use crate::terrain::{self, RIVER_HALF, WATER_Y, pcg};
use crate::{Look, world_shader};

// ---------------------------------------------------------------------------
// Surface kinds (mirrored in weathered.wesl)
// ---------------------------------------------------------------------------

pub const PLASTER: usize = 0;
pub const WOOD_H: usize = 1;
pub const WOOD_V: usize = 2;
pub const METAL: usize = 3;
pub const PAINTED: usize = 4;
pub const BLOCK: usize = 5;
pub const SLATE: usize = 6;
pub const STONE: usize = 7;
pub const PLAIN: usize = 8;
const KINDS: usize = 9;

/// How high a step the player can walk up, and how wide they are.
pub const STEP: f32 = 0.45;
const BODY: f32 = 0.28;
const TALL: f32 = 1.75;

fn srgb(r: f32, g: f32, b: f32) -> Vec3 {
    Vec3::new(r, g, b).powf(2.2)
}

#[derive(Clone, Copy, Debug)]
pub struct Aabb {
    pub min: Vec3,
    pub max: Vec3,
}

impl Aabb {
    fn new(a: Vec3, b: Vec3) -> Self {
        Aabb { min: a.min(b), max: a.max(b) }
    }
}

// ---------------------------------------------------------------------------
// Geometry
// ---------------------------------------------------------------------------

#[derive(Default, Clone)]
struct Geo {
    pos: Vec<Vec3>,
    nrm: Vec<Vec3>,
    col: Vec<Vec3>,
    idx: Vec<u32>,
}

impl Geo {
    fn quad(&mut self, c: [Vec3; 4], n: [Vec3; 4], col: Vec3) {
        let b = self.pos.len() as u32;
        self.pos.extend(c);
        self.nrm.extend(n);
        self.col.extend([col; 4]);
        self.idx.extend([b, b + 1, b + 2, b, b + 2, b + 3]);
    }

    fn tri(&mut self, c: [Vec3; 3], n: Vec3, col: Vec3) {
        let b = self.pos.len() as u32;
        self.pos.extend(c);
        self.nrm.extend([n; 3]);
        self.col.extend([col; 3]);
        self.idx.extend([b, b + 1, b + 2]);
    }

    /// Triangles turned round, where needed, to face their normals.
    fn mesh(&self) -> Mesh {
        let mut idx = self.idx.clone();
        for t in idx.chunks_exact_mut(3) {
            let (a, b, c) = (self.pos[t[0] as usize], self.pos[t[1] as usize], self.pos[t[2] as usize]);
            let n = self.nrm[t[0] as usize] + self.nrm[t[1] as usize] + self.nrm[t[2] as usize];
            if (b - a).cross(c - a).dot(n) < 0.0 {
                t.swap(1, 2);
            }
        }
        let col: Vec<[f32; 4]> = self.col.iter().map(|c| c.extend(1.0).to_array()).collect();
        Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::RENDER_WORLD)
            .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, self.pos.iter().map(|p| p.to_array()).collect::<Vec<_>>())
            .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, self.nrm.iter().map(|p| p.to_array()).collect::<Vec<_>>())
            .with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, col)
            .with_inserted_indices(Indices::U32(idx))
    }
}

/// A point on a wall: `u` along it, `v` up, `w` out from its middle plane.
fn wp(along_x: bool, at: f32, u: f32, v: f32, w: f32) -> Vec3 {
    if along_x { Vec3::new(u, v, at + w) } else { Vec3::new(at + w, v, u) }
}

/// The wall's own directions: along, and out.
fn wall_axes(along_x: bool) -> (Vec3, Vec3) {
    if along_x { (Vec3::X, Vec3::Z) } else { (Vec3::Z, Vec3::X) }
}

// ---------------------------------------------------------------------------
// The farm
// ---------------------------------------------------------------------------

/// Window states: whole (frame and glazing bars), broken (some bars gone),
/// boarded over.
#[derive(Clone, Copy, PartialEq)]
enum Pane {
    Whole,
    Broken,
    Boarded,
}

/// The heights inside the house, for views and the start.
#[derive(Clone, Copy, Debug)]
pub struct House {
    pub ground: f32,
    pub upper: f32,
}

pub struct Farm {
    geo: Vec<Geo>,
    /// Boxes the player stands on and bumps into.
    pub solids: Vec<Aabb>,
    shade_boxes: Vec<Aabb>,
    /// canopies: centre, radius
    shade_balls: Vec<Vec4>,
    /// where nothing grows: footprints
    clear: Vec<(Vec2, Vec2)>,
    indoor: Vec<Aabb>,
    tracks: Vec<Vec<Vec2>>,
    paths: Vec<Vec<Vec2>>,
    pub house: House,
    seed: u32,
}

pub fn farm() -> &'static Farm {
    static FARM: OnceLock<Farm> = OnceLock::new();
    FARM.get_or_init(Farm::build)
}

impl Farm {
    fn rnd(&mut self) -> f32 {
        self.seed = pcg(self.seed);
        (self.seed >> 8) as f32 / 16777216.0
    }

    fn range(&mut self, a: f32, b: f32) -> f32 {
        a + (b - a) * self.rnd()
    }

    /// A colour nudged lighter or darker, and a touch warmer or cooler.
    fn tint(&mut self, c: Vec3, amt: f32) -> Vec3 {
        let k = 1.0 + amt * (self.rnd() - 0.5);
        let warm = 1.0 + 0.3 * amt * (self.rnd() - 0.5);
        c * k * Vec3::new(warm, 1.0, 2.0 - warm)
    }

    // ---- primitives -------------------------------------------------------

    /// A box with its own axes and half sizes.
    fn obox(&mut self, kind: usize, c: Vec3, ax: [Vec3; 3], h: Vec3, col: Vec3) {
        let g = &mut self.geo[kind];
        for i in 0..3 {
            let (j, k) = ((i + 1) % 3, (i + 2) % 3);
            for s in [-1.0f32, 1.0] {
                let n = ax[i] * s;
                let f = c + n * h[i];
                let a = ax[j] * h[j];
                let b = ax[k] * h[k];
                g.quad([f - a - b, f + a - b, f + a + b, f - a + b], [n; 4], col);
            }
        }
    }

    fn abox(&mut self, kind: usize, lo: Vec3, hi: Vec3, col: Vec3) {
        let (lo, hi) = (lo.min(hi), lo.max(hi));
        self.obox(kind, (lo + hi) * 0.5, [Vec3::X, Vec3::Y, Vec3::Z], (hi - lo) * 0.5, col);
    }

    /// A box the player bumps into and can stand on.
    fn solid(&mut self, kind: usize, lo: Vec3, hi: Vec3, col: Vec3) {
        self.abox(kind, lo, hi, col);
        self.solids.push(Aabb::new(lo, hi));
    }

    /// A box between two points, `w` wide across and `t` thick, its width
    /// turned toward `up` as far as it can be.
    fn beam(&mut self, kind: usize, a: Vec3, b: Vec3, w: f32, t: f32, up: Vec3, col: Vec3) {
        let along = (b - a).normalize();
        let side = along.cross(up).normalize_or(along.any_orthonormal_vector());
        let up = side.cross(along);
        self.obox(kind, (a + b) * 0.5, [along, up, side], Vec3::new((b - a).length() * 0.5, w * 0.5, t * 0.5), col);
    }

    /// A convex polygon in the plane of `u` and `v` from `origin`, pushed `depth` along their cross.
    fn prism(&mut self, kind: usize, poly: &[Vec2], origin: Vec3, u: Vec3, v: Vec3, depth: f32, col: Vec3) {
        let w = u.cross(v).normalize();
        let at = |p: Vec2, d: f32| origin + u * p.x + v * p.y + w * d;
        let centre = poly.iter().copied().sum::<Vec2>() / poly.len() as f32;
        let g = &mut self.geo[kind];
        for k in 1..poly.len() - 1 {
            g.tri([at(poly[0], depth), at(poly[k], depth), at(poly[k + 1], depth)], w, col);
            g.tri([at(poly[0], 0.0), at(poly[k], 0.0), at(poly[k + 1], 0.0)], -w, col);
        }
        for k in 0..poly.len() {
            let (a, b) = (poly[k], poly[(k + 1) % poly.len()]);
            let mid = (a + b) * 0.5;
            let e = b - a;
            let mut n2 = Vec2::new(e.y, -e.x).normalize();
            if n2.dot(mid - centre) < 0.0 {
                n2 = -n2;
            }
            let n = (u * n2.x + v * n2.y).normalize();
            g.quad([at(a, 0.0), at(b, 0.0), at(b, depth), at(a, depth)], [n; 4], col);
        }
    }

    /// A round post or trunk from `base` along `axis`, narrowing from r0 to r1.
    #[allow(clippy::too_many_arguments)]
    fn cylinder(&mut self, kind: usize, base: Vec3, axis: Vec3, r0: f32, r1: f32, len: f32, sides: u32, col: Vec3, cap: bool) {
        let (t1, t2) = axis.any_orthonormal_pair();
        let top = base + axis * len;
        let g = &mut self.geo[kind];
        for i in 0..sides {
            let a0 = std::f32::consts::TAU * i as f32 / sides as f32;
            let a1 = std::f32::consts::TAU * (i + 1) as f32 / sides as f32;
            let d0 = t1 * a0.cos() + t2 * a0.sin();
            let d1 = t1 * a1.cos() + t2 * a1.sin();
            g.quad([base + d0 * r0, base + d1 * r0, top + d1 * r1, top + d0 * r1], [d0, d1, d1, d0], col);
            if cap {
                g.tri([top, top + d0 * r1, top + d1 * r1], axis, col);
            }
        }
    }

    /// A lumpy ball (leaves, ivy, the silo's cap). Normals lean out from
    /// `mass` so a cluster of blobs shades as one soft form.
    #[allow(clippy::too_many_arguments)]
    fn blob(&mut self, kind: usize, centre: Vec3, radius: Vec3, sectors: u32, stacks: u32, colour: Vec3, mass: Vec3, lump: f32, speckle: f32) {
        let waves: Vec<(Vec3, f32)> = (0..4)
            .map(|_| {
                let d = Vec3::new(self.rnd() - 0.5, self.rnd() - 0.5, self.rnd() - 0.5).normalize_or(Vec3::Y);
                (d * (2.0 + 3.0 * self.rnd()), self.rnd() * 6.283)
            })
            .collect();
        let mut pts = vec![];
        for st in 0..=stacks {
            let phi = std::f32::consts::PI * st as f32 / stacks as f32;
            for se in 0..=sectors {
                let th = std::f32::consts::TAU * se as f32 / sectors as f32;
                let d = Vec3::new(phi.sin() * th.cos(), phi.cos(), phi.sin() * th.sin());
                let bump: f32 = waves.iter().map(|(k, ph)| (d.dot(*k) + ph).sin()).sum::<f32>() / 4.0;
                let p = centre + d * radius * (1.0 + lump * bump);
                let n = (d / radius).normalize().lerp((p - mass).normalize_or(Vec3::Y), 0.6).normalize();
                let under = 0.6 + 0.4 * (0.5 + 0.6 * n.y).clamp(0.0, 1.0);
                let dab = 1.0 + speckle * (self.rnd() - 0.5);
                let hue = Vec3::new(1.0 + 0.25 * speckle * (self.rnd() - 0.5), 1.0, 1.0 + 0.25 * speckle * (self.rnd() - 0.5));
                pts.push((p, n, colour * under * dab * hue));
            }
        }
        let g = &mut self.geo[kind];
        let base = g.pos.len() as u32;
        for (p, n, c) in pts {
            g.pos.push(p);
            g.nrm.push(n);
            g.col.push(c);
        }
        let row = sectors + 1;
        for st in 0..stacks {
            for se in 0..sectors {
                let a = base + st * row + se;
                let b = a + row;
                g.idx.extend([a, b, a + 1, a + 1, b, b + 1]);
            }
        }
    }

    // ---- walls, windows, doors --------------------------------------------

    /// A straight wall, solid, with rectangular holes `[u0, u1, v0, v1]`.
    #[allow(clippy::too_many_arguments)]
    fn wall(&mut self, kind: usize, col: Vec3, along_x: bool, at: f32, a: f32, b: f32, y0: f32, y1: f32, t: f32, holes: &[[f32; 4]]) {
        let mut cuts = vec![a, b];
        for h in holes {
            for u in [h[0], h[1]] {
                if u > a && u < b {
                    cuts.push(u);
                }
            }
        }
        cuts.sort_by(f32::total_cmp);
        cuts.dedup_by(|p, q| (*p - *q).abs() < 1e-4);
        for w in cuts.windows(2) {
            let (c0, c1) = (w[0], w[1]);
            let mid = 0.5 * (c0 + c1);
            let mut gaps: Vec<(f32, f32)> = holes.iter().filter(|h| h[0] < mid && h[1] > mid).map(|h| (h[2].max(y0), h[3].min(y1))).collect();
            gaps.sort_by(|p, q| p.0.total_cmp(&q.0));
            gaps.push((y1, y1));
            let mut y = y0;
            for (g0, g1) in gaps {
                if g0 > y + 1e-4 {
                    let col = self.tint(col, 0.08);
                    self.solid(kind, wp(along_x, at, c0, y, -t * 0.5), wp(along_x, at, c1, g0, t * 0.5), col);
                }
                y = y.max(g1);
            }
        }
    }

    /// The frame, sill and glazing bars of a window in a wall `t` thick,
    /// `out` being +1 or -1: which side of the wall is outdoors.
    #[allow(clippy::too_many_arguments)]
    fn window(&mut self, along_x: bool, at: f32, out: f32, t: f32, h: [f32; 4], pane: Pane, paint: Vec3) {
        let [u0, u1, v0, v1] = h;
        let f = 0.07;
        let d = 0.07;
        let paint = self.tint(paint, 0.1);
        let b = |s: &mut Self, lo: (f32, f32, f32), hi: (f32, f32, f32)| {
            let a = wp(along_x, at, lo.0, lo.1, lo.2);
            let c = wp(along_x, at, hi.0, hi.1, hi.2);
            s.abox(PAINTED, a, c, paint);
        };
        b(self, (u0, v0, -d), (u0 + f, v1, d));
        b(self, (u1 - f, v0, -d), (u1, v1, d));
        b(self, (u0, v1 - f, -d), (u1, v1, d));
        b(self, (u0, v0, -d), (u1, v0 + f, d));
        // the sill sticks out of the wall
        let sill = (out * (t * 0.5 + 0.08), out * 0.0);
        b(self, (u0 - 0.06, v0 - 0.07, sill.1.min(sill.0)), (u1 + 0.06, v0, sill.1.max(sill.0)));
        let (um, vm) = (0.5 * (u0 + u1), v0 + 0.55 * (v1 - v0));
        let g = 0.025;
        match pane {
            Pane::Whole => {
                b(self, (um - g, v0, -g), (um + g, v1, g));
                b(self, (u0, vm - g, -g), (u1, vm + g, g));
            }
            Pane::Broken => {
                // half a cross left, the rest kicked out
                b(self, (um - g, vm, -g), (um + g, v1, g));
                if self.rnd() < 0.5 {
                    b(self, (u0, vm - g, -g), (um, vm + g, g));
                }
            }
            Pane::Boarded => {
                let (along, outward) = wall_axes(along_x);
                let n = (v1 - v0) / 0.24;
                let k = n.floor().max(2.0) as i32;
                for i in 0..k {
                    if self.rnd() < 0.22 {
                        continue;
                    }
                    let v = v0 + (i as f32 + 0.5) * (v1 - v0) / k as f32;
                    let tilt = self.range(-0.12, 0.12);
                    let dir = along * tilt.cos() + Vec3::Y * tilt.sin();
                    let c = wp(along_x, at, um, v, out * (t * 0.5 + 0.03));
                    let col = self.tint(srgb(0.45, 0.41, 0.36), 0.25);
                    self.obox(WOOD_H, c, [dir, dir.cross(outward).normalize() * -1.0, outward], Vec3::new((u1 - u0) * 0.5 + 0.12, 0.1, 0.02), col);
                }
            }
        }
    }

    /// A door frame, and its leaf hanging open `angle` radians into the room
    /// (or, with `fallen`, lying across the floor).
    #[allow(clippy::too_many_arguments)]
    fn door(&mut self, along_x: bool, at: f32, out: f32, h: [f32; 4], angle: f32, paint: Vec3, frame: Vec3) {
        let [u0, u1, v0, v1] = h;
        let f = 0.08;
        for (lo, hi) in [((u0, v0, -0.08), (u0 + f, v1, 0.08)), ((u1 - f, v0, -0.08), (u1, v1, 0.08)), ((u0, v1 - f, -0.08), (u1, v1, 0.08))] {
            let a = wp(along_x, at, lo.0, lo.1, lo.2);
            let c = wp(along_x, at, hi.0, hi.1, hi.2);
            self.abox(PAINTED, a, c, frame);
        }
        let (along, outward) = wall_axes(along_x);
        let len = u1 - u0 - 2.0 * f - 0.02;
        let hinge = wp(along_x, at, u0 + f + 0.01, v0 + 0.03, -out * 0.06);
        let dir = along * angle.cos() - outward * out * angle.sin();
        let hgt = v1 - v0 - f - 0.06;
        let c = hinge + dir * len * 0.5 + Vec3::Y * hgt * 0.5;
        self.obox(PAINTED, c, [dir, Vec3::Y, dir.cross(Vec3::Y)], Vec3::new(len * 0.5, hgt * 0.5, 0.025), paint);
        // planks across the back of the leaf
        for y in [0.25, 0.5, 0.8] {
            let p = c + Vec3::Y * (y - 0.5) * hgt - dir.cross(Vec3::Y) * 0.03 * out;
            self.obox(PAINTED, p, [dir, Vec3::Y, dir.cross(Vec3::Y)], Vec3::new(len * 0.45, 0.06, 0.02), paint * 0.85);
        }
    }

    // ---- ivy and green things ---------------------------------------------

    /// A leaf green, dark with the odds given.
    fn leaf_colour(&mut self, dark_odds: f32) -> Vec3 {
        let pal = if self.rnd() < dark_odds {
            [srgb(0.13, 0.30, 0.10), srgb(0.17, 0.36, 0.12), srgb(0.10, 0.26, 0.12), srgb(0.22, 0.40, 0.12)]
        } else {
            [srgb(0.30, 0.52, 0.14), srgb(0.36, 0.56, 0.16), srgb(0.24, 0.46, 0.14), srgb(0.42, 0.60, 0.18)]
        };
        let i = (self.rnd() * 4.0) as usize % 4;
        self.tint(pal[i], 0.2)
    }

    /// Ivy over part of a wall's outer face.
    #[allow(clippy::too_many_arguments)]
    fn ivy_wall(&mut self, along_x: bool, at: f32, out: f32, t: f32, u: (f32, f32), v: (f32, f32), count: u32) {
        for _ in 0..count {
            let uu = self.range(u.0, u.1);
            // thicker low down, reaching up in tongues
            let vv = v.0 + (v.1 - v.0) * self.rnd().powf(1.4);
            let ru = self.range(0.35, 0.75);
            let rv = self.range(0.3, 0.6);
            let rn = self.range(0.12, 0.22);
            let c = wp(along_x, at, uu, vv, out * (t * 0.5 + rn * 0.5));
            let r = if along_x { Vec3::new(ru, rv, rn) } else { Vec3::new(rn, rv, ru) };
            let col = self.leaf_colour(0.6);
            let normal = wall_axes(along_x).1 * out;
            self.blob(PLAIN, c, r, 7, 5, col, c - normal * 0.6, 0.35, 0.5);
        }
    }

    /// A bush: a few blobs heaped together.
    fn bush(&mut self, at: Vec2, size: f32) {
        let g = terrain::height(at);
        let n = 3 + (self.rnd() * 4.0) as u32;
        let mass = Vec3::new(at.x, g + size * 0.4, at.y);
        for _ in 0..n {
            let off = Vec3::new(self.range(-0.6, 0.6), self.range(0.2, 0.8), self.range(-0.6, 0.6)) * size;
            let r = Vec3::new(self.range(0.5, 0.8), self.range(0.4, 0.65), self.range(0.5, 0.8)) * size;
            let col = self.leaf_colour(0.5);
            self.blob(PLAIN, mass + off - Vec3::Y * size * 0.3, r, 8, 6, col, mass, 0.3, 0.5);
        }
    }

    /// A broad tree: a leaning trunk, a couple of limbs, a heaped crown.
    fn tree(&mut self, at: Vec2, size: f32) {
        let g = terrain::height(at);
        let base = Vec3::new(at.x, g - 0.3, at.y);
        let lean = Vec3::new(self.range(-0.12, 0.12), 1.0, self.range(-0.12, 0.12)).normalize();
        let trunk = 3.0 * size;
        let bark = self.tint(srgb(0.30, 0.26, 0.22), 0.2);
        self.cylinder(PLAIN, base, lean, 0.3 * size, 0.2 * size, trunk + 0.3, 9, bark, false);
        let top = base + lean * (trunk + 0.3);
        for _ in 0..3 {
            let a = self.range(0.0, 6.283);
            let dir = Vec3::new(a.cos(), self.range(0.6, 1.1), a.sin()).normalize();
            self.cylinder(PLAIN, top - lean * 0.5, dir, 0.16 * size, 0.07 * size, 2.2 * size, 6, bark, false);
        }
        // a broad, ragged crown: many smaller masses, spreading wider than tall
        let crown = top + Vec3::Y * 1.6 * size;
        let n = 16 + (self.rnd() * 8.0) as u32;
        for k in 0..n {
            let a = self.range(0.0, 6.283);
            let out = self.rnd().sqrt() * 3.2 * size;
            let y = self.range(-0.9, 1.6) * size * (1.0 - 0.25 * out / (3.2 * size));
            let off = Vec3::new(a.cos() * out, y, a.sin() * out);
            let s = self.range(0.9, 1.5) * size * if k < 4 { 1.3 } else { 1.0 };
            let r = Vec3::new(s, s * self.range(0.65, 0.85), s * self.range(0.9, 1.1));
            // lit tops, deep shade underneath
            let col = self.leaf_colour(if y > 0.4 * size { 0.25 } else { 0.75 });
            self.blob(PLAIN, crown + off, r, 9, 6, col, crown - Vec3::Y * size, 0.35, 0.55);
        }
        self.shade_balls.push((crown + Vec3::Y * 0.3 * size).extend(3.6 * size));
    }

    // ---- fences -----------------------------------------------------------

    /// A white board fence along a line of points: posts every couple of
    /// metres, three rails nailed on, and years of neglect.
    fn fence(&mut self, pts: &[Vec2], ruin: f32) {
        let white = srgb(0.86, 0.85, 0.80);
        // posts: base point and the way it now leans
        let mut posts: Vec<(Vec3, Vec3, Vec2)> = vec![];
        for w in pts.windows(2) {
            let (a, b) = (w[0], w[1]);
            let n = ((b - a).length() / 2.4).ceil().max(1.0) as i32;
            let start = if posts.is_empty() { 0 } else { 1 };
            for i in start..=n {
                let p = a + (b - a) * i as f32 / n as f32;
                let dir = (b - a).normalize();
                let g = terrain::height(p);
                let mut tilt = self.range(0.0, 0.12);
                if self.rnd() < ruin * 0.4 {
                    tilt = self.range(0.25, 0.6);
                }
                let ta = self.range(0.0, 6.283);
                let up = Vec3::new(tilt.sin() * ta.cos(), tilt.cos(), tilt.sin() * ta.sin()).normalize();
                posts.push((Vec3::new(p.x, g - 0.3, p.y), up, dir));
            }
        }
        let rails = [0.62, 1.0, 1.38];
        for (k, &(base, up, dir)) in posts.iter().enumerate() {
            // a few posts rotted through at the foot and gone altogether
            let gone = self.rnd() < ruin * 0.12;
            if !gone {
                let col = self.tint(white, 0.12);
                let side = Vec3::new(-dir.y, 0.0, dir.x);
                let side = (side - up * side.dot(up)).normalize();
                self.obox(PAINTED, base + up * 0.8, [up.cross(side), up, side], Vec3::new(0.06, 0.8, 0.06), col);
            }
            let Some(&(nbase, nup, _)) = posts.get(k + 1) else { continue };
            let side = Vec3::new(-dir.y, 0.0, dir.x) * 0.075;
            for h in rails {
                let r = self.rnd();
                let col = self.tint(white, 0.15);
                let a = base + up * h + side;
                let b = nbase + nup * h + side;
                if gone || r < ruin * 0.22 {
                    // fallen: lying in the grass beneath
                    if self.rnd() < 0.5 {
                        let ga = Vec3::new(a.x, terrain::height(a.xz()) + 0.05, a.z);
                        let gb = Vec3::new(b.x, terrain::height(b.xz()) + 0.05, b.z) + side * self.range(-6.0, 6.0);
                        self.beam(PAINTED, ga, gb, 0.14, 0.025, Vec3::Y, col);
                    }
                } else if r < ruin * 0.42 {
                    // one end let go, the other still nailed on
                    let drop = Vec3::new(b.x, terrain::height(b.xz()) + 0.08, b.z);
                    self.beam(PAINTED, a, a.lerp(drop, 0.9), 0.14, 0.025, Vec3::Y, col);
                } else {
                    self.beam(PAINTED, a, b, 0.14, 0.025, Vec3::Y, col);
                }
            }
        }
    }

    // ---- buildings --------------------------------------------------------

    fn ground_under(lo: Vec2, hi: Vec2) -> (f32, f32) {
        let mut mn = f32::MAX;
        let mut mx = f32::MIN;
        for j in 0..=4 {
            for i in 0..=4 {
                let p = lo + (hi - lo) * Vec2::new(i as f32, j as f32) / 4.0;
                let h = terrain::height(p);
                mn = mn.min(h);
                mx = mx.max(h);
            }
        }
        (mn, mx)
    }

    /// A gable roof over [x0, x1] x [z0, z1], its ridge along z (or x), laid
    /// in strips with `skip` strips missing and some slipped.
    #[allow(clippy::too_many_arguments)]
    fn roof(&mut self, kind: usize, col: Vec3, lo: Vec2, hi: Vec2, eave: f32, ridge: f32, ridge_along_z: bool, over: f32, holes: &[(bool, usize)], sag: f32) {
        // work in (s, r): s across the ridge, r along it
        let (s0, s1, r0, r1) = if ridge_along_z { (lo.x, hi.x, lo.y, hi.y) } else { (lo.y, hi.y, lo.x, hi.x) };
        let mid = 0.5 * (s0 + s1);
        let half = 0.5 * (s1 - s0);
        let pitch = ((ridge - eave) / half).atan();
        let run = half + over;
        let slope_len = run / pitch.cos();
        let to = |s: f32, y: f32, r: f32| if ridge_along_z { Vec3::new(s, y, r) } else { Vec3::new(r, y, s) };
        let rax = if ridge_along_z { Vec3::Z } else { Vec3::X };
        let strip = 0.9;
        let n = (((r1 - r0) + 2.0 * over) / strip).ceil() as usize;
        let w = ((r1 - r0) + 2.0 * over) / n as f32;
        let boards = srgb(0.36, 0.30, 0.24);
        for side in [-1.0f32, 1.0] {
            // down the slope, out from the ridge
            let down = (to(side * pitch.cos(), -pitch.sin(), 0.0)).normalize();
            let normal = down.cross(rax).normalize();
            let normal = if normal.y < 0.0 { -normal } else { normal };
            for i in 0..n {
                let r = r0 - over + (i as f32 + 0.5) * w;
                let top = to(mid, ridge, r);
                if holes.contains(&(side > 0.0, i)) {
                    // a hole: slates and boards gone, a couple of rafters left
                    for k in [-0.25f32, 0.25] {
                        let a = top + rax * (k * w) - normal * 0.12;
                        self.beam(WOOD_H, a, a + down * slope_len, 0.14, 0.07, normal, boards * 0.8);
                    }
                    continue;
                }
                let mut length = slope_len;
                let mut d = down;
                let mut lift = 0.0;
                // a few sheets slipped, sagged, or come away at the foot
                if self.rnd() < sag {
                    length *= self.range(0.55, 0.9);
                    lift = self.range(0.0, 0.25);
                    d = (down + normal * self.range(-0.08, 0.15)).normalize();
                }
                let centre = top + d * length * 0.5 + normal * (0.05 + lift);
                let tone = self.tint(col, 0.18);
                self.obox(kind, centre, [d, normal, rax], Vec3::new(length * 0.5, 0.04, w * 0.5 - 0.005), tone);
                // boards beneath, seen from inside
                self.obox(WOOD_H, top + down * slope_len * 0.5 - normal * 0.02, [down, normal, rax], Vec3::new(slope_len * 0.5, 0.025, w * 0.5), boards);
            }
        }
        // a ridge cap
        let cap = to(mid, ridge + 0.08, 0.5 * (r0 + r1));
        let ext = if ridge_along_z { Vec3::new(0.18, 0.06, (r1 - r0) * 0.5 + over) } else { Vec3::new((r1 - r0) * 0.5 + over, 0.06, 0.18) };
        let ccol = self.tint(col, 0.1) * 0.8;
        self.obox(kind, cap, [Vec3::X, Vec3::Y, Vec3::Z], ext, ccol);
        let _ = (s0, s1);
    }

    /// A gable: the triangle of wall above the eaves.
    #[allow(clippy::too_many_arguments)]
    fn gable(&mut self, kind: usize, col: Vec3, along_x: bool, at: f32, a: f32, b: f32, eave: f32, ridge: f32, t: f32) {
        let (u, w) = wall_axes(along_x);
        let poly = [Vec2::new(a, 0.0), Vec2::new(b, 0.0), Vec2::new(0.5 * (a + b), ridge - eave)];
        let origin = Vec3::Y * eave + w * (at - t * 0.5);
        // the prism's depth runs along u x Y, which is -w for walls along x
        let dir = u.cross(Vec3::Y).normalize();
        let origin = if dir.dot(w) < 0.0 { origin + w * t } else { origin };
        self.prism(kind, &poly, origin, u, Vec3::Y, t, col);
    }

    fn house(&mut self) -> House {
        let (x0, x1, z0, z1) = (-12.0f32, -5.0f32, -5.0f32, 5.0f32);
        let t = 0.3;
        let (gmin, gmax) = Self::ground_under(Vec2::new(x0, z0), Vec2::new(x1, z1));
        let f0 = gmax + 0.35;
        let f1 = f0 + 2.8;
        let eave = f1 + 2.4;
        let ridge = eave + 3.0;
        let foot = gmin - 1.0;
        let xm = 0.5 * (x0 + x1);

        let plaster = srgb(0.84, 0.82, 0.76);
        let inside = srgb(0.80, 0.76, 0.68);
        let trim = srgb(0.88, 0.87, 0.82);
        let door_paint = srgb(0.40, 0.22, 0.16);
        let floor = srgb(0.46, 0.36, 0.26);

        // ground floor, inside the walls, and a stone step to the door
        self.solid(WOOD_H, Vec3::new(x0 + t, gmin - 0.6, z0 + t), Vec3::new(x1 - t, f0, z1 - t), floor);
        let step = srgb(0.52, 0.50, 0.46);
        self.solid(STONE, Vec3::new(x1 + 0.01, gmin - 0.3, 0.2), Vec3::new(x1 + 0.6, f0 - 0.17, 1.6), step);

        // the walls: plaster outside, the same plaster gone yellow inside
        let door_f = [0.4, 1.4, f0, f0 + 2.1];
        let front = [
            door_f,
            [-3.4, -2.2, f0 + 0.85, f0 + 2.15],
            [2.6, 3.8, f0 + 0.85, f0 + 2.15],
            [-3.4, -2.2, f1 + 0.6, f1 + 1.85],
            [0.3, 1.5, f1 + 0.6, f1 + 1.85],
            [2.6, 3.8, f1 + 0.6, f1 + 1.85],
        ];
        let back_door = [2.6, 3.5, f0, f0 + 2.05];
        let back = [[-2.6, -1.5, f0 + 0.85, f0 + 2.1], back_door, [-0.6, 0.6, f1 + 0.6, f1 + 1.75]];
        let north = [[-9.2, -8.0, f0 + 0.85, f0 + 2.1], [-9.0, -8.0, f1 + 0.6, f1 + 1.7]];
        let south = [[-7.2, -6.2, f0 + 0.85, f0 + 2.0], [-10.6, -9.8, f1 + 0.6, f1 + 1.6]];
        // outer shell: one layer of plaster, the inside faces get the yellowed
        // tone by a thin skin so each side reads right
        self.wall(PLASTER, plaster, false, x1 - t * 0.5, z0, z1, foot, eave, t, &front);
        self.wall(PLASTER, plaster, false, x0 + t * 0.5, z0, z1, foot, eave, t, &back);
        self.wall(PLASTER, plaster, true, z0 + t * 0.5, x0 + t, x1 - t, foot, eave, t, &north);
        self.wall(PLASTER, plaster, true, z1 - t * 0.5, x0 + t, x1 - t, foot, eave, t, &south);
        self.gable(PLASTER, plaster, true, z0 + t * 0.5, x0, x1, eave, ridge, t);
        self.gable(PLASTER, plaster, true, z1 - t * 0.5, x0, x1, eave, ridge, t);
        let _ = inside;

        // windows and doors
        let panes = [Pane::Broken, Pane::Whole, Pane::Boarded, Pane::Broken, Pane::Whole];
        for (i, h) in front.iter().skip(1).enumerate() {
            self.window(false, x1 - t * 0.5, 1.0, t, *h, panes[i % panes.len()], trim);
        }
        self.window(false, x0 + t * 0.5, -1.0, t, back[0], Pane::Boarded, trim);
        self.window(false, x0 + t * 0.5, -1.0, t, back[2], Pane::Broken, trim);
        self.window(true, z0 + t * 0.5, -1.0, t, north[0], Pane::Broken, trim);
        self.window(true, z0 + t * 0.5, -1.0, t, north[1], Pane::Whole, trim);
        self.window(true, z1 - t * 0.5, 1.0, t, south[0], Pane::Whole, trim);
        self.window(true, z1 - t * 0.5, 1.0, t, south[1], Pane::Boarded, trim);
        self.door(false, x1 - t * 0.5, 1.0, door_f, 1.25, door_paint, trim);
        self.door(false, x0 + t * 0.5, -1.0, back_door, 0.3, srgb(0.30, 0.34, 0.30), trim);

        // inside: a partition with a doorway, the stairs, the upper floor
        let (ix0, ix1, iz0, iz1) = (x0 + t, x1 - t, z0 + t, z1 - t);
        let zp = -0.8;
        self.wall(PLASTER, inside, true, zp, ix0, ix1, f0, f1 - 0.2, 0.14, &[[-7.9, -6.9, f0, f0 + 2.05]]);
        self.door(true, zp, -1.0, [-7.9, -6.9, f0, f0 + 2.05], -1.9, srgb(0.42, 0.34, 0.26), inside);

        // stairs up the back wall, rising north from the south wall
        let (sx0, sx1) = (ix0, ix0 + 0.95);
        let steps = 14;
        let tread = 0.25;
        let rise = (f1 - f0) / steps as f32;
        let zs = iz1 - 0.05;
        let stair = srgb(0.42, 0.32, 0.22);
        for i in 0..steps {
            let top = f0 + rise * (i + 1) as f32;
            let za = zs - tread * (i + 1) as f32;
            let col = self.tint(stair, 0.15);
            self.solid(WOOD_H, Vec3::new(sx0, f0, za), Vec3::new(sx1, top, za + tread), col);
        }
        let z_top = zs - tread * steps as f32;
        // the upper floor, with the stairwell open
        let slab = 0.2;
        self.solid(WOOD_H, Vec3::new(sx1, f1 - slab, iz0), Vec3::new(ix1, f1, iz1), floor);
        self.solid(WOOD_H, Vec3::new(ix0, f1 - slab, iz0), Vec3::new(sx1, f1, z_top), floor);
        // a rail round the stairwell, one baluster gone
        for k in 0..6 {
            if k == 3 {
                continue;
            }
            let z = z_top + 0.2 + k as f32 * (iz1 - z_top - 0.3) / 5.0;
            self.abox(WOOD_H, Vec3::new(sx1 + 0.02, f1, z - 0.03), Vec3::new(sx1 + 0.08, f1 + 0.9, z + 0.03), stair);
        }
        self.solid(WOOD_H, Vec3::new(sx1 + 0.0, f1 + 0.88, z_top + 0.1), Vec3::new(sx1 + 0.1, f1 + 0.96, iz1), stair);

        // chimney breast and hearth on the south wall, the stack through the roof
        let stone = srgb(0.50, 0.48, 0.45);
        let (cx0, cx1) = (xm - 0.9, xm + 0.7);
        self.solid(STONE, Vec3::new(cx0, f0, iz1 - 0.5), Vec3::new(cx0 + 0.35, f0 + 1.2, iz1), stone);
        self.solid(STONE, Vec3::new(cx1 - 0.35, f0, iz1 - 0.5), Vec3::new(cx1, f0 + 1.2, iz1), stone);
        self.solid(STONE, Vec3::new(cx0, f0 + 1.2, iz1 - 0.5), Vec3::new(cx1, f1 - slab, iz1), stone);
        self.abox(PLAIN, Vec3::new(cx0 + 0.35, f0, iz1 - 0.1), Vec3::new(cx1 - 0.35, f0 + 1.2, iz1), srgb(0.05, 0.045, 0.04));
        self.abox(STONE, Vec3::new(cx0 - 0.1, f0, iz1 - 0.85), Vec3::new(cx1 + 0.1, f0 + 0.05, iz1 - 0.5), stone * 0.9);
        self.solid(STONE, Vec3::new(cx0 + 0.15, f1, iz1 - 0.35), Vec3::new(cx1 - 0.15, ridge + 1.3, z1 + 0.05), stone);
        self.abox(STONE, Vec3::new(cx0 + 0.05, ridge + 1.2, iz1 - 0.45), Vec3::new(cx1 - 0.05, ridge + 1.4, z1 + 0.15), stone * 0.85);

        // the roof: slates, a hole at the back, a few slipped
        let slate = srgb(0.30, 0.32, 0.36);
        self.roof(SLATE, slate, Vec2::new(x0, z0), Vec2::new(x1, z1), eave, ridge, true, 0.4, &[(false, 7), (false, 8)], 0.12);

        // what's left inside
        let wood = srgb(0.38, 0.28, 0.20);
        // north room: a table, a fallen chair, a dresser
        self.solid(WOOD_H, Vec3::new(-9.2, f0 + 0.72, -3.6), Vec3::new(-7.6, f0 + 0.78, -2.6), wood);
        for (lx, lz) in [(-9.1, -3.5), (-7.7, -3.5), (-9.1, -2.7), (-7.7, -2.7)] {
            self.abox(WOOD_H, Vec3::new(lx - 0.04, f0, lz - 0.04), Vec3::new(lx + 0.04, f0 + 0.72, lz + 0.04), wood);
        }
        let chair_c = Vec3::new(-6.6, f0 + 0.24, -3.2);
        let tip = Quat::from_rotation_z(1.45) * Quat::from_rotation_y(0.5);
        self.obox(WOOD_H, chair_c, [tip * Vec3::X, tip * Vec3::Y, tip * Vec3::Z], Vec3::new(0.22, 0.03, 0.22), wood);
        self.obox(WOOD_H, chair_c + tip * Vec3::new(-0.2, 0.0, 0.0) + Vec3::Y * 0.0, [tip * Vec3::Y, tip * Vec3::X, tip * Vec3::Z], Vec3::new(0.03, 0.4, 0.2), wood);
        self.solid(WOOD_H, Vec3::new(ix0, f0, -3.8), Vec3::new(ix0 + 0.5, f0 + 1.9, -2.0), wood * 0.8);
        // south room: a sagging settle by the hearth
        self.solid(WOOD_H, Vec3::new(-7.0, f0, 3.2), Vec3::new(-5.9, f0 + 0.45, 4.3), srgb(0.32, 0.24, 0.18));
        self.abox(PLAIN, Vec3::new(-6.95, f0 + 0.45, 3.25), Vec3::new(-5.95, f0 + 0.6, 4.25), srgb(0.36, 0.20, 0.16));
        // upstairs: an iron bed, a wardrobe leaning, boards on the floor
        let iron = srgb(0.16, 0.15, 0.15);
        self.abox(PLAIN, Vec3::new(-8.8, f1 + 0.3, -4.5), Vec3::new(-7.3, f1 + 0.5, -2.4), srgb(0.56, 0.52, 0.44));
        for (lx, lz, h) in [(-8.8, -4.6, 1.0), (-7.3, -4.6, 1.0), (-8.8, -2.4, 0.7), (-7.3, -2.4, 0.7)] {
            self.abox(PLAIN, Vec3::new(lx - 0.03, f1, lz - 0.03), Vec3::new(lx + 0.03, f1 + h, lz + 0.03), iron);
        }
        let lean = Quat::from_rotation_x(0.12);
        self.obox(WOOD_H, Vec3::new(-6.0, f1 + 1.0, -4.3), [lean * Vec3::X, lean * Vec3::Y, lean * Vec3::Z], Vec3::new(0.5, 1.0, 0.3), wood);
        for k in 0..4 {
            let a = Vec3::new(-9.5 + k as f32 * 0.4, f1 + 0.03, 0.5 + self.range(-0.3, 0.3));
            let b = a + Vec3::new(self.range(-0.6, 0.6), 0.0, 2.0);
            self.beam(WOOD_H, a, b, 0.18, 0.03, Vec3::Y, srgb(0.44, 0.38, 0.30));
        }

        // ivy over the north gable and up the front
        self.ivy_wall(true, z0 + t * 0.5, -1.0, t, (x0 - 0.2, x1 + 0.2), (gmin, ridge - 0.4), 110);
        self.ivy_wall(false, x1 - t * 0.5, 1.0, t, (z0, z0 + 2.2), (gmin, eave), 45);
        self.ivy_wall(false, x0 + t * 0.5, -1.0, t, (z0, z0 + 3.5), (gmin, eave), 40);
        // and on over the roof's north end
        let pitch = ((ridge - eave) / 3.5f32).atan();
        for _ in 0..40 {
            let side = if self.rnd() < 0.5 { -1.0 } else { 1.0 };
            let s = self.range(0.2, 3.8);
            let z = z0 - 0.3 + 2.6 * self.rnd().powf(1.5);
            let y = ridge - s * pitch.tan() + 0.15;
            let c = Vec3::new(xm + side * s, y, z);
            let col = self.leaf_colour(0.5);
            let r = Vec3::new(self.range(0.4, 0.8), 0.25, self.range(0.4, 0.8));
            self.blob(PLAIN, c, r, 7, 5, col, c - Vec3::Y * 0.6, 0.35, 0.5);
        }

        self.shade_boxes.push(Aabb::new(Vec3::new(x0, foot, z0), Vec3::new(x1, eave, z1)));
        self.shade_boxes.push(Aabb::new(Vec3::new(x0 + 0.8, eave, z0), Vec3::new(x1 - 0.8, eave + 1.6, z1)));
        self.shade_boxes.push(Aabb::new(Vec3::new(xm - 1.6, eave + 1.6, z0), Vec3::new(xm + 1.6, ridge, z1)));
        self.clear.push((Vec2::new(x0, z0), Vec2::new(x1, z1)));
        // reaching a little into the walls, so window frames are lit as indoors from inside
        self.indoor.push(Aabb::new(Vec3::new(ix0 - 0.1, foot, iz0 - 0.1), Vec3::new(ix1 + 0.1, ridge, iz1 + 0.1)));
        self.paths.push(vec![Vec2::new(2.5, 0.6), Vec2::new(-2.0, 0.9), Vec2::new(-4.4, 0.9)]);
        self.paths.push(vec![Vec2::new(-12.3, 3.05), Vec2::new(-15.0, 4.0), Vec2::new(-18.5, 7.0)]);
        House { ground: f0, upper: f1 }
    }

    fn barn(&mut self) {
        let (x0, x1, z0, z1) = (10.0f32, 22.0f32, -34.0f32, -24.0f32);
        let (gmin, _gmax) = Self::ground_under(Vec2::new(x0, z0), Vec2::new(x1, z1));
        let foot = gmin - 0.6;
        let eave = gmin + 4.4;
        let ridge = eave + 3.4;
        let t = 0.12;
        let grey = srgb(0.56, 0.53, 0.49);
        // missing boards: tall thin gaps
        let gaps = |s: &mut Self, a: f32, b: f32, n: usize| -> Vec<[f32; 4]> {
            (0..n)
                .map(|_| {
                    let u = s.range(a + 0.4, b - 0.6);
                    let w = s.range(0.18, 0.45);
                    [u, u + w, gmin + s.range(0.0, 1.6), eave - s.range(0.0, 1.2)]
                })
                .collect()
        };
        let mut south = gaps(self, x0, x1, 3);
        let door = [13.4, 18.6, foot, gmin + 3.8];
        south.push(door);
        let north = gaps(self, x0, x1, 5);
        let mut east = gaps(self, z0, z1, 3);
        east.push([-30.5, -28.5, gmin, gmin + 2.4]);
        let west = gaps(self, z0, z1, 4);
        self.wall(WOOD_V, grey, true, z1 - t * 0.5, x0, x1, foot, eave, t, &south);
        self.wall(WOOD_V, grey, true, z0 + t * 0.5, x0, x1, foot, eave, t, &north);
        self.wall(WOOD_V, grey, false, x1 - t * 0.5, z0 + t, z1 - t, foot, eave, t, &east);
        self.wall(WOOD_V, grey, false, x0 + t * 0.5, z0 + t, z1 - t, foot, eave, t, &west);
        self.gable(WOOD_V, grey, false, x0 + t * 0.5, z0, z1, eave, ridge, t);
        self.gable(WOOD_V, grey, false, x1 - t * 0.5, z0, z1, eave, ridge, t);
        // a small door on the east side, into the lean-to
        self.door(false, x1 - t * 0.5, 1.0, [-30.5, -28.5, gmin, gmin + 2.4], -1.0, grey * 0.8, grey * 0.7);

        // one big door fallen against the wall, the other gone
        let leaf = Quat::from_rotation_x(-0.32);
        let c = Vec3::new(20.4, gmin + 1.75, z1 + 0.62);
        self.obox(WOOD_V, c, [leaf * Vec3::X, leaf * Vec3::Y, leaf * Vec3::Z], Vec3::new(1.3, 1.85, 0.05), grey * 0.9);
        self.beam(WOOD_H, Vec3::new(13.4, gmin + 3.85, z1 + 0.1), Vec3::new(18.6, gmin + 3.85, z1 + 0.1), 0.14, 0.1, Vec3::Y, grey * 0.7);

        let tin = srgb(0.58, 0.58, 0.56);
        self.roof(METAL, tin, Vec2::new(x0, z0), Vec2::new(x1, z1), eave, ridge, false, 0.35, &[(true, 9), (false, 3)], 0.2);

        // inside: a loft over the west end, posts holding it
        let loft = eave - 1.4;
        self.solid(WOOD_H, Vec3::new(x0 + t, loft - 0.15, z0 + t), Vec3::new(x0 + 4.0, loft, z1 - t), srgb(0.42, 0.36, 0.28));
        for z in [z0 + 2.5, z1 - 2.5] {
            self.solid(WOOD_H, Vec3::new(x0 + 3.85, foot, z - 0.1), Vec3::new(x0 + 4.05, loft, z + 0.1), grey * 0.8);
        }
        // old hay, gone grey-gold, under the loft
        for _ in 0..6 {
            let c = Vec3::new(self.range(x0 + 0.8, x0 + 3.3), gmin + 0.2, self.range(z0 + 1.0, z1 - 1.0));
            let col = self.tint(srgb(0.62, 0.52, 0.28), 0.25);
            self.blob(PLAIN, c, Vec3::new(1.0, 0.55, 0.9), 8, 5, col, c - Vec3::Y, 0.3, 0.6);
        }

        // the lean-to on the east side, half down
        let lx = x1 + 4.0;
        for (z, h, ok) in [(z0 + 0.6, 2.4, true), (z0 + 4.5, 2.4, true), (z1 - 1.6, 1.3, false)] {
            let g = terrain::height(Vec2::new(lx, z));
            let up = if ok { Vec3::Y } else { Vec3::new(0.25, 1.0, 0.1).normalize() };
            self.cylinder(PLAIN, Vec3::new(lx, g - 0.3, z), up, 0.1, 0.09, h + 0.3, 6, srgb(0.36, 0.32, 0.27), true);
        }
        let a = Vec3::new(x1 + 0.1, eave - 0.9, z0 - 0.2);
        let b = Vec3::new(x1 + 0.1, eave - 0.9, z1 - 0.8);
        let da = Vec3::new(lx + 0.4, terrain::height(Vec2::new(lx, z0)) + 2.2, z0 - 0.2);
        let db = Vec3::new(lx + 0.4, terrain::height(Vec2::new(lx, z1)) + 0.8, z1 - 0.8);
        let n = 6;
        for i in 0..n {
            let k0 = i as f32 / n as f32;
            let k1 = (i + 1) as f32 / n as f32;
            let top = a.lerp(b, (k0 + k1) * 0.5);
            let low = da.lerp(db, (k0 + k1) * 0.5);
            let across = (b - a).normalize();
            let col = self.tint(tin, 0.2);
            let d = (low - top).normalize();
            let normal = d.cross(across).normalize();
            let normal = if normal.y < 0.0 { -normal } else { normal };
            let len = (low - top).length() + 0.3;
            self.obox(METAL, top + d * len * 0.5, [d, normal, across], Vec3::new(len * 0.5, 0.03, (b - a).length() / n as f32 * 0.5 - 0.01), col);
        }

        self.shade_boxes.push(Aabb::new(Vec3::new(x0, foot, z0), Vec3::new(x1, eave, z1)));
        self.shade_boxes.push(Aabb::new(Vec3::new(x0, eave, z0 + 1.0), Vec3::new(x1, eave + 1.8, z1 - 1.0)));
        self.clear.push((Vec2::new(x0, z0), Vec2::new(x1, z1)));
        self.indoor.push(Aabb::new(Vec3::new(x0 + t - 0.02, foot, z0 + t - 0.02), Vec3::new(x1 - t + 0.02, ridge, z1 - t + 0.02)));
    }

    fn silo(&mut self) {
        let c = Vec2::new(5.0, -30.0);
        let r = 2.3;
        let g = terrain::height(c);
        let h = 11.0;
        let concrete = srgb(0.66, 0.65, 0.62);
        self.cylinder(PLASTER, Vec3::new(c.x, g - 0.6, c.y), Vec3::Y, r, r, h + 0.6, 24, concrete, false);
        let top = Vec3::new(c.x, g + h, c.y);
        self.blob(METAL, top, Vec3::new(r + 0.12, 1.4, r + 0.12), 20, 10, srgb(0.50, 0.36, 0.26), top - Vec3::Y, 0.02, 0.25);
        // hoops round it, gone to rust
        for k in 1..6 {
            let y = g + k as f32 * 1.9;
            self.cylinder(PLAIN, Vec3::new(c.x, y, c.y), Vec3::Y, r + 0.04, r + 0.04, 0.08, 24, srgb(0.38, 0.20, 0.10), false);
        }
        // a chute down the side
        for k in 0..9 {
            let y = g + 0.3 + k as f32 * 1.15;
            self.abox(PLAIN, Vec3::new(c.x + r - 0.1, y, c.y - 0.35), Vec3::new(c.x + r + 0.35, y + 0.08, c.y + 0.35), srgb(0.30, 0.18, 0.10));
        }
        let s = r * 0.8;
        self.solids.push(Aabb::new(Vec3::new(c.x - s, g - 1.0, c.y - s), Vec3::new(c.x + s, g + h, c.y + s)));
        self.shade_boxes.push(Aabb::new(Vec3::new(c.x - s, g - 1.0, c.y - s), Vec3::new(c.x + s, g + h + 1.0, c.y + s)));
        self.clear.push((c - r, c + r));
    }

    fn shed(&mut self) {
        let (x0, x1, z0, z1) = (14.0f32, 19.0f32, -9.0f32, -4.0f32);
        let (gmin, gmax) = Self::ground_under(Vec2::new(x0, z0), Vec2::new(x1, z1));
        let foot = gmin - 0.4;
        let eave = gmax + 2.5;
        let ridge = eave + 1.2;
        let t = 0.2;
        let block = srgb(0.62, 0.61, 0.58);
        let door = [-7.0, -5.8, foot, gmax + 2.05];
        self.wall(BLOCK, block, false, x0 + t * 0.5, z0, z1, foot, eave, t, &[door]);
        self.wall(BLOCK, block, false, x1 - t * 0.5, z0, z1, foot, eave, t, &[]);
        let win = [15.8, 17.0, gmax + 1.0, gmax + 1.9];
        self.wall(BLOCK, block, true, z1 - t * 0.5, x0 + t, x1 - t, foot, eave, t, &[win]);
        self.wall(BLOCK, block, true, z0 + t * 0.5, x0 + t, x1 - t, foot, eave, t, &[]);
        self.window(true, z1 - t * 0.5, 1.0, t, win, Pane::Boarded, srgb(0.5, 0.48, 0.44));
        self.gable(BLOCK, block, true, z0 + t * 0.5, x0, x1, eave, ridge, t);
        self.gable(BLOCK, block, true, z1 - t * 0.5, x0, x1, eave, ridge, t);
        self.door(false, x0 + t * 0.5, -1.0, door, 0.4, srgb(0.44, 0.42, 0.38), srgb(0.5, 0.48, 0.44));
        self.roof(METAL, srgb(0.56, 0.56, 0.55), Vec2::new(x0, z0), Vec2::new(x1, z1), eave, ridge, true, 0.3, &[], 0.3);
        self.abox(PLAIN, Vec3::new(x0 + t, gmax - 0.1, z0 + t), Vec3::new(x1 - t, gmax + 0.02, z1 - t), srgb(0.30, 0.27, 0.22));
        self.solids.push(Aabb::new(Vec3::new(x0 + t, gmin - 0.5, z0 + t), Vec3::new(x1 - t, gmax + 0.02, z1 - t)));
        self.shade_boxes.push(Aabb::new(Vec3::new(x0, foot, z0), Vec3::new(x1, ridge - 0.4, z1)));
        self.clear.push((Vec2::new(x0, z0), Vec2::new(x1, z1)));
        self.indoor.push(Aabb::new(Vec3::new(x0 + t - 0.02, foot, z0 + t - 0.02), Vec3::new(x1 - t + 0.02, ridge, z1 - t + 0.02)));
    }

    /// Odds and ends left lying about.
    fn clutter(&mut self) {
        // rusting drums by the shed
        for (p, tip) in [(Vec2::new(20.0, -5.0), false), (Vec2::new(20.7, -4.2), false), (Vec2::new(20.2, -6.6), true)] {
            let g = terrain::height(p);
            let col = self.tint(srgb(0.42, 0.22, 0.12), 0.3);
            if tip {
                self.cylinder(PLAIN, Vec3::new(p.x - 0.45, g + 0.3, p.y), Vec3::new(1.0, 0.0, 0.2).normalize(), 0.3, 0.3, 0.9, 12, col, true);
            } else {
                self.cylinder(PLAIN, Vec3::new(p.x, g - 0.05, p.y), Vec3::Y, 0.3, 0.3, 0.92, 12, col, true);
                self.solids.push(Aabb::new(Vec3::new(p.x - 0.3, g - 0.1, p.y - 0.3), Vec3::new(p.x + 0.3, g + 0.87, p.y + 0.3)));
            }
        }
        // a heap of old boards against the barn
        for k in 0..7 {
            let g = terrain::height(Vec2::new(9.0, -27.0));
            let a = Vec3::new(9.2 + self.range(-0.2, 0.2), g + 0.05 + k as f32 * 0.05, -29.0 + self.range(-0.3, 0.3));
            let b = a + Vec3::new(self.range(-0.5, 0.5), 0.0, 3.2);
            let col = self.tint(srgb(0.48, 0.44, 0.38), 0.3);
            self.beam(WOOD_H, a, b, 0.2, 0.03, Vec3::Y, col);
        }
        // a water trough by the paddock
        let p = Vec2::new(10.0, 9.0);
        let g = terrain::height(p);
        self.abox(BLOCK, Vec3::new(p.x - 1.0, g - 0.2, p.y - 0.35), Vec3::new(p.x + 1.0, g + 0.55, p.y + 0.35), srgb(0.6, 0.59, 0.56));
        self.abox(PLAIN, Vec3::new(p.x - 0.9, g + 0.52, p.y - 0.25), Vec3::new(p.x + 0.9, g + 0.56, p.y + 0.25), srgb(0.10, 0.12, 0.08));
    }

    fn build() -> Farm {
        let mut f = Farm {
            geo: vec![Geo::default(); KINDS],
            solids: vec![],
            shade_boxes: vec![],
            shade_balls: vec![],
            clear: vec![],
            indoor: vec![],
            tracks: vec![],
            paths: vec![],
            house: House { ground: 0.0, upper: 0.0 },
            seed: 0x5eed_f00d,
        };
        f.house = f.house();
        f.barn();
        f.silo();
        f.shed();
        f.clutter();

        // the track in from the east, and its spur to the barn
        f.tracks.push(vec![Vec2::new(240.0, 14.0), Vec2::new(120.0, 8.0), Vec2::new(60.0, 3.5), Vec2::new(25.0, 1.4), Vec2::new(6.0, 0.6), Vec2::new(2.2, 0.6)]);
        f.tracks.push(vec![Vec2::new(25.0, 1.4), Vec2::new(22.5, -10.0), Vec2::new(17.0, -23.5)]);

        // the yard fence round the house, open to the river at the back
        f.fence(&[Vec2::new(2.0, -0.7), Vec2::new(2.0, -11.0), Vec2::new(-17.0, -11.0), Vec2::new(-17.0, -4.0)], 0.6);
        f.fence(&[Vec2::new(-17.0, 6.0), Vec2::new(-17.0, 12.0), Vec2::new(2.0, 12.0), Vec2::new(2.0, 2.0)], 0.6);
        // a gate leaf off its top hinge
        let g = terrain::height(Vec2::new(2.0, 2.0));
        let hinge = Vec3::new(2.0, g, 2.0);
        let open = Vec3::new(0.55, -0.1, 0.83).normalize();
        for h in [0.35, 0.75, 1.1] {
            let sag = h * 0.35;
            let a = hinge + Vec3::Y * h;
            let b = a + open * 2.4 - Vec3::Y * sag;
            f.beam(PAINTED, a, b, 0.13, 0.03, Vec3::Y, srgb(0.82, 0.81, 0.76));
        }
        f.beam(PAINTED, hinge + Vec3::Y * 0.35 + open * 2.3 - Vec3::Y * 0.12, hinge + Vec3::Y * 1.1, 0.12, 0.03, Vec3::Y, srgb(0.82, 0.81, 0.76));
        // the paddock across the track, mostly given up
        f.fence(&[Vec2::new(5.0, 4.0), Vec2::new(30.0, 4.5), Vec2::new(62.0, 6.5), Vec2::new(64.0, 44.0), Vec2::new(8.0, 42.0), Vec2::new(5.0, 14.0)], 1.0);
        // and along the track's north side toward the barn
        f.fence(&[Vec2::new(28.0, -1.8), Vec2::new(60.0, -0.5), Vec2::new(95.0, 1.5)], 0.9);

        // trees: by the water, behind the house, over the yard
        for (p, s) in [
            (Vec2::new(-21.5, -16.0), 1.25),
            (Vec2::new(-19.5, 17.0), 1.1),
            (Vec2::new(-41.0, 4.0), 1.3),
            (Vec2::new(-43.0, -24.0), 1.15),
            (Vec2::new(-15.0, -21.0), 0.95),
            (Vec2::new(-36.0, 30.0), 1.2),
            (Vec2::new(32.0, 32.0), 1.1),
            (Vec2::new(-19.0, 33.0), 1.0),
            (Vec2::new(-2.0, -26.0), 0.9),
            (Vec2::new(40.0, -24.0), 1.2),
            (Vec2::new(-46.0, -52.0), 1.3),
            (Vec2::new(-20.0, -45.0), 1.1),
        ] {
            f.tree(p, s);
        }
        // overgrown bushes against the house front and along the fence
        for (p, s) in [
            (Vec2::new(-3.9, -3.6), 1.0),
            (Vec2::new(-4.0, 3.7), 1.2),
            (Vec2::new(-3.5, -1.3), 0.7),
            (Vec2::new(-12.8, -4.0), 1.1),
            (Vec2::new(-16.4, -9.8), 1.4),
            (Vec2::new(-14.0, 11.0), 1.2),
            (Vec2::new(1.2, -9.0), 1.0),
            (Vec2::new(-6.0, 11.4), 0.9),
            (Vec2::new(22.6, -22.6), 1.1),
            (Vec2::new(-23.0, -4.0), 1.3),
            (Vec2::new(-21.0, 8.0), 1.1),
            (Vec2::new(10.0, -23.0), 1.0),
        ] {
            f.bush(p, s);
        }
        // ivy along the yard fence's north run
        for _ in 0..30 {
            let x = f.range(-16.0, -4.0);
            let g = terrain::height(Vec2::new(x, -11.0));
            let c = Vec3::new(x, g + f.range(0.2, 1.1), -11.0 + f.range(-0.2, 0.2));
            let col = f.leaf_colour(0.5);
            let r = Vec3::new(f.range(0.4, 0.8), f.range(0.3, 0.5), 0.3);
            f.blob(PLAIN, c, r, 7, 5, col, c - Vec3::Y * 0.5, 0.35, 0.5);
        }
        f
    }

    // ---- what the rest of the world asks ----------------------------------

    /// Is this spot under a building or on the track (no rocks there)?
    pub fn occupied(&self, p: Vec2) -> bool {
        self.clear.iter().any(|(lo, hi)| p.cmpge(*lo - 1.0).all() && p.cmple(*hi + 1.0).all())
            || self.tracks.iter().any(|t| t.windows(2).any(|w| seg_dist(p, w[0], w[1]) < 3.0))
    }

    /// The highest thing underfoot the player could be standing on.
    pub fn floor_at(&self, p: Vec2, feet: f32) -> f32 {
        let mut g = terrain::height(p);
        for s in &self.solids {
            if s.max.y <= feet + STEP && p.x > s.min.x - 0.12 && p.x < s.max.x + 0.12 && p.y > s.min.z - 0.12 && p.y < s.max.z + 0.12 {
                g = g.max(s.max.y);
            }
        }
        g
    }

    /// Push a body out of whatever it has walked into.
    pub fn push_out(&self, mut p: Vec2, feet: f32) -> Vec2 {
        for _ in 0..3 {
            for s in &self.solids {
                if s.max.y <= feet + STEP || s.min.y >= feet + TALL {
                    continue;
                }
                let lo = s.min.xz() - BODY;
                let hi = s.max.xz() + BODY;
                if p.x <= lo.x || p.x >= hi.x || p.y <= lo.y || p.y >= hi.y {
                    continue;
                }
                let pushes = [(p.x - lo.x, Vec2::new(lo.x, p.y)), (hi.x - p.x, Vec2::new(hi.x, p.y)), (p.y - lo.y, Vec2::new(p.x, lo.y)), (hi.y - p.y, Vec2::new(p.x, hi.y))];
                p = pushes.iter().min_by(|a, b| a.0.total_cmp(&b.0)).unwrap().1;
            }
        }
        p
    }

    /// The farm, as WGSL functions for the GPU's side of the world.
    pub fn wgsl(&self) -> String {
        let v2 = |v: Vec2| format!("vec2<f32>({:.3}, {:.3})", v.x, v.y);
        let v3 = |v: Vec3| format!("vec3<f32>({:.3}, {:.3}, {:.3})", v.x, v.y, v.z);
        let mut s = String::from("\n// ---- generated by farm.rs ----\n");
        s += "fn farm_clear(p: vec2<f32>) -> f32 {\n    var c = 1.0;\n";
        for (lo, hi) in &self.clear {
            let _ = writeln!(s, "    c = min(c, rect_out(p, {}, {}));", v2(*lo - 0.2), v2(*hi + 0.2));
        }
        s += "    return c;\n}\n";
        for (name, lines) in [("track_dist", &self.tracks), ("path_dist", &self.paths)] {
            let _ = writeln!(s, "fn {name}(p: vec2<f32>) -> f32 {{\n    var d = 1e6;");
            for l in lines.iter() {
                for w in l.windows(2) {
                    let _ = writeln!(s, "    d = min(d, seg_dist(p, {}, {}));", v2(w[0]), v2(w[1]));
                }
            }
            s += "    return d;\n}\n";
        }
        s += "fn farm_sun(o: vec3<f32>, d: vec3<f32>) -> f32 {\n    var s = 1.0;\n";
        for b in &self.shade_boxes {
            let _ = writeln!(s, "    s = min(s, box_shade(o, d, {}, {}));", v3(b.min), v3(b.max));
        }
        for b in &self.shade_balls {
            let _ = writeln!(s, "    s = min(s, ball_shade(o, d, {}, {:.3}));", v3(b.truncate()), b.w);
        }
        s += "    return s;\n}\n";
        s += "fn farm_indoor(p: vec3<f32>) -> f32 {\n";
        for b in &self.indoor {
            let _ = writeln!(s, "    if all(p > {}) && all(p < {}) {{ return 1.0; }}", v3(b.min), v3(b.max));
        }
        s += "    return 0.0;\n}\n";
        s
    }
}

pub fn seg_dist(p: Vec2, a: Vec2, b: Vec2) -> f32 {
    let ab = b - a;
    let t = ((p - a).dot(ab) / ab.length_squared()).clamp(0.0, 1.0);
    p.distance(a + ab * t)
}

// ---------------------------------------------------------------------------
// Materials
// ---------------------------------------------------------------------------

const WEATHERED_SHADER: Handle<Shader> = uuid_handle!("5f0c3a64-0b0e-4c1e-9d0e-6a3f2b8c1d06");
const WATER_SHADER: Handle<Shader> = uuid_handle!("5f0c3a64-0b0e-4c1e-9d0e-6a3f2b8c1d07");

/// Bevy's standard material, painted with the wear of a surface kind.
pub type Weathered = ExtendedMaterial<StandardMaterial, Wear>;

#[derive(Asset, AsBindGroup, Reflect, Debug, Clone)]
pub struct Wear {
    /// kind (x)
    #[uniform(100)]
    pub kind: Vec4,
}

impl MaterialExtension for Wear {
    fn fragment_shader() -> ShaderRef {
        WEATHERED_SHADER.into()
    }
}

/// The river: dark water, rippled downstream, with the sky in it.
pub type Water = ExtendedMaterial<StandardMaterial, Ripples>;

#[derive(Asset, AsBindGroup, Reflect, Debug, Clone)]
pub struct Ripples {
    /// the sky's horizon and zenith, as seen
    #[uniform(100)]
    pub horizon: Vec4,
    #[uniform(100)]
    pub zenith: Vec4,
}

impl MaterialExtension for Ripples {
    fn fragment_shader() -> ShaderRef {
        WATER_SHADER.into()
    }
}

/// The water surface: a strip following the river, a little wider than it.
fn river_mesh() -> Mesh {
    let mut pos = vec![];
    let mut idx = vec![];
    let (z0, z1, step) = (-700.0f32, 700.0f32, 1.5f32);
    let n = ((z1 - z0) / step) as u32;
    for i in 0..=n {
        let z = z0 + i as f32 * step;
        let x = terrain::river_x(z);
        let w = RIVER_HALF + 2.0;
        pos.push([x - w, WATER_Y, z]);
        pos.push([x + w, WATER_Y, z]);
        if i < n {
            let b = i * 2;
            idx.extend([b, b + 2, b + 1, b + 1, b + 2, b + 3]);
        }
    }
    let nrm = vec![[0.0, 1.0, 0.0]; pos.len()];
    Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::RENDER_WORLD)
        .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, pos)
        .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, nrm)
        .with_inserted_indices(Indices::U32(idx))
}

fn spawn_farm(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut weathered: ResMut<Assets<Weathered>>,
    mut waters: ResMut<Assets<Water>>,
    look: Res<Look>,
) {
    let farm = farm();
    for (kind, geo) in farm.geo.iter().enumerate() {
        if geo.idx.is_empty() {
            continue;
        }
        let material = weathered.add(ExtendedMaterial {
            base: StandardMaterial { perceptual_roughness: 0.9, reflectance: 0.3, ..default() },
            extension: Wear { kind: Vec4::new(kind as f32, 0.0, 0.0, 0.0) },
        });
        commands.spawn((Mesh3d(meshes.add(geo.mesh())), MeshMaterial3d(material), Transform::default()));
    }
    let lin = |c: Color| Vec4::from_array(c.to_linear().to_f32_array());
    let water = waters.add(ExtendedMaterial {
        base: StandardMaterial { base_color: Color::srgb(0.06, 0.09, 0.07), perceptual_roughness: 0.08, reflectance: 0.5, ..default() },
        extension: Ripples { horizon: lin(look.fog), zenith: lin(look.zenith) },
    });
    commands.spawn((Mesh3d(meshes.add(river_mesh())), MeshMaterial3d(water), Transform::default(), NotShadowCaster));
}

pub struct FarmPlugin;

impl Plugin for FarmPlugin {
    fn build(&self, app: &mut App) {
        let mut shaders = app.world_mut().resource_mut::<Assets<Shader>>();
        let _ = shaders.insert(&WEATHERED_SHADER, world_shader(include_str!("weathered.wesl"), "weathered.wesl"));
        let _ = shaders.insert(&WATER_SHADER, world_shader(include_str!("water.wesl"), "water.wesl"));
        app.add_plugins((MaterialPlugin::<Weathered>::default(), MaterialPlugin::<Water>::default())).add_systems(Startup, spawn_farm);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Walk a body along a line of points the way the game does, and say where it ends up.
    fn walk(path: &[Vec2], start_feet: f32) -> (Vec2, f32) {
        let farm = farm();
        let mut p = path[0];
        let mut feet = start_feet;
        for w in path.windows(2) {
            let n = ((w[1] - w[0]).length() / 0.05).ceil() as usize;
            for _ in 0..n {
                let to = w[1] - p;
                let step = to.normalize_or_zero() * to.length().min(0.05);
                p = farm.push_out(p + step, feet);
                // settle fast, like the game's smoothing does over a few frames
                let floor = farm.floor_at(p, feet);
                feet += (floor - feet) * 0.6;
            }
        }
        (p, feet)
    }

    #[test]
    fn in_the_door_and_up_the_stairs() {
        let h = farm().house;
        let outside = Vec2::new(3.0, 0.9);
        let g = terrain::height(outside);
        // through the front door into the south room
        let (p, feet) = walk(&[outside, Vec2::new(-4.0, 0.9), Vec2::new(-6.5, 0.9), Vec2::new(-8.0, 2.5)], g);
        assert!(p.distance(Vec2::new(-8.0, 2.5)) < 0.1, "stuck at {p} going in");
        assert!((feet - h.ground).abs() < 0.05, "feet {feet}, floor {}", h.ground);
        // to the foot of the stairs and up them, northward along the back wall
        let (p, feet) = walk(&[Vec2::new(-8.0, 2.5), Vec2::new(-11.2, 4.7), Vec2::new(-11.2, 0.6), Vec2::new(-8.0, -2.0)], h.ground);
        assert!(p.distance(Vec2::new(-8.0, -2.0)) < 0.1, "stuck at {p} going up");
        assert!((feet - h.upper).abs() < 0.05, "feet {feet}, upper floor {}", h.upper);
    }

    #[test]
    fn walls_stop_you() {
        let p0 = Vec2::new(-3.0, -3.0);
        let g = terrain::height(p0);
        // straight at the front wall beside the door
        let (p, _) = walk(&[p0, Vec2::new(-9.0, -3.0)], g);
        assert!(p.x > -5.0, "walked through the wall to {p}");
    }
}
