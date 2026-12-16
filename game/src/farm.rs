//! The farm: what's left of it. A white board fence gone to ruin round an
//! empty yard and a paddock, a dirt track in from the east, and the river.
//! The land is yours to till and plant (see `crops.rs`).
//!
//! Things are built here from boxes, posts and lumpy blobs into one mesh per
//! surface kind, each drawn with the `Weathered` material (`weathered.wesl`),
//! which paints peeling paint, grain and damp onto them procedurally. The
//! crops are built with the same `Builder`.
//!
//! The layout also tells the GPU's side of the world where the track runs,
//! as generated WGSL (`track_dist`), so the grass wears away along it.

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
// Surface kinds (numbered as in weathered.wesl)
// ---------------------------------------------------------------------------

pub const PAINTED: usize = 4;
pub const PLAIN: usize = 8;
pub const BARK: usize = 9;
pub const LEAVES: usize = 10;
/// Single leaves, drawn with their own material (`foliage.wesl`), which sways them.
pub const FOLIAGE: usize = 11;
pub const KINDS: usize = 12;

/// Leaves per square metre of clump surface.
const LEAF_DENSITY: f32 = 26.0;

pub fn srgb(r: f32, g: f32, b: f32) -> Vec3 {
    Vec3::new(r, g, b).powf(2.2)
}

// ---------------------------------------------------------------------------
// Geometry
// ---------------------------------------------------------------------------

#[derive(Default, Clone)]
pub struct Geo {
    pos: Vec<Vec3>,
    nrm: Vec<Vec3>,
    col: Vec<Vec3>,
    idx: Vec<u32>,
    /// only for foliage: how freely each leaf moves, and its phase (+2 at the leaf's far end)
    uv: Vec<Vec2>,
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
    pub fn mesh(&self) -> Mesh {
        let mut idx = self.idx.clone();
        for t in idx.chunks_exact_mut(3) {
            let (a, b, c) = (self.pos[t[0] as usize], self.pos[t[1] as usize], self.pos[t[2] as usize]);
            let n = self.nrm[t[0] as usize] + self.nrm[t[1] as usize] + self.nrm[t[2] as usize];
            if (b - a).cross(c - a).dot(n) < 0.0 {
                t.swap(1, 2);
            }
        }
        let col: Vec<[f32; 4]> = self.col.iter().map(|c| c.extend(1.0).to_array()).collect();
        let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::RENDER_WORLD)
            .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, self.pos.iter().map(|p| p.to_array()).collect::<Vec<_>>())
            .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, self.nrm.iter().map(|p| p.to_array()).collect::<Vec<_>>())
            .with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, col)
            .with_inserted_indices(Indices::U32(idx));
        if !self.uv.is_empty() && self.uv.len() == self.pos.len() {
            mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, self.uv.iter().map(|p| p.to_array()).collect::<Vec<_>>());
        }
        mesh
    }
}

/// Builds geometry into one mesh per surface kind, with its own dice.
pub struct Builder {
    pub geo: Vec<Geo>,
    seed: u32,
    /// the size of the tree being built, 1 for a great old oak
    scale: f32,
    /// each tree's own bark, leaf masses and leaves, kept apart from the
    /// rest so a tree out of view (or out of a shadow's reach) isn't drawn
    pub trees: Vec<[Geo; 3]>,
}

impl Builder {
    pub fn new(seed: u32) -> Self {
        Builder { geo: vec![Geo::default(); KINDS], seed: pcg(seed ^ 0x5eed_f00d), scale: 1.0, trees: vec![] }
    }

    pub fn rnd(&mut self) -> f32 {
        self.seed = pcg(self.seed);
        (self.seed >> 8) as f32 / 16777216.0
    }

    pub fn range(&mut self, a: f32, b: f32) -> f32 {
        a + (b - a) * self.rnd()
    }

    /// A colour nudged lighter or darker, and a touch warmer or cooler.
    pub fn tint(&mut self, c: Vec3, amt: f32) -> Vec3 {
        let k = 1.0 + amt * (self.rnd() - 0.5);
        let warm = 1.0 + 0.3 * amt * (self.rnd() - 0.5);
        c * k * Vec3::new(warm, 1.0, 2.0 - warm)
    }

    // ---- primitives -------------------------------------------------------

    /// A box with its own axes and half sizes.
    pub fn obox(&mut self, kind: usize, c: Vec3, ax: [Vec3; 3], h: Vec3, col: Vec3) {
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


    /// A box the player bumps into and can stand on.
    /// A box between two points, `w` wide across and `t` thick, its width
    /// turned toward `up` as far as it can be.
    pub fn beam(&mut self, kind: usize, a: Vec3, b: Vec3, w: f32, t: f32, up: Vec3, col: Vec3) {
        let along = (b - a).normalize();
        let side = along.cross(up).normalize_or(along.any_orthonormal_vector());
        let up = side.cross(along);
        self.obox(kind, (a + b) * 0.5, [along, up, side], Vec3::new((b - a).length() * 0.5, w * 0.5, t * 0.5), col);
    }

    /// A round post or trunk from `base` along `axis`, narrowing from r0 to r1.
    #[allow(clippy::too_many_arguments)]
    pub fn cylinder(&mut self, kind: usize, base: Vec3, axis: Vec3, r0: f32, r1: f32, len: f32, sides: u32, col: Vec3, cap: bool) {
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
    pub fn blob(&mut self, kind: usize, centre: Vec3, radius: Vec3, sectors: u32, stacks: u32, colour: Vec3, mass: Vec3, lump: f32, speckle: f32) {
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

    /// A leaf (or petal): a curved blade from `base` along `dir`, its face
    /// toward `up`, rising then drooping, widest past its middle, both sides drawn.
    #[allow(clippy::too_many_arguments)]
    pub fn leaf(&mut self, base: Vec3, dir: Vec3, up: Vec3, len: f32, width: f32, rise: f32, droop: f32, root: Vec3, tip: Vec3) {
        let side = dir.cross(up).normalize();
        let up = side.cross(dir).normalize();
        let rows = 6;
        let at = |t: f32| base + dir * len * t + up * len * (rise * t - droop * t * t);
        let mut pts = vec![];
        for i in 0..=rows {
            let t = i as f32 / rows as f32;
            let w = width * 0.5 * (std::f32::consts::PI * t.powf(0.8)).sin().max(0.0);
            let c = at(t);
            let ahead = (at((t + 0.05).min(1.0)) - at((t - 0.05).max(0.0))).normalize();
            // a little cupped along the midrib
            let n = side.cross(ahead).normalize();
            let col = root.lerp(tip, t);
            pts.push((c - side * w + n * w * 0.25, c + side * w + n * w * 0.25, c, n, col));
        }
        let g = &mut self.geo[PLAIN];
        for face in [1.0f32, -1.0] {
            for i in 0..rows {
                let (a0, a1, m0, n0, c0) = pts[i];
                let (b0, b1, m1, n1, _) = pts[i + 1];
                let lift = n0 * 0.002 * face;
                g.quad([a0 + lift, m0 + lift, m1 + lift, b0 + lift], [n0 * face, n0 * face, n1 * face, n1 * face], c0);
                g.quad([m0 + lift, a1 + lift, b1 + lift, m1 + lift], [n0 * face, n0 * face, n1 * face, n1 * face], c0);
            }
        }
    }



    // ---- the oak ------------------------------------------------------------

    /// A tube along a line of (centre, radius): trunk, limb, twig or root.
    /// Lumpy, with furrows running along it, a flared foot if `flare` is
    /// set, moss on its upper sides and near the ground.
    #[allow(clippy::too_many_arguments)]
    pub fn tube(&mut self, pts: &[(Vec3, f32)], sides: u32, col: Vec3, gnarl: f32, flare: f32, cap: bool) {
        let n = pts.len();
        if n < 2 {
            return;
        }
        let ph: Vec<f32> = (0..4).map(|_| self.range(0.0, 6.283)).collect();
        // furrows: more of them round a thicker stem
        let k = (pts[0].1 * 10.0).round().clamp(3.0, 15.0);
        let tan: Vec<Vec3> = (0..n).map(|i| (pts[(i + 1).min(n - 1)].0 - pts[i.saturating_sub(1)].0).normalize_or(Vec3::Y)).collect();
        let mut x = tan[0].any_orthonormal_vector();
        let mut s = 0.0;
        let base_y = pts[0].0.y;
        let row = sides as usize + 1;
        let mut grid: Vec<(Vec3, Vec3, f32)> = Vec::with_capacity(n * row);
        for i in 0..n {
            if i > 0 {
                s += pts[i].0.distance(pts[i - 1].0);
            }
            let t = tan[i];
            x = (x - t * x.dot(t)).normalize_or(t.any_orthonormal_vector());
            let y = t.cross(x);
            let h = pts[i].0.y - base_y;
            for j in 0..=sides {
                let th = std::f32::consts::TAU * j as f32 / sides as f32;
                let d = x * th.cos() + y * th.sin();
                let ridge = (k * th + ph[2] + 0.1 * s).sin().abs().sqrt();
                let lump = 0.5 * (3.0 * th + ph[0] + 0.35 * s).sin() + 0.3 * (2.0 * th + ph[1] - 0.5 * s).sin();
                let fl = flare * (0.5 + 0.5 * (5.0 * th + ph[3]).cos()).powi(2) * (-h / 1.1).exp();
                let r = pts[i].1 * (1.0 + gnarl * lump + 0.08 * (ridge - 0.7) + fl);
                grid.push((pts[i].0 + d * r, d, ridge));
            }
        }
        let moss = srgb(0.30, 0.46, 0.10);
        let mut verts = Vec::with_capacity(grid.len());
        for i in 0..n {
            for j in 0..row {
                let jp = if j + 1 == row { 1 } else { j + 1 };
                let jm = if j == 0 { row - 2 } else { j - 1 };
                let around = grid[i * row + jp].0 - grid[i * row + jm].0;
                let along = grid[(i + 1).min(n - 1) * row + j].0 - grid[i.saturating_sub(1) * row + j].0;
                let (p, d, ridge) = grid[i * row + j];
                // normals from the surface itself, so the furrows catch the light
                let mut nn = around.cross(along).normalize_or(d);
                if nn.dot(d) < 0.0 {
                    nn = -nn;
                }
                let above = p.y - terrain::height(p.xz());
                let mut c = self.tint(col, 0.25) * (0.5 + 0.5 * ridge);
                let patchy = terrain::vnoise(Vec2::new(p.x + p.y, p.z - p.y) * 0.9, 121) * 0.5 + 0.5;
                let m = (0.7 * smoothstep(0.45, 0.9, nn.y) + 0.4 * (1.0 - smoothstep(0.0, 0.9, above))) * smoothstep(0.25, 0.7, patchy);
                c = c.lerp(self.tint(moss, 0.4) * (0.7 + 0.3 * ridge), m.min(0.75));
                verts.push((p, nn, c));
            }
        }
        let g = &mut self.geo[BARK];
        let b0 = g.pos.len() as u32;
        for (p, nn, c) in verts {
            g.pos.push(p);
            g.nrm.push(nn);
            g.col.push(c);
        }
        for i in 0..n - 1 {
            for j in 0..sides as usize {
                let a = b0 + (i * row + j) as u32;
                let b = a + row as u32;
                g.idx.extend([a, b, a + 1, a + 1, b, b + 1]);
            }
        }
        if cap {
            // the broken or sawn end: pale, split wood
            let (end, t) = (pts[n - 1].0, tan[n - 1]);
            let wood = srgb(0.56, 0.47, 0.35);
            for j in 0..sides as usize {
                let (a, b) = (grid[(n - 1) * row + j].0, grid[(n - 1) * row + j + 1].0);
                g.tri([end + t * pts[n - 1].1 * 0.15, a, b], t, wood);
            }
        }
    }

    /// One limb of the oak and all that grows from it. Each step it wanders
    /// (oak limbs go in zigzags), sags under its own weight mid-way and turns
    /// up toward the light at the end; it keeps spreading away from `hub`.
    #[allow(clippy::too_many_arguments)]
    fn limb(&mut self, start: Vec3, dir: Vec3, len: f32, r: f32, depth: u32, hub: Vec2, col: Vec3, tips: &mut Vec<(Vec3, f32)>) {
        let n = ((len / 1.1).ceil() as usize).clamp(3, 12);
        let step = len / n as f32;
        let (mut p, mut d) = (start, dir);
        let mut pts = vec![(p, r)];
        let mut kids = vec![];
        let flat = 1.0 - d.y.abs();
        for k in 1..=n {
            let t = k as f32 / n as f32;
            let j = Vec3::new(self.rnd() - 0.5, self.rnd() - 0.5, self.rnd() - 0.5) * 0.5;
            let out = (p.xz() - hub).normalize_or(d.xz().normalize_or(Vec2::X));
            let lift = (-0.12 + 0.32 * t) * flat;
            d = (d + j + Vec3::new(out.x, 0.0, out.y) * 0.12 + Vec3::Y * lift).normalize();
            p += d * step;
            // never down into the grass
            p.y = p.y.max(terrain::height(p.xz()) + 2.6 * self.scale);
            let rr = r * (1.0 - 0.68 * t);
            pts.push((p, rr));
            if depth > 0 && k < n && k * 4 >= n && self.rnd() < 0.6 {
                kids.push((p, d, rr, 1.0 - t));
            }
        }
        let sides = if r > 0.4 { 18 } else if r > 0.15 { 9 } else { 6 };
        self.tube(&pts, sides, col, 0.05 + 0.03 * depth as f32, 0.0, false);
        for (q, pd, rr, rest) in kids {
            let axis = pd.cross(Vec3::new(self.rnd() - 0.5, self.rnd() - 0.5, self.rnd() - 0.5)).normalize_or(pd.any_orthonormal_vector());
            let mut cd = Quat::from_axis_angle(axis, self.range(0.5, 1.05)) * pd;
            cd.y = cd.y.max(-0.2);
            let cl = len * self.range(0.45, 0.62) * (0.55 + 0.45 * rest);
            self.limb(q, cd.normalize(), cl, rr * 0.72, depth - 1, hub, col, tips);
        }
        if depth <= 1 {
            tips.push((p, if depth == 0 { 1.0 } else { 1.25 }));
            // and leaves along the last of it
            if n >= 3 {
                tips.push((pts[n - 2].0, 0.8));
            }
        }
    }

    /// Leaves scattered through the shell round a clump: each a small folded
    /// diamond, facing out more or less, hanging a little, darker deeper in.
    pub fn leaves(&mut self, centre: Vec3, radius: Vec3, colour: Vec3, mass: Vec3) {
        let rm = (radius.x + radius.y + radius.z) / 3.0;
        // younger, smaller trees get fewer, larger leaves: the same cover for less drawing
        let thin = (0.35 + 0.65 * self.scale).min(1.0);
        let grow = thin.powf(-0.5);
        let count = (4.0 * std::f32::consts::PI * rm * rm * LEAF_DENSITY * thin) as u32;
        for _ in 0..count {
            // a direction over the sphere, fewer underneath
            let z = self.range(-1.0, 1.0);
            if z < -0.4 && self.rnd() < 0.5 {
                continue;
            }
            let a = self.range(0.0, std::f32::consts::TAU);
            let rr = (1.0 - z * z).max(0.0).sqrt();
            let d = Vec3::new(rr * a.cos(), z, rr * a.sin());
            // most near the surface, some deeper in
            let depth = self.rnd().sqrt();
            let p = centre + d * radius * (0.78 + 0.32 * depth);
            let face = (d + Vec3::new(self.rnd() - 0.5, self.rnd() - 0.5, self.rnd() - 0.5) * 1.6).normalize_or(d);
            let t = face.any_orthonormal_vector();
            let spin = self.range(0.0, std::f32::consts::TAU);
            let mut dir = Quat::from_axis_angle(face, spin) * t - Vec3::Y * 0.45;
            dir = (dir - face * dir.dot(face)).normalize_or(t);
            let len = self.range(0.26, 0.4) * grow;
            let w = len * self.range(0.5, 0.65);
            let side = face.cross(dir);
            // an oval leaf, widest past its middle, folded along the midrib
            let stem = p - dir * len * 0.5;
            let tip = p + dir * len * 0.5;
            let fold = face * w * 0.18;
            let l1 = p - dir * len * 0.15 + side * w * 0.42 - fold;
            let l2 = p + dir * len * 0.22 + side * w * 0.5 - fold;
            let r1 = p - dir * len * 0.15 - side * w * 0.42 - fold;
            let r2 = p + dir * len * 0.22 - side * w * 0.5 - fold;
            // shaded as part of the whole crown, like the grass is part of the meadow
            let n = face.lerp((p - mass).normalize_or(Vec3::Y), 0.55).normalize();
            let ao = 0.6 + 0.4 * depth;
            let under = 0.7 + 0.3 * smoothstep(-0.6, 0.6, (p - mass).normalize_or(Vec3::Y).y);
            let k = self.range(0.72, 1.22);
            let hue = Vec3::new(self.range(0.88, 1.15), 1.0, self.range(0.85, 1.1));
            let col = colour * k * hue * ao * under;
            let flex = (0.4 + 0.6 * depth) * self.range(0.7, 1.3);
            let phase = self.rnd() * 0.999;
            let g = &mut self.geo[FOLIAGE];
            let b = g.pos.len() as u32;
            g.pos.extend([stem, l1, l2, tip, r2, r1]);
            g.nrm.extend([n; 6]);
            g.col.extend([col * 0.85, col, col * 1.04, col * 1.08, col * 1.04, col]);
            let tip_uv = Vec2::new(flex, phase + 2.0);
            g.uv.extend([Vec2::new(flex, phase), tip_uv, tip_uv, tip_uv, tip_uv, tip_uv]);
            g.idx.extend([b, b + 1, b + 5, b + 1, b + 2, b + 4, b + 1, b + 4, b + 5, b + 2, b + 3, b + 4]);
        }
    }

    /// An oak: at `size` 1 a great old one, centuries in the field, with a
    /// short vast bole on flared roots, limbs thrown out wide and low, and a
    /// crown thirty-odd metres across; smaller, a younger tree. `lean` tips
    /// it (toward the water, say, for one on a bank).
    pub fn oak(&mut self, at: Vec2, size: f32, lean: Vec2) -> Tree {
        self.scale = size;
        let gy = terrain::height(at);
        let base = Vec3::new(at.x, gy - 0.5 * size, at.y);
        let bark = srgb(0.40, 0.36, 0.31);
        let lean = Vec3::new(lean.x, 1.0, lean.y).normalize();
        // the trunk thickens faster than the tree grows
        let trunk = 1.45 * size.powf(1.3);
        let bole: Vec<(Vec3, f32)> = [0.0f32, 0.3, 0.7, 1.2, 1.8, 2.5, 3.2, 4.0, 4.8]
            .iter()
            .enumerate()
            .map(|(i, &h)| {
                let wob = if i == 0 { Vec3::ZERO } else { Vec3::new(self.range(-0.1, 0.1), 0.0, self.range(-0.1, 0.1)) };
                (base + lean * h * size + wob * size, trunk * (1.0 - 0.05 * h))
            })
            .collect();
        let sides = (54.0 * size).clamp(14.0, 54.0) as u32;
        self.tube(&bole, sides, bark, 0.09, 0.6 * size, true);
        // roots heaving up out of the ground
        let roots = if size > 0.6 { 8 } else { 5 };
        for i in 0..roots {
            let a = (i as f32 + self.range(-0.3, 0.3)) / roots as f32 * std::f32::consts::TAU;
            let dir = Vec2::new(a.cos(), a.sin());
            let side = Vec2::new(-dir.y, dir.x);
            let reach = self.range(2.5, 5.0) * size;
            let pts: Vec<(Vec3, f32)> = (0..6)
                .map(|k| {
                    let t = k as f32 / 5.0;
                    let q = at + dir * (trunk * 0.6 + reach * t) + side * self.range(-0.25, 0.25);
                    let y = terrain::height(q) + size * (1.0 * (1.0 - t).powi(2) - 0.18 - 0.3 * t);
                    (Vec3::new(q.x, y, q.y), 0.6 * size.powf(1.3) * (1.0 - 0.8 * t))
                })
                .collect();
            self.tube(&pts, 12, bark, 0.12, 0.0, false);
        }
        // the limbs: most thrown out wide and low, a few climbing
        let mut tips = vec![];
        let limbs = 7;
        for i in 0..limbs {
            let a = (i as f32 + self.range(-0.3, 0.3)) / limbs as f32 * std::f32::consts::TAU;
            let rise = if i % 3 == 0 { self.range(0.8, 1.05) } else { self.range(0.22, 0.45) };
            let dir = Vec3::new(a.cos() * rise.cos(), rise.sin(), a.sin() * rise.cos());
            let start = base + lean * self.range(3.0, 4.4) * size + Vec3::new(dir.x, 0.0, dir.z) * 0.4 * size;
            let len = if rise > 0.7 { self.range(8.0, 10.0) } else { self.range(10.5, 13.5) } * size;
            let r = self.range(0.6, 0.78) * size.powf(1.3);
            // young trees haven't so many forks yet
            let depth = if size < 0.55 { 2 } else { 3 };
            self.limb(start, dir, len, r, depth, at, bark, &mut tips);
        }
        // one lost long ago, a broken stump of it left
        if size > 0.75 {
            let a = self.range(0.0, 6.283);
            let d = Vec3::new(a.cos() * 0.8, 0.6, a.sin() * 0.8).normalize();
            let s0 = base + lean * 2.6 * size + d * 0.8 * size;
            let k = size.powf(1.3);
            self.tube(&[(s0, 0.55 * k), (s0 + d * 1.2 * size, 0.5 * k), (s0 + d * 2.1 * size + Vec3::Y * 0.1, 0.46 * k)], 16, bark, 0.08, 0.0, true);
        }

        // the crown: a clump of leaves at every twig, shaded as one great mass
        let n = tips.len() as f32;
        let centre = tips.iter().fold(Vec3::ZERO, |s, t| s + t.0) / n;
        let mass = Vec3::new(centre.x, centre.y - 3.0 * size, centre.z);
        let top = tips.iter().map(|t| t.0.y).fold(f32::MIN, f32::max);
        let (dark, mid, light) = (srgb(0.17, 0.40, 0.08), srgb(0.31, 0.56, 0.12), srgb(0.52, 0.70, 0.16));
        let mut crown = 0.0f32;
        for (p, size) in tips {
            let up = ((p.y - gy) / (top - gy)).clamp(0.0, 1.0);
            let mut c = if up > 0.6 { mid.lerp(light, (up - 0.6) / 0.4) } else { dark.lerp(mid, up / 0.6) };
            c = self.tint(c, 0.35);
            let s = self.range(1.1, 1.6) * size_tip(size) * size;
            let at_ = p + Vec3::Y * 0.3 * self.scale;
            // each clump: a shadowy core, and leaves by the hundred round it
            let mut clumps = vec![(at_, Vec3::new(s, s * 0.72, s), c)];
            for _ in 0..2 {
                let off = Vec3::new(self.range(-1.0, 1.0), self.range(-0.3, 0.7), self.range(-1.0, 1.0)) * s * 0.85;
                let k = self.range(0.5, 0.75);
                clumps.push((at_ + off, Vec3::new(s, s * 0.7, s) * k, self.tint(c, 0.3)));
            }
            for (q, r, col) in clumps {
                self.blob(LEAVES, q, r * 0.8, 11, 7, col * 0.45, mass, 0.25, 0.4);
                self.leaves(q, r, col, mass);
            }
            crown = crown.max(p.xz().distance(at) + s);
        }
        self.scale = 1.0;
        let parts = [std::mem::take(&mut self.geo[BARK]), std::mem::take(&mut self.geo[LEAVES]), std::mem::take(&mut self.geo[FOLIAGE])];
        self.trees.push(parts);
        Tree { at, trunk: trunk * 1.2, crown }
    }

    // ---- fences -----------------------------------------------------------

    /// A white board fence along a line of points: posts every couple of
    /// metres, three rails nailed on, and years of neglect.
    pub fn fence(&mut self, pts: &[Vec2], ruin: f32) {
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

}

// ---------------------------------------------------------------------------
// The farm
// ---------------------------------------------------------------------------

/// How big a twig's clump of leaves is on an oak of this size: young
/// trees' clumps are smaller, but not in proportion, or they'd look bare.
fn size_tip(size: f32) -> f32 {
    size.powf(-0.45)
}

/// Down the river from the farm: a stand of oaks on both banks, old and
/// young, a couple leaning out over the water, and one great one alone in
/// the meadow beyond, as a place to walk to.
fn grove(b: &mut Builder) -> Vec<Tree> {
    // (how far down the river, how far off its middle (+ east), size, lean toward the water)
    let plan: [(f32, f32, f32, f32); 8] = [
        (60.0, 8.0, 0.8, 0.16),
        (68.0, -9.5, 0.62, 0.05),
        (77.0, -17.0, 0.45, 0.0),
        (88.0, 24.0, 1.0, 0.0),
        (95.0, -8.0, 0.7, 0.2),
        (103.0, -13.5, 0.42, 0.0),
        (110.0, 9.5, 0.58, 0.08),
        (118.0, -10.0, 0.52, 0.04),
    ];
    plan.iter()
        .map(|&(z, off, size, tip)| {
            let at = Vec2::new(terrain::river_x(z) + off, z);
            // leaning toward the river, and a little downstream
            let to_water = Vec2::new(-off.signum(), 0.25) * tip;
            b.oak(at, size, to_water + Vec2::new(0.02, -0.02))
        })
        .collect()
}

/// A tree, for what goes on round its foot and under it.
pub struct Tree {
    pub at: Vec2,
    /// the trunk's radius at the ground, flare and all
    pub trunk: f32,
    /// how far the crown reaches
    pub crown: f32,
}

pub struct Farm {
    geo: Vec<Geo>,
    /// each tree's bark, leaf masses and leaves
    tree_geo: Vec<[Geo; 3]>,
    tracks: Vec<Vec<Vec2>>,
    pub trees: Vec<Tree>,
}

pub fn farm() -> &'static Farm {
    static FARM: OnceLock<Farm> = OnceLock::new();
    FARM.get_or_init(Farm::build)
}

impl Farm {
    fn build() -> Farm {
        let mut b = Builder::new(1);
        // the yard fence, open to the river at the back
        b.fence(&[Vec2::new(2.0, -0.7), Vec2::new(2.0, -11.0), Vec2::new(-17.0, -11.0), Vec2::new(-17.0, -4.0)], 0.6);
        b.fence(&[Vec2::new(-17.0, 6.0), Vec2::new(-17.0, 12.0), Vec2::new(2.0, 12.0), Vec2::new(2.0, 2.0)], 0.6);
        // a gate leaf off its top hinge
        let g = terrain::height(Vec2::new(2.0, 2.0));
        let hinge = Vec3::new(2.0, g, 2.0);
        let open = Vec3::new(0.55, -0.1, 0.83).normalize();
        for h in [0.35, 0.75, 1.1] {
            let sag = h * 0.35;
            let a = hinge + Vec3::Y * h;
            let end = a + open * 2.4 - Vec3::Y * sag;
            b.beam(PAINTED, a, end, 0.13, 0.03, Vec3::Y, srgb(0.82, 0.81, 0.76));
        }
        b.beam(PAINTED, hinge + Vec3::Y * 0.35 + open * 2.3 - Vec3::Y * 0.12, hinge + Vec3::Y * 1.1, 0.12, 0.03, Vec3::Y, srgb(0.82, 0.81, 0.76));
        // the paddock across the track, mostly given up
        b.fence(&[Vec2::new(5.0, 4.0), Vec2::new(30.0, 4.5), Vec2::new(62.0, 6.5), Vec2::new(64.0, 44.0), Vec2::new(8.0, 42.0), Vec2::new(5.0, 14.0)], 1.0);
        // and along the track's north side
        b.fence(&[Vec2::new(28.0, -1.8), Vec2::new(60.0, -0.5), Vec2::new(95.0, 1.5)], 0.9);

        // the old oak behind the yard, leaning over its back fence
        let mut trees = vec![b.oak(Vec2::new(-5.0, 27.0), 1.0, Vec2::new(0.07, -0.05))];
        trees.extend(grove(&mut b));

        let tracks = vec![vec![Vec2::new(240.0, 14.0), Vec2::new(120.0, 8.0), Vec2::new(60.0, 3.5), Vec2::new(25.0, 1.4), Vec2::new(6.0, 0.6), Vec2::new(2.2, 0.6)]];
        let tree_geo = std::mem::take(&mut b.trees);
        Farm { geo: b.geo, tree_geo, tracks, trees }
    }

    /// Is this spot on the track or at a tree's foot (no rocks there)?
    pub fn occupied(&self, p: Vec2) -> bool {
        self.tracks.iter().any(|t| t.windows(2).any(|w| seg_dist(p, w[0], w[1]) < 3.0))
            || self.trees.iter().any(|t| p.distance(t.at) < t.trunk + 4.0)
    }

    /// The farm, as WGSL functions for the GPU's side of the world.
    pub fn wgsl(&self) -> String {
        let v2 = |v: Vec2| format!("vec2<f32>({:.3}, {:.3})", v.x, v.y);
        let mut s = String::from("\n// ---- generated by farm.rs ----\nfn track_dist(p: vec2<f32>) -> f32 {\n    var d = 1e6;\n");
        for l in &self.tracks {
            for w in l.windows(2) {
                let _ = writeln!(s, "    d = min(d, seg_dist(p, {}, {}));", v2(w[0]), v2(w[1]));
            }
        }
        s += "    return d;\n}\n";
        // bare earth round a tree's foot, trodden by beasts sheltering there
        s += "fn tree_bare(p: vec2<f32>) -> f32 {\n    var b = 0.0;\n";
        for t in &self.trees {
            let _ = writeln!(s, "    b = max(b, 1.0 - smoothstep({:.2}, {:.2}, distance(p, {}) + 1.2 * vnoise(p * 0.6, 120u)));", t.trunk + 0.5, t.trunk + 4.5, v2(t.at));
        }
        s += "    return b;\n}\n";
        // the deep shade under a crown, where grass grows thin and short
        s += "fn tree_shade(p: vec2<f32>) -> f32 {\n    var d = 0.0;\n";
        for t in &self.trees {
            let _ = writeln!(s, "    d = max(d, smoothstep({:.2}, {:.2}, distance(p, {})));", t.crown, t.crown * 0.5, v2(t.at));
        }
        s += "    return d;\n}\n";
        s
    }
}

fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    terrain::smoothstep(e0, e1, x)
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
const FOLIAGE_SHADER: Handle<Shader> = uuid_handle!("5f0c3a64-0b0e-4c1e-9d0e-6a3f2b8c1d08");

/// Leaves: lit like anything else, light coming through them, and swaying.
pub type Foliage = ExtendedMaterial<StandardMaterial, Leafy>;

#[derive(Asset, AsBindGroup, Reflect, Debug, Clone)]
pub struct Leafy {
    /// the wind: direction (xy), strength (z), gustiness (w), as for the grass
    #[uniform(100)]
    pub wind: Vec4,
}

impl MaterialExtension for Leafy {
    fn vertex_shader() -> ShaderRef {
        FOLIAGE_SHADER.into()
    }
    fn fragment_shader() -> ShaderRef {
        FOLIAGE_SHADER.into()
    }
}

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
    mut foliage: ResMut<Assets<Foliage>>,
    look: Res<Look>,
) {
    let farm = farm();
    let leafy = foliage.add(ExtendedMaterial {
        base: StandardMaterial {
            perceptual_roughness: 0.6,
            reflectance: 0.35,
            diffuse_transmission: 0.45,
            double_sided: true,
            cull_mode: None,
            ..default()
        },
        extension: Leafy { wind: Vec4::new(0.8, 0.6, 0.32, 0.9) },
    });
    let worn: Vec<Handle<Weathered>> = (0..KINDS)
        .map(|kind| {
            weathered.add(ExtendedMaterial {
                base: StandardMaterial { perceptual_roughness: 0.9, reflectance: 0.3, ..default() },
                extension: Wear { kind: Vec4::new(kind as f32, 0.0, 0.0, 0.0) },
            })
        })
        .collect();
    let mut spawn = |commands: &mut Commands, kind: usize, geo: &Geo| {
        if geo.idx.is_empty() {
            return;
        }
        let mesh = Mesh3d(meshes.add(geo.mesh()));
        if kind == FOLIAGE {
            // single leaves cast no shadow of their own: the leaf masses
            // inside the crown cast it for them, at a tiny fraction of the cost
            commands.spawn((mesh, MeshMaterial3d(leafy.clone()), Transform::default(), NotShadowCaster));
        } else {
            commands.spawn((mesh, MeshMaterial3d(worn[kind].clone()), Transform::default()));
        }
    };
    for (kind, geo) in farm.geo.iter().enumerate() {
        spawn(&mut commands, kind, geo);
    }
    // each tree on its own, so those out of view aren't drawn
    let mut leaves = 0;
    for parts in &farm.tree_geo {
        for (kind, geo) in [BARK, LEAVES, FOLIAGE].into_iter().zip(parts) {
            spawn(&mut commands, kind, geo);
        }
        leaves += parts[2].idx.len() / 12;
    }
    info!("foliage: {leaves} leaves on {} trees", farm.tree_geo.len());
    let lin = |c: Color| Vec4::from_array(c.to_linear().to_f32_array());
    let water = waters.add(ExtendedMaterial {
        base: StandardMaterial { perceptual_roughness: 0.06, reflectance: 0.5, ..default() },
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
        let _ = shaders.insert(&FOLIAGE_SHADER, world_shader(include_str!("foliage.wesl"), "foliage.wesl"));
        app.add_plugins((MaterialPlugin::<Weathered>::default(), MaterialPlugin::<Water>::default(), MaterialPlugin::<Foliage>::default()))
            .add_systems(Startup, spawn_farm);
    }
}

