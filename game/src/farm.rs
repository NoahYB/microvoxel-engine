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

use std::collections::{BTreeMap, HashMap};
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
use crate::{Look, map, world_shader};

// ---------------------------------------------------------------------------
// Surface kinds (numbered as in weathered.wesl)
// ---------------------------------------------------------------------------

pub const PAINTED: usize = 4;
pub const PLAIN: usize = 8;
pub const BARK: usize = 9;
pub const LEAVES: usize = 10;
/// Single leaves, drawn with their own material (`foliage.wesl`), which sways them.
pub const FOLIAGE: usize = 11;
/// Seen by the sun only: the masses inside a crown that cast its shadow,
/// so its thousands of single leaves needn't (`weathered.wesl` discards it).
pub const SHADOW_ONLY: usize = 12;
pub const KINDS: usize = 13;

/// Leaves on a great oak (size 1), before the hidden ones are left out.
const LEAF_BUDGET: f32 = 62000.0;

/// A point on a growing oak's branches: where it is, the one it grew from,
/// those that grew from it, and (once growth stops) how thick it is there.
struct Twig {
    pos: Vec3,
    parent: Option<usize>,
    r: f32,
    kids: Vec<usize>,
    dead: bool,
}

/// An oak crown's outline: a broad dome, lobed, flattened beneath and cut
/// off flat at `floor`, where beasts browse.
struct Envelope {
    centre: Vec3,
    axes: Vec3,
    floor: f32,
    seed: u32,
}

impl Envelope {
    /// How far out a point is (0 middle, 1 edge), if it's inside.
    fn inside(&self, q: Vec3) -> Option<f32> {
        if q.y < self.floor {
            return None;
        }
        let rel = (q - self.centre) / self.axes;
        let ang = rel.z.atan2(rel.x);
        let lobe = 1.0
            + 0.2 * terrain::vnoise(Vec2::new(ang * 1.6 + 10.0, rel.y * 2.0), self.seed)
            + 0.08 * terrain::vnoise(Vec2::new(ang * 5.0, rel.y * 5.0), self.seed + 1);
        // the lower half hangs further down than the top rises: a skirt to the grass
        let squash = if rel.y < 0.0 { 0.6 } else { 1.0 };
        let rho = (rel.x * rel.x + rel.z * rel.z + rel.y * rel.y * squash).sqrt();
        (rho < lobe).then_some(rho / lobe)
    }

    /// Outward from the crown at a point.
    fn normal(&self, q: Vec3) -> Vec3 {
        ((q - self.centre) / (self.axes * self.axes)).normalize_or(Vec3::Y)
    }
}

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

    /// Grows branches out from the nodes already there toward points scattered
    /// through the crown's outline (space colonisation): each point pulls on
    /// the nearest twig within `reach`, each pulled twig grows a step toward
    /// the points pulling it, and points are used up once a twig comes within
    /// `kill`. Branches end up spread through the crown the way real ones
    /// share out the light.
    fn colonise(&mut self, nodes: &mut Vec<Twig>, env: &Envelope, count: usize, step: f32, reach: f32, kill: f32) {
        // more points toward the crown's edge, where the leaves are
        let (lo, hi) = (env.centre - env.axes * 1.3, env.centre + env.axes * 1.3);
        let mut pts = vec![];
        let mut tries = 0;
        while pts.len() < count && tries < count * 60 {
            tries += 1;
            let q = Vec3::new(self.range(lo.x, hi.x), self.range(env.floor, hi.y), self.range(lo.z, hi.z));
            if let Some(rho) = env.inside(q) {
                if self.rnd() < 0.15 + 0.85 * rho * rho {
                    pts.push(q);
                }
            }
        }
        let key = |p: Vec3| (p / reach).floor().as_ivec3();
        let mut grid: HashMap<IVec3, Vec<usize>> = HashMap::new();
        for (i, n) in nodes.iter().enumerate() {
            grid.entry(key(n.pos)).or_default().push(i);
        }
        let mut alive = vec![true; pts.len()];
        for _ in 0..400 {
            let mut pull: BTreeMap<usize, Vec3> = BTreeMap::new();
            for (k, q) in pts.iter().enumerate() {
                if !alive[k] {
                    continue;
                }
                let c = key(*q);
                let (mut best, mut bd) = (None, reach * reach);
                for dz in -1..=1 {
                    for dy in -1..=1 {
                        for dx in -1..=1 {
                            for &i in grid.get(&(c + IVec3::new(dx, dy, dz))).map(|v| v.as_slice()).unwrap_or(&[]) {
                                let d2 = nodes[i].pos.distance_squared(*q);
                                if d2 < bd {
                                    bd = d2;
                                    best = Some(i);
                                }
                            }
                        }
                    }
                }
                if let Some(i) = best {
                    if bd < kill * kill {
                        alive[k] = false;
                    } else {
                        *pull.entry(i).or_insert(Vec3::ZERO) += (*q - nodes[i].pos).normalize_or_zero();
                    }
                }
            }
            let mut grown = vec![];
            for (i, sum) in pull {
                // oak twigs zigzag, and lean a little toward the light
                let j = Vec3::new(self.rnd() - 0.5, self.rnd() - 0.5, self.rnd() - 0.5) * 0.4;
                let d = (sum.normalize_or(Vec3::Y) + j + Vec3::Y * 0.06).normalize();
                let mut p = nodes[i].pos + d * step;
                p.y = p.y.max(env.floor - step);
                // not a second twig where one already went
                if nodes[i].kids.iter().any(|&c| nodes[c].pos.distance(p) < step * 0.5) {
                    continue;
                }
                grown.push((i, p));
            }
            if grown.is_empty() {
                break;
            }
            for (i, p) in grown {
                let id = nodes.len();
                nodes.push(Twig { pos: p, parent: Some(i), r: 0.0, kids: vec![], dead: false });
                nodes[i].kids.push(id);
                grid.entry(key(p)).or_default().push(id);
            }
        }
    }

    /// Leaves in sprays along the last few steps of every live twig, faced up
    /// and out to the light. Each is shaded by how much of the crown lies
    /// between it and the open sky; those buried deep, which no one would
    /// see, are mostly left out. Dark masses inside cast the crown's shadow.
    #[allow(clippy::too_many_arguments)]
    fn sprays(&mut self, nodes: &[Twig], tipdist: &[u32], env: &Envelope, at: Vec2, budget: f32, gy: f32) -> f32 {
        struct Leaf {
            p: Vec3,
            face: Vec3,
            dir: Vec3,
            flex: f32,
        }
        let grow = (0.35 + 0.65 * self.scale).min(1.0).powf(-0.5);
        let bearing: Vec<usize> = (0..nodes.len()).filter(|&i| tipdist[i] <= 4 && !nodes[i].dead && nodes[i].parent.is_some()).collect();
        // most leaves out on the crown's skin, where the light is; few inside
        let weight: Vec<f32> = bearing.iter().map(|&i| env.inside(nodes[i].pos).unwrap_or(1.0).powi(3) + 0.05).collect();
        let total: f32 = weight.iter().sum();
        let reach = env.axes.x;
        let mut cands = vec![];
        let mut carry = 0.0;
        for (&i, w) in bearing.iter().zip(&weight) {
            let (a, b) = (nodes[nodes[i].parent.unwrap()].pos, nodes[i].pos);
            let along = (b - a).normalize_or(Vec3::Y);
            carry += budget * w / total;
            while carry >= 1.0 {
                carry -= 1.0;
                let off = Vec3::new(self.rnd() - 0.5, self.rnd() - 0.4, self.rnd() - 0.5) * 1.1 * self.scale.max(0.6);
                let p = a.lerp(b, self.rnd()) + off;
                let out = (p.xz() - at).normalize_or(Vec2::X);
                let out = Vec3::new(out.x, 0.0, out.y);
                let face = (Vec3::Y * 0.9 + out * 0.45 + Vec3::new(self.rnd() - 0.5, self.rnd() - 0.5, self.rnd() - 0.5) * 1.1).normalize_or(Vec3::Y);
                let t = face.any_orthonormal_vector();
                let spin = self.range(0.0, std::f32::consts::TAU);
                let mut dir = Quat::from_axis_angle(face, spin) * t + along * 0.7 - Vec3::Y * 0.35;
                dir = (dir - face * dir.dot(face)).normalize_or(t);
                let flex = 0.35 + 0.65 * (p.xz().distance(at) / reach).min(1.0);
                cands.push(Leaf { p, face, dir, flex });
            }
        }
        // how crowded the crown is, in cells about a metre across
        let cell = 0.9 * self.scale.max(0.5);
        let key = |p: Vec3| (p / cell).floor().as_ivec3();
        let mut dense: HashMap<IVec3, u32> = HashMap::new();
        for l in &cands {
            *dense.entry(key(l.p)).or_default() += 1;
        }
        let typical = cands.len() as f32 / dense.len().max(1) as f32;
        let top = env.centre.y + env.axes.y;
        // cool blue-green deep in the shade, warm yellow-green out in the sun
        let (shade, mid, light) = (srgb(0.08, 0.25, 0.19), srgb(0.33, 0.55, 0.11), srgb(0.66, 0.76, 0.17));
        let mut kept: Vec<(Vec3, f32)> = vec![];
        let mut crown = 0.0f32;
        for l in cands {
            // looking up and out toward the sky, how much crown is in the way?
            let sky = (env.normal(l.p) + Vec3::Y * 1.2).normalize();
            let mut over = 0.0;
            for k in 1..=7 {
                over += *dense.get(&key(l.p + sky * cell * k as f32)).unwrap_or(&0) as f32;
            }
            let open = (-over / (4.0 * typical)).exp();
            if open < 0.2 && self.rnd() > open * 3.0 {
                continue;
            }
            let up = ((l.p.y - gy) / (top - gy)).clamp(0.0, 1.0);
            let lit = self.tint(mid.lerp(light, up.powf(1.5)), 0.3);
            let col = shade.lerp(lit, open.powf(0.6)) * self.range(0.8, 1.15) * Vec3::new(self.range(0.9, 1.12), 1.0, self.range(0.88, 1.08));
            let n = l.face.lerp(env.normal(l.p), 0.6).normalize();
            let len = self.range(0.34, 0.52) * grow;
            let w = len * self.range(0.5, 0.65);
            let side = l.face.cross(l.dir);
            // an oval leaf, widest past its middle, folded along the midrib
            let stem = l.p - l.dir * len * 0.5;
            let tip = l.p + l.dir * len * 0.5;
            let fold = l.face * w * 0.18;
            let l1 = l.p - l.dir * len * 0.15 + side * w * 0.42 - fold;
            let l2 = l.p + l.dir * len * 0.22 + side * w * 0.5 - fold;
            let r1 = l.p - l.dir * len * 0.15 - side * w * 0.42 - fold;
            let r2 = l.p + l.dir * len * 0.22 - side * w * 0.5 - fold;
            let phase = self.rnd() * 0.999;
            let g = &mut self.geo[FOLIAGE];
            let b = g.pos.len() as u32;
            g.pos.extend([stem, l1, l2, tip, r2, r1]);
            g.nrm.extend([n; 6]);
            g.col.extend([col * 0.85, col, col * 1.04, col * 1.08, col * 1.04, col]);
            let tip_uv = Vec2::new(l.flex, phase + 2.0);
            g.uv.extend([Vec2::new(l.flex, phase), tip_uv, tip_uv, tip_uv, tip_uv, tip_uv]);
            g.idx.extend([b, b + 1, b + 5, b + 1, b + 2, b + 4, b + 1, b + 4, b + 5, b + 2, b + 3, b + 4]);
            kept.push((l.p, open));
            crown = crown.max(l.p.xz().distance(at));
        }
        // dark masses inside, where the leaves are thick, to cast the shadow
        let big = 2.2 * self.scale.max(0.5);
        let mut mass: BTreeMap<(i32, i32, i32), (Vec3, u32)> = BTreeMap::new();
        for (p, _) in &kept {
            let c = (*p / big).floor().as_ivec3();
            let e = mass.entry((c.x, c.y, c.z)).or_insert((Vec3::ZERO, 0));
            e.0 += *p;
            e.1 += 1;
        }
        let avg = kept.len() as f32 / mass.len().max(1) as f32;
        for (_, (sum, n)) in mass {
            if (n as f32) < avg {
                continue;
            }
            let r = big * 0.45 * (n as f32 / avg).min(1.5).powf(0.33);
            self.blob(LEAVES, sum / n as f32, Vec3::new(r, r * 0.75, r), 8, 5, srgb(0.12, 0.25, 0.08), env.centre, 0.3, 0.3);
        }
        crown + 0.5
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
        self.tube(&bole, sides, bark, 0.09, 0.28 * size, true);
        // roots heaving up out of the ground
        let roots = if size > 0.6 { 8 } else { 5 };
        for i in 0..roots {
            let a = (i as f32 + self.range(-0.3, 0.3)) / roots as f32 * std::f32::consts::TAU;
            let dir = Vec2::new(a.cos(), a.sin());
            let side = Vec2::new(-dir.y, dir.x);
            let reach = self.range(1.8, 3.6) * size;
            let pts: Vec<(Vec3, f32)> = (0..6)
                .map(|k| {
                    let t = k as f32 / 5.0;
                    let q = at + dir * (trunk * 0.6 + reach * t) + side * self.range(-0.25, 0.25);
                    let y = terrain::height(q) + size * (0.55 * (1.0 - t).powi(2) - 0.2 - 0.3 * t);
                    (Vec3::new(q.x, y, q.y), 0.42 * size.powf(1.3) * (1.0 - 0.8 * t))
                })
                .collect();
            self.tube(&pts, 12, bark, 0.12, 0.0, false);
        }
        // the crown's outline: a broad low dome, lobed, browsed flat beneath
        let lean_h = Vec2::new(lean.x, lean.z) * 4.0 * size;
        let env = Envelope {
            centre: Vec3::new(at.x + lean_h.x, gy + 7.6 * size, at.y + lean_h.y),
            axes: Vec3::new(15.0, 7.2, 15.0) * size,
            floor: gy + 1.5 * size.powf(0.7),
            seed: pcg(self.seed) % 1000,
        };
        let step = 0.55 * size.sqrt();
        // the great scaffold limbs, laid down first: most thrown out wide
        // and low, sweeping down toward the grass and up again, a few climbing
        let mut nodes: Vec<Twig> = vec![];
        let limbs = if size < 0.55 { 5 } else { 7 };
        for i in 0..limbs {
            let a = (i as f32 + self.range(-0.3, 0.3)) / limbs as f32 * std::f32::consts::TAU;
            let sweep = i % 3 != 0;
            let rise = if sweep { self.range(-0.18, 0.12) } else { self.range(0.75, 1.0) };
            let mut d = Vec3::new(a.cos() * rise.cos(), rise.sin(), a.sin() * rise.cos());
            let h = if sweep { self.range(2.5, 3.4) } else { self.range(3.0, 4.4) };
            let mut p = base + lean * h * size + Vec3::new(d.x, 0.0, d.z) * 0.3 * size;
            let len = env.axes.x * if sweep { self.range(0.52, 0.66) } else { self.range(0.28, 0.38) };
            let n = (len / step).ceil() as usize;
            nodes.push(Twig { pos: p, parent: None, r: 0.0, kids: vec![], dead: false });
            for k in 1..=n {
                let t = k as f32 / n as f32;
                let j = Vec3::new(self.rnd() - 0.5, self.rnd() - 0.5, self.rnd() - 0.5) * 0.25;
                // down under their own weight toward the grass, then up again at the ends
                let lift = if sweep { -0.1 + 0.34 * t * t } else { 0.0 };
                let out = (p.xz() - at).normalize_or(Vec2::X);
                d = (d + j + Vec3::Y * lift + Vec3::new(out.x, 0.0, out.y) * 0.08).normalize();
                p += d * step;
                p.y = p.y.max(terrain::height(p.xz()) + 1.6 * size.max(0.6));
                let id = nodes.len();
                nodes.push(Twig { pos: p, parent: Some(id - 1), r: 0.0, kids: vec![], dead: false });
                nodes[id - 1].kids.push(id);
            }
        }
        // then everything else grown out from them into the crown
        let points = (3200.0 * size.powf(1.5)) as usize;
        self.colonise(&mut nodes, &env, points, step, (3.2 + 2.0 * size) * size.sqrt().max(0.7), step * 2.2);

        // thickness: what flows into a fork is shared out by the branches leaving it
        let count = nodes.len();
        let mut tipdist = vec![0u32; count];
        let r_tip = 0.028 * size.sqrt().max(0.6);
        for i in (0..count).rev() {
            if nodes[i].kids.is_empty() {
                nodes[i].r = r_tip;
            } else {
                nodes[i].r = nodes[i].kids.iter().map(|&c| nodes[c].r.powf(2.5)).sum::<f32>().powf(0.4);
                tipdist[i] = nodes[i].kids.iter().map(|&c| tipdist[c] + 1).min().unwrap();
            }
        }
        // ...with the scaffold limbs made as massive as an old tree's are
        let roots: Vec<usize> = (0..count).filter(|&i| nodes[i].parent.is_none()).collect();
        let rmax = roots.iter().map(|&i| nodes[i].r).sum::<f32>() / roots.len() as f32;
        let f = 0.66 * size.powf(1.3) / rmax;
        for n in nodes.iter_mut() {
            n.r *= f.powf((n.r / rmax).min(1.0));
        }
        // a stag's head: a couple of the topmost branches dead, bare and grey
        if size > 0.8 {
            let mut tops: Vec<usize> = (0..count).filter(|&i| nodes[i].kids.is_empty()).collect();
            tops.sort_by(|a, b| nodes[*b].pos.y.total_cmp(&nodes[*a].pos.y));
            for &t in tops.iter().take(40).step_by(20) {
                let mut a = t;
                for _ in 0..6 {
                    a = nodes[a].parent.unwrap_or(a);
                }
                let mut stack = vec![a];
                while let Some(i) = stack.pop() {
                    nodes[i].dead = true;
                    stack.extend(nodes[i].kids.iter().copied());
                }
            }
        }
        // the wood: each branch a tube, carried on through its thickest fork
        let dead_wood = srgb(0.58, 0.55, 0.50);
        let mut starts: Vec<(usize, Option<usize>)> = roots.iter().map(|&i| (i, None)).collect();
        while let Some((first, from)) = starts.pop() {
            let mut pts = vec![];
            if let Some(f) = from {
                pts.push((nodes[f].pos, nodes[first].r * 1.08));
            }
            let mut i = first;
            loop {
                pts.push((nodes[i].pos, nodes[i].r));
                let Some(&next) = nodes[i].kids.iter().max_by(|a, b| nodes[**a].r.total_cmp(&nodes[**b].r)) else { break };
                for &k in &nodes[i].kids {
                    if k != next {
                        starts.push((k, Some(i)));
                    }
                }
                i = next;
            }
            if pts.len() < 2 {
                continue;
            }
            let r0 = pts[0].1;
            let sides = if r0 > 0.4 { 16 } else if r0 > 0.15 { 10 } else if r0 > 0.06 { 6 } else { 4 };
            let col = if nodes[first].dead { dead_wood } else { bark };
            self.tube(&pts, sides, col, 0.07, 0.0, false);
        }
        // one limb lost long ago, a broken stump of it left
        if size > 0.75 {
            let a = self.range(0.0, 6.283);
            let d = Vec3::new(a.cos() * 0.8, 0.6, a.sin() * 0.8).normalize();
            let s0 = base + lean * 2.6 * size + d * 0.8 * size;
            let k = size.powf(1.3);
            self.tube(&[(s0, 0.55 * k), (s0 + d * 1.2 * size, 0.5 * k), (s0 + d * 2.1 * size + Vec3::Y * 0.1, 0.46 * k)], 16, bark, 0.08, 0.0, true);
        }
        // and the leaves, on the twigs
        let crown = self.sprays(&nodes, &tipdist, &env, at, LEAF_BUDGET * size * size, gy);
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
    tree_geo: Vec<(u32, [Geo; 3])>,
    /// what was placed on the map when the game started
    pub items: Vec<map::Item>,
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

        // the trees, as placed on the map (map.txt, made with the editor)
        let items = map::load();
        let mut trees = vec![];
        let mut tree_geo = vec![];
        for it in items.iter().filter(|it| it.kind == map::Kind::Oak) {
            let (tree, geo) = build_oak(it);
            trees.push(tree);
            tree_geo.push((it.id, geo));
        }

        let tracks = vec![vec![Vec2::new(240.0, 14.0), Vec2::new(120.0, 8.0), Vec2::new(60.0, 3.5), Vec2::new(25.0, 1.4), Vec2::new(6.0, 0.6), Vec2::new(2.2, 0.6)]];
        Farm { geo: b.geo, tree_geo, tracks, trees, items }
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

/// An oak as placed on the map, grown from its own seed: the same seed,
/// the same tree, wherever it stands and whatever else is placed.
pub fn build_oak(it: &map::Item) -> (Tree, [Geo; 3]) {
    let mut b = Builder::new(it.seed);
    let tree = b.oak(it.at, it.size, it.leaning());
    (tree, b.trees.pop().unwrap_or_default())
}

/// A tree's three meshes: bark, the masses that cast its shadow, its leaves.
pub fn tree_meshes(geo: &[Geo; 3]) -> [Option<Mesh>; 3] {
    [0, 1, 2].map(|i| (!geo[i].idx.is_empty()).then(|| geo[i].mesh()))
}

/// The materials trees are drawn with.
#[derive(Resource, Clone)]
pub struct TreeLooks {
    leafy: Handle<Foliage>,
    worn: Vec<Handle<Weathered>>,
}

/// Puts a tree's meshes in the world, each marked as part of placed thing `id`.
pub fn spawn_tree(commands: &mut Commands, meshes: &mut Assets<Mesh>, looks: &TreeLooks, id: u32, parts: [Option<Mesh>; 3], at: Transform) -> Vec<Entity> {
    let mut out = vec![];
    for (kind, mesh) in [BARK, SHADOW_ONLY, FOLIAGE].into_iter().zip(parts) {
        let Some(mesh) = mesh else { continue };
        let mesh = Mesh3d(meshes.add(mesh));
        let e = if kind == FOLIAGE {
            // single leaves cast no shadow of their own: the leaf masses
            // inside the crown cast it for them, at a tiny fraction of the cost
            commands.spawn((mesh, MeshMaterial3d(looks.leafy.clone()), at, NotShadowCaster, map::Placed(id))).id()
        } else {
            commands.spawn((mesh, MeshMaterial3d(looks.worn[kind].clone()), at, map::Placed(id))).id()
        };
        out.push(e);
    }
    out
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
    /// toward the sun (xyz)
    #[uniform(100)]
    pub sun: Vec4,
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
            // matte, with little sky reflection: with hundreds of thousands of
            // cards at every angle, a glossy leaf mirrors the blue sky off half
            // of them and the crown reads blue-grey instead of green
            perceptual_roughness: 0.85,
            reflectance: 0.12,
            diffuse_transmission: 0.45,
            double_sided: true,
            cull_mode: None,
            ..default()
        },
        extension: Leafy { wind: Vec4::new(0.8, 0.6, 0.32, 0.9), sun: look.to_sun.extend(0.0) },
    });
    let worn: Vec<Handle<Weathered>> = (0..KINDS)
        .map(|kind| {
            weathered.add(ExtendedMaterial {
                base: StandardMaterial { perceptual_roughness: 0.9, reflectance: 0.3, ..default() },
                extension: Wear { kind: Vec4::new(kind as f32, 0.0, 0.0, 0.0) },
            })
        })
        .collect();
    for (kind, geo) in farm.geo.iter().enumerate() {
        if geo.idx.is_empty() {
            continue;
        }
        commands.spawn((Mesh3d(meshes.add(geo.mesh())), MeshMaterial3d(worn[kind].clone()), Transform::default()));
    }
    // each tree on its own, so those out of view aren't drawn (and the
    // editor can rebuild it)
    let looks = TreeLooks { leafy, worn };
    let mut leaves = 0;
    for (id, parts) in &farm.tree_geo {
        spawn_tree(&mut commands, &mut meshes, &looks, *id, tree_meshes(parts), Transform::default());
        leaves += parts[2].idx.len() / 12;
    }
    info!("foliage: {leaves} leaves on {} trees", farm.tree_geo.len());
    commands.insert_resource(looks);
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

