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
use crate::{Look, map, trees, world_shader};

// ---------------------------------------------------------------------------
// Surface kinds (numbered as in weathered.wesl)
// ---------------------------------------------------------------------------

pub const PAINTED: usize = 4;
pub const PLAIN: usize = 8;
pub const BARK: usize = 9;
/// Single leaves, drawn with their own material (`foliage.wesl`), which sways them.
pub const FOLIAGE: usize = 11;
/// Seen by the sun only: the masses inside a crown that cast its shadow,
/// so its thousands of single leaves needn't (`weathered.wesl` discards it).
pub const SHADOW_ONLY: usize = 12;
pub const KINDS: usize = 13;

pub fn srgb(r: f32, g: f32, b: f32) -> Vec3 {
    Vec3::new(r, g, b).powf(2.2)
}

// ---------------------------------------------------------------------------
// Geometry
// ---------------------------------------------------------------------------

#[derive(Default, Clone)]
pub struct Geo {
    pub(crate) pos: Vec<Vec3>,
    pub(crate) nrm: Vec<Vec3>,
    pub(crate) col: Vec<Vec3>,
    pub(crate) idx: Vec<u32>,
    /// foliage: (flex, phase +2 at tip); bark: (style, length along branch)
    pub(crate) uv: Vec<Vec2>,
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
}

impl Builder {
    pub fn new(seed: u32) -> Self {
        Builder { geo: vec![Geo::default(); KINDS], seed: pcg(seed ^ 0x5eed_f00d) }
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
        // the yard fence, meeting the east and west corners of the farmhouse,
        // and open to the river at the back
        b.fence(&[Vec2::new(2.0, -0.7), Vec2::new(2.0, -12.0), Vec2::new(-1.5, -12.0)], 0.6);
        b.fence(&[Vec2::new(-15.5, -12.0), Vec2::new(-17.0, -12.0), Vec2::new(-17.0, -4.0)], 0.6);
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

        // the trees, as placed on the map (or the 10-species showcase gallery)
        let items = if std::env::var("VILLAGE_SHOWCASE").is_ok() {
            showcase_items()
        } else {
            map::load()
        };
        let mut trees = vec![];
        let mut tree_geo = vec![];
        for it in items.iter().filter(|it| it.kind.is_tree()) {
            let (tree, geo) = build_tree(it);
            trees.push(tree);
            tree_geo.push((it.id, geo));
        }

        let tracks = vec![vec![Vec2::new(240.0, 14.0), Vec2::new(120.0, 8.0), Vec2::new(60.0, 3.5), Vec2::new(25.0, 1.4), Vec2::new(6.0, 0.6), Vec2::new(2.2, 0.6)]];
        Farm { geo: b.geo, tree_geo, tracks, trees, items }
    }

    /// Is this spot under the farmhouse, on the track, or at a tree's foot (no rocks there)?
    pub fn occupied(&self, p: Vec2) -> bool {
        crate::house::under_house(p)
            || self.tracks.iter().any(|t| t.windows(2).any(|w| seg_dist(p, w[0], w[1]) < 3.0))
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
        // worn footpaths from the yard gate to the farmhouse porch steps and east door
        let paths: [&[Vec2]; 2] = [
            &[Vec2::new(2.2, 0.6), Vec2::new(-0.8, -0.4), Vec2::new(-4.8, -5.8), Vec2::new(-7.9, -8.7)],
            &[Vec2::new(2.6, -0.4), Vec2::new(2.8, -8.5), Vec2::new(0.2, -15.3)],
        ];
        s += "fn path_dist(p: vec2<f32>) -> f32 {\n    var d = 1e6;\n";
        for path in paths {
            for w in path.windows(2) {
                let _ = writeln!(s, "    d = min(d, seg_dist(p, {}, {}));", v2(w[0]), v2(w[1]));
            }
        }
        s += "    return d;\n}\n";
        // no grass growing up through the farmhouse floor, front porch, or stone steps
        let h = crate::house::HOUSE_ORIGIN.xz();
        let _ = writeln!(
            s,
            "fn house_clear(p: vec2<f32>) -> f32 {{
    let q = p - {};
    let d_main = max(max(-7.58 - q.x, q.x - 7.05), max(-4.35 - q.y, q.y - 4.35));
    let d_porch = max(max(-6.65 - q.x, q.x - 6.65), max(4.20 - q.y, q.y - 6.75));
    let d_step_s = max(max(-0.62 - q.x, q.x - 1.72), max(6.65 - q.y, q.y - 7.52));
    let d_step_e = max(max(6.95 - q.x, q.x - 8.16), max(0.18 - q.y, q.y - 1.82));
    let d = min(min(d_main, d_porch), min(d_step_s, d_step_e));
    return smoothstep(-0.05, 0.22, d);
}}",
            v2(h)
        );
        // bare earth round a tree's foot, scaled cleanly to each trunk's girth
        s += "fn tree_bare(p: vec2<f32>) -> f32 {\n    var b = 0.0;\n";
        for t in &self.trees {
            let inner = (t.trunk * 0.9).max(0.25);
            let outer = t.trunk * 2.3 + 0.75;
            let _ = writeln!(s, "    b = max(b, 1.0 - smoothstep({:.2}, {:.2}, distance(p, {}) + 0.55 * vnoise(p * 0.9, 120u)));", inner, outer, v2(t.at));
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

/// The 10 tree species arranged cleanly across the sunlit open valley meadow for visual review.
pub fn showcase_items() -> Vec<map::Item> {
    trees::TreeKind::ALL
        .iter()
        .enumerate()
        .map(|(i, &tk)| {
            let at = Vec2::new(12.0, -45.0 - i as f32 * 28.0);
            let lean = match tk {
                trees::TreeKind::Willow => Vec2::new(0.06, -0.04),
                trees::TreeKind::ScotsPine => Vec2::new(-0.04, 0.03),
                _ => Vec2::new(0.02, -0.01),
            };
            map::Item {
                id: i as u32,
                kind: map::Kind::Tree(tk),
                at,
                size: 1.0,
                lean,
                turn: 0.0,
                seed: 101 + i as u32 * 37,
            }
        })
        .collect()
}

/// A tree as placed on the map, grown from its own seed: the same seed,
/// the same tree, wherever it stands and whatever else is placed.
pub fn build_tree(it: &map::Item) -> (Tree, [Geo; 3]) {
    let kind = it.kind.tree_kind().unwrap_or(trees::TreeKind::PastureOak);
    trees::build_tree(kind, it.at, it.size, it.leaning(), it.seed)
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

