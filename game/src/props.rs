//! Trees, bushes and rocks, built from blobs and cones, each at three levels
//! of detail. Colour lives in the vertices, speckled vertex by vertex so the
//! foliage reads as a mass of dabs rather than a smooth shell.

use bevy::{asset::RenderAssetUsages, mesh::Indices, prelude::*, render::render_resource::PrimitiveTopology};

use crate::terrain::{hash2, pcg};

pub const VARIANTS: u32 = 4;
const LODS: usize = 3;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PropKind {
    Broadleaf,
    Conifer,
    Bush,
    Rock,
}

const KINDS: [PropKind; 4] = [PropKind::Broadleaf, PropKind::Conifer, PropKind::Bush, PropKind::Rock];

pub struct PropMeshes(Vec<Handle<Mesh>>);

impl PropMeshes {
    pub fn get(&self, kind: PropKind, variant: u32, lod: usize) -> Handle<Mesh> {
        let k = KINDS.iter().position(|k| *k == kind).unwrap();
        self.0[(k * VARIANTS as usize + variant as usize % VARIANTS as usize) * LODS + lod].clone()
    }
}

pub fn build(meshes: &mut Assets<Mesh>) -> PropMeshes {
    let mut v = vec![];
    for kind in KINDS {
        for variant in 0..VARIANTS {
            for lod in 0..LODS {
                let mut g = Geo::new(pcg(variant * 7919 + kind as u32 * 104729 + 1));
                match kind {
                    PropKind::Broadleaf => broadleaf(&mut g, variant, lod),
                    PropKind::Conifer => conifer(&mut g, variant, lod),
                    PropKind::Bush => bush(&mut g, variant, lod),
                    PropKind::Rock => rock(&mut g, variant, lod),
                }
                v.push(meshes.add(g.into_mesh()));
            }
        }
    }
    PropMeshes(v)
}

fn srgb(r: f32, g: f32, b: f32) -> Vec3 {
    Vec3::new(r, g, b).powf(2.2)
}

struct Geo {
    pos: Vec<Vec3>,
    nrm: Vec<Vec3>,
    col: Vec<Vec3>,
    idx: Vec<u32>,
    seed: u32,
}

impl Geo {
    fn new(seed: u32) -> Self {
        Geo { pos: vec![], nrm: vec![], col: vec![], idx: vec![], seed }
    }

    fn rnd(&mut self) -> f32 {
        self.seed = pcg(self.seed);
        (self.seed >> 8) as f32 / 16777216.0
    }

    /// A lumpy ball. Its normals lean out from `mass` (the middle of the
    /// whole canopy) so a cluster of blobs shades as one soft form.
    #[allow(clippy::too_many_arguments)]
    fn blob(&mut self, centre: Vec3, radius: Vec3, sectors: u32, stacks: u32, colour: Vec3, mass: Vec3, lump: f32, speckle: f32) {
        let base = self.pos.len() as u32;
        // a few random waves over the sphere make it lumpy, continuously round the seam
        let waves: Vec<(Vec3, f32)> = (0..4)
            .map(|_| {
                let d = Vec3::new(self.rnd() - 0.5, self.rnd() - 0.5, self.rnd() - 0.5).normalize_or(Vec3::Y);
                (d * (2.0 + 3.0 * self.rnd()), self.rnd() * 6.283)
            })
            .collect();
        for st in 0..=stacks {
            let phi = std::f32::consts::PI * st as f32 / stacks as f32;
            for se in 0..=sectors {
                let th = std::f32::consts::TAU * se as f32 / sectors as f32;
                let d = Vec3::new(phi.sin() * th.cos(), phi.cos(), phi.sin() * th.sin());
                let bump: f32 = waves.iter().map(|(k, ph)| (d.dot(*k) + ph).sin()).sum::<f32>() / 4.0;
                let p = centre + d * radius * (1.0 + lump * bump);
                let n = (d / radius).normalize().lerp((p - mass).normalize_or(Vec3::Y), 0.6).normalize();
                // darker underneath and inside, speckled dab by dab
                let under = 0.6 + 0.4 * smooth01(0.5 + 0.6 * n.y);
                let dab = 1.0 + speckle * (self.rnd() - 0.5);
                let hue = Vec3::new(1.0 + 0.25 * speckle * (self.rnd() - 0.5), 1.0, 1.0 + 0.25 * speckle * (self.rnd() - 0.5));
                self.pos.push(p);
                self.nrm.push(n);
                self.col.push(colour * under * dab * hue);
            }
        }
        let row = sectors + 1;
        for st in 0..stacks {
            for se in 0..sectors {
                let a = base + st * row + se;
                let b = a + row;
                self.idx.extend([a, b, a + 1, a + 1, b, b + 1]);
            }
        }
    }

    /// A tapering cylinder from `a` to `b`, open-ended.
    fn limb(&mut self, a: Vec3, b: Vec3, r0: f32, r1: f32, sides: u32, colour: Vec3) {
        let base = self.pos.len() as u32;
        let axis = (b - a).normalize();
        let side = axis.any_orthonormal_vector();
        let other = axis.cross(side);
        for (end, r) in [(a, r0), (b, r1)] {
            for s in 0..=sides {
                let th = std::f32::consts::TAU * s as f32 / sides as f32;
                let d = side * th.cos() + other * th.sin();
                self.pos.push(end + d * r);
                self.nrm.push(d);
                let dab = 0.85 + 0.3 * self.rnd();
                self.col.push(colour * dab * if end == a { 0.7 } else { 1.0 });
            }
        }
        let row = sides + 1;
        for s in 0..sides {
            let a = base + s;
            self.idx.extend([a, a + 1, a + row, a + 1, a + row + 1, a + row]);
        }
    }

    /// A cone standing on `base` with a skirt underneath, for conifer tiers.
    fn cone(&mut self, base_c: Vec3, height: f32, radius: f32, sides: u32, colour: Vec3, droop: f32) {
        let start = self.pos.len() as u32;
        let apex = base_c + Vec3::Y * height;
        let slope = radius / height;
        for s in 0..=sides {
            let th = std::f32::consts::TAU * s as f32 / sides as f32;
            let jag = 1.0 + 0.18 * (self.rnd() - 0.5);
            let d = Vec3::new(th.cos(), 0.0, th.sin());
            let rim = base_c + d * radius * jag - Vec3::Y * droop;
            let n = (d + Vec3::Y * slope).normalize();
            let dab = 0.85 + 0.3 * self.rnd();
            self.pos.extend([rim, apex]);
            self.nrm.extend([n, (n + Vec3::Y).normalize()]);
            self.col.extend([colour * 0.75 * dab, colour * 1.2]);
        }
        for s in 0..sides {
            let a = start + s * 2;
            self.idx.extend([a, a + 1, a + 2]);
        }
        // the underside, a shallow dark cone toward the trunk
        let hub = self.pos.len() as u32;
        self.pos.push(base_c + Vec3::Y * (height * 0.15));
        self.nrm.push(-Vec3::Y);
        self.col.push(colour * 0.5);
        for s in 0..sides {
            let a = start + s * 2;
            self.idx.extend([hub, a + 2, a]);
        }
    }

    /// Faces pointing in: turned round to face their normals.
    fn into_mesh(mut self) -> Mesh {
        for t in self.idx.chunks_exact_mut(3) {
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
            .with_inserted_indices(Indices::U32(self.idx))
    }
}

fn smooth01(x: f32) -> f32 {
    let t = x.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn leaf_colour(variant: u32) -> Vec3 {
    [srgb(0.36, 0.64, 0.16), srgb(0.27, 0.56, 0.17), srgb(0.52, 0.70, 0.14), srgb(0.30, 0.60, 0.25)][variant as usize % 4]
}

const BARK: (f32, f32, f32) = (0.36, 0.26, 0.19);

/// Round-headed tree: canopy centred 4.6 m up, about 3 m across (at size 1).
fn broadleaf(g: &mut Geo, variant: u32, lod: usize) {
    let leaf = leaf_colour(variant);
    let bark = srgb(BARK.0, BARK.1, BARK.2);
    let mass = Vec3::new(0.0, 4.6, 0.0);
    let r = 3.0;
    let lean = Vec3::new(g.rnd() - 0.5, 0.0, g.rnd() - 0.5) * 0.5;
    g.limb(Vec3::ZERO, Vec3::new(0.0, 4.4, 0.0) + lean, 0.3, 0.17, [7, 5, 4][lod], bark);
    match lod {
        0 => {
            g.blob(mass + Vec3::Y * 0.2, Vec3::splat(r * 0.72), 12, 8, leaf * 0.85, mass, 0.12, 0.8);
            for k in 0..7 {
                let a = k as f32 * 2.4 + g.rnd();
                let up = g.rnd() * 1.4 - 0.5;
                let off = Vec3::new(a.cos(), up, a.sin()).normalize() * r * (0.45 + 0.15 * g.rnd());
                let s = r * (0.42 + 0.16 * g.rnd());
                g.blob(mass + off, Vec3::new(s, s * 0.85, s), 11, 7, leaf, mass, 0.15, 0.8);
            }
            // a couple of branches showing under the crown
            for k in 0..3 {
                let a = k as f32 * 2.1 + g.rnd();
                let from = Vec3::new(0.0, 2.6 + 0.6 * k as f32, 0.0) + lean * 0.6;
                g.limb(from, from + Vec3::new(a.cos() * 1.6, 1.2, a.sin() * 1.6), 0.11, 0.05, 4, bark);
            }
        }
        1 => {
            g.blob(mass, Vec3::splat(r * 0.8), 8, 6, leaf * 0.95, mass, 0.12, 0.45);
            for k in 0..3 {
                let a = k as f32 * 2.1 + g.rnd();
                let off = Vec3::new(a.cos(), 0.3, a.sin()) * r * 0.45;
                g.blob(mass + off, Vec3::splat(r * 0.5), 7, 5, leaf, mass, 0.12, 0.45);
            }
        }
        _ => g.blob(mass, Vec3::new(r, r * 0.88, r), 7, 5, leaf, mass, 0.1, 0.35),
    }
}

/// Spruce: tiers of cones from 1.2 m to about 9 m.
fn conifer(g: &mut Geo, variant: u32, lod: usize) {
    let needles = [srgb(0.14, 0.42, 0.27), srgb(0.18, 0.47, 0.24), srgb(0.12, 0.38, 0.30), srgb(0.20, 0.45, 0.22)][variant as usize % 4];
    let bark = srgb(BARK.0 * 0.8, BARK.1 * 0.8, BARK.2 * 0.8);
    g.limb(Vec3::ZERO, Vec3::new(0.0, 3.0, 0.0), 0.22, 0.16, [6, 4, 3][lod], bark);
    let tiers: &[(f32, f32, f32)] = match lod {
        0 => &[(1.2, 3.4, 2.3), (2.8, 3.0, 1.85), (4.3, 2.7, 1.45), (5.7, 2.5, 1.05), (7.0, 2.0, 0.65)],
        1 => &[(1.2, 4.6, 2.2), (3.9, 3.8, 1.5), (6.3, 2.7, 0.85)],
        _ => &[(1.0, 8.0, 2.1)],
    };
    let sides = [11, 7, 6][lod];
    for (k, &(y, h, r)) in tiers.iter().enumerate() {
        let shade = 0.85 + 0.15 * k as f32 / tiers.len() as f32;
        let jitter = 0.92 + 0.16 * g.rnd();
        g.cone(Vec3::new(0.0, y, 0.0), h, r * jitter, sides, needles * shade, 0.25 * r);
    }
}

/// A rounded shrub about 2 m across, centred 0.8 m up.
fn bush(g: &mut Geo, variant: u32, lod: usize) {
    let leaf = leaf_colour(variant + 1) * 1.05;
    let mass = Vec3::new(0.0, 0.8, 0.0);
    match lod {
        0 => {
            for k in 0..4 {
                let a = k as f32 * 1.9 + g.rnd();
                let off = Vec3::new(a.cos() * 0.45, 0.1 * g.rnd(), a.sin() * 0.45);
                let s = 0.65 + 0.2 * g.rnd();
                g.blob(mass + off, Vec3::new(s, s * 0.8, s), 9, 6, leaf, mass, 0.15, 0.55);
            }
        }
        _ => g.blob(mass, Vec3::new(1.1, 0.85, 1.1), 7, 4, leaf, mass, 0.12, 0.4),
    }
}

/// A weathered boulder, a unit across before scaling.
fn rock(g: &mut Geo, variant: u32, lod: usize) {
    let tone = [srgb(0.58, 0.55, 0.52), srgb(0.52, 0.50, 0.50), srgb(0.62, 0.57, 0.50), srgb(0.50, 0.49, 0.53)][variant as usize % 4];
    let (se, st) = [(10, 7), (6, 4), (5, 3)][lod];
    g.blob(Vec3::new(0.0, 0.35, 0.0), Vec3::new(0.6, 0.5, 0.55), se, st, tone, Vec3::new(0.0, 0.2, 0.0), 0.22, 0.35);
    // lichen and moss on top
    let moss = srgb(0.42, 0.5, 0.22);
    for (i, n) in g.nrm.clone().iter().enumerate() {
        let k = hash2(IVec2::new(i as i32, variant as i32), 9);
        if n.y > 0.55 && k < 0.6 {
            g.col[i] = g.col[i].lerp(moss, 0.55);
        }
    }
}
