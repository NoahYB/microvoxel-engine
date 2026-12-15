//! Rocks, built from lumpy blobs, each at three levels of detail. Colour
//! lives in the vertices, speckled vertex by vertex so a stone reads as dabs
//! of paint rather than a smooth shell.

use bevy::{asset::RenderAssetUsages, mesh::Indices, prelude::*, render::render_resource::PrimitiveTopology};

use crate::terrain::{hash2, pcg};

pub const VARIANTS: u32 = 4;
const LODS: usize = 3;

pub struct PropMeshes(Vec<Handle<Mesh>>);

impl PropMeshes {
    pub fn get(&self, variant: u32, lod: usize) -> Handle<Mesh> {
        self.0[(variant % VARIANTS) as usize * LODS + lod].clone()
    }
}

pub fn build(meshes: &mut Assets<Mesh>) -> PropMeshes {
    let mut v = vec![];
    for variant in 0..VARIANTS {
        for lod in 0..LODS {
            let mut g = Geo::new(pcg(variant * 7919 + 1));
            rock(&mut g, variant, lod);
            v.push(meshes.add(g.into_mesh()));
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
