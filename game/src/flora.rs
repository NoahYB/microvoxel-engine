//! Flower shapes for the meadow: one template mesh per species and level of
//! detail. The GPU draws thousands of copies of each, bending the stems in the
//! wind and tinting the petals per flower.
//!
//! Templates are Y-up with the root at the origin. Head parts are stored
//! relative to the top of the stem with the flower facing +Y, so the shader can
//! tilt the whole head as one piece; stem parts carry how far up the stem they
//! sit, so they can bend.

use bevy::math::{Quat, Vec3, vec3};
use bytemuck::{Pod, Zeroable};
use std::f32::consts::{PI, TAU};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
pub struct TVert {
    /// position, height up the stem (0..1)
    pub pos: [f32; 4],
    /// normal, part
    pub nrm: [f32; 4],
    /// colour (a shade multiplier for tinted parts), stem height of the template
    pub col: [f32; 4],
}

// How the shader treats a vertex.
/// bends with the stem, colour baked
const STEM: f32 = 0.0;
/// part of the head, takes the flower's own colour (`col` is a shade)
const PETAL: f32 = 1.0;
/// part of the head, colour baked
const HEART: f32 = 2.0;
/// on a flowering spike: bends with the stem, takes the flower's colour
const SPIKE_PETAL: f32 = 3.0;
/// on a flowering spike, colour baked
const SPIKE_PART: f32 = 4.0;

pub const SPECIES: usize = 7;
pub const DETAILS: usize = 3;

pub struct Template {
    pub verts: Vec<TVert>,
    pub idx: Vec<u32>,
    stem_h: f32,
}

fn srgb(c: u32) -> Vec3 {
    let f = |s: u32| ((s & 255) as f32 / 255.0).powf(2.2);
    vec3(f(c >> 16), f(c >> 8), f(c))
}

fn grey(s: f32) -> Vec3 {
    Vec3::splat(s)
}

fn smooth(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

impl Template {
    fn new(stem_h: f32) -> Self {
        Template { verts: vec![], idx: vec![], stem_h }
    }

    fn is_head(part: f32) -> bool {
        part == PETAL || part == HEART
    }

    fn vert(&mut self, p: Vec3, n: Vec3, part: f32, c: Vec3) -> u32 {
        let h = if Self::is_head(part) { 1.0 } else { (p.y / self.stem_h).clamp(0.0, 1.0) };
        self.verts.push(TVert { pos: [p.x, p.y, p.z, h], nrm: [n.x, n.y, n.z, part], col: [c.x, c.y, c.z, self.stem_h] });
        self.verts.len() as u32 - 1
    }

    /// A smooth surface over u, v in 0..1. `f` gives position and colour;
    /// normals come from the surface itself, turned to face `facing(u, v)`.
    fn sheet(&mut self, nu: usize, nv: usize, part: f32, f: impl Fn(f32, f32) -> (Vec3, Vec3), facing: impl Fn(f32, f32) -> Vec3) {
        let base = self.verts.len() as u32;
        let e = 1e-3;
        for i in 0..=nu {
            for j in 0..=nv {
                let (u, v) = (i as f32 / nu as f32, j as f32 / nv as f32);
                let (p, c) = f(u, v);
                let du = f((u + e).min(1.0), v).0 - f((u - e).max(0.0), v).0;
                let dv = f(u, (v + e).min(1.0)).0 - f(u, (v - e).max(0.0)).0;
                let want = facing(u, v);
                let mut n = du.cross(dv).normalize_or(want);
                if n.dot(want) < 0.0 {
                    n = -n;
                }
                self.vert(p, n, part, c);
            }
        }
        let row = nv as u32 + 1;
        for i in 0..nu as u32 {
            for j in 0..nv as u32 {
                let a = base + i * row + j;
                let b = a + row;
                self.idx.extend([a, b, b + 1, a, b + 1, a + 1]);
            }
        }
    }

    fn tri(&mut self, p: [Vec3; 3], part: f32, c: Vec3, facing: Vec3) {
        let mut n = (p[1] - p[0]).cross(p[2] - p[0]).normalize_or(facing);
        if n.dot(facing) < 0.0 {
            n = -n;
        }
        let i = [self.vert(p[0], n, part, c), self.vert(p[1], n, part, c), self.vert(p[2], n, part, c)];
        self.idx.extend(i);
    }

    /// A round stem from the ground to the head.
    fn stem(&mut self, sides: usize, rings: usize, radius: f32, c: Vec3) {
        let h = self.stem_h;
        self.sheet(
            rings,
            sides,
            STEM,
            |u, v| {
                let a = v * TAU;
                let r = radius * (1.0 - 0.35 * u);
                (vec3(r * a.cos(), u * h, r * a.sin()), c * (0.8 + 0.3 * u))
            },
            |_, v| vec3((v * TAU).cos(), 0.0, (v * TAU).sin()),
        );
    }

    /// A leaf springing from the stem at height `at`, arching out and down.
    fn leaf(&mut self, at: f32, angle: f32, len: f32, width: f32, nu: usize, c: Vec3) {
        let out = vec3(angle.cos(), 0.0, angle.sin());
        let side = vec3(-angle.sin(), 0.0, angle.cos());
        let dir = (out * 0.8 + Vec3::Y * 0.55).normalize();
        let root = Vec3::Y * at + out * 0.002;
        self.sheet(
            nu,
            2,
            STEM,
            |u, v| {
                let s = (v - 0.5) * 2.0;
                let w = width * (PI * (0.08 + 0.92 * u)).sin().max(0.0).powf(0.7);
                // folded along the midrib
                let p = root + dir * (u * len) - Vec3::Y * (0.45 * len * u * u) + side * s * w + Vec3::Y * (0.25 * w * (1.0 - s.abs()));
                (p, c * (0.85 + 0.25 * u))
            },
            |_, _| Vec3::Y,
        );
    }

    /// A ring of petals around the head; `shape(u, v, k)` gives radius, angle and
    /// height for petal k at (u along it, v across it), plus its shade.
    fn petals(&mut self, n: usize, nu: usize, nv: usize, shape: impl Fn(f32, f32, usize) -> (f32, f32, f32, f32)) {
        for k in 0..n {
            self.sheet(
                nu,
                nv,
                PETAL,
                |u, v| {
                    let (r, a, y, s) = shape(u, v, k);
                    (vec3(r * a.cos(), y, r * a.sin()), grey(s))
                },
                |_, _| Vec3::Y,
            );
        }
    }

    /// A low dome at the heart of the flower.
    fn dome(&mut self, nu: usize, nv: usize, radius: f32, height: f32, lift: f32, part: f32, c: impl Fn(f32) -> Vec3) {
        self.sheet(
            nu,
            nv,
            part,
            |u, v| {
                let a = v * TAU;
                let r = radius * u;
                (vec3(r * a.cos(), lift + height * (1.0 - u * u), r * a.sin()), c(u))
            },
            |_, _| Vec3::Y,
        );
    }

    /// A far-away flower: one flat dab of colour, larger than life like a
    /// painter's brush mark, with an optional centre.
    fn dab(&mut self, radius: f32, centre: Option<(f32, Vec3)>) {
        self.sheet(
            1,
            6,
            PETAL,
            |u, v| {
                let a = v * TAU;
                let r = radius * u;
                (vec3(r * a.cos(), 0.15 * r, r * a.sin()), grey(1.0))
            },
            |_, _| Vec3::Y,
        );
        if let Some((r, c)) = centre {
            self.dome(1, 4, r, 0.0, 0.002 + 0.15 * radius, HEART, |_| c);
        }
    }

    /// A flowering spike seen from afar: two crossed strips of colour.
    fn spike_dab(&mut self, from: f32, width: f32) {
        let (h0, h1) = (from * self.stem_h, self.stem_h);
        for a in [0.0f32, PI / 2.0] {
            let side = vec3(a.cos(), 0.0, a.sin());
            let face = vec3(-a.sin(), 0.0, a.cos());
            self.sheet(
                1,
                1,
                SPIKE_PETAL,
                |u, v| {
                    let w = width * (1.0 - 0.7 * u);
                    (Vec3::Y * (h0 + (h1 - h0) * u) + side * (v - 0.5) * 2.0 * w, grey(0.9 + 0.2 * u))
                },
                |_, _| face,
            );
        }
    }
}

fn stem_green() -> Vec3 {
    srgb(0x456b2a)
}

fn leaf_green() -> Vec3 {
    srgb(0x4a7530)
}

/// Field poppy: four big crinkled petals cupped round a dark seed head ringed
/// with black stamens, each petal blotched dark at its base.
fn poppy(detail: usize) -> Template {
    let mut t = Template::new(0.5);
    let r = 0.05;
    if detail == 2 {
        t.dab(r * 1.7, Some((r * 0.35, srgb(0x2a2020))));
        return t;
    }
    t.stem([5, 3][detail], [5, 2][detail], 0.0035, stem_green());
    if detail == 0 {
        t.leaf(0.1, 0.6, 0.09, 0.014, 3, leaf_green());
        t.leaf(0.2, 3.5, 0.075, 0.012, 3, leaf_green());
    }
    let (nu, nv) = [(4, 4), (1, 2)][detail];
    t.petals(4, nu, nv, |u, v, k| {
        let inner = k % 2 == 0;
        let rk = if inner { 0.88 * r } else { r };
        let rad = r * 0.1 + u * (rk - r * 0.1);
        let half = 0.5 + 0.48 * (PI * (0.12 + 0.76 * u)).sin();
        let a = k as f32 * PI / 2.0 + 0.3 + (v - 0.5) * 2.0 * half;
        let ruffle = 0.0035 * (v * PI * 4.0 + k as f32 * 1.7).sin() * u * u;
        let y = if inner { 0.007 } else { 0.0 } + 0.6 * r * (rad / r).powi(2) + ruffle;
        let shade = (0.1 + 0.9 * smooth(0.1, 0.32, u)) * (1.0 + 0.08 * u);
        (rad, a, y, shade)
    });
    if detail == 0 {
        // seed head with its rayed cap, and the ring of stamens
        t.dome(2, 8, 0.011, 0.008, 0.004, HEART, |u| srgb(0x3a4626).lerp(srgb(0x2c2436), u * 0.6));
        for k in 0..16 {
            let a = k as f32 * TAU / 16.0;
            let at = |rad: f32, da: f32, y: f32| vec3(rad * (a + da).cos(), y, rad * (a + da).sin());
            t.tri([at(0.0105, -0.09, 0.004), at(0.0105, 0.09, 0.004), at(0.019, 0.0, 0.012)], HEART, srgb(0x15101a), Vec3::Y);
        }
    } else {
        t.dome(1, 5, 0.013, 0.006, 0.004, HEART, |_| srgb(0x241c24));
    }
    t
}

/// Cosmos: eight broad, notched petals of rose or magenta round a small gold
/// button.
fn cosmos(detail: usize) -> Template {
    let mut t = Template::new(0.58);
    let r = 0.045;
    if detail == 2 {
        t.dab(r * 1.6, Some((r * 0.25, srgb(0xe8b020))));
        return t;
    }
    t.stem([4, 3][detail], [5, 2][detail], 0.0028, stem_green());
    if detail == 0 {
        t.leaf(0.18, 1.0, 0.07, 0.004, 3, leaf_green());
        t.leaf(0.3, 4.0, 0.06, 0.004, 3, leaf_green());
    }
    let (nu, nv) = [(3, 2), (1, 1)][detail];
    t.petals(8, nu, nv, |u, v, k| {
        let across = (v - 0.5) * 2.0;
        // notched tip: the middle of each petal stops a little short
        let rad = r * 0.15 + u * r * 0.85 * (1.0 - 0.1 * u * (1.0 - across.abs()));
        let half = (TAU / 16.0) * 0.95 * (0.55 + 0.45 * u);
        let a = k as f32 * TAU / 8.0 + across * half;
        let y = 0.14 * r * (rad / r).powi(2);
        (rad, a, y, 0.78 + 0.27 * u)
    });
    t.dome([2, 1][detail], [8, 5][detail], 0.009, 0.005, 0.002, HEART, |u| srgb(0xe0a018).lerp(srgb(0xf4c640), u));
    t
}

/// Bellflower: lilac bells nodding along the upper stem.
fn campanula(detail: usize) -> Template {
    let mut t = Template::new(0.5);
    if detail == 2 {
        t.spike_dab(0.5, 0.03);
        return t;
    }
    t.stem([4, 3][detail], [6, 3][detail], 0.0024, stem_green());
    if detail == 0 {
        t.leaf(0.08, 2.0, 0.06, 0.006, 2, leaf_green());
    }
    let n = [5, 3][detail];
    let (nu, nv) = [(3, 6), (1, 4)][detail];
    for i in 0..n {
        let f = i as f32 / (n - 1) as f32;
        let at = (0.55 + 0.42 * f) * t.stem_h;
        let a = i as f32 * 2.4;
        let out = vec3(a.cos(), 0.0, a.sin());
        let attach = Vec3::Y * at + out * 0.008;
        let axis = (out * 0.8 - Vec3::Y * 0.6).normalize();
        let e1 = axis.cross(Vec3::Y).normalize();
        let e2 = axis.cross(e1);
        let len = 0.026 * (1.0 - 0.3 * f);
        t.sheet(
            nu,
            nv,
            SPIKE_PETAL,
            |u, v| {
                let th = v * TAU;
                let rad = (0.003 + 0.011 * u.powf(1.4)) * (1.0 + 0.2 * u.powi(3) * (5.0 * th).cos()) * (1.0 - 0.3 * f);
                (attach + axis * (u * len) + (e1 * th.cos() + e2 * th.sin()) * rad, grey(0.8 + 0.3 * u))
            },
            |u, v| {
                let th = v * TAU;
                (e1 * th.cos() + e2 * th.sin() - axis * 0.3 * u).normalize()
            },
        );
    }
    t
}

/// Lupin: a tapering spike of violet pea-flowers, whorl upon whorl.
fn lupine(detail: usize) -> Template {
    let mut t = Template::new(0.62);
    if detail == 2 {
        t.spike_dab(0.45, 0.04);
        return t;
    }
    t.stem([4, 3][detail], [6, 3][detail], 0.003, stem_green());
    if detail == 0 {
        // palmate leaves low down
        for k in 0..5 {
            t.leaf(0.12, k as f32 * TAU / 5.0, 0.05, 0.007, 2, leaf_green());
        }
    }
    let (whorls, per) = [(12, 6), (7, 4)][detail];
    for i in 0..whorls {
        let f = i as f32 / (whorls - 1) as f32;
        let at = (0.46 + 0.52 * f) * t.stem_h;
        let ring = 0.008 + 0.02 * (1.0 - f).powf(0.8);
        let size = 0.012 * (1.0 - 0.45 * f);
        for j in 0..per {
            let a = j as f32 * TAU / per as f32 + i as f32 * 0.6;
            let out = vec3(a.cos(), 0.0, a.sin());
            let side = vec3(-a.sin(), 0.0, a.cos());
            let c = Vec3::Y * at + out * ring;
            // the banner petal, cupped and turned outward
            t.sheet(
                1,
                [2, 1][detail],
                SPIKE_PETAL,
                |u, v| {
                    let s = (v - 0.5) * 2.0;
                    (c + side * s * size + Vec3::Y * (u - 0.25) * 1.7 * size + out * (0.004 * u - 0.003 * s * s), grey(0.8 + 0.45 * f))
                },
                |_, _| out,
            );
            if detail == 0 {
                // pale keel beneath it
                t.tri([c - side * 0.3 * size, c + side * 0.3 * size, c + out * 1.3 * size - Vec3::Y * 0.5 * size], SPIKE_PART, srgb(0xe4e0f0), out);
            }
        }
    }
    t
}

/// Cornflower: a ring of ragged blue trumpets over a dark tuft, on a scaly
/// green cup.
fn cornflower(detail: usize) -> Template {
    let mut t = Template::new(0.5);
    if detail == 2 {
        t.dab(0.05, None);
        return t;
    }
    t.stem([4, 3][detail], [5, 2][detail], 0.0025, srgb(0x5c7048));
    if detail == 0 {
        t.leaf(0.15, 0.5, 0.08, 0.0035, 3, srgb(0x667a52));
        t.leaf(0.26, 3.6, 0.06, 0.003, 3, srgb(0x667a52));
        // the scaly cup under the head
        t.sheet(
            1,
            6,
            HEART,
            |u, v| {
                let a = v * TAU;
                let r = 0.004 + 0.006 * u;
                (vec3(r * a.cos(), -0.013 + 0.013 * u, r * a.sin()), srgb(0x4c5634))
            },
            |_, v| vec3((v * TAU).cos(), -0.3, (v * TAU).sin()),
        );
    }
    let n = [9, 7][detail];
    let (nu, nv) = [(3, 2), (1, 1)][detail];
    t.petals(n, nu, nv, |u, v, k| {
        let across = (v - 0.5) * 2.0;
        // ragged, toothed ends
        let rad = 0.004 + u * 0.03 * (1.0 + 0.16 * (v * 3.0 * PI).sin().abs() * u);
        let half = (TAU / n as f32) * 0.5 * (0.35 + 0.75 * u);
        let a = k as f32 * TAU / n as f32 + across * half;
        // each floret is a little trumpet: folded down its middle
        let y = 0.004 + 0.38 * rad - 0.003 * (1.0 - across.abs()) * u;
        (rad, a, y, 0.8 + 0.3 * u)
    });
    if detail == 0 {
        for k in 0..7 {
            let a = k as f32 * TAU / 7.0;
            let at = |r: f32, da: f32, y: f32| vec3(r * (a + da).cos(), y, r * (a + da).sin());
            t.tri([at(0.0015, -0.4, 0.004), at(0.0015, 0.4, 0.004), at(0.006, 0.0, 0.017)], HEART, srgb(0x3a2c78), Vec3::Y);
        }
    } else {
        t.dome(1, 4, 0.005, 0.006, 0.004, HEART, |_| srgb(0x3a2c78));
    }
    t
}

/// Ox-eye daisy: many slim white rays round a domed golden disc.
fn daisy(detail: usize) -> Template {
    let mut t = Template::new(0.42);
    if detail == 2 {
        t.dab(0.045, Some((0.015, srgb(0xf0b020))));
        return t;
    }
    t.stem([4, 3][detail], [5, 2][detail], 0.0026, stem_green());
    if detail == 0 {
        t.leaf(0.06, 1.2, 0.05, 0.006, 2, leaf_green());
        t.leaf(0.12, 4.1, 0.045, 0.005, 2, leaf_green());
    }
    let n = [18, 10][detail];
    let (nu, nv) = [(2, 1), (1, 1)][detail];
    for k in 0..n {
        let a = k as f32 * TAU / n as f32;
        let dir = vec3(a.cos(), 0.0, a.sin());
        let perp = vec3(-a.sin(), 0.0, a.cos());
        t.sheet(
            nu,
            nv,
            PETAL,
            |u, v| {
                let hw = 0.0045 * (PI * (0.1 + 0.85 * u)).sin().max(0.0).sqrt() * if detail == 1 { 1.6 } else { 1.0 };
                let r = 0.008 + u * 0.026;
                (dir * r + perp * (v - 0.5) * 2.0 * hw + Vec3::Y * (0.004 * u - 0.006 * u * u), grey(0.9 + 0.1 * u))
            },
            |_, _| Vec3::Y,
        );
    }
    t.dome([2, 1][detail], [10, 6][detail], 0.0095, 0.005, 0.001, HEART, |u| srgb(0xd89a10).lerp(srgb(0xf6c62a), u));
    t
}

/// Buttercup: five glossy petals in a deep little bowl.
fn buttercup(detail: usize) -> Template {
    let mut t = Template::new(0.36);
    let r = 0.024;
    if detail == 2 {
        t.dab(r * 1.8, None);
        return t;
    }
    t.stem([4, 3][detail], [4, 2][detail], 0.0024, stem_green());
    if detail == 0 {
        t.leaf(0.05, 0.3, 0.045, 0.016, 3, leaf_green());
        t.leaf(0.05, 2.5, 0.04, 0.014, 3, leaf_green());
    }
    let (nu, nv) = [(3, 3), (1, 2)][detail];
    t.petals(5, nu, nv, |u, v, k| {
        let rad = r * 0.15 + u * r * 0.85;
        let half = (TAU / 10.0) * 0.98 * (0.5 + 0.5 * (PI * (0.15 + 0.85 * u)).sin());
        let a = k as f32 * TAU / 5.0 + (v - 0.5) * 2.0 * half;
        let y = 0.8 * r * (rad / r).powf(1.6);
        // glossy: brighter toward the rim
        (rad, a, y, 0.82 + 0.34 * u)
    });
    if detail == 0 {
        t.dome(1, 6, 0.006, 0.004, 0.002, HEART, |_| srgb(0xa8b030));
        for k in 0..10 {
            let a = k as f32 * TAU / 10.0;
            let at = |rad: f32, da: f32, y: f32| vec3(rad * (a + da).cos(), y, rad * (a + da).sin());
            t.tri([at(0.004, -0.15, 0.004), at(0.004, 0.15, 0.004), at(0.008, 0.0, 0.009)], HEART, srgb(0xf2c81c), Vec3::Y);
        }
    }
    t
}

const MAKERS: [fn(usize) -> Template; SPECIES] = [poppy, cosmos, campanula, lupine, cornflower, daisy, buttercup];

pub const POPPY: usize = 0;
pub const CORNFLOWER: usize = 4;
pub const DAISY: usize = 5;
pub const BUTTERCUP: usize = 6;

/// Every template, species-major: `species * DETAILS + detail`.
pub fn templates() -> Vec<Template> {
    MAKERS.iter().flat_map(|m| (0..DETAILS).map(move |d| m(d))).collect()
}

/// A flower as an ordinary mesh, for the ones you pick, carry and hang up:
/// `height` tall, its head `head` times life size and nodding `nod` radians
/// toward +x, petals `petal` (linear colour). Returns positions, normals,
/// linear colours and indices.
#[allow(clippy::type_complexity)]
pub fn plain(species: usize, petal: Vec3, height: f32, head: f32, nod: f32) -> (Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<[f32; 4]>, Vec<u32>) {
    let t = MAKERS[species](0);
    let scale = height / t.stem_h;
    let turn = Quat::from_rotation_arc(Vec3::Y, vec3(nod.sin(), nod.cos(), 0.0));
    let (mut pos, mut nrm, mut col) = (vec![], vec![], vec![]);
    for v in &t.verts {
        let part = v.nrm[3];
        let (mut p, mut n) = (Vec3::from_slice(&v.pos[..3]), Vec3::from_slice(&v.nrm[..3]));
        if Template::is_head(part) {
            p = Vec3::Y * t.stem_h + turn * (p * head / scale);
            n = turn * n;
        }
        let c = Vec3::from_slice(&v.col[..3]);
        let c = if part == PETAL || part == SPIKE_PETAL { petal * c } else { c };
        pos.push((p * scale).to_array());
        nrm.push(n.to_array());
        col.push([c.x, c.y, c.z, 1.0]);
    }
    (pos, nrm, col, t.idx)
}
