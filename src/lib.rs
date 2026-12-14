//! Procedural Breton village, shared by the Blender renderer (`src/main.rs`)
//! and the walk-around game (`game/`).
//!
//! Coordinates are Z-up metres; colours are sRGB `[f32; 3]` sampled from the painting.

pub mod game;
pub mod street;
pub mod textures;

// ---------------------------------------------------------------------------
// Palette (sRGB), sampled from / tuned to the painting
// ---------------------------------------------------------------------------

pub type C = [f32; 3];

pub fn hex(h: u32) -> C {
    [
        ((h >> 16) & 0xff) as f32 / 255.0,
        ((h >> 8) & 0xff) as f32 / 255.0,
        (h & 0xff) as f32 / 255.0,
    ]
}

pub mod pal {
    // sky
    pub const SKY_TOP: u32 = 0x2a86b0;
    pub const SKY_MID: u32 = 0x3f95b2;
    pub const SKY_HORIZON: u32 = 0x74adb8;
    pub const CLOUD: u32 = 0xf1e9d8;
    pub const CLOUD_SHADE: u32 = 0xc9c6c4;
    // walls
    pub const WALL_CREAM: u32 = 0xf2dcb4;
    pub const WALL_PEACH: u32 = 0xe8c9a0;
    pub const WALL_TAN: u32 = 0xd6b68c;
    pub const WALL_LAV: u32 = 0xb4aec4;
    pub const WALL_BLUE: u32 = 0x9aacbf;
    pub const WALL_GREYBLUE: u32 = 0xa9bab8;
    pub const WALL_STONE: u32 = 0xb3b49e;
    // roofs
    pub const ROOF_PALE: u32 = 0xe8e0e2;
    pub const ROOF_TAN: u32 = 0xc9a98b;
    pub const ROOF_PURPLE: u32 = 0x7d7fa8;
    pub const ROOF_SLATE: u32 = 0x9696b4;
    pub const ROOF_SAND: u32 = 0xdcc4a2;
    // details
    pub const WINDOW: u32 = 0x3d3236;
    pub const DOOR: u32 = 0x6a4a3c;
    // field
    pub const OCHRE: u32 = 0xc4a54c;
    pub const YELLOW: u32 = 0xd8c460;
    pub const OLIVE: u32 = 0x9c9a4c;
    pub const GREEN: u32 = 0x86a24e;
    pub const LGREEN: u32 = 0xa7c065;
    pub const MEADOW: u32 = 0x93b858;
    pub const SIENNA: u32 = 0xb5824e;
    pub const EARTH: u32 = 0xc9a079;
    pub const ROSE: u32 = 0xc99a86;
    pub const BLUEGREEN: u32 = 0x6e9c8c;
    pub const HAZE: u32 = 0x9fbb82;
    pub const HAZE_FAR: u32 = 0xa3bca0;
    // vegetation / flowers
    pub const TREE_DARK: u32 = 0x233a22;
    pub const TREE: u32 = 0x2f4a2a;
    pub const TREE_LIGHT: u32 = 0x4d6a34;
    pub const POPPY: u32 = 0xd2402a;
    pub const POPPY_DARK: u32 = 0xa83220;
    pub const ORANGE: u32 = 0xe0713a;
    pub const CORNFLOWER: u32 = 0x4f86c6;
    pub const WHITE: u32 = 0xefe3cf;
}

pub fn mix(a: C, b: C, t: f32) -> C {
    let t = t.clamp(0.0, 1.0);
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]
}


pub fn srgb_to_linear(c: C) -> C {
    let f = |v: f32| {
        let v = v.clamp(0.0, 1.0);
        if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) }
    };
    [f(c[0]), f(c[1]), f(c[2])]
}

pub fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

// ---------------------------------------------------------------------------
// Randomness + noise
// ---------------------------------------------------------------------------

pub struct Rng(std::cell::Cell<u64>);
impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(std::cell::Cell::new(seed.wrapping_mul(0x9E3779B97F4A7C15) | 1))
    }
    pub fn next(&self) -> u64 {
        let mut x = self.0.get();
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0.set(x);
        x
    }
    pub fn f(&self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
    pub fn range(&self, a: f32, b: f32) -> f32 {
        a + (b - a) * self.f()
    }
    pub fn chance(&self, p: f32) -> bool {
        self.f() < p
    }
    pub fn pick<T: Copy>(&self, xs: &[T]) -> T {
        xs[(self.next() % xs.len() as u64) as usize]
    }
    /// Jitter a colour's value and warmth a little, like uneven paint.
    pub fn jitter(&self, c: C, amt: f32) -> C {
        let k = 1.0 + self.range(-amt, amt);
        let w = self.range(-amt, amt) * 0.5;
        [(c[0] * k + w).clamp(0.0, 1.0), (c[1] * k).clamp(0.0, 1.0), (c[2] * k - w).clamp(0.0, 1.0)]
    }
}

pub fn hash2(x: i32, y: i32, seed: u32) -> f32 {
    let mut h = (x as u32).wrapping_mul(374_761_393)
        ^ (y as u32).wrapping_mul(668_265_263)
        ^ seed.wrapping_mul(2_246_822_519);
    h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
    h ^= h >> 16;
    (h & 0xff_ffff) as f32 / 16_777_216.0
}

pub fn vnoise(x: f32, y: f32, seed: u32) -> f32 {
    let (xf, yf) = (x.floor(), y.floor());
    let (i, j) = (xf as i32, yf as i32);
    let (fx, fy) = (x - xf, y - yf);
    let (sx, sy) = (fx * fx * (3.0 - 2.0 * fx), fy * fy * (3.0 - 2.0 * fy));
    let a = hash2(i, j, seed);
    let b = hash2(i + 1, j, seed);
    let c = hash2(i, j + 1, seed);
    let d = hash2(i + 1, j + 1, seed);
    let top = a + (b - a) * sx;
    let bot = c + (d - c) * sx;
    top + (bot - top) * sy
}

pub fn fbm(x: f32, y: f32, seed: u32, octaves: u32) -> f32 {
    let (mut sum, mut amp, mut norm, mut freq) = (0.0, 0.5, 0.0, 1.0);
    for o in 0..octaves {
        sum += amp * vnoise(x * freq + o as f32 * 17.3, y * freq - o as f32 * 9.1, seed + o);
        norm += amp;
        amp *= 0.5;
        freq *= 2.03;
    }
    sum / norm
}

/// Stretch fbm's narrow 0.3..0.7 range back out to roughly 0..1.
pub fn spread(n: f32) -> f32 {
    ((n - 0.5) * 2.4 + 0.5).clamp(0.0, 0.999)
}

pub fn pick_pal(pal: &[u32], t: f32) -> C {
    let i = ((t * pal.len() as f32) as usize).min(pal.len() - 1);
    hex(pal[i])
}

// ---------------------------------------------------------------------------
// Mesh objects
// ---------------------------------------------------------------------------

pub struct Obj {
    pub name: String,
    pub verts: Vec<[f32; 3]>,
    pub cols: Vec<C>, // sRGB per vertex
    /// planar texture coordinates in metres, one per vertex
    pub uvs: Vec<[f32; 2]>,
    /// optional explicit normals (otherwise computed by the consumer)
    pub normals: Vec<[f32; 3]>,
    pub faces: Vec<Vec<u32>>,
    pub camera_visible: bool,
}
impl Obj {
    pub fn new(name: &str) -> Self {
        Obj { name: name.into(), verts: vec![], cols: vec![], uvs: vec![], normals: vec![], faces: vec![], camera_visible: true }
    }
    /// A flat-coloured face with its own vertices, UV-mapped by projecting onto its plane.
    pub fn face(&mut self, pts: &[[f32; 3]], col: C) {
        let base = self.verts.len() as u32;
        let uv = planar_uv(pts);
        for (p, t) in pts.iter().zip(uv) {
            self.verts.push(*p);
            self.cols.push(col);
            self.uvs.push(t);
        }
        self.faces.push((0..pts.len() as u32).map(|i| base + i).collect());
    }
    /// Append another object, rotated about Z by `yaw` degrees, scaled, and moved to `at`.
    pub fn append(&mut self, src: &Obj, at: [f32; 3], yaw: f32, scale: [f32; 3]) {
        let base = self.verts.len() as u32;
        let xf = Xf::new(at[0], at[1], at[2], yaw);
        for (i, v) in src.verts.iter().enumerate() {
            self.verts.push(xf.p([v[0] * scale[0], v[1] * scale[1], v[2] * scale[2]]));
            self.cols.push(src.cols[i]);
            self.uvs.push(src.uvs.get(i).copied().unwrap_or([0.0, 0.0]));
        }
        for f in &src.faces {
            self.faces.push(f.iter().map(|i| i + base).collect());
        }
    }
}

fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
fn norm3(a: [f32; 3]) -> [f32; 3] {
    let l = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt().max(1e-9);
    [a[0] / l, a[1] / l, a[2] / l]
}
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// World-space planar UVs (metres): walls run u along the wall and v up it,
/// slopes run u along the ridge and v up the slope, flat faces use x/y.
pub fn planar_uv(pts: &[[f32; 3]]) -> Vec<[f32; 2]> {
    if pts.len() < 3 {
        return vec![[0.0, 0.0]; pts.len()];
    }
    let n = norm3(cross3(sub3(pts[1], pts[0]), sub3(pts[2], pts[0])));
    let (t, b) = if n[2].abs() > 0.97 {
        ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0])
    } else {
        let t = norm3(cross3([0.0, 0.0, 1.0], n));
        (t, cross3(n, t))
    };
    pts.iter().map(|p| [dot3(*p, t), -dot3(*p, b)]).collect()
}

pub fn scale3(c: C, k: f32) -> C {
    [c[0] * k, c[1] * k, c[2] * k]
}

/// Rotation about Z then translation.
#[derive(Clone, Copy)]
pub struct Xf {
    pub o: [f32; 3],
    pub c: f32,
    pub s: f32,
}
impl Xf {
    pub fn new(x: f32, y: f32, z: f32, rot_deg: f32) -> Self {
        let r = rot_deg.to_radians();
        Xf { o: [x, y, z], c: r.cos(), s: r.sin() }
    }
    pub fn p(&self, l: [f32; 3]) -> [f32; 3] {
        [self.o[0] + l[0] * self.c - l[1] * self.s, self.o[1] + l[0] * self.s + l[1] * self.c, self.o[2] + l[2]]
    }
}

pub fn add_box(o: &mut Obj, xf: Xf, center: [f32; 3], size: [f32; 3], col: C, rng: &Rng, jit: f32) {
    let corner = |ix: u8, iy: u8, iz: u8| {
        xf.p([
            center[0] + (ix as f32 - 0.5) * size[0],
            center[1] + (iy as f32 - 0.5) * size[1],
            center[2] + (iz as f32 - 0.5) * size[2],
        ])
    };
    const FACES: [[(u8, u8, u8); 4]; 6] = [
        [(0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0)], // -z
        [(0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)], // +z
        [(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)], // -y
        [(1, 1, 0), (0, 1, 0), (0, 1, 1), (1, 1, 1)], // +y
        [(0, 1, 0), (0, 0, 0), (0, 0, 1), (0, 1, 1)], // -x
        [(1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1)], // +x
    ];
    for f in FACES {
        let pts: Vec<_> = f.iter().map(|&(a, b, c)| corner(a, b, c)).collect();
        let c = rng.jitter(col, jit);
        o.face(&pts, c);
    }
}

/// Triangular prism: base rectangle w (x) by d (y) at local z, ridge along x at height h.
/// `slope_col` colours the two sloped faces, `end_col` the triangular ends.
#[allow(clippy::too_many_arguments)]
pub fn add_prism(o: &mut Obj, xf: Xf, base: [f32; 3], w: f32, d: f32, h: f32, slope_col: C, end_col: C, rng: &Rng) {
    let l = |x: f32, y: f32, z: f32| xf.p([base[0] + x, base[1] + y, base[2] + z]);
    let (hw, hd) = (w / 2.0, d / 2.0);
    let v = [
        l(-hw, -hd, 0.0),
        l(hw, -hd, 0.0),
        l(hw, hd, 0.0),
        l(-hw, hd, 0.0),
        l(-hw, 0.0, h),
        l(hw, 0.0, h),
    ];
    o.face(&[v[0], v[1], v[5], v[4]], rng.jitter(slope_col, 0.04));
    o.face(&[v[2], v[3], v[4], v[5]], rng.jitter(slope_col, 0.04));
    o.face(&[v[3], v[0], v[4]], rng.jitter(end_col, 0.03));
    o.face(&[v[1], v[2], v[5]], rng.jitter(end_col, 0.03));
    o.face(&[v[0], v[3], v[2], v[1]], end_col);
}

/// Lumpy faceted blob (trees, bushes, shadow casters).
pub fn add_blob(o: &mut Obj, rng: &Rng, c: [f32; 3], r: f32, sc: [f32; 3], pal: &[u32], seed: u32) {
    let (lat, lon) = (7usize, 11usize);
    let mut pos = vec![[0.0f32; 3]; (lat + 1) * lon];
    for i in 0..=lat {
        let th = std::f32::consts::PI * i as f32 / lat as f32;
        for j in 0..lon {
            let ph = std::f32::consts::TAU * j as f32 / lon as f32;
            let n = [th.sin() * ph.cos(), th.sin() * ph.sin(), th.cos()];
            let k = r * (0.8 + 0.4 * vnoise(n[0] * 2.3 + seed as f32, n[1] * 2.3 + n[2] * 1.7, seed));
            pos[i * lon + j] = [c[0] + n[0] * k * sc[0], c[1] + n[1] * k * sc[1], c[2] + n[2] * k * sc[2]];
        }
    }
    for i in 0..lat {
        for j in 0..lon {
            let j2 = (j + 1) % lon;
            let (a, b, cc, d) = (pos[i * lon + j], pos[i * lon + j2], pos[(i + 1) * lon + j2], pos[(i + 1) * lon + j]);
            // brighter towards the top of the crown
            let up = 1.0 - i as f32 / lat as f32;
            let col = rng.jitter(mix(hex(rng.pick(pal)), hex(pal[pal.len() - 1]), up * 0.35), 0.08);
            if i == 0 {
                o.face(&[a, cc, d], col);
            } else if i == lat - 1 {
                o.face(&[a, b, d], col);
            } else {
                o.face(&[a, d, cc, b], col);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Buildings
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub struct House {
    pub x: f32,
    pub y: f32,
    pub rot: f32,
    pub w: f32,
    pub d: f32,
    pub wall_h: f32,
    pub roof_h: f32,
    pub wall: u32,
    pub roof: u32,
    pub chimneys: u8,
    pub pignon: bool, // gable walls stand proud of the roof, Breton style
}

pub fn build_house(o: &mut Obj, rng: &Rng, h: &House) {
    let xf = Xf::new(h.x, h.y, 0.0, h.rot);
    let wall = hex(h.wall);
    let roof = hex(h.roof);

    // walls (+ foundation sunk into the ground)
    add_box(o, xf, [0.0, 0.0, (h.wall_h - 0.6) / 2.0], [h.w, h.d, h.wall_h + 0.6], wall, rng, 0.05);
    // gable masonry
    add_prism(o, xf, [0.0, 0.0, h.wall_h], h.w, h.d, h.roof_h, wall, rng.jitter(wall, 0.03), rng);

    // roof: same pitch, lifted a little, overhanging front/back
    let (t, ov) = (0.14, 0.32);
    let rw = if h.pignon { h.w - 0.34 } else { h.w + 0.45 };
    let drop = 2.0 * h.roof_h * ov / h.d;
    add_prism(o, xf, [0.0, 0.0, h.wall_h + t - drop], rw, h.d + 2.0 * ov, h.roof_h + drop, roof, roof, rng);

    // chimneys on the gable ends
    for k in 0..h.chimneys {
        let sx = if k == 0 { 1.0 } else { -1.0 };
        let top = h.wall_h + h.roof_h + 0.9;
        let bot = h.wall_h + h.roof_h - 1.0;
        add_box(o, xf, [sx * (h.w / 2.0 - 0.38), 0.0, (top + bot) / 2.0], [0.72, 0.95, top - bot], wall, rng, 0.06);
    }

    // windows and a door on both long faces
    let window = hex(pal::WINDOW);
    let slots = ((h.w - 1.2) / 2.1).floor().max(1.0) as i32;
    for side in [-1.0f32, 1.0] {
        let door_slot = (rng.next() % slots as u64) as i32;
        for s in 0..slots {
            let x = -h.w / 2.0 + 0.6 + (s as f32 + 0.5) * (h.w - 1.2) / slots as f32;
            let y = side * h.d / 2.0;
            if s == door_slot && side < 0.0 && rng.chance(0.8) {
                add_box(o, xf, [x, y, 0.95], [0.95, 0.1, 1.9], hex(pal::DOOR), rng, 0.08);
                continue;
            }
            if rng.chance(0.2) {
                continue;
            }
            add_box(o, xf, [x, y, h.wall_h * 0.5], [0.62, 0.1, 0.8], window, rng, 0.1);
            if h.wall_h > 3.6 && rng.chance(0.7) {
                add_box(o, xf, [x, y, h.wall_h * 0.82], [0.55, 0.1, 0.6], window, rng, 0.1);
            }
        }
    }
    // a small window high in each gable
    for side in [-1.0f32, 1.0] {
        if rng.chance(0.6) {
            add_box(o, xf, [side * h.w / 2.0, 0.0, h.wall_h + h.roof_h * 0.25], [0.1, 0.5, 0.6], window, rng, 0.1);
        }
    }
}

pub fn village() -> Vec<House> {
    use pal::*;
    #[rustfmt::skip]
    let hs = vec![
        // front-left low farmhouse
        House { x: -10.5, y: 2.0, rot: 0.0, w: 7.5, d: 4.6, wall_h: 2.7, roof_h: 1.9, wall: WALL_TAN, roof: ROOF_TAN, chimneys: 1, pignon: false },
        // taller house behind it
        House { x: -7.0, y: 6.5, rot: 0.0, w: 6.5, d: 5.2, wall_h: 4.3, roof_h: 3.1, wall: WALL_PEACH, roof: ROOF_SAND, chimneys: 2, pignon: true },
        // the bright house in the middle, gable to the light
        House { x: -2.0, y: 3.2, rot: -28.0, w: 8.0, d: 5.6, wall_h: 4.0, roof_h: 3.5, wall: WALL_CREAM, roof: ROOF_PALE, chimneys: 1, pignon: true },
        // long block behind centre
        House { x: -3.0, y: 11.0, rot: 0.0, w: 10.0, d: 5.4, wall_h: 5.0, roof_h: 3.4, wall: WALL_PEACH, roof: ROOF_TAN, chimneys: 2, pignon: true },
        // mid-distance cluster, gables facing us
        House { x: 5.0, y: 14.0, rot: 90.0, w: 5.0, d: 4.4, wall_h: 3.2, roof_h: 2.8, wall: WALL_LAV, roof: ROOF_TAN, chimneys: 0, pignon: true },
        House { x: 9.0, y: 17.0, rot: 90.0, w: 4.8, d: 4.0, wall_h: 3.6, roof_h: 3.2, wall: WALL_BLUE, roof: ROOF_PALE, chimneys: 1, pignon: true },
        House { x: 2.5, y: 19.0, rot: 0.0, w: 6.0, d: 4.2, wall_h: 3.0, roof_h: 2.4, wall: WALL_TAN, roof: ROOF_SLATE, chimneys: 1, pignon: false },
        // the long purple-roofed barn on the right
        House { x: 15.5, y: 9.0, rot: 0.0, w: 17.0, d: 5.6, wall_h: 3.0, roof_h: 3.1, wall: WALL_GREYBLUE, roof: ROOF_PURPLE, chimneys: 0, pignon: false },
        // outliers so the village runs across the whole frame
        House { x: -19.5, y: 4.5, rot: 0.0, w: 8.0, d: 5.0, wall_h: 3.3, roof_h: 2.5, wall: WALL_TAN, roof: ROOF_SAND, chimneys: 1, pignon: true },
        House { x: 27.5, y: 13.0, rot: 90.0, w: 5.0, d: 4.6, wall_h: 3.4, roof_h: 2.9, wall: WALL_LAV, roof: ROOF_PALE, chimneys: 1, pignon: true },
        // pale buildings further back
        House { x: 12.0, y: 27.0, rot: 0.0, w: 11.0, d: 5.0, wall_h: 3.8, roof_h: 2.6, wall: WALL_CREAM, roof: ROOF_SAND, chimneys: 1, pignon: true },
        House { x: -13.0, y: 18.0, rot: 0.0, w: 8.0, d: 5.0, wall_h: 3.4, roof_h: 2.6, wall: WALL_LAV, roof: ROOF_TAN, chimneys: 1, pignon: true },
        House { x: 4.0, y: 30.0, rot: 90.0, w: 5.5, d: 4.5, wall_h: 3.6, roof_h: 3.0, wall: WALL_PEACH, roof: ROOF_PALE, chimneys: 1, pignon: true },
    ];
    hs
}

// ---------------------------------------------------------------------------
// Landscape
// ---------------------------------------------------------------------------

pub fn ground_h(x: f32, y: f32) -> f32 {
    let fore = smoothstep(-6.0, -20.0, y);
    let far = smoothstep(45.0, 120.0, y);
    (fbm(x * 0.07, y * 0.07, 11, 3) - 0.5) * (0.5 * fore + 2.0 * far)
}

pub fn field_color(x: f32, y: f32, cam: [f32; 3]) -> C {
    let cam_x = cam[0];
    let fy = y - cam[1]; // distance in front of the camera
    use pal::*;
    // horizontally stretched noise reads as horizontal brush strokes
    let n1 = spread(fbm(x * 0.11, y * 0.6, 1, 4));
    let n2 = spread(fbm(x * 0.32 + 50.0, y * 1.4, 2, 3));
    let n3 = vnoise(x * 1.3, y * 3.2, 3);
    let wob = (n2 - 0.5) * 1.2;

    let fore = [OCHRE, OLIVE, YELLOW, OCHRE, GREEN, SIENNA, LGREEN];
    let mid = [GREEN, OCHRE, LGREEN, OLIVE, YELLOW];
    let path = [EARTH, ROSE, OCHRE, EARTH, SIENNA];
    let meadow = [MEADOW, LGREEN, GREEN, MEADOW, YELLOW];

    let mut c = if y < -9.0 + wob {
        let mut c = pick_pal(&fore, n1);
        if n3 > 0.72 {
            c = mix(c, pick_pal(&mid, n2), 0.6);
        }
        c
    } else if y < -4.0 + wob {
        mix(pick_pal(&mid, n1), pick_pal(&fore, n2), 0.3)
    } else if y < -1.6 + wob * 0.5 {
        pick_pal(&path, n1)
    } else {
        let mut c = pick_pal(&meadow, n1);
        if n3 > 0.78 {
            c = mix(c, hex(YELLOW), 0.5);
        }
        c
    };

    // blue-green tussocks bottom-left, poppy wash bottom-right
    if x < cam_x - 1.0 && fy < 14.0 {
        c = mix(c, hex(BLUEGREEN), (n2 - 0.45) * 1.2 * smoothstep(14.0, 8.0, fy));
    }
    if (x - cam_x) > 0.15 * fy && fy < 16.0 && n3 > 0.55 {
        c = mix(c, if n2 > 0.5 { hex(POPPY_DARK) } else { hex(SIENNA) }, 0.55 * smoothstep(16.0, 9.0, fy));
    }

    // distance haze
    c = mix(c, hex(HAZE), smoothstep(30.0, 140.0, y));
    c = mix(c, hex(HAZE_FAR), smoothstep(200.0, 900.0, y));
    c
}

pub fn build_ground(cam: [f32; 3]) -> Obj {
    let mut o = Obj::new("ground");
    let mut rows = vec![];
    let mut y = cam[1] + 3.2;
    while y < 1600.0 {
        rows.push(y);
        let d = y - cam[1];
        // keep rows roughly even on screen; ground foreshortens with distance squared
        y += (0.006 * d * d / cam[2]).max(0.03).min(0.55f32.max(0.035 * d));
    }
    let ncol = 300usize;
    for &y in &rows {
        let d = y - cam[1];
        let hw = 2.0 + 0.68 * d;
        for i in 0..=ncol {
            let u = i as f32 / ncol as f32 * 2.0 - 1.0;
            let x = cam[0] + u * hw;
            o.verts.push([x, y, ground_h(x, y)]);
            o.cols.push(field_color(x, y, cam));
        }
    }
    let stride = (ncol + 1) as u32;
    for r in 0..rows.len() as u32 - 1 {
        for i in 0..ncol as u32 {
            let a = r * stride + i;
            o.faces.push(vec![a, a + 1, a + 1 + stride, a + stride]);
        }
    }
    o
}

pub fn add_blade(o: &mut Obj, base: [f32; 3], height: f32, width: f32, lean: [f32; 2], col: C) {
    let tip = [base[0] + lean[0], base[1] + lean[1], base[2] + height];
    let perp = [width * 0.5, 0.0, 0.0];
    o.face(&[[base[0] - perp[0], base[1], base[2]], [base[0] + perp[0], base[1], base[2]], tip], col);
}

pub fn add_flower(o: &mut Obj, c: [f32; 3], r: f32, col: C) {
    let p = [
        [c[0] + r, c[1], c[2]],
        [c[0] - r, c[1], c[2]],
        [c[0], c[1] + r, c[2]],
        [c[0], c[1] - r, c[2]],
        [c[0], c[1], c[2] + r * 0.6],
        [c[0], c[1], c[2] - r * 0.6],
    ];
    let tris = [(0, 2, 4), (2, 1, 4), (1, 3, 4), (3, 0, 4), (2, 0, 5), (1, 2, 5), (3, 1, 5), (0, 3, 5)];
    for (a, b, d) in tris {
        o.face(&[p[a], p[b], p[d]], col);
    }
}

pub fn build_foreground(rng: &Rng, cam: [f32; 3]) -> (Obj, Obj) {
    use pal::*;
    let mut grass = Obj::new("grass");
    let mut flowers = Obj::new("flowers");
    let grass_pal = [BLUEGREEN, 0x5f8f7e, GREEN, 0xa9c27a, 0x3e6a4a, OLIVE];

    // tussocks bottom-left
    for _ in 0..140 {
        let cx = cam[0] + rng.range(-6.5, 0.5);
        let cy = cam[1] + rng.range(4.0, 12.0);
        let n = 8 + (rng.next() % 10) as usize;
        let base_col = hex(rng.pick(&grass_pal));
        for _ in 0..n {
            let x = cx + rng.range(-0.15, 0.15);
            let y = cy + rng.range(-0.1, 0.1);
            let h = rng.range(0.1, 0.32);
            add_blade(&mut grass, [x, y, ground_h(x, y) - 0.02], h, rng.range(0.012, 0.03),
                [rng.range(-0.15, 0.15), rng.range(-0.08, 0.08)], rng.jitter(base_col, 0.12));
        }
    }
    // stray blades across the whole foreground
    for _ in 0..5000 {
        let y = cam[1] + 3.5 + rng.f().powf(1.6) * 16.0;
        let d = y - cam[1];
        let x = cam[0] + rng.range(-0.62, 0.62) * d;
        let h = rng.range(0.05, 0.2);
        add_blade(&mut grass, [x, y, ground_h(x, y) - 0.02], h, rng.range(0.01, 0.025),
            [rng.range(-0.1, 0.1), rng.range(-0.05, 0.05)], rng.jitter(hex(rng.pick(&[GREEN, OLIVE, YELLOW, OCHRE, LGREEN])), 0.12));
    }
    // poppies & cornflowers bottom-right, denser towards the corner
    let flower_pal = [POPPY, POPPY, POPPY_DARK, POPPY, ORANGE, POPPY_DARK, POPPY, POPPY, POPPY_DARK, CORNFLOWER, POPPY, ORANGE];
    for _ in 0..3500 {
        let t = rng.f();
        let y = cam[1] + 3.4 + t.powf(1.3) * 13.0;
        let d = y - cam[1];
        let x = cam[0] + rng.range(0.03, 0.66) * d;
        let edge = (x - cam[0]) / d; // 0 at centre, ~0.6 at the right edge
        if rng.f() > smoothstep(0.0, 0.35, edge) * (1.0 - t * 0.6) {
            continue;
        }
        let z = ground_h(x, y) + rng.range(0.06, 0.25);
        let col = rng.jitter(hex(rng.pick(&flower_pal)), 0.1);
        add_blade(&mut grass, [x, y, ground_h(x, y) - 0.02], z - ground_h(x, y), 0.008, [0.0, 0.0], hex(GREEN));
        add_flower(&mut flowers, [x, y, z], rng.range(0.018, 0.04), col);
    }
    (grass, flowers)
}


/// Houses, the dry-stone wall, trees and hedges: everything but the ground.
pub fn village_objects(rng: &Rng) -> Vec<Obj> {
    let mut objs = vec![];
    let mut buildings = Obj::new("buildings");
    for h in village() {
        build_house(&mut buildings, rng, &h);
    }
    // low dry-stone wall running in front of the barn
    let mut x = 6.4;
    while x < 24.5 {
        let w = rng.range(0.5, 1.1);
        let ht = rng.range(0.75, 1.05);
        add_box(&mut buildings, Xf::new(x + w / 2.0, 5.6 + rng.range(-0.05, 0.05), 0.0, rng.range(-3.0, 3.0)),
            [0.0, 0.0, ht / 2.0 - 0.2], [w, 0.7, ht + 0.4], hex(pal::WALL_STONE), rng, 0.1);
        x += w * 0.92;
    }
    objs.push(buildings);

    // trees behind the right of the village, and dark hedges at the house bases
    let mut trees = Obj::new("trees");
    let tree_pal = [pal::TREE_DARK, pal::TREE, pal::TREE, pal::TREE_LIGHT];
    for i in 0..9 {
        let c = [rng.range(19.0, 27.0), rng.range(17.0, 23.0), rng.range(5.0, 8.0)];
        add_blob(&mut trees, rng, c, rng.range(2.0, 3.0), [1.0, 1.0, 0.95], &tree_pal, 100 + i);
    }
    for i in 0..4 {
        let c = [rng.range(-20.0, -15.0), rng.range(12.0, 16.0), rng.range(3.0, 5.0)];
        add_blob(&mut trees, rng, c, rng.range(1.8, 2.6), [1.0, 1.0, 1.0], &tree_pal, 200 + i);
    }
    let hedge_spots = [(-14.5, 4.0), (-6.0, 1.0), (2.8, 6.5), (6.5, 10.5), (-0.5, 15.5), (22.0, 6.5)];
    for (i, (hx, hy)) in hedge_spots.iter().enumerate() {
        add_blob(&mut trees, rng, [*hx, *hy, 0.4], rng.range(0.9, 1.4), [1.6, 0.9, 0.7], &tree_pal, 300 + i as u32);
    }
    objs.push(trees);

    objs
}

pub const TREE_PAL: [u32; 4] = [pal::TREE_DARK, pal::TREE, pal::TREE, pal::TREE_LIGHT];
