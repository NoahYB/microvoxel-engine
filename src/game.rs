//! Game-side generation and geometry queries, independent of any engine.
//! All coordinates here are the generator's Z-up metres.

use crate::*;

// ---------------------------------------------------------------------------
// Things you can find in the fields
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ItemKind {
    Poppy,
    Cornflower,
    Daisy,
    Buttercup,
    Wheat,
    Feather,
    Shell,
    Pebble,
}

impl ItemKind {
    pub const ALL: [ItemKind; 8] = [
        ItemKind::Poppy,
        ItemKind::Cornflower,
        ItemKind::Daisy,
        ItemKind::Buttercup,
        ItemKind::Wheat,
        ItemKind::Feather,
        ItemKind::Shell,
        ItemKind::Pebble,
    ];

    pub fn name(self) -> &'static str {
        match self {
            ItemKind::Poppy => "poppy",
            ItemKind::Cornflower => "cornflower",
            ItemKind::Daisy => "daisy",
            ItemKind::Buttercup => "buttercup",
            ItemKind::Wheat => "wheat",
            ItemKind::Feather => "feather",
            ItemKind::Shell => "shell",
            ItemKind::Pebble => "pebble",
        }
    }

    pub fn plural(self) -> &'static str {
        match self {
            ItemKind::Poppy => "poppies",
            ItemKind::Daisy => "daisies",
            ItemKind::Wheat => "wheat",
            ItemKind::Cornflower => "cornflowers",
            ItemKind::Buttercup => "buttercups",
            ItemKind::Feather => "feathers",
            ItemKind::Shell => "shells",
            ItemKind::Pebble => "pebbles",
        }
    }

    /// Items without a stem sit up among the flower heads in a bouquet.
    pub fn has_stem(self) -> bool {
        !matches!(self, ItemKind::Shell | ItemKind::Pebble | ItemKind::Feather)
    }

    /// Height of the interesting part above the item's origin (for aiming).
    pub fn head_height(self) -> f32 {
        match self {
            ItemKind::Wheat => 0.5,
            ItemKind::Feather => 0.12,
            ItemKind::Shell | ItemKind::Pebble => 0.04,
            _ => 0.38,
        }
    }
}

pub const VARIANTS: u32 = 3;

// ---------------------------------------------------------------------------
// Item meshes (local, Z-up, origin at the base of the stem)
// ---------------------------------------------------------------------------

fn add_petals(o: &mut Obj, c: [f32; 3], r: f32, n: usize, half_w: f32, cup: f32, col: C, rng: &Rng) {
    for k in 0..n {
        let a = std::f32::consts::TAU * k as f32 / n as f32 + rng.range(-0.1, 0.1);
        let rr = r * rng.range(0.85, 1.1);
        let p1 = [c[0] + rr * (a - half_w).cos(), c[1] + rr * (a - half_w).sin(), c[2] + cup];
        let tip = [c[0] + rr * 1.1 * a.cos(), c[1] + rr * 1.1 * a.sin(), c[2] + cup * 1.4];
        let p2 = [c[0] + rr * (a + half_w).cos(), c[1] + rr * (a + half_w).sin(), c[2] + cup];
        o.face(&[c, p1, tip, p2], rng.jitter(col, 0.06));
    }
}

fn add_stem(o: &mut Obj, h: f32, lean: f32, rng: &Rng) -> [f32; 3] {
    let col = rng.jitter(hex(pal::GREEN), 0.1);
    let top = [lean, 0.0, h];
    let w = 0.006;
    // two crossed ribbons read as a round stem from any side
    o.face(&[[-w, 0.0, 0.0], [w, 0.0, 0.0], [top[0] + w, 0.0, h], [top[0] - w, 0.0, h]], col);
    o.face(&[[0.0, -w, 0.0], [0.0, w, 0.0], [top[0], w, h], [top[0], -w, h]], col);
    // a leaf
    let lh = h * rng.range(0.25, 0.5);
    let lx = lean * lh / h;
    o.face(&[[lx, 0.0, lh], [lx + 0.06, 0.012, lh + 0.05], [lx + 0.1, 0.0, lh + 0.09], [lx + 0.05, -0.012, lh + 0.03]], col);
    top
}

pub fn item_mesh(kind: ItemKind, variant: u32) -> Obj {
    let rng = Rng::new(1000 + variant as u64 * 31 + kind as u64);
    let mut o = Obj::new(kind.name());
    let h = rng.range(0.32, 0.42);
    let lean = rng.range(-0.04, 0.04);
    let head_start = 12; // two stem ribbons and a leaf use the first 12 vertices
    match kind {
        ItemKind::Poppy => {
            let top = add_stem(&mut o, h, lean, &rng);
            let col = hex(*[pal::POPPY, pal::POPPY_DARK, pal::ORANGE].get(variant as usize).unwrap_or(&pal::POPPY));
            add_petals(&mut o, top, 0.075, 4, 0.75, 0.035, col, &rng);
            add_flower(&mut o, [top[0], top[1], top[2] + 0.014], 0.018, hex(0x2a1c22));
        }
        ItemKind::Cornflower => {
            let top = add_stem(&mut o, h, lean, &rng);
            add_petals(&mut o, top, 0.052, 10, 0.22, 0.022, hex(0x4a7fd0), &rng);
            add_flower(&mut o, [top[0], top[1], top[2] + 0.01], 0.012, hex(0x34407a));
        }
        ItemKind::Daisy => {
            let top = add_stem(&mut o, h, lean, &rng);
            add_petals(&mut o, top, 0.058, 14, 0.13, 0.008, hex(0xfaf6ee), &rng);
            add_flower(&mut o, [top[0], top[1], top[2] + 0.008], 0.018, hex(0xf0b820));
        }
        ItemKind::Buttercup => {
            let top = add_stem(&mut o, h * 0.85, lean, &rng);
            add_petals(&mut o, top, 0.042, 5, 0.55, 0.024, hex(0xf7cc1c), &rng);
            add_flower(&mut o, [top[0], top[1], top[2] + 0.008], 0.008, hex(0xb08a20));
        }
        ItemKind::Wheat => {
            let hh = h + 0.12;
            let col = rng.jitter(hex(0xcfb25a), 0.05);
            let w = 0.005;
            o.face(&[[-w, 0.0, 0.0], [w, 0.0, 0.0], [lean + w, 0.0, hh], [lean - w, 0.0, hh]], col);
            o.face(&[[0.0, -w, 0.0], [0.0, w, 0.0], [lean, w, hh], [lean, -w, hh]], col);
            for k in 0..9 {
                let z = hh + k as f32 * 0.016;
                let s = if k % 2 == 0 { 1.0 } else { -1.0 };
                let r = 0.013 * (1.0 - k as f32 / 12.0);
                add_flower(&mut o, [lean + s * 0.008, 0.0, z], r, rng.jitter(hex(0xdcc06a), 0.08));
            }
            // awns
            for k in 0..6 {
                let a = k as f32 * 1.05;
                let base = [lean, 0.0, hh + 0.12];
                o.face(&[base, [base[0] + 0.03 * a.cos(), 0.03 * a.sin(), base[2] + 0.08], [base[0] + 0.002, 0.0, base[2]]], col);
            }
        }
        ItemKind::Feather => {
            let len = 0.24;
            let white = hex(if variant == 1 { 0xcfc8be } else { 0xeee8de });
            let tip = hex(0x3b3838);
            o.face(&[[-0.002, 0.0, 0.0], [0.002, 0.0, 0.0], [0.002, 0.0, len], [-0.002, 0.0, len]], hex(0xd8cfc0));
            for side in [-1.0f32, 1.0] {
                let s = side;
                o.face(&[[0.0, 0.0, 0.04], [s * 0.035, 0.0, 0.08], [s * 0.04, 0.0, 0.16], [0.0, 0.0, 0.17]], white);
                o.face(&[[0.0, 0.0, 0.17], [s * 0.04, 0.0, 0.16], [s * 0.025, 0.0, 0.215], [0.0, 0.0, len]], tip);
            }
        }
        ItemKind::Shell => {
            // scallop: a ribbed fan standing in the x-z plane
            let ribs = 9;
            let r = 0.06;
            let cols = [hex(0xf2dcc4), hex(0xe4a98e)];
            for k in 0..ribs {
                let a0 = 0.35 + (std::f32::consts::PI - 0.7) * k as f32 / ribs as f32;
                let a1 = 0.35 + (std::f32::consts::PI - 0.7) * (k + 1) as f32 / ribs as f32;
                let am = (a0 + a1) / 2.0;
                let ridge = 0.008;
                let c = [0.0, 0.0, 0.0];
                let p0 = [r * a0.cos(), 0.0, r * a0.sin()];
                let pm = [r * 1.04 * am.cos(), -ridge, r * 1.04 * am.sin()];
                let p1 = [r * a1.cos(), 0.0, r * a1.sin()];
                o.face(&[c, p0, pm], cols[k % 2]);
                o.face(&[c, pm, p1], scale3(cols[k % 2], 0.92));
            }
            // hinge ears
            o.face(&[[0.0, 0.0, 0.0], [-0.022, 0.0, -0.005], [-0.02, 0.0, 0.015]], cols[0]);
            o.face(&[[0.0, 0.0, 0.0], [0.02, 0.0, 0.015], [0.022, 0.0, -0.005]], cols[0]);
        }
        ItemKind::Pebble => {
            let pal = [0x9b97a8, 0xb5b0b8, 0xa8a090, 0x8a8898];
            add_blob(&mut o, &rng, [0.0, 0.0, 0.025], 0.045, [1.3, 1.0, 0.55], &pal, 900 + variant);
        }
    }
    // flower heads nod to one side so you see their faces, not their edges
    if matches!(kind, ItemKind::Poppy | ItemKind::Cornflower | ItemKind::Daisy | ItemKind::Buttercup) {
        let top_i = 2; // a vertex at the stem's top
        let pivot = o.verts[top_i];
        let a = rng.range(0.5, 0.85);
        let (c, s) = (a.cos(), a.sin());
        for v in &mut o.verts[head_start..] {
            let (dx, dz) = (v[0] - pivot[0], v[2] - pivot[2]);
            v[0] = pivot[0] + dx * c + dz * s;
            v[2] = pivot[2] - dx * s + dz * c;
        }
    }
    o
}


// ---------------------------------------------------------------------------
// Landscape for walking around in
// ---------------------------------------------------------------------------

/// Gentle swells away from the village, flat where the houses stand.
pub fn game_ground_h(x: f32, y: f32) -> f32 {
    let d = ((x - 4.0).powi(2) / 1.6 + (y - 14.0).powi(2)).sqrt();
    let k = smoothstep(30.0, 90.0, d);
    ground_h(x, y) * (1.0 - smoothstep(40.0, 60.0, y)) + (fbm(x * 0.012, y * 0.012, 21, 3) - 0.45) * 9.0 * k
}

// ---------------------------------------------------------------------------
// Houses as solids: ray casting (for decorating) and collision (for walking)
// ---------------------------------------------------------------------------

fn to_local(h: &House, x: f32, y: f32) -> (f32, f32) {
    let r = h.rot.to_radians();
    let (dx, dy) = (x - h.x, y - h.y);
    (dx * r.cos() + dy * r.sin(), -dx * r.sin() + dy * r.cos())
}

fn rot_z(v: [f32; 3], deg: f32) -> [f32; 3] {
    let r = deg.to_radians();
    [v[0] * r.cos() - v[1] * r.sin(), v[0] * r.sin() + v[1] * r.cos(), v[2]]
}

type Hull = Vec<([f32; 3], f32)>; // planes n·p <= d

fn box_hull(hx: f32, hy: f32, z0: f32, z1: f32) -> Hull {
    vec![([1.0, 0.0, 0.0], hx), ([-1.0, 0.0, 0.0], hx), ([0.0, 1.0, 0.0], hy), ([0.0, -1.0, 0.0], hy), ([0.0, 0.0, 1.0], z1), ([0.0, 0.0, -1.0], -z0)]
}

fn prism_hull(hx: f32, hy: f32, z0: f32, h: f32) -> Hull {
    let l = (h * h + hy * hy).sqrt();
    let d = hy * (z0 + h) / l;
    vec![([1.0, 0.0, 0.0], hx), ([-1.0, 0.0, 0.0], hx), ([0.0, 0.0, -1.0], -z0), ([0.0, -h / l, hy / l], d), ([0.0, h / l, hy / l], d)]
}

fn house_hulls(h: &House) -> Vec<Hull> {
    let (t, ov) = (0.14, 0.32);
    let rw = if h.pignon { h.w - 0.34 } else { h.w + 0.45 };
    let drop = 2.0 * h.roof_h * ov / h.d;
    vec![
        box_hull(h.w / 2.0, h.d / 2.0, -0.6, h.wall_h),
        prism_hull(h.w / 2.0, h.d / 2.0, h.wall_h, h.roof_h),
        prism_hull(rw / 2.0, h.d / 2.0 + ov, h.wall_h + t - drop, h.roof_h + drop),
    ]
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn ray_hull(o: [f32; 3], d: [f32; 3], hull: &Hull) -> Option<(f32, [f32; 3])> {
    let (mut tn, mut tf, mut nn) = (f32::NEG_INFINITY, f32::INFINITY, [0.0; 3]);
    for (n, pd) in hull {
        let denom = dot(*n, d);
        let dist = pd - dot(*n, o);
        if denom.abs() < 1e-8 {
            if dist < 0.0 {
                return None;
            }
            continue;
        }
        let t = dist / denom;
        if denom < 0.0 {
            if t > tn {
                tn = t;
                nn = *n;
            }
        } else {
            tf = tf.min(t);
        }
        if tn > tf {
            return None;
        }
    }
    (tn >= 0.0).then_some((tn, nn))
}

pub struct RayHit {
    pub house: usize,
    pub t: f32,
    pub point: [f32; 3],
    pub normal: [f32; 3],
}

pub struct Houses {
    pub houses: Vec<House>,
    hulls: Vec<Vec<Hull>>,
}

impl Houses {
    pub fn new(houses: Vec<House>) -> Self {
        let hulls = houses.iter().map(house_hulls).collect();
        Houses { houses, hulls }
    }

    pub fn len(&self) -> usize {
        self.houses.len()
    }

    pub fn is_empty(&self) -> bool {
        self.houses.is_empty()
    }

    /// Nearest house surface hit by a ray (direction need not be normalised).
    pub fn raycast(&self, o: [f32; 3], d: [f32; 3], max_t: f32) -> Option<RayHit> {
        let mut best: Option<RayHit> = None;
        for (i, h) in self.houses.iter().enumerate() {
            let lo = rot_z([o[0] - h.x, o[1] - h.y, o[2]], -h.rot);
            let ld = rot_z(d, -h.rot);
            for hull in &self.hulls[i] {
                if let Some((t, n)) = ray_hull(lo, ld, hull) {
                    if t <= max_t && best.as_ref().is_none_or(|b| t < b.t) {
                        best = Some(RayHit {
                            house: i,
                            t,
                            point: [o[0] + d[0] * t, o[1] + d[1] * t, o[2] + d[2] * t],
                            normal: rot_z(n, h.rot),
                        });
                    }
                }
            }
        }
        best
    }

    /// Push a circle of radius `r` at (x, y) out of every house footprint.
    pub fn collide(&self, mut x: f32, mut y: f32, r: f32) -> (f32, f32) {
        for h in &self.houses {
            let (lx, ly) = to_local(h, x, y);
            let (px, py) = (h.w / 2.0 + r - lx.abs(), h.d / 2.0 + r - ly.abs());
            if px > 0.0 && py > 0.0 {
                let (mut nx, mut ny) = (lx, ly);
                if px < py {
                    nx += px * lx.signum();
                } else {
                    ny += py * ly.signum();
                }
                let w = rot_z([nx, ny, 0.0], h.rot);
                x = h.x + w[0];
                y = h.y + w[1];
            }
        }
        (x, y)
    }
}
