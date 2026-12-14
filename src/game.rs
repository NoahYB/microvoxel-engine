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

    /// Relative abundance in the fields.
    fn weight(self) -> f32 {
        match self {
            ItemKind::Poppy => 30.0,
            ItemKind::Cornflower => 14.0,
            ItemKind::Daisy => 16.0,
            ItemKind::Buttercup => 12.0,
            ItemKind::Wheat => 10.0,
            ItemKind::Feather => 5.0,
            ItemKind::Shell => 4.0,
            ItemKind::Pebble => 6.0,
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

pub struct FieldItem {
    pub kind: ItemKind,
    pub variant: u32,
    pub pos: [f32; 3],
    pub yaw: f32,
}

fn in_any_house(x: f32, y: f32, pad: f32) -> bool {
    village().iter().any(|h| {
        let (lx, ly) = to_local(h, x, y);
        lx.abs() < h.w / 2.0 + pad && ly.abs() < h.d / 2.0 + pad
    })
}

/// Scatter pickable things over the fields and the meadow around the houses.
pub fn field_items(rng: &Rng, count: usize) -> Vec<FieldItem> {
    let total: f32 = ItemKind::ALL.iter().map(|k| k.weight()).sum();
    let mut out = Vec::with_capacity(count);
    while out.len() < count {
        // denser in the big field in front of the village, where you start
        let (x, y) = if rng.chance(0.65) {
            (rng.range(-35.0, 40.0), rng.range(-48.0, -4.0))
        } else {
            (rng.range(-30.0, 38.0), rng.range(-4.0, 36.0))
        };
        if in_any_house(x, y, 1.0) {
            continue;
        }
        let mut t = rng.f() * total;
        let mut kind = ItemKind::Poppy;
        for k in ItemKind::ALL {
            t -= k.weight();
            if t <= 0.0 {
                kind = k;
                break;
            }
        }
        // poppies cluster in drifts, like the red patch in the painting
        if kind == ItemKind::Poppy && fbm(x * 0.08, y * 0.08, 77, 2) < 0.45 && rng.chance(0.6) {
            continue;
        }
        out.push(FieldItem {
            kind,
            variant: (rng.next() % VARIANTS as u64) as u32,
            pos: [x, y, ground_h(x, y)],
            yaw: rng.range(0.0, 360.0),
        });
    }
    out
}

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
    match kind {
        ItemKind::Poppy => {
            let top = add_stem(&mut o, h, lean, &rng);
            let col = hex(*[pal::POPPY, pal::POPPY_DARK, pal::ORANGE].get(variant as usize).unwrap_or(&pal::POPPY));
            add_petals(&mut o, top, 0.055, 4, 0.75, 0.03, col, &rng);
            add_flower(&mut o, [top[0], top[1], top[2] + 0.012], 0.014, hex(0x2a1c22));
        }
        ItemKind::Cornflower => {
            let top = add_stem(&mut o, h, lean, &rng);
            add_petals(&mut o, top, 0.04, 9, 0.22, 0.02, hex(pal::CORNFLOWER), &rng);
            add_flower(&mut o, [top[0], top[1], top[2] + 0.01], 0.012, hex(0x34407a));
        }
        ItemKind::Daisy => {
            let top = add_stem(&mut o, h, lean, &rng);
            add_petals(&mut o, top, 0.045, 13, 0.14, 0.008, hex(pal::WHITE), &rng);
            add_flower(&mut o, [top[0], top[1], top[2] + 0.006], 0.014, hex(0xe8b830));
        }
        ItemKind::Buttercup => {
            let top = add_stem(&mut o, h * 0.85, lean, &rng);
            add_petals(&mut o, top, 0.03, 5, 0.55, 0.022, hex(0xf2c626), &rng);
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
    o
}

fn scale3(c: C, k: f32) -> C {
    [c[0] * k, c[1] * k, c[2] * k]
}

// ---------------------------------------------------------------------------
// Landscape for walking around in
// ---------------------------------------------------------------------------

fn game_field_color(x: f32, y: f32) -> C {
    use pal::*;
    // the painting's field logic, minus the camera-specific corners and haze
    let mut c = field_color(x, y, [0.0, -10_000.0, 1.6]);
    // behind the village: more fields rather than haze
    let back = smoothstep(34.0, 44.0, y);
    if back > 0.0 {
        let n1 = spread(fbm(x * 0.11, y * 0.6, 5, 4));
        let n3 = vnoise(x * 1.3, y * 3.2, 6);
        let mut f = pick_pal(&[OCHRE, OLIVE, YELLOW, GREEN, LGREEN, OCHRE], n1);
        if n3 > 0.75 {
            f = mix(f, hex(SIENNA), 0.4);
        }
        c = mix(c, f, back);
    }
    // poppy drifts (matches where field_items clusters poppies)
    let drift = fbm(x * 0.08, y * 0.08, 77, 2);
    if drift > 0.55 && vnoise(x * 1.7, y * 1.7, 78) > 0.55 && !(-4.0..36.0).contains(&y) {
        c = mix(c, hex(POPPY_DARK), 0.5);
    }
    c
}

fn grid(name: &str, x0: f32, x1: f32, y0: f32, y1: f32, step: f32, dz: f32) -> Obj {
    let mut o = Obj::new(name);
    let nx = ((x1 - x0) / step) as usize;
    let ny = ((y1 - y0) / step) as usize;
    for j in 0..=ny {
        let y = y0 + j as f32 * step;
        for i in 0..=nx {
            let x = x0 + i as f32 * step;
            o.verts.push([x, y, game_ground_h(x, y) + dz]);
            o.cols.push(game_field_color(x, y));
        }
    }
    let stride = (nx + 1) as u32;
    for j in 0..ny as u32 {
        for i in 0..nx as u32 {
            let a = j * stride + i;
            o.faces.push(vec![a, a + 1, a + 1 + stride, a + stride]);
        }
    }
    o
}

/// Gentle swells away from the village, flat where the houses stand.
pub fn game_ground_h(x: f32, y: f32) -> f32 {
    let d = ((x - 4.0).powi(2) / 1.6 + (y - 14.0).powi(2)).sqrt();
    let k = smoothstep(30.0, 90.0, d);
    ground_h(x, y) * (1.0 - smoothstep(40.0, 60.0, y)) + (fbm(x * 0.012, y * 0.012, 21, 3) - 0.45) * 9.0 * k
}

pub fn game_ground() -> Vec<Obj> {
    vec![
        grid("ground", -110.0, 120.0, -120.0, 130.0, 0.75, 0.0),
        // coarse skirt out to the horizon, tucked just under the detailed patch
        {
            let mut far = grid("ground_far", -1600.0, 1600.0, -1600.0, 1600.0, 40.0, -0.4);
            far.cols.iter_mut().for_each(|c| *c = mix(*c, hex(pal::HAZE), 0.3));
            far
        },
    ]
}

/// Grass blades and non-pickable wild flowers across the whole field.
pub fn game_grass(rng: &Rng) -> Obj {
    use pal::*;
    let mut o = Obj::new("grass");
    let blade_pal = [GREEN, OLIVE, YELLOW, OCHRE, LGREEN, BLUEGREEN];
    for _ in 0..45_000 {
        let x = rng.range(-90.0, 100.0);
        let y = rng.range(-100.0, 110.0);
        if in_any_house(x, y, 0.3) {
            continue;
        }
        let near = 1.0 - smoothstep(40.0, 100.0, ((x - 4.0).powi(2) + (y - 0.0).powi(2)).sqrt());
        if rng.f() > 0.35 + 0.65 * near {
            continue;
        }
        let z = game_ground_h(x, y) - 0.02;
        let h = rng.range(0.12, 0.45);
        let a = rng.range(0.0, std::f32::consts::TAU);
        let (w, lx, ly) = (rng.range(0.015, 0.04), a.cos(), a.sin());
        let col = rng.jitter(hex(rng.pick(&blade_pal)), 0.12);
        let lean = [rng.range(-0.12, 0.12), rng.range(-0.12, 0.12)];
        o.face(&[[x - lx * w, y - ly * w, z], [x + lx * w, y + ly * w, z], [x + lean[0], y + lean[1], z + h]], col);
    }
    // painterly dots of colour: tiny decorative flowers you can't pick
    let dots = [POPPY, POPPY_DARK, POPPY, CORNFLOWER, WHITE, 0xf2c626];
    for _ in 0..9000 {
        let x = rng.range(-80.0, 90.0);
        let y = rng.range(-90.0, 100.0);
        if in_any_house(x, y, 0.5) {
            continue;
        }
        let k = rng.pick(&dots);
        if k == POPPY && fbm(x * 0.08, y * 0.08, 77, 2) < 0.5 {
            continue;
        }
        let z = game_ground_h(x, y) + rng.range(0.12, 0.3);
        add_flower(&mut o, [x, y, z], rng.range(0.025, 0.045), rng.jitter(hex(k), 0.1));
    }
    o
}

/// Hedgerows and copses around the edge of the fields.
pub fn game_trees(rng: &Rng) -> Obj {
    let mut o = Obj::new("far_trees");
    let mut i = 0;
    while i < 70 {
        let a = rng.range(0.0, std::f32::consts::TAU);
        let r = rng.range(75.0, 130.0);
        let (x, y) = (4.0 + a.cos() * r * 1.2, 10.0 + a.sin() * r);
        let n = 2 + (rng.next() % 4) as u32;
        for k in 0..n {
            let (cx, cy) = (x + rng.range(-5.0, 5.0), y + rng.range(-5.0, 5.0));
            let s = rng.range(2.2, 4.0);
            add_blob(&mut o, rng, [cx, cy, game_ground_h(cx, cy) + s * 1.5], s, [1.0, 1.0, 1.0], &TREE_PAL, 600 + i * 7 + k);
        }
        i += 1;
    }
    o
}

/// Big soft cumulus, far away and high up.
pub fn game_clouds(rng: &Rng) -> Obj {
    let mut o = Obj::new("clouds");
    let pal = [pal::CLOUD, pal::CLOUD, pal::CLOUD_SHADE];
    for i in 0..18 {
        let a = rng.range(0.0, std::f32::consts::TAU);
        let r = rng.range(350.0, 650.0);
        let (x, y, z) = (a.cos() * r, a.sin() * r, rng.range(90.0, 170.0));
        let puffs = 4 + (rng.next() % 5) as u32;
        for k in 0..puffs {
            let s = rng.range(18.0, 32.0);
            add_blob(&mut o, rng, [x + rng.range(-40.0, 40.0), y + rng.range(-25.0, 25.0), z + rng.range(-5.0, 12.0)],
                s, [1.6, 1.2, 0.55], &pal, 800 + i * 11 + k);
        }
    }
    o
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

impl Default for Houses {
    fn default() -> Self {
        let houses = village();
        let hulls = houses.iter().map(house_hulls).collect();
        Houses { houses, hulls }
    }
}

impl Houses {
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
