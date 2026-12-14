//! The walkable village: a main road with houses lining both sides, detailed
//! stone cottages split by material, textured ground, lush grass and flowers.
//! Z-up metres, like the rest of the generator.

use crate::game::{ItemKind, VARIANTS, item_mesh};
use crate::*;

// ---------------------------------------------------------------------------
// The road
// ---------------------------------------------------------------------------

pub struct Road {
    pub pts: Vec<[f32; 2]>,
    pub tan: Vec<[f32; 2]>,
    pub step: f32,
    pub half_w: f32,
}

const ROAD_CTRL: [[f32; 2]; 10] = [
    [-8.0, -110.0],
    [-3.0, -70.0],
    [0.5, -35.0],
    [2.0, -10.0],
    [3.0, 10.0],
    [1.0, 30.0],
    [3.5, 50.0],
    [9.0, 72.0],
    [17.0, 100.0],
    [24.0, 130.0],
];

impl Default for Road {
    fn default() -> Self {
        // Catmull-Rom through the control points, resampled every half metre
        let c = &ROAD_CTRL;
        let mut dense = vec![];
        for i in 0..c.len() - 1 {
            let p0 = c[i.saturating_sub(1)];
            let (p1, p2) = (c[i], c[i + 1]);
            let p3 = c[(i + 2).min(c.len() - 1)];
            for k in 0..40 {
                let t = k as f32 / 40.0;
                let (t2, t3) = (t * t, t * t * t);
                let f = |a: f32, b: f32, cc: f32, d: f32| {
                    0.5 * (2.0 * b + (-a + cc) * t + (2.0 * a - 5.0 * b + 4.0 * cc - d) * t2 + (-a + 3.0 * b - 3.0 * cc + d) * t3)
                };
                dense.push([f(p0[0], p1[0], p2[0], p3[0]), f(p0[1], p1[1], p2[1], p3[1])]);
            }
        }
        dense.push(c[c.len() - 1]);
        let step = 0.5;
        let mut pts = vec![dense[0]];
        let mut acc = 0.0;
        for w in dense.windows(2) {
            let d = ((w[1][0] - w[0][0]).powi(2) + (w[1][1] - w[0][1]).powi(2)).sqrt();
            acc += d;
            while acc >= step {
                acc -= step;
                let t = 1.0 - acc / d;
                pts.push([w[0][0] + (w[1][0] - w[0][0]) * t, w[0][1] + (w[1][1] - w[0][1]) * t]);
            }
        }
        let tan = (0..pts.len())
            .map(|i| {
                let (a, b) = (pts[i.saturating_sub(1)], pts[(i + 1).min(pts.len() - 1)]);
                let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
                let l = (dx * dx + dy * dy).sqrt().max(1e-6);
                [dx / l, dy / l]
            })
            .collect();
        Road { pts, tan, step, half_w: 2.4 }
    }
}

impl Road {
    pub fn len(&self) -> f32 {
        (self.pts.len() - 1) as f32 * self.step
    }
    pub fn is_empty(&self) -> bool {
        self.pts.len() < 2
    }
    /// Position, tangent and left normal at arc length `s`.
    pub fn at(&self, s: f32) -> ([f32; 2], [f32; 2], [f32; 2]) {
        let i = ((s / self.step) as usize).min(self.pts.len() - 1);
        let t = self.tan[i];
        (self.pts[i], t, [-t[1], t[0]])
    }
    pub fn half_width(&self, s: f32) -> f32 {
        self.half_w + (vnoise(s * 0.15, 3.0, 61) - 0.5) * 0.7
    }
    /// Distance from the centre line and the arc length of the nearest point.
    pub fn nearest(&self, x: f32, y: f32) -> (f32, f32) {
        let mut best = (f32::MAX, 0usize);
        // coarse pass then refine
        for i in (0..self.pts.len()).step_by(8) {
            let p = self.pts[i];
            let d = (p[0] - x).powi(2) + (p[1] - y).powi(2);
            if d < best.0 {
                best = (d, i);
            }
        }
        let lo = best.1.saturating_sub(8);
        let hi = (best.1 + 8).min(self.pts.len() - 1);
        for i in lo..=hi {
            let p = self.pts[i];
            let d = (p[0] - x).powi(2) + (p[1] - y).powi(2);
            if d < best.0 {
                best = (d, i);
            }
        }
        (best.0.sqrt(), best.1 as f32 * self.step)
    }
    /// Signed distance past the road's edge (negative = on the road).
    pub fn edge_dist(&self, x: f32, y: f32) -> f32 {
        let (d, s) = self.nearest(x, y);
        d - self.half_width(s)
    }
}

// ---------------------------------------------------------------------------
// Layout
// ---------------------------------------------------------------------------

pub struct GardenWall {
    pub x: f32,
    pub y: f32,
    pub rot: f32,
    pub len: f32,
}

pub struct Layout {
    pub road: Road,
    pub houses: Vec<House>,
    pub walls: Vec<GardenWall>,
    pub well: [f32; 2],
    /// first and last arc length of the built-up stretch
    pub village_s: (f32, f32),
}

fn footprint(h: &House, pad: f32) -> [[f32; 2]; 4] {
    let xf = Xf::new(h.x, h.y, 0.0, h.rot);
    let (hw, hd) = (h.w / 2.0 + pad, h.d / 2.0 + pad);
    [[-hw, -hd], [hw, -hd], [hw, hd], [-hw, hd]].map(|[a, b]| {
        let p = xf.p([a, b, 0.0]);
        [p[0], p[1]]
    })
}

fn inside(h: &House, x: f32, y: f32, pad: f32) -> bool {
    let r = h.rot.to_radians();
    let (dx, dy) = (x - h.x, y - h.y);
    let (lx, ly) = (dx * r.cos() + dy * r.sin(), -dx * r.sin() + dy * r.cos());
    lx.abs() < h.w / 2.0 + pad && ly.abs() < h.d / 2.0 + pad
}

fn overlaps(a: &House, b: &House) -> bool {
    footprint(a, 0.3).iter().any(|p| inside(b, p[0], p[1], 0.3)) || footprint(b, 0.3).iter().any(|p| inside(a, p[0], p[1], 0.3))
}

impl Default for Layout {
    fn default() -> Self {
        use pal::*;
        let road = Road::default();
        let rng = Rng::new(2024);
        let (_, s_start) = road.nearest(2.0, -14.0);
        let (_, s_end) = road.nearest(4.0, 52.0);
        let (_, s_square) = road.nearest(3.0, 14.0);
        let walls_pal = [WALL_CREAM, WALL_CREAM, WALL_PEACH, WALL_TAN, WALL_LAV, WALL_STONE, WALL_GREYBLUE, WALL_PEACH];
        let roofs_pal = [ROOF_PURPLE, ROOF_SLATE, ROOF_PALE, ROOF_SLATE, ROOF_PURPLE];
        let mut houses: Vec<House> = vec![];
        let mut walls = vec![];

        for side in [-1.0f32, 1.0] {
            let mut s = s_start + rng.range(0.0, 4.0);
            let mut prev_end: Option<([f32; 2], f32)> = None; // front corner + setback of last house
            while s < s_end {
                // leave the village square open on the left
                if side < 0.0 && (s - s_square).abs() < 9.0 {
                    s += 2.0;
                    prev_end = None;
                    continue;
                }
                let barn = rng.chance(0.12);
                let w = if barn { rng.range(13.0, 17.0) } else { rng.range(6.5, 10.5) };
                let d = rng.range(5.0, 6.4);
                let wall_h = if barn { rng.range(2.8, 3.3) } else { rng.pick(&[rng.range(2.8, 3.4), rng.range(4.2, 5.4)]) };
                let roof_h = d * rng.range(0.52, 0.66);
                let setback = rng.range(1.2, 3.2);
                let (p, _, n) = road.at(s + w / 2.0);
                let off = road.half_w + setback + d / 2.0;
                let (cx, cy) = (p[0] + n[0] * side * off, p[1] + n[1] * side * off);
                let f = [-n[0] * side, -n[1] * side];
                let rot = f[0].atan2(-f[1]).to_degrees();
                let h = House {
                    x: cx,
                    y: cy,
                    rot,
                    w,
                    d,
                    wall_h,
                    roof_h,
                    wall: if barn { WALL_GREYBLUE } else { rng.pick(&walls_pal) },
                    roof: if barn { ROOF_PURPLE } else { rng.pick(&roofs_pal) },
                    chimneys: if barn { 0 } else { 1 + (rng.next() % 2) as u8 },
                    pignon: !barn && rng.chance(0.7),
                };
                if houses.iter().any(|o| overlaps(o, &h)) {
                    s += 2.0;
                    continue;
                }
                // a low garden wall fills the gap back to the previous house
                let (ps, _, _) = road.at(s);
                if let Some((corner, sb)) = prev_end {
                    let wall_off = road.half_w + (sb + setback) / 2.0 + 0.2;
                    let a = corner;
                    let b = [ps[0] + n[0] * side * wall_off, ps[1] + n[1] * side * wall_off];
                    let len = ((b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2)).sqrt();
                    if len > 1.5 && len < 9.0 && rng.chance(0.75) {
                        walls.push(GardenWall {
                            x: (a[0] + b[0]) / 2.0,
                            y: (a[1] + b[1]) / 2.0,
                            rot: (b[1] - a[1]).atan2(b[0] - a[0]).to_degrees(),
                            len,
                        });
                    }
                }
                let (pe, _, ne) = road.at(s + w);
                let wall_off = road.half_w + setback + 0.2;
                prev_end = Some(([pe[0] + ne[0] * side * wall_off, pe[1] + ne[1] * side * wall_off], setback));
                houses.push(h);
                let gap = if rng.chance(0.35) { 0.4 } else { rng.range(2.5, 7.0) };
                s += w + gap;
            }
        }

        // a second row behind the street, glimpsed between the houses
        let mut s = s_start + 6.0;
        while s < s_end + 10.0 {
            let side = if rng.chance(0.5) { -1.0 } else { 1.0 };
            let (p, _, n) = road.at(s);
            let off = road.half_w + rng.range(15.0, 22.0);
            let (w, d) = (rng.range(7.0, 12.0), rng.range(5.0, 6.0));
            let h = House {
                x: p[0] + n[0] * side * off,
                y: p[1] + n[1] * side * off,
                rot: (-n[0] * side).atan2(n[1] * side).to_degrees() + rng.range(-12.0, 12.0),
                w,
                d,
                wall_h: rng.range(2.8, 4.6),
                roof_h: d * rng.range(0.5, 0.62),
                wall: rng.pick(&walls_pal),
                roof: rng.pick(&roofs_pal),
                chimneys: 1,
                pignon: rng.chance(0.6),
            };
            if !houses.iter().any(|o| overlaps(o, &h)) {
                houses.push(h);
            }
            s += rng.range(7.0, 14.0);
        }

        let (p, _, n) = road.at(s_square);
        let well = [p[0] - n[0] * (road.half_w + 5.0), p[1] - n[1] * (road.half_w + 5.0)];
        Layout { road, houses, walls, well, village_s: (s_start, s_end) }
    }
}

impl Layout {
    pub fn in_house(&self, x: f32, y: f32, pad: f32) -> bool {
        self.houses.iter().any(|h| inside(h, x, y, pad))
    }
    pub fn near_well(&self, x: f32, y: f32, r: f32) -> bool {
        (x - self.well[0]).powi(2) + (y - self.well[1]).powi(2) < r * r
    }
}

// ---------------------------------------------------------------------------
// Detailed houses, split by material
// ---------------------------------------------------------------------------

/// One object per material so each can get its own textures.
pub struct Parts {
    /// stonework: walls, quoins, sills, chimneys (stone texture, tinted)
    pub stone: Obj,
    /// slate roofs and ridges (slate texture)
    pub roof: Obj,
    /// painted and natural wood, terracotta (plain)
    pub paint: Obj,
    /// window glass (glossy)
    pub glass: Obj,
}

impl Default for Parts {
    fn default() -> Self {
        Parts { stone: Obj::new("stone"), roof: Obj::new("roof"), paint: Obj::new("paint"), glass: Obj::new("glass") }
    }
}

fn compose(a: Xf, b: Xf) -> Xf {
    Xf { o: a.p(b.o), c: a.c * b.c - a.s * b.s, s: a.s * b.c + a.c * b.s }
}

fn cube(o: &mut Obj, xf: Xf, c: [f32; 3], s: [f32; 3], col: C, rng: &Rng) {
    add_box(o, xf, c, s, col, rng, 0.03);
}

/// A slab whose top surface is the quad a-b-c-d (counter-clockwise seen from outside).
fn slab(o: &mut Obj, xf: Xf, q: [[f32; 3]; 4], th: f32, col: C) {
    let e1 = [q[1][0] - q[0][0], q[1][1] - q[0][1], q[1][2] - q[0][2]];
    let e2 = [q[3][0] - q[0][0], q[3][1] - q[0][1], q[3][2] - q[0][2]];
    let n = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
    let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
    let n = [n[0] / l * th, n[1] / l * th, n[2] / l * th];
    let top: Vec<[f32; 3]> = q.iter().map(|p| xf.p(*p)).collect();
    let bot: Vec<[f32; 3]> = q.iter().map(|p| xf.p([p[0] - n[0], p[1] - n[1], p[2] - n[2]])).collect();
    o.face(&[top[0], top[1], top[2], top[3]], col);
    o.face(&[bot[3], bot[2], bot[1], bot[0]], scale3(col, 0.8));
    for i in 0..4 {
        let j = (i + 1) % 4;
        o.face(&[bot[i], bot[j], top[j], top[i]], scale3(col, 0.9));
    }
}

fn cylinder(o: &mut Obj, xf: Xf, base: [f32; 3], r: f32, h: f32, sides: usize, col: C) {
    let ring = |z: f32| -> Vec<[f32; 3]> {
        (0..sides)
            .map(|k| {
                let a = std::f32::consts::TAU * k as f32 / sides as f32;
                xf.p([base[0] + r * a.cos(), base[1] + r * a.sin(), base[2] + z])
            })
            .collect()
    };
    let (lo, hi) = (ring(0.0), ring(h));
    for k in 0..sides {
        let j = (k + 1) % sides;
        o.face(&[lo[k], lo[j], hi[j], hi[k]], col);
    }
    o.face(&hi, scale3(col, 1.05));
}

struct Style {
    wall: C,
    granite: C,
    frame: C,
    shutters: Option<C>,
    door: C,
}

/// Window in "face space": wall plane at y = 0, outward is -y, x along the wall.
fn window(p: &mut Parts, xf: Xf, x: f32, zc: f32, w: f32, h: f32, st: &Style, rng: &Rng) {
    let (z0, z1) = (zc - h / 2.0, zc + h / 2.0);
    // glass, set back behind the frame and surround
    p.glass.face(&[xf.p([x - w / 2.0, -0.012, z0]), xf.p([x + w / 2.0, -0.012, z0]), xf.p([x + w / 2.0, -0.012, z1]), xf.p([x - w / 2.0, -0.012, z1])], hex(0x2a3036));
    // granite surround: lintel, sill, jambs
    cube(&mut p.stone, xf, [x, -0.05, z1 + 0.12], [w + 0.4, 0.12, 0.24], st.granite, rng);
    cube(&mut p.stone, xf, [x, -0.08, z0 - 0.05], [w + 0.34, 0.18, 0.1], st.granite, rng);
    for sx in [-1.0, 1.0] {
        cube(&mut p.stone, xf, [x + sx * (w / 2.0 + 0.09), -0.045, zc], [0.18, 0.1, h], st.granite, rng);
    }
    // painted frame with a mullion and transom
    let f = 0.055;
    for (c, s) in [
        ([x, -0.035, z1 - f / 2.0], [w, 0.05, f]),
        ([x, -0.035, z0 + f / 2.0], [w, 0.05, f]),
        ([x - w / 2.0 + f / 2.0, -0.035, zc], [f, 0.05, h]),
        ([x + w / 2.0 - f / 2.0, -0.035, zc], [f, 0.05, h]),
        ([x, -0.03, zc], [0.04, 0.04, h]),
        ([x, -0.03, z0 + h * 0.62], [w, 0.04, 0.04]),
    ] {
        cube(&mut p.paint, xf, c, s, st.frame, rng);
    }
    // folded-back shutters, each three boards on two battens
    if let Some(sc) = st.shutters {
        for sx in [-1.0f32, 1.0] {
            let cx = x + sx * (w / 2.0 + 0.2 + w / 4.0);
            for b in 0..3 {
                let bx = cx - w / 4.0 + (b as f32 + 0.5) * w / 6.0;
                cube(&mut p.paint, xf, [bx, -0.03, zc], [w / 6.0 - 0.008, 0.035, h * 1.02], rng.jitter(sc, 0.05), rng);
            }
            for bz in [z0 + h * 0.2, z1 - h * 0.2] {
                cube(&mut p.paint, xf, [cx, -0.055, bz], [w / 2.0 - 0.04, 0.02, 0.07], scale3(sc, 0.85), rng);
            }
        }
    }
}

fn door(p: &mut Parts, xf: Xf, x: f32, st: &Style, rng: &Rng) {
    let (w, h) = (1.0, 2.05);
    cube(&mut p.stone, xf, [x, -0.06, h + 0.16], [w + 0.56, 0.14, 0.32], st.granite, rng);
    for sx in [-1.0, 1.0] {
        cube(&mut p.stone, xf, [x + sx * (w / 2.0 + 0.13), -0.05, h / 2.0], [0.26, 0.12, h], st.granite, rng);
    }
    for b in 0..4 {
        let bx = x - w / 2.0 + (b as f32 + 0.5) * w / 4.0;
        cube(&mut p.paint, xf, [bx, -0.02, h / 2.0], [w / 4.0 - 0.01, 0.04, h], rng.jitter(st.door, 0.06), rng);
    }
    cube(&mut p.paint, xf, [x + w * 0.32, -0.06, h * 0.5], [0.05, 0.05, 0.05], hex(0x2a2522), rng);
    // worn granite step
    cube(&mut p.stone, xf, [x, -0.32, 0.06], [w + 0.6, 0.6, 0.22], scale3(st.granite, 0.92), rng);
}

pub fn build_house_detailed(p: &mut Parts, h: &House, seed: u64) {
    let rng = Rng::new(seed);
    let xf = Xf::new(h.x, h.y, 0.0, h.rot);
    let stone_base = hex(0xd8d0c0);
    let st = Style {
        wall: mix(hex(h.wall), stone_base, 0.25),
        granite: rng.jitter(hex(0xcfcabd), 0.04),
        frame: hex(*[0xeee8da, 0xe6e0d0, 0xf2eee6].get((seed % 3) as usize).unwrap()),
        shutters: rng.chance(0.65).then(|| hex(rng.pick(&[0x3f6f9a, 0x4d7a5a, 0x8a3f34, 0x6f8fa8, 0x5c7f9c, 0xd9d4c5]))),
        door: hex(rng.pick(&[0x3f6f9a, 0x4d7a5a, 0x8a3f34, 0x7a5a3c, 0x6b4c34, 0x5c7f9c])),
    };
    // real slate is greyer than the painting's lavender; keep a hint of it
    let roof = mix(hex(h.roof), hex(0x8c8b92), 0.45);
    let (hw, hd) = (h.w / 2.0, h.d / 2.0);

    // walls + gable masonry
    add_box(&mut p.stone, xf, [0.0, 0.0, (h.wall_h - 0.6) / 2.0], [h.w, h.d, h.wall_h + 0.6], st.wall, &rng, 0.02);
    add_prism(&mut p.stone, xf, [0.0, 0.0, h.wall_h], h.w, h.d, h.roof_h, st.wall, st.wall, &rng);
    // plinth
    cube(&mut p.stone, xf, [0.0, 0.0, 0.05], [h.w + 0.1, h.d + 0.1, 0.7], scale3(st.granite, 0.85), &rng);
    // quoins up each corner, alternating long and short
    let rows = (h.wall_h / 0.3) as i32;
    for sx in [-1.0f32, 1.0] {
        for sy in [-1.0f32, 1.0] {
            for r in 0..rows {
                let (lx, ly) = if r % 2 == 0 { (0.55, 0.3) } else { (0.3, 0.55) };
                let z = 0.4 + r as f32 * 0.3 + 0.15;
                if z > h.wall_h - 0.1 {
                    break;
                }
                cube(&mut p.stone, xf, [sx * (hw - lx / 2.0 + 0.03), sy * (hd - ly / 2.0 + 0.03), z], [lx, ly, 0.29], rng.jitter(st.granite, 0.05), &rng);
            }
        }
    }

    // roof: two thick slabs of slate, eaves overhanging, then the ridge
    let slope = h.roof_h / hd;
    let (t, ov, th) = (0.1, 0.38, 0.12);
    let rw2 = if h.pignon { hw - 0.2 } else { hw + 0.3 };
    let z_r = h.wall_h + h.roof_h + t;
    let z_e = h.wall_h + t - slope * ov;
    let ye = hd + ov;
    slab(&mut p.roof, xf, [[-rw2, -ye, z_e], [rw2, -ye, z_e], [rw2, 0.0, z_r], [-rw2, 0.0, z_r]], th, roof);
    slab(&mut p.roof, xf, [[rw2, ye, z_e], [-rw2, ye, z_e], [-rw2, 0.0, z_r], [rw2, 0.0, z_r]], th, roof);
    cube(&mut p.roof, xf, [0.0, 0.0, z_r + 0.04], [rw2 * 2.0 + 0.06, 0.3, 0.16], scale3(roof, 0.8), &rng);
    if h.pignon {
        // granite coping along the top of each gable wall
        for sx in [-1.0f32, 1.0] {
            let (x0, x1) = (sx * hw, sx * (hw - 0.4));
            let (a, b) = if sx > 0.0 { (x1, x0) } else { (x0, x1) };
            let zc = z_r + 0.2;
            let ze = h.wall_h + 0.18 - slope * 0.1;
            slab(&mut p.stone, xf, [[a, -(hd + 0.1), ze], [b, -(hd + 0.1), ze], [b, 0.0, zc], [a, 0.0, zc]], 0.2, st.granite);
            slab(&mut p.stone, xf, [[b, hd + 0.1, ze], [a, hd + 0.1, ze], [a, 0.0, zc], [b, 0.0, zc]], 0.2, st.granite);
        }
    } else {
        // painted barge boards under the overhanging verges
        for sx in [-1.0f32, 1.0] {
            let x = sx * (rw2 + 0.02);
            for sy in [-1.0f32, 1.0] {
                let (a, b) = ([x, sy * ye, z_e - th], [x, 0.0, z_r - th]);
                let (a2, b2) = ([x, sy * ye, z_e - th - 0.18], [x, 0.0, z_r - th - 0.18]);
                let q = if sx * sy > 0.0 { [a2, b2, b, a] } else { [a, b, b2, a2] };
                p.paint.face(&q.map(|v| xf.p(v)), scale3(st.frame, 0.9));
            }
        }
    }

    // chimneys with caps and clay pots
    for k in 0..h.chimneys {
        let sx = if k == 0 { 1.0 } else { -1.0 };
        let cx = sx * (hw - 0.5);
        let top = z_r + 1.0;
        let bot = h.wall_h + h.roof_h * 0.4;
        cube(&mut p.stone, xf, [cx, 0.0, (top + bot) / 2.0], [0.85, 1.05, top - bot], st.wall, &rng);
        cube(&mut p.stone, xf, [cx, 0.0, top + 0.05], [1.0, 1.2, 0.1], st.granite, &rng);
        let pots = 1 + (rng.next() % 2) as usize;
        for i in 0..pots {
            let py = if pots == 1 { 0.0 } else { (i as f32 - 0.5) * 0.45 };
            cylinder(&mut p.paint, xf, [cx, py, top + 0.1], 0.12, rng.range(0.25, 0.4), 8, hex(0xb5653f));
        }
    }

    // long faces: front (towards the road) and back
    let slots = ((h.w - 1.4) / 2.1).floor().max(1.0) as i32;
    let two_storey = h.wall_h > 3.8;
    for (side, face) in [(0, Xf::new(0.0, -hd, 0.0, 0.0)), (1, Xf::new(0.0, hd, 0.0, 180.0))] {
        let fx = compose(xf, face);
        let door_slot = if side == 0 { (rng.next() % slots as u64) as i32 } else { -1 };
        for s in 0..slots {
            let x = -hw + 0.7 + (s as f32 + 0.5) * (h.w - 1.4) / slots as f32;
            if s == door_slot {
                door(p, fx, x, &st, &rng);
            } else if side == 0 || rng.chance(0.6) {
                window(p, fx, x, 1.35, 0.85, 1.15, &st, &rng);
            }
            if two_storey && (side == 0 || rng.chance(0.5)) {
                window(p, fx, x, h.wall_h - 1.05, 0.75, 0.95, &st, &rng);
            }
        }
    }
    // gable ends: a small attic light, sometimes a ground-floor window
    for (sx, rot) in [(1.0f32, 90.0f32), (-1.0, -90.0)] {
        let fx = compose(xf, Xf::new(sx * hw, 0.0, 0.0, rot));
        if rng.chance(0.6) {
            window(p, fx, 0.0, h.wall_h + h.roof_h * 0.32, 0.55, 0.7, &st, &rng);
        }
        if rng.chance(0.35) {
            window(p, fx, 0.0, 1.35, 0.8, 1.1, &st, &rng);
        }
    }
}

fn garden_wall(p: &mut Parts, w: &GardenWall, rng: &Rng) {
    let xf = Xf::new(w.x, w.y, 0.0, w.rot);
    let h = rng.range(0.85, 1.15);
    let col = rng.jitter(hex(0xcfc6b2), 0.05);
    cube(&mut p.stone, xf, [0.0, 0.0, h / 2.0 - 0.2], [w.len, 0.45, h + 0.4], col, rng);
    cube(&mut p.stone, xf, [0.0, 0.0, h + 0.05], [w.len + 0.04, 0.55, 0.1], rng.jitter(hex(0xd6d1c4), 0.04), rng);
}

fn well(p: &mut Parts, at: [f32; 2], rng: &Rng) {
    let xf = Xf::new(at[0], at[1], 0.0, 20.0);
    cylinder(&mut p.stone, xf, [0.0, 0.0, -0.2], 0.95, 1.1, 14, hex(0xcfc6b2));
    cylinder(&mut p.glass, xf, [0.0, 0.0, -0.2], 0.72, 1.12, 14, hex(0x1d2226));
    let wood = hex(0x6b5038);
    for sx in [-1.0, 1.0] {
        cube(&mut p.paint, xf, [sx * 0.85, 0.0, 1.3], [0.14, 0.14, 2.2], wood, rng);
    }
    cube(&mut p.paint, xf, [0.0, 0.0, 1.75], [1.9, 0.1, 0.1], wood, rng);
    cylinder(&mut p.paint, Xf::new(at[0], at[1], 1.0, 20.0), [0.0, 0.0, 0.0], 0.02, 0.75, 4, hex(0x9a8a6a));
    let roof = hex(pal::ROOF_SLATE);
    slab(&mut p.roof, xf, [[-1.15, -0.75, 2.2], [1.15, -0.75, 2.2], [1.15, 0.0, 2.75], [-1.15, 0.0, 2.75]], 0.07, roof);
    slab(&mut p.roof, xf, [[1.15, 0.75, 2.2], [-1.15, 0.75, 2.2], [-1.15, 0.0, 2.75], [1.15, 0.0, 2.75]], 0.07, roof);
}

pub fn build_village(layout: &Layout) -> Parts {
    let mut p = Parts::default();
    for (i, h) in layout.houses.iter().enumerate() {
        build_house_detailed(&mut p, h, 500 + i as u64);
    }
    let rng = Rng::new(77);
    for w in &layout.walls {
        garden_wall(&mut p, w, &rng);
    }
    well(&mut p, layout.well, &rng);
    p
}

// ---------------------------------------------------------------------------
// Ground and road
// ---------------------------------------------------------------------------

pub fn ground_height(x: f32, y: f32) -> f32 {
    crate::game::game_ground_h(x, y)
}

fn ground_tint(layout: &Layout, x: f32, y: f32) -> C {
    // lush green near the houses, warmer hay-coloured fields further out
    let d = ((x - 3.0).powi(2) / 1.5 + (y - 18.0).powi(2)).sqrt();
    let field = smoothstep(35.0, 70.0, d) * smoothstep(0.35, 0.6, fbm(x * 0.02, y * 0.02, 90, 3));
    let patch = fbm(x * 0.09, y * 0.09, 91, 3);
    let mut c = mix(hex(0xf4f8e8), hex(0xe9f2c9), patch);
    c = mix(c, hex(0xe8d49a), field);
    c = mix(c, hex(0xcdd6b0), (fbm(x * 0.3, y * 0.3, 92, 2) - 0.55).max(0.0) * 1.5);
    // trodden earth along the road verges
    let e = layout.road.edge_dist(x, y);
    mix(c, hex(0xd8c4a0), smoothstep(1.2, -0.2, e) * 0.8)
}

pub fn build_ground(layout: &Layout) -> Vec<Obj> {
    let mut out = vec![];
    for (name, x0, x1, y0, y1, step, dz) in [
        ("ground", -120.0f32, 130.0f32, -130.0f32, 150.0f32, 1.0f32, 0.0f32),
        ("ground_far", -1600.0, 1600.0, -1600.0, 1600.0, 40.0, -0.5),
    ] {
        let mut o = Obj::new(name);
        let nx = ((x1 - x0) / step) as usize;
        let ny = ((y1 - y0) / step) as usize;
        for j in 0..=ny {
            let y = y0 + j as f32 * step;
            for i in 0..=nx {
                let x = x0 + i as f32 * step;
                o.verts.push([x, y, ground_height(x, y) + dz]);
                o.uvs.push([x, -y]);
                o.cols.push(if step > 2.0 { hex(0xe8dcaa) } else { ground_tint(layout, x, y) });
            }
        }
        let stride = (nx + 1) as u32;
        for j in 0..ny as u32 {
            for i in 0..nx as u32 {
                let a = j * stride + i;
                o.faces.push(vec![a, a + 1, a + 1 + stride, a + stride]);
            }
        }
        out.push(o);
    }
    out
}

pub fn build_road(layout: &Layout) -> Obj {
    let r = &layout.road;
    let mut o = Obj::new("road");
    let n = r.pts.len();
    for i in 0..n {
        let s = i as f32 * r.step;
        let (p, _, nn) = r.at(s);
        let hw = r.half_width(s);
        for k in 0..5 {
            let a = (k as f32 / 4.0) * 2.0 - 1.0; // -1..1 across
            let (x, y) = (p[0] + nn[0] * a * hw, p[1] + nn[1] * a * hw);
            // a slight crown, and two worn ruts
            let crown = 0.05 * (1.0 - a * a) - 0.02 * (-(((a.abs() - 0.5) * 6.0).powi(2))).exp();
            o.verts.push([x, y, ground_height(x, y) + 0.03 + crown]);
            o.uvs.push([a * hw, s]);
            o.cols.push(hex(0xffffff));
        }
    }
    for i in 0..n as u32 - 1 {
        for k in 0..4u32 {
            let a = i * 5 + k;
            o.faces.push(vec![a + 5, a + 6, a + 1, a]);
        }
    }
    o
}

// ---------------------------------------------------------------------------
// Grass and flowers, chunked so the engine can cull them
// ---------------------------------------------------------------------------

pub const CHUNK: f32 = 24.0;

fn chunk_of(x: f32, y: f32) -> (i32, i32) {
    ((x / CHUNK).floor() as i32, (y / CHUNK).floor() as i32)
}

/// A curved, tapering blade with its own soft normals (lit like the ground).
#[allow(clippy::too_many_arguments)]
fn blade(o: &mut Obj, base: [f32; 3], h: f32, w: f32, facing: f32, bend: f32, col: C, tip: C) {
    let (fx, fy) = (facing.cos(), facing.sin()); // across the blade
    let (bx, by) = (-fy, fx); // the way it leans
    let pts = [(0.0f32, 1.0f32), (0.4, 0.85), (0.75, 0.5), (1.0, 0.0)];
    let base_i = o.verts.len() as u32;
    let n = norm([bx * 0.4, by * 0.4, 1.0]);
    for (k, (t, wk)) in pts.iter().enumerate() {
        let lean = bend * t * t;
        let c = [base[0] + bx * lean, base[1] + by * lean, base[2] + h * t * (1.0 - 0.15 * bend.abs() * t)];
        let col_k = match k {
            0 => scale3(col, 0.42),
            1 => scale3(col, 0.78),
            2 => col,
            _ => tip,
        };
        if k < 3 {
            for s in [-1.0f32, 1.0] {
                o.verts.push([c[0] + fx * w * 0.5 * wk * s, c[1] + fy * w * 0.5 * wk * s, c[2]]);
                o.cols.push(col_k);
                o.normals.push(n);
            }
        } else {
            o.verts.push(c);
            o.cols.push(col_k);
            o.normals.push(n);
        }
    }
    let b = base_i;
    o.faces.push(vec![b, b + 1, b + 3, b + 2]);
    o.faces.push(vec![b + 2, b + 3, b + 5, b + 4]);
    o.faces.push(vec![b + 4, b + 5, b + 6]);
}

fn norm(v: [f32; 3]) -> [f32; 3] {
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    [v[0] / l, v[1] / l, v[2] / l]
}

/// Clumps per square metre: thick round the village, thinning into the distance.
fn grass_density(layout: &Layout, x: f32, y: f32, scale: f32) -> f32 {
    let dc = ((x - 3.0).powi(2) / 1.4 + (y - 18.0).powi(2)).sqrt();
    let near = 1.0 - smoothstep(45.0, 95.0, dc);
    let (rd, _) = layout.road.nearest(x, y);
    let by_road = 1.0 - smoothstep(10.0, 30.0, rd);
    let patchy = 0.6 + 0.8 * fbm(x * 0.06, y * 0.06, 95, 2);
    (0.6 + 2.0 * near.max(by_road)) * patchy * scale
}

pub fn build_grass(layout: &Layout, density_scale: f32) -> Vec<Obj> {
    use pal::*;
    let rng = Rng::new(404);
    let mut chunks: std::collections::HashMap<(i32, i32), Obj> = Default::default();
    let greens = [0x5f8a35, 0x6f9a3c, 0x7ea845, 0x8db14e, 0x4f7a30, 0x9cb55a, 0x6a8c3a, 0x7a9a40];
    let dry = [0xb8a858, 0xc4b064, 0xa89a50];
    let (x0, x1, y0, y1) = (-80.0f32, 90.0f32, -90.0f32, 115.0f32);
    let cell = 1.0;
    let mut y = y0;
    while y < y1 {
        let mut x = x0;
        while x < x1 {
            let dens = grass_density(layout, x + 0.5, y + 0.5, density_scale);
            let mut n = dens.floor() as i32 + (rng.f() < dens.fract()) as i32;
            while n > 0 {
                n -= 1;
                let (cx, cy) = (x + rng.f() * cell, y + rng.f() * cell);
                if layout.road.edge_dist(cx, cy) < 0.15 || layout.in_house(cx, cy, 0.15) || layout.near_well(cx, cy, 1.1) {
                    continue;
                }
                let field = smoothstep(0.35, 0.6, fbm(cx * 0.02, cy * 0.02, 90, 3))
                    * smoothstep(35.0, 70.0, ((cx - 3.0).powi(2) / 1.5 + (cy - 18.0).powi(2)).sqrt());
                let edge = layout.road.edge_dist(cx, cy);
                // short near the road and houses, long in the meadows
                let tall = smoothstep(0.5, 6.0, edge) * (0.6 + 0.4 * fbm(cx * 0.1, cy * 0.1, 96, 2));
                let o = chunks.entry(chunk_of(cx, cy)).or_insert_with(|| Obj::new("grass"));
                let blades = 5 + (rng.next() % 6) as usize;
                let base_col = if rng.f() < 0.15 + field * 0.5 { hex(rng.pick(&dry)) } else { hex(rng.pick(&greens)) };
                for _ in 0..blades {
                    let (bx, by) = (cx + rng.range(-0.13, 0.13), cy + rng.range(-0.13, 0.13));
                    let h = rng.range(0.16, 0.3) + tall * rng.range(0.15, 0.45);
                    let col = rng.jitter(base_col, 0.1);
                    let tip = mix(col, hex(0xd8d27a), rng.range(0.1, 0.45));
                    blade(o, [bx, by, ground_height(bx, by) - 0.02], h, rng.range(0.025, 0.045), rng.range(0.0, 6.283), rng.range(-0.25, 0.25) * h, col, tip);
                }
                // the odd seed head standing above the rest
                if rng.f() < 0.05 + 0.1 * tall {
                    let h = rng.range(0.6, 0.95);
                    let col = hex(rng.pick(&[OLIVE, 0xb8a858, 0x9a9a50]));
                    blade(o, [cx, cy, ground_height(cx, cy)], h, 0.012, rng.range(0.0, 6.283), rng.range(-0.1, 0.1), col, hex(0xd9c27a));
                }
            }
            x += cell;
        }
        y += cell;
    }
    chunks.into_values().collect()
}

/// Drifts of wild flowers you can't pick (the pickable ones are spawned separately).
pub fn build_flower_drifts(layout: &Layout) -> Vec<Obj> {
    let rng = Rng::new(505);
    let meshes: Vec<Vec<Obj>> = ItemKind::ALL[..4].iter().map(|k| (0..VARIANTS).map(|v| item_mesh(*k, v)).collect()).collect();
    let mut chunks: std::collections::HashMap<(i32, i32), Obj> = Default::default();
    for _ in 0..360 {
        let (px, py) = (rng.range(-80.0, 90.0), rng.range(-90.0, 110.0));
        if layout.road.edge_dist(px, py) < 1.0 || layout.in_house(px, py, 1.5) {
            continue;
        }
        // poppies make the big red drifts; daisies and buttercups smaller ones
        let kind = rng.pick(&[0usize, 0, 0, 1, 2, 2, 3, 3]);
        let r = if kind == 0 { rng.range(2.0, 6.0) } else { rng.range(1.0, 3.0) };
        let count = (r * r * rng.range(2.5, 5.0)) as usize;
        for _ in 0..count {
            let a = rng.range(0.0, 6.283);
            let d = r * rng.f().sqrt();
            let (x, y) = (px + a.cos() * d, py + a.sin() * d);
            if layout.road.edge_dist(x, y) < 0.3 || layout.in_house(x, y, 0.2) {
                continue;
            }
            let k = if rng.chance(0.85) { kind } else { (rng.next() % 4) as usize };
            let s = rng.range(0.9, 1.25);
            let stretch = rng.range(1.2, 1.7);
            let o = chunks.entry(chunk_of(x, y)).or_insert_with(|| Obj::new("flowers"));
            o.append(&meshes[k][(rng.next() % VARIANTS as u64) as usize], [x, y, ground_height(x, y)], rng.range(0.0, 360.0), [s, s, s * stretch]);
        }
    }
    chunks.into_values().collect()
}

pub struct Pickup {
    pub kind: ItemKind,
    pub variant: u32,
    pub pos: [f32; 3],
    pub yaw: f32,
}

/// Things to collect, scattered along the verges, round the village and out in the fields.
pub fn pickups(layout: &Layout, count: usize) -> Vec<Pickup> {
    let rng = Rng::new(99);
    let weights = [(ItemKind::Poppy, 26.0), (ItemKind::Cornflower, 14.0), (ItemKind::Daisy, 16.0), (ItemKind::Buttercup, 12.0), (ItemKind::Wheat, 10.0), (ItemKind::Feather, 6.0), (ItemKind::Shell, 5.0), (ItemKind::Pebble, 6.0)];
    let total: f32 = weights.iter().map(|w| w.1).sum();
    let mut out = vec![];
    while out.len() < count {
        let (x, y) = if rng.chance(0.4) {
            // along the road verges
            let s = rng.range(0.0, layout.road.len());
            let (p, _, n) = layout.road.at(s);
            let off = (layout.road.half_width(s) + rng.range(0.4, 3.5)) * if rng.chance(0.5) { 1.0 } else { -1.0 };
            (p[0] + n[0] * off, p[1] + n[1] * off)
        } else {
            (rng.range(-45.0, 50.0), rng.range(-60.0, 70.0))
        };
        if layout.road.edge_dist(x, y) < 0.3 || layout.in_house(x, y, 0.8) || layout.near_well(x, y, 1.3) {
            continue;
        }
        let mut t = rng.f() * total;
        let mut kind = ItemKind::Poppy;
        for (k, w) in weights {
            t -= w;
            if t <= 0.0 {
                kind = k;
                break;
            }
        }
        out.push(Pickup { kind, variant: (rng.next() % VARIANTS as u64) as u32, pos: [x, y, ground_height(x, y)], yaw: rng.range(0.0, 360.0) });
    }
    out
}
