//! Procedural, seamlessly tiling material textures: albedo (sRGB) + normal map,
//! each with a full box-filtered mip chain. RGBA8, row-major.

use crate::{Rng, hex, mix};

pub struct Texture {
    pub size: u32,
    /// mip 0 first, down to 1x1
    pub mips: Vec<Vec<u8>>,
}

pub struct MaterialTextures {
    pub albedo: Texture,
    pub normal: Texture,
    /// metres covered by one repeat of the texture
    pub tile_m: f32,
}

// ---------------------------------------------------------------------------
// tiling helpers
// ---------------------------------------------------------------------------

fn h2(x: i32, y: i32, seed: u32) -> f32 {
    let mut h = (x as u32).wrapping_mul(0x27d4_eb2d) ^ (y as u32).wrapping_mul(0x1656_67b1) ^ seed.wrapping_mul(0x9e37_79b9);
    h = (h ^ (h >> 15)).wrapping_mul(0x85eb_ca6b);
    h ^= h >> 13;
    (h & 0xff_ffff) as f32 / 16_777_216.0
}

/// Value noise that repeats every `period` units.
fn pnoise(x: f32, y: f32, period: i32, seed: u32) -> f32 {
    let (xf, yf) = (x.floor(), y.floor());
    let (fx, fy) = (x - xf, y - yf);
    let (sx, sy) = (fx * fx * (3.0 - 2.0 * fx), fy * fy * (3.0 - 2.0 * fy));
    let w = |i: i32| i.rem_euclid(period);
    let (i, j) = (xf as i32, yf as i32);
    let a = h2(w(i), w(j), seed);
    let b = h2(w(i + 1), w(j), seed);
    let c = h2(w(i), w(j + 1), seed);
    let d = h2(w(i + 1), w(j + 1), seed);
    let top = a + (b - a) * sx;
    top + (c + (d - c) * sx - top) * sy
}

/// Tiling fbm over the unit square (u, v in 0..1), base frequency `f` cells.
fn pfbm(u: f32, v: f32, f: i32, oct: u32, seed: u32) -> f32 {
    let (mut s, mut a, mut n, mut p) = (0.0, 0.5, 0.0, f);
    for o in 0..oct {
        s += a * pnoise(u * p as f32, v * p as f32, p, seed + o * 31);
        n += a;
        a *= 0.5;
        p *= 2;
    }
    s / n
}

struct Canvas {
    n: usize,
    col: Vec<[f32; 3]>, // sRGB 0..1
    h: Vec<f32>,
}

impl Canvas {
    fn new(n: usize) -> Self {
        Canvas { n, col: vec![[0.0; 3]; n * n], h: vec![0.0; n * n] }
    }
    fn idx(&self, x: i32, y: i32) -> usize {
        let n = self.n as i32;
        (y.rem_euclid(n) * n + x.rem_euclid(n)) as usize
    }
    fn albedo(&self) -> Texture {
        let mut d = Vec::with_capacity(self.n * self.n * 4);
        for c in &self.col {
            d.extend([to8(c[0]), to8(c[1]), to8(c[2]), 255]);
        }
        mipmapped(self.n as u32, d)
    }
    fn normal(&self, strength: f32) -> Texture {
        let n = self.n as i32;
        let mut d = Vec::with_capacity(self.n * self.n * 4);
        for y in 0..n {
            for x in 0..n {
                let dx = (self.h[self.idx(x - 1, y)] - self.h[self.idx(x + 1, y)]) * strength;
                let dy = (self.h[self.idx(x, y - 1)] - self.h[self.idx(x, y + 1)]) * strength;
                let l = (dx * dx + dy * dy + 1.0).sqrt();
                d.extend([to8(dx / l * 0.5 + 0.5), to8(dy / l * 0.5 + 0.5), to8(1.0 / l * 0.5 + 0.5), 255]);
            }
        }
        mipmapped(self.n as u32, d)
    }
}

fn to8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

fn mipmapped(size: u32, base: Vec<u8>) -> Texture {
    let mut mips = vec![base];
    let mut s = size as usize;
    while s > 1 {
        let prev = mips.last().unwrap();
        let h = s / 2;
        let mut next = vec![0u8; h * h * 4];
        for y in 0..h {
            for x in 0..h {
                for c in 0..4 {
                    let p = |xx: usize, yy: usize| prev[(yy * s + xx) * 4 + c] as u32;
                    let sum = p(2 * x, 2 * y) + p(2 * x + 1, 2 * y) + p(2 * x, 2 * y + 1) + p(2 * x + 1, 2 * y + 1);
                    next[(y * h + x) * 4 + c] = ((sum + 2) / 4) as u8;
                }
            }
        }
        mips.push(next);
        s = h;
    }
    Texture { size, mips }
}

fn smooth(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

// ---------------------------------------------------------------------------
// Rubble-stone wall, lime-washed (tinted per house by vertex colour)
// ---------------------------------------------------------------------------

pub fn stone_wall(n: usize) -> MaterialTextures {
    let tile = 2.0f32; // metres
    let rng = Rng::new(11);
    // courses of stone that sum exactly to the tile height
    let mut rows = vec![];
    let mut y = 0.0;
    while y < tile - 0.12 {
        let h = rng.range(0.11, 0.24);
        rows.push((y, h));
        y += h;
    }
    let k = tile / y;
    let rows: Vec<(f32, f32)> = rows.into_iter().map(|(a, b)| (a * k, b * k)).collect();
    // stones in each course: (start x, width, colour, bulge)
    let tints = [0xd9d2c4, 0xd2cab8, 0xcdbfa4, 0xc8c1b6, 0xd8ccb0, 0xc4b49c, 0xe2dccf];
    let courses: Vec<Vec<(f32, f32, [f32; 3], f32)>> = rows
        .iter()
        .map(|_| {
            let mut v = vec![];
            let off = rng.range(0.0, tile);
            let mut x = 0.0;
            while x < tile - 0.15 {
                let w = rng.range(0.16, 0.46);
                v.push((x, w, hex(rng.pick(&tints)), rng.range(0.6, 1.0)));
                x += w;
            }
            let k = tile / x;
            v.into_iter().map(|(a, b, c, d)| ((a * k + off) % tile, b * k, c, d)).collect()
        })
        .collect();

    let mut cv = Canvas::new(n);
    let px = tile / n as f32;
    for j in 0..n {
        for i in 0..n {
            let (u, v) = (i as f32 / n as f32, j as f32 / n as f32);
            // warp so the joints wander like hand-laid stone
            let wx = (pfbm(u, v, 6, 3, 1) - 0.5) * 0.09;
            let wy = (pfbm(u, v, 6, 3, 2) - 0.5) * 0.07;
            let (x, y) = ((u * tile + wx).rem_euclid(tile), (v * tile + wy).rem_euclid(tile));
            let r = rows.iter().position(|(a, h)| y >= *a && y < a + h).unwrap_or(rows.len() - 1);
            let (ry, rh) = rows[r];
            let course = &courses[r];
            let mut best = (0usize, 0.0f32);
            for (si, (sx, sw, _, _)) in course.iter().enumerate() {
                let dx = (x - sx).rem_euclid(tile);
                if dx < *sw {
                    best = (si, dx.min(sw - dx));
                }
            }
            let (si, edge_x) = best;
            let (_, _, scol, bulge) = course[si];
            let edge = edge_x.min(y - ry).min(ry + rh - y);
            let mortar_w = 0.018 + 0.012 * pnoise(u * 40.0, v * 40.0, 40, 9);
            let speck = pnoise(u * 300.0, v * 300.0, 300, 4);
            let grain = pfbm(u, v, 24, 3, 5);
            let lime = pfbm(u, v, 3, 4, 7); // patches where the whitewash survives
            let is_mortar = edge < mortar_w;
            let mut c = if is_mortar {
                mix(hex(0xd6cdbb), hex(0xb9ae98), speck)
            } else {
                let c = mix(scol, crate::scale3(scol, 0.82), grain);
                mix(c, hex(0x8e8679), (speck - 0.8).max(0.0) * 2.0)
            };
            c = mix(c, hex(0xeee8dc), 0.25 + smooth(0.3, 0.7, lime) * 0.5);
            // weathering streaks running down from the top
            let streak = pnoise(u * 60.0, v * 3.0, 60, 12);
            c = crate::scale3(c, 1.0 - 0.05 * smooth(0.6, 0.9, streak));
            let h = if is_mortar {
                0.0
            } else {
                (smooth(0.0, 0.09, edge - mortar_w).sqrt() * bulge) + grain * 0.25 + speck * 0.05
            };
            let id = j * n + i;
            cv.col[id] = c;
            cv.h[id] = h * 0.06 / px; // height in pixels
        }
    }
    MaterialTextures { albedo: cv.albedo(), normal: cv.normal(0.18), tile_m: tile }
}

// ---------------------------------------------------------------------------
// Slate roof: staggered rows, each slate slightly different
// ---------------------------------------------------------------------------

pub fn slate_roof(n: usize) -> MaterialTextures {
    let tile = 2.0f32;
    let rows = 10;
    let rng = Rng::new(21);
    let row_h = tile / rows as f32;
    let per_row = 7;
    let mut cv = Canvas::new(n);
    let px = tile / n as f32;
    let shade: Vec<Vec<(f32, f32)>> = (0..rows)
        .map(|_| (0..per_row).map(|_| (rng.range(0.78, 1.08), rng.range(0.0, 1.0))).collect())
        .collect();
    for j in 0..n {
        for i in 0..n {
            let (u, v) = (i as f32 / n as f32, j as f32 / n as f32);
            let y = v * tile;
            let r = ((y / row_h) as usize).min(rows - 1);
            let fy = y / row_h - r as f32; // 0 at the top of the row, 1 at the bottom edge
            let off = if r % 2 == 0 { 0.0 } else { 0.5 };
            let sx = (u * per_row as f32 + off + (pnoise(u * 8.0, v * 8.0, 8, 3) - 0.5) * 0.08).rem_euclid(per_row as f32);
            let si = (sx as usize).min(per_row - 1);
            let fx = sx - si as f32;
            let (k, lich) = shade[r][si];
            let grain = pfbm(u, v, 32, 3, 8);
            let mut c = crate::scale3(mix(hex(0xb4b2b8), hex(0x9c99a4), grain), k);
            // lichen spots, a Breton roof trademark
            let l = pnoise(u * 90.0, v * 90.0, 90, 14);
            if lich > 0.7 && l > 0.72 {
                c = mix(c, hex(0xd2a14a), (l - 0.72) * 4.0);
            }
            let gap = fx < 0.025 || fx > 0.975;
            let bottom = fy > 0.94;
            if gap {
                c = crate::scale3(c, 0.45);
            }
            if bottom {
                c = crate::scale3(c, 0.6);
            }
            // each slate rises towards its exposed bottom edge, then steps down
            let mut h = fy * 0.6 + grain * 0.15;
            if gap {
                h -= 0.3;
            }
            if bottom {
                h = 0.0;
            }
            let id = j * n + i;
            cv.col[id] = c;
            cv.h[id] = h * 0.012 / px;
        }
    }
    MaterialTextures { albedo: cv.albedo(), normal: cv.normal(0.9), tile_m: tile }
}

// ---------------------------------------------------------------------------
// Ground: soil densely covered in short grass strokes
// ---------------------------------------------------------------------------

pub fn grass_ground(n: usize) -> MaterialTextures {
    let tile = 3.0f32;
    let mut cv = Canvas::new(n);
    for j in 0..n {
        for i in 0..n {
            let (u, v) = (i as f32 / n as f32, j as f32 / n as f32);
            let s = pfbm(u, v, 12, 4, 30);
            let id = j * n + i;
            cv.col[id] = mix(hex(0x6b5a3c), hex(0x5a6a32), s);
            cv.h[id] = s * 1.0;
        }
    }
    let rng = Rng::new(31);
    let greens = [0x5f8a35, 0x6f9a3c, 0x7ea845, 0x8db14e, 0x4f7a30, 0x9cb55a, 0xa8a24c, 0x6a8c3a];
    let strokes = n * n / 14;
    for _ in 0..strokes {
        let (x0, y0) = (rng.range(0.0, n as f32), rng.range(0.0, n as f32));
        let ang = rng.range(0.0, std::f32::consts::TAU);
        let len = rng.range(4.0, 11.0) * n as f32 / 1024.0;
        let col = rng.jitter(hex(rng.pick(&greens)), 0.12);
        let steps = (len * 2.0) as i32 + 1;
        for k in 0..=steps {
            let t = k as f32 / steps as f32;
            let (x, y) = (x0 + ang.cos() * len * t, y0 + ang.sin() * len * t);
            let id = cv.idx(x as i32, y as i32);
            // blades are darker at the root, lighter at the tip
            cv.col[id] = mix(crate::scale3(col, 0.7), col, t);
            cv.h[id] = 1.5 + t * 2.0 + rng.f() * 0.3;
        }
    }
    MaterialTextures { albedo: cv.albedo(), normal: cv.normal(0.25), tile_m: tile }
}

// ---------------------------------------------------------------------------
// Packed-earth road with pebbles and cart ruts
// ---------------------------------------------------------------------------

pub fn dirt_road(n: usize) -> MaterialTextures {
    let tile = 3.0f32;
    let mut cv = Canvas::new(n);
    for j in 0..n {
        for i in 0..n {
            let (u, v) = (i as f32 / n as f32, j as f32 / n as f32);
            let s = pfbm(u, v, 8, 5, 40);
            let f = pnoise(u * 200.0, v * 200.0, 200, 41);
            let id = j * n + i;
            let mut c = mix(hex(0xb89c76), hex(0x9c8060), s);
            c = mix(c, hex(0xcab08a), (f - 0.6).max(0.0) * 2.0);
            cv.col[id] = c;
            cv.h[id] = s * 3.0 + f * 0.6;
        }
    }
    let rng = Rng::new(42);
    let stones = [0xa9a49a, 0x8f8a82, 0xc2b8a6, 0x7d766c, 0xb5a892];
    for _ in 0..n * n / 900 {
        let (cx, cy) = (rng.range(0.0, n as f32), rng.range(0.0, n as f32));
        let r = rng.range(1.5, 6.0) * n as f32 / 1024.0;
        let col = mix(rng.jitter(hex(rng.pick(&stones)), 0.1), hex(0xb09878), 0.4);
        let ri = r.ceil() as i32 + 1;
        for dy in -ri..=ri {
            for dx in -ri..=ri {
                let d = ((dx * dx + dy * dy) as f32).sqrt() / r;
                if d < 1.0 {
                    let id = cv.idx(cx as i32 + dx, cy as i32 + dy);
                    let shade = 1.0 - 0.25 * (dx + dy) as f32 / (2.0 * r);
                    cv.col[id] = crate::scale3(col, shade);
                    cv.h[id] += (1.0 - d * d).sqrt() * r * 0.8;
                }
            }
        }
    }
    MaterialTextures { albedo: cv.albedo(), normal: cv.normal(0.6), tile_m: tile }
}
