//! Bramble, the hermit in the bear suit. He keeps a little camp by the track
//! just outside the yard gate: a crate of wares, a lantern on a pole and a
//! patched lean-to. Look at him and click to trade: he sells tools and seeds
//! for the coins the deposit box by the porch pays for your crops.
//!
//! Controls (while trading)
//!   click Buy ... buy one lot
//!   Esc ......... leave (walking away works too)

use std::f32::consts::PI;

use bevy::{
    prelude::*,
    window::{CursorGrabMode, CursorOptions, PrimaryWindow},
};

use crate::crops::Crop;
use crate::deposit::Purse;
use crate::editor::Editing;
use crate::farm::srgb;
use crate::inventory_ui::{Crosshair, icon_image};
use crate::items::{Inventory, Item, ItemLooks, TOTAL_SLOTS, rest_pose};
use crate::terrain;
use crate::voxel::VoxelWorld;
use crate::voxel_mesh::MiniVoxelBuilder;
use crate::Player;

/// Where Bramble stands: south of the track, a few steps past the yard gate.
pub const HERMIT_AT: Vec2 = Vec2::new(10.0, -2.9);
/// Which way he faces when nobody's about (toward the track and the gate).
const REST_YAW: f32 = PI - 0.45;
/// His crate of wares, between him and the track.
const CRATE_AT: Vec2 = Vec2::new(9.75, -1.95);
const CRATE_HALF: Vec2 = Vec2::new(0.52, 0.30);
/// How far off you can talk to him, and how far you can wander before he stops trading.
const TALK_REACH: f32 = 4.5;
const LEAVE_DIST: f32 = 6.0;

/// Mini-voxel size for the hermit (same as the player's character).
const CV: f32 = 0.04;
/// Mini-voxel size for the camp props.
const PV: f32 = 0.05;
const NECK_Y: f32 = 33.0 * CV;
const SHOULDER_Y: f32 = 30.0 * CV;
const SHOULDER_X: f32 = 9.0 * CV;

// ---------------------------------------------------------------------------
// Trade
// ---------------------------------------------------------------------------

/// Something Bramble sells: so many of an item for a price.
#[derive(Clone, Copy)]
struct Ware {
    item: Item,
    count: u32,
    price: u32,
}

/// Priced against what the deposit box pays (a radish fetches 6, a pumpkin 25).
const WARES: [Ware; 11] = [
    Ware { item: Item::Hoe, count: 1, price: 30 },
    Ware { item: Item::Shovel, count: 1, price: 40 },
    Ware { item: Item::Pickaxe, count: 1, price: 60 },
    Ware { item: Item::WaterBucket, count: 1, price: 25 },
    Ware { item: Item::Seeds(Crop::Radish), count: 8, price: 20 },
    Ware { item: Item::Seeds(Crop::Sunflower), count: 4, price: 30 },
    Ware { item: Item::Seeds(Crop::Poppy), count: 4, price: 30 },
    Ware { item: Item::Seeds(Crop::Lavender), count: 4, price: 35 },
    Ware { item: Item::Seeds(Crop::Bluebell), count: 3, price: 35 },
    Ware { item: Item::Seeds(Crop::Strawberry), count: 4, price: 40 },
    Ware { item: Item::Seeds(Crop::Pumpkin), count: 2, price: 50 },
];

const GREETINGS: [&str; 6] = [
    "\"Hrm. Don't mind the suit. The bees leave me be in it.\"",
    "\"Coins only, friend. The box by the porch pays for crops.\"",
    "\"Forty winters out here. Fur beats wool, every time.\"",
    "\"Sharp tools, honest seeds. No haggling with a bear.\"",
    "\"Shh. The river's listening. What'll it be?\"",
    "\"Grow me something sweet and I'll make it worth your while.\"",
];

/// Can `n` of `item` fit in the pack?
fn room_for(inv: &Inventory, item: Item, n: u32) -> bool {
    let mut room = 0;
    for slot in &inv.slots[..TOTAL_SLOTS] {
        room += match slot {
            None => item.max_stack(),
            Some(s) if s.item == item => item.max_stack().saturating_sub(s.count),
            _ => 0,
        };
        if room >= n {
            return true;
        }
    }
    false
}

/// The state of talking with Bramble.
#[derive(Resource, Default)]
pub struct ShopState {
    pub open: bool,
    /// what to tell the player when looking at him
    pub hint: String,
    /// the click this frame was his (so nothing else acts on it)
    pub consumed_click: bool,
    /// Esc this frame closed the shop (so the menu doesn't open)
    pub consumed_escape: bool,
    /// how long since he last waved
    wave: f32,
    greeting: usize,
    message: String,
    message_t: f32,
}

impl ShopState {
    fn say(&mut self, s: impl Into<String>) {
        self.message = s.into();
        self.message_t = 0.0;
    }
}

// ---------------------------------------------------------------------------
// The hermit's model (faces -Z, like the player's)
// ---------------------------------------------------------------------------

struct Fur {
    fur: Vec3,
    dark: Vec3,
    hi: Vec3,
    belly: Vec3,
    muzzle: Vec3,
    nose: Vec3,
    skin: Vec3,
    cheek: Vec3,
    beard: Vec3,
    beard_shade: Vec3,
    eye: Vec3,
    tooth: Vec3,
    claw: Vec3,
    rope: Vec3,
    patch_moss: Vec3,
    patch_rust: Vec3,
    patch_blue: Vec3,
    stitch: Vec3,
    staff: Vec3,
    staff_dark: Vec3,
    leather: Vec3,
    tin: Vec3,
    ribbon: Vec3,
}

impl Fur {
    fn new() -> Self {
        Fur {
            fur: srgb(0.46, 0.28, 0.14),
            dark: srgb(0.34, 0.19, 0.09),
            hi: srgb(0.58, 0.37, 0.19),
            belly: srgb(0.80, 0.62, 0.40),
            muzzle: srgb(0.74, 0.55, 0.34),
            nose: srgb(0.09, 0.07, 0.06),
            skin: srgb(0.88, 0.66, 0.52),
            cheek: srgb(0.92, 0.50, 0.44),
            beard: srgb(0.93, 0.92, 0.88),
            beard_shade: srgb(0.76, 0.75, 0.72),
            eye: srgb(0.10, 0.09, 0.08),
            tooth: srgb(0.98, 0.95, 0.86),
            claw: srgb(0.94, 0.90, 0.78),
            rope: srgb(0.84, 0.70, 0.40),
            patch_moss: srgb(0.30, 0.56, 0.26),
            patch_rust: srgb(0.78, 0.30, 0.18),
            patch_blue: srgb(0.26, 0.42, 0.72),
            stitch: srgb(0.96, 0.88, 0.64),
            staff: srgb(0.50, 0.35, 0.20),
            staff_dark: srgb(0.34, 0.23, 0.12),
            leather: srgb(0.40, 0.22, 0.12),
            tin: srgb(0.70, 0.72, 0.74),
            ribbon: srgb(0.90, 0.16, 0.20),
        }
    }

    /// Shaggy fur: a speckle of darker and lighter tufts.
    fn at(&self, p: IVec3) -> Vec3 {
        match hash(p) % 9 {
            0 | 1 => self.dark,
            2 => self.hi,
            _ => self.fur,
        }
    }
}

fn hash(p: IVec3) -> u32 {
    let mut h = (p.x as u32).wrapping_mul(0x8da6_b343) ^ (p.y as u32).wrapping_mul(0xd816_3841) ^ (p.z as u32).wrapping_mul(0xcb1a_b31f);
    h ^= h >> 13;
    h = h.wrapping_mul(0x85eb_ca6b);
    h ^ (h >> 16)
}

/// The frontmost (lowest z) voxel at (x, y), if any.
fn front_z(b: &MiniVoxelBuilder, x: i32, y: i32) -> Option<i32> {
    (-20..=20).find(|z| b.voxels.contains_key(&IVec3::new(x, y, *z)))
}

/// The backmost (highest z) voxel at (x, y), if any.
fn back_z(b: &MiniVoxelBuilder, x: i32, y: i32) -> Option<i32> {
    (-20..=20).rev().find(|z| b.voxels.contains_key(&IVec3::new(x, y, *z)))
}

/// Legs, feet and the round furry body, with the beard spilling down the front.
fn body_mesh(f: &Fur) -> Mesh {
    let mut b = MiniVoxelBuilder::new(CV);
    // big bear feet with pale claws
    for side in [-1, 1] {
        let (x0, x1) = if side < 0 { (-6, -1) } else { (1, 6) };
        for y in 0..=2 {
            for z in -5..=2 {
                for x in x0..=x1 {
                    let p = IVec3::new(x, y, z);
                    b.set(p, if y == 0 { f.dark } else { f.at(p) });
                }
            }
        }
        for x in [x0, (x0 + x1) / 2, x1] {
            b.set(IVec3::new(x, 0, -6), f.claw);
        }
        // stubby legs
        let (x0, x1) = if side < 0 { (-5, -1) } else { (1, 5) };
        for y in 3..=16 {
            for z in -3..=2 {
                for x in x0..=x1 {
                    let p = IVec3::new(x, y, z);
                    b.set(p, f.at(p));
                }
            }
        }
    }
    // a round body, broadest at the belly
    for y in 15..=33 {
        let t = (y - 15) as f32 / 18.0;
        let bulge = (t * PI).sin();
        let rx = 6.2 + 2.4 * bulge - if y > 30 { (y - 30) as f32 * 0.6 } else { 0.0 };
        let rz = 4.2 + 2.0 * bulge;
        for z in -8..=8 {
            for x in -9..=9 {
                let (dx, dz) = (x as f32 / rx, (z as f32 + 0.3) / rz);
                if dx * dx + dz * dz <= 1.0 {
                    let p = IVec3::new(x, y, z);
                    b.set(p, f.at(p));
                }
            }
        }
    }
    // a pale belly on the front
    for y in 16..=31 {
        for x in -6..=6 {
            let (dx, dy) = (x as f32 / 4.8, (y as f32 - 22.5) / 6.5);
            if dx * dx + dy * dy <= 1.0
                && let Some(z) = front_z(&b, x, y)
            {
                let c = if hash(IVec3::new(x, y, 7)) % 5 == 0 { f.muzzle } else { f.belly };
                b.set(IVec3::new(x, y, z), c);
            }
        }
    }
    // sewn-on patches: moss green on his left side, rust on the back, blue on a knee
    let patch = |b: &mut MiniVoxelBuilder, cells: Vec<IVec3>, col: Vec3, stitch: Vec3| {
        let lo = cells.iter().fold(IVec3::MAX, |a, c| a.min(*c));
        let hi = cells.iter().fold(IVec3::MIN, |a, c| a.max(*c));
        for c in cells {
            let edge = c.y == lo.y || c.y == hi.y || (c.x == lo.x || c.x == hi.x) && lo.x != hi.x || (c.z == lo.z || c.z == hi.z) && lo.z != hi.z;
            b.set(c, if edge && (c.x + c.y + c.z) % 2 == 0 { stitch } else { col });
        }
    };
    let mut side = vec![];
    for y in 23..=28 {
        for z in -2..=2 {
            if let Some(x) = (-9..=9).find(|x| b.voxels.contains_key(&IVec3::new(*x, y, z))) {
                side.push(IVec3::new(x, y, z));
            }
        }
    }
    patch(&mut b, side, f.patch_moss, f.stitch);
    let mut back = vec![];
    for y in 18..=23 {
        for x in 1..=5 {
            if let Some(z) = back_z(&b, x, y) {
                back.push(IVec3::new(x, y, z));
            }
        }
    }
    patch(&mut b, back, f.patch_rust, f.stitch);
    let knee: Vec<IVec3> = (7..=10).flat_map(|y| (2..=5).map(move |x| IVec3::new(x, y, -3))).collect();
    patch(&mut b, knee, f.patch_blue, f.stitch);
    // a rope belt, with a leather pouch and a tin cup hanging off it
    for y in 19..=20 {
        for x in -9..=9 {
            for z in -8..=8 {
                let p = IVec3::new(x, y, z);
                if b.voxels.contains_key(&p) && [IVec3::X, IVec3::NEG_X, IVec3::Z, IVec3::NEG_Z].iter().any(|d| !b.voxels.contains_key(&(p + *d))) {
                    b.set(p, if (x + z + y) % 3 == 0 { f.claw } else { f.rope });
                }
            }
        }
    }
    b.fill_box(IVec3::new(5, 15, -6), IVec3::new(7, 18, -4), f.leather);
    b.set(IVec3::new(6, 17, -7), f.rope);
    b.fill_box(IVec3::new(-9, 15, -1), IVec3::new(-8, 18, 1), f.tin);
    b.set(IVec3::new(-9, 18, 0), f.nose);
    // the beard, spilling out of the bear's jaws and down his chest
    for y in 21..=33 {
        let w = 1 + (y - 21) * 4 / 12;
        for x in -w..=w {
            if let Some(z) = front_z(&b, x, y) {
                let p = IVec3::new(x, y, z - 1);
                b.set(p, if (x + y) % 3 == 0 { f.beard_shade } else { f.beard });
            }
        }
    }
    b.set(IVec3::new(0, 20, -8), f.beard);
    b.build()
}

/// The bear head hood, with the hermit's face peering out of its open mouth.
fn head_mesh(f: &Fur) -> Mesh {
    let mut b = MiniVoxelBuilder::new(CV);
    // the hood
    for y in 0..=14 {
        for z in -7..=7 {
            for x in -7..=7 {
                let (dx, dy, dz) = (x as f32 / 6.9, (y as f32 - 7.0) / 7.4, (z as f32 + 0.2) / 6.4);
                if dx * dx + dy * dy + dz * dz <= 1.0 {
                    let p = IVec3::new(x, y, z);
                    b.set(p, f.at(p));
                }
            }
        }
    }
    // the open mouth: carve it out, and put his face at the back of it
    for y in 1..=8 {
        for x in -4..=4 {
            for z in -8..=-3 {
                b.voxels.remove(&IVec3::new(x, y, z));
            }
            // a ring of dark lining round the opening
            b.set(IVec3::new(x, y, -2), f.dark);
        }
    }
    for y in 1..=8 {
        for x in -3..=3 {
            b.set(IVec3::new(x, y, -3), f.skin);
        }
    }
    // his weathered face: beady eyes, bushy white brows, a big nose, rosy cheeks
    for x in [-2, 2] {
        b.set(IVec3::new(x, 6, -3), f.eye);
        b.set(IVec3::new(x - 1, 7, -4), f.beard);
        b.set(IVec3::new(x, 7, -4), f.beard);
        b.set(IVec3::new(x + 1, 7, -4), f.beard);
        b.set(IVec3::new(x + x.signum(), 4, -3), f.cheek);
    }
    b.set(IVec3::new(0, 5, -4), f.skin);
    b.set(IVec3::new(0, 4, -4), f.cheek);
    b.set(IVec3::new(0, 5, -5), f.cheek);
    // moustache and beard, filling the bottom of the mouth and spilling over the jaw
    for x in -3..=3 {
        b.set(IVec3::new(x, 3, -4), if x == 0 { f.beard_shade } else { f.beard });
        for y in 0..=2 {
            for z in -6..=-3 {
                if (x.abs() <= 2 || z > -5) && (x + y + z) % 4 != 0 {
                    b.set(IVec3::new(x, y, z), if (x + y) % 3 == 0 { f.beard_shade } else { f.beard });
                }
            }
        }
    }
    // the bear's snout and upper jaw, jutting out over his face
    for y in 9..=11 {
        for z in -10..=-4 {
            for x in -4..=4_i32 {
                if (x.abs() == 4 && (y == 11 || z == -10)) || (z == -10 && y == 11 && x.abs() >= 3) {
                    continue;
                }
                let p = IVec3::new(x, y, z);
                b.set(p, if y == 11 && z > -8 { f.at(p) } else { f.muzzle });
            }
        }
    }
    b.fill_box(IVec3::new(-1, 10, -11), IVec3::new(1, 11, -11), f.nose);
    b.set(IVec3::new(-1, 11, -10), f.nose);
    b.set(IVec3::new(1, 11, -10), f.nose);
    // teeth along the upper jaw, with two fangs
    for x in [-3, -1, 1, 3] {
        b.set(IVec3::new(x, 8, -10), f.tooth);
    }
    b.set(IVec3::new(-3, 7, -10), f.tooth);
    b.set(IVec3::new(3, 7, -10), f.tooth);
    // the lower jaw, hanging open below his beard
    for z in -9..=-4 {
        for x in -4..=4_i32 {
            if x.abs() == 4 && z == -9 {
                continue;
            }
            b.set(IVec3::new(x, 0, z), f.muzzle);
        }
    }
    b.set(IVec3::new(-3, 1, -9), f.tooth);
    b.set(IVec3::new(3, 1, -9), f.tooth);
    // the bear's own button eyes, above the snout
    for x in [-3, 3] {
        let z = front_z(&b, x, 12).unwrap_or(-5);
        b.set(IVec3::new(x, 12, z), f.eye);
        b.set(IVec3::new(x, 13, z), f.eye);
        b.set(IVec3::new(x + x.signum(), 13, z), f.tooth);
    }
    // round ears with pale insides
    for x in [-5.5_f32, 5.5] {
        let c = Vec3::new(x, 13.8, 0.4);
        b.fill_sphere(c, 2.4, f.fur);
        for y in 12..=16 {
            for xx in (x as i32 - 2)..=(x as i32 + 2) {
                if let Some(z) = (-6..=4).find(|z| {
                    let p = IVec3::new(xx, y, *z);
                    b.voxels.contains_key(&p) && p.as_vec3().distance(c) <= 2.4
                }) && (y as f32 - c.y).abs() <= 1.0
                    && (xx as f32 - c.x).abs() <= 1.0
                {
                    b.set(IVec3::new(xx, y, z), f.belly);
                }
            }
        }
    }
    b.build()
}

/// A furry arm hanging from the shoulder, ending in a clawed paw.
fn arm_mesh(f: &Fur, staff: bool) -> Mesh {
    let mut b = MiniVoxelBuilder::new(CV);
    for y in -13..=0 {
        for z in -2..=2_i32 {
            for x in -2..=2_i32 {
                if x.abs() == 2 && z.abs() == 2 {
                    continue;
                }
                let p = IVec3::new(x, y, z);
                b.set(p, f.at(p));
            }
        }
    }
    for y in -16..=-14 {
        for z in -3..=2 {
            for x in -2..=2 {
                b.set(IVec3::new(x, y, z), f.dark);
            }
        }
    }
    for x in [-2, 0, 2] {
        b.set(IVec3::new(x, -16, -4), f.claw);
    }
    if staff {
        // a gnarled walking staff gripped in the paw, from the ground to over his head
        for y in -31..=14 {
            let wob = ((y as f32) * 0.35).sin().round() as i32;
            for dx in 0..=1 {
                for dz in 0..=1 {
                    let p = IVec3::new(wob + dx - 1, y, -5 + dz);
                    b.set(p, if hash(p) % 4 == 0 || y % 9 == 0 { f.staff_dark } else { f.staff });
                }
            }
        }
        // a hooked top
        for (i, (x, y)) in [(0, 15), (1, 16), (2, 16), (3, 15), (3, 14), (3, 13)].iter().enumerate() {
            for dz in 0..=1 {
                b.set(IVec3::new(*x - 1, *y, -5 + dz), if i % 2 == 0 { f.staff } else { f.staff_dark });
            }
        }
        // a red rag tied below the hook, with a dangling end
        for y in 9..=11 {
            for x in -2..=1 {
                b.set(IVec3::new(x, y, -6), f.ribbon);
                b.set(IVec3::new(x, y, -3), f.ribbon);
            }
        }
        b.fill_box(IVec3::new(2, 6, -6), IVec3::new(2, 10, -6), f.ribbon);
        // fingers wrapped round it
        b.fill_box(IVec3::new(-2, -15, -6), IVec3::new(1, -14, -6), f.dark);
    }
    b.build()
}

// ---------------------------------------------------------------------------
// The camp
// ---------------------------------------------------------------------------

struct Wood {
    plank: Vec3,
    plank_dark: Vec3,
    frame: Vec3,
    canvas: Vec3,
    canvas_shade: Vec3,
    patch: Vec3,
    patch2: Vec3,
    honey: Vec3,
    honey_hi: Vec3,
    cloth: Vec3,
    string: Vec3,
    iron: Vec3,
}

impl Wood {
    fn new() -> Self {
        Wood {
            plank: srgb(0.66, 0.48, 0.28),
            plank_dark: srgb(0.50, 0.34, 0.18),
            frame: srgb(0.38, 0.25, 0.13),
            canvas: srgb(0.84, 0.76, 0.56),
            canvas_shade: srgb(0.74, 0.65, 0.46),
            patch: srgb(0.30, 0.54, 0.62),
            patch2: srgb(0.80, 0.42, 0.20),
            honey: srgb(0.96, 0.62, 0.10),
            honey_hi: srgb(1.0, 0.80, 0.30),
            cloth: srgb(0.86, 0.22, 0.24),
            string: srgb(0.90, 0.84, 0.66),
            iron: srgb(0.18, 0.17, 0.16),
        }
    }
}

/// The crate he sells from: slatted planks in a dark frame. Origin at its foot, middle.
fn crate_mesh(w: &Wood) -> Mesh {
    let mut b = MiniVoxelBuilder::new(PV);
    let (hx, hz, h) = ((CRATE_HALF.x / PV) as i32, (CRATE_HALF.y / PV) as i32, 13);
    for y in 0..=h {
        for z in -hz..hz {
            for x in -hx..hx {
                let shell = x == -hx || x == hx - 1 || z == -hz || z == hz - 1 || y == h;
                if !shell {
                    continue;
                }
                let corner = (x == -hx || x == hx - 1) as i32 + (z == -hz || z == hz - 1) as i32 + (y == 0 || y == h) as i32 >= 2;
                let gap = y % 4 == 3 && y != h && !corner;
                if gap {
                    continue;
                }
                let p = IVec3::new(x, y, z);
                b.set(p, if corner { w.frame } else if hash(p) % 3 == 0 { w.plank_dark } else { w.plank });
            }
        }
    }
    b.build()
}

/// A little pot of honey with a cloth lid tied on.
fn honey_mesh(w: &Wood) -> Mesh {
    let mut b = MiniVoxelBuilder::new(0.02);
    for y in 0..=6 {
        let r = if y == 0 || y == 6 { 2.6 } else { 3.4 };
        for z in -4..=4 {
            for x in -4..=4 {
                if ((x * x + z * z) as f32) <= r * r {
                    b.set(IVec3::new(x, y, z), if (x + y) % 3 == 0 { w.honey_hi } else { w.honey });
                }
            }
        }
    }
    for z in -3..=3 {
        for x in -3..=3 {
            if x * x + z * z <= 10 {
                b.set(IVec3::new(x, 7, z), w.cloth);
                b.set(IVec3::new(x, 8, z), w.cloth);
            }
        }
    }
    for (x, z) in [(-3, -2), (3, 2), (-2, 3), (2, -3)] {
        b.set(IVec3::new(x, 6, z), w.cloth);
    }
    for a in 0..16 {
        let t = a as f32 / 16.0 * std::f32::consts::TAU;
        b.set(IVec3::new((t.cos() * 3.0).round() as i32, 7, (t.sin() * 3.0).round() as i32), w.string);
    }
    b.build()
}

/// A lean-to behind him: two forked poles, a ridge pole and a patched canvas sloping to the ground.
fn lean_to_mesh(w: &Wood) -> Mesh {
    let mut b = MiniVoxelBuilder::new(PV);
    let half = 22; // 2.2 m wide
    let top = 30; // 1.5 m high at the front
    let depth = 26; // slopes back 1.3 m
    for x in [-half, half] {
        for y in 0..=top + 2 {
            b.set(IVec3::new(x, y, 0), w.frame);
        }
        b.set(IVec3::new(x - 1, top + 2, 0), w.frame);
        b.set(IVec3::new(x + 1, top + 3, 0), w.frame);
    }
    for x in -half - 2..=half + 2 {
        b.set(IVec3::new(x, top + 1, 0), w.plank_dark);
    }
    for z in 1..=depth {
        let y = top - z * top / depth;
        for x in -half..=half {
            let p = IVec3::new(x, y, z);
            let in_patch = (x - 8).abs() <= 4 && (z - 9).abs() <= 3;
            let in_patch2 = (x + 12).abs() <= 3 && (z - 17).abs() <= 4;
            let c = if in_patch {
                if (x - 8).abs() == 4 || (z - 9).abs() == 3 { w.string } else { w.patch }
            } else if in_patch2 {
                if (x + 12).abs() == 3 || (z - 17).abs() == 4 { w.string } else { w.patch2 }
            } else if hash(p) % 5 == 0 {
                w.canvas_shade
            } else {
                w.canvas
            };
            b.set(p, c);
            // fill down a step so the slope has no holes
            let y2 = top - (z + 1) * top / depth;
            for yy in y2.max(0)..y {
                b.set(IVec3::new(x, yy, z), c);
            }
        }
    }
    // a bedroll and a little pot inside
    for z in 8..=20 {
        for x in -14..=-4 {
            b.set(IVec3::new(x, 0, z), if (z / 2) % 2 == 0 { w.cloth } else { w.patch2 });
            b.set(IVec3::new(x, 1, z), if (z / 2) % 2 == 0 { w.cloth } else { w.patch2 });
        }
    }
    b.fill_box(IVec3::new(6, 0, 6), IVec3::new(9, 3, 9), w.iron);
    b.build()
}

/// A crooked pole with a lantern hanging off a peg.
fn lantern_pole_mesh(w: &Wood) -> Mesh {
    let mut b = MiniVoxelBuilder::new(0.03);
    for y in 0..=60 {
        let wob = ((y as f32) * 0.13).sin().round() as i32;
        b.fill_box(IVec3::new(wob, y, 0), IVec3::new(wob + 1, y, 1), if y % 11 == 0 { w.frame } else { w.plank_dark });
    }
    for x in 1..=8 {
        b.set(IVec3::new(x, 58, 0), w.frame);
    }
    b.fill_box(IVec3::new(7, 53, 0), IVec3::new(7, 57, 0), w.iron);
    b.build()
}

fn lantern_frame_mesh(w: &Wood) -> Mesh {
    let mut b = MiniVoxelBuilder::new(0.03);
    for y in 0..=6 {
        for (x, z) in [(-2, -2), (2, -2), (-2, 2), (2, 2)] {
            b.set(IVec3::new(x, y, z), w.iron);
        }
    }
    for z in -2..=2 {
        for x in -2..=2 {
            b.set(IVec3::new(x, 0, z), w.iron);
            b.set(IVec3::new(x, 6, z), w.iron);
        }
    }
    b.fill_box(IVec3::new(-1, 7, -1), IVec3::new(1, 7, 1), w.iron);
    b.build()
}

fn lantern_glow_mesh() -> Mesh {
    let mut b = MiniVoxelBuilder::new(0.03);
    b.fill_box(IVec3::new(-1, 1, -1), IVec3::new(1, 5, 1), Vec3::ONE);
    b.build()
}

// ---------------------------------------------------------------------------
// Spawning and animating him
// ---------------------------------------------------------------------------

#[derive(Component)]
pub struct Hermit {
    yaw: f32,
}

#[derive(Component)]
struct HermitBody;

#[derive(Component)]
struct HermitHead;

#[derive(Component)]
struct HermitArm {
    side: f32,
}

/// Something standing on the ground at a fixed spot; its height follows the ground.
#[derive(Component)]
struct OnGround(Vec2);

/// The crate's top, where his wares are laid out.
#[derive(Component)]
struct CrateTop;

fn ground_at(p: Vec2, voxels: Option<&VoxelWorld>) -> f32 {
    let h = terrain::height(p);
    voxels.map_or(h, |v| v.floor_at(p, h + 0.6))
}

fn spawn_hermit(mut commands: Commands, mut meshes: ResMut<Assets<Mesh>>, mut materials: ResMut<Assets<StandardMaterial>>) {
    let f = Fur::new();
    let w = Wood::new();
    let mat = materials.add(StandardMaterial { base_color: Color::WHITE, perceptual_roughness: 0.92, reflectance: 0.12, ..default() });

    let at = |p: Vec2| Vec3::new(p.x, terrain::height(p), p.y);
    let root = commands
        .spawn((Hermit { yaw: REST_YAW }, OnGround(HERMIT_AT), Transform::from_translation(at(HERMIT_AT)).with_rotation(Quat::from_rotation_y(REST_YAW)), Visibility::Inherited))
        .id();
    let body = commands.spawn((HermitBody, Mesh3d(meshes.add(body_mesh(&f))), MeshMaterial3d(mat.clone()), Transform::default())).id();
    let head = commands
        .spawn((HermitHead, Mesh3d(meshes.add(head_mesh(&f))), MeshMaterial3d(mat.clone()), Transform::from_xyz(0.0, NECK_Y, 0.0)))
        .id();
    let left = commands
        .spawn((HermitArm { side: -1.0 }, Mesh3d(meshes.add(arm_mesh(&f, false))), MeshMaterial3d(mat.clone()), Transform::from_xyz(-SHOULDER_X, SHOULDER_Y, 0.0)))
        .id();
    let right = commands
        .spawn((HermitArm { side: 1.0 }, Mesh3d(meshes.add(arm_mesh(&f, true))), MeshMaterial3d(mat.clone()), Transform::from_xyz(SHOULDER_X, SHOULDER_Y, 0.0)))
        .id();
    commands.entity(body).add_children(&[head, left, right]);
    commands.entity(root).add_child(body);

    // the camp
    let crate_top = 14.0 * PV;
    commands
        .spawn((OnGround(CRATE_AT), Mesh3d(meshes.add(crate_mesh(&w))), MeshMaterial3d(mat.clone()), Transform::from_translation(at(CRATE_AT)).with_rotation(Quat::from_rotation_y(-0.12))))
        .with_children(|c| {
            c.spawn((CrateTop, Transform::from_xyz(0.0, crate_top, 0.0), Visibility::Inherited));
            c.spawn((Mesh3d(meshes.add(honey_mesh(&w))), MeshMaterial3d(mat.clone()), Transform::from_xyz(0.36, crate_top, 0.12)));
        });
    let tent_at = HERMIT_AT + Vec2::new(0.4, -0.9);
    commands.spawn((OnGround(tent_at), Mesh3d(meshes.add(lean_to_mesh(&w))), MeshMaterial3d(mat.clone()), Transform::from_translation(at(tent_at)).with_rotation(Quat::from_rotation_y(PI + 0.2))));
    let pole_at = CRATE_AT + Vec2::new(-0.85, 0.1);
    let glow = materials.add(StandardMaterial {
        base_color: Color::srgb(1.0, 0.85, 0.5),
        emissive: LinearRgba::rgb(9.0, 5.2, 1.6),
        unlit: true,
        ..default()
    });
    commands
        .spawn((OnGround(pole_at), Mesh3d(meshes.add(lantern_pole_mesh(&w))), MeshMaterial3d(mat.clone()), Transform::from_translation(at(pole_at)).with_rotation(Quat::from_rotation_y(0.9))))
        .with_children(|p| {
            let hang = Vec3::new(7.0 * 0.03, 45.0 * 0.03, 0.015);
            p.spawn((Mesh3d(meshes.add(lantern_frame_mesh(&w))), MeshMaterial3d(mat.clone()), Transform::from_translation(hang)));
            p.spawn((Mesh3d(meshes.add(lantern_glow_mesh())), MeshMaterial3d(glow), Transform::from_translation(hang)));
            p.spawn((
                PointLight { color: Color::srgb(1.0, 0.72, 0.4), intensity: 9000.0, range: 5.0, shadow_maps_enabled: false, ..default() },
                Transform::from_translation(hang + Vec3::Y * 0.09),
            ));
        });
}

/// Lay his wares out on the crate once the item meshes exist.
fn lay_out_wares(mut commands: Commands, looks: Option<Res<ItemLooks>>, top: Query<Entity, With<CrateTop>>, mut done: Local<bool>) {
    if *done {
        return;
    }
    let (Some(looks), Ok(top)) = (looks, top.single()) else { return };
    *done = true;
    let lay = [
        (Item::Shovel, Vec3::new(-0.30, 0.0, -0.18), 1.45),
        (Item::Pickaxe, Vec3::new(-0.36, 0.0, 0.12), -0.2),
        (Item::Seeds(Crop::Lavender), Vec3::new(0.10, 0.0, -0.12), 0.4),
        (Item::Seeds(Crop::Pumpkin), Vec3::new(0.22, 0.0, -0.16), -0.6),
        (Item::Seeds(Crop::Bluebell), Vec3::new(0.14, 0.0, 0.08), 1.1),
    ];
    commands.entity(top).with_children(|c| {
        for (item, p, yaw) in lay {
            let (pose, ..) = rest_pose(item, yaw);
            c.spawn((Mesh3d(looks.mesh(item)), MeshMaterial3d(looks.material.clone()), Transform::from_translation(p) * pose));
        }
    });
}

fn settle_on_ground(voxels: Option<Res<VoxelWorld>>, mut q: Query<(&OnGround, &mut Transform)>) {
    for (g, mut t) in &mut q {
        let y = ground_at(g.0, voxels.as_deref());
        if (t.translation.y - y).abs() > 1e-4 {
            t.translation.y = y;
        }
    }
}

/// He turns to face you when you come near, breathes, looks about, and waves hello.
#[allow(clippy::type_complexity)]
fn animate_hermit(
    time: Res<Time>,
    mut shop: ResMut<ShopState>,
    mut parts: ParamSet<(
        Query<&Transform, With<Player>>,
        Single<(&mut Hermit, &mut Transform)>,
        Single<&mut Transform, With<HermitBody>>,
        Single<&mut Transform, With<HermitHead>>,
        Query<(&HermitArm, &mut Transform)>,
    )>,
    mut was_near: Local<bool>,
) {
    let dt = time.delta_secs().min(0.05);
    let t = time.elapsed_secs();
    let you = parts.p0().iter().next().map(|p| p.translation);
    let mut hermit = parts.p1();
    let (ref mut h, ref mut root) = *hermit;
    let me = root.translation;
    let near = you.is_some_and(|p| p.xz().distance(me.xz()) < 7.0);
    if near && !*was_near {
        shop.wave = 0.0;
    }
    *was_near = near;
    shop.wave += dt;
    shop.message_t += dt;

    let want = match you {
        Some(p) if near => {
            let d = p.xz() - me.xz();
            (-d.x).atan2(-d.y)
        }
        _ => REST_YAW,
    };
    let mut diff = (want - h.yaw).rem_euclid(std::f32::consts::TAU);
    if diff > PI {
        diff -= std::f32::consts::TAU;
    }
    h.yaw += diff * (1.0 - (-2.5 * dt).exp());
    root.rotation = Quat::from_rotation_y(h.yaw);

    // a slow breath, and a little hunch
    let breath = (t * 1.6).sin();
    parts.p2().translation.y = breath * 0.006;
    parts.p2().rotation = Quat::from_rotation_x(-0.06);
    // look up at you, or about the place
    let look_up = match you {
        Some(p) if near => ((p.y - (me.y + 1.5)) / p.xz().distance(me.xz()).max(0.5)).atan().clamp(-0.4, 0.5),
        _ => 0.0,
    };
    let idle = if near { 0.0 } else { (t * 0.37).sin() * 0.5 };
    parts.p3().rotation = Quat::from_rotation_y(idle) * Quat::from_rotation_x(look_up + 0.04 * (t * 0.9).sin());
    // a wave with the free paw, now and then while trading
    if shop.open && shop.wave > 9.0 {
        shop.wave = 0.0;
    }
    let w = shop.wave;
    for (arm, mut tr) in &mut parts.p4() {
        if arm.side < 0.0 && w < 1.8 {
            let up = (w / 0.3).min(1.0) * (1.0 - ((w - 1.4) / 0.4).clamp(0.0, 1.0));
            tr.rotation = Quat::from_rotation_z(-2.5 * up - 0.15) * Quat::from_rotation_x((w * 11.0).sin() * 0.35 * up);
        } else if arm.side < 0.0 {
            tr.rotation = Quat::from_rotation_z(-0.15) * Quat::from_rotation_x(breath * 0.04);
        } else {
            tr.rotation = Quat::from_rotation_z(0.12) * Quat::from_rotation_x(-0.25);
        }
    }
}

/// Don't let the player walk through him or his crate.
pub fn keep_clear(mut player: Query<&mut Transform, With<Player>>) {
    let Ok(mut p) = player.single_mut() else { return };
    let mut xz = p.translation.xz();
    let d = xz - HERMIT_AT;
    let min = 0.62;
    if d.length() < min {
        xz = HERMIT_AT + d.normalize_or(Vec2::Y) * min;
    }
    let half = CRATE_HALF + Vec2::splat(0.3);
    let local = xz - CRATE_AT;
    if local.x.abs() < half.x && local.y.abs() < half.y {
        let push_x = half.x - local.x.abs();
        let push_z = half.y - local.y.abs();
        if push_x < push_z {
            xz.x = CRATE_AT.x + local.x.signum() * half.x;
        } else {
            xz.y = CRATE_AT.y + local.y.signum() * half.y;
        }
    }
    if xz != p.translation.xz() {
        p.translation.x = xz.x;
        p.translation.z = xz.y;
    }
}

// ---------------------------------------------------------------------------
// The trading panel
// ---------------------------------------------------------------------------

const PANEL_BG: Color = Color::srgba(0.09, 0.065, 0.045, 0.94);
const PANEL_BORDER: Color = Color::srgba(0.55, 0.38, 0.22, 0.95);
const ROW_BG: Color = Color::srgba(0.05, 0.04, 0.03, 0.55);
const BTN_BG: Color = Color::srgba(0.30, 0.20, 0.11, 0.95);
const BTN_HOVER_BG: Color = Color::srgba(0.48, 0.32, 0.16, 1.0);
const BTN_DIM_BG: Color = Color::srgba(0.16, 0.13, 0.10, 0.7);
const TEXT_CREAM: Color = Color::srgb(0.98, 0.95, 0.88);
const TEXT_MUTED: Color = Color::srgba(0.88, 0.83, 0.74, 0.72);
const TEXT_GOLD: Color = Color::srgb(0.98, 0.85, 0.52);
const TEXT_DIM: Color = Color::srgba(0.70, 0.66, 0.60, 0.45);
const COIN: Color = Color::srgb(1.0, 0.80, 0.22);

#[derive(Component)]
pub struct ShopBackdrop;

#[derive(Component)]
struct ShopPanel;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Deal {
    Buy(usize),
}

#[derive(Component)]
struct DealButton(Deal);

#[derive(Component)]
struct DealLabel(Deal);

#[derive(Component)]
struct DealNote(Deal);

#[derive(Component)]
struct CoinText;

#[derive(Component)]
struct GreetingText;

#[derive(Component)]
struct MessageText;

fn text(s: &str, size: f32, colour: Color) -> impl Bundle {
    (Text::new(s), TextFont { font_size: FontSize::Px(size), ..default() }, TextColor(colour), TextShadow::default())
}

fn coin_dot(p: &mut ChildSpawnerCommands, size: f32) {
    p.spawn((
        Node { width: px(size), height: px(size), border: UiRect::all(px(1.5)), border_radius: BorderRadius::all(percent(50)), ..default() },
        BackgroundColor(COIN),
        BorderColor::all(Color::srgb(0.70, 0.46, 0.08)),
    ));
}

fn deal_row(p: &mut ChildSpawnerCommands, images: &mut Assets<Image>, deal: Deal, item: Item, name: &str, price: u32, button: &str) {
    p.spawn((
        Node { flex_direction: FlexDirection::Row, align_items: AlignItems::Center, column_gap: px(8), padding: UiRect::axes(px(6), px(3)), width: px(318), ..default() },
        BackgroundColor(ROW_BG),
    ))
    .with_children(|r| {
        r.spawn((ImageNode::new(images.add(icon_image(item))), Node { width: px(28), height: px(28), ..default() }));
        r.spawn(Node { flex_direction: FlexDirection::Column, flex_grow: 1.0, ..default() }).with_children(|c| {
            c.spawn((DealLabel(deal), text(name, 14.0, TEXT_CREAM)));
            c.spawn((DealNote(deal), text("", 11.5, TEXT_MUTED)));
        });
        r.spawn(Node { flex_direction: FlexDirection::Row, align_items: AlignItems::Center, column_gap: px(4), width: px(42), ..default() }).with_children(|c| {
            c.spawn(text(&price.to_string(), 14.0, TEXT_GOLD));
            coin_dot(c, 10.0);
        });
        r.spawn((DealButton(deal), Node { padding: UiRect::axes(px(10), px(3)), border: UiRect::all(px(1.5)), width: px(52), justify_content: JustifyContent::Center, ..default() }, BackgroundColor(BTN_BG), BorderColor::all(PANEL_BORDER)))
            .with_children(|b| {
                b.spawn(text(button, 13.0, TEXT_CREAM));
            });
    });
}

fn setup_shop_ui(mut commands: Commands, mut images: ResMut<Assets<Image>>) {
    commands
        .spawn((
            ShopBackdrop,
            GlobalZIndex(25),
            Visibility::Hidden,
            Node { position_type: PositionType::Absolute, width: percent(100), height: percent(100), justify_content: JustifyContent::Center, align_items: AlignItems::Center, ..default() },
            BackgroundColor(Color::srgba(0.03, 0.02, 0.01, 0.42)),
        ))
        .with_children(|bg| {
            bg.spawn((
                ShopPanel,
                Node { flex_direction: FlexDirection::Column, padding: UiRect::all(px(16)), row_gap: px(10), border: UiRect::all(px(2)), ..default() },
                BackgroundColor(PANEL_BG),
                BorderColor::all(PANEL_BORDER),
            ))
            .with_children(|panel| {
                panel
                    .spawn(Node { flex_direction: FlexDirection::Row, justify_content: JustifyContent::SpaceBetween, align_items: AlignItems::Center, width: percent(100), ..default() })
                    .with_children(|hdr| {
                        hdr.spawn(Node { flex_direction: FlexDirection::Column, row_gap: px(2), ..default() }).with_children(|l| {
                            l.spawn(text("Bramble's Pack", 22.0, TEXT_GOLD));
                            l.spawn((GreetingText, text("", 13.0, TEXT_MUTED)));
                        });
                        hdr.spawn((
                            Node { flex_direction: FlexDirection::Row, align_items: AlignItems::Center, column_gap: px(6), padding: UiRect::axes(px(10), px(5)), border: UiRect::all(px(1.5)), ..default() },
                            BackgroundColor(ROW_BG),
                            BorderColor::all(PANEL_BORDER),
                        ))
                        .with_children(|c| {
                            coin_dot(c, 14.0);
                            c.spawn((CoinText, text("0", 18.0, TEXT_CREAM)));
                        });
                    });
                // tools on the left, seeds on the right
                panel.spawn(Node { flex_direction: FlexDirection::Row, column_gap: px(14), ..default() }).with_children(|cols| {
                    for (title, range) in [("Tools", 0..4), ("Seeds", 4..WARES.len())] {
                        cols.spawn(Node { flex_direction: FlexDirection::Column, row_gap: px(3), ..default() }).with_children(|c| {
                            c.spawn((text(title, 14.0, TEXT_GOLD), Node { margin: UiRect::bottom(px(2)), ..default() }));
                            for i in range {
                                let w = WARES[i];
                                let name = if w.count > 1 { format!("{} x{}", w.item.name(), w.count) } else { w.item.name().to_string() };
                                deal_row(c, &mut images, Deal::Buy(i), w.item, &name, w.price, "Buy");
                            }
                        });
                    }
                });
                panel
                    .spawn(Node { flex_direction: FlexDirection::Row, justify_content: JustifyContent::SpaceBetween, width: percent(100), height: px(20), ..default() })
                    .with_children(|f| {
                        f.spawn((MessageText, text("", 14.0, TEXT_CREAM)));
                        f.spawn(text("Esc to leave", 12.5, TEXT_MUTED));
                    });
            });
        });
}

fn under(node: &ComputedNode, at: &UiGlobalTransform, cursor: Option<Vec2>) -> bool {
    cursor.is_some_and(|c| node.contains_point(*at, c))
}

/// Is the ray from `o` along `d` on Bramble (or his crate) within `reach`?
fn ray_on_hermit(o: Vec3, d: Vec3, me: Vec3, reach: f32) -> bool {
    // a capsule round him
    let a = me + Vec3::Y * 0.3;
    let b = me + Vec3::Y * 1.75;
    for i in 0..=16 {
        let p = a.lerp(b, i as f32 / 16.0);
        let t = (p - o).dot(d);
        if t > 0.0 && t < reach && (o + d * t).distance(p) < 0.48 {
            return true;
        }
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn open_or_close(shop: &mut ShopState, open: bool, cursor: &mut CursorOptions, backdrop: &mut Visibility, crosshair: &mut Query<&mut Visibility, (With<Crosshair>, Without<ShopBackdrop>)>, greet: usize) {
    shop.open = open;
    *backdrop = if open { Visibility::Inherited } else { Visibility::Hidden };
    for mut c in crosshair.iter_mut() {
        *c = if open { Visibility::Hidden } else { Visibility::Inherited };
    }
    if open {
        cursor.grab_mode = CursorGrabMode::None;
        cursor.visible = true;
        shop.greeting = greet % GREETINGS.len();
        shop.wave = 0.0;
        shop.message.clear();
    } else {
        cursor.grab_mode = CursorGrabMode::Locked;
        cursor.visible = false;
    }
}

/// Look at him and click to trade; Esc or walking off to stop.
#[allow(clippy::too_many_arguments)]
pub fn interact_hermit(
    keys: Res<ButtonInput<KeyCode>>,
    mouse: Res<ButtonInput<MouseButton>>,
    editing: Res<Editing>,
    inv_open: Res<crate::inventory_ui::InventoryOpen>,
    menu_open: Res<crate::menu::MenuOpen>,
    purse: Res<Purse>,
    mut shop: ResMut<ShopState>,
    mut cursor: Single<&mut CursorOptions>,
    mut backdrop: Single<&mut Visibility, With<ShopBackdrop>>,
    mut crosshair: Query<&mut Visibility, (With<Crosshair>, Without<ShopBackdrop>)>,
    cameras: Query<&GlobalTransform, With<Camera3d>>,
    hermit: Single<&Transform, With<Hermit>>,
    mut visits: Local<usize>,
) {
    shop.consumed_click = false;
    shop.consumed_escape = false;
    shop.hint.clear();
    let me = hermit.translation;
    let Some(cam) = cameras.iter().next() else { return };
    let o = cam.translation();

    if shop.open {
        let esc = keys.just_pressed(KeyCode::Escape);
        if esc || editing.0 || menu_open.open || inv_open.open || o.xz().distance(me.xz()) > LEAVE_DIST {
            shop.consumed_escape = esc;
            open_or_close(&mut shop, false, &mut cursor, &mut backdrop, &mut crosshair, 0);
        }
        return;
    }
    if editing.0 || menu_open.open || inv_open.open || cursor.grab_mode == CursorGrabMode::None {
        return;
    }
    if ray_on_hermit(o, cam.forward().as_vec3(), me, TALK_REACH) {
        shop.hint = format!("click: trade with Bramble the hermit   ({} coins)", purse.coins);
        if mouse.just_pressed(MouseButton::Left) {
            shop.consumed_click = true;
            *visits += 1;
            open_or_close(&mut shop, true, &mut cursor, &mut backdrop, &mut crosshair, *visits - 1);
        }
    }
}

/// Clicking the Buy buttons.
#[allow(clippy::too_many_arguments)]
fn shop_input(
    mouse: Res<ButtonInput<MouseButton>>,
    window: Single<&Window, With<PrimaryWindow>>,
    mut shop: ResMut<ShopState>,
    mut purse: ResMut<Purse>,
    mut inv: ResMut<Inventory>,
    mut buttons: Query<(&DealButton, &ComputedNode, &UiGlobalTransform, &mut BackgroundColor)>,
) {
    if !shop.open {
        return;
    }
    let pos = window.physical_cursor_position();
    for (btn, node, at, mut bg) in &mut buttons {
        let able = match btn.0 {
            Deal::Buy(i) => purse.coins >= WARES[i].price,
        };
        let over = under(node, at, pos);
        let want = if !able { BTN_DIM_BG } else if over { BTN_HOVER_BG } else { BTN_BG };
        if bg.0 != want {
            bg.0 = want;
        }
        if !(over && mouse.just_pressed(MouseButton::Left)) {
            continue;
        }
        match btn.0 {
            Deal::Buy(i) => {
                let w = WARES[i];
                if purse.coins < w.price {
                    shop.say(format!("\"That's {} coins, friend. Grow something and sell it at the box.\"", w.price));
                } else if !room_for(&inv, w.item, w.count) {
                    shop.say("Your pack is full.");
                } else {
                    purse.coins -= w.price;
                    inv.add(w.item, w.count);
                    shop.say(format!("Bramble wraps the {} in a dock leaf. Yours.", w.item.name()));
                }
            }
        }
    }
}

#[allow(clippy::type_complexity)]
fn refresh_shop(
    shop: Res<ShopState>,
    purse: Res<Purse>,
    inv: Res<Inventory>,
    mut texts: ParamSet<(
        Single<&mut Text, With<CoinText>>,
        Single<&mut Text, With<GreetingText>>,
        Single<(&mut Text, &mut TextColor), With<MessageText>>,
        Query<(&DealNote, &mut Text)>,
        Query<(&DealLabel, &mut TextColor)>,
    )>,
) {
    if !shop.open {
        return;
    }
    let coins = purse.coins.to_string();
    if texts.p0().0 != coins {
        texts.p0().0 = coins;
    }
    let g = GREETINGS[shop.greeting];
    if texts.p1().0 != g {
        texts.p1().0 = g.to_string();
    }
    {
        let mut m = texts.p2();
        let (ref mut t, ref mut c) = *m;
        if t.0 != shop.message {
            t.0 = shop.message.clone();
        }
        let a = (1.0 - (shop.message_t - 3.0) / 1.0).clamp(0.0, 1.0);
        let want = TEXT_CREAM.with_alpha(a);
        if c.0 != want {
            c.0 = want;
        }
    }
    for (note, mut t) in &mut texts.p3() {
        let s = match note.0 {
            Deal::Buy(i) => {
                let have = inv.count(WARES[i].item);
                if have > 0 { format!("you have {have}") } else { String::new() }
            }
        };
        if t.0 != s {
            t.0 = s;
        }
    }
    for (label, mut c) in &mut texts.p4() {
        let able = match label.0 {
            Deal::Buy(i) => purse.coins >= WARES[i].price,
        };
        let want = if able { TEXT_CREAM } else { TEXT_DIM };
        if c.0 != want {
            c.0 = want;
        }
    }
}

fn show_shop_for_shots(mut shop: ResMut<ShopState>, mut purse: ResMut<Purse>, mut backdrop: Single<&mut Visibility, With<ShopBackdrop>>, mut done: Local<bool>) {
    if !*done {
        *done = true;
        shop.open = true;
        purse.coins = 45;
        shop.say("Bramble wraps the Shovel in a dock leaf. Yours.");
        **backdrop = Visibility::Inherited;
    }
}

pub struct HermitPlugin {
    pub interactive: bool,
}

impl Plugin for HermitPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<Purse>()
            .init_resource::<ShopState>()
            .add_systems(Startup, (spawn_hermit, setup_shop_ui))
            .add_systems(Update, (lay_out_wares, settle_on_ground, animate_hermit, refresh_shop));
        // VILLAGE_SHOP=1: the trading panel open in the windowless renders
        if !self.interactive && std::env::var("VILLAGE_SHOP").is_ok() {
            app.add_systems(Update, show_shop_for_shots.before(refresh_shop));
        }
        if self.interactive {
            app.add_systems(
                Update,
                (interact_hermit, shop_input)
                    .chain()
                    .before(refresh_shop)
                    .before(crate::hands::aim)
                    .before(crate::menu::toggle_menu)
                    .before(crate::inventory_ui::toggle_inventory),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hermit_meshes_are_non_empty() {
        let f = Fur::new();
        let w = Wood::new();
        for m in [body_mesh(&f), head_mesh(&f), arm_mesh(&f, false), arm_mesh(&f, true), crate_mesh(&w), honey_mesh(&w), lean_to_mesh(&w)] {
            assert!(m.count_vertices() > 0);
        }
    }

    #[test]
    fn buying_needs_room() {
        let mut inv = Inventory::default();
        assert!(room_for(&inv, Item::Hoe, 1));
        for _ in 0..TOTAL_SLOTS - 1 {
            inv.add(Item::Shovel, 1);
        }
        inv.add(Item::Seeds(Crop::Radish), 60);
        assert!(!room_for(&inv, Item::Hoe, 1));
        assert!(room_for(&inv, Item::Seeds(Crop::Radish), 4));
        assert!(!room_for(&inv, Item::Seeds(Crop::Radish), 8));
    }

    #[test]
    fn he_turns_to_face_the_way_asked() {
        // yaw 0 faces -Z, like the player's model
        let face = |yaw: f32| Quat::from_rotation_y(yaw) * Vec3::NEG_Z;
        let d = Vec2::new(1.0, 2.0).normalize();
        let yaw = (-d.x).atan2(-d.y);
        assert!(face(yaw).xz().distance(d) < 1e-4);
    }
}
