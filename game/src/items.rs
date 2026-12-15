//! Things you can carry: the hoe, seed pouches, and what you harvest. What you
//! carry is an `Inventory` of 36 slots, the first nine a hotbar; the selected
//! hotbar slot is what's in your hand.
//!
//! Things not carried lie about the world as `WorldItem`s: on the old table in
//! the yard to begin with, and wherever you put things down after.

use std::f32::consts::{FRAC_PI_2, PI};

use bevy::{light::NotShadowCaster, pbr::ExtendedMaterial, prelude::*};

use crate::crops::Crop;
use crate::farm::{Builder, PLAIN, Weathered, Wear, srgb};
use crate::terrain;

// ---------------------------------------------------------------------------
// Items and stacks
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum Item {
    Hoe,
    Seeds(Crop),
    Produce(Crop),
}

impl Item {
    pub const ALL: [Item; 5] = [Item::Hoe, Item::Seeds(Crop::Radish), Item::Seeds(Crop::Sunflower), Item::Produce(Crop::Radish), Item::Produce(Crop::Sunflower)];

    pub fn index(self) -> usize {
        match self {
            Item::Hoe => 0,
            Item::Seeds(c) => 1 + c.index(),
            Item::Produce(c) => 3 + c.index(),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Item::Hoe => "Hoe",
            Item::Seeds(Crop::Radish) => "Radish Seeds",
            Item::Seeds(Crop::Sunflower) => "Sunflower Seeds",
            Item::Produce(Crop::Radish) => "Radish",
            Item::Produce(Crop::Sunflower) => "Sunflower",
        }
    }

    pub fn max_stack(self) -> u32 {
        match self {
            Item::Hoe => 1,
            _ => 64,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Stack {
    pub item: Item,
    pub count: u32,
}

impl Stack {
    pub fn new(item: Item, count: u32) -> Self {
        Stack { item, count }
    }
}

pub const HOTBAR: usize = 9;
pub const SLOTS: usize = 36;

/// What you carry. Slots 0..9 are the hotbar, 9..36 the pack.
#[derive(Resource)]
pub struct Inventory {
    pub slots: [Option<Stack>; SLOTS],
    /// the hotbar slot in your hand
    pub selected: usize,
    /// a stack picked up with the mouse, while the inventory is open
    pub cursor: Option<Stack>,
    pub open: bool,
}

impl Default for Inventory {
    fn default() -> Self {
        Inventory { slots: [None; SLOTS], selected: 0, cursor: None, open: false }
    }
}

impl Inventory {
    /// What's in your hand.
    pub fn held(&self) -> Option<Stack> {
        self.slots[self.selected]
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub fn count(&self, item: Item) -> u32 {
        self.slots.iter().flatten().filter(|s| s.item == item).map(|s| s.count).sum()
    }

    /// Put `n` of an item into the slots in `range`: onto stacks of it first,
    /// then into empty slots. Returns how many didn't fit.
    fn insert(&mut self, item: Item, mut n: u32, range: std::ops::Range<usize>) -> u32 {
        let max = item.max_stack();
        for s in self.slots[range.clone()].iter_mut().flatten() {
            if s.item == item && n > 0 {
                let k = (max - s.count.min(max)).min(n);
                s.count += k;
                n -= k;
            }
        }
        for s in self.slots[range].iter_mut() {
            if n == 0 {
                break;
            }
            if s.is_none() {
                let k = n.min(max);
                *s = Some(Stack::new(item, k));
                n -= k;
            }
        }
        n
    }

    /// Pick up `n` of an item: hotbar first, then the pack. Returns how many didn't fit.
    pub fn add(&mut self, item: Item, n: u32) -> u32 {
        // onto existing stacks anywhere before filling new slots
        let max = item.max_stack();
        let mut n = n;
        for s in self.slots.iter_mut().flatten() {
            if s.item == item && n > 0 {
                let k = (max - s.count.min(max)).min(n);
                s.count += k;
                n -= k;
            }
        }
        self.insert(item, n, 0..SLOTS)
    }

    /// Take up to `n` from the stack in your hand.
    pub fn take_held(&mut self, n: u32) -> Option<Stack> {
        let slot = &mut self.slots[self.selected];
        let s = slot.as_mut()?;
        let k = n.min(s.count);
        let out = Stack::new(s.item, k);
        s.count -= k;
        if s.count == 0 {
            *slot = None;
        }
        Some(out)
    }

    /// A click on a slot with the inventory open, as in the usual block games:
    /// left picks up, puts down, merges or swaps whole stacks; right takes half
    /// or puts down one.
    pub fn click(&mut self, i: usize, right: bool) {
        let slot = self.slots[i];
        match (self.cursor, slot, right) {
            (None, None, _) => {}
            (None, Some(s), false) => {
                self.cursor = Some(s);
                self.slots[i] = None;
            }
            (None, Some(s), true) => {
                let take = s.count.div_ceil(2);
                self.cursor = Some(Stack::new(s.item, take));
                self.slots[i] = (s.count > take).then(|| Stack::new(s.item, s.count - take));
            }
            (Some(c), None, false) => {
                self.slots[i] = Some(c);
                self.cursor = None;
            }
            (Some(c), None, true) => {
                self.slots[i] = Some(Stack::new(c.item, 1));
                self.cursor = (c.count > 1).then(|| Stack::new(c.item, c.count - 1));
            }
            (Some(c), Some(s), right) if c.item == s.item => {
                let room = c.item.max_stack().saturating_sub(s.count);
                let k = if right { 1.min(c.count) } else { c.count }.min(room);
                self.slots[i] = Some(Stack::new(s.item, s.count + k));
                self.cursor = (c.count > k).then(|| Stack::new(c.item, c.count - k));
            }
            (Some(c), Some(s), _) => {
                self.slots[i] = Some(c);
                self.cursor = Some(s);
            }
        }
    }

    /// Shift-click: send a stack between the hotbar and the pack.
    pub fn quick_move(&mut self, i: usize) {
        let Some(s) = self.slots[i] else { return };
        self.slots[i] = None;
        let to = if i < HOTBAR { HOTBAR..SLOTS } else { 0..HOTBAR };
        let left = self.insert(s.item, s.count, to);
        if left > 0 {
            self.slots[i] = Some(Stack::new(s.item, left));
        }
    }

    /// Close the inventory, putting back whatever's on the mouse. Returns
    /// anything that wouldn't fit.
    pub fn close(&mut self) -> Option<Stack> {
        self.open = false;
        let c = self.cursor.take()?;
        let left = self.add(c.item, c.count);
        (left > 0).then(|| Stack::new(c.item, left))
    }
}

// ---------------------------------------------------------------------------
// What items look like
// ---------------------------------------------------------------------------

/// A hoe, its grip end at the origin and the handle up +y, the blade at the
/// top hanging down in front (-z).
fn hoe_mesh() -> Mesh {
    let mut b = Builder::new(31);
    let ash = srgb(0.62, 0.48, 0.32);
    let len = 1.2;
    b.cylinder(PLAIN, Vec3::ZERO, Vec3::Y, 0.017, 0.015, len, 8, ash, true);
    // a darker, worn grip where the hands go
    b.cylinder(PLAIN, Vec3::Y * 0.05, Vec3::Y, 0.0185, 0.0185, 0.22, 8, ash * 0.6, false);
    let iron = srgb(0.28, 0.27, 0.26);
    let rust = srgb(0.45, 0.24, 0.12);
    let top = Vec3::Y * len;
    // the ferrule and the swan neck
    b.cylinder(PLAIN, top - Vec3::Y * 0.09, Vec3::Y, 0.02, 0.018, 0.1, 8, iron, true);
    b.beam(PLAIN, top + Vec3::new(0.0, -0.01, 0.0), top + Vec3::new(0.0, -0.02, -0.11), 0.022, 0.012, Vec3::Y, iron);
    // the blade: a flat plate, sharpened bright along its bottom edge
    let c = top + Vec3::new(0.0, -0.08, -0.12);
    b.obox(PLAIN, c, [Vec3::X, Vec3::Y, Vec3::Z], Vec3::new(0.085, 0.06, 0.005), rust);
    b.obox(PLAIN, c - Vec3::Y * 0.062, [Vec3::X, Vec3::Y, Vec3::Z], Vec3::new(0.085, 0.006, 0.004), srgb(0.62, 0.62, 0.6));
    b.geo[PLAIN].mesh()
}

/// A drawstring sack of seed sitting on its bottom, with a coloured cloth tag.
fn pouch_mesh(crop: Crop) -> Mesh {
    let mut b = Builder::new(41 + crop.index() as u32);
    let burlap = srgb(0.72, 0.60, 0.42);
    b.blob(PLAIN, Vec3::Y * 0.07, Vec3::new(0.07, 0.07, 0.06), 12, 8, burlap, Vec3::Y * 0.05, 0.08, 0.25);
    // gathered neck, tied with string, a frill above
    b.cylinder(PLAIN, Vec3::Y * 0.12, Vec3::Y, 0.035, 0.022, 0.04, 8, burlap * 0.85, false);
    b.cylinder(PLAIN, Vec3::Y * 0.138, Vec3::Y, 0.026, 0.026, 0.012, 8, srgb(0.85, 0.80, 0.66), false);
    b.blob(PLAIN, Vec3::Y * 0.17, Vec3::new(0.035, 0.022, 0.03), 8, 5, burlap * 1.05, Vec3::Y * 0.15, 0.2, 0.2);
    let (tag, dot) = match crop {
        Crop::Radish => (srgb(0.82, 0.14, 0.24), srgb(0.30, 0.60, 0.18)),
        Crop::Sunflower => (srgb(0.98, 0.78, 0.10), srgb(0.36, 0.20, 0.08)),
    };
    b.obox(PLAIN, Vec3::new(0.0, 0.075, 0.058), [Vec3::X, Vec3::Y, Vec3::Z], Vec3::new(0.038, 0.032, 0.006), tag);
    b.obox(PLAIN, Vec3::new(0.0, 0.075, 0.065), [Vec3::X, Vec3::Y, Vec3::Z], Vec3::new(0.012, 0.012, 0.002), dot);
    b.geo[PLAIN].mesh()
}

/// A pulled radish, standing on its tail: red root, white tip, a tuft of leaves.
fn radish_mesh() -> Mesh {
    let mut b = Builder::new(51);
    let red = srgb(0.84, 0.12, 0.26);
    b.cylinder(PLAIN, Vec3::ZERO, Vec3::Y, 0.002, 0.012, 0.05, 6, srgb(0.92, 0.88, 0.84), false);
    b.blob(PLAIN, Vec3::Y * 0.075, Vec3::new(0.035, 0.038, 0.035), 10, 7, red, Vec3::Y * 0.07, 0.05, 0.12);
    for i in 0..6 {
        let a = i as f32 / 6.0 * std::f32::consts::TAU;
        let dir = Vec3::new(a.cos() * 0.4, 1.0, a.sin() * 0.4).normalize();
        b.leaf(Vec3::Y * 0.105, dir, Vec3::new(a.cos(), 0.0, a.sin()), 0.13, 0.05, 0.2, 0.5, srgb(0.20, 0.42, 0.12), srgb(0.40, 0.66, 0.20));
    }
    b.geo[PLAIN].mesh()
}

/// A cut sunflower head, face up (+y), on a stub of stem.
fn sunflower_head_mesh() -> Mesh {
    let mut b = Builder::new(61);
    let face = Vec3::Y;
    let (u, v) = (Vec3::X, Vec3::Z);
    let centre = Vec3::Y * 0.04;
    b.cylinder(PLAIN, Vec3::ZERO, face, 0.10, 0.13, 0.04, 18, srgb(0.36, 0.22, 0.10), true);
    b.blob(PLAIN, centre, Vec3::new(0.115, 0.03, 0.115), 14, 6, srgb(0.24, 0.14, 0.07), centre - face, 0.04, 0.6);
    for i in 0..22 {
        let a = i as f32 / 22.0 * std::f32::consts::TAU;
        let dir = u * a.cos() + v * a.sin();
        let gold = b.tint(srgb(1.0, 0.78, 0.08), 0.12);
        b.leaf(centre + dir * 0.11, dir, face, 0.11, 0.045, 0.15, 0.3, srgb(0.95, 0.62, 0.05), gold);
    }
    b.cylinder(PLAIN, Vec3::ZERO, Vec3::new(0.0, -0.3, 1.0).normalize(), 0.012, 0.01, 0.1, 6, srgb(0.30, 0.48, 0.14), true);
    b.geo[PLAIN].mesh()
}

/// Meshes for every item, and the material they share.
#[derive(Resource)]
pub struct ItemLooks {
    pub meshes: Vec<Handle<Mesh>>,
    pub material: Handle<Weathered>,
}

impl ItemLooks {
    pub fn mesh(&self, item: Item) -> Handle<Mesh> {
        self.meshes[item.index()].clone()
    }
}

/// How an item lies when put down on a surface, from the point it rests on,
/// and the capsule you can click it by (in the same frame).
pub fn rest_pose(item: Item, yaw: f32) -> (Transform, Vec3, Vec3, f32) {
    let turn = Quat::from_rotation_y(yaw);
    match item {
        // stuck blade-first in the ground, leaning a little
        Item::Hoe => {
            let r = turn * Quat::from_rotation_z(0.12) * Quat::from_rotation_x(PI);
            let t = Transform::from_translation(Vec3::Y * 1.25).with_rotation(r);
            (t, Vec3::Y * 0.1, Vec3::Y * 1.2, 0.1)
        }
        Item::Seeds(_) => (Transform::from_rotation(turn), Vec3::Y * 0.07, Vec3::Y * 0.12, 0.09),
        // on its side
        Item::Produce(Crop::Radish) => {
            let t = Transform::from_translation(Vec3::Y * 0.035).with_rotation(turn * Quat::from_rotation_z(FRAC_PI_2));
            (t, Vec3::new(-0.05, 0.04, 0.0), Vec3::new(0.08, 0.04, 0.0), 0.08)
        }
        Item::Produce(Crop::Sunflower) => (Transform::from_rotation(turn), Vec3::Y * 0.03, Vec3::Y * 0.03, 0.2),
    }
}

// ---------------------------------------------------------------------------
// Things lying about
// ---------------------------------------------------------------------------

/// Something put down in the world: click it to pick it up. `a`–`b` and `r`
/// are the capsule it's clicked by, in world space.
#[derive(Component)]
pub struct WorldItem {
    pub stack: Stack,
    pub a: Vec3,
    pub b: Vec3,
    pub r: f32,
    /// how it lies when left alone
    pub rest: Transform,
}

impl WorldItem {
    /// How far along the ray it's hit, if it is.
    pub fn hit(&self, o: Vec3, d: Vec3, reach: f32) -> Option<f32> {
        // closest approach of the ray to the segment a-b, sampled finely enough for small things
        let mut best: Option<f32> = None;
        let steps = 12;
        for i in 0..=steps {
            let p = self.a.lerp(self.b, i as f32 / steps as f32);
            let t = (p - o).dot(d);
            if t < 0.0 || t > reach {
                continue;
            }
            if (o + d * t).distance(p) < self.r {
                best = Some(best.map_or(t, |b: f32| b.min(t)));
            }
        }
        best
    }
}

/// Put a stack down at `at` (the spot it rests on), turned by `yaw`.
pub fn spawn_world_item(commands: &mut Commands, looks: &ItemLooks, stack: Stack, at: Vec3, yaw: f32) -> Entity {
    let (pose, a, b, r) = rest_pose(stack.item, yaw);
    let t = Transform::from_translation(at) * pose;
    commands
        .spawn((
            WorldItem { stack, a: at + a, b: at + b, r, rest: t },
            Mesh3d(looks.mesh(stack.item)),
            MeshMaterial3d(looks.material.clone()),
            t,
        ))
        .id()
}

// ---------------------------------------------------------------------------
// The table in the yard
// ---------------------------------------------------------------------------

/// The table's middle, its half size (x across, z along) and its height.
pub const TABLE_AT: Vec2 = Vec2::new(-0.6, -1.8);
pub const TABLE_HALF: Vec2 = Vec2::new(0.38, 0.75);
const TABLE_HEIGHT: f32 = 0.8;

/// The height of the table top.
pub fn table_top() -> f32 {
    let corners = [Vec2::new(-1.0, -1.0), Vec2::new(1.0, -1.0), Vec2::new(1.0, 1.0), Vec2::new(-1.0, 1.0)];
    corners.iter().map(|c| terrain::height(TABLE_AT + *c * TABLE_HALF)).fold(f32::MIN, f32::max) + TABLE_HEIGHT
}

/// Where a ray meets the table top, if it does within `reach`.
pub fn table_hit(o: Vec3, d: Vec3, reach: f32) -> Option<f32> {
    let lo = Vec3::new(TABLE_AT.x - TABLE_HALF.x, table_top() - 0.06, TABLE_AT.y - TABLE_HALF.y);
    let hi = Vec3::new(TABLE_AT.x + TABLE_HALF.x, table_top(), TABLE_AT.y + TABLE_HALF.y);
    // slab test
    let inv = d.recip();
    let t0 = (lo - o) * inv;
    let t1 = (hi - o) * inv;
    let near = t0.min(t1).max_element();
    let far = t0.max(t1).min_element();
    (near <= far && far > 0.0 && near < reach).then_some(near.max(0.0))
}

/// Is a spot on the ground under the table (so the grass there is kept short)?
pub fn under_table(p: Vec2) -> bool {
    let d = (p - TABLE_AT).abs();
    d.x < TABLE_HALF.x + 0.4 && d.y < TABLE_HALF.y + 0.4
}

/// An old trestle of grey boards, one plank warped, the legs not quite true.
fn table_geo() -> Builder {
    let mut b = Builder::new(71);
    let wood = srgb(0.56, 0.48, 0.38);
    let top = table_top();
    let (cx, cz) = (TABLE_AT.x, TABLE_AT.y);
    let (hx, hz) = (TABLE_HALF.x, TABLE_HALF.y);
    // three planks running along
    let planks = 3;
    for i in 0..planks {
        let w = 2.0 * hx / planks as f32;
        let x = cx - hx + w * (i as f32 + 0.5);
        let lift = [0.0, -0.006, 0.004][i];
        let short = if i == 2 { 0.08 } else { 0.0 };
        let col = b.tint(wood, 0.2);
        b.obox(1, Vec3::new(x, top - 0.02 + lift, cz - short), [Vec3::X, Vec3::Y, Vec3::Z], Vec3::new(w * 0.5 - 0.006, 0.02, hz - short), col);
    }
    // battens under, and legs splayed a touch
    for s in [-1.0f32, 1.0] {
        let z = cz + s * (hz - 0.12);
        b.obox(2, Vec3::new(cx, top - 0.06, z), [Vec3::X, Vec3::Y, Vec3::Z], Vec3::new(hx - 0.02, 0.025, 0.035), wood * 0.8);
        for t in [-1.0f32, 1.0] {
            let foot = Vec2::new(cx + t * (hx - 0.02), z + s * 0.04);
            let g = terrain::height(foot) - 0.05;
            let head = Vec3::new(cx + t * (hx - 0.07), top - 0.06, z);
            let col = b.tint(wood * 0.85, 0.2);
            b.beam(2, Vec3::new(foot.x, g, foot.y), head, 0.06, 0.06, Vec3::X, col);
        }
    }
    // a rail between the legs, near the ground
    let g = terrain::height(TABLE_AT) + 0.22;
    b.beam(2, Vec3::new(cx, g, cz - hz + 0.1), Vec3::new(cx + 0.02, g + 0.03, cz + hz - 0.1), 0.05, 0.03, Vec3::Y, wood * 0.75);
    b
}

/// What's laid out on the table to begin with.
fn table_stock() -> Vec<(Stack, Vec2, f32)> {
    vec![
        (Stack::new(Item::Seeds(Crop::Radish), 8), Vec2::new(0.05, -0.35), 0.4),
        (Stack::new(Item::Seeds(Crop::Sunflower), 4), Vec2::new(-0.12, 0.05), -0.3),
        (Stack::new(Item::Produce(Crop::Radish), 2), Vec2::new(0.12, 0.45), 1.2),
    ]
}

fn setup_items(mut commands: Commands, mut meshes: ResMut<Assets<Mesh>>, mut materials: ResMut<Assets<Weathered>>) {
    let item_meshes = Item::ALL
        .iter()
        .map(|item| {
            meshes.add(match item {
                Item::Hoe => hoe_mesh(),
                Item::Seeds(c) => pouch_mesh(*c),
                Item::Produce(Crop::Radish) => radish_mesh(),
                Item::Produce(Crop::Sunflower) => sunflower_head_mesh(),
            })
        })
        .collect();
    let material = materials.add(ExtendedMaterial {
        base: StandardMaterial { perceptual_roughness: 0.8, reflectance: 0.3, double_sided: true, cull_mode: None, ..default() },
        extension: Wear { kind: Vec4::new(PLAIN as f32, 0.0, 0.0, 0.0) },
    });
    let looks = ItemLooks { meshes: item_meshes, material };

    // the table itself
    let table = table_geo();
    for (kind, geo) in table.geo.iter().enumerate() {
        let mesh = geo.mesh();
        if mesh.count_vertices() == 0 {
            continue;
        }
        let m = materials.add(ExtendedMaterial {
            base: StandardMaterial { perceptual_roughness: 0.9, reflectance: 0.3, ..default() },
            extension: Wear { kind: Vec4::new(kind as f32, 0.0, 0.0, 0.0) },
        });
        commands.spawn((Mesh3d(meshes.add(mesh)), MeshMaterial3d(m), Transform::default()));
    }
    let top = table_top();
    for (stack, at, yaw) in table_stock() {
        let p = TABLE_AT + at;
        spawn_world_item(&mut commands, &looks, stack, Vec3::new(p.x, top, p.y), yaw);
    }
    // the hoe, leaning on the table's near edge with its blade in the grass
    let grip = Vec3::new(TABLE_AT.x + TABLE_HALF.x + 0.02, top + 0.04, TABLE_AT.y + 0.35);
    let foot = Vec2::new(grip.x + 0.85, grip.z + 0.1);
    let blade = Vec3::new(foot.x, terrain::height(foot) + 0.1, foot.y);
    let along = (blade - grip).normalize();
    let fwd = (Vec3::Y - along * along.y).normalize();
    let side = along.cross(fwd);
    let rot = Quat::from_mat3(&Mat3::from_cols(side, along, fwd));
    let t = Transform::from_translation(grip).with_rotation(rot);
    commands.spawn((
        WorldItem { stack: Stack::new(Item::Hoe, 1), a: grip.lerp(blade, 0.1), b: blade, r: 0.12, rest: t },
        Mesh3d(looks.mesh(Item::Hoe)),
        MeshMaterial3d(looks.material.clone()),
        t,
    ));
    commands.insert_resource(looks);
}

/// A held item's mesh, for the hand: no shadow, the same look.
pub fn held_bundle(looks: &ItemLooks, item: Item) -> impl Bundle {
    (Mesh3d(looks.mesh(item)), MeshMaterial3d(looks.material.clone()), NotShadowCaster)
}

pub struct ItemsPlugin {
    /// start with things in hand, for the windowless renders
    pub stocked: bool,
}

impl Plugin for ItemsPlugin {
    fn build(&self, app: &mut App) {
        let mut inv = Inventory::default();
        if self.stocked {
            inv.add(Item::Hoe, 1);
            inv.add(Item::Seeds(Crop::Radish), 12);
            inv.add(Item::Seeds(Crop::Sunflower), 5);
            inv.add(Item::Produce(Crop::Radish), 3);
            inv.add(Item::Produce(Crop::Sunflower), 1);
            inv.selected = std::env::var("VILLAGE_SLOT").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
        }
        app.insert_resource(inv).add_systems(Startup, setup_items);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stacks_fill_then_spill() {
        let mut inv = Inventory::default();
        assert_eq!(inv.add(Item::Seeds(Crop::Radish), 70), 0);
        assert_eq!(inv.slots[0], Some(Stack::new(Item::Seeds(Crop::Radish), 64)));
        assert_eq!(inv.slots[1], Some(Stack::new(Item::Seeds(Crop::Radish), 6)));
        // a hoe doesn't stack
        inv.add(Item::Hoe, 2);
        assert_eq!(inv.slots[2].unwrap().count, 1);
        assert_eq!(inv.slots[3].unwrap().count, 1);
        // more radish seed tops up the part stack first
        inv.add(Item::Seeds(Crop::Radish), 10);
        assert_eq!(inv.slots[1].unwrap().count, 16);
        assert_eq!(inv.count(Item::Seeds(Crop::Radish)), 80);
    }

    #[test]
    fn full_pack_hands_back_the_rest() {
        let mut inv = Inventory::default();
        for _ in 0..SLOTS {
            inv.add(Item::Hoe, 1);
        }
        assert_eq!(inv.add(Item::Produce(Crop::Radish), 3), 3);
    }

    #[test]
    fn mouse_moves_stacks() {
        let mut inv = Inventory::default();
        inv.add(Item::Seeds(Crop::Sunflower), 9);
        inv.add(Item::Hoe, 1);
        // right-click takes half, rounded up
        inv.click(0, true);
        assert_eq!(inv.cursor, Some(Stack::new(Item::Seeds(Crop::Sunflower), 5)));
        assert_eq!(inv.slots[0].unwrap().count, 4);
        // right-click on an empty slot puts down one
        inv.click(20, true);
        assert_eq!(inv.slots[20].unwrap().count, 1);
        assert_eq!(inv.cursor.unwrap().count, 4);
        // left-click on the same kind merges
        inv.click(0, false);
        assert_eq!(inv.slots[0].unwrap().count, 8);
        assert_eq!(inv.cursor, None);
        // pick up the hoe and swap it with the seeds
        inv.click(1, false);
        inv.click(0, false);
        assert_eq!(inv.slots[0].unwrap().item, Item::Hoe);
        assert_eq!(inv.cursor.unwrap().item, Item::Seeds(Crop::Sunflower));
        // closing puts the mouse's stack back
        assert_eq!(inv.close(), None);
        assert_eq!(inv.count(Item::Seeds(Crop::Sunflower)), 9);
    }

    #[test]
    fn shift_click_crosses_over() {
        let mut inv = Inventory::default();
        inv.add(Item::Hoe, 1);
        inv.quick_move(0);
        assert!(inv.slots[0].is_none());
        assert_eq!(inv.slots[HOTBAR].unwrap().item, Item::Hoe);
        inv.quick_move(HOTBAR);
        assert_eq!(inv.slots[0].unwrap().item, Item::Hoe);
    }

    #[test]
    fn taking_from_the_hand() {
        let mut inv = Inventory::default();
        inv.add(Item::Seeds(Crop::Radish), 2);
        assert_eq!(inv.take_held(1).unwrap().count, 1);
        assert_eq!(inv.take_held(5).unwrap().count, 1);
        assert!(inv.held().is_none());
        assert!(inv.take_held(1).is_none());
    }
}
