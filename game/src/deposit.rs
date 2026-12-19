//! The deposit box in front of the porch, just east of the front steps: drop in
//! what you've grown and get coins back. Click it with a crop in hand to sell
//! that stack, or with anything else to sell every crop you're carrying.
//!
//! Its body is stamped into the micro-voxel world like the table (so you bump
//! into it), and its lid is a mesh of its own that swings up on the back hinge
//! as the crops go in.

use std::sync::OnceLock;

use bevy::prelude::*;

use crate::crops::Crop;
use crate::farm::srgb;
use crate::items::{Inventory, Item, ItemLooks, TOTAL_SLOTS};
use crate::terrain;
use crate::voxel::{VOX, VOX_PER_M};
use crate::voxel_mesh::MiniVoxelBuilder;

/// The box's footprint in micro-voxels, inclusive: x along the front, z from
/// the back (north, the hinge) to the front (south, facing the yard).
pub const BOX_VX: (i32, i32) = (-46, -39);
pub const BOX_VZ: (i32, i32) = (-72, -68);
/// How many voxels tall the body stands above the ground.
pub const BODY_VOX: i32 = 5;

/// What a crop fetches, each.
pub fn price(item: Item) -> Option<u32> {
    match item {
        Item::Produce(c) => Some(match c {
            Crop::Radish => 6,
            Crop::Poppy => 8,
            Crop::Lavender => 10,
            Crop::Bluebell => 11,
            Crop::Strawberry => 12,
            Crop::Sunflower => 15,
            Crop::Pumpkin => 25,
        }),
        _ => None,
    }
}

/// The voxel row the box stands on: the highest ground under it.
pub fn base_vy() -> i32 {
    static BASE: OnceLock<i32> = OnceLock::new();
    *BASE.get_or_init(|| (ground_range().1 * VOX_PER_M).floor() as i32)
}

/// The lowest and highest ground under the box.
pub fn ground_range() -> (f32, f32) {
    let mut lo = f32::MAX;
    let mut hi = f32::MIN;
    for vx in [BOX_VX.0, BOX_VX.1] {
        for vz in [BOX_VZ.0, BOX_VZ.1] {
            let h = terrain::height(Vec2::new((vx as f32 + 0.5) * VOX, (vz as f32 + 0.5) * VOX));
            lo = lo.min(h);
            hi = hi.max(h);
        }
    }
    (lo, hi)
}

/// The top of the body, where the lid rests.
pub fn body_top() -> f32 {
    (base_vy() + BODY_VOX + 1) as f32 * VOX
}

fn bounds() -> (Vec3, Vec3) {
    let lo = Vec3::new(BOX_VX.0 as f32 * VOX, (base_vy() + 1) as f32 * VOX, BOX_VZ.0 as f32 * VOX);
    let hi = Vec3::new((BOX_VX.1 + 1) as f32 * VOX, body_top() + VOX, (BOX_VZ.1 + 1) as f32 * VOX);
    // a hair bigger than its voxels, so it wins over them under the crosshair
    (lo - Vec3::splat(0.03), hi + Vec3::splat(0.03))
}

/// Where a ray meets the box, if it does within `reach`.
pub fn box_hit(o: Vec3, d: Vec3, reach: f32) -> Option<f32> {
    let (lo, hi) = bounds();
    let inv = d.recip();
    let t0 = (lo - o) * inv;
    let t1 = (hi - o) * inv;
    let near = t0.min(t1).max_element();
    let far = t0.max(t1).min_element();
    (near <= far && far > 0.0 && near < reach).then_some(near.max(0.0))
}

/// The box's middle and size, for an outline.
pub fn outline() -> Transform {
    let (lo, hi) = bounds();
    Transform::from_translation((lo + hi) * 0.5).with_scale(hi - lo)
}

/// The mouth of the box, where the crops drop in.
pub fn mouth() -> Vec3 {
    let (lo, hi) = bounds();
    Vec3::new((lo.x + hi.x) * 0.5, body_top() + 0.05, (lo.z + hi.z) * 0.5)
}

/// Is a spot on the ground under or right by the box (no wildflowers there)?
pub fn under_box(p: Vec2) -> bool {
    let v = (p * VOX_PER_M).floor().as_ivec2();
    v.x >= BOX_VX.0 - 1 && v.x <= BOX_VX.1 + 1 && v.y >= BOX_VZ.0 - 1 && v.y <= BOX_VZ.1 + 1
}

// ---------------------------------------------------------------------------
// Selling
// ---------------------------------------------------------------------------

/// What one trip to the box would sell.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sale {
    /// how many crops
    pub count: u32,
    /// for how many coins
    pub coins: u32,
    /// what they were, if all the same thing
    pub item: Option<Item>,
}

/// What clicking the box would sell: the crop in your hand, or with no crop in
/// hand, every crop you're carrying.
pub fn quote(inv: &Inventory) -> Option<Sale> {
    if let Some(st) = inv.held().filter(|s| price(s.item).is_some()) {
        return Some(Sale { count: st.count, coins: st.count * price(st.item).unwrap(), item: Some(st.item) });
    }
    let mut sale = Sale { count: 0, coins: 0, item: None };
    let mut kinds = None;
    for st in inv.slots.iter().flatten() {
        if let Some(p) = price(st.item) {
            sale.count += st.count;
            sale.coins += st.count * p;
            kinds = match kinds {
                None => Some(Some(st.item)),
                Some(Some(i)) if i == st.item => Some(Some(i)),
                _ => Some(None),
            };
        }
    }
    sale.item = kinds.flatten();
    (sale.count > 0).then_some(sale)
}

/// Take out of the inventory what `quote` would sell, and say what it was.
pub fn sell(inv: &mut Inventory) -> Option<(Sale, Vec<Item>)> {
    let sale = quote(inv)?;
    let mut gone = vec![];
    if inv.held().is_some_and(|s| price(s.item).is_some()) {
        let st = inv.take_held(u32::MAX)?;
        gone.push(st.item);
    } else {
        for i in 0..TOTAL_SLOTS {
            if inv.slots[i].is_some_and(|s| price(s.item).is_some()) {
                gone.push(inv.slots[i].take().unwrap().item);
            }
        }
    }
    Some((sale, gone))
}

impl Sale {
    /// "3 Radish", or "12 crops" for a mix.
    pub fn what(&self) -> String {
        match self.item {
            Some(i) => format!("{} {}", self.count, i.name()),
            None => format!("{} crops", self.count),
        }
    }
}

/// The coins you have.
#[derive(Resource, Default)]
pub struct Purse {
    pub coins: u32,
}

/// The box's lid and the last sale, for show.
#[derive(Resource, Default)]
pub struct DepositBox {
    /// seconds the lid stays up
    open_for: f32,
    angle: f32,
    /// the coins from the last sale, and how long ago
    last: Option<(u32, f32)>,
}

impl DepositBox {
    /// Ring up a sale: coins in the purse, lid up, the crops tossed in from `from`.
    pub fn take(&mut self, commands: &mut Commands, looks: &ItemLooks, purse: &mut Purse, sale: Sale, items: &[Item], from: Vec3) {
        purse.coins += sale.coins;
        self.open_for = 1.1;
        self.last = Some((sale.coins, 0.0));
        let to = mouth();
        let n = (sale.count as usize).clamp(1, 6);
        for k in 0..n {
            let item = items[k % items.len().max(1)];
            commands.spawn((
                Tossed { t: -(k as f32) * 0.07, from, to: to + Vec3::new(((k as f32) * 1.7).sin() * 0.15, 0.0, ((k as f32) * 2.3).cos() * 0.08) },
                Mesh3d(looks.mesh(item)),
                MeshMaterial3d(looks.material.clone()),
                Transform::from_translation(from).with_scale(Vec3::splat(0.5)),
                Visibility::Hidden,
            ));
        }
    }
}

/// A crop on its way from your hand into the box.
#[derive(Component)]
struct Tossed {
    t: f32,
    from: Vec3,
    to: Vec3,
}

#[derive(Component)]
struct Lid;

#[derive(Component)]
struct CoinText;

#[derive(Component)]
struct CoinGain;

const TOSS_TIME: f32 = 0.45;

fn wood(c: Vec3, k: f32) -> Vec3 {
    c * k
}

/// The lid: one plank-thick board with a cream rim and a brass pull, its hinge
/// at the origin along +x, reaching out over +z.
fn lid_mesh() -> Mesh {
    let mut b = MiniVoxelBuilder::new(VOX);
    let w = BOX_VX.1 - BOX_VX.0;
    let d = BOX_VZ.1 - BOX_VZ.0;
    let teal = srgb(0.16, 0.52, 0.55);
    let rim = srgb(0.93, 0.88, 0.74);
    let brass = srgb(0.86, 0.66, 0.22);
    for x in 0..=w {
        for z in 0..=d {
            let edge = x == 0 || x == w || z == 0 || z == d;
            let c = if edge { rim } else { wood(teal, if x % 2 == 0 { 1.0 } else { 0.88 }) };
            b.set(IVec3::new(x, 0, z), c);
        }
    }
    b.set(IVec3::new(w / 2, 1, d), brass);
    b.set(IVec3::new(w / 2 + 1, 1, d), brass);
    b.build()
}

/// A gold coin, 16 pixels across, for the purse on screen.
fn coin_image() -> Image {
    use bevy::{asset::RenderAssetUsages, render::render_resource::{Extent3d, TextureDimension, TextureFormat}};
    let mut data = vec![0u8; 16 * 16 * 4];
    for y in 0..16 {
        for x in 0..16 {
            let p = Vec2::new(x as f32 + 0.5, y as f32 + 0.5) - Vec2::splat(8.0);
            let r = p.length();
            let c: Option<[u8; 3]> = if r > 7.0 {
                None
            } else if r > 5.9 {
                Some([150, 96, 22])
            } else if (p.x + p.y) < -3.0 && r > 3.0 {
                Some([255, 236, 140])
            } else if r < 2.6 && r > 1.4 {
                Some([196, 132, 30])
            } else {
                Some([240, 190, 54])
            };
            if let Some([r, g, b]) = c {
                let i = (y * 16 + x) * 4;
                data[i..i + 4].copy_from_slice(&[r, g, b, 255]);
            }
        }
    }
    let mut image = Image::new(Extent3d { width: 16, height: 16, depth_or_array_layers: 1 }, TextureDimension::D2, data, TextureFormat::Rgba8UnormSrgb, RenderAssetUsages::default());
    image.sampler = bevy::image::ImageSampler::nearest();
    image
}

fn setup(mut commands: Commands, mut meshes: ResMut<Assets<Mesh>>, mut materials: ResMut<Assets<StandardMaterial>>, mut images: ResMut<Assets<Image>>) {
    let material = materials.add(StandardMaterial { base_color: Color::WHITE, perceptual_roughness: 0.85, reflectance: 0.2, ..default() });
    commands.spawn((
        Lid,
        Mesh3d(meshes.add(lid_mesh())),
        MeshMaterial3d(material),
        Transform::from_translation(Vec3::new(BOX_VX.0 as f32 * VOX, body_top(), BOX_VZ.0 as f32 * VOX)),
    ));

    // the purse, bottom right
    let coin = images.add(coin_image());
    commands
        .spawn(Node {
            position_type: PositionType::Absolute,
            right: px(18),
            bottom: px(16),
            flex_direction: FlexDirection::Column,
            align_items: AlignItems::FlexEnd,
            row_gap: px(2),
            ..default()
        })
        .with_children(|p| {
            p.spawn((CoinGain, Text::new(""), TextFont { font_size: FontSize::Px(17.0), ..default() }, TextColor(Color::srgba(1.0, 0.88, 0.45, 0.0)), TextShadow::default()));
            p.spawn((
                Node { flex_direction: FlexDirection::Row, align_items: AlignItems::Center, column_gap: px(6), padding: UiRect::axes(px(8), px(4)), ..default() },
                BackgroundColor(Color::srgba(0.05, 0.04, 0.03, 0.38)),
            ))
            .with_children(|p| {
                p.spawn((ImageNode::new(coin), Node { width: px(22), height: px(22), ..default() }));
                p.spawn((CoinText, Text::new("0"), TextFont { font_size: FontSize::Px(20.0), ..default() }, TextColor(Color::srgb(0.99, 0.93, 0.74)), TextShadow::default()));
            });
        });
}

fn animate(
    mut commands: Commands,
    time: Res<Time>,
    purse: Res<Purse>,
    mut state: ResMut<DepositBox>,
    mut lid: Query<&mut Transform, (With<Lid>, Without<Tossed>)>,
    mut tossed: Query<(Entity, &mut Tossed, &mut Transform, &mut Visibility)>,
    mut coin_text: Single<&mut Text, (With<CoinText>, Without<CoinGain>)>,
    gain: Single<(&mut Text, &mut TextColor, &mut Node), With<CoinGain>>,
) {
    let dt = time.delta_secs().min(0.05);
    state.open_for = (state.open_for - dt).max(0.0);
    let want = if state.open_for > 0.0 || !tossed.is_empty() { 1.15 } else { 0.0 };
    let rate = if want > state.angle { 14.0 } else { 9.0 };
    state.angle += (want - state.angle) * (1.0 - (-rate * dt).exp());
    for mut t in &mut lid {
        t.rotation = Quat::from_rotation_x(-state.angle);
    }

    for (e, mut c, mut t, mut vis) in &mut tossed {
        c.t += dt;
        if c.t < 0.0 {
            continue;
        }
        *vis = Visibility::Inherited;
        let k = (c.t / TOSS_TIME).min(1.0);
        let arc = 4.0 * k * (1.0 - k) * (0.35 + 0.15 * c.from.distance(c.to));
        t.translation = c.from.lerp(c.to, k) + Vec3::Y * arc;
        t.rotation = Quat::from_rotation_z(k * 5.0) * Quat::from_rotation_x(k * 3.0);
        t.scale = Vec3::splat(0.5 * (1.0 - 0.4 * k));
        if k >= 1.0 {
            commands.entity(e).despawn();
        }
    }

    let s = purse.coins.to_string();
    if coin_text.0 != s {
        coin_text.0 = s;
    }
    let (mut gt, mut gc, mut gn) = gain.into_inner();
    if let Some((n, age)) = state.last.as_mut() {
        *age += dt;
        let a = (1.0 - (*age - 1.2) / 0.6).clamp(0.0, 1.0);
        gt.0 = format!("+{n}");
        gc.0 = Color::srgba(1.0, 0.88, 0.45, a);
        gn.margin.bottom = px((*age * 14.0).min(14.0));
        if a <= 0.0 {
            state.last = None;
        }
    } else if !gt.0.is_empty() {
        gt.0.clear();
    }
}

pub struct DepositPlugin;

impl Plugin for DepositPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<Purse>().init_resource::<DepositBox>().add_systems(Startup, setup).add_systems(Update, animate);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sells_the_crop_in_hand_or_else_every_crop() {
        let mut inv = Inventory::default();
        inv.add(Item::Hoe, 1);
        inv.add(Item::Produce(Crop::Radish), 3);
        inv.add(Item::Produce(Crop::Pumpkin), 2);
        inv.add(Item::Seeds(Crop::Radish), 5);

        // hoe in hand: everything grown goes
        let q = quote(&inv).unwrap();
        assert_eq!(q, Sale { count: 5, coins: 3 * 6 + 2 * 25, item: None });

        // radishes in hand: just those
        inv.selected = 1;
        let (sale, _) = sell(&mut inv).unwrap();
        assert_eq!(sale, Sale { count: 3, coins: 18, item: Some(Item::Produce(Crop::Radish)) });
        assert_eq!(inv.count(Item::Produce(Crop::Radish)), 0);
        assert_eq!(inv.count(Item::Produce(Crop::Pumpkin)), 2);
        assert_eq!(inv.count(Item::Seeds(Crop::Radish)), 5);

        inv.selected = 0;
        sell(&mut inv).unwrap();
        assert!(quote(&inv).is_none());
        assert_eq!(inv.count(Item::Hoe), 1);
    }

    #[test]
    fn box_stands_clear_of_the_house_and_its_steps() {
        for vx in BOX_VX.0 - 1..=BOX_VX.1 + 1 {
            for vz in BOX_VZ.0 - 1..=BOX_VZ.1 + 1 {
                let p = Vec2::new((vx as f32 + 0.5) * VOX, (vz as f32 + 0.5) * VOX);
                assert!(!crate::house::under_house(p), "box overlaps the house at {p}");
            }
        }
    }
}
