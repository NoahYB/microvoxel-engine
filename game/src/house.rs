//! The old Pennsylvania farmhouse on the north side of the yard: one story,
//! coursed fieldstone walls, a low tin-roofed front porch looking out across
//! the garden toward the great oak, and a wide-open vaulted hall inside.
//!
//! The model itself comes from Blender (`assets/farmhouse/farmhouse.glb`);
//! the boxes here keep the player on its floorboards, steps and porch, out of
//! its walls, and tell the ground and hands where the house stands.

use std::sync::OnceLock;

use bevy::prelude::*;

use crate::catalog::removed;
use crate::terrain;

/// Where the farmhouse's local origin sits in the world.
pub const HOUSE_ORIGIN: Vec3 = Vec3::new(-8.5, 0.25, -16.3);

/// Local architectural dimensions (matching `blender/farmhouse.py`).
pub const HX: f32 = 7.00;
pub const HZ: f32 = 4.30;
pub const WALL_T: f32 = 0.48;
pub const IX: f32 = HX - WALL_T;
pub const IZ: f32 = HZ - WALL_T;

pub const Y_PORCH: f32 = 0.26;
pub const Y_FLOOR: f32 = 0.34;
pub const Y_EAVE: f32 = 3.30;

pub const PORCH_X: f32 = 6.60;
pub const PORCH_Z1: f32 = 6.70;

/// How high a step the player walks up effortlessly, and their body radius.
pub const STEP: f32 = 0.45;
const BODY: f32 = 0.28;
const TALL: f32 = 1.75;

/// Where the upright piano sits on the farmhouse floor, facing +Z (south).
pub const PIANO_ORIGIN: Vec3 = Vec3::new(
    HOUSE_ORIGIN.x + 2.00,
    HOUSE_ORIGIN.y + Y_FLOOR,
    HOUSE_ORIGIN.z - 3.32,
);

#[derive(Clone, Copy, Debug)]
pub struct Aabb {
    pub min: Vec3,
    pub max: Vec3,
}

impl Aabb {
    pub fn new(a: Vec3, b: Vec3) -> Self {
        Aabb { min: a.min(b), max: a.max(b) }
    }

    fn ray_hit(&self, o: Vec3, d: Vec3, reach: f32) -> Option<f32> {
        let inv = Vec3::new(
            if d.x.abs() > 1e-6 { 1.0 / d.x } else { f32::INFINITY.copysign(d.x) },
            if d.y.abs() > 1e-6 { 1.0 / d.y } else { f32::INFINITY.copysign(d.y) },
            if d.z.abs() > 1e-6 { 1.0 / d.z } else { f32::INFINITY.copysign(d.z) },
        );
        let t0 = (self.min - o) * inv;
        let t1 = (self.max - o) * inv;
        let near = t0.min(t1).max_element();
        let far = t0.max(t1).min_element();
        (near <= far && far > 0.0 && near < reach).then_some(near.max(0.0))
    }
}

pub struct HouseCollision {
    pub solids: Vec<Aabb>,
    /// Floor and porch slabs items can be set down onto (and that block digging beneath).
    pub floors: Vec<Aabb>,
}

pub fn collision() -> &'static HouseCollision {
    static COL: OnceLock<HouseCollision> = OnceLock::new();
    COL.get_or_init(build_collision)
}

fn local_box(x0: f32, y0: f32, z0: f32, x1: f32, y1: f32, z1: f32) -> Aabb {
    Aabb::new(HOUSE_ORIGIN + Vec3::new(x0, y0, z0), HOUSE_ORIGIN + Vec3::new(x1, y1, z1))
}

fn build_collision() -> HouseCollision {
    if removed("farmhouse") {
        return HouseCollision { solids: vec![], floors: vec![] };
    }
    let mut solids = vec![];
    let mut floors = vec![];

    // 1. Walkable slabs: interior oak floor, front porch deck, and stone steps
    let main_floor = local_box(-HX + 0.12, -0.80, -HZ + 0.12, HX - 0.12, Y_FLOOR, HZ - 0.12);
    let porch_deck = local_box(-PORCH_X, -0.80, HZ - 0.12, PORCH_X, Y_PORCH, PORCH_Z1);
    // Front stone porch steps (aligned with South front door lx in [-0.05, +1.35])
    let south_steps = local_box(-0.56, -0.60, PORCH_Z1, 1.65, 0.13, 7.48);
    // East track-side stone steps (aligned with East door lz in [+0.35, +1.65])
    let east_step_hi = local_box(HX - 0.05, -0.60, 0.22, 7.66, 0.20, 1.78);
    let east_step_lo = local_box(7.50, -0.68, 0.28, 8.13, 0.06, 1.72);
    // Raised flagstone hearth apron inside West end
    let hearth_apron = local_box(-IX, Y_FLOOR - 0.05, -1.80, -5.00, Y_FLOOR + 0.075, 1.80);

    for f in [main_floor, porch_deck, south_steps, east_step_hi, east_step_lo, hearth_apron] {
        solids.push(f);
        floors.push(f);
    }

    // 2. Four thick exterior fieldstone walls, split around the two open doorways:
    // South front wall (lz in [IZ, HZ] = [3.82, 4.30]), Front Door opening lx in [-0.05, +1.35]
    solids.push(local_box(-HX, -0.80, IZ, -0.05, Y_EAVE, HZ));
    solids.push(local_box(1.35, -0.80, IZ, HX, Y_EAVE, HZ));
    // North back wall (lz in [-HZ, -IZ] = [-4.30, -3.82]), no ground-level doors
    solids.push(local_box(-HX, -0.80, -HZ, HX, Y_EAVE, -IZ));
    // East gable wall (lx in [IX, HX] = [6.52, 7.00]), East Door opening lz in [+0.35, +1.65]
    solids.push(local_box(IX, -0.80, -HZ, HX, Y_EAVE + 1.5, 0.35));
    solids.push(local_box(IX, -0.80, 1.65, HX, Y_EAVE + 1.5, HZ));
    // West gable wall & exterior chimney stack
    solids.push(local_box(-HX, -0.80, -HZ, -IX, Y_EAVE + 1.8, HZ));
    solids.push(local_box(-7.58, -0.80, -1.18, -HX, 6.45, 1.18));

    // Swung-open wooden doors (so you don't clip through their open leaves)
    // Front door swung inward on West jamb (lx ~ -0.25..0.02, lz ~ 2.55..3.82)
    solids.push(local_box(-0.28, Y_FLOOR, 2.58, 0.02, 2.50, IZ));
    // East door swung outward on North jamb (lx ~ 7.00..8.15, lz ~ 0.00..0.38)
    solids.push(local_box(HX, 0.0, -0.02, 8.18, 2.45, 0.34));

    // 3. Porch posts along the front edge (lz ~ 6.54)
    for px in [-6.35, -3.90, -0.65, 1.95, 4.30, 6.35] {
        solids.push(local_box(px - 0.09, Y_PORCH, 6.45, px + 0.09, 2.35, 6.63));
    }

    // 4. Interior walk-in fireplace masonry, settle bench, corner crate, and the upright piano!
    // Fireplace mass
    solids.push(local_box(-IX, Y_FLOOR, -1.58, -5.52, 4.50, 1.58));
    // South-West wooden settle bench (Blender bx=-3.55, by=-3.36 -> Bevy lx=-3.55, lz=+3.36)
    solids.push(local_box(-4.48, Y_FLOOR, 3.14, -2.62, Y_FLOOR + 0.85, 3.58));
    // South-East corner crate & boards (Blender bx=5.92, by=-3.32 -> Bevy lx=5.92, lz=+3.32)
    solids.push(local_box(5.55, Y_FLOOR, 3.00, IX, Y_FLOOR + 0.90, IZ));

    // Upright piano body (stops player right at comfortable playing distance in front of the keybed!)
    solids.push(Aabb::new(
        PIANO_ORIGIN + Vec3::new(-0.74, 0.0, -0.32),
        PIANO_ORIGIN + Vec3::new(0.74, 1.28, 0.23),
    ));
    // Slid-aside wooden piano bench (to the left-front of the piano, clear of the keyboard center)
    let bench_c = PIANO_ORIGIN + Vec3::new(-1.08, 0.0, 0.68);
    solids.push(Aabb::new(bench_c + Vec3::new(-0.36, 0.0, -0.22), bench_c + Vec3::new(0.36, 0.49, 0.22)));

    HouseCollision { solids, floors }
}

/// World-space floor height inside the farmhouse.
pub fn interior_floor_y() -> f32 {
    HOUSE_ORIGIN.y + Y_FLOOR
}

/// World-space porch deck height.
pub fn porch_floor_y() -> f32 {
    HOUSE_ORIGIN.y + Y_PORCH
}

/// The highest solid surface underfoot at `p` that the player can step onto from `feet`.
pub fn floor_at(p: Vec2, feet: f32) -> f32 {
    let mut g = terrain::height(p);
    for s in &collision().solids {
        if s.max.y <= feet + STEP && p.x > s.min.x - 0.12 && p.x < s.max.x + 0.12 && p.y > s.min.z - 0.12 && p.y < s.max.z + 0.12 {
            g = g.max(s.max.y);
        }
    }
    g
}

/// Push a walking player (`BODY` radius) out of walls and furniture they bump into.
pub fn push_out(mut p: Vec2, feet: f32) -> Vec2 {
    let solids = &collision().solids;
    for _ in 0..3 {
        for s in solids {
            if s.max.y <= feet + STEP || s.min.y >= feet + TALL {
                continue;
            }
            let lo = s.min.xz() - BODY;
            let hi = s.max.xz() + BODY;
            if p.x <= lo.x || p.x >= hi.x || p.y <= lo.y || p.y >= hi.y {
                continue;
            }
            let pushes = [
                (p.x - lo.x, Vec2::new(lo.x, p.y)),
                (hi.x - p.x, Vec2::new(hi.x, p.y)),
                (p.y - lo.y, Vec2::new(p.x, lo.y)),
                (hi.y - p.y, Vec2::new(p.x, hi.y)),
            ];
            p = pushes.iter().min_by(|a, b| a.0.total_cmp(&b.0)).unwrap().1;
        }
    }
    p
}

/// Is `p` (x, z) covered by the farmhouse, porch, steps, or chimney (no grass or digging there)?
pub fn under_house(p: Vec2) -> bool {
    let rel = p - HOUSE_ORIGIN.xz();
    let in_main = rel.x >= -7.65 && rel.x <= 7.15 && rel.y >= -4.45 && rel.y <= 4.45;
    let in_porch = rel.x >= -PORCH_X - 0.15 && rel.x <= PORCH_X + 0.15 && rel.y >= 4.20 && rel.y <= PORCH_Z1 + 0.15;
    let in_s_steps = rel.x >= -0.70 && rel.x <= 1.80 && rel.y >= PORCH_Z1 && rel.y <= 7.60;
    let in_e_steps = rel.x >= 7.00 && rel.x <= 8.25 && rel.y >= 0.15 && rel.y <= 1.90;
    (in_main || in_porch || in_s_steps || in_e_steps) && !removed("farmhouse")
}

/// Ray hit against farmhouse floors, porch, steps, or walls (within `reach`).
/// Returns `(distance, is_horizontal_floor_surface)`.
pub fn ray_hit(o: Vec3, d: Vec3, reach: f32) -> Option<(f32, bool)> {
    let col = collision();
    let mut best: Option<(f32, bool)> = None;
    for f in &col.floors {
        if let Some(t) = f.ray_hit(o, d, reach) {
            let hit = o + d * t;
            let on_top = (hit.y - f.max.y).abs() < 0.04;
            if best.is_none_or(|(bt, _)| t < bt) {
                best = Some((t, on_top));
            }
        }
    }
    for s in &col.solids {
        if let Some(t) = s.ray_hit(o, d, reach) {
            if best.is_none_or(|(bt, _)| t < bt - 1e-4) {
                best = Some((t, false));
            }
        }
    }
    best
}

fn spawn_house(mut commands: Commands, asset_server: Res<AssetServer>) {
    commands.spawn((
        WorldAssetRoot(asset_server.load(GltfAssetLabel::Scene(0).from_asset("farmhouse/farmhouse.glb"))),
        Transform::from_translation(HOUSE_ORIGIN),
    ));

    // Soft bounced daylight inside the vaulted open hall so the timber trusses,
    // stone hearth, and antique piano keys read warmly against the bright sky exposure.
    for (local_pos, lumens, color, range) in [
        // Warm bounced skylight & north-window fill above the upright piano
        (Vec3::new(2.0, 2.55, -1.85), 115_000.0, Color::srgb(1.0, 0.95, 0.86), 11.0),
        // Soft central hall & hearth bounced daylight
        (Vec3::new(-2.4, 2.85, 0.15), 110_000.0, Color::srgb(1.0, 0.93, 0.83), 13.0),
        // Gentle fill under the deep south porch roof
        (Vec3::new(0.4, 2.15, 5.45), 55_000.0, Color::srgb(0.96, 0.95, 0.90), 9.0),
    ] {
        commands.spawn((
            PointLight {
                intensity: lumens,
                color,
                range,
                radius: 0.65,
                shadow_maps_enabled: false,
                ..default()
            },
            Transform::from_translation(HOUSE_ORIGIN + local_pos),
        ));
    }
}

pub struct HousePlugin;

impl Plugin for HousePlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(Startup, spawn_house);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn walk_path(pts: &[Vec2]) -> (Vec2, f32) {
        let mut p = pts[0];
        let mut feet = terrain::height(p);
        for w in pts.windows(2) {
            let steps = ((w[1] - w[0]).length() / 0.05).ceil() as usize;
            for _ in 0..steps {
                let to = w[1] - p;
                let step = to.normalize_or_zero() * to.length().min(0.05);
                p = push_out(p + step, feet);
                let target = floor_at(p, feet);
                feet += (target - feet) * 0.6;
            }
        }
        (p, feet)
    }

    #[test]
    fn walk_from_yard_up_porch_through_front_door_to_piano() {
        // Start in the yard south of the porch steps, walk up onto the porch,
        // through the front doorway (world x ~ -7.85, z ~ -12.0), and up to the piano.
        let yard = Vec2::new(-7.85, -7.5);
        let porch = Vec2::new(-7.85, -10.6);
        let inside = Vec2::new(-7.85, -14.5);
        let by_piano = Vec2::new(PIANO_ORIGIN.x, PIANO_ORIGIN.z + 0.75);

        let (p_porch, feet_porch) = walk_path(&[yard, porch]);
        assert!(p_porch.distance(porch) < 0.08, "stuck climbing porch steps at {p_porch}");
        assert!((feet_porch - porch_floor_y()).abs() < 0.03, "porch feet={feet_porch}");

        let (p_piano, feet_in) = walk_path(&[yard, porch, inside, by_piano]);
        assert!(p_piano.distance(by_piano) < 0.08, "stuck walking to piano at {p_piano}");
        assert!((feet_in - interior_floor_y()).abs() < 0.03, "interior feet={feet_in}");
    }

    #[test]
    fn walk_in_and_out_east_track_door() {
        let east_yard = Vec2::new(0.8, -15.3);
        let inside_east = Vec2::new(-3.5, -15.3);
        let (p, feet) = walk_path(&[east_yard, inside_east]);
        assert!(p.distance(inside_east) < 0.08, "stuck at east doorway: {p}");
        assert!((feet - interior_floor_y()).abs() < 0.03);
    }

    #[test]
    fn stone_walls_and_piano_stop_walking_through() {
        // Walk straight north at solid South wall east of the front door (world x = -4.5)
        let (p_wall, _) = walk_path(&[Vec2::new(-4.5, -10.5), Vec2::new(-4.5, -15.0)]);
        assert!(p_wall.y > -12.1, "walked through south stone wall to {p_wall}");

        // Inside the house, walk straight north into the piano center
        let start_in = Vec2::new(PIANO_ORIGIN.x, PIANO_ORIGIN.z + 1.4);
        let mut p = start_in;
        let mut feet = interior_floor_y();
        for _ in 0..50 {
            p = push_out(p + Vec2::new(0.0, -0.04), feet);
            feet = floor_at(p, feet);
        }
        assert!(
            p.y >= PIANO_ORIGIN.z + 0.23 + BODY - 0.01,
            "walked inside piano cabinet at {p}"
        );
    }
}
