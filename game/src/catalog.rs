//! The catalogue of everything in the game you can see or hear, and the list of
//! what's been taken out of it.
//!
//! - `removed(id)`: is this thing listed in `removed.txt` (beside `map.txt`)? The
//!   places that build or spawn things ask before they do. The file is read once,
//!   at start, so a change shows the next time the game is run; no rebuild needed.
//! - `VILLAGE_ASSETS=<dir>` writes the whole catalogue there (`assets.json` and the
//!   real meshes) and quits, without a window. The asset viewer
//!   (`village/asset_viewer`) shows it and edits `removed.txt`.
//!
//! Adding something to the game? Give it an entry in `entries()`, and ask
//! `removed("its_id")` where it's spawned.

use std::collections::HashSet;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering};

use bevy::mesh::{Indices, VertexAttributeValues};
use bevy::prelude::*;

use crate::crops::Crop;
use crate::items::Item;
use crate::trees::{TreeKind, VoxelTree};
use crate::voxel::{CHUNK_M, CS_I, Chunk, Mat, VOX, VoxelWorld};
use crate::voxel_mesh::MiniVoxelBuilder;
use crate::{character, crops, deposit, dream, farm, forest, hands, hermit, inventory_ui, items, life, map, piano, terrain, voxel_mesh, voxel_world, wildlife};

// ---------------------------------------------------------------------------
// What's been taken out
// ---------------------------------------------------------------------------

/// Things that can't stand without another: take out the second, and the first goes too.
const NEEDS: [(&str, &str); 14] = [
    ("piano", "farmhouse"),
    ("rag_rug", "farmhouse"),
    ("settle_bench", "farmhouse"),
    ("crate_boards", "farmhouse"),
    ("flower_boxes", "farmhouse"),
    ("house_lamps", "farmhouse"),
    ("chimney_smoke", "farmhouse"),
    ("robin", "yard_fence"),
    ("falling_leaves", "tree_oak"),
    ("honey_pot", "trade_crate"),
    ("sword_glint", "old_sword"),
    ("duckling", "duck"),
    ("lotus", "lily_pads"),
    ("plant_sparkles", "wild_plants"),
];

fn removed_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("removed.txt")
}

/// One id to a line; `#` starts a comment.
fn parse(text: &str) -> HashSet<String> {
    let mut out: HashSet<String> =
        text.lines().map(|l| l.split('#').next().unwrap_or("").trim()).filter(|l| !l.is_empty()).map(String::from).collect();
    for (id, needs) in NEEDS {
        if out.contains(needs) {
            out.insert(id.into());
        }
    }
    out
}

/// Has this been taken out of the game?
pub fn removed(id: &str) -> bool {
    static REMOVED: OnceLock<HashSet<String>> = OnceLock::new();
    REMOVED
        .get_or_init(|| {
            // the tests check the whole game, and the catalogue shows it
            if cfg!(test) || export_dir().is_some() {
                return HashSet::new();
            }
            parse(&std::fs::read_to_string(removed_path()).unwrap_or_default())
        })
        .contains(id)
}

// ---------------------------------------------------------------------------
// Ground cover: what grows voxel by voxel over the land. One bit each, so that
// a chunk can ask once and then test cheaply for every voxel.
// ---------------------------------------------------------------------------

// the eight meadow flowers are bits 0..8
pub const GRASS: u32 = 1 << 8;
pub const HEATHER: u32 = 1 << 9;
pub const BRACKEN: u32 = 1 << 10;
pub const CLOVER: u32 = 1 << 11;
pub const DAISY: u32 = 1 << 12;
pub const CATTAIL: u32 = 1 << 13;
pub const LILY: u32 = 1 << 14;
pub const LOTUS: u32 = 1 << 15;
pub const FERN: u32 = 1 << 16;
pub const MOSS: u32 = 1 << 17;
pub const TOADSTOOL: u32 = 1 << 18;
pub const MUSHROOM: u32 = 1 << 19;
pub const ANEMONE: u32 = 1 << 20;
pub const WOOD_BLUEBELL: u32 = 1 << 21;
pub const LITTER: u32 = 1 << 22;
pub const PEBBLE: u32 = 1 << 23;

/// (id, name, what it is), in the order of the bits above.
const COVER: [(&str, &str, &str); 24] = [
    ("flower_poppy", "Scarlet poppies", "Meadow flower, growing in drifts"),
    ("flower_buttercup", "Buttercups", "Meadow flower, growing in drifts"),
    ("flower_rose", "Wild rose flowers", "Magenta meadow flower, growing in drifts"),
    ("flower_lavender", "Meadow lavender", "Meadow flower, growing in drifts"),
    ("flower_cornflower", "Cornflowers", "Blue meadow flower, growing in drifts"),
    ("flower_marigold", "Marigolds", "Orange meadow flower, growing in drifts"),
    ("flower_daisy", "Tall daisies", "Cream meadow flower, growing in drifts"),
    ("flower_coral", "Coral flowers", "Coral-peach meadow flower, growing in drifts"),
    ("grass_tufts", "Grass tufts", "The blades standing up from the turf, everywhere but the hills"),
    ("heather", "Heather sprigs", "Purple sprigs high on the hills"),
    ("bracken", "Bracken", "Green and bronze fronds on the hills"),
    ("clover_heads", "Clover heads", "White and pink dots in the clover patches"),
    ("lawn_daisies", "Lawn daisies", "Small daisies on the mown yard"),
    ("cattails", "Cattails", "Reeds along the riverbank"),
    ("lily_pads", "Lily pads", "Floating pads at the river's calm edges"),
    ("lotus", "Lotus blossoms", "Pink and ivory blooms among the lily pads"),
    ("ferns", "Ferns", "Undergrowth in the eastern woods"),
    ("wood_sorrel", "Moss & sorrel", "Low green growth on the woodland floor"),
    ("toadstools", "Red toadstools", "Under trees and in the woods"),
    ("mushrooms", "Pale & golden mushrooms", "Under trees and in the woods"),
    ("anemones", "Wood anemones", "Pale flowers in the woods"),
    ("wood_bluebells", "Woodland bluebells", "Blue flowers in the woods"),
    ("leaf_litter", "Fallen leaves", "Umber, rust and gold leaves over the woodland floor"),
    ("pebbles", "Pebbles", "Single stones on bare earth"),
];

/// While exporting: the cover to leave out, in place of what `removed.txt` says.
static COVER_OFF: AtomicU32 = AtomicU32::new(0);

/// The ground cover not to grow, as bits.
pub fn cover_off() -> u32 {
    static OFF: OnceLock<u32> = OnceLock::new();
    let off = *OFF.get_or_init(|| COVER.iter().enumerate().map(|(i, c)| (removed(c.0) as u32) << i).sum());
    off | COVER_OFF.load(Ordering::Relaxed)
}

// ---------------------------------------------------------------------------
// The catalogue
// ---------------------------------------------------------------------------

pub fn export_dir() -> Option<String> {
    std::env::var("VILLAGE_ASSETS").ok()
}

/// One mesh of a part: where it sits, and the colour its material gives it.
type Piece = (Mesh, Transform, LinearRgba);

enum Look {
    Model(Vec<Piece>),
    /// 16 x 16, RGBA
    Icon(Vec<u8>),
    /// mono samples
    Sound(Vec<f32>, u32),
}

struct Part {
    name: String,
    look: Look,
}

struct Entry {
    id: String,
    name: String,
    group: &'static str,
    about: String,
    /// where in game/src it's made
    source: &'static str,
    /// how many there are in the world, if that's a number worth knowing
    count: Option<usize>,
    /// false: the game can't run without it, so it's here to be looked at and commented on
    removable: bool,
    /// what else changes when it's taken out
    effect: &'static str,
    /// names of the `VILLAGE_SHOTS` views it can be seen in
    views: &'static [&'static str],
    parts: Vec<Part>,
}

fn model(name: impl Into<String>, pieces: Vec<Piece>) -> Part {
    Part { name: name.into(), look: Look::Model(pieces) }
}

/// A mesh that carries its own colours.
fn plain(name: impl Into<String>, mesh: Mesh) -> Part {
    model(name, vec![(mesh, Transform::IDENTITY, LinearRgba::WHITE)])
}

fn icon(name: impl Into<String>, image: Image) -> Part {
    Part { name: name.into(), look: Look::Icon(image.data.unwrap_or_default()) }
}

/// World voxels as one mesh, standing on the origin.
fn voxels(name: impl Into<String>, vox: &[(IVec3, Vec3)]) -> Part {
    let mut lo = IVec3::MAX;
    let mut hi = IVec3::MIN;
    for (v, _) in vox {
        lo = lo.min(*v);
        hi = hi.max(*v);
    }
    let mid = IVec3::new((lo.x + hi.x) / 2, lo.y, (lo.z + hi.z) / 2);
    let mut b = MiniVoxelBuilder::new(VOX);
    for (v, c) in vox {
        b.set(*v - mid, *c);
    }
    plain(name, b.build())
}

/// A tree standing on the origin. Its leaves come in blocks two voxels wide, so they're
/// drawn as blocks: the same shape as one by one, at a quarter of the size.
fn tree(name: impl Into<String>, t: &VoxelTree) -> Part {
    let mut leaf_lo = IVec3::MAX;
    let mut lo = IVec3::MAX;
    let mut hi = IVec3::MIN;
    for (v, m, _) in &t.voxels {
        lo = lo.min(*v);
        hi = hi.max(*v);
        if *m == Mat::Leaf {
            leaf_lo = leaf_lo.min(*v);
        }
    }
    let mid = IVec3::new((lo.x + hi.x) / 2, lo.y, (lo.z + hi.z) / 2);
    let mut wood = MiniVoxelBuilder::new(VOX);
    let mut leaves = MiniVoxelBuilder::new(VOX * 2.0);
    for (v, m, c) in &t.voxels {
        if *m == Mat::Leaf {
            leaves.voxels.entry((*v - leaf_lo).div_euclid(IVec3::splat(2))).or_insert(*c);
        } else {
            wood.set(*v - mid, *c);
        }
    }
    let at = Transform::from_translation((leaf_lo - mid).as_vec3() * VOX);
    model(name, vec![(wood.build(), Transform::IDENTITY, LinearRgba::WHITE), (leaves.build(), at, LinearRgba::WHITE)])
}

fn stamped(id: &str) -> Vec<(IVec3, Vec3)> {
    voxel_world::stamp_alone(id).into_iter().map(|(v, x)| (v, x.linear_rgb())).collect()
}

fn srgb(c: (f32, f32, f32)) -> LinearRgba {
    Color::srgb(c.0, c.1, c.2).to_linear()
}

/// Two flat wings held half-raised.
fn pair(l: Mesh, r: Mesh, lift: f32, c: LinearRgba) -> Vec<Piece> {
    vec![(l, Transform::from_rotation(Quat::from_rotation_z(-lift)), c), (r, Transform::from_rotation(Quat::from_rotation_z(lift)), c)]
}

fn entries() -> Vec<Entry> {
    let mut out: Vec<Entry> = vec![];
    let mut add = |id: &str, name: &str, group: &'static str, about: &str, source: &'static str, count: Option<usize>, effect: &'static str, views: &'static [&'static str], parts: Vec<Part>| {
        out.push(Entry { id: id.into(), name: name.into(), group, about: about.into(), source, count, removable: true, effect, views, parts });
    };
    let farm = farm::farm();

    // --- people and animals
    let g = "People & animals";
    add("hermit", "Bramble the hermit", g, "The trader in the bear suit, by the yard gate", "hermit.rs", Some(1), "Nobody to buy tools and seeds from. His camp stays unless you remove it too.", &["hermit"], vec![model("Bramble", hermit::catalogue_figure())]);
    add("rabbit", "Rabbit", g, "Grazes on the lawn and bolts when you come close", "life.rs", Some(life::RABBITS.len()), "", &["rabbits"], vec![plain("Rabbit", life::rabbit_mesh())]);
    add("duck", "Mallard hen", g, "Leads her brood along the river", "life.rs", Some(1), "Her ducklings go too.", &["ducks"], vec![plain("Hen", life::duck_mesh(false))]);
    add("duckling", "Duckling", g, "Follows the hen", "life.rs", Some(4), "", &["ducks"], vec![plain("Duckling", life::duck_mesh(true))]);
    let wing_at = |s: f32| Transform::from_xyz(0.03 * s, 0.12, 0.0);
    add("robin", "Robin", g, "Sits on the fence and bursts up as you pass", "life.rs", Some(life::perches().len()), "", &["robins"], vec![
        plain("Perched", life::robin_mesh()),
        model("Wings out", vec![(life::robin_mesh(), Transform::IDENTITY, LinearRgba::WHITE), (life::wing_mesh(-1), wing_at(-1.0), LinearRgba::WHITE), (life::wing_mesh(1), wing_at(1.0), LinearRgba::WHITE)]),
    ]);
    add("butterfly", "Butterflies", g, "Flutter over the flowers, in five colours", "wildlife.rs", Some(14), "", &["flowers"], wildlife::BUTTERFLIES.iter().map(|&(n, r, gr, b)| model(n, pair(wildlife::wing_mesh(-1.0, 0.095, 0.11), wildlife::wing_mesh(1.0, 0.095, 0.11), 0.5, srgb((r, gr, b))))).collect());
    add("swallow", "Swallows", g, "One loose flock wheeling over the valley", "wildlife.rs", Some(13), "", &["glen"], wildlife::SWALLOWS.iter().map(|&(n, r, gr, b)| model(n, pair(wildlife::bird_wing_mesh(-1.0), wildlife::bird_wing_mesh(1.0), 0.25, srgb((r, gr, b))))).collect());
    add("dragonfly", "Dragonflies", g, "Skim over the river", "wildlife.rs", Some(14), "", &["river"], wildlife::DRAGONFLIES.iter().map(|&(n, r, gr, b)| model(n, vec![(wildlife::dragonfly_mesh(), Transform::IDENTITY, srgb((r, gr, b)))])).collect());

    // --- crops
    let g = "Crops";
    let spots = crops::wild_plant_spots();
    for crop in Crop::ALL {
        let mut parts: Vec<Part> = (0..4).map(|s| plain(["Sprout", "Young plant", "Nearly ripe", "Ripe"][s], crops::plant_mesh(crop, s))).collect();
        for (n, item) in [("Harvested", Item::Produce(crop)), ("Seed pouch", Item::Seeds(crop))] {
            parts.push(plain(n, items::item_mesh(item)));
        }
        parts.push(icon("Harvest icon", inventory_ui::icon_image(Item::Produce(crop))));
        parts.push(icon("Seed icon", inventory_ui::icon_image(Item::Seeds(crop))));
        let wild = spots.iter().filter(|s| s.0 == crop).count();
        let about = if wild > 0 { "Grown from seed on the farm, and found wild across the valley" } else { "Grown from seed on the farm" };
        add(crop.asset_id(), crop.name(), g, about, "crops.rs, items.rs, inventory_ui.rs", (wild > 0).then_some(wild), "Its seeds, wild plants, harvest and shop listing all go.", &["plot"], parts);
    }
    add("wild_plants", "Wild crop plants", g, "All the forageable plants dotted across the valley", "crops.rs", Some(spots.len()), "The crops can still be grown from bought seed.", &["meadow"], [Crop::Poppy, Crop::Lavender, Crop::Strawberry, Crop::Bluebell, Crop::Pumpkin].map(|c| plain(c.name(), crops::plant_mesh(c, 3))).into());

    // --- tools
    let g = "Tools & items";
    for (item, about, effect, views) in [
        (Item::Hoe, "Tills the ground for planting", "You can't till new ground without it.", &["table"][..]),
        (Item::Shovel, "Digs earth and gathers dirt", "", &["table"][..]),
        (Item::Pickaxe, "Breaks stone and masonry", "", &["table"][..]),
        (Item::WaterBucket, "Pours flowing water", "", &["table"][..]),
        (Item::Dirt, "Dug-up earth you can pour out again", "Digging no longer gives you any dirt to place.", &[][..]),
        (Item::Sword, "Lies in the moss deep in the woods", "Its glint goes too.", &["sword"][..]),
    ] {
        add(item.asset_id(), item.name(), g, about, "items.rs, inventory_ui.rs", None, effect, views, vec![plain("Model", items::item_mesh(item)), icon("Icon", inventory_ui::icon_image(item))]);
    }

    // --- buildings and furniture
    let g = "Buildings & furniture";
    let house = stamped("farmhouse");
    let cut = ((crate::house::HOUSE_ORIGIN.y + crate::house::Y_EAVE - 0.5) / VOX) as i32;
    let open: Vec<_> = house.iter().copied().filter(|(v, _)| v.y < cut).collect();
    add("farmhouse", "Farmhouse", g, "The old plastered farmhouse with its tin roof and porch", "voxel_world.rs, house.rs", Some(1), "Everything in and on it goes too: piano, rug, bench, crate, flower boxes, lamps and chimney smoke.", &["house", "interior"], vec![voxels("Outside", &house), voxels("Roof lifted off", &open)]);
    let po = crate::house::PIANO_ORIGIN;
    let mut body = MiniVoxelBuilder::new(VOX);
    for (v, c) in stamped("piano") {
        body.set(v, c);
    }
    let mut pieces = piano::catalogue_keys();
    pieces.push((body.build(), Transform::IDENTITY, LinearRgba::WHITE));
    for p in &mut pieces {
        p.1.translation -= Vec3::new(po.x, 0.625, po.z);
    }
    let mut parts = vec![model("Piano & bench", pieces)];
    for (n, midi) in [("Sound: low C", 36), ("Sound: middle C", 60), ("Sound: high C", 84)] {
        parts.push(Part { name: n.into(), look: Look::Sound(piano::catalogue_note(midi), piano::SAMPLE_RATE_HZ) });
    }
    add("piano", "Upright piano", g, "61 playable keys, in the farmhouse", "voxel_world.rs, piano.rs", Some(1), "", &["hall_piano", "piano"], parts);
    for (id, name, about, views) in [
        ("rag_rug", "Rag rug", "Striped rug on the farmhouse floor", &["interior"][..]),
        ("settle_bench", "Settle bench", "Wooden bench inside the farmhouse", &["interior"][..]),
        ("crate_boards", "Crate & leaning boards", "In the corner of the farmhouse", &[][..]),
        ("flower_boxes", "Window flower boxes", "Under the farmhouse's front windows", &["house"][..]),
    ] {
        add(id, name, g, about, "voxel_world.rs", None, "", views, vec![voxels(name, &stamped(id))]);
    }
    add("table", "Trestle table", g, "Holds the starting tools and seeds in the yard", "voxel_world.rs, items.rs", Some(1), "What was on it lies on the grass instead.", &["table"], vec![voxels("Table", &stamped("table"))]);
    let base = Vec3::new(deposit::BOX_VX.0 as f32 * VOX, deposit::body_top(), deposit::BOX_VZ.0 as f32 * VOX);
    let mut body = MiniVoxelBuilder::new(VOX);
    for (v, c) in stamped("deposit_box") {
        body.set(v, c);
    }
    let bx = |angle: f32| vec![(body.build(), Transform::from_translation(-base), LinearRgba::WHITE), (deposit::lid_mesh(), Transform::from_rotation(Quat::from_rotation_x(-angle)), LinearRgba::WHITE)];
    add("deposit_box", "Deposit box", g, "Where you sell what you've grown", "voxel_world.rs, deposit.rs", Some(1), "There's no other way to sell crops, so no way to earn coins.", &["deposit"], vec![model("Closed", bx(0.0)), model("Open", bx(1.15))]);
    let (fences, runs) = farm::fences();
    for (id, name, about, effect, views) in [
        ("yard_fence", "Yard fence & gate", "Plain white post-and-rail fence round the yard, with its gate standing open", "The robins that sit on it go too.", &["gate", "robins"][..]),
        ("paddock_fence", "Paddock fence", "The ruined fence round the paddock across the track (one stretch shown)", "", &["paddock"][..]),
        ("track_fence", "Track fence", "Along the north side of the track (one stretch shown)", "", &[][..]),
    ] {
        let run = runs.iter().find(|r| r.0 == id).unwrap().1.clone();
        let mut geo = fences.clone();
        geo.idx = geo.idx[run].to_vec();
        let vox: Vec<_> = voxel_world::stamp_fence(&geo).into_iter().map(|(v, x)| (v, x.linear_rgb())).collect();
        // the long ones: just their first dozen metres or so
        let x0 = vox.iter().map(|v| v.0.x).min().unwrap_or(0);
        let z0 = vox.iter().map(|v| v.0.z).min().unwrap_or(0);
        let vox: Vec<_> = if id == "yard_fence" { vox } else { vox.into_iter().filter(|(v, _)| v.x < x0 + 110 && v.z < z0 + 40).collect() };
        add(id, name, g, about, "farm.rs, voxel_world.rs", None, effect, views, vec![voxels(name, &vox)]);
    }
    add("jetty", "River jetty", g, "Weathered dock on the east bank", "voxel_world.rs", Some(1), "", &["river"], vec![voxels("Jetty", &stamped("jetty"))]);
    let camp = hermit::catalogue_camp();
    for ((id, name, about, effect), pieces) in [
        ("trade_crate", "Trading crate", "Bramble's counter, with his wares laid out on it", "The honey pot and the wares on it go too."),
        ("honey_pot", "Honey pot", "On Bramble's crate", ""),
        ("lean_to", "Patched lean-to", "Bramble's shelter", ""),
        ("lantern", "Lantern on a pole", "Glows by Bramble's camp, and lights it at night", ""),
    ].into_iter().zip(camp) {
        add(id, name, g, about, "hermit.rs", Some(1), effect, &["hermit"], vec![model(name, pieces)]);
    }

    // --- trees and bushes
    let g = "Trees, bushes & rocks";
    let placed: Vec<map::Kind> = farm.items.iter().chain(&farm.forest).map(|i| i.kind).collect();
    let arch = farm::species_voxel_archetypes();
    let grown: Vec<Vec<Part>> = std::thread::scope(|s| {
        let jobs: Vec<_> = TreeKind::ALL
            .iter()
            .map(|&tk| s.spawn(move || (0..farm::ARCHETYPES_PER_SPECIES).map(|v| tree(format!("Shape {}", v + 1), &arch[farm::archetype_index(tk, v as u32)])).collect()))
            .collect();
        jobs.into_iter().map(|j| j.join().unwrap()).collect()
    });
    for (tk, mut parts) in TreeKind::ALL.into_iter().zip(grown) {
        let n = placed.iter().filter(|k| k.tree_kind() == Some(tk)).count();
        // the ones placed by hand each grow from their own seed
        if tk == TreeKind::PastureOak {
            if let Some((_, t)) = farm.tree_voxels.first() {
                parts.insert(0, tree("The great oak behind the yard", t));
            }
        }
        let about = if n == 0 { "The game can grow it, but none are planted at the moment" } else { "Placed by hand and scattered through the valley and woods" };
        let effect = match tk {
            TreeKind::PastureOak => "The great oak behind the yard goes, and its falling leaves.",
            _ => "",
        };
        let views: &'static [&'static str] = match tk {
            TreeKind::PastureOak => &["oak", "under"],
            TreeKind::Willow => &["grove"],
            TreeKind::ScotsPine | TreeKind::Beech | TreeKind::ValleyElm => &["woods"],
            TreeKind::SilverBirch => &["woods_edge"],
            _ => &[],
        };
        add(&format!("tree_{}", tk.word()), tk.label(), g, about, "trees.rs", Some(n), effect, views, parts);
    }
    for (id, name) in [("shrub_rose", "Wild rose bush"), ("shrub_forsythia", "Forsythia bush"), ("shrub_lilac", "Lilac bush"), ("shrub_berry", "Crimson berry bush"), ("shrub_marigold", "Orange flowering bush"), ("shrub_hydrangea", "Blue hydrangea")] {
        let n = voxel_world::SHRUBS.iter().filter(|s| voxel_world::shrub_id(s.3) == id).count();
        add(id, name, g, "Flowering shrub round the yard, pasture and riverbank", "voxel_world.rs", Some(n), "", &["gate"], vec![voxels(name, &stamped(id))]);
    }
    add("mossy_logs", "Mossy fallen logs", g, "With orange shelf fungus", "voxel_world.rs", Some(3), "", &["under"], vec![voxels("Log", &stamped("mossy_logs"))]);
    let rocks = placed.iter().filter(|k| **k == map::Kind::Rock).count();
    let sizes = [("Small", 1.0_f32, 77002), ("Medium", 2.1, 77003), ("Large", 5.0, 952425)];
    add("boulder", "Mossy boulders", g, "Every rock in the valley, each lumpy in its own way", "voxel_world.rs", Some(rocks), "", &["bank", "hilltop"], sizes.map(|(n, size, seed)| {
        let vox: Vec<_> = voxel_world::stamp_rock(size, seed).into_iter().map(|(v, x)| (v, x.linear_rgb())).collect();
        voxels(n, &vox)
    }).into());

    // --- ground cover, each on a real piece of the land where most of it grows
    let patches = cover_patches();
    for ((i, (id, name, about)), pieces) in COVER.into_iter().enumerate().zip(patches) {
        let bit = 1u32 << i;
        let views: &'static [&'static str] = match bit {
            GRASS | CLOVER => &["meadow"],
            DAISY => &["rabbits"],
            HEATHER | BRACKEN => &["hilltop", "braes"],
            CATTAIL | LILY | LOTUS => &["river", "bank"],
            FERN | MOSS | TOADSTOOL | MUSHROOM | ANEMONE | WOOD_BLUEBELL | LITTER => &["woods"],
            PEBBLE => &[],
            _ => &["paddock", "meadow"],
        };
        let effect = if bit == GRASS { "Leaves flat green turf, much barer than now." } else if bit == LILY { "The lotus blossoms go too." } else { "" };
        add(id, name, "Ground cover", about, "voxel_world.rs", None, effect, views, pieces.map(|p| model("A 4 m patch", p)).into_iter().collect());
    }

    // --- light and effects
    let g = "Light & effects";
    add("chimney_smoke", "Chimney smoke", g, "Soft grey blocks leaning off the chimney", "life.rs", Some(life::SMOKE as usize), "", &["house"], vec![model("Puff", vec![(Cuboid::from_length(1.0).into(), Transform::IDENTITY, srgb((0.90, 0.89, 0.87)))])]);
    add("falling_leaves", "Falling leaves", g, "Come down now and then under the great oak", "life.rs", Some(life::LEAVES as usize), "", &["under"], life::LEAF_COLOURS.iter().zip(["Green leaf", "Gold leaf"]).map(|(&c, n)| model(n, vec![(Cuboid::new(0.11, 0.018, 0.075).into(), Transform::IDENTITY, srgb(c))])).collect());
    add("house_lamps", "Farmhouse lamps & hearth", g, "Warm lights in the hearth, hall and porch, brightest at night", "light.rs", Some(3), "", &["night_house"], vec![]);
    add("plant_sparkles", "Wild plant sparkles", g, "The glint that hovers over each wild crop plant", "crops.rs", Some(spots.len()), "Wild plants get harder to spot.", &["meadow"], vec![model("Sparkle", vec![(crops::wild_sparkle_mesh(), Transform::IDENTITY, srgb((1.0, 0.9, 0.55)))])]);
    add("sword_glint", "Sword glint", g, "The star of light that gives the old sword away", "forest.rs", Some(3), "The sword gets much harder to find.", &["sword"], vec![model("Star", vec![(forest::star_mesh(), Transform::IDENTITY, srgb((1.0, 0.95, 0.8)))])]);
    add("stardust", "Stardust motes", g, "Glowing specks floating round you (part of the Dream settings)", "dream.rs", Some(dream::MOTE_COUNT), "", &["night_oak"], dream::MOTES.iter().map(|&(n, r, gr, b)| {
        let k = r.max(gr).max(b);
        model(n, vec![(dream::octahedron_mesh(0.024), Transform::IDENTITY, LinearRgba::rgb(r / k, gr / k, b / k))])
    }).collect());
    add("sunbeams", "Sunbeams", g, "Shafts of light by the oak, yard and river (part of the Dream settings)", "dream.rs", Some(9), "", &["backlit"], vec![model("Shaft", vec![(dream::sunbeam_mesh(), Transform::from_scale(Vec3::new(2.2, 15.5, 2.2)), srgb((1.0, 0.92, 0.72)))])]);
    add("drifting_fluff", "Drifting fluff & petals", g, "Dandelion seed and petals on the wind (part of the Dream settings)", "dream.rs", Some(dream::FLUFF_COUNT), "", &["backlit"], dream::FLUFF.iter().map(|&(n, r, gr, b)| {
        let k = r.max(gr).max(b);
        model(n, vec![(dream::octahedron_mesh(0.038), Transform::IDENTITY, LinearRgba::rgb(r / k, gr / k, b / k))])
    }).collect());
    add("debris", "Digging & harvest debris", g, "Little cubes that fly up when you dig, sow, mine or harvest", "hands.rs", None, "", &[], hands::bits().iter().zip(["Soil", "Grass", "Seed", "Petals", "Stone"]).map(|(looks, n)| {
        let pieces = looks.iter().enumerate().map(|(i, &(scale, c))| {
            let mut b = MiniVoxelBuilder::new(scale);
            b.set(IVec3::ZERO, c);
            (b.build(), Transform::from_xyz(i as f32 * scale * 2.0, 0.0, 0.0), LinearRgba::WHITE)
        });
        model(n, pieces.collect())
    }).collect());

    // --- what the game can't do without
    let mut fixed = |id: &str, name: &str, group: &'static str, about: &str, source: &'static str, views: &'static [&'static str], parts: Vec<Part>| {
        out.push(Entry { id: id.into(), name: name.into(), group, about: about.into(), source, count: None, removable: false, effect: "", views, parts });
    };
    fixed("player", "You, the farmer", "People & animals", "Seen in third person (the menu's View setting)", "character.rs", &["character"], vec![model("Farmer", character::catalogue_figure())]);
    let g = "Land, water & sky";
    fixed("turf", "Turf", g, "The green ground itself, in its patches of clover, straw and mown lawn", "voxel_world.rs, terrain.rs", &["meadow", "aerial"], vec![]);
    fixed("hills", "Hills, crags & gorge", g, "The shape of the glen and its bare rock", "terrain.rs, voxel_world.rs", &["glen", "gorge", "north"], vec![]);
    fixed("track", "Dirt track & footpaths", g, "In from the east, and across the yard", "terrain.rs, voxel_world.rs", &["woods_edge", "gate"], vec![]);
    fixed("river", "River & loch", g, "Water, its bed and its banks", "terrain.rs, voxel_world.rs", &["river", "loch"], vec![]);
    fixed("woods", "The eastern woods", g, "Its floor, its darker light and its mist", "forest.rs", &["woods_edge", "woods"], vec![]);
    fixed("sky_day", "Day sky, sun & clouds", g, "", "sky.wesl, light.rs", &["glen", "loch"], vec![]);
    fixed("sky_sunset", "Sunset", g, "", "sky.wesl, light.rs", &["sunset_glen", "sunset_oak"], vec![]);
    fixed("sky_night", "Night sky, moon & stars", g, "", "sky.wesl, light.rs", &["night_glen", "night_oak"], vec![]);
    let g = "Screen & style";
    fixed("coin", "Coin", g, "Beside your money, bottom right", "deposit.rs", &[], vec![icon("Coin", deposit::coin_image())]);
    fixed("shop_panel", "Bramble's shop panel", g, "What opens when you trade", "hermit.rs", &["ui_shop"], vec![]);
    fixed("hotbar", "Hotbar", g, "The nine slots along the bottom", "inventory_ui.rs", &["gate"], vec![]);
    fixed("style_clean", "Style: clean", g, "The picture as rendered (the menu's Style setting)", "paint.wesl", &["gate"], vec![]);
    fixed("style_pixels", "Style: pixels", g, "Big square pixels with a dither", "paint.wesl", &["pixels_gate"], vec![]);
    fixed("style_dots", "Style: dots", g, "A light touch of pointillism", "paint.wesl", &["dots_gate"], vec![]);
    out
}

/// For each kind of ground cover, a 4 m square of the real land with only that growing on it.
fn cover_patches() -> Vec<Option<Vec<Piece>>> {
    let all = (1u32 << COVER.len()) - 1;
    let stamps = voxel_world::WorldStamps::empty();
    // the farm and river, the hills, and the woods
    let mut spots: Vec<IVec2> = vec![];
    for z in (-14..=14).step_by(2) {
        spots.extend((-14..=34).step_by(2).map(|x| IVec2::new(x, z)));
    }
    spots.extend((-24..=24).flat_map(|z| {
        let x = (terrain::river_x(z as f32 * CHUNK_M) / CHUNK_M).floor() as i32;
        [IVec2::new(x - 1, z), IVec2::new(x, z), IVec2::new(x + 1, z)]
    }));
    // every chunk layer the surface runs through, over the spot and its neighbours
    let column = |s: IVec2| -> Vec<IVec3> {
        let (lo, hi) = stamps.column_y_range(s.x, s.y);
        (lo..=hi).map(|y| IVec3::new(s.x, y, s.y)).collect()
    };
    let grow = |s: IVec2| -> Vec<(IVec3, Chunk)> { column(s).into_iter().map(|c| (c, voxel_world::generate_chunk_local(c, &stamps, &[]))).collect() };
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(8);
    let grow_all = || -> Vec<Vec<(IVec3, Chunk)>> {
        std::thread::scope(|s| {
            let jobs: Vec<_> = spots.chunks(spots.len().div_ceil(threads)).map(|part| s.spawn(move || part.iter().map(|&p| grow(p)).collect::<Vec<_>>())).collect();
            jobs.into_iter().flat_map(|j| j.join().unwrap()).collect()
        })
    };

    COVER_OFF.store(all, Ordering::SeqCst);
    let bare = grow_all();
    let mut out = vec![];
    for i in 0..COVER.len() {
        COVER_OFF.store(all & !(1 << i), Ordering::SeqCst);
        let grown = grow_all();
        let differing = |a: &[(IVec3, Chunk)], b: &[(IVec3, Chunk)]| -> usize {
            let n = CS_I as usize;
            a.iter().zip(b).map(|((_, a), (_, b))| (0..n * n * n).filter(|&k| {
                let (x, y, z) = (k % n, k / (n * n), (k / n) % n);
                a.get(x, y, z) != b.get(x, y, z)
            }).count()).sum()
        };
        let best = (0..spots.len()).map(|k| (differing(&grown[k], &bare[k]), k)).max().unwrap();
        if best.0 == 0 {
            warn!("catalogue: found no {}", COVER[i].0);
            out.push(None);
            continue;
        }
        let spot = spots[best.1];
        let mut world = VoxelWorld::default();
        for dz in -1..=1 {
            for dx in -1..=1 {
                world.chunks.extend(grow(spot + IVec2::new(dx, dz)));
            }
        }
        let col = column(spot);
        // the mesher wants every neighbour: solid ground below (so its underside isn't drawn), air above
        for dz in -1..=1 {
            for dx in -1..=1 {
                for y in col[0].y - 1..=col[col.len() - 1].y + 1 {
                    let c = IVec3::new(spot.x + dx, y, spot.y + dz);
                    world.chunks.entry(c).or_insert_with(|| voxel_world::generate_chunk_local(c, &stamps, &[]));
                }
            }
        }
        let mid = Vec3::new((spot.x as f32 + 0.5) * CHUNK_M, terrain::height((spot.as_vec2() + 0.5) * CHUNK_M), (spot.y as f32 + 0.5) * CHUNK_M);
        let mut pieces = vec![];
        for c in col {
            let m = voxel_mesh::mesh_chunk_lod(&world, c, 3, 0, true, true);
            for mesh in [m.solid, m.grass, m.water].into_iter().flatten() {
                pieces.push((mesh, Transform::from_translation(c.as_vec3() * CHUNK_M - mid), LinearRgba::WHITE));
            }
        }
        out.push(Some(pieces));
    }
    COVER_OFF.store(0, Ordering::SeqCst);
    out
}

// ---------------------------------------------------------------------------
// Writing it out
// ---------------------------------------------------------------------------

/// Vertices as `x y z` (f32) and `r g b a` (u8, sRGB), then indices (u32), little-endian.
fn pack(pieces: &[Piece]) -> (Vec<u8>, usize, usize, Vec3, Vec3) {
    let mut verts: Vec<u8> = vec![];
    let mut idx: Vec<u8> = vec![];
    let (mut nv, mut ni) = (0usize, 0usize);
    let (mut lo, mut hi) = (Vec3::INFINITY, Vec3::NEG_INFINITY);
    for (mesh, at, tint) in pieces {
        let Some(VertexAttributeValues::Float32x3(pos)) = mesh.attribute(Mesh::ATTRIBUTE_POSITION) else { continue };
        let cols = match mesh.attribute(Mesh::ATTRIBUTE_COLOR) {
            Some(VertexAttributeValues::Float32x4(c)) => Some(c),
            _ => None,
        };
        for (i, p) in pos.iter().enumerate() {
            let p = at.transform_point(Vec3::from_array(*p));
            lo = lo.min(p);
            hi = hi.max(p);
            for v in p.to_array() {
                verts.extend(v.to_le_bytes());
            }
            let c = cols.map_or([1.0; 4], |c| c[i]);
            let c = Color::from(LinearRgba::rgb(c[0] * tint.red, c[1] * tint.green, c[2] * tint.blue)).to_srgba();
            verts.extend([c.red, c.green, c.blue, 1.0].map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8));
        }
        let base = nv as u32;
        let all: Vec<u32> = match mesh.indices() {
            Some(Indices::U32(v)) => v.clone(),
            Some(Indices::U16(v)) => v.iter().map(|&i| i as u32).collect(),
            None => (0..pos.len() as u32).collect(),
        };
        for i in &all {
            idx.extend((base + i).to_le_bytes());
        }
        nv += pos.len();
        ni += all.len();
    }
    verts.extend(idx);
    (verts, nv, ni, lo, hi)
}

fn wav(samples: &[f32], rate: u32) -> Vec<u8> {
    let bytes = samples.len() as u32 * 2;
    let mut w = b"RIFF".to_vec();
    w.extend((36 + bytes).to_le_bytes());
    w.extend(b"WAVEfmt ");
    w.extend(16u32.to_le_bytes());
    w.extend(1u16.to_le_bytes());
    w.extend(1u16.to_le_bytes());
    w.extend(rate.to_le_bytes());
    w.extend((rate * 2).to_le_bytes());
    w.extend(2u16.to_le_bytes());
    w.extend(16u16.to_le_bytes());
    w.extend(b"data");
    w.extend(bytes.to_le_bytes());
    for s in samples {
        w.extend(((s.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes());
    }
    w
}

fn write(dir: &Path) -> std::io::Result<()> {
    std::fs::create_dir_all(dir)?;
    // {:?} on these strings is valid JSON: they hold nothing but plain text
    let mut s = String::from("{\"assets\":[");
    let all = entries();
    for (i, e) in all.iter().enumerate() {
        let needs = NEEDS.iter().find(|n| n.0 == e.id).map_or("null".into(), |n| format!("{:?}", n.1));
        let count = e.count.map_or("null".into(), |c| c.to_string());
        let _ = write!(
            s,
            "{}\n{{\"id\":{:?},\"name\":{:?},\"group\":{:?},\"about\":{:?},\"source\":{:?},\"count\":{count},\"removable\":{},\"effect\":{:?},\"needs\":{needs},\"views\":{:?},\"parts\":[",
            if i > 0 { "," } else { "" }, e.id, e.name, e.group, e.about, e.source, e.removable, e.effect, e.views
        );
        for (k, p) in e.parts.iter().enumerate() {
            let sep = if k > 0 { "," } else { "" };
            match &p.look {
                Look::Model(pieces) => {
                    let file = format!("{}_{k}.bin", e.id);
                    let (data, nv, ni, lo, hi) = pack(pieces);
                    std::fs::write(dir.join(&file), data)?;
                    let _ = write!(s, "{sep}{{\"name\":{:?},\"kind\":\"model\",\"file\":{file:?},\"verts\":{nv},\"indices\":{ni},\"min\":{:?},\"max\":{:?}}}", p.name, lo.to_array(), hi.to_array());
                }
                Look::Icon(rgba) => {
                    let _ = write!(s, "{sep}{{\"name\":{:?},\"kind\":\"icon\",\"rgba\":{rgba:?}}}", p.name);
                }
                Look::Sound(samples, rate) => {
                    let file = format!("{}_{k}.wav", e.id);
                    std::fs::write(dir.join(&file), wav(samples, *rate))?;
                    let _ = write!(s, "{sep}{{\"name\":{:?},\"kind\":\"sound\",\"file\":{file:?}}}", p.name);
                }
            }
        }
        s += "]}";
    }
    s += "\n]}\n";
    std::fs::write(dir.join("assets.json"), s)?;
    println!("catalogue: {} assets, {} parts, in {}", all.len(), all.iter().map(|e| e.parts.len()).sum::<usize>(), dir.display());
    Ok(())
}

/// Write the catalogue to `dir` for the asset viewer.
pub fn export(dir: &str) {
    if let Err(e) = write(Path::new(dir)) {
        eprintln!("catalogue: {e}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn removing_a_thing_takes_what_needs_it() {
        let r = parse("# out\nfarmhouse  # too big\n\nrabbit\n");
        assert!(r.contains("rabbit") && r.contains("farmhouse") && r.contains("piano") && r.contains("chimney_smoke"));
        assert!(!r.contains("robin") && r.iter().all(|l| !l.contains('#')));
    }

    #[test]
    fn ids_are_unique_and_known() {
        let ids: Vec<String> = entries().into_iter().map(|e| e.id).collect();
        let set: HashSet<&String> = ids.iter().collect();
        assert_eq!(ids.len(), set.len());
        for (a, b) in NEEDS {
            assert!(set.contains(&a.to_string()) && set.contains(&b.to_string()), "{a} / {b}");
        }
    }

    #[test]
    fn packs_every_vertex() {
        let (data, nv, ni, lo, hi) = pack(&[(Cuboid::from_length(1.0).into(), Transform::IDENTITY, LinearRgba::WHITE)]);
        assert_eq!(data.len(), nv * 16 + ni * 4);
        assert_eq!((lo, hi), (Vec3::splat(-0.5), Vec3::splat(0.5)));
    }
}
