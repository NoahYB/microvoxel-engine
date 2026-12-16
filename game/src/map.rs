//! The map: what's been placed on the farm, one thing to a line in
//! `map.txt` (beside Cargo.toml). The game reads it at start and the editor
//! (`editor.rs`, E in the game) writes it after every change; it's plain text,
//! so it can be edited by hand too.
//!
//! The catalogue is what can be placed: the oaks we've grown, at their
//! various ages, and rocks, plus any trees saved from the editor as
//! favourites (`catalogue.txt`), each remembered by its seed so it grows
//! back exactly the same.

use std::fmt::Write as _;
use std::path::PathBuf;

use bevy::prelude::*;

use crate::terrain;
use crate::trees::TreeKind;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kind {
    Tree(TreeKind),
    Rock,
}

impl Kind {
    pub fn word(self) -> &'static str {
        match self {
            Kind::Tree(tk) => tk.word(),
            Kind::Rock => "rock",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Kind::Tree(tk) => tk.label(),
            Kind::Rock => "Rock",
        }
    }

    pub fn is_tree(self) -> bool {
        matches!(self, Kind::Tree(_))
    }

    pub fn tree_kind(self) -> Option<TreeKind> {
        match self {
            Kind::Tree(tk) => Some(tk),
            Kind::Rock => None,
        }
    }

    fn parse(w: &str) -> Option<Kind> {
        if w == "rock" {
            return Some(Kind::Rock);
        }
        TreeKind::parse(w).map(Kind::Tree)
    }
}

/// One placed thing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Item {
    pub id: u32,
    pub kind: Kind,
    /// where on the ground (x, z)
    pub at: Vec2,
    /// an oak's age (1 a great old one); a rock's width in metres
    pub size: f32,
    /// how far an oak leans, before turning
    pub lean: Vec2,
    /// turned this far round (radians)
    pub turn: f32,
    /// what it grows from: the same seed, the same tree
    pub seed: u32,
}

impl Item {
    /// How far it reaches across the ground.
    pub fn reach(&self) -> f32 {
        match self.kind {
            Kind::Tree(tk) => tk.reach(self.size),
            Kind::Rock => 0.6 * self.size,
        }
    }

    /// How tall it stands.
    pub fn height(&self) -> f32 {
        match self.kind {
            Kind::Tree(tk) => tk.height(self.size),
            Kind::Rock => 0.6 * self.size,
        }
    }

    /// Its lean, turned.
    pub fn leaning(&self) -> Vec2 {
        Vec2::from_angle(self.turn).rotate(self.lean)
    }

    fn line(&self) -> String {
        format!(
            "{} {:.2} {:.2} {:.2} {:.3} {:.3} {:.3} {}",
            self.kind.word(),
            self.at.x,
            self.at.y,
            self.size,
            self.lean.x,
            self.lean.y,
            self.turn,
            self.seed
        )
    }

    fn parse(line: &str, id: u32) -> Option<Item> {
        let w: Vec<&str> = line.split_whitespace().collect();
        let kind = Kind::parse(w.first()?)?;
        let f = |i: usize| w.get(i).and_then(|s| s.parse::<f32>().ok());
        Some(Item {
            id,
            kind,
            at: Vec2::new(f(1)?, f(2)?),
            size: f(3).unwrap_or(1.0),
            lean: Vec2::new(f(4).unwrap_or(0.0), f(5).unwrap_or(0.0)),
            turn: f(6).unwrap_or(0.0),
            seed: w.get(7).and_then(|s| s.parse().ok()).unwrap_or(id + 1),
        })
    }
}

fn path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(name)
}

const MAP_HEADER: &str = "\
# The farm's map: one thing to a line, written by the editor (E in the game).
# kind  x  z  size  lean-x  lean-z  turn  seed
";

/// What's placed: read from map.txt, or (the first time) the farm as it was
/// laid out by hand, written there for next time.
pub fn load() -> Vec<Item> {
    if let Ok(text) = std::fs::read_to_string(path("map.txt")) {
        let items: Vec<Item> = text
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty() && !l.starts_with('#'))
            .enumerate()
            .filter_map(|(i, l)| Item::parse(l, i as u32))
            .collect();
        info!("map: {} things from map.txt", items.len());
        return items;
    }
    let items = defaults();
    save(&items);
    items
}

pub fn save(items: &[Item]) {
    let mut s = String::from(MAP_HEADER);
    for it in items {
        let _ = writeln!(s, "{}", it.line());
    }
    if let Err(e) = std::fs::write(path("map.txt"), s) {
        warn!("map: couldn't save map.txt: {e}");
    }
}

/// The farm as first laid out: the great oak behind the yard, leaning over
/// its back fence, and down the river a stand of oaks on both banks, old and
/// young, a couple leaning out over the water, one great one alone in the
/// meadow beyond.
fn defaults() -> Vec<Item> {
    let mut items = vec![Item { id: 0, kind: Kind::Tree(TreeKind::PastureOak), at: Vec2::new(-5.0, 27.0), size: 1.0, lean: Vec2::new(0.07, -0.05), turn: 0.0, seed: 1 }];
    // (how far down the river, how far off its middle (+ east), size, lean toward the water)
    let plan: [(f32, f32, f32, f32); 8] = [
        (60.0, 8.0, 0.8, 0.16),
        (68.0, -9.5, 0.62, 0.05),
        (77.0, -17.0, 0.45, 0.0),
        (88.0, 24.0, 1.0, 0.0),
        (95.0, -8.0, 0.7, 0.2),
        (103.0, -13.5, 0.42, 0.0),
        (110.0, 9.5, 0.58, 0.08),
        (118.0, -10.0, 0.52, 0.04),
    ];
    for (i, &(z, off, size, tip)) in plan.iter().enumerate() {
        let at = Vec2::new(terrain::river_x(z) + off, z);
        // leaning toward the river, and a little downstream
        let lean = Vec2::new(-off.signum(), 0.25) * tip + Vec2::new(0.02, -0.02);
        items.push(Item { id: i as u32 + 1, kind: Kind::Tree(TreeKind::PastureOak), at, size, lean, turn: 0.0, seed: i as u32 + 2 });
    }
    items
}

// ---------------------------------------------------------------------------
// The catalogue
// ---------------------------------------------------------------------------

/// Something that can be placed.
#[derive(Clone, Debug)]
pub struct Entry {
    pub name: String,
    pub kind: Kind,
    pub size: f32,
    pub lean: Vec2,
    /// a favourite's own seed; none for a fresh one each time
    pub seed: Option<u32>,
}

impl Entry {
    fn new(name: &str, kind: Kind, size: f32, lean: Vec2) -> Entry {
        Entry { name: name.into(), kind, size, lean, seed: None }
    }
}

/// All 10 landscape tree species and rocks, then saved favourites.
pub fn catalogue() -> Vec<Entry> {
    let mut c = vec![
        Entry::new("Meadow ash", Kind::Tree(TreeKind::MeadowAsh), 1.0, Vec2::new(0.02, 0.0)),
        Entry::new("Valley elm", Kind::Tree(TreeKind::ValleyElm), 1.0, Vec2::new(0.02, 0.0)),
        Entry::new("Silver birch", Kind::Tree(TreeKind::SilverBirch), 1.0, Vec2::ZERO),
        Entry::new("Lombardy poplar", Kind::Tree(TreeKind::Poplar), 1.0, Vec2::ZERO),
        Entry::new("River willow", Kind::Tree(TreeKind::Willow), 1.0, Vec2::new(0.08, 0.0)),
        Entry::new("Woodland beech", Kind::Tree(TreeKind::Beech), 1.0, Vec2::new(0.02, 0.0)),
        Entry::new("Scots pine", Kind::Tree(TreeKind::ScotsPine), 1.0, Vec2::new(0.04, 0.0)),
        Entry::new("Orchard apple", Kind::Tree(TreeKind::OrchardApple), 1.0, Vec2::ZERO),
        Entry::new("Field linden", Kind::Tree(TreeKind::Linden), 1.0, Vec2::new(0.02, 0.0)),
        Entry::new("Pasture oak", Kind::Tree(TreeKind::PastureOak), 1.0, Vec2::new(0.03, 0.0)),
        Entry::new("Boulder", Kind::Rock, 1.8, Vec2::ZERO),
        Entry::new("Stone", Kind::Rock, 0.7, Vec2::ZERO),
    ];
    if let Ok(text) = std::fs::read_to_string(path("catalogue.txt")) {
        for l in text.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')) {
            // kind size lean-x lean-z seed name...
            let w: Vec<&str> = l.split_whitespace().collect();
            let (Some(kind), Some(size), Some(lx), Some(lz), Some(seed)) = (
                w.first().and_then(|s| Kind::parse(s)),
                w.get(1).and_then(|s| s.parse().ok()),
                w.get(2).and_then(|s| s.parse().ok()),
                w.get(3).and_then(|s| s.parse().ok()),
                w.get(4).and_then(|s| s.parse().ok()),
            ) else {
                continue;
            };
            let name = if w.len() > 5 { w[5..].join(" ") } else { format!("Favourite #{seed}") };
            c.push(Entry { name, kind, size, lean: Vec2::new(lx, lz), seed: Some(seed) });
        }
    }
    c
}

/// Keep a placed tree as a favourite, to place again just the same.
pub fn add_favourite(it: &Item, name: &str) -> Entry {
    let p = path("catalogue.txt");
    let mut s = std::fs::read_to_string(&p).unwrap_or_else(|_| "# Favourites saved from the editor (K): kind size lean-x lean-z seed name\n".into());
    let lean = it.leaning();
    let _ = writeln!(s, "{} {:.2} {:.3} {:.3} {} {}", it.kind.word(), it.size, lean.x, lean.y, it.seed, name);
    if let Err(e) = std::fs::write(&p, s) {
        warn!("map: couldn't save catalogue.txt: {e}");
    }
    Entry { name: name.into(), kind: it.kind, size: it.size, lean, seed: Some(it.seed) }
}

/// Marks the entities that draw a placed thing, by its id.
#[derive(Component, Clone, Copy)]
pub struct Placed(pub u32);
