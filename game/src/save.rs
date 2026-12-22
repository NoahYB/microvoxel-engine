//! Saving the farm, and picking it up again.
//!
//! Two files, in `~/Library/Application Support/Farm` (or `VILLAGE_SAVE_DIR`):
//! `farm.save`, written from the menu, and `autosave.save`, written every
//! minute and when the window closes. Starting the game carries on from the
//! newer of the two; "Load last save" goes back to `farm.save`. The menu's
//! settings are kept apart in `settings.txt`, so loading a farm or starting a
//! new one leaves them alone.
//!
//! A save is plain text, one thing to a line. The land itself isn't in it, only
//! what's been changed: dug, tilled, piled and watered voxels are kept as
//! overrides on the generated world. So if the terrain code changes, old digging
//! stays at its old height.

use std::{
    fmt::Write as _,
    fs, io,
    path::{Path, PathBuf},
    str::{FromStr, SplitWhitespace},
    thread::JoinHandle,
    time::SystemTime,
};

use bevy::{
    platform::collections::{HashMap, HashSet},
    prelude::*,
    window::WindowCloseRequested,
};

use crate::{
    BLOOMS, Brush, EYE, Player,
    character::CameraView,
    crops::{Crop, Field, Growing, Plant, PlantLooks, WildPlant, spawn_wild_plants, wild_plant_spots},
    deposit::Purse,
    dream::Dream,
    forest::{GlintLooks, LostSword, mark_lost},
    hands::{Hands, Motion},
    inventory_ui::HeldCursor,
    items::{HOTBAR, Inventory, Item, ItemLooks, Stack, TOTAL_SLOTS, WorldItem, spawn_world_item},
    light::{AtmosphereSettings, FogMood, TimeOfDay},
    menu::MenuOpen,
    paint::{CozyShading, Style},
    voxel::{Mat, Voxel, VoxelWorld, split_vox, world_to_vox},
};

const VERSION: u32 = 1;
const MANUAL: &str = "farm.save";
const AUTO: &str = "autosave.save";
const SETTINGS: &str = "settings.txt";
const AUTOSAVE_SECS: f32 = 60.0;
const NOTICE_SECS: f32 = 4.0;

type Overrides = HashMap<IVec3, HashMap<IVec3, Voxel>>;

// ---------------------------------------------------------------------------
// What a save holds
// ---------------------------------------------------------------------------

/// Something lying about in the world.
#[derive(Clone, Debug, PartialEq)]
struct Lying {
    stack: Stack,
    /// the sword, still where it was lost
    lost: bool,
    a: Vec3,
    b: Vec3,
    r: f32,
    rest: Transform,
}

#[derive(Clone, Debug)]
struct SaveData {
    day: u32,
    hour: f32,
    time_paused: bool,
    time_speed: f32,
    at: Vec3,
    yaw: f32,
    pitch: f32,
    flying: bool,
    coins: u32,
    selected: usize,
    slots: [Option<Stack>; TOTAL_SLOTS],
    lying: Vec<Lying>,
    /// where wild plants have been foraged
    picked: Vec<Vec2>,
    tilled: HashSet<IVec2>,
    plants: HashMap<IVec3, Growing>,
    rolls: u32,
    voxels: Overrides,
}

/// An item's name in the file: kept apart from its name on screen, which may change.
fn item_key(item: Item) -> String {
    match item {
        Item::Seeds(c) => format!("seeds:{}", c.asset_id()),
        Item::Produce(c) => format!("produce:{}", c.asset_id()),
        _ => item.asset_id().into(),
    }
}

fn item_from_key(key: &str) -> Option<Item> {
    Item::ALL.into_iter().find(|i| item_key(*i) == key)
}

fn next<T: FromStr>(words: &mut SplitWhitespace) -> Result<T, String> {
    let w = words.next().ok_or("a line is cut short")?;
    w.parse().map_err(|_| format!("can't read '{w}'"))
}

fn next_f32(words: &mut SplitWhitespace) -> Result<f32, String> {
    let v: f32 = next(words)?;
    if v.is_finite() { Ok(v) } else { Err(format!("'{v}' isn't a number")) }
}

fn next_vec3(words: &mut SplitWhitespace) -> Result<Vec3, String> {
    Ok(Vec3::new(next_f32(words)?, next_f32(words)?, next_f32(words)?))
}

impl SaveData {
    fn to_text(&self) -> String {
        let mut s = String::new();
        let v3 = |v: Vec3| format!("{} {} {}", v.x, v.y, v.z);
        // writing to a String can't fail
        let _ = writeln!(s, "farm-save {VERSION}");
        let _ = writeln!(s, "time {} {} {} {}", self.day, self.hour, self.time_paused, self.time_speed);
        let _ = writeln!(s, "player {} {} {} {}", v3(self.at), self.yaw, self.pitch, self.flying);
        let _ = writeln!(s, "coins {}", self.coins);
        let _ = writeln!(s, "selected {}", self.selected);
        let _ = writeln!(s, "rolls {}", self.rolls);
        for (i, st) in self.slots.iter().enumerate() {
            if let Some(st) = st {
                let _ = writeln!(s, "slot {i} {} {}", item_key(st.item), st.count);
            }
        }
        for l in &self.lying {
            let q = l.rest.rotation;
            let _ = writeln!(
                s,
                "item {} {} {} {} {} {} {} {} {} {} {} {}",
                item_key(l.stack.item),
                l.stack.count,
                l.lost,
                v3(l.a),
                v3(l.b),
                l.r,
                v3(l.rest.translation),
                q.x,
                q.y,
                q.z,
                q.w,
                v3(l.rest.scale),
            );
        }
        for p in &self.picked {
            let _ = writeln!(s, "picked {} {}", p.x, p.y);
        }
        for c in &self.tilled {
            let _ = writeln!(s, "tilled {} {}", c.x, c.y);
        }
        for (v, g) in &self.plants {
            let _ = writeln!(s, "plant {} {} {} {} {}", v.x, v.y, v.z, g.crop.asset_id(), g.age);
        }
        for (v, vox) in self.voxels.values().flatten() {
            let _ = writeln!(s, "vox {} {} {} {:x}", v.x, v.y, v.z, vox.0);
        }
        // its absence shows a file that was cut short
        s += "end\n";
        s
    }

    fn parse(text: &str) -> Result<SaveData, String> {
        let mut lines = text.lines();
        let version = lines.next().and_then(|l| l.strip_prefix("farm-save ")).ok_or("not a farm save")?;
        let version: u32 = version.trim().parse().map_err(|_| "not a farm save")?;
        if version > VERSION {
            return Err("saved by a newer version of the game".into());
        }
        let mut d = SaveData {
            day: 1,
            hour: 12.0,
            time_paused: false,
            time_speed: 1.0,
            at: Vec3::ZERO,
            yaw: 0.0,
            pitch: 0.0,
            flying: false,
            coins: 0,
            selected: 0,
            slots: [None; TOTAL_SLOTS],
            lying: vec![],
            picked: vec![],
            tilled: HashSet::default(),
            plants: HashMap::default(),
            rolls: 1,
            voxels: HashMap::default(),
        };
        let (mut placed, mut ended) = (false, false);
        for line in lines {
            let mut words = line.split_whitespace();
            let w = &mut words;
            match w.next() {
                Some("time") => {
                    d.day = next(w)?;
                    d.hour = next_f32(w)?.rem_euclid(24.0);
                    d.time_paused = next(w)?;
                    d.time_speed = next_f32(w)?;
                }
                Some("player") => {
                    d.at = next_vec3(w)?;
                    d.yaw = next_f32(w)?;
                    d.pitch = next_f32(w)?;
                    d.flying = next(w)?;
                    placed = true;
                }
                Some("coins") => d.coins = next(w)?,
                Some("selected") => d.selected = next::<usize>(w)?.min(HOTBAR - 1),
                Some("rolls") => d.rolls = next(w)?,
                Some("slot") => {
                    let i: usize = next(w)?;
                    let item = item_from_key(&next::<String>(w)?);
                    let count: u32 = next(w)?;
                    // things since taken out of the game are left behind
                    if let Some(item) = item.filter(|i| !i.removed() && count > 0) {
                        *d.slots.get_mut(i).ok_or("no such slot")? = Some(Stack::new(item, count.min(item.max_stack())));
                    }
                }
                Some("item") => {
                    let item = item_from_key(&next::<String>(w)?);
                    let count: u32 = next(w)?;
                    let lost = next(w)?;
                    let (a, b, r) = (next_vec3(w)?, next_vec3(w)?, next_f32(w)?);
                    let translation = next_vec3(w)?;
                    let q = Quat::from_xyzw(next_f32(w)?, next_f32(w)?, next_f32(w)?, next_f32(w)?);
                    let rest = Transform { translation, rotation: q.normalize(), scale: next_vec3(w)? };
                    if let Some(item) = item.filter(|i| !i.removed() && count > 0) {
                        d.lying.push(Lying { stack: Stack::new(item, count), lost, a, b, r, rest });
                    }
                }
                Some("picked") => d.picked.push(Vec2::new(next_f32(w)?, next_f32(w)?)),
                Some("tilled") => {
                    d.tilled.insert(IVec2::new(next(w)?, next(w)?));
                }
                Some("plant") => {
                    let v = IVec3::new(next(w)?, next(w)?, next(w)?);
                    let id: String = next(w)?;
                    let age = next_f32(w)?;
                    if let Some(crop) = Crop::ALL.into_iter().find(|c| c.asset_id() == id && !crate::catalog::removed(&id)) {
                        d.plants.insert(v, Growing { crop, age });
                    }
                }
                Some("vox") => {
                    let v = IVec3::new(next(w)?, next(w)?, next(w)?);
                    let hex: String = next(w)?;
                    let vox = Voxel(u32::from_str_radix(&hex, 16).map_err(|_| format!("can't read '{hex}'"))?);
                    d.voxels.entry(split_vox(v).0).or_default().insert(v, vox);
                }
                Some("end") => ended = true,
                // from a later version, or blank
                _ => {}
            }
        }
        if !ended || !placed {
            return Err("the file is cut short".into());
        }
        Ok(d)
    }

    /// The world as it stands.
    fn capture(world: &mut World) -> Option<SaveData> {
        let (t, flying) = {
            let (t, p) = world.query::<(&Transform, &Player)>().iter(world).next()?;
            (*t, p.flying)
        };
        let (yaw, pitch, _) = t.rotation.to_euler(EulerRot::YXZ);
        let lying = world
            .query::<(&WorldItem, Has<LostSword>)>()
            .iter(world)
            .map(|(w, lost)| Lying { stack: w.stack, lost, a: w.a, b: w.b, r: w.r, rest: w.rest })
            .collect();
        let standing: Vec<Vec2> = world.query::<&WildPlant>().iter(world).map(|w| w.pos.xz()).collect();
        let picked = wild_plant_spots().into_iter().map(|(_, p)| p).filter(|p| !standing.iter().any(|s| s.distance(*p) < 0.05)).collect();

        let inv = world.resource::<Inventory>();
        let mut pack = Inventory { slots: inv.slots, selected: inv.selected };
        // whatever's on the mouse pointer, if the satchel is open
        if let Some(st) = world.get_resource::<HeldCursor>().and_then(|h| h.0) {
            pack.add(st.item, st.count);
        }
        let tod = world.resource::<TimeOfDay>();
        let field = world.resource::<Field>();
        Some(SaveData {
            day: tod.day,
            hour: tod.hour,
            time_paused: tod.paused,
            time_speed: tod.time_speed,
            at: t.translation,
            yaw,
            pitch,
            flying,
            coins: world.resource::<Purse>().coins,
            selected: pack.selected,
            slots: pack.slots,
            lying,
            picked,
            tilled: field.tilled.clone(),
            plants: field.plants.clone(),
            rolls: field.rolls(),
            voxels: world.resource::<VoxelWorld>().overrides_by_chunk.clone(),
        })
    }

    /// Make the world match.
    fn apply(&self, world: &mut World) {
        for (mut t, mut p) in world.query::<(&mut Transform, &mut Player)>().iter_mut(world) {
            t.translation = self.at;
            t.rotation = Quat::from_euler(EulerRot::YXZ, self.yaw, self.pitch, 0.0);
            *p = Player { flying: self.flying, ..default() };
        }

        let mut gone = world.resource_mut::<VoxelWorld>().restore_overrides(self.voxels.clone());
        // plants go too, rather than be seen flying up out of the ground
        gone.extend(world.query_filtered::<Entity, Or<(With<WorldItem>, With<WildPlant>, With<Plant>)>>().iter(world));
        for e in gone {
            world.despawn(e);
        }

        let mut tod = world.resource_mut::<TimeOfDay>();
        tod.day = self.day;
        tod.hour = self.hour;
        tod.paused = self.time_paused;
        tod.time_speed = self.time_speed;
        world.resource_mut::<Purse>().coins = self.coins;
        let mut inv = world.resource_mut::<Inventory>();
        inv.slots = self.slots;
        inv.selected = self.selected;
        if let Some(mut held) = world.get_resource_mut::<HeldCursor>() {
            held.0 = None;
        }
        world.resource_mut::<Hands>().motion = Motion::Idle;
        world.resource_mut::<Field>().restore(self.tilled.clone(), self.plants.clone(), self.rolls);

        world.resource_scope(|world, looks: Mut<ItemLooks>| {
            world.resource_scope(|world, plants: Mut<PlantLooks>| {
                let mut queue = bevy::ecs::world::CommandQueue::default();
                let mut commands = Commands::new(&mut queue, world);
                spawn_wild_plants(&mut commands, &plants, &self.picked);
                for l in &self.lying {
                    let e = spawn_world_item(&mut commands, &looks, l.stack, l.rest.translation, 0.0);
                    commands.entity(e).insert((WorldItem { stack: l.stack, a: l.a, b: l.b, r: l.r, rest: l.rest }, l.rest));
                    if l.lost && let Some(glints) = world.get_resource::<GlintLooks>() {
                        mark_lost(&mut commands, glints, e);
                    }
                }
                queue.apply(world);
            });
        });
    }
}

// ---------------------------------------------------------------------------
// The menu's settings
// ---------------------------------------------------------------------------

fn settings_text(world: &World) -> String {
    let atmo = world.resource::<AtmosphereSettings>();
    let brush = world.resource::<Brush>();
    let dream = world.resource::<Dream>();
    let on = |b: bool| if b { "on" } else { "off" };
    format!(
        "fog {}\nfog_mood {}\nrender_distance {}\nstyle {}\nbrush {}\nbloom {}\ncozy {}\nmotes {}\nglow {}\nsky {}\nbeams {}\nview {}\n",
        atmo.fog_amount,
        atmo.fog_mood.name(),
        atmo.render_distance,
        brush.style.name(),
        brush.scale,
        brush.bloom,
        on(world.resource::<CozyShading>().enabled),
        on(dream.motes),
        on(dream.bloom),
        on(dream.sky),
        on(dream.beams),
        world.resource::<CameraView>().name(),
    )
}

/// Put saved settings back; anything unreadable keeps its default.
fn apply_settings(world: &mut World, text: &str) {
    for line in text.lines() {
        let Some((key, v)) = line.split_once(' ') else { continue };
        let number = v.parse::<f32>().ok().filter(|n| n.is_finite());
        let on = v == "on";
        match key {
            "fog" => world.resource_mut::<AtmosphereSettings>().fog_amount = number.unwrap_or(AtmosphereSettings::DEFAULT_FOG).clamp(0.0, 1.0),
            "fog_mood" => {
                if let Some(m) = [FogMood::Mysterious, FogMood::Haunted, FogMood::Natural].into_iter().find(|m| m.name() == v) {
                    world.resource_mut::<AtmosphereSettings>().fog_mood = m;
                }
            }
            "render_distance" => {
                world.resource_mut::<AtmosphereSettings>().render_distance = number
                    .unwrap_or(AtmosphereSettings::DEFAULT_RENDER_DIST)
                    .clamp(AtmosphereSettings::MIN_RENDER_DIST, AtmosphereSettings::MAX_RENDER_DIST);
            }
            "style" => world.resource_mut::<Brush>().style = Style::parse(v).unwrap_or_default(),
            "brush" => world.resource_mut::<Brush>().scale = number.unwrap_or(1.0).clamp(0.4, 4.0),
            "bloom" => world.resource_mut::<Brush>().bloom = v.parse().unwrap_or(1usize).min(BLOOMS.len() - 1),
            "cozy" => world.resource_mut::<CozyShading>().enabled = on,
            "motes" => world.resource_mut::<Dream>().motes = on,
            "glow" => world.resource_mut::<Dream>().bloom = on,
            "sky" => world.resource_mut::<Dream>().sky = on,
            "beams" => world.resource_mut::<Dream>().beams = on,
            "view" => {
                *world.resource_mut::<CameraView>() = if v == CameraView::ThirdPerson.name() { CameraView::ThirdPerson } else { CameraView::FirstPerson };
            }
            _ => {}
        }
    }
}

// ---------------------------------------------------------------------------
// Files
// ---------------------------------------------------------------------------

/// Write by way of a second file, so a crash half way leaves the old one whole.
fn write_file(path: &Path, text: &str) -> io::Result<()> {
    if let Some(dir) = path.parent() {
        fs::create_dir_all(dir)?;
    }
    let tmp = path.with_extension("tmp");
    let mut f = fs::File::create(&tmp)?;
    io::Write::write_all(&mut f, text.as_bytes())?;
    f.sync_all()?;
    fs::rename(&tmp, path)
}

fn read_save(path: &Path) -> Result<SaveData, String> {
    SaveData::parse(&fs::read_to_string(path).map_err(|e| e.to_string())?)
}

fn modified(path: &Path) -> Option<SystemTime> {
    fs::metadata(path).and_then(|m| m.modified()).ok()
}

/// Where saves go, if anywhere: a run with test settings leaves the real farm alone.
fn save_dir() -> Option<PathBuf> {
    if let Some(dir) = std::env::var_os("VILLAGE_SAVE_DIR") {
        return Some(dir.into());
    }
    if std::env::vars_os().any(|(k, _)| k.to_string_lossy().starts_with("VILLAGE_")) {
        return None;
    }
    let home = PathBuf::from(std::env::var_os("HOME")?);
    Some(home.join(if cfg!(target_os = "macos") { "Library/Application Support/Farm" } else { ".local/share/farm" }))
}

// ---------------------------------------------------------------------------
// Doing it
// ---------------------------------------------------------------------------

/// Something the menu has asked for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Want {
    Save,
    Load,
    NewFarm,
    SaveAndQuit,
}

#[derive(Resource, Default)]
pub struct Saver {
    pub want: Option<Want>,
    dir: Option<PathBuf>,
    /// windowless: load, never write
    read_only: bool,
    /// the farm as it is before anything's been done to it
    fresh: Option<SaveData>,
    notice: String,
    notice_for: f32,
    since_auto: f32,
    /// the day, hour and time of writing of `farm.save`
    last: Option<(u32, f32, SystemTime)>,
    menu_was_open: bool,
    settings: String,
    writer: Option<JoinHandle<io::Result<()>>>,
    /// after a load, make sure we're not inside ground that has since moved
    unstick: bool,
}

impl Saver {
    /// Something to tell the player, for a few seconds after it happens.
    pub fn notice(&self) -> Option<&str> {
        (self.notice_for > 0.0).then_some(self.notice.as_str())
    }

    pub fn enabled(&self) -> bool {
        self.dir.is_some()
    }

    pub fn has_save(&self) -> bool {
        self.last.is_some()
    }

    /// "Day 3, 14:30, saved 5 min ago"
    pub fn describe(&self) -> String {
        if !self.enabled() {
            return "Test run: saving is off".into();
        }
        let Some((day, hour, at)) = self.last else { return "Not saved yet".into() };
        let mins = (hour * 60.0) as u32;
        let ago = match at.elapsed().map(|d| d.as_secs() / 60).unwrap_or(0) {
            0 => "just now".to_string(),
            m @ 1..60 => format!("{m} min ago"),
            m @ 60..1440 => format!("{} h ago", m / 60),
            m => format!("{} d ago", m / 1440),
        };
        format!("Day {day}, {:02}:{:02}, saved {ago}", mins / 60 % 24, mins % 60)
    }

    fn say(&mut self, s: impl Into<String>) {
        self.notice = s.into();
        self.notice_for = NOTICE_SECS;
        info!("save: {}", self.notice);
    }

    /// Wait for an autosave still being written.
    fn finish_writing(&mut self) {
        if let Some(Ok(Err(e))) = self.writer.take().map(|w| w.join()) {
            self.say(format!("Autosave failed: {e}"));
        }
    }

    /// Write `farm.save`, keeping the one before as `farm.save.old`.
    fn save(&mut self, world: &mut World) -> bool {
        let Some(path) = self.dir.as_ref().map(|d| d.join(MANUAL)) else {
            self.say("Saving is off in this test run");
            return false;
        };
        let Some(data) = SaveData::capture(world) else { return false };
        if path.exists() {
            let _ = fs::copy(&path, path.with_extension("save.old"));
        }
        match write_file(&path, &data.to_text()) {
            Ok(()) => {
                self.last = Some((data.day, data.hour, SystemTime::now()));
                self.since_auto = 0.0;
                self.say("Farm saved");
                true
            }
            Err(e) => {
                self.say(format!("Couldn't save: {e}"));
                false
            }
        }
    }

    fn autosave(&mut self, world: &mut World, wait: bool) {
        self.since_auto = 0.0;
        self.finish_writing();
        let Some(path) = self.dir.as_ref().map(|d| d.join(AUTO)) else { return };
        let Some(data) = SaveData::capture(world) else { return };
        self.writer = Some(std::thread::spawn(move || write_file(&path, &data.to_text())));
        if wait {
            self.finish_writing();
        }
    }

    fn save_settings(&mut self, world: &World) {
        let Some(path) = self.dir.as_ref().map(|d| d.join(SETTINGS)) else { return };
        let text = settings_text(world);
        if text != self.settings {
            if let Err(e) = write_file(&path, &text) {
                warn!("save: couldn't write {}: {e}", path.display());
            }
            self.settings = text;
        }
    }

    fn restore(&mut self, world: &mut World, data: &SaveData) {
        data.apply(world);
        self.unstick = true;
        self.since_auto = 0.0;
    }

    /// The first frame: remember the untouched farm, then carry on from the newest save.
    fn start(&mut self, world: &mut World) {
        self.fresh = SaveData::capture(world);
        let Some(dir) = self.dir.clone() else { return };
        if let Ok(text) = fs::read_to_string(dir.join(SETTINGS)) {
            apply_settings(world, &text);
        }
        self.settings = settings_text(world);

        let mut files: Vec<(SystemTime, &str)> = [MANUAL, AUTO].into_iter().filter_map(|f| Some((modified(&dir.join(f))?, f))).collect();
        files.sort();
        let mut newest = None;
        for (at, name) in files.into_iter().rev() {
            let path = dir.join(name);
            match read_save(&path) {
                Ok(data) => {
                    if name == MANUAL {
                        self.last = Some((data.day, data.hour, at));
                    }
                    newest.get_or_insert(data);
                }
                Err(e) => {
                    // keep it out of the way of the next save, but don't lose it
                    warn!("save: can't read {}: {e}", path.display());
                    if !self.read_only {
                        let _ = fs::rename(&path, path.with_extension("broken"));
                    }
                    self.say(format!("Couldn't read {name}: {e}"));
                }
            }
        }
        if let Some(data) = newest {
            self.restore(world, &data);
            if self.notice_for <= 0.0 {
                self.say(format!("Welcome back: day {}", data.day));
            }
        }
    }

    fn update(&mut self, world: &mut World) {
        let dt = world.resource::<Time<Real>>().delta_secs().min(0.1);
        self.notice_for -= dt;
        if self.read_only {
            return;
        }
        match self.want.take() {
            Some(Want::Save) => {
                self.save(world);
            }
            Some(Want::Load) => {
                let Some(path) = self.dir.as_ref().map(|d| d.join(MANUAL)) else { return };
                match read_save(&path) {
                    Ok(data) => {
                        self.restore(world, &data);
                        self.say(format!("Back to day {}", data.day));
                    }
                    Err(e) => self.say(format!("Couldn't load: {e}")),
                }
            }
            Some(Want::NewFarm) => {
                if let Some(fresh) = self.fresh.clone() {
                    self.restore(world, &fresh);
                    self.say("A new farm");
                }
            }
            Some(Want::SaveAndQuit) => {
                self.save_settings(world);
                self.finish_writing();
                // with saving off there's nothing to lose; a failed save keeps the game open
                if !self.enabled() || self.save(world) {
                    world.write_message(AppExit::Success);
                    return;
                }
            }
            None => {}
        }

        let menu_open = world.resource::<MenuOpen>().open;
        if self.menu_was_open && !menu_open {
            self.save_settings(world);
        }
        self.menu_was_open = menu_open;

        if !world.resource::<Messages<WindowCloseRequested>>().is_empty() {
            self.save_settings(world);
            self.autosave(world, true);
        }
        self.since_auto += dt;
        if self.since_auto > AUTOSAVE_SECS {
            self.autosave(world, false);
        }
    }
}

/// Runs before `Update`, so nothing else has half-finished work on what a load replaces.
fn run_saver(world: &mut World, mut started: Local<bool>) {
    world.resource_scope(|world, mut saver: Mut<Saver>| {
        if !*started {
            *started = true;
            saver.start(world);
        } else {
            saver.update(world);
        }
    });
}

/// After a load, once the ground's there: if it has risen over us since, climb out.
fn unstick(mut saver: ResMut<Saver>, voxels: Res<VoxelWorld>, mut player: Single<&mut Transform, With<Player>>) {
    if !saver.unstick {
        return;
    }
    let mut feet = world_to_vox(player.translation - Vec3::Y * (EYE - 0.05));
    if !voxels.is_loaded(feet) {
        return;
    }
    saver.unstick = false;
    // leaves don't count: you can walk about under a low branch
    let blocked = |feet: IVec3| (4..14).any(|y| {
        let m = voxels.get(feet + IVec3::Y * y).mat();
        m.is_solid() && m != Mat::Leaf
    });
    let from = feet.y;
    while blocked(feet) && feet.y < from + 800 {
        feet.y += 1;
    }
    if feet.y != from {
        // standing on what's under the clear space
        player.translation.y = (feet.y + 4) as f32 * crate::voxel::VOX + EYE;
    }
}

pub struct SavePlugin {
    pub headless: bool,
}

impl Plugin for SavePlugin {
    fn build(&self, app: &mut App) {
        // windowless renders show a save only when pointed at one
        let dir = save_dir().filter(|_| !self.headless || std::env::var_os("VILLAGE_SAVE_DIR").is_some());
        app.insert_resource(Saver { dir, read_only: self.headless, ..default() })
            .add_systems(PreUpdate, run_saver)
            .add_systems(PostUpdate, unstick);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> SaveData {
        let mut slots = [None; TOTAL_SLOTS];
        slots[0] = Some(Stack::new(Item::Hoe, 1));
        slots[20] = Some(Stack::new(Item::Seeds(Crop::Poppy), 12));
        let v = IVec3::new(-3, 7, 40);
        SaveData {
            day: 3,
            hour: 14.25,
            time_paused: true,
            time_speed: 10.0,
            at: Vec3::new(1.5, 2.25, -3.0),
            yaw: 0.5,
            pitch: -0.25,
            flying: false,
            coins: 42,
            selected: 4,
            slots,
            lying: vec![Lying {
                stack: Stack::new(Item::Sword, 1),
                lost: true,
                a: Vec3::X,
                b: Vec3::Y,
                r: 0.1,
                rest: Transform::from_xyz(1.0, 2.0, 3.0),
            }],
            picked: vec![Vec2::new(6.8, 4.2)],
            tilled: [IVec2::new(-1, 5)].into_iter().collect(),
            plants: [(v, Growing { crop: Crop::Radish, age: 31.5 })].into_iter().collect(),
            rolls: 99,
            voxels: [(split_vox(v).0, [(v, Voxel::new(Mat::TilledSoil, 80, 50, 255))].into_iter().collect())].into_iter().collect(),
        }
    }

    #[test]
    fn comes_back_the_same() {
        let d = sample();
        let back = SaveData::parse(&d.to_text()).unwrap();
        assert_eq!(back.slots, d.slots);
        assert_eq!(back.lying, d.lying);
        assert_eq!(back.picked, d.picked);
        assert_eq!(back.tilled, d.tilled);
        assert_eq!(back.voxels, d.voxels);
        assert_eq!((back.day, back.hour, back.coins, back.selected, back.rolls), (3, 14.25, 42, 4, 99));
        assert_eq!((back.at, back.yaw, back.pitch, back.time_paused), (d.at, d.yaw, d.pitch, true));
        let p = back.plants[&IVec3::new(-3, 7, 40)];
        assert_eq!((p.crop, p.age), (Crop::Radish, 31.5));
    }

    #[test]
    fn every_item_has_its_own_name() {
        for i in Item::ALL {
            assert_eq!(item_from_key(&item_key(i)), Some(i));
        }
    }

    #[test]
    fn bad_files_are_refused() {
        let text = sample().to_text();
        assert!(SaveData::parse(&text[..text.len() - 6]).is_err(), "cut short");
        assert!(SaveData::parse("").is_err());
        assert!(SaveData::parse(&text.replace("farm-save 1", "farm-save 999")).is_err());
        assert!(SaveData::parse(&text.replace("coins 42", "coins lots")).is_err());
    }

    #[test]
    fn restoring_drops_what_was_dug_and_only_that() {
        let mut w = VoxelWorld::default();
        for x in 0..3 {
            w.chunks.insert(IVec3::X * x * 5, crate::voxel::Chunk::new_empty());
        }
        w.set(IVec3::new(4, 4, 4), Voxel::new(Mat::Stone, 1, 2, 3));
        let v = IVec3::new(5 * 32, 0, 0);
        w.restore_overrides([(IVec3::X * 5, [(v, Voxel::AIR)].into_iter().collect())].into_iter().collect());
        assert!(!w.chunks.contains_key(&IVec3::ZERO) && !w.chunks.contains_key(&(IVec3::X * 5)));
        assert!(w.chunks.contains_key(&(IVec3::X * 10)));
        assert!(w.local_overrides_for(IVec3::ZERO).is_empty());
        assert_eq!(w.local_overrides_for(IVec3::X * 5), vec![(v, Voxel::AIR)]);
        assert!(w.stream_center.is_none());
    }
}
