//! The map editor. Press E to step out of the game and into it.
//!
//! Controls (while editing)
//!   right-drag ..... look around        WASD, Space/C .. fly (Shift faster)
//!   catalogue ...... click an entry to pick it, again to put it down
//!   click ground ... place what's picked
//!   click a thing .. select it; drag to move it
//!   wheel .......... make the selected thing bigger / smaller
//!   , / . .......... turn it          R ........ grow a new one (reseed)
//!   Delete ......... remove it        K ........ keep it as a favourite
//!   Ctrl/Cmd+Z ..... undo             Esc ...... put down / deselect
//!   E .............. back to the game
//!
//! Every change is written to map.txt at once (see `map.rs`). A tree that
//! changes is regrown in the background; the old one stays until the new one
//! is ready. Grass round a new tree's foot clears, and its trunk becomes
//! solid to walk into, the next time the game starts.

use std::collections::HashMap;

use bevy::{
    input::mouse::{AccumulatedMouseMotion, AccumulatedMouseScroll},
    prelude::*,
    tasks::{AsyncComputeTaskPool, Task, futures::check_ready},
    window::{CursorGrabMode, CursorOptions, PrimaryWindow},
};

use crate::farm::{self, TreeLooks};
use crate::map::{self, Entry, Item, Kind, Placed};
use crate::terrain::{self, WorldAssets};
use crate::Player;

/// Whether the editor is open.
#[derive(Resource, Default)]
pub struct Editing(pub bool);

/// The map being edited, and what's picked and selected.
#[derive(Resource)]
struct Doc {
    items: Vec<Item>,
    next_id: u32,
    undo: Vec<Vec<Item>>,
    catalogue: Vec<Entry>,
    catalogue_changed: bool,
    armed: Option<usize>,
    selected: Option<u32>,
    drag: Option<Drag>,
    /// when each thing last changed, so a tree isn't regrown on every
    /// notch of the wheel
    touched: HashMap<u32, f32>,
    seed_dice: u32,
    status: String,
}

struct Drag {
    id: u32,
    /// where it was, and where on the ground it was grabbed
    from: Vec2,
    grab: Vec2,
    before: Vec<Item>,
    moved: bool,
}

impl Doc {
    fn get(&self, id: u32) -> Option<&Item> {
        self.items.iter().find(|i| i.id == id)
    }

    fn get_mut(&mut self, id: u32) -> Option<&mut Item> {
        self.items.iter_mut().find(|i| i.id == id)
    }

    /// Remember the map as it is, to come back to with undo.
    fn checkpoint(&mut self) {
        self.undo.push(self.items.clone());
        if self.undo.len() > 100 {
            self.undo.remove(0);
        }
    }

    fn commit(&mut self, now: f32, id: Option<u32>) {
        if let Some(id) = id {
            self.touched.insert(id, now);
        }
        map::save(&self.items);
    }

    fn new_seed(&mut self) -> u32 {
        self.seed_dice = terrain::pcg(self.seed_dice.wrapping_add(0x9e37_79b9));
        self.seed_dice % 1_000_000
    }
}

/// What's in the world right now for each placed thing, and trees regrowing.
#[derive(Resource, Default)]
struct Shown {
    now: HashMap<u32, (Item, Vec<Entity>)>,
    growing: HashMap<u32, (Item, Task<[Option<Mesh>; 3]>)>,
}

// ---------------------------------------------------------------------------
// The panel
// ---------------------------------------------------------------------------

#[derive(Component)]
struct EditorUi;

#[derive(Component)]
struct CatalogueList;

#[derive(Component)]
struct CatalogueButton(usize);

#[derive(Component)]
struct StatusText;

fn text(s: &str, size: f32, colour: Color) -> impl Bundle {
    (Text::new(s), TextFont { font_size: FontSize::Px(size), ..default() }, TextColor(colour), TextShadow::default())
}

const PANEL: Color = Color::srgba(0.06, 0.05, 0.04, 0.72);
const BUTTON: Color = Color::srgba(0.22, 0.20, 0.17, 0.6);
const BUTTON_HOVER: Color = Color::srgba(0.36, 0.32, 0.26, 0.8);
const BUTTON_ARMED: Color = Color::srgba(0.55, 0.42, 0.16, 0.95);

fn setup_ui(mut commands: Commands, editing: Res<Editing>) {
    let shown = if editing.0 { Visibility::Inherited } else { Visibility::Hidden };
    commands
        .spawn((
            EditorUi,
            Node {
                position_type: PositionType::Absolute,
                top: px(44),
                left: px(12),
                width: px(260),
                flex_direction: FlexDirection::Column,
                padding: UiRect::all(px(10)),
                row_gap: px(5),
                ..default()
            },
            BackgroundColor(PANEL),
            shown,
        ))
        .with_children(|p| {
            p.spawn(text("Map editor", 20.0, Color::srgb(1.0, 0.96, 0.85)));
            p.spawn(text("Catalogue", 14.0, Color::srgba(1.0, 0.96, 0.85, 0.7)));
            p.spawn((CatalogueList, Node { flex_direction: FlexDirection::Column, row_gap: px(3), ..default() }));
            p.spawn((StatusText, text("", 14.0, Color::srgb(1.0, 0.93, 0.72))));
            p.spawn(text(
                "right-drag look   WASD fly\n\
                 click ground: place\n\
                 click thing: select, drag: move\n\
                 wheel size   , . turn\n\
                 R new seed   Del remove\n\
                 K keep as favourite\n\
                 Ctrl/Cmd+Z undo\n\
                 Esc put down   E back to game",
                12.5,
                Color::srgba(1.0, 0.98, 0.92, 0.75),
            ));
        });
}

/// (Re)fill the catalogue list when it changes.
fn fill_catalogue(mut commands: Commands, mut doc: ResMut<Doc>, list: Single<Entity, With<CatalogueList>>, mut first: Local<bool>) {
    if *first && !doc.catalogue_changed {
        return;
    }
    *first = true;
    doc.catalogue_changed = false;
    commands.entity(*list).despawn_children();
    commands.entity(*list).with_children(|p| {
        for (i, e) in doc.catalogue.iter().enumerate() {
            let tag = match (e.kind, e.seed) {
                (Kind::Rock, _) => "rock".to_string(),
                (Kind::Tree(tk), Some(s)) => format!("{} {:.2}  #{s}", tk.word(), e.size),
                (Kind::Tree(tk), None) => format!("{} {:.2}", tk.word(), e.size),
            };
            p.spawn((
                CatalogueButton(i),
                Node { padding: UiRect::axes(px(8), px(4)), justify_content: JustifyContent::SpaceBetween, ..default() },
                BackgroundColor(BUTTON),
            ))
            .with_children(|b| {
                b.spawn(text(&e.name, 15.0, Color::srgb(1.0, 0.98, 0.93)));
                b.spawn(text(&tag, 12.0, Color::srgba(1.0, 0.98, 0.93, 0.6)));
            });
        }
    });
}

/// Is the pointer over this bit of the panel? (physical pixels)
fn under(node: &ComputedNode, at: &UiGlobalTransform, cursor: Option<Vec2>, shown: bool) -> bool {
    shown && cursor.is_some_and(|c| node.contains_point(*at, c))
}

fn catalogue_clicks(
    mut doc: ResMut<Doc>,
    mouse: Res<ButtonInput<MouseButton>>,
    window: Single<&Window, With<PrimaryWindow>>,
    mut buttons: Query<(&CatalogueButton, &ComputedNode, &UiGlobalTransform, &mut BackgroundColor)>,
) {
    let cursor = window.physical_cursor_position();
    for (b, node, at, mut bg) in &mut buttons {
        let over = under(node, at, cursor, true);
        if over && mouse.just_pressed(MouseButton::Left) && doc.drag.is_none() {
            // pick it, or put it down if it was picked already
            if doc.armed == Some(b.0) {
                doc.armed = None;
            } else {
                doc.armed = Some(b.0);
                doc.selected = None;
            }
        }
        let want = if doc.armed == Some(b.0) {
            BUTTON_ARMED
        } else if over {
            BUTTON_HOVER
        } else {
            BUTTON
        };
        if bg.0 != want {
            bg.0 = want;
        }
    }
}

fn show_status(doc: Res<Doc>, shown: Res<Shown>, mut status: Single<&mut Text, With<StatusText>>) {
    let mut s = String::new();
    if let Some(e) = doc.armed.and_then(|i| doc.catalogue.get(i)) {
        s += &format!("placing: {}\n", e.name);
    }
    if let Some(it) = doc.selected.and_then(|id| doc.get(id)) {
        s += &format!("selected: {} {:.2}  #{}\nat {:.0}, {:.0}\n", it.kind.word(), it.size, it.seed, it.at.x, it.at.y);
    }
    if !shown.growing.is_empty() {
        s += &format!("growing {} tree{}...\n", shown.growing.len(), if shown.growing.len() == 1 { "" } else { "s" });
    }
    s += &doc.status;
    if status.0 != s {
        status.0 = s;
    }
}

// ---------------------------------------------------------------------------
// Opening, closing, looking about
// ---------------------------------------------------------------------------

fn toggle(
    keys: Res<ButtonInput<KeyCode>>,
    mut editing: ResMut<Editing>,
    mut cursor: Single<&mut CursorOptions>,
    mut player: Single<&mut Player>,
    mut ui: Single<&mut Visibility, With<EditorUi>>,
    mut was_flying: Local<bool>,
) {
    if !keys.just_pressed(KeyCode::KeyE) {
        return;
    }
    editing.0 = !editing.0;
    if editing.0 {
        cursor.grab_mode = CursorGrabMode::None;
        cursor.visible = true;
        *was_flying = player.flying;
        player.flying = true;
        **ui = Visibility::Inherited;
    } else {
        player.flying = *was_flying;
        **ui = Visibility::Hidden;
    }
}

/// Hold the right button and move the mouse to look.
fn look(mouse: Res<ButtonInput<MouseButton>>, motion: Res<AccumulatedMouseMotion>, mut player: Single<&mut Transform, With<Player>>) {
    if !mouse.pressed(MouseButton::Right) || motion.delta == Vec2::ZERO {
        return;
    }
    let (yaw, pitch, _) = player.rotation.to_euler(EulerRot::YXZ);
    let yaw = yaw - motion.delta.x * 0.004;
    let pitch = (pitch - motion.delta.y * 0.003).clamp(-1.5, 1.5);
    player.rotation = Quat::from_euler(EulerRot::YXZ, yaw, pitch, 0.0);
}

// ---------------------------------------------------------------------------
// Pointing at things
// ---------------------------------------------------------------------------

/// Where the pointer is: the ray through it, the ground it falls on, and the
/// placed thing it's over (the nearest).
#[derive(Resource, Default)]
struct Pointer {
    ray: Option<Ray3d>,
    ground: Option<Vec3>,
    over: Option<u32>,
    on_panel: bool,
}

fn ground_hit(ray: Ray3d) -> Option<Vec3> {
    let above = |t: f32| {
        let p = ray.get_point(t);
        p.y - terrain::height(p.xz())
    };
    let (mut t0, mut t) = (0.0, 0.0);
    let mut step = 0.25;
    while t < 900.0 {
        t += step;
        if above(t) < 0.0 {
            // narrow it down
            let (mut a, mut b) = (t0, t);
            for _ in 0..12 {
                let m = 0.5 * (a + b);
                if above(m) < 0.0 { b = m } else { a = m }
            }
            return Some(ray.get_point(b));
        }
        t0 = t;
        step = (step * 1.08).min(4.0);
    }
    None
}

/// The nearest point between a ray and a vertical segment: how far from the
/// segment, and how far along the ray.
fn ray_to_upright(ray: Ray3d, base: Vec3, h: f32) -> (f32, f32) {
    let mut best = (f32::MAX, f32::MAX);
    for k in 0..=12 {
        let p = base + Vec3::Y * h * k as f32 / 12.0;
        let t = (p - ray.origin).dot(*ray.direction).max(0.0);
        let d = ray.get_point(t).distance(p);
        if d < best.0 {
            best = (d, t);
        }
    }
    best
}

fn point(
    mut pointer: ResMut<Pointer>,
    doc: Res<Doc>,
    window: Single<&Window, With<PrimaryWindow>>,
    camera: Query<(&Camera, &GlobalTransform), With<crate::meadow::MeadowCamera>>,
    panel: Single<(&ComputedNode, &UiGlobalTransform), With<EditorUi>>,
) {
    let on_panel = under(panel.0, panel.1, window.physical_cursor_position(), true);
    *pointer = Pointer { on_panel, ..default() };
    let (Some(cursor), Ok((cam, gt))) = (window.cursor_position(), camera.single()) else { return };
    let Ok(ray) = cam.viewport_to_world(gt, cursor) else { return };
    pointer.ray = Some(ray);
    pointer.ground = ground_hit(ray);
    // a trunk, or anywhere in the middle of a crown, or on a rock
    let mut best: Option<(f32, u32)> = None;
    for it in &doc.items {
        let base = Vec3::new(it.at.x, terrain::height(it.at), it.at.y);
        let (d, t) = ray_to_upright(ray, base, it.height());
        let reach = match it.kind {
            Kind::Tree(_) => it.reach() * 0.65,
            Kind::Rock => it.reach() + 0.4,
        };
        if d < reach && best.is_none_or(|(bt, _)| t < bt) {
            best = Some((t, it.id));
        }
    }
    pointer.over = best.map(|b| b.1);
}

// ---------------------------------------------------------------------------
// Editing
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn edit(
    keys: Res<ButtonInput<KeyCode>>,
    mouse: Res<ButtonInput<MouseButton>>,
    scroll: Res<AccumulatedMouseScroll>,
    time: Res<Time>,
    pointer: Res<Pointer>,
    mut doc: ResMut<Doc>,
) {
    let now = time.elapsed_secs();
    let ctrl = keys.any_pressed([KeyCode::ControlLeft, KeyCode::ControlRight, KeyCode::SuperLeft, KeyCode::SuperRight]);

    if keys.just_pressed(KeyCode::Escape) {
        doc.armed = None;
        doc.selected = None;
    }
    if ctrl && keys.just_pressed(KeyCode::KeyZ) {
        if let Some(prev) = doc.undo.pop() {
            for it in &prev {
                doc.touched.insert(it.id, now - 1.0);
            }
            doc.items = prev;
            doc.drag = None;
            doc.selected = doc.selected.filter(|id| doc.get(*id).is_some());
            doc.status = "undone".into();
            doc.commit(now, None);
        }
    }

    // clicks in the world (not on the panel)
    if mouse.just_pressed(MouseButton::Left) && !pointer.on_panel {
        if let (Some(id), None) = (pointer.over, doc.armed) {
            // grab it, to move it
            doc.selected = Some(id);
            let from = doc.get(id).unwrap().at;
            let grab = pointer.ground.map(|g| g.xz()).unwrap_or(from);
            let before = doc.items.clone();
            doc.drag = Some(Drag { id, from, grab, before, moved: false });
        } else if let (Some(i), Some(g)) = (doc.armed, pointer.ground) {
            let e = doc.catalogue[i].clone();
            doc.checkpoint();
            let id = doc.next_id;
            doc.next_id += 1;
            let seed = e.seed.unwrap_or_else(|| doc.new_seed());
            let turn = if e.seed.is_some() { 0.0 } else { (seed % 628) as f32 / 100.0 };
            doc.items.push(Item { id, kind: e.kind, at: g.xz(), size: e.size, lean: e.lean, turn, seed });
            doc.selected = Some(id);
            doc.status = format!("placed {}", e.name.to_lowercase());
            doc.commit(now, Some(id));
        } else {
            doc.selected = None;
        }
    }
    // dragging
    if let Some(drag) = doc.drag.as_ref() {
        let (id, from, grab) = (drag.id, drag.from, drag.grab);
        if mouse.pressed(MouseButton::Left) {
            if let Some(g) = pointer.ground {
                let to = from + (g.xz() - grab);
                if to.distance(from) > 0.15 {
                    doc.drag.as_mut().unwrap().moved = true;
                }
                if doc.drag.as_ref().unwrap().moved {
                    doc.get_mut(id).unwrap().at = to;
                    doc.touched.insert(id, now);
                }
            }
        } else {
            let drag = doc.drag.take().unwrap();
            if drag.moved {
                doc.undo.push(drag.before);
                doc.status = "moved".into();
                doc.commit(now, Some(id));
            }
        }
    }

    // changes to the selected thing
    let Some(id) = doc.selected else { return };
    if doc.get(id).is_none() {
        doc.selected = None;
        return;
    }
    let notches = scroll.delta.y;
    if notches.abs() > 0.0 && !pointer.on_panel {
        if !doc.touched.get(&id).is_some_and(|t| now - t < 0.6) {
            doc.checkpoint();
        }
        let it = doc.get_mut(id).unwrap();
        let k = (1.0 + 0.04 * notches.signum() * notches.abs().min(3.0)).max(0.5);
        it.size = match it.kind {
            Kind::Tree(_) => (it.size * k).clamp(0.25, 1.4),
            Kind::Rock => (it.size * k).clamp(0.3, 5.0),
        };
        doc.status = String::new();
        doc.commit(now, Some(id));
    }
    let turn = (keys.just_pressed(KeyCode::Period) as i32 - keys.just_pressed(KeyCode::Comma) as i32) as f32;
    if turn != 0.0 {
        doc.checkpoint();
        doc.get_mut(id).unwrap().turn += turn * std::f32::consts::FRAC_PI_4;
        doc.commit(now, Some(id));
    }
    if keys.just_pressed(KeyCode::KeyR) {
        doc.checkpoint();
        let seed = doc.new_seed();
        doc.get_mut(id).unwrap().seed = seed;
        doc.status = format!("new seed #{seed}");
        doc.commit(now, Some(id));
    }
    if keys.just_pressed(KeyCode::KeyK) {
        let it = *doc.get(id).unwrap();
        let name = format!("{} #{}", it.kind.label(), it.seed);
        let e = map::add_favourite(&it, &name);
        doc.catalogue.push(e);
        doc.catalogue_changed = true;
        doc.status = format!("kept {name} in the catalogue");
    }
    if keys.any_just_pressed([KeyCode::Delete, KeyCode::Backspace]) {
        doc.checkpoint();
        doc.items.retain(|i| i.id != id);
        doc.selected = None;
        doc.status = "removed".into();
        doc.commit(now, None);
    }
}

// ---------------------------------------------------------------------------
// Keeping the world in step with the map
// ---------------------------------------------------------------------------

/// How long a tree's changes must settle before it's regrown.
const SETTLE: f32 = 0.35;

#[allow(clippy::too_many_arguments)]
fn sync_world(
    mut commands: Commands,
    mut shown: ResMut<Shown>,
    doc: Res<Doc>,
    time: Res<Time>,
    mut meshes: ResMut<Assets<Mesh>>,
    looks: Option<Res<TreeLooks>>,
    world: Option<Res<WorldAssets>>,
    mut transforms: Query<&mut Transform, With<Placed>>,
) {
    let (Some(looks), Some(world)) = (looks, world) else { return };
    let now = time.elapsed_secs();
    let pool = AsyncComputeTaskPool::get();

    // gone from the map: gone from the world
    let gone: Vec<u32> = shown.now.keys().copied().filter(|id| doc.get(*id).is_none()).collect();
    for id in gone {
        for e in shown.now.remove(&id).unwrap().1 {
            commands.entity(e).despawn();
        }
        shown.growing.remove(&id);
    }
    shown.growing.retain(|id, _| doc.get(*id).is_some());

    for it in &doc.items {
        let current = shown.now.get(&it.id).map(|(i, _)| *i);
        if current == Some(*it) {
            continue;
        }
        match it.kind {
            Kind::Rock => {
                if let Some((_, old)) = shown.now.remove(&it.id) {
                    for e in old {
                        commands.entity(e).despawn();
                    }
                }
                let h = terrain::height(it.at);
                let s = it.size;
                let t = Transform::from_translation(Vec3::new(it.at.x, h - 0.2 * s, it.at.y))
                    .with_rotation(Quat::from_rotation_y(it.turn + (it.seed % 100) as f32 * 0.063))
                    .with_scale(Vec3::new(s, s * (0.55 + 0.3 * ((it.seed / 7) % 10) as f32 / 10.0), s * 0.9));
                let e = commands
                    .spawn((Mesh3d(world.props.get(it.seed % crate::props::VARIANTS, 0)), MeshMaterial3d(world.prop_material.clone()), t, Placed(it.id)))
                    .id();
                shown.now.insert(it.id, (*it, vec![e]));
            }
            Kind::Tree(_) => {
                // while it's dragged about, carry the old tree along with it
                if let Some((was, ents)) = shown.now.get(&it.id) {
                    let d = it.at - was.at;
                    let dy = terrain::height(it.at) - terrain::height(was.at);
                    for e in ents {
                        if let Ok(mut tf) = transforms.get_mut(*e) {
                            tf.translation = Vec3::new(d.x, dy, d.y);
                        }
                    }
                }
                let settled = doc.touched.get(&it.id).is_none_or(|t| now - t >= SETTLE);
                let already = shown.growing.get(&it.id).is_some_and(|(g, _)| g == it);
                let dragging = doc.drag.as_ref().is_some_and(|d| d.id == it.id);
                if settled && !already && !dragging {
                    let item = *it;
                    let task = pool.spawn(async move { farm::tree_meshes(&farm::build_tree(&item).1) });
                    shown.growing.insert(it.id, (item, task));
                }
            }
        }
    }

    // trees that have finished growing take their places
    let mut done = vec![];
    for (id, (item, task)) in shown.growing.iter_mut() {
        if let Some(parts) = check_ready(task) {
            done.push((*id, *item, parts));
        }
    }
    for (id, item, parts) in done {
        shown.growing.remove(&id);
        if doc.get(id) != Some(&item) {
            continue; // changed again meanwhile: it'll be grown afresh
        }
        if let Some((_, old)) = shown.now.remove(&id) {
            for e in old {
                commands.entity(e).despawn();
            }
        }
        let ents = farm::spawn_tree(&mut commands, &mut meshes, &looks, id, parts, Transform::default());
        shown.now.insert(id, (item, ents));
    }
}

/// Rings on the ground: what's under the pointer, what's selected, and where
/// the picked thing would go.
fn draw(mut gizmos: Gizmos, doc: Res<Doc>, pointer: Res<Pointer>, editing: Res<Editing>) {
    if !editing.0 {
        return;
    }
    let ring = |gizmos: &mut Gizmos, at: Vec2, r: f32, colour: Color| {
        let pts = (0..=48).map(|k| {
            let a = k as f32 / 48.0 * std::f32::consts::TAU;
            let p = at + Vec2::new(a.cos(), a.sin()) * r;
            Vec3::new(p.x, terrain::height(p) + 0.12, p.y)
        });
        gizmos.linestrip(pts, colour);
    };
    let upright = |gizmos: &mut Gizmos, it: &Item, colour: Color| {
        let base = Vec3::new(it.at.x, terrain::height(it.at), it.at.y);
        gizmos.line(base, base + Vec3::Y * it.height(), colour);
    };
    if let Some(it) = pointer.over.and_then(|id| doc.get(id)) {
        if doc.selected != Some(it.id) && doc.armed.is_none() {
            ring(&mut gizmos, it.at, it.reach(), Color::srgba(1.0, 1.0, 1.0, 0.6));
        }
    }
    if let Some(it) = doc.selected.and_then(|id| doc.get(id)) {
        let gold = Color::srgb(1.0, 0.82, 0.25);
        ring(&mut gizmos, it.at, it.reach(), gold);
        ring(&mut gizmos, it.at, (it.reach() * 0.08).max(0.4), gold);
        upright(&mut gizmos, it, gold);
    }
    if let (Some(e), Some(g)) = (doc.armed.and_then(|i| doc.catalogue.get(i)), pointer.ground) {
        if !pointer.on_panel {
            let ghost = Item { id: u32::MAX, kind: e.kind, at: g.xz(), size: e.size, lean: e.lean, turn: 0.0, seed: 0 };
            let c = Color::srgba(0.6, 1.0, 0.7, 0.85);
            ring(&mut gizmos, ghost.at, ghost.reach(), c);
            upright(&mut gizmos, &ghost, c);
        }
    }
}

// ---------------------------------------------------------------------------

fn setup(mut commands: Commands, placed: Query<(Entity, &Placed)>) {
    let items = farm::farm().items.clone();
    let mut shown = Shown::default();
    // the trees the farm already grew at start
    for (e, p) in &placed {
        if let Some(it) = items.iter().find(|i| i.id == p.0) {
            shown.now.entry(p.0).or_insert((*it, vec![])).1.push(e);
        }
    }
    let next_id = items.iter().map(|i| i.id + 1).max().unwrap_or(0);
    let selected = std::env::var("VILLAGE_EDITOR").ok().and(items.first().map(|i| i.id));
    commands.insert_resource(Doc {
        items,
        next_id,
        undo: vec![],
        catalogue: map::catalogue(),
        catalogue_changed: false,
        armed: None,
        selected,
        drag: None,
        touched: HashMap::new(),
        seed_dice: next_id.wrapping_mul(7919) ^ 0x51ed,
        status: String::new(),
    });
    commands.insert_resource(shown);
}

/// VILLAGE_EDITOR=test (in renders): place a young oak and a boulder by the
/// gate through the same path as the editor does, without saving the map.
fn test_edits(mut doc: ResMut<Doc>, mut done: Local<bool>) {
    if *done || std::env::var("VILLAGE_EDITOR").ok().as_deref() != Some("test") {
        return;
    }
    *done = true;
    let id = doc.next_id;
    doc.next_id += 2;
    doc.items.push(Item { id, kind: Kind::Tree(crate::trees::TreeKind::PastureOak), at: Vec2::new(-12.0, 4.0), size: 0.45, lean: Vec2::ZERO, turn: 0.0, seed: 4242 });
    doc.items.push(Item { id: id + 1, kind: Kind::Rock, at: Vec2::new(-4.0, 0.5), size: 1.8, lean: Vec2::ZERO, turn: 0.0, seed: 7 });
    doc.selected = Some(id);
    info!("editor test: placed an oak and a boulder");
}

pub struct EditorPlugin {
    /// a window to edit in (not when making renders)
    pub interactive: bool,
}

impl Plugin for EditorPlugin {
    fn build(&self, app: &mut App) {
        // VILLAGE_EDITOR=1: start with the editor open (renders show its panel)
        let open = std::env::var("VILLAGE_EDITOR").is_ok();
        app.insert_resource(Editing(open))
            .init_resource::<Pointer>()
            .add_systems(Startup, setup_ui)
            .add_systems(PostStartup, setup)
            .add_systems(Update, (fill_catalogue, sync_world, draw));
        if self.interactive {
            let editing = |e: Res<Editing>| e.0;
            app.add_systems(Update, toggle.before(fill_catalogue))
                .add_systems(Update, (catalogue_clicks, look, point, edit, show_status).chain().after(toggle).run_if(editing));
        } else {
            app.add_systems(Update, (test_edits, show_status));
        }
    }
}
