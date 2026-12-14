//! Bouquet: wander the painted village, pick flowers and odds and ends from
//! the fields, carry them as a bouquet, and decorate every house.
//!
//! Controls
//!   mouse ........ look            WASD ...... walk (Shift to hurry)
//!   E / click .... pick up, or tuck the held item into a house wall
//!   F / right .... hang the whole bouquet on a house
//!   Tab / wheel .. choose which item you're holding
//!   Esc .......... free the mouse
//!
//! `VILLAGE_DEMO=<dir>` plays a short scripted run, saves screenshots to <dir> and quits.

use std::collections::HashMap;
use std::f32::consts::FRAC_PI_2;

use bevy::{
    asset::RenderAssetUsages,
    camera::visibility::RenderLayers,
    core_pipeline::tonemapping::Tonemapping,
    input::mouse::{AccumulatedMouseMotion, AccumulatedMouseScroll},
    light::{CascadeShadowConfigBuilder, NotShadowCaster},
    mesh::Indices,
    prelude::*,
    render::{
        render_resource::PrimitiveTopology,
        view::screenshot::{Screenshot, save_to_disk},
    },
    window::{CursorGrabMode, CursorOptions},
};
use village::{Obj, Rng, game::*, hex, pal, srgb_to_linear, village_objects};

const EYE: f32 = 1.65;
const REACH: f32 = 4.0;
const MAX_BOUQUET: usize = 16;
const DECORATED_AT: u32 = 3;
const VIEW_LAYER: usize = 1;
/// Decorations are a little larger than life so a dressed house reads from across the field.
const DECOR_SCALE: f32 = 1.8;

// generator (Z-up) <-> Bevy (Y-up)
fn bv(p: [f32; 3]) -> Vec3 {
    Vec3::new(p[0], p[2], -p[1])
}
fn to_gen(v: Vec3) -> [f32; 3] {
    [v.x, -v.z, v.y]
}
fn ground_y(x: f32, z: f32) -> f32 {
    game_ground_h(x, -z)
}

fn obj_mesh(o: &Obj) -> Mesh {
    let pos: Vec<[f32; 3]> = o.verts.iter().map(|p| bv(*p).to_array()).collect();
    let col: Vec<[f32; 4]> = o
        .cols
        .iter()
        .map(|c| {
            let l = srgb_to_linear(*c);
            [l[0], l[1], l[2], 1.0]
        })
        .collect();
    let mut idx = Vec::with_capacity(o.faces.len() * 6);
    for f in &o.faces {
        for k in 1..f.len() - 1 {
            idx.extend([f[0], f[k], f[k + 1]]);
        }
    }
    Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::default())
        .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, pos)
        .with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, col)
        .with_inserted_indices(Indices::U32(idx))
        .with_computed_normals()
}

fn srgb(h: u32) -> Color {
    let c = hex(h);
    Color::srgb(c[0], c[1], c[2])
}

// ---------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------

#[derive(Resource)]
struct Village {
    houses: Houses,
    decorations: Vec<u32>,
    won: bool,
}

impl Village {
    fn decorated(&self) -> usize {
        self.decorations.iter().filter(|&&d| d >= DECORATED_AT).count()
    }
}

#[derive(Resource, Default)]
struct Bouquet {
    items: Vec<(ItemKind, u32)>,
    selected: usize,
}

impl Bouquet {
    fn summary(&self) -> String {
        let mut counts: Vec<(ItemKind, usize)> = vec![];
        for (k, _) in &self.items {
            match counts.iter_mut().find(|(c, _)| c == k) {
                Some((_, n)) => *n += 1,
                None => counts.push((*k, 1)),
            }
        }
        counts.sort();
        counts
            .iter()
            .map(|(k, n)| if *n == 1 { format!("1 {}", k.name()) } else { format!("{n} {}", k.plural()) })
            .collect::<Vec<_>>()
            .join(", ")
    }
}

#[derive(Resource)]
struct Art {
    items: HashMap<(ItemKind, u32), Handle<Mesh>>,
    paint: Handle<StandardMaterial>,
    ribbon: Handle<Mesh>,
    ribbon_mat: Handle<StandardMaterial>,
}

#[derive(Resource, Default, Clone, Copy, PartialEq)]
enum Target {
    #[default]
    None,
    Item(Entity),
    House { house: usize, point: Vec3, normal: Vec3 },
}

#[derive(Resource, Default)]
struct Toast {
    text: String,
    left: f32,
}

impl Toast {
    fn say(&mut self, s: impl Into<String>) {
        self.text = s.into();
        self.left = 2.6;
    }
}

#[derive(Component)]
struct Player;
#[derive(Component)]
struct Pickable {
    kind: ItemKind,
    variant: u32,
}
#[derive(Component)]
struct BouquetRoot;
#[derive(Component)]
struct HudText;
#[derive(Component)]
struct HintText;
#[derive(Component)]
struct ToastText;

// ---------------------------------------------------------------------------

fn main() {
    App::new()
        .insert_resource(ClearColor(srgb(pal::SKY_MID)))
        .insert_resource(GlobalAmbientLight { color: srgb(0x9cb4d8), brightness: 1100.0, ..default() })
        .init_resource::<Bouquet>()
        .init_resource::<Target>()
        .init_resource::<Toast>()
        .add_plugins(DefaultPlugins.set(WindowPlugin {
            primary_window: Some(Window { title: "Bouquet — a village in bloom".into(), ..default() }),
            ..default()
        }))
        .add_systems(Startup, (setup_world, setup_hud))
        .add_systems(
            Update,
            (
                (look.run_if(|| std::env::var("VILLAGE_DEMO").is_err()), walk, find_target, interact).chain(),
                animate,
                rebuild_bouquet.run_if(resource_changed::<Bouquet>),
                update_hud,
                demo.run_if(|| std::env::var("VILLAGE_DEMO").is_ok()),
            ),
        )
        .run();
}

fn setup_world(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    let paint = materials.add(StandardMaterial {
        base_color: Color::WHITE,
        perceptual_roughness: 0.95,
        reflectance: 0.15,
        cull_mode: None,
        double_sided: true,
        ..default()
    });
    let sky_paint = materials.add(StandardMaterial {
        base_color: Color::WHITE,
        unlit: true,
        fog_enabled: false,
        ..default()
    });

    let rng = Rng::new(7); // same seed as the painting render
    let mut objs = village_objects(&rng);
    objs.extend(game_ground());
    objs.push(game_grass(&rng));
    objs.push(game_trees(&rng));
    for o in &objs {
        commands.spawn((Mesh3d(meshes.add(obj_mesh(o))), MeshMaterial3d(paint.clone())));
    }
    commands.spawn((Mesh3d(meshes.add(obj_mesh(&game_clouds(&rng)))), MeshMaterial3d(sky_paint), NotShadowCaster));

    // pickables
    let mut items = HashMap::new();
    for k in ItemKind::ALL {
        for v in 0..VARIANTS {
            items.insert((k, v), meshes.add(obj_mesh(&item_mesh(k, v))));
        }
    }
    for it in field_items(&Rng::new(99), 1100) {
        commands.spawn((
            Mesh3d(items[&(it.kind, it.variant)].clone()),
            MeshMaterial3d(paint.clone()),
            Transform::from_translation(bv(it.pos)).with_rotation(Quat::from_rotation_y(it.yaw.to_radians())),
            Pickable { kind: it.kind, variant: it.variant },
        ));
    }
    let ribbon_mat = materials.add(StandardMaterial { base_color: srgb(pal::POPPY), perceptual_roughness: 0.6, ..default() });
    commands.insert_resource(Art {
        items,
        paint,
        ribbon: meshes.add(Torus::new(0.022, 0.042)),
        ribbon_mat,
    });

    let houses = Houses::default();
    commands.insert_resource(Village { decorations: vec![0; houses.len()], houses, won: false });

    // sun from the front right, as in the painting; lights the bouquet too
    commands.spawn((
        DirectionalLight { illuminance: 5200.0, color: srgb(0xfff0d8), shadow_maps_enabled: true, ..default() },
        Transform::default().looking_to(bv([-0.62, 0.55, -0.56]), Vec3::Y),
        CascadeShadowConfigBuilder { first_cascade_far_bound: 12.0, maximum_distance: 140.0, ..default() }.build(),
        RenderLayers::from_layers(&[0, VIEW_LAYER]),
    ));

    // player: eye transform holds yaw + pitch; two cameras so the bouquet draws over the world
    let start = Vec3::new(3.0, 0.0, 42.0);
    let eye = start.with_y(ground_y(start.x, start.z) + EYE);
    commands.spawn((
        Player,
        Transform::from_translation(eye).looking_at(bv([4.0, 8.0, 2.4]), Vec3::Y),
        Visibility::default(),
        children![
            (
                Camera3d::default(),
                Tonemapping::AgX,
                Projection::from(PerspectiveProjection { fov: 70f32.to_radians(), ..default() }),
                DistanceFog {
                    color: srgb(pal::SKY_HORIZON),
                    falloff: FogFalloff::Linear { start: 90.0, end: 900.0 },
                    ..default()
                },
            ),
            (
                Camera3d::default(),
                Camera { order: 1, ..default() },
                Tonemapping::AgX,
                Projection::from(PerspectiveProjection { fov: 55f32.to_radians(), ..default() }),
                RenderLayers::layer(VIEW_LAYER),
            ),
            (
                BouquetRoot,
                Transform::from_xyz(0.36, -0.52, -0.85)
                    .with_rotation(Quat::from_rotation_z(0.3) * Quat::from_rotation_x(-0.3))
                    .with_scale(Vec3::splat(0.8)),
                Visibility::default(),
            ),
        ],
    ));
}

fn setup_hud(mut commands: Commands) {
    let font = |px| TextFont { font_size: FontSize::Px(px), ..default() };
    commands.spawn((
        HudText,
        Text::new(""),
        font(19.0),
        TextColor(srgb(0xfff6e6)),
        TextShadow::default(),
        Node { position_type: PositionType::Absolute, top: px(14), left: px(16), ..default() },
    ));
    commands.spawn((
        HintText,
        Text::new(""),
        font(20.0),
        TextColor(srgb(0xfff6e6)),
        TextShadow::default(),
        TextLayout::justify(Justify::Center),
        Node { position_type: PositionType::Absolute, bottom: px(26), width: percent(100), justify_content: JustifyContent::Center, ..default() },
    ));
    commands.spawn((
        ToastText,
        Text::new(""),
        font(30.0),
        TextColor(srgb(0xfff2d6)),
        TextShadow::default(),
        TextLayout::justify(Justify::Center),
        Node { position_type: PositionType::Absolute, top: percent(28), width: percent(100), justify_content: JustifyContent::Center, ..default() },
    ));
    // crosshair
    commands.spawn((
        Node {
            position_type: PositionType::Absolute,
            left: percent(50),
            top: percent(50),
            width: px(6),
            height: px(6),
            margin: UiRect { left: px(-3), top: px(-3), ..default() },
            border_radius: BorderRadius::MAX,
            ..default()
        },
        BackgroundColor(Color::srgba(1.0, 0.97, 0.9, 0.85)),
    ));
}

// ---------------------------------------------------------------------------
// Moving around
// ---------------------------------------------------------------------------

fn look(
    motion: Res<AccumulatedMouseMotion>,
    cursor: Single<&CursorOptions>,
    mut player: Single<&mut Transform, With<Player>>,
) {
    if cursor.grab_mode == CursorGrabMode::None || motion.delta == Vec2::ZERO {
        return;
    }
    let (yaw, pitch, _) = player.rotation.to_euler(EulerRot::YXZ);
    let yaw = yaw - motion.delta.x * 0.0025;
    let pitch = (pitch - motion.delta.y * 0.002).clamp(-FRAC_PI_2 + 0.05, FRAC_PI_2 - 0.05);
    player.rotation = Quat::from_euler(EulerRot::YXZ, yaw, pitch, 0.0);
}

fn walk(
    keys: Res<ButtonInput<KeyCode>>,
    time: Res<Time>,
    village: Res<Village>,
    mut player: Single<&mut Transform, With<Player>>,
) {
    let (yaw, _, _) = player.rotation.to_euler(EulerRot::YXZ);
    let fwd = Vec3::new(-yaw.sin(), 0.0, -yaw.cos());
    let right = Vec3::new(fwd.z * -1.0, 0.0, fwd.x);
    let mut dir = Vec3::ZERO;
    if keys.pressed(KeyCode::KeyW) || keys.pressed(KeyCode::ArrowUp) {
        dir += fwd;
    }
    if keys.pressed(KeyCode::KeyS) || keys.pressed(KeyCode::ArrowDown) {
        dir -= fwd;
    }
    if keys.pressed(KeyCode::KeyD) || keys.pressed(KeyCode::ArrowRight) {
        dir += right;
    }
    if keys.pressed(KeyCode::KeyA) || keys.pressed(KeyCode::ArrowLeft) {
        dir -= right;
    }
    let speed = if keys.pressed(KeyCode::ShiftLeft) { 8.5 } else { 4.2 };
    let mut p = player.translation + dir.normalize_or_zero() * speed * time.delta_secs();
    // houses are solid; the world ends at the hedgerows
    let g = to_gen(p);
    let (x, y) = village.houses.collide(g[0], g[1], 0.4);
    let (x, y) = (x.clamp(-95.0, 105.0), y.clamp(-105.0, 115.0));
    p = Vec3::new(x, 0.0, -y);
    let target_y = ground_y(p.x, p.z) + EYE;
    p.y = player.translation.y + (target_y - player.translation.y) * (1.0 - (-14.0 * time.delta_secs()).exp());
    player.translation = p;
}

// ---------------------------------------------------------------------------
// Aiming, picking, decorating
// ---------------------------------------------------------------------------

fn find_target(
    player: Single<&Transform, With<Player>>,
    items: Query<(Entity, &Transform, &Pickable)>,
    village: Res<Village>,
    mut target: ResMut<Target>,
) {
    let o = player.translation;
    let d = *player.forward();
    let mut best: Option<(f32, Entity)> = None;
    for (e, t, p) in &items {
        let head = t.translation + Vec3::Y * p.kind.head_height();
        let v = head - o;
        if v.length_squared() > (REACH + 1.0).powi(2) {
            continue;
        }
        let along = v.dot(d);
        if !(0.2..=REACH).contains(&along) {
            continue;
        }
        let perp = (v - d * along).length();
        if perp < 0.14 + 0.035 * along {
            let score = along + perp * 6.0;
            if best.is_none_or(|(s, _)| score < s) {
                best = Some((score, e));
            }
        }
    }
    let house = village.houses.raycast(to_gen(o), to_gen(d), REACH);
    let new = match (best, house) {
        (Some((s, e)), Some(h)) if s < h.t + 0.3 => Target::Item(e),
        (Some((_, e)), None) => Target::Item(e),
        (_, Some(h)) => Target::House { house: h.house, point: bv(h.point), normal: bv(h.normal) },
        (None, None) => Target::None,
    };
    if *target != new {
        *target = new;
    }
}

#[allow(clippy::too_many_arguments)]
fn interact(
    mut commands: Commands,
    keys: Res<ButtonInput<KeyCode>>,
    mouse: Res<ButtonInput<MouseButton>>,
    scroll: Res<AccumulatedMouseScroll>,
    mut cursor: Single<&mut CursorOptions>,
    target: Res<Target>,
    items: Query<&Pickable>,
    art: Res<Art>,
    mut village: ResMut<Village>,
    mut bouquet: ResMut<Bouquet>,
    mut toast: ResMut<Toast>,
) {
    if keys.just_pressed(KeyCode::Escape) {
        cursor.grab_mode = CursorGrabMode::None;
        cursor.visible = true;
    }
    if cursor.grab_mode == CursorGrabMode::None {
        if mouse.just_pressed(MouseButton::Left) {
            cursor.grab_mode = CursorGrabMode::Locked;
            cursor.visible = false;
        }
        return;
    }

    // choose what's in hand
    let n = bouquet.items.len();
    if n > 1 {
        let step = if keys.just_pressed(KeyCode::Tab) || keys.just_pressed(KeyCode::KeyR) {
            1
        } else if keys.just_pressed(KeyCode::KeyQ) {
            -1
        } else if scroll.delta.y.abs() > 0.0 {
            -scroll.delta.y.signum() as i32
        } else {
            0
        };
        if step != 0 {
            bouquet.selected = (bouquet.selected as i32 + step).rem_euclid(n as i32) as usize;
        }
    }

    let primary = keys.just_pressed(KeyCode::KeyE) || mouse.just_pressed(MouseButton::Left);
    let hang = keys.just_pressed(KeyCode::KeyF) || mouse.just_pressed(MouseButton::Right);

    match *target {
        Target::Item(e) if primary => {
            let Ok(p) = items.get(e) else { return };
            if bouquet.items.len() >= MAX_BOUQUET {
                toast.say("Your arms are full! Go and decorate a house.");
                return;
            }
            bouquet.items.push((p.kind, p.variant));
            bouquet.selected = bouquet.items.len() - 1;
            commands.entity(e).despawn();
        }
        Target::House { house, point, normal } if primary => {
            if bouquet.items.is_empty() {
                toast.say("Find something in the fields first");
                return;
            }
            let i = bouquet.selected.min(bouquet.items.len() - 1);
            let (kind, variant) = bouquet.items.remove(i);
            bouquet.selected = i.min(bouquet.items.len().saturating_sub(1));
            tuck(&mut commands, &art, kind, variant, point, normal);
            add_decoration(&mut village, &mut toast, house, 1);
        }
        Target::House { house, point, normal } if hang => {
            if bouquet.items.is_empty() {
                toast.say("Your bouquet is empty");
                return;
            }
            let items = std::mem::take(&mut bouquet.items);
            bouquet.selected = 0;
            hang_bouquet(&mut commands, &art, &items, point, normal);
            add_decoration(&mut village, &mut toast, house, items.len() as u32);
        }
        _ => {}
    }
}

fn add_decoration(village: &mut Village, toast: &mut Toast, house: usize, n: u32) {
    let before = village.decorations[house];
    village.decorations[house] += n;
    if before < DECORATED_AT && village.decorations[house] >= DECORATED_AT {
        let done = village.decorated();
        let total = village.houses.len();
        if done == total && !village.won {
            village.won = true;
            toast.say("The whole village is in bloom!");
        } else {
            toast.say(format!("This house looks lovely ({done}/{total})"));
        }
    }
}

/// Stick one item into a wall or roof.
fn tuck(commands: &mut Commands, art: &Art, kind: ItemKind, variant: u32, point: Vec3, normal: Vec3) {
    let jitter = (point.x * 12.9898 + point.y * 78.233).sin() * 43758.545;
    let spin = jitter.fract() * std::f32::consts::TAU;
    let t = if kind.has_stem() {
        // flowers poke out of the stonework, leaning up toward the light
        let dir = (normal * 0.8 + Vec3::Y * 0.55).normalize();
        Transform::from_translation(point - normal * 0.05)
            .with_rotation(Quat::from_rotation_arc(Vec3::Y, dir) * Quat::from_rotation_y(spin))
            .with_scale(Vec3::splat(DECOR_SCALE))
    } else {
        // shells, feathers and pebbles lie flat against the surface
        Transform::from_translation(point + normal * 0.005)
            .with_rotation(Quat::from_rotation_arc(Vec3::Z, normal) * Quat::from_rotation_z((jitter.fract() - 0.5) * 0.8))
            .with_scale(Vec3::splat(DECOR_SCALE))
    };
    commands.spawn((Mesh3d(art.items[&(kind, variant)].clone()), MeshMaterial3d(art.paint.clone()), t));
}

/// Hang the bouquet upside-down from a ribbon, the way flowers are dried over doors.
fn hang_bouquet(commands: &mut Commands, art: &Art, items: &[(ItemKind, u32)], point: Vec3, normal: Vec3) {
    let dir = (-Vec3::Y + normal * 0.45).normalize();
    let root = commands
        .spawn((
            Transform::from_translation(point + normal * 0.1)
                .with_rotation(Quat::from_rotation_arc(Vec3::Y, dir))
                .with_scale(Vec3::splat(DECOR_SCALE)),
            Visibility::default(),
        ))
        .id();
    for (i, t) in arrange(items, None).into_iter().enumerate() {
        let (k, v) = items[i];
        commands.spawn((Mesh3d(art.items[&(k, v)].clone()), MeshMaterial3d(art.paint.clone()), t, ChildOf(root)));
    }
    commands.spawn((Mesh3d(art.ribbon.clone()), MeshMaterial3d(art.ribbon_mat.clone()), Transform::from_xyz(0.0, 0.07, 0.0), ChildOf(root)));
}

/// Fan items out from a single tie point like a hand-held bunch.
fn arrange(items: &[(ItemKind, u32)], selected: Option<usize>) -> Vec<Transform> {
    let n = items.len() as f32;
    items
        .iter()
        .enumerate()
        .map(|(i, (kind, _))| {
            let a = i as f32 * 2.399_963;
            let s = ((i as f32 + 0.5) / n).sqrt();
            let tilt = 0.06 + 0.5 * s * ((n - 1.0) / 3.0).min(1.0);
            let out = Vec3::new(a.cos(), 0.0, a.sin());
            let axis = Vec3::new(out.z, 0.0, -out.x);
            let rot = Quat::from_axis_angle(axis, tilt) * Quat::from_rotation_y(a);
            let up = rot * Vec3::Y;
            let mut t = Transform::from_rotation(rot);
            if !kind.has_stem() {
                t.translation = up * 0.32;
            }
            if selected == Some(i) {
                t.translation += up * 0.04;
                t.scale = Vec3::splat(1.1);
            }
            t
        })
        .collect()
}

fn rebuild_bouquet(mut commands: Commands, bouquet: Res<Bouquet>, root: Single<Entity, With<BouquetRoot>>, art: Res<Art>) {
    let root = *root;
    commands.entity(root).despawn_related::<Children>();
    if bouquet.items.is_empty() {
        return;
    }
    let ts = arrange(&bouquet.items, Some(bouquet.selected));
    for (i, t) in ts.into_iter().enumerate() {
        let key = bouquet.items[i];
        commands.spawn((
            Mesh3d(art.items[&key].clone()),
            MeshMaterial3d(art.paint.clone()),
            t,
            RenderLayers::layer(VIEW_LAYER),
            NotShadowCaster,
            ChildOf(root),
        ));
    }
    commands.spawn((
        Mesh3d(art.ribbon.clone()),
        MeshMaterial3d(art.ribbon_mat.clone()),
        Transform::from_xyz(0.0, 0.07, 0.0),
        RenderLayers::layer(VIEW_LAYER),
        NotShadowCaster,
        ChildOf(root),
    ));
}

// ---------------------------------------------------------------------------
// Feedback
// ---------------------------------------------------------------------------

fn animate(
    time: Res<Time>,
    keys: Res<ButtonInput<KeyCode>>,
    target: Res<Target>,
    mut items: Query<(Entity, &mut Transform), (With<Pickable>, Without<BouquetRoot>)>,
    mut root: Single<&mut Transform, With<BouquetRoot>>,
    mut last: Local<Option<Entity>>,
) {
    let t = time.elapsed_secs();
    // the targeted find swells gently
    let cur = if let Target::Item(e) = *target { Some(e) } else { None };
    if *last != cur {
        if let Some(Ok((_, mut tr))) = last.map(|e| items.get_mut(e)) {
            tr.scale = Vec3::ONE;
        }
        *last = cur;
    }
    if let Some(Ok((_, mut tr))) = cur.map(|e| items.get_mut(e)) {
        tr.scale = Vec3::splat(1.25 + 0.12 * (t * 6.0).sin());
    }
    // the bouquet sways as you walk
    let walking = [KeyCode::KeyW, KeyCode::KeyA, KeyCode::KeyS, KeyCode::KeyD].iter().any(|k| keys.pressed(*k));
    let amp = if walking { 1.0 } else { 0.25 };
    root.translation = Vec3::new(0.36 + 0.012 * amp * (t * 4.0).sin(), -0.52 + 0.015 * amp * (t * 8.0).sin().abs(), -0.85);
}

fn update_hud(
    time: Res<Time>,
    bouquet: Res<Bouquet>,
    village: Res<Village>,
    target: Res<Target>,
    items: Query<&Pickable>,
    cursor: Single<&CursorOptions>,
    mut toast: ResMut<Toast>,
    mut hud: Single<&mut Text, (With<HudText>, Without<HintText>, Without<ToastText>)>,
    mut hint: Single<&mut Text, (With<HintText>, Without<HudText>, Without<ToastText>)>,
    toast_text: Single<(&mut Text, &mut TextColor), (With<ToastText>, Without<HudText>, Without<HintText>)>,
) {
    let mut s = format!("Bouquet  {}/{}", bouquet.items.len(), MAX_BOUQUET);
    if !bouquet.items.is_empty() {
        s += &format!("\n{}", bouquet.summary());
        let (k, _) = bouquet.items[bouquet.selected.min(bouquet.items.len() - 1)];
        s += &format!("\nIn hand: {}", k.name());
        if bouquet.items.len() > 1 {
            s += "   (Tab / wheel to switch)";
        }
    }
    s += &format!("\n\nHouses decorated  {} / {}", village.decorated(), village.houses.len());
    hud.0 = s;

    hint.0 = if cursor.grab_mode == CursorGrabMode::None {
        "Click to play".into()
    } else {
        match *target {
            Target::Item(e) => match items.get(e) {
                Ok(p) => format!("E  pick the {}", p.kind.name()),
                Err(_) => String::new(),
            },
            Target::House { house, .. } if !bouquet.items.is_empty() => {
                let (k, _) = bouquet.items[bouquet.selected.min(bouquet.items.len() - 1)];
                let left = DECORATED_AT.saturating_sub(village.decorations[house]);
                let need = if left > 0 { format!("      ({left} more to brighten this house)") } else { String::new() };
                format!("E  tuck in the {}     F  hang the whole bouquet{need}", k.name())
            }
            Target::House { .. } => "Bring flowers and finds from the fields to decorate".into(),
            _ => String::new(),
        }
    };

    toast.left -= time.delta_secs();
    let (mut text, mut color) = toast_text.into_inner();
    let a = toast.left.clamp(0.0, 1.0);
    text.0 = if toast.left > 0.0 { toast.text.clone() } else { String::new() };
    color.0 = color.0.with_alpha(a);
}

// ---------------------------------------------------------------------------
// Scripted demo for screenshots: VILLAGE_DEMO=<dir>
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn demo(
    mut commands: Commands,
    mut frame: Local<u32>,
    mut player: Single<&mut Transform, With<Player>>,
    mut cursor: Single<&mut CursorOptions>,
    art: Res<Art>,
    mut village: ResMut<Village>,
    mut bouquet: ResMut<Bouquet>,
    mut toast: ResMut<Toast>,
    mut exit: MessageWriter<AppExit>,
) {
    let dir = std::env::var("VILLAGE_DEMO").unwrap();
    *frame += 1;
    let f = *frame;
    if f == 1 {
        cursor.grab_mode = CursorGrabMode::Locked;
        cursor.visible = false;
        let picks = [
            (ItemKind::Poppy, 0),
            (ItemKind::Daisy, 1),
            (ItemKind::Cornflower, 0),
            (ItemKind::Poppy, 2),
            (ItemKind::Wheat, 1),
            (ItemKind::Feather, 0),
            (ItemKind::Buttercup, 2),
            (ItemKind::Poppy, 1),
        ];
        bouquet.items = picks.to_vec();
    }
    if f == 120 {
        commands.spawn(Screenshot::primary_window()).observe(save_to_disk(format!("{dir}/game_field.png")));
    }
    if f == 130 {
        // walk up to the bright house and decorate it
        let house = &village.houses.houses[2];
        let (hx, hy) = (house.x, house.y);
        let r = house.rot.to_radians();
        let n = [r.sin(), -r.cos()]; // front face normal
        let (px, py) = (hx + n[0] * 9.0 + 2.5 * r.cos(), hy + n[1] * 9.0 + 2.5 * r.sin());
        let eye = Vec3::new(px, ground_y(px, -py) + EYE, -py);
        **player = Transform::from_translation(eye).looking_at(bv([hx, hy, 2.6]), Vec3::Y);
        let rng = Rng::new(5);
        let mut placed = 0;
        for k in 0..26 {
            let tx = hx + r.cos() * rng.range(-3.6, 3.6);
            let ty = hy + r.sin() * rng.range(-3.6, 3.6);
            let tz = if k < 18 { rng.range(0.3, 1.2) } else { rng.range(2.0, 3.6) };
            let aim = bv([tx + n[0] * 2.8, ty + n[1] * 2.8, tz]) - eye;
            if let Some(h) = village.houses.raycast(to_gen(eye), to_gen(aim), 20.0) {
                let kind = ItemKind::ALL[(rng.next() % 8) as usize];
                tuck(&mut commands, &art, kind, (rng.next() % 3) as u32, bv(h.point), bv(h.normal));
                placed += 1;
            }
        }
        // a dried bunch over the door
        let aim = bv([hx - 1.2 * r.cos(), hy - 1.2 * r.sin(), 2.4]) - eye;
        if let Some(h) = village.houses.raycast(to_gen(eye), to_gen(aim), 20.0) {
            let bunch = [(ItemKind::Wheat, 0), (ItemKind::Poppy, 0), (ItemKind::Wheat, 2), (ItemKind::Daisy, 0), (ItemKind::Cornflower, 1), (ItemKind::Wheat, 1)];
            hang_bouquet(&mut commands, &art, &bunch, bv(h.point), bv(h.normal));
        }
        add_decoration(&mut village, &mut toast, 2, placed);
        bouquet.selected = 3;
    }
    if f == 240 {
        commands.spawn(Screenshot::primary_window()).observe(save_to_disk(format!("{dir}/game_house.png")));
    }
    if f == 280 {
        exit.write(AppExit::Success);
    }
}
