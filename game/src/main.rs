//! The farm: an old fenced yard by a river, painted in grass and light. Dig
//! the ground, sow radishes and sunflowers, harvest them for more seed.
//!
//! Controls
//!   mouse ........ look            WASD ...... walk (Shift to hurry)
//!   F ............ fly / walk      Space / C . up / down while flying
//!   P ............ cycle the paint style (clean, pixels, dots)
//!   [ / ] ........ smaller / larger pixels or dots
//!   B ............ cycle the bloom (off, soft, strong)
//!   1-9 / wheel .. pick a hotbar slot
//!   click ........ dig, sow, harvest or pick up where you look
//!   Q ............ put down what you hold (Ctrl+Q all of it)
//!   T (hold) ..... let time pass quickly
//!   Esc .......... free the mouse
//!   E ............ the map editor: place trees and rocks (see editor.rs)
//!
//! `VILLAGE_SHOTS=<dir>` renders a set of views without opening a window,
//! saves them to <dir> and quits. `VILLAGE_STYLE=clean|pixels|dots` picks the
//! starting style; `VILLAGE_EV` overrides the exposure.

mod crops;
mod editor;
mod farm;
mod hands;
mod inventory_ui;
mod items;
mod light;
mod map;
mod meadow;
mod paint;
mod props;
mod terrain;

use std::f32::consts::FRAC_PI_2;
use std::time::{Duration, Instant};

use bevy::{
    app::ScheduleRunnerPlugin,
    camera::{Exposure, Hdr, RenderTarget},
    core_pipeline::tonemapping::Tonemapping,
    input::mouse::AccumulatedMouseMotion,
    light::{CascadeShadowConfigBuilder, DirectionalLightShadowMap},
    pbr::{DistanceFog, FogFalloff},
    post_process::bloom::{Bloom, BloomCompositeMode, BloomPrefilter},
    prelude::*,
    render::{
        render_resource::{TextureFormat, TextureUsages},
        view::screenshot::{Screenshot, save_to_disk},
    },
    window::{CursorGrabMode, CursorOptions, ExitCondition},
    winit::WinitPlugin,
};

use light::Look;
use paint::{Paint, Style};

const EYE: f32 = 1.65;
/// How far from the farm you can walk.
const BOUNDS: f32 = 170.0;
const SHOT_SIZE: (u32, u32) = (1600, 900);

/// A shader with the procedural world appended, so it can ask what grows where.
pub fn world_shader(src: &str, name: &str) -> Shader {
    Shader::from_wesl(format!("{src}\n{}\n{}", include_str!("world.wgsl"), farm::farm().wgsl()), format!("village_game/{name}"))
}

fn env_or(key: &str, default: f32) -> f32 {
    std::env::var(key).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn shots_dir() -> Option<String> {
    std::env::var("VILLAGE_SHOTS").ok()
}

#[derive(Component)]
pub struct Player {
    pub flying: bool,
}

#[derive(Component)]
struct HudText;

/// The current paint style and its size multiplier, and the bloom.
#[derive(Resource)]
struct Brush {
    style: Style,
    scale: f32,
    bloom: usize,
}

/// Bloom strengths B cycles through: off, soft, strong.
const BLOOMS: [f32; 3] = [0.0, 0.12, 0.3];

/// Where renders go, in windowless mode.
#[derive(Resource)]
struct ShotTarget(Handle<Image>);

fn main() {
    let headless = shots_dir().is_some();
    let mut app = App::new();
    let look = Look { ev100: env_or("VILLAGE_EV", Look::default().ev100), ..default() };
    app.insert_resource(GlobalAmbientLight { color: look.sky_light, brightness: look.sky_brightness, ..default() })
        .insert_resource(DirectionalLightShadowMap { size: 4096 })
        .insert_resource(ClearColor(look.fog))
        .insert_resource(look)
        .insert_resource(Brush {
            style: std::env::var("VILLAGE_STYLE").ok().and_then(|s| Style::parse(&s)).unwrap_or_default(),
            scale: 1.0,
            bloom: env_or("VILLAGE_BLOOM", 1.0) as usize % BLOOMS.len(),
        });
    if headless {
        app.add_plugins((
            DefaultPlugins
                .set(WindowPlugin { primary_window: None, exit_condition: ExitCondition::DontExit, ..default() })
                .disable::<WinitPlugin>(),
            ScheduleRunnerPlugin::run_loop(Duration::ZERO),
        ));
    } else {
        app.add_plugins(DefaultPlugins.set(WindowPlugin {
            primary_window: Some(Window { title: "Farm".into(), ..default() }),
            ..default()
        }));
    }
    app.add_plugins((meadow::MeadowPlugin, light::LightPlugin, paint::PaintPlugin, terrain::TerrainPlugin, farm::FarmPlugin))
        .add_plugins((
            crops::CropsPlugin { demo: headless },
            items::ItemsPlugin { stocked: headless },
            hands::HandsPlugin,
            inventory_ui::InventoryUiPlugin { interactive: !headless },
            editor::EditorPlugin { interactive: !headless },
        ))
        .add_systems(Startup, (terrain::setup_assets, setup_scene))
        .add_systems(Update, apply_brush)
        .add_systems(Update, (look_around, walk, controls, update_hud).run_if(|| shots_dir().is_none()))
        .add_systems(Update, shots.run_if(|| shots_dir().is_some()))
        .run();
}

fn setup_scene(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut skies: ResMut<Assets<light::SkyDome>>,
    mut images: ResMut<Assets<Image>>,
    look: Res<Look>,
) {
    light::spawn_sky(&mut commands, &mut meshes, &mut skies, &look);
    commands.spawn((
        DirectionalLight { illuminance: look.sun_lux, color: look.sun_colour, shadow_maps_enabled: true, ..default() },
        Transform::default().looking_to(-look.to_sun, Vec3::Y),
        CascadeShadowConfigBuilder { first_cascade_far_bound: 16.0, maximum_distance: 240.0, ..default() }.build(),
    ));

    // at the yard gate, looking in
    let mut start = Vec2::new(4.0, 0.8);
    let mut ahead = Vec3::new(-1.0, -0.35, -0.1).normalize();
    // VILLAGE_START=grove: begin looking down the river at the oaks
    if std::env::var("VILLAGE_START").is_ok_and(|s| s == "grove") {
        start = Vec2::new(-14.0, 38.0);
        ahead = Vec3::new(-0.2, 0.0, 1.0).normalize();
    }
    let eye = Vec3::new(start.x, terrain::height(start) + EYE, start.y);

    let shot_target = shots_dir().map(|_| {
        let mut target = Image::new_target_texture(SHOT_SIZE.0, SHOT_SIZE.1, TextureFormat::Rgba8UnormSrgb, None);
        target.texture_descriptor.usage |= TextureUsages::COPY_SRC;
        images.add(target)
    });
    if let Some(h) = &shot_target {
        commands.insert_resource(ShotTarget(h.clone()));
    }
    let mut camera = commands.spawn((
        Camera3d::default(),
        Hdr,
        Projection::from(PerspectiveProjection { fov: 70f32.to_radians(), ..default() }),
        Msaa::Sample4,
        Exposure { ev100: look.ev100 },
        Tonemapping::TonyMcMapface,
        // added light, from only the brightest parts: clouds, the sun, sunlit tips
        Bloom {
            intensity: BLOOMS[1],
            prefilter: BloomPrefilter { threshold: 0.65, threshold_softness: 0.45 },
            composite_mode: BloomCompositeMode::Additive,
            ..Bloom::NATURAL
        },
        DistanceFog { color: look.fog, falloff: FogFalloff::Exponential { density: look.fog_density }, ..default() },
        Paint::default(),
        meadow::MeadowCamera,
        IsDefaultUiCamera,
    ));
    if let Some(handle) = shot_target {
        camera.insert(RenderTarget::Image(handle.into()));
    }
    let camera = camera.id();
    commands
        .spawn((
            Player { flying: false },
            terrain::Streamer,
            Transform::from_translation(eye).looking_to(ahead, Vec3::Y),
            Visibility::default(),
        ))
        .add_child(camera);

    if shots_dir().is_none() {
        commands.spawn((
            HudText,
            Text::new(""),
            TextFont { font_size: FontSize::Px(16.0), ..default() },
            TextColor(Color::srgba(1.0, 0.98, 0.94, 0.9)),
            TextShadow::default(),
            Node { position_type: PositionType::Absolute, top: px(12), left: px(14), ..default() },
        ));
    }
}

/// Keep the camera's paint and bloom in step with the brush and the screen size.
fn apply_brush(brush: Res<Brush>, mut cameras: Query<(&Camera, &mut Paint, &mut Bloom)>) {
    for (camera, mut paint, mut bloom) in &mut cameras {
        if bloom.intensity != BLOOMS[brush.bloom] {
            bloom.intensity = BLOOMS[brush.bloom];
        }
        let h = camera.physical_viewport_size().map(|s| s.y as f32).unwrap_or(SHOT_SIZE.1 as f32);
        let want = Paint::new(brush.style, h, brush.scale);
        if paint.mode != want.mode || paint.size != want.size || paint.levels != want.levels {
            *paint = want;
        }
    }
}

// ---------------------------------------------------------------------------
// Moving around
// ---------------------------------------------------------------------------

fn look_around(motion: Res<AccumulatedMouseMotion>, cursor: Single<&CursorOptions>, mut player: Single<&mut Transform, With<Player>>) {
    if cursor.grab_mode == CursorGrabMode::None || motion.delta == Vec2::ZERO {
        return;
    }
    let (yaw, pitch, _) = player.rotation.to_euler(EulerRot::YXZ);
    let yaw = yaw - motion.delta.x * 0.0025;
    let pitch = (pitch - motion.delta.y * 0.002).clamp(-FRAC_PI_2 + 0.05, FRAC_PI_2 - 0.05);
    player.rotation = Quat::from_euler(EulerRot::YXZ, yaw, pitch, 0.0);
}

fn walk(keys: Res<ButtonInput<KeyCode>>, time: Res<Time>, player: Single<(&mut Transform, &Player)>) {
    let (mut t, player) = player.into_inner();
    let (yaw, _, _) = t.rotation.to_euler(EulerRot::YXZ);
    let fwd = Vec3::new(-yaw.sin(), 0.0, -yaw.cos());
    let right = Vec3::new(-fwd.z, 0.0, fwd.x);
    let mut dir = Vec3::ZERO;
    for (k, v) in [
        (KeyCode::KeyW, fwd),
        (KeyCode::ArrowUp, fwd),
        (KeyCode::KeyS, -fwd),
        (KeyCode::ArrowDown, -fwd),
        (KeyCode::KeyD, right),
        (KeyCode::ArrowRight, right),
        (KeyCode::KeyA, -right),
        (KeyCode::ArrowLeft, -right),
    ] {
        if keys.pressed(k) {
            dir += v;
        }
    }
    let dt = time.delta_secs();
    let ground = |p: Vec3| terrain::height(p.xz()) + EYE;
    if player.flying {
        if keys.pressed(KeyCode::Space) {
            dir += Vec3::Y;
        }
        if keys.pressed(KeyCode::KeyC) {
            dir -= Vec3::Y;
        }
        let speed = if keys.pressed(KeyCode::ShiftLeft) { 80.0 } else { 22.0 };
        let mut p = t.translation + dir.normalize_or_zero() * speed * dt;
        p.y = p.y.max(ground(p));
        t.translation = p;
    } else {
        let speed = if keys.pressed(KeyCode::ShiftLeft) { 7.0 } else { 3.2 };
        let mut xz = t.translation.xz() + (dir.normalize_or_zero() * speed * dt).xz();
        if xz.length() > BOUNDS {
            xz = xz.normalize() * BOUNDS;
        }
        // no walking through tree trunks
        for tree in &farm::farm().trees {
            let d = xz - tree.at;
            let min = tree.trunk + 0.35;
            if d.length() < min {
                xz = tree.at + d.normalize_or(Vec2::X) * min;
            }
        }
        let target = ground(Vec3::new(xz.x, 0.0, xz.y));
        let y = t.translation.y + (target - t.translation.y) * (1.0 - (-14.0 * dt).exp());
        t.translation = Vec3::new(xz.x, y, xz.y);
    }
}

fn controls(
    keys: Res<ButtonInput<KeyCode>>,
    mouse: Res<ButtonInput<MouseButton>>,
    mut cursor: Single<&mut CursorOptions>,
    mut brush: ResMut<Brush>,
    mut player: Single<&mut Player>,
    editing: Res<editor::Editing>,
) {
    if keys.just_pressed(KeyCode::Escape) {
        cursor.grab_mode = CursorGrabMode::None;
        cursor.visible = true;
    }
    // in the editor the pointer stays free, to point at things
    if cursor.grab_mode == CursorGrabMode::None && mouse.just_pressed(MouseButton::Left) && !editing.0 {
        cursor.grab_mode = CursorGrabMode::Locked;
        cursor.visible = false;
    }
    if keys.just_pressed(KeyCode::KeyP) {
        let i = Style::ALL.iter().position(|s| *s == brush.style).unwrap();
        brush.style = Style::ALL[(i + 1) % Style::ALL.len()];
    }
    if keys.just_pressed(KeyCode::BracketLeft) {
        brush.scale = (brush.scale / 1.25).max(0.4);
    }
    if keys.just_pressed(KeyCode::BracketRight) {
        brush.scale = (brush.scale * 1.25).min(4.0);
    }
    if keys.just_pressed(KeyCode::KeyF) {
        player.flying = !player.flying;
    }
    if keys.just_pressed(KeyCode::KeyB) {
        brush.bloom = (brush.bloom + 1) % BLOOMS.len();
    }
}

fn update_hud(
    brush: Res<Brush>,
    player: Single<&Player>,
    cursor: Single<&CursorOptions>,
    diagnostics: Res<Time>,
    mut hud: Single<&mut Text, With<HudText>>,
    mut fps: Local<f32>,
) {
    let dt = diagnostics.delta_secs().max(1e-4);
    *fps = *fps * 0.95 + 0.05 / dt;
    // VILLAGE_FPSLOG=1: the frame rate in the log every few seconds, to measure by
    if std::env::var("VILLAGE_FPSLOG").is_ok() && (diagnostics.elapsed_secs() % 3.0) < dt {
        info!("fps {:.0} ({:.1} ms)", *fps, 1000.0 / fps.max(1.0));
    }
    let mut s = format!(
        "{}   P style: {}   [ ] size   B bloom: {}   F {}   {:.0} fps",
        if player.flying { "flying" } else { "walking" },
        brush.style.name(),
        ["off", "soft", "strong"][brush.bloom],
        if player.flying { "walk" } else { "fly" },
        *fps
    );
    if cursor.grab_mode == CursorGrabMode::None {
        s += "\nclick to look around";
    }
    hud.0 = s;
}

// ---------------------------------------------------------------------------
// Windowless renders: VILLAGE_SHOTS=<dir>
// ---------------------------------------------------------------------------

struct View {
    name: &'static str,
    eye: Vec3,
    at: Vec3,
}

/// Some places worth looking at round the farm.
fn views(_look: &Look) -> Vec<View> {
    let on_ground = |x: f32, z: f32, up: f32| Vec3::new(x, terrain::height(Vec2::new(x, z)) + up, z);
    vec![
        // down the river: the oaks, from the farm's end of the meadow
        View { name: "grove", eye: on_ground(-14.0, 38.0, EYE), at: on_ground(-24.0, 85.0, 4.0) },
        // in among them, on the bank
        View { name: "bank", eye: on_ground(-17.0, 72.0, EYE), at: on_ground(-30.0, 98.0, 2.5) },
        // the table, with the things laid out on it
        View { name: "table", eye: on_ground(1.6, -0.6, EYE), at: on_ground(-0.6, -1.8, 0.6) },
        // at the gate, the demo plot in the yard
        View { name: "gate", eye: on_ground(4.0, 0.8, EYE), at: on_ground(-8.0, -3.5, 0.3) },
        // down among the crops
        View { name: "plot", eye: on_ground(-3.2, -1.0, 1.2), at: on_ground(-9.0, -4.5, 0.5) },
        // the sunflowers, with the sun on their faces
        View { name: "flowers", eye: on_ground(-4.0, -9.0, 1.5), at: on_ground(-9.0, -5.0, 1.6) },
        // the river
        View { name: "river", eye: on_ground(-22.0, 2.0, EYE), at: on_ground(-33.0, -18.0, 0.0) },
        // the old oak, over the back fence
        View { name: "oak", eye: on_ground(9.0, 3.0, EYE), at: on_ground(-5.0, 27.0, 7.0) },
        // the old oak against the sun, its edges lit through
        View { name: "backlit", eye: on_ground(-16.0, 42.0, EYE), at: on_ground(-5.0, 27.0, 6.0) },
        // under it, by its trunk
        View { name: "under", eye: on_ground(3.0, 17.0, EYE), at: on_ground(-5.0, 27.0, 3.0) },
        // the yard from the air
        View { name: "aerial", eye: on_ground(25.0, 25.0, 22.0), at: on_ground(-8.0, -4.0, 0.0) },
    ]
}

#[allow(clippy::too_many_arguments)]
fn shots(
    mut commands: Commands,
    mut frame: Local<u32>,
    mut started: Local<Option<Instant>>,
    mut plan: Local<Vec<(u32, Box<dyn Fn(&mut Commands, &mut Transform, &mut Brush) + Send + Sync>)>>,
    mut player: Single<&mut Transform, With<Player>>,
    mut brush: ResMut<Brush>,
    look: Res<Look>,
    target: Res<ShotTarget>,
    timing: Res<meadow::MeadowTiming>,
    mut exit: MessageWriter<AppExit>,
) {
    let dir = shots_dir().unwrap();
    let start = *started.get_or_insert_with(Instant::now);
    // give the shaders time to build before the first picture
    if *frame == 0 && start.elapsed() < Duration::from_secs_f32(env_or("VILLAGE_WARMUP", 12.0)) {
        return;
    }
    if plan.is_empty() && *frame == 0 {
        let styles: Vec<Style> = match std::env::var("VILLAGE_STYLE").ok().and_then(|s| Style::parse(&s)) {
            Some(s) => vec![s],
            None => Style::ALL.to_vec(),
        };
        let mut f = 1;
        let only = std::env::var("VILLAGE_VIEWS").ok();
        for v in views(&look) {
            if only.as_ref().is_some_and(|o| !o.split(',').any(|n| n == v.name)) {
                continue;
            }
            let (eye, at, name) = (v.eye, v.at, v.name);
            info!("view {name}: eye {eye} looking at {at}");
            plan.push((f, Box::new(move |_, t, _| *t = Transform::from_translation(eye).looking_at(at, Vec3::Y))));
            // let the land stream in round the new spot
            f += 120;
            for style in styles.clone() {
                plan.push((f, Box::new(move |_, _, b| b.style = style)));
                f += 4;
                let image = target.0.clone();
                let path = format!("{dir}/{name}_{}.png", style.name());
                plan.push((f, Box::new(move |c, _, _| {
                    c.spawn(Screenshot::image(image.clone())).observe(save_to_disk(path.clone()));
                })));
                f += 4;
            }
        }
        plan.push((f + 150, Box::new(|_, _, _| {})));
        info!("shots: {} steps", plan.len());
    }
    *frame += 1;
    let f = *frame;
    let mut i = 0;
    while i < plan.len() {
        if plan[i].0 == f {
            let (_, step) = plan.remove(i);
            step(&mut commands, &mut player, &mut brush);
        } else {
            i += 1;
        }
    }
    if plan.is_empty() {
        let ms = timing.0.lock().unwrap().clone();
        if !ms.is_empty() {
            let mut ms = ms;
            ms.sort_by(f32::total_cmp);
            info!("meadow GPU time p50 {:.2} ms, max {:.2} ms over {} samples", ms[ms.len() / 2], ms[ms.len() - 1], ms.len());
        }
        info!("shots done in {:.1}s", start.elapsed().as_secs_f32());
        exit.write(AppExit::Success);
    }
}
