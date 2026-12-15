//! Meadow: wander an endless painted countryside of grass, woods and hills.
//!
//! Controls
//!   mouse ........ look            WASD ...... walk (Shift to hurry)
//!   F ............ fly / walk      Space / C . up / down while flying
//!   P ............ cycle the paint style (clean, pixels, dots)
//!   [ / ] ........ smaller / larger pixels or dots
//!   Esc .......... free the mouse
//!
//! `VILLAGE_SHOTS=<dir>` renders a set of views without opening a window,
//! saves them to <dir> and quits. `VILLAGE_STYLE=clean|pixels|dots` picks the
//! starting style; `VILLAGE_EV` overrides the exposure.

mod light;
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
    post_process::bloom::Bloom,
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
const SHOT_SIZE: (u32, u32) = (1600, 900);

/// A shader with the procedural world appended, so it can ask what grows where.
pub fn world_shader(src: &str, name: &str) -> Shader {
    Shader::from_wesl(format!("{src}\n{}", include_str!("world.wgsl")), format!("village_game/{name}"))
}

fn env_or(key: &str, default: f32) -> f32 {
    std::env::var(key).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn shots_dir() -> Option<String> {
    std::env::var("VILLAGE_SHOTS").ok()
}

#[derive(Component)]
struct Player {
    flying: bool,
}

#[derive(Component)]
struct HudText;

/// The current paint style and its size multiplier.
#[derive(Resource)]
struct Brush {
    style: Style,
    scale: f32,
}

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
            primary_window: Some(Window { title: "Meadow".into(), ..default() }),
            ..default()
        }));
    }
    app.add_plugins((meadow::MeadowPlugin, light::LightPlugin, paint::PaintPlugin, terrain::TerrainPlugin))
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

    // look across the sun, so the light comes from the side
    let sun_flat = Vec3::new(look.to_sun.x, 0.0, look.to_sun.z).normalize();
    let ahead = Vec3::new(-sun_flat.z, 0.0, sun_flat.x);
    let eye = Vec3::new(0.0, terrain::height(Vec2::ZERO) + EYE, 0.0);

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
        Bloom { intensity: 0.06, ..Bloom::NATURAL },
        DistanceFog { color: look.fog, falloff: FogFalloff::Exponential { density: look.fog_density }, ..default() },
        Paint::default(),
        meadow::MeadowCamera,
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

/// Keep the camera's paint in step with the brush and the screen size.
fn apply_brush(brush: Res<Brush>, mut cameras: Query<(&Camera, &mut Paint)>) {
    for (camera, mut paint) in &mut cameras {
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
        let speed = if keys.pressed(KeyCode::ShiftLeft) { 9.0 } else { 4.5 };
        let mut p = t.translation + dir.normalize_or_zero() * speed * dt;
        let target = ground(p);
        p.y = t.translation.y + (target - t.translation.y) * (1.0 - (-14.0 * dt).exp());
        t.translation = p;
    }
}

fn controls(
    keys: Res<ButtonInput<KeyCode>>,
    mouse: Res<ButtonInput<MouseButton>>,
    mut cursor: Single<&mut CursorOptions>,
    mut brush: ResMut<Brush>,
    mut player: Single<&mut Player>,
) {
    if keys.just_pressed(KeyCode::Escape) {
        cursor.grab_mode = CursorGrabMode::None;
        cursor.visible = true;
    }
    if cursor.grab_mode == CursorGrabMode::None && mouse.just_pressed(MouseButton::Left) {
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
    let mut s = format!(
        "{}   P style: {}   [ ] size   F {}   {:.0} fps",
        if player.flying { "flying" } else { "walking" },
        brush.style.name(),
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

/// Some places worth looking at, found by walking the procedural land.
fn views(look: &Look) -> Vec<View> {
    let on_ground = |p: Vec2, up: f32| Vec3::new(p.x, terrain::height(p) + up, p.y);
    let sun_flat = Vec2::new(look.to_sun.x, look.to_sun.z).normalize();
    let across = Vec2::new(-sun_flat.y, sun_flat.x);
    let mut v = vec![];

    // the meadow where you start, looking across the light
    v.push(View { name: "meadow", eye: on_ground(Vec2::ZERO, EYE), at: on_ground(across * 60.0, 2.0) });

    // the edge of a wood: walk out until the forest thickens, and stand back from it
    let mut edge = None;
    'search: for r in (40..1200).step_by(20) {
        for k in 0..24 {
            let a = k as f32 / 24.0 * std::f32::consts::TAU;
            let p = Vec2::new(a.cos(), a.sin()) * r as f32;
            if terrain::forest(p) > 0.6 {
                edge = Some(p);
                break 'search;
            }
        }
    }
    if let Some(p) = edge {
        // back off toward open ground, looking at the trees
        let dir = p.normalize();
        let mut stand = p;
        for _ in 0..60 {
            if terrain::forest(stand) < 0.15 {
                break;
            }
            stand -= dir * 4.0;
        }
        stand -= dir * 12.0;
        v.push(View { name: "wood_edge", eye: on_ground(stand, EYE), at: on_ground(p, 4.0) });
        // inside, facing the way the wood deepens
        let deeper = (0..16)
            .map(|k| {
                let a = k as f32 / 16.0 * std::f32::consts::TAU;
                Vec2::new(a.cos(), a.sin())
            })
            .max_by(|a, b| terrain::forest(p + *a * 40.0).total_cmp(&terrain::forest(p + *b * 40.0)))
            .unwrap();
        let mut inside = p + deeper * 25.0;
        // and not inside a trunk
        let clear = |q: Vec2| {
            let c = (q / terrain::TREE_CELL).floor().as_ivec2();
            (-1..=1).all(|j| (-1..=1).all(|i| terrain::tree_at(c + IVec2::new(i, j)).is_none_or(|t| t.pos.distance(q) > 3.5)))
        };
        for k in 0..40 {
            if clear(inside) {
                break;
            }
            inside += Vec2::new(deeper.y, -deeper.x) * if k % 2 == 0 { 1.5 } else { -1.0 };
        }
        v.push(View { name: "in_the_wood", eye: on_ground(inside, EYE), at: on_ground(inside + deeper * 30.0, 2.5) });
    }

    // the highest ground about, looking out over the land
    let mut top = Vec2::ZERO;
    for j in -12..=12 {
        for i in -12..=12 {
            let p = Vec2::new(i as f32, j as f32) * 25.0;
            if terrain::height(p) > terrain::height(top) {
                top = p;
            }
        }
    }
    let out = if top.length() > 1.0 { top.normalize() } else { across };
    v.push(View { name: "overlook", eye: on_ground(top, EYE + 2.0), at: on_ground(top + out * 300.0, -10.0) });

    // up in the air, to see the far land and its levels of detail
    v.push(View { name: "aerial", eye: on_ground(Vec2::ZERO, 70.0), at: on_ground(across * 400.0, 0.0) });

    // into the light: grass lit from behind
    v.push(View { name: "backlit", eye: on_ground(across * 20.0, EYE), at: on_ground(across * 20.0 + sun_flat * 40.0, 0.5) });
    v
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
        plan.push((f + 30, Box::new(|_, _, _| {})));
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
