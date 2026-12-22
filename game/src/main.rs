//! The farm: an old fenced yard by a river, painted in grass and light. Dig
//! the ground, sow radishes and sunflowers, harvest them for more seed.
//!
//! Controls
//!   mouse ........ look            WASD ...... walk (Shift to hurry)
//!   Space ........ jump            Space/C ... up / down when flying
//!   1-9 / wheel .. pick a hotbar slot
//!   Tab / I ...... open / close the 36-slot satchel
//!   click ........ dig, sow, harvest or pick up where you look
//!   Q ............ put down what you hold (Ctrl+Q all of it)
//!   Esc .......... open / close the menu (save, load, new farm, settings, quit)
//!
//! `VILLAGE_SHOTS=<dir>` renders a set of views without opening a window,
//! saves them to <dir> and quits. `VILLAGE_STYLE=clean|pixels|dots` picks the
//! starting style; `VILLAGE_EV` overrides the exposure; `VILLAGE_TIME=<0..24|dawn|noon|sunset|night>`
//! sets the starting time of day.
//!
//! The farm is saved to ~/Library/Application Support/Farm (see `save.rs`).
//! With any `VILLAGE_*` variable set nothing there is read or written, so test
//! runs can't touch the real farm; `VILLAGE_SAVE_DIR=<dir>` saves there instead.
//!
//! `VILLAGE_UI=menu|settings|satchel` (or `VILLAGE_SHOP=1`) has that
//! screen open in the renders. How they all look is in `ui.rs`.
//!
//! `removed.txt` lists what's been taken out of the game, and
//! `VILLAGE_ASSETS=<dir>` writes out everything that's in it: see `catalog.rs`.

mod catalog;
mod character;
mod crops;
mod deposit;
mod dream;
#[allow(dead_code)]
mod editor;
#[allow(dead_code)]
mod farm;
mod forest;
mod hands;
mod hermit;
#[allow(dead_code)]
mod house;
mod inventory_ui;
mod items;
mod life;
mod light;
#[allow(dead_code)]
mod map;
#[allow(dead_code)]
mod meadow;
mod menu;
mod paint;
#[allow(dead_code)]
mod piano;
#[allow(dead_code)]
mod props;
mod save;
#[allow(dead_code)]
mod terrain;
#[allow(dead_code)]
mod trees;
mod ui;
mod voxel;
mod voxel_mesh;
mod voxel_sim;
mod voxel_world;
mod wildlife;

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

use light::{AtmosphereSettings, Look, TimeOfDay};
use paint::{Paint, Style};

const EYE: f32 = 1.65;
const GRAVITY: f32 = 20.0;
const JUMP_SPEED: f32 = 6.3;
const MAX_FALL: f32 = 45.0;
const JUMP_BUFFER: f32 = 0.12;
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
    pub grounded: bool,
    vel_xz: Vec2,
    vel_y: f32,
    jump_buf: f32,
    /// how far the eye still lags a rise or fall in the ground
    smooth: f32,
    /// a brief give in the knees on landing, and its rate
    dip: f32,
    dip_vel: f32,
}

impl Default for Player {
    fn default() -> Self {
        Player {
            flying: false,
            grounded: true,
            vel_xz: Vec2::ZERO,
            vel_y: 0.0,
            jump_buf: 0.0,
            smooth: 0.0,
            dip: 0.0,
            dip_vel: 0.0,
        }
    }
}

impl Player {
    /// Vertical speed of the eye from jumping, falling and landing.
    pub fn vertical_speed(&self) -> f32 {
        self.vel_y + self.dip_vel
    }

    /// How fast you're moving over the ground.
    pub fn ground_speed(&self) -> f32 {
        if self.flying { 0.0 } else { self.vel_xz.length() }
    }

    fn step(&mut self, t: &mut Transform, dir: Vec3, hurry: bool, jump_pressed: bool, dt: f32, voxels: Option<&voxel::VoxelWorld>) {
        let floor_fn = |p: Vec2, f: f32| match voxels {
            Some(vw) => vw.floor_at(p, f),
            None => house::floor_at(p, f),
        };
        let dt = dt.clamp(0.0, 0.05);
        if self.flying {
            let speed = if hurry { 80.0 } else { 22.0 };
            let mut p = t.translation + dir.normalize_or_zero() * speed * dt;
            let floor = floor_fn(p.xz(), p.y - EYE) + EYE;
            p.y = p.y.max(floor);
            t.translation = p;
            self.grounded = p.y <= floor + 0.01;
            self.vel_xz = Vec2::ZERO;
            self.vel_y = 0.0;
            self.jump_buf = 0.0;
            self.smooth = 0.0;
            self.dip = 0.0;
            self.dip_vel = 0.0;
            return;
        }

        if jump_pressed {
            self.jump_buf = JUMP_BUFFER;
        } else {
            self.jump_buf = (self.jump_buf - dt).max(0.0);
        }
        if dt <= 0.0 {
            return;
        }

        let old_xz = t.translation.xz();
        let mut phys_y = t.translation.y - self.smooth - self.dip;
        let feet = phys_y - EYE;
        let old_target = floor_fn(old_xz, feet) + EYE;
        if self.grounded && phys_y > old_target + 0.05 {
            self.grounded = false;
        }

        let speed = if hurry { 7.0 } else { 3.2 };
        let wish = (dir.normalize_or_zero() * speed).xz();
        if self.grounded {
            self.vel_xz = wish;
        } else {
            let rate = if wish != Vec2::ZERO { 8.0 } else { 1.8 };
            self.vel_xz = self.vel_xz.lerp(wish, 1.0 - (-rate * dt).exp());
        }

        let mut xz = old_xz + self.vel_xz * dt;
        if xz.length() > BOUNDS {
            let n = xz.normalize();
            xz = n * BOUNDS;
            let out = self.vel_xz.dot(n);
            if out > 0.0 {
                self.vel_xz -= n * out;
            }
        }
        let pushed = match voxels {
            Some(vw) => vw.push_out(xz, feet),
            None => house::push_out(xz, feet),
        };
        if pushed != xz {
            let n = (pushed - xz).normalize_or_zero();
            let into = self.vel_xz.dot(n);
            if into < 0.0 {
                self.vel_xz -= n * into;
            }
            xz = pushed;
        }
        // Fallback tree trunk circles when voxel world is absent (e.g. unit tests)
        if voxels.is_none() {
            for tree in &farm::farm().trees {
                let d = xz - tree.at;
                let min = tree.trunk + 0.35;
                if d.length() < min {
                    let n = d.normalize_or(Vec2::X);
                    xz = tree.at + n * min;
                    let into = self.vel_xz.dot(n);
                    if into < 0.0 {
                        self.vel_xz -= n * into;
                    }
                }
            }
        }

        let target = floor_fn(xz, feet) + EYE;
        let v_ground = ((target - old_target) / dt).clamp(-6.0, 4.0);

        if self.grounded && self.jump_buf > 0.0 {
            self.grounded = false;
            self.jump_buf = 0.0;
            self.vel_y = JUMP_SPEED.max(v_ground + 2.5);
        }

        if self.grounded {
            self.smooth = ((self.smooth + phys_y - target) * (-14.0 * dt).exp()).clamp(-0.4, 0.4);
            phys_y = target;
        } else {
            self.smooth *= (-14.0 * dt).exp();
            let next_vel = (self.vel_y - GRAVITY * dt).max(-MAX_FALL);
            phys_y += 0.5 * (self.vel_y + next_vel) * dt;
            self.vel_y = next_vel;
            if phys_y <= target {
                let impact = (v_ground - self.vel_y).clamp(0.0, 12.0);
                phys_y = target;
                self.vel_y = 0.0;
                self.grounded = true;
                self.dip_vel = (self.dip_vel - impact * 0.35).max(-4.5);
            }
        }

        // critically damped give in the knees on landing
        let w = 18.0;
        let e = (-w * dt).exp();
        let c = self.dip_vel + w * self.dip;
        self.dip = (self.dip + c * dt) * e;
        self.dip_vel = (self.dip_vel - w * c * dt) * e;

        t.translation = Vec3::new(xz.x, phys_y + self.smooth + self.dip, xz.y);
    }
}

#[derive(Component)]
struct HudText;

/// The current paint style and its size multiplier, and the bloom.
#[derive(Resource)]
pub(crate) struct Brush {
    pub(crate) style: Style,
    pub(crate) scale: f32,
    pub(crate) bloom: usize,
}

/// Bloom strengths cycled in the menu: off, soft, strong.
pub(crate) const BLOOMS: [f32; 3] = [0.0, 0.12, 0.3];

/// Where renders go, in windowless mode.
#[derive(Resource)]
struct ShotTarget(Handle<Image>);

/// Bevy gives background (async compute) work only a quarter of the cores by
/// default. Chunk generation and meshing all run there, so with ~2 threads the
/// world could not keep up with walking: give it ~40% of cores (3..6 threads).
fn task_pools() -> TaskPoolPlugin {
    TaskPoolPlugin {
        task_pool_options: TaskPoolOptions {
            async_compute: bevy::app::TaskPoolThreadAssignmentPolicy {
                min_threads: 3,
                max_threads: 6,
                percent: 0.4,
                on_thread_spawn: None,
                on_thread_destroy: None,
            },
            ..default()
        },
    }
}

fn main() {
    if let Some(dir) = catalog::export_dir() {
        return catalog::export(&dir);
    }
    let headless = shots_dir().is_some();
    let mut app = App::new();
    let dream_init = dream::Dream::from_env();
    let tod = TimeOfDay::from_env(headless);
    let atmo = AtmosphereSettings::from_env();
    let mut look = Look::at_time_with_atmosphere(tod.hour, dream_init.sky, &atmo);
    if let Some(ev) = tod.ev_override {
        look.ev100 = ev;
    }
    app.insert_resource(GlobalAmbientLight { color: look.sky_light, brightness: look.sky_brightness, ..default() })
        .insert_resource(DirectionalLightShadowMap { size: 1024 })
        .insert_resource(ClearColor(look.fog))
        .insert_resource(tod)
        .insert_resource(atmo)
        .insert_resource(look)
        .insert_resource(Brush {
            style: std::env::var("VILLAGE_STYLE").ok().and_then(|s| Style::parse(&s)).unwrap_or_default(),
            scale: 1.0,
            bloom: env_or("VILLAGE_BLOOM", 1.0) as usize % BLOOMS.len(),
        });
    let asset_plugin = AssetPlugin {
        file_path: concat!(env!("CARGO_MANIFEST_DIR"), "/assets").into(),
        ..default()
    };
    if headless {
        app.add_plugins((
            DefaultPlugins
                .set(asset_plugin)
                .set(task_pools())
                .set(WindowPlugin { primary_window: None, exit_condition: ExitCondition::DontExit, ..default() })
                .disable::<WinitPlugin>(),
            ScheduleRunnerPlugin::run_loop(Duration::ZERO),
        ));
    } else {
        app.add_plugins(
            DefaultPlugins
                .set(asset_plugin)
                .set(task_pools())
                .set(WindowPlugin {
                    primary_window: Some(Window { title: "Farm".into(), ..default() }),
                    ..default()
                }),
        );
    }
    app.add_plugins(ui::UiPlugin);
    app.add_plugins((light::LightPlugin, paint::PaintPlugin, dream::DreamPlugin, voxel_sim::VoxelPlugin { demo: headless }, (wildlife::WildlifePlugin, life::LifePlugin), forest::ForestPlugin))
        .init_resource::<editor::Editing>()
        .add_plugins((
            crops::CropsPlugin { demo: headless },
            items::ItemsPlugin { stocked: headless && std::env::var("VILLAGE_SHOWCASE").is_err() },
            hands::HandsPlugin,
            deposit::DepositPlugin,
            character::CharacterPlugin,
            inventory_ui::InventoryUiPlugin { interactive: !headless },
            menu::MenuPlugin { interactive: !headless },
            save::SavePlugin { headless },
            piano::PianoPlugin { interactive: !headless },
            hermit::HermitPlugin { interactive: !headless },
        ))
        .add_systems(Startup, setup_scene)
        .add_systems(Update, apply_brush)
        .add_systems(
            Update,
            (
                controls
                    .after(piano::interact_piano)
                    .after(hermit::interact_hermit)
                    .after(inventory_ui::toggle_inventory)
                    .after(menu::toggle_menu),
                look_around,
                walk,
                hermit::keep_clear,
                update_hud,
            )
                .chain()
                .run_if(|| shots_dir().is_none()),
        )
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
        DirectionalLight {
            illuminance: look.sun_lux,
            color: look.sun_colour,
            shadow_maps_enabled: true,
            shadow_depth_bias: 0.04,
            shadow_normal_bias: 0.85,
            ..default()
        },
        Transform::default().looking_to(-look.light_dir, Vec3::Y),
        CascadeShadowConfigBuilder { num_cascades: 2, first_cascade_far_bound: 14.0, maximum_distance: 38.0, ..default() }.build(),
    ));

    // at the yard gate, looking in toward the table, yard, and farmhouse
    let mut start = Vec2::new(4.0, 0.8);
    let mut start_floor = terrain::height(start);
    let mut ahead = Vec3::new(-1.0, -0.22, -0.35).normalize();
    // VILLAGE_START=grove|house|piano|woods|woods_edge
    match std::env::var("VILLAGE_START").ok().as_deref() {
        Some("grove") => {
            start = Vec2::new(-14.0, 38.0);
            start_floor = terrain::height(start);
            ahead = Vec3::new(-0.2, 0.0, 1.0).normalize();
        }
        Some("house") => {
            start = Vec2::new(-8.2, -13.6);
            start_floor = house::interior_floor_y();
            ahead = Vec3::new(0.22, -0.05, -1.0).normalize();
        }
        Some("piano") => {
            start = Vec2::new(house::PIANO_ORIGIN.x, house::PIANO_ORIGIN.z + 0.68);
            start_floor = house::interior_floor_y();
            ahead = Vec3::new(0.0, -0.82, -0.58).normalize();
        }
        Some("woods") => {
            start = Vec2::new(122.0, 8.0);
            start_floor = terrain::height(start);
            ahead = Vec3::new(1.0, 0.0, 0.05).normalize();
        }
        Some("woods_edge") => {
            start = Vec2::new(72.0, 4.0);
            start_floor = terrain::height(start);
            ahead = Vec3::new(1.0, 0.0, 0.08).normalize();
        }
        _ => {}
    }
    let eye = Vec3::new(start.x, start_floor + EYE, start.y);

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
        Msaa::Off,
        Exposure { ev100: look.ev100 },
        Tonemapping::TonyMcMapface,
        // added light, from only the brightest parts: clouds and the sun (high threshold avoids micro-voxel edge shimmer)
        Bloom {
            intensity: BLOOMS[1],
            prefilter: BloomPrefilter { threshold: 0.95, threshold_softness: 0.45 },
            composite_mode: BloomCompositeMode::Additive,
            ..Bloom::NATURAL
        },
        DistanceFog {
            color: look.fog,
            directional_light_color: look.fog_inscatter,
            directional_light_exponent: 10.0,
            falloff: if look.fog_squared {
                FogFalloff::ExponentialSquared { density: look.fog_density }
            } else {
                FogFalloff::Exponential { density: look.fog_density }
            },
        },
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
            Player::default(),
            terrain::Streamer,
            Transform::from_translation(eye).looking_to(ahead, Vec3::Y),
            Visibility::default(),
        ))
        .add_child(camera);

    if shots_dir().is_none() {
        commands.spawn((
            HudText,
            ui::text("", ui::SMALL, ui::CREAM),
            Node { position_type: PositionType::Absolute, top: px(12), left: px(14), ..default() },
        ));
    }
}

/// Keep the camera's paint and bloom in step with the brush, dream/cozy toggles, and screen size.
fn apply_brush(
    brush: Res<Brush>,
    dream: Res<dream::Dream>,
    cozy: Res<paint::CozyShading>,
    mut cameras: Query<(&Camera, &mut Paint, &mut Bloom)>,
) {
    for (camera, mut paint, mut bloom) in &mut cameras {
        let base_bloom = BLOOMS[brush.bloom];
        let (want_intensity, want_thresh, want_soft, want_lfb) = if dream.bloom {
            // Dreamy Orton bloom: softer threshold, wider low-frequency glow (kept high enough to avoid edge fireflies)
            let intensity = if base_bloom <= 0.0 { 0.0 } else { (base_bloom * 1.7).min(0.38) };
            (intensity, 0.62, 0.65, 0.72)
        } else {
            (base_bloom, 0.65, 0.45, Bloom::NATURAL.low_frequency_boost)
        };
        if (bloom.intensity - want_intensity).abs() > 1e-4
            || (bloom.prefilter.threshold - want_thresh).abs() > 1e-4
            || (bloom.low_frequency_boost - want_lfb).abs() > 1e-4
        {
            bloom.intensity = want_intensity;
            bloom.prefilter.threshold = want_thresh;
            bloom.prefilter.threshold_softness = want_soft;
            bloom.low_frequency_boost = want_lfb;
        }
        let h = camera.physical_viewport_size().map(|s| s.y as f32).unwrap_or(SHOT_SIZE.1 as f32);
        let want = Paint::new(brush.style, h, brush.scale, dream.bloom, cozy.enabled);
        if paint.mode != want.mode
            || paint.size != want.size
            || paint.levels != want.levels
            || paint.dream != want.dream
        {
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

fn walk(
    keys: Res<ButtonInput<KeyCode>>,
    time: Res<Time>,
    voxels: Option<Res<voxel::VoxelWorld>>,
    inv_open: Res<inventory_ui::InventoryOpen>,
    menu_open: Res<menu::MenuOpen>,
    shop: Res<hermit::ShopState>,
    player: Single<(&mut Transform, &mut Player)>,
) {
    if inv_open.open || menu_open.open || shop.open {
        return;
    }
    let (mut t, mut player) = player.into_inner();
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
    if player.flying {
        if keys.pressed(KeyCode::Space) {
            dir += Vec3::Y;
        }
        if keys.pressed(KeyCode::KeyC) {
            dir -= Vec3::Y;
        }
    }
    let hurry = keys.pressed(KeyCode::ShiftLeft) || keys.pressed(KeyCode::ShiftRight);
    let jump = keys.just_pressed(KeyCode::Space);
    player.step(&mut t, dir, hurry, jump, time.delta_secs(), voxels.as_deref());
}

#[allow(clippy::too_many_arguments)]
fn controls(
    mouse: Res<ButtonInput<MouseButton>>,
    mut cursor: Single<&mut CursorOptions>,
    editing: Res<editor::Editing>,
    inv_open: Res<inventory_ui::InventoryOpen>,
    menu_open: Res<menu::MenuOpen>,
    piano: Option<Res<piano::PianoState>>,
    shop: Option<Res<hermit::ShopState>>,
) {
    if inv_open.open || menu_open.open || shop.as_ref().is_some_and(|s| s.open || s.consumed_click) {
        return;
    }
    // in the editor (or while clicking piano keys) the pointer stays free
    let on_piano = piano.as_ref().is_some_and(|p| p.consumed_click);
    if cursor.grab_mode == CursorGrabMode::None && mouse.just_pressed(MouseButton::Left) && !editing.0 && !on_piano {
        cursor.grab_mode = CursorGrabMode::Locked;
        cursor.visible = false;
    }
}

#[allow(clippy::too_many_arguments)]
fn update_hud(
    tod: Res<TimeOfDay>,
    atmo: Res<AtmosphereSettings>,
    cursor: Single<&CursorOptions>,
    inv_open: Res<inventory_ui::InventoryOpen>,
    menu_open: Res<menu::MenuOpen>,
    shop: Res<hermit::ShopState>,
    saver: Res<save::Saver>,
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
    let fog_pct = (atmo.fog_amount * 100.0).round() as i32;
    let mut s = format!(
        "{} · fog {}% ({:.0}m) · {:.0} fps\nEsc menu · Tab satchel",
        tod.hud_string(),
        fog_pct,
        atmo.render_distance,
        *fps,
    );
    if cursor.grab_mode == CursorGrabMode::None && !inv_open.open && !menu_open.open && !shop.open {
        s += "\nclick to look around (or click piano keys to play)";
    }
    if let Some(notice) = saver.notice().filter(|_| !menu_open.open) {
        s += "\n";
        s += notice;
    }
    hud.0 = s;
}

// ---------------------------------------------------------------------------
// Windowless renders: VILLAGE_SHOTS=<dir>
// ---------------------------------------------------------------------------

struct View {
    name: String,
    eye: Vec3,
    at: Vec3,
}

/// Some places worth looking at round the farm (or the 10-tree showcase when `VILLAGE_SHOWCASE=1`).
fn views(_look: &Look) -> Vec<View> {
    let on_ground = |x: f32, z: f32, up: f32| Vec3::new(x, terrain::height(Vec2::new(x, z)) + up, z);
    if std::env::var("VILLAGE_SHOWCASE").is_ok() {
        let mut out = vec![];
        let items = farm::showcase_items();
        for (i, it) in items.iter().enumerate() {
            let tk = it.kind.tree_kind().unwrap();
            let h = tk.height(it.size);
            let r = tk.reach(it.size);
            // Distance so the entire tree fills ~75% of the frame nicely
            let dist = (h * 0.92).max(r * 2.15).max(12.0);
            let eye = on_ground(it.at.x + dist, it.at.y - dist * 0.25, EYE + (h * 0.08).min(1.5));
            let at = on_ground(it.at.x, it.at.y, h * 0.46);
            out.push(View { name: format!("opt{:02}_{}", i + 1, tk.word()), eye, at });

            // Closer trunk & branching structure shot (for willow, step cleanly beneath its hanging curtain)
            let tdist = if tk == trees::TreeKind::Willow { 4.2 } else { (h * 0.42).clamp(6.0, 11.5) };
            let teye = on_ground(it.at.x + tdist, it.at.y - tdist * 0.35, EYE);
            let tat = on_ground(it.at.x, it.at.y, (h * 0.26).max(2.6));
            out.push(View { name: format!("trunk{:02}_{}", i + 1, tk.word()), eye: teye, at: tat });
        }
        // Two wide meadow panoramas showing 5 trees together in the landscape
        let z_a = -45.0 - 2.0 * 28.0;
        out.push(View {
            name: "lineup_a".into(),
            eye: on_ground(12.0 + 68.0, z_a - 14.0, 4.5),
            at: on_ground(12.0, z_a, 8.0),
        });
        let z_b = -45.0 - 7.0 * 28.0;
        out.push(View {
            name: "lineup_b".into(),
            eye: on_ground(12.0 + 68.0, z_b - 14.0, 4.5),
            at: on_ground(12.0, z_b, 8.0),
        });
        return out;
    }
    let in_house = |x: f32, z: f32, up: f32| Vec3::new(x, house::interior_floor_y() + up, z);
    let p = house::PIANO_ORIGIN;
    vec![
        // down the river: the oaks, from the farm's end of the meadow
        View { name: "grove".into(), eye: on_ground(-14.0, 38.0, EYE), at: on_ground(-24.0, 85.0, 4.0) },
        // in among them, on the bank
        View { name: "bank".into(), eye: on_ground(-17.0, 72.0, EYE), at: on_ground(-30.0, 98.0, 2.5) },
        // the table, with the things laid out on it
        View { name: "table".into(), eye: on_ground(1.6, -0.6, EYE), at: on_ground(-0.6, -1.8, 0.6) },
        // the player character standing in the yard
        View { name: "character".into(), eye: on_ground(4.2, 2.2, 1.45), at: on_ground(1.6, 0.4, 0.95) },
        // at the gate, the demo plot and farmhouse in the yard
        View { name: "crown".into(), eye: on_ground(-34.0, -6.0, EYE), at: on_ground(-50.0, -14.0, 6.0) },
        View { name: "walk_a".into(), eye: on_ground(9.0, -13.0, EYE), at: on_ground(1.0, 2.0, 1.0) },
        View { name: "walk_b".into(), eye: on_ground(16.0, -26.0, EYE), at: on_ground(1.0, 2.0, 1.0) },
        View { name: "fence".into(), eye: on_ground(3.4, 1.4, 1.2), at: on_ground(1.9, -0.4, 0.5) },
        View { name: "pine".into(), eye: on_ground(-50.5, -12.0, EYE), at: on_ground(-58.0, -16.0, 4.0) },
        View { name: "oakleaf".into(), eye: on_ground(-1.0, 21.0, EYE), at: on_ground(-5.0, 27.0, 4.5) },
        View { name: "gate".into(), eye: on_ground(4.0, 0.8, EYE), at: on_ground(-8.0, -9.5, 1.4) },
        // the deposit box by the porch steps, where crops are sold
        View { name: "deposit".into(), eye: on_ground(-3.6, -6.6, EYE), at: on_ground(-5.25, -8.7, 0.4) },
        // the old Pennsylvania farmhouse and its sagging front porch, from the yard
        View { name: "house".into(), eye: on_ground(1.5, -3.5, EYE), at: Vec3::new(-8.5, 2.3, -14.5) },
        // inside the open vaulted farmhouse, looking across the wide floorboards to the stone hearth
        View { name: "interior".into(), eye: in_house(-3.2, -13.6, EYE), at: in_house(-13.8, -16.8, 1.55) },
        // looking across the sunlit open hall toward the upright piano
        View { name: "hall_piano".into(), eye: in_house(-11.2, -14.5, EYE), at: p + Vec3::new(-0.15, 0.85, 0.0) },
        // standing right at the upright piano, ready to click the keys
        View { name: "piano".into(), eye: p + Vec3::new(0.10, 1.48, 0.74), at: p + Vec3::new(-0.02, 0.76, 0.06) },
        // down among the crops
        View { name: "plot".into(), eye: on_ground(-3.2, -1.0, 1.2), at: on_ground(-9.0, -4.5, 0.5) },
        // the sunflowers, with the sun on their faces
        View { name: "flowers".into(), eye: on_ground(-4.0, -8.5, 1.5), at: on_ground(-9.0, -5.0, 1.6) },
        // the land itself: up and down the glen, from its slopes, its crags, gorge and loch
        View { name: "braes".into(), eye: on_ground(-14.0, 6.0, EYE), at: on_ground(-70.0, 2.0, 2.0) },
        View { name: "hilltop".into(), eye: on_ground(-92.0, 24.0, 2.2), at: on_ground(-8.0, -8.0, 0.0) },
        View { name: "paddock".into(), eye: on_ground(9.0, 6.0, EYE), at: on_ground(48.0, 30.0, 3.0) },
        View { name: "gorge".into(), eye: on_ground(-24.0, -62.0, EYE), at: on_ground(-38.0, -120.0, 8.0) },
        View { name: "loch".into(), eye: on_ground(-12.0, 104.0, 3.0), at: on_ground(-42.0, 142.0, 0.0) },
        View { name: "glen".into(), eye: on_ground(20.0, 40.0, 60.0), at: on_ground(-34.0, -50.0, 0.0) },
        View { name: "north".into(), eye: on_ground(6.0, -14.0, EYE), at: on_ground(2.0, -80.0, 8.0) },
        // the river
        View { name: "river".into(), eye: on_ground(-22.0, 2.0, EYE), at: on_ground(-33.0, -18.0, 0.0) },
        // the hand-dug micro-voxel irrigation trench feeding from the river into the yard
        View { name: "trench".into(), eye: on_ground(-14.2, -1.6, 2.7), at: on_ground(-25.0, -3.9, -0.6) },
        // the open meadow, for the wind and the cloud shadows
        View { name: "meadow".into(), eye: on_ground(6.0, 14.0, 3.2), at: on_ground(40.0, 34.0, 0.0) },
        // the hen and her ducklings on the river
        View { name: "ducks".into(), eye: on_ground(-25.0, 22.0, 1.4), at: on_ground(-31.0, 18.0, -0.8) },
        // rabbits grazing on the lawn
        View { name: "rabbits".into(), eye: on_ground(-3.6, 2.4, 1.3), at: on_ground(-10.5, 5.0, 0.2) },
        // robins along the fence
        View { name: "robins".into(), eye: on_ground(7.4, -1.0, EYE), at: on_ground(2.0, -4.0, 1.5) },
        // the old oak, over the back fence
        View { name: "oak".into(), eye: on_ground(9.0, 3.0, EYE), at: on_ground(-5.0, 27.0, 7.0) },
        // the old oak against the sun, its edges lit through
        View { name: "backlit".into(), eye: on_ground(-16.0, 42.0, EYE), at: on_ground(-5.0, 27.0, 6.0) },
        // under it, by its trunk
        View { name: "under".into(), eye: on_ground(3.0, 17.0, EYE), at: on_ground(-5.0, 27.0, 3.0) },
        // the yard and farmhouse from the air
        View { name: "aerial".into(), eye: on_ground(25.0, 25.0, 22.0), at: on_ground(-8.0, -8.0, 0.0) },
        // up the road, where the woods begin at the foot of the hill
        View { name: "woods_edge".into(), eye: on_ground(72.0, 4.0, EYE), at: on_ground(115.0, 7.5, 3.0) },
        // deep in, on the track under the canopy
        View { name: "woods".into(), eye: on_ground(128.0, 8.4, EYE), at: on_ground(150.0, 0.0, 3.5) },
        // Bramble the hermit in his bear suit, at his camp by the track
        View { name: "hermit".into(), eye: on_ground(hermit::HERMIT_AT.x + 1.0, hermit::HERMIT_AT.y + 3.2, 1.55), at: on_ground(hermit::HERMIT_AT.x, hermit::HERMIT_AT.y, 1.05) },
        // the old sword in the moss, from a few steps off
        View { name: "sword".into(), eye: on_ground(forest::SWORD_AT.x - 2.6, forest::SWORD_AT.y + 2.0, EYE), at: on_ground(forest::SWORD_AT.x, forest::SWORD_AT.y, 0.1) },
    ]
}

#[derive(Default)]
struct ShotState {
    frame: u32,
    started: Option<Instant>,
    bench_start: Option<Instant>,
    last_frame_t: Option<Instant>,
    frame_ms: Vec<f32>,
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn shots(
    mut commands: Commands,
    mut state: Local<ShotState>,
    mut plan: Local<Vec<(u32, Box<dyn Fn(&mut Commands, &mut Transform, &mut Brush, &mut voxel_sim::FlushVoxels, Option<(&mut Transform, &mut Visibility, &mut character::PlayerCharacter)>) + Send + Sync>)>>,
    mut player: Single<&mut Transform, With<Player>>,
    mut char_q: Query<(&mut Transform, &mut Visibility, &mut character::PlayerCharacter), Without<Player>>,
    mut brush: ResMut<Brush>,
    mut flush: ResMut<voxel_sim::FlushVoxels>,
    voxels: Res<voxel::VoxelWorld>,
    far: Res<voxel_sim::FarHorizon>,
    mesh_q: Query<&Mesh3d>,
    look: Res<Look>,
    target: Res<ShotTarget>,
    mut exit: MessageWriter<AppExit>,
) {
    let dir = shots_dir().unwrap();
    let start = *state.started.get_or_insert_with(Instant::now);
    // give the shaders time to build before the first picture
    if state.frame == 0 && start.elapsed() < Duration::from_secs_f32(env_or("VILLAGE_WARMUP", 3.0)) {
        return;
    }
    let bench_mode = std::env::var("VILLAGE_BENCH").ok();
    if let Some(mode) = bench_mode {
        let walk_bench = mode == "walk";
        state.frame += 1;
        if state.frame == 1 {
            flush.flush_all = true;
            return;
        }
        if state.frame == 15 {
            let ents = mesh_q.iter().count();
            let mut s_tris = 0u64;
            let mut sh_tris = 0u64;
            let mut g_tris = 0u64;
            let mut w_tris = 0u64;
            let mut s_cy_ground = 0u64;
            let mut s_cy_above = 0u64;
            let mut g_leaf_chunks = 0u64;
            let mut g_ground_lod = [0u64; 4];
            let mut s_dist_band = [0u64; 3];
            let mut chunk_ents = 0usize;
            let center = voxels.stream_center.unwrap_or(IVec2::ZERO);
            for (&c, ch) in &voxels.chunks {
                let d2 = (c.x - center.x).pow(2) + (c.z - center.y).pow(2);
                let band = if d2 <= 20 { 0 } else if d2 <= 90 { 1 } else { 2 };
                s_tris += ch.solid_tris as u64;
                s_dist_band[band] += ch.solid_tris as u64;
                if ch.casts_shadow {
                    sh_tris += ch.solid_tris as u64;
                }
                if c.y <= 0 {
                    s_cy_ground += ch.solid_tris as u64;
                    g_ground_lod[(ch.grass_lod as usize).min(3)] += ch.grass_tris as u64;
                } else {
                    s_cy_above += ch.solid_tris as u64;
                    g_leaf_chunks += ch.grass_tris as u64;
                }
                g_tris += ch.grass_tris as u64;
                w_tris += ch.water_tris as u64;
                if ch.solid_entity.is_some() { chunk_ents += 1; }
                if ch.grass_entity.is_some() { chunk_ents += 1; }
                if ch.water_entity.is_some() { chunk_ents += 1; }
            }
            let far_ents = far.chunks.values().filter(|e| e.solid_entity.is_some()).count()
                + far.chunks.values().filter(|e| e.water_entity.is_some()).count();
            let far_tris: u64 = far.chunks.values().map(|e| (e.solid_tris + e.water_tris) as u64).sum();
            info!(
                "bench scene: {ents} entities (live_chunks={chunk_ents}, far={far_ents}, far_tris={far_tris}) | solid={s_tris} (shadow={sh_tris}, ground={s_cy_ground}, above={s_cy_above}, bands={s_dist_band:?}) | grass={g_tris} (above_leaves={g_leaf_chunks}, ground_by_lod={g_ground_lod:?}) | water={w_tris}"
            );
            let now = Instant::now();
            state.bench_start = Some(now);
            state.last_frame_t = Some(now);
            state.frame_ms.clear();
            return;
        }
        if state.frame > 15 {
            let now = Instant::now();
            if let Some(prev) = state.last_frame_t {
                let dt_ms = now.duration_since(prev).as_secs_f32() * 1000.0;
                if dt_ms > 18.0 && std::env::var("VILLAGE_PROFILE").is_ok() {
                    info!("slow frame #{}: {:.2}ms at {:?}", state.frame, dt_ms, player.translation.xz());
                }
                state.frame_ms.push(dt_ms);
            }
            state.last_frame_t = Some(now);
            if walk_bench {
                // Sprint forward ~0.45 m/frame (~54 m over 120 frames, crossing 13 chunk borders & multiple FarHorizon shifts!)
                let fwd = player.forward().as_vec3().with_y(0.0).normalize_or(Vec3::NEG_X);
                player.translation += fwd * env_or("VILLAGE_BENCH_STEP", 0.45);
                player.translation.y = terrain::height(player.translation.xz()) + EYE;
            }
        }
        let bench_frames = env_or("VILLAGE_BENCH_FRAMES", 120.0) as u32;
        if state.frame == 15 + bench_frames {
            let secs = state.bench_start.unwrap().elapsed().as_secs_f32();
            let fps = bench_frames as f32 / secs;
            state.frame_ms.sort_by(|a, b| a.total_cmp(b));
            let p50 = state.frame_ms[state.frame_ms.len() / 2];
            let p95 = state.frame_ms[(state.frame_ms.len() * 95) / 100];
            let max_ms = state.frame_ms.last().copied().unwrap_or(0.0);
            let tag = if walk_bench { "walk" } else { "steady" };
            info!(
                "bench {tag}: {bench_frames} frames in {:.2}s -> {:.1} FPS ({:.2} ms avg | p50={:.2} ms | p95={:.2} ms | max={:.2} ms)",
                secs, fps, 1000.0 / fps, p50, p95, max_ms
            );
            exit.write(AppExit::Success);
        }
        return;
    }
    if plan.is_empty() && state.frame == 0 {
        let styles: Vec<Style> = match std::env::var("VILLAGE_STYLE").ok().and_then(|s| Style::parse(&s)) {
            Some(s) => vec![s],
            None => vec![Style::Clean],
        };
        let mut f = 1;
        let only = std::env::var("VILLAGE_VIEWS").ok();
        for v in views(&look) {
            if only.as_ref().is_some_and(|o| !o.split(',').any(|n| n == v.name)) {
                continue;
            }
            let (eye, at, name) = (v.eye, v.at, v.name);
            let is_char_view = name == "character";
            info!("view {name}: eye {eye} looking at {at}");
            plan.push((
                f,
                Box::new(move |_, t, _, fl, ch| {
                    *t = Transform::from_translation(eye).looking_at(at, Vec3::Y);
                    fl.flush_all = true;
                    if let Some((ct, cv, cp)) = ch {
                        if is_char_view {
                            let pos = Vec3::new(1.6, terrain::height(Vec2::new(1.6, 0.4)), 0.4);
                            let to_eye = (eye - pos).xz();
                            // Character faces -Z; rotate slightly 3/4 toward camera
                            let yaw = (-to_eye.x).atan2(-to_eye.y) + 0.35;
                            *ct = Transform::from_translation(pos).with_rotation(Quat::from_rotation_y(yaw));
                            *cv = Visibility::Inherited;
                            cp.showcase_override = true;
                        } else {
                            cp.showcase_override = false;
                            *cv = Visibility::Hidden;
                        }
                    }
                }),
            ));
            // let the micro-voxel chunks flush & upload around the new spot
            f += 18;
            for style in styles.clone() {
                plan.push((f, Box::new(move |_, _, b, _, _| b.style = style)));
                f += 4;
                let image = target.0.clone();
                let path = format!("{dir}/{name}_{}.png", style.name());
                plan.push((f, Box::new(move |c, _, _, _, _| {
                    c.spawn(Screenshot::image(image.clone())).observe(save_to_disk(path.clone()));
                })));
                f += 4;
            }
        }
        plan.push((f + 40, Box::new(|_, _, _, _, _| {})));
        info!("shots: {} steps", plan.len());
    }
    state.frame += 1;
    let f = state.frame;
    let mut i = 0;
    while i < plan.len() {
        if plan[i].0 == f {
            let (_, step) = plan.remove(i);
            let ch = char_q.single_mut().ok().map(|(t, v, c)| (t.into_inner(), v.into_inner(), c.into_inner()));
            step(&mut commands, &mut player, &mut brush, &mut flush, ch);
        } else {
            i += 1;
        }
    }
    if plan.is_empty() {
        info!("shots done in {:.1}s", start.elapsed().as_secs_f32());
        exit.write(AppExit::Success);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spawn_at(xz: Vec2) -> (Player, Transform) {
        let y = terrain::height(xz) + EYE;
        (Player::default(), Transform::from_xyz(xz.x, y, xz.y))
    }

    #[test]
    fn jump_arcs_and_lands() {
        let (mut p, mut t) = spawn_at(Vec2::new(4.0, 0.8));
        let base_y = t.translation.y;
        let dt = 1.0 / 60.0;

        p.step(&mut t, Vec3::ZERO, false, true, dt, None);
        assert!(!p.grounded);

        let mut peak = base_y;
        let mut landed_at = None;
        for f in 1..90 {
            p.step(&mut t, Vec3::ZERO, false, false, dt, None);
            peak = peak.max(t.translation.y);
            if p.grounded && landed_at.is_none() {
                landed_at = Some(f);
            }
        }
        let rise = peak - base_y;
        assert!((0.9..=1.1).contains(&rise), "unexpected jump height {rise}");
        assert!(landed_at.is_some_and(|f| (34..=42).contains(&f)), "unexpected airtime {landed_at:?}");
        assert!((t.translation.y - base_y).abs() < 0.005, "didn't settle back to eye height");
    }

    #[test]
    fn no_double_jump_but_landing_buffer_fires() {
        let (mut p, mut t) = spawn_at(Vec2::new(4.0, 0.8));
        let base_y = t.translation.y;
        let dt = 1.0 / 60.0;

        p.step(&mut t, Vec3::ZERO, false, true, dt, None);
        // pressing Space near the apex must not boost into a double jump
        for f in 1..22 {
            p.step(&mut t, Vec3::ZERO, false, f == 15, dt, None);
        }
        assert!(t.translation.y - base_y < 1.1, "mid-air press boosted height");

        // wait until just before touchdown, press Space early, and confirm it chains
        while !p.grounded {
            let near_ground = t.translation.y - base_y < 0.18 && p.vel_y < 0.0;
            p.step(&mut t, Vec3::ZERO, false, near_ground && p.jump_buf == 0.0, dt, None);
        }
        p.step(&mut t, Vec3::ZERO, false, false, dt, None);
        assert!(!p.grounded, "buffered jump should launch on the next step after touchdown");
    }

    #[test]
    fn uphill_and_downhill_runs_jump_cleanly() {
        // run down into the river bed and jump mid-slope; run back up the bank and jump
        let (mut p, mut t) = spawn_at(Vec2::new(-24.0, 0.0));
        let dt = 1.0 / 60.0;
        for _ in 0..20 {
            p.step(&mut t, -Vec3::X, true, false, dt, None);
            assert!(p.grounded, "running downhill shouldn't float off the slope");
        }
        p.step(&mut t, -Vec3::X, true, true, dt, None);
        assert!(!p.grounded, "should jump while running downhill");
        for _ in 0..80 {
            p.step(&mut t, Vec3::ZERO, false, false, dt, None);
        }
        assert!(p.grounded);

        // sprint up the river bank and jump mid-climb
        let (mut p, mut t) = spawn_at(Vec2::new(terrain::river_x(0.0) + 1.5, 0.0));
        for _ in 0..10 {
            p.step(&mut t, Vec3::X, true, false, dt, None);
        }
        p.step(&mut t, Vec3::X, true, true, dt, None);
        assert!(!p.grounded, "uphill jump must not cancel on takeoff");
        p.step(&mut t, Vec3::X, true, false, dt, None);
        assert!(t.translation.y > terrain::height(t.translation.xz()) + EYE - 0.3);
    }

    #[test]
    fn dropping_out_of_flight_falls_to_ground() {
        let (mut p, mut t) = spawn_at(Vec2::new(4.0, 0.8));
        let dt = 1.0 / 60.0;
        p.flying = true;
        for _ in 0..20 {
            p.step(&mut t, Vec3::Y, false, false, dt, None);
        }
        assert!(!p.grounded);
        p.flying = false;
        p.step(&mut t, Vec3::ZERO, false, false, dt, None);
        assert!(!p.grounded);
        for _ in 0..120 {
            p.step(&mut t, Vec3::ZERO, false, false, dt, None);
        }
        assert!(p.grounded);
        let floor = terrain::height(t.translation.xz()) + EYE;
        assert!((t.translation.y - floor).abs() < 0.01);
    }
}
