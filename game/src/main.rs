//! The farm: an old fenced yard by a river, painted in grass and light. Dig
//! the ground, sow radishes and sunflowers, harvest them for more seed.
//!
//! Controls
//!   mouse ........ look            WASD ...... walk (Shift to hurry)
//!   Space ........ jump            F ......... fly / walk (Space / C up / down)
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
mod house;
mod inventory_ui;
mod items;
mod light;
mod map;
mod meadow;
mod paint;
mod piano;
mod props;
mod terrain;
mod trees;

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

    fn step(&mut self, t: &mut Transform, dir: Vec3, hurry: bool, jump_pressed: bool, dt: f32) {
        let dt = dt.clamp(0.0, 0.05);
        if self.flying {
            let speed = if hurry { 80.0 } else { 22.0 };
            let mut p = t.translation + dir.normalize_or_zero() * speed * dt;
            let floor = house::floor_at(p.xz(), p.y - EYE) + EYE;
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
        let old_target = house::floor_at(old_xz, feet) + EYE;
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
        let pushed = house::push_out(xz, feet);
        if pushed != xz {
            let n = (pushed - xz).normalize_or_zero();
            let into = self.vel_xz.dot(n);
            if into < 0.0 {
                self.vel_xz -= n * into;
            }
            xz = pushed;
        }
        // no walking through tree trunks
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

        let target = house::floor_at(xz, feet) + EYE;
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
    let asset_plugin = AssetPlugin {
        file_path: concat!(env!("CARGO_MANIFEST_DIR"), "/assets").into(),
        ..default()
    };
    if headless {
        app.add_plugins((
            DefaultPlugins
                .set(asset_plugin)
                .set(WindowPlugin { primary_window: None, exit_condition: ExitCondition::DontExit, ..default() })
                .disable::<WinitPlugin>(),
            ScheduleRunnerPlugin::run_loop(Duration::ZERO),
        ));
    } else {
        app.add_plugins(
            DefaultPlugins
                .set(asset_plugin)
                .set(WindowPlugin {
                    primary_window: Some(Window { title: "Farm".into(), ..default() }),
                    ..default()
                }),
        );
    }
    app.add_plugins((meadow::MeadowPlugin, light::LightPlugin, paint::PaintPlugin, terrain::TerrainPlugin, farm::FarmPlugin))
        .add_plugins((
            house::HousePlugin,
            piano::PianoPlugin { interactive: !headless },
            crops::CropsPlugin { demo: headless },
            items::ItemsPlugin { stocked: headless && std::env::var("VILLAGE_SHOWCASE").is_err() },
            hands::HandsPlugin,
            inventory_ui::InventoryUiPlugin { interactive: !headless },
            editor::EditorPlugin { interactive: !headless },
        ))
        .add_systems(Startup, (terrain::setup_assets, setup_scene))
        .add_systems(Update, apply_brush)
        .add_systems(Update, (controls.after(piano::interact_piano), look_around, walk, update_hud).chain().run_if(|| shots_dir().is_none()))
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

    // at the yard gate, looking in toward the table, yard, and farmhouse
    let mut start = Vec2::new(4.0, 0.8);
    let mut start_floor = terrain::height(start);
    let mut ahead = Vec3::new(-1.0, -0.22, -0.35).normalize();
    // VILLAGE_START=grove|house|piano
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
            Player::default(),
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

fn walk(keys: Res<ButtonInput<KeyCode>>, time: Res<Time>, player: Single<(&mut Transform, &mut Player)>) {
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
    player.step(&mut t, dir, hurry, jump, time.delta_secs());
}

fn controls(
    keys: Res<ButtonInput<KeyCode>>,
    mouse: Res<ButtonInput<MouseButton>>,
    mut cursor: Single<&mut CursorOptions>,
    mut brush: ResMut<Brush>,
    mut player: Single<&mut Player>,
    editing: Res<editor::Editing>,
    piano: Option<Res<piano::PianoState>>,
) {
    if keys.just_pressed(KeyCode::Escape) {
        cursor.grab_mode = CursorGrabMode::None;
        cursor.visible = true;
    }
    // in the editor (or while clicking piano keys) the pointer stays free
    let on_piano = piano.as_ref().is_some_and(|p| p.consumed_click);
    if cursor.grab_mode == CursorGrabMode::None && mouse.just_pressed(MouseButton::Left) && !editing.0 && !on_piano {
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
        s += "\nclick to look around (or click piano keys to play)";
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
        // at the gate, the demo plot and farmhouse in the yard
        View { name: "gate".into(), eye: on_ground(4.0, 0.8, EYE), at: on_ground(-8.0, -9.5, 1.4) },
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
        // the river
        View { name: "river".into(), eye: on_ground(-22.0, 2.0, EYE), at: on_ground(-33.0, -18.0, 0.0) },
        // the old oak, over the back fence
        View { name: "oak".into(), eye: on_ground(9.0, 3.0, EYE), at: on_ground(-5.0, 27.0, 7.0) },
        // the old oak against the sun, its edges lit through
        View { name: "backlit".into(), eye: on_ground(-16.0, 42.0, EYE), at: on_ground(-5.0, 27.0, 6.0) },
        // under it, by its trunk
        View { name: "under".into(), eye: on_ground(3.0, 17.0, EYE), at: on_ground(-5.0, 27.0, 3.0) },
        // the yard and farmhouse from the air
        View { name: "aerial".into(), eye: on_ground(25.0, 25.0, 22.0), at: on_ground(-8.0, -8.0, 0.0) },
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
            f += if std::env::var("VILLAGE_SHOWCASE").is_ok() { 45 } else { 120 };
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

        p.step(&mut t, Vec3::ZERO, false, true, dt);
        assert!(!p.grounded);

        let mut peak = base_y;
        let mut landed_at = None;
        for f in 1..90 {
            p.step(&mut t, Vec3::ZERO, false, false, dt);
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

        p.step(&mut t, Vec3::ZERO, false, true, dt);
        // pressing Space near the apex must not boost into a double jump
        for f in 1..22 {
            p.step(&mut t, Vec3::ZERO, false, f == 15, dt);
        }
        assert!(t.translation.y - base_y < 1.1, "mid-air press boosted height");

        // wait until just before touchdown, press Space early, and confirm it chains
        while !p.grounded {
            let near_ground = t.translation.y - base_y < 0.18 && p.vel_y < 0.0;
            p.step(&mut t, Vec3::ZERO, false, near_ground && p.jump_buf == 0.0, dt);
        }
        p.step(&mut t, Vec3::ZERO, false, false, dt);
        assert!(!p.grounded, "buffered jump should launch on the next step after touchdown");
    }

    #[test]
    fn uphill_and_downhill_runs_jump_cleanly() {
        // run down into the river bed and jump mid-slope; run back up the bank and jump
        let (mut p, mut t) = spawn_at(Vec2::new(-24.0, 0.0));
        let dt = 1.0 / 60.0;
        for _ in 0..20 {
            p.step(&mut t, -Vec3::X, true, false, dt);
            assert!(p.grounded, "running downhill shouldn't float off the slope");
        }
        p.step(&mut t, -Vec3::X, true, true, dt);
        assert!(!p.grounded, "should jump while running downhill");
        for _ in 0..80 {
            p.step(&mut t, Vec3::ZERO, false, false, dt);
        }
        assert!(p.grounded);

        // sprint up the river bank and jump mid-climb
        let (mut p, mut t) = spawn_at(Vec2::new(terrain::river_x(0.0) + 1.5, 0.0));
        for _ in 0..10 {
            p.step(&mut t, Vec3::X, true, false, dt);
        }
        p.step(&mut t, Vec3::X, true, true, dt);
        assert!(!p.grounded, "uphill jump must not cancel on takeoff");
        p.step(&mut t, Vec3::X, true, false, dt);
        assert!(t.translation.y > terrain::height(t.translation.xz()) + EYE - 0.3);
    }

    #[test]
    fn dropping_out_of_flight_falls_to_ground() {
        let (mut p, mut t) = spawn_at(Vec2::new(4.0, 0.8));
        let dt = 1.0 / 60.0;
        p.flying = true;
        for _ in 0..20 {
            p.step(&mut t, Vec3::Y, false, false, dt);
        }
        assert!(!p.grounded);
        p.flying = false;
        p.step(&mut t, Vec3::ZERO, false, false, dt);
        assert!(!p.grounded);
        for _ in 0..120 {
            p.step(&mut t, Vec3::ZERO, false, false, dt);
        }
        assert!(p.grounded);
        let floor = terrain::height(t.translation.xz()) + EYE;
        assert!((t.translation.y - floor).abs() < 0.01);
    }
}
