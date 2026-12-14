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

mod flora;
mod light;
mod meadow;

use std::collections::HashMap;
use std::f32::consts::FRAC_PI_2;

use bevy::{
    asset::RenderAssetUsages,
    camera::{Exposure, Hdr, visibility::RenderLayers},
    core_pipeline::tonemapping::Tonemapping,
    image::{ImageAddressMode, ImageFilterMode, ImageSampler, ImageSamplerDescriptor},
    input::mouse::{AccumulatedMouseMotion, AccumulatedMouseScroll},
    light::{
        Atmosphere, AtmosphereEnvironmentMapLight, CascadeShadowConfigBuilder, DirectionalLightShadowMap, NotShadowCaster,
        SunDisk,
        atmosphere::{Falloff, PhaseFunction, ScatteringMedium, ScatteringTerm},
        light_consts::lux,
    },
    math::Affine2,
    mesh::Indices,
    pbr::AtmosphereSettings,
    post_process::bloom::Bloom,
    prelude::*,
    render::{
        render_resource::{Extent3d, PrimitiveTopology, TextureDimension, TextureFormat},
        view::screenshot::{Screenshot, save_to_disk},
    },
    window::{CursorGrabMode, CursorOptions},
};
use village::{
    Obj, Rng,
    game::*,
    hex, pal, srgb_to_linear,
    street::*,
    textures::{self, MaterialTextures, Texture},
};

const EYE: f32 = 1.65;
const REACH: f32 = 4.0;
const MAX_BOUQUET: usize = 16;
const DECORATED_AT: u32 = 3;
const VIEW_LAYER: usize = 1;
/// Decorations are a little larger than life so a dressed house reads from across the field.
const DECOR_SCALE: f32 = 1.8;
/// Field finds are drawn a bit larger than life so they stand out of the grass.
const PICK_SCALE: f32 = 2.1;
const EXPOSURE: f32 = 12.5;

/// Camera exposure; `VILLAGE_EV` overrides it while tuning.
fn exposure() -> f32 {
    env_or("VILLAGE_EV", EXPOSURE)
}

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

/// The flowers you pick are the same plants that grow in the meadow.
fn flower_mesh(kind: ItemKind, variant: u32) -> Option<Mesh> {
    let lin = |c: u32| Vec3::from_array(srgb_to_linear(village::hex(c)));
    let (species, petal) = match kind {
        ItemKind::Poppy => (flora::POPPY, lin([0xee291c, 0xc81e1e, 0xf86b38][variant as usize % 3])),
        ItemKind::Cornflower => (flora::CORNFLOWER, lin(0x4d7af7)),
        ItemKind::Daisy => (flora::DAISY, lin(0xfcfaee)),
        ItemKind::Buttercup => (flora::BUTTERCUP, lin(0xffd41e)),
        _ => return None,
    };
    let height = 0.32 + 0.04 * variant as f32;
    let (pos, nrm, col, idx) = flora::plain(species, petal, height, 1.6, 0.55 + 0.12 * variant as f32);
    Some(
        Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::RENDER_WORLD)
            .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, pos)
            .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, nrm)
            .with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, col)
            .with_inserted_indices(Indices::U32(idx)),
    )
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
    let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::RENDER_WORLD)
        .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, pos)
        .with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, col)
        .with_inserted_indices(Indices::U32(idx));
    if o.normals.len() == o.verts.len() {
        mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, o.normals.iter().map(|n| bv(*n).to_array()).collect::<Vec<_>>());
    } else {
        mesh.compute_normals();
    }
    if o.uvs.len() == o.verts.len() {
        mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, o.uvs.clone());
        let _ = mesh.generate_tangents();
    }
    mesh
}

fn srgb(h: u32) -> Color {
    let c = hex(h);
    Color::srgb(c[0], c[1], c[2])
}

// ---------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------

/// The generated street layout, kept for the demo and for placing the player.
#[derive(Resource, Deref)]
struct Town(Layout);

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
        .insert_resource(GlobalAmbientLight { brightness: 0.0, ..default() })
        .insert_resource(DirectionalLightShadowMap { size: 4096 })
        .init_resource::<Bouquet>()
        .init_resource::<Target>()
        .init_resource::<Toast>()
        .add_plugins(DefaultPlugins.set(WindowPlugin {
            primary_window: Some(Window {
                title: "Bouquet — a village in bloom".into(),
                resolution: if skip("lowres") {
                    bevy::window::WindowResolution::new(1280, 720).with_scale_factor_override(1.0)
                } else {
                    default()
                },
                // the demo measures real headroom, so it doesn't wait for the display
                present_mode: if std::env::var("VILLAGE_DEMO").is_ok() {
                    bevy::window::PresentMode::AutoNoVsync
                } else {
                    bevy::window::PresentMode::AutoVsync
                },
                // and stays in front, since macOS stops drawing a hidden window
                window_level: if std::env::var("VILLAGE_DEMO").is_ok() {
                    bevy::window::WindowLevel::AlwaysOnTop
                } else {
                    bevy::window::WindowLevel::Normal
                },
                ..default()
            }),
            ..default()
        }))
        .add_plugins((meadow::MeadowPlugin, light::LightPlugin))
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

/// `VILLAGE_SKIP=grass,flowers,...` leaves parts out, for profiling.
fn skip(part: &str) -> bool {
    std::env::var("VILLAGE_SKIP").is_ok_and(|v| v.split(',').any(|p| p == part))
}

fn texture_image(t: &Texture, srgb: bool) -> Image {
    let mut img = Image::new(
        Extent3d { width: t.size, height: t.size, depth_or_array_layers: 1 },
        TextureDimension::D2,
        t.mips[0].clone(),
        if srgb { TextureFormat::Rgba8UnormSrgb } else { TextureFormat::Rgba8Unorm },
        RenderAssetUsages::RENDER_WORLD,
    );
    img.data = Some(t.mips.concat());
    img.texture_descriptor.mip_level_count = t.mips.len() as u32;
    img.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
        address_mode_u: ImageAddressMode::Repeat,
        address_mode_v: ImageAddressMode::Repeat,
        mag_filter: ImageFilterMode::Linear,
        min_filter: ImageFilterMode::Linear,
        mipmap_filter: ImageFilterMode::Linear,
        anisotropy_clamp: 16,
        ..default()
    });
    img
}

/// A number from the environment, for tuning, or the default.
fn env_or(key: &str, default: f32) -> f32 {
    std::env::var(key).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

/// How bright the lavender shadow light is, as a share of raw sunlight;
/// `VILLAGE_FILL` overrides it while tuning.
fn fill_strength() -> f32 {
    env_or("VILLAGE_FILL", 0.08)
}

/// The air of a hazy summer evening. Earth's air, plus a dense haze lying
/// close to the ground, dusty enough to soak up a little more blue than red.
/// With the sun low, its light crosses so much haze that it arrives gold, the
/// sky around it glows peach, and distance turns pink-gold rather than blue,
/// as in Monet's "Haystacks". The haze is thick for real air because the
/// village is small: it has to show over 100 m, not 10 km.
fn evening_air() -> ScatteringMedium {
    let (haze, dust, air) = (env_or("VILLAGE_HAZE", 0.5), env_or("VILLAGE_DUST", 1.0), env_or("VILLAGE_AIR", 0.8));
    let height = 100_000.0; // the atmosphere's depth, which falloffs are measured in
    ScatteringMedium::new(
        4096,
        256,
        [
            // the air itself, a little thinner in blue than Earth's so the
            // haze wins
            ScatteringTerm {
                absorption: Vec3::ZERO,
                scattering: Vec3::new(5.802e-6, 13.558e-6, 33.100e-6) * air,
                falloff: Falloff::Exponential { scale: 8_000.0 / height },
                phase: PhaseFunction::Rayleigh,
            },
            // summer dust and pollen, many times Earth's average aerosol and
            // yellowish: it soaks up blue, so the light it scatters is warm
            ScatteringTerm {
                absorption: Vec3::new(0.5e-6, 1.5e-6, 4.0e-6) * dust,
                scattering: Vec3::new(40.0e-6, 37.0e-6, 32.0e-6) * dust,
                falloff: Falloff::Exponential { scale: 1_500.0 / height },
                phase: PhaseFunction::Mie { asymmetry: 0.78 },
            },
            // the low haze over the fields: pollen and dust
            ScatteringTerm {
                absorption: Vec3::new(0.03e-3, 0.14e-3, 0.42e-3) * haze,
                scattering: Vec3::new(0.5e-3, 0.46e-3, 0.38e-3) * haze,
                falloff: Falloff::Exponential { scale: 250.0 / height },
                phase: PhaseFunction::Mie { asymmetry: 0.72 },
            },
            // ozone, as Earth's
            ScatteringTerm {
                absorption: Vec3::new(0.650e-6, 1.881e-6, 0.085e-6),
                scattering: Vec3::ZERO,
                falloff: Falloff::Tent { center: 0.75, width: 0.3 },
                phase: PhaseFunction::Isotropic,
            },
        ],
    )
    .with_label("evening_air")
}

fn textured(images: &mut Assets<Image>, tex: MaterialTextures, roughness: f32) -> StandardMaterial {
    StandardMaterial {
        base_color_texture: Some(images.add(texture_image(&tex.albedo, true))),
        normal_map_texture: Some(images.add(texture_image(&tex.normal, false))),
        perceptual_roughness: roughness,
        reflectance: 0.3,
        uv_transform: Affine2::from_scale(Vec2::splat(1.0 / tex.tile_m)),
        ..default()
    }
}

fn setup_world(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut sunlit: ResMut<Assets<light::Lit>>,
    mut skies: ResMut<Assets<light::SkyDome>>,
    mut images: ResMut<Assets<Image>>,
    mut media: ResMut<Assets<ScatteringMedium>>,
) {
    let t0 = std::time::Instant::now();
    let layout = Layout::default();

    // materials
    let (stone_t, slate_t, grass_t, dirt_t) = std::thread::scope(|s| {
        let a = s.spawn(|| textures::stone_wall(1024));
        let b = s.spawn(|| textures::slate_roof(1024));
        let c = s.spawn(|| textures::grass_ground(1024));
        let d = s.spawn(|| textures::dirt_road(1024));
        (a.join().unwrap(), b.join().unwrap(), c.join().unwrap(), d.join().unwrap())
    });
    // stone, slate, earth and paint all glow red-orange where the low sun
    // rakes across them
    let to_sun = bv(TO_SUN);
    let rim = env_or("VILLAGE_RIM", 1.0);
    let mut lit = |m: StandardMaterial| light::lit(&mut sunlit, m, to_sun, rim);
    let stone = lit(textured(&mut images, stone_t, 0.92));
    let slate = lit(textured(&mut images, slate_t, 0.62));
    let ground = lit(textured(&mut images, grass_t, 0.95));
    let road = lit(textured(&mut images, dirt_t, 0.9));
    let paint = lit(StandardMaterial { perceptual_roughness: 0.55, reflectance: 0.35, ..default() });
    let glass = materials.add(StandardMaterial { perceptual_roughness: 0.06, reflectance: 0.7, ..default() });
    let plants = materials.add(StandardMaterial {
        perceptual_roughness: 0.7,
        reflectance: 0.3,
        cull_mode: None,
        double_sided: true,
        ..default()
    });

    // village, ground and road
    let parts = build_village(&layout);
    for (o, m) in [(&parts.stone, &stone), (&parts.roof, &slate), (&parts.paint, &paint)] {
        commands.spawn((Mesh3d(meshes.add(obj_mesh(o))), MeshMaterial3d(m.clone())));
    }
    commands.spawn((Mesh3d(meshes.add(obj_mesh(&parts.glass))), MeshMaterial3d(glass)));
    for g in build_ground(&layout) {
        commands.spawn((Mesh3d(meshes.add(obj_mesh(&g))), MeshMaterial3d(ground.clone()), NotShadowCaster));
    }
    commands.spawn((Mesh3d(meshes.add(obj_mesh(&build_road(&layout)))), MeshMaterial3d(road), NotShadowCaster));

    // the meadow: grass and wild flowers grown on the GPU
    if !skip("grass") {
        meadow::grow_meadow(&mut commands, &mut images, &layout);
    }

    // things to pick
    let mut items = HashMap::new();
    for k in ItemKind::ALL {
        for v in 0..VARIANTS {
            items.insert((k, v), meshes.add(flower_mesh(k, v).unwrap_or_else(|| obj_mesh(&item_mesh(k, v)))));
        }
    }
    // things you can pick glow softly, so they stand out from the wild meadow
    let glowing = materials.add(StandardMaterial {
        perceptual_roughness: 0.7,
        reflectance: 0.3,
        cull_mode: None,
        double_sided: true,
        emissive: LinearRgba::rgb(1.0, 0.92, 0.75) * 0.06,
        ..default()
    });
    for it in pickups(&layout, 1000).into_iter().filter(|_| !skip("pickups")) {
        commands.spawn((
            Mesh3d(items[&(it.kind, it.variant)].clone()),
            MeshMaterial3d(glowing.clone()),
            Transform::from_translation(bv(it.pos))
                .with_rotation(Quat::from_rotation_y(it.yaw.to_radians()))
                .with_scale(Vec3::splat(PICK_SCALE)),
            Pickable { kind: it.kind, variant: it.variant },
            NotShadowCaster,
        ));
    }
    let ribbon_mat = materials.add(StandardMaterial { base_color: srgb(pal::POPPY), perceptual_roughness: 0.5, ..default() });
    commands.insert_resource(Art { items, paint: plants, ribbon: meshes.add(Torus::new(0.022, 0.042)), ribbon_mat });

    // physically based sky and sun
    if !skip("atmos") {
        commands.spawn(Atmosphere::earth(media.add(evening_air())));
    }
    if !skip("sky") {
        light::spawn_sky(&mut commands, &mut meshes, &mut skies, to_sun, env_or("VILLAGE_SKY", 1.05));
    }
    // The light in shadow. Monet paints shadows lavender and blue-violet, the
    // opposite of the gold sunlight, rather than dark: a soft cool light from
    // the side away from the sun, high enough to reach under the eaves.
    let away = Vec3::new(-TO_SUN[0], -TO_SUN[1], 0.0).normalize();
    commands.spawn((
        DirectionalLight {
            color: Color::srgb(0.6, 0.5, 0.95),
            illuminance: lux::RAW_SUNLIGHT * fill_strength(),
            shadow_maps_enabled: false,
            ..default()
        },
        Transform::default().looking_to(-bv([away.x * 0.75, away.y * 0.75, 0.66]), Vec3::Y),
        RenderLayers::from_layers(&[0, VIEW_LAYER]),
    ));
    commands.spawn((
        DirectionalLight { illuminance: lux::RAW_SUNLIGHT, shadow_maps_enabled: !skip("shadows"), ..default() },
        Transform::default().looking_to(-bv(TO_SUN), Vec3::Y),
        CascadeShadowConfigBuilder { first_cascade_far_bound: 14.0, maximum_distance: 160.0, ..default() }.build(),
        SunDisk::EARTH,
        RenderLayers::from_layers(&[0, VIEW_LAYER]),
    ));

    // the player starts on the road out in the fields, looking up the street
    let (_, s0) = layout.road.nearest(0.5, -42.0);
    let (p0, _, _) = layout.road.at(s0);
    let (p1, _, _) = layout.road.at(s0 + 40.0);
    let eye = Vec3::new(p0[0], ground_y(p0[0], -p0[1]) + EYE, -p0[1]);
    commands.spawn((
        Player,
        Transform::from_translation(eye).looking_at(bv([p1[0], p1[1], 2.2]), Vec3::Y),
        Visibility::default(),
        children![
            (
                Camera3d::default(),
                Projection::from(PerspectiveProjection { fov: 70f32.to_radians(), ..default() }),
                if skip("msaa") { Msaa::Off } else { Msaa::Sample4 },
                AtmosphereSettings::default(),
                AtmosphereEnvironmentMapLight::default(),
                Exposure { ev100: exposure() },
                Tonemapping::AcesFitted,
                Bloom::NATURAL,
                meadow::MeadowCamera,
            ),
            (
                Camera3d::default(),
                // draw over the world camera's image instead of clearing it
                Camera { order: 1, clear_color: ClearColorConfig::None, is_active: !skip("viewmodel"), ..default() },
                Hdr,
                Projection::from(PerspectiveProjection { fov: 55f32.to_radians(), ..default() }),
                Exposure { ev100: exposure() },
                Tonemapping::AcesFitted,
                // the bouquet doesn't see the sky probe, so give it the evening's
                // lilac-peach fill
                AmbientLight { color: Color::srgb(0.9, 0.74, 0.86), brightness: 3500.0, ..default() },
                RenderLayers::layer(VIEW_LAYER),
                if skip("msaa") { Msaa::Off } else { Msaa::Sample4 },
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

    let houses = Houses::new(layout.houses.clone());
    commands.insert_resource(Village { decorations: vec![0; houses.len()], houses, won: false });
    info!("world built in {:.1}s: {} houses", t0.elapsed().as_secs_f32(), layout.houses.len());
    commands.insert_resource(Town(layout));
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
            tr.scale = Vec3::splat(PICK_SCALE);
        }
        *last = cur;
    }
    if let Some(Ok((_, mut tr))) = cur.map(|e| items.get_mut(e)) {
        tr.scale = Vec3::splat(PICK_SCALE * (1.2 + 0.1 * (t * 6.0).sin()));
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

fn look_from(player: &mut Transform, at: [f32; 2], toward: [f32; 3]) {
    let eye = Vec3::new(at[0], ground_y(at[0], -at[1]) + EYE, -at[1]);
    *player = Transform::from_translation(eye).looking_at(bv(toward), Vec3::Y);
}

#[allow(clippy::too_many_arguments)]
fn demo(
    mut commands: Commands,
    mut frame: Local<u32>,
    mut timing: Local<Vec<f32>>,
    time: Res<Time>,
    mut player: Single<&mut Transform, With<Player>>,
    mut cursor: Single<&mut CursorOptions>,
    art: Res<Art>,
    layout: Res<Town>,
    mut village: ResMut<Village>,
    mut bouquet: ResMut<Bouquet>,
    mut toast: ResMut<Toast>,
    mut exit: MessageWriter<AppExit>,
    meadow_gpu: Res<meadow::MeadowTiming>,
) {
    let dir = std::env::var("VILLAGE_DEMO").unwrap();
    *frame += 1;
    let f = *frame;
    let shot = |commands: &mut Commands, name: &str| {
        commands.spawn(Screenshot::primary_window()).observe(save_to_disk(format!("{dir}/{name}.png")));
    };
    // skip warm-up and the frames right after a screenshot
    if f > 100 && ![151, 152, 211, 212, 271, 272, 281, 282, 361, 362].contains(&f) {
        timing.push(time.delta_secs() * 1000.0);
    }
    let road = &layout.road;
    match f {
        1 => {
            cursor.grab_mode = CursorGrabMode::Locked;
            cursor.visible = false;
            bouquet.items = vec![
                (ItemKind::Poppy, 0),
                (ItemKind::Daisy, 1),
                (ItemKind::Cornflower, 0),
                (ItemKind::Poppy, 2),
                (ItemKind::Wheat, 1),
                (ItemKind::Feather, 0),
                (ItemKind::Buttercup, 2),
                (ItemKind::Poppy, 1),
            ];
        }
        150 => shot(&mut commands, "game_road"),
        160 => {
            // in the street, looking along it
            let (_, s) = road.nearest(2.0, 2.0);
            let (p, _, _) = road.at(s);
            let (q, _, _) = road.at(s + 25.0);
            look_from(&mut player, p, [q[0], q[1], 2.0]);
        }
        210 => shot(&mut commands, "game_street"),
        220 => {
            // out in the meadow, looking across a flower drift
            look_from(&mut player, [-22.0, -18.0], [-8.0, 6.0, 0.4]);
        }
        270 => shot(&mut commands, "game_meadow"),
        280 => {
            // decorate the house nearest the road at the village centre
            let (_, s) = road.nearest(2.0, 8.0);
            let (p, _, _) = road.at(s);
            let (hi, h) = village
                .houses
                .houses
                .iter()
                .enumerate()
                .min_by(|a, b| {
                    let d = |h: &&village::House| (h.x - p[0]).powi(2) + (h.y - p[1]).powi(2);
                    d(&a.1).total_cmp(&d(&b.1))
                })
                .map(|(i, h)| (i, h.clone()))
                .unwrap();
            let r = h.rot.to_radians();
            let n = [r.sin(), -r.cos()]; // the front faces the road
            let stand = [h.x + n[0] * (h.d / 2.0 + 6.5), h.y + n[1] * (h.d / 2.0 + 6.5)];
            look_from(&mut player, stand, [h.x, h.y, 2.2]);
            let eye = player.translation;
            let rng = Rng::new(5);
            let mut placed = 0;
            for k in 0..24 {
                let along = rng.range(-h.w / 2.0 + 0.5, h.w / 2.0 - 0.5);
                let (tx, ty) = (h.x + r.cos() * along, h.y + r.sin() * along);
                let tz = if k < 16 { rng.range(0.4, 1.3) } else { rng.range(1.8, h.wall_h - 0.3) };
                let aim = bv([tx, ty, tz]) - eye;
                if let Some(hit) = village.houses.raycast(to_gen(eye), to_gen(aim), 20.0) {
                    let kind = ItemKind::ALL[(rng.next() % 8) as usize];
                    tuck(&mut commands, &art, kind, (rng.next() % 3) as u32, bv(hit.point), bv(hit.normal));
                    placed += 1;
                }
            }
            let aim = bv([h.x, h.y, 2.4]) - eye;
            if let Some(hit) = village.houses.raycast(to_gen(eye), to_gen(aim), 20.0) {
                let bunch = [(ItemKind::Wheat, 0), (ItemKind::Poppy, 0), (ItemKind::Wheat, 2), (ItemKind::Daisy, 0), (ItemKind::Cornflower, 1), (ItemKind::Wheat, 1)];
                hang_bouquet(&mut commands, &art, &bunch, bv(hit.point), bv(hit.normal));
            }
            add_decoration(&mut village, &mut toast, hi, placed);
            bouquet.selected = 3;
        }
        360 => shot(&mut commands, "game_house"),
        380 => {
            let n = timing.len();
            let avg = timing.iter().sum::<f32>() / n as f32;
            timing.sort_by(f32::total_cmp);
            let pct = |q: f32| timing[((n - 1) as f32 * q) as usize];
            info!(
                "demo: average {:.1} fps over {} frames; frame ms p50 {:.1}, p95 {:.1}, max {:.1}",
                1000.0 / avg,
                n,
                pct(0.5),
                pct(0.95),
                pct(1.0)
            );
            let gpu = meadow_gpu.0.lock().unwrap();
            if !gpu.is_empty() {
                let mut ms = gpu.clone();
                ms.sort_by(f32::total_cmp);
                info!("demo: meadow GPU time p50 {:.2} ms, max {:.2} ms over {} samples", ms[ms.len() / 2], ms[ms.len() - 1], ms.len());
            }
            exit.write(AppExit::Success);
        }
        _ => {}
    }
}
