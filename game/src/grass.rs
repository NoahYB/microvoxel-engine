//! Meadow grass and wild flowers grown on the GPU.
//!
//! The ground is cut into 8 m tiles. Every tile draws one shared patch mesh per
//! level of detail; the vertex shader (`grass.wesl`) reads the baked field maps
//! to decide where each blade or flower stands, how tall it grows, what colour
//! it is and how it moves in the wind. Identical meshes and materials let Bevy
//! draw all the tiles of a level in a single instanced batch.

use bevy::{
    asset::{RenderAssetUsages, embedded_asset},
    camera::{primitives::Aabb, visibility::VisibilityRange},
    image::{ImageAddressMode, ImageFilterMode, ImageSampler, ImageSamplerDescriptor},
    light::NotShadowCaster,
    mesh::Indices,
    pbr::{ExtendedMaterial, MaterialExtension},
    prelude::*,
    render::render_resource::{AsBindGroup, Extent3d, PrimitiveTopology, ShaderType, TextureDimension, TextureFormat},
    shader::ShaderRef,
};
use village::{
    Rng,
    street::{FIELD_ORIGIN, FIELD_SIZE, FieldMaps, GRASS_AREA, Layout, TO_SUN, field_maps},
};

pub type PlantMaterial = ExtendedMaterial<StandardMaterial, PlantExt>;

pub struct GrassPlugin;

impl Plugin for GrassPlugin {
    fn build(&self, app: &mut App) {
        embedded_asset!(app, "grass.wesl");
        app.add_plugins(MaterialPlugin::<PlantMaterial>::default());
    }
}

#[derive(Asset, TypePath, AsBindGroup, Clone)]
pub struct PlantExt {
    #[uniform(100)]
    pub params: PlantParams,
    #[texture(101)]
    #[sampler(102)]
    pub field: Handle<Image>,
    #[texture(103)]
    pub bloom: Handle<Image>,
}

#[derive(ShaderType, Clone, Copy)]
pub struct PlantParams {
    pub field_origin: Vec2,
    pub field_size: f32,
    pub head_scale: f32,
    /// direction (world xz), strength, gustiness
    pub wind: Vec4,
    /// toward the sun (world)
    pub sun_dir: Vec4,
    /// sunlight colour and strength, as it lands on screen (after exposure)
    pub sun_col: Vec4,
    /// skylight colour and strength
    pub sky_col: Vec4,
}

impl MaterialExtension for PlantExt {
    fn vertex_shader() -> ShaderRef {
        "embedded://village_game/grass.wesl".into()
    }
    // the plants never cast shadows and the cameras don't use a prepass
    fn enable_prepass() -> bool {
        false
    }
    fn enable_shadows() -> bool {
        false
    }
}

const TILE: f32 = 8.0;
const FIELD_RES: usize = 448;

/// One level of detail: how many plants a tile holds and how they're drawn.
struct Lod {
    clumps: usize,
    blades: (usize, usize),
    segments: usize,
    blade_width: f32,
    flowers: usize,
    petals: usize,
    head_scale: f32,
    /// camera distances (to the tile's centre) where this level fades in and out
    fade_in: std::ops::Range<f32>,
    fade_out: std::ops::Range<f32>,
}

const LODS: [Lod; 3] = [
    Lod { clumps: 850, blades: (4, 8), segments: 3, blade_width: 0.06, flowers: 900, petals: 6, head_scale: 0.065, fade_in: 0.0..0.0, fade_out: 14.0..20.0 },
    Lod { clumps: 420, blades: (3, 4), segments: 2, blade_width: 0.1, flowers: 450, petals: 5, head_scale: 0.09, fade_in: 14.0..20.0, fade_out: 40.0..52.0 },
    Lod { clumps: 200, blades: (2, 3), segments: 1, blade_width: 0.24, flowers: 260, petals: 4, head_scale: 0.15, fade_in: 40.0..52.0, fade_out: 140.0..165.0 },
];
const VARIANTS: u64 = 3;

#[derive(Default)]
struct Patch {
    pos: Vec<[f32; 3]>,
    nrm: Vec<[f32; 3]>,
    col: Vec<[f32; 4]>,
    idx: Vec<u32>,
}

impl Patch {
    fn vert(&mut self, root: [f32; 2], t: f32, n: [f32; 3], r: [f32; 3], part: f32) -> u32 {
        self.pos.push([root[0], root[1], t]);
        self.nrm.push(n);
        self.col.push([r[0], r[1], r[2], part]);
        self.pos.len() as u32 - 1
    }

    /// A tapering strip from root to tip; the shader bends and colours it.
    fn stalk(&mut self, root: [f32; 2], segments: usize, width: f32, r: [f32; 3], part: f32) {
        let first = self.pos.len() as u32;
        for k in 0..segments {
            let t = k as f32 / segments as f32;
            self.vert(root, t, [-1.0, width, 0.0], r, part);
            self.vert(root, t, [1.0, width, 0.0], r, part);
        }
        let tip = self.vert(root, 1.0, [0.0, width, 0.0], r, part);
        for k in 0..segments as u32 - 1 {
            let a = first + k * 2;
            self.idx.extend([a, a + 1, a + 3, a, a + 3, a + 2]);
        }
        let a = first + (segments as u32 - 1) * 2;
        self.idx.extend([a, a + 1, tip]);
    }

    /// A flower: stem plus a cupped ring of petals and a centre, unit radius.
    fn flower(&mut self, root: [f32; 2], petals: usize, r: [f32; 3]) {
        self.stalk(root, 2, 0.03, r, 1.0);
        let turn = std::f32::consts::TAU / petals as f32;
        for p in 0..petals {
            let a = p as f32 * turn;
            let at = |rad: f32, da: f32| [rad * (a + da).cos(), 0.2 * rad * rad, rad * (a + da).sin()];
            let c = self.vert(root, 1.0, at(0.12, 0.0), r, 2.0);
            let left = self.vert(root, 1.0, at(0.62, -turn * 0.42), r, 2.0);
            let tip = self.vert(root, 1.0, at(1.0, 0.0), r, 2.0);
            let right = self.vert(root, 1.0, at(0.62, turn * 0.42), r, 2.0);
            self.idx.extend([c, left, tip, c, tip, right]);
        }
        let centre: Vec<u32> = (0..3)
            .map(|k| {
                let a = k as f32 * std::f32::consts::TAU / 3.0;
                self.vert(root, 1.0, [0.24 * a.cos(), 0.06, 0.24 * a.sin()], r, 3.0)
            })
            .collect();
        self.idx.extend(centre);
    }

    fn mesh(self) -> Mesh {
        Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::RENDER_WORLD)
            .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, self.pos)
            .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, self.nrm)
            .with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, self.col)
            .with_inserted_indices(Indices::U32(self.idx))
    }
}

fn patch_mesh(lod: &Lod, seed: u64) -> Mesh {
    let rng = Rng::new(seed);
    let mut p = Patch::default();
    let half = TILE / 2.0;
    for _ in 0..lod.clumps {
        // grass grows in tufts: one density draw per tuft so thinning removes whole tufts
        let centre = [rng.range(-half, half), rng.range(-half, half)];
        let tuft = rng.f() * 0.92;
        let n = lod.blades.0 + (rng.next() % (lod.blades.1 - lod.blades.0 + 1) as u64) as usize;
        let spread = 0.05 + 0.1 * rng.f();
        for _ in 0..n {
            let root = [
                (centre[0] + rng.range(-spread, spread)).clamp(-half, half),
                (centre[1] + rng.range(-spread, spread)).clamp(-half, half),
            ];
            let w = lod.blade_width * rng.range(0.7, 1.3);
            p.stalk(root, lod.segments, w, [tuft + rng.f() * 0.08, rng.f(), rng.f()], 0.0);
        }
    }
    for _ in 0..lod.flowers {
        let root = [rng.range(-half, half), rng.range(-half, half)];
        p.flower(root, lod.petals, [rng.f(), rng.f(), rng.f()]);
    }
    p.mesh()
}

fn map_image(texels: &[[f32; 4]], res: usize) -> Image {
    let data: Vec<u8> = texels
        .iter()
        .flat_map(|t| t.iter().flat_map(|v| half::f16::from_f32(*v).to_le_bytes()))
        .collect();
    let mut img = Image::new(
        Extent3d { width: res as u32, height: res as u32, depth_or_array_layers: 1 },
        TextureDimension::D2,
        data,
        TextureFormat::Rgba16Float,
        RenderAssetUsages::RENDER_WORLD,
    );
    img.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
        address_mode_u: ImageAddressMode::ClampToEdge,
        address_mode_v: ImageAddressMode::ClampToEdge,
        mag_filter: ImageFilterMode::Linear,
        min_filter: ImageFilterMode::Linear,
        ..default()
    });
    img
}

/// Lay the meadow: returns the number of tiles drawn.
pub fn spawn_meadow(
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    images: &mut Assets<Image>,
    materials: &mut Assets<PlantMaterial>,
    layout: &Layout,
) -> usize {
    let maps: FieldMaps = field_maps(layout, FIELD_RES);
    let texel = FIELD_SIZE / maps.res as f32;
    let field = images.add(map_image(&maps.field, maps.res));
    let bloom = images.add(map_image(&maps.bloom, maps.res));

    let patches: Vec<Vec<Handle<Mesh>>> = std::thread::scope(|s| {
        let jobs: Vec<_> = LODS
            .iter()
            .enumerate()
            .map(|(l, lod)| s.spawn(move || (0..VARIANTS).map(|v| patch_mesh(lod, 1000 + l as u64 * 10 + v)).collect::<Vec<_>>()))
            .collect();
        jobs.into_iter().map(|j| j.join().unwrap().into_iter().map(|m| meshes.add(m)).collect()).collect()
    });
    let mats: Vec<Handle<PlantMaterial>> = LODS
        .iter()
        .map(|lod| {
            materials.add(PlantMaterial {
                // lit per vertex in the shader: millions of tiny blades are far too
                // many pixels to run full PBR lighting on
                base: StandardMaterial { unlit: true, cull_mode: None, double_sided: false, ..default() },
                extension: PlantExt {
                    params: PlantParams {
                        field_origin: Vec2::from(FIELD_ORIGIN),
                        field_size: FIELD_SIZE,
                        head_scale: lod.head_scale,
                        wind: Vec4::new(0.8, 0.6, 0.32, 0.9),
                        sun_dir: Vec3::new(TO_SUN[0], TO_SUN[2], -TO_SUN[1]).normalize().extend(0.0),
                        sun_col: Vec4::new(1.0, 0.94, 0.82, 1.35),
                        sky_col: Vec4::new(0.62, 0.74, 0.95, 0.42),
                    },
                    field: field.clone(),
                    bloom: bloom.clone(),
                },
            })
        })
        .collect();

    // look a value up in the baked maps
    let sample = |x: f32, y: f32| {
        let i = (((x - FIELD_ORIGIN[0]) / texel) as usize).min(maps.res - 1);
        let j = (((y - FIELD_ORIGIN[1]) / texel) as usize).min(maps.res - 1);
        maps.field[j * maps.res + i]
    };

    let rng = Rng::new(77);
    let [x0, x1, y0, y1] = GRASS_AREA;
    let mut tiles = 0;
    let mut ty = y0;
    while ty < y1 {
        let mut tx = x0;
        while tx < x1 {
            let (cx, cy) = (tx + TILE / 2.0, ty + TILE / 2.0);
            let (mut lo, mut hi, mut grows) = (f32::MAX, f32::MIN, false);
            for j in 0..=8 {
                for i in 0..=8 {
                    let f = sample(tx + i as f32, ty + j as f32);
                    lo = lo.min(f[0]);
                    hi = hi.max(f[0]);
                    grows |= f[1] > 0.0;
                }
            }
            if grows {
                tiles += 1;
                let turn = Quat::from_rotation_y((rng.next() % 4) as f32 * std::f32::consts::FRAC_PI_2);
                let variant = (rng.next() % VARIANTS) as usize;
                // the patch is placed by the shader from the maps; this box is only for culling
                let aabb = Aabb::from_min_max(Vec3::new(-4.8, lo - 0.2, -4.8), Vec3::new(4.8, hi + 1.4, 4.8));
                for (l, lod) in LODS.iter().enumerate() {
                    commands.spawn((
                        Mesh3d(patches[l][variant].clone()),
                        MeshMaterial3d(mats[l].clone()),
                        Transform::from_xyz(cx, 0.0, -cy).with_rotation(turn),
                        aabb,
                        VisibilityRange { start_margin: lod.fade_in.clone(), end_margin: lod.fade_out.clone(), use_aabb: true },
                        NotShadowCaster,
                    ));
                }
            }
            tx += TILE;
        }
        ty += TILE;
    }
    tiles
}
