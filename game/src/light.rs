//! The light of the scene, and the two materials that paint with it.
//!
//! - `Look`: one resource holding the sun, the sky light and the fog, shared
//!   by Bevy's lights, the ground, the meadow (which lights itself) and the sky.
//! - `Ground`: Bevy's standard material with its colour painted procedurally
//!   from the same fields the grass grows from, so the land under and beyond
//!   the grass is the grass's own colour.
//! - `SkyDome`: a clear afternoon sky with drifting cumulus, whose horizon is
//!   the fog colour so the far land melts into it.

use bevy::{
    asset::uuid_handle,
    light::{NotShadowCaster, NotShadowReceiver},
    mesh::MeshVertexBufferLayoutRef,
    pbr::{ExtendedMaterial, MaterialExtension, MaterialPipeline, MaterialPipelineKey},
    prelude::*,
    render::{
        RenderApp,
        extract_resource::ExtractResource,
        render_resource::{AsBindGroup, RenderPipelineDescriptor, SpecializedMeshPipelineError},
    },
    shader::ShaderRef,
};

use crate::world_shader;

const GROUND_SHADER: Handle<Shader> = uuid_handle!("5f0c3a64-0b0e-4c1e-9d0e-6a3f2b8c1d03");
const SKY_SHADER: Handle<Shader> = uuid_handle!("5f0c3a64-0b0e-4c1e-9d0e-6a3f2b8c1d04");

/// The light: one place for everything that has to agree.
#[derive(Resource, Clone, ExtractResource)]
#[extract_app(RenderApp)]
pub struct Look {
    pub to_sun: Vec3,
    pub sun_colour: Color,
    pub sun_lux: f32,
    /// colour and brightness (cd/m²) of the light from the open sky
    pub sky_light: Color,
    pub sky_brightness: f32,
    /// colour (as seen, after exposure) and density of the haze
    pub fog: Color,
    pub fog_density: f32,
    pub zenith: Color,
    pub ev100: f32,
}

impl Default for Look {
    fn default() -> Self {
        // a clear summer afternoon, the sun a little past its height and warm
        Look {
            to_sun: Vec3::new(0.52, 0.56, -0.64).normalize(),
            sun_colour: Color::srgb(1.0, 0.92, 0.80),
            sun_lux: 32_000.0,
            // only a little cooler than white: a truly blue fill turns every
            // shadow (oak crown, trunk, the shade side of things) blue-grey,
            // a different colour from its lit side. Shade should stay in its
            // own colour family, just deeper.
            sky_light: Color::srgb(0.80, 0.86, 0.94),
            sky_brightness: 3_400.0,
            // a soft green-grey haze rather than sky blue: blue fog over
            // dark things (the oak's crown) tints them teal, apart from the
            // grass they stand in
            fog: Color::srgb(0.76, 0.84, 0.88),
            fog_density: 0.0019,
            zenith: Color::srgb(0.20, 0.46, 0.86),
            ev100: 12.9,
        }
    }
}

/// Bevy's standard material with its base colour painted by `ground.wesl`.
pub type Ground = ExtendedMaterial<StandardMaterial, GroundPaint>;

#[derive(Asset, AsBindGroup, Reflect, Debug, Clone)]
pub struct GroundPaint {
    /// how far the grass reaches (x), and the width of its fade (y)
    #[uniform(100)]
    pub grass: Vec4,
    /// the field map: dug cells
    #[texture(101)]
    pub field: Handle<Image>,
}

impl MaterialExtension for GroundPaint {
    fn fragment_shader() -> ShaderRef {
        GROUND_SHADER.into()
    }
}

pub fn ground_material(field: Handle<Image>) -> Ground {
    ExtendedMaterial {
        base: StandardMaterial { perceptual_roughness: 0.95, reflectance: 0.15, ..default() },
        extension: GroundPaint { grass: Vec4::new(175.0, 50.0, 0.0, 0.0), field },
    }
}

#[derive(Asset, AsBindGroup, TypePath, Debug, Clone)]
pub struct SkyDome {
    /// direction toward the sun (xyz)
    #[uniform(0)]
    pub sun: Vec4,
    /// the horizon: the fog's colour
    #[uniform(0)]
    pub horizon: Vec4,
    #[uniform(0)]
    pub zenith: Vec4,
}

impl Material for SkyDome {
    fn fragment_shader() -> ShaderRef {
        SKY_SHADER.into()
    }

    fn specialize(
        _: &MaterialPipeline,
        descriptor: &mut RenderPipelineDescriptor,
        _: &MeshVertexBufferLayoutRef,
        _: MaterialPipelineKey<Self>,
    ) -> Result<(), SpecializedMeshPipelineError> {
        // seen from inside
        descriptor.primitive.cull_mode = None;
        Ok(())
    }
}

/// Marks the sky dome, which travels with the camera.
#[derive(Component)]
pub struct Sky;

/// How far away the sky is drawn: past everything.
const SKY_RADIUS: f32 = 4000.0;

pub fn spawn_sky(commands: &mut Commands, meshes: &mut Assets<Mesh>, skies: &mut Assets<SkyDome>, look: &Look) {
    let lin = |c: Color| Vec4::from_array(c.to_linear().to_f32_array());
    commands.spawn((
        Sky,
        Mesh3d(meshes.add(Sphere::new(SKY_RADIUS).mesh().uv(96, 48))),
        MeshMaterial3d(skies.add(SkyDome { sun: look.to_sun.extend(1.0), horizon: lin(look.fog), zenith: lin(look.zenith) })),
        Transform::default(),
        NotShadowCaster,
        NotShadowReceiver,
    ));
}

fn follow_camera(cameras: Query<&GlobalTransform, With<Camera3d>>, mut sky: Query<&mut Transform, With<Sky>>) {
    let Some(eye) = cameras.iter().next() else { return };
    for mut t in &mut sky {
        t.translation = eye.translation();
    }
}

pub struct LightPlugin;

impl Plugin for LightPlugin {
    fn build(&self, app: &mut App) {
        let mut shaders = app.world_mut().resource_mut::<Assets<Shader>>();
        let _ = shaders.insert(&GROUND_SHADER, world_shader(include_str!("ground.wesl"), "ground.wesl"));
        let _ = shaders.insert(&SKY_SHADER, world_shader(include_str!("sky.wesl"), "sky.wesl"));
        app.add_plugins((MaterialPlugin::<Ground>::default(), MaterialPlugin::<SkyDome>::default()))
            .add_systems(PostUpdate, follow_camera.before(TransformSystems::Propagate));
    }
}
