//! Monet's evening light, in the scene itself rather than over the picture.
//!
//! - `Sunlit`: an extension of Bevy's standard material for the houses, the
//!   ground and the road. Where the sun grazes a surface, light creeps a
//!   little past the edge of the lit side, red most of all, so every form
//!   gets the hot red-orange rim the haystacks have against the sun.
//! - `SkyDome`: the sky itself, painted. Peach and apricot at the horizon, a
//!   gold blaze round the low sun, lilac-cream overhead, laid in strokes that
//!   are fixed to directions in the sky so they never slide as you move.
//!   (Bevy's atmosphere still colours the sunlight, the distance haze and
//!   the skylight; it just can't make a peach sky.)

use bevy::{
    asset::embedded_asset,
    light::{NotShadowCaster, NotShadowReceiver},
    mesh::MeshVertexBufferLayoutRef,
    pbr::{ExtendedMaterial, MaterialExtension, MaterialPipeline, MaterialPipelineKey},
    prelude::*,
    render::render_resource::{AsBindGroup, RenderPipelineDescriptor, SpecializedMeshPipelineError},
    shader::ShaderRef,
};

/// Bevy's standard material with the sun's red rim added.
pub type Lit = ExtendedMaterial<StandardMaterial, Sunlit>;

#[derive(Asset, AsBindGroup, Reflect, Debug, Clone)]
pub struct Sunlit {
    /// Direction toward the sun (xyz) and how strong the rim is (w).
    #[uniform(100)]
    pub sun: Vec4,
}

impl MaterialExtension for Sunlit {
    fn fragment_shader() -> ShaderRef {
        "embedded://village_game/sunlit.wesl".into()
    }
}

/// Wraps a standard material in the sun's rim.
pub fn lit(materials: &mut Assets<Lit>, base: StandardMaterial, to_sun: Vec3, rim: f32) -> Handle<Lit> {
    materials.add(ExtendedMaterial { base, extension: Sunlit { sun: to_sun.normalize().extend(rim) } })
}

#[derive(Asset, AsBindGroup, TypePath, Debug, Clone)]
pub struct SkyDome {
    /// Direction toward the sun (xyz) and the sky's brightness (w).
    #[uniform(0)]
    pub sun: Vec4,
}

impl Material for SkyDome {
    fn fragment_shader() -> ShaderRef {
        "embedded://village_game/sky.wesl".into()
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

/// How far away the sky is drawn: past everything, inside the haze.
const SKY_RADIUS: f32 = 400.0;

pub fn spawn_sky(
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    skies: &mut Assets<SkyDome>,
    to_sun: Vec3,
    brightness: f32,
) {
    commands.spawn((
        Sky,
        Mesh3d(meshes.add(Sphere::new(SKY_RADIUS).mesh().uv(96, 48))),
        MeshMaterial3d(skies.add(SkyDome { sun: to_sun.normalize().extend(brightness) })),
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
        embedded_asset!(app, "sunlit.wesl");
        embedded_asset!(app, "sky.wesl");
        app.add_plugins((MaterialPlugin::<Lit>::default(), MaterialPlugin::<SkyDome>::default()))
            .add_systems(PostUpdate, follow_camera.before(TransformSystems::Propagate));
    }
}
