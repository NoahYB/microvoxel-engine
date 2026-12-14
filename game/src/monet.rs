//! A last pass over the finished frame that grades it onto the palette of
//! Monet's "Haystacks" (see `monet_grade.wesl`). It runs on the camera that
//! draws last, so the world and the bouquet in your hand are graded together,
//! once.

use bevy::{
    asset::embedded_asset,
    core_pipeline::{Core3dSystems, FullscreenShader, schedule::Core3d, tonemapping::tonemapping},
    prelude::*,
    render::{
        RenderApp, RenderStartup,
        extract_component::{
            ComponentUniforms, DynamicUniformIndex, ExtractComponent, ExtractComponentPlugin, UniformComponentPlugin,
        },
        render_resource::{
            binding_types::{sampler, texture_2d, uniform_buffer},
            *,
        },
        renderer::{RenderContext, RenderDevice, ViewQuery},
        view::ViewTarget,
    },
};

/// Put this on the camera that draws last.
#[derive(Component, Clone, Copy, Default, ExtractComponent, ShaderType)]
#[extract_app(RenderApp)]
pub struct MonetGrade {
    /// Where the camera looks (yaw right, pitch up, radians): the brush
    /// strokes pan with it, so they stay on the scene as you look around
    /// instead of swimming over it.
    pub look: Vec2,
    /// 1 grades the frame, 0 shows it ungraded, for comparison.
    pub on: f32,
    pad: f32,
}

impl MonetGrade {
    pub fn new(on: bool) -> Self {
        MonetGrade { on: if on { 1.0 } else { 0.0 }, ..default() }
    }
}

fn follow_look(mut grades: Query<(&mut MonetGrade, &GlobalTransform)>) {
    for (mut grade, at) in &mut grades {
        let f = at.forward();
        grade.look = Vec2::new(f.x.atan2(-f.z), f.y.clamp(-1.0, 1.0).asin());
    }
}

pub struct MonetPlugin;

impl Plugin for MonetPlugin {
    fn build(&self, app: &mut App) {
        embedded_asset!(app, "monet_grade.wesl");
        app.add_plugins((ExtractComponentPlugin::<MonetGrade>::default(), UniformComponentPlugin::<MonetGrade>::default()))
            .add_systems(PostUpdate, follow_look.after(TransformSystems::Propagate));
        let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
            return;
        };
        render_app
            .add_systems(RenderStartup, init_grade)
            .add_systems(Core3d, grade.after(tonemapping).in_set(Core3dSystems::PostProcess));
    }
}

#[derive(Resource)]
struct GradePipeline {
    layout: BindGroupLayoutDescriptor,
    sampler: Sampler,
    pipeline: CachedRenderPipelineId,
}

fn init_grade(
    mut commands: Commands,
    device: Res<RenderDevice>,
    assets: Res<AssetServer>,
    fullscreen: Res<FullscreenShader>,
    cache: Res<PipelineCache>,
) {
    let layout = BindGroupLayoutDescriptor::new(
        "monet_grade_layout",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::FRAGMENT,
            (
                texture_2d(TextureSampleType::Float { filterable: true }),
                sampler(SamplerBindingType::Filtering),
                uniform_buffer::<MonetGrade>(true),
            ),
        ),
    );
    let pipeline = cache.queue_render_pipeline(RenderPipelineDescriptor {
        label: Some("monet_grade".into()),
        layout: vec![layout.clone()],
        vertex: fullscreen.to_vertex_state(),
        fragment: Some(FragmentState {
            shader: assets.load("embedded://village_game/monet_grade.wesl"),
            targets: vec![Some(ColorTargetState {
                // the cameras render in HDR (bloom and the atmosphere need it)
                format: TextureFormat::Rgba16Float,
                blend: None,
                write_mask: ColorWrites::ALL,
            })],
            ..default()
        }),
        ..default()
    });
    let sampler = device.create_sampler(&SamplerDescriptor::default());
    commands.insert_resource(GradePipeline { layout, sampler, pipeline });
}

fn grade(
    view: ViewQuery<(&ViewTarget, &MonetGrade, &DynamicUniformIndex<MonetGrade>)>,
    uniforms: Res<ComponentUniforms<MonetGrade>>,
    grade: Option<Res<GradePipeline>>,
    cache: Res<PipelineCache>,
    device: Res<RenderDevice>,
    mut ctx: RenderContext,
) {
    let Some(grade) = grade else { return };
    let (target, settings, index) = view.into_inner();
    let Some(uniform) = uniforms.uniforms().binding() else { return };
    if settings.on == 0.0 || target.main_texture_format() != TextureFormat::Rgba16Float {
        return;
    }
    let Some(pipeline) = cache.get_render_pipeline(grade.pipeline) else { return };
    let post = target.post_process_write();
    let bind_group = device.create_bind_group(
        "monet_grade",
        &cache.get_bind_group_layout(&grade.layout),
        &BindGroupEntries::sequential((post.source, &grade.sampler, uniform)),
    );
    let mut pass = ctx.command_encoder().begin_render_pass(&RenderPassDescriptor {
        label: Some("monet_grade"),
        color_attachments: &[Some(RenderPassColorAttachment {
            view: post.destination,
            depth_slice: None,
            resolve_target: None,
            ops: Operations::default(),
        })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, &bind_group, &[index.index()]);
    pass.draw(0..3, 0..1);
}
