//! The meadow: grass, culled and drawn entirely on the GPU, forever in every
//! direction.
//!
//! Each frame, for the main camera:
//! 1. a compute pass (`meadow_cull.wesl`) walks cell grids around the camera,
//!    one per level of detail, asks the procedural world (`world.wgsl`) what
//!    grows in each cell, keeps the cells that are in view and growing, and
//!    writes them as instances into one bucket per level. Each bucket's count
//!    goes straight into its indirect draw arguments;
//! 2. a render pass (`meadow_draw.wesl`) issues one indirect draw per bucket.
//!    Grass has no vertex data: blades are built from `vertex_index`.
//!
//! The pass runs just before Bevy's opaque pass, into the same colour and
//! depth targets, and lights and fogs itself the way Bevy's materials do.

use std::sync::{
    Arc, Mutex,
    atomic::{AtomicU32, Ordering},
};

use bevy::{
    asset::uuid_handle,
    camera::{MainPassResolutionOverride, Viewport},
    core_pipeline::{Core3dSystems, core_3d::main_opaque_pass_3d, schedule::Core3d},
    platform::collections::HashMap,
    prelude::*,
    render::{
        Render, RenderApp, RenderStartup, RenderSystems,
        camera::ExtractedCamera,
        render_asset::RenderAssets,
        texture::GpuImage,
        extract_component::{ExtractComponent, ExtractComponentPlugin},
        extract_resource::ExtractResourcePlugin,
        globals::{GlobalsBuffer, GlobalsUniform},
        render_resource::{
            binding_types::{storage_buffer_read_only_sized, storage_buffer_sized, texture_2d, uniform_buffer},
            *,
        },
        renderer::{RenderContext, RenderDevice, RenderQueue, ViewQuery},
        view::{ExtractedView, Msaa, ViewDepthStencilTexture, ViewTarget, ViewUniform, ViewUniformOffset, ViewUniforms},
    },
};

use crate::{Look, world_shader};

const CULL_SHADER: Handle<Shader> = uuid_handle!("5f0c3a64-0b0e-4c1e-9d0e-6a3f2b8c1d01");
const DRAW_SHADER: Handle<Shader> = uuid_handle!("5f0c3a64-0b0e-4c1e-9d0e-6a3f2b8c1d02");

/// The camera the meadow is drawn for.
#[derive(Component, Clone, ExtractComponent)]
#[extract_app(RenderApp)]
pub struct MeadowCamera;

/// GPU time the meadow took (compute and draw), in ms, as samples arrive.
#[derive(Resource, Clone, Default)]
pub struct MeadowTiming(pub Arc<Mutex<Vec<f32>>>);

pub struct MeadowPlugin;

impl Plugin for MeadowPlugin {
    fn build(&self, app: &mut App) {
        let mut shaders = app.world_mut().resource_mut::<Assets<Shader>>();
        let _ = shaders.insert(&CULL_SHADER, world_shader(include_str!("meadow_cull.wesl"), "meadow_cull.wesl"));
        let _ = shaders.insert(&DRAW_SHADER, world_shader(include_str!("meadow_draw.wesl"), "meadow_draw.wesl"));
        app.add_plugins((ExtractResourcePlugin::<Look>::default(), ExtractComponentPlugin::<MeadowCamera>::default()))
            .init_resource::<MeadowTiming>();
        let timing = app.world().resource::<MeadowTiming>().clone();
        let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
            return;
        };
        render_app
            .insert_resource(timing)
            .init_resource::<DrawPipelines>()
            .add_systems(RenderStartup, init_meadow)
            .add_systems(
                Render,
                (
                    read_timing.in_set(RenderSystems::Prepare),
                    write_params.in_set(RenderSystems::Prepare),
                    queue_draw_pipelines.in_set(RenderSystems::Queue),
                    prepare_bind_groups.in_set(RenderSystems::PrepareBindGroups),
                    map_timing.in_set(RenderSystems::Cleanup),
                ),
            )
            .add_systems(Core3d, draw_meadow.before(main_opaque_pass_3d).in_set(Core3dSystems::MainPass));
    }
}

/// cell size, near edge, far edge, fade width (m) for each grass level
const GRASS_LOD: [[f32; 4]; 4] = [[0.25, 0.0, 16.0, 4.0], [0.5, 16.0, 42.0, 6.0], [1.0, 42.0, 95.0, 10.0], [2.0, 95.0, 175.0, 20.0]];
/// blades per clump, segments, columns across a blade, blade width (m)
const GRASS_SHAPE: [[u32; 3]; 4] = [[8, 5, 3], [10, 3, 2], [10, 2, 2], [8, 1, 2]];
const GRASS_WIDTH: [f32; 4] = [0.05, 0.075, 0.14, 0.3];
/// clumps each grass level can hold
const GRASS_CAP: [u32; 4] = [16384, 16384, 16384, 16384];

const BUCKETS: usize = 4;
const INST_SIZE: u64 = 64;

#[derive(ShaderType, Clone)]
struct MeadowParams {
    wind: Vec4,
    sun_dir: Vec4,
    sun_col: Vec4,
    sky_col: Vec4,
    fog: Vec4,
    grass_lod: [Vec4; 4],
    grass_shape: [Vec4; 4],
    bucket: [UVec4; BUCKETS],
}

impl MeadowParams {
    fn new(look: &Look, bucket: [UVec4; BUCKETS]) -> Self {
        let lin = |c: Color| Vec3::from_array(c.to_linear().to_f32_array_no_alpha());
        MeadowParams {
            wind: Vec4::new(0.8, 0.6, 0.32, 0.9),
            sun_dir: look.to_sun.extend(0.0),
            // radiance of a white surface square to the sun, as Bevy works it out
            sun_col: lin(look.sun_colour).extend(look.sun_lux / std::f32::consts::PI),
            sky_col: lin(look.sky_light).extend(look.sky_brightness),
            fog: lin(look.fog).extend(look.fog_density),
            grass_lod: GRASS_LOD.map(Vec4::from),
            grass_shape: std::array::from_fn(|l| {
                let [b, s, c] = GRASS_SHAPE[l];
                Vec4::new(b as f32, s as f32, c as f32, GRASS_WIDTH[l])
            }),
            bucket,
        }
    }
}

/// Everything the meadow keeps on the GPU, made once.
#[derive(Resource)]
struct MeadowGpu {
    params: UniformBuffer<MeadowParams>,
    bucket: [UVec4; BUCKETS],
    grass: Buffer,
    args: Buffer,
    indices: Buffer,
    cull_layout: BindGroupLayoutDescriptor,
    draw_layout: BindGroupLayoutDescriptor,
    reset: CachedComputePipelineId,
    cull_grass: CachedComputePipelineId,
    finalize: CachedComputePipelineId,
    /// workgroups across each grid side
    groups: u32,
    timer: Option<GpuTimer>,
}

#[derive(Resource)]
struct MeadowBindGroups {
    cull: BindGroup,
    draw: BindGroup,
}

/// Draw pipelines, made as cameras need them: (samples, target format) -> grass.
#[derive(Resource, Default)]
struct DrawPipelines(HashMap<(u32, TextureFormat), CachedRenderPipelineId>);

/// Timestamps around the meadow's passes, read back a few frames later.
struct GpuTimer {
    queries: wgpu::QuerySet,
    resolve: Buffer,
    readback: Buffer,
    /// 0 free, 1 written this frame, 2 waiting for the map, 3 mapped
    state: Arc<AtomicU32>,
    period_ns: f32,
}

fn grass_blade_indices(segments: u32, cols: u32) -> Vec<u32> {
    let mut idx = vec![];
    let tip = segments * cols;
    for row in 0..segments {
        for c in 0..cols - 1 {
            let a = row * cols + c;
            if row + 1 < segments {
                let b = a + cols;
                idx.extend([a, a + 1, b + 1, a, b + 1, b]);
            } else {
                idx.extend([a, a + 1, tip]);
            }
        }
    }
    idx
}

fn init_meadow(mut commands: Commands, device: Res<RenderDevice>, queue: Res<RenderQueue>, look: Option<Res<Look>>, pipeline_cache: Res<PipelineCache>) {
    // ---- buckets: where each one's instances live, and its draw arguments
    let mut bucket = [UVec4::ZERO; BUCKETS];
    let mut first = 0;
    for (l, cap) in GRASS_CAP.iter().enumerate() {
        bucket[l] = UVec4::new(first, *cap, 0, 0);
        first += cap;
    }
    let grass_total = first;

    // ---- indices: one clump's worth of blades per grass level
    let mut indices: Vec<u32> = vec![];
    let mut args = vec![[0u32; 5]; BUCKETS];
    for (l, [blades, segments, cols]) in GRASS_SHAPE.iter().enumerate() {
        let blade = grass_blade_indices(*segments, *cols);
        let per_blade = segments * cols + 1;
        let start = indices.len() as u32;
        for b in 0..*blades {
            indices.extend(blade.iter().map(|i| i + b * per_blade));
        }
        args[l] = [indices.len() as u32 - start, 0, start, 0, bucket[l].x];
    }

    let look = look.map(|l| l.clone()).unwrap_or_default();
    let mut params = UniformBuffer::from(MeadowParams::new(&look, bucket));
    params.write_buffer(&device, &queue);

    let grass = device.create_buffer(&BufferDescriptor {
        label: Some("meadow grass"),
        size: grass_total as u64 * INST_SIZE,
        usage: BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let args = device.create_buffer_with_data(&BufferInitDescriptor {
        label: Some("meadow draws"),
        contents: bytemuck::cast_slice(&args),
        usage: BufferUsages::STORAGE | BufferUsages::INDIRECT,
    });
    let indices =
        device.create_buffer_with_data(&BufferInitDescriptor { label: Some("meadow indices"), contents: bytemuck::cast_slice(&indices), usage: BufferUsages::INDEX });

    let cull_layout = BindGroupLayoutDescriptor::new(
        "meadow cull",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::COMPUTE,
            (
                uniform_buffer::<ViewUniform>(true),
                uniform_buffer::<MeadowParams>(false),
                storage_buffer_sized(false, None),
                storage_buffer_sized(false, None),
                texture_2d(TextureSampleType::Float { filterable: true }),
            ),
        ),
    );
    let draw_layout = BindGroupLayoutDescriptor::new(
        "meadow draw",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::VERTEX | ShaderStages::FRAGMENT,
            (
                uniform_buffer::<ViewUniform>(true),
                uniform_buffer::<GlobalsUniform>(false),
                uniform_buffer::<MeadowParams>(false),
                storage_buffer_read_only_sized(false, None),
            ),
        ),
    );

    let compute = |entry: &'static str| {
        pipeline_cache.queue_compute_pipeline(ComputePipelineDescriptor {
            label: Some(format!("meadow {entry}").into()),
            layout: vec![cull_layout.clone()],
            shader: CULL_SHADER,
            entry_point: Some(entry.into()),
            ..default()
        })
    };
    let groups = GRASS_LOD.iter().map(|e| ((2.0 * e[2] / e[0]).ceil() as u32 + 1).div_ceil(8)).max().unwrap();

    let timer = device.features().contains(WgpuFeatures::TIMESTAMP_QUERY).then(|| GpuTimer {
        queries: device.wgpu_device().create_query_set(&wgpu::QuerySetDescriptor { label: Some("meadow timer"), ty: wgpu::QueryType::Timestamp, count: 4 }),
        resolve: device.create_buffer(&BufferDescriptor {
            label: Some("meadow timer resolve"),
            size: 32,
            usage: BufferUsages::QUERY_RESOLVE | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        }),
        readback: device.create_buffer(&BufferDescriptor {
            label: Some("meadow timer readback"),
            size: 32,
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }),
        state: Arc::new(AtomicU32::new(0)),
        period_ns: queue.get_timestamp_period(),
    });

    commands.insert_resource(MeadowGpu {
        reset: compute("reset"),
        cull_grass: compute("cull_grass"),
        finalize: compute("finalize"),
        groups,
        params,
        bucket,
        grass,
        args,
        indices,
        cull_layout,
        draw_layout,
        timer,
    });
}

/// Keep the meadow's light in step with the scene's.
fn write_params(gpu: Option<ResMut<MeadowGpu>>, look: Option<Res<Look>>, device: Res<RenderDevice>, queue: Res<RenderQueue>) {
    let (Some(mut gpu), Some(look)) = (gpu, look) else { return };
    if !look.is_changed() {
        return;
    }
    let bucket = gpu.bucket;
    gpu.params.set(MeadowParams::new(&look, bucket));
    gpu.params.write_buffer(&device, &queue);
}

fn queue_draw_pipelines(
    gpu: Option<Res<MeadowGpu>>,
    views: Query<(&ExtractedView, &Msaa), With<MeadowCamera>>,
    pipeline_cache: Res<PipelineCache>,
    mut pipelines: ResMut<DrawPipelines>,
) {
    let Some(gpu) = gpu else { return };
    for (view, msaa) in &views {
        let key = (msaa.samples(), view.target_format);
        pipelines.0.entry(key).or_insert_with(|| {
            pipeline_cache.queue_render_pipeline(RenderPipelineDescriptor {
                label: Some("meadow grass".into()),
                layout: vec![gpu.draw_layout.clone()],
                vertex: VertexState { shader: DRAW_SHADER, entry_point: Some("grass_vertex".into()), buffers: vec![], ..default() },
                fragment: Some(FragmentState {
                    shader: DRAW_SHADER,
                    entry_point: Some("fragment".into()),
                    targets: vec![Some(ColorTargetState { format: view.target_format, blend: None, write_mask: ColorWrites::ALL })],
                    ..default()
                }),
                primitive: PrimitiveState { cull_mode: None, ..default() },
                depth_stencil: Some(DepthStencilState {
                    format: bevy::core_pipeline::core_3d::CORE_3D_DEPTH_FORMAT,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(CompareFunction::GreaterEqual),
                    stencil: default(),
                    bias: default(),
                }),
                multisample: MultisampleState { count: msaa.samples(), ..default() },
                ..default()
            })
        });
    }
}

fn prepare_bind_groups(
    mut commands: Commands,
    gpu: Option<Res<MeadowGpu>>,
    view_uniforms: Res<ViewUniforms>,
    globals: Res<GlobalsBuffer>,
    device: Res<RenderDevice>,
    pipeline_cache: Res<PipelineCache>,
    field: Option<Res<crate::crops::FieldMap>>,
    images: Res<RenderAssets<GpuImage>>,
) {
    let Some(gpu) = gpu else { return };
    let (Some(view), Some(globals), Some(params)) = (view_uniforms.uniforms.binding(), globals.buffer.binding(), gpu.params.binding()) else {
        return;
    };
    let Some(field) = field.and_then(|f| images.get(&f.image)) else { return };
    let cull = device.create_bind_group(
        "meadow cull",
        &pipeline_cache.get_bind_group_layout(&gpu.cull_layout),
        &BindGroupEntries::sequential((view.clone(), params.clone(), gpu.grass.as_entire_binding(), gpu.args.as_entire_binding(), &field.texture_view)),
    );
    let draw = device.create_bind_group(
        "meadow draw",
        &pipeline_cache.get_bind_group_layout(&gpu.draw_layout),
        &BindGroupEntries::sequential((view, globals, params, gpu.grass.as_entire_binding())),
    );
    commands.insert_resource(MeadowBindGroups { cull, draw });
}

#[allow(clippy::too_many_arguments)]
fn draw_meadow(
    view: ViewQuery<
        (&ExtractedCamera, &ExtractedView, &ViewTarget, &ViewDepthStencilTexture, &ViewUniformOffset, &Msaa, Option<&MainPassResolutionOverride>),
        With<MeadowCamera>,
    >,
    gpu: Option<Res<MeadowGpu>>,
    groups: Option<Res<MeadowBindGroups>>,
    pipelines: Res<DrawPipelines>,
    pipeline_cache: Res<PipelineCache>,
    mut ctx: RenderContext,
) {
    let (Some(gpu), Some(groups)) = (gpu, groups) else { return };
    let (camera, extracted, target, depth, view_offset, msaa, resolution) = view.into_inner();
    let Some(grass_id) = pipelines.0.get(&(msaa.samples(), extracted.target_format)) else { return };
    let (Some(reset), Some(cull_grass), Some(finalize), Some(grass_pipe)) = (
        pipeline_cache.get_compute_pipeline(gpu.reset),
        pipeline_cache.get_compute_pipeline(gpu.cull_grass),
        pipeline_cache.get_compute_pipeline(gpu.finalize),
        pipeline_cache.get_render_pipeline(*grass_id),
    ) else {
        return;
    };

    // time this frame if the last reading has been collected
    let timer = gpu.timer.as_ref().filter(|t| t.state.load(Ordering::Acquire) == 0);

    {
        let mut pass = ctx.command_encoder().begin_compute_pass(&ComputePassDescriptor {
            label: Some("meadow cull"),
            timestamp_writes: timer.map(|t| wgpu::ComputePassTimestampWrites {
                query_set: &t.queries,
                beginning_of_pass_write_index: Some(0),
                end_of_pass_write_index: Some(1),
            }),
        });
        pass.set_bind_group(0, &groups.cull, &[view_offset.offset]);
        pass.set_pipeline(reset);
        pass.dispatch_workgroups(1, 1, 1);
        pass.set_pipeline(cull_grass);
        pass.dispatch_workgroups(gpu.groups, gpu.groups, GRASS_LOD.len() as u32);
        pass.set_pipeline(finalize);
        pass.dispatch_workgroups(1, 1, 1);
    }

    {
        let mut pass = ctx.begin_tracked_render_pass(RenderPassDescriptor {
            label: Some("meadow"),
            color_attachments: &[Some(target.get_color_attachment())],
            depth_stencil_attachment: Some(depth.get_attachment(StoreOp::Store)),
            timestamp_writes: timer.map(|t| wgpu::RenderPassTimestampWrites {
                query_set: &t.queries,
                beginning_of_pass_write_index: Some(2),
                end_of_pass_write_index: Some(3),
            }),
            occlusion_query_set: None,
            multiview_mask: None,
        });
        if let Some(viewport) = Viewport::from_viewport_and_override(camera.viewport.as_ref(), resolution) {
            pass.set_camera_viewport(&viewport);
        }
        pass.set_bind_group(0, &groups.draw, &[view_offset.offset]);
        pass.set_index_buffer(gpu.indices.slice(..), IndexFormat::Uint32);
        pass.set_render_pipeline(grass_pipe);
        for b in 0..BUCKETS {
            pass.draw_indexed_indirect(&gpu.args, b as u64 * 20);
        }
    }

    if let Some(t) = timer {
        let encoder = ctx.command_encoder();
        encoder.resolve_query_set(&t.queries, 0..4, &t.resolve, 0);
        encoder.copy_buffer_to_buffer(&t.resolve, 0, &t.readback, 0, 32);
        t.state.store(1, Ordering::Release);
    }
}

/// After the frame is submitted: ask for the timestamps it wrote.
fn map_timing(gpu: Option<Res<MeadowGpu>>) {
    let Some(t) = gpu.as_ref().and_then(|g| g.timer.as_ref()) else { return };
    if t.state.load(Ordering::Acquire) == 1 {
        t.state.store(2, Ordering::Release);
        let state = t.state.clone();
        t.readback.slice(..).map_async(MapMode::Read, move |r| state.store(if r.is_ok() { 3 } else { 0 }, Ordering::Release));
    }
}

/// Collect the timestamps once they've arrived.
fn read_timing(gpu: Option<Res<MeadowGpu>>, device: Res<RenderDevice>, timing: Res<MeadowTiming>) {
    let Some(t) = gpu.as_ref().and_then(|g| g.timer.as_ref()) else { return };
    if t.state.load(Ordering::Acquire) == 2 {
        let _ = device.poll(PollType::Poll);
    }
    if t.state.load(Ordering::Acquire) == 3 {
        if let Ok(data) = t.readback.slice(..).get_mapped_range() {
            let ts: &[u64] = bytemuck::cast_slice(&data);
            let span = |a: u64, b: u64| b.saturating_sub(a) as f32 * t.period_ns / 1e6;
            let ms = span(ts[0], ts[1]) + span(ts[2], ts[3]);
            if ms > 0.0 && ms < 1000.0 {
                timing.0.lock().unwrap().push(ms);
            }
        }
        t.readback.unmap();
        t.state.store(0, Ordering::Release);
    }
}
