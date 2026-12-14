//! The meadow: grass and wild flowers, culled and drawn entirely on the GPU.
//!
//! Each frame, for the main camera:
//! 1. a compute pass (`meadow_cull.wesl`) walks cell grids around the camera,
//!    one per level of detail, keeps the cells that are in view and growing,
//!    and writes them as instances into buckets: one per grass level and one
//!    per flower species and detail. Each bucket's count goes straight into its
//!    indirect draw arguments;
//! 2. a render pass (`meadow_draw.wesl`) issues one indirect draw per bucket.
//!    Grass has no vertex data: blades are built from `vertex_index`. Flowers
//!    use small template meshes (`flora.rs`).
//!
//! The pass runs just before Bevy's opaque pass, into the same colour and depth
//! targets, so the sky pass that follows hazes the meadow with distance like
//! everything else.

use std::sync::{
    Arc, Mutex,
    atomic::{AtomicU32, Ordering},
};

use bevy::{
    asset::{RenderAssetUsages, embedded_asset},
    camera::{MainPassResolutionOverride, Viewport},
    core_pipeline::{Core3dSystems, core_3d::main_opaque_pass_3d, schedule::Core3d},
    image::{ImageAddressMode, ImageFilterMode, ImageSampler, ImageSamplerDescriptor},
    mesh::VertexBufferLayout,
    platform::collections::HashMap,
    prelude::*,
    render::{
        Render, RenderApp, RenderStartup, RenderSystems,
        camera::ExtractedCamera,
        extract_component::{ExtractComponent, ExtractComponentPlugin},
        extract_resource::{ExtractResource, ExtractResourcePlugin},
        globals::{GlobalsBuffer, GlobalsUniform},
        render_asset::RenderAssets,
        render_resource::{
            binding_types::{sampler, storage_buffer_read_only_sized, storage_buffer_sized, texture_2d, uniform_buffer},
            *,
        },
        renderer::{RenderContext, RenderDevice, RenderQueue, ViewQuery},
        texture::GpuImage,
        view::{ExtractedView, Msaa, ViewDepthStencilTexture, ViewTarget, ViewUniform, ViewUniformOffset, ViewUniforms},
    },
};
use village::street::{FIELD_ORIGIN, FIELD_SIZE, FieldMaps, Layout, TO_SUN, field_maps};

use crate::flora::{self, DETAILS, SPECIES, TVert};

const FIELD_RES: usize = 448;

/// The camera the meadow is drawn for.
#[derive(Component, Clone, ExtractComponent)]
#[extract_app(RenderApp)]
pub struct MeadowCamera;

/// The baked maps the meadow grows from.
#[derive(Resource, Clone, ExtractResource)]
#[extract_app(RenderApp)]
pub struct MeadowMaps {
    field: Handle<Image>,
    bloom: Handle<Image>,
}

/// GPU time the meadow took (compute and draw), in ms, as samples arrive.
#[derive(Resource, Clone, Default)]
pub struct MeadowTiming(pub Arc<Mutex<Vec<f32>>>);

pub struct MeadowPlugin;

impl Plugin for MeadowPlugin {
    fn build(&self, app: &mut App) {
        embedded_asset!(app, "meadow_cull.wesl");
        embedded_asset!(app, "meadow_draw.wesl");
        app.add_plugins((ExtractResourcePlugin::<MeadowMaps>::default(), ExtractComponentPlugin::<MeadowCamera>::default()))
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
                    queue_draw_pipelines.in_set(RenderSystems::Queue),
                    prepare_bind_groups.in_set(RenderSystems::PrepareBindGroups),
                    map_timing.in_set(RenderSystems::Cleanup),
                ),
            )
            .add_systems(Core3d, draw_meadow.before(main_opaque_pass_3d).in_set(Core3dSystems::MainPass));
    }
}

// ---------------------------------------------------------------------------
// Main world: bake the maps
// ---------------------------------------------------------------------------

fn map_image(texels: &[[f32; 4]], res: usize) -> Image {
    let data: Vec<u8> = texels.iter().flat_map(|t| t.iter().flat_map(|v| half::f16::from_f32(*v).to_le_bytes())).collect();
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

/// Bake the field maps and hand them to the renderer.
pub fn grow_meadow(commands: &mut Commands, images: &mut Assets<Image>, layout: &Layout) {
    let maps: FieldMaps = field_maps(layout, FIELD_RES);
    commands.insert_resource(MeadowMaps {
        field: images.add(map_image(&maps.field, maps.res)),
        bloom: images.add(map_image(&maps.bloom, maps.res)),
    });
}

// ---------------------------------------------------------------------------
// Render world
// ---------------------------------------------------------------------------

/// cell size, near edge, far edge, fade width (m) for each grass level
const GRASS_LOD: [[f32; 4]; 4] = [[0.25, 0.0, 16.0, 4.0], [0.5, 16.0, 42.0, 6.0], [1.0, 42.0, 95.0, 10.0], [2.0, 95.0, 175.0, 20.0]];
/// blades per clump, segments, columns across a blade, blade width (m)
const GRASS_SHAPE: [[u32; 3]; 4] = [[8, 5, 3], [10, 3, 2], [10, 2, 2], [8, 1, 2]];
const GRASS_WIDTH: [f32; 4] = [0.05, 0.075, 0.14, 0.3];
/// clumps each grass level can hold
const GRASS_CAP: [u32; 4] = [16384, 16384, 16384, 16384];
/// cell size, near edge, far edge, fade width (m) for near and far flowers
const FLOWER_GRID: [[f32; 4]; 2] = [[0.35, 0.0, 50.0, 6.0], [1.0, 50.0, 170.0, 20.0]];
/// detail switch distance, switch band, near density, far density
const FLOWER_MISC: [f32; 4] = [14.0, 4.0, 2.2, 1.6];
/// flowers each species can hold at each detail
const FLOWER_CAP: [u32; DETAILS] = [4096, 16384, 16384];

const GRASS_BUCKETS: usize = 4;
const BUCKETS: usize = GRASS_BUCKETS + SPECIES * DETAILS;
const INST_SIZE: u64 = 64;

#[derive(ShaderType, Clone)]
struct MeadowParams {
    field_origin: Vec2,
    field_size: f32,
    pad0: f32,
    wind: Vec4,
    sun_dir: Vec4,
    sun_col: Vec4,
    sky_col: Vec4,
    grass_lod: [Vec4; 4],
    grass_shape: [Vec4; 4],
    flower_grid: [Vec4; 2],
    flower_misc: Vec4,
    bucket: [UVec4; BUCKETS],
}

/// Everything the meadow keeps on the GPU, made once.
#[derive(Resource)]
struct MeadowGpu {
    params: UniformBuffer<MeadowParams>,
    grass: Buffer,
    flowers: Buffer,
    args: Buffer,
    templates: Buffer,
    indices: Buffer,
    sampler: Sampler,
    cull_layout: BindGroupLayoutDescriptor,
    draw_layout: BindGroupLayoutDescriptor,
    shader_draw: Handle<Shader>,
    reset: CachedComputePipelineId,
    cull_grass: CachedComputePipelineId,
    cull_flowers: CachedComputePipelineId,
    finalize: CachedComputePipelineId,
    /// workgroups across each grid side, for grass and for flowers
    groups: (u32, u32),
    timer: Option<GpuTimer>,
}

#[derive(Resource)]
struct MeadowBindGroups {
    cull: BindGroup,
    draw: BindGroup,
}

/// Draw pipelines, made as cameras need them: (samples, target format) -> (grass, flowers).
#[derive(Resource, Default)]
struct DrawPipelines(HashMap<(u32, TextureFormat), (CachedRenderPipelineId, CachedRenderPipelineId)>);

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

fn init_meadow(mut commands: Commands, device: Res<RenderDevice>, queue: Res<RenderQueue>, assets: Res<AssetServer>, pipeline_cache: Res<PipelineCache>) {
    // ---- buckets: where each one's instances live, and its draw arguments
    let mut bucket = [UVec4::ZERO; BUCKETS];
    let mut first = 0;
    for (l, cap) in GRASS_CAP.iter().enumerate() {
        bucket[l] = UVec4::new(first, *cap, 0, 0);
        first += cap;
    }
    let grass_total = first;
    first = 0;
    for s in 0..SPECIES {
        for (d, cap) in FLOWER_CAP.iter().enumerate() {
            bucket[GRASS_BUCKETS + s * DETAILS + d] = UVec4::new(first, *cap, 0, 0);
            first += cap;
        }
    }
    let flower_total = first;

    // ---- indices: one clump's worth of blades per grass level, then every flower template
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
    let mut verts: Vec<TVert> = vec![];
    for (t, tpl) in flora::templates().into_iter().enumerate() {
        let start = indices.len() as u32;
        let base = verts.len() as u32;
        indices.extend(&tpl.idx);
        verts.extend(&tpl.verts);
        let b = GRASS_BUCKETS + t;
        args[b] = [tpl.idx.len() as u32, 0, start, base, bucket[b].x];
    }
    info!("meadow: {} flower template vertices, {} indices", verts.len(), indices.len());

    let params = MeadowParams {
        field_origin: Vec2::from(FIELD_ORIGIN),
        field_size: FIELD_SIZE,
        pad0: 0.0,
        wind: Vec4::new(0.8, 0.6, 0.32, 0.9),
        sun_dir: Vec3::new(TO_SUN[0], TO_SUN[2], -TO_SUN[1]).normalize().extend(0.0),
        // the low sun's gold, and the lavender of the shade (Monet's colours)
        sun_col: Vec4::new(1.0, 0.76, 0.48, 1.5),
        sky_col: Vec4::new(0.74, 0.62, 0.84, 0.62),
        grass_lod: GRASS_LOD.map(Vec4::from),
        grass_shape: std::array::from_fn(|l| {
            let [b, s, c] = GRASS_SHAPE[l];
            Vec4::new(b as f32, s as f32, c as f32, GRASS_WIDTH[l])
        }),
        flower_grid: FLOWER_GRID.map(Vec4::from),
        flower_misc: Vec4::from(FLOWER_MISC),
        bucket,
    };
    let mut params = UniformBuffer::from(params);
    params.write_buffer(&device, &queue);

    let storage = |label: &str, count: u32| {
        device.create_buffer(&BufferDescriptor { label: Some(label), size: count as u64 * INST_SIZE, usage: BufferUsages::STORAGE, mapped_at_creation: false })
    };
    let grass = storage("meadow grass", grass_total);
    let flowers = storage("meadow flowers", flower_total);
    let args = device.create_buffer_with_data(&BufferInitDescriptor {
        label: Some("meadow draws"),
        contents: bytemuck::cast_slice(&args),
        usage: BufferUsages::STORAGE | BufferUsages::INDIRECT,
    });
    let templates =
        device.create_buffer_with_data(&BufferInitDescriptor { label: Some("flower templates"), contents: bytemuck::cast_slice(&verts), usage: BufferUsages::VERTEX });
    let indices =
        device.create_buffer_with_data(&BufferInitDescriptor { label: Some("meadow indices"), contents: bytemuck::cast_slice(&indices), usage: BufferUsages::INDEX });
    let map_sampler = device.create_sampler(&SamplerDescriptor {
        label: Some("meadow maps"),
        mag_filter: FilterMode::Linear,
        min_filter: FilterMode::Linear,
        ..default()
    });

    let cull_layout = BindGroupLayoutDescriptor::new(
        "meadow cull",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::COMPUTE,
            (
                uniform_buffer::<ViewUniform>(true),
                uniform_buffer::<MeadowParams>(false),
                texture_2d(TextureSampleType::Float { filterable: true }),
                texture_2d(TextureSampleType::Float { filterable: true }),
                sampler(SamplerBindingType::Filtering),
                storage_buffer_sized(false, None),
                storage_buffer_sized(false, None),
                storage_buffer_sized(false, None),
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
                storage_buffer_read_only_sized(false, None),
                texture_2d(TextureSampleType::Float { filterable: true }),
                sampler(SamplerBindingType::Filtering),
            ),
        ),
    );

    let shader_cull: Handle<Shader> = assets.load("embedded://village_game/meadow_cull.wesl");
    let compute = |entry: &'static str| {
        pipeline_cache.queue_compute_pipeline(ComputePipelineDescriptor {
            label: Some(format!("meadow {entry}").into()),
            layout: vec![cull_layout.clone()],
            shader: shader_cull.clone(),
            entry_point: Some(entry.into()),
            ..default()
        })
    };
    let groups = |grids: &[[f32; 4]]| grids.iter().map(|e| ((2.0 * e[2] / e[0]).ceil() as u32 + 1).div_ceil(8)).max().unwrap();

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
    if timer.is_none() {
        info!("meadow: GPU timestamps not available, no GPU timing");
    }

    commands.insert_resource(MeadowGpu {
        reset: compute("reset"),
        cull_grass: compute("cull_grass"),
        cull_flowers: compute("cull_flowers"),
        finalize: compute("finalize"),
        groups: (groups(&GRASS_LOD), groups(&FLOWER_GRID)),
        params,
        grass,
        flowers,
        args,
        templates,
        indices,
        sampler: map_sampler,
        cull_layout,
        draw_layout,
        shader_draw: assets.load("embedded://village_game/meadow_draw.wesl"),
        timer,
    });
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
            let format = view.target_format;
            let make = |label: &'static str, entry: &'static str, buffers: Vec<VertexBufferLayout>| {
                pipeline_cache.queue_render_pipeline(RenderPipelineDescriptor {
                    label: Some(label.into()),
                    layout: vec![gpu.draw_layout.clone()],
                    vertex: VertexState { shader: gpu.shader_draw.clone(), entry_point: Some(entry.into()), buffers, ..default() },
                    fragment: Some(FragmentState {
                        shader: gpu.shader_draw.clone(),
                        entry_point: Some("fragment".into()),
                        targets: vec![Some(ColorTargetState { format, blend: None, write_mask: ColorWrites::ALL })],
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
            };
            let template = VertexBufferLayout {
                array_stride: size_of::<TVert>() as u64,
                step_mode: VertexStepMode::Vertex,
                attributes: (0..3).map(|i| VertexAttribute { format: VertexFormat::Float32x4, offset: i * 16, shader_location: i as u32 }).collect(),
            };
            (make("meadow grass", "grass_vertex", vec![]), make("meadow flowers", "flower_vertex", vec![template]))
        });
    }
}

#[allow(clippy::too_many_arguments)]
fn prepare_bind_groups(
    mut commands: Commands,
    gpu: Option<Res<MeadowGpu>>,
    maps: Option<Res<MeadowMaps>>,
    images: Res<RenderAssets<GpuImage>>,
    view_uniforms: Res<ViewUniforms>,
    globals: Res<GlobalsBuffer>,
    device: Res<RenderDevice>,
    pipeline_cache: Res<PipelineCache>,
) {
    let (Some(gpu), Some(maps)) = (gpu, maps) else { return };
    let (Some(field), Some(bloom)) = (images.get(&maps.field), images.get(&maps.bloom)) else { return };
    let (Some(view), Some(globals), Some(params)) = (view_uniforms.uniforms.binding(), globals.buffer.binding(), gpu.params.binding()) else {
        return;
    };
    let cull = device.create_bind_group(
        "meadow cull",
        &pipeline_cache.get_bind_group_layout(&gpu.cull_layout),
        &BindGroupEntries::sequential((
            view.clone(),
            params.clone(),
            &field.texture_view,
            &bloom.texture_view,
            &gpu.sampler,
            gpu.grass.as_entire_binding(),
            gpu.flowers.as_entire_binding(),
            gpu.args.as_entire_binding(),
        )),
    );
    let draw = device.create_bind_group(
        "meadow draw",
        &pipeline_cache.get_bind_group_layout(&gpu.draw_layout),
        &BindGroupEntries::sequential((
            view,
            globals,
            params,
            gpu.grass.as_entire_binding(),
            gpu.flowers.as_entire_binding(),
            &bloom.texture_view,
            &gpu.sampler,
        )),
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
    let Some((grass_id, flower_id)) = pipelines.0.get(&(msaa.samples(), extracted.target_format)) else { return };
    let (Some(reset), Some(cull_grass), Some(cull_flowers), Some(finalize), Some(grass_pipe), Some(flower_pipe)) = (
        pipeline_cache.get_compute_pipeline(gpu.reset),
        pipeline_cache.get_compute_pipeline(gpu.cull_grass),
        pipeline_cache.get_compute_pipeline(gpu.cull_flowers),
        pipeline_cache.get_compute_pipeline(gpu.finalize),
        pipeline_cache.get_render_pipeline(*grass_id),
        pipeline_cache.get_render_pipeline(*flower_id),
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
        let buckets = (BUCKETS as u32).div_ceil(32);
        pass.set_pipeline(reset);
        pass.dispatch_workgroups(buckets, 1, 1);
        pass.set_pipeline(cull_grass);
        pass.dispatch_workgroups(gpu.groups.0, gpu.groups.0, GRASS_LOD.len() as u32);
        pass.set_pipeline(cull_flowers);
        pass.dispatch_workgroups(gpu.groups.1, gpu.groups.1, FLOWER_GRID.len() as u32);
        pass.set_pipeline(finalize);
        pass.dispatch_workgroups(buckets, 1, 1);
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
        for b in 0..GRASS_BUCKETS {
            pass.draw_indexed_indirect(&gpu.args, b as u64 * 20);
        }
        pass.set_render_pipeline(flower_pipe);
        pass.set_vertex_buffer(0, gpu.templates.slice(..));
        for b in GRASS_BUCKETS..BUCKETS {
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
