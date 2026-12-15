// The meadow's culling pass. Runs every frame before the meadow is drawn.
//
// The ground around the camera is divided into cell grids, one per level of
// detail, each grid coarser than the last and reaching further. Every cell
// that is close enough, inside the view and has grass growing on it becomes
// one instance: a clump of blades. Instances go into one bucket per level,
// and each bucket's count lands straight in the indirect draw arguments, so
// the CPU never sees any of it. The land itself comes from world.wgsl, which
// is appended to this file.

import bevy_render::view::View;

struct Params {
    wind: vec4<f32>,
    sun_dir: vec4<f32>,
    sun_col: vec4<f32>,
    sky_col: vec4<f32>,
    fog: vec4<f32>,
    // cell size, near edge, far edge, fade width
    grass_lod: array<vec4<f32>, 4>,
    // blades per clump, segments, columns across, blade width
    grass_shape: array<vec4<f32>, 4>,
    // first instance, capacity
    bucket: array<vec4<u32>, 4>,
}

struct Inst {
    a: vec4<f32>,
    b: vec4<f32>,
    c: vec4<f32>,
    d: vec4<f32>,
}

@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var<uniform> params: Params;
@group(0) @binding(2) var<storage, read_write> grass: array<Inst>;
// DrawIndexedIndirectArgs, five words per bucket; word 1 is the instance count
@group(0) @binding(3) var<storage, read_write> args: array<atomic<u32>>;
// the field map: no grass on dug ground, short grass under the table (see crops.rs)
@group(0) @binding(4) var field: texture_2d<f32>;

fn field_at(p: vec2<f32>) -> vec2<f32> {
    let c = vec2<i32>(floor(p)) - FIELD_ORIGIN;
    if any(c < vec2<i32>(0)) || any(c >= vec2<i32>(FIELD)) {
        return vec2<f32>(0.0);
    }
    return textureLoad(field, c, 0).rg;
}

const BUCKETS: u32 = 4u;

// a random number for a cell, the same every frame
fn rnd(c: vec2<i32>, salt: u32) -> f32 {
    return hash2(c, salt * 7u + 1000u);
}

// how strongly a level is drawn at distance d: fades in at its near edge and
// out at its far edge, overlapping the neighbouring levels
fn band(d: f32, e: vec4<f32>) -> f32 {
    let fade_in = select(1.0, smoothstep(e.y - e.w, e.y, d), e.y > 0.0);
    return fade_in * (1.0 - smoothstep(e.z - e.w, e.z, d));
}

fn visible(centre: vec3<f32>, radius: f32) -> bool {
    // the four sides and the near plane; the far plane is at infinity
    for (var i = 0; i < 5; i += 1) {
        if dot(view.frustum[i], vec4<f32>(centre, 1.0)) + radius <= 0.0 {
            return false;
        }
    }
    return true;
}

struct Cell {
    id: vec2<i32>,
    p: vec2<f32>,
    d: f32,
    ok: bool,
}

// the cell this thread looks after, in a grid of the given size centred on the camera
fn cell_for(id: vec2<u32>, e: vec4<f32>, salt: u32) -> Cell {
    var c: Cell;
    let n = u32(ceil(2.0 * e.z / e.x)) + 1u;
    c.ok = id.x < n && id.y < n;
    let cam = view.world_position.xz;
    c.id = vec2<i32>(floor(cam / e.x)) - vec2<i32>(i32(n / 2u)) + vec2<i32>(id);
    let jitter = vec2<f32>(rnd(c.id, salt), rnd(c.id, salt + 1u));
    c.p = (vec2<f32>(c.id) + 0.1 + 0.8 * jitter) * e.x;
    c.d = distance(c.p, cam);
    // thin each level out where it fades, so levels cross over smoothly
    c.ok = c.ok && rnd(c.id, salt + 2u) < band(c.d, e);
    return c;
}

@compute @workgroup_size(32)
fn reset(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x < BUCKETS {
        atomicStore(&args[id.x * 5u + 1u], 0u);
    }
}

@compute @workgroup_size(32)
fn finalize(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x < BUCKETS {
        let n = atomicLoad(&args[id.x * 5u + 1u]);
        atomicStore(&args[id.x * 5u + 1u], min(n, params.bucket[id.x].y));
    }
}

@compute @workgroup_size(8, 8, 1)
fn cull_grass(@builtin(global_invocation_id) id: vec3<u32>) {
    let lod = id.z;
    if lod >= BUCKETS {
        return;
    }
    let e = params.grass_lod[lod];
    let salt = 17u + lod * 7919u;
    let c = cell_for(id.xy, e, salt);
    if !c.ok {
        return;
    }
    let h = height(c.p);
    if !visible(vec3<f32>(c.p.x, h + 0.5, c.p.y), e.x * 0.9 + 0.9) {
        return;
    }
    // the slope, so blades spread round the clump still stand on the ground
    let s = 0.5;
    let slope = vec2<f32>(height(c.p + vec2<f32>(s, 0.0)), height(c.p + vec2<f32>(0.0, s))) - h;
    let grad = slope / s;
    let f = deep(c.p);
    let fm = field_at(c.p);
    let density = grass_density(c.p, length(grad), f) * (1.0 - dig_mask(c.p, fm.x));
    if density < 0.03 {
        return;
    }
    let slot = atomicAdd(&args[lod * 5u + 1u], 1u);
    let b = params.bucket[lod];
    if slot >= b.y {
        return;
    }
    var inst: Inst;
    inst.a = vec4<f32>(c.p.x, h, c.p.y, rnd(c.id, salt + 3u));
    inst.b = vec4<f32>(meadow_colour(c.p, f), band(c.d, e));
    inst.c = vec4<f32>(density, rnd(c.id, salt + 4u), f32(lod), e.x * 0.75);
    inst.d = vec4<f32>(grad, tallness(c.p, f) * (1.0 - fm.y) * (1.0 - 0.7 * dig_mask(c.p, fm.x * 1.6)), 1.0);
    grass[b.x + slot] = inst;
}
