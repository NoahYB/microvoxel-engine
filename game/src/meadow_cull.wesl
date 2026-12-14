// The meadow's culling pass. Runs every frame before the meadow is drawn.
//
// The ground around the camera is divided into cell grids, one per level of
// detail, each grid coarser than the last and reaching further. Every cell
// that is close enough, inside the view and has something growing on it
// becomes one instance: a clump of grass, or a single flower. Instances go
// into buckets (one per grass level, one per flower species and detail), and
// each bucket's count lands straight in the indirect draw arguments, so the
// CPU never sees any of it.

import bevy_render::view::View;

struct Params {
    field_origin: vec2<f32>,
    field_size: f32,
    pad0: f32,
    wind: vec4<f32>,
    sun_dir: vec4<f32>,
    sun_col: vec4<f32>,
    sky_col: vec4<f32>,
    // cell size, near edge, far edge, fade width
    grass_lod: array<vec4<f32>, 4>,
    // blades per clump, segments, columns across, blade width
    grass_shape: array<vec4<f32>, 4>,
    // cell size, near edge, far edge, fade width
    flower_grid: array<vec4<f32>, 2>,
    // detail switch distance, switch band, near density, far density
    flower_misc: vec4<f32>,
    // first instance, capacity
    bucket: array<vec4<u32>, 25>,
}

struct Inst {
    a: vec4<f32>,
    b: vec4<f32>,
    c: vec4<f32>,
    d: vec4<f32>,
}

@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var<uniform> params: Params;
@group(0) @binding(2) var field_tex: texture_2d<f32>;
@group(0) @binding(3) var bloom_tex: texture_2d<f32>;
@group(0) @binding(4) var smp: sampler;
@group(0) @binding(5) var<storage, read_write> grass: array<Inst>;
@group(0) @binding(6) var<storage, read_write> flowers: array<Inst>;
// DrawIndexedIndirectArgs, five words per bucket; word 1 is the instance count
@group(0) @binding(7) var<storage, read_write> args: array<atomic<u32>>;

const BUCKETS: u32 = 25u;
const GRASS_LODS: u32 = 4u;
const DETAILS: u32 = 3u;
const TAU: f32 = 6.2831853;

fn pcg(v: u32) -> u32 {
    let s = v * 747796405u + 2891336453u;
    let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}

// a random number for a cell, the same every frame
fn rnd(c: vec2<i32>, salt: u32) -> f32 {
    let h = pcg(pcg(bitcast<u32>(c.x) ^ (salt * 0x9e3779b9u)) ^ bitcast<u32>(c.y));
    return f32(h >> 8u) / 16777216.0;
}

struct Ground {
    // height, density, tall, dry
    field: vec4<f32>,
    // flowers, hue, sunlight, -
    bloom: vec4<f32>,
    inside: bool,
}

fn ground_at(p: vec2<f32>) -> Ground {
    // world xz to generator xy (generator y runs along -z)
    let uv = (vec2<f32>(p.x, -p.y) - params.field_origin) / params.field_size;
    var g: Ground;
    g.inside = all(uv > vec2<f32>(0.0)) && all(uv < vec2<f32>(1.0));
    g.field = textureSampleLevel(field_tex, smp, uv, 0.0);
    g.bloom = textureSampleLevel(bloom_tex, smp, uv, 0.0);
    return g;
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
    if lod >= GRASS_LODS {
        return;
    }
    let e = params.grass_lod[lod];
    let salt = 17u + lod * 7919u;
    let c = cell_for(id.xy, e, salt);
    if !c.ok {
        return;
    }
    let g = ground_at(c.p);
    if !g.inside || g.field.y < 0.02 {
        return;
    }
    let tall = g.field.z;
    let top = 0.3 + 0.85 * tall;
    if !visible(vec3<f32>(c.p.x, g.field.x + top * 0.5, c.p.y), e.x * 0.9 + top * 0.6) {
        return;
    }
    let slot = atomicAdd(&args[lod * 5u + 1u], 1u);
    let b = params.bucket[lod];
    if slot >= b.y {
        return;
    }
    // the slope, so blades spread round the clump still stand on the ground
    let s = 0.5;
    let slope = vec2<f32>(ground_at(c.p + vec2<f32>(s, 0.0)).field.x, ground_at(c.p + vec2<f32>(0.0, s)).field.x) - g.field.x;
    var inst: Inst;
    inst.a = vec4<f32>(c.p.x, g.field.x, c.p.y, rnd(c.id, salt + 3u));
    inst.b = vec4<f32>(tall, g.field.w, g.bloom.z, band(c.d, e));
    inst.c = vec4<f32>(g.field.y, rnd(c.id, salt + 4u), f32(lod), e.x * 0.75);
    inst.d = vec4<f32>(slope / s, 0.0, 0.0);
    grass[b.x + slot] = inst;
}

fn srgb(c: vec3<f32>) -> vec3<f32> {
    return pow(c, vec3<f32>(2.2));
}

// Monet's meadow: scarlet poppies running into coral, rose and magenta, lilac
// and violet spikes, cornflower blue; daisies and buttercups sprinkled through.
fn petal_colour(i: u32) -> vec3<f32> {
    switch i {
        case 0u: { return srgb(vec3<f32>(0.93, 0.16, 0.11)); }  // poppy scarlet
        case 1u: { return srgb(vec3<f32>(0.98, 0.42, 0.22)); }  // poppy coral
        case 2u: { return srgb(vec3<f32>(0.98, 0.60, 0.72)); }  // cosmos rose
        case 3u: { return srgb(vec3<f32>(0.86, 0.30, 0.62)); }  // cosmos magenta
        case 4u: { return srgb(vec3<f32>(0.76, 0.64, 0.95)); }  // bellflower lilac
        case 5u: { return srgb(vec3<f32>(0.50, 0.36, 0.88)); }  // lupin violet
        case 6u: { return srgb(vec3<f32>(0.30, 0.48, 0.97)); }  // cornflower
        case 7u: { return srgb(vec3<f32>(0.99, 0.98, 0.93)); }  // daisy
        default: { return srgb(vec3<f32>(1.0, 0.83, 0.12)); }   // buttercup
    }
}

// which flower template draws each palette colour
fn species_of(i: u32) -> u32 {
    switch i {
        case 0u, 1u: { return 0u; }  // poppy
        case 2u, 3u: { return 1u; }  // cosmos
        case 4u: { return 2u; }      // bellflower
        case 5u: { return 3u; }      // lupin
        case 6u: { return 4u; }      // cornflower
        case 7u: { return 5u; }      // daisy
        default: { return 6u; }      // buttercup
    }
}

@compute @workgroup_size(8, 8, 1)
fn cull_flowers(@builtin(global_invocation_id) id: vec3<u32>) {
    let grid = id.z;
    if grid >= 2u {
        return;
    }
    let e = params.flower_grid[grid];
    let salt = 5003u + grid * 7919u;
    let c = cell_for(id.xy, e, salt);
    if !c.ok {
        return;
    }
    let g = ground_at(c.p);
    if !g.inside || g.field.y < 0.02 {
        return;
    }
    let density = select(params.flower_misc.z, params.flower_misc.w, grid == 1u);
    if rnd(c.id, salt + 3u) >= g.bloom.x * g.field.y * density {
        return;
    }
    let r2 = rnd(c.id, salt + 4u);
    let r3 = rnd(c.id, salt + 5u);
    // colour drifts across the field; white and yellow scattered through
    var colour = u32(clamp((g.bloom.y - 0.25) * 2.2 * 7.0 + (r2 - 0.5) * 2.2, 0.0, 6.99));
    if r3 > 0.86 {
        colour = 7u;
    } else if r3 > 0.76 {
        colour = 8u;
    }
    // Monet's evening meadow is rose, orange and green with only touches of
    // blue: keep the lupin and cornflower drifts sparse
    if (colour == 5u || colour == 6u) && rnd(c.id, salt + 7u) < 0.65 {
        return;
    }
    var detail = 2u;
    if grid == 0u {
        let d = c.d + (rnd(c.id, salt + 6u) - 0.5) * params.flower_misc.y;
        detail = select(1u, 0u, d < params.flower_misc.x);
    }
    let bucket = GRASS_LODS + species_of(colour) * DETAILS + detail;
    let scale = (0.85 + 1.0 * g.field.z) * (0.85 + 0.3 * r2);
    if !visible(vec3<f32>(c.p.x, g.field.x + 0.3 * scale, c.p.y), 0.4 * scale + 0.1) {
        return;
    }
    let slot = atomicAdd(&args[bucket * 5u + 1u], 1u);
    let b = params.bucket[bucket];
    if slot >= b.y {
        return;
    }
    var inst: Inst;
    inst.a = vec4<f32>(c.p.x, g.field.x - 0.02, c.p.y, rnd(c.id, salt + 7u) * TAU);
    inst.b = vec4<f32>(petal_colour(colour) * (0.88 + 0.24 * rnd(c.id, salt + 8u)), scale);
    inst.c = vec4<f32>(g.bloom.z, band(c.d, e), 0.35 + 0.5 * rnd(c.id, salt + 9u), 1.4 + 0.4 * rnd(c.id, salt + 10u));
    inst.d = vec4<f32>(rnd(c.id, salt + 11u), 0.0, 0.0, 0.0);
    flowers[b.x + slot] = inst;
}
