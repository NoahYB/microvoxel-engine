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

// How much sun reaches ground point p past the trees' crowns. The trees are
// the same ones the CPU plants (tree_at); their ground height is guessed from
// the slope here, which is close enough within a shadow's length.
fn tree_shadow(p: vec3<f32>, slope: vec2<f32>, f_here: f32) -> f32 {
    let l = params.sun_dir.xyz;
    // the crowns top out near 10 m, so the shadow ray need only go that high
    let reach = l.xz / max(l.y, 0.15) * 10.0;
    let a = p.xz;
    let b = p.xz + reach;
    let lo = vec2<i32>(floor((min(a, b) - 4.0) / TREE_CELL));
    let hi = min(vec2<i32>(floor((max(a, b) + 4.0) / TREE_CELL)), lo + vec2<i32>(6));
    // the forest barely changes over a shadow's length: skip cells that can't hold a tree
    let most = 0.01 + 0.75 * min(f_here + 0.3, 1.0);
    var lit = 1.0;
    for (var j = lo.y; j <= hi.y; j += 1) {
        for (var i = lo.x; i <= hi.x; i += 1) {
            let c = vec2<i32>(i, j);
            if hash2(c, 101u) >= most {
                continue;
            }
            let t = tree_at(c);
            if t.z < 0.0 {
                continue;
            }
            let cr = crown(t.z, t.w);
            let ground = p.y + dot(t.xy - p.xz, slope);
            let v = vec3<f32>(t.x, ground + cr.x, t.y) - p;
            let along = dot(v, l);
            if along <= 0.0 {
                continue;
            }
            let d2 = dot(v, v) - along * along;
            let r2 = cr.y * cr.y;
            lit = min(lit, smoothstep(r2 * 0.4, r2 * 1.1, d2));
        }
    }
    // a little light comes through the leaves
    return mix(0.15, 1.0, lit);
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
    let f = forest(c.p);
    let density = grass_density(c.p, length(grad), f);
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
    inst.d = vec4<f32>(grad, tallness(c.p, f), tree_shadow(vec3<f32>(c.p.x, h, c.p.y), grad, f));
    grass[b.x + slot] = inst;
}
