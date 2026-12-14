// Drawing the meadow.
//
// Grass has no mesh at all: each instance is a clump, and the vertex shader
// works out from `vertex_index` which blade, which row and which side of the
// blade it is building. Flowers use small template meshes per species. Both
// sway in the wind and are lit here, per vertex: sun with the houses' shadows
// baked in, light glowing through thin leaves and petals, and skylight.

import bevy_render::view::View;
import bevy_render::globals::Globals;

struct Params {
    field_origin: vec2<f32>,
    field_size: f32,
    pad0: f32,
    wind: vec4<f32>,
    sun_dir: vec4<f32>,
    sun_col: vec4<f32>,
    sky_col: vec4<f32>,
    grass_lod: array<vec4<f32>, 4>,
    grass_shape: array<vec4<f32>, 4>,
    flower_grid: array<vec4<f32>, 2>,
    flower_misc: vec4<f32>,
    bucket: array<vec4<u32>, 25>,
}

struct Inst {
    a: vec4<f32>,
    b: vec4<f32>,
    c: vec4<f32>,
    d: vec4<f32>,
}

@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var<uniform> globals: Globals;
@group(0) @binding(2) var<uniform> params: Params;
@group(0) @binding(3) var<storage, read> grass: array<Inst>;
@group(0) @binding(4) var<storage, read> flowers: array<Inst>;
@group(0) @binding(5) var bloom_tex: texture_2d<f32>;
@group(0) @binding(6) var smp: sampler;

// sunlight at a spot (0 in a house's shadow), from the baked map
fn sunlit_at(p: vec2<f32>) -> f32 {
    let uv = (vec2<f32>(p.x, -p.y) - params.field_origin) / params.field_size;
    return textureSampleLevel(bloom_tex, smp, uv, 0.0).z;
}

struct Out {
    @builtin(position) clip: vec4<f32>,
    @location(0) colour: vec3<f32>,
}

const TAU: f32 = 6.2831853;

fn pcg(v: u32) -> u32 {
    let s = v * 747796405u + 2891336453u;
    let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}

fn rnd(seed: u32, k: u32) -> f32 {
    return f32(pcg(seed ^ (k * 0x9e3779b9u)) >> 8u) / 16777216.0;
}

fn srgb(c: vec3<f32>) -> vec3<f32> {
    return pow(c, vec3<f32>(2.2));
}

fn rotate_y(v: vec3<f32>, a: f32) -> vec3<f32> {
    let c = cos(a);
    let s = sin(a);
    return vec3<f32>(c * v.x - s * v.z, v.y, s * v.x + c * v.z);
}

// how far the wind pushes a plant at this spot right now
fn sway_at(root: vec2<f32>, w: f32) -> f32 {
    let wave = dot(root, params.wind.xy) * 0.22 - globals.time * 1.3;
    let gust = 0.5 + 0.5 * sin(wave) * sin(wave * 0.43 + 1.7);
    let flutter = sin(globals.time * 4.1 + w * 40.0) * 0.06;
    return params.wind.z * (0.25 + params.wind.w * gust) + flutter;
}

// How far past the edge of the lit side sunlight wraps, per colour: red
// creeps furthest round a blade, blue hardly at all.
const WRAP = vec3<f32>(0.6, 0.28, 0.08);
// the evening sky's colours, as the painted sky: lilac overhead and away
// from the sun, gold toward it
const SKY_LILAC = vec3<f32>(0.76, 0.62, 0.68);
const SKY_GOLD = vec3<f32>(1.0, 0.68, 0.3);

// What the sky looks like in direction `d`, roughly, for reflections.
fn sky_toward(d: vec3<f32>) -> vec3<f32> {
    let toward = max(dot(d, params.sun_dir.xyz), 0.0);
    return mix(SKY_LILAC, SKY_GOLD, pow(toward, 3.0));
}

// Monet's evening light on a blade or petal. Its colour depends on its angle
// to the sun more than its brightness does:
// - facing the sun: gold sunlight
// - turning away: the sunlight wraps on round in red and orange
// - away from the sun: lavender light fills the shade
// - lit from behind: light comes through, deepened by the leaf's own colour
// - glancing: the surface mirrors the sky that way, gold or lilac
fn light(colour: vec3<f32>, normal: vec3<f32>, pos: vec3<f32>, glow: f32, sunlit: f32) -> vec3<f32> {
    let to_sun = params.sun_dir.xyz;
    let to_eye = normalize(view.world_position - pos);
    let ndl = dot(normal, to_sun);
    let wrapped = clamp((vec3<f32>(ndl) + WRAP) / (vec3<f32>(1.0) + WRAP), vec3<f32>(0.0), vec3<f32>(1.0));
    let sun = params.sun_col.rgb * params.sun_col.w * sunlit;
    // through the leaf: twice through its colour, so deeper and richer
    let back = pow(max(dot(-to_eye, to_sun), 0.0), 2.5) * glow;
    let through = sun * colour * 1.6 * back;
    // shade light: lavender, from the side away from the sun and from above
    let away = normalize(vec3<f32>(-to_sun.x, 0.9, -to_sun.z));
    let shade = params.sky_col.rgb * params.sky_col.w * (0.45 + 0.35 * dot(normal, away) + 0.2 * normal.y);
    // glancing reflections of the sky
    let facing = abs(dot(normal, to_eye));
    let mirrored = reflect(-to_eye, normal * sign(dot(normal, to_eye) + 1e-4));
    let sheen = sky_toward(mirrored) * pow(1.0 - facing, 4.0) * 0.35 * mix(0.4, 1.0, sunlit);
    // A leaf's waxy skin reflects a little light without its own colour:
    // the lavender of the shade and the gold of the sun lie over its green,
    // which is why Monet's shadows read lavender rather than dark green.
    let skin = params.sky_col.rgb * params.sky_col.w * 0.22 * (0.6 + 0.4 * normal.y) + sun * wrapped * 0.06;
    let lit = colour * (sun * wrapped + through + shade) + skin + sheen * params.sky_col.w;
    // follow the camera's exposure, as Bevy's own lighting does (these
    // colours were set at EV 13)
    return lit * view.exposure * 1.2 * 8192.0;
}

fn hidden() -> Out {
    var out: Out;
    // every vertex of a hidden blade lands on the same point outside the view
    out.clip = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    out.colour = vec3<f32>(0.0);
    return out;
}

@vertex
fn grass_vertex(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> Out {
    let inst = grass[ii];
    let lod = u32(inst.c.z);
    let shape = params.grass_shape[lod];
    let segments = u32(shape.y);
    let cols = u32(shape.z);
    let per_blade = segments * cols + 1u;
    let blade = vi / per_blade;
    let k = vi % per_blade;

    // which point of the blade: t up it, side across it (-1, 0 for the midrib, 1)
    var t = 1.0;
    var side = 0.0;
    if k < per_blade - 1u {
        t = f32(k / cols) / f32(segments);
        side = f32(k % cols) * 2.0 / f32(cols - 1u) - 1.0;
    }

    let seed = pcg(bitcast<u32>(inst.a.w * 16777216.0)) ^ (blade * 2654435761u);
    // thin clumps where the ground is poorer
    if rnd(seed, 1u) >= inst.c.x {
        return hidden();
    }
    let r2 = rnd(seed, 2u);
    let r3 = rnd(seed, 3u);
    let w = rnd(seed, 4u);

    // blades spread round the clump's centre, standing on the sloping ground
    let spread = rnd(seed, 5u) * TAU;
    let off = vec2<f32>(cos(spread), sin(spread)) * sqrt(rnd(seed, 6u)) * inst.c.w;
    let root = inst.a.xz + off;
    let ground = inst.a.y + dot(off, inst.d.xy) - 0.03;

    let tall = inst.b.x;
    let dry = inst.b.y;
    let fade = inst.b.w;
    let height = (0.2 + 0.62 * tall * (0.35 + 0.9 * r2)) * (0.8 + 0.4 * w) * mix(0.6, 1.0, fade);
    let width = shape.w * (0.7 + 0.6 * r3);

    // a lean of its own, plus the wind rolling across the meadow in waves
    let yaw = rnd(seed, 7u) * TAU;
    let lean_dir = vec3<f32>(cos(yaw + 1.3), 0.0, sin(yaw + 1.3));
    let wind_dir = vec3<f32>(params.wind.x, 0.0, params.wind.y);
    let bend = lean_dir * (r2 - 0.3) * 0.7 + wind_dir * sway_at(root, w);

    // along the curved stalk, keeping its length roughly the same as it bends
    let droop = 1.0 - 0.35 * dot(bend, bend) * t;
    var pos = vec3<f32>(root.x, ground, root.y) + vec3<f32>(0.0, height * t * droop, 0.0) + bend * height * t * t;
    let tangent = normalize(vec3<f32>(0.0, height * droop, 0.0) + bend * height * 2.0 * t);
    let across = vec3<f32>(cos(yaw), 0.0, sin(yaw));
    let face = normalize(cross(across, tangent));

    let taper = select(1.0 - 0.85 * t, 1.0 - t, segments == 1u);
    pos += across * side * width * taper;
    var normal: vec3<f32>;
    if cols == 3u {
        // folded along its midrib: a shallow V that catches the light on one side
        pos += face * (1.0 - abs(side)) * width * 0.4 * taper;
        normal = normalize(face - across * side * 0.8);
    } else {
        normal = normalize(face + across * side * 0.45);
    }
    // a blade is lit on whichever face we see. (Facing it toward the sky
    // instead flips upright blades between lit and dark as they sway.) Then
    // lift it toward the sky so the meadow reads soft, not glittery.
    let to_eye = view.world_position - pos;
    normal = normalize(mix(normal * sign(dot(normal, to_eye) + 1e-4), vec3<f32>(0.0, 1.0, 0.0), 0.5));

    // The meadow's colours, from the painting's: mostly sage, with spring
    // green, blue-green, mauve (flowering grasses have purple heads) and
    // rose-straw blades among them, and straw where the ground is dry.
    let pick = rnd(seed, 8u);
    var base = srgb(vec3<f32>(0.50, 0.58, 0.36));                                     // sage
    if pick > 0.4 { base = srgb(vec3<f32>(0.46, 0.70, 0.34)); }                        // spring green
    if pick > 0.56 { base = srgb(vec3<f32>(0.36, 0.53, 0.47)); }                       // blue-green
    if pick > 0.72 { base = srgb(vec3<f32>(0.60, 0.50, 0.62)); }                       // mauve
    if pick > 0.87 { base = srgb(vec3<f32>(0.78, 0.58, 0.52)); }                       // rose-straw
    base = mix(base, srgb(vec3<f32>(0.80, 0.70, 0.48)), dry * smoothstep(0.2, 0.9, r2)); // straw
    // tips paler, and the mauve ones flowering
    let tip = mix(base * 1.2, srgb(vec3<f32>(0.70, 0.56, 0.72)), select(0.0, 0.6, pick > 0.72 && pick <= 0.87));
    // darker at the roots, but never black: Monet's shade is coloured.
    // Far blades stand for a whole tuft, so lighter, as the tips dominate.
    let roots = select(0.45, 0.6, lod >= 2u);
    let colour = mix(base, tip, smoothstep(0.3, 1.0, t)) * mix(roots, 1.0, pow(t, 0.7));

    var out: Out;
    out.clip = view.clip_from_world * vec4<f32>(pos, 1.0);
    out.colour = light(colour, normal, pos, 0.55 * t, mix(sunlit_at(root), 1.0, 0.15 * t));
    return out;
}

struct FlowerVertex {
    @builtin(instance_index) ii: u32,
    // position, height up the stem
    @location(0) pos: vec4<f32>,
    // normal, part
    @location(1) nrm: vec4<f32>,
    // colour (a shade for tinted parts), template stem height
    @location(2) col: vec4<f32>,
}

// turn v the way that takes straight up to `to`
fn tip_toward(v: vec3<f32>, to: vec3<f32>) -> vec3<f32> {
    let axis = vec3<f32>(to.z, 0.0, -to.x);
    let s = length(axis);
    if s < 1e-4 {
        return v;
    }
    let k = axis / s;
    let c = to.y;
    return v * c + cross(k, v) * s + k * dot(k, v) * (1.0 - c);
}

@vertex
fn flower_vertex(v: FlowerVertex) -> Out {
    let inst = flowers[v.ii];
    let root = inst.a.xyz;
    let yaw = inst.a.w;
    let s = inst.b.w;
    let fade = inst.c.y;
    let r = inst.d.x;
    let part = u32(v.nrm.w + 0.5);

    let stem_h = v.col.w * s * mix(0.7, 1.0, fade);
    let lean_dir = vec3<f32>(cos(yaw + 1.3), 0.0, sin(yaw + 1.3));
    let wind_dir = vec3<f32>(params.wind.x, 0.0, params.wind.y);
    let bend = lean_dir * (r - 0.5) * 0.25 + wind_dir * sway_at(root.xz, r);
    let droop = 1.0 - 0.35 * dot(bend, bend);

    let lp = rotate_y(v.pos.xyz, yaw);
    var ln = rotate_y(v.nrm.xyz, yaw);
    var pos: vec3<f32>;
    if part == 1u || part == 2u {
        // the head: one rigid piece on top of the stem, tipped toward the light
        // and nodding with the breeze
        let face = normalize(vec3<f32>(0.0, 1.0, 0.0) + lean_dir * inst.c.z + bend * 0.8);
        let head = inst.c.w * (0.75 + 0.3 * s) * mix(0.6, 1.0, fade);
        pos = root + vec3<f32>(0.0, stem_h * droop, 0.0) + bend * stem_h + tip_toward(lp * head, face);
        ln = tip_toward(ln, face);
    } else {
        // the stem, its leaves and the flowers along a spike bend with it
        let h = v.pos.w;
        let p = lp * vec3<f32>(s, s * mix(0.7, 1.0, fade), s);
        pos = root + vec3<f32>(p.x, p.y * (1.0 - 0.35 * dot(bend, bend) * h), p.z) + bend * stem_h * h * h;
    }

    let tinted = part == 1u || part == 3u;
    let colour = select(v.col.rgb, inst.b.rgb * v.col.rgb, tinted);
    // petals are thin: light them from whichever side the sun is on
    let n = select(ln, ln * sign(dot(ln, params.sun_dir.xyz) + 1e-3), tinted);
    let glow = select(0.3, 0.75, tinted);

    var out: Out;
    out.clip = view.clip_from_world * vec4<f32>(pos, 1.0);
    out.colour = light(colour, n, pos, glow, mix(inst.c.x, 1.0, 0.2));
    return out;
}

@fragment
fn fragment(in: Out) -> @location(0) vec4<f32> {
    return vec4<f32>(in.colour, 1.0);
}
