// Drawing the meadow.
//
// Grass has no mesh at all: each instance is a clump, and the vertex shader
// works out from `vertex_index` which blade, which row and which side of the
// blade it is building. Blades sway in the wind and are lit here, per vertex,
// with the same sun, sky light and fog as Bevy's own materials, so the grass
// sits in the same light as the ground and trees around it.

import bevy_render::view::View;
import bevy_render::globals::Globals;

struct Params {
    wind: vec4<f32>,
    sun_dir: vec4<f32>,
    // sun colour, and its radiance on a white surface facing it
    sun_col: vec4<f32>,
    // sky light colour, and its brightness
    sky_col: vec4<f32>,
    // fog colour, and its density
    fog: vec4<f32>,
    grass_lod: array<vec4<f32>, 4>,
    grass_shape: array<vec4<f32>, 4>,
    bucket: array<vec4<u32>, 4>,
}

struct Inst {
    // root x, y, z, seed
    a: vec4<f32>,
    // colour, level fade
    b: vec4<f32>,
    // density, random, level, clump radius
    c: vec4<f32>,
    // slope x, z, tallness, sunlight
    d: vec4<f32>,
}

@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var<uniform> globals: Globals;
@group(0) @binding(2) var<uniform> params: Params;
@group(0) @binding(3) var<storage, read> grass: array<Inst>;

struct Out {
    @builtin(position) clip: vec4<f32>,
    @location(0) colour: vec3<f32>,
    // how near, for the paint pass (see nearness)
    @location(1) near: f32,
}

const TAU: f32 = 6.2831853;

fn rnd(seed: u32, k: u32) -> f32 {
    return f32(pcg(seed ^ (k * 0x9e3779b9u)) >> 8u) / 16777216.0;
}

// how far the wind pushes a plant at this spot right now
fn sway_at(root: vec2<f32>, w: f32) -> f32 {
    let wave = dot(root, params.wind.xy) * 0.22 - globals.time * 1.3;
    let gust = 0.5 + 0.5 * sin(wave) * sin(wave * 0.43 + 1.7);
    let flutter = sin(globals.time * 4.1 + w * 40.0) * 0.06;
    return params.wind.z * (0.25 + params.wind.w * gust) + flutter;
}

// Sun, sky light and fog, in the same units as Bevy's lighting.
// - the sun wraps a little round each blade, since blades are thin and bend
// - lit from behind, light comes through, deepened by the blade's own colour
// - sky light from above fills the shade
fn light(colour: vec3<f32>, normal: vec3<f32>, pos: vec3<f32>, glow: f32, sunlit: f32) -> vec3<f32> {
    let to_sun = params.sun_dir.xyz;
    let to_eye = normalize(view.world_position - pos);
    let ndl = dot(normal, to_sun);
    let wrapped = clamp((ndl + 0.35) / 1.35, 0.0, 1.0);
    let sun = params.sun_col.rgb * params.sun_col.w * sunlit;
    let back = pow(max(dot(-to_eye, to_sun), 0.0), 3.0) * glow;
    let through = sun * colour * 1.4 * back;
    let sky = params.sky_col.rgb * params.sky_col.w * (0.55 + 0.45 * normal.y);
    let lit = (colour * (sun * wrapped + sky) + through) * view.exposure;
    let d = distance(pos, view.world_position);
    return mix(lit, params.fog.rgb, 1.0 - exp(-d * params.fog.w));
}

fn hidden() -> Out {
    var out: Out;
    // every vertex of a hidden blade lands on the same point outside the view
    out.clip = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    out.colour = vec3<f32>(0.0);
    out.near = 0.0;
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

    let tall = inst.d.z;
    let fade = inst.b.w;
    let height = (0.16 + 0.7 * tall * (0.35 + 0.9 * r2)) * (0.8 + 0.4 * w) * mix(0.6, 1.0, fade);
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
    // lit on whichever face we see, and lifted toward the sky so the meadow
    // reads as a soft mass rather than glitter
    let to_eye = view.world_position - pos;
    normal = normalize(mix(normal * sign(dot(normal, to_eye) + 1e-4), vec3<f32>(0.0, 1.0, 0.0), 0.5));

    // Each blade's colour is the ground's, pushed a little warmer or cooler:
    // seed heads gold, a few blades blue-green, the rest round the ground's own.
    let pick = rnd(seed, 8u);
    var base = inst.b.rgb * (0.8 + 0.4 * rnd(seed, 9u));
    if pick > 0.9 {
        base = mix(base, srgb(vec3<f32>(0.80, 0.72, 0.36)), 0.3);
    } else if pick < 0.15 {
        base = mix(base, srgb(vec3<f32>(0.16, 0.42, 0.34)), 0.4);
    }
    let tip = mix(base * 1.3, srgb(vec3<f32>(0.78, 0.84, 0.40)), 0.1);
    // darker at the roots; far blades stand for a whole tuft, so lighter
    let roots = select(0.4, 0.6, lod >= 2u);
    let colour = mix(base, tip, smoothstep(0.3, 1.0, t)) * mix(roots, 1.0, pow(t, 0.7));

    var out: Out;
    out.clip = view.clip_from_world * vec4<f32>(pos, 1.0);
    out.colour = light(colour, normal, pos, 0.6 * t, mix(inst.d.w, 1.0, 0.1 * t));
    out.near = nearness(distance(pos, view.world_position));
    return out;
}

@fragment
fn fragment(in: Out) -> @location(0) vec4<f32> {
    return vec4<f32>(in.colour, in.near);
}
