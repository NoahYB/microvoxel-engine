// Meadow grass and wild flowers, grown entirely on the GPU.
//
// Every tile of ground shares one small "patch" mesh. Each vertex only says
// where its plant's root sits inside the patch, how far up the plant it is and
// a few random numbers; this shader looks the root up in the baked field maps
// (ground height, density, tallness, dryness, flower drifts) and builds the
// blade or flower there, swaying in the wind, and lights it right here: sun
// (with the house shadows baked into the field map), sky, and the glow of
// light through thin leaves and petals. The material is unlit, so the
// millions of tiny triangles cost almost nothing per pixel.

import bevy_pbr::render::{
    mesh_functions,
    forward_io::VertexOutput,
    view_transformations::position_world_to_clip,
    mesh_view_bindings::{globals, view},
};

struct GrassParams {
    // generator-space corner and size of the field maps
    field_origin: vec2<f32>,
    field_size: f32,
    // how big flower heads are drawn (larger far away, like a painter's dabs)
    head_scale: f32,
    // wind direction in world xz, strength, gustiness
    wind: vec4<f32>,
    sun_dir: vec4<f32>,
    sun_col: vec4<f32>,
    sky_col: vec4<f32>,
}

@group(constants::MATERIAL_BIND_GROUP) @binding(100) var<uniform> params: GrassParams;
@group(constants::MATERIAL_BIND_GROUP) @binding(101) var field_tex: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(102) var field_smp: sampler;
@group(constants::MATERIAL_BIND_GROUP) @binding(103) var bloom_tex: texture_2d<f32>;

struct PlantVertex {
    @builtin(instance_index) instance_index: u32,
    // root x, root z (patch-local), t: 0 at the root, 1 at the tip
    @location(0) position: vec3<f32>,
    // blades: side (-1..1), width, 0; flower heads: offset from the head centre
    @location(1) normal: vec3<f32>,
    // three random numbers and the part: 0 blade, 1 stem, 2 petal, 3 flower centre
    @location(5) color: vec4<f32>,
};

const BLADE: u32 = 0u;
const STEM: u32 = 1u;
const PETAL: u32 = 2u;
const CENTRE: u32 = 3u;

fn hash(p: vec2<f32>) -> f32 {
    return fract(sin(dot(p, vec2<f32>(127.1, 311.7))) * 43758.5453);
}

fn srgb(c: vec3<f32>) -> vec3<f32> {
    return pow(c, vec3<f32>(2.2));
}

// Monet's meadow: scarlet poppies running into coral and rose, lilac and
// violet, cornflower blue; daisies and buttercups sprinkled through it all.
fn petal_colour(i: u32) -> vec3<f32> {
    switch i {
        case 0u: { return srgb(vec3<f32>(0.92, 0.20, 0.14)); }  // poppy scarlet
        case 1u: { return srgb(vec3<f32>(0.97, 0.42, 0.24)); }  // vermilion coral
        case 2u: { return srgb(vec3<f32>(0.97, 0.58, 0.70)); }  // rose
        case 3u: { return srgb(vec3<f32>(0.86, 0.36, 0.64)); }  // magenta pink
        case 4u: { return srgb(vec3<f32>(0.74, 0.62, 0.92)); }  // lilac
        case 5u: { return srgb(vec3<f32>(0.52, 0.40, 0.86)); }  // violet
        case 6u: { return srgb(vec3<f32>(0.33, 0.50, 0.95)); }  // cornflower
        case 7u: { return srgb(vec3<f32>(0.99, 0.97, 0.90)); }  // daisy white
        default: { return srgb(vec3<f32>(1.0, 0.82, 0.16)); }   // buttercup
    }
}

fn rotate_y(v: vec3<f32>, a: f32) -> vec3<f32> {
    let c = cos(a);
    let s = sin(a);
    return vec3<f32>(c * v.x - s * v.z, v.y, s * v.x + c * v.z);
}

@vertex
fn vertex(v: PlantVertex) -> VertexOutput {
    var out: VertexOutput;
    let world_from_local = mesh_functions::get_world_from_local(v.instance_index);
    let root = (world_from_local * vec4<f32>(v.position.x, 0.0, v.position.y, 1.0)).xz;
    let gen_xy = vec2<f32>(root.x, -root.y);
    let uv = (gen_xy - params.field_origin) / params.field_size;
    let field = textureSampleLevel(field_tex, field_smp, uv, 0.0); // height, density, tall, dry
    let bloom = textureSampleLevel(bloom_tex, field_smp, uv, 0.0); // flowers, hue, sunlight

    let part = u32(v.color.w + 0.5);
    let r1 = v.color.x;
    let r2 = v.color.y;
    let r3 = v.color.z;
    let t = v.position.z;
    // per-plant randomness tied to the world, so neighbouring tiles never match
    let w = hash(floor(root * 61.0) + vec2<f32>(r2 * 17.0, r3 * 29.0));

    var keep = r1 < field.y;
    if part != BLADE {
        keep = r1 < bloom.x * field.y * 1.4;
    }

    // a lean of its own, plus the wind rolling across the meadow in waves
    let yaw = (r3 + w) * 6.2831853;
    let lean_dir = vec3<f32>(cos(yaw + 1.3), 0.0, sin(yaw + 1.3));
    let wind_dir = vec3<f32>(params.wind.x, 0.0, params.wind.y);
    let wave = dot(root, params.wind.xy) * 0.22 - globals.time * 1.3;
    let gust = 0.5 + 0.5 * sin(wave) * sin(wave * 0.43 + 1.7);
    let flutter = sin(globals.time * 4.1 + w * 40.0) * 0.06;
    let sway = params.wind.z * (0.25 + params.wind.w * gust) + flutter;

    var height: f32;
    var lean: f32;
    if part == BLADE {
        height = (0.2 + 0.62 * field.z * (0.35 + 0.9 * r2)) * (0.8 + 0.4 * w);
        lean = (r2 - 0.3) * 0.7;
    } else {
        // flowers stand up out of the grass
        height = (0.38 + 0.45 * field.z) * (0.85 + 0.45 * r2);
        lean = (r2 - 0.5) * 0.25;
    }
    let bend = lean_dir * lean + wind_dir * sway;

    // position along the curved stalk; keep its length roughly constant as it bends
    let tt = select(t, 1.0, part >= PETAL);
    let droop = 1.0 - 0.35 * dot(bend, bend) * tt;
    var pos = vec3<f32>(root.x, field.x - 0.03, root.y)
        + vec3<f32>(0.0, height * tt * droop, 0.0)
        + bend * height * tt * tt;
    let tangent = normalize(vec3<f32>(0.0, height * droop, 0.0) + bend * height * 2.0 * tt);
    let across = vec3<f32>(cos(yaw), 0.0, sin(yaw));

    var normal = normalize(cross(across, tangent));
    var colour: vec3<f32>;
    var glow = 0.0; // how much light passes through
    if part == BLADE || part == STEM {
        let side = v.normal.x;
        let width = v.normal.y * select(1.0, 0.45, part == STEM);
        pos += across * side * width * (1.0 - 0.85 * t);
        // rounded across the blade, and lifted toward the sky so the meadow reads soft
        normal = normalize(normal + across * side * 0.45);
        normal = normalize(mix(normal * sign(normal.y + 0.001), vec3<f32>(0.0, 1.0, 0.0), 0.55));

        // deep shade at the roots, sunlit yellow-green at the tips; blue-greens mixed in
        let blue_green = srgb(vec3<f32>(0.20, 0.42, 0.26));
        let leaf = srgb(vec3<f32>(0.30, 0.52, 0.16));
        let yellow_green = srgb(vec3<f32>(0.58, 0.70, 0.22));
        let straw = srgb(vec3<f32>(0.78, 0.68, 0.38));
        var base = mix(blue_green, leaf, smoothstep(0.0, 0.6, r3));
        base = mix(base, yellow_green, smoothstep(0.55, 1.0, w) * 0.7);
        base = mix(base, straw, field.w * smoothstep(0.2, 0.9, r2));
        let tip = mix(base, srgb(vec3<f32>(0.80, 0.82, 0.42)), 0.35 + 0.25 * r2);
        colour = mix(base, tip, smoothstep(0.3, 1.0, t)) * mix(0.3, 1.0, pow(t, 0.7));
        glow = 0.55 * t;
    } else {
        // a flower head, tipped toward the light and nodding in the breeze
        let local = rotate_y(v.normal * params.head_scale * (0.8 + 0.5 * r2), yaw * 3.0);
        let tilt = 0.35 + 0.5 * w;
        let face = normalize(vec3<f32>(0.0, 1.0, 0.0) + (lean_dir * tilt + bend * 0.8));
        let right = normalize(cross(face, lean_dir));
        let fwd = cross(right, face);
        pos += right * local.x + face * local.y + fwd * local.z;
        normal = normalize(mix(face, vec3<f32>(0.0, 1.0, 0.0), 0.4));

        // colour drifts across the field; white and yellow scattered through
        var idx = u32(clamp((bloom.y - 0.25) * 2.2 * 7.0 + (r2 - 0.5) * 2.2, 0.0, 6.99));
        if r3 > 0.86 { idx = 7u; } else if r3 > 0.76 { idx = 8u; }
        let petal = petal_colour(idx);
        if part == CENTRE {
            colour = select(srgb(vec3<f32>(0.95, 0.75, 0.15)), srgb(vec3<f32>(0.10, 0.06, 0.08)), idx < 2u);
        } else {
            // a darker throat, petals brightening toward their edges
            colour = petal * mix(0.7, 1.12, smoothstep(0.1, 0.8, length(v.normal)));
            glow = 0.7;
        }
    }

    // light it: wrapped sun, translucency when looking toward the sun, skylight
    // that fades toward the shaded roots
    let to_sun = params.sun_dir.xyz;
    let to_eye = normalize(view.world_position - pos);
    let sun = max(dot(normal, to_sun), 0.0) * 0.7 + 0.3;
    let through = pow(max(dot(-to_eye, to_sun), 0.0), 3.0) * glow;
    let shade = mix(bloom.z, 1.0, 0.15 * t);
    let lit = colour * (params.sun_col.rgb * params.sun_col.w * shade * (sun + through)
        + params.sky_col.rgb * params.sky_col.w * (0.55 + 0.45 * normal.y));

    if !keep {
        // cull this plant: collapse it outside the view
        pos = vec3<f32>(0.0, -1000.0, 0.0);
    }

    out.world_position = vec4<f32>(pos, 1.0);
    out.position = position_world_to_clip(pos);
    out.world_normal = normal;
@if(VERTEX_COLORS)
    out.color = vec4<f32>(lit, 1.0);
@if(VERTEX_OUTPUT_INSTANCE_INDEX)
    out.instance_index = v.instance_index;
@if(VISIBILITY_RANGE_DITHER)
    out.visibility_range_dither = mesh_functions::get_visibility_range_dither_level(
        v.instance_index, world_from_local[3]);
    return out;
}
