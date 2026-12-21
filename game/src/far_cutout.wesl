// GPU circular cutout for the distant stepped macro-voxel horizon (`FarHorizon`).
// Discards fragments inside the live micro-voxel ring so `FarHorizon` meshes are
// completely static and never need CPU rebuilds or GPU slab uploads while walking.
// Matches `soft_voxel.wesl` lighting on solid chunks so the ring boundary is seamless.

import bevy_pbr::render::{
    forward_io::{VertexOutput, FragmentOutput},
    pbr_fragment::pbr_input_from_standard_material,
    pbr_functions::{apply_pbr_lighting, main_pass_post_lighting_processing},
    mesh_view_bindings::globals,
};

struct FarCutout {
    // xy: live ring center (world xz), z: cutout radius squared, w: 1.0 solid (soft-lit), 0.0 water
    ring: vec4<f32>,
    // xyz: direction toward active directional light (sun/moon), w: cozy softness (0..1)
    light_cozy: vec4<f32>,
    // rgb: linear warm wrap-bounce luminance, w: night factor (0..1)
    warm_fill: vec4<f32>,
    // rgb: linear soft sky/shadow hemisphere bounce luminance, w: unused
    cool_fill: vec4<f32>,
}

@group(constants::MATERIAL_BIND_GROUP) @binding(100) var<uniform> far_cutout: FarCutout;

// ---- wind and weather, shared word for word by soft_voxel.wesl and far_cutout.wesl ----

fn air_hash(p: vec2<f32>) -> f32 {
    let q = fract(p * vec2<f32>(0.1031, 0.1030));
    let r = q + dot(q, q.yx + 33.33);
    return fract((r.x + r.y) * (r.x * r.y + 7.13));
}

fn air_noise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    return mix(mix(air_hash(i), air_hash(i + vec2<f32>(1.0, 0.0)), u.x),
               mix(air_hash(i + vec2<f32>(0.0, 1.0)), air_hash(i + vec2<f32>(1.0, 1.0)), u.x), u.y);
}

// Gusts: broad fronts rolling over the land, 0 (still) to 1.
fn gust(xz: vec2<f32>, t: f32) -> f32 {
    let along = dot(xz, vec2<f32>(0.86, 0.51));
    let across = dot(xz, vec2<f32>(-0.51, 0.86));
    let bend = sin(across * 0.13 + t * 0.21) * 1.5 + sin(across * 0.31 - t * 0.13) * 0.5;
    let wave = 0.5 + 0.5 * sin(along * 0.30 - t * 1.35 + bend);
    let lull = air_noise(xz * 0.035 - vec2<f32>(0.86, 0.51) * t * 0.12);
    return wave * wave * wave * (0.25 + 0.75 * smoothstep(0.25, 0.65, lull));
}

// How much sun gets through the clouds here: 1 in the open, less under one.
fn cloud_light(xz: vec2<f32>, t: f32, night: f32) -> f32 {
    let p = xz * 0.026 - vec2<f32>(0.86, 0.51) * t * 0.075;
    let n = air_noise(p) * 0.68 + air_noise(p * 2.3 + vec2<f32>(7.0, 3.0)) * 0.32;
    return 1.0 - 0.72 * smoothstep(0.47, 0.62, n) * (1.0 - night);
}

// A gust shows as a paler sheen running over the grass as the blades lie down.
fn wind_sheen(albedo: vec3<f32>, up: f32, xz: vec2<f32>, t: f32) -> f32 {
    let green = smoothstep(1.15, 1.6, albedo.g / max(max(albedo.r, albedo.b), 1e-3));
    return 1.0 + 0.30 * gust(xz, t) * green * smoothstep(0.4, 0.9, up);
}

@fragment
fn fragment(in: VertexOutput, @builtin(front_facing) is_front: bool) -> FragmentOutput {
    let d = in.world_position.xz - far_cutout.ring.xy;
    if dot(d, d) < far_cutout.ring.z {
        discard;
    }
    var pbr = pbr_input_from_standard_material(in, is_front);
    let cozy = far_cutout.light_cozy.w * far_cutout.ring.w;
    let sun_seen = cloud_light(in.world_position.xz, globals.time, far_cutout.warm_fill.w);
    pbr.directional_shadow_factor = sun_seen;
    if far_cutout.ring.w > 0.5 {
        // vertex alpha carries the wind weight, not opacity
        pbr.material.base_color.a = 1.0;
    }

    if cozy > 0.001 {
        let raw_n = normalize(pbr.N);
        let side_w = (1.0 - abs(raw_n.y)) * 0.28 * cozy;
        pbr.N = normalize(raw_n + vec3<f32>(0.0, side_w, 0.0));

        var lit = apply_pbr_lighting(pbr);

        let sun_dir = normalize(far_cutout.light_cozy.xyz);
        let ndotl = dot(raw_n, sun_dir);
        let hard = max(ndotl, 0.0);
        let wrap = clamp((ndotl + 0.65) / 1.65, 0.0, 1.0);
        let wrap_extra = max(wrap * wrap - hard, 0.0);

        let albedo = pbr.material.base_color.rgb;
        let shadow_side = smoothstep(0.35, -0.55, ndotl);
        let bounce = albedo * (far_cutout.warm_fill.rgb * wrap_extra * sun_seen + far_cutout.cool_fill.rgb * (0.35 + 0.65 * shadow_side)) * cozy;
        lit = vec4<f32>((lit.rgb + bounce) * wind_sheen(albedo, raw_n.y, in.world_position.xz, globals.time), lit.a);

        var out: FragmentOutput;
        out.color = main_pass_post_lighting_processing(pbr, lit);
        return out;
    }

    var out: FragmentOutput;
    out.color = apply_pbr_lighting(pbr);
    out.color = main_pass_post_lighting_processing(pbr, out.color);
    return out;
}
