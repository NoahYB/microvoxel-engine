// The ground: Bevy's standard lighting over a colour painted from the world.
//
// Near the camera the grass stands on it, so the ground takes the grass's
// colour as it looks deep among the blades: darker, as the roots are. Past
// where the grass ends, the ground has to stand for the grass itself, so it
// takes the blades' full colour, tips and all. Where the grass thins it shows
// soil, and on steep slopes, rock. Close up it's broken into small dabs of
// lighter and darker paint. world.wgsl is appended to this file.

import bevy_pbr::render::{
    forward_io::{VertexOutput, FragmentOutput},
    pbr_fragment::pbr_input_from_standard_material,
    pbr_functions::{alpha_discard, apply_pbr_lighting, main_pass_post_lighting_processing},
    mesh_view_bindings::view,
};

struct GroundPaint {
    // how far the grass reaches, and the width of its fade
    grass: vec4<f32>,
}
@group(constants::MATERIAL_BIND_GROUP) @binding(100) var<uniform> paint: GroundPaint;
@group(constants::MATERIAL_BIND_GROUP) @binding(101) var field: texture_2d<f32>;

fn dug(p: vec2<f32>) -> f32 {
    let c = vec2<i32>(floor(p)) - FIELD_ORIGIN;
    if any(c < vec2<i32>(0)) || any(c >= vec2<i32>(FIELD)) {
        return 0.0;
    }
    return dig_mask(p, textureLoad(field, c, 0).r);
}

fn ground_colour(p: vec2<f32>, n: vec3<f32>, dist: f32) -> vec3<f32> {
    let f = deep(p);
    let slope = slope_of(n);
    let density = grass_density(p, slope, f);
    let turf = meadow_colour(p, f);
    // among the blades near by, the whole blade far off
    let far = smoothstep(paint.grass.x - paint.grass.y, paint.grass.x, dist);
    var c = turf * mix(0.5, 1.0, far);
    // bare earth where the grass is thin
    let soil = SOIL * (0.85 + 0.3 * vnoise(p / 3.0, 71u));
    c = mix(soil, c, smoothstep(0.05, 0.6, density));
    // the track's packed earth and the footpath to the farmhouse
    let wear = max(track_wear(p), path_wear(p) * 0.82);
    let dirt = srgb(vec3<f32>(0.46, 0.38, 0.27)) * (0.8 + 0.35 * vnoise(p / 0.9, 74u));
    c = mix(c, dirt, wear * 0.85);
    // wet mud along the river, and the bed beneath the water
    let rd = river_dist(p);
    let mud = srgb(vec3<f32>(0.30, 0.24, 0.16)) * (0.75 + 0.4 * vnoise(p / 2.5, 73u));
    c = mix(c, mud, smoothstep(RIVER_HALF + 1.8, RIVER_HALF + 0.3, rd));
    c = mix(c, srgb(vec3<f32>(0.20, 0.20, 0.12)), smoothstep(RIVER_HALF + 0.2, RIVER_HALF - 1.0, rd) * 0.8);
    // dug ground: dark turned earth in ridges, clods catching the light
    let d = dug(p);
    if d > 0.0 {
        let ridge = 0.5 + 0.5 * sin(p.y * 6.2831853 * 4.0);
        let clod = hash2(vec2<i32>(floor(p * 9.0)), 75u);
        let earth = srgb(vec3<f32>(0.36, 0.25, 0.15)) * (0.55 + 0.45 * ridge) * (0.85 + 0.3 * clod);
        c = mix(c, earth, d);
    }
    let rock = ROCK * (0.8 + 0.4 * vnoise(p / 2.0, 72u));
    c = mix(c, rock, rockiness(slope));
    // dabs of paint, 20 cm across, fading out before they'd shimmer
    let dab = hash2(vec2<i32>(floor(p * 5.0)), 70u);
    let near = 1.0 - smoothstep(10.0, 40.0, dist);
    c *= 1.0 + near * 0.3 * (dab - 0.5);
    return c;
}

@fragment
fn fragment(in: VertexOutput, @builtin(front_facing) is_front: bool) -> FragmentOutput {
    var pbr_input = pbr_input_from_standard_material(in, is_front);
    let dist = distance(in.world_position.xyz, view.world_position);
    let colour = ground_colour(in.world_position.xz, normalize(in.world_normal), dist);
    pbr_input.material.base_color = vec4<f32>(colour, 1.0);
    var out: FragmentOutput;
    out.color = apply_pbr_lighting(pbr_input);
    out.color = main_pass_post_lighting_processing(pbr_input, out.color);
    // alpha tells the paint pass how near this is: far land is smooth, and
    // dabs on smooth colour only show their grid
    out.color.a = nearness(dist);
    return out;
}
