// Leaves: thousands of small folded cards round each clump of the oak's
// crown, the way the meadow is thousands of blades. Lit by Bevy (with light
// passing through them), swayed here by the same wind as the grass: the
// crown's limbs rock slowly in the gusts, and each leaf flutters on its own.
// world.wgsl and the farm's generated functions are appended to this file.
//
// uv.x: how freely the leaf moves; uv.y: its phase, +2 away from its stem.

import bevy_pbr::render::{
    forward_io::{Vertex, VertexOutput, FragmentOutput, decompress_vertex},
    mesh_functions,
    view_transformations::position_world_to_clip,
    pbr_fragment::pbr_input_from_standard_material,
    pbr_functions::{apply_pbr_lighting, main_pass_post_lighting_processing},
    mesh_view_bindings::{view, globals},
};

struct Leafy {
    wind: vec4<f32>,
    sun: vec4<f32>,
}
@group(constants::MATERIAL_BIND_GROUP) @binding(100) var<uniform> leafy: Leafy;

@vertex
fn vertex(v: Vertex) -> VertexOutput {
    var out: VertexOutput;
    let vert = decompress_vertex(v, v.instance_index);
    let world_from_local = mesh_functions::get_world_from_local(v.instance_index);
    var wp = mesh_functions::mesh_position_local_to_world(world_from_local, vec4<f32>(vert.position, 1.0));
    let n = mesh_functions::mesh_normal_local_to_world(vert.normal, v.instance_index);

    let flex = vert.uv.x;
    let far_end = step(1.5, vert.uv.y);
    let phase = fract(vert.uv.y) * 6.2831853;
    let t = globals.time;
    // the gusts rolling across, as over the meadow, rock the limbs slowly
    let wave = dot(wp.xz, leafy.wind.xy) * 0.22 - t * 1.3;
    let gust = 0.5 + 0.5 * sin(wave) * sin(wave * 0.43 + 1.7);
    let push = leafy.wind.z * (0.25 + leafy.wind.w * gust);
    let wind_dir = vec3<f32>(leafy.wind.x, 0.0, leafy.wind.y);
    let rock = sin(t * 0.9 + wp.x * 0.15 + wp.z * 0.11) * 0.5 + 0.5;
    wp = vec4<f32>(wp.xyz + wind_dir * push * (0.1 + 0.12 * rock) * flex, wp.w);
    // and each leaf flutters on its stem, harder in a gust
    let flutter = sin(t * (5.0 + 3.0 * fract(phase * 1.7)) + phase) * (0.03 + 0.06 * push) * flex;
    wp = vec4<f32>(wp.xyz + n * flutter * far_end + vec3<f32>(0.0, 0.5 * flutter, 0.0) * far_end, wp.w);

    out.world_position = wp;
    out.position = position_world_to_clip(wp.xyz);
    out.world_normal = n;
    out.uv = vert.uv;
    out.color = vert.color;
@if(VERTEX_OUTPUT_INSTANCE_INDEX)
    out.instance_index = v.instance_index;
    return out;
}

@fragment
fn fragment(in: VertexOutput, @builtin(front_facing) is_front: bool) -> FragmentOutput {
    var pbr = pbr_input_from_standard_material(in, is_front);
    let p = in.world_position.xyz;
    let dist = distance(p, view.world_position);
    var c = pbr.material.base_color.rgb;
    // fine variation leaf to leaf, fading out before it would shimmer
    let fade = 1.0 - smoothstep(14.0, 50.0, dist);
    c *= 1.0 + 0.15 * fade * (vnoise(p.xz * 3.0 + vec2<f32>(p.y * 2.3, 0.0), 131u));
    // the crown's sunny side warm and yellow, its far side cool and blue
    let to_sun = normalize(leafy.sun.xyz);
    let n = normalize(in.world_normal);
    let sunny = smoothstep(-0.3, 0.8, dot(n, to_sun));
    c *= mix(vec3<f32>(0.86, 0.96, 1.14), vec3<f32>(1.14, 1.04, 0.72), sunny);
    pbr.material.base_color = vec4<f32>(c, 1.0);
    var out: FragmentOutput;
    out.color = apply_pbr_lighting(pbr);
    // looking toward the sun through the crown's edge, leaves glow
    let to_eye = normalize(view.world_position - p);
    let against = pow(max(dot(-to_eye, to_sun), 0.0), 3.0);
    let edge = 1.0 - abs(dot(n, to_eye));
    out.color = vec4<f32>(out.color.rgb * (vec3<f32>(1.0) + against * (0.35 + 0.65 * edge) * vec3<f32>(1.5, 1.4, 0.5)), out.color.a);
    out.color = main_pass_post_lighting_processing(pbr, out.color);
    out.color.a = nearness(dist);
    return out;
}
