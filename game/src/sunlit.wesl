// Bevy's standard lighting, plus the sun's red rim.
//
// Real materials let light in a little before scattering it out again, and
// red goes deepest; that's why the terminator of a lit form glows warm. Here
// the sun's diffuse light is wrapped past the edge of the lit side, by a
// different amount per colour (red furthest, blue hardly at all), and only
// the extra beyond Bevy's own lighting is added, in the sun's shadow-tested
// light. Facing the sun: unchanged. Turning away: a band of red-orange before
// the lavender shadow takes over.

import bevy_pbr::render::{
    forward_io::{VertexOutput, FragmentOutput},
    pbr_fragment::pbr_input_from_standard_material,
    pbr_functions::{alpha_discard, apply_pbr_lighting, main_pass_post_lighting_processing},
    mesh_view_bindings::{view, lights},
    shadows::fetch_directional_shadow,
};

struct Sunlit {
    // toward the sun, and the rim's strength
    sun: vec4<f32>,
}
@group(constants::MATERIAL_BIND_GROUP) @binding(100) var<uniform> sunlit: Sunlit;

// how far past the edge each colour wraps
const WRAP = vec3<f32>(0.55, 0.24, 0.06);

@fragment
fn fragment(in: VertexOutput, @builtin(front_facing) is_front: bool) -> FragmentOutput {
    var pbr_input = pbr_input_from_standard_material(in, is_front);
    pbr_input.material.base_color = alpha_discard(pbr_input.material.flags, pbr_input.material.alpha_cutoff, pbr_input.material.base_color);
    var out: FragmentOutput;
    out.color = apply_pbr_lighting(pbr_input);

    // find the sun among the directional lights
    var sun_id = 0u;
    var best = -2.0;
    for (var i = 0u; i < lights.n_directional_lights; i++) {
        let d = dot(lights.directional_lights[i].direction_to_light, sunlit.sun.xyz);
        if d > best {
            best = d;
            sun_id = i;
        }
    }
    let sun = &lights.directional_lights[sun_id];
    let n = pbr_input.N;
    let ndl = dot(n, (*sun).direction_to_light);
    let wrapped = clamp((vec3<f32>(ndl) + WRAP) / (vec3<f32>(1.0) + WRAP), vec3<f32>(0.0), vec3<f32>(1.0));
    // only the band beyond the plain lit side, fading back out deep in shade
    let band = max(wrapped - vec3<f32>(max(ndl, 0.0)), vec3<f32>(0.0));
    let view_z = dot(vec4<f32>(view.view_from_world[0].z, view.view_from_world[1].z, view.view_from_world[2].z, view.view_from_world[3].z), pbr_input.world_position);
    // In the houses' cast shadows there's no sun to glow. (A wall turned
    // fully away is in its own shadow too, so the band lives where sunlight
    // rakes across a surface: the ground under a low sun, and every bump and
    // stone edge on a wall the light skims.)
    let shadow = fetch_directional_shadow(sun_id, pbr_input.world_position, pbr_input.world_normal, view_z, pbr_input.frag_coord.xy);
    let albedo = pbr_input.material.base_color.rgb;
    out.color = vec4<f32>(
        out.color.rgb + (*sun).color.rgb * view.exposure * albedo * band * shadow * sunlit.sun.w * 0.318,
        out.color.a,
    );

    out.color = main_pass_post_lighting_processing(pbr_input, out.color);
    return out;
}
