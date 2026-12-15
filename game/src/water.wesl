// The river: dark water rippled downstream, the sky in it, the bed showing
// through at the margins. world.wgsl and the farm's functions are appended.

import bevy_pbr::render::{
    forward_io::{VertexOutput, FragmentOutput},
    pbr_fragment::pbr_input_from_standard_material,
    pbr_functions::{apply_pbr_lighting, main_pass_post_lighting_processing},
    mesh_view_bindings::{view, globals},
};

struct Ripples {
    // the sky, as seen
    horizon: vec4<f32>,
    zenith: vec4<f32>,
}
@group(constants::MATERIAL_BIND_GROUP) @binding(100) var<uniform> water: Ripples;

// the water's surface: slow swirls carried downstream (+z), and finer chop
fn waves(q: vec2<f32>, t: f32) -> f32 {
    let a = fbm(q * vec2<f32>(0.9, 0.35) + vec2<f32>(0.0, -t * 0.45), 3u, 110u);
    let b = vnoise(q * vec2<f32>(3.2, 2.0) + vec2<f32>(t * 0.2, -t * 1.4), 111u);
    let c = vnoise(q * vec2<f32>(7.0, 5.0) + vec2<f32>(-t * 0.5, -t * 2.2), 112u);
    return a * 0.5 + b * 0.25 + c * 0.1;
}

@fragment
fn fragment(in: VertexOutput, @builtin(front_facing) is_front: bool) -> FragmentOutput {
    var pbr = pbr_input_from_standard_material(in, is_front);
    let p = in.world_position.xyz;
    let t = globals.time;
    let dist = distance(p, view.world_position);
    let e = 0.06;
    let h0 = waves(p.xz, t);
    let hx = waves(p.xz + vec2<f32>(e, 0.0), t);
    let hz = waves(p.xz + vec2<f32>(0.0, e), t);
    let k = 0.3 * (1.0 - smoothstep(20.0, 120.0, dist)) + 0.04;
    let nrm = normalize(vec3<f32>(-(hx - h0) / e * k, 1.0, -(hz - h0) / e * k));
    pbr.N = nrm;

    var c = apply_pbr_lighting(pbr).rgb;
    let to_eye = normalize(view.world_position - p);
    let r = reflect(-to_eye, nrm);
    let sky = mix(water.horizon.rgb, water.zenith.rgb, pow(clamp(r.y, 0.0, 1.0), 0.55));
    let fres = 0.02 + 0.98 * pow(1.0 - max(dot(nrm, to_eye), 0.0), 5.0);
    // the green banks darken what the water shows near its edges
    let mid = smoothstep(RIVER_HALF - 0.5, RIVER_HALF - 3.0, river_dist(p.xz));
    let banks = mix(vec3<f32>(0.10, 0.16, 0.07), sky, mix(0.35, 0.85, mid));
    c = mix(c, banks, fres);
    // shallow at the margins: the muddy bed shows through
    let depth = WATER_Y - height(p.xz);
    c = mix(vec3<f32>(0.11, 0.09, 0.06), c, smoothstep(0.0, 0.5, depth));

    var out: FragmentOutput;
    out.color = main_pass_post_lighting_processing(pbr, vec4<f32>(c, 1.0));
    out.color.a = nearness(dist) * 0.6;
    return out;
}
