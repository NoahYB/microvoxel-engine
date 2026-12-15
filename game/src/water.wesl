// The river: water flowing down its bends, faster in mid-stream.
//
// The surface is a ripple field carried along the river's own direction
// (flow mapping): two copies of it slide downstream half a cycle apart and
// cross-fade, so ripples travel without ever stretching out. Ripples are
// long across the flow and short along it, with fine chop on top, and boils
// where the current wells up. The water itself is a clear blue-green, deeper
// in the channel and shallow and sandy at the margins, with foam lines where
// the current drags against the banks, and the sky and the sun in it.
// world.wgsl and the farm's functions are appended.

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

// downstream (+z), along the river's bends
fn flow_dir(p: vec2<f32>) -> vec2<f32> {
    let dxdz = 5.0 / 37.0 * cos(p.y / 37.0) + 2.5 / 13.0 * cos(p.y / 13.0 + 1.0);
    return normalize(vec2<f32>(dxdz, 1.0));
}

// the ripple heights in the flow's own frame: q.x across, q.y along
fn ripples(q: vec2<f32>) -> f32 {
    let swell = fbm(q * vec2<f32>(0.55, 1.3), 3u, 110u);
    let chop = vnoise(q * vec2<f32>(3.0, 5.5), 111u);
    let fine = vnoise(q * vec2<f32>(9.0, 13.0), 112u);
    // boils: soft round upwellings
    let boil = pow(1.0 - abs(vnoise(q * 0.45 + vec2<f32>(7.0, 3.0), 113u)), 6.0);
    return swell * 0.5 + chop * 0.22 + fine * 0.07 + boil * 0.35;
}

// the slope of the surface at p, with the field carried `shift` metres downstream
fn slope(p: vec2<f32>, dir: vec2<f32>, shift: f32, seed_off: vec2<f32>) -> vec2<f32> {
    let side = vec2<f32>(-dir.y, dir.x);
    let to_q = mat2x2<f32>(side.x, dir.x, side.y, dir.y);
    let q = to_q * p - vec2<f32>(0.0, shift) + seed_off;
    let e = 0.05;
    let h = ripples(q);
    // gradients in the flow frame, turned back into the world
    let gx = (ripples(q + vec2<f32>(e, 0.0)) - h) / e;
    let gy = (ripples(q + vec2<f32>(0.0, e)) - h) / e;
    return side * gx + dir * gy;
}

@fragment
fn fragment(in: VertexOutput, @builtin(front_facing) is_front: bool) -> FragmentOutput {
    var pbr = pbr_input_from_standard_material(in, is_front);
    let p = in.world_position.xyz;
    let t = globals.time;
    let dist = distance(p, view.world_position);

    let rd = river_dist(p.xz);
    let across = clamp(rd / RIVER_HALF, 0.0, 1.0);
    let dir = flow_dir(p.xz);
    // faster in the middle, slack at the edges
    let speed = mix(1.1, 0.25, across * across);

    // two phases half a cycle apart, each sliding then jumping back while hidden
    let cycle = 2.0;
    let ph0 = fract(t / cycle);
    let ph1 = fract(t / cycle + 0.5);
    let g0 = slope(p.xz, dir, ph0 * cycle * speed, vec2<f32>(0.0));
    let g1 = slope(p.xz, dir, ph1 * cycle * speed, vec2<f32>(13.7, 5.3));
    let w = abs(ph0 - 0.5) * 2.0;
    let g = mix(g0, g1, w);

    // flatter far off, where the ripples would only shimmer
    let k = 0.22 * (1.0 - smoothstep(15.0, 90.0, dist)) + 0.03;
    let nrm = normalize(vec3<f32>(-g.x * k, 1.0, -g.y * k));
    pbr.N = nrm;

    // the water's body: clear blue-green, sandy where it's shallow
    let depth = WATER_Y - height(p.xz);
    let deep_col = srgb(vec3<f32>(0.20, 0.46, 0.58));
    let shallow_col = srgb(vec3<f32>(0.42, 0.58, 0.50));
    pbr.material.base_color = vec4<f32>(mix(shallow_col, deep_col, smoothstep(0.1, 0.8, depth)), 1.0);
    var c = apply_pbr_lighting(pbr).rgb * 0.75;

    // the sky in it, brighter at a glance
    let to_eye = normalize(view.world_position - p);
    let r = reflect(-to_eye, nrm);
    let sky = mix(water.horizon.rgb, water.zenith.rgb, pow(clamp(r.y, 0.0, 1.0), 0.6));
    let fres = 0.03 + 0.97 * pow(1.0 - max(dot(nrm, to_eye), 0.0), 5.0);
    // the green banks fill the reflection near the edges
    let banks = mix(vec3<f32>(0.16, 0.24, 0.12), sky, mix(0.55, 1.0, 1.0 - across));
    c = mix(c, banks, clamp(fres * 1.2, 0.0, 1.0));

    // foam: streaks drawn out along the flow where the current drags at the banks
    let side = vec2<f32>(-dir.y, dir.x);
    let fq = vec2<f32>(dot(p.xz, side) * 3.0, dot(p.xz, dir) * 0.7 - t * speed * 0.7);
    let streaks = smoothstep(0.35, 0.7, vnoise(fq, 114u) * 0.5 + 0.5 + 0.3 * vnoise(fq * 3.0, 115u));
    let foam = streaks * smoothstep(0.6, 0.95, across) * (1.0 - smoothstep(0.0, 0.25, depth - 0.15));
    c = mix(c, vec3<f32>(0.85, 0.9, 0.9), foam * 0.6);

    // and at the very edge, the bed shows through
    c = mix(srgb(vec3<f32>(0.30, 0.27, 0.18)) * 0.6, c, smoothstep(0.0, 0.3, depth));

    var out: FragmentOutput;
    out.color = main_pass_post_lighting_processing(pbr, vec4<f32>(c, 1.0));
    out.color.a = nearness(dist) * 0.6;
    return out;
}
