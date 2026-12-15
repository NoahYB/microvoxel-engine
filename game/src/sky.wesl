// A clear afternoon sky: deep blue overhead, paling to the haze at the
// horizon, a warm glow round the sun, and fair-weather cumulus drifting
// across, lit gold-white on the sun's side and blue-grey beneath. The values
// are as seen (after exposure), like the fog's. The sky writes alpha 0, which
// tells the paint pass where it is. world.wgsl is appended.

import bevy_pbr::render::{
    forward_io::VertexOutput,
    mesh_view_bindings::{view, globals},
};

struct Sky {
    sun: vec4<f32>,
    horizon: vec4<f32>,
    zenith: vec4<f32>,
}
@group(constants::MATERIAL_BIND_GROUP) @binding(0) var<uniform> sky: Sky;

fn clouds_at(uv: vec2<f32>) -> f32 {
    // big soft masses, broken up at their edges
    let base = fbm(uv * 0.55, 4u, 90u);
    let detail = fbm(uv * 2.3 + vec2<f32>(4.0, 1.0), 3u, 95u);
    return base + 0.25 * detail;
}

@fragment
fn fragment(in: VertexOutput) -> @location(0) vec4<f32> {
    let d = normalize(in.world_position.xyz - view.world_position);
    let to_sun = sky.sun.xyz;
    let up = max(d.y, 0.0);

    var c = mix(sky.horizon.rgb, sky.zenith.rgb, pow(smoothstep(0.0, 1.0, up), 0.55));
    // the sun's glow, warm, and the disc
    let cs = max(dot(d, to_sun), 0.0);
    c += vec3<f32>(1.0, 0.85, 0.6) * (0.25 * pow(cs, 8.0) + 0.6 * pow(cs, 64.0));
    // the disc far brighter than anything else, so it blooms
    c = mix(c, vec3<f32>(90.0, 84.0, 75.0), smoothstep(0.9993, 0.9996, cs));
    c += vec3<f32>(1.0, 0.9, 0.7) * 3.0 * pow(cs, 900.0);

    // clouds on a flat layer overhead, drifting slowly
    if d.y > 0.0 {
        let uv = d.xz / (d.y + 0.06) * 1.6 + vec2<f32>(globals.time * 0.004, globals.time * 0.0015);
        let n = clouds_at(uv);
        let cover = smoothstep(0.12, 0.42, n) * smoothstep(0.0, 0.1, d.y);
        // lit from the sun's side: denser toward the sun means shadowed
        let toward = normalize(to_sun.xz + 1e-4) * 0.12;
        let shade = clamp(0.55 + (n - clouds_at(uv + toward)) * 4.0, 0.0, 1.0);
        let lit = mix(vec3<f32>(0.58, 0.66, 0.82), vec3<f32>(1.08, 1.04, 0.98), shade);
        // thinner, hazier clouds low down
        let far = mix(sky.horizon.rgb, lit, smoothstep(0.0, 0.25, d.y));
        c = mix(c, far + vec3<f32>(1.0, 0.8, 0.5) * 0.3 * pow(cs, 6.0), cover * 0.95);
    } else {
        c = sky.horizon.rgb;
    }
    // alpha 0 marks the sky, so the paint pass can leave it smooth
    return vec4<f32>(c, 0.0);
}
