// Soft cozy shading for micro-voxel chunks and distant horizon chunks.
// Adds wrapped sun diffuse, gentle side-face normal rounding, subtle organic
// surface undulation, and warm/cool storybook hemisphere fill while keeping
// Bevy's cascaded shadows, point lights, fog, and Early-Z intact.

import bevy_pbr::render::{
    forward_io::{VertexOutput, FragmentOutput},
    pbr_fragment::pbr_input_from_standard_material,
    pbr_functions::{apply_pbr_lighting, main_pass_post_lighting_processing},
    mesh_view_bindings as view_bindings,
    mesh_view_bindings::view,
    shadow_sampling::sample_shadow_map_hardware,
    shadows::{get_cascade_index, world_to_directional_light_local},
    utils::interleaved_gradient_noise,
};

struct SoftVoxel {
    // xyz: direction toward active directional light (sun/moon), w: cozy softness (0..1)
    light_cozy: vec4<f32>,
    // rgb: linear warm wrap-bounce luminance, w: night factor (0..1)
    warm_fill: vec4<f32>,
    // rgb: linear soft sky/shadow hemisphere bounce luminance, w: unused
    cool_fill: vec4<f32>,
}

@group(constants::MATERIAL_BIND_GROUP) @binding(100) var<uniform> soft: SoftVoxel;

// How dark a full shadow gets: a little of the sun always scatters in, so a
// shadow stays in the colour of the thing it falls on.
const SHADOW_FILL: f32 = 0.14;
// Shadow edge half-widths in metres: right at the foot of a thing, and at most.
const EDGE_NEAR: f32 = 0.07;
const EDGE_FAR: f32 = 0.85;
// How fast an edge widens with the distance to whatever casts it.
const EDGE_SPREAD: f32 = 0.13;
// The search for casters reaches this far around a point.
const SEARCH: f32 = 0.5;

// Sun or moon light reaching a point, 0..1, with edges that soften the further
// the shadow has fallen. Samples lie in the plane of the surface, so wide edges
// don't make it shade itself.
fn soft_sun(p: vec3<f32>, n: vec3<f32>, frag: vec2<f32>) -> f32 {
    if view_bindings::lights.n_directional_lights == 0u {
        return 1.0;
    }
    let light = &view_bindings::lights.directional_lights[0];
    let view_z = (view.view_from_world * vec4<f32>(p, 1.0)).z;
    let c = get_cascade_index(0u, view_z);
    if c >= (*light).num_cascades {
        return 1.0;
    }
    let l = (*light).direction_to_light.xyz;
    let layer = i32((*light).depth_texture_base_index + c);
    let texel = (*light).cascades[c].texel_size;
    let at = p + n * ((*light).shadow_normal_bias * texel + 0.01) + l * ((*light).shadow_depth_bias + texel);
    let up = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(n.y) > 0.7);
    let tx = normalize(cross(up, n));
    let ty = cross(n, tx);
    let size = vec2<f32>(textureDimensions(view_bindings::directional_shadow_textures));
    // stored depth per metre along the light
    let m = (*light).cascades[c].clip_from_world;
    let per_m = max(abs(dot(vec3<f32>(m[0].z, m[1].z, m[2].z), l)), 1e-6);
    let spin = interleaved_gradient_noise(frag, 1u) * 6.2831853;

    // how far away is whatever stands in the light?
    var gap = 0.0;
    var hits = 0.0;
    for (var i = 0; i < 8; i += 1) {
        let r = sqrt((f32(i) + 0.5) / 8.0) * SEARCH;
        let a = f32(i) * 2.3999632 + spin;
        let q = world_to_directional_light_local(0u, c, vec4<f32>(at + (tx * cos(a) + ty * sin(a)) * r, 1.0));
        if q.w > 0.0 {
            let d = textureLoad(view_bindings::directional_shadow_textures, vec2<i32>(q.xy * size), layer, 0);
            if d > q.z {
                gap += (d - q.z) / per_m;
                hits += 1.0;
            }
        }
    }
    if hits < 0.5 {
        return 1.0;
    }
    let edge = clamp(EDGE_NEAR + gap / hits * EDGE_SPREAD, max(EDGE_NEAR, texel * 1.5), EDGE_FAR);

    var sum = 0.0;
    for (var i = 0; i < 16; i += 1) {
        let r = sqrt((f32(i) + 0.5) / 16.0) * edge;
        let a = f32(i) * 2.3999632 + spin;
        let q = world_to_directional_light_local(0u, c, vec4<f32>(at + (tx * cos(a) + ty * sin(a)) * r, 1.0));
        sum += select(1.0, sample_shadow_map_hardware(q.xy, q.z, layer), q.w > 0.0);
    }
    // shadows fade out before the last cascade ends
    let last = (*light).cascades[(*light).num_cascades - 1u].far_bound;
    let lit = mix(sum / 16.0, 1.0, smoothstep(last * 0.75, last * 0.98, -view_z));
    return mix(SHADOW_FILL, 1.0, smoothstep(0.0, 1.0, lit));
}

@fragment
fn fragment(in: VertexOutput, @builtin(front_facing) is_front: bool) -> FragmentOutput {
    var pbr = pbr_input_from_standard_material(in, is_front);
    let cozy = soft.light_cozy.w;

    if cozy > 0.001 {
        let p = in.world_position.xyz;
        let raw_n = normalize(pbr.N);
        let dp = p - view.world_position;
        let dist2 = dot(dp, dp);

        // 1. Gently round 90-degree vertical voxel faces slightly upward so light rolls
        //    over edges (fences, grass tufts, riverbanks, roof eaves) instead of snapping.
        let side_w = (1.0 - abs(raw_n.y)) * 0.28 * cozy;
        // 2. Whisper-subtle organic normal undulation (cheap triangle wave, near-only).
        var organic = vec3<f32>(0.0);
        if dist2 < 4624.0 {
            let near_fade = 1.0 - smoothstep(324.0, 4624.0, dist2);
            let q = vec3<f32>(
                p.x * 0.59 + p.z * 0.46 + p.y * 0.68,
                p.z * 0.53 - p.x * 0.40 + p.y * 0.49,
                p.y * 0.65 + p.x * 0.33 - p.z * 0.56,
            );
            let tri = abs(fract(q) * 2.0 - 1.0) * 2.0 - 1.0;
            organic = vec3<f32>(tri.x, tri.y * 0.5, tri.z) * (0.055 * cozy * near_fade);
        }
        pbr.N = normalize(raw_n + vec3<f32>(0.0, side_w, 0.0) + organic);

        // Use our own soft shadow in place of Bevy's: a huge normal offset puts its
        // lookup outside the shadow map (fully lit), then the factor scales the sun.
        let sun_seen = soft_sun(p, raw_n, in.position.xy);
        pbr.directional_shadow_factor = sun_seen;
        pbr.world_normal = normalize(soft.light_cozy.xyz) * 1.0e6;
        var lit = apply_pbr_lighting(pbr);

        // 3. Wrapped diffuse sun bounce: lifts harsh 90-degree & grazing side faces
        //    without blowing out already-sunlit tops or washing out flat ground shadows.
        let sun_dir = normalize(soft.light_cozy.xyz);
        let ndotl = dot(raw_n, sun_dir);
        let hard = max(ndotl, 0.0);
        let wrap = clamp((ndotl + 0.65) / 1.65, 0.0, 1.0);
        let wrap_extra = max(wrap * wrap - hard, 0.0);

        // 4. Soft storybook hemisphere fill: warm meadow bounce from below, airy tint on shaded sides.
        let albedo = pbr.material.base_color.rgb;
        let shadow_side = smoothstep(0.35, -0.55, ndotl);
        let bounce = albedo * (soft.warm_fill.rgb * wrap_extra + soft.cool_fill.rgb * (0.35 + 0.65 * shadow_side)) * cozy;
        lit = vec4<f32>(lit.rgb + bounce, lit.a);

        var out: FragmentOutput;
        out.color = main_pass_post_lighting_processing(pbr, lit);
        return out;
    }

    var out: FragmentOutput;
    out.color = apply_pbr_lighting(pbr);
    out.color = main_pass_post_lighting_processing(pbr, out.color);
    return out;
}
