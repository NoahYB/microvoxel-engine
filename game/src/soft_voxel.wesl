// Soft cozy shading for micro-voxel chunks and distant horizon chunks.
// Adds wrapped sun diffuse, gentle side-face normal rounding, subtle organic
// surface undulation, and warm/cool storybook hemisphere fill while keeping
// Bevy's cascaded shadows, point lights, fog, and Early-Z intact.

import bevy_pbr::render::{
    forward_io::{VertexOutput, FragmentOutput},
    pbr_fragment::pbr_input_from_standard_material,
    pbr_functions::{apply_pbr_lighting, main_pass_post_lighting_processing},
    mesh_view_bindings::view,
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
