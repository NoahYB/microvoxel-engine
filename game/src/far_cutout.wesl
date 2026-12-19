// GPU circular cutout for the distant stepped macro-voxel horizon (`FarHorizon`).
// Discards fragments inside the live micro-voxel ring so `FarHorizon` meshes are
// completely static and never need CPU rebuilds or GPU slab uploads while walking.
// Matches `soft_voxel.wesl` lighting on solid chunks so the ring boundary is seamless.

import bevy_pbr::render::{
    forward_io::{VertexOutput, FragmentOutput},
    pbr_fragment::pbr_input_from_standard_material,
    pbr_functions::{apply_pbr_lighting, main_pass_post_lighting_processing},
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

@fragment
fn fragment(in: VertexOutput, @builtin(front_facing) is_front: bool) -> FragmentOutput {
    let d = in.world_position.xz - far_cutout.ring.xy;
    if dot(d, d) < far_cutout.ring.z {
        discard;
    }
    var pbr = pbr_input_from_standard_material(in, is_front);
    let cozy = far_cutout.light_cozy.w * far_cutout.ring.w;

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
        let bounce = albedo * (far_cutout.warm_fill.rgb * wrap_extra + far_cutout.cool_fill.rgb * (0.35 + 0.65 * shadow_side)) * cozy;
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
