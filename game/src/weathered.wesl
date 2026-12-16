// Weathered surfaces: Bevy's standard lighting over colours painted per kind
// of surface, so plain boxes read as plaster, boards, slates and tin. Every
// kind takes the weather the same way: streaks washed down from above, damp
// rising green from the ground.
// world.wgsl and the farm's generated functions are appended to this file.

import bevy_pbr::render::{
    forward_io::{VertexOutput, FragmentOutput},
    pbr_fragment::pbr_input_from_standard_material,
    pbr_functions::{apply_pbr_lighting, main_pass_post_lighting_processing},
    mesh_view_bindings::view,
};

struct Wear {
    // the kind of surface (x): see farm.rs
    kind: vec4<f32>,
}
@group(constants::MATERIAL_BIND_GROUP) @binding(100) var<uniform> wear: Wear;

// Boards: a tone per board, a grain along it and dark seams between.
// `w` runs across the boards, `l` along them.
fn boards(w: f32, l: f32, width: f32, seed: u32, fade: f32) -> f32 {
    let x = w / width;
    let id = floor(x);
    let t = fract(x);
    let tone = 0.72 + 0.5 * hash2(vec2<i32>(i32(id), 3), seed);
    let seam = smoothstep(0.0, 0.08, t) * smoothstep(1.0, 0.92, t);
    let grain = vnoise(vec2<f32>(l * 0.8 + id * 7.0, x * 7.0), seed + 1u);
    return tone * (0.88 + 0.14 * grain) * mix(1.0, mix(0.3, 1.0, seam), fade);
}

// Coursed masonry: a tone per stone (x) and how much is mortar (y).
fn masonry(u: f32, v: f32, w: f32, h: f32, seed: u32) -> vec2<f32> {
    let row = floor(v / h);
    let x = u / w + fract(row * 0.5);
    let col = floor(x);
    let fu = fract(x);
    let fv = fract(v / h);
    let edge = min(min(fu, 1.0 - fu) * w, min(fv, 1.0 - fv) * h);
    let mortar = 1.0 - smoothstep(0.008, 0.022, edge);
    return vec2<f32>(hash2(vec2<i32>(i32(col), i32(row)), seed), mortar);
}

@fragment
fn fragment(in: VertexOutput, @builtin(front_facing) is_front: bool) -> FragmentOutput {
    var pbr = pbr_input_from_standard_material(in, is_front);
    let kind = i32(wear.kind.x + 0.5);
    // SHADOW_ONLY: cast a shadow (drawn without this shader), never seen
    if kind == 12 {
        discard;
    }
    let p = in.world_position.xyz;
    let n = normalize(in.world_normal);
    let an = abs(n);
    let dist = distance(p, view.world_position);
    // fine detail fades out before it would shimmer
    let fade = 1.0 - smoothstep(14.0, 50.0, dist);
    var c = pbr.material.base_color.rgb;
    var rough = 0.9;

    // across the surface horizontally (u), and up it (v)
    var u = p.x;
    if an.x > an.z {
        u = p.z;
    }
    let v = p.y;
    let level = an.y > 0.8;

    // weather: streaks run down from above, damp rises from the ground
    let streak = smoothstep(0.05, 0.8, vnoise(vec2<f32>(u * 2.6, p.y * 0.16), 86u));
    let above = p.y - height(p.xz);
    let rise = 0.6 + 0.8 * (vnoise(vec2<f32>(u * 1.1, 0.5), 85u) * 0.5 + 0.5);
    let damp = 1.0 - smoothstep(0.0, rise, above);
    let green = vec3<f32>(0.48, 0.60, 0.34);

    if kind == 0 {
        // PLASTER, gone in patches to the rubble stone beneath
        let mottle = fbm(vec2<f32>(u, v) * 2.2, 3u, 81u);
        c *= 0.9 + 0.16 * mottle;
        let fall = fbm(vec2<f32>(u, v) * 0.55 + vec2<f32>(3.0, 1.0), 3u, 82u) + 0.08 * vnoise(vec2<f32>(u, v) * 6.0, 83u);
        let bare = smoothstep(0.33, 0.36, fall);
        let m = masonry(u, v, 0.34, 0.2, 84u);
        let stone = srgb(vec3<f32>(0.52, 0.47, 0.40)) * (0.72 + 0.5 * m.x) * mix(1.0, 0.5, m.y * fade);
        let lip = smoothstep(0.29, 0.33, fall) * (1.0 - bare);
        c = mix(c * (1.0 - 0.35 * lip), stone, bare);
        c *= 1.0 - 0.3 * streak;
        c = mix(c, c * green, damp * 0.9);
        rough = 0.95;
    } else if kind == 1 || kind == 2 {
        // WOOD: boards laid level (1), or standing (2); floors run along x
        var across = v;
        var along = u;
        if level {
            across = p.z;
            along = p.x;
        } else if kind == 2 {
            across = u;
            along = v;
        }
        let width = select(0.2, 0.27, kind == 2);
        c *= boards(across, along, width, 87u + u32(kind), fade);
        if level {
            // floorboards: rot and grime in patches
            c *= 1.0 - 0.35 * smoothstep(0.15, 0.5, fbm(p.xz * 0.6, 3u, 88u));
        } else {
            c *= 1.0 - 0.25 * streak;
            c = mix(c, c * green, damp * 0.8);
        }
        rough = 0.9;
    } else if kind == 3 || kind == 6 {
        // roofs: r runs along the ridge, across the slope
        var r = p.x;
        var rdir = vec3<f32>(1.0, 0.0, 0.0);
        if an.x > an.z {
            r = p.z;
            rdir = vec3<f32>(0.0, 0.0, 1.0);
        }
        if kind == 3 {
            // METAL: corrugated tin, rusting in runs down the slope
            let phase = r * 6.2831853 / 0.14;
            pbr.N = normalize(pbr.N + rdir * cos(phase) * 0.35 * fade);
            c *= 0.92 + 0.08 * sin(phase) * fade;
            let rn = fbm(vec2<f32>(r * 0.9, p.y * 2.2), 3u, 89u) + 0.35 * vnoise(vec2<f32>(r * 7.0, p.y * 0.8), 90u);
            let rust = smoothstep(-0.1, 0.3, rn);
            let rc = mix(srgb(vec3<f32>(0.55, 0.26, 0.09)), srgb(vec3<f32>(0.30, 0.14, 0.07)), vnoise(vec2<f32>(r, p.y) * 3.0, 91u) * 0.5 + 0.5);
            c = mix(c, rc, rust);
            rough = mix(0.45, 0.9, rust);
        } else {
            // SLATE: overlapping courses, a few gone, moss in the gaps
            let row_h = 0.13;
            let row = floor(p.y / row_h);
            let x = r / 0.3 + fract(row * 0.5);
            let id = vec2<i32>(i32(floor(x)), i32(row));
            let fu = fract(x);
            let fv = fract(p.y / row_h);
            let tone = 0.78 + 0.45 * hash2(id, 92u);
            let gap = smoothstep(0.0, 0.05, fu) * smoothstep(1.0, 0.95, fu) * smoothstep(0.0, 0.18, fv);
            c *= tone * mix(1.0, mix(0.35, 1.0, gap), fade);
            if hash2(id, 93u) > 0.985 {
                c *= 0.25;
            }
            let moss = smoothstep(0.05, 0.4, fbm(vec2<f32>(r, p.y) * 0.7, 3u, 94u) + 0.3 * hash2(id, 95u));
            c = mix(c, srgb(vec3<f32>(0.40, 0.48, 0.14)) * (0.8 + 0.4 * hash2(id, 96u)), moss * 0.8);
            rough = 0.75;
        }
    } else if kind == 4 {
        // PAINTED wood: white paint flaking off grey boards
        let q = vec2<f32>(p.x + p.z * 0.71, p.y + (p.x - p.z) * 0.37);
        let peel = smoothstep(0.3, 0.38, fbm(q * 3.0, 3u, 97u) + 0.15 * vnoise(q * 14.0, 103u));
        let wood = srgb(vec3<f32>(0.52, 0.47, 0.40)) * (0.8 + 0.3 * vnoise(q * vec2<f32>(2.0, 30.0), 98u));
        c = mix(c, wood, peel);
        c *= 1.0 - 0.22 * streak;
        c = mix(c, c * green, damp * 0.9);
        rough = mix(0.6, 0.9, peel);
    } else if kind == 5 {
        // BLOCK: cinder blocks, stained
        let m = masonry(u, v, 0.4, 0.2, 99u);
        c *= (0.85 + 0.25 * m.x) * (0.95 + 0.1 * vnoise(vec2<f32>(u, v) * 9.0, 100u));
        c = mix(c, c * 1.12, m.y * fade);
        c *= 1.0 - 0.35 * streak;
        c = mix(c, c * green, damp);
    } else if kind == 7 {
        // STONE: rough coursed stone, moss on its tops
        let m = masonry(u, v, 0.38, 0.22, 101u);
        c *= (0.65 + 0.6 * m.x) * mix(1.0, 0.45, m.y * fade);
        c = mix(c, c * green, damp);
        if n.y > 0.6 {
            c = mix(c, srgb(vec3<f32>(0.35, 0.42, 0.15)), 0.5 * smoothstep(0.0, 0.4, fbm(p.xz * 2.0, 2u, 102u)));
        }
    } else if kind == 9 {
        // BARK: seamless cylindrical-along-branch painterly bark in 4 species styles
        // (0: furrowed, 1: smooth beech/apple, 2: plated pine/poplar, 3: ringed birch)
        // Contrast values are authored in linear space so fissures & plates read crisply after tonemapping.
        var style = 0;
        var along = p.y;
@if(VERTEX_UVS_A)
        {
            style = i32(in.uv.x + 0.5);
            along = in.uv.y;
        }
        let w = n * n;
        let uv_x = vec2<f32>(p.z, along);
        let uv_z = vec2<f32>(p.x, along);
        let uv_y = vec2<f32>(p.x + p.z * 0.71, along);
        // Circumferential tangent around trunk for raking bark normal relief
        let tang = normalize(vec3<f32>(-n.z, 0.0, n.x) + vec3<f32>(0.0001, 0.0, 0.0));
        let bark_fade = 1.0 - smoothstep(18.0, 65.0, dist);

        if style == 1 {
            // SMOOTH (beech, apple): sculptural satin elephant-skin bark, broad painterly mottling, horizontal rings & pale lichen
            let m = w.x * fbm(uv_x * vec2<f32>(2.4, 1.3), 3u, 110u)
                + w.z * fbm(uv_z * vec2<f32>(2.4, 1.3), 3u, 111u)
                + w.y * fbm(uv_y * vec2<f32>(2.4, 1.3), 3u, 112u);
            let ring = w.x * vnoise(uv_x * vec2<f32>(1.2, 8.5), 113u)
                + w.z * vnoise(uv_z * vec2<f32>(1.2, 8.5), 113u)
                + w.y * vnoise(uv_y * vec2<f32>(1.2, 8.5), 113u);
            let band = smoothstep(0.35, 0.78, abs(ring));
            c *= mix(1.0, (0.84 + 0.42 * (m * 0.5 + 0.5)) * mix(0.76, 1.06, band), bark_fade);
            pbr.N = normalize(pbr.N + 0.14 * bark_fade * (tang * m + vec3<f32>(0.0, ring * 0.45, 0.0)));
            let lichen = smoothstep(0.24, 0.58, fbm(vec2<f32>(p.x + p.y * 0.5, p.z - p.y * 0.4) * 1.4, 3u, 114u));
            c = mix(c, srgb(vec3<f32>(0.74, 0.76, 0.65)), lichen * 0.42);
            rough = 0.82;
        } else if style == 2 {
            // PLATED (Scots pine, poplar): distinct flaky bark plates separated by deep dark fissures
            let f1 = w.x * vnoise(uv_x * vec2<f32>(8.5, 1.9), 110u)
                + w.z * vnoise(uv_z * vec2<f32>(8.5, 1.9), 111u)
                + w.y * vnoise(uv_y * vec2<f32>(8.5, 1.9), 112u);
            let f2 = w.x * vnoise(uv_x * vec2<f32>(15.0, 3.8) + vec2<f32>(2.7, 1.1), 113u)
                + w.z * vnoise(uv_z * vec2<f32>(15.0, 3.8) + vec2<f32>(2.7, 1.1), 113u)
                + w.y * vnoise(uv_y * vec2<f32>(15.0, 3.8) + vec2<f32>(2.7, 1.1), 113u);
            let hcrack = w.x * vnoise(uv_x * vec2<f32>(3.2, 5.2), 118u)
                + w.z * vnoise(uv_z * vec2<f32>(3.2, 5.2), 118u)
                + w.y * vnoise(uv_y * vec2<f32>(3.2, 5.2), 118u);
            // Narrow dark cracks where noise crosses zero; broad warm plates in between
            let v_plate = smoothstep(0.06, 0.34, abs(f1 + 0.32 * f2));
            let h_plate = smoothstep(0.04, 0.22, abs(hcrack));
            let plate = v_plate * (0.45 + 0.55 * h_plate);
            let tone = 0.85 + 0.35 * (f1 * 0.5 + 0.5);
            c *= mix(1.0, mix(0.28, 1.28, plate) * tone, bark_fade);
            pbr.N = normalize(pbr.N + 0.42 * bark_fade * tang * (f1 + 0.5 * f2));
            rough = 0.94;
        } else if style == 3 {
            // BIRCH: luminous papery ivory bark with crisp dark horizontal lenticels, peeling bands & base fissures
            let paper = w.x * fbm(uv_x * vec2<f32>(2.2, 3.0), 2u, 110u)
                + w.z * fbm(uv_z * vec2<f32>(2.2, 3.0), 2u, 111u)
                + w.y * fbm(uv_y * vec2<f32>(2.2, 3.0), 2u, 112u);
            c *= 1.0 + 0.10 * paper * bark_fade;
            let l1 = w.x * vnoise(uv_x * vec2<f32>(1.9, 22.0), 115u)
                + w.z * vnoise(uv_z * vec2<f32>(1.9, 22.0), 115u)
                + w.y * vnoise(uv_y * vec2<f32>(1.9, 22.0), 115u);
            let l2 = w.x * vnoise(uv_x * vec2<f32>(1.1, 11.5) + vec2<f32>(3.1, 1.7), 116u)
                + w.z * vnoise(uv_z * vec2<f32>(1.1, 11.5) + vec2<f32>(3.1, 1.7), 116u)
                + w.y * vnoise(uv_y * vec2<f32>(1.1, 11.5) + vec2<f32>(3.1, 1.7), 116u);
            let dash = smoothstep(0.24, 0.56, l1) * smoothstep(-0.25, 0.35, l2);
            let band = smoothstep(0.42, 0.68, fbm(vec2<f32>(p.x * 1.4 + p.z * 1.4, along * 5.2), 2u, 117u));
            let pale = smoothstep(0.16, 0.44, dot(c, vec3<f32>(0.3, 0.6, 0.1)));
            let dark_mark = srgb(vec3<f32>(0.20, 0.18, 0.16));
            c = mix(c, dark_mark, min(dash * 0.85 + band * 0.70, 0.92) * pale * bark_fade);
            // Lower dark trunk gets vertical rough fissures
            let base_f = w.x * vnoise(uv_x * vec2<f32>(12.0, 1.6), 119u)
                + w.z * vnoise(uv_z * vec2<f32>(12.0, 1.6), 119u)
                + w.y * vnoise(uv_y * vec2<f32>(12.0, 1.6), 119u);
            c *= mix(1.0, mix(0.45, 1.20, smoothstep(0.06, 0.35, abs(base_f))), (1.0 - pale) * bark_fade);
            pbr.N = normalize(pbr.N + 0.18 * bark_fade * vec3<f32>(0.0, l1, 0.0));
            rough = 0.82;
        } else {
            // FURROWED (ash, elm, willow, linden, oak): crisp longitudinal painterly bark ridges & dark crevices
            let f1 = w.x * vnoise(uv_x * vec2<f32>(9.5, 0.85), 110u)
                + w.z * vnoise(uv_z * vec2<f32>(9.5, 0.85), 111u)
                + w.y * vnoise(uv_y * vec2<f32>(9.5, 0.85), 112u);
            let f2 = w.x * vnoise(uv_x * vec2<f32>(19.0, 2.0) + vec2<f32>(4.1, 0.7), 113u)
                + w.z * vnoise(uv_z * vec2<f32>(19.0, 2.0) + vec2<f32>(4.1, 0.7), 113u)
                + w.y * vnoise(uv_y * vec2<f32>(19.0, 2.0) + vec2<f32>(4.1, 0.7), 113u);
            let broad = w.x * fbm(uv_x * vec2<f32>(3.0, 0.45), 2u, 118u)
                + w.z * fbm(uv_z * vec2<f32>(3.0, 0.45), 2u, 119u)
                + w.y * fbm(uv_y * vec2<f32>(3.0, 0.45), 2u, 120u);
            // Ridged pattern: crisp dark longitudinal crevices (abs near 0) between bright warm bark ridges
            let ridge = smoothstep(0.05, 0.42, abs(f1 + 0.35 * f2));
            let dab = 0.86 + 0.30 * (broad * 0.5 + 0.5);
            c *= mix(1.0, mix(0.32, 1.32, ridge) * dab, bark_fade);
            pbr.N = normalize(pbr.N + 0.46 * bark_fade * tang * (f1 + 0.55 * f2));
            let lichen = smoothstep(0.34, 0.62, fbm(vec2<f32>(p.x + p.y * 0.7, p.z - p.y * 0.5) * 1.4, 3u, 114u));
            c = mix(c, srgb(vec3<f32>(0.68, 0.72, 0.56)) * (0.85 + 0.3 * ridge), lichen * 0.36);
            rough = 0.94;
        }
    } else if kind == 10 {
        // LEAVES: dappled light and dark through the clumps, glints off single leaves
        let q = p * 1.7;
        let m = 0.5 * (vnoise(q.xz + vec2<f32>(q.y * 0.7, 0.0), 115u) + vnoise(q.zy * 1.3, 116u));
        c *= 0.62 + 0.55 * (m * 0.5 + 0.5);
        // single leaves catching the light: small soft dabs, not hard cells
        let r = p * 5.0;
        let h1 = vnoise(r.xz + vec2<f32>(r.y * 0.61, 0.0), 117u);
        let h2 = vnoise(r.zy + vec2<f32>(0.0, r.x * 0.53), 118u);
        let h3 = vnoise(r.yx + vec2<f32>(r.z * 0.47, 0.0), 119u);
        c *= 1.0 + 0.22 * h1 * fade;
        pbr.N = normalize(pbr.N + 0.45 * fade * vec3<f32>(h1, h2, h3));
        rough = 0.6;
    } else {
        rough = 0.8;
    }

    pbr.material.base_color = vec4<f32>(c, 1.0);
    pbr.material.perceptual_roughness = rough;
    var out: FragmentOutput;
    out.color = apply_pbr_lighting(pbr);
    out.color = main_pass_post_lighting_processing(pbr, out.color);
    out.color.a = nearness(dist);
    return out;
}
