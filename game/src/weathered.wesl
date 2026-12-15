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
        // BARK: fine cracks over the furrows (built into the shape), lichen in pale patches
        let q = p * 3.5;
        let m = (vnoise(q.xy, 110u) + vnoise(q.yz, 111u) + vnoise(q.zx, 112u)) / 3.0;
        c *= 0.85 + 0.4 * m * fade;
        let crack = hash2(vec2<i32>(floor(p.xz * 9.0 + p.y * 2.0)), 113u);
        c *= 1.0 - 0.3 * step(0.8, crack) * fade;
        let lichen = smoothstep(0.35, 0.6, fbm(vec2<f32>(p.x + p.y * 0.8, p.z - p.y * 0.6) * 1.4, 3u, 114u));
        c = mix(c, srgb(vec3<f32>(0.66, 0.70, 0.52)) * (0.85 + 0.3 * m), lichen * 0.45);
        rough = 0.95;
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
