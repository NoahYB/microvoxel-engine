// Laying the picture down: clean, in dithered pixels, or in pointillist dots.
// Runs after tone mapping; colours arrive linear and leave linear, and the
// rounding and dithering happen in between, on the colours as displayed.

import bevy_core_pipeline::fullscreen_vertex_shader::FullscreenVertexOutput;

struct Paint {
    mode: f32,
    size: f32,
    levels: f32,
    saturation: f32,
    dream: vec4<f32>,
}

@group(0) @binding(0) var screen: texture_2d<f32>;
@group(0) @binding(1) var smp: sampler;
@group(0) @binding(2) var<uniform> paint: Paint;

fn to_srgb(c: vec3<f32>) -> vec3<f32> {
    let c0 = max(c, vec3<f32>(0.0));
    return select(1.055 * pow(c0, vec3<f32>(1.0 / 2.4)) - 0.055, c0 * 12.92, c0 <= vec3<f32>(0.0031308));
}

fn to_linear(c: vec3<f32>) -> vec3<f32> {
    return select(pow((c + 0.055) / 1.055, vec3<f32>(2.4)), c / 12.92, c <= vec3<f32>(0.04045));
}

fn pcg(v: u32) -> u32 {
    let s = v * 747796405u + 2891336453u;
    let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}

fn rnd(c: vec2<i32>, salt: u32) -> f32 {
    return f32(pcg(pcg(bitcast<u32>(c.x) ^ (salt * 0x9e3779b9u)) ^ bitcast<u32>(c.y)) >> 8u) / 16777216.0;
}

// 4x4 ordered dither threshold, in (0, 1)
fn bayer4(p: vec2<i32>) -> f32 {
    var m = array<f32, 16>(0.0, 8.0, 2.0, 10.0, 12.0, 4.0, 14.0, 6.0, 3.0, 11.0, 1.0, 9.0, 15.0, 7.0, 13.0, 5.0);
    let q = vec2<u32>(bitcast<u32>(p.x) & 3u, bitcast<u32>(p.y) & 3u);
    return (m[q.y * 4u + q.x] + 0.5) / 16.0;
}

// the scene averaged over a square, as displayed (sRGB)
fn area(origin: vec2<f32>, size: f32) -> vec3<f32> {
    let dims = vec2<i32>(textureDimensions(screen));
    let n = i32(clamp(size, 1.0, 4.0));
    var sum = vec3<f32>(0.0);
    for (var j = 0; j < n; j += 1) {
        for (var i = 0; i < n; i += 1) {
            let at = vec2<i32>(floor(origin + (vec2<f32>(f32(i), f32(j)) + 0.5) * size / f32(n)));
            sum += textureLoad(screen, clamp(at, vec2<i32>(0), dims - 1), 0).rgb;
        }
    }
    return to_srgb(sum / f32(n * n));
}

fn saturate_by(c: vec3<f32>, s: f32) -> vec3<f32> {
    let l = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
    return clamp(vec3<f32>(l) + (c - vec3<f32>(l)) * s, vec3<f32>(0.0), vec3<f32>(1.0));
}

// round each channel to a level, choosing up or down by the threshold
fn quantise(c: vec3<f32>, t: vec3<f32>) -> vec3<f32> {
    let q = paint.levels - 1.0;
    return clamp(floor(c * q + t) / q, vec3<f32>(0.0), vec3<f32>(1.0));
}

fn pixels(p: vec2<f32>) -> vec3<f32> {
    let s = paint.size;
    let cell = floor(p / s);
    let c = saturate_by(area(cell * s, s), paint.saturation);
    // a gentle dither: flat colour across most of a level, stippled only
    // where one level gives way to the next
    let t = 0.5 + (bayer4(vec2<i32>(cell)) - 0.5) * 0.6;
    return quantise(c, vec3<f32>(t));
}

fn dots(p: vec2<f32>) -> vec3<f32> {
    let g = paint.size;
    // dabs lean a little, like a right-handed painter's
    let a = 0.5;
    let rot = mat2x2<f32>(cos(a), sin(a), -sin(a), cos(a));
    // find the topmost dab over this pixel
    var best = -1.0;
    var best_cell = vec2<i32>(0);
    var best_centre = vec2<f32>(0.0);
    var best_d = 0.0;
    for (var layer = 0; layer < 2; layer += 1) {
        let off = vec2<f32>(f32(layer) * 0.5 * g);
        let home = vec2<i32>(floor((p - off) / g));
        for (var j = -1; j <= 1; j += 1) {
            for (var i = -1; i <= 1; i += 1) {
                let k = home + vec2<i32>(i, j);
                let cell = k + vec2<i32>(layer * 7919, layer * 104729);
                let centre = (vec2<f32>(k) + 0.2 + 0.6 * vec2<f32>(rnd(cell, 1u), rnd(cell, 2u))) * g + off;
                let r = g * (0.6 + 0.25 * rnd(cell, 3u));
                let v = rot * (p - centre) / r;
                let d = length(vec2<f32>(v.x / 1.3, v.y));
                let z = rnd(cell, 4u);
                if d < 1.0 && z > best {
                    best = z;
                    best_cell = cell;
                    best_centre = centre;
                    best_d = d;
                }
            }
        }
    }
    // the picture as rendered, under the paint
    let here = textureLoad(screen, vec2<i32>(p), 0);
    let own = saturate_by(to_srgb(here.rgb), paint.saturation);
    // alpha says how near (0 for the sky): far land and sky are smooth washes,
    // and dabs on them only show their grid, so they fade out with distance
    let land = here.a;
    if best < 0.0 || land <= 0.0 {
        return own;
    }
    let c = saturate_by(area(best_centre - 0.5 * g, g), paint.saturation);
    // each dab leans a little toward a purer colour, at random in proportion,
    // so the dabs read as paint but still add up to the colour beneath
    let t = vec3<f32>(rnd(best_cell, 5u), rnd(best_cell, 6u), rnd(best_cell, 7u));
    let dab = mix(c, quantise(c, t), 0.2) * (1.0 - 0.06 * best_d * best_d);
    // and the picture's own detail shows through the dabs
    return mix(own, mix(dab, own, 0.45), land);
}

fn to_srgb_fast(c: vec3<f32>) -> vec3<f32> {
    let c0 = max(c, vec3<f32>(0.0));
    let s1 = sqrt(c0);
    let s2 = sqrt(s1);
    let s3 = sqrt(s2);
    return clamp(0.585122381 * s1 + 0.783140355 * s2 - 0.368262736 * s3, vec3<f32>(0.0), vec3<f32>(1.0));
}

fn sample_lin(p: vec2<f32>, dims: vec2<f32>) -> vec3<f32> {
    let uv = clamp(p / dims, vec2<f32>(0.001), vec2<f32>(0.999));
    return textureSampleLevel(screen, smp, uv, 0.0).rgb;
}

// Dreamy Orton soft-glow, 4-point diagonal star-cross glints on bright peaks,
// and subtle pastel shadow lift (bilinear-filtered to prevent sub-pixel tap flicker).
fn apply_dream_post(base_srgb: vec3<f32>, p: vec2<f32>) -> vec3<f32> {
    let dims = vec2<f32>(textureDimensions(screen));
    let scale = max(dims.y / 900.0, 0.75);
    let luma_w = vec3<f32>(0.2126, 0.7152, 0.0722);

    // 1. Soft Orton / pastel halation (4 cardinal bilinear taps + 8 shared diagonal taps = 12 total)
    var halo = vec3<f32>(0.0);
    let r_card = 5.5 * scale;
    var card = array<vec2<f32>, 4>(
        vec2<f32>(1.0, 0.0), vec2<f32>(-1.0, 0.0),
        vec2<f32>(0.0, 1.0), vec2<f32>(0.0, -1.0),
    );
    for (var i = 0; i < 4; i += 1) {
        let lin = sample_lin(p + card[i] * r_card, dims);
        if dot(lin, luma_w) > 0.19 {
            let s = to_srgb_fast(lin);
            let l = dot(s, luma_w);
            halo += s * smoothstep(0.50, 1.0, l);
        }
    }

    // 2. Delicate 4-point diagonal star-cross streaks (2 bilinear radii × 4 diagonals = 8 taps),
    //    shared directly with the diagonal Orton halation ring!
    var star = vec3<f32>(0.0);
    let d1 = vec2<f32>(0.7071, 0.7071);
    let d2 = vec2<f32>(0.7071, -0.7071);
    var radii = array<f32, 2>(2.8 * scale, 6.8 * scale);
    var star_w = array<f32, 2>(1.10, 0.65);
    var halo_w = array<f32, 2>(0.65, 0.35);
    for (var k = 0; k < 2; k += 1) {
        let step_px = radii[k];
        let w = star_w[k];
        let hw = halo_w[k];
        let a_lin = sample_lin(p + d1 * step_px, dims);
        let b_lin = sample_lin(p - d1 * step_px, dims);
        let c_lin = sample_lin(p + d2 * step_px, dims);
        let d_lin = sample_lin(p - d2 * step_px, dims);

        if dot(a_lin, luma_w) > 0.19 { let s = to_srgb_fast(a_lin); halo += s * smoothstep(0.50, 1.0, dot(s, luma_w)) * hw; }
        if dot(b_lin, luma_w) > 0.19 { let s = to_srgb_fast(b_lin); halo += s * smoothstep(0.50, 1.0, dot(s, luma_w)) * hw; }
        if dot(c_lin, luma_w) > 0.19 { let s = to_srgb_fast(c_lin); halo += s * smoothstep(0.50, 1.0, dot(s, luma_w)) * hw; }
        if dot(d_lin, luma_w) > 0.19 { let s = to_srgb_fast(d_lin); halo += s * smoothstep(0.50, 1.0, dot(s, luma_w)) * hw; }

        // Linear-space pre-threshold (sRGB 0.88 == linear ~0.745): skips sRGB conversion on ~98% of pixels!
        var acc = vec3<f32>(0.0);
        if max(a_lin.r, max(a_lin.g, a_lin.b)) > 0.72 {
            let a = to_srgb_fast(a_lin);
            acc += a * smoothstep(0.88, 1.0, max(a.r, max(a.g, a.b)));
        }
        if max(b_lin.r, max(b_lin.g, b_lin.b)) > 0.72 {
            let b = to_srgb_fast(b_lin);
            acc += b * smoothstep(0.88, 1.0, max(b.r, max(b.g, b.b)));
        }
        if max(c_lin.r, max(c_lin.g, c_lin.b)) > 0.72 {
            let c = to_srgb_fast(c_lin);
            acc += c * smoothstep(0.88, 1.0, max(c.r, max(c.g, c.b)));
        }
        if max(d_lin.r, max(d_lin.g, d_lin.b)) > 0.72 {
            let d = to_srgb_fast(d_lin);
            acc += d * smoothstep(0.88, 1.0, max(d.r, max(d.g, d.b)));
        }
        star += acc * w;
    }
    halo /= 8.0;
    // Warm rose-apricot pastel halation tint
    let halation = halo * vec3<f32>(1.08, 0.96, 1.04);
    star *= vec3<f32>(1.04, 0.97, 1.06) * 0.115;

    // 3. Soft screen-blend of Orton glow + star glints, plus rich painterly vibrance
    var out = 1.0 - (1.0 - base_srgb) * (1.0 - clamp(halation * 0.22, vec3<f32>(0.0), vec3<f32>(0.42)));
    out = clamp(out + star, vec3<f32>(0.0), vec3<f32>(1.0));

    // Gentle lilac lift in only the deepest shadows so contrast stays rich
    let lum = dot(out, vec3<f32>(0.2126, 0.7152, 0.0722));
    let shadow_w = (1.0 - smoothstep(0.0, 0.26, lum)) * 0.12;
    out = mix(out, max(out, vec3<f32>(0.06, 0.05, 0.10)), shadow_w);

    // Painterly vibrance boost: lifts muted greens, blues, and florals without clipping bright primaries
    let cmax = max(out.r, max(out.g, out.b));
    let cmin = min(out.r, min(out.g, out.b));
    let sat = cmax - cmin;
    let vibrance = 1.24 + 0.16 * (1.0 - clamp(sat, 0.0, 1.0));
    out = saturate_by(out, vibrance);

    // Whisper-light pearl edge mist
    let uv = p / dims;
    let edge = length((uv - 0.5) * vec2<f32>(1.15, 1.0));
    let mist = smoothstep(0.55, 1.0, edge) * 0.045;
    out = mix(out, vec3<f32>(0.96, 0.91, 0.98), mist);

    return clamp(out, vec3<f32>(0.0), vec3<f32>(1.0));
}

// Cozy painterly edge-softening: feathers hard 1-pixel voxel silhouettes and stairsteps
// with a tight 4-tap bilinear tent + bilateral cushion, while keeping flat details crisp.
fn apply_cozy_soften(base_srgb: vec3<f32>, p: vec2<f32>) -> vec3<f32> {
    let dims = vec2<f32>(textureDimensions(screen));
    let scale = max(dims.y / 900.0, 0.75);
    let luma_w = vec3<f32>(0.2126, 0.7152, 0.0722);

    // 4 half-pixel diagonal bilinear taps cover the full 3x3 neighborhood at half the texture bandwidth
    let r = 0.85 * scale;
    let cne = to_srgb_fast(sample_lin(p + vec2<f32>(r, -r), dims));
    let cnw = to_srgb_fast(sample_lin(p + vec2<f32>(-r, -r), dims));
    let cse = to_srgb_fast(sample_lin(p + vec2<f32>(r, r), dims));
    let csw = to_srgb_fast(sample_lin(p + vec2<f32>(-r, r), dims));

    let lc = dot(base_srgb, luma_w);
    let l1 = dot(cne, luma_w);
    let l2 = dot(cnw, luma_w);
    let l3 = dot(cse, luma_w);
    let l4 = dot(csw, luma_w);

    let l_min = min(lc, min(min(l1, l2), min(l3, l4)));
    let l_max = max(lc, max(max(l1, l2), max(l3, l4)));
    let contrast = l_max - l_min;

    // 1. Edge-targeted soft feathering
    let tent = (base_srgb * 2.0 + (cne + cnw + cse + csw)) / 6.0;
    let edge_w = smoothstep(0.035, 0.24, contrast) * 0.54;

    // 2. Fast color-preserving bilateral cushion (rational kernel avoids 4x exp())
    let d1 = cne - base_srgb;
    let d2 = cnw - base_srgb;
    let d3 = cse - base_srgb;
    let d4 = csw - base_srgb;
    let w1 = 1.0 / (1.0 + dot(d1, d1) * 24.0);
    let w2 = 1.0 / (1.0 + dot(d2, d2) * 24.0);
    let w3 = 1.0 / (1.0 + dot(d3, d3) * 24.0);
    let w4 = 1.0 / (1.0 + dot(d4, d4) * 24.0);
    let bilateral = (base_srgb * 2.0 + cne * w1 + cnw * w2 + cse * w3 + csw * w4) / (2.0 + w1 + w2 + w3 + w4);

    var out = mix(bilateral, tent, edge_w);

    // 3. Whisper of warm cozy storybook balance
    let lum = dot(out, luma_w);
    let mid_w = smoothstep(0.08, 0.65, lum) * (1.0 - smoothstep(0.75, 1.0, lum));
    out *= mix(vec3<f32>(1.0), vec3<f32>(1.018, 1.006, 0.984), mid_w);
    let deep_w = (1.0 - smoothstep(0.0, 0.22, lum)) * 0.08;
    out = mix(out, max(out, vec3<f32>(0.07, 0.06, 0.08)), deep_w);

    return clamp(out, vec3<f32>(0.0), vec3<f32>(1.0));
}

@fragment
fn fragment(in: FullscreenVertexOutput) -> @location(0) vec4<f32> {
    let p = in.position.xy;
    let dream_on = paint.dream.x > 0.5;
    let cozy_on = paint.dream.y > 0.5;
    if paint.mode < 0.5 && !dream_on && !cozy_on {
        return textureLoad(screen, vec2<i32>(p), 0);
    }
    var c: vec3<f32>;
    if paint.mode < 0.5 {
        c = to_srgb(textureLoad(screen, vec2<i32>(p), 0).rgb);
    } else if paint.mode < 1.5 {
        c = pixels(p);
    } else {
        c = dots(p);
    }
    if cozy_on && paint.mode < 0.5 {
        c = apply_cozy_soften(c, p);
    }
    if dream_on {
        c = apply_dream_post(c, p);
    }
    return vec4<f32>(to_linear(c), 1.0);
}
