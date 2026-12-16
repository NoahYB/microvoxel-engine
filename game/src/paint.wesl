// Laying the picture down: clean, in dithered pixels, or in pointillist dots.
// Runs after tone mapping; colours arrive linear and leave linear, and the
// rounding and dithering happen in between, on the colours as displayed.

import bevy_core_pipeline::fullscreen_vertex_shader::FullscreenVertexOutput;

struct Paint {
    mode: f32,
    size: f32,
    levels: f32,
    saturation: f32,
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
    let dab = mix(c, quantise(c, t), 0.15) * (1.0 - 0.06 * best_d * best_d);
    // and the picture's own detail shows through the dabs
    return mix(own, mix(dab, own, 0.6), land);
}

@fragment
fn fragment(in: FullscreenVertexOutput) -> @location(0) vec4<f32> {
    let p = in.position.xy;
    if paint.mode < 0.5 {
        return textureLoad(screen, vec2<i32>(p), 0);
    }
    var c: vec3<f32>;
    if paint.mode < 1.5 {
        c = pixels(p);
    } else {
        c = dots(p);
    }
    return vec4<f32>(to_linear(c), 1.0);
}
