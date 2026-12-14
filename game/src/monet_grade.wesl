// Grading the finished frame onto the palette of Monet's "Haystacks" (1891).
//
// The colours below were measured from the painting: split its pixels into 16
// equal groups by brightness, and take the average colour of each group. That
// gives the painting's brightness-to-colour ramp: maroon and mauve in the
// darks, rose and mauve-grey in the middle, then apricot, peach and cream.
// It never goes near black.
//
// The ramp is an average, though, and Monet's colour is broken: dabs of
// rose, sage green, lavender and orange side by side, which average to that
// warm tone only from a distance. So the screen is cut into short diagonal
// brush strokes, and each stroke takes one of the colours the painting
// actually uses at its brightness (four per band, found by clustering its
// pixels), chosen at random by how often the painting uses it and how close
// it is to the object's own colour. Grass comes out mostly in his greens with
// rose and mauve among them; poppies in his red-orange.

import bevy_core_pipeline::fullscreen_vertex_shader::FullscreenVertexOutput;

@group(0) @binding(0) var frame: texture_2d<f32>;
@group(0) @binding(1) var smp: sampler;

struct Settings {
    // where the camera looks: yaw right, pitch up (radians)
    look: vec2<f32>,
    on: f32,
    pad: f32,
}
@group(0) @binding(2) var<uniform> settings: Settings;

const GRADIENT_L = array<f32, 16>(0.0545, 0.0796, 0.0982, 0.1155, 0.1316, 0.1471, 0.1631, 0.1809, 0.2035, 0.2390, 0.3275, 0.4524, 0.5177, 0.5726, 0.6297, 0.7147);
const GRADIENT = array<vec3<f32>, 16>(
    vec3<f32>(0.1229, 0.0369, 0.0282),
    vec3<f32>(0.1623, 0.0576, 0.0537),
    vec3<f32>(0.1786, 0.0766, 0.0761),
    vec3<f32>(0.1928, 0.0947, 0.0942),
    vec3<f32>(0.2068, 0.1115, 0.1088),
    vec3<f32>(0.2223, 0.1273, 0.1217),
    vec3<f32>(0.2382, 0.1439, 0.1324),
    vec3<f32>(0.2544, 0.1627, 0.1452),
    vec3<f32>(0.2777, 0.1857, 0.1603),
    vec3<f32>(0.3286, 0.2181, 0.1819),
    vec3<f32>(0.4691, 0.2973, 0.2093),
    vec3<f32>(0.6041, 0.4252, 0.2748),
    vec3<f32>(0.6958, 0.4850, 0.3179),
    vec3<f32>(0.7941, 0.5301, 0.3411),
    vec3<f32>(0.8694, 0.5828, 0.3887),
    vec3<f32>(0.9416, 0.6703, 0.4864),
);

const DAB_L = array<f32, 8>(0.0671, 0.1069, 0.1393, 0.1720, 0.2212, 0.3899, 0.5452, 0.6722);
// colour of each dab type, relative to its brightness; four per band
const DAB_TINT = array<vec3<f32>, 32>(
    vec3<f32>(2.172, 0.700, 0.526), vec3<f32>(2.882, 0.515, 0.264), vec3<f32>(1.300, 0.920, 0.907), vec3<f32>(0.765, 0.927, 2.412),
    vec3<f32>(1.883, 0.759, 0.791), vec3<f32>(1.125, 0.965, 0.977), vec3<f32>(2.463, 0.634, 0.320), vec3<f32>(0.730, 0.956, 2.231),
    vec3<f32>(1.750, 0.791, 0.856), vec3<f32>(1.123, 0.934, 1.294), vec3<f32>(0.989, 1.041, 0.625), vec3<f32>(2.314, 0.678, 0.319),
    vec3<f32>(1.183, 0.931, 1.148), vec3<f32>(1.702, 0.810, 0.819), vec3<f32>(0.942, 1.063, 0.552), vec3<f32>(2.267, 0.694, 0.302),
    vec3<f32>(1.211, 0.929, 1.081), vec3<f32>(1.665, 0.836, 0.670), vec3<f32>(0.914, 1.076, 0.499), vec3<f32>(2.270, 0.695, 0.286),
    vec3<f32>(1.134, 1.003, 0.573), vec3<f32>(1.555, 0.886, 0.499), vec3<f32>(1.143, 0.957, 1.003), vec3<f32>(1.952, 0.778, 0.399),
    vec3<f32>(1.218, 0.971, 0.647), vec3<f32>(1.471, 0.913, 0.476), vec3<f32>(1.692, 0.851, 0.435), vec3<f32>(1.104, 0.979, 0.903),
    vec3<f32>(1.318, 0.937, 0.689), vec3<f32>(1.470, 0.907, 0.538), vec3<f32>(1.222, 0.950, 0.846), vec3<f32>(1.461, 0.929, 0.343),
);
// how often each dab type appears in its band, running total
const DAB_CUM = array<vec4<f32>, 8>(
    vec4<f32>(0.437, 0.746, 0.969, 1.0),
    vec4<f32>(0.389, 0.692, 0.951, 1.0),
    vec4<f32>(0.362, 0.626, 0.818, 1.0),
    vec4<f32>(0.351, 0.651, 0.866, 1.0),
    vec4<f32>(0.438, 0.676, 0.894, 1.0),
    vec4<f32>(0.317, 0.617, 0.856, 1.0),
    vec4<f32>(0.354, 0.597, 0.822, 1.0),
    vec4<f32>(0.372, 0.646, 0.889, 1.0),
);

// Brightness in, brightness out: lifts the blacks to the painting's maroon,
// and spreads the bright end so the sky lands in its peach and cream.
const CURVE_IN = array<f32, 8>(0.0, 0.02, 0.06, 0.12, 0.2, 0.3, 0.45, 1.0);
const CURVE_OUT = array<f32, 8>(0.06, 0.095, 0.135, 0.19, 0.33, 0.52, 0.65, 0.85);

fn luma(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn curve(l: f32) -> f32 {
    var i = 0u;
    loop {
        if i >= 6u || l < CURVE_IN[i + 1u] { break; }
        i += 1u;
    }
    let t = clamp((l - CURVE_IN[i]) / (CURVE_IN[i + 1u] - CURVE_IN[i]), 0.0, 1.0);
    return mix(CURVE_OUT[i], CURVE_OUT[i + 1u], t);
}

fn ramp(l: f32) -> vec3<f32> {
    if l <= GRADIENT_L[0] { return GRADIENT[0] * (l / GRADIENT_L[0]); }
    var i = 0u;
    loop {
        if i >= 14u || l < GRADIENT_L[i + 1u] { break; }
        i += 1u;
    }
    let t = clamp((l - GRADIENT_L[i]) / (GRADIENT_L[i + 1u] - GRADIENT_L[i]), 0.0, 1.0);
    let c = mix(GRADIENT[i], GRADIENT[i + 1u], t);
    // the ramp's own brightness wobbles a little; pin it to the target
    return c * (l / max(luma(c), 1e-4));
}

fn hash(p: vec3<u32>) -> u32 {
    var v = p * 1664525u + 1013904223u;
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    v ^= v >> vec3<u32>(16u);
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    return v.x ^ v.y ^ v.z;
}

fn rnd(cell: vec2<i32>, salt: u32) -> f32 {
    return f32(hash(vec3<u32>(bitcast<vec2<u32>>(cell), salt)) >> 8u) / 16777216.0;
}

// Which brush stroke a pixel is under: strokes about 24 by 8 pixels (at
// 1440 lines), rising to the right like Monet's, laid in staggered rows.
struct Stroke {
    cell: vec2<i32>,
    along: f32,
    across: f32,
}

fn stroke_at(px: vec2<f32>, scale: f32, tilt: f32) -> Stroke {
    let a = tilt + 0.25 * sin(px.x * 0.0021 + px.y * 0.0013);
    let r = mat2x2<f32>(cos(a), sin(a), -sin(a), cos(a)) * (px / scale);
    let v = r.y / 8.0;
    let row = floor(v);
    let u = r.x / 24.0 + 0.5 * row + 0.37 * fract(row * 0.618);
    var s: Stroke;
    s.cell = vec2<i32>(i32(floor(u)), i32(row));
    s.along = fract(u);
    s.across = fract(v);
    return s;
}

// One of the painting's colours at brightness `l` for this stroke, as a
// colour relative to its brightness. `own` is the object's colour, likewise.
fn dab(l: f32, own: vec3<f32>, cell: vec2<i32>) -> vec3<f32> {
    // which band: between the two nearest, at random, so bands don't show
    var b = 0u;
    loop {
        if b >= 6u || l < DAB_L[b + 1u] { break; }
        b += 1u;
    }
    let t = clamp((l - DAB_L[b]) / (DAB_L[b + 1u] - DAB_L[b]), 0.0, 1.0);
    if rnd(cell, 11u) < t { b += 1u; }
    // pick a dab type: weighted by use, and by closeness to the object's
    // colour (Gumbel-max sampling)
    var best = -1e9;
    var pick = DAB_TINT[b * 4u];
    var prev = 0.0;
    for (var k = 0u; k < 4u; k++) {
        let cum = DAB_CUM[b][k];
        let w = max(cum - prev, 1e-3);
        prev = cum;
        let tint = DAB_TINT[b * 4u + k];
        let d = own - tint;
        let g = -log(-log(clamp(rnd(cell, 20u + k), 1e-4, 0.9999)));
        let score = log(w) - dot(d, d) + g;
        if score > best {
            best = score;
            pick = tint;
        }
    }
    return pick;
}

@fragment
fn fragment(in: FullscreenVertexOutput) -> @location(0) vec4<f32> {
    let src = textureSample(frame, smp, in.uv);
    let c = max(src.rgb, vec3<f32>(0.0));
    let l = luma(c);
    let lp = curve(l);
    // the pixel's own colour, relative to its brightness, eased off where
    // it's more saturated than Monet ever painted
    let raw = c / max(l, 1e-4) - vec3<f32>(1.0);
    let vivid = smoothstep(0.6, 1.4, length(raw));
    let tint = raw / (1.0 + 0.9 * length(raw));
    let own = vec3<f32>(1.0) + tint;

    let size = vec2<f32>(textureDimensions(frame));
    // strokes pan with the view (70 degree lens: half height / tan 35)
    let px = in.uv * size + vec2<f32>(settings.look.x, -settings.look.y) * size.y * 0.714;
    let scale = size.y / 1440.0;
    // a bed of strokes, and over it a second layer of rounded ones at another
    // angle, so the strokes overlap instead of tiling
    var s = stroke_at(px, scale, 0.55);
    let top = stroke_at(px + vec2<f32>(97.0, 41.0) * scale, scale, 0.8);
    let e = vec2<f32>(2.0 * top.along - 1.0, 2.0 * top.across - 1.0);
    if dot(e, e) < 0.85 && rnd(top.cell, 7u) < 0.55 {
        s = top;
        s.cell += vec2<i32>(7919, 104729);
    }
    // the clusters are averages, a little greyer than the paint itself
    let paint = vec3<f32>(1.0) + (dab(lp, own, s.cell) - vec3<f32>(1.0)) * 1.3;
    // a stroke is loaded at one end and drags thin at the other
    let load = 1.0 + 0.07 * (0.5 - s.along) + 0.05 * (rnd(s.cell, 3u) - 0.5);
    // the dab colour, with a little of the object's own colour left in
    // vivid things (flowers above all) keep more of their own colour, so a
    // poppy still reads as a poppy
    let keep = mix(0.5, 0.2, smoothstep(0.3, 0.62, lp)) + 0.45 * vivid;
    let graded = max(lp * load * (paint + tint * keep), vec3<f32>(0.0));
    return vec4<f32>(graded, src.a);
}
