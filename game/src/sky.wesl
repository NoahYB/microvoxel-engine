// The painted evening sky, after the sky of Monet's "Haystacks".
//
// Its colours are the painting's sky, measured: apricot and peach low down,
// lilac-cream overhead, a gold blaze round the sun, and among them strokes of
// rose, pale green-blue and cream. The strokes are laid out by direction (how
// far round and how high), so each one stays put in the sky as you walk and
// turn, like a painted backdrop.

import bevy_pbr::render::{
    forward_io::VertexOutput,
    mesh_view_bindings::view,
};

struct Sky {
    // toward the sun, and the sky's brightness
    sun: vec4<f32>,
}
@group(constants::MATERIAL_BIND_GROUP) @binding(0) var<uniform> sky: Sky;

// linear colours, from the painting
const HORIZON = vec3<f32>(0.922, 0.462, 0.238);  // #f6b586 apricot
const PEACH = vec3<f32>(0.888, 0.630, 0.462);    // #f2d0b5
const ZENITH = vec3<f32>(0.761, 0.624, 0.631);   // #e2cfd0 lilac-cream
const AWAY = vec3<f32>(0.791, 0.503, 0.527);     // #e6bcc0 the side away from the sun
const GOLD = vec3<f32>(0.982, 0.624, 0.231);     // #fdcf84
const CORE = vec3<f32>(1.0, 0.888, 0.631);       // #fff2d0

// the odd strokes that break it up
const ACCENTS = array<vec3<f32>, 5>(
    vec3<f32>(0.578, 0.658, 0.527),  // #c8d4c0 green-blue
    vec3<f32>(0.503, 0.578, 0.716),  // #bcc8dc pale blue
    vec3<f32>(0.871, 0.456, 0.392),  // #f0b4a8 rose
    vec3<f32>(0.965, 0.791, 0.578),  // #fbe6c8 cream
    vec3<f32>(0.982, 0.624, 0.231),  // #fdcf84 gold
);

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

struct Stroke {
    cell: vec2<i32>,
    along: f32,
    across: f32,
}

// strokes about 2.4 by 0.8 degrees, rising to the right
fn stroke_at(p: vec2<f32>, tilt: f32) -> Stroke {
    let a = tilt + 0.3 * sin(p.x * 0.05 + p.y * 0.11);
    let r = mat2x2<f32>(cos(a), sin(a), -sin(a), cos(a)) * p;
    let v = r.y / 0.8;
    let row = floor(v);
    let u = r.x / 2.4 + 0.5 * row + 0.37 * fract(row * 0.618);
    var s: Stroke;
    s.cell = vec2<i32>(i32(floor(u)), i32(row));
    s.along = fract(u);
    s.across = fract(v);
    return s;
}

// the smooth sky, before the strokes
fn base(d: vec3<f32>, to_sun: vec3<f32>) -> vec3<f32> {
    let up = max(d.y, 0.0);
    let toward = dot(normalize(vec2<f32>(d.x, d.z) + 1e-5), normalize(vec2<f32>(to_sun.x, to_sun.z) + 1e-5));
    var c = mix(HORIZON, PEACH, smoothstep(0.0, 0.22, up));
    c = mix(c, ZENITH, smoothstep(0.25, 0.85, up));
    // the side away from the sun cools to pink-lilac
    c = mix(c, AWAY, 0.45 * smoothstep(0.2, -0.8, toward) * (1.0 - smoothstep(0.5, 0.9, up)));
    // the gold blaze: a wide warm lobe and a tight bright one
    let cs = max(dot(d, to_sun), 0.0);
    // (kept saturated: too bright and the tone mapping bleaches it white)
    c = mix(c, GOLD, 0.8 * pow(cs, 5.0));
    c = mix(c, CORE, 0.7 * pow(cs, 80.0));
    let bright = 1.0 + 0.45 * pow(cs, 10.0) + 1.2 * pow(cs, 500.0);
    return c * bright;
}

@fragment
fn fragment(in: VertexOutput) -> @location(0) vec4<f32> {
    let d = normalize(in.world_position.xyz - view.world_position);
    let to_sun = sky.sun.xyz;

    // where in the sky, in degrees round and up, for laying strokes
    let p = vec2<f32>(atan2(d.x, -d.z) * cos(asin(clamp(d.y, -1.0, 1.0))), asin(clamp(d.y, -1.0, 1.0))) * 57.2958;
    var s = stroke_at(p, 0.4);
    let top = stroke_at(p + vec2<f32>(1.3, 0.37), 0.62);
    let e = vec2<f32>(2.0 * top.along - 1.0, 2.0 * top.across - 1.0);
    if dot(e, e) < 0.85 && rnd(top.cell, 7u) < 0.5 {
        s = top;
        s.cell += vec2<i32>(7919, 104729);
    }

    var c = base(d, to_sun);
    // each stroke shifts the sky's own colour a little, and some are a
    // different colour altogether, at the sky's brightness there. Paint is
    // thickest down a stroke's middle and at its start, and thins to nothing
    // at its edges, so strokes blend instead of tiling.
    let across = 2.0 * s.across - 1.0;
    let paint = (1.0 - across * across) * smoothstep(0.0, 0.15, s.along) * (1.0 - 0.6 * s.along);
    let l = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
    c *= 1.0 + paint * 0.12 * (rnd(s.cell, 1u) - 0.5);
    if rnd(s.cell, 2u) < 0.35 {
        let k = min(u32(rnd(s.cell, 3u) * 5.0), 4u);
        let a = ACCENTS[k];
        c = mix(c, a * (l / dot(a, vec3<f32>(0.2126, 0.7152, 0.0722))), 0.6 * paint);
    }
    // below the horizon (seen past the fields' edge) the haze is denser
    if d.y < 0.0 {
        c = mix(c, HORIZON * 0.85, smoothstep(0.0, -0.05, d.y));
    }
    return vec4<f32>(c * sky.sun.w, 1.0);
}
