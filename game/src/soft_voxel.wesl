// Soft cozy shading for micro-voxel chunks and distant horizon chunks.
// Adds wrapped sun diffuse, gentle side-face normal rounding, subtle organic
// surface undulation, and warm/cool storybook hemisphere fill while keeping
// Bevy's cascaded shadows, point lights, fog, and Early-Z intact.

import bevy_pbr::render::{
    forward_io::{Vertex, VertexOutput, FragmentOutput, decompress_vertex},
    mesh_functions,
    view_transformations::position_world_to_clip,
    pbr_fragment::pbr_input_from_standard_material,
    pbr_functions::{apply_pbr_lighting, main_pass_post_lighting_processing},
    mesh_view_bindings as view_bindings,
    mesh_view_bindings::{view, globals},
    shadow_sampling::sample_shadow_map_hardware,
    shadows::{get_cascade_index, world_to_directional_light_local},
    utils::interleaved_gradient_noise,
};

struct SoftVoxel {
    // xyz: direction toward active directional light (sun/moon), w: cozy softness (0..1)
    light_cozy: vec4<f32>,
    // rgb: linear warm wrap-bounce luminance, w: night factor (0..1)
    warm_fill: vec4<f32>,
    // rgb: linear soft sky/shadow hemisphere bounce luminance, w: 1 = small cubes on
    cool_fill: vec4<f32>,
}

@group(constants::MATERIAL_BIND_GROUP) @binding(100) var<uniform> soft: SoftVoxel;

// ---- wind and weather, shared word for word by soft_voxel.wesl and far_cutout.wesl ----

fn air_hash(p: vec2<f32>) -> f32 {
    let q = fract(p * vec2<f32>(0.1031, 0.1030));
    let r = q + dot(q, q.yx + 33.33);
    return fract((r.x + r.y) * (r.x * r.y + 7.13));
}

fn air_noise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    return mix(mix(air_hash(i), air_hash(i + vec2<f32>(1.0, 0.0)), u.x),
               mix(air_hash(i + vec2<f32>(0.0, 1.0)), air_hash(i + vec2<f32>(1.0, 1.0)), u.x), u.y);
}

// Gusts: broad fronts rolling over the land, 0 (still) to 1.
fn gust(xz: vec2<f32>, t: f32) -> f32 {
    let along = dot(xz, vec2<f32>(0.86, 0.51));
    let across = dot(xz, vec2<f32>(-0.51, 0.86));
    let bend = sin(across * 0.13 + t * 0.21) * 1.5 + sin(across * 0.31 - t * 0.13) * 0.5;
    let wave = 0.5 + 0.5 * sin(along * 0.30 - t * 1.35 + bend);
    let lull = air_noise(xz * 0.035 - vec2<f32>(0.86, 0.51) * t * 0.12);
    return wave * wave * wave * (0.25 + 0.75 * smoothstep(0.25, 0.65, lull));
}

// How much sun gets through the clouds here: 1 in the open, less under one.
fn cloud_light(xz: vec2<f32>, t: f32, night: f32) -> f32 {
    let p = xz * 0.026 - vec2<f32>(0.86, 0.51) * t * 0.075;
    let n = air_noise(p) * 0.68 + air_noise(p * 2.3 + vec2<f32>(7.0, 3.0)) * 0.32;
    return 1.0 - 0.72 * smoothstep(0.47, 0.62, n) * (1.0 - night);
}

// A gust shows as a paler sheen running over the grass as the blades lie down.
fn wind_sheen(albedo: vec3<f32>, up: f32, xz: vec2<f32>, t: f32) -> f32 {
    let green = smoothstep(1.15, 1.6, albedo.g / max(max(albedo.r, albedo.b), 1e-3));
    return 1.0 + 0.30 * gust(xz, t) * green * smoothstep(0.4, 0.9, up);
}

// Everything rooted stays put; what is higher on its stalk leans further with the
// gust and trembles a little. The weight arrives as 1 - vertex alpha.
@vertex
fn vertex(in: Vertex) -> VertexOutput {
    var out: VertexOutput;
    let v = decompress_vertex(in, in.instance_index);
    let world_from_local = mesh_functions::get_world_from_local(in.instance_index);
    var p = mesh_functions::mesh_position_local_to_world(world_from_local, vec4<f32>(v.position, 1.0));
    out.world_normal = mesh_functions::mesh_normal_local_to_world(v.normal, in.instance_index);
@if(VERTEX_COLORS) {
    // alpha is twice the relief pattern, plus how still the vertex stands
    let w = 1.0 - (v.color.a - 2.0 * floor((v.color.a - 0.001) * 0.5));
    if w > 0.001 {
        let t = globals.time;
        let g = gust(p.xz, t - p.y * 0.12);
        let tremble = sin(t * 2.3 + p.x * 1.1 + p.z * 0.8 + p.y * 0.6) * 0.045;
        let lean = w * (0.34 * g + tremble);
        p.x += 0.86 * lean;
        p.z += 0.51 * lean;
        p.y -= w * w * 0.12 * g;
    }
    out.color = v.color;
}
    out.world_position = p;
    out.position = position_world_to_clip(p.xyz);
@if(VERTEX_OUTPUT_INSTANCE_INDEX)
    out.instance_index = in.instance_index;
@if(VISIBILITY_RANGE_DITHER)
    out.visibility_range_dither = mesh_functions::get_visibility_range_dither_level(in.instance_index, world_from_local[3]);
    return out;
}

// How dark a full shadow gets: a little of the sun always scatters in, so a
// shadow stays in the colour of the thing it falls on.
const SHADOW_FILL: f32 = 0.22;
// By moonlight shadows are paler and their edges this many times wider.
const NIGHT_FILL: f32 = 0.45;
const NIGHT_EDGE: f32 = 1.4;
// Shadow edge half-widths in metres: right at the foot of a thing, and at most.
const EDGE_NEAR: f32 = 0.22;
const EDGE_FAR: f32 = 2.20;
// How fast an edge widens with the distance to whatever casts it.
const EDGE_SPREAD: f32 = 0.36;
// Samples per edge: a first few tell whether a point is in an edge at all, and only
// there are the rest taken. There is no temporal smoothing to hide a low count.
const SEARCH: i32 = 16;
const FIRST: i32 = 8;
const TAPS: i32 = 48;

// Point `i` of `n` spread evenly over a unit disc.
fn disc(i: i32, n: i32, spin: f32) -> vec2<f32> {
    let a = f32(i) * 2.3999632 + spin;
    return vec2<f32>(cos(a), sin(a)) * sqrt((f32(i) + 0.5) / f32(n));
}

// Light reaching `p` as shadow cascade `c` sees it, 0..1. Samples lie in the plane of
// the surface, rising slightly outward, so wide edges don't make it shade itself.
fn cascade_sun(c: u32, p: vec3<f32>, n: vec3<f32>, spin: f32) -> f32 {
    let wide = mix(1.0, NIGHT_EDGE, soft.warm_fill.w);
    let edge_near = EDGE_NEAR * wide;
    let edge_far = EDGE_FAR * mix(1.0, wide, 0.5);
    let edge_spread = EDGE_SPREAD * wide;
    let light = &view_bindings::lights.directional_lights[0];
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

    // How far away is whatever stands in the light? Looks as far out as the widest
    // edge reaches, so no edge is cut short.
    var gap = 0.0;
    var hits = 0.0;
    for (var i = 0; i < SEARCH; i += 1) {
        let o = disc(i, SEARCH, spin) * edge_far;
        let q = world_to_directional_light_local(0u, c, vec4<f32>(at + tx * o.x + ty * o.y + n * (length(o) * 0.06), 1.0));
        if q.w > 0.0 {
            let d = textureLoad(view_bindings::directional_shadow_textures, vec2<i32>(q.xy * size), layer, 0);
            if d > q.z {
                // a caster only counts if its own edge would reach this far, and the
                // little steps between blocks of ground don't count at all
                let far = (d - q.z) / per_m;
                let w = smoothstep(0.03, 0.10, far) * smoothstep(0.6, 1.2, (edge_near + far * edge_spread + texel) / max(length(o), 0.01));
                gap += far * w;
                hits += w;
            }
        }
    }
    if hits < 0.01 {
        return 1.0;
    }
    let edge = clamp(edge_near + gap / max(hits, 0.01) * edge_spread, max(edge_near, texel * 1.5), edge_far);

    var sum = 0.0;
    var count = 0;
    for (var i = 0; i < TAPS; i += 1) {
        // the first few are spread over the whole disc, the rest fill it in
        let k = select(i - FIRST, i, i < FIRST);
        let o = disc(k, select(TAPS - FIRST, FIRST, i < FIRST), spin + select(1.3, 0.0, i < FIRST)) * edge;
        let q = world_to_directional_light_local(0u, c, vec4<f32>(at + tx * o.x + ty * o.y + n * (length(o) * 0.06), 1.0));
        sum += select(1.0, sample_shadow_map_hardware(q.xy, q.z, layer), q.w > 0.0);
        count += 1;
        if count == FIRST && (sum < 0.01 || sum > f32(FIRST) - 0.01) {
            break;
        }
    }
    return sum / f32(count);
}

// ---- small cubes ----
// Every surface is made of cubes a quarter voxel wide. Rather than build them, each
// pixel looks a cube or two into the surface and finds the one it really sees.

const CUBES: f32 = 32.0; // to the metre

fn cube_hash(c: vec3<i32>) -> f32 {
    var h = (bitcast<u32>(c.x) * 0x8da6b343u) ^ (bitcast<u32>(c.y) * 0xd8163841u) ^ (bitcast<u32>(c.z) * 0xcb1ab31fu);
    h = (h ^ (h >> 15u)) * 0x2c1b3c6du;
    h = (h ^ (h >> 12u)) * 0x297a2d39u;
    return f32((h ^ (h >> 15u)) >> 8u) / 16777216.0;
}

// Is the cube at `c`, `deep` layers below the surface, missing?
fn cube_gone(c: vec3<i32>, deep: i32, kind: i32) -> bool {
    switch kind {
        case 1: { return deep == 0 && cube_hash(c) < 0.24; }                                  // turf, soil
        case 2: { return deep == 0 && cube_hash(vec3<i32>(c.x, c.y >> 3u, c.z)) < 0.38; }      // bark: long furrows
        case 3: { return deep == 0 && cube_hash(c >> vec3<u32>(1u, 0u, 1u)) < 0.13; }          // planks: small nicks
        case 4: { return deep == 0 && cube_hash(c >> vec3<u32>(1u)) < 0.20; }                  // stone: chips
        default: { return (deep == 0 && cube_hash(c) < 0.46) || (deep == 1 && cube_hash(c) < 0.24); } // leaves
    }
}

struct Cube {
    n: vec3<f32>,
    tone: f32,
}

fn find_cube(p: vec3<f32>, face: vec3<f32>, to: vec3<f32>, kind: i32) -> Cube {
    let q = p * CUBES;
    let axis = abs(face);
    let plane = i32(round(dot(q, axis)));
    let sense = i32(round(dot(face, vec3<f32>(1.0))));
    let start = q - face * 0.02;
    var c = vec3<i32>(floor(start));
    let step = vec3<i32>(sign(to));
    let inv = 1.0 / max(abs(to), vec3<f32>(1e-5));
    var next = select(fract(start), 1.0 - fract(start), to > vec3<f32>(0.0)) * inv;
    var n = face;
    var deep = 0;
    for (var i = 0; i < 7; i += 1) {
        // layers down from the face
        let along = i32(dot(vec3<f32>(c), axis));
        deep = select(along - plane, plane - 1 - along, sense > 0);
        if deep < 0 || !cube_gone(c, deep, kind) {
            break;
        }
        if next.x < next.y && next.x < next.z {
            c.x += step.x; next.x += inv.x; n = vec3<f32>(-f32(step.x), 0.0, 0.0);
        } else if next.y < next.z {
            c.y += step.y; next.y += inv.y; n = vec3<f32>(0.0, -f32(step.y), 0.0);
        } else {
            c.z += step.z; next.z += inv.z; n = vec3<f32>(0.0, 0.0, -f32(step.z));
        }
    }
    var spreads = array<f32, 6>(0.0, 0.26, 0.20, 0.16, 0.16, 0.46);
    let spread = spreads[clamp(kind, 0, 5)];
    var tone = 1.0 + spread * (cube_hash(c + vec3<i32>(7, 3, 5)) - 0.5);
    tone *= 1.0 - select(0.17, 0.27, kind == 5) * f32(clamp(deep, 0, 2));
    return Cube(n, tone);
}

// Sun or moon light reaching a point, with edges that soften the further the shadow
// has fallen.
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
    let spin = interleaved_gradient_noise(frag, 1u) * 6.2831853;
    var lit = cascade_sun(c, p, n, spin);
    // ease into the next, coarser cascade instead of switching at a line
    if c + 1u < (*light).num_cascades {
        let bound = (*light).cascades[c].far_bound;
        let k = smoothstep(bound * 0.85, bound, -view_z);
        if k > 0.0 {
            lit = mix(lit, cascade_sun(c + 1u, p, n, spin), k);
        }
    }
    // shadows fade out before the last cascade ends
    let last = (*light).cascades[(*light).num_cascades - 1u].far_bound;
    lit = mix(lit, 1.0, smoothstep(last * 0.75, last * 0.98, -view_z));
    return mix(mix(SHADOW_FILL, NIGHT_FILL, soft.warm_fill.w), 1.0, smoothstep(0.0, 1.0, lit));
}

@fragment
fn fragment(in: VertexOutput, @builtin(front_facing) is_front: bool) -> FragmentOutput {
    var pbr = pbr_input_from_standard_material(in, is_front);
    let cozy = soft.light_cozy.w;
    // vertex alpha carries the wind weight, not opacity
    pbr.material.base_color.a = 1.0;
    let cloud = cloud_light(in.world_position.xz, globals.time, soft.warm_fill.w);

    // the small cubes, as far off as they are still a pixel or so wide
    var cube_n = vec3<f32>(0.0);
    var cube_seen = 0.0;
@if(VERTEX_COLORS) {
    let kind = i32(floor((in.color.a - 0.001) * 0.5));
    let dx = dpdx(in.world_position.xyz);
    let dy = dpdy(in.world_position.xyz);
    let width = sqrt(max(dot(dx, dx), dot(dy, dy))) * CUBES;
    if kind > 0 && soft.cool_fill.w > 0.5 && width < 1.3 {
        cube_seen = 1.0 - smoothstep(0.45, 1.3, width);
        var p = in.world_position.xyz;
        let w = 1.0 - (in.color.a - 2.0 * f32(kind));
        if w > 0.001 {
            // where the leaf hangs in still air, so the pattern moves with it
            let t = globals.time;
            let g = gust(p.xz, t - p.y * 0.12);
            let tremble = sin(t * 2.3 + p.x * 1.1 + p.z * 0.8 + p.y * 0.6) * 0.045;
            let lean = w * (0.34 * g + tremble);
            p -= vec3<f32>(0.86 * lean, -w * w * 0.12 * g, 0.51 * lean);
        }
        let flat_n = cross(dy, dx);
        let a = abs(flat_n);
        var face = vec3<f32>(0.0, 0.0, 1.0);
        if a.x > a.y && a.x > a.z { face = vec3<f32>(1.0, 0.0, 0.0); } else if a.y > a.z { face = vec3<f32>(0.0, 1.0, 0.0); }
        let to = normalize(in.world_position.xyz - view.world_position);
        face *= -sign(dot(face, to));
        let cube = find_cube(p, face, to, kind);
        cube_n = cube.n - face;
        var means = array<f32, 6>(1.0, 0.96, 0.94, 0.98, 0.97, 0.85);
        let mean = means[clamp(kind, 0, 5)];
        pbr.material.base_color = vec4<f32>(pbr.material.base_color.rgb * mix(1.0, cube.tone / mean, cube_seen), 1.0);
    }
}

    if cozy > 0.001 {
        let p = in.world_position.xyz;
        let raw_n = normalize(pbr.N + cube_n * (0.8 * cube_seen));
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
        let sun_seen = soft_sun(p, raw_n, in.position.xy) * cloud;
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
        let bounce = albedo * (soft.warm_fill.rgb * wrap_extra * cloud + soft.cool_fill.rgb * (0.35 + 1.45 * shadow_side)) * cozy;
        lit = vec4<f32>((lit.rgb + bounce) * wind_sheen(albedo, raw_n.y, p.xz, globals.time), lit.a);

        var out: FragmentOutput;
        out.color = main_pass_post_lighting_processing(pbr, lit);
        return out;
    }

    var out: FragmentOutput;
    out.color = apply_pbr_lighting(pbr);
    out.color = main_pass_post_lighting_processing(pbr, out.color);
    return out;
}
