// ---------------------------------------------------------------------------
// The procedural world, GPU side. Appended to the meadow and ground shaders.
// The CPU copy is terrain.rs: keep them in step.
// ---------------------------------------------------------------------------

fn pcg(v: u32) -> u32 {
    let s = v * 747796405u + 2891336453u;
    let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}

fn hash2(i: vec2<i32>, seed: u32) -> f32 {
    let h = pcg(pcg(bitcast<u32>(i.x) ^ (seed * 0x9e3779b9u)) ^ bitcast<u32>(i.y));
    return f32(h >> 8u) / 16777216.0;
}

fn vnoise(p: vec2<f32>, seed: u32) -> f32 {
    let fl = floor(p);
    let i = vec2<i32>(fl);
    let f = p - fl;
    let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    let a = hash2(i, seed);
    let b = hash2(i + vec2<i32>(1, 0), seed);
    let c = hash2(i + vec2<i32>(0, 1), seed);
    let d = hash2(i + vec2<i32>(1, 1), seed);
    let ab = a + (b - a) * u.x;
    let cd = c + (d - c) * u.x;
    return (ab + (cd - ab) * u.y) * 2.0 - 1.0;
}

fn fbm(p0: vec2<f32>, octaves: u32, seed: u32) -> f32 {
    var p = p0;
    var sum = 0.0;
    var amp = 1.0;
    var norm = 0.0;
    for (var o = 0u; o < octaves; o += 1u) {
        sum += amp * vnoise(p, seed + o);
        norm += amp;
        amp *= 0.5;
        p = vec2<f32>(p.x * 1.6 - p.y * 1.2 + 17.3, p.x * 1.2 + p.y * 1.6 - 9.1);
    }
    return sum / norm;
}

const RIVER_X: f32 = -31.0;
const RIVER_HALF: f32 = 4.2;
const WATER_Y: f32 = -0.6;
const RIVER_DEPTH: f32 = 0.9;

fn river_x(z: f32) -> f32 {
    return RIVER_X + 5.0 * sin(z / 37.0) + 2.5 * sin(z / 13.0 + 1.0);
}

fn river_dist(p: vec2<f32>) -> f32 {
    let slope = 5.0 / 37.0 * cos(p.y / 37.0) + 2.5 / 13.0 * cos(p.y / 13.0 + 1.0);
    return abs(p.x - river_x(p.y)) / sqrt(1.0 + slope * slope);
}

fn height(p: vec2<f32>) -> f32 {
    let farm = 0.35 + 0.7 * fbm(p / 60.0, 2u, 41u) + 0.15 * vnoise(p / 9.0, 40u);
    let side = smoothstep(55.0, 260.0, abs(p.x - 12.0));
    let big = fbm(p / 420.0, 4u, 10u) * 0.5 + 0.6;
    let hills = fbm(p / 130.0 + vec2<f32>(3.1, -7.7), 3u, 20u);
    let r = 1.0 - abs(vnoise(p / 240.0, 30u));
    let wall = big * 70.0 + hills * 16.0 + r * r * 9.0;
    var h = farm + pow(side, 1.4) * max(wall, 0.0);
    let d = river_dist(p);
    h = max(h, 0.25 * smoothstep(RIVER_HALF + 12.0, RIVER_HALF + 3.0, d));
    let bank = smoothstep(RIVER_HALF + 2.2, RIVER_HALF - 0.8, d);
    return h + (WATER_Y - RIVER_DEPTH - h) * bank;
}

// Patches of deep, cool green across the land, 0 to 1.
fn deep(p: vec2<f32>) -> f32 {
    return smoothstep(0.02, 0.32, fbm(p / 230.0 + vec2<f32>(-90.0, 30.0), 3u, 50u));
}

fn srgb(c: vec3<f32>) -> vec3<f32> {
    return pow(c, vec3<f32>(2.2));
}

// how steep the ground is: rise over run
fn slope_of(n: vec3<f32>) -> f32 {
    return sqrt(max(1.0 - n.y * n.y, 0.0)) / max(n.y, 0.05);
}

fn rockiness(slope: f32) -> f32 {
    return smoothstep(0.55, 0.9, slope);
}

// how thickly grass grows, 0 to 1: none in the water or under the buildings,
// worn away on the track, thick and unkempt everywhere else
fn grass_density(p: vec2<f32>, slope: f32, f: f32) -> f32 {
    let bare = smoothstep(0.45, 0.65, fbm(p / 18.0 + vec2<f32>(5.0, 9.0), 2u, 63u));
    let wet = smoothstep(RIVER_HALF + 0.2, RIVER_HALF + 1.4, river_dist(p));
    return (1.0 - rockiness(slope)) * (1.0 - 0.5 * bare) * wet * farm_clear(p) * (1.0 - track_wear(p));
}

// how tall it grows, 0 (lawn) to 1 (hay meadow): left to itself, mostly tall
fn tallness(p: vec2<f32>, f: f32) -> f32 {
    let wild = smoothstep(-0.45, 0.2, fbm(p / 45.0 + vec2<f32>(11.0, 5.0), 2u, 64u));
    // rank by the water
    let bank = smoothstep(RIVER_HALF + 6.0, RIVER_HALF + 1.5, river_dist(p));
    // shorter along the track's middle, where wheels still pass now and then
    let trod = smoothstep(2.6, 0.8, track_dist(p));
    return clamp(mix(0.35, 1.0, wild) + 0.3 * bank - 0.6 * trod, 0.0, 1.0) * (1.0 - 0.3 * f);
}

// The colour of the grass here, linear. Lush green and yellow-green in drifts,
// gold where it's dry, deep blue-green in broad cool patches.
fn meadow_colour(p: vec2<f32>, f: f32) -> vec3<f32> {
    let lush = fbm(p / 70.0 + vec2<f32>(-3.0, 8.0), 2u, 60u);
    let moist = fbm(p / 160.0 + vec2<f32>(40.0, -20.0), 2u, 61u);
    var c = mix(srgb(vec3<f32>(0.30, 0.56, 0.15)), srgb(vec3<f32>(0.55, 0.68, 0.16)), smoothstep(-0.3, 0.35, lush));
    c = mix(c, srgb(vec3<f32>(0.80, 0.66, 0.30)), smoothstep(0.0, 0.3, -moist) * 0.85);
    c = mix(c, srgb(vec3<f32>(0.16, 0.42, 0.22)), f * 0.55);
    return c * (0.9 + 0.2 * vnoise(p / 7.0, 62u));
}

const SOIL = vec3<f32>(0.24, 0.15, 0.07);
const ROCK = vec3<f32>(0.27, 0.25, 0.24);

// How near a point is for the paint pass, written to alpha: 1 close by, where
// there's detail for dabs to sit on, falling to 0 far off (the sky is 0).
fn nearness(dist: f32) -> f32 {
    return 1.0 - smoothstep(60.0, 200.0, dist);
}

// ---------------------------------------------------------------------------
// The farm's shapes. farm.rs appends the functions that list them
// (farm_clear, track_dist, path_dist, farm_sun, farm_indoor).
// ---------------------------------------------------------------------------

fn seg_dist(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>) -> f32 {
    let ab = b - a;
    let t = clamp(dot(p - a, ab) / dot(ab, ab), 0.0, 1.0);
    return distance(p, a + ab * t);
}

// 0 inside a rectangle, rising to 1 just outside it
fn rect_out(p: vec2<f32>, lo: vec2<f32>, hi: vec2<f32>) -> f32 {
    let d = max(lo - p, p - hi);
    let o = length(max(d, vec2<f32>(0.0))) + min(max(d.x, d.y), 0.0);
    return smoothstep(0.0, 0.35, o);
}

// 0 if the ray from o along d passes through the box, else 1
fn box_shade(o: vec3<f32>, d: vec3<f32>, lo: vec3<f32>, hi: vec3<f32>) -> f32 {
    let inv = 1.0 / d;
    let a = (lo - o) * inv;
    let b = (hi - o) * inv;
    let t0 = max(max(min(a.x, b.x), min(a.y, b.y)), min(a.z, b.z));
    let t1 = min(min(max(a.x, b.x), max(a.y, b.y)), max(a.z, b.z));
    return select(1.0, 0.0, t1 > max(t0, 0.0));
}

// a tree's crown: leafy, so some light comes through, less the deeper the ray goes
fn ball_shade(o: vec3<f32>, d: vec3<f32>, c: vec3<f32>, r: f32) -> f32 {
    let oc = c - o;
    let t = dot(oc, d);
    if t < 0.0 {
        return 1.0;
    }
    let b2 = dot(oc, oc) - t * t;
    let chord = 2.0 * sqrt(max(r * r - b2, 0.0));
    return mix(1.0, 0.2, smoothstep(0.0, r * 0.8, chord));
}

// how worn the ground is by wheels and feet, 0 to 1
fn track_wear(p: vec2<f32>) -> f32 {
    let d = track_dist(p);
    // two ruts, a grassy hump between
    let rut = 1.0 - smoothstep(0.16, 0.42, abs(d - 0.8));
    let hump = 0.35 * (1.0 - smoothstep(0.25, 0.5, d));
    let path = 0.85 * (1.0 - smoothstep(0.25, 0.55, path_dist(p)));
    let w = max(max(rut * 0.95, hump), path);
    return clamp(w * (0.85 + 0.3 * vnoise(p / 1.7, 66u)), 0.0, 1.0);
}
