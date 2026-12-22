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
    let up = max(-42.0 - z, 0.0);
    return RIVER_X + 5.0 * sin(z / 37.0) + 2.5 * sin(z / 13.0 + 1.0) + 13.0 * (1.0 - cos(up / 25.0));
}

fn river_spread(p: vec2<f32>) -> f32 {
    let z = p.y;
    let loch = 6.0 * smoothstep(60.0, 88.0, z) + 15.0 * smoothstep(106.0, 136.0, z) - 21.0 * smoothstep(158.0, 192.0, z);
    return loch + smoothstep(26.0, 48.0, abs(z - 3.0)) * 1.5 * vnoise(p / 10.0, 45u);
}

fn river_dist(p: vec2<f32>) -> f32 {
    let slope = 5.0 / 37.0 * cos(p.y / 37.0) + 2.5 / 13.0 * cos(p.y / 13.0 + 1.0) - 13.0 / 25.0 * sin(max(-42.0 - p.y, 0.0) / 25.0);
    return max(abs(p.x - river_x(p.y)) / sqrt(1.0 + slope * slope) - river_spread(p), 0.0);
}

// smoothstep running downhill (WGSL leaves edge0 > edge1 undefined)
fn fall(e0: f32, e1: f32, x: f32) -> f32 {
    return 1.0 - smoothstep(e1, e0, x);
}

fn hillside(p: vec2<f32>) -> f32 {
    let z = p.y;
    let gorge = max(fall(-46.0, -125.0, z), smoothstep(160.0, 215.0, z));
    let rx = river_x(z);
    let west = rx - 13.0 - 21.0 * smoothstep(60.0, 136.0, z) * (1.0 - gorge) - p.x;
    let east = p.x - (56.0 + (rx + 13.0 - 56.0) * gorge);
    let v = max(west, east) + 15.0 * fbm(p / 58.0 + vec2<f32>(3.1, -7.7), 2u, 20u);
    if v <= 0.0 {
        return 0.0;
    }
    let run = select(94.0 - 38.0 * gorge, 78.0 - 24.0 * gorge, west > east);
    let tall = 52.0 * (0.98 + 0.75 * fbm(p / 150.0, 3u, 10u));
    return max(tall, 12.0) * (1.0 - exp(-pow(v / run, 1.55)));
}

fn height(p: vec2<f32>) -> f32 {
    var h = 0.35 + 0.7 * fbm(p / 60.0, 2u, 41u) + 0.15 * vnoise(p / 9.0, 40u);
    let d = river_dist(p);
    let out = distance(p, clamp(p, vec2<f32>(-24.0, -27.0), vec2<f32>(11.0, 17.0)));
    if out > 3.0 {
        let open = smoothstep(3.0, 22.0, out) * smoothstep(RIVER_HALF + 2.0, RIVER_HALF + 17.0, d);
        let knoll = 6.4 * smoothstep(-0.26, 0.46, fbm(p / 33.0 + vec2<f32>(8.0, 2.0), 2u, 42u));
        var up = knoll * open + hillside(p) * smoothstep(3.0, 20.0, out);
        let crag = smoothstep(1.4, 4.2, up) * smoothstep(0.04, 0.20, fbm(p / 36.0 + vec2<f32>(-4.0, 6.0), 2u, 47u)) * (1.0 - 0.7 * smoothstep(84.0, 112.0, p.x));
        if crag > 0.0 {
            let ledge = 2.3 + 5.2 * smoothstep(4.0, 32.0, up);
            let sway = 0.55 * ledge * vnoise(p / 21.0, 46u);
            let jut = 0.5 * (hash2(vec2<i32>(floor(p / 1.5)), 48u) - 0.5) + (0.5 + 0.22 * ledge) * (hash2(vec2<i32>(floor(p / 4.5)), 49u) - 0.5);
            let t = (up + sway + jut) / ledge;
            let f = fract(t);
            let lift = max((f - 0.79) / 0.15 * 3.0, 0.0);
            let face = min((floor(lift) + smoothstep(0.72, 1.0, fract(lift))) / 3.0, 1.0);
            let stepped = (floor(t) + 0.24 * f + 0.76 * face) * ledge - sway;
            up += (max(stepped, 0.0) - up) * crag;
        }
        var td = 1e6;
        td = min(td, seg_dist(p, vec2<f32>(240.0, 14.0), vec2<f32>(120.0, 8.0)));
        td = min(td, seg_dist(p, vec2<f32>(120.0, 8.0), vec2<f32>(60.0, 3.5)));
        td = min(td, seg_dist(p, vec2<f32>(60.0, 3.5), vec2<f32>(25.0, 1.4)));
        td = min(td, seg_dist(p, vec2<f32>(25.0, 1.4), vec2<f32>(6.0, 0.6)));
        td = min(td, seg_dist(p, vec2<f32>(6.0, 0.6), vec2<f32>(2.2, 0.6)));
        let grade = 11.0 * smoothstep(70.0, 240.0, p.x);
        h += grade + (up - grade) * smoothstep(3.0, 15.0 + 31.0 * smoothstep(40.0, 95.0, p.x), td);
    }
    h = max(h, 0.25 * fall(RIVER_HALF + 12.0, RIVER_HALF + 3.0, d));
    let bank = fall(RIVER_HALF + 2.2, RIVER_HALF - 0.8, d);
    h += (WATER_Y - RIVER_DEPTH - h) * bank;
    let islet = distance(p, vec2<f32>(-39.0, 139.0)) + 1.5 * vnoise(p / 4.0, 44u);
    return max(h, WATER_Y - RIVER_DEPTH + 2.7 * fall(10.0, 3.0, islet));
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
    let oak = (1.0 - 0.95 * tree_bare(p)) * (1.0 - 0.35 * tree_shade(p));
    let worn = max(track_wear(p), path_wear(p) * 0.88);
    return (1.0 - rockiness(slope)) * (1.0 - 0.5 * bare) * wet * (1.0 - worn) * oak * house_clear(p);
}

// how tall it grows, 0 (lawn) to 1 (hay meadow): left to itself, mostly tall
fn tallness(p: vec2<f32>, f: f32) -> f32 {
    let wild = smoothstep(-0.45, 0.2, fbm(p / 45.0 + vec2<f32>(11.0, 5.0), 2u, 64u));
    // rank by the water
    let bank = smoothstep(RIVER_HALF + 6.0, RIVER_HALF + 1.5, river_dist(p));
    // shorter along the track's middle and the house footpath
    let trod = max(smoothstep(2.6, 0.8, track_dist(p)), smoothstep(1.3, 0.35, path_dist(p)));
    let shade = 0.45 * tree_shade(p);
    return clamp(mix(0.35, 1.0, wild) + 0.3 * bank - 0.6 * trod - shade, 0.0, 1.0) * (1.0 - 0.3 * f);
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

// How much of the turf at p is turned over, when its cell is `k` of the way
// dug: it goes in clumps, not all at once.
fn dig_mask(p: vec2<f32>, k: f32) -> f32 {
    if k <= 0.0 {
        return 0.0;
    }
    let n = 0.6 * (vnoise(p * 3.0, 77u) * 0.5 + 0.5) + 0.4 * hash2(vec2<i32>(floor(p * 7.0)), 78u);
    let e = k * 1.35;
    return smoothstep(n - 0.12, n + 0.12, e);
}

const SOIL = vec3<f32>(0.24, 0.15, 0.07);
const ROCK = vec3<f32>(0.27, 0.25, 0.24);

// How near a point is for the paint pass, written to alpha: 1 close by, where
// there's detail for dabs to sit on, falling to 0 far off (the sky is 0).
fn nearness(dist: f32) -> f32 {
    return 1.0 - smoothstep(60.0, 200.0, dist);
}

// ---------------------------------------------------------------------------
// The farm's shapes. farm.rs appends `track_dist`, where the track runs.
// ---------------------------------------------------------------------------

fn seg_dist(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>) -> f32 {
    let ab = b - a;
    let t = clamp(dot(p - a, ab) / dot(ab, ab), 0.0, 1.0);
    return distance(p, a + ab * t);
}

// The field map (crops.rs): which 1 m cells have been dug. Each shader that
// reads it binds it as `field`.
const FIELD: i32 = 128;
const FIELD_ORIGIN: vec2<i32> = vec2<i32>(-64, -64);

// how worn the ground is by wheels and feet, 0 to 1
fn track_wear(p: vec2<f32>) -> f32 {
    let d = track_dist(p);
    // two ruts, a grassy hump between
    let rut = 1.0 - smoothstep(0.16, 0.42, abs(d - 0.8));
    let hump = 0.35 * (1.0 - smoothstep(0.25, 0.5, d));
    let w = max(rut * 0.95, hump);
    return clamp(w * (0.85 + 0.3 * vnoise(p / 1.7, 66u)), 0.0, 1.0);
}

fn path_wear(p: vec2<f32>) -> f32 {
    let d = path_dist(p) + 0.14 * vnoise(p * 1.1, 67u);
    return (1.0 - smoothstep(0.18, 0.52, d)) * (0.85 + 0.25 * vnoise(p / 1.3, 68u));
}
