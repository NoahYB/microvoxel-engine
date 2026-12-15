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

fn height(p: vec2<f32>) -> f32 {
    let big = fbm(p / 420.0, 4u, 10u);
    let hills = fbm(p / 130.0 + vec2<f32>(3.1, -7.7), 3u, 20u);
    let r = 1.0 - abs(vnoise(p / 240.0, 30u));
    var h = big * 55.0 + hills * 14.0 + r * r * 9.0 + vnoise(p / 21.0, 40u) * 0.8;
    if h < 0.0 {
        h *= 0.35;
    }
    return h;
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

// how thickly grass grows, 0 to 1
fn grass_density(p: vec2<f32>, slope: f32, f: f32) -> f32 {
    let bare = smoothstep(0.4, 0.62, fbm(p / 18.0 + vec2<f32>(5.0, 9.0), 2u, 63u));
    return (1.0 - rockiness(slope)) * (1.0 - 0.6 * bare);
}

// how tall it grows, 0 (lawn) to 1 (hay meadow)
fn tallness(p: vec2<f32>, f: f32) -> f32 {
    return smoothstep(-0.25, 0.3, fbm(p / 45.0 + vec2<f32>(11.0, 5.0), 2u, 64u)) * (1.0 - 0.3 * f);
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
