// A full 24-hour painterly sky: deep blue overhead by day, glowing peach-amber
// at sunrise and sunset, and velvety indigo studded with twinkling stars and a
// luminous moon at night. Drifting cumulus clouds pick up golden sun rims by day,
// coral-rose edges at twilight, and cool silver moonlight after dark. The values
// are as seen (after exposure), like the fog's. The sky writes alpha 0, which
// tells the paint pass where it is. world.wgsl is appended.

import bevy_pbr::render::{
    forward_io::VertexOutput,
    mesh_view_bindings::{view, globals},
};

struct Sky {
    // xyz: direction toward the sun, w: dream sky factor (0 crisp, 1 dreamy opalescent)
    sun: vec4<f32>,
    // xyz: direction toward the moon, w: night factor (0 full day, 1 full night)
    moon: vec4<f32>,
    // rgb: horizon/fog colour, a: twilight glow factor (0..1 around sunrise/sunset)
    horizon: vec4<f32>,
    // rgb: zenith sky colour, a: fog veil strength (0 clear, 1 thick mist)
    zenith: vec4<f32>,
}
@group(constants::MATERIAL_BIND_GROUP) @binding(0) var<uniform> sky: Sky;

fn clouds_at(uv: vec2<f32>) -> f32 {
    // big soft masses, broken up at their edges
    let base = fbm(uv * 0.55, 3u, 90u);
    let detail = fbm(uv * 2.3 + vec2<f32>(4.0, 1.0), 2u, 95u);
    return base + 0.25 * detail;
}

fn clouds_coarse(uv: vec2<f32>) -> f32 {
    return fbm(uv * 0.55, 3u, 90u);
}

fn sky_hash2(p: vec2<i32>, salt: u32) -> f32 {
    let s1 = (bitcast<u32>(p.x) * 73856093u) ^ (bitcast<u32>(p.y) * 19349663u) ^ (salt * 0x9e3779b9u);
    let s2 = s1 * 747796405u + 2891336453u;
    let w = ((s2 >> ((s2 >> 28u) + 4u)) ^ s2) * 277803737u;
    return f32(((w >> 22u) ^ w) >> 8u) / 16777216.0;
}

fn star_layer(d: vec3<f32>, scale: f32, threshold: f32, salt: u32, brightness: f32, cs: f32, cm: f32) -> vec3<f32> {
    let az = atan2(d.z, d.x);
    let el = asin(clamp(d.y, 0.0, 1.0));
    let grid = vec2<f32>(az * scale, el * scale);
    let cell = vec2<i32>(floor(grid));
    let f = fract(grid) - 0.5;
    let r = sky_hash2(cell, salt);
    if r <= threshold {
        return vec3<f32>(0.0);
    }
    let off = vec2<f32>(sky_hash2(cell, salt + 10u) - 0.5, sky_hash2(cell, salt + 22u) - 0.5) * 0.55;
    let dist = length(f - off);
    let twinkle = 0.45 + 0.55 * pow(0.5 + 0.5 * sin(globals.time * (1.6 + 2.8 * r) + sky_hash2(cell, salt + 34u) * 6.2831853), 3.0);
    let horizon_fade = smoothstep(0.05, 0.35, d.y);
    let glare_fade = (1.0 - smoothstep(0.65, 0.92, cs)) * (1.0 - smoothstep(0.992, 0.999, cm));
    let core = smoothstep(0.11, 0.014, dist);
    let tint_r = sky_hash2(cell, salt + 46u);
    let star_col = mix(vec3<f32>(1.0, 0.92, 0.78), vec3<f32>(0.78, 0.88, 1.0), tint_r);
    return star_col * core * horizon_fade * glare_fade * twinkle * brightness;
}

@fragment
fn fragment(in: VertexOutput) -> @location(0) vec4<f32> {
    let d = normalize(in.world_position.xyz - view.world_position);
    let to_sun = normalize(sky.sun.xyz);
    let to_moon = normalize(sky.moon.xyz);
    let dream = clamp(sky.sun.w, 0.0, 1.0);
    let night = clamp(sky.moon.w, 0.0, 1.0);
    let day = 1.0 - night;
    let twilight = clamp(sky.horizon.a, 0.0, 1.0);
    let fog_veil = clamp(sky.zenith.a, 0.0, 1.0);
    let up = max(d.y, 0.0);

    // Base horizon-to-zenith gradient
    let grad_pow = mix(mix(0.55, 0.68, dream), 0.48, night);
    var c = mix(sky.horizon.rgb, sky.zenith.rgb, pow(smoothstep(0.0, 1.0, up), grad_pow));

    // Sunrise / sunset warm horizon glow concentrated toward the sun's azimuth
    if twilight > 0.005 {
        let sun_horiz = normalize(vec3<f32>(to_sun.x, 0.0, to_sun.z) + vec3<f32>(1e-5, 0.0, 0.0));
        let d_horiz = normalize(vec3<f32>(d.x, 0.0, d.z) + vec3<f32>(1e-5, 0.0, 0.0));
        let sun_az = max(dot(d_horiz, sun_horiz), 0.0);
        let band = exp(-up * 5.2);
        let glow_dir = 0.25 + 0.75 * pow(sun_az, 2.2);
        let sunset_col = mix(vec3<f32>(1.0, 0.42, 0.16), vec3<f32>(0.98, 0.50, 0.44), dream);
        c += sunset_col * band * glow_dir * twilight * 0.65;
    }

    // Opalescent peach-rose / lavender horizon band in daytime dream mode
    if dream > 0.01 && day > 0.01 {
        let band = exp(-up * 6.5);
        let opalescent = mix(vec3<f32>(0.98, 0.72, 0.68), vec3<f32>(0.78, 0.70, 0.98), 0.5 + 0.5 * sin(atan2(d.z, d.x) * 2.0 + 0.8));
        c = mix(c, opalescent * 0.92, band * 0.12 * dream * day);
    }

    // The sun's glow and disc (smoothly fades out as sun dips below horizon)
    let cs = max(dot(d, to_sun), 0.0);
    let sun_vis = smoothstep(-0.04, 0.05, to_sun.y);
    let sun_low = 1.0 - smoothstep(0.0, 0.35, max(to_sun.y, 0.0));
    if sun_vis > 0.001 {
        let high_tint = mix(vec3<f32>(1.0, 0.85, 0.60), vec3<f32>(1.0, 0.78, 0.66), dream);
        let low_tint = vec3<f32>(1.0, 0.52, 0.22);
        let glow_tint = mix(high_tint, low_tint, sun_low);
        c += glow_tint * (mix(0.25, 0.40, dream) * pow(cs, mix(8.0, 5.0, dream)) + mix(0.6, 0.85, dream) * pow(cs, 48.0)) * sun_vis;
        // the disc far brighter than anything else, so it blooms
        let disc_col = mix(vec3<f32>(90.0, 84.0, 75.0), vec3<f32>(65.0, 34.0, 14.0), sun_low * 0.85);
        c = mix(c, disc_col, smoothstep(0.9993, 0.9996, cs) * sun_vis);
        c += mix(vec3<f32>(1.0, 0.9, 0.7), vec3<f32>(1.0, 0.6, 0.3), sun_low) * 3.0 * pow(cs, 900.0) * sun_vis;
    }

    // Moon: follows `to_moon` opposite the sun, glowing crisply at night
    let cm = max(dot(d, to_moon), 0.0);
    let moon_vis = smoothstep(-0.04, 0.06, to_moon.y) * max(night, dream * 0.35);
    if moon_vis > 0.005 && cm > 0.94 {
        let halo = pow(cm, 32.0) * 0.22 + pow(cm, 240.0) * 0.45;
        let disc = smoothstep(0.9984, 0.9989, cm);
        // Subtle crescent/gibbous shading on the moon disc
        let cut_dir = normalize(to_moon + vec3<f32>(0.020, 0.010, 0.008));
        let cut = smoothstep(0.9985, 0.9990, dot(d, cut_dir));
        let lit_face = mix(disc, max(disc - cut * 0.55, 0.0), 0.65);
        let moon_col = vec3<f32>(1.15, 1.22, 1.42);
        c += moon_col * (halo * (0.4 + 0.6 * night) + lit_face * mix(0.85, 2.6, night)) * moon_vis;
    }

    // Starfield: rich multi-layer twinkling stars at night + faint daytime dream stars
    // (stars belong to the night: by day they only read as specks)
    let star_vis = smoothstep(0.18, 0.88, night);
    if star_vis > 0.01 && d.y > 0.04 {
        // Primary bright constellations
        let stars_bright = star_layer(d, 44.0, mix(0.962, 0.935, night), 201u, mix(1.4, 2.8, night), cs, cm);
        c += stars_bright * star_vis;
        // Finer faint star dust that appears once night deepens
        if night > 0.25 {
            let stars_fine = star_layer(d, 86.0, 0.955, 409u, 1.35, cs, cm);
            c += stars_fine * smoothstep(0.25, 0.9, night);
        }
    }

    // Clouds on a flat layer overhead, drifting slowly
    if d.y > 0.0 {
        let uv = d.xz / (d.y + 0.06) * 1.6 + vec2<f32>(globals.time * 0.004, globals.time * 0.0015);
        let n = clouds_at(uv);
        let cover = smoothstep(0.12, 0.42, n) * smoothstep(0.0, 0.1, d.y);
        if cover > 0.001 {
            // Lit from whichever celestial body is above the horizon
            let active_xz = select(to_moon.xz, to_sun.xz, to_sun.y >= 0.0);
            let toward = normalize(active_xz + 1e-4) * 0.12;
            let shade = clamp(0.55 + (n - clouds_coarse(uv + toward)) * 4.0, 0.0, 1.0);

            // Day cloud palette
            let day_dark = mix(vec3<f32>(0.58, 0.66, 0.82), vec3<f32>(0.68, 0.60, 0.82), dream);
            let day_lit = mix(vec3<f32>(1.08, 1.04, 0.98), vec3<f32>(1.22, 1.08, 1.06), dream);
            // Twilight cloud palette (warm coral/gold rims, dusty purple undersides)
            let twi_dark = vec3<f32>(0.34, 0.25, 0.42);
            let twi_lit = mix(vec3<f32>(1.15, 0.62, 0.38), vec3<f32>(1.20, 0.65, 0.56), dream);
            // Night cloud palette (velvety dark indigo with faint silver moonlight rim)
            let ngt_dark = vec3<f32>(0.022, 0.032, 0.065);
            let ngt_lit = vec3<f32>(0.095, 0.125, 0.21);

            var cloud_dark = mix(day_dark, twi_dark, twilight * 0.85);
            var cloud_lit = mix(day_lit, twi_lit, twilight * 0.90);
            cloud_dark = mix(cloud_dark, ngt_dark, night);
            cloud_lit = mix(cloud_lit, ngt_lit, night);

            let lit = mix(cloud_dark, cloud_lit, shade);
            // thinner, hazier clouds low down
            let far = mix(sky.horizon.rgb, lit, smoothstep(0.0, 0.25, d.y));
            let sun_rim = mix(vec3<f32>(1.0, 0.8, 0.5), vec3<f32>(1.0, 0.55, 0.35), twilight)
                * mix(0.3, 0.55, max(dream, twilight)) * pow(cs, 5.0) * sun_vis;
            let moon_rim = vec3<f32>(0.32, 0.42, 0.68) * 0.35 * pow(cm, 8.0) * night * smoothstep(-0.02, 0.08, to_moon.y);
            let cloud_alpha = cover * mix(0.95, 0.68, night);
            c = mix(c, far + sun_rim + moon_rim, cloud_alpha);
        }
        // Mysterious mist veil rising softly from the horizon, hiding the seam where
        // the reduced render distance dissolves into the fog.
        if fog_veil > 0.005 {
            let mist_height = exp(-up * mix(9.5, 2.3, fog_veil));
            let veil = clamp(mist_height * (0.35 + 0.65 * fog_veil), 0.0, 1.0);
            c = mix(c, sky.horizon.rgb, veil);
        }
    } else {
        c = sky.horizon.rgb;
    }
    // alpha 0 marks the sky, so the paint pass can leave it smooth
    return vec4<f32>(c, 0.0);
}
