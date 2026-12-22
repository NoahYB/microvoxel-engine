//! The light of the scene, the day/night cycle, and the materials that paint with it.
//!
//! - `TimeOfDay`: tracks the 24-hour clock, day counter, pause state, and
//!   time speed (adjusted from the ESC menu).
//! - `AtmosphereSettings`: adjustable fog density, spooky/mysterious mood, and
//!   render distance (adjusted from the ESC menu).
//! - `Look`: one resource holding the sun, moon, sky light, fog, and exposure,
//!   computed continuously from `TimeOfDay` and shared by Bevy's lights, the
//!   ground, the meadow, the sky dome, and the dream layers.
//! - `Ground`: Bevy's standard material with its colour painted procedurally
//!   from the same fields the grass grows from, so the land under and beyond
//!   the grass is the grass's own colour.
//! - `SkyDome`: a full 24-hour sky with drifting cumulus, sunrise/sunset glow,
//!   moon, and twinkling night stars, whose horizon melts into the fog.

use std::f32::consts::TAU;

use bevy::{
    asset::uuid_handle,
    camera::Exposure,
    light::{NotShadowCaster, NotShadowReceiver},
    mesh::MeshVertexBufferLayoutRef,
    pbr::{DistanceFog, ExtendedMaterial, FogFalloff, MaterialExtension, MaterialPipeline, MaterialPipelineKey},
    prelude::*,
    render::{
        RenderApp,
        extract_resource::ExtractResource,
        render_resource::{AsBindGroup, RenderPipelineDescriptor, SpecializedMeshPipelineError},
    },
    shader::ShaderRef,
};

use crate::{dream::Dream, house, world_shader};

const GROUND_SHADER: Handle<Shader> = uuid_handle!("5f0c3a64-0b0e-4c1e-9d0e-6a3f2b8c1d03");
const SKY_SHADER: Handle<Shader> = uuid_handle!("5f0c3a64-0b0e-4c1e-9d0e-6a3f2b8c1d04");

/// Real-time seconds for one full 24-hour in-game day at 1× speed (6 minutes).
pub const DEFAULT_DAY_LENGTH_SECS: f32 = 360.0;
/// Default starting hour (14:30 — warm sunlit afternoon).
pub const DEFAULT_START_HOUR: f32 = 14.5;

/// Colour character of the distance fog.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum FogMood {
    /// Cool silvery-slate mist: luminous, atmospheric, and quietly mysterious.
    Mysterious,
    /// Deeper eerie teal-indigo haze: moody, overcast, and spooky.
    Haunted,
    /// Follows the natural time-of-day sky horizon palette.
    #[default]
    Natural,
}

impl FogMood {
    pub fn name(self) -> &'static str {
        match self {
            FogMood::Mysterious => "Mysterious",
            FogMood::Haunted => "Haunted",
            FogMood::Natural => "Natural",
        }
    }

    pub fn next(self) -> Self {
        match self {
            FogMood::Mysterious => FogMood::Haunted,
            FogMood::Haunted => FogMood::Natural,
            FogMood::Natural => FogMood::Mysterious,
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "mysterious" | "mist" | "spooky" => Some(FogMood::Mysterious),
            "haunted" | "eerie" | "dark" => Some(FogMood::Haunted),
            "natural" | "clear" | "day" => Some(FogMood::Natural),
            _ => None,
        }
    }
}

/// Adjustable fog & render distance settings (controlled from the ESC menu).
#[derive(Resource, Clone, Debug)]
pub struct AtmosphereSettings {
    /// `0.0` = clear distant haze, `1.0` = thick enveloping mist.
    pub fog_amount: f32,
    /// Colour mood of the mist.
    pub fog_mood: FogMood,
    /// Far render distance in meters (`70.0..=420.0`, default `260.0`).
    pub render_distance: f32,
}

impl Default for AtmosphereSettings {
    fn default() -> Self {
        Self::from_env()
    }
}

impl AtmosphereSettings {
    pub const DEFAULT_FOG: f32 = 0.12;
    pub const DEFAULT_RENDER_DIST: f32 = 260.0;
    pub const MIN_RENDER_DIST: f32 = 70.0;
    pub const MAX_RENDER_DIST: f32 = 420.0;

    pub fn from_env() -> Self {
        let fog_amount = std::env::var("VILLAGE_FOG")
            .ok()
            .and_then(|v| v.parse::<f32>().ok())
            .map(|v| v.clamp(0.0, 1.0))
            .unwrap_or(Self::DEFAULT_FOG);
        let fog_mood = std::env::var("VILLAGE_FOG_MOOD")
            .ok()
            .and_then(|s| FogMood::parse(&s))
            .unwrap_or_default();
        let render_distance = std::env::var("VILLAGE_RENDER_DIST")
            .ok()
            .and_then(|v| v.parse::<f32>().ok())
            .map(|v| v.clamp(Self::MIN_RENDER_DIST, Self::MAX_RENDER_DIST))
            .unwrap_or(Self::DEFAULT_RENDER_DIST);
        Self { fog_amount, fog_mood, render_distance }
    }

    /// Live micro-voxel streaming radius in chunks (`4 m` each), scaled smoothly with render distance.
    pub fn stream_radius_chunks(&self) -> i32 {
        ((self.render_distance / 26.0).round() as i32).clamp(6, 15)
    }

    /// Far stepped-voxel horizon radius in meters.
    pub fn far_radius_m(&self) -> f32 {
        self.render_distance.clamp(Self::MIN_RENDER_DIST, Self::MAX_RENDER_DIST)
    }
}

/// Tracks the in-game 24-hour day/night cycle.
#[derive(Resource, Clone, Debug)]
pub struct TimeOfDay {
    /// Current hour in `[0.0, 24.0)`: 6 = sunrise, 12 = noon, 18 = sunset, 0 = midnight.
    pub hour: f32,
    /// Day number (starts at 1, increments at midnight).
    pub day: u32,
    /// Real-time seconds per full 24-hour cycle.
    pub day_length_secs: f32,
    /// When true, time does not advance automatically.
    pub paused: bool,
    /// Multiplier for time progression & crop growth (`1.0`, `10.0`, `30.0`).
    pub time_speed: f32,
    /// Optional `VILLAGE_EV` override so headless scripts can still lock exposure.
    pub ev_override: Option<f32>,
}

impl Default for TimeOfDay {
    fn default() -> Self {
        Self::from_env(false)
    }
}

impl TimeOfDay {
    /// Parse `VILLAGE_TIME` (numeric hour `0..24` or named phase like `dawn`, `sunset`, `night`)
    /// and `VILLAGE_EV`. In headless screenshot mode, time starts paused so views are consistent.
    pub fn from_env(headless: bool) -> Self {
        let hour = std::env::var("VILLAGE_TIME")
            .ok()
            .and_then(|s| Self::parse_time(&s))
            .unwrap_or(DEFAULT_START_HOUR);
        let ev_override = std::env::var("VILLAGE_EV").ok().and_then(|v| v.parse().ok());
        let day_length_secs = std::env::var("VILLAGE_DAY_SECS")
            .ok()
            .and_then(|v| v.parse::<f32>().ok())
            .filter(|&v| v > 1.0)
            .unwrap_or(DEFAULT_DAY_LENGTH_SECS);
        Self {
            hour: hour.rem_euclid(24.0),
            day: 1,
            day_length_secs,
            paused: headless,
            time_speed: 1.0,
            ev_override,
        }
    }

    pub fn parse_time(raw: &str) -> Option<f32> {
        let s = raw.trim().to_ascii_lowercase();
        if let Ok(h) = s.parse::<f32>() {
            return Some(h.rem_euclid(24.0));
        }
        match s.as_str() {
            "midnight" => Some(0.0),
            "predawn" | "pre-dawn" => Some(5.0),
            "dawn" | "sunrise" => Some(6.25),
            "morning" => Some(9.0),
            "noon" | "midday" => Some(12.0),
            "afternoon" => Some(14.5),
            "golden" | "golden_hour" => Some(17.2),
            "sunset" => Some(17.9),
            "dusk" | "twilight" => Some(19.1),
            "night" => Some(22.5),
            _ => None,
        }
    }

    /// Advance the clock by `delta_hours` (positive or negative), updating `day` on midnight wrap.
    pub fn advance_hours(&mut self, delta_hours: f32) {
        let total = self.hour + delta_hours;
        if total >= 24.0 {
            let wraps = (total / 24.0).floor() as u32;
            self.day = self.day.saturating_add(wraps);
            self.hour = total.rem_euclid(24.0);
        } else if total < 0.0 {
            let wraps = (-total / 24.0).ceil() as u32;
            self.day = self.day.saturating_sub(wraps).max(1);
            self.hour = total.rem_euclid(24.0);
        } else {
            self.hour = total;
        }
    }

    /// Friendly label for the current phase of the day.
    pub fn phase_name(&self) -> &'static str {
        let h = self.hour.rem_euclid(24.0);
        if !(5.25..20.5).contains(&h) {
            "Night"
        } else if h < 7.25 {
            "Dawn"
        } else if h < 11.25 {
            "Morning"
        } else if h < 13.5 {
            "Noon"
        } else if h < 16.75 {
            "Afternoon"
        } else if h < 18.6 {
            "Sunset"
        } else {
            "Dusk"
        }
    }

    /// Formatted clock string for the HUD, e.g. `Day 1  14:30 (Afternoon)`.
    pub fn hud_string(&self) -> String {
        let total_mins = (self.hour.rem_euclid(24.0) * 60.0).floor() as u32;
        let hh = (total_mins / 60) % 24;
        let mm = total_mins % 60;
        let pause_tag = if self.paused { " [paused]" } else { "" };
        format!("Day {}  {:02}:{:02} ({}){}", self.day, hh, mm, self.phase_name(), pause_tag)
    }
}

/// The light: one place for everything that has to agree.
#[derive(Resource, Clone, ExtractResource)]
#[extract_app(RenderApp)]
pub struct Look {
    /// Direction toward the sun (may have negative y at night).
    pub to_sun: Vec3,
    /// Direction toward the moon (opposite the sun).
    pub to_moon: Vec3,
    /// Direction toward the active directional light (sun by day, moon by night, clamped above horizon).
    pub light_dir: Vec3,
    pub sun_colour: Color,
    pub sun_lux: f32,
    /// colour and brightness (cd/m²) of the light from the open sky
    pub sky_light: Color,
    pub sky_brightness: f32,
    /// colour (as seen, after exposure) and density of the haze
    pub fog: Color,
    pub fog_density: f32,
    /// When true, uses `ExponentialSquared` falloff so foreground stays crisp while
    /// mid/far distances dissolve smoothly into mist.
    pub fog_squared: bool,
    /// `0.0..=1.0` sky horizon veil strength passed to `sky.wesl`.
    pub fog_veil: f32,
    /// Subtle directional light inscattering colour inside the fog.
    pub fog_inscatter: Color,
    pub zenith: Color,
    pub ev100: f32,
    /// `0.0` in full day, `1.0` in full night.
    pub night: f32,
    /// `0.0` at noon/midnight, peaks near `1.0` around sunrise and sunset.
    pub twilight: f32,
}

#[derive(Clone, Copy)]
struct SkyKeyframe {
    hour: f32,
    sun_rgb: [f32; 3],
    sun_lux: f32,
    sky_rgb: [f32; 3],
    sky_brightness: f32,
    fog_rgb: [f32; 3],
    fog_density: f32,
    zenith_rgb: [f32; 3],
    ev100: f32,
}

// Daylight is golden all day, not only at its ends. Only the light on things is warm:
// the sky and the haze keep their blues and greens, or the distance turns to smog.
const CRISP_KEYS: &[SkyKeyframe] = &[
    SkyKeyframe {
        hour: 0.0,
        sun_rgb: [0.56, 0.70, 0.98],
        sun_lux: 1_350.0,
        sky_rgb: [0.36, 0.42, 0.62],
        sky_brightness: 720.0,
        fog_rgb: [0.050, 0.070, 0.135],
        fog_density: 0.0024,
        zenith_rgb: [0.012, 0.022, 0.068],
        ev100: 10.35,
    },
    SkyKeyframe {
        hour: 4.8,
        sun_rgb: [0.56, 0.66, 0.92],
        sun_lux: 950.0,
        sky_rgb: [0.28, 0.36, 0.64],
        sky_brightness: 700.0,
        fog_rgb: [0.10, 0.12, 0.22],
        fog_density: 0.0024,
        zenith_rgb: [0.028, 0.048, 0.14],
        ev100: 10.65,
    },
    SkyKeyframe {
        hour: 6.2,
        sun_rgb: [1.0, 0.66, 0.38],
        sun_lux: 14_500.0,
        sky_rgb: [0.76, 0.75, 0.88],
        sky_brightness: 2_100.0,
        fog_rgb: [0.84, 0.66, 0.60],
        fog_density: 0.00215,
        zenith_rgb: [0.18, 0.34, 0.68],
        ev100: 12.1,
    },
    SkyKeyframe {
        hour: 8.5,
        sun_rgb: [1.0, 0.84, 0.62],
        sun_lux: 31_600.0,
        sky_rgb: [0.87, 0.86, 0.85],
        sky_brightness: 3_400.0,
        fog_rgb: [0.77, 0.84, 0.90],
        fog_density: 0.00175,
        zenith_rgb: [0.20, 0.45, 0.85],
        ev100: 12.78,
    },
    SkyKeyframe {
        hour: 12.0,
        sun_rgb: [1.0, 0.88, 0.68],
        sun_lux: 39_800.0,
        sky_rgb: [0.87, 0.86, 0.85],
        sky_brightness: 4_000.0,
        fog_rgb: [0.78, 0.86, 0.91],
        fog_density: 0.0016,
        zenith_rgb: [0.18, 0.45, 0.88],
        ev100: 13.0,
    },
    SkyKeyframe {
        hour: 15.0,
        sun_rgb: [1.0, 0.83, 0.58],
        sun_lux: 34_200.0,
        sky_rgb: [0.87, 0.86, 0.85],
        sky_brightness: 3_400.0,
        fog_rgb: [0.76, 0.84, 0.88],
        fog_density: 0.0019,
        zenith_rgb: [0.20, 0.46, 0.86],
        ev100: 12.9,
    },
    SkyKeyframe {
        hour: 17.8,
        sun_rgb: [1.0, 0.56, 0.28],
        sun_lux: 16_000.0,
        sky_rgb: [0.78, 0.66, 0.82],
        sky_brightness: 2_200.0,
        fog_rgb: [0.88, 0.58, 0.46],
        fog_density: 0.00205,
        zenith_rgb: [0.16, 0.26, 0.58],
        ev100: 12.1,
    },
    SkyKeyframe {
        hour: 19.2,
        sun_rgb: [0.68, 0.58, 0.86],
        sun_lux: 1_500.0,
        sky_rgb: [0.34, 0.40, 0.70],
        sky_brightness: 720.0,
        fog_rgb: [0.18, 0.18, 0.30],
        fog_density: 0.0023,
        zenith_rgb: [0.045, 0.075, 0.20],
        ev100: 10.9,
    },
    SkyKeyframe {
        hour: 21.0,
        sun_rgb: [0.56, 0.70, 0.98],
        sun_lux: 1_350.0,
        sky_rgb: [0.36, 0.42, 0.62],
        sky_brightness: 720.0,
        fog_rgb: [0.050, 0.070, 0.135],
        fog_density: 0.0024,
        zenith_rgb: [0.012, 0.022, 0.068],
        ev100: 10.35,
    },
];

const DREAM_KEYS: &[SkyKeyframe] = &[
    SkyKeyframe {
        hour: 0.0,
        sun_rgb: [0.62, 0.72, 1.0],
        sun_lux: 1_550.0,
        sky_rgb: [0.38, 0.41, 0.66],
        sky_brightness: 770.0,
        fog_rgb: [0.060, 0.072, 0.155],
        fog_density: 0.0022,
        zenith_rgb: [0.016, 0.024, 0.082],
        ev100: 10.35,
    },
    SkyKeyframe {
        hour: 4.8,
        sun_rgb: [0.62, 0.66, 0.96],
        sun_lux: 1_050.0,
        sky_rgb: [0.34, 0.38, 0.72],
        sky_brightness: 750.0,
        fog_rgb: [0.12, 0.13, 0.26],
        fog_density: 0.0022,
        zenith_rgb: [0.036, 0.052, 0.16],
        ev100: 10.65,
    },
    SkyKeyframe {
        hour: 6.2,
        sun_rgb: [1.0, 0.68, 0.44],
        sun_lux: 16_000.0,
        sky_rgb: [0.80, 0.74, 0.94],
        sky_brightness: 2_450.0,
        fog_rgb: [0.88, 0.66, 0.68],
        fog_density: 0.0019,
        zenith_rgb: [0.18, 0.32, 0.72],
        ev100: 12.05,
    },
    SkyKeyframe {
        hour: 8.5,
        sun_rgb: [1.0, 0.84, 0.62],
        sun_lux: 33_200.0,
        sky_rgb: [0.87, 0.86, 0.85],
        sky_brightness: 3_850.0,
        fog_rgb: [0.77, 0.86, 0.90],
        fog_density: 0.00155,
        zenith_rgb: [0.18, 0.40, 0.86],
        ev100: 12.72,
    },
    SkyKeyframe {
        hour: 12.0,
        sun_rgb: [1.0, 0.88, 0.68],
        sun_lux: 40_800.0,
        sky_rgb: [0.87, 0.86, 0.85],
        sky_brightness: 4_400.0,
        fog_rgb: [0.76, 0.87, 0.91],
        fog_density: 0.00145,
        zenith_rgb: [0.17, 0.40, 0.88],
        ev100: 12.92,
    },
    SkyKeyframe {
        hour: 15.0,
        sun_rgb: [1.0, 0.83, 0.58],
        sun_lux: 36_400.0,
        sky_rgb: [0.87, 0.86, 0.85],
        sky_brightness: 4_100.0,
        fog_rgb: [0.77, 0.86, 0.88],
        fog_density: 0.00155,
        zenith_rgb: [0.18, 0.38, 0.86],
        ev100: 12.78,
    },
    SkyKeyframe {
        hour: 17.8,
        sun_rgb: [1.0, 0.58, 0.34],
        sun_lux: 17_500.0,
        sky_rgb: [0.82, 0.64, 0.90],
        sky_brightness: 2_550.0,
        fog_rgb: [0.92, 0.58, 0.58],
        fog_density: 0.0018,
        zenith_rgb: [0.16, 0.22, 0.62],
        ev100: 12.05,
    },
    SkyKeyframe {
        hour: 19.2,
        sun_rgb: [0.74, 0.60, 0.92],
        sun_lux: 1_750.0,
        sky_rgb: [0.40, 0.42, 0.76],
        sky_brightness: 800.0,
        fog_rgb: [0.22, 0.20, 0.36],
        fog_density: 0.0021,
        zenith_rgb: [0.055, 0.078, 0.24],
        ev100: 10.85,
    },
    SkyKeyframe {
        hour: 21.0,
        sun_rgb: [0.62, 0.72, 1.0],
        sun_lux: 1_550.0,
        sky_rgb: [0.38, 0.41, 0.66],
        sky_brightness: 770.0,
        fog_rgb: [0.060, 0.072, 0.155],
        fog_density: 0.0022,
        zenith_rgb: [0.016, 0.024, 0.082],
        ev100: 10.35,
    },
];

fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn lerp3(a: [f32; 3], b: [f32; 3], t: f32) -> Color {
    Color::srgb(
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    )
}

fn sample_keyframes(keys: &[SkyKeyframe], hour: f32) -> (Color, f32, Color, f32, Color, f32, Color, f32) {
    let h = hour.rem_euclid(24.0);
    let n = keys.len();
    let mut i0 = n - 1;
    let mut i1 = 0;
    for i in 0..n {
        let next = (i + 1) % n;
        let h0 = keys[i].hour;
        let h1 = if next == 0 { keys[0].hour + 24.0 } else { keys[next].hour };
        let hh = if h < keys[0].hour { h + 24.0 } else { h };
        if hh >= h0 && hh <= h1 {
            i0 = i;
            i1 = next;
            let span = (h1 - h0).max(1e-4);
            let u = smoothstep(0.0, 1.0, (hh - h0) / span);
            let a = keys[i0];
            let b = keys[i1];
            return (
                lerp3(a.sun_rgb, b.sun_rgb, u),
                a.sun_lux + (b.sun_lux - a.sun_lux) * u,
                lerp3(a.sky_rgb, b.sky_rgb, u),
                a.sky_brightness + (b.sky_brightness - a.sky_brightness) * u,
                lerp3(a.fog_rgb, b.fog_rgb, u),
                a.fog_density + (b.fog_density - a.fog_density) * u,
                lerp3(a.zenith_rgb, b.zenith_rgb, u),
                a.ev100 + (b.ev100 - a.ev100) * u,
            );
        }
    }
    let a = keys[i0];
    let _ = i1;
    (
        Color::srgb(a.sun_rgb[0], a.sun_rgb[1], a.sun_rgb[2]),
        a.sun_lux,
        Color::srgb(a.sky_rgb[0], a.sky_rgb[1], a.sky_rgb[2]),
        a.sky_brightness,
        Color::srgb(a.fog_rgb[0], a.fog_rgb[1], a.fog_rgb[2]),
        a.fog_density,
        Color::srgb(a.zenith_rgb[0], a.zenith_rgb[1], a.zenith_rgb[2]),
        a.ev100,
    )
}

impl Look {
    /// Compute the sun/moon arc, sky palette, fog, and exposure for any hour in `[0, 24)`.
    pub fn at_time(hour: f32, dream_sky: bool) -> Self {
        let h = hour.rem_euclid(24.0);
        // Solar orbit: rises at 6:00 in the east-northeast, arcs across the southern sky,
        // and sets at 18:00 over the western oaks and river.
        let theta = (h - 6.0) / 24.0 * TAU;
        let rise_axis = Vec3::new(0.76, 0.0, -0.65).normalize();
        // Orthogonalized noon axis (~59 deg max elevation, tilted south-southeast)
        let raw_noon = Vec3::new(0.32, 0.85, 0.37);
        let noon_axis = (raw_noon - rise_axis * raw_noon.dot(rise_axis)).normalize();
        let to_sun = (rise_axis * theta.cos() + noon_axis * theta.sin()).normalize();
        let to_moon = -to_sun;

        let keys = if dream_sky { DREAM_KEYS } else { CRISP_KEYS };
        let (sun_colour, base_lux, sky_light, sky_brightness, fog, fog_density, zenith, ev100) =
            sample_keyframes(keys, h);

        // Smoothly fade the directional light to 0 right at the horizon crossing so shadows
        // never snap when handing off from sun to moon (or moon to sun).
        let (active_dir, horizon_fade) = if to_sun.y >= 0.0 {
            (to_sun, smoothstep(0.0, 0.11, to_sun.y))
        } else {
            (to_moon, smoothstep(0.0, 0.14, to_moon.y))
        };
        // Keep directional light slightly above horizon so shadow cascades stay stable.
        let light_dir = Vec3::new(active_dir.x, active_dir.y.max(0.08), active_dir.z).normalize();
        let sun_lux = base_lux * horizon_fade;

        // `night`: 0 in full daylight, 1 once sun is well below horizon
        let night = 1.0 - smoothstep(-0.18, 0.10, to_sun.y);
        // `twilight`: peaks around sunrise and sunset when sun is near the horizon
        let twilight = (1.0 - smoothstep(0.0, 0.34, (to_sun.y - 0.02).abs())).clamp(0.0, 1.0);

        Look {
            to_sun,
            to_moon,
            light_dir,
            sun_colour,
            sun_lux,
            sky_light,
            sky_brightness,
            fog,
            fog_density,
            fog_squared: false,
            fog_veil: 0.0,
            fog_inscatter: Color::NONE,
            zenith,
            ev100,
            night,
            twilight,
        }
    }

    /// Compute the full atmosphere including adjustable fog density and spooky/mysterious mood.
    pub fn at_time_with_atmosphere(hour: f32, dream_sky: bool, atmo: &AtmosphereSettings) -> Self {
        let mut look = Self::at_time(hour, dream_sky);
        let a = atmo.fog_amount.clamp(0.0, 1.0);
        if a <= 0.001 {
            return look;
        }

        // ExponentialSquared keeps foreground crisp (0-12m) while dissolving trees and
        // hills into luminous mist: far across the glen at low settings, a few trees off at high ones.
        look.fog_squared = true;
        look.fog_density = 0.0030 + 0.0275 * a.powf(1.25);
        look.fog_veil = (a * 0.92).clamp(0.0, 0.95);

        let base = look.fog.to_srgba();
        let base_v = Vec3::new(base.red, base.green, base.blue);
        let day_w = (1.0 - look.night) * (1.0 - look.twilight * 0.75);
        let twi_w = look.twilight * (1.0 - look.night * 0.45);
        let ngt_w = look.night;
        let w_sum = (day_w + twi_w + ngt_w).max(1e-4);

        let (mood_target, tint_strength, sun_dim, sky_dim) = match atmo.fog_mood {
            FogMood::Natural => {
                // Soften & cool slightly like natural morning/evening mist
                let lum = base_v.dot(Vec3::new(0.30, 0.59, 0.11));
                let misty = base_v.lerp(Vec3::splat(lum) * Vec3::new(0.95, 0.99, 1.03), 0.35);
                (misty, a * 0.45, 0.22 * a, 0.06 * a)
            }
            FogMood::Mysterious => {
                // Luminous silver-slate by day, lavender-violet at dusk, moonlit slate-teal at night
                let day_col = Vec3::new(0.56, 0.65, 0.71);
                let twi_col = Vec3::new(0.47, 0.41, 0.56);
                let ngt_col = Vec3::new(0.048, 0.082, 0.125);
                let target = (day_col * day_w + twi_col * twi_w + ngt_col * ngt_w) / w_sum;
                (target, (0.28 + 0.52 * a).clamp(0.0, 0.80), 0.34 * a, 0.12 * a)
            }
            FogMood::Haunted => {
                // Moody eerie teal-slate by day, dusky violet-indigo at twilight, deep haunted teal at night
                let day_col = Vec3::new(0.38, 0.49, 0.51);
                let twi_col = Vec3::new(0.28, 0.27, 0.41);
                let ngt_col = Vec3::new(0.028, 0.060, 0.078);
                let target = (day_col * day_w + twi_col * twi_w + ngt_col * ngt_w) / w_sum;
                (target, (0.40 + 0.48 * a).clamp(0.0, 0.88), 0.48 * a, 0.22 * a)
            }
        };

        let fog_v = base_v.lerp(mood_target, tint_strength);
        look.fog = Color::srgb(fog_v.x, fog_v.y, fog_v.z);

        // Gently pull zenith sky & ambient toward the mist so the whole world feels enveloped
        let z = look.zenith.to_srgba();
        let zv = Vec3::new(z.red, z.green, z.blue).lerp(fog_v * 0.92, a * 0.55);
        look.zenith = Color::srgb(zv.x, zv.y, zv.z);

        let sl = look.sky_light.to_srgba();
        let slv = Vec3::new(sl.red, sl.green, sl.blue).lerp(fog_v, tint_strength * 0.5);
        look.sky_light = Color::srgb(slv.x, slv.y, slv.z);

        look.sun_lux *= 1.0 - sun_dim;
        look.sky_brightness *= 1.0 - sky_dim;

        // Soft directional light glow in the mist (warm sunlit halo by day, pale silver halo by night)
        let sc = look.sun_colour.to_srgba();
        let inscatter_rgb = Vec3::new(sc.red, sc.green, sc.blue)
            .lerp(Vec3::new(0.55, 0.72, 0.92), look.night);
        let inscatter_alpha = (0.30 * a * (1.0 - 0.35 * look.night)).clamp(0.0, 0.35);
        look.fog_inscatter = Color::srgba(inscatter_rgb.x, inscatter_rgb.y, inscatter_rgb.z, inscatter_alpha);

        look
    }

    /// Original clear summer afternoon look.
    pub fn crisp() -> Self {
        Self::at_time(DEFAULT_START_HOUR, false)
    }

    /// Dreamlike golden-pastel afternoon look.
    #[allow(dead_code)]
    pub fn dream() -> Self {
        Self::at_time(DEFAULT_START_HOUR, true)
    }
}

impl Default for Look {
    fn default() -> Self {
        Self::crisp()
    }
}

/// Bevy's standard material with its base colour painted by `ground.wesl`.
pub type Ground = ExtendedMaterial<StandardMaterial, GroundPaint>;

#[derive(Asset, AsBindGroup, Reflect, Debug, Clone)]
pub struct GroundPaint {
    /// how far the grass reaches (x), and the width of its fade (y)
    #[uniform(100)]
    pub grass: Vec4,
    /// the field map: dug cells
    #[texture(101)]
    pub field: Handle<Image>,
}

impl MaterialExtension for GroundPaint {
    fn fragment_shader() -> ShaderRef {
        GROUND_SHADER.into()
    }
}

pub fn ground_material(field: Handle<Image>) -> Ground {
    ExtendedMaterial {
        base: StandardMaterial { perceptual_roughness: 0.95, reflectance: 0.15, ..default() },
        extension: GroundPaint { grass: Vec4::new(175.0, 50.0, 0.0, 0.0), field },
    }
}

#[derive(Asset, AsBindGroup, TypePath, Debug, Clone)]
pub struct SkyDome {
    /// xyz: direction toward the sun, w: dream sky factor (0 crisp, 1 dreamy)
    #[uniform(0)]
    pub sun: Vec4,
    /// xyz: direction toward the moon, w: night factor (0 day, 1 night)
    #[uniform(0)]
    pub moon: Vec4,
    /// rgb: horizon/fog colour, a: twilight glow factor (0..1)
    #[uniform(0)]
    pub horizon: Vec4,
    /// rgb: zenith sky colour, a: unused
    #[uniform(0)]
    pub zenith: Vec4,
}

impl Material for SkyDome {
    fn fragment_shader() -> ShaderRef {
        SKY_SHADER.into()
    }

    fn specialize(
        _: &MaterialPipeline,
        descriptor: &mut RenderPipelineDescriptor,
        _: &MeshVertexBufferLayoutRef,
        _: MaterialPipelineKey<Self>,
    ) -> Result<(), SpecializedMeshPipelineError> {
        // seen from inside
        descriptor.primitive.cull_mode = None;
        Ok(())
    }
}

/// Marks the sky dome, which travels with the camera.
#[derive(Component)]
pub struct Sky;

/// Cozy warm lights inside/around the farmhouse that come alive at dusk and night.
#[derive(Component)]
pub struct NightLamp {
    pub day_lumens: f32,
    pub night_lumens: f32,
    pub flicker_amp: f32,
    pub phase: f32,
}

/// How far away the sky is drawn: past everything.
const SKY_RADIUS: f32 = 4000.0;

pub fn spawn_sky(commands: &mut Commands, meshes: &mut Assets<Mesh>, skies: &mut Assets<SkyDome>, look: &Look) {
    let lin = |c: Color| Vec4::from_array(c.to_linear().to_f32_array());
    let mut horizon = lin(look.fog);
    horizon.w = look.twilight;
    let mut zenith = lin(look.zenith);
    zenith.w = look.fog_veil;
    commands.spawn((
        Sky,
        Mesh3d(meshes.add(Sphere::new(SKY_RADIUS).mesh().uv(40, 20))),
        MeshMaterial3d(skies.add(SkyDome {
            sun: look.to_sun.extend(1.0),
            moon: look.to_moon.extend(look.night),
            horizon,
            zenith,
        })),
        Transform::default(),
        NotShadowCaster,
        NotShadowReceiver,
    ));

    if crate::catalog::removed("house_lamps") {
        return;
    }
    // Warm farmhouse hearth fire & porch/hall lamps that glow softly through the windows at night.
    let o = house::HOUSE_ORIGIN;
    for (local_pos, day_lumens, night_lumens, color, range, flicker_amp, phase) in [
        // Crackling hearth fire in the West stone fireplace
        (Vec3::new(-5.55, 0.85, 0.0), 8_000.0, 52_000.0, Color::srgb(1.0, 0.56, 0.22), 14.0, 0.14, 0.0),
        // Warm indoor hall lamp near the piano & south windows
        (Vec3::new(1.8, 2.35, -1.2), 18_000.0, 42_000.0, Color::srgb(1.0, 0.78, 0.48), 14.0, 0.02, 1.7),
        // Warm porch lantern spilling amber light onto the front steps and yard
        (Vec3::new(0.4, 2.25, 5.25), 0.0, 34_000.0, Color::srgb(1.0, 0.72, 0.36), 15.0, 0.03, 3.1),
    ] {
        commands.spawn((
            NightLamp { day_lumens, night_lumens, flicker_amp, phase },
            PointLight {
                intensity: day_lumens,
                color,
                range,
                radius: 0.45,
                shadow_maps_enabled: false,
                ..default()
            },
            Transform::from_translation(o + local_pos),
        ));
    }
}

fn follow_camera(cameras: Query<&GlobalTransform, With<Camera3d>>, mut sky: Query<&mut Transform, With<Sky>>) {
    let Some(eye) = cameras.iter().next() else { return };
    for mut t in &mut sky {
        t.translation = eye.translation();
    }
}

/// Advance `TimeOfDay` each frame according to its pause state and speed multiplier.
fn advance_time_of_day(time: Res<Time>, mut tod: ResMut<TimeOfDay>) {
    let dt = time.delta_secs();
    if !tod.paused {
        let speed = tod.time_speed.max(0.1);
        let hours_per_sec = 24.0 / tod.day_length_secs.max(1.0);
        tod.advance_hours(dt * hours_per_sec * speed);
    }
}

/// Continuously synchronize `Look`, Bevy lights, fog, exposure, sky dome,
/// and farmhouse night lamps from `(TimeOfDay, Dream, AtmosphereSettings)`.
#[allow(clippy::too_many_arguments)]
fn sync_atmosphere(
    time: Res<Time>,
    tod: Res<TimeOfDay>,
    dream: Res<Dream>,
    atmo: Res<AtmosphereSettings>,
    mut look: ResMut<Look>,
    mut ambient: ResMut<GlobalAmbientLight>,
    mut clear: ResMut<ClearColor>,
    mut suns: Query<(&mut DirectionalLight, &mut Transform)>,
    mut cameras: Query<(&mut DistanceFog, &mut Exposure), With<Camera3d>>,
    mut skies: ResMut<Assets<SkyDome>>,
    mut lamps: Query<(&NightLamp, &mut PointLight)>,
) {
    let mut want = Look::at_time_with_atmosphere(tod.hour, dream.sky, &atmo);
    if let Some(ev) = tod.ev_override {
        want.ev100 = ev;
    }
    let look_changed = (look.to_sun - want.to_sun).length_squared() > 1e-8
        || (look.sun_lux - want.sun_lux).abs() > 1e-2
        || (look.fog_density - want.fog_density).abs() > 1e-6
        || look.fog_squared != want.fog_squared
        || (look.fog_veil - want.fog_veil).abs() > 1e-5
        || (look.ev100 - want.ev100).abs() > 1e-4
        || (look.night - want.night).abs() > 1e-5
        || (look.twilight - want.twilight).abs() > 1e-5
        || look.fog != want.fog;
    if look_changed {
        *look = want.clone();
    }

    if ambient.color != want.sky_light || (ambient.brightness - want.sky_brightness).abs() > 1e-2 {
        ambient.color = want.sky_light;
        ambient.brightness = want.sky_brightness;
    }
    if clear.0 != want.fog {
        clear.0 = want.fog;
    }

    let want_sun_rot = Transform::default().looking_to(-want.light_dir, Vec3::Y).rotation;
    for (mut dl, mut tf) in &mut suns {
        if dl.color != want.sun_colour || (dl.illuminance - want.sun_lux).abs() > 1e-2 {
            dl.color = want.sun_colour;
            dl.illuminance = want.sun_lux;
        }
        if tf.rotation.dot(want_sun_rot).abs() < 0.9999999 {
            tf.rotation = want_sun_rot;
        }
    }

    let want_falloff = if want.fog_squared {
        FogFalloff::ExponentialSquared { density: want.fog_density }
    } else {
        FogFalloff::Exponential { density: want.fog_density }
    };
    for (mut fog, mut exp) in &mut cameras {
        let falloff_diff = match (&fog.falloff, &want_falloff) {
            (FogFalloff::Exponential { density: a }, FogFalloff::Exponential { density: b })
            | (FogFalloff::ExponentialSquared { density: a }, FogFalloff::ExponentialSquared { density: b }) => {
                (a - b).abs() > 1e-6
            }
            _ => true,
        };
        if fog.color != want.fog || falloff_diff || fog.directional_light_color != want.fog_inscatter {
            fog.color = want.fog;
            fog.falloff = want_falloff.clone();
            fog.directional_light_color = want.fog_inscatter;
            fog.directional_light_exponent = 10.0;
        }
        if (exp.ev100 - want.ev100).abs() > 1e-4 {
            exp.ev100 = want.ev100;
        }
    }

    let lin = |c: Color| Vec4::from_array(c.to_linear().to_f32_array());
    let sky_flag = if dream.sky { 1.0 } else { 0.0 };
    let want_sky_sun = want.to_sun.extend(sky_flag);
    let want_sky_moon = want.to_moon.extend(want.night);
    let mut horizon = lin(want.fog);
    horizon.w = want.twilight;
    let mut zenith = lin(want.zenith);
    zenith.w = want.fog_veil;
    let sky_dirty = skies.iter().any(|(_, s)| {
        s.sun.distance_squared(want_sky_sun) > 1e-8
            || s.moon.distance_squared(want_sky_moon) > 1e-8
            || s.horizon.distance_squared(horizon) > 1e-8
            || s.zenith.distance_squared(zenith) > 1e-8
    });
    if sky_dirty {
        for (_, sky) in skies.iter_mut() {
            sky.sun = want_sky_sun;
            sky.moon = want_sky_moon;
            sky.horizon = horizon;
            sky.zenith = zenith;
        }
    }

    // Ramp farmhouse hearth & porch lamps up smoothly as twilight turns to night.
    let glow = smoothstep(0.05, 0.75, want.night + want.twilight * 0.45);
    let t = time.elapsed_secs();
    for (lamp, mut pl) in &mut lamps {
        let base = lamp.day_lumens + (lamp.night_lumens - lamp.day_lumens) * glow;
        let flicker = if lamp.flicker_amp > 0.0 && base > 0.0 {
            1.0 + lamp.flicker_amp
                * ((t * 7.3 + lamp.phase).sin() * 0.55 + (t * 13.7 + lamp.phase * 2.1).sin() * 0.45)
        } else {
            1.0
        };
        let want_i = (base * flicker).max(0.0);
        if (pl.intensity - want_i).abs() > 1.0 {
            pl.intensity = want_i;
        }
    }
}

pub struct LightPlugin;

impl Plugin for LightPlugin {
    fn build(&self, app: &mut App) {
        let mut shaders = app.world_mut().resource_mut::<Assets<Shader>>();
        let _ = shaders.insert(&GROUND_SHADER, world_shader(include_str!("ground.wesl"), "ground.wesl"));
        let _ = shaders.insert(&SKY_SHADER, world_shader(include_str!("sky.wesl"), "sky.wesl"));
        app.init_resource::<AtmosphereSettings>()
            .add_plugins((MaterialPlugin::<Ground>::default(), MaterialPlugin::<SkyDome>::default()))
            .add_systems(Update, (advance_time_of_day, sync_atmosphere).chain())
            .add_systems(PostUpdate, follow_camera.before(TransformSystems::Propagate));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn time_of_day_wraps_and_counts_days() {
        let mut tod = TimeOfDay { hour: 23.0, day: 1, ..default() };
        tod.advance_hours(2.5);
        assert_eq!(tod.day, 2);
        assert!((tod.hour - 1.5).abs() < 1e-4);

        tod.advance_hours(-2.5);
        assert_eq!(tod.day, 1);
        assert!((tod.hour - 23.0).abs() < 1e-4);
    }

    #[test]
    fn parse_time_handles_numbers_and_names() {
        assert_eq!(TimeOfDay::parse_time("6.5"), Some(6.5));
        assert_eq!(TimeOfDay::parse_time("26"), Some(2.0));
        assert_eq!(TimeOfDay::parse_time("dawn"), Some(6.25));
        assert_eq!(TimeOfDay::parse_time("sunset"), Some(17.9));
        assert_eq!(TimeOfDay::parse_time("midnight"), Some(0.0));
    }

    #[test]
    fn look_at_time_transitions_cleanly_between_day_and_night() {
        let noon = Look::at_time(12.0, true);
        let sunset = Look::at_time(18.0, true);
        let midnight = Look::at_time(0.0, true);

        assert!(noon.to_sun.y > 0.7, "sun should be high at noon");
        assert!(noon.night < 0.05, "noon should be daytime");
        assert!(noon.sun_lux > 25_000.0);

        assert!(sunset.to_sun.y.abs() < 0.05, "sun should be on the horizon at 18:00");
        assert!(sunset.twilight > 0.8, "twilight should peak at sunset");

        assert!(midnight.to_sun.y < -0.7, "sun should be below horizon at midnight");
        assert!(midnight.to_moon.y > 0.7, "moon should be high at midnight");
        assert!(midnight.night > 0.95, "midnight should be full night");
        assert!(midnight.light_dir.y > 0.5, "active directional light at midnight should be the moon");
        assert!(midnight.ev100 < noon.ev100, "camera exposure should adapt darker at night");
    }
}
