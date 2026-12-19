//! How the finished picture is laid down on the screen, after tone mapping.
//!
//! - `Clean`: as rendered.
//! - `Pixels`: drawn at a low resolution in big square pixels, each colour
//!   rounded to a small set of levels with an ordered dither, so in-between
//!   colours are mixed by the eye from neighbouring pixels.
//! - `Dots`: a light touch of pointillism. Small round dabs, laid in a loose
//!   overlapping grid, each leaning by chance toward a purer colour so a patch
//!   of dabs still averages out to the colour beneath, with the picture's own
//!   detail showing through.
//!
//! P cycles the style, [ and ] change the dot or pixel size.

use bevy::{
    asset::uuid_handle,
    core_pipeline::{
        Core3dSystems,
        fullscreen_material::{FullscreenMaterial, FullscreenMaterialPlugin},
        tonemapping::tonemapping,
    },
    ecs::{
        schedule::ScheduleConfigs,
        system::BoxedSystem,
    },
    prelude::*,
    render::{RenderApp, extract_component::ExtractComponent, render_resource::ShaderType},
    shader::ShaderRef,
};

const PAINT_SHADER: Handle<Shader> = uuid_handle!("5f0c3a64-0b0e-4c1e-9d0e-6a3f2b8c1d05");

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Style {
    #[default]
    Clean,
    Pixels,
    Dots,
}

impl Style {
    pub const ALL: [Style; 3] = [Style::Clean, Style::Pixels, Style::Dots];

    pub fn name(self) -> &'static str {
        match self {
            Style::Clean => "clean",
            Style::Pixels => "pixels",
            Style::Dots => "dots",
        }
    }

    pub fn parse(s: &str) -> Option<Style> {
        Style::ALL.into_iter().find(|v| v.name() == s)
    }
}

/// Toggle for cozy soft voxel shading & gentle painterly edge-softening (`H` key, `VILLAGE_COZY=0|1`).
#[derive(Resource, Clone, Copy, Debug, PartialEq, Eq)]
pub struct CozyShading {
    pub enabled: bool,
}

impl Default for CozyShading {
    fn default() -> Self {
        let enabled = std::env::var("VILLAGE_COZY")
            .ok()
            .map(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off" | "no"))
            .unwrap_or(true);
        Self { enabled }
    }
}

/// The paint settings, on the camera.
#[derive(Component, ExtractComponent, Clone, Copy, ShaderType, Default)]
#[extract_app(RenderApp)]
pub struct Paint {
    /// 0 clean, 1 pixels, 2 dots
    pub mode: f32,
    /// pixel or dot size, in screen pixels
    pub size: f32,
    /// colour levels per channel
    pub levels: f32,
    /// saturation boost
    pub saturation: f32,
    /// x: dreamy soft-glow & star-cross halation (0 or 1), y: cozy painterly edge-soften (0 or 1), zw: reserved
    pub dream: Vec4,
}

impl Paint {
    pub fn new(style: Style, screen_height: f32, scale: f32, dream_glow: bool, cozy_soft: bool) -> Paint {
        // sized to the screen, so the picture reads the same in a window or a render
        let unit = (screen_height / 420.0).max(1.0) * scale;
        let dream = Vec4::new(
            if dream_glow { 1.0 } else { 0.0 },
            if cozy_soft { 1.0 } else { 0.0 },
            0.0,
            0.0,
        );
        match style {
            Style::Clean => Paint { mode: 0.0, size: 1.0, levels: 256.0, saturation: 1.0, dream },
            Style::Pixels => Paint { mode: 1.0, size: (unit * 1.2).round().max(2.0), levels: 14.0, saturation: 1.1, dream },
            Style::Dots => Paint { mode: 2.0, size: unit.max(3.0), levels: 7.0, saturation: 1.08, dream },
        }
    }
}

impl FullscreenMaterial for Paint {
    fn fragment_shader() -> ShaderRef {
        PAINT_SHADER.into()
    }

    // after tone mapping: the dither works on the colours as displayed
    fn schedule_configs(system: ScheduleConfigs<BoxedSystem>) -> ScheduleConfigs<BoxedSystem> {
        system.in_set(Core3dSystems::PostProcess).after(tonemapping)
    }
}

pub struct PaintPlugin;

impl Plugin for PaintPlugin {
    fn build(&self, app: &mut App) {
        let _ = app.world_mut().resource_mut::<Assets<Shader>>().insert(&PAINT_SHADER, Shader::from_wesl(include_str!("paint.wesl"), "village_game/paint.wesl"));
        app.init_resource::<CozyShading>()
            .add_plugins(FullscreenMaterialPlugin::<Paint>::default());
    }
}
