//! Procedural trees: a declarative `TreeSpec` driving a unified trunk-to-twig
//! growth skeleton, smooth bark tubes, and painterly single-leaf sprays.
//!
//! Ten curated species presets fit the pastoral summer-valley landscape —
//! moving away from every tree reading as a stunted ancient oak, while keeping
//! the impressionist sunlit foliage that works so well.

use std::collections::{BTreeMap, HashMap};

use bevy::prelude::*;

use crate::farm::{Geo, Tree, srgb};
use crate::terrain::{self, pcg};

// ---------------------------------------------------------------------------
// Species catalogue (10 options for the landscape)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TreeKind {
    MeadowAsh,
    ValleyElm,
    SilverBirch,
    Poplar,
    Willow,
    Beech,
    ScotsPine,
    OrchardApple,
    Linden,
    PastureOak,
}

impl TreeKind {
    pub const ALL: [TreeKind; 10] = [
        TreeKind::MeadowAsh,
        TreeKind::ValleyElm,
        TreeKind::SilverBirch,
        TreeKind::Poplar,
        TreeKind::Willow,
        TreeKind::Beech,
        TreeKind::ScotsPine,
        TreeKind::OrchardApple,
        TreeKind::Linden,
        TreeKind::PastureOak,
    ];

    pub fn word(self) -> &'static str {
        match self {
            TreeKind::MeadowAsh => "ash",
            TreeKind::ValleyElm => "elm",
            TreeKind::SilverBirch => "birch",
            TreeKind::Poplar => "poplar",
            TreeKind::Willow => "willow",
            TreeKind::Beech => "beech",
            TreeKind::ScotsPine => "pine",
            TreeKind::OrchardApple => "apple",
            TreeKind::Linden => "linden",
            TreeKind::PastureOak => "oak",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            TreeKind::MeadowAsh => "Meadow ash",
            TreeKind::ValleyElm => "Valley elm",
            TreeKind::SilverBirch => "Silver birch",
            TreeKind::Poplar => "Lombardy poplar",
            TreeKind::Willow => "River willow",
            TreeKind::Beech => "Woodland beech",
            TreeKind::ScotsPine => "Scots pine",
            TreeKind::OrchardApple => "Orchard apple",
            TreeKind::Linden => "Field linden",
            TreeKind::PastureOak => "Pasture oak",
        }
    }

    pub fn parse(w: &str) -> Option<TreeKind> {
        match w {
            "ash" => Some(TreeKind::MeadowAsh),
            "elm" => Some(TreeKind::ValleyElm),
            "birch" => Some(TreeKind::SilverBirch),
            "poplar" => Some(TreeKind::Poplar),
            "willow" => Some(TreeKind::Willow),
            "beech" => Some(TreeKind::Beech),
            "pine" => Some(TreeKind::ScotsPine),
            "apple" => Some(TreeKind::OrchardApple),
            "linden" => Some(TreeKind::Linden),
            "oak" => Some(TreeKind::PastureOak),
            _ => None,
        }
    }

    /// Approximate crown reach in metres at `size`.
    pub fn reach(self, size: f32) -> f32 {
        self.spec().crown_radius * size + 0.8
    }

    /// Approximate total height in metres at `size`.
    pub fn height(self, size: f32) -> f32 {
        self.spec().height * size
    }

    /// Full architectural recipe for this species.
    pub fn spec(self) -> TreeSpec {
        match self {
            // 1. Tall, airy, graceful pastoral meadow standard
            TreeKind::MeadowAsh => TreeSpec {
                habit: Habit::Excurrent,
                crown_shape: CrownShape::Oval,
                bark_style: BarkStyle::Furrowed,
                height: 18.2,
                clear_bole: 0.29,
                leader_frac: 0.85,
                trunk_radius: 0.42,
                trunk_sway: 0.035,
                stems: 1,
                stem_spread: 0.0,
                flare: 0.28,
                flare_height: 1.4,
                surface_roots: 0,
                gnarl: 0.14,
                taper_power: 0.80,
                bark_base: srgb(0.49, 0.47, 0.42),
                bark_upper: srgb(0.60, 0.58, 0.53),
                moss: 0.16,
                primary_count: 8,
                pitch_min: 0.58, // ~33 deg
                pitch_max: 0.96, // ~55 deg
                arch_curve: 0.12,
                bough_reach: 0.74,
                zigzag: 0.18,
                upward_bias: 0.18,
                colonise_points: 2300,
                weeping_len: 0.0,
                crown_radius: 6.8,
                crown_height: 13.0,
                crown_center_frac: 0.64,
                floor_frac: 0.27,
                lobe_amp: 0.20,
                tier_gaps: 0.0,
                leaf_shade: srgb(0.11, 0.28, 0.18),
                leaf_mid: srgb(0.36, 0.58, 0.14),
                leaf_light: srgb(0.68, 0.78, 0.20),
                leaf_len: (0.28, 0.42),
                leaf_aspect: (0.44, 0.58),
                leaf_budget: 35000.0,
                leaf_scatter: 0.90,
                leaf_droop: 0.0,
                openness_cut: 0.25,
                shadow_blob_scale: 0.85,
            },

            // 2. Soaring cathedral vase — high sweeping fountain arches, wide sunlit umbrella rim
            TreeKind::ValleyElm => TreeSpec {
                habit: Habit::Vase,
                crown_shape: CrownShape::Vase,
                bark_style: BarkStyle::Furrowed,
                height: 20.0,
                clear_bole: 0.30,
                leader_frac: 0.34,
                trunk_radius: 0.56,
                trunk_sway: 0.04,
                stems: 1,
                stem_spread: 0.0,
                flare: 0.38,
                flare_height: 1.7,
                surface_roots: 0,
                gnarl: 0.14,
                taper_power: 0.68,
                bark_base: srgb(0.45, 0.41, 0.36),
                bark_upper: srgb(0.56, 0.52, 0.46),
                moss: 0.20,
                primary_count: 6,
                pitch_min: 0.82, // ~47 deg soaring up
                pitch_max: 1.10, // ~63 deg
                arch_curve: -0.34, // flares gracefully outward at the top like a fountain
                bough_reach: 0.88,
                zigzag: 0.15,
                upward_bias: 0.10,
                colonise_points: 2900,
                weeping_len: 0.0,
                crown_radius: 9.6,
                crown_height: 13.0,
                crown_center_frac: 0.67,
                floor_frac: 0.35,
                lobe_amp: 0.17,
                tier_gaps: 0.0,
                leaf_shade: srgb(0.09, 0.26, 0.18),
                leaf_mid: srgb(0.32, 0.55, 0.12),
                leaf_light: srgb(0.64, 0.76, 0.18),
                leaf_len: (0.30, 0.46),
                leaf_aspect: (0.50, 0.64),
                leaf_budget: 50000.0,
                leaf_scatter: 0.96,
                leaf_droop: 0.10,
                openness_cut: 0.22,
                shadow_blob_scale: 0.95,
            },

            // 3. Slender multi-stem white-barked grove cluster with delicate shimmering foliage
            TreeKind::SilverBirch => TreeSpec {
                habit: Habit::MultiStem,
                crown_shape: CrownShape::Oval,
                bark_style: BarkStyle::Birch,
                height: 16.0,
                clear_bole: 0.30,
                leader_frac: 0.88,
                trunk_radius: 0.18,
                trunk_sway: 0.10,
                stems: 3,
                stem_spread: 0.22,
                flare: 0.16,
                flare_height: 0.7,
                surface_roots: 0,
                gnarl: 0.07,
                taper_power: 0.88,
                bark_base: srgb(0.32, 0.30, 0.28),
                bark_upper: srgb(0.90, 0.88, 0.83),
                moss: 0.05,
                primary_count: 8,
                pitch_min: 0.56,
                pitch_max: 0.92,
                arch_curve: -0.20,
                bough_reach: 0.72,
                zigzag: 0.16,
                upward_bias: 0.10,
                colonise_points: 2100,
                weeping_len: 0.85,
                crown_radius: 4.8,
                crown_height: 11.4,
                crown_center_frac: 0.64,
                floor_frac: 0.27,
                lobe_amp: 0.18,
                tier_gaps: 0.0,
                leaf_shade: srgb(0.16, 0.35, 0.18),
                leaf_mid: srgb(0.46, 0.66, 0.16),
                leaf_light: srgb(0.76, 0.84, 0.24),
                leaf_len: (0.22, 0.33),
                leaf_aspect: (0.56, 0.68),
                leaf_budget: 30000.0,
                leaf_scatter: 0.78,
                leaf_droop: 0.18,
                openness_cut: 0.26,
                shadow_blob_scale: 0.72,
            },

            // 4. Tall narrow vertical windbreak spire — classic pastoral accent
            TreeKind::Poplar => TreeSpec {
                habit: Habit::Excurrent,
                crown_shape: CrownShape::Column,
                bark_style: BarkStyle::Plated,
                height: 23.0,
                clear_bole: 0.14,
                leader_frac: 0.94,
                trunk_radius: 0.37,
                trunk_sway: 0.02,
                stems: 1,
                stem_spread: 0.0,
                flare: 0.26,
                flare_height: 1.2,
                surface_roots: 0,
                gnarl: 0.10,
                taper_power: 0.88,
                bark_base: srgb(0.47, 0.45, 0.41),
                bark_upper: srgb(0.62, 0.60, 0.54),
                moss: 0.10,
                primary_count: 16,
                pitch_min: 1.00, // ~57 deg
                pitch_max: 1.28, // ~73 deg tightly fastigiate
                arch_curve: 0.15,
                bough_reach: 0.75,
                zigzag: 0.14,
                upward_bias: 0.38,
                colonise_points: 2400,
                weeping_len: 0.0,
                crown_radius: 3.1,
                crown_height: 19.6,
                crown_center_frac: 0.56,
                floor_frac: 0.13,
                lobe_amp: 0.14,
                tier_gaps: 0.0,
                leaf_shade: srgb(0.14, 0.31, 0.19),
                leaf_mid: srgb(0.42, 0.61, 0.16),
                leaf_light: srgb(0.74, 0.81, 0.22),
                leaf_len: (0.26, 0.38),
                leaf_aspect: (0.62, 0.78),
                leaf_budget: 38000.0,
                leaf_scatter: 0.68,
                leaf_droop: 0.0,
                openness_cut: 0.18,
                shadow_blob_scale: 0.68,
            },

            // 5. Graceful arching waterside willow with soft continuous cascading curtains
            TreeKind::Willow => TreeSpec {
                habit: Habit::Weeping,
                crown_shape: CrownShape::Weeping,
                bark_style: BarkStyle::Furrowed,
                height: 15.0,
                clear_bole: 0.22,
                leader_frac: 0.29,
                trunk_radius: 0.54,
                trunk_sway: 0.11,
                stems: 1,
                stem_spread: 0.0,
                flare: 0.38,
                flare_height: 1.5,
                surface_roots: 0,
                gnarl: 0.18,
                taper_power: 0.74,
                bark_base: srgb(0.44, 0.41, 0.33),
                bark_upper: srgb(0.56, 0.53, 0.42),
                moss: 0.32,
                primary_count: 7,
                pitch_min: 0.50,
                pitch_max: 0.92,
                arch_curve: -0.34, // strong graceful arch over the top
                bough_reach: 0.80,
                zigzag: 0.18,
                upward_bias: 0.02,
                colonise_points: 2700,
                weeping_len: 3.8,
                crown_radius: 8.0,
                crown_height: 11.8,
                crown_center_frac: 0.60,
                floor_frac: 0.14,
                lobe_amp: 0.15,
                tier_gaps: 0.0,
                leaf_shade: srgb(0.14, 0.31, 0.22),
                leaf_mid: srgb(0.44, 0.60, 0.24),
                leaf_light: srgb(0.72, 0.79, 0.34),
                leaf_len: (0.34, 0.50),
                leaf_aspect: (0.24, 0.34), // slender lance leaves
                leaf_budget: 54000.0,
                leaf_scatter: 0.92,
                leaf_droop: 0.78,
                openness_cut: 0.18,
                shadow_blob_scale: 0.92,
            },

            // 6. Stately smooth silver-barked columnar trunk, broad layered cathedral canopy
            TreeKind::Beech => TreeSpec {
                habit: Habit::Spreading,
                crown_shape: CrownShape::Dome,
                bark_style: BarkStyle::Smooth,
                height: 19.5,
                clear_bole: 0.28,
                leader_frac: 0.68,
                trunk_radius: 0.60,
                trunk_sway: 0.025,
                stems: 1,
                stem_spread: 0.0,
                flare: 0.46,
                flare_height: 1.9,
                surface_roots: 0,
                gnarl: 0.07,
                taper_power: 0.72,
                bark_base: srgb(0.55, 0.54, 0.51),
                bark_upper: srgb(0.67, 0.66, 0.63),
                moss: 0.24,
                primary_count: 8,
                pitch_min: 0.28,
                pitch_max: 0.80,
                arch_curve: 0.04,
                bough_reach: 0.82,
                zigzag: 0.13,
                upward_bias: 0.08,
                colonise_points: 3000,
                weeping_len: 0.0,
                crown_radius: 9.6,
                crown_height: 13.8,
                crown_center_frac: 0.62,
                floor_frac: 0.26,
                lobe_amp: 0.16,
                tier_gaps: 0.18,
                leaf_shade: srgb(0.07, 0.24, 0.17),
                leaf_mid: srgb(0.28, 0.52, 0.11),
                leaf_light: srgb(0.60, 0.74, 0.16),
                leaf_len: (0.30, 0.44),
                leaf_aspect: (0.52, 0.66),
                leaf_budget: 52000.0,
                leaf_scatter: 0.94,
                leaf_droop: 0.04,
                openness_cut: 0.20,
                shadow_blob_scale: 1.0,
            },

            // 7. Tall clean cinnamon-barked trunk with sculpted flat cloud-pad parasol crown
            TreeKind::ScotsPine => TreeSpec {
                habit: Habit::Parasol,
                crown_shape: CrownShape::Parasol,
                bark_style: BarkStyle::Plated,
                height: 18.5,
                clear_bole: 0.58,
                leader_frac: 0.84,
                trunk_radius: 0.39,
                trunk_sway: 0.09,
                stems: 1,
                stem_spread: 0.0,
                flare: 0.26,
                flare_height: 1.3,
                surface_roots: 0,
                gnarl: 0.14,
                taper_power: 0.76,
                bark_base: srgb(0.42, 0.33, 0.27),
                bark_upper: srgb(0.73, 0.45, 0.28), // warm glowing terracotta/cinnamon pine bark
                moss: 0.06,
                primary_count: 8,
                pitch_min: 0.02,
                pitch_max: 0.44,
                arch_curve: 0.22, // wide spreading limbs turning up into flat cloud pads
                bough_reach: 0.88,
                zigzag: 0.22,
                upward_bias: 0.10,
                colonise_points: 2000,
                weeping_len: 0.0,
                crown_radius: 7.0,
                crown_height: 6.4,
                crown_center_frac: 0.80,
                floor_frac: 0.58,
                lobe_amp: 0.28,
                tier_gaps: 0.44,
                leaf_shade: srgb(0.05, 0.18, 0.16),
                leaf_mid: srgb(0.16, 0.37, 0.20),
                leaf_light: srgb(0.36, 0.53, 0.23),
                leaf_len: (0.28, 0.42),
                leaf_aspect: (0.42, 0.58),
                leaf_budget: 34000.0,
                leaf_scatter: 0.76,
                leaf_droop: -0.10,
                openness_cut: 0.24,
                shadow_blob_scale: 0.80,
            },

            // 8. Compact, friendly human-scale homestead fruit tree
            TreeKind::OrchardApple => TreeSpec {
                habit: Habit::Spreading,
                crown_shape: CrownShape::Dome,
                bark_style: BarkStyle::Smooth,
                height: 8.8,
                clear_bole: 0.24,
                leader_frac: 0.34,
                trunk_radius: 0.25,
                trunk_sway: 0.08,
                stems: 1,
                stem_spread: 0.0,
                flare: 0.24,
                flare_height: 0.8,
                surface_roots: 0,
                gnarl: 0.18,
                taper_power: 0.74,
                bark_base: srgb(0.46, 0.40, 0.34),
                bark_upper: srgb(0.56, 0.50, 0.43),
                moss: 0.18,
                primary_count: 6,
                pitch_min: 0.42,
                pitch_max: 0.88,
                arch_curve: -0.05,
                bough_reach: 0.74,
                zigzag: 0.22,
                upward_bias: 0.14,
                colonise_points: 1500,
                weeping_len: 0.0,
                crown_radius: 5.0,
                crown_height: 6.4,
                crown_center_frac: 0.62,
                floor_frac: 0.24,
                lobe_amp: 0.16,
                tier_gaps: 0.0,
                leaf_shade: srgb(0.11, 0.29, 0.17),
                leaf_mid: srgb(0.38, 0.60, 0.15),
                leaf_light: srgb(0.70, 0.80, 0.22),
                leaf_len: (0.24, 0.36),
                leaf_aspect: (0.55, 0.70),
                leaf_budget: 21000.0,
                leaf_scatter: 0.72,
                leaf_droop: 0.04,
                openness_cut: 0.18,
                shadow_blob_scale: 0.82,
            },

            // 9. Full symmetrical heart/teardrop village-green shade tree
            TreeKind::Linden => TreeSpec {
                habit: Habit::Excurrent,
                crown_shape: CrownShape::Teardrop,
                bark_style: BarkStyle::Furrowed,
                height: 18.0,
                clear_bole: 0.22,
                leader_frac: 0.86,
                trunk_radius: 0.47,
                trunk_sway: 0.025,
                stems: 1,
                stem_spread: 0.0,
                flare: 0.30,
                flare_height: 1.4,
                surface_roots: 0,
                gnarl: 0.10,
                taper_power: 0.80,
                bark_base: srgb(0.46, 0.43, 0.39),
                bark_upper: srgb(0.56, 0.53, 0.48),
                moss: 0.16,
                primary_count: 10,
                pitch_min: 0.32,
                pitch_max: 0.88,
                arch_curve: 0.06,
                bough_reach: 0.76,
                zigzag: 0.14,
                upward_bias: 0.14,
                colonise_points: 2700,
                weeping_len: 0.0,
                crown_radius: 7.2,
                crown_height: 14.0,
                crown_center_frac: 0.58,
                floor_frac: 0.20,
                lobe_amp: 0.12,
                tier_gaps: 0.0,
                leaf_shade: srgb(0.10, 0.27, 0.17),
                leaf_mid: srgb(0.37, 0.59, 0.13),
                leaf_light: srgb(0.72, 0.80, 0.20),
                leaf_len: (0.30, 0.44),
                leaf_aspect: (0.64, 0.80), // heart-like broader leaves
                leaf_budget: 48000.0,
                leaf_scatter: 0.90,
                leaf_droop: 0.05,
                openness_cut: 0.18,
                shadow_blob_scale: 0.95,
            },

            // 10. Refined open-field oak — proud, balanced proportions (not stunted!)
            TreeKind::PastureOak => TreeSpec {
                habit: Habit::Spreading,
                crown_shape: CrownShape::Dome,
                bark_style: BarkStyle::Furrowed,
                height: 18.2,
                clear_bole: 0.25,
                leader_frac: 0.45,
                trunk_radius: 0.74,
                trunk_sway: 0.045,
                stems: 1,
                stem_spread: 0.0,
                flare: 0.44,
                flare_height: 1.8,
                surface_roots: 0,
                gnarl: 0.20,
                taper_power: 0.66,
                bark_base: srgb(0.47, 0.42, 0.36),
                bark_upper: srgb(0.58, 0.53, 0.46),
                moss: 0.24,
                primary_count: 7,
                pitch_min: 0.30, // proud ascending & wide-reaching boughs
                pitch_max: 0.86,
                arch_curve: 0.08,
                bough_reach: 0.80,
                zigzag: 0.22,
                upward_bias: 0.12,
                colonise_points: 3100,
                weeping_len: 0.0,
                crown_radius: 10.2,
                crown_height: 13.4,
                crown_center_frac: 0.60,
                floor_frac: 0.23,
                lobe_amp: 0.20,
                tier_gaps: 0.0,
                leaf_shade: srgb(0.08, 0.25, 0.19),
                leaf_mid: srgb(0.33, 0.55, 0.11),
                leaf_light: srgb(0.66, 0.76, 0.17),
                leaf_len: (0.34, 0.50),
                leaf_aspect: (0.50, 0.65),
                leaf_budget: 56000.0,
                leaf_scatter: 1.0,
                leaf_droop: 0.0,
                openness_cut: 0.20,
                shadow_blob_scale: 1.0,
            },
        }
    }
}

// ---------------------------------------------------------------------------
// Declarative tree architecture specification
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Habit {
    /// Continuous central leader with spiralling tiers of ascending limbs.
    Excurrent,
    /// Clean tall trunk splitting into soaring fountain-arched primary boughs.
    Vase,
    /// Balanced open-grown trunk dividing into wide reaching structural limbs.
    Spreading,
    /// Arching scaffold boughs draped with cascading pendulous curtains.
    Weeping,
    /// Tall clean bare trunk opening into high layered cloud-pad boughs.
    Parasol,
    /// Multiple slender curving stems rising from a shared rootstock.
    MultiStem,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CrownShape {
    Oval,
    Vase,
    Column,
    Weeping,
    Dome,
    Parasol,
    Teardrop,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum BarkStyle {
    Furrowed = 0,
    Smooth = 1,
    Plated = 2,
    Birch = 3,
}

/// All structural, bark, and foliage knobs for a tree species.
#[derive(Clone, Copy, Debug)]
pub struct TreeSpec {
    pub habit: Habit,
    pub crown_shape: CrownShape,
    pub bark_style: BarkStyle,

    // Trunk & stems
    pub height: f32,
    /// Fraction of total height that remains a clean bare trunk before branching.
    pub clear_bole: f32,
    /// Fraction of total height reached by the central trunk/leader spine.
    pub leader_frac: f32,
    /// Base trunk radius (above root flare) at size 1.0.
    pub trunk_radius: f32,
    /// Gentle organic S-curve amplitude along the trunk.
    pub trunk_sway: f32,
    /// Number of stems rising from the ground (1 for single trunk, 2-4 for clumps).
    pub stems: usize,
    /// Outward divergence of multi-stem trunks (radians).
    pub stem_spread: f32,
    /// Smooth root-buttress flare amplitude at the ground.
    pub flare: f32,
    /// Decay height of the root flare (metres at size 1).
    pub flare_height: f32,
    /// Optional subtle half-buried surface roots (0 for clean smooth base).
    pub surface_roots: usize,
    /// Surface organic undulation on bark geometry (subtle, never faceted).
    pub gnarl: f32,
    /// Controls limb-to-trunk pipe taper (higher = more slender limbs).
    pub taper_power: f32,
    pub bark_base: Vec3,
    pub bark_upper: Vec3,
    pub moss: f32,

    // Branching
    pub primary_count: usize,
    pub pitch_min: f32,
    pub pitch_max: f32,
    /// Vertical curvature along primary boughs (+ curves upward, - arches downward).
    pub arch_curve: f32,
    /// Fraction of crown radius spanned by scaffold limbs before colonisation.
    pub bough_reach: f32,
    /// Twig irregularity during space colonisation.
    pub zigzag: f32,
    /// Phototropism / upward tendency during colonisation.
    pub upward_bias: f32,
    pub colonise_points: usize,
    /// Length of cascading weeping shoots on outer perimeter (0 = none).
    pub weeping_len: f32,

    // Crown outline
    pub crown_radius: f32,
    pub crown_height: f32,
    pub crown_center_frac: f32,
    pub floor_frac: f32,
    pub lobe_amp: f32,
    /// Horizontal sky gaps between tiers (for pines/layered crowns).
    pub tier_gaps: f32,

    // Foliage
    pub leaf_shade: Vec3,
    pub leaf_mid: Vec3,
    pub leaf_light: Vec3,
    pub leaf_len: (f32, f32),
    pub leaf_aspect: (f32, f32),
    pub leaf_budget: f32,
    pub leaf_scatter: f32,
    /// 0 = normal outward/upward leaf tilt, 1 = vertical hanging willow sprays.
    pub leaf_droop: f32,
    /// Sky-openness threshold below which inner leaves are thinned out.
    pub openness_cut: f32,
    pub shadow_blob_scale: f32,
}

// ---------------------------------------------------------------------------
// Internal growth types
// ---------------------------------------------------------------------------

struct Twig {
    pos: Vec3,
    parent: Option<usize>,
    r: f32,
    kids: Vec<usize>,
    stem_id: usize,
    /// True for lower bare trunk nodes that should not attract colonised twigs.
    clear_trunk: bool,
    /// True for pendulous weeping curtain shoots.
    weeping: bool,
}

struct Envelope {
    shape: CrownShape,
    centre: Vec3,
    radius: f32,
    half_h: f32,
    floor: f32,
    lobe_amp: f32,
    tier_gaps: f32,
    seed: u32,
}

impl Envelope {
    /// Returns normalised radial distance (0 middle .. 1 skin) if `q` is inside.
    fn inside(&self, q: Vec3) -> Option<f32> {
        if q.y < self.floor {
            return None;
        }
        let dy = (q.y - self.centre.y) / self.half_h;
        if dy.abs() > 1.15 {
            return None;
        }
        let rx = (q.x - self.centre.x) / self.radius;
        let rz = (q.z - self.centre.z) / self.radius;
        let horiz = (rx * rx + rz * rz).sqrt();
        let ang = rz.atan2(rx);

        // Organic angular lobing
        let lobe = 1.0
            + self.lobe_amp * terrain::vnoise(Vec2::new(ang * 1.8 + 10.0, dy * 2.2), self.seed)
            + self.lobe_amp * 0.4 * terrain::vnoise(Vec2::new(ang * 4.5, dy * 4.5), self.seed + 1);

        // Optional horizontal cloud-pad tier carving (Scots pine, layered beech)
        let tier = if self.tier_gaps > 0.0 {
            let wave = (dy * 7.5 + terrain::vnoise(Vec2::new(ang * 1.5, 2.0), self.seed + 2) * 1.2).sin();
            1.0 - self.tier_gaps * (0.5 - 0.5 * wave).powf(1.5)
        } else {
            1.0
        };

        let y01 = ((dy + 1.0) * 0.5).clamp(0.0, 1.0); // 0 bottom .. 1 top
        let rho = match self.shape {
            CrownShape::Oval => {
                let squash = if dy < 0.0 { 0.85 } else { 1.0 };
                (horiz * horiz + dy * dy * squash).sqrt()
            }
            CrownShape::Vase => {
                // Narrow near the fork, sweeping wide into a cathedral dome at the top
                let profile = 0.28 + 0.78 * y01.powf(0.55) * (1.0 - 0.16 * (y01 - 0.75).max(0.0).powi(2) * 16.0);
                let cap = if dy > 0.45 { ((dy - 0.45) / 0.58).powi(2) } else { 0.0 };
                let r_norm = horiz / profile.max(0.15);
                (r_norm * r_norm + cap).sqrt()
            }
            CrownShape::Column => {
                // Tall slender flame: widest around 30% up, tapering gracefully to a spire
                let profile = (1.0 - (y01 - 0.28).abs() / 0.78).clamp(0.0, 1.0).powf(0.65);
                if profile < 0.04 {
                    return None;
                }
                let r_norm = horiz / profile;
                let end_cap = if dy.abs() > 0.88 { ((dy.abs() - 0.88) / 0.14).powi(2) } else { 0.0 };
                (r_norm * r_norm + end_cap).sqrt()
            }
            CrownShape::Weeping => {
                // Billowing dome top; lower half stays full as a hanging skirt
                let profile = if dy < 0.0 {
                    0.96 + 0.06 * dy
                } else {
                    (1.0 - dy * dy).max(0.0).sqrt()
                };
                if profile < 0.05 {
                    return None;
                }
                horiz / profile
            }
            CrownShape::Dome => {
                let squash = if dy < 0.0 { 0.75 } else { 1.0 };
                (horiz * horiz + dy * dy * squash).sqrt()
            }
            CrownShape::Parasol => {
                // High flattened umbrella with rounded rim & sunlit upper pads
                let profile = if dy < -0.35 {
                    (1.0 - ((-dy - 0.35) / 0.65).powi(2)).max(0.0).sqrt() * 0.82
                } else if dy > 0.35 {
                    (1.0 - ((dy - 0.35) / 0.65).powi(2)).max(0.0).sqrt()
                } else {
                    1.0
                };
                if profile < 0.05 {
                    return None;
                }
                horiz / profile
            }
            CrownShape::Teardrop => {
                // Full symmetrical heart/egg widest below middle, tapering gently to apex
                let profile = (std::f32::consts::PI * y01.powf(0.75)).sin().max(0.0).powf(0.72);
                if profile < 0.05 {
                    return None;
                }
                horiz / profile
            }
        };

        let limit = (lobe * tier).max(0.15);
        (rho < limit).then_some(rho / limit)
    }

    fn normal(&self, q: Vec3) -> Vec3 {
        let rel = q - self.centre;
        Vec3::new(rel.x / (self.radius * self.radius), rel.y / (self.half_h * self.half_h), rel.z / (self.radius * self.radius))
            .normalize_or(Vec3::Y)
    }
}

struct Rng(u32);

impl Rng {
    fn new(seed: u32) -> Self {
        Rng(pcg(seed ^ 0x5eed_f00d))
    }

    fn rnd(&mut self) -> f32 {
        self.0 = pcg(self.0);
        (self.0 >> 8) as f32 / 16777216.0
    }

    fn range(&mut self, a: f32, b: f32) -> f32 {
        a + (b - a) * self.rnd()
    }

    fn tint(&mut self, c: Vec3, amt: f32) -> Vec3 {
        let k = 1.0 + amt * (self.rnd() - 0.5);
        let warm = 1.0 + 0.28 * amt * (self.rnd() - 0.5);
        c * k * Vec3::new(warm, 1.0, 2.0 - warm)
    }
}

// ---------------------------------------------------------------------------
// Public entry point
// ---------------------------------------------------------------------------

/// Build one tree of `kind` at `at` with scale `size`, `lean`, and `seed`.
/// Returns collision/ground metadata (`Tree`) and its 3 meshes `[BARK, SHADOW_BLOBS, FOLIAGE]`.
pub fn build_tree(kind: TreeKind, at: Vec2, size: f32, lean: Vec2, seed: u32) -> (Tree, [Geo; 3]) {
    let spec = kind.spec();
    let mut rng = Rng::new(seed);
    let mut bark_geo = Geo::default();
    let mut shadow_geo = Geo::default();
    let mut foliage_geo = Geo::default();

    let gy = terrain::height(at);
    let height = spec.height * size;
    let clear_h = height * spec.clear_bole;
    let lean_dir = Vec3::new(lean.x, 1.0, lean.y).normalize();

    let step = (0.48 * size.sqrt()).clamp(0.28, 0.72);
    let mut nodes: Vec<Twig> = Vec::new();
    let mut stem_roots: Vec<(usize, f32)> = Vec::new(); // (root_node_idx, radius_scale)

    // -----------------------------------------------------------------------
    // 1. Trunks / Stems (smooth organic curve from below ground into crown)
    // -----------------------------------------------------------------------
    let stem_count = spec.stems.max(1);
    let base_angle = rng.range(0.0, std::f32::consts::TAU);

    for s in 0..stem_count {
        let (off_xz, spread_dir, r_scale, h_scale) = if stem_count == 1 {
            (Vec2::ZERO, Vec2::ZERO, 1.0, 1.0)
        } else {
            let a = base_angle + (s as f32 + rng.range(-0.18, 0.18)) * std::f32::consts::TAU / stem_count as f32;
            let dir = Vec2::new(a.cos(), a.sin());
            let r_s = if s == 0 { 1.05 } else { rng.range(0.76, 0.96) };
            let h_s = if s == 0 { 1.02 } else { rng.range(0.84, 0.96) };
            (dir * (spec.trunk_radius * size * 1.15), dir, r_s, h_s)
        };

        let stem_at = at + off_xz;
        let stem_gy = terrain::height(stem_at);
        let embed = 0.35 * size;
        let start = Vec3::new(stem_at.x, stem_gy - embed, stem_at.y);
        let stem_h = height * spec.leader_frac * h_scale;
        let n_seg = ((stem_h + embed) / step).ceil().max(5.0) as usize;

        // Smooth single-arch sway direction
        let sway_a = rng.range(0.0, std::f32::consts::TAU);
        let sway_dir = Vec3::new(sway_a.cos(), 0.0, sway_a.sin());
        let sway_amp = spec.trunk_sway * stem_h * rng.range(0.55, 1.25);

        let root_idx = nodes.len();
        stem_roots.push((root_idx, r_scale));

        let mut prev: Option<usize> = None;
        let mut stem_nodes = Vec::with_capacity(n_seg + 1);
        for k in 0..=n_seg {
            let t = k as f32 / n_seg as f32;
            let h_cur = -embed + (stem_h + embed) * t;
            // Smooth S-curve sway + gentle multi-stem outward curve
            let sway = sway_dir * (sway_amp * (std::f32::consts::PI * t).sin() + 0.25 * sway_amp * (std::f32::consts::TAU * t).sin());
            let spread = Vec3::new(spread_dir.x, 0.0, spread_dir.y) * (spec.stem_spread * stem_h * t.powf(0.85));
            let pos = start + lean_dir * (h_cur + embed) + sway + spread;
            let clear = (pos.y - stem_gy) < clear_h * 0.85;
            let id = nodes.len();
            nodes.push(Twig {
                pos,
                parent: prev,
                r: 0.0,
                kids: vec![],
                stem_id: s,
                clear_trunk: clear,
                weeping: false,
            });
            if let Some(p) = prev {
                nodes[p].kids.push(id);
            }
            stem_nodes.push(id);
            prev = Some(id);
        }

        // -------------------------------------------------------------------
        // 2. Primary scaffold boughs (attached directly to stem/leader nodes!)
        // -------------------------------------------------------------------
        let limbs = if stem_count > 1 {
            (spec.primary_count as f32 * 0.65).round().max(4.0) as usize
        } else {
            spec.primary_count
        };
        let crown_r = spec.crown_radius * size * if stem_count > 1 { 0.72 } else { 1.0 };
        let az_start = rng.range(0.0, std::f32::consts::TAU);
        let golden = 2.3999632;

        for i in 0..limbs {
            let u = if limbs <= 1 { 0.5 } else { i as f32 / (limbs - 1) as f32 };
            let attach_frac = match spec.habit {
                Habit::Vase => {
                    // Tight, soaring cathedral fork at the top of the clear trunk
                    0.82 + 0.18 * u
                }
                Habit::Spreading | Habit::Weeping => {
                    // Main crown fork staggered cleanly across upper portion of bole
                    let lo = (spec.clear_bole / spec.leader_frac).clamp(0.45, 0.80);
                    lo + (1.0 - lo) * u
                }
                Habit::Parasol => {
                    // High irregular tiers only in the upper parasol zone
                    let lo = (spec.clear_bole / spec.leader_frac).clamp(0.55, 0.82);
                    lo + (0.98 - lo) * u
                }
                Habit::Excurrent | Habit::MultiStem => {
                    // Spiralling tiers along the full crown portion of the leader
                    let lo = (spec.clear_bole / spec.leader_frac).clamp(0.14, 0.45);
                    lo + (0.94 - lo) * u
                }
            };
            let idx_in_stem = ((attach_frac * (stem_nodes.len() - 1) as f32).round() as usize).min(stem_nodes.len() - 1);
            let parent_id = stem_nodes[idx_in_stem];

            // Stratified azimuth around the trunk; for multi-stem, bias outward away from clump center
            let mut az = match spec.habit {
                Habit::Vase | Habit::Spreading | Habit::Weeping => {
                    az_start + (i as f32 + rng.range(-0.22, 0.22)) * std::f32::consts::TAU / limbs as f32
                }
                Habit::Excurrent | Habit::Parasol | Habit::MultiStem => {
                    az_start + i as f32 * golden + rng.range(-0.25, 0.25)
                }
            };
            if stem_count > 1 && spread_dir.length_squared() > 0.01 {
                // Slightly nudge multi-stem branches outward so clump opens gracefully
                let out_a = spread_dir.y.atan2(spread_dir.x);
                let diff = (out_a - az + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI;
                az += diff * 0.28;
            }

            // Higher tiers ascend steeper and are shorter (natural apical dominance)
            let pitch_t = match spec.habit {
                Habit::Vase => rng.rnd(),
                _ => (u * 0.65 + rng.rnd() * 0.35).clamp(0.0, 1.0),
            };
            let pitch = spec.pitch_min + (spec.pitch_max - spec.pitch_min) * pitch_t;
            let mut dir = Vec3::new(az.cos() * pitch.cos(), pitch.sin(), az.sin() * pitch.cos()).normalize();

            // Bough length shaped by crown silhouette
            let length_profile = match spec.habit {
                Habit::Excurrent | Habit::MultiStem => {
                    if spec.crown_shape == CrownShape::Column {
                        0.75 + 0.35 * (std::f32::consts::PI * u).sin()
                    } else {
                        1.08 - 0.52 * u
                    }
                }
                Habit::Parasol => 0.85 + 0.3 * rng.rnd(),
                Habit::Vase => 0.92 + 0.18 * rng.rnd(),
                Habit::Spreading | Habit::Weeping => 1.05 - 0.28 * u,
            };
            let bough_len = crown_r * spec.bough_reach * length_profile * rng.range(0.85, 1.15);
            let bough_steps = (bough_len / step).ceil().max(3.0) as usize;

            let mut cur_parent = parent_id;
            let mut p = nodes[parent_id].pos;
            let out_horiz = Vec3::new(az.cos(), 0.0, az.sin());

            for k in 1..=bough_steps {
                let bt = k as f32 / bough_steps as f32;
                let jitter = Vec3::new(rng.rnd() - 0.5, rng.rnd() - 0.5, rng.rnd() - 0.5) * (spec.zigzag * 0.55);
                // Smooth arch curvature: e.g. Vase arches outward near the top, Willow arches downward, Pine turns upward at tip
                let curve_y = spec.arch_curve * bt * 0.38;
                let curve_out = if spec.habit == Habit::Vase { 0.16 * bt } else { 0.06 };
                dir = (dir + jitter + Vec3::Y * curve_y + out_horiz * curve_out).normalize_or(Vec3::Y);
                p += dir * step;
                let min_y = terrain::height(p.xz()) + (height * spec.floor_frac * 0.9).max(1.2 * size);
                p.y = p.y.max(min_y);
                let id = nodes.len();
                nodes.push(Twig {
                    pos: p,
                    parent: Some(cur_parent),
                    r: 0.0,
                    kids: vec![],
                    stem_id: s,
                    clear_trunk: false,
                    weeping: false,
                });
                nodes[cur_parent].kids.push(id);
                cur_parent = id;
            }
        }
    }

    // -----------------------------------------------------------------------
    // 3. Crown Envelope & Space Colonisation (secondary & fine branches)
    // -----------------------------------------------------------------------
    let lean_shift = Vec2::new(lean_dir.x, lean_dir.z) * (height * 0.45);
    let env = Envelope {
        shape: spec.crown_shape,
        centre: Vec3::new(at.x + lean_shift.x, gy + height * spec.crown_center_frac, at.y + lean_shift.y),
        radius: spec.crown_radius * size,
        half_h: spec.crown_height * 0.5 * size,
        floor: gy + (height * spec.floor_frac).max(1.0 * size),
        lobe_amp: spec.lobe_amp,
        tier_gaps: spec.tier_gaps,
        seed: pcg(seed ^ 0x91e1_0da5) % 10000,
    };

    let pts_count = (spec.colonise_points as f32 * size.powf(1.35)).max(250.0) as usize;
    let reach = ((2.4 + 0.35 * spec.crown_radius) * size.sqrt().max(0.65)).max(step * 4.5);
    colonise(&mut rng, &mut nodes, &env, &spec, pts_count, step, reach, step * 2.1);

    // -----------------------------------------------------------------------
    // 4. Optional weeping shoots (River Willow curtains & delicate Birch tips)
    // -----------------------------------------------------------------------
    if spec.weeping_len > 0.05 {
        grow_weeping(&mut rng, &mut nodes, &env, spec.weeping_len * size, step * 0.85, gy);
    }

    // -----------------------------------------------------------------------
    // 5. Pipe-model radii calibrated cleanly to each stem's target trunk radius
    // -----------------------------------------------------------------------
    let count = nodes.len();
    let mut tipdist = vec![0u32; count];
    let r_tip = 0.022 * size.sqrt().max(0.55);
    let pipe_exp = 2.35;

    for i in (0..count).rev() {
        if nodes[i].kids.is_empty() {
            nodes[i].r = if nodes[i].weeping { r_tip * 0.72 } else { r_tip };
        } else {
            let sum: f32 = nodes[i].kids.iter().map(|&c| nodes[c].r.powf(pipe_exp)).sum();
            nodes[i].r = sum.powf(1.0 / pipe_exp).max(r_tip);
            tipdist[i] = nodes[i].kids.iter().map(|&c| tipdist[c] + 1).min().unwrap_or(0);
        }
    }

    // Calibrate each stem's subtree smoothly to `spec.trunk_radius * size * r_scale`
    for &(root_idx, r_scale) in &stem_roots {
        let r_raw = nodes[root_idx].r.max(1e-4);
        let r_target = spec.trunk_radius * size * r_scale;
        let ratio = r_target / r_raw;
        let stem_id = nodes[root_idx].stem_id;
        for n in nodes.iter_mut() {
            if n.stem_id == stem_id {
                let frac = (n.r / r_raw).clamp(0.0, 1.0);
                n.r *= ratio.powf(frac.powf(spec.taper_power));
            }
        }
    }

    // Enforce smooth monotonic taper parent -> child (never bulge outward at a fork)
    for i in 0..count {
        if let Some(p) = nodes[i].parent {
            let max_r = nodes[p].r * 0.97;
            if nodes[i].r > max_r {
                nodes[i].r = max_r;
            }
        }
    }

    // -----------------------------------------------------------------------
    // 6. Build smooth continuous wood tubes (trunk flows into thickest bough!)
    // -----------------------------------------------------------------------
    let mut starts: Vec<(usize, Option<usize>, bool)> = stem_roots.iter().map(|&(idx, _)| (idx, None, true)).collect();
    while let Some((first, from, is_root_stem)) = starts.pop() {
        let mut chain: Vec<(Vec3, f32)> = Vec::new();
        if let Some(f) = from {
            // Tuck child branch slightly inside parent centerline with a subtle branch collar
            let collar_r = (nodes[first].r * 1.12).min(nodes[f].r * 0.92);
            chain.push((nodes[f].pos, collar_r));
        }
        let mut i = first;
        loop {
            chain.push((nodes[i].pos, nodes[i].r));
            let Some(&next) = nodes[i].kids.iter().max_by(|a, b| nodes[**a].r.total_cmp(&nodes[**b].r)) else { break };
            for &k in &nodes[i].kids {
                if k != next {
                    starts.push((k, Some(i), false));
                }
            }
            i = next;
        }
        if chain.len() < 2 {
            continue;
        }
        // Skip ultra-thin weeping twigs from thick geometry, keep delicate fine strands
        let r0 = chain[0].1;
        if r0 < 0.012 {
            continue;
        }
        // Smooth interior polyline points so limbs curve organically like real wood
        let smooth_passes = if is_root_stem { 1 } else { 2 };
        let smooth_amt = (0.55 - spec.gnarl * 1.4).clamp(0.18, 0.50);
        for _ in 0..smooth_passes {
            if chain.len() >= 3 {
                let prev_pts: Vec<Vec3> = chain.iter().map(|c| c.0).collect();
                for k in 1..chain.len() - 1 {
                    let avg = (prev_pts[k - 1] + prev_pts[k + 1]) * 0.5;
                    chain[k].0 = prev_pts[k].lerp(avg, smooth_amt);
                }
            }
        }

        let sides = if is_root_stem {
            (28.0 * size).clamp(16.0, 32.0) as u32
        } else if r0 > 0.25 {
            14
        } else if r0 > 0.11 {
            9
        } else if r0 > 0.045 {
            6
        } else {
            4
        };
        let flare = if is_root_stem { spec.flare } else { 0.0 };
        build_tube(&mut rng, &mut bark_geo, &chain, sides, &spec, flare, gy, height);
    }

    // Optional subtle half-buried surface roots (for Beech, Elm, Pasture Oak only)
    if spec.surface_roots > 0 {
        let root_r = spec.trunk_radius * size;
        let root_base_a = rng.range(0.0, std::f32::consts::TAU);
        for i in 0..spec.surface_roots {
            let a = root_base_a + (i as f32 + rng.range(-0.22, 0.22)) / spec.surface_roots as f32 * std::f32::consts::TAU;
            let dir = Vec2::new(a.cos(), a.sin());
            let side = Vec2::new(-dir.y, dir.x);
            let reach_r = rng.range(1.2, 2.2) * root_r * 2.4;
            let pts: Vec<(Vec3, f32)> = (0..6)
                .map(|k| {
                    let t = k as f32 / 5.0;
                    let q = at + dir * (root_r * 0.45 + reach_r * t) + side * (rng.range(-0.14, 0.14) * t);
                    let y = terrain::height(q) + root_r * (0.34 * (1.0 - t).powi(2) - 0.12 - 0.24 * t);
                    (Vec3::new(q.x, y, q.y), root_r * 0.34 * (1.0 - 0.78 * t))
                })
                .collect();
            build_tube(&mut rng, &mut bark_geo, &pts, 9, &spec, 0.0, gy, height);
        }
    }

    // -----------------------------------------------------------------------
    // 7. Painterly foliage sprays + inner shadow-casting blobs
    // -----------------------------------------------------------------------
    let budget = spec.leaf_budget * size.powf(1.85);
    let crown = build_sprays(&mut rng, &mut foliage_geo, &mut shadow_geo, &nodes, &tipdist, &env, &spec, at, size, budget, gy);

    let trunk_collision = spec.trunk_radius * size * (1.0 + spec.flare * 0.45)
        + if stem_count > 1 { spec.trunk_radius * size * 1.1 } else { 0.0 };

    (Tree { at, trunk: trunk_collision, crown }, [bark_geo, shadow_geo, foliage_geo])
}

// ---------------------------------------------------------------------------
// Space colonisation & weeping curtains
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn colonise(
    rng: &mut Rng,
    nodes: &mut Vec<Twig>,
    env: &Envelope,
    spec: &TreeSpec,
    count: usize,
    step: f32,
    reach: f32,
    kill: f32,
) {
    let (lo, hi) = (
        Vec3::new(env.centre.x - env.radius * 1.25, env.floor, env.centre.z - env.radius * 1.25),
        Vec3::new(env.centre.x + env.radius * 1.25, env.centre.y + env.half_h * 1.25, env.centre.z + env.radius * 1.25),
    );
    let mut pts = Vec::with_capacity(count);
    let mut tries = 0;
    while pts.len() < count && tries < count * 50 {
        tries += 1;
        let q = Vec3::new(rng.range(lo.x, hi.x), rng.range(lo.y, hi.y), rng.range(lo.z, hi.z));
        if let Some(rho) = env.inside(q) {
            // Bias points toward outer crown shell so branches spread cleanly into the light
            if rng.rnd() < 0.14 + 0.86 * rho * rho {
                pts.push(q);
            }
        }
    }

    let key = |p: Vec3| (p / reach).floor().as_ivec3();
    let mut grid: HashMap<IVec3, Vec<usize>> = HashMap::new();
    for (i, n) in nodes.iter().enumerate() {
        // Keep bare lower trunks clean: only crown nodes attract new twigs!
        if !n.clear_trunk {
            grid.entry(key(n.pos)).or_default().push(i);
        }
    }

    let mut alive = vec![true; pts.len()];
    for _ in 0..320 {
        let mut pull: BTreeMap<usize, Vec3> = BTreeMap::new();
        for (k, q) in pts.iter().enumerate() {
            if !alive[k] {
                continue;
            }
            let c = key(*q);
            let (mut best, mut bd) = (None, reach * reach);
            for dz in -1..=1 {
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        if let Some(cell) = grid.get(&(c + IVec3::new(dx, dy, dz))) {
                            for &i in cell {
                                let d2 = nodes[i].pos.distance_squared(*q);
                                if d2 < bd {
                                    bd = d2;
                                    best = Some(i);
                                }
                            }
                        }
                    }
                }
            }
            if let Some(i) = best {
                if bd < kill * kill {
                    alive[k] = false;
                } else {
                    *pull.entry(i).or_insert(Vec3::ZERO) += (*q - nodes[i].pos).normalize_or_zero();
                }
            }
        }

        let mut grown = Vec::new();
        for (i, sum) in pull {
            let j = Vec3::new(rng.rnd() - 0.5, rng.rnd() - 0.5, rng.rnd() - 0.5) * spec.zigzag;
            // Inherit a touch of parent heading for fluid curves
            let inertia = nodes[i]
                .parent
                .map(|p| (nodes[i].pos - nodes[p].pos).normalize_or_zero() * 0.28)
                .unwrap_or(Vec3::ZERO);
            let d = (sum.normalize_or(Vec3::Y) + inertia + j + Vec3::Y * spec.upward_bias).normalize_or(Vec3::Y);
            let mut p = nodes[i].pos + d * step;
            p.y = p.y.max(env.floor - step * 0.5);
            if nodes[i].kids.iter().any(|&c| nodes[c].pos.distance(p) < step * 0.5) {
                continue;
            }
            grown.push((i, p));
        }
        if grown.is_empty() {
            break;
        }
        for (i, p) in grown {
            let id = nodes.len();
            let stem_id = nodes[i].stem_id;
            nodes.push(Twig {
                pos: p,
                parent: Some(i),
                r: 0.0,
                kids: vec![],
                stem_id,
                clear_trunk: false,
                weeping: false,
            });
            nodes[i].kids.push(id);
            grid.entry(key(p)).or_default().push(id);
        }
    }
}

fn grow_weeping(rng: &mut Rng, nodes: &mut Vec<Twig>, env: &Envelope, weep_len: f32, step: f32, gy: f32) {
    let tips: Vec<usize> = (0..nodes.len())
        .filter(|&i| {
            nodes[i].kids.is_empty()
                && !nodes[i].clear_trunk
                && env.inside(nodes[i].pos).unwrap_or(1.0) > 0.55
        })
        .collect();

    for tip in tips {
        // Most outer tips cascade at varied depths for a soft, continuous waterfall curtain
        if rng.rnd() > 0.88 {
            continue;
        }
        let len = weep_len * rng.range(0.35, 1.15);
        let steps = (len / step).ceil().max(2.0) as usize;
        let out = (nodes[tip].pos - env.centre).xz().normalize_or(Vec2::X);
        let sway = Vec3::new(out.x * 0.32 + rng.range(-0.14, 0.14), 0.0, out.y * 0.32 + rng.range(-0.14, 0.14));
        let mut cur = tip;
        let mut p = nodes[tip].pos;
        let stem_id = nodes[tip].stem_id;
        for k in 0..steps {
            let t = k as f32 / steps as f32;
            // Arc outward first, then cascade softly downward
            let d = (Vec3::new(0.0, -0.55 - 0.75 * t, 0.0) + sway * (1.0 - 0.75 * t)).normalize();
            let next_p = p + d * step;
            let ground_clear = terrain::height(next_p.xz()).max(gy - 0.3) + 1.0;
            if next_p.y < ground_clear {
                break;
            }
            p = next_p;
            let id = nodes.len();
            nodes.push(Twig {
                pos: p,
                parent: Some(cur),
                r: 0.0,
                kids: vec![],
                stem_id,
                clear_trunk: false,
                weeping: true,
            });
            nodes[cur].kids.push(id);
            cur = id;
        }
    }
}

// ---------------------------------------------------------------------------
// Smooth painterly bark tube builder
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn build_tube(
    rng: &mut Rng,
    g: &mut Geo,
    pts: &[(Vec3, f32)],
    sides: u32,
    spec: &TreeSpec,
    flare: f32,
    gy: f32,
    tree_h: f32,
) {
    let n = pts.len();
    if n < 2 {
        return;
    }
    let ph: Vec<f32> = (0..4).map(|_| rng.range(0.0, std::f32::consts::TAU)).collect();
    let tan: Vec<Vec3> = (0..n)
        .map(|i| (pts[(i + 1).min(n - 1)].0 - pts[i.saturating_sub(1)].0).normalize_or(Vec3::Y))
        .collect();

    let mut x = tan[0].any_orthonormal_vector();
    let mut s = 0.0f32;
    let row = sides as usize + 1;
    let mut grid: Vec<(Vec3, Vec3, f32)> = Vec::with_capacity(n * row); // (pos, radial_dir, along_s)

    for i in 0..n {
        if i > 0 {
            s += pts[i].0.distance(pts[i - 1].0);
        }
        let t = tan[i];
        x = (x - t * x.dot(t)).normalize_or(t.any_orthonormal_vector());
        let y = t.cross(x);
        let h_ground = (pts[i].0.y - gy).max(0.0);
        let flare_decay = if flare > 0.0 { (-h_ground / spec.flare_height.max(0.3)).exp() } else { 0.0 };

        for j in 0..=sides {
            let th = std::f32::consts::TAU * j as f32 / sides as f32;
            let d = x * th.cos() + y * th.sin();
            // Gentle, organic low-frequency shape modulation (NO jagged V-groove facets!)
            let lump = 0.55 * (2.0 * th + ph[0] + 0.25 * s).sin() + 0.35 * (3.0 * th + ph[1] - 0.35 * s).sin();
            // Smooth sculptural root buttresses near the ground
            let buttress = 0.62 + 0.24 * (3.0 * th + ph[2]).cos() + 0.14 * (5.0 * th + ph[3]).cos();
            let fl = flare * buttress * flare_decay;
            let r = pts[i].1 * (1.0 + spec.gnarl * 0.22 * lump + fl);
            grid.push((pts[i].0 + d * r, d, s));
        }
    }

    let moss_col = srgb(0.32, 0.48, 0.14);
    let style_u = spec.bark_style as u32 as f32;
    let b0 = g.pos.len() as u32;

    for i in 0..n {
        for j in 0..row {
            let jp = if j + 1 == row { 1 } else { j + 1 };
            let jm = if j == 0 { row - 2 } else { j - 1 };
            let around = grid[i * row + jp].0 - grid[i * row + jm].0;
            let along = grid[(i + 1).min(n - 1) * row + j].0 - grid[i.saturating_sub(1) * row + j].0;
            let (p, d, along_s) = grid[i * row + j];

            let mut nn = around.cross(along).normalize_or(d);
            if nn.dot(d) < 0.0 {
                nn = -nn;
            }
            // Blend gently toward smooth radial normal so trunks & limbs wrap light cleanly
            nn = nn.lerp(d, 0.42).normalize_or(d);

            // Height gradient along the tree (e.g. dark lower -> glowing cinnamon pine or ivory birch!)
            let above = (p.y - terrain::height(p.xz())).max(0.0);
            let h_frac = match spec.bark_style {
                BarkStyle::Birch => terrain::smoothstep(0.4, 2.6, above),
                BarkStyle::Plated => terrain::smoothstep(tree_h * 0.18, tree_h * 0.52, above),
                _ => terrain::smoothstep(0.0, tree_h * 0.45, above),
            };
            let mut c = spec.bark_base.lerp(spec.bark_upper, h_frac);

            // Smooth world-space painterly tonal shift (zero random triangle confetti!)
            let tone = terrain::vnoise(Vec2::new(p.x * 0.7 + p.z * 0.5, p.y * 0.4), 73);
            c *= 1.0 + 0.08 * tone;

            // Gentle soft darkening right at soil contact
            let foot = terrain::smoothstep(0.0, 0.55, above);
            c *= 0.80 + 0.20 * foot;

            // Soft organic moss on upward-facing bark and damp root base
            if spec.moss > 0.01 {
                let patchy = terrain::vnoise(Vec2::new(p.x + p.y * 0.6, p.z - p.y * 0.6) * 0.8, 121) * 0.5 + 0.5;
                let m = (0.65 * terrain::smoothstep(0.48, 0.90, nn.y) + 0.45 * (1.0 - terrain::smoothstep(0.0, 0.85, above)))
                    * terrain::smoothstep(0.32, 0.74, patchy)
                    * spec.moss;
                c = c.lerp(moss_col, m.min(0.65));
            }

            g.pos.push(p);
            g.nrm.push(nn);
            g.col.push(c);
            g.uv.push(Vec2::new(style_u, along_s));
        }
    }

    for i in 0..n - 1 {
        for j in 0..sides as usize {
            let a = b0 + (i * row + j) as u32;
            let b = a + row as u32;
            g.idx.extend([a, b, a + 1, a + 1, b, b + 1]);
        }
    }
}

// ---------------------------------------------------------------------------
// Painterly single-leaf sprays & inner shadow masses
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn build_sprays(
    rng: &mut Rng,
    foliage: &mut Geo,
    shadow: &mut Geo,
    nodes: &[Twig],
    tipdist: &[u32],
    env: &Envelope,
    spec: &TreeSpec,
    at: Vec2,
    size: f32,
    budget: f32,
    gy: f32,
) -> f32 {
    struct Leaf {
        p: Vec3,
        face: Vec3,
        dir: Vec3,
        flex: f32,
        weeping: bool,
    }

    let grow = (0.38 + 0.62 * size).min(1.05).powf(-0.45);
    let bearing: Vec<usize> = (0..nodes.len())
        .filter(|&i| !nodes[i].clear_trunk && nodes[i].parent.is_some() && (tipdist[i] <= 4 || nodes[i].weeping))
        .collect();
    if bearing.is_empty() {
        return spec.crown_radius * size;
    }

    let weight: Vec<f32> = bearing
        .iter()
        .map(|&i| {
            let shell = env.inside(nodes[i].pos).unwrap_or(1.0).powi(2) + 0.08;
            if nodes[i].weeping { shell * 1.35 } else { shell }
        })
        .collect();
    let total: f32 = weight.iter().sum::<f32>().max(1e-4);
    let reach = env.radius.max(1.0);

    let mut cands = Vec::new();
    let mut carry = 0.0;
    for (&i, &w) in bearing.iter().zip(&weight) {
        let (a, b) = (nodes[nodes[i].parent.unwrap()].pos, nodes[i].pos);
        let along = (b - a).normalize_or(Vec3::Y);
        let is_weep = nodes[i].weeping;
        carry += budget * w / total;
        while carry >= 1.0 {
            carry -= 1.0;
            let scatter = if is_weep { spec.leaf_scatter * 0.72 } else { spec.leaf_scatter };
            let off = Vec3::new(rng.rnd() - 0.5, rng.rnd() - 0.42, rng.rnd() - 0.5) * scatter * size.max(0.55);
            let p = a.lerp(b, rng.rnd()) + off;
            let out2 = (p.xz() - at).normalize_or(Vec2::X);
            let out = Vec3::new(out2.x, 0.0, out2.y);

            let face = if is_weep {
                (out * 0.85 + Vec3::Y * 0.35 + Vec3::new(rng.rnd() - 0.5, rng.rnd() - 0.5, rng.rnd() - 0.5) * 0.9).normalize_or(Vec3::Y)
            } else {
                (Vec3::Y * 0.9 + out * 0.45 + Vec3::new(rng.rnd() - 0.5, rng.rnd() - 0.5, rng.rnd() - 0.5) * 1.1).normalize_or(Vec3::Y)
            };
            let t = face.any_orthonormal_vector();
            let spin = rng.range(0.0, std::f32::consts::TAU);
            let droop_vec = Vec3::Y * (-0.32 - spec.leaf_droop * if is_weep { 1.4 } else { 0.55 });
            let mut dir = Quat::from_axis_angle(face, spin) * t + along * 0.65 + droop_vec;
            dir = (dir - face * dir.dot(face)).normalize_or(t);
            let flex = (0.35 + 0.65 * (p.xz().distance(at) / reach).min(1.0)) * if is_weep { 1.25 } else { 1.0 };
            cands.push(Leaf { p, face, dir, flex, weeping: is_weep });
        }
    }

    let cell = (0.85 * size.max(0.5)).max(0.45);
    let key = |p: Vec3| (p / cell).floor().as_ivec3();
    let mut dense: HashMap<IVec3, u32> = HashMap::new();
    for l in &cands {
        *dense.entry(key(l.p)).or_default() += 1;
    }
    let typical = cands.len() as f32 / dense.len().max(1) as f32;
    let top = env.centre.y + env.half_h;

    let mut kept: Vec<Vec3> = Vec::new();
    let mut crown = 0.0f32;

    for l in cands {
        let sky = (env.normal(l.p) + Vec3::Y * 1.2).normalize();
        let mut over = 0.0;
        for k in 1..=7 {
            over += *dense.get(&key(l.p + sky * cell * k as f32)).unwrap_or(&0) as f32;
        }
        let open = (-over / (4.0 * typical.max(1.0))).exp();
        if open < spec.openness_cut && rng.rnd() > open * 2.8 {
            continue;
        }
        let up = ((l.p.y - gy) / (top - gy).max(1.0)).clamp(0.0, 1.0);
        let lit = rng.tint(spec.leaf_mid.lerp(spec.leaf_light, up.powf(1.4)), 0.28);
        let col = spec.leaf_shade.lerp(lit, open.powf(0.6))
            * rng.range(0.82, 1.15)
            * Vec3::new(rng.range(0.91, 1.11), 1.0, rng.range(0.89, 1.08));

        let n = l.face.lerp(env.normal(l.p), 0.58).normalize();
        let len = rng.range(spec.leaf_len.0, spec.leaf_len.1) * grow * if l.weeping { 1.08 } else { 1.0 };
        let w = len * rng.range(spec.leaf_aspect.0, spec.leaf_aspect.1);
        let side = l.face.cross(l.dir);

        // Folded 6-vertex oval/lance leaf card
        let stem = l.p - l.dir * len * 0.5;
        let tip = l.p + l.dir * len * 0.5;
        let fold = l.face * w * 0.18;
        let l1 = l.p - l.dir * len * 0.15 + side * w * 0.42 - fold;
        let l2 = l.p + l.dir * len * 0.22 + side * w * 0.50 - fold;
        let r1 = l.p - l.dir * len * 0.15 - side * w * 0.42 - fold;
        let r2 = l.p + l.dir * len * 0.22 - side * w * 0.50 - fold;

        let phase = rng.rnd() * 0.999;
        let b = foliage.pos.len() as u32;
        foliage.pos.extend([stem, l1, l2, tip, r2, r1]);
        foliage.nrm.extend([n; 6]);
        foliage.col.extend([col * 0.85, col, col * 1.04, col * 1.08, col * 1.04, col]);
        let tip_uv = Vec2::new(l.flex, phase + 2.0);
        foliage.uv.extend([Vec2::new(l.flex, phase), tip_uv, tip_uv, tip_uv, tip_uv, tip_uv]);
        foliage.idx.extend([b, b + 1, b + 5, b + 1, b + 2, b + 4, b + 1, b + 4, b + 5, b + 2, b + 3, b + 4]);

        kept.push(l.p);
        crown = crown.max(l.p.xz().distance(at));
    }

    // Inner shadow-casting blobs (invisible to camera, cast crisp soft crown shadow)
    let big = (2.1 * size.max(0.5) * spec.shadow_blob_scale).max(0.9);
    let mut mass: BTreeMap<(i32, i32, i32), (Vec3, u32)> = BTreeMap::new();
    for p in &kept {
        let c = (*p / big).floor().as_ivec3();
        let e = mass.entry((c.x, c.y, c.z)).or_insert((Vec3::ZERO, 0));
        e.0 += *p;
        e.1 += 1;
    }
    let avg = kept.len() as f32 / mass.len().max(1) as f32;
    for (_, (sum, n)) in mass {
        if (n as f32) < avg * 0.95 {
            continue;
        }
        let r = big * 0.42 * (n as f32 / avg.max(1.0)).min(1.4).powf(0.33);
        add_shadow_blob(shadow, sum / n as f32, Vec3::new(r, r * 0.78, r));
    }

    crown + 0.5
}

fn add_shadow_blob(g: &mut Geo, centre: Vec3, radius: Vec3) {
    let (sectors, stacks) = (7u32, 4u32);
    let base = g.pos.len() as u32;
    let col = srgb(0.12, 0.25, 0.08);
    for st in 0..=stacks {
        let phi = std::f32::consts::PI * st as f32 / stacks as f32;
        for se in 0..=sectors {
            let th = std::f32::consts::TAU * se as f32 / sectors as f32;
            let d = Vec3::new(phi.sin() * th.cos(), phi.cos(), phi.sin() * th.sin());
            g.pos.push(centre + d * radius);
            g.nrm.push(d);
            g.col.push(col);
        }
    }
    let row = sectors + 1;
    for st in 0..stacks {
        for se in 0..sectors {
            let a = base + st * row + se;
            let b = a + row;
            g.idx.extend([a, b, a + 1, a + 1, b, b + 1]);
        }
    }
}
