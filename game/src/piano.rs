//! The antique upright piano inside the Pennsylvania farmhouse.
//!
//! All 61 keys (five octaves, C2 to C7) are individual 3D key meshes resting on
//! the micro-voxel piano's walnut keybed shelf, pivoted at their rear balance
//! rail. Aim at a key with the crosshair — or free the mouse pointer
//! (Right-click or Esc) and point directly at the keyboard — and click or drag
//! across the keys to play.

use std::num::NonZero;
use std::sync::OnceLock;
use std::time::Duration;

use bevy::{
    audio::{AddAudioSource, AudioPlayer, ChannelCount, Decodable, PlaybackSettings, Sample, SampleRate, Source, Volume},
    prelude::*,
    window::{CursorGrabMode, CursorOptions, PrimaryWindow},
};

use crate::catalog::removed;
use crate::editor::Editing;
use crate::house::PIANO_ORIGIN;
use crate::meadow::MeadowCamera;
use crate::terrain::pcg;

// ---------------------------------------------------------------------------
// Keyboard geometry (shared 1:1 with `blender/piano.py`)
// ---------------------------------------------------------------------------

pub const MIDI_FIRST: u8 = 36; // C2
pub const MIDI_LAST: u8 = 96;  // C7
pub const KEY_COUNT: usize = (MIDI_LAST - MIDI_FIRST + 1) as usize;

const NUM_WHITES: usize = 36;
const WHITE_PITCH: f32 = 0.0335;
const WHITE_GAP: f32 = 0.0022;
const WHITE_W: f32 = WHITE_PITCH - WHITE_GAP;
const WHITE_LEN: f32 = 0.170;
const WHITE_H: f32 = 0.024;

const BLACK_W: f32 = 0.0185;
const BLACK_LEN: f32 = 0.105;
const BLACK_H: f32 = 0.016;
const BLACK_TAIL_CUT: f32 = 0.107;

/// Keyboard alignment with the micro-voxel piano's walnut keybed shelf
/// (`kb_vy = 9` top face at world Y = 1.250 m, `PIANO_ORIGIN.y = 0.59` m -> +0.660 m).
const HINGE_LZ: f32 = 0.060;
const WHITE_TOP_LY: f32 = 0.660 + WHITE_H;
const BLACK_TOP_LY: f32 = WHITE_TOP_LY + BLACK_H - 0.001;

/// Maximum reach from the camera eye to play the piano.
pub const PIANO_REACH: f32 = 3.2;

const IS_BLACK: [bool; 12] = [false, true, false, true, false, false, true, false, true, false, true, false];
const NOTE_NAMES: [&str; 12] = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];

fn black_offset(semi: u8) -> f32 {
    match semi {
        1 => -0.0015,
        3 => 0.0015,
        6 => -0.0018,
        8 => 0.0,
        10 => 0.0018,
        _ => 0.0,
    }
}

#[derive(Clone, Copy, Debug)]
struct Slab {
    min: Vec3,
    max: Vec3,
}

impl Slab {
    fn hit(&self, o: Vec3, d: Vec3, reach: f32) -> Option<f32> {
        let inv = Vec3::new(
            if d.x.abs() > 1e-6 { 1.0 / d.x } else { f32::INFINITY.copysign(d.x) },
            if d.y.abs() > 1e-6 { 1.0 / d.y } else { f32::INFINITY.copysign(d.y) },
            if d.z.abs() > 1e-6 { 1.0 / d.z } else { f32::INFINITY.copysign(d.z) },
        );
        let t0 = (self.min - o) * inv;
        let t1 = (self.max - o) * inv;
        let near = t0.min(t1).max_element();
        let far = t0.max(t1).min_element();
        (near <= far && far > 0.05 && near < reach).then_some(near.max(0.05))
    }
}

#[derive(Clone, Debug)]
pub struct KeySpec {
    pub midi: u8,
    pub is_black: bool,
    pub label: String,
    slabs: Vec<Slab>,
}

pub fn note_label(midi: u8) -> String {
    let semi = (midi % 12) as usize;
    let octave = (midi / 12) as i32 - 1;
    if midi == 60 {
        "C4 (Middle C)".to_string()
    } else {
        format!("{}{octave}", NOTE_NAMES[semi])
    }
}

pub fn keyboard_layout() -> &'static [KeySpec] {
    static KEYS: OnceLock<Vec<KeySpec>> = OnceLock::new();
    KEYS.get_or_init(|| {
        let total_w = NUM_WHITES as f32 * WHITE_PITCH;
        let x0 = -0.5 * total_w;
        let mut whites_seen = 0usize;
        let mut white_x = [0.0f32; 128];
        for midi in MIDI_FIRST..=MIDI_LAST {
            if !IS_BLACK[(midi % 12) as usize] {
                white_x[midi as usize] = x0 + (whites_seen as f32 + 0.5) * WHITE_PITCH;
                whites_seen += 1;
            }
        }

        let mut out = Vec::with_capacity(KEY_COUNT);
        for midi in MIDI_FIRST..=MIDI_LAST {
            let semi = midi % 12;
            let is_black = IS_BLACK[semi as usize];
            let mut slabs = Vec::with_capacity(2);
            if !is_black {
                let cx = white_x[midi as usize];
                let hw = WHITE_W * 0.5;
                let left_black = midi > MIDI_FIRST && IS_BLACK[((midi - 1) % 12) as usize];
                let right_black = midi < MIDI_LAST && IS_BLACK[((midi + 1) % 12) as usize];
                let notch_l = if left_black {
                    let bx = (cx - 0.5 * WHITE_PITCH) + black_offset((midi - 1) % 12);
                    ((bx + BLACK_W * 0.5 + 0.0013) - (cx - hw)).max(0.0)
                } else {
                    0.0
                };
                let notch_r = if right_black {
                    let bx = (cx + 0.5 * WHITE_PITCH) + black_offset((midi + 1) % 12);
                    ((cx + hw) - (bx - BLACK_W * 0.5 - 0.0013)).max(0.0)
                } else {
                    0.0
                };
                let y0 = WHITE_TOP_LY - WHITE_H;
                let y1 = WHITE_TOP_LY;
                // Rear tail between black keys
                slabs.push(Slab {
                    min: PIANO_ORIGIN + Vec3::new(cx - hw + notch_l, y0, HINGE_LZ),
                    max: PIANO_ORIGIN + Vec3::new(cx + hw - notch_r, y1, HINGE_LZ + BLACK_TAIL_CUT),
                });
                // Full-width front pad
                slabs.push(Slab {
                    min: PIANO_ORIGIN + Vec3::new(cx - hw, y0, HINGE_LZ + BLACK_TAIL_CUT),
                    max: PIANO_ORIGIN + Vec3::new(cx + hw, y1, HINGE_LZ + WHITE_LEN),
                });
            } else {
                let left_wx = white_x[(midi - 1) as usize];
                let cx = (left_wx + 0.5 * WHITE_PITCH) + black_offset(semi);
                let hw = BLACK_W * 0.5;
                slabs.push(Slab {
                    min: PIANO_ORIGIN + Vec3::new(cx - hw, WHITE_TOP_LY - 0.002, HINGE_LZ),
                    max: PIANO_ORIGIN + Vec3::new(cx + hw, BLACK_TOP_LY, HINGE_LZ + BLACK_LEN),
                });
            }
            out.push(KeySpec { midi, is_black, label: note_label(midi), slabs });
        }
        out
    })
}

/// Raycast against all 61 3D keys, returning `(midi, hit_distance)` of the closest key struck.
pub fn raycast_key(o: Vec3, d: Vec3, reach: f32) -> Option<(u8, f32)> {
    if removed("piano") {
        return None;
    }
    let mut best: Option<(u8, f32)> = None;
    for k in keyboard_layout() {
        for s in &k.slabs {
            if let Some(t) = s.hit(o, d, reach) {
                if best.is_none_or(|(_, bt)| t < bt) {
                    best = Some((k.midi, t));
                }
            }
        }
    }
    best
}

/// Broad check: does the ray aim anywhere onto the piano's keybed area?
pub fn ray_on_piano(o: Vec3, d: Vec3, reach: f32) -> bool {
    if removed("piano") {
        return false;
    }
    let box_kb = Slab {
        min: PIANO_ORIGIN + Vec3::new(-0.74, 0.58, -0.04),
        max: PIANO_ORIGIN + Vec3::new(0.74, 0.96, 0.28),
    };
    box_kb.hit(o, d, reach).is_some()
}

// ---------------------------------------------------------------------------
// Acoustic upright piano synthesizer (`Decodable` streaming source)
// ---------------------------------------------------------------------------

pub(crate) const SAMPLE_RATE_HZ: u32 = 44_100;
const MAX_OSC: usize = 12;

#[derive(Clone, Copy, Debug, Default)]
struct DampedOsc {
    re: f64,
    im: f64,
    step_re: f64,
    step_im: f64,
}

impl DampedOsc {
    fn new(freq_hz: f64, amp: f64, phase: f64, tau_secs: f64) -> Self {
        let fs = SAMPLE_RATE_HZ as f64;
        let r = (-1.0 / (tau_secs * fs)).exp();
        let w = std::f64::consts::TAU * freq_hz / fs;
        DampedOsc {
            re: amp * phase.cos(),
            im: amp * phase.sin(),
            step_re: r * w.cos(),
            step_im: r * w.sin(),
        }
    }

    #[inline]
    fn tick(&mut self) -> f64 {
        let next_re = self.re * self.step_re - self.im * self.step_im;
        let next_im = self.re * self.step_im + self.im * self.step_re;
        self.re = next_re;
        self.im = next_im;
        next_im
    }
}

/// One struck piano note asset, decoded into a real-time acoustic voice.
#[derive(Asset, TypePath, Clone, Debug)]
pub struct PianoNote {
    pub midi: u8,
    pub seed: u32,
}

pub struct PianoVoice {
    osc: [DampedOsc; MAX_OSC],
    osc_count: usize,
    knock_a: DampedOsc,
    knock_b: DampedOsc,
    noise_state: u32,
    lp_hammer: f32,
    hammer_decay: f32,
    hammer_amp: f32,
    sample_idx: u32,
    total_samples: u32,
    attack_samples: u32,
    fade_out_samples: u32,
}

impl PianoVoice {
    fn new(midi: u8, seed: u32) -> Self {
        let f0 = 440.0_f64 * 2.0_f64.powf((midi as f64 - 69.0) / 12.0);
        // Normalized register 0 (C2) .. 1 (C7)
        let reg = ((midi.saturating_sub(MIDI_FIRST)) as f64 / (MIDI_LAST - MIDI_FIRST) as f64).clamp(0.0, 1.0);
        // Longer warm ring in the bass, shorter crisp decay in the high treble
        let dur_secs = 3.4 - 2.0 * reg;
        let total_samples = (dur_secs * SAMPLE_RATE_HZ as f64) as u32;

        // Steel-string inharmonicity B
        let inharm = 0.00011 * 2.0_f64.powf((midi as f64 - 36.0) / 15.0);
        // Subtle aged farmhouse upright piano unison string detune (1.6 .. 3.4 cents)
        let key_hash = ((pcg(midi as u32 * 7919 + 17) >> 8) as f64) / 16_777_216.0;
        let cents = (1.6 + 1.8 * key_hash) * if midi % 2 == 0 { 1.0 } else { -1.0 };
        let detune_ratio = 2.0_f64.powf(cents / 1200.0);

        let mut osc = [DampedOsc::default(); MAX_OSC];
        let mut count = 0usize;

        // Overall gain compensation so deep chords and bright treble feel balanced
        let master = 0.24 * (1.05 - 0.22 * reg);

        for n in 1..=8usize {
            let nf = n as f64;
            let fn_hz = nf * f0 * (1.0 + inharm * nf * nf).sqrt();
            if fn_hz > 17_500.0 || count >= MAX_OSC {
                break;
            }
            // Harmonic spectral rolloff: richer overtones in bass, purer bell-like tone in treble
            let roll = 1.15 + 1.35 * reg;
            let base_amp = master / nf.powf(roll);
            // Two-stage decay: higher partials & treble notes decay faster
            let tau_sustain = (2.4 - 1.55 * reg) / (1.0 + 0.34 * (nf - 1.0) * (nf - 1.0));
            let phase = ((pcg(seed ^ (n as u32 * 313)) >> 8) as f64 / 16_777_216.0) * std::f64::consts::TAU;

            if n <= 3 && count + 1 < MAX_OSC {
                // Split primary partials into two slightly detuned unison strings + initial hammer bloom!
                osc[count] = DampedOsc::new(fn_hz, base_amp * 0.56, phase, tau_sustain);
                count += 1;
                osc[count] = DampedOsc::new(fn_hz * detune_ratio, base_amp * 0.44, phase + 0.7, tau_sustain * 0.94);
                count += 1;
            } else {
                // Fast hammer-strike bloom mixed into mid partials
                let tau = if n >= 5 { tau_sustain * 0.65 } else { tau_sustain };
                osc[count] = DampedOsc::new(fn_hz, base_amp, phase, tau);
                count += 1;
            }
        }

        // Subtle wooden soundboard & felt-hammer knock on attack
        let knock_gain = (0.045 + 0.025 * reg) as f64;
        let knock_a = DampedOsc::new(142.0, knock_gain, 0.2, 0.011);
        let knock_b = DampedOsc::new(315.0, knock_gain * 0.65, 0.5, 0.0065);

        PianoVoice {
            osc,
            osc_count: count,
            knock_a,
            knock_b,
            noise_state: seed ^ (midi as u32).wrapping_mul(0x9e37_79b9),
            lp_hammer: 0.0,
            hammer_decay: 1.0,
            hammer_amp: 0.045,
            sample_idx: 0,
            total_samples,
            attack_samples: (0.0022 * SAMPLE_RATE_HZ as f32) as u32,
            fade_out_samples: (0.040 * SAMPLE_RATE_HZ as f32) as u32,
        }
    }
}

impl Iterator for PianoVoice {
    type Item = Sample;

    #[inline]
    fn next(&mut self) -> Option<Sample> {
        if self.sample_idx >= self.total_samples {
            return None;
        }
        let idx = self.sample_idx;
        self.sample_idx += 1;

        let mut s = 0.0_f64;
        for i in 0..self.osc_count {
            s += self.osc[i].tick();
        }
        if idx < 1600 {
            s += self.knock_a.tick() + self.knock_b.tick();
            self.noise_state = pcg(self.noise_state);
            let white = ((self.noise_state >> 8) as f32 / 8_388_608.0) - 1.0;
            self.lp_hammer += 0.22 * (white - self.lp_hammer);
            s += (self.lp_hammer * self.hammer_amp * self.hammer_decay) as f64;
            self.hammer_decay *= 0.9945;
        }

        // Smooth click-free 2.2 ms attack & 40 ms release tail
        let mut env = 1.0_f32;
        if idx < self.attack_samples {
            env = idx as f32 / self.attack_samples.max(1) as f32;
        }
        let rem = self.total_samples - idx;
        if rem < self.fade_out_samples {
            env *= rem as f32 / self.fade_out_samples.max(1) as f32;
        }

        // Soft saturation so lush multi-note chords never clip harshly
        let out = (s as f32 * env).clamp(-1.2, 1.2);
        Some(out / (1.0 + 0.18 * out * out))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let rem = (self.total_samples.saturating_sub(self.sample_idx)) as usize;
        (rem, Some(rem))
    }
}

impl Source for PianoVoice {
    fn current_span_len(&self) -> Option<usize> {
        None
    }

    fn channels(&self) -> ChannelCount {
        NonZero::new(1).unwrap()
    }

    fn sample_rate(&self) -> SampleRate {
        NonZero::new(SAMPLE_RATE_HZ).unwrap()
    }

    fn total_duration(&self) -> Option<Duration> {
        Some(Duration::from_secs_f64(self.total_samples as f64 / SAMPLE_RATE_HZ as f64))
    }
}

impl Decodable for PianoNote {
    type Decoder = PianoVoice;

    fn decoder(&self) -> Self::Decoder {
        PianoVoice::new(self.midi, self.seed)
    }
}

// ---------------------------------------------------------------------------
// ECS state, 3D key binding, raycast clicking, and key press animation
// ---------------------------------------------------------------------------

#[derive(Component)]
struct PianoKey {
    midi: u8,
    base_rot: Quat,
}

#[derive(Resource)]
pub struct PianoState {
    /// Which key (MIDI 36..=96) is currently under the crosshair or mouse pointer.
    pub hovered: Option<u8>,
    /// True when the aim ray points anywhere on the piano keybed within reach.
    pub near_keybed: bool,
    /// Hint text shown at the bottom of the screen when aiming at a key.
    pub hint: String,
    /// True during the frame a free-cursor left-click was consumed by a piano key.
    pub consumed_click: bool,
    /// Key currently held down while dragging across the keyboard (glissando).
    drag_midi: Option<u8>,
    /// Press depth [0.0 .. 1.0] for each of the 61 keys, and smoothed visual angle.
    press: [f32; KEY_COUNT],
    angle: [f32; KEY_COUNT],
    stroke_counter: u32,
}

impl Default for PianoState {
    fn default() -> Self {
        PianoState {
            hovered: None,
            near_keybed: false,
            hint: String::new(),
            consumed_click: false,
            drag_midi: None,
            press: [0.0; KEY_COUNT],
            angle: [0.0; KEY_COUNT],
            stroke_counter: 1,
        }
    }
}

/// The keys as they stand on the keybed, in world space, for the catalogue.
pub(crate) fn catalogue_keys() -> Vec<(Mesh, Transform, LinearRgba)> {
    let slabs = keyboard_layout().iter().flat_map(|k| k.slabs.iter().map(move |s| (k.is_black, s)));
    slabs
        .map(|(black, s)| {
            let c = if black { Color::srgb(0.08, 0.075, 0.08) } else { Color::srgb(0.94, 0.90, 0.80) };
            (Cuboid::from_size(s.max - s.min).into(), Transform::from_translation((s.min + s.max) * 0.5), c.to_linear())
        })
        .collect()
}

/// One note as the piano plays it, for the catalogue.
pub(crate) fn catalogue_note(midi: u8) -> Vec<f32> {
    PianoVoice::new(midi, 1).collect()
}

fn spawn_piano(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    if removed("piano") {
        return;
    }
    let white_mesh = meshes.add(Cuboid::new(WHITE_W, WHITE_H, WHITE_LEN));
    let black_mesh = meshes.add(Cuboid::new(BLACK_W, BLACK_H, BLACK_LEN));

    // Subtle aged-ivory variations so every white key reads clearly in farmhouse light
    let ivory_mats: [Handle<StandardMaterial>; 3] = [
        materials.add(StandardMaterial {
            base_color: Color::srgb(0.94, 0.90, 0.80),
            perceptual_roughness: 0.42,
            reflectance: 0.35,
            ..default()
        }),
        materials.add(StandardMaterial {
            base_color: Color::srgb(0.91, 0.87, 0.76),
            perceptual_roughness: 0.45,
            reflectance: 0.32,
            ..default()
        }),
        materials.add(StandardMaterial {
            base_color: Color::srgb(0.96, 0.92, 0.82),
            perceptual_roughness: 0.40,
            reflectance: 0.36,
            ..default()
        }),
    ];
    let ebony_mat = materials.add(StandardMaterial {
        base_color: Color::srgb(0.08, 0.075, 0.08),
        perceptual_roughness: 0.34,
        reflectance: 0.42,
        ..default()
    });
    let felt_mat = materials.add(StandardMaterial {
        base_color: Color::srgb(0.42, 0.07, 0.08),
        perceptual_roughness: 0.95,
        reflectance: 0.08,
        ..default()
    });
    let bed_mat = materials.add(StandardMaterial {
        base_color: Color::srgb(0.06, 0.04, 0.03),
        perceptual_roughness: 0.95,
        reflectance: 0.05,
        ..default()
    });

    // Dark keybed shadow strip under the keys so inter-key seams read crisply
    let bed_w = NUM_WHITES as f32 * WHITE_PITCH + 0.024;
    commands.spawn((
        Mesh3d(meshes.add(Cuboid::new(bed_w, 0.004, WHITE_LEN + 0.012))),
        MeshMaterial3d(bed_mat),
        Transform::from_translation(PIANO_ORIGIN + Vec3::new(0.0, WHITE_TOP_LY - WHITE_H + 0.002, HINGE_LZ + WHITE_LEN * 0.5)),
    ));

    // Crimson felt rail behind the keys
    commands.spawn((
        Mesh3d(meshes.add(Cuboid::new(bed_w - 0.008, 0.022, 0.012))),
        MeshMaterial3d(felt_mat),
        Transform::from_translation(PIANO_ORIGIN + Vec3::new(0.0, WHITE_TOP_LY + 0.008, HINGE_LZ - 0.004)),
    ));

    // Spawn all 61 individually pivoted keys matching `keyboard_layout()` 1:1
    for k in keyboard_layout() {
        let slab = if k.is_black { &k.slabs[0] } else { &k.slabs[1] };
        let cx = (slab.min.x + slab.max.x) * 0.5 - PIANO_ORIGIN.x;
        if !k.is_black {
            let hinge = PIANO_ORIGIN + Vec3::new(cx, WHITE_TOP_LY - WHITE_H * 0.5, HINGE_LZ);
            let mat = ivory_mats[(pcg(k.midi as u32 * 37 + 11) as usize) % ivory_mats.len()].clone();
            commands
                .spawn((
                    PianoKey { midi: k.midi, base_rot: Quat::IDENTITY },
                    Transform::from_translation(hinge),
                    Visibility::default(),
                ))
                .with_child((
                    Mesh3d(white_mesh.clone()),
                    MeshMaterial3d(mat),
                    Transform::from_translation(Vec3::new(0.0, 0.0, WHITE_LEN * 0.5)),
                ));
        } else {
            let hinge = PIANO_ORIGIN + Vec3::new(cx, WHITE_TOP_LY + BLACK_H * 0.5 - 0.001, HINGE_LZ);
            commands
                .spawn((
                    PianoKey { midi: k.midi, base_rot: Quat::IDENTITY },
                    Transform::from_translation(hinge),
                    Visibility::default(),
                ))
                .with_child((
                    Mesh3d(black_mesh.clone()),
                    MeshMaterial3d(ebony_mat.clone()),
                    Transform::from_translation(Vec3::new(0.0, 0.0, BLACK_LEN * 0.5)),
                ));
        }
    }
}

pub fn strike_key(commands: &mut Commands, notes: &mut Assets<PianoNote>, piano: &mut PianoState, midi: u8) {
    if !(MIDI_FIRST..=MIDI_LAST).contains(&midi) {
        return;
    }
    let idx = (midi - MIDI_FIRST) as usize;
    piano.press[idx] = 1.0;
    piano.stroke_counter = piano.stroke_counter.wrapping_add(1);
    let handle = notes.add(PianoNote { midi, seed: piano.stroke_counter });
    commands.spawn((
        AudioPlayer(handle),
        PlaybackSettings::DESPAWN.with_volume(Volume::Linear(0.85)),
    ));
}

#[allow(clippy::too_many_arguments)]
pub fn interact_piano(
    mut commands: Commands,
    mouse: Res<ButtonInput<MouseButton>>,
    editing: Res<Editing>,
    inv_open: Option<Res<crate::inventory_ui::InventoryOpen>>,
    menu_open: Option<Res<crate::menu::MenuOpen>>,
    mut cursor: Single<&mut CursorOptions>,
    window: Single<&Window, With<PrimaryWindow>>,
    cameras: Query<(&Camera, &GlobalTransform), With<MeadowCamera>>,
    mut piano: ResMut<PianoState>,
    mut notes: ResMut<Assets<PianoNote>>,
) {
    piano.consumed_click = false;
    piano.hovered = None;
    piano.near_keybed = false;
    piano.hint.clear();

    if editing.0 || inv_open.is_some_and(|i| i.open) || menu_open.is_some_and(|m| m.open) {
        piano.drag_midi = None;
        return;
    }
    let Ok((cam, cam_gt)) = cameras.single() else { return };

    let free_cursor = cursor.grab_mode == CursorGrabMode::None;
    let ray: Option<(Vec3, Vec3)> = if free_cursor {
        window
            .cursor_position()
            .and_then(|cp| cam.viewport_to_world(cam_gt, cp).ok())
            .map(|r| (r.origin, r.direction.as_vec3()))
    } else {
        Some((cam_gt.translation(), cam_gt.forward().as_vec3()))
    };

    if let Some((o, d)) = ray {
        piano.near_keybed = ray_on_piano(o, d, PIANO_REACH);
        if let Some((midi, _)) = raycast_key(o, d, PIANO_REACH) {
            piano.hovered = Some(midi);
            let label = note_label(midi);
            piano.hint = if free_cursor {
                format!("click / drag: play {label}   (Right-click: look around)")
            } else {
                format!("click: play {label}   (Right-click: free pointer to play)")
            };
        } else if piano.near_keybed {
            piano.hint = if free_cursor {
                "click / drag keys to play   (Right-click: look around)".to_string()
            } else {
                "aim at a key to play   (Right-click: free pointer)".to_string()
            };
        }
    }

    // Right-click while aiming at the piano toggles free mouse pointer mode so
    // the player can comfortably click across all five octaves!
    if mouse.just_pressed(MouseButton::Right) && (piano.hovered.is_some() || piano.near_keybed) {
        if free_cursor {
            cursor.grab_mode = CursorGrabMode::Locked;
            cursor.visible = false;
        } else {
            cursor.grab_mode = CursorGrabMode::None;
            cursor.visible = true;
        }
    }

    if mouse.just_pressed(MouseButton::Left) {
        if let Some(midi) = piano.hovered {
            strike_key(&mut commands, &mut notes, &mut piano, midi);
            piano.drag_midi = Some(midi);
            piano.consumed_click = true;
        } else if free_cursor && piano.near_keybed {
            // Clicked the wooden cheek/fallboard right beside a key: keep pointer free
            piano.consumed_click = true;
        }
    } else if mouse.pressed(MouseButton::Left) {
        if let (Some(prev), Some(now_midi)) = (piano.drag_midi, piano.hovered) {
            if now_midi != prev {
                strike_key(&mut commands, &mut notes, &mut piano, now_midi);
                piano.drag_midi = Some(now_midi);
            }
            piano.consumed_click = true;
        }
    } else {
        piano.drag_midi = None;
    }
}

/// Animate 3D key depression & smooth spring return around each key's rear balance pin.
fn animate_piano_keys(time: Res<Time>, mut piano: ResMut<PianoState>, mut keys: Query<(&PianoKey, &mut Transform)>) {
    let dt = time.delta_secs().min(0.05);
    let held_key = piano.drag_midi;
    let demo_chord = std::env::var("VILLAGE_PLAY_CHORD").is_ok();

    for i in 0..KEY_COUNT {
        let midi = MIDI_FIRST + i as u8;
        if Some(midi) == held_key || (demo_chord && matches!(midi, 60 | 64 | 67)) {
            piano.press[i] = 1.0;
        } else {
            piano.press[i] = (piano.press[i] - dt * 5.2).max(0.0);
        }
        let is_black = IS_BLACK[(midi % 12) as usize];
        let full_dip = if is_black { 0.082 } else { 0.092 };
        let hover_dip = if piano.hovered == Some(midi) { 0.011 } else { 0.0 };
        let target = (piano.press[i] * full_dip).max(hover_dip);
        let rate = if target > piano.angle[i] { 38.0 } else { 14.0 };
        piano.angle[i] += (target - piano.angle[i]) * (1.0 - (-rate * dt).exp());
    }

    for (key, mut tf) in &mut keys {
        let idx = (key.midi - MIDI_FIRST) as usize;
        tf.rotation = key.base_rot * Quat::from_rotation_x(piano.angle[idx]);
    }
}

pub struct PianoPlugin {
    pub interactive: bool,
}

impl Plugin for PianoPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<PianoState>()
            .add_audio_source::<PianoNote>()
            .add_systems(Startup, spawn_piano)
            .add_systems(Update, animate_piano_keys);
        if self.interactive {
            app.add_systems(Update, interact_piano.before(animate_piano_keys).before(crate::hands::aim));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sixty_one_keys_span_five_octaves_and_raycast_cleanly() {
        let keys = keyboard_layout();
        assert_eq!(keys.len(), 61);
        assert_eq!(keys.first().unwrap().midi, 36);
        assert_eq!(keys.last().unwrap().midi, 96);
        assert_eq!(keys.iter().filter(|k| !k.is_black).count(), 36);
        assert_eq!(keys.iter().filter(|k| k.is_black).count(), 25);

        // Stand in front of the piano and aim down at Middle C (MIDI 60) front pad
        let eye = PIANO_ORIGIN + Vec3::new(0.0, 1.65, 0.58);
        let c4 = &keys[(60 - MIDI_FIRST) as usize];
        let front_pad = &c4.slabs[1];
        let target_c4 = (front_pad.min + front_pad.max) * 0.5;
        let dir_c4 = (target_c4 - eye).normalize();
        let hit_c4 = raycast_key(eye, dir_c4, PIANO_REACH);
        assert_eq!(hit_c4.map(|h| h.0), Some(60), "expected Middle C (60), got {hit_c4:?}");

        // Aim at F#4 (MIDI 66, raised black key): must hit black key 66, NOT white keys 65/67 behind it!
        let fs4 = &keys[(66 - MIDI_FIRST) as usize];
        assert!(fs4.is_black);
        let target_fs4 = (fs4.slabs[0].min + fs4.slabs[0].max) * 0.5;
        let dir_fs4 = (target_fs4 - eye).normalize();
        let hit_fs4 = raycast_key(eye, dir_fs4, PIANO_REACH);
        assert_eq!(hit_fs4.map(|h| h.0), Some(66), "expected F#4 (66), got {hit_fs4:?}");
    }

    #[test]
    fn piano_voice_synthesizes_clean_bounded_audio() {
        for midi in [36u8, 60, 72, 96] {
            let mut voice = PianoVoice::new(midi, 1);
            let mut peak = 0.0_f32;
            let mut energy = 0.0_f64;
            let mut n = 0usize;
            for s in &mut voice {
                assert!(s.is_finite(), "NaN/Inf sample on MIDI {midi}");
                assert!(s.abs() <= 1.05, "sample clipped on MIDI {midi}: {s}");
                peak = peak.max(s.abs());
                energy += (s as f64) * (s as f64);
                n += 1;
            }
            assert!(n > SAMPLE_RATE_HZ as usize, "note {midi} too short: {n} samples");
            assert!(peak > 0.05 && energy > 1.0, "note {midi} was silent: peak={peak}");
        }
    }
}
