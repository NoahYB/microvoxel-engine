//! The ESC pause & settings menu.
//!
//! Pressing `Esc` (when the satchel is not open) opens a clean overlay holding
//! all atmosphere, render distance, time-of-day, visual style, dream layer, and
//! camera/movement controls that were previously scattered across hotkeys.

use bevy::{
    prelude::*,
    window::{CursorGrabMode, CursorOptions, PrimaryWindow},
};

use crate::{
    BLOOMS, Brush, Player,
    character::CameraView,
    dream::Dream,
    editor::Editing,
    inventory_ui::{Crosshair, InventoryOpen},
    light::{AtmosphereSettings, TimeOfDay},
    paint::{CozyShading, Style},
};

// Palette aligned with `inventory_ui.rs`
const BACKDROP_BG: Color = Color::srgba(0.03, 0.03, 0.04, 0.56);
const PANEL_BG: Color = Color::srgba(0.08, 0.07, 0.06, 0.94);
const PANEL_BORDER: Color = Color::srgba(0.42, 0.36, 0.28, 0.92);
const SECTION_BG: Color = Color::srgba(0.11, 0.10, 0.085, 0.72);
const SECTION_BORDER: Color = Color::srgba(0.30, 0.26, 0.21, 0.65);
const BTN_BG: Color = Color::srgba(0.20, 0.18, 0.145, 0.92);
const BTN_HOVER_BG: Color = Color::srgba(0.32, 0.28, 0.22, 0.98);
const BTN_ACTIVE_BG: Color = Color::srgba(0.26, 0.32, 0.24, 0.95);
const BTN_ACTIVE_HOVER_BG: Color = Color::srgba(0.34, 0.42, 0.30, 0.98);
const RESUME_BG: Color = Color::srgba(0.44, 0.34, 0.18, 0.96);
const RESUME_HOVER_BG: Color = Color::srgba(0.56, 0.44, 0.24, 1.0);
const TEXT_CREAM: Color = Color::srgb(0.98, 0.95, 0.88);
const TEXT_MUTED: Color = Color::srgba(0.86, 0.81, 0.72, 0.74);
const TEXT_GOLD: Color = Color::srgb(0.98, 0.85, 0.52);

const RENDER_DIST_STEPS: [f32; 9] = [70.0, 95.0, 115.0, 135.0, 165.0, 200.0, 250.0, 320.0, 420.0];
const TIME_SPEEDS: [f32; 3] = [1.0, 10.0, 30.0];

/// Whether the ESC pause/settings menu is currently open.
#[derive(Resource, Default)]
pub struct MenuOpen {
    pub open: bool,
}

#[derive(Component)]
pub(crate) struct MenuBackdrop;

#[derive(Component, Clone, Copy, Debug, PartialEq, Eq)]
enum MenuAction {
    Resume,
    FogDown,
    FogUp,
    FogMood,
    RenderDistDown,
    RenderDistUp,
    TimeBack,
    TimeForward,
    TimePreset(u8),
    TogglePauseTime,
    CycleTimeSpeed,
    CyclePaintStyle,
    BrushSmaller,
    BrushLarger,
    CycleBloom,
    ToggleCozy,
    ToggleDreamAll,
    ToggleDreamMotes,
    ToggleDreamBloom,
    ToggleDreamSky,
    ToggleDreamBeams,
    ToggleView,
    ToggleFly,
}

#[derive(Component, Clone, Copy, Debug, PartialEq, Eq)]
enum ValueLabel {
    FogAmount,
    FogMood,
    RenderDist,
    TimeOfDay,
    PauseTime,
    TimeSpeed,
    PaintStyle,
    BrushScale,
    Bloom,
    Cozy,
    DreamAll,
    DreamMotes,
    DreamBloom,
    DreamSky,
    DreamBeams,
    CameraView,
    Movement,
}

pub struct MenuPlugin {
    pub interactive: bool,
}

impl Plugin for MenuPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<MenuOpen>();
        if self.interactive {
            app.add_systems(Startup, setup_menu)
                .add_systems(
                    Update,
                    (
                        toggle_menu.after(crate::inventory_ui::toggle_inventory),
                        handle_menu_buttons,
                        refresh_menu_labels,
                    )
                        .chain(),
                );
        }
    }
}

fn txt(s: &str, size: f32, colour: Color) -> impl Bundle {
    (
        Text::new(s),
        TextFont { font_size: FontSize::Px(size), ..default() },
        TextColor(colour),
        TextShadow::default(),
    )
}

fn spawn_btn(p: &mut ChildSpawnerCommands, action: MenuAction, label: &str, min_w: f32, val_tag: Option<ValueLabel>) {
    p.spawn((
        action,
        Node {
            min_width: px(min_w),
            height: px(28),
            padding: UiRect::axes(px(10), px(4)),
            border: UiRect::all(px(1.5)),
            justify_content: JustifyContent::Center,
            align_items: AlignItems::Center,
            ..default()
        },
        BackgroundColor(BTN_BG),
        BorderColor::all(SECTION_BORDER),
    ))
    .with_children(|b| {
        if let Some(tag) = val_tag {
            b.spawn((tag, txt(label, 13.5, TEXT_CREAM)));
        } else {
            b.spawn(txt(label, 13.5, TEXT_CREAM));
        }
    });
}

fn spawn_row_stepper(
    p: &mut ChildSpawnerCommands,
    title: &str,
    down: MenuAction,
    up: MenuAction,
    val: ValueLabel,
    down_lbl: &str,
    up_lbl: &str,
) {
    p.spawn(Node {
        width: percent(100),
        flex_direction: FlexDirection::Row,
        justify_content: JustifyContent::SpaceBetween,
        align_items: AlignItems::Center,
        column_gap: px(10),
        ..default()
    })
    .with_children(|row| {
        row.spawn(txt(title, 14.0, TEXT_CREAM));
        row.spawn(Node {
            flex_direction: FlexDirection::Row,
            align_items: AlignItems::Center,
            column_gap: px(6),
            ..default()
        })
        .with_children(|ctrl| {
            spawn_btn(ctrl, down, down_lbl, 30.0, None);
            ctrl.spawn(Node {
                min_width: px(74),
                justify_content: JustifyContent::Center,
                align_items: AlignItems::Center,
                ..default()
            })
            .with_children(|v| {
                v.spawn((val, txt("", 14.0, TEXT_GOLD)));
            });
            spawn_btn(ctrl, up, up_lbl, 30.0, None);
        });
    });
}

fn spawn_row_toggle(p: &mut ChildSpawnerCommands, title: &str, action: MenuAction, val: ValueLabel) {
    p.spawn(Node {
        width: percent(100),
        flex_direction: FlexDirection::Row,
        justify_content: JustifyContent::SpaceBetween,
        align_items: AlignItems::Center,
        column_gap: px(10),
        ..default()
    })
    .with_children(|row| {
        row.spawn(txt(title, 14.0, TEXT_CREAM));
        spawn_btn(row, action, "", 118.0, Some(val));
    });
}

fn spawn_section(p: &mut ChildSpawnerCommands, heading: &str, body: impl FnOnce(&mut ChildSpawnerCommands)) {
    p.spawn((
        Node {
            width: percent(100),
            flex_direction: FlexDirection::Column,
            row_gap: px(7),
            padding: UiRect::all(px(12)),
            border: UiRect::all(px(1.5)),
            ..default()
        },
        BackgroundColor(SECTION_BG),
        BorderColor::all(SECTION_BORDER),
    ))
    .with_children(|sec| {
        sec.spawn(txt(heading, 13.0, TEXT_GOLD));
        body(sec);
    });
}

fn setup_menu(mut commands: Commands) {
    commands
        .spawn((
            MenuBackdrop,
            Visibility::Hidden,
            GlobalZIndex(50),
            Node {
                position_type: PositionType::Absolute,
                top: px(0),
                left: px(0),
                width: percent(100),
                height: percent(100),
                justify_content: JustifyContent::Center,
                align_items: AlignItems::Center,
                ..default()
            },
            BackgroundColor(BACKDROP_BG),
        ))
        .with_children(|root| {
            root.spawn((
                Node {
                    width: px(760),
                    max_width: percent(94),
                    flex_direction: FlexDirection::Column,
                    row_gap: px(12),
                    padding: UiRect::all(px(18)),
                    border: UiRect::all(px(2.5)),
                    ..default()
                },
                BackgroundColor(PANEL_BG),
                BorderColor::all(PANEL_BORDER),
            ))
            .with_children(|panel| {
                // Header
                panel
                    .spawn(Node {
                        width: percent(100),
                        flex_direction: FlexDirection::Row,
                        justify_content: JustifyContent::SpaceBetween,
                        align_items: AlignItems::Baseline,
                        ..default()
                    })
                    .with_children(|hdr| {
                        hdr.spawn(txt("Farm Menu", 22.0, TEXT_GOLD));
                        hdr.spawn(txt("Press Esc to resume", 13.0, TEXT_MUTED));
                    });

                // Two-column body
                panel
                    .spawn(Node {
                        width: percent(100),
                        flex_direction: FlexDirection::Row,
                        column_gap: px(12),
                        align_items: AlignItems::Stretch,
                        ..default()
                    })
                    .with_children(|cols| {
                        // Left column: Atmosphere & Time
                        cols.spawn(Node {
                            flex_grow: 1.0,
                            flex_basis: px(0),
                            flex_direction: FlexDirection::Column,
                            row_gap: px(10),
                            ..default()
                        })
                        .with_children(|left| {
                            spawn_section(left, "ATMOSPHERE & FOG", |s| {
                                spawn_row_stepper(s, "Fog Density", MenuAction::FogDown, MenuAction::FogUp, ValueLabel::FogAmount, "-", "+");
                                spawn_row_toggle(s, "Fog Mood", MenuAction::FogMood, ValueLabel::FogMood);
                                spawn_row_stepper(
                                    s,
                                    "Render Distance",
                                    MenuAction::RenderDistDown,
                                    MenuAction::RenderDistUp,
                                    ValueLabel::RenderDist,
                                    "-",
                                    "+",
                                );
                            });

                            spawn_section(left, "TIME OF DAY", |s| {
                                spawn_row_stepper(
                                    s,
                                    "Clock",
                                    MenuAction::TimeBack,
                                    MenuAction::TimeForward,
                                    ValueLabel::TimeOfDay,
                                    "-1h",
                                    "+1h",
                                );
                                s.spawn(Node {
                                    width: percent(100),
                                    flex_direction: FlexDirection::Row,
                                    justify_content: JustifyContent::SpaceBetween,
                                    column_gap: px(6),
                                    ..default()
                                })
                                .with_children(|row| {
                                    spawn_btn(row, MenuAction::TimePreset(0), "Dawn", 68.0, None);
                                    spawn_btn(row, MenuAction::TimePreset(1), "Noon", 68.0, None);
                                    spawn_btn(row, MenuAction::TimePreset(2), "Sunset", 68.0, None);
                                    spawn_btn(row, MenuAction::TimePreset(3), "Night", 68.0, None);
                                });
                                spawn_row_toggle(s, "Day/Night Cycle", MenuAction::TogglePauseTime, ValueLabel::PauseTime);
                                spawn_row_toggle(s, "Time Speed", MenuAction::CycleTimeSpeed, ValueLabel::TimeSpeed);
                            });
                        });

                        // Right column: Visuals, Dream & Player
                        cols.spawn(Node {
                            flex_grow: 1.0,
                            flex_basis: px(0),
                            flex_direction: FlexDirection::Column,
                            row_gap: px(10),
                            ..default()
                        })
                        .with_children(|right| {
                            spawn_section(right, "VISUAL STYLE", |s| {
                                spawn_row_toggle(s, "Paint Style", MenuAction::CyclePaintStyle, ValueLabel::PaintStyle);
                                spawn_row_stepper(
                                    s,
                                    "Brush Size",
                                    MenuAction::BrushSmaller,
                                    MenuAction::BrushLarger,
                                    ValueLabel::BrushScale,
                                    "-",
                                    "+",
                                );
                                spawn_row_toggle(s, "Bloom", MenuAction::CycleBloom, ValueLabel::Bloom);
                                spawn_row_toggle(s, "Cozy Soft Voxels", MenuAction::ToggleCozy, ValueLabel::Cozy);
                            });

                            spawn_section(right, "DREAM LAYERS", |s| {
                                spawn_row_toggle(s, "All Dream Layers", MenuAction::ToggleDreamAll, ValueLabel::DreamAll);
                                s.spawn(Node {
                                    width: percent(100),
                                    flex_direction: FlexDirection::Row,
                                    justify_content: JustifyContent::SpaceBetween,
                                    column_gap: px(6),
                                    ..default()
                                })
                                .with_children(|row| {
                                    spawn_btn(row, MenuAction::ToggleDreamMotes, "Motes", 150.0, Some(ValueLabel::DreamMotes));
                                    spawn_btn(row, MenuAction::ToggleDreamBloom, "Glow", 150.0, Some(ValueLabel::DreamBloom));
                                });
                                s.spawn(Node {
                                    width: percent(100),
                                    flex_direction: FlexDirection::Row,
                                    justify_content: JustifyContent::SpaceBetween,
                                    column_gap: px(6),
                                    ..default()
                                })
                                .with_children(|row| {
                                    spawn_btn(row, MenuAction::ToggleDreamSky, "Sky", 150.0, Some(ValueLabel::DreamSky));
                                    spawn_btn(row, MenuAction::ToggleDreamBeams, "Beams", 150.0, Some(ValueLabel::DreamBeams));
                                });
                            });

                            spawn_section(right, "PLAYER & CAMERA", |s| {
                                spawn_row_toggle(s, "Camera View", MenuAction::ToggleView, ValueLabel::CameraView);
                                spawn_row_toggle(s, "Movement Mode", MenuAction::ToggleFly, ValueLabel::Movement);
                            });
                        });
                    });

                // Footer: Resume + compact core controls reminder
                panel
                    .spawn(Node {
                        width: percent(100),
                        flex_direction: FlexDirection::Row,
                        justify_content: JustifyContent::SpaceBetween,
                        align_items: AlignItems::Center,
                        margin: UiRect::top(px(4)),
                        ..default()
                    })
                    .with_children(|ftr| {
                        ftr.spawn(txt(
                            "WASD move · Shift hurry · Space jump · Tab satchel · Q drop · 1-9 hotbar",
                            12.5,
                            TEXT_MUTED,
                        ));
                        ftr.spawn((
                            MenuAction::Resume,
                            Node {
                                min_width: px(120),
                                height: px(34),
                                padding: UiRect::axes(px(18), px(6)),
                                border: UiRect::all(px(2.0)),
                                justify_content: JustifyContent::Center,
                                align_items: AlignItems::Center,
                                ..default()
                            },
                            BackgroundColor(RESUME_BG),
                            BorderColor::all(TEXT_GOLD),
                        ))
                        .with_children(|b| {
                            b.spawn(txt("Resume", 15.0, TEXT_CREAM));
                        });
                    });
            });
        });
}

pub(crate) fn toggle_menu(
    keys: Res<ButtonInput<KeyCode>>,
    inv_open: Res<InventoryOpen>,
    editing: Option<Res<Editing>>,
    mut menu: ResMut<MenuOpen>,
    mut cursor: Single<&mut CursorOptions>,
    mut backdrop: Single<&mut Visibility, With<MenuBackdrop>>,
    mut crosshair: Query<&mut Visibility, (With<Crosshair>, Without<MenuBackdrop>)>,
    shop: Option<Res<crate::hermit::ShopState>>,
) {
    if inv_open.open || inv_open.consumed_escape || editing.is_some_and(|e| e.0) || shop.is_some_and(|s| s.open || s.consumed_escape) {
        return;
    }
    if keys.just_pressed(KeyCode::Escape) {
        menu.open = !menu.open;
        if menu.open {
            **backdrop = Visibility::Inherited;
            for mut ch in &mut crosshair {
                *ch = Visibility::Hidden;
            }
            cursor.grab_mode = CursorGrabMode::None;
            cursor.visible = true;
        } else {
            **backdrop = Visibility::Hidden;
            for mut ch in &mut crosshair {
                *ch = Visibility::Inherited;
            }
            cursor.grab_mode = CursorGrabMode::Locked;
            cursor.visible = false;
        }
    }
}

fn under(node: &ComputedNode, at: &UiGlobalTransform, cursor: Option<Vec2>) -> bool {
    cursor.is_some_and(|c| node.contains_point(*at, c))
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn handle_menu_buttons(
    mouse: Res<ButtonInput<MouseButton>>,
    window: Single<&Window, With<PrimaryWindow>>,
    mut menu: ResMut<MenuOpen>,
    mut cursor: Single<&mut CursorOptions>,
    mut backdrop: Single<&mut Visibility, With<MenuBackdrop>>,
    mut crosshair: Query<&mut Visibility, (With<Crosshair>, Without<MenuBackdrop>)>,
    mut atmo: ResMut<AtmosphereSettings>,
    mut tod: ResMut<TimeOfDay>,
    mut brush: ResMut<Brush>,
    mut cozy: ResMut<CozyShading>,
    mut dream: ResMut<Dream>,
    mut view: ResMut<CameraView>,
    mut player: Single<&mut Player>,
    mut buttons: Query<(&MenuAction, &ComputedNode, &UiGlobalTransform, &mut BackgroundColor)>,
) {
    if !menu.open {
        return;
    }
    let pos = window.physical_cursor_position();
    let clicked = mouse.just_pressed(MouseButton::Left);

    for (action, node, at, mut bg) in &mut buttons {
        let over = under(node, at, pos);
        if over && clicked {
            match *action {
                MenuAction::Resume => {
                    menu.open = false;
                    **backdrop = Visibility::Hidden;
                    for mut ch in &mut crosshair {
                        *ch = Visibility::Inherited;
                    }
                    cursor.grab_mode = CursorGrabMode::Locked;
                    cursor.visible = false;
                    return;
                }
                MenuAction::FogDown => {
                    atmo.fog_amount = ((atmo.fog_amount * 10.0).round() - 1.0).clamp(0.0, 10.0) / 10.0;
                }
                MenuAction::FogUp => {
                    atmo.fog_amount = ((atmo.fog_amount * 10.0).round() + 1.0).clamp(0.0, 10.0) / 10.0;
                }
                MenuAction::FogMood => {
                    atmo.fog_mood = atmo.fog_mood.next();
                }
                MenuAction::RenderDistDown => {
                    let next = RENDER_DIST_STEPS
                        .iter()
                        .rev()
                        .find(|&&d| d < atmo.render_distance - 1.0)
                        .copied()
                        .unwrap_or(RENDER_DIST_STEPS[0]);
                    atmo.render_distance = next;
                }
                MenuAction::RenderDistUp => {
                    let next = RENDER_DIST_STEPS
                        .iter()
                        .find(|&&d| d > atmo.render_distance + 1.0)
                        .copied()
                        .unwrap_or(*RENDER_DIST_STEPS.last().unwrap());
                    atmo.render_distance = next;
                }
                MenuAction::TimeBack => {
                    tod.advance_hours(-1.0);
                }
                MenuAction::TimeForward => {
                    tod.advance_hours(1.0);
                }
                MenuAction::TimePreset(p) => {
                    tod.hour = match p {
                        0 => 6.25,  // Dawn
                        1 => 12.0,  // Noon
                        2 => 17.9,  // Sunset
                        _ => 22.5,  // Night
                    };
                }
                MenuAction::TogglePauseTime => {
                    tod.paused = !tod.paused;
                }
                MenuAction::CycleTimeSpeed => {
                    let cur = TIME_SPEEDS
                        .iter()
                        .position(|&s| (s - tod.time_speed).abs() < 0.5)
                        .unwrap_or(0);
                    tod.time_speed = TIME_SPEEDS[(cur + 1) % TIME_SPEEDS.len()];
                }
                MenuAction::CyclePaintStyle => {
                    let i = Style::ALL.iter().position(|s| *s == brush.style).unwrap_or(0);
                    brush.style = Style::ALL[(i + 1) % Style::ALL.len()];
                }
                MenuAction::BrushSmaller => {
                    brush.scale = (brush.scale / 1.25).max(0.4);
                }
                MenuAction::BrushLarger => {
                    brush.scale = (brush.scale * 1.25).min(4.0);
                }
                MenuAction::CycleBloom => {
                    brush.bloom = (brush.bloom + 1) % BLOOMS.len();
                }
                MenuAction::ToggleCozy => {
                    cozy.enabled = !cozy.enabled;
                }
                MenuAction::ToggleDreamAll => {
                    if dream.any_on() {
                        *dream = Dream::ALL_OFF;
                    } else {
                        *dream = Dream::ALL_ON;
                    }
                }
                MenuAction::ToggleDreamMotes => {
                    dream.motes = !dream.motes;
                }
                MenuAction::ToggleDreamBloom => {
                    dream.bloom = !dream.bloom;
                }
                MenuAction::ToggleDreamSky => {
                    dream.sky = !dream.sky;
                }
                MenuAction::ToggleDreamBeams => {
                    dream.beams = !dream.beams;
                }
                MenuAction::ToggleView => {
                    view.toggle();
                }
                MenuAction::ToggleFly => {
                    player.flying = !player.flying;
                }
            }
        }

        let is_resume = *action == MenuAction::Resume;
        let is_on = match action {
            MenuAction::ToggleCozy => cozy.enabled,
            MenuAction::ToggleDreamAll => dream.any_on(),
            MenuAction::ToggleDreamMotes => dream.motes,
            MenuAction::ToggleDreamBloom => dream.bloom,
            MenuAction::ToggleDreamSky => dream.sky,
            MenuAction::ToggleDreamBeams => dream.beams,
            MenuAction::ToggleFly => player.flying,
            MenuAction::TogglePauseTime => !tod.paused,
            _ => false,
        };
        let want = if is_resume {
            if over { RESUME_HOVER_BG } else { RESUME_BG }
        } else if is_on {
            if over { BTN_ACTIVE_HOVER_BG } else { BTN_ACTIVE_BG }
        } else if over {
            BTN_HOVER_BG
        } else {
            BTN_BG
        };
        if bg.0 != want {
            bg.0 = want;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn refresh_menu_labels(
    menu: Res<MenuOpen>,
    atmo: Res<AtmosphereSettings>,
    tod: Res<TimeOfDay>,
    brush: Res<Brush>,
    cozy: Res<CozyShading>,
    dream: Res<Dream>,
    view: Res<CameraView>,
    player: Single<&Player>,
    mut labels: Query<(&ValueLabel, &mut Text)>,
) {
    if !menu.open {
        return;
    }
    let total_mins = (tod.hour.rem_euclid(24.0) * 60.0).floor() as u32;
    let hh = (total_mins / 60) % 24;
    let mm = total_mins % 60;

    for (tag, mut text) in &mut labels {
        let next = match *tag {
            ValueLabel::FogAmount => {
                let pct = (atmo.fog_amount * 100.0).round() as i32;
                if pct == 0 { "Clear".to_string() } else { format!("{pct}%") }
            }
            ValueLabel::FogMood => atmo.fog_mood.name().to_string(),
            ValueLabel::RenderDist => format!("{:.0} m", atmo.render_distance),
            ValueLabel::TimeOfDay => format!("{:02}:{:02}", hh, mm),
            ValueLabel::PauseTime => if tod.paused { "Paused" } else { "Running" }.to_string(),
            ValueLabel::TimeSpeed => format!("{:.0}x", tod.time_speed),
            ValueLabel::PaintStyle => brush.style.name().to_string(),
            ValueLabel::BrushScale => format!("{:.2}x", brush.scale),
            ValueLabel::Bloom => ["Off", "Soft", "Strong"][brush.bloom].to_string(),
            ValueLabel::Cozy => if cozy.enabled { "ON" } else { "Off" }.to_string(),
            ValueLabel::DreamAll => if dream.any_on() { "ON" } else { "Off" }.to_string(),
            ValueLabel::DreamMotes => format!("Motes: {}", if dream.motes { "ON" } else { "Off" }),
            ValueLabel::DreamBloom => format!("Glow: {}", if dream.bloom { "ON" } else { "Off" }),
            ValueLabel::DreamSky => format!("Sky: {}", if dream.sky { "ON" } else { "Off" }),
            ValueLabel::DreamBeams => format!("Beams: {}", if dream.beams { "ON" } else { "Off" }),
            ValueLabel::CameraView => view.name().to_string(),
            ValueLabel::Movement => if player.flying { "Flying" } else { "Walking" }.to_string(),
        };
        if text.0 != next {
            text.0 = next;
        }
    }
}
