//! The ESC menu.
//!
//! Pressing `Esc` (when the satchel is not open) opens a small menu: resume,
//! save, load, start a new farm, settings, quit. Settings is a second page with
//! all atmosphere, render distance, time-of-day, visual style, dream layer, and
//! camera/movement controls that were previously scattered across hotkeys.

use bevy::{
    prelude::*,
    window::{CursorGrabMode, CursorOptions},
};

use crate::{
    BLOOMS, Brush, Player,
    character::CameraView,
    dream::Dream,
    editor::Editing,
    inventory_ui::{Crosshair, InventoryOpen},
    light::{AtmosphereSettings, TimeOfDay},
    paint::{CozyShading, Style},
    save::{Saver, Want},
    ui::{self, CREAM, GOLD, LARGE, MEDIUM, MUTED, SMALL, Tone, UiButton, text},
};

const RENDER_DIST_STEPS: [f32; 9] = [70.0, 95.0, 115.0, 135.0, 165.0, 200.0, 250.0, 320.0, 420.0];
const TIME_SPEEDS: [f32; 3] = [1.0, 10.0, 30.0];

/// Whether the ESC pause/settings menu is currently open.
#[derive(Resource, Default)]
pub struct MenuOpen {
    pub open: bool,
    page: Page,
    /// Load and New farm throw away what's happened since the last save, so
    /// they're clicked twice: this one's been clicked once
    sure: Option<MenuAction>,
}

/// Which panel of the menu is showing.
#[derive(Component, Default, Clone, Copy, Debug, PartialEq, Eq)]
enum Page {
    #[default]
    Main,
    Settings,
}

#[derive(Component)]
pub(crate) struct MenuBackdrop;

#[derive(Component, Clone, Copy, Debug, PartialEq, Eq)]
enum MenuAction {
    Resume,
    Save,
    Load,
    NewFarm,
    Settings,
    Quit,
    Back,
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
    SaveInfo,
    Load,
    NewFarm,
    Quit,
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

impl MenuAction {
    fn page(self) -> Page {
        use MenuAction::*;
        match self {
            Resume | Save | Load | NewFarm | Settings | Quit => Page::Main,
            _ => Page::Settings,
        }
    }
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
                        show_page,
                        refresh_menu_labels,
                    )
                        .chain(),
                );
        } else if std::env::var("VILLAGE_UI").is_ok_and(|v| v == "menu" || v == "settings") {
            // VILLAGE_UI=menu|settings: that page of the menu open in the windowless renders
            app.add_systems(Startup, setup_menu).add_systems(Update, (show_menu_for_shots, handle_menu_buttons, show_page, refresh_menu_labels).chain());
        }
    }
}

fn spawn_btn(p: &mut ChildSpawnerCommands, action: MenuAction, label: &str, min_w: f32, val_tag: Option<ValueLabel>) {
    p.spawn((action, ui::button(Tone::Wood, min_w))).with_children(|b| {
        let mut t = b.spawn(text(label, SMALL, CREAM));
        if let Some(tag) = val_tag {
            t.insert(tag);
        }
    });
}

fn spawn_row_stepper(p: &mut ChildSpawnerCommands, title: &str, down: MenuAction, up: MenuAction, val: ValueLabel, down_lbl: &str, up_lbl: &str) {
    p.spawn(ui::spread(10.0)).with_children(|row| {
        row.spawn(text(title, SMALL, CREAM));
        row.spawn(ui::row(4.0)).with_children(|ctrl| {
            spawn_btn(ctrl, down, down_lbl, 36.0, None);
            ctrl.spawn(Node { min_width: px(64), justify_content: JustifyContent::Center, ..default() }).with_children(|v| {
                v.spawn((val, text("", SMALL, GOLD)));
            });
            spawn_btn(ctrl, up, up_lbl, 36.0, None);
        });
    });
}

fn spawn_row_toggle(p: &mut ChildSpawnerCommands, title: &str, action: MenuAction, val: ValueLabel) {
    p.spawn(ui::spread(10.0)).with_children(|row| {
        row.spawn(text(title, SMALL, CREAM));
        spawn_btn(row, action, "", 144.0, Some(val));
    });
}

/// A full-width button of the small menu.
fn spawn_wide_btn(p: &mut ChildSpawnerCommands, action: MenuAction, tone: Tone, label: &str, tag: Option<ValueLabel>) {
    p.spawn((action, ui::button(tone, 300.0))).with_children(|b| {
        let mut t = b.spawn(text(label, SMALL, CREAM));
        if let Some(tag) = tag {
            t.insert(tag);
        }
    });
}

fn setup_menu(mut commands: Commands) {
    commands.spawn((MenuBackdrop, ui::backdrop(50))).with_children(|root| {
        root.spawn((Page::Main, ui::panel(ui::column(8.0)))).with_children(|panel| {
            panel.spawn(Node { margin: UiRect::bottom(px(6)), ..ui::column(4.0) }).with_children(|hdr| {
                hdr.spawn(text("Farm", LARGE, GOLD));
                hdr.spawn((ValueLabel::SaveInfo, text("", SMALL, MUTED)));
            });
            spawn_wide_btn(panel, MenuAction::Resume, Tone::Gold, "Resume", None);
            spawn_wide_btn(panel, MenuAction::Save, Tone::Wood, "Save", None);
            spawn_wide_btn(panel, MenuAction::Load, Tone::Wood, "", Some(ValueLabel::Load));
            spawn_wide_btn(panel, MenuAction::NewFarm, Tone::Wood, "", Some(ValueLabel::NewFarm));
            spawn_wide_btn(panel, MenuAction::Settings, Tone::Wood, "Settings", None);
            spawn_wide_btn(panel, MenuAction::Quit, Tone::Wood, "", Some(ValueLabel::Quit));
        });
        root.spawn((Page::Settings, ui::panel(Node { display: Display::None, width: px(840), max_width: percent(96), ..ui::column(10.0) }))).with_children(|panel| {
            panel.spawn(ui::spread(10.0)).with_children(|hdr| {
                hdr.spawn(text("Settings", LARGE, GOLD));
                hdr.spawn(text("Esc to go back", SMALL, MUTED));
            });

            let half = || Node { flex_grow: 1.0, flex_basis: px(0), ..ui::column(10.0) };
            panel.spawn(Node { align_items: AlignItems::Stretch, ..ui::spread(10.0) }).with_children(|cols| {
                // Left column: Atmosphere & Time
                cols.spawn(half()).with_children(|left| {
                    ui::section(left, "Atmosphere & fog", |s| {
                        spawn_row_stepper(s, "Fog density", MenuAction::FogDown, MenuAction::FogUp, ValueLabel::FogAmount, "-", "+");
                        spawn_row_toggle(s, "Fog mood", MenuAction::FogMood, ValueLabel::FogMood);
                        spawn_row_stepper(s, "Render distance", MenuAction::RenderDistDown, MenuAction::RenderDistUp, ValueLabel::RenderDist, "-", "+");
                    });
                    ui::section(left, "Time of day", |s| {
                        spawn_row_stepper(s, "Clock", MenuAction::TimeBack, MenuAction::TimeForward, ValueLabel::TimeOfDay, "-1h", "+1h");
                        s.spawn(ui::spread(6.0)).with_children(|row| {
                            for (i, name) in ["Dawn", "Noon", "Sunset", "Night"].into_iter().enumerate() {
                                spawn_btn(row, MenuAction::TimePreset(i as u8), name, 80.0, None);
                            }
                        });
                        spawn_row_toggle(s, "Day/night cycle", MenuAction::TogglePauseTime, ValueLabel::PauseTime);
                        spawn_row_toggle(s, "Time speed", MenuAction::CycleTimeSpeed, ValueLabel::TimeSpeed);
                    });
                });

                // Right column: Visuals, Dream & Player
                cols.spawn(half()).with_children(|right| {
                    ui::section(right, "Visual style", |s| {
                        spawn_row_toggle(s, "Paint style", MenuAction::CyclePaintStyle, ValueLabel::PaintStyle);
                        spawn_row_stepper(s, "Brush size", MenuAction::BrushSmaller, MenuAction::BrushLarger, ValueLabel::BrushScale, "-", "+");
                        spawn_row_toggle(s, "Bloom", MenuAction::CycleBloom, ValueLabel::Bloom);
                        spawn_row_toggle(s, "Cozy soft voxels", MenuAction::ToggleCozy, ValueLabel::Cozy);
                    });
                    ui::section(right, "Dream layers", |s| {
                        spawn_row_toggle(s, "All dream layers", MenuAction::ToggleDreamAll, ValueLabel::DreamAll);
                        s.spawn(ui::spread(6.0)).with_children(|row| {
                            for (action, val) in [
                                (MenuAction::ToggleDreamMotes, ValueLabel::DreamMotes),
                                (MenuAction::ToggleDreamBloom, ValueLabel::DreamBloom),
                                (MenuAction::ToggleDreamSky, ValueLabel::DreamSky),
                                (MenuAction::ToggleDreamBeams, ValueLabel::DreamBeams),
                            ] {
                                spawn_btn(row, action, "", 80.0, Some(val));
                            }
                        });
                    });
                    ui::section(right, "Player & camera", |s| {
                        spawn_row_toggle(s, "Camera view", MenuAction::ToggleView, ValueLabel::CameraView);
                        spawn_row_toggle(s, "Movement", MenuAction::ToggleFly, ValueLabel::Movement);
                    });
                });
            });

            // Footer: compact core controls reminder + Back
            panel.spawn(ui::spread(10.0)).with_children(|ftr| {
                ftr.spawn(text("WASD move · Shift hurry · Space jump · Tab satchel · Q drop · 1-9 hotbar", SMALL, MUTED));
                ftr.spawn((MenuAction::Back, ui::button(Tone::Gold, 130.0))).with_children(|b| {
                    b.spawn(text("Back", MEDIUM, CREAM));
                });
            });
        });
    });
}

fn show_menu_for_shots(mut menu: ResMut<MenuOpen>, mut backdrop: Single<&mut Visibility, With<MenuBackdrop>>) {
    if !menu.open {
        menu.open = true;
        if std::env::var("VILLAGE_UI").is_ok_and(|v| v == "settings") {
            menu.page = Page::Settings;
        }
        **backdrop = Visibility::Inherited;
    }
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
        menu.sure = None;
        if menu.open && menu.page == Page::Settings {
            menu.page = Page::Main;
            return;
        }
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

/// Show the panel of the page we're on.
fn show_page(menu: Res<MenuOpen>, mut panels: Query<(&Page, &mut Node)>) {
    for (page, mut node) in &mut panels {
        let want = if *page == menu.page { Display::Flex } else { Display::None };
        if node.display != want {
            node.display = want;
        }
    }
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn handle_menu_buttons(
    mut mouse: ResMut<ButtonInput<MouseButton>>,
    mut saver: ResMut<Saver>,
    mut menu: ResMut<MenuOpen>,
    mut cursor: Option<Single<&mut CursorOptions>>,
    mut backdrop: Single<&mut Visibility, With<MenuBackdrop>>,
    mut crosshair: Query<&mut Visibility, (With<Crosshair>, Without<MenuBackdrop>)>,
    mut atmo: ResMut<AtmosphereSettings>,
    mut tod: ResMut<TimeOfDay>,
    mut brush: ResMut<Brush>,
    mut cozy: ResMut<CozyShading>,
    mut dream: ResMut<Dream>,
    mut view: ResMut<CameraView>,
    mut player: Single<&mut Player>,
    mut buttons: Query<(&MenuAction, &mut UiButton)>,
) {
    if !menu.open {
        return;
    }
    let page = menu.page;
    for (action, mut button) in &mut buttons {
        if action.page() != page {
            continue;
        }
        let dim = match action {
            MenuAction::Save => !saver.enabled(),
            MenuAction::Load => !saver.has_save(),
            _ => false,
        };
        if button.clicked && !dim {
            let sure = menu.sure.take() == Some(*action);
            match *action {
                MenuAction::Load | MenuAction::NewFarm if !sure => menu.sure = Some(*action),
                MenuAction::Save => saver.want = Some(Want::Save),
                MenuAction::Quit => saver.want = Some(Want::SaveAndQuit),
                MenuAction::Settings => menu.page = Page::Settings,
                MenuAction::Back => menu.page = Page::Main,
                MenuAction::Resume | MenuAction::Load | MenuAction::NewFarm => {
                    match action {
                        MenuAction::Load => saver.want = Some(Want::Load),
                        MenuAction::NewFarm => saver.want = Some(Want::NewFarm),
                        _ => {}
                    }
                    // or the held button would swing the hoe as the menu closes
                    mouse.reset(MouseButton::Left);
                    menu.open = false;
                    **backdrop = Visibility::Hidden;
                    for mut ch in &mut crosshair {
                        *ch = Visibility::Inherited;
                    }
                    if let Some(cursor) = &mut cursor {
                        cursor.grab_mode = CursorGrabMode::Locked;
                        cursor.visible = false;
                    }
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

        let on = match action {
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
        // the first click of two turns it gold
        let tone = if *action == MenuAction::Resume || *action == MenuAction::Back || menu.sure == Some(*action) { Tone::Gold } else { Tone::Wood };
        button.set_if_neq(UiButton { on, dim, tone, ..*button });
    }
}

#[allow(clippy::too_many_arguments)]
fn refresh_menu_labels(
    menu: Res<MenuOpen>,
    saver: Res<Saver>,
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
            ValueLabel::SaveInfo => saver.notice().map(str::to_string).unwrap_or_else(|| saver.describe()),
            ValueLabel::Load if menu.sure == Some(MenuAction::Load) => "Lose changes? Click again".to_string(),
            ValueLabel::Load => "Load last save".to_string(),
            ValueLabel::NewFarm if menu.sure == Some(MenuAction::NewFarm) => "Leave this farm? Click again".to_string(),
            ValueLabel::NewFarm => "New farm".to_string(),
            ValueLabel::Quit => if saver.enabled() { "Save & quit" } else { "Quit" }.to_string(),
            ValueLabel::FogAmount => {
                let pct = (atmo.fog_amount * 100.0).round() as i32;
                if pct == 0 { "Clear".to_string() } else { format!("{pct}%") }
            }
            ValueLabel::FogMood => atmo.fog_mood.name().to_string(),
            ValueLabel::RenderDist => format!("{:.0} m", atmo.render_distance),
            ValueLabel::TimeOfDay => format!("{:02}:{:02}", hh, mm),
            ValueLabel::PauseTime => if tod.paused { "Paused" } else { "Running" }.to_string(),
            ValueLabel::TimeSpeed => format!("{:.0}x", tod.time_speed),
            ValueLabel::PaintStyle => match brush.style {
                Style::Clean => "Clean",
                Style::Pixels => "Pixels",
                Style::Dots => "Dots",
            }
            .to_string(),
            ValueLabel::BrushScale => format!("{:.2}x", brush.scale),
            ValueLabel::Bloom => ["Off", "Soft", "Strong"][brush.bloom].to_string(),
            ValueLabel::Cozy => if cozy.enabled { "On" } else { "Off" }.to_string(),
            ValueLabel::DreamAll => if dream.any_on() { "On" } else { "Off" }.to_string(),
            ValueLabel::DreamMotes => "Motes".to_string(),
            ValueLabel::DreamBloom => "Glow".to_string(),
            ValueLabel::DreamSky => "Sky".to_string(),
            ValueLabel::DreamBeams => "Beams".to_string(),
            ValueLabel::CameraView => view.name().to_string(),
            ValueLabel::Movement => if player.flying { "Flying" } else { "Walking" }.to_string(),
        };
        if text.0 != next {
            text.0 = next;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// These only run with a window; Bevy panics here if what they borrow clashes.
    #[test]
    fn windowed_systems_can_run() {
        let mut world = World::new();
        IntoSystem::into_system(toggle_menu).initialize(&mut world);
        IntoSystem::into_system(handle_menu_buttons).initialize(&mut world);
        IntoSystem::into_system(refresh_menu_labels).initialize(&mut world);
    }
}
