//! The inventory on screen, in the block-game way: a hotbar of nine slots
//! along the bottom, the one in your hand framed, and with E the whole pack
//! laid out over the world, its stacks moved about with the mouse.
//!
//! Controls
//!   1 - 9 / wheel .. pick a hotbar slot
//!   E / Tab ........ open and close the inventory
//!   in it: click picks up / puts down / swaps a stack; right-click takes
//!   half or puts down one; Shift+click sends a stack between the hotbar and
//!   the pack; click outside the panel with a stack to drop it

use bevy::{
    asset::RenderAssetUsages,
    image::ImageSampler,
    input::mouse::AccumulatedMouseScroll,
    prelude::*,
    render::render_resource::{Extent3d, TextureDimension, TextureFormat},
    ui::UiGlobalTransform,
    window::{CursorGrabMode, CursorOptions, PrimaryWindow},
};

use crate::hands::Aim;
use crate::items::{HOTBAR, Inventory, Item, Stack};

// ---------------------------------------------------------------------------
// Icons: little pictures, one pixel to a character
// ---------------------------------------------------------------------------

const HOE: [&str; 16] = [
    "...kkkkkkkkkkkk.",
    "...kssssssskwWk.",
    "...kssSSSSkwWk..",
    "...kSSSSSkwWk...",
    "...kxxxxkwWk....",
    "...kkkkkwWk.....",
    "......kwWk......",
    ".....kwWk.......",
    "....kwWk........",
    "...kwWk.........",
    "..kwWk..........",
    ".kwWk...........",
    "kwWk............",
    "wWk.............",
    "Wk..............",
    "................",
];

/// A seed pouch; L is its tag, D the mark on the tag.
const POUCH: [&str; 16] = [
    "................",
    "......kkkk......",
    ".....kbccbk.....",
    "......kcck......",
    ".....kbbbbk.....",
    "....kbbbbbBk....",
    "...kbbbbbbbBk...",
    "..kbbLLLLLbbBk..",
    "..kbLLLDLLLbBk..",
    "..kbLLDDDLLbBk..",
    "..kbbLLDLLbbBk..",
    "..kbbbbbbbbbBk..",
    "..kBbbbbbbbbBk..",
    "...kBBbbbbBBk...",
    "....kkkkkkkk....",
    "................",
];

const RADISH: [&str; 16] = [
    "......g...g.....",
    ".....gG..gG.....",
    ".....gGg.GG..g..",
    "......gGgGG.gG..",
    ".......GGGgGG...",
    "........GGG.....",
    "......kkRRkk....",
    ".....krrrrrRk...",
    "....krprrrrrRk..",
    "....krprrrrrRk..",
    "....krrrrrrrRk..",
    ".....krrrrrRk...",
    "......krrRRk....",
    ".......kRRk.....",
    "........xk......",
    "........x.......",
];

const SUNFLOWER: [&str; 16] = [
    "......y..y......",
    "...y..yy.yy..y..",
    "...yy.yYyY..yy..",
    "....yYYyyYYyy...",
    "..yyYkNnnNkYyy..",
    "...yknNnnNnkY...",
    "..yYnNnnnnNnYyy.",
    ".yyYnnnNNnnnYyy.",
    "..yYnNnnnnNnYy..",
    "...yknNnnNnkY...",
    "..yyYkNnnNkYyy..",
    "....yYYyyYYy....",
    "...yy.yYyY.yy...",
    "....y..Gy..y....",
    ".......Gg.......",
    ".......Gg.......",
];

fn palette(ch: char) -> Option<[u8; 3]> {
    Some(match ch {
        'k' => [42, 32, 26],
        'w' => [200, 154, 98],
        'W' => [133, 94, 56],
        's' => [190, 190, 196],
        'S' => [104, 104, 114],
        'x' => [246, 242, 232],
        'b' => [206, 176, 124],
        'B' => [150, 120, 80],
        'c' => [240, 228, 190],
        'r' => [220, 42, 66],
        'R' => [148, 22, 42],
        'p' => [250, 142, 158],
        'g' => [108, 180, 56],
        'G' => [52, 114, 32],
        'y' => [255, 210, 40],
        'Y' => [234, 148, 16],
        'n' => [114, 72, 30],
        'N' => [66, 38, 18],
        _ => return None,
    })
}

/// The picture for an item, one row of characters per row of pixels.
fn art(item: Item) -> Vec<String> {
    let pouch = |tag: char, dot: char| POUCH.iter().map(|r| r.replace('L', &tag.to_string()).replace('D', &dot.to_string())).collect();
    match item {
        Item::Hoe => HOE.iter().map(|s| s.to_string()).collect(),
        Item::Seeds(crate::crops::Crop::Radish) => pouch('r', 'g'),
        Item::Seeds(crate::crops::Crop::Sunflower) => pouch('y', 'N'),
        Item::Produce(crate::crops::Crop::Radish) => RADISH.iter().map(|s| s.to_string()).collect(),
        Item::Produce(crate::crops::Crop::Sunflower) => SUNFLOWER.iter().map(|s| s.to_string()).collect(),
    }
}

fn icon_image(item: Item) -> Image {
    let rows = art(item);
    let mut data = vec![0u8; 16 * 16 * 4];
    for (y, row) in rows.iter().enumerate() {
        for (x, ch) in row.chars().enumerate() {
            if let Some([r, g, b]) = palette(ch) {
                data[(y * 16 + x) * 4..][..4].copy_from_slice(&[r, g, b, 255]);
            }
        }
    }
    let mut image = Image::new(Extent3d { width: 16, height: 16, depth_or_array_layers: 1 }, TextureDimension::D2, data, TextureFormat::Rgba8UnormSrgb, RenderAssetUsages::default());
    image.sampler = ImageSampler::nearest();
    image
}

#[derive(Resource)]
struct Icons(Vec<Handle<Image>>);

// ---------------------------------------------------------------------------
// Layout
// ---------------------------------------------------------------------------

const SLOT: f32 = 46.0;
const ICON: f32 = 32.0;
/// The slot index the stack on the mouse is drawn by.
const ON_MOUSE: usize = usize::MAX;

#[derive(Component)]
struct SlotBox {
    index: usize,
    /// in the open inventory (true) or the hotbar along the bottom
    screen: bool,
}

#[derive(Component)]
struct SlotIcon(usize);

#[derive(Component)]
struct SlotCount(usize);

#[derive(Component)]
struct Screen;

#[derive(Component)]
struct Panel;

#[derive(Component)]
struct OnMouse;

#[derive(Component)]
struct Tooltip;

#[derive(Component)]
struct HintText;

#[derive(Component)]
struct NameText;

/// The name of the thing just taken in hand, shown for a moment.
#[derive(Resource, Default)]
struct NameFlash {
    last: Option<Item>,
    t: f32,
}

/// Stacks let go of from the inventory, to be dropped in front of you.
#[derive(Resource, Default)]
pub struct Dropped(pub Vec<Stack>);

fn text(s: &str, size: f32, colour: Color) -> impl Bundle {
    (Text::new(s), TextFont { font_size: FontSize::Px(size), ..default() }, TextColor(colour), TextShadow::default())
}

fn slot_contents(p: &mut ChildSpawnerCommands, index: usize, icons: &Icons) {
    p.spawn((SlotIcon(index), ImageNode::new(icons.0[0].clone()), Node { width: px(ICON), height: px(ICON), ..default() }, Visibility::Hidden));
    p.spawn((
        SlotCount(index),
        text("", 15.0, Color::WHITE),
        Node { position_type: PositionType::Absolute, right: px(2), bottom: px(-1), ..default() },
    ));
}

fn spawn_slot(p: &mut ChildSpawnerCommands, index: usize, screen: bool, icons: &Icons) {
    let (bg, border) = if screen {
        // sunk into the panel: dark above and to the left, light below and right
        let dark = Color::srgb(0.24, 0.22, 0.20);
        let light = Color::srgb(0.98, 0.96, 0.92);
        (Color::srgb(0.55, 0.52, 0.48), BorderColor { top: dark, left: dark, bottom: light, right: light })
    } else {
        (Color::srgba(0.07, 0.06, 0.05, 0.55), BorderColor::all(Color::srgba(0.30, 0.27, 0.24, 0.8)))
    };
    p.spawn((
        SlotBox { index, screen },
        Node {
            width: px(SLOT),
            height: px(SLOT),
            border: UiRect::all(px(if screen { 2.0 } else { 3.0 })),
            justify_content: JustifyContent::Center,
            align_items: AlignItems::Center,
            ..default()
        },
        BackgroundColor(bg),
        border,
    ))
    .with_children(|p| slot_contents(p, index, icons));
}

fn setup_ui(mut commands: Commands, mut images: ResMut<Assets<Image>>, open: Option<Res<StartOpen>>) {
    let icons = Icons(Item::ALL.iter().map(|i| images.add(icon_image(*i))).collect());

    // the crosshair
    commands.spawn((
        text("+", 24.0, Color::srgba(1.0, 1.0, 1.0, 0.85)),
        Node { position_type: PositionType::Absolute, top: percent(50), left: percent(50), margin: UiRect { left: px(-7), top: px(-15), ..default() }, ..default() },
    ));

    // along the bottom: what you're looking at, the name of what's in hand, the hotbar
    commands
        .spawn(Node {
            position_type: PositionType::Absolute,
            bottom: px(10),
            width: percent(100),
            flex_direction: FlexDirection::Column,
            align_items: AlignItems::Center,
            row_gap: px(6),
            ..default()
        })
        .with_children(|p| {
            p.spawn((HintText, text("", 17.0, Color::srgba(1.0, 0.98, 0.92, 0.95)), TextLayout::justify(Justify::Center)));
            p.spawn((NameText, text("", 18.0, Color::srgba(1.0, 1.0, 1.0, 0.0))));
            p.spawn((
                Node { flex_direction: FlexDirection::Row, padding: UiRect::all(px(3)), column_gap: px(0), ..default() },
                BackgroundColor(Color::srgba(0.05, 0.04, 0.03, 0.35)),
            ))
            .with_children(|p| {
                for i in 0..HOTBAR {
                    spawn_slot(p, i, false, &icons);
                }
            });
        });

    // the inventory, over a dimmed world
    let shown = open.is_some();
    commands
        .spawn((
            Screen,
            Node {
                position_type: PositionType::Absolute,
                width: percent(100),
                height: percent(100),
                justify_content: JustifyContent::Center,
                align_items: AlignItems::Center,
                display: if shown { Display::Flex } else { Display::None },
                ..default()
            },
            BackgroundColor(Color::srgba(0.0, 0.0, 0.0, 0.45)),
            GlobalZIndex(10),
        ))
        .with_children(|p| {
            let light = Color::srgb(1.0, 0.99, 0.95);
            let dark = Color::srgb(0.33, 0.31, 0.28);
            p.spawn((
                Panel,
                Node { flex_direction: FlexDirection::Column, padding: UiRect::all(px(14)), border: UiRect::all(px(4)), row_gap: px(4), ..default() },
                BackgroundColor(Color::srgb(0.78, 0.75, 0.70)),
                BorderColor { top: light, left: light, bottom: dark, right: dark },
            ))
            .with_children(|p| {
                p.spawn((Text::new("Inventory"), TextFont { font_size: FontSize::Px(18.0), ..default() }, TextColor(Color::srgb(0.25, 0.23, 0.21)), Node { margin: UiRect::bottom(px(6)), ..default() }));
                for row in 0..3 {
                    p.spawn(Node { flex_direction: FlexDirection::Row, ..default() }).with_children(|p| {
                        for col in 0..HOTBAR {
                            spawn_slot(p, HOTBAR + row * HOTBAR + col, true, &icons);
                        }
                    });
                }
                p.spawn(Node { flex_direction: FlexDirection::Row, margin: UiRect::top(px(12)), ..default() }).with_children(|p| {
                    for i in 0..HOTBAR {
                        spawn_slot(p, i, true, &icons);
                    }
                });
            });
        });

    // the stack on the mouse, and the name of what's under it
    commands
        .spawn((
            OnMouse,
            Node { position_type: PositionType::Absolute, width: px(SLOT), height: px(SLOT), justify_content: JustifyContent::Center, align_items: AlignItems::Center, ..default() },
            GlobalZIndex(20),
        ))
        .with_children(|p| slot_contents(p, ON_MOUSE, &icons));
    commands.spawn((
        Tooltip,
        text("", 16.0, Color::WHITE),
        Node { position_type: PositionType::Absolute, padding: UiRect::axes(px(6), px(3)), ..default() },
        BackgroundColor(Color::srgba(0.10, 0.04, 0.14, 0.9)),
        GlobalZIndex(30),
        Visibility::Hidden,
    ));
    commands.insert_resource(icons);
}

// ---------------------------------------------------------------------------
// Keeping it up to date
// ---------------------------------------------------------------------------

fn refresh_slots(inv: Res<Inventory>, icons: Res<Icons>, mut slot_icons: Query<(&SlotIcon, &mut ImageNode, &mut Visibility)>, mut counts: Query<(&SlotCount, &mut Text)>, mut boxes: Query<(&SlotBox, &mut BorderColor)>) {
    if !inv.is_changed() {
        return;
    }
    let stack_at = |i: usize| if i == ON_MOUSE { inv.cursor } else { inv.slots[i] };
    for (s, mut img, mut vis) in &mut slot_icons {
        match stack_at(s.0) {
            Some(st) => {
                img.image = icons.0[st.item.index()].clone();
                *vis = Visibility::Inherited;
            }
            None => *vis = Visibility::Hidden,
        }
    }
    for (s, mut t) in &mut counts {
        let n = stack_at(s.0).map(|s| s.count).unwrap_or(0);
        t.0 = if n > 1 { n.to_string() } else { String::new() };
    }
    for (b, mut border) in &mut boxes {
        if !b.screen {
            *border = if b.index == inv.selected { BorderColor::all(Color::srgb(1.0, 0.97, 0.86)) } else { BorderColor::all(Color::srgba(0.30, 0.27, 0.24, 0.8)) };
        }
    }
}

fn refresh_text(time: Res<Time>, inv: Res<Inventory>, aim: Option<Res<Aim>>, mut flash: ResMut<NameFlash>, mut hint: Single<&mut Text, (With<HintText>, Without<NameText>)>, name: Single<(&mut Text, &mut TextColor, &mut TextShadow), With<NameText>>) {
    let held = inv.held().map(|s| s.item);
    if held != flash.last {
        flash.last = held;
        flash.t = 0.0;
    }
    flash.t += time.delta_secs();
    let (mut name_text, mut name_colour, mut shadow) = name.into_inner();
    let a = if inv.open { 0.0 } else { (1.0 - (flash.t - 1.5) / 0.6).clamp(0.0, 1.0) };
    name_text.0 = held.map(|i| i.name().to_string()).unwrap_or_default();
    name_colour.0 = Color::srgba(1.0, 1.0, 1.0, a);
    shadow.color = Color::srgba(0.0, 0.0, 0.0, 0.8 * a);
    let want = if inv.open { String::new() } else { aim.map(|a| a.hint.clone()).unwrap_or_default() };
    if hint.0 != want {
        hint.0 = want;
    }
}

/// The slot under the mouse, in the open inventory.
fn slot_under(window: &Window, slots: &Query<(&SlotBox, &ComputedNode, &UiGlobalTransform, &mut BackgroundColor)>) -> Option<usize> {
    let p = window.physical_cursor_position()?;
    slots.iter().find(|(b, node, t, _)| b.screen && node.contains_point(**t, p)).map(|(b, ..)| b.index)
}

/// Hotbar picks, opening and closing, and moving stacks with the mouse.
#[allow(clippy::too_many_arguments)]
fn inventory_input(
    mut keys: ResMut<ButtonInput<KeyCode>>,
    mouse: Res<ButtonInput<MouseButton>>,
    scroll: Res<AccumulatedMouseScroll>,
    mut inv: ResMut<Inventory>,
    mut dropped: ResMut<Dropped>,
    cursor: Single<&mut CursorOptions>,
    window: Single<&Window, With<PrimaryWindow>>,
    mut slots: Query<(&SlotBox, &ComputedNode, &UiGlobalTransform, &mut BackgroundColor)>,
    panel: Single<(&ComputedNode, &UiGlobalTransform), With<Panel>>,
    mut screen: Single<&mut Node, With<Screen>>,
    mut on_mouse: Single<&mut Node, (With<OnMouse>, Without<Screen>, Without<Tooltip>)>,
    tooltip: Single<(&mut Node, &mut Text, &mut Visibility), (With<Tooltip>, Without<Screen>, Without<OnMouse>)>,
) {
    let mut cursor = cursor.into_inner();
    let toggle = keys.just_pressed(KeyCode::KeyE) || keys.just_pressed(KeyCode::Tab);
    if !inv.open {
        for (i, k) in [KeyCode::Digit1, KeyCode::Digit2, KeyCode::Digit3, KeyCode::Digit4, KeyCode::Digit5, KeyCode::Digit6, KeyCode::Digit7, KeyCode::Digit8, KeyCode::Digit9].into_iter().enumerate() {
            if keys.just_pressed(k) {
                inv.selected = i;
            }
        }
        if scroll.delta.y.abs() > 0.0 && cursor.grab_mode != CursorGrabMode::None {
            let step = if scroll.delta.y > 0.0 { HOTBAR - 1 } else { 1 };
            inv.selected = (inv.selected + step) % HOTBAR;
        }
        if toggle {
            inv.open = true;
            cursor.grab_mode = CursorGrabMode::None;
            cursor.visible = true;
            screen.display = Display::Flex;
        }
        let (_, _, mut vis) = tooltip.into_inner();
        *vis = Visibility::Hidden;
        return;
    }

    let esc = keys.just_pressed(KeyCode::Escape);
    if toggle || esc {
        if esc {
            // so it doesn't also let go of the mouse
            keys.clear_just_pressed(KeyCode::Escape);
        }
        if let Some(left) = inv.close() {
            dropped.0.push(left);
        }
        cursor.grab_mode = CursorGrabMode::Locked;
        cursor.visible = false;
        screen.display = Display::None;
        let (_, _, mut vis) = tooltip.into_inner();
        *vis = Visibility::Hidden;
        return;
    }

    let under = slot_under(&window, &slots);
    // light the slot under the mouse
    for (b, _, _, mut bg) in &mut slots {
        if b.screen {
            let want = if Some(b.index) == under { Color::srgb(0.72, 0.69, 0.64) } else { Color::srgb(0.55, 0.52, 0.48) };
            if bg.0 != want {
                bg.0 = want;
            }
        }
    }
    let left = mouse.just_pressed(MouseButton::Left);
    let right = mouse.just_pressed(MouseButton::Right);
    let shift = keys.pressed(KeyCode::ShiftLeft) || keys.pressed(KeyCode::ShiftRight);
    if left || right {
        match under {
            Some(i) if shift && left => inv.quick_move(i),
            Some(i) => inv.click(i, right),
            None => {
                let (node, t) = *panel;
                let inside = window.physical_cursor_position().is_some_and(|p| node.contains_point(*t, p));
                if !inside && let Some(c) = inv.cursor {
                    // let go outside the panel: drop it (right-click drops just one)
                    if right {
                        dropped.0.push(Stack::new(c.item, 1));
                        inv.cursor = (c.count > 1).then(|| Stack::new(c.item, c.count - 1));
                    } else {
                        dropped.0.push(c);
                        inv.cursor = None;
                    }
                }
            }
        }
    }

    // the stack on the mouse follows it; the name of what's under it beside
    let at = window.cursor_position().unwrap_or_default();
    on_mouse.left = px(at.x - SLOT * 0.5);
    on_mouse.top = px(at.y - SLOT * 0.5);
    let (mut tip_node, mut tip_text, mut vis) = tooltip.into_inner();
    match under.and_then(|i| inv.slots[i]).filter(|_| inv.cursor.is_none()) {
        Some(s) => {
            *vis = Visibility::Inherited;
            if tip_text.0 != s.item.name() {
                tip_text.0 = s.item.name().to_string();
            }
            tip_node.left = px(at.x + 14.0);
            tip_node.top = px(at.y - 28.0);
        }
        None => *vis = Visibility::Hidden,
    }
}

/// The inventory's input: runs before anything else reading the keys.
#[derive(SystemSet, Debug, Clone, PartialEq, Eq, Hash)]
pub struct InventoryInput;

/// For the windowless renders: start with the inventory open (VILLAGE_INVENTORY=1).
#[derive(Resource)]
pub struct StartOpen;

pub struct InventoryUiPlugin {
    pub interactive: bool,
}

impl Plugin for InventoryUiPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<NameFlash>().init_resource::<Dropped>().add_systems(Startup, setup_ui).add_systems(Update, (refresh_slots, refresh_text));
        if self.interactive {
            app.add_systems(Update, inventory_input.in_set(InventoryInput).before(refresh_slots));
        } else if std::env::var("VILLAGE_INVENTORY").is_ok() {
            app.insert_resource(StartOpen);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn icons_are_sixteen_square() {
        for item in Item::ALL {
            let rows = art(item);
            assert_eq!(rows.len(), 16, "{item:?}");
            for r in rows {
                assert_eq!(r.chars().count(), 16, "{item:?}: {r}");
                assert!(r.chars().all(|c| c == '.' || palette(c).is_some()), "{item:?}: {r}");
            }
        }
    }
}
