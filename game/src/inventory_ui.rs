//! The inventory on screen: a hotbar of nine slots along the bottom, the one
//! in your hand framed.
//!
//! Controls
//!   1 - 9 / wheel .. pick a hotbar slot

use bevy::{
    asset::RenderAssetUsages,
    image::ImageSampler,
    input::mouse::AccumulatedMouseScroll,
    prelude::*,
    render::render_resource::{Extent3d, TextureDimension, TextureFormat},
    window::{CursorGrabMode, CursorOptions},
};

use crate::hands::Aim;
use crate::items::{HOTBAR, Inventory, Item};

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

#[derive(Component)]
struct SlotBox(usize);

#[derive(Component)]
struct SlotIcon(usize);

#[derive(Component)]
struct SlotCount(usize);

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

fn spawn_slot(p: &mut ChildSpawnerCommands, index: usize, icons: &Icons) {
    p.spawn((
        SlotBox(index),
        Node {
            width: px(SLOT),
            height: px(SLOT),
            border: UiRect::all(px(3)),
            justify_content: JustifyContent::Center,
            align_items: AlignItems::Center,
            ..default()
        },
        BackgroundColor(Color::srgba(0.07, 0.06, 0.05, 0.55)),
        BorderColor::all(Color::srgba(0.30, 0.27, 0.24, 0.8)),
    ))
    .with_children(|p| slot_contents(p, index, icons));
}

fn setup_ui(mut commands: Commands, mut images: ResMut<Assets<Image>>) {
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
                    spawn_slot(p, i, &icons);
                }
            });
        });

    commands.insert_resource(icons);
}

// ---------------------------------------------------------------------------
// Keeping it up to date
// ---------------------------------------------------------------------------

fn refresh_slots(inv: Res<Inventory>, icons: Res<Icons>, mut slot_icons: Query<(&SlotIcon, &mut ImageNode, &mut Visibility)>, mut counts: Query<(&SlotCount, &mut Text)>, mut boxes: Query<(&SlotBox, &mut BorderColor)>) {
    if !inv.is_changed() {
        return;
    }
    for (s, mut img, mut vis) in &mut slot_icons {
        match inv.slots[s.0] {
            Some(st) => {
                img.image = icons.0[st.item.index()].clone();
                *vis = Visibility::Inherited;
            }
            None => *vis = Visibility::Hidden,
        }
    }
    for (s, mut t) in &mut counts {
        let n = inv.slots[s.0].map(|s| s.count).unwrap_or(0);
        t.0 = if n > 1 { n.to_string() } else { String::new() };
    }
    for (b, mut border) in &mut boxes {
        *border = if b.0 == inv.selected { BorderColor::all(Color::srgb(1.0, 0.97, 0.86)) } else { BorderColor::all(Color::srgba(0.30, 0.27, 0.24, 0.8)) };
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
    let a = (1.0 - (flash.t - 1.5) / 0.6).clamp(0.0, 1.0);
    name_text.0 = held.map(|i| i.name().to_string()).unwrap_or_default();
    name_colour.0 = Color::srgba(1.0, 1.0, 1.0, a);
    shadow.color = Color::srgba(0.0, 0.0, 0.0, 0.8 * a);
    let want = aim.map(|a| a.hint.clone()).unwrap_or_default();
    if hint.0 != want {
        hint.0 = want;
    }
}

/// Picking a hotbar slot with the number keys or the wheel.
fn hotbar_input(keys: Res<ButtonInput<KeyCode>>, scroll: Res<AccumulatedMouseScroll>, mut inv: ResMut<Inventory>, cursor: Single<&CursorOptions>) {
    for (i, k) in [KeyCode::Digit1, KeyCode::Digit2, KeyCode::Digit3, KeyCode::Digit4, KeyCode::Digit5, KeyCode::Digit6, KeyCode::Digit7, KeyCode::Digit8, KeyCode::Digit9].into_iter().enumerate() {
        if keys.just_pressed(k) {
            inv.selected = i;
        }
    }
    if scroll.delta.y.abs() > 0.0 && cursor.grab_mode != CursorGrabMode::None {
        let step = if scroll.delta.y > 0.0 { HOTBAR - 1 } else { 1 };
        inv.selected = (inv.selected + step) % HOTBAR;
    }
}

pub struct InventoryUiPlugin {
    pub interactive: bool,
}

impl Plugin for InventoryUiPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<NameFlash>().add_systems(Startup, setup_ui).add_systems(Update, (refresh_slots, refresh_text));
        if self.interactive {
            app.add_systems(Update, hotbar_input.before(refresh_slots));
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
