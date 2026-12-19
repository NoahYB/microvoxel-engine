//! The inventory on screen: a hotbar of nine slots along the bottom, plus a
//! full 36-slot satchel overlay (27 satchel slots + 9 hotbar slots) for
//! rearranging, splitting, quick-moving, sorting, restocking, and dropping.
//!
//! Controls
//!   1 - 9 / wheel ...... pick a hotbar slot
//!   Tab / I ............ open / close the satchel
//!   Esc ................ close the satchel (when open)
//!   L-Click ............ pick up / place / merge / swap stack
//!   R-Click ............ split stack in half / place 1 item
//!   Shift + L-Click .... quick-move between hotbar and satchel
//!   1 - 9 (hovering) ... swap hovered slot with that hotbar slot
//!   Q (Ctrl+Q) ......... drop 1 (or whole stack) from hovered slot

use bevy::{
    asset::RenderAssetUsages,
    image::ImageSampler,
    input::mouse::AccumulatedMouseScroll,
    prelude::*,
    render::render_resource::{Extent3d, TextureDimension, TextureFormat},
    window::{CursorGrabMode, CursorOptions, PrimaryWindow},
};

use crate::editor::Editing;
use crate::hands::Aim;
use crate::items::{BACKPACK_ROWS, HOTBAR, Inventory, Item, ItemLooks, Stack, TOTAL_SLOTS, WorldItem, spawn_world_item};
use crate::terrain;
use crate::voxel::VoxelWorld;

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

const SHOVEL: [&str; 16] = [
    "...........kkkk.",
    "..........kssxxk",
    ".........ksssxxk",
    "........ksssssxk",
    "........kSSsssk.",
    "........kSSSSk..",
    ".......kwWkkk...",
    "......kwWk......",
    ".....kwWk.......",
    "....kwWk........",
    "...kwWk.........",
    ".kkwWk..........",
    "kwkWk...........",
    "kW.kwk..........",
    ".kWWk...........",
    "..kk............",
];

const PICKAXE: [&str; 16] = [
    "....kkkkkk......",
    "...kxsssskkk....",
    "..kxSSssssSSk...",
    "...kk...kkSSSk..",
    ".........kwWkSk.",
    "........kwWkkSk.",
    ".......kwWk.ksk.",
    "......kwWk..ksk.",
    ".....kwWk...kxk.",
    "....kwWk....kxk.",
    "...kwWk......k..",
    "..kwWk..........",
    ".kwWk...........",
    "kwWk............",
    "wWk.............",
    "Wk..............",
];

/// The old sword from the woods, point up and to the right.
const SWORD: [&str; 16] = [
    ".............kk.",
    "............kxsk",
    "...........kxsk.",
    "..........kxsk..",
    ".........kxsk...",
    "........kxsk....",
    ".......kxsk.....",
    "..kk..kxsk......",
    "..kyk.kxsk......",
    "...kykxsk.......",
    "....kYyk........",
    "....knkYk.......",
    "...knk.kyk......",
    "..knk...kk......",
    ".kYk............",
    "..k.............",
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

const DIRT: [&str; 16] = [
    "................",
    "................",
    "......kkkk......",
    "....kknnnnk.....",
    "...knnNNNNnk....",
    "..knNnNNnnNnk...",
    "..kNNnnNNnNNk...",
    ".kNnNNnNNnnNNk..",
    ".kNNnNNnNNnNNk..",
    ".kNNnnNNNNnNNk..",
    "..kNNNNNNNNNk...",
    "...kNNNNNNNk....",
    "....kkkkkkk.....",
    "................",
    "................",
    "................",
];

const BUCKET: [&str; 16] = [
    "................",
    ".....kkkkkk.....",
    "....ks....sk....",
    "...ks......sk...",
    "..ksskkkkkkssk..",
    "..ksaaaaaaaaSk..",
    "..kSaaaaaaaaSk..",
    "..kSssSSSSssSk..",
    "...kSssssssSk...",
    "...kSssssssSk...",
    "...kSssSSssSk...",
    "....kSssssSk....",
    "....kSssssSk....",
    ".....kkkkkk.....",
    "................",
    "................",
];

const LAVENDER: [&str; 16] = [
    ".......vv.......",
    "....v..vV..v....",
    "...vV.vVv.vV....",
    "...vVvvVvvVv....",
    "....VvVVvVV.....",
    "....vVvvvVv.....",
    ".....VvVvV......",
    ".....gVgVg......",
    "......ggg.......",
    ".....gGgGg......",
    "......ccc.......",
    "......gGg.......",
    ".....gGgGg......",
    ".....g.G.g......",
    "................",
    "................",
];

const POPPY: [&str; 16] = [
    "................",
    ".....rrrrrr.....",
    "...rrrrrrrrrr...",
    "..rrrppRRpprrr..",
    "..rrrpkkkkprrr..",
    "..rrrkkkykkrrr..",
    "..rrrpkkkkprrr..",
    "...rrRRRRRRrr...",
    "....rRRRRRRr....",
    "......gggg......",
    ".......gG.......",
    "......gGg.......",
    ".......Gg.......",
    ".......gG.......",
    ".......G........",
    "................",
];

const STRAWBERRY: [&str; 16] = [
    "................",
    ".......g........",
    ".....g.G.g......",
    "....gGGgGGg.....",
    ".....ggggg......",
    "....krrrrrk.....",
    "...krryrrryk....",
    "...krrrrrrrk....",
    "...krryrryrk....",
    "....krrrrrk.....",
    "....krryrrk.....",
    ".....krrRk......",
    "......kRk.......",
    ".......k........",
    "................",
    "................",
];

const BLUEBELL: [&str; 16] = [
    "................",
    "......gggg......",
    ".....gG..gg.....",
    "....gG...uug....",
    "....gG..uUUu....",
    "....gG..uUUu....",
    "....gG.uU.Uu....",
    "....gG...uu.....",
    "....gG..uUUu....",
    "....gG..uUUu....",
    "....gG.uU..Uu...",
    "....gG..........",
    "....gG..........",
    ".....G..........",
    "................",
    "................",
];

const PUMPKIN: [&str; 16] = [
    "................",
    ".......gg.......",
    "......gGg.......",
    ".......G........",
    "....kkOOkk......",
    "..kkoOoooOkk....",
    ".koOoOoooOoOk...",
    ".koOoOoooOoOk...",
    ".koOoOoooOoOk...",
    ".kOOoOoooOoOk...",
    ".kOOoOoooOOOk...",
    "..kOOoOOOOkOk...",
    "...kOOOOOOOk....",
    "....kkkkkkk.....",
    "................",
    "................",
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
        'a' => [66, 154, 196],
        'v' => [174, 102, 248],
        'V' => [110, 48, 206],
        'u' => [82, 148, 252],
        'U' => [40, 80, 212],
        'o' => [246, 128, 24],
        'O' => [194, 78, 12],
        _ => return None,
    })
}

/// The picture for an item, one row of characters per row of pixels.
fn art(item: Item) -> Vec<String> {
    let pouch = |tag: char, dot: char| POUCH.iter().map(|r| r.replace('L', &tag.to_string()).replace('D', &dot.to_string())).collect();
    match item {
        Item::Hoe => HOE.iter().map(|s| s.to_string()).collect(),
        Item::Shovel => SHOVEL.iter().map(|s| s.to_string()).collect(),
        Item::Pickaxe => PICKAXE.iter().map(|s| s.to_string()).collect(),
        Item::Dirt => DIRT.iter().map(|s| s.to_string()).collect(),
        Item::WaterBucket => BUCKET.iter().map(|s| s.to_string()).collect(),
        Item::Seeds(crate::crops::Crop::Radish) => pouch('r', 'g'),
        Item::Seeds(crate::crops::Crop::Sunflower) => pouch('y', 'N'),
        Item::Seeds(crate::crops::Crop::Lavender) => pouch('v', 'V'),
        Item::Seeds(crate::crops::Crop::Poppy) => pouch('r', 'k'),
        Item::Seeds(crate::crops::Crop::Strawberry) => pouch('r', 'x'),
        Item::Seeds(crate::crops::Crop::Bluebell) => pouch('u', 'U'),
        Item::Seeds(crate::crops::Crop::Pumpkin) => pouch('o', 'g'),
        Item::Produce(crate::crops::Crop::Radish) => RADISH.iter().map(|s| s.to_string()).collect(),
        Item::Produce(crate::crops::Crop::Sunflower) => SUNFLOWER.iter().map(|s| s.to_string()).collect(),
        Item::Produce(crate::crops::Crop::Lavender) => LAVENDER.iter().map(|s| s.to_string()).collect(),
        Item::Produce(crate::crops::Crop::Poppy) => POPPY.iter().map(|s| s.to_string()).collect(),
        Item::Produce(crate::crops::Crop::Strawberry) => STRAWBERRY.iter().map(|s| s.to_string()).collect(),
        Item::Produce(crate::crops::Crop::Bluebell) => BLUEBELL.iter().map(|s| s.to_string()).collect(),
        Item::Produce(crate::crops::Crop::Pumpkin) => PUMPKIN.iter().map(|s| s.to_string()).collect(),
        Item::Sword => SWORD.iter().map(|s| s.to_string()).collect(),
    }
}

pub(crate) fn icon_image(item: Item) -> Image {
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
// Layout & state
// ---------------------------------------------------------------------------

const SLOT: f32 = 46.0;
const SATCHEL_SLOT: f32 = 50.0;
const ICON: f32 = 32.0;

const PANEL_BG: Color = Color::srgba(0.08, 0.07, 0.055, 0.92);
const PANEL_BORDER: Color = Color::srgba(0.42, 0.36, 0.28, 0.9);
const SLOT_BG: Color = Color::srgba(0.07, 0.06, 0.05, 0.58);
const SLOT_HOVER_BG: Color = Color::srgba(0.20, 0.17, 0.13, 0.85);
const SLOT_BORDER: Color = Color::srgba(0.30, 0.27, 0.24, 0.8);
const SLOT_SELECTED_BORDER: Color = Color::srgb(1.0, 0.97, 0.86);
const SLOT_HOVER_BORDER: Color = Color::srgb(0.98, 0.86, 0.58);
const BTN_BG: Color = Color::srgba(0.22, 0.19, 0.15, 0.9);
const BTN_HOVER_BG: Color = Color::srgba(0.34, 0.29, 0.22, 0.95);
const TEXT_CREAM: Color = Color::srgb(0.98, 0.95, 0.88);
const TEXT_MUTED: Color = Color::srgba(0.88, 0.83, 0.74, 0.72);
const TEXT_GOLD: Color = Color::srgb(0.98, 0.85, 0.52);

/// Whether the full 36-slot satchel overlay is open.
#[derive(Resource, Default)]
pub struct InventoryOpen {
    pub open: bool,
    pub consumed_escape: bool,
}

/// A stack currently picked up on the mouse cursor while the satchel is open.
#[derive(Resource, Default)]
pub(crate) struct HeldCursor(Option<Stack>);

/// Which inventory slot (`0..TOTAL_SLOTS`) the mouse cursor is hovering in the satchel.
#[derive(Resource, Default)]
pub(crate) struct HoveredSlot(Option<usize>);

#[derive(Component)]
pub(crate) struct Crosshair;

#[derive(Component)]
pub(crate) struct HotbarHud;

#[derive(Component)]
pub(crate) struct SatchelBackdrop;

#[derive(Component)]
struct SatchelPanel;

#[derive(Component)]
struct SatchelSlot;

#[derive(Component)]
struct SatchelCountText;

#[derive(Clone, Copy, PartialEq, Eq)]
enum ActionKind {
    Sort,
    Restock,
}

#[derive(Component)]
struct ActionButton(ActionKind);

#[derive(Component)]
struct TooltipTitle;

#[derive(Component)]
struct TooltipMeta;

#[derive(Component)]
struct TooltipBody;

#[derive(Component)]
struct CursorGhost;

#[derive(Component)]
struct CursorGhostIcon;

#[derive(Component)]
struct CursorGhostCount;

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

fn slot_contents(p: &mut ChildSpawnerCommands, index: usize, icons: &Icons, show_hotkey: bool) {
    if show_hotkey && index < HOTBAR {
        p.spawn((
            text(&(index + 1).to_string(), 10.5, Color::srgba(0.92, 0.88, 0.78, 0.55)),
            Node { position_type: PositionType::Absolute, left: px(3), top: px(1), ..default() },
        ));
    }
    p.spawn((SlotIcon(index), ImageNode::new(icons.0[0].clone()), Node { width: px(ICON), height: px(ICON), ..default() }, Visibility::Hidden));
    p.spawn((
        SlotCount(index),
        text("", 14.5, Color::WHITE),
        Node { position_type: PositionType::Absolute, right: px(3), bottom: px(0), ..default() },
    ));
}

fn spawn_slot(p: &mut ChildSpawnerCommands, index: usize, icons: &Icons, size: f32, satchel: bool) {
    let mut e = p.spawn((
        SlotBox(index),
        Node {
            width: px(size),
            height: px(size),
            border: UiRect::all(px(2.5)),
            justify_content: JustifyContent::Center,
            align_items: AlignItems::Center,
            ..default()
        },
        BackgroundColor(SLOT_BG),
        BorderColor::all(SLOT_BORDER),
    ));
    if satchel {
        e.insert(SatchelSlot);
    }
    e.with_children(|p| slot_contents(p, index, icons, index < HOTBAR));
}

fn setup_ui(mut commands: Commands, mut images: ResMut<Assets<Image>>) {
    let icons = Icons(Item::ALL.iter().map(|i| images.add(icon_image(*i))).collect());

    // the crosshair
    commands.spawn((
        Crosshair,
        text("+", 24.0, Color::srgba(1.0, 1.0, 1.0, 0.85)),
        Node { position_type: PositionType::Absolute, top: percent(50), left: percent(50), margin: UiRect { left: px(-7), top: px(-15), ..default() }, ..default() },
    ));

    // along the bottom: what you're looking at, the name of what's in hand, the hotbar
    commands
        .spawn((
            HotbarHud,
            Node {
                position_type: PositionType::Absolute,
                bottom: px(10),
                width: percent(100),
                flex_direction: FlexDirection::Column,
                align_items: AlignItems::Center,
                row_gap: px(6),
                ..default()
            },
        ))
        .with_children(|p| {
            p.spawn((HintText, text("", 17.0, Color::srgba(1.0, 0.98, 0.92, 0.95)), TextLayout::justify(Justify::Center)));
            p.spawn((NameText, text("", 18.0, Color::srgba(1.0, 1.0, 1.0, 0.0))));
            p.spawn((
                Node { flex_direction: FlexDirection::Row, padding: UiRect::all(px(3)), column_gap: px(2), ..default() },
                BackgroundColor(Color::srgba(0.05, 0.04, 0.03, 0.38)),
            ))
            .with_children(|p| {
                for i in 0..HOTBAR {
                    spawn_slot(p, i, &icons, SLOT, false);
                }
            });
        });

    // full 36-slot satchel overlay (hidden until Tab / I)
    commands
        .spawn((
            SatchelBackdrop,
            GlobalZIndex(20),
            Visibility::Hidden,
            Node {
                position_type: PositionType::Absolute,
                width: percent(100),
                height: percent(100),
                justify_content: JustifyContent::Center,
                align_items: AlignItems::Center,
                ..default()
            },
            BackgroundColor(Color::srgba(0.03, 0.025, 0.02, 0.48)),
        ))
        .with_children(|bg| {
            bg.spawn((
                SatchelPanel,
                Node {
                    flex_direction: FlexDirection::Column,
                    padding: UiRect::all(px(16)),
                    row_gap: px(10),
                    border: UiRect::all(px(2)),
                    ..default()
                },
                BackgroundColor(PANEL_BG),
                BorderColor::all(PANEL_BORDER),
            ))
            .with_children(|panel| {
                // Header: title, slot counter, action buttons
                panel
                    .spawn(Node {
                        flex_direction: FlexDirection::Row,
                        justify_content: JustifyContent::SpaceBetween,
                        align_items: AlignItems::Center,
                        width: percent(100),
                        ..default()
                    })
                    .with_children(|hdr| {
                        hdr.spawn(Node { flex_direction: FlexDirection::Row, align_items: AlignItems::Baseline, column_gap: px(10), ..default() })
                            .with_children(|left| {
                                left.spawn(text("Satchel", 20.0, TEXT_CREAM));
                                left.spawn((SatchelCountText, text("0 / 36 slots", 13.0, TEXT_MUTED)));
                            });
                        hdr.spawn(Node { flex_direction: FlexDirection::Row, column_gap: px(6), ..default() })
                            .with_children(|btns| {
                                for (kind, label) in [(ActionKind::Restock, "Restock"), (ActionKind::Sort, "Sort")] {
                                    btns.spawn((
                                        ActionButton(kind),
                                        Node {
                                            padding: UiRect::axes(px(10), px(4)),
                                            border: UiRect::all(px(1.5)),
                                            ..default()
                                        },
                                        BackgroundColor(BTN_BG),
                                        BorderColor::all(PANEL_BORDER),
                                    ))
                                    .with_children(|b| {
                                        b.spawn(text(label, 13.5, TEXT_CREAM));
                                    });
                                }
                            });
                    });

                // Backpack grid: 3 rows x 9 cols (slots 9..36)
                panel
                    .spawn(Node { flex_direction: FlexDirection::Column, row_gap: px(4), ..default() })
                    .with_children(|grid| {
                        for row in 0..BACKPACK_ROWS {
                            grid.spawn(Node { flex_direction: FlexDirection::Row, column_gap: px(4), ..default() })
                                .with_children(|r| {
                                    for col in 0..HOTBAR {
                                        spawn_slot(r, HOTBAR + row * HOTBAR + col, &icons, SATCHEL_SLOT, true);
                                    }
                                });
                        }
                    });

                // Divider label for hotbar
                panel.spawn((
                    Node { margin: UiRect::top(px(4)), ..default() },
                    text("Hotbar (1-9)", 12.5, TEXT_MUTED),
                ));

                // Hotbar row (slots 0..9)
                panel
                    .spawn(Node { flex_direction: FlexDirection::Row, column_gap: px(4), ..default() })
                    .with_children(|r| {
                        for col in 0..HOTBAR {
                            spawn_slot(r, col, &icons, SATCHEL_SLOT, true);
                        }
                    });

                // Bottom tooltip / controls bar
                panel
                    .spawn((
                        Node {
                            flex_direction: FlexDirection::Column,
                            row_gap: px(3),
                            padding: UiRect::axes(px(10), px(8)),
                            margin: UiRect::top(px(4)),
                            // fixed size, as wide as the slot grid: if it followed its text the panel
                            // would resize under the cursor as you hover from slot to slot
                            width: px(HOTBAR as f32 * SATCHEL_SLOT + (HOTBAR - 1) as f32 * 4.0),
                            height: px(72),
                            overflow: Overflow::clip(),
                            border: UiRect::all(px(1)),
                            ..default()
                        },
                        BackgroundColor(Color::srgba(0.05, 0.04, 0.035, 0.72)),
                        BorderColor::all(Color::srgba(0.28, 0.24, 0.19, 0.7)),
                    ))
                    .with_children(|tip| {
                        tip.spawn(Node { flex_direction: FlexDirection::Row, justify_content: JustifyContent::SpaceBetween, width: percent(100), ..default() })
                            .with_children(|row| {
                                row.spawn((TooltipTitle, text("", 15.0, TEXT_GOLD)));
                                row.spawn((TooltipMeta, text("", 12.5, TEXT_MUTED)));
                            });
                        tip.spawn((TooltipBody, text("", 12.5, TEXT_MUTED), Node { width: percent(100), ..default() }));
                    });
            });
        });

    // Floating cursor stack icon when dragging/carrying a stack in the satchel
    commands
        .spawn((
            CursorGhost,
            GlobalZIndex(100),
            Visibility::Hidden,
            Node {
                position_type: PositionType::Absolute,
                width: px(ICON + 8.0),
                height: px(ICON + 8.0),
                justify_content: JustifyContent::Center,
                align_items: AlignItems::Center,
                ..default()
            },
        ))
        .with_children(|g| {
            g.spawn((CursorGhostIcon, ImageNode::new(icons.0[0].clone()), Node { width: px(ICON), height: px(ICON), ..default() }));
            g.spawn((
                CursorGhostCount,
                text("", 14.5, Color::WHITE),
                Node { position_type: PositionType::Absolute, right: px(0), bottom: px(-2), ..default() },
            ));
        });

    commands.insert_resource(icons);
}

// ---------------------------------------------------------------------------
// Satchel interaction & dropping
// ---------------------------------------------------------------------------

fn under(node: &ComputedNode, at: &UiGlobalTransform, cursor: Option<Vec2>) -> bool {
    cursor.is_some_and(|c| node.contains_point(*at, c))
}

fn drop_stack_in_world(
    commands: &mut Commands,
    looks: Option<&ItemLooks>,
    voxels: Option<&VoxelWorld>,
    cameras: &Query<&GlobalTransform, With<Camera3d>>,
    world_items: &mut Query<&mut WorldItem>,
    stack: Stack,
) {
    let Some(looks) = looks else { return };
    let Some(cam) = cameras.iter().next() else { return };
    let eye = cam.translation();
    let fwd = cam.forward().as_vec3().with_y(0.0).normalize_or(Vec3::NEG_Z);
    let at_xz = (eye + fwd * 1.4).xz();
    let y = match voxels {
        Some(vw) => vw.floor_at(at_xz, eye.y - 1.5),
        None => terrain::height(at_xz),
    };
    let spot = Vec3::new(at_xz.x, y, at_xz.y);
    for mut w in world_items.iter_mut() {
        if w.stack.item == stack.item && w.rest.translation.distance(spot) < 0.45 && w.stack.item.max_stack() > 1 {
            w.stack.count += stack.count;
            return;
        }
    }
    let yaw = ((terrain::pcg(spot.x.to_bits() ^ spot.z.to_bits()) >> 8) as f32 / 16777216.0) * std::f32::consts::TAU;
    spawn_world_item(commands, looks, stack, spot, yaw);
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn toggle_inventory(
    mut commands: Commands,
    keys: Res<ButtonInput<KeyCode>>,
    editing: Option<Res<Editing>>,
    menu_open: Option<Res<crate::menu::MenuOpen>>,
    mut open: ResMut<InventoryOpen>,
    mut inv: ResMut<Inventory>,
    mut held: ResMut<HeldCursor>,
    mut hovered: ResMut<HoveredSlot>,
    mut cursor: Single<&mut CursorOptions>,
    mut vis: ParamSet<(
        Single<&mut Visibility, With<SatchelBackdrop>>,
        Single<&mut Visibility, With<Crosshair>>,
        Single<&mut Visibility, With<HotbarHud>>,
    )>,
    looks: Option<Res<ItemLooks>>,
    voxels: Option<Res<VoxelWorld>>,
    cameras: Query<&GlobalTransform, With<Camera3d>>,
    mut world_items: Query<&mut WorldItem>,
    shop: Option<Res<crate::hermit::ShopState>>,
) {
    open.consumed_escape = false;
    if shop.is_some_and(|s| s.open || s.consumed_escape) {
        return;
    }
    let in_editor = editing.as_ref().is_some_and(|e| e.0);
    let in_menu = menu_open.as_ref().is_some_and(|m| m.open);
    let want_toggle = keys.any_just_pressed([KeyCode::Tab, KeyCode::KeyI]);
    let esc = keys.just_pressed(KeyCode::Escape);
    let want_close = open.open && (esc || in_editor || in_menu);

    if want_close || (want_toggle && open.open) {
        if esc {
            open.consumed_escape = true;
        }
        open.open = false;
        hovered.0 = None;
        if let Some(st) = held.0.take() {
            let left = inv.add(st.item, st.count);
            if left > 0 {
                drop_stack_in_world(&mut commands, looks.as_deref(), voxels.as_deref(), &cameras, &mut world_items, Stack::new(st.item, left));
            }
        }
        **vis.p0() = Visibility::Hidden;
        if !in_menu {
            **vis.p1() = Visibility::Inherited;
        }
        **vis.p2() = Visibility::Inherited;
        if !in_editor && !in_menu {
            cursor.grab_mode = CursorGrabMode::Locked;
            cursor.visible = false;
        }
    } else if want_toggle && !in_editor && !in_menu {
        open.open = true;
        hovered.0 = None;
        **vis.p0() = Visibility::Inherited;
        **vis.p1() = Visibility::Hidden;
        **vis.p2() = Visibility::Hidden;
        cursor.grab_mode = CursorGrabMode::None;
        cursor.visible = true;
    }
}

#[allow(clippy::too_many_arguments)]
fn satchel_input(
    mut commands: Commands,
    open: Res<InventoryOpen>,
    keys: Res<ButtonInput<KeyCode>>,
    mouse: Res<ButtonInput<MouseButton>>,
    window: Single<&Window, With<PrimaryWindow>>,
    mut inv: ResMut<Inventory>,
    mut held: ResMut<HeldCursor>,
    mut hovered: ResMut<HoveredSlot>,
    slots: Query<(&SlotBox, &ComputedNode, &UiGlobalTransform), With<SatchelSlot>>,
    panel: Single<(&ComputedNode, &UiGlobalTransform), With<SatchelPanel>>,
    mut buttons: Query<(&ActionButton, &ComputedNode, &UiGlobalTransform, &mut BackgroundColor)>,
    looks: Option<Res<ItemLooks>>,
    voxels: Option<Res<VoxelWorld>>,
    cameras: Query<&GlobalTransform, With<Camera3d>>,
    mut world_items: Query<&mut WorldItem>,
) {
    if !open.open {
        return;
    }
    let pos = window.physical_cursor_position();

    // Update hover state across satchel slots
    let mut new_hover = None;
    for (slot, node, at) in &slots {
        if under(node, at, pos) {
            new_hover = Some(slot.0);
            break;
        }
    }
    if hovered.0 != new_hover {
        hovered.0 = new_hover;
    }

    // Header action buttons (Sort / Restock)
    let mut clicked_button = false;
    for (btn, node, at, mut bg) in &mut buttons {
        let over = under(node, at, pos);
        let want = if over { BTN_HOVER_BG } else { BTN_BG };
        if bg.0 != want {
            bg.0 = want;
        }
        if over && mouse.just_pressed(MouseButton::Left) {
            clicked_button = true;
            match btn.0 {
                ActionKind::Sort => inv.sort_backpack(),
                ActionKind::Restock => inv.restock_hotbar(),
            }
        }
    }
    if clicked_button {
        return;
    }

    let shift = keys.any_pressed([KeyCode::ShiftLeft, KeyCode::ShiftRight]);
    let ctrl = keys.any_pressed([KeyCode::ControlLeft, KeyCode::ControlRight, KeyCode::SuperLeft, KeyCode::SuperRight]);

    if let Some(slot) = hovered.0 {
        if mouse.just_pressed(MouseButton::Left) {
            if shift {
                inv.quick_move(slot);
            } else {
                inv.left_click_slot(slot, &mut held.0);
            }
        } else if mouse.just_pressed(MouseButton::Right) {
            inv.right_click_slot(slot, &mut held.0);
        }

        // Number keys 1-9 swap hovered slot directly with that hotbar slot
        for (i, k) in [KeyCode::Digit1, KeyCode::Digit2, KeyCode::Digit3, KeyCode::Digit4, KeyCode::Digit5, KeyCode::Digit6, KeyCode::Digit7, KeyCode::Digit8, KeyCode::Digit9].into_iter().enumerate() {
            if keys.just_pressed(k) {
                inv.swap(slot, i);
            }
        }

        // Q drops 1 item (Ctrl+Q drops whole stack) from hovered slot
        if keys.just_pressed(KeyCode::KeyQ) {
            let n = if ctrl { u32::MAX } else { 1 };
            if let Some(st) = inv.take_from(slot, n) {
                drop_stack_in_world(&mut commands, looks.as_deref(), voxels.as_deref(), &cameras, &mut world_items, st);
            }
        }
    } else if !under(panel.0, panel.1, pos) {
        // Click outside the satchel panel while carrying a stack to drop it into the world
        if mouse.just_pressed(MouseButton::Left)
            && let Some(st) = held.0.take()
        {
            drop_stack_in_world(&mut commands, looks.as_deref(), voxels.as_deref(), &cameras, &mut world_items, st);
        } else if mouse.just_pressed(MouseButton::Right)
            && let Some(mut st) = held.0
        {
            st.count -= 1;
            held.0 = if st.count > 0 { Some(st) } else { None };
            drop_stack_in_world(&mut commands, looks.as_deref(), voxels.as_deref(), &cameras, &mut world_items, Stack::new(st.item, 1));
        }
    }
}

// ---------------------------------------------------------------------------
// Keeping it up to date
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn refresh_slots(
    inv: Res<Inventory>,
    hovered: Res<HoveredSlot>,
    open: Res<InventoryOpen>,
    icons: Res<Icons>,
    mut slot_icons: Query<(&SlotIcon, &mut ImageNode, &mut Visibility)>,
    mut counts: Query<(&SlotCount, &mut Text), Without<SatchelCountText>>,
    mut boxes: Query<(&SlotBox, Option<&SatchelSlot>, &mut BorderColor, &mut BackgroundColor)>,
    mut satchel_count: Single<&mut Text, (With<SatchelCountText>, Without<SlotCount>)>,
) {
    if !inv.is_changed() && !hovered.is_changed() && !open.is_changed() {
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
    for (b, is_satchel, mut border, mut bg) in &mut boxes {
        let is_hovered = open.open && is_satchel.is_some() && hovered.0 == Some(b.0);
        let is_selected = b.0 == inv.selected;
        *border = if is_hovered {
            BorderColor::all(SLOT_HOVER_BORDER)
        } else if is_selected {
            BorderColor::all(SLOT_SELECTED_BORDER)
        } else {
            BorderColor::all(SLOT_BORDER)
        };
        bg.0 = if is_hovered { SLOT_HOVER_BG } else { SLOT_BG };
    }
    satchel_count.0 = format!("{} / {} slots", inv.used_slots(), TOTAL_SLOTS);
}

#[allow(clippy::too_many_arguments)]
fn refresh_cursor_and_tooltip(
    open: Res<InventoryOpen>,
    inv: Res<Inventory>,
    held: Res<HeldCursor>,
    hovered: Res<HoveredSlot>,
    icons: Res<Icons>,
    window: Option<Single<&Window, With<PrimaryWindow>>>,
    mut ghost: Single<(&mut Visibility, &mut Node), With<CursorGhost>>,
    mut ghost_icon: Single<&mut ImageNode, With<CursorGhostIcon>>,
    mut ghost_count: Single<&mut Text, (With<CursorGhostCount>, Without<TooltipTitle>, Without<TooltipMeta>, Without<TooltipBody>)>,
    mut tip_title: Single<&mut Text, (With<TooltipTitle>, Without<TooltipMeta>, Without<TooltipBody>, Without<CursorGhostCount>)>,
    mut tip_meta: Single<&mut Text, (With<TooltipMeta>, Without<TooltipTitle>, Without<TooltipBody>, Without<CursorGhostCount>)>,
    mut tip_body: Single<&mut Text, (With<TooltipBody>, Without<TooltipTitle>, Without<TooltipMeta>, Without<CursorGhostCount>)>,
) {
    if !open.open {
        if *ghost.0 != Visibility::Hidden {
            *ghost.0 = Visibility::Hidden;
        }
        return;
    }

    if let (Some(st), Some(pos)) = (held.0, window.as_deref().and_then(|w| w.cursor_position())) {
        *ghost.0 = Visibility::Inherited;
        ghost.1.left = px(pos.x - (ICON + 8.0) * 0.5);
        ghost.1.top = px(pos.y - (ICON + 8.0) * 0.5);
        ghost_icon.image = icons.0[st.item.index()].clone();
        ghost_count.0 = if st.count > 1 { st.count.to_string() } else { String::new() };
    } else {
        *ghost.0 = Visibility::Hidden;
    }

    let inspect = hovered.0.and_then(|s| inv.slots[s]).or(held.0);
    if let Some(st) = inspect {
        tip_title.0 = st.item.name().to_string();
        tip_meta.0 = match crate::deposit::price(st.item) {
            Some(p) => format!("{}  •  {} / {}  •  {p} coins each", st.item.category_name(), st.count, st.item.max_stack()),
            None => format!("{}  •  {} / {}", st.item.category_name(), st.count, st.item.max_stack()),
        };
        tip_body.0 = st.item.description().to_string();
    } else {
        tip_title.0 = "Satchel Controls".to_string();
        tip_meta.0 = "Tab / I / Esc to close".to_string();
        tip_body.0 = "L-Click move/merge  •  R-Click split/place 1  •  Shift+Click quick-move  •  1-9 swap  •  Q drop".to_string();
    }
}

fn refresh_text(
    time: Res<Time>,
    inv: Res<Inventory>,
    aim: Option<Res<Aim>>,
    mut flash: ResMut<NameFlash>,
    mut hint: Single<&mut Text, (With<HintText>, Without<NameText>)>,
    name: Single<(&mut Text, &mut TextColor, &mut TextShadow), With<NameText>>,
) {
    let held = inv.held().map(|s| s.item);
    if held != flash.last {
        flash.last = held;
        flash.t = 0.0;
    }
    flash.t += time.delta_secs();
    let (mut name_text, mut name_colour, mut shadow) = name.into_inner();
    let a = (1.0 - (flash.t - 1.5) / 0.6).clamp(0.0, 1.0);
    let want_name = held.map(|i| i.name()).unwrap_or("");
    if name_text.0 != want_name {
        name_text.0 = want_name.to_string();
    }
    let want_col = Color::srgba(1.0, 1.0, 1.0, a);
    if name_colour.0 != want_col {
        name_colour.0 = want_col;
        shadow.color = Color::srgba(0.0, 0.0, 0.0, 0.8 * a);
    }
    let want = aim.map(|a| a.hint.clone()).unwrap_or_default();
    if hint.0 != want {
        hint.0 = want;
    }
}

/// Picking a hotbar slot with the number keys or the wheel (when satchel is closed).
fn hotbar_input(
    keys: Res<ButtonInput<KeyCode>>,
    scroll: Res<AccumulatedMouseScroll>,
    open: Res<InventoryOpen>,
    mut inv: ResMut<Inventory>,
    cursor: Single<&CursorOptions>,
) {
    if open.open {
        return;
    }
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
        app.init_resource::<NameFlash>()
            .init_resource::<InventoryOpen>()
            .init_resource::<HeldCursor>()
            .init_resource::<HoveredSlot>()
            .add_systems(Startup, setup_ui)
            .add_systems(Update, (refresh_slots, refresh_text, refresh_cursor_and_tooltip));
        if self.interactive {
            app.add_systems(Update, (toggle_inventory, satchel_input, hotbar_input).chain().before(refresh_slots));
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
