//! The one place the look of everything on screen comes from. Every screen (the
//! hotbar, satchel, menu, Bramble's shop, purse and map editor) is put together
//! from the pieces here, so a change here changes them all.
//!
//! It's all made of the same stuff as the farm: panels are dark planks in a frame
//! of the yard's pale fence timber, buttons are blocks of wood, whatever is on is
//! leaf green, and whatever is picked is sunflower yellow. One pixel of the art is
//! [`PX`] on screen, the same as in the item pictures, and the lettering
//! (`tools/make_font.py`) is drawn on the same grid.
//!
//! To build a screen: [`backdrop`] > [`panel`] > [`section`]s, with [`text`] in one
//! of the four sizes and [`button`]s. A button keeps its own hover and click:
//! read `clicked`, and set `on` or `dim`; never colour one by hand.

use std::marker::PhantomData;

use bevy::{
    asset::{RenderAssetUsages, uuid::Uuid},
    image::ImageSampler,
    input::InputSystems,
    prelude::*,
    render::render_resource::{Extent3d, TextureDimension, TextureFormat},
    window::PrimaryWindow,
};

use crate::terrain::pcg;

/// How big one pixel of the art is on screen.
pub const PX: f32 = 2.0;

// Lettering sizes: these land on whole pixels, others come out ragged.
pub const TINY: f32 = 10.0;
pub const SMALL: f32 = 15.0;
pub const MEDIUM: f32 = 20.0;
pub const LARGE: f32 = 30.0;

// Lettering colours.
pub const CREAM: Color = Color::srgb(1.0, 0.96, 0.87);
pub const MUTED: Color = Color::srgb(0.85, 0.74, 0.58);
pub const FAINT: Color = Color::srgb(0.60, 0.49, 0.38);
pub const GOLD: Color = Color::srgb(1.0, 0.82, 0.30);
/// The dark edge round everything, as in the item pictures.
const INK: Color = Color::srgb(0.165, 0.125, 0.10);

// The art's own colours.
const INK_RGB: [u8; 3] = [42, 32, 26];
const FENCE: [u8; 3] = [212, 200, 174];
const PLANK: [u8; 3] = [92, 60, 37];
const SOIL: [u8; 3] = [60, 39, 26];
const WOOD: [u8; 3] = [150, 100, 58];
const LEAF: [u8; 3] = [82, 146, 44];
const SUNFLOWER: [u8; 3] = [232, 164, 28];
const ASH: [u8; 3] = [88, 70, 55];

const FONT: Handle<Font> = Handle::Uuid(Uuid::from_u128(0x7b1e_4c52_90d3_4f0a_8a57_31c6_de20_0001), PhantomData);

// ---------------------------------------------------------------------------
// Skins: the pictures stretched behind things
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Skin {
    /// planks in a fence-timber frame
    Panel,
    /// a tray let into a panel, or standing on its own over the world
    Tray,
    Slot,
    SlotHover,
    SlotPicked,
    Button(Tone, bool),
}

/// What a button is made of.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Tone {
    #[default]
    Wood,
    /// the one to press
    Gold,
    /// switched on
    Leaf,
    /// can't be had just now
    Ash,
}

impl Skin {
    const ALL: [Skin; 13] = [
        Skin::Panel,
        Skin::Tray,
        Skin::Slot,
        Skin::SlotHover,
        Skin::SlotPicked,
        Skin::Button(Tone::Wood, false),
        Skin::Button(Tone::Wood, true),
        Skin::Button(Tone::Gold, false),
        Skin::Button(Tone::Gold, true),
        Skin::Button(Tone::Leaf, false),
        Skin::Button(Tone::Leaf, true),
        Skin::Button(Tone::Ash, false),
        Skin::Button(Tone::Ash, true),
    ];

    pub fn handle(self) -> Handle<Image> {
        let i = Self::ALL.iter().position(|s| *s == self).unwrap_or(0) as u128;
        Handle::Uuid(Uuid::from_u128(0x7b1e_4c52_90d3_4f0a_8a57_31c6_de20_0100 + i), PhantomData)
    }

    /// How many pixels in from each edge are kept whole; the rest repeats.
    fn edge(self) -> f32 {
        match self {
            Skin::Panel => 12.0,
            Skin::Slot | Skin::SlotHover | Skin::SlotPicked => 5.0,
            Skin::Tray | Skin::Button(..) => 4.0,
        }
    }

    fn paint(self) -> Canvas {
        match self {
            Skin::Panel => paint_panel(),
            Skin::Tray => paint_tray(),
            Skin::Slot => paint_slot(WOOD, SOIL),
            Skin::SlotHover => paint_slot(FENCE, shade(SOIL, 1.45)),
            Skin::SlotPicked => paint_slot([255, 206, 56], shade(SOIL, 1.25)),
            Skin::Button(tone, hover) => {
                let c = match tone {
                    Tone::Wood => WOOD,
                    Tone::Gold => SUNFLOWER,
                    Tone::Leaf => LEAF,
                    Tone::Ash => ASH,
                };
                paint_button(if hover && tone != Tone::Ash { shade(c, 1.18) } else { c })
            }
        }
    }
}

struct Canvas {
    size: usize,
    data: Vec<u8>,
}

impl Canvas {
    fn new(size: usize) -> Self {
        Self { size, data: vec![0; size * size * 4] }
    }

    fn set(&mut self, x: usize, y: usize, [r, g, b]: [u8; 3]) {
        self.data[(y * self.size + x) * 4..][..4].copy_from_slice(&[r, g, b, 255]);
    }

    fn fill(&mut self, (x0, y0): (usize, usize), (x1, y1): (usize, usize), c: [u8; 3]) {
        for y in y0..y1 {
            for x in x0..x1 {
                self.set(x, y, c);
            }
        }
    }

    /// A block with an inked edge, lit from above.
    fn block(&mut self, (x0, y0): (usize, usize), (x1, y1): (usize, usize), c: [u8; 3]) {
        self.fill((x0, y0), (x1, y1), INK_RGB);
        self.fill((x0 + 1, y0 + 1), (x1 - 1, y1 - 1), c);
        self.fill((x0 + 1, y0 + 1), (x1 - 1, y0 + 2), shade(c, 1.12));
        self.fill((x0 + 1, y1 - 2), (x1 - 1, y1 - 1), shade(c, 0.74));
    }

    fn image(self) -> Image {
        let n = self.size as u32;
        let mut image = Image::new(Extent3d { width: n, height: n, depth_or_array_layers: 1 }, TextureDimension::D2, self.data, TextureFormat::Rgba8UnormSrgb, RenderAssetUsages::default());
        image.sampler = ImageSampler::nearest();
        image
    }
}

fn shade(c: [u8; 3], k: f32) -> [u8; 3] {
    c.map(|v| (v as f32 * k).round().clamp(0.0, 255.0) as u8)
}

/// A steady bit of chance, 0..1.
fn chance(a: usize, b: usize) -> f32 {
    (pcg(pcg(a as u32 + 17) ^ (b as u32).wrapping_mul(0x9e37_79b9)) >> 8) as f32 / 16_777_216.0
}

fn paint_panel() -> Canvas {
    const N: usize = 94;
    let mut c = Canvas::new(N);
    // the planks, ten pixels to a board, each its own shade, with a little grain
    for y in 3..N - 3 {
        let (board, row) = ((y - 2) / 10, (y - 2) % 10);
        let tone = shade(PLANK, 0.93 + 0.14 * chance(board, 1));
        for x in 3..N - 3 {
            let grain = chance(x / 5 + board * 31, y) < 0.10;
            c.set(x, y, if row == 9 { shade(PLANK, 0.72) } else if grain { shade(tone, 0.92) } else { tone });
        }
    }
    // the rails: fence timber in odd lengths, some standing a pixel proud
    for side in 0..4 {
        let mut at = 8;
        let mut k = 0;
        while at < N - 8 {
            let left = N - 8 - at;
            let len = if left <= 24 { left } else { 13 + (chance(side, k) * 9.0) as usize };
            let tone = shade(FENCE, 0.84 + 0.18 * chance(side + 9, k));
            let out = if chance(side + 5, k) < 0.4 { 0 } else { 1 };
            let (a, b) = (at - 1, at + len);
            match side {
                0 => c.block((a, out), (b, 7), tone),
                1 => c.block((a, N - 7), (b, N - out), tone),
                2 => c.block((out, a), (7, b), tone),
                _ => c.block((N - 7, a), (N - out, b), tone),
            }
            at += len;
            k += 1;
        }
    }
    // a post at each corner
    for (i, (x, y)) in [(0, 0), (N - 9, 0), (0, N - 9), (N - 9, N - 9)].into_iter().enumerate() {
        c.block((x, y), (x + 9, y + 9), shade(FENCE, 0.98 + 0.08 * chance(i, 77)));
    }
    c
}

fn paint_tray() -> Canvas {
    const N: usize = 14;
    let mut c = Canvas::new(N);
    c.fill((0, 0), (N, N), INK_RGB);
    c.fill((1, 1), (N - 1, N - 1), SOIL);
    c.fill((1, 1), (N - 1, 2), shade(SOIL, 0.74));
    c.fill((1, N - 2), (N - 1, N - 1), shade(SOIL, 1.35));
    c
}

fn paint_slot(rim: [u8; 3], floor: [u8; 3]) -> Canvas {
    const N: usize = 20;
    let mut c = Canvas::new(N);
    c.block((0, 0), (N, N), rim);
    c.fill((3, 3), (N - 3, N - 3), floor);
    c.fill((3, 3), (N - 3, 4), shade(floor, 0.62));
    c.fill((3, 3), (4, N - 3), shade(floor, 0.78));
    c
}

fn paint_button(tone: [u8; 3]) -> Canvas {
    const N: usize = 14;
    let mut c = Canvas::new(N);
    c.block((0, 0), (N, N), tone);
    // thick at the foot, so it stands up off the board
    c.fill((1, N - 3), (N - 1, N - 1), shade(tone, 0.68));
    c
}

/// A skin behind a node.
pub fn skin(s: Skin) -> ImageNode {
    let tile = SliceScaleMode::Tile { stretch_value: PX };
    ImageNode {
        image: s.handle(),
        image_mode: NodeImageMode::Sliced(TextureSlicer { border: BorderRect::all(s.edge()), center_scale_mode: tile, sides_scale_mode: tile, max_corner_scale: PX }),
        // right out to the node's edge, under its padding
        visual_box: VisualBox::BorderBox,
        ..default()
    }
}

// ---------------------------------------------------------------------------
// Pieces
// ---------------------------------------------------------------------------

pub fn text(s: &str, size: f32, colour: Color) -> impl Bundle {
    (
        Text::new(s),
        TextFont { font: FontSource::Handle(FONT), font_size: FontSize::Px(size), ..default() },
        TextColor(colour),
        TextShadow { offset: Vec2::splat((size / 10.0).min(PX)), color: INK },
    )
}

/// Things side by side.
pub fn row(gap: f32) -> Node {
    Node { flex_direction: FlexDirection::Row, align_items: AlignItems::Center, column_gap: px(gap), ..default() }
}

/// Things pushed out to either end of a full-width row.
pub fn spread(gap: f32) -> Node {
    Node { width: percent(100), justify_content: JustifyContent::SpaceBetween, ..row(gap) }
}

/// Things one under another.
pub fn column(gap: f32) -> Node {
    Node { flex_direction: FlexDirection::Column, row_gap: px(gap), ..default() }
}

/// Dims the world behind a screen and centres what's on it. Starts hidden.
pub fn backdrop(z: i32) -> impl Bundle {
    (
        GlobalZIndex(z),
        Visibility::Hidden,
        Node {
            position_type: PositionType::Absolute,
            width: percent(100),
            height: percent(100),
            justify_content: JustifyContent::Center,
            align_items: AlignItems::Center,
            ..default()
        },
        BackgroundColor(Color::srgba(0.07, 0.05, 0.035, 0.5)),
    )
}

pub fn panel(node: Node) -> impl Bundle {
    (Node { padding: UiRect::all(px(24)), ..node }, skin(Skin::Panel))
}

pub fn tray(node: Node) -> impl Bundle {
    (node, skin(Skin::Tray))
}

/// A tray with a heading.
pub fn section(p: &mut ChildSpawnerCommands, heading: &str, body: impl FnOnce(&mut ChildSpawnerCommands)) {
    p.spawn(tray(Node { width: percent(100), padding: UiRect::axes(px(12), px(10)), ..column(6.0) })).with_children(|s| {
        s.spawn(text(heading, SMALL, GOLD));
        body(s);
    });
}

/// How many coins there are, on a tray. `tag` marks the number.
pub fn purse(p: &mut ChildSpawnerCommands, coin: Handle<Image>, tag: impl Component) {
    p.spawn(tray(Node { padding: UiRect::axes(px(10), px(6)), ..row(8.0) })).with_children(|c| {
        c.spawn(picture(coin, 16.0 * PX * 0.75));
        c.spawn((tag, text("0", MEDIUM, CREAM)));
    });
}

pub fn picture(image: Handle<Image>, size: f32) -> impl Bundle {
    (ImageNode::new(image), Node { width: px(size), height: px(size), flex_shrink: 0.0, ..default() })
}

/// How big the crosshair is on screen.
pub const CROSSHAIR: f32 = 9.0 * PX;

/// A little cream plus with an inked edge.
pub fn crosshair_image() -> Image {
    let mut c = Canvas::new(9);
    c.fill((3, 0), (6, 9), INK_RGB);
    c.fill((0, 3), (9, 6), INK_RGB);
    c.fill((4, 1), (5, 8), [255, 245, 222]);
    c.fill((1, 4), (8, 5), [255, 245, 222]);
    c.image()
}

/// A square to keep a thing in.
pub fn slot(size: f32) -> impl Bundle {
    (Node { width: px(size), height: px(size), justify_content: JustifyContent::Center, align_items: AlignItems::Center, ..default() }, skin(Skin::Slot))
}

// ---------------------------------------------------------------------------
// Buttons
// ---------------------------------------------------------------------------

#[derive(Component, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UiButton {
    pub tone: Tone,
    /// switched on, or picked
    pub on: bool,
    /// looks unavailable; still takes clicks, so a screen can say why
    pub dim: bool,
    /// the pointer is over it
    pub hovered: bool,
    /// it was pressed this frame
    pub clicked: bool,
}

impl UiButton {
    fn skin(&self) -> Skin {
        let tone = if self.dim {
            Tone::Ash
        } else if self.on {
            Tone::Leaf
        } else {
            self.tone
        };
        Skin::Button(tone, self.hovered)
    }
}

/// A block of wood to press, at least `min_width` across. Put its label inside.
pub fn button(tone: Tone, min_width: f32) -> impl Bundle {
    (
        UiButton { tone, ..default() },
        Node {
            min_width: px(min_width),
            height: px(30),
            // the foot of the block is thicker than the top
            padding: UiRect { left: px(10), right: px(10), top: px(2), bottom: px(6) },
            justify_content: JustifyContent::Center,
            align_items: AlignItems::Center,
            flex_shrink: 0.0,
            ..default()
        },
        skin(Skin::Button(tone, false)),
    )
}

/// Is the pointer (in physical pixels) over this?
pub fn under(node: &ComputedNode, at: &UiGlobalTransform, cursor: Option<Vec2>) -> bool {
    cursor.is_some_and(|c| node.contains_point(*at, c))
}

fn press_buttons(mouse: Res<ButtonInput<MouseButton>>, window: Option<Single<&Window, With<PrimaryWindow>>>, mut buttons: Query<(&mut UiButton, &ComputedNode, &UiGlobalTransform, &InheritedVisibility)>) {
    let cursor = window.and_then(|w| w.physical_cursor_position());
    for (mut b, node, at, shown) in &mut buttons {
        let hovered = shown.get() && under(node, at, cursor);
        let clicked = hovered && mouse.just_pressed(MouseButton::Left);
        b.set_if_neq(UiButton { hovered, clicked, ..*b });
    }
}

fn paint_buttons(mut buttons: Query<(&UiButton, &mut ImageNode), Changed<UiButton>>) {
    for (b, mut image) in &mut buttons {
        let want = b.skin().handle();
        if image.image != want {
            image.image = want;
        }
    }
}

pub struct UiPlugin;

impl Plugin for UiPlugin {
    fn build(&self, app: &mut App) {
        let world = app.world_mut();
        let font = Font::from_bytes(include_bytes!("../assets/ui/farm_pixel.ttf").to_vec());
        world.resource_mut::<Assets<Font>>().insert(&FONT, font).expect("the font has a fixed id");
        let mut images = world.resource_mut::<Assets<Image>>();
        for s in Skin::ALL {
            images.insert(&s.handle(), s.paint().image()).expect("skins have fixed ids");
        }
        app.add_systems(PreUpdate, press_buttons.after(InputSystems)).add_systems(PostUpdate, paint_buttons);
    }
}

#[cfg(test)]
mod tests {
    use bevy::math::Affine2;

    use super::*;

    #[test]
    fn every_skin_has_a_picture_of_its_own_with_a_middle_to_repeat() {
        for (i, s) in Skin::ALL.into_iter().enumerate() {
            assert!(s.paint().size as f32 > 2.0 * s.edge(), "{s:?}");
            assert!(Skin::ALL[..i].iter().all(|o| o.handle() != s.handle()), "{s:?}");
        }
    }

    #[test]
    fn only_the_button_under_the_pointer_is_pressed_and_only_when_shown() {
        let mut world = World::new();
        let mut window = Window::default();
        window.set_physical_cursor_position(Some(bevy::math::DVec2::new(50.0, 50.0)));
        world.spawn((window, PrimaryWindow));
        let mut mouse = ButtonInput::<MouseButton>::default();
        mouse.press(MouseButton::Left);
        world.insert_resource(mouse);
        let mut put = |x: f32, shown| {
            let node = ComputedNode { size: Vec2::new(40.0, 30.0), ..default() };
            let at = UiGlobalTransform::from(Affine2::from_translation(Vec2::new(x, 50.0)));
            let e = world.spawn((button(Tone::Wood, 0.0), if shown { InheritedVisibility::VISIBLE } else { InheritedVisibility::HIDDEN })).id();
            world.entity_mut(e).insert((node, at));
            e
        };
        let (here, elsewhere, hidden) = (put(50.0, true), put(150.0, true), put(50.0, false));
        world.run_system_cached(press_buttons).unwrap();
        let clicked = |w: &World, e| w.get::<UiButton>(e).unwrap().clicked;
        assert!(clicked(&world, here));
        assert!(!clicked(&world, elsewhere) && !clicked(&world, hidden));
        // held down is not pressed again
        world.resource_mut::<ButtonInput<MouseButton>>().clear();
        world.run_system_cached(press_buttons).unwrap();
        assert!(!clicked(&world, here) && world.get::<UiButton>(here).unwrap().hovered);
    }

    #[test]
    fn a_button_shows_what_it_is() {
        let b = UiButton { tone: Tone::Gold, ..default() };
        assert_eq!(b.skin(), Skin::Button(Tone::Gold, false));
        assert_eq!(UiButton { on: true, hovered: true, ..b }.skin(), Skin::Button(Tone::Leaf, true));
        assert_eq!(UiButton { on: true, dim: true, ..b }.skin(), Skin::Button(Tone::Ash, false));
    }
}
