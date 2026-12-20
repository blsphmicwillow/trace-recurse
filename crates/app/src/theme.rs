//! Visual identity: a monochrome widget look. Mid-grey backdrop, plain black rounded cards,
//! white text, spaced uppercase mono labels, dot-matrix numerals, round black/white buttons
//! and a single red accent. No gradients, glows or borders.

use crate::AppState;
use bevy::asset::uuid_handle;
use bevy::picking::Pickable;
use bevy::picking::hover::Hovered;
use bevy::prelude::*;
use bevy::text::FontWeight;
use bevy::ui_widgets::Button;
use game_core::analysis::MoveClass;

pub const BG: Color = Color::srgb(0.55, 0.55, 0.56);
pub const CARD: Color = Color::srgb(0.055, 0.055, 0.055);
pub const CARD_LIGHT: Color = Color::srgb(0.91, 0.91, 0.91);
pub const INSET: Color = Color::srgb(0.10, 0.10, 0.10);
pub const LINE: Color = Color::srgb(0.17, 0.17, 0.17);
pub const TEXT: Color = Color::srgb(0.96, 0.96, 0.96);
pub const INK: Color = Color::srgb(0.06, 0.06, 0.06);
pub const MUTED: Color = Color::srgb(0.58, 0.58, 0.58);
pub const FAINT: Color = Color::srgb(0.36, 0.36, 0.36);
pub const RED: Color = Color::srgb(0.90, 0.19, 0.18);
pub const HUMAN: Color = TEXT;
pub const AI: Color = RED;
pub const HOLE: Color = Color::srgb(0.13, 0.13, 0.13);
pub const BUTTON: Color = CARD;
pub const BUTTON_HOVER: Color = Color::srgb(0.16, 0.16, 0.16);

/// Classes stay readable by name; colour only separates good / neutral / bad.
pub fn class_color(c: MoveClass) -> Color {
    match c {
        MoveClass::Brilliant | MoveClass::Great | MoveClass::Best => TEXT,
        MoveClass::Excellent | MoveClass::Good => Color::srgb(0.70, 0.70, 0.70),
        MoveClass::Inaccuracy => Color::srgb(0.48, 0.48, 0.48),
        MoveClass::Mistake | MoveClass::Blunder => RED,
    }
}

// ---------------------------------------------------------------- fonts & icons

// Fixed handles: screens may spawn text before the fonts are inserted, and the text
// updates once the asset lands.
const ICON_FONT: Handle<Font> = uuid_handle!("6a1f4c1e-2b9d-4e5f-9a7c-0d3e8b2f1a11");
const MONO_FONT: Handle<Font> = uuid_handle!("8c2e7d4a-5f1b-4c3e-8d9a-1b4f6e2c3d22");
const CHESS_FONT: Handle<Font> = uuid_handle!("2d9b6f3e-7a4c-4b1d-9e8f-3c5a7b9d1e33");

/// Material Design icon codepoints present in `assets/fonts/icons.ttf`.
#[allow(dead_code)]
pub mod icons {
    pub const HOME: char = '\u{F06A1}';
    pub const GRID: char = '\u{F11D9}';
    pub const CHESS: char = '\u{F0858}';
    pub const BILLIARDS: char = '\u{F0B61}';
    pub const PUCK: char = '\u{F0879}';
    pub const REVERSI: char = '\u{F1395}';
    pub const CARDS: char = '\u{F0638}';
    pub const SHIP: char = '\u{F0833}';
    pub const GO: char = '\u{F0E95}';
    pub const POKER: char = '\u{F0830}';
    pub const GOMOKU: char = '\u{F15FC}';
    pub const CHECKERS: char = '\u{F0139}';
    pub const DARTS: char = '\u{F08C9}';
    pub const CURLING: char = '\u{F0863}';
    pub const RPS: char = '\u{F0A6B}';
    pub const CIPHER: char = '\u{F0306}';
    pub const EQUILIBRIUM: char = '\u{F05D1}';
    pub const PREV: char = '\u{F0141}';
    pub const NEXT: char = '\u{F0142}';
    pub const FIRST: char = '\u{F0600}';
    pub const LAST: char = '\u{F0601}';
    pub const PLAY: char = '\u{F040A}';
    pub const EYE_OFF: char = '\u{F06D1}';
    pub const REFRESH: char = '\u{F0450}';
    pub const EXIT: char = '\u{F0206}';
    pub const BRAIN: char = '\u{F09D1}';
    pub const CHAT: char = '\u{F0EDE}';
    pub const SWAP: char = '\u{F04E1}';
    pub const TIMER: char = '\u{F051B}';
    pub const DOTS: char = '\u{F15FC}';
    pub const TARGET: char = '\u{F04FE}';
    pub const TUNE: char = '\u{F1542}';
}

/// Sans (Adwaita) becomes the default font; icons and mono get fixed handles.
pub fn load_fonts(mut fonts: ResMut<Assets<Font>>) {
    let sans =
        Font::from_bytes(include_bytes!("../../../assets/fonts/AdwaitaSans-Regular.ttf").to_vec());
    fonts
        .insert(AssetId::default(), sans)
        .expect("default font slot");
    let icons = Font::from_bytes(include_bytes!("../../../assets/fonts/icons.ttf").to_vec());
    fonts.insert(&ICON_FONT, icons).expect("icon font slot");
    let chess = Font::from_bytes(include_bytes!("../../../assets/fonts/NotoSansSymbols2-Regular.ttf").to_vec());
    fonts.insert(&CHESS_FONT, chess).expect("chess font slot");
    fonts
        .insert(
            &MONO_FONT,
            Font::from_bytes(bevy::text::DEFAULT_FONT_DATA.to_vec()),
        )
        .expect("mono font slot");
}

pub fn text(s: impl Into<String>, size: f32, color: Color) -> impl Bundle {
    (
        Text::new(s),
        TextFont::from_font_size(size),
        TextColor(color),
        Pickable::IGNORE,
    )
}

pub fn strong(s: impl Into<String>, size: f32, color: Color) -> impl Bundle {
    (
        Text::new(s),
        TextFont {
            weight: FontWeight::SEMIBOLD,
            ..TextFont::from_font_size(size)
        },
        TextColor(color),
        Pickable::IGNORE,
    )
}

/// Uppercase monospace label, the widget-caption look.
pub fn mono(s: impl Into<String>, size: f32, color: Color) -> impl Bundle {
    (
        Text::new(s.into().to_uppercase()),
        TextFont {
            font: MONO_FONT.into(),
            ..TextFont::from_font_size(size)
        },
        TextColor(color),
        Pickable::IGNORE,
    )
}

/// Monospace text with its case kept (move notation such as "Nxe5" is case-sensitive).
pub fn mono_cased(s: impl Into<String>, size: f32, color: Color) -> impl Bundle {
    (Text::new(s), TextFont { font: MONO_FONT.into(), ..TextFont::from_font_size(size) }, TextColor(color), Pickable::IGNORE)
}

/// "GOOD MORNING" → "G O O D   M O R N I N G" (Bevy text has no letter-spacing).
pub fn spaced(s: &str) -> String {
    s.to_uppercase()
        .chars()
        .map(|c| {
            if c == ' ' {
                "  ".to_string()
            } else {
                format!("{c} ")
            }
        })
        .collect::<String>()
        .trim_end()
        .into()
}

pub fn icon(c: char, size: f32, color: Color) -> impl Bundle {
    (
        Text::new(c.to_string()),
        TextFont {
            font: ICON_FONT.into(),
            ..TextFont::from_font_size(size)
        },
        TextColor(color),
        Pickable::IGNORE,
    )
}

/// Any string in Noto Sans Symbols 2 (card suits).
pub fn chess_glyph_str(s: String, size: f32, color: Color) -> impl Bundle {
    (Text::new(s), TextFont { font: CHESS_FONT.into(), ..TextFont::from_font_size(size) }, TextColor(color), Pickable::IGNORE)
}

/// Chess piece glyph (Noto Sans Symbols 2).
pub fn chess_glyph(c: char, size: f32, color: Color) -> impl Bundle {
    (
        Text::new(c.to_string()),
        TextFont { font: CHESS_FONT.into(), ..TextFont::from_font_size(size) },
        TextColor(color),
        Pickable::IGNORE,
    )
}

// ---------------------------------------------------------------- dot matrix

/// 5×7 dot glyphs for the characters hero numbers need.
fn glyph(c: char) -> [u8; 7] {
    match c {
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F],
        '3' => [0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        '%' => [0x18, 0x19, 0x02, 0x04, 0x08, 0x13, 0x03],
        '+' => [0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00],
        '-' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C],
        ':' => [0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x0C, 0x00],
        '~' => [0x00, 0x00, 0x08, 0x15, 0x02, 0x00, 0x00],
        'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        _ => [0; 7],
    }
}

/// Spawn `s` as round dots (unknown characters become blanks).
pub fn spawn_dots(commands: &mut Commands, parent: Entity, s: &str, dot: f32, color: Color) {
    let line = commands
        .spawn((
            Node {
                column_gap: px(dot * 1.6),
                ..default()
            },
            ChildOf(parent),
        ))
        .id();
    for c in s.chars() {
        let g = commands
            .spawn((
                Node {
                    display: Display::Grid,
                    grid_template_columns: RepeatedGridTrack::px(5, dot),
                    row_gap: px(dot * 0.35),
                    column_gap: px(dot * 0.35),
                    ..default()
                },
                ChildOf(line),
            ))
            .id();
        for row in glyph(c) {
            for bit in (0..5).rev() {
                let on = row >> bit & 1 == 1;
                commands.spawn((
                    Node {
                        width: px(dot),
                        height: px(dot),
                        border_radius: BorderRadius::MAX,
                        ..default()
                    },
                    BackgroundColor(if on { color } else { Color::NONE }),
                    ChildOf(g),
                ));
            }
        }
    }
}

// ---------------------------------------------------------------- actions

/// What a button does when activated. Each screen handles its own variants.
#[derive(Component, Clone, Copy, Debug, PartialEq)]
pub enum UiAction {
    Goto(AppState),
    Quit,
    NewGame,
    CycleDifficulty,
    CyclePause,
    ToggleSpoiler,
    ToggleStarter,
    ToggleTaunts,
    ToggleDotDigits,
    ToggleSlowMo,
    ToggleAiView,
    ToggleTrails,
    SkipReplay,
    CycleSpin,
    ToggleVsync,
    CycleFpsCap,
    ToggleFullscreen,
    ToggleReducedMotion,
    CycleAnimSpeed,
    ToggleOverlay,
    PlayNow,
    DropColumn(u8),
    /// Chess board square clicked.
    Square(u8),
    /// Cell of a generic grid board (Reversi, Gomoku, Go, Checkers), row-major index.
    Cell(u16),
    /// Go: pass the turn.
    Pass,
    /// Go: cycle the board size (starts a new game).
    CycleGoSize,
    /// Simultaneous games: pick option `1` in input group `0`.
    DuelPick(u8, u8),
    /// Simultaneous games: change slot `0` by `1` (energy allocation).
    DuelAdjust(u8, i8),
    /// Simultaneous games: lock in the drafted choice.
    DuelSubmit,
    /// Rock Paper Scissors: cycle the match length.
    CycleRounds,
    /// Blackjack: take an action (index into `blackjack::Action::ALL`).
    Blackjack(u8),
    /// Blackjack: deal the next hand.
    Deal,
    /// Blackjack: cycle the bet.
    CycleBet,
    /// Blackjack: toggle the AI competitor seat.
    ToggleVersus,
    /// Chess promotion choice (index into `chess::Kind`: 1 knight .. 4 queen).
    Promote(u8),
    Inspect(usize),
    Live,
    HistoryNav(crate::history_ui::Nav),
}

/// Marks a label that screens rewrite.
#[derive(Component)]
pub struct ButtonLabel;

/// Rounded black pill with a mono caption.
pub fn button(action: UiAction, label: impl Into<String>) -> impl Bundle {
    (
        Button,
        Hovered::default(),
        action,
        Node {
            padding: UiRect::axes(px(14), px(8)),
            border_radius: BorderRadius::MAX,
            justify_content: JustifyContent::Center,
            align_items: AlignItems::Center,
            ..default()
        },
        BackgroundColor(BUTTON),
        children![(mono(label, 12.0, TEXT), ButtonLabel)],
    )
}

/// Small round black button with an icon.
pub fn icon_button(action: UiAction, glyph: char) -> impl Bundle {
    (
        Button,
        Hovered::default(),
        action,
        Node {
            width: px(34),
            height: px(34),
            border_radius: BorderRadius::MAX,
            justify_content: JustifyContent::Center,
            align_items: AlignItems::Center,
            ..default()
        },
        BackgroundColor(BUTTON),
        children![icon(glyph, 17.0, TEXT)],
    )
}

/// Big round toggle: white when on, black when off, caption underneath.
#[derive(Component)]
pub struct Toggle;

pub fn toggle(action: UiAction, glyph: char) -> impl Bundle {
    (
        Node {
            flex_direction: FlexDirection::Column,
            align_items: AlignItems::Center,
            row_gap: px(6),
            width: px(76),
            ..default()
        },
        children![
            (
                Button,
                Hovered::default(),
                action,
                Toggle,
                Node {
                    width: px(56),
                    height: px(56),
                    border_radius: BorderRadius::MAX,
                    justify_content: JustifyContent::Center,
                    align_items: AlignItems::Center,
                    ..default()
                },
                BackgroundColor(CARD),
                children![icon(glyph, 22.0, TEXT)],
            ),
            (mono("", 10.0, INK), ButtonLabel, ToggleCaption(action)),
        ],
    )
}

/// Caption under a toggle; screens rewrite it with the current setting.
#[derive(Component)]
pub struct ToggleCaption(pub UiAction);

/// Paint a toggle on (white disc, black icon) or off (black disc, white icon).
pub fn paint_toggle(bg: &mut BackgroundColor, icon_color: &mut TextColor, on: bool) {
    bg.0 = if on { CARD_LIGHT } else { CARD };
    icon_color.0 = if on { INK } else { TEXT };
}

/// Plain black rounded card.
pub fn card() -> impl Bundle {
    (
        Node {
            flex_direction: FlexDirection::Column,
            padding: UiRect::all(px(20)),
            row_gap: px(12),
            border_radius: BorderRadius::all(px(26)),
            ..default()
        },
        BackgroundColor(CARD),
    )
}

/// Card caption on the left, a slot (rewritten by the screen) on the right.
pub fn card_header(title: &str, slot_marker: impl Component) -> impl Bundle {
    (
        Node {
            justify_content: JustifyContent::SpaceBetween,
            align_items: AlignItems::Center,
            ..default()
        },
        children![
            mono(title.to_string(), 13.0, MUTED),
            (
                Node {
                    align_items: AlignItems::Center,
                    column_gap: px(6),
                    ..default()
                },
                slot_marker
            )
        ],
    )
}

/// Small text tag (e.g. a move class), filled black or light.
pub fn tag(label: impl Into<String>, color: Color) -> impl Bundle {
    (
        Node {
            padding: UiRect::axes(px(9), px(3)),
            border_radius: BorderRadius::MAX,
            ..default()
        },
        BackgroundColor(INSET),
        children![mono(label, 11.0, color)],
    )
}

/// Red status dot.
pub fn red_dot() -> impl Bundle {
    (
        Node {
            width: px(8),
            height: px(8),
            border_radius: BorderRadius::MAX,
            ..default()
        },
        BackgroundColor(RED),
    )
}

/// Dotted rule, as in the reference cards.
pub fn dotted() -> impl Bundle {
    mono(". ".repeat(30), 11.0, FAINT)
}

// ---------------------------------------------------------------- dock

/// Navigation entries in the bottom dock. Only implemented screens appear.
pub const NAV: &[(AppState, char, &str)] = &[
    (AppState::Menu, icons::HOME, "Home"),
    (AppState::ConnectFour, icons::GRID, "Connect Four"),
    (AppState::Chess, icons::CHESS, "Chess"),
    (AppState::AirHockey, icons::PUCK, "Air hockey"),
    (AppState::Billiards, icons::BILLIARDS, "Billiards"),
    (AppState::Reversi, icons::REVERSI, "Reversi"),
    (AppState::Gomoku, icons::GOMOKU, "Gomoku"),
    (AppState::Checkers, icons::CHECKERS, "Checkers"),
    (AppState::Go, icons::GO, "Go"),
    (AppState::Rps, icons::RPS, "Rock Paper Scissors"),
    (AppState::Cipher, icons::CIPHER, "Cipher"),
    (AppState::Equilibrium, icons::EQUILIBRIUM, "Equilibrium"),
    (AppState::Blackjack, icons::CARDS, "Blackjack"),
];

/// Bottom dock of round buttons: white = current screen.
pub fn spawn_dock(commands: &mut Commands, parent: Entity, active: AppState) {
    let dock = commands
        .spawn((
            Node {
                align_self: AlignSelf::Center,
                padding: UiRect::axes(px(18), px(12)),
                column_gap: px(18),
                border_radius: BorderRadius::MAX,
                flex_shrink: 0.0,
                ..default()
            },
            BackgroundColor(Color::srgba(1.0, 1.0, 1.0, 0.16)),
            ChildOf(parent),
        ))
        .id();
    let round = || Node {
        width: px(56),
        height: px(56),
        border_radius: BorderRadius::MAX,
        justify_content: JustifyContent::Center,
        align_items: AlignItems::Center,
        ..default()
    };
    for &(state, glyph, _) in NAV {
        let on = state == active;
        commands.spawn((
            Button,
            Hovered::default(),
            UiAction::Goto(state),
            round(),
            BackgroundColor(if on { CARD_LIGHT } else { CARD }),
            ChildOf(dock),
            children![icon(glyph, 24.0, if on { INK } else { TEXT })],
        ));
    }
    commands.spawn((
        Button,
        Hovered::default(),
        UiAction::Quit,
        round(),
        BackgroundColor(CARD),
        ChildOf(dock),
        children![icon(icons::EXIT, 22.0, TEXT)],
    ));
}

/// Hover feedback for black pills and icon buttons: a short colour transition.
#[allow(clippy::type_complexity)]
pub fn button_hover(
    mut commands: Commands,
    motion: Res<crate::anim::Motion>,
    mut q: Query<(Entity, &Hovered, &UiAction, &BackgroundColor, Option<&mut crate::anim::AnimatedBg>), (Changed<Hovered>, Without<Toggle>)>,
) {
    use crate::anim::{AnimatedBg, Ease, Tween, durations};
    for (e, h, action, bg, anim) in &mut q {
        if !matches!(action, UiAction::NewGame | UiAction::PlayNow | UiAction::Live | UiAction::HistoryNav(_) | UiAction::SkipReplay) {
            continue;
        }
        let to = if h.get() { BUTTON_HOVER } else { BUTTON };
        let d = motion.dur(durations::HOVER);
        match anim {
            Some(mut a) => a.0.retarget(to, d, Ease::CubicOut),
            None => {
                let mut tw = Tween::settled(bg.0);
                tw.retarget(to, d, Ease::CubicOut);
                commands.entity(e).insert(AnimatedBg(tw));
            }
        }
    }
}

// ---------------------------------------------------------------- scrolling

/// A region that scrolls with the mouse wheel instead of pushing the layout off-screen.
#[derive(Component)]
pub struct ScrollArea;

pub fn scroll_area() -> impl Bundle {
    (
        ScrollArea,
        Hovered::default(),
        ScrollPosition::default(),
        Node {
            flex_direction: FlexDirection::Column,
            flex_grow: 1.0,
            flex_basis: px(0),
            min_height: px(0),
            row_gap: px(8),
            overflow: Overflow::scroll_y(),
            ..default()
        },
    )
}

pub fn wheel_scroll(
    mut wheel: MessageReader<bevy::input::mouse::MouseWheel>,
    mut areas: Query<(&Hovered, &mut ScrollPosition), With<ScrollArea>>,
) {
    use bevy::input::mouse::MouseScrollUnit;
    let dy: f32 = wheel
        .read()
        .map(|w| {
            if w.unit == MouseScrollUnit::Line {
                w.y * 40.0
            } else {
                w.y
            }
        })
        .sum();
    if dy == 0.0 {
        return;
    }
    for (h, mut pos) in &mut areas {
        if h.get() {
            pos.y = (pos.y - dy).max(0.0);
        }
    }
}
