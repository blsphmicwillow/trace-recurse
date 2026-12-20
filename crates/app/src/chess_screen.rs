//! Chess on the shared turn-based screen: board widget with click-to-move, legal-target
//! dots, promotion picker, last-move/check highlights and the AI's top candidates.

use crate::AppState;
use crate::theme::*;
use crate::turn_screen::*;
use baseline_ai::Limits;
use bevy::picking::Pickable;
use bevy::picking::hover::Hovered;
use bevy::prelude::*;
use bevy::ui_widgets::{Activate, Button};
use chess::analysis::{ANALYSIS_LIMITS, ELO_MIN_MOVES, analyse_move, estimate_elo, seat};
use chess::{Color as Side, Kind, Move, Position, Status, WIN_SCALE, is_threefold};
use game_core::analysis::{BehaviouralObservation, MoveAnalysis};
use game_core::{Difficulty, Seat};

const SQ: f32 = 54.0;
const LIGHT: Color = Color::srgb(0.20, 0.20, 0.20);
const DARK: Color = Color::srgb(0.13, 0.13, 0.13);

pub struct ChessPlugin;

impl Plugin for ChessPlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins(TurnScreenPlugin::<Position>::default())
            .init_resource::<Selection>()
            .add_systems(OnEnter(AppState::Chess), |mut s: ResMut<Selection>| *s = Selection::default())
            .add_systems(Update, (update_board, update_coords, start_slide).chain().run_if(in_state(AppState::Chess)))
            .add_observer(on_square);
    }
}

impl TurnGame for Position {
    const STATE: AppState = AppState::Chess;
    const TITLE: &'static str = "Chess";
    const WIN_SCALE: f32 = WIN_SCALE;
    const FEATURES: &'static [(&'static str, &'static str)] =
        &[("material_safe", "Material safety"), ("capture", "Capture rate"), ("check", "Check rate")];
    const MISTAKE_PREFIXES: &'static [&'static str] = &["Missed", "Allows"];
    const SELFTEST_DEPTH: u32 = 2;
    const SELFTEST_MOVES: usize = 16;

    fn new_game() -> Self {
        Position::start()
    }
    fn side(&self) -> Seat {
        seat(self.to_move())
    }
    fn limits(d: Difficulty) -> Limits {
        chess::limits(d)
    }
    fn result(&self, history: &[u64]) -> Option<(Option<Seat>, &'static str)> {
        match self.status() {
            Status::Checkmate { winner } => Some((Some(seat(winner)), "checkmate")),
            Status::Stalemate => Some((None, "stalemate")),
            Status::FiftyMoves => Some((None, "fifty-move rule")),
            Status::InsufficientMaterial => Some((None, "insufficient material")),
            Status::Ongoing if is_threefold(history) => Some((None, "threefold repetition")),
            Status::Ongoing => None,
        }
    }
    fn analyse(before: &Self, m: Move, decision_ms: u64) -> (MoveAnalysis, Vec<BehaviouralObservation>) {
        analyse_move(before, m, decision_ms, ANALYSIS_LIMITS)
    }
    fn spawn_board(commands: &mut Commands, parent: Entity) {
        spawn_chess_board(commands, parent);
    }
    fn rating(cpl: &[f32]) -> Option<String> {
        Some(match estimate_elo(cpl) {
            Ok(e) => format!(
                "~{} Elo (range {}-{}) from {} moves, avg loss {:.0} cp. Rough estimate, not calibrated.",
                e.elo, e.low, e.high, e.moves, e.acpl
            ),
            Err(needed) => format!("Needs {needed} more analysed moves (minimum {ELO_MIN_MOVES})."),
        })
    }
}

/// Click-to-move state.
#[derive(Resource, Default)]
struct Selection {
    from: Option<u8>,
    /// Awaiting a promotion choice for this from/to pair.
    promo: Option<(u8, u8)>,
}

#[derive(Component)]
struct SquareCell(u8);
#[derive(Component)]
struct PieceGlyph(u8);
#[derive(Component)]
struct TargetDot(u8);
#[derive(Component)]
struct RankTag(u8);
/// Board coordinate in grid cell `i`: file letters on the bottom row, rank numbers on
/// the left column (text follows the board orientation).
#[derive(Component)]
struct CoordLabel(u8);
#[derive(Component)]
struct PromoPicker;
#[derive(Component)]
struct BoardGrid;

fn spawn_chess_board(commands: &mut Commands, parent: Entity) {
    let wrap = commands.spawn((Node { flex_direction: FlexDirection::Column, row_gap: px(10), ..default() }, ChildOf(parent))).id();
    let grid = commands
        .spawn((
            BoardGrid,
            Node {
                display: Display::Grid,
                grid_template_columns: RepeatedGridTrack::px(8, SQ),
                border_radius: BorderRadius::all(px(12)),
                overflow: Overflow::clip(),
                ..default()
            },
            ChildOf(wrap),
        ))
        .id();
    // Spawned top-left first; `update_board` maps cells to squares for either orientation.
    for i in 0..64u8 {
        commands.spawn((
            Button,
            Hovered::default(),
            UiAction::Square(i),
            SquareCell(i),
            Node {
                width: px(SQ),
                height: px(SQ),
                border: UiRect::all(px(3)),
                justify_content: JustifyContent::Center,
                align_items: AlignItems::Center,
                ..default()
            },
            BackgroundColor(DARK),
            BorderColor::all(Color::NONE),
            ChildOf(grid),
            children![
                (chess_glyph(' ', 38.0, TEXT), PieceGlyph(i)),
                (
                    TargetDot(i),
                    Pickable::IGNORE,
                    Node {
                        position_type: PositionType::Absolute,
                        width: px(14),
                        height: px(14),
                        border_radius: BorderRadius::MAX,
                        ..default()
                    },
                    BackgroundColor(Color::NONE),
                ),
                (
                    RankTag(i),
                    mono("", 10.0, TEXT),
                    Node { position_type: PositionType::Absolute, top: px(2), left: px(4), ..default() },
                ),
            ],
        ));
    }
    // Coordinates sit in the bottom corners so they never collide with the rank tag.
    for i in (0..64u8).filter(|i| i / 8 == 7 || i % 8 == 0) {
        let (row, col) = (i / 8, i % 8);
        if row == 7 {
            commands.spawn((
                CoordLabel(i),
                mono_cased("", 10.0, MUTED),
                Node { position_type: PositionType::Absolute, left: px(col as f32 * SQ + SQ - 11.0), top: px(7.0 * SQ + SQ - 15.0), ..default() },
                ChildOf(grid),
            ));
        }
        if col == 0 {
            commands.spawn((
                CoordLabel(i + 64),
                mono_cased("", 10.0, MUTED),
                Node { position_type: PositionType::Absolute, left: px(4), top: px(row as f32 * SQ + SQ - 15.0), ..default() },
                ChildOf(grid),
            ));
        }
    }
    let picker = commands
        .spawn((
            PromoPicker,
            Node { display: Display::None, column_gap: px(8), align_items: AlignItems::Center, ..default() },
            ChildOf(wrap),
        ))
        .id();
    commands.spawn((mono("Promote to", 11.0, MUTED), ChildOf(picker)));
    for (kind, glyph) in [(Kind::Queen, '♛'), (Kind::Rook, '♜'), (Kind::Bishop, '♝'), (Kind::Knight, '♞')] {
        commands.spawn((
            Button,
            Hovered::default(),
            UiAction::Promote(kind as u8),
            Node {
                width: px(44),
                height: px(44),
                border_radius: BorderRadius::MAX,
                justify_content: JustifyContent::Center,
                align_items: AlignItems::Center,
                ..default()
            },
            BackgroundColor(CARD_LIGHT),
            ChildOf(picker),
            children![chess_glyph(glyph, 28.0, INK)],
        ));
    }
}

/// Write file letters / rank numbers for the current orientation.
fn update_coords(m: Res<Match<Position>>, mut labels: Query<(&CoordLabel, &mut Text)>) {
    if !m.is_changed() {
        return;
    }
    let human_white = m.human == Seat::First;
    for (c, mut t) in &mut labels {
        // Ids 0..64 are file labels (bottom row); 64.. are rank labels (left column).
        let sq = cell_square(c.0 % 64, human_white);
        let s = if c.0 < 64 { ((b'a' + sq % 8) as char).to_string() } else { (sq / 8 + 1).to_string() };
        if t.0 != s {
            t.0 = s;
        }
    }
}

/// Board square shown in grid cell `i` (cell 0 = top-left).
fn cell_square(i: u8, human_white: bool) -> u8 {
    let (row, col) = (i / 8, i % 8);
    if human_white { (7 - row) * 8 + col } else { row * 8 + (7 - col) }
}

fn kind_from(i: u8) -> Kind {
    [Kind::Pawn, Kind::Knight, Kind::Bishop, Kind::Rook, Kind::Queen, Kind::King][i as usize]
}

fn on_square(
    ev: On<Activate>,
    actions: Query<&UiAction>,
    mut m: ResMut<Match<Position>>,
    mut sel: ResMut<Selection>,
    worker: Res<Worker<Position>>,
    sfx: Res<crate::sound::Sfx>,
) {
    let Ok(&action) = actions.get(ev.entity) else { return };
    if !matches!(action, UiAction::Square(_) | UiAction::Promote(_)) {
        return;
    }
    if !m.human_to_move() {
        *sel = Selection::default();
        return;
    }
    let human_white = m.human == Seat::First;
    let mv = match action {
        UiAction::Promote(k) => sel.promo.take().map(|(from, to)| Move { from, to, promo: Some(kind_from(k)) }),
        UiAction::Square(cell) => {
            let sq = cell_square(cell, human_white);
            let own = m.board.piece(sq).is_some_and(|p| p.color == m.board.to_move());
            match sel.from {
                _ if own => {
                    sfx.play(audio::Sound::PieceSelect);
                    // (Re)select one of our pieces; clicking it again deselects.
                    sel.from = (sel.from != Some(sq)).then_some(sq);
                    sel.promo = None;
                    None
                }
                Some(from) => {
                    let legal = m.board.legal_moves();
                    if legal.iter().any(|l| l.from == from && l.to == sq && l.promo.is_some()) {
                        sel.promo = Some((from, sq));
                        None
                    } else {
                        sel.from = None;
                        let mv = legal.into_iter().find(|l| l.from == from && l.to == sq);
                        if mv.is_none() {
                            sfx.play(audio::Sound::Error);
                        }
                        mv
                    }
                }
                None => None,
            }
        }
        _ => None,
    };
    if let Some(mv) = mv.filter(|&mv| m.board.is_legal(mv)) {
        *sel = Selection::default();
        let ms = m.turn_started.elapsed().as_millis() as u64;
        commit_move(&mut m, &worker, mv, ms, None);
    }
}

#[allow(clippy::type_complexity, clippy::too_many_arguments)]
fn update_board(
    m: Res<Match<Position>>,
    settings: Res<Settings>,
    sel: Res<Selection>,
    mut cells: Query<(&SquareCell, &Hovered, &mut BackgroundColor, &mut BorderColor)>,
    mut glyphs: Query<(&PieceGlyph, &mut Text, &mut TextColor), Without<RankTag>>,
    mut dots: Query<(&TargetDot, &mut BackgroundColor), Without<SquareCell>>,
    mut tags: Query<(&RankTag, &mut Text), Without<PieceGlyph>>,
    mut picker: Query<&mut Node, With<PromoPicker>>,
) {
    let shown = *m.shown();
    let human_white = m.human == Seat::First;
    let last = m.last_move();
    let check_sq = shown.in_check().then(|| shown.king(shown.to_move()));
    let targets: Vec<u8> = match sel.from {
        Some(from) if m.human_to_move() => shown.legal_moves().iter().filter(|l| l.from == from).map(|l| l.to).collect(),
        _ => Vec::new(),
    };
    // Top three candidates (live search or the reviewed move's analysis).
    let cands: Vec<(u8, u8)> = board_candidates(&m, &settings)
        .map(|cs| cs.iter().take(3).map(|c| ((c.action_id & 63) as u8, ((c.action_id >> 6) & 63) as u8)).collect())
        .unwrap_or_default();
    let piece_color = |s: Side| seat_color(&m, seat(s));

    for (c, hovered, mut bg, mut border) in &mut cells {
        let sq = cell_square(c.0, human_white);
        let light = (sq % 8 + sq / 8) % 2 == 1;
        let in_last = last.is_some_and(|l| l.from == sq || l.to == sq);
        bg.0 = if sel.from == Some(sq) {
            Color::srgb(0.36, 0.36, 0.36)
        } else if in_last {
            if light { Color::srgb(0.30, 0.30, 0.30) } else { Color::srgb(0.24, 0.24, 0.24) }
        } else if hovered.get() && m.human_to_move() {
            if light { Color::srgb(0.25, 0.25, 0.25) } else { Color::srgb(0.18, 0.18, 0.18) }
        } else if light {
            LIGHT
        } else {
            DARK
        };
        *border = BorderColor::all(if check_sq == Some(sq) {
            RED
        } else if cands.first().is_some_and(|&(f, t)| f == sq || t == sq) {
            TEXT
        } else {
            Color::NONE
        });
    }
    for (g, mut t, mut color) in &mut glyphs {
        let sq = cell_square(g.0, human_white);
        match shown.piece(sq) {
            Some(p) => {
                t.0 = p.glyph().to_string();
                color.0 = piece_color(p.color);
            }
            None => t.0 = " ".into(),
        }
    }
    for (d, mut bg) in &mut dots {
        let sq = cell_square(d.0, human_white);
        bg.0 = if targets.contains(&sq) { Color::WHITE.with_alpha(0.55) } else { Color::NONE };
    }
    for (r, mut t) in &mut tags {
        let sq = cell_square(r.0, human_white);
        t.0 = cands.iter().position(|&(_, to)| to == sq).map_or(String::new(), |i| (i + 1).to_string());
    }
    if let Ok(mut node) = picker.single_mut() {
        node.display = if sel.promo.is_some() { Display::Flex } else { Display::None };
    }
}

/// Slide the moved piece from its origin square when a move lands live.
/// Placement/capture/castle/promotion sound timed to land with the slide, then check or mate.
fn move_sounds(sfx: &crate::sound::Sfx, before: &Position, after: &Position, mv: Move, land: f32) {
    use audio::{Play, Sound};
    let pan = ((mv.to % 8) as f32 - 3.5) / 3.5 * 0.45;
    let s = if before.is_castle(mv) {
        Sound::Castle
    } else if before.is_capture(mv) {
        Sound::PieceCapture
    } else {
        Sound::PiecePlace
    };
    sfx.send(Play::new(s).pan(pan).after(land));
    if mv.promo.is_some() {
        sfx.send(Play::new(Sound::Promotion).pan(pan).after(land + 0.06));
    }
    if matches!(after.status(), chess::Status::Checkmate { .. }) {
        sfx.send(Play::new(Sound::Checkmate).after(land + 0.12));
    } else if after.in_check() {
        sfx.send(Play::new(Sound::Check).after(land + 0.08));
    }
}

fn start_slide(
    mut commands: Commands,
    m: Res<Match<Position>>,
    motion: Res<crate::anim::Motion>,
    mut seen: Local<(u32, usize)>,
    glyphs: Query<(Entity, &PieceGlyph)>,
    sfx: Res<crate::sound::Sfx>,
) {
    use crate::anim::{Ease, Slide, Tween, durations};
    let key = (m.game, m.records.len());
    if *seen == key {
        return;
    }
    let fresh = seen.0 == key.0 && key.1 == seen.1 + 1;
    *seen = key;
    let Some(rec) = m.records.last().filter(|_| fresh) else { return };
    let mv = rec.mv;
    move_sounds(&sfx, &rec.before, &m.board, mv, if motion.reduced { 0.0 } else { motion.dur(durations::PIECE) });
    if m.view.is_some() {
        return;
    }
    let human_white = m.human == Seat::First;
    let cell_of = |sq: u8| (0..64u8).find(|&i| cell_square(i, human_white) == sq).expect("square on board");
    let (from, to) = (cell_of(mv.from), cell_of(mv.to));
    let offset = Vec2::new((from % 8) as f32 - (to % 8) as f32, (from / 8) as f32 - (to / 8) as f32) * SQ;
    if let Some((e, _)) = glyphs.iter().find(|(_, g)| g.0 == to) {
        let tween = Tween { from: offset, to: Vec2::ZERO, elapsed: 0.0, duration: motion.dur(durations::PIECE), ease: Ease::CubicOut };
        commands.entity(e).insert((Slide(tween), GlobalZIndex(5)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn orientation_maps_corners() {
        assert_eq!(cell_square(0, true), 56); // a8 top-left for white
        assert_eq!(cell_square(63, true), 7); // h1 bottom-right
        assert_eq!(cell_square(0, false), 7); // h1 top-left for black
        assert_eq!(cell_square(63, false), 56);
    }
}
