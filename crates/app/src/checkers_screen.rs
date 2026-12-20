//! Checkers on the shared turn-based screen: 8x8 board, select a piece then its destination.

use crate::AppState;
use crate::theme::*;
use crate::turn_screen::*;
use baseline_ai::{Limits, SearchGame};
use bevy::picking::Pickable;
use bevy::picking::hover::Hovered;
use bevy::prelude::*;
use bevy::ui_widgets::{Activate, Button};
use checkers::{ANALYSIS_LIMITS, Board, Move, QUIET_LIMIT, WIN_SCALE, analyse_move, rc};
use game_core::analysis::{BehaviouralObservation, MoveAnalysis};
use game_core::{Difficulty, Seat};

const CELL: f32 = 62.0;

pub struct CheckersPlugin;

impl Plugin for CheckersPlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins(TurnScreenPlugin::<Board>::default())
            .init_resource::<Selected>()
            .add_systems(Update, (update_board, move_sounds).chain().run_if(in_state(AppState::Checkers)))
            .add_observer(on_cell);
    }
}

impl TurnGame for Board {
    const STATE: AppState = AppState::Checkers;
    const TITLE: &'static str = "Checkers";
    const WIN_SCALE: f32 = WIN_SCALE;
    const FEATURES: &'static [(&'static str, &'static str)] =
        &[("sacrifice", "Sacrifice rate"), ("longest_capture", "Takes the longest jump"), ("endgame_accuracy", "Endgame accuracy")];
    const MISTAKE_PREFIXES: &'static [&'static str] = &["Missed", "Left"];
    const SELFTEST_DEPTH: u32 = 3;
    const SELFTEST_MOVES: usize = 200;

    fn new_game() -> Self {
        Board::new()
    }
    fn side(&self) -> Seat {
        self.to_move()
    }
    fn limits(d: Difficulty) -> Limits {
        checkers::limits(d)
    }
    fn result(&self, history: &[u64]) -> Option<(Option<Seat>, &'static str)> {
        let now = self.hash();
        if self.moves().is_empty() {
            Some((Some(self.to_move().other()), "no moves left"))
        } else if self.quiet() >= QUIET_LIMIT {
            Some((None, "40-move rule"))
        } else if history.iter().filter(|&&h| h == now).count() >= 3 {
            Some((None, "threefold repetition"))
        } else {
            None
        }
    }
    fn analyse(before: &Self, m: Move, decision_ms: u64) -> (MoveAnalysis, Vec<BehaviouralObservation>) {
        analyse_move(before, m, decision_ms, ANALYSIS_LIMITS)
    }
    fn spawn_board(commands: &mut Commands, parent: Entity) {
        let grid = commands
            .spawn((
                Node {
                    display: Display::Grid,
                    grid_template_columns: RepeatedGridTrack::px(8, CELL),
                    grid_template_rows: RepeatedGridTrack::px(8, CELL),
                    row_gap: px(3),
                    column_gap: px(3),
                    ..default()
                },
                ChildOf(parent),
            ))
            .id();
        for cell in 0..64u16 {
            let (r, c) = ((cell / 8) as i8, (cell % 8) as i8);
            let dark = (r + c) % 2 == 1;
            let mut e = commands.spawn((
                Node { justify_content: JustifyContent::Center, align_items: AlignItems::Center, border_radius: BorderRadius::all(px(10)), ..default() },
                BackgroundColor(if dark { HOLE } else { Color::NONE }),
                ChildOf(grid),
            ));
            if dark {
                let sq = (r * 4 + c / 2) as u8;
                e.insert((Button, Hovered::default(), UiAction::Cell(cell), Square(sq)));
                e.with_children(|p| {
                    p.spawn((
                        Piece(sq),
                        Pickable::IGNORE,
                        Node {
                            width: px(CELL - 14.0),
                            height: px(CELL - 14.0),
                            border: UiRect::all(px(3)),
                            border_radius: BorderRadius::MAX,
                            position_type: PositionType::Absolute,
                            justify_content: JustifyContent::Center,
                            align_items: AlignItems::Center,
                            ..default()
                        },
                        BackgroundColor(Color::NONE),
                        BorderColor::all(Color::NONE),
                        children![(
                            Crown(sq),
                            Pickable::IGNORE,
                            Node { width: px(16), height: px(16), border_radius: BorderRadius::MAX, ..default() },
                            BackgroundColor(Color::NONE),
                        )],
                    ));
                    p.spawn((mono("", 10.0, MUTED), SquareEval(sq)));
                });
            }
        }
    }
}

#[derive(Resource, Default)]
struct Selected(Option<u8>);
#[derive(Component)]
struct Square(u8);
#[derive(Component)]
struct Piece(u8);
#[derive(Component)]
struct Crown(u8);
#[derive(Component)]
struct SquareEval(u8);

#[allow(clippy::too_many_arguments)]
fn on_cell(
    ev: On<Activate>,
    actions: Query<&UiAction>,
    squares: Query<&Square>,
    mut m: ResMut<Match<Board>>,
    mut sel: ResMut<Selected>,
    worker: Res<Worker<Board>>,
    sfx: Res<crate::sound::Sfx>,
    state: Res<State<AppState>>,
) {
    if *state.get() != AppState::Checkers || !matches!(actions.get(ev.entity), Ok(UiAction::Cell(_))) || !m.human_to_move() {
        return;
    }
    let Ok(&Square(sq)) = squares.get(ev.entity) else { return };
    let moves = m.board.moves();
    if moves.iter().any(|mv| mv.from == sq) {
        sel.0 = Some(sq);
        sfx.play(audio::Sound::PieceSelect);
        return;
    }
    let Some(from) = sel.0 else {
        sfx.play(audio::Sound::Error);
        return;
    };
    // Same start and end through different jumps: take the one capturing most.
    match moves.iter().filter(|mv| mv.from == from && mv.to == sq).max_by_key(|mv| mv.captured.count_ones()) {
        Some(&mv) => {
            sel.0 = None;
            let ms = m.turn_started.elapsed().as_millis() as u64;
            commit_move(&mut m, &worker, mv, ms, None);
        }
        None => sfx.play(audio::Sound::Error),
    }
}

#[allow(clippy::type_complexity)]
fn update_board(
    m: Res<Match<Board>>,
    settings: Res<Settings>,
    mut sel: ResMut<Selected>,
    mut squares: Query<(&Square, &Hovered, &mut BackgroundColor), (Without<Piece>, Without<Crown>)>,
    mut pieces: Query<(&Piece, &mut BackgroundColor, &mut BorderColor), (Without<Square>, Without<Crown>)>,
    mut crowns: Query<(&Crown, &mut BackgroundColor), (Without<Square>, Without<Piece>)>,
    mut evals: Query<(&SquareEval, &mut Text, &mut TextColor)>,
) {
    let shown = *m.shown();
    let live = m.view.is_none() && m.human_to_move();
    if !live {
        sel.0 = None;
    }
    let moves = if live { shown.moves() } else { Vec::new() };
    let targets: Vec<Move> = moves.iter().filter(|mv| Some(mv.from) == sel.0).copied().collect();
    let last = m.last_move();
    let paused = match m.phase {
        Phase::AiPaused { mv, .. } if m.view.is_none() => Some(mv),
        _ => None,
    };
    for (s, hovered, mut bg) in &mut squares {
        let movable = moves.iter().any(|mv| mv.from == s.0);
        bg.0 = if sel.0 == Some(s.0) || paused.is_some_and(|p| p.from == s.0 || p.to == s.0) {
            Color::WHITE.with_alpha(0.16)
        } else if last.is_some_and(|l| l.from == s.0 || l.to == s.0) {
            Color::WHITE.with_alpha(0.07)
        } else if targets.iter().any(|t| t.to == s.0) || (movable && hovered.get()) {
            BUTTON_HOVER.mix(&Color::WHITE, 0.12)
        } else {
            HOLE
        };
    }
    for (p, mut bg, mut border) in &mut pieces {
        match shown.piece(p.0) {
            Some((s, _)) => {
                bg.0 = seat_color(&m, s);
                *border = BorderColor::all(if last.is_some_and(|l| l.to == p.0) { RED } else { Color::NONE });
            }
            None => {
                bg.0 = Color::NONE;
                // Destinations of the selected piece show as hollow rings.
                *border = BorderColor::all(if targets.iter().any(|t| t.to == p.0) { HUMAN.with_alpha(0.4) } else { Color::NONE });
            }
        }
    }
    for (c, mut bg) in &mut crowns {
        bg.0 = match shown.piece(c.0) {
            Some((_, true)) => HOLE,
            _ => Color::NONE,
        };
    }
    // Candidate evaluations sit on each candidate's destination square.
    let cands = board_candidates(&m, &settings);
    let legal = shown.moves();
    for (se, mut t, mut color) in &mut evals {
        t.0.clear();
        if shown.piece(se.0).is_some() {
            continue;
        }
        if let Some(cs) = cands
            && let Some((rank, c)) = cs.iter().enumerate().find(|(_, c)| legal.iter().any(|mv| mv.to == se.0 && Board::move_id(*mv) == c.action_id))
        {
            t.0 = c.evaluation.label();
            color.0 = if rank == 0 { TEXT } else { FAINT };
        }
    }
}

fn move_sounds(m: Res<Match<Board>>, mut seen: Local<(u32, usize)>, sfx: Res<crate::sound::Sfx>) {
    use audio::{Play, Sound};
    let key = (m.game, m.records.len());
    if *seen == key {
        return;
    }
    let fresh = seen.0 == key.0 && key.1 == seen.1 + 1;
    *seen = key;
    let Some(rec) = m.records.last().filter(|_| fresh) else { return };
    let mv = rec.mv;
    let pan = (rc(mv.to).1 as f32 - 3.5) / 3.5 * 0.45;
    let jumps = mv.captured.count_ones();
    for k in 0..jumps.max(1) {
        let s = if jumps > 0 { Sound::PieceCapture } else { Sound::PiecePlace };
        sfx.send(Play::new(s).pan(pan).after(k as f32 * 0.12));
    }
    if m.board.kings() >> mv.to & 1 == 1 && rec.before.kings() >> mv.from & 1 == 0 {
        sfx.send(Play::new(Sound::Promotion).pan(pan).after(0.1 + jumps as f32 * 0.12));
    }
}
