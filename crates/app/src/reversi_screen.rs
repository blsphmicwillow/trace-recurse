//! Reversi on the shared turn-based screen: the 8x8 board widget, flips and auto-pass.

use crate::AppState;
use crate::theme::*;
use crate::turn_screen::*;
use baseline_ai::{Limits, SearchGame};
use bevy::picking::Pickable;
use bevy::picking::hover::Hovered;
use bevy::prelude::*;
use bevy::ui_widgets::{Activate, Button};
use game_core::analysis::{BehaviouralObservation, MoveAnalysis};
use game_core::{Difficulty, Seat};
use reversi::{ANALYSIS_LIMITS, Board, PASS, WIN_SCALE, analyse_move, square_name};

const CELL: f32 = 62.0;

pub struct ReversiPlugin;

impl Plugin for ReversiPlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins(TurnScreenPlugin::<Board>::default())
            .add_systems(Update, (auto_pass, update_board, start_flips, animate_flips).chain().run_if(in_state(AppState::Reversi)))
            .add_observer(on_cell);
    }
}

impl TurnGame for Board {
    const STATE: AppState = AppState::Reversi;
    const TITLE: &'static str = "Reversi";
    const WIN_SCALE: f32 = WIN_SCALE;
    const FEATURES: &'static [(&'static str, &'static str)] = &[
        ("corner_taken", "Takes available corners"),
        ("x_square", "Plays next to empty corners"),
        ("max_flip", "Greedy captures (most flips)"),
        ("edge_play", "Edge preference"),
    ];
    const MISTAKE_PREFIXES: &'static [&'static str] = &["Missed", "Played next", "Gave", "Left"];
    const SELFTEST_DEPTH: u32 = 2;
    const SELFTEST_MOVES: usize = 130;

    fn new_game() -> Self {
        Board::new()
    }
    fn side(&self) -> Seat {
        self.to_move()
    }
    fn limits(d: Difficulty) -> Limits {
        reversi::limits(d)
    }
    fn result(&self, _history: &[u64]) -> Option<(Option<Seat>, &'static str)> {
        self.winner().map(|w| (w, "no moves left"))
    }
    fn analyse(before: &Self, m: u8, decision_ms: u64) -> (MoveAnalysis, Vec<BehaviouralObservation>) {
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
        for sq in 0..64u16 {
            commands.spawn((
                Button,
                Hovered::default(),
                UiAction::Cell(sq),
                CellButton(sq as u8),
                Node { justify_content: JustifyContent::Center, align_items: AlignItems::Center, border_radius: BorderRadius::all(px(10)), ..default() },
                BackgroundColor(HOLE),
                ChildOf(grid),
                children![
                    (
                        Disc(sq as u8),
                        UiTransform::default(),
                        Pickable::IGNORE,
                        Node { width: px(CELL - 14.0), height: px(CELL - 14.0), border: UiRect::all(px(3)), border_radius: BorderRadius::MAX, position_type: PositionType::Absolute, ..default() },
                        BackgroundColor(Color::NONE),
                        BorderColor::all(Color::NONE),
                    ),
                    (mono("", 10.0, MUTED), CellEval(sq as u8)),
                ],
            ));
        }
    }
    fn short_label(_before: &Self, m: u8) -> String {
        square_name(m)
    }
}

#[derive(Component)]
struct CellButton(u8);
#[derive(Component)]
struct Disc(u8);
#[derive(Component)]
struct CellEval(u8);

fn on_cell(ev: On<Activate>, actions: Query<&UiAction>, mut m: ResMut<Match<Board>>, worker: Res<Worker<Board>>, sfx: Res<crate::sound::Sfx>, state: Res<State<AppState>>) {
    if *state.get() != AppState::Reversi {
        return;
    }
    if let Ok(&UiAction::Cell(sq)) = actions.get(ev.entity)
        && m.human_to_move()
    {
        if !m.board.is_legal(sq as u8) {
            sfx.play(audio::Sound::Error);
            return;
        }
        let ms = m.turn_started.elapsed().as_millis() as u64;
        commit_move(&mut m, &worker, sq as u8, ms, None);
    }
}

/// The human has no legal move: pass for them (the only legal move), as the rules require.
fn auto_pass(mut m: ResMut<Match<Board>>, worker: Res<Worker<Board>>) {
    if m.human_to_move() && m.result.is_none() && m.board.is_legal(PASS) {
        commit_move(&mut m, &worker, PASS, 0, None);
    }
}

#[allow(clippy::type_complexity)]
fn update_board(
    m: Res<Match<Board>>,
    settings: Res<Settings>,
    mut cells: Query<(&CellButton, &Hovered, &mut BackgroundColor), Without<Disc>>,
    mut discs: Query<(&Disc, &mut BackgroundColor, &mut BorderColor), Without<CellButton>>,
    mut evals: Query<(&CellEval, &mut Text, &mut TextColor)>,
) {
    let shown = *m.shown();
    let last = m.last_move();
    let legal = if m.view.is_none() && m.human_to_move() { shown.moves() } else { 0 };
    let paused = match m.phase {
        Phase::AiPaused { mv, .. } if m.view.is_none() => Some(mv),
        _ => None,
    };
    for (c, hovered, mut bg) in &mut cells {
        let bit = 1u64 << c.0;
        bg.0 = if paused == Some(c.0) {
            Color::WHITE.with_alpha(0.14)
        } else if legal & bit != 0 && hovered.get() {
            BUTTON_HOVER.mix(&Color::WHITE, 0.12)
        } else {
            HOLE
        };
    }
    for (d, mut bg, mut border) in &mut discs {
        let bit = 1u64 << d.0;
        match shown.cell(d.0) {
            Some(s) => {
                bg.0 = seat_color(&m, s);
                *border = BorderColor::all(if last == Some(d.0) { RED } else { Color::NONE });
            }
            None => {
                // Legal moves for the human show as small hollow rings.
                bg.0 = Color::NONE;
                *border = BorderColor::all(if legal & bit != 0 { HUMAN.with_alpha(0.35) } else { Color::NONE });
            }
        }
    }
    let cands = board_candidates(&m, &settings);
    for (ce, mut t, mut color) in &mut evals {
        let found = cands.and_then(|cs| cs.iter().position(|c| c.action_id == ce.0 as u32).map(|r| (r, &cs[r])));
        match found {
            Some((rank, c)) if shown.cell(ce.0).is_none() => {
                t.0 = c.evaluation.label();
                color.0 = if rank == 0 { TEXT } else { FAINT };
            }
            _ => t.0.clear(),
        }
    }
}

/// A disc turning over: squashed horizontally, its new colour shows from the midpoint.
#[derive(Component)]
struct Flipping {
    t: f32,
    delay: f32,
}

const FLIP_SECS: f32 = 0.22;

fn start_flips(
    mut commands: Commands,
    m: Res<Match<Board>>,
    mut seen: Local<(u32, usize)>,
    discs: Query<(Entity, &Disc)>,
    motion: Res<crate::anim::Motion>,
    sfx: Res<crate::sound::Sfx>,
) {
    use audio::{Play, Sound};
    let key = (m.game, m.records.len());
    if *seen == key {
        return;
    }
    let fresh = seen.0 == key.0 && key.1 == seen.1 + 1;
    *seen = key;
    let Some(rec) = m.records.last().filter(|_| fresh) else { return };
    if rec.mv == PASS {
        sfx.play(Sound::Notify);
        return;
    }
    let before = rec_before(&m);
    let flips = before.flips(rec.mv);
    let pan = ((rec.mv % 8) as f32 - 3.5) / 3.5 * 0.45;
    sfx.send(Play::new(Sound::PiecePlace).pan(pan));
    let speed = if motion.reduced { f32::INFINITY } else { motion.speed };
    let mut n = 0;
    for (e, d) in &discs {
        if flips >> d.0 & 1 == 1 {
            let delay = 0.06 + n as f32 * 0.04 / speed.min(4.0);
            if n < 8 {
                sfx.send(Play::new(Sound::BallClick).gain(0.35).pitch(1.3 + n as f32 * 0.04).pan(pan).after(delay));
            }
            n += 1;
            if !motion.reduced {
                commands.entity(e).insert(Flipping { t: 0.0, delay });
            }
        }
    }
}

/// Position before the newest move, replayed from the records.
fn rec_before(m: &Match<Board>) -> Board {
    let mut b = Board::new();
    for r in &m.records[..m.records.len() - 1] {
        b = b.after(r.mv);
    }
    b
}

fn animate_flips(mut commands: Commands, time: Res<Time>, motion: Res<crate::anim::Motion>, mut q: Query<(Entity, &mut Flipping, &mut UiTransform)>) {
    for (e, mut f, mut tf) in &mut q {
        f.t += time.delta_secs() * motion.speed;
        let p = ((f.t - f.delay) / FLIP_SECS).clamp(0.0, 1.0);
        tf.scale = Vec2::new((1.0 - 2.0 * p).abs().max(0.04), 1.0);
        if p >= 1.0 {
            tf.scale = Vec2::ONE;
            commands.entity(e).remove::<Flipping>();
        }
    }
}
