//! Gomoku on the shared turn-based screen: the 15x15 board widget and stone placement.

use crate::AppState;
use crate::theme::*;
use crate::turn_screen::*;
use baseline_ai::Limits;
use bevy::picking::Pickable;
use bevy::picking::hover::Hovered;
use bevy::prelude::*;
use bevy::ui_widgets::{Activate, Button};
use game_core::analysis::{BehaviouralObservation, MoveAnalysis};
use game_core::{Difficulty, Seat};
use gomoku::{ANALYSIS_LIMITS, Board, CELLS, N, WIN_SCALE, analyse_move, cell_name};

const CELL: f32 = 32.0;

pub struct GomokuPlugin;

impl Plugin for GomokuPlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins(TurnScreenPlugin::<Board>::default())
            .add_systems(Update, (update_board, place_sounds).chain().run_if(in_state(AppState::Gomoku)))
            .add_observer(on_cell);
    }
}

impl TurnGame for Board {
    const STATE: AppState = AppState::Gomoku;
    const TITLE: &'static str = "Gomoku";
    const WIN_SCALE: f32 = WIN_SCALE;
    const FEATURES: &'static [(&'static str, &'static str)] =
        &[("blocks_four", "Blocks fours"), ("attacks", "Attacking moves"), ("defends", "Defensive moves"), ("diagonal", "Diagonal formations")];
    const MISTAKE_PREFIXES: &'static [&'static str] = &["Missed", "Ignored", "Left"];
    const SELFTEST_DEPTH: u32 = 2;
    const SELFTEST_MOVES: usize = 120;

    fn new_game() -> Self {
        Board::new()
    }
    fn side(&self) -> Seat {
        self.to_move()
    }
    fn limits(d: Difficulty) -> Limits {
        gomoku::limits(d)
    }
    fn result(&self, _history: &[u64]) -> Option<(Option<Seat>, &'static str)> {
        match self.winner() {
            Some(w) => Some((Some(w), "five in a row")),
            None if self.is_full() => Some((None, "board full")),
            None => None,
        }
    }
    fn analyse(before: &Self, m: u8, decision_ms: u64) -> (MoveAnalysis, Vec<BehaviouralObservation>) {
        analyse_move(before, m, decision_ms, ANALYSIS_LIMITS)
    }
    fn spawn_board(commands: &mut Commands, parent: Entity) {
        let grid = commands
            .spawn((
                Node {
                    display: Display::Grid,
                    grid_template_columns: RepeatedGridTrack::px(N as u16, CELL),
                    grid_template_rows: RepeatedGridTrack::px(N as u16, CELL),
                    row_gap: px(2),
                    column_gap: px(2),
                    ..default()
                },
                ChildOf(parent),
            ))
            .id();
        for sq in 0..CELLS as u16 {
            commands.spawn((
                Button,
                Hovered::default(),
                UiAction::Cell(sq),
                CellButton(sq as u8),
                Node { justify_content: JustifyContent::Center, align_items: AlignItems::Center, border_radius: BorderRadius::all(px(6)), ..default() },
                BackgroundColor(HOLE),
                ChildOf(grid),
                children![
                    (
                        Disc(sq as u8),
                        UiTransform::default(),
                        Pickable::IGNORE,
                        Node {
                            width: px(CELL - 7.0),
                            height: px(CELL - 7.0),
                            border: UiRect::all(px(2)),
                            border_radius: BorderRadius::MAX,
                            position_type: PositionType::Absolute,
                            ..default()
                        },
                        BackgroundColor(Color::NONE),
                        BorderColor::all(Color::NONE),
                    ),
                    (mono("", 8.0, MUTED), CellEval(sq as u8)),
                ],
            ));
        }
    }
    fn short_label(_before: &Self, m: u8) -> String {
        cell_name(m)
    }
}

#[derive(Component)]
struct CellButton(u8);
#[derive(Component)]
struct Disc(u8);
#[derive(Component)]
struct CellEval(u8);

fn on_cell(
    ev: On<Activate>,
    actions: Query<&UiAction>,
    mut m: ResMut<Match<Board>>,
    worker: Res<Worker<Board>>,
    sfx: Res<crate::sound::Sfx>,
    state: Res<State<AppState>>,
) {
    if *state.get() != AppState::Gomoku {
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
    let can_play = m.view.is_none() && m.human_to_move();
    let line = shown.winning_line();
    let paused = match m.phase {
        Phase::AiPaused { mv, .. } if m.view.is_none() => Some(mv),
        _ => None,
    };
    for (c, hovered, mut bg) in &mut cells {
        bg.0 = if paused == Some(c.0) {
            Color::WHITE.with_alpha(0.14)
        } else if can_play && shown.cell(c.0).is_none() && hovered.get() {
            BUTTON_HOVER.mix(&Color::WHITE, 0.12)
        } else {
            HOLE
        };
    }
    for (d, mut bg, mut border) in &mut discs {
        bg.0 = shown.cell(d.0).map_or(Color::NONE, |s| seat_color(&m, s));
        *border = BorderColor::all(if line.contains(&d.0) || last == Some(d.0) { RED } else { Color::NONE });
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

/// Stone click on placement, panned by column; a finished five adds a chime.
fn place_sounds(m: Res<Match<Board>>, mut seen: Local<(u32, usize)>, sfx: Res<crate::sound::Sfx>) {
    use audio::{Play, Sound};
    let key = (m.game, m.records.len());
    if *seen == key {
        return;
    }
    let fresh = seen.0 == key.0 && key.1 == seen.1 + 1;
    *seen = key;
    let Some(rec) = m.records.last().filter(|_| fresh) else { return };
    let pan = ((rec.mv as usize % N) as f32 - 7.0) / 7.0 * 0.45;
    sfx.send(Play::new(Sound::PiecePlace).pan(pan).pitch(1.12));
    if m.board.winner().is_some() {
        sfx.send(Play::new(Sound::ConnectWin).after(0.15));
    }
}
