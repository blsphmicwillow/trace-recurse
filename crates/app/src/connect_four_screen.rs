//! Connect Four on the shared turn-based screen: the board widget and its rules hookup.

use crate::AppState;
use crate::theme::*;
use crate::turn_screen::*;
use baseline_ai::Limits;
use bevy::picking::Pickable;
use bevy::picking::hover::Hovered;
use bevy::prelude::*;
use bevy::ui_widgets::{Activate, Button};
use connect_four::{ANALYSIS_LIMITS, Board, HEIGHT, WIDTH, WIN_SCALE, analyse_move};
use game_core::analysis::{BehaviouralObservation, MoveAnalysis};
use game_core::{Difficulty, Seat};

pub struct ConnectFourPlugin;

impl Plugin for ConnectFourPlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins(TurnScreenPlugin::<Board>::default())
            .add_systems(Update, (update_board, start_drop, animate_drop).chain().run_if(in_state(AppState::ConnectFour)))
            .add_observer(on_drop);
    }
}

impl TurnGame for Board {
    const STATE: AppState = AppState::ConnectFour;
    const TITLE: &'static str = "Connect Four";
    const WIN_SCALE: f32 = WIN_SCALE;
    const FEATURES: &'static [(&'static str, &'static str)] = &[
        ("threat_created", "Threat creation rate"),
        ("blocked_immediate_threat", "Threat blocking rate"),
        ("centre_column", "Centre-column preference"),
    ];
    const MISTAKE_PREFIXES: &'static [&'static str] = &["Missed", "Left", "Opened"];
    const SELFTEST_DEPTH: u32 = 3;
    const SELFTEST_MOVES: usize = 42;

    fn new_game() -> Self {
        Board::new()
    }
    fn side(&self) -> Seat {
        self.to_move()
    }
    fn limits(d: Difficulty) -> Limits {
        connect_four::limits(d)
    }
    fn result(&self, _history: &[u64]) -> Option<(Option<Seat>, &'static str)> {
        match self.winner() {
            Some(w) => Some((Some(w), "four in a row")),
            None if self.is_full() => Some((None, "board full")),
            None => None,
        }
    }
    fn analyse(before: &Self, m: u8, decision_ms: u64) -> (MoveAnalysis, Vec<BehaviouralObservation>) {
        analyse_move(before, m, decision_ms, ANALYSIS_LIMITS)
    }
    fn spawn_board(commands: &mut Commands, parent: Entity) {
        let row = commands.spawn((Node { column_gap: px(4), ..default() }, ChildOf(parent))).id();
    for col in 0..WIDTH as u8 {
        let column = commands
            .spawn((
                Button,
                Hovered::default(),
                UiAction::DropColumn(col),
                ColumnButton(col),
                Node {
                    flex_direction: FlexDirection::ColumnReverse,
                    align_items: AlignItems::Center,
                    row_gap: px(10),
                    padding: UiRect::all(px(6)),
                    border_radius: BorderRadius::MAX,
                    ..default()
                },
                BackgroundColor(Color::NONE),
                ChildOf(row),
            ))
            .id();
        for row in 0..HEIGHT as u8 {
            commands.spawn((
                Disc { col, row },
                Pickable::IGNORE,
                Node {
                    width: px(50),
                    height: px(50),
                    border: UiRect::all(px(3)),
                    border_radius: BorderRadius::MAX,
                    ..default()
                },
                BackgroundColor(HOLE),
                BorderColor::all(Color::NONE),
                ChildOf(column),
            ));
        }
        commands.spawn((
            Node {
                height: px(22),
                align_items: AlignItems::Center,
                ..default()
            },
            ChildOf(column),
            children![(mono("", 11.0, MUTED), ColumnEval(col))],
        ));
    }
    }
    fn short_label(_before: &Self, m: u8) -> String {
        format!("C{}", m + 1)
    }
}

#[derive(Component)]
struct Disc {
    col: u8,
    row: u8,
}
#[derive(Component)]
struct ColumnButton(u8);
#[derive(Component)]
struct ColumnEval(u8);

fn on_drop(ev: On<Activate>, actions: Query<&UiAction>, mut m: ResMut<Match<Board>>, worker: Res<Worker<Board>>, sfx: Res<crate::sound::Sfx>) {
    if let Ok(&UiAction::DropColumn(col)) = actions.get(ev.entity)
        && m.human_to_move()
    {
        if !m.board.can_play(col) {
            sfx.play(audio::Sound::Error);
            return;
        }
        let ms = m.turn_started.elapsed().as_millis() as u64;
        commit_move(&mut m, &worker, col, ms, None);
    }
}

#[allow(clippy::type_complexity)]
fn update_board(
    m: Res<Match<Board>>,
    settings: Res<Settings>,
    mut discs: Query<(&Disc, &mut BackgroundColor, &mut BorderColor), Without<ColumnButton>>,
    mut columns: Query<(&ColumnButton, &Hovered, &mut BackgroundColor), Without<Disc>>,
    mut evals: Query<(&ColumnEval, &mut Text, &mut TextColor)>,
) {
    let shown = *m.shown();
    let last = m.last_move();
    let last_cell = last.map(|c| {
        (
            c,
            (0..HEIGHT as u8)
                .rev()
                .find(|&r| shown.cell(c, r).is_some())
                .unwrap_or(0),
        )
    });
    let line = shown.winning_line();
    let show_threats = !(m.view.is_none() && m.hide_live(&settings));
    let (mover_threats, other_threats) = shown.threats();
    let mover = shown.to_move();

    for (d, mut bg, mut border) in &mut discs {
        let bit = 1u64 << (d.col as u32 * 7 + d.row as u32);
        bg.0 = shown.cell(d.col, d.row).map_or(HOLE, |s| seat_color(&m, s));
        *border = BorderColor::all(if line.contains(&(d.col, d.row)) {
            RED
        } else if last_cell == Some((d.col, d.row)) {
            Color::WHITE
        } else if show_threats && mover_threats & bit != 0 {
            seat_color(&m, mover).with_alpha(0.7)
        } else if show_threats && other_threats & bit != 0 {
            seat_color(&m, mover.other()).with_alpha(0.7)
        } else {
            Color::NONE
        });
    }

    let paused_col = match m.phase {
        Phase::AiPaused { mv, .. } if m.view.is_none() => Some(mv),
        _ => None,
    };
    let reviewed_col = m.view.map(|i| m.records[i].mv);
    let can_drop = m.human_to_move();
    for (c, hovered, mut bg) in &mut columns {
        bg.0 = if paused_col == Some(c.0) || reviewed_col == Some(c.0) {
            Color::WHITE.with_alpha(0.07)
        } else if can_drop && hovered.get() && shown.can_play(c.0) {
            Color::WHITE.with_alpha(0.08)
        } else {
            Color::NONE
        };
    }

    let cands = board_candidates(&m, &settings);
    for (ce, mut t, mut color) in &mut evals {
        let found = cands.and_then(|cs| {
            cs.iter()
                .position(|c| c.action_id == ce.0 as u32)
                .map(|r| (r, &cs[r]))
        });
        match found {
            Some((rank, c)) => {
                t.0 = c.evaluation.label();
                color.0 = if rank == 0 { TEXT } else { FAINT };
            }
            None => t.0.clear(),
        }
    }
}

/// A disc falling into its slot (offset animated by `drop_offset`).
#[derive(Component)]
struct Dropping {
    elapsed: f32,
    height: f32,
}

/// Start the fall animation for the newest disc when a move lands (not when replaying).
fn start_drop(
    mut commands: Commands,
    m: Res<Match<Board>>,
    mut seen: Local<(u32, usize)>,
    discs: Query<(Entity, &Disc)>,
    motion: Res<crate::anim::Motion>,
    sfx: Res<crate::sound::Sfx>,
) {
    let key = (m.game, m.records.len());
    if *seen == key {
        return;
    }
    let fresh = seen.0 == key.0 && key.1 == seen.1 + 1;
    *seen = key;
    let Some(col) = m.records.last().map(|r| r.mv).filter(|_| fresh) else { return };
    let row = (0..HEIGHT as u8).rev().find(|&r| m.board.cell(col, r).is_some()).unwrap_or(0);
    let height = (HEIGHT as f32 - row as f32) * 60.0 + 30.0;
    drop_sounds(&sfx, col, height, &motion, m.result.is_some_and(|(w, _)| w.is_some()));
    if m.view.is_some() {
        return;
    }
    if let Some((e, _)) = discs.iter().find(|(_, d)| d.col == col && d.row == row) {
        // 60 px per row (50 px disc + 10 px gap) plus a little lead-in above the board.
        commands.entity(e).insert(Dropping { elapsed: 0.0, height });
    }
}

/// Rattle while falling, a clack on impact and a softer one after the bounce, timed
/// from the same curve as `anim::drop_offset`; a winning disc then plays the four notes.
fn drop_sounds(sfx: &crate::sound::Sfx, col: u8, height: f32, motion: &crate::anim::Motion, won: bool) {
    use audio::{Play, Sound};
    let pan = (col as f32 - 3.0) / 3.0 * 0.5;
    let (land, settle) = if motion.reduced {
        (0.0, None)
    } else {
        let (fall, up) = crate::anim::drop_times(height);
        (fall / motion.speed, Some((fall + up) / motion.speed))
    };
    if land > 0.08 {
        sfx.send(Play::new(Sound::DiscFall).pan(pan).gain(0.8));
    }
    sfx.send(Play::new(Sound::DiscLand).pan(pan).after(land));
    if let Some(t) = settle {
        sfx.send(Play::new(Sound::DiscLand).pan(pan).gain(0.3).pitch(1.08).after(t));
    }
    if won {
        sfx.send(Play::new(Sound::ConnectWin).after(land + 0.15));
    }
}

fn animate_drop(
    mut commands: Commands,
    time: Res<Time>,
    motion: Res<crate::anim::Motion>,
    mut q: Query<(Entity, &mut Dropping, &mut UiTransform)>,
) {
    for (e, mut d, mut tf) in &mut q {
        d.elapsed += time.delta_secs();
        let y = if motion.reduced { 0.0 } else { crate::anim::drop_offset(d.elapsed, d.height, motion.speed) };
        tf.translation = Val2::px(0.0, y);
        if y == 0.0 && d.elapsed > 0.05 {
            commands.entity(e).remove::<Dropping>();
        }
    }
}
