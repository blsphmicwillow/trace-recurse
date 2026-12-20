//! Go on the shared turn-based screen: 9x9 (13x13, 19x19 optional) board with a territory
//! estimate from background playouts, pass and board-size buttons.

use crate::AppState;
use crate::theme::*;
use crate::turn_screen::*;
use baseline_ai::{Limits, SearchGame, SearchOutcome};
use bevy::picking::Pickable;
use bevy::picking::hover::Hovered;
use bevy::prelude::*;
use bevy::ui_widgets::{Activate, Button};
use game_core::analysis::{BehaviouralObservation, MoveAnalysis, SearchProgress};
use game_core::{Difficulty, Seat};
use go::{ANALYSIS_PLAYOUTS, Board, MAX, PASS, WIN_SCALE, analyse_move, mcts, ownership, point_name};
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::{Arc, Mutex};

/// Board size for the next game.
static SIZE: AtomicU8 = AtomicU8::new(9);
const BOARD_PX: f32 = 520.0;

pub struct GoPlugin;

impl Plugin for GoPlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins(TurnScreenPlugin::<Board>::default())
            .init_resource::<Territory>()
            .add_systems(Update, (refresh_territory, update_board, move_sounds).chain().run_if(in_state(AppState::Go)))
            .add_observer(on_action);
    }
}

impl TurnGame for Board {
    const STATE: AppState = AppState::Go;
    const TITLE: &'static str = "Go";
    const WIN_SCALE: f32 = WIN_SCALE;
    const FEATURES: &'static [(&'static str, &'static str)] =
        &[("aggression", "Contact plays (aggression)"), ("invasion", "Invasions"), ("defence", "Rescues groups in atari"), ("sacrifice", "Sacrifices")];
    const MISTAKE_PREFIXES: &'static [&'static str] = &["Missed", "Self-atari"];
    const SELFTEST_DEPTH: u32 = 1;
    const SELFTEST_MOVES: usize = 40;

    fn new_game() -> Self {
        Board::new(SIZE.load(Ordering::Relaxed))
    }
    fn side(&self) -> Seat {
        self.to_move()
    }
    fn limits(d: Difficulty) -> Limits {
        go::limits(d)
    }
    fn result(&self, history: &[u64]) -> Option<(Option<Seat>, &'static str)> {
        if self.is_over() {
            Some((self.winner(), "both passed, territory scoring"))
        } else if history.iter().filter(|&&h| h == self.hash()).count() >= 3 {
            Some((None, "repeating position"))
        } else {
            None
        }
    }
    fn analyse(before: &Self, m: u16, decision_ms: u64) -> (MoveAnalysis, Vec<BehaviouralObservation>) {
        analyse_move(before, m, decision_ms, ANALYSIS_PLAYOUTS)
    }
    fn ai_search(board: &Self, limits: Limits, stop: &AtomicBool, on_progress: &mut dyn FnMut(&SearchProgress)) -> Option<SearchOutcome<u16>> {
        mcts(board, limits, stop, WIN_SCALE, None, on_progress)
    }
    fn spawn_board(commands: &mut Commands, parent: Entity) {
        let col = commands
            .spawn((Node { flex_direction: FlexDirection::Column, row_gap: px(10), align_items: AlignItems::Center, ..default() }, ChildOf(parent)))
            .id();
        commands.spawn((
            Node { column_gap: px(10), align_items: AlignItems::Center, ..default() },
            ChildOf(col),
            children![
                (pill_button(UiAction::Pass), children![mono("Pass", 12.0, TEXT)]),
                (pill_button(UiAction::CycleGoSize), children![(mono("", 12.0, TEXT), SizeLabel)]),
                (mono("", 11.0, MUTED), Caption),
            ],
        ));
        let grid = commands.spawn((Node { display: Display::Grid, row_gap: px(2), column_gap: px(2), ..default() }, BoardGrid, ChildOf(col))).id();
        for p in 0..(MAX * MAX) as u16 {
            commands.spawn((
                Button,
                Hovered::default(),
                UiAction::Cell(p),
                Point(p),
                Node { justify_content: JustifyContent::Center, align_items: AlignItems::Center, border_radius: BorderRadius::all(px(6)), ..default() },
                BackgroundColor(HOLE),
                ChildOf(grid),
                children![
                    // Territory estimate: a small square tinted towards the likely owner.
                    (
                        Owner(p),
                        Pickable::IGNORE,
                        Node { width: px(8), height: px(8), position_type: PositionType::Absolute, border_radius: BorderRadius::all(px(2)), ..default() },
                        BackgroundColor(Color::NONE)
                    ),
                    (
                        Stone(p),
                        Pickable::IGNORE,
                        Node {
                            width: Val::Percent(86.0),
                            height: Val::Percent(86.0),
                            border: UiRect::all(px(2)),
                            border_radius: BorderRadius::MAX,
                            position_type: PositionType::Absolute,
                            ..default()
                        },
                        BackgroundColor(Color::NONE),
                        BorderColor::all(Color::NONE)
                    ),
                    (mono("", 9.0, MUTED), PointEval(p)),
                ],
            ));
        }
    }
    fn short_label(before: &Self, m: u16) -> String {
        point_name(before.size, m)
    }
}

fn pill_button(action: UiAction) -> impl Bundle {
    (Button, Hovered::default(), action, Node { padding: UiRect::axes(px(14), px(7)), border_radius: BorderRadius::MAX, ..default() }, BackgroundColor(BUTTON))
}

#[derive(Component)]
struct Point(u16);
#[derive(Component)]
struct Stone(u16);
#[derive(Component)]
struct Owner(u16);
#[derive(Component)]
struct PointEval(u16);
#[derive(Component)]
struct BoardGrid;
#[derive(Component)]
struct SizeLabel;
#[derive(Component)]
struct Caption;

/// Ownership estimate for the shown position, computed off the main thread.
type Ownership = Arc<Mutex<Option<(u64, Vec<f32>)>>>;

#[derive(Resource, Default)]
struct Territory {
    requested: Option<u64>,
    result: Ownership,
}

fn refresh_territory(m: Res<Match<Board>>, mut t: ResMut<Territory>) {
    let b = *m.shown();
    let key = b.hash() ^ b.size as u64;
    if t.requested == Some(key) {
        return;
    }
    t.requested = Some(key);
    let out = t.result.clone();
    std::thread::spawn(move || {
        let _task = crate::diagnostics::TaskGuard::new();
        let own = ownership(&b, if b.size == 9 { 300 } else { 120 }, key);
        *out.lock().unwrap_or_else(|e| e.into_inner()) = Some((key, own));
    });
}

#[allow(clippy::too_many_arguments)]
fn on_action(
    ev: On<Activate>,
    actions: Query<&UiAction>,
    mut m: ResMut<Match<Board>>,
    worker: Res<Worker<Board>>,
    settings: Res<Settings>,
    mut stats: ResMut<SessionStats<Board>>,
    sfx: Res<crate::sound::Sfx>,
    state: Res<State<AppState>>,
) {
    if *state.get() != AppState::Go {
        return;
    }
    let human = m.human_to_move();
    match actions.get(ev.entity) {
        Ok(&UiAction::Cell(p)) if human => {
            if !m.board.is_legal(p) {
                sfx.play(audio::Sound::Error);
                return;
            }
            let ms = m.turn_started.elapsed().as_millis() as u64;
            commit_move(&mut m, &worker, p, ms, None);
        }
        Ok(UiAction::Pass) if human => {
            let ms = m.turn_started.elapsed().as_millis() as u64;
            commit_move(&mut m, &worker, PASS, ms, None);
        }
        Ok(UiAction::CycleGoSize) => {
            let next = match SIZE.load(Ordering::Relaxed) {
                9 => 13,
                13 => 19,
                _ => 9,
            };
            SIZE.store(next, Ordering::Relaxed);
            reset(&mut m, &settings, &mut stats);
        }
        _ => {}
    }
}

#[allow(clippy::type_complexity, clippy::too_many_arguments)]
fn update_board(
    m: Res<Match<Board>>,
    settings: Res<Settings>,
    territory: Res<Territory>,
    mut grid: Query<&mut Node, (With<BoardGrid>, Without<Point>)>,
    mut points: Query<(&Point, &Hovered, &mut Node, &mut BackgroundColor), (Without<BoardGrid>, Without<Stone>, Without<Owner>)>,
    mut stones: Query<(&Stone, &mut BackgroundColor, &mut BorderColor), (Without<Point>, Without<Owner>)>,
    mut owners: Query<(&Owner, &mut BackgroundColor), (Without<Point>, Without<Stone>)>,
    mut evals: Query<(&PointEval, &mut Text, &mut TextColor), (Without<SizeLabel>, Without<Caption>)>,
    mut size_label: Query<&mut Text, (With<SizeLabel>, Without<PointEval>, Without<Caption>)>,
    mut caption: Query<&mut Text, (With<Caption>, Without<PointEval>, Without<SizeLabel>)>,
) {
    let b = *m.shown();
    let n = b.size as usize;
    let cell = (BOARD_PX - 2.0 * (n as f32 - 1.0)) / n as f32;
    if let Ok(mut g) = grid.single_mut() {
        let cols: Vec<RepeatedGridTrack> = vec![RepeatedGridTrack::px(n as u16, cell)];
        if g.grid_template_columns != cols {
            g.grid_template_columns = cols.clone();
            g.grid_template_rows = cols;
        }
    }
    let can_play = m.view.is_none() && m.human_to_move();
    let last = m.last_move().filter(|&l| l != PASS);
    let paused = match m.phase {
        Phase::AiPaused { mv, .. } if m.view.is_none() => Some(mv),
        _ => None,
    };
    // Points are laid out MAX x MAX; only the first n x n (re-indexed) are shown.
    let idx = |p: u16| -> Option<u16> {
        let (r, c) = (p as usize / MAX, p as usize % MAX);
        (r < n && c < n).then_some((r * n + c) as u16)
    };
    let key = b.hash() ^ b.size as u64;
    let own = territory.result.lock().ok().and_then(|g| g.as_ref().filter(|(k, _)| *k == key).map(|(_, o)| o.clone()));
    let dead = if b.is_over() { b.final_score().2 } else { Vec::new() };
    for (pt, hovered, mut node, mut bg) in &mut points {
        let Some(q) = idx(pt.0) else {
            node.display = Display::None;
            continue;
        };
        node.display = Display::Flex;
        bg.0 = if paused == Some(q) {
            Color::WHITE.with_alpha(0.14)
        } else if can_play && hovered.get() && b.is_legal(q) {
            BUTTON_HOVER.mix(&Color::WHITE, 0.12)
        } else {
            HOLE
        };
    }
    for (s, mut bg, mut border) in &mut stones {
        let Some(q) = idx(s.0) else { continue };
        let c = b.stone(q).map(|seat| seat_color(&m, seat));
        bg.0 = c.map_or(Color::NONE, |c| if dead.contains(&q) { c.with_alpha(0.3) } else { c });
        *border = BorderColor::all(if last == Some(q) { RED } else { Color::NONE });
    }
    for (o, mut bg) in &mut owners {
        let Some(q) = idx(o.0) else { continue };
        bg.0 = match &own {
            Some(own) if b.stone(q).is_none() && own[q as usize].abs() > 0.3 => {
                let seat = if own[q as usize] > 0.0 { Seat::First } else { Seat::Second };
                seat_color(&m, seat).with_alpha(own[q as usize].abs() * 0.8)
            }
            _ => Color::NONE,
        };
    }
    let cands = board_candidates(&m, &settings);
    for (pe, mut t, mut color) in &mut evals {
        t.0.clear();
        let Some(q) = idx(pe.0) else { continue };
        if b.stone(q).is_some() || n > 9 {
            continue; // labels only fit on 9x9; larger boards show them in the AI panel
        }
        if let Some((rank, c)) = cands.and_then(|cs| cs.iter().enumerate().find(|(_, c)| c.action_id == q as u32)) {
            t.0 = format!("{:.0}", c.outcome.value * 100.0);
            color.0 = if rank == 0 { TEXT } else { FAINT };
        }
    }
    if let Ok(mut t) = size_label.single_mut() {
        let next = SIZE.load(Ordering::Relaxed);
        let s = if next as usize == n { format!("{n}x{n}") } else { format!("{n}x{n} / next {next}x{next}") };
        if t.0 != s {
            t.0 = s;
        }
    }
    if let Ok(mut t) = caption.single_mut() {
        let s = if b.is_over() {
            let (bs, ws, dead) = b.final_score();
            format!("Black {bs:.1}  White {ws:.1} (komi {:.1}, {} dead)", go::KOMI, dead.len())
        } else {
            format!("Captures B {} W {}  /  territory from playouts", b.captures(Seat::First), b.captures(Seat::Second))
        };
        if t.0 != s {
            t.0 = s;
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
    if rec.mv == PASS {
        sfx.play(Sound::Notify);
        return;
    }
    let n = rec.before.size as u16;
    let pan = ((rec.mv % n) as f32 / (n - 1) as f32 - 0.5) * 0.9;
    sfx.send(Play::new(Sound::PiecePlace).pan(pan).pitch(1.05));
    let seat = rec.before.to_move();
    let caught = m.board.captures(seat).saturating_sub(rec.before.captures(seat));
    for k in 0..caught.min(5) {
        sfx.send(Play::new(Sound::PieceCapture).pan(pan).gain(0.6).after(0.08 + k as f32 * 0.06));
    }
}
