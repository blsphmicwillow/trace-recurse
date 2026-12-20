//! Shared screen for turn-based games (Connect Four, chess): background AI search with live
//! thinking display, per-move classification, live player statistics, taunts and
//! move-by-move replay. Each game supplies its rules, analysis and board widget through
//! [`TurnGame`].

use crate::AppState;
use crate::history_ui::{self, HistoryEntry, HistoryRoot, Nav, history_panel};
use crate::theme::*;
use baseline_ai::{Limits, SearchGame, Searcher};
use bevy::prelude::*;
use bevy::ui_widgets::Activate;
use game_core::analysis::{
    BehaviouralObservation, CandidateAction, MoveAnalysis, MoveClass, SearchProgress,
};
use game_core::stats::{Metric, MetricSnapshot, Unit};
use game_core::{Difficulty, Seat};
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::marker::PhantomData;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::Instant;

/// What a turn-based game provides to the shared screen.
pub trait TurnGame: SearchGame + Sync {
    const STATE: AppState;
    const TITLE: &'static str;
    const WIN_SCALE: f32;
    /// Behavioural features (observation name, display name) shown as percentage metrics.
    const FEATURES: &'static [(&'static str, &'static str)];
    /// Move tags starting with one of these are counted as recurring mistakes.
    const MISTAKE_PREFIXES: &'static [&'static str];
    /// Scripted opponent depth and move cap for the self-test.
    const SELFTEST_DEPTH: u32;
    const SELFTEST_MOVES: usize;

    fn new_game() -> Self;
    fn side(&self) -> Seat;
    fn limits(d: Difficulty) -> Limits;
    /// `history` holds the hash of every earlier position plus the current one (for
    /// repetition rules). `Some((winner, reason))` when the game is over.
    fn result(&self, history: &[u64]) -> Option<(Option<Seat>, &'static str)>;
    fn analyse(before: &Self, m: Self::Move, decision_ms: u64) -> (MoveAnalysis, Vec<BehaviouralObservation>);
    /// Spawn the board widget into `parent`. Its update systems belong to the game's plugin.
    fn spawn_board(commands: &mut Commands, parent: Entity);
    /// Compact label for the move-history cards.
    fn short_label(before: &Self, m: Self::Move) -> String {
        before.move_label(m)
    }
    /// The AI's move search. Alpha-beta by default; games with their own engine (Go's Monte
    /// Carlo tree search) override it.
    fn ai_search(board: &Self, limits: Limits, stop: &AtomicBool, on_progress: &mut dyn FnMut(&SearchProgress)) -> Option<baseline_ai::SearchOutcome<Self::Move>> {
        Searcher::<Self>::new(19).search(board, limits, stop, Self::WIN_SCALE, on_progress)
    }
    /// Optional rating line for the human from per-move centipawn losses.
    fn rating(_cpl: &[f32]) -> Option<String> {
        None
    }
}

pub struct TurnScreenPlugin<G>(PhantomData<G>);

impl<G> Default for TurnScreenPlugin<G> {
    fn default() -> Self {
        Self(PhantomData)
    }
}

impl<G: TurnGame> Plugin for TurnScreenPlugin<G> {
    fn build(&self, app: &mut App) {
        // Bounded: progress is dropped rather than queued when the UI falls behind.
        let (tx, rx) = mpsc::sync_channel(64);
        app.init_resource::<Settings>()
            .insert_resource(SessionStats::<G>::default())
            .insert_resource(Match::<G>::default())
            .insert_resource(Worker::<G> { tx, rx: Mutex::new(rx) })
            .add_systems(OnEnter(G::STATE), (reset_match::<G>, spawn_screen::<G>))
            .add_systems(OnExit(G::STATE), |m: Res<Match<G>>| m.stop.store(true, Ordering::Relaxed))
            .add_systems(
                Update,
                (
                    keyboard_nav::<G>,
                    receive_worker::<G>,
                    tick_taunt::<G>,
                    drive_turns::<G>,
                    update_panels::<G>,
                    update_controls::<G>,
                    rebuild_move_list::<G>,
                )
                    .chain()
                    .run_if(in_state(G::STATE)),
            )
            .add_systems(
                Update,
                self_test::<G>
                    .after(rebuild_move_list::<G>)
                    .run_if(in_state(G::STATE))
                    .run_if(resource_exists::<SelfTest>),
            )
            // Keep worker threads from blocking on a full channel while the screen is closed.
            .add_systems(Update, drain::<G>.run_if(not(in_state(G::STATE))))
            .add_systems(PostUpdate, crate::sound::turn_sounds::<G>.run_if(in_state(G::STATE)))
            .add_observer(on_action::<G>);
    }
}

// ---------------------------------------------------------------- state

/// Preferences shared by every turn-based game.
#[derive(Resource)]
pub struct Settings {
    pub difficulty: Difficulty,
    pub detailed: bool,
    pub pause_secs: f32,
    pub spoiler_free: bool,
    pub human_first: bool,
    pub taunts: bool,
    /// Dot-matrix hero digits; off = regular font.
    pub dot_digits: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            difficulty: Difficulty::Medium,
            detailed: true,
            pause_secs: 2.0,
            spoiler_free: false,
            human_first: true,
            taunts: true,
            dot_digits: true,
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
pub enum Phase<M> {
    Human,
    AiThinking,
    AiPaused { mv: M, remaining: f32 },
    Over,
}

/// One completed move with everything needed to replay and inspect it.
pub struct MoveRecord<G: TurnGame> {
    pub mv: G::Move,
    pub by_human: bool,
    pub before: G,
    pub decision_ms: u64,
    pub analysis: Option<MoveAnalysis>,
    /// The AI's final search report for its own moves.
    pub search: Option<SearchProgress>,
}

#[derive(Resource)]
pub struct Match<G: TurnGame> {
    pub game: u32,
    pub board: G,
    pub human: Seat,
    pub records: Vec<MoveRecord<G>>,
    pub phase: Phase<G::Move>,
    pub searching: bool,
    pub live: Option<SearchProgress>,
    pub stop: Arc<AtomicBool>,
    pub turn_started: Instant,
    /// `Some(i)`: reviewing move `i` (board shows the position before it).
    pub view: Option<usize>,
    /// Bumped whenever the move list must be redrawn.
    pub version: u64,
    /// Current AI taunt and seconds left on screen.
    pub taunt: Option<(game_core::taunt::Taunt, f32)>,
    /// A forced win is only bragged about once per game.
    pub taunted_forced_win: bool,
    /// Set when the game ends: winner and reason.
    pub result: Option<(Option<Seat>, &'static str)>,
}

impl<G: TurnGame> Default for Match<G> {
    fn default() -> Self {
        Self {
            game: 0,
            board: G::new_game(),
            human: Seat::First,
            records: Vec::new(),
            phase: Phase::Human,
            searching: false,
            live: None,
            stop: Arc::new(AtomicBool::new(false)),
            turn_started: Instant::now(),
            view: None,
            version: 0,
            taunt: None,
            taunted_forced_win: false,
            result: None,
        }
    }
}

impl<G: TurnGame> Match<G> {
    pub fn is_human(&self, seat: Seat) -> bool {
        seat == self.human
    }

    /// Spoiler-free mode hides evaluations of the live position until the game ends.
    pub fn hide_live(&self, s: &Settings) -> bool {
        s.spoiler_free && self.phase != Phase::Over
    }

    /// Position currently on the board widget (the reviewed one when replaying).
    pub fn shown(&self) -> &G {
        self.view.map_or(&self.board, |i| &self.records[i].before)
    }

    /// The move that led to the shown position, if any.
    pub fn last_move(&self) -> Option<G::Move> {
        match self.view {
            Some(i) => i.checked_sub(1).map(|j| self.records[j].mv),
            None => self.records.last().map(|r| r.mv),
        }
    }

    /// May the human move right now (live, their turn)?
    pub fn human_to_move(&self) -> bool {
        self.phase == Phase::Human && self.view.is_none()
    }
}

enum Msg<M> {
    Progress {
        game: u32,
        p: SearchProgress,
    },
    AiDone {
        game: u32,
        mv: M,
        p: SearchProgress,
    },
    Analysed {
        game: u32,
        index: usize,
        a: MoveAnalysis,
        obs: Vec<BehaviouralObservation>,
    },
}

#[derive(Resource)]
pub struct Worker<G: TurnGame> {
    tx: mpsc::SyncSender<Msg<G::Move>>,
    rx: Mutex<mpsc::Receiver<Msg<G::Move>>>,
}

/// Live statistics for one player: current match plus earlier matches this session.
struct PlayerStats {
    accuracy: Metric,
    decision: Metric,
    features: Vec<(&'static str, Metric)>,
    /// Centipawn losses this session (games that report them), for rating estimates.
    cpl: Vec<f32>,
    classes: [u32; 8],
    mistakes: BTreeMap<String, u32>,
}

impl PlayerStats {
    fn new(features: &[(&'static str, &'static str)]) -> Self {
        Self {
            accuracy: Metric::new("Decision accuracy", Unit::Percent),
            decision: Metric::new("Decision time", Unit::Millis),
            features: features.iter().map(|&(f, name)| (f, Metric::new(name, Unit::Percent))).collect(),
            cpl: Vec::new(),
            classes: [0; 8],
            mistakes: BTreeMap::new(),
        }
    }

    fn metrics(&self) -> impl Iterator<Item = &Metric> {
        [&self.accuracy, &self.decision].into_iter().chain(self.features.iter().map(|(_, m)| m))
    }

    fn record(&mut self, a: &MoveAnalysis, obs: &[BehaviouralObservation], mistake_prefixes: &[&str]) {
        self.accuracy.record(100.0 * (1.0 - a.loss));
        self.decision.record(a.decision_time_ms as f32);
        for o in obs {
            if o.feature == "centipawn_loss" {
                self.cpl.push(o.value);
            } else if let Some((_, m)) = self.features.iter_mut().find(|(f, _)| *f == o.feature) {
                m.record(o.value * 100.0);
            }
        }
        self.classes[a.class as usize] += 1;
        for t in &a.tags {
            if mistake_prefixes.iter().any(|p| t.starts_with(p)) {
                *self.mistakes.entry(t.clone()).or_default() += 1;
            }
        }
    }

    fn end_match(&mut self) {
        self.accuracy.end_match();
        self.decision.end_match();
        for (_, m) in &mut self.features {
            m.end_match();
        }
        self.classes = [0; 8];
        self.mistakes.clear();
    }
}

#[derive(Resource)]
pub struct SessionStats<G> {
    human: PlayerStats,
    ai: PlayerStats,
    matches: u32,
    _game: PhantomData<G>,
}

impl<G: TurnGame> Default for SessionStats<G> {
    fn default() -> Self {
        // The human's earlier matches come from the saved profile, so stats persist across launches.
        let mut human = PlayerStats::new(G::FEATURES);
        let seed = |m: &mut Metric, key: &str| {
            let a = crate::profile::agg(G::TITLE, key);
            m.history_sum = a.sum;
            m.history_n = a.n;
        };
        seed(&mut human.accuracy, "accuracy");
        seed(&mut human.decision, "decision_ms");
        for (f, m) in &mut human.features {
            seed(m, f);
        }
        Self { human, ai: PlayerStats::new(G::FEATURES), matches: 0, _game: PhantomData }
    }
}

// ---------------------------------------------------------------- markers

#[derive(Component)]
pub struct TauntText;

// ---------------------------------------------------------------- setup

fn reset_match<G: TurnGame>(mut m: ResMut<Match<G>>, settings: Res<Settings>, mut stats: ResMut<SessionStats<G>>) {
    reset(&mut m, &settings, &mut stats);
}

pub fn reset<G: TurnGame>(m: &mut Match<G>, settings: &Settings, stats: &mut SessionStats<G>) {
    m.stop.store(true, Ordering::Relaxed); // let any running search end quickly
    if !m.records.is_empty() {
        stats.human.end_match();
        stats.ai.end_match();
        stats.matches += 1;
    }
    let game = m.game + 1;
    let human = if settings.human_first {
        Seat::First
    } else {
        Seat::Second
    };
    *m = Match {
        game,
        human,
        phase: if human == Seat::First {
            Phase::Human
        } else {
            Phase::AiThinking
        },
        version: m.version + 1,
        ..default()
    };
}

fn spawn_screen<G: TurnGame>(mut commands: Commands) {
    let content = crate::screen_root(&mut commands, G::STATE);

    // ---- left: board card and history
    let left = commands
        .spawn((
            Node {
                flex_direction: FlexDirection::Column,
                row_gap: px(18),
                flex_grow: 1.0,
                min_width: px(0),
                min_height: px(0),
                ..default()
            },
            ChildOf(content),
        ))
        .id();
    let board_card = commands.spawn((card(), ChildOf(left))).id();
    commands
        .entity(board_card)
        .entry::<Node>()
        .and_modify(|mut n| n.flex_shrink = 0.0);
    commands.spawn((
        Node {
            align_items: AlignItems::Center,
            column_gap: px(10),
            ..default()
        },
        ChildOf(board_card),
        children![
            (
                mono(G::TITLE, 13.0, MUTED),
                Node {
                    flex_grow: 1.0,
                    ..default()
                }
            ),
            (button(UiAction::PlayNow, "Play now"), PlayNowButton),
            (button(UiAction::Live, "Back to live"), LiveButton),
            icon_button(UiAction::NewGame, icons::REFRESH),
        ],
    ));
    // Board row: taunt column | board | spacer of equal width (keeps the board centred).
    let board_row = commands
        .spawn((
            Node {
                align_items: AlignItems::FlexStart,
                ..default()
            },
            ChildOf(board_card),
        ))
        .id();
    let taunt_col = commands
        .spawn((
            Node {
                flex_grow: 1.0,
                flex_basis: px(0),
                padding: UiRect::right(px(20)),
                ..default()
            },
            ChildOf(board_row),
        ))
        .id();
    commands.spawn((
        TauntText,
        Node {
            display: Display::None,
            padding: UiRect::all(px(16)),
            column_gap: px(16),
            align_items: AlignItems::Center,
            flex_direction: FlexDirection::Column,
            row_gap: px(14),
            border_radius: BorderRadius::all(px(26)),
            ..default()
        },
        BackgroundColor(INSET),
        ChildOf(taunt_col),
        children![
            (Node::default(), Slot::TauntFace),
            (text("", 15.0, TEXT), TextSlot::Taunt)
        ],
    ));
    let board = commands.spawn((Node::default(), ChildOf(board_row))).id();
    commands.spawn((
        Node {
            flex_grow: 1.0,
            flex_basis: px(0),
            ..default()
        },
        ChildOf(board_row),
    ));
    G::spawn_board(&mut commands, board);
    let bottom = commands
        .spawn((
            Node {
                column_gap: px(18),
                flex_grow: 1.0,
                min_height: px(0),
                ..default()
            },
            ChildOf(left),
        ))
        .id();
    let history = commands.spawn((history_panel(), ChildOf(bottom))).id();
    commands
        .entity(history)
        .entry::<Node>()
        .and_modify(|mut n| {
            n.flex_grow = 1.0;
            n.flex_basis = px(0);
            n.min_height = px(0);
            n.overflow = Overflow::clip();
        });

    // ---- right: hero readout, taunt, cards, quick toggles
    let right = commands
        .spawn((
            Node {
                flex_direction: FlexDirection::Column,
                row_gap: px(16),
                width: px(540),
                flex_shrink: 0.0,
                min_height: px(0),
                ..default()
            },
            ChildOf(content),
        ))
        .id();
    commands.spawn((
        Node {
            flex_direction: FlexDirection::Column,
            row_gap: px(12),
            padding: UiRect::horizontal(px(6)),
            flex_shrink: 0.0,
            ..default()
        },
        ChildOf(right),
        children![
            (mono("", 15.0, INK), TextSlot::Status),
            (Node::default(), Slot::Hero),
            (
                Node {
                    column_gap: px(10),
                    align_items: AlignItems::Center,
                    ..default()
                },
                children![
                    (mono("", 12.0, INK), TextSlot::Confidence),
                    (Node::default(), Slot::ThinkPill)
                ],
            ),
        ],
    ));
    // The thinking card takes whatever height is left and scrolls inside.
    let thinking = commands.spawn(card()).id();
    commands
        .entity(thinking)
        .entry::<Node>()
        .and_modify(|mut n| {
            n.flex_grow = 1.0;
            n.min_height = px(0);
            n.overflow = Overflow::clip();
        });
    commands.entity(thinking).insert((
        ChildOf(right),
        children![
            card_header("AI thinking", Slot::AssessPill),
            (
                scroll_area(),
                children![
                    (
                        Node {
                            column_gap: px(8),
                            flex_shrink: 0.0,
                            ..default()
                        },
                        Slot::ThinkStats
                    ),
                    (
                        Node {
                            flex_direction: FlexDirection::Column,
                            row_gap: px(2),
                            flex_shrink: 0.0,
                            ..default()
                        },
                        Slot::ThinkList
                    ),
                    dotted(),
                    (text("", 13.0, MUTED), TextSlot::Selected),
                ],
            ),
        ],
    ));
    // Last move: the one light card, like the battery widget in the reference.
    commands.spawn((
        Node {
            flex_direction: FlexDirection::Column,
            padding: UiRect::all(px(20)),
            row_gap: px(6),
            border_radius: BorderRadius::all(px(26)),
            flex_shrink: 0.0,
            ..default()
        },
        BackgroundColor(CARD_LIGHT),
        ChildOf(right),
        children![
            (mono("", 12.0, FAINT), TextSlot::AssessTitle),
            (strong("", 24.0, INK), TextSlot::AssessClass),
            (
                text("", 13.0, Color::srgb(0.25, 0.25, 0.25)),
                TextSlot::AssessBody
            ),
        ],
    ));
    let behaviour = commands.spawn(card()).id();
    commands
        .entity(behaviour)
        .entry::<Node>()
        .and_modify(|mut n| {
            n.width = px(440);
            n.flex_shrink = 0.0;
            n.min_height = px(0);
            n.overflow = Overflow::clip();
        });
    commands.entity(behaviour).insert((
        ChildOf(bottom),
        children![
            card_header("Player behaviour", Slot::StatsPill),
            (scroll_area(), Slot::StatsBody),
        ],
    ));
    commands.spawn((
        Node {
            column_gap: px(2),
            justify_content: JustifyContent::SpaceBetween,
            flex_shrink: 0.0,
            ..default()
        },
        ChildOf(right),
        children![
            toggle(UiAction::CycleDifficulty, icons::BRAIN),
            toggle(UiAction::CyclePause, icons::TIMER),
            toggle(UiAction::ToggleSpoiler, icons::EYE_OFF),
            toggle(UiAction::ToggleStarter, icons::SWAP),
            toggle(UiAction::ToggleTaunts, icons::CHAT),
            toggle(UiAction::ToggleDotDigits, icons::DOTS),
        ],
    ));
}

/// Containers rebuilt from live data.
#[derive(Component, Clone, Copy, PartialEq, Eq)]
pub enum Slot {
    Hero,
    ThinkPill,
    ThinkStats,
    ThinkList,
    AssessPill,
    StatsPill,
    StatsBody,
    TauntFace,
}

/// Text nodes rewritten from live data.
#[derive(Component, Clone, Copy, PartialEq, Eq)]
pub enum TextSlot {
    Status,
    Confidence,
    Selected,
    AssessTitle,
    AssessClass,
    AssessBody,
    Taunt,
}

#[derive(Component)]
struct PlayNowButton;
#[derive(Component)]
struct LiveButton;
// ---------------------------------------------------------------- game flow

/// Play `mv` for the side to move, start its analysis and advance the phase.
pub fn commit_move<G: TurnGame>(
    m: &mut Match<G>,
    worker: &Worker<G>,
    mv: G::Move,
    decision_ms: u64,
    search: Option<SearchProgress>,
) {
    let before = m.board.clone();
    let by_human = m.is_human(before.side());
    m.board = before.after(mv);
    let index = m.records.len();
    m.records.push(MoveRecord {
        mv,
        by_human,
        before,
        decision_ms,
        analysis: None,
        search,
    });
    m.version += 1;

    // Assess the move off the main thread with a fixed-strength search.
    let (tx, game) = (worker.tx.clone(), m.game);
    let analysed = m.records[index].before.clone();
    std::thread::spawn(move || {
        let _task = crate::diagnostics::TaskGuard::new();
        let (a, obs) = G::analyse(&analysed, mv, decision_ms);
        let _ = tx.send(Msg::Analysed {
            game,
            index,
            a,
            obs,
        });
    });

    let history: Vec<u64> = m.records.iter().map(|r| r.before.hash()).chain([m.board.hash()]).collect();
    m.result = m.board.result(&history);
    m.phase = if m.result.is_some() {
        Phase::Over
    } else if m.is_human(m.board.side()) {
        m.turn_started = Instant::now();
        Phase::Human
    } else {
        Phase::AiThinking
    };
}

fn receive_worker<G: TurnGame>(
    mut m: ResMut<Match<G>>,
    worker: Res<Worker<G>>,
    settings: Res<Settings>,
    mut stats: ResMut<SessionStats<G>>,
) {
    let msgs: Vec<Msg<G::Move>> = worker
        .rx
        .lock()
        .expect("worker channel poisoned")
        .try_iter()
        .collect();
    for msg in msgs {
        match msg {
            Msg::Progress { game, p } if game == m.game => m.live = Some(p),
            // Only act on a result that is still legal in the current position.
            Msg::AiDone { game, mv, p } if game == m.game && is_legal(&m.board, mv) => {
                m.searching = false;
                m.live = Some(p.clone());
                if settings.detailed && settings.pause_secs > 0.0 {
                    m.phase = Phase::AiPaused {
                        mv,
                        remaining: settings.pause_secs,
                    };
                } else {
                    let ms = p.elapsed_ms;
                    commit_move(&mut m, &worker, mv, ms, Some(p));
                }
            }
            Msg::Analysed {
                game,
                index,
                a,
                obs,
            } if game == m.game => {
                if settings.taunts && !m.records[index].by_human {
                    let forced =
                        matches!(a.chosen, game_core::analysis::Evaluation::ForcedWin { .. });
                    if !(forced && m.taunted_forced_win)
                        && let Some(t) = game_core::taunt::taunt_for(&a, index as u32)
                    {
                        m.taunted_forced_win |= forced;
                        m.taunt = Some((t, 7.0));
                    }
                }
                let player = if m.records[index].by_human {
                    &mut stats.human
                } else {
                    &mut stats.ai
                };
                player.record(&a, &obs, G::MISTAKE_PREFIXES);
                if m.records[index].by_human {
                    crate::profile::observe(G::TITLE, "accuracy", 100.0 * (1.0 - a.loss));
                    crate::profile::observe(G::TITLE, "decision_ms", a.decision_time_ms as f32);
                    for o in obs.iter().filter(|o| G::FEATURES.iter().any(|(f, _)| *f == o.feature)) {
                        crate::profile::observe(G::TITLE, &o.feature, o.value * 100.0);
                    }
                }
                m.records[index].analysis = Some(a);
                m.version += 1;
            }
            _ => {} // stale message from a previous game
        }
    }
}

fn drain<G: TurnGame>(worker: Res<Worker<G>>) {
    worker.rx.lock().expect("worker channel poisoned").try_iter().for_each(drop);
}

fn tick_taunt<G: TurnGame>(mut m: ResMut<Match<G>>, time: Res<Time>) {
    if m.taunt.is_none() {
        return;
    }
    if let Some((_, left)) = &mut m.taunt {
        *left -= time.delta_secs();
        if *left <= 0.0 {
            m.taunt = None;
        }
    }
}

fn drive_turns<G: TurnGame>(
    mut m: ResMut<Match<G>>,
    worker: Res<Worker<G>>,
    settings: Res<Settings>,
    time: Res<Time>,
) {
    match m.phase {
        Phase::AiThinking if !m.searching => {
            m.searching = true;
            m.live = None;
            let (board, tx, stop, game) = (m.board.clone(), worker.tx.clone(), m.stop.clone(), m.game);
            let limits = G::limits(settings.difficulty);
            std::thread::spawn(move || {
                let _task = crate::diagnostics::TaskGuard::new();
                let progress_tx = tx.clone();
                let mut last_sent = Instant::now();
                let out = G::ai_search(&board, limits, &stop, &mut |p: &SearchProgress| {
                    // At most ~30 updates/s, but never skip a completed depth.
                    let depth_done = p.candidates_evaluated == p.candidates_total || p.finished;
                    if depth_done || last_sent.elapsed().as_millis() >= 33 {
                        last_sent = Instant::now();
                        let _ = progress_tx.try_send(Msg::Progress { game, p: p.clone() });
                    }
                });
                if let Some(out) = out {
                    crate::diagnostics::record_search(&out.progress);
                    let _ = tx.send(Msg::AiDone {
                        game,
                        mv: out.best,
                        p: out.progress,
                    });
                }
            });
        }
        Phase::AiPaused { mv, remaining } => {
            let remaining = remaining - time.delta_secs();
            if remaining <= 0.0 {
                let p = m.live.clone();
                let ms = p.as_ref().map_or(0, |p| p.elapsed_ms);
                commit_move(&mut m, &worker, mv, ms, p);
            } else {
                m.phase = Phase::AiPaused { mv, remaining };
            }
        }
        _ => {}
    }
}

fn on_action<G: TurnGame>(
    ev: On<Activate>,
    actions: Query<&UiAction>,
    state: Res<State<AppState>>,
    mut m: ResMut<Match<G>>,
    mut settings: ResMut<Settings>,
    mut stats: ResMut<SessionStats<G>>,
    worker: Res<Worker<G>>,
) {
    let Ok(&action) = actions.get(ev.entity) else {
        return;
    };
    if *state.get() != G::STATE {
        return;
    }
    match action {
        UiAction::NewGame => reset(&mut m, &settings, &mut stats),
        UiAction::CycleDifficulty => settings.difficulty = settings.difficulty.next(),
        // Instant -> 1 s -> 2 s -> 4 s analysis pause -> instant.
        UiAction::CyclePause => match (settings.detailed, settings.pause_secs as u32) {
            (false, _) => (settings.detailed, settings.pause_secs) = (true, 1.0),
            (true, 1) => settings.pause_secs = 2.0,
            (true, 2) => settings.pause_secs = 4.0,
            _ => settings.detailed = false,
        },
        UiAction::ToggleSpoiler => settings.spoiler_free = !settings.spoiler_free,
        UiAction::ToggleStarter => settings.human_first = !settings.human_first,
        UiAction::PlayNow => {
            if let Phase::AiPaused { mv, .. } = m.phase {
                let p = m.live.clone();
                let ms = p.as_ref().map_or(0, |p| p.elapsed_ms);
                commit_move(&mut m, &worker, mv, ms, p);
            }
        }
        UiAction::Inspect(i) => {
            m.view = Some(i);
            m.version += 1;
        }
        UiAction::HistoryNav(nav) => {
            let len = m.records.len();
            m.view = nav.apply(m.view, len);
            m.version += 1;
        }
        UiAction::ToggleTaunts => settings.taunts = !settings.taunts,
        UiAction::ToggleDotDigits => settings.dot_digits = !settings.dot_digits,
        UiAction::Live => {
            m.view = None;
            m.version += 1;
        }
        _ => {}
    }
}

// ---------------------------------------------------------------- rendering

fn is_legal<G: TurnGame>(board: &G, mv: G::Move) -> bool {
    let mut moves = Vec::new();
    board.legal_moves(&mut moves);
    moves.contains(&mv)
}

pub fn seat_color<G: TurnGame>(m: &Match<G>, seat: Seat) -> Color {
    if m.is_human(seat) { HUMAN } else { AI }
}

/// Estimated human win probability for the bar, with its label. `None` = nothing to show.
pub fn human_win_probability<G: TurnGame>(m: &Match<G>) -> Option<(f32, String)> {
    let from = |seat: Seat, e: &game_core::analysis::ConfidenceEstimate| {
        let v = if m.is_human(seat) {
            e.value
        } else {
            1.0 - e.value
        };
        let mut e = *e;
        e.value = v;
        (v, e.label())
    };
    if let Some(i) = m.view {
        let a = m.records[i].analysis.as_ref()?;
        return Some(from(a.mover, &a.win_prob_before));
    }
    if matches!(m.phase, Phase::AiThinking | Phase::AiPaused { .. })
        && let Some(best) = m.live.as_ref().and_then(|p| p.ranked.first())
    {
        return Some(from(m.board.side(), &best.outcome));
    }
    let a = m.records.iter().rev().find_map(|r| r.analysis.as_ref())?;
    Some(from(a.mover, &a.win_prob_after))
}

/// Candidates to draw on the board, from the acting side's point of view.
pub fn board_candidates<'a, G: TurnGame>(m: &'a Match<G>, s: &Settings) -> Option<&'a [CandidateAction]> {
    if let Some(i) = m.view {
        return m.records[i]
            .analysis
            .as_ref()
            .map(|a| a.alternatives.as_slice());
    }
    if m.hide_live(s) || !matches!(m.phase, Phase::AiThinking | Phase::AiPaused { .. }) {
        return None;
    }
    m.live
        .as_ref()
        .map(|p| p.ranked.as_slice())
        .filter(|r| !r.is_empty())
}

fn thousands(n: u64) -> String {
    let s = n.to_string();
    let mut out = String::new();
    for (i, ch) in s.chars().enumerate() {
        if i > 0 && (s.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

fn stat_block(label: &str, value: String) -> impl Bundle {
    (
        Node {
            flex_direction: FlexDirection::Column,
            flex_grow: 1.0,
            flex_basis: px(0),
            padding: UiRect::axes(px(12), px(10)),
            row_gap: px(2),
            border_radius: BorderRadius::all(px(14)),
            ..default()
        },
        BackgroundColor(INSET),
        children![
            mono(label.to_string(), 10.0, MUTED),
            strong(value, 17.0, TEXT)
        ],
    )
}

/// Fixed-width table cell so rows line up without a monospace font.
fn cell(width: f32, content: impl Bundle) -> impl Bundle {
    (
        Node {
            width: px(width),
            flex_shrink: 0.0,
            ..default()
        },
        children![content],
    )
}

fn candidate_row(commands: &mut Commands, parent: Entity, rank: usize, c: &CandidateAction) {
    let best = rank == 0;
    let line: Vec<String> = c
        .principal_variation
        .iter()
        .skip(1)
        .take(4)
        .cloned()
        .collect();
    commands.spawn((
        Node {
            padding: UiRect::axes(px(10), px(6)),
            align_items: AlignItems::Center,
            border_radius: BorderRadius::MAX,
            ..default()
        },
        BackgroundColor(if best { INSET } else { Color::NONE }),
        ChildOf(parent),
        children![
            cell(26.0, text(format!("{}", rank + 1), 12.0, FAINT)),
            cell(
                70.0,
                mono_cased(c.label.clone(), 13.0, if best { TEXT } else { MUTED })
            ),
            cell(
                86.0,
                text(c.evaluation.label(), 13.0, if best { TEXT } else { MUTED })
            ),
            cell(140.0, text(c.outcome.label(), 13.0, MUTED)),
            cell(
                40.0,
                text(format!("{:+}", c.opponent_model_bonus), 13.0, FAINT)
            ),
            mono_cased(line.join(" "), 11.0, FAINT),
        ],
    ));
}

fn list_header(commands: &mut Commands, parent: Entity) {
    commands.spawn((
        Node {
            padding: UiRect::axes(px(11), px(2)),
            ..default()
        },
        ChildOf(parent),
        children![
            cell(26.0, mono("#", 10.0, FAINT)),
            cell(70.0, mono("Move", 10.0, FAINT)),
            cell(86.0, mono("Eval", 10.0, FAINT)),
            cell(140.0, mono("AI win chance", 10.0, FAINT)),
            cell(40.0, mono("Model", 10.0, FAINT)),
            mono("Line", 10.0, FAINT),
        ],
    ));
}

fn set_pill(commands: &mut Commands, slot: Entity, label: &str, color: Color) {
    commands.entity(slot).despawn_children();
    commands.spawn((tag(label.to_string(), color), ChildOf(slot)));
}

/// Status next to the hero readout: red dot while the AI is busy.
fn set_indicator(commands: &mut Commands, slot: Entity, label: &str, busy: bool) {
    commands.entity(slot).despawn_children();
    if busy {
        commands.spawn((red_dot(), crate::anim::Pulse, ChildOf(slot)));
    }
    commands.spawn((
        mono(label.to_string(), 12.0, INK),
        Node {
            margin: UiRect::left(px(6)),
            ..default()
        },
        ChildOf(slot),
    ));
}

/// AI thinking card. Returns (confidence line, selected-action text).
fn rebuild_thinking<G: TurnGame>(
    commands: &mut Commands,
    slots: &SlotMap,
    m: &Match<G>,
    s: &Settings,
) -> (String, String) {
    let (status, busy) = match m.phase {
        Phase::AiThinking => ("AI thinking".to_string(), true),
        Phase::AiPaused { remaining, .. } => (format!("Playing in {remaining:.1}s"), true),
        _ => (String::new(), false),
    };
    set_indicator(commands, slots.think_pill, &status, busy);
    set_pill(commands, slots.assess_pill, s.difficulty.name(), MUTED);
    commands.entity(slots.think_stats).despawn_children();
    commands.entity(slots.think_list).despawn_children();
    let limits = G::limits(s.difficulty);
    // When replaying an AI move, show the search snapshot stored with it.
    // Reviewing a human move: there was no AI search for it, so show nothing stale.
    if let Some(i) = m.view
        && m.records[i].search.is_none()
    {
        return (
            "No AI search for this move".into(),
            "This move was played by you. The analysis card and the board show how it compared.".into(),
        );
    }
    let replay = m.view.and_then(|i| m.records[i].search.as_ref());
    let Some(p) = replay.or(m.live.as_ref()) else {
        commands.spawn((
            stat_block("Difficulty", s.difficulty.name().into()),
            ChildOf(slots.think_stats),
        ));
        let limit = limits
            .time_ms
            .map_or("no time limit".into(), |t| format!("{t} ms limit"));
        return (
            format!("Depth up to {} · {limit}", limits.max_depth),
            "No search yet.".into(),
        );
    };
    for (label, value) in [
        ("Depth", format!("{}/{}", p.depth, p.max_depth)),
        ("Positions", thousands(p.nodes)),
        ("Time", format!("{} ms", p.elapsed_ms)),
        (
            "Candidates",
            format!("{}/{}", p.candidates_evaluated, p.candidates_total),
        ),
    ] {
        commands.spawn((stat_block(label, value), ChildOf(slots.think_stats)));
    }
    let confidence = format!(
        "{} · move-quality confidence: {}",
        s.difficulty.name(),
        p.move_quality_confidence().label()
    );
    if m.hide_live(s) && m.phase != Phase::Human {
        return (
            confidence,
            "Evaluations are hidden in spoiler-free mode until the game ends.".into(),
        );
    }
    if p.ranked.is_empty() {
        return (confidence, "First iteration in progress…".into());
    }
    list_header(commands, slots.think_list);
    for (rank, c) in p.ranked.iter().take(4).enumerate() {
        candidate_row(commands, slots.think_list, rank, c);
    }
    let best = &p.ranked[0];
    let selected = if !p.finished {
        "Searching…".to_string()
    } else {
        let reason = match p.ranked.get(1) {
            Some(r) if best.evaluation.is_proven() => {
                format!(
                    "the search proved {} (next best {}: {})",
                    best.evaluation.label(),
                    r.label,
                    r.evaluation.label()
                )
            }
            Some(r) => format!(
                "highest search value {} vs {} for {}, unchanged for {} iteration(s)",
                best.evaluation.label(),
                r.evaluation.label(),
                r.label,
                p.stable_iterations
            ),
            None => "it is the only legal move".into(),
        };
        format!(
            "{}: {reason}. Expected reply {}.",
            best.label,
            best.predicted_reply.as_deref().unwrap_or("none")
        )
    };
    (confidence, selected)
}

fn metric_row(commands: &mut Commands, parent: Entity, s: &MetricSnapshot) {
    let fmt = |v: f32| match s.unit {
        Unit::Percent => format!("{v:.0}%"),
        Unit::Millis => format!("{:.1}s", v / 1000.0),
    };
    let opt = |v: Option<f32>| v.map_or("-".into(), fmt);
    let se = s
        .std_error
        .map_or(String::new(), |e| format!(" ±{}", fmt(e)));
    let low = if s.insufficient() { " · low data" } else { "" };
    let caption = format!("avg {}{se} · n={}{low}", opt(s.match_mean), s.observations);
    let row = commands
        .spawn((
            Node {
                flex_direction: FlexDirection::Column,
                row_gap: px(4),
                ..default()
            },
            ChildOf(parent),
        ))
        .id();
    commands.spawn((
        Node {
            justify_content: JustifyContent::SpaceBetween,
            ..default()
        },
        ChildOf(row),
        children![
            (
                text(s.name.clone(), 14.0, TEXT),
                Node {
                    flex_grow: 1.0,
                    ..default()
                }
            ),
            (
                text(caption, 11.0, FAINT),
                Node {
                    margin: UiRect::right(px(12)),
                    ..default()
                }
            ),
            strong(opt(s.current), 14.0, TEXT),
        ],
    ));
    if s.unit == Unit::Percent {
        let fill = s.match_mean.unwrap_or(0.0).clamp(0.0, 100.0);
        commands.spawn((
            Node {
                height: px(6),
                border_radius: BorderRadius::MAX,
                overflow: Overflow::clip(),
                ..default()
            },
            BackgroundColor(INSET),
            ChildOf(row),
            children![(
                Node {
                    width: percent(fill),
                    height: percent(100),
                    border_radius: BorderRadius::MAX,
                    ..default()
                },
                BackgroundColor(if s.insufficient() { FAINT } else { TEXT }),
            )],
        ));
    }
}

fn class_chips(commands: &mut Commands, parent: Entity, label: &str, p: &PlayerStats) {
    let row = commands
        .spawn((
            Node {
                column_gap: px(6),
                row_gap: px(6),
                flex_wrap: FlexWrap::Wrap,
                align_items: AlignItems::Center,
                ..default()
            },
            ChildOf(parent),
        ))
        .id();
    commands.spawn((mono(label.to_string(), 11.0, MUTED), ChildOf(row)));
    for c in MoveClass::ALL {
        let n = p.classes[c as usize];
        if n > 0 {
            commands.spawn((
                tag(format!("{} {n}", c.name()), class_color(c)),
                ChildOf(row),
            ));
        }
    }
}

fn rebuild_stats<G: TurnGame>(commands: &mut Commands, slots: &SlotMap, st: &SessionStats<G>) {
    commands.entity(slots.stats_body).despawn_children();
    let body = slots.stats_body;
    set_pill(commands, slots.stats_pill, &format!("{} earlier", st.matches), MUTED);
    if let Some(rating) = G::rating(&st.human.cpl) {
        commands.spawn((
            Node { flex_direction: FlexDirection::Column, row_gap: px(2), flex_shrink: 0.0, ..default() },
            ChildOf(body),
            children![mono("Estimated rating", 11.0, MUTED), text(rating, 14.0, TEXT)],
        ));
    }
    for metric in st.human.metrics() {
        metric_row(commands, body, &metric.snapshot());
    }
    class_chips(commands, body, "Your moves", &st.human);
    if !st.human.mistakes.is_empty() {
        let list: Vec<String> = st
            .human
            .mistakes
            .iter()
            .map(|(k, v)| format!("{k} ×{v}"))
            .collect();
        commands.spawn((
            text(format!("Recurring: {}", list.join(" · ")), 12.0, MUTED),
            ChildOf(body),
        ));
    }
    commands.spawn((dotted(), ChildOf(body)));
    metric_row(commands, body, &st.ai.accuracy.snapshot());
    class_chips(commands, body, "AI moves", &st.ai);
}

struct SlotMap {
    think_pill: Entity,
    think_stats: Entity,
    think_list: Entity,
    assess_pill: Entity,
    stats_pill: Entity,
    stats_body: Entity,
    taunt_face: Entity,
    hero: Entity,
}

impl SlotMap {
    fn from_query(q: &Query<(Entity, &Slot)>) -> Option<Self> {
        let find = |want: Slot| q.iter().find(|(_, s)| **s == want).map(|(e, _)| e);
        Some(Self {
            think_pill: find(Slot::ThinkPill)?,
            think_stats: find(Slot::ThinkStats)?,
            think_list: find(Slot::ThinkList)?,
            assess_pill: find(Slot::AssessPill)?,
            stats_pill: find(Slot::StatsPill)?,
            stats_body: find(Slot::StatsBody)?,
            taunt_face: find(Slot::TauntFace)?,
            hero: find(Slot::Hero)?,
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn update_panels<G: TurnGame>(
    mut commands: Commands,
    m: Res<Match<G>>,
    settings: Res<Settings>,
    stats: Res<SessionStats<G>>,
    slots: Query<(Entity, &Slot)>,
    mut texts: Query<(&TextSlot, &mut Text, &mut TextColor)>,
    mut taunt: Query<&mut Node, With<TauntText>>,
    mut last_stats: Local<u64>,
    mut last_mood: Local<Option<game_core::taunt::Mood>>,
    mut last_hero: Local<String>,
) {
    if !(m.is_changed() || settings.is_changed() || stats.is_changed()) {
        return;
    }
    let Some(slots) = SlotMap::from_query(&slots) else {
        return;
    };
    let status = if let Some(i) = m.view {
        spaced(&format!("Move {} of {}", i + 1, m.records.len()))
    } else {
        match (m.phase, m.result) {
            (_, Some((Some(w), why))) if m.is_human(w) => format!("{}  /  {why}", spaced("You win")),
            (_, Some((Some(_), why))) => format!("{}  /  {why}", spaced("AI wins")),
            (_, Some((None, why))) => format!("{}  /  {why}", spaced("Draw")),
            (Phase::AiPaused { mv, .. }, _) => format!("{}   {}", spaced("AI plays"), m.board.move_label(mv)),
            (Phase::AiThinking, _) => spaced("AI turn"),
            _ => spaced("Your turn"),
        }
    };
    let (search_confidence, selected) = rebuild_thinking(&mut commands, &slots, &m, &settings);
    let selected = format!("{search_confidence}\n{selected}");
    let (title, _, body) = analysis_text(&m, &settings);
    let class = m
        .view
        .or_else(|| m.records.len().checked_sub(1))
        .and_then(|i| m.records[i].analysis.as_ref())
        .map_or(String::new(), |a| a.class.name().to_string());
    // Hero readout: your win chance in dot-matrix digits.
    let prob = if m.hide_live(&settings) && m.view.is_none() {
        None
    } else {
        human_win_probability(&m)
    };
    let hero = prob
        .as_ref()
        .map_or("--".to_string(), |(p, _)| format!("{:.0}%", p * 100.0));
    let confidence = match &prob {
        Some((_, label)) if label.contains("proven") => "your win chance / proven".to_string(),
        Some(_) => "your win chance / estimate".to_string(),
        None if m.hide_live(&settings) => "win chance hidden / no spoilers".to_string(),
        None => "win chance / no data yet".to_string(),
    };
    let hero_key = format!("{hero}{}", settings.dot_digits);
    if *last_hero != hero_key {
        *last_hero = hero_key;
        commands.entity(slots.hero).despawn_children();
        if settings.dot_digits {
            spawn_dots(&mut commands, slots.hero, &hero, 11.0, TEXT);
        } else {
            commands.spawn((strong(hero, 84.0, TEXT), ChildOf(slots.hero)));
        }
    }
    // Stats rows only change when an analysis lands or the match resets.
    let stats_key = m.version ^ ((stats.matches as u64) << 40) ^ u64::from(settings.spoiler_free);
    if *last_stats != stats_key || stats.is_changed() {
        *last_stats = stats_key;
        rebuild_stats(&mut commands, &slots, &stats);
    }
    for (slot, mut t, mut c) in &mut texts {
        match slot {
            TextSlot::Status => t.0 = status.clone(),
            TextSlot::Confidence => t.0 = confidence.to_uppercase(),
            TextSlot::Selected => t.0 = selected.clone(),
            TextSlot::AssessTitle => t.0 = title.clone(),
            TextSlot::AssessClass => {
                t.0 = class.clone();
                c.0 = if class == "Mistake" || class == "Blunder" {
                    RED
                } else {
                    INK
                };
            }
            TextSlot::AssessBody => t.0 = body.clone(),
            TextSlot::Taunt => {
                if let Some((taunt, _)) = &m.taunt {
                    t.0 = taunt.text.clone();
                }
            }
        }
    }
    let mood = m.taunt.as_ref().map(|(t, _)| t.mood);
    if *last_mood != mood {
        *last_mood = mood;
        commands.entity(slots.taunt_face).despawn_children();
        if let Some(mood) = mood {
            crate::pixel_face::spawn_face(&mut commands, slots.taunt_face, mood, 4.0, TEXT);
        }
    }
    if let Ok(mut node) = taunt.single_mut() {
        node.display = if m.taunt.is_some() {
            Display::Flex
        } else {
            Display::None
        };
    }
}

fn analysis_text<G: TurnGame>(m: &Match<G>, s: &Settings) -> (String, Color, String) {
    let index = m.view.or_else(|| m.records.len().checked_sub(1));
    let Some(i) = index else {
        return (
            "NO MOVES YET".into(),
            MUTED,
            "Every move by you and the AI is assessed here.".into(),
        );
    };
    let r = &m.records[i];
    let who = if r.by_human { "You" } else { "AI" };
    let Some(a) = &r.analysis else {
        return (
            format!("MOVE {} / {} / {} / ANALYSING", i + 1, who.to_uppercase(), r.before.move_label(r.mv)),
            MUTED,
            String::new(),
        );
    };
    let header = format!("LAST MOVE / {} / {}", who.to_uppercase(), a.action_label);
    let mut body = String::new();
    let _ = writeln!(body, "{}", a.explanation.summary);
    let _ = write!(
        body,
        "Best {} ({}) · played {} · lost {:.1} pts · depth {} · {:.1}s",
        a.best_label,
        a.best.label(),
        a.chosen.label(),
        a.loss * 100.0,
        a.analysis_depth,
        r.decision_ms as f32 / 1000.0
    );
    for t in a.tags.iter().take(3) {
        let _ = write!(body, "\n{t}");
    }
    let _ = s;
    (header, class_color(a.class), body)
}

#[allow(clippy::type_complexity)]
fn update_controls<G: TurnGame>(
    m: Res<Match<G>>,
    settings: Res<Settings>,
    mut captions: Query<(&ToggleCaption, &mut Text)>,
    mut toggles: Query<(&UiAction, &Children, &mut BackgroundColor), With<Toggle>>,
    mut icon_colors: Query<&mut TextColor, Without<ToggleCaption>>,
    mut play_now: Query<&mut Node, (With<PlayNowButton>, Without<LiveButton>)>,
    mut live: Query<&mut Node, (With<LiveButton>, Without<PlayNowButton>)>,
) {
    if m.is_changed()
        && let (Ok(mut a), Ok(mut b)) = (play_now.single_mut(), live.single_mut())
    {
        a.display = if matches!(m.phase, Phase::AiPaused { .. }) && m.view.is_none() {
            Display::Flex
        } else {
            Display::None
        };
        b.display = if m.view.is_some() {
            Display::Flex
        } else {
            Display::None
        };
    }
    if !settings.is_changed() {
        return;
    }
    for (cap, mut t) in &mut captions {
        t.0 = match cap.0 {
            UiAction::CycleDifficulty => settings.difficulty.name().to_uppercase(),
            UiAction::CyclePause if settings.detailed => {
                format!("PAUSE {:.0}S", settings.pause_secs)
            }
            UiAction::CyclePause => "INSTANT".into(),
            UiAction::ToggleSpoiler => "NO SPOILERS".into(),
            UiAction::ToggleStarter => if settings.human_first {
                "YOU START"
            } else {
                "AI STARTS"
            }
            .into(),
            UiAction::ToggleTaunts => "TAUNTS".into(),
            UiAction::ToggleDotDigits => "DOT DIGITS".into(),
            _ => continue,
        };
    }
    for (action, children, mut bg) in &mut toggles {
        let on = match action {
            UiAction::CycleDifficulty => settings.difficulty != Difficulty::Easy,
            UiAction::CyclePause => settings.detailed,
            UiAction::ToggleSpoiler => settings.spoiler_free,
            UiAction::ToggleStarter => settings.human_first,
            UiAction::ToggleTaunts => settings.taunts,
            UiAction::ToggleDotDigits => settings.dot_digits,
            _ => continue,
        };
        if let Some(&child) = children.first()
            && let Ok(mut color) = icon_colors.get_mut(child)
        {
            paint_toggle(&mut bg, &mut color, on);
        }
    }
}

fn rebuild_move_list<G: TurnGame>(
    mut commands: Commands,
    m: Res<Match<G>>,
    settings: Res<Settings>,
    root: Query<Entity, With<HistoryRoot>>,
    mut scroll: Query<&mut ScrollPosition, With<HistoryRoot>>,
    mut last: Local<Option<(u32, u64)>>,
) {
    let key = (m.game, m.version);
    if *last == Some(key) {
        return;
    }
    let Ok(root) = root.single() else { return };
    *last = Some(key);
    let hide_newest = m.hide_live(&settings);
    let entries: Vec<HistoryEntry> = m
        .records
        .iter()
        .enumerate()
        .map(|(i, r)| {
            let a = r.analysis.as_ref();
            let human_win = a
                .filter(|_| !(hide_newest && i + 1 == m.records.len()))
                .map(|a| {
                    if m.is_human(a.mover) {
                        a.win_prob_after.value
                    } else {
                        1.0 - a.win_prob_after.value
                    }
                });
            HistoryEntry {
                label: G::short_label(&r.before, r.mv),
                by_human: r.by_human,
                class: a.map(|a| a.class),
                human_win,
            }
        })
        .collect();
    history_ui::rebuild(
        &mut commands,
        root,
        &entries,
        m.view,
        m.human == Seat::First,
    );
    // Follow the newest move while live (layout clamps to the real bottom).
    if m.view.is_none()
        && let Ok(mut pos) = scroll.single_mut()
    {
        pos.y = f32::MAX;
    }
}

fn keyboard_nav<G: TurnGame>(keys: Res<ButtonInput<KeyCode>>, mut m: ResMut<Match<G>>) {
    if let Some(nav) = Nav::from_keys(&keys) {
        let len = m.records.len();
        m.view = nav.apply(m.view, len);
        m.version += 1;
    }
}

// ---------------------------------------------------------------- self-test

/// Smoke test: a scripted player (depth-3 search) takes the human seat, and screenshots
/// are saved at key moments so rendering can be checked without manual clicking.
#[derive(Resource)]
pub struct SelfTest {
    pub dir: std::path::PathBuf,
    pub step: u32,
    pub timer: f32,
    taunt_shot: bool,
}

impl SelfTest {
    pub fn new(dir: std::path::PathBuf) -> Self {
        Self {
            dir,
            step: 0,
            timer: 0.0,
            taunt_shot: false,
        }
    }
}

fn self_test<G: TurnGame>(
    mut commands: Commands,
    mut t: ResMut<SelfTest>,
    mut m: ResMut<Match<G>>,
    worker: Res<Worker<G>>,
    time: Res<Time>,
    mut exit: MessageWriter<AppExit>,
) {
    use bevy::render::view::screenshot::{Screenshot, save_to_disk};
    t.timer += time.delta_secs();
    let dir = t.dir.clone();
    let mut shot = |name: &str| {
        let path = dir.join(name);
        info!("self-test screenshot {}", path.display());
        commands
            .spawn(Screenshot::primary_window())
            .observe(save_to_disk(path));
    };
    if m.taunt.is_some() && !t.taunt_shot {
        t.taunt_shot = true;
        shot("0-taunt.png");
    }
    match t.step {
        0 | 2
            if m.phase == Phase::Human
                && m.view.is_none()
                && m.turn_started.elapsed().as_millis() > 300 =>
        {
            let stop = AtomicBool::new(false);
            let limits = Limits { max_depth: G::SELFTEST_DEPTH, time_ms: None };
            let board = m.board.clone();
            if let Some(out) = Searcher::<G>::new(16).search(&board, limits, &stop, G::WIN_SCALE, |_| {}) {
                let ms = m.turn_started.elapsed().as_millis() as u64;
                commit_move(&mut m, &worker, out.best, ms, None);
            }
        }
        0 if m.records.len() >= 7 && matches!(m.phase, Phase::AiPaused { .. }) => {
            shot("1-ai-paused.png");
            t.step = 2;
        }
        0 | 2
            if (m.phase == Phase::Over || m.records.len() >= G::SELFTEST_MOVES)
                && m.records.iter().all(|r| r.analysis.is_some()) =>
        {
            t.step = 3;
            t.timer = 0.0;
        }
        3 if t.timer > 0.5 => {
            shot("2-end.png");
            m.view = Some(4);
            m.version += 1;
            t.step = 4;
            t.timer = 0.0;
        }
        4 if t.timer > 0.5 => {
            shot("3-review.png");
            t.step = 5;
            t.timer = 0.0;
        }
        5 if t.timer > 1.0 => {
            exit.write(AppExit::Success);
        }
        _ => {}
    }
}
