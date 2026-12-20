//! Shared screen for simultaneous-choice games (Rock Paper Scissors, Cipher, Equilibrium).
//! Each round the AI decides on a worker thread and publishes a commitment hash before the
//! human chooses; after the reveal both decisions are rated and the hash is verified.

use crate::AppState;
use crate::history_ui::{self, HistoryEntry, HistoryRoot, Nav, history_panel};
use crate::theme::*;
use crate::turn_screen::Settings;
use bevy::picking::hover::Hovered;
use bevy::prelude::*;
use bevy::ui_widgets::{Activate, Button};
use duel::cipher::{Cipher, CipherModel, SYMBOLS};
use duel::equilibrium::{EqModel, Equilibrium};
use duel::rps::{NAMES, Rps, RpsModel};
use duel::{Decision, Duel, Model, Rating, Rng, commit, decide, rate_ai, rate_human};
use game_core::Seat;
use game_core::analysis::{ConfidenceBasis, ConfidenceEstimate, ConfidenceKind};
use game_core::stats::{Metric, Unit};
use std::marker::PhantomData;
use std::sync::{Mutex, mpsc};

/// Per-game screen glue on top of the game rules.
pub trait DuelScreen: Duel {
    const STATE: AppState;
    const FEATURES: &'static [(&'static str, &'static str)];
    /// Clicking an option submits at once (no lock-in button).
    const SUBMIT_ON_PICK: bool;
    type Brain: Model<Self> + Default + Clone;
    fn new_match(rounds: u32) -> Self;
    fn default_draft(&self) -> Vec<u8>;
    fn draft_action(&self, draft: &[u8]) -> Option<Self::Action>;
    /// Apply a pick or an adjustment to the draft.
    fn edit(&self, draft: &mut Vec<u8>, action: UiAction);
    fn spawn_input(&self, commands: &mut Commands, parent: Entity, draft: &[u8]);
    /// Prediction bars (label, probability) for the human's next choice.
    fn prediction_bars(&self, brain: &Self::Brain) -> Vec<(String, f32)>;
    fn brain_notes(&self, brain: &Self::Brain) -> Vec<String>;
    /// The human's share of the score so far (for the hero and the history graph).
    fn human_share(&self) -> f32;
    fn short(&self, a: Self::Action) -> String;
    /// Self-test bot: a predictable draft for round `n`.
    fn bot_draft(&self, n: u32) -> Vec<u8>;
}

pub struct DuelPlugin<G>(PhantomData<G>);

impl<G> Default for DuelPlugin<G> {
    fn default() -> Self {
        DuelPlugin(PhantomData)
    }
}

impl<G: DuelScreen> Plugin for DuelPlugin<G> {
    fn build(&self, app: &mut App) {
        app.insert_resource(DuelMatch::<G>::new(20))
            .init_resource::<DuelView>()
            .add_systems(OnEnter(G::STATE), (spawn::<G>, crate::anim::spawn_screen_fade))
            .add_systems(Update, (poll::<G>, keys::<G>, rebuild::<G>, update_toggles::<G>).chain().run_if(in_state(G::STATE)))
            .add_systems(Update, self_test::<G>.run_if(in_state(G::STATE)).run_if(resource_exists::<crate::turn_screen::SelfTest>))
            .add_observer(on_action::<G>);
    }
}

#[derive(Resource)]
struct DuelView {
    show_prediction: bool,
}

impl Default for DuelView {
    fn default() -> Self {
        DuelView { show_prediction: true }
    }
}

enum Phase {
    Thinking,
    Choose,
    Reveal(f32),
    Over,
}

struct Round<G: Duel> {
    before: G,
    h: G::Action,
    a: G::Action,
    decision: Decision<G::Action>,
    you: Rating,
    ai: Rating,
    summary: String,
    share: f32,
}

#[derive(Resource)]
pub struct DuelMatch<G: DuelScreen> {
    g: G,
    brain: G::Brain,
    id: u32,
    phase: Phase,
    decision: Option<Decision<G::Action>>,
    rounds: Vec<Round<G>>,
    draft: Vec<u8>,
    version: u64,
    view: Option<usize>,
    rng: Rng,
    length: u32,
    accuracy: Metric,
    features: Vec<(&'static str, Metric)>,
    result: Option<(Option<Seat>, String)>,
    tx: mpsc::SyncSender<(u32, Decision<G::Action>)>,
    rx: Mutex<mpsc::Receiver<(u32, Decision<G::Action>)>>,
    thinking: bool,
}

impl<G: DuelScreen> DuelMatch<G> {
    fn new(length: u32) -> Self {
        let (tx, rx) = mpsc::sync_channel(4);
        let g = G::new_match(length);
        let seed = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(7, |d| d.as_nanos() as u64);
        let seeded = |m: &mut Metric, key: &str| {
            let a = crate::profile::agg(G::TITLE, key);
            m.history_sum = a.sum;
            m.history_n = a.n;
        };
        let mut accuracy = Metric::new("Decision accuracy", Unit::Percent);
        seeded(&mut accuracy, "accuracy");
        let features = G::FEATURES
            .iter()
            .map(|&(f, name)| {
                let mut m = Metric::new(name, Unit::Percent);
                seeded(&mut m, f);
                (f, m)
            })
            .collect();
        DuelMatch {
            draft: g.default_draft(),
            g,
            brain: G::Brain::default(),
            id: 0,
            phase: Phase::Thinking,
            decision: None,
            rounds: Vec::new(),
            version: 0,
            view: None,
            rng: Rng(seed),
            length,
            accuracy,
            features,
            result: None,
            tx,
            rx: Mutex::new(rx),
            thinking: false,
        }
    }
    fn restart(&mut self) {
        let id = self.id + 1;
        let (accuracy, features) = (std::mem::replace(&mut self.accuracy, Metric::new("", Unit::Percent)), std::mem::take(&mut self.features));
        let tx = self.tx.clone();
        let mut fresh = Self::new(self.length);
        fresh.accuracy = accuracy;
        fresh.features = features;
        fresh.accuracy.end_match();
        fresh.features.iter_mut().for_each(|(_, m)| m.end_match());
        // Keep the old channel so stale results from the previous match are ignored by id.
        fresh.tx = tx;
        std::mem::swap(&mut fresh.rx, &mut self.rx);
        fresh.id = id;
        fresh.version = self.version + 1;
        *self = fresh;
    }
    fn edge(&self) -> f32 {
        let (hits, n) = self.brain.hits();
        if n < 6 { 0.0 } else { hits as f32 / n as f32 - self.brain.chance(&self.g) }
    }
}

#[derive(Component)]
struct InputRoot;
#[derive(Component)]
struct HeroRoot;
#[derive(Component)]
struct PredRoot;
#[derive(Component)]
struct RoundRoot;
#[derive(Component)]
struct StatsRoot;
#[derive(Component)]
struct StatusText;
#[derive(Component)]
struct Slot;

fn spawn<G: DuelScreen>(mut commands: Commands, mut m: ResMut<DuelMatch<G>>) {
    m.version += 1;
    let content = crate::screen_root(&mut commands, G::STATE);
    let left =
        commands.spawn((Node { flex_direction: FlexDirection::Column, row_gap: px(20), flex_grow: 1.0, min_width: px(0), ..default() }, ChildOf(content))).id();
    let board = commands
        .spawn((
            card(),
            ChildOf(left),
            children![
                (
                    Node { justify_content: JustifyContent::SpaceBetween, align_items: AlignItems::Center, ..default() },
                    children![mono(G::TITLE, 13.0, MUTED), icon_button(UiAction::NewGame, icons::REFRESH)],
                ),
                (mono("", 12.0, MUTED), StatusText),
            ],
        ))
        .id();
    commands.entity(board).entry::<Node>().and_modify(|mut n| {
        n.flex_grow = 1.0;
        n.min_height = px(0);
    });
    commands.spawn((
        Node {
            flex_direction: FlexDirection::Column,
            row_gap: px(14),
            flex_grow: 1.0,
            justify_content: JustifyContent::Center,
            align_items: AlignItems::Center,
            ..default()
        },
        InputRoot,
        ChildOf(board),
    ));
    let bottom = commands.spawn((Node { column_gap: px(20), height: px(240), flex_shrink: 0.0, ..default() }, ChildOf(left))).id();
    let hist = commands.spawn((history_panel(), ChildOf(bottom))).id();
    commands.entity(hist).entry::<Node>().and_modify(|mut n| {
        n.flex_grow = 1.0;
        n.flex_basis = px(0);
    });
    commands.spawn((card(), StatsRoot, ChildOf(bottom))).entry::<Node>().and_modify(|mut n| {
        n.width = px(420);
    });

    let right =
        commands.spawn((Node { flex_direction: FlexDirection::Column, row_gap: px(18), width: px(520), flex_shrink: 0.0, ..default() }, ChildOf(content))).id();
    commands.spawn((Node { flex_direction: FlexDirection::Column, row_gap: px(10), min_height: px(150), ..default() }, HeroRoot, ChildOf(right)));
    commands.spawn((card(), PredRoot, ChildOf(right))).entry::<Node>().and_modify(|mut n| {
        n.flex_grow = 1.0;
        n.min_height = px(0);
    });
    commands.spawn((card(), RoundRoot, ChildOf(right))).entry::<Node>().and_modify(|mut n| {
        n.min_height = px(170);
    });
    let mut row = vec![toggle(UiAction::CycleDifficulty, icons::BRAIN), toggle(UiAction::ToggleAiView, icons::EYE_OFF)];
    if G::STATE == AppState::Rps {
        row.push(toggle(UiAction::CycleRounds, icons::TIMER));
    }
    let toggles = commands.spawn((Node { justify_content: JustifyContent::SpaceBetween, ..default() }, ChildOf(right))).id();
    for t in row {
        commands.spawn((t, ChildOf(toggles)));
    }
}

/// Start the AI's decision for the next round, and collect finished decisions.
fn poll<G: DuelScreen>(mut m: ResMut<DuelMatch<G>>, settings: Res<Settings>, time: Res<Time>, sfx: Res<crate::sound::Sfx>) {
    use audio::Sound;
    match m.phase {
        Phase::Thinking if !m.thinking => {
            m.thinking = true;
            // The model predicts from revealed rounds only; the human has not chosen yet.
            let q = m.brain.predict(&m.g);
            let (g, edge, d, tx, id, seed) = (m.g.clone(), m.edge(), settings.difficulty, m.tx.clone(), m.id, m.rng.next_u64());
            sfx.play(Sound::AiSearchStart);
            std::thread::spawn(move || {
                let _task = crate::diagnostics::TaskGuard::new();
                let dec = decide(&g, &q, edge, d, &mut Rng(seed));
                let _ = tx.send((id, dec));
            });
        }
        Phase::Reveal(t) => {
            let t = t - time.delta_secs();
            if t > 0.0 {
                m.phase = Phase::Reveal(t);
            } else if let Some((w, _)) = &m.result {
                sfx.play(match w {
                    Some(Seat::First) => Sound::Victory,
                    Some(Seat::Second) => Sound::Defeat,
                    None => Sound::Notify,
                });
                m.phase = Phase::Over;
                m.version += 1;
            } else {
                m.phase = Phase::Thinking;
                m.version += 1;
            }
        }
        _ => {}
    }
    let got: Vec<_> = m.rx.lock().map(|rx| rx.try_iter().collect()).unwrap_or_default();
    for (id, dec) in got {
        if id == m.id && matches!(m.phase, Phase::Thinking) {
            m.decision = Some(dec);
            m.thinking = false;
            m.phase = Phase::Choose;
            m.version += 1;
            sfx.play(Sound::AiSearchDone);
        }
    }
}

fn submit<G: DuelScreen>(m: &mut DuelMatch<G>, sfx: &crate::sound::Sfx) {
    let (Phase::Choose, Some(h), Some(dec)) = (&m.phase, m.g.draft_action(&m.draft), m.decision.take()) else { return };
    let before = m.g.clone();
    let you = rate_human(&before, h, &dec.mix);
    let ai = rate_ai(&before, dec.choice, h);
    let summary = m.g.play(h, dec.choice);
    m.brain.observe(&before, h, dec.choice);
    m.accuracy.record(100.0 * (1.0 - you.loss));
    crate::profile::observe(G::TITLE, "accuracy", 100.0 * (1.0 - you.loss));
    for (f, v) in m.brain.features() {
        if let Some((_, metric)) = m.features.iter_mut().find(|(k, _)| *k == f) {
            metric.record(v * 100.0);
            crate::profile::observe(G::TITLE, f, v * 100.0);
        }
    }
    sfx.send(audio::Play::new(audio::Sound::UiClick));
    sfx.send(audio::Play::new(crate::sound::class_sound(you.class)).after(0.25));
    let share = m.g.human_share();
    m.rounds.push(Round { before, h, a: dec.choice, decision: dec, you, ai, summary, share });
    m.result = m.g.result();
    m.draft = m.g.default_draft();
    m.view = None;
    m.phase = Phase::Reveal(1.2);
    m.version += 1;
}

#[allow(clippy::too_many_arguments)]
fn on_action<G: DuelScreen>(
    ev: On<Activate>,
    actions: Query<&UiAction>,
    state: Res<State<AppState>>,
    mut m: ResMut<DuelMatch<G>>,
    mut settings: ResMut<Settings>,
    mut view: ResMut<DuelView>,
    sfx: Res<crate::sound::Sfx>,
) {
    if *state.get() != G::STATE {
        return;
    }
    let Ok(&action) = actions.get(ev.entity) else { return };
    match action {
        UiAction::NewGame => {
            m.restart();
            sfx.send(audio::Play::new(audio::Sound::MatchStart).after(0.1));
        }
        UiAction::CycleDifficulty => settings.difficulty = settings.difficulty.next(),
        UiAction::ToggleAiView => view.show_prediction = !view.show_prediction,
        UiAction::CycleRounds => {
            m.length = match m.length {
                10 => 20,
                20 => 50,
                _ => 10,
            };
            m.restart();
        }
        UiAction::DuelPick(..) | UiAction::DuelAdjust(..) if matches!(m.phase, Phase::Choose) => {
            let g = m.g.clone();
            g.edit(&mut m.draft, action);
            m.version += 1;
            if G::SUBMIT_ON_PICK {
                submit(&mut m, &sfx);
            }
        }
        UiAction::DuelSubmit => submit(&mut m, &sfx),
        UiAction::HistoryNav(nav) => {
            m.view = nav.apply(m.view.map(|v| v * 2), m.rounds.len() * 2).map(|i| i / 2);
            m.version += 1;
        }
        UiAction::Inspect(i) => {
            m.view = (i / 2 < m.rounds.len()).then_some(i / 2);
            m.version += 1;
        }
        _ => {}
    }
}

fn keys<G: DuelScreen>(keys: Res<ButtonInput<KeyCode>>, mut m: ResMut<DuelMatch<G>>) {
    if let Some(nav) = Nav::from_keys(&keys) {
        m.view = nav.apply(m.view.map(|v| v * 2), m.rounds.len() * 2).map(|i| i / 2);
        m.version += 1;
    }
}

fn bar(label: String, p: f32, hi: bool) -> impl Bundle {
    (
        Node { flex_direction: FlexDirection::Column, row_gap: px(4), ..default() },
        children![
            (
                Node { justify_content: JustifyContent::SpaceBetween, ..default() },
                children![text(label, 13.0, if hi { TEXT } else { MUTED }), mono(format!("{:.0}%", p * 100.0), 12.0, if hi { TEXT } else { MUTED })],
            ),
            (
                Node { height: px(6), border_radius: BorderRadius::MAX, ..default() },
                BackgroundColor(INSET),
                children![(
                    Node { width: percent(p.clamp(0.0, 1.0) * 100.0), height: percent(100), border_radius: BorderRadius::MAX, ..default() },
                    BackgroundColor(if hi { TEXT } else { FAINT })
                )],
            ),
        ],
    )
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn rebuild<G: DuelScreen>(
    mut commands: Commands,
    m: Res<DuelMatch<G>>,
    view: Res<DuelView>,
    settings: Res<Settings>,
    mut last: Local<(u64, bool, u8)>,
    input: Query<Entity, With<InputRoot>>,
    hero: Query<Entity, With<HeroRoot>>,
    pred: Query<Entity, With<PredRoot>>,
    round: Query<Entity, With<RoundRoot>>,
    stats: Query<Entity, With<StatsRoot>>,
    history: Query<Entity, With<HistoryRoot>>,
    mut status: Query<&mut Text, With<StatusText>>,
) {
    let key = (m.version, view.show_prediction, settings.difficulty as u8);
    let fresh = !input.is_empty() && input.iter().next().is_some_and(|e| commands.get_entity(e).is_ok());
    if *last == key && fresh && !status.is_empty() && status.iter().next().is_some_and(|t| !t.0.is_empty()) {
        return;
    }
    *last = key;
    if let Ok(mut t) = status.single_mut() {
        t.0 = match (&m.phase, &m.result) {
            (Phase::Over, Some((w, why))) => format!(
                "{}  /  {why}",
                match w {
                    Some(Seat::First) => "YOU WIN",
                    Some(Seat::Second) => "AI WINS",
                    None => "DRAW",
                }
            ),
            (Phase::Thinking, _) => format!("{}  /  AI deciding...", m.g.score_line()),
            _ => m.g.score_line(),
        };
    }
    let shown = m.view.map(|i| &m.rounds[i]).or(m.rounds.last().filter(|_| matches!(m.phase, Phase::Reveal(_) | Phase::Over)));

    // Input area: the live choice, or the reviewed round's two choices.
    if let Ok(e) = input.single() {
        commands.entity(e).despawn_children();
        if let Some(r) = m.view.map(|i| &m.rounds[i]) {
            commands.spawn((strong(format!("Round {}", m.view.unwrap_or(0) + 1), 22.0, TEXT), ChildOf(e)));
            commands.spawn((text(format!("You {}  /  AI {}", r.before.label(r.h), r.before.label(r.a)), 16.0, MUTED), ChildOf(e)));
            commands.spawn((text(r.summary.clone(), 14.0, MUTED), ChildOf(e)));
        } else {
            m.g.spawn_input(&mut commands, e, &m.draft);
            let commit_line = match (&m.phase, &m.decision, m.rounds.last()) {
                (Phase::Choose, Some(d), _) => format!("AI COMMITTED  {}  /  hash of its choice and a secret, revealed after you choose", d.commitment()),
                (Phase::Reveal(_) | Phase::Over, _, Some(r)) => {
                    let ok = commit(r.a, r.decision.nonce) == r.decision.commitment();
                    format!("REVEALED  {}  /  hash {} {}", r.before.label(r.a), r.decision.commitment(), if ok { "verified" } else { "MISMATCH" })
                }
                _ => "AI DECIDING".into(),
            };
            commands.spawn((mono(commit_line, 11.0, MUTED), ChildOf(e)));
        }
    }

    if let Ok(e) = hero.single() {
        commands.entity(e).despawn_children();
        let label = m.view.map_or(format!("Round {}", m.g.round() + 1), |i| format!("Reviewing round {} of {}", i + 1, m.rounds.len()));
        commands.spawn((mono(spaced(&label), 13.0, INK), ChildOf(e)));
        let share = shown.map_or(m.g.human_share(), |r| r.share);
        let pct = format!("{:.0}%", share * 100.0);
        if settings.dot_digits {
            spawn_dots(&mut commands, e, &pct, 11.0, TEXT);
        } else {
            commands.spawn((strong(pct, 64.0, TEXT), ChildOf(e)));
        }
        commands.spawn((mono("YOUR SHARE OF THE SCORE", 11.0, INK), ChildOf(e)));
    }

    // What the AI believes about the human, before the human chooses.
    if let Ok(e) = pred.single() {
        commands.entity(e).despawn_children();
        commands.spawn((card_header("AI reads you", Slot), ChildOf(e)));
        let live = matches!(m.phase, Phase::Choose | Phase::Thinking) && m.view.is_none();
        if live && !view.show_prediction {
            commands.spawn((text("Prediction hidden until the reveal (eye toggle).", 13.0, MUTED), ChildOf(e)));
        } else {
            let bars = if live { m.g.prediction_bars(&m.brain) } else { Vec::new() };
            let top = bars.iter().map(|b| b.1).fold(0.0, f32::max);
            for (label, p) in bars {
                commands.spawn((bar(label, p, p == top), ChildOf(e)));
            }
            if let Some(r) = shown {
                commands.spawn((mono("AI MIX THIS ROUND (TOP 5)", 11.0, MUTED), ChildOf(e)));
                let mut mix = r.decision.mix.clone();
                mix.sort_by(|a, b| b.1.total_cmp(&a.1));
                for (a, p) in mix.into_iter().take(5) {
                    commands.spawn((bar(r.before.label(a), p, a == r.a), ChildOf(e)));
                }
                commands.spawn((text(format!("Trust in model {:.0}%; the rest is the equilibrium mix.", r.decision.trust * 100.0), 12.0, MUTED), ChildOf(e)));
            }
        }
        let (hits, n) = m.brain.hits();
        let conf = if n == 0 {
            "No rounds observed yet.".to_string()
        } else {
            let c = ConfidenceEstimate {
                kind: ConfidenceKind::BehaviouralPrediction,
                value: hits as f32 / n as f32,
                basis: ConfidenceBasis::Sampled { samples: n },
            };
            format!("Model hit rate {} over the last {n} rounds; chance is {:.0}%.", c.label(), m.brain.chance(&m.g) * 100.0)
        };
        commands.spawn((text(conf, 12.0, MUTED), ChildOf(e)));
        for note in m.g.brain_notes(&m.brain) {
            commands.spawn((text(note, 12.0, MUTED), ChildOf(e)));
        }
    }

    if let Ok(e) = round.single() {
        commands.entity(e).despawn_children();
        commands.spawn((card_header(if m.view.is_some() { "Reviewed round" } else { "Last round" }, Slot), ChildOf(e)));
        match m.view.map(|i| &m.rounds[i]).or(m.rounds.last()) {
            None => {
                commands.spawn((text("Each round both choices are rated: yours against the AI's actual mix, the AI's in hindsight.", 13.0, MUTED), ChildOf(e)));
            }
            Some(r) => {
                commands.spawn((
                    Node { column_gap: px(10), align_items: AlignItems::Center, ..default() },
                    ChildOf(e),
                    children![strong(r.you.class.name(), 24.0, class_color(r.you.class)), text(format!("you played {}", r.before.label(r.h)), 14.0, MUTED)],
                ));
                commands.spawn((
                    text(
                        format!(
                            "Personal value {:+.2} vs best {:+.2} ({}) against the AI's real mix. Objective value {:+.2} against equilibrium play.",
                            r.you.value, r.you.best_value, r.you.best_label, r.you.objective
                        ),
                        12.0,
                        MUTED,
                    ),
                    ChildOf(e),
                ));
                commands.spawn((
                    text(format!("AI: {} with {} (in hindsight, best was {}).", r.ai.class.name(), r.before.label(r.a), r.ai.best_label), 12.0, MUTED),
                    ChildOf(e),
                ));
            }
        }
    }

    if let Ok(e) = stats.single() {
        commands.entity(e).despawn_children();
        commands.spawn((card_header("Player behaviour", Slot), ChildOf(e)));
        for metric in std::iter::once(&m.accuracy).chain(m.features.iter().map(|(_, f)| f)) {
            let s = metric.snapshot();
            let value = s.match_mean.map_or("-".into(), |v| format!("{v:.0}%"));
            let earlier = s.history_mean.map_or(String::new(), |h| format!("  /  earlier {h:.0}% n={}", s.history_observations));
            let low = if s.insufficient() { " low data" } else { "" };
            commands.spawn((
                Node { justify_content: JustifyContent::SpaceBetween, ..default() },
                ChildOf(e),
                children![text(metric.name.clone(), 13.0, TEXT), mono(format!("{value}  n={}{low}{earlier}", s.observations), 10.0, MUTED)],
            ));
        }
    }

    if let Ok(e) = history.single() {
        let entries: Vec<HistoryEntry> = m
            .rounds
            .iter()
            .flat_map(|r| {
                [
                    HistoryEntry { label: r.before.short(r.h), by_human: true, class: Some(r.you.class), human_win: Some(r.share) },
                    HistoryEntry { label: r.before.short(r.a), by_human: false, class: Some(r.ai.class), human_win: Some(r.share) },
                ]
            })
            .collect();
        history_ui::rebuild(&mut commands, e, &entries, m.view.map(|v| v * 2), true);
    }
}

fn update_toggles<G: DuelScreen>(
    settings: Res<Settings>,
    view: Res<DuelView>,
    m: Res<DuelMatch<G>>,
    mut captions: Query<(&ToggleCaption, &mut Text)>,
    mut toggles: Query<(&UiAction, &Children, &mut BackgroundColor), With<Toggle>>,
    mut icon_colors: Query<&mut TextColor, Without<ToggleCaption>>,
) {
    for (cap, mut t) in &mut captions {
        let s = match cap.0 {
            UiAction::CycleDifficulty => settings.difficulty.name().to_uppercase(),
            UiAction::ToggleAiView => if view.show_prediction { "PREDICTION" } else { "HIDDEN" }.into(),
            UiAction::CycleRounds => format!("{} ROUNDS", m.length),
            _ => continue,
        };
        if t.0 != s {
            t.0 = s;
        }
    }
    for (action, children, mut bg) in &mut toggles {
        let on = match action {
            UiAction::CycleDifficulty => settings.difficulty != game_core::Difficulty::Easy,
            UiAction::ToggleAiView => view.show_prediction,
            UiAction::CycleRounds => true,
            _ => continue,
        };
        if let Some(&child) = children.first()
            && let Ok(mut color) = icon_colors.get_mut(child)
        {
            paint_toggle(&mut bg, &mut color, on);
        }
    }
}

fn self_test<G: DuelScreen>(
    mut commands: Commands,
    mut t: ResMut<crate::turn_screen::SelfTest>,
    mut m: ResMut<DuelMatch<G>>,
    sfx: Res<crate::sound::Sfx>,
    time: Res<Time>,
    mut exit: MessageWriter<AppExit>,
) {
    use bevy::render::view::screenshot::{Screenshot, save_to_disk};
    t.timer += time.delta_secs();
    let dir = t.dir.clone();
    let mut shot = |name: &str| {
        commands.spawn(Screenshot::primary_window()).observe(save_to_disk(dir.join(name)));
    };
    match t.step {
        0 | 2 if matches!(m.phase, Phase::Choose) && t.timer > 0.3 => {
            if t.step == 0 && m.rounds.len() == 4 {
                shot("1-choose.png");
                t.step = 1;
                t.timer = 0.0;
                return;
            }
            let n = m.g.round();
            m.draft = m.g.bot_draft(n);
            submit(&mut m, &sfx);
            t.timer = 0.0;
        }
        1 if t.timer > 0.5 => {
            t.step = 2;
        }
        0 | 2 if matches!(m.phase, Phase::Over) => {
            t.step = 3;
            t.timer = 0.0;
        }
        3 if t.timer > 0.5 => {
            shot("2-end.png");
            m.view = Some(2);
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

// ---------------------------------------------------------------- input widgets

fn choice_button(action: UiAction, selected: bool, w: f32, h: f32) -> impl Bundle {
    (
        Button,
        Hovered::default(),
        action,
        Node {
            width: px(w),
            height: px(h),
            flex_direction: FlexDirection::Column,
            row_gap: px(8),
            justify_content: JustifyContent::Center,
            align_items: AlignItems::Center,
            border_radius: BorderRadius::all(px(22)),
            border: UiRect::all(px(2)),
            ..default()
        },
        BackgroundColor(if selected { CARD_LIGHT } else { HOLE }),
        BorderColor::all(if selected { Color::WHITE } else { Color::NONE }),
    )
}

/// Cipher symbols drawn from plain shapes: circle, square, diamond, ring.
fn symbol(kind: u8, size: f32, color: Color) -> impl Bundle {
    let (radius, rot, filled) = match kind {
        0 => (BorderRadius::MAX, 0.0, true),
        1 => (BorderRadius::all(px(4)), 0.0, true),
        2 => (BorderRadius::all(px(4)), std::f32::consts::FRAC_PI_4, true),
        _ => (BorderRadius::MAX, 0.0, false),
    };
    (
        bevy::picking::Pickable::IGNORE,
        Node { width: px(size), height: px(size), border: UiRect::all(px(4)), border_radius: radius, ..default() },
        UiTransform { rotation: Rot2::radians(rot), ..default() },
        BackgroundColor(if filled { color } else { Color::NONE }),
        BorderColor::all(color),
    )
}

fn lock_in(enabled: bool) -> impl Bundle {
    (
        Button,
        Hovered::default(),
        UiAction::DuelSubmit,
        Node { padding: UiRect::axes(px(28), px(12)), border_radius: BorderRadius::MAX, ..default() },
        BackgroundColor(if enabled { Color::WHITE } else { HOLE }),
        children![mono("LOCK IN", 13.0, if enabled { CARD } else { FAINT })],
    )
}

impl DuelScreen for Rps {
    const STATE: AppState = AppState::Rps;
    const FEATURES: &'static [(&'static str, &'static str)] = &[("repeats_choice", "Repeats last choice"), ("switch_after_loss", "Switches after a loss")];
    const SUBMIT_ON_PICK: bool = true;
    type Brain = RpsModel;
    fn new_match(rounds: u32) -> Self {
        Rps::new(rounds)
    }
    fn default_draft(&self) -> Vec<u8> {
        vec![u8::MAX]
    }
    fn draft_action(&self, d: &[u8]) -> Option<u8> {
        d.first().copied().filter(|&x| x < 3)
    }
    fn edit(&self, d: &mut Vec<u8>, a: UiAction) {
        if let UiAction::DuelPick(_, v) = a {
            d[0] = v;
        }
    }
    fn spawn_input(&self, commands: &mut Commands, parent: Entity, _: &[u8]) {
        let row = commands.spawn((Node { column_gap: px(20), ..default() }, ChildOf(parent))).id();
        for (i, name) in NAMES.iter().enumerate() {
            commands.spawn((
                choice_button(UiAction::DuelPick(0, i as u8), false, 190.0, 190.0),
                ChildOf(row),
                children![strong(*name, 26.0, TEXT), mono(format!("{}", i + 1), 11.0, FAINT)],
            ));
        }
    }
    fn prediction_bars(&self, b: &RpsModel) -> Vec<(String, f32)> {
        b.predict(self).into_iter().map(|(a, p)| (format!("You play {}", NAMES[a as usize]), p)).collect()
    }
    fn brain_notes(&self, b: &RpsModel) -> Vec<String> {
        let (name, w) = b.seq.leading();
        vec![format!("Leading pattern: {name} ({:.0}% of the model's weight).", w * 100.0)]
    }
    fn human_share(&self) -> f32 {
        let t = self.wins[0] + self.wins[1];
        if t == 0 { 0.5 } else { self.wins[0] as f32 / t as f32 }
    }
    fn short(&self, a: u8) -> String {
        NAMES[a as usize].into()
    }
    fn bot_draft(&self, n: u32) -> Vec<u8> {
        vec![(n % 3) as u8]
    }
}

impl DuelScreen for Cipher {
    const STATE: AppState = AppState::Cipher;
    const FEATURES: &'static [(&'static str, &'static str)] = &[("repeats_symbol", "Repeats own symbol"), ("expects_repeat", "Expects the AI to repeat")];
    const SUBMIT_ON_PICK: bool = false;
    type Brain = CipherModel;
    fn new_match(_: u32) -> Self {
        Cipher::default()
    }
    fn default_draft(&self) -> Vec<u8> {
        vec![u8::MAX, u8::MAX]
    }
    fn draft_action(&self, d: &[u8]) -> Option<(u8, u8)> {
        (d[0] < 4 && d[1] < 4).then(|| (d[0], d[1]))
    }
    fn edit(&self, d: &mut Vec<u8>, a: UiAction) {
        if let UiAction::DuelPick(g, v) = a {
            d[g as usize] = v;
        }
    }
    fn spawn_input(&self, commands: &mut Commands, parent: Entity, d: &[u8]) {
        for (g, title) in [(0u8, "Your symbol"), (1, "Your guess of the AI's symbol")] {
            commands.spawn((mono(spaced(title), 11.0, MUTED), ChildOf(parent)));
            let row = commands.spawn((Node { column_gap: px(16), ..default() }, ChildOf(parent))).id();
            for s in 0..4u8 {
                let sel = d[g as usize] == s;
                commands.spawn((
                    choice_button(UiAction::DuelPick(g, s), sel, 110.0, 110.0),
                    ChildOf(row),
                    children![symbol(s, 40.0, if sel { CARD } else { TEXT }), mono(SYMBOLS[s as usize], 10.0, if sel { CARD } else { FAINT })],
                ));
            }
        }
        commands.spawn((lock_in(self.draft_action(d).is_some()), ChildOf(parent)));
    }
    fn prediction_bars(&self, b: &CipherModel) -> Vec<(String, f32)> {
        let s = b.symbols.predict();
        let g = b.guesses.predict();
        (0..4).map(|i| (format!("Your symbol {}", SYMBOLS[i]), s[i])).chain((0..4).map(|i| (format!("You guess {}", SYMBOLS[i]), g[i]))).collect()
    }
    fn brain_notes(&self, b: &CipherModel) -> Vec<String> {
        let (h, cond) = b.symbols.entropy();
        vec![format!("Your symbol entropy {h:.2} bits (max 2.00); {cond:.2} bits given your previous symbol. Lower means more predictable.")]
    }
    fn human_share(&self) -> f32 {
        let t = self.points[0] + self.points[1];
        if t == 0 { 0.5 } else { self.points[0] as f32 / t as f32 }
    }
    fn short(&self, a: (u8, u8)) -> String {
        format!("{}/{}", &SYMBOLS[a.0 as usize][..2], &SYMBOLS[a.1 as usize][..2])
    }
    fn bot_draft(&self, n: u32) -> Vec<u8> {
        vec![(n % 2) as u8, 2]
    }
}

impl DuelScreen for Equilibrium {
    const STATE: AppState = AppState::Equilibrium;
    const FEATURES: &'static [(&'static str, &'static str)] = &[
        ("aggression", "Attack share"),
        ("defence", "Defence share"),
        ("investment", "Investment share"),
        ("attacks_more_after_damage", "Attacks more after damage"),
    ];
    const SUBMIT_ON_PICK: bool = false;
    type Brain = EqModel;
    fn new_match(_: u32) -> Self {
        Equilibrium::default()
    }
    fn default_draft(&self) -> Vec<u8> {
        let e = self.energy(Seat::First) as u8;
        vec![e / 3, e / 3, e - 2 * (e / 3)]
    }
    fn draft_action(&self, d: &[u8]) -> Option<(u8, u8, u8)> {
        (d.iter().map(|&x| x as u32).sum::<u32>() == self.energy(Seat::First)).then(|| (d[0], d[1], d[2]))
    }
    fn edit(&self, d: &mut Vec<u8>, a: UiAction) {
        if let UiAction::DuelAdjust(i, delta) = a {
            let total: u32 = d.iter().map(|&x| x as u32).sum();
            let v = &mut d[i as usize];
            if delta > 0 && total < self.energy(Seat::First) {
                *v += 1;
            } else if delta < 0 && *v > 0 {
                *v -= 1;
            }
        }
    }
    fn spawn_input(&self, commands: &mut Commands, parent: Entity, d: &[u8]) {
        let e = self.energy(Seat::First);
        let left = e - d.iter().map(|&x| x as u32).sum::<u32>();
        commands.spawn((mono(format!("{e} ENERGY  /  {left} UNALLOCATED"), 12.0, MUTED), ChildOf(parent)));
        for (i, name) in ["Attack", "Defence", "Invest"].iter().enumerate() {
            commands.spawn((
                Node { column_gap: px(16), align_items: AlignItems::Center, ..default() },
                ChildOf(parent),
                children![
                    (Node { width: px(120), ..default() }, children![text(*name, 18.0, TEXT)]),
                    (choice_button(UiAction::DuelAdjust(i as u8, -1), false, 56.0, 56.0), children![strong("-", 24.0, TEXT)]),
                    (Node { width: px(70), justify_content: JustifyContent::Center, ..default() }, children![strong(format!("{}", d[i]), 34.0, TEXT)]),
                    (choice_button(UiAction::DuelAdjust(i as u8, 1), false, 56.0, 56.0), children![strong("+", 24.0, TEXT)]),
                ],
            ));
        }
        commands.spawn((text("Attack above the AI's defence deals damage. Every 4 invested adds 1 energy per round.", 12.0, MUTED), ChildOf(parent)));
        commands.spawn((lock_in(left == 0), ChildOf(parent)));
    }
    fn prediction_bars(&self, b: &EqModel) -> Vec<(String, f32)> {
        let m = b.mean();
        let e = self.energy(Seat::First) as f32;
        ["Attack", "Defence", "Invest"].iter().zip(m).map(|(n, s)| (format!("{n} about {:.0}", s * e), s)).collect()
    }
    fn brain_notes(&self, _: &EqModel) -> Vec<String> {
        vec!["Bars show the predicted share of your energy for each use.".into()]
    }
    fn human_share(&self) -> f32 {
        let (h, a) = (self.hp[0].max(0) as f32, self.hp[1].max(0) as f32);
        if h + a == 0.0 { 0.5 } else { h / (h + a) }
    }
    fn short(&self, a: (u8, u8, u8)) -> String {
        format!("{}/{}/{}", a.0, a.1, a.2)
    }
    fn bot_draft(&self, _: u32) -> Vec<u8> {
        let e = self.energy(Seat::First) as u8;
        vec![e / 2, e - e / 2, 0]
    }
}
