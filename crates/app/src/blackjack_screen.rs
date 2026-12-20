//! Blackjack against the dealer, optionally racing an AI player at the same table.
//! Every decision (yours and the AI's) is valued exactly by dynamic programming over the
//! unseen cards; the AI's candidates are also checked by Monte Carlo before it acts.
//! The AI only reads `Table::view`, never the hole card or the shoe order.

use crate::AppState;
use crate::history_ui::{self, HistoryEntry, HistoryRoot, Nav, history_panel};
use crate::theme::*;
use crate::turn_screen::Settings;
use audio::Sound;
use bevy::picking::hover::Hovered;
use bevy::prelude::*;
use bevy::ui_widgets::{Activate, Button};
use blackjack::mc::{Sampled, sample};
use blackjack::{Action, Card, Table, View, Who, ev, rank_name, suit, value};
use game_core::Difficulty;
use game_core::analysis::MoveClass;
use game_core::stats::{Metric, Unit};
use std::sync::{Mutex, mpsc};

pub struct BlackjackPlugin;

impl Plugin for BlackjackPlugin {
    fn build(&self, app: &mut App) {
        app.insert_resource(Bj::new(false))
            .add_systems(OnEnter(AppState::Blackjack), (spawn, crate::anim::spawn_screen_fade))
            .add_systems(Update, (tick, keys, rebuild, update_toggles).chain().run_if(in_state(AppState::Blackjack)))
            .add_systems(Update, self_test.run_if(in_state(AppState::Blackjack)).run_if(resource_exists::<crate::turn_screen::SelfTest>))
            .add_observer(on_action);
    }
}

const BETS: [i32; 4] = [10, 25, 50, 100];
const MC_SAMPLES: u32 = 6000;

#[derive(Clone, Copy, PartialEq)]
enum Phase {
    Betting,
    Dealing(f32),
    Human,
    AiThinking,
    AiShow(f32),
    Dealer(f32),
    Settled(f32),
    Over,
}

struct Decision {
    who: Who,
    hand_no: u32,
    cards: Vec<Card>,
    up: Card,
    action: Action,
    evs: Vec<(Action, f64)>,
    mc: Vec<(Action, Sampled)>,
    basic: Action,
    true_count: f32,
    class: MoveClass,
    loss: f64,
    share: f32,
}

impl Decision {
    fn best(&self) -> (Action, f64) {
        self.evs.iter().copied().max_by(|a, b| a.1.total_cmp(&b.1)).unwrap_or((Action::Stand, 0.0))
    }
    fn ev_of(&self, a: Action) -> f64 {
        self.evs.iter().find(|x| x.0 == a).map_or(0.0, |x| x.1)
    }
}

type AiResult = (u32, Vec<(Action, f64)>, Vec<(Action, Sampled)>);
type Pending = (Vec<(Action, f64)>, Vec<(Action, Sampled)>, Action);

#[derive(Resource)]
pub struct Bj {
    table: Table,
    versus: bool,
    bet: usize,
    ai_bet: i32,
    phase: Phase,
    decisions: Vec<Decision>,
    /// Hand results as (hand, your delta, AI delta).
    results: Vec<(u32, [i32; 2])>,
    pending: Option<Pending>,
    view: Option<usize>,
    version: u64,
    accuracy: Metric,
    features: Vec<(&'static str, Metric)>,
    seed: u64,
    token: u32,
    tx: mpsc::SyncSender<AiResult>,
    rx: Mutex<mpsc::Receiver<AiResult>>,
}

const FEATURES: [(&str, &str); 4] = [
    ("follows_best", "Plays the best action"),
    ("hits_stiff_vs_weak", "Hits 12-16 vs 2-6"),
    ("stands_stiff_vs_strong", "Stands 12-16 vs 7-A"),
    ("takes_doubles", "Doubles when it is best"),
];

impl Bj {
    fn new(versus: bool) -> Self {
        let (tx, rx) = mpsc::sync_channel(4);
        let seed = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(7, |d| d.as_nanos() as u64);
        let seeded = |name: &str, key: &str| {
            let mut m = Metric::new(name, Unit::Percent);
            let a = crate::profile::agg("Blackjack", key);
            m.history_sum = a.sum;
            m.history_n = a.n;
            m
        };
        Bj {
            table: Table::new(seed, versus),
            versus,
            bet: 1,
            ai_bet: 0,
            phase: Phase::Betting,
            decisions: Vec::new(),
            results: Vec::new(),
            pending: None,
            view: None,
            version: 0,
            accuracy: seeded("Decision accuracy", "accuracy"),
            features: FEATURES.iter().map(|&(k, n)| (k, seeded(n, k))).collect(),
            seed,
            token: 0,
            tx,
            rx: Mutex::new(rx),
        }
    }
    fn restart(&mut self, versus: bool) {
        let mut fresh = Bj::new(versus);
        fresh.bet = self.bet;
        fresh.accuracy = std::mem::replace(&mut self.accuracy, Metric::new("", Unit::Percent));
        fresh.features = std::mem::take(&mut self.features);
        fresh.accuracy.end_match();
        fresh.features.iter_mut().for_each(|(_, m)| m.end_match());
        std::mem::swap(&mut fresh.rx, &mut self.rx);
        fresh.tx = self.tx.clone();
        fresh.token = self.token + 1;
        fresh.version = self.version + 1;
        *self = fresh;
    }
    /// Your share of the chips in play (versus) or of twice the starting stack.
    fn share(&self) -> f32 {
        let [h, a] = [self.table.seats[0].chips.max(0) as f32, self.table.seats[1].chips.max(0) as f32];
        if self.versus { if h + a > 0.0 { h / (h + a) } else { 0.5 } } else { (h / (2.0 * blackjack::START_CHIPS as f32)).min(1.0) }
    }
}

fn classify(loss: f64, evs: &[(Action, f64)], chosen: Action) -> MoveClass {
    let best = evs.iter().map(|x| x.1).fold(f64::MIN, f64::max);
    let second = evs.iter().filter(|x| x.0 != chosen).map(|x| x.1).fold(f64::MIN, f64::max);
    match loss {
        // Brilliant: a correct double, split or surrender that beat every alternative clearly.
        l if l < 1e-9 && matches!(chosen, Action::Double | Action::Split | Action::Surrender) && best - second > 0.15 => MoveClass::Brilliant,
        l if l < 0.005 => MoveClass::Best,
        l if l < 0.02 => MoveClass::Excellent,
        l if l < 0.05 => MoveClass::Good,
        l if l < 0.1 => MoveClass::Inaccuracy,
        l if l < 0.25 => MoveClass::Mistake,
        _ => MoveClass::Blunder,
    }
}

fn record(bj: &mut Bj, who: Who, v: &View, action: Action, evs: Vec<(Action, f64)>, mc: Vec<(Action, Sampled)>) -> MoveClass {
    let best = evs.iter().map(|x| x.1).fold(f64::MIN, f64::max);
    let chosen = evs.iter().find(|x| x.0 == action).map_or(best, |x| x.1);
    let loss = best - chosen;
    let class = classify(loss, &evs, action);
    if who == Who::Human {
        let acc = 100.0 * (1.0 - (loss / 0.5).min(1.0)) as f32;
        bj.accuracy.record(acc);
        crate::profile::observe("Blackjack", "accuracy", acc);
        let (tot, up) = (blackjack::total(&v.cards), value(v.up));
        let stiff = (12..=16).contains(&tot) && !blackjack::is_soft(&v.cards);
        let best_a = evs.iter().copied().max_by(|a, b| a.1.total_cmp(&b.1)).map_or(action, |x| x.0);
        let mut obs = vec![("follows_best", (loss < 0.005) as u8 as f32)];
        if stiff && (2..=6).contains(&up) {
            obs.push(("hits_stiff_vs_weak", (action == Action::Hit) as u8 as f32));
        }
        if stiff && (up >= 7 || up == 1) {
            obs.push(("stands_stiff_vs_strong", (action == Action::Stand) as u8 as f32));
        }
        if best_a == Action::Double {
            obs.push(("takes_doubles", (action == Action::Double) as u8 as f32));
        }
        for (k, x) in obs {
            if let Some((_, m)) = bj.features.iter_mut().find(|(f, _)| *f == k) {
                m.record(x * 100.0);
                crate::profile::observe("Blackjack", k, x * 100.0);
            }
        }
    }
    let share = bj.share();
    bj.decisions.push(Decision {
        who,
        hand_no: bj.table.hand_no,
        cards: v.cards.clone(),
        up: v.up,
        action,
        basic: ev::basic_action(v),
        true_count: v.true_count(),
        evs,
        mc,
        class,
        loss,
        share,
    });
    class
}

/// The AI's bet: flat below Hard; Hard and Expert spread with the true count, and Expert
/// presses when it trails late in the match.
fn ai_bet(bj: &Bj, d: Difficulty) -> i32 {
    let base = 25.0;
    let tc = blackjack::true_count(&bj.table.unseen());
    let mut units = match d {
        Difficulty::Easy | Difficulty::Medium => 1.0,
        _ => (tc - 0.5).clamp(1.0, 4.0),
    };
    let left = blackjack::HANDS_PER_MATCH.saturating_sub(bj.table.hand_no);
    if d == Difficulty::Expert && left <= 5 && bj.table.seats[1].chips < bj.table.seats[0].chips {
        units *= 2.0;
    }
    (base * units) as i32
}

/// The AI's policy for each difficulty, given the exact values.
fn ai_choice(v: &View, evs: &[(Action, f64)], d: Difficulty, rng: u64) -> Action {
    let best = || evs.iter().copied().max_by(|a, b| a.1.total_cmp(&b.1)).map_or(Action::Stand, |x| x.0);
    match d {
        // Easy: basic strategy with an occasional slip.
        Difficulty::Easy if rng.is_multiple_of(7) => v.legal()[(rng / 7) as usize % v.legal().len()],
        Difficulty::Easy | Difficulty::Medium => ev::basic_action(v),
        _ => best(),
    }
}

fn next_turn(bj: &mut Bj, sfx: &crate::sound::Sfx) {
    if bj.table.view(Who::Human).is_some() {
        bj.phase = Phase::Human;
    } else if bj.versus && bj.table.view(Who::Ai).is_some() {
        bj.phase = Phase::AiThinking;
        bj.token += 1;
        let (v, tx, token, seed) = (bj.table.view(Who::Ai).expect("AI hand"), bj.tx.clone(), bj.token, bj.seed ^ bj.token as u64);
        sfx.play(Sound::AiSearchStart);
        std::thread::spawn(move || {
            let _task = crate::diagnostics::TaskGuard::new();
            let evs = ev::evaluate(&v);
            let mc = v.legal().into_iter().map(|a| (a, sample(&v, a, MC_SAMPLES, seed.wrapping_add(a as u64)))).collect();
            let _ = tx.send((token, evs, mc));
        });
    } else {
        bj.table.reveal_hole();
        sfx.play(Sound::CardFlip);
        bj.phase = Phase::Dealer(0.6);
    }
    bj.version += 1;
}

fn speed(test: &Option<Res<crate::turn_screen::SelfTest>>) -> f32 {
    if test.is_some() { 4.0 } else { 1.0 }
}

fn tick(mut bj: ResMut<Bj>, settings: Res<Settings>, time: Res<Time>, sfx: Res<crate::sound::Sfx>, test: Option<Res<crate::turn_screen::SelfTest>>) {
    let dt = time.delta_secs() * speed(&test);
    let got: Vec<AiResult> = bj.rx.lock().map(|rx| rx.try_iter().collect()).unwrap_or_default();
    for (token, evs, mc) in got {
        if token == bj.token
            && bj.phase == Phase::AiThinking
            && let Some(v) = bj.table.view(Who::Ai)
        {
            let choice = ai_choice(&v, &evs, settings.difficulty, bj.seed.rotate_left(token));
            bj.pending = Some((evs, mc, choice));
            bj.phase = Phase::AiShow(settings.pause_secs.max(0.8));
            bj.version += 1;
            sfx.play(Sound::AiSearchDone);
        }
    }
    match bj.phase {
        Phase::Dealing(t) if t - dt <= 0.0 => {
            bj.table.settle_naturals();
            next_turn(&mut bj, &sfx);
        }
        Phase::Dealing(t) => bj.phase = Phase::Dealing(t - dt),
        Phase::AiShow(t) if t - dt <= 0.0 => {
            if let (Some((evs, mc, choice)), Some(v)) = (bj.pending.take(), bj.table.view(Who::Ai)) {
                let class = record(&mut bj, Who::Ai, &v, choice, evs, mc);
                sfx.send(audio::Play::new(crate::sound::class_sound(class)).after(0.2));
                if bj.table.act(Who::Ai, choice).is_some() {
                    sfx.play(Sound::CardDeal);
                }
            }
            next_turn(&mut bj, &sfx);
        }
        Phase::AiShow(t) => bj.phase = Phase::AiShow(t - dt),
        Phase::Dealer(t) if t - dt <= 0.0 => {
            if bj.table.dealer_draws() {
                bj.table.dealer_draw();
                sfx.play(Sound::CardDeal);
                bj.phase = Phase::Dealer(0.55);
            } else {
                let delta = bj.table.settle();
                let hand = bj.table.hand_no;
                bj.results.push((hand, delta));
                sfx.play(if delta[0] > 0 {
                    Sound::ChipStack
                } else if delta[0] < 0 {
                    Sound::BallClick
                } else {
                    Sound::Notify
                });
                bj.phase = Phase::Settled(1.4);
            }
            bj.version += 1;
        }
        Phase::Dealer(t) => bj.phase = Phase::Dealer(t - dt),
        Phase::Settled(t) if t - dt <= 0.0 => {
            if bj.table.over() {
                let [h, a] = [bj.table.seats[0].chips, bj.table.seats[1].chips];
                let won = if bj.versus { h > a } else { h > blackjack::START_CHIPS };
                sfx.play(if won { Sound::Victory } else { Sound::Defeat });
                bj.phase = Phase::Over;
            } else {
                bj.phase = Phase::Betting;
            }
            bj.version += 1;
        }
        Phase::Settled(t) => bj.phase = Phase::Settled(t - dt),
        _ => {}
    }
}

fn deal(bj: &mut Bj, settings: &Settings, sfx: &crate::sound::Sfx) {
    if bj.phase != Phase::Betting {
        return;
    }
    bj.ai_bet = if bj.versus { ai_bet(bj, settings.difficulty) } else { 0 };
    bj.table.clear();
    let bets = [BETS[bj.bet], bj.ai_bet];
    if bj.table.deal(bets) {
        for i in 0..4 {
            sfx.send(audio::Play::new(Sound::CardDeal).after(i as f32 * 0.15));
        }
        bj.view = None;
        bj.phase = Phase::Dealing(0.7);
        bj.version += 1;
    }
}

fn human_act(bj: &mut Bj, a: Action, sfx: &crate::sound::Sfx) {
    let Some(v) = bj.table.view(Who::Human).filter(|v| bj.phase == Phase::Human && v.legal().contains(&a)) else { return };
    let evs = ev::evaluate(&v);
    let class = record(bj, Who::Human, &v, a, evs, Vec::new());
    sfx.send(audio::Play::new(crate::sound::class_sound(class)).after(0.25));
    if bj.table.act(Who::Human, a).is_some() {
        sfx.play(Sound::CardDeal);
    }
    bj.view = None;
    next_turn(bj, sfx);
}

fn on_action(
    ev: On<Activate>,
    actions: Query<&UiAction>,
    state: Res<State<AppState>>,
    mut bj: ResMut<Bj>,
    mut settings: ResMut<Settings>,
    sfx: Res<crate::sound::Sfx>,
) {
    if *state.get() != AppState::Blackjack {
        return;
    }
    let Ok(&action) = actions.get(ev.entity) else { return };
    match action {
        UiAction::NewGame => {
            let v = bj.versus;
            bj.restart(v);
            sfx.send(audio::Play::new(Sound::MatchStart).after(0.1));
        }
        UiAction::ToggleVersus => {
            let v = !bj.versus;
            bj.restart(v);
        }
        UiAction::CycleBet => {
            bj.bet = (bj.bet + 1) % BETS.len();
            bj.version += 1;
        }
        UiAction::CycleDifficulty => settings.difficulty = settings.difficulty.next(),
        UiAction::Deal => deal(&mut bj, &settings, &sfx),
        UiAction::Blackjack(i) => human_act(&mut bj, Action::ALL[i as usize], &sfx),
        UiAction::HistoryNav(nav) => {
            bj.view = nav.apply(bj.view, bj.decisions.len());
            bj.version += 1;
        }
        UiAction::Inspect(i) => {
            bj.view = (i < bj.decisions.len()).then_some(i);
            bj.version += 1;
        }
        _ => {}
    }
}

fn keys(keys: Res<ButtonInput<KeyCode>>, mut bj: ResMut<Bj>, settings: Res<Settings>, sfx: Res<crate::sound::Sfx>) {
    if let Some(nav) = Nav::from_keys(&keys) {
        bj.view = nav.apply(bj.view, bj.decisions.len());
        bj.version += 1;
    }
    let shortcuts = [
        (KeyCode::KeyH, Action::Hit),
        (KeyCode::KeyS, Action::Stand),
        (KeyCode::KeyD, Action::Double),
        (KeyCode::KeyP, Action::Split),
        (KeyCode::KeyR, Action::Surrender),
    ];
    for (k, a) in shortcuts {
        if keys.just_pressed(k) {
            human_act(&mut bj, a, &sfx);
        }
    }
    if keys.just_pressed(KeyCode::Space) {
        deal(&mut bj, &settings, &sfx);
    }
}

#[derive(Component)]
struct TableRoot;
#[derive(Component)]
struct HeroRoot;
#[derive(Component)]
struct AnalysisRoot;
#[derive(Component)]
struct ShoeRoot;
#[derive(Component)]
struct StatsRoot;
#[derive(Component)]
struct StatusText;
#[derive(Component)]
struct Slot;

fn spawn(mut commands: Commands, mut bj: ResMut<Bj>) {
    bj.version += 1;
    let content = crate::screen_root(&mut commands, AppState::Blackjack);
    let left =
        commands.spawn((Node { flex_direction: FlexDirection::Column, row_gap: px(20), flex_grow: 1.0, min_width: px(0), ..default() }, ChildOf(content))).id();
    let board = commands
        .spawn((
            card(),
            ChildOf(left),
            children![
                (
                    Node { justify_content: JustifyContent::SpaceBetween, align_items: AlignItems::Center, ..default() },
                    children![mono("Blackjack", 13.0, MUTED), icon_button(UiAction::NewGame, icons::REFRESH)]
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
            row_gap: px(18),
            flex_grow: 1.0,
            justify_content: JustifyContent::Center,
            align_items: AlignItems::Center,
            ..default()
        },
        TableRoot,
        ChildOf(board),
    ));
    let bottom = commands.spawn((Node { column_gap: px(20), height: px(240), flex_shrink: 0.0, ..default() }, ChildOf(left))).id();
    let hist = commands.spawn((history_panel(), ChildOf(bottom))).id();
    commands.entity(hist).entry::<Node>().and_modify(|mut n| {
        n.flex_grow = 1.0;
        n.flex_basis = px(0);
    });
    commands.spawn((card(), StatsRoot, ChildOf(bottom))).entry::<Node>().and_modify(|mut n| n.width = px(420));

    let right =
        commands.spawn((Node { flex_direction: FlexDirection::Column, row_gap: px(18), width: px(520), flex_shrink: 0.0, ..default() }, ChildOf(content))).id();
    commands.spawn((Node { flex_direction: FlexDirection::Column, row_gap: px(10), min_height: px(150), ..default() }, HeroRoot, ChildOf(right)));
    commands.spawn((card(), AnalysisRoot, ChildOf(right))).entry::<Node>().and_modify(|mut n| {
        n.flex_grow = 1.0;
        n.min_height = px(0);
    });
    commands.spawn((card(), ShoeRoot, ChildOf(right))).entry::<Node>().and_modify(|mut n| n.min_height = px(120));
    let toggles = commands.spawn((Node { justify_content: JustifyContent::SpaceBetween, ..default() }, ChildOf(right))).id();
    for t in [toggle(UiAction::CycleDifficulty, icons::BRAIN), toggle(UiAction::ToggleVersus, icons::CARDS), toggle(UiAction::CycleBet, icons::POKER)] {
        commands.spawn((t, ChildOf(toggles)));
    }
}

fn card_face(c: Option<Card>) -> impl Bundle {
    let red = c.is_some_and(|c| matches!(suit(c), 1 | 2));
    let color = if red { RED } else { CARD };
    let (rank, glyph) =
        c.map_or((String::new(), String::new()), |c| (rank_name(c).to_string(), ["\u{2660}", "\u{2665}", "\u{2666}", "\u{2663}"][suit(c)].to_string()));
    (
        Node {
            width: px(62),
            height: px(88),
            flex_direction: FlexDirection::Column,
            justify_content: JustifyContent::SpaceBetween,
            padding: UiRect::all(px(7)),
            border_radius: BorderRadius::all(px(10)),
            ..default()
        },
        BackgroundColor(if c.is_some() { Color::WHITE } else { CARD_LIGHT }),
        children![strong(rank, 20.0, color), (Node { align_self: AlignSelf::FlexEnd, ..default() }, children![chess_glyph_str(glyph, 24.0, color)]),],
    )
}

fn spawn_hand(commands: &mut Commands, parent: Entity, cards: &[Card], hidden_from: Option<usize>, label: String, active: bool) {
    let col = commands
        .spawn((
            Node {
                flex_direction: FlexDirection::Column,
                row_gap: px(8),
                align_items: AlignItems::Center,
                padding: UiRect::all(px(8)),
                border: UiRect::all(px(2)),
                border_radius: BorderRadius::all(px(16)),
                ..default()
            },
            BorderColor::all(if active { Color::WHITE } else { Color::NONE }),
            ChildOf(parent),
        ))
        .id();
    let row = commands.spawn((Node { column_gap: px(8), ..default() }, ChildOf(col))).id();
    for (i, &c) in cards.iter().enumerate() {
        let shown = hidden_from.is_none_or(|h| i < h);
        commands.spawn((card_face(shown.then_some(c)), ChildOf(row)));
    }
    commands.spawn((mono(label, 11.0, if active { TEXT } else { MUTED }), ChildOf(col)));
}

fn pill(action: UiAction, label: &str, enabled: bool) -> impl Bundle {
    (
        Button,
        Hovered::default(),
        action,
        Node { padding: UiRect::axes(px(20), px(11)), border_radius: BorderRadius::MAX, ..default() },
        BackgroundColor(if enabled { Color::WHITE } else { HOLE }),
        children![mono(label, 12.0, if enabled { CARD } else { FAINT })],
    )
}

fn hand_label(h: &blackjack::Hand) -> String {
    let t = h.total();
    let what = if h.surrendered {
        "surrendered".to_string()
    } else if blackjack::is_blackjack(&h.cards) && !h.from_split {
        "blackjack".to_string()
    } else if t > 21 {
        format!("{t} bust")
    } else if blackjack::is_soft(&h.cards) {
        format!("soft {t}")
    } else {
        format!("{t}")
    };
    format!("{what}  /  bet {}", h.bet)
}

fn ev_row(commands: &mut Commands, parent: Entity, label: &str, dp: f64, mc: Option<Sampled>, chosen: bool, best: bool) {
    let mc = mc.map_or(String::new(), |s| format!("MC {:+.3} +/-{:.3} n={}", s.mean, 1.96 * s.std_err, s.n));
    commands.spawn((
        Node { justify_content: JustifyContent::SpaceBetween, padding: UiRect::axes(px(10), px(6)), border_radius: BorderRadius::all(px(10)), ..default() },
        BackgroundColor(if chosen { HOLE } else { Color::NONE }),
        ChildOf(parent),
        children![
            text(format!("{label}{}", if best { "  (best)" } else { "" }), 14.0, if chosen { TEXT } else { MUTED }),
            (Node { column_gap: px(14), ..default() }, children![mono(mc, 10.0, MUTED), mono(format!("{dp:+.3}"), 13.0, TEXT)]),
        ],
    ));
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn rebuild(
    mut commands: Commands,
    bj: Res<Bj>,
    settings: Res<Settings>,
    mut last: Local<(u64, u8)>,
    table_root: Query<Entity, With<TableRoot>>,
    hero: Query<Entity, With<HeroRoot>>,
    analysis: Query<Entity, With<AnalysisRoot>>,
    shoe: Query<Entity, With<ShoeRoot>>,
    stats: Query<Entity, With<StatsRoot>>,
    history: Query<Entity, With<HistoryRoot>>,
    mut status: Query<&mut Text, With<StatusText>>,
) {
    let key = (bj.version, settings.difficulty as u8);
    if *last == key && status.iter().next().is_some_and(|t| !t.0.is_empty()) {
        return;
    }
    *last = key;
    let t = &bj.table;
    let [hc, ac] = [t.seats[0].chips, t.seats[1].chips];
    if let Ok(mut s) = status.single_mut() {
        let chips = if bj.versus { format!("You {hc}  AI {ac}") } else { format!("Chips {hc}") };
        let phase = match bj.phase {
            Phase::Betting => "place your bet",
            Phase::Dealing(_) => "dealing",
            Phase::Human => "your move",
            Phase::AiThinking => "AI evaluating",
            Phase::AiShow(_) => "AI decided",
            Phase::Dealer(_) => "dealer plays",
            Phase::Settled(_) => "settled",
            Phase::Over => "match over",
        };
        s.0 = format!("{chips}  /  hand {} of {}  /  {phase}", t.hand_no.max(1), blackjack::HANDS_PER_MATCH);
    }

    if let Ok(root) = table_root.single() {
        commands.entity(root).despawn_children();
        if !t.dealer.is_empty() {
            let hidden = (!t.hole_revealed).then_some(1);
            let label = if t.hole_revealed { format!("Dealer {}", blackjack::total(&t.dealer)) } else { format!("Dealer shows {}", rank_name(t.dealer[0])) };
            spawn_hand(&mut commands, root, &t.dealer, hidden, label, false);
            let seats: &[(usize, &str)] = if bj.versus { &[(1, "AI"), (0, "You")] } else { &[(0, "You")] };
            for &(s, name) in seats {
                let row = commands.spawn((Node { column_gap: px(14), ..default() }, ChildOf(root))).id();
                let seat = &t.seats[s];
                let acting = (s == 0 && bj.phase == Phase::Human) || (s == 1 && matches!(bj.phase, Phase::AiThinking | Phase::AiShow(_)));
                for (i, h) in seat.hands.iter().enumerate() {
                    spawn_hand(&mut commands, row, &h.cards, None, format!("{name}  {}", hand_label(h)), acting && i == seat.active);
                }
            }
            if let (Phase::Settled(_) | Phase::Over, Some((_, d))) = (bj.phase, bj.results.last()) {
                let msg = if bj.versus { format!("You {:+}  /  AI {:+}", d[0], d[1]) } else { format!("You {:+}", d[0]) };
                commands.spawn((strong(msg, 20.0, TEXT), ChildOf(root)));
            }
        } else {
            commands.spawn((text("Six decks, dealer stands on soft 17, blackjack pays 3:2, late surrender.", 15.0, MUTED), ChildOf(root)));
        }
        let controls = commands.spawn((Node { column_gap: px(12), ..default() }, ChildOf(root))).id();
        match bj.phase {
            Phase::Human => {
                let legal = t.view(Who::Human).map(|v| v.legal()).unwrap_or_default();
                for (i, a) in Action::ALL.iter().enumerate() {
                    commands.spawn((pill(UiAction::Blackjack(i as u8), a.name(), legal.contains(a)), ChildOf(controls)));
                }
            }
            Phase::Betting => {
                commands.spawn((pill(UiAction::CycleBet, &format!("Bet {}", BETS[bj.bet]), true), ChildOf(controls)));
                commands.spawn((pill(UiAction::Deal, "Deal", true), ChildOf(controls)));
            }
            Phase::Over => {
                commands.spawn((pill(UiAction::NewGame, "New match", true), ChildOf(controls)));
            }
            _ => {}
        }
    }

    if let Ok(e) = hero.single() {
        commands.entity(e).despawn_children();
        commands.spawn((mono(spaced(if bj.versus { "Your chips vs AI" } else { "Your chips" }), 13.0, INK), ChildOf(e)));
        let n = format!("{hc}");
        if settings.dot_digits {
            spawn_dots(&mut commands, e, &n, 11.0, TEXT);
        } else {
            commands.spawn((strong(n, 64.0, TEXT), ChildOf(e)));
        }
        let sub = if bj.versus { format!("AI {ac}  /  AI bet {}", bj.ai_bet) } else { format!("started with {}", blackjack::START_CHIPS) };
        commands.spawn((mono(sub, 11.0, INK), ChildOf(e)));
    }

    if let Ok(e) = analysis.single() {
        commands.entity(e).despawn_children();
        let live_ai = matches!(bj.phase, Phase::AiShow(_)).then_some(()).and(bj.pending.as_ref());
        if let (Some((evs, mc, choice)), Some(v)) = (live_ai, t.view(Who::Ai)) {
            commands.spawn((card_header("AI candidates", Slot), ChildOf(e)));
            commands.spawn((
                text(
                    format!(
                        "AI holds {} vs dealer {}. Exact EV per unit bet, with a Monte Carlo check (95% interval).",
                        blackjack::total(&v.cards),
                        rank_name(v.up)
                    ),
                    13.0,
                    MUTED,
                ),
                ChildOf(e),
            ));
            let best = evs.iter().copied().max_by(|a, b| a.1.total_cmp(&b.1)).map(|x| x.0);
            for &(a, dp) in evs {
                ev_row(&mut commands, e, a.name(), dp, mc.iter().find(|x| x.0 == a).map(|x| x.1), a == *choice, Some(a) == best);
            }
            let policy = match settings.difficulty {
                Difficulty::Easy => "Easy plays fresh-shoe basic strategy with occasional slips.",
                Difficulty::Medium => "Medium plays fresh-shoe basic strategy.",
                _ => "Plays the exact best action for this shoe.",
            };
            commands.spawn((text(policy, 12.0, MUTED), ChildOf(e)));
        } else if bj.phase == Phase::AiThinking {
            commands.spawn((card_header("AI candidates", Slot), ChildOf(e)));
            commands.spawn((text("Evaluating from visible cards only...", 13.0, MUTED), ChildOf(e)));
        } else if let Some(d) = bj.view.or_else(|| bj.decisions.len().checked_sub(1)).and_then(|i| bj.decisions.get(i)) {
            let who = if d.who == Who::Human { "You" } else { "AI" };
            commands.spawn((card_header(if bj.view.is_some() { "Reviewed decision" } else { "Last decision" }, Slot), ChildOf(e)));
            commands.spawn((
                Node { column_gap: px(10), align_items: AlignItems::Center, ..default() },
                ChildOf(e),
                children![
                    strong(d.class.name(), 24.0, class_color(d.class)),
                    text(format!("{who}: {} on {} vs {}, hand {}", d.action.name(), blackjack::total(&d.cards), rank_name(d.up), d.hand_no), 14.0, MUTED)
                ],
            ));
            let (best, best_ev) = d.best();
            for &(a, dp) in &d.evs {
                ev_row(&mut commands, e, a.name(), dp, d.mc.iter().find(|x| x.0 == a).map(|x| x.1), a == d.action, a == best);
            }
            let note = if d.basic != best {
                format!(
                    "This shoe changed the answer: basic strategy says {}, the remaining cards (true count {:+.1}) favour {} by {:.3}.",
                    d.basic.name(),
                    d.true_count,
                    best.name(),
                    best_ev - d.ev_of(d.basic)
                )
            } else {
                format!(
                    "Lost {:.3} units against the best play. Basic strategy agrees with the shoe here. No opponent model applies: the dealer follows fixed rules.",
                    d.loss
                )
            };
            commands.spawn((text(note, 12.0, MUTED), ChildOf(e)));
        } else {
            commands.spawn((card_header("Decision analysis", Slot), ChildOf(e)));
            commands.spawn((
                text("Each decision is valued after you make it. Turn on the AI seat to watch it weigh its options before acting.", 13.0, MUTED),
                ChildOf(e),
            ));
        }
    }

    if let Ok(e) = shoe.single() {
        commands.entity(e).despawn_children();
        commands.spawn((card_header("Shoe", Slot), ChildOf(e)));
        let unseen = t.unseen();
        let tc = blackjack::true_count(&unseen);
        commands.spawn((
            text(
                format!(
                    "{} cards left  /  true count {tc:+.1}  /  ten-valued {:.1}%",
                    t.cards_left(),
                    100.0 * unseen[9] as f32 / unseen.iter().sum::<u16>().max(1) as f32
                ),
                13.0,
                MUTED,
            ),
            ChildOf(e),
        ));
        if !t.dealer.is_empty() && !t.hole_revealed {
            let d = ev::dealer_dist(value(t.dealer[0]), &ev::probs(&unseen));
            commands
                .spawn((text(format!("Dealer with {} up busts {:.0}% of the time from here.", rank_name(t.dealer[0]), d[5] * 100.0), 13.0, MUTED), ChildOf(e)));
        }
    }

    if let Ok(e) = stats.single() {
        commands.entity(e).despawn_children();
        commands.spawn((card_header("Player behaviour", Slot), ChildOf(e)));
        for metric in std::iter::once(&bj.accuracy).chain(bj.features.iter().map(|(_, m)| m)) {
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
        let entries: Vec<HistoryEntry> = bj
            .decisions
            .iter()
            .map(|d| HistoryEntry {
                label: format!("{}v{} {}", blackjack::total(&d.cards), rank_name(d.up), d.action.name()),
                by_human: d.who == Who::Human,
                class: Some(d.class),
                human_win: Some(d.share),
            })
            .collect();
        history_ui::rebuild(&mut commands, e, &entries, bj.view, true);
    }
}

fn update_toggles(
    settings: Res<Settings>,
    bj: Res<Bj>,
    mut captions: Query<(&ToggleCaption, &mut Text)>,
    mut toggles: Query<(&UiAction, &Children, &mut BackgroundColor), With<Toggle>>,
    mut icon_colors: Query<&mut TextColor, Without<ToggleCaption>>,
) {
    for (cap, mut t) in &mut captions {
        let s = match cap.0 {
            UiAction::CycleDifficulty => settings.difficulty.name().to_uppercase(),
            UiAction::ToggleVersus => if bj.versus { "VS AI" } else { "DEALER ONLY" }.into(),
            UiAction::CycleBet => format!("BET {}", BETS[bj.bet]),
            _ => continue,
        };
        if t.0 != s {
            t.0 = s;
        }
    }
    for (action, children, mut bg) in &mut toggles {
        let on = match action {
            UiAction::CycleDifficulty => settings.difficulty != Difficulty::Easy,
            UiAction::ToggleVersus => bj.versus,
            UiAction::CycleBet => true,
            _ => continue,
        };
        if let Some(&child) = children.first()
            && let Ok(mut color) = icon_colors.get_mut(child)
        {
            paint_toggle(&mut bg, &mut color, on);
        }
    }
}

/// Self-test: versus mode, the bot plays the exact best action; screenshots mid-match,
/// at the end and while reviewing.
fn self_test(
    mut commands: Commands,
    mut t: ResMut<crate::turn_screen::SelfTest>,
    mut bj: ResMut<Bj>,
    settings: Res<Settings>,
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
    if !bj.versus {
        bj.restart(true);
        return;
    }
    match (t.step, bj.phase) {
        (0, Phase::AiShow(_)) if bj.table.hand_no >= 3 => {
            shot("1-ai-candidates.png");
            t.step = 1;
        }
        (0 | 1, Phase::Betting) if t.timer > 0.2 => {
            deal(&mut bj, &settings, &sfx);
            t.timer = 0.0;
        }
        (0 | 1, Phase::Human) if t.timer > 0.2 => {
            if let Some(v) = bj.table.view(Who::Human) {
                human_act(&mut bj, ev::best_action(&v), &sfx);
            }
            t.timer = 0.0;
        }
        (0 | 1, Phase::Over) => {
            t.step = 3;
            t.timer = 0.0;
        }
        (3, _) if t.timer > 0.5 => {
            shot("2-end.png");
            bj.view = Some(1);
            bj.version += 1;
            t.step = 4;
            t.timer = 0.0;
        }
        (4, _) if t.timer > 0.5 => {
            shot("3-review.png");
            t.step = 5;
            t.timer = 0.0;
        }
        (5, _) if t.timer > 1.0 => {
            exit.write(AppExit::Success);
        }
        _ => {}
    }
}
