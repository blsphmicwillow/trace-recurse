//! Battleship against a Bayesian AI. Each AI shot comes from a posterior over every fleet
//! consistent with the public record of your board, computed on a worker thread with a
//! uniform prior (objective) and, on Hard and Expert, a prior learned from how you placed
//! ships in earlier games (personalised). Your shots are rated against the same kind of
//! posterior over the AI's waters, built only from what you could see.

use crate::AppState;
use crate::history_ui::{self, HistoryEntry, HistoryRoot, Nav, history_panel};
use crate::theme::*;
use crate::turn_screen::Settings;
use audio::Sound;
use battleship::infer::{Budget, Posterior, Prior, posterior};
use battleship::{CELLS, FLEET, Fleet, Game, Knowledge, Mark, N, NAMES, Placement, Rng, Shot, ai, cell_name};
use bevy::picking::hover::Hovered;
use bevy::prelude::*;
use bevy::ui_widgets::{Activate, Button};
use game_core::Difficulty;
use game_core::analysis::{ConfidenceBasis, ConfidenceEstimate, ConfidenceKind, MoveClass};
use game_core::stats::{Metric, Unit};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, mpsc};

pub struct BattleshipPlugin;

impl Plugin for BattleshipPlugin {
    fn build(&self, app: &mut App) {
        app.insert_resource(Bs::new())
            .add_systems(OnEnter(AppState::Battleship), (spawn, crate::anim::spawn_screen_fade))
            .add_systems(Update, (poll, tick, hover, keys, rebuild, draw_ships, paint, pulse, update_toggles).chain().run_if(in_state(AppState::Battleship)))
            .add_systems(Update, self_test.run_if(in_state(AppState::Battleship)).run_if(resource_exists::<crate::turn_screen::SelfTest>))
            .add_observer(on_action);
    }
}

const GAME: &str = "Battleship";
const CELL: f32 = 34.0;
const GAP: f32 = 3.0;
/// Early hunt shots per game remembered for the AI's adaptive fleet placement.
const EARLY_SHOTS: usize = 15;

#[derive(Clone, Copy, PartialEq)]
enum Phase {
    Placing,
    Human,
    AiThinking,
    AiShow(f32),
    Over,
}

struct ShotRec {
    by_human: bool,
    cell: usize,
    shot: Shot,
    sunk_name: Option<&'static str>,
    /// Objective rating from the shooter's knowledge (uniform prior); None until computed.
    rating: Option<Rating>,
    share: f32,
}

#[derive(Clone)]
struct Rating {
    p: f64,
    best: (usize, f64),
    samples: u32,
    fallback: bool,
    class: MoveClass,
}

fn rate(post: &Posterior, k: &Knowledge, cell: usize) -> Rating {
    let best = post.best(k).unwrap_or((cell, 0.0));
    let p = post.p[cell];
    let r = if best.1 > 0.0 { p / best.1 } else { 1.0 };
    // Documented scale: the chosen cell's hit probability as a share of the best cell's.
    let class = match r {
        _ if p == 0.0 && best.1 > 0.0 => MoveClass::Blunder,
        r if r >= 0.97 => MoveClass::Best,
        r if r >= 0.85 => MoveClass::Excellent,
        r if r >= 0.7 => MoveClass::Good,
        r if r >= 0.5 => MoveClass::Inaccuracy,
        r if r >= 0.25 => MoveClass::Mistake,
        _ => MoveClass::Blunder,
    };
    Rating { p, best, samples: post.samples, fallback: post.fallback, class }
}

/// The AI's decision for one turn.
struct Plan {
    objective: Posterior,
    personal: Option<Posterior>,
    choice: usize,
    temperature: f64,
}

impl Plan {
    fn used(&self) -> &Posterior {
        self.personal.as_ref().unwrap_or(&self.objective)
    }
}

enum Msg {
    Coach { token: u32, post: Box<Posterior> },
    Progress { token: u32, samples: u32, tries: u64 },
    Ai { token: u32, plan: Box<Plan> },
}

#[derive(Resource)]
pub struct Bs {
    phase: Phase,
    placing: [Option<Placement>; 5],
    selected: usize,
    horizontal: bool,
    hover: Option<usize>,
    game: Option<Game>,
    shots: Vec<ShotRec>,
    /// Posterior over the AI's waters from your knowledge, for the current turn.
    coach: Option<(u32, Posterior)>,
    plan: Option<Plan>,
    first_plan: Option<(Posterior, Option<Posterior>)>,
    progress: (u32, u64, std::time::Instant),
    /// AI fleet placement note: (exposure to your early shots, random average).
    placement_note: Option<(f64, f64)>,
    prior_games: u32,
    turn: u32,
    view: Option<usize>,
    version: u64,
    paint: u64,
    show_coach: bool,
    show_ai: bool,
    accuracy: Metric,
    features: Vec<(&'static str, Metric)>,
    seed: u64,
    stop: Arc<AtomicBool>,
    tx: mpsc::SyncSender<Msg>,
    rx: Mutex<mpsc::Receiver<Msg>>,
}

const FEATURES: [(&str, &str); 5] = [
    ("follows_up_hits", "Follows up hits"),
    ("edge_shots", "Hunts along edges"),
    ("edge_ships", "Ships on the edge"),
    ("horizontal_ships", "Horizontal ships"),
    ("model_gain", "Placement model gain"),
];

fn seeded(name: &str, key: &str, unit: Unit) -> Metric {
    let mut m = Metric::new(name, unit);
    let a = crate::profile::agg(GAME, key);
    m.history_sum = a.sum;
    m.history_n = a.n;
    m
}

impl Bs {
    fn new() -> Self {
        let (tx, rx) = mpsc::sync_channel(16);
        let seed = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(7, |d| d.as_nanos() as u64);
        Bs {
            phase: Phase::Placing,
            placing: [None; 5],
            selected: 0,
            horizontal: true,
            hover: None,
            game: None,
            shots: Vec::new(),
            coach: None,
            plan: None,
            first_plan: None,
            progress: (0, 0, std::time::Instant::now()),
            placement_note: None,
            prior_games: 0,
            turn: 0,
            view: None,
            version: 0,
            paint: 0,
            show_coach: false,
            show_ai: true,
            accuracy: seeded("Shot accuracy", "accuracy", Unit::Percent),
            features: FEATURES.iter().map(|&(k, n)| (k, seeded(n, k, Unit::Percent))).collect(),
            seed,
            stop: Arc::new(AtomicBool::new(false)),
            tx,
            rx: Mutex::new(rx),
        }
    }
    fn restart(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        let mut fresh = Bs::new();
        fresh.accuracy = std::mem::replace(&mut self.accuracy, Metric::new("", Unit::Percent));
        fresh.features = std::mem::take(&mut self.features);
        fresh.accuracy.end_match();
        fresh.features.iter_mut().for_each(|(_, m)| m.end_match());
        fresh.show_coach = self.show_coach;
        fresh.show_ai = self.show_ai;
        fresh.turn = self.turn + 1000;
        std::mem::swap(&mut fresh.rx, &mut self.rx);
        fresh.tx = self.tx.clone();
        fresh.version = self.version + 1;
        fresh.paint = self.paint + 1;
        *self = fresh;
    }
    fn placed_fleet(&self) -> Option<Fleet> {
        Fleet::new(self.placing.iter().copied().collect::<Option<Vec<_>>>()?)
    }
    fn occupied_except(&self, skip: usize) -> u128 {
        self.placing.iter().enumerate().filter(|(i, _)| *i != skip).filter_map(|(_, p)| *p).fold(0, |m, p| m | p.mask())
    }
    fn candidate(&self, at: usize) -> Placement {
        Placement { len: FLEET[self.selected], start: at as u8, horizontal: self.horizontal }
    }
    fn valid(&self, p: &Placement) -> bool {
        p.fits() && self.occupied_except(self.selected) & p.mask() == 0
    }
    /// Your share of the damage dealt so far.
    fn share(&self) -> f32 {
        let Some(g) = &self.game else { return 0.5 };
        let hits = |s: usize| g.sides[s].shots.iter().filter(|x| x.1 != Shot::Miss).count() as f32;
        let (h, a) = (hits(0), hits(1));
        if h + a == 0.0 { 0.5 } else { h / (h + a) }
    }
}

fn learned_occupancy() -> ([f64; CELLS], u32) {
    let games = crate::profile::agg(GAME, "occ_0").n;
    (std::array::from_fn(|c| crate::profile::agg(GAME, &format!("occ_{c}")).mean().unwrap_or(0.0) / 100.0), games)
}

fn shot_heat() -> ([f64; CELLS], u32) {
    let games = crate::profile::agg(GAME, "shot_0").n;
    (std::array::from_fn(|c| crate::profile::agg(GAME, &format!("shot_{c}")).mean().unwrap_or(0.0) / 100.0), games)
}

fn budget(d: Difficulty) -> Budget {
    match d {
        Difficulty::Easy => Budget { samples: 1500, ms: 150 },
        Difficulty::Medium => Budget { samples: 3000, ms: 300 },
        Difficulty::Hard => Budget { samples: 6000, ms: 500 },
        Difficulty::Expert => Budget { samples: 12_000, ms: 900 },
    }
}

fn start_coach(bs: &mut Bs) {
    let Some(g) = &bs.game else { return };
    let (k, tx, token, stop, seed) = (g.sides[0].knowledge.clone(), bs.tx.clone(), bs.turn, bs.stop.clone(), bs.seed ^ bs.turn as u64);
    std::thread::spawn(move || {
        let _task = crate::diagnostics::TaskGuard::new();
        let post = posterior(&k, &Prior::default(), &Budget { samples: 4000, ms: 300 }, &mut Rng(seed), &stop, |_, _| {});
        let _ = tx.send(Msg::Coach { token, post: Box::new(post) });
    });
}

fn start_ai(bs: &mut Bs, d: Difficulty, sfx: &crate::sound::Sfx) {
    let Some(g) = &bs.game else { return };
    let k = g.sides[1].knowledge.clone();
    let (occ, games) = learned_occupancy();
    // Hard and Expert use the learned prior once at least one of your fleets has been seen.
    let strength = match d {
        Difficulty::Hard if games > 0 => Some(0.6),
        Difficulty::Expert if games > 0 => Some(1.0),
        _ => None,
    };
    let prior = strength.map(|s| Prior::learned(&occ, s));
    let temperature = if d == Difficulty::Easy { 1.0 } else { 0.0 };
    let (tx, token, stop, seed, b) = (bs.tx.clone(), bs.turn, bs.stop.clone(), bs.seed.rotate_left(bs.turn), budget(d));
    bs.progress = (0, 0, std::time::Instant::now());
    sfx.play(Sound::AiSearchStart);
    std::thread::spawn(move || {
        let _task = crate::diagnostics::TaskGuard::new();
        let mut rng = Rng(seed);
        let progress = |samples, tries| {
            let _ = tx.try_send(Msg::Progress { token, samples, tries });
        };
        let objective = posterior(&k, &Prior::default(), &b, &mut rng, &stop, progress);
        let personal = prior.map(|p| posterior(&k, &p, &b, &mut rng, &stop, |_, _| {}));
        let used = personal.as_ref().unwrap_or(&objective);
        let Some(choice) = ai::choose(used, &k, temperature, &mut rng) else { return };
        let _ = tx.send(Msg::Ai { token, plan: Box::new(Plan { objective, personal, choice, temperature }) });
    });
}

fn poll(mut bs: ResMut<Bs>, settings: Res<Settings>, sfx: Res<crate::sound::Sfx>, test: Option<Res<crate::turn_screen::SelfTest>>) {
    let msgs: Vec<Msg> = bs.rx.lock().map(|rx| rx.try_iter().collect()).unwrap_or_default();
    for m in msgs {
        match m {
            Msg::Coach { token, post } if token == bs.turn || token + 1 == bs.turn => {
                // A shot taken before its rating arrived is rated now, from the same turn's posterior.
                if let Some(g) = &bs.game {
                    let idx = bs.shots.iter().rposition(|s| s.by_human);
                    if token + 1 == bs.turn
                        && let Some(i) = idx
                        && bs.shots[i].rating.is_none()
                    {
                        let before = knowledge_before(g, 0, g.sides[0].shots.len() - 1);
                        let r = rate(&post, &before, bs.shots[i].cell);
                        record_accuracy(&mut bs, &r);
                        bs.shots[i].rating = Some(r);
                        bs.version += 1;
                        continue;
                    }
                }
                if token == bs.turn {
                    bs.coach = Some((token, *post));
                    bs.paint += 1;
                    bs.version += 1;
                }
            }
            Msg::Progress { token, samples, tries } if token == bs.turn => {
                bs.progress.0 = samples;
                bs.progress.1 = tries;
                bs.version += 1;
            }
            Msg::Ai { token, plan } if token == bs.turn && bs.phase == Phase::AiThinking => {
                if bs.first_plan.is_none() {
                    bs.first_plan = Some((plan.objective.clone(), plan.personal.clone()));
                }
                bs.plan = Some(*plan);
                let pause = if test.is_some() { 0.3 } else { settings.pause_secs.max(0.6) };
                bs.phase = Phase::AiShow(pause);
                bs.version += 1;
                bs.paint += 1;
                sfx.play(Sound::AiSearchDone);
            }
            _ => {}
        }
    }
}

/// Knowledge as it was before the shooter's shot number `n` (0-based).
fn knowledge_before(g: &Game, side: usize, n: usize) -> Knowledge {
    let mut k = Knowledge::default();
    let them = &g.sides[1 - side].fleet;
    for &(c, shot) in &g.sides[side].shots[..n] {
        let revealed = match shot {
            Shot::Sunk(i) => Some(them.ships[i]),
            _ => None,
        };
        k.record(c, shot, revealed);
    }
    k
}

fn record_accuracy(bs: &mut Bs, r: &Rating) {
    let v = 100.0 * if r.best.1 > 0.0 { (r.p / r.best.1).min(1.0) as f32 } else { 1.0 };
    bs.accuracy.record(v);
    crate::profile::observe(GAME, "accuracy", v);
}

fn observe(bs: &mut Bs, key: &str, v: f32) {
    if let Some((_, m)) = bs.features.iter_mut().find(|(k, _)| *k == key) {
        m.record(v);
    }
    crate::profile::observe(GAME, key, v);
}

fn shot_sound(sfx: &crate::sound::Sfx, shot: Shot) {
    sfx.play(Sound::Whoosh);
    let s = match shot {
        Shot::Miss => Sound::Splash,
        Shot::Hit => Sound::Explosion,
        Shot::Sunk(_) => Sound::ShipSunk,
    };
    sfx.send(audio::Play::new(s).after(0.28));
}

#[derive(Component)]
struct Pulse(f32);

fn fire_human(bs: &mut Bs, c: usize, settings: &Settings, sfx: &crate::sound::Sfx, commands: &mut Commands, cells: &Query<(Entity, &GridCell)>) {
    if bs.phase != Phase::Human {
        return;
    }
    let Some(g) = bs.game.as_mut() else { return };
    let before = g.sides[0].knowledge.clone();
    if before.marks[c] != Mark::Unknown {
        sfx.play(Sound::Error);
        return;
    }
    let Some(shot) = g.fire(c) else { return };
    let sunk_name = if let Shot::Sunk(i) = shot { Some(NAMES[i]) } else { None };
    let targeting = before.marks.contains(&Mark::Hit);
    shot_sound(sfx, shot);
    let rating = bs.coach.as_ref().filter(|(t, _)| *t == bs.turn).map(|(_, post)| rate(post, &before, c));
    if let Some(r) = &rating {
        record_accuracy(bs, r);
    }
    if targeting {
        let adjacent = neighbours(c).any(|n| before.marks[n] == Mark::Hit);
        observe(bs, "follows_up_hits", if adjacent { 100.0 } else { 0.0 });
    } else {
        observe(bs, "edge_shots", if on_edge(c) { 100.0 } else { 0.0 });
    }
    if let Some(r) = &rating {
        sfx.send(audio::Play::new(crate::sound::class_sound(r.class)).after(0.6));
    }
    let share = bs.share();
    bs.shots.push(ShotRec { by_human: true, cell: c, shot, sunk_name, rating, share });
    pulse_cell(commands, cells, 1, c);
    bs.turn += 1;
    bs.coach = None;
    bs.view = None;
    after_shot(bs, settings, sfx);
}

fn after_shot(bs: &mut Bs, settings: &Settings, sfx: &crate::sound::Sfx) {
    let Some(g) = &bs.game else { return };
    if let Some(w) = g.winner() {
        sfx.send(audio::Play::new(if w == 0 { Sound::Victory } else { Sound::Defeat }).after(0.9));
        learn_from_game(bs);
        bs.phase = Phase::Over;
    } else if g.to_move == 1 {
        bs.phase = Phase::AiThinking;
        start_ai(bs, settings.difficulty, sfx);
    } else {
        bs.phase = Phase::Human;
        start_coach(bs);
    }
    bs.version += 1;
    bs.paint += 1;
}

fn neighbours(c: usize) -> impl Iterator<Item = usize> {
    let (r, col) = ((c / N) as i32, (c % N) as i32);
    [(-1, 0), (1, 0), (0, -1), (0, 1)].into_iter().filter_map(move |(dr, dc)| {
        let (nr, nc) = (r + dr, col + dc);
        (0..N as i32).contains(&nr).then_some(()).filter(|_| (0..N as i32).contains(&nc)).map(|_| (nr * N as i32 + nc) as usize)
    })
}

fn on_edge(c: usize) -> bool {
    let (r, col) = (c / N, c % N);
    r == 0 || col == 0 || r == N - 1 || col == N - 1
}

/// At the end of a game both fleets are revealed: learn your placement and opening shots,
/// and measure how much the learned prior helped against this fleet.
fn learn_from_game(bs: &mut Bs) {
    let Some(g) = bs.game.clone() else { return };
    let fleet = &g.sides[0].fleet;
    let cells: Vec<usize> = fleet.ships.iter().flat_map(|p| p.cells().collect::<Vec<_>>()).collect();
    let occ = fleet.occupied();
    for c in 0..CELLS {
        crate::profile::observe(GAME, &format!("occ_{c}"), if occ >> c & 1 == 1 { 100.0 } else { 0.0 });
    }
    let edge = cells.iter().filter(|&&c| on_edge(c)).count() as f32 / cells.len() as f32;
    observe(bs, "edge_ships", edge * 100.0);
    let horiz = fleet.ships.iter().filter(|p| p.horizontal).count() as f32 / fleet.ships.len() as f32;
    observe(bs, "horizontal_ships", horiz * 100.0);
    let early: Vec<usize> = g.sides[0].shots.iter().map(|s| s.0).take(EARLY_SHOTS).collect();
    for c in 0..CELLS {
        crate::profile::observe(GAME, &format!("shot_{c}"), if early.contains(&c) { 100.0 } else { 0.0 });
    }
    // Prediction quality: mean P(ship) the opening posterior gave your real ship cells,
    // learned prior over uniform. Above 100% means the model read your placement.
    if let Some((obj, Some(per))) = &bs.first_plan {
        let mean = |p: &Posterior| cells.iter().map(|&c| p.p[c]).sum::<f64>() / cells.len() as f64;
        let gain = mean(per) / mean(obj).max(1e-9);
        observe(bs, "model_gain", (gain * 100.0) as f32);
    }
}

fn place_ai_fleet(bs: &mut Bs, d: Difficulty) -> Fleet {
    let mut rng = Rng(bs.seed ^ 0xA5A5);
    let (heat, games) = shot_heat();
    match d {
        Difficulty::Hard | Difficulty::Expert if games > 0 => {
            let (f, e, avg) = ai::avoiding(&heat, &mut rng, if d == Difficulty::Expert { 800 } else { 250 });
            bs.placement_note = Some((e, avg));
            f
        }
        _ => Fleet::random(&mut rng, |_| 1.0),
    }
}

fn start_battle(bs: &mut Bs, settings: &Settings, sfx: &crate::sound::Sfx) {
    let Some(human) = bs.placed_fleet() else {
        sfx.play(Sound::Error);
        return;
    };
    bs.prior_games = crate::profile::agg(GAME, "occ_0").n;
    let ai = place_ai_fleet(bs, settings.difficulty);
    bs.game = Some(Game::new(human, ai));
    bs.phase = Phase::Human;
    sfx.send(audio::Play::new(Sound::MatchStart).after(0.05));
    start_coach(bs);
    bs.version += 1;
    bs.paint += 1;
}

fn random_fleet(bs: &mut Bs) {
    bs.seed = bs.seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    let f = Fleet::random(&mut Rng(bs.seed), |_| 1.0);
    for (i, p) in f.ships.into_iter().enumerate() {
        bs.placing[i] = Some(p);
    }
    bs.paint += 1;
    bs.version += 1;
}

#[allow(clippy::too_many_arguments)]
fn on_action(
    ev: On<Activate>,
    actions: Query<&UiAction>,
    state: Res<State<AppState>>,
    mut bs: ResMut<Bs>,
    mut settings: ResMut<Settings>,
    sfx: Res<crate::sound::Sfx>,
    mut commands: Commands,
    cells: Query<(Entity, &GridCell)>,
) {
    if *state.get() != AppState::Battleship {
        return;
    }
    let Ok(&action) = actions.get(ev.entity) else { return };
    match action {
        UiAction::NewGame => bs.restart(),
        UiAction::CycleDifficulty => settings.difficulty = settings.difficulty.next(),
        UiAction::ToggleCoach => {
            bs.show_coach = !bs.show_coach;
            bs.paint += 1;
        }
        UiAction::ToggleAiView => {
            bs.show_ai = !bs.show_ai;
            bs.paint += 1;
        }
        UiAction::ShipSelect(i) if bs.phase == Phase::Placing => {
            bs.selected = i as usize;
            bs.version += 1;
            bs.paint += 1;
        }
        UiAction::RotateShip if bs.phase == Phase::Placing => {
            bs.horizontal = !bs.horizontal;
            bs.paint += 1;
            bs.version += 1;
        }
        UiAction::RandomFleet if bs.phase == Phase::Placing => random_fleet(&mut bs),
        UiAction::StartBattle if bs.phase == Phase::Placing => start_battle(&mut bs, &settings, &sfx),
        UiAction::Cell(id) => {
            let (grid, c) = ((id / 100) as usize, (id % 100) as usize);
            match (bs.phase, grid) {
                (Phase::Placing, 0) => place_at(&mut bs, c, &sfx),
                (Phase::Human, 1) => fire_human(&mut bs, c, &settings, &sfx, &mut commands, &cells),
                _ => {}
            }
        }
        UiAction::HistoryNav(nav) => {
            bs.view = nav.apply(bs.view, bs.shots.len());
            bs.version += 1;
            bs.paint += 1;
        }
        UiAction::Inspect(i) => {
            bs.view = (i < bs.shots.len()).then_some(i);
            bs.version += 1;
            bs.paint += 1;
        }
        _ => {}
    }
}

/// Click a placed ship to pick it up; click water to put the selected ship there.
fn place_at(bs: &mut Bs, c: usize, sfx: &crate::sound::Sfx) {
    if let Some(i) = bs.placing.iter().position(|p| p.is_some_and(|p| p.mask() >> c & 1 == 1)) {
        bs.placing[i] = None;
        bs.selected = i;
        sfx.play(Sound::PieceSelect);
    } else {
        let p = bs.candidate(c);
        if bs.valid(&p) {
            bs.placing[bs.selected] = Some(p);
            sfx.play(Sound::PiecePlace);
            if let Some(next) = bs.placing.iter().position(Option::is_none) {
                bs.selected = next;
            }
        } else {
            sfx.play(Sound::Error);
        }
    }
    bs.paint += 1;
    bs.version += 1;
}

fn tick(mut bs: ResMut<Bs>, settings: Res<Settings>, time: Res<Time>, sfx: Res<crate::sound::Sfx>, mut commands: Commands, cells: Query<(Entity, &GridCell)>) {
    let Phase::AiShow(t) = bs.phase else { return };
    let t = t - time.delta_secs();
    if t > 0.0 {
        bs.phase = Phase::AiShow(t);
        return;
    }
    let Some(plan) = bs.plan.as_ref() else { return };
    let choice = plan.choice;
    let Some(g) = bs.game.as_mut() else { return };
    let before = g.sides[1].knowledge.clone();
    // Stale-action guard: the chosen cell must still be unknown and it must be the AI's turn.
    if g.to_move != 1 || before.marks[choice] != Mark::Unknown {
        bs.phase = Phase::AiThinking;
        start_ai(&mut bs, settings.difficulty, &sfx);
        return;
    }
    let Some(shot) = g.fire(choice) else { return };
    shot_sound(&sfx, shot);
    let rating = bs.plan.as_ref().map(|p| rate(&p.objective, &before, choice));
    let sunk_name = if let Shot::Sunk(i) = shot { Some(NAMES[i]) } else { None };
    let share = bs.share();
    bs.shots.push(ShotRec { by_human: false, cell: choice, shot, sunk_name, rating, share });
    pulse_cell(&mut commands, &cells, 0, choice);
    bs.turn += 1;
    bs.view = None;
    after_shot(&mut bs, &settings, &sfx);
}

fn keys(keys: Res<ButtonInput<KeyCode>>, mut bs: ResMut<Bs>) {
    if bs.phase == Phase::Placing && keys.just_pressed(KeyCode::KeyR) {
        bs.horizontal = !bs.horizontal;
        bs.paint += 1;
    }
    if let Some(nav) = Nav::from_keys(&keys) {
        bs.view = nav.apply(bs.view, bs.shots.len());
        bs.version += 1;
        bs.paint += 1;
    }
}

#[derive(Component, Clone, Copy)]
struct GridCell {
    grid: usize,
    idx: usize,
}
#[derive(Component)]
struct Dot;
#[derive(Component)]
struct ShipLayer(usize);
#[derive(Component)]
struct HeroRoot;
#[derive(Component)]
struct AnalysisRoot;
#[derive(Component)]
struct FleetRoot;
#[derive(Component)]
struct StatsRoot;
#[derive(Component)]
struct ControlsRoot;
#[derive(Component)]
struct StatusText;
#[derive(Component)]
struct Slot;

fn spawn(mut commands: Commands, mut bs: ResMut<Bs>) {
    bs.version += 1;
    bs.paint += 1;
    let content = crate::screen_root(&mut commands, AppState::Battleship);
    let left =
        commands.spawn((Node { flex_direction: FlexDirection::Column, row_gap: px(20), flex_grow: 1.0, min_width: px(0), ..default() }, ChildOf(content))).id();
    let board = commands
        .spawn((
            card(),
            ChildOf(left),
            children![
                (
                    Node { justify_content: JustifyContent::SpaceBetween, align_items: AlignItems::Center, ..default() },
                    children![mono(GAME, 13.0, MUTED), icon_button(UiAction::NewGame, icons::REFRESH)]
                ),
                (mono("", 12.0, MUTED), StatusText),
            ],
        ))
        .id();
    commands.entity(board).entry::<Node>().and_modify(|mut n| {
        n.flex_grow = 1.0;
        n.min_height = px(0);
    });
    let area = commands
        .spawn((
            Node {
                flex_direction: FlexDirection::Column,
                row_gap: px(14),
                flex_grow: 1.0,
                justify_content: JustifyContent::Center,
                align_items: AlignItems::Center,
                ..default()
            },
            ChildOf(board),
        ))
        .id();
    let grids = commands.spawn((Node { column_gap: px(36), ..default() }, ChildOf(area))).id();
    for (g, title) in [(0, "Your waters"), (1, "Target")] {
        let col = commands
            .spawn((Node { flex_direction: FlexDirection::Column, row_gap: px(10), align_items: AlignItems::Center, ..default() }, ChildOf(grids)))
            .id();
        commands.spawn((mono(spaced(title), 11.0, MUTED), ChildOf(col)));
        let side = N as f32 * CELL + (N - 1) as f32 * GAP;
        let holder = commands.spawn((Node { width: px(side), height: px(side), ..default() }, ChildOf(col))).id();
        // Ships are drawn underneath the grid; ship cells are transparent so hulls show through.
        commands.spawn((
            ShipLayer(g),
            bevy::picking::Pickable::IGNORE,
            Node { position_type: PositionType::Absolute, width: px(side), height: px(side), ..default() },
            ChildOf(holder),
        ));
        let grid = commands
            .spawn((
                Node {
                    display: Display::Grid,
                    grid_template_columns: RepeatedGridTrack::px(N as u16, CELL),
                    grid_template_rows: RepeatedGridTrack::px(N as u16, CELL),
                    row_gap: px(GAP),
                    column_gap: px(GAP),
                    ..default()
                },
                ChildOf(holder),
            ))
            .id();
        for idx in 0..CELLS {
            commands.spawn((
                Button,
                Hovered::default(),
                UiAction::Cell((g * 100 + idx) as u16),
                GridCell { grid: g, idx },
                Node {
                    justify_content: JustifyContent::Center,
                    align_items: AlignItems::Center,
                    border: UiRect::all(px(2)),
                    border_radius: BorderRadius::all(px(6)),
                    ..default()
                },
                BackgroundColor(INSET),
                BorderColor::all(Color::NONE),
                UiTransform::default(),
                ChildOf(grid),
                children![(
                    Dot,
                    bevy::picking::Pickable::IGNORE,
                    Node { width: px(12), height: px(12), border_radius: BorderRadius::MAX, ..default() },
                    BackgroundColor(Color::NONE)
                )],
            ));
        }
    }
    commands.spawn((
        Node {
            column_gap: px(8),
            row_gap: px(8),
            min_height: px(40),
            max_width: px(980),
            flex_wrap: FlexWrap::Wrap,
            justify_content: JustifyContent::Center,
            align_items: AlignItems::Center,
            ..default()
        },
        ControlsRoot,
        ChildOf(area),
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
    commands.spawn((card(), FleetRoot, ChildOf(right))).entry::<Node>().and_modify(|mut n| n.min_height = px(120));
    let toggles = commands.spawn((Node { justify_content: JustifyContent::SpaceBetween, ..default() }, ChildOf(right))).id();
    for t in [toggle(UiAction::CycleDifficulty, icons::BRAIN), toggle(UiAction::ToggleAiView, icons::EYE_OFF), toggle(UiAction::ToggleCoach, icons::SHIP)] {
        commands.spawn((t, ChildOf(toggles)));
    }
}

fn hover(mut bs: ResMut<Bs>, cells: Query<(&GridCell, &Hovered), Changed<Hovered>>) {
    for (cell, h) in &cells {
        if cell.grid == 0 && bs.phase == Phase::Placing {
            let new = if h.get() { Some(cell.idx) } else { bs.hover.filter(|&x| x != cell.idx) };
            if new != bs.hover {
                bs.hover = new;
                bs.paint += 1;
            }
        }
    }
}

fn mix(a: Color, b: Color, t: f32) -> Color {
    let (a, b) = (a.to_srgba(), b.to_srgba());
    let t = t.clamp(0.0, 1.0);
    Color::srgb(a.red + (b.red - a.red) * t, a.green + (b.green - a.green) * t, a.blue + (b.blue - a.blue) * t)
}

const HULL: Color = Color::srgb(0.62, 0.62, 0.63);
const DECK: Color = Color::srgb(0.30, 0.30, 0.31);

/// Ships drawn on a grid as (fleet index, placement): your fleet (or the one being
/// placed); on the target grid only ships that are public: sunk ones, and all at the end.
fn shown_ships(bs: &Bs, grid: usize) -> Vec<(usize, Placement)> {
    match (&bs.game, grid) {
        (Some(g), 0) => g.sides[0].fleet.ships.iter().copied().enumerate().collect(),
        (None, 0) => bs.placing.iter().enumerate().filter_map(|(i, p)| p.map(|p| (i, p))).collect(),
        (Some(g), _) => {
            let f = &g.sides[1].fleet;
            (0..f.ships.len()).filter(|&i| bs.phase == Phase::Over || f.sunk(i)).map(|i| (i, f.ships[i])).collect()
        }
        _ => Vec::new(),
    }
}

/// Deck detail for one ship type: (offset along the hull 0..1, length share, kind).
/// Kind 0 = turret, 1 = superstructure block, 2 = flight-deck stripe, 3 = conning tower.
fn deck_layout(ship: usize) -> &'static [(f32, f32, u8)] {
    match ship {
        0 => &[(0.06, 0.66, 2), (0.76, 0.14, 1)],
        1 => &[(0.12, 0.0, 0), (0.26, 0.0, 0), (0.42, 0.18, 1), (0.74, 0.0, 0)],
        2 => &[(0.18, 0.0, 0), (0.42, 0.24, 1), (0.76, 0.0, 0)],
        3 => &[(0.40, 0.22, 3)],
        _ => &[(0.22, 0.26, 1), (0.66, 0.0, 0)],
    }
}

/// Rebuilds the ship silhouettes when the fleet changes.
fn draw_ships(
    mut commands: Commands,
    bs: Res<Bs>,
    mut last: Local<Vec<(usize, Placement)>>,
    layers: Query<(Entity, &ShipLayer)>,
    added: Query<(), Added<ShipLayer>>,
) {
    let now: Vec<(usize, Placement)> = [0, 1].iter().flat_map(|&g| shown_ships(&bs, g).into_iter().map(move |(i, p)| (g * 10 + i, p))).collect();
    if *last == now && added.is_empty() {
        return;
    }
    *last = now;
    for (layer, &ShipLayer(g)) in &layers {
        commands.entity(layer).despawn_children();
        for (i, p) in shown_ships(&bs, g) {
            spawn_ship(&mut commands, layer, i, p);
        }
    }
}

fn spawn_ship(commands: &mut Commands, layer: Entity, ship: usize, p: Placement) {
    let (r, c) = (p.start as usize / N, p.start as usize % N);
    let long = p.len as f32 * CELL + (p.len as f32 - 1.0) * GAP - 6.0;
    let sub = ship == 3;
    let thick = if sub { CELL * 0.52 } else { CELL * 0.7 };
    let inset = (CELL - thick) / 2.0;
    let (w, h) = if p.horizontal { (long, thick) } else { (thick, long) };
    // Bow (fully rounded) points right or down; the stern is squarer.
    let (bow, stern) = (px(thick), px(if sub { thick } else { 7.0 }));
    let radius = if p.horizontal {
        BorderRadius { top_left: stern.into(), bottom_left: stern.into(), top_right: bow.into(), bottom_right: bow.into() }
    } else {
        BorderRadius { top_left: stern.into(), top_right: stern.into(), bottom_left: bow.into(), bottom_right: bow.into() }
    };
    let hull = commands
        .spawn((
            bevy::picking::Pickable::IGNORE,
            Node {
                position_type: PositionType::Absolute,
                left: px(c as f32 * (CELL + GAP) + if p.horizontal { 3.0 } else { inset }),
                top: px(r as f32 * (CELL + GAP) + if p.horizontal { inset } else { 3.0 }),
                width: px(w),
                height: px(h),
                border_radius: radius,
                ..default()
            },
            BackgroundColor(HULL),
            ChildOf(layer),
        ))
        .id();
    for &(at, len, kind) in deck_layout(ship) {
        let along = at * long;
        let (size_long, size_cross) = match kind {
            0 => (thick * 0.42, thick * 0.42),
            3 => (len * long, thick * 0.5),
            2 => (len * long, thick * 0.16),
            _ => (len * long, thick * 0.5),
        };
        let cross = (thick - size_cross) / 2.0;
        let (left, top, w, h) = if p.horizontal { (along, cross, size_long, size_cross) } else { (cross, along, size_cross, size_long) };
        commands.spawn((
            bevy::picking::Pickable::IGNORE,
            Node {
                position_type: PositionType::Absolute,
                left: px(left),
                top: px(top),
                width: px(w),
                height: px(h),
                border_radius: if kind == 0 { BorderRadius::MAX } else { BorderRadius::all(px(3)) },
                ..default()
            },
            BackgroundColor(DECK),
            ChildOf(hull),
        ));
    }
}

/// Colours every cell from the game state; cells are spawned once and only repainted.
#[allow(clippy::type_complexity)]
fn paint(
    bs: Res<Bs>,
    mut last: Local<u64>,
    mut cells: Query<(&GridCell, &Children, &mut BackgroundColor, &mut BorderColor), Without<Dot>>,
    mut dots: Query<&mut BackgroundColor, With<Dot>>,
    added: Query<(), Added<GridCell>>,
) {
    if *last == bs.paint && added.is_empty() {
        return;
    }
    *last = bs.paint;
    // In review, show the boards as they were after the reviewed shot.
    let upto = bs.view.map(|v| v + 1);
    let marks = |side: usize| -> Knowledge {
        match (&bs.game, upto) {
            (Some(g), Some(n)) => {
                let count = bs.shots[..n].iter().filter(|s| s.by_human == (side == 0)).count();
                knowledge_before(g, side, count)
            }
            (Some(g), None) => g.sides[side].knowledge.clone(),
            _ => Knowledge::default(),
        }
    };
    let (mine, theirs) = (marks(1), marks(0));
    let preview = (bs.phase == Phase::Placing).then_some(bs.hover).flatten().map(|h| {
        let p = bs.candidate(h);
        (p.mask(), bs.valid(&p))
    });
    let own_ships = match &bs.game {
        Some(g) => g.sides[0].fleet.occupied(),
        None => bs.placing.iter().flatten().fold(0, |m, p| m | p.mask()),
    };
    // The AI's posterior over your waters is shown while it presents its candidates.
    let ai_heat = bs.plan.as_ref().filter(|_| bs.show_ai && matches!(bs.phase, Phase::AiShow(_)) && bs.view.is_none()).map(|p| p.used().p);
    let coach = bs.coach.as_ref().filter(|_| bs.show_coach && bs.phase == Phase::Human && bs.view.is_none()).map(|(_, p)| p.p);
    let shown_ai_ships = shown_ships(&bs, 1).iter().fold(0u128, |m, (_, p)| m | p.mask());
    let last_shot = upto.map_or(bs.shots.last(), |n| bs.shots.get(n - 1)).map(|s| (if s.by_human { 1 } else { 0 }, s.cell));
    for (cell, children, mut bg, mut border) in &mut cells {
        let c = cell.idx;
        let k = if cell.grid == 0 { &mine } else { &theirs };
        let mark = k.marks[c];
        let mut color = INSET;
        let mut dot = Color::NONE;
        let ship_here = if cell.grid == 0 { own_ships >> c & 1 == 1 } else { shown_ai_ships >> c & 1 == 1 };
        if cell.grid == 0 {
            if let (Some(h), Mark::Unknown) = (ai_heat, mark) {
                color = mix(color, Color::WHITE, (h[c] as f32 * 1.6).min(0.85));
            }
            if let Some((m, ok)) = preview
                && m >> c & 1 == 1
            {
                color = if ok { CARD_LIGHT } else { RED };
            }
        } else {
            if let (Some(h), Mark::Unknown) = (coach, mark) {
                color = mix(color, Color::WHITE, (h[c] as f32 * 1.6).min(0.85));
            }
        }
        match mark {
            Mark::Miss => dot = FAINT,
            Mark::Hit => dot = RED,
            Mark::Sunk => {
                color = mix(INSET, RED, 0.45);
                dot = RED;
            }
            Mark::Unknown => {}
        }
        let previewed = cell.grid == 0 && preview.is_some_and(|(m, _)| m >> c & 1 == 1);
        bg.0 = if ship_here && !previewed {
            // Let the hull show through: tint it instead of covering it.
            match (mark, ai_heat.filter(|_| cell.grid == 0)) {
                (Mark::Sunk, _) | (Mark::Hit, _) => Color::srgba(0.9, 0.19, 0.18, 0.35),
                (Mark::Unknown, Some(h)) => Color::srgba(1.0, 1.0, 1.0, (h[c] as f32 * 1.0).min(0.45)),
                _ => Color::NONE,
            }
        } else {
            color
        };
        let selected_ai_cell = matches!(bs.phase, Phase::AiShow(_)) && cell.grid == 0 && bs.plan.as_ref().is_some_and(|p| p.choice == c);
        let is_last = last_shot == Some((cell.grid, c));
        *border = BorderColor::all(if selected_ai_cell {
            RED
        } else if is_last {
            Color::WHITE
        } else {
            Color::NONE
        });
        if let Some(&d) = children.first()
            && let Ok(mut dbg) = dots.get_mut(d)
        {
            dbg.0 = dot;
        }
    }
}

fn pulse_cell(commands: &mut Commands, cells: &Query<(Entity, &GridCell)>, grid: usize, c: usize) {
    if let Some((e, _)) = cells.iter().find(|(_, g)| g.grid == grid && g.idx == c) {
        commands.entity(e).insert(Pulse(0.0));
    }
}

/// A short scale pulse on the cell that was just shot.
fn pulse(mut commands: Commands, time: Res<Time>, motion: Res<crate::anim::Motion>, mut q: Query<(Entity, &mut Pulse, &mut UiTransform)>) {
    let dur = motion.dur(0.32).max(0.001);
    for (e, mut p, mut tf) in &mut q {
        p.0 += time.delta_secs();
        let t = (p.0 / dur).min(1.0);
        let s = 1.0 + 0.35 * (1.0 - t) * (t * std::f32::consts::PI).sin().abs().max(1.0 - t);
        tf.scale = Vec2::splat(s);
        if t >= 1.0 {
            tf.scale = Vec2::ONE;
            commands.entity(e).remove::<Pulse>();
        }
    }
}

fn pill(action: UiAction, label: &str, on: bool) -> impl Bundle {
    (
        Button,
        Hovered::default(),
        action,
        Node { padding: UiRect::axes(px(16), px(10)), border_radius: BorderRadius::MAX, ..default() },
        BackgroundColor(if on { Color::WHITE } else { HOLE }),
        children![mono(label, 11.0, if on { CARD } else { MUTED })],
    )
}

fn row(commands: &mut Commands, parent: Entity, left: String, right: String, hi: bool) {
    commands.spawn((
        Node { justify_content: JustifyContent::SpaceBetween, padding: UiRect::axes(px(10), px(5)), border_radius: BorderRadius::all(px(10)), ..default() },
        BackgroundColor(if hi { HOLE } else { Color::NONE }),
        ChildOf(parent),
        children![text(left, 14.0, if hi { TEXT } else { MUTED }), mono(right, 11.0, if hi { TEXT } else { MUTED })],
    ));
}

fn shot_label(s: &ShotRec) -> String {
    let what = match s.shot {
        Shot::Miss => "miss".to_string(),
        Shot::Hit => "hit".to_string(),
        Shot::Sunk(_) => format!("sank {}", s.sunk_name.unwrap_or("ship")),
    };
    format!("{} {what}", cell_name(s.cell))
}

fn pct_ci(p: f64, n: u32) -> String {
    if n == 0 {
        return format!("{:.0}% (fallback)", p * 100.0);
    }
    ConfidenceEstimate { kind: ConfidenceKind::BehaviouralPrediction, value: p as f32, basis: ConfidenceBasis::Sampled { samples: n } }.label()
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn rebuild(
    mut commands: Commands,
    bs: Res<Bs>,
    settings: Res<Settings>,
    mut last: Local<(u64, u8)>,
    hero: Query<Entity, With<HeroRoot>>,
    analysis: Query<Entity, With<AnalysisRoot>>,
    fleet_root: Query<Entity, With<FleetRoot>>,
    stats: Query<Entity, With<StatsRoot>>,
    controls: Query<Entity, With<ControlsRoot>>,
    history: Query<Entity, With<HistoryRoot>>,
    mut status: Query<&mut Text, With<StatusText>>,
) {
    let key = (bs.version, settings.difficulty as u8);
    if *last == key && status.iter().next().is_some_and(|t| !t.0.is_empty()) {
        return;
    }
    *last = key;
    let afloat = |side: usize| bs.game.as_ref().map_or(5, |g| (0..5).filter(|&i| !g.sides[side].fleet.sunk(i)).count());
    if let Ok(mut s) = status.single_mut() {
        s.0 = match bs.phase {
            Phase::Placing => {
                format!("Place your fleet: click a cell, R or Rotate to turn, click a ship to pick it up (* = not placed)  /  placing {}", NAMES[bs.selected])
            }
            Phase::Human => format!("Your shot  /  your ships afloat {}  /  AI ships afloat {}", afloat(0), afloat(1)),
            Phase::AiThinking | Phase::AiShow(_) => format!("AI targeting  /  your ships afloat {}  /  AI ships afloat {}", afloat(0), afloat(1)),
            Phase::Over => match bs.game.as_ref().and_then(Game::winner) {
                Some(0) => "YOU WIN  /  every AI ship sunk".into(),
                _ => "AI WINS  /  your fleet is sunk; the AI's remaining ships are shown".into(),
            },
        };
    }

    if let Ok(e) = controls.single() {
        commands.entity(e).despawn_children();
        if bs.phase == Phase::Placing {
            for (i, name) in NAMES.iter().enumerate() {
                let label = format!("{name} {}{}", FLEET[i], if bs.placing[i].is_none() { " *" } else { "" });
                let on = i == bs.selected;
                commands.spawn((pill(UiAction::ShipSelect(i as u8), &label, on), ChildOf(e)));
            }
            commands.spawn((pill(UiAction::RotateShip, if bs.horizontal { "Rotate -" } else { "Rotate |" }, false), ChildOf(e)));
            commands.spawn((pill(UiAction::RandomFleet, "Random", false), ChildOf(e)));
            commands.spawn((pill(UiAction::StartBattle, "Start", bs.placed_fleet().is_some()), ChildOf(e)));
        } else if bs.phase == Phase::Over {
            commands.spawn((pill(UiAction::NewGame, "New game", true), ChildOf(e)));
        }
    }

    if let Ok(e) = hero.single() {
        commands.entity(e).despawn_children();
        commands.spawn((mono(spaced("Your hit rate"), 13.0, INK), ChildOf(e)));
        let (shots, hits) = bs.game.as_ref().map_or((0, 0), |g| (g.sides[0].shots.len(), g.sides[0].shots.iter().filter(|s| s.1 != Shot::Miss).count()));
        let n = if shots == 0 { "-".to_string() } else { format!("{:.0}%", 100.0 * hits as f32 / shots as f32) };
        if settings.dot_digits && shots > 0 {
            spawn_dots(&mut commands, e, &n, 11.0, TEXT);
        } else {
            commands.spawn((strong(n, 64.0, TEXT), ChildOf(e)));
        }
        let ai_shots = bs.game.as_ref().map_or(0, |g| g.sides[1].shots.len());
        commands.spawn((mono(format!("{hits} hits from {shots} shots  /  AI {ai_shots} shots"), 11.0, INK), ChildOf(e)));
    }

    if let Ok(e) = analysis.single() {
        commands.entity(e).despawn_children();
        let reviewed = bs.view.and_then(|i| bs.shots.get(i));
        if let (Phase::AiShow(_), None, Some(plan)) = (bs.phase, reviewed, &bs.plan) {
            let k = bs.game.as_ref().map(|g| g.sides[1].knowledge.clone()).unwrap_or_default();
            let used = plan.used();
            commands.spawn((card_header("AI candidates", Slot), ChildOf(e)));
            let prior = match &plan.personal {
                Some(_) => format!("Learned prior from {} of your earlier fleets.", bs.prior_games),
                None => "Uniform prior (no player model).".into(),
            };
            let src = if used.fallback {
                "No consistent fleet was sampled in time; single-ship placement counts used instead.".to_string()
            } else {
                format!("{} consistent fleets from {} sampled, {} ms. {prior}", used.samples, used.tries, used.ms)
            };
            commands.spawn((text(src, 12.0, MUTED), ChildOf(e)));
            for (c, p) in used.ranked(&k).into_iter().take(6) {
                let obj = plan.objective.p[c];
                let extra = if plan.personal.is_some() { format!("  /  uniform {:.0}%", obj * 100.0) } else { String::new() };
                row(
                    &mut commands,
                    e,
                    format!("{}{}", cell_name(c), if c == plan.choice { "  (chosen)" } else { "" }),
                    format!("{}{extra}", pct_ci(p, used.samples)),
                    c == plan.choice,
                );
            }
            if let Some(per) = &plan.personal {
                let gain = (per.p[plan.choice] - plan.objective.p[plan.choice]) * 100.0;
                commands.spawn((
                    text(format!("Adaptation changes the chosen cell's hit chance by {gain:+.1} points versus the uniform model."), 12.0, MUTED),
                    ChildOf(e),
                ));
            }
            if plan.temperature > 0.0 {
                commands.spawn((text("Easy samples its shot in proportion to P(ship) instead of always taking the top cell.", 12.0, MUTED), ChildOf(e)));
            }
        } else if bs.phase == Phase::AiThinking {
            commands.spawn((card_header("AI candidates", Slot), ChildOf(e)));
            let (n, tries, t0) = bs.progress;
            commands.spawn((
                text(format!("Sampling fleets consistent with your board: {n} accepted of {tries} tried, {} ms.", t0.elapsed().as_millis()), 13.0, MUTED),
                ChildOf(e),
            ));
        } else if let Some(s) = reviewed.or(bs.shots.last()) {
            let who = if s.by_human { "You" } else { "AI" };
            commands.spawn((card_header(if bs.view.is_some() { "Reviewed shot" } else { "Last shot" }, Slot), ChildOf(e)));
            match &s.rating {
                Some(r) => {
                    commands.spawn((
                        Node { column_gap: px(10), align_items: AlignItems::Center, ..default() },
                        ChildOf(e),
                        children![strong(r.class.name(), 24.0, class_color(r.class)), text(format!("{who}: {}", shot_label(s)), 14.0, MUTED)],
                    ));
                    let basis = if r.fallback { "placement counts".to_string() } else { format!("{} consistent fleets", r.samples) };
                    commands.spawn((
                        text(
                            format!(
                                "Hit chance {} against the best cell {} at {:.0}%, from what the shooter could see ({basis}). Rated on information, not luck.",
                                pct_ci(r.p, if r.fallback { 0 } else { r.samples }),
                                cell_name(r.best.0),
                                r.best.1 * 100.0
                            ),
                            12.0,
                            MUTED,
                        ),
                        ChildOf(e),
                    ));
                }
                None => {
                    commands.spawn((text(format!("{who}: {}. Rating this shot...", shot_label(s)), 13.0, MUTED), ChildOf(e)));
                }
            }
        } else {
            commands.spawn((card_header("Targeting analysis", Slot), ChildOf(e)));
            let (_, games) = learned_occupancy();
            let note = if games == 0 {
                "The AI has not seen any of your fleets yet, so Hard and Expert start with a uniform prior and learn from this game.".to_string()
            } else {
                format!("The AI has seen {games} of your fleets. Hard and Expert weight their targeting by where you tend to place ships.")
            };
            commands.spawn((text(note, 13.0, MUTED), ChildOf(e)));
        }
    }

    if let Ok(e) = fleet_root.single() {
        commands.entity(e).despawn_children();
        commands.spawn((card_header("Fleets", Slot), ChildOf(e)));
        if bs.game.is_none() {
            commands.spawn((text("Fleets deploy when you press Start. Ships may touch but not overlap.", 12.0, MUTED), ChildOf(e)));
        }
        if let Some(g) = &bs.game {
            for (side, name) in [(0, "Yours"), (1, "AI")] {
                let list: Vec<String> = (0..5).map(|i| format!("{}{}", NAMES[i], if g.sides[side].fleet.sunk(i) { " (sunk)" } else { "" })).collect();
                commands.spawn((text(format!("{name}: {}", list.join(", ")), 12.0, MUTED), ChildOf(e)));
            }
        }
        if let Some((exp, avg)) = bs.placement_note {
            commands.spawn((
                text(
                    format!("AI fleet placed away from your usual opening shots: {exp:.1} expected early hits versus {avg:.1} for a random fleet."),
                    12.0,
                    MUTED,
                ),
                ChildOf(e),
            ));
        }
    }

    if let Ok(e) = stats.single() {
        commands.entity(e).despawn_children();
        commands.spawn((card_header("Player behaviour", Slot), ChildOf(e)));
        for metric in std::iter::once(&bs.accuracy).chain(bs.features.iter().map(|(_, m)| m)) {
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
        let entries: Vec<HistoryEntry> = bs
            .shots
            .iter()
            .map(|s| HistoryEntry { label: shot_label(s), by_human: s.by_human, class: s.rating.as_ref().map(|r| r.class), human_win: Some(s.share) })
            .collect();
        history_ui::rebuild(&mut commands, e, &entries, bs.view, true);
    }
}

fn update_toggles(
    settings: Res<Settings>,
    bs: Res<Bs>,
    mut captions: Query<(&ToggleCaption, &mut Text)>,
    mut toggles: Query<(&UiAction, &Children, &mut BackgroundColor), With<Toggle>>,
    mut icon_colors: Query<&mut TextColor, Without<ToggleCaption>>,
) {
    for (cap, mut t) in &mut captions {
        let s = match cap.0 {
            UiAction::CycleDifficulty => settings.difficulty.name().to_uppercase(),
            UiAction::ToggleAiView => if bs.show_ai { "AI HEATMAP" } else { "HEATMAP OFF" }.into(),
            UiAction::ToggleCoach => if bs.show_coach { "COACH ON" } else { "COACH OFF" }.into(),
            _ => continue,
        };
        if t.0 != s {
            t.0 = s;
        }
    }
    for (action, children, mut bg) in &mut toggles {
        let on = match action {
            UiAction::CycleDifficulty => settings.difficulty != Difficulty::Easy,
            UiAction::ToggleAiView => bs.show_ai,
            UiAction::ToggleCoach => bs.show_coach,
            _ => continue,
        };
        if let Some(&child) = children.first()
            && let Ok(mut color) = icon_colors.get_mut(child)
        {
            paint_toggle(&mut bg, &mut color, on);
        }
    }
}

/// Self-test: random fleet, the bot fires at the coach posterior's best cell; screenshots
/// while the AI shows its candidates, at the end, and while reviewing.
#[allow(clippy::too_many_arguments)]
fn self_test(
    mut commands: Commands,
    mut t: ResMut<crate::turn_screen::SelfTest>,
    mut bs: ResMut<Bs>,
    settings: Res<Settings>,
    sfx: Res<crate::sound::Sfx>,
    time: Res<Time>,
    cells: Query<(Entity, &GridCell)>,
    mut exit: MessageWriter<AppExit>,
) {
    use bevy::render::view::screenshot::{Screenshot, save_to_disk};
    t.timer += time.delta_secs();
    let dir = t.dir.clone();
    let mut shot = |name: &str| {
        commands.spawn(Screenshot::primary_window()).observe(save_to_disk(dir.join(name)));
    };
    match (t.step, bs.phase) {
        (0, Phase::Placing) if t.timer > 0.6 => {
            random_fleet(&mut bs);
            bs.hover = Some(55);
            bs.paint += 1;
            t.step = 1;
            t.timer = 0.0;
        }
        (1, Phase::Placing) if t.timer > 0.5 => {
            shot("0-placing.png");
            t.step = 7;
            t.timer = 0.0;
        }
        (7, Phase::Placing) if t.timer > 0.3 => {
            bs.hover = None;
            start_battle(&mut bs, &settings, &sfx);
            t.step = 2;
        }
        (2, Phase::AiShow(_)) if bs.shots.len() >= 16 => {
            shot("1-ai-candidates.png");
            t.step = 3;
        }
        (2 | 3, Phase::Human) if t.timer > 0.15 => {
            let ready = bs.coach.as_ref().is_some_and(|(tok, _)| *tok == bs.turn);
            if ready || t.timer > 1.5 {
                let k = bs.game.as_ref().map(|g| g.sides[0].knowledge.clone()).unwrap_or_default();
                let c = bs.coach.as_ref().and_then(|(_, p)| p.best(&k)).map(|x| x.0).or_else(|| k.unknown().next());
                if let Some(c) = c {
                    fire_human(&mut bs, c, &settings, &sfx, &mut commands, &cells);
                }
                t.timer = 0.0;
            }
        }
        (2 | 3, Phase::Over) => {
            t.step = 4;
            t.timer = 0.0;
        }
        (4, _) if t.timer > 1.0 => {
            shot("2-end.png");
            bs.view = Some(9);
            bs.version += 1;
            bs.paint += 1;
            t.step = 5;
            t.timer = 0.0;
        }
        (5, _) if t.timer > 0.6 => {
            shot("3-review.png");
            t.step = 6;
            t.timer = 0.0;
        }
        (6, _) if t.timer > 1.0 => {
            exit.write(AppExit::Success);
        }
        _ => {}
    }
}
