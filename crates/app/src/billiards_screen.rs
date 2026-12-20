//! 8-ball screen. Aim with the mouse, hold the left button to build power, release to
//! shoot. Physics runs at a fixed 240 Hz with render interpolation; table visuals come
//! from a fixed entity pool. The AI plans on a worker thread by simulating candidate
//! shots, then aims visibly and plays with its own execution noise. Every shot is
//! analysed off-thread against the best simulated alternative.

use crate::AppState;
use crate::theme::*;
use crate::turn_screen::{SelfTest, Settings};
use bevy::picking::Pickable;
use bevy::prelude::*;
use bevy::ui::RelativeCursorPosition;
use bevy::ui_widgets::Activate;
use billiards::Event;
use billiards::ai::{Plan, Progress, Rng, execute, params};
use billiards::analysis::{PlayerShots, ShotReport, analyse_shot};
use billiards::*;
use std::sync::Mutex;
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::time::Instant;

/// Table units → pixels.
const S: f32 = 1.0;
const RAIL: f32 = 18.0;
const AIM_DOTS: usize = 40;
const BRANCH_DOTS: usize = 16;
/// Seconds to go from no power to full power while the button is held.
const CHARGE_SECS: f32 = 1.1;
const AI_AIM_SECS: f32 = 0.9;
const STICK_LEN: f32 = 340.0;

pub struct BilliardsPlugin;

impl Plugin for BilliardsPlugin {
    fn build(&self, app: &mut App) {
        let (tx, rx) = sync_channel(64);
        app.init_resource::<Settings>()
            .init_resource::<PoolSettings>()
            .insert_resource(Worker { tx, rx: Mutex::new(rx) })
            .insert_resource(Pool::new(true))
            .add_systems(OnEnter(AppState::Billiards), (reset, spawn_screen, crate::anim::spawn_screen_fade))
            .add_systems(
                Update,
                (receive, drive_ai, input, simulate, render_table, update_panels, update_toggles, self_test.run_if(resource_exists::<SelfTest>))
                    .chain()
                    .run_if(in_state(AppState::Billiards)),
            )
            .add_systems(Update, drain.run_if(not(in_state(AppState::Billiards))))
            .add_observer(on_action);
    }
}

#[derive(Resource)]
struct PoolSettings {
    ai_view: bool,
    /// -0.6 draw, 0 stun, +0.6 follow.
    spin: f32,
}

impl Default for PoolSettings {
    fn default() -> Self {
        Self { ai_view: true, spin: 0.0 }
    }
}

enum Msg {
    Progress { game: u32, p: Progress },
    Planned { game: u32, plan: Box<Plan> },
    Analysed { game: u32, shot: usize, report: Box<ShotReport> },
}

#[derive(Resource)]
struct Worker {
    tx: SyncSender<Msg>,
    rx: Mutex<Receiver<Msg>>,
}

#[derive(Clone, Copy, PartialEq)]
enum Phase {
    /// Human has ball in hand: the cue ball follows the mouse until a click places it.
    Place,
    /// Human aiming; `charge` is Some(seconds held) while the button is down.
    Aim {
        charge: Option<f32>,
    },
    AiThinking,
    AiAiming {
        t: f32,
    },
    Rolling,
    Over,
}

struct ShotRecord {
    shooter: usize,
    result: ShotResult,
    report: Option<ShotReport>,
}

#[derive(Resource)]
pub struct Pool {
    game: Game,
    /// Last physics state, for interpolation.
    prev: [V2; 16],
    acc: f32,
    phase: Phase,
    game_id: u32,
    aim: f32,
    /// Waiting for the mouse button to be released before a new press counts.
    wait_release: bool,
    /// State and inputs of the shot being played.
    before: Option<(Game, Option<V2>, Shot)>,
    log: ShotLog,
    events: Vec<Event>,
    plan: Option<Plan>,
    progress: Option<Progress>,
    ai_shot: Option<Shot>,
    rng: Rng,
    shots: Vec<ShotRecord>,
    stats: [PlayerShots; 2],
    taunt: Option<(String, f32)>,
    version: u64,
    /// For scripted (self-test) play: a shot to fire on the next aim frame.
    script: Option<(Option<V2>, Shot)>,
    pub physics_ms: f32,
}

impl Pool {
    fn new(human_breaks: bool) -> Self {
        let game = Game::new(if human_breaks { 0 } else { 1 });
        let prev = std::array::from_fn(|i| game.table.balls[i].pos);
        Pool {
            phase: if human_breaks { Phase::Aim { charge: None } } else { Phase::AiThinking },
            game,
            prev,
            acc: 0.0,
            game_id: 0,
            aim: 0.0,
            wait_release: true,
            before: None,
            log: ShotLog::default(),
            events: Vec::with_capacity(64),
            plan: None,
            progress: None,
            ai_shot: None,
            rng: Rng::new(0x9001),
            shots: Vec::new(),
            stats: Default::default(),
            taunt: None,
            version: 0,
            script: None,
            physics_ms: 0.0,
        }
    }
    /// The AI is planning; the previous plan stays on screen until the new one arrives.
    fn searching(&self) -> bool {
        self.phase == Phase::AiThinking
    }
}

#[derive(Component)]
struct HeaderSlot;
#[derive(Component)]
struct Felt;
#[derive(Component)]
struct BallNode(usize);
#[derive(Component)]
struct AimDot(usize);
#[derive(Component)]
struct ObjDot(usize);
#[derive(Component)]
struct CueDot(usize);
#[derive(Component)]
struct GhostRing;
#[derive(Component)]
struct Stick;
#[derive(Component)]
struct Hero;
#[derive(Component)]
struct StatsBody;
#[derive(Component)]
struct CandList;
#[derive(Component)]
enum PoolText {
    Status,
    Caption,
    Power,
    Taunt,
    Decision,
    Reason,
    ShotClass,
    ShotSummary,
}

fn reset(mut pool: ResMut<Pool>, settings: Res<Settings>, mut seen: Local<u32>) {
    *seen += 1;
    *pool = Pool::new(settings.human_first);
    pool.game_id = *seen;
}

fn drain(worker: Res<Worker>) {
    worker.rx.lock().expect("worker channel poisoned").try_iter().for_each(drop);
}

fn disc(size: f32) -> Node {
    Node {
        position_type: PositionType::Absolute,
        left: px(HALF_W * S - size / 2.0),
        top: px(HALF_H * S - size / 2.0),
        width: px(size),
        height: px(size),
        border_radius: BorderRadius::MAX,
        justify_content: JustifyContent::Center,
        align_items: AlignItems::Center,
        ..default()
    }
}

fn ball_style(id: usize) -> (Color, Option<Color>, Color) {
    // (fill, border, number colour)
    match id {
        0 => (Color::WHITE, None, Color::NONE),
        8 => (RED, None, TEXT),
        1..=7 => (Color::srgb(0.66, 0.66, 0.66), None, INK),
        _ => (CARD, Some(TEXT), TEXT),
    }
}

fn spawn_screen(mut commands: Commands) {
    let content = crate::screen_root(&mut commands, AppState::Billiards);
    let left = commands
        .spawn((
            Node { flex_direction: FlexDirection::Column, row_gap: px(18), flex_grow: 1.0, min_width: px(0), min_height: px(0), ..default() },
            ChildOf(content),
        ))
        .id();
    let table_card = commands.spawn((card(), ChildOf(left))).id();
    commands.entity(table_card).entry::<Node>().and_modify(|mut n| n.flex_shrink = 0.0);
    commands.spawn((
        Node { align_items: AlignItems::Center, column_gap: px(14), ..default() },
        ChildOf(table_card),
        children![
            mono("Billiards  /  8-ball", 13.0, MUTED),
            (mono("", 12.0, TEXT), PoolText::Power),
            (Node { flex_grow: 1.0, justify_content: JustifyContent::FlexEnd, ..default() }, children![(mono_cased("", 12.0, TEXT), PoolText::Taunt)]),
            icon_button(UiAction::NewGame, icons::REFRESH),
        ],
    ));
    // Rails around the felt.
    let rails = commands
        .spawn((
            // Clips the cue stick at the outer edge of the rails.
            Node {
                padding: UiRect::all(px(RAIL)),
                align_self: AlignSelf::Center,
                border_radius: BorderRadius::all(px(22)),
                overflow: Overflow::clip(),
                ..default()
            },
            BackgroundColor(LINE),
            ChildOf(table_card),
        ))
        .id();
    let felt = commands
        .spawn((
            Felt,
            RelativeCursorPosition::default(),
            Node { width: px(2.0 * HALF_W * S), height: px(2.0 * HALF_H * S), ..default() },
            BackgroundColor(INSET),
            ChildOf(rails),
        ))
        .id();
    // Head string and foot spot.
    commands.spawn((
        Node {
            position_type: PositionType::Absolute,
            left: px((HALF_W + HEAD_SPOT.x) * S),
            top: px(0),
            width: px(1),
            height: px(2.0 * HALF_H * S),
            ..default()
        },
        BackgroundColor(LINE),
        Pickable::IGNORE,
        ChildOf(felt),
    ));
    let spot = 5.0;
    commands.spawn((
        Node { left: px((HALF_W + FOOT_SPOT.x) * S - spot / 2.0), top: px(HALF_H * S - spot / 2.0), ..disc(spot) },
        BackgroundColor(FAINT),
        Pickable::IGNORE,
        ChildOf(felt),
    ));
    for (i, p) in POCKETS.iter().enumerate() {
        let r = pocket_radius(i) * 0.78 * S;
        commands.spawn((
            Node { left: px((HALF_W + p.x) * S - r), top: px((HALF_H + p.y) * S - r), ..disc(2.0 * r) },
            BackgroundColor(Color::BLACK),
            Pickable::IGNORE,
            ChildOf(felt),
        ));
    }
    for i in 0..AIM_DOTS {
        commands.spawn((AimDot(i), disc(4.0), BackgroundColor(Color::NONE), Pickable::IGNORE, ChildOf(felt)));
    }
    for i in 0..BRANCH_DOTS {
        commands.spawn((ObjDot(i), disc(4.0), BackgroundColor(Color::NONE), Pickable::IGNORE, ChildOf(felt)));
        commands.spawn((CueDot(i), disc(3.0), BackgroundColor(Color::NONE), Pickable::IGNORE, ChildOf(felt)));
    }
    commands.spawn((
        GhostRing,
        Node { border: UiRect::all(px(1.5)), ..disc(2.0 * BALL_R * S) },
        BorderColor::all(Color::NONE),
        Pickable::IGNORE,
        ChildOf(felt),
    ));
    for id in 0..16 {
        let (fill, border, num) = ball_style(id);
        let d = 2.0 * BALL_R * S;
        let mut node = disc(d);
        if border.is_some() {
            node.border = UiRect::all(px(2));
        }
        let e =
            commands.spawn((BallNode(id), node, BackgroundColor(fill), BorderColor::all(border.unwrap_or(Color::NONE)), Pickable::IGNORE, ChildOf(felt))).id();
        if id != 0 {
            commands.spawn((strong(id.to_string(), 10.0, num), ChildOf(e)));
        }
    }
    commands.spawn((
        Stick,
        Node {
            position_type: PositionType::Absolute,
            left: px(HALF_W * S - STICK_LEN / 2.0),
            top: px(HALF_H * S - 3.0),
            width: px(STICK_LEN),
            height: px(6),
            border_radius: BorderRadius::all(px(3)),
            justify_content: JustifyContent::FlexEnd,
            ..default()
        },
        BackgroundColor(Color::srgb(0.78, 0.78, 0.78)),
        Pickable::IGNORE,
        ChildOf(felt),
        children![(Node { width: px(10), height: px(6), border_radius: BorderRadius::all(px(3)), ..default() }, BackgroundColor(MUTED), Pickable::IGNORE)],
    ));

    // Stats under the table.
    let stats = commands.spawn((card(), ChildOf(left))).id();
    commands.entity(stats).entry::<Node>().and_modify(|mut n| {
        n.flex_grow = 1.0;
        n.min_height = px(0);
        n.overflow = Overflow::clip();
    });
    commands.entity(stats).insert(children![card_header("Match stats", HeaderSlot), (scroll_area(), StatsBody)]);

    // Right column.
    let right = commands
        .spawn((
            Node { flex_direction: FlexDirection::Column, row_gap: px(16), width: px(440), flex_shrink: 0.0, min_height: px(0), ..default() },
            ChildOf(content),
        ))
        .id();
    commands.spawn((
        Node { flex_direction: FlexDirection::Column, row_gap: px(12), padding: UiRect::horizontal(px(6)), flex_shrink: 0.0, ..default() },
        ChildOf(right),
        children![(mono("", 15.0, INK), PoolText::Status), (Hero, Node::default()), (mono("", 12.0, INK), PoolText::Caption)],
    ));
    let thinking = commands.spawn(card()).id();
    commands.entity(thinking).entry::<Node>().and_modify(|mut n| {
        n.flex_grow = 1.0;
        n.min_height = px(0);
        n.overflow = Overflow::clip();
    });
    commands.entity(thinking).insert((
        ChildOf(right),
        children![
            card_header("AI decision", HeaderSlot),
            (
                scroll_area(),
                children![
                    (strong("", 22.0, TEXT), PoolText::Decision),
                    (text("", 13.0, MUTED), PoolText::Reason),
                    (Node { flex_direction: FlexDirection::Column, row_gap: px(4), ..default() }, CandList),
                ]
            ),
        ],
    ));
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
            mono("Last shot", 12.0, FAINT),
            (strong("", 26.0, INK), PoolText::ShotClass),
            (text("No shots yet.", 13.0, Color::srgb(0.25, 0.25, 0.25)), PoolText::ShotSummary)
        ],
    ));
    commands.spawn((
        Node { column_gap: px(2), justify_content: JustifyContent::SpaceBetween, flex_shrink: 0.0, ..default() },
        ChildOf(right),
        children![
            toggle(UiAction::CycleDifficulty, icons::BRAIN),
            toggle(UiAction::CycleSpin, icons::TUNE),
            toggle(UiAction::ToggleAiView, icons::TARGET),
            toggle(UiAction::ToggleTaunts, icons::CHAT),
            toggle(UiAction::ToggleDotDigits, icons::DOTS),
        ],
    ));
}

fn to_table(n: Vec2) -> V2 {
    v2(n.x * 2.0 * HALF_W, n.y * 2.0 * HALF_H)
}

fn begin_shot(pool: &mut Pool, place: Option<V2>, shot: Shot, sfx: &crate::sound::Sfx) {
    let mut before = pool.game.clone();
    if place.is_none() {
        before.ball_in_hand = false;
    }
    pool.before = Some((before, place, shot));
    if let Some(p) = place {
        pool.game.place_cue(p);
    }
    pool.game.ball_in_hand = false;
    pool.game.table.strike(shot);
    pool.log = ShotLog::default();
    pool.prev = std::array::from_fn(|i| pool.game.table.balls[i].pos);
    pool.acc = 0.0;
    pool.phase = Phase::Rolling;
    pool.version += 1;
    let cue = pool.game.table.balls[0].pos;
    sfx.send(audio::Play::new(audio::Sound::CueStrike).gain(0.3 + 0.7 * shot.power).pan(cue.x / HALF_W));
}

/// Mouse: aim follows the cursor, hold to charge, release to shoot. Ball in hand: click places.
fn input(
    mut pool: ResMut<Pool>,
    cursor: Query<&RelativeCursorPosition, With<Felt>>,
    mouse: Res<ButtonInput<MouseButton>>,
    time: Res<Time>,
    pool_settings: Res<PoolSettings>,
    sfx: Res<crate::sound::Sfx>,
) {
    if !mouse.pressed(MouseButton::Left) {
        pool.wait_release = false;
    }
    let target = cursor.single().ok().and_then(|c| c.normalized).filter(|n| n.x.abs() < 0.6 && n.y.abs() < 0.6).map(to_table);
    let over = cursor.single().is_ok_and(|c| c.cursor_over);
    match pool.phase {
        Phase::Place => {
            if let Some((place, shot)) = pool.script.take() {
                if let Some(p) = place {
                    pool.game.place_cue(p);
                }
                pool.script = Some((None, shot));
                pool.phase = Phase::Aim { charge: None };
                return;
            }
            if let Some(t) = target {
                let p = v2(t.x.clamp(-HALF_W + BALL_R, HALF_W - BALL_R), t.y.clamp(-HALF_H + BALL_R, HALF_H - BALL_R));
                if pool.game.table.can_place_cue(p) {
                    pool.game.table.balls[0].pos = p;
                    pool.game.table.balls[0].on_table = true;
                    pool.prev[0] = p;
                    if over && mouse.just_pressed(MouseButton::Left) && !pool.wait_release {
                        pool.phase = Phase::Aim { charge: None };
                        pool.wait_release = true;
                        sfx.play(audio::Sound::UiClick);
                    }
                }
            }
        }
        Phase::Aim { charge } => {
            if let Some((_, shot)) = pool.script.take() {
                pool.aim = shot.angle;
                let place = pool.game.ball_in_hand.then_some(pool.game.table.balls[0].pos);
                begin_shot(&mut pool, place, shot, &sfx);
                return;
            }
            if charge.is_none()
                && let Some(t) = target
            {
                let cue = pool.game.table.balls[0].pos;
                if (t - cue).len() > 1.0 {
                    pool.aim = angle_to(cue, t);
                }
            }
            match charge {
                None if over && mouse.just_pressed(MouseButton::Left) && !pool.wait_release => pool.phase = Phase::Aim { charge: Some(0.0) },
                Some(c) if mouse.pressed(MouseButton::Left) => pool.phase = Phase::Aim { charge: Some(c + time.delta_secs()) },
                Some(c) => {
                    let power = (c / CHARGE_SECS).clamp(0.05, 1.0);
                    let shot = Shot { angle: pool.aim, power, spin: pool_settings.spin };
                    let place = pool.game.ball_in_hand.then_some(pool.game.table.balls[0].pos);
                    begin_shot(&mut pool, place, shot, &sfx);
                }
                None => {}
            }
        }
        _ => {}
    }
}

fn simulate(mut pool: ResMut<Pool>, time: Res<Time>, worker: Res<Worker>, settings: Res<Settings>, sfx: Res<crate::sound::Sfx>) {
    use audio::{Play, Sound};
    let dt = time.delta_secs().min(0.1);
    if let Some((_, left)) = &mut pool.taunt {
        *left -= dt;
        if *left <= 0.0 {
            pool.taunt = None;
        }
    }
    if pool.phase != Phase::Rolling {
        return;
    }
    let started = Instant::now();
    pool.acc += dt;
    while pool.acc >= STEP {
        pool.acc -= STEP;
        let p = &mut *pool;
        p.prev = std::array::from_fn(|i| p.game.table.balls[i].pos);
        p.events.clear();
        p.game.table.step(&mut p.events);
        p.log.record(&p.events);
        for e in &p.events {
            match *e {
                Event::Hit { impulse, pos, .. } => {
                    let k = (impulse / 700.0).clamp(0.0, 1.0);
                    sfx.send(Play::new(Sound::BallClick).gain(0.1 + 0.9 * k).pitch(0.96 + 0.08 * k).pan(pos.x / HALF_W));
                }
                Event::Cushion { speed, pos, .. } => {
                    let k = (speed / 900.0).clamp(0.0, 1.0);
                    sfx.send(Play::new(Sound::Cushion).gain(0.1 + 0.9 * k).pan(pos.x / HALF_W));
                }
                Event::Pocket { pocket, .. } => {
                    sfx.send(Play::new(Sound::Pocket).pan(POCKETS[pocket].x / HALF_W));
                }
            }
        }
        if !p.game.table.moving() {
            break;
        }
    }
    // Rolling friction while balls are moving (rate-limited by the engine).
    let total: f32 = pool.game.table.balls.iter().filter(|b| b.on_table).map(|b| b.vel.len()).sum();
    if total > 80.0 {
        sfx.send(Play::new(Sound::Rolling).gain((total / 1500.0).min(1.0)));
    }
    pool.physics_ms = started.elapsed().as_secs_f32() * 1000.0;
    if pool.game.table.moving() {
        return;
    }
    // Shot finished: apply the rules, queue analysis, hand over the turn.
    let p = &mut *pool;
    p.prev = std::array::from_fn(|i| p.game.table.balls[i].pos);
    let log = std::mem::take(&mut p.log);
    let result = p.game.resolve(&log);
    if !result.fouls.is_empty() {
        sfx.send(Play::new(Sound::Foul).after(0.15));
    }
    if let Some(w) = result.winner {
        sfx.send(Play::new(if w == 0 { Sound::Victory } else { Sound::Defeat }).after(0.6));
    }
    if settings.taunts {
        let ai = result.shooter == 1;
        let line = if ai && result.own_pocketed >= 2 && result.fouls.is_empty() {
            Some(format!("{} in one shot. I simulated that before I played it.", result.own_pocketed))
        } else if !ai && result.fouls.contains(&Foul::Scratch) {
            Some("Scratch. Ball in hand for me, thanks.".to_string())
        } else if ai && result.winner == Some(1) {
            Some("Black's down. Good game.".to_string())
        } else {
            None
        };
        if let Some(l) = line {
            p.taunt = Some((l, 6.0));
            sfx.send(Play::new(Sound::Notify).after(0.4));
        }
    }
    let index = p.shots.len();
    p.shots.push(ShotRecord { shooter: result.shooter, result: result.clone(), report: None });
    if let Some((before, place, shot)) = p.before.take() {
        let (tx, game) = (worker.tx.clone(), p.game_id);
        std::thread::spawn(move || {
            let _task = crate::diagnostics::TaskGuard::new();
            let (report, _) = analyse_shot(&before, place, shot, &result);
            let _ = tx.send(Msg::Analysed { game, shot: index, report: Box::new(report) });
        });
    }
    p.ai_shot = None;
    p.version += 1;
    p.phase = if p.game.winner.is_some() {
        Phase::Over
    } else if p.game.turn == 0 {
        p.wait_release = true;
        if p.game.ball_in_hand { Phase::Place } else { Phase::Aim { charge: None } }
    } else {
        Phase::AiThinking
    };
}

fn drive_ai(
    mut pool: ResMut<Pool>,
    worker: Res<Worker>,
    settings: Res<Settings>,
    time: Res<Time>,
    sfx: Res<crate::sound::Sfx>,
    mut started: Local<Option<(u32, usize)>>,
) {
    match pool.phase {
        Phase::AiThinking => {
            let key = (pool.game_id, pool.shots.len());
            if *started == Some(key) {
                return;
            }
            *started = Some(key);
            pool.progress = None;
            sfx.play(audio::Sound::AiSearchStart);
            let (g, tx, game) = (pool.game.clone(), worker.tx.clone(), pool.game_id);
            let p = params(settings.difficulty);
            let seed = 0x5107 ^ ((pool.shots.len() as u64) << 8) ^ game as u64;
            std::thread::spawn(move || {
                let _task = crate::diagnostics::TaskGuard::new();
                let progress_tx = tx.clone();
                let plan = billiards::ai::plan(&g, &p, seed, |pr| {
                    let _ = progress_tx.try_send(Msg::Progress { game, p: pr });
                });
                let _ = tx.send(Msg::Planned { game, plan: Box::new(plan) });
            });
        }
        Phase::AiAiming { t } => {
            let Some(plan) = pool.plan.clone() else { return };
            let t = t + time.delta_secs();
            // Swing the aim from where it was to the planned angle.
            let k = (t / (AI_AIM_SECS * 0.6)).min(1.0);
            let k = 1.0 - (1.0 - k).powi(3);
            let from = pool.aim;
            let mut delta = plan.best.shot.angle - from;
            while delta > std::f32::consts::PI {
                delta -= std::f32::consts::TAU;
            }
            while delta < -std::f32::consts::PI {
                delta += std::f32::consts::TAU;
            }
            pool.aim = from + delta * k;
            if t >= AI_AIM_SECS {
                let p = params(settings.difficulty);
                let shot = execute(plan.best.shot, &p, &mut pool.rng);
                pool.ai_shot = Some(shot);
                let place = plan.place;
                begin_shot(&mut pool, place, shot, &sfx);
            } else {
                pool.phase = Phase::AiAiming { t };
            }
        }
        _ => {}
    }
}

fn receive(mut pool: ResMut<Pool>, worker: Res<Worker>, sfx: Res<crate::sound::Sfx>) {
    let msgs: Vec<Msg> = worker.rx.lock().expect("worker channel poisoned").try_iter().collect();
    for msg in msgs {
        match msg {
            Msg::Progress { game, p } if game == pool.game_id => pool.progress = Some(p),
            Msg::Planned { game, plan } if game == pool.game_id && pool.phase == Phase::AiThinking => {
                sfx.play(audio::Sound::AiSearchDone);
                crate::diagnostics::record_billiards_plan(plan.elapsed_ms, plan.simulations as u64, plan.candidates.len() as u64);
                if let Some(p) = plan.place {
                    pool.game.place_cue(p);
                    pool.prev[0] = p;
                }
                pool.plan = Some(*plan);
                pool.phase = Phase::AiAiming { t: 0.0 };
                pool.version += 1;
            }
            Msg::Analysed { game, shot, report } if game == pool.game_id => {
                let p = &mut *pool;
                if let Some(rec) = p.shots.get_mut(shot) {
                    p.stats[rec.shooter].record(&rec.result, &report);
                    if rec.shooter == 0 {
                        crate::profile::observe("Billiards", "accuracy", 100.0 * (1.0 - (report.best_value - report.value).clamp(0.0, 1.0)));
                        crate::profile::observe("Billiards", "pot_success", 100.0 * report.success);
                        crate::profile::observe("Billiards", "fouls", if rec.result.fouls.is_empty() { 0.0 } else { 100.0 });
                    }
                    if sfx.ratings {
                        sfx.send(audio::Play::new(crate::sound::class_sound(report.class)).after(0.1));
                    }
                    rec.report = Some(*report);
                    p.version += 1;
                }
            }
            _ => {}
        }
    }
}

fn place(tf: &mut UiTransform, p: V2) {
    tf.translation = Val2::px(p.x * S, p.y * S);
}

/// First ball the cue would hit along `dir`: (ghost position, ball id).
fn first_contact(t: &Table, from: V2, dir: V2) -> Option<(V2, usize)> {
    let mut best: Option<(f32, usize)> = None;
    for (i, b) in t.balls.iter().enumerate().skip(1) {
        if !b.on_table {
            continue;
        }
        let rel = b.pos - from;
        let along = rel.dot(dir);
        if along <= 0.0 {
            continue;
        }
        let perp2 = rel.dot(rel) - along * along;
        let r2 = (2.0 * BALL_R) * (2.0 * BALL_R);
        if perp2 > r2 {
            continue;
        }
        let d = along - (r2 - perp2).sqrt();
        if d > 0.0 && best.is_none_or(|(bd, _)| d < bd) {
            best = Some((d, i));
        }
    }
    best.map(|(d, i)| (from + dir * d, i))
}

/// Distance along `dir` until the ball centre would reach a cushion.
fn to_cushion(from: V2, dir: V2) -> f32 {
    let (lx, ly) = (HALF_W - BALL_R, HALF_H - BALL_R);
    let tx = if dir.x > 1e-6 {
        (lx - from.x) / dir.x
    } else if dir.x < -1e-6 {
        (-lx - from.x) / dir.x
    } else {
        f32::MAX
    };
    let ty = if dir.y > 1e-6 {
        (ly - from.y) / dir.y
    } else if dir.y < -1e-6 {
        (-ly - from.y) / dir.y
    } else {
        f32::MAX
    };
    tx.min(ty).max(0.0)
}

#[allow(clippy::type_complexity, clippy::too_many_arguments)]
fn render_table(
    pool: Res<Pool>,
    pool_settings: Res<PoolSettings>,
    mut balls: Query<(&BallNode, &mut UiTransform, &mut Node), (Without<AimDot>, Without<ObjDot>, Without<CueDot>, Without<GhostRing>, Without<Stick>)>,
    mut aim: Query<
        (&AimDot, &mut UiTransform, &mut BackgroundColor),
        (Without<BallNode>, Without<ObjDot>, Without<CueDot>, Without<GhostRing>, Without<Stick>),
    >,
    mut obj: Query<
        (&ObjDot, &mut UiTransform, &mut BackgroundColor),
        (Without<BallNode>, Without<AimDot>, Without<CueDot>, Without<GhostRing>, Without<Stick>),
    >,
    mut cue_dots: Query<
        (&CueDot, &mut UiTransform, &mut BackgroundColor),
        (Without<BallNode>, Without<AimDot>, Without<ObjDot>, Without<GhostRing>, Without<Stick>),
    >,
    mut ghost: Query<
        (&mut UiTransform, &mut BorderColor),
        (With<GhostRing>, Without<BallNode>, Without<AimDot>, Without<ObjDot>, Without<CueDot>, Without<Stick>),
    >,
    mut stick: Query<(&mut UiTransform, &mut Node), (With<Stick>, Without<BallNode>, Without<AimDot>, Without<ObjDot>, Without<CueDot>, Without<GhostRing>)>,
) {
    let t = &pool.game.table;
    let a = if pool.phase == Phase::Rolling { (pool.acc / STEP).clamp(0.0, 1.0) } else { 1.0 };
    for (b, mut tf, mut node) in &mut balls {
        let ball = t.balls[b.0];
        let want = if ball.on_table { bevy::ui::Display::Flex } else { bevy::ui::Display::None };
        if node.display != want {
            node.display = want;
        }
        place(&mut tf, pool.prev[b.0].lerp(ball.pos, a));
    }
    // Aim guide: human always; AI only with "AI view" on.
    let aiming = match pool.phase {
        Phase::Aim { .. } => true,
        Phase::AiAiming { .. } => pool_settings.ai_view,
        _ => false,
    };
    let cue = t.balls[0].pos;
    let dir = v2(pool.aim.cos(), pool.aim.sin());
    let contact = aiming.then(|| first_contact(t, cue, dir)).flatten();
    let end = match contact {
        Some((g, _)) => (g - cue).len(),
        None => to_cushion(cue, dir),
    };
    let colour = if matches!(pool.phase, Phase::AiAiming { .. }) { AI } else { TEXT };
    for (d, mut tf, mut bg) in &mut aim {
        let along = 14.0 + d.0 as f32 * 22.0;
        if aiming && along < end - BALL_R {
            place(&mut tf, cue + dir * along);
            bg.0 = colour.with_alpha(0.45);
        } else {
            bg.0 = Color::NONE;
        }
    }
    let (obj_dir, cue_dir) = match contact {
        Some((g, id)) => {
            let n = (t.balls[id].pos - g).norm();
            let tangent = dir - n * dir.dot(n);
            (Some((t.balls[id].pos, n)), (tangent.len() > 0.05).then(|| (g, tangent.norm(), tangent.len())))
        }
        None => (None, None),
    };
    for (d, mut tf, mut bg) in &mut obj {
        match obj_dir {
            Some((from, n)) if (d.0 as f32 + 1.0) * 14.0 < to_cushion(from, n) => {
                place(&mut tf, from + n * ((d.0 as f32 + 1.0) * 14.0));
                bg.0 = colour.with_alpha(0.5 - 0.025 * d.0 as f32);
            }
            _ => bg.0 = Color::NONE,
        }
    }
    for (d, mut tf, mut bg) in &mut cue_dots {
        match cue_dir {
            Some((from, tdir, k)) if (d.0 as f32) < 10.0 * k && (d.0 as f32 + 1.0) * 12.0 < to_cushion(from, tdir) => {
                place(&mut tf, from + tdir * ((d.0 as f32 + 1.0) * 12.0));
                bg.0 = MUTED.with_alpha(0.35);
            }
            _ => bg.0 = Color::NONE,
        }
    }
    if let Ok((mut tf, mut border)) = ghost.single_mut() {
        match contact {
            Some((g, _)) => {
                place(&mut tf, g);
                *border = BorderColor::all(colour.with_alpha(0.6));
            }
            None => *border = BorderColor::all(Color::NONE),
        }
    }
    // Cue stick behind the cue ball, pulled back with power.
    if let Ok((mut tf, mut node)) = stick.single_mut() {
        let power = match pool.phase {
            Phase::Aim { charge: Some(c) } => (c / CHARGE_SECS).min(1.0),
            Phase::AiAiming { t } => ((t - AI_AIM_SECS * 0.6) / (AI_AIM_SECS * 0.4)).clamp(0.0, 1.0) * pool.plan.as_ref().map_or(0.5, |p| p.best.shot.power),
            _ => 0.0,
        };
        let show = matches!(pool.phase, Phase::Aim { .. } | Phase::AiAiming { .. });
        let want = if show { bevy::ui::Display::Flex } else { bevy::ui::Display::None };
        if node.display != want {
            node.display = want;
        }
        let gap = BALL_R + 6.0 + 70.0 * power;
        place(&mut tf, cue - dir * (gap + STICK_LEN / 2.0));
        tf.rotation = Rot2::radians(pool.aim);
    }
}

fn hero_text(pool: &Pool) -> String {
    let potted = |seat: usize| pool.game.group_of(seat).map_or(0, |g| 7 - pool.game.remaining(g));
    format!("{}:{}", potted(0), potted(1))
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn update_panels(
    mut commands: Commands,
    pool: Res<Pool>,
    settings: Res<Settings>,
    mut texts: Query<(&PoolText, &mut Text, &mut TextColor)>,
    hero: Query<Entity, With<Hero>>,
    stats: Query<Entity, With<StatsBody>>,
    cands: Query<Entity, With<CandList>>,
    mut last: Local<(u64, String, Option<(u32, u32)>)>,
) {
    let g = &pool.game;
    for (slot, mut t, mut color) in &mut texts {
        let s = match slot {
            PoolText::Status => spaced(match (pool.phase, g.winner) {
                (_, Some(0)) => "You win",
                (_, Some(_)) => "AI wins",
                (Phase::Place, _) => "Ball in hand",
                (Phase::Aim { .. }, _) if g.is_break => "Your break",
                (Phase::Aim { .. }, _) => "Your shot",
                (Phase::AiThinking, _) => "AI thinking",
                (Phase::AiAiming { .. }, _) => "AI aiming",
                (Phase::Rolling, _) => "Rolling",
                (Phase::Over, _) => "Game over",
            }),
            PoolText::Caption => match g.groups {
                Some(gs) => format!("balls potted  /  you {}, AI {}", gs[0].name(), gs[1].name()),
                None => "balls potted  /  table open".into(),
            },
            PoolText::Power => match pool.phase {
                Phase::Aim { charge: Some(c) } => format!("power {:.0}%", (c / CHARGE_SECS).min(1.0) * 100.0),
                Phase::Aim { charge: None } => "hold to shoot".into(),
                Phase::Place => "click to place".into(),
                _ => String::new(),
            },
            PoolText::Taunt => pool.taunt.as_ref().map_or(String::new(), |(s, _)| s.clone()),
            PoolText::Decision => match (&pool.plan, pool.searching(), pool.progress) {
                (_, true, Some(p)) => format!("Simulating {}/{}", p.evaluated, p.total),
                (_, true, None) => "Simulating".into(),
                (Some(p), _, _) => p.best.label.clone(),
                _ => "Waiting".into(),
            },
            PoolText::Reason => match &pool.plan {
                _ if pool.searching() => "Playing candidate shots out with the real physics and its own aim error.".into(),
                Some(p) => format!(
                    "{}\n{} simulations in {} ms. Difficulty {}: aim error ±{:.2}°, power ±{:.0}%.{}",
                    p.reason,
                    p.simulations,
                    p.elapsed_ms,
                    settings.difficulty.name(),
                    params(settings.difficulty).angle_noise_deg,
                    params(settings.difficulty).power_noise * 100.0,
                    p.place.map_or(String::new(), |_| "\nBall in hand: placed the cue ball for the easiest pot.".into())
                ),
                None => "The AI's last plan appears here on its turn.".into(),
            },
            PoolText::ShotClass => {
                let rec = pool.shots.last();
                match rec.and_then(|r| r.report.as_ref()) {
                    Some(rep) => {
                        color.0 =
                            if matches!(rep.class, game_core::analysis::MoveClass::Mistake | game_core::analysis::MoveClass::Blunder) { RED } else { INK };
                        format!("{} {}", if rec.is_some_and(|r| r.shooter == 0) { "You:" } else { "AI:" }, rep.class.name())
                    }
                    None if rec.is_some() => "Analysing".into(),
                    None => String::new(),
                }
            }
            PoolText::ShotSummary => match pool.shots.last() {
                Some(r) => r.report.as_ref().map_or(r.result.summary.clone(), |rep| rep.summary.clone()),
                None => "No shots yet.".into(),
            },
        };
        if t.0 != s {
            t.0 = s;
        }
    }
    let score = hero_text(&pool);
    let key = format!("{score}{}", settings.dot_digits);
    if last.1 != key
        && let Ok(h) = hero.single()
    {
        last.1 = key;
        commands.entity(h).despawn_children();
        if settings.dot_digits {
            spawn_dots(&mut commands, h, &score, 11.0, TEXT);
        } else {
            commands.spawn((strong(score, 84.0, TEXT), ChildOf(h)));
        }
    }
    // Candidate list while thinking / after planning.
    let cand_key = pool.plan.as_ref().map(|p| (p.simulations, p.candidates.len() as u32));
    if last.2 != cand_key
        && let Ok(list) = cands.single()
    {
        last.2 = cand_key;
        commands.entity(list).despawn_children();
        if let Some(p) = &pool.plan {
            commands.spawn((mono("Top candidates", 11.0, FAINT), ChildOf(list)));
            for c in p.candidates.iter().take(6) {
                commands.spawn((
                    Node { column_gap: px(10), ..default() },
                    ChildOf(list),
                    children![
                        (mono_cased(format!("{:>3.0}%", c.success * 100.0), 13.0, TEXT), Node { width: px(48), ..default() }),
                        (text(c.label.clone(), 13.0, MUTED), Node { flex_grow: 1.0, ..default() }),
                        mono_cased(format!("{:+.0}", c.value), 12.0, FAINT),
                    ],
                ));
            }
        }
    }
    if last.0 == pool.version {
        return;
    }
    last.0 = pool.version;
    let Ok(body) = stats.single() else { return };
    commands.entity(body).despawn_children();
    let [you, ai] = &pool.stats;
    let pct = |v: Option<f32>| v.map_or("-".into(), |v| format!("{:.0}%", v * 100.0));
    let deg = |v: Option<f32>| v.map_or("-".into(), |v| format!("{v:.0}°"));
    let classes = |p: &PlayerShots| {
        use game_core::analysis::MoveClass;
        let n = |c: MoveClass| p.classes.iter().filter(|&&x| x == c).count();
        let good = n(MoveClass::Brilliant) + n(MoveClass::Great) + n(MoveClass::Best) + n(MoveClass::Excellent);
        let bad = n(MoveClass::Mistake) + n(MoveClass::Blunder);
        format!("{good} strong / {bad} errors")
    };
    commands.spawn((
        Node { padding: UiRect::horizontal(px(4)), ..default() },
        ChildOf(body),
        children![
            (mono("", 10.0, FAINT), Node { width: px(220), ..default() }),
            (mono("You", 10.0, MUTED), Node { width: px(170), ..default() }),
            mono("AI", 10.0, MUTED),
        ],
    ));
    let rows = [
        ("Shots (analysed)", you.shots.to_string(), ai.shots.to_string()),
        ("Balls potted", you.pots.to_string(), ai.pots.to_string()),
        ("Potting shots", pct(you.pot_rate()), pct(ai.pot_rate())),
        ("Fouls", you.fouls.to_string(), ai.fouls.to_string()),
        ("Average cut angle", deg(you.avg_cut()), deg(ai.avg_cut())),
        ("Chosen-shot success (sim)", pct(you.avg_expected()), pct(ai.avg_expected())),
        ("Shot quality", classes(you), classes(ai)),
    ];
    for (label, a, b) in rows {
        commands.spawn((
            Node { padding: UiRect::horizontal(px(4)), flex_shrink: 0.0, ..default() },
            ChildOf(body),
            children![
                (text(label, 14.0, MUTED), Node { width: px(220), ..default() }),
                (mono_cased(a, 14.0, TEXT), Node { width: px(170), ..default() }),
                mono_cased(b, 14.0, TEXT),
            ],
        ));
    }
}

fn update_toggles(
    settings: Res<Settings>,
    pool_settings: Res<PoolSettings>,
    mut captions: Query<(&ToggleCaption, &mut Text)>,
    mut toggles: Query<(&UiAction, &Children, &mut BackgroundColor), With<Toggle>>,
    mut icon_colors: Query<&mut TextColor, Without<ToggleCaption>>,
    added: Query<(), Added<Toggle>>,
) {
    if !(settings.is_changed() || pool_settings.is_changed() || !added.is_empty()) {
        return;
    }
    for (cap, mut t) in &mut captions {
        t.0 = match cap.0 {
            UiAction::CycleDifficulty => settings.difficulty.name().to_uppercase(),
            UiAction::CycleSpin => match pool_settings.spin {
                s if s < 0.0 => "DRAW".into(),
                s if s > 0.0 => "FOLLOW".into(),
                _ => "STUN".into(),
            },
            UiAction::ToggleAiView => "AI VIEW".into(),
            UiAction::ToggleTaunts => "TAUNTS".into(),
            UiAction::ToggleDotDigits => "DOT DIGITS".into(),
            _ => continue,
        };
    }
    for (action, children, mut bg) in &mut toggles {
        let on = match action {
            UiAction::CycleDifficulty => settings.difficulty != game_core::Difficulty::Easy,
            UiAction::CycleSpin => pool_settings.spin != 0.0,
            UiAction::ToggleAiView => pool_settings.ai_view,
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

fn on_action(
    ev: On<Activate>,
    actions: Query<&UiAction>,
    state: Res<State<AppState>>,
    mut pool: ResMut<Pool>,
    mut settings: ResMut<Settings>,
    mut pool_settings: ResMut<PoolSettings>,
    sfx: Res<crate::sound::Sfx>,
) {
    if *state.get() != AppState::Billiards {
        return;
    }
    let Ok(&action) = actions.get(ev.entity) else { return };
    match action {
        UiAction::NewGame => {
            let id = pool.game_id + 1;
            *pool = Pool::new(settings.human_first);
            pool.game_id = id;
            sfx.send(audio::Play::new(audio::Sound::MatchStart).after(0.1));
        }
        UiAction::CycleDifficulty => settings.difficulty = settings.difficulty.next(),
        UiAction::CycleSpin => {
            pool_settings.spin = match pool_settings.spin {
                s if s < 0.0 => 0.0,
                0.0 => 0.6,
                _ => -0.6,
            }
        }
        UiAction::ToggleAiView => pool_settings.ai_view = !pool_settings.ai_view,
        UiAction::ToggleTaunts => settings.taunts = !settings.taunts,
        UiAction::ToggleDotDigits => settings.dot_digits = !settings.dot_digits,
        _ => {}
    }
}

/// Self-test: the Expert planner plays the human seat; screenshots while aiming, rolling
/// and after several shots.
fn self_test(mut commands: Commands, mut t: ResMut<SelfTest>, mut pool: ResMut<Pool>, time: Res<Time>, mut exit: MessageWriter<AppExit>) {
    use bevy::render::view::screenshot::{Screenshot, save_to_disk};
    t.timer += time.delta_secs();
    if matches!(pool.phase, Phase::Place | Phase::Aim { charge: None }) && pool.script.is_none() && t.timer > 1.5 {
        let p = billiards::ai::plan(&pool.game, &params(game_core::Difficulty::Expert), pool.shots.len() as u64, |_| {});
        let mut shot = p.best.shot;
        shot = execute(shot, &params(game_core::Difficulty::Expert), &mut Rng::new(pool.shots.len() as u64 + 7));
        pool.aim = shot.angle;
        pool.script = Some((p.place, shot));
    }
    let dir = t.dir.clone();
    let mut shot = |name: &str| {
        commands.spawn(Screenshot::primary_window()).observe(save_to_disk(dir.join(name)));
    };
    match t.step {
        0 if t.timer > 1.2 => {
            shot("1-aim.png");
            t.step = 1;
        }
        1 if pool.phase == Phase::Rolling => {
            t.step = 2;
            t.timer = 0.0;
        }
        2 if t.timer > 0.35 => {
            shot("2-rolling.png");
            t.step = 3;
        }
        3 if matches!(pool.phase, Phase::AiAiming { t } if t > 0.7) => {
            shot("3-ai-aiming.png");
            t.step = 4;
            t.timer = 0.0;
        }
        4 if pool.shots.len() >= 8 || pool.game.winner.is_some() || t.timer > 60.0 => {
            shot("4-later.png");
            t.step = 5;
            t.timer = 0.0;
        }
        5 if t.timer > 1.0 => {
            exit.write(AppExit::Success);
        }
        _ if t.timer > 150.0 => {
            exit.write(AppExit::Success);
        }
        _ => {}
    }
}
