//! Air hockey screen. Physics runs at a fixed 240 Hz and the renderer interpolates between
//! the last two states; the mouse sets the paddle target every frame with no smoothing.
//! All table visuals come from a fixed pool of entities (no spawning during play).

use crate::AppState;
use crate::anim::{Ease, Motion, Sequence};
use crate::theme::*;
use crate::turn_screen::{SelfTest, Settings};
use air_hockey::ai::{Brain, HUMAN_MAX_SPEED, Mode, params};
use air_hockey::analysis::{GoalReport, Tracker};
use air_hockey::{Body, Event, HALF_H, HALF_W, PADDLE_R, PUCK_R, STEP, Table, V2, v2};
use bevy::picking::Pickable;
use bevy::prelude::*;
use bevy::ui::RelativeCursorPosition;
use bevy::ui_widgets::Activate;
use std::collections::VecDeque;
use std::time::Instant;

/// Table units → pixels.
const S: f32 = 0.92;
const TRAIL: usize = 14;
const PATH_DOTS: usize = 24;
const REPLAY_SECS: f32 = 2.5;
const REPLAY_SPEED: f32 = 0.3;

pub struct AirHockeyPlugin;

impl Plugin for AirHockeyPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<Settings>()
            .init_resource::<AirSettings>()
            .insert_resource(Air::new(&Settings::default()))
            .add_systems(OnEnter(AppState::AirHockey), (reset, spawn_screen, crate::anim::spawn_screen_fade))
            .add_systems(
                Update,
                (read_input, simulate, render_table, update_panels, update_toggles, self_test.run_if(resource_exists::<SelfTest>))
                    .chain()
                    .run_if(in_state(AppState::AirHockey)),
            )
            .add_observer(on_action);
    }
}

#[derive(Resource)]
struct AirSettings {
    slow_mo: bool,
    ai_view: bool,
}

impl Default for AirSettings {
    fn default() -> Self {
        Self { slow_mo: true, ai_view: true }
    }
}

#[derive(Clone, Copy)]
struct Frame {
    puck: V2,
    paddles: [V2; 2],
}

#[derive(Clone, Copy, PartialEq)]
enum Phase {
    /// Cooldown before the puck goes live (start of match and after every goal): the puck
    /// is held at the faceoff spot, paddles can be positioned. `shown` is the last digit beeped.
    Countdown {
        left: f32,
        shown: u8,
        hold: Body,
    },
    Playing,
    /// Slow-motion replay of the frames before a goal; `t` is seconds into the replay clip.
    Replay {
        t: f32,
    },
    Over,
}

/// Seconds of cooldown before each faceoff.
const COOLDOWN: f32 = 3.0;

impl Phase {
    fn countdown(table: &Table) -> Self {
        Phase::Countdown { left: COOLDOWN, shown: 0, hold: table.puck }
    }
}

#[derive(Resource)]
pub struct Air {
    table: Table,
    prev: Table,
    acc: f32,
    brain: Brain,
    tracker: Tracker,
    phase: Phase,
    /// Last few seconds of states for replays and trails.
    frames: VecDeque<Frame>,
    replay: Vec<Frame>,
    report: Option<GoalReport>,
    human_target: V2,
    events: Vec<Event>,
    /// Bumped when panels must be redrawn.
    version: u64,
    taunt: Option<(String, f32)>,
    /// Puck above the whoosh speed last step.
    fast: bool,
    score_pop: Option<Sequence<f32>>,
    /// Diagnostics: wall time of the physics work last frame.
    pub physics_ms: f32,
    pub steps_last_frame: u32,
}

impl Air {
    fn new(s: &Settings) -> Self {
        let table = Table::new();
        Self {
            prev: table.clone(),
            human_target: table.paddles[0].pos,
            table,
            acc: 0.0,
            brain: Brain::new(1, params(s.difficulty), 0x5eed),
            tracker: Tracker::default(),
            phase: Phase::Countdown { left: COOLDOWN, shown: 0, hold: Table::new().puck },
            frames: VecDeque::with_capacity(1200),
            replay: Vec::new(),
            report: None,
            events: Vec::with_capacity(16),
            version: 0,
            taunt: None,
            fast: false,
            score_pop: None,
            physics_ms: 0.0,
            steps_last_frame: 0,
        }
    }
}

#[derive(Component)]
struct TableArea;
#[derive(Component)]
struct PuckNode;
#[derive(Component)]
struct PaddleNode(usize);
#[derive(Component)]
struct TrailDot(usize);
#[derive(Component)]
struct PathDot(usize);
#[derive(Component)]
struct TargetMark;
#[derive(Component)]
struct ReplayBadge;
#[derive(Component)]
struct ScoreHero;
#[derive(Component)]
enum AirText {
    Status,
    Mode,
    Reason,
    Report,
    Taunt,
}
#[derive(Component)]
struct StatsBody;
#[derive(Component)]
struct AiStats;
#[derive(Component)]
struct TauntBox;
#[derive(Component)]
struct CountdownDigit;
#[derive(Component)]
struct DecisionHeader;

fn reset(mut air: ResMut<Air>, settings: Res<Settings>) {
    let version = air.version + 1;
    *air = Air::new(&settings);
    air.version = version;
}

fn disc(size: f32, color: Color) -> impl Bundle {
    (
        Node {
            position_type: PositionType::Absolute,
            left: px(HALF_W * S - size / 2.0),
            top: px(HALF_H * S - size / 2.0),
            width: px(size),
            height: px(size),
            border_radius: BorderRadius::MAX,
            ..default()
        },
        BackgroundColor(color),
        Pickable::IGNORE,
    )
}

fn spawn_screen(mut commands: Commands) {
    let content = crate::screen_root(&mut commands, AppState::AirHockey);
    let left = commands
        .spawn((
            Node { flex_direction: FlexDirection::Column, row_gap: px(18), flex_grow: 1.0, min_width: px(0), min_height: px(0), ..default() },
            ChildOf(content),
        ))
        .id();
    let card_e = commands.spawn((card(), ChildOf(left))).id();
    commands.entity(card_e).entry::<Node>().and_modify(|mut n| n.flex_shrink = 0.0);
    commands.spawn((
        Node { align_items: AlignItems::Center, column_gap: px(10), ..default() },
        ChildOf(card_e),
        children![
            (mono("Air hockey", 13.0, MUTED), Node { flex_grow: 1.0, ..default() }),
            (TauntBox, Node { align_items: AlignItems::Center, column_gap: px(10), ..default() }, children![(mono_cased("", 12.0, TEXT), AirText::Taunt)]),
            (button(UiAction::SkipReplay, "Skip replay"), ReplayBadge),
            icon_button(UiAction::NewGame, icons::REFRESH),
        ],
    ));
    // The table: dark rink with a centre line, goal mouths and pooled visuals.
    let table = commands
        .spawn((
            TableArea,
            RelativeCursorPosition::default(),
            Node {
                width: px(2.0 * HALF_W * S),
                height: px(2.0 * HALF_H * S),
                align_self: AlignSelf::Center,
                border_radius: BorderRadius::all(px(40)),
                ..default()
            },
            BackgroundColor(INSET),
            ChildOf(card_e),
        ))
        .id();
    let line = |left: f32, w: f32, top: f32, h: f32, c: Color| {
        (
            Node { position_type: PositionType::Absolute, left: px(left), top: px(top), width: px(w), height: px(h), ..default() },
            BackgroundColor(c),
            Pickable::IGNORE,
        )
    };
    commands.spawn((line(HALF_W * S - 1.0, 2.0, 0.0, 2.0 * HALF_H * S, LINE), ChildOf(table)));
    let goal_h = 2.0 * air_hockey::GOAL_HALF * S;
    let goal_top = HALF_H * S - goal_h / 2.0;
    commands.spawn((line(0.0, 5.0, goal_top, goal_h, HUMAN), ChildOf(table)));
    commands.spawn((line(2.0 * HALF_W * S - 5.0, 5.0, goal_top, goal_h, AI), ChildOf(table)));
    let ring = 150.0 * S;
    commands.spawn((
        Node {
            position_type: PositionType::Absolute,
            left: px(HALF_W * S - ring / 2.0),
            top: px(HALF_H * S - ring / 2.0),
            width: px(ring),
            height: px(ring),
            border: UiRect::all(px(2)),
            border_radius: BorderRadius::MAX,
            ..default()
        },
        BorderColor::all(LINE),
        Pickable::IGNORE,
        ChildOf(table),
    ));
    for i in 0..PATH_DOTS {
        commands.spawn((PathDot(i), disc(6.0, Color::NONE), ChildOf(table)));
    }
    for i in 0..TRAIL {
        commands.spawn((TrailDot(i), disc(2.0 * PUCK_R * S, Color::NONE), ChildOf(table)));
    }
    commands.spawn((
        TargetMark,
        Node {
            position_type: PositionType::Absolute,
            left: px(HALF_W * S - 12.0),
            top: px(HALF_H * S - 12.0),
            width: px(24),
            height: px(24),
            border: UiRect::all(px(2)),
            border_radius: BorderRadius::MAX,
            ..default()
        },
        BorderColor::all(Color::NONE),
        Pickable::IGNORE,
        ChildOf(table),
    ));
    // Paddles get a dark handle so they never read as the puck.
    for (seat, color) in [(0, HUMAN), (1, AI)] {
        let handle = PADDLE_R * S * 0.9;
        commands.spawn((
            PaddleNode(seat),
            disc(2.0 * PADDLE_R * S, color),
            ChildOf(table),
            children![(
                Node {
                    position_type: PositionType::Absolute,
                    left: px(PADDLE_R * S - handle / 2.0),
                    top: px(PADDLE_R * S - handle / 2.0),
                    width: px(handle),
                    height: px(handle),
                    border_radius: BorderRadius::MAX,
                    ..default()
                },
                BackgroundColor(Color::BLACK.with_alpha(0.35)),
                Pickable::IGNORE,
            )],
        ));
    }
    commands.spawn((PuckNode, disc(2.0 * PUCK_R * S, Color::srgb(0.75, 0.75, 0.75)), ChildOf(table)));
    commands.spawn((
        CountdownDigit,
        Node {
            position_type: PositionType::Absolute,
            width: percent(100),
            height: percent(100),
            justify_content: JustifyContent::Center,
            align_items: AlignItems::Center,
            display: Display::None,
            ..default()
        },
        Pickable::IGNORE,
        ChildOf(table),
        children![strong("", 120.0, TEXT.with_alpha(0.85))],
    ));

    // Stats under the table.
    let stats = commands.spawn((card(), ChildOf(left))).id();
    commands.entity(stats).entry::<Node>().and_modify(|mut n| {
        n.flex_grow = 1.0;
        n.min_height = px(0);
        n.overflow = Overflow::clip();
    });
    commands.entity(stats).insert(children![card_header("Match stats", AiStats), (scroll_area(), StatsBody),]);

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
        children![
            (mono("", 15.0, INK), AirText::Status),
            (ScoreHero, Node::default()),
            mono(format!("first to {}  /  you left, AI right", air_hockey::WIN_SCORE), 12.0, INK)
        ],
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
            card_header("AI decision", DecisionHeader),
            (scroll_area(), children![(strong("", 22.0, TEXT), AirText::Mode), (text("", 13.0, MUTED), AirText::Reason)]),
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
        children![mono("Last goal", 12.0, FAINT), (text("No goals yet.", 13.0, Color::srgb(0.25, 0.25, 0.25)), AirText::Report)],
    ));
    commands.spawn((
        Node { column_gap: px(2), justify_content: JustifyContent::SpaceBetween, flex_shrink: 0.0, ..default() },
        ChildOf(right),
        children![
            toggle(UiAction::CycleDifficulty, icons::BRAIN),
            toggle(UiAction::ToggleSlowMo, icons::TIMER),
            toggle(UiAction::ToggleAiView, icons::TARGET),
            toggle(UiAction::ToggleTrails, icons::TUNE),
            toggle(UiAction::ToggleTaunts, icons::CHAT),
        ],
    ));
}

fn to_table(n: Vec2) -> V2 {
    v2(n.x * 2.0 * HALF_W, n.y * 2.0 * HALF_H)
}

/// Mouse → paddle target, read every frame (no smoothing: the physics step limits speed).
fn read_input(mut air: ResMut<Air>, cursor: Query<&RelativeCursorPosition, With<TableArea>>) {
    if let Ok(c) = cursor.single()
        && let Some(n) = c.normalized
        && n.x.abs() < 0.75
        && n.y.abs() < 0.75
    {
        air.human_target = to_table(n);
    }
}

fn simulate(mut air: ResMut<Air>, time: Res<Time>, settings: Res<Settings>, air_settings: Res<AirSettings>, sfx: Res<crate::sound::Sfx>) {
    use audio::{Play, Sound};
    let dt = time.delta_secs().min(0.1);
    if let Phase::Replay { t } = air.phase {
        let new_t = t + dt * REPLAY_SPEED;
        air.phase = if new_t >= REPLAY_SECS { Phase::countdown(&air.table) } else { Phase::Replay { t: new_t } };
        return;
    }
    if let Phase::Countdown { left, shown, hold } = air.phase {
        let left = left - dt;
        // Digit 3, 2, 1 with a rising beep each, then "go".
        let digit = left.ceil().max(0.0) as u8;
        let mut shown = shown;
        if digit != shown && digit > 0 {
            shown = digit;
            sfx.send(Play::new(Sound::CountdownBeep).pitch(1.0 + 0.122 * (COOLDOWN - digit as f32)));
        }
        // Paddles move; the puck is held at the faceoff spot and contacts are ignored.
        air.acc += dt;
        let human_target = air.human_target;
        while air.acc >= STEP {
            air.acc -= STEP;
            let a = &mut *air;
            a.prev = a.table.clone();
            a.brain.observe(&a.table);
            let ai_target = a.brain.target(&a.table);
            a.events.clear();
            a.table.step([human_target, ai_target], [HUMAN_MAX_SPEED, a.brain.params.max_speed], &mut a.events);
            a.table.puck = hold;
            a.events.clear();
        }
        air.phase = if left <= 0.0 {
            sfx.play(Sound::CountdownGo);
            air.frames.clear();
            Phase::Playing
        } else {
            Phase::Countdown { left, shown, hold }
        };
        return;
    }
    if air.phase != Phase::Playing {
        return;
    }
    if let Some((_, left)) = &mut air.taunt {
        *left -= dt;
        if *left <= 0.0 {
            air.taunt = None;
            air.version += 1;
        }
    }
    let started = Instant::now();
    air.brain.params = params(settings.difficulty);
    air.acc += dt;
    let mut steps = 0;
    let human_target = air.human_target;
    while air.acc >= STEP {
        air.acc -= STEP;
        steps += 1;
        let a = &mut *air;
        a.prev = a.table.clone();
        a.brain.observe(&a.table);
        let ai_target = a.brain.target(&a.table);
        a.events.clear();
        a.table.step([human_target, ai_target], [HUMAN_MAX_SPEED, a.brain.params.max_speed], &mut a.events);
        let frame = Frame { puck: a.table.puck.pos, paddles: [a.table.paddles[0].pos, a.table.paddles[1].pos] };
        if a.frames.len() >= (REPLAY_SECS / STEP) as usize + 60 {
            a.frames.pop_front();
        }
        a.frames.push_back(frame);
        // Whoosh when the puck crosses into fast motion.
        let fast = a.table.puck.vel.len() > 1300.0;
        if fast && !a.fast {
            sfx.send(Play::new(Sound::Whoosh).pan(a.table.puck.pos.x / HALF_W).gain(0.8));
        }
        a.fast = fast;
        if a.events.is_empty() {
            continue;
        }
        for ev in &a.events {
            match *ev {
                Event::Hit { speed, pos, .. } => {
                    let k = (speed / air_hockey::MAX_PUCK_SPEED).clamp(0.0, 1.0);
                    sfx.send(Play::new(Sound::PaddleHit).gain(0.2 + 0.8 * k).pitch(0.94 + 0.12 * k).pan(pos.x / HALF_W));
                }
                Event::Wall { pos, speed } => {
                    let k = (speed / air_hockey::MAX_PUCK_SPEED).clamp(0.0, 1.0);
                    sfx.send(Play::new(Sound::WallHit).gain(0.15 + 0.85 * k).pan(pos.x / HALF_W));
                }
                Event::Goal { scorer, .. } => {
                    sfx.send(Play::new(Sound::Goal).pan(if scorer == 0 { 0.6 } else { -0.6 }));
                }
            }
        }
        a.version += 1;
        if let Some(report) = a.tracker.on_events(&a.events, &a.table, [HUMAN_MAX_SPEED, a.brain.params.max_speed]) {
            crate::profile::observe("Air hockey", "goals_scored", if report.scorer == 0 { 100.0 } else { 0.0 });
            if report.scorer == 0 {
                crate::profile::observe("Air hockey", "shot_speed", report.speed);
            }
            if report.scorer == 1
                && settings.taunts
                && let Some(needed) = report.needed_speed.filter(|&n| n > HUMAN_MAX_SPEED && !report.own_goal)
            {
                a.taunt = Some((format!("Out of reach: you'd have needed {needed:.0} u/s."), 6.0));
                sfx.send(Play::new(Sound::Notify).after(0.4));
            }
            a.report = Some(report);
            a.score_pop = Some(Sequence::new(1.0, &[(1.3, 0.12, Ease::CubicOut), (1.0, 0.25, Ease::CubicInOut)]));
            a.prev = a.table.clone();
            a.acc = 0.0;
            if let Some(w) = a.table.winner() {
                sfx.send(Play::new(if w == 0 { Sound::Victory } else { Sound::Defeat }).after(0.6));
                a.phase = Phase::Over;
            } else if a.replay_ready(air_settings.slow_mo) {
                a.phase = Phase::Replay { t: 0.0 };
            } else {
                a.phase = Phase::countdown(&a.table);
            }
            break;
        }
    }
    air.steps_last_frame = steps;
    air.physics_ms = started.elapsed().as_secs_f32() * 1000.0;
}

impl Air {
    /// Take the clip before a goal for the slow-motion replay (if enabled).
    fn replay_ready(&mut self, slow_mo: bool) -> bool {
        if !slow_mo {
            self.frames.clear();
            return false;
        }
        self.replay = self.frames.drain(..).collect();
        let keep = (REPLAY_SECS / STEP) as usize;
        if self.replay.len() > keep {
            self.replay.drain(..self.replay.len() - keep);
        }
        !self.replay.is_empty()
    }
}

fn place(tf: &mut UiTransform, p: V2) {
    tf.translation = Val2::px(p.x * S, p.y * S);
}

#[allow(clippy::type_complexity, clippy::too_many_arguments)]
fn render_table(
    mut air: ResMut<Air>,
    time: Res<Time>,
    motion: Res<Motion>,
    air_settings: Res<AirSettings>,
    mut puck: Query<&mut UiTransform, (With<PuckNode>, Without<PaddleNode>, Without<TrailDot>, Without<PathDot>, Without<TargetMark>)>,
    mut paddles: Query<(&PaddleNode, &mut UiTransform), (Without<PuckNode>, Without<TrailDot>, Without<PathDot>, Without<TargetMark>)>,
    mut trail: Query<(&TrailDot, &mut UiTransform, &mut BackgroundColor), (Without<PuckNode>, Without<PaddleNode>, Without<PathDot>, Without<TargetMark>)>,
    mut path: Query<(&PathDot, &mut UiTransform, &mut BackgroundColor), (Without<PuckNode>, Without<PaddleNode>, Without<TrailDot>, Without<TargetMark>)>,
    mut mark: Query<(&mut UiTransform, &mut BorderColor), (With<TargetMark>, Without<PuckNode>, Without<PaddleNode>, Without<TrailDot>, Without<PathDot>)>,
    mut hero: Query<&mut UiTransform, (With<ScoreHero>, Without<PuckNode>, Without<PaddleNode>, Without<TrailDot>, Without<PathDot>, Without<TargetMark>)>,
) {
    // Interpolate between the last two physics states (or play back the replay clip).
    let (puck_pos, paddle_pos, trail_src): (V2, [V2; 2], Vec<V2>) = match air.phase {
        Phase::Replay { t } if !air.replay.is_empty() => {
            let i = ((t / STEP) as usize).min(air.replay.len() - 1);
            let f = air.replay[i];
            (f.puck, f.paddles, air.replay[..=i].iter().rev().step_by(3).take(TRAIL).map(|f| f.puck).collect())
        }
        _ => {
            let a = (air.acc / STEP).clamp(0.0, 1.0);
            let lerp = |x: &Body, y: &Body| x.pos.lerp(y.pos, a);
            (
                lerp(&air.prev.puck, &air.table.puck),
                [lerp(&air.prev.paddles[0], &air.table.paddles[0]), lerp(&air.prev.paddles[1], &air.table.paddles[1])],
                air.frames.iter().rev().step_by(3).take(TRAIL).map(|f| f.puck).collect(),
            )
        }
    };
    if let Ok(mut tf) = puck.single_mut() {
        place(&mut tf, puck_pos);
    }
    for (p, mut tf) in &mut paddles {
        place(&mut tf, paddle_pos[p.0]);
    }
    let trails_on = motion.trails && !motion.reduced;
    for (d, mut tf, mut bg) in &mut trail {
        match trail_src.get(d.0 + 1).filter(|_| trails_on) {
            Some(&p) => {
                place(&mut tf, p);
                let fade = 1.0 - d.0 as f32 / TRAIL as f32;
                bg.0 = Color::WHITE.with_alpha(0.07 * fade);
                tf.scale = Vec2::splat(0.3 + 0.5 * fade);
            }
            None => bg.0 = Color::NONE,
        }
    }
    let show_plan = air_settings.ai_view && air.phase == Phase::Playing;
    let plan = &air.brain.plan;
    for (d, mut tf, mut bg) in &mut path {
        match plan.path.get(d.0 + 1).filter(|_| show_plan) {
            Some(&p) => {
                place(&mut tf, p);
                bg.0 = AI.with_alpha(0.55 - 0.4 * d.0 as f32 / PATH_DOTS as f32);
            }
            None => bg.0 = Color::NONE,
        }
    }
    if let Ok((mut tf, mut border)) = mark.single_mut() {
        place(&mut tf, plan.target);
        *border = BorderColor::all(if show_plan { AI.with_alpha(0.8) } else { Color::NONE });
    }
    if let Some(seq) = &mut air.score_pop {
        let s = seq.tick(time.delta_secs() * motion.speed);
        let done = seq.done() || motion.reduced;
        if let Ok(mut tf) = hero.single_mut() {
            tf.scale = Vec2::splat(if done { 1.0 } else { s });
        }
        if done {
            air.score_pop = None;
        }
    }
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn update_panels(
    mut commands: Commands,
    air: Res<Air>,
    settings: Res<Settings>,
    mut texts: Query<(&AirText, &mut Text)>,
    hero: Query<Entity, With<ScoreHero>>,
    stats: Query<Entity, With<StatsBody>>,
    mut badge: Query<&mut Node, (With<ReplayBadge>, Without<CountdownDigit>)>,
    mut digit: Query<(&mut Node, &Children), (With<CountdownDigit>, Without<ReplayBadge>)>,
    mut digit_text: Query<&mut Text, Without<AirText>>,
    mut last: Local<(u64, String, f32)>,
) {
    let plan = &air.brain.plan;
    let p = air.brain.params;
    for (slot, mut t) in &mut texts {
        match slot {
            AirText::Status => {
                t.0 = match (air.phase, air.table.winner()) {
                    (_, Some(0)) => spaced("You win"),
                    (_, Some(_)) => spaced("AI wins"),
                    (Phase::Replay { .. }, _) => format!("{}   {REPLAY_SPEED}x", spaced("Replay")),
                    (Phase::Countdown { .. }, _) => spaced("Get ready"),
                    _ => spaced("Live"),
                }
            }
            AirText::Mode => t.0 = plan.mode.name().to_string(),
            AirText::Reason => {
                let margin = plan.reach_margin.map_or(String::new(), |m| {
                    if m >= 0.0 { format!("\nReach margin: {:.0} ms to spare", m * 1000.0) } else { format!("\nExpected to arrive {:.0} ms late", -m * 1000.0) }
                });
                let aim = if plan.mode == Mode::Strike { "\nAim: your goal (with aim noise)" } else { "" };
                t.0 = format!(
                    "{}{margin}{aim}\n\n{} limits: sees the puck {:.0} ms late, top speed {:.0} u/s, aim error ±{:.0}°, replans every {:.0} ms.\nRed dots: the puck path it predicted from its delayed view. Ring: where it is heading.",
                    plan.reason,
                    settings.difficulty.name(),
                    p.reaction * 1000.0,
                    p.max_speed,
                    p.aim_error.to_degrees(),
                    p.replan * 1000.0
                );
            }
            AirText::Report => {
                if let Some(r) = &air.report {
                    t.0 = r.summary.clone();
                }
            }
            AirText::Taunt => t.0 = air.taunt.as_ref().map_or(String::new(), |(s, _)| s.clone()),
        }
    }
    if let Ok((mut n, children)) = digit.single_mut() {
        let shown = match air.phase {
            Phase::Countdown { left, .. } => Some(left.ceil().max(1.0) as u8),
            _ => None,
        };
        let want = if shown.is_some() { Display::Flex } else { Display::None };
        if n.display != want {
            n.display = want;
        }
        if let (Some(d), Some(&c)) = (shown, children.first())
            && let Ok(mut t) = digit_text.get_mut(c)
        {
            let s = d.to_string();
            if t.0 != s {
                t.0 = s;
            }
        }
    }
    if let Ok(mut n) = badge.single_mut() {
        n.display = if matches!(air.phase, Phase::Replay { .. }) { Display::Flex } else { Display::None };
    }
    let score = format!("{}:{}", air.table.score[0], air.table.score[1]);
    let hero_key = format!("{score}{}", settings.dot_digits);
    if last.1 != hero_key
        && let Ok(h) = hero.single()
    {
        last.1 = hero_key;
        commands.entity(h).despawn_children();
        if settings.dot_digits {
            spawn_dots(&mut commands, h, &score, 11.0, TEXT);
        } else {
            commands.spawn((strong(score, 84.0, TEXT), ChildOf(h)));
        }
    }
    if last.0 == air.version {
        return;
    }
    last.0 = air.version;
    let Ok(body) = stats.single() else { return };
    commands.entity(body).despawn_children();
    let [you, ai] = &air.tracker.players;
    let speed = |v: Option<f32>| v.map_or("-".into(), |v| format!("{v:.0} u/s"));
    let rate = |v: Option<f32>| v.map_or("-".into(), |v| format!("{:.0}%", v * 100.0));
    commands.spawn((
        Node { padding: UiRect::horizontal(px(4)), ..default() },
        ChildOf(body),
        children![
            (mono("", 10.0, FAINT), Node { width: px(200), ..default() }),
            (mono("You", 10.0, MUTED), Node { width: px(140), ..default() }),
            mono("AI", 10.0, MUTED),
        ],
    ));
    let rows = [
        ("Goals", you.goals.to_string(), ai.goals.to_string()),
        ("Paddle touches", you.hits.to_string(), ai.hits.to_string()),
        ("Shots on target", you.shots_on_target.to_string(), ai.shots_on_target.to_string()),
        ("Saves / shots faced", format!("{} / {}", you.saves, you.faced), format!("{} / {}", ai.saves, ai.faced)),
        ("Save rate", rate(you.save_rate()), rate(ai.save_rate())),
        ("Average shot speed", speed(you.avg_shot_speed()), speed(ai.avg_shot_speed())),
        ("Fastest shot", speed(you.max_shot_speed()), speed(ai.max_shot_speed())),
    ];
    for (label, a, b) in rows {
        commands.spawn((
            Node { padding: UiRect::horizontal(px(4)), flex_shrink: 0.0, ..default() },
            ChildOf(body),
            children![
                (text(label, 14.0, MUTED), Node { width: px(200), ..default() }),
                (mono_cased(a, 14.0, TEXT), Node { width: px(140), ..default() }),
                mono_cased(b, 14.0, TEXT),
            ],
        ));
    }
}

fn update_toggles(
    settings: Res<Settings>,
    air_settings: Res<AirSettings>,
    motion: Res<Motion>,
    mut captions: Query<(&ToggleCaption, &mut Text)>,
    mut toggles: Query<(&UiAction, &Children, &mut BackgroundColor), With<Toggle>>,
    mut icon_colors: Query<&mut TextColor, Without<ToggleCaption>>,
) {
    if !(settings.is_changed() || air_settings.is_changed() || motion.is_changed()) {
        return;
    }
    for (cap, mut t) in &mut captions {
        t.0 = match cap.0 {
            UiAction::CycleDifficulty => settings.difficulty.name().to_uppercase(),
            UiAction::ToggleSlowMo => "SLOW-MO".into(),
            UiAction::ToggleAiView => "AI VIEW".into(),
            UiAction::ToggleTrails => "TRAILS".into(),
            UiAction::ToggleTaunts => "TAUNTS".into(),
            _ => continue,
        };
    }
    for (action, children, mut bg) in &mut toggles {
        let on = match action {
            UiAction::CycleDifficulty => settings.difficulty != game_core::Difficulty::Easy,
            UiAction::ToggleSlowMo => air_settings.slow_mo,
            UiAction::ToggleAiView => air_settings.ai_view,
            UiAction::ToggleTrails => motion.trails,
            UiAction::ToggleTaunts => settings.taunts,
            _ => continue,
        };
        if let Some(&child) = children.first()
            && let Ok(mut color) = icon_colors.get_mut(child)
        {
            paint_toggle(&mut bg, &mut color, on);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn on_action(
    ev: On<Activate>,
    actions: Query<&UiAction>,
    state: Res<State<AppState>>,
    mut air: ResMut<Air>,
    mut settings: ResMut<Settings>,
    mut air_settings: ResMut<AirSettings>,
    mut motion: ResMut<Motion>,
) {
    if *state.get() != AppState::AirHockey {
        return;
    }
    let Ok(&action) = actions.get(ev.entity) else { return };
    match action {
        UiAction::NewGame => {
            let version = air.version + 1;
            *air = Air::new(&settings);
            air.version = version;
        }
        UiAction::CycleDifficulty => settings.difficulty = settings.difficulty.next(),
        UiAction::ToggleSlowMo => air_settings.slow_mo = !air_settings.slow_mo,
        UiAction::ToggleAiView => air_settings.ai_view = !air_settings.ai_view,
        UiAction::ToggleTrails => motion.trails = !motion.trails,
        UiAction::ToggleTaunts => settings.taunts = !settings.taunts,
        UiAction::SkipReplay => {
            if matches!(air.phase, Phase::Replay { .. }) {
                air.phase = Phase::countdown(&air.table);
            }
        }
        _ => {}
    }
}

/// Self-test: an Expert-level brain plays the human seat; screenshots during play, during
/// a replay and after a few goals.
fn self_test(
    mut commands: Commands,
    mut t: ResMut<SelfTest>,
    mut air: ResMut<Air>,
    mut bot: Local<Option<Brain>>,
    time: Res<Time>,
    mut exit: MessageWriter<AppExit>,
) {
    use bevy::render::view::screenshot::{Screenshot, save_to_disk};
    let bot = bot.get_or_insert_with(|| Brain::new(0, params(game_core::Difficulty::Hard), 99));
    bot.observe(&air.table);
    air.human_target = bot.target(&air.table);
    t.timer += time.delta_secs();
    let dir = t.dir.clone();
    let mut shot = |name: &str| {
        commands.spawn(Screenshot::primary_window()).observe(save_to_disk(dir.join(name)));
    };
    match t.step {
        0 if t.timer > 1.5 => {
            shot("1-play.png");
            t.step = 1;
        }
        1 if matches!(air.phase, Phase::Replay { t } if t > 0.5) => {
            shot("2-replay.png");
            t.step = 2;
        }
        2 if air.table.score.iter().sum::<u32>() >= 3 || t.timer > 90.0 => {
            shot("3-later.png");
            t.step = 3;
            t.timer = 0.0;
        }
        3 if t.timer > 1.0 => {
            exit.write(AppExit::Success);
        }
        1 | 2 if t.timer > 120.0 => {
            exit.write(AppExit::Success);
        }
        _ => {}
    }
}
