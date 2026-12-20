#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]
//! TRACE RECURSE desktop application: Bevy shell, home screen and game screens.

mod air_hockey_screen;
mod anim;
mod battleship_screen;
mod billiards_screen;
mod blackjack_screen;
mod checkers_screen;
mod chess_screen;
mod connect_four_screen;
mod diagnostics;
mod duel_screen;
mod go_screen;
mod gomoku_screen;
mod history_ui;
mod pixel_face;
mod profile;
mod reversi_screen;
mod sound;
mod theme;
mod turn_screen;
mod update;

use bevy::picking::Pickable;
use bevy::picking::hover::Hovered;
use bevy::prelude::*;
use bevy::ui_widgets::Button;
use theme::*;

#[derive(States, Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum AppState {
    #[default]
    Menu,
    ConnectFour,
    Chess,
    AirHockey,
    Billiards,
    Reversi,
    Gomoku,
    Checkers,
    Go,
    Rps,
    Cipher,
    Equilibrium,
    Blackjack,
    Battleship,
}

fn main() {
    // ARENA_SELFTEST=<dir>: play one automated game, save screenshots there, then exit.
    let self_test = std::env::var_os("ARENA_SELFTEST").map(std::path::PathBuf::from);
    let mut app = App::new();
    app.add_plugins(
        DefaultPlugins.set(WindowPlugin {
            primary_window: Some(Window {
                title: "TRACE RECURSE".into(),
                // ARENA_SIZE=WxH overrides the window size (used to check small screens).
                resolution: std::env::var("ARENA_SIZE")
                    .ok()
                    .and_then(|v| v.split_once('x').and_then(|(w, h)| Some((w.parse::<u32>().ok()?, h.parse::<u32>().ok()?))))
                    .unwrap_or((1600, 980))
                    .into(),
                ..default()
            }),
            ..default()
        }),
    )
    .insert_resource(ClearColor(BG))
    // ARENA_SELFTEST_GAME=chess|connect-four picks the screen the self-test plays.
    .insert_state(match (&self_test, std::env::var("ARENA_SELFTEST_GAME").as_deref()) {
        (None, _) => AppState::Menu,
        (Some(_), Ok("chess")) => AppState::Chess,
        (Some(_), Ok("air-hockey")) => AppState::AirHockey,
        (Some(_), Ok("billiards")) => AppState::Billiards,
        (Some(_), Ok("menu")) => AppState::Menu,
        (Some(_), Ok("reversi")) => AppState::Reversi,
        (Some(_), Ok("gomoku")) => AppState::Gomoku,
        (Some(_), Ok("checkers")) => AppState::Checkers,
        (Some(_), Ok("go")) => AppState::Go,
        (Some(_), Ok("rps")) => AppState::Rps,
        (Some(_), Ok("cipher")) => AppState::Cipher,
        (Some(_), Ok("equilibrium")) => AppState::Equilibrium,
        (Some(_), Ok("blackjack")) => AppState::Blackjack,
        (Some(_), Ok("battleship")) => AppState::Battleship,
        (Some(_), _) => AppState::ConnectFour,
    })
    // Fonts must exist before the first screen spawns (initial OnEnter runs before Startup).
    .add_systems(PreStartup, load_fonts)
    .add_systems(Startup, |mut commands: Commands| {
        commands.spawn(Camera2d);
    })
    .add_systems(OnEnter(AppState::Menu), spawn_home)
    .add_plugins((anim::AnimPlugin, diagnostics::DiagnosticsPlugin, sound::SoundPlugin, update::UpdatePlugin, profile::ProfilePlugin))
    .add_systems(Update, (update_home_toggles, home_tile_hover).run_if(in_state(AppState::Menu)))
    .add_observer(on_settings_action)
    .add_systems(OnEnter(AppState::Menu), anim::spawn_screen_fade)
    .add_systems(OnEnter(AppState::ConnectFour), anim::spawn_screen_fade)
    .add_systems(OnEnter(AppState::Chess), anim::spawn_screen_fade)
    .add_systems(OnEnter(AppState::Reversi), anim::spawn_screen_fade)
    .add_systems(OnEnter(AppState::Gomoku), anim::spawn_screen_fade)
    .add_systems(OnEnter(AppState::Checkers), anim::spawn_screen_fade)
    .add_systems(OnEnter(AppState::Go), anim::spawn_screen_fade)
    .add_systems(Update, (button_hover, wheel_scroll, fit_to_window))
    .add_observer(on_nav_action)
    .add_plugins((
        connect_four_screen::ConnectFourPlugin,
        chess_screen::ChessPlugin,
        air_hockey_screen::AirHockeyPlugin,
        billiards_screen::BilliardsPlugin,
        reversi_screen::ReversiPlugin,
        gomoku_screen::GomokuPlugin,
        checkers_screen::CheckersPlugin,
        go_screen::GoPlugin,
    ))
    .add_plugins((
        duel_screen::DuelPlugin::<duel::rps::Rps>::default(),
        duel_screen::DuelPlugin::<duel::cipher::Cipher>::default(),
        duel_screen::DuelPlugin::<duel::equilibrium::Equilibrium>::default(),
        blackjack_screen::BlackjackPlugin,
        battleship_screen::BattleshipPlugin,
    ));
    if let Some(dir) = self_test {
        app.insert_resource(turn_screen::SelfTest::new(dir));
        app.add_systems(Update, home_self_test.run_if(in_state(AppState::Menu)));
    }
    app.run();
}

/// Root node every screen spawns into: content row on top, dock at the bottom.
/// Returns the content row.
pub fn screen_root(commands: &mut Commands, state: AppState) -> Entity {
    let root = commands
        .spawn((
            DespawnOnExit(state),
            Node {
                width: percent(100),
                height: percent(100),
                // Without this the root grows to its content and pushes the dock off-screen.
                min_height: px(0),
                flex_direction: FlexDirection::Column,
                padding: UiRect::all(px(28)),
                row_gap: px(20),
                ..default()
            },
        ))
        .id();
    let content = commands.spawn((Node { flex_grow: 1.0, min_height: px(0), column_gap: px(22), ..default() }, ChildOf(root))).id();
    spawn_dock(commands, root, state);
    content
}

/// One home tile per game: what the AI actually does there.
const GAME_INFO: &[(AppState, &str, &str)] = &[
    (AppState::Chess, "Full rules and an alpha-beta search with quiescence. Every move classified, plus a rough Elo estimate.", "Search  /  depth 1-8"),
    (AppState::ConnectFour, "Searches up to the whole 42-ply game tree on Expert. Watch threats being found live.", "Search  /  up to 42 ply"),
    (AppState::AirHockey, "240 Hz physics against an AI limited by reaction time, top speed and aim error.", "Real time  /  240 Hz"),
    (AppState::Billiards, "8-ball. The AI plays out every candidate shot with its own aim error before it shoots.", "Simulation  /  8-ball"),
    (AppState::Reversi, "Alpha-beta with a transposition table, weighing mobility, corners and stable discs.", "Search  /  exact endgame"),
    (AppState::Gomoku, "Threat-space pruning with alpha-beta: fours are answered first, threes weighed in every line.", "Search  /  threat space"),
    (AppState::Checkers, "American rules with forced captures and multi-jumps. Alpha-beta weighs material, kings and tempo.", "Search  /  depth 2-40"),
    (AppState::Go, "Monte Carlo tree search with live playout counts and win rates shown with their error bars.", "MCTS  /  9x9 to 19x19"),
    (AppState::Rps, "Markov and reaction models predict you; the AI commits by hash before you choose.", "Prediction  /  Markov"),
    (AppState::Cipher, "Original. Pick a symbol and guess the AI's. Entropy analysis shows how readable you are.", "Prediction  /  entropy"),
    (AppState::Equilibrium, "Original. Split energy between attack, defence and investment against a game-theoretic AI.", "Game theory  /  mixed"),
    (AppState::Blackjack, "Exact expected values by dynamic programming, checked by Monte Carlo. Play the dealer or race the AI.", "DP  /  Monte Carlo"),
    (
        AppState::Battleship,
        "Bayesian targeting over every fleet consistent with your board, with a prior learned from how you place ships.",
        "Bayesian  /  sampling",
    ),
];

#[derive(Component)]
struct HomeTile;

/// Library sections on the home screen.
const CATEGORIES: [&str; 4] = ["Strategy", "Cards and Dice", "Sports and Physics", "Puzzles and Arcade"];

fn category(s: AppState) -> usize {
    match s {
        AppState::Blackjack => 1,
        AppState::AirHockey | AppState::Billiards => 2,
        _ => 0,
    }
}

fn spawn_home(mut commands: Commands) {
    let content = screen_root(&mut commands, AppState::Menu);
    let row =
        commands.spawn((Node { flex_grow: 1.0, column_gap: px(28), align_items: AlignItems::Stretch, min_height: px(0), ..default() }, ChildOf(content))).id();

    // Left: dot-matrix title, tagline, display settings.
    let left = commands
        .spawn((
            Node {
                flex_direction: FlexDirection::Column,
                row_gap: px(18),
                flex_grow: 1.0,
                justify_content: JustifyContent::SpaceBetween,
                padding: UiRect::all(px(8)),
                ..default()
            },
            ChildOf(row),
        ))
        .id();
    let hero = commands.spawn((Node { flex_direction: FlexDirection::Column, row_gap: px(22), ..default() }, ChildOf(left))).id();
    commands.spawn((mono(spaced("Science of competition"), 14.0, INK), ChildOf(hero)));
    let title = commands.spawn((Node { flex_direction: FlexDirection::Column, row_gap: px(16), ..default() }, ChildOf(hero))).id();
    spawn_dots(&mut commands, title, "TRACE", 10.0, TEXT);
    spawn_dots(&mut commands, title, "RECURSE", 10.0, TEXT);
    commands.spawn((
        Node { column_gap: px(10), align_items: AlignItems::Center, ..default() },
        ChildOf(hero),
        children![red_dot(), mono(format!("{} games. Live search, simulation and analysis.", GAME_INFO.len()), 12.0, INK)],
    ));
    // Saved cross-game profile: accuracy per game, with sample size so small n reads as uncertain.
    let prof = commands.spawn((Node { flex_direction: FlexDirection::Column, row_gap: px(6), ..default() }, ChildOf(left))).id();
    commands.spawn((mono(spaced("Your profile"), 12.0, INK), ChildOf(prof)));
    let rows = profile::summary();
    if rows.is_empty() {
        commands.spawn((mono("No saved moves yet. Every analysed move is recorded here.", 11.0, INK), ChildOf(prof)));
    }
    for (game, a) in rows.iter().take(6) {
        let low = if a.n < game_core::stats::MIN_OBSERVATIONS { "  low data" } else { "" };
        commands.spawn((mono(format!("{game:<14} {:>4.0}% accuracy   n={}{low}", a.mean().unwrap_or(0.0), a.n), 11.0, INK), ChildOf(prof)));
    }
    // Same toggle style as the game screens: on the grey background, ink captions.
    commands.spawn((
        Node { flex_direction: FlexDirection::Column, row_gap: px(12), ..default() },
        ChildOf(left),
        children![
            mono(spaced("Display and motion"), 12.0, INK),
            (
                Node { column_gap: px(2), justify_content: JustifyContent::SpaceBetween, ..default() },
                children![
                    toggle(UiAction::ToggleVsync, icons::TIMER),
                    toggle(UiAction::CycleFpsCap, icons::TUNE),
                    toggle(UiAction::ToggleFullscreen, icons::GRID),
                    toggle(UiAction::ToggleReducedMotion, icons::EYE_OFF),
                    toggle(UiAction::CycleAnimSpeed, icons::PLAY),
                    toggle(UiAction::ToggleOverlay, icons::TARGET),
                ],
            ),
            mono("F3  /  performance overlay", 11.0, INK),
        ],
    ));

    // Right: 2x2 grid of game tiles; the whole tile starts the game.
    // The scroller is capped at the row's height so the tiles overflow it and scroll.
    let scroller = commands
        .spawn((
            Node {
                width: px(900),
                flex_shrink: 0.0,
                min_height: px(0),
                max_height: percent(100),
                overflow: Overflow::scroll_y(),
                align_self: AlignSelf::FlexStart,
                ..default()
            },
            ScrollPosition::default(),
            ScrollArea,
            Hovered::default(),
            ChildOf(row),
        ))
        .id();
    let sections = commands.spawn((Node { flex_direction: FlexDirection::Column, row_gap: px(14), width: percent(100), ..default() }, ChildOf(scroller))).id();
    let mut grids = [Entity::PLACEHOLDER; CATEGORIES.len()];
    for (k, title) in CATEGORIES.iter().enumerate() {
        // Categories without games yet are left out rather than shown empty.
        if !GAME_INFO.iter().any(|g| category(g.0) == k) {
            continue;
        }
        let n = GAME_INFO.iter().filter(|g| category(g.0) == k).count();
        commands.spawn((
            Node { column_gap: px(14), align_items: AlignItems::Center, padding: UiRect::top(px(if k == 0 { 0.0 } else { 10.0 })), ..default() },
            ChildOf(sections),
            children![mono(spaced(title), 12.0, INK), mono(format!("/  {n}"), 11.0, INK)],
        ));
        grids[k] = commands
            .spawn((
                Node {
                    display: Display::Grid,
                    grid_template_columns: RepeatedGridTrack::flex(3, 1.0),
                    grid_auto_rows: vec![GridTrack::px(268.0)],
                    row_gap: px(16),
                    column_gap: px(16),
                    width: percent(100),
                    align_content: AlignContent::Start,
                    ..default()
                },
                ChildOf(sections),
            ))
            .id();
    }
    // Tiles in display order (by category), numbered as they appear.
    let mut ordered: Vec<_> = GAME_INFO.iter().collect();
    ordered.sort_by_key(|g| category(g.0));
    for (i, &&(state, about, tag)) in ordered.iter().enumerate() {
        let grid = grids[category(state)];
        let (glyph, name) = NAV.iter().find(|(s, ..)| *s == state).map(|&(_, g, n)| (g, n)).unwrap_or((icons::PLAY, "Game"));
        commands.spawn((
            Button,
            Hovered::default(),
            UiAction::Goto(state),
            HomeTile,
            Node {
                flex_direction: FlexDirection::Column,
                justify_content: JustifyContent::SpaceBetween,
                padding: UiRect::all(px(20)),
                border_radius: BorderRadius::all(px(24)),
                min_height: px(0),
                ..default()
            },
            BackgroundColor(CARD),
            ChildOf(grid),
            children![
                (
                    Node { justify_content: JustifyContent::SpaceBetween, align_items: AlignItems::Center, ..default() },
                    Pickable::IGNORE,
                    children![icon(glyph, 32.0, TEXT), mono(format!("{:02}", i + 1), 12.0, FAINT)],
                ),
                (
                    Node { flex_direction: FlexDirection::Column, row_gap: px(10), ..default() },
                    Pickable::IGNORE,
                    children![strong(name, 24.0, TEXT), text(about, 13.0, MUTED),],
                ),
                (
                    Node { justify_content: JustifyContent::SpaceBetween, align_items: AlignItems::Center, ..default() },
                    Pickable::IGNORE,
                    children![
                        mono(tag, 11.0, FAINT),
                        (
                            Node {
                                width: px(44),
                                height: px(44),
                                border_radius: BorderRadius::MAX,
                                justify_content: JustifyContent::Center,
                                align_items: AlignItems::Center,
                                ..default()
                            },
                            BackgroundColor(CARD_LIGHT),
                            Pickable::IGNORE,
                            children![icon(icons::PLAY, 20.0, INK)],
                        ),
                    ],
                ),
            ],
        ));
    }
}

/// Self-test for the home screen: one screenshot, then exit.
fn home_self_test(
    mut commands: Commands,
    mut t: ResMut<turn_screen::SelfTest>,
    time: Res<Time>,
    mut scroll: Query<&mut ScrollPosition, With<ScrollArea>>,
    mut exit: MessageWriter<AppExit>,
) {
    use bevy::render::view::screenshot::{Screenshot, save_to_disk};
    t.timer += time.delta_secs();
    if t.step == 0 && t.timer > 1.5 {
        commands.spawn(Screenshot::primary_window()).observe(save_to_disk(t.dir.join("home.png")));
        t.step = 1;
    } else if t.step == 1 && t.timer > 2.0 {
        // Scroll to the bottom; the screenshot shows the last tiles if scrolling works.
        scroll.iter_mut().for_each(|mut p| p.y = 10_000.0);
        t.step = 2;
    } else if t.step == 2 && t.timer > 2.6 {
        commands.spawn(Screenshot::primary_window()).observe(save_to_disk(t.dir.join("home-scrolled.png")));
        t.step = 3;
    } else if t.step == 3 && t.timer > 3.5 {
        exit.write(AppExit::Success);
    }
}

/// Home tiles lighten on hover.
#[allow(clippy::type_complexity)]
fn home_tile_hover(
    motion: Res<anim::Motion>,
    mut commands: Commands,
    mut q: Query<(Entity, &Hovered, &BackgroundColor, Option<&mut anim::AnimatedBg>), (With<HomeTile>, Changed<Hovered>)>,
) {
    for (e, h, bg, a) in &mut q {
        let to = if h.get() { BUTTON_HOVER } else { CARD };
        let d = motion.dur(anim::durations::HOVER);
        match a {
            Some(mut a) => a.0.retarget(to, d, anim::Ease::CubicOut),
            None => {
                let mut tw = anim::Tween::settled(bg.0);
                tw.retarget(to, d, anim::Ease::CubicOut);
                commands.entity(e).insert(anim::AnimatedBg(tw));
            }
        }
    }
}

/// Display/motion settings buttons on the home screen.
fn on_settings_action(
    ev: On<bevy::ui_widgets::Activate>,
    actions: Query<&UiAction>,
    mut display: ResMut<diagnostics::Display>,
    mut motion: ResMut<anim::Motion>,
) {
    let Ok(action) = actions.get(ev.entity) else { return };
    match action {
        UiAction::ToggleVsync => display.vsync = !display.vsync,
        UiAction::CycleFpsCap => {
            let i = diagnostics::FPS_CAPS.iter().position(|&c| c == display.fps_cap).unwrap_or(0);
            display.fps_cap = diagnostics::FPS_CAPS[(i + 1) % diagnostics::FPS_CAPS.len()];
        }
        UiAction::ToggleFullscreen => display.fullscreen = !display.fullscreen,
        UiAction::ToggleReducedMotion => motion.reduced = !motion.reduced,
        UiAction::CycleAnimSpeed => {
            motion.speed = match motion.speed {
                s if s < 0.75 => 1.0,
                s if s < 1.5 => 2.0,
                _ => 0.5,
            }
        }
        UiAction::ToggleOverlay => display.overlay = !display.overlay,
        _ => {}
    }
}

fn update_home_toggles(
    display: Res<diagnostics::Display>,
    motion: Res<anim::Motion>,
    mut captions: Query<(&ToggleCaption, &mut Text)>,
    mut toggles: Query<(&UiAction, &Children, &mut BackgroundColor), With<Toggle>>,
    mut icon_colors: Query<&mut TextColor, Without<ToggleCaption>>,
    added: Query<(), Added<Toggle>>,
) {
    if !(display.is_changed() || motion.is_changed() || !added.is_empty()) {
        return;
    }
    for (cap, mut t) in &mut captions {
        t.0 = match cap.0 {
            UiAction::ToggleVsync => "VSYNC".into(),
            UiAction::CycleFpsCap if display.fps_cap == 0 => "NO CAP".into(),
            UiAction::CycleFpsCap => format!("{} FPS", display.fps_cap),
            UiAction::ToggleFullscreen => "FULLSCREEN".into(),
            UiAction::ToggleReducedMotion => "LESS MOTION".into(),
            UiAction::CycleAnimSpeed => format!("ANIM {}X", motion.speed),
            UiAction::ToggleOverlay => "OVERLAY".into(),
            _ => continue,
        };
    }
    for (action, children, mut bg) in &mut toggles {
        let on = match action {
            UiAction::ToggleVsync => display.vsync,
            UiAction::CycleFpsCap => display.fps_cap != 0,
            UiAction::ToggleFullscreen => display.fullscreen,
            UiAction::ToggleReducedMotion => motion.reduced,
            UiAction::CycleAnimSpeed => motion.speed != 1.0,
            UiAction::ToggleOverlay => display.overlay,
            _ => continue,
        };
        if let Some(&child) = children.first()
            && let Ok(mut color) = icon_colors.get_mut(child)
        {
            paint_toggle(&mut bg, &mut color, on);
        }
    }
}

fn on_nav_action(
    ev: On<bevy::ui_widgets::Activate>,
    actions: Query<&UiAction>,
    state: Res<State<AppState>>,
    mut next: ResMut<NextState<AppState>>,
    mut exit: MessageWriter<AppExit>,
) {
    match actions.get(ev.entity) {
        Ok(UiAction::Goto(s)) if *s != **state => next.set(*s),
        Ok(UiAction::Quit) => {
            exit.write(AppExit::Success);
        }
        _ => {}
    }
}

/// The layout is designed for 1600×980; smaller windows scale the whole UI down so
/// nothing ends up off-screen.
fn fit_to_window(windows: Query<&Window, Changed<Window>>, mut scale: ResMut<UiScale>) {
    if let Ok(w) = windows.single() {
        let s = (w.width() / 1600.0).min(w.height() / 980.0).min(1.0);
        if (scale.0 - s).abs() > 0.001 {
            scale.0 = s;
        }
    }
}
