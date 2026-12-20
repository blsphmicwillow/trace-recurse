//! Developer overlay (F3) and display settings: VSync, frame-rate cap, window mode.
//! Frame statistics are measured here from real frame deltas.

use crate::theme::*;
use bevy::picking::Pickable;
use bevy::prelude::*;
use bevy::window::{PresentMode, PrimaryWindow, WindowMode};
use game_core::analysis::SearchProgress;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

static TASKS: AtomicUsize = AtomicUsize::new(0);
static SEARCH_MS: AtomicU64 = AtomicU64::new(0);
static SEARCH_NODES: AtomicU64 = AtomicU64::new(0);
static SEARCH_CANDIDATES: AtomicU64 = AtomicU64::new(0);

/// Counts a running background task for the overlay; decrements on drop.
pub struct TaskGuard;

impl TaskGuard {
    pub fn new() -> Self {
        TASKS.fetch_add(1, Ordering::Relaxed);
        TaskGuard
    }
}

impl Drop for TaskGuard {
    fn drop(&mut self) {
        TASKS.fetch_sub(1, Ordering::Relaxed);
    }
}

pub fn record_search(p: &SearchProgress) {
    SEARCH_MS.store(p.elapsed_ms, Ordering::Relaxed);
    SEARCH_NODES.store(p.nodes, Ordering::Relaxed);
    SEARCH_CANDIDATES.store(p.candidates_evaluated as u64, Ordering::Relaxed);
}

/// Billiards plans report simulations in place of searched positions.
pub fn record_billiards_plan(ms: u64, simulations: u64, candidates: u64) {
    SEARCH_MS.store(ms, Ordering::Relaxed);
    SEARCH_NODES.store(simulations, Ordering::Relaxed);
    SEARCH_CANDIDATES.store(candidates, Ordering::Relaxed);
}

/// Display preferences.
#[derive(Resource, Clone, Copy, Debug, PartialEq)]
pub struct Display {
    pub vsync: bool,
    /// 0 = uncapped.
    pub fps_cap: u32,
    pub fullscreen: bool,
    pub overlay: bool,
}

impl Default for Display {
    fn default() -> Self {
        Self { vsync: true, fps_cap: 0, fullscreen: false, overlay: false }
    }
}

pub const FPS_CAPS: [u32; 4] = [0, 60, 120, 144];

#[derive(Resource, Default)]
struct FrameStats {
    /// Last 300 frame times in seconds.
    times: VecDeque<f32>,
}

impl FrameStats {
    fn fps(&self) -> f32 {
        let n = self.times.len().min(60);
        if n == 0 {
            return 0.0;
        }
        n as f32 / self.times.iter().rev().take(n).sum::<f32>()
    }
    /// FPS at the 99th-percentile frame time (the "1% low").
    fn one_percent_low(&self) -> f32 {
        let mut v: Vec<f32> = self.times.iter().copied().collect();
        if v.is_empty() {
            return 0.0;
        }
        v.sort_by(|a, b| b.total_cmp(a));
        let k = (v.len() / 100).max(1);
        1.0 / (v[..k].iter().sum::<f32>() / k as f32)
    }
}

#[derive(Component)]
struct Overlay;
#[derive(Component)]
struct OverlayText;
#[derive(Component)]
struct FrameBar(usize);

const BARS: usize = 90;

pub struct DiagnosticsPlugin;

impl Plugin for DiagnosticsPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<Display>()
            .init_resource::<FrameStats>()
            .add_systems(Startup, spawn_overlay)
            .add_systems(Update, (collect, toggle_key, apply_display, update_overlay).chain())
            .add_systems(Last, frame_limiter);
    }
}

fn collect(time: Res<Time<Real>>, mut stats: ResMut<FrameStats>) {
    if stats.times.len() >= 300 {
        stats.times.pop_front();
    }
    stats.times.push_back(time.delta_secs());
}

fn toggle_key(keys: Res<ButtonInput<KeyCode>>, mut display: ResMut<Display>) {
    if keys.just_pressed(KeyCode::F3) {
        display.overlay = !display.overlay;
    }
}

fn apply_display(display: Res<Display>, mut window: Query<&mut Window, With<PrimaryWindow>>) {
    if !display.is_changed() {
        return;
    }
    if let Ok(mut w) = window.single_mut() {
        let present = if display.vsync { PresentMode::AutoVsync } else { PresentMode::AutoNoVsync };
        if w.present_mode != present {
            w.present_mode = present;
        }
        let mode = if display.fullscreen { WindowMode::BorderlessFullscreen(MonitorSelection::Current) } else { WindowMode::Windowed };
        if w.mode != mode {
            w.mode = mode;
        }
    }
}

/// Sleep away the rest of the frame budget when a cap is set.
/// shortcut: thread::sleep granularity is ~1 ms on Linux, so caps are approximate; use a
/// spin-wait tail if tighter pacing is ever needed.
fn frame_limiter(display: Res<Display>, mut last: Local<Option<Instant>>) {
    let now = Instant::now();
    if display.fps_cap > 0
        && let Some(prev) = *last
    {
        let budget = Duration::from_secs_f64(1.0 / display.fps_cap as f64);
        let spent = now - prev;
        if spent < budget {
            std::thread::sleep(budget - spent);
        }
    }
    *last = Some(Instant::now());
}

fn spawn_overlay(mut commands: Commands) {
    commands.spawn((
        Overlay,
        Node {
            display: bevy::ui::Display::None,
            position_type: PositionType::Absolute,
            right: px(16),
            top: px(16),
            flex_direction: FlexDirection::Column,
            row_gap: px(8),
            padding: UiRect::all(px(14)),
            border_radius: BorderRadius::all(px(16)),
            ..default()
        },
        BackgroundColor(Color::BLACK.with_alpha(0.85)),
        GlobalZIndex(50),
        Pickable::IGNORE,
        children![
            (mono_cased("", 12.0, TEXT), OverlayText),
            (
                Node { height: px(40), align_items: AlignItems::FlexEnd, column_gap: px(1), ..default() },
                Pickable::IGNORE,
                Children::spawn(SpawnIter(
                    (0..BARS).map(|i| { (FrameBar(i), Node { width: px(2), height: px(1), ..default() }, BackgroundColor(MUTED), Pickable::IGNORE) })
                )),
            ),
        ],
    ));
}

#[allow(clippy::type_complexity, clippy::too_many_arguments)]
fn update_overlay(
    display: Res<Display>,
    stats: Res<FrameStats>,
    air: Option<Res<crate::air_hockey_screen::Air>>,
    sfx: Option<Res<crate::sound::Sfx>>,
    entities: Query<()>,
    mut overlay: Query<&mut Node, (With<Overlay>, Without<FrameBar>)>,
    mut text: Query<&mut Text, With<OverlayText>>,
    mut bars: Query<(&FrameBar, &mut Node, &mut BackgroundColor), Without<Overlay>>,
    mut since: Local<f32>,
    time: Res<Time<Real>>,
) {
    if let Ok(mut n) = overlay.single_mut() {
        let want = if display.overlay { bevy::ui::Display::Flex } else { bevy::ui::Display::None };
        if n.display != want {
            n.display = want;
        }
    }
    if !display.overlay {
        return;
    }
    // Text refreshes 4x a second so it stays readable; bars every frame.
    *since += time.delta_secs();
    if *since >= 0.25 {
        *since = 0.0;
        if let Ok(mut t) = text.single_mut() {
            let ft = stats.times.back().copied().unwrap_or(0.0) * 1000.0;
            let physics =
                air.as_ref().map_or("n/a (no physics on this screen)".to_string(), |a| format!("{:.2} ms ({} steps)", a.physics_ms, a.steps_last_frame));
            t.0 = format!(
                "FPS        {:>6.1}\nframe      {:>6.2} ms\n1% low     {:>6.1} fps\nCPU/GPU    not measured (needs render diagnostics)\nphysics    {physics}\nAI search  {} ms, {} positions, {} candidates\nbg tasks   {}\nentities   {}\nvsync {}  cap {}\naudio      {}",
                stats.fps(),
                ft,
                stats.one_percent_low(),
                SEARCH_MS.load(Ordering::Relaxed),
                SEARCH_NODES.load(Ordering::Relaxed),
                SEARCH_CANDIDATES.load(Ordering::Relaxed),
                TASKS.load(Ordering::Relaxed),
                entities.iter().count(),
                if display.vsync { "on" } else { "off" },
                if display.fps_cap == 0 { "none".into() } else { display.fps_cap.to_string() },
                sfx.as_ref().map_or("off".into(), |s| s.engine.status()),
            );
        }
    }
    let n = stats.times.len();
    for (b, mut node, mut bg) in &mut bars {
        let t = if b.0 + n >= BARS { stats.times.get(b.0 + n - BARS).copied() } else { None };
        let ms = t.unwrap_or(0.0) * 1000.0;
        node.height = px((ms * 1.2).clamp(1.0, 40.0));
        bg.0 = if ms > 20.0 { RED } else { MUTED };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_percent_low_reflects_spikes() {
        let mut s = FrameStats::default();
        for _ in 0..198 {
            s.times.push_back(1.0 / 120.0);
        }
        s.times.push_back(0.05);
        s.times.push_back(0.05);
        assert!((s.fps() - 120.0).abs() < 25.0);
        assert!((s.one_percent_low() - 20.0).abs() < 0.5);
    }
}
