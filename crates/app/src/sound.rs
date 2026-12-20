//! Bridges game events to the `audio` engine. Interface sounds come from generic hooks
//! (hover, press, toggles, navigation); turn-game sounds come from diffing `Match<G>`
//! each frame, so no game logic had to change. Volumes come from environment variables:
//! ARENA_VOLUME (master), ARENA_VOLUME_UI, ARENA_VOLUME_GAME, ARENA_VOLUME_AI (0-100),
//! ARENA_RATING_SOUNDS=0 to silence move-rating sounds, ARENA_MUTE=1 for silence.

use crate::theme::{CARD_LIGHT, Toggle, UiAction};
use crate::turn_screen::{Match, TurnGame};
use audio::{Category, Engine, Play, Sound};
use bevy::picking::hover::Hovered;
use bevy::prelude::*;
use bevy::ui_widgets::Activate;
use game_core::analysis::MoveClass;

#[derive(Resource)]
pub struct Sfx {
    pub engine: Engine,
    pub ratings: bool,
}

impl Sfx {
    pub fn play(&self, s: Sound) {
        self.engine.play(s);
    }
    pub fn send(&self, p: Play) {
        self.engine.send(p);
    }
}

fn env_volume(name: &str) -> Option<f32> {
    std::env::var(name).ok()?.trim().parse::<f32>().ok().map(|v| (v / 100.0).clamp(0.0, 1.0))
}

pub fn class_sound(c: MoveClass) -> Sound {
    match c {
        MoveClass::Brilliant => Sound::ClassBrilliant,
        MoveClass::Great => Sound::ClassGreat,
        MoveClass::Best => Sound::ClassBest,
        MoveClass::Excellent => Sound::ClassExcellent,
        MoveClass::Good => Sound::ClassGood,
        MoveClass::Inaccuracy => Sound::ClassInaccuracy,
        MoveClass::Mistake => Sound::ClassMistake,
        MoveClass::Blunder => Sound::ClassBlunder,
    }
}

/// Seconds the result fanfare waits so it follows the last move's own sound/animation.
const RESULT_DELAY: f32 = 1.0;

pub struct SoundPlugin;

impl Plugin for SoundPlugin {
    fn build(&self, app: &mut App) {
        let engine = Engine::start();
        if let Some(v) = env_volume("ARENA_VOLUME") {
            engine.set_master(v);
        }
        for (name, cat) in [("ARENA_VOLUME_UI", Category::Ui), ("ARENA_VOLUME_GAME", Category::Game), ("ARENA_VOLUME_AI", Category::Ai)] {
            if let Some(v) = env_volume(name) {
                engine.set_volume(cat, v);
            }
        }
        // Self-tests run silently unless asked otherwise; the code paths still run.
        let selftest_quiet = std::env::var_os("ARENA_SELFTEST").is_some() && std::env::var_os("ARENA_SELFTEST_AUDIO").is_none();
        engine.set_muted(std::env::var("ARENA_MUTE").is_ok_and(|v| v == "1") || selftest_quiet);
        let ratings = std::env::var("ARENA_RATING_SOUNDS").map_or(true, |v| v != "0");
        app.insert_resource(Sfx { engine, ratings })
            .init_resource::<PendingToggle>()
            .add_systems(Update, (hover_sounds, startup_report))
            .add_systems(PostUpdate, toggle_sounds)
            .add_observer(press_sounds);
    }
}

/// One second after launch: print where audio goes and play a short chime, so a
/// silent setup is obvious immediately.
fn startup_report(sfx: Res<Sfx>, time: Res<Time<Real>>, mut done: Local<bool>) {
    if *done || time.elapsed_secs() < 1.0 {
        return;
    }
    *done = true;
    let muted = sfx.engine.volumes().master() == 0.0 || std::env::var_os("ARENA_SELFTEST").is_some();
    println!("audio: {}{}", sfx.engine.status(), if muted { " (muted)" } else { "" });
    sfx.play(Sound::MatchStart);
}

fn hover_sounds(sfx: Res<Sfx>, q: Query<(&Hovered, Option<&UiAction>), Changed<Hovered>>) {
    for (h, action) in &q {
        if !h.get() {
            continue;
        }
        match action {
            Some(UiAction::DropColumn(_)) => sfx.play(Sound::ColumnSelect),
            // Board squares would tick constantly while the mouse crosses the board.
            Some(UiAction::Square(_) | UiAction::Cell(_)) => {}
            _ => sfx.play(Sound::UiHover),
        }
    }
}

/// A pressed toggle: its sound is chosen once its new on/off colour is painted.
#[derive(Resource, Default)]
struct PendingToggle(Option<(Entity, u8)>);

fn press_sounds(ev: On<Activate>, sfx: Res<Sfx>, q: Query<(&UiAction, Has<Toggle>)>, mut pending: ResMut<PendingToggle>) {
    let Ok((action, is_toggle)) = q.get(ev.entity) else { return };
    match action {
        _ if is_toggle => pending.0 = Some((ev.entity, 0)),
        UiAction::Goto(_) => sfx.play(Sound::Navigate),
        // Board input has its own sounds in each game screen.
        UiAction::DropColumn(_) | UiAction::Square(_) | UiAction::Cell(_) | UiAction::Promote(_) | UiAction::Pass => {}
        _ => sfx.play(Sound::UiClick),
    }
}

fn toggle_sounds(sfx: Res<Sfx>, mut pending: ResMut<PendingToggle>, q: Query<Ref<BackgroundColor>, With<Toggle>>) {
    let Some((e, frames)) = pending.0 else { return };
    match q.get(e) {
        Ok(bg) if bg.is_changed() => {
            sfx.play(if bg.0 == CARD_LIGHT { Sound::ToggleOn } else { Sound::ToggleOff });
            pending.0 = None;
        }
        // Nothing repainted (or the toggle vanished): fall back to a plain click.
        _ if frames >= 3 => {
            sfx.play(Sound::UiClick);
            pending.0 = None;
        }
        _ => pending.0 = Some((e, frames + 1)),
    }
}

#[derive(Default)]
pub struct Seen {
    game: Option<u32>,
    analysed: usize,
    searching: bool,
    result: bool,
    taunt: bool,
    best: Option<u32>,
}

/// Shared sounds for every turn-based game: match start, AI search identity, move
/// ratings, taunts and the result.
pub fn turn_sounds<G: TurnGame>(m: Res<Match<G>>, sfx: Res<Sfx>, mut seen: Local<Seen>) {
    if seen.game != Some(m.game) {
        *seen = Seen { game: Some(m.game), analysed: m.records.iter().filter(|r| r.analysis.is_some()).count(), ..default() };
        sfx.send(Play::new(Sound::MatchStart).after(0.15));
        return;
    }
    if m.searching != seen.searching {
        seen.searching = m.searching;
        sfx.play(if m.searching { Sound::AiSearchStart } else { Sound::AiSearchDone });
        seen.best = None;
    }
    // A new best root move at a completed depth (rate-limited by the engine).
    if m.searching
        && let Some(p) = &m.live
        && p.candidates_evaluated == p.candidates_total
        && p.depth >= 2
        && let Some(best) = p.ranked.first()
    {
        if seen.best.is_some_and(|id| id != best.action_id) {
            sfx.play(Sound::AiBestCandidate);
        }
        seen.best = Some(best.action_id);
    }
    let analysed = m.records.iter().filter(|r| r.analysis.is_some()).count();
    if analysed > seen.analysed {
        seen.analysed = analysed;
        if sfx.ratings
            && let Some(a) = m.records.iter().rev().find_map(|r| r.analysis.as_ref())
        {
            sfx.send(Play::new(class_sound(a.class)).after(0.25));
        }
    } else if analysed < seen.analysed {
        seen.analysed = analysed;
    }
    let taunt = m.taunt.is_some();
    if taunt && !seen.taunt {
        sfx.send(Play::new(Sound::Notify).after(0.4));
    }
    seen.taunt = taunt;
    let over = m.result.is_some();
    if over
        && !seen.result
        && let Some((winner, _)) = m.result
    {
        let s = match winner {
            Some(w) if w == m.human => Sound::Victory,
            Some(_) => Sound::Defeat,
            None => Sound::Notify,
        };
        sfx.send(Play::new(s).after(RESULT_DELAY));
    }
    seen.result = over;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_class_has_a_distinct_sound() {
        let mut v: Vec<Sound> = MoveClass::ALL.iter().map(|&c| class_sound(c)).collect();
        v.dedup();
        assert_eq!(v.len(), MoveClass::ALL.len());
        assert!(v.iter().all(|s| s.category() == Category::Ai));
    }
}
