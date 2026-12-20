//! Persistent cross-game player profile: running totals per game and behavioural feature,
//! saved as JSON in the user's data folder. Only the human's observations are stored.

use bevy::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Mutex;

#[derive(Default, Clone, Copy, Serialize, Deserialize)]
pub struct Agg {
    pub sum: f64,
    pub n: u32,
}

impl Agg {
    pub fn mean(&self) -> Option<f64> {
        (self.n > 0).then(|| self.sum / self.n as f64)
    }
}

#[derive(Default, Serialize, Deserialize)]
struct Data {
    games: BTreeMap<String, BTreeMap<String, Agg>>,
}

struct Store {
    data: Data,
    path: Option<PathBuf>,
    dirty: bool,
}

static STORE: Mutex<Option<Store>> = Mutex::new(None);

fn data_dir() -> Option<PathBuf> {
    let base = if cfg!(windows) {
        std::env::var_os("APPDATA").map(PathBuf::from)
    } else {
        std::env::var_os("XDG_DATA_HOME").map(PathBuf::from).or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".local/share")))
    };
    base.map(|b| b.join("trace-recurse"))
}

fn with<R>(f: impl FnOnce(&mut Store) -> R) -> R {
    let mut g = STORE.lock().unwrap_or_else(|e| e.into_inner());
    let s = g.get_or_insert_with(|| {
        // Self-tests and ARENA_PROFILE=0 keep the profile in memory only.
        let persist = std::env::var_os("ARENA_SELFTEST").is_none() && std::env::var("ARENA_PROFILE").as_deref() != Ok("0");
        let path = persist.then(data_dir).flatten().map(|d| d.join("profile.json"));
        let data = path.as_ref().and_then(|p| std::fs::read_to_string(p).ok()).and_then(|s| serde_json::from_str(&s).ok()).unwrap_or_default();
        Store { data, path, dirty: false }
    });
    f(s)
}

/// Record one observation of `feature` for the human in `game`.
pub fn observe(game: &str, feature: &str, value: f32) {
    if !value.is_finite() {
        return;
    }
    with(|s| {
        let a = s.data.games.entry(game.to_string()).or_default().entry(feature.to_string()).or_default();
        a.sum += value as f64;
        a.n += 1;
        s.dirty = true;
    })
}

pub fn agg(game: &str, feature: &str) -> Agg {
    with(|s| s.data.games.get(game).and_then(|g| g.get(feature)).copied().unwrap_or_default())
}

/// (game, accuracy aggregate) for every game with recorded moves, most played first.
pub fn summary() -> Vec<(String, Agg)> {
    let mut v: Vec<_> = with(|s| s.data.games.iter().filter_map(|(g, f)| f.get("accuracy").map(|a| (g.clone(), *a))).collect());
    v.sort_by_key(|(_, a)| std::cmp::Reverse(a.n));
    v
}

fn save() {
    with(|s| {
        let Some(path) = s.path.clone().filter(|_| s.dirty) else { return };
        let Ok(json) = serde_json::to_string_pretty(&s.data) else { return };
        // Write then rename, so a crash mid-write never corrupts the saved profile.
        let tmp = path.with_extension("tmp");
        let ok =
            path.parent().is_some_and(|d| std::fs::create_dir_all(d).is_ok()) && std::fs::write(&tmp, json).is_ok() && std::fs::rename(&tmp, &path).is_ok();
        if ok {
            s.dirty = false;
        } else {
            eprintln!("could not save profile to {}", path.display());
        }
    })
}

pub struct ProfilePlugin;

impl Plugin for ProfilePlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(Update, autosave).add_systems(Last, save_on_exit);
    }
}

fn autosave(time: Res<Time<Real>>, mut last: Local<f32>) {
    if time.elapsed_secs() - *last > 3.0 {
        *last = time.elapsed_secs();
        save();
    }
}

fn save_on_exit(mut exit: MessageReader<AppExit>) {
    if exit.read().next().is_some() {
        save();
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn observes_and_averages() {
        super::observe("Test game", "x", 40.0);
        super::observe("Test game", "x", 60.0);
        super::observe("Test game", "x", f32::NAN);
        let a = super::agg("Test game", "x");
        assert_eq!(a.n, 2);
        assert_eq!(a.mean(), Some(50.0));
    }
}
