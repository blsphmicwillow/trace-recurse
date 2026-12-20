//! Auto-updater: checks GitHub Releases at startup and, on click, installs the newer
//! AppImage (Linux) or runs the newer installer (Windows). Every download is checked
//! against the release's SHA256SUMS before it replaces anything.

use crate::theme::*;
use bevy::prelude::*;
use bevy::ui_widgets::{Activate, Button};
use sha2::{Digest, Sha256};
use std::sync::{Arc, Mutex};

const REPO: &str = "blsphmicwillow/trace-recurse";
const VERSION: &str = env!("CARGO_PKG_VERSION");

#[derive(Clone)]
struct Release {
    tag: String,
    asset: String,
    url: String,
    sums_url: String,
}

#[derive(Default, Clone)]
enum State {
    #[default]
    Idle,
    Available(Release),
    Working(String),
}

#[derive(Resource, Clone, Default)]
struct Updater(Arc<Mutex<State>>);

#[derive(Component)]
struct UpdateBanner;

pub struct UpdatePlugin;

impl Plugin for UpdatePlugin {
    fn build(&self, app: &mut App) {
        let u = Updater::default();
        let packaged = cfg!(windows) || std::env::var_os("APPIMAGE").is_some();
        let off = std::env::var_os("ARENA_NO_UPDATE").is_some() || std::env::var_os("ARENA_SELFTEST").is_some();
        if packaged && !off {
            let s = u.0.clone();
            std::thread::spawn(move || match check() {
                Ok(Some(r)) => *s.lock().unwrap() = State::Available(r),
                Ok(None) => {}
                Err(e) => eprintln!("update check failed: {e}"),
            });
        }
        app.insert_resource(u).add_systems(Update, banner);
    }
}

fn newer(tag: &str, cur: &str) -> bool {
    let v = |s: &str| s.trim_start_matches('v').split('.').map(|p| p.parse::<u32>().unwrap_or(0)).collect::<Vec<_>>();
    v(tag) > v(cur)
}

fn asset_suffix() -> &'static str {
    if cfg!(windows) { "-setup.exe" } else { ".AppImage" }
}

fn check() -> Result<Option<Release>, String> {
    let body = ureq::get(&format!("https://api.github.com/repos/{REPO}/releases/latest"))
        .header("User-Agent", "trace-recurse-updater")
        .call()
        .map_err(|e| e.to_string())?
        .body_mut()
        .read_to_string()
        .map_err(|e| e.to_string())?;
    let j: serde_json::Value = serde_json::from_str(&body).map_err(|e| e.to_string())?;
    let tag = j["tag_name"].as_str().unwrap_or_default().to_string();
    if !newer(&tag, VERSION) {
        return Ok(None);
    }
    let assets = j["assets"].as_array().cloned().unwrap_or_default();
    let find = |pred: &dyn Fn(&str) -> bool| {
        assets
            .iter()
            .find(|a| pred(a["name"].as_str().unwrap_or("")))
            .map(|a| (a["name"].as_str().unwrap_or("").to_string(), a["browser_download_url"].as_str().unwrap_or("").to_string()))
    };
    let (Some((asset, url)), Some((_, sums_url))) = (find(&|n| n.ends_with(asset_suffix())), find(&|n| n == "SHA256SUMS")) else {
        return Ok(None);
    };
    Ok(Some(Release { tag, asset, url, sums_url }))
}

fn download(url: &str) -> Result<Vec<u8>, String> {
    ureq::get(url)
        .header("User-Agent", "trace-recurse-updater")
        .call()
        .map_err(|e| e.to_string())?
        .body_mut()
        .with_config()
        .limit(512 << 20)
        .read_to_vec()
        .map_err(|e| e.to_string())
}

/// Hash listed for `name` in a `sha256sum`-format file.
fn expected_hash(sums: &str, name: &str) -> Option<String> {
    sums.lines().find_map(|l| {
        let (h, n) = l.split_once(char::is_whitespace)?;
        (n.trim().trim_start_matches('*') == name).then(|| h.to_lowercase())
    })
}

fn install(r: &Release) -> Result<(), String> {
    let sums = String::from_utf8(download(&r.sums_url)?).map_err(|e| e.to_string())?;
    let want = expected_hash(&sums, &r.asset).ok_or("asset missing from SHA256SUMS")?;
    let bytes = download(&r.url)?;
    let got: String = Sha256::digest(&bytes).iter().map(|b| format!("{b:02x}")).collect();
    if got != want {
        return Err("checksum mismatch, update rejected".into());
    }
    #[cfg(windows)]
    {
        let path = std::env::temp_dir().join(&r.asset);
        std::fs::write(&path, &bytes).map_err(|e| e.to_string())?;
        std::process::Command::new(path).args(["/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART"]).spawn().map_err(|e| e.to_string())?;
    }
    #[cfg(not(windows))]
    {
        use std::os::unix::fs::PermissionsExt;
        let target = std::path::PathBuf::from(std::env::var_os("APPIMAGE").ok_or("not running as an AppImage")?);
        let tmp = target.with_extension("new");
        std::fs::write(&tmp, &bytes).map_err(|e| e.to_string())?;
        std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o755)).map_err(|e| e.to_string())?;
        std::fs::rename(&tmp, &target).map_err(|e| e.to_string())?;
        std::process::Command::new(&target).spawn().map_err(|e| e.to_string())?;
    }
    std::process::exit(0);
}

/// Top-right pill on every screen while an update is available or installing.
fn banner(mut commands: Commands, u: Res<Updater>, mut shown: Local<Option<Entity>>, mut texts: Query<&mut Text>, kids: Query<&Children>) {
    let state = u.0.lock().unwrap().clone();
    let label = match &state {
        State::Idle => return,
        State::Available(r) => format!("Update to {} available. Install", r.tag),
        State::Working(s) => s.clone(),
    };
    let e = *shown.get_or_insert_with(|| {
        let s = u.0.clone();
        commands
            .spawn((
                Button,
                UpdateBanner,
                Node {
                    position_type: PositionType::Absolute,
                    top: px(14),
                    right: px(14),
                    padding: UiRect::axes(px(16), px(10)),
                    border_radius: BorderRadius::MAX,
                    ..default()
                },
                BackgroundColor(TEXT),
                GlobalZIndex(50),
                children![mono("", 11.0, CARD)],
            ))
            .observe(move |_: On<Activate>| {
                let State::Available(r) = s.lock().unwrap().clone() else { return };
                *s.lock().unwrap() = State::Working(format!("Downloading {}...", r.tag));
                let s2 = s.clone();
                std::thread::spawn(move || {
                    if let Err(e) = install(&r) {
                        *s2.lock().unwrap() = State::Working(format!("Update failed: {e}"));
                    }
                });
            })
            .id()
    });
    if let Some(mut t) = kids.get(e).ok().and_then(|c| c.first()).and_then(|&t| texts.get_mut(t).ok())
        && t.0 != label.to_uppercase()
    {
        t.0 = label.to_uppercase();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn versions_and_sums() {
        assert!(newer("v0.2.0", "0.1.9"));
        assert!(newer("v1.0.0", "0.9.9"));
        assert!(!newer("v0.1.0", "0.1.0"));
        assert!(!newer("garbage", "0.1.0"));
        let sums = "abc123  TraceRecurse-x86_64.AppImage\nDEF456 *TraceRecurse-setup.exe\n";
        assert_eq!(expected_hash(sums, "TraceRecurse-setup.exe").as_deref(), Some("def456"));
        assert_eq!(expected_hash(sums, "other"), None);
    }
}
