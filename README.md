# TRACE RECURSE

*Science of competition.*

A Rust/Bevy desktop app with Chess, Connect Four, Air Hockey and 8-ball Billiards against an analysable AI,
with live search output, move classification and a procedural sound design.

## Run

```
cargo run -p app --release
```

F3 toggles the performance overlay. The home screen has display and motion settings.
At startup the app prints `audio: playing on <device>` and plays a short chime.

## Configuration (environment variables)

| Variable | Effect |
|---|---|
| `ARENA_VOLUME` | Master volume, 0-100 (default 80) |
| `ARENA_VOLUME_UI`, `ARENA_VOLUME_GAME`, `ARENA_VOLUME_AI` | Category volumes, 0-100 (default 100) |
| `ARENA_RATING_SOUNDS=0` | Silence the move-rating sounds |
| `ARENA_MUTE=1` | No sound at all |
| `ARENA_AUDIO_DEVICE` | Force an output device by cpal id (default: `alsa:pipewire`, then `alsa:pulse`, then ALSA default) |
| `ARENA_SIZE=WxH` | Window size |
| `ARENA_SELFTEST=<dir>` + `ARENA_SELFTEST_GAME=chess\|connect-four\|air-hockey\|billiards\|menu` | Scripted test run: a bot plays your side and screenshots are saved; silent unless `ARENA_SELFTEST_AUDIO=1`. Normal launches never do this. |

## Crates

- `game_core`: shared types, classification, taunts
- `baseline_ai`: generic negamax / alpha-beta / iterative deepening
- `chess`, `connect_four`, `air_hockey`, `billiards`: rules, physics, AI, analysis
- `audio`: synthesizer, sound bank, mixer, device output (cpal)
- `app`: the Bevy UI

## Tests and tools

```
cargo test --workspace --release
cargo run -p audio --release --example render -- out/   # every sound as a WAV
cargo run -p audio --release --example probe            # open the device silently
cargo run -p chess --release --example bench            # search speed
cargo run -p billiards --release --example bench        # planner speed + AI-vs-AI game
```

## Download and updates

Get the Linux AppImage or the Windows installer from
[Releases](https://github.com/blsphmicwillow/trace-recurse/releases/latest).
At startup the packaged game checks the latest release. When a newer one exists, a button
appears at the top right. Clicking it downloads the update, checks it against the
release's `SHA256SUMS`, installs it and restarts. Set `ARENA_NO_UPDATE=1` to turn this off.
Releases are built by `.github/workflows/release.yml` when a `v*` tag is pushed.
