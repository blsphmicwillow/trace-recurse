# Roadmap: TRACE RECURSE

## Done

- **Chess**: full rules (perft-verified), alpha-beta search with quiescence, SAN, move
  analysis, a rough Elo estimate, sliding pieces, board coordinates.
- **Connect Four**: solver-strength search, analysis, falling-disc animation.
- **Air hockey**: 240 Hz fixed-step physics with swept collisions, render interpolation,
  an AI limited by reaction time, speed and aim noise, goal analysis, slow-motion replays,
  a 3-2-1 cooldown before every faceoff.
- **Billiards (8-ball)**:
  - Physics: fixed-step balls with rolling friction, cushions, pockets, follow/draw.
  - Rules: groups, fouls, ball in hand, the black.
  - AI: a planner that plays every candidate shot out under its own aim noise.
  - Analysis: shots judged against the best alternative, using the same random draws for both.
  - Screen: mouse aim, hold-to-power, trajectory preview, animated cue, sounds.
- **Shared turn-game screen**: live AI thinking, classification, history review, taunts,
  player behaviour stats.
- **Async AI**: worker threads, a bounded channel, throttled progress, legality checks on
  results, draining the channel when the screen is closed.
- **Animation framework**: easing, tweens, sequences, springs, motion settings.
- **Developer overlay (F3)**: FPS, frame time, 1% low, frame graph, physics time, AI search
  stats, background tasks, entity count, audio status.
- **Display settings**: VSync, FPS cap, fullscreen, reduced motion, animation speed.
- **Audio**:
  - Procedural engine: sine, triangle, square, saw and noise oscillators; ADSR envelopes;
    FM; biquad filters; modal synthesis for physical sounds.
  - Playback: 32-voice polyphony, stereo pan, pitch and gain per play, peak limiter.
  - Control: category volumes, rate limiting, random pitch variation.
  - 46 cached sounds covering interface, chess, billiards, Connect Four, air hockey, AI
    identity and move ratings.

## Not done yet

- **Billiards**: no side spin (english); cushions are straight lines without modelled pocket
  jaws; the shot-value scale is a heuristic, not a win probability.
- **AI "pattern discovered" / "experiment completed" sounds**: defined but never
  triggered. No adaptive-pattern or experiment layer exists yet, and playing them would
  fake events.
- **Animation polish**: dragging pieces in chess, an animated winning line in Connect Four,
  spring-animated numbers.
- **Volume UI**: volumes are environment variables only, because no volume controls
  existed and the request said not to add new interface components.

## Known limitations

- The Elo estimate is an uncalibrated formula.
- One audio buffer underrun is usually logged when the stream starts (PipeWire).
- Without the `pipewire-alsa` package, ALSA "default" is the raw sound card. The engine
  therefore picks the `pipewire`/`pulse` ALSA devices first (override: `ARENA_AUDIO_DEVICE`).
- The FPS cap uses `thread::sleep`, so pacing is approximate (about 1 ms).
- CPU/GPU frame split is not measured.

## How to continue

1. Billiards: add side spin and pocket jaws in `crates/billiards/src/lib.rs`.
2. Hook `AiPattern` / `AiExperiment` into the adaptive layer once it exists.
