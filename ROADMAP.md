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
- **Reversi, Gomoku, Checkers**: shared turn-game screen with alpha-beta search
  (`baseline_ai::Searcher`), per-game evaluation and move analysis.
- **Go**: 9x9 to 19x19, simple ko, Monte Carlo tree search with sampled win-rate
  intervals, territory estimate from ownership playouts.
- **Simultaneous-choice engine (`duel`)**: Rock Paper Scissors, plus Cipher and
  Equilibrium (original games from an earlier request). The AI commits a mixed strategy
  and a hashed choice before you pick; an expert ensemble predicts you online.
- **Blackjack**: exact EV by dynamic programming over the unseen cards, Monte Carlo
  check, dealer and AI-competitor modes, count-based bet sizing on Hard and Expert.
- **Battleship**: ships drawn as silhouettes per type; Bayesian targeting by rejection
  sampling of whole fleets consistent with the public record (exact posterior under the
  prior), uniform prior (objective) next to a prior learned from your revealed fleets
  (personalised, Hard and Expert), adaptive AI fleet placement away from your opening
  shots, shot ratings from the shooter's own information, coach heatmap toggle.
- **Home screen categories**: Strategy, Cards and Dice, Sports and Physics, Puzzles and
  Arcade (empty sections hidden).
- **Persistent cross-game profile** (`profile.json`), shown on the home screen.

## Plan for the expanded library

Ordered by how much existing code each game reuses, how small it is, and how much it adds
to the adaptive-AI research (opponent modelling, hidden information, calibrated
uncertainty). Each game is finished, tested and self-tested before the next one starts.

### Strategy
1. ~~Battleship~~ (done)
2. Nim (Nim-sum, explained optimal play)
3. Dots and Boxes (alpha-beta, chain analysis)
4. Oware (alpha-beta, seed counts)
5. Nine Men's Morris (alpha-beta with transposition table)
6. Pente (reuses Gomoku threat search)
7. Hex (reuses Go MCTS, union-find connection test)
8. Quoridor (shortest paths plus alpha-beta)
9. Abalone
10. Hnefatafl (asymmetric roles, both evaluated separately)
11. Backgammon (expectiminimax, doubling cube)
12. Xiangqi
13. Shogi

### Cards and Dice
1. Liar's Dice (reuses the hidden-commitment engine, Bayesian bid model)
2. Yahtzee (dynamic programming)
3. Texas Hold'em, heads-up (Monte Carlo equity, Bayesian range model)
4. Crazy Eights
5. Gin Rummy
6. Cribbage
7. Hearts
8. Spades
9. Durak
10. Dominoes
11. Mahjong (one documented ruleset)

### Sports and Physics
1. Penalty Shootout (reuses the simultaneous-choice engine)
2. Darts (501 double-out, aim dispersion, checkouts)
3. Archery
4. Curling
5. Shuffleboard
6. Bocce
7. Carrom (reuses billiards physics)
8. Crokinole
9. Bowling
10. Mini Golf
11. Table Tennis and Tennis (reuse the air hockey real-time loop)

### Puzzles and Arcade
1. Mastermind (entropy solver)
2. Minesweeper (constraint solver)
3. Sliding tile puzzle (A*)
4. Number-merging puzzle (expectimax)
5. Sudoku (unique-solution generator)
6. Klondike Solitaire
7. Snake
8. Falling-block puzzle
9. Memory matching
10. Brick breaker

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

- **Dock**: one icon per game fits about 20 games at 1600 px; it needs grouping by
  category before the library grows much further.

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
