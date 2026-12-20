//! The sound identity: every sound in the app, defined as synthesis recipes.
//! Interface/AI sounds are small analogue-style tones; physical sounds (wood, plastic,
//! resin, metal) use modal synthesis: a filtered noise strike exciting a few decaying
//! inharmonic partials. All recipes are original.

use crate::synth::{Adsr, Filter, FilterKind, FilterKind::*, Osc::*, Tone, modal, render};
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Category {
    Ui = 0,
    Game = 1,
    Ai = 2,
}

macro_rules! sounds {
    ($($name:ident),* $(,)?) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        pub enum Sound { $($name),* }
        impl Sound {
            pub const ALL: &'static [Sound] = &[$(Sound::$name),*];
        }
    };
}

sounds!(
    // Interface
    UiHover,
    UiClick,
    ToggleOn,
    ToggleOff,
    Navigate,
    Notify,
    Error,
    MatchStart,
    Victory,
    Defeat,
    // Chess
    PieceSelect,
    PiecePlace,
    PieceCapture,
    Castle,
    Promotion,
    Check,
    Checkmate,
    // Billiards
    CueStrike,
    BallClick,
    Cushion,
    Rolling,
    Pocket,
    Foul,
    // Connect Four
    ColumnSelect,
    DiscFall,
    DiscLand,
    ConnectWin,
    // Air hockey
    PaddleHit,
    WallHit,
    Whoosh,
    Goal,
    CountdownBeep,
    CountdownGo,
    // Cards and chips
    CardDeal,
    CardFlip,
    ChipStack,
    // Battleship
    Splash,
    Explosion,
    ShipSunk,
    // AI identity
    AiSearchStart,
    AiSearchDone,
    AiBestCandidate,
    AiPattern,
    AiExperiment,
    // Move classifications
    ClassBrilliant,
    ClassGreat,
    ClassBest,
    ClassExcellent,
    ClassGood,
    ClassInaccuracy,
    ClassMistake,
    ClassBlunder,
);

impl Sound {
    pub fn category(self) -> Category {
        use Sound::*;
        match self {
            UiHover | UiClick | ToggleOn | ToggleOff | Navigate | Notify | Error | MatchStart | Victory | Defeat => Category::Ui,
            AiSearchStart | AiSearchDone | AiBestCandidate | AiPattern | AiExperiment | ClassBrilliant | ClassGreat | ClassBest | ClassExcellent
            | ClassGood | ClassInaccuracy | ClassMistake | ClassBlunder => Category::Ai,
            _ => Category::Game,
        }
    }

    /// Minimum seconds between two plays of this sound; extra requests are dropped.
    pub fn min_interval(self) -> f32 {
        use Sound::*;
        match self {
            CountdownBeep => 0.0,
            BallClick => 0.012,
            UiHover | ColumnSelect => 0.035,
            PaddleHit | WallHit => 0.04,
            Rolling => 0.08,
            Error => 0.25,
            AiSearchStart | AiSearchDone => 0.4,
            Whoosh => 0.6,
            AiBestCandidate => 0.9,
            MatchStart => 1.0,
            Notify => 1.5,
            Victory | Defeat => 2.0,
            AiPattern | AiExperiment => 3.0,
            _ => 0.025,
        }
    }

    /// Random pitch variation (fraction) so repeated physical sounds don't sound looped.
    pub fn pitch_spread(self) -> f32 {
        use Sound::*;
        match self {
            PiecePlace | PieceCapture | BallClick | Cushion | DiscLand | PaddleHit | WallHit | DiscFall | Pocket | CueStrike => 0.035,
            UiHover | PieceSelect | ColumnSelect | Rolling => 0.02,
            UiClick => 0.012,
            _ => 0.0,
        }
    }
}

const fn f(kind: FilterKind, cutoff: f32, q: f32) -> Filter {
    Filter { kind, cutoff, q }
}

fn tone(osc: crate::synth::Osc, hz: f32, attack: f32, hold: f32, release: f32, gain: f32) -> Tone {
    Tone::new(osc, hz, Adsr::tone(attack, 0.8, release), gain).hold(hold)
}

fn ping(hz: f32, decay: f32, gain: f32) -> Tone {
    Tone::new(Sine, hz, Adsr::pluck(decay), gain)
}

fn tick(cutoff: f32, len: f32, gain: f32) -> Tone {
    Tone::new(Noise, 1.0, Adsr::pluck(len), gain).filter(BandPass, cutoff, 1.8)
}

fn shifted(v: Vec<Tone>, by: f32, gain: f32) -> Vec<Tone> {
    v.into_iter()
        .map(|mut t| {
            t.delay += by;
            t.gain *= gain;
            t
        })
        .collect()
}

/// A short note sequence, each note a soft square/triangle blend through a low-pass.
fn notes(freqs: &[f32], step: f32, len: f32, gain: f32) -> Vec<Tone> {
    freqs
        .iter()
        .enumerate()
        .flat_map(|(i, &hz)| {
            let at = i as f32 * step;
            [tone(Triangle, hz, 0.004, len, 0.06, gain).at(at), tone(Square, hz, 0.004, len, 0.05, gain * 0.18).filter(LowPass, hz * 3.0, 0.7).at(at)]
        })
        .collect()
}

fn wood(scale: f32, weight: f32) -> Vec<Tone> {
    let m = [(780.0 * scale, 0.045 * weight, 0.9), (1930.0 * scale, 0.025, 0.45), (3120.0 * scale, 0.014, 0.25), (190.0 * scale, 0.03 * weight, 0.35 * weight)];
    modal(&m, f(BandPass, 2600.0 * scale, 1.1), 0.7, 0.007)
}

fn plastic(scale: f32) -> Vec<Tone> {
    modal(&[(1380.0 * scale, 0.035, 0.8), (3270.0 * scale, 0.018, 0.4), (5100.0 * scale, 0.01, 0.2)], f(BandPass, 4200.0 * scale, 1.4), 0.6, 0.005)
}

fn resin(scale: f32) -> Vec<Tone> {
    // Phenolic balls: very hard, short and bright.
    modal(&[(2950.0 * scale, 0.018, 0.9), (5650.0 * scale, 0.01, 0.4), (8300.0 * scale, 0.006, 0.2)], f(HighPass, 3500.0, 0.8), 0.5, 0.003)
}

pub fn recipe(s: Sound) -> Vec<Tone> {
    use Sound::*;
    match s {
        UiHover => vec![tick(6500.0, 0.004, 0.12), ping(3400.0, 0.008, 0.05)],
        UiClick => vec![tick(3200.0, 0.008, 0.55), ping(1750.0, 0.018, 0.35).glide(1200.0), ping(170.0, 0.03, 0.4)],
        ToggleOn => notes(&[880.0, 1318.5], 0.07, 0.04, 0.32),
        ToggleOff => notes(&[1318.5, 880.0], 0.07, 0.04, 0.28),
        Navigate => vec![Tone::new(Saw, 180.0, Adsr::tone(0.01, 0.7, 0.06), 0.35).glide(1400.0).hold(0.09).filter(BandPass, 1200.0, 2.5)],
        Notify => vec![ping(1900.0, 0.07, 0.3).glide(2700.0).fm(2.0, 0.6), ping(2850.0, 0.09, 0.15).at(0.06)],
        Error => vec![tone(Sine, 110.0, 0.01, 0.08, 0.08, 0.6), tone(Square, 55.0, 0.01, 0.08, 0.08, 0.25).filter(LowPass, 260.0, 0.8)],
        MatchStart => notes(&[523.25, 659.25, 783.99], 0.09, 0.05, 0.3),
        Victory => {
            let mut v = notes(&[523.25, 659.25, 783.99, 1046.5], 0.08, 0.05, 0.3);
            v.extend(notes(&[1318.5], 0.0, 0.25, 0.25).into_iter().map(|t| t.at(0.34)));
            v
        }
        Defeat => vec![tone(Triangle, 392.0, 0.01, 0.3, 0.25, 0.35).glide(262.0).filter(LowPass, 1500.0, 0.7)],

        PieceSelect => vec![tick(4200.0, 0.006, 0.35), ping(2300.0, 0.012, 0.15)],
        PiecePlace => wood(1.0, 1.0),
        PieceCapture => {
            let mut v = wood(0.72, 1.7);
            v.extend(shifted(wood(1.15, 0.8), 0.018, 0.5));
            v
        }
        Castle => {
            let mut v = wood(1.0, 1.0);
            v.extend(shifted(wood(0.93, 1.0), 0.11, 0.85));
            v
        }
        Promotion => vec![ping(660.0, 0.2, 0.3).glide(1320.0).fm(1.5, 0.4), tone(Triangle, 1320.0, 0.005, 0.06, 0.12, 0.18).at(0.12)],
        Check => vec![
            tone(Square, 988.0, 0.002, 0.035, 0.03, 0.22).filter(LowPass, 2600.0, 1.2),
            tone(Square, 988.0, 0.002, 0.035, 0.03, 0.22).filter(LowPass, 2600.0, 1.2).at(0.09),
        ],
        Checkmate => {
            vec![tone(Sine, 98.0, 0.005, 0.25, 1.0, 0.55), tone(Sine, 196.0, 0.005, 0.2, 0.8, 0.25).fm(1.0, 0.8), tone(Triangle, 293.7, 0.005, 0.15, 0.6, 0.12)]
        }

        CueStrike => {
            let mut v = modal(&[(1150.0, 0.03, 0.7), (2400.0, 0.016, 0.35), (420.0, 0.04, 0.4)], f(BandPass, 1800.0, 0.9), 1.0, 0.012);
            v.push(ping(95.0, 0.05, 0.4));
            v
        }
        BallClick => resin(1.0),
        Cushion => vec![ping(130.0, 0.07, 0.7).glide(90.0), Tone::new(Noise, 1.0, Adsr::pluck(0.03), 0.5).filter(LowPass, 500.0, 0.7)],
        Rolling => vec![Tone::new(Noise, 1.0, Adsr::tone(0.03, 0.7, 0.06), 0.12).hold(0.05).filter(LowPass, 380.0, 0.9)],
        Pocket => {
            let mut v = vec![ping(310.0, 0.2, 0.45), Tone::new(Noise, 1.0, Adsr::pluck(0.15), 0.25).filter(BandPass, 650.0, 3.0)];
            for (i, (t, g)) in [(0.0, 1.0), (0.04, 0.7), (0.07, 0.5), (0.11, 0.35), (0.16, 0.2)].into_iter().enumerate() {
                v.extend(shifted(resin(0.55 + 0.06 * i as f32), t, g * 0.6));
            }
            v
        }
        Foul => vec![
            tone(Square, 660.0, 0.004, 0.08, 0.05, 0.18).filter(LowPass, 1500.0, 0.8),
            tone(Square, 494.0, 0.004, 0.12, 0.08, 0.18).filter(LowPass, 1200.0, 0.8).at(0.13),
        ],

        ColumnSelect => vec![tick(3600.0, 0.005, 0.3), ping(1900.0, 0.01, 0.12)],
        DiscFall => [0.0, 0.028, 0.061, 0.087, 0.12].iter().enumerate().flat_map(|(i, &t)| shifted(plastic(1.4 + 0.1 * (i % 3) as f32), t, 0.18)).collect(),
        DiscLand => {
            let mut v = plastic(1.0);
            v.push(ping(240.0, 0.04, 0.35));
            v
        }
        ConnectWin => notes(&[523.25, 659.25, 783.99, 1046.5], 0.12, 0.07, 0.3),

        PaddleHit => modal(&[(2140.0, 0.05, 0.8), (3510.0, 0.035, 0.5), (5260.0, 0.022, 0.3), (7900.0, 0.012, 0.15)], f(HighPass, 2500.0, 0.8), 0.5, 0.004),
        WallHit => modal(&[(260.0, 0.06, 0.8), (610.0, 0.03, 0.45), (1350.0, 0.015, 0.2)], f(BandPass, 900.0, 1.2), 0.6, 0.008),
        // A card sliding off the shoe: a bright noise swish ending in a soft paper slap.
        CardDeal => vec![
            Tone::new(Noise, 1.0, Adsr::tone(0.012, 0.6, 0.05), 0.3).hold(0.03).filter(BandPass, 5200.0, 1.2),
            tick(1800.0, 0.02, 0.45).at(0.05),
            ping(240.0, 0.025, 0.25).at(0.05),
        ],
        CardFlip => vec![tick(4200.0, 0.012, 0.5), tick(2400.0, 0.018, 0.4).at(0.03)],
        // Clay chips settling: a few close plastic clicks.
        ChipStack => {
            [0.0, 0.035, 0.06, 0.09].iter().enumerate().flat_map(|(i, &at)| shifted(plastic(0.82 + 0.05 * i as f32), at, 0.8 - 0.12 * i as f32)).collect()
        }
        // Water: a soft filtered noise plume with a low plop.
        Splash => vec![Tone::new(Noise, 1.0, Adsr::tone(0.01, 0.5, 0.35), 0.4).hold(0.05).filter(BandPass, 1400.0, 0.9), ping(180.0, 0.08, 0.35).glide(90.0)],
        // A muffled detonation: low noise burst over a falling sine thump.
        Explosion => vec![
            Tone::new(Noise, 1.0, Adsr::tone(0.004, 0.6, 0.5), 0.6).hold(0.04).filter(LowPass, 700.0, 0.8),
            ping(110.0, 0.25, 0.7).glide(45.0),
            tick(2600.0, 0.02, 0.3),
        ],
        // Sinking: a long low rumble with a descending groan.
        ShipSunk => vec![
            Tone::new(Noise, 1.0, Adsr::tone(0.02, 0.7, 1.0), 0.5).hold(0.5).filter(LowPass, 400.0, 0.7),
            tone(Triangle, 140.0, 0.05, 0.7, 0.5, 0.35).glide(60.0),
            ping(90.0, 0.3, 0.5).glide(40.0),
        ],
        Whoosh => vec![Tone::new(Noise, 1.0, Adsr::tone(0.06, 0.8, 0.12), 0.35).hold(0.08).filter(BandPass, 900.0, 1.6)],
        Goal => vec![
            ping(85.0, 0.35, 0.8).glide(45.0),
            tone(Square, 170.0, 0.002, 0.06, 0.1, 0.25).filter(LowPass, 700.0, 1.0),
            Tone::new(Noise, 1.0, Adsr::pluck(0.12), 0.4).filter(LowPass, 1200.0, 0.7),
            tone(Triangle, 880.0, 0.005, 0.1, 0.2, 0.15).at(0.08),
        ],
        CountdownBeep => vec![tone(Sine, 880.0, 0.003, 0.06, 0.04, 0.35)],
        CountdownGo => vec![tone(Sine, 1760.0, 0.003, 0.14, 0.08, 0.35), tone(Triangle, 1760.0, 0.003, 0.14, 0.08, 0.12)],

        AiSearchStart => vec![ping(440.0, 0.05, 0.28).glide(880.0).fm(0.5, 0.5)],
        AiSearchDone => vec![ping(1320.0, 0.12, 0.22), ping(1980.0, 0.1, 0.12).at(0.04)],
        AiBestCandidate => vec![ping(2637.0, 0.15, 0.1), ping(3951.0, 0.1, 0.04)],
        AiPattern => vec![
            tone(Square, 740.0, 0.004, 0.05, 0.04, 0.12).filter(LowPass, 2200.0, 1.5),
            tone(Square, 1108.7, 0.004, 0.07, 0.06, 0.12).filter(LowPass, 3000.0, 1.5).at(0.09),
        ],
        AiExperiment => notes(&[1046.5, 1318.5, 1046.5, 1568.0], 0.055, 0.025, 0.18),

        ClassBrilliant => [1568.0, 1975.5, 2637.0]
            .iter()
            .enumerate()
            .flat_map(|(i, &hz)| [ping(hz, 0.25, 0.16).at(i as f32 * 0.06), ping(hz * 2.01, 0.15, 0.05).at(i as f32 * 0.06)])
            .collect(),
        ClassGreat => vec![ping(1318.5, 0.14, 0.2), ping(1760.0, 0.18, 0.2).at(0.08)],
        ClassBest => vec![ping(1760.0, 0.2, 0.2), ping(2640.0, 0.14, 0.07)],
        ClassExcellent => vec![ping(1480.0, 0.12, 0.2)],
        ClassGood => vec![tick(2500.0, 0.006, 0.3), ping(1200.0, 0.02, 0.12)],
        ClassInaccuracy => vec![ping(900.0, 0.05, 0.18).glide(700.0)],
        ClassMistake => vec![tone(Sine, 220.0, 0.01, 0.08, 0.1, 0.35).glide(180.0)],
        ClassBlunder => vec![tone(Sine, 110.0, 0.005, 0.1, 0.15, 0.5).glide(70.0), tone(Square, 55.0, 0.005, 0.08, 0.1, 0.12).filter(LowPass, 200.0, 0.8)],
    }
}

/// Final loudness trim after normalisation, so dense physical sounds sit level with the
/// lighter interface tones and "bad news" sounds stay informative rather than harsh.
fn level(s: Sound) -> f32 {
    use Sound::*;
    match s {
        PaddleHit | WallHit | BallClick => 0.5,
        CardDeal | CardFlip | ChipStack => 0.6,
        Explosion | ShipSunk => 0.7,
        DiscLand | Error => 0.55,
        PiecePlace | Castle | Pocket | ClassBlunder => 0.6,
        CueStrike | ClassMistake => 0.7,
        PieceCapture => 0.75,
        Goal | Check | Checkmate | Cushion => 0.8,
        _ => 1.0,
    }
}

/// Render every sound once (indexed by `Sound as usize`).
pub fn render_all() -> Vec<Arc<[f32]>> {
    Sound::ALL
        .iter()
        .map(|&s| {
            let g = level(s);
            Arc::from(render(&recipe(s), 0.9).into_iter().map(|x| x * g).collect::<Vec<f32>>())
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synth::SAMPLE_RATE;

    #[test]
    fn every_sound_renders_short_clean_and_audible() {
        let all = render_all();
        assert_eq!(all.len(), Sound::ALL.len());
        for (s, buf) in Sound::ALL.iter().zip(&all) {
            let secs = buf.len() as f32 / SAMPLE_RATE as f32;
            let peak = buf.iter().fold(0.0f32, |m, x| m.max(x.abs()));
            assert!(secs > 0.004 && secs < 1.6, "{s:?} is {secs}s");
            assert!(peak <= 0.9 + 1e-4, "{s:?} peak {peak}");
            assert!(peak > 0.01, "{s:?} silent");
            assert!(buf.iter().all(|x| x.is_finite()), "{s:?} has NaN");
            assert!(buf.last().unwrap().abs() < 1e-3, "{s:?} ends with a click");
        }
    }

    #[test]
    fn index_matches_enum_order() {
        for (i, &s) in Sound::ALL.iter().enumerate() {
            assert_eq!(s as usize, i);
        }
    }
}
