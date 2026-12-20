//! Offline procedural synthesis: oscillators (sine, triangle, square, saw, noise), ADSR
//! envelopes, pitch glides, FM, biquad filters and modal (resonator) voices for physical
//! sounds. Sounds are rendered once to mono buffers and cached.

use std::f32::consts::TAU;

pub const SAMPLE_RATE: u32 = 48_000;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Osc {
    Sine,
    Triangle,
    Square,
    Saw,
    Noise,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Adsr {
    pub attack: f32,
    pub decay: f32,
    pub sustain: f32,
    pub release: f32,
}

impl Adsr {
    /// Percussive: instant attack, exponential-ish decay to silence.
    pub const fn pluck(decay: f32) -> Self {
        Adsr { attack: 0.001, decay, sustain: 0.0, release: 0.0 }
    }
    pub const fn tone(attack: f32, hold_level: f32, release: f32) -> Self {
        Adsr { attack, decay: 0.03, sustain: hold_level, release }
    }
    /// Envelope level at time `t` for a note held for `hold` seconds.
    pub fn level(&self, t: f32, hold: f32) -> f32 {
        if t < 0.0 {
            return 0.0;
        }
        let at = |t: f32| {
            if t < self.attack {
                t / self.attack.max(1e-5)
            } else if t < self.attack + self.decay {
                let x = (t - self.attack) / self.decay.max(1e-5);
                // Curved decay sounds more natural than linear.
                self.sustain + (1.0 - self.sustain) * (1.0 - x).powi(3)
            } else {
                self.sustain
            }
        };
        // Percussive envelopes (no sustain) ignore hold/release.
        if t <= hold || self.sustain == 0.0 {
            at(t)
        } else {
            let r = (t - hold) / self.release.max(1e-5);
            if r >= 1.0 { 0.0 } else { at(hold) * (1.0 - r).powi(2) }
        }
    }
    pub fn length(&self, hold: f32) -> f32 {
        if self.sustain > 0.0 { hold + self.release } else { self.attack + self.decay }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FilterKind {
    LowPass,
    HighPass,
    BandPass,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Filter {
    pub kind: FilterKind,
    pub cutoff: f32,
    pub q: f32,
}

/// RBJ-cookbook biquad.
#[derive(Clone, Copy, Debug, Default)]
pub struct Biquad {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    z1: f32,
    z2: f32,
}

impl Biquad {
    pub fn new(f: Filter, sr: f32) -> Self {
        let w = TAU * f.cutoff.clamp(10.0, sr * 0.45) / sr;
        let (s, c) = w.sin_cos();
        let alpha = s / (2.0 * f.q.max(0.1));
        let (b0, b1, b2) = match f.kind {
            FilterKind::LowPass => ((1.0 - c) / 2.0, 1.0 - c, (1.0 - c) / 2.0),
            FilterKind::HighPass => ((1.0 + c) / 2.0, -(1.0 + c), (1.0 + c) / 2.0),
            FilterKind::BandPass => (alpha, 0.0, -alpha),
        };
        let a0 = 1.0 + alpha;
        Biquad { b0: b0 / a0, b1: b1 / a0, b2: b2 / a0, a1: -2.0 * c / a0, a2: (1.0 - alpha) / a0, z1: 0.0, z2: 0.0 }
    }
    pub fn process(&mut self, x: f32) -> f32 {
        // Transposed direct form II.
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }
}

/// One synthesized voice inside a sound.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tone {
    pub osc: Osc,
    pub freq: f32,
    /// Frequency at the end of the note (exponential glide); same as `freq` for none.
    pub freq_end: f32,
    /// Frequency modulation: (modulator ratio, modulation index).
    pub fm: Option<(f32, f32)>,
    pub env: Adsr,
    /// How long the note is held before release (tone envelopes).
    pub hold: f32,
    pub gain: f32,
    pub filter: Option<Filter>,
    /// Start offset within the sound, in seconds.
    pub delay: f32,
}

impl Tone {
    pub const fn new(osc: Osc, freq: f32, env: Adsr, gain: f32) -> Self {
        Tone { osc, freq, freq_end: freq, fm: None, env, hold: 0.0, gain, filter: None, delay: 0.0 }
    }
    pub const fn glide(mut self, to: f32) -> Self {
        self.freq_end = to;
        self
    }
    pub const fn fm(mut self, ratio: f32, index: f32) -> Self {
        self.fm = Some((ratio, index));
        self
    }
    pub const fn hold(mut self, h: f32) -> Self {
        self.hold = h;
        self
    }
    pub const fn filter(mut self, kind: FilterKind, cutoff: f32, q: f32) -> Self {
        self.filter = Some(Filter { kind, cutoff, q });
        self
    }
    pub const fn at(mut self, delay: f32) -> Self {
        self.delay = delay;
        self
    }
    fn end(&self) -> f32 {
        self.delay + self.env.length(self.hold)
    }
}

/// Deterministic noise so renders are reproducible (and testable).
struct Noise(u32);

impl Noise {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        (self.0 as f32 / u32::MAX as f32) * 2.0 - 1.0
    }
}

fn wave(osc: Osc, phase: f32, noise: &mut Noise) -> f32 {
    let p = phase.fract();
    match osc {
        Osc::Sine => (TAU * p).sin(),
        Osc::Triangle => 4.0 * (p - 0.5).abs() - 1.0,
        Osc::Square => {
            if p < 0.5 {
                1.0
            } else {
                -1.0
            }
        }
        Osc::Saw => 2.0 * p - 1.0,
        Osc::Noise => noise.next(),
    }
}

/// Render tones into one mono buffer, normalised to `peak` if louder.
pub fn render(tones: &[Tone], peak: f32) -> Vec<f32> {
    let sr = SAMPLE_RATE as f32;
    let len = tones.iter().map(Tone::end).fold(0.0, f32::max);
    let n = (len * sr) as usize + 1;
    let mut out = vec![0.0f32; n];
    for (k, t) in tones.iter().enumerate() {
        let mut noise = Noise(0x9E37_79B9 ^ (k as u32 + 1).wrapping_mul(0x85EB_CA6B));
        let mut filt = t.filter.map(|f| Biquad::new(f, sr));
        let start = (t.delay * sr) as usize;
        let dur = t.env.length(t.hold);
        let samples = (dur * sr) as usize;
        let (mut phase, mut mphase) = (0.0f32, 0.0f32);
        for i in 0..samples {
            let time = i as f32 / sr;
            let x = if dur > 0.0 { time / dur } else { 1.0 };
            let f = t.freq * (t.freq_end / t.freq).powf(x);
            let mut inst = f;
            if let Some((ratio, index)) = t.fm {
                mphase += f * ratio / sr;
                inst += index * f * ratio * (TAU * mphase).sin();
            }
            phase += inst / sr;
            let mut s = wave(t.osc, phase, &mut noise);
            if let Some(b) = &mut filt {
                s = b.process(s);
            }
            if let Some(o) = out.get_mut(start + i) {
                *o += s * t.gain * t.env.level(time, t.hold);
            }
        }
    }
    let max = out.iter().fold(0.0f32, |m, &s| m.max(s.abs()));
    if max > peak {
        let g = peak / max;
        out.iter_mut().for_each(|s| *s *= g);
    }
    // Short fade-out guards against clicks at the buffer end.
    let fade = (0.003 * sr) as usize;
    let len = out.len();
    for i in 0..fade.min(len) {
        out[len - 1 - i] *= i as f32 / fade as f32;
    }
    out
}

/// A struck physical object: a noise transient through a band-pass plus decaying modes
/// (frequency, decay seconds, relative amplitude).
pub fn modal(modes: &[(f32, f32, f32)], transient: Filter, transient_gain: f32, transient_len: f32) -> Vec<Tone> {
    let mut v: Vec<Tone> = modes.iter().map(|&(f, d, a)| Tone::new(Osc::Sine, f, Adsr::pluck(d), a)).collect();
    v.push(Tone::new(Osc::Noise, 1.0, Adsr::pluck(transient_len), transient_gain).filter(transient.kind, transient.cutoff, transient.q));
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rms(v: &[f32]) -> f32 {
        (v.iter().map(|x| x * x).sum::<f32>() / v.len() as f32).sqrt()
    }

    #[test]
    fn adsr_shape() {
        let e = Adsr { attack: 0.01, decay: 0.1, sustain: 0.5, release: 0.2 };
        assert_eq!(e.level(0.0, 1.0), 0.0);
        assert!((e.level(0.01, 1.0) - 1.0).abs() < 1e-3);
        assert!((e.level(0.5, 1.0) - 0.5).abs() < 1e-3);
        assert_eq!(e.level(1.3, 1.0), 0.0);
        assert!(Adsr::pluck(0.1).level(0.2, 0.0) == 0.0);
    }

    #[test]
    fn render_respects_peak_and_length() {
        let v = render(&[Tone::new(Osc::Square, 440.0, Adsr::tone(0.005, 0.8, 0.05), 3.0).hold(0.1)], 0.9);
        assert!(v.iter().all(|s| s.abs() <= 0.9 + 1e-6));
        let secs = v.len() as f32 / SAMPLE_RATE as f32;
        assert!((secs - 0.15).abs() < 0.01, "{secs}");
        assert!(rms(&v) > 0.1);
    }

    #[test]
    fn lowpass_attenuates_highs() {
        let hi = Tone::new(Osc::Sine, 8000.0, Adsr::tone(0.001, 1.0, 0.01), 0.5).hold(0.2);
        let plain = render(&[hi], 1.0);
        let filtered = render(&[hi.filter(FilterKind::LowPass, 500.0, 0.7)], 1.0);
        assert!(rms(&filtered) < rms(&plain) * 0.1);
    }

    #[test]
    fn delays_offset_notes() {
        let a = Tone::new(Osc::Sine, 500.0, Adsr::pluck(0.05), 0.5);
        let v = render(&[a, a.at(0.2)], 1.0);
        let mid = (0.12 * SAMPLE_RATE as f32) as usize;
        assert!(v[mid].abs() < 1e-4, "silence between notes");
        assert!(v.len() as f32 / SAMPLE_RATE as f32 > 0.24);
    }
}
