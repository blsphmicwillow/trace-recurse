//! Shared audio engine: every sound is synthesized procedurally at startup (no sample
//! files, so nothing to license), cached as mono buffers, and mixed on the audio thread
//! with per-voice gain, pitch and stereo pan, category volumes and a peak limiter.
//! `Engine::play` only does a non-blocking channel send, so it never stalls the caller.

pub mod bank;
pub mod synth;

pub use bank::{Category, Sound};

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::mpsc::{Receiver, SyncSender, TrySendError, sync_channel};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// One request to play a cached sound.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Play {
    pub sound: Sound,
    /// Linear gain before category and master volume.
    pub gain: f32,
    /// Playback-rate multiplier (1.0 = as rendered).
    pub pitch: f32,
    /// -1 left … +1 right.
    pub pan: f32,
    /// Seconds to wait before the sound starts (keeps sequences sample-accurate).
    pub delay: f32,
}

impl Play {
    pub fn new(sound: Sound) -> Self {
        Play { sound, gain: 1.0, pitch: 1.0, pan: 0.0, delay: 0.0 }
    }
    pub fn gain(mut self, g: f32) -> Self {
        self.gain = g;
        self
    }
    pub fn pitch(mut self, p: f32) -> Self {
        self.pitch = p;
        self
    }
    pub fn pan(mut self, p: f32) -> Self {
        self.pan = p.clamp(-1.0, 1.0);
        self
    }
    pub fn after(mut self, secs: f32) -> Self {
        self.delay = secs.max(0.0);
        self
    }
}

/// Volumes shared between the game thread and the audio callback.
pub struct Volumes {
    master: AtomicU32,
    cat: [AtomicU32; 3],
    muted: AtomicBool,
}

impl Volumes {
    fn new() -> Self {
        let one = || AtomicU32::new(1.0f32.to_bits());
        Volumes { master: AtomicU32::new(0.8f32.to_bits()), cat: [one(), one(), one()], muted: AtomicBool::new(false) }
    }
    pub fn master(&self) -> f32 {
        f32::from_bits(self.master.load(Ordering::Relaxed))
    }
    pub fn category(&self, c: Category) -> f32 {
        f32::from_bits(self.cat[c as usize].load(Ordering::Relaxed))
    }
    fn gain(&self, c: Category) -> f32 {
        if self.muted.load(Ordering::Relaxed) { 0.0 } else { self.master() * self.category(c) }
    }
}

const MAX_VOICES: usize = 32;

struct Voice {
    buf: Arc<[f32]>,
    pos: f32,
    step: f32,
    left: f32,
    right: f32,
    cat: Category,
    /// Samples (at the output rate) still to wait before starting.
    wait: u32,
}

/// The mixing core; independent of the audio device so it can be tested offline.
pub struct Mixer {
    bank: Vec<Arc<[f32]>>,
    voices: Vec<Voice>,
    out_rate: f32,
    volumes: Arc<Volumes>,
    limiter: f32,
}

impl Mixer {
    pub fn new(out_rate: u32, volumes: Arc<Volumes>) -> Self {
        Mixer { bank: bank::render_all(), voices: Vec::with_capacity(MAX_VOICES), out_rate: out_rate as f32, volumes, limiter: 1.0 }
    }

    pub fn start(&mut self, p: Play) {
        let Some(buf) = self.bank.get(p.sound as usize).cloned() else { return };
        // Constant-power pan.
        let angle = (p.pan.clamp(-1.0, 1.0) + 1.0) * std::f32::consts::FRAC_PI_4;
        let voice = Voice {
            buf,
            pos: 0.0,
            step: p.pitch.clamp(0.25, 4.0) * synth::SAMPLE_RATE as f32 / self.out_rate,
            left: p.gain * angle.cos() * std::f32::consts::SQRT_2,
            right: p.gain * angle.sin() * std::f32::consts::SQRT_2,
            cat: p.sound.category(),
            wait: (p.delay * self.out_rate) as u32,
        };
        if self.voices.len() >= MAX_VOICES {
            // Steal the voice closest to finishing (least audible loss).
            let i = (0..self.voices.len())
                .max_by(|&a, &b| {
                    let f = |v: &Voice| v.pos / v.buf.len() as f32 - v.wait as f32;
                    f(&self.voices[a]).total_cmp(&f(&self.voices[b]))
                })
                .unwrap_or(0);
            self.voices.swap_remove(i);
        }
        self.voices.push(voice);
    }

    /// Mix into interleaved output with `channels` channels (1 or more; extra channels get silence).
    pub fn render(&mut self, out: &mut [f32], channels: usize) {
        let gains = [self.volumes.gain(Category::Ui), self.volumes.gain(Category::Game), self.volumes.gain(Category::Ai)];
        for frame in out.chunks_mut(channels.max(1)) {
            let (mut l, mut r) = (0.0f32, 0.0f32);
            self.voices.retain_mut(|v| {
                if v.wait > 0 {
                    v.wait -= 1;
                    return true;
                }
                let i = v.pos as usize;
                if i + 1 >= v.buf.len() {
                    return false;
                }
                let frac = v.pos - i as f32;
                let s = (v.buf[i] + (v.buf[i + 1] - v.buf[i]) * frac) * gains[v.cat as usize];
                l += s * v.left;
                r += s * v.right;
                v.pos += v.step;
                true
            });
            // Peak limiter: instant attack, ~150 ms release, hard ceiling as a last resort.
            let peak = l.abs().max(r.abs());
            let target = if peak * self.limiter > 0.89 { 0.89 / peak } else { 1.0 };
            self.limiter = if target < self.limiter { target } else { self.limiter + (target - self.limiter) * (1.0 / (0.15 * self.out_rate)) };
            l = (l * self.limiter).clamp(-1.0, 1.0);
            r = (r * self.limiter).clamp(-1.0, 1.0);
            match frame {
                [m] => *m = 0.5 * (l + r),
                [a, b, rest @ ..] => {
                    *a = l;
                    *b = r;
                    rest.iter_mut().for_each(|s| *s = 0.0);
                }
                [] => {}
            }
        }
    }

    pub fn active_voices(&self) -> usize {
        self.voices.len()
    }
}

/// Spam guard and variation, applied on the game thread before anything is queued.
struct Guard {
    last: HashMap<Sound, Instant>,
    rng: u32,
}

impl Guard {
    fn admit(&mut self, p: &mut Play, now: Instant) -> bool {
        let gap = p.sound.min_interval();
        if let Some(&t) = self.last.get(&p.sound)
            && now.duration_since(t) < Duration::from_secs_f32(gap)
        {
            return false;
        }
        self.last.insert(p.sound, now);
        let spread = p.sound.pitch_spread();
        if spread > 0.0 {
            self.rng ^= self.rng << 13;
            self.rng ^= self.rng >> 17;
            self.rng ^= self.rng << 5;
            let x = self.rng as f32 / u32::MAX as f32 * 2.0 - 1.0;
            p.pitch *= 1.0 + spread * x;
        }
        true
    }
}

/// Handle used by the game. Cheap to share; all methods take `&self`.
pub struct Engine {
    tx: Option<SyncSender<Play>>,
    volumes: Arc<Volumes>,
    guard: Mutex<Guard>,
    status: Arc<Mutex<String>>,
}

impl Engine {
    /// Open the default output device on a dedicated thread. If there is no device, the
    /// engine stays silent and `status()` says why.
    pub fn start() -> Self {
        let volumes = Arc::new(Volumes::new());
        let (tx, rx) = sync_channel::<Play>(256);
        let status = Arc::new(Mutex::new("starting".to_string()));
        let (v, s) = (volumes.clone(), status.clone());
        let spawned = std::thread::Builder::new().name("audio".into()).spawn(move || {
            let msg = match device::run(rx, v, &s) {
                Ok(()) => "stopped".to_string(),
                Err(e) => format!("no audio output: {e}"),
            };
            *s.lock().unwrap_or_else(|p| p.into_inner()) = msg;
        });
        Engine { tx: spawned.is_ok().then_some(tx), volumes, guard: Mutex::new(Guard { last: HashMap::new(), rng: 0x1234_5678 }), status }
    }

    /// An engine that never makes sound (tests, headless runs).
    pub fn silent() -> Self {
        Engine {
            tx: None,
            volumes: Arc::new(Volumes::new()),
            guard: Mutex::new(Guard { last: HashMap::new(), rng: 1 }),
            status: Arc::new(Mutex::new("silent".into())),
        }
    }

    pub fn play(&self, sound: Sound) {
        self.send(Play::new(sound));
    }

    /// Queue a sound; returns false if it was rate-limited or the queue was full.
    pub fn send(&self, mut p: Play) -> bool {
        let Some(tx) = &self.tx else { return false };
        if !self.guard.lock().unwrap_or_else(|e| e.into_inner()).admit(&mut p, Instant::now()) {
            return false;
        }
        match tx.try_send(p) {
            Ok(()) => true,
            Err(TrySendError::Full(_) | TrySendError::Disconnected(_)) => false,
        }
    }

    pub fn set_master(&self, v: f32) {
        self.volumes.master.store(v.clamp(0.0, 1.0).to_bits(), Ordering::Relaxed);
    }
    pub fn set_volume(&self, c: Category, v: f32) {
        self.volumes.cat[c as usize].store(v.clamp(0.0, 1.0).to_bits(), Ordering::Relaxed);
    }
    pub fn set_muted(&self, m: bool) {
        self.volumes.muted.store(m, Ordering::Relaxed);
    }
    pub fn volumes(&self) -> &Volumes {
        &self.volumes
    }
    pub fn status(&self) -> String {
        self.status.lock().unwrap_or_else(|p| p.into_inner()).clone()
    }
}

mod device {
    use super::*;
    use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
    use cpal::{FromSample, SampleFormat, SizedSample, StreamConfig};

    pub fn run(rx: Receiver<Play>, volumes: Arc<Volumes>, status: &Mutex<String>) -> Result<(), String> {
        let host = cpal::default_host();
        let device = pick_device(&host).ok_or("no output device")?;
        let supported = device.default_output_config().map_err(|e| e.to_string())?;
        let format = supported.sample_format();
        // The device's default buffer: forcing a fixed size caused underruns on PipeWire.
        let config: StreamConfig = supported.into();
        let id = device.id().map_or("?".into(), |i| i.to_string());
        let desc = format!("playing on {id}, {} Hz, {} ch", config.sample_rate, config.channels);
        let stream = match format {
            SampleFormat::F32 => build::<f32>(&device, config, rx, volumes),
            SampleFormat::I16 => build::<i16>(&device, config, rx, volumes),
            SampleFormat::U16 => build::<u16>(&device, config, rx, volumes),
            SampleFormat::I32 => build::<i32>(&device, config, rx, volumes),
            other => return Err(format!("unsupported sample format {other:?}")),
        }?;
        stream.play().map_err(|e| e.to_string())?;
        *status.lock().unwrap_or_else(|p| p.into_inner()) = desc;
        // The stream lives as long as this thread; park forever.
        loop {
            std::thread::park();
        }
    }

    /// ALSA's "default" can point at a raw sound card even when the desktop routes audio
    /// through PipeWire/PulseAudio (e.g. to Bluetooth headphones), so prefer the sound
    /// server's own ALSA devices. `ARENA_AUDIO_DEVICE` (a cpal device id such as
    /// `alsa:hdmi:CARD=NVidia,DEV=0`) overrides the choice.
    fn pick_device(host: &cpal::Host) -> Option<cpal::Device> {
        let wanted: Vec<String> = match std::env::var("ARENA_AUDIO_DEVICE") {
            Ok(id) => vec![id],
            Err(_) => vec!["alsa:pipewire".into(), "alsa:pulse".into()],
        };
        let devices: Vec<cpal::Device> = host.output_devices().map(|d| d.collect()).unwrap_or_default();
        wanted.iter().find_map(|w| devices.iter().find(|d| d.id().is_ok_and(|i| i.to_string() == *w)).cloned()).or_else(|| host.default_output_device())
    }

    fn build<T: SizedSample + FromSample<f32>>(
        device: &cpal::Device,
        config: StreamConfig,
        rx: Receiver<Play>,
        volumes: Arc<Volumes>,
    ) -> Result<cpal::Stream, String> {
        let channels = config.channels as usize;
        // The bank is rendered here, on the audio thread, before the stream starts.
        let mut mixer = Mixer::new(config.sample_rate, volumes);
        let mut scratch: Vec<f32> = Vec::with_capacity(8192);
        device
            .build_output_stream(
                config,
                move |data: &mut [T], _: &cpal::OutputCallbackInfo| {
                    while let Ok(p) = rx.try_recv() {
                        mixer.start(p);
                    }
                    scratch.resize(data.len(), 0.0);
                    mixer.render(&mut scratch, channels);
                    for (d, s) in data.iter_mut().zip(&scratch) {
                        *d = T::from_sample(*s);
                    }
                },
                |e| eprintln!("audio stream error: {e}"),
                None,
            )
            .map_err(|e| e.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mixer_never_clips_under_heavy_polyphony() {
        let vol = Arc::new(Volumes::new());
        vol.master.store(1.0f32.to_bits(), Ordering::Relaxed);
        let mut m = Mixer::new(48_000, vol);
        for i in 0..40 {
            m.start(Play::new(Sound::Goal).gain(2.0).pan(if i % 2 == 0 { -1.0 } else { 1.0 }));
        }
        assert_eq!(m.active_voices(), MAX_VOICES);
        let mut out = vec![0.0; 48_000];
        m.render(&mut out, 2);
        assert!(out.iter().all(|s| s.abs() <= 1.0));
        assert!(out.iter().any(|s| s.abs() > 0.3), "still audible");
    }

    #[test]
    fn pan_and_delay() {
        let mut m = Mixer::new(48_000, Arc::new(Volumes::new()));
        m.start(Play::new(Sound::UiClick).pan(-1.0).after(0.01));
        let mut out = vec![0.0; 4800];
        m.render(&mut out, 2);
        let (l, r): (Vec<f32>, Vec<f32>) = out.chunks(2).map(|f| (f[0], f[1])).unzip();
        assert!(l[..400].iter().all(|&s| s == 0.0), "silent during the delay");
        assert!(l.iter().any(|s| s.abs() > 0.01));
        assert!(r.iter().all(|s| s.abs() < 1e-4), "hard left");
    }

    #[test]
    fn category_volume_and_mute() {
        let vol = Arc::new(Volumes::new());
        let mut m = Mixer::new(48_000, vol.clone());
        vol.cat[Category::Ui as usize].store(0.0f32.to_bits(), Ordering::Relaxed);
        m.start(Play::new(Sound::UiClick));
        let mut out = vec![0.0; 2000];
        m.render(&mut out, 2);
        assert!(out.iter().all(|&s| s == 0.0));
    }

    #[test]
    fn guard_rate_limits_and_varies_pitch() {
        let mut g = Guard { last: HashMap::new(), rng: 7 };
        let t = Instant::now();
        let mut p = Play::new(Sound::AiBestCandidate);
        assert!(g.admit(&mut p, t));
        assert!(!g.admit(&mut Play::new(Sound::AiBestCandidate), t + Duration::from_millis(100)));
        assert!(g.admit(&mut Play::new(Sound::AiBestCandidate), t + Duration::from_secs(2)));
        let mut hit = Play::new(Sound::PaddleHit);
        g.admit(&mut hit, t);
        assert!(hit.pitch != 1.0 && (hit.pitch - 1.0).abs() < 0.1);
    }
}
