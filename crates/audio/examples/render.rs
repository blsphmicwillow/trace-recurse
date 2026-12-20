//! Write every sound to WAV files for auditioning: `cargo run -p audio --example render -- <dir>`.
use audio::Sound;
use audio::synth::SAMPLE_RATE;

fn main() -> std::io::Result<()> {
    let dir = std::path::PathBuf::from(std::env::args().nth(1).unwrap_or_else(|| "sounds".into()));
    std::fs::create_dir_all(&dir)?;
    for (s, buf) in Sound::ALL.iter().zip(audio::bank::render_all()) {
        let peak = buf.iter().fold(0.0f32, |m, x| m.max(x.abs()));
        let rms = (buf.iter().map(|x| x * x).sum::<f32>() / buf.len() as f32).sqrt();
        println!("{:<16} {:>5.0} ms  peak {:.2}  rms {:.3}", format!("{s:?}"), buf.len() as f32 * 1000.0 / SAMPLE_RATE as f32, peak, rms);
        let data: Vec<u8> = buf.iter().flat_map(|x| ((x.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes()).collect();
        let mut wav = Vec::with_capacity(44 + data.len());
        wav.extend(b"RIFF");
        wav.extend((36 + data.len() as u32).to_le_bytes());
        wav.extend(b"WAVEfmt ");
        wav.extend(16u32.to_le_bytes());
        wav.extend(1u16.to_le_bytes()); // PCM
        wav.extend(1u16.to_le_bytes()); // mono
        wav.extend(SAMPLE_RATE.to_le_bytes());
        wav.extend((SAMPLE_RATE * 2).to_le_bytes());
        wav.extend(2u16.to_le_bytes());
        wav.extend(16u16.to_le_bytes());
        wav.extend(b"data");
        wav.extend((data.len() as u32).to_le_bytes());
        wav.extend(data);
        std::fs::write(dir.join(format!("{s:?}.wav")), wav)?;
    }
    Ok(())
}
