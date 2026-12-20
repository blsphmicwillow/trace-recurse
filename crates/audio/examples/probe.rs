//! Open the output device and report the engine status. Muted unless PROBE_LOUD=1, in
//! which case it plays a few interface sounds over two seconds.
fn main() {
    let e = audio::Engine::start();
    let loud = std::env::var_os("PROBE_LOUD").is_some();
    e.set_muted(!loud);
    std::thread::sleep(std::time::Duration::from_millis(800));
    let queued = if loud {
        for s in [audio::Sound::MatchStart, audio::Sound::UiClick, audio::Sound::PiecePlace, audio::Sound::Victory] {
            e.play(s);
            std::thread::sleep(std::time::Duration::from_millis(500));
        }
        4
    } else {
        audio::Sound::ALL.iter().filter(|&&s| e.send(audio::Play::new(s))).count()
    };
    let hold: u64 = std::env::var("PROBE_SECS").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
    std::thread::sleep(std::time::Duration::from_millis(500 + hold * 1000));
    println!("status: {}\nqueued {queued} sounds", e.status());
}
