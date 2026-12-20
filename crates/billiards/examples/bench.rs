//! Planner speed and a short AI-vs-AI game: `cargo run -p billiards --release --example bench`.
use billiards::ai::{params, plan};
use billiards::*;
use game_core::Difficulty;

fn main() {
    let mut g = Game::new(0);
    for shot_no in 0..60 {
        if g.winner.is_some() {
            break;
        }
        let p = plan(&g, &params(Difficulty::Expert), shot_no, |_| {});
        let mut rng = billiards::ai::Rng::new(shot_no + 100);
        let played = billiards::ai::execute(p.best.shot, &params(Difficulty::Expert), &mut rng);
        let (next, r) = g.simulate(p.place, played);
        println!("{:>2} seat {} {:>5} ms {:>4} sims  {:<34} -> {}", shot_no, g.turn, p.elapsed_ms, p.simulations, p.best.label, r.summary);
        g = next;
    }
    println!("winner: {:?}", g.winner);
}
