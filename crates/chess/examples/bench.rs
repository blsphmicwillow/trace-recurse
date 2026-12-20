//! Search speed check: `cargo run -p chess --release --example bench`.
use baseline_ai::{Limits, Searcher};
use chess::{Position, WIN_SCALE};
use std::sync::atomic::AtomicBool;

fn main() {
    let fens = [
        Position::START_FEN,
        "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    ];
    for fen in fens {
        let p = Position::from_fen(fen).unwrap();
        let stop = AtomicBool::new(false);
        let mut s = Searcher::<Position>::new(18);
        let out = s
            .search(&p, Limits { max_depth: 6, time_ms: Some(10_000) }, &stop, WIN_SCALE, |pr| {
                if pr.candidates_evaluated == pr.candidates_total && !pr.ranked.is_empty() {
                    println!("  depth {} nodes {} {} ms", pr.depth, pr.nodes, pr.elapsed_ms);
                }
            })
            .unwrap();
        println!("{fen}: best {}", p.san(out.best));
    }
}
