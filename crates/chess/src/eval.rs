//! Evaluation and the [`SearchGame`] hookup: material, formula-based piece-square terms
//! tapered between middlegame and endgame, and a captures-only quiescence search inside
//! `evaluate` so leaf scores are not taken in the middle of an exchange.

use crate::{Color, Kind, Move, Position, Status};
use baseline_ai::{Limits, SearchGame};

pub use game_core::Difficulty;

/// Logistic scale for centipawns → win probability (≈ the curve Lichess uses).
pub const WIN_SCALE: f32 = 272.0;

pub fn limits(d: Difficulty) -> Limits {
    match d {
        Difficulty::Easy => Limits { max_depth: 1, time_ms: None },
        Difficulty::Medium => Limits { max_depth: 3, time_ms: Some(2000) },
        Difficulty::Hard => Limits { max_depth: 5, time_ms: Some(2500) },
        Difficulty::Expert => Limits { max_depth: 8, time_ms: Some(5000) },
    }
}

fn centrality(sq: u8) -> i32 {
    let (f, r) = ((sq % 8) as i32, (sq / 8) as i32);
    7 - ((2 * f - 7).abs() + (2 * r - 7).abs()) / 2
}

/// (middlegame, endgame) positional bonus for a piece of `color` on `sq`.
fn square_bonus(kind: Kind, color: Color, sq: u8) -> (i32, i32) {
    let rr = if color == Color::White { (sq / 8) as i32 } else { 7 - (sq / 8) as i32 };
    let f = (sq % 8) as i32;
    let c = centrality(sq);
    match kind {
        Kind::Pawn => {
            let centre = if (3..=4).contains(&f) { rr * 5 } else { 0 };
            (rr * 6 + centre - 6, rr * rr * 3)
        }
        Kind::Knight => (c * 8 - 25, c * 6 - 20),
        Kind::Bishop => (c * 4 - 10, c * 3 - 8),
        Kind::Rook => (if rr == 6 { 20 } else { 0 }, 0),
        Kind::Queen => (c * 2 - 5, c * 4 - 10),
        Kind::King => {
            let mg = if rr == 0 { [10, 25, 20, 0, 0, 5, 25, 15][f as usize] } else { -15 * rr };
            (mg, c * 8 - 20)
        }
    }
}

/// Static evaluation from the side to move's point of view.
pub fn static_eval(p: &Position) -> i32 {
    let (mut mg, mut eg, mut phase) = (0, 0, 0);
    let mut bishops = [0; 2];
    for sq in 0..64u8 {
        let Some(pc) = p.piece(sq) else { continue };
        let sign = if pc.color == Color::White { 1 } else { -1 };
        let (m, e) = square_bonus(pc.kind, pc.color, sq);
        mg += sign * (m + pc.kind.value());
        eg += sign * (e + pc.kind.value());
        phase += [0, 1, 1, 2, 4, 0][pc.kind as usize];
        if pc.kind == Kind::Bishop {
            bishops[pc.color as usize] += 1;
        }
    }
    let pair = |n: i32| if n >= 2 { 30 } else { 0 };
    let phase = phase.min(24);
    let white = (mg * phase + eg * (24 - phase)) / 24 + pair(bishops[0]) - pair(bishops[1]);
    let tempo = 10;
    (if p.to_move() == Color::White { white } else { -white }) + tempo
}

/// Material balance from the side to move's point of view.
pub fn material_eval(p: &Position) -> i32 {
    let us = p.to_move();
    p.material(us) - p.material(us.other())
}

fn mvv_lva(p: &Position, m: Move) -> i32 {
    let victim = p.captured(m).map_or(0, Kind::value);
    let attacker = p.piece(m.from).map_or(0, |pc| pc.kind.value());
    victim * 10 - attacker / 10 + m.promo.map_or(0, Kind::value) * 10
}

/// Captures/promotions only, with stand-pat and delta pruning.
pub fn qsearch(p: &Position, mut alpha: i32, beta: i32, depth: u32, eval: fn(&Position) -> i32) -> i32 {
    let stand = eval(p);
    if depth == 0 || stand >= beta {
        return stand;
    }
    alpha = alpha.max(stand);
    let mut moves = p.legal_noisy_moves();
    moves.sort_by_key(|&m| -mvv_lva(p, m));
    let them = p.to_move().other();
    for m in moves {
        let victim = p.captured(m).map_or(0, Kind::value);
        let gain = victim + m.promo.map_or(0, Kind::value);
        if stand + gain + 200 < alpha {
            continue;
        }
        // Cheap exchange check: a bigger piece taking a defended smaller one rarely pays.
        let attacker = p.piece(m.from).map_or(0, |pc| pc.kind.value());
        if m.promo.is_none() && attacker > victim && p.attacked(m.to, them) {
            continue;
        }
        let s = -qsearch(&p.after_move(m), -beta, -alpha, depth - 1, eval);
        if s >= beta {
            return s;
        }
        alpha = alpha.max(s);
    }
    alpha
}

impl SearchGame for Position {
    type Move = Move;

    fn legal_moves(&self, out: &mut Vec<Move>) {
        let mut moves = Position::legal_moves(self);
        let us = self.to_move();
        // Noisy moves first, then quiet moves that improve their piece's square.
        moves.sort_by_cached_key(|&m| {
            if self.is_capture(m) || m.promo.is_some() {
                -100_000 - mvv_lva(self, m)
            } else {
                let kind = self.piece(m.from).map_or(Kind::Pawn, |p| p.kind);
                -(square_bonus(kind, us, m.to).0 - square_bonus(kind, us, m.from).0)
            }
        });
        out.extend(moves);
    }

    fn after(&self, m: Move) -> Self {
        self.after_move(m)
    }

    fn terminal(&self) -> Option<bool> {
        match self.status() {
            Status::Ongoing => None,
            Status::Checkmate { .. } => Some(true),
            _ => Some(false),
        }
    }

    fn evaluate(&self) -> i32 {
        qsearch(self, -1_000_000, 1_000_000, 6, static_eval)
    }

    fn evaluate_in_window(&self, alpha: i32, beta: i32) -> i32 {
        qsearch(self, alpha, beta, 6, static_eval)
    }

    fn hash(&self) -> u64 {
        Position::hash(self)
    }

    fn move_id(m: Move) -> u32 {
        m.id()
    }

    fn move_label(&self, m: Move) -> String {
        self.san(m)
    }

    fn remaining_plies(&self) -> u32 {
        u32::MAX
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use baseline_ai::Searcher;
    use std::sync::atomic::AtomicBool;

    fn best(fen: &str, depth: u32) -> String {
        let p = Position::from_fen(fen).unwrap();
        let stop = AtomicBool::new(false);
        let out = Searcher::<Position>::new(16)
            .search(&p, Limits { max_depth: depth, time_ms: None }, &stop, WIN_SCALE, |_| {})
            .unwrap();
        p.san(out.best)
    }

    #[test]
    fn start_is_roughly_level() {
        assert!(static_eval(&Position::start()).abs() <= 20);
    }

    #[test]
    fn finds_mate_in_one() {
        assert_eq!(best("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1", 2), "Ra8#");
    }

    #[test]
    fn takes_a_free_queen() {
        assert_eq!(best("4k3/8/8/3q4/8/8/8/3RK3 w - - 0 1", 2), "Rxd5");
    }

    #[test]
    fn mate_is_reported_as_forced_win() {
        let p = Position::from_fen("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1").unwrap();
        let stop = AtomicBool::new(false);
        let out = Searcher::<Position>::new(16)
            .search(&p, Limits { max_depth: 2, time_ms: None }, &stop, WIN_SCALE, |_| {})
            .unwrap();
        assert!(matches!(
            out.progress.ranked[0].evaluation,
            game_core::analysis::Evaluation::ForcedWin { plies: 1 }
        ));
    }
}
