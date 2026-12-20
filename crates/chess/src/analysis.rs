//! Per-move assessment for chess (centipawn loss, classification, computed tags) and a
//! rough Elo estimate from a player's average centipawn loss.

use crate::eval::{WIN_SCALE, material_eval, qsearch};
use crate::{Color, Move, Position};
use baseline_ai::{Limits, Searcher};
use game_core::analysis::{
    BehaviouralObservation, ClassifyInput, Evaluation, MoveAnalysis, classify, explain,
};
use game_core::{GameKind, Seat};
use std::sync::atomic::AtomicBool;

/// Fixed assessment strength, independent of the AI's difficulty.
pub const ANALYSIS_LIMITS: Limits = Limits { max_depth: 8, time_ms: Some(1500) };

pub fn seat(c: Color) -> Seat {
    match c {
        Color::White => Seat::First,
        Color::Black => Seat::Second,
    }
}

/// Evaluation as centipawns, with forced results capped at ±1000 (as common tools do),
/// so one missed mate does not dominate an average.
pub fn as_centipawns(e: Evaluation) -> i32 {
    match e {
        Evaluation::Heuristic(s) => s.clamp(-1000, 1000),
        Evaluation::ForcedWin { .. } => 1000,
        Evaluation::ForcedLoss { .. } => -1000,
        Evaluation::ProvenDraw => 0,
    }
}

pub fn centipawn_loss(a: &MoveAnalysis) -> f32 {
    (as_centipawns(a.best) - as_centipawns(a.chosen)).max(0) as f32
}

pub fn analyse_move(
    before: &Position,
    m: Move,
    decision_time_ms: u64,
    limits: Limits,
) -> (MoveAnalysis, Vec<BehaviouralObservation>) {
    let stop = AtomicBool::new(false);
    let result = Searcher::<Position>::new(18)
        .search(before, limits, &stop, WIN_SCALE, |_| {})
        .expect("analyse_move called on a finished position");
    let ranked = &result.progress.ranked;
    let best = &ranked[0];
    let chosen = ranked.iter().find(|c| c.action_id == m.id()).expect("chosen move was legal");
    let chosen_is_best = chosen.action_id == best.action_id || chosen.standard_score == best.standard_score;
    let second_best = ranked.iter().find(|c| c.action_id != best.action_id).map(|c| c.evaluation);
    let (class, loss) = classify(ClassifyInput {
        chosen: chosen.evaluation,
        best: best.evaluation,
        second_best,
        chosen_is_best,
        obvious: ranked.len() == 1,
        scale: WIN_SCALE,
    });

    let after = before.after_move(m);
    let mut tags = Vec::new();
    let mut obs = Vec::new();
    let ply = before.ply();
    let mut observe = |feature: &str, value: f32| {
        obs.push(BehaviouralObservation { game: GameKind::Chess, ply, feature: feature.into(), value })
    };
    if let Evaluation::ForcedWin { plies } = best.evaluation
        && !matches!(chosen.evaluation, Evaluation::ForcedWin { .. })
    {
        tags.push(format!("Missed a forced mate in {}", plies.div_ceil(2)));
    }
    let captured = before.captured(m);
    observe("capture", captured.is_some() as u8 as f32);
    if let Some(k) = captured {
        tags.push(format!("Captured a {}", k.name()));
    }
    observe("check", after.in_check() as u8 as f32);
    if before.is_castle(m) {
        tags.push("Castled".into());
    }
    if let Some(k) = m.promo {
        tags.push(format!("Promoted to a {}", k.name()));
    }
    // What the opponent can win by force through captures, beyond the current material.
    let swing = qsearch(&after, -100_000, 100_000, 8, material_eval) - material_eval(&after);
    let cpl = (as_centipawns(best.evaluation) - as_centipawns(chosen.evaluation)).max(0);
    // Only blame the move if it cost something: in lost positions the best move can still drop material.
    let hangs = swing >= 150 && cpl >= 50;
    observe("material_safe", (!hangs) as u8 as f32);
    if hangs {
        tags.push(format!("Allows a capture sequence winning about {:.0} pawn(s)", swing as f32 / 100.0));
    }
    observe("centipawn_loss", cpl as f32);

    let explanation = explain(class, loss, chosen, best, ranked.get(1), result.progress.depth, &tags);
    let analysis = MoveAnalysis {
        ply,
        mover: seat(before.to_move()),
        action_label: chosen.label.clone(),
        class,
        chosen: chosen.evaluation,
        best: best.evaluation,
        best_label: best.label.clone(),
        loss,
        win_prob_before: best.outcome,
        win_prob_after: chosen.outcome,
        analysis_depth: result.progress.depth,
        alternatives: ranked.clone(),
        tags,
        decision_time_ms,
        explanation,
    };
    (analysis, obs)
}

/// Rough playing-strength estimate from average centipawn loss.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EloEstimate {
    pub elo: i32,
    /// ~95% range from the standard error of the average loss.
    pub low: i32,
    pub high: i32,
    pub acpl: f32,
    pub moves: usize,
}

pub const ELO_MIN_MOVES: usize = 8;

/// `Err(needed)` until enough moves are available.
///
/// shortcut: the curve `3100·e^(−ACPL/100)` is a hand-fitted approximation of published
/// ACPL-vs-rating tables, not calibrated against this engine; the result is clamped to
/// 400–2600 because analysis at this depth can't tell stronger play apart. Calibrate against
/// rated games once the experiments framework (spec §9) exists.
pub fn estimate_elo(cpl: &[f32]) -> Result<EloEstimate, usize> {
    let n = cpl.len();
    if n < ELO_MIN_MOVES {
        return Err(ELO_MIN_MOVES - n);
    }
    let mean = cpl.iter().sum::<f32>() / n as f32;
    let var = cpl.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / (n - 1) as f32;
    let se = (var / n as f32).sqrt();
    let curve = |acpl: f32| ((3100.0 * (-acpl.max(0.0) / 100.0).exp()) as i32).clamp(400, 2600);
    Ok(EloEstimate { elo: curve(mean), low: curve(mean + 1.96 * se), high: curve(mean - 1.96 * se), acpl: mean, moves: n })
}

#[cfg(test)]
mod tests {
    use super::*;
    use game_core::analysis::MoveClass;

    const QUICK: Limits = Limits { max_depth: 3, time_ms: None };

    #[test]
    fn hanging_the_queen_is_a_blunder_and_tagged() {
        // Qd4 walks into the e5 pawn.
        let p = Position::from_fen("4k3/8/8/4p3/8/8/8/3QK3 w - - 0 1").unwrap();
        let qd4 = Move { from: 3, to: 27, promo: None };
        let (a, obs) = analyse_move(&p, qd4, 0, QUICK);
        assert!(matches!(a.class, MoveClass::Mistake | MoveClass::Blunder), "{:?}", a.class);
        assert!(a.tags.iter().any(|t| t.starts_with("Allows a capture")), "{:?}", a.tags);
        assert!(obs.iter().any(|o| o.feature == "centipawn_loss" && o.value > 300.0));
    }

    #[test]
    fn missing_mate_is_tagged() {
        let p = Position::from_fen("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1").unwrap();
        let (a, _) = analyse_move(&p, Move { from: 0, to: 8, promo: None }, 0, QUICK);
        assert_eq!(a.class, MoveClass::Blunder);
        assert!(a.tags.iter().any(|t| t == "Missed a forced mate in 1"));
    }

    #[test]
    fn elo_estimate_needs_data_and_orders_sensibly() {
        assert_eq!(estimate_elo(&[10.0; 3]), Err(5));
        let strong = estimate_elo(&[5.0, 15.0, 0.0, 20.0, 10.0, 8.0, 12.0, 0.0]).unwrap();
        let weak = estimate_elo(&[80.0, 150.0, 40.0, 200.0, 60.0, 90.0, 120.0, 70.0]).unwrap();
        assert!(strong.elo > weak.elo);
        assert!(weak.low <= weak.elo && weak.elo <= weak.high);
    }
}
