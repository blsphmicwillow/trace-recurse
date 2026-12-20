//! Per-move assessment for Reversi: search every legal move from the position before, then
//! classify the chosen one against the best, with positional facts as tags.

use crate::{Board, CORNERS, EDGES, PASS, X_SQUARES};
use baseline_ai::{Limits, SearchGame, Searcher};
use game_core::GameKind;
use game_core::analysis::{BehaviouralObservation, ClassifyInput, MoveAnalysis, classify, explain};
use std::sync::atomic::AtomicBool;

pub const WIN_SCALE: f32 = 120.0;
pub const ANALYSIS_LIMITS: Limits = Limits { max_depth: 10, time_ms: Some(700) };

pub fn analyse_move(before: &Board, m: u8, decision_time_ms: u64, limits: Limits) -> (MoveAnalysis, Vec<BehaviouralObservation>) {
    let stop = AtomicBool::new(false);
    let mut searcher = Searcher::<Board>::new(18);
    let result = searcher.search(before, limits, &stop, WIN_SCALE, |_| {}).expect("analyse_move on a finished position");
    let ranked = &result.progress.ranked;
    let best = &ranked[0];
    let chosen = ranked.iter().find(|c| c.action_id == m as u32).expect("move was legal");
    let chosen_is_best = chosen.action_id == best.action_id || chosen.standard_score == best.standard_score;
    let second_best = ranked.iter().find(|c| c.action_id != best.action_id).map(|c| c.evaluation);
    let (class, loss) =
        classify(ClassifyInput { chosen: chosen.evaluation, best: best.evaluation, second_best, chosen_is_best, obvious: ranked.len() == 1, scale: WIN_SCALE });

    let ply = before.plies();
    let mut tags = Vec::new();
    let mut obs = Vec::new();
    let mut observe = |feature: &str, value: f32| obs.push(BehaviouralObservation { game: GameKind::Reversi, ply, feature: feature.into(), value });
    if m != PASS {
        let bit = 1u64 << m;
        let moves = before.moves();
        let after = before.after(m);
        let flips = before.flips(m).count_ones();
        let max_flips = (0..64u8).filter(|&i| moves >> i & 1 == 1).map(|i| before.flips(i).count_ones()).max().unwrap_or(0);
        // Capture preference: did the mover take the greediest move available?
        observe("max_flip", (flips == max_flips) as u8 as f32);
        if moves & CORNERS != 0 {
            observe("corner_taken", (bit & CORNERS != 0) as u8 as f32);
            if bit & CORNERS == 0 {
                tags.push("Missed an available corner".to_string());
            }
        }
        if bit & CORNERS != 0 {
            tags.push("Took a corner".to_string());
        }
        // X-square next to an empty corner hands that corner over.
        let corner_of = |x: u64| -> u64 {
            [(0x0000_0000_0000_0200u64, 1u64), (0x0000_0000_0000_4000, 0x80), (0x0002_0000_0000_0000, 1 << 56), (0x0040_0000_0000_0000, 1 << 63)]
                .iter()
                .find(|(s, _)| *s == x)
                .map_or(0, |&(_, c)| c)
        };
        if bit & X_SQUARES != 0 {
            let c = corner_of(bit);
            let open = before.cell(c.trailing_zeros() as u8).is_none();
            observe("x_square", open as u8 as f32);
            if open {
                tags.push("Played next to an empty corner".to_string());
            }
        } else {
            observe("x_square", 0.0);
        }
        observe("edge_play", (bit & EDGES != 0) as u8 as f32);
        if after.opponent_moves() & CORNERS == 0 && after.moves() & CORNERS != 0 {
            tags.push("Gave the opponent a corner".to_string());
        }
        let (mob_after, ..) = after.terms(); // opponent's perspective now
        if mob_after > 40 {
            tags.push("Left the opponent many more moves".to_string());
        }
        tags.push(format!("Flipped {flips} disc(s)"));
    }

    let explanation = explain(class, loss, chosen, best, ranked.get(1), result.progress.depth, &tags);
    let analysis = MoveAnalysis {
        ply,
        mover: before.to_move(),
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

#[cfg(test)]
mod tests {
    use super::*;
    use game_core::analysis::MoveClass;

    #[test]
    fn every_opening_move_is_fine() {
        let b = Board::new();
        let m = b.moves().trailing_zeros() as u8;
        let (a, obs) = analyse_move(&b, m, 0, Limits { max_depth: 4, time_ms: None });
        // The four opening moves are symmetric, so none can be a mistake.
        assert!(matches!(a.class, MoveClass::Best | MoveClass::Brilliant | MoveClass::Great | MoveClass::Good | MoveClass::Excellent));
        assert!(obs.iter().any(|o| o.feature == "max_flip"));
    }
}
