//! Per-move assessment for Gomoku: rank every candidate from the position before (the played
//! move always included), classify, and tag threats made, missed and blocked.

use crate::Board;
use baseline_ai::{Limits, Searcher};
use game_core::GameKind;
use game_core::analysis::{BehaviouralObservation, ClassifyInput, MoveAnalysis, classify, explain};
use std::sync::atomic::AtomicBool;

pub const WIN_SCALE: f32 = 400.0;
pub const ANALYSIS_LIMITS: Limits = Limits { max_depth: 5, time_ms: Some(700) };

pub fn analyse_move(before: &Board, m: u8, decision_time_ms: u64, limits: Limits) -> (MoveAnalysis, Vec<BehaviouralObservation>) {
    let stop = AtomicBool::new(false);
    let mut searcher = Searcher::<Board>::new(18);
    let root = before.with_extra(m);
    let result = searcher.search(&root, limits, &stop, WIN_SCALE, |_| {}).expect("analyse_move on a finished position");
    let ranked = &result.progress.ranked;
    let best = &ranked[0];
    let chosen = ranked.iter().find(|c| c.action_id == m as u32).expect("played move is always ranked");
    let chosen_is_best = chosen.action_id == best.action_id || chosen.standard_score == best.standard_score;
    let second_best = ranked.iter().find(|c| c.action_id != best.action_id).map(|c| c.evaluation);
    let me = before.to_move();
    let wins = before.winning_cells(me);
    let blocks = before.winning_cells(me.other());
    let (class, loss) = classify(ClassifyInput {
        chosen: chosen.evaluation,
        best: best.evaluation,
        second_best,
        chosen_is_best,
        obvious: !wins.is_empty() || blocks.len() == 1,
        scale: WIN_SCALE,
    });

    let ply = before.plies();
    let mut tags = Vec::new();
    let mut obs = Vec::new();
    let mut observe = |feature: &str, value: f32| obs.push(BehaviouralObservation { game: GameKind::Gomoku, ply, feature: feature.into(), value });
    let mut after = *before;
    after.play(m);
    if !wins.is_empty() && !wins.contains(&m) {
        tags.push("Missed a win".to_string());
    }
    if wins.is_empty() && !blocks.is_empty() {
        let blocked = blocks.contains(&m);
        observe("blocks_four", blocked as u8 as f32);
        tags.push(if blocked { "Blocked a four" } else { "Ignored a four" }.to_string());
    }
    let (f0, f1) = (before.windows_with(me, 4), after.windows_with(me, 4));
    let (t0, t1) = (before.windows_with(me, 3), after.windows_with(me, 3));
    let their_t0 = before.windows_with(me.other(), 3);
    let their_t1 = after.windows_with(me.other(), 3);
    observe("attacks", (f1 > f0 || t1 >= t0 + 2) as u8 as f32);
    observe("defends", (their_t1 < their_t0) as u8 as f32);
    if f1 > f0 && after.winner().is_none() {
        tags.push(if after.winning_cells(me).len() >= 2 { "Made a double four".to_string() } else { "Made a four".to_string() });
    } else if t1 >= t0 + 2 {
        tags.push("Built a three".to_string());
    }
    if their_t1 + 2 <= their_t0 {
        tags.push("Broke up the opponent's threes".to_string());
    }
    // Formation preference: diagonal or straight line extended most by this move.
    let (len, line) = after.run_through(m);
    if len >= 2 {
        let d = (line[0] as i32 - line[1] as i32).abs();
        observe("diagonal", (d == 14 || d == 16 || d % 14 == 0 || d % 16 == 0) as u8 as f32);
    }
    if after.winner().is_none() && !after.winning_cells(me.other()).is_empty() && blocks.is_empty() && wins.is_empty() {
        tags.push("Left the opponent a winning square".to_string());
    }

    let explanation = explain(class, loss, chosen, best, ranked.get(1), result.progress.depth, &tags);
    let analysis = MoveAnalysis {
        ply,
        mover: me,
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
    fn ignoring_a_four_is_a_blunder() {
        let mut b = Board::new();
        for (r, c) in [(7, 3), (7, 2), (7, 4), (0, 2), (7, 5), (0, 4), (7, 6)] {
            b.play(r * 15 + c);
        }
        let (a, obs) = analyse_move(&b, 14 * 15 + 14, 0, Limits { max_depth: 3, time_ms: None });
        assert_eq!(a.class, MoveClass::Blunder);
        assert!(a.tags.iter().any(|t| t == "Ignored a four"));
        assert!(obs.iter().any(|o| o.feature == "blocks_four" && o.value == 0.0));
    }
}
