//! Per-move assessment for checkers: rank every legal move, classify the chosen one, and tag
//! sacrifices, captures, crowning and endgame play.

use crate::{Board, Move};
use baseline_ai::{Limits, SearchGame, Searcher};
use game_core::GameKind;
use game_core::analysis::{BehaviouralObservation, ClassifyInput, MoveAnalysis, classify, explain};
use std::sync::atomic::AtomicBool;

pub const WIN_SCALE: f32 = 150.0;
pub const ANALYSIS_LIMITS: Limits = Limits { max_depth: 12, time_ms: Some(700) };

pub fn analyse_move(before: &Board, m: Move, decision_time_ms: u64, limits: Limits) -> (MoveAnalysis, Vec<BehaviouralObservation>) {
    let stop = AtomicBool::new(false);
    let mut searcher = Searcher::<Board>::new(18);
    let result = searcher.search(before, limits, &stop, WIN_SCALE, |_| {}).expect("analyse_move on a finished position");
    let ranked = &result.progress.ranked;
    let best = &ranked[0];
    let chosen = ranked.iter().find(|c| c.action_id == Board::move_id(m)).expect("move was legal");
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

    let ply = before.plies();
    let me = before.to_move();
    let mut tags = Vec::new();
    let mut obs = Vec::new();
    let mut observe = |feature: &str, value: f32| obs.push(BehaviouralObservation { game: GameKind::Checkers, ply, feature: feature.into(), value });
    let after = before.after(m);
    let moves = before.moves();
    if m.captured != 0 {
        let n = m.captured.count_ones();
        let most = moves.iter().map(|x| x.captured.count_ones()).max().unwrap_or(0);
        observe("longest_capture", (n == most) as u8 as f32);
        tags.push(if n > 1 { format!("Multi-jump, {n} pieces") } else { "Captured a piece".to_string() });
        if n < most {
            tags.push(format!("Missed a {most}-piece jump"));
        }
    }
    // A sacrifice: the reply must capture, yet the search still rates the move well.
    let gives = after.moves().first().is_some_and(|r| r.captured != 0);
    if gives {
        let sound = loss < 60.0;
        observe("sacrifice", 1.0);
        tags.push(if sound { "Sacrifice" } else { "Left a piece to be captured" }.to_string());
    } else {
        observe("sacrifice", 0.0);
    }
    if after.kings() >> m.to & 1 == 1 && before.kings() >> m.from & 1 == 0 {
        tags.push("Crowned a king".to_string());
    }
    if before.total() <= 8 {
        observe("endgame_accuracy", (loss < 30.0) as u8 as f32);
    }
    let (mm, mk) = before.count(me);
    let (om, ok) = before.count(me.other());
    if mm + mk > om + ok && after.total() < before.total() && m.captured != 0 {
        tags.push("Traded down while ahead".to_string());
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

    #[test]
    fn opening_move_analyses() {
        let b = Board::new();
        let m = b.moves()[0];
        let (a, obs) = analyse_move(&b, m, 0, Limits { max_depth: 6, time_ms: None });
        assert_eq!(a.alternatives.len(), 7);
        assert!(obs.iter().any(|o| o.feature == "sacrifice"));
    }
}
