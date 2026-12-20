//! Per-move assessment for Connect Four: search every legal column from the position before
//! the move, then classify the chosen column against the strongest alternative.

use crate::Board;
use baseline_ai::{Limits, Searcher};
use game_core::GameKind;
use game_core::analysis::{
    BehaviouralObservation, ClassifyInput, MoveAnalysis, classify, explain,
};
use std::sync::atomic::AtomicBool;

/// Logistic scale for turning heuristic scores into (uncalibrated) win-probability estimates.
pub const WIN_SCALE: f32 = 150.0;

/// Fixed strength for move assessment, independent of the opponent's difficulty level,
/// so classifications mean the same thing for both players.
pub const ANALYSIS_LIMITS: Limits = Limits {
    max_depth: 42,
    time_ms: Some(700),
};

/// Analyse `col` played from `before`. Also returns behavioural observations for the mover.
pub fn analyse_move(
    before: &Board,
    col: u8,
    decision_time_ms: u64,
    limits: Limits,
) -> (MoveAnalysis, Vec<BehaviouralObservation>) {
    let stop = AtomicBool::new(false);
    let mut searcher = Searcher::<Board>::new(18);
    let result = searcher
        .search(before, limits, &stop, WIN_SCALE, |_| {})
        .expect("analyse_move called on a finished position");
    let ranked = &result.progress.ranked;
    let best = &ranked[0];
    let chosen = ranked
        .iter()
        .find(|c| c.action_id == col as u32)
        .expect("chosen column was legal");
    let chosen_is_best =
        chosen.action_id == best.action_id || chosen.standard_score == best.standard_score;
    let second_best = ranked
        .iter()
        .find(|c| c.action_id != best.action_id)
        .map(|c| c.evaluation);
    let (class, loss) = classify(ClassifyInput {
        chosen: chosen.evaluation,
        best: best.evaluation,
        second_best,
        chosen_is_best,
        obvious: before.is_obvious(col),
        scale: WIN_SCALE,
    });

    // Game-specific facts about the move.
    let mut tags = Vec::new();
    let mut obs = Vec::new();
    let ply = before.moves_played();
    let mut observe = |feature: &str, value: f32| {
        obs.push(BehaviouralObservation {
            game: GameKind::ConnectFour,
            ply,
            feature: String::from(feature),
            value,
        })
    };
    let had_win = before.legal_columns().any(|c| before.is_winning_move(c));
    if had_win && !before.is_winning_move(col) {
        tags.push("Missed an immediate win".to_string());
    }
    let threats = before.opponent_immediate_threats();
    let mut after = *before;
    after.play(col);
    if threats != 0 && !before.is_winning_move(col) {
        // After our move it's the opponent's turn: their winning cells are now `threats().0`.
        let still_open = after.threats().0 & threats != 0;
        observe(
            "blocked_immediate_threat",
            if still_open { 0.0 } else { 1.0 },
        );
        if still_open {
            tags.push("Left an immediate threat unanswered".to_string());
        } else {
            tags.push("Blocked an immediate threat".to_string());
        }
    }
    let (my_before, _) = before.threats();
    let (_, my_after) = after.threats(); // perspective flips after the move
    let created = (my_after & !my_before).count_ones();
    observe("threat_created", if created > 0 { 1.0 } else { 0.0 });
    if created > 0 {
        tags.push(format!("Created {created} new winning square(s)"));
    }
    // Playing directly under an opponent's winning square hands it to them.
    if threats == 0 && !after.is_over() && after.opponent_immediate_threats_for_mover_next() {
        tags.push("Opened a winning square for the opponent".to_string());
    }
    observe(
        "centre_column",
        if (2..=4).contains(&col) { 1.0 } else { 0.0 },
    );

    let win_prob_before = best.outcome;
    let win_prob_after = chosen.outcome;
    let explanation = explain(
        class,
        loss,
        chosen,
        best,
        ranked.get(1),
        result.progress.depth,
        &tags,
    );
    let analysis = MoveAnalysis {
        ply,
        mover: before.to_move(),
        action_label: chosen.label.clone(),
        class,
        chosen: chosen.evaluation,
        best: best.evaluation,
        best_label: best.label.clone(),
        loss,
        win_prob_before,
        win_prob_after,
        analysis_depth: result.progress.depth,
        alternatives: ranked.clone(),
        tags,
        decision_time_ms,
        explanation,
    };
    (analysis, obs)
}

impl Board {
    /// After a move: can the side now to move win immediately?
    fn opponent_immediate_threats_for_mover_next(&self) -> bool {
        self.legal_columns().any(|c| self.is_winning_move(c))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use game_core::analysis::MoveClass;

    #[test]
    fn missing_a_win_is_a_blunder_and_tagged() {
        let mut b = Board::new();
        for c in [0, 1, 0, 1, 0, 1] {
            b.play(c);
        }
        let (a, _) = analyse_move(
            &b,
            4,
            0,
            Limits {
                max_depth: 6,
                time_ms: None,
            },
        );
        assert_eq!(a.class, MoveClass::Blunder);
        assert!(a.tags.iter().any(|t| t.contains("Missed")));
        let (a, _) = analyse_move(
            &b,
            0,
            0,
            Limits {
                max_depth: 6,
                time_ms: None,
            },
        );
        assert_eq!(a.class, MoveClass::Best); // obvious, so not brilliant
    }

    #[test]
    fn ignoring_a_threat_is_recorded() {
        let mut b = Board::new();
        for c in [0, 1, 0, 1, 0] {
            b.play(c);
        }
        let (a, obs) = analyse_move(
            &b,
            5,
            0,
            Limits {
                max_depth: 6,
                time_ms: None,
            },
        );
        assert_eq!(a.class, MoveClass::Blunder);
        assert!(
            obs.iter()
                .any(|o| o.feature == "blocked_immediate_threat" && o.value == 0.0)
        );
    }
}
