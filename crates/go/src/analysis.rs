//! Per-move assessment for Go from Monte Carlo search: the played move is always given
//! enough playouts to compare, and the uncertainty is reported, not hidden.

use crate::{Board, PASS, mcts};
use baseline_ai::Limits;
use game_core::GameKind;
use game_core::analysis::{BehaviouralObservation, ClassifyInput, MoveAnalysis, classify, explain};
use std::sync::atomic::AtomicBool;

pub const WIN_SCALE: f32 = 50.0;
pub const ANALYSIS_PLAYOUTS: Limits = Limits { max_depth: 2500, time_ms: Some(1200) };

pub fn analyse_move(before: &Board, m: u16, decision_time_ms: u64, limits: Limits) -> (MoveAnalysis, Vec<BehaviouralObservation>) {
    let stop = AtomicBool::new(false);
    let root = before.with_extra(m);
    let result = mcts(&root, limits, &stop, WIN_SCALE, Some(m), |_| {}).expect("analyse_move on a finished position");
    let ranked = &result.progress.ranked;
    let best = &ranked[0];
    let chosen = ranked.iter().find(|c| c.action_id == m as u32).unwrap_or(best);
    let chosen_is_best = chosen.action_id == best.action_id;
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
    let mut observe = |feature: &str, value: f32| obs.push(BehaviouralObservation { game: GameKind::Go, ply, feature: feature.into(), value });
    if m == PASS {
        tags.push("Passed".to_string());
    } else {
        let after = {
            let mut a = *before;
            a.play(m);
            a
        };
        let caught = after.captures(me) - before.captures(me);
        if caught > 0 {
            tags.push(format!("Captured {caught} stone(s)"));
        }
        // Aggression: playing against enemy stones (reducing their liberties).
        let contact = before.neighbours(m).filter(|&nb| before.stone(nb) == Some(me.other())).count();
        observe("aggression", (contact > 0) as u8 as f32);
        // Defence: rescuing an own group that was in atari.
        let saved = before.neighbours(m).any(|nb| before.stone(nb) == Some(me) && before.group(nb).liberties == 1);
        observe("defence", saved as u8 as f32);
        if saved && after.group(m).liberties > 1 {
            tags.push("Saved a group in atari".to_string());
        }
        // Sacrifice: own group left in atari without capturing anything.
        let own = after.group(m);
        let sacrifice = own.liberties == 1 && caught == 0;
        observe("sacrifice", sacrifice as u8 as f32);
        if sacrifice {
            tags.push(if loss < 0.05 { "Sacrifice".to_string() } else { "Self-atari".to_string() });
        }
        // Invasion: a stone in the opponent's sphere (more enemy than own stones within 2).
        let n = before.size as i32;
        let (r, c) = (m as i32 / n, m as i32 % n);
        let (mut mine, mut theirs) = (0, 0);
        for dr in -2..=2 {
            for dc in -2..=2 {
                let (rr, cc) = (r + dr, c + dc);
                if (0..n).contains(&rr) && (0..n).contains(&cc) {
                    match before.stone((rr * n + cc) as u16) {
                        Some(s) if s == me => mine += 1,
                        Some(_) => theirs += 1,
                        None => {}
                    }
                }
            }
        }
        let invasion = theirs >= 3 && mine == 0;
        observe("invasion", invasion as u8 as f32);
        if invasion {
            tags.push("Invasion".to_string());
        }
        // A capture was on the board and the search preferred it.
        let could_capture = before.neighbours(best.action_id as u16).any(|nb| best.action_id != PASS as u32 && before.stone(nb) == Some(me.other()) && before.group(nb).liberties == 1);
        if could_capture && !chosen_is_best && caught == 0 {
            tags.push("Missed a capture".to_string());
        }
    }
    let p = chosen.outcome;
    tags.push(format!("Win rate {}", p.label()));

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
    fn played_move_is_always_assessed() {
        let b = Board::new(9);
        let (a, obs) = analyse_move(&b, 0, 0, Limits { max_depth: 300, time_ms: None });
        assert_eq!(a.action_label, "A9");
        assert!(obs.iter().any(|o| o.feature == "aggression"));
    }
}
