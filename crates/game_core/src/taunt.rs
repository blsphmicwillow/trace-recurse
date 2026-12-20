//! Taunts the AI says after its own strong moves. Every line quotes numbers from the
//! move's real analysis; nothing is invented. Weak or ordinary moves never taunt.

use crate::analysis::{Evaluation, MoveAnalysis, MoveClass};

/// Facial expression to show with a taunt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mood {
    /// Sunglasses and a smirk: a brilliant move.
    Cool,
    /// Big grin: a great move.
    Grin,
    /// Wink: a forced win is on the board.
    Wink,
    /// Eyes shut laughing: a forced win, alternate phrasing.
    Laugh,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Taunt {
    pub text: String,
    pub mood: Mood,
}

/// Taunt for an AI move, or `None` if the move wasn't strong enough to brag about.
/// `variant` picks among phrasings (pass anything that changes per move, e.g. the ply).
pub fn taunt_for(a: &MoveAnalysis, variant: u32) -> Option<Taunt> {
    let text = taunt_text(a, variant)?;
    let mood = match (a.class, a.chosen) {
        (_, Evaluation::ForcedWin { .. }) if variant.is_multiple_of(2) => Mood::Wink,
        (_, Evaluation::ForcedWin { .. }) => Mood::Laugh,
        (MoveClass::Brilliant, _) => Mood::Cool,
        _ => Mood::Grin,
    };
    Some(Taunt { text, mood })
}

fn taunt_text(a: &MoveAnalysis, variant: u32) -> Option<String> {
    let gap = runner_up_gap(a);
    let pick = |lines: &[String]| lines[variant as usize % lines.len()].clone();
    match (a.class, a.chosen) {
        (
            MoveClass::Best | MoveClass::Great | MoveClass::Brilliant,
            Evaluation::ForcedWin { plies },
        ) => {
            let moves = plies.div_ceil(2);
            Some(pick(&[
                format!(
                    "{}. That's a forced win in {moves}. You can start setting up the rematch.",
                    a.action_label
                ),
                format!("My search says win in {moves}, whatever you do. Prove it wrong."),
                format!(
                    "Forced win in {moves}, found at depth {}. Your move, for what it's worth.",
                    a.analysis_depth
                ),
            ]))
        }
        (MoveClass::Brilliant, _) => Some(pick(&[
            format!(
                "{}! Every other option was at least {:.0} points worse. Only one move worked, and I found it.",
                a.action_label,
                gap * 100.0
            ),
            format!(
                "Brilliant, if I say so myself: the next best move dropped {:.0} win-probability points.",
                gap * 100.0
            ),
            format!(
                "Did you see {} coming? The alternatives were {:.0} points behind.",
                a.action_label,
                gap * 100.0
            ),
        ])),
        (MoveClass::Great, _) => Some(pick(&[
            format!(
                "{} was the only strong move here: {:.0} points clear of the rest.",
                a.action_label,
                gap * 100.0
            ),
            format!(
                "Great move, {:.0} points better than my next idea. Keep up.",
                gap * 100.0
            ),
        ])),
        _ => None,
    }
}

/// Win-probability gap between the best and second-best alternatives (mover's view).
fn runner_up_gap(a: &MoveAnalysis) -> f32 {
    let mut p: Vec<f32> = a.alternatives.iter().map(|c| c.outcome.value).collect();
    p.sort_by(|x, y| y.total_cmp(x));
    match p.as_slice() {
        [best, second, ..] => (best - second).max(0.0),
        _ => 0.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Seat;
    use crate::analysis::*;

    fn analysis(class: MoveClass, chosen: Evaluation, probs: &[f32]) -> MoveAnalysis {
        let cand = |p: f32| CandidateAction {
            action_id: 0,
            label: "x".into(),
            evaluation: chosen,
            outcome: ConfidenceEstimate {
                kind: ConfidenceKind::OutcomeProbability,
                value: p,
                basis: ConfidenceBasis::HeuristicEstimate,
            },
            standard_score: 0,
            opponent_model_bonus: 0,
            principal_variation: vec![],
            predicted_reply: None,
        };
        MoveAnalysis {
            ply: 3,
            mover: Seat::Second,
            action_label: "Col 4".into(),
            class,
            chosen,
            best: chosen,
            best_label: "Col 4".into(),
            loss: 0.0,
            win_prob_before: cand(0.5).outcome,
            win_prob_after: cand(0.5).outcome,
            analysis_depth: 9,
            alternatives: probs.iter().map(|&p| cand(p)).collect(),
            tags: vec![],
            decision_time_ms: 0,
            explanation: DecisionExplanation::default(),
        }
    }

    #[test]
    fn only_strong_moves_taunt_and_quote_real_gap() {
        let a = analysis(
            MoveClass::Brilliant,
            Evaluation::Heuristic(10),
            &[0.6, 0.2, 0.1],
        );
        let t = taunt_for(&a, 1).unwrap();
        assert!(t.text.contains("40"), "{}", t.text);
        assert_eq!(t.mood, Mood::Cool);
        assert!(
            taunt_for(
                &analysis(MoveClass::Good, Evaluation::Heuristic(0), &[0.5, 0.4]),
                0
            )
            .is_none()
        );
        assert!(
            taunt_for(
                &analysis(MoveClass::Best, Evaluation::Heuristic(0), &[0.5, 0.4]),
                0
            )
            .is_none()
        );
        let won = analysis(
            MoveClass::Best,
            Evaluation::ForcedWin { plies: 5 },
            &[1.0, 0.2],
        );
        let t = taunt_for(&won, 0).unwrap();
        assert!(t.text.contains("win in 3"));
        assert_eq!(t.mood, Mood::Wink);
    }
}
