//! Analysis event types streamed from AI engines to the UI and stored in match history.

use crate::{GameKind, Seat};
use serde::{Deserialize, Serialize};

/// A search result for one position, always from the point of view of the side to move.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum Evaluation {
    /// Heuristic score in game-specific units (positive = good for side to move).
    Heuristic(i32),
    /// The search proved a win in this many plies.
    ForcedWin { plies: u32 },
    /// The search proved a loss in this many plies.
    ForcedLoss { plies: u32 },
    /// The search covered every remaining move and proved a draw.
    ProvenDraw,
}

impl Evaluation {
    /// Flip to the opponent's point of view.
    pub fn negate(self) -> Self {
        match self {
            Evaluation::Heuristic(s) => Evaluation::Heuristic(-s),
            Evaluation::ForcedWin { plies } => Evaluation::ForcedLoss { plies },
            Evaluation::ForcedLoss { plies } => Evaluation::ForcedWin { plies },
            Evaluation::ProvenDraw => Evaluation::ProvenDraw,
        }
    }

    pub fn is_proven(self) -> bool {
        !matches!(self, Evaluation::Heuristic(_))
    }

    /// Win probability for the side to move. Proven results are exact; heuristic scores go
    /// through a logistic curve with a game-specific `scale` and are labelled as estimates.
    pub fn win_probability(self, scale: f32) -> ConfidenceEstimate {
        let (value, basis) = match self {
            Evaluation::ForcedWin { .. } => (1.0, ConfidenceBasis::Exact),
            Evaluation::ForcedLoss { .. } => (0.0, ConfidenceBasis::Exact),
            Evaluation::ProvenDraw => (0.5, ConfidenceBasis::Exact),
            Evaluation::Heuristic(s) => (
                1.0 / (1.0 + (-(s as f32) / scale).exp()),
                ConfidenceBasis::HeuristicEstimate,
            ),
        };
        ConfidenceEstimate {
            kind: ConfidenceKind::OutcomeProbability,
            value,
            basis,
        }
    }

    pub fn label(self) -> String {
        match self {
            Evaluation::Heuristic(s) => format!("{:+.2}", s as f32 / 100.0),
            Evaluation::ForcedWin { plies } => format!("Win in {}", plies.div_ceil(2)),
            Evaluation::ForcedLoss { plies } => format!("Loss in {}", plies.div_ceil(2)),
            Evaluation::ProvenDraw => "Draw".into(),
        }
    }
}

/// The four kinds of confidence the spec requires to be kept apart.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ConfidenceKind {
    /// Confidence that an action is close to optimal.
    MoveQuality,
    /// Predicted probability of an outcome (e.g. winning).
    OutcomeProbability,
    /// Confidence that the human will respond a particular way.
    BehaviouralPrediction,
    /// Certainty in an inferred player characteristic.
    Profile,
}

/// Where a number comes from, so the UI never presents a heuristic as a calibrated probability.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum ConfidenceBasis {
    /// Proven by exhaustive search.
    Exact,
    /// Deterministic search: report depth and how many iterations the choice survived.
    SearchStability { depth: u32, stable_iterations: u32 },
    /// Uncalibrated heuristic mapping; must be shown as an estimate.
    HeuristicEstimate,
    /// Calibrated from this many recorded samples.
    Calibrated { samples: u32 },
    /// Not enough observations to say anything.
    InsufficientData { samples: u32, needed: u32 },
    /// Monte Carlo estimate from `samples` random playouts; shown with its 95% Wilson interval.
    Sampled { samples: u32 },
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ConfidenceEstimate {
    pub kind: ConfidenceKind,
    /// 0..=1. Meaningless when `basis` is `SearchStability` or `InsufficientData`.
    pub value: f32,
    pub basis: ConfidenceBasis,
}

impl ConfidenceEstimate {
    pub fn label(&self) -> String {
        match self.basis {
            ConfidenceBasis::Exact if self.kind == ConfidenceKind::MoveQuality => {
                "proven by search".into()
            }
            ConfidenceBasis::Exact => format!("{:.0}% (proven)", self.value * 100.0),
            ConfidenceBasis::HeuristicEstimate => format!("~{:.0}% (estimate)", self.value * 100.0),
            ConfidenceBasis::Calibrated { samples } => {
                format!("{:.0}% (n={samples})", self.value * 100.0)
            }
            ConfidenceBasis::SearchStability {
                depth,
                stable_iterations,
            } => {
                format!("depth {depth}, stable {stable_iterations} it.")
            }
            ConfidenceBasis::InsufficientData { samples, needed } => {
                format!("insufficient data ({samples}/{needed})")
            }
            ConfidenceBasis::Sampled { samples } => {
                // Wilson 95% interval: stays honest at 0% and 100% with few samples.
                let (p, n, z) = (self.value.clamp(0.0, 1.0), samples.max(1) as f32, 1.96f32);
                let centre = (p + z * z / (2.0 * n)) / (1.0 + z * z / n);
                let half = z * (p * (1.0 - p) / n + z * z / (4.0 * n * n)).sqrt() / (1.0 + z * z / n);
                let (lo, hi) = ((centre - half).max(0.0), (centre + half).min(1.0));
                format!("{:.0}% ({:.0}-{:.0}, n={samples})", p * 100.0, lo * 100.0, hi * 100.0)
            }
        }
    }
}

/// One action the engine considered.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CandidateAction {
    pub action_id: u32,
    pub label: String,
    /// Evaluation after this action, from the acting side's point of view.
    pub evaluation: Evaluation,
    pub outcome: ConfidenceEstimate,
    /// Standard strategic score (search value) in game units.
    pub standard_score: i32,
    /// Extra value contributed by opponent modelling. Always 0 until the player model exists;
    /// kept separate so the UI can show both parts honestly.
    pub opponent_model_bonus: i32,
    /// Principal variation starting with this action.
    pub principal_variation: Vec<String>,
    /// The opponent reply the search expects (best-response assumption, not a behavioural model).
    pub predicted_reply: Option<String>,
}

/// Incremental search report, sent repeatedly while the engine thinks.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SearchProgress {
    pub depth: u32,
    pub max_depth: u32,
    pub nodes: u64,
    pub elapsed_ms: u64,
    /// Root actions fully evaluated at the current depth.
    pub candidates_evaluated: u32,
    pub candidates_total: u32,
    /// Best-first ranking from the deepest completed iteration.
    pub ranked: Vec<CandidateAction>,
    /// How many consecutive completed iterations kept the same best action.
    pub stable_iterations: u32,
    pub finished: bool,
}

impl SearchProgress {
    pub fn move_quality_confidence(&self) -> ConfidenceEstimate {
        let proven = self
            .ranked
            .first()
            .is_some_and(|c| c.evaluation.is_proven());
        ConfidenceEstimate {
            kind: ConfidenceKind::MoveQuality,
            value: 0.0,
            basis: if proven {
                ConfidenceBasis::Exact
            } else {
                ConfidenceBasis::SearchStability {
                    depth: self.depth,
                    stable_iterations: self.stable_iterations,
                }
            },
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum MoveClass {
    Brilliant,
    Great,
    Best,
    Excellent,
    Good,
    Inaccuracy,
    Mistake,
    Blunder,
}

impl MoveClass {
    pub const ALL: [MoveClass; 8] = [
        MoveClass::Brilliant,
        MoveClass::Great,
        MoveClass::Best,
        MoveClass::Excellent,
        MoveClass::Good,
        MoveClass::Inaccuracy,
        MoveClass::Mistake,
        MoveClass::Blunder,
    ];

    pub fn name(self) -> &'static str {
        match self {
            MoveClass::Brilliant => "Brilliant",
            MoveClass::Great => "Great",
            MoveClass::Best => "Best",
            MoveClass::Excellent => "Excellent",
            MoveClass::Good => "Good",
            MoveClass::Inaccuracy => "Inaccuracy",
            MoveClass::Mistake => "Mistake",
            MoveClass::Blunder => "Blunder",
        }
    }
}

/// Human-readable reasons built only from recorded numbers.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct DecisionExplanation {
    pub summary: String,
    pub factors: Vec<String>,
}

/// Full assessment of one completed move.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MoveAnalysis {
    pub ply: u32,
    pub mover: Seat,
    pub action_label: String,
    pub class: MoveClass,
    pub chosen: Evaluation,
    pub best: Evaluation,
    pub best_label: String,
    /// Win-probability points lost versus the best alternative (0..=1).
    pub loss: f32,
    pub win_prob_before: ConfidenceEstimate,
    pub win_prob_after: ConfidenceEstimate,
    pub analysis_depth: u32,
    pub alternatives: Vec<CandidateAction>,
    pub tags: Vec<String>,
    pub decision_time_ms: u64,
    pub explanation: DecisionExplanation,
}

/// One game-specific behavioural fact extracted from a move.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BehaviouralObservation {
    pub game: GameKind,
    pub ply: u32,
    pub feature: String,
    pub value: f32,
}

/// Inputs to the shared classifier. All evaluations are from the mover's point of view.
#[derive(Clone, Copy, Debug)]
pub struct ClassifyInput {
    pub chosen: Evaluation,
    pub best: Evaluation,
    /// Best evaluation among actions other than the best one, if any exist.
    pub second_best: Option<Evaluation>,
    pub chosen_is_best: bool,
    /// Immediate win, or the only move that stops an immediate loss: never "Brilliant".
    pub obvious: bool,
    /// Logistic scale converting heuristic scores to win probability.
    pub scale: f32,
}

/// Classify a move from the gap between the chosen action and the strongest alternative,
/// measured in win-probability points. Returns the class and the loss.
pub fn classify(i: ClassifyInput) -> (MoveClass, f32) {
    let p = |e: Evaluation| e.win_probability(i.scale).value;
    let loss = (p(i.best) - p(i.chosen)).max(0.0);
    // A thrown-away proven win or a walk into a proven loss is always a blunder.
    let threw_win = matches!(i.best, Evaluation::ForcedWin { .. })
        && !matches!(i.chosen, Evaluation::ForcedWin { .. });
    let into_loss = matches!(i.chosen, Evaluation::ForcedLoss { .. })
        && !matches!(i.best, Evaluation::ForcedLoss { .. });
    if threw_win || into_loss {
        return (MoveClass::Blunder, loss);
    }
    if i.chosen_is_best || loss < 0.005 {
        // Gap to the runner-up says how hard the best move was to find.
        let gap = i.second_best.map_or(0.0, |s| (p(i.best) - p(s)).max(0.0));
        let class = if !i.obvious && gap >= 0.30 {
            MoveClass::Brilliant
        } else if !i.obvious && gap >= 0.12 {
            MoveClass::Great
        } else {
            MoveClass::Best
        };
        return (class, loss);
    }
    let class = match loss {
        l if l < 0.02 => MoveClass::Excellent,
        l if l < 0.05 => MoveClass::Good,
        l if l < 0.10 => MoveClass::Inaccuracy,
        l if l < 0.20 => MoveClass::Mistake,
        _ => MoveClass::Blunder,
    };
    (class, loss)
}

/// Plain-language explanation built only from search results and computed tags.
pub fn explain(
    class: MoveClass,
    loss: f32,
    chosen: &CandidateAction,
    best: &CandidateAction,
    runner_up: Option<&CandidateAction>,
    depth: u32,
    tags: &[String],
) -> DecisionExplanation {
    use MoveClass::*;
    let summary = match class {
        Brilliant | Great | Best => format!(
            "{} matched the engine's top choice at depth {depth} ({}).",
            chosen.label,
            chosen.evaluation.label()
        ),
        _ => format!(
            "{} lost {:.0} win-probability points; {} was stronger ({} vs {}).",
            chosen.label,
            loss * 100.0,
            best.label,
            best.evaluation.label(),
            chosen.evaluation.label()
        ),
    };
    let mut factors = Vec::new();
    if matches!(class, Brilliant | Great)
        && let Some(r) = runner_up
    {
        factors.push(format!(
            "Next best was {} at {} ({}): the move was hard to find.",
            r.label,
            r.evaluation.label(),
            r.outcome.label()
        ));
    }
    factors.push(format!(
        "Win probability: best line {}, chosen line {}.",
        best.outcome.label(),
        chosen.outcome.label()
    ));
    if chosen.principal_variation.len() > 1 {
        factors.push(format!(
            "Expected continuation: {}",
            chosen.principal_variation.join(" > ")
        ));
    }
    factors.extend(tags.iter().cloned());
    DecisionExplanation { summary, factors }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn input(chosen: Evaluation, best: Evaluation, second: Option<Evaluation>) -> ClassifyInput {
        ClassifyInput {
            chosen,
            best,
            second_best: second,
            chosen_is_best: chosen == best,
            obvious: false,
            scale: 200.0,
        }
    }

    #[test]
    fn missing_a_forced_win_is_a_blunder() {
        let (c, _) = classify(input(
            Evaluation::Heuristic(300),
            Evaluation::ForcedWin { plies: 3 },
            Some(Evaluation::Heuristic(300)),
        ));
        assert_eq!(c, MoveClass::Blunder);
    }

    #[test]
    fn only_move_is_brilliant_unless_obvious() {
        let best = Evaluation::Heuristic(0);
        let second = Some(Evaluation::ForcedLoss { plies: 4 });
        assert_eq!(classify(input(best, best, second)).0, MoveClass::Brilliant);
        let mut obvious = input(best, best, second);
        obvious.obvious = true;
        assert_eq!(classify(obvious).0, MoveClass::Best);
    }

    #[test]
    fn loss_thresholds_are_monotonic() {
        let best = Evaluation::Heuristic(0);
        let mut last = MoveClass::Best;
        for s in (0..800).step_by(10) {
            let (c, _) = classify(input(Evaluation::Heuristic(-s), best, None));
            assert!(c >= last, "class got better as loss grew");
            last = c;
        }
        assert_eq!(last, MoveClass::Blunder);
    }

    #[test]
    fn heuristic_probability_is_labelled_estimate() {
        let p = Evaluation::Heuristic(0).win_probability(200.0);
        assert!((p.value - 0.5).abs() < 1e-6);
        assert_eq!(p.basis, ConfidenceBasis::HeuristicEstimate);
        assert_eq!(
            Evaluation::ForcedWin { plies: 1 }
                .win_probability(1.0)
                .basis,
            ConfidenceBasis::Exact
        );
    }
}

#[cfg(test)]
mod sampled_tests {
    use super::*;

    #[test]
    fn sampled_label_has_interval() {
        let c = ConfidenceEstimate { kind: ConfidenceKind::OutcomeProbability, value: 1.0, basis: ConfidenceBasis::Sampled { samples: 98 } };
        assert_eq!(c.label(), "100% (96-100, n=98)");
    }
}
