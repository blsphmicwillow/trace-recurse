//! Shot analysis: every shot (human or AI) is compared with the best shot the planner
//! finds from the same position, both judged under the same noise model
//! (`ai::ANALYSIS_PARAMS`). The classification comes from the expected-value gap.
//! shortcut: the value scale is the planner's heuristic score (100 per pot, ±1000 for the
//! game, -120 per foul), not a calibrated win probability.

use crate::ai::{ANALYSIS_PARAMS, ANALYSIS_TRIALS, AiParams, Plan, Rng, evaluate, plan};
use crate::*;
use game_core::analysis::MoveClass;

#[derive(Clone, Debug, PartialEq)]
pub struct ShotReport {
    pub class: MoveClass,
    /// Expected value of the shot as played (intended aim, judged with noise).
    pub value: f32,
    pub best_value: f32,
    pub best_label: String,
    pub best_success: f32,
    /// Success rate of the shot as aimed.
    pub success: f32,
    pub cut_deg: Option<f32>,
    pub summary: String,
}

pub fn classify(loss: f32, better_than_engine: bool) -> MoveClass {
    if better_than_engine {
        return MoveClass::Great;
    }
    match loss {
        l if l <= 5.0 => MoveClass::Best,
        l if l <= 30.0 => MoveClass::Excellent,
        l if l <= 70.0 => MoveClass::Good,
        l if l <= 130.0 => MoveClass::Inaccuracy,
        l if l <= 250.0 => MoveClass::Mistake,
        _ => MoveClass::Blunder,
    }
}

/// Analyse `shot` (with optional cue placement) from position `before`.
pub fn analyse_shot(before: &Game, place: Option<V2>, shot: Shot, result: &ShotResult) -> (ShotReport, Plan) {
    let reference = plan(before, &ANALYSIS_PARAMS, 0xA11CE, |_| {});
    let mut base = before.clone();
    if let Some(p) = place {
        base.place_cue(p);
    }
    base.ball_in_hand = false;
    // Common random numbers: both shots see the same aim errors, so equal shots score equally.
    let judge = AiParams { trials: ANALYSIS_TRIALS, ..ANALYSIS_PARAMS };
    let (value, success) = evaluate(&base, None, shot, &judge, &mut Rng::new(0xBEEF));
    let mut ref_base = before.clone();
    if let Some(p) = reference.place {
        ref_base.place_cue(p);
    }
    ref_base.ball_in_hand = false;
    let (best_value, best_success) = evaluate(&ref_base, None, reference.best.shot, &judge, &mut Rng::new(0xBEEF));
    let best = &reference.best;
    let loss = best_value - value;
    let class = classify(loss, value > best_value + 25.0);
    // Cut angle of the shot as aimed, if it lines up with a pot.
    let cut = crate::ai::pot_lines(&base)
        .into_iter()
        .filter(|&(_, _, a, _, _)| (a - shot.angle).abs() < 0.6f32.to_radians())
        .map(|(_, _, _, c, _)| c)
        .reduce(f32::min);
    let outcome = &result.summary;
    let summary = if loss <= 5.0 {
        format!("{outcome} Matches the planner's choice ({} at {:.0}% success).", best.label, best_success * 100.0)
    } else {
        format!(
            "{outcome} As aimed it succeeds {:.0}% of the time; best was {} at {:.0}% (value {:.0} vs {:.0}).",
            success * 100.0,
            best.label,
            best_success * 100.0,
            value,
            best_value
        )
    };
    (ShotReport { class, value, best_value, best_label: best.label.clone(), best_success, success, cut_deg: cut, summary }, reference)
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct PlayerShots {
    pub shots: u32,
    pub pots: u32,
    /// Shots that potted at least one own ball.
    pub potting_shots: u32,
    pub fouls: u32,
    pub cuts: Vec<f32>,
    pub success_expected: Vec<f32>,
    pub classes: Vec<MoveClass>,
}

impl PlayerShots {
    pub fn record(&mut self, r: &ShotResult, rep: &ShotReport) {
        self.shots += 1;
        self.pots += r.own_pocketed;
        if r.own_pocketed > 0 && r.fouls.is_empty() {
            self.potting_shots += 1;
        }
        if !r.fouls.is_empty() {
            self.fouls += 1;
        }
        if let Some(c) = rep.cut_deg {
            self.cuts.push(c);
        }
        self.success_expected.push(rep.success);
        self.classes.push(rep.class);
    }
    pub fn pot_rate(&self) -> Option<f32> {
        (self.shots > 0).then(|| self.potting_shots as f32 / self.shots as f32)
    }
    pub fn avg_cut(&self) -> Option<f32> {
        (!self.cuts.is_empty()).then(|| self.cuts.iter().sum::<f32>() / self.cuts.len() as f32)
    }
    /// Average simulated success chance of the shots chosen (shot difficulty).
    pub fn avg_expected(&self) -> Option<f32> {
        (!self.success_expected.is_empty()).then(|| self.success_expected.iter().sum::<f32>() / self.success_expected.len() as f32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classification_bands() {
        assert_eq!(classify(0.0, false), MoveClass::Best);
        assert_eq!(classify(50.0, false), MoveClass::Good);
        assert_eq!(classify(400.0, false), MoveClass::Blunder);
        assert_eq!(classify(0.0, true), MoveClass::Great);
    }

    #[test]
    fn engine_shot_is_best_and_a_miss_is_worse() {
        let mut g = Game::new(0);
        g.is_break = false;
        for b in g.table.balls.iter_mut().skip(1) {
            b.on_table = false;
        }
        g.table.balls[2] = Ball { pos: v2(HALF_W - 120.0, HALF_H - 120.0), vel: V2::default(), on_table: true };
        g.table.balls[0].pos = v2(0.0, 0.0);
        let reference = plan(&g, &ANALYSIS_PARAMS, 0xA11CE, |_| {});
        let (_, r) = g.simulate(None, reference.best.shot);
        let (good, _) = analyse_shot(&g, None, reference.best.shot, &r);
        assert!(matches!(good.class, MoveClass::Best | MoveClass::Excellent | MoveClass::Great), "{good:?}");
        let away = Shot { angle: reference.best.shot.angle + std::f32::consts::PI, power: 0.5, spin: 0.0 };
        let (_, r) = g.simulate(None, away);
        let (bad, _) = analyse_shot(&g, None, away, &r);
        assert!(bad.value < good.value);
        assert!(matches!(bad.class, MoveClass::Mistake | MoveClass::Blunder | MoveClass::Inaccuracy), "{bad:?}");
    }
}
