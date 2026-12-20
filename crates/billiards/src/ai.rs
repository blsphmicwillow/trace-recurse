//! Shot-simulation AI. It lists geometric pot candidates (ghost-ball aiming at each
//! legal ball into each pocket with clear paths), tries several powers and spins, and
//! plays each one out with the real physics under its own execution noise. The value of
//! a shot is the average outcome over those noisy trials, so "success" percentages are
//! measured frequencies from simulation, not guesses.

use crate::*;
use game_core::Difficulty;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AiParams {
    /// Standard deviation of the strike angle, degrees.
    pub angle_noise_deg: f32,
    /// Relative standard deviation of power.
    pub power_noise: f32,
    /// Noisy trials per candidate.
    pub trials: u32,
    pub use_spin: bool,
}

pub fn params(d: Difficulty) -> AiParams {
    match d {
        Difficulty::Easy => AiParams { angle_noise_deg: 1.6, power_noise: 0.06, trials: 2, use_spin: false },
        Difficulty::Medium => AiParams { angle_noise_deg: 0.8, power_noise: 0.04, trials: 3, use_spin: false },
        Difficulty::Hard => AiParams { angle_noise_deg: 0.35, power_noise: 0.025, trials: 4, use_spin: true },
        Difficulty::Expert => AiParams { angle_noise_deg: 0.15, power_noise: 0.015, trials: 5, use_spin: true },
    }
}

/// Noise model used to judge everyone's shots in analysis (a strong club player).
pub const ANALYSIS_PARAMS: AiParams = AiParams { angle_noise_deg: 0.4, power_noise: 0.03, trials: 4, use_spin: true };
/// Trials used when comparing a played shot with the best one (same random draws for both).
pub const ANALYSIS_TRIALS: u32 = 10;

#[derive(Clone, Debug, PartialEq)]
pub struct Candidate {
    pub shot: Shot,
    pub target: Option<usize>,
    pub pocket: Option<usize>,
    pub cut_deg: f32,
    /// Fraction of trials that potted a legal ball without a foul.
    pub success: f32,
    /// Average outcome score over trials.
    pub value: f32,
    pub label: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Plan {
    pub place: Option<V2>,
    pub best: Candidate,
    /// Best-first.
    pub candidates: Vec<Candidate>,
    pub simulations: u32,
    pub elapsed_ms: u64,
    pub reason: String,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Progress {
    pub evaluated: u32,
    pub total: u32,
    pub best_value: f32,
}

/// Small deterministic RNG (xorshift + Box-Muller) so plans are reproducible per seed.
#[derive(Clone, Debug)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed.max(1))
    }
    pub fn uniform(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 40) as f32 + 0.5) / (1u64 << 24) as f32
    }
    pub fn gauss(&mut self) -> f32 {
        let (u, v) = (self.uniform(), self.uniform());
        (-2.0 * u.ln()).sqrt() * (std::f32::consts::TAU * v).cos()
    }
}

/// Apply execution noise to an intended shot.
pub fn execute(shot: Shot, p: &AiParams, rng: &mut Rng) -> Shot {
    Shot {
        angle: shot.angle + (p.angle_noise_deg * rng.gauss()).to_radians(),
        power: (shot.power * (1.0 + p.power_noise * rng.gauss())).clamp(0.02, 1.0),
        spin: shot.spin,
    }
}

fn path_clear(t: &Table, from: V2, to: V2, ignore: &[usize]) -> bool {
    let d = to - from;
    let len = d.len();
    if len < 1e-3 {
        return true;
    }
    let dir = d * (1.0 / len);
    t.balls.iter().enumerate().all(|(i, b)| {
        if !b.on_table || ignore.contains(&i) {
            return true;
        }
        let rel = b.pos - from;
        let along = rel.dot(dir).clamp(0.0, len);
        (rel - dir * along).len() > 2.0 * BALL_R - 0.5
    })
}

/// Geometric pot options from the current cue position: (target, pocket, aim angle, cut°, distance).
pub fn pot_lines(g: &Game) -> Vec<(usize, usize, f32, f32, f32)> {
    let t = &g.table;
    let cue = t.balls[0].pos;
    let mut out = Vec::new();
    for b in g.legal_targets() {
        let ball = t.balls[b].pos;
        for (p, &pocket) in POCKETS.iter().enumerate() {
            let to_pocket = (pocket - ball).norm();
            // Side pockets only accept fairly square approaches.
            if (p == 1 || p == 4) && to_pocket.y.abs() < 0.55 {
                continue;
            }
            let ghost = ball - to_pocket * (2.0 * BALL_R);
            let aim = (ghost - cue).norm();
            let cut = aim.dot(to_pocket).clamp(-1.0, 1.0).acos().to_degrees();
            if cut > 78.0 || !path_clear(t, cue, ghost, &[0, b]) || !path_clear(t, ball, pocket, &[0, b]) {
                continue;
            }
            out.push((b, p, angle_to(cue, ghost), cut, (ghost - cue).len() + (pocket - ball).len()));
        }
    }
    out
}

/// Score one played-out shot from the shooter's point of view.
fn outcome_value(after: &Game, r: &ShotResult, shooter: usize) -> f32 {
    match r.winner {
        Some(w) if w == shooter => return 1000.0,
        Some(_) => return -1000.0,
        None => {}
    }
    let mut v = 100.0 * r.own_pocketed as f32;
    if !r.fouls.is_empty() {
        v -= 120.0;
    }
    if r.keeps_turn {
        // Position: how many pots the shooter will have next.
        v += 40.0 + 8.0 * (pot_lines(after).len() as f32).min(6.0);
    } else {
        // Leave: fewer options for the opponent is better (ball in hand is a gift).
        let opp = if after.ball_in_hand { 6.0 } else { (pot_lines(after).len() as f32).min(6.0) };
        v -= 6.0 * opp;
    }
    v
}

/// Average outcome of `shot` over noisy trials; returns (value, success rate).
pub fn evaluate(g: &Game, place: Option<V2>, shot: Shot, p: &AiParams, rng: &mut Rng) -> (f32, f32) {
    let shooter = g.turn;
    let (mut total, mut good) = (0.0, 0);
    for _ in 0..p.trials.max(1) {
        let (after, r) = g.simulate(place, execute(shot, p, rng));
        total += outcome_value(&after, &r, shooter);
        if r.fouls.is_empty() && (r.own_pocketed > 0 || r.winner == Some(shooter)) {
            good += 1;
        }
    }
    let n = p.trials.max(1) as f32;
    (total / n, good as f32 / n)
}

/// Choose where to put the cue ball with ball in hand: the spot with the easiest pot.
pub fn choose_placement(g: &Game) -> Option<V2> {
    let mut best: Option<(f32, V2)> = None;
    let mut fallback = None;
    for ix in 0..15 {
        for iy in 0..7 {
            let p = v2(-HALF_W + 40.0 + ix as f32 * 65.0, -HALF_H + 35.0 + iy as f32 * 72.0);
            if !g.table.can_place_cue(p) {
                continue;
            }
            fallback.get_or_insert(p);
            let mut trial = g.clone();
            trial.table.balls[0].pos = p;
            trial.table.balls[0].on_table = true;
            // Prefer straight, short pots.
            if let Some(score) = pot_lines(&trial).iter().map(|&(_, _, _, cut, dist)| cut + dist * 0.05).reduce(f32::min)
                && best.is_none_or(|(s, _)| score < s)
            {
                best = Some((score, p));
            }
        }
    }
    best.map(|(_, p)| p).or(fallback)
}

/// Plan a shot for the player to move. `progress` is called after each candidate.
pub fn plan(g: &Game, p: &AiParams, seed: u64, mut progress: impl FnMut(Progress)) -> Plan {
    let started = std::time::Instant::now();
    let mut rng = Rng::new(seed);
    let place = if g.ball_in_hand { choose_placement(g) } else { None };
    let mut base = g.clone();
    if let Some(pos) = place {
        base.place_cue(pos);
    }
    base.ball_in_hand = false;
    let cue = base.table.balls[0].pos;

    // Candidate shots.
    // (shot, target, pocket, cut°, label)
    #[allow(clippy::type_complexity)]
    let mut shots: Vec<(Shot, Option<usize>, Option<usize>, f32, String)> = Vec::new();
    if g.is_break {
        for (dy, power) in [(0.0, 1.0), (3.0, 1.0), (-3.0, 0.95)] {
            let shot = Shot { angle: angle_to(cue, FOOT_SPOT + v2(0.0, dy)), power, spin: 0.0 };
            shots.push((shot, Some(1), None, 0.0, "Break: full power into the head ball".into()));
        }
    } else {
        let spins: &[f32] = if p.use_spin { &[-0.6, 0.0, 0.6] } else { &[0.0] };
        for (b, pk, angle, cut, dist) in pot_lines(&base) {
            // Enough pace to reach the pocket from this distance, plus a firmer option.
            let need = ((2.0 * ROLL_DECEL * dist * 1.6).sqrt() / MAX_SHOT_SPEED / (1.0 - cut.to_radians().sin() * 0.5)).clamp(0.18, 0.9);
            for power in [need, (need * 1.5).min(1.0)] {
                for &spin in spins {
                    let english = if spin < 0.0 {
                        ", draw"
                    } else if spin > 0.0 {
                        ", follow"
                    } else {
                        ""
                    };
                    let label = format!("{b} into the {} ({:.0}% power{english})", POCKET_NAMES[pk], power * 100.0);
                    shots.push((Shot { angle, power, spin }, Some(b), Some(pk), cut, label));
                }
            }
        }
        if shots.is_empty() {
            // No pot on: play safe by hitting a legal ball softly.
            for b in g.legal_targets() {
                let ball = base.table.balls[b].pos;
                if path_clear(&base.table, cue, ball, &[0, b]) {
                    for power in [0.3, 0.5] {
                        shots.push((Shot { angle: angle_to(cue, ball), power, spin: 0.0 }, Some(b), None, 0.0, format!("Safety off the {b}")));
                    }
                }
            }
        }
        if shots.is_empty() {
            // Snookered: a firm shot towards the nearest cushion is all that is left.
            for k in 0..8 {
                let angle = k as f32 * std::f32::consts::FRAC_PI_4;
                shots.push((Shot { angle, power: 0.6, spin: 0.0 }, None, None, 0.0, "Escape off a cushion".into()));
            }
        }
    }

    let total = shots.len() as u32;
    let mut candidates = Vec::with_capacity(shots.len());
    let mut sims = 0;
    let mut best_value = f32::NEG_INFINITY;
    for (i, (shot, target, pocket, cut, label)) in shots.into_iter().enumerate() {
        let (value, success) = evaluate(&base, None, shot, p, &mut rng);
        sims += p.trials.max(1);
        best_value = best_value.max(value);
        candidates.push(Candidate { shot, target, pocket, cut_deg: cut, success, value, label });
        progress(Progress { evaluated: i as u32 + 1, total, best_value });
    }
    candidates.sort_by(|a, b| b.value.total_cmp(&a.value));
    let best = candidates[0].clone();
    let reason = if g.is_break {
        "Opening break: maximum pace into the head ball to spread the rack.".to_string()
    } else if best.pocket.is_some() {
        format!(
            "Best of {} shots: {} ({:.0}° cut), potted in {:.0}% of {} simulated attempts with its own aim error.",
            candidates.len(),
            best.label,
            best.cut_deg,
            best.success * 100.0,
            p.trials
        )
    } else {
        format!("No clear pot. Chose \"{}\" to avoid fouling and leave little.", best.label)
    };
    Plan { place, best, candidates, simulations: sims, elapsed_ms: started.elapsed().as_millis() as u64, reason }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lone(ball: V2, cue: V2) -> Game {
        let mut g = Game::new(1);
        g.is_break = false;
        for b in g.table.balls.iter_mut().skip(1) {
            b.on_table = false;
        }
        g.table.balls[1] = Ball { pos: ball, vel: V2::default(), on_table: true };
        g.table.balls[0].pos = cue;
        g
    }

    #[test]
    fn finds_and_pots_a_simple_shot() {
        let g = lone(v2(HALF_W - 120.0, HALF_H - 120.0), v2(0.0, 0.0));
        let plan = plan(&g, &params(Difficulty::Expert), 7, |_| {});
        assert_eq!(plan.best.target, Some(1));
        assert!(plan.best.success >= 0.6, "{plan:?}");
        let (_, r) = g.simulate(None, plan.best.shot);
        assert_eq!(r.pocketed.first(), Some(&1), "{r:?}");
    }

    #[test]
    fn easy_misses_more_than_expert() {
        let g = lone(v2(300.0, -150.0), v2(-300.0, 120.0));
        let mut rng = Rng::new(3);
        let lines = pot_lines(&g);
        assert!(!lines.is_empty());
        let (_, _, angle, _, _) = lines[0];
        let shot = Shot { angle, power: 0.6, spin: 0.0 };
        let mut rate = |d| {
            let p = AiParams { trials: 40, ..params(d) };
            evaluate(&g, None, shot, &p, &mut rng).1
        };
        assert!(rate(Difficulty::Expert) > rate(Difficulty::Easy));
    }

    #[test]
    fn placement_is_legal() {
        let mut g = Game::new(0);
        g.is_break = false;
        g.ball_in_hand = true;
        let p = choose_placement(&g).expect("somewhere to place");
        assert!(g.table.can_place_cue(p));
    }

    #[test]
    fn break_plan_hits_the_rack() {
        let g = Game::new(1);
        let plan = plan(&g, &params(Difficulty::Medium), 1, |_| {});
        let (_, r) = g.simulate(None, plan.best.shot);
        assert!(r.first_hit.is_some());
    }
}
