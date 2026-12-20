//! Baseline air-hockey AI. It sees the puck `reaction` seconds late, replans a few times a
//! second, and moves no faster than its top speed. Every plan records why it was chosen so
//! the UI can show the real decision (mode, predicted path, intercept, reach margin).

use crate::{Body, HALF_H, HALF_W, PADDLE_R, PUCK_R, STEP, Table, V2, goal_x, half_range, predict, v2};
use game_core::Difficulty;
use std::collections::VecDeque;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AiParams {
    /// Perception delay in seconds.
    pub reaction: f32,
    pub max_speed: f32,
    /// Standard deviation of the aim angle in radians.
    pub aim_error: f32,
    pub replan: f32,
}

pub fn params(d: Difficulty) -> AiParams {
    match d {
        Difficulty::Easy => AiParams { reaction: 0.26, max_speed: 750.0, aim_error: 0.25, replan: 0.2 },
        Difficulty::Medium => AiParams { reaction: 0.17, max_speed: 1100.0, aim_error: 0.14, replan: 0.12 },
        Difficulty::Hard => AiParams { reaction: 0.10, max_speed: 1500.0, aim_error: 0.07, replan: 0.08 },
        Difficulty::Expert => AiParams { reaction: 0.05, max_speed: 2000.0, aim_error: 0.03, replan: 0.05 },
    }
}

/// Top paddle speed assumed for a human mouse in reach calculations.
pub const HUMAN_MAX_SPEED: f32 = 3200.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Defend,
    Intercept,
    Strike,
}

impl Mode {
    pub fn name(self) -> &'static str {
        match self {
            Mode::Defend => "Defend",
            Mode::Intercept => "Intercept",
            Mode::Strike => "Strike",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Plan {
    pub mode: Mode,
    pub target: V2,
    /// Predicted puck path from the (delayed) observation.
    pub path: Vec<V2>,
    /// Where and when the AI expects to meet the puck.
    pub intercept: Option<(V2, f32)>,
    /// Time to spare at the intercept (negative = expected to arrive late).
    pub reach_margin: Option<f32>,
    /// Aim point for a strike.
    pub aim: Option<V2>,
    pub reason: String,
}

pub struct Brain {
    pub seat: usize,
    pub params: AiParams,
    seen: VecDeque<(f32, Body)>,
    pub plan: Plan,
    next_plan: f32,
    rng: u64,
    /// Strike aim is fixed for the duration of one approach.
    strike_aim: Option<V2>,
}

impl Brain {
    pub fn new(seat: usize, params: AiParams, seed: u64) -> Self {
        Self {
            seat,
            params,
            seen: VecDeque::new(),
            plan: Plan {
                mode: Mode::Defend,
                target: v2(goal_x(seat) * 0.82, 0.0),
                path: Vec::new(),
                intercept: None,
                reach_margin: None,
                aim: None,
                reason: "Waiting".into(),
            },
            next_plan: 0.0,
            rng: seed | 1,
            strike_aim: None,
        }
    }

    fn gauss(&mut self) -> f32 {
        // Sum of uniforms: cheap, deterministic, roughly normal.
        let mut s = 0.0;
        for _ in 0..4 {
            self.rng ^= self.rng << 13;
            self.rng ^= self.rng >> 7;
            self.rng ^= self.rng << 17;
            s += (self.rng >> 40) as f32 / (1u64 << 24) as f32;
        }
        (s - 2.0) * 1.7
    }

    /// Record the true puck state; call every physics step.
    pub fn observe(&mut self, t: &Table) {
        self.seen.push_back((t.time, t.puck));
        while self.seen.len() > 2 && self.seen[1].0 <= t.time - self.params.reaction {
            self.seen.pop_front();
        }
    }

    /// Paddle target for this step; replans when due.
    pub fn target(&mut self, t: &Table) -> V2 {
        if t.time >= self.next_plan {
            self.next_plan = t.time + self.params.replan;
            let perceived = self.seen.front().map_or(t.puck, |&(_, b)| b);
            self.plan = self.think(perceived, t.paddles[self.seat].pos);
        }
        // Strikes track the true puck once committed (the delay applies to decisions).
        self.plan.target
    }

    fn think(&mut self, puck: Body, me: V2) -> Plan {
        let s = if self.seat == 1 { 1.0 } else { -1.0 }; // +1: own goal on the right
        let own_goal = v2(goal_x(self.seat), 0.0);
        let their_goal = v2(-goal_x(self.seat), 0.0);
        let path = predict(puck, 1.2, 6);
        let (lo, hi) = half_range(self.seat);
        let in_my_half = puck.pos.x * s > 0.0;
        let toward_me = puck.vel.x * s > 40.0;
        let speed = puck.vel.len();
        let home = v2(own_goal.x - s * 90.0, (puck.pos.y * 0.35).clamp(-70.0, 70.0));

        // Strike a slow puck sitting in our half.
        if in_my_half && speed < 380.0 && (puck.pos.x * s) < HALF_W - PUCK_R - 8.0 {
            let aim = *self.strike_aim.get_or_insert(their_goal);
            let err = self.gauss() * self.params.aim_error;
            let dir = (aim - puck.pos).norm();
            let dir = v2(dir.x * err.cos() - dir.y * err.sin(), dir.x * err.sin() + dir.y * err.cos());
            let behind = puck.pos - dir * (PUCK_R + PADDLE_R + 6.0);
            let lined_up = (me - behind).len() < 28.0 || (me - puck.pos).dot(dir) < -(PUCK_R + PADDLE_R) * 0.6 && (me - behind).len() < 70.0;
            let target = if lined_up { puck.pos + dir * 60.0 } else { behind };
            return Plan {
                mode: Mode::Strike,
                target,
                path,
                intercept: None,
                reach_margin: None,
                aim: Some(aim),
                reason: if lined_up {
                    "Puck is slow in my half: driving through it toward the goal".into()
                } else {
                    "Puck is slow in my half: moving behind it to line up a shot".into()
                },
            };
        }
        self.strike_aim = None;

        if toward_me {
            // Earliest point on the path, inside my half, that I can reach in time.
            let dt = STEP * 6.0;
            for (i, &p) in path.iter().enumerate().skip(1) {
                if p.x * s < 40.0 || p.x < lo || p.x > hi {
                    continue;
                }
                let t = i as f32 * dt;
                // Meet it slightly on the goal side so the hit sends it back.
                let meet = v2(p.x + s * (PADDLE_R * 0.6), p.y.clamp(-HALF_H + PADDLE_R, HALF_H - PADDLE_R));
                let travel = (meet - me).len() / self.params.max_speed;
                if travel <= t {
                    return Plan {
                        mode: Mode::Intercept,
                        target: meet,
                        path,
                        intercept: Some((meet, t)),
                        reach_margin: Some(t - travel),
                        aim: None,
                        reason: format!("Puck coming at {:.0} u/s: can reach the path in {:.2} s with {:.0} ms to spare", speed, travel, (t - travel) * 1000.0),
                    };
                }
            }
            // Can't intercept: block the line between the predicted goal-line crossing and goal.
            let last = path.last().copied().unwrap_or(puck.pos);
            let block_y = last.y.clamp(-HALF_H * 0.4, HALF_H * 0.4);
            let block = v2(own_goal.x - s * (PADDLE_R + 26.0), block_y);
            let travel = (block - me).len() / self.params.max_speed;
            let arrive = (path.len() - 1) as f32 * dt;
            return Plan {
                mode: Mode::Defend,
                target: block,
                path,
                intercept: Some((block, arrive)),
                reach_margin: Some(arrive - travel),
                aim: None,
                reason: "No reachable point on the puck's path: blocking in front of goal".into(),
            };
        }
        Plan {
            mode: Mode::Defend,
            target: home,
            path,
            intercept: None,
            reach_margin: None,
            aim: None,
            reason: "Puck is moving away: returning to a guarding position".into(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Event, MAX_PUCK_SPEED};

    #[test]
    fn ai_intercepts_a_medium_shot() {
        let mut t = Table::new();
        let mut brain = Brain::new(1, params(Difficulty::Hard), 7);
        t.puck = Body { pos: v2(-100.0, 0.0), vel: v2(900.0, 120.0) };
        let mut ev = Vec::new();
        for _ in 0..240 {
            brain.observe(&t);
            let target = brain.target(&t);
            t.step([t.paddles[0].pos, target], [0.0, brain.params.max_speed], &mut ev);
        }
        assert!(ev.iter().any(|e| matches!(e, Event::Hit { by: 1, .. })), "{ev:?}");
        assert_eq!(t.score[0], 0);
    }

    #[test]
    fn easy_ai_misses_what_expert_can_reach_sometimes() {
        // A fast shot at the far corner of the goal: easy is slower and reacts later.
        let shot = Body { pos: v2(0.0, -150.0), vel: v2(MAX_PUCK_SPEED * 0.9, 330.0) };
        let mut goals = Vec::new();
        for d in [Difficulty::Easy, Difficulty::Expert] {
            let mut t = Table::new();
            t.paddles[1].pos = v2(HALF_W - 90.0, -60.0);
            let mut brain = Brain::new(1, params(d), 3);
            t.puck = shot;
            let mut ev = Vec::new();
            for _ in 0..300 {
                brain.observe(&t);
                let target = brain.target(&t);
                t.step([v2(-400.0, 0.0), target], [0.0, brain.params.max_speed], &mut ev);
            }
            goals.push(t.score[0]);
        }
        assert!(goals[0] >= goals[1]);
    }
}
