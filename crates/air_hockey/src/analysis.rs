//! Shot, save and goal analysis from physics events. Everything reported is measured from
//! the simulation: no estimates are presented as facts.

use crate::ai::HUMAN_MAX_SPEED;
use crate::{Body, Event, GOAL_HALF, HALF_W, PADDLE_R, Table, V2, heads_into_goal, predict, v2};

#[derive(Clone, Debug, Default, PartialEq)]
pub struct PlayerShots {
    pub hits: u32,
    pub shots_on_target: u32,
    pub goals: u32,
    pub saves: u32,
    /// Opponent shots on target faced.
    pub faced: u32,
    pub shot_speeds: Vec<f32>,
}

impl PlayerShots {
    pub fn avg_shot_speed(&self) -> Option<f32> {
        (!self.shot_speeds.is_empty()).then(|| self.shot_speeds.iter().sum::<f32>() / self.shot_speeds.len() as f32)
    }
    pub fn max_shot_speed(&self) -> Option<f32> {
        self.shot_speeds.iter().copied().reduce(f32::max)
    }
    pub fn save_rate(&self) -> Option<f32> {
        (self.faced > 0).then(|| self.saves as f32 / self.faced as f32)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct LastHit {
    by: usize,
    time: f32,
    puck: Body,
    paddles: [V2; 2],
}

#[derive(Clone, Debug, PartialEq)]
pub struct GoalReport {
    pub scorer: usize,
    pub speed: f32,
    /// Wall bounces between the last hit and the goal.
    pub bounces: u32,
    /// Seconds from the last hit to the goal, when there was a hit.
    pub flight: Option<f32>,
    /// Paddle speed the defender would have needed to reach the crossing point.
    pub needed_speed: Option<f32>,
    pub defender_max_speed: f32,
    pub own_goal: bool,
    pub summary: String,
}

#[derive(Clone, Debug, Default)]
pub struct Tracker {
    pub players: [PlayerShots; 2],
    last_hit: Option<LastHit>,
    /// Shooter of a shot currently heading into the goal.
    pending: Option<usize>,
    bounces: u32,
}

impl Tracker {
    /// Feed events from one step together with the table state after that step.
    pub fn on_events(&mut self, events: &[Event], table: &Table, max_speed: [f32; 2]) -> Option<GoalReport> {
        let mut report = None;
        for e in events {
            match *e {
                Event::Hit { by, speed, .. } => {
                    // Consecutive contact frames of one touch count once.
                    if self.last_hit.is_some_and(|h| h.by == by && table.time - h.time < 0.08) {
                        continue;
                    }
                    if self.pending == Some(1 - by) {
                        self.players[by].saves += 1;
                    }
                    self.pending = None;
                    self.players[by].hits += 1;
                    if heads_into_goal(table.puck, 1 - by, 2.5).is_some() {
                        self.players[by].shots_on_target += 1;
                        self.players[by].shot_speeds.push(speed);
                        self.players[1 - by].faced += 1;
                        self.pending = Some(by);
                    }
                    self.last_hit = Some(LastHit { by, time: table.time, puck: table.puck, paddles: [table.paddles[0].pos, table.paddles[1].pos] });
                    self.bounces = 0;
                }
                Event::Wall { .. } => self.bounces += 1,
                Event::Goal { scorer, speed } => {
                    self.players[scorer].goals += 1;
                    report = Some(self.report(scorer, speed, table.time, max_speed));
                    self.pending = None;
                    self.last_hit = None;
                    self.bounces = 0;
                }
            }
        }
        report
    }

    fn report(&self, scorer: usize, speed: f32, now: f32, max_speed: [f32; 2]) -> GoalReport {
        let defender = 1 - scorer;
        let who = |s: usize| if s == 0 { "You" } else { "The AI" };
        let defender_max_speed = if defender == 0 { HUMAN_MAX_SPEED } else { max_speed[1] };
        let Some(hit) = self.last_hit else {
            return GoalReport {
                scorer,
                speed,
                bounces: self.bounces,
                flight: None,
                needed_speed: None,
                defender_max_speed,
                own_goal: false,
                summary: format!("Goal at {speed:.0} u/s with no paddle contact since the face-off."),
            };
        };
        let own_goal = hit.by == defender;
        let flight = now - hit.time;
        // Where the shot crossed the goal line, from the state right after the hit.
        let path = predict(hit.puck, flight + 0.1, 1);
        let cross = path.last().copied().unwrap_or(hit.puck.pos);
        let s = if defender == 1 { 1.0 } else { -1.0 };
        let block = v2(s * (HALF_W - PADDLE_R), cross.y.clamp(-GOAL_HALF, GOAL_HALF));
        let distance = (block - hit.paddles[defender]).len();
        let needed = distance / flight.max(1e-3);
        let bank = match self.bounces {
            0 => "straight".to_string(),
            1 => "off one wall".to_string(),
            n => format!("off {n} walls"),
        };
        let summary = if own_goal {
            format!("{} deflected it into {} own goal at {speed:.0} u/s.", who(defender), if defender == 0 { "your" } else { "its" })
        } else if needed > defender_max_speed {
            format!(
                "{} scored {bank} at {speed:.0} u/s. {} had {:.2} s to cover {distance:.0} u: that needs {needed:.0} u/s, above the {defender_max_speed:.0} u/s limit. Out of reach.",
                who(scorer),
                who(defender),
                flight
            )
        } else {
            format!(
                "{} scored {bank} at {speed:.0} u/s. {} had {:.2} s to cover {distance:.0} u ({needed:.0} u/s needed, limit {defender_max_speed:.0} u/s): reachable, so positioning or reaction decided it.",
                who(scorer),
                who(defender),
                flight
            )
        };
        GoalReport { scorer, speed, bounces: self.bounces, flight: Some(flight), needed_speed: Some(needed), defender_max_speed, own_goal, summary }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{STEP, Table};

    #[test]
    fn shot_on_target_then_goal_is_reported() {
        let mut t = Table::new();
        t.paddles[1].pos = v2(HALF_W - 40.0, 240.0);
        t.paddles[0].pos = v2(-200.0, 0.0);
        t.puck = Body { pos: v2(-140.0, 0.0), vel: v2(-50.0, 0.0) };
        let mut tracker = Tracker::default();
        let mut report = None;
        let mut ev = Vec::new();
        for i in 0..600 {
            ev.clear();
            // Human paddle lunges right for the first few frames: a strike.
            let target = if i < 20 { v2(-60.0, 0.0) } else { v2(-300.0, 0.0) };
            t.step([target, t.paddles[1].pos], [2500.0, 0.0], &mut ev);
            if let Some(r) = tracker.on_events(&ev, &t, [2500.0, 1000.0]) {
                report = Some(r);
                break;
            }
        }
        let r = report.expect("goal");
        assert_eq!(r.scorer, 0);
        assert_eq!(tracker.players[0].shots_on_target, 1);
        assert!(r.flight.unwrap() > STEP);
        assert!(r.summary.starts_with("You scored"));
    }
}
