//! Air hockey: deterministic fixed-step physics with swept (continuous) puck collisions,
//! an AI with human-like limits (reaction delay, top speed, aim error) that plans from a
//! predicted puck path, shot/save tracking and post-goal analysis.
//!
//! Coordinates: origin at the table centre, x to the right, y downwards, in table units.
//! Seat 0 (human) defends the left goal, seat 1 (AI) the right goal.

pub mod ai;
pub mod analysis;

use std::ops::{Add, AddAssign, Mul, Neg, Sub};

pub const HALF_W: f32 = 500.0;
pub const HALF_H: f32 = 280.0;
pub const GOAL_HALF: f32 = 95.0;
pub const PUCK_R: f32 = 20.0;
pub const PADDLE_R: f32 = 32.0;
pub const MAX_PUCK_SPEED: f32 = 2000.0;
/// Physics rate; the renderer interpolates between the last two states.
pub const STEP: f32 = 1.0 / 240.0;
pub const WIN_SCORE: u32 = 7;
const WALL_RESTITUTION: f32 = 0.9;
const PADDLE_RESTITUTION: f32 = 0.92;
const FRICTION: f32 = 0.12;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct V2 {
    pub x: f32,
    pub y: f32,
}

pub const fn v2(x: f32, y: f32) -> V2 {
    V2 { x, y }
}

impl V2 {
    pub fn dot(self, o: V2) -> f32 {
        self.x * o.x + self.y * o.y
    }
    pub fn len(self) -> f32 {
        self.dot(self).sqrt()
    }
    pub fn norm(self) -> V2 {
        let l = self.len();
        if l > 1e-6 { self * (1.0 / l) } else { V2::default() }
    }
    pub fn lerp(self, o: V2, t: f32) -> V2 {
        self + (o - self) * t
    }
    pub fn clamp_len(self, max: f32) -> V2 {
        let l = self.len();
        if l > max { self * (max / l) } else { self }
    }
}
impl Add for V2 {
    type Output = V2;
    fn add(self, o: V2) -> V2 {
        v2(self.x + o.x, self.y + o.y)
    }
}
impl AddAssign for V2 {
    fn add_assign(&mut self, o: V2) {
        *self = *self + o;
    }
}
impl Sub for V2 {
    type Output = V2;
    fn sub(self, o: V2) -> V2 {
        v2(self.x - o.x, self.y - o.y)
    }
}
impl Mul<f32> for V2 {
    type Output = V2;
    fn mul(self, s: f32) -> V2 {
        v2(self.x * s, self.y * s)
    }
}
impl Neg for V2 {
    type Output = V2;
    fn neg(self) -> V2 {
        v2(-self.x, -self.y)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Body {
    pub pos: V2,
    pub vel: V2,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Event {
    Hit { by: usize, speed: f32, pos: V2 },
    Wall { pos: V2, speed: f32 },
    Goal { scorer: usize, speed: f32 },
}

/// x range a seat's paddle may occupy.
pub fn half_range(seat: usize) -> (f32, f32) {
    if seat == 0 { (-HALF_W + PADDLE_R, -PADDLE_R) } else { (PADDLE_R, HALF_W - PADDLE_R) }
}

/// Centre of the goal `seat` defends.
pub fn goal_x(seat: usize) -> f32 {
    if seat == 0 { -HALF_W } else { HALF_W }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Table {
    pub puck: Body,
    pub paddles: [Body; 2],
    pub score: [u32; 2],
    pub time: f32,
}

impl Default for Table {
    fn default() -> Self {
        Self::new()
    }
}

impl Table {
    pub fn new() -> Self {
        let mut t = Table {
            puck: Body::default(),
            paddles: [
                Body { pos: v2(-HALF_W + 90.0, 0.0), vel: V2::default() },
                Body { pos: v2(HALF_W - 90.0, 0.0), vel: V2::default() },
            ],
            score: [0, 0],
            time: 0.0,
        };
        t.faceoff(0);
        t
    }

    /// Puck at rest in front of `seat`, who serves.
    pub fn faceoff(&mut self, seat: usize) {
        let x = if seat == 0 { -HALF_W * 0.45 } else { HALF_W * 0.45 };
        self.puck = Body { pos: v2(x, 0.0), vel: V2::default() };
    }

    pub fn winner(&self) -> Option<usize> {
        (0..2).find(|&s| self.score[s] >= WIN_SCORE)
    }

    /// Advance one fixed step. Paddles chase their targets at up to `max_speed`.
    pub fn step(&mut self, targets: [V2; 2], max_speed: [f32; 2], events: &mut Vec<Event>) {
        let dt = STEP;
        let start = [self.paddles[0].pos, self.paddles[1].pos];
        for s in 0..2 {
            let (lo, hi) = half_range(s);
            let goal = v2(targets[s].x.clamp(lo, hi), targets[s].y.clamp(-HALF_H + PADDLE_R, HALF_H - PADDLE_R));
            let p = &mut self.paddles[s];
            let delta = (goal - p.pos).clamp_len(max_speed[s] * dt);
            p.pos += delta;
            p.vel = delta * (1.0 / dt);
        }

        // Swept puck vs paddle: earliest time of impact within the step, in relative motion.
        let puck0 = self.puck.pos;
        let mut remaining = dt;
        let mut best: Option<(f32, usize)> = None;
        for s in 0..2 {
            let rel_start = puck0 - start[s];
            let rel_vel = self.puck.vel - self.paddles[s].vel;
            if let Some(t) = time_of_impact(rel_start, rel_vel, PUCK_R + PADDLE_R, dt)
                && best.is_none_or(|(bt, _)| t < bt)
            {
                best = Some((t, s));
            }
        }
        if let Some((t, s)) = best {
            self.puck.pos = puck0 + self.puck.vel * t;
            let paddle_at = start[s].lerp(self.paddles[s].pos, t / dt);
            let n = (self.puck.pos - paddle_at).norm();
            let n = if n == V2::default() { v2(if s == 0 { 1.0 } else { -1.0 }, 0.0) } else { n };
            let rel = self.puck.vel - self.paddles[s].vel;
            let vn = rel.dot(n);
            if vn < 0.0 {
                self.puck.vel = (self.paddles[s].vel + rel - n * ((1.0 + PADDLE_RESTITUTION) * vn)).clamp_len(MAX_PUCK_SPEED);
                events.push(Event::Hit { by: s, speed: self.puck.vel.len(), pos: self.puck.pos });
            }
            remaining -= t;
        }
        self.puck.pos += self.puck.vel * remaining;
        // Resolve any overlap left by a paddle pushing into the puck.
        for s in 0..2 {
            let d = self.puck.pos - self.paddles[s].pos;
            let min = PUCK_R + PADDLE_R;
            if d.len() < min {
                let n = if d.len() > 1e-4 { d.norm() } else { v2(if s == 0 { 1.0 } else { -1.0 }, 0.0) };
                self.puck.pos = self.paddles[s].pos + n * (min + 0.01);
                let vn = (self.puck.vel - self.paddles[s].vel).dot(n);
                if vn < 0.0 {
                    self.puck.vel = self.puck.vel - n * vn;
                }
            }
        }
        self.walls(events);
        self.puck.vel = self.puck.vel * (1.0 - FRICTION * dt);
        self.time += dt;
    }

    fn walls(&mut self, events: &mut Vec<Event>) {
        let p = &mut self.puck;
        if p.pos.y < -HALF_H + PUCK_R {
            p.pos.y = -HALF_H + PUCK_R;
            p.vel.y = p.vel.y.abs() * WALL_RESTITUTION;
            events.push(Event::Wall { pos: p.pos, speed: p.vel.len() });
        } else if p.pos.y > HALF_H - PUCK_R {
            p.pos.y = HALF_H - PUCK_R;
            p.vel.y = -p.vel.y.abs() * WALL_RESTITUTION;
            events.push(Event::Wall { pos: p.pos, speed: p.vel.len() });
        }
        let in_mouth = p.pos.y.abs() < GOAL_HALF - PUCK_R * 0.3;
        for (side, sign) in [(0usize, -1.0f32), (1, 1.0)] {
            if p.pos.x * sign > HALF_W - PUCK_R {
                if in_mouth {
                    if p.pos.x * sign > HALF_W + PUCK_R {
                        let speed = p.vel.len();
                        let scorer = 1 - side;
                        self.score[scorer] += 1;
                        events.push(Event::Goal { scorer, speed });
                        self.faceoff(side);
                        return;
                    }
                } else {
                    p.pos.x = sign * (HALF_W - PUCK_R);
                    p.vel.x = -sign * p.vel.x.abs() * WALL_RESTITUTION;
                    events.push(Event::Wall { pos: p.pos, speed: p.vel.len() });
                }
            }
        }
    }
}

/// Earliest t in [0, max_t] when a point starting at `rel` moving with `vel` comes within
/// `r` of the origin while approaching. `None` if it doesn't.
fn time_of_impact(rel: V2, vel: V2, r: f32, max_t: f32) -> Option<f32> {
    let c = rel.dot(rel) - r * r;
    let b = rel.dot(vel);
    if c <= 0.0 {
        return (b < 0.0).then_some(0.0); // already touching and approaching
    }
    let a = vel.dot(vel);
    if a < 1e-9 || b >= 0.0 {
        return None;
    }
    let disc = b * b - a * c;
    if disc < 0.0 {
        return None;
    }
    let t = (-b - disc.sqrt()) / a;
    (0.0..=max_t).contains(&t).then_some(t)
}

/// Puck-only forward simulation (walls and friction, no paddles), sampled every `every`
/// steps. Stops at a goal mouth. Used for AI planning and trajectory display.
pub fn predict(puck: Body, horizon: f32, every: usize) -> Vec<V2> {
    let mut t = Table { puck, paddles: [Body { pos: v2(-1e6, 0.0), ..Default::default() }, Body { pos: v2(1e6, 0.0), ..Default::default() }], score: [0, 0], time: 0.0 };
    let mut out = vec![puck.pos];
    let mut events = Vec::new();
    let steps = (horizon / STEP) as usize;
    for i in 1..=steps {
        let pos_before = t.puck.pos;
        // Paddles parked far away: step only moves the puck.
        t.paddles = [Body { pos: v2(-1e6, 0.0), vel: V2::default() }, Body { pos: v2(1e6, 0.0), vel: V2::default() }];
        events.clear();
        let targets = [t.paddles[0].pos, t.paddles[1].pos];
        t.step(targets, [0.0, 0.0], &mut events);
        if events.iter().any(|e| matches!(e, Event::Goal { .. })) {
            out.push(pos_before);
            break;
        }
        if i % every == 0 {
            out.push(t.puck.pos);
        }
        if t.puck.vel.len() < 5.0 {
            break;
        }
    }
    out
}

/// Does a puck with this state reach the goal defended by `seat` (ignoring paddles)?
/// Returns the time it gets there.
pub fn heads_into_goal(puck: Body, seat: usize, horizon: f32) -> Option<f32> {
    let path = predict(puck, horizon, 1);
    let last = *path.last()?;
    let at_goal = (last.x - goal_x(seat)).abs() < PUCK_R * 2.5 && last.y.abs() < GOAL_HALF;
    at_goal.then(|| (path.len() - 1) as f32 * STEP)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(t: &mut Table, secs: f32) -> Vec<Event> {
        let mut ev = Vec::new();
        let targets = [t.paddles[0].pos, t.paddles[1].pos];
        for _ in 0..(secs / STEP) as usize {
            t.step(targets, [0.0, 0.0], &mut ev);
        }
        ev
    }

    #[test]
    fn puck_stays_on_table_and_bounces() {
        let mut t = Table::new();
        t.puck = Body { pos: v2(0.0, 0.0), vel: v2(300.0, 1700.0) };
        let ev = run(&mut t, 2.0);
        assert!(ev.iter().any(|e| matches!(e, Event::Wall { .. })));
        assert!(t.puck.pos.y.abs() <= HALF_H - PUCK_R + 0.01);
    }

    #[test]
    fn straight_shot_scores() {
        let mut t = Table::new();
        t.paddles[1].pos = v2(HALF_W - 40.0, 250.0); // out of the way
        t.puck = Body { pos: v2(0.0, 0.0), vel: v2(1500.0, 0.0) };
        let ev = run(&mut t, 1.0);
        assert!(ev.iter().any(|e| matches!(e, Event::Goal { scorer: 0, .. })));
        assert_eq!(t.score, [1, 0]);
    }

    #[test]
    fn fast_puck_cannot_tunnel_through_a_paddle() {
        let mut t = Table::new();
        t.paddles[1].pos = v2(300.0, 0.0);
        t.puck = Body { pos: v2(0.0, 0.0), vel: v2(MAX_PUCK_SPEED, 0.0) };
        let mut ev = Vec::new();
        for _ in 0..120 {
            t.step([t.paddles[0].pos, t.paddles[1].pos], [0.0, 0.0], &mut ev);
            if ev.iter().any(|e| matches!(e, Event::Hit { by: 1, .. })) {
                assert!(t.puck.vel.x < 0.0, "bounced back");
                assert!(t.puck.pos.x < 300.0 - PADDLE_R, "stayed in front of the paddle");
                return;
            }
        }
        panic!("puck never touched the paddle");
    }

    #[test]
    fn toi_basics() {
        assert_eq!(time_of_impact(v2(10.0, 0.0), v2(-10.0, 0.0), 5.0, 1.0), Some(0.5));
        assert_eq!(time_of_impact(v2(10.0, 0.0), v2(10.0, 0.0), 5.0, 1.0), None);
    }

    #[test]
    fn prediction_matches_simulation() {
        let puck = Body { pos: v2(-200.0, 50.0), vel: v2(900.0, 700.0) };
        let path = predict(puck, 0.5, 1);
        let mut t = Table::new();
        t.paddles = [Body { pos: v2(-1e6, 0.0), ..Default::default() }, Body { pos: v2(1e6, 0.0), ..Default::default() }];
        t.puck = puck;
        let mut ev = Vec::new();
        for _ in 0..60 {
            t.step([t.paddles[0].pos, t.paddles[1].pos], [0.0, 0.0], &mut ev);
        }
        assert!((path[60] - t.puck.pos).len() < 1e-3);
    }
}
