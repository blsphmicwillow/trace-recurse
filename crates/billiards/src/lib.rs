//! 8-ball pool: deterministic fixed-step 2D ball physics (rolling friction, elastic
//! ball-ball collisions, cushions, pockets, follow/draw spin), the 8-ball rules, a
//! shot-simulation AI (`ai`) and shot analysis (`analysis`).
//!
//! Coordinates: origin at the table centre, x right, y down, in table units.
//! Seat 0 is the human, seat 1 the AI. Ball 0 is the cue ball, 1-7 solids, 8 the black,
//! 9-15 stripes.

pub mod ai;
pub mod analysis;

pub use air_hockey::{V2, v2};

pub const HALF_W: f32 = 500.0;
pub const HALF_H: f32 = 250.0;
pub const BALL_R: f32 = 11.0;
/// Capture radii around the pocket points; roughly a real 2-ball-wide mouth.
pub const CORNER_POCKET_R: f32 = 33.0;
pub const SIDE_POCKET_R: f32 = 25.0;
/// Cue-ball speed at full power.
pub const MAX_SHOT_SPEED: f32 = 1400.0;
/// Physics step used by the app; each step runs `SUBSTEPS` collision substeps.
pub const STEP: f32 = 1.0 / 240.0;
const SUBSTEPS: u32 = 2;
/// Rolling deceleration (units/s²).
const ROLL_DECEL: f32 = 170.0;
const BALL_RESTITUTION: f32 = 0.95;
const CUSHION_RESTITUTION: f32 = 0.78;
const REST_SPEED: f32 = 2.0;
/// How strongly follow/draw changes the cue ball after its first contact.
const SPIN_TRANSFER: f32 = 0.55;

pub const POCKETS: [V2; 6] =
    [v2(-HALF_W, -HALF_H), v2(0.0, -HALF_H - 4.0), v2(HALF_W, -HALF_H), v2(-HALF_W, HALF_H), v2(0.0, HALF_H + 4.0), v2(HALF_W, HALF_H)];
pub const POCKET_NAMES: [&str; 6] = ["top-left corner", "top side", "top-right corner", "bottom-left corner", "bottom side", "bottom-right corner"];

pub fn pocket_radius(p: usize) -> f32 {
    if p == 1 || p == 4 { SIDE_POCKET_R } else { CORNER_POCKET_R }
}

/// Where the cue ball starts for the break.
pub const HEAD_SPOT: V2 = v2(-HALF_W * 0.5, 0.0);
/// Apex of the rack.
pub const FOOT_SPOT: V2 = v2(HALF_W * 0.5, 0.0);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Group {
    Solids,
    Stripes,
}

impl Group {
    pub fn of(ball: usize) -> Option<Group> {
        match ball {
            1..=7 => Some(Group::Solids),
            9..=15 => Some(Group::Stripes),
            _ => None,
        }
    }
    pub fn other(self) -> Group {
        match self {
            Group::Solids => Group::Stripes,
            Group::Stripes => Group::Solids,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Group::Solids => "solids",
            Group::Stripes => "stripes",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Ball {
    pub pos: V2,
    pub vel: V2,
    pub on_table: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Event {
    /// Two balls collided; `impulse` is the exchanged normal speed.
    Hit {
        a: usize,
        b: usize,
        impulse: f32,
        pos: V2,
    },
    Cushion {
        ball: usize,
        speed: f32,
        pos: V2,
    },
    Pocket {
        ball: usize,
        pocket: usize,
        speed: f32,
    },
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shot {
    /// Direction of the cue-ball strike, radians (0 = +x).
    pub angle: f32,
    /// 0..1 of `MAX_SHOT_SPEED`.
    pub power: f32,
    /// -1 (draw) .. 0 (stun) .. +1 (follow).
    pub spin: f32,
}

impl Shot {
    pub fn dir(&self) -> V2 {
        v2(self.angle.cos(), self.angle.sin())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Table {
    pub balls: [Ball; 16],
    /// Spin waiting to act on the cue ball's first contact.
    pending_spin: Option<f32>,
}

impl Default for Table {
    fn default() -> Self {
        Self::racked()
    }
}

/// Rack order front to back; corners are a solid (5) and a stripe (15), the 8 in the middle.
const RACK: [[usize; 5]; 5] = [[1, 0, 0, 0, 0], [9, 2, 0, 0, 0], [10, 8, 3, 0, 0], [11, 4, 12, 6, 0], [5, 13, 7, 14, 15]];

impl Table {
    pub fn racked() -> Self {
        let mut balls = [Ball::default(); 16];
        balls[0] = Ball { pos: HEAD_SPOT, vel: V2::default(), on_table: true };
        let gap = 2.0 * BALL_R * 1.002;
        for (row, ids) in RACK.iter().enumerate() {
            for (i, &id) in ids.iter().take(row + 1).enumerate() {
                let x = FOOT_SPOT.x + row as f32 * gap * 0.866_025_4;
                let y = (i as f32 - row as f32 / 2.0) * gap;
                balls[id] = Ball { pos: v2(x, y), vel: V2::default(), on_table: true };
            }
        }
        Table { balls, pending_spin: None }
    }

    pub fn moving(&self) -> bool {
        self.balls.iter().any(|b| b.on_table && b.vel.len() > 0.0)
    }

    pub fn strike(&mut self, shot: Shot) {
        let power = shot.power.clamp(0.02, 1.0);
        self.balls[0].vel = shot.dir() * (power * MAX_SHOT_SPEED);
        self.pending_spin = Some(shot.spin.clamp(-1.0, 1.0));
    }

    /// Whether the cue ball may be placed at `p` (on the cloth, not touching other balls).
    pub fn can_place_cue(&self, p: V2) -> bool {
        p.x.abs() <= HALF_W - BALL_R
            && p.y.abs() <= HALF_H - BALL_R
            && POCKETS.iter().enumerate().all(|(i, &pk)| (p - pk).len() > pocket_radius(i) + BALL_R)
            && self.balls.iter().skip(1).all(|b| !b.on_table || (b.pos - p).len() > 2.0 * BALL_R + 0.5)
    }

    /// Advance one `STEP`.
    pub fn step(&mut self, events: &mut Vec<Event>) {
        let dt = STEP / SUBSTEPS as f32;
        for _ in 0..SUBSTEPS {
            self.substep(dt, events);
        }
    }

    fn substep(&mut self, dt: f32, events: &mut Vec<Event>) {
        for b in self.balls.iter_mut().filter(|b| b.on_table) {
            let speed = b.vel.len();
            if speed <= 0.0 {
                continue;
            }
            let new_speed = (speed - ROLL_DECEL * dt).max(0.0);
            b.vel = if new_speed < REST_SPEED { V2::default() } else { b.vel * (new_speed / speed) };
            b.pos += b.vel * dt;
        }
        // Ball-ball collisions (equal masses).
        for i in 0..16 {
            if !self.balls[i].on_table {
                continue;
            }
            for j in (i + 1)..16 {
                if !self.balls[j].on_table {
                    continue;
                }
                let (a, b) = (self.balls[i], self.balls[j]);
                if a.vel == V2::default() && b.vel == V2::default() {
                    continue;
                }
                let d = b.pos - a.pos;
                let dist = d.len();
                if dist >= 2.0 * BALL_R || dist < 1e-6 {
                    continue;
                }
                let n = d * (1.0 / dist);
                let approach = (a.vel - b.vel).dot(n);
                // Push apart, then exchange momentum if they are closing.
                let push = n * ((2.0 * BALL_R - dist) * 0.5);
                self.balls[i].pos = a.pos - push;
                self.balls[j].pos = b.pos + push;
                if approach <= 0.0 {
                    continue;
                }
                let j_imp = 0.5 * (1.0 + BALL_RESTITUTION) * approach;
                self.balls[i].vel = a.vel - n * j_imp;
                self.balls[j].vel = b.vel + n * j_imp;
                // Follow/draw: the cue ball's spin acts along the line of centres on first contact.
                if (i == 0 || j == 0)
                    && let Some(spin) = self.pending_spin.take()
                {
                    let dir = if i == 0 { n } else { -n };
                    self.balls[0].vel += dir * (spin * SPIN_TRANSFER * j_imp);
                }
                events.push(Event::Hit { a: i, b: j, impulse: j_imp, pos: a.pos + n * BALL_R });
            }
        }
        // Pockets, then cushions.
        for (id, b) in self.balls.iter_mut().enumerate() {
            if !b.on_table {
                continue;
            }
            if let Some(p) = (0..6).find(|&p| (b.pos - POCKETS[p]).len() < pocket_radius(p)) {
                events.push(Event::Pocket { ball: id, pocket: p, speed: b.vel.len() });
                b.on_table = false;
                b.vel = V2::default();
                continue;
            }
            let (lx, ly) = (HALF_W - BALL_R, HALF_H - BALL_R);
            let mut hit = None;
            if b.pos.x.abs() > lx && b.pos.x * b.vel.x > 0.0 {
                hit = Some(b.vel.x.abs());
                b.pos.x = lx * b.pos.x.signum();
                b.vel.x *= -CUSHION_RESTITUTION;
            }
            if b.pos.y.abs() > ly && b.pos.y * b.vel.y > 0.0 {
                hit = Some(hit.unwrap_or(0.0).max(b.vel.y.abs()));
                b.pos.y = ly * b.pos.y.signum();
                b.vel.y *= -CUSHION_RESTITUTION;
            }
            if let Some(speed) = hit {
                events.push(Event::Cushion { ball: id, speed, pos: b.pos });
            }
        }
    }

    /// Run until every ball stops (or `max_secs`), collecting events.
    pub fn run_until_rest(&mut self, events: &mut Vec<Event>, max_secs: f32) {
        let mut t = 0.0;
        while self.moving() && t < max_secs {
            self.step(events);
            t += STEP;
        }
        for b in &mut self.balls {
            b.vel = V2::default();
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Foul {
    Scratch,
    NoContact,
    WrongBallFirst,
    NoRail,
}

impl Foul {
    pub fn name(self) -> &'static str {
        match self {
            Foul::Scratch => "cue ball pocketed",
            Foul::NoContact => "no ball hit",
            Foul::WrongBallFirst => "hit the wrong ball first",
            Foul::NoRail => "no cushion after contact",
        }
    }
}

/// What a finished shot did under the rules.
#[derive(Clone, Debug, PartialEq)]
pub struct ShotResult {
    pub shooter: usize,
    pub first_hit: Option<usize>,
    pub pocketed: Vec<usize>,
    pub fouls: Vec<Foul>,
    /// Balls of the shooter's group (after any assignment) pocketed.
    pub own_pocketed: u32,
    pub groups_assigned_now: bool,
    pub keeps_turn: bool,
    pub winner: Option<usize>,
    pub summary: String,
}

/// Running record of one shot's events, fed by the physics.
#[derive(Clone, Debug, Default)]
pub struct ShotLog {
    pub first_hit: Option<usize>,
    pub pocketed: Vec<usize>,
    pub rail_after_contact: bool,
}

impl ShotLog {
    pub fn record(&mut self, events: &[Event]) {
        for e in events {
            match *e {
                Event::Hit { a, b, .. } => {
                    if self.first_hit.is_none() && (a == 0 || b == 0) {
                        self.first_hit = Some(if a == 0 { b } else { a });
                    }
                }
                Event::Cushion { .. } => {
                    if self.first_hit.is_some() {
                        self.rail_after_contact = true;
                    }
                }
                Event::Pocket { ball, .. } => self.pocketed.push(ball),
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Game {
    pub table: Table,
    pub turn: usize,
    /// Group of seat 0 and seat 1 once assigned.
    pub groups: Option<[Group; 2]>,
    pub ball_in_hand: bool,
    pub is_break: bool,
    pub winner: Option<usize>,
    pub shots: u32,
}

impl Game {
    pub fn new(breaker: usize) -> Self {
        Game { table: Table::racked(), turn: breaker, groups: None, ball_in_hand: false, is_break: true, winner: None, shots: 0 }
    }

    pub fn group_of(&self, seat: usize) -> Option<Group> {
        self.groups.map(|g| g[seat])
    }

    pub fn remaining(&self, g: Group) -> u32 {
        (1..16).filter(|&b| Group::of(b) == Some(g) && self.table.balls[b].on_table).count() as u32
    }

    /// Balls the player to move may legally hit first.
    pub fn legal_targets(&self) -> Vec<usize> {
        let on = |b: usize| self.table.balls[b].on_table;
        match self.group_of(self.turn) {
            None => (1..16).filter(|&b| b != 8 && on(b)).collect(),
            Some(g) if self.remaining(g) == 0 => vec![8],
            Some(g) => (1..16).filter(|&b| Group::of(b) == Some(g) && on(b)).collect(),
        }
    }

    pub fn place_cue(&mut self, p: V2) -> bool {
        if !self.ball_in_hand || !self.table.can_place_cue(p) {
            return false;
        }
        self.table.balls[0] = Ball { pos: p, vel: V2::default(), on_table: true };
        true
    }

    /// Apply the rules once the balls have stopped after a shot.
    pub fn resolve(&mut self, log: &ShotLog) -> ShotResult {
        let shooter = self.turn;
        let was_break = self.is_break;
        self.is_break = false;
        self.shots += 1;
        let mut fouls = Vec::new();
        let scratch = log.pocketed.contains(&0);
        if scratch {
            fouls.push(Foul::Scratch);
        }
        let group_before = self.group_of(shooter);
        let cleared_before = group_before.is_some_and(|g| self.remaining(g) + log.pocketed.iter().filter(|&&b| Group::of(b) == Some(g)).count() as u32 == 0);
        match log.first_hit {
            None => fouls.push(Foul::NoContact),
            Some(first) => {
                let legal_first = match group_before {
                    None => first != 8 || was_break,
                    Some(_) if cleared_before => first == 8,
                    Some(g) => Group::of(first) == Some(g),
                };
                if !legal_first {
                    fouls.push(Foul::WrongBallFirst);
                }
                if !was_break && log.pocketed.is_empty() && !log.rail_after_contact {
                    fouls.push(Foul::NoRail);
                }
            }
        }
        let black_down = log.pocketed.contains(&8);
        let mut winner = None;
        let mut summary = String::new();
        if black_down {
            if was_break {
                // Re-spot the black on the foot spot (or just behind it).
                let mut spot = FOOT_SPOT;
                while !self.table.can_place_cue(spot) && spot.x < HALF_W - 3.0 * BALL_R {
                    spot.x += 2.0 * BALL_R;
                }
                self.table.balls[8] = Ball { pos: spot, vel: V2::default(), on_table: true };
                summary.push_str("Black potted on the break and re-spotted. ");
            } else if cleared_before && fouls.is_empty() {
                winner = Some(shooter);
                summary.push_str("Black potted legally. ");
            } else {
                winner = Some(1 - shooter);
                summary.push_str(if cleared_before { "Black potted on a foul. " } else { "Black potted before clearing the group. " });
            }
        }
        // Group assignment: first legally pocketed coloured ball after the break.
        let mut assigned_now = false;
        if self.groups.is_none()
            && !was_break
            && fouls.is_empty()
            && let Some(g) = log.pocketed.iter().find_map(|&b| Group::of(b))
        {
            self.groups = Some(if shooter == 0 { [g, g.other()] } else { [g.other(), g] });
            assigned_now = true;
        }
        let own = match self.group_of(shooter) {
            Some(g) => log.pocketed.iter().filter(|&&b| Group::of(b) == Some(g)).count() as u32,
            None => log.pocketed.iter().filter(|&&b| Group::of(b).is_some()).count() as u32,
        };
        let keeps_turn = winner.is_none() && fouls.is_empty() && own > 0;
        if winner.is_none() && !keeps_turn {
            self.turn = 1 - shooter;
        }
        self.ball_in_hand = winner.is_none() && !fouls.is_empty();
        if scratch {
            // Put the cue ball back somewhere legal; the opponent will place it.
            self.table.balls[0] = Ball { pos: HEAD_SPOT, vel: V2::default(), on_table: true };
            if !self.table.can_place_cue(HEAD_SPOT) {
                let free = (0..40).map(|k| v2(-HALF_W * 0.5 - k as f32 * 6.0, (k % 7) as f32 * 20.0 - 60.0)).find(|&p| self.table.can_place_cue(p));
                self.table.balls[0].pos = free.unwrap_or(HEAD_SPOT);
            }
        }
        self.winner = winner;
        if !fouls.is_empty() {
            summary.push_str(&format!("Foul: {}. ", fouls.iter().map(|f| f.name()).collect::<Vec<_>>().join(", ")));
        }
        let potted: Vec<String> = log.pocketed.iter().filter(|&&b| b != 0).map(|b| b.to_string()).collect();
        if potted.is_empty() {
            summary.push_str("Nothing potted.");
        } else {
            summary.push_str(&format!("Potted {}.", potted.join(", ")));
        }
        if assigned_now && let Some(g) = self.group_of(shooter) {
            summary.push_str(&format!(" Takes {}.", g.name()));
        }
        ShotResult {
            shooter,
            first_hit: log.first_hit,
            pocketed: log.pocketed.clone(),
            fouls,
            own_pocketed: own,
            groups_assigned_now: assigned_now,
            keeps_turn,
            winner,
            summary,
        }
    }

    /// Play a shot to completion (no animation); used by the AI and analysis.
    pub fn simulate(&self, place: Option<V2>, shot: Shot) -> (Game, ShotResult) {
        let mut g = self.clone();
        if let Some(p) = place {
            g.place_cue(p);
        }
        g.ball_in_hand = false;
        g.table.strike(shot);
        let mut events = Vec::new();
        g.table.run_until_rest(&mut events, 25.0);
        let mut log = ShotLog::default();
        log.record(&events);
        let r = g.resolve(&log);
        (g, r)
    }
}

/// Angle (radians) from `from` towards `to`.
pub fn angle_to(from: V2, to: V2) -> f32 {
    let d = to - from;
    d.y.atan2(d.x)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rack_is_legal_and_symmetric() {
        let t = Table::racked();
        assert!(t.balls.iter().all(|b| b.on_table));
        for i in 0..16 {
            for j in (i + 1)..16 {
                assert!((t.balls[i].pos - t.balls[j].pos).len() >= 2.0 * BALL_R, "{i} overlaps {j}");
            }
        }
        assert_eq!(t.balls[8].pos.y, 0.0);
        assert_eq!((1..16).filter(|&b| Group::of(b) == Some(Group::Solids)).count(), 7);
    }

    #[test]
    fn straight_shot_transfers_speed_and_stops() {
        let mut t = Table::racked();
        for b in t.balls.iter_mut().skip(1) {
            b.on_table = false;
        }
        t.balls[1] = Ball { pos: v2(0.0, 0.0), vel: V2::default(), on_table: true };
        t.balls[0].pos = v2(-200.0, 0.0);
        t.strike(Shot { angle: 0.0, power: 0.4, spin: 0.0 });
        let mut ev = Vec::new();
        t.run_until_rest(&mut ev, 20.0);
        let hit = ev.iter().find(|e| matches!(e, Event::Hit { .. }));
        assert!(hit.is_some());
        // Stun shot: the cue ball nearly stops at contact, the object ball travels on.
        assert!(t.balls[0].pos.x < -10.0, "cue {:?}", t.balls[0].pos);
        assert!(!t.balls[1].on_table || t.balls[1].pos.x > 100.0);
        assert!(!t.moving());
    }

    #[test]
    fn follow_and_draw_change_cue_path() {
        let setup = |spin: f32| {
            let mut t = Table::racked();
            for b in t.balls.iter_mut().skip(1) {
                b.on_table = false;
            }
            t.balls[1] = Ball { pos: v2(0.0, 0.0), vel: V2::default(), on_table: true };
            t.balls[0].pos = v2(-150.0, 0.0);
            t.strike(Shot { angle: 0.0, power: 0.35, spin });
            t.run_until_rest(&mut Vec::new(), 20.0);
            t.balls[0].pos.x
        };
        let (draw, stun, follow) = (setup(-1.0), setup(0.0), setup(1.0));
        assert!(draw < stun && stun < follow, "{draw} {stun} {follow}");
    }

    #[test]
    fn ball_into_corner_is_pocketed_and_cushions_reflect() {
        let mut t = Table::racked();
        for b in t.balls.iter_mut().skip(1) {
            b.on_table = false;
        }
        t.balls[0].pos = v2(HALF_W - 100.0, HALF_H - 100.0);
        t.strike(Shot { angle: std::f32::consts::FRAC_PI_4, power: 0.3, spin: 0.0 });
        let mut ev = Vec::new();
        t.run_until_rest(&mut ev, 20.0);
        assert!(ev.iter().any(|e| matches!(e, Event::Pocket { ball: 0, pocket: 5, .. })));
        let mut t = Table::racked();
        t.balls[0].pos = v2(-300.0, 0.0);
        t.strike(Shot { angle: std::f32::consts::PI, power: 0.3, spin: 0.0 });
        let mut ev = Vec::new();
        t.run_until_rest(&mut ev, 20.0);
        assert!(ev.iter().any(|e| matches!(e, Event::Cushion { ball: 0, .. })));
        assert!(t.balls[0].pos.x > -HALF_W + BALL_R);
    }

    #[test]
    fn rules_fouls_groups_and_black() {
        // Open table, shooter pots a stripe legally -> takes stripes, keeps turn.
        let mut g = Game::new(0);
        g.is_break = false;
        let log = ShotLog { first_hit: Some(9), pocketed: vec![9], rail_after_contact: true };
        g.table.balls[9].on_table = false;
        let r = g.resolve(&log);
        assert!(r.fouls.is_empty() && r.keeps_turn && r.groups_assigned_now);
        assert_eq!(g.groups, Some([Group::Stripes, Group::Solids]));
        assert_eq!(g.turn, 0);
        // Wrong ball first -> foul, turn passes, ball in hand.
        let r = g.resolve(&ShotLog { first_hit: Some(3), pocketed: vec![], rail_after_contact: true });
        assert_eq!(r.fouls, vec![Foul::WrongBallFirst]);
        assert_eq!(g.turn, 1);
        assert!(g.ball_in_hand);
        // Black early loses.
        g.table.balls[8].on_table = false;
        let r = g.resolve(&ShotLog { first_hit: Some(2), pocketed: vec![8], rail_after_contact: true });
        assert_eq!(r.winner, Some(0));
    }

    #[test]
    fn black_after_clearing_wins() {
        let mut g = Game::new(0);
        g.is_break = false;
        g.groups = Some([Group::Solids, Group::Stripes]);
        for b in &mut g.table.balls[1..8] {
            b.on_table = false;
        }
        g.table.balls[8].on_table = false;
        let r = g.resolve(&ShotLog { first_hit: Some(8), pocketed: vec![8], rail_after_contact: true });
        assert_eq!(r.winner, Some(0));
        assert_eq!(g.legal_targets(), vec![8]);
    }

    #[test]
    fn break_spreads_the_rack() {
        let g = Game::new(0);
        let shot = Shot { angle: angle_to(HEAD_SPOT, FOOT_SPOT), power: 1.0, spin: 0.0 };
        let (after, r) = g.simulate(None, shot);
        assert_eq!(r.first_hit, Some(1));
        let spread: f32 = (1..16).map(|b| (after.table.balls[b].pos - FOOT_SPOT).len()).sum::<f32>() / 15.0;
        assert!(spread > 80.0, "rack barely moved: {spread}");
    }
}
