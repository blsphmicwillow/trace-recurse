//! Equilibrium (original): each round both sides receive energy and secretly split it
//! between attack, defence and investment. Attack beyond the opponent's defence deals
//! damage; every 4 energy invested adds 1 energy per round for the rest of the game.
//! Allocations are revealed together. 30 HP each, 12 rounds; higher HP wins.

use crate::Duel;
use crate::model::Model;
use game_core::{GameKind, Seat};

pub const HP: i32 = 30;
pub const ROUNDS: u32 = 12;
pub const BASE: f32 = 10.0;
pub const MAX_ENERGY: u32 = 20;

/// (attack, defence, invest)
pub type Alloc = (u8, u8, u8);

#[derive(Clone, Debug)]
pub struct Equilibrium {
    pub hp: [i32; 2],
    pub income: [f32; 2],
    pub played: u32,
}

impl Default for Equilibrium {
    fn default() -> Self {
        Equilibrium { hp: [HP; 2], income: [0.0; 2], played: 0 }
    }
}

impl Equilibrium {
    pub fn energy(&self, s: Seat) -> u32 {
        let i = if s == Seat::First { 0 } else { 1 };
        ((BASE + self.income[i]) as u32).min(MAX_ENERGY)
    }
    fn allocs(e: u32) -> Vec<Alloc> {
        let e = e as u8;
        (0..=e).flat_map(|a| (0..=e - a).map(move |d| (a, d, e - a - d))).collect()
    }
}

impl Duel for Equilibrium {
    type Action = Alloc;
    const KIND: GameKind = GameKind::Equilibrium;
    const TITLE: &'static str = "Equilibrium";
    fn actions(&self, s: Seat) -> Vec<Alloc> {
        Self::allocs(self.energy(s))
    }
    fn label(&self, a: Alloc) -> String {
        format!("A{} D{} I{}", a.0, a.1, a.2)
    }
    fn payoff(&self, h: Alloc, a: Alloc) -> f32 {
        let dealt = (h.0 as i32 - a.1 as i32).max(0);
        let taken = (a.0 as i32 - h.1 as i32).max(0);
        let left = (ROUNDS - self.played - 1) as f32;
        // Each invested point returns 1/4 energy per remaining round; about half of
        // energy turns into damage, so value it at 1/8 per round left.
        let growth = (h.2 as f32 - a.2 as f32) * left / 8.0;
        let kill = if self.hp[1] - dealt <= 0 { 40.0 } else { 0.0 } - if self.hp[0] - taken <= 0 { 40.0 } else { 0.0 };
        (dealt - taken) as f32 + growth + kill
    }
    fn play(&mut self, h: Alloc, a: Alloc) -> String {
        let dealt = (h.0 as i32 - a.1 as i32).max(0);
        let taken = (a.0 as i32 - h.1 as i32).max(0);
        self.hp[1] -= dealt;
        self.hp[0] -= taken;
        self.income[0] += h.2 as f32 / 4.0;
        self.income[1] += a.2 as f32 / 4.0;
        self.played += 1;
        format!("You dealt {dealt}, took {taken}")
    }
    fn result(&self) -> Option<(Option<Seat>, String)> {
        let [h, a] = self.hp;
        if h > 0 && a > 0 && self.played < ROUNDS {
            return None;
        }
        let w = match h.cmp(&a) {
            std::cmp::Ordering::Greater => Some(Seat::First),
            std::cmp::Ordering::Less => Some(Seat::Second),
            std::cmp::Ordering::Equal => None,
        };
        let why = match (h <= 0, a <= 0) {
            (true, true) => format!("double knockout, {h} HP to {a}"),
            (true, false) => format!("knocked out, AI kept {a} HP"),
            (false, true) => format!("AI knocked out, you kept {h} HP"),
            _ => format!("{h} HP to {a}"),
        };
        Some((w, why))
    }
    fn score_line(&self) -> String {
        format!(
            "You {} HP, {} energy  /  AI {} HP, {} energy  /  round {} of {ROUNDS}",
            self.hp[0],
            self.energy(Seat::First),
            self.hp[1],
            self.energy(Seat::Second),
            self.played + 1
        )
    }
    fn round(&self) -> u32 {
        self.played
    }
}

/// Models the human's allocation shares (attack, defence, invest) with running means,
/// separately after rounds where the human took damage (behaviour after losses).
#[derive(Clone, Default)]
pub struct EqModel {
    calm: Shares,
    hurt: Shares,
    took_damage: bool,
    recent: std::collections::VecDeque<bool>,
    last: Vec<(&'static str, f32)>,
}

#[derive(Clone, Default)]
struct Shares {
    mean: [f32; 3],
    var: f32,
    n: f32,
}

impl Shares {
    fn add(&mut self, s: [f32; 3]) {
        // Exponential forgetting so the model follows changes in style.
        let w = 1.0 / (self.n + 1.0).min(8.0);
        let d: f32 = (0..3).map(|i| (s[i] - self.mean[i]).powi(2)).sum();
        for i in 0..3 {
            self.mean[i] += w * (s[i] - self.mean[i]);
        }
        self.var += w * (d - self.var);
        self.n += 1.0;
    }
}

fn shares(a: Alloc) -> [f32; 3] {
    let t = (a.0 + a.1 + a.2).max(1) as f32;
    [a.0 as f32 / t, a.1 as f32 / t, a.2 as f32 / t]
}

impl EqModel {
    fn current(&self) -> &Shares {
        if self.took_damage && self.hurt.n >= 2.0 { &self.hurt } else { &self.calm }
    }
    /// Predicted (attack, defence, invest) shares.
    pub fn mean(&self) -> [f32; 3] {
        let s = self.current();
        if s.n == 0.0 { [1.0 / 3.0; 3] } else { s.mean }
    }
}

impl Model<Equilibrium> for EqModel {
    fn predict(&self, g: &Equilibrium) -> Vec<(Alloc, f32)> {
        let s = self.current();
        let mean = self.mean();
        let sigma2 = if s.n < 2.0 { 0.2 } else { s.var.max(0.015) };
        let opts = g.actions(Seat::First);
        let w: Vec<f32> = opts
            .iter()
            .map(|&a| {
                let x = shares(a);
                (-(0..3).map(|i| (x[i] - mean[i]).powi(2)).sum::<f32>() / (2.0 * sigma2)).exp()
            })
            .collect();
        let t: f32 = w.iter().sum();
        opts.into_iter().zip(w).map(|(a, p)| (a, p / t)).collect()
    }
    fn observe(&mut self, g: &Equilibrium, h: Alloc, a: Alloc) {
        // Top-1 hit: the prediction's mode within 1 point of each part counts as correct.
        let p = self.predict(g);
        let mode = p.iter().max_by(|x, y| x.1.total_cmp(&y.1)).map(|x| x.0).unwrap_or(h);
        let near = (mode.0 as i32 - h.0 as i32).abs() <= 1 && (mode.1 as i32 - h.1 as i32).abs() <= 1;
        self.recent.push_back(near);
        if self.recent.len() > crate::model::WINDOW {
            self.recent.pop_front();
        }
        let s = shares(h);
        self.last = vec![("aggression", s[0]), ("defence", s[1]), ("investment", s[2])];
        if self.took_damage {
            let before = self.calm.mean[0];
            self.last.push(("attacks_more_after_damage", (s[0] > before + 0.05) as u8 as f32));
            self.hurt.add(s);
        } else {
            self.calm.add(s);
        }
        self.took_damage = a.0 > h.1;
    }
    fn hits(&self) -> (u32, u32) {
        (self.recent.iter().filter(|&&h| h).count() as u32, self.recent.len() as u32)
    }
    fn chance(&self, g: &Equilibrium) -> f32 {
        // Share of allocations within one point of a random guess, roughly 9 / options.
        (9.0 / g.actions(Seat::First).len() as f32).min(1.0)
    }
    fn features(&self) -> Vec<(&'static str, f32)> {
        self.last.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rounds_resolve_and_investment_grows_energy() {
        let mut g = Equilibrium::default();
        assert_eq!(g.actions(Seat::First).len(), 66);
        g.play((0, 2, 8), (6, 4, 0));
        assert_eq!(g.hp, [HP - 4, HP]);
        assert_eq!(g.energy(Seat::First), 12);
        assert!(g.result().is_none());
        for _ in 1..ROUNDS {
            g.play((0, 10, 0), (0, 10, 0));
        }
        assert_eq!(g.result().map(|r| r.0), Some(Some(Seat::Second)));
    }
}
