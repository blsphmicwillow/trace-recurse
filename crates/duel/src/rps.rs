//! Rock Paper Scissors over a configurable number of rounds.

use crate::model::{Model, Seq};
use crate::Duel;
use game_core::{GameKind, Seat};

pub const NAMES: [&str; 3] = ["Rock", "Paper", "Scissors"];

/// Does `a` beat `b`? `None` for a draw.
pub fn beats(a: u8, b: u8) -> Option<bool> {
    if a == b { None } else { Some((a + 3 - b) % 3 == 1) }
}

#[derive(Clone, Debug)]
pub struct Rps {
    pub rounds: u32,
    pub played: u32,
    pub wins: [u32; 2],
}

impl Rps {
    pub fn new(rounds: u32) -> Self {
        Rps { rounds, played: 0, wins: [0; 2] }
    }
}

impl Duel for Rps {
    type Action = u8;
    const KIND: GameKind = GameKind::Rps;
    const TITLE: &'static str = "Rock Paper Scissors";
    fn actions(&self, _: Seat) -> Vec<u8> {
        vec![0, 1, 2]
    }
    fn label(&self, a: u8) -> String {
        NAMES[a as usize].into()
    }
    fn payoff(&self, h: u8, a: u8) -> f32 {
        match beats(h, a) {
            Some(true) => 1.0,
            Some(false) => -1.0,
            None => 0.0,
        }
    }
    fn play(&mut self, h: u8, a: u8) -> String {
        self.played += 1;
        match beats(h, a) {
            Some(true) => {
                self.wins[0] += 1;
                format!("{} beats {}", NAMES[h as usize], NAMES[a as usize])
            }
            Some(false) => {
                self.wins[1] += 1;
                format!("{} beats {}", NAMES[a as usize], NAMES[h as usize])
            }
            None => format!("Both {}", NAMES[h as usize]),
        }
    }
    fn result(&self) -> Option<(Option<Seat>, String)> {
        // Ends after the set rounds, or early once the trailing side cannot catch up.
        let left = self.rounds - self.played;
        let [h, a] = self.wins;
        if self.played < self.rounds && h + left >= a && a + left >= h {
            return None;
        }
        let w = match h.cmp(&a) {
            std::cmp::Ordering::Greater => Some(Seat::First),
            std::cmp::Ordering::Less => Some(Seat::Second),
            std::cmp::Ordering::Equal => None,
        };
        Some((w, format!("{h}-{a} after {} rounds", self.played)))
    }
    fn score_line(&self) -> String {
        format!("You {}  AI {}  /  round {} of {}", self.wins[0], self.wins[1], self.played + 1, self.rounds)
    }
    fn round(&self) -> u32 {
        self.played
    }
}

#[derive(Clone)]
pub struct RpsModel {
    pub seq: Seq,
    last: Vec<(&'static str, f32)>,
    lost_last: bool,
}

impl Default for RpsModel {
    fn default() -> Self {
        RpsModel { seq: Seq::new(3), last: Vec::new(), lost_last: false }
    }
}

impl Model<Rps> for RpsModel {
    fn predict(&self, _: &Rps) -> Vec<(u8, f32)> {
        self.seq.predict().into_iter().enumerate().map(|(i, p)| (i as u8, p)).collect()
    }
    fn observe(&mut self, _: &Rps, h: u8, a: u8) {
        let outcome = match beats(h, a) {
            Some(true) => 1,
            Some(false) => -1,
            None => 0,
        };
        let prev = self.seq.history().last().copied();
        self.last = vec![("repeats_choice", (prev == Some(h)) as u8 as f32)];
        // Behaviour after a loss: does the player switch?
        if self.lost_last {
            self.last.push(("switch_after_loss", (prev != Some(h)) as u8 as f32));
        }
        self.lost_last = outcome == -1;
        self.seq.update(h, a, outcome);
    }
    fn hits(&self) -> (u32, u32) {
        self.seq.hits()
    }
    fn chance(&self, _: &Rps) -> f32 {
        1.0 / 3.0
    }
    fn features(&self) -> Vec<(&'static str, f32)> {
        self.last.clone()
    }
}
