//! Cipher (original): each round both players secretly pick one of four symbols and a
//! prediction of the other's symbol. A correct prediction scores 1; escaping the
//! opponent's prediction scores 1. Twenty rounds.

use crate::model::{Model, Seq};
use crate::Duel;
use game_core::{GameKind, Seat};

pub const SYMBOLS: [&str; 4] = ["Circle", "Square", "Diamond", "Ring"];
pub const ROUNDS: u32 = 20;

/// (symbol, prediction of the opponent's symbol), each 0..4.
pub type Move = (u8, u8);

#[derive(Clone, Debug, Default)]
pub struct Cipher {
    pub played: u32,
    pub points: [u32; 2],
}

fn points(me: Move, them: Move) -> u32 {
    (me.1 == them.0) as u32 + (them.1 != me.0) as u32
}

impl Duel for Cipher {
    type Action = Move;
    const KIND: GameKind = GameKind::Cipher;
    const TITLE: &'static str = "Cipher";
    fn actions(&self, _: Seat) -> Vec<Move> {
        (0..4).flat_map(|s| (0..4).map(move |p| (s, p))).collect()
    }
    fn label(&self, a: Move) -> String {
        format!("{} / guess {}", SYMBOLS[a.0 as usize], SYMBOLS[a.1 as usize])
    }
    fn payoff(&self, h: Move, a: Move) -> f32 {
        points(h, a) as f32 - points(a, h) as f32
    }
    fn play(&mut self, h: Move, a: Move) -> String {
        self.played += 1;
        let (ph, pa) = (points(h, a), points(a, h));
        self.points[0] += ph;
        self.points[1] += pa;
        let read = |p: Move, t: Move| if p.1 == t.0 { "read" } else { "missed" };
        format!("You {} the AI's {}; the AI {} your {}", read(h, a), SYMBOLS[a.0 as usize], read(a, h), SYMBOLS[h.0 as usize])
    }
    fn result(&self) -> Option<(Option<Seat>, String)> {
        (self.played >= ROUNDS).then(|| {
            let [h, a] = self.points;
            let w = match h.cmp(&a) {
                std::cmp::Ordering::Greater => Some(Seat::First),
                std::cmp::Ordering::Less => Some(Seat::Second),
                std::cmp::Ordering::Equal => None,
            };
            (w, format!("{h}-{a} points"))
        })
    }
    fn score_line(&self) -> String {
        format!("You {}  AI {}  /  round {} of {ROUNDS}", self.points[0], self.points[1], self.played + 1)
    }
    fn round(&self) -> u32 {
        self.played
    }
}

/// Two sequence models: the human's symbols and the human's predictions of the AI.
#[derive(Clone)]
pub struct CipherModel {
    pub symbols: Seq,
    pub guesses: Seq,
    last: Vec<(&'static str, f32)>,
    last_ai: Option<u8>,
}

impl Default for CipherModel {
    fn default() -> Self {
        CipherModel { symbols: Seq::new(4), guesses: Seq::new(4), last: Vec::new(), last_ai: None }
    }
}

impl Model<Cipher> for CipherModel {
    fn predict(&self, _: &Cipher) -> Vec<(Move, f32)> {
        let (s, g) = (self.symbols.predict(), self.guesses.predict());
        (0..4u8).flat_map(|a| (0..4u8).map(move |b| (a, b))).map(|(a, b)| ((a, b), s[a as usize] * g[b as usize])).collect()
    }
    fn observe(&mut self, _: &Cipher, h: Move, a: Move) {
        let prev = self.symbols.history().last().copied();
        self.last = vec![
            ("repeats_symbol", (prev == Some(h.0)) as u8 as f32),
            // Does the player guess that the AI repeats its last symbol?
            ("expects_repeat", (self.guesses.history().len() == self.symbols.history().len() && self.last_ai == Some(h.1)) as u8 as f32),
        ];
        self.last_ai = Some(a.0);
        let o = (points(h, a) as i8 - points(a, h) as i8).signum();
        self.symbols.update(h.0, a.1, o);
        self.guesses.update(h.1, a.0, o);
    }
    fn hits(&self) -> (u32, u32) {
        self.symbols.hits()
    }
    fn chance(&self, _: &Cipher) -> f32 {
        0.25
    }
    fn features(&self) -> Vec<(&'static str, f32)> {
        self.last.clone()
    }
}
