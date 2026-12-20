//! Reversi (Othello): bitboard rules, alpha-beta evaluation (mobility, corners, stability,
//! position) and per-move analysis. Square index = row * 8 + col, row 0 at the top.

mod analysis;

pub use analysis::{ANALYSIS_LIMITS, WIN_SCALE, analyse_move};

use baseline_ai::{Limits, SearchGame};
use game_core::{Difficulty, Seat};

pub const PASS: u8 = 64;
const NOT_A: u64 = 0xfefe_fefe_fefe_fefe; // clears column 0 after a shift towards higher columns
const NOT_H: u64 = 0x7f7f_7f7f_7f7f_7f7f; // clears column 7 after a shift towards lower columns
const DIRS: [(i32, u64); 8] = [(1, NOT_A), (-1, NOT_H), (8, !0), (-8, !0), (9, NOT_A), (-9, NOT_H), (7, NOT_H), (-7, NOT_A)];
pub const CORNERS: u64 = 0x8100_0000_0000_0081;
/// Squares diagonally next to a corner: giving these up while the corner is empty is the classic mistake.
pub const X_SQUARES: u64 = 0x0042_0000_0000_4200;
pub const EDGES: u64 = 0xff81_8181_8181_81ff;
#[rustfmt::skip]
const WEIGHTS: [i32; 64] = [
    100, -20, 10,  5,  5, 10, -20, 100,
    -20, -50, -2, -2, -2, -2, -50, -20,
     10,  -2,  1,  1,  1,  1,  -2,  10,
      5,  -2,  1,  0,  0,  1,  -2,   5,
      5,  -2,  1,  0,  0,  1,  -2,   5,
     10,  -2,  1,  1,  1,  1,  -2,  10,
    -20, -50, -2, -2, -2, -2, -50, -20,
    100, -20, 10,  5,  5, 10, -20, 100,
];

fn shift(b: u64, (d, mask): (i32, u64)) -> u64 {
    (if d > 0 { b << d } else { b >> -d }) & mask
}

fn moves_for(p: u64, o: u64) -> u64 {
    let empty = !(p | o);
    let mut out = 0;
    for d in DIRS {
        let mut t = shift(p, d) & o;
        for _ in 0..5 {
            t |= shift(t, d) & o;
        }
        out |= shift(t, d) & empty;
    }
    out
}

fn flips_for(p: u64, o: u64, sq: u8) -> u64 {
    let mut out = 0;
    for d in DIRS {
        let (mut f, mut x) = (0, shift(1u64 << sq, d));
        while x & o != 0 {
            f |= x;
            x = shift(x, d);
        }
        if x & p != 0 {
            out |= f;
        }
    }
    out
}

/// Discs that can never flip, approximated by edge runs anchored on an owned corner.
fn stable(p: u64) -> u64 {
    let mut s = p & CORNERS;
    for _ in 0..7 {
        for d in DIRS {
            s |= shift(s, d)
                & p
                & EDGES
                & (if d.0.abs() == 1 {
                    0xff00_0000_0000_00ff
                } else if d.0.abs() == 8 {
                    0x8181_8181_8181_8181
                } else {
                    0
                });
        }
    }
    s
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Board {
    /// Discs of the side to move, then of the opponent.
    me: u64,
    them: u64,
    /// Plies played, passes included; even = Black (first) to move.
    ply: u32,
}

impl Default for Board {
    fn default() -> Self {
        Self::new()
    }
}

impl Board {
    pub fn new() -> Self {
        // Black (first player) on d5/e4, White on d4/e5.
        Board { me: (1 << 28) | (1 << 35), them: (1 << 27) | (1 << 36), ply: 0 }
    }
    pub fn plies(&self) -> u32 {
        self.ply
    }
    pub fn to_move(&self) -> Seat {
        if self.ply.is_multiple_of(2) { Seat::First } else { Seat::Second }
    }
    /// Discs of `seat`.
    pub fn discs(&self, seat: Seat) -> u64 {
        if seat == self.to_move() { self.me } else { self.them }
    }
    pub fn cell(&self, sq: u8) -> Option<Seat> {
        let b = 1u64 << sq;
        if self.me & b != 0 {
            Some(self.to_move())
        } else if self.them & b != 0 {
            Some(self.to_move().other())
        } else {
            None
        }
    }
    pub fn moves(&self) -> u64 {
        moves_for(self.me, self.them)
    }
    pub fn opponent_moves(&self) -> u64 {
        moves_for(self.them, self.me)
    }
    pub fn is_legal(&self, m: u8) -> bool {
        if m == PASS { self.moves() == 0 && self.opponent_moves() != 0 } else { m < 64 && self.moves() >> m & 1 == 1 }
    }
    /// Discs `m` would flip for the side to move.
    pub fn flips(&self, m: u8) -> u64 {
        if m == PASS { 0 } else { flips_for(self.me, self.them, m) }
    }
    pub fn is_over(&self) -> bool {
        self.moves() == 0 && self.opponent_moves() == 0
    }
    pub fn count(&self, seat: Seat) -> u32 {
        self.discs(seat).count_ones()
    }
    /// Winner once the game is over (`Some(None)` = draw).
    pub fn winner(&self) -> Option<Option<Seat>> {
        if !self.is_over() {
            return None;
        }
        let (a, b) = (self.count(Seat::First), self.count(Seat::Second));
        Some(match a.cmp(&b) {
            std::cmp::Ordering::Greater => Some(Seat::First),
            std::cmp::Ordering::Less => Some(Seat::Second),
            std::cmp::Ordering::Equal => None,
        })
    }
    pub fn play(&mut self, m: u8) {
        assert!(self.is_legal(m), "illegal reversi move {m}");
        if m != PASS {
            let f = self.flips(m);
            self.me |= f | (1 << m);
            self.them &= !f;
        }
        (self.me, self.them) = (self.them, self.me);
        self.ply += 1;
    }
    pub fn empties(&self) -> u32 {
        64 - (self.me | self.them).count_ones()
    }
    /// Evaluation terms for the side to move, also shown in analysis tags.
    pub fn terms(&self) -> (i32, i32, i32, i32) {
        let (mm, om) = (self.moves().count_ones() as i32, self.opponent_moves().count_ones() as i32);
        let mobility = if mm + om == 0 { 0 } else { 100 * (mm - om) / (mm + om) };
        let corners = (self.me & CORNERS).count_ones() as i32 - (self.them & CORNERS).count_ones() as i32;
        let stability = stable(self.me).count_ones() as i32 - stable(self.them).count_ones() as i32;
        let pos = (0..64).map(|i| WEIGHTS[i] * ((self.me >> i & 1) as i32 - (self.them >> i & 1) as i32)).sum();
        (mobility, corners, stability, pos)
    }
}

pub fn square_name(sq: u8) -> String {
    if sq == PASS { "pass".into() } else { format!("{}{}", (b'a' + sq % 8) as char, sq / 8 + 1) }
}

pub fn limits(d: Difficulty) -> Limits {
    match d {
        Difficulty::Easy => Limits { max_depth: 1, time_ms: None },
        Difficulty::Medium => Limits { max_depth: 4, time_ms: None },
        Difficulty::Hard => Limits { max_depth: 8, time_ms: Some(1200) },
        Difficulty::Expert => Limits { max_depth: 60, time_ms: Some(3000) },
    }
}

impl SearchGame for Board {
    type Move = u8;

    fn legal_moves(&self, out: &mut Vec<u8>) {
        let m = self.moves();
        if m == 0 {
            if self.opponent_moves() != 0 {
                out.push(PASS);
            }
            return;
        }
        let start = out.len();
        out.extend((0..64u8).filter(|&i| m >> i & 1 == 1));
        out[start..].sort_by_key(|&i| -WEIGHTS[i as usize]);
    }
    fn after(&self, m: u8) -> Self {
        let mut b = *self;
        b.play(m);
        b
    }
    fn terminal(&self) -> Option<bool> {
        self.terminal_value().map(|v| v < 0)
    }
    fn terminal_value(&self) -> Option<i32> {
        self.is_over().then(|| self.me.count_ones() as i32 - self.them.count_ones() as i32)
    }
    fn evaluate(&self) -> i32 {
        let (mobility, corners, stability, pos) = self.terms();
        let discs = self.me.count_ones() as i32 - self.them.count_ones() as i32;
        // Disc count only matters late; early on fewer discs usually means more mobility.
        let late = if self.empties() < 14 { 12 * discs } else { 0 };
        2 * mobility + 40 * corners + 12 * stability + pos + late
    }
    fn hash(&self) -> u64 {
        let mut z = self.me.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ self.them.rotate_left(29) ^ (self.ply as u64 & 1);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn move_id(m: u8) -> u32 {
        m as u32
    }
    fn move_label(&self, m: u8) -> String {
        if m == PASS {
            return "Pass".into();
        }
        format!("{} +{}", square_name(m), self.flips(m).count_ones())
    }
    fn remaining_plies(&self) -> u32 {
        // Passes never come twice in a row before the end.
        2 * self.empties() + 1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn opening_has_four_moves_and_flips_one() {
        let b = Board::new();
        assert_eq!(b.moves().count_ones(), 4);
        let m = b.moves().trailing_zeros() as u8;
        assert_eq!(b.flips(m).count_ones(), 1);
        let a = b.after(m);
        assert_eq!(a.count(Seat::First), 4);
        assert_eq!(a.count(Seat::Second), 1);
        assert_eq!(a.to_move(), Seat::Second);
    }

    #[test]
    fn random_games_end_and_conserve_discs() {
        let mut seed = 12345u64;
        for _ in 0..200 {
            let mut b = Board::new();
            let mut v = Vec::new();
            while !b.is_over() {
                v.clear();
                b.legal_moves(&mut v);
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                let m = v[(seed % v.len() as u64) as usize];
                let before = b.empties();
                b.play(m);
                assert_eq!(b.empties(), before - (m != PASS) as u32);
                assert_eq!(b.me & b.them, 0);
            }
            assert!(b.winner().is_some());
        }
    }

    #[test]
    fn corner_is_stable() {
        assert_eq!(stable(1).count_ones(), 1);
        assert_eq!(stable(0b111).count_ones(), 3);
        assert_eq!(stable(0b110).count_ones(), 0);
    }
}
