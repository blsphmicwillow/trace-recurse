//! Go on 9x9, 13x13 or 19x19: captures, liberties, simple ko, suicide prevention and
//! territory scoring (dead stones judged by Monte Carlo playouts), plus Monte Carlo tree
//! search and per-move analysis. Point = row * size + col, row 0 at the top.

mod analysis;
mod mcts;

pub use analysis::{ANALYSIS_PLAYOUTS, WIN_SCALE, analyse_move};
pub use mcts::{Rng, mcts, ownership};

use baseline_ai::{Limits, SearchGame};
use game_core::{Difficulty, Seat};
use std::sync::OnceLock;

pub const MAX: usize = 19;
pub const PASS: u16 = (MAX * MAX) as u16;
/// Komi for territory scoring (the final result) and area scoring (playouts).
pub const KOMI: f32 = 6.5;
pub const AREA_KOMI: f32 = 7.5;

fn zobrist() -> &'static [[u64; MAX * MAX]; 2] {
    static Z: OnceLock<[[u64; MAX * MAX]; 2]> = OnceLock::new();
    Z.get_or_init(|| {
        let mut r = Rng(0x5eed_0f60);
        [std::array::from_fn(|_| r.next_u64()), std::array::from_fn(|_| r.next_u64())]
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Board {
    pub size: u8,
    /// 0 empty, 1 black (first player), 2 white.
    cells: [u8; MAX * MAX],
    ply: u32,
    passes: u8,
    ko: Option<u16>,
    /// Stones captured by black and by white.
    captures: [u32; 2],
    hash: u64,
    last: Option<u16>,
    /// Root-only extra candidate so analysis can rank a move the search would skip.
    extra: Option<u16>,
}

fn color(s: Seat) -> u8 {
    if s == Seat::First { 1 } else { 2 }
}

/// A group's stones and liberty count.
pub struct Group {
    pub stones: Vec<u16>,
    pub liberties: u32,
}

impl Board {
    pub fn new(size: u8) -> Self {
        assert!([9, 13, 19].contains(&size));
        Board { size, cells: [0; MAX * MAX], ply: 0, passes: 0, ko: None, captures: [0; 2], hash: 0, last: None, extra: None }
    }
    pub fn points(&self) -> usize {
        self.size as usize * self.size as usize
    }
    pub fn plies(&self) -> u32 {
        self.ply
    }
    pub fn passes(&self) -> u8 {
        self.passes
    }
    pub fn captures(&self, s: Seat) -> u32 {
        self.captures[(color(s) - 1) as usize]
    }
    pub fn to_move(&self) -> Seat {
        if self.ply.is_multiple_of(2) { Seat::First } else { Seat::Second }
    }
    pub fn stone(&self, p: u16) -> Option<Seat> {
        match self.cells[p as usize] {
            1 => Some(Seat::First),
            2 => Some(Seat::Second),
            _ => None,
        }
    }
    pub fn raw(&self, p: u16) -> u8 {
        self.cells[p as usize]
    }
    pub fn is_over(&self) -> bool {
        self.passes >= 2
    }
    pub fn with_extra(mut self, m: u16) -> Self {
        self.extra = Some(m);
        self
    }
    pub fn neighbours(&self, p: u16) -> impl Iterator<Item = u16> + use<> {
        let n = self.size as i32;
        let (r, c) = (p as i32 / n, p as i32 % n);
        [(-1, 0), (1, 0), (0, -1), (0, 1)].into_iter().filter_map(move |(dr, dc)| {
            let (rr, cc) = (r + dr, c + dc);
            ((0..n).contains(&rr) && (0..n).contains(&cc)).then(|| (rr * n + cc) as u16)
        })
    }
    pub fn group(&self, p: u16) -> Group {
        let v = self.cells[p as usize];
        let mut seen = [false; MAX * MAX];
        let mut lib = [false; MAX * MAX];
        let (mut stones, mut stack, mut liberties) = (Vec::new(), vec![p], 0);
        seen[p as usize] = true;
        while let Some(q) = stack.pop() {
            stones.push(q);
            for nb in self.neighbours(q) {
                let c = self.cells[nb as usize];
                if c == 0 && !lib[nb as usize] {
                    lib[nb as usize] = true;
                    liberties += 1;
                } else if c == v && !seen[nb as usize] {
                    seen[nb as usize] = true;
                    stack.push(nb);
                }
            }
        }
        Group { stones, liberties }
    }
    /// The single liberty of the group at `p`, if it is in atari.
    pub fn atari_point(&self, p: u16) -> Option<u16> {
        let g = self.group(p);
        if g.liberties != 1 {
            return None;
        }
        g.stones.iter().flat_map(|&s| self.neighbours(s)).find(|&nb| self.cells[nb as usize] == 0)
    }
    /// Last stone placed (None after a pass).
    pub fn last_move(&self) -> Option<u16> {
        self.last
    }
    pub fn is_legal(&self, m: u16) -> bool {
        if self.is_over() {
            return false;
        }
        if m == PASS {
            return true;
        }
        if m as usize >= self.points() || self.cells[m as usize] != 0 || self.ko == Some(m) {
            return false;
        }
        let me = color(self.to_move());
        // Legal unless suicide: needs a liberty, a friendly group with spare liberties, or a capture.
        self.neighbours(m).any(|nb| match self.cells[nb as usize] {
            0 => true,
            c if c == me => self.group(nb).liberties > 1,
            _ => self.group(nb).liberties == 1,
        })
    }
    pub fn play(&mut self, m: u16) {
        assert!(self.is_legal(m), "illegal go move {m}");
        self.ply += 1;
        self.extra = None;
        if m == PASS {
            self.passes += 1;
            self.ko = None;
            self.last = None;
            return;
        }
        self.last = Some(m);
        self.passes = 0;
        let me = color(Seat::from_ply(self.ply - 1));
        self.set(m, me);
        let mut captured = Vec::new();
        for nb in self.neighbours(m) {
            if self.cells[nb as usize] == 3 - me && self.group(nb).liberties == 0 {
                for s in self.group(nb).stones {
                    self.set(s, 0);
                    captured.push(s);
                }
            }
        }
        self.captures[(me - 1) as usize] += captured.len() as u32;
        let own = self.group(m);
        self.ko = (captured.len() == 1 && own.stones.len() == 1 && own.liberties == 1).then(|| captured[0]);
    }
    fn set(&mut self, p: u16, v: u8) {
        let z = zobrist();
        let old = self.cells[p as usize];
        if old != 0 {
            self.hash ^= z[(old - 1) as usize][p as usize];
        }
        if v != 0 {
            self.hash ^= z[(v - 1) as usize][p as usize];
        }
        self.cells[p as usize] = v;
    }
    /// Empty point whose neighbours are all `seat`'s stones, with at most one enemy diagonal
    /// (none on the edge): filling it is almost never right.
    pub fn is_eye(&self, p: u16, seat: Seat) -> bool {
        let me = color(seat);
        if self.cells[p as usize] != 0 || self.neighbours(p).any(|nb| self.cells[nb as usize] != me) {
            return false;
        }
        let n = self.size as i32;
        let (r, c) = (p as i32 / n, p as i32 % n);
        let (mut bad, mut edge) = (0, false);
        for (dr, dc) in [(-1, -1), (-1, 1), (1, -1), (1, 1)] {
            let (rr, cc) = (r + dr, c + dc);
            if !(0..n).contains(&rr) || !(0..n).contains(&cc) {
                edge = true;
            } else if self.cells[(rr * n + cc) as usize] == 3 - me {
                bad += 1;
            }
        }
        bad == 0 || (!edge && bad == 1)
    }
    /// Area score (stones + surrounded empty points), black minus white minus area komi.
    pub fn area_score(&self) -> f32 {
        let (b, w) = self.territory_counts(&self.cells);
        let stones = |v| self.cells[..self.points()].iter().filter(|&&c| c == v).count() as f32;
        stones(1) + b as f32 - stones(2) - w as f32 - AREA_KOMI
    }
    /// Empty points surrounded only by black, only by white.
    pub fn territory_counts(&self, cells: &[u8; MAX * MAX]) -> (u32, u32) {
        let mut seen = [false; MAX * MAX];
        let (mut b, mut w) = (0, 0);
        for p in 0..self.points() as u16 {
            if cells[p as usize] != 0 || seen[p as usize] {
                continue;
            }
            let (mut region, mut stack, mut touch) = (0u32, vec![p], 0u8);
            seen[p as usize] = true;
            while let Some(q) = stack.pop() {
                region += 1;
                for nb in self.neighbours(q) {
                    match cells[nb as usize] {
                        0 if !seen[nb as usize] => {
                            seen[nb as usize] = true;
                            stack.push(nb);
                        }
                        0 => {}
                        v => touch |= v,
                    }
                }
            }
            match touch {
                1 => b += region,
                2 => w += region,
                _ => {}
            }
        }
        (b, w)
    }
    /// Final territory score after dead stones (by playout ownership) are removed:
    /// (black points, white points incl. komi, dead stones).
    pub fn final_score(&self) -> (f32, f32, Vec<u16>) {
        let own = ownership(self, 400, 0xd3ad);
        let mut cells = self.cells;
        let mut prisoners = self.captures;
        let mut dead = Vec::new();
        for p in 0..self.points() {
            let v = cells[p];
            // A stone its opponent owns in most playouts is dead.
            if (v == 1 && own[p] < -0.4) || (v == 2 && own[p] > 0.4) {
                cells[p] = 0;
                prisoners[(2 - v) as usize] += 1;
                dead.push(p as u16);
            }
        }
        let (bt, wt) = self.territory_counts(&cells);
        (bt as f32 + prisoners[0] as f32, wt as f32 + prisoners[1] as f32 + KOMI, dead)
    }
    pub fn winner(&self) -> Option<Seat> {
        let (b, w, _) = self.final_score();
        Some(if b > w { Seat::First } else { Seat::Second })
    }
}

trait FromPly {
    fn from_ply(p: u32) -> Self;
}
impl FromPly for Seat {
    fn from_ply(p: u32) -> Self {
        if p.is_multiple_of(2) { Seat::First } else { Seat::Second }
    }
}

pub fn point_name(size: u8, m: u16) -> String {
    if m == PASS {
        return "pass".into();
    }
    // Go coordinates skip the letter I.
    let col = b"ABCDEFGHJKLMNOPQRST"[(m % size as u16) as usize] as char;
    format!("{col}{}", size as u16 - m / size as u16)
}

/// For Go, `Limits::max_depth` is the playout budget.
pub fn limits(d: Difficulty) -> Limits {
    match d {
        Difficulty::Easy => Limits { max_depth: 400, time_ms: Some(1000) },
        Difficulty::Medium => Limits { max_depth: 3000, time_ms: Some(1500) },
        Difficulty::Hard => Limits { max_depth: 12_000, time_ms: Some(3000) },
        Difficulty::Expert => Limits { max_depth: 60_000, time_ms: Some(6000) },
    }
}

impl SearchGame for Board {
    type Move = u16;

    /// Every legal point except own eyes, then pass.
    fn legal_moves(&self, out: &mut Vec<u16>) {
        if self.is_over() {
            return;
        }
        let me = self.to_move();
        let start = out.len();
        out.extend((0..self.points() as u16).filter(|&p| self.is_legal(p) && !self.is_eye(p, me)));
        out.push(PASS);
        if let Some(x) = self.extra.filter(|&x| self.is_legal(x) && !out[start..].contains(&x)) {
            out.push(x);
        }
    }
    fn after(&self, m: u16) -> Self {
        let mut b = *self;
        b.play(m);
        b
    }
    fn terminal(&self) -> Option<bool> {
        self.terminal_value().map(|v| v < 0)
    }
    fn terminal_value(&self) -> Option<i32> {
        self.is_over().then(|| {
            let s = self.area_score();
            let mine = if self.to_move() == Seat::First { s } else { -s };
            if mine > 0.0 { 1 } else { -1 }
        })
    }
    /// Area estimate for the side to move (used only by the self-test's scripted player).
    fn evaluate(&self) -> i32 {
        let s = self.area_score() * 10.0;
        (if self.to_move() == Seat::First { s } else { -s }) as i32
    }
    fn hash(&self) -> u64 {
        self.hash ^ (self.ply as u64 & 1) ^ self.ko.map_or(0, |k| (k as u64 + 1) << 40)
    }
    fn move_id(m: u16) -> u32 {
        m as u32
    }
    fn move_label(&self, m: u16) -> String {
        point_name(self.size, m)
    }
    fn remaining_plies(&self) -> u32 {
        u32::MAX
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(b: &Board, r: u16, c: u16) -> u16 {
        r * b.size as u16 + c
    }

    #[test]
    fn capture_ko_and_suicide() {
        let mut b = Board::new(9);
        // Black surrounds a white stone at (1,1) and captures it.
        for (r, c) in [(0, 1), (1, 1), (1, 0), (8, 8), (1, 2), (8, 7)] {
            let m = at(&b, r, c);
            b.play(m);
        }
        let m = at(&b, 2, 1);
        b.play(m);
        assert_eq!(b.stone(at(&b, 1, 1)), None);
        assert_eq!(b.captures(Seat::First), 1);
        // White may not play back into (1,1): it would be suicide.
        assert!(!b.is_legal(at(&b, 1, 1)));
        // Ko: set up a classic ko shape and check immediate retake is illegal.
        let mut k = Board::new(9);
        for (r, c) in [(0, 1), (0, 2), (1, 0), (1, 3), (2, 1), (2, 2), (8, 8), (1, 1)] {
            let m = at(&k, r, c);
            k.play(m);
        }
        let m = at(&k, 1, 2); // black captures white at (1,1)
        k.play(m);
        assert_eq!(k.stone(at(&k, 1, 1)), None);
        assert!(!k.is_legal(at(&k, 1, 1)), "immediate ko recapture must be illegal");
    }

    #[test]
    fn two_passes_end_and_score() {
        let mut b = Board::new(9);
        b.play(PASS);
        b.play(PASS);
        assert!(b.is_over());
        let (bs, ws, dead) = b.final_score();
        assert_eq!((bs, ws, dead.len()), (0.0, KOMI, 0));
        assert_eq!(b.winner(), Some(Seat::Second));
    }

    #[test]
    fn eyes_are_detected() {
        let mut b = Board::new(9);
        for (r, c) in [(0, 1), (8, 8), (1, 0), (8, 7)] {
            let m = at(&b, r, c);
            b.play(m);
        }
        assert!(b.is_eye(0, Seat::First));
        assert!(!b.is_eye(0, Seat::Second));
    }
}
