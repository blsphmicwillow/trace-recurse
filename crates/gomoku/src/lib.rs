//! Gomoku (freestyle, 15x15, five or more in a row wins): rules, threat-aware alpha-beta
//! evaluation over all five-cell windows, and per-move analysis. Cell = row * 15 + col.

mod analysis;

pub use analysis::{ANALYSIS_LIMITS, WIN_SCALE, analyse_move};

use baseline_ai::{Limits, SearchGame};
use game_core::{Difficulty, Seat};
use std::sync::OnceLock;

pub const N: usize = 15;
pub const CELLS: usize = N * N;
const DIRS: [(i32, i32); 4] = [(0, 1), (1, 0), (1, 1), (1, -1)];
/// Window weights by stone count (1..=4) for the side to move and for the opponent.
const MINE: [i32; 5] = [0, 1, 12, 120, 3000];
const THEIRS: [i32; 5] = [0, 1, 14, 160, 2500];

struct Tables {
    windows: Vec<[u8; 5]>,
    /// Window indices through each cell.
    through: Vec<Vec<u16>>,
    zobrist: [[u64; CELLS]; 2],
}

fn tables() -> &'static Tables {
    static T: OnceLock<Tables> = OnceLock::new();
    T.get_or_init(|| {
        let mut windows = Vec::new();
        for r in 0..N as i32 {
            for c in 0..N as i32 {
                for (dr, dc) in DIRS {
                    let (er, ec) = (r + 4 * dr, c + 4 * dc);
                    if (0..N as i32).contains(&er) && (0..N as i32).contains(&ec) {
                        windows.push(std::array::from_fn(|k| ((r + k as i32 * dr) * N as i32 + c + k as i32 * dc) as u8));
                    }
                }
            }
        }
        let mut through = vec![Vec::new(); CELLS];
        for (i, w) in windows.iter().enumerate() {
            for &c in w {
                through[c as usize].push(i as u16);
            }
        }
        let mut s = 0x2545_f491_4f6c_dd1du64;
        let mut next = || {
            s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };
        let zobrist = [std::array::from_fn(|_| next()), std::array::from_fn(|_| next())];
        Tables { windows, through, zobrist }
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Board {
    /// 0 empty, 1 first player, 2 second player.
    cells: [u8; CELLS],
    ply: u16,
    winner: Option<Seat>,
    last: Option<u8>,
    hash: u64,
    /// Root-only extra candidate, so analysis can rank a move the pruning would skip.
    extra: Option<u8>,
}

impl Default for Board {
    fn default() -> Self {
        Self::new()
    }
}

fn idx(seat: Seat) -> u8 {
    if seat == Seat::First { 1 } else { 2 }
}

impl Board {
    pub fn new() -> Self {
        Board { cells: [0; CELLS], ply: 0, winner: None, last: None, hash: 0, extra: None }
    }
    pub fn plies(&self) -> u32 {
        self.ply as u32
    }
    pub fn to_move(&self) -> Seat {
        if self.ply.is_multiple_of(2) { Seat::First } else { Seat::Second }
    }
    pub fn cell(&self, i: u8) -> Option<Seat> {
        match self.cells[i as usize] {
            1 => Some(Seat::First),
            2 => Some(Seat::Second),
            _ => None,
        }
    }
    pub fn winner(&self) -> Option<Seat> {
        self.winner
    }
    pub fn is_full(&self) -> bool {
        self.ply as usize == CELLS
    }
    pub fn is_over(&self) -> bool {
        self.winner.is_some() || self.is_full()
    }
    pub fn last(&self) -> Option<u8> {
        self.last
    }
    pub fn is_legal(&self, i: u8) -> bool {
        (i as usize) < CELLS && self.cells[i as usize] == 0 && !self.is_over()
    }
    pub fn with_extra(mut self, m: u8) -> Self {
        self.extra = Some(m);
        self
    }
    pub fn play(&mut self, i: u8) {
        assert!(self.is_legal(i), "illegal gomoku move {i}");
        let me = self.to_move();
        self.cells[i as usize] = idx(me);
        self.hash ^= tables().zobrist[(idx(me) - 1) as usize][i as usize];
        if self.run_through(i).0 >= 5 {
            self.winner = Some(me);
        }
        self.ply += 1;
        self.last = Some(i);
        self.extra = None;
    }
    /// Longest line through `i` for the stone on it, and the cells of that line.
    pub fn run_through(&self, i: u8) -> (usize, Vec<u8>) {
        let v = self.cells[i as usize];
        let (r, c) = ((i as usize / N) as i32, (i as usize % N) as i32);
        let mut best = (0, Vec::new());
        for (dr, dc) in DIRS {
            let mut line = vec![i];
            for s in [1, -1] {
                let (mut rr, mut cc) = (r + s * dr, c + s * dc);
                while (0..N as i32).contains(&rr) && (0..N as i32).contains(&cc) && self.cells[(rr * N as i32 + cc) as usize] == v {
                    line.push((rr * N as i32 + cc) as u8);
                    rr += s * dr;
                    cc += s * dc;
                }
            }
            if line.len() > best.0 {
                best = (line.len(), line);
            }
        }
        best
    }
    /// Winning five, if any.
    pub fn winning_line(&self) -> Vec<u8> {
        match (self.winner, self.last) {
            (Some(_), Some(l)) => self.run_through(l).1,
            _ => Vec::new(),
        }
    }
    /// (stones of `seat`, stones of the other side) in window `w`, or None if mixed.
    fn window(&self, w: &[u8; 5], seat: Seat) -> (usize, usize) {
        let me = idx(seat);
        let (mut a, mut b) = (0, 0);
        for &c in w {
            match self.cells[c as usize] {
                0 => {}
                v if v == me => a += 1,
                _ => b += 1,
            }
        }
        (a, b)
    }
    /// Empty cells that would complete five for `seat`.
    pub fn winning_cells(&self, seat: Seat) -> Vec<u8> {
        let mut out = Vec::new();
        for w in &tables().windows {
            if self.window(w, seat) == (4, 0)
                && let Some(&c) = w.iter().find(|&&c| self.cells[c as usize] == 0)
                && !out.contains(&c)
            {
                out.push(c);
            }
        }
        out
    }
    /// Count of unblocked windows with exactly `k` stones of `seat`.
    pub fn windows_with(&self, seat: Seat, k: usize) -> usize {
        tables().windows.iter().filter(|w| self.window(w, seat) == (k, 0)).count()
    }
    /// Heuristic value of playing `i` for the side to move: own gain plus blocking value.
    fn cell_score(&self, i: u8) -> i32 {
        let me = self.to_move();
        tables().through[i as usize]
            .iter()
            .map(|&w| match self.window(&tables().windows[w as usize], me) {
                (a, 0) => MINE[(a + 1).min(4)],
                (0, b) => THEIRS[b.min(4)],
                _ => 0,
            })
            .sum()
    }
    fn near(&self, i: usize) -> bool {
        let (r, c) = ((i / N) as i32, (i % N) as i32);
        (-2..=2).any(|dr| {
            (-2..=2).any(|dc| {
                let (rr, cc) = (r + dr, c + dc);
                (0..N as i32).contains(&rr) && (0..N as i32).contains(&cc) && self.cells[(rr * N as i32 + cc) as usize] != 0
            })
        })
    }
}

pub fn cell_name(i: u8) -> String {
    format!("{}{}", (b'a' + i % N as u8) as char, i / N as u8 + 1)
}

pub fn limits(d: Difficulty) -> Limits {
    match d {
        Difficulty::Easy => Limits { max_depth: 1, time_ms: None },
        Difficulty::Medium => Limits { max_depth: 4, time_ms: Some(900) },
        Difficulty::Hard => Limits { max_depth: 5, time_ms: Some(1500) },
        Difficulty::Expert => Limits { max_depth: 9, time_ms: Some(3000) },
    }
}

impl SearchGame for Board {
    type Move = u8;

    fn legal_moves(&self, out: &mut Vec<u8>) {
        if self.is_over() {
            return;
        }
        let start = out.len();
        let me = self.to_move();
        // Threat-space pruning: win now if possible, else answer the opponent's four.
        let wins = self.winning_cells(me);
        let forced = if !wins.is_empty() { wins } else { self.winning_cells(me.other()) };
        if !forced.is_empty() {
            out.extend(forced);
        } else if self.ply == 0 {
            out.push((CELLS / 2) as u8);
        } else {
            out.extend((0..CELLS).filter(|&i| self.cells[i] == 0 && self.near(i)).map(|i| i as u8));
            out[start..].sort_by_cached_key(|&i| -self.cell_score(i));
        }
        if let Some(x) = self.extra.filter(|&x| self.is_legal(x) && !out[start..].contains(&x)) {
            out.push(x);
        }
    }
    fn after(&self, m: u8) -> Self {
        let mut b = *self;
        b.play(m);
        b
    }
    fn terminal(&self) -> Option<bool> {
        if self.winner.is_some() {
            Some(true) // the previous mover made five
        } else if self.is_full() {
            Some(false)
        } else {
            None
        }
    }
    fn evaluate(&self) -> i32 {
        let me = self.to_move();
        let mut s = 0;
        let mut their_fours = 0;
        for w in &tables().windows {
            match self.window(w, me) {
                (4, 0) => return 90_000, // we complete five next move
                (a, 0) => s += MINE[a],
                (0, 4) => their_fours += 1,
                (0, b) => s -= THEIRS[b],
                _ => {}
            }
        }
        if their_fours >= 2 && self.winning_cells(me.other()).len() >= 2 {
            return -80_000; // two different winning cells: only one can be blocked
        }
        s - their_fours * THEIRS[4]
    }
    fn hash(&self) -> u64 {
        self.hash ^ (self.ply as u64 & 1)
    }
    fn move_id(m: u8) -> u32 {
        m as u32
    }
    fn move_label(&self, m: u8) -> String {
        cell_name(m)
    }
    fn remaining_plies(&self) -> u32 {
        (CELLS - self.ply as usize) as u32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn play(cells: &[(u8, u8)]) -> Board {
        let mut b = Board::new();
        for &(r, c) in cells {
            b.play(r * 15 + c);
        }
        b
    }

    #[test]
    fn five_wins_in_every_direction() {
        // First player builds a diagonal while the second plays far away.
        let b = play(&[(3, 3), (0, 14), (4, 4), (1, 14), (5, 5), (2, 14), (6, 6), (3, 14), (7, 7)]);
        assert_eq!(b.winner(), Some(Seat::First));
        assert_eq!(b.winning_line().len(), 5);
        let b = play(&[(7, 0), (0, 0), (7, 1), (0, 1), (7, 2), (0, 2), (7, 3), (14, 14)]);
        assert_eq!(b.winner(), None);
        assert_eq!(b.winning_cells(Seat::First), vec![7 * 15 + 4]);
    }

    #[test]
    fn search_wins_and_blocks() {
        use std::sync::atomic::AtomicBool;
        let stop = AtomicBool::new(false);
        let lim = Limits { max_depth: 3, time_ms: None };
        // First to move with four in a row: must win.
        let b = play(&[(7, 3), (0, 0), (7, 4), (0, 2), (7, 5), (0, 4), (7, 6), (0, 6)]);
        let r = baseline_ai::Searcher::<Board>::new(16).search(&b, lim, &stop, 100.0, |_| {}).unwrap();
        assert!([7 * 15 + 2, 7 * 15 + 7].contains(&(r.progress.ranked[0].action_id as u8)));
        // Second to move facing that four (one end blocked): must block the other end.
        let b = play(&[(7, 3), (7, 2), (7, 4), (0, 2), (7, 5), (0, 4), (7, 6)]);
        let r = baseline_ai::Searcher::<Board>::new(16).search(&b, lim, &stop, 100.0, |_| {}).unwrap();
        assert_eq!(r.progress.ranked[0].action_id as u8, 7 * 15 + 7);
    }

    #[test]
    fn extra_move_is_ranked() {
        let b = play(&[(7, 7)]).with_extra(0);
        let mut v = Vec::new();
        b.legal_moves(&mut v);
        assert!(v.contains(&0));
        assert!(b.after(1).extra.is_none());
    }
}
