//! Connect Four: rules (bitboard), baseline AI evaluation and per-move analysis.
//!
//! Bitboard layout: 7 bits per column (6 playable rows + 1 sentinel), bit `col * 7 + row`,
//! row 0 at the bottom. `current` holds the stones of the side to move.

mod analysis;

pub use analysis::{ANALYSIS_LIMITS, WIN_SCALE, analyse_move};

use baseline_ai::{Limits, SearchGame};
use game_core::Seat;
use serde::{Deserialize, Serialize};

pub const WIDTH: usize = 7;
pub const HEIGHT: usize = 6;
const H1: u32 = HEIGHT as u32 + 1;
const BOTTOM: u64 = 0b0000001_0000001_0000001_0000001_0000001_0000001_0000001;
const BOARD: u64 = BOTTOM * ((1 << HEIGHT) - 1);
const ORDER: [u8; WIDTH] = [3, 2, 4, 1, 5, 0, 6];

const fn column_mask(c: u8) -> u64 {
    ((1u64 << HEIGHT) - 1) << (c as u32 * H1)
}
const fn top_cell(c: u8) -> u64 {
    1u64 << (HEIGHT as u32 - 1 + c as u32 * H1)
}
const fn bottom_cell(c: u8) -> u64 {
    1u64 << (c as u32 * H1)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Board {
    current: u64,
    mask: u64,
    moves: u32,
}

impl Board {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn moves_played(&self) -> u32 {
        self.moves
    }

    pub fn to_move(&self) -> Seat {
        if self.moves.is_multiple_of(2) {
            Seat::First
        } else {
            Seat::Second
        }
    }

    pub fn can_play(&self, col: u8) -> bool {
        (col as usize) < WIDTH && self.mask & top_cell(col) == 0
    }

    /// Play `col` for the side to move. Panics on an illegal move (callers check `can_play`).
    pub fn play(&mut self, col: u8) {
        assert!(self.can_play(col), "illegal move {col}");
        self.current ^= self.mask;
        self.mask |= self.mask + bottom_cell(col);
        self.moves += 1;
    }

    /// The bit that playing `col` would fill.
    fn move_bit(&self, col: u8) -> u64 {
        (self.mask + bottom_cell(col)) & column_mask(col)
    }

    fn opponent(&self) -> u64 {
        self.current ^ self.mask
    }

    fn playable(&self) -> u64 {
        (self.mask + BOTTOM) & BOARD
    }

    /// Would playing `col` win immediately for the side to move?
    pub fn is_winning_move(&self, col: u8) -> bool {
        self.can_play(col) && alignment(self.current | self.move_bit(col))
    }

    /// Empty cells that would complete four for the side to move / the opponent.
    pub fn threats(&self) -> (u64, u64) {
        (
            winning_cells(self.current, self.mask),
            winning_cells(self.opponent(), self.mask),
        )
    }

    /// Columns where the opponent wins next turn unless we play there.
    pub fn opponent_immediate_threats(&self) -> u64 {
        winning_cells(self.opponent(), self.mask) & self.playable()
    }

    pub fn winner(&self) -> Option<Seat> {
        // Only the player who just moved can have four in a row.
        (self.moves > 0 && alignment(self.opponent())).then(|| self.to_move().other())
    }

    pub fn is_full(&self) -> bool {
        self.moves as usize == WIDTH * HEIGHT
    }

    pub fn is_over(&self) -> bool {
        self.winner().is_some() || self.is_full()
    }

    /// Owner of a cell; `row` 0 is the bottom.
    pub fn cell(&self, col: u8, row: u8) -> Option<Seat> {
        let bit = 1u64 << (col as u32 * H1 + row as u32);
        if self.mask & bit == 0 {
            return None;
        }
        let first = if self.moves.is_multiple_of(2) {
            self.current
        } else {
            self.opponent()
        };
        Some(if first & bit != 0 {
            Seat::First
        } else {
            Seat::Second
        })
    }

    /// The four cells of a completed line, for highlighting. Empty if nobody has won.
    pub fn winning_line(&self) -> Vec<(u8, u8)> {
        if self.winner().is_none() {
            return Vec::new();
        }
        let p = self.opponent();
        for shift in [1u32, H1, H1 - 1, H1 + 1] {
            let m = p & (p >> shift) & (p >> (2 * shift)) & (p >> (3 * shift));
            if m != 0 {
                let start = m.trailing_zeros();
                return (0..4)
                    .map(|k| {
                        let b = start + k * shift;
                        ((b / H1) as u8, (b % H1) as u8)
                    })
                    .collect();
            }
        }
        Vec::new()
    }

    /// Immediate win, or the single forced block: such moves are never "brilliant".
    pub fn is_obvious(&self, col: u8) -> bool {
        self.is_winning_move(col)
            || (self.opponent_immediate_threats() & column_mask(col) != 0
                && self.opponent_immediate_threats().count_ones() == 1)
    }

    pub fn legal_columns(&self) -> impl Iterator<Item = u8> + '_ {
        ORDER.into_iter().filter(|&c| self.can_play(c))
    }
}

fn alignment(p: u64) -> bool {
    [1, H1, H1 - 1, H1 + 1].into_iter().any(|s| {
        let m = p & (p >> s);
        m & (m >> (2 * s)) != 0
    })
}

/// Empty cells that would complete a line of four for `p` (Pascal Pons' formulation).
fn winning_cells(p: u64, mask: u64) -> u64 {
    let mut r = (p << 1) & (p << 2) & (p << 3);
    for s in [H1, H1 - 1, H1 + 1] {
        let a = (p << s) & (p << (2 * s));
        r |= a & (p << (3 * s));
        r |= a & (p >> s);
        let b = (p >> s) & (p >> (2 * s));
        r |= b & (p << s);
        r |= b & (p >> (3 * s));
    }
    r & (BOARD ^ mask)
}

pub use game_core::Difficulty;

/// Search limits per difficulty. Lower levels search shallower; none get hidden information.
pub fn limits(d: Difficulty) -> Limits {
    match d {
        Difficulty::Easy => Limits { max_depth: 2, time_ms: None },
        Difficulty::Medium => Limits { max_depth: 5, time_ms: None },
        Difficulty::Hard => Limits { max_depth: 10, time_ms: Some(1000) },
        Difficulty::Expert => Limits { max_depth: 42, time_ms: Some(3000) },
    }
}

impl SearchGame for Board {
    type Move = u8;

    fn legal_moves(&self, out: &mut Vec<u8>) {
        // Immediate wins first, then moves creating the most new threats, centre first on ties.
        let start = out.len();
        out.extend(self.legal_columns());
        let me = self.current;
        out[start..].sort_by_key(|&c| {
            if self.is_winning_move(c) {
                return i32::MIN;
            }
            let bit = self.move_bit(c);
            -(winning_cells(me | bit, self.mask | bit).count_ones() as i32)
        });
    }

    fn after(&self, m: u8) -> Self {
        let mut b = *self;
        Board::play(&mut b, m);
        b
    }

    fn terminal(&self) -> Option<bool> {
        if alignment(self.opponent()) {
            Some(true)
        } else if self.is_full() {
            Some(false)
        } else {
            None
        }
    }

    fn evaluate(&self) -> i32 {
        let playable = self.playable();
        let (mine, theirs) = self.threats();
        if mine & playable != 0 {
            return 900; // we win next move unless the search says otherwise
        }
        let centre = |p: u64| {
            3 * (p & column_mask(3)).count_ones() as i32
                + 2 * ((p & (column_mask(2) | column_mask(4))).count_ones() as i32)
                + (p & (column_mask(1) | column_mask(5))).count_ones() as i32
        };
        // Threats the opponent must answer right now are worth more than distant ones.
        let urgent = (theirs & playable).count_ones() as i32;
        40 * (mine.count_ones() as i32 - theirs.count_ones() as i32) - 60 * urgent
            + 4 * (centre(self.current) - centre(self.opponent()))
    }

    fn hash(&self) -> u64 {
        // Unique key (Pons), then mixed so table slots spread evenly.
        let mut z = self.current + self.mask + BOTTOM;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }

    fn move_id(m: u8) -> u32 {
        m as u32
    }

    fn move_label(&self, m: u8) -> String {
        format!("Col {}", m + 1)
    }

    fn remaining_plies(&self) -> u32 {
        (WIDTH * HEIGHT) as u32 - self.moves
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use baseline_ai::Searcher;
    use proptest::prelude::*;
    use std::sync::atomic::AtomicBool;

    fn from_moves(cols: &[u8]) -> Board {
        let mut b = Board::new();
        for &c in cols {
            b.play(c);
        }
        b
    }

    #[test]
    fn vertical_horizontal_and_diagonal_wins() {
        assert_eq!(
            from_moves(&[0, 1, 0, 1, 0, 1, 0]).winner(),
            Some(Seat::First)
        );
        assert_eq!(
            from_moves(&[0, 0, 1, 1, 2, 2, 3]).winner(),
            Some(Seat::First)
        );
        // Diagonal / for First: (0,0) (1,1) (2,2) (3,3)
        let b = from_moves(&[0, 1, 1, 2, 2, 3, 2, 3, 3, 6, 3]);
        assert_eq!(b.winner(), Some(Seat::First));
        assert_eq!(b.winning_line().len(), 4);
        assert_eq!(from_moves(&[0, 1, 0, 1]).winner(), None);
    }

    #[test]
    fn full_column_is_illegal() {
        let b = from_moves(&[0, 0, 0, 0, 0, 0]);
        assert!(!b.can_play(0));
        assert!(b.can_play(1));
    }

    #[test]
    fn draw_on_full_board() {
        // Column-pair filling pattern that never makes four.
        let seq = [
            0, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 2, 3, 2, 3, 2, 3, 3, 2, 3, 2, 3, 2, 4, 5, 4, 5, 4,
            5, 5, 4, 5, 4, 5, 4, 6, 6, 6, 6, 6, 6,
        ];
        let b = from_moves(&seq);
        assert!(b.is_full());
        assert_eq!(b.winner(), None);
    }

    #[test]
    fn search_takes_immediate_win_and_blocks_threat() {
        let stop = AtomicBool::new(false);
        let mut s = Searcher::<Board>::new(16);
        let win = from_moves(&[0, 1, 0, 1, 0, 1]);
        let r = s
            .search(
                &win,
                Limits {
                    max_depth: 4,
                    time_ms: None,
                },
                &stop,
                WIN_SCALE,
                |_| {},
            )
            .unwrap();
        assert_eq!(r.best, 0);
        let block = from_moves(&[0, 1, 0, 1, 0]);
        let r = s
            .search(
                &block,
                Limits {
                    max_depth: 4,
                    time_ms: None,
                },
                &stop,
                WIN_SCALE,
                |_| {},
            )
            .unwrap();
        assert_eq!(r.best, 0);
    }

    #[test]
    fn deep_search_proves_late_positions() {
        let stop = AtomicBool::new(false);
        let mut s = Searcher::<Board>::new(18);
        let b = from_moves(&[
            0, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 2, 3, 2, 3, 2, 3, 3, 2, 3, 2, 3, 2, 4, 5, 4, 5, 4,
            5,
        ]);
        let r = s
            .search(
                &b,
                Limits {
                    max_depth: 42,
                    time_ms: None,
                },
                &stop,
                WIN_SCALE,
                |_| {},
            )
            .unwrap();
        assert!(r.progress.ranked.iter().all(|c| c.evaluation.is_proven()));
    }

    proptest! {
        #[test]
        fn random_games_keep_invariants(seq in prop::collection::vec(0u8..7, 0..60)) {
            let mut b = Board::new();
            let mut stones = 0;
            for c in seq {
                if b.is_over() { break; }
                if !b.can_play(c) { continue; }
                let mover = b.to_move();
                let wins = b.is_winning_move(c);
                b.play(c);
                stones += 1;
                prop_assert_eq!(b.winner() == Some(mover), wins);
            }
            let counted = (0..7u8).flat_map(|c| (0..6u8).map(move |r| (c, r)))
                .filter(|&(c, r)| b.cell(c, r).is_some()).count();
            prop_assert_eq!(counted, stones);
            prop_assert_eq!(b.moves_played() as usize, stones);
        }
    }
}
