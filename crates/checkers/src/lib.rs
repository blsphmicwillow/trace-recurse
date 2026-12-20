//! American checkers (8x8): mandatory captures, multi-jumps, kings (promotion ends the move),
//! 40-move draw rule, alpha-beta evaluation and per-move analysis.
//! The 32 dark squares are indexed row * 4 + col / 2, row 0 at the top. Black (first player)
//! starts on rows 5-7 and moves up.

mod analysis;

pub use analysis::{ANALYSIS_LIMITS, WIN_SCALE, analyse_move};

use baseline_ai::{Limits, SearchGame};
use game_core::{Difficulty, Seat};

/// Plies without a capture or a man moving before the game is drawn (40 moves each).
pub const QUIET_LIMIT: u16 = 80;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Move {
    pub from: u8,
    pub to: u8,
    /// Squares jumped (bitmask over the 32 dark squares).
    pub captured: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Board {
    /// Pieces of the first and second player.
    men: [u32; 2],
    kings: u32,
    ply: u32,
    quiet: u16,
}

impl Default for Board {
    fn default() -> Self {
        Self::new()
    }
}

pub fn rc(i: u8) -> (i8, i8) {
    let r = (i / 4) as i8;
    (r, 2 * (i % 4) as i8 + if r % 2 == 0 { 1 } else { 0 })
}

fn at(r: i8, c: i8) -> Option<u8> {
    ((0..8).contains(&r) && (0..8).contains(&c) && (r + c) % 2 == 1).then(|| (r * 4 + c / 2) as u8)
}

fn side(s: Seat) -> usize {
    if s == Seat::First { 0 } else { 1 }
}

impl Board {
    pub fn new() -> Self {
        Board { men: [0xfff0_0000, 0x0000_0fff], kings: 0, ply: 0, quiet: 0 }
    }
    pub fn plies(&self) -> u32 {
        self.ply
    }
    pub fn quiet(&self) -> u16 {
        self.quiet
    }
    pub fn to_move(&self) -> Seat {
        if self.ply.is_multiple_of(2) { Seat::First } else { Seat::Second }
    }
    pub fn pieces(&self, s: Seat) -> u32 {
        self.men[side(s)]
    }
    pub fn kings(&self) -> u32 {
        self.kings
    }
    /// Owner and king flag of square `i`.
    pub fn piece(&self, i: u8) -> Option<(Seat, bool)> {
        let b = 1u32 << i;
        let king = self.kings & b != 0;
        if self.men[0] & b != 0 {
            Some((Seat::First, king))
        } else if self.men[1] & b != 0 {
            Some((Seat::Second, king))
        } else {
            None
        }
    }
    fn dirs(seat: Seat, king: bool) -> &'static [(i8, i8)] {
        match (king, seat) {
            (true, _) => &[(-1, -1), (-1, 1), (1, -1), (1, 1)],
            (false, Seat::First) => &[(-1, -1), (-1, 1)],
            (false, Seat::Second) => &[(1, -1), (1, 1)],
        }
    }
    fn promotes(seat: Seat, to: u8) -> bool {
        (seat == Seat::First && to < 4) || (seat == Seat::Second && to >= 28)
    }
    /// All legal moves; captures are mandatory, so only captures when any exist.
    pub fn moves(&self) -> Vec<Move> {
        let me = self.to_move();
        let (mine, theirs) = (self.men[side(me)], self.men[side(me.other())]);
        let occupied = mine | theirs;
        let mut jumps = Vec::new();
        for i in (0..32u8).filter(|&i| mine >> i & 1 == 1) {
            let king = self.kings >> i & 1 == 1;
            self.jumps_from(i, i, king, occupied & !(1 << i), theirs, 0, &mut jumps);
        }
        if !jumps.is_empty() {
            return jumps;
        }
        let mut out = Vec::new();
        for i in (0..32u8).filter(|&i| mine >> i & 1 == 1) {
            let (r, c) = rc(i);
            for &(dr, dc) in Self::dirs(me, self.kings >> i & 1 == 1) {
                if let Some(t) = at(r + dr, c + dc).filter(|&t| occupied >> t & 1 == 0) {
                    out.push(Move { from: i, to: t, captured: 0 });
                }
            }
        }
        out
    }
    #[allow(clippy::too_many_arguments)]
    fn jumps_from(&self, start: u8, i: u8, king: bool, occupied: u32, theirs: u32, captured: u32, out: &mut Vec<Move>) {
        let me = self.to_move();
        let (r, c) = rc(i);
        let mut extended = false;
        for &(dr, dc) in Self::dirs(me, king) {
            let (Some(over), Some(land)) = (at(r + dr, c + dc), at(r + 2 * dr, c + 2 * dc)) else { continue };
            if theirs >> over & 1 == 1 && captured >> over & 1 == 0 && occupied >> land & 1 == 0 {
                extended = true;
                let cap = captured | 1 << over;
                if !king && Self::promotes(me, land) {
                    out.push(Move { from: start, to: land, captured: cap }); // crowning ends the move
                } else {
                    self.jumps_from(start, land, king, occupied, theirs, cap, out);
                }
            }
        }
        if !extended && captured != 0 {
            out.push(Move { from: start, to: i, captured });
        }
    }
    pub fn play(&mut self, m: Move) {
        let me = self.to_move();
        let (s, o) = (side(me), side(me.other()));
        let was_king = self.kings >> m.from & 1 == 1;
        self.men[s] &= !(1 << m.from);
        self.men[s] |= 1 << m.to;
        self.men[o] &= !m.captured;
        self.kings &= !(m.captured | 1 << m.from);
        if was_king || Self::promotes(me, m.to) {
            self.kings |= 1 << m.to;
        }
        // Captures and man moves are irreversible and reset the draw counter.
        self.quiet = if m.captured != 0 || !was_king { 0 } else { self.quiet + 1 };
        self.ply += 1;
    }
    pub fn is_legal(&self, m: Move) -> bool {
        self.moves().contains(&m)
    }
    pub fn count(&self, s: Seat) -> (u32, u32) {
        let p = self.men[side(s)];
        ((p & !self.kings).count_ones(), (p & self.kings).count_ones())
    }
    pub fn total(&self) -> u32 {
        (self.men[0] | self.men[1]).count_ones()
    }
}

pub fn square_name(i: u8) -> String {
    let (r, c) = rc(i);
    format!("{}{}", (b'a' + c as u8) as char, 8 - r)
}

pub fn limits(d: Difficulty) -> Limits {
    match d {
        Difficulty::Easy => Limits { max_depth: 2, time_ms: None },
        Difficulty::Medium => Limits { max_depth: 6, time_ms: None },
        Difficulty::Hard => Limits { max_depth: 12, time_ms: Some(1200) },
        Difficulty::Expert => Limits { max_depth: 40, time_ms: Some(3000) },
    }
}

impl SearchGame for Board {
    type Move = Move;

    fn legal_moves(&self, out: &mut Vec<Move>) {
        let start = out.len();
        out.extend(self.moves());
        out[start..].sort_by_key(|m| std::cmp::Reverse((m.captured.count_ones(), Self::promotes(self.to_move(), m.to) as u8)));
    }
    fn after(&self, m: Move) -> Self {
        let mut b = *self;
        b.play(m);
        b
    }
    fn terminal(&self) -> Option<bool> {
        if self.moves().is_empty() {
            Some(true)
        } else if self.quiet >= QUIET_LIMIT {
            Some(false)
        } else {
            None
        }
    }
    fn evaluate(&self) -> i32 {
        let me = self.to_move();
        let score = |s: Seat| -> i32 {
            let p = self.men[side(s)];
            let mut v = 0;
            for i in (0..32u8).filter(|&i| p >> i & 1 == 1) {
                let (r, c) = rc(i);
                if self.kings >> i & 1 == 1 {
                    v += 165 + 4 - ((r as i32 * 2 - 7).abs() + (c as i32 * 2 - 7).abs()) / 2;
                } else {
                    let adv = if s == Seat::First { 7 - r } else { r } as i32;
                    let home = if s == Seat::First { r == 7 } else { r == 0 };
                    v += 100 + 3 * adv + if home { 6 } else { 0 } + if (2..=5).contains(&c) { 2 } else { 0 };
                }
            }
            v
        };
        let material = score(me) - score(me.other());
        // Ahead on material: trading down makes the win easier.
        let trade = if material > 50 {
            (24 - self.total() as i32) * 3
        } else if material < -50 {
            -(24 - self.total() as i32) * 3
        } else {
            0
        };
        material + trade
    }
    fn hash(&self) -> u64 {
        let mut z = (self.men[0] as u64) | (self.men[1] as u64) << 32;
        z ^= (self.kings as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ (self.ply as u64 & 1) << 63;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn move_id(m: Move) -> u32 {
        let h = (m.captured as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 42;
        m.from as u32 | (m.to as u32) << 5 | (h as u32) << 10
    }
    fn move_label(&self, m: Move) -> String {
        let sep = if m.captured != 0 { "x" } else { "-" };
        format!("{}{sep}{}", square_name(m.from), square_name(m.to))
    }
    fn remaining_plies(&self) -> u32 {
        u32::MAX
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn opening_has_seven_moves() {
        assert_eq!(Board::new().moves().len(), 7);
    }

    #[test]
    fn captures_are_mandatory_and_chain() {
        // Black man on b2 jumps c3 then d5 (squares 21 and 13).
        let mut b = Board { men: [1 << 24, (1 << 21) | (1 << 13) | (1 << 3)], kings: 0, ply: 0, quiet: 0 };
        let m = b.moves();
        assert!(m.iter().all(|m| m.captured != 0), "{m:?}");
        let best = m.iter().max_by_key(|m| m.captured.count_ones()).unwrap();
        assert_eq!(best.captured.count_ones(), 2);
        b.play(*best);
        assert_eq!(b.pieces(Seat::Second).count_ones(), 1);
    }

    #[test]
    fn promotion_crowns_and_random_games_finish() {
        let mut b = Board { men: [1 << 5, 1 << 31], kings: 0, ply: 0, quiet: 0 };
        let m = b.moves()[0];
        b.play(m);
        assert!(b.kings() >> m.to & 1 == 1);
        let mut seed = 99u64;
        for _ in 0..100 {
            let mut b = Board::new();
            let mut plies = 0;
            while b.terminal().is_none() {
                let ms = b.moves();
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                b.play(ms[(seed % ms.len() as u64) as usize]);
                plies += 1;
                assert_eq!(b.men[0] & b.men[1], 0);
                assert!(plies < 2000);
            }
        }
    }
}
