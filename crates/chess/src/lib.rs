//! Chess rules: legal move generation (castling, en passant, promotion), check, mate,
//! stalemate, the fifty-move rule, insufficient material, FEN and SAN.
//!
//! Squares are 0..64 with a1 = 0, b1 = 1, ..., h8 = 63. Positions are copy-make: small,
//! `Copy`, and each move produces a new one. Threefold repetition needs the game history,
//! so it is checked by the caller with [`Position::hash`] (see [`is_threefold`]).

pub mod analysis;
mod eval;

pub use eval::{Difficulty, WIN_SCALE, limits};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Color {
    White,
    Black,
}

impl Color {
    pub fn other(self) -> Self {
        match self {
            Color::White => Color::Black,
            Color::Black => Color::White,
        }
    }
    fn idx(self) -> usize {
        self as usize
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kind {
    Pawn,
    Knight,
    Bishop,
    Rook,
    Queen,
    King,
}

impl Kind {
    pub fn letter(self) -> char {
        ['P', 'N', 'B', 'R', 'Q', 'K'][self as usize]
    }
    pub fn name(self) -> &'static str {
        ["pawn", "knight", "bishop", "rook", "queen", "king"][self as usize]
    }
    /// Material value in centipawns.
    pub fn value(self) -> i32 {
        [100, 320, 330, 500, 900, 0][self as usize]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Piece {
    pub color: Color,
    pub kind: Kind,
}

impl Piece {
    /// Unicode chess glyph (solid shapes for both sides; colour comes from the renderer).
    pub fn glyph(self) -> char {
        ['♟', '♞', '♝', '♜', '♛', '♚'][self.kind as usize]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Move {
    pub from: u8,
    pub to: u8,
    pub promo: Option<Kind>,
}

impl Move {
    pub fn id(self) -> u32 {
        self.from as u32 | (self.to as u32) << 6 | self.promo.map_or(0, |k| k as u32) << 12
    }
    /// Long algebraic, e.g. "e2e4", "e7e8q".
    pub fn uci(self) -> String {
        let mut s = format!("{}{}", square_name(self.from), square_name(self.to));
        if let Some(k) = self.promo {
            s.push(k.letter().to_ascii_lowercase());
        }
        s
    }
}

pub fn square_name(sq: u8) -> String {
    format!("{}{}", (b'a' + sq % 8) as char, sq / 8 + 1)
}

fn file(sq: u8) -> i8 {
    (sq % 8) as i8
}
fn rank(sq: u8) -> i8 {
    (sq / 8) as i8
}
fn offset(sq: u8, df: i8, dr: i8) -> Option<u8> {
    let (f, r) = (file(sq) + df, rank(sq) + dr);
    ((0..8).contains(&f) && (0..8).contains(&r)).then_some((r * 8 + f) as u8)
}

const KNIGHT: [(i8, i8); 8] = [(1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2)];
const KING: [(i8, i8); 8] = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)];
const ROOK_DIRS: [(i8, i8); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];
const BISHOP_DIRS: [(i8, i8); 4] = [(1, 1), (1, -1), (-1, 1), (-1, -1)];

// Castling rights bits.
const WK: u8 = 1;
const WQ: u8 = 2;
const BK: u8 = 4;
const BQ: u8 = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Position {
    board: [Option<Piece>; 64],
    side: Color,
    castling: u8,
    /// Square a pawn could capture onto en passant.
    ep: Option<u8>,
    halfmove: u16,
    fullmove: u16,
}

/// Game end by the rules visible in one position.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    Ongoing,
    Checkmate { winner: Color },
    Stalemate,
    FiftyMoves,
    InsufficientMaterial,
}

#[derive(Debug, PartialEq, Eq)]
pub struct FenError(pub String);

impl Default for Position {
    fn default() -> Self {
        Self::start()
    }
}

impl Position {
    pub const START_FEN: &'static str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

    pub fn start() -> Self {
        Self::from_fen(Self::START_FEN).expect("start FEN is valid")
    }

    pub fn from_fen(fen: &str) -> Result<Self, FenError> {
        let err = |m: &str| FenError(format!("{m}: {fen}"));
        let mut parts = fen.split_whitespace();
        let placement = parts.next().ok_or_else(|| err("empty"))?;
        let mut board = [None; 64];
        let rows: Vec<&str> = placement.split('/').collect();
        if rows.len() != 8 {
            return Err(err("need 8 ranks"));
        }
        for (i, row) in rows.iter().enumerate() {
            let r = 7 - i as u8;
            let mut f = 0u8;
            for c in row.chars() {
                if let Some(n) = c.to_digit(10) {
                    f += n as u8;
                    continue;
                }
                let kind = match c.to_ascii_lowercase() {
                    'p' => Kind::Pawn,
                    'n' => Kind::Knight,
                    'b' => Kind::Bishop,
                    'r' => Kind::Rook,
                    'q' => Kind::Queen,
                    'k' => Kind::King,
                    _ => return Err(err("bad piece")),
                };
                if f >= 8 {
                    return Err(err("rank too long"));
                }
                let color = if c.is_ascii_uppercase() { Color::White } else { Color::Black };
                board[(r * 8 + f) as usize] = Some(Piece { color, kind });
                f += 1;
            }
            if f != 8 {
                return Err(err("rank length"));
            }
        }
        let side = match parts.next() {
            Some("w") | None => Color::White,
            Some("b") => Color::Black,
            _ => return Err(err("bad side")),
        };
        let mut castling = 0;
        for c in parts.next().unwrap_or("-").chars() {
            castling |= match c {
                'K' => WK,
                'Q' => WQ,
                'k' => BK,
                'q' => BQ,
                '-' => 0,
                _ => return Err(err("bad castling")),
            };
        }
        let ep = match parts.next().unwrap_or("-") {
            "-" => None,
            s => {
                let b = s.as_bytes();
                if b.len() != 2 || !(b'a'..=b'h').contains(&b[0]) || !(b'1'..=b'8').contains(&b[1]) {
                    return Err(err("bad en passant"));
                }
                Some((b[1] - b'1') * 8 + (b[0] - b'a'))
            }
        };
        let halfmove = parts.next().map_or(Ok(0), str::parse).map_err(|_| err("bad halfmove"))?;
        let fullmove = parts.next().map_or(Ok(1), str::parse).map_err(|_| err("bad fullmove"))?;
        let kings = |c| board.iter().filter(|p| **p == Some(Piece { color: c, kind: Kind::King })).count();
        if kings(Color::White) != 1 || kings(Color::Black) != 1 {
            return Err(err("need one king per side"));
        }
        Ok(Self { board, side, castling, ep, halfmove, fullmove })
    }

    pub fn to_move(&self) -> Color {
        self.side
    }
    pub fn piece(&self, sq: u8) -> Option<Piece> {
        self.board[sq as usize]
    }
    pub fn fullmove(&self) -> u16 {
        self.fullmove
    }
    /// Plies since the start of the game (from the move counters).
    pub fn ply(&self) -> u32 {
        (self.fullmove as u32 - 1) * 2 + (self.side == Color::Black) as u32
    }

    pub fn king(&self, c: Color) -> u8 {
        self.board
            .iter()
            .position(|p| *p == Some(Piece { color: c, kind: Kind::King }))
            .expect("position has a king") as u8
    }

    /// Is `sq` attacked by any piece of colour `by`?
    pub fn attacked(&self, sq: u8, by: Color) -> bool {
        let has = |s: Option<u8>, kinds: &[Kind]| {
            s.and_then(|s| self.board[s as usize]).is_some_and(|p| p.color == by && kinds.contains(&p.kind))
        };
        let pawn_dr = if by == Color::White { -1 } else { 1 };
        if has(offset(sq, -1, pawn_dr), &[Kind::Pawn]) || has(offset(sq, 1, pawn_dr), &[Kind::Pawn]) {
            return true;
        }
        if KNIGHT.iter().any(|&(f, r)| has(offset(sq, f, r), &[Kind::Knight])) {
            return true;
        }
        if KING.iter().any(|&(f, r)| has(offset(sq, f, r), &[Kind::King])) {
            return true;
        }
        let ray = |dirs: &[(i8, i8)], kinds: &[Kind]| {
            dirs.iter().any(|&(df, dr)| {
                let mut s = sq;
                while let Some(n) = offset(s, df, dr) {
                    if let Some(p) = self.board[n as usize] {
                        return p.color == by && kinds.contains(&p.kind);
                    }
                    s = n;
                }
                false
            })
        };
        ray(&ROOK_DIRS, &[Kind::Rook, Kind::Queen]) || ray(&BISHOP_DIRS, &[Kind::Bishop, Kind::Queen])
    }

    pub fn in_check(&self) -> bool {
        self.attacked(self.king(self.side), self.side.other())
    }

    /// Moves that obey piece movement but may leave the own king in check.
    fn pseudo_moves(&self, out: &mut Vec<Move>, captures_only: bool) {
        let us = self.side;
        for from in 0..64u8 {
            let Some(p) = self.board[from as usize] else { continue };
            if p.color != us {
                continue;
            }
            let push = |to: u8, out: &mut Vec<Move>| {
                let target = self.board[to as usize];
                if target.is_some_and(|t| t.color == us) {
                    return false;
                }
                if !captures_only || target.is_some() {
                    out.push(Move { from, to, promo: None });
                }
                target.is_none()
            };
            match p.kind {
                Kind::Pawn => self.pawn_moves(from, out, captures_only),
                Kind::Knight => KNIGHT.iter().filter_map(|&(f, r)| offset(from, f, r)).for_each(|to| {
                    push(to, out);
                }),
                Kind::King => {
                    KING.iter().filter_map(|&(f, r)| offset(from, f, r)).for_each(|to| {
                        push(to, out);
                    });
                    if !captures_only {
                        self.castle_moves(from, out);
                    }
                }
                Kind::Bishop | Kind::Rook | Kind::Queen => {
                    let dirs: &[(i8, i8)] = match p.kind {
                        Kind::Bishop => &BISHOP_DIRS,
                        Kind::Rook => &ROOK_DIRS,
                        _ => &[(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)],
                    };
                    for &(df, dr) in dirs {
                        let mut s = from;
                        while let Some(to) = offset(s, df, dr) {
                            if !push(to, out) {
                                break;
                            }
                            s = to;
                        }
                    }
                }
            }
        }
    }

    fn pawn_moves(&self, from: u8, out: &mut Vec<Move>, captures_only: bool) {
        let us = self.side;
        let dr = if us == Color::White { 1 } else { -1 };
        let start_rank = if us == Color::White { 1 } else { 6 };
        let last_rank = if us == Color::White { 7 } else { 0 };
        let add = |to: u8, out: &mut Vec<Move>| {
            if rank(to) == last_rank {
                for k in [Kind::Queen, Kind::Rook, Kind::Bishop, Kind::Knight] {
                    out.push(Move { from, to, promo: Some(k) });
                }
            } else {
                out.push(Move { from, to, promo: None });
            }
        };
        if let Some(one) = offset(from, 0, dr)
            && self.board[one as usize].is_none()
        {
            // Promotions count as "noisy" for quiescence search.
            if !captures_only || rank(one) == last_rank {
                add(one, out);
            }
            if !captures_only
                && rank(from) == start_rank
                && let Some(two) = offset(from, 0, 2 * dr)
                && self.board[two as usize].is_none()
            {
                out.push(Move { from, to: two, promo: None });
            }
        }
        for df in [-1, 1] {
            if let Some(to) = offset(from, df, dr) {
                let enemy = self.board[to as usize].is_some_and(|t| t.color != us);
                if enemy || self.ep == Some(to) {
                    add(to, out);
                }
            }
        }
    }

    fn castle_moves(&self, king: u8, out: &mut Vec<Move>) {
        let (us, them) = (self.side, self.side.other());
        let (home, k_right, q_right) = match us {
            Color::White => (4u8, WK, WQ),
            Color::Black => (60u8, BK, BQ),
        };
        if king != home || self.attacked(home, them) {
            return;
        }
        let empty = |s: &[u8]| s.iter().all(|&x| self.board[x as usize].is_none());
        let safe = |s: &[u8]| s.iter().all(|&x| !self.attacked(x, them));
        if self.castling & k_right != 0 && empty(&[home + 1, home + 2]) && safe(&[home + 1, home + 2]) {
            out.push(Move { from: home, to: home + 2, promo: None });
        }
        if self.castling & q_right != 0 && empty(&[home - 1, home - 2, home - 3]) && safe(&[home - 1, home - 2]) {
            out.push(Move { from: home, to: home - 2, promo: None });
        }
    }

    /// Apply a move assumed pseudo-legal. Does not check whether the king is left in check.
    pub fn after_move(&self, m: Move) -> Position {
        let mut p = *self;
        let piece = p.board[m.from as usize].expect("move from an occupied square");
        let captured = p.board[m.to as usize];
        p.board[m.from as usize] = None;
        let mut placed = piece;
        if let Some(k) = m.promo {
            placed.kind = k;
        }
        // En passant capture removes the pawn behind the target square.
        if piece.kind == Kind::Pawn && Some(m.to) == self.ep && captured.is_none() {
            let behind = if piece.color == Color::White { m.to - 8 } else { m.to + 8 };
            p.board[behind as usize] = None;
        }
        p.board[m.to as usize] = Some(placed);
        // Castling moves the rook too.
        if piece.kind == Kind::King && (m.to as i8 - m.from as i8).abs() == 2 {
            let (rf, rt) = if m.to > m.from { (m.from + 3, m.from + 1) } else { (m.from - 4, m.from - 1) };
            p.board[rt as usize] = p.board[rf as usize].take();
        }
        p.ep = (piece.kind == Kind::Pawn && (m.to as i8 - m.from as i8).abs() == 16).then(|| (m.from + m.to) / 2);
        for sq in [m.from, m.to] {
            p.castling &= match sq {
                0 => !WQ,
                7 => !WK,
                4 => !(WK | WQ),
                56 => !BQ,
                63 => !BK,
                60 => !(BK | BQ),
                _ => !0,
            };
        }
        p.halfmove = if piece.kind == Kind::Pawn || captured.is_some() { 0 } else { self.halfmove + 1 };
        if self.side == Color::Black {
            p.fullmove += 1;
        }
        p.side = self.side.other();
        p
    }

    fn leaves_king_safe(&self, m: Move) -> bool {
        let next = self.after_move(m);
        !next.attacked(next.king(self.side), next.side)
    }

    pub fn legal_moves(&self) -> Vec<Move> {
        let mut out = Vec::with_capacity(48);
        self.pseudo_moves(&mut out, false);
        out.retain(|&m| self.leaves_king_safe(m));
        out
    }

    /// Legal captures and promotions (for quiescence search).
    pub fn legal_noisy_moves(&self) -> Vec<Move> {
        let mut out = Vec::with_capacity(16);
        self.pseudo_moves(&mut out, true);
        out.retain(|&m| self.leaves_king_safe(m));
        out
    }

    pub fn has_legal_move(&self) -> bool {
        let mut out = Vec::with_capacity(48);
        self.pseudo_moves(&mut out, false);
        out.into_iter().any(|m| self.leaves_king_safe(m))
    }

    pub fn is_legal(&self, m: Move) -> bool {
        self.legal_moves().contains(&m)
    }

    pub fn is_capture(&self, m: Move) -> bool {
        self.board[m.to as usize].is_some()
            || (self.ep == Some(m.to) && self.board[m.from as usize].is_some_and(|p| p.kind == Kind::Pawn))
    }

    pub fn captured(&self, m: Move) -> Option<Kind> {
        if self.is_capture(m) {
            Some(self.board[m.to as usize].map_or(Kind::Pawn, |p| p.kind))
        } else {
            None
        }
    }

    pub fn is_castle(&self, m: Move) -> bool {
        self.board[m.from as usize].is_some_and(|p| p.kind == Kind::King) && (m.to as i8 - m.from as i8).abs() == 2
    }

    pub fn status(&self) -> Status {
        if !self.has_legal_move() {
            return if self.in_check() {
                Status::Checkmate { winner: self.side.other() }
            } else {
                Status::Stalemate
            };
        }
        if self.halfmove >= 100 {
            return Status::FiftyMoves;
        }
        if self.insufficient_material() {
            return Status::InsufficientMaterial;
        }
        Status::Ongoing
    }

    /// K v K, K+minor v K, and K+B v K+B with bishops on the same colour.
    pub fn insufficient_material(&self) -> bool {
        let mut minors = Vec::new();
        for (sq, p) in self.board.iter().enumerate() {
            match p.map(|p| p.kind) {
                None | Some(Kind::King) => {}
                Some(Kind::Knight | Kind::Bishop) => minors.push((sq as u8, p.unwrap())),
                Some(_) => return false,
            }
        }
        match minors.as_slice() {
            [] | [_] => true,
            [(a, pa), (b, pb)] => {
                let shade = |s: u8| (file(s) + rank(s)) % 2;
                pa.kind == Kind::Bishop && pb.kind == Kind::Bishop && pa.color != pb.color && shade(*a) == shade(*b)
            }
            _ => false,
        }
    }

    /// Standard algebraic notation with check/mate suffix.
    pub fn san(&self, m: Move) -> String {
        let piece = self.board[m.from as usize].expect("SAN of a move from an empty square");
        let mut s = if self.is_castle(m) {
            if m.to > m.from { "O-O".to_string() } else { "O-O-O".to_string() }
        } else if piece.kind == Kind::Pawn {
            let mut s = String::new();
            if self.is_capture(m) {
                s.push((b'a' + m.from % 8) as char);
                s.push('x');
            }
            s += &square_name(m.to);
            if let Some(k) = m.promo {
                s.push('=');
                s.push(k.letter());
            }
            s
        } else {
            let mut s = piece.kind.letter().to_string();
            let rivals: Vec<Move> = self
                .legal_moves()
                .into_iter()
                .filter(|o| o.to == m.to && o.from != m.from && self.board[o.from as usize] == Some(piece))
                .collect();
            if !rivals.is_empty() {
                let same_file = rivals.iter().any(|o| file(o.from) == file(m.from));
                let same_rank = rivals.iter().any(|o| rank(o.from) == rank(m.from));
                if !same_file {
                    s.push((b'a' + m.from % 8) as char);
                } else if !same_rank {
                    s.push((b'1' + m.from / 8) as char);
                } else {
                    s += &square_name(m.from);
                }
            }
            if self.is_capture(m) {
                s.push('x');
            }
            s + &square_name(m.to)
        };
        let next = self.after_move(m);
        if next.in_check() {
            s.push(if next.has_legal_move() { '+' } else { '#' });
        }
        s
    }

    /// Zobrist-style hash of everything that matters for repetition: placement, side,
    /// castling rights and en passant square.
    pub fn hash(&self) -> u64 {
        let mut h = if self.side == Color::Black { ZOBRIST[768] } else { 0 };
        for (sq, p) in self.board.iter().enumerate() {
            if let Some(p) = p {
                h ^= ZOBRIST[(p.color.idx() * 6 + p.kind as usize) * 64 + sq];
            }
        }
        h ^= ZOBRIST[769 + self.castling as usize];
        if let Some(e) = self.ep {
            h ^= ZOBRIST[785 + (e % 8) as usize];
        }
        h
    }

    pub fn material(&self, c: Color) -> i32 {
        self.board.iter().flatten().filter(|p| p.color == c).map(|p| p.kind.value()).sum()
    }
}

/// Has the current position (last entry) occurred three times? `hashes` lists every
/// position of the game in order, including the current one.
pub fn is_threefold(hashes: &[u64]) -> bool {
    hashes.last().is_some_and(|h| hashes.iter().filter(|x| *x == h).count() >= 3)
}

const fn splitmix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

const ZOBRIST: [u64; 793] = {
    let mut t = [0u64; 793];
    let mut i = 0;
    while i < 793 {
        t[i] = splitmix(i as u64 * 7919 + 1);
        i += 1;
    }
    t
};

#[cfg(test)]
mod tests {
    use super::*;

    fn perft(p: &Position, depth: u32) -> u64 {
        if depth == 0 {
            return 1;
        }
        let moves = p.legal_moves();
        if depth == 1 {
            return moves.len() as u64;
        }
        moves.iter().map(|&m| perft(&p.after_move(m), depth - 1)).sum()
    }

    // Reference counts from the Chess Programming Wiki perft results.
    #[test]
    fn perft_start() {
        let p = Position::start();
        assert_eq!([1, 2, 3].map(|d| perft(&p, d)), [20, 400, 8902]);
    }

    #[test]
    fn perft_kiwipete() {
        let p = Position::from_fen("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1").unwrap();
        assert_eq!([1, 2, 3].map(|d| perft(&p, d)), [48, 2039, 97862]);
    }

    #[test]
    fn perft_position3_and_5() {
        let p3 = Position::from_fen("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1").unwrap();
        assert_eq!([1, 2, 3, 4].map(|d| perft(&p3, d)), [14, 191, 2812, 43238]);
        let p5 = Position::from_fen("rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8").unwrap();
        assert_eq!([1, 2, 3].map(|d| perft(&p5, d)), [44, 1486, 62379]);
    }

    #[test]
    fn mate_stalemate_and_draws() {
        let fools = Position::from_fen("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3").unwrap();
        assert_eq!(fools.status(), Status::Checkmate { winner: Color::Black });
        let stale = Position::from_fen("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1").unwrap();
        assert_eq!(stale.status(), Status::Stalemate);
        let kk = Position::from_fen("8/8/4k3/8/8/3NK3/8/8 w - - 0 1").unwrap();
        assert_eq!(kk.status(), Status::InsufficientMaterial);
        let fifty = Position::from_fen("8/8/4k3/8/8/3RK3/8/8 w - - 100 80").unwrap();
        assert_eq!(fifty.status(), Status::FiftyMoves);
    }

    #[test]
    fn san_cases() {
        let p = Position::start();
        let e4 = Move { from: 12, to: 28, promo: None };
        assert_eq!(p.san(e4), "e4");
        let p = Position::from_fen("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1").unwrap();
        assert_eq!(p.san(Move { from: 4, to: 6, promo: None }), "O-O");
        assert_eq!(p.san(Move { from: 0, to: 3, promo: None }), "Rd1");
        // Two knights can reach d2: file disambiguation.
        let p = Position::from_fen("4k3/8/8/8/8/8/8/1N2KN2 w - - 0 1").unwrap();
        assert_eq!(p.san(Move { from: 1, to: 11, promo: None }), "Nbd2");
        let p = Position::from_fen("4k3/P7/8/8/8/8/8/4K3 w - - 0 1").unwrap();
        assert_eq!(p.san(Move { from: 48, to: 56, promo: Some(Kind::Queen) }), "a8=Q+");
    }

    #[test]
    fn threefold_by_knight_shuffle() {
        let mut p = Position::start();
        let mut hashes = vec![p.hash()];
        let shuffle = [(6, 21), (62, 45), (21, 6), (45, 62)];
        for _ in 0..2 {
            for &(f, t) in &shuffle {
                p = p.after_move(Move { from: f, to: t, promo: None });
                hashes.push(p.hash());
            }
        }
        assert!(is_threefold(&hashes));
        assert!(!is_threefold(&hashes[..5]));
    }

    #[test]
    fn fen_rejects_garbage() {
        assert!(Position::from_fen("8/8/8 w - - 0 1").is_err());
        assert!(Position::from_fen("8/8/8/8/8/8/8/8 w - - 0 1").is_err()); // no kings
    }
}
