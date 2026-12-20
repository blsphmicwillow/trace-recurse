//! Battleship. Ruleset: 10x10 grids, fleet of five ships (5, 4, 3, 3, 2), ships placed
//! horizontally or vertically without overlapping (touching is allowed), one shot per
//! turn, and a sunk ship is announced and revealed in full.
//!
//! The AI never sees the opponent's `Fleet`: it reasons only from `Knowledge`, the public
//! record of shots, hits and sunk ships.

pub mod ai;
pub mod infer;

pub const N: usize = 10;
pub const CELLS: usize = N * N;
pub const FLEET: [u8; 5] = [5, 4, 3, 3, 2];
pub const NAMES: [&str; 5] = ["Carrier", "Battleship", "Cruiser", "Submarine", "Destroyer"];

pub fn cell_name(c: usize) -> String {
    format!("{}{}", (b'A' + (c % N) as u8) as char, c / N + 1)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Placement {
    pub len: u8,
    pub start: u8,
    pub horizontal: bool,
}

impl Placement {
    pub fn fits(&self) -> bool {
        let (r, c) = (self.start as usize / N, self.start as usize % N);
        if self.horizontal { c + self.len as usize <= N } else { r + self.len as usize <= N }
    }
    pub fn cells(&self) -> impl Iterator<Item = usize> + '_ {
        let step = if self.horizontal { 1 } else { N };
        (0..self.len as usize).map(move |i| self.start as usize + i * step)
    }
    pub fn mask(&self) -> u128 {
        self.cells().fold(0, |m, c| m | 1 << c)
    }
    /// All placements of a ship of length `len` on an empty board.
    pub fn all(len: u8) -> Vec<Placement> {
        (0..CELLS as u8)
            .flat_map(|s| [true, false].map(|h| Placement { len, start: s, horizontal: h }))
            .filter(|p| p.fits() && (len > 1 || p.horizontal))
            .collect()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shot {
    Miss,
    Hit,
    /// Index into the fleet of the ship that was sunk.
    Sunk(usize),
}

/// A player's own ships and the shots taken at them. Private to its owner.
#[derive(Clone, Debug, Default)]
pub struct Fleet {
    pub ships: Vec<Placement>,
    pub hits: u128,
    pub shots: u128,
}

impl Fleet {
    /// Validates a full placement: the standard fleet, on the board, no overlaps.
    pub fn new(ships: Vec<Placement>) -> Option<Fleet> {
        let mut lens: Vec<u8> = ships.iter().map(|p| p.len).collect();
        lens.sort_unstable_by(|a, b| b.cmp(a));
        let mut want = FLEET.to_vec();
        want.sort_unstable_by(|a, b| b.cmp(a));
        let mut occ = 0u128;
        for p in &ships {
            if !p.fits() || occ & p.mask() != 0 {
                return None;
            }
            occ |= p.mask();
        }
        (lens == want).then_some(Fleet { ships, hits: 0, shots: 0 })
    }
    pub fn occupied(&self) -> u128 {
        self.ships.iter().fold(0, |m, p| m | p.mask())
    }
    pub fn sunk(&self, i: usize) -> bool {
        let m = self.ships[i].mask();
        self.hits & m == m
    }
    pub fn all_sunk(&self) -> bool {
        (0..self.ships.len()).all(|i| self.sunk(i))
    }
    /// Fire at a cell. Returns None if the cell was already shot.
    pub fn fire(&mut self, c: usize) -> Option<Shot> {
        let bit = 1u128 << c;
        if self.shots & bit != 0 {
            return None;
        }
        self.shots |= bit;
        let Some(i) = self.ships.iter().position(|p| p.mask() & bit != 0) else { return Some(Shot::Miss) };
        self.hits |= bit;
        Some(if self.sunk(i) { Shot::Sunk(i) } else { Shot::Hit })
    }
    /// Random legal fleet. `weight(placement)` biases the choice (1.0 = uniform).
    pub fn random(rng: &mut Rng, weight: impl Fn(&Placement) -> f64) -> Fleet {
        loop {
            let mut ships = Vec::new();
            let mut occ = 0u128;
            for len in FLEET {
                let opts: Vec<(Placement, f64)> = Placement::all(len).into_iter().filter(|p| occ & p.mask() == 0).map(|p| (p, weight(&p))).collect();
                if opts.is_empty() {
                    break;
                }
                let p = rng.pick(&opts);
                occ |= p.mask();
                ships.push(p);
            }
            if let Some(f) = Fleet::new(ships) {
                return f;
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mark {
    Unknown,
    Miss,
    /// Hit on a ship that is not sunk yet.
    Hit,
    /// Part of a revealed sunk ship.
    Sunk,
}

/// What the shooter knows about the opponent's board: public information only.
#[derive(Clone, Debug)]
pub struct Knowledge {
    pub marks: [Mark; CELLS],
    /// Lengths of ships not yet sunk.
    pub remaining: Vec<u8>,
}

impl Default for Knowledge {
    fn default() -> Self {
        Knowledge { marks: [Mark::Unknown; CELLS], remaining: FLEET.to_vec() }
    }
}

impl Knowledge {
    /// Record the announced result of a shot. A sinking reveals that ship's cells.
    pub fn record(&mut self, c: usize, shot: Shot, revealed: Option<Placement>) {
        match shot {
            Shot::Miss => self.marks[c] = Mark::Miss,
            Shot::Hit => self.marks[c] = Mark::Hit,
            Shot::Sunk(_) => {
                let p = revealed.expect("a sunk ship is revealed");
                for x in p.cells() {
                    self.marks[x] = Mark::Sunk;
                }
                if let Some(i) = self.remaining.iter().position(|&l| l == p.len) {
                    self.remaining.remove(i);
                }
            }
        }
    }
    pub fn unknown(&self) -> impl Iterator<Item = usize> + '_ {
        (0..CELLS).filter(|&c| self.marks[c] == Mark::Unknown)
    }
    pub fn mask(&self, m: Mark) -> u128 {
        (0..CELLS).filter(|&c| self.marks[c] == m).fold(0, |a, c| a | 1 << c)
    }
    pub fn shots(&self) -> usize {
        self.marks.iter().filter(|&&m| m != Mark::Unknown).count()
    }
}

/// One side of a match: own fleet plus knowledge of the opponent's.
#[derive(Clone, Debug)]
pub struct Side {
    pub fleet: Fleet,
    pub knowledge: Knowledge,
    pub shots: Vec<(usize, Shot)>,
}

#[derive(Clone, Debug)]
pub struct Game {
    pub sides: [Side; 2],
    /// 0 = human, 1 = AI.
    pub to_move: usize,
}

impl Game {
    pub fn new(human: Fleet, ai: Fleet) -> Self {
        let side = |f| Side { fleet: f, knowledge: Knowledge::default(), shots: Vec::new() };
        Game { sides: [side(human), side(ai)], to_move: 0 }
    }
    /// The side to move fires at the opponent. Returns the shot, or None if illegal.
    pub fn fire(&mut self, c: usize) -> Option<Shot> {
        let (me, them) = (self.to_move, 1 - self.to_move);
        if self.winner().is_some() || c >= CELLS {
            return None;
        }
        let shot = self.sides[them].fleet.fire(c)?;
        let revealed = match shot {
            Shot::Sunk(i) => Some(self.sides[them].fleet.ships[i]),
            _ => None,
        };
        self.sides[me].knowledge.record(c, shot, revealed);
        self.sides[me].shots.push((c, shot));
        // Standard rules: turns alternate regardless of a hit.
        self.to_move = them;
        Some(shot)
    }
    pub fn winner(&self) -> Option<usize> {
        (0..2).find(|&s| self.sides[1 - s].fleet.all_sunk())
    }
}

#[derive(Clone)]
pub struct Rng(pub u64);

impl Rng {
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    pub fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    pub fn pick<T: Copy>(&mut self, opts: &[(T, f64)]) -> T {
        let total: f64 = opts.iter().map(|o| o.1).sum();
        let mut x = self.unit() * total;
        for &(t, w) in opts {
            if x < w {
                return t;
            }
            x -= w;
        }
        opts.last().expect("options").0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn placements_and_validation() {
        assert_eq!(Placement::all(5).len(), 2 * 10 * 6);
        let ok = vec![
            Placement { len: 5, start: 0, horizontal: true },
            Placement { len: 4, start: 10, horizontal: true },
            Placement { len: 3, start: 20, horizontal: true },
            Placement { len: 3, start: 30, horizontal: true },
            Placement { len: 2, start: 40, horizontal: true },
        ];
        assert!(Fleet::new(ok.clone()).is_some());
        let mut overlap = ok.clone();
        overlap[4] = Placement { len: 2, start: 0, horizontal: false };
        assert!(Fleet::new(overlap).is_none());
        let mut off = ok;
        off[0] = Placement { len: 5, start: 8, horizontal: true };
        assert!(Fleet::new(off).is_none());
    }

    #[test]
    fn firing_sinks_and_wins() {
        let mut rng = Rng(4);
        let target = Fleet::random(&mut rng, |_| 1.0);
        let mut g = Game::new(Fleet::random(&mut rng, |_| 1.0), target.clone());
        let cells: Vec<usize> = target.ships.iter().flat_map(|p| p.cells().collect::<Vec<_>>()).collect();
        let mut sunk = 0;
        for (i, &c) in cells.iter().enumerate() {
            assert_eq!(g.to_move, 0);
            if let Some(Shot::Sunk(_)) = g.fire(c) {
                sunk += 1;
            }
            if i + 1 < cells.len() {
                // The AI shoots somewhere new each turn.
                let free = (0..CELLS).find(|&x| g.sides[1].knowledge.marks[x] == Mark::Unknown).unwrap();
                g.fire(free);
            }
        }
        assert_eq!(sunk, 5);
        assert_eq!(g.winner(), Some(0));
        assert!(g.sides[0].knowledge.remaining.is_empty());
        assert!(g.fire(0).is_none());
    }
}
