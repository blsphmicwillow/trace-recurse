//! Shared, rendering-independent types used by every game, AI engine and the UI.
//!
//! The analysis types here form the "analysis event system" (spec §12): engines stream
//! [`SearchProgress`] while thinking, and every completed move gets a [`MoveAnalysis`].

pub mod analysis;
pub mod stats;
pub mod taunt;

use serde::{Deserialize, Serialize};

/// Which seat a participant occupies. `First` always moves first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Seat {
    First,
    Second,
}

impl Seat {
    pub fn other(self) -> Self {
        match self {
            Seat::First => Seat::Second,
            Seat::Second => Seat::First,
        }
    }
}

/// Who controls a seat.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Participant {
    Human,
    Ai,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GameKind {
    ConnectFour,
    Chess,
    AirHockey,
    Billiards,
    Reversi,
    Gomoku,
    Checkers,
    Go,
    Rps,
    Cipher,
    Equilibrium,
    Blackjack,
    Battleship,
}

/// AI strength setting shared by every game; each game maps it to its own search limits.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Difficulty {
    Easy,
    Medium,
    Hard,
    Expert,
}

impl Difficulty {
    pub const ALL: [Difficulty; 4] = [Difficulty::Easy, Difficulty::Medium, Difficulty::Hard, Difficulty::Expert];

    pub fn name(self) -> &'static str {
        match self {
            Difficulty::Easy => "Easy",
            Difficulty::Medium => "Medium",
            Difficulty::Hard => "Hard",
            Difficulty::Expert => "Expert",
        }
    }

    pub fn next(self) -> Self {
        Self::ALL[(self as usize + 1) % Self::ALL.len()]
    }
}

/// Final result of a match from the point of view of the seats.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Outcome {
    Win(Seat),
    Draw,
}
