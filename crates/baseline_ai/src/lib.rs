//! Layer A building block: a game-agnostic negamax search with alpha-beta pruning,
//! iterative deepening and a transposition table. It streams [`SearchProgress`] while it runs.
//!
//! Every root action is searched with a full window, so all candidate scores are exact for
//! the reached depth (not just bounds). That costs some speed but lets the UI show honest
//! evaluations for every candidate and lets the move classifier compare against real values.

use game_core::analysis::{CandidateAction, Evaluation, SearchProgress};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

pub const WIN: i32 = 1_000_000;
const MATE_BOUND: i32 = WIN - 10_000;
const INF: i32 = WIN + 1;

/// Game interface needed by the search. Positions are copy-make (`play` returns a new one).
pub trait SearchGame: Clone + Send + 'static {
    type Move: Copy + Eq + Send + Sync + std::fmt::Debug + 'static;

    /// Legal moves, best guesses first (move ordering matters for pruning).
    fn legal_moves(&self, out: &mut Vec<Self::Move>);
    fn after(&self, m: Self::Move) -> Self;
    /// `Some(true)` = side to move has lost, `Some(false)` = draw, `None` = game continues.
    fn terminal(&self) -> Option<bool>;
    /// Finished-game result for the side to move: negative loss, 0 draw, positive win.
    /// Override for games where the side to move can be the winner (Reversi).
    fn terminal_value(&self) -> Option<i32> {
        self.terminal().map(|lost| if lost { -1 } else { 0 })
    }
    /// Heuristic score for the side to move.
    fn evaluate(&self) -> i32;
    /// Leaf score given the current search window; games with a quiescence search use the
    /// window to cut off early. Defaults to [`SearchGame::evaluate`].
    fn evaluate_in_window(&self, _alpha: i32, _beta: i32) -> i32 {
        self.evaluate()
    }
    fn hash(&self) -> u64;
    fn move_id(m: Self::Move) -> u32;
    fn move_label(&self, m: Self::Move) -> String;
    /// Upper bound on plies until the game must end (`u32::MAX` if unbounded). When the search
    /// depth reaches it, the result is exact rather than heuristic.
    fn remaining_plies(&self) -> u32;
}

#[derive(Clone, Copy, Debug)]
pub struct Limits {
    pub max_depth: u32,
    pub time_ms: Option<u64>,
}

#[derive(Clone, Copy)]
enum Bound {
    Exact,
    Lower,
    Upper,
}

#[derive(Clone, Copy)]
struct Entry<M> {
    key: u64,
    depth: u32,
    score: i32,
    bound: Bound,
    best: Option<M>,
}

pub struct Searcher<G: SearchGame> {
    tt: Vec<Option<Entry<G::Move>>>,
    nodes: u64,
    start: Instant,
    deadline_ms: Option<u64>,
    aborted: bool,
    allow_abort: bool,
}

pub struct SearchOutcome<M> {
    pub best: M,
    pub progress: SearchProgress,
}

impl<G: SearchGame> Searcher<G> {
    pub fn new(tt_bits: u32) -> Self {
        Self {
            tt: vec![None; 1 << tt_bits],
            nodes: 0,
            start: Instant::now(),
            deadline_ms: None,
            aborted: false,
            allow_abort: false,
        }
    }

    fn slot(&self, key: u64) -> usize {
        (key as usize) & (self.tt.len() - 1)
    }

    fn to_eval(score: i32, exact: bool) -> Evaluation {
        if score >= MATE_BOUND {
            Evaluation::ForcedWin {
                plies: (WIN - score) as u32,
            }
        } else if score <= -MATE_BOUND {
            Evaluation::ForcedLoss {
                plies: (WIN + score) as u32,
            }
        } else if exact && score == 0 {
            Evaluation::ProvenDraw
        } else {
            Evaluation::Heuristic(score)
        }
    }

    /// Run iterative deepening from `root`. `on_progress` is called after every root action
    /// and every completed depth. Returns `None` only if `root` has no legal moves.
    pub fn search(
        &mut self,
        root: &G,
        limits: Limits,
        stop: &AtomicBool,
        win_scale: f32,
        mut on_progress: impl FnMut(&SearchProgress),
    ) -> Option<SearchOutcome<G::Move>> {
        let mut moves = Vec::new();
        root.legal_moves(&mut moves);
        if moves.is_empty() || root.terminal().is_some() {
            return None;
        }
        self.nodes = 0;
        self.start = Instant::now();
        self.deadline_ms = limits.time_ms;
        self.aborted = false;

        let max_depth = limits.max_depth.min(root.remaining_plies()).max(1);
        let mut progress = SearchProgress {
            max_depth,
            candidates_total: moves.len() as u32,
            ..Default::default()
        };
        let mut best_move = moves[0];
        let mut prev_best: Option<G::Move> = None;

        for depth in 1..=max_depth {
            // Don't start an iteration we probably can't finish.
            if depth > 1
                && let Some(t) = limits.time_ms
                && self.elapsed_ms() * 2 > t
            {
                break;
            }
            self.allow_abort = depth > 1;
            let exact = depth >= root.remaining_plies();
            let mut scored: Vec<(G::Move, i32)> = Vec::with_capacity(moves.len());
            progress.depth = depth;
            for (i, &m) in moves.iter().enumerate() {
                let child = root.after(m);
                let s = -self.negamax(&child, depth - 1, -INF, INF, 1, stop);
                if self.aborted || stop.load(Ordering::Relaxed) && depth > 1 {
                    self.aborted = true;
                    break;
                }
                scored.push((m, s));
                progress.candidates_evaluated = i as u32 + 1;
                progress.nodes = self.nodes;
                progress.elapsed_ms = self.elapsed_ms();
                on_progress(&progress);
            }
            if self.aborted {
                break; // keep the previous complete iteration
            }
            scored.sort_by_key(|&(_, s)| std::cmp::Reverse(s));
            moves = scored.iter().map(|&(m, _)| m).collect(); // better ordering next time
            best_move = scored[0].0;
            progress.stable_iterations = if prev_best == Some(best_move) {
                progress.stable_iterations + 1
            } else {
                0
            };
            prev_best = Some(best_move);
            progress.ranked = scored
                .iter()
                .map(|&(m, s)| self.candidate(root, m, s, exact, win_scale))
                .collect();
            progress.nodes = self.nodes;
            progress.elapsed_ms = self.elapsed_ms();
            on_progress(&progress);
            // Every candidate proven: deeper search can't change anything.
            if progress.ranked.iter().all(|c| c.evaluation.is_proven()) {
                break;
            }
            if stop.load(Ordering::Relaxed) {
                break;
            }
        }
        progress.finished = true;
        progress.depth = progress.depth.min(max_depth);
        // If the last iteration aborted, report the depth that actually completed.
        if self.aborted {
            progress.depth -= 1;
            progress.candidates_evaluated = progress.candidates_total;
        }
        progress.nodes = self.nodes;
        progress.elapsed_ms = self.elapsed_ms();
        on_progress(&progress);
        Some(SearchOutcome {
            best: best_move,
            progress,
        })
    }

    fn candidate(&self, root: &G, m: G::Move, s: i32, exact: bool, scale: f32) -> CandidateAction {
        let evaluation = Self::to_eval(s, exact);
        let pv = self.principal_variation(root, m, 8);
        CandidateAction {
            action_id: G::move_id(m),
            label: root.move_label(m),
            evaluation,
            outcome: evaluation.win_probability(scale),
            standard_score: s,
            opponent_model_bonus: 0,
            predicted_reply: pv.get(1).cloned(),
            principal_variation: pv,
        }
    }

    /// Follow transposition-table best moves from the position after `first`.
    fn principal_variation(&self, root: &G, first: G::Move, max_len: usize) -> Vec<String> {
        let mut pv = vec![root.move_label(first)];
        let mut pos = root.after(first);
        let mut legal = Vec::new();
        while pv.len() < max_len && pos.terminal().is_none() {
            let key = pos.hash();
            let Some(e) = self.tt[self.slot(key)].filter(|e| e.key == key) else {
                break;
            };
            let Some(m) = e.best else { break };
            legal.clear();
            pos.legal_moves(&mut legal);
            if !legal.contains(&m) {
                break;
            }
            pv.push(pos.move_label(m));
            pos = pos.after(m);
        }
        pv
    }

    fn elapsed_ms(&self) -> u64 {
        self.start.elapsed().as_millis() as u64
    }

    fn negamax(
        &mut self,
        pos: &G,
        depth: u32,
        mut alpha: i32,
        beta: i32,
        ply: i32,
        stop: &AtomicBool,
    ) -> i32 {
        self.nodes += 1;
        if self.allow_abort && self.nodes & 2047 == 0 {
            let late = self.deadline_ms.is_some_and(|t| self.elapsed_ms() >= t);
            if late || stop.load(Ordering::Relaxed) {
                self.aborted = true;
            }
        }
        if self.aborted {
            return 0;
        }
        if let Some(v) = pos.terminal_value() {
            return v.signum() * (WIN - ply);
        }
        if depth == 0 {
            return pos.evaluate_in_window(alpha, beta);
        }

        let key = pos.hash();
        let slot = self.slot(key);
        let mut tt_move = None;
        if let Some(e) = self.tt[slot].filter(|e| e.key == key) {
            tt_move = e.best;
            if e.depth >= depth {
                let s = from_tt(e.score, ply);
                match e.bound {
                    Bound::Exact => return s,
                    Bound::Lower if s >= beta => return s,
                    Bound::Upper if s <= alpha => return s,
                    _ => {}
                }
            }
        }

        let mut moves = Vec::with_capacity(8);
        pos.legal_moves(&mut moves);
        if let Some(tm) = tt_move
            && let Some(i) = moves.iter().position(|&m| m == tm)
        {
            moves[..=i].rotate_right(1);
        }

        let alpha0 = alpha;
        let mut best = -INF;
        let mut best_move = None;
        for m in moves {
            let s = -self.negamax(&pos.after(m), depth - 1, -beta, -alpha, ply + 1, stop);
            if self.aborted {
                return 0;
            }
            if s > best {
                best = s;
                best_move = Some(m);
            }
            alpha = alpha.max(s);
            if alpha >= beta {
                break;
            }
        }
        let bound = if best <= alpha0 {
            Bound::Upper
        } else if best >= beta {
            Bound::Lower
        } else {
            Bound::Exact
        };
        self.tt[slot] = Some(Entry {
            key,
            depth,
            score: to_tt(best, ply),
            bound,
            best: best_move,
        });
        best
    }
}

// Mate scores are stored relative to the node, not the root, so they stay valid on transposition.
fn to_tt(s: i32, ply: i32) -> i32 {
    if s >= MATE_BOUND {
        s + ply
    } else if s <= -MATE_BOUND {
        s - ply
    } else {
        s
    }
}

fn from_tt(s: i32, ply: i32) -> i32 {
    if s >= MATE_BOUND {
        s - ply
    } else if s <= -MATE_BOUND {
        s + ply
    } else {
        s
    }
}
