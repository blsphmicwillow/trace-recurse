//! Monte Carlo tree search (UCT) with random playouts that never fill their own eyes.
//! Reports ranked root moves with visit counts, win rates and 95% intervals.

use crate::{Board, PASS};
use baseline_ai::{Limits, SearchGame, SearchOutcome};
use game_core::Seat;
use game_core::analysis::{CandidateAction, ConfidenceBasis, ConfidenceEstimate, ConfidenceKind, Evaluation, SearchProgress};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

pub struct Rng(pub u64);

impl Rng {
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    pub fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }
}

/// Play random non-eye moves to the end; returns the final board.
fn playout(b: &mut Board, rng: &mut Rng) {
    let cap = 3 * b.points() as u32;
    let mut empties: Vec<u16> = Vec::with_capacity(b.points());
    let start = b.plies();
    while !b.is_over() && b.plies() - start < cap {
        let me = b.to_move();
        empties.clear();
        empties.extend((0..b.points() as u16).filter(|&p| b.raw(p) == 0));
        let mut chosen = tactical(b, rng).unwrap_or(PASS);
        // Otherwise try random empty points until one is legal and not an own eye.
        while chosen == PASS && !empties.is_empty() {
            let i = rng.below(empties.len());
            let p = empties.swap_remove(i);
            if !b.is_eye(p, me) && b.is_legal(p) {
                chosen = p;
                break;
            }
        }
        b.play(chosen);
    }
}

/// Playout tactics around the last move: capture an enemy group in atari, or extend an own
/// group that the last move put in atari (when that gains liberties).
fn tactical(b: &Board, rng: &mut Rng) -> Option<u16> {
    let last = b.last_move()?;
    if rng.below(10) == 0 {
        return None; // keep some randomness
    }
    let me = b.to_move();
    let mut near: Vec<u16> = b.neighbours(last).collect();
    near.push(last);
    for p in near.iter().copied().filter(|&p| b.stone(p) == Some(me.other())) {
        if let Some(lib) = b.atari_point(p).filter(|&l| b.is_legal(l)) {
            return Some(lib);
        }
    }
    for p in near.into_iter().filter(|&p| b.stone(p) == Some(me)) {
        if let Some(lib) = b.atari_point(p).filter(|&l| b.is_legal(l))
            && b.after(lib).group(lib).liberties > 1
        {
            return Some(lib);
        }
    }
    None
}

/// Average final owner of each point over `n` playouts: +1 black, -1 white.
pub fn ownership(b: &Board, n: u32, seed: u64) -> Vec<f32> {
    let mut rng = Rng(seed);
    let mut own = vec![0.0f32; b.points()];
    for _ in 0..n {
        let mut x = *b;
        x.passes = 0;
        playout(&mut x, &mut rng);
        for (p, o) in own.iter_mut().enumerate() {
            *o += match x.raw(p as u16) {
                1 => 1.0,
                2 => -1.0,
                _ => {
                    // Empty point after a playout: owned by whoever surrounds it.
                    let mut t = 0u8;
                    for nb in x.neighbours(p as u16) {
                        t |= x.raw(nb);
                    }
                    match t {
                        1 => 1.0,
                        2 => -1.0,
                        _ => 0.0,
                    }
                }
            };
        }
    }
    own.iter_mut().for_each(|o| *o /= n as f32);
    own
}

struct Node {
    mv: u16,
    children: Vec<u32>,
    expanded: bool,
    visits: u32,
    /// Wins for the player who played `mv`.
    wins: f32,
}

fn wins_for(b: &Board, s: Seat) -> f32 {
    let score = b.area_score();
    if (score > 0.0) == (s == Seat::First) { 1.0 } else { 0.0 }
}

/// Logit-scaled score so the shared win-probability curve gives back the sampled win rate.
fn eval_of(p: f32, scale: f32) -> Evaluation {
    let p = p.clamp(0.005, 0.995);
    Evaluation::Heuristic((scale * (p / (1.0 - p)).ln()) as i32)
}

/// UCT search from `root`. `limits.max_depth` is the playout budget. `focus` forces extra
/// playouts through one root move (analysis of a played move) until it has 150 visits.
pub fn mcts(
    root: &Board,
    limits: Limits,
    stop: &AtomicBool,
    scale: f32,
    focus: Option<u16>,
    mut on_progress: impl FnMut(&SearchProgress),
) -> Option<SearchOutcome<u16>> {
    let mut moves = Vec::new();
    root.legal_moves(&mut moves);
    if moves.is_empty() {
        return None;
    }
    let started = Instant::now();
    let me = root.to_move();
    let mut rng = Rng(root.hash() ^ 0x1234_5678);
    let mut nodes = vec![Node { mv: PASS, children: Vec::new(), expanded: false, visits: 0, wins: 0.0 }];
    let mut last_report = Instant::now();
    let mut best_before = None;
    let mut stable = 0;
    let mut playouts = 0u32;
    let mut max_depth = 0;
    let budget = limits.max_depth.max(50);
    let report = |nodes: &Vec<Node>, playouts: u32, max_depth: u32, stable: u32, finished: bool| -> SearchProgress {
        let mut kids: Vec<&Node> = nodes[0].children.iter().map(|&c| &nodes[c as usize]).filter(|n| n.visits > 0).collect();
        kids.sort_by_key(|n| std::cmp::Reverse(n.visits));
        let ranked = kids
            .iter()
            .take(12)
            .map(|n| {
                let p = n.wins / n.visits as f32;
                // Principal variation: follow the most visited child.
                let mut pv = vec![root.move_label(n.mv)];
                let mut b = root.after(n.mv);
                let mut cur = *n;
                while let Some(&next) = cur.children.iter().max_by_key(|&&c| nodes[c as usize].visits) {
                    let nn = &nodes[next as usize];
                    if nn.visits < 8 || pv.len() >= 6 {
                        break;
                    }
                    pv.push(b.move_label(nn.mv));
                    b = b.after(nn.mv);
                    cur = nn;
                }
                CandidateAction {
                    action_id: n.mv as u32,
                    label: root.move_label(n.mv),
                    evaluation: eval_of(p, scale),
                    outcome: ConfidenceEstimate { kind: ConfidenceKind::OutcomeProbability, value: p, basis: ConfidenceBasis::Sampled { samples: n.visits } },
                    standard_score: (p * 1000.0) as i32,
                    opponent_model_bonus: 0,
                    predicted_reply: pv.get(1).cloned(),
                    principal_variation: pv,
                }
            })
            .collect();
        SearchProgress {
            depth: max_depth,
            max_depth,
            nodes: playouts as u64,
            elapsed_ms: started.elapsed().as_millis() as u64,
            candidates_evaluated: kids.len() as u32,
            candidates_total: moves.len() as u32,
            ranked,
            stable_iterations: stable,
            finished,
        }
    };
    loop {
        let out_of_time = limits.time_ms.is_some_and(|t| started.elapsed().as_millis() as u64 >= t);
        let focus_done = focus.is_none_or(|f| nodes[0].children.iter().any(|&c| nodes[c as usize].mv == f && nodes[c as usize].visits >= 150));
        if stop.load(Ordering::Relaxed) || ((playouts >= budget || out_of_time) && focus_done && playouts >= 50) {
            break;
        }
        // Selection.
        let mut path = vec![0u32];
        let mut b = *root;
        loop {
            let id = *path.last().unwrap() as usize;
            if !nodes[id].expanded || b.is_over() {
                break;
            }
            let parent_visits = nodes[id].visits.max(1) as f32;
            let forced = (id == 0 && playouts.is_multiple_of(3) && !focus_done).then_some(focus).flatten();
            let next = nodes[id]
                .children
                .iter()
                .copied()
                .max_by(|&a, &c| {
                    let ucb = |k: u32| {
                        let n = &nodes[k as usize];
                        if forced == Some(n.mv) {
                            return f32::INFINITY;
                        }
                        if n.visits == 0 {
                            return 10.0 + (n.mv as f32 * 1e-4); // first-play urgency
                        }
                        n.wins / n.visits as f32 + 0.8 * (parent_visits.ln() / n.visits as f32).sqrt()
                    };
                    ucb(a).total_cmp(&ucb(c))
                })
                .unwrap();
            b.play(nodes[next as usize].mv);
            path.push(next);
        }
        // Expansion.
        let leaf = *path.last().unwrap() as usize;
        if !b.is_over() && (nodes[leaf].visits > 0 || leaf == 0) {
            let mut ms = Vec::new();
            if leaf == 0 {
                ms.clone_from(&moves)
            } else {
                b.legal_moves(&mut ms)
            }
            let first = nodes.len() as u32;
            for m in ms {
                // Prior: a move that captures starts with 6 virtual playouts at a 90% win rate.
                let captures = m != PASS && b.neighbours(m).any(|nb| b.stone(nb) == Some(b.to_move().other()) && b.group(nb).liberties == 1);
                let (v, w) = if captures { (6, 5.4) } else { (0, 0.0) };
                nodes.push(Node { mv: m, children: Vec::new(), expanded: false, visits: v, wins: w });
            }
            nodes[leaf].children = (first..nodes.len() as u32).collect();
            nodes[leaf].expanded = true;
        }
        max_depth = max_depth.max(path.len() as u32);
        // Simulation: a finished game in the tree still gets a playout, so dead stones are
        // resolved the same way as in the final scoring.
        let mut sim = b;
        sim.passes = 0;
        playout(&mut sim, &mut rng);
        playouts += 1;
        // Backpropagation.
        for (depth, &id) in path.iter().enumerate() {
            let n = &mut nodes[id as usize];
            n.visits += 1;
            // Node at depth d was reached by a move of the player to move at depth d-1.
            let mover = if depth % 2 == 1 { me } else { me.other() };
            n.wins += wins_for(&sim, mover);
        }
        if last_report.elapsed().as_millis() >= 100 {
            last_report = Instant::now();
            let best = nodes[0].children.iter().max_by_key(|&&c| nodes[c as usize].visits).map(|&c| nodes[c as usize].mv);
            stable = if best == best_before { stable + 1 } else { 0 };
            best_before = best;
            on_progress(&report(&nodes, playouts, max_depth, stable, false));
        }
    }
    let progress = report(&nodes, playouts, max_depth, stable, true);
    on_progress(&progress);
    let best = progress.ranked.first().map(|c| c.action_id as u16)?;
    Some(SearchOutcome { best, progress })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tactics_capture_and_search_avoids_the_edge() {
        // A three-stone white group in atari at (4,7) right after white's move nearby.
        let mut b = Board::new(9);
        let p = |r: u16, c: u16| r * 9 + c;
        for m in [p(3, 4), p(0, 0), p(3, 5), p(0, 8), p(3, 6), p(8, 0), p(5, 4), p(8, 8), p(5, 5), p(4, 4), p(5, 6), p(4, 5), p(4, 3), p(4, 6)] {
            b.play(m);
        }
        let mut rng = Rng(1);
        let hits = (0..50).filter(|_| tactical(&b, &mut rng) == Some(p(4, 7))).count();
        assert!(hits >= 40, "{hits}");
        let stop = AtomicBool::new(false);
        let out = mcts(&Board::new(9), Limits { max_depth: 3000, time_ms: None }, &stop, 50.0, None, |_| {}).unwrap();
        let (r, c) = (out.best / 9, out.best % 9);
        assert!((1..8).contains(&r) && (1..8).contains(&c), "opening on the edge: {}", out.best);
    }

    #[test]
    fn focus_gets_visits() {
        let b = Board::new(9);
        let stop = AtomicBool::new(false);
        let out = mcts(&b, Limits { max_depth: 200, time_ms: None }, &stop, 50.0, Some(0), |_| {}).unwrap();
        let corner = out.progress.ranked.iter().find(|c| c.action_id == 0);
        assert!(corner.is_some_and(|c| matches!(c.outcome.basis, ConfidenceBasis::Sampled { samples } if samples >= 150)));
    }
}
