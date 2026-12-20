//! Bayesian targeting. The posterior over the opponent's fleet is approximated by
//! sampling whole fleets from the prior and keeping those consistent with the public
//! record (rejection sampling, so accepted samples follow the exact posterior under the
//! prior). The probability that a cell holds a ship is its share of accepted samples.

use crate::{CELLS, Knowledge, Mark, N, Placement, Rng};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

/// Per-cell placement prior: a placement's weight is the product of its cells' weights.
/// All ones is the uniform (non-adaptive) prior.
#[derive(Clone, Debug)]
pub struct Prior(pub [f64; CELLS]);

impl Default for Prior {
    fn default() -> Self {
        Prior([1.0; CELLS])
    }
}

impl Prior {
    /// From observed occupancy frequencies (0..1 per cell) of the player's past fleets,
    /// shrunk toward uniform by `strength` (0 = uniform, 1 = full trust).
    pub fn learned(occupancy: &[f64; CELLS], strength: f64) -> Prior {
        let mean = occupancy.iter().sum::<f64>() / CELLS as f64;
        if mean <= 0.0 {
            return Prior::default();
        }
        Prior(std::array::from_fn(|c| (occupancy[c] / mean).clamp(0.2, 5.0).powf(strength)))
    }
    pub fn weight(&self, p: &Placement) -> f64 {
        p.cells().map(|c| self.0[c]).product()
    }
}

#[derive(Clone, Debug)]
pub struct Posterior {
    /// P(ship) per cell; 0 for cells already resolved.
    pub p: [f64; CELLS],
    /// Accepted (consistent) samples behind the estimate.
    pub samples: u32,
    pub tries: u64,
    pub ms: u64,
    /// True when no joint sample was accepted and single-ship counts were used instead.
    pub fallback: bool,
}

impl Posterior {
    pub fn ranked(&self, k: &Knowledge) -> Vec<(usize, f64)> {
        let mut v: Vec<(usize, f64)> = k.unknown().map(|c| (c, self.p[c])).collect();
        v.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        v
    }
    pub fn best(&self, k: &Knowledge) -> Option<(usize, f64)> {
        self.ranked(k).first().copied()
    }
}

pub struct Budget {
    pub samples: u32,
    pub ms: u64,
}

struct Table {
    opts: Vec<Placement>,
    cum: Vec<f64>,
}

pub fn posterior(k: &Knowledge, prior: &Prior, budget: &Budget, rng: &mut Rng, stop: &AtomicBool, mut progress: impl FnMut(u32, u64)) -> Posterior {
    let start = Instant::now();
    let blocked = k.mask(Mark::Miss) | k.mask(Mark::Sunk);
    let hits = k.mask(Mark::Hit);
    // Longest ships first: they are the most constrained.
    let mut lens = k.remaining.clone();
    lens.sort_unstable_by(|a, b| b.cmp(a));
    let tables: Vec<Table> = lens
        .iter()
        .map(|&len| {
            let opts: Vec<Placement> = Placement::all(len).into_iter().filter(|p| p.mask() & blocked == 0).collect();
            let mut acc = 0.0;
            let cum = opts
                .iter()
                .map(|p| {
                    acc += prior.weight(p);
                    acc
                })
                .collect();
            Table { opts, cum }
        })
        .collect();
    let mut counts = [0u32; CELLS];
    let (mut accepted, mut tries) = (0u32, 0u64);
    if tables.iter().all(|t| !t.opts.is_empty()) {
        'outer: while accepted < budget.samples {
            if tries.is_multiple_of(4096) {
                if stop.load(Ordering::Relaxed) || start.elapsed().as_millis() as u64 >= budget.ms {
                    break;
                }
                if tries.is_multiple_of(65_536) {
                    progress(accepted, tries);
                }
            }
            tries += 1;
            let mut occ = 0u128;
            for t in &tables {
                let x = rng.unit() * t.cum.last().copied().unwrap_or(0.0);
                let i = t.cum.partition_point(|&c| c <= x).min(t.opts.len() - 1);
                let m = t.opts[i].mask();
                if occ & m != 0 {
                    continue 'outer;
                }
                occ |= m;
            }
            if occ & hits != hits {
                continue;
            }
            accepted += 1;
            let mut rest = occ & !hits;
            while rest != 0 {
                let c = rest.trailing_zeros() as usize;
                counts[c] += 1;
                rest &= rest - 1;
            }
        }
    }
    let mut p = [0.0; CELLS];
    let fallback = accepted == 0;
    if fallback {
        // Single-ship placement counts, favouring placements through known hits.
        let mut w = [0.0f64; CELLS];
        for t in &tables {
            for pl in &t.opts {
                let through = (pl.mask() & hits).count_ones() as f64;
                let weight = prior.weight(pl) * (1.0 + 20.0 * through);
                for c in pl.cells() {
                    w[c] += weight;
                }
            }
        }
        let total: f64 = k.unknown().map(|c| w[c]).sum();
        for c in k.unknown() {
            p[c] = if total > 0.0 { w[c] / total } else { 0.0 };
        }
    } else {
        for c in k.unknown() {
            p[c] = counts[c] as f64 / accepted as f64;
        }
    }
    Posterior { p, samples: accepted, tries, ms: start.elapsed().as_millis() as u64, fallback }
}

/// Cells on the checkerboard parity that every remaining ship must touch.
pub fn on_parity(c: usize) -> bool {
    (c / N + c % N).is_multiple_of(2)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Fleet, Game};

    fn run(k: &Knowledge, prior: &Prior, seed: u64) -> Posterior {
        posterior(k, prior, &Budget { samples: 20_000, ms: 5_000 }, &mut Rng(seed), &AtomicBool::new(false), |_, _| {})
    }

    #[test]
    fn empty_board_favours_the_centre() {
        let post = run(&Knowledge::default(), &Prior::default(), 1);
        assert!(post.p[44] > post.p[0] * 1.5, "centre {} corner {}", post.p[44], post.p[0]);
        assert!(!post.fallback);
    }

    #[test]
    fn a_hit_raises_its_neighbours() {
        let mut k = Knowledge::default();
        k.marks[44] = Mark::Hit;
        let post = run(&k, &Prior::default(), 2);
        let best = post.best(&k).unwrap().0;
        assert!([34, 43, 45, 54].contains(&best), "best {best}");
        assert!(post.p[45] > 0.3);
    }

    #[test]
    fn learned_prior_shifts_the_estimate() {
        let mut occ = [0.05; CELLS];
        occ[..N].fill(0.9); // a player who always uses the top row
        let post = run(&Knowledge::default(), &Prior::learned(&occ, 1.0), 3);
        assert!(post.p[3] > post.p[55], "top {} middle {}", post.p[3], post.p[55]);
    }

    #[test]
    fn bayesian_ai_beats_random_play() {
        let mut total = [0usize; 2];
        for seed in 0..6u64 {
            let mut rng = Rng(seed);
            let target = Fleet::random(&mut rng, |_| 1.0);
            // Bayesian shooter.
            let mut g = Game::new(Fleet::random(&mut rng, |_| 1.0), target.clone());
            let mut shots = 0;
            while !g.sides[1].fleet.all_sunk() {
                let k = g.sides[0].knowledge.clone();
                let post = posterior(&k, &Prior::default(), &Budget { samples: 1500, ms: 500 }, &mut rng, &AtomicBool::new(false), |_, _| {});
                g.to_move = 0;
                g.fire(post.best(&k).unwrap().0);
                shots += 1;
            }
            total[0] += shots;
            // Random shooter.
            let mut f = target;
            let mut order: Vec<usize> = (0..CELLS).collect();
            for i in (1..CELLS).rev() {
                order.swap(i, (rng.next_u64() % (i as u64 + 1)) as usize);
            }
            let n = order.iter().position(|&c| {
                f.fire(c);
                f.all_sunk()
            });
            total[1] += n.unwrap() + 1;
        }
        // Random play needs about 95 shots; Bayesian targeting needs far fewer.
        assert!(total[0] * 3 < total[1] * 2, "bayes {} random {}", total[0], total[1]);
    }
}
