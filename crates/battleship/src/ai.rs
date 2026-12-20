//! AI policies on top of the posterior: shot choice per difficulty, and adaptive fleet
//! placement that avoids the cells a player tends to shoot early.

use crate::infer::Posterior;
use crate::{CELLS, Fleet, Knowledge, Rng};

/// Pick a target. `temperature` 0 plays the most likely cell; higher values sample from
/// P(ship)^(1/temperature), so weaker levels still shoot where ships are plausible.
pub fn choose(post: &Posterior, k: &Knowledge, temperature: f64, rng: &mut Rng) -> Option<usize> {
    let ranked = post.ranked(k);
    if temperature <= 0.0 {
        return ranked.first().map(|x| x.0);
    }
    let opts: Vec<(usize, f64)> = ranked.iter().map(|&(c, p)| (c, (p.max(1e-4)).powf(1.0 / temperature))).collect();
    (!opts.is_empty()).then(|| rng.pick(&opts))
}

/// Expected number of the player's early shots that would land on this fleet, given the
/// player's normalised early-shot frequencies.
pub fn exposure(f: &Fleet, heat: &[f64; CELLS]) -> f64 {
    f.ships.iter().flat_map(|p| p.cells().collect::<Vec<_>>()).map(|c| heat[c]).sum()
}

/// Among `tries` random fleets, the one least exposed to the player's early shots.
/// Returns the fleet and its exposure next to the average random exposure, so the gain
/// can be reported honestly.
pub fn avoiding(heat: &[f64; CELLS], rng: &mut Rng, tries: usize) -> (Fleet, f64, f64) {
    let mut best: Option<(Fleet, f64)> = None;
    let mut total = 0.0;
    for _ in 0..tries.max(1) {
        let f = Fleet::random(rng, |_| 1.0);
        let e = exposure(&f, heat);
        total += e;
        if best.as_ref().is_none_or(|b| e < b.1) {
            best = Some((f, e));
        }
    }
    let (f, e) = best.expect("at least one fleet");
    (f, e, total / tries.max(1) as f64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::N;

    #[test]
    fn avoiding_moves_ships_away_from_hot_cells() {
        let mut heat = [0.0; CELLS];
        for (c, h) in heat.iter_mut().enumerate() {
            if c % N < 5 {
                *h = 1.0; // the player always opens on the left half
            }
        }
        let (f, e, avg) = avoiding(&heat, &mut Rng(8), 300);
        assert!(e < avg * 0.5, "chosen {e} vs average {avg}");
        assert!(f.ships.iter().flat_map(|p| p.cells().collect::<Vec<_>>()).filter(|c| c % N < 5).count() <= 3);
    }
}
