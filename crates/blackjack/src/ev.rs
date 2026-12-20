//! Exact expected values by dynamic programming over the unseen-card composition.
//! shortcut: card probabilities are held fixed during a hand (no removal as cards are
//! drawn within the hand); the Monte Carlo check in `mc` samples without replacement.

use crate::{Action, View, value};

pub type Probs = [f64; 10];

pub fn probs(unseen: &[u16; 10]) -> Probs {
    let t: f64 = unseen.iter().map(|&x| x as f64).sum::<f64>().max(1.0);
    std::array::from_fn(|i| unseen[i] as f64 / t)
}

/// Dealer final totals: index 0..5 = 17..21, 5 = bust. Conditioned on no dealer blackjack.
pub fn dealer_dist(up: u8, p: &Probs) -> [f64; 6] {
    let mut out = [0.0; 6];
    // Hole card, excluding the card that would make a blackjack (the dealer has peeked).
    let mut hole = *p;
    match up {
        1 => hole[9] = 0.0,
        10 => hole[0] = 0.0,
        _ => {}
    }
    let t: f64 = hole.iter().sum();
    for (i, &q) in hole.iter().enumerate() {
        if q > 0.0 {
            let v = i as u8 + 1;
            dealer_rec(up + v, up == 1 || v == 1, q / t, p, &mut out);
        }
    }
    out
}

fn dealer_rec(s: u8, ace: bool, prob: f64, p: &Probs, out: &mut [f64; 6]) {
    let tot = if ace && s + 10 <= 21 { s + 10 } else { s };
    if tot > 21 {
        out[5] += prob;
        return;
    }
    if tot >= 17 {
        out[(tot - 17) as usize] += prob;
        return;
    }
    for (i, &q) in p.iter().enumerate() {
        if q > 0.0 {
            let v = i as u8 + 1;
            dealer_rec(s + v, ace || v == 1, prob * q, p, out);
        }
    }
}

pub fn stand_ev(tot: u8, d: &[f64; 6]) -> f64 {
    if tot > 21 {
        return -1.0;
    }
    let mut ev = d[5];
    for (i, &q) in d[..5].iter().enumerate() {
        let dt = 17 + i as u8;
        ev += q * (tot as i32 - dt as i32).signum() as f64;
    }
    ev
}

fn tot(s: u8, ace: bool) -> u8 {
    if ace && s + 10 <= 21 { s + 10 } else { s }
}

/// Expected values for a hand state under optimal hit/stand play afterwards.
pub struct Solver {
    p: Probs,
    d: [f64; 6],
    memo: [[f64; 2]; 32],
}

impl Solver {
    pub fn new(up: u8, unseen: &[u16; 10]) -> Self {
        let p = probs(unseen);
        Solver { d: dealer_dist(up, &p), p, memo: [[f64::NAN; 2]; 32] }
    }
    pub fn dealer(&self) -> &[f64; 6] {
        &self.d
    }
    /// Best of hit and stand from hard sum `s` with or without an ace.
    pub fn best(&mut self, s: u8, ace: bool) -> f64 {
        if s > 21 {
            return -1.0;
        }
        let m = self.memo[s as usize][ace as usize];
        if !m.is_nan() {
            return m;
        }
        let v = stand_ev(tot(s, ace), &self.d).max(self.hit(s, ace));
        self.memo[s as usize][ace as usize] = v;
        v
    }
    pub fn hit(&mut self, s: u8, ace: bool) -> f64 {
        let p = self.p;
        (0..10).map(|i| p[i] * if s + i as u8 + 1 > 21 { -1.0 } else { self.best(s + i as u8 + 1, ace || i == 0) }).sum()
    }
    pub fn stand(&self, s: u8, ace: bool) -> f64 {
        stand_ev(tot(s, ace), &self.d)
    }
    pub fn double(&self, s: u8, ace: bool) -> f64 {
        2.0 * (0..10).map(|i| self.p[i] * self.stand(s + i as u8 + 1, ace || i == 0)).sum::<f64>()
    }
    /// EV of splitting a pair of `v` (total over both hands).
    pub fn split(&mut self, v: u8) -> f64 {
        let p = self.p;
        let one: f64 = (0..10)
            .map(|i| {
                let (s, ace) = (v + i as u8 + 1, v == 1 || i == 0);
                if v == 1 { p[i] * self.stand(s, ace) } else { p[i] * self.best(s, ace).max(self.double(s, ace)) }
            })
            .sum();
        2.0 * one
    }
}

/// EV (in units of the original bet) of each legal action.
pub fn evaluate(v: &View) -> Vec<(Action, f64)> {
    let mut s = Solver::new(value(v.up), &v.unseen);
    let (sum, ace) = crate::sum(&v.cards);
    v.legal()
        .into_iter()
        .map(|a| {
            let ev = match a {
                Action::Hit => s.hit(sum, ace),
                Action::Stand => s.stand(sum, ace),
                Action::Double => s.double(sum, ace),
                Action::Split => s.split(value(v.cards[0])),
                Action::Surrender => -0.5,
            };
            (a, ev)
        })
        .collect()
}

pub fn best_action(v: &View) -> Action {
    evaluate(v).into_iter().max_by(|a, b| a.1.total_cmp(&b.1)).map_or(Action::Stand, |x| x.0)
}

/// Basic strategy for a fresh shoe (what a player who ignores the count would do).
pub fn basic_action(v: &View) -> Action {
    best_action(&View { unseen: crate::full_shoe(), ..v.clone() })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::full_shoe;

    fn view(cards: &[u8], up: u8) -> View {
        View {
            cards: cards.to_vec(),
            up,
            unseen: full_shoe(),
            can_double: cards.len() == 2,
            can_split: cards.len() == 2 && value(cards[0]) == value(cards[1]),
            can_surrender: cards.len() == 2,
        }
    }

    // Card ids: rank r (0 = ace) of spades is r.
    #[test]
    fn matches_basic_strategy() {
        assert_eq!(best_action(&view(&[5, 4], 5)), Action::Double); // 11 vs 6
        assert_eq!(best_action(&view(&[9, 9], 5)), Action::Stand); // 20 vs 6
        assert_eq!(best_action(&view(&[0, 0], 9)), Action::Split); // A A vs 10
        assert_eq!(best_action(&view(&[7, 7], 5)), Action::Split); // 8 8 vs 6
        assert_eq!(best_action(&view(&[9, 1], 1)), Action::Hit); // 12 vs 2
        assert_eq!(best_action(&view(&[9, 1], 3)), Action::Stand); // 12 vs 4
        assert_eq!(best_action(&view(&[9, 5], 9)), Action::Surrender); // 16 vs 10
        assert_eq!(best_action(&view(&[0, 6], 1)), Action::Stand); // soft 18 vs 2 (S17)
        assert_eq!(best_action(&view(&[0, 6], 8)), Action::Hit); // soft 18 vs 9
    }

    #[test]
    fn known_values() {
        // Stand on 16 vs 10, infinite deck, peek: about -0.54.
        let ev = evaluate(&view(&[9, 5], 9));
        let stand = ev.iter().find(|x| x.0 == Action::Stand).unwrap().1;
        assert!((stand + 0.54).abs() < 0.02, "{stand}");
        let d = dealer_dist(6, &probs(&full_shoe()));
        assert!((d.iter().sum::<f64>() - 1.0).abs() < 1e-9);
        assert!((d[5] - 0.42).abs() < 0.03, "dealer bust with 6 up {}", d[5]);
    }
}
