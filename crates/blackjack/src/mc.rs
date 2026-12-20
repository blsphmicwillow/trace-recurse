//! Monte Carlo check of an action's value: deal the unknown cards at random from the
//! unseen composition (without replacement), play on with the DP policy, and report the
//! sample mean with its standard error.

use crate::ev::Solver;
use crate::{Action, Rng, View, value};

#[derive(Clone, Copy, Debug)]
pub struct Sampled {
    pub mean: f64,
    pub std_err: f64,
    pub n: u32,
}

fn draw(deck: &mut [u16; 10], rng: &mut Rng) -> u8 {
    let t: u64 = deck.iter().map(|&x| x as u64).sum();
    let mut x = rng.below(t.max(1));
    for (i, c) in deck.iter_mut().enumerate() {
        if x < *c as u64 {
            *c -= 1;
            return i as u8 + 1;
        }
        x -= *c as u64;
    }
    10
}

fn play_on(mut cards: Vec<u8>, deck: &mut [u16; 10], solver: &mut Solver, rng: &mut Rng) -> u8 {
    loop {
        let (s, ace) = vals_sum(&cards);
        if s > 21 || solver.stand(s, ace) >= solver.hit(s, ace) {
            return vals_total(&cards);
        }
        cards.push(draw(deck, rng));
    }
}

fn vals_sum(v: &[u8]) -> (u8, bool) {
    v.iter().fold((0, false), |(s, a), &x| (s + x, a || x == 1))
}

fn vals_total(v: &[u8]) -> u8 {
    let (s, a) = vals_sum(v);
    if a && s + 10 <= 21 { s + 10 } else { s }
}

fn dealer_play(up: u8, deck: &mut [u16; 10], rng: &mut Rng) -> u8 {
    // Redraw the hole card until it is not a blackjack (the dealer has already peeked).
    let hole = loop {
        let h = draw(deck, rng);
        if !((up == 1 && h == 10) || (up == 10 && h == 1)) {
            break h;
        }
        deck[h as usize - 1] += 1;
    };
    let mut d = vec![up, hole];
    while vals_total(&d) < 17 {
        d.push(draw(deck, rng));
    }
    vals_total(&d)
}

fn result(p: u8, d: u8) -> f64 {
    if p > 21 {
        -1.0
    } else if d > 21 || p > d {
        1.0
    } else if p == d {
        0.0
    } else {
        -1.0
    }
}

pub fn sample(v: &View, a: Action, n: u32, seed: u64) -> Sampled {
    let mut rng = Rng(seed);
    let mut solver = Solver::new(value(v.up), &v.unseen);
    let start: Vec<u8> = v.cards.iter().map(|&c| value(c)).collect();
    let up = value(v.up);
    let (mut sum, mut sq) = (0.0, 0.0);
    for _ in 0..n {
        let mut deck = v.unseen;
        let x = match a {
            Action::Surrender => -0.5,
            Action::Stand => {
                let d = dealer_play(up, &mut deck, &mut rng);
                result(vals_total(&start), d)
            }
            Action::Hit => {
                let mut c = start.clone();
                c.push(draw(&mut deck, &mut rng));
                let p = play_on(c, &mut deck, &mut solver, &mut rng);
                if p > 21 { -1.0 } else { result(p, dealer_play(up, &mut deck, &mut rng)) }
            }
            Action::Double => {
                let mut c = start.clone();
                c.push(draw(&mut deck, &mut rng));
                let p = vals_total(&c);
                2.0 * if p > 21 { -1.0 } else { result(p, dealer_play(up, &mut deck, &mut rng)) }
            }
            Action::Split => {
                let mut totals = Vec::new();
                for _ in 0..2 {
                    let c = vec![start[0], draw(&mut deck, &mut rng)];
                    totals.push(if start[0] == 1 { vals_total(&c) } else { play_on(c, &mut deck, &mut solver, &mut rng) });
                }
                let d = if totals.iter().all(|&t| t > 21) { 0 } else { dealer_play(up, &mut deck, &mut rng) };
                totals.iter().map(|&t| result(t, d)).sum()
            }
        };
        sum += x;
        sq += x * x;
    }
    let mean = sum / n as f64;
    let var = (sq / n as f64 - mean * mean).max(0.0);
    Sampled { mean, std_err: (var / n as f64).sqrt(), n }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::full_shoe;

    #[test]
    fn agrees_with_dp_within_error() {
        let v = View { cards: vec![9, 5], up: 9, unseen: full_shoe(), can_double: true, can_split: false, can_surrender: true };
        let dp = crate::ev::evaluate(&v);
        for a in [Action::Stand, Action::Hit, Action::Double] {
            let s = sample(&v, a, 40_000, 11);
            let exact = dp.iter().find(|x| x.0 == a).unwrap().1;
            assert!((s.mean - exact).abs() < 4.0 * s.std_err + 0.01, "{a:?} mc {} dp {exact}", s.mean);
        }
    }
}
