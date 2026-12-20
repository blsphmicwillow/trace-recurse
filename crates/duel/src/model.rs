//! Online sequence prediction for small alphabets: an ensemble of experts (frequency,
//! Markov order 1 and 2, reaction to the last outcome, reaction to the opponent's last
//! action) mixed by exponentially weighted log-loss with a fixed share for adaptation.

pub use crate::Model;
use std::collections::VecDeque;

const DECAY: f32 = 0.97;
const ETA: f32 = 1.0;
const SHARE: f32 = 0.03;
pub const WINDOW: usize = 24;
pub const EXPERTS: [&str; 5] = ["frequency", "after own last", "after own last two", "after win/loss", "after AI's last"];

#[derive(Clone)]
pub struct Seq {
    k: usize,
    own: Vec<u8>,
    opp: Vec<u8>,
    outcome: Vec<i8>,
    freq: Vec<f32>,
    m1: Vec<f32>,
    m2: Vec<f32>,
    /// Counts of the shift (next - last mod k) after each outcome.
    react: Vec<f32>,
    vs_opp: Vec<f32>,
    pub weights: [f32; 5],
    pub recent: VecDeque<bool>,
}

impl Seq {
    pub fn new(k: usize) -> Self {
        Seq {
            k,
            own: Vec::new(),
            opp: Vec::new(),
            outcome: Vec::new(),
            freq: vec![0.0; k],
            m1: vec![0.0; k * k],
            m2: vec![0.0; k * k * k],
            react: vec![0.0; 3 * k],
            vs_opp: vec![0.0; k * k],
            weights: [0.2; 5],
            recent: VecDeque::new(),
        }
    }
    fn dist(&self, counts: &[f32]) -> Vec<f32> {
        // Laplace smoothing keeps every symbol possible.
        let t: f32 = counts.iter().sum::<f32>() + self.k as f32 * 0.5;
        counts.iter().map(|c| (c + 0.5) / t).collect()
    }
    fn experts(&self) -> [Vec<f32>; 5] {
        let k = self.k;
        let uni = vec![1.0 / k as f32; k];
        let last = self.own.last().map(|&x| x as usize);
        let last2 = (self.own.len() >= 2).then(|| self.own[self.own.len() - 2] as usize);
        let m1 = last.map_or(uni.clone(), |l| self.dist(&self.m1[l * k..(l + 1) * k]));
        let m2 = match (last2, last) {
            (Some(a), Some(b)) => self.dist(&self.m2[(a * k + b) * k..(a * k + b + 1) * k]),
            _ => uni.clone(),
        };
        let react = match (self.outcome.last(), last) {
            (Some(&o), Some(l)) => {
                let shifts = self.dist(&self.react[(o + 1) as usize * k..(o + 2) as usize * k]);
                (0..k).map(|x| shifts[(x + k - l) % k]).collect()
            }
            _ => uni.clone(),
        };
        let vs = self.opp.last().map_or(uni, |&o| self.dist(&self.vs_opp[o as usize * k..(o as usize + 1) * k]));
        [self.dist(&self.freq), m1, m2, react, vs]
    }
    pub fn predict(&self) -> Vec<f32> {
        let ex = self.experts();
        let total: f32 = self.weights.iter().sum();
        (0..self.k).map(|x| ex.iter().zip(self.weights).map(|(e, w)| e[x] * w).sum::<f32>() / total).collect()
    }
    /// The expert with the highest weight and its share.
    pub fn leading(&self) -> (&'static str, f32) {
        let total: f32 = self.weights.iter().sum();
        let (i, w) = self.weights.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap();
        (EXPERTS[i], w / total)
    }
    /// Record the actual symbol, the opponent's symbol this round and the outcome (-1, 0, 1).
    pub fn update(&mut self, actual: u8, opp: u8, outcome: i8) {
        let k = self.k;
        let p = self.predict();
        let top = (0..k).max_by(|&a, &b| p[a].total_cmp(&p[b])).unwrap();
        self.recent.push_back(top == actual as usize);
        if self.recent.len() > WINDOW {
            self.recent.pop_front();
        }
        let ex = self.experts();
        for (w, e) in self.weights.iter_mut().zip(&ex) {
            *w *= e[actual as usize].powf(ETA);
        }
        let total: f32 = self.weights.iter().sum();
        for w in &mut self.weights {
            *w = (1.0 - SHARE) * *w / total + SHARE / 5.0;
        }
        let a = actual as usize;
        for c in self.freq.iter_mut().chain(&mut self.m1).chain(&mut self.m2).chain(&mut self.react).chain(&mut self.vs_opp) {
            *c *= DECAY;
        }
        self.freq[a] += 1.0;
        if let Some(&l) = self.own.last() {
            self.m1[l as usize * k + a] += 1.0;
            if let Some(&o) = self.outcome.last() {
                self.react[(o + 1) as usize * k + (a + k - l as usize) % k] += 1.0;
            }
        }
        if self.own.len() >= 2 {
            let (x, y) = (self.own[self.own.len() - 2] as usize, self.own[self.own.len() - 1] as usize);
            self.m2[(x * k + y) * k + a] += 1.0;
        }
        if let Some(&o) = self.opp.last() {
            self.vs_opp[o as usize * k + a] += 1.0;
        }
        self.own.push(actual);
        self.opp.push(opp);
        self.outcome.push(outcome);
    }
    pub fn hits(&self) -> (u32, u32) {
        (self.recent.iter().filter(|&&h| h).count() as u32, self.recent.len() as u32)
    }
    /// Shannon entropy (bits) of the symbol frequencies, and conditional on the last symbol.
    pub fn entropy(&self) -> (f32, f32) {
        let k = self.k;
        let h = |c: &[usize]| {
            let t: usize = c.iter().sum();
            if t == 0 {
                return 0.0;
            }
            c.iter().filter(|&&x| x > 0).map(|&x| -(x as f32 / t as f32) * (x as f32 / t as f32).log2()).sum::<f32>()
        };
        let mut f = vec![0usize; k];
        let mut pairs = vec![0usize; k * k];
        for (i, &s) in self.own.iter().enumerate() {
            f[s as usize] += 1;
            if i > 0 {
                pairs[self.own[i - 1] as usize * k + s as usize] += 1;
            }
        }
        let pairs_total: usize = pairs.iter().sum();
        let cond = (0..k)
            .map(|a| {
                let row = &pairs[a * k..(a + 1) * k];
                let n: usize = row.iter().sum();
                if pairs_total == 0 { 0.0 } else { n as f32 / pairs_total as f32 * h(row) }
            })
            .sum();
        (h(&f), cond)
    }
    pub fn history(&self) -> &[u8] {
        &self.own
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn learns_a_repeating_cycle() {
        let mut s = Seq::new(3);
        for i in 0..60 {
            s.update((i % 3) as u8, 0, 0);
        }
        let p = s.predict();
        assert!(p[0] > 0.6, "{p:?}"); // after ..., 1, 2 comes 0
        assert!(s.hits().0 as f32 / s.hits().1 as f32 > 0.8);
        let (h, cond) = s.entropy();
        assert!(h > 1.5 && cond < 0.2, "{h} {cond}");
    }
}
