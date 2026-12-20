//! Simultaneous-choice games against an adaptive AI: Rock Paper Scissors, Cipher and
//! Equilibrium. The AI commits to a mixed strategy and a choice (published as a hash)
//! before the human chooses; the human's decision is then rated against the AI's actual
//! mix (personal value) and against the equilibrium mix (objective value).
//! The human is always `Seat::First`.

pub mod cipher;
pub mod equilibrium;
pub mod model;
pub mod rps;

use game_core::analysis::MoveClass;
use game_core::{Difficulty, GameKind, Seat};
use std::hash::{Hash, Hasher};

pub trait Duel: Clone + Send + Sync + 'static {
    type Action: Copy + Eq + Hash + Send + Sync + std::fmt::Debug + 'static;
    const KIND: GameKind;
    const TITLE: &'static str;
    fn actions(&self, seat: Seat) -> Vec<Self::Action>;
    fn label(&self, a: Self::Action) -> String;
    /// Zero-sum round value for the human when the human plays `h` and the AI plays `a`
    /// (immediate result plus a heuristic for lasting effects such as investment).
    fn payoff(&self, h: Self::Action, a: Self::Action) -> f32;
    /// Resolve a round; returns a one-line summary.
    fn play(&mut self, h: Self::Action, a: Self::Action) -> String;
    fn result(&self) -> Option<(Option<Seat>, String)>;
    fn score_line(&self) -> String;
    fn round(&self) -> u32;
}

/// Opponent model: predicts the human's next action and learns from each revealed round.
pub trait Model<G: Duel>: Send + Sync + 'static {
    fn predict(&self, g: &G) -> Vec<(G::Action, f32)>;
    fn observe(&mut self, before: &G, h: G::Action, a: G::Action);
    /// (correct top-1 predictions, rounds) over the recent window.
    fn hits(&self) -> (u32, u32);
    /// Accuracy expected by chance for a top-1 guess.
    fn chance(&self, g: &G) -> f32;
    /// Behavioural features from the latest observed round, as (name, value 0..1).
    fn features(&self) -> Vec<(&'static str, f32)>;
}

pub struct Rng(pub u64);

impl Rng {
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    pub fn unit(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }
    pub fn pick<T: Copy>(&mut self, dist: &[(T, f32)]) -> T {
        let total: f32 = dist.iter().map(|d| d.1).sum();
        let mut x = self.unit() * total;
        for &(a, p) in dist {
            if x < p {
                return a;
            }
            x -= p;
        }
        dist.last().expect("non-empty distribution").0
    }
}

/// Approximate equilibrium mixes (human, AI) of the one-round game by fictitious play.
pub type Mix<A> = Vec<(A, f32)>;

pub fn equilibrium<G: Duel>(g: &G) -> (Mix<G::Action>, Mix<G::Action>) {
    let (hs, ais) = (g.actions(Seat::First), g.actions(Seat::Second));
    let m: Vec<Vec<f32>> = hs.iter().map(|&h| ais.iter().map(|&a| g.payoff(h, a)).collect()).collect();
    let (mut hc, mut ac) = (vec![0.0f32; hs.len()], vec![0.0f32; ais.len()]);
    let (mut hv, mut av) = (vec![0.0f32; hs.len()], vec![0.0f32; ais.len()]);
    let iters = (4000 / (hs.len() * ais.len()).max(1)).clamp(60, 400);
    for _ in 0..iters {
        let hi = argmax(&hv);
        let ai = argmax(&av.iter().map(|v| -v).collect::<Vec<_>>());
        hc[hi] += 1.0;
        ac[ai] += 1.0;
        for (i, row) in m.iter().enumerate() {
            hv[i] += row[ai];
        }
        for (j, v) in av.iter_mut().enumerate() {
            *v += m[hi][j];
        }
    }
    let norm = |c: &[f32]| {
        let t: f32 = c.iter().sum();
        c.iter().map(|x| x / t).collect::<Vec<_>>()
    };
    (hs.into_iter().zip(norm(&hc)).collect(), ais.into_iter().zip(norm(&ac)).collect())
}

fn argmax(v: &[f32]) -> usize {
    v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map_or(0, |(i, _)| i)
}

/// The AI's committed decision for one round.
#[derive(Clone, Debug)]
pub struct Decision<A> {
    /// Mixed strategy actually used to draw the choice.
    pub mix: Vec<(A, f32)>,
    pub choice: A,
    /// Expected value of each AI action against the predicted human distribution.
    pub evs: Vec<(A, f32)>,
    /// Predicted human distribution the decision was based on.
    pub predicted: Vec<(A, f32)>,
    /// How far the mix leaned on the model (0 = pure equilibrium, 1 = pure best response).
    pub trust: f32,
    pub nonce: u64,
}

impl<A: Hash + Copy> Decision<A> {
    /// Published before the human chooses; checkable after the reveal.
    pub fn commitment(&self) -> String {
        commit(self.choice, self.nonce)
    }
}

pub fn commit<A: Hash>(choice: A, nonce: u64) -> String {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    (nonce, choice).hash(&mut h);
    format!("{:016x}", h.finish())
}

/// Decide from the human prediction `q` (over human actions). Trust in the model grows with
/// its measured edge over chance; with no edge the AI plays the equilibrium mix.
pub fn decide<G: Duel>(g: &G, q: &[(G::Action, f32)], edge: f32, d: Difficulty, rng: &mut Rng) -> Decision<G::Action> {
    let ais = g.actions(Seat::Second);
    let evs: Vec<(G::Action, f32)> = ais.iter().map(|&a| (a, -q.iter().map(|&(h, p)| p * g.payoff(h, a)).sum::<f32>())).collect();
    let (_, safe) = equilibrium(g);
    let temp = match d {
        Difficulty::Easy => 2.0,
        Difficulty::Medium => 0.6,
        Difficulty::Hard => 0.25,
        Difficulty::Expert => 0.1,
    };
    let scale = evs.iter().map(|e| e.1.abs()).fold(1e-3, f32::max);
    let best = evs.iter().map(|e| e.1).fold(f32::MIN, f32::max);
    let soft: Vec<f32> = evs.iter().map(|e| ((e.1 - best) / scale / temp).exp()).collect();
    let soft_total: f32 = soft.iter().sum();
    let trust = if d == Difficulty::Easy { 0.0 } else { (edge * 3.0).clamp(0.0, 0.9) };
    let mix: Vec<(G::Action, f32)> = ais.iter().enumerate().map(|(i, &a)| (a, trust * soft[i] / soft_total + (1.0 - trust) * safe[i].1)).collect();
    let choice = rng.pick(&mix);
    Decision { mix, choice, evs, predicted: q.to_vec(), trust, nonce: rng.next_u64() }
}

/// Rating of one decision against an opponent mix.
#[derive(Clone, Debug)]
pub struct Rating {
    pub class: MoveClass,
    /// Expected value of the chosen action and the best one against the opponent's mix.
    pub value: f32,
    pub best_value: f32,
    pub best_label: String,
    /// Expected value against the equilibrium mix (objective quality).
    pub objective: f32,
    /// Loss as a share of the value range (0 = best).
    pub loss: f32,
}

/// Rate the human's action against the AI's actual mix (personal) and equilibrium (objective).
pub fn rate_human<G: Duel>(g: &G, h: G::Action, ai_mix: &[(G::Action, f32)]) -> Rating {
    let (_, safe) = equilibrium(g);
    let ev = |x: G::Action, mix: &[(G::Action, f32)]| mix.iter().map(|&(a, p)| p * g.payoff(x, a)).sum::<f32>();
    let all: Vec<(G::Action, f32)> = g.actions(Seat::First).into_iter().map(|x| (x, ev(x, ai_mix))).collect();
    rating(g, h, &all, ev(h, &safe), spread(g))
}

/// Rate the AI's action in hindsight against the human's actual action.
pub fn rate_ai<G: Duel>(g: &G, a: G::Action, h: G::Action) -> Rating {
    let all: Vec<(G::Action, f32)> = g.actions(Seat::Second).into_iter().map(|x| (x, -g.payoff(h, x))).collect();
    let (hs, _) = equilibrium(g);
    let objective = -hs.iter().map(|&(x, p)| p * g.payoff(x, a)).sum::<f32>();
    rating(g, a, &all, objective, spread(g))
}

/// Full payoff range of the round, so labels reflect stakes rather than a mix's tiny spread.
fn spread<G: Duel>(g: &G) -> f32 {
    let (mut lo, mut hi) = (f32::MAX, f32::MIN);
    for h in g.actions(Seat::First) {
        for a in g.actions(Seat::Second) {
            let v = g.payoff(h, a);
            lo = lo.min(v);
            hi = hi.max(v);
        }
    }
    (hi - lo).max(1e-6)
}

fn rating<G: Duel>(g: &G, chosen: G::Action, all: &[(G::Action, f32)], objective: f32, range: f32) -> Rating {
    let value = all.iter().find(|x| x.0 == chosen).map_or(0.0, |x| x.1);
    let (best_a, best_value) = all.iter().copied().max_by(|a, b| a.1.total_cmp(&b.1)).expect("actions");
    let loss = ((best_value - value) / range).clamp(0.0, 1.0);
    // Brilliant: the best answer when the alternatives were clearly worse on average.
    let mean = all.iter().map(|x| x.1).sum::<f32>() / all.len() as f32;
    let class = match loss {
        l if l < 1e-4 && (best_value - mean) / range > 0.25 => MoveClass::Brilliant,
        l if l < 0.01 => MoveClass::Best,
        l if l < 0.05 => MoveClass::Excellent,
        l if l < 0.12 => MoveClass::Good,
        l if l < 0.22 => MoveClass::Inaccuracy,
        l if l < 0.35 => MoveClass::Mistake,
        _ => MoveClass::Blunder,
    };
    Rating { class, value, best_value, best_label: g.label(best_a), objective, loss }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn commitment_is_stable_and_binding() {
        assert_eq!(commit(2u8, 7), commit(2u8, 7));
        assert_ne!(commit(2u8, 7), commit(1u8, 7));
    }

    #[test]
    fn near_uniform_mix_gives_mild_labels() {
        let g = rps::Rps::new(10);
        let mix = [(0u8, 0.34), (1, 0.33), (2, 0.33)];
        for h in 0..3 {
            let r = rate_human(&g, h, &mix);
            assert!(matches!(r.class, MoveClass::Best | MoveClass::Excellent), "{:?}", r.class);
        }
        let r = rate_human(&g, 0, &[(0, 0.0), (1, 1.0), (2, 0.0)]);
        assert_eq!(r.class, MoveClass::Blunder);
    }

    #[test]
    fn rps_equilibrium_is_uniform() {
        let (h, a) = equilibrium(&rps::Rps::new(20));
        for (_, p) in h.iter().chain(a.iter()) {
            assert!((p - 1.0 / 3.0).abs() < 0.05, "{p}");
        }
    }

    #[test]
    fn ai_exploits_a_cycling_player() {
        let mut g = rps::Rps::new(300);
        let mut m = rps::RpsModel::default();
        let mut rng = Rng(5);
        let (mut ai_wins, mut human_wins) = (0, 0);
        for i in 0..300u32 {
            let q = m.predict(&g);
            let (hits, n) = m.hits();
            let edge = if n > 0 { hits as f32 / n as f32 - m.chance(&g) } else { 0.0 };
            let d = decide(&g, &q, edge, Difficulty::Hard, &mut rng);
            let h = (i % 3) as u8; // rock, paper, scissors, rock, ...
            match rps::beats(d.choice, h) {
                Some(true) => ai_wins += 1,
                Some(false) => human_wins += 1,
                None => {}
            }
            let before = g.clone();
            g.play(h, d.choice);
            m.observe(&before, h, d.choice);
        }
        assert!(ai_wins > 2 * human_wins, "AI {ai_wins} vs human {human_wins}");
    }
}
