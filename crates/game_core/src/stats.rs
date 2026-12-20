//! Live per-player statistics built only from recorded observations.

use serde::{Deserialize, Serialize};

/// Below this many observations a metric is flagged as insufficient data.
pub const MIN_OBSERVATIONS: u32 = 5;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Unit {
    Percent,
    Millis,
}

/// A metric's observations for the current match plus aggregates from earlier matches.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Metric {
    pub name: String,
    pub unit: Unit,
    pub match_values: Vec<f32>,
    pub history_sum: f64,
    pub history_n: u32,
}

impl Metric {
    pub fn new(name: &str, unit: Unit) -> Self {
        Self {
            name: name.to_string(),
            unit,
            match_values: Vec::new(),
            history_sum: 0.0,
            history_n: 0,
        }
    }

    pub fn record(&mut self, v: f32) {
        self.match_values.push(v);
    }

    /// Fold this match into the historical aggregate and clear it.
    pub fn end_match(&mut self) {
        self.history_sum += self.match_values.iter().map(|&v| v as f64).sum::<f64>();
        self.history_n += self.match_values.len() as u32;
        self.match_values.clear();
    }

    pub fn snapshot(&self) -> MetricSnapshot {
        let n = self.match_values.len();
        let mean = (n > 0).then(|| self.match_values.iter().sum::<f32>() / n as f32);
        let std_error = (n >= 2).then(|| {
            let m = mean.unwrap_or(0.0);
            let var = self
                .match_values
                .iter()
                .map(|v| (v - m).powi(2))
                .sum::<f32>()
                / (n - 1) as f32;
            (var / n as f32).sqrt()
        });
        // Trend within the match: second half mean minus first half mean.
        let trend = (n >= 4).then(|| {
            let (a, b) = self.match_values.split_at(n / 2);
            b.iter().sum::<f32>() / b.len() as f32 - a.iter().sum::<f32>() / a.len() as f32
        });
        MetricSnapshot {
            name: self.name.clone(),
            unit: self.unit,
            current: self.match_values.last().copied(),
            match_mean: mean,
            std_error,
            trend,
            observations: n as u32,
            history_mean: (self.history_n > 0)
                .then(|| (self.history_sum / self.history_n as f64) as f32),
            history_observations: self.history_n,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MetricSnapshot {
    pub name: String,
    pub unit: Unit,
    pub current: Option<f32>,
    pub match_mean: Option<f32>,
    pub std_error: Option<f32>,
    pub trend: Option<f32>,
    pub observations: u32,
    pub history_mean: Option<f32>,
    pub history_observations: u32,
}

impl MetricSnapshot {
    pub fn insufficient(&self) -> bool {
        self.observations < MIN_OBSERVATIONS
    }
}

/// All live metrics for one player at one point in the match.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PlayerStatsSnapshot {
    pub ply: u32,
    pub metrics: Vec<MetricSnapshot>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snapshot_aggregates() {
        let mut m = Metric::new("x", Unit::Percent);
        assert!(m.snapshot().match_mean.is_none());
        for v in [1.0, 1.0, 3.0, 3.0] {
            m.record(v);
        }
        let s = m.snapshot();
        assert_eq!(s.match_mean, Some(2.0));
        assert_eq!(s.trend, Some(2.0));
        assert!(s.insufficient());
        m.end_match();
        let s = m.snapshot();
        assert_eq!(s.history_mean, Some(2.0));
        assert_eq!(s.observations, 0);
    }
}
