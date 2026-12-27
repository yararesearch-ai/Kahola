use serde::{Deserialize, Serialize};

/// A single reliability-diagram bin for calibration analysis.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReliabilityBin {
    pub lower: f64,
    pub upper: f64,
    pub count: usize,
    pub mean_confidence: f64,
    pub accuracy: f64,
}

/// Compute equal-width reliability bins from `(confidence, correct)` pairs.
pub fn reliability_bins(samples: &[(f64, bool)], num_bins: usize) -> Vec<ReliabilityBin> {
    let bins = num_bins.max(1);
    let mut totals = vec![(0usize, 0.0f64, 0usize); bins];

    for &(conf, correct) in samples {
        let clamped = conf.clamp(0.0, 1.0);
        let idx = ((clamped * bins as f64).floor() as usize).min(bins - 1);
        totals[idx].0 += 1;
        totals[idx].1 += clamped;
        if correct {
            totals[idx].2 += 1;
        }
    }

    totals
        .into_iter()
        .enumerate()
        .map(|(i, (count, conf_sum, correct_count))| {
            let lower = i as f64 / bins as f64;
            let upper = (i + 1) as f64 / bins as f64;
            let mean_confidence = if count > 0 {
                conf_sum / count as f64
            } else {
                0.0
            };
            let accuracy = if count > 0 {
                correct_count as f64 / count as f64
            } else {
                0.0
            };
            ReliabilityBin {
                lower,
                upper,
                count,
                mean_confidence,
                accuracy,
            }
        })
        .collect()
}

/// Expected Calibration Error (ECE) over equal-width bins.
pub fn expected_calibration_error(samples: &[(f64, bool)], num_bins: usize) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let n = samples.len() as f64;
    reliability_bins(samples, num_bins)
        .into_iter()
        .filter(|b| b.count > 0)
        .map(|b| (b.count as f64 / n) * (b.accuracy - b.mean_confidence).abs())
        .sum()
}

/// Brier score (mean squared error of confidence vs. binary correctness).
pub fn brier_score(samples: &[(f64, bool)]) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum: f64 = samples
        .iter()
        .map(|&(conf, correct)| {
            let y = if correct { 1.0 } else { 0.0 };
            let diff = conf.clamp(0.0, 1.0) - y;
            diff * diff
        })
        .sum();
    sum / samples.len() as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calibration_metrics_zero_when_perfect() {
        let samples = vec![(1.0, true), (1.0, true), (0.0, false), (0.0, false)];
        assert!(expected_calibration_error(&samples, 10).abs() < 1e-9);
        assert!(brier_score(&samples).abs() < 1e-9);
    }

    #[test]
    fn calibration_metrics_detect_overconfidence() {
        let samples = vec![(0.95, false), (0.95, false), (0.95, true)];
        assert!(expected_calibration_error(&samples, 10) > 0.5);
        assert!(brier_score(&samples) > 0.5);
    }
}
