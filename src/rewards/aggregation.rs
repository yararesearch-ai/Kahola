use crate::core::{RewardAggregator, StepScore};

/// Arithmetic mean over step scores (falls back to outcome score if no steps).
pub struct MeanAggregator;

impl RewardAggregator for MeanAggregator {
    fn name(&self) -> &str {
        "mean"
    }

    fn aggregate(&self, step_scores: &[StepScore], outcome_score: Option<f64>) -> Option<f64> {
        if step_scores.is_empty() {
            return outcome_score;
        }
        let sum: f64 = step_scores.iter().map(|s| s.score).sum();
        Some(sum / step_scores.len() as f64)
    }
}

/// Weakest-link aggregator taking the minimum step score.
pub struct MinAggregator;

impl RewardAggregator for MinAggregator {
    fn name(&self) -> &str {
        "min"
    }

    fn aggregate(&self, step_scores: &[StepScore], outcome_score: Option<f64>) -> Option<f64> {
        step_scores
            .iter()
            .map(|s| s.score)
            .reduce(f64::min)
            .or(outcome_score)
    }
}

/// Product over step scores (treats scores as independent step-correctness probabilities).
pub struct ProductAggregator;

impl RewardAggregator for ProductAggregator {
    fn name(&self) -> &str {
        "product"
    }

    fn aggregate(&self, step_scores: &[StepScore], outcome_score: Option<f64>) -> Option<f64> {
        if step_scores.is_empty() {
            return outcome_score;
        }
        Some(step_scores.iter().map(|s| s.score).product())
    }
}

/// Cumulative sum over step scores.
pub struct CumulativeAggregator;

impl RewardAggregator for CumulativeAggregator {
    fn name(&self) -> &str {
        "cumulative"
    }

    fn aggregate(&self, step_scores: &[StepScore], outcome_score: Option<f64>) -> Option<f64> {
        if step_scores.is_empty() {
            return outcome_score;
        }
        Some(step_scores.iter().map(|s| s.score).sum())
    }
}

/// Discounted sum `sum(gamma^t * r_t)` over step scores.
pub struct DiscountedAggregator {
    pub gamma: f64,
}

impl RewardAggregator for DiscountedAggregator {
    fn name(&self) -> &str {
        "discounted"
    }

    fn aggregate(&self, step_scores: &[StepScore], outcome_score: Option<f64>) -> Option<f64> {
        if step_scores.is_empty() {
            return outcome_score;
        }
        let total: f64 = step_scores
            .iter()
            .enumerate()
            .map(|(i, s)| self.gamma.powi(i as i32) * s.score)
            .sum();
        Some(total)
    }
}

/// Weighted combination of step mean and outcome score.
pub struct WeightedMeanAggregator {
    pub step_weight: f64,
    pub outcome_weight: f64,
}

impl RewardAggregator for WeightedMeanAggregator {
    fn name(&self) -> &str {
        "weighted_mean"
    }

    fn aggregate(&self, step_scores: &[StepScore], outcome_score: Option<f64>) -> Option<f64> {
        let step_mean = if step_scores.is_empty() {
            None
        } else {
            Some(step_scores.iter().map(|s| s.score).sum::<f64>() / step_scores.len() as f64)
        };
        match (step_mean, outcome_score) {
            (Some(s), Some(o)) => {
                let denom = (self.step_weight + self.outcome_weight).max(f64::EPSILON);
                Some((self.step_weight * s + self.outcome_weight * o) / denom)
            }
            (Some(s), None) => Some(s),
            (None, Some(o)) => Some(o),
            (None, None) => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::Verdict;

    fn step(idx: usize, score: f64) -> StepScore {
        StepScore {
            step_index: idx,
            score,
            verdict: if score >= 0.5 {
                Verdict::Correct
            } else {
                Verdict::Incorrect
            },
            error_type: None,
            rationale: None,
        }
    }

    #[test]
    fn aggregators_compute_expected_values() {
        let steps = vec![step(0, 1.0), step(1, 0.5)];
        assert!((MeanAggregator.aggregate(&steps, None).unwrap() - 0.75).abs() < 1e-9);
        assert!((MinAggregator.aggregate(&steps, None).unwrap() - 0.5).abs() < 1e-9);
        assert!((ProductAggregator.aggregate(&steps, None).unwrap() - 0.5).abs() < 1e-9);
        assert!((CumulativeAggregator.aggregate(&steps, None).unwrap() - 1.5).abs() < 1e-9);
        assert!(
            (DiscountedAggregator { gamma: 0.5 }
                .aggregate(&steps, None)
                .unwrap()
                - 1.25)
                .abs()
                < 1e-9
        );
        let w = WeightedMeanAggregator {
            step_weight: 0.4,
            outcome_weight: 0.6,
        };
        assert!((w.aggregate(&steps, Some(1.0)).unwrap() - 0.9).abs() < 1e-9);
    }
}
