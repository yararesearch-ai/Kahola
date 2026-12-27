use crate::core::{EvaluationResult, Problem, Verdict, VerificationResult};
use crate::rewards::calibration::{brier_score, expected_calibration_error};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Compute unbiased `pass@k` estimator: `1 - C(n - c, k) / C(n, k)`.
pub fn pass_at_k(n: usize, c: usize, k: usize) -> f64 {
    if k == 0 || n == 0 || c == 0 {
        return 0.0;
    }
    if n.saturating_sub(c) < k {
        return 1.0;
    }
    let mut prob_all_wrong = 1.0;
    for i in 0..k {
        prob_all_wrong *= ((n - c - i) as f64) / ((n - i) as f64);
    }
    1.0 - prob_all_wrong
}

/// Complete verification quality & calibration report for a single verifier
/// inside the Verifier Arena.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VerifierMetrics {
    pub verifier_id: String,
    pub total_evaluated: usize,
    pub tp: usize,
    pub fp: usize,
    pub tn: usize,
    pub fn_count: usize,
    pub uncertain: usize,
    pub errors: usize,
    pub accuracy: f64,
    pub precision: f64,
    pub recall: f64,
    pub f1: f64,
    pub ece: f64,
    pub brier: f64,
    pub first_error_exact_matches: usize,
    pub first_error_total: usize,
    pub verifier_tokens: u64,
    pub verifier_tool_calls: u64,
    pub verifier_latency_ms: u64,
    pub verifier_cost_usd: f64,
}

impl VerifierMetrics {
    pub fn compute(
        verifier_id: &str,
        verifications: &[VerificationResult],
        evaluations: &[EvaluationResult],
        problems: &[Problem],
    ) -> Self {
        let eval_map: HashMap<&str, bool> = evaluations
            .iter()
            .map(|e| (e.trajectory_id.as_str(), e.correct))
            .collect();
        let prob_map: HashMap<&str, &Problem> =
            problems.iter().map(|p| (p.id.as_str(), p)).collect();

        let mut tp = 0usize;
        let mut fp = 0usize;
        let mut tn = 0usize;
        let mut fn_count = 0usize;
        let mut uncertain = 0usize;
        let mut errors = 0usize;
        let mut cal_samples = Vec::new();
        let mut first_error_exact = 0usize;
        let mut first_error_total = 0usize;
        let mut tokens = 0u64;
        let mut tool_calls = 0u64;
        let mut latency_ms = 0u64;
        let mut cost = 0.0f64;

        for v in verifications {
            tokens += v.verifier_compute.total_tokens();
            tool_calls += v.verifier_compute.tool_calls;
            latency_ms += v.verifier_compute.latency_ms;
            cost += v.verifier_compute.estimated_cost_usd;

            let Some(&truth) = eval_map.get(v.trajectory_id.as_str()) else {
                continue;
            };

            let conf = v.score.or(v.confidence).unwrap_or(0.5);
            cal_samples.push((conf, truth));

            match v.verdict {
                Verdict::Correct => {
                    if truth {
                        tp += 1;
                    } else {
                        fp += 1;
                    }
                }
                Verdict::Incorrect => {
                    if truth {
                        fn_count += 1;
                    } else {
                        tn += 1;
                    }
                }
                Verdict::Uncertain => uncertain += 1,
                Verdict::Error(_) => errors += 1,
            }

            if let Some(prob) = prob_map.get(v.problem_id.as_str()) {
                if let Some(expected_idx) = prob.first_error_index {
                    first_error_total += 1;
                    if v.derived_first_error() == Some(expected_idx) {
                        first_error_exact += 1;
                    }
                }
            }
        }

        let decided = tp + fp + tn + fn_count;
        let accuracy = if decided > 0 {
            (tp + tn) as f64 / decided as f64
        } else {
            0.0
        };
        let precision = if tp + fp > 0 {
            tp as f64 / (tp + fp) as f64
        } else {
            0.0
        };
        let recall = if tp + fn_count > 0 {
            tp as f64 / (tp + fn_count) as f64
        } else {
            0.0
        };
        let f1 = if precision + recall > 0.0 {
            2.0 * precision * recall / (precision + recall)
        } else {
            0.0
        };

        Self {
            verifier_id: verifier_id.to_string(),
            total_evaluated: cal_samples.len(),
            tp,
            fp,
            tn,
            fn_count,
            uncertain,
            errors,
            accuracy,
            precision,
            recall,
            f1,
            ece: expected_calibration_error(&cal_samples, 10),
            brier: brier_score(&cal_samples),
            first_error_exact_matches: first_error_exact,
            first_error_total,
            verifier_tokens: tokens,
            verifier_tool_calls: tool_calls,
            verifier_latency_ms: latency_ms,
            verifier_cost_usd: cost,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pass_at_k_behaves_correctly() {
        assert!((pass_at_k(4, 0, 1) - 0.0).abs() < 1e-9);
        assert!((pass_at_k(4, 4, 1) - 1.0).abs() < 1e-9);
        assert!((pass_at_k(4, 1, 1) - 0.25).abs() < 1e-9);
        assert!((pass_at_k(4, 1, 4) - 1.0).abs() < 1e-9);
    }
}
