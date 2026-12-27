use crate::core::{ComputeUsage, Problem, Trajectory, Verdict, VerificationResult, Verifier};
use crate::error::Result;
use async_trait::async_trait;
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EnsembleMode {
    WeightedAverage,
    MajorityVote,
}

/// Combines multiple independent verifiers and exposes disagreement metrics
/// (`disagreement`, `score_variance`) for downstream adaptive compute.
pub struct VerifierEnsemble {
    id: String,
    verifiers: Vec<Arc<dyn Verifier>>,
    weights: Vec<f64>,
    mode: EnsembleMode,
}

impl VerifierEnsemble {
    pub fn new(
        id: impl Into<String>,
        verifiers: Vec<Arc<dyn Verifier>>,
        weights: Vec<f64>,
        mode: EnsembleMode,
    ) -> Self {
        let normalized_weights = if weights.len() == verifiers.len() && !weights.is_empty() {
            weights
        } else {
            vec![1.0; verifiers.len()]
        };
        Self {
            id: id.into(),
            verifiers,
            weights: normalized_weights,
            mode,
        }
    }
}

#[async_trait]
impl Verifier for VerifierEnsemble {
    fn id(&self) -> &str {
        &self.id
    }

    async fn verify(
        &self,
        problem: &Problem,
        trajectory: &Trajectory,
    ) -> Result<VerificationResult> {
        let mut results = Vec::with_capacity(self.verifiers.len());
        let mut total_compute = ComputeUsage::default();

        for verifier in &self.verifiers {
            let res = verifier.verify(problem, trajectory).await?;
            total_compute.add(&res.verifier_compute);
            results.push(res);
        }

        if results.is_empty() {
            return Ok(VerificationResult {
                verifier_id: self.id.clone(),
                problem_id: problem.id.clone(),
                trajectory_id: trajectory.id.clone(),
                verdict: Verdict::Uncertain,
                score: None,
                confidence: Some(0.0),
                critique: None,
                error_type: Some("empty_ensemble".into()),
                step_scores: Vec::new(),
                first_error_index: None,
                explanation: Some("No child verifiers configured.".into()),
                verifier_compute: total_compute,
                metadata: serde_json::Value::Null,
            });
        }

        let mut correct_weight = 0.0;
        let mut incorrect_weight = 0.0;
        let mut weight_sum = 0.0;
        let mut score_sum = 0.0;
        let mut scores = Vec::new();
        let mut first_error_index = None;
        let mut correct_votes = 0usize;
        let mut incorrect_votes = 0usize;

        for (res, &w) in results.iter().zip(self.weights.iter()) {
            let s = res.score.unwrap_or(match res.verdict {
                Verdict::Correct => 1.0,
                Verdict::Incorrect => 0.0,
                _ => 0.5,
            });
            scores.push(s);
            score_sum += s * w;
            weight_sum += w;

            match res.verdict {
                Verdict::Correct => {
                    correct_votes += 1;
                    correct_weight += w;
                }
                Verdict::Incorrect => {
                    incorrect_votes += 1;
                    incorrect_weight += w;
                }
                _ => {}
            }
            if first_error_index.is_none() {
                first_error_index = res.derived_first_error();
            }
        }

        let weighted_score = score_sum / weight_sum.max(f64::EPSILON);
        let mean_score = scores.iter().sum::<f64>() / scores.len() as f64;
        let variance = scores
            .iter()
            .map(|s| {
                let d = s - mean_score;
                d * d
            })
            .sum::<f64>()
            / scores.len() as f64;

        let active_votes = correct_votes + incorrect_votes;
        let disagreement = if active_votes > 0 {
            1.0 - (correct_votes.max(incorrect_votes) as f64 / active_votes as f64)
        } else {
            0.0
        };

        let verdict = match self.mode {
            EnsembleMode::WeightedAverage => {
                if weighted_score >= 0.6 {
                    Verdict::Correct
                } else if weighted_score <= 0.4 {
                    Verdict::Incorrect
                } else {
                    Verdict::Uncertain
                }
            }
            EnsembleMode::MajorityVote => {
                if correct_weight > incorrect_weight {
                    Verdict::Correct
                } else if incorrect_weight > correct_weight {
                    Verdict::Incorrect
                } else {
                    Verdict::Uncertain
                }
            }
        };

        let confidence = (1.0 - disagreement).clamp(0.0, 1.0) * (1.0 - variance.sqrt()).clamp(0.0, 1.0);
        let child_verdicts: Vec<serde_json::Value> = results
            .iter()
            .map(|r| {
                serde_json::json!({
                    "verifier_id": r.verifier_id,
                    "verdict": r.verdict.label(),
                    "score": r.score,
                })
            })
            .collect();

        Ok(VerificationResult {
            verifier_id: self.id.clone(),
            problem_id: problem.id.clone(),
            trajectory_id: trajectory.id.clone(),
            verdict,
            score: Some(weighted_score),
            confidence: Some(confidence),
            critique: None,
            error_type: if disagreement > 0.0 {
                Some("verifier_disagreement".into())
            } else {
                None
            },
            step_scores: Vec::new(),
            first_error_index,
            explanation: Some(format!(
                "Ensemble ({} verifiers): weighted_score={weighted_score:.3}, disagreement={disagreement:.2}",
                results.len()
            )),
            verifier_compute: total_compute,
            metadata: serde_json::json!({
                "disagreement": disagreement,
                "score_variance": variance,
                "children": child_verdicts,
            }),
        })
    }
}
