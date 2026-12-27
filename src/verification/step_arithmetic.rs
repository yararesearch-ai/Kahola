use crate::core::{
    ComputeUsage, Problem, StepScore, Trajectory, Verdict, VerificationResult, Verifier,
};
use crate::error::Result;
use crate::reasoning::step_parser::normalize_answer;
use async_trait::async_trait;
use regex::Regex;
use std::sync::OnceLock;

/// Step-level arithmetic verifier providing genuine ProcessBench-style
/// `first_error_index` localization on inline binary equations (`a op b = c`),
/// plus consistency check between the last checked step and `extracted_answer`.
/// Never inspects `problem.ground_truth`.
pub struct StepArithmeticVerifier {
    id: String,
}

impl StepArithmeticVerifier {
    pub fn new(id: impl Into<String>) -> Self {
        Self { id: id.into() }
    }
}

#[async_trait]
impl Verifier for StepArithmeticVerifier {
    fn id(&self) -> &str {
        &self.id
    }

    async fn verify(
        &self,
        problem: &Problem,
        trajectory: &Trajectory,
    ) -> Result<VerificationResult> {
        static BIN_EQ_RE: OnceLock<Regex> = OnceLock::new();
        let re = BIN_EQ_RE.get_or_init(|| {
            Regex::new(r"(-?\d+(?:\.\d+)?)\s*([+\-*/])\s*(-?\d+(?:\.\d+)?)\s*=\s*(-?\d+(?:\.\d+)?)")
                .expect("static binary eq regex is valid")
        });

        let mut step_scores = Vec::with_capacity(trajectory.steps.len());
        let mut first_error_index: Option<usize> = None;
        let mut checked_equations = 0usize;
        let mut last_valid_value: Option<String> = None;

        for step in &trajectory.steps {
            let mut step_bad = false;
            let mut rationale: Option<String> = None;
            let mut eq_found = false;

            for caps in re.captures_iter(&step.text) {
                eq_found = true;
                checked_equations += 1;
                let a = caps.get(1).and_then(|m| m.as_str().parse::<f64>().ok());
                let op = caps.get(2).map(|m| m.as_str());
                let b = caps.get(3).and_then(|m| m.as_str().parse::<f64>().ok());
                let claimed = caps.get(4).and_then(|m| m.as_str().parse::<f64>().ok());

                if let (Some(a), Some(op), Some(b), Some(claimed)) = (a, op, b, claimed) {
                    let expected = match op {
                        "+" => a + b,
                        "-" => a - b,
                        "*" => a * b,
                        "/" if b.abs() > f64::EPSILON => a / b,
                        _ => continue,
                    };
                    if (expected - claimed).abs() > 1e-6 {
                        step_bad = true;
                        rationale = Some(format!(
                            "Arithmetic error: {a} {op} {b} = {expected}, got {claimed}"
                        ));
                        if first_error_index.is_none() {
                            first_error_index = Some(step.step_index);
                        }
                    } else {
                        last_valid_value = Some(normalize_answer(&format!("{expected}")));
                    }
                }
            }

            let (score, verdict, error_type) = if step_bad {
                (0.05, Verdict::Incorrect, Some("arithmetic_error".into()))
            } else if eq_found {
                (0.96, Verdict::Correct, None)
            } else {
                (0.75, Verdict::Uncertain, None)
            };

            step_scores.push(StepScore {
                step_index: step.step_index,
                score,
                verdict,
                error_type,
                rationale,
            });
        }

        let answer_mismatch = match (trajectory.extracted_answer.as_deref(), last_valid_value.as_deref()) {
            (Some(ans), Some(last)) => normalize_answer(ans) != normalize_answer(last),
            _ => false,
        };

        let (verdict, score, confidence, error_type, explanation) = if first_error_index.is_some() {
            (
                Verdict::Incorrect,
                0.08,
                0.95,
                Some("arithmetic_error".into()),
                format!(
                    "Detected arithmetic error at step {}.",
                    first_error_index.unwrap_or(0)
                ),
            )
        } else if answer_mismatch {
            (
                Verdict::Incorrect,
                0.15,
                0.90,
                Some("answer_trace_mismatch".into()),
                "Verified equations do not match the extracted final answer.".into(),
            )
        } else if trajectory.extracted_answer.is_none() {
            (
                Verdict::Incorrect,
                0.12,
                0.85,
                Some("missing_answer".into()),
                "Missing extracted final answer.".into(),
            )
        } else if checked_equations > 0 {
            (
                Verdict::Correct,
                0.95,
                0.90,
                None,
                format!("All {checked_equations} checked arithmetic equation(s) hold and match the final answer."),
            )
        } else {
            (
                Verdict::Uncertain,
                0.55,
                0.40,
                Some("no_verifiable_equations".into()),
                "No inline binary arithmetic equations found to verify.".into(),
            )
        };

        Ok(VerificationResult {
            verifier_id: self.id.clone(),
            problem_id: problem.id.clone(),
            trajectory_id: trajectory.id.clone(),
            verdict,
            score: Some(score),
            confidence: Some(confidence),
            critique: None,
            error_type,
            step_scores,
            first_error_index,
            explanation: Some(explanation),
            verifier_compute: ComputeUsage {
                tool_calls: checked_equations as u64,
                latency_ms: 2,
                ..Default::default()
            },
            metadata: serde_json::json!({ "checked_equations": checked_equations }),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{Step, TokenUsage};
    use std::collections::BTreeMap;

    #[tokio::test]
    async fn flags_first_arithmetic_error_step() {
        let v = StepArithmeticVerifier::new("step_arith");
        let p = Problem {
            id: "p1".into(),
            prompt: "Compute 12 + 30".into(),
            ground_truth: Some("42".into()),
            solution: None,
            reasoning_steps: vec![],
            step_labels: vec![],
            first_error_index: None,
            domain: None,
            difficulty: None,
            metadata: serde_json::Value::Null,
        };
        let t = Trajectory {
            id: "t1".into(),
            problem_id: "p1".into(),
            generator_id: "g".into(),
            seed: 0,
            cache_key: "k".into(),
            reasoning_text: Some("1. 2 + 2 = 4\n2. 12 + 30 = 45".into()),
            steps: vec![Step::new(0, "2 + 2 = 4"), Step::new(1, "12 + 30 = 45")],
            answer_text: "\\boxed{45}".into(),
            extracted_answer: Some("45".into()),
            verifier_step_scores: BTreeMap::new(),
            total_reward: None,
            internal_effort: None,
            compute_used: TokenUsage::default(),
            metadata: serde_json::Value::Null,
        };
        let res = v.verify(&p, &t).await.unwrap();
        assert_eq!(res.verdict, Verdict::Incorrect);
        assert_eq!(res.first_error_index, Some(1));
        assert_eq!(res.derived_first_error(), Some(1));
    }
}
