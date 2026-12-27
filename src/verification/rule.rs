use crate::core::{ComputeUsage, Problem, Trajectory, Verdict, VerificationResult, Verifier};
use crate::error::Result;
use crate::reasoning::step_parser::normalize_answer;
use async_trait::async_trait;
use regex::Regex;
use std::sync::OnceLock;

/// Checks structural hygiene only (has reasoning steps + cleanly extracted answer).
/// Intentionally weak: demonstrates false positives in the Verifier Arena when a
/// wrong solution is nicely formatted. Never inspects `problem.ground_truth`.
pub struct RuleFormatVerifier {
    id: String,
}

impl RuleFormatVerifier {
    pub fn new(id: impl Into<String>) -> Self {
        Self { id: id.into() }
    }
}

#[async_trait]
impl Verifier for RuleFormatVerifier {
    fn id(&self) -> &str {
        &self.id
    }

    async fn verify(
        &self,
        problem: &Problem,
        trajectory: &Trajectory,
    ) -> Result<VerificationResult> {
        let has_answer = trajectory.extracted_answer.is_some();
        let has_reasoning = trajectory
            .reasoning_text
            .as_deref()
            .is_some_and(|r| !r.trim().is_empty());

        let (verdict, score, confidence, error_type, explanation) = match (has_reasoning, has_answer)
        {
            (true, true) => (
                Verdict::Correct,
                0.85,
                0.60,
                None,
                "Trajectory includes reasoning trace and cleanly formatted answer.",
            ),
            (false, true) => (
                Verdict::Uncertain,
                0.55,
                0.45,
                Some("missing_reasoning".into()),
                "Answer is formatted, but reasoning trace is missing.",
            ),
            (_, false) => (
                Verdict::Incorrect,
                0.15,
                0.80,
                Some("missing_answer_format".into()),
                "No cleanly extracted final answer (expected \\boxed{...}, ####, or Final Answer:).",
            ),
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
            step_scores: Vec::new(),
            first_error_index: None,
            explanation: Some(explanation.to_string()),
            verifier_compute: ComputeUsage {
                latency_ms: 1,
                ..Default::default()
            },
            metadata: serde_json::Value::Null,
        })
    }
}

/// Checks whether the extracted final answer is consistent with the last numeric
/// conclusion in the reasoning trace (`= <num>` or final number). Never inspects
/// `problem.ground_truth`.
pub struct RuleConsistencyVerifier {
    id: String,
}

impl RuleConsistencyVerifier {
    pub fn new(id: impl Into<String>) -> Self {
        Self { id: id.into() }
    }
}

#[async_trait]
impl Verifier for RuleConsistencyVerifier {
    fn id(&self) -> &str {
        &self.id
    }

    async fn verify(
        &self,
        problem: &Problem,
        trajectory: &Trajectory,
    ) -> Result<VerificationResult> {
        static EQ_RE: OnceLock<Regex> = OnceLock::new();
        let eq_re = EQ_RE.get_or_init(|| {
            Regex::new(r"=\s*(-?\d+(?:\.\d+)?)").expect("static eq regex is valid")
        });

        let Some(extracted) = trajectory.extracted_answer.as_deref() else {
            return Ok(VerificationResult {
                verifier_id: self.id.clone(),
                problem_id: problem.id.clone(),
                trajectory_id: trajectory.id.clone(),
                verdict: Verdict::Incorrect,
                score: Some(0.10),
                confidence: Some(0.85),
                critique: None,
                error_type: Some("missing_answer".into()),
                step_scores: Vec::new(),
                first_error_index: None,
                explanation: Some("Cannot check consistency without an extracted final answer.".into()),
                verifier_compute: ComputeUsage {
                    latency_ms: 1,
                    ..Default::default()
                },
                metadata: serde_json::Value::Null,
            });
        };

        let norm_final = normalize_answer(extracted);
        let reasoning = trajectory.reasoning_text.as_deref().unwrap_or("");
        let last_eq = eq_re
            .captures_iter(reasoning)
            .last()
            .and_then(|c| c.get(1))
            .map(|m| normalize_answer(m.as_str()));

        let (verdict, score, confidence, error_type, explanation) = match last_eq {
            Some(eq_val) if eq_val == norm_final => (
                Verdict::Correct,
                0.90,
                0.75,
                None,
                format!("Final answer '{norm_final}' matches last equation value '{eq_val}'."),
            ),
            Some(eq_val) => (
                Verdict::Incorrect,
                0.15,
                0.88,
                Some("answer_trace_mismatch".into()),
                format!("Final answer '{norm_final}' contradicts last equation value '{eq_val}'."),
            ),
            None => (
                Verdict::Uncertain,
                0.50,
                0.40,
                Some("no_equation_in_trace".into()),
                "No intermediate equation found to cross-check against final answer.".into(),
            ),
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
            step_scores: Vec::new(),
            first_error_index: None,
            explanation: Some(explanation),
            verifier_compute: ComputeUsage {
                latency_ms: 1,
                ..Default::default()
            },
            metadata: serde_json::Value::Null,
        })
    }
}
