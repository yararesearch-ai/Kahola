use crate::core::types::ComputeUsage;
use serde::{Deserialize, Serialize};

/// Discrete verdict emitted by a verifier.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Verdict {
    Correct,
    Incorrect,
    Uncertain,
    Error(String),
}

impl Verdict {
    pub fn is_correct(&self) -> bool {
        matches!(self, Verdict::Correct)
    }

    pub fn is_error(&self) -> bool {
        matches!(self, Verdict::Error(_))
    }

    pub fn label(&self) -> &str {
        match self {
            Verdict::Correct => "correct",
            Verdict::Incorrect => "incorrect",
            Verdict::Uncertain => "uncertain",
            Verdict::Error(_) => "error",
        }
    }
}

/// Step-level score emitted by a PRM, GenPRM, or step-wise checker.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StepScore {
    pub step_index: usize,
    pub score: f64,
    pub verdict: Verdict,
    #[serde(default)]
    pub error_type: Option<String>,
    #[serde(default)]
    pub rationale: Option<String>,
}

/// Structured output returned by every `Verifier`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VerificationResult {
    pub verifier_id: String,
    pub problem_id: String,
    pub trajectory_id: String,
    pub verdict: Verdict,
    #[serde(default)]
    pub score: Option<f64>,
    #[serde(default)]
    pub confidence: Option<f64>,
    #[serde(default)]
    pub critique: Option<String>,
    #[serde(default)]
    pub error_type: Option<String>,
    #[serde(default)]
    pub step_scores: Vec<StepScore>,
    #[serde(default)]
    pub first_error_index: Option<usize>,
    #[serde(default)]
    pub explanation: Option<String>,
    #[serde(default)]
    pub verifier_compute: ComputeUsage,
    #[serde(default)]
    pub metadata: serde_json::Value,
}

impl VerificationResult {
    /// Returns the first error step index recorded either explicitly or derived
    /// from the earliest step whose verdict is `Incorrect`.
    pub fn derived_first_error(&self) -> Option<usize> {
        self.first_error_index.or_else(|| {
            self.step_scores
                .iter()
                .find(|s| matches!(s.verdict, Verdict::Incorrect))
                .map(|s| s.step_index)
        })
    }
}
