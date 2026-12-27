use crate::core::types::{ReasoningEffort, Step, TokenUsage};
use crate::core::verification::StepScore;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// First-class reasoning trajectory keeping internal thinking text, parsed steps,
/// visible answer text, and token usage cleanly separated.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Trajectory {
    pub id: String,
    pub problem_id: String,
    pub generator_id: String,
    pub seed: u64,
    pub cache_key: String,
    #[serde(default)]
    pub reasoning_text: Option<String>,
    #[serde(default)]
    pub steps: Vec<Step>,
    pub answer_text: String,
    #[serde(default)]
    pub extracted_answer: Option<String>,
    #[serde(default)]
    pub verifier_step_scores: BTreeMap<String, Vec<StepScore>>,
    #[serde(default)]
    pub total_reward: Option<f64>,
    #[serde(default)]
    pub internal_effort: Option<ReasoningEffort>,
    pub compute_used: TokenUsage,
    #[serde(default)]
    pub metadata: serde_json::Value,
}
