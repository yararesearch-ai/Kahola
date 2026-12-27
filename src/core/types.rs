use serde::{Deserialize, Serialize};

/// Internal test-time compute effort hint for native reasoning models.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReasoningEffort {
    Low,
    Medium,
    High,
    Budget(u32),
}

/// Token and cost accounting for a model generation call.
/// Explicitly separates internal thinking tokens from visible output tokens.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TokenUsage {
    pub prompt_tokens: u64,
    pub thinking_tokens: u64,
    pub output_tokens: u64,
    pub latency_ms: u64,
    pub estimated_cost_usd: f64,
}

impl TokenUsage {
    pub fn total_tokens(&self) -> u64 {
        self.prompt_tokens + self.thinking_tokens + self.output_tokens
    }

    pub fn completion_tokens(&self) -> u64 {
        self.thinking_tokens + self.output_tokens
    }

    pub fn add(&mut self, other: &TokenUsage) {
        self.prompt_tokens += other.prompt_tokens;
        self.thinking_tokens += other.thinking_tokens;
        self.output_tokens += other.output_tokens;
        self.latency_ms += other.latency_ms;
        self.estimated_cost_usd += other.estimated_cost_usd;
    }
}

/// Compute accounting for a verifier call (supports both zero-token rule checks
/// and token-heavy generative PRMs / LLM judges / tool calls).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ComputeUsage {
    pub thinking_tokens: u64,
    pub output_tokens: u64,
    pub tool_calls: u64,
    pub latency_ms: u64,
    pub estimated_cost_usd: f64,
}

impl ComputeUsage {
    pub fn total_tokens(&self) -> u64 {
        self.thinking_tokens + self.output_tokens
    }

    pub fn add(&mut self, other: &ComputeUsage) {
        self.thinking_tokens += other.thinking_tokens;
        self.output_tokens += other.output_tokens;
        self.tool_calls += other.tool_calls;
        self.latency_ms += other.latency_ms;
        self.estimated_cost_usd += other.estimated_cost_usd;
    }
}

/// A single reasoning step inside a trajectory.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Step {
    pub step_index: usize,
    pub text: String,
    #[serde(default)]
    pub token_count: Option<u32>,
    #[serde(default)]
    pub reward: Option<f64>,
    #[serde(default)]
    pub metadata: serde_json::Value,
}

impl Step {
    pub fn new(step_index: usize, text: impl Into<String>) -> Self {
        Self {
            step_index,
            text: text.into(),
            token_count: None,
            reward: None,
            metadata: serde_json::Value::Null,
        }
    }
}

/// Normalized benchmark problem record.
/// Note: verifiers must never consult `ground_truth` or `step_labels`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Problem {
    pub id: String,
    pub prompt: String,
    #[serde(default)]
    pub ground_truth: Option<String>,
    #[serde(default)]
    pub solution: Option<String>,
    #[serde(default)]
    pub reasoning_steps: Vec<String>,
    #[serde(default)]
    pub step_labels: Vec<bool>,
    #[serde(default)]
    pub first_error_index: Option<usize>,
    #[serde(default)]
    pub domain: Option<String>,
    #[serde(default)]
    pub difficulty: Option<String>,
    #[serde(default)]
    pub metadata: serde_json::Value,
}

/// Request sent to a `Generator` implementation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GenerationRequest {
    pub problem_id: String,
    pub prompt: String,
    #[serde(default)]
    pub system_prompt: Option<String>,
    #[serde(default)]
    pub temperature: f64,
    #[serde(default)]
    pub max_tokens: Option<u32>,
    #[serde(default)]
    pub seed: u64,
    #[serde(default)]
    pub reasoning_effort: Option<ReasoningEffort>,
    #[serde(default)]
    pub candidate_index: usize,
    #[serde(default)]
    pub metadata: serde_json::Value,
}

impl GenerationRequest {
    pub fn from_problem(problem: &Problem, seed: u64, candidate_index: usize) -> Self {
        Self {
            problem_id: problem.id.clone(),
            prompt: problem.prompt.clone(),
            system_prompt: None,
            temperature: 0.7,
            max_tokens: None,
            seed,
            reasoning_effort: None,
            candidate_index,
            metadata: serde_json::Value::Null,
        }
    }
}

/// Ground-truth evaluation result, kept strictly distinct from verifier scores.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvaluationResult {
    pub problem_id: String,
    pub trajectory_id: String,
    pub correct: bool,
    #[serde(default)]
    pub predicted_answer: Option<String>,
    #[serde(default)]
    pub ground_truth: Option<String>,
    #[serde(default)]
    pub match_kind: String,
    #[serde(default)]
    pub metadata: serde_json::Value,
}
