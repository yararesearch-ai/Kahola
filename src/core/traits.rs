use crate::core::budget::{BudgetController, ComputeSnapshot};
use crate::core::candidate::Candidate;
use crate::core::trajectory::Trajectory;
use crate::core::types::{EvaluationResult, GenerationRequest, Problem};
use crate::core::verification::{StepScore, VerificationResult};
use crate::error::Result;
use async_trait::async_trait;
use futures::stream::{self, StreamExt};
use serde::{Deserialize, Serialize};

/// Output returned by any `SearchStrategy`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchOutput {
    pub problem_id: String,
    pub strategy: String,
    pub candidates: Vec<Candidate>,
    pub selected_index: usize,
    pub compute: ComputeSnapshot,
    pub selection_reason: String,
}

impl SearchOutput {
    pub fn selected(&self) -> Option<&Candidate> {
        self.candidates.get(self.selected_index)
    }
}

/// Provider-agnostic async generator interface.
#[async_trait]
pub trait Generator: Send + Sync {
    fn id(&self) -> &str;

    async fn generate(&self, req: &GenerationRequest) -> Result<Trajectory>;

    /// Generate multiple requests concurrently up to `concurrency` in flight.
    async fn generate_batch(
        &self,
        reqs: &[GenerationRequest],
        concurrency: usize,
    ) -> Vec<Result<Trajectory>> {
        let limit = concurrency.max(1);
        let futs: Vec<_> = reqs.iter().map(|req| self.generate(req)).collect();
        stream::iter(futs).buffered(limit).collect().await
    }
}

/// Generic verifier interface (rule-based, step checker, GenPRM, HTTP sidecar, ensemble).
/// Implementations must NOT inspect `problem.ground_truth`.
#[async_trait]
pub trait Verifier: Send + Sync {
    fn id(&self) -> &str;

    async fn verify(&self, problem: &Problem, trajectory: &Trajectory)
        -> Result<VerificationResult>;
}

/// Aggregates step-level and optional outcome-level scores into a single trajectory score.
pub trait RewardAggregator: Send + Sync {
    fn name(&self) -> &str;
    fn aggregate(&self, step_scores: &[StepScore], outcome_score: Option<f64>) -> Option<f64>;
}

/// Generic search / selection strategy operating solely against core traits.
#[async_trait]
pub trait SearchStrategy: Send + Sync {
    fn name(&self) -> &str;

    async fn search(
        &self,
        problem: &Problem,
        generator: &dyn Generator,
        verifier: Option<&dyn Verifier>,
        budget: &mut BudgetController,
    ) -> Result<SearchOutput>;
}

/// Evaluates a selected trajectory against ground truth.
pub trait Evaluator: Send + Sync {
    fn evaluate(&self, problem: &Problem, trajectory: &Trajectory) -> EvaluationResult;
}

/// Loads normalized benchmark problems from any source.
pub trait DatasetAdapter: Send + Sync {
    fn name(&self) -> &str;
    fn load(&self) -> Result<Vec<Problem>>;
}

/// Request sent to an isolated `Sandbox` implementation (never raw host `sh -c`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExecutionRequest {
    pub program: String,
    #[serde(default)]
    pub args: Vec<String>,
    /// Optional inline files `(relative_path, contents)` written into the
    /// sandbox's isolated working directory prior to execution.
    #[serde(default)]
    pub files: Vec<(String, String)>,
    #[serde(default = "default_timeout_ms")]
    pub timeout_ms: u64,
    #[serde(default = "default_max_output_bytes")]
    pub max_output_bytes: usize,
}

fn default_timeout_ms() -> u64 {
    5_000
}

fn default_max_output_bytes() -> usize {
    64 * 1024
}

/// Structured output returned by a `Sandbox`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExecutionOutput {
    pub exit_code: Option<i32>,
    pub stdout: String,
    pub stderr: String,
    pub timed_out: bool,
    pub truncated: bool,
    pub duration_ms: u64,
}

impl ExecutionOutput {
    pub fn succeeded(&self) -> bool {
        !self.timed_out && self.exit_code == Some(0)
    }
}

/// Explicit isolation boundary for tool/code execution verifiers.
#[async_trait]
pub trait Sandbox: Send + Sync {
    fn id(&self) -> &str;
    async fn execute(&self, req: &ExecutionRequest) -> Result<ExecutionOutput>;
}
