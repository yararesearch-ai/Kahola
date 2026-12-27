use crate::core::{
    BudgetController, Candidate, GenerationRequest, Generator, Problem, SearchOutput,
    SearchStrategy, Verifier,
};
use crate::error::{KaholaError, Result};
use async_trait::async_trait;

/// Single-shot baseline strategy (generates 1 trajectory, optionally verifies it).
pub struct DirectStrategy {
    seed: u64,
}

impl DirectStrategy {
    pub fn new(seed: u64) -> Self {
        Self { seed }
    }
}

#[async_trait]
impl SearchStrategy for DirectStrategy {
    fn name(&self) -> &str {
        "direct"
    }

    async fn search(
        &self,
        problem: &Problem,
        generator: &dyn Generator,
        verifier: Option<&dyn Verifier>,
        budget: &mut BudgetController,
    ) -> Result<SearchOutput> {
        if !budget.can_generate() {
            return Err(KaholaError::BudgetExceeded(
                "cannot generate even one trajectory within budget".into(),
            ));
        }

        let req = GenerationRequest::from_problem(problem, self.seed, 0);
        let trajectory = generator.generate(&req).await?;
        budget.record_generation(&trajectory.compute_used)?;

        let mut candidate = Candidate::new(trajectory);
        if let Some(v) = verifier {
            if budget.can_verify() {
                let vres = v.verify(problem, &candidate.trajectory).await?;
                budget.record_verification(&vres.verifier_compute)?;
                candidate.selection_score = vres.score;
                candidate.verification = Some(vres);
            }
        }
        candidate.selected = true;

        Ok(SearchOutput {
            problem_id: problem.id.clone(),
            strategy: self.name().to_string(),
            candidates: vec![candidate],
            selected_index: 0,
            compute: budget.snapshot().clone(),
            selection_reason: "direct single-shot generation".to_string(),
        })
    }
}
