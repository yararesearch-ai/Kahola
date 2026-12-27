use crate::core::{
    BudgetController, Candidate, GenerationRequest, Generator, Problem, SearchOutput,
    SearchStrategy, Verifier,
};
use crate::error::{KaholaError, Result};
use crate::search::beam::BeamSearchStrategy;
use async_trait::async_trait;

/// Parallel-Distill-Refine (PDR) strategy.
///
/// 1. Generates `num_candidates` parallel rollouts concurrently.
/// 2. Optionally verifies each rollout with `verifier`.
/// 3. Synthesizes a compact summary of the candidate pool (and verifier feedback)
///    into a single refined trajectory via the generator.
/// 4. Re-verifies the refined trajectory and selects the highest-scoring candidate
///    (or always the refined output when `prefer_refined` is true).
pub struct ParallelDistillRefineStrategy {
    num_candidates: usize,
    prefer_refined: bool,
    seed: u64,
}

impl ParallelDistillRefineStrategy {
    pub fn new(num_candidates: usize, prefer_refined: bool, seed: u64) -> Self {
        Self {
            num_candidates: num_candidates.max(1),
            prefer_refined,
            seed,
        }
    }

    fn build_synthesis_prompt(problem: &Problem, pool: &[Candidate]) -> String {
        let mut out = String::new();
        out.push_str(&problem.prompt);
        out.push_str("\n\nBelow are candidate attempts and optional verifier signals. ");
        out.push_str("Compare them critically, resolve disagreements, avoid repeated mistakes, and produce the best final solution.\n");
        for (i, cand) in pool.iter().enumerate() {
            let ans = cand
                .trajectory
                .extracted_answer
                .as_deref()
                .unwrap_or("(unextracted)");
            let score_str = cand
                .selection_score
                .map(|s| format!("{s:.2}"))
                .unwrap_or_else(|| "n/a".into());
            let verdict_str = cand
                .verification
                .as_ref()
                .map(|v| v.verdict.label())
                .unwrap_or("unverified");
            out.push_str(&format!(
                "\n[Attempt {}] answer={ans} verdict={verdict_str} score={score_str}\n{}\n",
                i + 1,
                cand.trajectory.answer_text
            ));
        }
        out
    }
}

#[async_trait]
impl SearchStrategy for ParallelDistillRefineStrategy {
    fn name(&self) -> &str {
        "parallel_distill_refine"
    }

    async fn search(
        &self,
        problem: &Problem,
        generator: &dyn Generator,
        verifier: Option<&dyn Verifier>,
        budget: &mut BudgetController,
    ) -> Result<SearchOutput> {
        let rem = budget
            .budget()
            .max_candidates
            .map(|m| m.saturating_sub(budget.snapshot().generations))
            .unwrap_or(self.num_candidates + 1);
        let pool_n = self.num_candidates.min(rem);
        if pool_n == 0 || !budget.can_generate() {
            return Err(KaholaError::BudgetExceeded(
                "parallel_distill_refine has no candidate budget remaining".into(),
            ));
        }

        let reqs: Vec<GenerationRequest> = (0..pool_n)
            .map(|idx| {
                let mut r = GenerationRequest::from_problem(problem, self.seed, idx);
                r.metadata = serde_json::json!({ "role": "pdr_pool", "pool_index": idx });
                BeamSearchStrategy::attach_mock_candidates(&mut r, problem);
                r
            })
            .collect();

        let generated = generator
            .generate_batch(&reqs, budget.budget().concurrency_limit)
            .await;

        let mut candidates: Vec<Candidate> = Vec::with_capacity(pool_n + 1);
        for res in generated {
            let traj = res?;
            budget.record_generation(&traj.compute_used)?;
            let mut cand = Candidate::new(traj);
            if let Some(v) = verifier {
                if budget.can_verify() {
                    let vres = v.verify(problem, &cand.trajectory).await?;
                    budget.record_verification(&vres.verifier_compute)?;
                    cand.selection_score = vres.score;
                    cand.verification = Some(vres);
                }
            }
            candidates.push(cand);
        }

        // Synthesis / distillation pass (only if budget allows one more generation)
        let mut did_refine = false;
        if budget.can_generate() {
            let mut synth_req = GenerationRequest::from_problem(problem, self.seed, pool_n);
            synth_req.prompt = Self::build_synthesis_prompt(problem, &candidates);
            synth_req.metadata = serde_json::json!({ "role": "pdr_synthesis", "pool_size": candidates.len() });
            BeamSearchStrategy::attach_mock_candidates(&mut synth_req, problem);

            let mut synth_traj = generator.generate(&synth_req).await?;
            budget.record_generation(&synth_traj.compute_used)?;
            if let Some(obj) = synth_traj.metadata.as_object_mut() {
                obj.insert("role".into(), serde_json::json!("pdr_synthesis"));
            }
            let mut synth_cand = Candidate::new(synth_traj);
            if let Some(v) = verifier {
                if budget.can_verify() {
                    let vres = v.verify(problem, &synth_cand.trajectory).await?;
                    budget.record_verification(&vres.verifier_compute)?;
                    synth_cand.selection_score = vres.score;
                    synth_cand.verification = Some(vres);
                }
            }
            candidates.push(synth_cand);
            did_refine = true;
        }

        let selected_index = if self.prefer_refined && did_refine {
            candidates.len() - 1
        } else {
            let mut best_idx = 0usize;
            let mut best_score = f64::NEG_INFINITY;
            for (idx, c) in candidates.iter().enumerate() {
                let s = c.selection_score.unwrap_or(0.0);
                if s >= best_score {
                    best_score = s;
                    best_idx = idx;
                }
            }
            best_idx
        };

        candidates[selected_index].selected = true;

        Ok(SearchOutput {
            problem_id: problem.id.clone(),
            strategy: self.name().to_string(),
            candidates,
            selected_index,
            compute: budget.snapshot().clone(),
            selection_reason: format!(
                "parallel_distill_refine (pool={pool_n}, refined={did_refine}, prefer_refined={})",
                self.prefer_refined
            ),
        })
    }
}
