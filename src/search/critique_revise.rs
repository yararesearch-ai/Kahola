use crate::core::{
    BudgetController, Candidate, GenerationRequest, Generator, Problem, SearchOutput,
    SearchStrategy, Verdict, Verifier,
};
use crate::error::{KaholaError, Result};
use async_trait::async_trait;

/// Sequential `Generate → Verify → Critique → Revise → Re-verify` strategy.
/// Designed so researchers can compare sequential refinement against parallel
/// `BestOfN` under the **exact same `ComputeBudget`**.
pub struct CritiqueReviseStrategy {
    max_rounds: usize,
    stop_threshold: f64,
    select_best: bool,
    seed: u64,
}

impl CritiqueReviseStrategy {
    pub fn new(max_rounds: usize, stop_threshold: f64, select_best: bool, seed: u64) -> Self {
        Self {
            max_rounds: max_rounds.max(1),
            stop_threshold,
            select_best,
            seed,
        }
    }

    fn build_revision_prompt(problem: &Problem, prev: &Candidate) -> String {
        let mut out = String::new();
        out.push_str(&problem.prompt);
        out.push_str("\n\nYour previous attempt was:\n");
        if let Some(ref r) = prev.trajectory.reasoning_text {
            out.push_str(r);
            out.push('\n');
        }
        out.push_str(&prev.trajectory.answer_text);
        out.push_str("\n\nVerifier feedback:\n");
        if let Some(ref v) = prev.verification {
            out.push_str(&format!("Verdict: {}\n", v.verdict.label()));
            if let Some(idx) = v.derived_first_error() {
                out.push_str(&format!("First detected error step: {idx}\n"));
            }
            if let Some(ref crit) = v.critique {
                out.push_str(&format!("Critique: {crit}\n"));
            } else if let Some(ref expl) = v.explanation {
                out.push_str(&format!("Explanation: {expl}\n"));
            }
        }
        out.push_str(
            "\nRevise your reasoning carefully to fix the issue above and provide the corrected final answer.",
        );
        out
    }
}

#[async_trait]
impl SearchStrategy for CritiqueReviseStrategy {
    fn name(&self) -> &str {
        "critique_revise"
    }

    async fn search(
        &self,
        problem: &Problem,
        generator: &dyn Generator,
        verifier: Option<&dyn Verifier>,
        budget: &mut BudgetController,
    ) -> Result<SearchOutput> {
        let mut candidates: Vec<Candidate> = Vec::new();
        let mut stop_reason = "completed max rounds".to_string();

        for round in 0..self.max_rounds {
            if !budget.can_generate() {
                stop_reason = format!("budget exhausted before round {round}");
                break;
            }
            if budget.reserve_round().is_err() {
                stop_reason = format!("max_sequential_rounds reached before round {round}");
                break;
            }

            let mut req = if let Some(prev) = candidates.last() {
                let mut r = GenerationRequest::from_problem(problem, self.seed, round);
                r.prompt = Self::build_revision_prompt(problem, prev);
                r.metadata = serde_json::json!({
                    "round": round,
                    "role": "revision",
                    "previous_trajectory_id": prev.trajectory.id,
                });
                r
            } else {
                let mut r = GenerationRequest::from_problem(problem, self.seed, round);
                r.metadata = serde_json::json!({ "round": round, "role": "initial" });
                r
            };
            // Allow deterministic test fixtures to supply distinct per-round candidates via metadata.
            if req.metadata.get("mock_candidates").is_none() {
                if let Some(mc) = problem.metadata.get("mock_candidates") {
                    if let Some(obj) = req.metadata.as_object_mut() {
                        obj.insert("mock_candidates".into(), mc.clone());
                    }
                }
            }

            let traj = generator.generate(&req).await?;
            budget.record_generation(&traj.compute_used)?;
            let mut cand = Candidate::new(traj);

            let mut verified_ok = false;
            if let Some(v) = verifier {
                if budget.can_verify() {
                    let vres = v.verify(problem, &cand.trajectory).await?;
                    let score = vres.score.unwrap_or(0.0);
                    verified_ok = matches!(vres.verdict, Verdict::Correct) && score >= self.stop_threshold;
                    budget.record_verification(&vres.verifier_compute)?;
                    cand.selection_score = vres.score;
                    cand.verification = Some(vres);
                }
            }
            candidates.push(cand);

            if verified_ok {
                stop_reason = format!("early stop: verified correct on round {round}");
                break;
            }
        }

        if candidates.is_empty() {
            return Err(KaholaError::BudgetExceeded(
                "critique_revise could not execute any round within budget".into(),
            ));
        }

        let selected_index = if self.select_best {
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
        } else {
            candidates.len() - 1
        };

        candidates[selected_index].selected = true;

        Ok(SearchOutput {
            problem_id: problem.id.clone(),
            strategy: self.name().to_string(),
            candidates,
            selected_index,
            compute: budget.snapshot().clone(),
            selection_reason: stop_reason,
        })
    }
}
