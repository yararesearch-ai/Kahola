use crate::config::SelectionMode;
use crate::core::{
    BudgetController, Candidate, GenerationRequest, Generator, Problem, SearchOutput,
    SearchStrategy, Verifier,
};
use crate::error::{KaholaError, Result};
use async_trait::async_trait;
use std::collections::BTreeMap;

/// Parallel Best-of-N strategy supporting verifier argmax, majority vote
/// (self-consistency), and verifier-weighted majority voting.
pub struct BestOfNStrategy {
    n: usize,
    seed: u64,
    selection: SelectionMode,
}

impl BestOfNStrategy {
    pub fn new(n: usize, seed: u64, selection: SelectionMode) -> Self {
        Self {
            n: n.max(1),
            seed,
            selection,
        }
    }
}

#[async_trait]
impl SearchStrategy for BestOfNStrategy {
    fn name(&self) -> &str {
        "best_of_n"
    }

    async fn search(
        &self,
        problem: &Problem,
        generator: &dyn Generator,
        verifier: Option<&dyn Verifier>,
        budget: &mut BudgetController,
    ) -> Result<SearchOutput> {
        let allowed = budget
            .budget()
            .max_candidates
            .map(|m| m.saturating_sub(budget.snapshot().generations))
            .unwrap_or(self.n);
        let count = self.n.min(allowed);
        if count == 0 || !budget.can_generate() {
            return Err(KaholaError::BudgetExceeded(
                "no candidate budget remaining for best_of_n".into(),
            ));
        }

        let reqs: Vec<GenerationRequest> = (0..count)
            .map(|idx| GenerationRequest::from_problem(problem, self.seed, idx))
            .collect();

        let concurrency = budget.budget().concurrency_limit;
        let generated = generator.generate_batch(&reqs, concurrency).await;

        let mut candidates = Vec::with_capacity(count);
        for res in generated {
            let traj = res?;
            budget.record_generation(&traj.compute_used)?;
            candidates.push(Candidate::new(traj));
        }

        if let Some(v) = verifier {
            for cand in &mut candidates {
                if !budget.can_verify() {
                    break;
                }
                let vres = v.verify(problem, &cand.trajectory).await?;
                budget.record_verification(&vres.verifier_compute)?;
                cand.selection_score = vres.score;
                cand.verification = Some(vres);
            }
        }

        let (selected_index, reason) = select_candidate(&mut candidates, self.selection);
        if let Some(chosen) = candidates.get_mut(selected_index) {
            chosen.selected = true;
        }

        Ok(SearchOutput {
            problem_id: problem.id.clone(),
            strategy: format!("best_of_n({:?})", self.selection),
            candidates,
            selected_index,
            compute: budget.snapshot().clone(),
            selection_reason: reason,
        })
    }
}

/// Select the winning candidate index from already-generated (and optionally verified)
/// candidates. Reusable by both `BestOfNStrategy` and the Verifier Arena.
pub fn select_candidate(candidates: &mut [Candidate], mode: SelectionMode) -> (usize, String) {
    if candidates.is_empty() {
        return (0, "no candidates".into());
    }

    match mode {
        SelectionMode::First => (0, "first candidate".into()),
        SelectionMode::VerifierArgmax => {
            let mut best_idx = 0usize;
            let mut best_score = f64::NEG_INFINITY;
            for (idx, cand) in candidates.iter().enumerate() {
                let s = cand.selection_score.unwrap_or(0.0);
                if s > best_score {
                    best_score = s;
                    best_idx = idx;
                }
            }
            (best_idx, format!("verifier argmax (score={best_score:.3})"))
        }
        SelectionMode::MajorityVote => {
            let mut counts: BTreeMap<String, (usize, usize)> = BTreeMap::new();
            for (idx, cand) in candidates.iter().enumerate() {
                if let Some(ans) = cand.trajectory.extracted_answer.as_deref() {
                    let entry = counts.entry(ans.to_string()).or_insert((0, idx));
                    entry.0 += 1;
                }
            }
            if let Some((ans, (count, first_idx))) = counts.into_iter().max_by_key(|(_, (c, _))| *c)
            {
                (
                    first_idx,
                    format!("majority vote (answer='{ans}', votes={count})"),
                )
            } else {
                (0, "majority vote fallback (no extracted answers)".into())
            }
        }
        SelectionMode::WeightedMajority => {
            let mut weights: BTreeMap<String, (f64, usize, f64)> = BTreeMap::new();
            for (idx, cand) in candidates.iter().enumerate() {
                let w = cand.selection_score.unwrap_or(1.0).max(0.0);
                if let Some(ans) = cand.trajectory.extracted_answer.as_deref() {
                    let entry = weights
                        .entry(ans.to_string())
                        .or_insert((0.0, idx, f64::NEG_INFINITY));
                    entry.0 += w;
                    if w > entry.2 {
                        entry.1 = idx;
                        entry.2 = w;
                    }
                }
            }
            if let Some((ans, (total_w, rep_idx, _))) = weights
                .into_iter()
                .max_by(|(_, a), (_, b)| a.0.total_cmp(&b.0))
            {
                (
                    rep_idx,
                    format!("weighted majority (answer='{ans}', weight={total_w:.3})"),
                )
            } else {
                select_candidate(candidates, SelectionMode::VerifierArgmax)
            }
        }
    }
}
