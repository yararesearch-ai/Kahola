use crate::config::SelectionMode;
use crate::core::{
    BudgetController, Candidate, GenerationRequest, Generator, Problem, SearchOutput,
    SearchStrategy, Verifier,
};
use crate::error::{KaholaError, Result};
use crate::search::best_of_n::select_candidate;
use async_trait::async_trait;
use std::collections::BTreeMap;
use std::sync::Arc;

/// Budget-aware adaptive test-time compute strategy.
///
/// 1. Starts cheap with `initial_n` parallel rollouts.
/// 2. Stops early if answer consensus >= `consensus_threshold` AND mean/best
///    verifier score >= `confidence_threshold`.
/// 3. Otherwise escalates in batches of `step_n` up to `max_n` (respecting
///    `BudgetController`), and optionally runs a stronger `escalation_verifier`
///    on the expanded pool before final selection.
pub struct AdaptiveStrategy {
    initial_n: usize,
    step_n: usize,
    max_n: usize,
    confidence_threshold: f64,
    consensus_threshold: f64,
    selection: SelectionMode,
    seed: u64,
    escalation_verifier: Option<Arc<dyn Verifier>>,
}

impl AdaptiveStrategy {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        initial_n: usize,
        step_n: usize,
        max_n: usize,
        confidence_threshold: f64,
        consensus_threshold: f64,
        selection: SelectionMode,
        seed: u64,
        escalation_verifier: Option<Arc<dyn Verifier>>,
    ) -> Self {
        let init = initial_n.max(1);
        Self {
            initial_n: init,
            step_n: step_n.max(1),
            max_n: max_n.max(init),
            confidence_threshold,
            consensus_threshold,
            selection,
            seed,
            escalation_verifier,
        }
    }

    fn consensus_ratio(candidates: &[Candidate]) -> f64 {
        let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
        let mut total = 0usize;
        for c in candidates {
            if let Some(ans) = c.trajectory.extracted_answer.as_deref() {
                *counts.entry(ans).or_insert(0) += 1;
                total += 1;
            }
        }
        if total == 0 {
            return 0.0;
        }
        let max_count = counts.into_values().max().unwrap_or(0);
        max_count as f64 / total as f64
    }

    fn best_score(candidates: &[Candidate]) -> f64 {
        candidates
            .iter()
            .filter_map(|c| c.selection_score)
            .reduce(f64::max)
            .unwrap_or(0.0)
    }
}

#[async_trait]
impl SearchStrategy for AdaptiveStrategy {
    fn name(&self) -> &str {
        "adaptive"
    }

    async fn search(
        &self,
        problem: &Problem,
        generator: &dyn Generator,
        verifier: Option<&dyn Verifier>,
        budget: &mut BudgetController,
    ) -> Result<SearchOutput> {
        let mut candidates: Vec<Candidate> = Vec::new();
        let mut next_idx = 0usize;
        let mut escalations = 0usize;
        let mut used_escalation_verifier = false;
        let mut stop_reason = String::new();

        loop {
            let batch_target = if next_idx == 0 {
                self.initial_n
            } else {
                self.step_n
            };
            let rem_strategy = self.max_n.saturating_sub(candidates.len());
            let rem_budget = budget
                .budget()
                .max_candidates
                .map(|m| m.saturating_sub(budget.snapshot().generations))
                .unwrap_or(usize::MAX);
            let batch_count = batch_target.min(rem_strategy).min(rem_budget);

            if batch_count == 0 || !budget.can_generate() {
                if stop_reason.is_empty() {
                    stop_reason = format!("reached candidate ceiling ({})", candidates.len());
                }
                break;
            }

            let reqs: Vec<GenerationRequest> = (0..batch_count)
                .map(|i| {
                    let mut r = GenerationRequest::from_problem(problem, self.seed, next_idx + i);
                    if let Some(mc) = problem.metadata.get("mock_candidates") {
                        r.metadata = serde_json::json!({ "mock_candidates": mc });
                    }
                    r
                })
                .collect();
            next_idx += batch_count;

            let generated = generator
                .generate_batch(&reqs, budget.budget().concurrency_limit)
                .await;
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

            let consensus = Self::consensus_ratio(&candidates);
            let best_score = Self::best_score(&candidates);
            let confident = if verifier.is_some() {
                best_score >= self.confidence_threshold
            } else {
                true
            };

            if consensus >= self.consensus_threshold && confident {
                stop_reason = format!(
                    "early stop at n={} (consensus={consensus:.2}, best_score={best_score:.2}, escalations={escalations})",
                    candidates.len()
                );
                break;
            }

            if candidates.len() >= self.max_n {
                stop_reason = format!(
                    "max_n={} reached (consensus={consensus:.2}, best_score={best_score:.2}, escalations={escalations})",
                    self.max_n
                );
                break;
            }

            escalations += 1;
        }

        if candidates.is_empty() {
            return Err(KaholaError::BudgetExceeded(
                "adaptive strategy could not generate any candidate within budget".into(),
            ));
        }

        // If we escalated due to uncertainty/disagreement and have a stronger
        // escalation verifier configured, re-score the candidate pool with it.
        if escalations > 0 {
            if let Some(ref esc_v) = self.escalation_verifier {
                for cand in &mut candidates {
                    if !budget.can_verify() {
                        break;
                    }
                    let vres = esc_v.verify(problem, &cand.trajectory).await?;
                    budget.record_verification(&vres.verifier_compute)?;
                    cand.selection_score = vres.score;
                    cand.verification = Some(vres);
                    used_escalation_verifier = true;
                }
            }
        }

        let (selected_index, pick_reason) = select_candidate(&mut candidates, self.selection);
        candidates[selected_index].selected = true;

        let reason = if used_escalation_verifier {
            format!("{stop_reason}; escalated verifier; {pick_reason}")
        } else {
            format!("{stop_reason}; {pick_reason}")
        };

        Ok(SearchOutput {
            problem_id: problem.id.clone(),
            strategy: self.name().to_string(),
            candidates,
            selected_index,
            compute: budget.snapshot().clone(),
            selection_reason: reason,
        })
    }
}
