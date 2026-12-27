use crate::config::SelectionMode;
use crate::core::{
    BudgetController, Candidate, GenerationRequest, Generator, Problem, SearchOutput,
    SearchStrategy, Verifier,
};
use crate::error::{KaholaError, Result};
use crate::search::beam::BeamSearchStrategy;
use crate::search::best_of_n::select_candidate;
use async_trait::async_trait;

/// Diverse Verifier Tree Search (DVTS).
///
/// Splits the candidate budget into `num_trees` independent subtrees seeded
/// separately so reasoning paths stay diverse, expands each subtree with
/// beam width 1 and `branch_factor` continuations per depth, and selects the
/// final answer across all subtree winners using `SelectionMode`.
pub struct DvtsStrategy {
    num_trees: usize,
    branch_factor: usize,
    max_depth: usize,
    selection: SelectionMode,
    seed: u64,
}

impl DvtsStrategy {
    pub fn new(
        num_trees: usize,
        branch_factor: usize,
        max_depth: usize,
        selection: SelectionMode,
        seed: u64,
    ) -> Self {
        Self {
            num_trees: num_trees.max(1),
            branch_factor: branch_factor.max(1),
            max_depth: max_depth.max(1),
            selection,
            seed,
        }
    }
}

#[async_trait]
impl SearchStrategy for DvtsStrategy {
    fn name(&self) -> &str {
        "dvts"
    }

    async fn search(
        &self,
        problem: &Problem,
        generator: &dyn Generator,
        verifier: Option<&dyn Verifier>,
        budget: &mut BudgetController,
    ) -> Result<SearchOutput> {
        let mut all_candidates: Vec<Candidate> = Vec::new();
        let mut winners: Vec<Candidate> = Vec::with_capacity(self.num_trees);
        let mut global_idx = 0usize;

        for tree_id in 0..self.num_trees {
            if !budget.can_generate() {
                break;
            }
            let tree_seed = self
                .seed
                .wrapping_add((tree_id as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let mut active: Option<Candidate> = None;

            for depth in 0..self.max_depth {
                let mut reqs: Vec<GenerationRequest> = Vec::new();
                for _ in 0..self.branch_factor {
                    if let Some(max) = budget.budget().max_candidates {
                        if budget.snapshot().generations + reqs.len() >= max {
                            break;
                        }
                    }
                    let mut req =
                        GenerationRequest::from_problem(problem, tree_seed, global_idx);
                    if let Some(ref parent) = active {
                        req.prompt = BeamSearchStrategy::build_expansion_prompt(problem, parent, depth);
                    }
                    req.metadata = serde_json::json!({
                        "tree_id": tree_id,
                        "depth": depth,
                    });
                    BeamSearchStrategy::attach_mock_candidates(&mut req, problem);
                    reqs.push(req);
                    global_idx += 1;
                }

                if reqs.is_empty() {
                    break;
                }

                let generated = generator
                    .generate_batch(&reqs, budget.budget().concurrency_limit)
                    .await;

                let mut best_in_depth: Option<Candidate> = None;
                for res in generated {
                    let mut traj = res?;
                    budget.record_generation(&traj.compute_used)?;
                    if let Some(obj) = traj.metadata.as_object_mut() {
                        obj.insert("tree_id".into(), serde_json::json!(tree_id));
                        obj.insert("depth".into(), serde_json::json!(depth));
                    }
                    let mut cand = Candidate::new(traj);
                    if let Some(v) = verifier {
                        if budget.can_verify() {
                            let vres = v.verify(problem, &cand.trajectory).await?;
                            budget.record_verification(&vres.verifier_compute)?;
                            cand.selection_score = vres.score;
                            cand.verification = Some(vres);
                        }
                    }
                    all_candidates.push(cand.clone());

                    let replace = match best_in_depth {
                        None => true,
                        Some(ref cur) => {
                            cand.selection_score.unwrap_or(0.0)
                                > cur.selection_score.unwrap_or(0.0)
                        }
                    };
                    if replace {
                        best_in_depth = Some(cand);
                    }
                }

                active = best_in_depth;
            }

            if let Some(w) = active {
                winners.push(w);
            }
        }

        if all_candidates.is_empty() {
            return Err(KaholaError::BudgetExceeded(
                "dvts could not generate any candidates within budget".into(),
            ));
        }

        let (winner_idx, pick_reason) = select_candidate(&mut winners, self.selection);
        let chosen_id = winners
            .get(winner_idx)
            .map(|c| c.trajectory.id.clone())
            .unwrap_or_default();
        let selected_index = all_candidates
            .iter()
            .position(|c| c.trajectory.id == chosen_id)
            .unwrap_or(0);
        all_candidates[selected_index].selected = true;

        Ok(SearchOutput {
            problem_id: problem.id.clone(),
            strategy: self.name().to_string(),
            candidates: all_candidates,
            selected_index,
            compute: budget.snapshot().clone(),
            selection_reason: format!(
                "dvts (trees={}, winners={}, branch={}, max_depth={}); {pick_reason}",
                self.num_trees,
                winners.len(),
                self.branch_factor,
                self.max_depth
            ),
        })
    }
}
