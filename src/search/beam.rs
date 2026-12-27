use crate::core::{
    BudgetController, Candidate, GenerationRequest, Generator, Problem, SearchOutput,
    SearchStrategy, Verifier,
};
use crate::error::{KaholaError, Result};
use async_trait::async_trait;

/// Iterative Beam Search over candidate reasoning trajectories.
///
/// At each depth up to `max_depth`, every active beam node is expanded into
/// `branch_factor` continuations (conditioning the prompt on the prior reasoning
/// prefix so prefix-cached `SGLang`/`vLLM` servers can share KV state). Only the
/// top `beam_width` verified candidates advance to the next depth.
pub struct BeamSearchStrategy {
    beam_width: usize,
    branch_factor: usize,
    max_depth: usize,
    seed: u64,
}

impl BeamSearchStrategy {
    pub fn new(beam_width: usize, branch_factor: usize, max_depth: usize, seed: u64) -> Self {
        Self {
            beam_width: beam_width.max(1),
            branch_factor: branch_factor.max(1),
            max_depth: max_depth.max(1),
            seed,
        }
    }

    pub(crate) fn build_expansion_prompt(problem: &Problem, parent: &Candidate, depth: usize) -> String {
        let mut out = String::new();
        out.push_str(&problem.prompt);
        out.push_str("\n\nContinue and improve the following partial reasoning (depth ");
        out.push_str(&depth.to_string());
        out.push_str("):\n");
        if let Some(ref r) = parent.trajectory.reasoning_text {
            out.push_str(r);
            out.push('\n');
        }
        out.push_str(&parent.trajectory.answer_text);
        out.push_str("\n\nProduce a refined step-by-step continuation and final answer.");
        out
    }

    pub(crate) fn attach_mock_candidates(req: &mut GenerationRequest, problem: &Problem) {
        if let Some(mc) = problem.metadata.get("mock_candidates") {
            if let Some(obj) = req.metadata.as_object_mut() {
                obj.insert("mock_candidates".into(), mc.clone());
            } else {
                req.metadata = serde_json::json!({ "mock_candidates": mc });
            }
        }
    }
}

#[async_trait]
impl SearchStrategy for BeamSearchStrategy {
    fn name(&self) -> &str {
        "beam_search"
    }

    async fn search(
        &self,
        problem: &Problem,
        generator: &dyn Generator,
        verifier: Option<&dyn Verifier>,
        budget: &mut BudgetController,
    ) -> Result<SearchOutput> {
        let mut all_candidates: Vec<Candidate> = Vec::new();
        let mut active_beam: Vec<Candidate> = Vec::new();
        let mut global_idx = 0usize;

        for depth in 0..self.max_depth {
            if !budget.can_generate() {
                break;
            }
            if budget.reserve_round().is_err() {
                break;
            }

            let mut reqs: Vec<GenerationRequest> = Vec::new();
            let mut parent_ids: Vec<Option<String>> = Vec::new();

            if active_beam.is_empty() {
                for _ in 0..self.beam_width.saturating_mul(self.branch_factor) {
                    if let Some(max) = budget.budget().max_candidates {
                        if budget.snapshot().generations + reqs.len() >= max {
                            break;
                        }
                    }
                    let mut req = GenerationRequest::from_problem(problem, self.seed, global_idx);
                    req.metadata = serde_json::json!({ "depth": depth, "beam": true });
                    Self::attach_mock_candidates(&mut req, problem);
                    reqs.push(req);
                    parent_ids.push(None);
                    global_idx += 1;
                }
            } else {
                for parent in &active_beam {
                    for _ in 0..self.branch_factor {
                        if let Some(max) = budget.budget().max_candidates {
                            if budget.snapshot().generations + reqs.len() >= max {
                                break;
                            }
                        }
                        let mut req =
                            GenerationRequest::from_problem(problem, self.seed, global_idx);
                        req.prompt = Self::build_expansion_prompt(problem, parent, depth);
                        req.metadata = serde_json::json!({
                            "depth": depth,
                            "beam": true,
                            "parent_trajectory_id": parent.trajectory.id,
                        });
                        Self::attach_mock_candidates(&mut req, problem);
                        reqs.push(req);
                        parent_ids.push(Some(parent.trajectory.id.clone()));
                        global_idx += 1;
                    }
                }
            }

            if reqs.is_empty() {
                break;
            }

            let generated = generator
                .generate_batch(&reqs, budget.budget().concurrency_limit)
                .await;

            let mut layer: Vec<Candidate> = Vec::with_capacity(generated.len());
            for (res, parent_id) in generated.into_iter().zip(parent_ids) {
                let mut traj = res?;
                budget.record_generation(&traj.compute_used)?;
                if let Some(obj) = traj.metadata.as_object_mut() {
                    obj.insert("depth".into(), serde_json::json!(depth));
                    if let Some(pid) = parent_id {
                        obj.insert("parent_trajectory_id".into(), serde_json::json!(pid));
                    }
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
                layer.push(cand);
            }

            all_candidates.extend(layer.iter().cloned());

            layer.sort_by(|a, b| {
                b.selection_score
                    .unwrap_or(0.0)
                    .total_cmp(&a.selection_score.unwrap_or(0.0))
            });
            layer.truncate(self.beam_width);
            active_beam = layer;
        }

        if all_candidates.is_empty() {
            return Err(KaholaError::BudgetExceeded(
                "beam_search could not generate any candidates within budget".into(),
            ));
        }

        let mut best_idx = 0usize;
        let mut best_score = f64::NEG_INFINITY;
        for (idx, c) in all_candidates.iter().enumerate() {
            let s = c.selection_score.unwrap_or(0.0);
            if s > best_score {
                best_score = s;
                best_idx = idx;
            }
        }
        all_candidates[best_idx].selected = true;

        Ok(SearchOutput {
            problem_id: problem.id.clone(),
            strategy: self.name().to_string(),
            candidates: all_candidates,
            selected_index: best_idx,
            compute: budget.snapshot().clone(),
            selection_reason: format!(
                "beam_search (width={}, branch={}, max_depth={}, best_score={best_score:.3})",
                self.beam_width, self.branch_factor, self.max_depth
            ),
        })
    }
}
