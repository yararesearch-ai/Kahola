use crate::core::{
    BudgetController, Candidate, GenerationRequest, Generator, Problem, SearchOutput,
    SearchStrategy, Verifier,
};
use crate::error::{KaholaError, Result};
use crate::search::beam::BeamSearchStrategy;
use async_trait::async_trait;

#[derive(Debug, Clone)]
struct MctsNode {
    parent: Option<usize>,
    children: Vec<usize>,
    visits: usize,
    total_reward: f64,
    depth: usize,
    candidate_index: Option<usize>,
}

/// Monte Carlo Tree Search (UCT) over reasoning trajectories.
///
/// Each iteration runs:
/// 1. **Selection:** descend from root picking highest UCT child.
/// 2. **Expansion:** generate a new child trajectory from the selected node.
/// 3. **Evaluation:** score with `verifier` (or `0.5` when no verifier).
/// 4. **Backpropagation:** update visit count & cumulative reward up to root.
///
/// Tree links (`node_id`, `parent_node_id`, `depth`) are stored in each
/// trajectory's `metadata` for downstream inspection or visualization.
pub struct MctsStrategy {
    iterations: usize,
    max_depth: usize,
    exploration_c: f64,
    seed: u64,
}

impl MctsStrategy {
    pub fn new(iterations: usize, max_depth: usize, exploration_c: f64, seed: u64) -> Self {
        Self {
            iterations: iterations.max(1),
            max_depth: max_depth.max(1),
            exploration_c: exploration_c.max(0.0),
            seed,
        }
    }

    fn uct_score(node: &MctsNode, parent_visits: usize, c: f64) -> f64 {
        if node.visits == 0 {
            return f64::INFINITY;
        }
        let exploit = node.total_reward / node.visits as f64;
        let explore = c * ((parent_visits.max(1) as f64).ln() / node.visits as f64).sqrt();
        exploit + explore
    }
}

#[async_trait]
impl SearchStrategy for MctsStrategy {
    fn name(&self) -> &str {
        "mcts"
    }

    async fn search(
        &self,
        problem: &Problem,
        generator: &dyn Generator,
        verifier: Option<&dyn Verifier>,
        budget: &mut BudgetController,
    ) -> Result<SearchOutput> {
        let mut nodes: Vec<MctsNode> = vec![MctsNode {
            parent: None,
            children: Vec::new(),
            visits: 0,
            total_reward: 0.0,
            depth: 0,
            candidate_index: None,
        }];
        let mut candidates: Vec<Candidate> = Vec::new();

        for iter in 0..self.iterations {
            if !budget.can_generate() {
                break;
            }

            // 1. Selection via UCT
            let mut current = 0usize;
            while nodes[current].depth < self.max_depth && !nodes[current].children.is_empty() {
                let parent_visits = nodes[current].visits.max(1);
                // Allow expanding a new branch directly when fewer than 2 children exist at shallow nodes.
                if nodes[current].children.len() < 2 {
                    break;
                }
                let best_child = nodes[current]
                    .children
                    .iter()
                    .copied()
                    .max_by(|&a, &b| {
                        Self::uct_score(&nodes[a], parent_visits, self.exploration_c).total_cmp(
                            &Self::uct_score(&nodes[b], parent_visits, self.exploration_c),
                        )
                    })
                    .unwrap_or(nodes[current].children[0]);
                current = best_child;
            }

            // 2. Expansion
            let new_node_id = nodes.len();
            let new_depth = nodes[current].depth + 1;
            let mut req = GenerationRequest::from_problem(problem, self.seed, iter);
            if let Some(cand_idx) = nodes[current].candidate_index {
                req.prompt =
                    BeamSearchStrategy::build_expansion_prompt(problem, &candidates[cand_idx], new_depth);
            }
            req.metadata = serde_json::json!({
                "mcts_iter": iter,
                "node_id": new_node_id,
                "parent_node_id": current,
                "depth": new_depth,
            });
            BeamSearchStrategy::attach_mock_candidates(&mut req, problem);

            let mut traj = generator.generate(&req).await?;
            budget.record_generation(&traj.compute_used)?;
            if let Some(obj) = traj.metadata.as_object_mut() {
                obj.insert("node_id".into(), serde_json::json!(new_node_id));
                obj.insert("parent_node_id".into(), serde_json::json!(current));
                obj.insert("depth".into(), serde_json::json!(new_depth));
                obj.insert("mcts_iter".into(), serde_json::json!(iter));
            }

            // 3. Evaluation
            let mut cand = Candidate::new(traj);
            let reward = if let Some(v) = verifier {
                if budget.can_verify() {
                    let vres = v.verify(problem, &cand.trajectory).await?;
                    budget.record_verification(&vres.verifier_compute)?;
                    let r = vres.score.unwrap_or(0.5);
                    cand.selection_score = Some(r);
                    cand.verification = Some(vres);
                    r
                } else {
                    0.5
                }
            } else {
                0.5
            };

            let cand_index = candidates.len();
            candidates.push(cand);
            nodes.push(MctsNode {
                parent: Some(current),
                children: Vec::new(),
                visits: 0,
                total_reward: 0.0,
                depth: new_depth,
                candidate_index: Some(cand_index),
            });
            nodes[current].children.push(new_node_id);

            // 4. Backpropagation
            let mut cursor = Some(new_node_id);
            while let Some(idx) = cursor {
                nodes[idx].visits += 1;
                nodes[idx].total_reward += reward;
                cursor = nodes[idx].parent;
            }
        }

        if candidates.is_empty() {
            return Err(KaholaError::BudgetExceeded(
                "mcts could not run any iteration within budget".into(),
            ));
        }

        // Select highest-value evaluated trajectory.
        let mut best_cand_idx = 0usize;
        let mut best_score = f64::NEG_INFINITY;
        for (idx, c) in candidates.iter().enumerate() {
            let s = c.selection_score.unwrap_or(0.0);
            if s > best_score {
                best_score = s;
                best_cand_idx = idx;
            }
        }
        candidates[best_cand_idx].selected = true;

        Ok(SearchOutput {
            problem_id: problem.id.clone(),
            strategy: self.name().to_string(),
            candidates,
            selected_index: best_cand_idx,
            compute: budget.snapshot().clone(),
            selection_reason: format!(
                "mcts (nodes={}, root_visits={}, max_depth={}, c={:.2}, best_score={best_score:.3})",
                nodes.len(),
                nodes[0].visits,
                self.max_depth,
                self.exploration_c
            ),
        })
    }
}
