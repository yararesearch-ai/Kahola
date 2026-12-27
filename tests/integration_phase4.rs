use kahola::config::{ExperimentConfig, SelectionMode};
use kahola::core::{BudgetController, ComputeBudget, Problem, SearchStrategy};
use kahola::generation::MockGenerator;
use kahola::search::{
    BeamSearchStrategy, DvtsStrategy, MctsStrategy, ParallelDistillRefineStrategy,
};
use kahola::verification::StepArithmeticVerifier;
use std::collections::BTreeSet;
use std::path::Path;

fn sample_problem() -> Problem {
    Problem {
        id: "p4_math".into(),
        prompt: "Compute 12 + 30.".into(),
        ground_truth: Some("42".into()),
        solution: None,
        reasoning_steps: vec![],
        step_labels: vec![],
        first_error_index: None,
        domain: Some("math".into()),
        difficulty: Some("medium".into()),
        metadata: serde_json::json!({
            "mock_candidates": [
                "<think>\n1. 12 + 30 = 45\n</think>\n\\boxed{45}",
                "<think>\n1. 12 + 30 = 41\n</think>\n\\boxed{41}",
                "<think>\n1. 12 + 30 = 42\n</think>\n\\boxed{42}",
                "<think>\n1. 12 + 30 = 49\n</think>\n\\boxed{49}"
            ]
        }),
    }
}

#[tokio::test]
async fn beam_search_expands_prunes_and_picks_best() {
    let gen = MockGenerator::new("mock", 0.5);
    let verifier = StepArithmeticVerifier::new("step_arithmetic");
    let strategy = BeamSearchStrategy::new(2, 2, 2, 42);
    let mut budget = BudgetController::new(ComputeBudget {
        max_candidates: Some(8),
        max_sequential_rounds: Some(4),
        max_verifier_calls: Some(16),
        concurrency_limit: 2,
        ..Default::default()
    });

    let out = strategy
        .search(&sample_problem(), &gen, Some(&verifier), &mut budget)
        .await
        .unwrap();
    assert_eq!(out.candidates.len(), 8); // 4 at depth 0 + 4 at depth 1
    assert_eq!(out.compute.sequential_rounds, 2);
    assert_eq!(
        out.selected().unwrap().trajectory.extracted_answer.as_deref(),
        Some("42")
    );
}

#[tokio::test]
async fn dvts_tracks_distinct_subtrees_and_selects_winner() {
    let gen = MockGenerator::new("mock", 0.5);
    let verifier = StepArithmeticVerifier::new("step_arithmetic");
    let strategy = DvtsStrategy::new(3, 2, 2, SelectionMode::WeightedMajority, 7);
    let mut budget = BudgetController::new(ComputeBudget {
        max_candidates: Some(12),
        max_verifier_calls: Some(24),
        concurrency_limit: 2,
        ..Default::default()
    });

    let out = strategy
        .search(&sample_problem(), &gen, Some(&verifier), &mut budget)
        .await
        .unwrap();
    assert_eq!(out.candidates.len(), 12);
    let tree_ids: BTreeSet<u64> = out
        .candidates
        .iter()
        .filter_map(|c| c.trajectory.metadata.get("tree_id").and_then(|v| v.as_u64()))
        .collect();
    assert_eq!(tree_ids.len(), 3);
    assert_eq!(
        out.selected().unwrap().trajectory.extracted_answer.as_deref(),
        Some("42")
    );
}

#[tokio::test]
async fn mcts_records_tree_links_and_respects_budget() {
    let gen = MockGenerator::new("mock", 0.5);
    let verifier = StepArithmeticVerifier::new("step_arithmetic");
    let strategy = MctsStrategy::new(10, 3, 1.414, 42);
    let mut budget = BudgetController::new(ComputeBudget {
        max_candidates: Some(6),
        max_verifier_calls: Some(6),
        concurrency_limit: 2,
        ..Default::default()
    });

    let out = strategy
        .search(&sample_problem(), &gen, Some(&verifier), &mut budget)
        .await
        .unwrap();
    assert_eq!(out.candidates.len(), 6);
    assert_eq!(out.compute.generations, 6);
    assert_eq!(out.compute.verifier_calls, 6);
    assert!(out
        .candidates
        .iter()
        .all(|c| c.trajectory.metadata.get("parent_node_id").is_some()));
    assert!(out.selection_reason.contains("root_visits=6"));
    assert_eq!(
        out.selected().unwrap().trajectory.extracted_answer.as_deref(),
        Some("42")
    );
}

#[tokio::test]
async fn pdr_runs_parallel_pool_and_synthesis_pass() {
    let gen = MockGenerator::new("mock", 0.5);
    let verifier = StepArithmeticVerifier::new("step_arithmetic");
    let strategy = ParallelDistillRefineStrategy::new(4, false, 42);
    let mut budget = BudgetController::new(ComputeBudget {
        max_candidates: Some(5),
        max_verifier_calls: Some(10),
        concurrency_limit: 4,
        ..Default::default()
    });

    let out = strategy
        .search(&sample_problem(), &gen, Some(&verifier), &mut budget)
        .await
        .unwrap();
    assert_eq!(out.candidates.len(), 5);
    assert_eq!(out.compute.generations, 5);
    assert_eq!(out.compute.verifier_calls, 5);
    assert_eq!(
        out.candidates[4]
            .trajectory
            .metadata
            .get("role")
            .and_then(|v| v.as_str()),
        Some("pdr_synthesis")
    );
    assert_eq!(
        out.selected().unwrap().trajectory.extracted_answer.as_deref(),
        Some("42")
    );
}

#[test]
fn phase4_configs_parse_and_validate() {
    for path in [
        "configs/beam_search.toml",
        "configs/dvts.toml",
        "configs/mcts.toml",
        "configs/parallel_distill_refine.toml",
    ] {
        let cfg = ExperimentConfig::from_toml_file(Path::new(path)).unwrap();
        assert!(!cfg.name.is_empty());
    }
}
