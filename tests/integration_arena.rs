use kahola::config::{ExperimentConfig, SelectionMode, StrategyConfig, VerifierConfig};
use kahola::core::{BudgetController, ComputeBudget, SearchStrategy};
use kahola::data::{export_rlvr_jsonl, JsonlDataset};
use kahola::core::DatasetAdapter;
use kahola::experiments::run_experiment;
use kahola::generation::MockGenerator;
use kahola::search::BestOfNStrategy;
use kahola::utils::serialization::read_jsonl;
use kahola::verification::StepArithmeticVerifier;
use std::path::PathBuf;
use tempfile::TempDir;

#[tokio::test]
async fn end_to_end_experiment_and_cache_replay() {
    let tmp = TempDir::new().unwrap();
    let cache_path = tmp.path().join("cache.jsonl");
    let cfg = ExperimentConfig {
        name: "test_arena".into(),
        seed: 42,
        dataset_path: PathBuf::from("tests/fixtures/sample_problems.jsonl"),
        output_dir: tmp.path().to_path_buf(),
        cache_path: Some(cache_path.clone()),
        generator: Default::default(),
        strategy: StrategyConfig::BestOfN {
            n: 6,
            selection: SelectionMode::WeightedMajority,
        },
        verifiers: vec![
            VerifierConfig::RuleFormat {
                id: "rule_format".into(),
            },
            VerifierConfig::RuleConsistency {
                id: "rule_consistency".into(),
            },
            VerifierConfig::StepArithmetic {
                id: "step_arithmetic".into(),
            },
            VerifierConfig::Ensemble {
                id: "ensemble".into(),
                weights: vec![0.1, 0.3, 0.6],
            },
        ],
        budget: ComputeBudget {
            max_candidates: Some(6),
            max_verifier_calls: Some(24),
            concurrency_limit: 4,
            ..Default::default()
        },
    };

    // First run populates cache (all misses).
    let (run_dir, manifest1, report1) = run_experiment(&cfg).await.unwrap();
    assert_eq!(manifest1.cache_hits, 0);
    assert_eq!(manifest1.cache_misses, 12 * 6);
    assert_eq!(report1.num_problems, 12);
    assert_eq!(report1.num_trajectories, 72);
    assert_eq!(report1.rows.len(), 4);
    assert!(run_dir.join("manifest.json").exists());
    assert!(run_dir.join("config.toml").exists());
    assert!(run_dir.join("trajectories.jsonl").exists());
    assert!(run_dir.join("verifications.jsonl").exists());
    assert!(run_dir.join("evaluations.jsonl").exists());
    assert!(run_dir.join("summary.json").exists());

    // StepArithmeticVerifier must beat naive RuleFormatVerifier on precision/accuracy.
    let fmt_row = report1
        .rows
        .iter()
        .find(|r| r.verifier_id == "rule_format")
        .unwrap();
    let arith_row = report1
        .rows
        .iter()
        .find(|r| r.verifier_id == "step_arithmetic")
        .unwrap();
    assert!(arith_row.metrics.accuracy >= fmt_row.metrics.accuracy);
    assert!(arith_row.best_of_n_accuracy >= fmt_row.best_of_n_accuracy);

    // Second run hits the cache 100%.
    let (_run_dir2, manifest2, report2) = run_experiment(&cfg).await.unwrap();
    assert_eq!(manifest2.cache_hits, 12 * 6);
    assert_eq!(manifest2.cache_misses, 0);
    assert_eq!(report2.rows.len(), report1.rows.len());

    // RLVR export produces one record per trajectory.
    let problems = JsonlDataset::new(&cfg.dataset_path).load().unwrap();
    let trajs = read_jsonl(&run_dir.join("trajectories.jsonl")).unwrap();
    let evals = read_jsonl(&run_dir.join("evaluations.jsonl")).unwrap();
    let vers = read_jsonl(&run_dir.join("verifications.jsonl")).unwrap();
    let out_rlvr = tmp.path().join("rlvr.jsonl");
    let exported = export_rlvr_jsonl(&out_rlvr, &problems, &trajs, &evals, &vers).unwrap();
    assert_eq!(exported, 72);
}

#[tokio::test]
async fn best_of_n_respects_budget_and_verifier() {
    let problems = JsonlDataset::new("tests/fixtures/sample_problems.jsonl")
        .load()
        .unwrap();
    let generator = MockGenerator::new("mock", 0.5);
    let verifier = StepArithmeticVerifier::new("step_arithmetic");
    let strategy = BestOfNStrategy::new(8, 7, SelectionMode::VerifierArgmax);
    let mut budget = BudgetController::new(ComputeBudget {
        max_candidates: Some(4),
        max_verifier_calls: Some(4),
        concurrency_limit: 2,
        ..Default::default()
    });

    let out = strategy
        .search(&problems[0], &generator, Some(&verifier), &mut budget)
        .await
        .unwrap();
    assert_eq!(out.candidates.len(), 4);
    assert_eq!(out.compute.generations, 4);
    assert_eq!(out.compute.verifier_calls, 4);
    assert!(out.selected().is_some());
}
