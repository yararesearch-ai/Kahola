use kahola::config::{ExperimentConfig, SelectionMode};
use kahola::core::{
    BudgetController, ComputeBudget, ExecutionRequest, Problem, Sandbox, SearchStrategy,
    TokenUsage, Trajectory, Verdict, Verifier,
};
use kahola::sandbox::SubprocessSandbox;
use kahola::search::{AdaptiveStrategy, CritiqueReviseStrategy};
use kahola::verification::{RuleFormatVerifier, StepArithmeticVerifier, ToolVerifier};
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

#[tokio::test]
async fn subprocess_sandbox_scrubs_env_and_enforces_timeout() {
    let sandbox = SubprocessSandbox::new("sbx-test")
        .with_allowed_programs(vec!["python3".to_string()]);

    // Verify allowlist blocks unapproved programs.
    let blocked = sandbox
        .execute(&ExecutionRequest {
            program: "sh".into(),
            args: vec!["-c".into(), "echo nope".into()],
            files: vec![],
            timeout_ms: 1000,
            max_output_bytes: 1024,
        })
        .await;
    assert!(blocked.is_err());

    // Verify path traversal is rejected.
    let traversal = sandbox
        .execute(&ExecutionRequest {
            program: "python3".into(),
            args: vec!["-c".into(), "print('hi')".into()],
            files: vec![("../escape.py".into(), "print(1)".into())],
            timeout_ms: 1000,
            max_output_bytes: 1024,
        })
        .await;
    assert!(traversal.is_err());

    // Verify host secret env var is NOT leaked into subprocess.
    std::env::set_var("KAHOLA_TEST_SECRET", "super-secret-value");
    let out = sandbox
        .execute(&ExecutionRequest {
            program: "python3".into(),
            args: vec![
                "-I".into(),
                "-c".into(),
                "import os; print(os.environ.get('KAHOLA_TEST_SECRET', 'ABSENT'))".into(),
            ],
            files: vec![],
            timeout_ms: 5000,
            max_output_bytes: 1024,
        })
        .await
        .unwrap();
    assert!(out.succeeded());
    assert_eq!(out.stdout.trim(), "ABSENT");

    // Verify timeout terminates hung processes.
    let timed = sandbox
        .execute(&ExecutionRequest {
            program: "python3".into(),
            args: vec!["-I".into(), "-c".into(), "import time; time.sleep(5)".into()],
            files: vec![],
            timeout_ms: 150,
            max_output_bytes: 1024,
        })
        .await
        .unwrap();
    assert!(timed.timed_out);
    assert!(!timed.succeeded());

    // Verify stdout byte cap truncation.
    let capped = sandbox
        .execute(&ExecutionRequest {
            program: "python3".into(),
            args: vec!["-I".into(), "-c".into(), "print('A' * 5000)".into()],
            files: vec![],
            timeout_ms: 5000,
            max_output_bytes: 128,
        })
        .await
        .unwrap();
    assert!(capped.truncated);
    assert!(capped.stdout.len() <= 128);
}

#[tokio::test]
async fn tool_verifier_runs_python_unit_tests_in_sandbox() {
    let sandbox = Arc::new(
        SubprocessSandbox::new("py-sbx").with_allowed_programs(vec!["python3".to_string()]),
    );
    let verifier = ToolVerifier::new("tool_py", "python3", 5000, sandbox);

    let problem = Problem {
        id: "code_1".into(),
        prompt: "Write add(a, b).".into(),
        ground_truth: None,
        solution: None,
        reasoning_steps: vec![],
        step_labels: vec![],
        first_error_index: None,
        domain: Some("code".into()),
        difficulty: Some("easy".into()),
        metadata: serde_json::json!({
            "test_code": "assert add(2, 3) == 5\nassert add(-1, 1) == 0"
        }),
    };

    let good_traj = Trajectory {
        id: "t_good".into(),
        problem_id: "code_1".into(),
        generator_id: "mock".into(),
        seed: 0,
        cache_key: "k1".into(),
        reasoning_text: None,
        steps: vec![],
        answer_text: "```python\ndef add(a, b):\n    return a + b\n```".into(),
        extracted_answer: None,
        verifier_step_scores: BTreeMap::new(),
        total_reward: None,
        internal_effort: None,
        compute_used: TokenUsage::default(),
        metadata: serde_json::Value::Null,
    };

    let bad_traj = Trajectory {
        id: "t_bad".into(),
        cache_key: "k2".into(),
        answer_text: "```python\ndef add(a, b):\n    return a - b\n```".into(),
        ..good_traj.clone()
    };

    let r_good = verifier.verify(&problem, &good_traj).await.unwrap();
    assert_eq!(r_good.verdict, Verdict::Correct);
    assert_eq!(r_good.verifier_compute.tool_calls, 1);

    let r_bad = verifier.verify(&problem, &bad_traj).await.unwrap();
    assert_eq!(r_bad.verdict, Verdict::Incorrect);
    assert_eq!(r_bad.error_type.as_deref(), Some("execution_error"));
    assert!(r_bad.critique.as_deref().unwrap_or("").contains("AssertionError"));
}

#[tokio::test]
async fn critique_revise_stops_early_when_fixed() {
    let problem = Problem {
        id: "rev_1".into(),
        prompt: "Compute 10 + 5.".into(),
        ground_truth: Some("15".into()),
        solution: None,
        reasoning_steps: vec![],
        step_labels: vec![],
        first_error_index: None,
        domain: Some("math".into()),
        difficulty: Some("easy".into()),
        metadata: serde_json::json!({
            "mock_candidates": [
                "<think>\n1. 10 + 5 = 18\n</think>\n\\boxed{18}",
                "<think>\n1. 10 + 5 = 15\n</think>\n\\boxed{15}",
                "<think>\n1. 10 + 5 = 99\n</think>\n\\boxed{99}"
            ]
        }),
    };

    let generator = kahola::generation::MockGenerator::new("mock", 0.5);
    let verifier = StepArithmeticVerifier::new("step_arithmetic");
    let strategy = CritiqueReviseStrategy::new(3, 0.85, true, 42);
    let mut budget = BudgetController::new(ComputeBudget {
        max_candidates: Some(3),
        max_sequential_rounds: Some(3),
        max_verifier_calls: Some(6),
        concurrency_limit: 2,
        ..Default::default()
    });

    let out = strategy
        .search(&problem, &generator, Some(&verifier), &mut budget)
        .await
        .unwrap();

    // Round 0 wrong (18), Round 1 fixed (15) -> early stop before Round 2!
    assert_eq!(out.candidates.len(), 2);
    assert_eq!(out.compute.sequential_rounds, 2);
    assert_eq!(
        out.selected().unwrap().trajectory.extracted_answer.as_deref(),
        Some("15")
    );
    assert!(out.selection_reason.contains("early stop"));
}

#[tokio::test]
async fn adaptive_stops_early_on_consensus_and_escalates_on_disagreement() {
    let generator = kahola::generation::MockGenerator::new("mock", 0.5);
    let fast_verifier = RuleFormatVerifier::new("rule_format");
    let strong_verifier = Arc::new(StepArithmeticVerifier::new("step_arithmetic"));

    let easy = Problem {
        id: "easy_1".into(),
        prompt: "Compute 2 + 2.".into(),
        ground_truth: Some("4".into()),
        solution: None,
        reasoning_steps: vec![],
        step_labels: vec![],
        first_error_index: None,
        domain: Some("math".into()),
        difficulty: Some("easy".into()),
        metadata: serde_json::json!({
            "mock_candidates": [
                "<think>\n1. 2 + 2 = 4\n</think>\n\\boxed{4}",
                "<think>\n1. 2 + 2 = 4\n</think>\n\\boxed{4}"
            ]
        }),
    };

    let hard = Problem {
        id: "hard_1".into(),
        prompt: "Compute 12 + 30.".into(),
        ground_truth: Some("42".into()),
        solution: None,
        reasoning_steps: vec![],
        step_labels: vec![],
        first_error_index: None,
        domain: Some("math".into()),
        difficulty: Some("hard".into()),
        metadata: serde_json::json!({
            "mock_candidates": [
                "<think>\n1. 12 + 30 = 45\n</think>\n\\boxed{45}",
                "<think>\n1. 12 + 30 = 41\n</think>\n\\boxed{41}",
                "<think>\n1. 12 + 30 = 42\n</think>\n\\boxed{42}",
                "<think>\n1. 12 + 30 = 49\n</think>\n\\boxed{49}"
            ]
        }),
    };

    let strategy = AdaptiveStrategy::new(
        2,
        2,
        4,
        0.80,
        0.75,
        SelectionMode::VerifierArgmax,
        42,
        Some(strong_verifier),
    );

    let mut easy_budget = BudgetController::new(ComputeBudget {
        max_candidates: Some(4),
        max_verifier_calls: Some(12),
        concurrency_limit: 2,
        ..Default::default()
    });
    let easy_out = strategy
        .search(&easy, &generator, Some(&fast_verifier), &mut easy_budget)
        .await
        .unwrap();
    assert_eq!(easy_out.candidates.len(), 2);
    assert!(easy_out.selection_reason.contains("early stop"));

    let mut hard_budget = BudgetController::new(ComputeBudget {
        max_candidates: Some(4),
        max_verifier_calls: Some(12),
        concurrency_limit: 2,
        ..Default::default()
    });
    let hard_out = strategy
        .search(&hard, &generator, Some(&fast_verifier), &mut hard_budget)
        .await
        .unwrap();
    assert_eq!(hard_out.candidates.len(), 4);
    assert!(hard_out.selection_reason.contains("escalated verifier"));
    assert_eq!(
        hard_out
            .selected()
            .unwrap()
            .trajectory
            .extracted_answer
            .as_deref(),
        Some("42")
    );
}

#[test]
fn phase3_configs_parse_and_validate() {
    let cr = ExperimentConfig::from_toml_file(Path::new("configs/critique_revise.toml")).unwrap();
    assert_eq!(cr.name, "critique_revise");
    let ad = ExperimentConfig::from_toml_file(Path::new("configs/adaptive_compute.toml")).unwrap();
    assert_eq!(ad.name, "adaptive_compute");
}
