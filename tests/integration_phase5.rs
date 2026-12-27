use kahola::config::ExperimentConfig;
use kahola::core::{ExecutionRequest, Sandbox};
use kahola::evaluation::{render_arena_html, ArenaReport, ExactMatchEvaluator};
use kahola::evaluation::run_verifier_arena;
use kahola::generation::MockGenerator;
use kahola::sandbox::{DockerSandbox, DockerSandboxConfig, SubprocessSandbox};
use kahola::verification::{RuleFormatVerifier, StepArithmeticVerifier};
use std::path::Path;
use std::sync::Arc;

#[test]
fn docker_sandbox_builds_hardened_run_args_and_rejects_unsafe_inputs() {
    let sbx = DockerSandbox::new(
        "dkr-test",
        DockerSandboxConfig {
            image: "python:3.12-slim".into(),
            memory_mb: 256,
            cpus: 1.0,
            pids_limit: 64,
            docker_binary: None,
        },
    )
    .with_allowed_programs(vec!["python3".into()]);

    let req = ExecutionRequest {
        program: "python3".into(),
        args: vec!["-I".into(), "solution.py".into()],
        files: vec![("solution.py".into(), "print(42)".into())],
        timeout_ms: 5000,
        max_output_bytes: 1024,
    };

    let args = sbx.build_docker_args(Path::new("/tmp/kahola-work"), &req).unwrap();
    assert!(args.contains(&"--rm".to_string()));
    assert!(args.contains(&"--network=none".to_string()));
    assert!(args.contains(&"--read-only".to_string()));
    assert!(args.contains(&"--cap-drop=ALL".to_string()));
    assert!(args.contains(&"--security-opt=no-new-privileges".to_string()));
    assert!(args.contains(&"--pids-limit".to_string()));
    assert!(args.contains(&"256m".to_string()));
    assert!(args.contains(&"/tmp/kahola-work:/work:ro".to_string()));

    // Allowlist rejection
    let bad_prog = ExecutionRequest {
        program: "bash".into(),
        ..req.clone()
    };
    assert!(sbx.build_docker_args(Path::new("/tmp/w"), &bad_prog).is_err());

    // Path traversal rejection
    let bad_file = ExecutionRequest {
        files: vec![("../etc/passwd".into(), "x".into())],
        ..req
    };
    assert!(sbx.build_docker_args(Path::new("/tmp/w"), &bad_file).is_err());
}

#[tokio::test]
async fn sympy_sidecar_script_validates_correct_and_incorrect_steps() {
    let script = std::fs::read_to_string("sidecars/sympy_sidecar.py").unwrap();
    let sbx = SubprocessSandbox::new("py-check").with_allowed_programs(vec!["python3".into()]);
    let driver = r#"
import json
from sympy_sidecar import verify_payload

good = verify_payload({
    "trajectory": {
        "extracted_answer": "42",
        "steps": [{"step_index": 0, "text": "14 + 28 = 42"}]
    }
})
bad = verify_payload({
    "trajectory": {
        "extracted_answer": "45",
        "steps": [
            {"step_index": 0, "text": "2 + 2 = 4"},
            {"step_index": 1, "text": "14 + 28 = 45"}
        ]
    }
})
print(json.dumps({"good": good, "bad": bad}))
"#;

    let out = sbx
        .execute(&ExecutionRequest {
            program: "python3".into(),
            args: vec!["-c".into(), driver.into()],
            files: vec![("sympy_sidecar.py".into(), script)],
            timeout_ms: 5000,
            max_output_bytes: 16 * 1024,
        })
        .await
        .unwrap();
    assert!(out.succeeded(), "stderr: {}", out.stderr);

    let parsed: serde_json::Value = serde_json::from_str(&out.stdout).unwrap();
    assert_eq!(parsed["good"]["verdict"], "correct");
    assert_eq!(parsed["bad"]["verdict"], "incorrect");
    assert_eq!(parsed["bad"]["first_error_index"], 1);
}

#[tokio::test]
async fn render_arena_html_produces_self_contained_report() {
    let problem = kahola::core::Problem {
        id: "m1".into(),
        prompt: "Compute 10 + 20.".into(),
        ground_truth: Some("30".into()),
        solution: None,
        reasoning_steps: vec![],
        step_labels: vec![],
        first_error_index: None,
        domain: None,
        difficulty: None,
        metadata: serde_json::Value::Null,
    };
    let gen = MockGenerator::new("mock", 0.5);
    let mut trajs = Vec::new();
    for i in 0..4 {
        trajs.push(
            kahola::core::Generator::generate(
                &gen,
                &kahola::core::GenerationRequest::from_problem(&problem, 42, i),
            )
            .await
            .unwrap(),
        );
    }
    let verifiers: Vec<Arc<dyn kahola::core::Verifier>> = vec![
        Arc::new(RuleFormatVerifier::new("rule_format")),
        Arc::new(StepArithmeticVerifier::new("step_arithmetic")),
    ];
    let report: ArenaReport =
        run_verifier_arena(&[problem], &trajs, &verifiers, &ExactMatchEvaluator::default())
            .await
            .unwrap();
    let html = render_arena_html("phase5_smoke", &report);
    assert!(html.contains("<!DOCTYPE html>"));
    assert!(html.contains("rule_format"));
    assert!(html.contains("step_arithmetic"));
    assert!(html.contains("<svg"));
    assert!(!html.contains("https://")); // strictly zero CDN dependencies
}

#[test]
fn tool_docker_example_config_parses() {
    let cfg = ExperimentConfig::from_toml_file(Path::new("configs/tool_docker_example.toml"))
        .unwrap();
    assert_eq!(cfg.name, "tool_docker_example");
}
