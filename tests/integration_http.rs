use kahola::core::{GenerationRequest, Generator, Problem, ReasoningEffort, Verdict, Verifier};
use kahola::evaluation::{run_verifier_arena, ExactMatchEvaluator};
use kahola::generation::{OpenAiCompatConfig, OpenAiCompatGenerator};
use kahola::verification::{
    GenPrmConfig, GenPrmVerifier, HttpSidecarConfig, HttpSidecarVerifier, RuleFormatVerifier,
    StepArithmeticVerifier,
};
use std::sync::{Arc, Mutex};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

/// Spawn a minimal one-process HTTP mock server on `127.0.0.1:0` so Phase 2
/// HTTP tests run 100% offline with zero extra dev-dependencies.
async fn spawn_mock_server<F>(handler: F) -> (String, tokio::task::JoinHandle<()>)
where
    F: Fn(String, String) -> (u16, String) + Send + Sync + 'static,
{
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let handler = Arc::new(handler);

    let task = tokio::spawn(async move {
        loop {
            let Ok((mut socket, _)) = listener.accept().await else {
                break;
            };
            let handler = Arc::clone(&handler);
            tokio::spawn(async move {
                let mut buf = vec![0u8; 65_536];
                let mut read = 0usize;
                loop {
                    let n = match socket.read(&mut buf[read..]).await {
                        Ok(0) | Err(_) => break,
                        Ok(n) => n,
                    };
                    read += n;
                    let text = String::from_utf8_lossy(&buf[..read]);
                    if let Some(pos) = text.find("\r\n\r\n") {
                        let header = &text[..pos];
                        let content_len = header
                            .lines()
                            .find_map(|l| {
                                let (k, v) = l.split_once(':')?;
                                if k.eq_ignore_ascii_case("content-length") {
                                    v.trim().parse::<usize>().ok()
                                } else {
                                    None
                                }
                            })
                            .unwrap_or(0);
                        let body_start = pos + 4;
                        if read >= body_start + content_len {
                            let path = header
                                .lines()
                                .next()
                                .and_then(|l| l.split_whitespace().nth(1))
                                .unwrap_or("/")
                                .to_string();
                            let body = String::from_utf8_lossy(&buf[body_start..body_start + content_len]).to_string();
                            let (status, resp_body) = handler(path, body);
                            let status_text = match status {
                                200 => "OK",
                                500 => "Internal Server Error",
                                _ => "Response",
                            };
                            let response = format!(
                                "HTTP/1.1 {status} {status_text}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp_body}",
                                resp_body.len()
                            );
                            let _ = socket.write_all(response.as_bytes()).await;
                            break;
                        }
                    }
                }
            });
        }
    });

    (format!("http://{addr}"), task)
}

#[tokio::test]
async fn openai_compat_parses_reasoning_content_and_tokens() {
    let (base_url, server) = spawn_mock_server(|path, body| {
        assert_eq!(path, "/v1/chat/completions");
        let req: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(req["model"], "mock-r1");
        assert_eq!(req["reasoning_effort"], "high");

        let resp = serde_json::json!({
            "id": "chatcmpl-1",
            "model": "mock-r1",
            "choices": [{
                "finish_reason": "stop",
                "message": {
                    "role": "assistant",
                    "reasoning_content": "1. Compute 14 + 28 = 42\n2. Verify sum.",
                    "content": "The answer is \\boxed{42}."
                }
            }],
            "usage": {
                "prompt_tokens": 25,
                "completion_tokens": 110,
                "completion_tokens_details": {
                    "reasoning_tokens": 90
                }
            }
        });
        (200, resp.to_string())
    })
    .await;

    let gen = OpenAiCompatGenerator::new(OpenAiCompatConfig {
        id: "openai-mock".into(),
        base_url: format!("{base_url}/v1"),
        model: "mock-r1".into(),
        api_key_env: None,
        default_system_prompt: None,
        timeout_secs: 5,
        max_retries: 0,
        input_cost_per_million_usd: 1.0,
        output_cost_per_million_usd: 2.0,
    })
    .unwrap();

    let mut req = GenerationRequest::from_problem(
        &Problem {
            id: "p1".into(),
            prompt: "Compute 14 + 28.".into(),
            ground_truth: Some("42".into()),
            solution: None,
            reasoning_steps: vec![],
            step_labels: vec![],
            first_error_index: None,
            domain: Some("math".into()),
            difficulty: None,
            metadata: serde_json::Value::Null,
        },
        42,
        0,
    );
    req.reasoning_effort = Some(ReasoningEffort::High);

    let traj = gen.generate(&req).await.unwrap();
    assert_eq!(traj.extracted_answer.as_deref(), Some("42"));
    assert_eq!(traj.compute_used.prompt_tokens, 25);
    assert_eq!(traj.compute_used.thinking_tokens, 90);
    assert_eq!(traj.compute_used.output_tokens, 20);
    assert_eq!(traj.steps.len(), 2);
    assert!(traj.compute_used.estimated_cost_usd > 0.0);

    server.abort();
}

#[tokio::test]
async fn gen_prm_and_sidecar_run_together_in_verifier_arena() {
    let seen_sidecar_body = Arc::new(Mutex::new(String::new()));
    let captured = Arc::clone(&seen_sidecar_body);

    let (base_url, server) = spawn_mock_server(move |path, body| match path.as_str() {
        "/v1/chat/completions" => {
            let is_wrong = body.contains("45");
            let content = if is_wrong {
                "VERDICT: incorrect\nSCORE: 0.10\nCONFIDENCE: 0.92\nFIRST_ERROR_STEP: 1\nERROR_TYPE: arithmetic_error"
            } else {
                "VERDICT: correct\nSCORE: 0.95\nCONFIDENCE: 0.90\nFIRST_ERROR_STEP: none\nERROR_TYPE: none"
            };
            let resp = serde_json::json!({
                "model": "judge-mock",
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "reasoning_content": "Checked arithmetic step by step.",
                        "content": content
                    }
                }],
                "usage": {
                    "prompt_tokens": 30,
                    "completion_tokens": 70,
                    "completion_tokens_details": { "reasoning_tokens": 50 }
                }
            });
            (200, resp.to_string())
        }
        "/verify" => {
            *captured.lock().unwrap() = body.clone();
            let req: serde_json::Value = serde_json::from_str(&body).unwrap();
            let ans = req["trajectory"]["extracted_answer"]
                .as_str()
                .unwrap_or("");
            let is_wrong = ans == "45";
            let resp = serde_json::json!({
                "verdict": if is_wrong { "incorrect" } else { "correct" },
                "score": if is_wrong { 0.08 } else { 0.97 },
                "confidence": 0.95,
                "step_scores": [{
                    "step_index": 0,
                    "score": if is_wrong { 0.08 } else { 0.97 },
                    "verdict": if is_wrong { "incorrect" } else { "correct" }
                }],
                "first_error_index": if is_wrong { serde_json::json!(1) } else { serde_json::Value::Null },
                "verifier_compute": {
                    "thinking_tokens": 0,
                    "output_tokens": 0,
                    "tool_calls": 1,
                    "latency_ms": 4,
                    "estimated_cost_usd": 0.0001
                }
            });
            (200, resp.to_string())
        }
        _ => (404, r#"{"error":"not found"}"#.to_string()),
    })
    .await;

    let problem = Problem {
        id: "math_1".into(),
        prompt: "Compute 14 + 28.".into(),
        ground_truth: Some("42".into()),
        solution: None,
        reasoning_steps: vec![],
        step_labels: vec![true, false],
        first_error_index: Some(1),
        domain: Some("math".into()),
        difficulty: Some("easy".into()),
        metadata: serde_json::Value::Null,
    };

    // Build two cached trajectories (1 correct, 1 wrong)
    let gen = OpenAiCompatGenerator::new(OpenAiCompatConfig {
        id: "judge-gen".into(),
        base_url: format!("{base_url}/v1"),
        model: "judge-mock".into(),
        api_key_env: None,
        default_system_prompt: None,
        timeout_secs: 5,
        max_retries: 0,
        input_cost_per_million_usd: 0.0,
        output_cost_per_million_usd: 0.0,
    })
    .unwrap();

    let gen_prm = Arc::new(GenPrmVerifier::new(
        GenPrmConfig {
            id: "gen_prm".into(),
            system_prompt: None,
            temperature: 0.0,
            max_tokens: Some(512),
            reasoning_effort: Some(ReasoningEffort::Medium),
            seed: 101,
        },
        Arc::new(gen),
    ));

    let sidecar = Arc::new(
        HttpSidecarVerifier::new(HttpSidecarConfig {
            id: "http_sidecar".into(),
            base_url: base_url.clone(),
            path: "/verify".into(),
            api_key_env: None,
            timeout_secs: 5,
            max_retries: 0,
            options: serde_json::Value::Null,
        })
        .unwrap(),
    );

    let mock_good = kahola::core::Trajectory {
        id: "t_good".into(),
        problem_id: "math_1".into(),
        generator_id: "mock".into(),
        seed: 1,
        cache_key: "k1".into(),
        reasoning_text: Some("14 + 28 = 42".into()),
        steps: vec![kahola::core::Step::new(0, "14 + 28 = 42")],
        answer_text: "\\boxed{42}".into(),
        extracted_answer: Some("42".into()),
        verifier_step_scores: Default::default(),
        total_reward: None,
        internal_effort: None,
        compute_used: Default::default(),
        metadata: serde_json::Value::Null,
    };
    let mock_bad = kahola::core::Trajectory {
        id: "t_bad".into(),
        problem_id: "math_1".into(),
        generator_id: "mock".into(),
        seed: 2,
        cache_key: "k2".into(),
        reasoning_text: Some("Step 0: start\nStep 1: 14 + 28 = 45".into()),
        steps: vec![
            kahola::core::Step::new(0, "start"),
            kahola::core::Step::new(1, "14 + 28 = 45"),
        ],
        answer_text: "\\boxed{45}".into(),
        extracted_answer: Some("45".into()),
        verifier_step_scores: Default::default(),
        total_reward: None,
        internal_effort: None,
        compute_used: Default::default(),
        metadata: serde_json::Value::Null,
    };

    let verifiers: Vec<Arc<dyn Verifier>> = vec![
        Arc::new(RuleFormatVerifier::new("rule_format")),
        Arc::new(StepArithmeticVerifier::new("step_arithmetic")),
        gen_prm,
        sidecar,
    ];

    let report = run_verifier_arena(
        &[problem],
        &[mock_good, mock_bad],
        &verifiers,
        &ExactMatchEvaluator::default(),
    )
    .await
    .unwrap();

    // Anti-leak invariant: sidecar payload must never include ground_truth or step_labels.
    let body = seen_sidecar_body.lock().unwrap().clone();
    assert!(!body.contains("ground_truth"));
    assert!(!body.contains("step_labels"));

    let gen_prm_row = report
        .rows
        .iter()
        .find(|r| r.verifier_id == "gen_prm")
        .unwrap();
    assert_eq!(gen_prm_row.metrics.accuracy, 1.0);
    assert_eq!(gen_prm_row.metrics.verifier_tokens, 140); // 2 * (50 thinking + 20 output)

    let sidecar_row = report
        .rows
        .iter()
        .find(|r| r.verifier_id == "http_sidecar")
        .unwrap();
    assert_eq!(sidecar_row.metrics.accuracy, 1.0);
    assert_eq!(sidecar_row.metrics.verifier_tool_calls, 2);

    let bad_gen_prm = report
        .verifications
        .iter()
        .find(|v| v.verifier_id == "gen_prm" && v.trajectory_id == "t_bad")
        .unwrap();
    assert_eq!(bad_gen_prm.verdict, Verdict::Incorrect);
    assert_eq!(bad_gen_prm.first_error_index, Some(1));
    assert!(bad_gen_prm.critique.is_some());

    server.abort();
}

#[tokio::test]
async fn sidecar_surfaces_http_500_as_error() {
    let (base_url, server) =
        spawn_mock_server(|_path, _body| (500, r#"{"error":"boom"}"#.to_string())).await;

    let sidecar = HttpSidecarVerifier::new(HttpSidecarConfig {
        id: "broken".into(),
        base_url,
        path: "/verify".into(),
        api_key_env: None,
        timeout_secs: 5,
        max_retries: 0,
        options: serde_json::Value::Null,
    })
    .unwrap();

    let p = Problem {
        id: "p".into(),
        prompt: "?".into(),
        ground_truth: None,
        solution: None,
        reasoning_steps: vec![],
        step_labels: vec![],
        first_error_index: None,
        domain: None,
        difficulty: None,
        metadata: serde_json::Value::Null,
    };
    let t = kahola::core::Trajectory {
        id: "t".into(),
        problem_id: "p".into(),
        generator_id: "g".into(),
        seed: 0,
        cache_key: "k".into(),
        reasoning_text: None,
        steps: vec![],
        answer_text: "x".into(),
        extracted_answer: None,
        verifier_step_scores: Default::default(),
        total_reward: None,
        internal_effort: None,
        compute_used: Default::default(),
        metadata: serde_json::Value::Null,
    };
    assert!(sidecar.verify(&p, &t).await.is_err());
    server.abort();
}

#[test]
fn openai_compat_example_config_parses_and_validates() {
    let cfg = kahola::config::ExperimentConfig::from_toml_file(std::path::Path::new(
        "configs/openai_compat_example.toml",
    ))
    .unwrap();
    assert_eq!(cfg.name, "live_arena_example");
    assert_eq!(cfg.verifiers.len(), 4);
}
