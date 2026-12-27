use crate::core::{
    ComputeUsage, ExecutionRequest, Problem, Sandbox, Trajectory, Verdict, VerificationResult,
    Verifier,
};
use crate::error::Result;
use async_trait::async_trait;
use regex::Regex;
use std::sync::{Arc, OnceLock};

/// Sandbox-backed tool/code verifier (RLVR-style executable verification).
/// Extracts fenced Python code from `trajectory.answer_text`, appends optional
/// `problem.metadata.test_code` (never `ground_truth`), runs inside `Sandbox`,
/// and records exit status, stderr critique, and tool compute.
pub struct ToolVerifier {
    id: String,
    program: String,
    timeout_ms: u64,
    sandbox: Arc<dyn Sandbox>,
}

impl ToolVerifier {
    pub fn new(
        id: impl Into<String>,
        program: impl Into<String>,
        timeout_ms: u64,
        sandbox: Arc<dyn Sandbox>,
    ) -> Self {
        Self {
            id: id.into(),
            program: program.into(),
            timeout_ms,
            sandbox,
        }
    }
}

/// Extract the last fenced ```python ... ``` (or generic ``` ... ```) block.
pub fn extract_code_block(text: &str) -> Option<String> {
    static PY_RE: OnceLock<Regex> = OnceLock::new();
    static ANY_RE: OnceLock<Regex> = OnceLock::new();

    let py = PY_RE.get_or_init(|| {
        Regex::new(r"(?s)```python\s*\n(.*?)```").expect("static python fence regex valid")
    });
    if let Some(last) = py.captures_iter(text).last() {
        let code = last.get(1)?.as_str().trim();
        if !code.is_empty() {
            return Some(code.to_string());
        }
    }

    let any = ANY_RE
        .get_or_init(|| Regex::new(r"(?s)```\s*\n(.*?)```").expect("static code fence regex valid"));
    if let Some(last) = any.captures_iter(text).last() {
        let code = last.get(1)?.as_str().trim();
        if !code.is_empty() {
            return Some(code.to_string());
        }
    }

    None
}

#[async_trait]
impl Verifier for ToolVerifier {
    fn id(&self) -> &str {
        &self.id
    }

    async fn verify(
        &self,
        problem: &Problem,
        trajectory: &Trajectory,
    ) -> Result<VerificationResult> {
        let Some(code) = extract_code_block(&trajectory.answer_text) else {
            return Ok(VerificationResult {
                verifier_id: self.id.clone(),
                problem_id: problem.id.clone(),
                trajectory_id: trajectory.id.clone(),
                verdict: Verdict::Uncertain,
                score: Some(0.0),
                confidence: Some(0.75),
                critique: None,
                error_type: Some("no_code_block".into()),
                step_scores: Vec::new(),
                first_error_index: None,
                explanation: Some("No executable code block found in trajectory answer.".into()),
                verifier_compute: ComputeUsage::default(),
                metadata: serde_json::Value::Null,
            });
        };

        let mut script = code;
        if let Some(test_code) = problem
            .metadata
            .get("test_code")
            .and_then(|v| v.as_str())
            .filter(|s| !s.trim().is_empty())
        {
            script.push_str("\n\n");
            script.push_str(test_code);
            script.push('\n');
        }

        let exec = self
            .sandbox
            .execute(&ExecutionRequest {
                program: self.program.clone(),
                args: vec!["-I".to_string(), "solution.py".to_string()],
                files: vec![("solution.py".to_string(), script)],
                timeout_ms: self.timeout_ms,
                max_output_bytes: 32 * 1024,
            })
            .await?;

        let (verdict, score, confidence, error_type, explanation, critique) = if exec.succeeded() {
            (
                Verdict::Correct,
                1.0,
                0.98,
                None,
                "Sandbox execution succeeded (exit code 0).".to_string(),
                None,
            )
        } else if exec.timed_out {
            (
                Verdict::Incorrect,
                0.0,
                0.95,
                Some("timeout".into()),
                exec.stderr.clone(),
                Some(exec.stderr.clone()),
            )
        } else {
            let err_summary = if exec.stderr.trim().is_empty() {
                format!("Sandbox exited with code {:?}", exec.exit_code)
            } else {
                exec.stderr.trim().to_string()
            };
            (
                Verdict::Incorrect,
                0.0,
                0.95,
                Some("execution_error".into()),
                format!("Sandbox execution failed (exit code {:?}).", exec.exit_code),
                Some(err_summary),
            )
        };

        Ok(VerificationResult {
            verifier_id: self.id.clone(),
            problem_id: problem.id.clone(),
            trajectory_id: trajectory.id.clone(),
            verdict,
            score: Some(score),
            confidence: Some(confidence),
            critique,
            error_type,
            step_scores: Vec::new(),
            first_error_index: None,
            explanation: Some(explanation),
            verifier_compute: ComputeUsage {
                tool_calls: 1,
                latency_ms: exec.duration_ms,
                ..Default::default()
            },
            metadata: serde_json::json!({
                "exit_code": exec.exit_code,
                "timed_out": exec.timed_out,
                "stdout": exec.stdout,
                "truncated": exec.truncated,
            }),
        })
    }
}
