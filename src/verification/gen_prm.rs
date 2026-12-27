use crate::core::{
    ComputeUsage, GenerationRequest, Generator, Problem, ReasoningEffort, Trajectory, Verdict,
    VerificationResult, Verifier,
};
use crate::error::Result;
use async_trait::async_trait;
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::sync::{Arc, OnceLock};

const DEFAULT_SYSTEM_PROMPT: &str = "\
You are a rigorous mathematical and logical verifier. \
Inspect the candidate solution step by step for errors before giving your verdict. \
Do NOT solve from scratch unless needed to check a step. \
End your response with exactly these fields on separate lines:\n\
VERDICT: correct | incorrect | uncertain\n\
SCORE: <float between 0.0 and 1.0>\n\
CONFIDENCE: <float between 0.0 and 1.0>\n\
FIRST_ERROR_STEP: <0-based integer or none>\n\
ERROR_TYPE: <short label or none>";

/// Configuration for `GenPrmVerifier` (covers both ThinkPRM/GenPRM step-by-step
/// generative verification and standard LLM-as-a-judge verification).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenPrmConfig {
    pub id: String,
    #[serde(default)]
    pub system_prompt: Option<String>,
    #[serde(default = "default_temperature")]
    pub temperature: f64,
    #[serde(default)]
    pub max_tokens: Option<u32>,
    #[serde(default)]
    pub reasoning_effort: Option<ReasoningEffort>,
    #[serde(default = "default_seed")]
    pub seed: u64,
}

fn default_temperature() -> f64 {
    0.0
}

fn default_seed() -> u64 {
    101
}

/// Generative PRM / LLM-as-a-judge verifier backed by any `Generator`.
/// Records the verifier's own thinking tokens, output tokens, latency, and cost
/// in `VerificationResult.verifier_compute`. Never inspects `problem.ground_truth`.
pub struct GenPrmVerifier {
    config: GenPrmConfig,
    generator: Arc<dyn Generator>,
}

impl GenPrmVerifier {
    pub fn new(config: GenPrmConfig, generator: Arc<dyn Generator>) -> Self {
        Self { config, generator }
    }

    fn build_prompt(&self, problem: &Problem, trajectory: &Trajectory) -> String {
        let mut out = String::new();
        out.push_str("### Problem\n");
        out.push_str(&problem.prompt);
        out.push_str("\n\n");

        if !trajectory.steps.is_empty() {
            out.push_str("### Candidate Reasoning Steps\n");
            for step in &trajectory.steps {
                out.push_str(&format!("[Step {}] {}\n", step.step_index, step.text));
            }
            out.push('\n');
        } else if let Some(ref reasoning) = trajectory.reasoning_text {
            out.push_str("### Candidate Reasoning\n");
            out.push_str(reasoning);
            out.push_str("\n\n");
        }

        out.push_str("### Candidate Final Response\n");
        out.push_str(&trajectory.answer_text);
        if let Some(ref extracted) = trajectory.extracted_answer {
            out.push_str(&format!("\nExtracted Answer: {extracted}"));
        }
        out.push_str("\n\nVerify every step and output the required verdict block.");
        out
    }
}

#[async_trait]
impl Verifier for GenPrmVerifier {
    fn id(&self) -> &str {
        &self.config.id
    }

    async fn verify(
        &self,
        problem: &Problem,
        trajectory: &Trajectory,
    ) -> Result<VerificationResult> {
        let req = GenerationRequest {
            problem_id: problem.id.clone(),
            prompt: self.build_prompt(problem, trajectory),
            system_prompt: Some(
                self.config
                    .system_prompt
                    .clone()
                    .unwrap_or_else(|| DEFAULT_SYSTEM_PROMPT.to_string()),
            ),
            temperature: self.config.temperature,
            max_tokens: self.config.max_tokens,
            seed: self.config.seed,
            reasoning_effort: self.config.reasoning_effort.clone(),
            candidate_index: 0,
            metadata: serde_json::json!({
                "role": "gen_prm_verifier",
                "target_trajectory_id": trajectory.id,
            }),
        };

        let gen_traj = self.generator.generate(&req).await?;
        let verifier_compute = ComputeUsage {
            thinking_tokens: gen_traj.compute_used.thinking_tokens,
            output_tokens: gen_traj.compute_used.output_tokens,
            tool_calls: 0,
            latency_ms: gen_traj.compute_used.latency_ms,
            estimated_cost_usd: gen_traj.compute_used.estimated_cost_usd,
        };

        let critique = match (gen_traj.reasoning_text, gen_traj.answer_text.trim()) {
            (Some(r), "") => Some(r),
            (Some(r), a) => Some(format!("{r}\n\n{a}")),
            (None, "") => None,
            (None, a) => Some(a.to_string()),
        };

        let parsed = parse_verdict_block(&gen_traj.answer_text);
        let (verdict, score, confidence, first_error_index, error_type, explanation) = match parsed {
            Some(p) => (
                p.verdict,
                p.score,
                p.confidence,
                p.first_error_index,
                p.error_type,
                Some("Parsed structured GenPRM verdict.".to_string()),
            ),
            None => (
                Verdict::Uncertain,
                Some(0.5),
                Some(0.0),
                None,
                Some("parse_failure".to_string()),
                Some("Failed to parse VERDICT block from generative verifier output.".to_string()),
            ),
        };

        Ok(VerificationResult {
            verifier_id: self.config.id.clone(),
            problem_id: problem.id.clone(),
            trajectory_id: trajectory.id.clone(),
            verdict,
            score,
            confidence,
            critique,
            error_type,
            step_scores: Vec::new(),
            first_error_index,
            explanation,
            verifier_compute,
            metadata: serde_json::json!({
                "judge_generator_id": self.generator.id(),
                "judge_trajectory_id": gen_traj.id,
            }),
        })
    }
}

pub struct ParsedVerdict {
    pub verdict: Verdict,
    pub score: Option<f64>,
    pub confidence: Option<f64>,
    pub first_error_index: Option<usize>,
    pub error_type: Option<String>,
}

/// Parse structured key-value verdict fields (`VERDICT:`, `SCORE:`, `CONFIDENCE:`,
/// `FIRST_ERROR_STEP:`, `ERROR_TYPE:`) or a JSON object containing those keys.
pub fn parse_verdict_block(text: &str) -> Option<ParsedVerdict> {
    if let Ok(val) = serde_json::from_str::<serde_json::Value>(text.trim()) {
        if let Some(v_str) = val.get("verdict").and_then(|v| v.as_str()) {
            let verdict = parse_verdict_str(v_str)?;
            return Some(ParsedVerdict {
                verdict,
                score: val
                    .get("score")
                    .and_then(|v| v.as_f64())
                    .map(|s| s.clamp(0.0, 1.0)),
                confidence: val
                    .get("confidence")
                    .and_then(|v| v.as_f64())
                    .map(|c| c.clamp(0.0, 1.0)),
                first_error_index: val
                    .get("first_error_step")
                    .or_else(|| val.get("first_error_index"))
                    .and_then(|v| v.as_u64())
                    .map(|u| u as usize),
                error_type: val
                    .get("error_type")
                    .and_then(|v| v.as_str())
                    .map(str::trim)
                    .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("none"))
                    .map(ToString::to_string),
            });
        }
    }

    static VERDICT_RE: OnceLock<Regex> = OnceLock::new();
    static SCORE_RE: OnceLock<Regex> = OnceLock::new();
    static CONF_RE: OnceLock<Regex> = OnceLock::new();
    static ERR_STEP_RE: OnceLock<Regex> = OnceLock::new();
    static ERR_TYPE_RE: OnceLock<Regex> = OnceLock::new();

    let v_re = VERDICT_RE.get_or_init(|| {
        Regex::new(r"(?im)^\s*VERDICT\s*:\s*([a-z_]+)").expect("static verdict regex valid")
    });
    let verdict_raw = v_re.captures_iter(text).last()?.get(1)?.as_str();
    let verdict = parse_verdict_str(verdict_raw)?;

    let s_re = SCORE_RE.get_or_init(|| {
        Regex::new(r"(?im)^\s*SCORE\s*:\s*([0-9]*\.?[0-9]+)").expect("static score regex valid")
    });
    let score = s_re
        .captures_iter(text)
        .last()
        .and_then(|c| c.get(1))
        .and_then(|m| m.as_str().parse::<f64>().ok())
        .map(|s| s.clamp(0.0, 1.0))
        .or(Some(match verdict {
            Verdict::Correct => 1.0,
            Verdict::Incorrect => 0.0,
            _ => 0.5,
        }));

    let c_re = CONF_RE.get_or_init(|| {
        Regex::new(r"(?im)^\s*CONFIDENCE\s*:\s*([0-9]*\.?[0-9]+)")
            .expect("static confidence regex valid")
    });
    let confidence = c_re
        .captures_iter(text)
        .last()
        .and_then(|c| c.get(1))
        .and_then(|m| m.as_str().parse::<f64>().ok())
        .map(|c| c.clamp(0.0, 1.0));

    let es_re = ERR_STEP_RE.get_or_init(|| {
        Regex::new(r"(?im)^\s*FIRST_ERROR_STEP\s*:\s*(\d+|none)")
            .expect("static err step regex valid")
    });
    let first_error_index = es_re
        .captures_iter(text)
        .last()
        .and_then(|c| c.get(1))
        .and_then(|m| m.as_str().parse::<usize>().ok());

    let et_re = ERR_TYPE_RE.get_or_init(|| {
        Regex::new(r"(?im)^\s*ERROR_TYPE\s*:\s*([^\n]+)").expect("static err type regex valid")
    });
    let error_type = et_re
        .captures_iter(text)
        .last()
        .and_then(|c| c.get(1))
        .map(|m| m.as_str().trim())
        .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("none"))
        .map(ToString::to_string);

    Some(ParsedVerdict {
        verdict,
        score,
        confidence,
        first_error_index,
        error_type,
    })
}

fn parse_verdict_str(raw: &str) -> Option<Verdict> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "correct" | "pass" | "true" | "valid" => Some(Verdict::Correct),
        "incorrect" | "fail" | "false" | "invalid" => Some(Verdict::Incorrect),
        "uncertain" | "unknown" => Some(Verdict::Uncertain),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_structured_verdict_block() {
        let out = "Checking step 1: ok.\nChecking step 2: wrong sum.\nVERDICT: incorrect\nSCORE: 0.12\nCONFIDENCE: 0.91\nFIRST_ERROR_STEP: 1\nERROR_TYPE: arithmetic_error";
        let parsed = parse_verdict_block(out).unwrap();
        assert_eq!(parsed.verdict, Verdict::Incorrect);
        assert_eq!(parsed.score, Some(0.12));
        assert_eq!(parsed.confidence, Some(0.91));
        assert_eq!(parsed.first_error_index, Some(1));
        assert_eq!(parsed.error_type.as_deref(), Some("arithmetic_error"));
    }

    #[test]
    fn parses_json_verdict_payload() {
        let out = r#"{"verdict":"correct","score":0.94,"confidence":0.88,"first_error_index":null,"error_type":"none"}"#;
        let parsed = parse_verdict_block(out).unwrap();
        assert_eq!(parsed.verdict, Verdict::Correct);
        assert_eq!(parsed.score, Some(0.94));
        assert_eq!(parsed.first_error_index, None);
        assert_eq!(parsed.error_type, None);
    }

    #[test]
    fn returns_none_on_unparseable_output() {
        assert!(parse_verdict_block("Looks maybe okay?").is_none());
    }
}
