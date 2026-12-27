use crate::core::{GenerationRequest, Generator, TokenUsage, Trajectory};
use crate::error::Result;
use crate::reasoning::step_parser::{extract_answer, parse_steps, split_thinking};
use crate::utils::reproducibility::{canonical_cache_key, DeterministicRng};
use async_trait::async_trait;
use serde::Serialize;
use uuid::Uuid;

#[derive(Serialize)]
struct CacheKeyInput<'a> {
    generator_id: &'a str,
    problem_id: &'a str,
    prompt: &'a str,
    system_prompt: Option<&'a str>,
    temperature_bits: u64,
    seed: u64,
    candidate_index: usize,
}

/// Deterministic offline generator that emits realistic `<think>...</think>`
/// reasoning traces containing mix of valid derivations, arithmetic slips,
/// inconsistent final answers, and malformed outputs—so Best-of-N and Verifier
/// Arena workflows can be exercised end-to-end with zero network/GPU access.
///
/// Problems may optionally supply `metadata.mock_candidates` (array of strings)
/// to replay hand-crafted traces; otherwise synthetic arithmetic traces are
/// generated from numeric patterns in `prompt`.
pub struct MockGenerator {
    id: String,
    base_accuracy: f64,
}

impl MockGenerator {
    pub fn new(id: impl Into<String>, base_accuracy: f64) -> Self {
        Self {
            id: id.into(),
            base_accuracy: base_accuracy.clamp(0.0, 1.0),
        }
    }

    fn synthesize_raw(&self, req: &GenerationRequest) -> String {
        if let Some(arr) = req
            .metadata
            .get("mock_candidates")
            .and_then(|v| v.as_array())
        {
            if !arr.is_empty() {
                let idx = req.candidate_index % arr.len();
                if let Some(text) = arr[idx].as_str() {
                    return text.to_string();
                }
            }
        }

        let seed = req
            .seed
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add(req.candidate_index as u64)
            .wrapping_add(simple_str_hash(&req.problem_id));
        let mut rng = DeterministicRng::new(seed);
        let roll = rng.next_f64();

        if let Some((a, op, b, expected)) = parse_simple_arithmetic(&req.prompt) {
            if roll < self.base_accuracy {
                let half = if op == "+" { a + b } else { a * b };
                format!(
                    "<think>\n1. Read the expression: {a} {op} {b}\n2. Compute {a} {op} {b} = {half}\n3. Double-check result: {expected}\n</think>\nTherefore, the answer is \\boxed{{{expected}}}."
                )
            } else {
                let mode = rng.next_usize(3);
                match mode {
                    // Arithmetic slip inside step 2 (catchable by StepArithmeticVerifier)
                    0 => {
                        let wrong = expected + (rng.next_usize(3) as i64 + 1);
                        format!(
                            "<think>\n1. Read the expression: {a} {op} {b}\n2. Compute {a} {op} {b} = {wrong}\n3. Conclude {wrong}\n</think>\nThe answer is \\boxed{{{wrong}}}."
                        )
                    }
                    // Consistent wrong step but mismatched boxed answer (catchable by RuleConsistencyVerifier)
                    1 => {
                        let wrong = expected - 1;
                        format!(
                            "<think>\n1. Read the expression: {a} {op} {b}\n2. Compute {a} {op} {b} = {expected}\n</think>\nThe final result is \\boxed{{{wrong}}}."
                        )
                    }
                    // Unformatted answer (catchable by RuleFormatVerifier)
                    _ => {
                        let wrong = expected + 2;
                        format!(
                            "<think>\n1. Estimate {a} {op} {b}\n2. Guess roughly {wrong}\n</think>\nI think it is around {wrong}."
                        )
                    }
                }
            }
        } else {
            format!(
                "<think>\n1. Analyze problem: {}\n2. Produce candidate {}\n</think>\n\\boxed{{unknown}}",
                req.problem_id, req.candidate_index
            )
        }
    }
}

#[async_trait]
impl Generator for MockGenerator {
    fn id(&self) -> &str {
        &self.id
    }

    async fn generate(&self, req: &GenerationRequest) -> Result<Trajectory> {
        let cache_key = canonical_cache_key(&CacheKeyInput {
            generator_id: &self.id,
            problem_id: &req.problem_id,
            prompt: &req.prompt,
            system_prompt: req.system_prompt.as_deref(),
            temperature_bits: req.temperature.to_bits(),
            seed: req.seed,
            candidate_index: req.candidate_index,
        })?;

        let raw = self.synthesize_raw(req);
        let (reasoning_text, answer_text) = split_thinking(&raw);
        let steps = reasoning_text
            .as_deref()
            .map(parse_steps)
            .unwrap_or_default();
        let extracted_answer = extract_answer(&answer_text);

        let prompt_tokens = estimate_tokens(&req.prompt);
        let thinking_tokens = reasoning_text.as_deref().map(estimate_tokens).unwrap_or(0);
        let output_tokens = estimate_tokens(&answer_text);
        let latency_ms = 20 + (thinking_tokens + output_tokens) / 2;
        let estimated_cost_usd =
            ((prompt_tokens + thinking_tokens + output_tokens) as f64) * 0.000_002;

        Ok(Trajectory {
            id: format!("traj_{}", Uuid::new_v4().simple()),
            problem_id: req.problem_id.clone(),
            generator_id: self.id.clone(),
            seed: req.seed,
            cache_key,
            reasoning_text,
            steps,
            answer_text,
            extracted_answer,
            verifier_step_scores: Default::default(),
            total_reward: None,
            internal_effort: req.reasoning_effort.clone(),
            compute_used: TokenUsage {
                prompt_tokens,
                thinking_tokens,
                output_tokens,
                latency_ms,
                estimated_cost_usd,
            },
            metadata: serde_json::json!({
                "candidate_index": req.candidate_index,
                "mock": true,
            }),
        })
    }
}

fn estimate_tokens(text: &str) -> u64 {
    ((text.split_whitespace().count() as f64) * 1.3).ceil() as u64
}

fn simple_str_hash(s: &str) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for b in s.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn parse_simple_arithmetic(prompt: &str) -> Option<(i64, &'static str, i64, i64)> {
    static ARITH_RE: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
    let re = ARITH_RE.get_or_init(|| {
        regex::Regex::new(r"(-?\d+)\s*([+*])\s*(-?\d+)").expect("static arith regex is valid")
    });
    let caps = re.captures(prompt)?;
    let a = caps.get(1)?.as_str().parse::<i64>().ok()?;
    let op = caps.get(2)?.as_str();
    let b = caps.get(3)?.as_str().parse::<i64>().ok()?;
    match op {
        "+" => Some((a, "+", b, a + b)),
        "*" => Some((a, "*", b, a * b)),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::Problem;

    #[tokio::test]
    async fn mock_generator_is_deterministic_for_same_seed() {
        let gen = MockGenerator::new("mock", 0.5);
        let problem = Problem {
            id: "p1".into(),
            prompt: "Compute 12 + 30".into(),
            ground_truth: Some("42".into()),
            solution: None,
            reasoning_steps: vec![],
            step_labels: vec![],
            first_error_index: None,
            domain: Some("math".into()),
            difficulty: None,
            metadata: serde_json::Value::Null,
        };
        let req = GenerationRequest::from_problem(&problem, 7, 0);
        let t1 = gen.generate(&req).await.unwrap();
        let t2 = gen.generate(&req).await.unwrap();
        assert_eq!(t1.cache_key, t2.cache_key);
        assert_eq!(t1.reasoning_text, t2.reasoning_text);
        assert_eq!(t1.answer_text, t2.answer_text);
        assert!(t1.compute_used.thinking_tokens > 0);
    }
}
