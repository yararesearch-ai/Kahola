use crate::core::{GenerationRequest, Generator, ReasoningEffort, TokenUsage, Trajectory};
use crate::error::{KaholaError, Result};
use crate::reasoning::step_parser::{extract_answer, parse_steps, split_thinking};
use crate::utils::reproducibility::canonical_cache_key;
use crate::utils::is_loopback_url;
use async_trait::async_trait;
use reqwest::StatusCode;
use serde::{Deserialize, Serialize};
use std::time::{Duration, Instant};
use uuid::Uuid;

/// Configuration for any OpenAI-compatible `/chat/completions` server:
/// `vLLM`, `SGLang`, `Ollama`, OpenAI, DeepSeek, Groq, Together, etc.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenAiCompatConfig {
    pub id: String,
    pub base_url: String,
    pub model: String,
    #[serde(default)]
    pub api_key_env: Option<String>,
    #[serde(default)]
    pub default_system_prompt: Option<String>,
    #[serde(default = "default_timeout_secs")]
    pub timeout_secs: u64,
    #[serde(default = "default_max_retries")]
    pub max_retries: u32,
    #[serde(default)]
    pub input_cost_per_million_usd: f64,
    #[serde(default)]
    pub output_cost_per_million_usd: f64,
}

fn default_timeout_secs() -> u64 {
    120
}

fn default_max_retries() -> u32 {
    2
}

#[derive(Serialize)]
struct CacheKeyInput<'a> {
    generator_id: &'a str,
    base_url: &'a str,
    model: &'a str,
    problem_id: &'a str,
    prompt: &'a str,
    system_prompt: Option<&'a str>,
    temperature_bits: u64,
    max_tokens: Option<u32>,
    reasoning_effort: Option<&'a ReasoningEffort>,
    seed: u64,
    candidate_index: usize,
}

#[derive(Serialize)]
struct ChatCompletionRequest<'a> {
    model: &'a str,
    messages: Vec<ChatMessage<'a>>,
    temperature: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    seed: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_effort: Option<&'static str>,
}

#[derive(Serialize)]
struct ChatMessage<'a> {
    role: &'static str,
    content: &'a str,
}

#[derive(Deserialize)]
struct ChatCompletionResponse {
    choices: Vec<ChatChoice>,
    #[serde(default)]
    usage: Option<ChatUsage>,
    #[serde(default)]
    model: Option<String>,
}

#[derive(Deserialize)]
struct ChatChoice {
    message: ChatResponseMessage,
    #[serde(default)]
    finish_reason: Option<String>,
}

#[derive(Deserialize)]
struct ChatResponseMessage {
    #[serde(default)]
    content: Option<String>,
    /// Supported by DeepSeek-R1, vLLM, SGLang, and reasoning-enabled gateways.
    #[serde(default)]
    reasoning_content: Option<String>,
}

#[derive(Deserialize)]
struct ChatUsage {
    #[serde(default)]
    prompt_tokens: u64,
    #[serde(default)]
    completion_tokens: u64,
    #[serde(default)]
    completion_tokens_details: Option<CompletionTokenDetails>,
}

#[derive(Deserialize)]
struct CompletionTokenDetails {
    #[serde(default)]
    reasoning_tokens: u64,
}

/// Async generator speaking the OpenAI-compatible `/chat/completions` protocol.
pub struct OpenAiCompatGenerator {
    config: OpenAiCompatConfig,
    client: reqwest::Client,
    api_key: Option<String>,
    endpoint: String,
}

impl OpenAiCompatGenerator {
    pub fn new(config: OpenAiCompatConfig) -> Result<Self> {
        let timeout = Duration::from_secs(config.timeout_secs.max(1));
        let mut builder = reqwest::Client::builder().timeout(timeout);
        if is_loopback_url(&config.base_url) {
            builder = builder.no_proxy();
        }
        let client = builder
            .build()
            .map_err(|e| KaholaError::Generation {
                provider: config.id.clone(),
                message: format!("failed to build HTTP client: {e}"),
            })?;

        let api_key = config
            .api_key_env
            .as_deref()
            .and_then(|var| std::env::var(var).ok())
            .filter(|v| !v.trim().is_empty());

        let endpoint = format!("{}/chat/completions", config.base_url.trim_end_matches('/'));
        Ok(Self {
            config,
            client,
            api_key,
            endpoint,
        })
    }

    pub fn model(&self) -> &str {
        &self.config.model
    }

    fn estimate_cost(&self, prompt_tokens: u64, completion_tokens: u64) -> f64 {
        (prompt_tokens as f64 / 1_000_000.0) * self.config.input_cost_per_million_usd
            + (completion_tokens as f64 / 1_000_000.0) * self.config.output_cost_per_million_usd
    }

    async fn send_with_retries(
        &self,
        payload: &ChatCompletionRequest<'_>,
    ) -> Result<ChatCompletionResponse> {
        let max_attempts = self.config.max_retries + 1;
        let mut last_err = String::new();

        for attempt in 0..max_attempts {
            let mut req = self.client.post(&self.endpoint).json(payload);
            if let Some(ref key) = self.api_key {
                req = req.bearer_auth(key);
            }

            match req.send().await {
                Ok(resp) => {
                    let status = resp.status();
                    if status.is_success() {
                        return resp.json::<ChatCompletionResponse>().await.map_err(|e| {
                            KaholaError::Generation {
                                provider: self.config.id.clone(),
                                message: format!("failed to parse completion JSON: {e}"),
                            }
                        });
                    }
                    let body = resp.text().await.unwrap_or_default();
                    let retryable =
                        status == StatusCode::TOO_MANY_REQUESTS || status.is_server_error();
                    last_err = format!("HTTP {status}: {body}");
                    if !retryable || attempt + 1 >= max_attempts {
                        return Err(KaholaError::Generation {
                            provider: self.config.id.clone(),
                            message: last_err,
                        });
                    }
                }
                Err(e) => {
                    last_err = format!("request failed: {e}");
                    if attempt + 1 >= max_attempts {
                        return Err(KaholaError::Generation {
                            provider: self.config.id.clone(),
                            message: last_err,
                        });
                    }
                }
            }

            let backoff_ms = 200u64.saturating_mul(1u64 << attempt.min(5));
            tokio::time::sleep(Duration::from_millis(backoff_ms)).await;
        }

        Err(KaholaError::Generation {
            provider: self.config.id.clone(),
            message: last_err,
        })
    }
}

#[async_trait]
impl Generator for OpenAiCompatGenerator {
    fn id(&self) -> &str {
        &self.config.id
    }

    async fn generate(&self, req: &GenerationRequest) -> Result<Trajectory> {
        let system_prompt = req
            .system_prompt
            .as_deref()
            .or(self.config.default_system_prompt.as_deref());

        let cache_key = canonical_cache_key(&CacheKeyInput {
            generator_id: &self.config.id,
            base_url: &self.config.base_url,
            model: &self.config.model,
            problem_id: &req.problem_id,
            prompt: &req.prompt,
            system_prompt,
            temperature_bits: req.temperature.to_bits(),
            max_tokens: req.max_tokens,
            reasoning_effort: req.reasoning_effort.as_ref(),
            seed: req.seed,
            candidate_index: req.candidate_index,
        })?;

        let mut messages = Vec::with_capacity(2);
        if let Some(sys) = system_prompt {
            messages.push(ChatMessage {
                role: "system",
                content: sys,
            });
        }
        messages.push(ChatMessage {
            role: "user",
            content: &req.prompt,
        });

        let effort_str = match req.reasoning_effort {
            Some(ReasoningEffort::Low) => Some("low"),
            Some(ReasoningEffort::Medium) => Some("medium"),
            Some(ReasoningEffort::High) => Some("high"),
            _ => None,
        };

        let payload = ChatCompletionRequest {
            model: &self.config.model,
            messages,
            temperature: req.temperature,
            max_tokens: req.max_tokens,
            seed: Some(req.seed.wrapping_add(req.candidate_index as u64)),
            reasoning_effort: effort_str,
        };

        let started = Instant::now();
        let response = self.send_with_retries(&payload).await?;
        let latency_ms = started.elapsed().as_millis() as u64;

        let choice = response
            .choices
            .into_iter()
            .next()
            .ok_or_else(|| KaholaError::Generation {
                provider: self.config.id.clone(),
                message: "server returned empty choices array".into(),
            })?;

        let raw_content = choice.message.content.unwrap_or_default();
        let (tag_reasoning, answer_text) = split_thinking(&raw_content);
        let reasoning_text = match (
            choice
                .message
                .reasoning_content
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty()),
            tag_reasoning,
        ) {
            (Some(api_r), Some(tag_r)) => Some(format!("{api_r}\n\n{tag_r}")),
            (Some(api_r), None) => Some(api_r),
            (None, Some(tag_r)) => Some(tag_r),
            (None, None) => None,
        };

        let steps = reasoning_text
            .as_deref()
            .map(parse_steps)
            .unwrap_or_default();
        let extracted_answer = extract_answer(&answer_text);

        let (prompt_tokens, thinking_tokens, output_tokens) = match response.usage {
            Some(u) => {
                let api_reasoning = u
                    .completion_tokens_details
                    .map(|d| d.reasoning_tokens)
                    .unwrap_or(0);
                if api_reasoning > 0 {
                    let vis = u.completion_tokens.saturating_sub(api_reasoning);
                    (u.prompt_tokens, api_reasoning, vis)
                } else if let Some(ref r) = reasoning_text {
                    let est_think = estimate_tokens(r).min(u.completion_tokens);
                    let vis = u.completion_tokens.saturating_sub(est_think);
                    (u.prompt_tokens, est_think, vis)
                } else {
                    (u.prompt_tokens, 0, u.completion_tokens)
                }
            }
            None => (
                estimate_tokens(&req.prompt),
                reasoning_text.as_deref().map(estimate_tokens).unwrap_or(0),
                estimate_tokens(&answer_text),
            ),
        };

        let estimated_cost_usd =
            self.estimate_cost(prompt_tokens, thinking_tokens + output_tokens);

        Ok(Trajectory {
            id: format!("traj_{}", Uuid::new_v4().simple()),
            problem_id: req.problem_id.clone(),
            generator_id: self.config.id.clone(),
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
                "model": response.model.unwrap_or_else(|| self.config.model.clone()),
                "finish_reason": choice.finish_reason,
            }),
        })
    }
}

fn estimate_tokens(text: &str) -> u64 {
    ((text.split_whitespace().count() as f64) * 1.3).ceil() as u64
}
