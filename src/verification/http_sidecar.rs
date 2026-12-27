use crate::core::{
    ComputeUsage, Problem, Step, StepScore, Trajectory, Verdict, VerificationResult, Verifier,
};
use crate::error::{KaholaError, Result};
use crate::utils::is_loopback_url;
use async_trait::async_trait;
use reqwest::StatusCode;
use serde::{Deserialize, Serialize};
use std::time::{Duration, Instant};

pub const SIDECAR_PROTOCOL_VERSION: &str = "1";

/// Configuration for an external HTTP verifier sidecar (`POST /verify`), e.g.
/// a Python service hosting a discriminative PRM/ORM, SymPy solver, or Lean checker.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HttpSidecarConfig {
    pub id: String,
    pub base_url: String,
    #[serde(default = "default_verify_path")]
    pub path: String,
    #[serde(default)]
    pub api_key_env: Option<String>,
    #[serde(default = "default_timeout_secs")]
    pub timeout_secs: u64,
    #[serde(default = "default_max_retries")]
    pub max_retries: u32,
    #[serde(default)]
    pub options: serde_json::Value,
}

fn default_verify_path() -> String {
    "/verify".to_string()
}

fn default_timeout_secs() -> u64 {
    60
}

fn default_max_retries() -> u32 {
    1
}

/// Sanitized problem payload sent to external sidecars.
/// Intentionally omits `ground_truth`, `step_labels`, and `first_error_index`
/// so external verifiers cannot cheat.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SidecarProblem {
    pub id: String,
    pub prompt: String,
    #[serde(default)]
    pub domain: Option<String>,
    #[serde(default)]
    pub difficulty: Option<String>,
    #[serde(default)]
    pub metadata: serde_json::Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SidecarTrajectory {
    pub id: String,
    pub generator_id: String,
    #[serde(default)]
    pub reasoning_text: Option<String>,
    pub answer_text: String,
    #[serde(default)]
    pub extracted_answer: Option<String>,
    #[serde(default)]
    pub steps: Vec<Step>,
}

/// Request body sent to `POST /verify`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SidecarVerifyRequest {
    pub protocol_version: String,
    pub problem: SidecarProblem,
    pub trajectory: SidecarTrajectory,
    #[serde(default)]
    pub options: serde_json::Value,
}

/// Response body returned by `POST /verify`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SidecarVerifyResponse {
    pub verdict: Verdict,
    #[serde(default)]
    pub score: Option<f64>,
    #[serde(default)]
    pub confidence: Option<f64>,
    #[serde(default)]
    pub critique: Option<String>,
    #[serde(default)]
    pub error_type: Option<String>,
    #[serde(default)]
    pub step_scores: Vec<StepScore>,
    #[serde(default)]
    pub first_error_index: Option<usize>,
    #[serde(default)]
    pub explanation: Option<String>,
    #[serde(default)]
    pub verifier_compute: ComputeUsage,
    #[serde(default)]
    pub metadata: serde_json::Value,
}

/// Client for external HTTP verifier sidecars (PyTorch PRMs, ORMs, SymPy, Lean).
pub struct HttpSidecarVerifier {
    config: HttpSidecarConfig,
    client: reqwest::Client,
    api_key: Option<String>,
    endpoint: String,
}

impl HttpSidecarVerifier {
    pub fn new(config: HttpSidecarConfig) -> Result<Self> {
        let timeout = Duration::from_secs(config.timeout_secs.max(1));
        let mut builder = reqwest::Client::builder().timeout(timeout);
        if is_loopback_url(&config.base_url) {
            builder = builder.no_proxy();
        }
        let client = builder
            .build()
            .map_err(|e| KaholaError::Verification {
                verifier: config.id.clone(),
                message: format!("failed to build HTTP client: {e}"),
            })?;

        let api_key = config
            .api_key_env
            .as_deref()
            .and_then(|var| std::env::var(var).ok())
            .filter(|v| !v.trim().is_empty());

        let path = if config.path.starts_with('/') {
            config.path.clone()
        } else {
            format!("/{}", config.path)
        };
        let endpoint = format!("{}{path}", config.base_url.trim_end_matches('/'));
        Ok(Self {
            config,
            client,
            api_key,
            endpoint,
        })
    }

    async fn send_with_retries(
        &self,
        payload: &SidecarVerifyRequest,
    ) -> Result<SidecarVerifyResponse> {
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
                        return resp.json::<SidecarVerifyResponse>().await.map_err(|e| {
                            KaholaError::Verification {
                                verifier: self.config.id.clone(),
                                message: format!("failed to parse sidecar JSON: {e}"),
                            }
                        });
                    }
                    let body = resp.text().await.unwrap_or_default();
                    let retryable =
                        status == StatusCode::TOO_MANY_REQUESTS || status.is_server_error();
                    last_err = format!("HTTP {status}: {body}");
                    if !retryable || attempt + 1 >= max_attempts {
                        return Err(KaholaError::Verification {
                            verifier: self.config.id.clone(),
                            message: last_err,
                        });
                    }
                }
                Err(e) => {
                    last_err = format!("request failed: {e}");
                    if attempt + 1 >= max_attempts {
                        return Err(KaholaError::Verification {
                            verifier: self.config.id.clone(),
                            message: last_err,
                        });
                    }
                }
            }

            let backoff_ms = 200u64.saturating_mul(1u64 << attempt.min(5));
            tokio::time::sleep(Duration::from_millis(backoff_ms)).await;
        }

        Err(KaholaError::Verification {
            verifier: self.config.id.clone(),
            message: last_err,
        })
    }
}

#[async_trait]
impl Verifier for HttpSidecarVerifier {
    fn id(&self) -> &str {
        &self.config.id
    }

    async fn verify(
        &self,
        problem: &Problem,
        trajectory: &Trajectory,
    ) -> Result<VerificationResult> {
        let payload = SidecarVerifyRequest {
            protocol_version: SIDECAR_PROTOCOL_VERSION.to_string(),
            problem: SidecarProblem {
                id: problem.id.clone(),
                prompt: problem.prompt.clone(),
                domain: problem.domain.clone(),
                difficulty: problem.difficulty.clone(),
                metadata: problem.metadata.clone(),
            },
            trajectory: SidecarTrajectory {
                id: trajectory.id.clone(),
                generator_id: trajectory.generator_id.clone(),
                reasoning_text: trajectory.reasoning_text.clone(),
                answer_text: trajectory.answer_text.clone(),
                extracted_answer: trajectory.extracted_answer.clone(),
                steps: trajectory.steps.clone(),
            },
            options: self.config.options.clone(),
        };

        let started = Instant::now();
        let resp = self.send_with_retries(&payload).await?;
        let elapsed_ms = started.elapsed().as_millis() as u64;

        let mut compute = resp.verifier_compute;
        if compute.latency_ms == 0 {
            compute.latency_ms = elapsed_ms;
        }

        Ok(VerificationResult {
            verifier_id: self.config.id.clone(),
            problem_id: problem.id.clone(),
            trajectory_id: trajectory.id.clone(),
            verdict: resp.verdict,
            score: resp.score.map(|s| s.clamp(0.0, 1.0)),
            confidence: resp.confidence.map(|c| c.clamp(0.0, 1.0)),
            critique: resp.critique,
            error_type: resp.error_type,
            step_scores: resp.step_scores,
            first_error_index: resp.first_error_index,
            explanation: resp.explanation,
            verifier_compute: compute,
            metadata: resp.metadata,
        })
    }
}
