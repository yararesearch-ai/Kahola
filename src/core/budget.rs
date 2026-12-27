use crate::core::types::{ComputeUsage, TokenUsage};
use crate::error::{KaholaError, Result};
use serde::{Deserialize, Serialize};

/// Explicit test-time compute budget separating generator vs. verifier compute
/// and parallel vs. sequential limits.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ComputeBudget {
    #[serde(default)]
    pub max_total_tokens: Option<u64>,
    #[serde(default)]
    pub max_thinking_tokens: Option<u64>,
    #[serde(default)]
    pub max_output_tokens: Option<u64>,
    #[serde(default)]
    pub max_candidates: Option<usize>,
    #[serde(default)]
    pub max_sequential_rounds: Option<usize>,
    #[serde(default)]
    pub max_verifier_calls: Option<usize>,
    #[serde(default)]
    pub max_verifier_tokens: Option<u64>,
    #[serde(default)]
    pub max_wall_time_ms: Option<u64>,
    #[serde(default)]
    pub max_cost_usd: Option<f64>,
    #[serde(default = "default_concurrency")]
    pub concurrency_limit: usize,
}

fn default_concurrency() -> usize {
    4
}

impl Default for ComputeBudget {
    fn default() -> Self {
        Self {
            max_total_tokens: None,
            max_thinking_tokens: None,
            max_output_tokens: None,
            max_candidates: Some(16),
            max_sequential_rounds: Some(4),
            max_verifier_calls: Some(64),
            max_verifier_tokens: None,
            max_wall_time_ms: None,
            max_cost_usd: None,
            concurrency_limit: default_concurrency(),
        }
    }
}

/// Cumulative snapshot of compute consumed during a search or experiment run.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ComputeSnapshot {
    pub generations: usize,
    pub verifier_calls: usize,
    pub sequential_rounds: usize,
    pub generator_usage: TokenUsage,
    pub verifier_usage: ComputeUsage,
}

impl ComputeSnapshot {
    pub fn total_tokens(&self) -> u64 {
        self.generator_usage.total_tokens() + self.verifier_usage.total_tokens()
    }

    pub fn total_cost_usd(&self) -> f64 {
        self.generator_usage.estimated_cost_usd + self.verifier_usage.estimated_cost_usd
    }

    pub fn total_latency_ms(&self) -> u64 {
        self.generator_usage.latency_ms + self.verifier_usage.latency_ms
    }
}

/// Enforces `ComputeBudget` limits and records honest generator + verifier usage.
#[derive(Debug, Clone)]
pub struct BudgetController {
    budget: ComputeBudget,
    used: ComputeSnapshot,
}

impl BudgetController {
    pub fn new(budget: ComputeBudget) -> Self {
        Self {
            budget,
            used: ComputeSnapshot::default(),
        }
    }

    pub fn budget(&self) -> &ComputeBudget {
        &self.budget
    }

    pub fn snapshot(&self) -> &ComputeSnapshot {
        &self.used
    }

    pub fn can_generate(&self) -> bool {
        if let Some(max) = self.budget.max_candidates {
            if self.used.generations >= max {
                return false;
            }
        }
        if let Some(max) = self.budget.max_total_tokens {
            if self.used.total_tokens() >= max {
                return false;
            }
        }
        if let Some(max) = self.budget.max_thinking_tokens {
            if self.used.generator_usage.thinking_tokens >= max {
                return false;
            }
        }
        if let Some(max) = self.budget.max_output_tokens {
            if self.used.generator_usage.output_tokens >= max {
                return false;
            }
        }
        if let Some(max) = self.budget.max_cost_usd {
            if self.used.total_cost_usd() >= max {
                return false;
            }
        }
        true
    }

    pub fn can_verify(&self) -> bool {
        if let Some(max) = self.budget.max_verifier_calls {
            if self.used.verifier_calls >= max {
                return false;
            }
        }
        if let Some(max) = self.budget.max_verifier_tokens {
            if self.used.verifier_usage.total_tokens() >= max {
                return false;
            }
        }
        if let Some(max) = self.budget.max_total_tokens {
            if self.used.total_tokens() >= max {
                return false;
            }
        }
        if let Some(max) = self.budget.max_cost_usd {
            if self.used.total_cost_usd() >= max {
                return false;
            }
        }
        true
    }

    pub fn reserve_round(&mut self) -> Result<()> {
        if let Some(max) = self.budget.max_sequential_rounds {
            if self.used.sequential_rounds >= max {
                return Err(KaholaError::BudgetExceeded(format!(
                    "max_sequential_rounds ({max}) reached"
                )));
            }
        }
        self.used.sequential_rounds += 1;
        Ok(())
    }

    pub fn record_generation(&mut self, usage: &TokenUsage) -> Result<()> {
        self.used.generations += 1;
        self.used.generator_usage.add(usage);
        self.check_wall_limits()
    }

    pub fn record_verification(&mut self, usage: &ComputeUsage) -> Result<()> {
        self.used.verifier_calls += 1;
        self.used.verifier_usage.add(usage);
        self.check_wall_limits()
    }

    fn check_wall_limits(&self) -> Result<()> {
        if let Some(max) = self.budget.max_wall_time_ms {
            if self.used.total_latency_ms() > max {
                return Err(KaholaError::BudgetExceeded(format!(
                    "max_wall_time_ms ({max}) exceeded"
                )));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budget_tracks_generator_and_verifier_separately() {
        let budget = ComputeBudget {
            max_candidates: Some(2),
            max_verifier_calls: Some(2),
            max_total_tokens: Some(1000),
            ..Default::default()
        };
        let mut ctrl = BudgetController::new(budget);
        assert!(ctrl.can_generate());
        ctrl.record_generation(&TokenUsage {
            prompt_tokens: 50,
            thinking_tokens: 100,
            output_tokens: 50,
            latency_ms: 10,
            estimated_cost_usd: 0.001,
        })
        .unwrap();
        ctrl.record_verification(&ComputeUsage {
            thinking_tokens: 30,
            output_tokens: 20,
            tool_calls: 0,
            latency_ms: 5,
            estimated_cost_usd: 0.0005,
        })
        .unwrap();

        assert_eq!(ctrl.snapshot().total_tokens(), 250);
        assert_eq!(ctrl.snapshot().generations, 1);
        assert_eq!(ctrl.snapshot().verifier_calls, 1);
        assert!(ctrl.can_generate());
        assert!(ctrl.can_verify());
    }

    #[test]
    fn budget_blocks_after_max_candidates() {
        let mut ctrl = BudgetController::new(ComputeBudget {
            max_candidates: Some(1),
            ..Default::default()
        });
        ctrl.record_generation(&TokenUsage::default()).unwrap();
        assert!(!ctrl.can_generate());
    }
}
