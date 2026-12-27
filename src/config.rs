use crate::core::budget::ComputeBudget;
use crate::core::ReasoningEffort;
use crate::error::{KaholaError, Result};
use crate::generation::OpenAiCompatConfig;
use crate::sandbox::DockerSandboxConfig;
use crate::verification::HttpSidecarConfig;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};

/// Top-level TOML configuration for a KAHOLA experiment run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExperimentConfig {
    pub name: String,
    #[serde(default = "default_seed")]
    pub seed: u64,
    pub dataset_path: PathBuf,
    #[serde(default = "default_output_dir")]
    pub output_dir: PathBuf,
    #[serde(default)]
    pub cache_path: Option<PathBuf>,
    #[serde(default)]
    pub generator: GeneratorConfig,
    #[serde(default)]
    pub strategy: StrategyConfig,
    #[serde(default)]
    pub verifiers: Vec<VerifierConfig>,
    #[serde(default)]
    pub budget: ComputeBudget,
}

fn default_seed() -> u64 {
    42
}

fn default_output_dir() -> PathBuf {
    PathBuf::from("runs")
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum GeneratorConfig {
    Mock {
        #[serde(default = "default_mock_id")]
        id: String,
        #[serde(default = "default_mock_accuracy")]
        base_accuracy: f64,
    },
    #[serde(rename = "openai_compat")]
    OpenAiCompat(OpenAiCompatConfig),
}

fn default_mock_id() -> String {
    "mock-reasoner-v1".to_string()
}

fn default_mock_accuracy() -> f64 {
    0.55
}

impl Default for GeneratorConfig {
    fn default() -> Self {
        Self::Mock {
            id: default_mock_id(),
            base_accuracy: default_mock_accuracy(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum StrategyConfig {
    Direct,
    BestOfN {
        n: usize,
        #[serde(default = "default_selection")]
        selection: SelectionMode,
    },
    CritiqueRevise {
        #[serde(default = "default_max_rounds")]
        max_rounds: usize,
        #[serde(default = "default_stop_threshold")]
        stop_threshold: f64,
        #[serde(default = "default_true")]
        select_best: bool,
    },
    Adaptive {
        #[serde(default = "default_initial_n")]
        initial_n: usize,
        #[serde(default = "default_step_n")]
        step_n: usize,
        #[serde(default = "default_max_n")]
        max_n: usize,
        #[serde(default = "default_confidence_threshold")]
        confidence_threshold: f64,
        #[serde(default = "default_consensus_threshold")]
        consensus_threshold: f64,
        #[serde(default = "default_selection")]
        selection: SelectionMode,
        #[serde(default)]
        escalation_verifier: Option<Box<VerifierConfig>>,
    },
    BeamSearch {
        #[serde(default = "default_beam_width")]
        beam_width: usize,
        #[serde(default = "default_branch_factor")]
        branch_factor: usize,
        #[serde(default = "default_max_depth")]
        max_depth: usize,
    },
    Dvts {
        #[serde(default = "default_num_trees")]
        num_trees: usize,
        #[serde(default = "default_branch_factor")]
        branch_factor: usize,
        #[serde(default = "default_max_depth")]
        max_depth: usize,
        #[serde(default = "default_selection")]
        selection: SelectionMode,
    },
    Mcts {
        #[serde(default = "default_mcts_iterations")]
        iterations: usize,
        #[serde(default = "default_max_depth")]
        max_depth: usize,
        #[serde(default = "default_exploration_c")]
        exploration_c: f64,
    },
    ParallelDistillRefine {
        #[serde(default = "default_pdr_candidates")]
        num_candidates: usize,
        #[serde(default)]
        prefer_refined: bool,
    },
}

fn default_beam_width() -> usize {
    2
}
fn default_branch_factor() -> usize {
    2
}
fn default_max_depth() -> usize {
    2
}
fn default_num_trees() -> usize {
    4
}
fn default_mcts_iterations() -> usize {
    8
}
fn default_exploration_c() -> f64 {
    1.414
}
fn default_pdr_candidates() -> usize {
    4
}

fn default_max_rounds() -> usize {
    3
}
fn default_stop_threshold() -> f64 {
    0.85
}
fn default_true() -> bool {
    true
}
fn default_initial_n() -> usize {
    2
}
fn default_step_n() -> usize {
    2
}
fn default_max_n() -> usize {
    8
}
fn default_confidence_threshold() -> f64 {
    0.85
}
fn default_consensus_threshold() -> f64 {
    0.75
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SelectionMode {
    VerifierArgmax,
    MajorityVote,
    WeightedMajority,
    First,
}

fn default_selection() -> SelectionMode {
    SelectionMode::WeightedMajority
}

impl Default for StrategyConfig {
    fn default() -> Self {
        Self::BestOfN {
            n: 4,
            selection: default_selection(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum VerifierConfig {
    RuleFormat {
        #[serde(default = "default_format_id")]
        id: String,
    },
    RuleConsistency {
        #[serde(default = "default_consistency_id")]
        id: String,
    },
    StepArithmetic {
        #[serde(default = "default_arithmetic_id")]
        id: String,
    },
    GenPrm {
        #[serde(default = "default_gen_prm_id")]
        id: String,
        generator: Box<GeneratorConfig>,
        #[serde(default)]
        system_prompt: Option<String>,
        #[serde(default)]
        temperature: f64,
        #[serde(default)]
        max_tokens: Option<u32>,
        #[serde(default)]
        reasoning_effort: Option<ReasoningEffort>,
        #[serde(default = "default_gen_prm_seed")]
        seed: u64,
    },
    HttpSidecar(HttpSidecarConfig),
    Tool {
        #[serde(default = "default_tool_id")]
        id: String,
        #[serde(default = "default_tool_program")]
        program: String,
        #[serde(default = "default_tool_timeout_ms")]
        timeout_ms: u64,
        #[serde(default)]
        sandbox: SandboxKind,
        #[serde(default)]
        docker: Option<DockerSandboxConfig>,
    },
    Ensemble {
        #[serde(default = "default_ensemble_id")]
        id: String,
        #[serde(default)]
        weights: Vec<f64>,
    },
}

fn default_tool_id() -> String {
    "tool_python".to_string()
}
fn default_tool_program() -> String {
    "python3".to_string()
}
fn default_tool_timeout_ms() -> u64 {
    5_000
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SandboxKind {
    #[default]
    Subprocess,
    Docker,
}

fn default_gen_prm_id() -> String {
    "gen_prm".to_string()
}

fn default_gen_prm_seed() -> u64 {
    101
}

fn default_format_id() -> String {
    "rule_format".to_string()
}
fn default_consistency_id() -> String {
    "rule_consistency".to_string()
}
fn default_arithmetic_id() -> String {
    "step_arithmetic".to_string()
}
fn default_ensemble_id() -> String {
    "ensemble".to_string()
}

impl ExperimentConfig {
    /// Load and validate an experiment config from a TOML file.
    pub fn from_toml_file(path: &Path) -> Result<Self> {
        let raw = fs::read_to_string(path).map_err(|e| {
            KaholaError::Config(format!("failed to read {}: {e}", path.display()))
        })?;
        let cfg: Self = toml::from_str(&raw)?;
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<()> {
        if self.name.trim().is_empty() {
            return Err(KaholaError::Config("experiment name must not be empty".into()));
        }
        match self.strategy {
            StrategyConfig::BestOfN { n, .. } if n == 0 => {
                return Err(KaholaError::Config("best_of_n.n must be >= 1".into()));
            }
            StrategyConfig::CritiqueRevise { max_rounds, .. } if max_rounds == 0 => {
                return Err(KaholaError::Config(
                    "critique_revise.max_rounds must be >= 1".into(),
                ));
            }
            StrategyConfig::Adaptive {
                initial_n, max_n, ..
            } if initial_n == 0 || max_n < initial_n => {
                return Err(KaholaError::Config(
                    "adaptive requires initial_n >= 1 and max_n >= initial_n".into(),
                ));
            }
            StrategyConfig::BeamSearch {
                beam_width,
                branch_factor,
                max_depth,
            } if beam_width == 0 || branch_factor == 0 || max_depth == 0 => {
                return Err(KaholaError::Config(
                    "beam_search requires beam_width, branch_factor, and max_depth >= 1".into(),
                ));
            }
            StrategyConfig::Dvts {
                num_trees,
                branch_factor,
                max_depth,
                ..
            } if num_trees == 0 || branch_factor == 0 || max_depth == 0 => {
                return Err(KaholaError::Config(
                    "dvts requires num_trees, branch_factor, and max_depth >= 1".into(),
                ));
            }
            StrategyConfig::Mcts {
                iterations,
                max_depth,
                exploration_c,
            } if iterations == 0 || max_depth == 0 || exploration_c < 0.0 => {
                return Err(KaholaError::Config(
                    "mcts requires iterations >= 1, max_depth >= 1, and exploration_c >= 0.0"
                        .into(),
                ));
            }
            StrategyConfig::ParallelDistillRefine { num_candidates, .. }
                if num_candidates == 0 =>
            {
                return Err(KaholaError::Config(
                    "parallel_distill_refine.num_candidates must be >= 1".into(),
                ));
            }
            _ => {}
        }
        match self.generator {
            GeneratorConfig::Mock { base_accuracy, .. } => {
                if !(0.0..=1.0).contains(&base_accuracy) {
                    return Err(KaholaError::Config(
                        "mock.base_accuracy must be in [0.0, 1.0]".into(),
                    ));
                }
            }
            GeneratorConfig::OpenAiCompat(ref c) => {
                if c.base_url.trim().is_empty() || c.model.trim().is_empty() {
                    return Err(KaholaError::Config(
                        "openai_compat requires non-empty base_url and model".into(),
                    ));
                }
            }
        }
        Ok(())
    }
}
