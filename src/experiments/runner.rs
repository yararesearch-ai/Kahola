use crate::cache::TrajectoryCache;
use crate::config::{
    ExperimentConfig, GeneratorConfig, SandboxKind, StrategyConfig, VerifierConfig,
};
use crate::core::{
    BudgetController, DatasetAdapter, GenerationRequest, Generator, Problem, Sandbox,
    SearchStrategy, Trajectory, Verifier,
};
use crate::data::JsonlDataset;
use crate::error::Result;
use crate::evaluation::{run_verifier_arena, ArenaReport, ExactMatchEvaluator};
use crate::generation::{MockGenerator, OpenAiCompatGenerator};
use crate::sandbox::{DockerSandbox, SubprocessSandbox};
use crate::search::{
    AdaptiveStrategy, BeamSearchStrategy, BestOfNStrategy, CritiqueReviseStrategy, DirectStrategy,
    DvtsStrategy, MctsStrategy, ParallelDistillRefineStrategy,
};
use crate::utils::reproducibility::{canonical_cache_key, current_git_sha};
use crate::utils::serialization::{write_json_atomic, write_jsonl};
use crate::verification::{
    EnsembleMode, GenPrmConfig, GenPrmVerifier, HttpSidecarVerifier, RuleConsistencyVerifier,
    RuleFormatVerifier, StepArithmeticVerifier, ToolVerifier, VerifierEnsemble,
};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;

/// Reproducibility manifest saved alongside every run's artifacts.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunManifest {
    pub experiment: String,
    pub timestamp_utc: String,
    pub git_commit: Option<String>,
    pub seed: u64,
    pub generator_id: String,
    pub verifier_ids: Vec<String>,
    pub dataset_path: String,
    pub config_sha256: String,
    pub cache_hits: usize,
    pub cache_misses: usize,
    pub output_dir: String,
}

#[derive(Debug, Clone, Serialize)]
struct RunKeyInput<'a> {
    generator_id: &'a str,
    problem_id: &'a str,
    prompt: &'a str,
    system_prompt: Option<&'a str>,
    temperature_bits: u64,
    seed: u64,
    candidate_index: usize,
}

pub fn build_generator(cfg: &GeneratorConfig) -> Result<Arc<dyn Generator>> {
    match cfg {
        GeneratorConfig::Mock { id, base_accuracy } => {
            Ok(Arc::new(MockGenerator::new(id.clone(), *base_accuracy)))
        }
        GeneratorConfig::OpenAiCompat(c) => Ok(Arc::new(OpenAiCompatGenerator::new(c.clone())?)),
    }
}

pub fn build_verifier(cfg: &VerifierConfig) -> Result<Arc<dyn Verifier>> {
    match cfg {
        VerifierConfig::RuleFormat { id } => Ok(Arc::new(RuleFormatVerifier::new(id.clone()))),
        VerifierConfig::RuleConsistency { id } => {
            Ok(Arc::new(RuleConsistencyVerifier::new(id.clone())))
        }
        VerifierConfig::StepArithmetic { id } => {
            Ok(Arc::new(StepArithmeticVerifier::new(id.clone())))
        }
        VerifierConfig::GenPrm {
            id,
            generator,
            system_prompt,
            temperature,
            max_tokens,
            reasoning_effort,
            seed,
        } => {
            let judge_gen = build_generator(generator)?;
            Ok(Arc::new(GenPrmVerifier::new(
                GenPrmConfig {
                    id: id.clone(),
                    system_prompt: system_prompt.clone(),
                    temperature: *temperature,
                    max_tokens: *max_tokens,
                    reasoning_effort: reasoning_effort.clone(),
                    seed: *seed,
                },
                judge_gen,
            )))
        }
        VerifierConfig::HttpSidecar(c) => Ok(Arc::new(HttpSidecarVerifier::new(c.clone())?)),
        VerifierConfig::Tool {
            id,
            program,
            timeout_ms,
            sandbox,
            docker,
        } => {
            let sbx: Arc<dyn Sandbox> = match sandbox {
                SandboxKind::Subprocess => Arc::new(
                    SubprocessSandbox::new(format!("{id}_subprocess"))
                        .with_allowed_programs(vec![program.clone()]),
                ),
                SandboxKind::Docker => Arc::new(
                    DockerSandbox::new(
                        format!("{id}_docker"),
                        docker.clone().unwrap_or_default(),
                    )
                    .with_allowed_programs(vec![program.clone()]),
                ),
            };
            Ok(Arc::new(ToolVerifier::new(
                id.clone(),
                program.clone(),
                *timeout_ms,
                sbx,
            )))
        }
        VerifierConfig::Ensemble { id, weights } => {
            let children: Vec<Arc<dyn Verifier>> = vec![
                Arc::new(RuleFormatVerifier::new("rule_format")),
                Arc::new(RuleConsistencyVerifier::new("rule_consistency")),
                Arc::new(StepArithmeticVerifier::new("step_arithmetic")),
            ];
            Ok(Arc::new(VerifierEnsemble::new(
                id.clone(),
                children,
                weights.clone(),
                EnsembleMode::WeightedAverage,
            )))
        }
    }
}

pub fn build_verifiers(cfgs: &[VerifierConfig]) -> Result<Vec<Arc<dyn Verifier>>> {
    if cfgs.is_empty() {
        return Ok(vec![
            Arc::new(RuleFormatVerifier::new("rule_format")),
            Arc::new(RuleConsistencyVerifier::new("rule_consistency")),
            Arc::new(StepArithmeticVerifier::new("step_arithmetic")),
        ]);
    }
    cfgs.iter().map(build_verifier).collect()
}

/// Generate (or replay from cache) candidate trajectories for every problem in `dataset`.
pub async fn generate_dataset_trajectories(
    cfg: &ExperimentConfig,
    problems: &[Problem],
    generator: &dyn Generator,
) -> Result<(Vec<Trajectory>, usize, usize)> {
    let n = match cfg.strategy {
        StrategyConfig::Direct => 1,
        StrategyConfig::BestOfN { n, .. } => n,
        StrategyConfig::CritiqueRevise { max_rounds, .. } => max_rounds,
        StrategyConfig::Adaptive { max_n, .. } => max_n,
        StrategyConfig::BeamSearch {
            beam_width,
            branch_factor,
            ..
        } => beam_width.saturating_mul(branch_factor),
        StrategyConfig::Dvts {
            num_trees,
            branch_factor,
            ..
        } => num_trees.saturating_mul(branch_factor),
        StrategyConfig::Mcts { iterations, .. } => iterations,
        StrategyConfig::ParallelDistillRefine { num_candidates, .. } => num_candidates + 1,
    };

    let cache_path = cfg
        .cache_path
        .clone()
        .unwrap_or_else(|| cfg.output_dir.join("cache").join("trajectories.jsonl"));
    let mut cache = TrajectoryCache::open(cache_path)?;

    let mut trajectories = Vec::with_capacity(problems.len() * n);
    for problem in problems {
        for idx in 0..n {
            let req = GenerationRequest::from_problem(problem, cfg.seed, idx);
            let key = canonical_cache_key(&RunKeyInput {
                generator_id: generator.id(),
                problem_id: &req.problem_id,
                prompt: &req.prompt,
                system_prompt: req.system_prompt.as_deref(),
                temperature_bits: req.temperature.to_bits(),
                seed: req.seed,
                candidate_index: req.candidate_index,
            })?;
            let (traj, _hit) = cache.get_or_generate(generator, &req, &key).await?;
            trajectories.push(traj);
        }
    }

    Ok((trajectories, cache.hits, cache.misses))
}

/// Execute a full reproducible experiment: load dataset, run strategy or cached
/// generation, run the Verifier Arena over the exact same rollouts, and write
/// `config.toml`, `manifest.json`, `trajectories.jsonl`, `verifications.jsonl`,
/// and `summary.json`.
pub async fn run_experiment(cfg: &ExperimentConfig) -> Result<(PathBuf, RunManifest, ArenaReport)> {
    cfg.validate()?;
    let dataset = JsonlDataset::new(&cfg.dataset_path);
    let problems = dataset.load()?;
    let generator = build_generator(&cfg.generator)?;
    let verifiers = build_verifiers(&cfg.verifiers)?;
    let evaluator = ExactMatchEvaluator::default();

    let (trajectories, cache_hits, cache_misses) =
        generate_dataset_trajectories(cfg, &problems, generator.as_ref()).await?;

    // Also run the configured search strategy on the first problem for trace sanity
    // (purely deterministic & zero extra API calls on MockGenerator).
    let primary_verifier = verifiers.first().map(|v| v.as_ref());
    let strategy: Box<dyn SearchStrategy> = match cfg.strategy {
        StrategyConfig::Direct => Box::new(DirectStrategy::new(cfg.seed)),
        StrategyConfig::BestOfN { n, selection } => {
            Box::new(BestOfNStrategy::new(n, cfg.seed, selection))
        }
        StrategyConfig::CritiqueRevise {
            max_rounds,
            stop_threshold,
            select_best,
        } => Box::new(CritiqueReviseStrategy::new(
            max_rounds,
            stop_threshold,
            select_best,
            cfg.seed,
        )),
        StrategyConfig::Adaptive {
            initial_n,
            step_n,
            max_n,
            confidence_threshold,
            consensus_threshold,
            selection,
            ref escalation_verifier,
        } => {
            let esc = match escalation_verifier {
                Some(vcfg) => Some(build_verifier(vcfg)?),
                None => None,
            };
            Box::new(AdaptiveStrategy::new(
                initial_n,
                step_n,
                max_n,
                confidence_threshold,
                consensus_threshold,
                selection,
                cfg.seed,
                esc,
            ))
        }
        StrategyConfig::BeamSearch {
            beam_width,
            branch_factor,
            max_depth,
        } => Box::new(BeamSearchStrategy::new(
            beam_width,
            branch_factor,
            max_depth,
            cfg.seed,
        )),
        StrategyConfig::Dvts {
            num_trees,
            branch_factor,
            max_depth,
            selection,
        } => Box::new(DvtsStrategy::new(
            num_trees,
            branch_factor,
            max_depth,
            selection,
            cfg.seed,
        )),
        StrategyConfig::Mcts {
            iterations,
            max_depth,
            exploration_c,
        } => Box::new(MctsStrategy::new(
            iterations,
            max_depth,
            exploration_c,
            cfg.seed,
        )),
        StrategyConfig::ParallelDistillRefine {
            num_candidates,
            prefer_refined,
        } => Box::new(ParallelDistillRefineStrategy::new(
            num_candidates,
            prefer_refined,
            cfg.seed,
        )),
    };
    let mut search_outputs = Vec::with_capacity(problems.len());
    for problem in &problems {
        let mut budget = BudgetController::new(cfg.budget.clone());
        let out = strategy
            .search(problem, generator.as_ref(), primary_verifier, &mut budget)
            .await?;
        search_outputs.push(out);
    }

    let report = run_verifier_arena(&problems, &trajectories, &verifiers, &evaluator).await?;

    let run_dir = cfg.output_dir.join(&cfg.name);
    fs::create_dir_all(&run_dir)?;

    let config_toml = toml::to_string_pretty(cfg)
        .map_err(|e| crate::error::KaholaError::Config(format!("failed to serialize config: {e}")))?;
    fs::write(run_dir.join("config.toml"), &config_toml)?;

    let manifest = RunManifest {
        experiment: cfg.name.clone(),
        timestamp_utc: Utc::now().to_rfc3339(),
        git_commit: current_git_sha(),
        seed: cfg.seed,
        generator_id: generator.id().to_string(),
        verifier_ids: verifiers.iter().map(|v| v.id().to_string()).collect(),
        dataset_path: cfg.dataset_path.display().to_string(),
        config_sha256: crate::utils::reproducibility::sha256_hex(config_toml.as_bytes()),
        cache_hits,
        cache_misses,
        output_dir: run_dir.display().to_string(),
    };

    write_json_atomic(&run_dir.join("manifest.json"), &manifest)?;
    write_jsonl(&run_dir.join("trajectories.jsonl"), &trajectories)?;
    write_jsonl(&run_dir.join("verifications.jsonl"), &report.verifications)?;
    write_jsonl(&run_dir.join("evaluations.jsonl"), &report.evaluations)?;
    write_jsonl(&run_dir.join("search_outputs.jsonl"), &search_outputs)?;
    write_json_atomic(&run_dir.join("summary.json"), &report)?;

    Ok((run_dir, manifest, report))
}
