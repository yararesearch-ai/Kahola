use anyhow::Result;
use clap::{Parser, Subcommand};
use kahola::config::ExperimentConfig;
use kahola::core::{DatasetAdapter, EvaluationResult, Trajectory, VerificationResult};
use kahola::data::{export_rlvr_jsonl, JsonlDataset};
use kahola::evaluation::{render_arena_html, run_verifier_arena, ArenaReport, ExactMatchEvaluator};
use kahola::experiments::{build_verifiers, run_experiment};
use kahola::utils::serialization::{read_jsonl, write_json_atomic, write_jsonl};
use std::path::{Path, PathBuf};

#[derive(Debug, Parser)]
#[command(
    name = "kahola",
    version,
    about = "KAHOLA — Reasoning, Verification & Test-Time Compute Research Harness"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Run a complete reproducible experiment from a TOML config file.
    Run {
        /// Path to the experiment TOML config.
        config: PathBuf,
    },

    /// Benchmark multiple verifiers head-to-head over cached trajectories (Verifier Arena).
    Arena {
        /// Path to the dataset JSONL containing problems (and optional ground truth).
        #[arg(long)]
        dataset: PathBuf,
        /// Path to cached trajectories JSONL.
        #[arg(long)]
        trajectories: PathBuf,
        /// Optional TOML config supplying verifier definitions and output directory.
        #[arg(long)]
        config: Option<PathBuf>,
        /// Output directory for Arena summary and verification artifacts.
        #[arg(long, default_value = "runs/arena")]
        out: PathBuf,
    },

    /// Inspect a single problem's trajectories and verifier scores from a run directory.
    Inspect {
        /// Path to a run directory created by `kahola run`.
        run_dir: PathBuf,
        /// Problem ID to inspect.
        #[arg(long)]
        problem: String,
    },

    /// Export verified rollouts from a run directory as RLVR-ready JSONL.
    Export {
        /// Path to a run directory created by `kahola run`.
        run_dir: PathBuf,
        /// Path to the original dataset JSONL.
        #[arg(long)]
        dataset: PathBuf,
        /// Output JSONL path.
        #[arg(long)]
        out: PathBuf,
    },

    /// Generate a standalone zero-dependency HTML report from a run's summary.json.
    Report {
        /// Path to a run directory created by `kahola run` or `kahola arena`.
        run_dir: PathBuf,
        /// Optional output HTML path (defaults to `<run_dir>/report.html`).
        #[arg(long)]
        out: Option<PathBuf>,
    },
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();

    match cli.command {
        Commands::Run { config } => {
            let cfg = ExperimentConfig::from_toml_file(&config)?;
            let (run_dir, manifest, report) = run_experiment(&cfg).await?;
            println!("KAHOLA Experiment: {}", manifest.experiment);
            println!("Run directory:     {}", run_dir.display());
            println!(
                "Cache:             {} hits / {} misses",
                manifest.cache_hits, manifest.cache_misses
            );
            print_arena_table(&report);
        }

        Commands::Arena {
            dataset,
            trajectories,
            config,
            out,
        } => {
            let problems = JsonlDataset::new(&dataset).load()?;
            let trajs: Vec<Trajectory> = read_jsonl(&trajectories)?;
            let verifiers = match config {
                Some(path) => {
                    let cfg = ExperimentConfig::from_toml_file(&path)?;
                    build_verifiers(&cfg.verifiers)?
                }
                None => build_verifiers(&[])?,
            };
            let evaluator = ExactMatchEvaluator::default();
            let report = run_verifier_arena(&problems, &trajs, &verifiers, &evaluator).await?;

            std::fs::create_dir_all(&out)?;
            write_jsonl(&out.join("verifications.jsonl"), &report.verifications)?;
            write_jsonl(&out.join("evaluations.jsonl"), &report.evaluations)?;
            write_json_atomic(&out.join("summary.json"), &report)?;

            println!("KAHOLA Verifier Arena");
            println!("Output directory:  {}", out.display());
            print_arena_table(&report);
        }

        Commands::Inspect { run_dir, problem } => {
            inspect_problem(&run_dir, &problem)?;
        }

        Commands::Export {
            run_dir,
            dataset,
            out,
        } => {
            let problems = JsonlDataset::new(&dataset).load()?;
            let trajectories: Vec<Trajectory> = read_jsonl(&run_dir.join("trajectories.jsonl"))?;
            let evaluations: Vec<EvaluationResult> = read_jsonl(&run_dir.join("evaluations.jsonl"))?;
            let verifications: Vec<VerificationResult> =
                read_jsonl(&run_dir.join("verifications.jsonl"))?;
            let count = export_rlvr_jsonl(&out, &problems, &trajectories, &evaluations, &verifications)?;
            println!("Exported {count} RLVR record(s) to {}", out.display());
        }

        Commands::Report { run_dir, out } => {
            let summary_path = run_dir.join("summary.json");
            let raw = std::fs::read_to_string(&summary_path)?;
            let report: ArenaReport = serde_json::from_str(&raw)?;
            let title = run_dir
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("KAHOLA Run");
            let html = render_arena_html(title, &report);
            let out_path = out.unwrap_or_else(|| run_dir.join("report.html"));
            if let Some(parent) = out_path.parent() {
                if !parent.as_os_str().is_empty() {
                    std::fs::create_dir_all(parent)?;
                }
            }
            std::fs::write(&out_path, html)?;
            println!("Wrote standalone HTML report to {}", out_path.display());
        }
    }

    Ok(())
}

fn print_arena_table(report: &ArenaReport) {
    println!(
        "Problems: {} | Trajectories: {} | Thinking tok: {} | Output tok: {} | Disagreement: {:.1}%",
        report.num_problems,
        report.num_trajectories,
        report.total_thinking_tokens,
        report.total_output_tokens,
        report.disagreement_rate * 100.0
    );
    println!(
        "Baseline Pass@1: {:.1}% | Majority@N: {:.1}% | Oracle Pass@N: {:.1}%",
        report.baseline_pass_at_1 * 100.0,
        report.majority_vote_accuracy * 100.0,
        report.oracle_pass_at_n * 100.0
    );
    println!();
    println!(
        "{:<18} {:>8} {:>8} {:>8} {:>8} {:>8} {:>7} {:>7} {:>9}",
        "Verifier", "BoN", "WMaj", "Acc", "Prec", "Rec", "F1", "ECE", "1stErr"
    );
    println!("{}", "-".repeat(93));
    for row in &report.rows {
        let m = &row.metrics;
        let err_str = if m.first_error_total > 0 {
            format!("{}/{}", m.first_error_exact_matches, m.first_error_total)
        } else {
            "-".to_string()
        };
        println!(
            "{:<18} {:>7.1}% {:>7.1}% {:>7.1}% {:>7.1}% {:>7.1}% {:>7.3} {:>7.3} {:>9}",
            row.verifier_id,
            row.best_of_n_accuracy * 100.0,
            row.weighted_majority_accuracy * 100.0,
            m.accuracy * 100.0,
            m.precision * 100.0,
            m.recall * 100.0,
            m.f1,
            m.ece,
            err_str
        );
    }
}

fn inspect_problem(run_dir: &Path, problem_id: &str) -> Result<()> {
    let trajectories: Vec<Trajectory> = read_jsonl(&run_dir.join("trajectories.jsonl"))?;
    let verifications: Vec<VerificationResult> = read_jsonl(&run_dir.join("verifications.jsonl"))?;
    let evaluations: Vec<EvaluationResult> = read_jsonl(&run_dir.join("evaluations.jsonl"))?;

    println!("Problem [{problem_id}]");
    let matching: Vec<&Trajectory> = trajectories
        .iter()
        .filter(|t| t.problem_id == problem_id)
        .collect();
    if matching.is_empty() {
        println!("  (no trajectories found)");
        return Ok(());
    }

    for (idx, traj) in matching.iter().enumerate() {
        let eval_label = evaluations
            .iter()
            .find(|e| e.trajectory_id == traj.id)
            .map(|e| if e.correct { "CORRECT" } else { "INCORRECT" })
            .unwrap_or("UNSCORED");
        println!(
            "\n  Candidate {} [{}] (thinking: {} tok, output: {} tok, answer: {:?}, GT: {})",
            idx + 1,
            traj.id,
            traj.compute_used.thinking_tokens,
            traj.compute_used.output_tokens,
            traj.extracted_answer,
            eval_label
        );
        for v in verifications.iter().filter(|v| v.trajectory_id == traj.id) {
            println!(
                "    - {:<18} verdict={:<10} score={:.2} first_err={:?}",
                v.verifier_id,
                v.verdict.label(),
                v.score.unwrap_or(0.0),
                v.derived_first_error()
            );
        }
    }
    Ok(())
}
