# KAHOLA

> **KAHOLA** — *Reasoning, Verification & Test-Time Compute Research Harness* (YARA Research)

A fast, lightweight, Rust-first open research harness for studying how inference-time reasoning systems should spend computation—and putting verifiers head-to-head on the exact same cached trajectories (**Verifier Arena**).

---

## Vision & What KAHOLA Does

Modern LLMs improve dramatically when given additional inference-time compute—whether **internally** (long `<think>` / reasoning traces) or **externally** (parallel rollouts, verification, search, refinement, and adaptive escalation). Yet most evaluation pipelines only report final accuracy, hide verifier compute cost, and regenerate expensive rollouts every time a verifier changes.

KAHOLA is built to answer one core research question:

> *"Given a problem and a fixed compute budget, how should a reasoning system allocate internal thinking, parallel rollouts, verification, and refinement—and which verifiers actually select correct answers?"*

**What KAHOLA is:**
- A **modular lab bench** for test-time compute (TTC), process supervision, verification, search, and calibration experiments.
- Centered around the **Verifier Arena**: cache candidate trajectories once (SHA-256 keyed JSONL), then benchmark rule checks, step-level checkers, generative PRMs (`GenPRM` / `ThinkPRM`), LLM judges, sandboxed code verifiers, Python HTTP sidecars, and ensembles over the **exact same rollouts**.
- **Reproducible by default**: every run saves its exact `config.toml`, `manifest.json` (timestamp, git commit SHA, seed, config hash, cache hit/miss stats), raw JSONL traces, and metrics.

**What KAHOLA is *not*:**
- Not a PRM-only library (PRMs are one implementation of the generic `Verifier` trait).
- Not a PyTorch/TRL training framework (it exports clean RLVR JSONL datasets for downstream Python training).
- Not a GPU inference engine (it orchestrates `vLLM`, `SGLang`, `Ollama`, and OpenAI-compatible APIs over async HTTP).

---

## Architecture

```mermaid
flowchart TD
    Problem --> Generator
    Generator --> TrajectoryCache
    TrajectoryCache --> Verifier
    TrajectoryCache --> Search
    Verifier --> Search
    Search --> SelectedTrajectory
    SelectedTrajectory --> Evaluator
    Evaluator --> Results
    Evaluator --> Exporter
    Evaluator --> HtmlReport
    BudgetController --> Generator
    BudgetController --> Verifier
    BudgetController --> Search
    Sidecar["Python Sidecar (PRM / ORM / SymPy)"] -. HTTP /verify .-> Verifier
    Sandbox["Sandbox (Subprocess / Docker)"] -. execute .-> Verifier
```

### Why Rust + the HTTP Sidecar Boundary

| Layer | Implementation | Rationale |
|---|---|---|
| Orchestration, async fan-out, retries, timeouts, budget enforcement | **Rust** (`tokio`) | High-concurrency rollouts and Arena sweeps with a single fast binary and no GIL bottleneck |
| Core types, SHA-256 cache, metrics, CLI, HTML reports | **Rust** (`serde`, `clap`, `sha2`) | Strong compile-time invariants and deterministic JSONL/HTML artifacts |
| LLM / reasoning model inference | **HTTP** (`vLLM`, `SGLang`, `Ollama`, OpenAI-compatible) | Reuses server-side KV/radix prefix caching and GPU kernels |
| Discriminative PRMs, ORMs, SymPy, formal provers | **Python HTTP sidecar** (`POST /verify`) | Full access to Python ML/symbolic tools without reimplementing PyTorch or SymPy in Rust |
| SFT / DPO / GRPO / RLVR training | **Downstream Python** (TRL / Open-R1 / VeRL) | KAHOLA exports verified rollout JSONL ready for training |

---

## Quickstart

### Prerequisites
- **Rust** (stable, Edition 2021+)
- Optional: **Python 3** (for `ToolVerifier` and `sidecars/sympy_sidecar.py`)
- Optional: **Docker** (for `DockerSandbox`)
- Optional: a local or hosted OpenAI-compatible endpoint (`Ollama`, `vLLM`, `SGLang`, etc.)

### 1. Run the Offline Verifier Arena Demo (No GPU or API Key Needed)

```bash
# Run the Verifier Arena experiment (populates cache and compares verifiers)
cargo run -- run configs/verifier_arena.toml

# Re-run immediately — replays from SHA-256 cache (96 hits / 0 misses)
cargo run -- run configs/verifier_arena.toml

# Inspect every candidate and verifier verdict for a single problem
cargo run -- inspect runs/verifier_arena --problem math_001

# Generate a standalone zero-CDN HTML report with charts
cargo run -- report runs/verifier_arena

# Export verified rollouts as RLVR-ready JSONL
cargo run -- export runs/verifier_arena \
  --dataset tests/fixtures/sample_problems.jsonl \
  --out runs/verifier_arena/rlvr_dataset.jsonl
```

Sample output from `configs/verifier_arena.toml`:

```text
Problems: 12 | Trajectories: 96 | Thinking tok: 2005 | Output tok: 663 | Disagreement: 44.8%
Baseline Pass@1: 39.6% | Majority@N: 58.3% | Oracle Pass@N: 100.0%

Verifier                BoN     WMaj      Acc     Prec      Rec      F1     ECE    1stErr
---------------------------------------------------------------------------------------------
rule_format           58.3%    58.3%    55.2%    46.9%   100.0%   0.639   0.345         -
rule_consistency      58.3%    66.7%    75.0%    61.3%   100.0%   0.760   0.231         -
step_arithmetic      100.0%   100.0%   100.0%   100.0%   100.0%   1.000   0.088         -
ensemble             100.0%    91.7%   100.0%   100.0%   100.0%   1.000   0.192         -
```

### 2. Run Against a Live Model Server + SymPy Sidecar

1. Start your OpenAI-compatible model server (e.g., `SGLang`, `vLLM`, or `Ollama`) on `http://127.0.0.1:8000/v1`.
2. Start the included symbolic math verifier sidecar (stdlib-only; upgrades automatically if `sympy` is installed):
   ```bash
   python3 sidecars/sympy_sidecar.py --host 127.0.0.1 --port 8100
   ```
3. Edit `base_url` / `model` in [configs/openai_compat_example.toml](configs/openai_compat_example.toml) (and set `api_key_env` if using a hosted API), then run:
   ```bash
   cargo run -- run configs/openai_compat_example.toml
   ```

See [docs/sidecar_protocol.md](docs/sidecar_protocol.md) and [sidecars/README.md](sidecars/README.md) to plug in custom PyTorch PRMs, ORMs, or formal provers.

### 3. Run Docker-Isolated Code Verification

```bash
cargo run -- run configs/tool_docker_example.toml
```

Requires a local Docker daemon and uses `--network=none`, `--read-only`, `--cap-drop=ALL`, `--security-opt=no-new-privileges`, memory/CPU/PID caps, and a read-only `/work` mount.

---

## CLI Reference

| Command | Purpose |
|---|---|
| `kahola run <config.toml>` | Run a full reproducible experiment (generate/replay cache, run strategy, run Verifier Arena, save artifacts) |
| `kahola arena --dataset <path> --trajectories <jsonl> [--config <toml>] [--out <dir>]` | Benchmark verifiers head-to-head over an existing cached trajectories JSONL file |
| `kahola inspect <run_dir> --problem <problem_id>` | Print every candidate trajectory, token counts, ground-truth label, and per-verifier verdict/first-error step |
| `kahola export <run_dir> --dataset <path> --out <jsonl>` | Export verified rollouts with rewards and verifier scores as RLVR-ready JSONL |
| `kahola report <run_dir> [--out <report.html>]` | Render a self-contained HTML Arena report with KPI cards, leaderboard table, and inline SVG chart |

---

## Components Overview

### Generators (`src/generation/`)
- `MockGenerator` (`kind = "mock"`) — deterministic offline generator (SplitMix64 RNG) emitting `<think>...</think>` traces with controlled error modes; supports custom `metadata.mock_candidates`.
- `OpenAiCompatGenerator` (`kind = "openai_compat"`) — works with `vLLM`, `SGLang`, `Ollama`, and hosted OpenAI-compatible `/chat/completions` APIs. Separates API `reasoning_content` and `<think>` blocks, tracks `completion_tokens_details.reasoning_tokens`, supports `reasoning_effort`, retries transient `429`/`5xx` errors, estimates USD cost, and automatically skips HTTP proxies for loopback URLs (`localhost`, `127.0.0.1`, `::1`).

### Verifiers (`src/verification/`)
- `RuleFormatVerifier` (`rule_format`) — structural hygiene check (baseline for spotting false positives on well-formatted wrong answers).
- `RuleConsistencyVerifier` (`rule_consistency`) — checks whether `extracted_answer` matches the final intermediate equation in the reasoning trace.
- `StepArithmeticVerifier` (`step_arithmetic`) — step-level binary equation verification with ProcessBench-style `first_error_index` localization.
- `GenPrmVerifier` (`gen_prm`) — generative PRM / `ThinkPRM` and LLM-as-a-judge verifier backed by any `Generator`; captures CoT `critique`, structured `VERDICT`/`SCORE`/`CONFIDENCE`/`FIRST_ERROR_STEP`, and honest `verifier_compute` tokens.
- `HttpSidecarVerifier` (`http_sidecar`) — versioned `POST /verify` client for external Python PRMs, ORMs, SymPy, or Lean checkers.
- `ToolVerifier` (`tool`) — RLVR-style code/unit-test execution via `Sandbox` (extracts fenced ```` ```python ... ``` ```` blocks and appends optional `problem.metadata.test_code`).
- `VerifierEnsemble` (`ensemble`) — combines verifiers with weighted average / majority vote and records `disagreement` and `score_variance`.

### Search & Selection Strategies (`src/search/`)
| Strategy | TOML `kind` | Config Example | Description |
|---|---|---|---|
| Direct | `"direct"` | [baseline.toml](configs/baseline.toml) | Single-shot baseline |
| Best-of-N | `"best_of_n"` | [best_of_n.toml](configs/best_of_n.toml) | Parallel rollouts with `verifier_argmax`, `majority_vote`, `weighted_majority`, or `first` |
| Critique → Revise | `"critique_revise"` | [critique_revise.toml](configs/critique_revise.toml) | Sequential verify/critique/revise loop with early stopping |
| Adaptive | `"adaptive"` | [adaptive_compute.toml](configs/adaptive_compute.toml) | Starts cheap; stops on consensus + confidence, else escalates rollouts and verifier |
| Beam Search | `"beam_search"` | [beam_search.toml](configs/beam_search.toml) | Iterative expansion/pruning with prefix-friendly continuation prompts |
| DVTS | `"dvts"` | [dvts.toml](configs/dvts.toml) | Diverse Verifier Tree Search across independently seeded subtrees |
| MCTS | `"mcts"` | [mcts.toml](configs/mcts.toml) | UCT tree search with selection, expansion, evaluation, backpropagation, and tree metadata |
| Parallel-Distill-Refine | `"parallel_distill_refine"` | [parallel_distill_refine.toml](configs/parallel_distill_refine.toml) | Concurrent rollout pool + verifier-informed synthesis/refinement pass |

### Rewards, Calibration & Evaluation (`src/rewards/`, `src/evaluation/`)
- **Aggregators:** `mean`, `min`, `product`, `cumulative`, `discounted`, `weighted_mean`.
- **Task metrics:** Accuracy, `Pass@1`, unbiased `Pass@k`, `Best-of-N`, `Majority@N`, `WeightedMajority@N`.
- **Verifier Arena metrics:** Accuracy, Precision, Recall, F1, ProcessBench-compatible `first_error_index` exact match, disagreement rate, Expected Calibration Error (`ECE`), Brier score, reliability bins, and verifier token/tool/latency/cost totals.

---

## Dataset Format & Run Artifacts

### Input Dataset (JSONL)
Each line is a normalized `Problem` record (`ground_truth`, `step_labels`, and `first_error_index` are optional and **only** read by the evaluator—never by verifiers):

```json
{"id":"math_001","prompt":"Compute 14 + 28.","ground_truth":"42","domain":"math","difficulty":"easy"}
```

For code verification with `ToolVerifier`, attach unit tests via `metadata.test_code`:

```json
{"id":"code_001","prompt":"Write add(a, b).","domain":"code","metadata":{"test_code":"assert add(2, 3) == 5"}}
```

### Output Directory (`runs/<experiment_name>/`)
- `config.toml` — exact config snapshot
- `manifest.json` — UTC timestamp, git commit SHA, seed, config SHA-256, generator/verifier IDs, cache hits/misses
- `trajectories.jsonl` — cached trajectories (thinking vs. output text & tokens)
- `verifications.jsonl` — per-verifier verdicts, scores, critiques, step scores, and verifier compute
- `evaluations.jsonl` — ground-truth evaluation results
- `search_outputs.jsonl` — strategy selections, candidate pools, and `ComputeSnapshot`
- `summary.json` — complete Verifier Arena metrics table

---

## Scientific Rigor Guarantees

- **Strict anti-leak boundary:** Verifiers never receive `ground_truth`. `HttpSidecarVerifier` physically omits `ground_truth`, `step_labels`, and `first_error_index` from the JSON payload sent over HTTP.
- **Thinking vs. output separation:** `Trajectory` keeps `reasoning_text` and `thinking_tokens` distinct from `answer_text` and `output_tokens`.
- **Honest compute accounting:** `BudgetController` tracks generator compute and verifier compute separately and together—including judge/GenPRM tokens and tool calls.
- **No silent verifier failures:** Parse errors return `Verdict::Uncertain` with `error_type = "parse_failure"`; HTTP and sandbox failures surface as explicit errors or `timed_out` verdicts.
- **Hardened execution:** `SubprocessSandbox` and `DockerSandbox` never wrap commands in host `sh -c`, reject path traversal, enforce allowlists, cap stdout/stderr bytes, and kill timed-out processes.

---

## Repository Layout

```text
├── Cargo.toml
├── configs/                # TOML templates for every strategy, live HTTP, and Docker tools
├── docs/
│   └── sidecar_protocol.md # Versioned POST /verify JSON contract
├── sidecars/
│   ├── README.md
│   ├── sympy_sidecar.py    # Ready-to-run stdlib / SymPy HTTP verifier
│   └── prm_sidecar_template.py
├── src/
│   ├── core/               # Types, Trajectory, VerificationResult, BudgetController, traits
│   ├── generation/         # MockGenerator, OpenAiCompatGenerator
│   ├── verification/       # Rule, StepArithmetic, GenPrm, HttpSidecar, Tool, Ensemble
│   ├── sandbox/            # SubprocessSandbox, DockerSandbox
│   ├── search/             # Direct, BestOfN, CritiqueRevise, Adaptive, Beam, DVTS, MCTS, PDR
│   ├── rewards/            # Aggregators, ECE/Brier calibration
│   ├── reasoning/          # <think> & answer extraction, step parsing
│   ├── cache/              # SHA-256 content-addressed JSONL TrajectoryCache
│   ├── data/               # JSONL dataset loader & RLVR exporter
│   ├── evaluation/         # ExactMatchEvaluator, Arena, metrics, standalone HTML report
│   ├── experiments/        # Reproducible experiment runner & manifest builder
│   └── utils/              # Loopback check, RNG/hashing, atomic JSON/JSONL I/O
└── tests/
    ├── fixtures/sample_problems.jsonl
    ├── integration_arena.rs
    ├── integration_http.rs
    ├── integration_phase3.rs
    ├── integration_phase4.rs
    └── integration_phase5.rs
```

---

## Testing

```bash
# Run all tests (unit + Arena + Phases 3-5 + loopback HTTP mock server tests)
cargo test

# Offline-only subset (no loopback sockets required)
cargo test --offline --lib --test integration_arena --test integration_phase3 --test integration_phase4 --test integration_phase5
```

---

## Optional Future Extensions
- Feature-gated `parquet` (Arrow/Parquet I/O) and `onnx` (`ort` local classifier PRMs/ORMs) for datasets beyond JSONL scale.
- Remote sandbox adapters (Modal, E2B, Firecracker, WASM) implementing the `Sandbox` trait.
- External experiment tracker exporters (W&B / MLflow).

## License

Apache-2.0
