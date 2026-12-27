# KAHOLA v3 — Master Prompt

> **KAHOLA** — *Reasoning, Verification & Test-Time Compute Research Harness* (part of the YARA Research initiative)
>
> **A fast, lightweight, Rust-first open research harness for studying how an inference-time reasoning system should spend computation—with PRMs as one component and the Verifier Arena as a centerpiece.**

---

## Prompt Brief

You are an expert Rust Systems Architect, AI Research Engineer, ML Infrastructure Engineer, and Open-Source Framework Engineer.

Bootstrap **KAHOLA**—a production-quality, research-grade, open-source repository written in **Rust**.

The purpose of KAHOLA is **NOT** simply to implement Process Reward Models (PRMs). Instead, KAHOLA provides a modular, reproducible research harness for studying:

1. LLM reasoning (both standard and native long-CoT reasoning models)
2. Process supervision
3. Process Reward Models (PRMs — both discriminative via sidecar/ONNX and generative GenPRMs/ThinkPRM)
4. Outcome Reward Models (ORMs)
5. LLM-based judges & generative verifiers
6. Self-verification
7. Critique and refinement
8. Search over reasoning trajectories
9. Best-of-N & Majority / Weighted Voting (self-consistency)
10. Beam Search & Diverse Verifier Tree Search (DVTS)
11. Tree Search
12. Monte Carlo Tree Search (MCTS)
13. Test-Time Compute (TTC) — internal/sequential and external/parallel
14. Adaptive / budget-aware inference
15. Step-level and trajectory-level scoring
16. Tool-augmented & RLVR-style programmatic reasoning and verification
17. Reasoning trace evaluation (including thinking vs. final-answer separation)
18. Verifier calibration, reliability, and head-to-head benchmarking (**Verifier Arena**)
19. Evaluation of reasoning robustness
20. Research into scaling inference-time compute

Researchers must be able to plug different generators, verifiers, reward aggregators, search/selection strategies, datasets, sandboxes, and compute budgets together without modifying the core architecture.

---

## 1. Core Research Thesis

KAHOLA investigates the fundamental question:

> *"Given a problem and a compute budget, how can internal thinking, additional inference-time computation, verification, search, and feedback be used to improve the probability that an LLM produces a correct answer—and which verifiers actually select correct reasoning?"*

Represent the pipeline as:

```text
                        Problem (+ optional ground truth)
                                       │
                                       ▼
                        ┌─────────────────────────────┐
                        │          Generator          │ ◄── internal effort / budget
                        │ (OpenAI-compat, vLLM,       │
                        │  SGLang, Ollama, Anthropic, │
                        │  Generic HTTP, Mock)        │
                        └──────────────┬──────────────┘
                                       │  candidate reasoning trajectories
                                       ▼
                        ┌─────────────────────────────┐
                        │      Trajectory Cache       │ ◄── SHA-256 keyed JSONL
                        │ (write-once, replay-many)   │     for zero-cost replays
                        └──────────────┬──────────────┘
                                       │
         ┌─────────────────────────────┼─────────────────────────────┐
         ▼                             ▼                             ▼
┌──────────────────┐          ┌──────────────────┐          ┌──────────────────┐
│    Verifier      │          │  Search / Select │          │  Refinement      │
│ ├── Rule / Exact │          │ ├── Direct       │          │ ├── Self-verify  │
│ ├── GenPRM/Judge │          │ ├── Best-of-N    │          │ ├── Critique →   │
│ ├── PRM (sidecar)│          │ ├── MajorityVote │          │ │   revise       │
│ ├── ORM (sidecar)│          │ ├── WeightedVote │          │ └── Parallel-    │
│ ├── Symbolic     │          │ ├── Beam / DVTS  │          │     Distill-     │
│ ├── Tool/Sandbox │          │ ├── Tree / MCTS  │          │     Refine       │
│ ├── Ensemble     │          │ └── Adaptive     │          └──────────────────┘
│ └── Hybrid       │          └────────┬─────────┘
└────────┬─────────┘                   │
         └──────────────┬──────────────┘
                        ▼
                 Compute Budget
                        │
                        ▼
                  Final Answer
                        │
                        ▼
              Evaluator & Exporter
```

The framework must support experiments comparing:

- **A.** Direct generation (baseline, including internal reasoning-effort sweeps)
- **B.** Best-of-N (random, oracle/Pass@N, majority vote, weighted vote)
- **C.** Beam Search & DVTS (Diverse Verifier Tree Search)
- **D.** Step-wise verification
- **E.** PRM-guided search (discriminative sidecar PRM and generative GenPRM/ThinkPRM)
- **F.** ORM-guided selection
- **G.** Critique → revise
- **H.** Generate → verify → regenerate
- **I.** Tree Search
- **J.** MCTS
- **K.** Adaptive test-time compute
- **L.** Multi-verifier consensus & disagreement analysis
- **M.** Tool-assisted / RLVR programmatic verification
- **N.** Hybrid search + verification
- **O.** Parallel-Distill-Refine / Tournament voting
- **P.** **Verifier Arena** (head-to-head verifier benchmarking on identical cached trajectories)

The research objective is to measure whether additional inference-time computation actually improves:

- accuracy
- reasoning reliability
- robustness
- calibration
- efficiency
- cost
- latency
- compute utilization

---

## 2. Important Architectural Principles

### Do NOT make ProcessRewardModel the center of the architecture

PRM must be **one implementation** of a generic `Verifier` trait:

```text
Generator
    ↓
Trajectory (Candidate)
    ↓
Verifier
    ├── Rule-based / Exact-match verifier
    ├── GenPRM / ThinkPRM (generative CoT verifier)
    ├── Discriminative PRM (via HTTP sidecar or optional ONNX)
    ├── ORM (via HTTP sidecar, generative prompt, or optional ONNX)
    ├── LLM Judge
    ├── Symbolic verifier (via HTTP sidecar / external solver)
    ├── Unit-test / Tool-based verifier (via Sandbox trait)
    ├── Ensemble verifier
    └── Hybrid verifier
    ↓
Search / Selection Strategy
    ├── Direct (Greedy / Single-shot)
    ├── Best-of-N (argmax, majority vote, weighted majority)
    ├── Beam Search
    ├── DVTS (Diverse Verifier Tree Search)
    ├── Tree Search
    ├── MCTS
    ├── Parallel-Distill-Refine / Tournament
    └── Adaptive Search
    ↓
Selected Trajectory → Final Answer → Evaluator → Metrics & Export
```

### Centerpiece Feature: The Verifier Arena

Given the **same cached set of generated trajectories** for a benchmark dataset:

- Pit PRMs, GenPRMs, ORMs, LLM judges, rule-based verifiers, symbolic verifiers, tool-based verifiers, and ensembles head-to-head against ground truth.
- Measure which verifiers actually select correct reasoning, localize the first erroneous step, calibrate confidence, and justify their own verification compute cost.
- Re-run verifier experiments without regenerating rollouts or wasting GPU/API budgets.

---

## 3. Design Principles

Follow these principles throughout the repository:

- Research-first
- Modular (clean Rust trait boundaries)
- Reproducible (deterministic seeds, config/manifest snapshots, git SHA)
- Model-agnostic
- Provider-agnostic
- Dataset-agnostic
- Hardware-aware (graceful degradation via servers/sidecars)
- Experiment-driven
- Extensible
- Type-safe (leverage Rust's type system & algebraic enums)
- Minimal unnecessary dependencies
- Excellent documentation
- Deterministic where possible
- Explicit experiment configuration
- Clear separation between research code and infrastructure
- Honest compute accounting (generator *and* verifier compute tracked separately and together)
- Avoid building a giant framework: **KAHOLA must remain lightweight.**

---

## 4. Why Rust — and the Sidecar Boundary

KAHOLA is **Rust-first** for orchestration, async concurrency, caching, evaluation, metrics, and the CLI. Do **not** reimplement PyTorch, Hugging Face Transformers, TRL, or SymPy in Rust.

| Concern | Implementation | Rationale |
|---|---|---|
| Async fan-out, retries, rate limiting, timeouts, cancellation, budget enforcement | **Rust** (`tokio`) | Zero-GIL high-concurrency rollouts, Best-of-N, and Verifier Arena sweeps |
| Core types, trajectory cache, deterministic hashing, metrics, CLI | **Rust** (`serde`, `sha2`, `clap`) | Single fast binary, strong compile-time invariants, reproducible JSONL artifacts |
| LLM / reasoning model inference | **HTTP backends** (`vLLM`, `SGLang`, `Ollama`, OpenAI-compatible, Anthropic-compatible, generic HTTP) | `SGLang` and `vLLM` already own prefix/radix caching and GPU kernels; Rust excels as the orchestrator |
| Discriminative PRMs/ORMs, SymPy, Lean/formal provers, Python-only tools | **Optional HTTP Sidecar** (`POST /verify`) or future `ort` (ONNX Runtime) feature | Keeps the core harness tiny, fast, and vendor-free while giving full access to the Python ML ecosystem |
| Model training (PRM/ORM/SFT/DPO/GRPO/RLVR) | **External Python trainers** (TRL / Open-R1 / VeRL) | KAHOLA exports validated JSONL/Parquet training datasets instead of maintaining bespoke Rust trainers |

---

## 5. Tech Stack

- **Language:** Rust (stable, Edition 2021+)
- **Async Runtime & HTTP:** `tokio`, `reqwest`, `futures`, `async-trait`
- **Serialization & Config:** `serde`, `serde_json`, `toml` (primary config format; YAML optional if desired)
- **CLI:** `clap` (derive)
- **Errors & Logging:** `thiserror` (library errors), `anyhow` (CLI boundary), `tracing` + `tracing-subscriber`
- **Hashing, IDs, Time, RNG:** `sha2`, `uuid`, `chrono`, `rand` (seeded)
- **Testing:** `cargo test`, `tokio::test`, `wiremock` (mock HTTP servers — no live GPUs or APIs required)
- **Quality Gates:** `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test`
- **Optional Future Features (behind Cargo feature flags):**
  - `parquet` (Arrow/Parquet export and loading)
  - `onnx` (`ort` for local small classifier PRMs/ORMs)
  - Experiment-tracker exporters (local JSON/JSONL always built-in; optional W&B / MLflow HTTP hooks — never mandatory)
- **External Integrations (never mandatory):**
  - `vLLM` (OpenAI-compatible server)
  - `SGLang` (OpenAI-compatible server; strong prefix/radix caching for branching search)
  - `Ollama`
  - OpenAI-compatible & Anthropic-compatible APIs
  - Generic HTTP model/verifier sidecars

Do not make cloud APIs or external experiment trackers mandatory.

---

## 6. Repository Architecture (Target Layout)

Start as a **single lean Cargo crate** with clear module boundaries. Split into a Cargo workspace only later if build times or optional heavy features (`onnx`, `parquet`) justify it. Implement modules **by phase** (Section 29) — do not generate empty stubs for future phases.

```text
kahola/
├── Cargo.toml
├── Cargo.lock
├── README.md
├── LICENSE
├── CONTRIBUTING.md
├── CHANGELOG.md
├── .gitignore
├── Makefile / justfile
│
├── configs/
│   ├── default.toml
│   ├── models/
│   │   └── local.toml
│   └── experiments/
│       ├── baseline.toml
│       ├── best_of_n.toml
│       ├── prm_search.toml
│       ├── beam_search.toml
│       ├── mcts.toml
│       ├── self_verification.toml
│       ├── adaptive_compute.toml
│       ├── verifier_arena.toml
│       └── compute_scaling.toml
│
├── src/
│   ├── lib.rs
│   ├── main.rs                    # CLI entrypoint (clap)
│   ├── error.rs                   # Typed domain errors (thiserror)
│   ├── config.rs                  # Typed experiment/model configs (serde + toml)
│   │
│   ├── core/
│   │   ├── mod.rs
│   │   ├── types.rs               # Problem, Step, TokenUsage, ComputeCost, ReasoningEffort
│   │   ├── candidate.rs           # Candidate wrapper & ranking metadata
│   │   ├── trajectory.rs          # Trajectory (thinking vs. output split)
│   │   ├── verification.rs        # VerificationResult, Verdict, StepScore
│   │   ├── budget.rs              # ComputeBudget & BudgetController
│   │   └── traits.rs              # Generator, Verifier, RewardAggregator, SearchStrategy,
│   │                              # Evaluator, Sandbox, DatasetAdapter
│   │
│   ├── generation/
│   │   ├── mod.rs
│   │   ├── mock.rs                # Deterministic mock generator for tests/demos
│   │   ├── openai_compat.rs       # Works with vLLM, SGLang, Ollama, hosted APIs
│   │   ├── anthropic_compat.rs    # Optional Anthropic-compatible adapter
│   │   └── http_generic.rs        # Generic configurable HTTP adapter
│   │
│   ├── verification/
│   │   ├── mod.rs
│   │   ├── rule.rs                # Deterministic / exact-match / normalized math checks
│   │   ├── gen_prm.rs             # Generative PRM / ThinkPRM (CoT critique + verdict)
│   │   ├── llm_judge.rs           # General LLM-as-a-judge verifier
│   │   ├── http_sidecar.rs        # Generic HTTP verifier (PyTorch PRM, ORM, SymPy, Lean)
│   │   ├── tool.rs                # Sandbox-backed code / test / SQL / schema verifier
│   │   └── ensemble.rs            # Voting, weighted averaging, disagreement detection
│   │
│   ├── rewards/
│   │   ├── mod.rs
│   │   ├── aggregation.rs         # mean, min, weighted_mean, product, cumulative, discounted, learned
│   │   └── calibration.rs         # Temperature scaling, reliability bins, ECE
│   │
│   ├── sandbox/
│   │   ├── mod.rs
│   │   └── subprocess.rs          # Timeout + resource-limited runner (pluggable Sandbox trait)
│   │
│   ├── search/
│   │   ├── mod.rs
│   │   ├── direct.rs              # Single-shot / greedy baseline
│   │   ├── best_of_n.rs           # Best-of-N, majority vote, weighted majority vote
│   │   ├── beam.rs                # Beam Search (Phase 4)
│   │   ├── dvts.rs                # Diverse Verifier Tree Search (Phase 4)
│   │   ├── tree.rs                # Generic Tree Search (Phase 4)
│   │   ├── mcts.rs                # Monte Carlo Tree Search (Phase 4)
│   │   ├── refine.rs              # Parallel-Distill-Refine / Tournament voting (Phase 4)
│   │   └── adaptive.rs            # Budget-aware / uncertainty-triggered escalation
│   │
│   ├── reasoning/
│   │   ├── mod.rs
│   │   ├── step_parser.rs         # Parse <think> blocks, reasoning_content, numbered steps
│   │   ├── decomposition.rs       # Problem decomposition helpers
│   │   ├── critique.rs            # Self / independent / verifier critique builders
│   │   └── self_verification.rs   # Generate → Verify → Critique → Revise → Re-verify loop
│   │
│   ├── cache/
│   │   ├── mod.rs
│   │   └── jsonl.rs               # Content-addressed JSONL trajectory & verification cache
│   │
│   ├── data/
│   │   ├── mod.rs
│   │   ├── schemas.rs             # Normalized Problem / StepLabel / Reference types
│   │   ├── loaders.rs             # Generic JSONL loader + MATH-500, AIME, GSM8K, ProcessBench,
│   │   │                          # LiveCodeBench, PRM-labeled adapters
│   │   └── export.rs              # Export verified trajectories to RLVR / GRPO / DPO / PRM JSONL
│   │
│   ├── evaluation/
│   │   ├── mod.rs
│   │   ├── evaluator.rs           # Ground-truth answer & step evaluation
│   │   ├── arena.rs               # Verifier Arena runner over cached trajectories
│   │   ├── metrics.rs             # Accuracy, Pass@k, BoN, P/R/F1, ECE, First-Error, Efficiency
│   │   ├── robustness.rs          # Variance across seeds, prompts, perturbations
│   │   └── efficiency.rs          # Accuracy vs. compute / latency / token / cost curves
│   │
│   ├── experiments/
│   │   ├── mod.rs
│   │   ├── runner.rs              # Reproducible experiment orchestrator
│   │   ├── registry.rs            # Built-in experiment templates
│   │   └── results.rs             # Structured run summaries & manifests
│   │
│   ├── integrations/              # Optional, non-mandatory exporters
│   │   ├── mod.rs
│   │   └── tracing_export.rs      # Full JSON trace dump (optional W&B / MLflow HTTP hooks)
│   │
│   └── utils/
│       ├── mod.rs
│       ├── reproducibility.rs     # Seed management, config hashing, git commit lookup
│       └── serialization.rs       # Atomic writes, JSONL streaming helpers
│
├── sidecars/                      # Minimal optional reference sidecars (Python)
│   └── README.md                  # Spec/examples for PyTorch PRM, ORM, SymPy POST /verify servers
│
├── datasets/
│   ├── README.md
│   └── examples/
│
├── examples/                      # Runnable cargo examples
│   ├── baseline.rs
│   ├── best_of_n.rs
│   ├── verifier_arena.rs
│   ├── self_verification.rs
│   └── adaptive_compute.rs
│
├── tests/
│   ├── unit/
│   ├── integration/
│   └── fixtures/
│       └── sample_problems.jsonl
│
└── docs/
    ├── architecture.md
    ├── concepts.md
    ├── verifiers.md
    ├── search.md
    ├── test_time_compute.md
    ├── verifier_arena.md
    ├── sidecar_protocol.md
    ├── experiments.md
    ├── datasets.md
    └── contributing.md
```

---

## 7. Core Abstractions (Traits)

All core interfaces must be decoupled from any specific vendor, model, or HTTP library. Use strong typed structs/enums and `async_trait` where object safety (`Arc<dyn Trait>` / `&dyn Trait`) is needed:

```rust
#[async_trait]
pub trait Generator: Send + Sync {
    fn id(&self) -> &str;
    async fn generate(&self, req: &GenerationRequest) -> Result<Trajectory>;
    async fn generate_batch(&self, reqs: &[GenerationRequest], concurrency: usize) -> Vec<Result<Trajectory>>;
}

#[async_trait]
pub trait Verifier: Send + Sync {
    fn id(&self) -> &str;
    async fn verify(&self, problem: &Problem, trajectory: &Trajectory) -> Result<VerificationResult>;
}

#[async_trait]
pub trait SearchStrategy: Send + Sync {
    fn name(&self) -> &str;
    async fn search(
        &self,
        problem: &Problem,
        generator: &dyn Generator,
        verifier: Option<&dyn Verifier>,
        budget: &mut BudgetController,
    ) -> Result<SearchOutput>;
}

pub trait RewardAggregator: Send + Sync {
    fn aggregate(&self, step_scores: &[StepScore], outcome_score: Option<f64>) -> Option<f64>;
}

pub trait Evaluator: Send + Sync {
    fn evaluate(&self, problem: &Problem, trajectory: &Trajectory) -> EvaluationResult;
}

#[async_trait]
pub trait Sandbox: Send + Sync {
    async fn execute(&self, req: &ExecutionRequest) -> Result<ExecutionOutput>;
}

pub trait DatasetAdapter: Send + Sync {
    fn load(&self) -> Result<Vec<Problem>>;
}
```

---

## 8. Trajectory Model (Thinking vs. Output Split)

Reasoning trajectories are first-class structured records—never a single opaque string:

```text
Trajectory
    ├── id / problem_id / generator_id / seed / cache_key
    ├── reasoning_text        (Option<String> — e.g., <think>...</think> or reasoning_content)
    ├── steps[]
    │    ├── step_index
    │    ├── text
    │    ├── token_count      (Option<u32>)
    │    ├── reward           (Option<f64>)
    │    ├── verifier_scores  (Map<verifier_id, StepScore>)
    │    └── metadata         (serde_json::Value)
    │
    ├── answer_text           (final visible response)
    ├── extracted_answer      (Option<String>)
    ├── total_reward          (Option<f64>)
    ├── internal_effort       (Option<ReasoningEffort>: Low | Medium | High | Budget(u32))
    ├── compute_used
    │    ├── prompt_tokens
    │    ├── thinking_tokens
    │    ├── output_tokens
    │    ├── latency_ms
    │    └── estimated_cost_usd
    └── metadata              (serde_json::Value)
```

---

## 9. Verifier System

Every verifier returns a structured `VerificationResult`:

- `verifier_id: String`
- `verdict: Verdict` (`Correct | Incorrect | Uncertain | Error(String)`)
- `score: Option<f64>` (normalized `[0.0, 1.0]` when available)
- `confidence: Option<f64>`
- `critique: Option<String>` (structured rationale / CoT verification trace)
- `error_type: Option<String>`
- `step_scores: Vec<StepScore>` (optional per-step score, label, rationale; supports `first_error_index` for ProcessBench)
- `explanation: Option<String>`
- `verifier_compute: ComputeUsage` (verifier thinking tokens, output tokens, tool calls, latency, estimated cost)
- `metadata: serde_json::Value`

Verifier families to support:

1. **Rule-based / Exact-match Verifier** — deterministic answer extraction, normalized math/numeric equivalence, regex/format checks.
2. **GenPRM / ThinkPRM (Generative Process Reward Model)** — prompts a reasoning model to verify step-by-step via CoT critique *before* emitting a verdict (supports horizontal parallel verification and sequential verification compute scaling).
3. **Discriminative PRM (via HTTP Sidecar or optional ONNX)** — token-level or step-level scalar scoring.
4. **ORM (Outcome Reward Model)** — scores the final trajectory/outcome (via HTTP sidecar, generative prompt, or optional ONNX).
5. **LLM Judge** — independent LLM evaluating candidate solutions (with explicit bias/calibration tracking).
6. **Symbolic Verifier** — mathematical or formal verification (e.g., SymPy, Lean/proof assistant via HTTP sidecar).
7. **Tool Verifier** — external tool execution via the pluggable `Sandbox` trait (Python execution, calculators, unit-test runners, SQL sandbox, schema validators).
8. **Ensemble Verifier** — combines multiple independent verifiers (see Section 14).

### Sidecar Protocol (`POST /verify`)

Define a minimal, versioned JSON HTTP contract (`docs/sidecar_protocol.md`) so any Python PyTorch PRM, ORM, SymPy solver, or custom verifier can plug into KAHOLA cleanly without touching Rust code. Include request fields (`problem`, `trajectory`, `steps`, `options`) and response fields matching `VerificationResult`.

---

## 10. Reward Aggregation & Calibration

Support step-level, trajectory-level, and hybrid reward aggregation via the `RewardAggregator` trait:

- `mean`
- `minimum` (weakest-link step scoring)
- `weighted_mean`
- `product`
- `cumulative_reward`
- `discounted_reward` (configurable `gamma`)
- `learned` (optional external/sidecar aggregator weights)
- custom user implementations

Track calibration explicitly (temperature scaling hooks, reliability diagrams data, Expected Calibration Error / ECE, Brier score).

---

## 11. Search & Selection Engine

Every `SearchStrategy` operates solely against `Generator`, `Verifier`, and `BudgetController`.

Strategies:

- **A. Direct (Greedy / Single-shot)** — baseline (supports `ReasoningEffort` sweeps)
- **B. Best-of-N** — `N` parallel rollouts with `verifier_argmax`, `majority_vote`, and `weighted_majority`
- **C. Beam Search** — step-level branching & pruning (leveraging prefix caching when available)
- **D. DVTS (Diverse Verifier Tree Search)** — parallel diverse subtrees scored by verifier
- **E. Tree Search** — generic configurable expansion/scoring/pruning
- **F. Monte Carlo Tree Search (MCTS)** — UCT selection, expansion, simulation/rollout, backpropagation
- **G. Parallel-Distill-Refine / Tournament Voting** — synthesize or tournament-select across rollouts
- **H. Adaptive Search** — budget-aware dynamic escalation (Section 13)

Every search run must track:

- number of generations
- prompt tokens, thinking tokens, output tokens
- verifier calls & verifier tokens
- total tokens (generator + verifier)
- wall-clock latency (p50/p95/total)
- estimated cost (USD)
- maximum depth & sequential rounds
- branching factor / parallel width

---

## 12. Test-Time Compute & Trajectory Cache

### ComputeBudget & BudgetController

Make Test-Time Compute a first-class concept separating **generator vs. verifier** and **sequential vs. parallel** budgets:

- `max_tokens` (optionally split `max_thinking_tokens` / `max_output_tokens`)
- `max_candidates` (parallel width)
- `max_steps` / `max_search_depth`
- `max_sequential_rounds` (critique/revise rounds)
- `max_verifier_calls`
- `max_verifier_tokens`
- `max_latency_ms`
- `max_cost_usd`
- `concurrency_limit`

Support clean scaling experiments: **`1x`, `2x`, `4x`, `8x`, `16x` compute** (both via parallel rollouts and internal reasoning effort) and measure accuracy vs. total compute.

### Content-Addressed Trajectory Cache

Cache generated trajectories in JSONL keyed by a deterministic **SHA-256 hash** of canonical `(model_id, system_prompt, problem_prompt, generation_params, reasoning_effort, seed)`.

- **Write-once, replay-many:** enables the **Verifier Arena**, aggregation sweeps, and adaptive-policy simulations without re-running expensive generation.
- Record cache hits/misses in the experiment `manifest.json`.

---

## 13. Adaptive Compute

Support dynamic allocation rather than spending fixed compute on every problem:

- Easy problem → small compute budget (or low internal reasoning effort)
- Uncertain problem → additional candidate rollouts
- Difficult problem → deeper search / revision rounds
- High verifier disagreement → stronger verifier (e.g., escalate from Rule/ORM → GenPRM/Tool) or additional verification

Primitives to support:

- confidence thresholds
- verifier disagreement (entropy / variance / split verdicts)
- early stopping (e.g., consensus reached)
- uncertainty estimation
- dynamic budget allocation
- dynamic candidate expansion

---

## 14. Self-Verification & Critique-Revise

Provide composable primitives for:

```text
Generate → Verify → Critique → Revise → Re-verify
```

Support:

- self-critique (same generator)
- independent critique (separate model/prompt)
- verifier critique (fed directly from GenPRM / Tool verifier output)
- multi-agent / multi-perspective verification

Do **not** assume self-critique helps. The framework must let researchers compare **sequential critique-revise** against **parallel Best-of-N** at the **exact same total token budget**.

---

## 15. Multi-Verifier System (`VerifierEnsemble`)

Support composing multiple independent verifiers over the same candidate trajectory:

```text
Candidate
    ↓
Rule Verifier ──┐
GenPRM / PRM  ──┼──► VerifierEnsemble ──► Aggregate Score / Verdict / Disagreement
LLM Judge     ──┤
Tool Verifier ──┘
```

Support:

- majority voting
- weighted voting
- score averaging
- disagreement detection (split verdicts, score variance, pairwise agreement matrix)
- verifier confidence weighting

---

## 16. Tool-Augmented Verification & Sandbox Boundary

Support verification beyond purely textual reasoning:

- **Mathematics:** LLM solution → Python / SymPy → verify equivalence or numeric check
- **Coding:** LLM code → execute unit tests → verify pass/fail & stderr
- **SQL:** LLM query → isolated SQLite/sandbox DB → verify result set
- **Structured output:** LLM response → JSON Schema / format validator → verify

### Explicit Sandbox Requirement

**Never** execute LLM-generated code directly via host `sh -c`. All execution goes through the `Sandbox` trait:
- MVP: `SubprocessSandbox` with hard timeout, scrubbed environment variables, restricted working directory, stdout/stderr byte caps, and OS resource limits where available.
- Later: container/VM/remote sandbox adapters (Docker, Modal, E2B, WASM).

---

## 17. Datasets

Provide a generic `DatasetAdapter` trait supporting:

- generic JSONL
- Parquet (optional Cargo feature)
- PRM-style step-labeled datasets (binary or continuous step labels)
- **ProcessBench** (step-level error localization)
- **MATH-500** & **AIME** (competition math)
- **GSM8K** (fast smoke tests)
- **LiveCodeBench** / coding unit-test datasets (`SWE-bench Verified` later)
- custom user datasets

Normalized fields:

- `id`
- `problem`
- `solution` (optional)
- `reasoning_steps` (optional)
- `step_labels` (optional, plus `first_error_index` when available)
- `ground_truth` / `final_answer` (optional)
- `domain` / `difficulty` (optional)
- `metadata`

Do not hard-code a single benchmark.

---

## 18. Training Boundary & Dataset Export

KAHOLA does **not** reimplement PyTorch/TRL trainers in Rust. Instead, it produces high-signal verified data for downstream training in Python (`TRL`, `Open-R1`, `VeRL`, etc.):

- Export verified trajectories as clean **JSONL** (and optional Parquet) supporting:
  - **RLVR / GRPO** (problem, rollout, ground-truth/tool reward, thinking vs. output split)
  - **Preference / DPO** (chosen vs. rejected trajectories with verifier scores & critiques)
  - **PRM step-supervision** (binary labels, continuous rewards, positive/negative step pairs, class-imbalance metadata)
  - **ORM outcome-supervision** (trajectory + outcome label)

Keep the `sidecars/` docs clear on how a Python PRM/ORM trained elsewhere is served back into KAHOLA via `POST /verify`.

---

## 19. Evaluation & Metrics

KAHOLA must measure far more than final accuracy:

- **Task metrics:** Accuracy, `Pass@1`, `Pass@k`, `Best-of-N` accuracy, `Majority@N` accuracy
- **Step & trajectory metrics:** Step accuracy, Trajectory accuracy, First-error localization (ProcessBench-compatible)
- **Verifier Arena metrics:** Verifier accuracy, precision, recall, F1, false-positive rate, false-negative rate, pairwise verifier agreement/disagreement matrix
- **Calibration:** Expected Calibration Error (ECE), Brier score, confidence vs. correctness bins
- **Efficiency & scaling:** Search efficiency, tokens per solved problem, **thinking vs. output tokens**, **verifier calls & verifier tokens per solved problem**, latency (p50/p95/mean), estimated inference cost (USD)
- **Tradeoff curves:** Accuracy / compute, Accuracy / latency, Accuracy / token, Accuracy / cost

---

## 20. Built-in Research Experiments

Provide configuration templates for:

1. **Baseline generation** (single-shot + optional internal reasoning-effort sweep)
2. **Best-of-N** (random, oracle, majority vote, weighted vote)
3. **PRM-guided Best-of-N** (discriminative sidecar PRM & GenPRM)
4. **ORM-guided selection**
5. **Beam Search**
6. **DVTS**
7. **MCTS**
8. **Self-verification**
9. **Critique + refinement** (vs. compute-matched parallel Best-of-N)
10. **Multi-verifier ensemble**
11. **Adaptive test-time compute**
12. **Tool-based / RLVR verification**
13. **Compute scaling experiment** (`1x`, `2x`, `4x`, `8x`, `16x` budgets)
14. **Verifier Arena** (all verifiers compared on one cached trajectory set)

---

## 21. Experiment Result & Reproducibility Format

Every experiment writes a self-contained run directory containing:

- `config.toml` — exact config snapshot
- `manifest.json` — timestamp, git commit SHA (if available), random seed, generator/verifier IDs, dataset version/hash, cache hit/miss stats, host info
- `trajectories.jsonl` — cached trajectories
- `verifications.jsonl` — per-verifier structured results + verifier compute
- `summary.json` — structured metrics, for example:

```json
{
  "experiment": "prm_best_of_n",
  "model": "...",
  "verifier": "...",
  "dataset": "math500",
  "seed": 42,
  "compute_budget": { "max_candidates": 8, "max_tokens": 32768 },
  "num_candidates": 8,
  "accuracy": 0.0,
  "pass_at_1": 0.0,
  "pass_at_k": 0.0,
  "majority_at_n": 0.0,
  "thinking_tokens": 0,
  "output_tokens": 0,
  "verifier_calls": 0,
  "verifier_tokens": 0,
  "tokens_per_solved": 0.0,
  "latency_p50_ms": 0,
  "latency_p95_ms": 0,
  "estimated_cost_usd": 0.0,
  "ece": 0.0
}
```

Every experiment must be reproducible from its `config.toml` and `manifest.json`.

---

## 22. Observability & Optional Visualization

### Lightweight Tracing

Researchers must be able to inspect any problem run in human-readable CLI output and structured JSON:

```text
Problem [math_042]
  Candidate 1 (thinking: 412 tok, output: 185 tok)
    Step 1 → score: 0.94 [ok]
    Step 2 → score: 0.88 [ok]
    Step 3 → score: 0.31 [err: arithmetic_slip]
  Candidate 2 (thinking: 389 tok, output: 162 tok)
    Step 1 → score: 0.91 [ok]
    Step 2 → score: 0.93 [ok]
  Search decision: selected Candidate 2 (weighted_majority, verifier_agreement=0.87)
  Final answer: 42
  Ground-truth evaluation: CORRECT
```

### Optional Visualization Utilities

Support exporting data (JSON/CSV) suitable for plotting (never a mandatory runtime dependency):

- search trees
- candidate trajectories & step-level rewards
- verifier confidence & calibration (reliability diagrams)
- compute vs. accuracy scaling curves
- candidate ranking & verifier disagreement matrices

---

## 23. Model Provider & Hardware Abstraction

Support provider adapters behind the `Generator` trait:

- `vLLM` (via OpenAI-compatible HTTP)
- `SGLang` (via OpenAI-compatible HTTP — preferred for prefix/radix-cached branching)
- `Ollama`
- OpenAI-compatible endpoints
- Anthropic-compatible endpoints
- Generic HTTP endpoints
- Deterministic `MockGenerator` (for offline CI & demos)

Hardware posture:

- The Rust harness compiles and runs natively on **CPU, macOS (Apple Silicon / Intel), and Linux (x86_64 / ARM64)**.
- Do not assume CUDA exists locally. GPU execution happens behind inference/sidecar servers with graceful fallback and clear connection errors.

---

## 24. CLI

Provide a crisp `clap`-based CLI binary `kahola`:

```text
kahola run configs/experiments/best_of_n.toml
kahola generate --config configs/experiments/best_of_n.toml --out runs/math500_rollouts.jsonl
kahola arena --trajectories runs/math500_rollouts.jsonl --config configs/experiments/verifier_arena.toml
kahola search --problem "..." --strategy best_of_n --n 16
kahola evaluate --results runs/arena_results.jsonl
kahola benchmark --dataset math500 --model ... --verifier gen_prm
kahola inspect runs/latest --problem math_042
kahola export --results runs/arena_results.jsonl --format rlvr --out runs/rlvr_dataset.jsonl
```

---

## 25. Benchmarking & Research Safety

### Benchmark Abstraction

A benchmark config ties together: dataset adapter, task type, evaluator, primary/secondary metrics, generation settings, verifier set, and compute budget. Adding a new benchmark should only require a config file and (if non-standard format) a small `DatasetAdapter`.

### Scientific Rigor (Do NOT Assume)

KAHOLA is a research framework. Do **not** assume that:

- chain-of-thought or `<think>` traces are always faithful
- longer reasoning or more test-time compute always improves accuracy
- PRMs (discriminative or generative) are always reliable
- self-consistency guarantees correctness
- LLM judges are unbiased
- verifier scores represent actual correctness
- self-critique outperforms spending the same tokens on parallel sampling

Always distinguish clearly in types and serialized outputs between:

1. Observed model output (`answer_text`)
2. Model-generated explanation / rationale (`reasoning_text`, `critique`)
3. Verifier score & verdict + verifier compute (`VerificationResult`)
4. Ground-truth evaluation (`EvaluationResult`)
5. Human evaluation (optional annotation field)

Never swallow verifier errors or hide failed/timed-out rollouts.

---

## 26. Avoid These Design Mistakes

Do **NOT**:

- create a monolithic framework
- reimplement PyTorch, Hugging Face Transformers, TRL, or SymPy in Rust
- hard-code Llama, a single model, PRM800K, one dataset, or one API vendor
- make cloud APIs or external experiment trackers mandatory
- assume CUDA locally
- mix ground-truth evaluation logic into `Generator` or `Verifier`
- hide compute consumption (especially verifier compute & failed calls)
- hide verifier failures behind silent defaults
- execute raw LLM-generated code on the host shell without `Sandbox` isolation
- split into 10 crates before a single crate works cleanly end-to-end
- write `todo!()` / `unimplemented!()` placeholder stubs

---

## 27. Research-First README & Documentation

### README Sections
What is KAHOLA? · Why inference-time compute & the Rust harness + sidecar design? · Process supervision, PRM, GenPRM, ORM, Verification, Verifier Arena, Search & Adaptive TTC · How KAHOLA differs from a normal LLM inference library · Mermaid architecture diagram · Build & installation · Quickstart (offline mock demo) · Baseline, Best-of-N, PRM/GenPRM, Verifier Arena, Adaptive Compute examples · Experiment config guide · Adding a new model, verifier, HTTP sidecar, search algorithm, or benchmark · Research roadmap · Known limitations.

### Mermaid Architecture Diagram

```mermaid
flowchart TD
    Problem --> Generator
    Generator --> TrajectoryCache
    TrajectoryCache --> Verifier
    TrajectoryCache --> Search
    Verifier --> Search
    Search --> TrajectoryCache
    Search --> SelectedTrajectory
    SelectedTrajectory --> Evaluator
    Evaluator --> Results
    Evaluator --> Exporter
    BudgetController --> Generator
    BudgetController --> Verifier
    BudgetController --> Search
    Sidecar["Python Sidecar (PRM / ORM / SymPy)"] -. HTTP /verify .-> Verifier
```

### Documentation Files (`docs/`)
`architecture.md`, `concepts.md`, `verifiers.md`, `search.md`, `test_time_compute.md`, `verifier_arena.md`, `sidecar_protocol.md`, `experiments.md`, `datasets.md`, `contributing.md` (created progressively as features land).

---

## 28. Testing & Quality Requirements

- **Unit tests:** trajectory (`<think>` parsing & token split), candidate, step parser, reward aggregation, calibration/ECE, rule verifier, ensemble disagreement, budget controller, cache key hashing, evaluation metrics.
- **Integration tests:** `generator → cache → verifier`, `generator → Best-of-N`, `Verifier Arena` replay over cached trajectories, `OpenAiCompatGenerator` & `HttpSidecarVerifier` tested via **`wiremock`**, `adaptive compute` escalation, `SubprocessSandbox` timeout/isolation.
- All tests must run **100% offline** with zero model downloads or API keys.
- **Quality:** `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, strong types, doc comments on public APIs, meaningful `thiserror` variants, no `unwrap()` in library paths.

---

## 29. Phased Implementation (Full Vision, Incremental Delivery)

Do not try to implement every advanced algorithm before validating the core abstractions. Build in clean, working phases — no `todo!()` placeholders:

1. **Phase 1 — Core + Cache + Offline MVP (Start Here)**
   - Single Cargo crate with `core/` types, traits, `BudgetController`, `error.rs`, `config.rs`
   - `MockGenerator`, `RuleVerifier`, `Direct`, `BestOfN` (argmax + majority + weighted vote)
   - Content-addressed JSONL trajectory cache + `manifest.json` reproducibility metadata
   - Basic `Verifier Arena` replay runner & CLI demo + offline unit/integration tests
2. **Phase 2 — Real Model Backends & Modern Verifiers**
   - `OpenAiCompatGenerator` (vLLM, SGLang, Ollama, hosted APIs) with bounded concurrency and `<think>` / `reasoning_content` parsing
   - `GenPrmVerifier` & `LlmJudgeVerifier` (tracked verifier compute)
   - `HttpSidecarVerifier` + `docs/sidecar_protocol.md` (reference contract for Python PRM/ORM/SymPy servers)
   - `wiremock` integration tests
3. **Phase 3 — Full Metrics, Critique-Revise, Adaptive & Sandbox**
   - Full `evaluation/` metrics: Pass@k, ProcessBench first-error localization, P/R/F1, ECE/Brier, disagreement matrix, efficiency curves
   - `CritiqueRevise` / self-verification loop (compute-matched comparison vs. Best-of-N)
   - `Adaptive` search strategy & `VerifierEnsemble`
   - `Sandbox` trait + resource-limited `SubprocessSandbox` + `ToolVerifier`
   - `kahola export` for RLVR / GRPO / DPO / PRM JSONL datasets
4. **Phase 4 — Advanced Search & Scaling**
   - `Beam Search`, `DVTS`, `Tree Search`, `MCTS`, `Parallel-Distill-Refine` / Tournament voting
   - `AnthropicCompat` & generic HTTP adapters; `1x–16x` compute scaling templates
   - Visualization data exports & complete `docs/` suite
5. **Phase 5 — Optional Extensions (After Real Arena Results)**
   - Feature-gated `parquet` (Arrow/Parquet) and `onnx` (`ort` local classifiers)
   - Container/remote sandboxes (Docker, Modal, E2B, WASM)
   - Split into Cargo workspace if build times or feature isolation warrant it

---

## 30. Future Research Extensions

Keep the architecture capable of supporting (without implementing upfront):

- speculative reasoning
- latent reasoning
- hidden-state verification (via sidecar)
- reasoning model comparisons (internal vs. external TTC)
- test-time reinforcement learning (TTRL)
- reinforcement learning with verifiers (RLVR)
- verifier-guided generation
- process supervision & preference optimization
- reward hacking & reward-model gaming detection
- verifier exploitation & adversarial reasoning
- uncertainty estimation & selective prediction
- confidence-based stopping
- parallel & distributed search
- asynchronous batched inference
- multi-agent search
- tool-use planning, agentic reasoning & long-horizon planning

---

## 31. Scientific Output (Questions KAHOLA Must Answer)

These should be first-class experiment types:

- *"Does additional inference-time compute improve accuracy?"*
- *"How much compute is required for a given accuracy?"*
- *"When should compute go into internal thinking vs. parallel rollouts?"*
- *"Does a PRM actually identify correct reasoning steps?"*
- *"Does a GenPRM/ThinkPRM outperform a discriminative PRM or ORM on a given task?"*
- *"When does Best-of-N stop helping?"*
- *"When does MCTS or DVTS outperform Best-of-N?"*
- *"Can adaptive compute achieve the same accuracy at lower cost?"*
- *"How reliable and well-calibrated are LLM judges?"*
- *"When do verifiers disagree—and does disagreement predict errors?"*
- *"Can models exploit their verifiers?"*
- *"Does self-critique outperform spending the same tokens on parallel sampling?"*
- *"Does process supervision improve out-of-domain generalization?"*
- *"How does verification quality affect search quality?"*

---

## 32. Final Implementation Instruction

When bootstrapping KAHOLA:

1. Create the single-crate Rust package structure for **Phase 1**.
2. Implement core types, traits, `BudgetController`, and JSONL trajectory cache.
3. Implement the offline MVP (`MockGenerator`, `RuleVerifier`, `Direct`, `BestOfN`, basic `Verifier Arena` comparing at least two verifiers against `tests/fixtures/sample_problems.jsonl`).
4. Add unit and integration tests and verify `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, and `cargo test` pass cleanly.
5. Run one end-to-end CLI experiment and confirm `manifest.json`, `trajectories.jsonl`, `verifications.jsonl`, and `summary.json` are generated accurately.
6. Progressively implement Phases 2–5 only after validating Phase 1.

At the end of bootstrapping, provide:

1. Repository tree
2. Architecture explanation (including the Rust/sidecar boundary)
3. Build & installation instructions
4. MVP usage example
5. Example experiment (`Verifier Arena` + `Best-of-N`)
6. Test instructions
7. Research roadmap
8. Known limitations
