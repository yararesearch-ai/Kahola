> **KAHOLA = an open research harness for reasoning, verification, search, and test-time compute — with PRMs as one component.**

That lets you experiment with **PRMs, outcome reward models, verifiers, LLM judges, self-verification, best-of-N, beam search, MCTS, tree search, adaptive compute, process supervision, tool-augmented reasoning, and reasoning traces** without redesigning the framework every time.

Below is the updated master prompt I would give Antigravity.

---

# 🚀 KAHOLA 2.0 — Master Prompt for Antigravity

```text
You are an expert AI Research Engineer, ML Systems Architect, and Open-Source Framework Engineer.

I want you to bootstrap a complete, production-quality, research-grade open-source repository named:

KAHOLA

Full name:

KAHOLA — Reasoning, Verification & Test-Time Compute Research Harness

KAHOLA is part of the YARA Research initiative.

The purpose of KAHOLA is NOT simply to implement Process Reward Models (PRMs).

Instead, KAHOLA should provide a modular research framework for studying:

1. LLM reasoning
2. Process supervision
3. Process Reward Models (PRMs)
4. Outcome Reward Models (ORMs)
5. LLM-based verifiers
6. Self-verification
7. Critique and refinement
8. Search over reasoning trajectories
9. Best-of-N
10. Beam Search
11. Tree Search
12. Monte Carlo Tree Search (MCTS)
13. Test-Time Compute (TTC)
14. Adaptive / budget-aware inference
15. Step-level and trajectory-level scoring
16. Tool-augmented reasoning
17. Reasoning trace evaluation
18. Verifier calibration and reliability
19. Evaluation of reasoning robustness
20. Research into scaling inference-time compute

The framework should allow researchers to plug different generators, verifiers, search algorithms, reward models, datasets and compute budgets together without modifying the core architecture.

==================================================
1. CORE RESEARCH THESIS
==================================================

KAHOLA should investigate the following fundamental question:

"Given a problem, how can additional inference-time computation, verification, search, and feedback be used to improve the probability that an LLM produces a correct answer?"

Represent the problem as:

Problem
   ↓
Generator
   ↓
Candidate Reasoning Trajectories
   ↓
Verifier / Reward Model
   ↓
Search / Selection / Refinement
   ↓
Final Answer
   ↓
Evaluation

The framework must support experiments comparing:

A. Direct generation
B. Best-of-N
C. Beam Search
D. Step-wise verification
E. PRM-guided search
F. ORM-guided selection
G. Critique → revise
H. Generate → verify → regenerate
I. Tree Search
J. MCTS
K. Adaptive test-time compute
L. Multi-verifier consensus
M. Tool-assisted reasoning
N. Hybrid search + verification

The research objective is to measure whether additional inference-time computation actually improves:

- accuracy
- reasoning reliability
- robustness
- calibration
- efficiency
- cost
- latency
- compute utilization

==================================================
2. IMPORTANT ARCHITECTURAL PRINCIPLE
==================================================

DO NOT make ProcessRewardModel the center of the architecture.

PRM must be one implementation of a generic Verifier interface.

The abstraction should look like:

Generator
    ↓
Candidate
    ↓
Verifier
    ├── PRM
    ├── ORM
    ├── LLM Judge
    ├── Rule-based verifier
    ├── Unit-test verifier
    ├── Symbolic verifier
    ├── Tool-based verifier
    ├── Ensemble verifier
    └── Hybrid verifier

Verifier
    ↓
Search Strategy
    ├── Greedy
    ├── Best-of-N
    ├── Beam
    ├── Tree Search
    ├── MCTS
    └── Adaptive Search

Search
    ↓
Selected trajectory
    ↓
Final Answer
    ↓
Evaluator
```

Every major component must have a clean interface so that researchers can replace implementations without rewriting the rest of the framework.

==================================================
3. DESIGN PRINCIPLES
==================================================

Follow these principles:

- Research-first
- Modular
- Reproducible
- Model-agnostic
- Provider-agnostic
- Dataset-agnostic
- Hardware-aware
- Experiment-driven
- Extensible
- Type-safe
- Minimal unnecessary dependencies
- Excellent documentation
- Deterministic where possible
- Explicit experiment configuration
- Clear separation between research code and infrastructure

Avoid building a giant framework.

KAHOLA should remain lightweight.

==================================================
4. TECH STACK
==================================================

Primary language:

Python >= 3.11

Core:

- PyTorch
- Hugging Face Transformers
- Hugging Face Datasets
- TRL where useful
- Accelerate
- Safetensors

Configuration:

- Pydantic v2
- YAML

CLI:

- Typer

Logging:

- standard logging OR Loguru

Testing:

- Pytest

Experiment tracking:

Design an abstraction that can support:

- MLflow
- Weights & Biases
- local JSON/JSONL logging

Do not hard-depend on an external experiment tracker.

Data:

- JSONL
- Hugging Face Datasets
- Parquet where useful

Optional integrations:

- vLLM
- Ollama
- OpenAI-compatible APIs
- Anthropic-compatible APIs
- local Hugging Face models

Do not make cloud APIs mandatory.

==================================================
5. PYTHON PACKAGE ARCHITECTURE
==================================================

Create the following structure:

kahola/
│
├── pyproject.toml
├── README.md
├── LICENSE
├── CONTRIBUTING.md
├── CHANGELOG.md
├── .gitignore
├── Makefile
│
├── configs/
│   ├── default.yaml
│   ├── experiments/
│   │   ├── baseline.yaml
│   │   ├── best_of_n.yaml
│   │   ├── prm_search.yaml
│   │   ├── beam_search.yaml
│   │   ├── mcts.yaml
│   │   └── adaptive_compute.yaml
│   │
│   └── models/
│       └── local.yaml
│
├── kahola/
│   │
│   ├── __init__.py
│   │
│   ├── core/
│   │   ├── __init__.py
│   │   ├── types.py
│   │   ├── candidate.py
│   │   ├── trajectory.py
│   │   ├── interfaces.py
│   │   └── budget.py
│   │
│   ├── generation/
│   │   ├── __init__.py
│   │   ├── base.py
│   │   ├── transformers.py
│   │   ├── vllm.py
│   │   ├── ollama.py
│   │   └── openai_compatible.py
│   │
│   ├── verification/
│   │   ├── __init__.py
│   │   ├── base.py
│   │   ├── prm.py
│   │   ├── orm.py
│   │   ├── llm_judge.py
│   │   ├── rule_based.py
│   │   ├── symbolic.py
│   │   ├── tool_verifier.py
│   │   └── ensemble.py
│   │
│   ├── rewards/
│   │   ├── __init__.py
│   │   ├── process_reward.py
│   │   ├── outcome_reward.py
│   │   ├── calibration.py
│   │   └── aggregation.py
│   │
│   ├── search/
│   │   ├── __init__.py
│   │   ├── base.py
│   │   ├── greedy.py
│   │   ├── best_of_n.py
│   │   ├── beam.py
│   │   ├── tree.py
│   │   ├── mcts.py
│   │   └── adaptive.py
│   │
│   ├── reasoning/
│   │   ├── __init__.py
│   │   ├── decomposition.py
│   │   ├── step_parser.py
│   │   ├── critique.py
│   │   ├── refinement.py
│   │   └── self_verification.py
│   │
│   ├── training/
│   │   ├── __init__.py
│   │   ├── prm_trainer.py
│   │   ├── orm_trainer.py
│   │   ├── preference_trainer.py
│   │   └── data_collator.py
│   │
│   ├── data/
│   │   ├── __init__.py
│   │   ├── loaders.py
│   │   ├── schemas.py
│   │   ├── parser.py
│   │   └── transforms.py
│   │
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── evaluator.py
│   │   ├── metrics.py
│   │   ├── calibration.py
│   │   ├── robustness.py
│   │   └── efficiency.py
│   │
│   ├── experiments/
│   │   ├── __init__.py
│   │   ├── runner.py
│   │   ├── registry.py
│   │   └── results.py
│   │
│   ├── integrations/
│   │   ├── __init__.py
│   │   ├── wandb.py
│   │   ├── mlflow.py
│   │   └── tracing.py
│   │
│   └── utils/
│       ├── __init__.py
│       ├── logging.py
│       ├── reproducibility.py
│       └── serialization.py
│
├── datasets/
│   ├── README.md
│   └── examples/
│
├── examples/
│   ├── baseline.py
│   ├── best_of_n.py
│   ├── prm_search.py
│   ├── beam_search.py
│   ├── mcts.py
│   ├── self_verification.py
│   └── adaptive_compute.py
│
├── scripts/
│   ├── train_prm.py
│   ├── train_orm.py
│   ├── evaluate.py
│   ├── run_search.py
│   └── run_experiment.py
│
└── tests/
    ├── unit/
    ├── integration/
    └── fixtures/
```

==================================================
6. CORE ABSTRACTIONS
==================================================

Implement strong typed interfaces.

The most important interfaces are:

Generator

Verifier

RewardModel

SearchStrategy

Evaluator

Experiment

BudgetController

Trajectory

Candidate

Each interface should be independently replaceable.

For example:

class Generator(Protocol):
    generate(...)
    
class Verifier(Protocol):
    verify(...)
    
class SearchStrategy(Protocol):
    search(...)
    
class Evaluator(Protocol):
    evaluate(...)

Avoid coupling these interfaces to Hugging Face.

==================================================
7. TRAJECTORY MODEL
==================================================

Create a first-class reasoning trajectory abstraction.

Example:

Trajectory
    ├── problem
    ├── steps[]
    │    ├── text
    │    ├── token_ids
    │    ├── step_index
    │    ├── reward
    │    ├── verifier_scores
    │    └── metadata
    │
    ├── final_answer
    ├── total_reward
    ├── compute_used
    ├── latency
    └── metadata

This is fundamental.

The framework should not treat reasoning as simply one long string.

==================================================
8. VERIFIER SYSTEM
==================================================

Implement a generic Verifier interface.

A verifier should return structured results:

VerificationResult

containing:

- score
- confidence
- label
- error_type
- step_scores
- explanation
- metadata

Implement:

1. Process Reward Model
2. Outcome Reward Model
3. LLM Judge
4. Rule-based verifier
5. Symbolic verifier
6. Tool verifier
7. Ensemble verifier

PRM:

Implement token-level or step-level scoring.

ORM:

Score the final trajectory/outcome.

LLM Judge:

Allow another LLM to evaluate a candidate.

Rule verifier:

Support deterministic checks.

Symbolic verifier:

Provide an interface for mathematical or formal verification.

Tool verifier:

Allow verification through external tools such as:

- Python execution
- calculators
- test runners
- domain APIs

Keep tool execution sandboxable.

==================================================
9. REWARD MODEL ABSTRACTION
==================================================

Support:

Process Reward Models

Outcome Reward Models

Hybrid Reward Models

Reward aggregation

Step-level rewards

Trajectory-level rewards

Implement aggregation strategies:

- mean
- minimum
- weighted mean
- product
- cumulative reward
- discounted reward
- learned aggregation

Allow custom aggregation strategies.

==================================================
10. SEARCH ENGINE
==================================================

Create a generic SearchStrategy interface.

Implement:

A. Greedy Search

B. Best-of-N

C. Beam Search

D. Tree Search

E. Monte Carlo Tree Search

F. Adaptive Search

Each search algorithm must operate against the generic Generator and Verifier interfaces.

Example:

search(
    problem,
    generator,
    verifier,
    budget
)

The search engine must track:

- number of generations
- tokens generated
- verifier calls
- total tokens
- latency
- estimated cost
- maximum depth
- branching factor

==================================================
11. TEST-TIME COMPUTE
==================================================

Make Test-Time Compute a first-class concept.

Create:

ComputeBudget

containing:

- max_tokens
- max_candidates
- max_steps
- max_verifier_calls
- max_latency
- max_cost
- max_search_depth

Implement:

BudgetController

The system must support experiments such as:

1x compute
2x compute
4x compute
8x compute
16x compute

and measure accuracy versus compute.

This should enable research into:

"Does more inference-time compute actually improve reasoning?"

==================================================
12. ADAPTIVE COMPUTE
==================================================

Implement an adaptive inference mechanism.

Instead of always allocating the same amount of compute:

Easy problem
→ small compute budget

Uncertain problem
→ additional candidates

Difficult problem
→ deeper search

High verifier disagreement
→ additional verification

The system should support:

- confidence thresholds
- verifier disagreement
- early stopping
- uncertainty
- budget allocation
- dynamic candidate expansion

==================================================
13. SELF-VERIFICATION
==================================================

Implement research primitives for:

Generate
→ Verify
→ Critique
→ Revise
→ Re-verify

Support:

- self-critique
- independent critique
- verifier critique
- multi-agent verification

Do not assume self-critique is reliable.

The framework must allow experiments that measure whether critique actually improves correctness.

==================================================
14. MULTI-VERIFIER SYSTEM
==================================================

Support multiple independent verifiers.

Example:

Candidate
    ↓
PRM
    ↓
LLM Judge
    ↓
Rule Verifier
    ↓
Python Verifier
    ↓
Ensemble

Implement:

VerifierEnsemble

Support:

- voting
- weighted voting
- score averaging
- disagreement detection
- verifier confidence

==================================================
15. TOOL-AUGMENTED VERIFICATION
==================================================

Create a generic tool verifier interface.

Examples:

Mathematics:

LLM solution
→ Python/SymPy
→ verify result

Coding:

LLM code
→ execute tests
→ verify

SQL:

LLM query
→ database sandbox
→ verify

Structured output:

LLM response
→ schema validator
→ verify

This should allow KAHOLA to study verification beyond purely textual reasoning.

==================================================
16. DATASETS
==================================================

Design dataset adapters.

Initial supported formats:

- generic JSONL
- Hugging Face Dataset
- PRM-style step-labelled data
- MATH-style reasoning
- GSM-style mathematical problems
- coding problems
- custom user datasets

Do not hard-code a single benchmark.

Create:

DatasetAdapter

with:

load()
parse()
normalize()
split()

Support datasets containing:

problem

solution

reasoning_steps

step_labels

final_answer

metadata

==================================================
17. TRAINING
==================================================

Implement PRM training.

Support:

- binary step labels
- continuous rewards
- positive/negative step supervision
- class imbalance
- weighted losses

Implement ORM training.

Create a generic Trainer interface.

Avoid building a replacement for Hugging Face Trainer unless required.

Use existing libraries wherever practical.

==================================================
18. EVALUATION
==================================================

KAHOLA must measure more than final accuracy.

Implement metrics for:

Accuracy

Pass@1

Pass@k

Best-of-N accuracy

Step accuracy

Trajectory accuracy

Verifier accuracy

Verifier precision

Verifier recall

Calibration

Expected Calibration Error

Confidence vs correctness

Search efficiency

Tokens per solved problem

Verifier calls per solved problem

Latency

Estimated inference cost

Accuracy / compute tradeoff

Accuracy / latency tradeoff

Accuracy / token tradeoff

==================================================
19. RESEARCH EXPERIMENTS
==================================================

Provide built-in experiment templates.

Experiment 1:

Baseline generation

Experiment 2:

Best-of-N

Experiment 3:

PRM-guided Best-of-N

Experiment 4:

ORM-guided Best-of-N

Experiment 5:

Beam Search

Experiment 6:

MCTS

Experiment 7:

Self-verification

Experiment 8:

Critique + refinement

Experiment 9:

Multi-verifier ensemble

Experiment 10:

Adaptive test-time compute

Experiment 11:

Tool-based verification

Experiment 12:

Compute scaling experiment

The output should produce structured experiment results.

==================================================
20. EXPERIMENT RESULT FORMAT
==================================================

Every experiment should produce something similar to:

{
    "experiment": "prm_best_of_n",
    "model": "...",
    "dataset": "...",
    "compute_budget": ...,
    "num_candidates": ...,
    "accuracy": ...,
    "pass_at_1": ...,
    "pass_at_k": ...,
    "tokens_generated": ...,
    "verifier_calls": ...,
    "latency_ms": ...,
    "estimated_cost": ...
}

Results must be reproducible.

==================================================
21. REPRODUCIBILITY
==================================================

Implement:

- random seeds
- deterministic settings where possible
- experiment configuration snapshots
- model configuration snapshots
- dataset version information
- git commit information where available

Every experiment should be reproducible from its configuration.

==================================================
22. OBSERVABILITY
==================================================

Implement lightweight tracing.

A researcher should be able to inspect:

Problem

Candidate 1
    Step 1 → score
    Step 2 → score
    Step 3 → score

Candidate 2
    Step 1 → score
    Step 2 → score

Search decision

Selected trajectory

Final answer

Evaluation result

This should be exportable as JSON.

==================================================
23. RESEARCH VISUALIZATION
==================================================

Create optional utilities to visualize:

- search trees
- candidate trajectories
- step-level rewards
- verifier confidence
- compute vs accuracy
- candidate ranking
- verifier disagreement

Do not make visualization a mandatory dependency.

==================================================
24. MODEL PROVIDER ABSTRACTION
==================================================

KAHOLA must NOT assume one model vendor.

Support adapters for:

Local Hugging Face models

vLLM

Ollama

OpenAI-compatible endpoints

Generic HTTP endpoints

The generator interface should hide provider-specific details.

==================================================
25. HARDWARE
==================================================

The framework should work on:

CPU

Apple Silicon

CUDA GPUs

Multi-GPU where supported

Do not assume CUDA.

Provide graceful degradation.

==================================================
26. CLI
==================================================

Provide commands such as:

kahola train-prm

kahola train-orm

kahola evaluate

kahola search

kahola experiment

kahola benchmark

kahola inspect

Examples:

kahola experiment configs/experiments/best_of_n.yaml

kahola search \
    --problem "..." \
    --strategy best_of_n \
    --n 16

kahola evaluate \
    --dataset gsm8k \
    --model ... \
    --verifier prm

==================================================
27. RESEARCH NOTEBOOKS
==================================================

Create:

notebooks/

01_baseline.ipynb

02_best_of_n.ipynb

03_prm.ipynb

04_verifier_comparison.ipynb

05_mcts.ipynb

06_adaptive_compute.ipynb

07_compute_scaling.ipynb

These should demonstrate the research workflow.

==================================================
28. BENCHMARKING
==================================================

Create a benchmark abstraction.

A benchmark should define:

- dataset
- task type
- evaluator
- metric
- generation settings
- verifier
- compute budget

The framework should make it easy to add new benchmarks.

==================================================
29. RESEARCH SAFETY / SCIENTIFIC RIGOR
==================================================

KAHOLA is a research framework.

Do NOT assume that:

- chain-of-thought is always truthful
- longer reasoning is always better
- PRMs are always reliable
- self-consistency guarantees correctness
- LLM judges are unbiased
- verifier scores represent actual correctness
- additional compute always improves performance

The framework must make these assumptions experimentally testable.

Clearly distinguish:

Observed result

Model-generated explanation

Verifier score

Ground-truth evaluation

Human evaluation

==================================================
30. AVOID THESE DESIGN MISTAKES
==================================================

Do NOT:

- create a monolithic framework
- hard-code Llama
- hard-code PRM800K
- hard-code one dataset
- hard-code one API provider
- make cloud APIs mandatory
- assume CUDA
- make experiment tracking mandatory
- couple search directly to Transformers
- mix evaluation logic with model inference
- hide compute consumption
- hide verifier failures

Keep interfaces clean.

==================================================
31. RESEARCH-FIRST README
==================================================

The README should explain:

What is KAHOLA?

Why does inference-time compute matter?

What is process supervision?

What is a PRM?

What is an ORM?

What is verification?

What is search?

What is adaptive test-time compute?

How does KAHOLA differ from a normal LLM inference library?

Architecture diagram

Installation

Quickstart

Baseline example

Best-of-N example

PRM example

MCTS example

Adaptive compute example

Experiment configuration

Adding a new model

Adding a new verifier

Adding a new search algorithm

Adding a new benchmark

Research roadmap

==================================================
32. ARCHITECTURE DIAGRAM
==================================================

Include a Mermaid architecture diagram in README:

flowchart TD

    Problem --> Generator

    Generator --> Candidates

    Candidates --> Verifier

    Verifier --> Search

    Search --> Candidates

    Search --> SelectedTrajectory

    SelectedTrajectory --> Evaluator

    Evaluator --> Results

    BudgetController --> Generator
    BudgetController --> Verifier
    BudgetController --> Search

==================================================
33. TESTING
==================================================

Create comprehensive tests.

Unit tests:

- trajectory
- candidate
- parser
- verifier
- reward aggregation
- search
- budget controller
- evaluation metrics

Integration tests:

- generator → verifier
- generator → search
- PRM → search
- MCTS → verifier
- adaptive compute

Use mocked models wherever possible.

Tests must run without downloading large models.

==================================================
34. QUALITY REQUIREMENTS
==================================================

Use:

- strong type hints
- dataclasses or Pydantic models where appropriate
- clean interfaces
- meaningful exceptions
- docstrings
- modular code
- lint-friendly code
- formatting
- static type checking

Prefer:

Ruff

Pytest

MyPy or Pyright

==================================================
35. DOCUMENTATION
==================================================

Create documentation explaining the conceptual architecture.

Include:

docs/

architecture.md

concepts.md

verifiers.md

search.md

test_time_compute.md

experiments.md

datasets.md

contributing.md

==================================================
36. IMPLEMENTATION REQUIREMENT
==================================================

This is NOT a mock repository.

Generate functional code.

Do not use placeholder implementations such as:

pass

TODO

"implementation goes here"

unless absolutely unavoidable for an external integration.

All core algorithms must have working implementations.

However, external model providers may use clean adapters where credentials/configuration are required.

==================================================
37. PHASED IMPLEMENTATION
==================================================

Build the project in phases.

PHASE 1

Core abstractions:

- Candidate
- Trajectory
- Generator
- Verifier
- SearchStrategy
- Evaluator
- ComputeBudget

PHASE 2

Baseline generation

PHASE 3

Best-of-N

PHASE 4

PRM

PHASE 5

ORM

PHASE 6

Beam Search

PHASE 7

Tree Search

PHASE 8

MCTS

PHASE 9

Self-verification

PHASE 10

Adaptive compute

PHASE 11

Tool verification

PHASE 12

Experiment framework

PHASE 13

Benchmarking

PHASE 14

Documentation

PHASE 15

Testing and packaging

Do not attempt to make every advanced feature production-grade before validating the core abstractions.

==================================================
38. MVP
==================================================

The initial working MVP must support:

Problem

→ Generator

→ N candidates

→ Verifier

→ Best candidate

→ Evaluator

→ Metrics

The MVP should demonstrate:

Baseline

vs

Best-of-N

vs

Verifier-guided Best-of-N

using a small publicly available reasoning dataset or synthetic dataset.

The framework must run locally without requiring proprietary APIs.

==================================================
39. FUTURE RESEARCH EXTENSIONS
==================================================

Design the architecture so that future research can add:

- speculative reasoning
- latent reasoning
- hidden-state verification
- reasoning model comparison
- test-time reinforcement learning
- reinforcement learning with verifiers
- verifier-guided generation
- process supervision
- preference optimization
- reward hacking detection
- reward model gaming
- verifier exploitation
- adversarial reasoning
- uncertainty estimation
- selective prediction
- confidence-based stopping
- parallel search
- distributed search
- asynchronous inference
- multi-agent search
- tool-use planning
- agentic reasoning
- long-horizon planning

Do not implement all of these now.

Make the architecture capable of supporting them.

==================================================
40. SCIENTIFIC OUTPUT
==================================================

KAHOLA should eventually allow researchers to answer questions such as:

"Does additional inference-time compute improve accuracy?"

"How much compute is required for a given accuracy?"

"Does a PRM actually identify correct reasoning steps?"

"Does an ORM outperform a PRM for a particular task?"

"When does Best-of-N stop helping?"

"When does MCTS outperform Best-of-N?"

"Can adaptive compute achieve the same accuracy at lower cost?"

"How reliable are LLM judges?"

"When do verifiers disagree?"

"Can models exploit their verifiers?"

"Does process supervision improve generalization?"

"How does verification quality affect search quality?"

These questions should be first-class experiment types.

==================================================
41. FINAL IMPLEMENTATION INSTRUCTION
==================================================

Start by creating the complete repository.

Before implementing advanced algorithms:

1. Create the package structure.
2. Implement the core abstractions.
3. Implement the MVP.
4. Add tests.
5. Add one end-to-end experiment.
6. Verify the experiment works.
7. Then progressively add advanced search and verification algorithms.

Do not create thousands of lines of unnecessary code.

Prioritize:

Correctness

Clarity

Extensibility

Reproducibility

Scientific usefulness

KAHOLA should feel like a serious research framework rather than another generic LLM wrapper.

At the end, provide:

1. Repository tree
2. Architecture explanation
3. Installation instructions
4. MVP usage example
5. Example experiment
6. Test instructions
7. Research roadmap
8. Known limitations
```

### One important change I would make beyond the prompt

I would **not** position KAHOLA as another "PRM framework."

The research landscape has moved toward a broader question:

**How should an inference-time reasoning system spend computation?**

That gives you a much stronger conceptual model:

```text
                    KAHOLA
                       │
          ┌────────────┴────────────┐
          │                         │
      GENERATION                 VERIFICATION
          │                         │
   ┌──────┼──────┐        ┌─────────┼─────────┐
   │      │      │        │         │         │
  LLM   Agent   Tool     PRM       ORM     LLM Judge
   │
   └──────────┬──────────┘
              │
          CANDIDATES
              │
              ▼
        ┌─────────────┐
        │    SEARCH   │
        ├─────────────┤
        │ Best-of-N   │
        │ Beam        │
        │ Tree        │
        │ MCTS        │
        │ Adaptive    │
        └──────┬──────┘
               │
               ▼
        COMPUTE BUDGET
               │
               ▼
          FINAL ANSWER
               │
               ▼
           EVALUATION
```


One thing I would deliberately add later is a **"Verifier Arena"**: given the same set of generated trajectories, KAHOLA could pit PRMs, ORMs, LLM judges, symbolic verifiers and tool-based verifiers against ground truth and measure which verifiers actually select correct reasoning. That could become one of the more interesting research components of the project.