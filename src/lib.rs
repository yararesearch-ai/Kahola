//! KAHOLA — Reasoning, Verification & Test-Time Compute Research Harness.
//!
//! Phases 1–4 provide core typed abstractions, deterministic trajectory caching,
//! `MockGenerator` and `OpenAiCompatGenerator`, ground-truth-free verifiers
//! (`RuleFormat`, `RuleConsistency`, `StepArithmetic`, `GenPrm`, `HttpSidecar`,
//! `ToolVerifier` via `SubprocessSandbox`, and `VerifierEnsemble`), search
//! strategies (`Direct`, `BestOfN`, `CritiqueRevise`, `Adaptive`, `BeamSearch`,
//! `Dvts`, `Mcts`, and `ParallelDistillRefine`), the `Verifier Arena` runner,
//! calibration/evaluation metrics, and RLVR JSONL export.

pub mod cache;
pub mod config;
pub mod core;
pub mod data;
pub mod error;
pub mod evaluation;
pub mod experiments;
pub mod generation;
pub mod reasoning;
pub mod rewards;
pub mod sandbox;
pub mod search;
pub mod utils;
pub mod verification;

pub use error::{KaholaError, Result};
