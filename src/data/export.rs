use crate::core::{EvaluationResult, Problem, Trajectory, VerificationResult};
use crate::error::Result;
use crate::utils::serialization::write_jsonl;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExportFormat {
    Rlvr,
}

/// Verified rollout record ready for downstream RLVR / GRPO / SFT training in Python
/// (e.g. TRL, Open-R1, VeRL).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RlvrRecord {
    pub problem_id: String,
    pub prompt: String,
    pub trajectory_id: String,
    pub reasoning_text: Option<String>,
    pub answer_text: String,
    pub extracted_answer: Option<String>,
    pub ground_truth: Option<String>,
    pub reward: f64,
    pub correct: bool,
    pub thinking_tokens: u64,
    pub output_tokens: u64,
    pub verifier_scores: HashMap<String, Option<f64>>,
}

/// Export trajectories paired with ground-truth evaluations and optional verifier
/// scores as RLVR-ready JSONL.
pub fn export_rlvr_jsonl(
    out_path: &Path,
    problems: &[Problem],
    trajectories: &[Trajectory],
    evaluations: &[EvaluationResult],
    verifications: &[VerificationResult],
) -> Result<usize> {
    let prob_map: HashMap<&str, &Problem> = problems.iter().map(|p| (p.id.as_str(), p)).collect();
    let eval_map: HashMap<&str, &EvaluationResult> = evaluations
        .iter()
        .map(|e| (e.trajectory_id.as_str(), e))
        .collect();
    let mut ver_map: HashMap<&str, HashMap<String, Option<f64>>> = HashMap::new();
    for v in verifications {
        ver_map
            .entry(v.trajectory_id.as_str())
            .or_default()
            .insert(v.verifier_id.clone(), v.score);
    }

    let mut records = Vec::new();
    for traj in trajectories {
        let Some(problem) = prob_map.get(traj.problem_id.as_str()) else {
            continue;
        };
        let Some(eval) = eval_map.get(traj.id.as_str()) else {
            continue;
        };
        records.push(RlvrRecord {
            problem_id: problem.id.clone(),
            prompt: problem.prompt.clone(),
            trajectory_id: traj.id.clone(),
            reasoning_text: traj.reasoning_text.clone(),
            answer_text: traj.answer_text.clone(),
            extracted_answer: traj.extracted_answer.clone(),
            ground_truth: problem.ground_truth.clone(),
            reward: if eval.correct { 1.0 } else { 0.0 },
            correct: eval.correct,
            thinking_tokens: traj.compute_used.thinking_tokens,
            output_tokens: traj.compute_used.output_tokens,
            verifier_scores: ver_map.remove(traj.id.as_str()).unwrap_or_default(),
        });
    }

    write_jsonl(out_path, &records)?;
    Ok(records.len())
}
