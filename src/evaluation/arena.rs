use crate::config::SelectionMode;
use crate::core::{
    Candidate, EvaluationResult, Evaluator, Problem, Trajectory, Verdict, VerificationResult,
    Verifier,
};
use crate::error::Result;
use crate::evaluation::metrics::{pass_at_k, VerifierMetrics};
use crate::search::best_of_n::select_candidate;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

/// Summary row for one verifier evaluated inside the Verifier Arena.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VerifierArenaRow {
    pub verifier_id: String,
    pub best_of_n_accuracy: f64,
    pub weighted_majority_accuracy: f64,
    pub metrics: VerifierMetrics,
}

/// Complete report emitted by `run_verifier_arena`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArenaReport {
    pub num_problems: usize,
    pub num_trajectories: usize,
    pub oracle_pass_at_n: f64,
    pub baseline_pass_at_1: f64,
    pub majority_vote_accuracy: f64,
    pub total_thinking_tokens: u64,
    pub total_output_tokens: u64,
    pub total_generator_cost_usd: f64,
    pub disagreement_rate: f64,
    pub rows: Vec<VerifierArenaRow>,
    #[serde(default, skip_serializing)]
    pub verifications: Vec<VerificationResult>,
    #[serde(default, skip_serializing)]
    pub evaluations: Vec<EvaluationResult>,
}

/// Run multiple verifiers head-to-head over the **exact same cached trajectories**
/// without regenerating any rollouts.
pub async fn run_verifier_arena(
    problems: &[Problem],
    trajectories: &[Trajectory],
    verifiers: &[Arc<dyn Verifier>],
    evaluator: &dyn Evaluator,
) -> Result<ArenaReport> {
    let prob_map: HashMap<&str, &Problem> = problems.iter().map(|p| (p.id.as_str(), p)).collect();

    let mut by_problem: BTreeMap<String, Vec<&Trajectory>> = BTreeMap::new();
    let mut evaluations = Vec::with_capacity(trajectories.len());
    let mut eval_map: HashMap<String, bool> = HashMap::with_capacity(trajectories.len());
    let mut total_thinking_tokens = 0u64;
    let mut total_output_tokens = 0u64;
    let mut total_generator_cost_usd = 0.0f64;

    for traj in trajectories {
        total_thinking_tokens += traj.compute_used.thinking_tokens;
        total_output_tokens += traj.compute_used.output_tokens;
        total_generator_cost_usd += traj.compute_used.estimated_cost_usd;

        if let Some(problem) = prob_map.get(traj.problem_id.as_str()) {
            let eval = evaluator.evaluate(problem, traj);
            eval_map.insert(traj.id.clone(), eval.correct);
            evaluations.push(eval);
            by_problem
                .entry(problem.id.clone())
                .or_default()
                .push(traj);
        }
    }

    let num_problems = by_problem.len();
    let mut oracle_hits = 0usize;
    let mut pass_at_1_sum = 0.0f64;
    let mut maj_hits = 0usize;

    for group in by_problem.values() {
        let correct_count = group
            .iter()
            .filter(|t| *eval_map.get(&t.id).unwrap_or(&false))
            .count();
        if correct_count > 0 {
            oracle_hits += 1;
        }
        pass_at_1_sum += pass_at_k(group.len(), correct_count, 1);

        let mut cands: Vec<Candidate> = group.iter().map(|t| Candidate::new((*t).clone())).collect();
        let (idx, _) = select_candidate(&mut cands, SelectionMode::MajorityVote);
        if let Some(chosen) = cands.get(idx) {
            if *eval_map.get(&chosen.trajectory.id).unwrap_or(&false) {
                maj_hits += 1;
            }
        }
    }

    let mut all_verifications = Vec::new();
    let mut verdicts_by_traj: HashMap<String, Vec<Verdict>> = HashMap::new();
    let mut rows = Vec::with_capacity(verifiers.len());

    for verifier in verifiers {
        let mut v_results = Vec::with_capacity(trajectories.len());
        let mut v_map: HashMap<String, VerificationResult> = HashMap::new();

        for traj in trajectories {
            let Some(problem) = prob_map.get(traj.problem_id.as_str()) else {
                continue;
            };
            let res = verifier.verify(problem, traj).await?;
            verdicts_by_traj
                .entry(traj.id.clone())
                .or_default()
                .push(res.verdict.clone());
            v_map.insert(traj.id.clone(), res.clone());
            v_results.push(res);
        }

        let mut argmax_hits = 0usize;
        let mut wmaj_hits = 0usize;

        for group in by_problem.values() {
            let mut cands: Vec<Candidate> = group
                .iter()
                .map(|t| {
                    let mut c = Candidate::new((*t).clone());
                    if let Some(vres) = v_map.get(&t.id) {
                        c.selection_score = vres.score;
                        c.verification = Some(vres.clone());
                    }
                    c
                })
                .collect();

            let (arg_idx, _) = select_candidate(&mut cands, SelectionMode::VerifierArgmax);
            if let Some(chosen) = cands.get(arg_idx) {
                if *eval_map.get(&chosen.trajectory.id).unwrap_or(&false) {
                    argmax_hits += 1;
                }
            }

            let (wm_idx, _) = select_candidate(&mut cands, SelectionMode::WeightedMajority);
            if let Some(chosen) = cands.get(wm_idx) {
                if *eval_map.get(&chosen.trajectory.id).unwrap_or(&false) {
                    wmaj_hits += 1;
                }
            }
        }

        let metrics = VerifierMetrics::compute(verifier.id(), &v_results, &evaluations, problems);
        let denom = num_problems.max(1) as f64;
        rows.push(VerifierArenaRow {
            verifier_id: verifier.id().to_string(),
            best_of_n_accuracy: argmax_hits as f64 / denom,
            weighted_majority_accuracy: wmaj_hits as f64 / denom,
            metrics,
        });

        all_verifications.extend(v_results);
    }

    let disagreed = verdicts_by_traj
        .values()
        .filter(|vs| {
            let has_correct = vs.iter().any(|v| matches!(v, Verdict::Correct));
            let has_incorrect = vs.iter().any(|v| matches!(v, Verdict::Incorrect));
            has_correct && has_incorrect
        })
        .count();
    let disagreement_rate = if verdicts_by_traj.is_empty() {
        0.0
    } else {
        disagreed as f64 / verdicts_by_traj.len() as f64
    };

    let denom = num_problems.max(1) as f64;
    Ok(ArenaReport {
        num_problems,
        num_trajectories: trajectories.len(),
        oracle_pass_at_n: oracle_hits as f64 / denom,
        baseline_pass_at_1: pass_at_1_sum / denom,
        majority_vote_accuracy: maj_hits as f64 / denom,
        total_thinking_tokens,
        total_output_tokens,
        total_generator_cost_usd,
        disagreement_rate,
        rows,
        verifications: all_verifications,
        evaluations,
    })
}
