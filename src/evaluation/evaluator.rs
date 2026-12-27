use crate::core::{EvaluationResult, Evaluator, Problem, Trajectory};
use crate::reasoning::step_parser::{extract_answer, normalize_answer};

/// Ground-truth exact/numeric answer evaluator, strictly decoupled from verifiers.
pub struct ExactMatchEvaluator {
    numeric_tol: f64,
}

impl Default for ExactMatchEvaluator {
    fn default() -> Self {
        Self { numeric_tol: 1e-6 }
    }
}

impl ExactMatchEvaluator {
    pub fn new(numeric_tol: f64) -> Self {
        Self { numeric_tol }
    }

    fn answers_match(&self, pred: &str, truth: &str) -> (bool, &'static str) {
        let p = normalize_answer(pred);
        let t = normalize_answer(truth);
        if p.eq_ignore_ascii_case(&t) {
            return (true, "exact");
        }
        if let (Ok(pn), Ok(tn)) = (p.parse::<f64>(), t.parse::<f64>()) {
            if pn.is_finite() && tn.is_finite() && (pn - tn).abs() <= self.numeric_tol {
                return (true, "numeric_tol");
            }
        }
        (false, "mismatch")
    }
}

impl Evaluator for ExactMatchEvaluator {
    fn evaluate(&self, problem: &Problem, trajectory: &Trajectory) -> EvaluationResult {
        let predicted = trajectory
            .extracted_answer
            .clone()
            .or_else(|| extract_answer(&trajectory.answer_text));

        let (correct, match_kind) = match (predicted.as_deref(), problem.ground_truth.as_deref()) {
            (Some(pred), Some(truth)) => self.answers_match(pred, truth),
            (None, Some(_)) => (false, "missing_prediction"),
            (_, None) => (false, "missing_ground_truth"),
        };

        EvaluationResult {
            problem_id: problem.id.clone(),
            trajectory_id: trajectory.id.clone(),
            correct,
            predicted_answer: predicted,
            ground_truth: problem.ground_truth.clone(),
            match_kind: match_kind.to_string(),
            metadata: serde_json::Value::Null,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::TokenUsage;
    use std::collections::BTreeMap;

    #[test]
    fn exact_and_numeric_match() {
        let eval = ExactMatchEvaluator::default();
        let problem = Problem {
            id: "p1".into(),
            prompt: "?".into(),
            ground_truth: Some("42".into()),
            solution: None,
            reasoning_steps: vec![],
            step_labels: vec![],
            first_error_index: None,
            domain: None,
            difficulty: None,
            metadata: serde_json::Value::Null,
        };
        let traj = Trajectory {
            id: "t1".into(),
            problem_id: "p1".into(),
            generator_id: "g".into(),
            seed: 0,
            cache_key: "k".into(),
            reasoning_text: None,
            steps: vec![],
            answer_text: "\\boxed{42.0}".into(),
            extracted_answer: Some("42.0".into()),
            verifier_step_scores: BTreeMap::new(),
            total_reward: None,
            internal_effort: None,
            compute_used: TokenUsage::default(),
            metadata: serde_json::Value::Null,
        };
        let res = eval.evaluate(&problem, &traj);
        assert!(res.correct);
    }
}
