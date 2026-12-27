use crate::core::trajectory::Trajectory;
use crate::core::verification::VerificationResult;
use serde::{Deserialize, Serialize};

/// Candidate pairs a generated trajectory with its optional verification result
/// and the selection score used by a search/selection strategy.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Candidate {
    pub trajectory: Trajectory,
    #[serde(default)]
    pub verification: Option<VerificationResult>,
    #[serde(default)]
    pub selection_score: Option<f64>,
    #[serde(default)]
    pub selected: bool,
}

impl Candidate {
    pub fn new(trajectory: Trajectory) -> Self {
        Self {
            trajectory,
            verification: None,
            selection_score: None,
            selected: false,
        }
    }
}
