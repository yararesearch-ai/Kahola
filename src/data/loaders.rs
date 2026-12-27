use crate::core::{DatasetAdapter, Problem};
use crate::error::{KaholaError, Result};
use crate::utils::serialization::read_jsonl;
use std::path::{Path, PathBuf};

/// Loads normalized `Problem` records from a JSONL file.
pub struct JsonlDataset {
    name: String,
    path: PathBuf,
}

impl JsonlDataset {
    pub fn new(path: impl Into<PathBuf>) -> Self {
        let path = path.into();
        let name = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("dataset")
            .to_string();
        Self { name, path }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl DatasetAdapter for JsonlDataset {
    fn name(&self) -> &str {
        &self.name
    }

    fn load(&self) -> Result<Vec<Problem>> {
        if !self.path.exists() {
            return Err(KaholaError::Dataset(format!(
                "dataset file not found: {}",
                self.path.display()
            )));
        }
        read_jsonl(&self.path)
    }
}
