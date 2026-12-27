use crate::core::{GenerationRequest, Generator, Trajectory};
use crate::error::Result;
use crate::utils::serialization::{append_jsonl, read_jsonl};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// Content-addressed JSONL trajectory cache (`cache_key` -> `Trajectory`).
/// Supports write-once, replay-many workflows so the Verifier Arena can benchmark
/// new verifiers against identical rollouts without regenerating.
pub struct TrajectoryCache {
    path: PathBuf,
    entries: HashMap<String, Trajectory>,
    pub hits: usize,
    pub misses: usize,
}

impl TrajectoryCache {
    pub fn open(path: impl Into<PathBuf>) -> Result<Self> {
        let path = path.into();
        let mut entries = HashMap::new();
        if path.exists() {
            let loaded: Vec<Trajectory> = read_jsonl(&path)?;
            for traj in loaded {
                entries.insert(traj.cache_key.clone(), traj);
            }
        }
        Ok(Self {
            path,
            entries,
            hits: 0,
            misses: 0,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn get(&mut self, cache_key: &str) -> Option<Trajectory> {
        if let Some(t) = self.entries.get(cache_key) {
            self.hits += 1;
            Some(t.clone())
        } else {
            self.misses += 1;
            None
        }
    }

    pub fn insert(&mut self, trajectory: Trajectory) -> Result<()> {
        if !self.entries.contains_key(&trajectory.cache_key) {
            append_jsonl(&self.path, &trajectory)?;
            self.entries.insert(trajectory.cache_key.clone(), trajectory);
        }
        Ok(())
    }

    /// Generate via `generator` unless the exact canonical key already exists in cache.
    pub async fn get_or_generate(
        &mut self,
        generator: &dyn Generator,
        req: &GenerationRequest,
        key: &str,
    ) -> Result<(Trajectory, bool)> {
        if let Some(cached) = self.get(key) {
            return Ok((cached, true));
        }
        let traj = generator.generate(req).await?;
        self.insert(traj.clone())?;
        Ok((traj, false))
    }

    pub fn values(&self) -> impl Iterator<Item = &Trajectory> {
        self.entries.values()
    }
}
