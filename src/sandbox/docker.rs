use crate::core::{ExecutionOutput, ExecutionRequest, Sandbox};
use crate::error::{KaholaError, Result};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::process::Stdio;
use std::time::{Duration, Instant};
use tokio::io::AsyncReadExt;
use tokio::process::Command;
use uuid::Uuid;

/// Configuration for `DockerSandbox` (for running untrusted LLM-generated code
/// inside an isolated container with no network and strict resource caps).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DockerSandboxConfig {
    pub image: String,
    #[serde(default = "default_memory_mb")]
    pub memory_mb: u64,
    #[serde(default = "default_cpus")]
    pub cpus: f64,
    #[serde(default = "default_pids_limit")]
    pub pids_limit: u32,
    #[serde(default)]
    pub docker_binary: Option<String>,
}

fn default_memory_mb() -> u64 {
    256
}

fn default_cpus() -> f64 {
    1.0
}

fn default_pids_limit() -> u32 {
    64
}

impl Default for DockerSandboxConfig {
    fn default() -> Self {
        Self {
            image: "python:3.12-slim".to_string(),
            memory_mb: default_memory_mb(),
            cpus: default_cpus(),
            pids_limit: default_pids_limit(),
            docker_binary: None,
        }
    }
}

struct TempWorkDir(PathBuf);

impl TempWorkDir {
    fn create() -> Result<Self> {
        let dir = std::env::temp_dir().join(format!("kahola-dkr-{}", Uuid::new_v4().simple()));
        fs::create_dir_all(&dir)?;
        Ok(Self(dir))
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempWorkDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Container-isolated `Sandbox` backed by `docker run`.
///
/// Isolation flags always applied:
/// - `--rm` (ephemeral container)
/// - `--network=none` (no outbound network)
/// - `--read-only` + small writable `--tmpfs /tmp`
/// - `--cap-drop=ALL` & `--security-opt=no-new-privileges`
/// - `--memory`, `--cpus`, `--pids-limit`
/// - Mounts per-call workdir read-only at `/work`
/// - Invokes `program` + `args` directly (never wraps in `sh -c`)
pub struct DockerSandbox {
    id: String,
    config: DockerSandboxConfig,
    allowed_programs: Option<Vec<String>>,
}

impl DockerSandbox {
    pub fn new(id: impl Into<String>, config: DockerSandboxConfig) -> Self {
        Self {
            id: id.into(),
            config,
            allowed_programs: None,
        }
    }

    pub fn with_allowed_programs(mut self, programs: Vec<String>) -> Self {
        self.allowed_programs = Some(programs);
        self
    }

    /// Build the exact `docker` CLI arguments (exposed for unit testing without
    /// requiring a live Docker daemon).
    pub fn build_docker_args(&self, workdir: &Path, req: &ExecutionRequest) -> Result<Vec<String>> {
        self.validate_program(&req.program)?;
        for (rel, _) in &req.files {
            validate_relative_path(rel)?;
        }

        let mount = format!("{}:/work:ro", workdir.display());
        let mem = format!("{}m", self.config.memory_mb.max(32));
        let cpus = format!("{:.2}", self.config.cpus.max(0.1));
        let pids = self.config.pids_limit.max(8).to_string();

        let mut args = vec![
            "run".into(),
            "--rm".into(),
            "--network=none".into(),
            "--read-only".into(),
            "--cap-drop=ALL".into(),
            "--security-opt=no-new-privileges".into(),
            "--tmpfs".into(),
            "/tmp:rw,noexec,nosuid,size=64m".into(),
            "--memory".into(),
            mem,
            "--cpus".into(),
            cpus,
            "--pids-limit".into(),
            pids,
            "-v".into(),
            mount,
            "-w".into(),
            "/work".into(),
            self.config.image.clone(),
            req.program.clone(),
        ];
        args.extend(req.args.iter().cloned());
        Ok(args)
    }

    fn validate_program(&self, program: &str) -> Result<()> {
        if program.trim().is_empty() {
            return Err(KaholaError::InvalidArgument(
                "sandbox program must not be empty".into(),
            ));
        }
        if let Some(ref allowed) = self.allowed_programs {
            if !allowed.iter().any(|p| p == program) {
                return Err(KaholaError::InvalidArgument(format!(
                    "program '{program}' is not permitted by docker sandbox allowlist"
                )));
            }
        }
        Ok(())
    }
}

fn validate_relative_path(rel: &str) -> Result<()> {
    let rel_path = Path::new(rel);
    if rel_path.is_absolute()
        || rel_path
            .components()
            .any(|c| matches!(c, Component::ParentDir | Component::RootDir | Component::Prefix(_)))
    {
        return Err(KaholaError::InvalidArgument(format!(
            "unsafe sandbox file path rejected: '{rel}'"
        )));
    }
    Ok(())
}

async fn read_capped<R: tokio::io::AsyncRead + Unpin>(
    mut reader: R,
    cap: usize,
) -> (String, bool) {
    let mut buf = Vec::with_capacity(cap.min(8192));
    let mut chunk = [0u8; 4096];
    let mut truncated = false;
    loop {
        match reader.read(&mut chunk).await {
            Ok(0) | Err(_) => break,
            Ok(n) => {
                let remaining = cap.saturating_sub(buf.len());
                if remaining == 0 {
                    truncated = true;
                    break;
                }
                if n > remaining {
                    buf.extend_from_slice(&chunk[..remaining]);
                    truncated = true;
                    break;
                }
                buf.extend_from_slice(&chunk[..n]);
            }
        }
    }
    (String::from_utf8_lossy(&buf).into_owned(), truncated)
}

#[async_trait]
impl Sandbox for DockerSandbox {
    fn id(&self) -> &str {
        &self.id
    }

    async fn execute(&self, req: &ExecutionRequest) -> Result<ExecutionOutput> {
        let workdir = TempWorkDir::create()?;
        let args = self.build_docker_args(workdir.path(), req)?;

        for (rel, content) in &req.files {
            let target = workdir.path().join(rel);
            if let Some(parent) = target.parent() {
                fs::create_dir_all(parent)?;
            }
            fs::write(target, content)?;
        }

        let docker_bin = self
            .config
            .docker_binary
            .as_deref()
            .unwrap_or("docker");

        let started = Instant::now();
        let mut child = Command::new(docker_bin)
            .args(&args)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .map_err(|e| KaholaError::Verification {
                verifier: self.id.clone(),
                message: format!("failed to spawn docker binary '{docker_bin}': {e}"),
            })?;

        let stdout_pipe = child.stdout.take();
        let stderr_pipe = child.stderr.take();
        let cap = req.max_output_bytes.max(64);
        let timeout = Duration::from_millis(req.timeout_ms.max(100));

        let wait_fut = async {
            let stdout_fut = async {
                match stdout_pipe {
                    Some(p) => read_capped(p, cap).await,
                    None => (String::new(), false),
                }
            };
            let stderr_fut = async {
                match stderr_pipe {
                    Some(p) => read_capped(p, cap).await,
                    None => (String::new(), false),
                }
            };
            let ((stdout, out_trunc), (stderr, err_trunc), status) =
                tokio::join!(stdout_fut, stderr_fut, child.wait());
            (stdout, stderr, out_trunc || err_trunc, status)
        };

        match tokio::time::timeout(timeout, wait_fut).await {
            Ok((stdout, stderr, truncated, status_res)) => {
                let status = status_res?;
                Ok(ExecutionOutput {
                    exit_code: status.code(),
                    stdout,
                    stderr,
                    timed_out: false,
                    truncated,
                    duration_ms: started.elapsed().as_millis() as u64,
                })
            }
            Err(_) => {
                let _ = child.kill().await;
                let _ = child.wait().await;
                Ok(ExecutionOutput {
                    exit_code: None,
                    stdout: String::new(),
                    stderr: format!("docker execution timed out after {} ms", req.timeout_ms),
                    timed_out: true,
                    truncated: false,
                    duration_ms: started.elapsed().as_millis() as u64,
                })
            }
        }
    }
}
