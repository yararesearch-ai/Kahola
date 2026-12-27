use crate::core::{ExecutionOutput, ExecutionRequest, Sandbox};
use crate::error::{KaholaError, Result};
use async_trait::async_trait;
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::process::Stdio;
use std::time::{Duration, Instant};
use tokio::io::AsyncReadExt;
use tokio::process::Command;
use uuid::Uuid;

/// Isolated temp directory cleaned up on drop.
struct TempWorkDir(PathBuf);

impl TempWorkDir {
    fn create() -> Result<Self> {
        let dir = std::env::temp_dir().join(format!("kahola-sbx-{}", Uuid::new_v4().simple()));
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

/// Hardened local subprocess sandbox implementing the `Sandbox` trait.
///
/// Safety properties:
/// - Invokes `program` + `args` directly (never wraps in `sh -c`).
/// - Clears inherited environment variables (`env_clear()`) so host secrets
///   (API keys, tokens) are never exposed to executed code.
/// - Runs inside a fresh per-call temp directory removed on drop.
/// - Rejects path-traversal file names (`..` or absolute paths).
/// - Enforces hard timeout (`kill_on_drop`) and stdout/stderr byte caps.
///
/// Note: for untrusted hostile code in production, swap in a container/VM/WASM
/// `Sandbox` implementation (Phase 5).
pub struct SubprocessSandbox {
    id: String,
    allowed_programs: Option<Vec<String>>,
}

impl SubprocessSandbox {
    pub fn new(id: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            allowed_programs: None,
        }
    }

    pub fn with_allowed_programs(mut self, programs: Vec<String>) -> Self {
        self.allowed_programs = Some(programs);
        self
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
                    "program '{program}' is not permitted by sandbox allowlist"
                )));
            }
        }
        Ok(())
    }

    fn write_safe_files(workdir: &Path, files: &[(String, String)]) -> Result<()> {
        for (rel, content) in files {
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
            let target = workdir.join(rel_path);
            if let Some(parent) = target.parent() {
                fs::create_dir_all(parent)?;
            }
            fs::write(target, content)?;
        }
        Ok(())
    }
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
impl Sandbox for SubprocessSandbox {
    fn id(&self) -> &str {
        &self.id
    }

    async fn execute(&self, req: &ExecutionRequest) -> Result<ExecutionOutput> {
        self.validate_program(&req.program)?;
        let workdir = TempWorkDir::create()?;
        Self::write_safe_files(workdir.path(), &req.files)?;

        let mut cmd = Command::new(&req.program);
        cmd.args(&req.args)
            .current_dir(workdir.path())
            .env_clear()
            .env("PATH", "/usr/local/bin:/usr/bin:/bin")
            .env("HOME", workdir.path())
            .env("TMPDIR", workdir.path())
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);

        let started = Instant::now();
        let mut child = cmd.spawn().map_err(|e| {
            KaholaError::Verification {
                verifier: self.id.clone(),
                message: format!("failed to spawn '{}': {e}", req.program),
            }
        })?;

        let stdout_pipe = child.stdout.take();
        let stderr_pipe = child.stderr.take();
        let cap = req.max_output_bytes.max(64);
        let timeout = Duration::from_millis(req.timeout_ms.max(50));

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
                    stderr: format!("execution timed out after {} ms", req.timeout_ms),
                    timed_out: true,
                    truncated: false,
                    duration_ms: started.elapsed().as_millis() as u64,
                })
            }
        }
    }
}
