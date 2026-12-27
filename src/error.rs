use thiserror::Error;

/// Domain error type for all KAHOLA library operations.
#[derive(Debug, Error)]
pub enum KaholaError {
    #[error("configuration error: {0}")]
    Config(String),

    #[error("dataset error: {0}")]
    Dataset(String),

    #[error("cache error: {0}")]
    Cache(String),

    #[error("generation error ({provider}): {message}")]
    Generation { provider: String, message: String },

    #[error("verification error ({verifier}): {message}")]
    Verification { verifier: String, message: String },

    #[error("compute budget exceeded: {0}")]
    BudgetExceeded(String),

    #[error("invalid argument: {0}")]
    InvalidArgument(String),

    #[error("io error: {0}")]
    Io(#[from] std::io::Error),

    #[error("serialization error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("toml parse error: {0}")]
    Toml(#[from] toml::de::Error),
}

pub type Result<T> = std::result::Result<T, KaholaError>;
