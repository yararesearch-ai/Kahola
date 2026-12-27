pub mod mock;
pub mod openai_compat;

pub use mock::MockGenerator;
pub use openai_compat::{OpenAiCompatConfig, OpenAiCompatGenerator};
