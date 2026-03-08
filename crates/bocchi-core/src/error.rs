use crate::{DType, Shape};

pub type Result<T> = std::result::Result<T, BocchiError>;

#[derive(Debug, thiserror::Error)]
pub enum BocchiError {
    #[error("shape mismatch: expected {expected}, got {got}")]
    ShapeMismatch { expected: Shape, got: Shape },

    #[error("dtype mismatch: expected {expected}, got {got}")]
    DTypeMismatch { expected: DType, got: DType },

    #[error("invalid shape: {0}")]
    InvalidShape(String),

    #[error("backend error: {0}")]
    BackendError(String),

    #[error("weight error: {0}")]
    WeightError(String),

    #[error("model error: {0}")]
    ModelError(String),

    #[error(transparent)]
    Io(#[from] std::io::Error),
}
