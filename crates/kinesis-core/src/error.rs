use std::fmt;

#[derive(Debug)]
pub enum KinesisError {
  Io(String),
  Json(String),
  Safetensors(String),
  ShapeMismatch(String),
  InvalidInput(String),
  InvariantViolation(String),
  Engine(String),
}

impl fmt::Display for KinesisError {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    match self {
      Self::Io(msg) => write!(f, "I/O error: {msg}"),
      Self::Json(msg) => write!(f, "JSON error: {msg}"),
      Self::Safetensors(msg) => write!(f, "SafeTensors error: {msg}"),
      Self::ShapeMismatch(msg) => write!(f, "shape mismatch: {msg}"),
      Self::InvalidInput(msg) => write!(f, "invalid input: {msg}"),
      Self::InvariantViolation(msg) => write!(f, "invariant violation: {msg}"),
      Self::Engine(msg) => write!(f, "engine error: {msg}"),
    }
  }
}

impl std::error::Error for KinesisError {}

impl From<std::io::Error> for KinesisError {
  fn from(err: std::io::Error) -> Self {
    Self::Io(err.to_string())
  }
}

impl From<serde_json::Error> for KinesisError {
  fn from(err: serde_json::Error) -> Self {
    Self::Json(err.to_string())
  }
}

impl From<safetensors::SafeTensorError> for KinesisError {
  fn from(err: safetensors::SafeTensorError) -> Self {
    Self::Safetensors(err.to_string())
  }
}

impl From<std::num::TryFromIntError> for KinesisError {
  fn from(err: std::num::TryFromIntError) -> Self {
    Self::InvalidInput(err.to_string())
  }
}

pub type KinesisResult<T> = Result<T, KinesisError>;
