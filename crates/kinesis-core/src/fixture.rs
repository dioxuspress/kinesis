use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::error::{KinesisError, KinesisResult};
use crate::sha256::sha256_hex;

/// SHA-256 lock of the NVIDIA L4 IEEE-754 FP32 golden fixture exported by
/// `reference/python/export_kinesis_rust_fixture.py`.
pub const KINESIS_V1_FIXTURE_SHA256: &str =
  "5ec02270c4b9ff5da8377a34163b96f3351448f0e8cf863ff2c99e1f541c68c8";

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct KinesisBridgeConfig {
  pub in_channels: usize,
  pub latent_t: usize,
  pub latent_h: usize,
  pub latent_w: usize,
  pub kernel_t: usize,
  pub patch_hw: usize,
  pub d_model: usize,
  pub num_heads: usize,
  pub axes_dim: [usize; 3],
  pub d_mlp: usize,
  pub lora_r: usize,
  pub lora_alpha: f32,
  pub num_grades: usize,
  pub norm_eps: f64,
  pub flow_shift_s: f32,
  pub base_dt: f32,
  pub rope_theta: f32,
  pub calibrated_temperature: f32,
  pub guardrail_min_jev_score: f32,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct SerializedWeight {
  pub shape: Vec<usize>,
  pub data: Vec<f32>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct TestInputs {
  pub batch_size: usize,
  pub z_noisy_bcthw: Vec<f32>,
  pub t_raw: Vec<f32>,
  pub t_cond: Vec<f32>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ForwardOutputs {
  pub stem_feat_bcthw: Vec<f32>,
  pub t_shifted: Vec<f32>,
  pub v_pred_bcthw: Vec<f32>,
  pub z_denoised_bcthw: Vec<f32>,
  pub v_pred_base_nolora_bcthw: Vec<f32>,
  pub jev_logits: Vec<f32>,
  pub jev_probs: Vec<f32>,
  pub jev_scores: Vec<f32>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct KinesisFixture {
  pub config: KinesisBridgeConfig,
  pub weights: BTreeMap<String, SerializedWeight>,
  pub test_inputs: TestInputs,
  pub pytorch_golden_outputs: ForwardOutputs,
}

#[derive(Debug, Clone)]
pub struct LoadedFixture {
  pub fixture: KinesisFixture,
  pub sha256: String,
  pub file_bytes: usize,
  pub path: PathBuf,
}

pub fn load_fixture_from_bytes(
  raw: &[u8],
  expected_sha256: Option<&str>,
) -> KinesisResult<(KinesisFixture, String)> {
  let actual = sha256_hex(raw);
  if let Some(expected) = expected_sha256
    && actual != expected
  {
    return Err(KinesisError::InvariantViolation(format!(
      "golden fixture SHA-256 mismatch: expected {expected}, got {actual}"
    )));
  }
  let fixture: KinesisFixture = serde_json::from_slice(raw)?;
  validate_config(&fixture.config)?;
  validate_inputs(&fixture.config, &fixture.test_inputs)?;
  Ok((fixture, actual))
}

pub fn load_fixture_from_path(
  path: &Path,
  expected_sha256: Option<&str>,
) -> KinesisResult<LoadedFixture> {
  let raw = fs::read(path)?;
  let file_bytes = raw.len();
  let (fixture, sha256) = load_fixture_from_bytes(&raw, expected_sha256)?;
  Ok(LoadedFixture { fixture, sha256, file_bytes, path: path.to_path_buf() })
}

pub fn resolve_default_fixture_path() -> KinesisResult<PathBuf> {
  let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
  let workspace_fixture = manifest_dir
    .parent()
    .and_then(Path::parent)
    .map(|root| root.join("fixtures").join("kinesis_rust_fixture.json"));

  let mut candidates = Vec::with_capacity(4);
  if let Some(path) = workspace_fixture {
    candidates.push(path);
  }
  candidates.push(PathBuf::from("fixtures/kinesis_rust_fixture.json"));
  candidates.push(PathBuf::from("kinesis_rust_fixture.json"));
  candidates.push(PathBuf::from("out/kinesis_rust_fixture.json"));

  for path in candidates {
    if path.is_file() {
      return Ok(path);
    }
  }
  Err(KinesisError::Io(
    "kinesis_rust_fixture.json not found in fixtures/, current directory, or out/".to_string(),
  ))
}

pub fn load_default_locked_fixture() -> KinesisResult<LoadedFixture> {
  let path = resolve_default_fixture_path()?;
  load_fixture_from_path(&path, Some(KINESIS_V1_FIXTURE_SHA256))
}

pub fn validate_config(cfg: &KinesisBridgeConfig) -> KinesisResult<()> {
  if cfg.in_channels == 0 || cfg.latent_t < 3 || cfg.latent_h == 0 || cfg.latent_w == 0 {
    return Err(KinesisError::InvalidInput(format!(
      "invalid 5D latent dimensions: C={}, T={}, H={}, W={} (T must be >= 3 for 2nd-order Laplacian)",
      cfg.in_channels, cfg.latent_t, cfg.latent_h, cfg.latent_w
    )));
  }
  if cfg.kernel_t < 2 {
    return Err(KinesisError::InvalidInput(format!(
      "kernel_t ({}) must be >= 2 for causal conv_cache overlap",
      cfg.kernel_t
    )));
  }
  if cfg.patch_hw == 0
    || !cfg.latent_h.is_multiple_of(cfg.patch_hw)
    || !cfg.latent_w.is_multiple_of(cfg.patch_hw)
  {
    return Err(KinesisError::InvalidInput(format!(
      "latent_h ({}) and latent_w ({}) must be divisible by patch_hw ({})",
      cfg.latent_h, cfg.latent_w, cfg.patch_hw
    )));
  }
  if cfg.d_model == 0 || cfg.num_heads == 0 || !cfg.d_model.is_multiple_of(cfg.num_heads) {
    return Err(KinesisError::InvalidInput(format!(
      "d_model ({}) must be a positive multiple of num_heads ({})",
      cfg.d_model, cfg.num_heads
    )));
  }
  let head_dim = cfg.d_model / cfg.num_heads;
  let axes_sum: usize = cfg.axes_dim.iter().sum();
  if axes_sum != head_dim || cfg.axes_dim.iter().any(|&dim| dim == 0 || !dim.is_multiple_of(2)) {
    return Err(KinesisError::InvalidInput(format!(
      "axes_dim ({:?}) must contain positive even integers summing to head_dim ({head_dim})",
      cfg.axes_dim
    )));
  }
  if cfg.d_mlp == 0 || cfg.lora_r == 0 || cfg.num_grades < 2 {
    return Err(KinesisError::InvalidInput(format!(
      "d_mlp ({}), lora_r ({}) must be > 0 and num_grades ({}) >= 2",
      cfg.d_mlp, cfg.lora_r, cfg.num_grades
    )));
  }
  if !cfg.flow_shift_s.is_finite() || cfg.flow_shift_s <= 0.0 {
    return Err(KinesisError::InvalidInput(format!(
      "flow_shift_s ({}) must be finite and > 0",
      cfg.flow_shift_s
    )));
  }
  if !cfg.base_dt.is_finite() || cfg.base_dt <= 0.0 {
    return Err(KinesisError::InvalidInput(format!(
      "base_dt ({}) must be finite and > 0",
      cfg.base_dt
    )));
  }
  if !cfg.rope_theta.is_finite() || cfg.rope_theta <= 1.0 {
    return Err(KinesisError::InvalidInput(format!(
      "rope_theta ({}) must be finite and > 1.0",
      cfg.rope_theta
    )));
  }
  if !cfg.calibrated_temperature.is_finite() || cfg.calibrated_temperature <= 0.0 {
    return Err(KinesisError::InvalidInput(
      "calibrated_temperature must be finite and > 0".to_string(),
    ));
  }
  if !cfg.norm_eps.is_finite() || cfg.norm_eps <= 0.0 {
    return Err(KinesisError::InvalidInput("norm_eps must be finite and > 0".to_string()));
  }
  Ok(())
}

pub fn validate_inputs(cfg: &KinesisBridgeConfig, inputs: &TestInputs) -> KinesisResult<()> {
  if inputs.batch_size == 0 {
    return Err(KinesisError::InvalidInput("batch_size must be > 0".to_string()));
  }
  let expected_z = inputs.batch_size * cfg.in_channels * cfg.latent_t * cfg.latent_h * cfg.latent_w;
  if inputs.z_noisy_bcthw.len() != expected_z {
    return Err(KinesisError::ShapeMismatch(format!(
      "z_noisy_bcthw expected {expected_z} elements, got {}",
      inputs.z_noisy_bcthw.len()
    )));
  }
  if inputs.t_raw.len() != inputs.batch_size {
    return Err(KinesisError::ShapeMismatch(format!(
      "t_raw expected {} elements, got {}",
      inputs.batch_size,
      inputs.t_raw.len()
    )));
  }
  let expected_cond = inputs.batch_size * cfg.d_model;
  if inputs.t_cond.len() != expected_cond {
    return Err(KinesisError::ShapeMismatch(format!(
      "t_cond expected {expected_cond} elements, got {}",
      inputs.t_cond.len()
    )));
  }
  Ok(())
}
