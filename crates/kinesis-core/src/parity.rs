use serde::Serialize;

use crate::error::{KinesisError, KinesisResult};
use crate::fixture::ForwardOutputs;

#[derive(Debug, Clone, Serialize)]
pub struct ParityReport {
  pub stem_feat_max_abs_err: f32,
  pub t_shifted_max_abs_err: f32,
  pub v_pred_max_abs_err: f32,
  pub z_denoised_max_abs_err: f32,
  pub v_pred_nolora_max_abs_err: f32,
  pub jev_logits_max_abs_err: f32,
  pub jev_probs_max_abs_err: f32,
  pub jev_score_max_abs_err: f32,
}

pub fn max_abs_diff(a: &[f32], b: &[f32]) -> KinesisResult<f32> {
  if a.len() != b.len() {
    return Err(KinesisError::ShapeMismatch(format!(
      "slice length mismatch: {} vs {}",
      a.len(),
      b.len()
    )));
  }
  let mut max_d = 0.0_f32;
  for (&x, &y) in a.iter().zip(b.iter()) {
    if !x.is_finite() || !y.is_finite() {
      return Err(KinesisError::InvariantViolation(
        "non-finite value encountered during parity comparison".to_string(),
      ));
    }
    let d = (x - y).abs();
    if d > max_d {
      max_d = d;
    }
  }
  Ok(max_d)
}

pub fn compare_against_golden(
  cand: &ForwardOutputs,
  gold: &ForwardOutputs,
) -> KinesisResult<ParityReport> {
  Ok(ParityReport {
    stem_feat_max_abs_err: max_abs_diff(&cand.stem_feat_bcthw, &gold.stem_feat_bcthw)?,
    t_shifted_max_abs_err: max_abs_diff(&cand.t_shifted, &gold.t_shifted)?,
    v_pred_max_abs_err: max_abs_diff(&cand.v_pred_bcthw, &gold.v_pred_bcthw)?,
    z_denoised_max_abs_err: max_abs_diff(&cand.z_denoised_bcthw, &gold.z_denoised_bcthw)?,
    v_pred_nolora_max_abs_err: max_abs_diff(
      &cand.v_pred_base_nolora_bcthw,
      &gold.v_pred_base_nolora_bcthw,
    )?,
    jev_logits_max_abs_err: max_abs_diff(&cand.jev_logits, &gold.jev_logits)?,
    jev_probs_max_abs_err: max_abs_diff(&cand.jev_probs, &gold.jev_probs)?,
    jev_score_max_abs_err: max_abs_diff(&cand.jev_scores, &gold.jev_scores)?,
  })
}

pub fn assert_parity_under_limit(
  engine_name: &str,
  rep: &ParityReport,
  limit: f32,
) -> KinesisResult<()> {
  let checks = [
    ("stem_feat", rep.stem_feat_max_abs_err),
    ("t_shifted", rep.t_shifted_max_abs_err),
    ("v_pred", rep.v_pred_max_abs_err),
    ("z_denoised", rep.z_denoised_max_abs_err),
    ("v_pred_nolora", rep.v_pred_nolora_max_abs_err),
    ("jev_logits", rep.jev_logits_max_abs_err),
    ("jev_probs", rep.jev_probs_max_abs_err),
    ("jev_score", rep.jev_score_max_abs_err),
  ];
  for (field, err) in checks {
    if err >= limit {
      return Err(KinesisError::InvariantViolation(format!(
        "{engine_name} {field} max_abs_err {err:.3e} exceeded threshold {limit:.1e}"
      )));
    }
  }
  Ok(())
}
