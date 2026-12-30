//! Pure-Rust dual-engine (`Candle 0.11` + `Burn 0.22.1 Flex`) 5D spatiotemporal video generation
//! verification & Tokio bounded-backpressure director orchestrator.

pub mod director;

use std::path::Path;
use std::sync::Arc;

use kinesis_burn::BurnKinesisEngine;
use kinesis_candle::CandleKinesisEngine;
use kinesis_core::{
  KINESIS_V1_FIXTURE_SHA256, KinesisError, KinesisResult, ParityReport, SafetensorsHeaderReport,
  assert_parity_under_limit, compare_against_golden, inspect_safetensors_header,
  load_default_locked_fixture, load_fixture_from_path, pack_weights_to_safetensors_bytes,
};
use serde::Serialize;

use crate::director::{TokioDirectorReport, run_tokio_director_audit};

#[derive(Debug, Clone, Serialize)]
pub struct KinesisVerificationSummary {
  pub fixture_sha256: String,
  pub fixture_sha256_matches_l4_lock: bool,
  pub safetensors: SafetensorsHeaderReport,
  pub calibrated_temperature_t_star: f32,
  pub guardrail_min_jev_score: f32,
  pub candle_parity: ParityReport,
  pub candle_streaming_3chunk_vs_monolithic_err: f32,
  pub candle_merged_vs_unmerged_lora_err: f32,
  pub candle_sage_kv_shift_vs_raw_err: f32,
  pub burn_flex_parity: ParityReport,
  pub burn_streaming_3chunk_vs_monolithic_err: f32,
  pub sample_rust_jev_scores: Vec<f32>,
  pub tokio_director_audit: TokioDirectorReport,
}

pub async fn execute_full_verification(
  fixture_path: Option<&Path>,
) -> KinesisResult<KinesisVerificationSummary> {
  let loaded = match fixture_path {
    Some(path) => load_fixture_from_path(path, None)?,
    None => load_default_locked_fixture()?,
  };
  let fixture = &loaded.fixture;
  let st_bytes = pack_weights_to_safetensors_bytes(&fixture.weights)?;
  let header_info = inspect_safetensors_header(&st_bytes)?;

  let candle_engine =
    Arc::new(CandleKinesisEngine::from_safetensors_bytes(st_bytes.clone(), &fixture.config)?);
  let burn_engine = BurnKinesisEngine::from_safetensors_bytes(&st_bytes, &fixture.config)?;

  let candle_audit = candle_engine.run_full_audit(&fixture.test_inputs)?;
  let burn_audit = burn_engine.run_full_audit(&fixture.test_inputs)?;

  let candle_parity =
    compare_against_golden(&candle_audit.outputs, &fixture.pytorch_golden_outputs)?;
  let burn_parity = compare_against_golden(&burn_audit.outputs, &fixture.pytorch_golden_outputs)?;

  assert_parity_under_limit("Candle-0.11", &candle_parity, 1.0e-5)?;
  assert_parity_under_limit("Burn-0.22-Flex", &burn_parity, 1.0e-5)?;

  // Candle's per-frame 2D Conv2d slices run identical GEMM reductions across monolithic and
  // chunked passes (0.0 on ARM64 and x86_64). Burn Flex's native 5D conv3d dispatches different
  // AVX2/FMA GEMM microkernel tiles on x86_64 for M=96 vs M=32 (~4.3e-6 FP32 reassociation drift;
  // 0.0 on ARM64), still >1.5e6x smaller than dropping conv_cache (6.71).
  if candle_audit.streaming_3chunk_vs_monolithic_err >= 1.0e-6
    || burn_audit.streaming_3chunk_vs_monolithic_err >= 1.0e-5
  {
    return Err(KinesisError::InvariantViolation(format!(
      "streaming conv_cache drift exceeded tolerance: candle={:.3e} (<1e-6), burn={:.3e} (<1e-5)",
      candle_audit.streaming_3chunk_vs_monolithic_err,
      burn_audit.streaming_3chunk_vs_monolithic_err
    )));
  }
  if candle_audit.merged_vs_unmerged_lora_err >= 1.0e-5
    || candle_audit.sage_kv_shift_vs_raw_err >= 1.0e-5
  {
    return Err(KinesisError::InvariantViolation(format!(
      "LoRA merge ({:.3e}) or Sage K/V shift ({:.3e}) exceeded 1e-5",
      candle_audit.merged_vs_unmerged_lora_err, candle_audit.sage_kv_shift_vs_raw_err
    )));
  }

  let tokio_report = run_tokio_director_audit(Arc::clone(&candle_engine), fixture).await?;
  if tokio_report.clean_clip_accepted_attempts != 1
    || tokio_report.flicker_clip_retried_attempts != 2
    || !tokio_report.unrecoverable_clip_rejected
    || !tokio_report.backpressure_dropped_when_full
  {
    return Err(KinesisError::InvariantViolation(format!(
      "Tokio director audit failed invariants: {tokio_report:?}"
    )));
  }

  let sample_scores =
    candle_audit.outputs.jev_scores.iter().map(|v| (v * 10_000.0).round() / 10_000.0).collect();

  Ok(KinesisVerificationSummary {
    fixture_sha256_matches_l4_lock: loaded.sha256 == KINESIS_V1_FIXTURE_SHA256,
    fixture_sha256: loaded.sha256,
    safetensors: header_info,
    calibrated_temperature_t_star: (fixture.config.calibrated_temperature * 10_000.0).round()
      / 10_000.0,
    guardrail_min_jev_score: fixture.config.guardrail_min_jev_score,
    candle_parity,
    candle_streaming_3chunk_vs_monolithic_err: candle_audit.streaming_3chunk_vs_monolithic_err,
    candle_merged_vs_unmerged_lora_err: candle_audit.merged_vs_unmerged_lora_err,
    candle_sage_kv_shift_vs_raw_err: candle_audit.sage_kv_shift_vs_raw_err,
    burn_flex_parity: burn_parity,
    burn_streaming_3chunk_vs_monolithic_err: burn_audit.streaming_3chunk_vs_monolithic_err,
    sample_rust_jev_scores: sample_scores,
    tokio_director_audit: tokio_report,
  })
}

#[cfg(test)]
mod tests {
  use super::*;

  #[tokio::test]
  async fn test_full_end_to_end_verification_and_director_invariants() -> KinesisResult<()> {
    let summary = execute_full_verification(None).await?;
    assert!(summary.fixture_sha256_matches_l4_lock);
    assert_eq!(summary.safetensors.tensor_count, 23);
    assert_eq!(summary.candle_streaming_3chunk_vs_monolithic_err, 0.0);
    assert!(
      summary.burn_streaming_3chunk_vs_monolithic_err < 1.0e-5,
      "Burn Flex streaming conv_cache drift exceeded 1e-5: {:.3e}",
      summary.burn_streaming_3chunk_vs_monolithic_err
    );
    assert_eq!(summary.tokio_director_audit.clean_clip_accepted_attempts, 1);
    assert_eq!(summary.tokio_director_audit.flicker_clip_retried_attempts, 2);
    assert!(summary.tokio_director_audit.unrecoverable_clip_rejected);
    assert!(summary.tokio_director_audit.backpressure_dropped_when_full);
    assert_eq!(summary.sample_rust_jev_scores.len(), 3);
    assert!(summary.sample_rust_jev_scores[0] > summary.guardrail_min_jev_score);
    assert!(summary.sample_rust_jev_scores[2] < summary.guardrail_min_jev_score);
    Ok(())
  }
}
