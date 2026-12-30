//! Zero-ML, zero-async pure-Rust primitives for `kinesis` v1.0.0.

pub mod error;
pub mod fixture;
pub mod parity;
pub mod safetensors_pack;
pub mod sha256;
pub mod spatiotemporal;

pub use error::{KinesisError, KinesisResult};
pub use fixture::{
  ForwardOutputs, KINESIS_V1_FIXTURE_SHA256, KinesisBridgeConfig, KinesisFixture, LoadedFixture,
  SerializedWeight, TestInputs, load_default_locked_fixture, load_fixture_from_bytes,
  load_fixture_from_path, resolve_default_fixture_path, validate_config, validate_inputs,
};
pub use parity::{ParityReport, assert_parity_under_limit, compare_against_golden, max_abs_diff};
pub use safetensors_pack::{
  SafetensorsHeaderReport, decode_f32_view, inspect_safetensors_header,
  pack_weights_to_safetensors_bytes,
};
pub use sha256::{sha256_digest, sha256_hex};
pub use spatiotemporal::{
  CausalVaeFramePlan, FlowShiftPoint, Rope3dAudit, StreamingChunkPlan, StreamingChunkWindow,
  audit_3d_axial_rope, build_3d_axial_rope_tables, build_flow_shift_schedule, flow_shift_warp,
  plan_temporal_streaming_chunks, validate_causal_vae_frames,
};

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn test_sha256_nist_vectors() {
    assert_eq!(sha256_hex(b""), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    assert_eq!(
      sha256_hex(b"abc"),
      "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
  }

  #[test]
  fn test_fixture_sha256_lock_determinism_and_tamper_rejection() -> KinesisResult<()> {
    let loaded = load_default_locked_fixture()?;
    assert_eq!(loaded.sha256, KINESIS_V1_FIXTURE_SHA256);
    assert_eq!(loaded.fixture.weights.len(), 23);

    let st_bytes = pack_weights_to_safetensors_bytes(&loaded.fixture.weights)?;
    let st_bytes_repeat = pack_weights_to_safetensors_bytes(&loaded.fixture.weights)?;
    assert_eq!(st_bytes, st_bytes_repeat, "SafeTensors packing must be byte-deterministic");
    let report = inspect_safetensors_header(&st_bytes)?;
    assert_eq!(report.tensor_count, 23);
    assert!(report.total_f32_params > 19_000);
    assert!(report.total_bytes > report.header_json_bytes + 8);

    // Reverse red gate: flipping 1 byte of the golden fixture must fail SHA-256 lock.
    let mut tampered = std::fs::read(&loaded.path)?;
    if let Some(first) = tampered.first_mut() {
      *first ^= 0x01;
    }
    let tamper_res = load_fixture_from_bytes(&tampered, Some(KINESIS_V1_FIXTURE_SHA256));
    assert!(tamper_res.is_err(), "tampered fixture must be rejected");
    Ok(())
  }

  #[test]
  fn test_causal_vae_4k_plus_1_rule_and_reverse_red_gate() -> KinesisResult<()> {
    // Green gates: standard Wan2.1 / HunyuanVideo 4k+1 clip lengths.
    assert_eq!(validate_causal_vae_frames(1)?.latent_frames, 1);
    assert_eq!(validate_causal_vae_frames(17)?.latent_frames, 5);
    assert_eq!(validate_causal_vae_frames(49)?.latent_frames, 13);
    assert_eq!(validate_causal_vae_frames(81)?.latent_frames, 21);

    // Reverse red gate: 48 frames violates 4k+1 and triggers tail-frame black flicker.
    assert!(validate_causal_vae_frames(0).is_err());
    assert!(validate_causal_vae_frames(48).is_err());
    assert!(validate_causal_vae_frames(24).is_err());
    Ok(())
  }

  #[test]
  fn test_flow_shift_warp_and_streaming_chunk_plan() -> KinesisResult<()> {
    let t_half = flow_shift_warp(0.5, 5.0)?;
    assert!((t_half - (2.5 / 3.0)).abs() < 1e-6);
    assert!(t_half > 0.5, "shift_s > 1 must bias steps toward high-noise regime");
    assert_eq!(flow_shift_warp(0.0, 5.0)?, 0.0);
    assert_eq!(flow_shift_warp(1.0, 5.0)?, 1.0);
    assert!(flow_shift_warp(-0.1, 5.0).is_err());
    assert!(flow_shift_warp(0.5, 0.0).is_err());

    let sched = build_flow_shift_schedule(8, 5.0)?;
    assert_eq!(sched.len(), 8);
    assert_eq!(sched[0].t_shifted, 1.0);

    let plan = plan_temporal_streaming_chunks(6, 2, 3)?;
    assert_eq!(plan.overlap_frames, 2);
    assert_eq!(plan.windows.len(), 3);
    assert_eq!(plan.peak_padded_frames, 4);
    assert_eq!(plan.peak_frame_reduction_pct, 50.0);
    assert!(plan_temporal_streaming_chunks(6, 0, 3).is_err());
    Ok(())
  }

  #[test]
  fn test_3d_axial_rope_orthogonality_and_odd_axis_rejection() -> KinesisResult<()> {
    let audit = audit_3d_axial_rope(6, 2, 2, [4, 2, 2], 100.0)?;
    assert_eq!(audit.num_tokens, 24);
    assert_eq!(audit.half_dim, 4);
    assert!(audit.max_unit_circle_err < 1e-6);
    assert!(audit.max_norm_preservation_err < 1e-6);

    // Reverse red gate: odd axis dimension breaks complex rotation pairing.
    assert!(build_3d_axial_rope_tables(6, 2, 2, [3, 2, 2], 100.0).is_err());
    assert!(build_3d_axial_rope_tables(6, 2, 2, [4, 2, 2], 1.0).is_err());
    Ok(())
  }

  #[test]
  fn test_parity_gate_rejects_drift_and_nan() {
    assert!(max_abs_diff(&[1.0, f32::NAN], &[1.0, 1.0]).is_err());
    assert!(max_abs_diff(&[1.0], &[1.0, 2.0]).is_err());
    let bad = ParityReport {
      stem_feat_max_abs_err: 0.0,
      t_shifted_max_abs_err: 0.0,
      v_pred_max_abs_err: 2.5e-5,
      z_denoised_max_abs_err: 0.0,
      v_pred_nolora_max_abs_err: 0.0,
      jev_logits_max_abs_err: 0.0,
      jev_probs_max_abs_err: 0.0,
      jev_score_max_abs_err: 0.0,
    };
    assert!(assert_parity_under_limit("probe", &bad, 1.0e-5).is_err());
  }
}
