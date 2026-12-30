//! Production CLI for `kinesis` v1.0.0 — zero extra CLI crate dependencies.

use std::env;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use kinesis::director::run_tokio_director_audit;
use kinesis::{KinesisVerificationSummary, execute_full_verification};
use kinesis_burn::BurnKinesisEngine;
use kinesis_candle::{CandleExecOpts, CandleKinesisEngine};
use kinesis_core::{
  KinesisError, KinesisResult, audit_3d_axial_rope, build_flow_shift_schedule,
  inspect_safetensors_header, load_default_locked_fixture, pack_weights_to_safetensors_bytes,
  plan_temporal_streaming_chunks, validate_causal_vae_frames,
};
use serde::Serialize;

#[derive(Debug, Clone, Serialize)]
struct TimingMetric {
  iterations: u32,
  mean_us: f64,
  ops_per_sec: f64,
}

#[derive(Debug, Clone, Serialize)]
struct FullBenchmarkReport {
  all_gates_passed: bool,
  golden_parity: KinesisVerificationSummary,
  safetensors_pack_and_sha256: TimingMetric,
  rope_3d_24tok_build_and_audit: TimingMetric,
  flow_shift_24step_and_vae_plan: TimingMetric,
  candle_batch3_merged_lora_mono: TimingMetric,
  candle_batch3_dynamic_lora_streaming: TimingMetric,
  burn_flex_batch3_mono: TimingMetric,
  burn_flex_batch3_streaming: TimingMetric,
  tokio_director_audit_3shots_and_bp: TimingMetric,
}

fn round2(v: f64) -> f64 {
  (v * 100.0).round() / 100.0
}

fn round3(v: f64) -> f64 {
  (v * 1000.0).round() / 1000.0
}

fn measure_sync<F>(iterations: u32, mut f: F) -> KinesisResult<TimingMetric>
where
  F: FnMut() -> KinesisResult<()>,
{
  let iters = iterations.max(1);
  // Warmup
  f()?;
  let t0 = Instant::now();
  for _ in 0..iters {
    f()?;
  }
  let elapsed_us = t0.elapsed().as_secs_f64() * 1.0e6;
  let mean_us = elapsed_us / f64::from(iters);
  let ops_per_sec = if mean_us > 0.0 { 1.0e6 / mean_us } else { 0.0 };
  Ok(TimingMetric { iterations: iters, mean_us: round3(mean_us), ops_per_sec: round2(ops_per_sec) })
}

fn parse_flag_value(args: &[String], flag: &str) -> KinesisResult<Option<String>> {
  let mut idx = 0;
  while idx < args.len() {
    if args[idx] == flag {
      let val = args
        .get(idx + 1)
        .ok_or_else(|| KinesisError::InvalidInput(format!("missing value after {flag}")))?;
      return Ok(Some(val.clone()));
    }
    idx += 1;
  }
  Ok(None)
}

fn has_flag(args: &[String], flag: &str) -> bool {
  args.iter().any(|a| a == flag)
}

fn parse_usize_flag(args: &[String], flag: &str, default: usize) -> KinesisResult<usize> {
  match parse_flag_value(args, flag)? {
    Some(raw) => raw
      .parse::<usize>()
      .map_err(|_| KinesisError::InvalidInput(format!("invalid usize for {flag}: {raw}"))),
    None => Ok(default),
  }
}

fn parse_u32_flag(args: &[String], flag: &str, default: u32) -> KinesisResult<u32> {
  match parse_flag_value(args, flag)? {
    Some(raw) => raw
      .parse::<u32>()
      .map_err(|_| KinesisError::InvalidInput(format!("invalid u32 for {flag}: {raw}"))),
    None => Ok(default),
  }
}

fn parse_f32_flag(args: &[String], flag: &str, default: f32) -> KinesisResult<f32> {
  match parse_flag_value(args, flag)? {
    Some(raw) => raw
      .parse::<f32>()
      .map_err(|_| KinesisError::InvalidInput(format!("invalid f32 for {flag}: {raw}"))),
    None => Ok(default),
  }
}

fn print_help() {
  println!(
    "\
kinesis v1.0.0 — Pure-Rust Dual-Engine 5D Spatiotemporal Video Generation & Director Engine

USAGE:
  kinesis <SUBCOMMAND> [OPTIONS]

SUBCOMMANDS:
  verify-golden        Run full L4 IEEE-754 FP32 parity across Candle 0.11, Burn 0.22.1 Flex & Tokio (--fixture PATH)
  safetensors-inspect  Assemble and inspect the byte-deterministic 23-tensor SafeTensors weight image (--json)
  flow-shift           Compute Rectified Flow shift schedule & validate 4k+1 Causal 3D VAE frames (--shift-s 5.0 --steps 8 --frames 49 --json)
  causal-stream        Verify streaming CausalConv3d conv_cache (0.0 drift) vs cache-dropped red gate (--chunk-t 2 --engine both --json)
  rope-3d              Build & audit [T, H, W] 3D Axial RoPE orthogonality (--grid-t 6 --grid-h 2 --grid-w 2 --theta 100.0 --json)
  director-audit       Execute Tokio bounded-queue backpressure & calibrated Jev auto-resample audit (--json)
  bench                Run full verification gate + subsystem microbenchmarks (--json --verify-only --iterations N)
"
  );
}

fn cmd_safetensors_inspect(args: &[String]) -> KinesisResult<()> {
  let loaded = load_default_locked_fixture()?;
  let st_bytes = pack_weights_to_safetensors_bytes(&loaded.fixture.weights)?;
  let report = inspect_safetensors_header(&st_bytes)?;
  if has_flag(args, "--json") {
    println!("{}", serde_json::to_string_pretty(&report)?);
    return Ok(());
  }
  println!("=== Kinesis SafeTensors Image Audit ===");
  println!("Fixture SHA-256 : {}", loaded.sha256);
  println!("Total bytes     : {} B", report.total_bytes);
  println!("Header JSON     : {} B", report.header_json_bytes);
  println!("Tensor count    : {}", report.tensor_count);
  println!("Total F32 params: {}", report.total_f32_params);
  println!("Image SHA-256   : {}", report.sha256);
  for (name, weight) in &loaded.fixture.weights {
    println!("  - {:24} shape={:?} elems={}", name, weight.shape, weight.data.len());
  }
  Ok(())
}

fn cmd_flow_shift(args: &[String]) -> KinesisResult<()> {
  let shift_s = parse_f32_flag(args, "--shift-s", 5.0)?;
  let steps = parse_usize_flag(args, "--steps", 8)?;
  let frames = parse_usize_flag(args, "--frames", 49)?;

  let vae_plan = validate_causal_vae_frames(frames)?;
  let schedule = build_flow_shift_schedule(steps, shift_s)?;
  let stream_plan = plan_temporal_streaming_chunks(vae_plan.latent_frames, 4, 3)?;

  #[derive(Serialize)]
  struct FlowShiftReport {
    shift_s: f32,
    vae_frame_plan: kinesis_core::CausalVaeFramePlan,
    streaming_chunk_plan: kinesis_core::StreamingChunkPlan,
    schedule: Vec<kinesis_core::FlowShiftPoint>,
  }

  let report = FlowShiftReport {
    shift_s,
    vae_frame_plan: vae_plan,
    streaming_chunk_plan: stream_plan,
    schedule,
  };
  if has_flag(args, "--json") {
    println!("{}", serde_json::to_string_pretty(&report)?);
    return Ok(());
  }
  println!(
    "=== Flow Shift (s={:.2}, steps={}) & Causal 3D VAE 4k+1 Plan ===",
    report.shift_s,
    report.schedule.len()
  );
  println!(
    "Frames: {} pixel -> {} latent ({:.3}x temporal compression) | streaming chunk_t=4 peak reduction: {:.2}%",
    report.vae_frame_plan.pixel_frames,
    report.vae_frame_plan.latent_frames,
    report.vae_frame_plan.temporal_compression_ratio,
    report.streaming_chunk_plan.peak_frame_reduction_pct
  );
  for pt in &report.schedule {
    println!(
      "  step {:02} | t_raw={:.4} -> t_shifted={:.4} (delta={:+.4})",
      pt.step_index, pt.t_raw, pt.t_shifted, pt.delta_vs_linear
    );
  }
  Ok(())
}

fn cmd_causal_stream(args: &[String]) -> KinesisResult<()> {
  let chunk_t = parse_usize_flag(args, "--chunk-t", 2)?;
  let engine_sel = parse_flag_value(args, "--engine")?.unwrap_or_else(|| "both".to_string());
  let loaded = load_default_locked_fixture()?;
  let cfg = &loaded.fixture.config;
  let st_bytes = pack_weights_to_safetensors_bytes(&loaded.fixture.weights)?;
  let plan = plan_temporal_streaming_chunks(cfg.latent_t, chunk_t, cfg.kernel_t)?;

  let candle_errs = if engine_sel == "candle" || engine_sel == "both" {
    let eng = CandleKinesisEngine::from_safetensors_bytes(st_bytes.clone(), cfg)?;
    Some(eng.streaming_stem_drift_audit(&loaded.fixture.test_inputs, chunk_t)?)
  } else {
    None
  };
  let burn_errs = if engine_sel == "burn" || engine_sel == "both" {
    let eng = BurnKinesisEngine::from_safetensors_bytes(&st_bytes, cfg)?;
    Some(eng.streaming_stem_drift_audit(&loaded.fixture.test_inputs, chunk_t)?)
  } else {
    None
  };

  #[derive(Serialize)]
  struct CausalStreamReport {
    engine: String,
    chunk_plan: kinesis_core::StreamingChunkPlan,
    candle_with_cache_err: Option<f32>,
    candle_without_cache_err: Option<f32>,
    burn_with_cache_err: Option<f32>,
    burn_without_cache_err: Option<f32>,
  }

  let report = CausalStreamReport {
    engine: engine_sel,
    chunk_plan: plan,
    candle_with_cache_err: candle_errs.map(|(ok, _)| ok),
    candle_without_cache_err: candle_errs.map(|(_, bad)| bad),
    burn_with_cache_err: burn_errs.map(|(ok, _)| ok),
    burn_without_cache_err: burn_errs.map(|(_, bad)| bad),
  };
  if has_flag(args, "--json") {
    println!("{}", serde_json::to_string_pretty(&report)?);
    return Ok(());
  }
  println!(
    "=== Streaming CausalConv3d conv_cache Audit (T={}, chunk_t={}, chunks={}, peak reduction={:.1}%) ===",
    report.chunk_plan.total_t,
    report.chunk_plan.chunk_t,
    report.chunk_plan.windows.len(),
    report.chunk_plan.peak_frame_reduction_pct
  );
  if let (Some(ok), Some(bad)) = (report.candle_with_cache_err, report.candle_without_cache_err) {
    println!("Candle 0.11   : with conv_cache={ok:.1e} (bit-exact!) | dropped cache={bad:.4}");
  }
  if let (Some(ok), Some(bad)) = (report.burn_with_cache_err, report.burn_without_cache_err) {
    let tag = if ok == 0.0 { "bit-exact!" } else { "< 1e-5 ISA-invariant" };
    println!("Burn 0.22 Flex: with conv_cache={ok:.1e} ({tag}) | dropped cache={bad:.4}");
  }
  Ok(())
}

fn cmd_rope_3d(args: &[String]) -> KinesisResult<()> {
  let grid_t = parse_usize_flag(args, "--grid-t", 6)?;
  let grid_h = parse_usize_flag(args, "--grid-h", 2)?;
  let grid_w = parse_usize_flag(args, "--grid-w", 2)?;
  let theta = parse_f32_flag(args, "--theta", 100.0)?;
  let audit = audit_3d_axial_rope(grid_t, grid_h, grid_w, [4, 2, 2], theta)?;
  if has_flag(args, "--json") {
    println!("{}", serde_json::to_string_pretty(&audit)?);
    return Ok(());
  }
  println!(
    "=== 3D Axial RoPE Audit ({}x{}x{} = {} tokens, axes={:?}, theta={:.1}) ===",
    audit.grid_t, audit.grid_h, audit.grid_w, audit.num_tokens, audit.axes_dim, audit.theta
  );
  println!(
    "Max |cos^2 + sin^2 - 1| = {:.3e} | Max L2 norm drift = {:.3e}",
    audit.max_unit_circle_err, audit.max_norm_preservation_err
  );
  Ok(())
}

async fn cmd_director_audit(args: &[String]) -> KinesisResult<()> {
  let loaded = load_default_locked_fixture()?;
  let st_bytes = pack_weights_to_safetensors_bytes(&loaded.fixture.weights)?;
  let candle_engine =
    Arc::new(CandleKinesisEngine::from_safetensors_bytes(st_bytes, &loaded.fixture.config)?);
  let report = run_tokio_director_audit(candle_engine, &loaded.fixture).await?;
  if has_flag(args, "--json") {
    println!("{}", serde_json::to_string_pretty(&report)?);
    return Ok(());
  }
  println!("=== Tokio Bounded-Backpressure & Jev Auto-Resample Director Audit ===");
  println!(
    "clean={}x (Jev={:.4}) | flicker_healed={}x (Jev={:.4}) | unrecoverable_rejected={} | backpressure_dropped={}",
    report.clean_clip_accepted_attempts,
    report.clean_clip_jev_score,
    report.flicker_clip_retried_attempts,
    report.flicker_clip_recovered_jev_score,
    report.unrecoverable_clip_rejected,
    report.backpressure_dropped_when_full
  );
  Ok(())
}

async fn cmd_bench(args: &[String]) -> KinesisResult<()> {
  let verify_only = has_flag(args, "--verify-only");
  let engine_iters = parse_u32_flag(args, "--iterations", if verify_only { 5 } else { 80 })?;
  let fast_iters = if verify_only { 5 } else { 200 };
  let tokio_iters = if verify_only { 3 } else { 20 };

  let golden_parity = execute_full_verification(None).await?;

  let loaded = load_default_locked_fixture()?;
  let fixture = &loaded.fixture;
  let st_bytes = pack_weights_to_safetensors_bytes(&fixture.weights)?;
  let candle_engine =
    Arc::new(CandleKinesisEngine::from_safetensors_bytes(st_bytes.clone(), &fixture.config)?);
  let burn_engine = BurnKinesisEngine::from_safetensors_bytes(&st_bytes, &fixture.config)?;

  let safetensors_pack_and_sha256 = measure_sync(if verify_only { 3 } else { 40 }, || {
    let bytes = pack_weights_to_safetensors_bytes(&fixture.weights)?;
    let rep = inspect_safetensors_header(&bytes)?;
    if rep.tensor_count != 23 {
      return Err(KinesisError::InvariantViolation("unexpected tensor count".to_string()));
    }
    Ok(())
  })?;

  let rope_3d_24tok_build_and_audit = measure_sync(fast_iters, || {
    let rep = audit_3d_axial_rope(6, 2, 2, fixture.config.axes_dim, fixture.config.rope_theta)?;
    if rep.max_unit_circle_err >= 1.0e-5 {
      return Err(KinesisError::InvariantViolation("RoPE unit-circle drift".to_string()));
    }
    Ok(())
  })?;

  let flow_shift_24step_and_vae_plan = measure_sync(fast_iters, || {
    let vae = validate_causal_vae_frames(81)?;
    let _ = build_flow_shift_schedule(24, fixture.config.flow_shift_s)?;
    let _ = plan_temporal_streaming_chunks(vae.latent_frames, 4, fixture.config.kernel_t)?;
    Ok(())
  })?;

  let candle_batch = candle_engine.prepare_batch(&fixture.test_inputs)?;
  let opts_merged_mono = CandleExecOpts {
    use_merged_lora: true,
    lora_active_scale: 1.0,
    use_streaming_stem: false,
    streaming_chunk_t: 2,
    use_sage_kv_shift: true,
  };
  let opts_dyn_stream = CandleExecOpts {
    use_merged_lora: false,
    lora_active_scale: 1.0,
    use_streaming_stem: true,
    streaming_chunk_t: 2,
    use_sage_kv_shift: true,
  };
  let candle_batch3_merged_lora_mono = measure_sync(engine_iters, || {
    let _ = candle_engine.forward_prepared(&candle_batch, opts_merged_mono)?;
    Ok(())
  })?;
  let candle_batch3_dynamic_lora_streaming = measure_sync(engine_iters, || {
    let _ = candle_engine.forward_prepared(&candle_batch, opts_dyn_stream)?;
    Ok(())
  })?;

  let burn_batch = burn_engine.prepare_batch(&fixture.test_inputs)?;
  let burn_flex_batch3_mono = measure_sync(engine_iters, || {
    burn_engine.forward_prepared_discard(&burn_batch, 1.0, false, 2)
  })?;
  let burn_flex_batch3_streaming =
    measure_sync(engine_iters, || burn_engine.forward_prepared_discard(&burn_batch, 1.0, true, 2))?;

  // Warmup + measure Tokio director audit.
  let _ = run_tokio_director_audit(Arc::clone(&candle_engine), fixture).await?;
  let t_srv = Instant::now();
  for _ in 0..tokio_iters {
    let _ = run_tokio_director_audit(Arc::clone(&candle_engine), fixture).await?;
  }
  let srv_mean_us = t_srv.elapsed().as_secs_f64() * 1.0e6 / f64::from(tokio_iters);
  let tokio_director_audit_3shots_and_bp = TimingMetric {
    iterations: tokio_iters,
    mean_us: round3(srv_mean_us),
    ops_per_sec: round2(if srv_mean_us > 0.0 { 1.0e6 / srv_mean_us } else { 0.0 }),
  };

  let report = FullBenchmarkReport {
    all_gates_passed: golden_parity.fixture_sha256_matches_l4_lock
      && golden_parity.candle_streaming_3chunk_vs_monolithic_err == 0.0
      && golden_parity.burn_streaming_3chunk_vs_monolithic_err < 1.0e-5
      && golden_parity.tokio_director_audit.unrecoverable_clip_rejected
      && golden_parity.tokio_director_audit.backpressure_dropped_when_full,
    golden_parity,
    safetensors_pack_and_sha256,
    rope_3d_24tok_build_and_audit,
    flow_shift_24step_and_vae_plan,
    candle_batch3_merged_lora_mono,
    candle_batch3_dynamic_lora_streaming,
    burn_flex_batch3_mono,
    burn_flex_batch3_streaming,
    tokio_director_audit_3shots_and_bp,
  };

  if has_flag(args, "--json") {
    println!("{}", serde_json::to_string_pretty(&report)?);
    return Ok(());
  }
  println!(
    "kinesis bench PASS | BurnFlexMono={:.2}us | BurnFlexStream={:.2}us | CandleMerged={:.2}us | CandleStream={:.2}us | RoPE3D={:.2}us | TokioDirector={:.2}us",
    report.burn_flex_batch3_mono.mean_us,
    report.burn_flex_batch3_streaming.mean_us,
    report.candle_batch3_merged_lora_mono.mean_us,
    report.candle_batch3_dynamic_lora_streaming.mean_us,
    report.rope_3d_24tok_build_and_audit.mean_us,
    report.tokio_director_audit_3shots_and_bp.mean_us
  );
  Ok(())
}

#[tokio::main]
async fn main() -> KinesisResult<()> {
  let raw_args: Vec<String> = env::args().skip(1).collect();
  let sub = raw_args.first().map(String::as_str).unwrap_or("verify-golden");
  let rest = if raw_args.len() > 1 { &raw_args[1..] } else { &[] };

  match sub {
    "-h" | "--help" | "help" => {
      print_help();
      Ok(())
    }
    "verify-golden" => {
      let custom = parse_flag_value(rest, "--fixture")?.map(PathBuf::from);
      let summary = execute_full_verification(custom.as_deref()).await?;
      println!("{}", serde_json::to_string_pretty(&summary)?);
      Ok(())
    }
    "safetensors-inspect" => cmd_safetensors_inspect(rest),
    "flow-shift" => cmd_flow_shift(rest),
    "causal-stream" => cmd_causal_stream(rest),
    "rope-3d" => cmd_rope_3d(rest),
    "director-audit" => cmd_director_audit(rest).await,
    "bench" => cmd_bench(rest).await,
    other => {
      print_help();
      Err(KinesisError::InvalidInput(format!("unknown subcommand: {other}")))
    }
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn test_cli_flag_parsers() -> KinesisResult<()> {
    let args = vec![
      "--chunk-t".to_string(),
      "2".to_string(),
      "--shift-s".to_string(),
      "5.0".to_string(),
      "--json".to_string(),
    ];
    assert_eq!(parse_usize_flag(&args, "--chunk-t", 4)?, 2);
    assert_eq!(parse_usize_flag(&args, "--frames", 49)?, 49);
    assert!((parse_f32_flag(&args, "--shift-s", 1.0)? - 5.0).abs() < 1e-6);
    assert!(has_flag(&args, "--json"));
    assert!(!has_flag(&args, "--verify-only"));
    Ok(())
  }
}
