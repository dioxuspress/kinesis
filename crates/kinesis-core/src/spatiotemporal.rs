use serde::Serialize;

use crate::error::{KinesisError, KinesisResult};

#[derive(Debug, Clone, Serialize)]
pub struct CausalVaeFramePlan {
  pub pixel_frames: usize,
  pub latent_frames: usize,
  pub temporal_stride: usize,
  pub temporal_compression_ratio: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct StreamingChunkWindow {
  pub chunk_index: usize,
  pub start_frame: usize,
  pub frame_len: usize,
  pub cache_prefix_frames: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct StreamingChunkPlan {
  pub total_t: usize,
  pub chunk_t: usize,
  pub kernel_t: usize,
  pub overlap_frames: usize,
  pub windows: Vec<StreamingChunkWindow>,
  pub peak_padded_frames: usize,
  pub peak_frame_reduction_pct: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct FlowShiftPoint {
  pub step_index: usize,
  pub t_raw: f32,
  pub t_shifted: f32,
  pub delta_vs_linear: f32,
}

#[derive(Debug, Clone, Serialize)]
pub struct Rope3dAudit {
  pub grid_t: usize,
  pub grid_h: usize,
  pub grid_w: usize,
  pub num_tokens: usize,
  pub axes_dim: [usize; 3],
  pub half_dim: usize,
  pub theta: f32,
  pub max_unit_circle_err: f32,
  pub max_norm_preservation_err: f32,
}

/// Validates the Causal 3D VAE `4k + 1` pixel-frame invariant (e.g. Wan2.1 / HunyuanVideo).
///
/// The first frame is encoded independently (`1` latent frame) and every subsequent group of `4`
/// pixel frames compresses into `1` latent frame. Passing non-`4k + 1` clips (such as `48` frames)
/// truncates or zero-pads the tail quartet and triggers end-of-clip dark flicker.
pub fn validate_causal_vae_frames(pixel_frames: usize) -> KinesisResult<CausalVaeFramePlan> {
  if pixel_frames == 0 || !(pixel_frames - 1).is_multiple_of(4) {
    let nearest_low = if pixel_frames > 1 { ((pixel_frames - 1) / 4) * 4 + 1 } else { 1 };
    let nearest_high = nearest_low + 4;
    return Err(KinesisError::InvalidInput(format!(
      "Causal 3D VAE requires pixel_frames = 4k + 1 (got {pixel_frames}; nearest valid counts are {nearest_low} or {nearest_high})"
    )));
  }
  let latent_frames = 1 + (pixel_frames - 1) / 4;
  let ratio = (pixel_frames as f64) / (latent_frames as f64);
  Ok(CausalVaeFramePlan {
    pixel_frames,
    latent_frames,
    temporal_stride: 4,
    temporal_compression_ratio: (ratio * 1000.0).round() / 1000.0,
  })
}

/// Plans deterministic temporal micro-chunks with `conv_cache` overlap (`kernel_t - 1`) for
/// streaming `CausalConv3d` inference.
pub fn plan_temporal_streaming_chunks(
  total_t: usize,
  chunk_t: usize,
  kernel_t: usize,
) -> KinesisResult<StreamingChunkPlan> {
  if total_t == 0 || chunk_t == 0 || kernel_t < 2 {
    return Err(KinesisError::InvalidInput(format!(
      "invalid streaming chunk plan: total_t={total_t}, chunk_t={chunk_t}, kernel_t={kernel_t}"
    )));
  }
  let overlap = kernel_t - 1;
  let mut windows = Vec::new();
  let mut t0 = 0_usize;
  let mut chunk_index = 0_usize;
  let mut peak_padded = 0_usize;

  while t0 < total_t {
    let len = (total_t - t0).min(chunk_t);
    let padded = len + overlap;
    if padded > peak_padded {
      peak_padded = padded;
    }
    windows.push(StreamingChunkWindow {
      chunk_index,
      start_frame: t0,
      frame_len: len,
      cache_prefix_frames: overlap,
    });
    t0 += len;
    chunk_index += 1;
  }

  let monolithic_padded = total_t + overlap;
  let reduction_pct = if monolithic_padded > peak_padded {
    ((monolithic_padded - peak_padded) as f64 / monolithic_padded as f64) * 100.0
  } else {
    0.0
  };

  Ok(StreamingChunkPlan {
    total_t,
    chunk_t,
    kernel_t,
    overlap_frames: overlap,
    windows,
    peak_padded_frames: peak_padded,
    peak_frame_reduction_pct: (reduction_pct * 100.0).round() / 100.0,
  })
}

/// Rectified Flow resolution-aware timestep warp: `t' = s * t / (1 + (s - 1) * t)`.
pub fn flow_shift_warp(t_raw: f32, shift_s: f32) -> KinesisResult<f32> {
  if !t_raw.is_finite() || !(0.0..=1.0).contains(&t_raw) {
    return Err(KinesisError::InvalidInput(format!("t_raw ({t_raw}) must lie in [0.0, 1.0]")));
  }
  if !shift_s.is_finite() || shift_s <= 0.0 {
    return Err(KinesisError::InvalidInput(format!("shift_s ({shift_s}) must be finite and > 0")));
  }
  Ok((shift_s * t_raw) / (1.0_f32 + (shift_s - 1.0_f32) * t_raw))
}

/// Builds a descending `steps`-point Rectified Flow schedule from `t = 1.0` down to `t > 0.0`.
pub fn build_flow_shift_schedule(steps: usize, shift_s: f32) -> KinesisResult<Vec<FlowShiftPoint>> {
  if steps == 0 {
    return Err(KinesisError::InvalidInput("steps must be > 0".to_string()));
  }
  let mut out = Vec::with_capacity(steps);
  for idx in 0..steps {
    let t_raw = 1.0_f32 - (idx as f32) / (steps as f32);
    let t_shifted = flow_shift_warp(t_raw, shift_s)?;
    out.push(FlowShiftPoint {
      step_index: idx,
      t_raw: (t_raw * 10_000.0).round() / 10_000.0,
      t_shifted: (t_shifted * 10_000.0).round() / 10_000.0,
      delta_vs_linear: ((t_shifted - t_raw) * 10_000.0).round() / 10_000.0,
    });
  }
  Ok(out)
}

/// Builds `[T, H, W]` orthogonal 3D Axial RoPE cosine and sine tables in row-major
/// `[T * gH * gW, (d_t + d_h + d_w) / 2]` order.
pub fn build_3d_axial_rope_tables(
  grid_t: usize,
  grid_h: usize,
  grid_w: usize,
  axes_dim: [usize; 3],
  theta: f32,
) -> KinesisResult<(Vec<f32>, Vec<f32>)> {
  if grid_t == 0 || grid_h == 0 || grid_w == 0 {
    return Err(KinesisError::InvalidInput(format!(
      "3D RoPE grid dimensions must all be > 0, got ({grid_t}, {grid_h}, {grid_w})"
    )));
  }
  let [d_t, d_h, d_w] = axes_dim;
  if d_t == 0
    || d_h == 0
    || d_w == 0
    || !d_t.is_multiple_of(2)
    || !d_h.is_multiple_of(2)
    || !d_w.is_multiple_of(2)
  {
    return Err(KinesisError::InvalidInput(format!(
      "axes_dim must all be positive even integers, got {axes_dim:?}"
    )));
  }
  if !theta.is_finite() || theta <= 1.0 {
    return Err(KinesisError::InvalidInput(format!("rope theta ({theta}) must be > 1.0")));
  }

  let make_inv_freq = |dim: usize| -> Vec<f32> {
    (0..dim).step_by(2).map(|k| 1.0_f32 / theta.powf((k as f32) / (dim as f32))).collect()
  };
  let inv_t = make_inv_freq(d_t);
  let inv_h = make_inv_freq(d_h);
  let inv_w = make_inv_freq(d_w);

  let half_total = (d_t + d_h + d_w) / 2;
  let total = grid_t * grid_h * grid_w * half_total;
  let mut cos_out = Vec::with_capacity(total);
  let mut sin_out = Vec::with_capacity(total);

  for pt in 0..grid_t {
    for ph in 0..grid_h {
      for pw in 0..grid_w {
        for &f in &inv_t {
          let a = (pt as f32) * f;
          cos_out.push(a.cos());
          sin_out.push(a.sin());
        }
        for &f in &inv_h {
          let a = (ph as f32) * f;
          cos_out.push(a.cos());
          sin_out.push(a.sin());
        }
        for &f in &inv_w {
          let a = (pw as f32) * f;
          cos_out.push(a.cos());
          sin_out.push(a.sin());
        }
      }
    }
  }
  Ok((cos_out, sin_out))
}

/// Audits unit-circle identity (`cos^2 + sin^2 == 1`) and 2D rotational norm preservation across
/// every spatiotemporal coordinate of the 3D Axial RoPE table.
pub fn audit_3d_axial_rope(
  grid_t: usize,
  grid_h: usize,
  grid_w: usize,
  axes_dim: [usize; 3],
  theta: f32,
) -> KinesisResult<Rope3dAudit> {
  let (cos_tab, sin_tab) = build_3d_axial_rope_tables(grid_t, grid_h, grid_w, axes_dim, theta)?;
  let half_dim = (axes_dim[0] + axes_dim[1] + axes_dim[2]) / 2;
  let num_tokens = grid_t * grid_h * grid_w;
  let mut max_unit_err = 0.0_f32;
  let mut max_norm_err = 0.0_f32;

  for (idx, (&c, &s)) in cos_tab.iter().zip(sin_tab.iter()).enumerate() {
    let unit_err = (c * c + s * s - 1.0_f32).abs();
    if unit_err > max_unit_err {
      max_unit_err = unit_err;
    }
    let u0 = ((idx % 7) as f32) * 0.37 - 1.1;
    let u1 = ((idx % 5) as f32) * 0.43 + 0.25;
    let r0 = u0 * c - u1 * s;
    let r1 = u0 * s + u1 * c;
    let norm_err = ((r0 * r0 + r1 * r1).sqrt() - (u0 * u0 + u1 * u1).sqrt()).abs();
    if norm_err > max_norm_err {
      max_norm_err = norm_err;
    }
  }

  Ok(Rope3dAudit {
    grid_t,
    grid_h,
    grid_w,
    num_tokens,
    axes_dim,
    half_dim,
    theta,
    max_unit_circle_err: max_unit_err,
    max_norm_preservation_err: max_norm_err,
  })
}
