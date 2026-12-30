//! Candle 0.11.0 native 5D spatiotemporal video generation & physical guardrail engine.
//!
//! Isolates `candle-core` and `candle-nn` with zero dependency on `burn` or `tokio`.

use candle_core::{D, DType, Device as CandleDevice, Module, Tensor as CandleTensor};
use candle_nn::{Conv2d, Conv2dConfig, Linear as CandleLinear, VarBuilder, ops as candle_ops};
use kinesis_core::{
  ForwardOutputs, KinesisBridgeConfig, KinesisError, KinesisResult, TestInputs,
  build_3d_axial_rope_tables, max_abs_diff, plan_temporal_streaming_chunks, validate_config,
  validate_inputs,
};

fn map_candle(err: candle_core::Error) -> KinesisError {
  KinesisError::Engine(format!("candle: {err}"))
}

#[derive(Debug, Clone, Copy)]
pub struct CandleExecOpts {
  pub use_merged_lora: bool,
  pub lora_active_scale: f32,
  pub use_streaming_stem: bool,
  pub streaming_chunk_t: usize,
  pub use_sage_kv_shift: bool,
}

impl Default for CandleExecOpts {
  fn default() -> Self {
    Self {
      use_merged_lora: false,
      lora_active_scale: 1.0,
      use_streaming_stem: false,
      streaming_chunk_t: 2,
      use_sage_kv_shift: true,
    }
  }
}

pub struct CandleForwardPack {
  pub stem_feat: CandleTensor,
  pub t_shifted: CandleTensor,
  pub v_pred: CandleTensor,
  pub z_denoised: CandleTensor,
  pub jev_logits: CandleTensor,
  pub jev_probs: CandleTensor,
  pub jev_score: CandleTensor,
}

#[derive(Debug, Clone)]
pub struct CandleAuditResult {
  pub outputs: ForwardOutputs,
  pub streaming_3chunk_vs_monolithic_err: f32,
  pub merged_vs_unmerged_lora_err: f32,
  pub sage_kv_shift_vs_raw_err: f32,
}

/// Pre-uploaded Candle CPU tensors for repeated low-overhead forward benchmarking.
pub struct CandleBatchInputs {
  z_noisy: CandleTensor,
  t_raw: CandleTensor,
  t_cond: CandleTensor,
}

pub struct CandleKinesisEngine {
  cfg: KinesisBridgeConfig,
  grid_t: usize,
  grid_h: usize,
  grid_w: usize,
  num_tokens: usize,
  head_dim: usize,
  // Decomposes 5D CausalConv3d weights [C_out, C_in, kT, 3, 3] into kT 2D spatial Conv2d slices
  // paired with a temporal frame boundary cache (`conv_cache`).
  stem_temporal_slices: Vec<Conv2d>,
  stem_bias_4d: CandleTensor,
  adaln_proj: CandleLinear,
  q_proj: CandleLinear,
  k_proj: CandleLinear,
  v_proj: CandleLinear,
  o_proj: CandleLinear,
  lora_q_a: CandleLinear,
  lora_q_b: CandleLinear,
  lora_v_a: CandleLinear,
  lora_v_b: CandleLinear,
  merged_q_proj: CandleLinear,
  merged_v_proj: CandleLinear,
  mlp_fc1: CandleLinear,
  mlp_fc2: CandleLinear,
  unpatch_proj: CandleLinear,
  flicker_proj: CandleLinear,
  jev_rms_w: CandleTensor,
  jev_head: CandleLinear,
  rope_cos: CandleTensor,
  rope_sin: CandleTensor,
  grades_row: CandleTensor,
  lora_scale: f64,
}

impl CandleKinesisEngine {
  pub fn from_safetensors_bytes(
    st_bytes: Vec<u8>,
    cfg: &KinesisBridgeConfig,
  ) -> KinesisResult<Self> {
    validate_config(cfg)?;
    let dev = CandleDevice::Cpu;
    let vb =
      VarBuilder::from_buffered_safetensors(st_bytes, DType::F32, &dev).map_err(map_candle)?;

    let grid_t = cfg.latent_t;
    let grid_h = cfg.latent_h / cfg.patch_hw;
    let grid_w = cfg.latent_w / cfg.patch_hw;
    let num_tokens = grid_t * grid_h * grid_w;
    let head_dim = cfg.d_model / cfg.num_heads;
    let out_patch_dim = cfg.in_channels * cfg.patch_hw * cfg.patch_hw;
    let lora_scale = f64::from(cfg.lora_alpha) / (cfg.lora_r as f64);

    let stem_w5d = vb
      .get((cfg.d_model, cfg.in_channels, cfg.kernel_t, 3, 3), "causal_stem.weight")
      .map_err(map_candle)?;
    let stem_b1d = vb.get(cfg.d_model, "causal_stem.bias").map_err(map_candle)?;
    let stem_bias_4d = stem_b1d.reshape((1, cfg.d_model, 1, 1)).map_err(map_candle)?;

    let conv_cfg = Conv2dConfig { padding: 1, stride: cfg.patch_hw, ..Default::default() };
    let mut stem_temporal_slices = Vec::with_capacity(cfg.kernel_t);
    for tau in 0..cfg.kernel_t {
      let w_slice = stem_w5d
        .narrow(2, tau, 1)
        .and_then(|t| t.squeeze(2))
        .and_then(|t| t.contiguous())
        .map_err(map_candle)?;
      stem_temporal_slices.push(Conv2d::new(w_slice, None, conv_cfg));
    }

    let load_lin =
      |prefix: &str, d_out: usize, d_in: usize, has_bias: bool| -> KinesisResult<CandleLinear> {
        let w = vb.get((d_out, d_in), &format!("{prefix}.weight")).map_err(map_candle)?;
        let b = if has_bias {
          Some(vb.get(d_out, &format!("{prefix}.bias")).map_err(map_candle)?)
        } else {
          None
        };
        Ok(CandleLinear::new(w, b))
      };

    let adaln_proj = load_lin("adaln_proj", 6 * cfg.d_model, cfg.d_model, true)?;
    let q_w = vb.get((cfg.d_model, cfg.d_model), "q_proj.weight").map_err(map_candle)?;
    let k_w = vb.get((cfg.d_model, cfg.d_model), "k_proj.weight").map_err(map_candle)?;
    let v_w = vb.get((cfg.d_model, cfg.d_model), "v_proj.weight").map_err(map_candle)?;
    let o_w = vb.get((cfg.d_model, cfg.d_model), "o_proj.weight").map_err(map_candle)?;

    let q_a_w = vb.get((cfg.lora_r, cfg.d_model), "lora_q_a.weight").map_err(map_candle)?;
    let q_b_w = vb.get((cfg.d_model, cfg.lora_r), "lora_q_b.weight").map_err(map_candle)?;
    let v_a_w = vb.get((cfg.lora_r, cfg.d_model), "lora_v_a.weight").map_err(map_candle)?;
    let v_b_w = vb.get((cfg.d_model, cfg.lora_r), "lora_v_b.weight").map_err(map_candle)?;

    let merged_q_w = (&q_w
      + &(q_b_w.matmul(&q_a_w).map_err(map_candle)? * lora_scale).map_err(map_candle)?)
      .map_err(map_candle)?;
    let merged_v_w = (&v_w
      + &(v_b_w.matmul(&v_a_w).map_err(map_candle)? * lora_scale).map_err(map_candle)?)
      .map_err(map_candle)?;

    let mlp_fc1 = load_lin("mlp_fc1", cfg.d_mlp, cfg.d_model, true)?;
    let mlp_fc2 = load_lin("mlp_fc2", cfg.d_model, cfg.d_mlp, true)?;
    let unpatch_proj = load_lin("unpatch_proj", out_patch_dim, cfg.d_model, true)?;
    let flicker_proj = load_lin("flicker_proj", cfg.d_model, cfg.in_channels, true)?;
    let jev_rms_w = vb
      .get(cfg.d_model, "jev_rms_weight")
      .and_then(|t| t.reshape((1, cfg.d_model)))
      .map_err(map_candle)?;
    let jev_head = load_lin("jev_head", cfg.num_grades, cfg.d_model, true)?;

    let (cos_vec, sin_vec) =
      build_3d_axial_rope_tables(grid_t, grid_h, grid_w, cfg.axes_dim, cfg.rope_theta)?;
    let rope_cos = CandleTensor::from_vec(cos_vec, (1, 1, num_tokens, head_dim / 2, 1), &dev)
      .map_err(map_candle)?;
    let rope_sin = CandleTensor::from_vec(sin_vec, (1, 1, num_tokens, head_dim / 2, 1), &dev)
      .map_err(map_candle)?;
    let grade_vals: Vec<f32> = (0..cfg.num_grades).map(|g| g as f32).collect();
    let grades_row =
      CandleTensor::from_vec(grade_vals, (1, cfg.num_grades), &dev).map_err(map_candle)?;

    Ok(Self {
      cfg: cfg.clone(),
      grid_t,
      grid_h,
      grid_w,
      num_tokens,
      head_dim,
      stem_temporal_slices,
      stem_bias_4d,
      adaln_proj,
      q_proj: CandleLinear::new(q_w, None),
      k_proj: CandleLinear::new(k_w, None),
      v_proj: CandleLinear::new(v_w, None),
      o_proj: CandleLinear::new(o_w, None),
      lora_q_a: CandleLinear::new(q_a_w, None),
      lora_q_b: CandleLinear::new(q_b_w, None),
      lora_v_a: CandleLinear::new(v_a_w, None),
      lora_v_b: CandleLinear::new(v_b_w, None),
      merged_q_proj: CandleLinear::new(merged_q_w, None),
      merged_v_proj: CandleLinear::new(merged_v_w, None),
      mlp_fc1,
      mlp_fc2,
      unpatch_proj,
      flicker_proj,
      jev_rms_w,
      jev_head,
      rope_cos,
      rope_sin,
      grades_row,
      lora_scale,
    })
  }

  #[must_use]
  pub fn config(&self) -> &KinesisBridgeConfig {
    &self.cfg
  }

  fn ln_no_affine(&self, x: &CandleTensor) -> KinesisResult<CandleTensor> {
    let mean = x.mean_keepdim(D::Minus1).map_err(map_candle)?;
    let centered = x.broadcast_sub(&mean).map_err(map_candle)?;
    let var = centered.sqr().and_then(|t| t.mean_keepdim(D::Minus1)).map_err(map_candle)?;
    let inv_std = (var + self.cfg.norm_eps)
      .and_then(|t| t.sqrt())
      .and_then(|t| t.recip())
      .map_err(map_candle)?;
    centered.broadcast_mul(&inv_std).map_err(map_candle)
  }

  fn apply_rope_3d(&self, u: &CandleTensor, b: usize) -> KinesisResult<CandleTensor> {
    let half = self.head_dim / 2;
    let pairs = u.reshape((b, self.cfg.num_heads, self.num_tokens, half, 2)).map_err(map_candle)?;
    let u_even = pairs.narrow(4, 0, 1).map_err(map_candle)?;
    let u_odd = pairs.narrow(4, 1, 1).map_err(map_candle)?;
    let rot_even = (u_even.broadcast_mul(&self.rope_cos).map_err(map_candle)?
      - u_odd.broadcast_mul(&self.rope_sin).map_err(map_candle)?)
    .map_err(map_candle)?;
    let rot_odd = (u_even.broadcast_mul(&self.rope_sin).map_err(map_candle)?
      + u_odd.broadcast_mul(&self.rope_cos).map_err(map_candle)?)
    .map_err(map_candle)?;
    CandleTensor::cat(&[&rot_even, &rot_odd], 4)
      .and_then(|t| t.reshape((b, self.cfg.num_heads, self.num_tokens, self.head_dim)))
      .map_err(map_candle)
  }

  pub fn forward_causal_stem_chunk(
    &self,
    x_chunk: &CandleTensor,
    conv_cache: Option<&CandleTensor>,
  ) -> KinesisResult<(CandleTensor, CandleTensor)> {
    let b = x_chunk.dim(0).map_err(map_candle)?;
    let c_in = x_chunk.dim(1).map_err(map_candle)?;
    let t_chunk = x_chunk.dim(2).map_err(map_candle)?;
    let h = x_chunk.dim(3).map_err(map_candle)?;
    let w = x_chunk.dim(4).map_err(map_candle)?;
    let overlap = self.cfg.kernel_t - 1;

    let x_pad = match conv_cache {
      Some(cache) => CandleTensor::cat(&[cache, x_chunk], 2).map_err(map_candle)?,
      None => {
        let zeros = CandleTensor::zeros((b, c_in, overlap, h, w), DType::F32, x_chunk.device())
          .map_err(map_candle)?;
        CandleTensor::cat(&[&zeros, x_chunk], 2).map_err(map_candle)?
      }
    };
    let t_pad = x_pad.dim(2).map_err(map_candle)?;
    let next_cache =
      x_pad.narrow(2, t_pad - overlap, overlap).and_then(|t| t.contiguous()).map_err(map_candle)?;

    let mut out_frames = Vec::with_capacity(t_chunk);
    for ti in 0..t_chunk {
      let mut acc: Option<CandleTensor> = None;
      for (tau, conv2d_tau) in self.stem_temporal_slices.iter().enumerate() {
        let frame_in = x_pad
          .narrow(2, ti + tau, 1)
          .and_then(|t| t.squeeze(2))
          .and_then(|t| t.contiguous())
          .map_err(map_candle)?;
        let term = conv2d_tau.forward(&frame_in).map_err(map_candle)?;
        acc = Some(match acc {
          Some(prev) => (&prev + &term).map_err(map_candle)?,
          None => term,
        });
      }
      let frame_sum =
        acc.ok_or_else(|| KinesisError::InvariantViolation("empty kernel_t".to_string()))?;
      out_frames.push(frame_sum.broadcast_add(&self.stem_bias_4d).map_err(map_candle)?);
    }
    let out_5d = CandleTensor::stack(&out_frames, 2).map_err(map_candle)?;
    Ok((out_5d, next_cache))
  }

  pub fn forward_causal_stem_streaming(
    &self,
    z_noisy: &CandleTensor,
    chunk_t: usize,
    propagate_cache: bool,
  ) -> KinesisResult<CandleTensor> {
    let total_t = z_noisy.dim(2).map_err(map_candle)?;
    let plan = plan_temporal_streaming_chunks(total_t, chunk_t, self.cfg.kernel_t)?;
    let mut cache: Option<CandleTensor> = None;
    let mut pieces = Vec::with_capacity(plan.windows.len());
    for win in &plan.windows {
      let sub = z_noisy
        .narrow(2, win.start_frame, win.frame_len)
        .and_then(|t| t.contiguous())
        .map_err(map_candle)?;
      let active_cache = if propagate_cache { cache.as_ref() } else { None };
      let (out_c, next_c) = self.forward_causal_stem_chunk(&sub, active_cache)?;
      cache = Some(next_c);
      pieces.push(out_c);
    }
    let refs: Vec<&CandleTensor> = pieces.iter().collect();
    CandleTensor::cat(&refs, 2).map_err(map_candle)
  }

  pub fn forward_tensors(
    &self,
    z_noisy: &CandleTensor,
    t_raw: &CandleTensor,
    t_cond: &CandleTensor,
    opts: CandleExecOpts,
  ) -> KinesisResult<CandleForwardPack> {
    let b = z_noisy.dim(0).map_err(map_candle)?;
    let stem_feat = if opts.use_streaming_stem {
      self.forward_causal_stem_streaming(z_noisy, opts.streaming_chunk_t, true)?
    } else {
      self.forward_causal_stem_chunk(z_noisy, None)?.0
    };

    let tokens = stem_feat
      .permute([0_usize, 2, 3, 4, 1].as_slice())
      .and_then(|t| t.contiguous())
      .and_then(|t| t.reshape((b, self.num_tokens, self.cfg.d_model)))
      .map_err(map_candle)?;

    let s = f64::from(self.cfg.flow_shift_s);
    let denom = ((t_raw * (s - 1.0)).map_err(map_candle)? + 1.0).map_err(map_candle)?;
    let t_shifted = ((t_raw * s).map_err(map_candle)? / denom).map_err(map_candle)?;
    let cond_vec =
      t_cond.broadcast_add(&t_shifted.reshape((b, 1)).map_err(map_candle)?).map_err(map_candle)?;
    let mod_all = self
      .adaln_proj
      .forward(&candle_ops::silu(&cond_vec).map_err(map_candle)?)
      .and_then(|t| t.unsqueeze(1))
      .map_err(map_candle)?;
    let chunks = mod_all.chunk(6, D::Minus1).map_err(map_candle)?;
    let shift_msa =
      chunks.first().ok_or_else(|| KinesisError::InvariantViolation("missing shift_msa".into()))?;
    let scale_msa =
      chunks.get(1).ok_or_else(|| KinesisError::InvariantViolation("missing scale_msa".into()))?;
    let gate_msa =
      chunks.get(2).ok_or_else(|| KinesisError::InvariantViolation("missing gate_msa".into()))?;
    let shift_mlp =
      chunks.get(3).ok_or_else(|| KinesisError::InvariantViolation("missing shift_mlp".into()))?;
    let scale_mlp =
      chunks.get(4).ok_or_else(|| KinesisError::InvariantViolation("missing scale_mlp".into()))?;
    let gate_mlp =
      chunks.get(5).ok_or_else(|| KinesisError::InvariantViolation("missing gate_mlp".into()))?;

    let h_msa_in = self
      .ln_no_affine(&tokens)?
      .broadcast_mul(&(scale_msa + 1.0).map_err(map_candle)?)
      .and_then(|t| t.broadcast_add(shift_msa))
      .map_err(map_candle)?;

    let (q, v) = if opts.use_merged_lora {
      (
        self.merged_q_proj.forward(&h_msa_in).map_err(map_candle)?,
        self.merged_v_proj.forward(&h_msa_in).map_err(map_candle)?,
      )
    } else {
      let eff = self.lora_scale * f64::from(opts.lora_active_scale);
      let q_base = self.q_proj.forward(&h_msa_in).map_err(map_candle)?;
      let v_base = self.v_proj.forward(&h_msa_in).map_err(map_candle)?;
      if eff.abs() < 1e-12 {
        (q_base, v_base)
      } else {
        let q_lora = self
          .lora_q_b
          .forward(&self.lora_q_a.forward(&h_msa_in).map_err(map_candle)?)
          .map_err(map_candle)?;
        let v_lora = self
          .lora_v_b
          .forward(&self.lora_v_a.forward(&h_msa_in).map_err(map_candle)?)
          .map_err(map_candle)?;
        (
          (q_base + (q_lora * eff).map_err(map_candle)?).map_err(map_candle)?,
          (v_base + (v_lora * eff).map_err(map_candle)?).map_err(map_candle)?,
        )
      }
    };
    let k = self.k_proj.forward(&h_msa_in).map_err(map_candle)?;

    let qh = q
      .reshape((b, self.num_tokens, self.cfg.num_heads, self.head_dim))
      .and_then(|t| t.transpose(1, 2))
      .and_then(|t| t.contiguous())
      .map_err(map_candle)?;
    let kh = k
      .reshape((b, self.num_tokens, self.cfg.num_heads, self.head_dim))
      .and_then(|t| t.transpose(1, 2))
      .and_then(|t| t.contiguous())
      .map_err(map_candle)?;
    let vh = v
      .reshape((b, self.num_tokens, self.cfg.num_heads, self.head_dim))
      .and_then(|t| t.transpose(1, 2))
      .and_then(|t| t.contiguous())
      .map_err(map_candle)?;

    let q_rot = self.apply_rope_3d(&qh, b)?;
    let k_rot = self.apply_rope_3d(&kh, b)?;
    let attn_scale = 1.0_f64 / (self.head_dim as f64).sqrt();

    let ctx_heads = if opts.use_sage_kv_shift {
      let k_mean = k_rot.mean_keepdim(2).map_err(map_candle)?;
      let k_tilde = k_rot.broadcast_sub(&k_mean).map_err(map_candle)?;
      let v_mean = vh.mean_keepdim(2).map_err(map_candle)?;
      let v_tilde = vh.broadcast_sub(&v_mean).map_err(map_candle)?;
      let scores = (q_rot
        .matmul(&k_tilde.transpose(D::Minus2, D::Minus1).map_err(map_candle)?)
        .map_err(map_candle)?
        * attn_scale)
        .map_err(map_candle)?;
      let probs = candle_ops::softmax(&scores, D::Minus1).map_err(map_candle)?;
      probs.matmul(&v_tilde).and_then(|t| t.broadcast_add(&v_mean)).map_err(map_candle)?
    } else {
      let scores = (q_rot
        .matmul(&k_rot.transpose(D::Minus2, D::Minus1).map_err(map_candle)?)
        .map_err(map_candle)?
        * attn_scale)
        .map_err(map_candle)?;
      let probs = candle_ops::softmax(&scores, D::Minus1).map_err(map_candle)?;
      probs.matmul(&vh).map_err(map_candle)?
    };

    let ctx = ctx_heads
      .transpose(1, 2)
      .and_then(|t| t.contiguous())
      .and_then(|t| t.reshape((b, self.num_tokens, self.cfg.d_model)))
      .map_err(map_candle)?;
    let h1 = (&tokens
      + &gate_msa
        .broadcast_mul(&self.o_proj.forward(&ctx).map_err(map_candle)?)
        .map_err(map_candle)?)
      .map_err(map_candle)?;

    let h_mlp_in = self
      .ln_no_affine(&h1)?
      .broadcast_mul(&(scale_mlp + 1.0).map_err(map_candle)?)
      .and_then(|t| t.broadcast_add(shift_mlp))
      .map_err(map_candle)?;
    let mlp_out = self
      .mlp_fc2
      .forward(
        &candle_ops::silu(&self.mlp_fc1.forward(&h_mlp_in).map_err(map_candle)?)
          .map_err(map_candle)?,
      )
      .map_err(map_candle)?;
    let h2 = (&h1 + &gate_mlp.broadcast_mul(&mlp_out).map_err(map_candle)?).map_err(map_candle)?;

    let v_patch = self.unpatch_proj.forward(&self.ln_no_affine(&h2)?).map_err(map_candle)?;
    let v_7d = v_patch
      .reshape(
        &[
          b,
          self.grid_t,
          self.grid_h,
          self.grid_w,
          self.cfg.in_channels,
          self.cfg.patch_hw,
          self.cfg.patch_hw,
        ][..],
      )
      .map_err(map_candle)?;
    let v_pred = v_7d
      .permute([0_usize, 4, 1, 2, 5, 3, 6].as_slice())
      .and_then(|t| t.contiguous())
      .and_then(|t| {
        t.reshape((
          b,
          self.cfg.in_channels,
          self.cfg.latent_t,
          self.cfg.latent_h,
          self.cfg.latent_w,
        ))
      })
      .map_err(map_candle)?;

    let dt_step = (&t_shifted * f64::from(self.cfg.base_dt))
      .and_then(|t| t.reshape((b, 1, 1, 1, 1)))
      .map_err(map_candle)?;
    let z_denoised =
      (z_noisy - v_pred.broadcast_mul(&dt_step).map_err(map_candle)?).map_err(map_candle)?;

    let mid_t = self.cfg.latent_t - 2;
    let z_t2 = z_denoised.narrow(2, 2, mid_t).map_err(map_candle)?;
    let z_t1 = z_denoised.narrow(2, 1, mid_t).map_err(map_candle)?;
    let z_t0 = z_denoised.narrow(2, 0, mid_t).map_err(map_candle)?;
    let lap_t = ((&z_t2 - &(&z_t1 * 2.0).map_err(map_candle)?).map_err(map_candle)? + &z_t0)
      .and_then(|t| t.abs())
      .and_then(|t| t.mean(4))
      .and_then(|t| t.mean(3))
      .and_then(|t| t.mean(2))
      .map_err(map_candle)?;

    let pooled = (&h2.mean(1).map_err(map_candle)?
      + &self.flicker_proj.forward(&lap_t).map_err(map_candle)?)
      .map_err(map_candle)?;
    let rms_inv = (pooled.sqr().and_then(|t| t.mean_keepdim(D::Minus1)).map_err(map_candle)?
      + self.cfg.norm_eps)
      .and_then(|t| t.sqrt())
      .and_then(|t| t.recip())
      .map_err(map_candle)?;
    let jev_normed = pooled
      .broadcast_mul(&rms_inv)
      .and_then(|t| t.broadcast_mul(&self.jev_rms_w))
      .map_err(map_candle)?;
    let jev_logits = self.jev_head.forward(&jev_normed).map_err(map_candle)?;
    let jev_probs = candle_ops::softmax(
      &(&jev_logits / f64::from(self.cfg.calibrated_temperature)).map_err(map_candle)?,
      D::Minus1,
    )
    .map_err(map_candle)?;
    let jev_score = jev_probs
      .broadcast_mul(&self.grades_row)
      .and_then(|t| t.sum(D::Minus1))
      .map_err(map_candle)?;

    Ok(CandleForwardPack {
      stem_feat,
      t_shifted,
      v_pred,
      z_denoised,
      jev_logits,
      jev_probs,
      jev_score,
    })
  }

  pub fn prepare_batch(&self, inputs: &TestInputs) -> KinesisResult<CandleBatchInputs> {
    validate_inputs(&self.cfg, inputs)?;
    let dev = CandleDevice::Cpu;
    let b = inputs.batch_size;
    let z_noisy = CandleTensor::from_vec(
      inputs.z_noisy_bcthw.clone(),
      (b, self.cfg.in_channels, self.cfg.latent_t, self.cfg.latent_h, self.cfg.latent_w),
      &dev,
    )
    .map_err(map_candle)?;
    let t_raw = CandleTensor::from_vec(inputs.t_raw.clone(), b, &dev).map_err(map_candle)?;
    let t_cond = CandleTensor::from_vec(inputs.t_cond.clone(), (b, self.cfg.d_model), &dev)
      .map_err(map_candle)?;
    Ok(CandleBatchInputs { z_noisy, t_raw, t_cond })
  }

  pub fn forward_prepared(
    &self,
    batch: &CandleBatchInputs,
    opts: CandleExecOpts,
  ) -> KinesisResult<CandleForwardPack> {
    self.forward_tensors(&batch.z_noisy, &batch.t_raw, &batch.t_cond, opts)
  }

  /// Evaluates a single video clip (`B = 1`) with streaming `conv_cache` + SageAttention K/V shift
  /// enabled, returning its temperature-calibrated `Jev` physical quality score.
  pub fn evaluate_single_clip_jev(
    &self,
    z_bcthw: &[f32],
    t_raw: f32,
    t_cond: &[f32],
    lora_scale: f32,
  ) -> KinesisResult<f32> {
    let expected_z =
      self.cfg.in_channels * self.cfg.latent_t * self.cfg.latent_h * self.cfg.latent_w;
    if z_bcthw.len() != expected_z {
      return Err(KinesisError::ShapeMismatch(format!(
        "single-clip z_bcthw expected {expected_z} elements, got {}",
        z_bcthw.len()
      )));
    }
    if t_cond.len() != self.cfg.d_model {
      return Err(KinesisError::ShapeMismatch(format!(
        "single-clip t_cond expected {} elements, got {}",
        self.cfg.d_model,
        t_cond.len()
      )));
    }
    let dev = CandleDevice::Cpu;
    let z = CandleTensor::from_vec(
      z_bcthw.to_vec(),
      (1, self.cfg.in_channels, self.cfg.latent_t, self.cfg.latent_h, self.cfg.latent_w),
      &dev,
    )
    .map_err(map_candle)?;
    let tr = CandleTensor::from_vec(vec![t_raw], 1, &dev).map_err(map_candle)?;
    let tc =
      CandleTensor::from_vec(t_cond.to_vec(), (1, self.cfg.d_model), &dev).map_err(map_candle)?;
    let pack = self.forward_tensors(
      &z,
      &tr,
      &tc,
      CandleExecOpts {
        use_merged_lora: false,
        lora_active_scale: lora_scale,
        use_streaming_stem: true,
        streaming_chunk_t: 2,
        use_sage_kv_shift: true,
      },
    )?;
    let scores =
      pack.jev_score.flatten_all().and_then(|t| t.to_vec1::<f32>()).map_err(map_candle)?;
    scores
      .first()
      .copied()
      .ok_or_else(|| KinesisError::InvariantViolation("missing jev score".to_string()))
  }

  /// Compares monolithic `CausalConv3d` stem output against temporal micro-chunk streaming
  /// `(with_conv_cache_err, without_conv_cache_err)`.
  pub fn streaming_stem_drift_audit(
    &self,
    inputs: &TestInputs,
    chunk_t: usize,
  ) -> KinesisResult<(f32, f32)> {
    let batch = self.prepare_batch(inputs)?;
    let mono = self
      .forward_causal_stem_chunk(&batch.z_noisy, None)?
      .0
      .flatten_all()
      .and_then(|t| t.to_vec1::<f32>())
      .map_err(map_candle)?;
    let with_cache = self
      .forward_causal_stem_streaming(&batch.z_noisy, chunk_t, true)?
      .flatten_all()
      .and_then(|t| t.to_vec1::<f32>())
      .map_err(map_candle)?;
    let without_cache = self
      .forward_causal_stem_streaming(&batch.z_noisy, chunk_t, false)?
      .flatten_all()
      .and_then(|t| t.to_vec1::<f32>())
      .map_err(map_candle)?;
    Ok((max_abs_diff(&with_cache, &mono)?, max_abs_diff(&without_cache, &mono)?))
  }

  pub fn run_full_audit(&self, inputs: &TestInputs) -> KinesisResult<CandleAuditResult> {
    let batch = self.prepare_batch(inputs)?;
    let mono = self.forward_prepared(
      &batch,
      CandleExecOpts {
        use_merged_lora: false,
        lora_active_scale: 1.0,
        use_streaming_stem: false,
        streaming_chunk_t: 2,
        use_sage_kv_shift: true,
      },
    )?;
    let stream = self.forward_prepared(
      &batch,
      CandleExecOpts {
        use_merged_lora: false,
        lora_active_scale: 1.0,
        use_streaming_stem: true,
        streaming_chunk_t: 2,
        use_sage_kv_shift: true,
      },
    )?;
    let merged = self.forward_prepared(
      &batch,
      CandleExecOpts {
        use_merged_lora: true,
        lora_active_scale: 1.0,
        use_streaming_stem: false,
        streaming_chunk_t: 2,
        use_sage_kv_shift: true,
      },
    )?;
    let raw_attn = self.forward_prepared(
      &batch,
      CandleExecOpts {
        use_merged_lora: false,
        lora_active_scale: 1.0,
        use_streaming_stem: false,
        streaming_chunk_t: 2,
        use_sage_kv_shift: false,
      },
    )?;
    let nolora = self.forward_prepared(
      &batch,
      CandleExecOpts {
        use_merged_lora: false,
        lora_active_scale: 0.0,
        use_streaming_stem: false,
        streaming_chunk_t: 2,
        use_sage_kv_shift: true,
      },
    )?;

    let to_vec = |t: &CandleTensor| -> KinesisResult<Vec<f32>> {
      t.flatten_all().and_then(|v| v.to_vec1::<f32>()).map_err(map_candle)
    };

    let mono_v = to_vec(&mono.v_pred)?;
    let stream_v = to_vec(&stream.v_pred)?;
    let merged_v = to_vec(&merged.v_pred)?;
    let raw_attn_v = to_vec(&raw_attn.v_pred)?;

    let outputs = ForwardOutputs {
      stem_feat_bcthw: to_vec(&mono.stem_feat)?,
      t_shifted: to_vec(&mono.t_shifted)?,
      v_pred_bcthw: mono_v.clone(),
      z_denoised_bcthw: to_vec(&mono.z_denoised)?,
      v_pred_base_nolora_bcthw: to_vec(&nolora.v_pred)?,
      jev_logits: to_vec(&mono.jev_logits)?,
      jev_probs: to_vec(&mono.jev_probs)?,
      jev_scores: to_vec(&mono.jev_score)?,
    };

    Ok(CandleAuditResult {
      outputs,
      streaming_3chunk_vs_monolithic_err: max_abs_diff(&stream_v, &mono_v)?,
      merged_vs_unmerged_lora_err: max_abs_diff(&merged_v, &mono_v)?,
      sage_kv_shift_vs_raw_err: max_abs_diff(&raw_attn_v, &mono_v)?,
    })
  }
}

#[cfg(test)]
mod tests {
  use kinesis_core::{
    assert_parity_under_limit, compare_against_golden, load_default_locked_fixture,
    pack_weights_to_safetensors_bytes,
  };

  use super::*;

  #[test]
  fn test_candle_golden_parity_and_streaming_cache_red_gate() -> KinesisResult<()> {
    let loaded = load_default_locked_fixture()?;
    let st_bytes = pack_weights_to_safetensors_bytes(&loaded.fixture.weights)?;
    let engine = CandleKinesisEngine::from_safetensors_bytes(st_bytes, &loaded.fixture.config)?;

    let audit = engine.run_full_audit(&loaded.fixture.test_inputs)?;
    let parity = compare_against_golden(&audit.outputs, &loaded.fixture.pytorch_golden_outputs)?;
    assert_parity_under_limit("Candle-0.11", &parity, 1.0e-5)?;
    assert!(
      audit.streaming_3chunk_vs_monolithic_err < 1.0e-6,
      "streaming conv_cache err {}",
      audit.streaming_3chunk_vs_monolithic_err
    );
    assert!(
      audit.merged_vs_unmerged_lora_err < 1.0e-5,
      "merged LoRA err {}",
      audit.merged_vs_unmerged_lora_err
    );
    assert!(
      audit.sage_kv_shift_vs_raw_err < 1.0e-5,
      "SageAttention K/V shift invariance err {}",
      audit.sage_kv_shift_vs_raw_err
    );

    // Reverse red gate: disabling conv_cache between chunks must break cross-chunk continuity.
    let (with_cache_err, without_cache_err) =
      engine.streaming_stem_drift_audit(&loaded.fixture.test_inputs, 2)?;
    assert_eq!(with_cache_err, 0.0, "streaming with conv_cache must be bit-exact 0.0");
    assert!(
      without_cache_err > 0.1,
      "dropping conv_cache must cause significant boundary drift, got {without_cache_err}"
    );
    Ok(())
  }

  #[test]
  fn test_candle_lora_hot_swap_and_single_clip_jev_separation() -> KinesisResult<()> {
    let loaded = load_default_locked_fixture()?;
    let cfg = &loaded.fixture.config;
    let st_bytes = pack_weights_to_safetensors_bytes(&loaded.fixture.weights)?;
    let engine = CandleKinesisEngine::from_safetensors_bytes(st_bytes, cfg)?;

    let audit = engine.run_full_audit(&loaded.fixture.test_inputs)?;
    let lora_delta =
      max_abs_diff(&audit.outputs.v_pred_bcthw, &audit.outputs.v_pred_base_nolora_bcthw)?;
    assert!(lora_delta > 1.0e-2, "hot-swapping DiT-LoRA off must visibly alter v_pred");

    let clip_elems = cfg.in_channels * cfg.latent_t * cfg.latent_h * cfg.latent_w;
    let d = cfg.d_model;
    let clean_score = engine.evaluate_single_clip_jev(
      &loaded.fixture.test_inputs.z_noisy_bcthw[0..clip_elems],
      loaded.fixture.test_inputs.t_raw[0],
      &loaded.fixture.test_inputs.t_cond[0..d],
      1.0,
    )?;
    let flicker_score = engine.evaluate_single_clip_jev(
      &loaded.fixture.test_inputs.z_noisy_bcthw[2 * clip_elems..3 * clip_elems],
      loaded.fixture.test_inputs.t_raw[2],
      &loaded.fixture.test_inputs.t_cond[2 * d..3 * d],
      1.0,
    )?;
    assert!(clean_score > cfg.guardrail_min_jev_score);
    assert!(flicker_score < cfg.guardrail_min_jev_score);
    Ok(())
  }
}
