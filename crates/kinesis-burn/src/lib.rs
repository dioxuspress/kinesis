//! Burn 0.22.1 (`Flex` pure-Rust SIMD backend) native 5D spatiotemporal video generation engine.
//!
//! Isolates `burn` with zero dependency on `candle-core` or `tokio`.

use burn::tensor::{
  Device as BurnDevice, Tensor as BurnTensor, TensorData, activation,
  module::conv3d as burn_conv3d, ops::ConvOptions,
};
use kinesis_core::{
  ForwardOutputs, KinesisBridgeConfig, KinesisError, KinesisResult, TestInputs,
  build_3d_axial_rope_tables, decode_f32_view, max_abs_diff, plan_temporal_streaming_chunks,
  validate_config, validate_inputs,
};
use safetensors::tensor::SafeTensors;

#[derive(Debug, Clone)]
pub struct BurnAuditResult {
  pub outputs: ForwardOutputs,
  pub streaming_3chunk_vs_monolithic_err: f32,
}

/// Pre-uploaded Burn Flex tensors for repeated low-overhead forward benchmarking.
pub struct BurnBatchInputs {
  z_noisy: BurnTensor<5>,
  t_raw: BurnTensor<1>,
  t_cond: BurnTensor<2>,
}

pub struct BurnKinesisEngine {
  device: BurnDevice,
  cfg: KinesisBridgeConfig,
  grid_t: usize,
  grid_h: usize,
  grid_w: usize,
  num_tokens: usize,
  head_dim: usize,
  stem_w: BurnTensor<5>,
  stem_b: BurnTensor<1>,
  adaln_wt: BurnTensor<2>,
  adaln_b: BurnTensor<2>,
  q_wt: BurnTensor<3>,
  k_wt: BurnTensor<3>,
  v_wt: BurnTensor<3>,
  o_wt: BurnTensor<3>,
  lora_q_a_wt: BurnTensor<3>,
  lora_q_b_wt: BurnTensor<3>,
  lora_v_a_wt: BurnTensor<3>,
  lora_v_b_wt: BurnTensor<3>,
  fc1_wt: BurnTensor<3>,
  fc1_b: BurnTensor<3>,
  fc2_wt: BurnTensor<3>,
  fc2_b: BurnTensor<3>,
  unpatch_wt: BurnTensor<3>,
  unpatch_b: BurnTensor<3>,
  flicker_wt: BurnTensor<2>,
  flicker_b: BurnTensor<2>,
  jev_rms_w: BurnTensor<2>,
  jev_head_wt: BurnTensor<2>,
  jev_head_b: BurnTensor<2>,
  rope_cos: BurnTensor<5>,
  rope_sin: BurnTensor<5>,
  grades_row: BurnTensor<2>,
  lora_scale: f32,
}

impl BurnKinesisEngine {
  pub fn from_safetensors_bytes(st_bytes: &[u8], cfg: &KinesisBridgeConfig) -> KinesisResult<Self> {
    validate_config(cfg)?;
    let device = BurnDevice::flex();
    let st = SafeTensors::deserialize(st_bytes)?;

    let grid_t = cfg.latent_t;
    let grid_h = cfg.latent_h / cfg.patch_hw;
    let grid_w = cfg.latent_w / cfg.patch_hw;
    let num_tokens = grid_t * grid_h * grid_w;
    let head_dim = cfg.d_model / cfg.num_heads;
    let out_patch_dim = cfg.in_channels * cfg.patch_hw * cfg.patch_hw;
    let stem_elems = cfg.d_model * cfg.in_channels * cfg.kernel_t * 3 * 3;

    let stem_w = BurnTensor::<5>::from_data(
      TensorData::new(
        decode_f32_view(&st, "causal_stem.weight", stem_elems)?,
        [cfg.d_model, cfg.in_channels, cfg.kernel_t, 3, 3],
      ),
      &device,
    );
    let stem_b = BurnTensor::<1>::from_data(
      TensorData::new(decode_f32_view(&st, "causal_stem.bias", cfg.d_model)?, [cfg.d_model]),
      &device,
    );

    // Explicit transpose from PyTorch SafeTensors [d_out, d_in] to Burn matmul [d_in, d_out].
    let load_wt_2d =
      |name: &str, rows_out: usize, cols_in: usize| -> KinesisResult<BurnTensor<2>> {
        let w = BurnTensor::<2>::from_data(
          TensorData::new(decode_f32_view(&st, name, rows_out * cols_in)?, [rows_out, cols_in]),
          &device,
        );
        Ok(w.transpose())
      };
    let load_wt_3d =
      |name: &str, rows_out: usize, cols_in: usize| -> KinesisResult<BurnTensor<3>> {
        Ok(load_wt_2d(name, rows_out, cols_in)?.unsqueeze::<3>())
      };

    let adaln_wt = load_wt_2d("adaln_proj.weight", 6 * cfg.d_model, cfg.d_model)?;
    let adaln_b = BurnTensor::<2>::from_data(
      TensorData::new(
        decode_f32_view(&st, "adaln_proj.bias", 6 * cfg.d_model)?,
        [1, 6 * cfg.d_model],
      ),
      &device,
    );

    let q_wt = load_wt_3d("q_proj.weight", cfg.d_model, cfg.d_model)?;
    let k_wt = load_wt_3d("k_proj.weight", cfg.d_model, cfg.d_model)?;
    let v_wt = load_wt_3d("v_proj.weight", cfg.d_model, cfg.d_model)?;
    let o_wt = load_wt_3d("o_proj.weight", cfg.d_model, cfg.d_model)?;

    let lora_q_a_wt = load_wt_3d("lora_q_a.weight", cfg.lora_r, cfg.d_model)?;
    let lora_q_b_wt = load_wt_3d("lora_q_b.weight", cfg.d_model, cfg.lora_r)?;
    let lora_v_a_wt = load_wt_3d("lora_v_a.weight", cfg.lora_r, cfg.d_model)?;
    let lora_v_b_wt = load_wt_3d("lora_v_b.weight", cfg.d_model, cfg.lora_r)?;

    let fc1_wt = load_wt_3d("mlp_fc1.weight", cfg.d_mlp, cfg.d_model)?;
    let fc1_b = BurnTensor::<3>::from_data(
      TensorData::new(decode_f32_view(&st, "mlp_fc1.bias", cfg.d_mlp)?, [1, 1, cfg.d_mlp]),
      &device,
    );
    let fc2_wt = load_wt_3d("mlp_fc2.weight", cfg.d_model, cfg.d_mlp)?;
    let fc2_b = BurnTensor::<3>::from_data(
      TensorData::new(decode_f32_view(&st, "mlp_fc2.bias", cfg.d_model)?, [1, 1, cfg.d_model]),
      &device,
    );

    let unpatch_wt = load_wt_3d("unpatch_proj.weight", out_patch_dim, cfg.d_model)?;
    let unpatch_b = BurnTensor::<3>::from_data(
      TensorData::new(
        decode_f32_view(&st, "unpatch_proj.bias", out_patch_dim)?,
        [1, 1, out_patch_dim],
      ),
      &device,
    );

    let flicker_wt = load_wt_2d("flicker_proj.weight", cfg.d_model, cfg.in_channels)?;
    let flicker_b = BurnTensor::<2>::from_data(
      TensorData::new(decode_f32_view(&st, "flicker_proj.bias", cfg.d_model)?, [1, cfg.d_model]),
      &device,
    );
    let jev_rms_w = BurnTensor::<2>::from_data(
      TensorData::new(decode_f32_view(&st, "jev_rms_weight", cfg.d_model)?, [1, cfg.d_model]),
      &device,
    );
    let jev_head_wt = load_wt_2d("jev_head.weight", cfg.num_grades, cfg.d_model)?;
    let jev_head_b = BurnTensor::<2>::from_data(
      TensorData::new(decode_f32_view(&st, "jev_head.bias", cfg.num_grades)?, [1, cfg.num_grades]),
      &device,
    );

    let (cos_vec, sin_vec) =
      build_3d_axial_rope_tables(grid_t, grid_h, grid_w, cfg.axes_dim, cfg.rope_theta)?;
    let rope_cos = BurnTensor::<5>::from_data(
      TensorData::new(cos_vec, [1, 1, num_tokens, head_dim / 2, 1]),
      &device,
    );
    let rope_sin = BurnTensor::<5>::from_data(
      TensorData::new(sin_vec, [1, 1, num_tokens, head_dim / 2, 1]),
      &device,
    );
    let grade_vals: Vec<f32> = (0..cfg.num_grades).map(|g| g as f32).collect();
    let grades_row =
      BurnTensor::<2>::from_data(TensorData::new(grade_vals, [1, cfg.num_grades]), &device);

    Ok(Self {
      device,
      cfg: cfg.clone(),
      grid_t,
      grid_h,
      grid_w,
      num_tokens,
      head_dim,
      stem_w,
      stem_b,
      adaln_wt,
      adaln_b,
      q_wt,
      k_wt,
      v_wt,
      o_wt,
      lora_q_a_wt,
      lora_q_b_wt,
      lora_v_a_wt,
      lora_v_b_wt,
      fc1_wt,
      fc1_b,
      fc2_wt,
      fc2_b,
      unpatch_wt,
      unpatch_b,
      flicker_wt,
      flicker_b,
      jev_rms_w,
      jev_head_wt,
      jev_head_b,
      rope_cos,
      rope_sin,
      grades_row,
      lora_scale: cfg.lora_alpha / (cfg.lora_r as f32),
    })
  }

  fn ln_no_affine_3d(&self, x: BurnTensor<3>) -> BurnTensor<3> {
    let mean = x.clone().mean_dim(2);
    let centered = x - mean;
    let var = centered.clone().powf_scalar(2.0).mean_dim(2);
    let inv_std = (var + (self.cfg.norm_eps as f32)).sqrt().recip();
    centered * inv_std
  }

  fn apply_rope_3d(&self, u: BurnTensor<4>, b: usize) -> BurnTensor<4> {
    let half = self.head_dim / 2;
    let pairs: BurnTensor<5> = u.reshape([b, self.cfg.num_heads, self.num_tokens, half, 2]);
    let u_even = pairs.clone().narrow(4, 0, 1);
    let u_odd = pairs.narrow(4, 1, 1);
    let rot_even = u_even.clone() * self.rope_cos.clone() - u_odd.clone() * self.rope_sin.clone();
    let rot_odd = u_even * self.rope_sin.clone() + u_odd * self.rope_cos.clone();
    BurnTensor::cat(vec![rot_even, rot_odd], 4).reshape([
      b,
      self.cfg.num_heads,
      self.num_tokens,
      self.head_dim,
    ])
  }

  pub fn forward_causal_stem_chunk(
    &self,
    x_chunk: BurnTensor<5>,
    conv_cache: Option<BurnTensor<5>>,
  ) -> (BurnTensor<5>, BurnTensor<5>) {
    let dims = x_chunk.dims();
    let overlap = self.cfg.kernel_t - 1;
    let x_pad = match conv_cache {
      Some(c) => BurnTensor::cat(vec![c, x_chunk], 2),
      None => {
        let zeros =
          BurnTensor::<5>::zeros([dims[0], dims[1], overlap, dims[3], dims[4]], &self.device);
        BurnTensor::cat(vec![zeros, x_chunk], 2)
      }
    };
    let t_pad = x_pad.dims()[2];
    let next_cache = x_pad.clone().narrow(2, t_pad - overlap, overlap);
    let opts = ConvOptions::new([1, self.cfg.patch_hw, self.cfg.patch_hw], [0, 1, 1], [1, 1, 1], 1);
    let out = burn_conv3d(x_pad, self.stem_w.clone(), Some(self.stem_b.clone()), opts);
    (out, next_cache)
  }

  pub fn forward_causal_stem_streaming(
    &self,
    z_noisy: BurnTensor<5>,
    chunk_t: usize,
    propagate_cache: bool,
  ) -> KinesisResult<BurnTensor<5>> {
    let total_t = z_noisy.dims()[2];
    let plan = plan_temporal_streaming_chunks(total_t, chunk_t, self.cfg.kernel_t)?;
    let mut cache: Option<BurnTensor<5>> = None;
    let mut pieces = Vec::with_capacity(plan.windows.len());
    for win in &plan.windows {
      let sub = z_noisy.clone().narrow(2, win.start_frame, win.frame_len);
      let active_cache = if propagate_cache { cache.take() } else { None };
      let (out_c, next_c) = self.forward_causal_stem_chunk(sub, active_cache);
      cache = Some(next_c);
      pieces.push(out_c);
    }
    Ok(BurnTensor::cat(pieces, 2))
  }

  #[allow(clippy::type_complexity)]
  pub fn forward_tensors(
    &self,
    z_noisy: BurnTensor<5>,
    t_raw: BurnTensor<1>,
    t_cond: BurnTensor<2>,
    lora_active_scale: f32,
    use_streaming_stem: bool,
    streaming_chunk_t: usize,
  ) -> KinesisResult<(
    BurnTensor<5>,
    BurnTensor<1>,
    BurnTensor<5>,
    BurnTensor<5>,
    BurnTensor<2>,
    BurnTensor<2>,
    BurnTensor<2>,
  )> {
    let b = z_noisy.dims()[0];
    let d = self.cfg.d_model;
    let stem_feat = if use_streaming_stem {
      self.forward_causal_stem_streaming(z_noisy.clone(), streaming_chunk_t, true)?
    } else {
      self.forward_causal_stem_chunk(z_noisy.clone(), None).0
    };

    let tokens: BurnTensor<3> =
      stem_feat.clone().permute([0, 2, 3, 4, 1]).reshape([b, self.num_tokens, d]);

    let s = self.cfg.flow_shift_s;
    let t_shifted = t_raw.clone().mul_scalar(s) / (t_raw.mul_scalar(s - 1.0_f32) + 1.0_f32);
    let cond_vec = t_cond + t_shifted.clone().reshape([b, 1]);
    let mod_flat = activation::silu(cond_vec).matmul(self.adaln_wt.clone()) + self.adaln_b.clone();
    let mod_3d: BurnTensor<3> = mod_flat.reshape([b, 1, 6 * d]);
    let shift_msa = mod_3d.clone().narrow(2, 0, d);
    let scale_msa = mod_3d.clone().narrow(2, d, d);
    let gate_msa = mod_3d.clone().narrow(2, 2 * d, d);
    let shift_mlp = mod_3d.clone().narrow(2, 3 * d, d);
    let scale_mlp = mod_3d.clone().narrow(2, 4 * d, d);
    let gate_mlp = mod_3d.narrow(2, 5 * d, d);

    let h_msa_in = self.ln_no_affine_3d(tokens.clone()) * (scale_msa + 1.0_f32) + shift_msa;
    let eff = self.lora_scale * lora_active_scale;

    let q_base = h_msa_in.clone().matmul(self.q_wt.clone());
    let v_base = h_msa_in.clone().matmul(self.v_wt.clone());
    let (q, v) = if eff.abs() < 1e-12 {
      (q_base, v_base)
    } else {
      let q_lora = h_msa_in
        .clone()
        .matmul(self.lora_q_a_wt.clone())
        .matmul(self.lora_q_b_wt.clone())
        .mul_scalar(eff);
      let v_lora = h_msa_in
        .clone()
        .matmul(self.lora_v_a_wt.clone())
        .matmul(self.lora_v_b_wt.clone())
        .mul_scalar(eff);
      (q_base + q_lora, v_base + v_lora)
    };
    let k = h_msa_in.matmul(self.k_wt.clone());

    let qh: BurnTensor<4> =
      q.reshape([b, self.num_tokens, self.cfg.num_heads, self.head_dim]).swap_dims(1, 2);
    let kh: BurnTensor<4> =
      k.reshape([b, self.num_tokens, self.cfg.num_heads, self.head_dim]).swap_dims(1, 2);
    let vh: BurnTensor<4> =
      v.reshape([b, self.num_tokens, self.cfg.num_heads, self.head_dim]).swap_dims(1, 2);

    let q_rot = self.apply_rope_3d(qh, b);
    let k_rot = self.apply_rope_3d(kh, b);

    // SageAttention zero-loss K/V sequence mean-shift
    let k_tilde = k_rot.clone() - k_rot.mean_dim(2);
    let v_mean = vh.clone().mean_dim(2);
    let v_tilde = vh - v_mean.clone();

    let attn_scale = 1.0_f32 / (self.head_dim as f32).sqrt();
    let scores = q_rot.matmul(k_tilde.swap_dims(2, 3)).mul_scalar(attn_scale);
    let probs = activation::softmax(scores, 3);
    let ctx: BurnTensor<3> =
      (probs.matmul(v_tilde) + v_mean).swap_dims(1, 2).reshape([b, self.num_tokens, d]);

    let h1 = tokens + gate_msa * ctx.matmul(self.o_wt.clone());
    let h_mlp_in = self.ln_no_affine_3d(h1.clone()) * (scale_mlp + 1.0_f32) + shift_mlp;
    let mlp_hid = activation::silu(h_mlp_in.matmul(self.fc1_wt.clone()) + self.fc1_b.clone());
    let mlp_out = mlp_hid.matmul(self.fc2_wt.clone()) + self.fc2_b.clone();
    let h2 = h1 + gate_mlp * mlp_out;

    let v_patch =
      self.ln_no_affine_3d(h2.clone()).matmul(self.unpatch_wt.clone()) + self.unpatch_b.clone();
    // Fold (B * T) into dim 0 to stay within BurnTensor<6>, then reshape & swap (T, C) to 5D.
    let v_6d: BurnTensor<6> = v_patch.reshape([
      b * self.grid_t,
      self.grid_h,
      self.grid_w,
      self.cfg.in_channels,
      self.cfg.patch_hw,
      self.cfg.patch_hw,
    ]);
    let v_pred: BurnTensor<5> = v_6d
      .permute([0, 3, 1, 4, 2, 5])
      .reshape([b, self.grid_t, self.cfg.in_channels, self.cfg.latent_h, self.cfg.latent_w])
      .swap_dims(1, 2);

    let dt_step: BurnTensor<5> =
      t_shifted.clone().mul_scalar(self.cfg.base_dt).reshape([b, 1, 1, 1, 1]);
    let z_denoised = z_noisy - v_pred.clone() * dt_step;

    let mid_t = self.cfg.latent_t - 2;
    let z_t2 = z_denoised.clone().narrow(2, 2, mid_t);
    let z_t1 = z_denoised.clone().narrow(2, 1, mid_t);
    let z_t0 = z_denoised.clone().narrow(2, 0, mid_t);
    let lap_t: BurnTensor<2> = (z_t2 - z_t1.mul_scalar(2.0_f32) + z_t0)
      .abs()
      .mean_dim(4)
      .mean_dim(3)
      .mean_dim(2)
      .reshape([b, self.cfg.in_channels]);

    let h_pool: BurnTensor<2> = h2.mean_dim(1).reshape([b, d]);
    let flicker_emb = lap_t.matmul(self.flicker_wt.clone()) + self.flicker_b.clone();
    let pooled = h_pool + flicker_emb;

    let eps = self.cfg.norm_eps as f32;
    let rms_inv = (pooled.clone().powf_scalar(2.0).mean_dim(1) + eps).sqrt().recip();
    let normed = pooled * rms_inv * self.jev_rms_w.clone();
    let jev_logits = normed.matmul(self.jev_head_wt.clone()) + self.jev_head_b.clone();
    let jev_probs =
      activation::softmax(jev_logits.clone().div_scalar(self.cfg.calibrated_temperature), 1);
    let jev_score = (jev_probs.clone() * self.grades_row.clone()).sum_dim(1);

    Ok((stem_feat, t_shifted, v_pred, z_denoised, jev_logits, jev_probs, jev_score))
  }

  pub fn prepare_batch(&self, inputs: &TestInputs) -> KinesisResult<BurnBatchInputs> {
    validate_inputs(&self.cfg, inputs)?;
    let b = inputs.batch_size;
    let z_noisy = BurnTensor::<5>::from_data(
      TensorData::new(
        inputs.z_noisy_bcthw.clone(),
        [b, self.cfg.in_channels, self.cfg.latent_t, self.cfg.latent_h, self.cfg.latent_w],
      ),
      &self.device,
    );
    let t_raw =
      BurnTensor::<1>::from_data(TensorData::new(inputs.t_raw.clone(), [b]), &self.device);
    let t_cond = BurnTensor::<2>::from_data(
      TensorData::new(inputs.t_cond.clone(), [b, self.cfg.d_model]),
      &self.device,
    );
    Ok(BurnBatchInputs { z_noisy, t_raw, t_cond })
  }

  pub fn forward_prepared_discard(
    &self,
    batch: &BurnBatchInputs,
    lora_active_scale: f32,
    use_streaming_stem: bool,
    streaming_chunk_t: usize,
  ) -> KinesisResult<()> {
    let _ = self.forward_tensors(
      batch.z_noisy.clone(),
      batch.t_raw.clone(),
      batch.t_cond.clone(),
      lora_active_scale,
      use_streaming_stem,
      streaming_chunk_t,
    )?;
    Ok(())
  }

  /// Compares monolithic native 5D `conv3d` against temporal micro-chunk streaming
  /// `(with_conv_cache_err, without_conv_cache_err)`.
  pub fn streaming_stem_drift_audit(
    &self,
    inputs: &TestInputs,
    chunk_t: usize,
  ) -> KinesisResult<(f32, f32)> {
    let batch = self.prepare_batch(inputs)?;
    let to_f32 = |td: TensorData| -> KinesisResult<Vec<f32>> {
      td.try_to_vec::<f32>().map_err(|e| KinesisError::Engine(format!("burn tensor: {e:?}")))
    };
    let mono = to_f32(self.forward_causal_stem_chunk(batch.z_noisy.clone(), None).0.into_data())?;
    let with_cache = to_f32(
      self.forward_causal_stem_streaming(batch.z_noisy.clone(), chunk_t, true)?.into_data(),
    )?;
    let without_cache =
      to_f32(self.forward_causal_stem_streaming(batch.z_noisy, chunk_t, false)?.into_data())?;
    Ok((max_abs_diff(&with_cache, &mono)?, max_abs_diff(&without_cache, &mono)?))
  }

  pub fn run_full_audit(&self, inputs: &TestInputs) -> KinesisResult<BurnAuditResult> {
    let batch = self.prepare_batch(inputs)?;
    let (sf, ts, vp, zd, jl, jp, js) = self.forward_tensors(
      batch.z_noisy.clone(),
      batch.t_raw.clone(),
      batch.t_cond.clone(),
      1.0,
      false,
      2,
    )?;
    let (_, _, vp_stream, _, _, _, _) = self.forward_tensors(
      batch.z_noisy.clone(),
      batch.t_raw.clone(),
      batch.t_cond.clone(),
      1.0,
      true,
      2,
    )?;
    let (_, _, vp_nolora, _, _, _, _) =
      self.forward_tensors(batch.z_noisy, batch.t_raw, batch.t_cond, 0.0, false, 2)?;

    let to_f32 = |td: TensorData| -> KinesisResult<Vec<f32>> {
      td.try_to_vec::<f32>().map_err(|e| KinesisError::Engine(format!("burn tensor: {e:?}")))
    };
    let vp_vec = to_f32(vp.into_data())?;
    let vp_stream_vec = to_f32(vp_stream.into_data())?;
    let streaming_3chunk_vs_monolithic_err = max_abs_diff(&vp_stream_vec, &vp_vec)?;

    let outputs = ForwardOutputs {
      stem_feat_bcthw: to_f32(sf.into_data())?,
      t_shifted: to_f32(ts.into_data())?,
      v_pred_bcthw: vp_vec,
      z_denoised_bcthw: to_f32(zd.into_data())?,
      v_pred_base_nolora_bcthw: to_f32(vp_nolora.into_data())?,
      jev_logits: to_f32(jl.into_data())?,
      jev_probs: to_f32(jp.into_data())?,
      jev_scores: to_f32(js.into_data())?,
    };
    Ok(BurnAuditResult { outputs, streaming_3chunk_vs_monolithic_err })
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
  fn test_burn_flex_golden_parity_and_streaming_cache_red_gate() -> KinesisResult<()> {
    let loaded = load_default_locked_fixture()?;
    let st_bytes = pack_weights_to_safetensors_bytes(&loaded.fixture.weights)?;
    let engine = BurnKinesisEngine::from_safetensors_bytes(&st_bytes, &loaded.fixture.config)?;

    let audit = engine.run_full_audit(&loaded.fixture.test_inputs)?;
    let parity = compare_against_golden(&audit.outputs, &loaded.fixture.pytorch_golden_outputs)?;
    assert_parity_under_limit("Burn-0.22-Flex", &parity, 1.0e-5)?;
    assert!(
      audit.streaming_3chunk_vs_monolithic_err < 1.0e-5,
      "streaming conv_cache err {}",
      audit.streaming_3chunk_vs_monolithic_err
    );

    // Reverse red gate: omitting conv_cache between chunks must trigger substantial drift.
    // On ARM64 NEON with_cache_err is 0.0; on x86_64 AVX2/FMA conv3d tile blocking introduces
    // ~1e-6..5e-6 FP32 reassociation drift, still >1e6x smaller than dropping conv_cache (~6.71).
    let (with_cache_err, without_cache_err) =
      engine.streaming_stem_drift_audit(&loaded.fixture.test_inputs, 2)?;
    assert!(
      with_cache_err < 1.0e-5,
      "Burn streaming with conv_cache exceeded 1e-5: {with_cache_err:.3e}"
    );
    assert!(
      without_cache_err > 0.1,
      "dropping conv_cache must cause significant boundary drift, got {without_cache_err}"
    );
    Ok(())
  }

  #[test]
  fn test_burn_safetensors_linear_transpose_contract_red_gate() -> KinesisResult<()> {
    let loaded = load_default_locked_fixture()?;
    let st_bytes = pack_weights_to_safetensors_bytes(&loaded.fixture.weights)?;
    let st = SafeTensors::deserialize(&st_bytes)?;
    let d = loaded.fixture.config.d_model;
    let q_data = decode_f32_view(&st, "q_proj.weight", d * d)?;

    let device = BurnDevice::flex();
    let x = BurnTensor::<2>::from_data(
      TensorData::new(loaded.fixture.test_inputs.t_cond[..d].to_vec(), [1, d]),
      &device,
    );
    let w_pt = BurnTensor::<2>::from_data(TensorData::new(q_data, [d, d]), &device);

    let y_correct = x
      .clone()
      .matmul(w_pt.clone().transpose())
      .into_data()
      .try_to_vec::<f32>()
      .map_err(|e| KinesisError::Engine(format!("{e:?}")))?;
    let y_untransposed = x
      .matmul(w_pt)
      .into_data()
      .try_to_vec::<f32>()
      .map_err(|e| KinesisError::Engine(format!("{e:?}")))?;

    let err = max_abs_diff(&y_correct, &y_untransposed)?;
    assert!(
      err > 0.1,
      "omitting transpose on square PyTorch SafeTensors weight must fail parity, got {err}"
    );
    Ok(())
  }
}
