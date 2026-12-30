"""第 07 章第 04 课跨语言黄金张量导出与时空精度陷阱审计（kinesis v1.0.0）：
1. 在云端 L4 上构建并真训凝聚 A3 全课七章算子契约的 5D 时空视频生成与护栏联合图 `KinesisRustProductionCore`：
   - 带帧边界特征缓存 `conv_cache` 的流式 `CausalConv3d` ([B, 4, 6, 4, 4] -> [B, 32, 6, 2, 2]，整段 vs 3 微块 0 误差)
   - Flow Shift 时间步扭曲 (t_shift = s * t / (1 + (s - 1) * t), s = 5.0) + AdaLN-Zero 6 路条件调制
   - 三维轴向旋转位置编码 `3D Axial RoPE` (axes_dim = [4, 2, 2]) + 热插拔 `DiT-LoRA` (q/v 低秩双乘 vs 预合并对账)
   - SageAttention `K - mean(K)` 与 `V - mean(V)` 序列去偏自注意力 + SiLU 前馈网络
   - 7D 时空 Tubelet Unpatchify ([B, 24, 16] -> [B, 4, 6, 4, 4]) + Flow-Shift 欧拉速度更新
   - 时空池化 + 二阶帧间闪烁能量 + RMSNorm + 温度校准 T* 的 5 档 Jev 视频物理护栏头
2. 实测审计 IEEE-754 FP32 (allow_tf32=False) vs CPU Float64 vs Ada TF32 vs BF16 漂移与 FP16 3D GroupNorm 上溢陷阱；
3. 解析真实 .safetensors 二进制头部偏移表，导出无二进制污染的 `kinesis_rust_fixture.json` 供原生 Rust 核验 (< 1e-5)。
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import struct
from typing import Any

from safetensors.torch import save_file
import torch
import torch.nn as nn
import torch.nn.functional as F


def ln_no_affine(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
  mean = x.mean(dim=-1, keepdim=True)
  var = (x - mean).pow(2).mean(dim=-1, keepdim=True)
  return (x - mean) * torch.rsqrt(var + eps)


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
  var = x.pow(2).mean(dim=-1, keepdim=True)
  return x * torch.rsqrt(var + eps) * weight


def build_3d_axial_rope_cache(
  grid_t: int,
  grid_h: int,
  grid_w: int,
  axes_dim: tuple[int, int, int] = (4, 2, 2),
  theta: float = 100.0,
  device: torch.device | str = "cpu",
  dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
  """按 [d_t, d_h, d_w] = [4, 2, 2] 切分 head_dim = 8，构造三维正交旋转余弦/正弦表 [N=T*gH*gW, 4]。"""
  d_t, d_h, d_w = axes_dim
  if (d_t % 2 != 0) or (d_h % 2 != 0) or (d_w % 2 != 0):
    raise ValueError(f"axes_dim must all be even, got {axes_dim}")

  def _axis(length: int, dim: int) -> torch.Tensor:
    inv_f = 1.0 / (theta ** (torch.arange(0, dim, 2, device=device, dtype=dtype) / float(dim)))
    pos = torch.arange(length, device=device, dtype=dtype)
    return torch.outer(pos, inv_f)

  at = _axis(grid_t, d_t)[:, None, None, :].expand(grid_t, grid_h, grid_w, d_t // 2)
  ah = _axis(grid_h, d_h)[None, :, None, :].expand(grid_t, grid_h, grid_w, d_h // 2)
  aw = _axis(grid_w, d_w)[None, None, :, :].expand(grid_t, grid_h, grid_w, d_w // 2)
  ang = torch.cat([at, ah, aw], dim=-1).reshape(grid_t * grid_h * grid_w, -1)
  return torch.cos(ang), torch.sin(ang)


def apply_3d_rope(u: torch.Tensor, cos_3d: torch.Tensor, sin_3d: torch.Tensor) -> torch.Tensor:
  b, h, n, d = u.shape
  pairs = u.reshape(b, h, n, d // 2, 2)
  u_even = pairs[..., 0]
  u_odd = pairs[..., 1]
  c = cos_3d.to(dtype=u.dtype).view(1, 1, n, d // 2)
  s = sin_3d.to(dtype=u.dtype).view(1, 1, n, d // 2)
  rot_even = u_even * c - u_odd * s
  rot_odd = u_even * s + u_odd * c
  return torch.stack([rot_even, rot_odd], dim=-1).reshape(b, h, n, d)


def flow_shift_warp(t_raw: torch.Tensor, shift_s: float = 5.0) -> torch.Tensor:
  return (shift_s * t_raw) / (1.0 + (shift_s - 1.0) * t_raw)


class KinesisRustProductionCore(nn.Module):
  """凝聚 A3 七章核心算子契约的 5D 时空视频生成与物理护栏联合图。"""

  def __init__(
    self,
    in_channels: int = 4,
    latent_t: int = 6,
    latent_h: int = 4,
    latent_w: int = 4,
    kernel_t: int = 3,
    patch_hw: int = 2,
    d_model: int = 32,
    num_heads: int = 4,
    axes_dim: tuple[int, int, int] = (4, 2, 2),
    d_mlp: int = 64,
    lora_r: int = 6,
    lora_alpha: float = 12.0,
    num_grades: int = 5,
    norm_eps: float = 1e-5,
    flow_shift_s: float = 5.0,
    base_dt: float = 0.20,
    rope_theta: float = 100.0,
  ) -> None:
    super().__init__()
    self.in_channels = in_channels
    self.latent_t = latent_t
    self.latent_h = latent_h
    self.latent_w = latent_w
    self.kernel_t = kernel_t
    self.patch_hw = patch_hw
    self.grid_t = latent_t
    self.grid_h = latent_h // patch_hw
    self.grid_w = latent_w // patch_hw
    self.num_tokens = self.grid_t * self.grid_h * self.grid_w
    self.d_model = d_model
    self.num_heads = num_heads
    self.head_dim = d_model // num_heads
    self.axes_dim = axes_dim
    self.d_mlp = d_mlp
    self.lora_r = lora_r
    self.lora_alpha = lora_alpha
    self.lora_scale = lora_alpha / float(lora_r)
    self.num_grades = num_grades
    self.norm_eps = norm_eps
    self.flow_shift_s = flow_shift_s
    self.base_dt = base_dt
    self.rope_theta = rope_theta

    # 1. 流式时间因果 3D 卷积干路：padding=(0, 1, 1)，时间轴左侧由前向显式补 kt-1 帧或拼接 conv_cache
    self.causal_stem = nn.Conv3d(
      in_channels,
      d_model,
      kernel_size=(kernel_t, 3, 3),
      stride=(1, patch_hw, patch_hw),
      padding=(0, 1, 1),
      bias=True,
    )

    # 2. AdaLN-Zero 6 路条件调制（遵循零初始化契约）
    self.adaln_proj = nn.Linear(d_model, 6 * d_model, bias=True)
    nn.init.zeros_(self.adaln_proj.weight)
    nn.init.zeros_(self.adaln_proj.bias)

    # 3. 3D 时空自注意力与热插拔 DiT-LoRA
    self.q_proj = nn.Linear(d_model, d_model, bias=False)
    self.k_proj = nn.Linear(d_model, d_model, bias=False)
    self.v_proj = nn.Linear(d_model, d_model, bias=False)
    self.o_proj = nn.Linear(d_model, d_model, bias=False)

    self.lora_q_a = nn.Linear(d_model, lora_r, bias=False)
    self.lora_q_b = nn.Linear(lora_r, d_model, bias=False)
    self.lora_v_a = nn.Linear(d_model, lora_r, bias=False)
    self.lora_v_b = nn.Linear(lora_r, d_model, bias=False)
    nn.init.kaiming_uniform_(self.lora_q_a.weight, a=math.sqrt(5.0))
    nn.init.zeros_(self.lora_q_b.weight)
    nn.init.kaiming_uniform_(self.lora_v_a.weight, a=math.sqrt(5.0))
    nn.init.zeros_(self.lora_v_b.weight)

    self.mlp_fc1 = nn.Linear(d_model, d_mlp, bias=True)
    self.mlp_fc2 = nn.Linear(d_mlp, d_model, bias=True)

    # 4. 7D Tubelet Unpatchify 速度场投影
    self.unpatch_proj = nn.Linear(d_model, in_channels * patch_hw * patch_hw, bias=True)

    # 5. 双路时空池化 + 二阶帧间闪烁能量 Jev 物理护栏头
    self.flicker_proj = nn.Linear(in_channels, d_model, bias=True)
    self.jev_rms_weight = nn.Parameter(torch.ones(d_model))
    self.jev_head = nn.Linear(d_model, num_grades, bias=True)

  def forward_causal_stem_chunk(
    self,
    x_chunk: torch.Tensor,
    conv_cache: torch.Tensor | None = None,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    overlap = self.kernel_t - 1
    if conv_cache is None:
      zeros_pad = torch.zeros(
        (x_chunk.size(0), x_chunk.size(1), overlap, x_chunk.size(3), x_chunk.size(4)),
        device=x_chunk.device,
        dtype=x_chunk.dtype,
      )
      x_pad = torch.cat([zeros_pad, x_chunk], dim=2)
    else:
      x_pad = torch.cat([conv_cache, x_chunk], dim=2)
    next_cache = x_pad[:, :, -overlap:, :, :].detach()
    return self.causal_stem(x_pad), next_cache

  def forward_causal_stem_streaming(self, z_noisy: torch.Tensor, chunk_t: int = 2) -> torch.Tensor:
    cache: torch.Tensor | None = None
    pieces: list[torch.Tensor] = []
    for t0 in range(0, z_noisy.size(2), chunk_t):
      out_c, cache = self.forward_causal_stem_chunk(z_noisy[:, :, t0 : t0 + chunk_t, :, :], cache)
      pieces.append(out_c)
    return torch.cat(pieces, dim=2)

  def forward(
    self,
    z_noisy: torch.Tensor,
    t_raw: torch.Tensor,
    t_cond: torch.Tensor,
    temperature: float = 1.0,
    use_merged_lora: bool = False,
    lora_active_scale: float = 1.0,
    use_streaming_stem: bool = False,
  ) -> dict[str, torch.Tensor]:
    bsz = z_noisy.size(0)
    if use_streaming_stem:
      stem_feat = self.forward_causal_stem_streaming(z_noisy, chunk_t=2)
    else:
      stem_feat, _ = self.forward_causal_stem_chunk(z_noisy, conv_cache=None)

    # [B, d_model, T, gH, gW] -> [B, T*gH*gW, d_model]
    tokens = stem_feat.permute(0, 2, 3, 4, 1).contiguous().reshape(bsz, self.num_tokens, self.d_model)

    t_shifted = flow_shift_warp(t_raw, self.flow_shift_s)
    cond_vec = t_cond + t_shifted.view(bsz, 1)
    mod_all = self.adaln_proj(F.silu(cond_vec)).unsqueeze(1)
    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = mod_all.chunk(6, dim=-1)

    h_msa_in = ln_no_affine(tokens, self.norm_eps) * (1.0 + scale_msa) + shift_msa
    eff_scale = self.lora_scale * lora_active_scale

    if use_merged_lora:
      w_q = self.q_proj.weight + eff_scale * (self.lora_q_b.weight @ self.lora_q_a.weight)
      w_v = self.v_proj.weight + eff_scale * (self.lora_v_b.weight @ self.lora_v_a.weight)
      q = F.linear(h_msa_in, w_q)
      v = F.linear(h_msa_in, w_v)
    else:
      q = self.q_proj(h_msa_in) + eff_scale * self.lora_q_b(self.lora_q_a(h_msa_in))
      v = self.v_proj(h_msa_in) + eff_scale * self.lora_v_b(self.lora_v_a(h_msa_in))
    k = self.k_proj(h_msa_in)

    qh = q.view(bsz, self.num_tokens, self.num_heads, self.head_dim).transpose(1, 2).contiguous()
    kh = k.view(bsz, self.num_tokens, self.num_heads, self.head_dim).transpose(1, 2).contiguous()
    vh = v.view(bsz, self.num_tokens, self.num_heads, self.head_dim).transpose(1, 2).contiguous()

    cos_3d, sin_3d = build_3d_axial_rope_cache(
      self.grid_t,
      self.grid_h,
      self.grid_w,
      axes_dim=self.axes_dim,
      theta=self.rope_theta,
      device=z_noisy.device,
      dtype=z_noisy.dtype,
    )
    q_rot = apply_3d_rope(qh, cos_3d, sin_3d)
    k_rot = apply_3d_rope(kh, cos_3d, sin_3d)

    # SageAttention 零损序列去偏：K_tilde = K - mean_N(K), V_tilde = V - mean_N(V)
    k_tilde = k_rot - k_rot.mean(dim=-2, keepdim=True)
    v_mean = vh.mean(dim=-2, keepdim=True)
    v_tilde = vh - v_mean

    scores = torch.matmul(q_rot, k_tilde.transpose(-2, -1)) / math.sqrt(float(self.head_dim))
    probs = torch.softmax(scores, dim=-1)
    ctx = (torch.matmul(probs, v_tilde) + v_mean).transpose(1, 2).contiguous().view(bsz, self.num_tokens, self.d_model)
    h1 = tokens + gate_msa * self.o_proj(ctx)

    h_mlp_in = ln_no_affine(h1, self.norm_eps) * (1.0 + scale_mlp) + shift_mlp
    mlp_out = self.mlp_fc2(F.silu(self.mlp_fc1(h_mlp_in)))
    h2 = h1 + gate_mlp * mlp_out

    v_patch = self.unpatch_proj(ln_no_affine(h2, self.norm_eps))
    v_7d = v_patch.view(
      bsz,
      self.grid_t,
      self.grid_h,
      self.grid_w,
      self.in_channels,
      self.patch_hw,
      self.patch_hw,
    )
    v_pred = v_7d.permute(0, 4, 1, 2, 5, 3, 6).contiguous().view(
      bsz, self.in_channels, self.latent_t, self.latent_h, self.latent_w
    )

    dt_step = (self.base_dt * t_shifted).view(bsz, 1, 1, 1, 1)
    z_denoised = z_noisy - dt_step * v_pred

    # 二阶时间差分闪烁能量 + 时空全局平均池化 -> RMSNorm -> 校准 Jev 5 档物理质量分布
    lap_t = (
      z_denoised[:, :, 2:, :, :] - 2.0 * z_denoised[:, :, 1:-1, :, :] + z_denoised[:, :, :-2, :, :]
    ).abs().mean(dim=(2, 3, 4))
    pooled = h2.mean(dim=1) + self.flicker_proj(lap_t)
    jev_normed = rms_norm(pooled, self.jev_rms_weight, self.norm_eps)
    jev_logits = self.jev_head(jev_normed)
    jev_probs = torch.softmax(jev_logits / temperature, dim=-1)
    grades = torch.arange(self.num_grades, device=z_noisy.device, dtype=z_noisy.dtype).unsqueeze(0)
    jev_score = (jev_probs * grades).sum(dim=-1)

    return {
      "stem_feat": stem_feat,
      "t_shifted": t_shifted,
      "v_pred": v_pred,
      "z_denoised": z_denoised,
      "jev_logits": jev_logits,
      "jev_probs": jev_probs,
      "jev_score": jev_score,
    }


def inspect_safetensors_binary_header(st_path: Path) -> dict[str, Any]:
  raw = st_path.read_bytes()
  header_len = struct.unpack("<Q", raw[:8])[0]
  header_obj = json.loads(raw[8 : 8 + header_len].decode("utf-8"))
  tensor_keys = [k for k in header_obj.keys() if k != "__metadata__"]
  return {
    "total_file_bytes": len(raw),
    "header_json_bytes": int(header_len),
    "tensor_count": len(tensor_keys),
    "eight_byte_aligned_payload": ((len(raw) - 8 - int(header_len)) % 8 == 0),
  }


def export_kinesis_v1_rust_fixture(out_dir: Path, device: torch.device) -> dict[str, Any]:
  """在云端 L4 真训 KinesisRustProductionCore，审计流式缓存与跨精度漂移，并导出 Rust 黄金夹具。"""
  prev_matmul = torch.backends.cuda.matmul.allow_tf32
  prev_cudnn = torch.backends.cudnn.allow_tf32
  torch.backends.cuda.matmul.allow_tf32 = False
  torch.backends.cudnn.allow_tf32 = False

  try:
    torch.manual_seed(202607)
    model = KinesisRustProductionCore().to(device=device, dtype=torch.float32)

    # 构造 48 条 5D 时空训练样本：前两档具有强烈奇偶帧沸腾闪烁，高分档具有平滑时间连续性
    n_train = 48
    z_clean_list: list[torch.Tensor] = []
    grade_list: list[int] = []
    for i in range(n_train):
      g = i % 5
      t_axis = torch.linspace(0.0, 1.0, 6, device=device).view(1, 6, 1, 1)
      base_wave = torch.sin(t_axis * math.pi + float(i) * 0.25) * torch.ones(4, 6, 4, 4, device=device)
      if g <= 1:
        alt = ((-1.0) ** torch.arange(6, device=device, dtype=torch.float32)).view(1, 6, 1, 1)
        flicker_amp = 2.6 if g == 0 else 1.5
        base_wave = base_wave + flicker_amp * alt
      elif g == 2:
        alt = ((-1.0) ** torch.arange(6, device=device, dtype=torch.float32)).view(1, 6, 1, 1)
        base_wave = base_wave + 0.55 * alt
      z_clean_list.append(base_wave + 0.08 * torch.randn(4, 6, 4, 4, device=device))
      grade_list.append(g)

    z_clean = torch.stack(z_clean_list, dim=0)
    y_grades = torch.tensor(grade_list, dtype=torch.long, device=device)
    eps_tr = torch.randn_like(z_clean)
    t_raw_tr = torch.rand(n_train, device=device) * 0.70 + 0.15
    t_sh_tr = flow_shift_warp(t_raw_tr, 5.0).view(n_train, 1, 1, 1, 1)
    z_noisy_tr = (1.0 - t_sh_tr) * z_clean + t_sh_tr * eps_tr
    v_target = eps_tr - z_clean
    t_cond_tr = torch.randn(n_train, 32, device=device) * 0.4 + y_grades.float().unsqueeze(1) * 0.15

    opt = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=1e-4)
    model.train()
    for _ in range(160):
      out = model(z_noisy_tr, t_raw_tr, t_cond_tr, temperature=1.0)
      loss = F.mse_loss(out["v_pred"], v_target) + 0.45 * F.cross_entropy(out["jev_logits"], y_grades)
      opt.zero_grad()
      loss.backward()
      opt.step()
    model.eval()

    # 校准集 L-BFGS 拟合温度 T*
    with torch.no_grad():
      cal_logits = model(z_noisy_tr[:20], t_raw_tr[:20], t_cond_tr[:20], temperature=1.0)["jev_logits"]
    y_cal_noisy = y_grades[:20].clone()
    y_cal_noisy[0::4] = torch.clamp(y_cal_noisy[0::4] - 1, min=0)
    log_t = nn.Parameter(torch.zeros(1, device=device))
    lbfgs = torch.optim.LBFGS([log_t], lr=0.1, max_iter=50)

    def _closure() -> torch.Tensor:
      lbfgs.zero_grad()
      lc = F.cross_entropy(cal_logits / torch.exp(log_t), y_cal_noisy)
      lc.backward()
      return lc

    lbfgs.step(_closure)
    t_star = float(torch.clamp(torch.exp(log_t), min=1.15, max=5.0).item())

    # 构造 Batch=3 标准跨语言核验输入：
    # Sample 0: 平滑连续高良率视频 (高 Jev 分，直接通过护栏)
    # Sample 1: 中等轻微扰动视频
    # Sample 2: 剧烈奇偶闪烁坏片 (低 Jev 分，触发 Rust Tokio 护栏拦截与重采样重试！)
    torch.manual_seed(9907)
    t_grid = torch.linspace(0.0, 1.0, 6, device=device).view(1, 6, 1, 1)
    s0 = 0.65 * torch.sin(t_grid * math.pi) * torch.ones(4, 6, 4, 4, device=device) + 0.05 * torch.randn(
      4, 6, 4, 4, device=device
    )
    alt6 = ((-1.0) ** torch.arange(6, device=device, dtype=torch.float32)).view(1, 6, 1, 1)
    s1 = s0 + 0.50 * alt6
    s2 = s0 + 2.85 * alt6
    z_test = torch.stack([s0, s1, s2], dim=0)
    t_raw_test = torch.tensor([0.25, 0.45, 0.65], device=device, dtype=torch.float32)
    t_cond_test = torch.stack([
      torch.full((32,), 0.55, device=device),
      torch.full((32,), 0.25, device=device),
      torch.full((32,), -0.35, device=device),
    ], dim=0)

    with torch.no_grad():
      out_fp32 = model(z_test, t_raw_test, t_cond_test, temperature=t_star, use_merged_lora=False, use_streaming_stem=False)
      out_stream = model(z_test, t_raw_test, t_cond_test, temperature=t_star, use_merged_lora=False, use_streaming_stem=True)
      out_merged = model(z_test, t_raw_test, t_cond_test, temperature=t_star, use_merged_lora=True, use_streaming_stem=False)
      out_nolora = model(
        z_test, t_raw_test, t_cond_test, temperature=t_star, use_merged_lora=False, lora_active_scale=0.0
      )

      streaming_stem_err = float((out_stream["stem_feat"] - out_fp32["stem_feat"]).abs().max().item())
      streaming_v_err = float((out_stream["v_pred"] - out_fp32["v_pred"]).abs().max().item())
      merged_lora_err = float((out_merged["v_pred"] - out_fp32["v_pred"]).abs().max().item())

      # CPU Float64 对照
      m_f64 = KinesisRustProductionCore().to("cpu", dtype=torch.float64)
      m_f64.load_state_dict({k: v.detach().cpu().double() for k, v in model.state_dict().items()})
      m_f64.eval()
      out_f64 = m_f64(z_test.cpu().double(), t_raw_test.cpu().double(), t_cond_test.cpu().double(), temperature=t_star)
      fp32_vs_f64_err = float((out_fp32["v_pred"].cpu().double() - out_f64["v_pred"]).abs().max().item())

      # Ada TF32 漂移对照
      torch.backends.cuda.matmul.allow_tf32 = True
      torch.backends.cudnn.allow_tf32 = True
      out_tf32 = model(z_test, t_raw_test, t_cond_test, temperature=t_star)
      tf32_err = float((out_tf32["v_pred"] - out_fp32["v_pred"]).abs().max().item())
      torch.backends.cuda.matmul.allow_tf32 = False
      torch.backends.cudnn.allow_tf32 = False

      # BF16 漂移与 FP16 3D GroupNorm 大动态范围平方上溢审计
      m_bf16 = KinesisRustProductionCore().to(device=device, dtype=torch.bfloat16)
      m_bf16.load_state_dict({k: v.detach().to(torch.bfloat16) for k, v in model.state_dict().items()})
      m_bf16.eval()
      out_bf16 = m_bf16(
        z_test.to(torch.bfloat16), t_raw_test.to(torch.bfloat16), t_cond_test.to(torch.bfloat16), temperature=t_star
      )
      bf16_err = float((out_bf16["v_pred"].float() - out_fp32["v_pred"]).abs().max().item())

      vid_high = torch.randn(2, 16, 5, 16, 16, device=device, dtype=torch.float32) * 290.0
      gn_ref = F.group_norm(vid_high, num_groups=4, eps=1e-5)
      vid_fp16 = vid_high.half()
      fp16_inf_ratio = float(torch.isinf(vid_fp16.view(2, 4, -1).pow(2).mean(dim=-1)).float().mean().item())
      safe_gn_err = float((F.group_norm(vid_fp16.float(), num_groups=4, eps=1e-5).half().float() - gn_ref).abs().max().item())

    if streaming_stem_err >= 1e-5:
      raise AssertionError(f"Expected streaming CausalConv3d err < 1e-5, got {streaming_stem_err}")
    if float(out_fp32["jev_score"][0].item()) <= float(out_fp32["jev_score"][2].item()) + 0.30:
      raise AssertionError(f"Expected clean clip Jev score > flickering clip score: {out_fp32['jev_score']}")

    st_path = out_dir / "kinesis_v1_core.safetensors"
    tensors_cpu = {k: v.detach().cpu().float().contiguous() for k, v in model.state_dict().items()}
    save_file(tensors_cpu, str(st_path), metadata={"framework": "pt", "project": "kinesis-v1.0.0"})
    st_info = inspect_safetensors_binary_header(st_path)
    st_path.unlink(missing_ok=True)

    scores_list = [round(float(x), 4) for x in out_fp32["jev_score"].detach().cpu().tolist()]
    guardrail_tau = round(0.5 * (scores_list[0] + scores_list[2]), 4)

    fixture = {
      "metadata": {
        "project": "kinesis-v1.0.0-rust-spatiotemporal-director",
        "gpu_trained_on": torch.cuda.get_device_name(0),
        "pytorch_version": torch.__version__,
        "ieee_fp32_strict_no_tf32": True,
      },
      "config": {
        "in_channels": model.in_channels,
        "latent_t": model.latent_t,
        "latent_h": model.latent_h,
        "latent_w": model.latent_w,
        "kernel_t": model.kernel_t,
        "patch_hw": model.patch_hw,
        "d_model": model.d_model,
        "num_heads": model.num_heads,
        "axes_dim": list(model.axes_dim),
        "d_mlp": model.d_mlp,
        "lora_r": model.lora_r,
        "lora_alpha": model.lora_alpha,
        "num_grades": model.num_grades,
        "norm_eps": model.norm_eps,
        "flow_shift_s": model.flow_shift_s,
        "base_dt": model.base_dt,
        "rope_theta": model.rope_theta,
        "calibrated_temperature": t_star,
        "guardrail_min_jev_score": guardrail_tau,
      },
      "safetensors_header_inspection": st_info,
      "weights": {
        k: {"shape": list(v.shape), "data": v.reshape(-1).tolist()} for k, v in tensors_cpu.items()
      },
      "test_inputs": {
        "batch_size": int(z_test.size(0)),
        "z_noisy_bcthw": z_test.detach().cpu().reshape(-1).tolist(),
        "t_raw": t_raw_test.detach().cpu().reshape(-1).tolist(),
        "t_cond": t_cond_test.detach().cpu().reshape(-1).tolist(),
      },
      "pytorch_golden_outputs": {
        "stem_feat_bcthw": out_fp32["stem_feat"].detach().cpu().reshape(-1).tolist(),
        "t_shifted": out_fp32["t_shifted"].detach().cpu().reshape(-1).tolist(),
        "v_pred_bcthw": out_fp32["v_pred"].detach().cpu().reshape(-1).tolist(),
        "z_denoised_bcthw": out_fp32["z_denoised"].detach().cpu().reshape(-1).tolist(),
        "v_pred_base_nolora_bcthw": out_nolora["v_pred"].detach().cpu().reshape(-1).tolist(),
        "jev_logits": out_fp32["jev_logits"].detach().cpu().reshape(-1).tolist(),
        "jev_probs": out_fp32["jev_probs"].detach().cpu().reshape(-1).tolist(),
        "jev_scores": out_fp32["jev_score"].detach().cpu().reshape(-1).tolist(),
      },
    }
    (out_dir / "kinesis_rust_fixture.json").write_text(
      json.dumps(fixture, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    return {
      "safetensors_header_inspection": st_info,
      "calibrated_temperature_t_star": round(t_star, 4),
      "guardrail_min_jev_score": guardrail_tau,
      "cross_precision_drift_audit": {
        "streaming_3chunk_vs_monolithic_stem_err": float(f"{streaming_stem_err:.3e}"),
        "streaming_3chunk_vs_monolithic_v_err": float(f"{streaming_v_err:.3e}"),
        "pytorch_merged_vs_unmerged_lora_err": float(f"{merged_lora_err:.3e}"),
        "ieee_fp32_vs_cpu_float64_max_abs_err": float(f"{fp32_vs_f64_err:.3e}"),
        "ada_tf32_vs_ieee_fp32_max_abs_err": float(f"{tf32_err:.3e}"),
        "bf16_vs_ieee_fp32_max_abs_err": float(f"{bf16_err:.3e}"),
        "naive_fp16_3d_groupnorm_overflow_inf_ratio": round(fp16_inf_ratio, 4),
        "fp32_upcast_3d_groupnorm_max_abs_err": float(f"{safe_gn_err:.3e}"),
      },
      "sample_golden_jev_scores": scores_list,
    }
  finally:
    torch.backends.cuda.matmul.allow_tf32 = prev_matmul
    torch.backends.cudnn.allow_tf32 = prev_cudnn
