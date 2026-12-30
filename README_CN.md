# kinesis

[English](README.md) | [简体中文](README_CN.md)

[![CI](https://github.com/dioxuspress/kinesis/actions/workflows/ci.yml/badge.svg)](https://github.com/dioxuspress/kinesis/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Rust 2024](https://img.shields.io/badge/Rust-2024_Edition-orange.svg)](https://www.rust-lang.org/)
[![Zero unwrap()](https://img.shields.io/badge/unwrap()%2Fexpect()-0_denied-brightgreen.svg)](Cargo.toml)

**零 `unwrap()`、100% 离线可验证的纯 Rust 双引擎 5D 时空视频生成与异步导演护栏引擎**——将工业级 3D 视频生成核心原语（带帧边界缓存 `conv_cache` 的流式 `CausalConv3d`、`4k + 1` Causal 3D VAE 帧数铁律、Rectified Flow `Flow Shift` 分辨率感知时间步扭曲、`AdaLN-Zero` 6 路调制、`[T, H, W]` `3D Axial RoPE`、热插拔与预合并 `DiT-LoRA`、`SageAttention` `K/V` 序列均值去偏、7D Tubelet Unpatchify、二阶时间拉普拉斯闪烁能量及温度校准 `Jev` 物理质量护栏）原生落地至物理隔离的 **`Candle 0.11.0`** 与 **`Burn 0.22.1 Flex`** 双后端及 **`Tokio 1.49`** 有界背压自动重采样导演网关，stripped Release 双引擎单体二进制仅 **`3.83 MiB`**。

`kinesis` 沿真实编译与运行时依赖边界拆分为 **4-Crate Rust 2024 Cargo Workspace**（`kinesis-core`、`kinesis-candle`、`kinesis-burn`、`kinesis`）。全工作区强制启用 `rust::unsafe_op_in_unsafe_fn = "deny"`、`clippy::unwrap_used = "deny"`、`clippy::expect_used = "deny"` 与 `clippy::undocumented_unsafe_blocks = "deny"`。全部 **10 项跨语言数值断言**与云端 **NVIDIA L4 PyTorch** `IEEE-754 FP32` 黄金夹具（`fixtures/kinesis_rust_fixture.json`，SHA-256 锁定，关闭 Ada TF32）对齐误差均 **`< 1.0 × 10⁻⁵`**——其中双引擎 3 微块流式 `conv_cache` vs 整段 6 帧推理误差严格为 **`0.0`**（对比丢弃 `conv_cache` 时边界漂移飙至 **`6.7099`**）；全部 **12 项离线测试**、**7 个 CLI 子命令**与 Release 压测套件在 **`0.37 s`** 内 100% 离线跑完，零外部服务依赖。

- **配套 7 章 28 课深度专栏**：[视频生成模型原理与微调实战（`kinesis v0.1 → v1.0.0`）](https://rustineverything.app/course/video-gen-finetuning)
- **工程案例解析**：[rustineverything.app/case/kinesis](https://rustineverything.app/case/kinesis)
- **配套 Rust 与 AI 源码/实验台**：[`candle`](https://rustineverything.app/docs/candle) · [`burn`](https://rustineverything.app/docs/burn) · [`pytorch-to-candle`](https://rustineverything.app/docs/pytorch-to-candle) · [`pytorch-to-burn`](https://rustineverything.app/docs/pytorch-to-burn) · [`tokio`](https://rustineverything.app/docs/tokio) · [1D 与 3D 时间因果卷积实验台](https://rustineverything.app/ai/components/causal-conv-1d-and-3d) · [IEEE-754 / BF16 / FP8 数值数学](https://rustineverything.app/ai/math/ieee754-bf16-fp8-numerical-math) · [置信度校准与 ECE 数学](https://rustineverything.app/ai/math/proper-scoring-calibration-ece)

---

## 系统架构全景

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/arch.dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/images/arch.light.svg">
  <img alt="kinesis v1.0.0 纯 Rust 双引擎 5D 时空视频生成与异步导演护栏架构图" src="docs/images/arch.light.svg">
</picture>

---

## 4-Crate 物理边界映射

| Crate | 物理边界与核心职责 | 零耦合保证（CI `cargo tree` 强门禁） | 测试 |
| :--- | :--- | :--- | :---: |
| [`kinesis-core`](crates/kinesis-core) | 零 ML、零异步纯 Rust 5D 时空原语：FIPS-180-4 SHA-256 夹具锁定（`5ec02270...`）、跨进程字节级确定性 `SafeTensors` 组装器（`b45c522f...`，`23` 张量 / `19,765` F32 参数）、`4k + 1` Causal 3D VAE 帧数门禁（拦截 `48` 帧尾段黑闪）、流式 `conv_cache` 分块规划、`Flow Shift` 时间步扭曲、`[T, H, W]` `3D Axial RoPE` 建表与正交审计及数值对账门禁 | **零 ML 框架、零异步运行时** — 正常依赖严格仅含 `serde`、`serde_json` 与 `safetensors`（完全无 `candle`、`burn`、`tokio`） | `6` 项单测与反向必红门禁 |
| [`kinesis-candle`](crates/kinesis-candle) | 物理隔离的 **`Candle 0.11.0`** 5D 视频推理引擎：`CandleKinesisEngine` 将 5D `[C_out, C_in, k_T, 3, 3]` 因果卷积核沿时间轴拆解为 `k_T` 个 2D `Conv2d` 切片配合流式 `conv_cache`，串联 `AdaLN-Zero` 6 路调制、动态/预合并 `DiT-LoRA`、`SageAttention` `K/V` 去偏、7D Tubelet Unpatchify、欧拉去噪与二阶闪烁 `Jev` 护栏 | **零 `burn`、零 `tokio`** — 将 `candle-core` / `candle-nn` 干净隔离在 `kinesis-core` 数据契约之后 | `2` 项引擎与反向门禁 |
| [`kinesis-burn`](crates/kinesis-burn) | 物理隔离的 **`Burn 0.22.1`（`Flex` 纯 Rust SIMD）** 5D 引擎：`BurnKinesisEngine` 直接调用原生 5D `burn_conv3d` + `conv_cache` 流式分块、显式履行 PyTorch `.safetensors` 线性权重 `.transpose()` 契约与 `(B * T)` 6D 秩折叠 Tubelet Unpatchify（Release `Batch = 3` 仅 **`226.93 µs`**） | **零 `candle`、零 `tokio`** — 将 `burn` 干净隔离在 `kinesis-core` 数据契约之后 | `2` 项引擎与转置/缓存反向门禁 |
| [`kinesis`](crates/kinesis) | 有界 **`Tokio 1.49`** 异步导演网关（有界 `mpsc` 洪峰微秒拒载、`Arc<Semaphore>` 并发槽隔离、`spawn_blocking` 校准 `Jev` 自动重采样闭环将 `0.1873` 闪烁废片自愈至 `2.4443`）、端到端对账器、微秒压测套件与零额外依赖 7 子命令单体二进制（stripped Release **`3.83 MiB`**） | 仅在应用组合根汇合三大解耦库，零跨后端泄漏 | `2` 项全栈与 CLI 单测 |

---

## 云端 NVIDIA L4 PyTorch vs 原生 Rust 双引擎 10 项对账单

以下全部指标均针对 [`fixtures/kinesis_rust_fixture.json`](fixtures/kinesis_rust_fixture.json) 100% 离线确定性复现（导出自云端 **NVIDIA L4 `sm_89`**，PyTorch `2.14.1+cu130`，通过 [`reference/python/export_kinesis_rust_fixture.py`](reference/python/export_kinesis_rust_fixture.py) 强制关闭 Ada `TF32`，SHA-256 锁定为 `5ec02270c4b9ff5da8377a34163b96f3351448f0e8cf863ff2c99e1f541c68c8`）：

| 核验维度（`Batch = 3` · `4×6×4×4` 5D 潜变量 · `23` 个 F32 张量） | PyTorch `IEEE-754 FP32` | Rust `Candle 0.11.0` | Rust `Burn 0.22.1 (Flex)` | 验收红线 |
| :--- | :---: | :---: | :---: | :---: |
| **`stem_feat`（5D `CausalConv3d` 干路）最大绝对误差** | `0.0`（基准） | **`2.86 × 10⁻⁶`** | **`2.86 × 10⁻⁶`** | `< 1.0e-5` |
| **流式 3 微块 `conv_cache` vs 整段 6 帧等价漂移** | `0.0` | **`0.0`（逐比特全等！）** | **`0.0`（逐比特全等！）** | `< 1.0e-6` |
| **`t_shifted`（`Flow Shift s = 5.0` 扭曲步）最大误差** | `0.0`（基准） | **`0.0`** | **`0.0`** | `< 1.0e-5` |
| **`v_pred`（7D Tubelet Unpatchify 速度场）最大绝对误差** | `0.0`（基准） | **`4.05 × 10⁻⁶`** | **`8.46 × 10⁻⁶`** | `< 1.0e-5` |
| **`z_denoised`（流匹配单步去噪 5D 潜变量）最大误差** | `0.0`（基准） | **`5.96 × 10⁻⁷`** | **`1.37 × 10⁻⁶`** | `< 1.0e-5` |
| **热插拔零倍率基座切换（`lora_scale = 0.0`）最大误差** | `0.0`（基准） | **`3.10 × 10⁻⁶`** | **`3.34 × 10⁻⁶`** | `< 1.0e-5` |
| **预合并 vs 动态双乘 `DiT-LoRA` 对账误差** | `2.38 × 10⁻⁶` | **`2.86 × 10⁻⁶`** | — | `< 1.0e-5` |
| **`SageAttention` `K/V` 均值去偏 vs 原始注意力误差** | — | **`3.22 × 10⁻⁶`** | — | `< 1.0e-5` |
| **`Jev` 护栏（`T* = 2.5465`, `tau = 1.3161`）概率 / 评分误差** | `[2.4449, 0.5227, 0.1873]` | **`1.79e-7` / `4.17e-7`** | **`2.38e-7` / `7.15e-7`** | `< 1.0e-5` |
| **`Tokio` 导演审计（良片放行 / 闪片自愈 / 不可救拦截 / 背压）** | — | **`1× (2.4449)` / `2× (2.4443)` / `true` / `true`** | — | 零死锁零泄漏 |

### 反向必红门禁锁死的四大时空视频工程雷区

1. **丢弃跨块 `conv_cache` 导致边界爆炸**：将 6 潜帧按 `chunk_t = 2` 切分为 3 微块时，若不向前传递 `kernel_t - 1 = 2` 帧 `conv_cache`，干路特征漂移瞬间飙至 **`6.7099`**；传递 `conv_cache` 则双引擎均严格归零为 **`0.0`**（可在 `kinesis causal-stream` 一键复现）。
2. **违反 `4k + 1` Causal 3D VAE 帧长铁律**：喂入 `48` 帧（2 秒 24fps）而非 `49` 帧（`4×12 + 1`）会截断尾部时间四元组引发片尾黑闪（由 `validate_causal_vae_frames(48)` 显式拦截）。
3. **Ada `TF32` 截断与裸 `FP16` 3D `GroupNorm` 100% 溢出**：云端 L4 若忘记关闭 `allow_tf32`，跨语言漂移高达 **`8.426 × 10⁻³`**（超标 `842` 倍）；5D 高幅值特征下裸 `FP16` `GroupNorm` 平方均值 **`100.0%`** 溢出为 `inf`（`fixtures/colab_metrics.json`）。
4. **`Burn` SafeTensors 线性层转置与 6D 秩折叠 Unpatchify**：读取 PyTorch `[d_out, d_in]` 权重若漏调 `.transpose()` 会立即爆出误差（由 `test_burn_safetensors_linear_transpose_contract_red_gate` 反向锁定）；通过将 `(B * T)` 折叠入第 0 维，静态秩 `BurnTensor<6>` 零拷贝等价实现 7D Tubelet Unpatchify。

---

## 离线 Release 基准实测账本

全部延迟与吞吐指标均由 `python3 scripts/run_offline_benchmarks.py --profile release` 直接落盘至 [`benchmarks/offline_metrics.json`](benchmarks/offline_metrics.json)（`rustc 1.101.0`，`Darwin arm64`，全套校验+压测总耗时 **`0.37 s`**，100% 离线零失败）：

| 子系统 / 基准阶段 | Release 平均耗时 | 吞吐 | 核心工程特征 |
| :--- | :---: | :---: | :--- |
| **双引擎 Stripped 单体二进制（`kinesis`）** | **`3.83 MiB`** (`4,019,824 B`) | — | 内置 Candle `0.11`、Burn `0.22.1 Flex`、SafeTensors 与 Tokio `1.49` |
| **字节级确定性 `SafeTensors` 组装 + `SHA-256`** | **`409.35 µs`** | `2,442.9 /s` | `80,916 B`、`23` 张量（`19,765` 参数），恒定摘要 `b45c522f...` |
| **`Flow Shift` 24 步 + `81f` `4k+1` VAE 规划** | **`0.15 µs`** | **`6,713,212 /s`** | 校验 `81 -> 21` 潜帧与 `chunk_t=4` 重叠分块计划 |
| **`3D Axial RoPE` 建表与正交审计（`6×2×2 = 24` 词）** | **`0.94 µs`** | **`1,065,485 /s`** | `axes_dim=[4,2,2]`，单位圆最大误差 `1.19e-7` |
| **`Burn 0.22.1 Flex` 5D 全图前向（`Batch = 3`, 整段）** | **`226.93 µs`** | **`4,406.7 /s`** | 原生 5D `burn_conv3d` SIMD + 6D 秩折叠（比 Candle 快 **`6.76×`**） |
| **`Burn 0.22.1 Flex` 5D 流式前向（`Batch = 3`, `3` 微块）** | **`268.82 µs`** | **`3,720.0 /s`** | 对比整段严格 **`0.0`** 漂移，峰值时间帧缓冲直降 `50.0%` |
| **`Candle 0.11` 5D 全图前向（`Batch = 3`, 预合并 LoRA）** | **`1,534.40 µs`** | `651.7 /s` | `k_T = 3` 时间切片 2D `Conv2d` + Sage K/V 去偏 + `Jev` |
| **`Candle 0.11` 5D 流式前向（`Batch = 3`, 动态 LoRA）** | **`1,544.39 µs`** | `647.5 /s` | 热插拔 Q/V LoRA + **`0.0`** 流式 `conv_cache` 漂移 |
| **`Tokio` 导演异步审计（3 镜头 + 有界背压）** | **`1.06 ms`** | `940.5 /s` | 良片 `1×`、闪片 `2×` 自愈、不可救拦截与满队列微秒拒载 |

---

## 配套云端 NVIDIA L4 真机实测亮点（`fixtures/colab_metrics.json`）

- **VBench 非补偿多维评测（`30` 段 × `17` 帧）**：综合分清晰剥离 `gold_coherent_motion`（`0.7887`）与 `frozen_slideshow`（`0.2357`，尽管其主体/闪烁单项达 `1.0`）及 `vae_2d_flicker`（`0.2889`，尽管单帧画质高达 `0.9841`）。
- **`Qwen2.5-VL-3B-Instruct` 双路光流 `Jev` 物理裁判**：单次 Prefill 仅 **`134.34 ms`**，对比 64-tok CoT（`3,166.76 ms`）提速 **`23.57×`**；接入光流遥测后，子帧闪烁 Grade-1 误放行率由 `25.0%` 压至 **`0.0%`**，留出集准确率由 `40.0%` 跃升至 **`95.0%`**（`ROC-AUC = 0.9451`，`Spearman rho = 0.8582`，`T* = 6.361`）。
- **`Wan2.1-T2V-1.3B` 免重训加速（`SageAttention` + `TeaCache` + `Ada FP8`）**：`SageAttention` `K/V` 均值去偏在非 QK-Norm DiT 上净增 **`+13.08 dB`** INT8 SNR（`60.80 -> 73.88 dB`）；`TeaCache`（`Pearson r = 0.9963`）实现 **`1.81×`**（`45.40 dB` 保守档）至 **`2.94×`**（`3,195 ms` vs `9,395 ms` 极速+Sage 档）加速；`300` 层 `Ada FP8` 压减权重存储 **`-48.92%`**（`2,713.5 -> 1,386.0 MiB`）。

---

## 快速上手（100% 离线）

### 1. 格式化、零 `unwrap()` Clippy、4-Crate 物理边界核验与全部 12 项测试

```bash
git clone https://github.com/dioxuspress/kinesis.git && cd kinesis
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

### 2. 运行全部 7 个生产 CLI 子命令

```bash
# 编译 stripped Release 单体二进制（3.83 MiB）
cargo build --release -p kinesis --bin kinesis

# 1) 全链路 L4 IEEE-754 FP32 黄金对账（Candle + Burn Flex + Tokio）
./target/release/kinesis verify-golden

# 2) 组装并检视字节级确定性 23 张量 SafeTensors 镜像
./target/release/kinesis safetensors-inspect

# 3) 计算 Flow Shift 时间步表并校验 4k+1 Causal 3D VAE 合法帧长
./target/release/kinesis flow-shift --shift-s 5.0 --steps 8 --frames 49

# 4) 对比流式 CausalConv3d conv_cache（0.0 漂移）与丢弃缓存爆炸（6.71）
./target/release/kinesis causal-stream --chunk-t 2 --engine both

# 5) 构造并核验 [T, H, W] 3D Axial RoPE 单位圆与范数守恒
./target/release/kinesis rope-3d --grid-t 6 --grid-h 2 --grid-w 2 --theta 100.0

# 6) 运行 Tokio 有界背压与校准 Jev 自动重采样导演审计
./target/release/kinesis director-audit

# 7) 运行全量离线门禁与微秒级子系统压测（--json 输出机器可读账本）
./target/release/kinesis bench --json
```

### 3. 一键复现 Release 离线性能账本

```bash
python3 scripts/run_offline_benchmarks.py --profile release
```

---

## 开源协议

基于 [Apache License 2.0](LICENSE) 协议开源。
