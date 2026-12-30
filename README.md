# kinesis

[English](README.md) | [简体中文](README_CN.md)

[![CI](https://github.com/dioxuspress/kinesis/actions/workflows/ci.yml/badge.svg)](https://github.com/dioxuspress/kinesis/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Rust 2024](https://img.shields.io/badge/Rust-2024_Edition-orange.svg)](https://www.rust-lang.org/)
[![Zero unwrap()](https://img.shields.io/badge/unwrap()%2Fexpect()-0_denied-brightgreen.svg)](Cargo.toml)

**Zero-`unwrap()`, offline-verifiable Pure-Rust Dual-Engine 5D Spatiotemporal Video Generation & Async Director Engine**—bringing production 3D video generation primitives (streaming `CausalConv3d` with temporal `conv_cache`, `4k + 1` Causal 3D VAE frame validation, Rectified Flow `Flow Shift` timestep warping, `AdaLN-Zero` 6-way conditioning, `[T, H, W]` `3D Axial RoPE`, dynamic/pre-merged `DiT-LoRA`, `SageAttention` `K/V` sequence mean-shift, 7D Tubelet Unpatchify, 2nd-order temporal Laplacian flicker energy, and temperature-calibrated `Jev` physical quality guardrails) onto isolated native **`Candle 0.11.0`** and **`Burn 0.22.1 Flex`** backends plus a **`Tokio 1.49`** bounded-backpressure auto-resampling director in a single **`3.83 MiB`** stripped Release binary.

`kinesis` is split along strict compilation and runtime dependency boundaries into a **4-crate Rust 2024 Cargo Workspace** (`kinesis-core`, `kinesis-candle`, `kinesis-burn`, and `kinesis`). Every crate enforces workspace-wide `rust::unsafe_op_in_unsafe_fn = "deny"`, `clippy::unwrap_used = "deny"`, `clippy::expect_used = "deny"`, and `clippy::undocumented_unsafe_blocks = "deny"`. All **10 cross-language parity checks** match the cloud **NVIDIA L4 PyTorch** `IEEE-754 FP32` golden fixture (`fixtures/kinesis_rust_fixture.json`, SHA-256 locked, TF32 disabled) within **`< 1.0 × 10⁻⁵`**—with literal **`0.0`** bit-exact drift between 3-chunk streaming `conv_cache` and monolithic 6-frame `CausalConv3d` on both engines (vs **`6.7099`** explosion when `conv_cache` is dropped)—and all **12 offline tests**, **7 CLI subcommands**, and the Release microbenchmark suite execute 100% offline in **`0.37 s`** with zero external services.

- **Companion 7-Chapter / 28-Lesson Column (Chinese)**: [Video Generation Principles & Fine-Tuning in Practice (`kinesis v0.1 → v1.0.0`)](https://rustineverything.app/course/video-gen-finetuning)
- **Engineering Case Study**: [rustineverything.app/case/kinesis](https://rustineverything.app/case/kinesis)
- **Companion Rust & AI Deep-Dives**: [`candle`](https://rustineverything.app/docs/candle) · [`burn`](https://rustineverything.app/docs/burn) · [`pytorch-to-candle`](https://rustineverything.app/docs/pytorch-to-candle) · [`pytorch-to-burn`](https://rustineverything.app/docs/pytorch-to-burn) · [`tokio`](https://rustineverything.app/docs/tokio) · [1D & 3D Causal Convolution Lab](https://rustineverything.app/ai/components/causal-conv-1d-and-3d) · [IEEE-754 / BF16 / FP8 Math](https://rustineverything.app/ai/math/ieee754-bf16-fp8-numerical-math) · [Calibration & ECE Math](https://rustineverything.app/ai/math/proper-scoring-calibration-ece)

---

## Architecture Overview

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/arch.dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/images/arch.light.svg">
  <img alt="kinesis v1.0.0 Pure-Rust Dual-Engine 5D Spatiotemporal Video Generation and Async Director Architecture" src="docs/images/arch.light.svg">
</picture>

---

## Workspace Map (4 Physical-Boundary Crates)

| Crate | Physical Boundary & Responsibility | Zero-Coupling Guarantee (CI `cargo tree` Enforced) | Tests |
| :--- | :--- | :--- | :---: |
| [`kinesis-core`](crates/kinesis-core) | Pure-Rust 5D spatiotemporal primitives: FIPS-180-4 SHA-256 fixture lock (`5ec02270...`), byte-deterministic zero-pickle `SafeTensors` packer (`b45c522f...`, `23` tensors / `19,765` F32 params), `4k + 1` Causal 3D VAE frame guard (`48`-frame flicker rejection), temporal micro-chunk `conv_cache` planner, Rectified Flow `Flow Shift` schedule, `[T, H, W]` `3D Axial RoPE` builder & orthogonality auditor, and parity gates | **Zero ML backends, zero async runtime** — normal deps are strictly `serde`, `serde_json`, and `safetensors` (`candle`, `burn`, and `tokio` completely absent) | `6` unit & reverse gates |
| [`kinesis-candle`](crates/kinesis-candle) | Isolated **`Candle 0.11.0`** 5D engine: `CandleKinesisEngine` slicing 5D `[C_out, C_in, k_T, 3, 3]` `CausalConv3d` weights along time into `k_T` 2D `Conv2d` kernels with streaming `conv_cache`, `AdaLN-Zero` 6-way modulation, hot-swappable & pre-merged `DiT-LoRA`, `SageAttention` `K/V` mean-shift, 7D Tubelet Unpatchify, Euler step, and 2nd-order Laplacian `Jev` guardrail | **Zero `burn`, zero `tokio`** — isolates `candle-core` / `candle-nn` behind `kinesis-core` data contracts | `2` engine & reverse gates |
| [`kinesis-burn`](crates/kinesis-burn) | Isolated **`Burn 0.22.1` (`Flex` SIMD)** 5D engine: `BurnKinesisEngine` using native 5D `burn_conv3d` + `conv_cache` streaming, explicit `.transpose()` SafeTensors linear contract, 6D rank-folded `(B * T)` Tubelet Unpatchify + `swap_dims(1, 2)`, `SageAttention` `K/V` shift, and calibrated `Jev` guardrail (**`226.93 µs`** Release `Batch = 3`) | **Zero `candle`, zero `tokio`** — isolates `burn` cleanly behind `kinesis-core` data contracts | `2` engine & reverse transpose/cache gates |
| [`kinesis`](crates/kinesis) | Bounded **`Tokio 1.49`** async director (`mpsc` non-blocking burst backpressure, `Arc<Semaphore>` concurrency cap, `spawn_blocking` `Jev` auto-resampling retry loop recovering flickering clips `0.1873 -> 2.4443`), full verification runner, microbenchmark suite, and zero-extra-dep 7-subcommand binary (**`3.83 MiB`** stripped Release) | Composes all three decoupled crates at the application root with zero cross-backend leakage | `2` full-stack & CLI |

---

## Cloud NVIDIA L4 PyTorch vs. Native Rust 10-Metric Parity Ledger

All parity metrics below are verified offline against [`fixtures/kinesis_rust_fixture.json`](fixtures/kinesis_rust_fixture.json) (exported on cloud **NVIDIA L4 `sm_89`**, PyTorch `2.14.1+cu130`, Ada `TF32` explicitly disabled via [`reference/python/export_kinesis_rust_fixture.py`](reference/python/export_kinesis_rust_fixture.py), SHA-256 `5ec02270c4b9ff5da8377a34163b96f3351448f0e8cf863ff2c99e1f541c68c8`):

| Verification Target (`Batch = 3` · `4×6×4×4` 5D Latent · `23` F32 Tensors) | PyTorch `IEEE-754 FP32` | Rust `Candle 0.11.0` | Rust `Burn 0.22.1 (Flex)` | Gate |
| :--- | :---: | :---: | :---: | :---: |
| **`stem_feat` (5D `CausalConv3d` Stem) Max Abs Err** | `0.0` (ref) | **`2.86 × 10⁻⁶`** | **`2.86 × 10⁻⁶`** | `< 1.0e-5` |
| **3-Chunk Streaming `conv_cache` vs Monolithic 6-Frame Drift** | `0.0` | **`0.0` (Bit-Exact!)** | **`0.0` (Bit-Exact!)** | `< 1.0e-6` |
| **`t_shifted` (`Flow Shift s = 5.0`) Max Abs Err** | `0.0` (ref) | **`0.0`** | **`0.0`** | `< 1.0e-5` |
| **`v_pred` (7D Tubelet Unpatchify Velocity) Max Abs Err** | `0.0` (ref) | **`4.05 × 10⁻⁶`** | **`8.46 × 10⁻⁶`** | `< 1.0e-5` |
| **`z_denoised` (Flow-Shift Euler 5D Latent) Max Abs Err** | `0.0` (ref) | **`5.96 × 10⁻⁷`** | **`1.37 × 10⁻⁶`** | `< 1.0e-5` |
| **Hot-Swapped Base Mode (`lora_scale = 0.0`) Max Abs Err** | `0.0` (ref) | **`3.10 × 10⁻⁶`** | **`3.34 × 10⁻⁶`** | `< 1.0e-5` |
| **Pre-Merged vs Dynamic `DiT-LoRA` Parity Drift** | `2.38 × 10⁻⁶` | **`2.86 × 10⁻⁶`** | — | `< 1.0e-5` |
| **`SageAttention` `K/V` Mean-Shift vs Raw Attention Drift** | — | **`3.22 × 10⁻⁶`** | — | `< 1.0e-5` |
| **`Jev` Guardrail (`T* = 2.5465`, `tau = 1.3161`) Probs / Score Err** | `[2.4449, 0.5227, 0.1873]` | **`1.79e-7` / `4.17e-7`** | **`2.38e-7` / `7.15e-7`** | `< 1.0e-5` |
| **`Tokio` Director Audit (Clean / Healed / Reject / Backpressure)** | — | **`1× (2.4449)` / `2× (2.4443)` / `true` / `true`** | — | Fail-closed |

### Four Spatiotemporal Engineering Pitfalls Caught by Reverse Red/Green Gates

1. **Dropping `conv_cache` Across Temporal Chunks**: Splitting 6 latent frames into 3 chunks of `chunk_t = 2` without forwarding the `kernel_t - 1 = 2` frame `conv_cache` explodes stem error to **`6.7099`**, whereas forwarding `conv_cache` yields exact **`0.0`** on both Candle and Burn Flex (asserted in both crates and exposed via `kinesis causal-stream`).
2. **Violating the `4k + 1` Causal 3D VAE Frame Rule**: Passing `48` frames (`2s @ 24fps`) instead of `49` (`4×12 + 1`) corrupts the final 4-frame causal quartet and causes tail-frame dark flicker (rejected by `validate_causal_vae_frames(48)`).
3. **Ada `TF32` Truncation & Naive `FP16` 3D `GroupNorm` Overflow**: Exporting on NVIDIA L4 with `allow_tf32 = True` injects **`8.426 × 10⁻³`** drift (`842×` over `1e-5`), and computing 3D `GroupNorm` variance in raw `FP16` at large video latent amplitudes (`290×`) overflows **`100.0%`** to `inf` (`fixtures/colab_metrics.json`).
4. **Burn SafeTensors Linear Layout & 6D Rank-Folded Unpatchify**: Omitting `.transpose()` on PyTorch `[d_out, d_in]` linear weights breaks parity immediately (caught by `test_burn_safetensors_linear_transpose_contract_red_gate`); folding `(B * T)` into dim 0 lets Burn's static `Tensor<6>` execute exact 7D Tubelet Unpatchify.

---

## Verified Offline Release Benchmark Ledger

Recorded directly in [`benchmarks/offline_metrics.json`](benchmarks/offline_metrics.json) via `python3 scripts/run_offline_benchmarks.py --profile release` (`rustc 1.101.0`, `Darwin arm64`, `suite_wall_s = 0.37 s`, `100%` offline, `0` failures):

| Subsystem / Benchmark Stage | Release Mean Latency | Throughput | Key Engineering Detail |
| :--- | :---: | :---: | :--- |
| **Stripped Dual-Engine Single Binary (`kinesis`)** | **`3.83 MiB`** (`4,019,824 B`) | — | Contains Candle `0.11`, Burn `0.22.1 Flex`, SafeTensors & Tokio `1.49` |
| **Byte-Deterministic `SafeTensors` Pack + `SHA-256`** | **`409.35 µs`** | `2,442.9 /s` | `80,916 B`, `23` F32 tensors (`19,765` params), digest `b45c522f...` |
| **`Flow Shift` 24-Step + `81f` `4k+1` VAE Chunk Plan** | **`0.15 µs`** | **`6,713,212 /s`** | Validates `81 -> 21` latent frames & `chunk_t=4` overlap plan |
| **`3D Axial RoPE` Build & Norm Audit (`6×2×2 = 24` Tok)** | **`0.94 µs`** | **`1,065,485 /s`** | `axes_dim=[4,2,2]`, max unit-circle err `1.19e-7` |
| **`Burn 0.22.1 Flex` 5D Full Forward (`Batch = 3`, Mono)** | **`226.93 µs`** | **`4,406.7 /s`** | Native 5D `burn_conv3d` SIMD + 6D rank-folded Unpatchify (`6.76×` vs Candle) |
| **`Burn 0.22.1 Flex` 5D Streaming (`Batch = 3`, `3` Chunks)** | **`268.82 µs`** | **`3,720.0 /s`** | `0.0` drift vs monolithic, `50.0%` peak temporal buffer reduction |
| **`Candle 0.11` 5D Full Forward (`Batch = 3`, Merged LoRA)** | **`1,534.40 µs`** | `651.7 /s` | `k_T = 3` temporal-sliced 2D `Conv2d` + Sage K/V shift + `Jev` |
| **`Candle 0.11` 5D Streaming (`Batch = 3`, Dynamic LoRA)** | **`1,544.39 µs`** | `647.5 /s` | Hot-swappable Q/V LoRA + `0.0` streaming `conv_cache` drift |
| **`Tokio` Director Audit (`3` Shots + Backpressure)** | **`1.06 ms`** | `940.5 /s` | Clean `1×`, flicker healed `2×`, unrecoverable reject & `mpsc` drop |

---

## Companion Cloud NVIDIA L4 GPU Highlights (`fixtures/colab_metrics.json`)

- **VBench Non-Compensatory Quality Audit (`30` clips × `17` frames)**: Composite score clearly separates `gold_coherent_motion` (`0.7887`) from `frozen_slideshow` (`0.2357`, despite `1.0` subject/flicker scores) and `vae_2d_flicker` (`0.2889`, despite `0.9841` single-frame imaging quality).
- **`Qwen2.5-VL-3B-Instruct` Dual-Stream `Jev` Physics Judge**: Single-prefill `Jev` runs in **`134.34 ms`** vs `3,166.76 ms` for 64-token CoT (**`23.57×`** speedup); adding optical-flow telemetry drops Grade-1 subframe flicker false-pass rate from `25.0%` to **`0.0%`** and lifts held-out accuracy `40.0% -> 95.0%` (`ROC-AUC = 0.9451`, `Spearman rho = 0.8582`, `T* = 6.361`).
- **`Wan2.1-T2V-1.3B` Training-Free Acceleration (`SageAttention` + `TeaCache` + `Ada FP8`)**: `SageAttention` `K/V` mean-shift adds **`+13.08 dB`** INT8 SNR on non-QK-Norm DiT (`60.80 -> 73.88 dB`); `TeaCache` (`Pearson r = 0.9963`) delivers **`1.81×`** (`45.40 dB` conservative) to **`2.94×`** (`3,195 ms` vs `9,395 ms` turbo + Sage); `Ada FP8` across `300` linear layers cuts weight storage **`-48.92%`** (`2,713.5 -> 1,386.0 MiB`).

---

## Quick Start (100% Offline)

### 1. Format, Strict Clippy, 4-Crate Physical Boundary Check & All 12 Tests

```bash
git clone https://github.com/dioxuspress/kinesis.git && cd kinesis
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

### 2. Run All 7 Production CLI Subcommands

```bash
# Build stripped Release binary (3.83 MiB)
cargo build --release -p kinesis --bin kinesis

# 1) Full L4 IEEE-754 FP32 cross-language parity across Candle, Burn Flex & Tokio
./target/release/kinesis verify-golden

# 2) Assemble and inspect the byte-deterministic 23-tensor SafeTensors image
./target/release/kinesis safetensors-inspect

# 3) Compute Rectified Flow shift schedule & validate 4k+1 Causal 3D VAE frame count
./target/release/kinesis flow-shift --shift-s 5.0 --steps 8 --frames 49

# 4) Verify streaming CausalConv3d conv_cache (0.0 drift) vs dropped-cache explosion (6.71)
./target/release/kinesis causal-stream --chunk-t 2 --engine both

# 5) Build & audit [T, H, W] 3D Axial RoPE orthogonality and norm preservation
./target/release/kinesis rope-3d --grid-t 6 --grid-h 2 --grid-w 2 --theta 100.0

# 6) Run Tokio bounded-queue backpressure & calibrated Jev auto-resample director audit
./target/release/kinesis director-audit

# 7) Run full offline verification gate + microbenchmark suite (--json for ledger output)
./target/release/kinesis bench --json
```

### 3. Reproduce the Verified Release Benchmark Ledger

```bash
python3 scripts/run_offline_benchmarks.py --profile release
```

---

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
