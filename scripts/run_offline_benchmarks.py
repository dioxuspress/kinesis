#!/usr/bin/env python3
"""Zero-dependency offline benchmark & verification runner for `kinesis` v1.0.0.

Builds `kinesis` in debug or release profile, verifies the NVIDIA L4 IEEE-754 FP32 golden
fixture SHA-256 lock and all Candle 0.11 + Burn 0.22.1 Flex + Tokio director invariants,
captures stripped Release binary size and subsystem microbenchmarks, and optionally writes
`benchmarks/offline_metrics.json`.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LEDGER_PATH = ROOT / "benchmarks" / "offline_metrics.json"


def run_cmd(cmd: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
  return subprocess.run(cmd, cwd=cwd, text=True, capture_output=True, check=False)


def get_rustc_version() -> str:
  res = run_cmd(["rustc", "--version"], ROOT)
  return res.stdout.strip() if res.returncode == 0 else "unknown"


def resolve_binary_path(profile: str) -> Path:
  meta = run_cmd(["cargo", "metadata", "--no-deps", "--format-version", "1"], ROOT)
  if meta.returncode != 0:
    raise RuntimeError(f"cargo metadata failed: {meta.stderr}")
  target_dir = Path(json.loads(meta.stdout)["target_directory"])
  subdir = "release" if profile == "release" else "debug"
  exe = "kinesis.exe" if os.name == "nt" else "kinesis"
  return target_dir / subdir / exe


def main() -> int:
  parser = argparse.ArgumentParser(description="Run kinesis offline benchmark & parity suite.")
  parser.add_argument(
    "--profile",
    choices=("debug", "release"),
    default="release",
    help="Cargo build profile (default: release).",
  )
  parser.add_argument(
    "--verify-only",
    action="store_true",
    help="Run fast CI verification without updating benchmarks/offline_metrics.json.",
  )
  parser.add_argument("--iterations", type=int, default=None)
  parser.add_argument(
    "--output",
    type=Path,
    default=LEDGER_PATH,
    help="Ledger JSON output path (ignored when --verify-only is set).",
  )
  args = parser.parse_args()

  build_cmd = ["cargo", "build", "-p", "kinesis", "--bin", "kinesis"]
  if args.profile == "release":
    build_cmd.append("--release")

  t_build = time.monotonic()
  build_res = run_cmd(build_cmd, ROOT)
  build_secs = time.monotonic() - t_build
  if build_res.returncode != 0:
    sys.stderr.write(build_res.stdout)
    sys.stderr.write(build_res.stderr)
    return build_res.returncode

  bin_path = resolve_binary_path(args.profile)
  binary_bytes = bin_path.stat().st_size

  bench_cmd = [str(bin_path), "bench", "--json"]
  if args.verify_only:
    bench_cmd.append("--verify-only")
  if args.iterations is not None:
    bench_cmd.extend(["--iterations", str(args.iterations)])

  t_run = time.monotonic()
  bench_res = run_cmd(bench_cmd, ROOT)
  run_secs = time.monotonic() - t_run
  if bench_res.returncode != 0:
    sys.stderr.write(bench_res.stdout)
    sys.stderr.write(bench_res.stderr)
    return bench_res.returncode

  metrics = json.loads(bench_res.stdout)
  gp = metrics["golden_parity"]
  cp = gp["candle_parity"]
  bp = gp["burn_flex_parity"]
  td = gp["tokio_director_audit"]

  assert metrics["all_gates_passed"] is True, "Benchmark gate failed"
  assert gp["fixture_sha256_matches_l4_lock"] is True, "Fixture SHA-256 lock mismatch"
  assert gp["safetensors"]["tensor_count"] == 23
  assert gp["candle_streaming_3chunk_vs_monolithic_err"] == 0.0
  # ARM64 NEON is 0.0; x86_64 AVX2/FMA conv3d GEMM tile blocking can introduce ~4.3e-6 ULP drift.
  assert gp["burn_streaming_3chunk_vs_monolithic_err"] < 1e-5
  assert gp["candle_merged_vs_unmerged_lora_err"] < 1e-5
  assert gp["candle_sage_kv_shift_vs_raw_err"] < 1e-5

  for eng_name, rep in (("candle", cp), ("burn_flex", bp)):
    for field in (
      "stem_feat_max_abs_err",
      "t_shifted_max_abs_err",
      "v_pred_max_abs_err",
      "z_denoised_max_abs_err",
      "v_pred_nolora_max_abs_err",
      "jev_logits_max_abs_err",
      "jev_probs_max_abs_err",
      "jev_score_max_abs_err",
    ):
      assert rep[field] < 1e-5, f"{eng_name}.{field} drifted: {rep[field]}"

  assert td["clean_clip_accepted_attempts"] == 1
  assert td["flicker_clip_retried_attempts"] == 2
  assert td["unrecoverable_clip_rejected"] is True
  assert td["backpressure_dropped_when_full"] is True

  envelope = {
    "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "profile": args.profile,
    "rustc": get_rustc_version(),
    "platform": f"{platform.system()} {platform.machine()}",
    "cpu_count": os.cpu_count() or 1,
    "binary_bytes": binary_bytes,
    "binary_mib": round(binary_bytes / (1024.0 * 1024.0), 2),
    "build_elapsed_s": round(build_secs, 2),
    "suite_wall_s": round(run_secs, 2),
    "metrics": metrics,
  }

  print(
    f"[kinesis-bench:{args.profile}] PASS in {run_secs:.2f}s | "
    f"bin={envelope['binary_mib']} MiB | "
    f"BurnFlexMono={metrics['burn_flex_batch3_mono']['mean_us']:.2f}us | "
    f"BurnFlexStream={metrics['burn_flex_batch3_streaming']['mean_us']:.2f}us | "
    f"CandleMerged={metrics['candle_batch3_merged_lora_mono']['mean_us']:.2f}us | "
    f"CandleStream={metrics['candle_batch3_dynamic_lora_streaming']['mean_us']:.2f}us | "
    f"RoPE3D={metrics['rope_3d_24tok_build_and_audit']['mean_us']:.2f}us | "
    f"TokioDirector={metrics['tokio_director_audit_3shots_and_bp']['mean_us']:.2f}us"
  )

  if not args.verify_only:
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
      json.dumps(envelope, indent=2, ensure_ascii=False) + "\n",
      encoding="utf-8",
    )
    print(f"Wrote ledger to {args.output}")

  return 0


if __name__ == "__main__":
  raise SystemExit(main())
