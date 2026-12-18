#!/usr/bin/env python3
"""Offline AOT-compile split LiteRT `.tflite` subgraphs for Google Tensor G6 EdgeTPU NPU.

Requires `ai-edge-litert==2.4.1` and `ai-edge-litert-sdk-google-tensor==2.4.1`
(installed via `GOOGLE_TENSOR_SDK_BETA=/path/to/litert_plugin_compiler.tar.gz`).

Key verified findings on Qwen3-0.6B + Tensor_G6:
  - Compile each signature independently. Peak RAM+swap on 8 GB RAM + 8 GB swap host:
      * INT8 (`cache=512`, `dynamic_wi8_afp32`, recommended): `decode` extensive ~12.96 GiB (620.6 MB / 591.9 MiB, 287s);
        `prefill_16` moderate ~14.31 GiB (624.9 MB / 595.9 MiB, 399s; extensive OOMs at 15.76 GiB);
        `prefill_32` moderate ~15.04 GiB (624.5 MB / 595.6 MiB, 499s).
      * INT8 (`cache=1280`): `decode` minimal ~11.9 GiB / moderate ~12.52 GiB / extensive ~13.10 GiB;
        `prefill_32` moderate ~15.44 GiB; `prefill_128` needs >16 GiB.
      * INT4 OCTAV + INT8 `lm_head` (`cache=512`, `--enable-4bit-compilation`) — DEPRECATED:
        compiles in ~10.5–12.4 GiB and passes CPU parity, but suffers severe logits collapse on real
        Tensor G6 NPU hardware (`出在` 73.0% vs 100.0%, rare-homophone gibberish in beam search).
  - Use `--truncation-type=bfloat16`, `--performance-mode=burst`, and `--sharding-intensity=extensive`
    for `decode` (`moderate` for `prefill_16`/`prefill_32` on a 16 GiB RAM+swap host).
  - Do NOT enable `--google_tensor_enable_large_model_support=true` (triggers an INTERNAL
    crash in `compiler_worker` on Qwen3-0.6B).
"""

from __future__ import annotations

import argparse
import os
import pathlib
import subprocess
import sys
import time


def compile_one(
    in_path: pathlib.Path,
    out_path: pathlib.Path,
    soc_model: str,
    sharding_intensity: str,
    truncation_type: str,
    performance_mode: str,
    enable_4bit_compilation: bool,
    enable_large_model_support: bool,
) -> int:
  import ai_edge_litert_sdk_google_tensor as sdk
  from ai_edge_litert.aot.core import common
  from ai_edge_litert.aot.vendors.google_tensor import google_tensor_backend as gtb

  binary = str(common.get_resource(pathlib.Path("tools/apply_plugin_main")))
  plugin_dir = os.path.dirname(str(common.get_resource(gtb.COMPILER_PLUGIN_LIB_PATH)))
  sdk_dir = str(sdk.path_to_sdk_libs())
  base_ld = common.construct_ld_library_path()
  env = os.environ.copy()
  env["LD_LIBRARY_PATH"] = f"{sdk_dir}:{base_ld}" if base_ld else sdk_dir

  if out_path.exists():
    out_path.unlink()

  cmd = [
      binary,
      "--cmd=apply",
      f"--model={in_path}",
      f"--o={out_path}",
      "--soc_manufacturer=Google",
      f"--soc_model={soc_model}",
      f"--libs={plugin_dir}",
      f"--google_tensor_sharding_intensity={sharding_intensity}",
      f"--google_tensor_truncation_type={truncation_type}",
      f"--google_tensor_performance_mode={performance_mode}",
      "--err=--",
  ]
  if enable_4bit_compilation:
    cmd.append("--google_tensor_enable_4bit_compilation=true")
  if enable_large_model_support:
    cmd.append("--google_tensor_enable_large_model_support=true")

  print(f"=== AOT compiling {in_path.name} -> {out_path.name} ({soc_model}) ===", flush=True)
  t0 = time.time()
  proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
  assert proc.stdout is not None
  for line in proc.stdout:
    if line.startswith("memory_map:"):
      print("memory_map: <omitted>", flush=True)
    else:
      print(line, end="", flush=True)
  rc = proc.wait()
  dt = time.time() - t0
  if rc == 0 and out_path.is_file():
    sz = out_path.stat().st_size
    print(f"[OK] {out_path.name}: {sz} bytes ({sz/(1024*1024):.2f} MB) in {dt:.1f}s", flush=True)
  else:
    print(f"[FAIL] {in_path.name}: rc={rc} in {dt:.1f}s", file=sys.stderr, flush=True)
  return rc


def main() -> int:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("input", type=pathlib.Path, help="Input .tflite file")
  parser.add_argument("-o", "--output", type=pathlib.Path, required=True, help="Output AOT .tflite file")
  parser.add_argument("--soc-model", default="Tensor_G6", help="Target SoC (default: Tensor_G6)")
  parser.add_argument("--sharding-intensity", default="extensive", help="minimal|moderate|extensive|maximum")
  parser.add_argument("--truncation-type", default="bfloat16", help="auto|no_truncation|bfloat16|half")
  parser.add_argument(
      "--performance-mode",
      default="burst",
      help="extreme_power_saver|power_saver|balanced|high_performance|sustained_performance|burst",
  )
  parser.add_argument("--enable-4bit-compilation", action="store_true")
  parser.add_argument("--enable-large-model-support", action="store_true")
  args = parser.parse_args()
  return compile_one(
      args.input.resolve(),
      args.output.resolve(),
      args.soc_model,
      args.sharding_intensity,
      args.truncation_type,
      args.performance_mode,
      args.enable_4bit_compilation,
      args.enable_large_model_support,
  )


if __name__ == "__main__":
  raise SystemExit(main())
