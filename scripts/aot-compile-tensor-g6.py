#!/usr/bin/env python3
"""Offline AOT-compile split LiteRT `.tflite` subgraphs for Google Tensor G6 EdgeTPU NPU.

Requires `ai-edge-litert==2.4.1` and `ai-edge-litert-sdk-google-tensor==2.4.1`
(installed via `GOOGLE_TENSOR_SDK_BETA=/path/to/litert_plugin_compiler.tar.gz`).

Key verified findings on Qwen3-0.6B (dynamic_wi8_afp32) + Tensor_G6:
  - Compile each signature independently. `model_decode.tflite` (~11.9 GiB peak) and
    `model_prefill_32.tflite` (fits 8 GB RAM + 8 GB swap) both compile cleanly to a single
    `DISPATCH_OP` subgraph; `model_prefill_128.tflite` needs >16 GiB RAM+swap.
  - Use `--google_tensor_sharding_intensity=minimal` and do NOT enable
    `--google_tensor_enable_large_model_support=true` (which triggers an INTERNAL crash in
    `compiler_worker` on Qwen3-0.6B).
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
      "--err=--",
  ]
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
  parser.add_argument("--sharding-intensity", default="minimal", help="minimal|moderate|extensive|maximum")
  parser.add_argument("--truncation-type", default="auto", help="auto|no_truncation|bfloat16|half")
  parser.add_argument("--enable-large-model-support", action="store_true")
  args = parser.parse_args()
  return compile_one(
      args.input.resolve(),
      args.output.resolve(),
      args.soc_model,
      args.sharding_intensity,
      args.truncation_type,
      args.enable_large_model_support,
  )


if __name__ == "__main__":
  raise SystemExit(main())
