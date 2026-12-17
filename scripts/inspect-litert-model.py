#!/usr/bin/env python3
"""Inspect exported LiteRT `.tflite` and `.litertlm` artifacts and record signatures.

Prints every subgraph signature (`prefill_*`, `decode`, `embedder`, `aux`, etc.)
with exact input/output tensor names, dtypes, shapes, quantization summary,
file sizes, and tokenizer paths, and optionally saves a JSON manifest.
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
from pathlib import Path
from typing import Any

from ai_edge_litert import interpreter as litert_interpreter


def _dtype_name(np_dtype: Any) -> str:
  return str(np_dtype).replace("<class 'numpy.", "").replace("'>", "")


def _format_quant(detail: dict[str, Any]) -> str:
  qparams = detail.get("quantization_parameters") or {}
  scales = qparams.get("scales")
  zps = qparams.get("zero_points")
  if scales is not None and len(scales) > 0:
    if len(scales) == 1:
      return f"scale={float(scales[0]):.6g},zp={int(zps[0])}"
    return f"per_ch({len(scales)},dim={qparams.get('quantized_dimension', 0)})"
  q = detail.get("quantization")
  if q and q != (0.0, 0):
    return f"scale={q[0]:.6g},zp={q[1]}"
  return "none"


def inspect_tflite(path: Path) -> dict[str, Any]:
  interp = litert_interpreter.Interpreter(model_path=str(path))
  tensor_by_idx = {d["index"]: d for d in interp.get_tensor_details()}
  sig_list = interp.get_signature_list()
  signatures: dict[str, Any] = {}

  for sig_name, sig_meta in sig_list.items():
    runner = interp.get_signature_runner(sig_name)
    in_details = runner.get_input_details()
    out_details = runner.get_output_details()

    def _pack(details: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
      rows = []
      for name, d in details.items():
        rows.append({
            "name": name,
            "tensor_name": d.get("name", ""),
            "index": int(d["index"]),
            "dtype": _dtype_name(d["dtype"]),
            "shape": [int(x) for x in d["shape"]],
            "quant": _format_quant(d),
        })
      return rows

    signatures[sig_name] = {
        "inputs": _pack(in_details),
        "outputs": _pack(out_details),
    }

  # Also report model-level weight dtype histogram for quantization verification.
  dtype_counts: dict[str, int] = {}
  for d in tensor_by_idx.values():
    dt = _dtype_name(d["dtype"])
    dtype_counts[dt] = dtype_counts.get(dt, 0) + 1

  # Read FlatBuffer-level subgraph & signature counts without loading appended weight buffers.
  num_subgraphs = 0
  num_signature_defs = len(sig_list)
  try:
    from ai_edge_litert import schema_py_generated as schema
    with path.open("rb") as f:
      peek = f.read(min(path.stat().st_size, 32 * 1024 * 1024))
    fb_model = schema.Model.GetRootAs(peek, 0)
    num_subgraphs = int(fb_model.SubgraphsLength())
    num_signature_defs = int(fb_model.SignatureDefsLength())
  except Exception:
    pass

  return {
      "file": path.name,
      "path": str(path),
      "size_bytes": path.stat().st_size,
      "size_mb": round(path.stat().st_size / (1024 * 1024), 2),
      "num_subgraphs": num_subgraphs,
      "num_signature_defs": num_signature_defs,
      "tensor_dtype_counts": dtype_counts,
      "signatures": signatures,
  }


def inspect_litertlm_header(path: Path) -> dict[str, Any]:
  """Read basic header info from a `.litertlm` container without external deps."""
  size = path.stat().st_size
  with path.open("rb") as f:
    magic = f.read(8)
    major, minor, patch = struct.unpack("<III", f.read(12)) if len(magic) == 8 else (0, 0, 0)
  return {
      "file": path.name,
      "path": str(path),
      "size_bytes": size,
      "size_mb": round(size / (1024 * 1024), 2),
      "magic": magic.decode("ascii", errors="replace"),
      "version": f"{major}.{minor}.{patch}",
  }


def _summarize_tensors(rows: list[dict[str, Any]], verbose: bool) -> list[str]:
  if verbose or len(rows) <= 12:
    return [
        f"      - {r['name']}: dtype={r['dtype']} shape={r['shape']}"
        + (f" quant={r['quant']}" if r["quant"] != "none" else "")
        for r in rows
    ]

  # Collapse repetitive kv_cache_k_0..N / kv_slice_k_0..N while keeping exact range & sample.
  lines: list[str] = []
  kv_groups: dict[str, list[dict[str, Any]]] = {}
  for r in rows:
    name = r["name"]
    prefix = None
    for p in ("kv_cache_k_", "kv_cache_v_", "kv_slice_k_", "kv_slice_v_"):
      if name.startswith(p) and name[len(p):].isdigit():
        prefix = p
        break
    if prefix:
      kv_groups.setdefault(prefix, []).append(r)
    else:
      lines.append(
          f"      - {r['name']}: dtype={r['dtype']} shape={r['shape']}"
          + (f" quant={r['quant']}" if r["quant"] != "none" else "")
      )
  for prefix, group in kv_groups.items():
    group.sort(key=lambda x: int(x["name"][len(prefix):]))
    first, last = group[0], group[-1]
    lines.append(
        f"      - {first['name']} .. {last['name']} ({len(group)} tensors): "
        f"dtype={first['dtype']} shape={first['shape']}"
        + (f" quant={first['quant']}" if first["quant"] != "none" else "")
    )
  return lines


def main() -> int:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("artifact_dir", type=Path, help="Export output directory")
  parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON report path")
  parser.add_argument("--verbose", action="store_true", help="Print every KV layer tensor individually")
  args = parser.parse_args()

  artifact_dir = args.artifact_dir.resolve()
  if not artifact_dir.exists():
    print(f"ERROR: directory does not exist: {artifact_dir}", file=sys.stderr)
    return 1

  report: dict[str, Any] = {
      "artifact_dir": str(artifact_dir),
      "tflite_models": [],
      "litertlm_bundles": [],
      "tokenizer_files": [],
      "config_files": [],
  }

  for p in sorted(artifact_dir.rglob("*")):
    if not p.is_file():
      continue
    rel = str(p.relative_to(artifact_dir))
    if p.suffix == ".tflite":
      info = inspect_tflite(p)
      info["relative_path"] = rel
      report["tflite_models"].append(info)
    elif p.suffix == ".litertlm":
      info = inspect_litertlm_header(p)
      info["relative_path"] = rel
      report["litertlm_bundles"].append(info)
    elif "tokenizer" in p.name or p.name in ("vocab.json", "merges.txt"):
      report["tokenizer_files"].append({
          "relative_path": rel,
          "size_bytes": p.stat().st_size,
      })
    elif p.name in ("config.json", "generation_config.json"):
      report["config_files"].append({
          "relative_path": rel,
          "size_bytes": p.stat().st_size,
      })

  print(f"=== LiteRT Artifact Inspection: {artifact_dir} ===")
  for m in report["tflite_models"]:
    print(
        f"\n[TFLite] {m['relative_path']} ({m['size_mb']} MB, "
        f"subgraphs={m.get('num_subgraphs', '?')}, signature_defs={m.get('num_signature_defs', '?')})"
    )
    print(f"  Tensor dtype histogram: {m['tensor_dtype_counts']}")
    for sig_name, sig in m["signatures"].items():
      print(f"  Signature: {sig_name}")
      print(f"    Inputs ({len(sig['inputs'])}):")
      for line in _summarize_tensors(sig["inputs"], args.verbose):
        print(line)
      print(f"    Outputs ({len(sig['outputs'])}):")
      for line in _summarize_tensors(sig["outputs"], args.verbose):
        print(line)

  for b in report["litertlm_bundles"]:
    print(
        f"\n[LiteRT-LM] {b['relative_path']} ({b['size_mb']} MB, "
        f"magic={b['magic']!r}, version={b['version']})"
    )

  print("\n[Tokenizer & Config Files]")
  for tf in report["tokenizer_files"] + report["config_files"]:
    print(f"  - {tf['relative_path']} ({tf['size_bytes']} bytes)")

  json_out = args.json_out or (artifact_dir / "model_signatures.json")
  json_out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
  print(f"\nSaved full signature manifest to: {json_out}")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
