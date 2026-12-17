#!/usr/bin/env python3
"""Split a multi-signature LiteRT/TFLite model into independent single-signature `.tflite` files.

Google Tensor G6's on-device compiler plugin (`libLiteRtCompilerPlugin_google_tensor.so`, ODC mode)
rejects models with `num_partitions > 1` (`ODC mode does not support multiple subgraphs`) even when
100% of ops in every signature (`prefill_128`, `decode`, ...) are natively NPU-compatible.

This tool extracts each `SignatureDef` into its own standalone `.tflite` file (e.g.
`model_prefill_128.tflite` and `model_decode.tflite`), keeping:
  - the signature's root subgraph at index 0,
  - all transitively referenced decomposition/control-flow subgraphs (e.g. `odml.rms_norm.impl_*`
    referenced by `STABLEHLO_COMPOSITE` ops) with remapped subgraph indices,
  - all referenced buffers & metadata (e.g. `min_runtime_version`, `buffer_location`,
    `keep_stablehlo_constant`),
  - offset-based external/appended weight buffers streamed directly from disk with 64-byte
    alignment (low RAM usage: ~60 MB even for 600 MB+ models).

Usage:
  python3 scripts/split-litert-signatures.py \\
    artifacts/qwen3-0.6b-tensor-g6/model_dynamic_wi8.tflite \\
    --output-dir artifacts/qwen3-0.6b-tensor-g6
"""

from __future__ import annotations

import argparse
import copy
import os
import sys
import time
from pathlib import Path
from typing import Iterable

import flatbuffers
from ai_edge_litert import schema_py_generated as schema

ALIGN_BYTES = 64
COPY_CHUNK_BYTES = 16 * 1024 * 1024
TFLITE_FILE_IDENTIFIER = b"TFL3"


def _align_up(value: int, align: int = ALIGN_BYTES) -> int:
  return (value + align - 1) & ~(align - 1)


def _iter_op_child_subgraphs(op: schema.OperatorT) -> Iterable[int]:
  bo = op.builtinOptions
  if bo is not None:
    for attr in ("thenSubgraphIndex", "elseSubgraphIndex", "condSubgraphIndex",
                 "bodySubgraphIndex", "initSubgraphIndex"):
      val = getattr(bo, attr, None)
      if isinstance(val, int) and val >= 0:
        yield val
  bo2 = op.builtinOptions2
  if bo2 is not None:
    dsi = getattr(bo2, "decompositionSubgraphIndex", None)
    if isinstance(dsi, int) and dsi >= 0:
      yield dsi


def _remap_op_child_subgraphs(op: schema.OperatorT, sg_remap: dict[int, int]) -> None:
  bo = op.builtinOptions
  if bo is not None:
    for attr in ("thenSubgraphIndex", "elseSubgraphIndex", "condSubgraphIndex",
                 "bodySubgraphIndex", "initSubgraphIndex"):
      val = getattr(bo, attr, None)
      if isinstance(val, int) and val >= 0:
        if val not in sg_remap:
          raise RuntimeError(f"Unmapped child subgraph {val} on {type(bo).__name__}.{attr}")
        setattr(bo, attr, sg_remap[val])
  bo2 = op.builtinOptions2
  if bo2 is not None:
    dsi = getattr(bo2, "decompositionSubgraphIndex", None)
    if isinstance(dsi, int) and dsi >= 0:
      if dsi not in sg_remap:
        raise RuntimeError(f"Unmapped decomposition subgraph {dsi} on {type(bo2).__name__}")
      bo2.decompositionSubgraphIndex = sg_remap[dsi]


def _collect_reachable_subgraphs(model_t: schema.ModelT, root_idx: int) -> list[int]:
  order: list[int] = [root_idx]
  seen: set[int] = {root_idx}
  cursor = 0
  while cursor < len(order):
    sg = model_t.subgraphs[order[cursor]]
    cursor += 1
    for op in (sg.operators or []):
      for child in _iter_op_child_subgraphs(op):
        if child not in seen:
          seen.add(child)
          order.append(child)
  # Keep root at index 0, sort remaining subgraphs in ascending original order for determinism.
  return [root_idx] + sorted(order[1:])


def _pack_model(model_t: schema.ModelT, initial_size: int = 16 * 1024 * 1024) -> bytes:
  builder = flatbuffers.Builder(initial_size)
  root_off = model_t.Pack(builder)
  builder.Finish(root_off, file_identifier=TFLITE_FILE_IDENTIFIER)
  return bytes(builder.Output())


def _split_one_signature(
    src_path: Path,
    base_model: schema.ModelT,
    sig_def: schema.SignatureDefT,
    out_path: Path,
) -> dict[str, int | str]:
  t0 = time.monotonic()
  sig_key = sig_def.signatureKey.decode("utf-8") if isinstance(sig_def.signatureKey, (bytes, bytearray)) else str(sig_def.signatureKey)
  root_sg = int(sig_def.subgraphIndex)

  kept_sgs = _collect_reachable_subgraphs(base_model, root_sg)
  sg_remap = {old_i: new_i for new_i, old_i in enumerate(kept_sgs)}

  # Collect referenced buffers (always retain sentinel buffer 0 and all model metadata buffers).
  kept_buf_set: set[int] = {0}
  for md in (base_model.metadata or []):
    kept_buf_set.add(int(md.buffer))
  for mb in (base_model.metadataBuffer or []):
    kept_buf_set.add(int(mb))
  for old_sg_i in kept_sgs:
    sg = base_model.subgraphs[old_sg_i]
    for tensor in (sg.tensors or []):
      kept_buf_set.add(int(tensor.buffer))

  kept_bufs = sorted(b for b in kept_buf_set if 0 <= b < len(base_model.buffers))
  buf_remap = {old_b: new_b for new_b, old_b in enumerate(kept_bufs)}

  # Construct compact ModelT for this signature only.
  out_model = schema.ModelT()
  out_model.version = base_model.version
  out_model.description = base_model.description
  out_model.operatorCodes = copy.deepcopy(base_model.operatorCodes)

  # Subgraphs with remapped tensor.buffer and child subgraph indices.
  out_model.subgraphs = []
  for old_sg_i in kept_sgs:
    sg_copy = copy.deepcopy(base_model.subgraphs[old_sg_i])
    for tensor in (sg_copy.tensors or []):
      tensor.buffer = buf_remap[int(tensor.buffer)]
    for op in (sg_copy.operators or []):
      _remap_op_child_subgraphs(op, sg_remap)
    out_model.subgraphs.append(sg_copy)

  # Single SignatureDef pointing at subgraph 0.
  sig_copy = copy.deepcopy(sig_def)
  sig_copy.subgraphIndex = 0
  out_model.signatureDefs = [sig_copy]

  # Metadata with remapped buffer indices.
  if base_model.metadata is not None:
    out_model.metadata = []
    for md in base_model.metadata:
      md_copy = copy.deepcopy(md)
      md_copy.buffer = buf_remap[int(md_copy.buffer)]
      out_model.metadata.append(md_copy)
  if base_model.metadataBuffer is not None:
    out_model.metadataBuffer = [buf_remap[int(mb)] for mb in base_model.metadataBuffer]

  # Buffers: record source (offset, size) for offset-based buffers appended outside FlatBuffers.
  ext_slices: list[tuple[int, int, int]] = []  # (new_buf_idx, src_offset, size)
  out_model.buffers = []
  for new_b, old_b in enumerate(kept_bufs):
    src_b = base_model.buffers[old_b]
    b_copy = schema.BufferT()
    src_off = int(getattr(src_b, "offset", 0) or 0)
    src_sz = int(getattr(src_b, "size", 0) or 0)
    if src_off > 0 and src_sz > 0:
      # Placeholder non-zero offset so FlatBuffers reserves the uint64 vtable slot during pass 1.
      b_copy.offset = 1
      b_copy.size = src_sz
      ext_slices.append((new_b, src_off, src_sz))
    else:
      b_copy.data = src_b.data
      b_copy.offset = 0
      b_copy.size = 0
    out_model.buffers.append(b_copy)

  # Pass 1: measure exact FlatBuffer byte length with non-zero offsets.
  fb_bytes = _pack_model(out_model)
  fb_len = len(fb_bytes)

  # Pass 2: assign exact 64-byte-aligned offsets for all appended weight buffers.
  data_start = _align_up(fb_len, ALIGN_BYTES)
  cursor = data_start
  write_plan: list[tuple[int, int, int]] = []  # (dst_offset, src_offset, size)
  for new_b, src_off, src_sz in ext_slices:
    out_model.buffers[new_b].offset = cursor
    out_model.buffers[new_b].size = src_sz
    write_plan.append((cursor, src_off, src_sz))
    cursor = _align_up(cursor + src_sz, ALIGN_BYTES)

  fb_final = _pack_model(out_model, initial_size=fb_len + 1024)
  if len(fb_final) != fb_len:
    # Should never happen since placeholder offsets were already non-zero, but handle safely.
    data_start = _align_up(len(fb_final), ALIGN_BYTES)
    cursor = data_start
    write_plan.clear()
    for new_b, src_off, src_sz in ext_slices:
      out_model.buffers[new_b].offset = cursor
      write_plan.append((cursor, src_off, src_sz))
      cursor = _align_up(cursor + src_sz, ALIGN_BYTES)
    fb_final = _pack_model(out_model, initial_size=len(fb_final) + 1024)
    assert _align_up(len(fb_final), ALIGN_BYTES) == data_start

  # Write output atomically via temp file.
  tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
  out_path.parent.mkdir(parents=True, exist_ok=True)
  with src_path.open("rb") as fin, tmp_path.open("wb") as fout:
    fout.write(fb_final)
    for dst_off, src_off, src_sz in write_plan:
      pos = fout.tell()
      if pos < dst_off:
        fout.write(b"\x00" * (dst_off - pos))
      fin.seek(src_off)
      remaining = src_sz
      while remaining > 0:
        chunk = fin.read(min(COPY_CHUNK_BYTES, remaining))
        if not chunk:
          raise EOFError(f"Unexpected EOF reading {src_path} at offset {src_off} (remaining={remaining})")
        fout.write(chunk)
        remaining -= len(chunk)
    # Pad tail to match aligned end if any external buffers exist.
    if write_plan:
      pos = fout.tell()
      if pos < cursor:
        fout.write(b"\x00" * (cursor - pos))
  os.replace(tmp_path, out_path)

  elapsed = time.monotonic() - t0
  total_bytes = out_path.stat().st_size
  return {
      "signature": sig_key,
      "file": str(out_path),
      "size_bytes": total_bytes,
      "flatbuffer_bytes": len(fb_final),
      "num_subgraphs": len(out_model.subgraphs),
      "num_buffers": len(out_model.buffers),
      "num_ext_buffers": len(ext_slices),
      "elapsed_sec": round(elapsed, 2),
  }


def main() -> int:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("input_model", type=Path, help="Input multi-signature .tflite model")
  parser.add_argument("--output-dir", type=Path, default=None, help="Output directory (default: same as input)")
  parser.add_argument("--prefix", type=str, default="model_", help="Output filename prefix (default: model_)")
  parser.add_argument(
      "--signatures",
      type=str,
      default="",
      help="Comma-separated signature keys to export (default: all signatures)",
  )
  args = parser.parse_args()

  src_path = args.input_model.resolve()
  if not src_path.is_file():
    print(f"ERROR: input model not found: {src_path}", file=sys.stderr)
    return 1

  out_dir = (args.output_dir or src_path.parent).resolve()
  wanted_sigs = {s.strip() for s in args.signatures.split(",") if s.strip()}

  print(f"Loading FlatBuffer header from {src_path} ({src_path.stat().st_size / (1024*1024):.1f} MB)...")
  # Find minimum non-zero external buffer offset so we don't allocate RAM for 600 MB of appended weights.
  with src_path.open("rb") as f:
    # Read initial 64 MB cap (or full file if smaller) to parse FlatBuffer tables safely.
    file_size = src_path.stat().st_size
    peek_size = min(file_size, 64 * 1024 * 1024)
    header_buf = f.read(peek_size)
    raw_model = schema.Model.GetRootAs(header_buf, 0)
    min_ext_off = file_size
    for i in range(raw_model.BuffersLength()):
      off = raw_model.Buffers(i).Offset()
      if 0 < off < min_ext_off:
        min_ext_off = off
    if min_ext_off > peek_size:
      f.seek(0)
      header_buf = f.read(min_ext_off)

  print(f"  FlatBuffer region: {min_ext_off / (1024*1024):.2f} MB (appended buffers: {(file_size - min_ext_off) / (1024*1024):.1f} MB)")
  base_model = schema.ModelT.InitFromPackedBuf(header_buf, 0)
  sig_defs = base_model.signatureDefs or []
  if not sig_defs:
    print("ERROR: input model has no signature_defs", file=sys.stderr)
    return 1

  print(f"  Found {len(sig_defs)} signature(s), {len(base_model.subgraphs or [])} total subgraph(s)")
  for sd in sig_defs:
    key = sd.signatureKey.decode("utf-8") if isinstance(sd.signatureKey, (bytes, bytearray)) else str(sd.signatureKey)
    if wanted_sigs and key not in wanted_sigs:
      continue
    out_path = out_dir / f"{args.prefix}{key}.tflite"
    info = _split_one_signature(src_path, base_model, sd, out_path)
    print(
        f"  [OK] {key} -> {out_path.name}: "
        f"{info['size_bytes'] / (1024*1024):.2f} MB ({info['size_bytes']} B), "
        f"subgraphs={info['num_subgraphs']}, buffers={info['num_buffers']} "
        f"(ext={info['num_ext_buffers']}), fb={info['flatbuffer_bytes']} B, "
        f"{info['elapsed_sec']}s"
    )
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
