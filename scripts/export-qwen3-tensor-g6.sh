#!/usr/bin/env bash
set -euo pipefail

# Export Qwen3 (0.6B / 1.7B) to LiteRT split-cache + externalized-embedder format
# targeted at Google Tensor G6 NPU for VoidInput System-1 Direct Logprob Decision.
#
# Usage:
#   ./scripts/export-qwen3-tensor-g6.sh
#   ./scripts/export-qwen3-tensor-g6.sh --model Qwen/Qwen3-1.7B --output-dir ./artifacts/qwen3-1.7b-tensor-g6
#   GOOGLE_TENSOR_SDK_BETA=/path/to/litert_plugin_compiler.tar.gz ./scripts/export-qwen3-tensor-g6.sh --aot
#
# Notes on Google Tensor G6 AOT compilation:
#   1. Quantization defaults to `weight_only_wi8_afp32` (int8 weights, fp32 activations)
#      rather than int4, avoiding Tensor G6 int4 AOT garbling on small Qwen3 models.
#   2. `--prefill_logits=True` + `scripts/qwen3_system1_extension.py` causes `prefill_*`
#      subgraphs to emit full `[1, prefill_length, vocab_size]` fp32 logits alongside
#      `kv_slice_k_*` / `kv_slice_v_*`, enabling single-pass System-1 Stage-1 AuditSpans
#      and chunked candidate scoring directly on NPU.
#   3. Google Tensor AOT compilation (`--aot_backend=GOOGLE --aot_soc_model=Tensor_G6`)
#      requires the closed-beta `ai-edge-litert-sdk-google-tensor` package built with
#      `GOOGLE_TENSOR_SDK_BETA=/path/to/litert_plugin_compiler.tar.gz` (or
#      `GOOGLE_TENSOR_COMPILER_LIB`). When unavailable on this host, this script still
#      exports the exact Tensor-G6-ready quantized `.tflite` artifacts + tokenizer and
#      records all subgraph signatures so AOT compilation can be run immediately once
#      the SDK tarball is provided.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

MODEL="${MODEL:-Qwen/Qwen3-0.6B}"
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/artifacts/qwen3-0.6b-tensor-g6}"
PREFILL_LENGTHS="${PREFILL_LENGTHS:-128}"
CACHE_LENGTH="${CACHE_LENGTH:-1280}"
QUANTIZATION_RECIPE="${QUANTIZATION_RECIPE:-weight_only_wi8_afp32}"
AOT_SOC_MODEL="${AOT_SOC_MODEL:-Tensor_G6}"
AOT_CONFIG_JSON="${AOT_CONFIG_JSON:-{\"google_tensor_enable_large_model_support\": true}}"
PREFILL_FULL_LOGITS="${PREFILL_FULL_LOGITS:-1}"
BUNDLE_LITERT_LM="${BUNDLE_LITERT_LM:-0}"
LOW_RAM="${LOW_RAM:-0}"
KEEP_FP32="${KEEP_FP32:-0}"
SPLIT_SIGNATURES="${SPLIT_SIGNATURES:-1}"
AOT_MODE="${AOT_MODE:-auto}" # auto | on | off
VENV_DIR="${VENV_DIR:-/home/antigravity/.venv-litert}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) MODEL="$2"; shift 2 ;;
    --output-dir) OUTPUT_DIR="$2"; shift 2 ;;
    --prefill-lengths) PREFILL_LENGTHS="$2"; shift 2 ;;
    --cache-length) CACHE_LENGTH="$2"; shift 2 ;;
    --quantization-recipe) QUANTIZATION_RECIPE="$2"; shift 2 ;;
    --soc-model) AOT_SOC_MODEL="$2"; shift 2 ;;
    --no-prefill-logits) PREFILL_FULL_LOGITS=0; shift ;;
    --bundle-litert-lm) BUNDLE_LITERT_LM=1; shift ;;
    --low-ram) LOW_RAM=1; shift ;;
    --keep-fp32) KEEP_FP32=1; shift ;;
    --split-signatures) SPLIT_SIGNATURES=1; shift ;;
    --no-split-signatures) SPLIT_SIGNATURES=0; shift ;;
    --aot) AOT_MODE="on"; shift ;;
    --no-aot) AOT_MODE="off"; shift ;;
    --venv) VENV_DIR="$2"; shift 2 ;;
    -h|--help)
      sed -n '3,26p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 2
      ;;
  esac
done

if [[ -x "${VENV_DIR}/bin/python" ]]; then
  PYTHON_BIN="${VENV_DIR}/bin/python"
  LITERT_TORCH_BIN="${VENV_DIR}/bin/litert-torch"
else
  PYTHON_BIN="$(command -v python3)"
  LITERT_TORCH_BIN="$(command -v litert-torch)"
fi

if [[ ! -x "${LITERT_TORCH_BIN}" ]]; then
  echo "ERROR: litert-torch CLI not found. Install litert-torch + ai-edge-litert first." >&2
  exit 1
fi

HAS_GOOGLE_TENSOR_SDK=0
if "${PYTHON_BIN}" -c "import ai_edge_litert_sdk_google_tensor" >/dev/null 2>&1; then
  HAS_GOOGLE_TENSOR_SDK=1
elif [[ -n "${GOOGLE_TENSOR_COMPILER_LIB:-}" && -d "${GOOGLE_TENSOR_COMPILER_LIB}" ]]; then
  HAS_GOOGLE_TENSOR_SDK=1
fi

USE_AOT=0
if [[ "${AOT_MODE}" == "on" ]]; then
  USE_AOT=1
elif [[ "${AOT_MODE}" == "auto" && "${HAS_GOOGLE_TENSOR_SDK}" == "1" ]]; then
  USE_AOT=1
fi

mkdir -p "${OUTPUT_DIR}"

echo "================================================================"
echo "VoidInput Qwen3 -> Google ${AOT_SOC_MODEL} LiteRT Export"
echo "  Model:               ${MODEL}"
echo "  Output Dir:          ${OUTPUT_DIR}"
echo "  Prefill Lengths:     ${PREFILL_LENGTHS}"
echo "  Cache Length:        ${CACHE_LENGTH}"
echo "  Quantization Recipe: ${QUANTIZATION_RECIPE}"
echo "  Prefill Full Logits: ${PREFILL_FULL_LOGITS}"
echo "  Low-RAM V2 Stream:   ${LOW_RAM}"
echo "  Bundle .litertlm:    ${BUNDLE_LITERT_LM}"
echo "  AOT Compile:         ${USE_AOT} (SDK detected=${HAS_GOOGLE_TENSOR_SDK})"
echo "================================================================"

if [[ "${USE_AOT}" == "0" && "${AOT_MODE}" == "auto" ]]; then
  echo "[INFO] Google Tensor AOT compiler SDK (ai_edge_litert_sdk_google_tensor) is not installed."
  echo "[INFO] Exporting Tensor-G6-structured quantized .tflite (split_cache + externalize_embedder)."
  echo "[INFO] Once you have Google Tensor SDK Beta tarball, install it via:"
  echo "       GOOGLE_TENSOR_SDK_BETA=/path/to/litert_plugin_compiler.tar.gz pip install ai-edge-litert-sdk-google-tensor"
  echo "       and re-run with --aot (or run ai-edge-litert AOT compiler directly on model_quantized.tflite)."
fi

CMD=(
  "${LITERT_TORCH_BIN}" export_hf
  "${MODEL}"
  "--output_dir=${OUTPUT_DIR}"
  "--split_cache=True"
  "--externalize_embedder=True"
  "--prefill_lengths=${PREFILL_LENGTHS}"
  "--cache_length=${CACHE_LENGTH}"
  "--quantization_recipe=${QUANTIZATION_RECIPE}"
  "--keep_temporary_files=True"
)

if [[ "${LOW_RAM}" == "1" ]]; then
  CMD+=(
    "--use_v2=True"
    "--delete_in_memory_params=True"
  )
fi

if [[ "${PREFILL_FULL_LOGITS}" == "1" ]]; then
  CMD+=(
    "--extension_modules=${SCRIPT_DIR}/qwen3_system1_extension.py"
    "--prefill_logits=True"
  )
fi

if [[ "${BUNDLE_LITERT_LM}" == "1" ]]; then
  CMD+=("--bundle_litert_lm=True")
else
  CMD+=("--bundle_litert_lm=False")
fi

if [[ "${USE_AOT}" == "1" ]]; then
  CMD+=(
    "--aot_backend=GOOGLE"
    "--aot_soc_model=${AOT_SOC_MODEL}"
    "--aot_compilation_config_dict=${AOT_CONFIG_JSON}"
  )
fi

echo "+ ${CMD[*]}"
"${CMD[@]}"

# Remove large unquantized FP32 intermediates unless --keep-fp32 is requested.
if [[ "${KEEP_FP32}" == "0" ]]; then
  if [[ -f "${OUTPUT_DIR}/model_quantized.tflite" || -f "${OUTPUT_DIR}/model_quantized_aot_compiled.tflite" ]]; then
    rm -f "${OUTPUT_DIR}/model.tflite"
  fi
  if [[ -f "${OUTPUT_DIR}/embedder_quantized.tflite" ]]; then
    rm -f "${OUTPUT_DIR}/embedder.tflite"
  fi
fi

# Ensure self-contained tokenizer + config files are present in OUTPUT_DIR for the Android C++ engine.
"${PYTHON_BIN}" - "${MODEL}" "${OUTPUT_DIR}" <<'PY'
import os, shutil, sys
from pathlib import Path
from huggingface_hub import hf_hub_download

model_id, out_dir = sys.argv[1], Path(sys.argv[2])
wanted = ["tokenizer.json", "tokenizer_config.json", "config.json", "vocab.json", "merges.txt"]
for fname in wanted:
  dst = out_dir / fname
  if dst.exists():
    continue
  local_candidate = Path(model_id) / fname
  if local_candidate.exists():
    shutil.copy2(local_candidate, dst)
    print(f"[INFO] Copied {local_candidate} -> {dst}")
    continue
  try:
    cached = hf_hub_download(repo_id=model_id, filename=fname)
    shutil.copy2(cached, dst)
    print(f"[INFO] Downloaded/copied {fname} -> {dst}")
  except Exception as e:
    print(f"[WARN] Could not fetch {fname}: {e}")
PY

if [[ "${SPLIT_SIGNATURES}" == "1" && "${USE_AOT}" == "0" ]]; then
  SPLIT_SRC="${OUTPUT_DIR}/model_quantized.tflite"
  if [[ ! -f "${SPLIT_SRC}" && -f "${OUTPUT_DIR}/model.tflite" ]]; then
    SPLIT_SRC="${OUTPUT_DIR}/model.tflite"
  fi
  if [[ -f "${SPLIT_SRC}" ]]; then
    echo ""
    echo "[INFO] Splitting ${SPLIT_SRC} into single-signature .tflite files for Tensor G6 ODC..."
    "${PYTHON_BIN}" "${SCRIPT_DIR}/split-litert-signatures.py" "${SPLIT_SRC}" --output-dir "${OUTPUT_DIR}"
  fi
fi

echo ""
"${PYTHON_BIN}" "${SCRIPT_DIR}/inspect-litert-model.py" "${OUTPUT_DIR}"
