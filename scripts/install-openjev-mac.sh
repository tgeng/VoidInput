#!/usr/bin/env bash
# VoidInput Local OpenJev macOS Installer & Updater
#
# Idempotent setup / repair / upgrade script for running OpenJev (`openjev-server.py`)
# as a per-user macOS LaunchAgent (`com.voidinput.openjev`).
#
# Supports:
#   - Fresh macOS Apple Silicon (mlx-lm, zero-compile) or Intel (llama-cpp-python) setup
#   - Upgrading existing installations & repairing broken Python virtualenvs or plists
#   - Recovering unloaded/disabled LaunchAgents (bootstrap) vs live restarts (kickstart -k)
#   - Cleaning up stray unmanaged processes holding the configured port
#
# Usage:
#   bash scripts/install-openjev-mac.sh [options]
#   curl -fsSL https://raw.githubusercontent.com/tgeng/VoidInput/main/scripts/install-openjev-mac.sh | bash

set -euo pipefail

DEFAULT_INSTALL_DIR="${HOME}/voidinput-openjev"
DEFAULT_LABEL="com.voidinput.openjev"
DEFAULT_PRESET="qwen3-1.7b"
DEFAULT_BACKEND="auto"
DEFAULT_MODE="logprob"
DEFAULT_HOST="127.0.0.1"
DEFAULT_PORT="8765"
DEFAULT_N_CTX="1024"
DEFAULT_REF="main"
DEFAULT_RAW_BASE="https://raw.githubusercontent.com/tgeng/VoidInput"
WAIT_TIMEOUT=45

INSTALL_DIR="${DEFAULT_INSTALL_DIR}"
LABEL="${DEFAULT_LABEL}"
PRESET="${DEFAULT_PRESET}"
BACKEND="${DEFAULT_BACKEND}"
MODE="${DEFAULT_MODE}"
HOST="${DEFAULT_HOST}"
PORT="${DEFAULT_PORT}"
N_CTX="${DEFAULT_N_CTX}"
THREADS=""
N_GPU_LAYERS=""
MLX_MODEL=""
MODEL_PATH=""
REPO=""
FILE=""
QUIET=0
NO_TRIAGE=0
SOURCE=""
REF="${DEFAULT_REF}"
UPGRADE_DEPS=0
RECONFIGURE=0
NO_SERVICE=0
DRY_RUN=0

# Track whether the user explicitly passed configuration overrides so existing
# customized LaunchAgent plists are preserved by default on upgrades.
CONFIG_OVERRIDDEN=0
REF_OVERRIDDEN=0

log() {
  printf '[OpenJev-Mac] %s\n' "$*"
}

warn() {
  printf '[OpenJev-Mac] WARNING: %s\n' "$*" >&2
}

die() {
  printf '[OpenJev-Mac] ERROR: %s\n' "$*" >&2
  exit 1
}

usage() {
  cat <<'EOF'
Usage: install-openjev-mac.sh [options]

Installs or updates VoidInput's local OpenJev server and registers/restarts its
macOS LaunchAgent service cleanly.

Options:
  --dir <path>            Install directory (default: ~/voidinput-openjev)
  --label <label>         LaunchAgent label (default: com.voidinput.openjev)
  --preset <name>         Model preset (default: qwen3-1.7b; choices:
                          qwen3-1.7b, qwen3-0.6b, qwen2.5-1.5b, qwen2.5-0.5b)
  --backend <name>        auto | mlx | llama-cpp (default: auto; prefers mlx on arm64)
  --mode <name>           logprob | direct_letter (default: logprob)
  --host <host>           Bind host (default: 127.0.0.1)
  --port <port>           Bind port (default: 8765)
  --n-ctx <int>           Context length (default: 1024)
  --threads <int>         Optional CPU thread count passed to openjev-server.py
  --n-gpu-layers <int>    Optional llama-cpp GPU layers flag
  --mlx-model <spec>      Optional Hugging Face repo or local dir for MLX backend
  --model-path <path>     Optional local GGUF file or MLX model directory
  --repo <repo>           Optional custom Hugging Face repo
  --file <filename>       Optional custom GGUF filename
  --quiet                 Pass --quiet to openjev-server.py
  --no-triage             Pass --no-triage to openjev-server.py
  --source <path_or_url>  Explicit openjev-server.py source (local file or https:// URL)
  --ref <git_ref>         GitHub branch/tag when fetching openjev-server.py (default: main)
  --upgrade-deps          Upgrade Python dependencies inside .venv
  --reconfigure           Rewrite LaunchAgent .plist with current flags even if it exists
  --no-service            Install files and .venv only; skip launchctl registration/start
  --wait-timeout <sec>    Seconds to poll /health after launch (default: 45)
  --dry-run               Print planned actions without modifying system or files
  -h, --help              Show this help text
EOF
}

require_arg() {
  if [[ $# -lt 2 || -z "${2:-}" ]]; then
    die "Missing value for argument: $1"
  fi
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dir)
      require_arg "$1" "${2:-}"
      INSTALL_DIR="$2"
      shift 2
      ;;
    --label)
      require_arg "$1" "${2:-}"
      LABEL="$2"
      shift 2
      ;;
    --preset)
      require_arg "$1" "${2:-}"
      PRESET="$2"
      CONFIG_OVERRIDDEN=1
      shift 2
      ;;
    --backend)
      require_arg "$1" "${2:-}"
      BACKEND="$2"
      CONFIG_OVERRIDDEN=1
      shift 2
      ;;
    --mode)
      require_arg "$1" "${2:-}"
      MODE="$2"
      CONFIG_OVERRIDDEN=1
      shift 2
      ;;
    --host)
      require_arg "$1" "${2:-}"
      HOST="$2"
      CONFIG_OVERRIDDEN=1
      shift 2
      ;;
    --port)
      require_arg "$1" "${2:-}"
      PORT="$2"
      CONFIG_OVERRIDDEN=1
      shift 2
      ;;
    --n-ctx)
      require_arg "$1" "${2:-}"
      N_CTX="$2"
      CONFIG_OVERRIDDEN=1
      shift 2
      ;;
    --threads)
      require_arg "$1" "${2:-}"
      THREADS="$2"
      CONFIG_OVERRIDDEN=1
      shift 2
      ;;
    --n-gpu-layers)
      require_arg "$1" "${2:-}"
      N_GPU_LAYERS="$2"
      CONFIG_OVERRIDDEN=1
      shift 2
      ;;
    --mlx-model)
      require_arg "$1" "${2:-}"
      MLX_MODEL="$2"
      CONFIG_OVERRIDDEN=1
      shift 2
      ;;
    --model-path)
      require_arg "$1" "${2:-}"
      MODEL_PATH="$2"
      CONFIG_OVERRIDDEN=1
      shift 2
      ;;
    --repo)
      require_arg "$1" "${2:-}"
      REPO="$2"
      CONFIG_OVERRIDDEN=1
      shift 2
      ;;
    --file)
      require_arg "$1" "${2:-}"
      FILE="$2"
      CONFIG_OVERRIDDEN=1
      shift 2
      ;;
    --quiet)
      QUIET=1
      CONFIG_OVERRIDDEN=1
      shift
      ;;
    --no-triage)
      NO_TRIAGE=1
      CONFIG_OVERRIDDEN=1
      shift
      ;;
    --source)
      require_arg "$1" "${2:-}"
      SOURCE="$2"
      shift 2
      ;;
    --ref)
      require_arg "$1" "${2:-}"
      REF="$2"
      REF_OVERRIDDEN=1
      shift 2
      ;;
    --upgrade-deps)
      UPGRADE_DEPS=1
      shift
      ;;
    --reconfigure)
      RECONFIGURE=1
      shift
      ;;
    --no-service)
      NO_SERVICE=1
      shift
      ;;
    --wait-timeout)
      require_arg "$1" "${2:-}"
      WAIT_TIMEOUT="$2"
      shift 2
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      die "Unknown option: $1 (run with --help for usage)"
      ;;
  esac
done

case "$BACKEND" in
  auto|mlx|llama-cpp) ;;
  *) die "Invalid --backend '$BACKEND' (expected auto, mlx, or llama-cpp)" ;;
esac

case "$MODE" in
  logprob|direct_letter) ;;
  *) die "Invalid --mode '$MODE' (expected logprob or direct_letter)" ;;
esac

case "$PRESET" in
  qwen3-1.7b|qwen3-0.6b|qwen2.5-1.5b|qwen2.5-0.5b) ;;
  *) die "Invalid --preset '$PRESET'" ;;
esac

if ! [[ "$PORT" =~ ^[0-9]+$ ]] || (( PORT < 1 || PORT > 65535 )); then
  die "Invalid --port '$PORT'"
fi

if ! [[ "$N_CTX" =~ ^[0-9]+$ ]] || (( N_CTX < 64 )); then
  die "Invalid --n-ctx '$N_CTX'"
fi

if ! [[ "$WAIT_TIMEOUT" =~ ^[0-9]+$ ]]; then
  die "Invalid --wait-timeout '$WAIT_TIMEOUT'"
fi

if [[ "$(uname -s)" != "Darwin" ]]; then
  die "This installer only supports macOS (detected $(uname -s))."
fi

ARCH="$(uname -m)"
UID_NUM="$(id -u)"

# Expand leading ~/ on user-supplied paths safely.
case "$INSTALL_DIR" in
  "~/"*) INSTALL_DIR="${HOME}/${INSTALL_DIR#\~/}" ;;
  "~") INSTALL_DIR="${HOME}" ;;
esac
case "$SOURCE" in
  "~/"*) SOURCE="${HOME}/${SOURCE#\~/}" ;;
esac

VENV_DIR="${INSTALL_DIR}/.venv"
VENV_PYTHON="${VENV_DIR}/bin/python"
SERVER_DEST="${INSTALL_DIR}/openjev-server.py"
OUT_LOG="${INSTALL_DIR}/openjev.log"
ERR_LOG="${INSTALL_DIR}/openjev.err.log"
LAUNCH_AGENTS_DIR="${HOME}/Library/LaunchAgents"
PLIST_PATH="${LAUNCH_AGENTS_DIR}/${LABEL}.plist"

SCRIPT_PATH="${BASH_SOURCE[0]:-}"
SCRIPT_DIR=""
if [[ -n "$SCRIPT_PATH" && -f "$SCRIPT_PATH" ]]; then
  SCRIPT_DIR="$(cd "$(dirname "$SCRIPT_PATH")" && pwd)"
fi

WORK_TMP_DIR="$(mktemp -d)"
trap 'rm -rf -- "$WORK_TMP_DIR"' EXIT

if [[ "$BACKEND" == "auto" ]]; then
  if [[ "$ARCH" == "arm64" ]]; then
    RESOLVED_BACKEND="mlx"
  else
    RESOLVED_BACKEND="llama-cpp"
  fi
else
  RESOLVED_BACKEND="$BACKEND"
fi

find_tool() {
  local name="$1"
  local fallback
  if command -v "$name" >/dev/null 2>&1; then
    command -v "$name"
    return 0
  fi
  for fallback in "/opt/homebrew/bin/${name}" "/usr/local/bin/${name}" "/usr/sbin/${name}" "/sbin/${name}" "${HOME}/.local/bin/${name}"; do
    if [[ -x "$fallback" ]]; then
      printf '%s\n' "$fallback"
      return 0
    fi
  done
  return 1
}

UV_BIN="$(find_tool uv || true)"
BREW_BIN="$(find_tool brew || true)"
LSOF_BIN="$(find_tool lsof || true)"

is_valid_python310() {
  local py="$1"
  [[ -n "$py" && -x "$py" ]] || return 1
  # Avoid triggering macOS GUI Xcode CLT dialog via /usr/bin/python3 stub.
  if [[ "$py" == "/usr/bin/python3" ]] && ! xcode-select -p >/dev/null 2>&1; then
    return 1
  fi
  "$py" -c 'import sys, venv; sys.exit(0 if sys.version_info >= (3, 10) else 1)' >/dev/null 2>&1
}

find_python310() {
  local cand
  local candidates=()
  if [[ -n "$VENV_PYTHON" ]]; then
    candidates+=("$VENV_PYTHON")
  fi
  candidates+=(
    /opt/homebrew/opt/python@3.13/bin/python3.13
    /opt/homebrew/opt/python@3.12/bin/python3.12
    /opt/homebrew/opt/python@3.11/bin/python3.11
    /opt/homebrew/opt/python@3.10/bin/python3.10
    /opt/homebrew/bin/python3
    /usr/local/opt/python@3.13/bin/python3.13
    /usr/local/opt/python@3.12/bin/python3.12
    /usr/local/opt/python@3.11/bin/python3.11
    /usr/local/bin/python3
    /Library/Frameworks/Python.framework/Versions/3.13/bin/python3
    /Library/Frameworks/Python.framework/Versions/3.12/bin/python3
    /Library/Frameworks/Python.framework/Versions/3.11/bin/python3
    /Library/Frameworks/Python.framework/Versions/3.10/bin/python3
  )
  for cand in python3.13 python3.12 python3.11 python3.10 python3; do
    if command -v "$cand" >/dev/null 2>&1; then
      candidates+=("$(command -v "$cand")")
    fi
  done
  for cand in "${candidates[@]}"; do
    if is_valid_python310 "$cand"; then
      printf '%s\n' "$cand"
      return 0
    fi
  done
  return 1
}

if [[ "$DRY_RUN" -eq 1 ]]; then
  log "Target directory: ${INSTALL_DIR}"
  log "LaunchAgent: ${LABEL} (${PLIST_PATH})"
  log "Platform: macOS ${ARCH}, backend=${RESOLVED_BACKEND}"
  log "Dry run mode — no files or LaunchAgents will be modified."
  log "Would ensure Python >= 3.10 and virtualenv at ${VENV_DIR}"
  log "Would update ${SERVER_DEST} (ref=${REF}, source=${SOURCE:-auto})"
  if [[ "$NO_SERVICE" -eq 0 ]]; then
    log "Would configure and bootstrap/kickstart gui/${UID_NUM}/${LABEL}"
  fi
  exit 0
fi

log "Target directory: ${INSTALL_DIR}"
log "LaunchAgent: ${LABEL} (${PLIST_PATH})"
log "Platform: macOS ${ARCH}, backend=${RESOLVED_BACKEND}"

mkdir -p "$INSTALL_DIR"

# 1. Ensure Python >= 3.10 and a healthy .venv
VENV_HEALTHY=0
if is_valid_python310 "$VENV_PYTHON"; then
  if "$VENV_PYTHON" -m pip --version >/dev/null 2>&1 || [[ -n "$UV_BIN" ]]; then
    VENV_HEALTHY=1
  fi
fi

if [[ "$VENV_HEALTHY" -eq 0 ]]; then
  if [[ -e "$VENV_DIR" ]]; then
    if [[ -f "${VENV_DIR}/pyvenv.cfg" ]]; then
      warn "Existing virtualenv at ${VENV_DIR} is broken or < Python 3.10; recreating it."
      rm -rf -- "$VENV_DIR"
    else
      die "${VENV_DIR} exists but does not look like a Python venv (missing pyvenv.cfg). Clean it up manually first."
    fi
  fi

  BASE_PYTHON="$(find_python310 || true)"
  if [[ -z "$BASE_PYTHON" ]]; then
    if [[ -n "$UV_BIN" ]]; then
      log "Installing Python 3.12 via uv..."
      "$UV_BIN" python install 3.12
      log "Creating virtualenv at ${VENV_DIR} with uv..."
      "$UV_BIN" venv --python 3.12 --seed "$VENV_DIR"
    elif [[ -n "$BREW_BIN" ]]; then
      log "Installing Python 3.12 via Homebrew..."
      "$BREW_BIN" install python@3.12
      BASE_PYTHON="$(find_python310 || true)"
      [[ -n "$BASE_PYTHON" ]] || die "Homebrew installed Python, but python >= 3.10 was still not found."
      log "Creating virtualenv at ${VENV_DIR} using ${BASE_PYTHON}..."
      "$BASE_PYTHON" -m venv "$VENV_DIR"
    else
      die "Python >= 3.10 with venv is required. Install Python via Homebrew (brew install python@3.12) or uv (https://docs.astral.sh/uv/) and re-run."
    fi
  else
    log "Creating virtualenv at ${VENV_DIR} using ${BASE_PYTHON}..."
    if [[ -n "$UV_BIN" ]]; then
      "$UV_BIN" venv --python "$BASE_PYTHON" --seed "$VENV_DIR" || "$BASE_PYTHON" -m venv "$VENV_DIR"
    else
      "$BASE_PYTHON" -m venv "$VENV_DIR"
    fi
  fi

  if ! is_valid_python310 "$VENV_PYTHON"; then
    die "Failed to create working Python >= 3.10 virtualenv at ${VENV_DIR}"
  fi
fi

# 2. Install or upgrade Python dependencies when missing or explicitly requested
deps_ready() {
  if [[ "$RESOLVED_BACKEND" == "mlx" ]]; then
    "$VENV_PYTHON" -c 'import mlx.core, mlx_lm, fastapi, uvicorn, pydantic, anyio, huggingface_hub' >/dev/null 2>&1
  else
    "$VENV_PYTHON" -c 'import llama_cpp, fastapi, uvicorn, pydantic, anyio, huggingface_hub' >/dev/null 2>&1
  fi
}

if [[ "$UPGRADE_DEPS" -eq 1 ]] || ! deps_ready; then
  log "Installing Python dependencies for backend=${RESOLVED_BACKEND}..."
  if [[ "$RESOLVED_BACKEND" == "mlx" ]]; then
    PKGS=(mlx-lm fastapi uvicorn numpy huggingface-hub)
    INSTALL_FLAGS=(--only-binary=:all:)
  else
    PKGS=(fastapi uvicorn llama-cpp-python huggingface-hub)
    INSTALL_FLAGS=()
  fi

  if [[ "$UPGRADE_DEPS" -eq 1 ]]; then
    INSTALL_FLAGS+=(--upgrade)
  fi

  if [[ -n "$UV_BIN" ]]; then
    "$UV_BIN" pip install --python "$VENV_PYTHON" ${INSTALL_FLAGS[@]+"${INSTALL_FLAGS[@]}"} "${PKGS[@]}"
  else
    "$VENV_PYTHON" -m ensurepip --upgrade >/dev/null 2>&1 || true
    "$VENV_PYTHON" -m pip install --disable-pip-version-check ${INSTALL_FLAGS[@]+"${INSTALL_FLAGS[@]}"} "${PKGS[@]}"
  fi

  deps_ready || die "Dependencies installed, but required imports for backend=${RESOLVED_BACKEND} still failed."
else
  log "Python dependencies for backend=${RESOLVED_BACKEND} already present in ${VENV_DIR}."
fi

# 3. Fetch, validate, and atomically install openjev-server.py
STAGED_SERVER="${WORK_TMP_DIR}/openjev-server.py"
RESOLVED_SOURCE=""

if [[ -n "$SOURCE" ]]; then
  RESOLVED_SOURCE="$SOURCE"
elif [[ "$REF_OVERRIDDEN" -eq 0 && -n "$SCRIPT_DIR" && -f "${SCRIPT_DIR}/openjev-server.py" ]]; then
  RESOLVED_SOURCE="${SCRIPT_DIR}/openjev-server.py"
else
  RESOLVED_SOURCE="${DEFAULT_RAW_BASE}/${REF}/scripts/openjev-server.py"
fi

case "$RESOLVED_SOURCE" in
  http://*|https://*)
    log "Downloading openjev-server.py from ${RESOLVED_SOURCE}..."
    curl -fsSL "$RESOLVED_SOURCE" -o "$STAGED_SERVER"
    ;;
  *)
    [[ -f "$RESOLVED_SOURCE" ]] || die "Source server script not found: ${RESOLVED_SOURCE}"
    log "Using local openjev-server.py from ${RESOLVED_SOURCE}"
    cp "$RESOLVED_SOURCE" "$STAGED_SERVER"
    ;;
esac

[[ -s "$STAGED_SERVER" ]] || die "Staged openjev-server.py is empty."
"$VENV_PYTHON" -m py_compile "$STAGED_SERVER" || die "openjev-server.py failed Python syntax validation."
"$VENV_PYTHON" "$STAGED_SERVER" --help >/dev/null || die "openjev-server.py --help verification failed."

SERVER_UPDATED=0
if [[ ! -f "$SERVER_DEST" ]] || ! cmp -s "$STAGED_SERVER" "$SERVER_DEST"; then
  chmod 0644 "$STAGED_SERVER"
  mv "$STAGED_SERVER" "$SERVER_DEST"
  SERVER_UPDATED=1
  log "Updated ${SERVER_DEST}"
else
  log "${SERVER_DEST} is already up to date."
fi

if [[ "$NO_SERVICE" -eq 1 ]]; then
  log "--no-service specified; skipping LaunchAgent configuration and start."
  log "Manual run command:"
  log "  ${VENV_PYTHON} ${SERVER_DEST} --backend ${RESOLVED_BACKEND} --preset ${PRESET} --host ${HOST} --port ${PORT}"
  exit 0
fi

# 4. Inspect existing LaunchAgent plist or generate a valid one via stdlib plistlib
mkdir -p "$LAUNCH_AGENTS_DIR"

PLIST_INFO="$("$VENV_PYTHON" - "$PLIST_PATH" "$INSTALL_DIR" "$VENV_PYTHON" "$SERVER_DEST" "$LABEL" "$HOST" "$PORT" <<'PYEOF'
import json
import os
import plistlib
import sys

plist_path, install_dir, venv_py, server_py, default_label, default_host, default_port = sys.argv[1:8]
out = {
    "exists": os.path.exists(plist_path),
    "valid": False,
    "compatible": False,
    "label": default_label,
    "host": default_host,
    "port": int(default_port),
    "reason": "missing",
}
if out["exists"]:
    try:
        with open(plist_path, "rb") as f:
            data = plistlib.load(f)
        if isinstance(data, dict):
            out["valid"] = True
            out["label"] = str(data.get("Label") or default_label)
            prog = data.get("ProgramArguments") or []
            if isinstance(prog, list) and len(prog) >= 2:
                arg0 = str(prog[0])
                arg1 = str(prog[1])
                for i, tok in enumerate(prog):
                    if tok == "--port" and i + 1 < len(prog):
                        try:
                            out["port"] = int(prog[i + 1])
                        except ValueError:
                            pass
                    elif isinstance(tok, str) and tok.startswith("--port="):
                        try:
                            out["port"] = int(tok.split("=", 1)[1])
                        except ValueError:
                            pass
                    elif tok == "--host" and i + 1 < len(prog):
                        out["host"] = str(prog[i + 1])
                    elif isinstance(tok, str) and tok.startswith("--host="):
                        out["host"] = tok.split("=", 1)[1]
                same_py = (
                    os.path.realpath(os.path.dirname(arg0)) == os.path.realpath(os.path.dirname(venv_py))
                    and os.path.basename(arg0).startswith("python")
                ) or arg0 == venv_py
                same_srv = os.path.realpath(arg1) == os.path.realpath(server_py) or arg1 == server_py
                same_wd = not data.get("WorkingDirectory") or os.path.realpath(str(data["WorkingDirectory"])) == os.path.realpath(install_dir)
                if same_py and same_srv and same_wd:
                    out["compatible"] = True
                    out["reason"] = "ok"
                else:
                    out["reason"] = f"stale_paths(arg0={arg0}, arg1={arg1})"
            else:
                out["reason"] = "invalid_program_arguments"
        else:
            out["reason"] = "not_a_dict"
    except Exception as exc:
        out["reason"] = f"parse_error({exc})"

print(json.dumps(out))
PYEOF
)"

eval_json_field() {
  local field="$1"
  "$VENV_PYTHON" -c "import json, sys; print(json.loads(sys.argv[1])[sys.argv[2]])" "$PLIST_INFO" "$field"
}

PLIST_EXISTS="$(eval_json_field exists)"
PLIST_VALID="$(eval_json_field valid)"
PLIST_COMPAT="$(eval_json_field compatible)"
PLIST_REASON="$(eval_json_field reason)"
EFFECTIVE_LABEL="$(eval_json_field label)"
EFFECTIVE_HOST="$(eval_json_field host)"
EFFECTIVE_PORT="$(eval_json_field port)"

NEED_WRITE_PLIST=0
if [[ "$PLIST_EXISTS" != "True" ]]; then
  NEED_WRITE_PLIST=1
elif [[ "$RECONFIGURE" -eq 1 || "$CONFIG_OVERRIDDEN" -eq 1 ]]; then
  NEED_WRITE_PLIST=1
elif [[ "$PLIST_VALID" != "True" || "$PLIST_COMPAT" != "True" ]]; then
  warn "Existing plist at ${PLIST_PATH} needs repair (${PLIST_REASON}); rewriting it."
  NEED_WRITE_PLIST=1
fi

PLIST_CHANGED=0
if [[ "$NEED_WRITE_PLIST" -eq 1 ]]; then
  # When rewriting explicitly or repairing, use target LABEL / HOST / PORT.
  EFFECTIVE_LABEL="$LABEL"
  EFFECTIVE_HOST="$HOST"
  EFFECTIVE_PORT="$PORT"
  STAGED_PLIST="${WORK_TMP_DIR}/${LABEL}.plist"
  "$VENV_PYTHON" - "$STAGED_PLIST" "$EFFECTIVE_LABEL" "$HOME" "$INSTALL_DIR" "$VENV_PYTHON" "$SERVER_DEST" \
    "$RESOLVED_BACKEND" "$PRESET" "$MODE" "$HOST" "$PORT" "$N_CTX" "$THREADS" "$N_GPU_LAYERS" \
    "$MLX_MODEL" "$MODEL_PATH" "$REPO" "$FILE" "$QUIET" "$NO_TRIAGE" "$OUT_LOG" "$ERR_LOG" <<'PYEOF'
import plistlib
import sys

(
    out_path,
    label,
    home_dir,
    work_dir,
    venv_py,
    server_py,
    backend,
    preset,
    mode,
    host,
    port,
    n_ctx,
    threads,
    n_gpu_layers,
    mlx_model,
    model_path,
    repo,
    filename,
    quiet,
    no_triage,
    out_log,
    err_log,
) = sys.argv[1:23]

prog = [
    venv_py,
    server_py,
    "--backend",
    backend,
    "--preset",
    preset,
    "--port",
    str(port),
]
if mode != "logprob":
    prog.extend(["--mode", mode])
if host != "127.0.0.1":
    prog.extend(["--host", host])
if str(n_ctx) != "1024":
    prog.extend(["--n-ctx", str(n_ctx)])
if threads:
    prog.extend(["--threads", threads])
if n_gpu_layers:
    prog.extend(["--n-gpu-layers", n_gpu_layers])
if mlx_model:
    prog.extend(["--mlx-model", mlx_model])
if model_path:
    prog.extend(["--model-path", model_path])
if repo:
    prog.extend(["--repo", repo])
if filename:
    prog.extend(["--file", filename])
if quiet == "1":
    prog.append("--quiet")
if no_triage == "1":
    prog.append("--no-triage")

plist_obj = {
    "Label": label,
    "ProgramArguments": prog,
    "WorkingDirectory": work_dir,
    "EnvironmentVariables": {
        "HOME": home_dir,
        "PYTHONUNBUFFERED": "1",
    },
    "RunAtLoad": True,
    "KeepAlive": True,
    "ThrottleInterval": 10,
    "StandardOutPath": out_log,
    "StandardErrorPath": err_log,
}

with open(out_path, "wb") as f:
    plistlib.dump(plist_obj, f, sort_keys=True)
PYEOF

  plutil -lint "$STAGED_PLIST" >/dev/null || die "Generated plist failed plutil -lint"
  if [[ ! -f "$PLIST_PATH" ]] || ! cmp -s "$STAGED_PLIST" "$PLIST_PATH"; then
    if [[ -f "$PLIST_PATH" ]]; then
      cp "$PLIST_PATH" "${PLIST_PATH}.bak"
    fi
    chmod 0644 "$STAGED_PLIST"
    mv "$STAGED_PLIST" "$PLIST_PATH"
    PLIST_CHANGED=1
    log "Wrote LaunchAgent plist: ${PLIST_PATH}"
  else
    log "LaunchAgent plist already matches target configuration."
  fi
else
  log "Preserving existing LaunchAgent plist (${PLIST_PATH}, label=${EFFECTIVE_LABEL}, port=${EFFECTIVE_PORT})."
fi

# 5. Check active GUI launchd domain
DOMAIN="gui/${UID_NUM}"
SERVICE_TARGET="${DOMAIN}/${EFFECTIVE_LABEL}"

if ! launchctl print "$DOMAIN" >/dev/null 2>&1; then
  warn "launchd domain ${DOMAIN} is not active (no active macOS GUI login session)."
  warn "Files and plist (${PLIST_PATH}) are ready and will auto-start on next desktop login."
  warn "To test immediately from this shell:"
  warn "  ${VENV_PYTHON} ${SERVER_DEST} --backend ${RESOLVED_BACKEND} --preset ${PRESET} --host ${EFFECTIVE_HOST} --port ${EFFECTIVE_PORT}"
  exit 0
fi

get_launchd_pid() {
  launchctl print "$SERVICE_TARGET" 2>/dev/null | awk -F'= ' '/^[[:space:]]*pid = /{gsub(/[[:space:]]/, "", $2); print $2; exit}' || true
}

get_launchd_state() {
  launchctl print "$SERVICE_TARGET" 2>/dev/null | awk -F'= ' '/^[[:space:]]*state = /{gsub(/[[:space:]]/, "", $2); print $2; exit}' || true
}

get_launchd_last_exit() {
  launchctl print "$SERVICE_TARGET" 2>/dev/null | awk -F'= ' '/^[[:space:]]*last exit code = /{sub(/^[[:space:]]+/, "", $2); sub(/[[:space:]]+$/, "", $2); print $2; exit}' || true
}

cleanup_unmanaged_port_listeners() {
  local managed_pid="$1"
  local pids pid cmd killed_any=0

  if [[ -z "$LSOF_BIN" ]]; then
    return 0
  fi

  pids="$("$LSOF_BIN" -nP -tiTCP:"${EFFECTIVE_PORT}" -sTCP:LISTEN 2>/dev/null || true)"
  [[ -n "$pids" ]] || return 0

  for pid in $pids; do
    if [[ -n "$managed_pid" && "$pid" == "$managed_pid" ]]; then
      continue
    fi
    cmd="$(ps -p "$pid" -o command= 2>/dev/null || true)"
    case "$cmd" in
      *openjev-server.py*)
        log "Stopping unmanaged openjev-server.py on port ${EFFECTIVE_PORT} (PID ${pid})..."
        kill "$pid" 2>/dev/null || true
        killed_any=1
        ;;
      *)
        die "Port ${EFFECTIVE_PORT} is already in use by PID ${pid} (${cmd:-unknown}). Stop it or pass --port <other_port>."
        ;;
    esac
  done

  if [[ "$killed_any" -eq 1 ]]; then
    local i=0
    while (( i < 25 )); do
      pids="$("$LSOF_BIN" -nP -tiTCP:"${EFFECTIVE_PORT}" -sTCP:LISTEN 2>/dev/null || true)"
      if [[ -z "$pids" ]] || [[ -n "$managed_pid" && "$pids" == "$managed_pid" ]]; then
        break
      fi
      sleep 0.2
      i=$((i + 1))
    done
    pids="$("$LSOF_BIN" -nP -tiTCP:"${EFFECTIVE_PORT}" -sTCP:LISTEN 2>/dev/null || true)"
    for pid in $pids; do
      if [[ -n "$managed_pid" && "$pid" == "$managed_pid" ]]; then
        continue
      fi
      cmd="$(ps -p "$pid" -o command= 2>/dev/null || true)"
      case "$cmd" in
        *openjev-server.py*)
          warn "Force-killing stubborn old openjev-server.py (PID ${pid})..."
          kill -9 "$pid" 2>/dev/null || true
          ;;
      esac
    done
  fi
}

wait_for_service_unloaded() {
  local i=0
  while launchctl print "$SERVICE_TARGET" >/dev/null 2>&1; do
    if (( i >= 50 )); then
      die "Timed out waiting for ${SERVICE_TARGET} to finish bootout."
    fi
    sleep 0.2
    i=$((i + 1))
  done
}

bootstrap_service() {
  launchctl enable "$SERVICE_TARGET" >/dev/null 2>&1 || true
  if launchctl bootstrap "$DOMAIN" "$PLIST_PATH"; then
    return 0
  fi
  warn "Initial launchctl bootstrap failed; cleaning state and retrying once..."
  launchctl bootout "$SERVICE_TARGET" >/dev/null 2>&1 || true
  wait_for_service_unloaded
  launchctl enable "$SERVICE_TARGET" >/dev/null 2>&1 || true
  sleep 1
  launchctl bootstrap "$DOMAIN" "$PLIST_PATH"
}

SERVICE_LOADED=0
if launchctl print "$SERVICE_TARGET" >/dev/null 2>&1; then
  SERVICE_LOADED=1
fi

MANAGED_PID="$(get_launchd_pid)"
cleanup_unmanaged_port_listeners "$MANAGED_PID"

if [[ "$SERVICE_LOADED" -eq 0 ]]; then
  log "Bootstrapping ${SERVICE_TARGET} into launchd..."
  bootstrap_service
  # Ensure it starts immediately even if RunAtLoad timing varies.
  sleep 0.3
  if [[ -z "$(get_launchd_pid)" ]]; then
    launchctl kickstart "$SERVICE_TARGET" >/dev/null 2>&1 || true
  fi
elif [[ "$PLIST_CHANGED" -eq 1 ]]; then
  log "Reloading ${SERVICE_TARGET} due to updated plist..."
  launchctl bootout "$SERVICE_TARGET" >/dev/null 2>&1 || true
  wait_for_service_unloaded
  cleanup_unmanaged_port_listeners ""
  bootstrap_service
elif [[ "$SERVER_UPDATED" -eq 1 ]] || [[ -z "$MANAGED_PID" ]] || [[ "$(get_launchd_state)" != "running" ]]; then
  log "Restarting ${SERVICE_TARGET} via launchctl kickstart -k..."
  launchctl enable "$SERVICE_TARGET" >/dev/null 2>&1 || true
  launchctl kickstart -k "$SERVICE_TARGET"
else
  log "Restarting ${SERVICE_TARGET} cleanly via launchctl kickstart -k..."
  launchctl kickstart -k "$SERVICE_TARGET"
fi

# 6. Verify service health
HEALTH_HOST="$EFFECTIVE_HOST"
if [[ "$HEALTH_HOST" == "0.0.0.0" || "$HEALTH_HOST" == "::" ]]; then
  HEALTH_HOST="127.0.0.1"
fi
HEALTH_URL="http://${HEALTH_HOST}:${EFFECTIVE_PORT}/health"

log "Waiting for ${HEALTH_URL} (timeout=${WAIT_TIMEOUT}s)..."
deadline=$((SECONDS + WAIT_TIMEOUT))
HEALTH_JSON=""
CRASH_SEEN=0

while (( SECONDS < deadline )); do
  if HEALTH_JSON="$(curl -fsS --max-time 2 "$HEALTH_URL" 2>/dev/null)"; then
    break
  fi
  cur_state="$(get_launchd_state)"
  cur_exit="$(get_launchd_last_exit)"
  if [[ "$cur_state" != "running" ]] && [[ -n "$cur_exit" ]] && [[ "$cur_exit" != "0" ]] && [[ "$cur_exit" != "(never exited)" ]]; then
    CRASH_SEEN=$((CRASH_SEEN + 1))
    # One failed attempt can happen transiently; twice indicates a real crash.
    if (( CRASH_SEEN >= 3 )); then
      break
    fi
  else
    CRASH_SEEN=0
  fi
  sleep 1
done

NEW_PID="$(get_launchd_pid)"
FINAL_STATE="$(get_launchd_state)"
FINAL_EXIT="$(get_launchd_last_exit)"

if [[ -n "$HEALTH_JSON" ]]; then
  log "OpenJev is READY! (PID=${NEW_PID:-unknown}, state=${FINAL_STATE:-unknown})"
  log "Health: ${HEALTH_JSON}"
  log "Logs: ${OUT_LOG} / ${ERR_LOG}"
  exit 0
fi

if [[ "$FINAL_STATE" == "running" && -n "$NEW_PID" ]]; then
  warn "Service is running (PID=${NEW_PID}), but ${HEALTH_URL} did not respond within ${WAIT_TIMEOUT}s."
  warn "On a fresh install, Hugging Face model weights may still be downloading (~1 GB)."
  log "Monitor progress with:"
  log "  tail -f ${OUT_LOG} ${ERR_LOG}"
  log "  curl -s ${HEALTH_URL}"
  exit 0
fi

printf '[OpenJev-Mac] ERROR: Service %s failed to stay running (state=%s, last_exit=%s).\n' \
  "$SERVICE_TARGET" "${FINAL_STATE:-unknown}" "${FINAL_EXIT:-unknown}" >&2
for logf in "$ERR_LOG" "$OUT_LOG"; do
  if [[ -s "$logf" ]]; then
    printf '--- tail %s ---\n' "$logf" >&2
    tail -n 30 "$logf" >&2 || true
  fi
done
exit 1
