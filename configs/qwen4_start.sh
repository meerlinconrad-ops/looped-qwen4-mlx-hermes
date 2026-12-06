#!/bin/bash
# Idempotent failsafe launcher for Looped-Qwen4-35B-A3B (oQ6e-mtp-ple-offload) on Port 8006.
# Checks shard completeness + free unified memory, starts mlx_vlm.server with MTP + APC, verifies /health.

set -uo pipefail
ulimit -n 65536 2>/dev/null || ulimit -n 10240 2>/dev/null || true

LOG="$HOME/.hermes/logs/qwen4-serve.log"
SOURCE_MODEL="${SOURCE_MODEL:-$HOME/models/Qwen4-35B-A3B-oQ6e-mtp}"
MODEL="${MODEL:-$HOME/models/Qwen4-35B-A3B-oQ6e-mtp-ple-offload}"
SERVER="${SERVER:-$HOME/.hermes/venvs/mlx-serve/bin/mlx_vlm.server}"
PYTHON="$(dirname "$SERVER")/python"
PORT="${PORT:-8006}"
mkdir -p "$(dirname "$LOG")"
log(){ echo "$(date '+%F %T') $*" >> "$LOG"; }

log "=== Start ==="
[ -x "$SERVER" ] || { log "ERROR: mlx_vlm.server missing: $SERVER"; exit 10; }

check_qwen4_health() {
  local json
  json=$(curl -sf --max-time 5 "http://127.0.0.1:$PORT/health" 2>/dev/null) || return 1
  "$PYTHON" -c '
import json, sys
try:
    d = json.loads(sys.stdin.read())
except Exception:
    sys.exit(1)
if d.get("preload_failures"):
    sys.exit(2)
if d.get("model_ready") is True and "qwen4" in str(d.get("loaded_model") or "").lower():
    sys.exit(0)
if d.get("preload_in_progress") is True:
    sys.exit(3)
sys.exit(1)
' <<< "$json"
}

if lsof -nP -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; then
  check_qwen4_health
  rc=$?
  if [ "$rc" -eq 0 ]; then
    log "OK: Qwen4 already running and healthy"; exit 0
  elif [ "$rc" -eq 3 ] && pgrep -f 'mlx_vlm\.server' >/dev/null 2>&1; then
    log "OK: Qwen4 preload in progress"; exit 0
  fi
fi

# Require >= 32 GB free+inactive unified memory (~29 GB resident with SSD PLE offload)
FREE_MB=$(vm_stat | awk '/Pages free/ {gsub(/\./,"",$3); f=$3} /Pages inactive/ {gsub(/\./,"",$3); i=$3} END {print int((f+i)*16384/1048576)}')
if [ "$FREE_MB" -lt 32000 ]; then
  log "ERROR: Only ${FREE_MB} MB free, need ~32000 MB"; exit 15
fi

QWEN4_LOOP_ENV="${QWEN4_LOOP_ENV:-$HOME/.hermes/qwen4_loop.env}"
QWEN4_LOOP_MODE="${QWEN4_LOOP_MODE:-titus_t3}"
QWEN4_LOOP_CD_OMEGA="${QWEN4_LOOP_CD_OMEGA:-}"
QWEN4_LOOP_SIDECAR_DIR="${QWEN4_LOOP_SIDECAR_DIR:-$HOME/models/Looped-Qwen4-35B-A3B-Sidecar}"
QWEN4_LOOP_RUNTIME_FILE="${QWEN4_LOOP_RUNTIME_FILE:-}"
APC_ENABLED_VAL="${APC_ENABLED:-1}"
DRAFT_BLOCK_SIZE="${DRAFT_BLOCK_SIZE:-3}"
SERVER_THINKING_BUDGET="${SERVER_THINKING_BUDGET:-1536}"
if [ -f "$QWEN4_LOOP_ENV" ]; then
  # shellcheck disable=SC1090
  source "$QWEN4_LOOP_ENV"
fi

EXTRA_ARGS=()
if [ "$DRAFT_BLOCK_SIZE" -gt 0 ] 2>/dev/null; then
  EXTRA_ARGS+=(--draft-model "$MODEL" --draft-kind mtp --draft-block-size "$DRAFT_BLOCK_SIZE")
fi
if [ -n "$SERVER_THINKING_BUDGET" ]; then
  EXTRA_ARGS+=(--thinking-budget "$SERVER_THINKING_BUDGET")
fi

cd "$HOME" || exit 16
nohup env \
  MLX_VLM_PIN_MODEL="$MODEL" \
  QWEN4_LOOP_MODE="$QWEN4_LOOP_MODE" \
  QWEN4_LOOP_CD_OMEGA="$QWEN4_LOOP_CD_OMEGA" \
  QWEN4_LOOP_SIDECAR_DIR="$QWEN4_LOOP_SIDECAR_DIR" \
  QWEN4_LOOP_RUNTIME_FILE="$QWEN4_LOOP_RUNTIME_FILE" \
  APC_ENABLED="$APC_ENABLED_VAL" \
  APC_DISK_ENABLED=0 \
  APC_MEMORY_MAX_GB=6.0 \
  APC_CHECKPOINT_INTERVAL_TOKENS=512 \
  APC_CHECKPOINT_ENTRIES=8 \
  "$SERVER" \
  --model "$MODEL" \
  --host 127.0.0.1 --port "$PORT" \
  --max-tokens 65536 \
  --prefill-step-size 2048 \
  --max-num-seqs 1 \
  --max-kv-size 524288 \
  ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} \
  --trust-remote-code \
  --log-level INFO \
  >> "$LOG" 2>&1 &
PID=$!
log "Started PID $PID (loop=$QWEN4_LOOP_MODE, apc=$APC_ENABLED_VAL, mtp=$DRAFT_BLOCK_SIZE)"

for i in $(seq 1 180); do
  sleep 5
  check_qwen4_health
  rc=$?
  if [ "$rc" -eq 0 ]; then
    log "OK: Looped-Qwen4 ready after $((i*5))s"
    exit 0
  elif [ "$rc" -eq 2 ]; then
    kill "$PID" 2>/dev/null || true
    exit 17
  fi
  kill -0 "$PID" 2>/dev/null || exit 17
done
exit 18
