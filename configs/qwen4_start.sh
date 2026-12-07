#!/bin/bash
# Failsafe-Start Qwen4-35B-A3B oQ6e-mtp (6-bit, MTP) auf Port 8006.
# Prüft Vollständigkeit + RAM, räumt alte Instanzen, startet, verifiziert Health.
# Exit 0 = gesund. 10-18 = Fehler (Log lesen).

set -uo pipefail
# launchd startet mit nur 256 offenen Dateien -> "Too many open files" unter Last
ulimit -n 65536 2>/dev/null || ulimit -n 10240 2>/dev/null || true
LOG="$HOME/.hermes/logs/qwen4-serve.log"
SOURCE_MODEL="$HOME/models/Qwen4-35B-A3B-oQ6e-mtp"
MODEL="$HOME/models/Qwen4-35B-A3B-oQ6e-mtp-ple-offload"
SERVER="$HOME/.hermes/venvs/mlx-serve/bin/mlx_vlm.server"
PYTHON="$(dirname "$SERVER")/python"
PORT=8006
mkdir -p "$(dirname "$LOG")"
log(){ echo "$(date '+%F %T') $*" >> "$LOG"; }

log "=== Start ==="

[ -x "$SERVER" ] || { log "FEHLER: mlx_vlm.server fehlt: $SERVER"; exit 10; }

# 1) Vollständigkeit: Basis-Checkpoint (10 Shards >= 1 GB) + External-PLE-View
n=$(ls "$SOURCE_MODEL"/model-*-of-00010.safetensors 2>/dev/null | wc -l | tr -d ' ')
[ "$n" -eq 10 ] || { log "FEHLER: $n/10 Basis-Shards in $SOURCE_MODEL"; exit 11; }
small=$(find "$SOURCE_MODEL" -name 'model-*-of-00010.safetensors' -size -1000M 2>/dev/null | wc -l | tr -d ' ')
[ "$small" -eq 0 ] || { log "FEHLER: $small Basis-Shards unvollständig"; exit 12; }
[ -f "$SOURCE_MODEL/model.safetensors.index.json" ] || { log "FEHLER: Basis-index.json fehlt"; exit 13; }
[ -f "$MODEL/ple-store.json" ] || { log "FEHLER: ple-store.json fehlt in $MODEL"; exit 13; }
[ -f "$MODEL/model.safetensors.index.json" ] || { log "FEHLER: index.json fehlt in $MODEL"; exit 13; }
n_ple=$(ls "$MODEL"/model-*-of-00010.safetensors 2>/dev/null | wc -l | tr -d ' ')
[ "$n_ple" -ge 7 ] || { log "FEHLER: nur $n_ple/7 verlinkte Shards in $MODEL"; exit 11; }

# 2) Läuft schon? WICHTIG: /v1/models und /health antworten auch für Inkling auf :8006.
#    Nur als gesund/aktiv werten, wenn Qwen4 bereit ist oder gerade von mlx_vlm.server geladen wird.
check_qwen4_health() {
  local json
  json=$(curl -sf --max-time 5 "http://127.0.0.1:$PORT/health" 2>/dev/null) || return 1
  "$PYTHON" -c '
import json, sys
try:
    d = json.loads(sys.stdin.read())
except Exception:
    sys.exit(1)
ready = d.get("model_ready") is True
loaded = str(d.get("loaded_model") or "").lower()
failures = d.get("preload_failures") or {}
in_prog = d.get("preload_in_progress") is True
if failures:
    print("FAIL:" + json.dumps(failures, ensure_ascii=False))
    sys.exit(2)
if ready and "qwen4" in loaded:
    print("READY")
    sys.exit(0)
if in_prog:
    print("LOADING")
    sys.exit(3)
sys.exit(1)
' <<< "$json"
}

if lsof -nP -iTCP:$PORT -sTCP:LISTEN >/dev/null 2>&1; then
  status_out=$(check_qwen4_health)
  rc=$?
  if [ "$rc" -eq 0 ]; then
    log "OK: Qwen4 läuft bereits und ist gesund"; exit 0
  elif [ "$rc" -eq 3 ] && pgrep -f 'mlx_vlm\.server' >/dev/null 2>&1; then
    log "OK: Qwen4 lädt bereits (preload_in_progress)"; exit 0
  fi
  log "Port $PORT belegt, aber nicht von Qwen4 ($status_out) — beende den Besetzer"
fi

# 3) Alte Inkling-Instanz beenden (com.merlin.embedserver unangetastet lassen!)
if pgrep -f 'llama\.cpp-inkling|Inkling-2-Mini' >/dev/null 2>&1; then
  log "beende alte Inkling llama-server-Instanz"
  launchctl bootout "gui/$(id -u)/com.mtplx.server" 2>/dev/null
  pkill -f 'llama\.cpp-inkling|Inkling-2-Mini' 2>/dev/null
  sleep 10
fi

# 4) RAM: Mit External-PLE-Offload ~29 GB resident. Unter 32 GB frei nicht starten.
FREE_MB=$(vm_stat | awk '/Pages free/ {gsub(/\./,"",$3); f=$3} /Pages inactive/ {gsub(/\./,"",$3); i=$3} END {print int((f+i)*16384/1048576)}')
PCT=$(memory_pressure 2>/dev/null | awk -F': ' '/free percentage/ {print $2}' | tr -dc '0-9')
if [ "$FREE_MB" -lt 32000 ]; then
  log "FEHLER: ${FREE_MB} MB frei (${PCT:-?}%), brauche ~32000 MB"; exit 15
fi

# 5) Start (optionale Loop-/Runtime-Konfiguration aus ~/.hermes/qwen4_loop.env laden)
QWEN4_LOOP_ENV="$HOME/.hermes/qwen4_loop.env"
QWEN4_LOOP_MODE="${QWEN4_LOOP_MODE:-off}"
QWEN4_LOOP_CD_OMEGA="${QWEN4_LOOP_CD_OMEGA:-}"
QWEN4_LOOP_SIDECAR_DIR="${QWEN4_LOOP_SIDECAR_DIR:-$HOME/models/Looped-Qwen4-35B-A3B-Sidecar}"
QWEN4_LOOP_RUNTIME_FILE="${QWEN4_LOOP_RUNTIME_FILE:-}"
APC_ENABLED_VAL="${APC_ENABLED:-1}"
APC_MEMORY_MAX_GB="${APC_MEMORY_MAX_GB:-4.5}"
APC_MEMORY_RESERVE_GB="${APC_MEMORY_RESERVE_GB:-1.5}"
APC_CHECKPOINT_INTERVAL_TOKENS="${APC_CHECKPOINT_INTERVAL_TOKENS:-4096}"
APC_CHECKPOINT_ENTRIES="${APC_CHECKPOINT_ENTRIES:-2}"
DRAFT_BLOCK_SIZE="${DRAFT_BLOCK_SIZE:-3}"
SERVER_THINKING_BUDGET="${SERVER_THINKING_BUDGET:-2048}"
MLX_VLM_TOKEN_QUEUE_TIMEOUT="${MLX_VLM_TOKEN_QUEUE_TIMEOUT:-1800}"
if [ -f "$QWEN4_LOOP_ENV" ]; then
  # shellcheck disable=SC1090
  source "$QWEN4_LOOP_ENV"
fi

# Nicht-destruktive Log-Rotation ab 50 MB (löscht keine Altdateien)
if [ -f "$LOG" ]; then
  LOG_BYTES=$(stat -f%z "$LOG" 2>/dev/null || echo 0)
  if [ "${LOG_BYTES:-0}" -gt 52428800 ]; then
    ROTATED="${LOG%.log}.$(date '+%Y%m%d-%H%M%S').log"
    mv "$LOG" "$ROTATED"
    log "Log rotiert nach $ROTATED (${LOG_BYTES} Bytes)"
  fi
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
  APC_MEMORY_MAX_GB="$APC_MEMORY_MAX_GB" \
  APC_MEMORY_RESERVE_GB="$APC_MEMORY_RESERVE_GB" \
  APC_CHECKPOINT_INTERVAL_TOKENS="$APC_CHECKPOINT_INTERVAL_TOKENS" \
  APC_CHECKPOINT_ENTRIES="$APC_CHECKPOINT_ENTRIES" \
  MLX_VLM_TOKEN_QUEUE_TIMEOUT="$MLX_VLM_TOKEN_QUEUE_TIMEOUT" \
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
  --log-progress-interval 100 \
  >> "$LOG" 2>&1 &
PID=$!
log "gestartet PID $PID (loop=$QWEN4_LOOP_MODE, apc=$APC_ENABLED_VAL, mtp=$DRAFT_BLOCK_SIZE), ${FREE_MB} MB frei (${PCT:-?}%)"

# 6) Health: bis 15 Min (45 GB von SSD laden) — /health model_ready prüfen!
for i in $(seq 1 180); do
  sleep 5
  status_out=$(check_qwen4_health)
  rc=$?
  if [ "$rc" -eq 0 ]; then
    log "OK: Qwen4 geladen und bereit nach $((i*5))s"
    exit 0
  elif [ "$rc" -eq 2 ]; then
    log "FEHLER beim Laden ($status_out)"
    kill "$PID" 2>/dev/null || true
    exit 17
  fi
  kill -0 "$PID" 2>/dev/null || { log "FEHLER: Prozess $PID gestorben"; exit 17; }
done
log "FEHLER: Timeout 900s"; exit 18
