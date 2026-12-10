#!/bin/bash
# Portabler Failsafe-Start für Qwen4-35B-A3B (Kapitsa + nace-ai/Qwen4-35B-A3B-MLX-4bit).
# Passt Slots & Kontext automatisch an Mac-RAM (32 GB / 64 GB / Mac Studio 96–192+ GB) an.
# Exit 0 = gesund. 10-18 = Fehler (Log lesen).

set -uo pipefail
ulimit -n 65536 2>/dev/null || ulimit -n 10240 2>/dev/null || true

ENV_FILE="${KAPITSA_ENV_FILE:-$HOME/.hermes/kapitsa_serve.env}"
if [ -f "$ENV_FILE" ]; then
  # shellcheck disable=SC1090
  source "$ENV_FILE"
fi

LOG="${KAPITSA_LOG:-$HOME/.hermes/logs/qwen4-serve.log}"
MODEL="${MODEL:-nace-ai/Qwen4-35B-A3B-MLX-4bit}"
KAPITSA_HOME_DIR="${KAPITSA_HOME:-$HOME/.cache/kapitsa}"
MODEL_SUBDIR="${MODEL//\//--}"
MODEL_DIR="$KAPITSA_HOME_DIR/models/$MODEL_SUBDIR"

if [ -z "${KAPITSA_BIN:-}" ]; then
  KAPITSA_BIN="$(command -v kapitsa 2>/dev/null || true)"
  for candidate in /opt/homebrew/bin/kapitsa /usr/local/bin/kapitsa "$HOME/.local/bin/kapitsa"; do
    [ -z "$KAPITSA_BIN" ] && [ -x "$candidate" ] && KAPITSA_BIN="$candidate"
  done
fi

PORT="${PORT:-8006}"
HOST="${KAPITSA_HOST:-127.0.0.1}"
PROFILE="${KAPITSA_PROFILE:-fast}"
SPEC_DEPTH="${KAPITSA_SPEC:-1}"
DISK_CACHE="${KAPITSA_DISK_CACHE:-auto}"

# Automatische RAM-Erkennung (funktioniert auf MacBook Pro, Mac mini & Mac Studio)
TOTAL_RAM_GB=$(sysctl -n hw.memsize 2>/dev/null | awk '{print int($1/1073741824)}' || echo 64)
if [ "$TOTAL_RAM_GB" -lt 48 ]; then
  DEFAULT_SLOTS=2
  DEFAULT_CTX="128k"
  DEFAULT_MIN_FREE=21000
else
  DEFAULT_SLOTS=4
  DEFAULT_CTX="256k"
  DEFAULT_MIN_FREE=24000
fi

SLOTS="${KAPITSA_SLOTS:-$DEFAULT_SLOTS}"
CONTEXT="${KAPITSA_CONTEXT:-$DEFAULT_CTX}"
MIN_FREE_MB="${MIN_FREE_MB:-$DEFAULT_MIN_FREE}"

mkdir -p "$(dirname "$LOG")"
log(){ echo "$(date '+%F %T') $*" >> "$LOG"; }

log "=== Start (Kapitsa, RAM=${TOTAL_RAM_GB}GB) ==="

[ -n "$KAPITSA_BIN" ] && [ -x "$KAPITSA_BIN" ] || { log "FEHLER: kapitsa Binary nicht gefunden"; exit 10; }
[ -f "$MODEL_DIR/config.json" ] || { log "FEHLER: Modell fehlt in $MODEL_DIR (kapitsa pull $MODEL)"; exit 13; }

check_qwen4_health() {
  local h m
  h=$(curl -sf --max-time 5 "http://127.0.0.1:$PORT/health" 2>/dev/null) || return 1
  echo "$h" | grep -qE '"status":"ok"|"status":"healthy"' || return 1
  m=$(curl -sf --max-time 5 "http://127.0.0.1:$PORT/v1/models" 2>/dev/null) || return 1
  python3 -c '
import json, sys
try:
    d = json.loads(sys.stdin.read())
except Exception:
    sys.exit(1)
for item in d.get("data", []):
    if item.get("active") is True and "qwen4" in str(item.get("id", "")).lower():
        sys.exit(0)
sys.exit(1)
' <<< "$m"
}

if lsof -nP -iTCP:$PORT -sTCP:LISTEN >/dev/null 2>&1; then
  if check_qwen4_health; then
    log "OK: Kapitsa Qwen4 läuft bereits und ist gesund"
    exit 0
  fi
  log "Port $PORT belegt, aber nicht von gesundem Kapitsa Qwen4 — beende Altprozess"
  pkill -9 -f 'mlx_vlm\.server' 2>/dev/null || true
  pkill -9 -x kapitsa 2>/dev/null || true
  sleep 2
fi

FREE_MB=$(vm_stat | awk '/Pages free/ {gsub(/\./,"",$3); f=$3} /Pages inactive/ {gsub(/\./,"",$3); i=$3} END {print int((f+i)*16384/1048576)}')
PCT=$(memory_pressure 2>/dev/null | awk -F': ' '/free percentage/ {print $2}' | tr -dc '0-9')
if [ "${FREE_MB:-0}" -lt "$MIN_FREE_MB" ]; then
  log "FEHLER: ${FREE_MB} MB frei (${PCT:-?}%), brauche >= ${MIN_FREE_MB} MB"
  exit 15
fi

# Nicht-destruktive Log-Rotation ab 50 MB
if [ -f "$LOG" ]; then
  LOG_BYTES=$(stat -f%z "$LOG" 2>/dev/null || echo 0)
  if [ "${LOG_BYTES:-0}" -gt 52428800 ]; then
    ROTATED="${LOG%.log}.$(date '+%Y%m%d-%H%M%S').log"
    mv "$LOG" "$ROTATED"
    log "Log rotiert nach $ROTATED (${LOG_BYTES} Bytes)"
  fi
fi

EXTRA_FLAGS=()
[ "$HOST" = "127.0.0.1" ] && EXTRA_FLAGS+=(--private)

cd "$HOME" || exit 16
nohup "$KAPITSA_BIN" serve \
  --model "$MODEL" \
  --host "$HOST" \
  --port "$PORT" \
  "${EXTRA_FLAGS[@]}" \
  --profile "$PROFILE" \
  --idle-unload 0 \
  --context "$CONTEXT" \
  --slots "$SLOTS" \
  --spec "$SPEC_DEPTH" \
  --disk-cache "$DISK_CACHE" \
  >> "$LOG" 2>&1 &
PID=$!
log "gestartet PID $PID (kapitsa, model=$MODEL, profile=$PROFILE, spec=$SPEC_DEPTH, slots=$SLOTS, ctx=$CONTEXT), ${FREE_MB} MB frei (${PCT:-?}%)"

for i in $(seq 1 60); do
  sleep 2
  if check_qwen4_health; then
    log "OK: Kapitsa Qwen4 geladen und bereit nach $((i*2))s"
    exit 0
  fi
  kill -0 "$PID" 2>/dev/null || { log "FEHLER: Prozess $PID gestorben"; exit 17; }
done
log "FEHLER: Timeout 120s"
exit 18
