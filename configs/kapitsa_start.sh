#!/bin/bash
# Failsafe-Start Qwen4-35B-A3B (Kapitsa + nace-ai/Qwen4-35B-A3B-MLX-4bit) auf Port 8006.
# Prüft Binary + Modell + RAM, räumt alte Instanzen, startet, verifiziert Health & /v1/models.
# Exit 0 = gesund. 10-18 = Fehler (Log lesen).

set -uo pipefail
ulimit -n 65536 2>/dev/null || ulimit -n 10240 2>/dev/null || true

LOG="$HOME/.hermes/logs/qwen4-serve.log"
MODEL="nace-ai/Qwen4-35B-A3B-MLX-4bit"
MODEL_DIR="$HOME/.cache/kapitsa/models/nace-ai--Qwen4-35B-A3B-MLX-4bit"
KAPITSA_BIN="${KAPITSA_BIN:-/opt/homebrew/bin/kapitsa}"
PORT=8006
CONTEXT="${KAPITSA_CONTEXT:-256k}"
SLOTS="${KAPITSA_SLOTS:-4}"
SPEC_DEPTH="${KAPITSA_SPEC:-1}"
PROFILE="${KAPITSA_PROFILE:-fast}"

mkdir -p "$(dirname "$LOG")"
log(){ echo "$(date '+%F %T') $*" >> "$LOG"; }

log "=== Start (Kapitsa) ==="

[ -x "$KAPITSA_BIN" ] || { log "FEHLER: kapitsa fehlt: $KAPITSA_BIN"; exit 10; }
[ -f "$MODEL_DIR/config.json" ] || { log "FEHLER: config.json fehlt in $MODEL_DIR"; exit 13; }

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

# RAM: Kapitsa 4-Bit belegt ~24 GB resident. Unter 24 GB frei nicht starten.
FREE_MB=$(vm_stat | awk '/Pages free/ {gsub(/\./,"",$3); f=$3} /Pages inactive/ {gsub(/\./,"",$3); i=$3} END {print int((f+i)*16384/1048576)}')
PCT=$(memory_pressure 2>/dev/null | awk -F': ' '/free percentage/ {print $2}' | tr -dc '0-9')
if [ "${FREE_MB:-0}" -lt 24000 ]; then
  log "FEHLER: ${FREE_MB} MB frei (${PCT:-?}%), brauche >= 24000 MB"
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

cd "$HOME" || exit 16
nohup "$KAPITSA_BIN" serve \
  --model "$MODEL" \
  --host 127.0.0.1 \
  --port "$PORT" \
  --private \
  --profile "$PROFILE" \
  --idle-unload 0 \
  --context "$CONTEXT" \
  --slots "$SLOTS" \
  --spec "$SPEC_DEPTH" \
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
