# Kapitsa + Qwen4-35B-A3B — Optimierungs- & Fail-Safe-Handbuch

Stand: 10.12.2026 · Host: MacBook Pro M1 Max (32-Core GPU, 64 GB Unified Memory) · Port: `127.0.0.1:8006`

---

## 1. Warum genau diese Konfiguration? (Ergebnis der Tiefenrecherche)

| Parameter | Produktiv-Einstellung | Begründung & Messwert |
| :--- | :--- | :--- |
| **Engine** | **Kapitsa `v0.2.43`** (`/opt/homebrew/bin/kapitsa`) | KFlash speculative verification + Neural-Engine-Prefill + SSD-Prefix-Cache. Auf M1 Max **~1,7× schneller** als `mlx_vlm.server` (`64,0` vs. `37,3 tok/s`) und **~3× schneller** als das frühere 6-Bit-Looped-Setup (`12,2–18,0 tok/s`). |
| **Quantisierung** | **`nace-ai/Qwen4-35B-A3B-MLX-4bit`** (`4-bit` 86 % / `8-bit` 14 %) | Gemischtes Nace-Pack: Router, Indexer, Shared-Experts & Hyper-Connections bleiben in 8-Bit; Experten in 4-Bit (Group 64); 12,8 GB N-Gramm-PLE-Tabelle über Page-Cache von SSD gemappt. In der 12-Aufgaben-Suite exakt **58,33 % (`7/12`)** — identisch zum 6-Bit-`oQ6e`-Stock-Modell. |
| **MTP-Tiefe** | **`--spec 1`** | 1 spekulatives Draft-Token pro Schritt (KFlash MTP). Schlägt sowohl `--spec 0` (`58,3 / 51,5 tok/s`) als auch `--spec 2` (`54,1 / 42,6 tok/s`) und `--spec 3` (`45,3 / 36,2 tok/s`), da 1 Draft-Token auf Qwen4-35B-A3B die höchste Netto-Akzeptanz ohne Verify-Overhead liefert: **64,0 tok/s** (Code), **54,1 tok/s** (Deutsch), **50–61,7 tok/s** im realen Hermes-Alltag bei 40k Kontext. |
| **KV-Cache** | **Nativ FP16/BF16 (keine verlustbehaftete KV-Quant)** | Durch Qwen4s Hybrid-Architektur (30× Gated DeltaNet + nur 10× QSA Sparse Attention) braucht der KV-Cache lediglich **26 KB/Token**. Bei `23,93 GB` belegtem Speicher bleiben **`29,67 GB` (= 1.108.942 Tokens!)** freier KV-Cache-Raum — kein Qualitätsverlust durch KV-Quantisierung nötig. *(Hinweis: In `mlx_vlm` war `--kv-bits` zudem mit Continuous Batching per `NotImplementedError` inkompatibel.)* |
| **Kontextfenster** | **`--context 256k`** (`262.144` Tokens) | Natives Maximum dieses Checkpoints; passt mit `--slots 4` vollständig in den RAM-KV-Pool. |
| **Parallelität & Cache** | **`--slots 4`** + **`--disk-cache auto`** (SSD-Prefix-Cache) | 4 parallele Konversations-Slots im RAM + automatischer SSD-Prefix-Cache (`~/.cache/kapitsa/prefix-cache/`, bis 4,8 GiB). Reduziert TTFT bei 38–41k Hermes-Prompts von ~46 s auf **0,57–1,20 s** (`>98 %` Cache-Hit). |
| **Kernel-Profil** | **`--profile fast`** | Aktiviert optimierte Metal-GEMM/SwiGLU-Kernel (`NI_QMM8=1`, `NI_MOE_QMR`, `NI_QMM_GU`) innerhalb der Kapitsa-Qualitätsschwelle. Falls maximale Bit-Konservativität gewünscht: `KAPITSA_PROFILE=precise`. |
| **Residency** | **`--idle-unload 0`** | Hält Modell + KV-Slots dauerhaft im Unified Memory (kein Kaltstart-Delay nach Pausen). |

---

## 2. Beteiligte Dateien & Dienste

| Komponente | Pfad | Zweck |
| :--- | :--- | :--- |
| **Starter-Skript** | `~/.hermes/scripts/qwen4_start.sh` (Kopie im Repo: `configs/kapitsa_start.sh`) | Idempotentes Start-/Health-Skript für Port `8006` |
| **LaunchAgent** | `~/Library/LaunchAgents/com.mtplx.qwen4.plist` | Startet `qwen4_start.sh` bei Login + Watchdog alle 300 s (`ThrottleInterval=300`) |
| **Stack-Wächter** | `~/.local/bin/ai-stack-waechter.sh` (`com.merlin.ai-stack-waechter`) | Prüft alle 60 s `http://127.0.0.1:8006/health` (`{"status":"ok"}`); 3-Strike-Kickstart |
| **Modell-Store** | `~/.cache/kapitsa/models/nace-ai--Qwen4-35B-A3B-MLX-4bit` | Aktives Modell (35,35 GB inkl. N-Gramm-Tabelle) |
| **Prefix-Cache** | `~/.cache/kapitsa/prefix-cache/` | Persistenter SSD-Prefix-Cache über Neustarts |
| **Logs** | `~/.hermes/logs/qwen4-serve.log` · `~/Library/Logs/ai-stack-waechter.log` | Server- & Watchdog-Logs (Log-Rotation ab 50 MB aktiv) |
| **Backup (`mlx_vlm`)** | `~/.hermes/scripts/qwen4_start.sh.bak-20261209-2058` | Letzte `mlx_vlm`-Version vor der Kapitsa-Umstellung |

---

## 3. Fail-Safe & Notfall-Reparatur (Runbook)

### A) Schnellcheck: Läuft alles gesund?
```bash
curl -sf http://127.0.0.1:8006/health && echo ""
curl -sf http://127.0.0.1:8006/v1/models | head -c 300
tail -n 20 ~/.hermes/logs/qwen4-serve.log
```
Sollwert `/health`: `{"status":"ok"}` · Sollwert `/v1/models`: `"id":"nace-ai/Qwen4-35B-A3B-MLX-4bit"` mit `"active":true`.

### B) Server hängt oder startet nach Crash nicht
```bash
pkill -9 -x kapitsa 2>/dev/null || true
sleep 2
~/.hermes/scripts/qwen4_start.sh
```
*(Hinweis: `launchctl kickstart -k gui/$(id -u)/com.mtplx.qwen4` greift wegen `ThrottleInterval=300` ggf. verzögert, falls der Agent in den letzten 5 Minuten bereits lief — der direkte Aufruf von `qwen4_start.sh` startet sofort.)*

### C) Zu wenig freier RAM (`Exit 15` in `qwen4-serve.log`)
`qwen4_start.sh` bricht absichtlich ab, wenn `< 24.000 MB` RAM frei sind, um Swap-Thrash zu verhindern.
```bash
pkill -9 -f 'mlx_vlm\.server' 2>/dev/null || true
vm_stat | head -n 8
~/.hermes/scripts/qwen4_start.sh
```

### D) Beschädigter SSD-Prefix-Cache
Falls nach einem harten Stromausfall Cache-Fehler auftreten:
```bash
pkill -9 -x kapitsa 2>/dev/null || true
rm -rf ~/.cache/kapitsa/prefix-cache/*
~/.hermes/scripts/qwen4_start.sh
```

### E) Sofort-Rollback auf `mlx_vlm` (Fallback-Modell)
Falls ein Kapitsa-Update je Probleme macht, liegt `unsloth/Qwen4-35B-A3B-MLX-4bit` noch unter `~/models/Qwen4-35B-A3B-MLX-4bit`:
```bash
pkill -9 -x kapitsa 2>/dev/null || true
cp ~/.hermes/scripts/qwen4_start.sh.bak-20261209-2058 ~/.hermes/scripts/qwen4_start.sh
chmod +x ~/.hermes/scripts/qwen4_start.sh
~/.hermes/scripts/qwen4_start.sh
```

### F) Kapitsa-Update & Diagnose
```bash
kapitsa doctor
brew upgrade nace-ai/tap/kapitsa
```
*(Optional für automatische Lüftersteuerung aus `ai-stack-waechter.sh`: einmalig `sudo thermalforge install` ausführen, damit der Root-Daemon läuft.)*
