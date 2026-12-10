# 🔁 Looped-Qwen4-35B-A3B on Apple Silicon (`MLX` + `MTP` + `APC` + `Hermes Agent`)

[![CI](https://github.com/meerlinconrad-ops/looped-qwen4-mlx-hermes/actions/workflows/ci.yml/badge.svg)](https://github.com/meerlinconrad-ops/looped-qwen4-mlx-hermes/actions/workflows/ci.yml)
[![Apple Silicon](https://img.shields.io/badge/Apple_Silicon-M1_Max_64GB-black.svg)](#)
[![MLX](https://img.shields.io/badge/Runtime-Kapitsa_0.2.43_%7C_mlx--vlm_0.8.3-blue.svg)](#)
[![Peak Decode](https://img.shields.io/badge/Kapitsa_4bit_Decode-64.0_tok%2Fs_(M1_Max)-orange.svg)](#-6-phase-3--kapitsa--nace-aiqwen4-35b-a3b-mlx-4bit-10122026)
[![Benchmark Gain](https://img.shields.io/badge/Looped_Accuracy-+25.0_pp_(58.3%25_%E2%86%92_83.3%25)-brightgreen.svg)](#2-benchmark-matrix-12-aufgaben--12-konfigurationen--mtp--xhigh)
[![Warm TTFT](https://img.shields.io/badge/APC_Warm_TTFT-0.48s_(17.3x_faster)-purple.svg)](#3-mtp-speculative-decoding--apc-prefix-caching)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## English Summary

**Drop-in `@mx.compile` pure-recurrence MLX integration, `launchd` + Hermes Agent production setup, and full 15-arm paired benchmark study turning local `Qwen4-35B-A3B` (`oQ6e-mtp-ple-offload`) into a `72`-layer-visit Looped Transformer on a 64 GB MacBook Pro (M1 Max).**

- **`+25.0 pp` Accuracy Gain Without Touching Base Weights (`0` LoRA GEMMs):** Wiring Jason Titus's `24.5 MB` pure-recurrence sidecar (`sliderforthewin/Looped-Qwen4-35B-A3B`, looping middle hybrid layers `L12..27` for $T=3$ passes) + `reasoning_effort="low"` + `thinking_budget=1536` + native **MTP (`draft-block-size=3`)** jumps paired accuracy from **58.33% (`7/12` — ceiling across *every* Stock Qwen4 think level)** to **83.33% (`10/12`)** (`3/3` Algorithmic Coding, `3/3` State/Constraint Logic).
- **Full Compatibility with SSD N-Gram PLE Offload, MTP Speculative Verification & Automatic Prefix Caching (`APC`):** Allocates independent `ArraysCache` (Gated DeltaNet) and `QSAKVCache` (Qwen Sparse Attention) slots `[40..71]` across both `Qwen4ExpModel.__call__` and `Qwen4ExpBatchInvariantForward._model`, delivering **21.9–23.9 tok/s** decode (~29 GB resident RAM) and **0.475 s warm TTFT** (`17.3x` speedup on multi-tool agent prompts).
- **Key Empirical Findings Across Loops × Think Levels (`off`, `low`, `high`, `xhigh`):**
  1. **Stock `T=1` hits a hard `58.3%` ceiling** even at `effort="high"` (`0/4` on constrained DP coding across all Stock runs vs. `7/7` across all non-LoopCD Looped runs).
  2. **`thinking_budget=1536` (Answer Reserve) beats uncapped thinking by `+16.7 pp` (`83.3%` vs. `66.7%`) while cutting latency by `-24%`**, preventing `<think>` truncation loops.
  3. **`Titus T=2` (`75.0%` at `26.3 tok/s`) beats untrained `Cold T=2` (`66.7%`)** on coding, while **`Titus T=3 + high` (`3/3` Math)** is the sole configuration to solve all competition math tasks.
  4. **`LoopCD (ω=0.15)` and `xhigh` degrade practical coding throughput/accuracy** on 6-bit MLX.
- **1-Command Install:** `python mlx_integration/install_patch.py` · **Reproduce Benchmarks:** `python benchmarks/run_all_benchmarks.py`.

---

## 🎯 Überblick & Motivation (Deutsch)

Dieses Repository dokumentiert mein produktives Local-AI-Setup für **Hermes Agent** auf einem **MacBook Pro M1 Max (64 GB Unified Memory)** und enthält den kompletten `@mx.compile`-MLX-Code sowie alle Rohdaten meines systematischen Benchmarkings über **Loop-Tiefen ($T=1, 2, 3$)**, **Adapter-Varianten (`Titus`, `Cold`, `LoopCD`)**, **Qwen4-Think-Levels (`off`, `low`, `high`, `xhigh`)**, **`thinking_budget` (Answer Reserve)** und **MTP Speculative Decoding (`draft-block-size` 0 / 2 / 3)**.

Basis-Checkpoints sind je nach Profil **`nace-ai/Qwen4-35B-A3B-MLX-4bit`** (Kapitsa Speed-Setup: **54–64 tok/s** Decode, **50–61,7 tok/s** bei 40k Kontext) bzw. **`Qwen4-35B-A3B-oQ6e-mtp-ple-offload`** (Looped `T=3` Reasoning-Setup: **83,3 %** Genauigkeit).

---

## ⚡ 0. Quickstart für jeden Apple Silicon Mac (Mac Studio / MacBook Pro / Mac mini)

Dieses Repo bietet **zwei produktive Profile** — komplett reproduzierbar auf jedem Apple Silicon Mac ab **32 GB Unified Memory**:

| Ziel | Engine & Modell | Decode (M1 Max 64 GB) | Suite-Score | Wann wählen? |
|---|---|---:|---:|---|
| **Max Speed** *(Alltag / Agenten)* | **Kapitsa 0.2.43** + `nace-ai/Qwen4-35B-A3B-MLX-4bit` (`--profile fast --spec 1`) | **54–64 tok/s** *(~50–62 tok/s @ 40k)* | 58,3 % (`7/12`) | **Standard-Empfehlung:** Hermes Agent, Claude Code, Tool-Calling, Coding & Chat in Echtzeit |
| **Max Reasoning** *(Tiefe Logik)* | **`mlx_vlm` 0.8.3** + `oQ6e-mtp` + Looped `T=3` (`--draft-block-size 3`) | 21,9–23,9 tok/s | **83,3 % (`10/12`)** | Komplexe DP-Algorithmen & Wettbewerbs-Mathematik |

### Hardware-Sizing (automatisch durch `configs/kapitsa_start.sh`)

[`configs/kapitsa_start.sh`](configs/kapitsa_start.sh) erkennt den verbauten RAM (`hw.memsize`) automatisch und wählt passende Werte:

| Mac-Klasse (Beispiele) | RAM | `--slots` | `--context` | Freier KV-Pool | Erwarteter Decode |
|---|---:|---:|---:|---:|---|
| **MacBook Pro** (M1–M4 Pro/Max) | 32–36 GB | `2` | `128k` | ~8–11 GB | ~40–65 tok/s |
| **MacBook Pro / Mac Studio** (M1–M5 Max) | 48–64 GB | `4` | `256k` | **~29,7 GB** (1,1M tok) | **54–64 tok/s** *(M1 Max)* · bis 100+ *(M4/M5 Max)* |
| **Mac Studio Ultra** (M1/M2/M3 Ultra, 800+ GB/s) | 96–192+ GB | `4` | `256k` | 60–150+ GB | **90–130+ tok/s** *(2× Speicherbandbreite)* |

### In 3 Minuten nachbauen (Track A: Kapitsa 64 tok/s Setup)

```bash
# 1. Kapitsa installieren & Modell laden (~35,35 GB inkl. N-Gramm-Tabelle)
brew install nace-ai/tap/kapitsa
kapitsa pull nace-ai/Qwen4-35B-A3B-MLX-4bit

# 2. Repo klonen & portables Startskript einrichten
git clone https://github.com/meerlinconrad-ops/looped-qwen4-mlx-hermes.git
cd looped-qwen4-mlx-hermes

mkdir -p ~/.hermes/scripts ~/.hermes/logs
cp configs/kapitsa_start.sh ~/.hermes/scripts/qwen4_start.sh
cp configs/kapitsa_serve.env.example ~/.hermes/kapitsa_serve.env
chmod +x ~/.hermes/scripts/qwen4_start.sh

# 3. Failsafe starten (prüft Binary, Modell, freien RAM & /v1/models)
~/.hermes/scripts/qwen4_start.sh

# 4. Verifizieren & eigenen Benchmark fahren
curl -sf http://127.0.0.1:8006/health
QWEN4_MODEL_ID="nace-ai/Qwen4-35B-A3B-MLX-4bit" python3 benchmarks/benchmark_suite.py \
  --label my_mac_kapitsa --effort low --thinking-budget 1536
```

> **Autostart & Fail-Safe (launchd):** Optional [`configs/com.mtplx.qwen4.plist`](configs/com.mtplx.qwen4.plist) (`YOUR_USER` durch `whoami` ersetzen) nach `~/Library/LaunchAgents/` kopieren und per `launchctl load ~/Library/LaunchAgents/com.mtplx.qwen4.plist` aktivieren. Für Notfall-Recovery & Rollback siehe [`docs/FAILSAFE_RUNBOOK.md`](docs/FAILSAFE_RUNBOOK.md).

*(Für Track B — Looped `T=3` mit `83,3 %` Genauigkeit — siehe [Abschnitt 4](#-4-installation--nachbau-in-3-minuten).)*

---

## 🧠 1. Architektur: Wie funktioniert Looped-Qwen4 in `mlx_vlm`?

`Qwen4-35B-A3B` besitzt 40 Layer (`10 × [3 Gated DeltaNet + 1 Qwen Sparse Attention]`) über einen 4-Stream-HyperConnection-Residual-Highway (`4 × 2048 = 8192`). Statt alle Gewichte neu zu trainieren, bleiben **100 % der Basisgewichte eingefroren** (`lora_b == 0.0`):

1. **Prelude (`L0..11`, inkl. 3-Gramm SSD-PLE an `L1`):** Läuft **1×** pro Token (`Cache [0..11]`) und erzeugt den Ankerzustand `anchor`.
2. **Core Pass 0 (`L12..27`):** Läuft regulär auf `Cache [12..27]` und erzeugt `s_0`.
3. **Rekurrente Extra-Pässe (`p = 1 .. T-1` über `L12..27`):**
   - Ein trainierter `FourStreamWorkspaceEntry` (`rank=128`, RMS-gematcht pro Stream) mischt `anchor` und `s_{p-1}`.
   - Vor jedem der vier QSA-Sparse-Attention-Layer (`L15, 19, 23, 27`) injiziert ein `GroupedCrossPassMixer` (`rank=128`) Zustandswissen aus dem vorherigen Durchlauf.
   - Jeder Extra-Pass besitzt **eigene isolierte GDN- & QSA-Caches** (`[40..55]` für $T=2$, zusätzlich `[56..71]` für $T=3$).
4. **Coda (`L28..39`) + MTP Speculative Verifier:** Läuft **1×** pro Token (`Cache [28..39]`). Da exakt dieselbe Rekurrenz auch in `Qwen4ExpBatchInvariantForward._model` verdrahtet ist, verifiziert Qwen4s nativer **MTP-Drafter** (`--draft-kind mtp --draft-block-size 3`) jeweils 3 spekulativ gedraftete Tokens parallel und bit-exakt gegen das geloopte Zielmodell.

```mermaid
flowchart LR
    In["Token IDs / Vision"] --> Prel["Prelude L0..11 (1x)<br/>inkl. SSD-PLE an L1<br/>Cache [0..11]"]
    Prel -->|"anchor"| P0["Core Pass 0: L12..27<br/>Cache [12..27]"]
    P0 -->|"s_0"| WE1["WorkspaceEntry p=1<br/>+ 4 QSA Mixers (15,19,23,27)"]
    Prel -.->|"anchor"| WE1
    WE1 --> P1["Core Pass 1: L12..27<br/>Isolierter Cache [40..55]"]
    P1 -->|"s_1"| WE2["WorkspaceEntry p=2<br/>+ 4 QSA Mixers (15,19,23,27)"]
    Prel -.->|"anchor"| WE2
    WE2 --> P2["Core Pass 2: L12..27<br/>Isolierter Cache [56..71]"]
    P2 --> Coda["Coda L28..39 (1x)<br/>Cache [28..39]"]
    Coda --> MTP["4-Stream MTP Verifier<br/>(draft-block-size=3)"]
```

---

## 📊 2. Benchmark-Matrix (12 Aufgaben × 12 Konfigurationen + MTP & `xhigh`)

Alle Läufe wurden deterministisch (`temperature = 0.0`, Streaming-Messung, `APC = 0` während des Benchmarks gegen Prefix-Cache-Verzerrung) über **4 Säulen à 3 Aufgaben** getestet (alle Rohdaten in [`benchmarks/results/`](benchmarks/results/)):
- **Coding (`3`):** 2D-Grid-DP mit Coupon-Freischaltung, präemptiver CPU-Scheduler mit Bounded-Reload-Penalty, rechtsassoziativer Modulo-DSL-Parser (getestet via Subprozess-Unittests).
- **Mathe & Finanzen (`3`):** Inhomogene alternierende Rekurrenz $\pmod{10000}$, 5-Tupel-Kombinatorik unter Nachbarschaftsverbot, mehrstufige deutsche MFH-Immobilien-Steuer-/AfA-/Cashflow-Rechnung.
- **Agent Tool-Calling (`3`):** Paralleler 3-Tool-Workflow (CRM + Kalender + Entwurfs-Guardrail), verschachtelte JSON-Analytics-Filter, Multi-Turn-API-Deprecation-Recovery.
- **State-Tracking & Constraints (`3`):** 7-stufige Array-Register-VM, 5×5×5 Server/Port/Modell-Zebra-Rätsel, strikte deutsche Textgenerierung (exakt 4 Sätze, je 10–14 Wörter, Pflichtbegriffe, Buchstabenverbot `x/y`).

### Gesamtergebnisse (Hauptmatrix)

| Arm / Label | Loop-Modus | Think-Level | `thinking_budget` | Score | Genauigkeit | Code | Mathe | Tools | Logik | Ø Latenz | Decode tok/s | Ø Tokens |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`titus_t3_low`** *(Sieger)* | **T=3 (Titus)** | **`low`** | **`1536`** | **10/12** | **83,33 %** | **3/3** | 2/3 | 2/3 | **3/3** | 66,1 s *(47,9 s w/ MTP=3)* | 19,8 *(21,9 w/ MTP=3)* | 1.274 |
| **`titus_t2_low`** *(Speed-Tipp)* | **T=2 (Titus)** | `low` | `1536` | **9/12** | **75,00 %** | 2/3 | 2/3 | 2/3 | **3/3** | 51,1 s | **26,3** | 1.254 |
| **`titus_t3_high`** *(Mathe-Profil)* | **T=3 (Titus)** | **`high`** | **`2560`** | **9/12** | **75,00 %** | 1/3 | **3/3** | 2/3 | **3/3** | 82,9 s | 20,2 | 1.647 |
| `titus_t3_off` | T=3 (Titus) | `off` | — | 8/12 | 66,67 % | **3/3** | 2/3 | 2/3 | 1/3 | 43,8 s | 21,0 | 853 |
| `cold_t2_low` | T=2 (Cold) | `low` | `1536` | 8/12 | 66,67 % | 1/3 | 2/3 | 2/3 | **3/3** | 45,8 s | 26,7 | 1.130 |
| `titus_t3_low_free` | T=3 (Titus) | `low` | unbegrenzt | 8/12 | 66,67 % | 1/3 | 2/3 | 2/3 | **3/3** | 86,7 s | 20,1 | 1.690 |
| `titus_t3_cd_low` | T=3 + LoopCD (`0.15`) | `low` | `1536` | 8/12 | 66,67 % | 1/3 | 2/3 | 2/3 | **3/3** | 68,7 s | 20,2 | 1.350 |
| `stock_off` *(Baseline)* | T=1 (Stock) | `off` | — | 7/12 | 58,33 % | 2/3 | 2/3 | 2/3 | 1/3 | 28,9 s | 34,7 | 914 |
| `stock_low` | T=1 (Stock) | `low` | `1536` | 7/12 | 58,33 % | 1/3 | 2/3 | 2/3 | 2/3 | 37,8 s | 35,1 | 1.230 |
| `stock_low_free` | T=1 (Stock) | `low` | unbegrenzt | 7/12 | 58,33 % | 1/3 | 2/3 | 2/3 | 2/3 | 41,5 s | 36,1 | 1.402 |
| `stock_high` | T=1 (Stock) | `high` | `2560` | 7/12 | 58,33 % | 1/3 | 1/3 | 2/3 | **3/3** | 52,4 s | 34,1 | 1.746 |
| `titus_t2_off` | T=2 (Titus) | `off` | — | 5/12 | 41,67 % | 2/3 | 1/3 | 2/3 | 0/3 | 27,5 s | 26,8 | 673 |

### Die 5 wichtigsten Learnings für die Praxis

1. **Latente Loops schlagen reine `<think>`-Skalierung:** Stock `T=1` hing über *alle* vier getesteten Einstellungen (`off`, `low`, `low_free`, `high`) bei exakt **7/12 (58,33 %)** fest und scheiterte in 4/4 Läufen an der DP-Coupon-Aufgabe — während **7/7** Looped-Läufe (ohne LoopCD) diese Aufgabe sofort lösten.
2. **Wichtig: Qwen4 kennt kein `reasoning_effort="medium"`!** In `encoding_qwen4.py` sind ausschließlich `("xhigh", "high", "low", "off")` erlaubt (`medium` wirft einen `ValueError`).
3. **`thinking_budget` (Answer Reserve) ist Pflicht:** Ohne Budget (`titus_t3_low_free`) grübelt das Modell bei komplexem Code bis ans Token-Limit (`66,7 %`, `86,7 s`). Mit `thinking_budget=1536` schließt `mlx_vlm.server` den `<think>`-Block rechtzeitig, sodass das Modell immer sauberen Code ausgibt (**`83,3 %` bei `66,1 s`**).
4. **`xhigh` lohnt sich im Agent-Alltag nicht:** Im 4-Aufgaben-Härtetest lag `titus_t3_xhigh` bei `75,0 %` und `137,0 s` Ø Antwortzeit — doppelt so langsam wie `low`, ohne Qualitätsgewinn gegenüber `high`.
5. **Kein `LoopCD` auf 6-Bit MLX:** `LoopCD (ω=0.15)` drückte den Coding-Score auf `T=3` von `3/3` auf `1/3` (konsistent mit unabhängigen 4-Bit-MLX-Messungen von `jayyun98`).

---

## ⚡ 3. MTP Speculative Decoding & APC Prefix Caching

Auf dem 4-Säulen-Subset (`code_1`, `math_3`, `tool_1`, `logic_1`) mit `Titus T=3` (`effort=low`, `budget=1536`):

| MTP-Konfiguration | Subset-Score | Ø Wandzeit | Ø Decode tok/s | Peak Decode tok/s |
|---|---:|---:|---:|---:|
| `DRAFT_BLOCK_SIZE=0` *(kein MTP)* | 3/4 (75 %) | 58,63 s | 19,48 tok/s | 19,8 tok/s |
| `DRAFT_BLOCK_SIZE=2` | **4/4 (100 %)** | 49,54 s | 20,29 tok/s | 21,2 tok/s |
| **`DRAFT_BLOCK_SIZE=3`** *(Produktiv)* | **4/4 (100 %)** | **47,85 s (-18,4 %)** | **21,89 tok/s** | **23,9 tok/s** |

Mit aktiviertem **Automatic Prefix Caching (`APC_ENABLED=1`, 6 GB RAM-Pool)** über alle 72 Loop-Cache-Slots fällt die **Time-to-First-Token (TTFT)** bei großen Agent-Systemprompts + Tool-Schemas im Folge-Turn von **8,23 s auf 0,475 s (17,3× schneller)**.

---

## 🛠️ 4. Installation & Nachbau in 3 Minuten

### Voraussetzungen
- Apple Silicon Mac mit **64 GB+ Unified Memory** (für 6-Bit `oQ6e-mtp-ple-offload`; bei 36–48 GB RAM alternativ einen 4-Bit-Checkpoint verwenden)
- Python 3.12 Virtualenv mit `mlx-vlm >= 0.8.3` (oMLX) & `huggingface_hub`

### Schritt 1: Sidecars laden (SHA-256-geprüft) & `mlx_vlm` patchen

```bash
git clone https://github.com/meerlinconrad-ops/looped-qwen4-mlx-hermes.git
cd looped-qwen4-mlx-hermes

~/.hermes/venvs/mlx-serve/bin/python mlx_integration/install_patch.py \
  --sidecar-dir ~/models/Looped-Qwen4-35B-A3B-Sidecar
```

### Schritt 2: Produktiv-Konfiguration & Failsafe-Startskript einrichten

```bash
cp configs/qwen4_loop.env.example ~/.hermes/qwen4_loop.env
cp configs/qwen4_start.sh ~/.hermes/scripts/qwen4_start.sh
chmod +x ~/.hermes/scripts/qwen4_start.sh

# Startet Looped-Qwen4 (Titus T=3 + MTP=3 + APC=1) auf 127.0.0.1:8006
~/.hermes/scripts/qwen4_start.sh
```

Optional: [`configs/com.mtplx.qwen4.plist`](configs/com.mtplx.qwen4.plist) nach `~/Library/LaunchAgents/` kopieren (`YOUR_USER` ersetzen) und per `launchctl load ~/Library/LaunchAgents/com.mtplx.qwen4.plist` als 5-Minuten-Watchdog aktivieren.

### Schritt 3: Hermes Agent Profile übernehmen

Die drei abgestimmten Provider-Profile aus [`configs/hermes_providers.yaml`](configs/hermes_providers.yaml) in `~/.hermes/config.yaml` eintragen:
- **`rapid-mlx` (Default):** `Titus T=3` + `low` + `thinking_budget: 1536` (83,3 % Allround-Champion)
- **`rapid-mlx-think`:** `Titus T=3` + `high` + `thinking_budget: 3072` (100 % Mathe / tiefe Architektur)
- **`rapid-mlx-fast`:** `Titus T=3` + `off` (0 Think-Tokens für Sofortantworten)

### Eigene Benchmarks reproduzieren

```bash
# 1. Selbsttest aller 12 Referenz-Solver & Grader
python3 benchmarks/benchmark_suite.py --self-check

# 2. Einzelnen Arm gegen laufenden Server auf :8006 fahren
~/.hermes/venvs/mlx-serve/bin/python benchmarks/benchmark_suite.py \
  --label my_t3_low --effort low --thinking-budget 1536
```

---

## 🧪 5. Phase 2 — Fused Metal-Kernel & APC-Failsafe (07.12.2026)

Aufbauend auf dem Loop-Setup aus Phase 1 wurden die heißen Pfade des Qwen4-Forward-Passes gefused und die APC-Prefill-Admission abgesichert. Alle Kernel-Änderungen sind **bit-exakt** zur Stock-Implementierung (kein Qualitätsverlust), die Geschwindigkeitsgewinne sind gemessen auf dem M1 Max:

### Fused Metal-Kernel (`mlx_integration/fast_kernels.py`)

| Kernel | Messung (Stock → fused) | Speedup | Bit-exakt |
|---|---|---:|---|
| PLE Conv1d (`rows=4`) | 0.831 ms → 0.240 ms | **3.46×** | ✅ |
| PLE Conv1d (`rows=2048`) | 13.634 ms → 0.548 ms | **24.87×** | ✅ |
| `norm_qk` + `gnorm` + `unorm` (`seq=1`) | 4.07 ms → 2.23 ms | **1.83×** | ✅ (max diff 0.0) |
| `norm_qk` + `gnorm` + `unorm` (`seq=4`) | 4.38 ms → 2.44 ms | **1.80×** | ✅ |
| `norm_qk` + `gnorm` + `unorm` (`seq=2048`) | 18.05 ms → 8.16 ms | **2.21×** | ✅ |

Zusätzlich: `@mx.compile`-basierte RMS-Norm/Gated-RMS-Norm, gefusede Hyper-Connection mit deferred Injection (`write`/`defer_write`) und `mx.async_eval`-Eager-Dispatch alle 4 Layer-Schritte.

### APC-Failsafe (`mlx_integration/ar_apc_failsafe.patch`)

Zwei Änderungen in `mlx_vlm/generate/ar.py`, die den beobachteten `APCAdmissionError` bei langen Prompts (100k+ Token) beseitigen:

1. **Prefix-bewusste Admission:** Der Warm-Prefix wird jetzt **vor** `prepare_prefill` aufgelöst und als `prefix_lengths` übergeben — `_make_room` evictet damit nicht mehr genau den Checkpoint, den die Anfrage gleich treffen will.
2. **Cold-Prefill-Fallback statt Fehler:** Kann der APC-Budget eine Solo-Anfrage nicht fassen, wird eine ungecachte Cold-Prefill-Ausführung gestartet (mit `mx.clear_cache()`), statt die Anfrage mit `APCAdmissionError` abzubrechen. Gleiches gilt für einen fehlgeschlagenen Warm-Cache-Merge.

### Wächter-Härtung (`configs/qwen4_start.sh` + `ai-stack-waechter.sh`)

- Health-Timeout 15 s statt 5 s (keine Fehlalarme während großer 2048-Token-Prefill-Chunks)
- 3-Strike-Fehlzähler vor `launchctl kickstart`, Fallback auf `qwen4_start.sh`
- Akzeptiert `{"status":"healthy"}`, `preload_in_progress` und llama-server-Formate
- Log-Rotation ab 50 MB, RAM-Vorprüfung (≥ 32 GB frei) vor dem Start

### Produktiv-Konfiguration (`configs/qwen4_loop.env.example`)

`QWEN4_LOOP_MODE=titus_t3` · `APC_MEMORY_MAX_GB=4.5` · `APC_MEMORY_RESERVE_GB=1.5` · `APC_CHECKPOINT_INTERVAL_TOKENS=4096` · `APC_CHECKPOINT_ENTRIES=2` · `DRAFT_BLOCK_SIZE=3` · `SERVER_THINKING_BUDGET=2048`

> **Status:** Kernel-Bit-Exaktheit und Patch-Applikation sind verifiziert; die End-to-End-Abnahme (Benchmark gegen den laufenden Server) läuft nach dem Neustart.

---

## 🚀 6. Phase 3 — Kapitsa + `nace-ai/Qwen4-35B-A3B-MLX-4bit` (10.12.2026)

Für maximalen Durchsatz auf dem **M1 Max (64 GB)** wurde zusätzlich der Wechsel auf **Kapitsa (`v0.2.43`)** mit **`nace-ai/Qwen4-35B-A3B-MLX-4bit`** (`--profile fast`, `--spec 1`, `--slots 4`, `--context 256k`, SSD-Prefix-Cache + Neural-Engine-Prefill) gegen `mlx_vlm.server` (`0.8.3`) gemessen:

### Einzel- & Parallel-Benchmarks (M1 Max 64 GB, `250` Tokens)

| Engine & Checkpoint | Setup | Code (Decode) | Deutsch (Decode) | Parallel (2× / 4×) |
|---|---|---:|---:|---:|
| `mlx_vlm` · `oQ6e-mtp-ple-offload` | `titus_t3` + MTP `bs=3` | — | 12,2 tok/s *(Wall)* | 18,8 tok/s *(2×)* |
| `mlx_vlm` · `oQ6e-mtp-ple-offload` | `loop=off` + MTP `bs=3` | — | 15,6 tok/s *(Wall)* | 31,1 tok/s *(2×)* |
| `mlx_vlm` · `unsloth/Qwen4-35B-A3B-MLX-4bit` | `loop=off` + MTP `bs=3` | 38,1 tok/s | 27,1 tok/s | 34,9 tok/s *(2×)* |
| `mlx_vlm` · `unsloth/Qwen4-35B-A3B-MLX-4bit` | `loop=off` + `no-mtp` | 36,5 tok/s | 37,3 tok/s | 35,7 tok/s *(2×)* |
| `kapitsa` · `nace-ai/Qwen4-35B-A3B-MLX-4bit` | `--profile fast --spec 2` | 54,1 tok/s | 42,6 tok/s | 35,1 / 38,4 tok/s |
| `kapitsa` · `nace-ai/Qwen4-35B-A3B-MLX-4bit` | `--profile fast --spec 0` | 58,3 tok/s | 51,5 tok/s | — |
| **`kapitsa` · `nace-ai/Qwen4-35B-A3B-MLX-4bit`** *(Produktiv)* | **`--profile fast --spec 1`** | **64,0 tok/s** *(62,8 Wall)* | **54,1 tok/s** *(52,9 Wall)* | **35,1 / 38,4 tok/s** |

### 12-Aufgaben-Suite (`kapitsa_4bit_spec1_low`)

Vollständiger Lauf über [`benchmarks/benchmark_suite.py`](benchmarks/benchmark_suite.py) (`--effort low --thinking-budget 1536`, Rohdaten in [`benchmarks/results/kapitsa_4bit_spec1_low.json`](benchmarks/results/kapitsa_4bit_spec1_low.json)):

- **Score:** **7/12 (58,33 %)** (`Code 2/3`, `Mathe 2/3`, `Tools 1/3`, `Logik 2/3`) — exakt auf Niveau von `stock_low` (`oQ6e` 6-Bit: 7/12).
- **Ø Latenz:** **25,32 s** pro Aufgabe (**-33 %** gegenüber `stock_low` 37,8 s und **2,6× schneller** als `titus_t3_low` 66,1 s).
- **Ø Durchsatz (Wall inkl. TTFT):** **48,31 tok/s** (Einzelaufgaben bis **56,2 tok/s** Wall, TTFT **0,43–0,85 s**).
- **Key Takeaway:** `--spec 1` (1 MTP-Draft-Token pro Schritt) schlägt sowohl `--spec 0` als auch `--spec 2/3`, weil hohe Akzeptanzraten auf dem 1. Draft-Token ohne Verifikations-Overhead bei Fehlspekulationen mitgenommen werden. Produktives Startskript: [`configs/kapitsa_start.sh`](configs/kapitsa_start.sh) · Architektur- & Notfall-Handbuch: [`docs/FAILSAFE_RUNBOOK.md`](docs/FAILSAFE_RUNBOOK.md).

---

## 🙏 Credits & Referenzen

- **Base Model:** [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) & [oMLX](https://github.com/jundot/omlx) (`oQ6e-mtp` Quantisierung & PLE SSD-Offload)
- **Pure-Recurrence Looped-Qwen4 Sidecars (`T=2` / `T=3`):** Jason Titus ([`sliderforthewin/Looped-Qwen4-35B-A3B`](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B) · [`jasontitus/loopedqwen-next`](https://github.com/jasontitus/loopedqwen-next), MIT)
- **Cold `T=2` & Short-Budget Inspiration:** [`jayyun98/Looped-Qwen4-35B-A3B-MLX`](https://huggingface.co/jayyun98/Looped-Qwen4-35B-A3B-MLX)
- **Agent Framework:** [Hermes Agent](https://github.com/NousResearch/hermes-agent) by Nous Research

## 📄 Lizenz

MIT — siehe [LICENSE](LICENSE).
