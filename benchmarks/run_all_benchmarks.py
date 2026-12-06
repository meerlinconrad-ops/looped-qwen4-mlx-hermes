#!/usr/bin/env python3
"""Master automated benchmark orchestrator across Loop Modes, Think Levels, Thinking Budgets, and MTP."""

from __future__ import annotations

import json
import subprocess
import time
import urllib.request
from pathlib import Path

SCRATCH = Path("./benchmarks")
RESULTS_DIR = SCRATCH / "results"
RUNTIME_JSON = SCRATCH / "runtime_loop.json"
SUITE_PY = SCRATCH / "benchmark_suite.py"
PYTHON = str(Path.home() / ".hermes/venvs/mlx-serve/bin/python")
START_SH = Path.home() / ".hermes" / "scripts" / "qwen4_start.sh"
LOOP_ENV = Path.home() / ".hermes" / "qwen4_loop.env"


def server_healthy() -> bool:
    try:
        with urllib.request.urlopen("http://127.0.0.1:8006/health", timeout=3) as r:
            d = json.loads(r.read().decode())
            return bool(d.get("model_ready"))
    except Exception:
        return False


def ensure_server(base_mode: str, draft_block_size: int = 2, apc_enabled: int = 0) -> float:
    desired_env = (
        f"QWEN4_LOOP_MODE={base_mode}\n"
        f"APC_ENABLED_VAL={apc_enabled}\n"
        f"DRAFT_BLOCK_SIZE={draft_block_size}\n"
        f"QWEN4_LOOP_RUNTIME_FILE={RUNTIME_JSON}\n"
    )
    if LOOP_ENV.exists() and LOOP_ENV.read_text(encoding="utf-8") == desired_env and server_healthy():
        print(f"\n=== Server already running desired config: base_mode={base_mode}, mtp={draft_block_size}, apc={apc_enabled} ===", flush=True)
        return 0.0

    print(f"\n=== Restarting mlx_vlm.server: base_mode={base_mode}, mtp={draft_block_size}, apc={apc_enabled} ===", flush=True)
    LOOP_ENV.write_text(desired_env, encoding="utf-8")
    RUNTIME_JSON.write_text(
        json.dumps({"mode": base_mode, "omega": 0.15 if base_mode == "titus_t3_cd" else 0.0}),
        encoding="utf-8",
    )
    subprocess.run(["pkill", "-f", r"mlx_vlm\.server"], check=False)
    time.sleep(2.5)
    t0 = time.perf_counter()
    res = subprocess.run(["/bin/bash", str(START_SH)], capture_output=True, text=True)
    dt = round(time.perf_counter() - t0, 2)
    if res.returncode != 0:
        raise RuntimeError(f"qwen4_start.sh failed rc={res.returncode}: {res.stdout} {res.stderr}")
    print(f"=== Server ready in {dt}s ===", flush=True)
    return dt


def set_runtime_submode(mode: str, omega: float = 0.0) -> None:
    RUNTIME_JSON.write_text(json.dumps({"mode": mode, "omega": omega}), encoding="utf-8")
    time.sleep(0.2)


def run_arm(label: str, effort: str, thinking_budget: int | None = None, only: str = "") -> dict:
    out_file = RESULTS_DIR / f"{label}.json"
    expected_n = len([x for x in only.split(",") if x.strip()]) if only else 12
    if out_file.exists():
        data = json.loads(out_file.read_text(encoding="utf-8"))
        if data.get("total") == expected_n:
            print(f"[SKIP cached] {label}: {data['passed']}/{data['total']} ({data['accuracy_pct']}%)", flush=True)
            return data

    print(f"\n>>> RUNNING ARM: {label} (effort={effort}, budget={thinking_budget}) <<<", flush=True)
    cmd = [PYTHON, str(SUITE_PY), "--label", label, "--effort", effort, "--out", str(out_file)]
    if thinking_budget is not None:
        cmd.extend(["--thinking-budget", str(thinking_budget)])
    if only:
        cmd.extend(["--only", only])
    subprocess.run(cmd, check=True)
    return json.loads(out_file.read_text(encoding="utf-8"))


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summaries = []

    # ------------------------------------------------------------------
    # PHASE 1: T=3 Family (72 cache slots)
    # ------------------------------------------------------------------
    ensure_server("titus_t3", draft_block_size=2, apc_enabled=0)

    set_runtime_submode("titus_t3", 0.0)
    summaries.append(run_arm("titus_t3_off", "off"))
    summaries.append(run_arm("titus_t3_low", "low", thinking_budget=1536))
    summaries.append(run_arm("titus_t3_low_free", "low", thinking_budget=None))
    summaries.append(run_arm("titus_t3_high", "high", thinking_budget=2560))

    set_runtime_submode("titus_t3_cd", 0.15)
    summaries.append(run_arm("titus_t3_cd_low", "low", thinking_budget=1536))

    # ------------------------------------------------------------------
    # PHASE 2: T=1 Stock Baseline (40 cache slots) — run next to guarantee full baseline comparison!
    # ------------------------------------------------------------------
    ensure_server("off", draft_block_size=2, apc_enabled=0)

    set_runtime_submode("off", 0.0)
    summaries.append(run_arm("stock_off", "off"))
    summaries.append(run_arm("stock_low", "low", thinking_budget=1536))
    summaries.append(run_arm("stock_low_free", "low", thinking_budget=None))
    summaries.append(run_arm("stock_high", "high", thinking_budget=2560))

    # ------------------------------------------------------------------
    # PHASE 3: T=2 Family (56 cache slots) — Titus T=2 vs Cold T=2
    # ------------------------------------------------------------------
    ensure_server("titus_t2", draft_block_size=2, apc_enabled=0)

    set_runtime_submode("titus_t2", 0.0)
    summaries.append(run_arm("titus_t2_off", "off"))
    summaries.append(run_arm("titus_t2_low", "low", thinking_budget=1536))

    set_runtime_submode("cold_t2", 0.0)
    summaries.append(run_arm("cold_t2_low", "low", thinking_budget=1536))

    # ------------------------------------------------------------------
    # PHASE 4: xhigh Deep-Dive + MTP Draft Block Size Sweep on T=3
    # ------------------------------------------------------------------
    xhigh_subset = "code_2_preempt_sim,math_2_combinatorics,tool_1_parallel_crm_cal_draft,logic_3_german_constrained"
    ensure_server("titus_t3", draft_block_size=2, apc_enabled=0)
    set_runtime_submode("titus_t3", 0.0)
    xhigh_res = run_arm("titus_t3_xhigh_sub", "xhigh", thinking_budget=3584, only=xhigh_subset)

    speed_subset = "code_1_dp_coupons,math_3_mfh_cashflow,tool_1_parallel_crm_cal_draft,logic_1_array_vm"
    mtp_summaries = []
    for mtp_bs in (0, 3):
        ensure_server("titus_t3", draft_block_size=mtp_bs, apc_enabled=0)
        set_runtime_submode("titus_t3", 0.0)
        mtp_summaries.append(run_arm(f"mtp_speed_t3_bs{mtp_bs}_low", "low", thinking_budget=1536, only=speed_subset))

    master_out = RESULTS_DIR / "master_summary.json"
    master_out.write_text(
        json.dumps(
            {"main_matrix": summaries, "xhigh_sub": xhigh_res, "mtp_sweep": mtp_summaries},
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print("\n================ ALL BENCHMARKS COMPLETE ================", flush=True)
    for s in summaries:
        print(
            f"  {s['label']:22s} | {s['passed']:2d}/{s['total']:2d} ({s['accuracy_pct']:6.2f}%) | "
            f"mean {s['mean_latency_s']:6.2f}s | TTFT {s['mean_ttft_s']:5.3f}s | "
            f"{s['mean_tok_s']:5.1f} tok/s (dec {s['mean_decode_tok_s']:5.1f}) | {s['pillar_scores']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
