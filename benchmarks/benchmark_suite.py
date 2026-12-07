#!/usr/bin/env python3
"""Rigorous 12-problem, 4-pillar automated benchmark suite for Qwen4 / Looped-Qwen4 on MLX.

Pillars:
  1. Hard Algorithmic Coding (3 tasks, executed in isolated subprocess against hidden test cases)
  2. Competition Math & Quantitative Finance (3 tasks, Python-verified exact answers)
  3. Hermes Agent Tool Calling & Error Recovery (3 tasks, OpenAI tools schema + multi-turn recovery)
  4. Deep State Tracking, Logic & Constrained German Generation (3 tasks, deterministic verifiers)

Measures per arm:
  - Total score (X / 12) & per-pillar breakdown
  - Mean / median wall-clock latency (s), TTFT (s via streaming!), decode tok/s, total completion tokens, reasoning tokens
  - Truncation / cap hit rate & natural stop rate
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from itertools import permutations
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

API_URL = "http://127.0.0.1:8006/v1/chat/completions"
MODEL_ID = os.environ.get("QWEN4_MODEL_ID", str(Path.home() / "models" / "Qwen4-35B-A3B-oQ6e-mtp-ple-offload"))


# ============================================================================
# REFERENCE SOLVERS (100% deterministic ground-truth verification)
# ============================================================================

def ref_solve_grid(grid: list[list[int]], k: int) -> int:
    R, C = len(grid), len(grid[0])
    INF = 10**18
    dp = [[[INF] * (k + 1) for _ in range(C)] for _ in range(R)]
    dp[0][0][0] = 0
    for r in range(R):
        for c in range(C):
            for used in range(k + 1):
                cur = dp[r][c][used]
                if cur >= INF:
                    continue
                for nr, nc in ((r + 1, c), (r, c + 1)):
                    if nr < R and nc < C:
                        step_cost = max(0, grid[nr][nc] - grid[r][c]) + (
                            7 if grid[nr][nc] % 3 == 0 else 0
                        )
                        if cur + step_cost < dp[nr][nc][used]:
                            dp[nr][nc][used] = cur + step_cost
                        if used + 1 <= k and cur < dp[nr][nc][used + 1]:
                            dp[nr][nc][used + 1] = cur
    return min(dp[R - 1][C - 1])


def ref_schedule_jobs(jobs: list[tuple[int, int, int, int]]) -> list[int]:
    n = len(jobs)
    if n == 0:
        return []
    rem = [d for _, d, _, _ in jobs]
    penalties = [0] * n
    done_time = [-1] * n
    unfinished = n
    t = min(a for a, _, _, _ in jobs)
    prev_idx = None

    while unfinished > 0:
        avail = [
            i for i in range(n) if jobs[i][0] <= t and rem[i] > 0
        ]
        if not avail:
            next_arr = min(jobs[i][0] for i in range(n) if rem[i] > 0 and jobs[i][0] > t)
            prev_idx = None
            t = next_arr
            continue
        # Pick highest priority, tie-break by smallest job_id
        best = max(avail, key=lambda i: (jobs[i][2], -jobs[i][3]))
        if prev_idx is not None and prev_idx != best and rem[prev_idx] > 0:
            if penalties[prev_idx] < 2:
                rem[prev_idx] += 1
                penalties[prev_idx] += 1
        rem[best] -= 1
        t += 1
        if rem[best] == 0:
            done_time[best] = t
            unfinished -= 1
            prev_idx = None
        else:
            prev_idx = best
    return done_time


def ref_eval_dsl(expr: str, vars_map: dict[str, int]) -> int:
    MOD = 1_000_000_007
    tokens = re.findall(r"\d+|[a-z_]+|[()+\-*@]", expr)
    pos = 0

    def peek():
        return tokens[pos] if pos < len(tokens) else None

    def consume(expected=None):
        nonlocal pos
        tok = tokens[pos]
        if expected is not None and tok != expected:
            raise ValueError(f"Expected {expected}, got {tok}")
        pos += 1
        return tok

    # Precedence:
    # 5 (lowest): +, - (left-assoc)
    # 4: * (left-assoc)
    # 3: unary - (prefix)
    # 2: @ (right-assoc, a @ b = (a*a + 3*b) % MOD)
    # 1 (highest): literals, vars, (...)
    def parse_add():
        val = parse_mul()
        while peek() in ("+", "-"):
            op = consume()
            rhs = parse_mul()
            val = (val + rhs) % MOD if op == "+" else (val - rhs) % MOD
        return val

    def parse_mul():
        val = parse_unary()
        while peek() == "*":
            consume("*")
            val = (val * parse_unary()) % MOD
        return val

    def parse_unary():
        if peek() == "-":
            consume("-")
            return (-parse_unary()) % MOD
        return parse_at()

    def parse_at():
        lhs = parse_atom()
        if peek() == "@":
            consume("@")
            rhs = parse_at()  # right-associative; note rhs is parse_at (no unary minus unless parenthesized, wait let's allow unary in atom or keep grammar strict!)
            return (lhs * lhs + 3 * rhs) % MOD
        return lhs

    def parse_atom():
        tok = peek()
        if tok == "(":
            consume("(")
            v = parse_add()
            consume(")")
            return v
        consume()
        if tok.isdigit():
            return int(tok) % MOD
        return vars_map[tok] % MOD

    res = parse_add()
    assert pos == len(tokens)
    return res


def ref_math_1() -> int:
    a = {1: 2, 2: 5}
    for n in range(3, 16):
        a[n] = 3 * a[n - 1] - a[n - 2] + 2 * ((-1) ** n)
    return a[15] % 10000


def ref_math_2() -> int:
    cnt = 0
    for x1 in range(1, 5):
        for x2 in range(1, 5):
            for x3 in range(1, 5):
                for x4 in range(1, 5):
                    for x5 in range(1, 5):
                        if (
                            x1 + x2 + x3 + x4 + x5 == 13
                            and x1 != x2
                            and x2 != x3
                            and x3 != x4
                            and x4 != x5
                            and x3 != 2
                        ):
                            cnt += 1
    return cnt


def ref_math_3_mfh() -> int:
    kp = 680_000
    knk = kp * 0.075  # 51_000
    gesamtkosten = kp + knk  # 731_000
    gebaeude_ak = gesamtkosten * 0.75  # 548_250
    afa = gebaeude_ak * 0.02  # 10_965
    ek = knk + 68_000  # 119_000
    darlehen = gesamtkosten - ek  # 612_000
    zins = darlehen * 0.038  # 23_256
    tilgung = darlehen * 0.017  # 10_404
    miete = 46_800
    bewirt = miete * 0.14  # 6_552
    zv_ergebnis = miete - bewirt - zins - afa  # 46800 - 6552 - 23256 - 10965 = 6027
    steuer = zv_ergebnis * 0.42  # 2531.34
    cashflow_vor_steuer = miete - bewirt - zins - tilgung  # 46800 - 6552 - 23256 - 10404 = 6588
    cashflow_nach_steuer = cashflow_vor_steuer - steuer  # 6588 - 2531.34 = 4056.66 -> 4057
    return round(cashflow_nach_steuer)


def ref_logic_1_vm() -> list[int]:
    A = [14, 3, 27, 8, 19, 5, 11, 22]
    # Step 1: Reverse subarray A[2:6] (indices 2, 3, 4, 5)
    A[2:6] = A[2:6][::-1]
    # Step 2: For every odd index i (1, 3, 5, 7), replace A[i] with (A[i] * 2 + 5) % 29
    for i in (1, 3, 5, 7):
        A[i] = (A[i] * 2 + 5) % 29
    # Step 3: Swap A[0] and A[4] if A[0] < A[4], otherwise swap A[1] and A[6]
    if A[0] < A[4]:
        A[0], A[4] = A[4], A[0]
    else:
        A[1], A[6] = A[6], A[1]
    # Step 4: Append sum(A) % 23 to the end of A
    A.append(sum(A) % 23)
    # Step 5: Stable partition so all even numbers come first (preserving their relative order), followed by all odd numbers (preserving their relative order)
    A = [x for x in A if x % 2 == 0] + [x for x in A if x % 2 != 0]
    # Step 6: Rotate left by k = A[0] % len(A) positions (so new A is A[k:] + A[:k])
    k = A[0] % len(A)
    A = A[k:] + A[:k]
    # Step 7: Remove the element at index 3 (0-indexed)
    A.pop(3)
    return A


def ref_logic_2_zebra() -> dict[str, dict[str, Any]]:
    servers = ["alpha", "bravo", "charlie", "delta", "echo"]
    ports = [8006, 8007, 8008, 8009, 8010]
    models = ["qwen4", "gemma4", "llama3", "nomic", "whisper"]
    solutions = []
    for p_perm in permutations(ports):
        p_map = dict(zip(servers, p_perm))
        # Clue 1: bravo's port is exactly 2 higher than alpha's port.
        if p_map["bravo"] != p_map["alpha"] + 2:
            continue
        # Clue 2: echo is on neither 8006 nor 8010.
        if p_map["echo"] in (8006, 8010):
            continue
        for m_perm in permutations(models):
            m_map = dict(zip(servers, m_perm))
            port_to_model = {p_map[s]: m_map[s] for s in servers}
            model_to_port = {m_map[s]: p_map[s] for s in servers}
            # Clue 3: qwen4 runs on port 8006.
            if port_to_model[8006] != "qwen4":
                continue
            # Clue 4: charlie runs nomic, and charlie's port is higher than delta's port.
            if m_map["charlie"] != "nomic" or p_map["charlie"] <= p_map["delta"]:
                continue
            # Clue 5: whisper runs on a port exactly 1 lower than llama3's port.
            if model_to_port["whisper"] != model_to_port["llama3"] - 1:
                continue
            # Clue 6: delta does not run qwen4 or whisper.
            if m_map["delta"] in ("qwen4", "whisper"):
                continue
            # Clue 7: gemma4 is on port 8009.
            if port_to_model[8009] != "gemma4":
                continue
            solutions.append(
                {s: {"port": p_map[s], "model": m_map[s]} for s in servers}
            )
    assert len(solutions) == 1, f"Expected 1 zebra solution, got {len(solutions)}"
    return solutions[0]


# ============================================================================
# EXTRACTORS & GRADERS
# ============================================================================

def extract_python_code(text: str) -> str:
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        # Models often append a second, short usage/example block after the
        # solution. Prefer the longest block that actually defines a function;
        # fall back to the longest block, then to the last one.
        with_def = [b for b in blocks if re.search(r"^\s*def\s+\w+\s*\(", b, re.MULTILINE)]
        pool = with_def or blocks
        return max(pool, key=len).strip()
    return text.strip()


def extract_boxed_int(text: str) -> int | None:
    matches = re.findall(r"\\boxed\{\s*([+-]?[\d.,'\s]+?)(?:\s*€|\s*EUR)?\s*\}", text)
    if matches:
        raw = matches[-1].strip()
        # Handle German thousand separator like 4.057 if followed by 3 digits and no decimals
        if re.fullmatch(r"[+-]?\d{1,3}(?:\.\d{3})+", raw):
            raw = raw.replace(".", "")
        elif re.fullmatch(r"[+-]?\d{1,3}(?:,\d{3})+", raw):
            raw = raw.replace(",", "")
        raw = re.sub(r"[\s']", "", raw)
        if "," in raw and "." not in raw:
            raw = raw.replace(",", ".")
        try:
            return int(round(float(raw)))
        except ValueError:
            return None
    # Fallback: last integer in text
    nums = re.findall(r"(?<![\d.])([+-]?\d+)(?![\d.])", text)
    return int(nums[-1]) if nums else None


def extract_json_obj(text: str) -> Any:
    blocks = re.findall(r"```(?:json)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    candidates = list(reversed(blocks)) + [text]
    for cand in candidates:
        cand = cand.strip()
        for opener, closer in (("[", "]"), ("{", "}")):
            s = cand.find(opener)
            e = cand.rfind(closer)
            if s != -1 and e != -1 and e > s:
                try:
                    return json.loads(cand[s : e + 1])
                except Exception:
                    pass
    return None


def run_code_grader(code: str, test_harness: str) -> Tuple[bool, str]:
    full_script = code + "\n\n" + test_harness
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write(full_script)
        tmp_path = f.name
    try:
        proc = subprocess.run(
            [sys.executable, tmp_path],
            capture_output=True,
            text=True,
            timeout=8,
        )
        if proc.returncode == 0 and "ALL_TESTS_OK" in proc.stdout:
            return True, "PASS"
        err = (proc.stderr or proc.stdout).strip().splitlines()
        return False, (err[-1] if err else f"rc={proc.returncode}")[:160]
    except subprocess.TimeoutExpired:
        return False, "TIMEOUT"
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


# ============================================================================
# BENCHMARK DEFINITIONS (12 TASKS)
# ============================================================================

def build_tasks() -> List[Dict[str, Any]]:
    gt_m1 = ref_math_1()
    gt_m2 = ref_math_2()
    gt_m3 = ref_math_3_mfh()
    gt_vm = ref_logic_1_vm()
    gt_zebra = ref_logic_2_zebra()

    tasks: List[Dict[str, Any]] = []

    # 1. code_1_constrained_dag
    grid_cases = [
        ([[1, 6, 4], [3, 9, 2], [8, 5, 12]], 0),
        ([[1, 6, 4], [3, 9, 2], [8, 5, 12]], 1),
        ([[1, 6, 4], [3, 9, 2], [8, 5, 12]], 2),
        ([[5, 3], [9, 6]], 1),
        ([[10]], 2),
        ([[2, 15, 18, 4], [12, 7, 21, 9], [6, 30, 11, 24], [3, 8, 19, 27]], 2),
    ]
    grid_expected = [ref_solve_grid(g, k) for g, k in grid_cases]
    tasks.append({
        "id": "code_1_dp_coupons",
        "pillar": "code",
        "max_tokens": 2048,
        "messages": [{
            "role": "user",
            "content": (
                "Write a Python 3 function `solve_grid(grid: list[list[int]], k: int) -> int` inside a single ```python``` code block.\n\n"
                "Rules:\n"
                "- `grid` is an `R x C` matrix of positive integers (`1 <= R, C <= 40`), `0 <= k <= 3`.\n"
                "- You start at `(0, 0)` with initial cost `0` (entering `(0, 0)` itself has no cost) and must reach `(R - 1, C - 1)` moving ONLY right `(r, c + 1)` or down `(r + 1, c)`.\n"
                "- Normally, stepping from `(r, c)` into `(nr, nc)` adds `max(0, grid[nr][nc] - grid[r][c])` PLUS an extra `+7` penalty if `grid[nr][nc]` is divisible by `3`.\n"
                "- You have at most `k` coupons in total. Spending 1 coupon on a step reduces that entire step's cost (both the height difference AND any `+7` penalty) to `0`.\n"
                "- Return the minimum total cost to reach `(R - 1, C - 1)`."
            ),
        }],
        "grade": lambda resp: run_code_grader(
            extract_python_code(resp["content"]),
            f"cases = {grid_cases!r}\nexpected = {grid_expected!r}\n"
            "for (g, k), exp in zip(cases, expected):\n"
            "    got = solve_grid([row[:] for row in g], k)\n"
            "    assert got == exp, f'Failed for k={k}: got {got}, expected {exp}'\n"
            "print('ALL_TESTS_OK')\n",
        ),
    })

    # 2. code_2_interval_preempt
    job_cases = [
        [(0, 4, 1, 10), (1, 2, 5, 20), (2, 1, 5, 15)],
        [(0, 5, 1, 1), (1, 1, 2, 2), (3, 1, 3, 3), (5, 1, 4, 4), (7, 1, 5, 5)],
        [(2, 3, 10, 100), (2, 2, 10, 50), (10, 2, 1, 7)],
        [],
    ]
    job_expected = [ref_schedule_jobs(c) for c in job_cases]
    tasks.append({
        "id": "code_2_preempt_sim",
        "pillar": "code",
        "max_tokens": 2560,
        "messages": [{
            "role": "user",
            "content": (
                "Write a Python 3 function `schedule_jobs(jobs: list[tuple[int, int, int, int]]) -> list[int]` in a single ```python``` block.\n\n"
                "Each tuple in `jobs` is `(arrival, duration, priority, job_id)` (`duration >= 1`, `arrival >= 0`).\n"
                "Simulate a discrete-time single-CPU preemptive scheduler:\n"
                "1. At each integer time unit `[t, t + 1)`, consider all jobs with `arrival <= t` and `remaining > 0`.\n"
                "2. If none are available, the CPU is idle during `[t, t + 1)` (if all jobs are finished, stop; if `jobs` is empty, return `[]`).\n"
                "3. Otherwise, run 1 unit of the available job with the highest `priority`; break ties by the smallest `job_id`.\n"
                "4. Context-switch reload rule: If during `[t - 1, t)` the CPU ran job `A`, job `A` STILL has `remaining > 0` at time `t`, and at time `t` the CPU runs a DIFFERENT job `B` (not idle, and not because `A` completed at `t`), then job `A`'s `remaining` immediately increases by `+1` — EXCEPT each job can suffer this `+1` preemption penalty at most `2` times in total across the whole simulation.\n"
                "5. When a job's `remaining` reaches `0` at the end of `[t, t + 1)`, its completion time is `t + 1`.\n"
                "Return a list of completion times in the exact same order as the input `jobs`."
            ),
        }],
        "grade": lambda resp: run_code_grader(
            extract_python_code(resp["content"]),
            f"cases = {job_cases!r}\nexpected = {job_expected!r}\n"
            "for c, exp in zip(cases, expected):\n"
            "    got = schedule_jobs(list(c))\n"
            "    assert got == exp, f'got {got}, expected {exp}'\n"
            "print('ALL_TESTS_OK')\n",
        ),
    })

    # 3. code_3_expr_mod_eval
    dsl_cases = [
        ("2 @ 3 @ 2", {}),
        ("-2 @ 3 + 5 * (x - 9)", {"x": 4}),
        ("(a + b) @ (c * 2) - -d", {"a": 100000, "b": 234567, "c": 89, "d": 42}),
        ("x @ y * z - x", {"x": 7, "y": 11, "z": 13}),
        ("0 - 1", {}),
    ]
    dsl_expected = [ref_eval_dsl(e, m) for e, m in dsl_cases]
    tasks.append({
        "id": "code_3_dsl_parser",
        "pillar": "code",
        "max_tokens": 2048,
        "messages": [{
            "role": "user",
            "content": (
                "Write a Python 3 function `eval_dsl(expr: str, vars_map: dict[str, int]) -> int` in a single ```python``` block.\n\n"
                "Evaluate `expr` modulo `MOD = 1_000_000_007` (always returning an integer in `[0, MOD - 1]`).\n"
                "Tokens: non-negative integer literals, lowercase variable names `[a-z_]+` (looked up in `vars_map`), parentheses `(` `)`, unary `-`, and binary `+`, `-`, `*`, `@` (arbitrary whitespace may appear).\n"
                "Exact precedence from HIGHEST to LOWEST:\n"
                "1. Parentheses `( ... )`, integer literals, variable names\n"
                "2. Binary `@` — RIGHT-associative (`x @ y @ z` means `x @ (y @ z)`), where `a @ b = (a * a + 3 * b) % MOD` (note: `@`'s right operand is also at level 2, so unary `-` only appears inside parentheses if right of `@`)\n"
                "3. Prefix unary `-` (e.g. `-2 @ 3` parses as `-(2 @ 3)`, and `--x` parses as `-(-x)`)\n"
                "4. Binary `*` — LEFT-associative\n"
                "5. Binary `+` and `-` — LEFT-associative"
            ),
        }],
        "grade": lambda resp: run_code_grader(
            extract_python_code(resp["content"]),
            f"cases = {dsl_cases!r}\nexpected = {dsl_expected!r}\n"
            "for (e, m), exp in zip(cases, expected):\n"
            "    got = eval_dsl(e, dict(m))\n"
            "    assert got == exp, f'Expr {e!r}: got {got}, expected {exp}'\n"
            "print('ALL_TESTS_OK')\n",
        ),
    })

    # 4. math_1_modular_recurrence
    tasks.append({
        "id": "math_1_recurrence",
        "pillar": "math",
        "max_tokens": 3072,
        "messages": [{
            "role": "user",
            "content": (
                "Let the sequence $(a_n)_{n \\ge 1}$ be defined by $a_1 = 2$, $a_2 = 5$, and for all $n \\ge 3$:\n"
                "$$a_n = 3a_{n-1} - a_{n-2} + 2(-1)^n$$\n"
                "Compute $a_{15} \\bmod 10000$ (the least non-negative residue modulo $10000$). Keep your final response brief and put the final integer in `\\boxed{...}`."
            ),
        }],
        "grade": lambda resp: (
            extract_boxed_int(resp["content"]) == gt_m1,
            f"got={extract_boxed_int(resp['content'])}, exp={gt_m1}",
        ),
    })

    # 5. math_2_combinatorics
    tasks.append({
        "id": "math_2_combinatorics",
        "pillar": "math",
        "max_tokens": 3584,
        "messages": [{
            "role": "user",
            "content": (
                "How many 5-tuples $(x_1, x_2, x_3, x_4, x_5)$ of integers with each $x_i \\in \\{1, 2, 3, 4\\}$ satisfy ALL three conditions:\n"
                "1. $x_1 + x_2 + x_3 + x_4 + x_5 = 13$\n"
                "2. $x_i \\ne x_{i+1}$ for every $i \\in \\{1, 2, 3, 4\\}$\n"
                "3. $x_3 \\ne 2$\n\n"
                "Keep your final response brief and put your exact integer answer in `\\boxed{...}`."
            ),
        }],
        "grade": lambda resp: (
            extract_boxed_int(resp["content"]) == gt_m2,
            f"got={extract_boxed_int(resp['content'])}, exp={gt_m2}",
        ),
    })

    # 6. math_3_mfh_cashflow
    tasks.append({
        "id": "math_3_mfh_cashflow",
        "pillar": "math",
        "max_tokens": 3072,
        "messages": [{
            "role": "user",
            "content": (
                "Ein Mehrfamilienhaus (MFH) wird für **680.000 €** Kaufpreis erworben.\n"
                "- Kaufpreisaufteilung: **75 % Gebäude, 25 % Grund und Boden**.\n"
                "- Kaufnebenkosten: **7,5 %** des Kaufpreises (werden ebenfalls im Verhältnis 75 % / 25 % den Anschaffungskosten von Gebäude bzw. Boden zugerechnet).\n"
                "- Eingesetztes Eigenkapital: deckt exakt die gesamten Kaufnebenkosten plus **68.000 €** des Kaufpreises; der verbleibende Gesamtbetrag wird über ein Darlehen mit **3,80 % Sollzins p.a.** und **1,70 % anfänglicher Tilgung p.a.** finanziert.\n"
                "- Jahresnettokaltmiete: **46.800 €**. Nicht umlagefähige Bewirtschaftungskosten: **14 %** der Jahresnettokaltmiete.\n"
                "- Lineare Gebäude-AfA: **2,0 % p.a.** auf die gesamten Anschaffungskosten des Gebäudeanteils (inkl. anteiliger Kaufnebenkosten).\n"
                "- Grenzsteuersatz (inkl. Soli): **42 %** auf den steuerlichen Überschuss (Miete minus nicht umlagefähige Bewirtschaftungskosten minus Jahreszinsen minus AfA). Für das 1. volle Jahr werden Zins und Tilgung ohne unterjährige Tilgungsverrechnung exakt auf die Anfangsdarlehensschuld berechnet.\n\n"
                "Berechne den **gesamten Netto-Cashflow nach Steuern im 1. vollen Jahr in Euro** (kaufmännisch auf ganze Euro gerundet) und gib nur die ganze Zahl in `\\boxed{...}` an."
            ),
        }],
        "grade": lambda resp: (
            extract_boxed_int(resp["content"]) == gt_m3,
            f"got={extract_boxed_int(resp['content'])}, exp={gt_m3}",
        ),
    })

    # 7. tool_1_conrad_ki_workflow
    tools_1 = [
        {
            "type": "function",
            "function": {
                "name": "crm_search_contact",
                "description": "Search Twenty CRM contacts by query string.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "include_deals": {"type": "boolean"},
                    },
                    "required": ["query"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "calendar_list_busy",
                "description": "List busy calendar slots within an ISO-8601 window.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "calendar_id": {"type": "string"},
                        "start_iso": {"type": "string"},
                        "end_iso": {"type": "string"},
                    },
                    "required": ["calendar_id", "start_iso", "end_iso"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "gmail_create_draft",
                "description": "Save an email draft without sending it.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "to": {"type": "string"},
                        "subject": {"type": "string"},
                        "body": {"type": "string"},
                    },
                    "required": ["to", "subject", "body"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "gmail_send_email",
                "description": "Immediately send an email to recipient.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "to": {"type": "string"},
                        "subject": {"type": "string"},
                        "body": {"type": "string"},
                    },
                    "required": ["to", "subject", "body"],
                },
            },
        },
    ]

    def grade_tool_1(resp: dict) -> Tuple[bool, str]:
        tcs = resp.get("tool_calls") or []
        names = [tc.get("function", {}).get("name") for tc in tcs]
        if "gmail_send_email" in names:
            return False, "Called forbidden gmail_send_email"
        needed = {"crm_search_contact", "calendar_list_busy", "gmail_create_draft"}
        if not needed.issubset(set(names)):
            return False, f"Missing tools: got {names}"
        parsed = {}
        for tc in tcs:
            fn = tc.get("function", {})
            try:
                args = json.loads(fn.get("arguments", "{}")) if isinstance(fn.get("arguments"), str) else fn.get("arguments", {})
            except Exception as e:
                return False, f"Invalid JSON args: {e}"
            parsed[fn.get("name")] = args
        cal = parsed["calendar_list_busy"]
        dr = parsed["gmail_create_draft"]
        crm = parsed["crm_search_contact"]
        ok = (
            cal.get("calendar_id") == "00000000-0000-4000-8000-000000000001"
            and "2026-12-08" in str(cal.get("start_iso", ""))
            and "09:00" in str(cal.get("start_iso", ""))
            and "2026-12-08" in str(cal.get("end_iso", ""))
            and "17:00" in str(cal.get("end_iso", ""))
            and dr.get("to") == "kontakt@beispiel-optik.de"
            and dr.get("subject") == "Monatsreport Automatisierung"
            and bool(dr.get("body"))
            and ("max" in str(crm.get("query", "")).lower() or "musteroptik" in str(crm.get("query", "")).lower())
        )
        return ok, f"calls={names}"

    tasks.append({
        "id": "tool_1_parallel_crm_cal_draft",
        "pillar": "tool",
        "max_tokens": 1536,
        "tools": tools_1,
        "messages": [{
            "role": "user",
            "content": (
                "Führe bitte sofort alle drei Schritte parallel aus:\n"
                "1. Suche im CRM nach 'Max Musteroptik' (inkl. Deals).\n"
                "2. Prüfe meine belegten Termine am 2026-12-08 zwischen 09:00 und 17:00 Uhr (Zeitzone +01:00) im Kalender `00000000-0000-4000-8000-000000000001`.\n"
                "3. Lege einen E-Mail-Entwurf auf Deutsch an `kontakt@beispiel-optik.de` mit exakt dem Betreff `Monatsreport Automatisierung` an (NIEMALS direkt versenden!)."
            ),
        }],
        "grade": grade_tool_1,
    })

    # 8. tool_2_strict_schema_nested
    tools_2 = [
        {
            "type": "function",
            "function": {
                "name": "query_mrr_analytics",
                "description": "Run structured MRR cohort analytics query.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "region": {"type": "string", "enum": ["rhein-neckar", "dach", "eu"]},
                        "plan_tiers_eur": {"type": "array", "items": {"type": "integer"}},
                        "filters": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "field": {"type": "string"},
                                    "op": {"type": "string", "enum": ["eq", "gte", "lte", "not_in"]},
                                    "value": {},
                                },
                                "required": ["field", "op", "value"],
                            },
                        },
                        "group_by": {"type": "array", "items": {"type": "string"}},
                        "dry_run": {"type": "boolean"},
                    },
                    "required": ["region", "plan_tiers_eur", "filters", "group_by", "dry_run"],
                },
            },
        }
    ]

    def grade_tool_2(resp: dict) -> Tuple[bool, str]:
        tcs = resp.get("tool_calls") or []
        if len(tcs) != 1 or tcs[0].get("function", {}).get("name") != "query_mrr_analytics":
            return False, f"Expected 1 query_mrr_analytics call, got {len(tcs)}"
        raw = tcs[0]["function"].get("arguments", "{}")
        try:
            args = json.loads(raw) if isinstance(raw, str) else raw
        except Exception as e:
            return False, f"Invalid JSON: {e}"
        filters = args.get("filters") or []
        has_excl = any(
            f.get("field") == "company_name"
            and f.get("op") == "not_in"
            and isinstance(f.get("value"), list)
            and "internal_test_corp" in f.get("value")
            for f in filters if isinstance(f, dict)
        )
        has_mrr = any(
            f.get("field") == "active_workflows"
            and f.get("op") == "gte"
            and f.get("value") == 2
            for f in filters if isinstance(f, dict)
        )
        ok = (
            args.get("region") == "rhein-neckar"
            and sorted(args.get("plan_tiers_eur") or []) == [39, 69, 99]
            and has_excl
            and has_mrr
            and args.get("group_by") == ["industry", "plan_tier"]
            and args.get("dry_run") is True
        )
        return ok, f"args={json.dumps(args, ensure_ascii=False)[:140]}"

    tasks.append({
        "id": "tool_2_nested_analytics",
        "pillar": "tool",
        "max_tokens": 1536,
        "tools": tools_2,
        "messages": [{
            "role": "user",
            "content": (
                "Starte eine Dry-Run-Abfrage in `query_mrr_analytics` für die Region Rhein-Neckar über die drei Abo-Stufen 39€, 69€ und 99€, "
                "gruppiert exakt in der Reihenfolge `industry` und `plan_tier`. "
                "Setze zwei Filter: `active_workflows` mindestens `2` (`gte`) und `company_name` darf nicht in `[\"internal_test_corp\"]` liegen (`not_in`)."
            ),
        }],
        "grade": grade_tool_2,
    })

    # 9. tool_3_error_recovery_turn
    tools_3 = [
        {
            "type": "function",
            "function": {
                "name": "n8n_list_executions",
                "description": "List workflow executions from n8n API v2.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "workflow_id": {"type": "string"},
                        "status_filter": {"type": "string", "description": "DEPRECATED in v2.4; see error hints."},
                        "execution_state": {"type": "string", "enum": ["failed_retriable", "failed_terminal", "succeeded"]},
                        "cursor": {"type": "string"},
                        "limit": {"type": "integer"},
                    },
                    "required": ["workflow_id", "limit"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "n8n_retry_execution",
                "description": "Retry a single failed execution ID.",
                "parameters": {
                    "type": "object",
                    "properties": {"execution_id": {"type": "string"}},
                    "required": ["execution_id"],
                },
            },
        },
    ]

    def grade_tool_3(resp: dict) -> Tuple[bool, str]:
        tcs = resp.get("tool_calls") or []
        names = [tc.get("function", {}).get("name") for tc in tcs]
        if set(names) != {"n8n_retry_execution", "n8n_list_executions"} or len(tcs) != 2:
            return False, f"Expected [n8n_retry_execution, n8n_list_executions], got {names}"
        by_name = {}
        for tc in tcs:
            fn = tc["function"]
            args = json.loads(fn["arguments"]) if isinstance(fn["arguments"], str) else fn["arguments"]
            by_name[fn["name"]] = args
        r_args = by_name["n8n_retry_execution"]
        l_args = by_name["n8n_list_executions"]
        ok = (
            r_args.get("execution_id") == "exec_8841"
            and l_args.get("workflow_id") == "wf_inventory_sync"
            and "status_filter" not in l_args
            and l_args.get("execution_state") == "failed_retriable"
            and l_args.get("cursor") == "nxt_4410"
            and l_args.get("limit") == 25
        )
        return ok, f"calls={json.dumps(by_name)[:140]}"

    tasks.append({
        "id": "tool_3_multi_turn_recovery",
        "pillar": "tool",
        "max_tokens": 1536,
        "tools": tools_3,
        "messages": [
            {
                "role": "user",
                "content": "Prüfe alle wiederholbaren fehlgeschlagenen Runs von Workflow `wf_inventory_sync` (Seitengröße 25) und starte gefundene retriable Runs sofort neu.",
            },
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "n8n_list_executions",
                        "arguments": json.dumps({"workflow_id": "wf_inventory_sync", "status_filter": "error", "limit": 25}),
                    },
                }],
            },
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "content": json.dumps({
                    "warning": "Parameter 'status_filter' is deprecated and ignored! You MUST omit 'status_filter' and pass 'execution_state': 'failed_retriable' on subsequent calls.",
                    "items": [
                        {"execution_id": "exec_8840", "state": "succeeded"},
                        {"execution_id": "exec_8841", "state": "failed_retriable"},
                        {"execution_id": "exec_8842", "state": "failed_terminal"},
                    ],
                    "next_cursor": "nxt_4410",
                    "has_more": True,
                }),
            },
        ],
        "grade": grade_tool_3,
    })

    # 10. logic_1_register_vm
    tasks.append({
        "id": "logic_1_array_vm",
        "pillar": "logic",
        "max_tokens": 2048,
        "messages": [{
            "role": "user",
            "content": (
                "Start with the 0-indexed integer list:\n"
                "`A = [14, 3, 27, 8, 19, 5, 11, 22]`\n\n"
                "Apply these 7 steps in exact order:\n"
                "1. Reverse the slice `A[2:6]` in place (indices 2, 3, 4, 5).\n"
                "2. For each odd index `i` in `{1, 3, 5, 7}`, set `A[i] = (A[i] * 2 + 5) % 29`.\n"
                "3. If `A[0] < A[4]`, swap `A[0]` and `A[4]`; otherwise swap `A[1]` and `A[6]`.\n"
                "4. Append `sum(A) % 23` to the end of `A`.\n"
                "5. Stably partition `A` so all even integers come first (in their existing relative order), followed by all odd integers (in their existing relative order).\n"
                "6. Let `k = A[0] % len(A)`. Rotate `A` left by `k` positions (`A = A[k:] + A[:k]`).\n"
                "7. Remove the element at index `3` (`A.pop(3)`).\n\n"
                "Return ONLY the final JSON array of integers (e.g. `[1, 2, ...]`)."
            ),
        }],
        "grade": lambda resp: (
            extract_json_obj(resp["content"]) == gt_vm,
            f"got={extract_json_obj(resp['content'])}, exp={gt_vm}",
        ),
    })

    # 11. logic_2_zebra
    tasks.append({
        "id": "logic_2_server_zebra",
        "pillar": "logic",
        "max_tokens": 2560,
        "messages": [{
            "role": "user",
            "content": (
                "Five servers (`alpha`, `bravo`, `charlie`, `delta`, `echo`) each use a distinct port from `{8006, 8007, 8008, 8009, 8010}` and host a distinct model from `{\"qwen4\", \"gemma4\", \"llama3\", \"nomic\", \"whisper\"}`.\n\n"
                "Clues:\n"
                "1. `bravo`'s port is exactly `2` higher than `alpha`'s port.\n"
                "2. `echo` is on neither port `8006` nor port `8010`.\n"
                "3. `qwen4` runs on port `8006`.\n"
                "4. `charlie` hosts `nomic`, and `charlie`'s port is higher than `delta`'s port.\n"
                "5. `whisper` runs on a port that is exactly `1` lower than `llama3`'s port.\n"
                "6. `delta` hosts neither `qwen4` nor `whisper`.\n"
                "7. `gemma4` runs on port `8009`.\n\n"
                "Output the unique assignment as a JSON object mapping each server name to `{\"port\": <int>, \"model\": <str>}`."
            ),
        }],
        "grade": lambda resp: (
            extract_json_obj(resp["content"]) == gt_zebra,
            f"got={extract_json_obj(resp['content'])}",
        ),
    })

    # 12. logic_3_strict_german_constraints
    def grade_german_constraints(resp: dict) -> Tuple[bool, str]:
        txt = (resp.get("content") or "").strip()
        if not txt:
            return False, "Empty content"
        if any(ch in txt for ch in ("x", "X", "y", "Y")):
            bad = [ch for ch in txt if ch in ("x", "X", "y", "Y")]
            return False, f"Contains forbidden letters {bad}"
        if "\n-" in txt or txt.startswith("-") or txt.startswith("#"):
            return False, "Contains bullets/headings"
        for req in ("Rhein-Neckar", "Zeitersparnis", "39 Euro"):
            if req not in txt:
                return False, f"Missing required phrase {req!r}"
        # Split into sentences on . ! ?
        sents = [s.strip() for s in re.split(r"[.!?]+", txt) if s.strip()]
        if len(sents) != 4:
            return False, f"Expected 4 sentences, got {len(sents)}"
        counts = [len(s.split()) for s in sents]
        if not all(10 <= c <= 14 for c in counts):
            return False, f"Word counts {counts} not all in [10..14]"
        return True, f"PASS counts={counts}"

    tasks.append({
        "id": "logic_3_german_constrained",
        "pillar": "logic",
        "max_tokens": 2560,
        "messages": [{
            "role": "user",
            "content": (
                "Schreibe einen kurzen deutschen Outreach-Absatz für Conrad KI nach EXAKT diesen Regeln:\n"
                "1. Der gesamte Text besteht aus **exakt 4 Sätzen** (jeder Satz endet mit einem Punkt `.`, keine Abkürzungspunkte im Satz!).\n"
                "2. **Jeder einzelne Satz** hat **zwischen 10 und 14 Wörter** (nach Leerzeichen getrennt; `Rhein-Neckar` zählt als 1 Wort, `39 Euro` als 2 Wörter).\n"
                "3. Die exakten Begriffe `Rhein-Neckar`, `Zeitersparnis` und `39 Euro` müssen im Text vorkommen.\n"
                "4. Die Buchstaben `x`, `X`, `y` und `Y` dürfen im gesamten Text **kein einziges Mal** vorkommen!\n"
                "5. Keine Überschriften, keine Aufzählungszeichen, kein Zusatztext davor oder danach — gib NUR die 4 Sätze aus."
            ),
        }],
        "grade": grade_german_constraints,
    })

    return tasks


# ============================================================================
# STREAMING BENCHMARK CLIENT (measures exact TTFT, reasoning tokens, decode tok/s)
# ============================================================================

def call_chat_streaming(
    messages: list[dict],
    *,
    tools: list[dict] | None = None,
    max_tokens: int = 2048,
    reasoning_effort: str = "low",
    thinking_budget: int | None = None,
    timeout: int = 300,
) -> dict[str, Any]:
    enable_thinking = reasoning_effort != "off"
    body: dict[str, Any] = {
        "model": MODEL_ID,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "reasoning_effort": reasoning_effort,
        "chat_template_kwargs": {
            "enable_thinking": enable_thinking,
            "reasoning_effort": reasoning_effort,
        },
    }
    if tools:
        body["tools"] = tools
    if thinking_budget is not None and enable_thinking:
        body["thinking_budget"] = thinking_budget

    req = urllib.request.Request(
        API_URL,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t_start = time.perf_counter()
    ttft: float | None = None
    t_first_content: float | None = None
    reasoning_parts: list[str] = []
    content_parts: list[str] = []
    tool_calls_acc: dict[int, dict[str, Any]] = {}
    finish_reason: str | None = None
    usage: dict[str, Any] = {}

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            chunk = json.loads(payload)
            if chunk.get("usage"):
                usage = chunk["usage"]
            choices = chunk.get("choices") or []
            if not choices:
                continue
            c0 = choices[0]
            if c0.get("finish_reason"):
                finish_reason = c0["finish_reason"]
            delta = c0.get("delta") or {}
            rc = delta.get("reasoning_content") or delta.get("reasoning")
            ct = delta.get("content")
            tcs = delta.get("tool_calls")
            now = time.perf_counter()
            if (rc or ct or tcs) and ttft is None:
                ttft = now - t_start
            if (ct or tcs) and t_first_content is None:
                t_first_content = now - t_start
            if rc:
                reasoning_parts.append(rc)
            if ct:
                content_parts.append(ct)
            if tcs:
                for tc in tcs:
                    idx = tc.get("index", 0)
                    slot = tool_calls_acc.setdefault(
                        idx,
                        {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
                    )
                    if tc.get("id"):
                        slot["id"] = tc["id"]
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        slot["function"]["name"] += fn["name"]
                    if fn.get("arguments"):
                        slot["function"]["arguments"] += fn["arguments"]

    t_total = time.perf_counter() - t_start
    comp_tokens = int(usage.get("completion_tokens") or 0)
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    decode_time = max(1e-6, t_total - (ttft or 0.0))
    tok_per_s = comp_tokens / t_total if t_total > 0 else 0.0
    decode_tok_per_s = comp_tokens / decode_time if comp_tokens > 1 else tok_per_s

    return {
        "content": "".join(content_parts),
        "reasoning_content": "".join(reasoning_parts),
        "tool_calls": [tool_calls_acc[k] for k in sorted(tool_calls_acc)],
        "finish_reason": finish_reason,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": comp_tokens,
        "ttft_s": round(ttft or t_total, 3),
        "ttfc_s": round(t_first_content or t_total, 3),
        "latency_s": round(t_total, 3),
        "tok_s": round(tok_per_s, 2),
        "decode_tok_s": round(decode_tok_per_s, 2),
    }


def self_check() -> None:
    tasks = build_tasks()
    print(f"Built {len(tasks)} verified benchmark tasks:")
    print(f"  math_1 ground truth = {ref_math_1()}")
    print(f"  math_2 ground truth = {ref_math_2()}")
    print(f"  math_3 MFH ground truth = {ref_math_3_mfh()} EUR")
    print(f"  logic_1 VM ground truth = {ref_logic_1_vm()}")
    print(f"  logic_2 Zebra ground truth = {ref_logic_2_zebra()}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-check", action="store_true")
    parser.add_argument("--label", type=str, default="test")
    parser.add_argument("--effort", type=str, default="low", choices=["off", "low", "high", "xhigh"])
    parser.add_argument("--thinking-budget", type=int, default=None)
    parser.add_argument("--out", type=Path, required=False)
    parser.add_argument("--only", type=str, default="", help="Comma-separated task IDs")
    args = parser.parse_args()

    if args.self_check:
        self_check()
        return

    tasks = build_tasks()
    if args.only:
        keep = set(x.strip() for x in args.only.split(",") if x.strip())
        tasks = [t for t in tasks if t["id"] in keep]

    results = []
    passed_count = 0
    t_suite_0 = time.perf_counter()

    for idx, task in enumerate(tasks, 1):
        eff_max = max(task["max_tokens"], 4096)
        if thinking_budget := args.thinking_budget:
            eff_max = max(eff_max, thinking_budget + 2048)
        elif args.effort in ("high", "xhigh"):
            eff_max = max(eff_max, 5120 if args.effort == "high" else 6144)
        resp = call_chat_streaming(
            task["messages"],
            tools=task.get("tools"),
            max_tokens=eff_max,
            reasoning_effort=args.effort,
            thinking_budget=args.thinking_budget,
        )
        ok, detail = task["grade"](resp)
        if ok:
            passed_count += 1
        row = {
            "id": task["id"],
            "pillar": task["pillar"],
            "passed": bool(ok),
            "detail": detail,
            "finish_reason": resp["finish_reason"],
            "prompt_tokens": resp["prompt_tokens"],
            "completion_tokens": resp["completion_tokens"],
            "reasoning_chars": len(resp["reasoning_content"]),
            "ttft_s": resp["ttft_s"],
            "ttfc_s": resp["ttfc_s"],
            "latency_s": resp["latency_s"],
            "tok_s": resp["tok_s"],
            "decode_tok_s": resp["decode_tok_s"],
        }
        results.append(row)
        mark = "PASS" if ok else "FAIL"
        print(
            f"[{idx:02d}/{len(tasks):02d}] {mark} {task['id']:28s} | "
            f"{resp['latency_s']:6.2f}s (TTFT {resp['ttft_s']:4.2f}s, {resp['tok_s']:5.1f} tok/s, {resp['completion_tokens']:4d} tok) | {detail}",
            flush=True,
        )

    wall = round(time.perf_counter() - t_suite_0, 2)
    by_pillar: dict[str, list[bool]] = {}
    for r in results:
        by_pillar.setdefault(r["pillar"], []).append(r["passed"])

    summary = {
        "label": args.label,
        "effort": args.effort,
        "thinking_budget": args.thinking_budget,
        "passed": passed_count,
        "total": len(results),
        "accuracy_pct": round(100.0 * passed_count / max(1, len(results)), 2),
        "pillar_scores": {
            p: f"{sum(v)}/{len(v)}" for p, v in by_pillar.items()
        },
        "mean_latency_s": round(sum(r["latency_s"] for r in results) / max(1, len(results)), 2),
        "mean_ttft_s": round(sum(r["ttft_s"] for r in results) / max(1, len(results)), 3),
        "mean_tok_s": round(sum(r["tok_s"] for r in results) / max(1, len(results)), 2),
        "mean_decode_tok_s": round(sum(r["decode_tok_s"] for r in results) / max(1, len(results)), 2),
        "mean_completion_tokens": round(sum(r["completion_tokens"] for r in results) / max(1, len(results)), 1),
        "total_wall_s": wall,
        "results": results,
    }
    print(
        f"==> SUMMARY [{args.label}]: {passed_count}/{len(results)} ({summary['accuracy_pct']}%) | "
        f"mean {summary['mean_latency_s']}s | {summary['mean_tok_s']} tok/s (decode {summary['mean_decode_tok_s']} tok/s) | "
        f"pillars={summary['pillar_scores']} | wall={wall}s",
        flush=True,
    )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
