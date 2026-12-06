#!/usr/bin/env python3
"""CI-safe verification suite for benchmark reference solvers, extractors, and cache index geometry."""

from __future__ import annotations

import json
import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "benchmarks"))

import benchmark_suite as bs  # noqa: E402


class TestBenchmarkSuiteAndGeometry(unittest.TestCase):
    def test_reference_solvers_deterministic(self) -> None:
        self.assertEqual(bs.ref_math_1(), 587)
        self.assertEqual(bs.ref_math_2(), 49)
        self.assertEqual(bs.ref_math_3_mfh(), 4057)
        self.assertEqual(bs.ref_logic_1_vm(), [5, 1, 11, 14, 14, 8, 20, 11])
        zebra = bs.ref_logic_2_zebra()
        self.assertEqual(zebra["alpha"], {"port": 8006, "model": "qwen4"})
        self.assertEqual(zebra["charlie"], {"port": 8010, "model": "nomic"})

    def test_extractors(self) -> None:
        self.assertEqual(bs.extract_boxed_int(r"Result is \boxed{4.057 €}"), 4057)
        self.assertEqual(bs.extract_boxed_int(r"\boxed{49}"), 49)
        self.assertEqual(bs.extract_json_obj("```json\n[1, 2, 3]\n```"), [1, 2, 3])

    def test_twelve_tasks_build_cleanly(self) -> None:
        tasks = bs.build_tasks()
        self.assertEqual(len(tasks), 12)
        pillars = {t["pillar"] for t in tasks}
        self.assertEqual(pillars, {"code", "math", "tool", "logic"})

    def test_published_results_integrity(self) -> None:
        master = json.loads((ROOT / "benchmarks" / "results" / "master_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(len(master["main_matrix"]), 12)
        by_label = {row["label"]: row for row in master["main_matrix"]}
        self.assertEqual(by_label["titus_t3_low"]["passed"], 10)
        self.assertEqual(by_label["titus_t2_low"]["passed"], 9)
        self.assertEqual(by_label["stock_off"]["passed"], 7)


if __name__ == "__main__":
    unittest.main()
