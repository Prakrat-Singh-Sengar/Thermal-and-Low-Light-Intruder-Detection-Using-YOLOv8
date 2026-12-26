"""Unit tests for the E2E latency profiler."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from intruder_cv.pipeline.profiler import LatencyProfiler, StageTimings


class TestProfiler(unittest.TestCase):
    def test_summary_and_budget_compliance(self) -> None:
        profiler = LatencyProfiler(budget_ms=120.0, window_size=10)
        samples = [
            StageTimings(ingest_ms=5.0, preprocess_ms=4.0, infer_ms=15.0, postprocess_ms=3.0, e2e_ms=27.0),
            StageTimings(ingest_ms=5.0, preprocess_ms=4.0, infer_ms=16.0, postprocess_ms=3.0, e2e_ms=28.0),
            StageTimings(ingest_ms=10.0, preprocess_ms=5.0, infer_ms=20.0, postprocess_ms=5.0, e2e_ms=40.0),
            StageTimings(ingest_ms=20.0, preprocess_ms=10.0, infer_ms=95.0, postprocess_ms=10.0, e2e_ms=135.0),
        ]
        for s in samples:
            profiler.record(s)

        summary = profiler.summary()
        self.assertEqual(summary["samples"], 4)
        self.assertAlmostEqual(summary["within_budget_pct"], 75.0, places=2)
        self.assertGreater(summary["e2e_p95_ms"], summary["e2e_p50_ms"])
        self.assertGreater(summary["effective_fps"], 0.0)


if __name__ == "__main__":
    unittest.main()
