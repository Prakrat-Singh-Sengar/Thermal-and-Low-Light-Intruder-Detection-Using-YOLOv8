"""Per-stage end-to-end latency profiling for the real-time CV pipeline."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class StageTimings:
    """Single-frame stage timings in milliseconds."""

    ingest_ms: float
    preprocess_ms: float
    infer_ms: float
    postprocess_ms: float
    e2e_ms: float


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    k = (len(sorted_vals) - 1) * (pct / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return sorted_vals[int(k)]
    return sorted_vals[f] + (sorted_vals[c] - sorted_vals[f]) * (k - f)


class LatencyProfiler:
    """Rolling window tracker for stage-level and end-to-end latency metrics."""

    def __init__(self, budget_ms: float = 120.0, window_size: int = 200) -> None:
        self.budget_ms = float(budget_ms)
        self.window_size = int(window_size)
        self._samples: deque[StageTimings] = deque(maxlen=self.window_size)

    def record(self, timings: StageTimings) -> None:
        self._samples.append(timings)

    def __len__(self) -> int:
        return len(self._samples)

    def summary(self) -> dict[str, float | int]:
        """Compute rolling mean/p50/p95/p99 latency stats and budget compliance."""
        n = len(self._samples)
        if n == 0:
            return {
                "samples": 0,
                "budget_ms": self.budget_ms,
                "ingest_mean_ms": 0.0,
                "preprocess_mean_ms": 0.0,
                "infer_mean_ms": 0.0,
                "postprocess_mean_ms": 0.0,
                "e2e_mean_ms": 0.0,
                "e2e_p50_ms": 0.0,
                "e2e_p95_ms": 0.0,
                "e2e_p99_ms": 0.0,
                "effective_fps": 0.0,
                "within_budget_pct": 100.0,
            }

        ingest_mean = sum(s.ingest_ms for s in self._samples) / n
        prep_mean = sum(s.preprocess_ms for s in self._samples) / n
        infer_mean = sum(s.infer_ms for s in self._samples) / n
        post_mean = sum(s.postprocess_ms for s in self._samples) / n

        e2e_vals = sorted(s.e2e_ms for s in self._samples)
        e2e_mean = sum(e2e_vals) / n
        within = sum(1 for v in e2e_vals if v <= self.budget_ms)

        return {
            "samples": n,
            "budget_ms": round(self.budget_ms, 2),
            "ingest_mean_ms": round(ingest_mean, 2),
            "preprocess_mean_ms": round(prep_mean, 2),
            "infer_mean_ms": round(infer_mean, 2),
            "postprocess_mean_ms": round(post_mean, 2),
            "e2e_mean_ms": round(e2e_mean, 2),
            "e2e_p50_ms": round(_percentile(e2e_vals, 50), 2),
            "e2e_p95_ms": round(_percentile(e2e_vals, 95), 2),
            "e2e_p99_ms": round(_percentile(e2e_vals, 99), 2),
            "effective_fps": round(1000.0 / e2e_mean, 2) if e2e_mean > 0 else 0.0,
            "within_budget_pct": round((within / n) * 100.0, 2),
        }
