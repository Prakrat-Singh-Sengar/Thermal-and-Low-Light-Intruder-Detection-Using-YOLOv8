"""Unit tests for polygon ROI intrusion detection and cooldown logic."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from intruder_cv.pipeline.intrusion import (
    Detection,
    IntrusionEvaluator,
    IntrusionZone,
    point_in_polygon,
)


class TestIntrusion(unittest.TestCase):
    def test_point_in_polygon(self) -> None:
        square = ((0.2, 0.2), (0.8, 0.2), (0.8, 0.8), (0.2, 0.8))
        self.assertTrue(point_in_polygon(0.5, 0.5, square))
        self.assertFalse(point_in_polygon(0.1, 0.1, square))

    def test_evaluator_roi_and_cooldown(self) -> None:
        zone = IntrusionZone(name="gate", polygon=((0.2, 0.2), (0.8, 0.2), (0.8, 0.8), (0.2, 0.8)))
        ev = IntrusionEvaluator(
            zones_by_stream={"cam_01": [zone]},
            cooldown_seconds=5.0,
            min_box_area_ratio=0.001,
        )
        inside = Detection(x1=250, y1=200, x2=350, y2=400, confidence=0.88, track_id=7)
        outside = Detection(x1=5, y1=5, x2=50, y2=80, confidence=0.90, track_id=9)

        alerts_t0 = ev.evaluate("cam_01", [inside, outside], frame_w=640, frame_h=640, e2e_ms=42.0, now=100.0)
        self.assertEqual(len(alerts_t0), 1)
        self.assertEqual(alerts_t0[0].zone_name, "gate")
        self.assertEqual(alerts_t0[0].detection.track_id, 7)

        # Within 5s cooldown -> suppressed
        alerts_t2 = ev.evaluate("cam_01", [inside], frame_w=640, frame_h=640, e2e_ms=40.0, now=102.0)
        self.assertEqual(len(alerts_t2), 0)

        # After 5s cooldown -> re-triggered
        alerts_t6 = ev.evaluate("cam_01", [inside], frame_w=640, frame_h=640, e2e_ms=40.0, now=106.0)
        self.assertEqual(len(alerts_t6), 1)


if __name__ == "__main__":
    unittest.main()
