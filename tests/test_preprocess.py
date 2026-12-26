"""Unit tests for low-light and thermal preprocessing."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

try:
    import cv2
    import numpy as np
    from intruder_cv.config import PreprocessConfig
    from intruder_cv.pipeline.preprocess import FramePreprocessor
except ImportError:  # pragma: no cover - skipped if OpenCV/NumPy are not installed in test env
    cv2 = None
    np = None


@unittest.skipIf(cv2 is None, "OpenCV/NumPy not installed in current Python environment")
class TestPreprocess(unittest.TestCase):
    def test_low_light_brightens_and_resizes(self) -> None:
        cfg = PreprocessConfig(target_width=640, target_height=640, enable_denoise=False)
        proc = FramePreprocessor(cfg)
        dark = np.full((480, 640, 3), 18, dtype=np.uint8)
        out = proc.enhance_for_inference(dark, modality="low_light")
        self.assertEqual(out.shape, (640, 640, 3))
        self.assertGreater(float(out.mean()), float(dark.mean()))

    def test_thermal_grayscale_output_shape(self) -> None:
        cfg = PreprocessConfig(target_width=640, target_height=640)
        proc = FramePreprocessor(cfg)
        thermal = np.random.randint(40, 180, (512, 640), dtype=np.uint8)
        out = proc.enhance_for_inference(thermal, modality="thermal")
        self.assertEqual(out.shape, (640, 640, 3))


if __name__ == "__main__":
    unittest.main()
