"""Benchmark end-to-end latency (preprocess + YOLOv8 + ROI + draw) on local hardware."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from intruder_cv.config import load_pipeline_config
from intruder_cv.pipeline.detector import IntruderDetector
from intruder_cv.pipeline.intrusion import IntrusionEvaluator, IntrusionZone
from intruder_cv.pipeline.preprocess import FramePreprocessor
from intruder_cv.pipeline.profiler import LatencyProfiler, StageTimings
from intruder_cv.pipeline.runner import draw_overlays


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark E2E CV pipeline latency.")
    parser.add_argument("--config", type=Path, default=Path("configs/pipeline.yaml"))
    parser.add_argument("--video", type=Path, default=None, help="Optional video path (defaults to synthetic frames).")
    parser.add_argument("--frames", type=int, default=100, help="Number of timed frames.")
    parser.add_argument("--weights", type=str, default=None, help="Override detector weights.")
    parser.add_argument("--device", type=str, default=None, help="Override device (e.g. '0' or 'cpu').")
    args = parser.parse_args()

    cfg = load_pipeline_config(args.config)
    if args.weights:
        cfg.detector.weights = args.weights
    if args.device:
        cfg.detector.device = args.device

    preprocessor = FramePreprocessor(cfg.preprocessing)
    detector = IntruderDetector(cfg.detector)
    detector.warmup()

    zones = [IntrusionZone(name="bench_zone", polygon=((0.1, 0.1), (0.9, 0.1), (0.9, 0.9), (0.1, 0.9)))]
    evaluator = IntrusionEvaluator(zones_by_stream={"bench": zones})
    profiler = LatencyProfiler(budget_ms=cfg.latency_budget_ms, window_size=args.frames)

    cap = cv2.VideoCapture(str(args.video)) if args.video else None
    synthetic = np.random.randint(10, 55, (720, 1280, 3), dtype=np.uint8)

    try:
        for _ in range(args.frames):
            t0 = time.perf_counter()
            if cap is not None:
                ok, frame = cap.read()
                if not ok or frame is None:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ok, frame = cap.read()
                if not ok or frame is None:
                    frame = synthetic
            else:
                frame = synthetic
            t_ing = time.perf_counter()

            proc = preprocessor.enhance_for_inference(frame, modality="low_light")
            t_prep = time.perf_counter()

            dets = detector.infer(proc, track=cfg.detector.enable_tracking)
            t_inf = time.perf_counter()

            h, w = proc.shape[:2]
            events = evaluator.evaluate("bench", dets, w, h)
            pre_timings = StageTimings(
                ingest_ms=(t_ing - t0) * 1000.0,
                preprocess_ms=(t_prep - t_ing) * 1000.0,
                infer_ms=(t_inf - t_prep) * 1000.0,
                postprocess_ms=0.0,
                e2e_ms=(t_inf - t0) * 1000.0,
            )
            _ = draw_overlays(proc, dets, zones, pre_timings, cfg.latency_budget_ms, bool(events))
            t_end = time.perf_counter()

            profiler.record(
                StageTimings(
                    ingest_ms=(t_ing - t0) * 1000.0,
                    preprocess_ms=(t_prep - t_ing) * 1000.0,
                    infer_ms=(t_inf - t_prep) * 1000.0,
                    postprocess_ms=(t_end - t_inf) * 1000.0,
                    e2e_ms=(t_end - t0) * 1000.0,
                )
            )
    finally:
        if cap is not None:
            cap.release()

    print(json.dumps(profiler.summary(), indent=2))


if __name__ == "__main__":
    main()
