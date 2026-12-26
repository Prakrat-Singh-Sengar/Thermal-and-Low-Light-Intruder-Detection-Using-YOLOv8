"""End-to-end real-time surveillance runner orchestrating streams, CV, ROI, and alerts."""

from __future__ import annotations

import threading
import time
from typing import Callable

import cv2
import numpy as np

from intruder_cv.alerts.gemini_verifier import GeminiAlertVerifier
from intruder_cv.config import PipelineConfig
from intruder_cv.pipeline.detector import IntruderDetector
from intruder_cv.pipeline.ingestion import VideoStreamReader
from intruder_cv.pipeline.intrusion import (
    Detection,
    IntrusionEvaluator,
    IntrusionZone,
)
from intruder_cv.pipeline.preprocess import FramePreprocessor
from intruder_cv.pipeline.profiler import LatencyProfiler, StageTimings


def draw_overlays(
    frame: np.ndarray,
    detections: list[Detection],
    zones: list[IntrusionZone],
    timings: StageTimings,
    budget_ms: float,
    alert_active: bool,
) -> np.ndarray:
    """Render ROI polygons, intruder boxes, track IDs, and E2E latency HUD."""
    vis = frame.copy()
    h, w = vis.shape[:2]

    for zone in zones:
        pts = np.array(
            [[int(px * w), int(py * h)] for px, py in zone.polygon],
            dtype=np.int32,
        )
        color = (0, 0, 255) if alert_active else (0, 215, 255)
        cv2.polylines(vis, [pts], isClosed=True, color=color, thickness=2)
        if len(pts) > 0:
            cv2.putText(
                vis,
                zone.name,
                tuple(pts[0]),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
                cv2.LINE_AA,
            )

    for det in detections:
        x1, y1, x2, y2 = int(det.x1), int(det.y1), int(det.x2), int(det.y2)
        box_color = (0, 0, 255) if alert_active else (0, 255, 128)
        cv2.rectangle(vis, (x1, y1), (x2, y2), box_color, 2)
        label = (
            f"intruder #{det.track_id} {det.confidence:.2f}"
            if det.track_id is not None
            else f"intruder {det.confidence:.2f}"
        )
        cv2.putText(
            vis,
            label,
            (x1, max(18, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            box_color,
            2,
            cv2.LINE_AA,
        )

    hud_color = (0, 255, 128) if timings.e2e_ms <= budget_ms else (0, 128, 255)
    hud = (
        f"E2E: {timings.e2e_ms:.1f}ms (budget {budget_ms:.0f}ms) | "
        f"prep:{timings.preprocess_ms:.1f} infer:{timings.infer_ms:.1f}"
    )
    cv2.rectangle(vis, (8, 8), (w - 8, 38), (15, 15, 20), -1)
    cv2.putText(
        vis,
        hud,
        (14, 29),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        hud_color,
        2,
        cv2.LINE_AA,
    )
    return vis


class SurveillancePipeline:
    """Runs multi-stream real-time detection and publishes latest JPEG frames + stats."""

    def __init__(
        self,
        config: PipelineConfig,
        verifier: GeminiAlertVerifier | None = None,
        on_event: Callable[[dict], None] | None = None,
    ) -> None:
        self.config = config
        self.preprocessor = FramePreprocessor(config.preprocessing)
        self.detector = IntruderDetector(config.detector)
        self.profiler = LatencyProfiler(budget_ms=config.latency_budget_ms)
        self.verifier = verifier
        self.on_event = on_event

        zones_map: dict[str, list[IntrusionZone]] = {}
        self._readers: dict[str, VideoStreamReader] = {}
        self._stream_modalities: dict[str, str] = {}

        for stream in config.streams:
            zones_map[stream.id] = [
                IntrusionZone(name=r.name, polygon=tuple(r.polygon)) for r in stream.rois
            ]
            self._stream_modalities[stream.id] = stream.modality
            self._readers[stream.id] = VideoStreamReader(
                stream_id=stream.id,
                source=stream.source,
                queue_size=stream.queue_size,
                target_fps=stream.target_fps,
            )

        self.evaluator = IntrusionEvaluator(
            zones_by_stream=zones_map,
            cooldown_seconds=config.intrusion.cooldown_seconds,
            min_box_area_ratio=config.intrusion.min_box_area_ratio,
        )

        self._latest_jpegs: dict[str, bytes] = {}
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._worker: threading.Thread | None = None

    def start(self) -> None:
        self.detector.warmup()
        if self.verifier is not None:
            self.verifier.start()
        for reader in self._readers.values():
            reader.start()
        self._stop_event.clear()
        self._worker = threading.Thread(
            target=self._process_loop, name="pipeline-worker", daemon=True
        )
        self._worker.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._worker is not None:
            self._worker.join(timeout=2.0)
        for reader in self._readers.values():
            reader.stop()
        if self.verifier is not None:
            self.verifier.stop()

    def get_latest_jpeg(self, stream_id: str) -> bytes | None:
        with self._lock:
            return self._latest_jpegs.get(stream_id)

    def _process_loop(self) -> None:
        jpeg_quality = int(self.config.server.jpeg_quality)
        while not self._stop_event.is_set():
            processed_any = False
            for stream_id, reader in self._readers.items():
                packet = reader.read(timeout=0.01)
                if packet is None:
                    continue
                processed_any = True
                modality = self._stream_modalities.get(stream_id, "low_light")

                t_prep0 = time.perf_counter()
                proc_frame = self.preprocessor.enhance_for_inference(
                    packet.frame, modality=modality
                )
                t_prep1 = time.perf_counter()

                detections = self.detector.infer(proc_frame)
                t_inf1 = time.perf_counter()

                h, w = proc_frame.shape[:2]
                pre_e2e_ms = (t_inf1 - packet.captured_at_perf) * 1000.0
                events = self.evaluator.evaluate(
                    stream_id=stream_id,
                    detections=detections,
                    frame_w=w,
                    frame_h=h,
                    e2e_ms=pre_e2e_ms,
                    now=packet.captured_at_wall,
                )

                zones = self.evaluator.zones_by_stream.get(stream_id, [])
                t_post0 = time.perf_counter()
                pre_timings = StageTimings(
                    ingest_ms=packet.ingest_ms,
                    preprocess_ms=(t_prep1 - t_prep0) * 1000.0,
                    infer_ms=(t_inf1 - t_prep1) * 1000.0,
                    postprocess_ms=0.0,
                    e2e_ms=pre_e2e_ms,
                )
                vis = draw_overlays(
                    proc_frame,
                    detections,
                    zones,
                    pre_timings,
                    self.config.latency_budget_ms,
                    alert_active=bool(events),
                )
                ok_jpg, buf = cv2.imencode(
                    ".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality]
                )
                t_end = time.perf_counter()

                timings = StageTimings(
                    ingest_ms=packet.ingest_ms,
                    preprocess_ms=(t_prep1 - t_prep0) * 1000.0,
                    infer_ms=(t_inf1 - t_prep1) * 1000.0,
                    postprocess_ms=(t_end - t_post0) * 1000.0,
                    e2e_ms=(t_end - packet.captured_at_perf) * 1000.0,
                )
                self.profiler.record(timings)

                if ok_jpg:
                    with self._lock:
                        self._latest_jpegs[stream_id] = buf.tobytes()

                for ev in events:
                    if self.verifier is not None:
                        self.verifier.enqueue(ev, vis)
                    if self.on_event is not None:
                        self.on_event(
                            {
                                "stream_id": ev.stream_id,
                                "zone": ev.zone_name,
                                "confidence": round(ev.detection.confidence, 3),
                                "track_id": ev.detection.track_id,
                                "e2e_ms": round(timings.e2e_ms, 2),
                                "timestamp": ev.timestamp,
                            }
                        )

            if not processed_any:
                time.sleep(0.005)
