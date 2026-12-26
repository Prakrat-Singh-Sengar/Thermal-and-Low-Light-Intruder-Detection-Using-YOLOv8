"""Asynchronous Gemini API worker for intrusion alert verification & incident logs.

Runs completely off the real-time inference thread so cloud latency never affects the
<120 ms end-to-end CV pipeline target.
"""

from __future__ import annotations

import base64
import json
import os
import queue
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from intruder_cv.config import GeminiConfig
from intruder_cv.pipeline.intrusion import IntrusionEvent

try:
    from google import genai
except ImportError:  # pragma: no cover - optional when running CV-only
    genai = None

_VERDICT_SCHEMA = {
    "type": "object",
    "properties": {
        "is_human_intruder": {
            "type": "boolean",
            "description": "True if a human person is visible in the scene.",
        },
        "risk_level": {
            "type": "string",
            "enum": ["low", "medium", "high"],
            "description": "Security risk assessment for the detected person.",
        },
        "summary": {
            "type": "string",
            "description": "Concise security note (max 25 words) describing what is visible.",
        },
    },
    "required": ["is_human_intruder", "risk_level", "summary"],
}


class GeminiAlertVerifier:
    """Background worker that writes alert snapshots and verifies them via Gemini."""

    def __init__(self, config: GeminiConfig, api_key: str | None = None) -> None:
        self.config = config
        self.api_key = api_key or os.getenv("GEMINI_API_KEY", "").strip()
        self.output_dir = Path(config.output_dir)
        self.snapshot_dir = self.output_dir / "snapshots"
        self.log_path = self.output_dir / "incidents.jsonl"

        self._queue: queue.Queue[tuple[IntrusionEvent, np.ndarray]] = queue.Queue(
            maxsize=max(1, config.max_queue_size)
        )
        self._recent: deque[dict] = deque(maxlen=100)
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._client = None

        if (
            self.config.enabled
            and genai is not None
            and self.api_key
            and not self.api_key.startswith("your_")
        ):
            self._client = genai.Client(api_key=self.api_key)

    def start(self) -> None:
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._worker_loop, name="gemini-verifier", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def enqueue(self, event: IntrusionEvent, annotated_bgr: np.ndarray) -> bool:
        """Non-blocking alert submission; drops if queue is saturated."""
        try:
            self._queue.put_nowait((event, annotated_bgr.copy()))
            return True
        except queue.Full:
            return False

    def recent_incidents(self) -> list[dict]:
        with self._lock:
            return list(self._recent)

    def _verify_with_gemini(self, jpeg_bytes: bytes, event: IntrusionEvent) -> dict:
        if self._client is None:
            return {
                "status": "unverified_local",
                "is_human_intruder": True,
                "summary": (
                    f"YOLOv8 detected intruder in {event.zone_name} "
                    f"(conf={event.detection.confidence:.2f}; Gemini API disabled)."
                ),
                "gemini_latency_ms": 0.0,
            }

        prompt = (
            "You are assisting a real-time thermal/low-light perimeter security system. "
            f"YOLOv8 flagged a candidate intruder in zone '{event.zone_name}' with "
            f"confidence {event.detection.confidence:.2f}. Inspect the image and classify "
            "whether a real human intruder is present."
        )
        t0 = time.perf_counter()
        try:
            b64_jpeg = base64.b64encode(jpeg_bytes).decode("utf-8")
            interaction = self._client.interactions.create(
                model=self.config.model,
                input=[
                    {"type": "text", "text": prompt},
                    {
                        "type": "image",
                        "data": b64_jpeg,
                        "mime_type": "image/jpeg",
                    },
                ],
                response_format={
                    "type": "text",
                    "mime_type": "application/json",
                    "schema": _VERDICT_SCHEMA,
                },
                generation_config={"temperature": 0.1},
                timeout=self.config.timeout_seconds,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            parsed = json.loads(interaction.output_text or "{}")
            return {
                "status": (
                    "confirmed_intruder"
                    if parsed.get("is_human_intruder", True)
                    else "possible_false_positive"
                ),
                "is_human_intruder": bool(parsed.get("is_human_intruder", True)),
                "risk_level": str(parsed.get("risk_level", "medium")),
                "summary": str(parsed.get("summary", "Intruder activity observed.")),
                "gemini_latency_ms": round(elapsed_ms, 2),
            }
        except Exception as exc:  # pragma: no cover - network/API error fallback
            return {
                "status": "gemini_error",
                "is_human_intruder": True,
                "risk_level": "medium",
                "summary": f"Gemini verification failed ({exc}); raw YOLO alert preserved.",
                "gemini_latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                event, frame = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue

            ts_int = int(event.timestamp * 1000)
            fname = f"{event.stream_id}_{event.zone_name}_{ts_int}.jpg"
            snap_path = self.snapshot_dir / fname
            ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
            jpeg_bytes = buf.tobytes() if ok else b""
            if jpeg_bytes:
                snap_path.write_bytes(jpeg_bytes)

            verdict = self._verify_with_gemini(jpeg_bytes, event) if jpeg_bytes else {}
            record = {
                "stream_id": event.stream_id,
                "zone": event.zone_name,
                "track_id": event.detection.track_id,
                "confidence": round(event.detection.confidence, 3),
                "e2e_ms": round(event.e2e_ms, 2),
                "timestamp": event.timestamp,
                "snapshot": f"/snapshots/{fname}",
                **verdict,
            }

            with self._lock:
                self._recent.appendleft(record)
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record) + "\n")
