"""Low-latency threaded video ingestion with bounded drop-oldest frame queues."""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np


@dataclass
class FramePacket:
    """Captured video frame with monotonic timestamps for E2E latency measurement."""

    stream_id: str
    frame_id: int
    frame: np.ndarray
    captured_at_perf: float
    captured_at_wall: float
    ingest_ms: float


class VideoStreamReader:
    """Dedicated capture thread per stream that drops stale frames when inference lags."""

    def __init__(
        self,
        stream_id: str,
        source: str,
        queue_size: int = 2,
        target_fps: int = 30,
        loop_file: bool = True,
    ) -> None:
        self.stream_id = stream_id
        self.source = source
        self.queue_size = max(1, int(queue_size))
        self.target_fps = max(1, int(target_fps))
        self.loop_file = loop_file

        self._queue: queue.Queue[FramePacket] = queue.Queue(maxsize=self.queue_size)
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._frame_count = 0
        self._dropped_frames = 0
        self._is_file_source = not source.isdigit() and not source.startswith(
            ("rtsp://", "http://", "https://")
        )

    @property
    def dropped_frames(self) -> int:
        return self._dropped_frames

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._capture_loop, name=f"ingest-{self.stream_id}", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def read(self, timeout: float = 0.05) -> FramePacket | None:
        try:
            return self._queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def _open_capture(self) -> cv2.VideoCapture:
        src: Any = int(self.source) if self.source.isdigit() else self.source
        cap = cv2.VideoCapture(src)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def _capture_loop(self) -> None:
        cap = self._open_capture()
        frame_interval = 1.0 / float(self.target_fps)

        try:
            while not self._stop_event.is_set():
                t0 = time.perf_counter()
                ok, frame = cap.read()
                if not ok or frame is None:
                    if self._is_file_source and self.loop_file:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        continue
                    time.sleep(0.25)
                    cap.release()
                    cap = self._open_capture()
                    continue

                t1 = time.perf_counter()
                self._frame_count += 1
                packet = FramePacket(
                    stream_id=self.stream_id,
                    frame_id=self._frame_count,
                    frame=frame,
                    # Start E2E CV timing once the frame arrives from capture device
                    captured_at_perf=t1,
                    captured_at_wall=time.time(),
                    ingest_ms=0.0,
                )

                if self._queue.full():
                    try:
                        self._queue.get_nowait()
                        self._dropped_frames += 1
                    except queue.Empty:
                        pass
                self._queue.put_nowait(packet)

                if self._is_file_source:
                    elapsed = time.perf_counter() - t0
                    sleep_s = frame_interval - elapsed
                    if sleep_s > 0:
                        time.sleep(sleep_s)
        finally:
            cap.release()
