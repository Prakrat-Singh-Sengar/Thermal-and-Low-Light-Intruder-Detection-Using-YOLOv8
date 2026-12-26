"""Polygon ROI intrusion logic and per-track alert cooldown deduplication."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class Detection:
    """Single detected object in pixel coordinates."""

    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    class_id: int = 0
    track_id: int | None = None

    @property
    def foot_point(self) -> tuple[float, float]:
        """Bottom-center anchor point (ground contact) for accurate zone checks."""
        return ((self.x1 + self.x2) * 0.5, self.y2)

    @property
    def center_point(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) * 0.5, (self.y1 + self.y2) * 0.5)

    def area_ratio(self, frame_w: int, frame_h: int) -> float:
        if frame_w <= 0 or frame_h <= 0:
            return 0.0
        area = max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)
        return area / float(frame_w * frame_h)


@dataclass(frozen=True)
class IntrusionZone:
    """Restricted polygonal region defined in normalized [0, 1] coordinates."""

    name: str
    polygon: tuple[tuple[float, float], ...]


@dataclass(frozen=True)
class IntrusionEvent:
    """Triggered intrusion alert ready for logging and async Gemini verification."""

    stream_id: str
    zone_name: str
    detection: Detection
    timestamp: float
    e2e_ms: float


def point_in_polygon(x: float, y: float, polygon: Sequence[tuple[float, float]]) -> bool:
    """Ray-casting point-in-polygon check."""
    n = len(polygon)
    if n < 3:
        return False
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        intersects = ((yi > y) != (yj > y)) and (
            x < (xj - xi) * (y - yi) / ((yj - yi) if (yj - yi) != 0 else 1e-12) + xi
        )
        if intersects:
            inside = not inside
        j = i
    return inside


class IntrusionEvaluator:
    """Evaluates detections against normalized ROIs with alert cooldowns."""

    def __init__(
        self,
        zones_by_stream: dict[str, list[IntrusionZone]] | None = None,
        cooldown_seconds: float = 10.0,
        min_box_area_ratio: float = 0.001,
    ) -> None:
        self.zones_by_stream = zones_by_stream or {}
        self.cooldown_seconds = float(cooldown_seconds)
        self.min_box_area_ratio = float(min_box_area_ratio)
        self._last_alert: dict[tuple[str, str, int], float] = {}

    def update_zones(self, stream_id: str, zones: list[IntrusionZone]) -> None:
        self.zones_by_stream[stream_id] = zones

    def evaluate(
        self,
        stream_id: str,
        detections: Sequence[Detection],
        frame_w: int,
        frame_h: int,
        e2e_ms: float = 0.0,
        now: float | None = None,
    ) -> list[IntrusionEvent]:
        """Return newly triggered intrusion events respecting ROI and cooldown rules."""
        if frame_w <= 0 or frame_h <= 0:
            return []
        zones = self.zones_by_stream.get(stream_id, [])
        ts = time.time() if now is None else float(now)
        events: list[IntrusionEvent] = []

        for det in detections:
            if det.area_ratio(frame_w, frame_h) < self.min_box_area_ratio:
                continue

            fx, fy = det.foot_point
            nx = fx / float(frame_w)
            ny = fy / float(frame_h)
            cx, cy = det.center_point
            ncx = cx / float(frame_w)
            ncy = cy / float(frame_h)

            matched_zones: list[str] = []
            if not zones:
                matched_zones.append("full_frame")
            else:
                for zone in zones:
                    if point_in_polygon(nx, ny, zone.polygon) or point_in_polygon(
                        ncx, ncy, zone.polygon
                    ):
                        matched_zones.append(zone.name)

            track_key = det.track_id if det.track_id is not None else -1
            for zone_name in matched_zones:
                key = (stream_id, zone_name, track_key)
                prev = self._last_alert.get(key)
                if prev is not None and (ts - prev) < self.cooldown_seconds:
                    continue
                self._last_alert[key] = ts
                events.append(
                    IntrusionEvent(
                        stream_id=stream_id,
                        zone_name=zone_name,
                        detection=det,
                        timestamp=ts,
                        e2e_ms=e2e_ms,
                    )
                )

        return events
