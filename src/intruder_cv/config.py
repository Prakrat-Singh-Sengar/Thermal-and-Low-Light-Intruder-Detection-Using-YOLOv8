"""Configuration loading and validation utilities."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    import yaml
except ImportError:  # pragma: no cover - optional in bare stdlib test runs
    yaml = None


@dataclass
class ROIConfig:
    name: str
    polygon: list[tuple[float, float]]


@dataclass
class StreamConfig:
    id: str
    name: str
    source: str
    modality: str = "low_light"
    queue_size: int = 2
    target_fps: int = 30
    rois: list[ROIConfig] = field(default_factory=list)


@dataclass
class PreprocessConfig:
    target_width: int = 640
    target_height: int = 640
    enable_clahe: bool = True
    clahe_clip_limit: float = 2.5
    clahe_grid_size: int = 8
    enable_auto_gamma: bool = True
    target_mean_luma: float = 105.0
    enable_denoise: bool = False
    thermal_clahe_only: bool = True


@dataclass
class DetectorConfig:
    weights: str = "yolov8n.pt"
    device: str = "0"
    half: bool = True
    imgsz: int = 640
    conf_threshold: float = 0.35
    iou_threshold: float = 0.45
    max_det: int = 50
    classes: list[int] = field(default_factory=lambda: [0])
    enable_tracking: bool = True
    tracker_config: str = "bytetrack.yaml"


@dataclass
class IntrusionConfig:
    cooldown_seconds: float = 10.0
    min_box_area_ratio: float = 0.001


@dataclass
class GeminiConfig:
    enabled: bool = True
    model: str = "gemini-3.5-flash-lite"
    max_queue_size: int = 16
    timeout_seconds: float = 10.0
    output_dir: str = "alerts"


@dataclass
class ServerConfig:
    host: str = "127.0.0.1"
    port: int = 8000
    jpeg_quality: int = 80


@dataclass
class PipelineConfig:
    latency_budget_ms: float = 120.0
    streams: list[StreamConfig] = field(default_factory=list)
    preprocessing: PreprocessConfig = field(default_factory=PreprocessConfig)
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    intrusion: IntrusionConfig = field(default_factory=IntrusionConfig)
    gemini_verifier: GeminiConfig = field(default_factory=GeminiConfig)
    server: ServerConfig = field(default_factory=ServerConfig)


def _parse_stream(raw: dict[str, Any]) -> StreamConfig:
    rois = [
        ROIConfig(
            name=r["name"],
            polygon=[(float(p[0]), float(p[1])) for p in r["polygon"]],
        )
        for r in raw.get("rois", [])
    ]
    return StreamConfig(
        id=str(raw["id"]),
        name=str(raw.get("name", raw["id"])),
        source=str(raw["source"]),
        modality=str(raw.get("modality", "low_light")),
        queue_size=int(raw.get("queue_size", 2)),
        target_fps=int(raw.get("target_fps", 30)),
        rois=rois,
    )


def load_pipeline_config(path: str | Path) -> PipelineConfig:
    """Load pipeline configuration from a YAML file."""
    if yaml is None:
        raise RuntimeError("PyYAML is required to load YAML configs. Install pyyaml.")
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}

    return PipelineConfig(
        latency_budget_ms=float(data.get("latency_budget_ms", 120.0)),
        streams=[_parse_stream(s) for s in data.get("streams", [])],
        preprocessing=PreprocessConfig(**data.get("preprocessing", {})),
        detector=DetectorConfig(**data.get("detector", {})),
        intrusion=IntrusionConfig(**data.get("intrusion", {})),
        gemini_verifier=GeminiConfig(**data.get("gemini_verifier", {})),
        server=ServerConfig(**data.get("server", {})),
    )
