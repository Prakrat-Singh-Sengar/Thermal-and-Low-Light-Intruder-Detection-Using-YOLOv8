"""YOLOv8 inference & ByteTrack wrapper supporting PyTorch CUDA, ONNX, and TensorRT."""

from __future__ import annotations

import numpy as np
from ultralytics import YOLO

from intruder_cv.config import DetectorConfig
from intruder_cv.pipeline.intrusion import Detection


class IntruderDetector:
    """Real-time YOLOv8 detector with optional multi-object tracking."""

    def __init__(self, config: DetectorConfig) -> None:
        self.config = config
        self.model = YOLO(config.weights)
        self._is_pt = str(config.weights).lower().endswith(".pt")

    def warmup(self) -> None:
        """Run a single dummy pass to initialize CUDA/ONNX kernels before benchmarking."""
        dummy = np.zeros((self.config.imgsz, self.config.imgsz, 3), dtype=np.uint8)
        self.infer(dummy, track=False)

    def infer(self, frame: np.ndarray, track: bool | None = None) -> list[Detection]:
        """Run detection (and optional ByteTrack tracking) on a preprocessed BGR frame."""
        use_tracking = self.config.enable_tracking if track is None else track
        kwargs = {
            "source": frame,
            "imgsz": self.config.imgsz,
            "conf": self.config.conf_threshold,
            "iou": self.config.iou_threshold,
            "max_det": self.config.max_det,
            "classes": self.config.classes,
            "device": self.config.device,
            "verbose": False,
        }
        if self._is_pt and self.config.half and self.config.device != "cpu":
            kwargs["quantize"] = 16

        if use_tracking:
            results = self.model.track(
                **kwargs,
                persist=True,
                tracker=self.config.tracker_config,
            )
        else:
            results = self.model.predict(**kwargs)

        detections: list[Detection] = []
        for res in results:
            if res.boxes is None or len(res.boxes) == 0:
                continue
            xyxy = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            clss = res.boxes.cls.cpu().numpy()
            ids = (
                res.boxes.id.cpu().numpy()
                if res.boxes.id is not None
                else [None] * len(xyxy)
            )
            for box, conf, cls_id, tid in zip(xyxy, confs, clss, ids):
                detections.append(
                    Detection(
                        x1=float(box[0]),
                        y1=float(box[1]),
                        x2=float(box[2]),
                        y2=float(box[3]),
                        confidence=float(conf),
                        class_id=int(cls_id),
                        track_id=int(tid) if tid is not None else None,
                    )
                )
        return detections
