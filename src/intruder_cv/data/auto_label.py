"""Semi-automated pseudo-labeling for raw unlabeled thermal and low-light videos."""

from __future__ import annotations

import json
from pathlib import Path


def auto_label_videos(
    video_dir: str | Path,
    output_dir: str | Path,
    weights: str = "yolov8s.pt",
    frame_stride: int = 15,
    conf_high: float = 0.55,
    conf_review: float = 0.25,
    device: str = "0",
    enhance_low_light: bool = True,
) -> dict:
    """Extract frames from raw videos and generate pseudo-labels + a review manifest.

    Frames with detections between `conf_review` and `conf_high` are flagged in
    `review_manifest.json` so you can quickly fix edge cases in CVAT/Label Studio
    instead of hand-labeling all frames.
    """
    import cv2
    from ultralytics import YOLO

    from intruder_cv.pipeline.preprocess import FramePreprocessor
    from intruder_cv.config import PreprocessConfig

    video_root = Path(video_dir)
    out_root = Path(output_dir)
    img_dir = out_root / "images"
    lbl_dir = out_root / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(weights)
    preprocessor = FramePreprocessor(PreprocessConfig(enable_denoise=False))
    video_exts = {".mp4", ".avi", ".mkv", ".mov", ".ts"}

    saved_images = 0
    total_boxes = 0
    needs_review: list[dict] = []

    for video_path in sorted(video_root.rglob("*")):
        if not video_path.is_file() or video_path.suffix.lower() not in video_exts:
            continue
        cap = cv2.VideoCapture(str(video_path))
        frame_idx = 0
        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx % frame_stride != 0:
                frame_idx += 1
                continue

            infer_frame = (
                preprocessor.enhance_for_inference(frame, modality="low_light")
                if enhance_low_light
                else frame
            )
            results = model.predict(
                infer_frame,
                conf=conf_review,
                classes=[0],
                device=device,
                verbose=False,
            )

            lines: list[str] = []
            low_conf_hits: list[float] = []
            h, w = frame.shape[:2]
            for res in results:
                if res.boxes is None:
                    continue
                for box in res.boxes:
                    conf = float(box.conf.item())
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    xc = ((x1 + x2) * 0.5) / w
                    yc = ((y1 + y2) * 0.5) / h
                    bw = (x2 - x1) / w
                    bh = (y2 - y1) / h
                    if conf >= conf_high:
                        lines.append(f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
                    else:
                        low_conf_hits.append(round(conf, 3))

            stem = f"{video_path.stem}_f{frame_idx:06d}"
            cv2.imwrite(str(img_dir / f"{stem}.jpg"), frame)
            (lbl_dir / f"{stem}.txt").write_text("\n".join(lines), encoding="utf-8")
            saved_images += 1
            total_boxes += len(lines)

            if low_conf_hits:
                needs_review.append(
                    {
                        "image": f"{stem}.jpg",
                        "uncertain_confidences": low_conf_hits,
                    }
                )
            frame_idx += 1
        cap.release()

    manifest = {
        "saved_images": saved_images,
        "auto_labeled_boxes": total_boxes,
        "needs_human_review_count": len(needs_review),
        "needs_review": needs_review,
    }
    (out_root / "review_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return manifest
