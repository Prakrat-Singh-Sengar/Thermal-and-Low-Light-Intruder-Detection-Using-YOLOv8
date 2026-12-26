"""Export trained YOLOv8 weights (.pt) to ONNX or TensorRT FP16 (.engine) for RTX 3050."""

from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(description="Export YOLOv8 weights for fast local inference.")
    parser.add_argument("--weights", type=Path, required=True, help="Path to trained best.pt")
    parser.add_argument("--format", type=str, default="onnx", choices=["onnx", "engine"])
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--half", action="store_true", default=True)
    parser.add_argument("--device", type=str, default="0")
    args = parser.parse_args()

    model = YOLO(str(args.weights))
    exported_path = model.export(
        format=args.format,
        imgsz=args.imgsz,
        quantize=16 if args.half else None,
        simplify=True,
        device=args.device,
    )
    print(f"Exported model saved to: {exported_path}")


if __name__ == "__main__":
    main()
