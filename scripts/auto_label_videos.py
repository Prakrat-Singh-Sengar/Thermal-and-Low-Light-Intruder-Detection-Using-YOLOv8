"""CLI to extract & auto-label raw thermal/low-light surveillance videos."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from intruder_cv.data.auto_label import auto_label_videos


def main() -> None:
    parser = argparse.ArgumentParser(description="Semi-automated pseudo-labeling for raw videos.")
    parser.add_argument("--videos", type=Path, required=True, help="Directory with raw videos.")
    parser.add_argument("--out", type=Path, default=Path("data/raw/custom"))
    parser.add_argument("--weights", type=str, default="yolov8s.pt")
    parser.add_argument("--stride", type=int, default=15)
    parser.add_argument("--device", type=str, default="0")
    args = parser.parse_args()

    manifest = auto_label_videos(
        video_dir=args.videos,
        output_dir=args.out,
        weights=args.weights,
        frame_stride=args.stride,
        device=args.device,
    )
    print(
        json.dumps(
            {
                "saved_images": manifest["saved_images"],
                "auto_labeled_boxes": manifest["auto_labeled_boxes"],
                "needs_human_review_count": manifest["needs_human_review_count"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
