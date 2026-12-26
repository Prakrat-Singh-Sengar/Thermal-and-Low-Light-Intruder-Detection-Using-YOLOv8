"""Dataset curation: perceptual deduplication, validation, stratified splitting, and reporting."""

from __future__ import annotations

import json
import random
import shutil
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

try:
    from PIL import Image
except ImportError:  # pragma: no cover - optional for pure-logic unit tests
    Image = None

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


@dataclass(frozen=True)
class CuratedSample:
    """Single image-label pair tagged with its dataset source."""

    image_path: Path
    label_path: Path | None
    source_name: str
    has_targets: bool
    box_count: int
    dhash: int | None = None


def compute_dhash_from_matrix(gray_9x8: Sequence[Sequence[int]]) -> int:
    """Compute a 64-bit difference hash (dHash) from a 9-wide by 8-tall grayscale matrix."""
    if len(gray_9x8) != 8 or any(len(row) != 9 for row in gray_9x8):
        raise ValueError("gray_9x8 must be shape 8 rows x 9 cols")
    bits = 0
    bit_index = 0
    for row in gray_9x8:
        for col in range(8):
            if row[col] > row[col + 1]:
                bits |= 1 << bit_index
            bit_index += 1
    return bits


def hamming_distance(hash_a: int, hash_b: int) -> int:
    """Return Hamming distance between two 64-bit integer hashes."""
    return (hash_a ^ hash_b).bit_count()


def compute_dhash_file(image_path: str | Path) -> int:
    """Compute 64-bit dHash for an image file using Pillow."""
    if Image is None:
        raise RuntimeError("Pillow is required to compute image dHash values.")
    with Image.open(image_path) as img:
        resized = img.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
        pixels = list(resized.getdata())
    matrix = [pixels[r * 9 : (r + 1) * 9] for r in range(8)]
    return compute_dhash_from_matrix(matrix)


def count_yolo_boxes(label_path: str | Path | None) -> int:
    """Count valid non-empty YOLO bounding-box lines in a label file."""
    if label_path is None:
        return 0
    path = Path(label_path)
    if not path.exists():
        return 0
    count = 0
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if len(line.strip().split()) >= 5:
            count += 1
    return count


def deduplicate_samples(
    samples: Sequence[CuratedSample],
    max_hamming_dist: int = 4,
) -> tuple[list[CuratedSample], int]:
    """Remove near-duplicate frames using dHash Hamming distance.

    When samples do not yet have `dhash` populated, keeps them untouched.
    Prefers keeping samples that contain targets when duplicates collide.
    """
    kept: list[CuratedSample] = []
    kept_hashes: list[int] = []
    seen_exact: set[int] = set()
    dropped = 0

    # Sort labeled samples first so positive detections win duplicate ties
    ordered = sorted(samples, key=lambda s: (not s.has_targets, -s.box_count))
    for sample in ordered:
        if sample.dhash is None:
            kept.append(sample)
            continue
        if max_hamming_dist == 0:
            if sample.dhash in seen_exact:
                dropped += 1
                continue
            seen_exact.add(sample.dhash)
            kept.append(sample)
            continue
        is_dup = any(hamming_distance(sample.dhash, h) <= max_hamming_dist for h in kept_hashes)
        if is_dup:
            dropped += 1
            continue
        kept.append(sample)
        kept_hashes.append(sample.dhash)

    return kept, dropped


def stratified_split(
    samples: Sequence[CuratedSample],
    train_ratio: float = 0.80,
    val_ratio: float = 0.10,
    test_ratio: float = 0.10,
    seed: int = 42,
) -> dict[str, list[CuratedSample]]:
    """Split samples into train/val/test stratified by (source_name, has_targets)."""
    total_ratio = train_ratio + val_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {total_ratio:.4f}")

    rng = random.Random(seed)
    buckets: dict[tuple[str, bool], list[CuratedSample]] = defaultdict(list)
    for sample in samples:
        buckets[(sample.source_name, sample.has_targets)].append(sample)

    splits: dict[str, list[CuratedSample]] = {"train": [], "val": [], "test": []}
    for _, items in sorted(buckets.items()):
        shuffled = list(items)
        rng.shuffle(shuffled)
        n = len(shuffled)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)
        # Ensure small non-empty buckets keep at least 1 train sample
        if n > 0 and n_train == 0:
            n_train = 1
        splits["train"].extend(shuffled[:n_train])
        splits["val"].extend(shuffled[n_train : n_train + n_val])
        splits["test"].extend(shuffled[n_train + n_val :])

    return splits


def build_curated_dataset(
    source_dirs: dict[str, Path],
    output_dir: Path,
    max_hamming_dist: int = 4,
    max_negative_ratio: float = 0.15,
    max_total_images: int | None = 40000,
    train_ratio: float = 0.80,
    val_ratio: float = 0.10,
    test_ratio: float = 0.10,
    seed: int = 42,
    compute_hashes: bool = True,
    copy_files: bool = True,
) -> dict:
    """Merge multiple YOLO-formatted source folders into one curated, deduplicated dataset.

    Each source folder in `source_dirs` is expected to contain `images/` and `labels/`
    (or flat image + .txt pairs).
    """
    collected: list[CuratedSample] = []

    for source_name, root in source_dirs.items():
        if not root.exists():
            continue
        img_dir = root / "images" if (root / "images").is_dir() else root
        lbl_dir = root / "labels" if (root / "labels").is_dir() else root

        for img_path in sorted(img_dir.rglob("*")):
            if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            rel = img_path.relative_to(img_dir)
            lbl_path = (lbl_dir / rel).with_suffix(".txt")
            if not lbl_path.exists():
                lbl_path = lbl_dir / f"{img_path.stem}.txt"
            box_count = count_yolo_boxes(lbl_path if lbl_path.exists() else None)
            dhash = None
            if compute_hashes:
                try:
                    dhash = compute_dhash_file(img_path)
                except Exception:
                    # Skip unreadable/corrupt images cleanly
                    continue
            collected.append(
                CuratedSample(
                    image_path=img_path,
                    label_path=lbl_path if lbl_path.exists() else None,
                    source_name=source_name,
                    has_targets=box_count > 0,
                    box_count=box_count,
                    dhash=dhash,
                )
            )

    deduped, dropped_dups = deduplicate_samples(collected, max_hamming_dist=max_hamming_dist)

    positives = [s for s in deduped if s.has_targets]
    negatives = [s for s in deduped if not s.has_targets]

    rng = random.Random(seed)
    max_negatives = int(len(positives) * max_negative_ratio) if positives else len(negatives)
    if len(negatives) > max_negatives:
        rng.shuffle(negatives)
        negatives = negatives[:max_negatives]

    curated = positives + negatives
    if max_total_images is not None and len(curated) > max_total_images:
        rng.shuffle(curated)
        curated = curated[:max_total_images]

    splits = stratified_split(
        curated,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )

    if copy_files:
        for split_name, split_samples in splits.items():
            out_img_dir = output_dir / "images" / split_name
            out_lbl_dir = output_dir / "labels" / split_name
            out_img_dir.mkdir(parents=True, exist_ok=True)
            out_lbl_dir.mkdir(parents=True, exist_ok=True)
            for idx, sample in enumerate(split_samples):
                stem = f"{sample.source_name}_{idx:06d}_{sample.image_path.stem}"
                dst_img = out_img_dir / f"{stem}{sample.image_path.suffix.lower()}"
                dst_lbl = out_lbl_dir / f"{stem}.txt"
                shutil.copy2(sample.image_path, dst_img)
                if sample.label_path and sample.label_path.exists():
                    shutil.copy2(sample.label_path, dst_lbl)
                else:
                    dst_lbl.write_text("", encoding="utf-8")

    per_source: dict[str, dict[str, int]] = defaultdict(lambda: {"images": 0, "boxes": 0})
    for sample in curated:
        per_source[sample.source_name]["images"] += 1
        per_source[sample.source_name]["boxes"] += sample.box_count

    report = {
        "total_scanned": len(collected),
        "dropped_duplicates": dropped_dups,
        "total_curated": len(curated),
        "positives": len([s for s in curated if s.has_targets]),
        "negatives": len([s for s in curated if not s.has_targets]),
        "total_boxes": sum(s.box_count for s in curated),
        "splits": {k: len(v) for k, v in splits.items()},
        "per_source": dict(per_source),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "dataset_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report
