"""Unit tests for dataset curation, dHash deduplication, and stratified splitting."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from intruder_cv.data.curate import (
    CuratedSample,
    build_curated_dataset,
    compute_dhash_from_matrix,
    deduplicate_samples,
    hamming_distance,
    stratified_split,
)


class TestCurate(unittest.TestCase):
    def test_dhash_and_hamming_distance(self) -> None:
        grad_a = [[c * 20 for c in range(9)] for _ in range(8)]
        grad_b = [[255 - c * 20 for c in range(9)] for _ in range(8)]
        ha = compute_dhash_from_matrix(grad_a)
        hb = compute_dhash_from_matrix(grad_b)
        self.assertEqual(hamming_distance(ha, ha), 0)
        self.assertEqual(hamming_distance(ha, hb), 64)

    def test_deduplicate_prefers_positive_sample(self) -> None:
        neg = CuratedSample(Path("a.jpg"), None, "llvip", has_targets=False, box_count=0, dhash=1023)
        pos = CuratedSample(Path("b.jpg"), Path("b.txt"), "llvip", has_targets=True, box_count=2, dhash=1022)
        kept, dropped = deduplicate_samples([neg, pos], max_hamming_dist=2)
        self.assertEqual(dropped, 1)
        self.assertEqual(len(kept), 1)
        self.assertTrue(kept[0].has_targets)

    def test_stratified_split_preserves_counts(self) -> None:
        samples = [
            CuratedSample(Path(f"img_{i}.jpg"), None, "llvip" if i < 10 else "flir", True, 1, i)
            for i in range(20)
        ]
        splits = stratified_split(samples, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, seed=7)
        self.assertEqual(len(splits["train"]) + len(splits["val"]) + len(splits["test"]), 20)
        self.assertEqual(len(splits["train"]), 16)
        self.assertEqual(len(splits["val"]), 2)
        self.assertEqual(len(splits["test"]), 2)

    def test_build_curated_dataset_without_hashing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "raw_llvip"
            (src / "images").mkdir(parents=True)
            (src / "labels").mkdir(parents=True)
            for i in range(5):
                (src / "images" / f"f{i}.jpg").write_bytes(b"fakejpg")
                (src / "labels" / f"f{i}.txt").write_text("0 0.5 0.5 0.2 0.3\n", encoding="utf-8")
            out = root / "out"
            report = build_curated_dataset(
                source_dirs={"llvip": src},
                output_dir=out,
                compute_hashes=False,
            )
            self.assertEqual(report["total_curated"], 5)
            self.assertEqual(report["total_boxes"], 5)
            self.assertTrue((out / "dataset_report.json").exists())


if __name__ == "__main__":
    unittest.main()
