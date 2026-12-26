"""CLI to convert raw thermal/low-light datasets and curate a unified 40k YOLO dataset."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from PIL import Image

from intruder_cv.data.converters import (
    convert_coco_json,
    convert_exdark_txt,
    convert_voc_xml,
    remap_yolo_file,
)
from intruder_cv.data.curate import IMAGE_EXTENSIONS, build_curated_dataset


def _find_matching_image(img_root: Path, stem: str) -> Path | None:
    for ext in IMAGE_EXTENSIONS:
        candidate = img_root / f"{stem}{ext}"
        if candidate.exists():
            return candidate
    return None


def _resolve_llvip_root(raw_dir: Path) -> Path:
    """Handle both data/raw/llvip/{Annotations,infrared} and nested data/raw/llvip/LLVIP/."""
    if (raw_dir / "Annotations").exists():
        return raw_dir
    nested = raw_dir / "LLVIP"
    if (nested / "Annotations").exists():
        return nested
    return raw_dir


def prepare_llvip(raw_dir: Path, stage_dir: Path, include_visible: bool = True) -> dict[str, int]:
    """Convert LLVIP thermal/infrared (and optional visible low-light) VOC XML annotations into YOLO format."""
    root = _resolve_llvip_root(raw_dir)
    ann_dir = root / "Annotations"
    inf_dir = root / "infrared"
    vis_dir = root / "visible"
    if not ann_dir.exists() or not inf_dir.exists():
        return {"images": 0, "boxes": 0}
    out_img = stage_dir / "images"
    out_lbl = stage_dir / "labels"
    out_img.mkdir(parents=True, exist_ok=True)
    out_lbl.mkdir(parents=True, exist_ok=True)

    modalities: list[tuple[str, Path]] = [("ir", inf_dir)]
    if include_visible and vis_dir.exists():
        modalities.append(("vis", vis_dir))

    xml_files = sorted(ann_dir.glob("*.xml"))
    staged_images = 0
    total_boxes = 0

    for idx, xml_path in enumerate(xml_files, start=1):
        boxes = convert_voc_xml(xml_path)
        label_text = "\n".join(b.to_line() for b in boxes)

        for prefix, mod_dir in modalities:
            img_path = None
            for sub in ("train", "test", ""):
                base = mod_dir / sub if sub else mod_dir
                img_path = _find_matching_image(base, xml_path.stem)
                if img_path is not None:
                    break
            if img_path is None:
                continue
            stem = f"{prefix}_{xml_path.stem}"
            dst_lbl = out_lbl / f"{stem}.txt"
            dst_img = out_img / f"{stem}{img_path.suffix.lower()}"
            if not dst_lbl.exists():
                dst_lbl.write_text(label_text, encoding="utf-8")
            if not dst_img.exists():
                shutil.copy2(img_path, dst_img)
            staged_images += 1
            total_boxes += len(boxes)

        if idx % 2500 == 0 or idx == len(xml_files):
            print(f"[LLVIP] Processed {idx}/{len(xml_files)} XML annotations ({staged_images} images staged)")

    return {"images": staged_images, "boxes": total_boxes}


def prepare_flir_coco(raw_dir: Path, stage_dir: Path) -> None:
    """Convert FLIR ADAS Thermal COCO JSON into YOLO format."""
    out_img = stage_dir / "images"
    out_lbl = stage_dir / "labels"
    out_img.mkdir(parents=True, exist_ok=True)
    out_lbl.mkdir(parents=True, exist_ok=True)

    for json_path in sorted(raw_dir.rglob("*.json")):
        if "coco" not in json_path.name.lower() and "thermal" not in json_path.name.lower():
            continue
        try:
            mapping = convert_coco_json(json_path)
        except Exception:
            continue
        data_root = json_path.parent
        for rel_name, boxes in mapping.items():
            img_path = data_root / rel_name
            if not img_path.exists():
                img_path = raw_dir / rel_name
            if not img_path.exists():
                continue
            safe_stem = Path(rel_name).stem
            (out_lbl / f"{safe_stem}.txt").write_text(
                "\n".join(b.to_line() for b in boxes), encoding="utf-8"
            )
            dst = out_img / f"{safe_stem}{img_path.suffix.lower()}"
            if not dst.exists():
                dst.write_bytes(img_path.read_bytes())


def _resolve_exdark_dirs(raw_dir: Path) -> tuple[Path | None, Path | None]:
    """Handle both images/annotations and ExDark/ExDark_Annno layouts."""
    img_candidates = [raw_dir / "images", raw_dir / "ExDark"]
    ann_candidates = [raw_dir / "annotations", raw_dir / "ExDark_Annno", raw_dir / "ExDark_Anno"]
    img_root = next((p for p in img_candidates if p.is_dir()), None)
    ann_root = next((p for p in ann_candidates if p.is_dir()), None)
    return img_root, ann_root


def prepare_exdark(raw_dir: Path, stage_dir: Path) -> dict[str, int]:
    """Convert ExDark low-light dataset annotations into YOLO format."""
    img_root, ann_root = _resolve_exdark_dirs(raw_dir)
    if img_root is None or ann_root is None:
        return {"images": 0, "positives": 0, "boxes": 0}
    out_img = stage_dir / "images"
    out_lbl = stage_dir / "labels"
    out_img.mkdir(parents=True, exist_ok=True)
    out_lbl.mkdir(parents=True, exist_ok=True)

    # Index all images once by lower-cased stem for fast matching
    img_index: dict[str, Path] = {}
    for p in img_root.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
            img_index[p.stem.lower()] = p

    staged_images = 0
    positives = 0
    total_boxes = 0

    for txt_path in sorted(ann_root.rglob("*.txt")):
        # Strip trailing .txt and original image extension (e.g. 2015_00001.png.txt -> 2015_00001)
        without_txt = txt_path.name[:-4] if txt_path.name.lower().endswith(".txt") else txt_path.name
        stem = Path(without_txt).stem
        img_path = img_index.get(stem.lower())
        if img_path is None:
            continue
        try:
            with Image.open(img_path) as im:
                w, h = im.size
        except Exception:
            continue
        boxes = convert_exdark_txt(txt_path, img_w=w, img_h=h)
        dst_lbl = out_lbl / f"{stem}.txt"
        dst_img = out_img / f"{stem}{img_path.suffix.lower()}"
        dst_lbl.write_text("\n".join(b.to_line() for b in boxes), encoding="utf-8")
        if not dst_img.exists():
            shutil.copy2(img_path, dst_img)
        staged_images += 1
        if boxes:
            positives += 1
            total_boxes += len(boxes)

    return {"images": staged_images, "positives": positives, "boxes": total_boxes}


def prepare_yolo_source(raw_dir: Path, stage_dir: Path, person_class_ids: tuple[int, ...] = (0,)) -> None:
    """Remap an existing YOLO-formatted folder (e.g., KAIST/Roboflow/custom) to class 0."""
    if not raw_dir.exists():
        return
    out_img = stage_dir / "images"
    out_lbl = stage_dir / "labels"
    out_img.mkdir(parents=True, exist_ok=True)
    out_lbl.mkdir(parents=True, exist_ok=True)

    for img_path in sorted(raw_dir.rglob("*")):
        if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        lbl_candidates = [
            img_path.with_suffix(".txt"),
            Path(str(img_path).replace("\\images\\", "\\labels\\").replace("/images/", "/labels/")).with_suffix(".txt"),
        ]
        lbl_src = next((p for p in lbl_candidates if p.exists()), None)
        boxes = remap_yolo_file(lbl_src, allowed_source_ids=person_class_ids) if lbl_src else []
        (out_lbl / f"{img_path.stem}.txt").write_text(
            "\n".join(b.to_line() for b in boxes), encoding="utf-8"
        )
        dst = out_img / img_path.name
        if not dst.exists():
            dst.write_bytes(img_path.read_bytes())


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare unified 40k thermal & low-light dataset.")
    parser.add_argument("--raw-root", type=Path, default=Path("data/raw"))
    parser.add_argument("--stage-root", type=Path, default=Path("data/staged"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed/unified_40k"))
    parser.add_argument("--max-images", type=int, default=40000)
    parser.add_argument("--hamming-thresh", type=int, default=4)
    parser.add_argument("--llvip-ir-only", action="store_true", help="Use only LLVIP infrared images (skip paired visible).")
    parser.add_argument("--stage-only", action="store_true", help="Convert raw datasets to data/staged/ without running final merge/dedup.")
    args = parser.parse_args()

    llvip_stats = prepare_llvip(
        args.raw_root / "llvip",
        args.stage_root / "llvip",
        include_visible=not args.llvip_ir_only,
    )
    print(f"[LLVIP] Done: {llvip_stats}")
    prepare_flir_coco(args.raw_root / "flir", args.stage_root / "flir")
    prepare_exdark(args.raw_root / "exdark", args.stage_root / "exdark")
    prepare_yolo_source(args.raw_root / "kaist_yolo", args.stage_root / "kaist")
    prepare_yolo_source(args.raw_root / "custom", args.stage_root / "custom")

    if args.stage_only:
        print("Staging complete (--stage-only set).")
        return

    source_dirs = {
        "llvip": args.stage_root / "llvip",
        "flir": args.stage_root / "flir",
        "exdark": args.stage_root / "exdark",
        "kaist": args.stage_root / "kaist",
        "custom": args.stage_root / "custom",
    }
    report = build_curated_dataset(
        source_dirs=source_dirs,
        output_dir=args.out_dir,
        max_hamming_dist=args.hamming_thresh,
        max_total_images=args.max_images,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
