"""Annotation converters for unifying thermal & low-light datasets into YOLO format.

Supports:
- Pascal VOC XML (LLVIP, KAIST VOC exports, Roboflow VOC)
- COCO JSON (FLIR ADAS Thermal, standard COCO)
- ExDark .txt annotation format
- Existing YOLO .txt files (class remapping & filtering)
"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

DEFAULT_PERSON_ALIASES: frozenset[str] = frozenset(
    {
        "person",
        "people",
        "pedestrian",
        "pedestrians",
        "human",
        "intruder",
        "man",
        "woman",
        "child",
    }
)


@dataclass(frozen=True)
class YoloBox:
    """Normalized YOLO bounding box."""

    class_id: int
    xc: float
    yc: float
    w: float
    h: float

    def to_line(self) -> str:
        return f"{self.class_id} {self.xc:.6f} {self.yc:.6f} {self.w:.6f} {self.h:.6f}"


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


def xyxy_to_yolo(
    xmin: float,
    ymin: float,
    xmax: float,
    ymax: float,
    img_w: float,
    img_h: float,
    class_id: int = 0,
    min_box_px: float = 2.0,
) -> YoloBox | None:
    """Convert absolute [xmin, ymin, xmax, ymax] coordinates into a clipped YoloBox."""
    if img_w <= 0 or img_h <= 0:
        return None
    x1 = max(0.0, min(float(img_w), float(xmin)))
    y1 = max(0.0, min(float(img_h), float(ymin)))
    x2 = max(0.0, min(float(img_w), float(xmax)))
    y2 = max(0.0, min(float(img_h), float(ymax)))
    bw = x2 - x1
    bh = y2 - y1
    if bw < min_box_px or bh < min_box_px:
        return None
    xc = _clamp01(((x1 + x2) * 0.5) / img_w)
    yc = _clamp01(((y1 + y2) * 0.5) / img_h)
    nw = _clamp01(bw / img_w)
    nh = _clamp01(bh / img_h)
    return YoloBox(class_id=class_id, xc=xc, yc=yc, w=nw, h=nh)


def xywh_to_yolo(
    x: float,
    y: float,
    w: float,
    h: float,
    img_w: float,
    img_h: float,
    class_id: int = 0,
    min_box_px: float = 2.0,
) -> YoloBox | None:
    """Convert COCO-style [x_top_left, y_top_left, width, height] into YoloBox."""
    return xyxy_to_yolo(x, y, x + w, y + h, img_w, img_h, class_id=class_id, min_box_px=min_box_px)


def convert_voc_xml(
    xml_path: str | Path,
    person_aliases: Iterable[str] = DEFAULT_PERSON_ALIASES,
    target_class_id: int = 0,
) -> list[YoloBox]:
    """Parse a Pascal VOC XML annotation file (e.g. LLVIP) into YoloBoxes."""
    aliases = {a.strip().lower() for a in person_aliases}
    root = ET.parse(xml_path).getroot()
    size_node = root.find("size")
    if size_node is None:
        return []
    img_w = float(size_node.findtext("width", "0"))
    img_h = float(size_node.findtext("height", "0"))
    if img_w <= 0 or img_h <= 0:
        return []

    boxes: list[YoloBox] = []
    for obj in root.findall("object"):
        name = (obj.findtext("name") or "").strip().lower()
        if name not in aliases:
            continue
        bnd = obj.find("bndbox")
        if bnd is None:
            continue
        box = xyxy_to_yolo(
            xmin=float(bnd.findtext("xmin", "0")),
            ymin=float(bnd.findtext("ymin", "0")),
            xmax=float(bnd.findtext("xmax", "0")),
            ymax=float(bnd.findtext("ymax", "0")),
            img_w=img_w,
            img_h=img_h,
            class_id=target_class_id,
        )
        if box is not None:
            boxes.append(box)
    return boxes


def convert_coco_json(
    coco_json_path: str | Path,
    person_aliases: Iterable[str] = DEFAULT_PERSON_ALIASES,
    target_class_id: int = 0,
) -> dict[str, list[YoloBox]]:
    """Parse a COCO JSON file (e.g. FLIR ADAS Thermal) into {file_name: [YoloBox, ...]}."""
    aliases = {a.strip().lower() for a in person_aliases}
    payload = json.loads(Path(coco_json_path).read_text(encoding="utf-8"))

    valid_cat_ids = {
        int(cat["id"])
        for cat in payload.get("categories", [])
        if str(cat.get("name", "")).strip().lower() in aliases
    }

    images_by_id: dict[int, dict] = {
        int(img["id"]): img for img in payload.get("images", [])
    }
    result: dict[str, list[YoloBox]] = {
        str(img["file_name"]): [] for img in images_by_id.values() if "file_name" in img
    }

    for ann in payload.get("annotations", []):
        if int(ann.get("category_id", -1)) not in valid_cat_ids:
            continue
        img_meta = images_by_id.get(int(ann.get("image_id", -1)))
        if not img_meta:
            continue
        bbox = ann.get("bbox", [])
        if len(bbox) != 4:
            continue
        box = xywh_to_yolo(
            x=float(bbox[0]),
            y=float(bbox[1]),
            w=float(bbox[2]),
            h=float(bbox[3]),
            img_w=float(img_meta.get("width", 0)),
            img_h=float(img_meta.get("height", 0)),
            class_id=target_class_id,
        )
        if box is not None:
            result[str(img_meta["file_name"])].append(box)
    return result


def convert_exdark_txt(
    txt_path: str | Path,
    img_w: float,
    img_h: float,
    person_aliases: Iterable[str] = DEFAULT_PERSON_ALIASES,
    target_class_id: int = 0,
) -> list[YoloBox]:
    """Parse an ExDark bbGt annotation file into YoloBoxes."""
    aliases = {a.strip().lower() for a in person_aliases}
    boxes: list[YoloBox] = []
    for raw_line in Path(txt_path).read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("%"):
            continue
        parts = line.split()
        if len(parts) < 5:
            continue
        cls_name = parts[0].strip().lower()
        if cls_name not in aliases:
            continue
        try:
            x, y, w, h = (float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))
        except ValueError:
            continue
        box = xywh_to_yolo(x, y, w, h, img_w, img_h, class_id=target_class_id)
        if box is not None:
            boxes.append(box)
    return boxes


def remap_yolo_file(
    label_path: str | Path,
    allowed_source_ids: Iterable[int] = (0,),
    target_class_id: int = 0,
) -> list[YoloBox]:
    """Filter and remap an existing YOLO label file to a single target class."""
    allowed = {int(c) for c in allowed_source_ids}
    boxes: list[YoloBox] = []
    for raw_line in Path(label_path).read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = raw_line.strip().split()
        if len(parts) < 5:
            continue
        try:
            src_id = int(float(parts[0]))
            xc, yc, w, h = (float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))
        except ValueError:
            continue
        if src_id not in allowed:
            continue
        if w <= 0 or h <= 0:
            continue
        boxes.append(
            YoloBox(
                class_id=target_class_id,
                xc=_clamp01(xc),
                yc=_clamp01(yc),
                w=_clamp01(w),
                h=_clamp01(h),
            )
        )
    return boxes
