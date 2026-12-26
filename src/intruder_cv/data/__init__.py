"""Dataset conversion, curation, deduplication, and auto-labeling utilities."""

from .converters import (
    DEFAULT_PERSON_ALIASES,
    YoloBox,
    convert_coco_json,
    convert_exdark_txt,
    convert_voc_xml,
    remap_yolo_file,
    xywh_to_yolo,
    xyxy_to_yolo,
)

__all__ = [
    "DEFAULT_PERSON_ALIASES",
    "YoloBox",
    "convert_coco_json",
    "convert_exdark_txt",
    "convert_voc_xml",
    "remap_yolo_file",
    "xywh_to_yolo",
    "xyxy_to_yolo",
]
