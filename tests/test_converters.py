"""Unit tests for dataset annotation converters."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from intruder_cv.data.converters import (
    convert_coco_json,
    convert_exdark_txt,
    convert_voc_xml,
    remap_yolo_file,
    xywh_to_yolo,
    xyxy_to_yolo,
)


class TestConverters(unittest.TestCase):
    def test_xyxy_to_yolo_clips_and_normalizes(self) -> None:
        box = xyxy_to_yolo(-10, 50, 110, 150, img_w=200, img_h=200)
        self.assertIsNotNone(box)
        assert box is not None
        self.assertEqual(box.class_id, 0)
        self.assertAlmostEqual(box.xc, 0.275, places=4)
        self.assertAlmostEqual(box.yc, 0.500, places=4)
        self.assertAlmostEqual(box.w, 0.550, places=4)
        self.assertAlmostEqual(box.h, 0.500, places=4)

    def test_xywh_rejects_tiny_boxes(self) -> None:
        self.assertIsNone(xywh_to_yolo(10, 10, 1, 1, img_w=640, img_h=480))

    def test_convert_voc_xml_filters_person_only(self) -> None:
        xml_content = """
        <annotation>
          <size><width>640</width><height>480</height></size>
          <object>
            <name>person</name>
            <bndbox><xmin>100</xmin><ymin>100</ymin><xmax>200</xmax><ymax>300</ymax></bndbox>
          </object>
          <object>
            <name>car</name>
            <bndbox><xmin>10</xmin><ymin>10</ymin><xmax>100</xmax><ymax>100</ymax></bndbox>
          </object>
        </annotation>
        """
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "sample.xml"
            p.write_text(xml_content, encoding="utf-8")
            boxes = convert_voc_xml(p)
        self.assertEqual(len(boxes), 1)
        self.assertAlmostEqual(boxes[0].xc, 150 / 640, places=4)

    def test_convert_coco_json(self) -> None:
        payload = {
            "categories": [{"id": 1, "name": "person"}, {"id": 3, "name": "car"}],
            "images": [{"id": 10, "file_name": "thermal_01.jpg", "width": 640, "height": 512}],
            "annotations": [
                {"image_id": 10, "category_id": 1, "bbox": [64, 128, 64, 128]},
                {"image_id": 10, "category_id": 3, "bbox": [10, 10, 50, 50]},
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "coco.json"
            p.write_text(json.dumps(payload), encoding="utf-8")
            out = convert_coco_json(p)
        self.assertIn("thermal_01.jpg", out)
        self.assertEqual(len(out["thermal_01.jpg"]), 1)
        self.assertAlmostEqual(out["thermal_01.jpg"][0].xc, 96 / 640, places=4)

    def test_convert_exdark_txt(self) -> None:
        txt = "% bbGt version=3\nPeople 100 50 80 200 0 0 0 0 0 0 0\nDog 10 10 20 20 0 0 0 0 0 0 0\n"
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "night.txt"
            p.write_text(txt, encoding="utf-8")
            boxes = convert_exdark_txt(p, img_w=640, img_h=480)
        self.assertEqual(len(boxes), 1)
        self.assertAlmostEqual(boxes[0].w, 80 / 640, places=4)

    def test_remap_yolo_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "lbl.txt"
            p.write_text("2 0.5 0.5 0.2 0.2\n1 0.3 0.4 0.1 0.2\n", encoding="utf-8")
            boxes = remap_yolo_file(p, allowed_source_ids=(1,), target_class_id=0)
        self.assertEqual(len(boxes), 1)
        self.assertEqual(boxes[0].class_id, 0)
        self.assertAlmostEqual(boxes[0].xc, 0.3, places=4)


if __name__ == "__main__":
    unittest.main()
