"""Unit tests for Pascal VOC XML parsing and YOLO bounding-box conversion."""

from pathlib import Path

import pytest

from roadscan.data.voc_to_yolo import (
    VocObject,
    convert_voc_annotation,
    parse_voc_xml,
    voc_box_to_yolo,
)

CLASS_MAP = {"D00": 0, "D10": 1, "D20": 2, "D40": 3}


def test_voc_box_to_yolo_exact_math() -> None:
    """Standard bounding box converts accurately to normalized YOLO coordinates."""
    obj = VocObject(name="D40", xmin=100, ymin=50, xmax=300, ymax=250)
    box, status = voc_box_to_yolo(obj, img_width=1000, img_height=500, class_map=CLASS_MAP)
    assert status == "kept"
    assert box is not None
    assert box.class_id == 3
    assert box.x_center == pytest.approx(0.2)
    assert box.y_center == pytest.approx(0.3)
    assert box.width == pytest.approx(0.2)
    assert box.height == pytest.approx(0.4)
    assert box.to_yolo_line() == "3 0.200000 0.300000 0.200000 0.400000"


def test_voc_box_to_yolo_clamps_out_of_bounds() -> None:
    """Coordinates outside image bounds are clamped into [0, width/height]."""
    obj = VocObject(name="D00", xmin=-20, ymin=-10, xmax=650, ymax=520)
    box, status = voc_box_to_yolo(obj, img_width=600, img_height=500, class_map=CLASS_MAP)
    assert status == "kept"
    assert box is not None
    assert box.class_id == 0
    assert box.x_center == pytest.approx(0.5)
    assert box.y_center == pytest.approx(0.5)
    assert box.width == pytest.approx(1.0)
    assert box.height == pytest.approx(1.0)


def test_voc_box_to_yolo_drops_ignored_and_degenerate() -> None:
    """Non-target classes are ignored and zero/negative-area boxes are dropped."""
    ignored_obj = VocObject(name="D44", xmin=10, ymin=10, xmax=50, ymax=50)
    box, status = voc_box_to_yolo(ignored_obj, img_width=600, img_height=600, class_map=CLASS_MAP)
    assert box is None
    assert status == "ignored"

    degenerate_obj = VocObject(name="D10", xmin=100, ymin=50, xmax=100, ymax=90)
    box2, status2 = voc_box_to_yolo(
        degenerate_obj, img_width=600, img_height=600, class_map=CLASS_MAP
    )
    assert box2 is None
    assert status2 == "degenerate"


def test_parse_and_convert_voc_xml(tmp_path: Path) -> None:
    """Parsing and converting a VOC XML handles mixed valid, ignored, and empty cases."""
    xml_path = tmp_path / "India_0001.xml"
    xml_path.write_text(
        """<annotation>
  <filename>India_0001.jpg</filename>
  <size>
    <width>800</width>
    <height>600</height>
    <depth>3</depth>
  </size>
  <object>
    <name>D20</name>
    <bndbox><xmin>80</xmin><ymin>60</ymin><xmax>240</xmax><ymax>180</ymax></bndbox>
  </object>
  <object>
    <name>D50</name>
    <bndbox><xmin>10</xmin><ymin>10</ymin><xmax>50</xmax><ymax>50</ymax></bndbox>
  </object>
  <object>
    <name>D00</name>
    <bndbox><xmin>300</xmin><ymin>200</ymin><xmax>300</xmax><ymax>250</ymax></bndbox>
  </object>
</annotation>""",
        encoding="utf-8",
    )

    annotation = parse_voc_xml(xml_path)
    assert annotation.filename == "India_0001.jpg"
    assert annotation.width == 800
    assert annotation.height == 600
    assert len(annotation.objects) == 3

    result = convert_voc_annotation(annotation, CLASS_MAP)
    assert len(result.boxes) == 1
    assert result.kept_counts == {"D20": 1}
    assert result.ignored_counts == {"D50": 1}
    assert result.degenerate_count == 1
    assert result.to_yolo_text() == "2 0.200000 0.200000 0.200000 0.200000\n"


def test_empty_annotation_produces_empty_yolo_text(tmp_path: Path) -> None:
    """Images with no target objects produce an empty YOLO label string."""
    xml_path = tmp_path / "Japan_0001.xml"
    xml_path.write_text(
        """<annotation>
  <filename>Japan_0001.jpg</filename>
  <size><width>640</width><height>640</height><depth>3</depth></size>
</annotation>""",
        encoding="utf-8",
    )
    annotation = parse_voc_xml(xml_path)
    result = convert_voc_annotation(annotation, CLASS_MAP)
    assert result.boxes == []
    assert result.to_yolo_text() == ""
