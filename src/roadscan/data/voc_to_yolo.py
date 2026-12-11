"""Pascal VOC XML annotation parser and YOLO bounding-box converter."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class VocObject:
    """Single bounding-box annotation parsed from a Pascal VOC XML file."""

    name: str
    xmin: float
    ymin: float
    xmax: float
    ymax: float


@dataclass(frozen=True)
class VocAnnotation:
    """Parsed Pascal VOC XML image metadata and object list."""

    filename: str
    width: int
    height: int
    objects: list[VocObject]


@dataclass(frozen=True)
class YoloBox:
    """Normalized YOLO bounding box (all coordinates in [0, 1])."""

    class_id: int
    x_center: float
    y_center: float
    width: float
    height: float

    def to_yolo_line(self) -> str:
        """Format box as a single YOLO label line."""
        return (
            f"{self.class_id} "
            f"{self.x_center:.6f} "
            f"{self.y_center:.6f} "
            f"{self.width:.6f} "
            f"{self.height:.6f}"
        )


@dataclass
class ConversionResult:
    """Result of converting a Pascal VOC annotation to YOLO format."""

    boxes: list[YoloBox]
    kept_counts: Counter[str] = field(default_factory=Counter)
    ignored_counts: Counter[str] = field(default_factory=Counter)
    degenerate_count: int = 0

    def to_yolo_text(self) -> str:
        """Serialize all converted YOLO boxes to label file text."""
        if not self.boxes:
            return ""
        return "\n".join(box.to_yolo_line() for box in self.boxes) + "\n"


def _parse_int_tag(parent: ET.Element, tag: str) -> int:
    node = parent.find(tag)
    if node is None or node.text is None:
        raise ValueError(f"Missing required XML tag <{tag}>")
    return int(float(node.text.strip()))


def _parse_float_tag(parent: ET.Element, tag: str) -> float:
    node = parent.find(tag)
    if node is None or node.text is None:
        raise ValueError(f"Missing required XML tag <{tag}>")
    return float(node.text.strip())


def parse_voc_xml(
    xml_path: Path,
    fallback_size: tuple[int, int] | None = None,
) -> VocAnnotation:
    """Parse a Pascal VOC XML annotation file into a VocAnnotation object."""
    tree = ET.parse(xml_path)
    root = tree.getroot()

    filename_node = root.find("filename")
    filename = (
        filename_node.text.strip()
        if filename_node is not None and filename_node.text
        else xml_path.stem
    )

    size_node = root.find("size")
    if size_node is not None:
        width = _parse_int_tag(size_node, "width")
        height = _parse_int_tag(size_node, "height")
    elif fallback_size is not None:
        width, height = fallback_size
    else:
        raise ValueError(f"Missing <size> in {xml_path} and no fallback_size provided")

    if (width <= 0 or height <= 0) and fallback_size is not None:
        width, height = fallback_size
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image dimensions ({width}x{height}) in {xml_path}")

    objects: list[VocObject] = []
    for obj_node in root.findall("object"):
        name_node = obj_node.find("name")
        bbox_node = obj_node.find("bndbox")
        if name_node is None or name_node.text is None or bbox_node is None:
            continue

        objects.append(
            VocObject(
                name=name_node.text.strip(),
                xmin=_parse_float_tag(bbox_node, "xmin"),
                ymin=_parse_float_tag(bbox_node, "ymin"),
                xmax=_parse_float_tag(bbox_node, "xmax"),
                ymax=_parse_float_tag(bbox_node, "ymax"),
            )
        )

    return VocAnnotation(
        filename=filename,
        width=width,
        height=height,
        objects=objects,
    )


def voc_box_to_yolo(
    obj: VocObject,
    img_width: int,
    img_height: int,
    class_map: dict[str, int],
) -> tuple[YoloBox | None, str]:
    """Convert one VOC box to normalized YOLO format.

    Returns ``(YoloBox, "kept")``, ``(None, "ignored")`` if class is outside
    ``class_map``, or ``(None, "degenerate")`` if clamped area is non-positive.
    """
    if obj.name not in class_map:
        return None, "ignored"

    if img_width <= 0 or img_height <= 0:
        raise ValueError(f"Image dimensions must be positive, got {img_width}x{img_height}")

    xmin = max(0.0, min(float(img_width), obj.xmin))
    xmax = max(0.0, min(float(img_width), obj.xmax))
    ymin = max(0.0, min(float(img_height), obj.ymin))
    ymax = max(0.0, min(float(img_height), obj.ymax))

    box_w = xmax - xmin
    box_h = ymax - ymin
    if box_w <= 0.0 or box_h <= 0.0:
        return None, "degenerate"

    x_center = (xmin + xmax) / (2.0 * img_width)
    y_center = (ymin + ymax) / (2.0 * img_height)
    norm_w = box_w / img_width
    norm_h = box_h / img_height

    return (
        YoloBox(
            class_id=class_map[obj.name],
            x_center=x_center,
            y_center=y_center,
            width=norm_w,
            height=norm_h,
        ),
        "kept",
    )


def convert_voc_annotation(
    annotation: VocAnnotation,
    class_map: dict[str, int],
) -> ConversionResult:
    """Convert all VOC objects in an annotation into YOLO boxes and track stats."""
    result = ConversionResult(boxes=[])
    for obj in annotation.objects:
        yolo_box, status = voc_box_to_yolo(
            obj=obj,
            img_width=annotation.width,
            img_height=annotation.height,
            class_map=class_map,
        )
        if status == "kept" and yolo_box is not None:
            result.boxes.append(yolo_box)
            result.kept_counts[obj.name] += 1
        elif status == "ignored":
            result.ignored_counts[obj.name] += 1
        else:
            result.degenerate_count += 1
    return result
