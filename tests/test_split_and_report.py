"""Unit tests for stratified dataset splitting and data report generation."""

import json
from pathlib import Path

from PIL import Image

from roadscan.config import load_params
from roadscan.data.report import generate_report
from roadscan.data.split import prepare_dataset


def _create_synthetic_raw_dataset(raw_dir: Path, count_per_country: int = 12) -> None:
    """Create a small synthetic RDD2022-style India + Japan dataset on disk."""
    damage_codes = ["D00", "D10", "D20", "D40", None]
    for country in ("India", "Japan"):
        img_dir = raw_dir / country / "train" / "images"
        xml_dir = raw_dir / country / "train" / "annotations" / "xmls"
        img_dir.mkdir(parents=True, exist_ok=True)
        xml_dir.mkdir(parents=True, exist_ok=True)

        for idx in range(count_per_country):
            stem = f"{country}_{idx:04d}"
            img_path = img_dir / f"{stem}.jpg"
            Image.new("RGB", (640, 480), color=(idx * 15 % 255, 100, 120)).save(img_path)

            code = damage_codes[idx % len(damage_codes)]
            object_xml = ""
            if code is not None:
                object_xml = (
                    f"<object><name>{code}</name>"
                    "<bndbox><xmin>64</xmin><ymin>48</ymin>"
                    "<xmax>192</xmax><ymax>144</ymax></bndbox></object>"
                )
            xml_path = xml_dir / f"{stem}.xml"
            xml_path.write_text(
                f"<annotation><filename>{stem}.jpg</filename>"
                "<size><width>640</width><height>480</height><depth>3</depth></size>"
                f"{object_xml}</annotation>",
                encoding="utf-8",
            )


def test_prepare_dataset_and_generate_report(tmp_path: Path) -> None:
    """End-to-end prepare_dataset and generate_report create expected outputs."""
    params = load_params()
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    reports_dir = tmp_path / "reports"
    _create_synthetic_raw_dataset(raw_dir, count_per_country=15)

    data_yaml = prepare_dataset(params, raw_dir=raw_dir, processed_dir=processed_dir)
    assert data_yaml.exists()
    assert (processed_dir / "smoke" / "data.yaml").exists()

    train_imgs = list((processed_dir / "images" / "train").glob("*.jpg"))
    val_imgs = list((processed_dir / "images" / "val").glob("*.jpg"))
    test_imgs = list((processed_dir / "images" / "test").glob("*.jpg"))
    assert len(train_imgs) + len(val_imgs) + len(test_imgs) == 30
    assert len(train_imgs) > len(val_imgs) > 0
    assert len(test_imgs) > 0

    # Determinism check: running again with same seed reproduces exact split file names
    processed_dir_2 = tmp_path / "processed_2"
    prepare_dataset(params, raw_dir=raw_dir, processed_dir=processed_dir_2)
    assert [p.name for p in sorted((processed_dir_2 / "images" / "test").glob("*.jpg"))] == [
        p.name for p in sorted(test_imgs)
    ]

    summary_path, grid_path = generate_report(
        params,
        processed_dir=processed_dir,
        reports_dir=reports_dir,
    )
    assert summary_path.exists()
    assert grid_path.exists()
    assert grid_path.stat().st_size > 0

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["total_images"] == 30
    assert summary["empty_images"] == 6
    assert summary["empty_ratio"] == 0.2
    assert set(summary["class_counts"].keys()) == {"D00", "D10", "D20", "D40"}
    assert summary["image_sizes"]["width"] == {"min": 640, "median": 640.0, "max": 640}
