"""Convert raw RDD2022 subsets to YOLO layout with seeded stratified train/val/test splits."""

from __future__ import annotations

import json
import shutil
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import yaml
from PIL import Image
from sklearn.model_selection import train_test_split

from roadscan.config import REPO_ROOT, ParamsConfig, load_params
from roadscan.data.download import _extract_train_subset
from roadscan.data.voc_to_yolo import ConversionResult, convert_voc_annotation, parse_voc_xml
from roadscan.utils.seed import set_seed


@dataclass(frozen=True)
class SampleRecord:
    """Single annotated image sample ready for split assignment."""

    sample_id: str
    country: str
    image_path: Path
    width: int
    height: int
    conversion: ConversionResult

    @property
    def target_codes(self) -> set[str]:
        """Return set of target RDD2022 class codes present in this sample."""
        return set(self.conversion.kept_counts.keys())


def _find_matching_xml(xml_dir: Path, image_path: Path) -> Path | None:
    candidate = xml_dir / f"{image_path.stem}.xml"
    return candidate if candidate.exists() else None


def discover_samples(
    raw_dir: Path,
    subsets: list[str],
    image_extensions: list[str],
    class_map: dict[str, int],
) -> tuple[list[SampleRecord], int]:
    """Scan raw subset directories, parse VOC XMLs, and convert labels to YOLO."""
    allowed_exts = {ext.lower() for ext in image_extensions}
    records: list[SampleRecord] = []
    missing_xml_count = 0

    for country in sorted(subsets):
        images_dir = raw_dir / country / "train" / "images"
        xmls_dir = raw_dir / country / "train" / "annotations" / "xmls"
        if not images_dir.exists():
            raise FileNotFoundError(f"Expected images directory not found: {images_dir}")

        image_paths = sorted(
            p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in allowed_exts
        )
        for img_path in image_paths:
            with Image.open(img_path) as img:
                width, height = img.size

            xml_path = _find_matching_xml(xmls_dir, img_path)
            if xml_path is None:
                missing_xml_count += 1
                conversion = ConversionResult(boxes=[])
            else:
                annotation = parse_voc_xml(xml_path, fallback_size=(width, height))
                # Always normalize against actual image dimensions on disk
                if annotation.width != width or annotation.height != height:
                    annotation = type(annotation)(
                        filename=annotation.filename,
                        width=width,
                        height=height,
                        objects=annotation.objects,
                    )
                conversion = convert_voc_annotation(annotation, class_map)

            sample_id = f"{country}_{img_path.stem}"
            records.append(
                SampleRecord(
                    sample_id=sample_id,
                    country=country,
                    image_path=img_path,
                    width=width,
                    height=height,
                    conversion=conversion,
                )
            )

    return records, missing_xml_count


def _build_strata(
    records: list[SampleRecord],
    min_count: int,
    include_country: bool = True,
) -> list[str]:
    """Assign each sample a stratification label based on country and rarest class."""
    global_counts: Counter[str] = Counter()
    for rec in records:
        global_counts.update(rec.conversion.kept_counts)

    raw_strata: list[str] = []
    for rec in records:
        prefix = f"{rec.country}:" if include_country else ""
        if not rec.target_codes:
            raw_strata.append(f"{prefix}empty")
        else:
            rarest_code = min(
                sorted(rec.target_codes),
                key=lambda code: (global_counts[code], code),
            )
            raw_strata.append(f"{prefix}{rarest_code}")

    stratum_counts = Counter(raw_strata)
    merged = [
        label
        if stratum_counts[label] >= min_count
        else (f"{label.split(':')[0]}:rare" if include_country else "rare")
        for label in raw_strata
    ]
    merged_counts = Counter(merged)
    return [label if merged_counts[label] >= min_count else "global:rare" for label in merged]


def _pick_valid_strata(
    records: list[SampleRecord],
    test_size: int | float,
    min_count: int,
) -> list[str] | None:
    """Choose the richest valid stratification vector that satisfies sklearn split constraints."""
    n_samples = len(records)
    n_test = int(round(n_samples * test_size)) if isinstance(test_size, float) else test_size
    n_train = n_samples - n_test

    for include_country in (True, False):
        strata = _build_strata(records, min_count=min_count, include_country=include_country)
        counts = Counter(strata)
        n_classes = len(counts)
        if (
            n_classes > 1
            and min(counts.values()) >= 2
            and n_train >= n_classes
            and n_test >= n_classes
        ):
            return strata
    return None


def stratified_split_records(
    records: list[SampleRecord],
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
    min_stratum_count: int = 3,
) -> dict[str, list[SampleRecord]]:
    """Split samples deterministically into train, val, and test splits."""
    if not records:
        raise ValueError("Cannot split empty sample list")

    indices = list(range(len(records)))
    val_test_ratio = val_ratio + test_ratio
    strata = _pick_valid_strata(records, test_size=val_test_ratio, min_count=min_stratum_count)

    train_idx, temp_idx = train_test_split(
        indices,
        test_size=val_test_ratio,
        random_state=seed,
        stratify=strata,
    )

    temp_records = [records[i] for i in temp_idx]
    relative_test = test_ratio / val_test_ratio
    temp_strata = _pick_valid_strata(temp_records, test_size=relative_test, min_count=2)
    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=relative_test,
        random_state=seed,
        stratify=temp_strata,
    )

    return {
        "train": [records[i] for i in train_idx],
        "val": [records[i] for i in val_idx],
        "test": [records[i] for i in test_idx],
    }


def _write_yolo_dataset(
    splits: dict[str, list[SampleRecord]],
    output_dir: Path,
    params: ParamsConfig,
) -> None:
    """Materialize YOLO images, labels, and data.yaml at output_dir."""
    if output_dir.exists():
        shutil.rmtree(output_dir)

    for split_name, split_records in splits.items():
        img_out_dir = output_dir / "images" / split_name
        lbl_out_dir = output_dir / "labels" / split_name
        img_out_dir.mkdir(parents=True, exist_ok=True)
        lbl_out_dir.mkdir(parents=True, exist_ok=True)

        for rec in split_records:
            dst_img = img_out_dir / f"{rec.sample_id}{rec.image_path.suffix.lower()}"
            dst_lbl = lbl_out_dir / f"{rec.sample_id}.txt"
            shutil.copy2(rec.image_path, dst_img)
            dst_lbl.write_text(rec.conversion.to_yolo_text(), encoding="utf-8")

    ordered_classes = sorted(params.classes.values(), key=lambda spec: spec.id)
    data_yaml = {
        "path": output_dir.resolve().as_posix(),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(ordered_classes),
        "names": {spec.id: spec.name for spec in ordered_classes},
    }
    (output_dir / "data.yaml").write_text(
        yaml.safe_dump(data_yaml, sort_keys=False),
        encoding="utf-8",
    )


def _select_smoke_splits(
    full_splits: dict[str, list[SampleRecord]],
    total_smoke_size: int,
    params: ParamsConfig,
) -> dict[str, list[SampleRecord]]:
    """Select a small stratified smoke-test subset from the full splits."""
    all_records = full_splits["train"] + full_splits["val"] + full_splits["test"]
    if len(all_records) <= total_smoke_size:
        return full_splits

    strata = _pick_valid_strata(all_records, test_size=total_smoke_size, min_count=2)
    _, smoke_idx = train_test_split(
        list(range(len(all_records))),
        test_size=total_smoke_size,
        random_state=params.project.seed,
        stratify=strata,
    )
    smoke_records = [all_records[i] for i in smoke_idx]
    return stratified_split_records(
        records=smoke_records,
        train_ratio=params.data.splits.train,
        val_ratio=params.data.splits.val,
        test_ratio=params.data.splits.test,
        seed=params.project.seed,
        min_stratum_count=2,
    )


def prepare_dataset(
    params: ParamsConfig,
    raw_dir: Path | None = None,
    processed_dir: Path | None = None,
) -> Path:
    """Run full VOC-to-YOLO conversion, splitting, and smoke subset generation."""
    set_seed(params.project.seed)

    resolved_raw = raw_dir or (REPO_ROOT / params.paths.raw_dir)
    resolved_processed = processed_dir or (REPO_ROOT / params.paths.processed_dir)
    class_map = {code: spec.id for code, spec in params.classes.items()}

    for subset in params.data.subsets:
        expected_images = resolved_raw / subset / "train" / "images"
        archive_path = resolved_raw / "archives" / f"{subset}.zip"
        if not expected_images.exists() and archive_path.exists():
            _extract_train_subset(archive_path, resolved_raw, subset)

    records, missing_xml_count = discover_samples(
        raw_dir=resolved_raw,
        subsets=params.data.subsets,
        image_extensions=params.data.image_extensions,
        class_map=class_map,
    )

    splits = stratified_split_records(
        records=records,
        train_ratio=params.data.splits.train,
        val_ratio=params.data.splits.val,
        test_ratio=params.data.splits.test,
        seed=params.project.seed,
        min_stratum_count=params.data.stratify_min_count,
    )
    _write_yolo_dataset(splits=splits, output_dir=resolved_processed, params=params)

    smoke_dir = resolved_processed / "smoke"
    smoke_splits = _select_smoke_splits(
        full_splits=splits,
        total_smoke_size=params.data.smoke_subset_size,
        params=params,
    )
    _write_yolo_dataset(splits=smoke_splits, output_dir=smoke_dir, params=params)

    ignored_total: Counter[str] = Counter()
    degenerate_total = 0
    split_metadata: dict[str, dict[str, object]] = {}
    for split_name, split_records in splits.items():
        class_counts: Counter[str] = Counter()
        country_counts: Counter[str] = Counter()
        empty_images = 0
        widths: list[int] = []
        heights: list[int] = []

        for rec in split_records:
            class_counts.update(rec.conversion.kept_counts)
            ignored_total.update(rec.conversion.ignored_counts)
            degenerate_total += rec.conversion.degenerate_count
            country_counts[rec.country] += 1
            widths.append(rec.width)
            heights.append(rec.height)
            if not rec.conversion.boxes:
                empty_images += 1

        split_metadata[split_name] = {
            "num_images": len(split_records),
            "empty_images": empty_images,
            "countries": dict(sorted(country_counts.items())),
            "class_counts": {
                code: class_counts.get(code, 0) for code in sorted(params.classes.keys())
            },
            "widths": widths,
            "heights": heights,
        }

    metadata_path = resolved_processed / "split_metadata.json"
    metadata_payload = {
        "seed": params.project.seed,
        "total_images": len(records),
        "missing_xml_count": missing_xml_count,
        "degenerate_boxes_dropped": degenerate_total,
        "ignored_class_counts": dict(sorted(ignored_total.items())),
        "smoke_counts": {k: len(v) for k, v in smoke_splits.items()},
        "splits": split_metadata,
    }
    metadata_path.write_text(json.dumps(metadata_payload, indent=2), encoding="utf-8")
    return resolved_processed / "data.yaml"


def main() -> None:
    """CLI entrypoint for dataset preparation."""
    params = load_params()
    data_yaml = prepare_dataset(params)
    print(f"Prepared YOLO dataset at {data_yaml}")


if __name__ == "__main__":
    main()
