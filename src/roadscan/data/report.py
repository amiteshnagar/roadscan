"""Generate dataset summary metrics and an annotated sample grid figure."""

from __future__ import annotations

import json
import random
import statistics
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.patches as patches
import matplotlib.pyplot as plt
from PIL import Image

from roadscan.config import REPO_ROOT, ParamsConfig, load_params

CLASS_COLORS = {
    0: "#ef4444",  # D00 longitudinal crack
    1: "#f59e0b",  # D10 transverse crack
    2: "#8b5cf6",  # D20 alligator crack
    3: "#10b981",  # D40 pothole
}


def _summarize_dimension(values: list[int]) -> dict[str, int | float]:
    if not values:
        return {"min": 0, "median": 0.0, "max": 0}
    return {
        "min": min(values),
        "median": float(statistics.median(values)),
        "max": max(values),
    }


def _build_summary(metadata: dict[str, object], params: ParamsConfig) -> dict[str, object]:
    splits_raw: dict[str, dict[str, object]] = metadata["splits"]  # type: ignore[assignment]
    total_images = int(metadata["total_images"])  # type: ignore[arg-type]

    all_widths: list[int] = []
    all_heights: list[int] = []
    resolution_counts: Counter[str] = Counter()
    total_empty = 0
    total_class_counts: Counter[str] = Counter()
    splits_summary: dict[str, dict[str, object]] = {}

    for split_name, split_data in splits_raw.items():
        num_images = int(split_data["num_images"])  # type: ignore[arg-type]
        empty_images = int(split_data["empty_images"])  # type: ignore[arg-type]
        widths: list[int] = split_data["widths"]  # type: ignore[assignment]
        heights: list[int] = split_data["heights"]  # type: ignore[assignment]
        class_counts: dict[str, int] = split_data["class_counts"]  # type: ignore[assignment]

        all_widths.extend(widths)
        all_heights.extend(heights)
        for w, h in zip(widths, heights, strict=True):
            resolution_counts[f"{w}x{h}"] += 1

        total_empty += empty_images
        for code, count in class_counts.items():
            total_class_counts[code] += count

        splits_summary[split_name] = {
            "num_images": num_images,
            "empty_images": empty_images,
            "empty_ratio": round(empty_images / num_images, 4) if num_images else 0.0,
            "countries": split_data["countries"],
            "class_counts": class_counts,
        }

    return {
        "seed": metadata["seed"],
        "total_images": total_images,
        "total_boxes": sum(total_class_counts.values()),
        "empty_images": total_empty,
        "empty_ratio": round(total_empty / total_images, 4) if total_images else 0.0,
        "class_counts": {
            code: total_class_counts.get(code, 0) for code in sorted(params.classes.keys())
        },
        "image_sizes": {
            "width": _summarize_dimension(all_widths),
            "height": _summarize_dimension(all_heights),
            "top_resolutions": dict(resolution_counts.most_common(5)),
        },
        "ignored_class_counts": metadata["ignored_class_counts"],
        "degenerate_boxes_dropped": metadata["degenerate_boxes_dropped"],
        "missing_xml_count": metadata["missing_xml_count"],
        "smoke_counts": metadata["smoke_counts"],
        "splits": splits_summary,
    }


def _render_sample_grid(
    processed_dir: Path,
    output_path: Path,
    params: ParamsConfig,
) -> None:
    """Render a grid of training images overlaid with ground-truth YOLO boxes."""
    train_images_dir = processed_dir / "images" / "train"
    train_labels_dir = processed_dir / "labels" / "train"
    id_to_code = {spec.id: f"{code} ({spec.name})" for code, spec in params.classes.items()}

    all_images = sorted(p for p in train_images_dir.iterdir() if p.is_file())
    annotated = []
    for img_path in all_images:
        lbl_path = train_labels_dir / f"{img_path.stem}.txt"
        if lbl_path.exists() and lbl_path.read_text(encoding="utf-8").strip():
            annotated.append((img_path, lbl_path))

    pool = annotated if annotated else [(p, train_labels_dir / f"{p.stem}.txt") for p in all_images]
    rng = random.Random(params.project.seed)
    sample_count = min(params.data.report_sample_count, len(pool))
    chosen = rng.sample(pool, sample_count) if sample_count > 0 else []

    cols = 4
    rows = max(1, (len(chosen) + cols - 1) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(16, 4 * rows))
    axes_list = list(axes.flat) if hasattr(axes, "flat") else [axes]

    for ax in axes_list:
        ax.axis("off")

    for ax, (img_path, lbl_path) in zip(axes_list, chosen, strict=False):
        with Image.open(img_path) as img:
            rgb_img = img.convert("RGB")
            img_w, img_h = rgb_img.size
            ax.imshow(rgb_img)

        ax.set_title(img_path.stem, fontsize=9)
        if lbl_path.exists():
            lines = [
                line.strip()
                for line in lbl_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            for line in lines:
                cls_s, xc_s, yc_s, w_s, h_s = line.split()
                cls_id = int(cls_s)
                xc, yc, bw, bh = float(xc_s), float(yc_s), float(w_s), float(h_s)
                x1 = (xc - bw / 2.0) * img_w
                y1 = (yc - bh / 2.0) * img_h
                box_w = bw * img_w
                box_h = bh * img_h
                color = CLASS_COLORS.get(cls_id, "#38bdf8")
                rect = patches.Rectangle(
                    (x1, y1),
                    box_w,
                    box_h,
                    linewidth=2,
                    edgecolor=color,
                    facecolor="none",
                )
                ax.add_patch(rect)
                ax.text(
                    x1,
                    max(0.0, y1 - 4),
                    id_to_code.get(cls_id, str(cls_id)),
                    fontsize=7,
                    color="white",
                    bbox={"facecolor": color, "alpha": 0.85, "pad": 1.5, "edgecolor": "none"},
                )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def generate_report(
    params: ParamsConfig,
    processed_dir: Path | None = None,
    reports_dir: Path | None = None,
) -> tuple[Path, Path]:
    """Generate data_summary.json and sample_grid.png from processed dataset metadata."""
    resolved_processed = processed_dir or (REPO_ROOT / params.paths.processed_dir)
    resolved_reports = reports_dir or (REPO_ROOT / params.paths.reports_dir)

    metadata_path = resolved_processed / "split_metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    summary = _build_summary(metadata=metadata, params=params)

    resolved_reports.mkdir(parents=True, exist_ok=True)
    summary_path = resolved_reports / "data_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    grid_path = resolved_reports / "figures" / "sample_grid.png"
    _render_sample_grid(processed_dir=resolved_processed, output_path=grid_path, params=params)
    return summary_path, grid_path


def main() -> None:
    """CLI entrypoint for generating dataset report and sample grid."""
    params = load_params()
    summary_path, grid_path = generate_report(params)
    print(f"Data summary saved to {summary_path}")
    print(f"Sample grid saved to {grid_path}")


if __name__ == "__main__":
    main()
