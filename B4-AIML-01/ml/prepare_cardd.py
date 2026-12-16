"""Convert CarDD COCO annotations to deduplicated Ultralytics YOLO segmentation format."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from common import (
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    cluster_near_duplicates,
    fingerprint_image,
    place_file,
    write_json,
    write_yolo_data_yaml,
)

SPLIT_MAP = {
    "train": "train2017",
    "val": "val2017",
    "test": "test2017",
}

# Priority keeps official train > val > test if a duplicate crosses split boundaries.
SPLIT_PRIORITY = {"train": 0, "val": 1, "test": 2}


def _coco_polygon_to_yolo_line(
    class_idx: int,
    polygon: list[float],
    width: int,
    height: int,
) -> str | None:
    """Normalize a single COCO polygon [x1, y1, ...] into a YOLO segmentation row."""
    if len(polygon) < 6 or len(polygon) % 2 != 0 or width <= 0 or height <= 0:
        return None
    coords: list[str] = []
    for i in range(0, len(polygon), 2):
        x = min(max(polygon[i] / width, 0.0), 1.0)
        y = min(max(polygon[i + 1] / height, 0.0), 1.0)
        coords.append(f"{x:.6f}")
        coords.append(f"{y:.6f}")
    return f"{class_idx} " + " ".join(coords)


def convert_cardd(
    raw_dir: Path,
    out_dir: Path,
    max_hamming: int = 4,
    file_mode: str = "copy",
) -> dict[str, Any]:
    """Convert CarDD COCO splits to YOLO segmentation while preventing cross-split leakage."""
    if not raw_dir.exists():
        raise FileNotFoundError(f"CarDD directory not found: {raw_dir}")

    records: list[dict[str, Any]] = []
    class_names: dict[int, str] = {}
    cat_id_to_yolo_idx: dict[int, int] = {}

    for split_name, coco_split in SPLIT_MAP.items():
        ann_path = raw_dir / "annotations" / f"instances_{coco_split}.json"
        img_dir = raw_dir / coco_split
        coco = json.loads(ann_path.read_text(encoding="utf-8"))

        if not class_names:
            cats = sorted(coco["categories"], key=lambda c: c["id"])
            for yolo_idx, cat in enumerate(cats):
                cat_id_to_yolo_idx[cat["id"]] = yolo_idx
                class_names[yolo_idx] = cat["name"]

        anns_by_image: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for ann in coco["annotations"]:
            anns_by_image[ann["image_id"]].append(ann)

        for im in coco["images"]:
            img_path = img_dir / im["file_name"]
            if not img_path.exists():
                continue
            fp = fingerprint_image(img_path)
            records.append(
                {
                    "split": split_name,
                    "image_meta": im,
                    "img_path": img_path,
                    "anns": anns_by_image.get(im["id"], []),
                    "fp": fp,
                }
            )

    clusters = cluster_near_duplicates(
        phashes=[r["fp"].phash_int for r in records],
        md5s=[r["fp"].md5 for r in records],
        max_hamming=max_hamming,
    )

    drop_indices: set[int] = set()
    cross_split_removed = 0
    intra_split_removed = 0

    for group in clusters:
        if len(group) == 1:
            continue
        # Keep the highest-priority split (train > val > test) and drop duplicates from later splits
        # or intra-split exact/near duplicates so neither leakage nor duplicate weighting occurs.
        ordered = sorted(
            group,
            key=lambda idx: (SPLIT_PRIORITY[records[idx]["split"]], records[idx]["img_path"].name),
        )
        kept_split = records[ordered[0]]["split"]
        for dup_idx in ordered[1:]:
            drop_indices.add(dup_idx)
            if records[dup_idx]["split"] != kept_split:
                cross_split_removed += 1
            else:
                intra_split_removed += 1

    split_counts: dict[str, int] = Counter()
    ann_counts: dict[str, int] = Counter()
    class_ann_counts: dict[str, int] = Counter()
    unlabeled_images = 0

    for idx, rec in enumerate(records):
        if idx in drop_indices:
            continue
        split_name = rec["split"]
        img_path: Path = rec["img_path"]
        width = rec["fp"].width
        height = rec["fp"].height

        yolo_lines: list[str] = []
        for ann in rec["anns"]:
            if ann.get("iscrowd", 0) != 0:
                continue
            seg = ann.get("segmentation")
            if not isinstance(seg, list):
                continue
            cls_idx = cat_id_to_yolo_idx[ann["category_id"]]
            for poly in seg:
                line = _coco_polygon_to_yolo_line(cls_idx, poly, width, height)
                if line is not None:
                    yolo_lines.append(line)
                    ann_counts[split_name] += 1
                    class_ann_counts[class_names[cls_idx]] += 1

        if not yolo_lines:
            unlabeled_images += 1

        dst_img = out_dir / "images" / split_name / img_path.name
        dst_lbl = out_dir / "labels" / split_name / f"{img_path.stem}.txt"
        place_file(img_path, dst_img, mode=file_mode)
        dst_lbl.parent.mkdir(parents=True, exist_ok=True)
        dst_lbl.write_text("\n".join(yolo_lines) + ("\n" if yolo_lines else ""), encoding="utf-8")
        split_counts[split_name] += 1

    write_yolo_data_yaml(out_dir / "data.yaml", out_dir, class_names, splits=("train", "val", "test"))

    report = {
        "dataset": "CarDD_COCO",
        "source_dir": str(raw_dir),
        "output_dir": str(out_dir),
        "max_phash_hamming": max_hamming,
        "total_source_images": len(records),
        "duplicate_clusters_removed": len(drop_indices),
        "cross_split_duplicates_removed": cross_split_removed,
        "intra_split_duplicates_removed": intra_split_removed,
        "kept_images_per_split": dict(split_counts),
        "kept_polygons_per_split": dict(ann_counts),
        "polygons_per_class": dict(class_ann_counts),
        "images_with_empty_labels": unlabeled_images,
        "classes": class_names,
    }
    write_json(out_dir / "prep_report.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert CarDD COCO dataset to YOLO segmentation format.")
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DATA_RAW_DIR / "cardd" / "CarDD_release" / "CarDD_COCO",
    )
    parser.add_argument("--out-dir", type=Path, default=DATA_PROCESSED_DIR / "cardd_yolo")
    parser.add_argument("--max-hamming", type=int, default=4)
    parser.add_argument("--mode", choices=("copy", "hardlink"), default="copy")
    args = parser.parse_args()

    report = convert_cardd(args.raw_dir, args.out_dir, max_hamming=args.max_hamming, file_mode=args.mode)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
