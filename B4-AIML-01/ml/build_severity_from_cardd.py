"""Build a documented rule-based 3-class severity dataset from CarDD COCO annotations.

Use this as a transparent weak-label fallback when Kaggle's human-annotated
`data3a` (01-minor / 02-moderate / 03-severe) is not yet available.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from common import DATA_PROCESSED_DIR, DATA_RAW_DIR, place_file, write_json

# CarDD category IDs:
# 1: dent, 2: scratch, 3: crack, 4: glass shatter, 5: lamp broken, 6: tire flat
SEVERE_CATEGORIES = {4, 6}
MODERATE_CATEGORIES = {5}


def classify_photo_severity(anns: list[dict[str, Any]], width: int, height: int) -> str:
    """Assign 01-minor / 02-moderate / 03-severe from damage categories and damaged area share.

    Thresholds are calibrated to CarDD's close-up framing (median mask coverage ~19%).
    """
    img_area = max(width * height, 1)
    total_damage_ratio = sum(float(a.get("area", 0.0)) for a in anns) / img_area
    cats = {int(a["category_id"]) for a in anns}
    num_instances = len(anns)

    if (cats & SEVERE_CATEGORIES) or total_damage_ratio >= 0.30 or num_instances >= 4:
        return "03-severe"
    if (cats & MODERATE_CATEGORIES) or total_damage_ratio >= 0.10 or num_instances >= 2:
        return "02-moderate"
    return "01-minor"


def build_weak_severity_from_cardd(
    cardd_coco_dir: Path,
    cardd_yolo_dir: Path,
    out_dir: Path,
    file_mode: str = "copy",
) -> dict[str, Any]:
    """Generate 01-minor / 02-moderate / 03-severe splits aligned with deduplicated CarDD splits."""
    for split_name in ("train", "val", "test"):
        split_dir = out_dir / split_name
        if split_dir.exists():
            shutil.rmtree(split_dir)

    # Restrict to images that survived pHash deduplication in cardd_yolo when available.
    allowed_names: dict[str, set[str]] = {}
    for split_name in ("train", "val", "test"):
        img_dir = cardd_yolo_dir / "images" / split_name
        if img_dir.exists():
            allowed_names[split_name] = {p.name for p in img_dir.iterdir() if p.is_file()}

    split_map = {"train": "train2017", "val": "val2017", "test": "test2017"}
    split_counts: dict[str, dict[str, int]] = {"train": Counter(), "val": Counter(), "test": Counter()}
    manifest_rows: list[dict[str, Any]] = []

    for split_name, coco_split in split_map.items():
        ann_path = cardd_coco_dir / "annotations" / f"instances_{coco_split}.json"
        coco = json.loads(ann_path.read_text(encoding="utf-8"))
        anns_by_img: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for ann in coco["annotations"]:
            anns_by_img[ann["image_id"]].append(ann)

        for im in coco["images"]:
            fname = im["file_name"]
            if split_name in allowed_names and fname not in allowed_names[split_name]:
                continue
            anns = anns_by_img.get(im["id"], [])
            if not anns:
                continue
            label = classify_photo_severity(anns, int(im["width"]), int(im["height"]))
            src = cardd_coco_dir / coco_split / fname
            dst = out_dir / split_name / label / fname
            place_file(src, dst, mode=file_mode)

            split_counts[split_name][label] += 1
            manifest_rows.append(
                {
                    "split": split_name,
                    "label": label,
                    "file": str(dst.relative_to(out_dir)),
                    "num_damages": len(anns),
                    "damage_area_ratio": round(
                        sum(float(a.get("area", 0.0)) for a in anns) / max(int(im["width"]) * int(im["height"]), 1),
                        5,
                    ),
                }
            )

    manifest_path = out_dir / "manifest.csv"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["split", "label", "file", "num_damages", "damage_area_ratio"],
        )
        writer.writeheader()
        writer.writerows(manifest_rows)

    report = {
        "dataset": "CarDD_weak_severity_rule_based",
        "warning": "Rule-based weak labels derived from CarDD masks; replace with human-labeled data3a when available.",
        "output_dir": str(out_dir),
        "total_images": len(manifest_rows),
        "split_counts": {k: dict(v) for k, v in split_counts.items()},
    }
    write_json(out_dir / "prep_report.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Build weak 3-class severity splits from CarDD annotations.")
    parser.add_argument(
        "--cardd-coco-dir",
        type=Path,
        default=DATA_RAW_DIR / "cardd" / "CarDD_release" / "CarDD_COCO",
    )
    parser.add_argument("--cardd-yolo-dir", type=Path, default=DATA_PROCESSED_DIR / "cardd_yolo")
    parser.add_argument("--out-dir", type=Path, default=DATA_PROCESSED_DIR / "damage_severity_weak")
    parser.add_argument("--mode", choices=("copy", "hardlink"), default="copy")
    args = parser.parse_args()

    report = build_weak_severity_from_cardd(
        args.cardd_coco_dir,
        args.cardd_yolo_dir,
        args.out_dir,
        file_mode=args.mode,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
