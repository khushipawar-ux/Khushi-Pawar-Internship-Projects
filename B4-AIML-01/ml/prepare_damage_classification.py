"""Deduplicate and split image classification datasets (data1a binary / data3a severity)."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

from sklearn.model_selection import train_test_split

from common import (
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    cluster_near_duplicates,
    fingerprint_image,
    is_image_file,
    place_file,
    write_json,
)


def _collect_labeled_images(raw_dir: Path) -> tuple[list[dict[str, Any]], list[str]]:
    """Walk raw_dir/<split>/<class>/<image> and verify every image."""
    records: list[dict[str, Any]] = []
    corrupt_files: list[str] = []

    for split_dir in sorted(p for p in raw_dir.iterdir() if p.is_dir()):
        for class_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            class_name = class_dir.name
            for img_path in sorted(p for p in class_dir.iterdir() if is_image_file(p)):
                try:
                    fp = fingerprint_image(img_path)
                    records.append(
                        {
                            "orig_split": split_dir.name,
                            "label": class_name,
                            "path": img_path,
                            "fp": fp,
                        }
                    )
                except OSError:
                    corrupt_files.append(str(img_path))
    return records, corrupt_files


def prepare_classification_dataset(
    raw_dir: Path,
    out_dir: Path,
    val_size: float = 0.15,
    test_size: float = 0.15,
    max_hamming: int = 4,
    seed: int = 42,
    file_mode: str = "copy",
) -> dict[str, Any]:
    """Deduplicate with pHash before performing a stratified 70/15/15 split."""
    if not raw_dir.exists():
        raise FileNotFoundError(f"Classification dataset not found: {raw_dir}")

    records, corrupt_files = _collect_labeled_images(raw_dir)
    if not records:
        raise ValueError(f"No valid images found under {raw_dir}")

    clusters = cluster_near_duplicates(
        phashes=[r["fp"].phash_int for r in records],
        md5s=[r["fp"].md5 for r in records],
        max_hamming=max_hamming,
    )

    kept: list[dict[str, Any]] = []
    exact_or_near_dups_removed = 0
    cross_class_conflicts_dropped = 0

    for group in clusters:
        labels_in_group = {records[idx]["label"] for idx in group}
        if len(labels_in_group) > 1:
            cross_class_conflicts_dropped += len(group)
            continue
        ordered = sorted(group, key=lambda idx: str(records[idx]["path"]))
        kept.append(records[ordered[0]])
        exact_or_near_dups_removed += len(ordered) - 1

    indices = list(range(len(kept)))
    labels = [kept[i]["label"] for i in indices]

    holdout_ratio = val_size + test_size
    train_idx, temp_idx = train_test_split(
        indices,
        test_size=holdout_ratio,
        stratify=labels,
        random_state=seed,
    )
    temp_labels = [kept[i]["label"] for i in temp_idx]
    relative_test = test_size / holdout_ratio
    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=relative_test,
        stratify=temp_labels,
        random_state=seed,
    )

    split_assignments: dict[int, str] = {}
    for idx in train_idx:
        split_assignments[idx] = "train"
    for idx in val_idx:
        split_assignments[idx] = "val"
    for idx in test_idx:
        split_assignments[idx] = "test"

    split_class_counts: dict[str, dict[str, int]] = {
        "train": Counter(),
        "val": Counter(),
        "test": Counter(),
    }
    manifest_rows: list[dict[str, Any]] = []

    for idx, rec in enumerate(kept):
        split_name = split_assignments[idx]
        label = rec["label"]
        src_path: Path = rec["path"]
        fp = rec["fp"]
        # Prefix with original split + stem to avoid filename collisions (e.g., training/0001 and validation/0001).
        dst_name = f"{rec['orig_split']}_{src_path.name}"
        dst_path = out_dir / split_name / label / dst_name
        place_file(src_path, dst_path, mode=file_mode)

        split_class_counts[split_name][label] += 1
        manifest_rows.append(
            {
                "split": split_name,
                "label": label,
                "orig_split": rec["orig_split"],
                "file": str(dst_path.relative_to(out_dir)),
                "md5": fp.md5,
                "phash": f"{fp.phash_int:016x}",
                "width": fp.width,
                "height": fp.height,
            }
        )

    manifest_path = out_dir / "manifest.csv"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["split", "label", "orig_split", "file", "md5", "phash", "width", "height"],
        )
        writer.writeheader()
        writer.writerows(manifest_rows)

    report = {
        "source_dir": str(raw_dir),
        "output_dir": str(out_dir),
        "seed": seed,
        "max_phash_hamming": max_hamming,
        "total_raw_images": len(records),
        "corrupt_images_skipped": len(corrupt_files),
        "corrupt_files": corrupt_files,
        "duplicates_removed": exact_or_near_dups_removed,
        "cross_class_conflicting_images_dropped": cross_class_conflicts_dropped,
        "total_kept_images": len(kept),
        "split_counts": {k: dict(v) for k, v in split_class_counts.items()},
    }
    write_json(out_dir / "prep_report.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Deduplicate and split classification image datasets.")
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DATA_RAW_DIR / "car_damage_severity" / "data1a",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DATA_PROCESSED_DIR / "damage_binary",
    )
    parser.add_argument("--max-hamming", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mode", choices=("copy", "hardlink"), default="copy")
    args = parser.parse_args()

    report = prepare_classification_dataset(
        args.raw_dir,
        args.out_dir,
        max_hamming=args.max_hamming,
        seed=args.seed,
        file_mode=args.mode,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
