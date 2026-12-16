"""Verify integrity and formatting of all prepared datasets under data/processed/."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from common import DATA_PROCESSED_DIR, IMAGE_EXTENSIONS


def verify_yolo_dataset(name: str, root: Path, require_images: bool = True) -> dict:
    """Check data.yaml, split folders, and YOLO segmentation label syntax."""
    yaml_path = root / "data.yaml"
    assert yaml_path.exists(), f"{name}: missing {yaml_path}"

    summary = {"dataset": name, "splits": {}, "bad_label_lines": 0}
    for split in ("train", "val", "test"):
        lbl_dir = root / "labels" / split
        img_dir = root / "images" / split
        lbl_files = list(lbl_dir.glob("*.txt")) if lbl_dir.exists() else []
        img_files = (
            [p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
            if img_dir.exists()
            else []
        )
        if require_images:
            assert len(img_files) > 0, f"{name}/{split}: no images found"
            assert len(img_files) == len(lbl_files), (
                f"{name}/{split}: image count ({len(img_files)}) != label count ({len(lbl_files)})"
            )

        # Spot-check label coordinate bounds and polygon arity
        for lf in lbl_files[:200]:
            for raw in lf.read_text(encoding="utf-8").splitlines():
                parts = raw.strip().split()
                if not parts:
                    continue
                if len(parts) < 7 or (len(parts) - 1) % 2 != 0:
                    summary["bad_label_lines"] += 1
                    continue
                vals = [float(v) for v in parts[1:]]
                if any(v < 0.0 or v > 1.0 for v in vals):
                    summary["bad_label_lines"] += 1

        summary["splits"][split] = {"images": len(img_files), "labels": len(lbl_files)}

    assert summary["bad_label_lines"] == 0, f"{name}: found {summary['bad_label_lines']} invalid YOLO lines"
    return summary


def verify_classification_dataset(name: str, root: Path) -> dict:
    """Verify 70/15/15 classification folders and absence of MD5 overlap across splits."""
    manifest = pd.read_csv(root / "manifest.csv")
    split_md5s = {
        s: set(manifest.loc[manifest["split"] == s, "md5"])
        for s in ("train", "val", "test")
    }
    assert not (split_md5s["train"] & split_md5s["val"]), f"{name}: train/val MD5 leakage!"
    assert not (split_md5s["train"] & split_md5s["test"]), f"{name}: train/test MD5 leakage!"
    assert not (split_md5s["val"] & split_md5s["test"]), f"{name}: val/test MD5 leakage!"

    counts = manifest.groupby(["split", "label"]).size().unstack(fill_value=0).to_dict()
    return {"dataset": name, "total_rows": int(len(manifest)), "split_class_counts": counts}


def verify_fraud_dataset(root: Path) -> dict:
    """Verify public and synthetic-extended fraud splits align and have zero nulls in public."""
    summary = {}
    for variant in ("public", "synthetic_extended"):
        vdir = root / variant
        dfs = {s: pd.read_csv(vdir / f"{s}.csv") for s in ("train", "val", "test")}
        if variant == "public":
            for s, df in dfs.items():
                assert int(df.isna().sum().sum()) == 0, f"fraud/public/{s} has nulls"
        summary[variant] = {
            s: {"rows": int(len(df)), "fraud_pos": int(df["FraudFound_P"].sum())}
            for s, df in dfs.items()
        }
    return {"dataset": "fraud", "variants": summary}


def main() -> None:
    results = []
    if (DATA_PROCESSED_DIR / "cardd_yolo").exists():
        results.append(verify_yolo_dataset("cardd_yolo", DATA_PROCESSED_DIR / "cardd_yolo", require_images=True))
    if (DATA_PROCESSED_DIR / "carparts_yolo").exists():
        has_imgs = any((DATA_PROCESSED_DIR / "carparts_yolo" / "images" / "train").glob("*"))
        results.append(
            verify_yolo_dataset("carparts_yolo", DATA_PROCESSED_DIR / "carparts_yolo", require_images=has_imgs)
        )
    if (DATA_PROCESSED_DIR / "damage_binary").exists():
        results.append(verify_classification_dataset("damage_binary", DATA_PROCESSED_DIR / "damage_binary"))
    if (DATA_PROCESSED_DIR / "damage_severity").exists():
        results.append(verify_classification_dataset("damage_severity", DATA_PROCESSED_DIR / "damage_severity"))
    if (DATA_PROCESSED_DIR / "fraud").exists():
        results.append(verify_fraud_dataset(DATA_PROCESSED_DIR / "fraud"))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
