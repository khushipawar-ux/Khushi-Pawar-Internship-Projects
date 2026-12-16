"""Convert Ultralytics carparts-seg (.csv or .ndjson) to YOLO segmentation format and fetch images."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from PIL import Image

from common import DATA_PROCESSED_DIR, DATA_RAW_DIR, write_json, write_yolo_data_yaml

csv.field_size_limit(min(sys.maxsize, 10_000_000))


def _format_segment_line(seg: list[float]) -> str | None:
    """Format [class_id, x1, y1, ...] into a normalized YOLO segmentation row."""
    if len(seg) < 7 or (len(seg) - 1) % 2 != 0:
        return None
    cls_id = int(seg[0])
    coords = [f"{min(max(float(v), 0.0), 1.0):.6f}" for v in seg[1:]]
    return f"{cls_id} " + " ".join(coords)


def _download_one(url: str, dst: Path, timeout: int = 20) -> tuple[bool, str]:
    """Download and verify a single image file."""
    if dst.exists() and dst.stat().st_size > 0:
        return True, "exists"
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "InsureClaimVision-Prep/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            tmp.write_bytes(resp.read())
        with Image.open(tmp) as img:
            img.verify()
        tmp.replace(dst)
        return True, "downloaded"
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        if tmp.exists():
            tmp.unlink()
        return False, str(exc)


def _load_records(source_path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Load dataset metadata and image records from either .csv or .ndjson."""
    suffix = source_path.suffix.lower()
    if suffix == ".ndjson":
        lines = [ln for ln in source_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        meta = json.loads(lines[0])
        records = [json.loads(line) for line in lines[1:]]
        return meta, records
    if suffix == ".csv":
        with source_path.open("r", newline="", encoding="utf-8-sig") as fh:
            rows = list(csv.DictReader(fh))
        meta_row = next((r for r in rows if r.get("type") == "dataset"), None)
        if meta_row is None:
            raise ValueError("Expected a row with type='dataset' in CSV.")
        meta = dict(meta_row)
        meta["class_names"] = json.loads(meta_row["class_names"])
        records: list[dict[str, Any]] = []
        for row in rows:
            if row.get("type") != "image":
                continue
            rec = dict(row)
            rec["width"] = int(float(row["width"])) if row.get("width") else None
            rec["height"] = int(float(row["height"])) if row.get("height") else None
            rec["annotations"] = json.loads(row["annotations"]) if row.get("annotations") else {}
            records.append(rec)
        return meta, records
    raise ValueError(f"Unsupported Carparts-Seg format '{source_path.suffix}'; expected .csv or .ndjson.")


def _resolve_default_source() -> Path:
    """Prefer carparts-seg.csv when present, otherwise fall back to carparts-seg.ndjson."""
    base = DATA_RAW_DIR / "carparts_seg"
    for candidate in ("carparts-seg.csv", "carparts-seg.ndjson"):
        path = base / candidate
        if path.exists():
            return path
    return base / "carparts-seg.csv"


def prepare_carparts_seg(
    source_path: Path,
    out_dir: Path,
    download_images: bool = False,
    workers: int = 8,
) -> dict[str, Any]:
    """Extract YOLO labels, data.yaml, and image manifest from carparts-seg (.csv or .ndjson)."""
    if not source_path.exists():
        raise FileNotFoundError(f"Source file not found: {source_path}")

    meta, records = _load_records(source_path)
    if meta.get("type") != "dataset":
        raise ValueError("Expected dataset metadata record with type='dataset'.")

    class_names = {int(k): str(v) for k, v in meta["class_names"].items()}
    split_counts: dict[str, int] = Counter()
    segment_counts: dict[str, int] = Counter()
    class_segment_counts: dict[str, int] = Counter()
    manifest_rows: list[dict[str, Any]] = []
    download_jobs: list[tuple[str, Path]] = []

    for rec in records:
        if rec.get("type") != "image":
            continue
        split = rec.get("split", "train")
        file_name = rec["file"]
        stem = Path(file_name).stem
        segments = rec.get("annotations", {}).get("segments", [])

        yolo_lines: list[str] = []
        for seg in segments:
            row = _format_segment_line(seg)
            if row is not None:
                yolo_lines.append(row)
                cls_id = int(seg[0])
                segment_counts[split] += 1
                class_segment_counts[class_names.get(cls_id, str(cls_id))] += 1

        lbl_path = out_dir / "labels" / split / f"{stem}.txt"
        lbl_path.parent.mkdir(parents=True, exist_ok=True)
        lbl_path.write_text("\n".join(yolo_lines) + ("\n" if yolo_lines else ""), encoding="utf-8")

        img_path = out_dir / "images" / split / file_name
        img_path.parent.mkdir(parents=True, exist_ok=True)
        split_counts[split] += 1

        manifest_rows.append(
            {
                "split": split,
                "file": file_name,
                "stem": stem,
                "width": rec.get("width"),
                "height": rec.get("height"),
                "num_segments": len(yolo_lines),
                "url": rec.get("url", ""),
                "label_path": str(lbl_path.relative_to(out_dir)),
                "image_path": str(img_path.relative_to(out_dir)),
            }
        )
        if rec.get("url"):
            download_jobs.append((rec["url"], img_path))

    manifest_path = out_dir / "image_manifest.csv"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "split",
                "file",
                "stem",
                "width",
                "height",
                "num_segments",
                "url",
                "label_path",
                "image_path",
            ],
        )
        writer.writeheader()
        writer.writerows(manifest_rows)

    write_yolo_data_yaml(out_dir / "data.yaml", out_dir, class_names, splits=("train", "val", "test"))

    download_summary: dict[str, Any] = {
        "requested": download_images,
        "downloaded": 0,
        "already_present": 0,
        "failed": 0,
        "sample_errors": [],
    }
    if download_images and download_jobs:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_download_one, url, dst) for url, dst in download_jobs]
            for fut in as_completed(futures):
                ok, detail = fut.result()
                if ok and detail == "downloaded":
                    download_summary["downloaded"] += 1
                elif ok and detail == "exists":
                    download_summary["already_present"] += 1
                else:
                    download_summary["failed"] += 1
                    if len(download_summary["sample_errors"]) < 5:
                        download_summary["sample_errors"].append(detail)
    else:
        existing = sum(1 for _, dst in download_jobs if dst.exists() and dst.stat().st_size > 0)
        download_summary["already_present"] = existing

    report = {
        "dataset": meta.get("name", "Carparts-Seg"),
        "source_file": str(source_path),
        "output_dir": str(out_dir),
        "total_images_in_manifest": len(manifest_rows),
        "images_per_split": dict(split_counts),
        "segments_per_split": dict(segment_counts),
        "segments_per_class": dict(class_segment_counts),
        "classes": class_names,
        "download": download_summary,
    }
    write_json(out_dir / "prep_report.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Carparts-Seg YOLO labels and image manifest.")
    parser.add_argument("--source", "--ndjson", dest="source", type=Path, default=_resolve_default_source())
    parser.add_argument("--out-dir", type=Path, default=DATA_PROCESSED_DIR / "carparts_yolo")
    parser.add_argument("--download", action="store_true", help="Download images from CDN URLs in the source file.")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    report = prepare_carparts_seg(
        args.source,
        args.out_dir,
        download_images=args.download,
        workers=args.workers,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
