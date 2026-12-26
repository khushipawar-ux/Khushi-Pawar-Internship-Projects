"""Evaluate a trained YOLOv8 segmentation model for per-class mAP, p95 latency, and failures."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from common import PROJECT_ROOT, is_image_file, write_json
from train_segmentation import DAMAGE_TARGET_MASK_MAP50, extract_seg_metrics, resolve_data_yaml


def benchmark_latency(
    model: Any,
    images_dir: Path,
    imgsz: int,
    device: str,
    max_images: int = 100,
) -> dict[str, Any]:
    """Measure per-image inference latency (mean and p95 in ms) on a split directory."""
    if not images_dir.exists():
        return {"images_benchmarked": 0}
    sample_imgs = sorted(p for p in images_dir.iterdir() if is_image_file(p))[:max_images]
    if not sample_imgs:
        return {"images_benchmarked": 0}

    # Warm up once before timing.
    model.predict(source=str(sample_imgs[0]), imgsz=imgsz, device=device, verbose=False)

    latencies_ms: list[float] = []
    low_conf_examples: list[dict[str, Any]] = []
    for img_path in sample_imgs:
        t0 = time.perf_counter()
        preds = model.predict(source=str(img_path), imgsz=imgsz, device=device, conf=0.25, verbose=False)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)

        boxes = preds[0].boxes if preds else None
        max_conf = float(boxes.conf.max().item()) if boxes is not None and len(boxes) > 0 else 0.0
        num_dets = int(len(boxes)) if boxes is not None else 0
        if num_dets == 0 or max_conf < 0.45:
            low_conf_examples.append(
                {
                    "image": img_path.name,
                    "detections": num_dets,
                    "max_confidence": round(max_conf, 4),
                }
            )

    arr = np.array(latencies_ms, dtype=float)
    low_conf_examples.sort(key=lambda r: r["max_confidence"])
    return {
        "images_benchmarked": len(sample_imgs),
        "mean_ms": round(float(arr.mean()), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "zero_detection_count": sum(1 for r in low_conf_examples if r["detections"] == 0),
        "lowest_confidence_samples": low_conf_examples[:10],
    }


def evaluate_segmentation(
    weights_path: Path,
    task: str,
    split: str = "test",
    data_yaml: str | None = None,
    imgsz: int = 640,
    device: str | None = None,
    out_json: Path | None = None,
) -> dict[str, Any]:
    """Run Ultralytics validation and latency profiling for saved .pt weights."""
    try:
        import torch
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError(
            "ultralytics is required for evaluation. Install dependencies via `pip install -r requirements.txt`."
        ) from exc

    resolved_data = resolve_data_yaml(task, data_yaml)
    resolved_device = device if device is not None else ("0" if torch.cuda.is_available() else "cpu")

    model = YOLO(str(weights_path))
    val_res = model.val(data=resolved_data, split=split, imgsz=imgsz, device=resolved_device)
    names = {int(k): str(v) for k, v in model.names.items()}
    metrics = extract_seg_metrics(val_res, names)

    latency = {}
    data_path = Path(resolved_data)
    if data_path.exists():
        split_img_dir = data_path.parent / "images" / split
        latency = benchmark_latency(model, split_img_dir, imgsz=imgsz, device=resolved_device)

    report = {
        "task": task,
        "weights": str(weights_path),
        "split": split,
        "data_yaml": resolved_data,
        "imgsz": imgsz,
        "device": resolved_device,
        "metrics": metrics,
        "latency_and_failures": latency,
    }
    if task == "damage":
        report["meets_target_mask_map50_0_50"] = metrics["mask_map50"] >= DAMAGE_TARGET_MASK_MAP50

    target_json = out_json or (PROJECT_ROOT / "ml" / "reports" / f"eval_{task}_{weights_path.stem}_{split}.json")
    write_json(target_json, report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained YOLOv8 segmentation weights.")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--task", choices=("damage", "parts"), required=True)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--data", default=None)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default=None)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    report = evaluate_segmentation(
        weights_path=args.weights,
        task=args.task,
        split=args.split,
        data_yaml=args.data,
        imgsz=args.imgsz,
        device=args.device,
        out_json=args.out_json,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
