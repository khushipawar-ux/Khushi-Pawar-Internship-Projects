"""Train YOLOv8 segmentation models for vehicle parts and damage (Section 4.1)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from common import DATA_PROCESSED_DIR, PROJECT_ROOT, write_json

DEFAULT_REPORTS_DIR = PROJECT_ROOT / "ml" / "reports"
DAMAGE_TARGET_MASK_MAP50 = 0.50


def resolve_data_yaml(task: str, custom_data: str | None = None) -> str:
    """Resolve dataset YAML path for damage or parts segmentation."""
    if custom_data:
        return custom_data
    if task == "damage":
        candidate = DATA_PROCESSED_DIR / "cardd_yolo" / "data.yaml"
        if not candidate.exists():
            raise FileNotFoundError(f"Expected CarDD data.yaml at {candidate}. Run ml/prepare_cardd.py first.")
        return str(candidate)

    local_parts = DATA_PROCESSED_DIR / "carparts_yolo"
    local_train_imgs = local_parts / "images" / "train"
    if (local_parts / "data.yaml").exists() and local_train_imgs.exists() and any(local_train_imgs.iterdir()):
        return str(local_parts / "data.yaml")
    # Fallback to Ultralytics built-in carparts-seg.yaml when local CDN images are not downloaded.
    return "carparts-seg.yaml"


def extract_seg_metrics(val_res: Any, names: dict[int, str]) -> dict[str, Any]:
    """Extract overall and per-class mask/box metrics from Ultralytics Val results."""
    seg = val_res.seg
    box = val_res.box
    per_class: list[dict[str, Any]] = []

    ap_indices = list(getattr(seg, "ap_class_index", []))
    for pos, cls_idx in enumerate(ap_indices):
        p, r, ap50, ap = seg.class_result(pos)
        per_class.append(
            {
                "class_id": int(cls_idx),
                "class_name": names.get(int(cls_idx), str(cls_idx)),
                "precision": round(float(p), 4),
                "recall": round(float(r), 4),
                "mask_ap50": round(float(ap50), 4),
                "mask_ap50_95": round(float(ap), 4),
            }
        )

    per_class.sort(key=lambda row: row["mask_ap50"])
    speed = getattr(val_res, "speed", {}) or {}
    return {
        "box_map50": round(float(box.map50), 4),
        "box_map50_95": round(float(box.map), 4),
        "mask_precision": round(float(seg.mp), 4),
        "mask_recall": round(float(seg.mr), 4),
        "mask_map50": round(float(seg.map50), 4),
        "mask_map50_95": round(float(seg.map), 4),
        "speed_ms_per_image": {k: round(float(v), 2) for k, v in speed.items()},
        "per_class_mask": per_class,
    }


def train_segmentation(
    task: str,
    model_name: str = "yolov8n-seg.pt",
    data_yaml: str | None = None,
    epochs: int = 50,
    imgsz: int = 640,
    batch: int = 16,
    device: str | None = None,
    project: Path | None = None,
    run_name: str | None = None,
    seed: int = 42,
    allow_flip_parts: bool = False,
) -> dict[str, Any]:
    """Train and evaluate a YOLOv8-seg model for either 'damage' or 'parts'."""
    try:
        import torch
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError(
            "ultralytics is required for training. Install dependencies via `pip install -r requirements.txt` "
            "or run on Google Colab / Kaggle GPU with ml/colab_train_segmentation.ipynb."
        ) from exc

    resolved_data = resolve_data_yaml(task, data_yaml)
    resolved_device = device if device is not None else ("0" if torch.cuda.is_available() else "cpu")
    resolved_project = project or (PROJECT_ROOT / "runs" / "segment")
    resolved_name = run_name or f"{task}_{Path(model_name).stem}_img{imgsz}"

    # Protect left/right vehicle part labels (left_mirror vs right_mirror, etc.) from silent flips.
    fliplr = 0.5 if (task == "damage" or allow_flip_parts) else 0.0

    model = YOLO(model_name)
    model.train(
        data=resolved_data,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=resolved_device,
        project=str(resolved_project),
        name=resolved_name,
        seed=seed,
        fliplr=fliplr,
        hsv_v=0.3,
        degrees=8.0,
        exist_ok=True,
    )

    best_weights = resolved_project / resolved_name / "weights" / "best.pt"
    eval_model = YOLO(str(best_weights)) if best_weights.exists() else model

    val_metrics = eval_model.val(data=resolved_data, split="val", imgsz=imgsz, device=resolved_device)
    names = {int(k): str(v) for k, v in eval_model.names.items()}
    val_summary = extract_seg_metrics(val_metrics, names)

    test_summary = None
    try:
        test_metrics = eval_model.val(data=resolved_data, split="test", imgsz=imgsz, device=resolved_device)
        test_summary = extract_seg_metrics(test_metrics, names)
    except Exception:
        test_summary = None

    report: dict[str, Any] = {
        "task": task,
        "model": model_name,
        "data_yaml": resolved_data,
        "best_weights": str(best_weights),
        "hyperparams": {
            "epochs": epochs,
            "imgsz": imgsz,
            "batch": batch,
            "device": resolved_device,
            "fliplr": fliplr,
            "seed": seed,
        },
        "val": val_summary,
        "test": test_summary,
    }
    if task == "damage":
        primary = test_summary or val_summary
        report["meets_target_mask_map50_0_50"] = primary["mask_map50"] >= DAMAGE_TARGET_MASK_MAP50

    report_path = DEFAULT_REPORTS_DIR / f"{resolved_name}_metrics.json"
    write_json(report_path, report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train YOLOv8 segmentation model for damage or parts.")
    parser.add_argument("--task", choices=("damage", "parts"), required=True)
    parser.add_argument("--model", default="yolov8n-seg.pt", help="Base weights, e.g. yolov8n-seg.pt or yolov8s-seg.pt")
    parser.add_argument("--data", default=None, help="Optional override path to data.yaml")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default=None)
    parser.add_argument("--name", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--allow-flip-parts", action="store_true")
    args = parser.parse_args()

    report = train_segmentation(
        task=args.task,
        model_name=args.model,
        data_yaml=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        run_name=args.name,
        seed=args.seed,
        allow_flip_parts=args.allow_flip_parts,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
