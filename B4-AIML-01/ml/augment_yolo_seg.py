"""Offline YOLO segmentation augmentation with left/right part class swapping.

Implements Section 3 augmentations (horizontal flips, brightness jitter, Gaussian blur,
and small rotations) while remapping left/right vehicle part IDs on horizontal flips.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Iterable

from PIL import Image, ImageEnhance, ImageFilter

from common import DATA_PROCESSED_DIR, is_image_file, write_json

# Symmetric class swap map for Ultralytics Carparts-Seg (nc=23) on horizontal flip.
CARPARTS_FLIP_SWAP: dict[int, int] = {
    3: 6,   # back_left_door <-> back_right_door
    6: 3,
    4: 7,   # back_left_light <-> back_right_light
    7: 4,
    11: 14, # front_left_door <-> front_right_door
    14: 11,
    12: 15, # front_left_light <-> front_right_light
    15: 12,
    17: 19, # left_mirror <-> right_mirror
    19: 17,
}

PolygonAnn = tuple[int, list[tuple[float, float]]]


def parse_yolo_seg_text(text: str) -> list[PolygonAnn]:
    """Parse YOLO segmentation label file text into (class_id, [(x, y), ...]) records."""
    annotations: list[PolygonAnn] = []
    for raw in text.splitlines():
        parts = raw.strip().split()
        if len(parts) < 7 or (len(parts) - 1) % 2 != 0:
            continue
        cls_id = int(float(parts[0]))
        coords = [float(v) for v in parts[1:]]
        points = [(coords[i], coords[i + 1]) for i in range(0, len(coords), 2)]
        annotations.append((cls_id, points))
    return annotations


def format_yolo_seg_text(annotations: Iterable[PolygonAnn]) -> str:
    """Serialize polygon annotations into normalized YOLO segmentation lines."""
    lines: list[str] = []
    for cls_id, points in annotations:
        if len(points) < 3:
            continue
        flat = []
        for x, y in points:
            flat.append(f"{min(max(x, 0.0), 1.0):.6f}")
            flat.append(f"{min(max(y, 0.0), 1.0):.6f}")
        lines.append(f"{cls_id} " + " ".join(flat))
    return "\n".join(lines) + ("\n" if lines else "")


def flip_horizontal_polygons(
    annotations: list[PolygonAnn],
    swap_map: dict[int, int] | None = None,
) -> list[PolygonAnn]:
    """Mirror normalized polygons horizontally and optionally swap left/right class IDs."""
    remapped: list[PolygonAnn] = []
    for cls_id, points in annotations:
        new_cls = swap_map.get(cls_id, cls_id) if swap_map else cls_id
        # Reverse point order to keep polygon winding consistent after reflection.
        new_pts = [(1.0 - x, y) for x, y in reversed(points)]
        remapped.append((new_cls, new_pts))
    return remapped


def rotate_polygons(
    annotations: list[PolygonAnn],
    angle_deg: float,
    width: int,
    height: int,
) -> list[PolygonAnn]:
    """Rotate normalized polygons around image center matching PIL Image.rotate(angle_deg)."""
    if width <= 0 or height <= 0 or abs(angle_deg) < 1e-6:
        return list(annotations)

    # PIL Image.rotate(angle) rotates counter-clockwise in image coordinates (+y downward):
    # x' = cx + cos(a)*(x - cx) + sin(a)*(y - cy)
    # y' = cy - sin(a)*(x - cx) + cos(a)*(y - cy)
    rad = math.radians(angle_deg)
    cos_a = math.cos(rad)
    sin_a = math.sin(rad)
    cx = width / 2.0
    cy = height / 2.0

    rotated: list[PolygonAnn] = []
    for cls_id, points in annotations:
        new_pts: list[tuple[float, float]] = []
        for nx, ny in points:
            dx = nx * width - cx
            dy = ny * height - cy
            rx = (cx + cos_a * dx + sin_a * dy) / width
            ry = (cy - sin_a * dx + cos_a * dy) / height
            new_pts.append((min(max(rx, 0.0), 1.0), min(max(ry, 0.0), 1.0)))
        if len(new_pts) >= 3:
            rotated.append((cls_id, new_pts))
    return rotated


def augment_sample(
    img: Image.Image,
    annotations: list[PolygonAnn],
    rng: random.Random,
    swap_map: dict[int, int] | None = None,
    flip_prob: float = 0.5,
    max_rotation_deg: float = 8.0,
    brightness_range: tuple[float, float] = (0.85, 1.15),
    blur_prob: float = 0.25,
) -> tuple[Image.Image, list[PolygonAnn], dict[str, object]]:
    """Apply randomized flip, small rotation, brightness jitter, and mild blur."""
    out_img = img.convert("RGB")
    out_anns = list(annotations)
    meta: dict[str, object] = {}

    if rng.random() < flip_prob:
        out_img = out_img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        out_anns = flip_horizontal_polygons(out_anns, swap_map=swap_map)
        meta["flipped"] = True
    else:
        meta["flipped"] = False

    angle = rng.uniform(-max_rotation_deg, max_rotation_deg)
    if abs(angle) >= 0.5:
        w, h = out_img.size
        out_img = out_img.rotate(angle, resample=Image.Resampling.BICUBIC, expand=False)
        out_anns = rotate_polygons(out_anns, angle, w, h)
        meta["rotation_deg"] = round(angle, 2)
    else:
        meta["rotation_deg"] = 0.0

    b_factor = rng.uniform(*brightness_range)
    out_img = ImageEnhance.Brightness(out_img).enhance(b_factor)
    meta["brightness"] = round(b_factor, 3)

    if rng.random() < blur_prob:
        radius = rng.uniform(0.4, 1.1)
        out_img = out_img.filter(ImageFilter.GaussianBlur(radius=radius))
        meta["blur_radius"] = round(radius, 2)
    else:
        meta["blur_radius"] = 0.0

    return out_img, out_anns, meta


def augment_yolo_train_split(
    dataset_dir: Path,
    preset: str = "damage",
    copies_per_image: int = 1,
    seed: int = 42,
) -> dict[str, object]:
    """Generate augmented training images/labels inside images/train and labels/train."""
    img_dir = dataset_dir / "images" / "train"
    lbl_dir = dataset_dir / "labels" / "train"
    if not img_dir.exists() or not lbl_dir.exists():
        raise FileNotFoundError(f"Expected train images/labels under {dataset_dir}")

    swap_map = CARPARTS_FLIP_SWAP if preset == "parts" else None
    rng = random.Random(seed)

    # Skip files already prefixed with aug_ so re-runs stay clean and deterministic.
    src_images = sorted(p for p in img_dir.iterdir() if is_image_file(p) and not p.name.startswith("aug_"))
    created = 0
    for img_path in src_images:
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            continue
        anns = parse_yolo_seg_text(lbl_path.read_text(encoding="utf-8"))
        if not anns:
            continue
        with Image.open(img_path) as im:
            for copy_idx in range(copies_per_image):
                aug_img, aug_anns, _ = augment_sample(im, anns, rng=rng, swap_map=swap_map)
                out_stem = f"aug_{copy_idx}_{img_path.stem}"
                aug_img.save(img_dir / f"{out_stem}{img_path.suffix}", quality=95)
                (lbl_dir / f"{out_stem}.txt").write_text(format_yolo_seg_text(aug_anns), encoding="utf-8")
                created += 1

    summary = {
        "dataset_dir": str(dataset_dir),
        "preset": preset,
        "left_right_swap_applied": swap_map is not None,
        "source_train_images": len(src_images),
        "augmented_images_created": created,
        "seed": seed,
    }
    write_json(dataset_dir / "augment_report.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Augment YOLO segmentation train split.")
    parser.add_argument("--dataset-dir", type=Path, default=DATA_PROCESSED_DIR / "cardd_yolo")
    parser.add_argument("--preset", choices=("damage", "parts"), default="damage")
    parser.add_argument("--copies-per-image", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    summary = augment_yolo_train_split(
        args.dataset_dir,
        preset=args.preset,
        copies_per_image=args.copies_per_image,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
