"""Shared utilities for B4-AIML-01 dataset inspection, deduplication, and formatting."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import imagehash
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass(frozen=True)
class ImageFingerprint:
    """Integrity and deduplication metadata for a single image file."""

    path: Path
    md5: str
    phash_int: int
    width: int
    height: int


def is_image_file(path: Path) -> bool:
    """Return True when path is a file with a supported image extension."""
    return path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS


def compute_md5(path: Path, chunk_size: int = 1 << 20) -> str:
    """Compute hex MD5 digest for a file."""
    digest = hashlib.md5()
    with path.open("rb") as fh:
        while chunk := fh.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def fingerprint_image(path: Path) -> ImageFingerprint:
    """Verify image readability and return MD5, 64-bit pHash int, and dimensions."""
    md5 = compute_md5(path)
    with Image.open(path) as img:
        img.verify()
    with Image.open(path) as img:
        width, height = img.size
        phash_obj = imagehash.phash(img.convert("RGB"))
    phash_int = int(str(phash_obj), 16)
    return ImageFingerprint(
        path=path,
        md5=md5,
        phash_int=phash_int,
        width=width,
        height=height,
    )


def cluster_near_duplicates(
    phashes: list[int],
    md5s: list[str],
    max_hamming: int = 4,
) -> list[list[int]]:
    """Group item indices into connected components of exact or near-duplicate images."""
    n = len(phashes)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    seen_md5: dict[str, int] = {}
    for idx, digest in enumerate(md5s):
        if digest in seen_md5:
            union(seen_md5[digest], idx)
        else:
            seen_md5[digest] = idx

    # Only compare one representative per exact-MD5 group for O(U^2) speed.
    unique_reps = sorted(seen_md5.values())
    for pos, i in enumerate(unique_reps):
        hi = phashes[i]
        for j in unique_reps[pos + 1 :]:
            if (hi ^ phashes[j]).bit_count() <= max_hamming:
                union(i, j)

    groups: dict[int, list[int]] = {}
    for idx in range(n):
        groups.setdefault(find(idx), []).append(idx)
    return list(groups.values())


def place_file(src: Path, dst: Path, mode: str = "copy") -> None:
    """Copy or hardlink src to dst, creating parent directories as needed."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    if mode == "hardlink":
        try:
            os.link(src, dst)
            return
        except OSError:
            pass
    shutil.copy2(src, dst)


def write_json(path: Path, payload: Any) -> None:
    """Write formatted JSON to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def write_yolo_data_yaml(
    yaml_path: Path,
    dataset_root: Path,
    names: dict[int, str],
    splits: Iterable[str] = ("train", "val", "test"),
) -> None:
    """Write an Ultralytics-compatible data.yaml file."""
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    split_lines = [f"{split}: images/{split}" for split in splits]
    name_lines = [f"  {idx}: {names[idx]}" for idx in sorted(names)]
    content = "\n".join(
        [
            f"path: {dataset_root.as_posix()}",
            *split_lines,
            "",
            f"nc: {len(names)}",
            "names:",
            *name_lines,
            "",
        ]
    )
    yaml_path.write_text(content, encoding="utf-8")
