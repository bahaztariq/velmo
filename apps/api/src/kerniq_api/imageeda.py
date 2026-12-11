"""Image datasets (a .zip with one folder per class): a sample grid and image size statistics.

Sizes come from image headers only (Pillow reads them without decoding pixels), and the grid serves the
stored bytes as they are, so the API never decodes whole images."""

from __future__ import annotations

import random
import zipfile
from collections import defaultdict
from pathlib import Path, PurePosixPath

import numpy as np

from kerniq_api.profiling import IMAGE_EXT

CONTENT_TYPES = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".gif": "image/gif",
                 ".bmp": "image/bmp", ".webp": "image/webp", ".tif": "image/tiff", ".tiff": "image/tiff"}
MAX_IMAGE_BYTES = 20 * 1024 * 1024


def _images(zf: zipfile.ZipFile) -> dict[str, list[zipfile.ZipInfo]]:
    by_class: dict[str, list[zipfile.ZipInfo]] = defaultdict(list)
    for info in zf.infolist():
        p = PurePosixPath(info.filename)
        if info.is_dir() or p.name.startswith(".") or "__MACOSX" in p.parts or p.suffix.lower() not in IMAGE_EXT:
            continue
        by_class[p.parent.name or "(unlabeled)"].append(info)
    return by_class


def overview(path: Path, per_class: int = 8, size_sample: int = 600, seed: int = 0) -> dict:
    from PIL import Image

    rng = random.Random(seed)
    with zipfile.ZipFile(path) as zf:
        by_class = _images(zf)
        samples = {c: [i.filename for i in rng.sample(files, min(per_class, len(files)))] for c, files in sorted(by_class.items())}
        everything = [i for files in by_class.values() for i in files]
        pick = rng.sample(everything, min(size_sample, len(everything)))
        widths, heights, modes, failed = [], [], defaultdict(int), 0
        for info in pick:
            try:
                with zf.open(info) as f, Image.open(f) as im:
                    widths.append(im.width)
                    heights.append(im.height)
                    modes[im.mode] += 1
            except Exception:  # noqa: BLE001 - a broken file is counted, not fatal
                failed += 1
        file_sizes = np.array([i.file_size for i in everything], float)
    w, h = np.array(widths, float), np.array(heights, float)

    def stats(x):
        return {"min": int(x.min()), "median": float(np.median(x)), "max": int(x.max()), "mean": float(x.mean())} if len(x) else None

    sizes: dict[str, int] = defaultdict(int)
    for a, b in zip(widths, heights, strict=True):
        sizes[f"{a}×{b}"] += 1
    return {
        "classes": {c: len(f) for c, f in sorted(by_class.items(), key=lambda kv: -len(kv[1]))},
        "samples": samples,
        "measured": len(pick), "unreadable": failed, "total": len(everything),
        "width": stats(w), "height": stats(h),
        "aspect": stats(w / h) if len(w) else None,
        "common_sizes": sorted(({"size": k, "count": v} for k, v in sizes.items()), key=lambda d: -d["count"])[:8],
        "modes": dict(modes),
        "file_bytes": {"median": float(np.median(file_sizes)), "max": int(file_sizes.max())} if len(file_sizes) else None,
        "same_size": len(sizes) == 1,
    }


def read_image(path: Path, name: str) -> tuple[bytes, str]:
    suffix = PurePosixPath(name).suffix.lower()
    if suffix not in CONTENT_TYPES:
        raise KeyError(name)
    with zipfile.ZipFile(path) as zf:
        try:
            info = zf.getinfo(name)
        except KeyError:
            raise KeyError(name) from None
        if info.file_size > MAX_IMAGE_BYTES:
            raise ValueError("Image is too large to preview")
        return zf.read(info), CONTENT_TYPES[suffix]
