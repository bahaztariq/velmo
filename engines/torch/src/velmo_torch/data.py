"""Datasets for the deep learning engine: tables (with leak-free preprocessing) and image folders in a zip."""

from __future__ import annotations

import io
import zipfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp", ".tif", ".tiff"}
MAX_ROWS = 5_000_000


# ------------------------------------------------------------------ tables

@dataclass
class TabularPrep:
    """Median imputation, one-hot for categories, standard scaling. Fitted on training rows only."""

    numeric: list[str] = field(default_factory=list)
    categories: dict[str, list[str]] = field(default_factory=dict)
    medians: dict[str, float] = field(default_factory=dict)
    mean: np.ndarray | None = None
    std: np.ndarray | None = None
    columns: list[str] = field(default_factory=list)

    def fit(self, df: pd.DataFrame) -> TabularPrep:
        self.numeric = df.select_dtypes(include="number").columns.tolist()
        for c in df.columns:
            if c not in self.numeric:
                top = df[c].astype(str).value_counts().index[:50].tolist()
                self.categories[c] = top
        self.medians = {c: float(df[c].median()) if df[c].notna().any() else 0.0 for c in self.numeric}
        arr = self._raw(df)
        self.mean, self.std = arr.mean(axis=0), arr.std(axis=0)
        self.std[self.std == 0] = 1.0
        return self

    def _raw(self, df: pd.DataFrame) -> np.ndarray:
        parts, cols = [], []
        for c in self.numeric:
            parts.append(pd.to_numeric(df[c], errors="coerce").fillna(self.medians[c]).to_numpy(float)[:, None])
            cols.append(c)
        for c, cats in self.categories.items():
            v = df[c].astype(str).to_numpy()
            parts.append(np.stack([(v == k).astype(float) for k in cats], axis=1) if cats else np.zeros((len(df), 0)))
            cols.extend(f"{c}={k}" for k in cats)
        self.columns = cols
        return np.concatenate(parts, axis=1) if parts else np.zeros((len(df), 0))

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        return ((self._raw(df) - self.mean) / self.std).astype(np.float32)


def load_table(path: Path, fmt: str) -> pd.DataFrame:
    readers = {"csv": lambda: pd.read_csv(path), "tsv": lambda: pd.read_csv(path, sep="\t"), "parquet": lambda: pd.read_parquet(path),
               "jsonl": lambda: pd.read_json(path, lines=True), "json": lambda: pd.read_json(path), "excel": lambda: pd.read_excel(path)}
    if fmt not in readers:
        raise ValueError(f"Tabular training needs CSV, TSV, Parquet, JSON or Excel, not {fmt}")
    df = readers[fmt]()
    if len(df) > MAX_ROWS:
        raise ValueError(f"Dataset has {len(df):,} rows; the limit is {MAX_ROWS:,}")
    return df


class ArrayDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray | None):
        self.X = torch.from_numpy(X)
        self.y = None if y is None else torch.from_numpy(y)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        return (self.X[i], self.y[i]) if self.y is not None else self.X[i]


# ------------------------------------------------------------------ images

def list_images(zip_path: Path) -> tuple[list[str], list[str], list[int]]:
    """Return (classes, member names, labels). The parent folder of each image is its class."""
    members, labels_raw = [], []
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            p = PurePosixPath(info.filename)
            if info.is_dir() or p.name.startswith(".") or "__MACOSX" in p.parts or p.suffix.lower() not in IMAGE_EXT:
                continue
            if not p.parent.name:
                continue
            members.append(info.filename)
            labels_raw.append(p.parent.name)
    classes = sorted(set(labels_raw))
    if len(classes) < 2:
        raise ValueError("Image classification needs at least two class folders in the zip")
    idx = {c: i for i, c in enumerate(classes)}
    return classes, members, [idx[c] for c in labels_raw]


def jitter_and_crop(img, augment: dict, r: list[float]):
    """Random brightness/contrast change and random crop-and-resize (zoom), driven by 4 random numbers in [0, 1)."""
    from PIL import ImageEnhance

    if augment.get("brightness"):
        img = ImageEnhance.Brightness(img).enhance(1 + (r[0] * 2 - 1) * float(augment["brightness"]))
    if augment.get("contrast"):
        img = ImageEnhance.Contrast(img).enhance(1 + (r[1] * 2 - 1) * float(augment["contrast"]))
    if augment.get("zoom"):
        w, h = img.size
        scale = 1 - r[2] * float(augment["zoom"])  # keep at least (1 - zoom) of each side
        cw, ch = max(1, int(w * scale)), max(1, int(h * scale))
        x0, y0 = int((w - cw) * r[3]), int((h - ch) * r[2])
        img = img.crop((x0, y0, x0 + cw, y0 + ch)).resize((w, h))
    return img


class ZipImages(Dataset):
    """Reads images lazily from the zip; each worker process opens its own handle."""

    MEAN = (0.485, 0.456, 0.406)
    STD = (0.229, 0.224, 0.225)

    def __init__(self, zip_path: Path, members: list[str], labels: list[int], size: int, channels: int, augment: dict | None = None):
        self.zip_path, self.members, self.labels = zip_path, members, labels
        self.size, self.channels, self.augment = size, channels, augment or {}
        self._zf = None

    def __len__(self):
        return len(self.members)

    def _image(self, name: str):
        from PIL import Image

        if self._zf is None:
            self._zf = zipfile.ZipFile(self.zip_path)
        img = Image.open(io.BytesIO(self._zf.read(name)))
        return img.convert("L" if self.channels == 1 else "RGB").resize((self.size, self.size))

    def tensor(self, img) -> torch.Tensor:
        a = np.asarray(img, dtype=np.float32) / 255.0
        a = a[None] if a.ndim == 2 else a.transpose(2, 0, 1)
        mean = np.array(self.MEAN[: self.channels] if self.channels == 3 else (0.5,), dtype=np.float32)[:, None, None]
        std = np.array(self.STD[: self.channels] if self.channels == 3 else (0.5,), dtype=np.float32)[:, None, None]
        return torch.from_numpy((a - mean) / std)

    def __getitem__(self, i):
        img = self._image(self.members[i])
        if self.augment.get("flip") and torch.rand(1).item() < 0.5:
            from PIL import ImageOps

            img = ImageOps.mirror(img)
        if self.augment.get("vflip") and torch.rand(1).item() < 0.5:
            from PIL import ImageOps

            img = ImageOps.flip(img)
        if self.augment.get("rotate"):
            img = img.rotate(float((torch.rand(1).item() * 2 - 1) * float(self.augment["rotate"])))
        img = jitter_and_crop(img, self.augment, torch.rand(4).tolist())
        return self.tensor(img), torch.tensor(self.labels[i])
