"""Tables and image zips as NumPy / lazy batches for Keras. Preprocessing is fitted on training rows only."""

from __future__ import annotations

import io
import math
import zipfile
from pathlib import Path, PurePosixPath

import keras
import numpy as np
import pandas as pd

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp", ".tif", ".tiff"}


class TabularPrep:
    """Median imputation, one-hot (top 50 values), standard scaling."""

    def fit(self, df: pd.DataFrame) -> TabularPrep:
        self.numeric = df.select_dtypes(include="number").columns.tolist()
        self.categories = {c: df[c].astype(str).value_counts().index[:50].tolist() for c in df.columns if c not in self.numeric}
        self.medians = {c: float(df[c].median()) if df[c].notna().any() else 0.0 for c in self.numeric}
        raw = self._raw(df)
        self.mean, self.std = raw.mean(axis=0), raw.std(axis=0)
        self.std[self.std == 0] = 1.0
        return self

    def _raw(self, df):
        parts = [pd.to_numeric(df[c], errors="coerce").fillna(self.medians[c]).to_numpy(float)[:, None] for c in self.numeric]
        for c, cats in self.categories.items():
            v = df[c].astype(str).to_numpy()
            parts.append(np.stack([(v == k).astype(float) for k in cats], axis=1) if cats else np.zeros((len(df), 0)))
        return np.concatenate(parts, axis=1) if parts else np.zeros((len(df), 0))

    def transform(self, df):
        return ((self._raw(df) - self.mean) / self.std).astype(np.float32)


def load_table(path: Path, fmt: str) -> pd.DataFrame:
    readers = {"csv": lambda: pd.read_csv(path), "tsv": lambda: pd.read_csv(path, sep="\t"), "parquet": lambda: pd.read_parquet(path),
               "jsonl": lambda: pd.read_json(path, lines=True), "json": lambda: pd.read_json(path), "excel": lambda: pd.read_excel(path)}
    if fmt not in readers:
        raise ValueError(f"Tabular training needs CSV, TSV, Parquet, JSON or Excel, not {fmt}")
    return readers[fmt]()


def list_images(zip_path: Path):
    members, raw = [], []
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            p = PurePosixPath(info.filename)
            if info.is_dir() or p.name.startswith(".") or "__MACOSX" in p.parts or p.suffix.lower() not in IMAGE_EXT or not p.parent.name:
                continue
            members.append(info.filename)
            raw.append(p.parent.name)
    classes = sorted(set(raw))
    if len(classes) < 2:
        raise ValueError("Image classification needs at least two class folders in the zip")
    return classes, members, [classes.index(c) for c in raw]


def image_array(img, channels: int) -> np.ndarray:
    a = np.asarray(img, dtype=np.float32) / 255.0
    a = a[..., None] if a.ndim == 2 else a
    return (a - 0.5) / 0.5  # channels-last, scaled to [-1, 1]


def jitter_and_crop(img, augment: dict, r: list[float]):
    """Random brightness/contrast change and random crop-and-resize (zoom), driven by 4 random numbers in [0, 1)."""
    from PIL import ImageEnhance

    if augment.get("brightness"):
        img = ImageEnhance.Brightness(img).enhance(1 + (r[0] * 2 - 1) * float(augment["brightness"]))
    if augment.get("contrast"):
        img = ImageEnhance.Contrast(img).enhance(1 + (r[1] * 2 - 1) * float(augment["contrast"]))
    if augment.get("zoom"):
        w, h = img.size
        scale = 1 - r[2] * float(augment["zoom"])
        cw, ch = max(1, int(w * scale)), max(1, int(h * scale))
        x0, y0 = int((w - cw) * r[3]), int((h - ch) * r[2])
        img = img.crop((x0, y0, x0 + cw, y0 + ch)).resize((w, h))
    return img


class ZipBatches(keras.utils.PyDataset):
    def __init__(self, zip_path, members, labels, size, channels, batch_size, shuffle=False, augment=None, seed=0, **kw):
        super().__init__(**kw)
        self.zip_path, self.members, self.labels = zip_path, list(members), np.asarray(labels)
        self.size, self.channels, self.bs, self.shuffle, self.augment = size, channels, batch_size, shuffle, augment or {}
        self.rng = np.random.default_rng(seed)
        self.order = np.arange(len(self.members))
        self._zf = None
        if shuffle:
            self.rng.shuffle(self.order)

    def __len__(self):
        return math.ceil(len(self.members) / self.bs)

    def load(self, name):
        from PIL import Image, ImageOps

        if self._zf is None:
            self._zf = zipfile.ZipFile(self.zip_path)
        img = Image.open(io.BytesIO(self._zf.read(name))).convert("L" if self.channels == 1 else "RGB").resize((self.size, self.size))
        if self.augment.get("flip") and self.rng.random() < 0.5:
            img = ImageOps.mirror(img)
        if self.augment.get("vflip") and self.rng.random() < 0.5:
            img = ImageOps.flip(img)
        if self.augment.get("rotate"):
            img = img.rotate(float((self.rng.random() * 2 - 1) * float(self.augment["rotate"])))
        if self.augment:
            img = jitter_and_crop(img, self.augment, self.rng.random(4).tolist())
        return image_array(img, self.channels)

    def __getitem__(self, i):
        idx = self.order[i * self.bs:(i + 1) * self.bs]
        return np.stack([self.load(self.members[j]) for j in idx]), self.labels[idx]

    def on_epoch_end(self):
        if self.shuffle:
            self.rng.shuffle(self.order)
