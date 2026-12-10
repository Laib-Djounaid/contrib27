"""Datasets read from split CSVs (columns: path,label). Priors are computed on the final augmented image."""
from __future__ import annotations

import csv
import random

import numpy as np
import torch
from PIL import Image

from .priors import ALL_PRIORS, _leaf_and_lesion, compute_priors, DEFAULT_KB

PRIOR_ORDER = list(ALL_PRIORS) + ["leaf"]
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def read_split(csv_path: str) -> list[tuple[str, str]]:
    with open(csv_path, newline="", encoding="utf-8") as f:
        return [(r["path"], r["label"]) for r in csv.DictReader(f)]


def _rrc(img: Image.Image, size: int, rng: random.Random, scale=(0.6, 1.0), ratio=(3 / 4, 4 / 3)) -> Image.Image:
    w, h = img.size
    for _ in range(10):
        area = w * h * rng.uniform(*scale)
        ar = np.exp(rng.uniform(np.log(ratio[0]), np.log(ratio[1])))
        cw, ch = int(round(np.sqrt(area * ar))), int(round(np.sqrt(area / ar)))
        if 0 < cw <= w and 0 < ch <= h:
            x, y = rng.randint(0, w - cw), rng.randint(0, h - ch)
            return img.crop((x, y, x + cw, y + ch)).resize((size, size), Image.BILINEAR)
    return _center(img, size)


def _center(img: Image.Image, size: int) -> Image.Image:
    w, h = img.size
    s = int(size * 256 / 224) / min(w, h)
    img = img.resize((max(size, round(w * s)), max(size, round(h * s))), Image.BILINEAR)
    w, h = img.size
    x, y = (w - size) // 2, (h - size) // 2
    return img.crop((x, y, x + size, y + size))


class PlantSet(torch.utils.data.Dataset):
    def __init__(self, items, classes, train: bool, size: int = 224, patch: int = 16,
                 mask_background: bool = False, kb: dict | None = None, seed: int = 0, need_priors: bool = True):
        self.items, self.cls = items, {c: i for i, c in enumerate(classes)}
        self.train, self.size, self.patch = train, size, patch
        self.mask_background = mask_background
        self.need_priors = need_priors  # False: model needs no CPU prior (GPU colour prior or prior-free run) -> faster loading
        self.kb = {**DEFAULT_KB, **(kb or {})}
        self.seed = seed

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label = self.items[i]
        img = Image.open(path).convert("RGB")
        if self.train:
            self._n = getattr(self, "_n", 0) + 1  # per-sample RNG: varies across workers, epochs and calls
            rng = random.Random(hash((torch.initial_seed(), self.seed, i, self._n)))
            img = _rrc(img, self.size, rng)
            if rng.random() < 0.5:
                img = img.transpose(Image.FLIP_LEFT_RIGHT)
        else:
            img = _center(img, self.size)
        arr = np.asarray(img, dtype=np.uint8)
        pri = compute_priors(arr, self.patch, self.kb) if self.need_priors else None
        if self.mask_background:
            leaf, _ = _leaf_and_lesion(arr, self.kb)
            arr = arr * leaf[..., None].astype(np.uint8)
        x = (arr.astype(np.float32) / 255.0 - MEAN) / STD
        x = torch.from_numpy(x.transpose(2, 0, 1).copy())
        p = torch.from_numpy(np.stack([pri[k] for k in PRIOR_ORDER])) if pri is not None else torch.zeros(1)
        return x, p, self.cls[label]
