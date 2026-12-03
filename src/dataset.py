"""
PyTorch datasets for ZZZ 720p->1080p QuickSRNet-Medium 1.5x training and validation.
All tensors are strictly RGB float32 normalized to [0, 1].
"""

import json
import os
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from degradation import degrade_patch_first_order

cv2.setNumThreads(1)


def _read_rgb(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Failed to read image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _to_tensor01(rgb_u8: np.ndarray) -> torch.Tensor:
    # HWC uint8 -> CHW float32 in [0, 1]
    arr = np.ascontiguousarray(rgb_u8.transpose(2, 0, 1))
    return torch.from_numpy(arr).float().div_(255.0)


class ZZZHybridSRDataset(Dataset):
    """
    Hybrid dataset matching 720p_1080p.html's target ~50% HEVC / 20% AV1 / 20% WebP / 10% JPEG mix:
      - real_prob (default 0.70): exact pixel-aligned real ffmpeg -bf 0 720p crops
        (75% HEVC [hevc_nvenc weak/mid + libx265] + 25% AV1 [av1_nvenc])
      - 1 - real_prob (default 0.30): fresh online first-order degraded crops
        (mild blur + Bilinear/Area/Bicubic 1.5x + mild Sinc + 2% HEIC / 2% AVIF / 66% WebP / 30% JPEG)
      -> Overall codec mix: ~53% HEVC/HEIC, ~18% AV1/AVIF, ~20% WebP, ~9% JPEG.
    Uses contiguous uint8 NVMe memmaps (hr_tiles.bin / lr_tiles.bin) when available for <0.1 ms patch slicing.
    """

    def __init__(
        self,
        data_root: str | Path,
        real_prob: float = 0.70,
        hr_crop: int = 288,
        virtual_length: int = 200_000,
    ):
        super().__init__()
        self.root = Path(data_root)
        self.train_dir = self.root / "train"
        meta_path = self.train_dir / "memmap_meta.json"
        self.use_memmap = meta_path.exists()
        if self.use_memmap:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            self.n_tiles = int(meta["count"])
            self.hr_shape = tuple(meta["hr_shape"])
            self.lr_shape = tuple(meta["lr_shape"])
            self.hr_bin = self.train_dir / "hr_tiles.bin"
            self.lr_bin = self.train_dir / "lr_tiles.bin"
            self._hr_mm = None
            self._lr_mm = None
        else:
            self.hr_dir = self.train_dir / "hr"
            self.lr_dir = self.train_dir / "lr_real"
            self.names = sorted([p.name for p in self.hr_dir.glob("*.png")])
            if not self.names:
                raise RuntimeError(f"No training PNGs found in {self.hr_dir}")
            self.n_tiles = len(self.names)

        self.real_prob = real_prob
        self.hr_crop = hr_crop
        self.lr_crop = (hr_crop * 2) // 3
        self.virtual_length = virtual_length
        self._rng = None

    def _init_worker(self):
        if self._rng is None:
            cv2.setNumThreads(1)
            wi = torch.utils.data.get_worker_info()
            seed = (wi.seed if wi is not None else torch.initial_seed()) & 0xFFFFFFFF
            self._rng = random.Random(seed)
            if self.use_memmap:
                self._hr_mm = np.memmap(self.hr_bin, dtype=np.uint8, mode="r", shape=self.hr_shape)
                self._lr_mm = np.memmap(self.lr_bin, dtype=np.uint8, mode="r", shape=self.lr_shape)

    def __len__(self) -> int:
        return self.virtual_length

    def __getitem__(self, idx: int):
        self._init_worker()
        rng = self._rng
        tile_idx = rng.randrange(self.n_tiles)

        # Sample crop origin divisible by 3 so HR (3*r, 3*c) aligns pixel-accurately to LR (2*r, 2*c)
        max_r = (576 - self.hr_crop) // 3
        max_c = (576 - self.hr_crop) // 3
        r = rng.randint(0, max_r)
        c = rng.randint(0, max_c)
        y_hr, x_hr = r * 3, c * 3
        y_lr, x_lr = r * 2, c * 2

        if self.use_memmap:
            hr = np.array(self._hr_mm[tile_idx, y_hr : y_hr + self.hr_crop, x_hr : x_hr + self.hr_crop], copy=True)
            if rng.random() < self.real_prob:
                lr = np.array(self._lr_mm[tile_idx, y_lr : y_lr + self.lr_crop, x_lr : x_lr + self.lr_crop], copy=True)
            else:
                lr = degrade_patch_first_order(hr, rng=rng, codec_probs=(0.02, 0.02, 0.66, 0.30))
        else:
            name = self.names[tile_idx]
            hr_tile = _read_rgb(self.hr_dir / name)
            hr = hr_tile[y_hr : y_hr + self.hr_crop, x_hr : x_hr + self.hr_crop]
            if rng.random() < self.real_prob:
                lr_tile = _read_rgb(self.lr_dir / name)
                lr = lr_tile[y_lr : y_lr + self.lr_crop, x_lr : x_lr + self.lr_crop]
            else:
                lr = degrade_patch_first_order(hr, rng=rng, codec_probs=(0.02, 0.02, 0.66, 0.30))

        # Geometric augmentation (identical for LR and HR)
        if rng.random() < 0.5:
            hr = hr[:, ::-1, :]
            lr = lr[:, ::-1, :]
        if rng.random() < 0.5:
            hr = hr[::-1, :, :]
            lr = lr[::-1, :, :]
        if rng.random() < 0.5:
            hr = np.rot90(hr, 1)
            lr = np.rot90(lr, 1)

        return _to_tensor01(lr), _to_tensor01(hr)


class ZZZValDataset(Dataset):
    """Full-resolution 1280x720 real libx265 LR -> 1920x1080 HR validation pairs."""

    def __init__(self, data_root: str | Path):
        super().__init__()
        self.root = Path(data_root)
        self.hr_dir = self.root / "val" / "hr"
        self.lr_dir = self.root / "val" / "lr_real"
        self.names = sorted([p.name for p in self.hr_dir.glob("*.png")])
        if not self.names:
            raise RuntimeError(f"No validation PNGs found in {self.hr_dir}")

    def __len__(self) -> int:
        return len(self.names)

    def __getitem__(self, idx: int):
        name = self.names[idx]
        hr = _read_rgb(self.hr_dir / name)
        lr = _read_rgb(self.lr_dir / name)
        return _to_tensor01(lr), _to_tensor01(hr), name
