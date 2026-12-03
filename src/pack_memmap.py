"""
Pack loose 576x576 HR and 384x384 LR training PNG tiles into two contiguous uint8 memmap files
on NVMe SSD so PyTorch DataLoader workers slice patches in <0.1 ms with zero PNG decode or NTFS overhead.
"""

import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

DATA_TRAIN = Path(r"e:\ai-services\fast_sr\data\train")


def _load_pair(args):
    idx, hr_path, lr_path = args
    hr = cv2.cvtColor(cv2.imread(str(hr_path), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    lr = cv2.cvtColor(cv2.imread(str(lr_path), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    return idx, hr, lr


def main():
    t0 = time.time()
    hr_dir = DATA_TRAIN / "hr"
    lr_dir = DATA_TRAIN / "lr_real"
    names = sorted([p.name for p in hr_dir.glob("*.png")])
    n = len(names)
    assert n > 0, "No PNG tiles found"
    print(f"[Pack] Packing {n} HR (576x576) + LR (384x384) tiles into contiguous uint8 memmaps...")

    hr_bin = DATA_TRAIN / "hr_tiles.bin"
    lr_bin = DATA_TRAIN / "lr_tiles.bin"
    hr_mm = np.memmap(hr_bin, dtype=np.uint8, mode="w+", shape=(n, 576, 576, 3))
    lr_mm = np.memmap(lr_bin, dtype=np.uint8, mode="w+", shape=(n, 384, 384, 3))

    cv2.setNumThreads(1)
    chunk = 256
    with ThreadPoolExecutor(max_workers=12) as pool:
        for start in range(0, n, chunk):
            end = min(start + chunk, n)
            tasks = [(i, hr_dir / names[i], lr_dir / names[i]) for i in range(start, end)]
            for idx, hr, lr in pool.map(_load_pair, tasks):
                hr_mm[idx] = hr
                lr_mm[idx] = lr
            if (end % 2048 == 0) or end == n:
                print(f"  packed {end}/{n} ({time.time() - t0:.1f}s)", flush=True)

    hr_mm.flush()
    lr_mm.flush()
    del hr_mm, lr_mm

    meta = {"count": n, "hr_shape": [n, 576, 576, 3], "lr_shape": [n, 384, 384, 3]}
    with open(DATA_TRAIN / "memmap_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"[Pack DONE] {n} tiles packed in {time.time() - t0:.1f}s -> {hr_bin.name}, {lr_bin.name}")


if __name__ == "__main__":
    main()
