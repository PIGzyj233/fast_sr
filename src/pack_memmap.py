"""
Pack loose 576x576 HR and 384x384 LR training PNG tiles into two contiguous uint8 memmap files
on NVMe SSD so PyTorch DataLoader workers slice patches in <0.1 ms with zero PNG decode or NTFS overhead.
"""

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

DEFAULT_DATA_ROOT = Path(__file__).resolve().parent.parent / "data"


def _load_pair(args):
    idx, hr_path, lr_path = args
    hr_bgr = cv2.imread(str(hr_path), cv2.IMREAD_COLOR)
    lr_bgr = cv2.imread(str(lr_path), cv2.IMREAD_COLOR)
    if hr_bgr is None or lr_bgr is None:
        raise FileNotFoundError(f"Failed to read pair: {hr_path}, {lr_path}")
    hr = cv2.cvtColor(hr_bgr, cv2.COLOR_BGR2RGB)
    lr = cv2.cvtColor(lr_bgr, cv2.COLOR_BGR2RGB)
    return idx, hr, lr


def _is_valid_memmap(train_dir: Path, expected_count: int) -> bool:
    meta_path = train_dir / "memmap_meta.json"
    hr_bin = train_dir / "hr_tiles.bin"
    lr_bin = train_dir / "lr_tiles.bin"
    if not (meta_path.exists() and hr_bin.exists() and lr_bin.exists()):
        return False
    try:
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        if int(meta.get("count", -1)) != expected_count:
            return False
        hr_bytes = expected_count * 576 * 576 * 3
        lr_bytes = expected_count * 384 * 384 * 3
        return hr_bin.stat().st_size == hr_bytes and lr_bin.stat().st_size == lr_bytes
    except Exception:
        return False


def main():
    parser = argparse.ArgumentParser(description="Pack training PNG tiles into contiguous uint8 memmaps.")
    parser.add_argument("--data_root", type=str, default=str(DEFAULT_DATA_ROOT), help="Dataset root containing train/hr and train/lr_real")
    parser.add_argument("--workers", type=int, default=min(12, max(2, os.cpu_count() or 4)), help="Thread workers for PNG decoding")
    parser.add_argument("--skip_if_exists", action="store_true", help="Skip packing if valid memmap files already exist")
    args = parser.parse_args()

    t0 = time.time()
    data_train = Path(args.data_root) / "train"
    hr_dir = data_train / "hr"
    lr_dir = data_train / "lr_real"
    names = sorted([p.name for p in hr_dir.glob("*.png")])
    n = len(names)
    assert n > 0, f"No PNG tiles found in {hr_dir}"

    if args.skip_if_exists and _is_valid_memmap(data_train, n):
        print(f"[Pack SKIP] Valid memmaps for {n} tiles already exist in {data_train}")
        return

    print(f"[Pack] Packing {n} HR (576x576) + LR (384x384) tiles in {data_train} (workers={args.workers})...")

    hr_bin = data_train / "hr_tiles.bin"
    lr_bin = data_train / "lr_tiles.bin"
    hr_mm = np.memmap(hr_bin, dtype=np.uint8, mode="w+", shape=(n, 576, 576, 3))
    lr_mm = np.memmap(lr_bin, dtype=np.uint8, mode="w+", shape=(n, 384, 384, 3))

    cv2.setNumThreads(1)
    chunk = 256
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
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
    meta_tmp = data_train / "memmap_meta.json.tmp"
    with open(meta_tmp, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    os.replace(meta_tmp, data_train / "memmap_meta.json")
    print(f"[Pack DONE] {n} tiles packed in {time.time() - t0:.1f}s -> {hr_bin.name}, {lr_bin.name}")


if __name__ == "__main__":
    main()
