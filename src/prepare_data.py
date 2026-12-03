"""
Prepare Zenless Zone Zero (ZZZ) 1080p->720p dataset for QuickSRNet-Medium 1.5x training.

Zero-leakage split:
  Train:
    - 2026-12-02_18-42-57.mp4 [0..201s]   (Daytime Lumina Square outdoor/architecture)
    - 2026-12-02_18-46-50.mp4 [0..112s]   (Dense Inventory/Shop UI; auto-filters trailing grey/static frames)
    - 2026-12-02_18-49-08.mp4 [0..89s]    (Nighttime dark shadows & street)
    - 2026-12-02_18-51-33.mp4 [0..220s]   (Combat, VFX, damage numbers, close-ups)
  Val (full 1080p HR + real libx265 -bf 0 720p LR):
    - 2026-12-02_18-59-01.mp4 [0..12s]    (Unseen overcast street video)
    - 2026-12-02_18-51-33.mp4 [235..245s] (Unseen combat slice, 15s guard gap after train)
  Test (held-out 8s 60fps continuous clips, real libx265 -bf 0 at mid CRF 25 & weak CRF 30):
    - test_night_street: 2026-12-02_18-59-29.mp4 [10..18s]
    - test_ui_char:      2026-12-02_18-59-29.mp4 [90..98s]
    - test_combat:       2026-12-02_18-51-33.mp4 [252..260s]
"""

import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

VIDEO_DIR = Path(r"E:\recodevideo")
DATA_DIR = Path(r"e:\ai-services\fast_sr\data")
TMP_DIR = DATA_DIR / "tmp_encoded"

# Exact 1.5x-aligned 576x576 HR -> 384x384 LR tile origins (all divisible by 3, yielding even LR coords)
TILE_HR = 576
TILE_LR = 384
HR_XS = [0, 447, 897, 1344]  # LR_XS = [0, 298, 598, 896]
HR_YS = [0, 504]             # LR_YS = [0, 336]

TRAIN_SOURCES = [
    {"id": "day_town",  "file": "2026-12-02_18-42-57.mp4", "start": 0, "dur": 201, "stride": 20},
    {"id": "ui_shop",   "file": "2026-12-02_18-46-50.mp4", "start": 0, "dur": 112, "stride": 12},
    {"id": "night_str", "file": "2026-12-02_18-49-08.mp4", "start": 0, "dur": 89,  "stride": 12},
    {"id": "combat",    "file": "2026-12-02_18-51-33.mp4", "start": 0, "dur": 220, "stride": 20},
]

# 4 realistic cloud-gaming 720p -bf 0 encoder profiles
REAL_CODECS = [
    {
        "name": "hevc_nvenc_weak",
        "vf": "scale=1280:720:flags=bilinear:in_color_matrix=bt709:out_color_matrix=bt709:in_range=tv:out_range=tv,format=yuv420p",
        "enc": ["-c:v", "hevc_nvenc", "-preset", "p4", "-bf", "0", "-rc", "vbr", "-cq", "32", "-b:v", "0", "-g", "120"],
    },
    {
        "name": "hevc_nvenc_mid",
        "vf": "scale=1280:720:flags=area:in_color_matrix=bt709:out_color_matrix=bt709:in_range=tv:out_range=tv,format=yuv420p",
        "enc": ["-c:v", "hevc_nvenc", "-preset", "p4", "-bf", "0", "-rc", "vbr", "-cq", "26", "-b:v", "0", "-g", "120"],
    },
    {
        "name": "av1_nvenc_midlow",
        "vf": "scale=1280:720:flags=bicubic:in_color_matrix=bt709:out_color_matrix=bt709:in_range=tv:out_range=tv,format=yuv420p",
        "enc": ["-c:v", "av1_nvenc", "-preset", "p4", "-bf", "0", "-rc", "vbr", "-cq", "35", "-b:v", "0", "-g", "120"],
    },
    {
        "name": "libx265_midlow",
        "vf": "scale=1280:720:flags=bilinear:in_color_matrix=bt709:out_color_matrix=bt709:in_range=tv:out_range=tv,format=yuv420p",
        "enc": ["-c:v", "libx265", "-preset", "superfast", "-crf", "27", "-x265-params", "bframes=0:scenecut=0:keyint=120:log-level=error"],
    },
]

VAL_SOURCES = [
    {"id": "val_street", "file": "2026-12-02_18-59-01.mp4", "start": 0,   "dur": 12, "stride": 30},
    {"id": "val_combat", "file": "2026-12-02_18-51-33.mp4", "start": 235, "dur": 10, "stride": 30},
]

TEST_CLIPS = [
    {"id": "test_night_street", "file": "2026-12-02_18-59-29.mp4", "start": 10,  "dur": 8},
    {"id": "test_ui_char",      "file": "2026-12-02_18-59-29.mp4", "start": 90,  "dur": 8},
    {"id": "test_combat",       "file": "2026-12-02_18-51-33.mp4", "start": 252, "dur": 8},
]


def run_cmd(cmd):
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Command failed: {' '.join(cmd)}\nSTDERR:\n{res.stderr[-2000:]}")
    return res.stdout


def encode_clip(src: Path, dst: Path, start: int, dur: int, vf: str, enc_args: list[str]):
    if dst.exists() and dst.stat().st_size > 10_000:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-ss", str(start), "-t", str(dur), "-i", str(src),
        "-an", "-sn", "-fps_mode", "cfr", "-r", "60",
        "-vf", vf,
        *enc_args,
        "-color_range", "tv", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        str(dst),
    ]
    run_cmd(cmd)


def open_ffmpeg_rgb_pipe(video_path: Path, width: int, height: int, start: int = 0, dur: int | None = None, stride: int = 1):
    cmd = ["ffmpeg", "-v", "error"]
    if start > 0:
        cmd += ["-ss", str(start)]
    if dur is not None:
        cmd += ["-t", str(dur)]
    vf_parts = []
    if stride > 1:
        vf_parts.append(f"select=not(mod(n\\,{stride}))")
    vf_parts.append("scale=in_color_matrix=bt709:in_range=tv:out_range=full,format=rgb24")
    cmd += [
        "-i", str(video_path),
        "-an", "-sn",
        "-fps_mode", "passthrough" if stride > 1 else "cfr",
        "-vf", ",".join(vf_parts),
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=width * height * 3 * 4)


def read_frame(proc, width: int, height: int):
    nbytes = width * height * 3
    buf = proc.stdout.read(nbytes)
    if len(buf) < nbytes:
        return None
    return np.frombuffer(buf, dtype=np.uint8).reshape((height, width, 3))


def verify_alignment(hr: np.ndarray, lr: np.ndarray, label: str):
    up = cv2.resize(lr, (hr.shape[1], hr.shape[0]), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    hr_f = hr.astype(np.float32)
    scores = {}
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            y0_h, y1_h = max(0, dy), hr.shape[0] + min(0, dy)
            x0_h, x1_h = max(0, dx), hr.shape[1] + min(0, dx)
            y0_u, y1_u = max(0, -dy), hr.shape[0] + min(0, -dy)
            x0_u, x1_u = max(0, -dx), hr.shape[1] + min(0, -dx)
            mse = np.mean((hr_f[y0_h:y1_h, x0_h:x1_h] - up[y0_u:y1_u, x0_u:x1_u]) ** 2)
            psnr = 10.0 * np.log10(255.0 * 255.0 / max(mse, 1e-8))
            scores[(dx, dy)] = psnr
    best_shift = max(scores, key=scores.get)
    print(f"  [AlignCheck {label}] (0,0) PSNR={scores[(0,0)]:.2f} dB | best_shift={best_shift} ({scores[best_shift]:.2f} dB)")
    if best_shift != (0, 0):
        raise RuntimeError(f"Pixel misalignment detected on {label}: best_shift={best_shift}, scores={scores}")


def save_png_rgb(path: Path, rgb: np.ndarray):
    # OpenCV expects BGR; compression level 1 is lossless and ~3x faster to write/read
    cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 1])


def prepare_train():
    hr_dir = DATA_DIR / "train" / "hr"
    lr_dir = DATA_DIR / "train" / "lr_real"
    hr_dir.mkdir(parents=True, exist_ok=True)
    lr_dir.mkdir(parents=True, exist_ok=True)

    stats = {"sources": {}, "total_frames": 0, "total_tiles": 0}
    pool = ThreadPoolExecutor(max_workers=8)
    futures = []

    for src_cfg in TRAIN_SOURCES:
        sid = src_cfg["id"]
        vpath = VIDEO_DIR / src_cfg["file"]
        dur = src_cfg["dur"]
        stride = src_cfg["stride"]
        print(f"\n[Train] Processing {sid} ({src_cfg['file']}, 0..{dur}s, stride={stride})...")

        # 1) Encode 4 real 720p -bf 0 streams
        enc_paths = []
        for codec in REAL_CODECS:
            out_mp4 = TMP_DIR / f"{sid}_{codec['name']}.mp4"
            print(f"  Encoding 720p stream: {codec['name']}...")
            encode_clip(vpath, out_mp4, src_cfg["start"], dur, codec["vf"], codec["enc"])
            enc_paths.append((codec["name"], out_mp4))

        # 2) Stream HR and all 4 LR videos in lockstep (pre-strided inside ffmpeg for 10x speed)
        p_hr = open_ffmpeg_rgb_pipe(vpath, 1920, 1080, start=src_cfg["start"], dur=dur, stride=stride)
        p_lrs = [(cname, open_ffmpeg_rgb_pipe(ep, 1280, 720, stride=stride)) for cname, ep in enc_paths]

        prev_small = None
        kept = 0
        skipped_flat = 0
        skipped_dup = 0
        aligned_checked = set()
        sidx = 0

        try:
            while True:
                hr = read_frame(p_hr, 1920, 1080)
                lrs = [(cname, read_frame(p, 1280, 720)) for cname, p in p_lrs]
                if hr is None or any(x is None for _, x in lrs):
                    break

                fidx = sidx * stride
                # Downsampled proxy for fast flat/duplicate check
                small = cv2.resize(hr, (160, 90), interpolation=cv2.INTER_AREA).astype(np.float32)
                if small.std() < 12.0 or small.mean() < 6.0:
                    skipped_flat += 1
                elif prev_small is not None and np.mean(np.abs(small - prev_small)) < 3.0:
                    skipped_dup += 1
                else:
                    prev_small = small
                    c_idx = kept % len(lrs)
                    cname, lr = lrs[c_idx]

                    # Verify 0-pixel shift once per codec on first non-flat frame
                    if cname not in aligned_checked:
                        verify_alignment(hr, lr, f"{sid}/{cname}")
                        aligned_checked.add(cname)

                    # Extract all 8 exact-aligned tiles (576x576 HR <-> 384x384 LR)
                    for ty, y_hr in enumerate(HR_YS):
                        y_lr = (y_hr * 2) // 3
                        for tx, x_hr in enumerate(HR_XS):
                            x_lr = (x_hr * 2) // 3
                            hr_tile = hr[y_hr:y_hr + TILE_HR, x_hr:x_hr + TILE_HR].copy()
                            lr_tile = lr[y_lr:y_lr + TILE_LR, x_lr:x_lr + TILE_LR].copy()
                            # Skip nearly uniform tiles (e.g. pure black sidebars)
                            if hr_tile.std() < 6.0:
                                continue
                            stem = f"{sid}_f{fidx:05d}_t{ty}{tx}_{cname}.png"
                            futures.append(pool.submit(save_png_rgb, hr_dir / stem, hr_tile))
                            futures.append(pool.submit(save_png_rgb, lr_dir / stem, lr_tile))
                            stats["total_tiles"] += 1
                    kept += 1
                sidx += 1
        finally:
            p_hr.stdout.close()
            p_hr.wait()
            for _, p in p_lrs:
                p.stdout.close()
                p.wait()

        # Flush writes per source to bound memory
        for fut in futures:
            fut.result()
        futures.clear()

        stats["sources"][sid] = {
            "total_sampled": sidx,
            "kept_frames": kept,
            "skipped_flat": skipped_flat,
            "skipped_dup": skipped_dup,
        }
        stats["total_frames"] += kept
        print(f"  Done {sid}: kept={kept} frames (flat_skip={skipped_flat}, dup_skip={skipped_dup})")

    pool.shutdown(wait=True)
    return stats


def prepare_val():
    hr_dir = DATA_DIR / "val" / "hr"
    lr_dir = DATA_DIR / "val" / "lr_real"
    hr_dir.mkdir(parents=True, exist_ok=True)
    lr_dir.mkdir(parents=True, exist_ok=True)

    count = 0
    for vcfg in VAL_SOURCES:
        vid = vcfg["id"]
        vpath = VIDEO_DIR / vcfg["file"]
        # First create exact HR reference clip (lossless/near-lossless) and paired real libx265 720p clip
        lr_mp4 = TMP_DIR / f"{vid}_libx265.mp4"
        encode_clip(
            vpath, lr_mp4, vcfg["start"], vcfg["dur"],
            "scale=1280:720:flags=bilinear:in_color_matrix=bt709:out_color_matrix=bt709:in_range=tv:out_range=tv,format=yuv420p",
            ["-c:v", "libx265", "-preset", "medium", "-crf", "27", "-x265-params", "bframes=0:scenecut=0:keyint=120:log-level=error"],
        )
        p_hr = open_ffmpeg_rgb_pipe(vpath, 1920, 1080, start=vcfg["start"], dur=vcfg["dur"])
        p_lr = open_ffmpeg_rgb_pipe(lr_mp4, 1280, 720)
        fidx = 0
        checked = False
        try:
            while True:
                hr = read_frame(p_hr, 1920, 1080)
                lr = read_frame(p_lr, 1280, 720)
                if hr is None or lr is None:
                    break
                if fidx % vcfg["stride"] == 0 and hr.std() >= 12.0:
                    if not checked:
                        verify_alignment(hr, lr, vid)
                        checked = True
                    stem = f"{vid}_f{fidx:04d}.png"
                    save_png_rgb(hr_dir / stem, hr)
                    save_png_rgb(lr_dir / stem, lr)
                    count += 1
                fidx += 1
        finally:
            p_hr.stdout.close()
            p_hr.wait()
            p_lr.stdout.close()
            p_lr.wait()
    print(f"\n[Val] Saved {count} full-resolution 1080p/720p validation pairs.")
    return count


def prepare_test():
    test_dir = DATA_DIR / "test"
    test_dir.mkdir(parents=True, exist_ok=True)
    meta = []
    for tcfg in TEST_CLIPS:
        tid = tcfg["id"]
        vpath = VIDEO_DIR / tcfg["file"]
        hr_mp4 = test_dir / f"{tid}_hr_1080p.mp4"
        lr_mid = test_dir / f"{tid}_lr_720p_mid_crf25.mp4"
        lr_weak = test_dir / f"{tid}_lr_720p_weak_crf30.mp4"

        print(f"\n[Test] Preparing {tid} ({tcfg['file']} [{tcfg['start']}..{tcfg['start']+tcfg['dur']}s])...")
        # High-fidelity CFR 1080p reference clip (CRF 10 HEVC, frame-exact)
        encode_clip(
            vpath, hr_mp4, tcfg["start"], tcfg["dur"],
            "scale=1920:1080:in_color_matrix=bt709:out_color_matrix=bt709:in_range=tv:out_range=tv,format=yuv420p",
            ["-c:v", "hevc_nvenc", "-preset", "p5", "-rc", "constqp", "-qp", "10", "-bf", "0", "-g", "60"],
        )
        # Real cloud-gaming 720p streams encoded directly from hr_mp4 for guaranteed 1:1 frame correspondence
        encode_clip(
            hr_mp4, lr_mid, 0, tcfg["dur"],
            "scale=1280:720:flags=bilinear:in_color_matrix=bt709:out_color_matrix=bt709:in_range=tv:out_range=tv,format=yuv420p",
            ["-c:v", "libx265", "-preset", "medium", "-crf", "25", "-x265-params", "bframes=0:scenecut=0:keyint=120:log-level=error"],
        )
        encode_clip(
            hr_mp4, lr_weak, 0, tcfg["dur"],
            "scale=1280:720:flags=bilinear:in_color_matrix=bt709:out_color_matrix=bt709:in_range=tv:out_range=tv,format=yuv420p",
            ["-c:v", "libx265", "-preset", "medium", "-crf", "30", "-x265-params", "bframes=0:scenecut=0:keyint=120:log-level=error"],
        )
        # Verify alignment on first frame
        p_hr = open_ffmpeg_rgb_pipe(hr_mp4, 1920, 1080)
        p_lr = open_ffmpeg_rgb_pipe(lr_mid, 1280, 720)
        hr0 = read_frame(p_hr, 1920, 1080)
        lr0 = read_frame(p_lr, 1280, 720)
        p_hr.stdout.close(); p_hr.wait()
        p_lr.stdout.close(); p_lr.wait()
        verify_alignment(hr0, lr0, f"{tid}/mid")

        mid_kbps = lr_mid.stat().st_size * 8 / (tcfg["dur"] * 1000)
        weak_kbps = lr_weak.stat().st_size * 8 / (tcfg["dur"] * 1000)
        print(f"  {tid}: mid={mid_kbps:.0f} kbps, weak={weak_kbps:.0f} kbps")
        meta.append({
            "id": tid,
            "hr": str(hr_mp4),
            "lr_mid": str(lr_mid),
            "lr_weak": str(lr_weak),
            "mid_kbps": round(mid_kbps, 1),
            "weak_kbps": round(weak_kbps, 1),
        })
    return meta


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    train_stats = prepare_train()
    val_count = prepare_val()
    test_meta = prepare_test()

    summary = {
        "train": train_stats,
        "val_pairs": val_count,
        "test_clips": test_meta,
    }
    with open(DATA_DIR / "dataset_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # Clean temporary full-length encoded videos
    shutil.rmtree(TMP_DIR, ignore_errors=True)
    print("\n=== DATASET PREPARATION COMPLETE ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
