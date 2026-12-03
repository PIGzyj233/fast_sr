"""
Render clean, full-frame (1920x1080 @ 60 FPS, no splicing, no overlays) standalone MP4 videos
for the same held-out 720p test stream across multiple upscalers/models for direct A/B playback.
"""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_and_export import load_video_frames, np_to_tensor, tensor_to_np
from fsr1 import FSR1Upscaler
from models import QuickSRNetMedium15x, load_aimet_pretrained


@torch.no_grad()
def render_video(save_mp4: Path, infer_fn, lr_frames: list, device: torch.device):
    save_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1920x1080", "-r", "60", "-i", "-",
        "-c:v", "hevc_nvenc", "-preset", "p5", "-rc", "constqp", "-qp", "12", "-bf", "0",
        "-pix_fmt", "yuv420p", "-color_range", "tv", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        str(save_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        for lr in lr_frames:
            lr_t = np_to_tensor(lr, device)
            sr_t = infer_fn(lr_t).float().clamp_(0.0, 1.0)
            proc.stdin.write(tensor_to_np(sr_t).tobytes())
    finally:
        proc.stdin.close()
        proc.wait()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--clips", nargs="+", default=["test_combat", "test_night_street", "test_ui_char"])
    parser.add_argument("--tiers", nargs="+", default=["mid_crf25", "weak_crf30"])
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_root = Path(r"e:\ai-services\fast_sr\data")
    out_root = Path(r"e:\ai-services\fast_sr\outputs\videos_by_model")

    with open(data_root / "dataset_summary.json", "r", encoding="utf-8") as f:
        ds_summary = json.load(f)
    clip_map = {c["id"]: c for c in ds_summary["test_clips"]}

    fsr_std = FSR1Upscaler(stops=0.2, denoise=False).to(device).eval()

    m_pre = QuickSRNetMedium15x().to(device).eval()
    load_aimet_pretrained(m_pre, r"e:\ai-services\fast_sr\weights\quicksrnet_medium_1.5x_checkpoint_float32.pth.tar")

    def load_sr(path: str):
        m = QuickSRNetMedium15x().to(device).eval()
        m.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["state_dict"], strict=True)
        return m

    m_a00 = load_sr(r"e:\ai-services\fast_sr\outputs\interpolated\quicksrnet_zzz_alpha_0.0.pth")
    m_a03 = load_sr(r"e:\ai-services\fast_sr\outputs\interpolated\quicksrnet_zzz_alpha_0.3.pth")
    m_a04 = load_sr(r"e:\ai-services\fast_sr\outputs\interpolated\quicksrnet_zzz_alpha_0.4.pth")

    def run_fp16(m):
        def _fn(x):
            with torch.amp.autocast("cuda", dtype=torch.float16):
                return m(x).float()
        return _fn

    models = [
        ("01_bicubic_1.5x", lambda x: F.interpolate(x, size=(1080, 1920), mode="bicubic", align_corners=False)),
        ("02_fsr1_stops0.2", lambda x: fsr_std(x, 1.5)),
        ("03_aimet_pretrained", run_fp16(m_pre)),
        ("04_quicksrnet_zzz_a0.0_pixel", run_fp16(m_a00)),
        ("05_quicksrnet_zzz_a0.3", run_fp16(m_a03)),
        ("06_quicksrnet_zzz_a0.4", run_fp16(m_a04)),
    ]

    tier_key = {"mid_crf25": "lr_mid", "weak_crf30": "lr_weak"}

    for cid in args.clips:
        clip = clip_map[cid]
        for tier in args.tiers:
            fname = f"{cid}_{tier}.mp4"
            gt_dir = out_root / "00_gt_1080p"
            in_dir = out_root / "00_input_720p"
            gt_dir.mkdir(parents=True, exist_ok=True)
            in_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(clip["hr"], gt_dir / fname)
            shutil.copy2(clip[tier_key[tier]], in_dir / fname)

            lr_frames = load_video_frames(Path(clip[tier_key[tier]]), 1280, 720, max_frames=480)
            print(f"\n[Render] {fname} ({len(lr_frames)} frames) across {len(models)} model folders...", flush=True)
            for model_dir, fn in models:
                out_mp4 = out_root / model_dir / fname
                render_video(out_mp4, fn, lr_frames, device)
                print(f"  wrote {model_dir}/{fname} ({out_mp4.stat().st_size / (1024*1024):.1f} MB)", flush=True)

    print(f"\n=== ALL STANDALONE MODEL VIDEOS READY -> {out_root} ===")


if __name__ == "__main__":
    main()
