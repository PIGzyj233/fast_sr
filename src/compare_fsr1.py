"""
Compare official AMD FSR 1.0 (EASU + RCAS, stops=0.2) against our best QuickSRNet-Medium 1.5x
models (alpha=0.3 and alpha=0.4) and Bicubic 1.5x across all 3 held-out 60 FPS ZZZ test clips
at both mid (CRF 25) and weak (CRF 30) real libx265 -bf 0 bitrates.

Generates:
  - outputs/eval/fsr1_comparison_report.json
  - outputs/eval/fsr1_vs_best_{clip}_{tier}.png (2x zoomed crops)
  - outputs/eval/fsr1_vs_best_{clip}_{tier}.mp4 (60 FPS Left=FSR 1.0 stops=0.2 | Right=QuickSRNet ZZZ a=0.3)
"""

import json
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_and_export import load_video_frames, make_crop_grid, np_to_tensor, tensor_to_np
from fsr1 import FSR1Upscaler
from metrics import calc_edge_energy, calc_psnr, calc_ssim
from models import QuickSRNetMedium15x


@torch.no_grad()
def eval_fn_on_clip(infer_fn, lr_frames: list[np.ndarray], hr_frames: list[np.ndarray], device: torch.device) -> dict:
    n = min(len(lr_frames), len(hr_frames))
    psnrs, ssims, edge_ratios, t_errs = [], [], [], []
    prev_sr, prev_hr = None, None
    for i in range(n):
        lr_t = np_to_tensor(lr_frames[i], device)
        hr_t = np_to_tensor(hr_frames[i], device)
        sr_t = infer_fn(lr_t).float().clamp_(0.0, 1.0)
        psnrs.append(calc_psnr(sr_t, hr_t))
        if i % 8 == 0:
            ssims.append(calc_ssim(sr_t, hr_t))
            edge_ratios.append(calc_edge_energy(sr_t) / max(calc_edge_energy(hr_t), 1e-8))
        if prev_sr is not None:
            t_errs.append(torch.mean(torch.abs((sr_t - prev_sr) - (hr_t - prev_hr))).item() * 255.0)
        prev_sr, prev_hr = sr_t, hr_t
    return {
        "frames": n,
        "psnr": round(sum(psnrs) / len(psnrs), 3),
        "ssim": round(sum(ssims) / len(ssims), 4),
        "edge_ratio": round(sum(edge_ratios) / len(edge_ratios), 4),
        "temporal_err": round(sum(t_errs) / max(len(t_errs), 1), 4),
    }


@torch.no_grad()
def write_fsr_vs_best_video(
    save_mp4: Path,
    fsr_model: FSR1Upscaler,
    sr_model: torch.nn.Module,
    lr_frames: list[np.ndarray],
    device: torch.device,
):
    """60 FPS split-screen video: Left = AMD FSR 1.0 (stops=0.2), Right = QuickSRNet ZZZ (a=0.3)."""
    save_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1920x1080", "-r", "60", "-i", "-",
        "-c:v", "hevc_nvenc", "-preset", "p5", "-rc", "constqp", "-qp", "14", "-bf", "0",
        "-pix_fmt", "yuv420p", "-color_range", "tv", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        str(save_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    mid_x = 960
    try:
        for lr in lr_frames:
            lr_t = np_to_tensor(lr, device)
            fsr_t = fsr_model(lr_t, scale_factor=1.5)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                sr_t = sr_model(lr_t).float().clamp_(0.0, 1.0)
            fsr_np = tensor_to_np(fsr_t)
            sr_np = tensor_to_np(sr_t)
            frame = np.empty((1080, 1920, 3), dtype=np.uint8)
            frame[:, :mid_x] = fsr_np[:, :mid_x]
            frame[:, mid_x:] = sr_np[:, mid_x:]
            frame[:, mid_x - 2 : mid_x + 2] = (255, 220, 0)
            cv2.rectangle(frame, (18, 18), (470, 56), (0, 0, 0), -1)
            cv2.putText(frame, "AMD FSR 1.0 (stops=0.2)", (28, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 190, 100), 2, cv2.LINE_AA)
            cv2.rectangle(frame, (mid_x + 18, 18), (mid_x + 490, 56), (0, 0, 0), -1)
            cv2.putText(frame, "QuickSRNet ZZZ (a=0.3)", (mid_x + 28, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (100, 255, 160), 2, cv2.LINE_AA)
            proc.stdin.write(frame.tobytes())
    finally:
        proc.stdin.close()
        proc.wait()


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_root = Path(r"e:\ai-services\fast_sr\data")
    out_eval = Path(r"e:\ai-services\fast_sr\outputs\eval")
    out_eval.mkdir(parents=True, exist_ok=True)

    fsr_std = FSR1Upscaler(stops=0.2, denoise=False).to(device).eval()
    fsr_dn = FSR1Upscaler(stops=0.2, denoise=True).to(device).eval()

    def load_sr(ckpt_path: str) -> QuickSRNetMedium15x:
        m = QuickSRNetMedium15x().to(device).eval()
        sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)["state_dict"]
        m.load_state_dict(sd, strict=True)
        return m

    m_a03 = load_sr(r"e:\ai-services\fast_sr\outputs\interpolated\quicksrnet_zzz_alpha_0.3.pth")
    m_a04 = load_sr(r"e:\ai-services\fast_sr\outputs\interpolated\quicksrnet_zzz_alpha_0.4.pth")

    # Quick GPU latency sanity check
    dummy = torch.rand(1, 3, 720, 1280, device=device)
    for _ in range(10):
        _ = fsr_std(dummy, 1.5)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(50):
        _ = fsr_std(dummy, 1.5)
    torch.cuda.synchronize()
    print(f"[Sanity] FSR 1.0 (EASU+RCAS stops=0.2) PyTorch GPU 720p->1080p: {(time.perf_counter()-t0)/50*1000:.2f} ms")

    with open(data_root / "dataset_summary.json", "r", encoding="utf-8") as f:
        ds_summary = json.load(f)

    # Frame indices and ROIs chosen to showcase crisp UI, character details, shadows, and combat VFX
    frame_idx_map = {"test_night_street": 240, "test_ui_char": 300, "test_combat": 240}
    roi_map = {
        "test_night_street": [(1480, 20, 320, 240, "Minimap/HUD"), (760, 260, 320, 240, "Character/Hair"), (160, 420, 320, 240, "Shadow/Street")],
        "test_ui_char":      [(700, 420, 320, 240, "Hand/Grip"), (440, 180, 320, 240, "Face/Eyes"), (700, 700, 320, 240, "Sword/Metal")],
        "test_combat":       [(80, 15, 340, 200, "HP_Bar/Score"), (760, 320, 340, 200, "Combat_VFX"), (1460, 820, 340, 200, "Skill_HUD")],
    }

    methods = {
        "bicubic": lambda x: F.interpolate(x, size=(1080, 1920), mode="bicubic", align_corners=False),
        "fsr1_stops0.2": lambda x: fsr_std(x, 1.5),
        "fsr1_stops0.2_denoise": lambda x: fsr_dn(x, 1.5),
        "quicksrnet_a0.3": lambda x: m_a03(x.half()).float() if False else _run_fp16(m_a03, x),
        "quicksrnet_a0.4": lambda x: _run_fp16(m_a04, x),
    }

    report = {}
    for clip in ds_summary["test_clips"]:
        cid = clip["id"]
        print(f"\n[Compare] {cid}...")
        hr_frames = load_video_frames(Path(clip["hr"]), 1920, 1080, max_frames=480)
        report[cid] = {}
        for tier, key in [("mid_crf25", "lr_mid"), ("weak_crf30", "lr_weak")]:
            lr_frames = load_video_frames(Path(clip[key]), 1280, 720, max_frames=480)
            report[cid][tier] = {}
            print(f"  {cid} / {tier} ({len(lr_frames)} frames):")
            for mname, fn in methods.items():
                res = eval_fn_on_clip(fn, lr_frames, hr_frames, device)
                report[cid][tier][mname] = res
                print(
                    f"    {mname:22s}: PSNR={res['psnr']:6.3f} dB | SSIM={res['ssim']:.4f} | "
                    f"Edge={res['edge_ratio']:.3f} | tErr={res['temporal_err']:.4f}"
                )

            # High-res 2x zoom crop comparison sheet
            fidx = min(frame_idx_map[cid], len(lr_frames) - 1)
            crop_models = {
                "Bicubic 1.5x": "bicubic",
                "FSR1.0 (s=0.2)": fsr_std,
                "FSR1.0+Denoise": fsr_dn,
                "QuickSR a=0.3": m_a03,
                "QuickSR a=0.4": m_a04,
                "1080p GT": "gt",
            }
            make_crop_grid(
                out_eval / f"fsr1_vs_best_{cid}_{tier}.png",
                crop_models,
                lr_frames[fidx],
                hr_frames[fidx],
                roi_map[cid],
                device,
            )

            # 60 FPS split-screen video: Left = FSR 1.0 stops=0.2 | Right = QuickSRNet ZZZ a=0.3
            write_fsr_vs_best_video(
                out_eval / f"fsr1_vs_best_{cid}_{tier}.mp4",
                fsr_std,
                m_a03,
                lr_frames,
                device,
            )

    out_json = out_eval / "fsr1_comparison_report.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\n=== FSR 1.0 vs QuickSRNet COMPARISON COMPLETE -> {out_json} ===")


@torch.no_grad()
def _run_fp16(model, x):
    with torch.amp.autocast("cuda", dtype=torch.float16):
        return model(x).float()


if __name__ == "__main__":
    main()
