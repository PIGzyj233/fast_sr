"""
Stage 3 Weight Interpolation, Held-out 60 FPS Video Benchmark, Visual Comparisons,
and Dynamic-Width ONNX Export + Verification.
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics import calc_edge_energy, calc_psnr, calc_ssim
from models import QuickSRNetFolded15x, QuickSRNetMedium15x, build_sr_model, load_aimet_pretrained, load_sr_checkpoint


def open_rgb_reader(video_path: Path, width: int, height: int):
    cmd = [
        "ffmpeg", "-v", "error", "-i", str(video_path),
        "-an", "-sn", "-fps_mode", "cfr", "-r", "60",
        "-vf", "scale=in_color_matrix=bt709:in_range=tv:out_range=full,format=rgb24",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=width * height * 3 * 4)


def load_video_frames(video_path: Path, width: int, height: int, max_frames: int = 480) -> list[np.ndarray]:
    proc = open_rgb_reader(video_path, width, height)
    nbytes = width * height * 3
    frames = []
    try:
        while len(frames) < max_frames:
            buf = proc.stdout.read(nbytes)
            if len(buf) < nbytes:
                break
            frames.append(np.frombuffer(buf, dtype=np.uint8).reshape((height, width, 3)).copy())
    finally:
        proc.stdout.close()
        proc.wait()
    return frames


def interpolate_state_dicts(sd_pixel: dict, sd_gan: dict, alpha: float) -> dict:
    out = {}
    for k in sd_pixel:
        out[k] = (1.0 - alpha) * sd_pixel[k].float() + alpha * sd_gan[k].float()
    return out


def np_to_tensor(rgb_u8: np.ndarray, device: torch.device) -> torch.Tensor:
    t = torch.from_numpy(np.ascontiguousarray(rgb_u8.transpose(2, 0, 1))).unsqueeze(0)
    return t.to(device=device, dtype=torch.float32).div_(255.0)


def tensor_to_np(t: torch.Tensor) -> np.ndarray:
    arr = t.squeeze(0).clamp(0.0, 1.0).mul(255.0).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()
    return arr


@torch.no_grad()
def eval_model_on_clip(
    model_or_bicubic,
    lr_frames: list[np.ndarray],
    hr_frames: list[np.ndarray],
    device: torch.device,
) -> dict:
    n = min(len(lr_frames), len(hr_frames))
    psnrs, ssims, edge_ratios, t_errs = [], [], [], []
    prev_sr = None
    prev_hr = None

    for i in range(n):
        lr_t = np_to_tensor(lr_frames[i], device)
        hr_t = np_to_tensor(hr_frames[i], device)
        if model_or_bicubic == "bicubic":
            sr_t = F.interpolate(lr_t, size=hr_t.shape[-2:], mode="bicubic", align_corners=False).clamp_(0.0, 1.0)
        else:
            with torch.amp.autocast("cuda", dtype=torch.float16):
                sr_t = model_or_bicubic(lr_t)
            sr_t = sr_t.float().clamp_(0.0, 1.0)

        psnrs.append(calc_psnr(sr_t, hr_t))
        if i % 8 == 0:
            ssims.append(calc_ssim(sr_t, hr_t))
            edge_ratios.append(calc_edge_energy(sr_t) / max(calc_edge_energy(hr_t), 1e-8))
        if prev_sr is not None:
            # Temporal flicker error relative to true 60fps frame difference (0..255 scale, lower is better)
            diff_sr = sr_t - prev_sr
            diff_hr = hr_t - prev_hr
            t_errs.append(torch.mean(torch.abs(diff_sr - diff_hr)).item() * 255.0)
        prev_sr = sr_t
        prev_hr = hr_t

    return {
        "frames": n,
        "psnr": round(sum(psnrs) / len(psnrs), 3),
        "ssim": round(sum(ssims) / len(ssims), 4),
        "edge_ratio": round(sum(edge_ratios) / len(edge_ratios), 4),
        "temporal_err": round(sum(t_errs) / max(len(t_errs), 1), 4),
    }


def make_crop_grid(
    save_path: Path,
    models_dict: dict,
    lr_frame: np.ndarray,
    hr_frame: np.ndarray,
    boxes: list[tuple[int, int, int, int, str]],
    device: torch.device,
):
    """Create zoomed 2x side-by-side crop comparison image for multiple ROIs."""
    lr_t = np_to_tensor(lr_frame, device)
    outputs = {}
    with torch.no_grad():
        for label, m in models_dict.items():
            if m == "bicubic":
                sr = F.interpolate(lr_t, size=hr_frame.shape[:2], mode="bicubic", align_corners=False).clamp_(0.0, 1.0)
                outputs[label] = tensor_to_np(sr)
            elif m == "gt":
                outputs[label] = hr_frame
            else:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    sr = m(lr_t)
                outputs[label] = tensor_to_np(sr.float())

    cols = list(models_dict.keys())
    zoom = 2
    pad = 8
    header_h = 34
    rows_imgs = []

    for x, y, w, h, roi_name in boxes:
        cw, ch = w * zoom, h * zoom
        row = np.full((ch + header_h, len(cols) * (cw + pad) + pad, 3), 24, dtype=np.uint8)
        for ci, col in enumerate(cols):
            crop = outputs[col][y : y + h, x : x + w]
            crop_z = cv2.resize(crop, (cw, ch), interpolation=cv2.INTER_NEAREST)
            x0 = pad + ci * (cw + pad)
            row[header_h : header_h + ch, x0 : x0 + cw] = crop_z
            title = f"{col} ({roi_name})" if ci == 0 else col
            cv2.putText(row, title, (x0 + 4, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (240, 240, 240), 1, cv2.LINE_AA)
        rows_imgs.append(row)

    grid = np.vstack(rows_imgs)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(save_path), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))


@torch.no_grad()
def write_split_comparison_video(
    save_mp4: Path,
    model: torch.nn.Module,
    model_label: str,
    lr_frames: list[np.ndarray],
    device: torch.device,
):
    """Write 60 FPS split-screen comparison video: Left=Bicubic 1.5x, Right=QuickSRNet ZZZ."""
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
            bic_t = F.interpolate(lr_t, size=(1080, 1920), mode="bicubic", align_corners=False).clamp_(0.0, 1.0)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                sr_t = model(lr_t).float().clamp_(0.0, 1.0)
            bic_np = tensor_to_np(bic_t)
            sr_np = tensor_to_np(sr_t)
            frame = np.empty((1080, 1920, 3), dtype=np.uint8)
            frame[:, :mid_x] = bic_np[:, :mid_x]
            frame[:, mid_x:] = sr_np[:, mid_x:]
            frame[:, mid_x - 2 : mid_x + 2] = (255, 220, 0)
            cv2.rectangle(frame, (18, 18), (340, 56), (0, 0, 0), -1)
            cv2.putText(frame, "720p -> Bicubic 1.5x", (28, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.rectangle(frame, (mid_x + 18, 18), (mid_x + 510, 56), (0, 0, 0), -1)
            cv2.putText(frame, f"720p -> {model_label}", (mid_x + 28, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (100, 255, 160), 2, cv2.LINE_AA)
            proc.stdin.write(frame.tobytes())
    finally:
        proc.stdin.close()
        proc.wait()


def _convert_onnx_d2s_to_dcr(crd_onnx_path: Path, dcr_onnx_path: Path):
    """
    Convert DepthToSpace(mode='CRD', blocksize=3) -> DepthToSpace(mode='DCR', blocksize=3)
    by permuting the 27 output channels of the preceding conv_last from [C=3, r=3, c=3] to [r=3, c=3, C=3].
    Preferred fast-path for Qualcomm QNN/SNPE and TFLite GPU.
    """
    from onnx import numpy_helper

    model = onnx.load(str(crd_onnx_path))
    d2s_nodes = [n for n in model.graph.node if n.op_type == "DepthToSpace"]
    assert len(d2s_nodes) == 1, f"Expected 1 DepthToSpace node, found {len(d2s_nodes)}"
    d2s = d2s_nodes[0]

    # Build perm index: CRD idx = c*9 + r*3 + k -> DCR idx = (r*3 + k)*3 + c
    perm = [c * 9 + r * 3 + k for r in range(3) for k in range(3) for c in range(3)]

    # Find last Conv node (preceding Clip -> DepthToSpace)
    conv_nodes = [n for n in model.graph.node if n.op_type == "Conv"]
    last_conv = conv_nodes[-1]
    w_name = last_conv.input[1]
    b_name = last_conv.input[2] if len(last_conv.input) > 2 else None

    for init in model.graph.initializer:
        if init.name == w_name:
            arr = numpy_helper.to_array(init)
            assert arr.shape[0] == 27, f"Unexpected conv_last out_channels: {arr.shape}"
            init.CopyFrom(numpy_helper.from_array(arr[perm].copy(), name=w_name))
        elif b_name and init.name == b_name:
            arr = numpy_helper.to_array(init)
            init.CopyFrom(numpy_helper.from_array(arr[perm].copy(), name=b_name))

    for attr in d2s.attribute:
        if attr.name == "mode":
            attr.s = b"DCR"

    onnx.checker.check_model(model)
    onnx.save(model, str(dcr_onnx_path))


def export_and_verify_onnx(model: torch.nn.Module, onnx_path: Path, device: torch.device, export_dcr: bool = True) -> dict:
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    if hasattr(model, "collapse_for_deploy"):
        model_cpu = model.collapse_for_deploy().cpu().float().eval()
    else:
        model_cpu = QuickSRNetMedium15x().eval()
        model_cpu.load_state_dict({k: v.cpu().float() for k, v in model.state_dict().items()}, strict=True)

    dummy = torch.rand(1, 3, 720, 1280, dtype=torch.float32)
    torch.onnx.export(
        model_cpu,
        dummy,
        str(onnx_path),
        input_names=["lr_rgb"],
        output_names=["hr_rgb"],
        dynamic_axes={
            "lr_rgb": {0: "batch", 2: "height", 3: "width"},
            "hr_rgb": {0: "batch", 2: "height_out", 3: "width_out"},
        },
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)

    op_types = [n.op_type for n in onnx_model.graph.node]
    if isinstance(model_cpu, QuickSRNetFolded15x):
        forbidden = [op for op in op_types if op in ("Transpose", "Reshape", "SpaceToDepth")]
        assert not forbidden, f"Unexpected layout-reordering ops in folded ONNX: {forbidden}"

    def _verify_session(path: Path) -> dict:
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        checks = {}
        for label, w in [("16:9", 1280), ("19.5:9", 1560), ("20:9", 1600), ("21:9", 1680)]:
            inp = torch.rand(1, 3, 720, w, dtype=torch.float32)
            with torch.no_grad():
                pt_out = model_cpu(inp).numpy()
            ort_out = sess.run(["hr_rgb"], {"lr_rgb": inp.numpy()})[0]
            max_diff = float(np.max(np.abs(pt_out - ort_out)))
            expected_shape = (1, 3, 1080, int(w * 1.5))
            assert tuple(ort_out.shape) == expected_shape, f"Shape mismatch: {ort_out.shape} vs {expected_shape}"
            assert max_diff < 1e-4, f"ONNX numeric drift too large on {label}: {max_diff}"
            checks[label] = {"in_shape": [1, 3, 720, w], "out_shape": list(ort_out.shape), "max_abs_diff": round(max_diff, 7)}
        return checks

    aspect_checks = _verify_session(onnx_path)

    dcr_info = None
    if export_dcr:
        dcr_path = onnx_path.with_name(onnx_path.stem + "_dcr.onnx")
        _convert_onnx_d2s_to_dcr(onnx_path, dcr_path)
        dcr_checks = _verify_session(dcr_path)
        dcr_info = {
            "onnx_path": str(dcr_path),
            "onnx_size_kb": round(dcr_path.stat().st_size / 1024.0, 1),
            "aspect_checks": dcr_checks,
        }

    # Benchmark RTX 4070 FP16 inference latency (channels_last) at 720x1280 -> 1080x1920
    model_gpu = model_cpu.to(device, memory_format=torch.channels_last).eval().half()
    x_gpu = torch.rand(1, 3, 720, 1280, device=device, dtype=torch.float16).to(memory_format=torch.channels_last)
    for _ in range(20):
        with torch.no_grad():
            _ = model_gpu(x_gpu)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    iters = 100
    for _ in range(iters):
        with torch.no_grad():
            _ = model_gpu(x_gpu)
    torch.cuda.synchronize()
    ms_4070_fp16 = (time.perf_counter() - t0) / iters * 1000.0

    return {
        "onnx_path": str(onnx_path),
        "onnx_size_kb": round(onnx_path.stat().st_size / 1024.0, 1),
        "node_count": len(op_types),
        "op_types": sorted(set(op_types)),
        "aspect_checks": aspect_checks,
        "dcr_variant": dcr_info,
        "rtx4070_fp16_720p_ms": round(ms_4070_fp16, 3),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, default=r"e:\ai-services\fast_sr\data")
    parser.add_argument("--pretrained", type=str, default=r"e:\ai-services\fast_sr\weights\quicksrnet_medium_1.5x_checkpoint_float32.pth.tar")
    parser.add_argument("--stage1_ckpt", type=str, default=r"e:\ai-services\fast_sr\outputs_folded\stage1\theta_pixel_best.pth")
    parser.add_argument("--stage2_ckpt", type=str, default=r"e:\ai-services\fast_sr\outputs_folded\stage2\theta_gan_ema.pth")
    parser.add_argument("--ref_medium_ckpt", type=str, default=r"e:\ai-services\fast_sr\outputs\interpolated\quicksrnet_zzz_alpha_0.3.pth")
    parser.add_argument("--out_dir", type=str, default=r"e:\ai-services\fast_sr\outputs_folded")
    parser.add_argument("--rec_alpha", type=float, default=0.3)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    interp_dir = out_dir / "interpolated"
    eval_dir = out_dir / "eval"
    onnx_dir = out_dir / "onnx"
    interp_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)
    onnx_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Load theta_pixel & theta_gan, interpolate, and collapse RepConv3x3 for deploy
    ckpt_p = torch.load(args.stage1_ckpt, map_location="cpu", weights_only=False)
    ckpt_g = torch.load(args.stage2_ckpt, map_location="cpu", weights_only=False)
    sd_pixel = ckpt_p["state_dict"]
    sd_gan = ckpt_g["state_dict"]
    arch = ckpt_p.get("arch", "medium")
    channels = ckpt_p.get("channels", 32)
    num_layers = ckpt_p.get("num_layers", 5)

    alphas = [0.0, 0.2, 0.3, 0.4, 0.5, 1.0]
    models_eval = {}

    m_pre = QuickSRNetMedium15x().to(device).eval()
    load_aimet_pretrained(m_pre, args.pretrained)
    models_eval["bicubic"] = "bicubic"
    models_eval["aimet_pretrained"] = m_pre

    if args.ref_medium_ckpt and Path(args.ref_medium_ckpt).exists():
        m_ref, _ = load_sr_checkpoint(args.ref_medium_ckpt)
        models_eval["ref_medium_a0.3"] = m_ref.to(device).eval()

    for a in alphas:
        sd_a = interpolate_state_dicts(sd_pixel, sd_gan, a)
        m_train = build_sr_model(arch, channels=channels, num_layers=num_layers, deploy=False)
        m_train.load_state_dict(sd_a, strict=True)
        if hasattr(m_train, "collapse_for_deploy"):
            m_deploy = m_train.collapse_for_deploy()
            is_deploy = True
        else:
            m_deploy = m_train
            is_deploy = False
        ckpt_a = interp_dir / f"quicksrnet_{arch}_c{channels}_alpha_{a:.1f}.pth"
        torch.save(
            {"arch": arch, "channels": channels, "num_layers": num_layers, "deploy": is_deploy, "alpha": a, "state_dict": m_deploy.state_dict()},
            ckpt_a,
        )
        models_eval[f"alpha_{a:.1f}"] = m_deploy.to(device).eval()
    print(f"[Stage 3] Exported deployed interpolated checkpoints (arch={arch}, C={channels}) for alphas={alphas}")

    # 2. Evaluate on held-out test clips (both mid CRF 25 and weak CRF 30)
    with open(Path(args.data_root) / "dataset_summary.json", "r", encoding="utf-8") as f:
        ds_summary = json.load(f)

    results = {}
    roi_map = {
        "test_night_street": [(1480, 20, 320, 240, "Minimap/HUD"), (760, 260, 320, 240, "Character/Hair"), (160, 420, 320, 240, "Shadow/Street")],
        "test_ui_char":      [(710, 460, 320, 240, "UI_Stats_Text"), (460, 220, 320, 240, "Face/Eyes"), (1500, 120, 320, 240, "Icons/Edges")],
        "test_combat":       [(80, 15, 340, 200, "HP_Bar/Score"), (760, 320, 340, 200, "Combat_VFX"), (1460, 820, 340, 200, "Skill_HUD")],
    }

    for clip in ds_summary["test_clips"]:
        cid = clip["id"]
        print(f"\n[Eval] Loading HR frames for {cid}...")
        hr_frames = load_video_frames(Path(clip["hr"]), 1920, 1080, max_frames=480)
        results[cid] = {}

        for tier, key in [("mid_crf25", "lr_mid"), ("weak_crf30", "lr_weak")]:
            lr_frames = load_video_frames(Path(clip[key]), 1280, 720, max_frames=480)
            results[cid][tier] = {}
            print(f"  Evaluating {cid} / {tier} ({len(lr_frames)} frames)...")
            for mname, mobj in models_eval.items():
                metrics = eval_model_on_clip(mobj, lr_frames, hr_frames, device)
                results[cid][tier][mname] = metrics
                print(
                    f"    {mname:18s}: PSNR={metrics['psnr']:6.3f} dB | SSIM={metrics['ssim']:.4f} | "
                    f"Edge={metrics['edge_ratio']:.3f} | tErr={metrics['temporal_err']:.4f}"
                )

            # Save high-res zoom crop comparison on middle frame (index 240)
            mid_idx = min(240, len(lr_frames) - 1)
            crop_models = {
                "Bicubic 1.5x": "bicubic",
                "AIMET Pre": models_eval["aimet_pretrained"],
                "a=0.0 (Pixel)": models_eval["alpha_0.0"],
                "a=0.3 (Mix)": models_eval["alpha_0.3"],
                "a=0.4 (Mix)": models_eval["alpha_0.4"],
                "1080p GT": "gt",
            }
            make_crop_grid(
                eval_dir / f"crops_{cid}_{tier}.png",
                crop_models,
                lr_frames[mid_idx],
                hr_frames[mid_idx],
                roi_map[cid],
                device,
            )

            # Save 60 FPS split comparison video for recommended alpha
            rec_key = f"alpha_{args.rec_alpha:.1f}"
            write_split_comparison_video(
                eval_dir / f"compare_{cid}_{tier}_a{args.rec_alpha:.1f}.mp4",
                models_eval[rec_key],
                f"QuickSRNet ZZZ (a={args.rec_alpha:.1f})",
                lr_frames,
                device,
            )

    # 3. Export & verify dynamic-width ONNX (both CRD and DCR) for recommended alpha and pure pixel alpha=0.0
    rec_key = f"alpha_{args.rec_alpha:.1f}"
    tag = f"{arch}_c{channels}"
    onnx_report = {
        "recommended": export_and_verify_onnx(models_eval[rec_key], onnx_dir / f"quicksrnet_{tag}_1.5x_a{args.rec_alpha:.1f}_fp32.onnx", device, export_dcr=True),
        "pixel_anchor": export_and_verify_onnx(models_eval["alpha_0.0"], onnx_dir / f"quicksrnet_{tag}_1.5x_pixel_fp32.onnx", device, export_dcr=True),
    }
    print("\n[ONNX Verification]")
    print(json.dumps(onnx_report, indent=2))

    final_report = {"metrics": results, "onnx": onnx_report, "recommended_alpha": args.rec_alpha}
    with open(eval_dir / "evaluation_report.json", "w", encoding="utf-8") as f:
        json.dump(final_report, f, indent=2, ensure_ascii=False)
    print(f"\n=== EVALUATION & ONNX EXPORT COMPLETE -> {eval_dir / 'evaluation_report.json'} ===")


if __name__ == "__main__":
    main()
