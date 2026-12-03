"""
Stage 1 Training: Pixel Anchor (theta_pixel) for QuickSRNet-Medium 1.5x.

Spec (aligned with 720p_1080p.html):
  - Init: Qualcomm AIMET quicksrnet_medium_1.5x_checkpoint_float32.pth.tar
  - Loss: 1.0 * CharbonnierLoss(eps=1e-3)
  - Batch: 64, lr: 2e-4 (cosine decay to 1e-5), total_steps: 80,000
  - AMP FP16, input strictly in [0, 1], RTX 4070 friendly (~1.8 GB VRAM)
"""

import argparse
import json
import math
import os
import signal
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset import ZZZHybridSRDataset, ZZZValDataset
from metrics import calc_psnr, calc_ssim
from models import CharbonnierLoss, QuickSRNetMedium15x, build_sr_model, load_aimet_pretrained, load_sr_checkpoint

REPO_ROOT = Path(__file__).resolve().parent.parent


def _atomic_torch_save(payload: dict, target: Path) -> None:
    tmp = target.with_suffix(target.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, target)


def _atomic_json_dump(data: dict, target: Path) -> None:
    tmp = target.with_suffix(target.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, target)


def _resolve_resume_path(resume_arg: str, out_dir: Path) -> Path | None:
    if not resume_arg:
        return None
    if resume_arg.lower() == "auto":
        candidate = out_dir / "resume_latest.pth"
        return candidate if candidate.exists() else None
    p = Path(resume_arg)
    if not p.exists():
        raise FileNotFoundError(f"Resume checkpoint not found: {p}")
    return p


@torch.no_grad()
def evaluate_val(model: torch.nn.Module, val_loader: DataLoader, device: torch.device):
    model.eval()
    psnrs, ssims = [], []
    for lr, hr, _ in val_loader:
        lr = lr.to(device, non_blocking=True)
        hr = hr.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            sr = model(lr)
        sr = sr.float().clamp_(0.0, 1.0)
        psnrs.append(calc_psnr(sr, hr))
        ssims.append(calc_ssim(sr, hr))
    model.train()
    return sum(psnrs) / len(psnrs), sum(ssims) / len(ssims)


@torch.no_grad()
def evaluate_bicubic(val_loader: DataLoader, device: torch.device):
    psnrs, ssims = [], []
    for lr, hr, _ in val_loader:
        lr = lr.to(device, non_blocking=True)
        hr = hr.to(device, non_blocking=True)
        sr = F.interpolate(lr, size=hr.shape[-2:], mode="bicubic", align_corners=False).clamp_(0.0, 1.0)
        psnrs.append(calc_psnr(sr, hr))
        ssims.append(calc_ssim(sr, hr))
    return sum(psnrs) / len(psnrs), sum(ssims) / len(ssims)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", type=str, default="folded", choices=["folded", "medium"])
    parser.add_argument("--channels", type=int, default=48, help="Backbone channels for folded arch (32=ultra-fast, 48=sweet-spot)")
    parser.add_argument("--num_layers", type=int, default=5, help="Number of intermediate RepConv3x3 layers")
    parser.add_argument("--data_root", type=str, default=str(REPO_ROOT / "data"))
    parser.add_argument("--pretrained", type=str, default=str(REPO_ROOT / "weights" / "quicksrnet_medium_1.5x_checkpoint_float32.pth.tar"))
    parser.add_argument("--teacher_ckpt", type=str, default=str(REPO_ROOT / "outputs" / "stage1" / "theta_pixel_best.pth"), help="Optional full-res teacher ckpt for Stage 1 distillation (pass empty string to disable)")
    parser.add_argument("--kd_weight", type=float, default=0.20, help="Distillation weight on teacher output when --teacher_ckpt is set")
    parser.add_argument("--out_dir", type=str, default=str(REPO_ROOT / "outputs_folded" / "stage1"))
    parser.add_argument("--resume", type=str, default="", help="Path to resume_latest.pth, or 'auto' to resume from <out_dir>/resume_latest.pth if present")
    parser.add_argument("--steps", type=int, default=80_000)
    parser.add_argument("--warmup_steps", type=int, default=1_000)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--min_lr", type=float, default=1e-5)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--val_every", type=int, default=5_000)
    parser.add_argument("--log_every", type=int, default=1_000)
    parser.add_argument("--real_prob", type=float, default=0.70)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True

    resolved_channels = 32 if args.arch == "medium" else args.channels
    resolved_layers = 5 if args.arch == "medium" else args.num_layers
    ckpt_meta = {
        "arch": args.arch,
        "channels": resolved_channels,
        "num_layers": resolved_layers,
        "deploy": False,
    }

    model = build_sr_model(args.arch, channels=resolved_channels, num_layers=resolved_layers, deploy=False).to(
        device, memory_format=torch.channels_last
    )
    resume_path = _resolve_resume_path(args.resume, out_dir)
    if resume_path is None:
        if args.arch == "medium" and args.pretrained:
            load_aimet_pretrained(model, args.pretrained)
            print(f"[Stage 1] Loaded AIMET pretrained weights from {args.pretrained}")
        else:
            print(f"[Stage 1] Initialized {args.arch} (C={resolved_channels}, L={resolved_layers}) with exact 1.5x bilinear identity init")

    train_params = sum(p.numel() for p in model.parameters())
    if hasattr(model, "collapse_for_deploy"):
        dep_params = sum(p.numel() for p in model.collapse_for_deploy().parameters())
        print(f"[Stage 1] Params: {train_params:,} (train RepConv) -> {dep_params:,} (collapsed deploy)")
    else:
        print(f"[Stage 1] Params: {train_params:,}")

    teacher = None
    if args.teacher_ckpt and Path(args.teacher_ckpt).exists() and args.kd_weight > 0:
        teacher, t_meta = load_sr_checkpoint(args.teacher_ckpt)
        teacher = teacher.to(device, memory_format=torch.channels_last).eval()
        for p in teacher.parameters():
            p.requires_grad = False
        print(f"[Stage 1] Distillation teacher enabled (w={args.kd_weight}): {args.teacher_ckpt} (arch={t_meta.get('arch', 'medium')})")

    criterion = CharbonnierLoss(eps=1e-3).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.99), weight_decay=0.0)

    def lr_lambda(cur_step: int) -> float:
        if args.warmup_steps > 0 and cur_step < args.warmup_steps:
            return float(cur_step + 1) / float(args.warmup_steps)
        progress = min(1.0, max(0.0, (cur_step - args.warmup_steps) / max(1, args.steps - args.warmup_steps)))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        min_ratio = args.min_lr / max(args.lr, 1e-12)
        return min_ratio + (1.0 - min_ratio) * cosine

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    scaler = torch.amp.GradScaler("cuda")

    val_ds = ZZZValDataset(args.data_root)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=min(2, max(0, args.workers)), pin_memory=True)

    step = 0
    elapsed_sec_prev = 0.0
    if resume_path is not None:
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        for k in ("arch", "channels", "num_layers"):
            if k in ckpt and ckpt[k] != ckpt_meta[k]:
                raise ValueError(f"Resume mismatch on {k}: ckpt has {ckpt[k]!r}, current args have {ckpt_meta[k]!r}")
        model.load_state_dict(ckpt["state_dict"], strict=True)
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        if "scaler" in ckpt:
            scaler.load_state_dict(ckpt["scaler"])
        step = int(ckpt["step"])
        best_psnr = float(ckpt.get("best_psnr", 0.0))
        pre_psnr = float(ckpt.get("pre_psnr", best_psnr))
        elapsed_sec_prev = float(ckpt.get("elapsed_sec_prev", 0.0))
        history = ckpt.get("history") or {"args": vars(args), "val_history": []}
        history["args"] = vars(args)
        print(
            f"[Stage 1 RESUME] Loaded {resume_path} at step={step}/{args.steps} "
            f"(best_psnr={best_psnr:.3f} dB, prev_elapsed={elapsed_sec_prev / 60.0:.1f}m)",
            flush=True,
        )
        if step >= args.steps:
            print(f"[Stage 1] Already reached target steps ({step} >= {args.steps}). Nothing to do.")
            return
    else:
        bic_psnr, bic_ssim = evaluate_bicubic(val_loader, device)
        pre_psnr, pre_ssim = evaluate_val(model, val_loader, device)
        print(f"[Baseline Val] Bicubic 1.5x : PSNR={bic_psnr:.3f} dB, SSIM={bic_ssim:.4f}")
        print(f"[Step 0  Val]  Init Model   : PSNR={pre_psnr:.3f} dB, SSIM={pre_ssim:.4f}")
        best_psnr = pre_psnr
        history = {
            "args": vars(args),
            "baseline_bicubic": {"psnr": bic_psnr, "ssim": bic_ssim},
            "baseline_init": {"psnr": pre_psnr, "ssim": pre_ssim},
            "val_history": [{"step": 0, "psnr": pre_psnr, "ssim": pre_ssim}],
        }

    remaining_steps = max(1, args.steps - step)
    train_ds = ZZZHybridSRDataset(
        args.data_root,
        real_prob=args.real_prob,
        hr_crop=288,
        virtual_length=remaining_steps * args.batch_size + args.batch_size * 10,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=args.workers > 0,
        prefetch_factor=3 if args.workers > 0 else None,
        drop_last=True,
    )

    stop_requested = False

    def _handle_sigterm(signum, frame):
        nonlocal stop_requested
        stop_requested = True
        print(f"\n[Stage 1] Received signal {signum}, saving resume checkpoint after current step...", flush=True)

    signal.signal(signal.SIGTERM, _handle_sigterm)

    t_start = time.time()
    t_log = t_start
    running_loss = 0.0
    steps_since_log = 0
    model.train()

    def _save_resume(cur_step: int) -> None:
        _atomic_torch_save(
            {
                **ckpt_meta,
                "step": cur_step,
                "best_psnr": best_psnr,
                "pre_psnr": pre_psnr,
                "elapsed_sec_prev": elapsed_sec_prev + (time.time() - t_start),
                "state_dict": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "history": history,
            },
            out_dir / "resume_latest.pth",
        )

    try:
        for lr_img, hr_img in train_loader:
            step += 1
            steps_since_log += 1
            lr_img = lr_img.to(device, non_blocking=True, memory_format=torch.channels_last)
            hr_img = hr_img.to(device, non_blocking=True, memory_format=torch.channels_last)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                sr = model(lr_img)
                loss_gt = criterion(sr, hr_img)
                if teacher is not None:
                    with torch.no_grad():
                        sr_t = teacher(lr_img)
                    loss = (1.0 - args.kd_weight) * loss_gt + args.kd_weight * criterion(sr, sr_t)
                else:
                    loss = loss_gt

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scale_before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= scale_before:
                scheduler.step()

            running_loss += loss.item()

            if step % args.log_every == 0 or step == 100 or steps_since_log == 100 and step < args.log_every:
                now = time.time()
                avg_loss = running_loss / max(steps_since_log, 1)
                dt = now - t_log
                steps_per_s = steps_since_log / max(dt, 1e-6)
                eta_min = (args.steps - step) / max(steps_per_s, 1e-6) / 60.0
                vram_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3) if torch.cuda.is_available() else 0.0
                cur_lr = scheduler.get_last_lr()[0]
                print(
                    f"[S1 step {step:6d}/{args.steps}] loss={avg_loss:.5f} lr={cur_lr:.2e} "
                    f"speed={steps_per_s:.1f} it/s ETA={eta_min:.1f}m VRAM={vram_gb:.2f}GB",
                    flush=True,
                )
                running_loss = 0.0
                steps_since_log = 0
                t_log = now

            if step % args.val_every == 0 or step == args.steps:
                val_psnr, val_ssim = evaluate_val(model, val_loader, device)
                history["val_history"].append({"step": step, "psnr": val_psnr, "ssim": val_ssim})
                is_best = val_psnr > best_psnr
                payload = {**ckpt_meta, "step": step, "psnr": val_psnr, "ssim": val_ssim, "state_dict": model.state_dict()}
                if is_best:
                    best_psnr = val_psnr
                    _atomic_torch_save(payload, out_dir / "theta_pixel_best.pth")
                _atomic_torch_save(payload, out_dir / "theta_pixel_latest.pth")
                _save_resume(step)
                print(
                    f"  >>> [S1 Val step {step}] PSNR={val_psnr:.3f} dB (delta vs init: {val_psnr - pre_psnr:+.3f}), "
                    f"SSIM={val_ssim:.4f} {'[NEW BEST]' if is_best else ''}",
                    flush=True,
                )
                _atomic_json_dump(history, out_dir / "stage1_log.json")

            if stop_requested:
                _save_resume(step)
                _atomic_json_dump(history, out_dir / "stage1_log.json")
                print(f"[Stage 1] Saved resume checkpoint at step {step} due to SIGTERM. Exiting cleanly.", flush=True)
                return

            if step >= args.steps:
                break
    except KeyboardInterrupt:
        _save_resume(step)
        _atomic_json_dump(history, out_dir / "stage1_log.json")
        print(f"\n[Stage 1] Interrupted at step {step}. Saved resume checkpoint to {out_dir / 'resume_latest.pth'}.", flush=True)
        return

    _atomic_torch_save(
        {**ckpt_meta, "step": step, "psnr": history["val_history"][-1]["psnr"], "ssim": history["val_history"][-1]["ssim"], "state_dict": model.state_dict()},
        out_dir / "theta_pixel_final.pth",
    )
    elapsed_min = (elapsed_sec_prev + (time.time() - t_start)) / 60.0
    history["elapsed_min"] = round(elapsed_min, 2)
    _save_resume(step)
    _atomic_json_dump(history, out_dir / "stage1_log.json")
    print(f"\n[Stage 1 COMPLETE] {step} steps in {elapsed_min:.2f} min | Best Val PSNR={best_psnr:.3f} dB")


if __name__ == "__main__":
    main()
