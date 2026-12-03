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
    parser.add_argument("--data_root", type=str, default=r"e:\ai-services\fast_sr\data")
    parser.add_argument("--pretrained", type=str, default=r"e:\ai-services\fast_sr\weights\quicksrnet_medium_1.5x_checkpoint_float32.pth.tar")
    parser.add_argument("--teacher_ckpt", type=str, default=r"e:\ai-services\fast_sr\outputs\stage1\theta_pixel_best.pth", help="Optional full-res teacher ckpt for Stage 1 distillation (pass empty string to disable)")
    parser.add_argument("--kd_weight", type=float, default=0.20, help="Distillation weight on teacher output when --teacher_ckpt is set")
    parser.add_argument("--out_dir", type=str, default=r"e:\ai-services\fast_sr\outputs_folded\stage1")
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

    model = build_sr_model(args.arch, channels=args.channels, num_layers=args.num_layers, deploy=False).to(
        device, memory_format=torch.channels_last
    )
    if args.arch == "medium" and args.pretrained:
        load_aimet_pretrained(model, args.pretrained)
        print(f"[Stage 1] Loaded AIMET pretrained weights from {args.pretrained}")
    else:
        print(f"[Stage 1] Initialized {args.arch} (C={args.channels}, L={args.num_layers}) with exact 1.5x bilinear identity init")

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

    train_ds = ZZZHybridSRDataset(args.data_root, real_prob=args.real_prob, hr_crop=288, virtual_length=args.steps * args.batch_size + args.batch_size * 10)
    val_ds = ZZZValDataset(args.data_root)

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
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=2, pin_memory=True)

    # Step 0 baselines
    bic_psnr, bic_ssim = evaluate_bicubic(val_loader, device)
    pre_psnr, pre_ssim = evaluate_val(model, val_loader, device)
    print(f"[Baseline Val] Bicubic 1.5x : PSNR={bic_psnr:.3f} dB, SSIM={bic_ssim:.4f}")
    print(f"[Step 0  Val]  Init Model   : PSNR={pre_psnr:.3f} dB, SSIM={pre_ssim:.4f}")

    criterion = CharbonnierLoss(eps=1e-3).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.99), weight_decay=0.0)

    def lr_lambda(cur_step: int) -> float:
        if args.warmup_steps > 0 and cur_step < args.warmup_steps:
            return float(cur_step + 1) / float(args.warmup_steps)
        progress = min(1.0, max(0.0, (cur_step - args.warmup_steps) / max(1, args.steps - args.warmup_steps)))
        import math
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        min_ratio = args.min_lr / max(args.lr, 1e-12)
        return min_ratio + (1.0 - min_ratio) * cosine

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    scaler = torch.amp.GradScaler("cuda")

    best_psnr = pre_psnr
    history = {
        "args": vars(args),
        "baseline_bicubic": {"psnr": bic_psnr, "ssim": bic_ssim},
        "baseline_init": {"psnr": pre_psnr, "ssim": pre_ssim},
        "val_history": [{"step": 0, "psnr": pre_psnr, "ssim": pre_ssim}],
    }

    ckpt_meta = {
        "arch": args.arch,
        "channels": args.channels,
        "num_layers": args.num_layers,
        "deploy": False,
    }

    t_start = time.time()
    t_log = t_start
    running_loss = 0.0
    step = 0
    model.train()

    for lr_img, hr_img in train_loader:
        step += 1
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

        if step % args.log_every == 0 or step == 100:
            now = time.time()
            denom = 100 if step == 100 else args.log_every
            avg_loss = running_loss / denom
            dt = now - t_log
            steps_per_s = denom / max(dt, 1e-6)
            eta_min = (args.steps - step) / max(steps_per_s, 1e-6) / 60.0
            vram_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
            cur_lr = scheduler.get_last_lr()[0]
            print(
                f"[S1 step {step:6d}/{args.steps}] loss={avg_loss:.5f} lr={cur_lr:.2e} "
                f"speed={steps_per_s:.1f} it/s ETA={eta_min:.1f}m VRAM={vram_gb:.2f}GB",
                flush=True,
            )
            running_loss = 0.0
            t_log = now

        if step % args.val_every == 0 or step == args.steps:
            val_psnr, val_ssim = evaluate_val(model, val_loader, device)
            history["val_history"].append({"step": step, "psnr": val_psnr, "ssim": val_ssim})
            is_best = val_psnr > best_psnr
            payload = {**ckpt_meta, "step": step, "psnr": val_psnr, "ssim": val_ssim, "state_dict": model.state_dict()}
            if is_best:
                best_psnr = val_psnr
                torch.save(payload, out_dir / "theta_pixel_best.pth")
            torch.save(payload, out_dir / "theta_pixel_latest.pth")
            print(
                f"  >>> [S1 Val step {step}] PSNR={val_psnr:.3f} dB (delta vs init: {val_psnr - pre_psnr:+.3f}), "
                f"SSIM={val_ssim:.4f} {'[NEW BEST]' if is_best else ''}",
                flush=True,
            )
            with open(out_dir / "stage1_log.json", "w", encoding="utf-8") as f:
                json.dump(history, f, indent=2)

        if step >= args.steps:
            break

    torch.save(
        {**ckpt_meta, "step": step, "psnr": history["val_history"][-1]["psnr"], "ssim": history["val_history"][-1]["ssim"], "state_dict": model.state_dict()},
        out_dir / "theta_pixel_final.pth",
    )
    elapsed_min = (time.time() - t_start) / 60.0
    history["elapsed_min"] = round(elapsed_min, 2)
    with open(out_dir / "stage1_log.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    print(f"\n[Stage 1 COMPLETE] {step} steps in {elapsed_min:.2f} min | Best Val PSNR={best_psnr:.3f} dB")


if __name__ == "__main__":
    main()
