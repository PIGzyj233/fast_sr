"""
Stage 2 Training: Lightweight Perceptual + U-Net SN-GAN Finetuning (theta_GAN).

Spec (aligned with 720p_1080p.html):
  - Init G: Stage 1 theta_pixel_best.pth
  - Training-only helpers (stripped on export): VGG19PerceptualLoss + UNetDiscriminatorSN
  - Loss: 1.0 * L1(sr, gt_usm) + 0.1 * VGG19(sr, gt_usm) + 0.01 * GAN_G(D(sr))
  - Batch: 24, lr: 2e-5 (cosine decay to 2e-6), total_steps: 30,000
  - AMP FP16, EMA (decay=0.999) for smooth, zero-flicker generator weights
"""

import argparse
import copy
import json
import os
import signal
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset import ZZZHybridSRDataset, ZZZValDataset
from metrics import calc_edge_energy, calc_psnr, calc_ssim
from models import (
    QuickSRNetMedium15x,
    UNetDiscriminatorSN,
    USMSharpener,
    VGG19PerceptualLoss,
    load_sr_checkpoint,
)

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
def update_ema(ema_model: nn.Module, model: nn.Module, decay: float = 0.999):
    for ep, p in zip(ema_model.parameters(), model.parameters()):
        ep.data.mul_(decay).add_(p.data, alpha=1.0 - decay)


@torch.no_grad()
def evaluate_val(model: nn.Module, val_loader: DataLoader, device: torch.device):
    model.eval()
    psnrs, ssims, edge_ratios = [], [], []
    for lr, hr, _ in val_loader:
        lr = lr.to(device, non_blocking=True)
        hr = hr.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            sr = model(lr)
        sr = sr.float().clamp_(0.0, 1.0)
        psnrs.append(calc_psnr(sr, hr))
        ssims.append(calc_ssim(sr, hr))
        edge_ratios.append(calc_edge_energy(sr) / max(calc_edge_energy(hr), 1e-8))
    model.train()
    return (
        sum(psnrs) / len(psnrs),
        sum(ssims) / len(ssims),
        sum(edge_ratios) / len(edge_ratios),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, default=str(REPO_ROOT / "data"))
    parser.add_argument("--init_ckpt", type=str, default=str(REPO_ROOT / "outputs_folded" / "stage1" / "theta_pixel_best.pth"))
    parser.add_argument("--out_dir", type=str, default=str(REPO_ROOT / "outputs_folded" / "stage2"))
    parser.add_argument("--resume", type=str, default="", help="Path to resume_latest.pth, or 'auto' to resume from <out_dir>/resume_latest.pth if present")
    parser.add_argument("--steps", type=int, default=30_000)
    parser.add_argument("--batch_size", type=int, default=24)
    parser.add_argument("--grad_accum", type=int, default=1)
    parser.add_argument("--hr_crop", type=int, default=192)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--min_lr", type=float, default=2e-6)
    parser.add_argument("--w_l1", type=float, default=1.0)
    parser.add_argument("--w_percep", type=float, default=0.1)
    parser.add_argument("--w_gan", type=float, default=0.01)
    parser.add_argument("--usm_weight", type=float, default=0.35)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--val_every", type=int, default=3_000)
    parser.add_argument("--log_every", type=int, default=1_000)
    parser.add_argument("--real_prob", type=float, default=0.70)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True

    net_g, init_meta = load_sr_checkpoint(args.init_ckpt)
    net_g = net_g.to(device, memory_format=torch.channels_last)
    ckpt_meta = {
        "arch": init_meta.get("arch", "medium"),
        "channels": init_meta.get("channels", 32),
        "num_layers": init_meta.get("num_layers", 5),
        "deploy": init_meta.get("deploy", False),
    }
    net_g_ema = copy.deepcopy(net_g).eval()
    for p in net_g_ema.parameters():
        p.requires_grad = False

    net_d = UNetDiscriminatorSN(in_channels=3, num_feat=64).to(device, memory_format=torch.channels_last)
    percep_loss_fn = VGG19PerceptualLoss().to(device, memory_format=torch.channels_last)
    usm = USMSharpener(kernel_size=15, sigma=1.5, weight=args.usm_weight, threshold=10.0 / 255.0).to(device)
    bce = nn.BCEWithLogitsLoss()

    print(f"[Stage 2] Initialized G (arch={ckpt_meta['arch']}, C={ckpt_meta['channels']}, L={ckpt_meta['num_layers']}) from {args.init_ckpt}")

    opt_g = torch.optim.AdamW(net_g.parameters(), lr=args.lr, betas=(0.9, 0.99), weight_decay=0.0)
    opt_d = torch.optim.AdamW(net_d.parameters(), lr=args.lr, betas=(0.9, 0.99), weight_decay=0.0)
    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=args.steps, eta_min=args.min_lr)
    sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=args.steps, eta_min=args.min_lr)
    scaler_g = torch.amp.GradScaler("cuda")
    scaler_d = torch.amp.GradScaler("cuda")

    val_ds = ZZZValDataset(args.data_root)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=min(2, max(0, args.workers)), pin_memory=True)

    resume_path = _resolve_resume_path(args.resume, out_dir)
    step = 0
    elapsed_sec_prev = 0.0
    if resume_path is not None:
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        for k in ("arch", "channels", "num_layers"):
            if k in ckpt and ckpt[k] != ckpt_meta[k]:
                raise ValueError(f"Resume mismatch on {k}: ckpt has {ckpt[k]!r}, init_ckpt has {ckpt_meta[k]!r}")
        net_g.load_state_dict(ckpt["net_g"], strict=True)
        net_g_ema.load_state_dict(ckpt["net_g_ema"], strict=True)
        net_d.load_state_dict(ckpt["net_d"], strict=True)
        opt_g.load_state_dict(ckpt["opt_g"])
        opt_d.load_state_dict(ckpt["opt_d"])
        sched_g.load_state_dict(ckpt["sched_g"])
        sched_d.load_state_dict(ckpt["sched_d"])
        if "scaler_g" in ckpt:
            scaler_g.load_state_dict(ckpt["scaler_g"])
        if "scaler_d" in ckpt:
            scaler_d.load_state_dict(ckpt["scaler_d"])
        step = int(ckpt["step"])
        elapsed_sec_prev = float(ckpt.get("elapsed_sec_prev", 0.0))
        history = ckpt.get("history") or {"args": vars(args), "val_history": []}
        history["args"] = vars(args)
        print(
            f"[Stage 2 RESUME] Loaded {resume_path} at step={step}/{args.steps} "
            f"(prev_elapsed={elapsed_sec_prev / 60.0:.1f}m)",
            flush=True,
        )
        if step >= args.steps:
            print(f"[Stage 2] Already reached target steps ({step} >= {args.steps}). Nothing to do.")
            return
    else:
        init_psnr, init_ssim, init_edge = evaluate_val(net_g, val_loader, device)
        print(f"[Stage 2 Init Val] PSNR={init_psnr:.3f} dB, SSIM={init_ssim:.4f}, EdgeRatio={init_edge:.3f}")
        history = {
            "args": vars(args),
            "val_history": [{"step": 0, "psnr": init_psnr, "ssim": init_ssim, "edge_ratio": init_edge}],
        }

    remaining_steps = max(1, args.steps - step)
    train_ds = ZZZHybridSRDataset(
        args.data_root,
        real_prob=args.real_prob,
        hr_crop=args.hr_crop,
        virtual_length=remaining_steps * args.batch_size * args.grad_accum + args.batch_size * 20,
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
        print(f"\n[Stage 2] Received signal {signum}, saving resume checkpoint after current optimizer step...", flush=True)

    signal.signal(signal.SIGTERM, _handle_sigterm)

    t_start = time.time()
    t_log = t_start
    acc = {"l1": 0.0, "vgg": 0.0, "gan_g": 0.0, "d_real": 0.0, "d_fake": 0.0}
    micro = 0
    steps_since_log = 0
    net_g.train()
    net_d.train()
    opt_g.zero_grad(set_to_none=True)
    opt_d.zero_grad(set_to_none=True)
    inv_accum = 1.0 / max(args.grad_accum, 1)

    def _save_resume(cur_step: int) -> None:
        _atomic_torch_save(
            {
                **ckpt_meta,
                "step": cur_step,
                "elapsed_sec_prev": elapsed_sec_prev + (time.time() - t_start),
                "net_g": net_g.state_dict(),
                "net_g_ema": net_g_ema.state_dict(),
                "net_d": net_d.state_dict(),
                "opt_g": opt_g.state_dict(),
                "opt_d": opt_d.state_dict(),
                "sched_g": sched_g.state_dict(),
                "sched_d": sched_d.state_dict(),
                "scaler_g": scaler_g.state_dict(),
                "scaler_d": scaler_d.state_dict(),
                "history": history,
            },
            out_dir / "resume_latest.pth",
        )

    try:
        for lr_img, hr_img in train_loader:
            micro += 1
            lr_img = lr_img.to(device, non_blocking=True, memory_format=torch.channels_last)
            hr_img = hr_img.to(device, non_blocking=True, memory_format=torch.channels_last)
            hr_usm = usm(hr_img).to(memory_format=torch.channels_last)

            # ---- 1. Accumulate Generator gradients (freeze D grads) ----
            for p in net_d.parameters():
                p.requires_grad = False

            with torch.amp.autocast("cuda", dtype=torch.float16):
                sr = net_g(lr_img)
                loss_l1 = F.l1_loss(sr, hr_usm)
                loss_vgg = percep_loss_fn(sr, hr_usm)
                fake_logits_g = net_d(sr)
                loss_gan_g = bce(fake_logits_g, torch.ones_like(fake_logits_g))
                loss_g = (args.w_l1 * loss_l1 + args.w_percep * loss_vgg + args.w_gan * loss_gan_g) * inv_accum

            scaler_g.scale(loss_g).backward()

            # ---- 2. Accumulate Discriminator gradients ----
            for p in net_d.parameters():
                p.requires_grad = True

            with torch.amp.autocast("cuda", dtype=torch.float16):
                real_logits = net_d(hr_usm)
                loss_d_real = bce(real_logits, torch.ones_like(real_logits))
                fake_logits = net_d(sr.detach())
                loss_d_fake = bce(fake_logits, torch.zeros_like(fake_logits))
                loss_d = 0.5 * (loss_d_real + loss_d_fake) * inv_accum

            scaler_d.scale(loss_d).backward()

            acc["l1"] += loss_l1.item() * inv_accum
            acc["vgg"] += loss_vgg.item() * inv_accum
            acc["gan_g"] += loss_gan_g.item() * inv_accum
            acc["d_real"] += loss_d_real.item() * inv_accum
            acc["d_fake"] += loss_d_fake.item() * inv_accum

            if micro % args.grad_accum != 0:
                continue

            step += 1
            steps_since_log += 1
            scaler_g.unscale_(opt_g)
            torch.nn.utils.clip_grad_norm_(net_g.parameters(), max_norm=1.0)
            scale_g_before = scaler_g.get_scale()
            scaler_g.step(opt_g)
            scaler_g.update()
            opt_g.zero_grad(set_to_none=True)
            if scaler_g.get_scale() >= scale_g_before:
                sched_g.step()
            update_ema(net_g_ema, net_g, decay=0.999)

            scaler_d.unscale_(opt_d)
            torch.nn.utils.clip_grad_norm_(net_d.parameters(), max_norm=1.0)
            scale_d_before = scaler_d.get_scale()
            scaler_d.step(opt_d)
            scaler_d.update()
            opt_d.zero_grad(set_to_none=True)
            if scaler_d.get_scale() >= scale_d_before:
                sched_d.step()

            if step % args.log_every == 0 or step == 100 or (steps_since_log == 100 and step < args.log_every):
                now = time.time()
                denom = max(steps_since_log, 1)
                dt = now - t_log
                steps_per_s = denom / max(dt, 1e-6)
                eta_min = (args.steps - step) / max(steps_per_s, 1e-6) / 60.0
                vram_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3) if torch.cuda.is_available() else 0.0
                print(
                    f"[S2 step {step:5d}/{args.steps}] L1={acc['l1']/denom:.4f} VGG={acc['vgg']/denom:.4f} "
                    f"GAN_G={acc['gan_g']/denom:.3f} D_r={acc['d_real']/denom:.3f} D_f={acc['d_fake']/denom:.3f} "
                    f"speed={steps_per_s:.1f} it/s ETA={eta_min:.1f}m VRAM={vram_gb:.2f}GB",
                    flush=True,
                )
                for k in acc:
                    acc[k] = 0.0
                steps_since_log = 0
                t_log = now

            if step % args.val_every == 0 or step == args.steps:
                val_psnr, val_ssim, val_edge = evaluate_val(net_g_ema, val_loader, device)
                history["val_history"].append({"step": step, "psnr": val_psnr, "ssim": val_ssim, "edge_ratio": val_edge})
                # Save clean generator-only weights (discriminator & VGG completely stripped)
                _atomic_torch_save({**ckpt_meta, "step": step, "psnr": val_psnr, "ssim": val_ssim, "edge_ratio": val_edge, "state_dict": net_g_ema.state_dict()}, out_dir / "theta_gan_ema.pth")
                _atomic_torch_save({**ckpt_meta, "step": step, "psnr": val_psnr, "ssim": val_ssim, "edge_ratio": val_edge, "state_dict": net_g.state_dict()}, out_dir / "theta_gan_raw.pth")
                _save_resume(step)
                print(
                    f"  >>> [S2 Val EMA step {step}] PSNR={val_psnr:.3f} dB, SSIM={val_ssim:.4f}, EdgeRatio={val_edge:.3f}",
                    flush=True,
                )
                _atomic_json_dump(history, out_dir / "stage2_log.json")

            if stop_requested:
                _save_resume(step)
                _atomic_json_dump(history, out_dir / "stage2_log.json")
                print(f"[Stage 2] Saved resume checkpoint at step {step} due to SIGTERM. Exiting cleanly.", flush=True)
                return

            if step >= args.steps:
                break
    except KeyboardInterrupt:
        _save_resume(step)
        _atomic_json_dump(history, out_dir / "stage2_log.json")
        print(f"\n[Stage 2] Interrupted at step {step}. Saved resume checkpoint to {out_dir / 'resume_latest.pth'}.", flush=True)
        return

    elapsed_min = (elapsed_sec_prev + (time.time() - t_start)) / 60.0
    history["elapsed_min"] = round(elapsed_min, 2)
    _save_resume(step)
    _atomic_json_dump(history, out_dir / "stage2_log.json")
    print(f"\n[Stage 2 COMPLETE] {step} steps in {elapsed_min:.2f} min")


if __name__ == "__main__":
    main()
