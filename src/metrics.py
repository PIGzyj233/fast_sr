"""
GPU-accelerated PSNR, SSIM, sharpness, and temporal stability metrics on [0, 1] RGB tensors.
"""

import math
import torch
import torch.nn.functional as F


def calc_psnr(pred: torch.Tensor, target: torch.Tensor) -> float:
    mse = F.mse_loss(pred.float(), target.float()).item()
    if mse <= 1e-12:
        return 100.0
    return 10.0 * math.log10(1.0 / mse)


def _gaussian_window(window_size: int = 11, sigma: float = 1.5, device="cpu", dtype=torch.float32):
    coords = torch.arange(window_size, device=device, dtype=dtype) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2.0 * sigma * sigma))
    g = g / g.sum()
    win = torch.outer(g, g).view(1, 1, window_size, window_size)
    return win


def calc_ssim(pred: torch.Tensor, target: torch.Tensor, window_size: int = 11) -> float:
    pred = pred.float()
    target = target.float()
    c = pred.shape[1]
    win = _gaussian_window(window_size, 1.5, device=pred.device, dtype=pred.dtype).repeat(c, 1, 1, 1)
    pad = window_size // 2

    mu1 = F.conv2d(pred, win, padding=pad, groups=c)
    mu2 = F.conv2d(target, win, padding=pad, groups=c)
    mu1_sq, mu2_sq, mu1_mu2 = mu1 * mu1, mu2 * mu2, mu1 * mu2

    sigma1_sq = F.conv2d(pred * pred, win, padding=pad, groups=c) - mu1_sq
    sigma2_sq = F.conv2d(target * target, win, padding=pad, groups=c) - mu2_sq
    sigma12 = F.conv2d(pred * target, win, padding=pad, groups=c) - mu1_mu2

    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / (
        (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2) + 1e-12
    )
    return ssim_map.mean().item()


def calc_edge_energy(img: torch.Tensor) -> float:
    """Mean Sobel gradient magnitude on luminance (measures sharpness without color bias)."""
    img = img.float()
    y = 0.2126 * img[:, 0:1] + 0.7152 * img[:, 1:2] + 0.0722 * img[:, 2:3]
    kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], device=img.device, dtype=torch.float32).view(1, 1, 3, 3)
    ky = kx.transpose(2, 3)
    gx = F.conv2d(y, kx, padding=1)
    gy = F.conv2d(y, ky, padding=1)
    return torch.sqrt(gx * gx + gy * gy + 1e-12).mean().item()
