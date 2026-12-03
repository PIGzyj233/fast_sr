"""
First-order cloud-gaming online degradation pipeline (288x288 HR -> 192x192 LR).

Follows the mild first-order design from 720p_1080p.html:
  1. Mild Gaussian blur (prob=0.4, sigma in [0.2, 0.8]) for TAA / render-buffer softening
  2. Single exact 1.5x downsampling (288->192) via Bilinear / Area / Bicubic
  3. Mild Sinc ringing filter (prob=0.3) for HUD/UI border ringing
  4. In-memory BytesIO lossy compression: HEIC (x265 1-thread ultrafast), AVIF, WebP, JPEG (Q in [35, 85])
"""

import io
import math
import random

import cv2
import numpy as np
import pillow_heif
from PIL import Image
from scipy import special

pillow_heif.register_heif_opener()

_INTERP_CHOICES = [cv2.INTER_LINEAR, cv2.INTER_AREA, cv2.INTER_CUBIC]


def _sinc_kernel_2d(omega_c: float, kernel_size: int = 7) -> np.ndarray:
    pad = (kernel_size - 1) // 2
    y, x = np.mgrid[-pad : pad + 1, -pad : pad + 1].astype(np.float64)
    r = np.sqrt(x * x + y * y)
    # 2D circular low-pass filter using Bessel J1
    with np.errstate(divide="ignore", invalid="ignore"):
        kernel = omega_c * special.j1(omega_c * r) / (2.0 * math.pi * r)
    kernel[pad, pad] = (omega_c * omega_c) / (4.0 * math.pi)
    # Apply gentle Hamming window to keep ringing mild
    w = np.hamming(kernel_size)
    kernel *= np.outer(w, w)
    s = kernel.sum()
    if abs(s) > 1e-8:
        kernel /= s
    return kernel.astype(np.float32)


# Precompute a bank of mild Sinc kernels so DataLoader never recomputes Bessel functions per patch
_SINC_BANK = [
    _sinc_kernel_2d(omega_c, kernel_size=7)
    for omega_c in np.linspace(math.pi / 2.2, math.pi / 1.15, 16)
]


def _compress_in_memory(rgb_u8: np.ndarray, codec: str, quality: int) -> np.ndarray:
    im = Image.fromarray(rgb_u8, mode="RGB")
    buf = io.BytesIO()
    if codec == "heic":
        im.save(
            buf,
            format="HEIF",
            quality=quality,
            enc_params={
                "preset": "ultrafast",
                "x265:pools": "none",
                "x265:frame-threads": "1",
            },
        )
    elif codec == "avif":
        im.save(buf, format="AVIF", quality=quality, speed=10)
    elif codec == "webp":
        im.save(buf, format="WEBP", quality=quality, method=0)
    elif codec == "jpeg":
        im.save(buf, format="JPEG", quality=quality, subsampling="4:2:0")
    else:
        raise ValueError(f"Unknown codec: {codec}")
    buf.seek(0)
    out = Image.open(buf).convert("RGB")
    return np.asarray(out, dtype=np.uint8)


def degrade_patch_first_order(
    hr_rgb: np.ndarray,
    rng: random.Random,
    codec_probs: tuple[float, float, float, float] = (0.15, 0.10, 0.50, 0.25),
    quality_range: tuple[int, int] = (35, 85),
) -> np.ndarray:
    """
    Apply first-order cloud-gaming degradation to a 288x288 uint8 RGB patch -> 192x192 uint8 RGB patch.
    codec_probs order: (HEIC, AVIF, WebP, JPEG).
    """
    img = hr_rgb

    # 1. Mild Gaussian blur (prob=0.4, sigma in [0.2, 0.8])
    if rng.random() < 0.4:
        sigma = rng.uniform(0.2, 0.8)
        img = cv2.GaussianBlur(img, (5, 5), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REFLECT_101)

    # 2. Single exact 1.5x downsampling (288 -> 192)
    h, w = img.shape[:2]
    lr_h, lr_w = (h * 2) // 3, (w * 2) // 3
    interp = rng.choice(_INTERP_CHOICES)
    lr = cv2.resize(img, (lr_w, lr_h), interpolation=interp)

    # 3. Optional mild Sinc ringing (prob=0.3)
    if rng.random() < 0.3:
        k = rng.choice(_SINC_BANK)
        lr_f = cv2.filter2D(lr.astype(np.float32), ddepth=-1, kernel=k, borderType=cv2.BORDER_REFLECT_101)
        lr = np.clip(np.rint(lr_f), 0, 255).astype(np.uint8)

    # 4. Lossy stream-like compression in BytesIO
    r = rng.random()
    p_heic, p_avif, p_webp, _ = codec_probs
    if r < p_heic:
        codec = "heic"
    elif r < p_heic + p_avif:
        codec = "avif"
    elif r < p_heic + p_avif + p_webp:
        codec = "webp"
    else:
        codec = "jpeg"

    q = rng.randint(quality_range[0], quality_range[1])
    lr = _compress_in_memory(lr, codec=codec, quality=q)
    return lr
