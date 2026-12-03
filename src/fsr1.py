"""
Exact PyTorch GPU implementation of AMD FidelityFX Super Resolution 1.0 (FSR 1.0):
  1. EASU (Edge Adaptive Spatial Upsampling) - 12-tap anisotropic Lanczos2 + min4/max4 deringing
  2. RCAS (Robust Contrast Adaptive Sharpening) - 5-tap contrast-adaptive sharpening with stops parameter

Faithfully ported from official GPUOpen-Effects/FidelityFX-FSR ffx_fsr1.h (FP32 path).
Expects perceptual/sRGB RGB tensor of shape (B, 3, H, W) in [0, 1].
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

FSR_RCAS_LIMIT = 0.25 - (1.0 / 16.0)  # 0.1875


def _fsr_luma2(rgb: torch.Tensor) -> torch.Tensor:
    # Exact AMD ffx_fsr1.h: 0.5*B + (0.5*R + G) = 2 * approx_luma
    return 0.5 * rgb[:, 2:3] + (0.5 * rgb[:, 0:1] + rgb[:, 1:2])


def _easu_set(
    dir_x: torch.Tensor,
    dir_y: torch.Tensor,
    length: torch.Tensor,
    w: torch.Tensor,
    lA: torch.Tensor,
    lB: torch.Tensor,
    lC: torch.Tensor,
    lD: torch.Tensor,
    lE: torch.Tensor,
):
    dc = lD - lC
    cb = lC - lB
    len_x = torch.maximum(dc.abs(), cb.abs())
    dir_x_i = lD - lB
    dir_x = dir_x + dir_x_i * w
    # Avoid 0/0 NaN when flat (len_x == 0 => dir_x_i == 0 => ratio 0)
    ratio_x = torch.where(len_x > 1e-12, (dir_x_i.abs() / len_x.clamp(min=1e-12)).clamp(0.0, 1.0), torch.zeros_like(len_x))
    length = length + (ratio_x * ratio_x) * w

    ec = lE - lC
    ca = lC - lA
    len_y = torch.maximum(ec.abs(), ca.abs())
    dir_y_i = lE - lA
    dir_y = dir_y + dir_y_i * w
    ratio_y = torch.where(len_y > 1e-12, (dir_y_i.abs() / len_y.clamp(min=1e-12)).clamp(0.0, 1.0), torch.zeros_like(len_y))
    length = length + (ratio_y * ratio_y) * w
    return dir_x, dir_y, length


def _easu_tap(
    aC: torch.Tensor,
    aW: torch.Tensor,
    off_x: torch.Tensor,
    off_y: torch.Tensor,
    dir_x: torch.Tensor,
    dir_y: torch.Tensor,
    len2_x: torch.Tensor,
    len2_y: torch.Tensor,
    lob: torch.Tensor,
    clp: torch.Tensor,
    c: torch.Tensor,
):
    vx = (off_x * dir_x + off_y * dir_y) * len2_x
    vy = (off_x * (-dir_y) + off_y * dir_x) * len2_y
    d2 = torch.minimum(vx * vx + vy * vy, clp)
    wB = (2.0 / 5.0) * d2 - 1.0
    wA = lob * d2 - 1.0
    wB = (25.0 / 16.0) * (wB * wB) - (25.0 / 16.0 - 1.0)
    w = wB * (wA * wA)
    return aC + c * w, aW + w


class FSR1Upscaler(nn.Module):
    """Official AMD FSR 1.0 (EASU + RCAS) on GPU."""

    def __init__(self, stops: float = 0.2, denoise: bool = False):
        super().__init__()
        self.stops = float(stops)
        self.sharpness = float(2.0 ** (-self.stops))
        self.denoise = bool(denoise)
        self._grid_cache: dict = {}

    def _get_coords(self, h_in: int, w_in: int, h_out: int, w_out: int, device: torch.device):
        key = (h_in, w_in, h_out, w_out, device)
        if key in self._grid_cache:
            return self._grid_cache[key]

        iy = torch.arange(h_out, device=device, dtype=torch.float32)
        ix = torch.arange(w_out, device=device, dtype=torch.float32)
        pp_y = iy * (h_in / h_out) + 0.5 * (h_in / h_out) - 0.5
        pp_x = ix * (w_in / w_out) + 0.5 * (w_in / w_out) - 0.5

        fp_y = torch.floor(pp_y)
        fp_x = torch.floor(pp_x)
        frac_y = (pp_y - fp_y).view(1, 1, h_out, 1)
        frac_x = (pp_x - fp_x).view(1, 1, 1, w_out)

        iy0 = fp_y.to(torch.long)
        ix0 = fp_x.to(torch.long)

        # Precompute clamped 1D indices for y offsets {-1, 0, 1, 2} and x offsets {-1, 0, 1, 2}
        ys = {d: (iy0 + d).clamp(0, h_in - 1) for d in (-1, 0, 1, 2)}
        xs = {d: (ix0 + d).clamp(0, w_in - 1) for d in (-1, 0, 1, 2)}

        val = (ys, xs, frac_x, frac_y)
        self._grid_cache[key] = val
        return val

    @torch.no_grad()
    def easu(self, x: torch.Tensor, out_h: int, out_w: int) -> torch.Tensor:
        x = x.float()
        _, _, h_in, w_in = x.shape
        ys, xs, pp_x, pp_y = self._get_coords(h_in, w_in, out_h, out_w, x.device)

        def fetch(dx: int, dy: int) -> torch.Tensor:
            return x[:, :, ys[dy]][:, :, :, xs[dx]]

        # 12-tap neighborhood:
        #    b c
        #  e f g h
        #  i j k l
        #    n o
        b = fetch(0, -1); c = fetch(1, -1)
        e = fetch(-1, 0); f = fetch(0, 0); g = fetch(1, 0); h = fetch(2, 0)
        i = fetch(-1, 1); j = fetch(0, 1); k = fetch(1, 1); l = fetch(2, 1)
        n = fetch(0, 2);  o = fetch(1, 2)

        bL = _fsr_luma2(b); cL = _fsr_luma2(c)
        eL = _fsr_luma2(e); fL = _fsr_luma2(f); gL = _fsr_luma2(g); hL = _fsr_luma2(h)
        iL = _fsr_luma2(i); jL = _fsr_luma2(j); kL = _fsr_luma2(k); lL = _fsr_luma2(l)
        nL = _fsr_luma2(n); oL = _fsr_luma2(o)

        dir_x = torch.zeros_like(fL)
        dir_y = torch.zeros_like(fL)
        length = torch.zeros_like(fL)

        wS = (1.0 - pp_x) * (1.0 - pp_y)
        wT = pp_x * (1.0 - pp_y)
        wU = (1.0 - pp_x) * pp_y
        wV = pp_x * pp_y

        dir_x, dir_y, length = _easu_set(dir_x, dir_y, length, wS, bL, eL, fL, gL, jL)
        dir_x, dir_y, length = _easu_set(dir_x, dir_y, length, wT, cL, fL, gL, hL, kL)
        dir_x, dir_y, length = _easu_set(dir_x, dir_y, length, wU, fL, iL, jL, kL, nL)
        dir_x, dir_y, length = _easu_set(dir_x, dir_y, length, wV, gL, jL, kL, lL, oL)

        dir2 = dir_x * dir_x + dir_y * dir_y
        zro = dir2 < (1.0 / 32768.0)
        inv_len = torch.where(zro, torch.ones_like(dir2), torch.rsqrt(dir2.clamp(min=1e-12)))
        dir_x = torch.where(zro, torch.ones_like(dir_x), dir_x) * inv_len
        dir_y = torch.where(zro, torch.zeros_like(dir_y), dir_y) * inv_len

        length = (length * 0.5)
        length = length * length

        max_dir = torch.maximum(dir_x.abs(), dir_y.abs()).clamp(min=1e-12)
        stretch = (dir_x * dir_x + dir_y * dir_y) / max_dir
        len2_x = 1.0 + (stretch - 1.0) * length
        len2_y = 1.0 - 0.5 * length
        lob = 0.5 + ((0.25 - 0.04) - 0.5) * length
        clp = 1.0 / lob

        min4 = torch.minimum(torch.minimum(f, g), torch.minimum(j, k))
        max4 = torch.maximum(torch.maximum(f, g), torch.maximum(j, k))

        aC = torch.zeros_like(f)
        aW = torch.zeros_like(fL)
        taps = [
            (0.0, -1.0, b), (1.0, -1.0, c),
            (-1.0, 1.0, i), (0.0, 1.0, j), (0.0, 0.0, f), (-1.0, 0.0, e),
            (1.0, 1.0, k), (2.0, 1.0, l), (2.0, 0.0, h), (1.0, 0.0, g),
            (1.0, 2.0, o), (0.0, 2.0, n),
        ]
        for ox, oy, tap_c in taps:
            aC, aW = _easu_tap(aC, aW, ox - pp_x, oy - pp_y, dir_x, dir_y, len2_x, len2_y, lob, clp, tap_c)

        out = aC / aW.clamp(min=1e-12)
        return torch.minimum(max4, torch.maximum(min4, out)).clamp(0.0, 1.0)

    @torch.no_grad()
    def rcas(self, x: torch.Tensor) -> torch.Tensor:
        x = x.float()
        xp = F.pad(x, (1, 1, 1, 1), mode="replicate")
        b = xp[:, :, 0:-2, 1:-1]
        d = xp[:, :, 1:-1, 0:-2]
        e = xp[:, :, 1:-1, 1:-1]
        f = xp[:, :, 1:-1, 2:]
        h = xp[:, :, 2:, 1:-1]

        mn4 = torch.minimum(torch.minimum(b, d), torch.minimum(f, h))
        mx4 = torch.maximum(torch.maximum(b, d), torch.maximum(f, h))

        # Exact AMD limiters with clean 0/0 guards for pure black/white pixels
        hit_min = torch.where(
            mx4 > 1e-7,
            torch.minimum(mn4, e) / (4.0 * mx4).clamp(min=1e-7),
            torch.zeros_like(mx4),
        )
        denom_max = 4.0 * mn4 - 4.0  # <= 0
        hit_max = torch.where(
            denom_max < -1e-7,
            (1.0 - torch.maximum(mx4, e)) / denom_max.clamp(max=-1e-7),
            torch.zeros_like(denom_max),
        )
        lobe_rgb = torch.maximum(-hit_min, hit_max)
        lobe_max = lobe_rgb.max(dim=1, keepdim=True).values
        lobe = torch.clamp(lobe_max, min=-FSR_RCAS_LIMIT, max=0.0) * self.sharpness

        if self.denoise:
            bL = _fsr_luma2(b); dL = _fsr_luma2(d); eL = _fsr_luma2(e); fL = _fsr_luma2(f); hL = _fsr_luma2(h)
            nz = 0.25 * (bL + dL + fL + hL) - eL
            rng_l = torch.maximum(torch.maximum(torch.maximum(bL, dL), eL), torch.maximum(fL, hL)) - \
                    torch.minimum(torch.minimum(torch.minimum(bL, dL), eL), torch.minimum(fL, hL))
            nz = torch.where(rng_l > 1e-7, (nz.abs() / rng_l.clamp(min=1e-7)).clamp(0.0, 1.0), torch.zeros_like(rng_l))
            nz = -0.5 * nz + 1.0
            lobe = lobe * nz

        rcp_l = 1.0 / (4.0 * lobe + 1.0)
        out = (lobe * (b + d + h + f) + e) * rcp_l
        return out.clamp(0.0, 1.0)

    @torch.no_grad()
    def forward(self, x: torch.Tensor, scale_factor: float = 1.5) -> torch.Tensor:
        out_h = int(round(x.shape[2] * scale_factor))
        out_w = int(round(x.shape[3] * scale_factor))
        up = self.easu(x, out_h, out_w)
        return self.rcas(up)
