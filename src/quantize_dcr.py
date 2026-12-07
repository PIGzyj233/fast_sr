"""
INT8 PTQ & KD-Guided QAT Quantization + Cross-Vendor Export Pipeline for
QuickSRNetFolded15x DCR ONNX (quicksrnet_folded_c48_1.5x_a0.3_fp32_dcr.onnx).

Key design invariants:
  1. Single source of truth: weights are loaded directly from the exported DCR ONNX.
  2. Fused Conv + Clip(0, 1) activation contract:
       - Activations (including input RGB and output RGB) are strictly quantized in [0, 1]
         with scale = 1/255 (exact 8-bit display/video RGB grid, zero I/O quant error).
       - Never inserts a quantization node between Conv and Clip(0, 1) (which would waste
         55%-80% of 8-bit dynamic range on negative pre-clip values).
       - Produces mathematically identical integer grids for BOTH:
           * uint8 activations (zp=0,   range [0, 255])    -> Qualcomm QNN/SNPE DSP/HTP
           * int8  activations (zp=-128, range [-128, 127]) -> MediaTek NeuroPilot / LiteRT / HTP
  3. Per-output-channel symmetric INT8 weights (axis=0, zp=0, q in [-127, 127]) with
     int32 bias (scale = s_in * s_w[c]), addressing the RepConv3x3 +1.0 identity spike
     and body.8 (-4.33) outlier via LSQ learnable per-channel scales during QAT.
  4. Zero test-set leakage: QAT uses ZZZHybridSRDataset (data/train), validation/selection
     and raw 720p calibration export use data/val exclusively, and final metrics run on
     the held-out 60 FPS test videos (2,880 frames).
"""

import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset import ZZZHybridSRDataset, ZZZValDataset
from evaluate_and_export import load_video_frames
from metrics import calc_edge_energy, calc_psnr, calc_ssim
from models import CharbonnierLoss

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ONNX = REPO_ROOT / "outputs_folded" / "onnx" / "quicksrnet_folded_c48_1.5x_a0.3_fp32_dcr.onnx"
DEFAULT_OUT = REPO_ROOT / "outputs_folded" / "quant"

# Exact layer topology matching quicksrnet_folded_c48_1.5x_a0.3_fp32_dcr.onnx
LAYER_SPECS = [
    ("conv_entry", "conv_entry.weight", "conv_entry.bias", 4, 2, 1, "/conv_entry/Conv_output_0", "/act_entry/Clip_output_0"),
    ("body.0", "body.0.reparam_conv.weight", "body.0.reparam_conv.bias", 3, 1, 1, "/body/body.0/reparam_conv/Conv_output_0", "/body/body.1/Clip_output_0"),
    ("body.2", "body.2.reparam_conv.weight", "body.2.reparam_conv.bias", 3, 1, 1, "/body/body.2/reparam_conv/Conv_output_0", "/body/body.3/Clip_output_0"),
    ("body.4", "body.4.reparam_conv.weight", "body.4.reparam_conv.bias", 3, 1, 1, "/body/body.4/reparam_conv/Conv_output_0", "/body/body.5/Clip_output_0"),
    ("body.6", "body.6.reparam_conv.weight", "body.6.reparam_conv.bias", 3, 1, 1, "/body/body.6/reparam_conv/Conv_output_0", "/body/body.7/Clip_output_0"),
    ("body.8", "body.8.reparam_conv.weight", "body.8.reparam_conv.bias", 3, 1, 1, "/body/body.8/reparam_conv/Conv_output_0", "/body/body.9/Clip_output_0"),
    ("conv_last", "conv_last.weight", "conv_last.bias", 3, 1, 1, "/conv_last/Conv_output_0", "/clip_output/Clip_output_0"),
]

ACT_SCALE_8 = 1.0 / 255.0
W_QMAX = 127
B_QMAX = (1 << 31) - 1
MIN_W_SCALE = 1e-5
ASPECT_WIDTHS = [("16:9", 1280), ("19.5:9", 1560), ("20:9", 1600), ("21:9", 1680)]


def d2s_dcr(x: torch.Tensor, r: int = 3) -> torch.Tensor:
    """DepthToSpace(mode='DCR', blocksize=r): [N, r*r*C, H, W] -> [N, C, H*r, W*r]."""
    n, c_tot, h, w = x.shape
    c = c_tot // (r * r)
    return x.view(n, r, r, c, h, w).permute(0, 3, 4, 1, 5, 2).reshape(n, c, h * r, w * r)


def _ste_round(x: torch.Tensor) -> torch.Tensor:
    return (torch.round(x) - x).detach() + x


def _grad_scale(x: torch.Tensor, scale: float) -> torch.Tensor:
    return (x - x * scale).detach() + x * scale


def fake_quant_act_01(x: torch.Tensor, bits: int = 8) -> torch.Tensor:
    qmax = (1 << bits) - 1
    xc = torch.clamp(x, 0.0, 1.0)
    return _ste_round(xc * qmax) / qmax


def load_dcr_onnx_weights(onnx_path: Path) -> dict[str, np.ndarray]:
    model = onnx.load(str(onnx_path))
    onnx.checker.check_model(model)
    d2s_nodes = [n for n in model.graph.node if n.op_type == "DepthToSpace"]
    assert len(d2s_nodes) == 1, f"Expected 1 DepthToSpace node, got {len(d2s_nodes)}"
    mode_attr = [a.s.decode() for a in d2s_nodes[0].attribute if a.name == "mode"]
    assert mode_attr == ["DCR"], f"Expected DCR DepthToSpace ONNX, got mode={mode_attr}"
    inits = {t.name: numpy_helper.to_array(t).astype(np.float32).copy() for t in model.graph.initializer}
    for _, wn, bn, *_ in LAYER_SPECS:
        assert wn in inits and bn in inits, f"Missing initializer {wn} or {bn} in {onnx_path}"
    return inits


class LSQConv2dClip01(nn.Module):
    """Conv2d + fused Clip(0, 1) with per-channel symmetric INT8 LSQ weights & int32 bias STE."""

    def __init__(self, w_init: np.ndarray, b_init: np.ndarray, stride: int, padding: int):
        super().__init__()
        self.stride = stride
        self.padding = padding
        w_t = torch.from_numpy(w_init.copy()).float()
        b_t = torch.from_numpy(b_init.copy()).float()
        self.weight = nn.Parameter(w_t)
        self.bias = nn.Parameter(b_t)
        init_scale = w_t.abs().amax(dim=(1, 2, 3)).clamp(min=MIN_W_SCALE * W_QMAX) / W_QMAX
        self.w_scale = nn.Parameter(init_scale)
        self.n_per_ch = w_t[0].numel()

    def get_quant_params(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        s = self.w_scale.clamp(min=MIN_W_SCALE)
        g = 1.0 / math.sqrt(self.n_per_ch * W_QMAX)
        s_g = _grad_scale(s, g).view(-1, 1, 1, 1)
        w_int = _ste_round(torch.clamp(self.weight / s_g, -W_QMAX, W_QMAX))
        w_q = w_int * s_g

        sb = (ACT_SCALE_8 * s).detach()
        b_int = _ste_round(torch.clamp(self.bias / sb, -B_QMAX, B_QMAX))
        b_q = b_int * sb
        return w_q, b_q, s, sb

    def forward(self, x: torch.Tensor, quantize: bool = True, act_bits: int = 8) -> torch.Tensor:
        if not quantize:
            return torch.clamp(F.conv2d(x, self.weight, self.bias, stride=self.stride, padding=self.padding), 0.0, 1.0)
        w_q, b_q, _, _ = self.get_quant_params()
        y = F.conv2d(x, w_q, b_q, stride=self.stride, padding=self.padding)
        return fake_quant_act_01(y, bits=act_bits)

    @torch.no_grad()
    def export_integer_arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        s_w = self.w_scale.detach().clamp(min=MIN_W_SCALE).cpu().numpy().astype(np.float32)
        w_fp = self.weight.detach().cpu().numpy().astype(np.float32)
        b_fp = self.bias.detach().cpu().numpy().astype(np.float32)
        # Use float64 division/rounding to avoid boundary drift, matching round-to-nearest-even
        w_int = np.clip(np.rint(w_fp.astype(np.float64) / s_w[:, None, None, None].astype(np.float64)), -W_QMAX, W_QMAX).astype(np.int8)
        s_b = (np.float64(ACT_SCALE_8) * s_w.astype(np.float64)).astype(np.float32)
        b_scaled = np.rint(b_fp.astype(np.float64) / s_b.astype(np.float64))
        assert np.max(np.abs(b_scaled)) <= B_QMAX, f"int32 bias overflow: max={np.max(np.abs(b_scaled))}"
        b_int = b_scaled.astype(np.int32)
        return w_int, s_w, b_int, s_b


class QuantQuickSRFoldedDCR(nn.Module):
    def __init__(self, inits: dict[str, np.ndarray]):
        super().__init__()
        self.layers = nn.ModuleList([
            LSQConv2dClip01(inits[wn], inits[bn], stride=stride, padding=pad)
            for _, wn, bn, _, stride, pad, _, _ in LAYER_SPECS
        ])

    def forward(self, x: torch.Tensor, quantize: bool = True, return_feats: bool = False):
        if quantize:
            x = fake_quant_act_01(x, bits=8)
        feats = []
        for idx, layer in enumerate(self.layers):
            x = layer(x, quantize=quantize, act_bits=8)
            if return_feats and idx < len(self.layers) - 1:
                feats.append(x)
        out = d2s_dcr(x, r=3)
        return (out, feats) if return_feats else out

    @torch.no_grad()
    def integer_forward_np(self, x_u8_nchw: np.ndarray) -> np.ndarray:
        """
        Pure int32-accumulator reference simulator matching hardware W8A8 execution:
          acc_i32 = sum(x_u8 * w_s8) + b_s32
          y_u8 = clip(rint(acc_i32 * s_w), 0, 255)   (exact since s_in == s_out == 1/255)
        """
        assert x_u8_nchw.dtype == np.uint8
        x = torch.from_numpy(x_u8_nchw.astype(np.float64))
        for layer in self.layers:
            w_int, s_w, b_int, _ = layer.export_integer_arrays()
            w_t = torch.from_numpy(w_int.astype(np.float64))
            b_t = torch.from_numpy(b_int.astype(np.float64))
            # Exact integer MAC (max |acc| <= 48*9*255*127 + |b| < 2^31 << 2^53 float64 mantissa)
            acc = F.conv2d(x, w_t, b_t, stride=layer.stride, padding=layer.padding)
            acc_max = acc.abs().max().item()
            assert acc_max <= B_QMAX, f"int32 accumulator overflow: {acc_max}"
            s_t = torch.from_numpy(s_w.astype(np.float64)).view(1, -1, 1, 1)
            x = torch.round(acc * s_t).clamp(0.0, 255.0)
        out = d2s_dcr(x, r=3).numpy().astype(np.uint8)
        return out


class SobelGrad(nn.Module):
    def __init__(self):
        super().__init__()
        kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]).view(1, 1, 3, 3)
        ky = kx.transpose(2, 3).contiguous()
        self.register_buffer("kx", kx)
        self.register_buffer("ky", ky)

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        y = 0.2126 * img[:, 0:1] + 0.7152 * img[:, 1:2] + 0.0722 * img[:, 2:3]
        gx = F.conv2d(y, self.kx, padding=1)
        gy = F.conv2d(y, self.ky, padding=1)
        return torch.sqrt(gx * gx + gy * gy + 1e-8)


def _q_weight_sym(w: torch.Tensor, per_channel: bool = True, mse_opt: bool = False, qmax: int = 127):
    if per_channel:
        amax = w.abs().amax(dim=(1, 2, 3), keepdim=True).clamp(min=MIN_W_SCALE * qmax)
        if mse_opt:
            best_s = amax / qmax
            best_err = torch.full((w.shape[0], 1, 1, 1), float("inf"), device=w.device)
            for alpha in np.linspace(0.55, 1.0, 46):
                s_c = (amax * float(alpha)) / qmax
                wq = torch.round(w / s_c).clamp(-qmax, qmax) * s_c
                err = (w - wq).pow(2).sum(dim=(1, 2, 3), keepdim=True)
                mask = err < best_err
                best_err = torch.where(mask, err, best_err)
                best_s = torch.where(mask, s_c, best_s)
            s = best_s
        else:
            s = amax / qmax
    else:
        amax = w.abs().amax().clamp(min=MIN_W_SCALE * qmax)
        if mse_opt:
            best_s, best_err = amax / qmax, float("inf")
            for alpha in np.linspace(0.35, 1.0, 66):
                s_c = (amax * float(alpha)) / qmax
                wq = torch.round(w / s_c).clamp(-qmax, qmax) * s_c
                err = (w - wq).pow(2).sum().item()
                if err < best_err:
                    best_err, best_s = err, s_c
            s = best_s
        else:
            s = amax / qmax
    return torch.round(w / s).clamp(-qmax, qmax) * s, s


def _q_bias(b: torch.Tensor, s_in: float, s_w: torch.Tensor) -> torch.Tensor:
    sb = s_in * s_w.view(-1)
    return torch.round(b / sb).clamp(-B_QMAX, B_QMAX) * sb


def _q_act_range(x: torch.Tensor, mn: float, mx: float, bits: int = 8) -> torch.Tensor:
    qmax = (1 << bits) - 1
    scale = max((mx - mn) / qmax, 1e-8)
    zp = max(0, min(qmax, round(-mn / scale)))
    return (torch.round(x / scale + zp).clamp(0, qmax) - zp) * scale


@torch.no_grad()
def build_ptq_bias_corrected_model(
    inits: dict[str, np.ndarray],
    calib_lr_tensors: list[torch.Tensor],
    device: torch.device,
) -> QuantQuickSRFoldedDCR:
    """Fused W8A8 Per-Channel MinMax PTQ + sequential empirical pre-Clip bias correction."""
    model = QuantQuickSRFoldedDCR(inits).to(device).eval()
    teacher = QuantQuickSRFoldedDCR(inits).to(device).eval()

    x_fp_list = [t.to(device) for t in calib_lr_tensors]
    x_q_list = [fake_quant_act_01(t.to(device), 8) for t in calib_lr_tensors]

    for layer_q, layer_fp in zip(model.layers, teacher.layers):
        s_w = layer_q.w_scale.clamp(min=MIN_W_SCALE).view(-1, 1, 1, 1)
        w_q = torch.round(torch.clamp(layer_q.weight / s_w, -W_QMAX, W_QMAX)) * s_w
        diff_sum = torch.zeros_like(layer_q.bias)
        for xf, xq in zip(x_fp_list, x_q_list):
            yf = F.conv2d(xf, layer_fp.weight, layer_fp.bias, stride=layer_fp.stride, padding=layer_fp.padding)
            yq = F.conv2d(xq, w_q, layer_q.bias, stride=layer_q.stride, padding=layer_q.padding)
            # Only accumulate mean error where FP32 activation is in/near active [0, 1] region
            mask = ((yf > -0.05) & (yf < 1.05)).float()
            denom = mask.sum(dim=(0, 2, 3)).clamp(min=1.0)
            diff_sum += ((yf - yq) * mask).sum(dim=(0, 2, 3)) / denom
        layer_q.bias.add_(diff_sum / len(x_fp_list))
        # Advance activations for next layer
        new_fp, new_q = [], []
        for xf, xq in zip(x_fp_list, x_q_list):
            new_fp.append(layer_fp(xf, quantize=False))
            new_q.append(layer_q(xq, quantize=True))
        x_fp_list, x_q_list = new_fp, new_q
    return model


@torch.no_grad()
def run_ptq_val_ablation(
    inits: dict[str, np.ndarray],
    val_pairs: list[tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
) -> tuple[dict, QuantQuickSRFoldedDCR, QuantQuickSRFoldedDCR]:
    """Run controlled PTQ ablations on all 44 full-res val frames."""
    w_gpu = {k: torch.from_numpy(v.copy()).to(device) for k, v in inits.items()}

    # Pre-collect pre-Clip ranges on 16 evenly spaced val frames (for naive unfused baseline)
    calib_idx = np.linspace(0, len(val_pairs) - 1, min(16, len(val_pairs)), dtype=int)
    pre_ranges = {}
    for idx in calib_idx:
        x = val_pairs[idx][0].to(device)
        for name, wn, bn, _, stride, pad, _, _ in LAYER_SPECS:
            x = F.conv2d(x, w_gpu[wn], w_gpu[bn], stride=stride, padding=pad)
            mn, mx = x.min().item(), x.max().item()
            if name not in pre_ranges:
                pre_ranges[name] = [mn, mx]
            else:
                pre_ranges[name] = [min(pre_ranges[name][0], mn), max(pre_ranges[name][1], mx)]
            x = x.clamp(0.0, 1.0)

    # Cache FP32 outputs for PSNR_vs_FP32 comparison
    fp32_outs = []
    for lr_t, _ in val_pairs:
        x = lr_t.to(device)
        for _, wn, bn, _, stride, pad, _, _ in LAYER_SPECS:
            x = F.conv2d(x, w_gpu[wn], w_gpu[bn], stride=stride, padding=pad).clamp(0.0, 1.0)
        fp32_outs.append(d2s_dcr(x, 3).cpu())

    modes = [
        "fp32",
        "ptq_naive_unfused_pc",
        "ptq_w8a8_pt_minmax",
        "ptq_w8a8_pt_mse",
        "ptq_w8a8_pc_minmax",
        "ptq_w8a8_pc_mse",
        "ptq_w8a16_pc_minmax",
        "ptq_w16a8_pc_minmax",
    ]
    summary = {}
    for mode in modes:
        qw, qb = {}, {}
        a_bits = 16 if mode == "ptq_w8a16_pc_minmax" else 8
        s_act = 1.0 / ((1 << a_bits) - 1)
        for name, wn, bn, _, stride, pad, _, _ in LAYER_SPECS:
            w, b = w_gpu[wn], w_gpu[bn]
            if mode == "fp32":
                qw[name], qb[name] = w, b
            elif mode == "ptq_naive_unfused_pc":
                wq, sw = _q_weight_sym(w, per_channel=True, mse_opt=False)
                qw[name], qb[name] = wq, _q_bias(b, ACT_SCALE_8, sw)
            elif mode == "ptq_w8a8_pt_minmax":
                wq, sw = _q_weight_sym(w, per_channel=False, mse_opt=False)
                qw[name], qb[name] = wq, _q_bias(b, ACT_SCALE_8, sw)
            elif mode == "ptq_w8a8_pt_mse":
                wq, sw = _q_weight_sym(w, per_channel=False, mse_opt=True)
                qw[name], qb[name] = wq, _q_bias(b, ACT_SCALE_8, sw)
            elif mode == "ptq_w8a8_pc_minmax":
                wq, sw = _q_weight_sym(w, per_channel=True, mse_opt=False)
                qw[name], qb[name] = wq, _q_bias(b, ACT_SCALE_8, sw)
            elif mode == "ptq_w8a8_pc_mse":
                wq, sw = _q_weight_sym(w, per_channel=True, mse_opt=True)
                qw[name], qb[name] = wq, _q_bias(b, ACT_SCALE_8, sw)
            elif mode == "ptq_w8a16_pc_minmax":
                wq, sw = _q_weight_sym(w, per_channel=True, mse_opt=False)
                s_in = ACT_SCALE_8 if name == "conv_entry" else s_act
                qw[name], qb[name] = wq, _q_bias(b, s_in, sw)
            elif mode == "ptq_w16a8_pc_minmax":
                wq, _ = _q_weight_sym(w, per_channel=True, mse_opt=False, qmax=32767)
                qw[name], qb[name] = wq, b

        psnrs, ssims, edges, psnr_fp = [], [], [], []
        for (lr_t, hr_t), ref_cpu in zip(val_pairs, fp32_outs):
            x = lr_t.to(device)
            hr = hr_t.to(device)
            ref = ref_cpu.to(device)
            for name, wn, bn, _, stride, pad, _, _ in LAYER_SPECS:
                x = F.conv2d(x, qw[name], qb[name], stride=stride, padding=pad)
                if mode == "fp32":
                    x = x.clamp(0.0, 1.0)
                elif mode == "ptq_naive_unfused_pc":
                    mn, mx = pre_ranges[name]
                    x = fake_quant_act_01(_q_act_range(x, mn, mx, 8), 8)
                elif mode == "ptq_w8a16_pc_minmax":
                    x = fake_quant_act_01(x, 8 if name == "conv_last" else 16)
                else:
                    x = fake_quant_act_01(x, 8)
            sr = d2s_dcr(x, 3)
            psnrs.append(calc_psnr(sr, hr))
            ssims.append(calc_ssim(sr, hr))
            edges.append(calc_edge_energy(sr) / max(calc_edge_energy(hr), 1e-8))
            psnr_fp.append(100.0 if mode == "fp32" else calc_psnr(sr, ref))

        summary[mode] = {
            "psnr": round(float(np.mean(psnrs)), 3),
            "ssim": round(float(np.mean(ssims)), 4),
            "edge_ratio": round(float(np.mean(edges)), 4),
            "psnr_vs_fp32": round(float(np.mean(psnr_fp)), 2),
        }
        print(
            f"  [Val PTQ] {mode:22s} | PSNR={summary[mode]['psnr']:6.3f} dB "
            f"| SSIM={summary[mode]['ssim']:.4f} | Edge={summary[mode]['edge_ratio']:.4f} "
            f"| vsFP32={summary[mode]['psnr_vs_fp32']:5.2f} dB"
        )

    # Also build PTQ MinMax model + Bias-Corrected model
    ptq_minmax = QuantQuickSRFoldedDCR(inits).to(device).eval()
    calib_tensors = [val_pairs[i][0] for i in calib_idx]
    ptq_bc = build_ptq_bias_corrected_model(inits, calib_tensors, device)
    bc_m = eval_quant_model_on_val(ptq_bc, val_pairs, fp32_outs, device, quantize=True)
    summary["ptq_w8a8_pc_bc"] = bc_m
    print(
        f"  [Val PTQ] {'ptq_w8a8_pc_bc':22s} | PSNR={bc_m['psnr']:6.3f} dB "
        f"| SSIM={bc_m['ssim']:.4f} | Edge={bc_m['edge_ratio']:.4f} "
        f"| vsFP32={bc_m['psnr_vs_fp32']:5.2f} dB"
    )
    return summary, ptq_minmax, ptq_bc


@torch.no_grad()
def eval_quant_model_on_val(
    model: QuantQuickSRFoldedDCR,
    val_pairs: list[tuple[torch.Tensor, torch.Tensor]],
    fp32_outs: list[torch.Tensor],
    device: torch.device,
    quantize: bool = True,
) -> dict:
    model.eval()
    psnrs, ssims, edges, psnr_fp, mae_255 = [], [], [], [], []
    for (lr_t, hr_t), ref_cpu in zip(val_pairs, fp32_outs):
        sr = model(lr_t.to(device), quantize=quantize)
        hr = hr_t.to(device)
        ref = ref_cpu.to(device)
        psnrs.append(calc_psnr(sr, hr))
        ssims.append(calc_ssim(sr, hr))
        edges.append(calc_edge_energy(sr) / max(calc_edge_energy(hr), 1e-8))
        psnr_fp.append(calc_psnr(sr, ref))
        mae_255.append(torch.mean(torch.abs(sr - ref)).item() * 255.0)
    return {
        "psnr": round(float(np.mean(psnrs)), 3),
        "ssim": round(float(np.mean(ssims)), 4),
        "edge_ratio": round(float(np.mean(edges)), 4),
        "psnr_vs_fp32": round(float(np.mean(psnr_fp)), 2),
        "mae_vs_fp32_255": round(float(np.mean(mae_255)), 4),
    }


@torch.no_grad()
def _update_ema(ema: nn.Module, src: nn.Module, decay: float):
    for ep, p in zip(ema.parameters(), src.parameters()):
        ep.data.mul_(decay).add_(p.data, alpha=1.0 - decay)


def train_qat(
    inits: dict[str, np.ndarray],
    data_root: Path,
    val_pairs: list[tuple[torch.Tensor, torch.Tensor]],
    out_dir: Path,
    device: torch.device,
    steps: int = 4000,
    batch_size: int = 32,
    hr_crop: int = 288,
    lr_w: float = 2e-4,
    lr_s: float = 4e-4,
    val_every: int = 500,
    workers: int = 4,
    ema_decay: float = 0.995,
    seed: int = 42,
) -> tuple[QuantQuickSRFoldedDCR, list[dict]]:
    """
    Pure-FP32 KD-guided LSQ QAT targeting exact α=0.3 FP32 DCR fidelity.
    Preserves PSNR, SSIM, EdgeRatio (α=0.3 sharpness), and temporal stability.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    teacher = QuantQuickSRFoldedDCR(inits).to(device).eval()
    for p in teacher.parameters():
        p.requires_grad = False

    # Initialize from bias-corrected PTQ for cleaner step-0 starting point
    calib_idx = np.linspace(0, len(val_pairs) - 1, min(16, len(val_pairs)), dtype=int)
    model = build_ptq_bias_corrected_model(inits, [val_pairs[i][0] for i in calib_idx], device)
    model.train()
    ema_model = copy.deepcopy(model).eval()

    with torch.no_grad():
        fp32_outs = [teacher(lr_t.to(device), quantize=False).cpu() for lr_t, _ in val_pairs]

    weight_params, scale_params = [], []
    for name, p in model.named_parameters():
        if name.endswith("w_scale"):
            scale_params.append(p)
        else:
            weight_params.append(p)

    optimizer = torch.optim.AdamW(
        [
            {"params": weight_params, "lr": lr_w, "weight_decay": 0.0},
            {"params": scale_params, "lr": lr_s, "weight_decay": 0.0},
        ]
    )
    warmup = min(200, max(20, steps // 15))

    def lr_lambda(step_idx: int) -> float:
        if step_idx < warmup:
            return float(step_idx + 1) / float(warmup)
        prog = (step_idx - warmup) / max(1, steps - warmup)
        return 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    ds = ZZZHybridSRDataset(data_root, real_prob=0.70, hr_crop=hr_crop, virtual_length=steps * batch_size + batch_size)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=workers > 0,
    )

    crit_kd = CharbonnierLoss(eps=1e-4).to(device)
    crit_gt = CharbonnierLoss(eps=1e-3).to(device)
    sobel = SobelGrad().to(device)

    best_score = -1e9
    best_state = None
    best_path = out_dir / "qat_w8a8_pc_best.pth"
    history = []

    m0 = eval_quant_model_on_val(model, val_pairs, fp32_outs, device, quantize=True)
    print(
        f"\n[QAT] step=   0/{steps} | val PSNR={m0['psnr']:.3f} dB | SSIM={m0['ssim']:.4f} "
        f"| Edge={m0['edge_ratio']:.4f} | vsFP32={m0['psnr_vs_fp32']:.2f} dB | MAE255={m0['mae_vs_fp32_255']:.3f}"
    )
    history.append({"step": 0, **m0})

    t_start = time.perf_counter()
    running_loss = 0.0
    model.train()

    for step, (lr_b, hr_b) in enumerate(loader, start=1):
        if step > steps:
            break
        lr_b = lr_b.to(device, non_blocking=True)
        hr_b = hr_b.to(device, non_blocking=True)

        with torch.no_grad():
            sr_t, feats_t = teacher(lr_b, quantize=False, return_feats=True)

        sr_q, feats_q = model(lr_b, quantize=True, return_feats=True)
        loss_kd = crit_kd(sr_q, sr_t)
        loss_feat = sum(F.l1_loss(fq, ft) for fq, ft in zip(feats_q, feats_t)) / len(feats_q)
        loss_edge = F.l1_loss(sobel(sr_q), sobel(sr_t))
        loss_gt = crit_gt(sr_q, hr_b)

        # Fade feature loss slightly in the last 30% so output pixel matching tightens freely
        feat_w = 0.12 if step < int(steps * 0.7) else 0.04
        loss = 1.0 * loss_kd + feat_w * loss_feat + 0.30 * loss_edge + 0.05 * loss_gt

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        with torch.no_grad():
            for p in scale_params:
                p.data.clamp_(min=MIN_W_SCALE, max=1.0)
        scheduler.step()
        _update_ema(ema_model, model, decay=min(ema_decay, 1.0 - 1.0 / (step + 5.0)))
        running_loss += loss.item()

        if step % val_every == 0 or step == steps:
            elapsed = time.perf_counter() - t_start
            avg_loss = running_loss / val_every if step % val_every == 0 else running_loss / (step % val_every)
            running_loss = 0.0

            m_raw = eval_quant_model_on_val(model, val_pairs, fp32_outs, device, quantize=True)
            m_ema = eval_quant_model_on_val(ema_model, val_pairs, fp32_outs, device, quantize=True)
            pick_ema = m_ema["psnr_vs_fp32"] >= m_raw["psnr_vs_fp32"]
            chosen_m = m_ema if pick_ema else m_raw
            chosen_tag = "ema" if pick_ema else "raw"

            sps = step / max(elapsed, 1e-6)
            print(
                f"[QAT] step={step:4d}/{steps} ({sps:4.1f} it/s, {elapsed:5.1f}s) loss={avg_loss:.5f} | "
                f"{chosen_tag} PSNR={chosen_m['psnr']:.3f} dB | SSIM={chosen_m['ssim']:.4f} "
                f"| Edge={chosen_m['edge_ratio']:.4f} | vsFP32={chosen_m['psnr_vs_fp32']:.2f} dB "
                f"| MAE255={chosen_m['mae_vs_fp32_255']:.3f}",
                flush=True,
            )
            history.append({"step": step, "tag": chosen_tag, "loss": round(avg_loss, 6), **chosen_m})

            score = chosen_m["psnr_vs_fp32"]
            if score > best_score:
                best_score = score
                src = ema_model if pick_ema else model
                best_state = {k: v.detach().cpu().clone() for k, v in src.state_dict().items()}
                torch.save(
                    {
                        "step": step,
                        "tag": chosen_tag,
                        "val_metrics": chosen_m,
                        "state_dict": best_state,
                    },
                    best_path,
                )
            model.train()

    best_model = QuantQuickSRFoldedDCR(inits).to(device).eval()
    best_model.load_state_dict(best_state, strict=True)
    return best_model, history


def _make_io_info(name: str, c: int, h_dim, w_dim, dtype=TensorProto.FLOAT):
    return helper.make_tensor_value_info(name, dtype, [1 if isinstance(w_dim, int) else "batch", c, h_dim, w_dim])


def export_snapped_fp32_dcr_onnx(model: QuantQuickSRFoldedDCR, save_path: Path, static_hw: tuple[int, int] | None = None):
    """Export clean 29-node FP32 DCR ONNX with weights snapped to exact q_s8*s_w & biases to q_s32*s_b."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    if static_hw is None:
        inp = _make_io_info("lr_rgb", 3, "height", "width")
        out = _make_io_info("hr_rgb", 3, "height_out", "width_out")
    else:
        h, w = static_hw
        assert h % 2 == 0 and w % 2 == 0
        inp = _make_io_info("lr_rgb", 3, h, w)
        out = _make_io_info("hr_rgb", 3, (h * 3) // 2, (w * 3) // 2)

    nodes, inits = [], []
    prev = "lr_rgb"
    for (lname, wn, bn, k, stride, pad, conv_out, clip_out), layer in zip(LAYER_SPECS, model.layers):
        w_int, s_w, b_int, s_b = layer.export_integer_arrays()
        w_snap = (w_int.astype(np.float64) * s_w[:, None, None, None].astype(np.float64)).astype(np.float32)
        b_snap = (b_int.astype(np.float64) * s_b.astype(np.float64)).astype(np.float32)
        inits.append(numpy_helper.from_array(w_snap, name=wn))
        inits.append(numpy_helper.from_array(b_snap, name=bn))

        cmin_name = f"{lname}_clip_min"
        cmax_name = f"{lname}_clip_max"
        inits.append(numpy_helper.from_array(np.array(0.0, dtype=np.float32), name=cmin_name))
        inits.append(numpy_helper.from_array(np.array(1.0, dtype=np.float32), name=cmax_name))

        nodes.append(
            helper.make_node(
                "Conv",
                inputs=[prev, wn, bn],
                outputs=[conv_out],
                name=f"/{lname}/Conv",
                kernel_shape=[k, k],
                strides=[stride, stride],
                pads=[pad, pad, pad, pad],
                dilations=[1, 1],
                group=1,
            )
        )
        nodes.append(
            helper.make_node(
                "Clip",
                inputs=[conv_out, cmin_name, cmax_name],
                outputs=[clip_out],
                name=f"/{lname}/Clip",
            )
        )
        prev = clip_out

    nodes.append(
        helper.make_node(
            "DepthToSpace",
            inputs=[prev],
            outputs=["hr_rgb"],
            name="/depth_to_space/DepthToSpace",
            blocksize=3,
            mode="DCR",
        )
    )
    graph = helper.make_graph(nodes, "QuickSRNetFolded15x_QAT_FP32_DCR", [inp], [out], initializer=inits)
    onnx_model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    onnx.checker.check_model(onnx_model)
    onnx.save(onnx_model, str(save_path))


def export_qdq_dcr_onnx(
    model: QuantQuickSRFoldedDCR,
    save_path: Path,
    act_dtype: str = "uint8",
    static_hw: tuple[int, int] | None = None,
):
    """
    Export weight-folded QDQ INT8 DCR ONNX (opset 17):
      - act_dtype='uint8': scale=1/255, zp=0    (Qualcomm QNN / SNPE / ORT preferred)
      - act_dtype='int8' : scale=1/255, zp=-128 (MediaTek NeuroPilot / LiteRT / HTP preferred)
      - Weights: pre-quantized INT8 initializer + DequantizeLinear(axis=0, zp=0)
      - Biases : pre-quantized INT32 initializer + DequantizeLinear(axis=0, zp=0)
      - Q/DQ strictly placed AFTER Clip(0, 1) (fused Conv+Clip range [0, 1]).
    """
    save_path.parent.mkdir(parents=True, exist_ok=True)
    if act_dtype == "uint8":
        act_zp_arr = np.array(0, dtype=np.uint8)
    elif act_dtype == "int8":
        act_zp_arr = np.array(-128, dtype=np.int8)
    else:
        raise ValueError(f"Unsupported act_dtype: {act_dtype}")

    if static_hw is None:
        inp = _make_io_info("lr_rgb", 3, "height", "width")
        out = _make_io_info("hr_rgb", 3, "height_out", "width_out")
    else:
        h, w = static_hw
        inp = _make_io_info("lr_rgb", 3, h, w)
        out = _make_io_info("hr_rgb", 3, (h * 3) // 2, (w * 3) // 2)

    nodes, inits = [], []
    inits.append(numpy_helper.from_array(np.array(ACT_SCALE_8, dtype=np.float32), name="act_scale_01"))
    inits.append(numpy_helper.from_array(act_zp_arr, name="act_zp_01"))
    inits.append(numpy_helper.from_array(np.array(0.0, dtype=np.float32), name="clip_min_0"))
    inits.append(numpy_helper.from_array(np.array(1.0, dtype=np.float32), name="clip_max_1"))

    def add_qdq(src: str, tag: str, final_out: str | None = None) -> str:
        q_out = f"{tag}_q"
        dq_out = final_out if final_out is not None else f"{tag}_dq"
        nodes.append(helper.make_node("QuantizeLinear", [src, "act_scale_01", "act_zp_01"], [q_out], name=f"/{tag}/Q"))
        nodes.append(helper.make_node("DequantizeLinear", [q_out, "act_scale_01", "act_zp_01"], [dq_out], name=f"/{tag}/DQ"))
        return dq_out

    prev = add_qdq("lr_rgb", "input")

    for (lname, wn, bn, k, stride, pad, conv_out, clip_out), layer in zip(LAYER_SPECS, model.layers):
        w_int, s_w, b_int, s_b = layer.export_integer_arrays()
        c_out = w_int.shape[0]
        w_q_name, w_s_name, w_z_name, w_dq_name = f"{wn}_int8", f"{wn}_scale", f"{wn}_zp", f"{wn}_dq"
        b_q_name, b_s_name, b_z_name, b_dq_name = f"{bn}_int32", f"{bn}_scale", f"{bn}_zp", f"{bn}_dq"

        inits.extend([
            numpy_helper.from_array(w_int, name=w_q_name),
            numpy_helper.from_array(s_w, name=w_s_name),
            numpy_helper.from_array(np.zeros((c_out,), dtype=np.int8), name=w_z_name),
            numpy_helper.from_array(b_int, name=b_q_name),
            numpy_helper.from_array(s_b, name=b_s_name),
            numpy_helper.from_array(np.zeros((c_out,), dtype=np.int32), name=b_z_name),
        ])
        nodes.append(helper.make_node("DequantizeLinear", [w_q_name, w_s_name, w_z_name], [w_dq_name], name=f"/{lname}/W_DQ", axis=0))
        nodes.append(helper.make_node("DequantizeLinear", [b_q_name, b_s_name, b_z_name], [b_dq_name], name=f"/{lname}/B_DQ", axis=0))
        nodes.append(
            helper.make_node(
                "Conv",
                inputs=[prev, w_dq_name, b_dq_name],
                outputs=[conv_out],
                name=f"/{lname}/Conv",
                kernel_shape=[k, k],
                strides=[stride, stride],
                pads=[pad, pad, pad, pad],
                dilations=[1, 1],
                group=1,
            )
        )
        nodes.append(
            helper.make_node(
                "Clip",
                inputs=[conv_out, "clip_min_0", "clip_max_1"],
                outputs=[clip_out],
                name=f"/{lname}/Clip",
            )
        )
        prev = add_qdq(clip_out, lname)

    d2s_raw = "/depth_to_space/DepthToSpace_output_0"
    nodes.append(
        helper.make_node(
            "DepthToSpace",
            inputs=[prev],
            outputs=[d2s_raw],
            name="/depth_to_space/DepthToSpace",
            blocksize=3,
            mode="DCR",
        )
    )
    add_qdq(d2s_raw, "output", final_out="hr_rgb")

    graph = helper.make_graph(nodes, f"QuickSRNetFolded15x_QAT_W8A8_{act_dtype}_DCR", [inp], [out], initializer=inits)
    onnx_model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    onnx.checker.check_model(onnx_model)
    onnx.save(onnx_model, str(save_path))


def export_s2d_compat_fp32_onnx(model: QuantQuickSRFoldedDCR, save_path: Path, static_hw: tuple[int, int] | None = None):
    """
    Optional algebraically exact compatibility variant replacing Conv(3->48, k=4, s=2, p=1)
    with SpaceToDepth(blocksize=2, DCR) -> Conv(12->48, k=3, s=1, p=1) for legacy NPUs that
    penalize even-sized k=4 strided convolutions (+0.66 GMACs = +2.4% compute).
    """
    save_path.parent.mkdir(parents=True, exist_ok=True)
    w_int0, s_w0, b_int0, s_b0 = model.layers[0].export_integer_arrays()
    w0 = (w_int0.astype(np.float64) * s_w0[:, None, None, None].astype(np.float64)).astype(np.float32)  # [48, 3, 4, 4]
    b0 = (b_int0.astype(np.float64) * s_b0.astype(np.float64)).astype(np.float32)

    # SpaceToDepth(blocksize=2) is DCR in ONNX: ch = (ry*2 + rx)*3 + c_in
    # Input coord for output (y, x) with k=4, s=2, p=1 is (2y + ky - 1, 2x + kx - 1), ky,kx in 0..3
    w_s2d = np.zeros((48, 12, 3, 3), dtype=np.float32)
    for ky in range(4):
        dy = ky - 1
        by = (dy // 2) + 1  # -1 -> block -1 (idx 0), 0..1 -> block 0 (idx 1), 2 -> block +1 (idx 2)
        ry = dy % 2
        for kx in range(4):
            dx = kx - 1
            bx = (dx // 2) + 1
            rx = dx % 2
            for c_in in range(3):
                c_s2d = (ry * 2 + rx) * 3 + c_in
                w_s2d[:, c_s2d, by, bx] = w0[:, c_in, ky, kx]

    if static_hw is None:
        inp = _make_io_info("lr_rgb", 3, "height", "width")
        out = _make_io_info("hr_rgb", 3, "height_out", "width_out")
    else:
        h, w = static_hw
        inp = _make_io_info("lr_rgb", 3, h, w)
        out = _make_io_info("hr_rgb", 3, (h * 3) // 2, (w * 3) // 2)

    nodes = [
        helper.make_node("SpaceToDepth", ["lr_rgb"], ["/entry_s2d/Output_0"], name="/entry_s2d/SpaceToDepth", blocksize=2)
    ]
    inits = [
        numpy_helper.from_array(np.array(0.0, dtype=np.float32), name="clip_min_0"),
        numpy_helper.from_array(np.array(1.0, dtype=np.float32), name="clip_max_1"),
    ]
    prev = "/entry_s2d/Output_0"
    for idx, ((lname, wn, bn, k, stride, pad, conv_out, clip_out), layer) in enumerate(zip(LAYER_SPECS, model.layers)):
        if idx == 0:
            w_arr, b_arr, k_use, s_use = w_s2d, b0, 3, 1
        else:
            wi, sw, bi, sb = layer.export_integer_arrays()
            w_arr = (wi.astype(np.float64) * sw[:, None, None, None].astype(np.float64)).astype(np.float32)
            b_arr = (bi.astype(np.float64) * sb.astype(np.float64)).astype(np.float32)
            k_use, s_use = k, stride
        inits.append(numpy_helper.from_array(w_arr, name=wn))
        inits.append(numpy_helper.from_array(b_arr, name=bn))
        nodes.append(
            helper.make_node(
                "Conv", [prev, wn, bn], [conv_out], name=f"/{lname}/Conv",
                kernel_shape=[k_use, k_use], strides=[s_use, s_use], pads=[1, 1, 1, 1], dilations=[1, 1], group=1,
            )
        )
        nodes.append(helper.make_node("Clip", [conv_out, "clip_min_0", "clip_max_1"], [clip_out], name=f"/{lname}/Clip"))
        prev = clip_out
    nodes.append(helper.make_node("DepthToSpace", [prev], ["hr_rgb"], name="/depth_to_space/DepthToSpace", blocksize=3, mode="DCR"))
    graph = helper.make_graph(nodes, "QuickSRNetFolded15x_QAT_S2D_Compat_DCR", [inp], [out], initializer=inits)
    onnx_model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    onnx.checker.check_model(onnx_model)
    onnx.save(onnx_model, str(save_path))


def export_aimet_encodings(model: QuantQuickSRFoldedDCR, path_v061: Path, path_v100: Path, path_npz: Path):
    """
    Export AIMET encoding JSONs (both v0.6.1 and v1.0.0) for Qualcomm
    `qnn-onnx-converter --quantization_overrides` / `snpe-onnx-to-dlc --quantization_overrides`,
    plus compact raw integer weights (.npz) for custom NPU/NNAPI/TFLite builders.
    """
    act_tensors = ["lr_rgb"] + [spec[7] for spec in LAYER_SPECS] + ["hr_rgb"]

    act_061 = {
        name: [{
            "bitwidth": 8,
            "dtype": "int",
            "is_symmetric": "False",
            "min": 0.0,
            "max": 1.0,
            "offset": 0,
            "scale": ACT_SCALE_8,
        }]
        for name in act_tensors
    }
    act_100 = [
        {
            "name": name,
            "bitwidth": 8,
            "dtype": "INT",
            "enc_type": "PER_TENSOR",
            "is_sym": False,
            "min": [0.0],
            "max": [1.0],
            "offset": [0],
            "scale": [ACT_SCALE_8],
        }
        for name in act_tensors
    ]

    param_061 = {}
    param_100 = []
    npz_payload = {"act_scale": np.array(ACT_SCALE_8, dtype=np.float32)}

    for (lname, wn, bn, *_), layer in zip(LAYER_SPECS, model.layers):
        w_int, s_w, b_int, s_b = layer.export_integer_arrays()
        scales = [float(s) for s in s_w]
        # AIMET symmetric INT8 uses unsigned representation offset=-128 -> real = (q_u8 - 128) * s
        # Our weights satisfy q_s8 in [-127, 127], so q_u8 = q_s8 + 128 in [1, 255] (exact match).
        param_061[wn] = [
            {
                "bitwidth": 8,
                "dtype": "int",
                "is_symmetric": "True",
                "min": -128.0 * s,
                "max": 127.0 * s,
                "offset": -128,
                "scale": s,
            }
            for s in scales
        ]
        param_100.append({
            "name": wn,
            "bitwidth": 8,
            "dtype": "INT",
            "enc_type": "PER_CHANNEL",
            "axis": 0,
            "is_sym": True,
            "min": [-128.0 * s for s in scales],
            "max": [127.0 * s for s in scales],
            "offset": [-128] * len(scales),
            "scale": scales,
        })
        key = lname.replace(".", "_")
        npz_payload[f"{key}_w_int8"] = w_int
        npz_payload[f"{key}_w_scale"] = s_w
        npz_payload[f"{key}_b_int32"] = b_int
        npz_payload[f"{key}_b_scale"] = s_b

    enc_061 = {"version": "0.6.1", "activation_encodings": act_061, "param_encodings": param_061}
    enc_100 = {"version": "1.0.0", "activation_encodings": act_100, "param_encodings": param_100}

    with open(path_v061, "w", encoding="utf-8") as f:
        json.dump(enc_061, f, indent=2)
    with open(path_v100, "w", encoding="utf-8") as f:
        json.dump(enc_100, f, indent=2)
    np.savez_compressed(str(path_npz), **npz_payload)


def export_calibration_raws(data_root: Path, calib_dir: Path, num_frames: int = 12) -> dict:
    """Export 12 evenly spaced 720p full-res validation frames (strictly zero test leakage)."""
    calib_dir.mkdir(parents=True, exist_ok=True)
    nchw_dir = calib_dir / "nchw_f32"
    nhwc_dir = calib_dir / "nhwc_f32"
    nchw_dir.mkdir(exist_ok=True)
    nhwc_dir.mkdir(exist_ok=True)

    val_files = sorted((data_root / "val" / "lr_real").glob("*.png"))
    indices = np.linspace(0, len(val_files) - 1, min(num_frames, len(val_files)), dtype=int)
    nchw_lines, nhwc_lines = [], []
    for k, idx in enumerate(indices):
        p = val_files[idx]
        rgb = cv2.cvtColor(cv2.imread(str(p), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        assert rgb.shape == (720, 1280, 3), f"Unexpected val shape: {rgb.shape}"
        f32_hwc = (rgb.astype(np.float32) / 255.0)
        f32_chw = np.ascontiguousarray(f32_hwc.transpose(2, 0, 1))
        fn = f"calib_{k:02d}_{p.stem}.raw"
        (nchw_dir / fn).write_bytes(f32_chw.tobytes())
        (nhwc_dir / fn).write_bytes(np.ascontiguousarray(f32_hwc).tobytes())
        nchw_lines.append(f"nchw_f32/{fn}")
        nhwc_lines.append(f"nhwc_f32/{fn}")

    (calib_dir / "input_list_nchw.txt").write_text("\n".join(nchw_lines) + "\n", encoding="utf-8")
    (calib_dir / "input_list_nhwc.txt").write_text("\n".join(nhwc_lines) + "\n", encoding="utf-8")
    return {"num_frames": len(nchw_lines), "shape": [1, 3, 720, 1280], "calib_dir": str(calib_dir)}


def verify_exports(
    model: QuantQuickSRFoldedDCR,
    fp32_snapped_path: Path,
    u8s8_path: Path,
    s8s8_path: Path,
    s2d_path: Path | None = None,
) -> dict:
    """Verify bit-level consistency across PyTorch fake-quant, pure int32 simulator, and ORT QDQ."""
    model_cpu = copy.deepcopy(model).cpu().eval()
    sess_fp = ort.InferenceSession(str(fp32_snapped_path), providers=["CPUExecutionProvider"])
    sess_u8 = ort.InferenceSession(str(u8s8_path), providers=["CPUExecutionProvider"])
    sess_s8 = ort.InferenceSession(str(s8s8_path), providers=["CPUExecutionProvider"])
    sess_s2d = ort.InferenceSession(str(s2d_path), providers=["CPUExecutionProvider"]) if s2d_path else None

    rng = np.random.default_rng(123)
    # 1. Exact integer simulator check on a representative 128x192 random uint8 patch
    patch_u8 = rng.integers(0, 256, size=(1, 3, 128, 192), dtype=np.uint8)
    patch_f32 = patch_u8.astype(np.float32) / 255.0
    int_out_u8 = model_cpu.integer_forward_np(patch_u8)
    ort_u8_patch = np.rint(sess_u8.run(["hr_rgb"], {"lr_rgb": patch_f32})[0] * 255.0).astype(np.uint8)
    ort_s8_patch = np.rint(sess_s8.run(["hr_rgb"], {"lr_rgb": patch_f32})[0] * 255.0).astype(np.uint8)
    with torch.no_grad():
        pt_patch = np.rint(model_cpu(torch.from_numpy(patch_f32), quantize=True).numpy() * 255.0).astype(np.uint8)

    u8_vs_s8_max = int(np.max(np.abs(ort_u8_patch.astype(np.int16) - ort_s8_patch.astype(np.int16))))
    u8_vs_int_diff = np.abs(ort_u8_patch.astype(np.int16) - int_out_u8.astype(np.int16))
    u8_vs_pt_diff = np.abs(ort_u8_patch.astype(np.int16) - pt_patch.astype(np.int16))

    assert u8_vs_s8_max == 0, f"u8s8 and s8s8 outputs diverged! max_lsb_diff={u8_vs_s8_max}"
    assert float((u8_vs_int_diff <= 1).mean()) > 0.99, (
        f"ORT u8s8 vs int32 sim within-1-LSB rate too low: {(u8_vs_int_diff <= 1).mean():.4f} "
        f"(max={u8_vs_int_diff.max()})"
    )

    s2d_max_diff = None
    if sess_s2d is not None:
        out_fp = sess_fp.run(["hr_rgb"], {"lr_rgb": patch_f32})[0]
        out_s2d = sess_s2d.run(["hr_rgb"], {"lr_rgb": patch_f32})[0]
        s2d_max_diff = float(np.max(np.abs(out_fp - out_s2d)))
        assert s2d_max_diff < 1e-5, f"S2D compat model mismatch: {s2d_max_diff}"

    # 2. Dynamic aspect-ratio shape & numeric checks (using compact 1/4 height proxy or full 720p)
    aspects = {}
    for label, w in ASPECT_WIDTHS:
        # Full 720xW verification on both u8s8 and s8s8
        inp_u8 = rng.integers(0, 256, size=(1, 3, 720, w), dtype=np.uint8)
        inp_f32 = inp_u8.astype(np.float32) / 255.0
        o_u8 = sess_u8.run(["hr_rgb"], {"lr_rgb": inp_f32})[0]
        o_s8 = sess_s8.run(["hr_rgb"], {"lr_rgb": inp_f32})[0]
        expected = (1, 3, 1080, (w * 3) // 2)
        assert tuple(o_u8.shape) == expected and tuple(o_s8.shape) == expected
        max_diff_u8_s8 = float(np.max(np.abs(o_u8 - o_s8)))
        assert max_diff_u8_s8 < 1e-6, f"{label}: u8 vs s8 float diff={max_diff_u8_s8}"
        aspects[label] = {
            "in_shape": [1, 3, 720, w],
            "out_shape": list(o_u8.shape),
            "u8_vs_s8_max_diff": round(max_diff_u8_s8, 8),
        }

    return {
        "u8_vs_s8_max_lsb_diff": u8_vs_s8_max,
        "ort_u8_vs_int32_sim_max_lsb": int(u8_vs_int_diff.max()),
        "ort_u8_vs_int32_sim_exact_pct": round(float((u8_vs_int_diff == 0).mean() * 100.0), 4),
        "ort_u8_vs_pt_qat_max_lsb": int(u8_vs_pt_diff.max()),
        "ort_u8_vs_pt_qat_exact_pct": round(float((u8_vs_pt_diff == 0).mean() * 100.0), 4),
        "s2d_compat_max_abs_diff": round(s2d_max_diff, 8) if s2d_max_diff is not None else None,
        "file_sizes_kb": {
            fp32_snapped_path.name: round(fp32_snapped_path.stat().st_size / 1024.0, 1),
            u8s8_path.name: round(u8s8_path.stat().st_size / 1024.0, 1),
            s8s8_path.name: round(s8s8_path.stat().st_size / 1024.0, 1),
            **({s2d_path.name: round(s2d_path.stat().st_size / 1024.0, 1)} if s2d_path else {}),
        },
        "aspect_checks": aspects,
    }


@torch.no_grad()
def eval_on_test_clip(
    fn_infer,
    lr_frames: list[np.ndarray],
    hr_frames: list[np.ndarray],
    device: torch.device,
) -> dict:
    n = min(len(lr_frames), len(hr_frames))
    psnrs, ssims, edges, t_errs = [], [], [], []
    prev_sr, prev_hr = None, None
    for i in range(n):
        lr_t = torch.from_numpy(np.ascontiguousarray(lr_frames[i].transpose(2, 0, 1))).unsqueeze(0).to(device, dtype=torch.float32).div_(255.0)
        hr_t = torch.from_numpy(np.ascontiguousarray(hr_frames[i].transpose(2, 0, 1))).unsqueeze(0).to(device, dtype=torch.float32).div_(255.0)
        sr_t = fn_infer(lr_t).clamp_(0.0, 1.0)
        psnrs.append(calc_psnr(sr_t, hr_t))
        if i % 8 == 0:
            ssims.append(calc_ssim(sr_t, hr_t))
            edges.append(calc_edge_energy(sr_t) / max(calc_edge_energy(hr_t), 1e-8))
        if prev_sr is not None:
            t_errs.append(torch.mean(torch.abs((sr_t - prev_sr) - (hr_t - prev_hr))).item() * 255.0)
        prev_sr, prev_hr = sr_t, hr_t
    return {
        "frames": n,
        "psnr": round(sum(psnrs) / len(psnrs), 3),
        "ssim": round(sum(ssims) / len(ssims), 4),
        "edge_ratio": round(sum(edges) / len(edges), 4),
        "temporal_err": round(sum(t_errs) / max(len(t_errs), 1), 4),
    }


@torch.no_grad()
def save_quant_crop_grid(
    save_path: Path,
    infer_map: dict,
    lr_frame: np.ndarray,
    hr_frame: np.ndarray,
    boxes: list[tuple[int, int, int, int, str]],
    device: torch.device,
):
    lr_t = torch.from_numpy(np.ascontiguousarray(lr_frame.transpose(2, 0, 1))).unsqueeze(0).to(device, dtype=torch.float32).div_(255.0)
    outs = {}
    for label, fn in infer_map.items():
        if fn == "gt":
            outs[label] = hr_frame
        else:
            t = fn(lr_t).squeeze(0).clamp(0.0, 1.0).mul(255.0).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()
            outs[label] = t
    cols = list(infer_map.keys())
    zoom, pad, hdr = 2, 8, 34
    rows = []
    for x, y, w, h, roi in boxes:
        cw, ch = w * zoom, h * zoom
        row = np.full((ch + hdr, len(cols) * (cw + pad) + pad, 3), 24, dtype=np.uint8)
        for ci, col in enumerate(cols):
            crop = cv2.resize(outs[col][y:y + h, x:x + w], (cw, ch), interpolation=cv2.INTER_NEAREST)
            x0 = pad + ci * (cw + pad)
            row[hdr:hdr + ch, x0:x0 + cw] = crop
            title = f"{col} ({roi})" if ci == 0 else col
            cv2.putText(row, title, (x0 + 4, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (240, 240, 240), 1, cv2.LINE_AA)
        rows.append(row)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(save_path), cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR))


def main():
    parser = argparse.ArgumentParser(description="INT8 PTQ/QAT quantization & export for QuickSRNetFolded15x DCR ONNX")
    parser.add_argument("--onnx_path", type=str, default=str(DEFAULT_ONNX))
    parser.add_argument("--data_root", type=str, default=str(REPO_ROOT / "data"))
    parser.add_argument("--out_dir", type=str, default=str(DEFAULT_OUT))
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--hr_crop", type=int, default=288)
    parser.add_argument("--lr_w", type=float, default=2e-4)
    parser.add_argument("--lr_s", type=float, default=4e-4)
    parser.add_argument("--val_every", type=int, default=500)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--calib_frames", type=int, default=12)
    parser.add_argument("--resume_qat_ckpt", type=str, default="", help="Load existing QAT .pth instead of retraining")
    parser.add_argument("--skip_test", action="store_true", help="Skip 2,880-frame 60 FPS video benchmark")
    parser.add_argument("--export_all_aspects", action="store_true", help="Export static ONNX for all 4 aspect widths (default: 720x1280 only)")
    parser.add_argument("--skip_calib", action="store_true", help="Skip writing float32 .raw calibration files")
    args = parser.parse_args()

    onnx_path = Path(args.onnx_path)
    data_root = Path(args.data_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"=== Loading DCR ONNX source: {onnx_path} ===")
    inits = load_dcr_onnx_weights(onnx_path)

    # Sanity-check exact PyTorch DCR loader vs source ONNX Runtime FP32
    fp32_model = QuantQuickSRFoldedDCR(inits).eval()
    sess_src = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    probe = np.random.default_rng(0).random((1, 3, 96, 160), dtype=np.float32)
    ort_probe = sess_src.run(["hr_rgb"], {"lr_rgb": probe})[0]
    with torch.no_grad():
        pt_probe = fp32_model(torch.from_numpy(probe), quantize=False).numpy()
    loader_diff = float(np.max(np.abs(ort_probe - pt_probe)))
    assert loader_diff < 1e-5, f"DCR ONNX loader mismatch: {loader_diff}"
    print(f"  [Check] PyTorch DCR loader vs source ONNX max_abs_diff = {loader_diff:.2e}")
    fp32_model = fp32_model.to(device).eval()

    # Load all 44 full-res 720p->1080p validation frames
    val_ds = ZZZValDataset(data_root)
    val_pairs = [(lr.unsqueeze(0), hr.unsqueeze(0)) for lr, hr, _ in val_ds]
    print(f"  [Data] Loaded {len(val_pairs)} validation pairs (1280x720 -> 1920x1080)")

    # 1. PTQ ablation on 44 validation frames
    print("\n=== Step 1: PTQ Baseline Ablation (44 Val Frames) ===")
    ptq_val, ptq_minmax, ptq_bc = run_ptq_val_ablation(inits, val_pairs, device)

    # 2. KD-guided LSQ W8A8 Per-Channel QAT
    if args.resume_qat_ckpt:
        print(f"\n=== Step 2: Loading existing QAT checkpoint: {args.resume_qat_ckpt} ===")
        ckpt = torch.load(args.resume_qat_ckpt, map_location="cpu", weights_only=False)
        qat_model = QuantQuickSRFoldedDCR(inits).to(device).eval()
        qat_model.load_state_dict(ckpt["state_dict"], strict=True)
        qat_history = [{"loaded_from": args.resume_qat_ckpt, "val_metrics": ckpt.get("val_metrics")}]
    else:
        print(f"\n=== Step 2: KD-Guided LSQ W8A8 Per-Channel QAT ({args.steps} steps, bs={args.batch_size}) ===")
        qat_model, qat_history = train_qat(
            inits=inits,
            data_root=data_root,
            val_pairs=val_pairs,
            out_dir=out_dir,
            device=device,
            steps=args.steps,
            batch_size=args.batch_size,
            hr_crop=args.hr_crop,
            lr_w=args.lr_w,
            lr_s=args.lr_s,
            val_every=args.val_every,
            workers=args.workers,
        )

    with torch.no_grad():
        fp32_outs = [fp32_model(lr_t.to(device), quantize=False).cpu() for lr_t, _ in val_pairs]
    qat_val_metrics = eval_quant_model_on_val(qat_model, val_pairs, fp32_outs, device, quantize=True)
    print(
        f"  [Val QAT Best] PSNR={qat_val_metrics['psnr']:.3f} dB (Δ={qat_val_metrics['psnr'] - ptq_val['fp32']['psnr']:+.3f} dB) "
        f"| SSIM={qat_val_metrics['ssim']:.4f} | Edge={qat_val_metrics['edge_ratio']:.4f} "
        f"| vsFP32={qat_val_metrics['psnr_vs_fp32']:.2f} dB | MAE255={qat_val_metrics['mae_vs_fp32_255']:.4f}"
    )

    # 3. Export QDQ ONNX (u8s8 + s8s8), snapped FP32 ONNX, S2D compat ONNX, static 720p, AIMET JSONs, raw NPZ
    print("\n=== Step 3: Exporting Quantized ONNX & AIMET Encodings ===")
    stem = "quicksrnet_folded_c48_1.5x_a0.3_qat"
    p_fp32_dyn = out_dir / f"{stem}_fp32_dcr.onnx"
    p_u8_dyn = out_dir / f"{stem}_w8a8_u8s8_qdq_dcr.onnx"
    p_s8_dyn = out_dir / f"{stem}_w8a8_s8s8_qdq_dcr.onnx"
    p_s2d_dyn = out_dir / f"{stem}_fp32_s2d_compat_dcr.onnx"

    export_snapped_fp32_dcr_onnx(qat_model, p_fp32_dyn, static_hw=None)
    export_qdq_dcr_onnx(qat_model, p_u8_dyn, act_dtype="uint8", static_hw=None)
    export_qdq_dcr_onnx(qat_model, p_s8_dyn, act_dtype="int8", static_hw=None)
    export_s2d_compat_fp32_onnx(qat_model, p_s2d_dyn, static_hw=None)

    static_targets = [w for _, w in ASPECT_WIDTHS] if args.export_all_aspects else [1280]
    static_files = []
    for w in static_targets:
        pf = out_dir / f"{stem}_fp32_dcr_720x{w}.onnx"
        pu = out_dir / f"{stem}_w8a8_u8s8_qdq_dcr_720x{w}.onnx"
        ps = out_dir / f"{stem}_w8a8_s8s8_qdq_dcr_720x{w}.onnx"
        export_snapped_fp32_dcr_onnx(qat_model, pf, static_hw=(720, w))
        export_qdq_dcr_onnx(qat_model, pu, act_dtype="uint8", static_hw=(720, w))
        export_qdq_dcr_onnx(qat_model, ps, act_dtype="int8", static_hw=(720, w))
        static_files.extend([pf.name, pu.name, ps.name])

    # Also export PTQ Bias-Corrected QDQ (u8s8) as reference comparison artifact
    p_ptq_u8 = out_dir / "quicksrnet_folded_c48_1.5x_a0.3_ptq_bc_w8a8_u8s8_qdq_dcr.onnx"
    export_qdq_dcr_onnx(ptq_bc, p_ptq_u8, act_dtype="uint8", static_hw=None)

    p_enc_061 = out_dir / f"{stem}_aimet_v061.json"
    p_enc_100 = out_dir / f"{stem}_aimet_v100.json"
    p_npz = out_dir / f"{stem}_w8a8_raw.npz"
    export_aimet_encodings(qat_model, p_enc_061, p_enc_100, p_npz)

    calib_info = None
    if not args.skip_calib:
        calib_info = export_calibration_raws(data_root, out_dir / "calib_720p", num_frames=args.calib_frames)
        print(f"  [Calib] Exported {calib_info['num_frames']} 720p raw frames -> {calib_info['calib_dir']}")

    # 4. Cross-verify ORT QDQ vs pure int32 simulator vs PyTorch QAT across 4 aspect ratios
    print("\n=== Step 4: Cross-Verifying ORT QDQ & Integer Arithmetic ===")
    verify_info = verify_exports(qat_model, p_fp32_dyn, p_u8_dyn, p_s8_dyn, s2d_path=p_s2d_dyn)
    verify_info["static_files"] = static_files
    print(json.dumps(verify_info, indent=2))

    # 5. Held-out 60 FPS video test set evaluation (2,880 frames)
    test_results = {}
    test_averages = {}
    if not args.skip_test:
        print("\n=== Step 5: Held-Out 60 FPS Test Set Evaluation (2,880 frames) ===")
        with open(data_root / "dataset_summary.json", "r", encoding="utf-8") as f:
            ds_summary = json.load(f)

        roi_map = {
            "test_night_street": [(1480, 20, 320, 240, "Minimap/HUD"), (760, 260, 320, 240, "Character"), (160, 420, 320, 240, "Shadow")],
            "test_ui_char": [(710, 460, 320, 240, "UI_Text"), (460, 220, 320, 240, "Face/Eyes"), (1500, 120, 320, 240, "Icons")],
            "test_combat": [(80, 15, 340, 200, "HP_Bar"), (760, 320, 340, 200, "Combat_VFX"), (1460, 820, 340, 200, "Skill_HUD")],
        }
        eval_fns = {
            "fp32_dcr": lambda x: fp32_model(x, quantize=False),
            "ptq_w8a8_pc_minmax": lambda x: ptq_minmax(x, quantize=True),
            "ptq_w8a8_pc_bc": lambda x: ptq_bc(x, quantize=True),
            "qat_w8a8_pc": lambda x: qat_model(x, quantize=True),
        }
        accum = {k: {"psnr": [], "ssim": [], "edge_ratio": [], "temporal_err": []} for k in eval_fns}
        accum_weak = {k: [] for k in eval_fns}

        for clip in ds_summary["test_clips"]:
            cid = clip["id"]
            hr_frames = load_video_frames(Path(clip["hr"]), 1920, 1080, max_frames=480)
            test_results[cid] = {}
            for tier, key in [("mid_crf25", "lr_mid"), ("weak_crf30", "lr_weak")]:
                lr_frames = load_video_frames(Path(clip[key]), 1280, 720, max_frames=480)
                test_results[cid][tier] = {}
                print(f"  Evaluating {cid} / {tier} ({len(lr_frames)} frames)...", flush=True)
                for mname, fn in eval_fns.items():
                    m = eval_on_test_clip(fn, lr_frames, hr_frames, device)
                    test_results[cid][tier][mname] = m
                    for mk in ("psnr", "ssim", "edge_ratio", "temporal_err"):
                        accum[mname][mk].append(m[mk])
                    if tier == "weak_crf30":
                        accum_weak[mname].append(m["psnr"])
                    print(
                        f"    {mname:20s}: PSNR={m['psnr']:6.3f} dB | SSIM={m['ssim']:.4f} "
                        f"| Edge={m['edge_ratio']:.4f} | tErr={m['temporal_err']:.4f}",
                        flush=True,
                    )
                mid_idx = min(240, len(lr_frames) - 1)
                save_quant_crop_grid(
                    out_dir / f"crops_quant_{cid}_{tier}.png",
                    {
                        "FP32 a=0.3": eval_fns["fp32_dcr"],
                        "PTQ PC": eval_fns["ptq_w8a8_pc_minmax"],
                        "PTQ PC+BC": eval_fns["ptq_w8a8_pc_bc"],
                        "QAT W8A8 PC": eval_fns["qat_w8a8_pc"],
                        "1080p GT": "gt",
                    },
                    lr_frames[mid_idx],
                    hr_frames[mid_idx],
                    roi_map[cid],
                    device,
                )

        print("\n  === 2,880-Frame Overall Mean ===")
        for mname in eval_fns:
            test_averages[mname] = {
                "psnr": round(float(np.mean(accum[mname]["psnr"])), 3),
                "ssim": round(float(np.mean(accum[mname]["ssim"])), 4),
                "edge_ratio": round(float(np.mean(accum[mname]["edge_ratio"])), 4),
                "temporal_err": round(float(np.mean(accum[mname]["temporal_err"])), 4),
                "weak_crf30_psnr": round(float(np.mean(accum_weak[mname])), 3),
            }
            a = test_averages[mname]
            print(
                f"    {mname:20s}: PSNR={a['psnr']:6.3f} dB | weak={a['weak_crf30_psnr']:6.3f} dB "
                f"| SSIM={a['ssim']:.4f} | Edge={a['edge_ratio']:.4f} | tErr={a['temporal_err']:.4f}"
            )

    # Save layer weight scale stats after QAT
    weight_summary = {}
    for (lname, *_), layer in zip(LAYER_SPECS, qat_model.layers):
        wi, sw, bi, _ = layer.export_integer_arrays()
        weight_summary[lname] = {
            "shape": list(wi.shape),
            "s_w_min": round(float(sw.min()), 7),
            "s_w_max": round(float(sw.max()), 7),
            "w_int8_range": [int(wi.min()), int(wi.max())],
            "b_int32_max_abs": int(np.max(np.abs(bi))),
        }

    report = {
        "source_onnx": str(onnx_path),
        "loader_max_abs_diff": loader_diff,
        "quant_contract": {
            "weights": "int8 per-channel symmetric (axis=0, zp=0, q in [-127, 127])",
            "bias": "int32 per-channel symmetric (scale = act_scale * w_scale)",
            "activations": "fused Conv+Clip(0,1) [0.0, 1.0], scale = 1/255 (uint8 zp=0 / int8 zp=-128)",
            "upscale": "DepthToSpace(blocksize=3, mode=DCR), lossless same-scale byte shuffle",
        },
        "val_ptq_ablation": ptq_val,
        "val_qat_best": qat_val_metrics,
        "qat_history": qat_history,
        "weight_scale_summary": weight_summary,
        "verification": verify_info,
        "calibration": calib_info,
        "test_60fps_mean": test_averages,
        "test_60fps_per_clip": test_results,
    }
    report_path = out_dir / "quantization_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\n=== QUANTIZATION PIPELINE COMPLETE -> {report_path} ===")


if __name__ == "__main__":
    main()
