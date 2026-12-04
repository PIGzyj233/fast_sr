"""
Export deployed QuickSRNetFolded15x checkpoint to compact .qsr binary weight pack
tailored for zero-copy OpenGL ES 3.1 GL_RGBA16F texture-backed Compute Shaders.

Coordinate convention:
  - OpenGL textures are bottom-up (y=0 at bottom, y=H-1 at top).
  - All convolution kernels are flipped along the vertical axis (ky -> K-1-ky),
    and the 9 PixelShuffle(3) subpixel rows are flipped (sr_gl = 2 - sr_pt),
    so the GLES shader runs identically with standard bottom-up texelFetch coordinates
    and matches PyTorch top-down inference bit-for-bit (up to FP16 rounding).
"""

import argparse
import struct
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from models import QuickSRNetFolded15x, load_sr_checkpoint

MAGIC_QSR1 = 0x31525351  # "QSR1" little-endian


def pack_entry_layer(weight: np.ndarray, bias: np.ndarray) -> np.ndarray:
    """
    weight: [C, 3, 4, 4] (already flipped along ky)
    bias  : [C]
    returns float32 array of shape [C4, 49, 4] for GL_RGBA16F texture (width=49, height=C4)
      u = (ky * 4 + kx) * 3 + rgb_c  for ky in 0..3, kx in 0..3, rgb_c in 0..2
      u = 48                         for bias[4*oc4 : 4*oc4+4]
    """
    c_out, c_in, kh, kw = weight.shape
    assert c_in == 3 and kh == 4 and kw == 4 and c_out % 4 == 0
    c4 = c_out // 4
    tex = np.zeros((c4, 49, 4), dtype=np.float32)
    for oc4 in range(c4):
        for ky in range(4):
            for kx in range(4):
                for ci in range(3):
                    u = (ky * 4 + kx) * 3 + ci
                    tex[oc4, u, :] = weight[oc4 * 4 : oc4 * 4 + 4, ci, ky, kx]
        tex[oc4, 48, :] = bias[oc4 * 4 : oc4 * 4 + 4]
    return tex


def pack_3x3_layer(weight: np.ndarray, bias: np.ndarray) -> np.ndarray:
    """
    weight: [out_c, in_c, 3, 3] (already flipped along ky, out_c % 4 == 0, in_c % 4 == 0)
    bias  : [out_c]
    returns float32 array of shape [out_c4, in_c4 * 36 + 1, 4] for GL_RGBA16F texture
      u = (ic4 * 9 + ky * 3 + kx) * 4 + ci  -> vec4(W[4*oc4..+3, 4*ic4+ci, ky, kx])
      u = in_c4 * 36                        -> bias[4*oc4..+3]
    """
    out_c, in_c, kh, kw = weight.shape
    assert kh == 3 and kw == 3 and out_c % 4 == 0 and in_c % 4 == 0
    out_c4 = out_c // 4
    in_c4 = in_c // 4
    width = in_c4 * 36 + 1
    tex = np.zeros((out_c4, width, 4), dtype=np.float32)
    for oc4 in range(out_c4):
        for ic4 in range(in_c4):
            for ky in range(3):
                for kx in range(3):
                    k = ky * 3 + kx
                    base_u = (ic4 * 9 + k) * 4
                    for ci in range(4):
                        tex[oc4, base_u + ci, :] = weight[oc4 * 4 : oc4 * 4 + 4, ic4 * 4 + ci, ky, kx]
        tex[oc4, in_c4 * 36, :] = bias[oc4 * 4 : oc4 * 4 + 4]
    return tex


def simulate_gles_forward(img_topdown_nchw: np.ndarray, entry_tex, body_texs, last_tex, use_fp16: bool = False) -> np.ndarray:
    """Exact NumPy simulation of the bottom-up GLES 3.1 shaders to verify packing & Y-flip math."""
    dtype = np.float16 if use_fp16 else np.float32
    # Convert PyTorch top-down [1, 3, H, W] to GL bottom-up [H, W, 3]
    src_gl = np.flip(img_topdown_nchw[0].transpose(1, 2, 0), axis=0).astype(dtype)
    h, w, _ = src_gl.shape
    fh, fw = h // 2, w // 2
    c4 = entry_tex.shape[0]

    # Entry pass: 4x4 stride 2 pad 1
    e_tex = entry_tex.astype(dtype)
    feat = np.zeros((fh, fw, c4, 4), dtype=dtype)
    for oc4 in range(c4):
        acc = np.broadcast_to(e_tex[oc4, 48, :], (fh, fw, 4)).astype(dtype).copy()
        for ky in range(4):
            for kx in range(4):
                # iy = 2*oy - 1 + ky, ix = 2*ox - 1 + kx
                ys = 2 * np.arange(fh) - 1 + ky
                xs = 2 * np.arange(fw) - 1 + kx
                vy = (ys >= 0) & (ys < h)
                vx = (xs >= 0) & (xs < w)
                ys_c = np.clip(ys, 0, h - 1)
                xs_c = np.clip(xs, 0, w - 1)
                patch = src_gl[np.ix_(ys_c, xs_c)]  # [fh, fw, 3]
                mask = (vy[:, None] & vx[None, :])[:, :, None].astype(dtype)
                patch = patch * mask
                base_u = (ky * 4 + kx) * 3
                acc = acc + patch[:, :, 0:1] * e_tex[oc4, base_u + 0, :]
                acc = acc + patch[:, :, 1:2] * e_tex[oc4, base_u + 1, :]
                acc = acc + patch[:, :, 2:3] * e_tex[oc4, base_u + 2, :]
        feat[:, :, oc4, :] = np.clip(acc, dtype(0.0), dtype(1.0))

    def run_3x3(inp, w_tex_raw):
        w_tex = w_tex_raw.astype(dtype)
        out_c4 = w_tex.shape[0]
        in_c4 = inp.shape[2]
        out = np.zeros((fh, fw, out_c4, 4), dtype=dtype)
        padded = np.pad(inp, ((1, 1), (1, 1), (0, 0), (0, 0)), mode="constant", constant_values=0)
        for oc4 in range(out_c4):
            acc = np.broadcast_to(w_tex[oc4, in_c4 * 36, :], (fh, fw, 4)).astype(dtype).copy()
            for ic4 in range(in_c4):
                for ky in range(3):
                    for kx in range(3):
                        sub_in = padded[ky : ky + fh, kx : kx + fw, ic4, :]  # [fh, fw, 4]
                        base_u = (ic4 * 9 + ky * 3 + kx) * 4
                        wmat = w_tex[oc4, base_u : base_u + 4, :]  # [4(ci), 4(co)]
                        acc = acc + np.einsum("hwc,cd->hwd", sub_in.astype(np.float32), wmat.astype(np.float32)).astype(dtype)
            out[:, :, oc4, :] = np.clip(acc, dtype(0.0), dtype(1.0))
        return out

    for bt in body_texs:
        feat = run_3x3(feat, bt)
    last_feat = run_3x3(feat, last_tex)  # [fh, fw, 9, 4]

    # PixelShuffle(3) in GL bottom-up coords: slice = (y % 3) * 3 + (x % 3)
    out_gl = np.zeros((fh * 3, fw * 3, 3), dtype=np.float32)
    for sy in range(3):
        for sx in range(3):
            out_gl[sy::3, sx::3, :] = last_feat[:, :, sy * 3 + sx, :3].astype(np.float32)

    # Flip back to top-down [1, 3, 1.5H, 1.5W]
    out_td = np.flip(out_gl, axis=0).transpose(2, 0, 1)[None, ...]
    return out_td


def export_checkpoint(ckpt_path: Path, out_path: Path, verify: bool = True) -> None:
    model, meta = load_sr_checkpoint(str(ckpt_path))
    assert isinstance(model, QuickSRNetFolded15x), f"Expected QuickSRNetFolded15x, got {type(model)}"
    if hasattr(model, "collapse_for_deploy"):
        model = model.collapse_for_deploy()
    model = model.cpu().float().eval()

    c = model.num_channels
    num_layers = model.num_intermediate_layers

    # 1. conv_entry: [C, 3, 4, 4] -> flip ky
    w_entry = torch.flip(model.conv_entry.weight.detach(), dims=[2]).numpy()
    b_entry = model.conv_entry.bias.detach().numpy()
    entry_tex = pack_entry_layer(w_entry, b_entry)

    # 2. body[0..L-1]: each RepConv3x3(deploy=True).reparam_conv [C, C, 3, 3] -> flip ky
    body_texs = []
    for mod in model.body:
        if hasattr(mod, "reparam_conv"):
            w = torch.flip(mod.reparam_conv.weight.detach(), dims=[2]).numpy()
            b = mod.reparam_conv.bias.detach().numpy()
            body_texs.append(pack_3x3_layer(w, b))
    assert len(body_texs) == num_layers, f"Expected {num_layers} body convs, found {len(body_texs)}"

    # 3. conv_last: [27, C, 3, 3] (PyTorch CRD: c_rgb*9 + sr_pt*3 + sc)
    #    Reorder into 9 subpixel vec4s (36 channels) for GL bottom-up:
    #    slice = sr_gl * 3 + sc, where sr_gl = 2 - sr_pt; channels 0,1,2 = R,G,B, channel 3 = 0
    w_last_pt = torch.flip(model.conv_last.weight.detach(), dims=[2]).numpy()  # [27, C, 3, 3]
    b_last_pt = model.conv_last.bias.detach().numpy()  # [27]
    w_last_gl = np.zeros((36, c, 3, 3), dtype=np.float32)
    b_last_gl = np.zeros((36,), dtype=np.float32)
    for sr_gl in range(3):
        sr_pt = 2 - sr_gl
        for sc in range(3):
            slice_idx = sr_gl * 3 + sc
            for rgb in range(3):
                pt_idx = rgb * 9 + sr_pt * 3 + sc
                w_last_gl[slice_idx * 4 + rgb] = w_last_pt[pt_idx]
                b_last_gl[slice_idx * 4 + rgb] = b_last_pt[pt_idx]
    last_tex = pack_3x3_layer(w_last_gl, b_last_gl)

    if verify:
        torch.manual_seed(42)
        test_in = torch.rand(1, 3, 36, 48, dtype=torch.float32)
        with torch.no_grad():
            pt_out = model(test_in).numpy()
        gl_fp32 = simulate_gles_forward(test_in.numpy(), entry_tex, body_texs, last_tex, use_fp16=False)
        gl_fp16 = simulate_gles_forward(test_in.numpy(), entry_tex, body_texs, last_tex, use_fp16=True)
        diff32 = float(np.max(np.abs(pt_out - gl_fp32)))
        diff16 = float(np.max(np.abs(pt_out - gl_fp16)))
        mae16 = float(np.mean(np.abs(pt_out - gl_fp16)))
        print(f"[Verify] PyTorch vs GLES-sim FP32 max_abs_diff={diff32:.2e} | FP16 max={diff16:.4f}, mae={mae16:.5f}")
        assert diff32 < 1e-5, f"FP32 mismatch too large: {diff32}"
        assert mae16 < 2e-3, f"FP16 MAE too large: {mae16}"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(struct.pack("<4I", MAGIC_QSR1, c, num_layers, 0))
        f.write(entry_tex.astype("<f4").tobytes())
        for bt in body_texs:
            f.write(bt.astype("<f4").tobytes())
        f.write(last_tex.astype("<f4").tobytes())

    size_kb = out_path.stat().st_size / 1024.0
    print(f"[Exported] {out_path} ({size_kb:.1f} KB, C={c}, L={num_layers})")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, default=r"e:\ai-services\fast_sr\outputs_folded\interpolated\quicksrnet_folded_c48_alpha_0.3.pth")
    parser.add_argument("--out", type=str, default=r"e:\ai-services\fast_sr\outputs_folded\gles\quicksrnet_folded_c48_a0.3.qsr")
    args = parser.parse_args()
    export_checkpoint(Path(args.ckpt), Path(args.out), verify=True)


if __name__ == "__main__":
    main()
