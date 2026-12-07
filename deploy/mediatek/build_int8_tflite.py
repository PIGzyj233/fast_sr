"""
Build an exact NHWC Full-Integer INT8 TFLite / LiteRT model directly from the QAT weights
exported by `src/quantize_dcr.py` (quicksrnet_folded_c48_1.5x_a0.3_qat_w8a8_raw.npz),
then verify it with the real TensorFlow Lite Interpreter.

Why direct Keras NHWC rebuild instead of raw ONNX -> TFLite translation:
  - Avoids spurious NCHW <-> NHWC Transpose wrappers around Conv / DepthToSpace.
  - Uses TFLite's native DEPTH_TO_SPACE(block_size=3), which is natively DCR in NHWC —
    matching our DCR ONNX channel order with zero channel permutation overhead!
  - Produces a clean Full-Integer INT8 (s8s8, per-channel symmetric weights,
    int8 activations with scale=1/255, zp=-128) .tflite ready for:
      1. MediaTek NeuroPilot AOT compiler (`ncc-tflite --arch=mdlaX.X -> .dla`)
      2. MediaTek TFLite Neuron Delegate (JIT)
      3. Google LiteRT unified `CompiledModel` NPU Accelerator (MediaTek + Qualcomm)

Requires TensorFlow 2.15+ (Python 3.10-3.12 environment):
  python deploy/mediatek/build_int8_tflite.py \
    --npz outputs_folded/quant/quicksrnet_folded_c48_1.5x_a0.3_qat_w8a8_raw.npz \
    --val-dir data/val/lr_real \
    --height 720 --width 1280 \
    --out outputs_folded/deploy_mtk/quicksrnet_folded_c48_1.5x_a0.3_qat_int8_720x1280.tflite
"""

import argparse
from pathlib import Path
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz", required=True, help="Path to *_qat_w8a8_raw.npz")
    parser.add_argument("--val-dir", required=True, help="Directory of 720p RGB PNGs for TFLite range calibration")
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--s2d-compat", action="store_true", help="Replace Conv4x4 s2 with SpaceToDepth(2)+Conv3x3 s1")
    parser.add_argument("--out", required=True, help="Output .tflite path")
    args = parser.parse_args()

    try:
        import tensorflow as tf
        from PIL import Image
    except ImportError as e:
        raise SystemExit(
            f"[ERROR] Missing dependency ({e}). Run this script in a Python 3.10-3.12 env with tensorflow & pillow installed."
        )

    data = np.load(args.npz)

    def get_wb(prefix: str):
        w_int = data[f"{prefix}_w_int8"].astype(np.float64)     # [C_out, C_in, kH, kW] (OIHW)
        w_s = data[f"{prefix}_w_scale"].astype(np.float64)
        b_int = data[f"{prefix}_b_int32"].astype(np.float64)
        b_s = data[f"{prefix}_b_scale"].astype(np.float64)
        w_oihw = (w_int * w_s[:, None, None, None]).astype(np.float32)
        b = (b_int * b_s).astype(np.float32)
        return w_oihw, b

    def oihw_to_hwio(w: np.ndarray) -> np.ndarray:
        return np.transpose(w, (2, 3, 1, 0)).copy()

    inp = tf.keras.Input(shape=(args.height, args.width, 3), batch_size=1, dtype=tf.float32, name="lr_rgb")
    x = inp

    w0_oihw, b0 = get_wb("conv_entry")
    if args.s2d_compat:
        # Algebraically exact rewrite: SpaceToDepth(2) [DCR in NHWC] -> Conv3x3(12->48, s=1, p=1)
        w_s2d = np.zeros((48, 12, 3, 3), dtype=np.float32)
        for ky in range(4):
            dy = ky - 1
            by, ry = (dy // 2) + 1, dy % 2
            for kx in range(4):
                dx = kx - 1
                bx, rx = (dx // 2) + 1, dx % 2
                for c_in in range(3):
                    w_s2d[:, (ry * 2 + rx) * 3 + c_in, by, bx] = w0_oihw[:, c_in, ky, kx]
        x = tf.keras.layers.Lambda(lambda t: tf.nn.space_to_depth(t, block_size=2), name="entry_s2d")(x)
        c0 = tf.keras.layers.Conv2D(48, 3, strides=1, padding="same", use_bias=True, name="conv_entry")
        x = c0(x)
        c0.set_weights([oihw_to_hwio(w_s2d), b0])
    else:
        # Exact symmetric pad=1 matching ONNX pads=[1,1,1,1] for even kernel k=4, stride=2
        # (TF padding='same' on even sizes puts pad on bottom/right only, which would shift by 0.5px!)
        x = tf.keras.layers.ZeroPadding2D(padding=((1, 1), (1, 1)), name="entry_pad")(x)
        c0 = tf.keras.layers.Conv2D(48, 4, strides=2, padding="valid", use_bias=True, name="conv_entry")
        x = c0(x)
        c0.set_weights([oihw_to_hwio(w0_oihw), b0])
    x = tf.keras.layers.ReLU(max_value=1.0, name="act_entry")(x)

    for idx in (0, 2, 4, 6, 8):
        w, b = get_wb(f"body_{idx}")
        conv = tf.keras.layers.Conv2D(48, 3, strides=1, padding="same", use_bias=True, name=f"body_{idx}")
        x = conv(x)
        conv.set_weights([oihw_to_hwio(w), b])
        x = tf.keras.layers.ReLU(max_value=1.0, name=f"act_body_{idx}")(x)

    wl, bl = get_wb("conv_last")
    cl = tf.keras.layers.Conv2D(27, 3, strides=1, padding="same", use_bias=True, name="conv_last")
    x = cl(x)
    cl.set_weights([oihw_to_hwio(wl), bl])
    x = tf.keras.layers.ReLU(max_value=1.0, name="clip_output")(x)

    # TFLite DEPTH_TO_SPACE is natively DCR in NHWC
    out = tf.keras.layers.Lambda(lambda t: tf.nn.depth_to_space(t, block_size=3), name="hr_rgb")(x)
    model = tf.keras.Model(inp, out, name="QuickSRNetFolded15x_QAT_DCR")

    val_imgs = sorted(Path(args.val_dir).glob("*.png"))
    if not val_imgs:
        raise SystemExit(f"[ERROR] No PNGs found in {args.val_dir}")
    sample_idx = np.linspace(0, len(val_imgs) - 1, min(20, len(val_imgs)), dtype=int)

    def rep_dataset():
        # Include 2 boundary frames (0.0 and 1.0) so TFLite quantizer locks exact [0.0, 1.0] -> scale=1/255, zp=-128
        yield [np.zeros((1, args.height, args.width, 3), dtype=np.float32)]
        yield [np.ones((1, args.height, args.width, 3), dtype=np.float32)]
        for i in sample_idx:
            im = Image.open(val_imgs[i]).convert("RGB").resize((args.width, args.height), Image.BICUBIC)
            arr = (np.asarray(im, dtype=np.float32) / 255.0)[None, ...]
            yield [arr]

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = rep_dataset
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    tflite_bytes = converter.convert()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(tflite_bytes)
    print(f"[OK] Saved Full-Integer INT8 TFLite ({len(tflite_bytes)/1024:.1f} KB) -> {out_path}")

    # Mandatory verification via real TFLite interpreter
    interp = tf.lite.Interpreter(model_path=str(out_path))
    interp.allocate_tensors()
    in_det = interp.get_input_details()[0]
    out_det = interp.get_output_details()[0]
    print(f"  Input : shape={in_det['shape'].tolist()} dtype={in_det['dtype']} quant={in_det['quantization']}")
    print(f"  Output: shape={out_det['shape'].tolist()} dtype={out_det['dtype']} quant={out_det['quantization']}")

    # Numeric sanity check against Keras FP32 snapped weights on 1 val frame
    im0 = Image.open(val_imgs[0]).convert("RGB").resize((args.width, args.height), Image.BICUBIC)
    x_u8 = np.asarray(im0, dtype=np.uint8)[None, ...]
    x_f32 = x_u8.astype(np.float32) / 255.0
    ref_f32 = model(x_f32, training=False).numpy()

    s_in, zp_in = in_det["quantization"]
    x_q = np.clip(np.rint(x_f32 / s_in + zp_in), -128, 127).astype(np.int8)
    interp.set_tensor(in_det["index"], x_q)
    interp.invoke()
    y_q = interp.get_tensor(out_det["index"])
    s_out, zp_out = out_det["quantization"]
    y_f32 = np.clip((y_q.astype(np.float32) - zp_out) * s_out, 0.0, 1.0)
    mse = float(np.mean((ref_f32 - y_f32) ** 2))
    psnr = 10.0 * np.log10(1.0 / max(mse, 1e-12))
    print(f"  TFLite INT8 vs Keras FP32-snapped PSNR = {psnr:.2f} dB (MAE*255 = {np.mean(np.abs(ref_f32 - y_f32))*255:.4f})")


if __name__ == "__main__":
    main()
