#!/usr/bin/env bash
# MediaTek Dimensity NeuroPilot AOT compilation script (ncc-tflite -> .dla)
# for QuickSRNetFolded15x QAT Full-Integer INT8 TFLite.
#
# Equivalent Dimensity SoC Tiers (relative to 15 TOPS INT8 target, 54.21 GOPs/frame @ 720p):
#   - Tier A (>= 15 TOPS, 60 FPS target w/ C48 INT8):
#       Dimensity 9000/9000+ (APU 590, mdla5.0 / mdla3.x),
#       Dimensity 9200/9300/9400 (APU 690/790/890, mdla5.x),
#       Dimensity 8300/8350/8400 (APU 780/880, mdla5.x)
#   - Tier B (~5-8 TOPS, benchmark w/ latency fuse; prefer 30 FPS or C32 INT8 @ 60 FPS):
#       Dimensity 8100/8200 (APU 580, mdla3.0)
#   - Tier C (~4.5-5 TOPS, fallback to C24 INT8 or GPU SGSR 1.0):
#       Dimensity 1100/1200 (APU 3.0, mdla3.0)
#
# Note: For Android 15+ unified cross-vendor deployment, use the SAME .tflite directly with
# Google LiteRT `CompiledModel` NPU Accelerator (supports Dimensity 7300/8300/9000-9500).
#
# Prerequisites:
#   export NEUROPILOT_SDK=/path/to/neuropilot-sdk/neuron_sdk
#   (and Python 3.10-3.12 env with tensorflow for build_int8_tflite.py if .tflite not yet built)
#
# Usage:
#   ./deploy/mediatek/export_tflite_and_compile.sh --arch mdla5.0 --width 1280
#   ./deploy/mediatek/export_tflite_and_compile.sh --arch mdla3.0 --width 1280 --s2d-compat

set -euo pipefail

ARCH="mdla5.0"     # Check `ncc-tflite --help` in your exact NeuroPilot SDK release
WIDTH="1280"
HEIGHT="720"
S2D_FLAG=""
REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
NPZ_PATH="${REPO_ROOT}/outputs_folded/quant/quicksrnet_folded_c48_1.5x_a0.3_qat_w8a8_raw.npz"
VAL_DIR="${REPO_ROOT}/data/val/lr_real"
OUT_DIR="${REPO_ROOT}/outputs_folded/deploy_mtk"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --arch)       ARCH="$2"; shift 2 ;;
    --width)      WIDTH="$2"; shift 2 ;;
    --height)     HEIGHT="$2"; shift 2 ;;
    --s2d-compat) S2D_FLAG="--s2d-compat"; shift 1 ;;
    --out-dir)    OUT_DIR="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
done

mkdir -p "${OUT_DIR}"
TAG="quicksrnet_folded_c48_1.5x_a0.3_qat_int8_${HEIGHT}x${WIDTH}"
[[ -n "${S2D_FLAG}" ]] && TAG="${TAG}_s2d"
TFLITE_PATH="${OUT_DIR}/${TAG}.tflite"
DLA_PATH="${OUT_DIR}/${TAG}_${ARCH}.dla"

if [[ ! -f "${TFLITE_PATH}" ]]; then
  echo "[MTK 1/3] Building exact NHWC Full-Integer INT8 TFLite..."
  python3 "${REPO_ROOT}/deploy/mediatek/build_int8_tflite.py" \
    --npz "${NPZ_PATH}" \
    --val-dir "${VAL_DIR}" \
    --height "${HEIGHT}" \
    --width "${WIDTH}" \
    ${S2D_FLAG} \
    --out "${TFLITE_PATH}"
fi

if [[ -z "${NEUROPILOT_SDK:-}" || ! -x "${NEUROPILOT_SDK}/host/bin/ncc-tflite" ]]; then
  echo "[WARN] NEUROPILOT_SDK is not set or ncc-tflite not found."
  echo "       TFLite file ready for LiteRT / NeuronDelegate JIT: ${TFLITE_PATH}"
  echo "       To AOT-compile .dla, install MediaTek NeuroPilot SDK (NDA/partner portal) and rerun."
  exit 0
fi

export LD_LIBRARY_PATH="${NEUROPILOT_SDK}/host/lib:${LD_LIBRARY_PATH:-}"
NCC="${NEUROPILOT_SDK}/host/bin/ncc-tflite"

echo "[MTK 2/3] Checking operator compatibility (verify zero CPU fallback on Conv4x4 / DEPTH_TO_SPACE)..."
"${NCC}" --arch="${ARCH}" --check-target-only "${TFLITE_PATH}"

echo "[MTK 3/3] Compiling AOT .dla for ${ARCH} (pure INT8, no --relax-fp32)..."
"${NCC}" --arch="${ARCH}" "${TFLITE_PATH}" -o "${DLA_PATH}"
echo "=== Done: ${DLA_PATH} ==="
echo "Device benchmark tip: adb push ${DLA_PATH} /data/local/tmp/ && adb shell neuronrt -m /data/local/tmp/$(basename "${DLA_PATH}") -c 100 -w 10"
