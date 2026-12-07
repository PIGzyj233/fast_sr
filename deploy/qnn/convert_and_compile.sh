#!/usr/bin/env bash
# Qualcomm QAIRT (QNN + SNPE) offline conversion & compilation script for
# QuickSRNetFolded15x QAT INT8 DCR ONNX (720p -> 1080p, 1.5x).
#
# Hardware architecture rule:
#   - SM8250 / SM8250-AC (Snapdragon 865/870, Hexagon 698 v66): uses QNN DSP backend
#     (libQnnDsp.so + libQnnDspV66Skel.so) or SNPE DSP — NOT HTP!
#   - SM8350+ (Snapdragon 888 ~ 8 Elite, Hexagon v68/v69/v73/v75/v79): uses QNN HTP
#     backend (libQnnHtp.so) with offline context binary generation.
#
# Prerequisites (Linux / WSL2 x86_64):
#   export QAIRT_ROOT=/opt/qcom/aistack/qairt/2.x.x
#   export ANDROID_NDK_ROOT=/path/to/android-ndk-r26d   # or r27
#   source "${QAIRT_ROOT}/bin/envsetup.sh"
#
# Usage examples:
#   # OnePlus 8T (SM8250, Hexagon v66 DSP) — QNN + SNPE from QDQ u8s8 ONNX:
#   ./deploy/qnn/convert_and_compile.sh --target dsp_v66 --width 1280 --sdk both --input-mode qdq
#
#   # Snapdragon 8 Gen 2 (SM8550, HTP v73) — offline serialized context binary:
#   ./deploy/qnn/convert_and_compile.sh --target htp_v73 --width 1280 --sdk qnn --input-mode qdq
#
#   # Using FP32 QAT-snapped ONNX + AIMET v0.6.1 encoding overrides (safest for older SNPE):
#   ./deploy/qnn/convert_and_compile.sh --target dsp_v66 --width 1280 --sdk snpe --input-mode aimet_v061

set -euo pipefail

TARGET="dsp_v66"
WIDTH="1280"
HEIGHT="720"
SDK="both"          # qnn | snpe | both
INPUT_MODE="qdq"    # qdq | aimet_v061 | aimet_v100 | ptq_calib
USE_S2D_COMPAT="0"  # 1 = replace Conv4x4 s2 with SpaceToDepth(2)+Conv3x3 s1
QUANT_DIR="$(cd "$(dirname "$0")/../../outputs_folded/quant" && pwd)"
OUT_BASE="$(cd "$(dirname "$0")/../../outputs_folded/deploy_qnn" 2>/dev/null || true)"
if [[ -z "${OUT_BASE}" ]]; then
  OUT_BASE="$(cd "$(dirname "$0")/../.." && pwd)/outputs_folded/deploy_qnn"
fi

while [[ $# -gt 0 ]]; do
  case "$1" in
    --target)      TARGET="$2"; shift 2 ;;
    --width)       WIDTH="$2"; shift 2 ;;
    --height)      HEIGHT="$2"; shift 2 ;;
    --sdk)         SDK="$2"; shift 2 ;;
    --input-mode)  INPUT_MODE="$2"; shift 2 ;;
    --s2d-compat)  USE_S2D_COMPAT="1"; shift 1 ;;
    --quant-dir)   QUANT_DIR="$2"; shift 2 ;;
    --out-dir)     OUT_BASE="$2"; shift 2 ;;
    -h|--help)
      sed -n '2,24p' "$0"
      exit 0 ;;
    *) echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
done

QAIRT_DIR="${QAIRT_ROOT:-${QNN_SDK_ROOT:-${SNPE_ROOT:-}}}"
if [[ -z "${QAIRT_DIR}" || ! -d "${QAIRT_DIR}" ]]; then
  echo "[ERROR] QAIRT_ROOT / QNN_SDK_ROOT is not set or does not exist." >&2
  echo "        Install Qualcomm AI Runtime SDK (Community Edition) from Qualcomm Software Center / QPM3," >&2
  echo "        then run: export QAIRT_ROOT=/path/to/qairt/<version> && source \"\$QAIRT_ROOT/bin/envsetup.sh\"" >&2
  exit 2
fi

# Map target -> (backend_kind, dsp_arch, soc_name, soc_id, vtcm_mb)
case "${TARGET}" in
  dsp_v66) BACKEND="dsp"; DSP_ARCH="v66"; SOC_NAME="sm8250"; SOC_ID="0";  VTCM_MB="0" ;;
  htp_v68) BACKEND="htp"; DSP_ARCH="v68"; SOC_NAME="sm8350"; SOC_ID="30"; VTCM_MB="4" ;;
  htp_v69) BACKEND="htp"; DSP_ARCH="v69"; SOC_NAME="sm8450"; SOC_ID="36"; VTCM_MB="8" ;;
  htp_v73) BACKEND="htp"; DSP_ARCH="v73"; SOC_NAME="sm8550"; SOC_ID="43"; VTCM_MB="8" ;;
  htp_v75) BACKEND="htp"; DSP_ARCH="v75"; SOC_NAME="sm8650"; SOC_ID="57"; VTCM_MB="8" ;;
  htp_v79) BACKEND="htp"; DSP_ARCH="v79"; SOC_NAME="sm8750"; SOC_ID="69"; VTCM_MB="8" ;;
  *) echo "[ERROR] Unsupported --target '${TARGET}'. Expected dsp_v66|htp_v68|htp_v69|htp_v73|htp_v75|htp_v79." >&2; exit 1 ;;
esac

STEM="quicksrnet_folded_c48_1.5x_a0.3_qat"
CALIB_LIST="${QUANT_DIR}/calib_720p/input_list_nchw.txt"
WORK_DIR="${OUT_BASE}/${TARGET}_${HEIGHT}x${WIDTH}_${INPUT_MODE}"
mkdir -p "${WORK_DIR}"

if [[ "${USE_S2D_COMPAT}" == "1" ]]; then
  ONNX_MODEL="${QUANT_DIR}/${STEM}_fp32_s2d_compat_dcr.onnx"
  ENC_FILE="${QUANT_DIR}/${STEM}_aimet_v061.json"
  echo "[INFO] Using SpaceToDepth(2)+Conv3x3 compatibility ONNX: ${ONNX_MODEL}"
elif [[ "${INPUT_MODE}" == "qdq" ]]; then
  # Prefer u8s8 QDQ for DSP v66 & general QNN/SNPE compatibility
  STATIC_CAND="${QUANT_DIR}/${STEM}_w8a8_u8s8_qdq_dcr_${HEIGHT}x${WIDTH}.onnx"
  ONNX_MODEL="${STATIC_CAND}"
  [[ -f "${ONNX_MODEL}" ]] || ONNX_MODEL="${QUANT_DIR}/${STEM}_w8a8_u8s8_qdq_dcr.onnx"
  ENC_FILE=""
elif [[ "${INPUT_MODE}" == "aimet_v061" ]]; then
  ONNX_MODEL="${QUANT_DIR}/${STEM}_fp32_dcr.onnx"
  ENC_FILE="${QUANT_DIR}/${STEM}_aimet_v061.json"
elif [[ "${INPUT_MODE}" == "aimet_v100" ]]; then
  ONNX_MODEL="${QUANT_DIR}/${STEM}_fp32_dcr.onnx"
  ENC_FILE="${QUANT_DIR}/${STEM}_aimet_v100.json"
elif [[ "${INPUT_MODE}" == "ptq_calib" ]]; then
  ONNX_MODEL="$(cd "${QUANT_DIR}/../onnx" && pwd)/quicksrnet_folded_c48_1.5x_a0.3_fp32_dcr.onnx"
  ENC_FILE=""
else
  echo "[ERROR] Unsupported --input-mode '${INPUT_MODE}'" >&2
  exit 1
fi

[[ -f "${ONNX_MODEL}" ]] || { echo "[ERROR] Missing ONNX file: ${ONNX_MODEL}" >&2; exit 1; }
echo "=== Target: ${TARGET} (${BACKEND^^} ${DSP_ARCH}, ${SOC_NAME}) | Shape: 1x3x${HEIGHT}x${WIDTH} | Mode: ${INPUT_MODE} ==="
echo "    ONNX: ${ONNX_MODEL}"
echo "    OUT : ${WORK_DIR}"

# Build absolute-path calibration list when needed
ABS_CALIB_LIST="${WORK_DIR}/calib_abs.txt"
if [[ -f "${CALIB_LIST}" ]]; then
  sed "s|^|${QUANT_DIR}/calib_720p/|" "${CALIB_LIST}" > "${ABS_CALIB_LIST}"
fi

# ---------------------------------------------------------------------------
# 1. QNN Pipeline (qnn-onnx-converter -> qnn-model-lib-generator -> [HTP ctx])
# ---------------------------------------------------------------------------
if [[ "${SDK}" == "qnn" || "${SDK}" == "both" ]]; then
  QNN_OUT="${WORK_DIR}/qnn"
  mkdir -p "${QNN_OUT}"
  MODEL_NAME="quicksr_c48_${HEIGHT}x${WIDTH}"
  MODEL_CPP="${QNN_OUT}/${MODEL_NAME}.cpp"
  MODEL_BIN="${QNN_OUT}/${MODEL_NAME}.bin"

  CONV_ARGS=(
    --input_network "${ONNX_MODEL}"
    --output_path "${MODEL_CPP}"
    --input_dim "lr_rgb" "1,3,${HEIGHT},${WIDTH}"
    --input_layout "lr_rgb" "NCHW"
    --out_node "hr_rgb"
    --act_bw 8
    --weight_bw 8
    --bias_bw 32
    --use_per_channel_quantization
  )

  if [[ "${INPUT_MODE}" == "qdq" ]]; then
    # QDQ ONNX already contains exact fused post-Clip u8 scales (1/255) & folded int8 weights
    CONV_ARGS+=(--preserve_io layout)
    [[ -f "${ABS_CALIB_LIST}" ]] && CONV_ARGS+=(--input_list "${ABS_CALIB_LIST}")
  elif [[ -n "${ENC_FILE}" ]]; then
    [[ -f "${ENC_FILE}" ]] || { echo "[ERROR] Missing encoding JSON: ${ENC_FILE}" >&2; exit 1; }
    CONV_ARGS+=(--quantization_overrides "${ENC_FILE}" --onnx_skip_simplification)
    [[ -f "${ABS_CALIB_LIST}" ]] && CONV_ARGS+=(--input_list "${ABS_CALIB_LIST}")
  else
    [[ -f "${ABS_CALIB_LIST}" ]] || { echo "[ERROR] Missing calibration list: ${CALIB_LIST}" >&2; exit 1; }
    CONV_ARGS+=(--input_list "${ABS_CALIB_LIST}" --param_quantizer enhanced --act_quantizer tf)
  fi

  echo "[QNN 1/3] Running qnn-onnx-converter..."
  qnn-onnx-converter "${CONV_ARGS[@]}"

  echo "[QNN 2/3] Running qnn-model-lib-generator..."
  LIB_TARGETS="aarch64-android"
  [[ "${BACKEND}" == "htp" ]] && LIB_TARGETS="aarch64-android x86_64-linux-clang"
  qnn-model-lib-generator \
    -c "${MODEL_CPP}" \
    -b "${MODEL_BIN}" \
    -o "${QNN_OUT}/model_libs" \
    -t ${LIB_TARGETS}

  if [[ "${BACKEND}" == "htp" ]]; then
    echo "[QNN 3/3] Generating offline HTP context binary (${DSP_ARCH}, soc_id=${SOC_ID}, vtcm=${VTCM_MB}MB)..."
    HTP_CFG="${QNN_OUT}/htp_backend_cfg.json"
    HTP_EXT="${QNN_OUT}/htp_ext_cfg.json"
    cat > "${HTP_CFG}" <<EOF
{
  "graphs": [
    {
      "vtcm_mb": ${VTCM_MB},
      "O": 3.0,
      "graph_names": ["${MODEL_NAME}"]
    }
  ],
  "devices": [
    {
      "soc_id": ${SOC_ID},
      "dsp_arch": "${DSP_ARCH}",
      "cores": [{"core_id": 0, "perf_profile": "burst", "rpc_control_latency": 100}]
    }
  ]
}
EOF
    cat > "${HTP_EXT}" <<EOF
{
  "backend_extensions": {
    "shared_library_path": "${QAIRT_DIR}/lib/x86_64-linux-clang/libQnnHtpNetRunExtensions.so",
    "config_file_path": "${HTP_CFG}"
  }
}
EOF
    qnn-context-binary-generator \
      --model "${QNN_OUT}/model_libs/x86_64-linux-clang/lib${MODEL_NAME}.so" \
      --backend "${QAIRT_DIR}/lib/x86_64-linux-clang/libQnnHtp.so" \
      --output_dir "${QNN_OUT}/ctx_bin" \
      --binary_file "${MODEL_NAME}_${TARGET}.serialized" \
      --config_file "${HTP_EXT}"
  else
    echo "[QNN 3/3] DSP v66 (SM8250) skips offline HTP context binary; deploy lib${MODEL_NAME}.so with libQnnDsp.so."
  fi
fi

# ---------------------------------------------------------------------------
# 2. SNPE Pipeline (snpe-onnx-to-dlc -> snpe-dlc-quant -> [HTP graph-prepare])
# ---------------------------------------------------------------------------
if [[ "${SDK}" == "snpe" || "${SDK}" == "both" ]]; then
  SNPE_OUT="${WORK_DIR}/snpe"
  mkdir -p "${SNPE_OUT}"
  DLC_FP="${SNPE_OUT}/quicksr_c48_${HEIGHT}x${WIDTH}_fp.dlc"
  DLC_Q="${SNPE_OUT}/quicksr_c48_${HEIGHT}x${WIDTH}_w8a8.dlc"

  echo "[SNPE 1/3] Running snpe-onnx-to-dlc..."
  SNPE_CONV=(
    --input_network "${ONNX_MODEL}"
    --input_dim "lr_rgb" "1,3,${HEIGHT},${WIDTH}"
    --out_node "hr_rgb"
    --output_path "${DLC_FP}"
  )
  if [[ -n "${ENC_FILE}" ]]; then
    SNPE_CONV+=(--quantization_overrides "${ENC_FILE}")
  fi
  snpe-onnx-to-dlc "${SNPE_CONV[@]}"

  echo "[SNPE 2/3] Running snpe-dlc-quant..."
  SNPE_Q=(
    --input_dlc "${DLC_FP}"
    --output_dlc "${DLC_Q}"
    --act_bitwidth 8
    --weights_bitwidth 8
    --bias_bitwidth 32
    --use_per_channel_quantization
  )
  if [[ "${INPUT_MODE}" == "qdq" || -n "${ENC_FILE}" ]]; then
    SNPE_Q+=(--override_params)
  else
    [[ -f "${ABS_CALIB_LIST}" ]] || { echo "[ERROR] Missing calibration list: ${CALIB_LIST}" >&2; exit 1; }
    SNPE_Q+=(--input_list "${ABS_CALIB_LIST}")
  fi
  snpe-dlc-quant "${SNPE_Q[@]}"

  if [[ "${BACKEND}" == "htp" ]]; then
    echo "[SNPE 3/3] Running snpe-dlc-graph-prepare for ${SOC_NAME}..."
    snpe-dlc-graph-prepare \
      --input_dlc "${DLC_Q}" \
      --output_dlc "${SNPE_OUT}/quicksr_c48_${HEIGHT}x${WIDTH}_w8a8_${SOC_NAME}_cached.dlc" \
      --htp_socs "${SOC_NAME}" \
      --optimization_level 3
  else
    echo "[SNPE 3/3] DSP v66 (SM8250) ready: ${DLC_Q} (run with snpe-net-run --use_dsp)."
  fi
fi

echo "=== Done. Artifacts saved under ${WORK_DIR} ==="
