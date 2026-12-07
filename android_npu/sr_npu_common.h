#pragma once
/**
 * Cross-vendor Android NPU inference contract & SoC tier router for
 * QuickSRNetFolded15x (720p -> 1080p, 1.5x, W8A8 DCR, 54.21 GOPs @ 720x1280).
 *
 * Mirrors the minimal integration surface of android_gles/QuickSrFoldedGlEngine.java:
 *   MediaCodec (Surface/AHardwareBuffer NV12)
 *     -> GLES Pass 1 (YUV->RGB888 uint8 into shared AHardwareBuffer / ION DMA-BUF, zero glReadPixels)
 *     -> ISrNpuEngine::runAsync() (1-frame double-buffered pipeline overlapped w/ next frame decode)
 *     -> GLES Pass 2 (display textured quad from output AHardwareBuffer RGB888)
 *
 * All NPU backends share ONE mathematical quantization contract:
 *   - Input / Output RGB : [0, 1], scale = 1/255 (uint8 zp=0 on QNN/SNPE; int8 zp=-128 on MTK/LiteRT)
 *   - Weights            : int8 per-channel symmetric (axis=0, q in [-127, 127], zp=0)
 *   - Bias               : int32 (scale = (1/255) * w_scale[c])
 *   - Layout             : DCR DepthToSpace(blocksize=3)
 */

#include <cstdint>
#include <string>
#include <string_view>

struct AHardwareBuffer;

namespace fastsr {

enum class BackendKind : uint8_t {
  kNoneFallbackSgsr = 0,  // GPU SGSR 1.0 (~1.0 ms on Adreno 650)
  kQualcommQnnHtp,        // SM8350+ (Hexagon v68/v69/v73/v75/v79), offline .serialized.bin
  kQualcommQnnDsp,        // SM8250  (Hexagon v66 DSP), libQnnDsp.so + unsigned PD skel
  kQualcommSnpeDsp,       // SM8250+ legacy .dlc container (--use_dsp)
  kMediaTekLiteRtNpu,     // Dimensity 7300/8300/9000-9500 via LiteRT CompiledModel (preferred)
  kMediaTekNeuronDla,     // Dimensity AOT .dla via libneuron_adapter.so
  kNnapiLegacy,           // Android 10-14 fallback only (deprecated in Android 15 / API 35)
};

enum class ModelTier : uint8_t {
  kFallbackGpuSgsr = 0,   // < 5 TOPS or thermal/latency fuse tripped
  kFoldedC32Or30Fps,      // ~5-12 TOPS (e.g. Dimensity 8100/8200, older DSP if C48 misses 16.6ms)
  kFoldedC48At60Fps,      // >= 15 TOPS INT8 (SM8250 DSP w/ fuse, SM8350+ HTP, Dimensity 9000/8300+)
};

struct RouteDecision {
  BackendKind backend = BackendKind::kNoneFallbackSgsr;
  ModelTier tier = ModelTier::kFallbackGpuSgsr;
  const char* arch_tag = "gpu_sgsr";
  bool requires_signed_int8_io = false;  // false: uint8 [0..255]; true: int8 [-128..127] (x_u8 ^ 0x80)
};

inline RouteDecision routeSoc(std::string_view soc_model, int android_api) {
  // Qualcomm Snapdragon HTP (v68+) — SM8350, SM8450, SM8475, SM8550, SM8650, SM8750, SM8635, SM7475, SM7675
  if (soc_model.rfind("SM87", 0) == 0) return {BackendKind::kQualcommQnnHtp, ModelTier::kFoldedC48At60Fps, "htp_v79", false};
  if (soc_model.rfind("SM86", 0) == 0 || soc_model == "SM7675")
    return {BackendKind::kQualcommQnnHtp, ModelTier::kFoldedC48At60Fps, "htp_v75", false};
  if (soc_model.rfind("SM85", 0) == 0 || soc_model == "SM7475")
    return {BackendKind::kQualcommQnnHtp, ModelTier::kFoldedC48At60Fps, "htp_v73", false};
  if (soc_model.rfind("SM84", 0) == 0) return {BackendKind::kQualcommQnnHtp, ModelTier::kFoldedC48At60Fps, "htp_v69", false};
  if (soc_model.rfind("SM83", 0) == 0) return {BackendKind::kQualcommQnnHtp, ModelTier::kFoldedC48At60Fps, "htp_v68", false};

  // Qualcomm Snapdragon 865 / 870 (Hexagon 698 v66 DSP — NOT HTP!)
  if (soc_model.rfind("SM8250", 0) == 0)
    return {BackendKind::kQualcommQnnDsp, ModelTier::kFoldedC48At60Fps, "dsp_v66", false};

  // MediaTek Dimensity >= 15 TOPS INT8 (9000/9200/9300/9400 = MT6983/MT6985/MT6989/MT6991; 8300/8400 = MT6897/MT6899)
  if (soc_model == "MT6983" || soc_model == "MT6985" || soc_model == "MT6989" || soc_model == "MT6991" ||
      soc_model == "MT6897" || soc_model == "MT6899") {
    return {BackendKind::kMediaTekLiteRtNpu, ModelTier::kFoldedC48At60Fps, "mdla5.x", true};
  }
  // MediaTek Dimensity 8100 / 8200 (MT6895) — mid tier (~5-8 TOPS), fuse-guarded
  if (soc_model == "MT6895") {
    BackendKind bk = (android_api >= 35) ? BackendKind::kMediaTekNeuronDla : BackendKind::kMediaTekNeuronDla;
    return {bk, ModelTier::kFoldedC32Or30Fps, "mdla3.0", true};
  }
  // MediaTek Dimensity 1100 / 1200 (MT6891 / MT6893, ~4.5-5 TOPS) — insufficient for C48 @ 60 FPS
  if (soc_model == "MT6891" || soc_model == "MT6893") {
    return {BackendKind::kNoneFallbackSgsr, ModelTier::kFallbackGpuSgsr, "gpu_sgsr", false};
  }

  return {BackendKind::kNoneFallbackSgsr, ModelTier::kFallbackGpuSgsr, "gpu_sgsr", false};
}

/**
 * Runtime latency fuse (matches README §4.3 — NEVER use GL_EXT_disjoint_timer_query on Adreno;
 * always feed wall-clock end-to-end / EGLSync frame duration in milliseconds).
 */
class LatencyFuse {
 public:
  explicit LatencyFuse(float budget_ms = 14.5f, int window_frames = 30, int trip_count = 10)
      : budget_ms_(budget_ms), window_frames_(window_frames), trip_count_(trip_count) {}

  // Returns true once tripped -> caller should downgrade C48 -> C32 -> SGSR 1.0.
  bool recordFrameMs(float ms) {
    if (tripped_) return true;
    ++seen_;
    if (ms > budget_ms_) ++over_;
    if (seen_ >= window_frames_) {
      if (over_ >= trip_count_) tripped_ = true;
      seen_ = 0;
      over_ = 0;
    }
    return tripped_;
  }

  void reset() { seen_ = over_ = 0; tripped_ = false; }
  bool isTripped() const { return tripped_; }

 private:
  float budget_ms_;
  int window_frames_;
  int trip_count_;
  int seen_ = 0;
  int over_ = 0;
  bool tripped_ = false;
};

struct FrameSpec {
  int32_t src_w = 1280;  // Must be even: 1280 (16:9), 1560 (19.5:9), 1600 (20:9), 1680 (21:9)
  int32_t src_h = 720;   // Must be even
  int32_t dst_w() const { return (src_w * 3) / 2; }
  int32_t dst_h() const { return (src_h * 3) / 2; }
};

class ISrNpuEngine {
 public:
  virtual ~ISrNpuEngine() = default;
  virtual bool init(const std::string& model_path, const std::string& lib_dir, const FrameSpec& spec) = 0;

  // Zero-copy path: bind persistent DMA-BUF / ION AHardwareBuffer pairs (double-buffered ping-pong).
  virtual bool runZeroCopy(AHardwareBuffer* src_rgb8, AHardwareBuffer* dst_rgb8, float* out_ms) = 0;

  // Portable fallback path for offline unit testing / golden frame verification.
  virtual bool runHostBuffer(const uint8_t* src_rgb_nhwc, uint8_t* dst_rgb_nhwc, float* out_ms) = 0;

  virtual void release() = 0;
  virtual BackendKind backendKind() const = 0;
};

}  // namespace fastsr
