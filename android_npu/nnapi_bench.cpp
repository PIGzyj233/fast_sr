/**
 * Standalone Android NDK NNAPI benchmark & numerical verifier for QuickSRNetFolded15x W8A8 DCR.
 *
 * Uses built-in <android/NeuralNetworks.h> (API 29+) — ZERO external SDK required — to directly
 * probe Qualcomm SM8250 `qti-hta` / `qti-dsp` (`unnhal-acc-hta.so` / `unnhal-acc-hvx.so`),
 * `qti-gpu`, or MediaTek `mtk-neuron` / `mtk-mdla` drivers on connected Android devices.
 *
 * Weight binary format ("QSR8", packed by scripts / export helper from *_qat_w8a8_raw.npz):
 *   Header: magic[4]="QSR8", uint32 num_layers (=7)
 *   Per layer:
 *     uint32 c_out, c_in, kh, kw, stride, pad
 *     float32 w_scale[c_out]
 *     int8    w_ohwi[c_out * kh * kw * c_in]   (NHWC filter layout!)
 *     int32   b_int32[c_out]
 *
 * Usage on device:
 *   ./nnapi_bench --weights model.qsr8 --width 1280 --height 720 --iters 30 --warmup 5 \
 *                 [--device qti-dsp|qti-hta|qti-gpu|auto|list] \
 *                 [--dtype u8|s8] [--s2d] [--per-tensor] \
 *                 [--input in_rgb.bin --output out_rgb.bin]
 */

#include <android/NeuralNetworks.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <string>
#include <vector>

namespace {

struct LayerData {
  uint32_t c_out, c_in, kh, kw, stride, pad;
  std::vector<float> w_scale;
  std::vector<int8_t> w_ohwi;
  std::vector<int32_t> b_int32;
};

bool loadQsr8(const std::string& path, std::vector<LayerData>& layers) {
  std::ifstream f(path, std::ios::binary);
  if (!f) {
    std::fprintf(stderr, "Failed to open weights: %s\n", path.c_str());
    return false;
  }
  char magic[4];
  uint32_t n_layers = 0;
  f.read(magic, 4);
  f.read(reinterpret_cast<char*>(&n_layers), 4);
  if (!f || std::memcmp(magic, "QSR8", 4) != 0 || n_layers != 7) {
    std::fprintf(stderr, "Invalid QSR8 header in %s (n_layers=%u)\n", path.c_str(), n_layers);
    return false;
  }
  layers.resize(n_layers);
  for (uint32_t i = 0; i < n_layers; ++i) {
    auto& L = layers[i];
    f.read(reinterpret_cast<char*>(&L.c_out), 4);
    f.read(reinterpret_cast<char*>(&L.c_in), 4);
    f.read(reinterpret_cast<char*>(&L.kh), 4);
    f.read(reinterpret_cast<char*>(&L.kw), 4);
    f.read(reinterpret_cast<char*>(&L.stride), 4);
    f.read(reinterpret_cast<char*>(&L.pad), 4);
    L.w_scale.resize(L.c_out);
    L.w_ohwi.resize(static_cast<size_t>(L.c_out) * L.kh * L.kw * L.c_in);
    L.b_int32.resize(L.c_out);
    f.read(reinterpret_cast<char*>(L.w_scale.data()), L.w_scale.size() * sizeof(float));
    f.read(reinterpret_cast<char*>(L.w_ohwi.data()), L.w_ohwi.size());
    f.read(reinterpret_cast<char*>(L.b_int32.data()), L.b_int32.size() * sizeof(int32_t));
  }
  return static_cast<bool>(f);
}

// Convert layer 0 Conv(3->48, k=4, s=2, p=1) into exact SpaceToDepth(2, DCR) -> Conv(12->48, k=3, s=1, p=1)
LayerData convertEntryToS2D(const LayerData& src) {
  LayerData dst;
  dst.c_out = src.c_out;
  dst.c_in = 12;
  dst.kh = 3;
  dst.kw = 3;
  dst.stride = 1;
  dst.pad = 1;
  dst.w_scale = src.w_scale;
  dst.b_int32 = src.b_int32;
  dst.w_ohwi.assign(static_cast<size_t>(dst.c_out) * 3 * 3 * 12, 0);

  for (int ky = 0; ky < 4; ++ky) {
    int dy = ky - 1;
    int by = (dy < 0 ? -1 : dy / 2) + 1;
    int ry = ((dy % 2) + 2) % 2;
    for (int kx = 0; kx < 4; ++kx) {
      int dx = kx - 1;
      int bx = (dx < 0 ? -1 : dx / 2) + 1;
      int rx = ((dx % 2) + 2) % 2;
      for (int c_in = 0; c_in < 3; ++c_in) {
        int c_s2d = (ry * 2 + rx) * 3 + c_in;
        for (uint32_t o = 0; o < src.c_out; ++o) {
          size_t s_idx = ((o * 4 + ky) * 4 + kx) * 3 + c_in;
          size_t d_idx = ((o * 3 + by) * 3 + bx) * 12 + c_s2d;
          dst.w_ohwi[d_idx] = src.w_ohwi[s_idx];
        }
      }
    }
  }
  return dst;
}

const char* devTypeStr(int32_t t) {
  switch (t) {
    case ANEURALNETWORKS_DEVICE_CPU: return "CPU";
    case ANEURALNETWORKS_DEVICE_GPU: return "GPU";
    case ANEURALNETWORKS_DEVICE_ACCELERATOR: return "ACCELERATOR";
    default: return "OTHER";
  }
}

uint32_t addScalarI32(ANeuralNetworksModel* model, uint32_t& next_id, int32_t val) {
  ANeuralNetworksOperandType t{ANEURALNETWORKS_INT32, 0, nullptr, 0.0f, 0};
  ANeuralNetworksModel_addOperand(model, &t);
  uint32_t id = next_id++;
  ANeuralNetworksModel_setOperandValue(model, id, &val, sizeof(val));
  return id;
}

uint32_t addActTensor(ANeuralNetworksModel* model, uint32_t& next_id,
                      uint32_t h, uint32_t w, uint32_t c, bool signed_io) {
  uint32_t dims[4] = {1, h, w, c};
  ANeuralNetworksOperandType t{};
  t.type = signed_io ? ANEURALNETWORKS_TENSOR_QUANT8_ASYMM_SIGNED : ANEURALNETWORKS_TENSOR_QUANT8_ASYMM;
  t.dimensionCount = 4;
  t.dimensions = dims;
  t.scale = 1.0f / 255.0f;
  t.zeroPoint = signed_io ? -128 : 0;
  ANeuralNetworksModel_addOperand(model, &t);
  return next_id++;
}

void listDevices() {
  uint32_t count = 0;
  ANeuralNetworks_getDeviceCount(&count);
  std::printf("NNAPI devices found: %u\n", count);
  for (uint32_t i = 0; i < count; ++i) {
    ANeuralNetworksDevice* dev = nullptr;
    const char* name = "?";
    const char* ver = "?";
    int32_t type = 0;
    int64_t feat = 0;
    ANeuralNetworks_getDevice(i, &dev);
    ANeuralNetworksDevice_getName(dev, &name);
    ANeuralNetworksDevice_getVersion(dev, &ver);
    ANeuralNetworksDevice_getType(dev, &type);
    ANeuralNetworksDevice_getFeatureLevel(dev, &feat);
    std::printf("  [%u] name=%-24s type=%-11s api=%lld version=%s\n",
                i, name, devTypeStr(type), static_cast<long long>(feat), ver);
  }
}

}  // namespace

int main(int argc, char** argv) {
  std::string weights_path;
  std::string dev_filter = "auto";
  std::string dtype = "u8";
  std::string in_path, out_path;
  uint32_t width = 1280, height = 720;
  int warmup = 5, iters = 30;
  bool use_s2d = false;
  bool per_tensor = false;
  bool no_d2s = false;
  bool list_only = false;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--weights" && i + 1 < argc) weights_path = argv[++i];
    else if (a == "--device" && i + 1 < argc) dev_filter = argv[++i];
    else if (a == "--dtype" && i + 1 < argc) dtype = argv[++i];
    else if (a == "--width" && i + 1 < argc) width = static_cast<uint32_t>(std::atoi(argv[++i]));
    else if (a == "--height" && i + 1 < argc) height = static_cast<uint32_t>(std::atoi(argv[++i]));
    else if (a == "--warmup" && i + 1 < argc) warmup = std::atoi(argv[++i]);
    else if (a == "--iters" && i + 1 < argc) iters = std::atoi(argv[++i]);
    else if (a == "--s2d") use_s2d = true;
    else if (a == "--per-tensor") per_tensor = true;
    else if (a == "--no-d2s") no_d2s = true;
    else if (a == "--input" && i + 1 < argc) in_path = argv[++i];
    else if (a == "--output" && i + 1 < argc) out_path = argv[++i];
    else if (a == "--list") list_only = true;
  }

  listDevices();
  if (list_only || dev_filter == "list") return 0;

  if (weights_path.empty()) {
    std::fprintf(stderr, "Missing --weights <path.qsr8>\n");
    return 1;
  }

  std::vector<LayerData> layers;
  if (!loadQsr8(weights_path, layers)) return 1;
  if (use_s2d) layers[0] = convertEntryToS2D(layers[0]);

  const bool signed_io = (dtype == "s8");
  const uint32_t fh = height / 2, fw = width / 2;
  const uint32_t oh = (height * 3) / 2, ow = (width * 3) / 2;

  // Keep converted per-tensor uint8 weights alive until model finish
  std::vector<std::vector<uint8_t>> pt_u8_storage;
  std::vector<std::vector<int32_t>> pt_b_storage;

  ANeuralNetworksModel* model = nullptr;
  if (ANeuralNetworksModel_create(&model) != ANEURALNETWORKS_NO_ERROR) {
    std::fprintf(stderr, "ANeuralNetworksModel_create failed\n");
    return 2;
  }

  uint32_t next_id = 0;
  uint32_t input_id = addActTensor(model, next_id, height, width, 3, signed_io);
  uint32_t cur_id = input_id;
  std::vector<std::string> op_names;

  if (use_s2d) {
    uint32_t blk_id = addScalarI32(model, next_id, 2);
    uint32_t s2d_out = addActTensor(model, next_id, fh, fw, 12, signed_io);
    uint32_t ins[2] = {cur_id, blk_id};
    ANeuralNetworksModel_addOperation(model, ANEURALNETWORKS_SPACE_TO_DEPTH, 2, ins, 1, &s2d_out);
    op_names.push_back("SpaceToDepth(2)");
    cur_id = s2d_out;
  }

  for (size_t i = 0; i < layers.size(); ++i) {
    const auto& L = layers[i];
    uint32_t w_dims[4] = {L.c_out, L.kh, L.kw, L.c_in};
    uint32_t b_dims[1] = {L.c_out};
    uint32_t w_id = 0, b_id = 0;

    if (!per_tensor) {
      ANeuralNetworksOperandType wt{ANEURALNETWORKS_TENSOR_QUANT8_SYMM_PER_CHANNEL, 4, w_dims, 0.0f, 0};
      ANeuralNetworksModel_addOperand(model, &wt);
      w_id = next_id++;
      ANeuralNetworksSymmPerChannelQuantParams qp{0, L.c_out, L.w_scale.data()};
      ANeuralNetworksModel_setOperandSymmPerChannelQuantParams(model, w_id, &qp);
      ANeuralNetworksModel_setOperandValue(model, w_id, L.w_ohwi.data(), L.w_ohwi.size());

      ANeuralNetworksOperandType bt{ANEURALNETWORKS_TENSOR_INT32, 1, b_dims, 0.0f, 0};
      ANeuralNetworksModel_addOperand(model, &bt);
      b_id = next_id++;
      ANeuralNetworksModel_setOperandValue(model, b_id, L.b_int32.data(), L.b_int32.size() * sizeof(int32_t));
    } else {
      // Optional per-tensor probe (for legacy HW support comparison)
      float smax = *std::max_element(L.w_scale.begin(), L.w_scale.end());
      std::vector<uint8_t> wu8(L.w_ohwi.size());
      std::vector<int32_t> bi32(L.c_out);
      size_t plane = static_cast<size_t>(L.kh) * L.kw * L.c_in;
      for (uint32_t o = 0; o < L.c_out; ++o) {
        float ratio = L.w_scale[o] / smax;
        for (size_t k = 0; k < plane; ++k) {
          float q = std::nearbyint(static_cast<float>(L.w_ohwi[o * plane + k]) * ratio) + 128.0f;
          wu8[o * plane + k] = static_cast<uint8_t>(std::clamp(q, 0.0f, 255.0f));
        }
        bi32[o] = static_cast<int32_t>(std::nearbyint(static_cast<double>(L.b_int32[o]) * ratio));
      }
      pt_u8_storage.push_back(std::move(wu8));
      pt_b_storage.push_back(std::move(bi32));
      ANeuralNetworksOperandType wt{ANEURALNETWORKS_TENSOR_QUANT8_ASYMM, 4, w_dims, smax, 128};
      ANeuralNetworksModel_addOperand(model, &wt);
      w_id = next_id++;
      ANeuralNetworksModel_setOperandValue(model, w_id, pt_u8_storage.back().data(), pt_u8_storage.back().size());

      ANeuralNetworksOperandType bt{ANEURALNETWORKS_TENSOR_INT32, 1, b_dims, smax / 255.0f, 0};
      ANeuralNetworksModel_addOperand(model, &bt);
      b_id = next_id++;
      ANeuralNetworksModel_setOperandValue(model, b_id, pt_b_storage.back().data(), pt_b_storage.back().size() * sizeof(int32_t));
    }

    uint32_t p_l = addScalarI32(model, next_id, static_cast<int32_t>(L.pad));
    uint32_t p_r = addScalarI32(model, next_id, static_cast<int32_t>(L.pad));
    uint32_t p_t = addScalarI32(model, next_id, static_cast<int32_t>(L.pad));
    uint32_t p_b = addScalarI32(model, next_id, static_cast<int32_t>(L.pad));
    uint32_t s_w = addScalarI32(model, next_id, static_cast<int32_t>(L.stride));
    uint32_t s_h = addScalarI32(model, next_id, static_cast<int32_t>(L.stride));
    // Output operand quant [0, 1] (scale=1/255, zp=0 or -128) natively saturates to exact Clip(0, 1)!
    uint32_t fuse = addScalarI32(model, next_id, ANEURALNETWORKS_FUSED_NONE);
    uint32_t out_id = addActTensor(model, next_id, fh, fw, L.c_out, signed_io);

    uint32_t ins[10] = {cur_id, w_id, b_id, p_l, p_r, p_t, p_b, s_w, s_h, fuse};
    int rc = ANeuralNetworksModel_addOperation(model, ANEURALNETWORKS_CONV_2D, 10, ins, 1, &out_id);
    if (rc != ANEURALNETWORKS_NO_ERROR) {
      std::fprintf(stderr, "addOperation CONV_2D[%zu] failed: %d\n", i, rc);
      return 3;
    }
    op_names.push_back("Conv" + std::to_string(i) + "(k=" + std::to_string(L.kh) + ",s=" + std::to_string(L.stride) + ")");
    cur_id = out_id;
  }

  uint32_t output_id = cur_id;
  if (!no_d2s) {
    // DEPTH_TO_SPACE(block_size=3): natively DCR in NNAPI NHWC
    uint32_t d2s_blk = addScalarI32(model, next_id, 3);
    output_id = addActTensor(model, next_id, oh, ow, 3, signed_io);
    uint32_t d2s_ins[2] = {cur_id, d2s_blk};
    ANeuralNetworksModel_addOperation(model, ANEURALNETWORKS_DEPTH_TO_SPACE, 2, d2s_ins, 1, &output_id);
    op_names.push_back("DepthToSpace(3,DCR)");
  }

  ANeuralNetworksModel_identifyInputsAndOutputs(model, 1, &input_id, 1, &output_id);
  int rc = ANeuralNetworksModel_finish(model);
  if (rc != ANEURALNETWORKS_NO_ERROR) {
    std::fprintf(stderr, "ANeuralNetworksModel_finish failed: %d\n", rc);
    return 4;
  }

  // Probe per-device op support
  uint32_t dev_count = 0;
  ANeuralNetworks_getDeviceCount(&dev_count);
  std::vector<ANeuralNetworksDevice*> chosen;
  std::printf("\nConfig: %ux%u -> %ux%u | dtype=%s | weights=%s | entry=%s\n",
              width, height, ow, oh, dtype.c_str(),
              per_tensor ? "per-tensor" : "per-channel",
              use_s2d ? "S2D(2)+Conv3x3" : "Conv4x4_s2");
  std::printf("Per-device operator support (%zu ops):\n", op_names.size());
  for (uint32_t i = 0; i < dev_count; ++i) {
    ANeuralNetworksDevice* dev = nullptr;
    const char* name = "?";
    ANeuralNetworks_getDevice(i, &dev);
    ANeuralNetworksDevice_getName(dev, &name);
    std::vector<uint8_t> sup(op_names.size(), 0);
    ANeuralNetworksModel_getSupportedOperationsForDevices(
        model, &dev, 1, reinterpret_cast<bool*>(sup.data()));
    int ok_cnt = 0;
    std::string detail;
    for (size_t k = 0; k < op_names.size(); ++k) {
      if (sup[k]) ++ok_cnt;
      else detail += " " + op_names[k];
    }
    std::printf("  %-24s : %d/%zu supported%s%s\n",
                name, ok_cnt, op_names.size(),
                detail.empty() ? " [ALL]" : " | UNSUPPORTED:", detail.c_str());
    if (dev_filter != "auto" && std::string(name).find(dev_filter) != std::string::npos) {
      chosen.push_back(dev);
    }
  }

  ANeuralNetworksCompilation* comp = nullptr;
  auto t_comp0 = std::chrono::steady_clock::now();
  if (dev_filter == "auto") {
    rc = ANeuralNetworksCompilation_create(model, &comp);
  } else {
    if (chosen.empty()) {
      std::fprintf(stderr, "No NNAPI device matched --device %s\n", dev_filter.c_str());
      return 5;
    }
    rc = ANeuralNetworksCompilation_createForDevices(model, chosen.data(), static_cast<uint32_t>(chosen.size()), &comp);
  }
  if (rc != ANEURALNETWORKS_NO_ERROR) {
    std::fprintf(stderr, "Compilation_create failed: %d\n", rc);
    return 6;
  }
  ANeuralNetworksCompilation_setPreference(comp, ANEURALNETWORKS_PREFER_SUSTAINED_SPEED);
  rc = ANeuralNetworksCompilation_finish(comp);
  double comp_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_comp0).count();
  if (rc != ANEURALNETWORKS_NO_ERROR) {
    std::fprintf(stderr, "Compilation_finish failed for device='%s': rc=%d (after %.1f ms)\n",
                 dev_filter.c_str(), rc, comp_ms);
    ANeuralNetworksCompilation_free(comp);
    ANeuralNetworksModel_free(model);
    return 7;
  }
  std::printf("Compiled [%s] in %.1f ms\n", dev_filter.c_str(), comp_ms);

  const size_t in_bytes = static_cast<size_t>(height) * width * 3;
  const size_t out_bytes = no_d2s ? static_cast<size_t>(fh) * fw * 27 : static_cast<size_t>(oh) * ow * 3;
  std::vector<uint8_t> in_buf(in_bytes, 128);
  std::vector<uint8_t> out_buf(out_bytes, 0);

  if (!in_path.empty()) {
    std::ifstream fi(in_path, std::ios::binary);
    fi.read(reinterpret_cast<char*>(in_buf.data()), in_bytes);
    if (!fi) {
      std::fprintf(stderr, "Failed reading input raw (%zu bytes): %s\n", in_bytes, in_path.c_str());
      return 8;
    }
  } else {
    for (size_t i = 0; i < in_bytes; ++i) in_buf[i] = static_cast<uint8_t>((i * 131 + 17) & 0xFF);
  }
  if (signed_io) {
    for (auto& v : in_buf) v ^= 0x80u;  // uint8 [0..255] -> int8 [-128..127] (v - 128)
  }

  ANeuralNetworksBurst* burst = nullptr;
  ANeuralNetworksBurst_create(comp, &burst);

  auto runOnce = [&]() -> int {
    ANeuralNetworksExecution* exec = nullptr;
    int e = ANeuralNetworksExecution_create(comp, &exec);
    if (e != ANEURALNETWORKS_NO_ERROR) return e;
    ANeuralNetworksExecution_setInput(exec, 0, nullptr, in_buf.data(), in_bytes);
    ANeuralNetworksExecution_setOutput(exec, 0, nullptr, out_buf.data(), out_bytes);
    e = burst ? ANeuralNetworksExecution_burstCompute(exec, burst)
              : ANeuralNetworksExecution_compute(exec);
    ANeuralNetworksExecution_free(exec);
    return e;
  };

  for (int w_i = 0; w_i < warmup; ++w_i) {
    rc = runOnce();
    if (rc != ANEURALNETWORKS_NO_ERROR) {
      std::fprintf(stderr, "Warmup[%d] failed: rc=%d\n", w_i, rc);
      return 9;
    }
  }

  std::vector<double> times_ms;
  times_ms.reserve(iters);
  for (int it = 0; it < iters; ++it) {
    auto t0 = std::chrono::steady_clock::now();
    rc = runOnce();
    double dt = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (rc != ANEURALNETWORKS_NO_ERROR) {
      std::fprintf(stderr, "Iter[%d] failed: rc=%d\n", it, rc);
      return 10;
    }
    times_ms.push_back(dt);
  }

  std::sort(times_ms.begin(), times_ms.end());
  double mean_ms = std::accumulate(times_ms.begin(), times_ms.end(), 0.0) / times_ms.size();
  double p50_ms = times_ms[times_ms.size() / 2];
  double p90_ms = times_ms[static_cast<size_t>(times_ms.size() * 0.9)];
  std::printf("RESULT [%s] mean=%.2f ms | P50=%.2f ms | P90=%.2f ms | min=%.2f ms | FPS(P50)=%.2f\n",
              dev_filter.c_str(), mean_ms, p50_ms, p90_ms, times_ms.front(), 1000.0 / p50_ms);

  if (!out_path.empty()) {
    if (signed_io) {
      for (auto& v : out_buf) v ^= 0x80u;
    }
    std::ofstream fo(out_path, std::ios::binary);
    fo.write(reinterpret_cast<const char*>(out_buf.data()), out_bytes);
    std::printf("Wrote output RGB888 (%zu bytes) -> %s\n", out_bytes, out_path.c_str());
  }

  if (burst) ANeuralNetworksBurst_free(burst);
  ANeuralNetworksCompilation_free(comp);
  ANeuralNetworksModel_free(model);
  return 0;
}
