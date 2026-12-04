# Fast SR — Real-Time 720p → 1080p (1.5×) Cloud-Gaming Super-Resolution

面向云游戏实时视频流（低延迟无 B 帧 HEVC / AV1 / H.264 压缩域）的轻量化 1.5× 超分辨率训练、评测与端侧部署方案。

本仓库涵盖两代架构的完整训练与评测成果：
- **v1 (`QuickSRNetMedium15x`, C=32, L=5)**：严格对齐 Qualcomm AIMET Model Zoo 拓扑，全分辨率主干微调基线；
- **v2 (`QuickSRNetFolded15x`, C=48, L=5)**：入口折叠（`4×4 stride-2` 将主干压至 1/4 空间面积）+ 训练态多分支 `RepConv3x3`（部署代数折叠为单层 3×3 卷积，零额外延迟）+ Stage 1 知识蒸馏 + 零 6D Transpose 动态分辨率 ONNX（CRD / DCR 双变体）+ Android 零拷贝 GLES 3.1 FP16 Compute Shader 引擎。

> **核心结果**：在 RTX 4070 FP16 同口径下，`Folded C48 (α=0.3)` 较旧版 `Medium C32` 提速 **2.8×–3.5×**（16:9 720p 中位延迟 `8.38 ms → 2.42 ms`），特征图显存读写下降 **61%**，同时在 60 FPS 留出测试集（2,880 帧）上 **PSNR / SSIM / EdgeRatio / 时域防闪烁四项指标全面反超旧版**。

---

## 1. 仓库结构

```text
fast_sr/
├── src/
│   ├── prepare_data.py           # 从 1080p 录屏构建零泄漏 Train/Val/Test 数据集
│   ├── pack_memmap.py            # 将训练 PNG 块打包为 NVMe 连续 uint8 memmap
│   ├── degradation.py            # 一阶云游戏在线退化管道（模糊/下采样/Sinc/HEIC·AVIF·WebP·JPEG）
│   ├── dataset.py                # 混合真实编码 + 在线退化 PyTorch Dataset
│   ├── models.py                 # QuickSRNetMedium15x / QuickSRNetFolded15x / RepConv3x3 / 损失模块
│   ├── train_stage1.py           # Stage 1 Pixel Anchor 训练（支持断点续训与 KD 蒸馏）
│   ├── train_stage2.py           # Stage 2 Perceptual + U-Net SN-GAN + USM 微调（EMA）
│   ├── evaluate_and_export.py    # Stage 3 权重插值、RepConv 折叠、60FPS 视频评测与 ONNX(CRD/DCR) 导出
│   ├── export_gles_weights.py    # 导出并数值校验 Android GLES 3.1 专用 .qsr 权重包
│   ├── fsr1.py / compare_fsr1.py # AMD FSR 1.0 (EASU+RCAS) 精确对照评测
│   ├── render_individual_videos.py
│   └── metrics.py
├── android_gles/
│   └── QuickSrFoldedGlEngine.java # 零依赖 Android OpenGL ES 3.1 FP16 Compute Shader 推理参考实现
├── colab_train_l4.ipynb          # Google Colab L4 两阶段训练与自动续训 Notebook
├── weights/                      # AIMET 预训练权重（Stage 1 Medium 初始化用）
├── outputs/                      # v1 Medium C32 训练权重、ONNX 与评测报告
└── outputs_folded/               # v2 Folded C48 折叠权重、CRD/DCR ONNX、.qsr 权重包与评测报告
```

> 注：数据集 `data/`（约 25 GB）及评测生成的 `.mp4` / `.png` 媒体文件已通过 `.gitignore` 排除，不纳入 Git 仓库，可按下方说明完整复现。

---

## 2. 数据集构建方法（重点说明）

本项目针对**云游戏真实视频压缩域**（高动态 UI 文字 + 暗部块效应 + 无 B 帧低延迟编码）构建了严格零泄漏的配对数据集。完整实现见 [`src/prepare_data.py`](src/prepare_data.py)、[`src/pack_memmap.py`](src/pack_memmap.py)、[`src/degradation.py`](src/degradation.py) 和 [`src/dataset.py`](src/dataset.py)。

### 2.1 原始素材采集规范
- **分辨率与帧率**：原生 `1920×1080`，恒定帧率 `60 FPS`（CFR），BT.709 色彩空间，高码率/近无损录屏（避免源素材已有明显压缩伪影）。
- **场景覆盖**：建议录制 4 类典型游戏场景，并额外留出独立视频用于验证与测试：
  1. **白天室外/建筑纹理**（高频几何边缘、植被、光影）
  2. **密集 UI / 商店 / 背包界面**（小字号清晰文字、图标描边）
  3. **夜间暗部与街道阴影**（低照度暗部色带与块效应）
  4. **高动态战斗特效**（粒子、运动模糊、伤害数字、角色特写）

### 2.2 零泄漏划分（Train / Val / Test）
为防止同场景相邻帧泄漏导致指标虚高，按视频文件与时间隔离带严格切分：

| 划分 | 素材组织 | 采样与编码规格 | 实际产出 |
| :--- | :--- | :--- | :--- |
| **Train** | 4 段独立场景视频（累计 ~622 秒） | 按 stride `12–20` 抽帧，过滤平坦帧（`std < 12` 或 `mean < 6`）与静止重复帧（与上帧 MAE `< 3.0`）；每帧用 4 档真实 `-bf 0` 720p 编码轮转配对，再按 1.5× 严格对齐切出 `8` 个 `576×576 HR ↔ 384×384 LR` 图块 | **1,717 帧 / 13,718 对图块** |
| **Val** | 1 段全新室外视频（12s）+ 1 段战斗视频尾段（10s，与训练集间隔 `15s` 隔离带） | stride `30` 抽帧；用 `libx265 -preset medium -crf 27 bframes=0` 生成真实 720p LR | **44 对全分辨率 `1080p/720p` PNG** |
| **Test** | 3 段独立 `8s` 60 FPS 连续视频（夜景街道 / UI 角色 / 战斗特效） | 每段先生成帧对齐 `hevc_nvenc qp=10` 1080p 参考视频，再分别编码两档真实云游戏码率：`mid`（`libx265 crf=25 -bf 0`，约 `3.5–4.8 Mbps`）与 `weak`（`libx265 crf=30 -bf 0`，约 `2.0–2.6 Mbps`） | **3 场景 × 2 档压缩 × 480 帧（共 2,880 帧）** |

### 2.3 真实云游戏低延迟编码退化（4 套 `-bf 0` Profile）
训练阶段不使用单一 Bicubic 退化，而是用 `ffmpeg` 真实编码 4 套无 B 帧（`-bf 0`, GOP `120`, BT.709 TV-range）720p 视频流并逐帧解码配对：
1. `hevc_nvenc_weak`：`bilinear` 下采样 + `hevc_nvenc -preset p4 -bf 0 -rc vbr -cq 32`
2. `hevc_nvenc_mid`：`area` 下采样 + `hevc_nvenc -preset p4 -bf 0 -rc vbr -cq 26`
3. `av1_nvenc_midlow`：`bicubic` 下采样 + `av1_nvenc -preset p4 -bf 0 -rc vbr -cq 35`
4. `libx265_midlow`：`bilinear` 下采样 + `libx265 -preset superfast -crf 27 bframes=0:scenecut=0`

### 2.4 精确 1.5× 像素对齐与自动化校验
- **整除 3 的切块网格**：HR 块尺寸 `576×576`（原点 `x ∈ [0, 447, 897, 1344]`, `y ∈ [0, 504]`），对应 LR 块 `384×384`（原点 `x ∈ [0, 298, 598, 896]`, `y ∈ [0, 336]`），所有坐标均满足 `HR = 1.5 × LR` 且 LR 坐标为偶数，消除亚像素错位。
- **0 像素偏移断言**：[`prepare_data.py`](src/prepare_data.py) 中的 `verify_alignment()` 会对每路编码器在 3×3 像素偏移 `(dx, dy) ∈ {-1, 0, +1}²` 上计算 PSNR，强制断言最优对齐为 `(0, 0)`，防止编码器或色彩空间转换引入偏移。
- **训练期混合在线退化（[`src/dataset.py`](src/dataset.py) & [`src/degradation.py`](src/degradation.py)）**：
  - `70%` 概率直接从真实 `-bf 0` 编码图块切片（75% HEVC + 25% AV1）；
  - `30%` 概率对 HR 块施加在线一阶退化：轻微高斯模糊（`p=0.4, σ∈[0.2, 0.8]`）→ 1.5× 下采样（Bilinear/Area/Bicubic 随机）→ 轻微 7×7 Sinc 振铃滤波（`p=0.3`）→ 内存 `BytesIO` 有损压缩（`2% HEIC / 2% AVIF / 66% WebP / 30% JPEG`, `Q∈[35, 85]`）；
  - 混合后整体编码分布约 **53% HEVC/HEIC、18% AV1/AVIF、20% WebP、9% JPEG**；随机裁剪原点同样严格整除 3，并附带水平/垂直翻转与 90° 旋转增强。

### 2.5 数据集复现命令
1. 将原始 1080p60 录屏放入目录（在 [`src/prepare_data.py`](src/prepare_data.py) 顶部修改 `VIDEO_DIR`、`TRAIN_SOURCES`、`VAL_SOURCES`、`TEST_CLIPS` 对应你的文件名与时间区间）。
2. 运行切片与配对脚本（依赖系统已安装支持 `hevc_nvenc`/`av1_nvenc`/`libx265` 的 `ffmpeg`）：
   ```bash
   python src/prepare_data.py
   ```
   将生成如下目录：
   ```text
   data/
   ├── dataset_summary.json
   ├── train/
   │   ├── hr/         # 576x576 RGB PNG
   │   └── lr_real/    # 384x384 RGB PNG (pixel-aligned)
   ├── val/
   │   ├── hr/         # 1920x1080 RGB PNG
   │   └── lr_real/    # 1280x720 RGB PNG
   └── test/
       ├── *_hr_1080p.mp4
       ├── *_lr_720p_mid_crf25.mp4
       └── *_lr_720p_weak_crf30.mp4
   ```
3. 将松散训练 PNG 打包为 NVMe 连续 `uint8` memmap（训练读取提速 >10×，切片 `< 0.1 ms`）：
   ```bash
   python src/pack_memmap.py --data_root data --skip_if_exists
   ```

---

## 3. 模型训练与导出流程

### 环境依赖
```bash
pip install torch torchvision opencv-python-headless numpy scipy pillow pillow-heif onnx onnxruntime tqdm
```

### 两阶段训练（Folded C=48, L=5）
也可直接在 Google Colab L4 上使用 [`colab_train_l4.ipynb`](colab_train_l4.ipynb) 一键运行（支持断线自动续训）。

```bash
# Stage 1: Pixel Anchor (Charbonnier Loss + 可选 Medium 教师模型 KD 蒸馏, 80k steps)
python src/train_stage1.py \
  --arch folded --channels 48 --num_layers 5 \
  --data_root data \
  --teacher_ckpt outputs/stage1/theta_pixel_best.pth --kd_weight 0.20 \
  --out_dir outputs_folded/stage1 \
  --steps 80000 --batch_size 64 --lr 5e-4 --resume auto

# Stage 2: Perceptual (VGG19) + U-Net SN-GAN + USM 锐化微调 (EMA, 30k steps)
python src/train_stage2.py \
  --data_root data \
  --init_ckpt outputs_folded/stage1/theta_pixel_best.pth \
  --out_dir outputs_folded/stage2 \
  --steps 30000 --batch_size 24 --hr_crop 192 --lr 2e-5 --resume auto

# Stage 3: 权重线性插值 (alpha 0.0~1.0) + RepConv3x3 部署折叠 + 60FPS 评测 + 动态宽 ONNX(CRD/DCR) 导出
python src/evaluate_and_export.py

# 可选: 导出 Android OpenGL ES 3.1 专用 .qsr 二进制权重包（含 Y 轴翻转数值校验）
python src/export_gles_weights.py
```

---

## 4. 实验成果汇总

### 4.1 桌面 GPU 推理速度与架构开销对比（RTX 4070 FP16 `channels_last`）
同进程 CUDA Event 精确计时（50 warmup / 200 iters）：

| 屏幕比例（输入 → 输出） | 旧版 Medium C32 (mean / P50) | **新版 Folded C48 (mean / P50)** | 实测提速 | GMACs (旧 → 新) | FP16 卷积特征图 IO (旧 → 新) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **16:9** (`720×1280 → 1080×1920`) | `8.85 ms` / `8.38 ms` (113 FPS) | **`2.71 ms` / `2.42 ms` (370 FPS)** | **3.27×** (P50 **3.46×**) | `44.06 → 27.11` (-38.5%) | `692.1 → 270.3 MB` (**-61.0%**) |
| **19.5:9** (`720×1560 → 1080×2340`) | `11.04 ms` / `10.56 ms` (91 FPS) | **`3.43 ms` / `3.29 ms` (292 FPS)** | **3.22×** | `53.70 → 33.04` | `843.5 → 329.4 MB` |
| **20:9** (`720×1600 → 1080×2400`) | `11.00 ms` / `10.46 ms` (91 FPS) | **`3.46 ms` / `3.24 ms` (289 FPS)** | **3.18×** | `55.07 → 33.88` | `865.2 → 337.8 MB` |
| **21:9** (`720×1680 → 1080×2520`) | `11.65 ms` / `11.03 ms` (86 FPS) | **`4.19 ms` / `3.78 ms` (239 FPS)** | **2.78×** | `57.83 → 35.58` | `908.4 → 354.7 MB` |

- **ONNX 图简化**：从 `40` 个节点（含 `Reshape / Transpose / Squeeze / Unsqueeze`）精简为 **`29` 个节点**，仅剩 `Conv / Clip / Constant / DepthToSpace`（支持 16:9 / 19.5:9 / 20:9 / 21:9 动态宽度，PyTorch vs ORT 最大绝对误差 `≤ 3e-6`），同时提供面向高通 QNN/SNPE 和 TFLite GPU 的 **DCR** 变体（`465.5 KB`）。

### 4.2 60 FPS 留出测试集画质与时域稳定性（3 场景 × 2 档压缩 = 2,880 帧均值）

| 模型 | PSNR (dB) ↑ | SSIM ↑ | EdgeRatio ↑ | tErr (帧间闪烁) ↓ |
| :--- | :--- | :--- | :--- | :--- |
| Bicubic 1.5× | `29.810` | `0.8960` | `0.8474` | `3.1580` |
| FSR 1.0 (`stops=0.2`) | `29.794` | `0.8848` | `0.9308` | `3.4098` |
| FSR 1.0 + Denoise | `29.911` | `0.8907` | `0.8930` | `3.2997` |
| AIMET Pretrained | `30.318` | `0.8947` | `0.8645` | `3.2163` |
| 旧版 Medium C32 (`α=0.3`) | `31.892` | `0.9182` | `0.8665` | `2.8878` |
| **新版 Folded C48 (`α=0.0` Pixel)** | **`31.952`** | **`0.9199`** | `0.8552` | **`2.8493`** |
| **新版 Folded C48 (`α=0.3` 推荐)** | **`31.931`** | **`0.9193`** | **`0.8683`** | **`2.8645`** |
| **新版 Folded C48 (`α=0.4`)** | `31.886` | `0.9186` | **`0.8727`** | `2.8756` |

> 在弱网高压缩档（`weak_crf30`）上，`Folded C48 (α=0.3)` 较旧版优势进一步扩大至 `+0.056 dB`（`30.991` vs `30.935`），较 Bicubic 提升 `+1.81 dB`。

### 4.3 Android 真机解码 + 超分实测（OnePlus 8T / 骁龙 865 / Adreno 650）
使用 [`android_gles/QuickSrFoldedGlEngine.java`](android_gles/QuickSrFoldedGlEngine.java) 接入真实 MediaCodec 硬解 + EGL 零拷贝渲染管线（`720p60 → 1080p60`），与 SGSR 1.0 / FSR 1.0 同口径实测：

| 模式（测试流） | 实际 FPS | MediaCodec 硬解 P50 | 纹理队列 P50 | GPU Pass2 / 单帧渲染 P50 | 结论 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `1080p HEVC` 直出 | `59.86` | `5.32 ms` | `1.82 ms` | `0.00 ms` | 原生 1080p 基线 |
| `720p HEVC` 双线性 | `60.11` | `4.34 ms` | `1.82 ms` | `0.00 ms` | 720p 基线 |
| `720p HEVC` + SGSR 1.0 | `60.21` | `4.28 ms` | `1.78 ms` | `1.00 ms` | 稳 60 FPS |
| `720p HEVC` + FSR 1.0 | `60.10` | `4.36 ms` | `1.83 ms` | `3.71 ms` | 稳 60 FPS |
| `720p HEVC` + **QuickSR Folded C48 (GLES 3.1)** | **`2.94`** | `3.83 ms` | `11.07 ms` | **`351.99 ms`** *(GPU 99.98% 满载)* | 画面校验通过，但纯 GPU 不可实时 |
| `720p H.264` + **QuickSR Folded C48 (GLES 3.1)** | **`2.97`** | `4.20 ms` | `11.72 ms` | **`351.65 ms`** *(GPU 99.98% 满载)* | 与 HEVC 一致 |

**关键端侧部署结论**：
1. **硬件解码零拖累**：MediaCodec 独立 VPU 解码延迟维持在 `3.8–4.2 ms`，瓶颈完全在下游 GPU 推理。
2. **Adreno 650 GPU 物理算力上限**：`Folded C48` 为 `27.11 GMACs (54.22 GFLOPs)`，而 Adreno 650 FP16 理论峰值仅 `2.40 TFLOPS`，100% 理想利用率下理论下限也要 `22.55 ms`（> `16.67 ms`）。因此在骁龙 865 级别老旗舰上：
   - **保留画质跑 60 FPS**：必须通过 **Qualcomm QNN / SNPE INT8** 部署到 **Hexagon DSP/HTP（15 TOPS INT8，理论下限 ~3.6 ms）**，可直接基于已导出的 DCR ONNX（[`outputs_folded/onnx/quicksrnet_folded_c48_1.5x_a0.3_fp32_dcr.onnx`](outputs_folded/onnx/quicksrnet_folded_c48_1.5x_a0.3_fp32_dcr.onnx)）做 INT8 量化；
   - **走纯 GPU 通用方案**：需将模型算力压缩至 `≤ 3–5 GMACs`（如 `C=16~24, L=2~3` 或深度可分离卷积）并配合 OpenCL / TFLite GPU Winograd kernel。
3. **Adreno 驱动计时注意**：实测发现 Adreno 650 的 `GL_EXT_disjoint_timer_query` 仅计入最后的 Fragment Pass（`~3.1 ms`）而未计入 `glDispatchCompute`，接入 Compute 超分时熔断检测必须使用 `EGLSync` 或端到端渲染耗时。

---

## 5. 预训练与导出产物清单

- **Folded C48 推荐部署 ONNX（动态宽度）**：
  - DCR（端侧 QNN/SNPE/TFLite 优先）：`outputs_folded/onnx/quicksrnet_folded_c48_1.5x_a0.3_fp32_dcr.onnx`（465.5 KB）
  - CRD（通用）：`outputs_folded/onnx/quicksrnet_folded_c48_1.5x_a0.3_fp32.onnx`（465.5 KB）
  - Pure Pixel Anchor：`outputs_folded/onnx/quicksrnet_folded_c48_1.5x_pixel_fp32_dcr.onnx`
- **Android GLES 3.1 权重包**：`outputs_folded/gles/quicksrnet_folded_c48_a0.3.qsr`（476.0 KB）
- **折叠部署态 PyTorch 权重**（`α ∈ {0.0, 0.2, 0.3, 0.4, 0.5, 1.0}`）：`outputs_folded/interpolated/`
- **完整评测指标 JSON**：`outputs_folded/eval/evaluation_report.json`、`outputs/eval/evaluation_report.json`、`outputs/eval/fsr1_comparison_report.json`
