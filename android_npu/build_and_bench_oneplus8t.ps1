<#
.SYNOPSIS
  Pack QAT INT8 weights (*_qat_w8a8_raw.npz) into QSR8 binary, compile android_npu/nnapi_bench.cpp
  with Android NDK, push to connected device (e.g. OnePlus 8T / SM8250), run real hardware
  benchmarks on qti-default / qti-hta / qti-dsp / qti-gpu (or MediaTek mtk-neuron), and verify
  PSNR against the exported ONNX Runtime QDQ reference output.
#>

param(
  [string]$NdkRoot = "C:\Users\Admin\AppData\Local\Android\Sdk\ndk\27.3.13750724",
  [string]$NpzPath = "",
  [string]$ValPng = "",
  [int]$Width = 1280,
  [int]$Height = 720,
  [int]$Warmup = 5,
  [int]$Iters = 30,
  [string]$Serial = ""
)

$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
$PyExe = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$QuantDir = Join-Path $RepoRoot "outputs_folded\quant"
if (-not $NpzPath) { $NpzPath = Join-Path $QuantDir "quicksrnet_folded_c48_1.5x_a0.3_qat_w8a8_raw.npz" }
if (-not $ValPng) {
  $ValPng = (Get-ChildItem (Join-Path $RepoRoot "data\val\lr_real") -Filter "*.png" | Select-Object -First 1).FullName
}
$Qsr8Path = Join-Path $QuantDir "quicksrnet_folded_c48_1.5x_a0.3_qat_w8a8.qsr8"
$BinPath = Join-Path $QuantDir "nnapi_bench"
$InRaw = Join-Path $QuantDir "bench_in_${Height}x${Width}_rgb.bin"
$OutRaw = Join-Path $QuantDir "bench_out_${Height}x${Width}_rgb.bin"
$Remote = "/data/local/tmp/fast_sr_nnapi"

function Invoke-Adb {
  param([string[]]$ArgsList)
  if ($Serial) { & adb -s $Serial @ArgsList } else { & adb @ArgsList }
  if ($LASTEXITCODE -ne 0) { throw "adb failed: $($ArgsList -join ' ')" }
}

# 1. Pack NPZ -> QSR8 (OHWI layout for NNAPI/TFLite) + 1 uint8 NHWC input frame
& $PyExe -c "
import struct, numpy as np, cv2
d = np.load(r'$NpzPath')
specs = [
    ('conv_entry', 2, 1), ('body_0', 1, 1), ('body_2', 1, 1),
    ('body_4', 1, 1), ('body_6', 1, 1), ('body_8', 1, 1), ('conv_last', 1, 1),
]
with open(r'$Qsr8Path', 'wb') as f:
    f.write(b'QSR8')
    f.write(struct.pack('<I', len(specs)))
    for name, stride, pad in specs:
        w = d[f'{name}_w_int8']            # OIHW
        ws = d[f'{name}_w_scale'].astype(np.float32)
        b = d[f'{name}_b_int32'].astype(np.int32)
        co, ci, kh, kw = w.shape
        w_ohwi = np.ascontiguousarray(w.transpose(0, 2, 3, 1))
        f.write(struct.pack('<6I', co, ci, kh, kw, stride, pad))
        f.write(ws.tobytes())
        f.write(w_ohwi.tobytes())
        f.write(b.tobytes())
img = cv2.cvtColor(cv2.imread(r'$ValPng'), cv2.COLOR_BGR2RGB)
if img.shape[1] != $Width or img.shape[0] != ${Height}:
    img = cv2.resize(img, ($Width, $Height), interpolation=cv2.INTER_CUBIC)
open(r'$InRaw', 'wb').write(np.ascontiguousarray(img).tobytes())
print('Packed QSR8 + input frame OK')
"

# 2. Cross-compile nnapi_bench (arm64-v8a, API 29)
$clang = Join-Path $NdkRoot "toolchains\llvm\prebuilt\windows-x86_64\bin\aarch64-linux-android29-clang++.cmd"
if (-not (Test-Path $BinPath)) {
  & $clang -std=c++17 -O3 -Wall -Wextra -static-libstdc++ (Join-Path $PSScriptRoot "nnapi_bench.cpp") -lneuralnetworks -o $BinPath
  if ($LASTEXITCODE -ne 0) { throw "NDK clang++ build failed" }
}

# 3. Push & benchmark
Invoke-Adb @("shell", "mkdir -p $Remote")
Invoke-Adb @("push", $BinPath, "$Remote/nnapi_bench")
Invoke-Adb @("push", $Qsr8Path, "$Remote/model.qsr8")
Invoke-Adb @("push", $InRaw, "$Remote/in.rgb")
Invoke-Adb @("shell", "chmod +x $Remote/nnapi_bench")

foreach ($cfg in @(
  @{ dev = "qti-default"; dtype = "u8"; extra = "" },
  @{ dev = "qti-default"; dtype = "u8"; extra = "--s2d" },
  @{ dev = "qti-dsp";     dtype = "u8"; extra = "--s2d --no-d2s" },
  @{ dev = "qti-hta";     dtype = "u8"; extra = "--no-d2s" },
  @{ dev = "qti-hta";     dtype = "u8"; extra = "--no-d2s --per-tensor" },
  @{ dev = "qti-gpu";     dtype = "u8"; extra = "" }
)) {
  Write-Host "`n--- Testing device=$($cfg.dev) dtype=$($cfg.dtype) $($cfg.extra) ---"
  $cmd = "$Remote/nnapi_bench --weights $Remote/model.qsr8 --width $Width --height $Height " +
         "--warmup $Warmup --iters $Iters --device $($cfg.dev) --dtype $($cfg.dtype) $($cfg.extra) " +
         "--input $Remote/in.rgb"
  if ($cfg.dev -eq "qti-default" -and $cfg.extra -eq "") { $cmd += " --output $Remote/out.rgb" }
  & adb shell $cmd
}

# 4. Pull output frame & verify against ORT QDQ reference if created
& adb shell "test -f $Remote/out.rgb"
if ($LASTEXITCODE -eq 0) {
  Invoke-Adb @("pull", "$Remote/out.rgb", $OutRaw)
  $u8Onnx = Join-Path $QuantDir "quicksrnet_folded_c48_1.5x_a0.3_qat_w8a8_u8s8_qdq_dcr.onnx"
  & $PyExe -c "
import numpy as np, onnxruntime as ort
h, w = $Height, $Width
oh, ow = (h*3)//2, (w*3)//2
inp = np.fromfile(r'$InRaw', dtype=np.uint8).reshape(h, w, 3)
dev_out = np.fromfile(r'$OutRaw', dtype=np.uint8).reshape(oh, ow, 3)
sess = ort.InferenceSession(r'$u8Onnx', providers=['CPUExecutionProvider'])
ref = np.rint(sess.run(['hr_rgb'], {'lr_rgb': inp.transpose(2,0,1)[None].astype(np.float32)/255.0})[0][0].transpose(1,2,0)*255.0).astype(np.uint8)
diff = np.abs(dev_out.astype(np.int16) - ref.astype(np.int16))
mse = np.mean((dev_out.astype(np.float32) - ref.astype(np.float32))**2)
psnr = 10*np.log10(255.0**2 / max(mse, 1e-12))
print(f'[Verify] Device NNAPI vs ORT QDQ: PSNR={psnr:.2f} dB | MAE={diff.mean():.4f} LSB | exact={(diff==0).mean()*100:.2f}% | <=1LSB={(diff<=1).mean()*100:.2f}% | max={diff.max()} LSB')
"
}
