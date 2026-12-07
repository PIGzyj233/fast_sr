<#
.SYNOPSIS
  Push compiled QNN / SNPE QuickSRNetFolded15x INT8 artifacts to an Android device via ADB,
  benchmark on Hexagon DSP (v66, e.g. OnePlus 8T / SM8250) or HTP (v68+, SM8350+),
  and pull back output frame for PSNR verification.

.EXAMPLE
  # OnePlus 8T (SM8250, Hexagon 698 DSP v66) — QNN DSP:
  .\deploy\qnn\run_on_device.ps1 -QairtRoot "C:\qairt\2.53.0" -Target dsp_v66 -Runtime qnn -ModelLib ".\outputs_folded\deploy_qnn\dsp_v66_720x1280_qdq\qnn\model_libs\aarch64-android\libquicksr_c48_720x1280.so"

  # Snapdragon 8 Gen 2 (SM8550, HTP v73) — QNN HTP context binary:
  .\deploy\qnn\run_on_device.ps1 -QairtRoot "C:\qairt\2.53.0" -Target htp_v73 -Runtime qnn -ContextBin ".\outputs_folded\deploy_qnn\htp_v73_720x1280_qdq\qnn\ctx_bin\quicksr_c48_720x1280_htp_v73.serialized.bin"

  # SNPE DSP (SM8250):
  .\deploy\qnn\run_on_device.ps1 -QairtRoot "C:\qairt\2.53.0" -Target dsp_v66 -Runtime snpe -DlcPath ".\outputs_folded\deploy_qnn\dsp_v66_720x1280_qdq\snpe\quicksr_c48_720x1280_w8a8.dlc"
#>

param(
  [Parameter(Mandatory = $true)][string]$QairtRoot,
  [ValidateSet("dsp_v66", "htp_v68", "htp_v69", "htp_v73", "htp_v75", "htp_v79")]
  [string]$Target = "dsp_v66",
  [ValidateSet("qnn", "snpe")]
  [string]$Runtime = "qnn",
  [string]$ModelLib = "",
  [string]$ContextBin = "",
  [string]$DlcPath = "",
  [string]$InputRaw = "",
  [int]$DurationSec = 10,
  [string]$Serial = ""
)

$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..\..")
$RemoteDir = "/data/local/tmp/fast_sr_${Runtime}_${Target}"

function Invoke-Adb {
  param([string[]]$ArgsList)
  if ($Serial) {
    & adb -s $Serial @ArgsList
  } else {
    & adb @ArgsList
  }
  if ($LASTEXITCODE -ne 0) { throw "adb failed: $($ArgsList -join ' ')" }
}

if (-not (Test-Path $QairtRoot)) {
  throw "QairtRoot not found: $QairtRoot"
}

if (-not $InputRaw) {
  $calibDir = Join-Path $RepoRoot "outputs_folded\quant\calib_720p\nchw_f32"
  $firstRaw = Get-ChildItem $calibDir -Filter "*.raw" -ErrorAction SilentlyContinue | Select-Object -First 1
  if (-not $firstRaw) { throw "No calibration .raw file found in $calibDir; pass -InputRaw explicitly." }
  $InputRaw = $firstRaw.FullName
}

$archTag = $Target.Split("_")[1]       # v66 / v68 / v73 / ...
$archUpper = $archTag.ToUpper()        # V66 / V68 / V73 / ...
$isDsp = $Target.StartsWith("dsp_")

Write-Host "=== Preparing remote dir: $RemoteDir ==="
Invoke-Adb @("shell", "mkdir -p $RemoteDir/lib $RemoteDir/dsp $RemoteDir/out")
Invoke-Adb @("push", $InputRaw, "$RemoteDir/input_0.raw")
Invoke-Adb @("shell", "echo '$RemoteDir/input_0.raw' > $RemoteDir/input_list.txt")

$armLibDir = Join-Path $QairtRoot "lib\aarch64-android"
$armBinDir = Join-Path $QairtRoot "bin\aarch64-android"
$hexLibDir = Join-Path $QairtRoot "lib\hexagon-$archTag\unsigned"

# Critical: ADSP_LIBRARY_PATH uses SEMICOLONS (;) not colons (:)
$adspPath = "$RemoteDir/dsp;/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp;/dsp"

if ($Runtime -eq "qnn") {
  Invoke-Adb @("push", (Join-Path $armBinDir "qnn-net-run"), "$RemoteDir/")
  Invoke-Adb @("shell", "chmod +x $RemoteDir/qnn-net-run")

  if ($isDsp) {
    # SM8250 Hexagon 698 DSP v66 requires unsigned PD skel + stub + libQnnDsp.so
    foreach ($f in @("libQnnDsp.so", "libQnnDsp${archUpper}Stub.so", "libQnnSystem.so")) {
      $p = Join-Path $armLibDir $f
      if (Test-Path $p) { Invoke-Adb @("push", $p, "$RemoteDir/lib/") }
    }
    $skel = Join-Path $hexLibDir "libQnnDsp${archUpper}Skel.so"
    Invoke-Adb @("push", $skel, "$RemoteDir/dsp/")
    $backendSo = "$RemoteDir/lib/libQnnDsp.so"
  } else {
    foreach ($f in @("libQnnHtp.so", "libQnnHtp${archUpper}Stub.so", "libQnnHtpPrepare.so", "libQnnSystem.so")) {
      $p = Join-Path $armLibDir $f
      if (Test-Path $p) { Invoke-Adb @("push", $p, "$RemoteDir/lib/") }
    }
    $skel = Join-Path $hexLibDir "libQnnHtp${archUpper}Skel.so"
    Invoke-Adb @("push", $skel, "$RemoteDir/dsp/")
    $backendSo = "$RemoteDir/lib/libQnnHtp.so"
  }

  if ($ContextBin -and (Test-Path $ContextBin)) {
    Invoke-Adb @("push", $ContextBin, "$RemoteDir/model.serialized.bin")
    $modelFlag = "--retrieve_context $RemoteDir/model.serialized.bin"
  } elseif ($ModelLib -and (Test-Path $ModelLib)) {
    Invoke-Adb @("push", $ModelLib, "$RemoteDir/lib/libmodel.so")
    $modelFlag = "--model $RemoteDir/lib/libmodel.so"
  } else {
    throw "Provide either -ModelLib (for DSP/online HTP) or -ContextBin (for offline HTP)."
  }

  $perfFlag = if ($isDsp) { "--perf_profile burst" } else { "--perf_profile burst" }
  $cmd = "cd $RemoteDir && LD_LIBRARY_PATH=$RemoteDir/lib ADSP_LIBRARY_PATH=`"$adspPath`" " +
         "./qnn-net-run --backend $backendSo $modelFlag --input_list input_list.txt " +
         "--output_dir out --profiling_level basic $perfFlag --duration $DurationSec"
  Write-Host "=== Running qnn-net-run ($Target, ${DurationSec}s) ==="
  Invoke-Adb @("shell", $cmd)

  $localOut = Join-Path $RepoRoot "outputs_folded\deploy_qnn\device_out_${Runtime}_${Target}"
  New-Item -ItemType Directory -Force -Path $localOut | Out-Null
  Invoke-Adb @("pull", "$RemoteDir/out", $localOut)
  Write-Host "Pulled profiling logs & output tensor to: $localOut"
  Write-Host "Inspect profile log with: qnn-profile-viewer --input_log $localOut\out\qnn-profiling-data_0.log"
} else {
  if (-not ($DlcPath -and (Test-Path $DlcPath))) { throw "Provide -DlcPath for SNPE runtime." }
  Invoke-Adb @("push", (Join-Path $armBinDir "snpe-net-run"), "$RemoteDir/")
  Invoke-Adb @("shell", "chmod +x $RemoteDir/snpe-net-run")
  Invoke-Adb @("push", (Join-Path $armLibDir "libSNPE.so"), "$RemoteDir/lib/")
  foreach ($f in @("libSnpeDsp${archUpper}Stub.so", "libSnpeHtp${archUpper}Stub.so", "libSnpeHtpPrepare.so", "libc++_shared.so")) {
    $p = Join-Path $armLibDir $f
    if (Test-Path $p) { Invoke-Adb @("push", $p, "$RemoteDir/lib/") }
  }
  $skelName = if ($isDsp) { "libSnpeDsp${archUpper}Skel.so" } else { "libSnpeHtp${archUpper}Skel.so" }
  $skel = Join-Path $hexLibDir $skelName
  if (Test-Path $skel) { Invoke-Adb @("push", $skel, "$RemoteDir/dsp/") }
  Invoke-Adb @("push", $DlcPath, "$RemoteDir/model.dlc")

  $cmd = "cd $RemoteDir && LD_LIBRARY_PATH=$RemoteDir/lib ADSP_LIBRARY_PATH=`"$adspPath`" " +
         "./snpe-net-run --container model.dlc --input_list input_list.txt --use_dsp " +
         "--perf_profile burst --profiling_level basic --duration $DurationSec --output_dir out"
  Write-Host "=== Running snpe-net-run --use_dsp ($Target, ${DurationSec}s) ==="
  Invoke-Adb @("shell", $cmd)

  $localOut = Join-Path $RepoRoot "outputs_folded\deploy_qnn\device_out_${Runtime}_${Target}"
  New-Item -ItemType Directory -Force -Path $localOut | Out-Null
  Invoke-Adb @("pull", "$RemoteDir/out", $localOut)
  Write-Host "Pulled profiling logs & output tensor to: $localOut"
  Write-Host "Inspect timing with: snpe-diagview --input_log $localOut\out\SNPEDiag_0.log"
}
