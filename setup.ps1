param(
    [switch]$WithWeights
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

function Require-Command([string]$Name, [string]$Help) {
    if (-not (Get-Command $Name -ErrorAction SilentlyContinue)) {
        throw "$Name chưa được cài hoặc chưa có trong PATH. $Help"
    }
}

function Invoke-Checked([string]$Label, [string]$File, [string[]]$Arguments, [string]$WorkingDirectory = $Root) {
    Write-Host "`n== $Label ==" -ForegroundColor Cyan
    Push-Location $WorkingDirectory
    try {
        & $File @Arguments
        if ($LASTEXITCODE -ne 0) {
            throw "$Label thất bại (exit code $LASTEXITCODE)."
        }
    }
    finally {
        Pop-Location
    }
}

$VsWhere = "C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe"
if (-not (Test-Path $VsWhere)) {
    throw "Không tìm thấy Visual Studio Installer. Cài VS 2022 Build Tools với workload Desktop development with C++."
}
$VsInstallOutput = & $VsWhere -latest -products "*" -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
$VsInstall = if ($VsInstallOutput) { ([string]$VsInstallOutput).Trim() } else { "" }
if (-not $VsInstall) {
    throw "Không tìm thấy MSVC C++ Build Tools. Cài VS 2022 workload Desktop development with C++."
}
$VsDevCmd = Join-Path $VsInstall "Common7\Tools\VsDevCmd.bat"
if (-not (Test-Path $VsDevCmd)) {
    throw "Không tìm thấy VsDevCmd.bat trong Visual Studio: $VsInstall"
}
$VsCommand = 'call "' + $VsDevCmd + '" -no_logo -arch=x64 -host_arch=x64 >nul && set'
$VsEnvironment = & $env:ComSpec /d /s /c $VsCommand
if ($LASTEXITCODE -ne 0) {
    throw "Không thể nạp môi trường Visual Studio C++ Build Tools."
}
foreach ($entry in $VsEnvironment) {
    $separator = $entry.IndexOf("=")
    if ($separator -gt 0) {
        $name = $entry.Substring(0, $separator)
        $value = $entry.Substring($separator + 1)
        [Environment]::SetEnvironmentVariable($name, $value, "Process")
    }
}
$env:DISTUTILS_USE_SDK = "1"

Require-Command "py" "Cài Python 3.10 64-bit và bật Python Launcher."
Require-Command "git" "Cài Git for Windows."
Require-Command "nvcc" "Cài CUDA Toolkit 12.8 và thêm nvcc vào PATH."
Require-Command "cl" "Cài VS 2022 Build Tools với workload Desktop development with C++."

& py -3.10 -c "import sys; print(sys.version)"
if ($LASTEXITCODE -ne 0) {
    throw "Cần Python 3.10 64-bit (py -3.10)."
}

$LtxRepo = Join-Path $Root "models\LTX-Video"
$TtsRepo = Join-Path $Root "models\VieNeu-TTS"
$MuseRepo = Join-Path $Root "models\MuseTalk"
$LtxEnv = Join-Path $Root ".venvs\ltx"
$TtsEnv = Join-Path $Root ".venvs\vieneu"
$MuseEnv = Join-Path $Root ".venvs\musetalk"
$WeightsEnv = Join-Path $Root ".venvs\weights"
$AppEnv = Join-Path $Root ".venv"
$LtxPython = Join-Path $LtxEnv "Scripts\python.exe"
$TtsPython = Join-Path $TtsEnv "Scripts\python.exe"
$MusePython = Join-Path $MuseEnv "Scripts\python.exe"
$WeightsPython = Join-Path $WeightsEnv "Scripts\python.exe"
$AppPython = Join-Path $AppEnv "Scripts\python.exe"
$CudaIndex = "https://download.pytorch.org/whl/cu128"
$MuseCudaIndex = "https://download.pytorch.org/whl/cu118"

New-Item -ItemType Directory -Force -Path (Join-Path $Root "models"), (Join-Path $Root ".venvs"), (Join-Path $Root "data\jobs"), (Join-Path $Root "data\huggingface") | Out-Null
$env:HF_HOME = Join-Path $Root "data\huggingface"
$env:TORCH_HOME = Join-Path $Root "data\torch"
$env:PYTHONIOENCODING = "utf-8"
New-Item -ItemType Directory -Force -Path $env:TORCH_HOME | Out-Null

if (-not (Test-Path $LtxRepo)) { Invoke-Checked "Clone LTX-Video" "git" @("clone", "--depth", "1", "https://github.com/Lightricks/LTX-Video.git", $LtxRepo) }
if (-not (Test-Path $TtsRepo)) { Invoke-Checked "Clone VieNeu-TTS" "git" @("clone", "--depth", "1", "https://github.com/pnnbao97/VieNeu-TTS.git", $TtsRepo) }
if (-not (Test-Path $MuseRepo)) { Invoke-Checked "Clone MuseTalk" "git" @("clone", "--depth", "1", "https://github.com/TMElyralab/MuseTalk.git", $MuseRepo) }

if (-not (Test-Path $AppPython)) { Invoke-Checked "Tạo môi trường ứng dụng" "py" @("-3.10", "-m", "venv", $AppEnv) }
Invoke-Checked "Cài thư viện ứng dụng local" $AppPython @("-m", "pip", "install", "--upgrade", "pip")
Invoke-Checked "Cài FastAPI và giao diện web" $AppPython @("-m", "pip", "install", "-r", (Join-Path $Root "requirements.txt"))

if (-not (Test-Path $LtxPython)) { Invoke-Checked "Tạo môi trường LTX-Video" "py" @("-3.10", "-m", "venv", $LtxEnv) }
Invoke-Checked "Nâng pip trong môi trường LTX" $LtxPython @("-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel")
Invoke-Checked "Cài PyTorch CUDA 12.8 cho LTX" $LtxPython @("-m", "pip", "install", "torch==2.8.0", "torchvision==0.23.0", "torchaudio==2.8.0", "--index-url", $CudaIndex)
Invoke-Checked "Cài LTX-Video" $LtxPython @("-m", "pip", "install", "-e", ".[inference]") $LtxRepo
Invoke-Checked "Cài Accelerate cho text encoder dung lượng lớn" $LtxPython @("-m", "pip", "install", "accelerate")
Invoke-Checked "Giữ T5 FP16 trên CPU cho GPU 8 GB" $LtxPython @((Join-Path $Root "scripts\patch_ltx_low_vram.py"))

Invoke-Checked "Chuẩn bị công cụ biên dịch Q8" $LtxPython @("-m", "pip", "install", "--upgrade", "packaging", "wheel", "ninja", "setuptools")
Invoke-Checked "Cài Q8 kernels để chạy checkpoint FP8" $LtxPython @("-m", "pip", "install", "--no-build-isolation", "git+https://github.com/Lightricks/LTX-Video-Q8-Kernels.git")
Invoke-Checked "Vá tương thích FP8Linear cho Q8 kernels" $LtxPython @((Join-Path $Root "scripts\patch_q8_fp8.py"))

if (-not (Test-Path $TtsPython)) { Invoke-Checked "Tạo môi trường VieNeu-TTS" "py" @("-3.10", "-m", "venv", $TtsEnv) }
Invoke-Checked "Nâng pip trong môi trường VieNeu" $TtsPython @("-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel")
Invoke-Checked "Cài PyTorch CUDA 12.8 cho VieNeu" $TtsPython @("-m", "pip", "install", "torch==2.8.0", "torchaudio==2.8.0", "--index-url", $CudaIndex)
Invoke-Checked "Cài Transformers theo khuyến nghị VieNeu" $TtsPython @("-m", "pip", "install", "transformers==4.57.6")
Invoke-Checked "Cài VieNeu-TTS v3 Turbo" $TtsPython @("-m", "pip", "install", "-e", ".[cuda]") $TtsRepo
Invoke-Checked "Khóa phiên bản Transformers của VieNeu" $TtsPython @("-m", "pip", "install", "transformers==4.57.6")

if (-not (Test-Path $MusePython)) { Invoke-Checked "Tạo môi trường MuseTalk" "py" @("-3.10", "-m", "venv", $MuseEnv) }
Invoke-Checked "Nâng pip trong môi trường MuseTalk" $MusePython @("-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel")
Invoke-Checked "Cài PyTorch CUDA 11.8 cho MuseTalk" $MusePython @("-m", "pip", "install", "torch==2.0.1", "torchvision==0.15.2", "torchaudio==2.0.2", "--index-url", $MuseCudaIndex)
Invoke-Checked "Cài MuseTalk" $MusePython @("-m", "pip", "install", "-r", (Join-Path $MuseRepo "requirements.txt"))
Invoke-Checked "Cài OpenMMLab cho MuseTalk" $MusePython @("-m", "pip", "install", "--no-cache-dir", "-U", "openmim")
$MimExe = Join-Path $MuseEnv "Scripts\mim.exe"
Invoke-Checked "Cài mmengine" $MimExe @("install", "mmengine")
Invoke-Checked "Cài mmcv 2.0.1" $MimExe @("install", "mmcv==2.0.1")
Invoke-Checked "Cài mmdet 3.1.0" $MimExe @("install", "mmdet==3.1.0")
Invoke-Checked "Cài mmpose 1.1.0" $MusePython @("-m", "pip", "install", "--no-build-isolation", "mmpose==1.1.0")

$SettingsPath = Join-Path $Root "settings.json"
if (-not (Test-Path $SettingsPath)) { Copy-Item (Join-Path $Root "settings.example.json") $SettingsPath }

if ($WithWeights) {
    Invoke-Checked "Tải checkpoint LTX và text encoder" $LtxPython @((Join-Path $Root "scripts\download_models.py"), "--ltx")
    Invoke-Checked "Tải checkpoint VieNeu và audio codec" $TtsPython @((Join-Path $Root "scripts\download_models.py"), "--vieneu")
    if (-not (Test-Path $WeightsPython)) { Invoke-Checked "Tạo môi trường tải checkpoint Hugging Face" "py" @("-3.10", "-m", "venv", $WeightsEnv) }
    $PreviousPath = $env:PATH
    try {
        $env:PATH = (Join-Path $WeightsEnv "Scripts") + ";" + $PreviousPath
        Invoke-Checked "Tải các trọng số MuseTalk 1.5" "cmd.exe" @("/c", "download_weights.bat") $MuseRepo
        $HfExe = Join-Path $WeightsEnv "Scripts\hf.exe"
        Invoke-Checked "Hoàn thiện config SD-VAE của MuseTalk" $HfExe @("download", "stabilityai/sd-vae-ft-mse", "config.json", "--local-dir", (Join-Path $MuseRepo "models\sd-vae"))
        Invoke-Checked "Hoàn thiện config Whisper của MuseTalk" $HfExe @("download", "openai/whisper-tiny", "config.json", "--local-dir", (Join-Path $MuseRepo "models\whisper"))
        Invoke-Checked "Hoàn thiện checkpoint face parser của MuseTalk" $HfExe @("download", "ManyOtherFunctions/face-parse-bisent", "79999_iter.pth", "--local-dir", (Join-Path $MuseRepo "models\face-parse-bisent"))
        $SfdWeights = Join-Path $MuseRepo "musetalk\utils\face_detection\detection\sfd\s3fd.pth"
        if ((Test-Path $SfdWeights) -and (Get-Item $SfdWeights).Length -lt 10000000) {
            Remove-Item -LiteralPath $SfdWeights -Force
        }
        if (-not (Test-Path $SfdWeights)) {
            Write-Host "`n== Tải checkpoint S3FD cho bộ nhận diện khuôn mặt MuseTalk ==" -ForegroundColor Cyan
            Invoke-WebRequest -Uri "https://www.adrianbulat.com/downloads/python-fan/s3fd-619a316812.pth" -OutFile $SfdWeights -UseBasicParsing
            if ((Get-Item $SfdWeights).Length -lt 10000000) {
                throw "Checkpoint S3FD tải chưa hoàn chỉnh: $SfdWeights"
            }
        }
    }
    finally {
        $env:PATH = $PreviousPath
    }
}

if (-not (Get-Command "ffmpeg" -ErrorAction SilentlyContinue) -and -not (Test-Path (Join-Path $Root "tools\ffmpeg\bin\ffmpeg.exe"))) {
    Write-Warning "Chưa tìm thấy FFmpeg. Cài FFmpeg hoặc giải nén ffmpeg.exe vào tools\ffmpeg\bin, rồi sửa ffmpeg_bin trong settings.json nếu cần."
}

Write-Host "`nCài đặt môi trường hoàn tất." -ForegroundColor Green
if (-not $WithWeights) { Write-Host "Chạy .\setup.ps1 -WithWeights để tải các trọng số lớn, hoặc để hệ thống tải LTX/VieNeu ở lần render đầu." }
Write-Host "Khởi động giao diện bằng .\run.bat (http://127.0.0.1:8765)."
