param(
    [switch]$SkipNpmInstall,
    [string]$PythonExe = $env:BACKEND_PYTHON,
    [string]$QwenModelSource = $env:QWEN_ASR_MODEL_PATH,
    [string]$WhisperModelSource = $env:TRANSCRIPTION_MODEL_PATH
)

$ErrorActionPreference = "Stop"

$ProjectRoot = Resolve-Path (Join-Path $PSScriptRoot "..\..")
$FrontendDir = Join-Path $ProjectRoot "frontend"
$DesktopDir = Join-Path $ProjectRoot "desktop"
$SpecPath = Join-Path $ProjectRoot "packaging\windows\backend-server.spec"
$PythonCandidates = @(
    (Join-Path $ProjectRoot ".venv\Scripts\python.exe"),
    (Join-Path $ProjectRoot "venv\Scripts\python.exe")
)
if (-not $PythonExe) {
    $PythonExe = $PythonCandidates | Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } | Select-Object -First 1
}
$BackendDistDir = Join-Path $ProjectRoot "backend\dist"
$BackendBuildDir = Join-Path $ProjectRoot "backend\build"
$BackendModelsDir = Join-Path $ProjectRoot "backend\models"
$BackendBinDir = Join-Path $ProjectRoot "backend\bin"
$QwenModelDir = Join-Path $BackendModelsDir "Qwen3-ASR-0.6B"
$WhisperModelDir = Join-Path $BackendModelsDir "faster-whisper-medium"
$UnpackedDesktopDir = Join-Path $DesktopDir "dist\win-unpacked"
$FastLaunchZipPath = Join-Path $DesktopDir "dist\Disciplinary Review Support 0.1.0-win-unpacked.zip"

function Invoke-External {
    param(
        [Parameter(Mandatory = $true)]
        [string]$FilePath,
        [string[]]$Arguments = @()
    )

    & $FilePath @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed with exit code ${LASTEXITCODE}: $FilePath $($Arguments -join ' ')"
    }
}

if (-not $PythonExe -or -not (Test-Path -LiteralPath $PythonExe -PathType Leaf)) {
    throw "Backend Python environment not found. Pass -PythonExe or set BACKEND_PYTHON."
}

Push-Location $ProjectRoot
try {
    Write-Host "Preparing offline transcription and media tools..."
    New-Item -ItemType Directory -Force -Path $BackendModelsDir | Out-Null
    New-Item -ItemType Directory -Force -Path $BackendBinDir | Out-Null

    if ($QwenModelSource -and -not (Test-Path $QwenModelDir)) {
        Copy-Item -LiteralPath (Resolve-Path -LiteralPath $QwenModelSource).Path -Destination $QwenModelDir -Recurse
    }
    foreach ($RequiredModelFile in @('config.json', 'preprocessor_config.json', 'tokenizer_config.json', 'vocab.json', 'merges.txt', 'chat_template.json', 'generation_config.json', 'model.safetensors')) {
        if (-not (Test-Path -LiteralPath (Join-Path $QwenModelDir $RequiredModelFile))) {
            throw "Missing Qwen3-ASR resource: $RequiredModelFile. Prepare the local model with tools/download_qwen_asr.py and supply -QwenModelSource."
        }
    }
    Invoke-External $PythonExe @('-c', "from qwen_asr import Qwen3ASRModel; print('Qwen3-ASR dependency check passed')")

    if ($WhisperModelSource -and -not (Test-Path $WhisperModelDir)) {
        Copy-Item -LiteralPath (Resolve-Path -LiteralPath $WhisperModelSource).Path -Destination $WhisperModelDir -Recurse
    }
    foreach ($RequiredWhisperFile in @('config.json', 'model.bin', 'tokenizer.json')) {
        if (-not (Test-Path -LiteralPath (Join-Path $WhisperModelDir $RequiredWhisperFile))) {
            throw "Missing faster-whisper Medium resource: $RequiredWhisperFile. Run tools/download_whisper_model.py and supply -WhisperModelSource."
        }
    }
    Invoke-External $PythonExe @('-c', "from faster_whisper import WhisperModel; print('faster-whisper dependency check passed')")

    $PackagedFfmpeg = Join-Path $BackendBinDir "ffmpeg.exe"
    if (-not (Test-Path $PackagedFfmpeg)) {
        $FfmpegCommand = Get-Command "ffmpeg" -ErrorAction SilentlyContinue
        if (-not $FfmpegCommand) {
            throw "Could not find ffmpeg on PATH. Add ffmpeg.exe to backend\bin before packaging."
        }
        Copy-Item -Path $FfmpegCommand.Source -Destination $PackagedFfmpeg -Force
    }

    Write-Host "Building React frontend..."
    Push-Location $FrontendDir
    try {
        if (-not $SkipNpmInstall) {
            Invoke-External "npm" @("ci")
        }
        Invoke-External "npm" @("run", "build")
    }
    finally {
        Pop-Location
    }

    Write-Host "Building backend executable with PyInstaller..."
    Invoke-External $PythonExe @(
        "-m",
        "PyInstaller",
        "--clean",
        "--noconfirm",
        "--distpath",
        $BackendDistDir,
        "--workpath",
        $BackendBuildDir,
        $SpecPath
    )

    Write-Host "Preparing Electron dependencies..."
    Push-Location $DesktopDir
    if (-not $SkipNpmInstall) {
        Invoke-External "npm" @("ci")
    }

    Write-Host "Building unpacked Electron app..."
    Invoke-External "npm" @("run", "dist")

    if (Test-Path $UnpackedDesktopDir) {
        $UnpackedSizeBytes = (
            Get-ChildItem -Path $UnpackedDesktopDir -Recurse -File |
            Measure-Object -Property Length -Sum
        ).Sum
        if ($UnpackedSizeBytes -lt 1900MB) {
            Write-Host "Creating faster-launch extracted app zip..."
            if (Test-Path $FastLaunchZipPath) {
                Remove-Item -LiteralPath $FastLaunchZipPath -Force
            }
            Compress-Archive -Path (Join-Path $UnpackedDesktopDir "*") -DestinationPath $FastLaunchZipPath -Force
        }
        else {
            Write-Host "Skipping zip creation because the offline unpacked app is larger than the standard ZIP limit."
        }
    }
    Pop-Location

    Write-Host "Desktop package build complete."
    Write-Host "Output folder: $DesktopDir\dist"
}
finally {
    Pop-Location
}
