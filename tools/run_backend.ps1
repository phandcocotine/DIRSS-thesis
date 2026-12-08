param(
    [string]$PythonExe = $env:BACKEND_PYTHON,
    [switch]$NoReload
)

$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
if (-not $PythonExe) {
    $candidates = @(
        (Join-Path $projectRoot '.venv\Scripts\python.exe'),
        (Join-Path $projectRoot 'venv\Scripts\python.exe')
    )
    $PythonExe = $candidates | Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } | Select-Object -First 1
}
if (-not $PythonExe -or -not (Test-Path -LiteralPath $PythonExe -PathType Leaf)) {
    throw 'Backend Python environment not found. Pass -PythonExe with the full path to an installed backend environment, or set BACKEND_PYTHON.'
}

$previousResourceRoot = $env:APP_RESOURCE_ROOT
$backendExit = 1
Push-Location $projectRoot
try {
    # Use this checkout's models and source, even when Python lives on D:.
    $env:APP_RESOURCE_ROOT = $projectRoot
    Write-Host "Backend Python: $PythonExe"
    Write-Host "Source: $projectRoot"
    $uvicornArgs = @('-m', 'uvicorn', 'backend.app.main:app', '--host', '127.0.0.1', '--port', '8000')
    if (-not $NoReload) {
        $uvicornArgs += @('--reload', '--reload-dir', (Join-Path $projectRoot 'backend\app'))
    }
    & $PythonExe @uvicornArgs
    $backendExit = $LASTEXITCODE
} finally {
    $env:APP_RESOURCE_ROOT = $previousResourceRoot
    Pop-Location
}
exit $backendExit
