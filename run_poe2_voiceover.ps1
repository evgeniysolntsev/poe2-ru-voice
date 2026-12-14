Set-Location $PSScriptRoot

$pyExe = $null
if (Get-Command python -ErrorAction SilentlyContinue) {
    $pyExe = "python"
} elseif (Get-Command py -ErrorAction SilentlyContinue) {
    $pyExe = "py"
    $args = @("-3") + $args
} else {
    $fallbackPy = Join-Path $env:LOCALAPPDATA "Programs\Python\Python314\python.exe"
    if (Test-Path $fallbackPy) {
        $pyExe = $fallbackPy
    }
}

if (-not $pyExe) {
    Write-Error "Python 3.10+ not found. Install Python and run install_deps_cache_only.bat."
    exit 1
}

& $pyExe poe2_voiceover.py @args
