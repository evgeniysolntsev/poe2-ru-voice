@echo off
chcp 65001 >nul
cd /d "%~dp0"

set "PY_CMD="
where python >nul 2>&1 && set "PY_CMD=python"
if not defined PY_CMD (
    where py >nul 2>&1 && set "PY_CMD=py -3"
)
if not defined PY_CMD (
    if exist "%LOCALAPPDATA%\Programs\Python\Python314\python.exe" (
        set "PY_CMD="%LOCALAPPDATA%\Programs\Python\Python314\python.exe""
    )
)

if not defined PY_CMD (
    echo [ERROR] Python 3.10+ ne nayden. Ustanovite Python s python.org i zapustite install_deps_cache_only.bat
    pause
    exit /b 1
)

%PY_CMD% poe2_voiceover.py %*
if errorlevel 1 pause
